"""Portfolio part 2: a fused attention forward pass (FlashAttention-2 style) in Triton.

Specification (bench.py checks it):
  attention(q, k, v, causal, scale) takes q, k, v of shape (B, H, S, D), float16, D in {64, 128}, any S >= 1,
  and returns softmax(scale · q kᵀ + mask) v as a new (B, H, S, D) float16 tensor within 0.02 (absolute) of
  an FP32 reference. With causal=True, query i attends to keys 0 … i. The S × S score matrix must never be
  written to global memory.
Target: on average at least 60% of PyTorch's SDPA (FlashAttention backend) at B=4, H=32, S=4096, D=128,
causal and non-causal.
"""
import torch
import triton
import triton.language as tl

IMPLEMENTED = False   # set to True once the kernel body below is written


@triton.autotune(configs=[triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=3, num_warps=8),
                          triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_stages=2, num_warps=8),
                          triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4)],
                 key=["S", "HEAD_DIM", "CAUSAL"])
@triton.jit
def attn_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, scale, S,
                    stride_b, stride_h, stride_s,           # shared by q, k, v and o (contiguous B, H, S, D)
                    H: tl.constexpr, HEAD_DIM: tl.constexpr, CAUSAL: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    start_m = tl.program_id(0)                              # which block of BLOCK_M queries
    bh = tl.program_id(1)                                   # which (batch, head)
    base = (bh // H) * stride_b + (bh % H) * stride_h
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    # TODO(1) Load this program's Q block (BLOCK_M × HEAD_DIM), masked on offs_m < S. Fold in the scale
    #         (and log2(e), if you use tl.exp2).
    # TODO(2) Running state per query row: m_i = -inf and l_i = 0 (float32), acc = zeros((BLOCK_M, HEAD_DIM)).
    # TODO(3) Loop over key blocks up to S, or, if CAUSAL, only up to the end of this query block: load the
    #         K and V blocks (masked on the sequence tail); scores = tl.dot(q, tl.trans(k)); set scores for
    #         keys at or past S, and, if CAUSAL, keys after each query, to -inf; then the online softmax:
    #         m_new = max(m_i, rowmax); alpha = exp(m_i - m_new); p = exp(scores - m_new[:, None]);
    #         l_i = l_i * alpha + rowsum(p); acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v).
    # TODO(4) Store acc / l_i[:, None] as float16 to o, masked on offs_m < S.
    pass


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, scale: float) -> torch.Tensor:
    if not IMPLEMENTED:
        raise NotImplementedError("write attn_fwd_kernel's body, then set IMPLEMENTED = True in attention.py")
    B, H, S, D = q.shape
    assert k.shape == v.shape == q.shape and D in (64, 128) and q.dtype == torch.float16 and q.is_cuda
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), B * H)
    attn_fwd_kernel[grid](q, k, v, o, scale, S, q.stride(0), q.stride(1), q.stride(2), H=H, HEAD_DIM=D, CAUSAL=causal)
    return o

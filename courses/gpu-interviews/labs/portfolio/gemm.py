"""Portfolio part 1: a Triton GEMM, C = A @ B in FP16 with FP32 accumulation.

Specification (bench.py checks it):
  matmul(a, b) takes a (M, K) and b (K, N) float16 CUDA tensors with any strides and returns a new
  contiguous (M, N) float16 tensor equal to a @ b within 1% of the largest output magnitude, for every
  M, N, K >= 1, including sizes that aren't multiples of your tiles and a transposed (non-contiguous) B.
Target: on average at least 70% of cuBLAS (torch.matmul) at 4096³ and 8192³ on the GPU you rent.
"""
import torch
import triton
import triton.language as tl

IMPLEMENTED = False   # set to True once the kernel body below is written


def configs():
    # A starting search space; change it and justify each entry in your write-up. Tile sizes set
    # arithmetic intensity, stages how much load latency the pipeline hides, warps how a tile is split,
    # and GROUP_M how much neighbouring programs share in L2.
    return [
        triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BM": 64, "BN": 64, "BK": 32, "GROUP_M": 8}, num_stages=5, num_warps=2),
    ]


@triton.autotune(configs=configs(), key=["M", "N", "K"])
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(axis=0)
    # TODO(1) Tile order: map pid to (pid_m, pid_n) in groups of GROUP_M tile-rows, so programs that run
    #         together share A's rows and B's columns in L2 (num_pid_m = tl.cdiv(M, BM), and so on).
    # TODO(2) Offsets: offs_m = pid_m * BM + tl.arange(0, BM), offs_n likewise, offs_k = tl.arange(0, BK);
    #         pointer blocks for A (BM × BK) and B (BK × BN) built from the strides.
    # TODO(3) Loop over K in steps of BK: masked loads (other=0.0) for the K tail and the M and N edges,
    #         acc += tl.dot(a, b) into a (BM, BN) float32 accumulator, then advance both pointer blocks.
    # TODO(4) Epilogue: cast to float16 and tl.store into C with a mask for the M and N edges.
    pass


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if not IMPLEMENTED:
        raise NotImplementedError("write matmul_kernel's body, then set IMPLEMENTED = True in gemm.py")
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0], "shapes must be (M, K) and (K, N)"
    assert a.dtype == b.dtype == torch.float16 and a.is_cuda and b.is_cuda
    M, K = a.shape
    N = b.shape[1]
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    matmul_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1))
    return c

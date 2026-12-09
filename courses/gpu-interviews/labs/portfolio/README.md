# Portfolio: kernels on a rented GPU

Two Triton kernels, built to a specification, checked for correctness on shapes chosen to break
them, measured against the vendor libraries, profiled, and written up. The lab page in Groundwork
(GPU Interviews, Part 9) has the targets and the write-up prompts.

## What you build

| File | Function | Specification |
|---|---|---|
| `gemm.py` | `matmul(a, b)` | FP16 (M, K) × (K, N) → FP16 (M, N), FP32 accumulation, any M, N, K ≥ 1, any strides |
| `attention.py` | `attention(q, k, v, causal, scale)` | (B, H, S, D) FP16, D ∈ {64, 128}, any S ≥ 1, causal or not; never writes the S × S scores to memory |

Both files contain the launch code and a kernel skeleton with numbered TODOs. Set `IMPLEMENTED = True`
when a kernel is written.

## How it's checked

`bench.py` (run by `make run`):

1. **Correctness.** GEMM on 7 shapes, including M = 1, sizes that aren't multiples of any tile, a long
   K and a transposed (non-contiguous) B: maximum error within 1% of the largest output. Attention on
   10 configurations, including S = 1, odd S and both masks: within 0.02 of an FP32 reference.
2. **Speed.** FP16 GEMM at 4096³ and 8192³ against cuBLAS (`torch.matmul`); attention at B = 4,
   H = 32, S = 4096, D = 128, causal and not, against PyTorch's SDPA pinned to its FlashAttention
   backend. Each measurement: warm-up and autotuning first, the L2 flushed before every repetition,
   50 repetitions, median with the 10th–90th percentile range.
3. **Results.** `results.json` with the metrics, the checks, the GPU and the software versions.
   `make submit` records it in Groundwork, which checks the targets: every correctness check, GEMM
   ≥ 70% of cuBLAS and attention ≥ 60% of SDPA.

## Setup on a rented machine

Any Linux instance with an H100 (or an A100) and a recent PyTorch (2.3 or later; its wheels include
Triton) works. On the instance:

```
git clone <your fork of this repository> && cd agent-learning-harness/courses/gpu-interviews/labs/portfolio
python3 -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())"
make quick        # small shapes: correctness while you develop
make run          # the measured run; writes results.json
make ncu          # Nsight Compute on the main shapes only (needs counter permissions on the instance)
```

Copy `results.json` (and the `.ncu-rep` files) home and run `make submit` with Groundwork running, or
run `python3 ../submit.py results.json --server http://<your machine>:8765` from the instance if it
can reach your machine.

`make ir` writes Triton's stages (TTIR, TTGIR, LLVM IR, PTX, cubin) for every compiled kernel into
`ir/`; `make sass` and `make regs` read the cubins with `cuobjdump`. Read the TTGIR to see the layouts
Triton chose and the PTX to see the MMA instructions (`mma.sync` on Ampere, `wgmma` on Hopper).

## Session plan and cost

Write and debug before you rent: the kernels are short, and Triton's interpreter (set
`TRITON_INTERPRET=1`) runs a kernel in Python one program at a time, so you can print inside it on tiny
shapes (see Triton's debugging documentation for what your version supports). Then:

- **Session 1, about 2 hours:** `make quick` until every shape passes, `make run`, `make ncu`. Copy the
  reports home and shut the instance down.
- **Offline:** read the profiles, change one thing at a time, predict its effect.
- **Session 2, about 2 hours:** the final `make run` (twice, to check the numbers are stable),
  profiles for the write-up, `nvidia-smi -q -d CLOCK` for the clocks you ran at.

At an assumed $3 per GPU-hour that is about $12. Prices vary a lot by provider and change often; check
before you start, and stop the instance as soon as a session ends, since most providers bill while it
runs.

## Write-up

At least 600 words, for a reader who hires: what you built and the numbers with the protocol, what the
profile says limits each kernel, three things that didn't work and why, and what you would do with
another week.

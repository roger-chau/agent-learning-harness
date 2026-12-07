# Real-GPU labs

CUDA labs that run on a real NVIDIA GPU, one per Part of *GPUs from First Principles*. All but Lab 13
run on your own GPU; Lab 13 needs a Hopper GPU (an H100), rented by the hour.
Each lab page in Groundwork explains the goal, what to predict, and the targets.

## Setup

- **Linux**, or **Windows with WSL2** (Ubuntu): install the NVIDIA driver on Windows, then the
  CUDA Toolkit 12.x for WSL inside Ubuntu (it gives `nvcc`, cuBLAS, CUB and the Nsight
  command-line tools). Check with `nvidia-smi` and `nvcc --version`.
- Nsight Compute may need permission to read performance counters: on Linux, run `make ncu`
  with `sudo`, or allow it for all users (NVIDIA's "ERR_NVGPUCTRPERM" page); on WSL, enable
  GPU performance counters for all users in the NVIDIA Control Panel on Windows.
- **Renting a GPU**: any cloud Linux machine with an NVIDIA GPU and the CUDA Toolkit works.
  Pass the right `ARCH`, and send the results to your Groundwork with
  `python3 common/submit.py results.json --server http://<your machine>:8765`, or copy
  `results.json` back and run `make submit` locally.

## Running a lab

```
cd labs/L0-hello
make run      # build, check correctness, measure; writes results.json
make submit   # record the results in your local Groundwork (run `groundwork` first)
```

Other targets: `make regs` (registers, spills, shared memory per kernel), `make ptx`,
`make sass`, `make ncu` (Nsight Compute), `make nsys` (Nsight Systems). The default
architecture is `sm_75` (RTX 20-series); set `ARCH=sm_86`, `sm_89`, `sm_80` or `sm_90` for
other GPUs. Set `GW_PEAK_GBS` if the reported peak bandwidth looks wrong for your card.

| Lab | Part | Topic |
|---|---|---|
| L0-hello | 0 | Vector add, copy bandwidth, pointer-chase latency, Little's law |
| L1-warps | 1 | Divergence costs; grayscale and blur |
| L2-memory | 2 | Sectors, transpose and bank conflicts, AoS vs SoA, Nsight counters |
| L3-primitives | 3 | Reduction, scan and histogram against CUB |
| L4-gemm | 4 | Naive, tiled, register-tiled and WMMA tensor-core GEMM against cuBLAS |
| L5-roofline | 5 | Measured FP32 and bandwidth ceilings, a roofline sweep, tail effects, and a profile-driven GEMV fix |
| L6-compiler | 6 | ILP versus occupancy, local memory from run-time indexing, and fusion, read from the SASS |
| L7-workloads | 7 | Fused softmax and LayerNorm, and a pinned-memory stream pipeline |
| L8-attention | 8 | Capstone: FlashAttention-style fused attention with WMMA, against a cuBLAS reference |
| L9-reality | 9 | Deterministic reductions, compensated summation, and clocks and power under sustained load (NVML) |
| L10-patterns | 10 | Tiled convolution with constant memory, and scalar versus vector CSR SpMV |
| L11-host | 11 | Pageable against pinned copies, managed memory and prefetch, CUDA graphs, an FP8 E4M3 encoder |
| L12-sm | 12 | Pointer-chase latency ladder, FFMA latency against ILP, bank conflicts with and without padding |
| L13-hopper | 13 | **Rented H100.** A TMA ring on transaction barriers, a cluster histogram in distributed shared memory, cuBLAS's HGMMA kernel in Nsight Compute |
| L14-inference | 14 | An INT4 GEMV within the ALU budget, MoE dispatch in GShard order with capacity, and the combine |
| L15-correctness | 15 | Four planted bugs under compute-sanitizer, and Mann–Whitney and Hodges–Lehmann on interleaved timings |
| L16-decode | 16 | Capstone II: paged decode attention with GQA, split-KV and the exact merge, windows and soft-capping |

`common/gw.h` is the shared harness: error checking, device info, event timing with warm-up
and median, exactness checks, and `results.json`.

## Renting an H100 (Lab 13, and the numbers you quote)

- **What it costs.** In late 2026, specialist GPU clouds rent a single H100 on demand for about
  $2–4 an hour, billed by the second or minute; the big three clouds sell H100s mostly as 8-GPU
  instances at roughly $7–12 per GPU-hour, so they are the wrong place for this. Prices move:
  check the provider's page.
- **What you need.** One H100 (SXM has 3.35 TB/s and 989 dense FP16 TFLOP/s; PCIe has 2.0 TB/s and 756),
  a CUDA 12 or later toolkit, and root or `sudo`: container-only rentals often block the GPU's
  performance counters, and Nsight Compute then fails with `ERR_NVGPUCTRPERM`.
- **Budget.** Build everything on your own machine first (`make ARCH=sm_90` compiles without the GPU).
  Lab 13 takes 3–4 hours on the H100; rerunning Labs 14 and 16 there for datacenter numbers adds 1–2.
  About $10–25 in all. Stop the instance when you finish a session: an idle H100 bills like a busy one.
- **Session checklist.** `nvidia-smi` (the right GPU, nothing else running), `nvcc --version`,
  `git clone` this repository, `make run` in the lab, then copy `results.json` back and `make submit`
  locally, or run `common/submit.py` against your Groundwork as above. Save `.ncu-rep` files before
  you stop the instance.

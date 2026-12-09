# Multi-GPU labs

Three short labs for a rented machine with 2–8 NVIDIA GPUs, one per topic of *Distributed GPU Systems*:

| Lab | Topic | What it checks |
|---|---|---|
| DL1 | Measure the network | α and β fitted to all-reduce; all-gather predicted from them |
| DL2 | DDP versus FSDP | your model-state memory prediction; FSDP's memory saving |
| DL3 | Tensor parallelism by hand | a column-then-row MLP against one GPU; its all-reduce against DL1's fit |

## Setup

Any Linux instance with 2 or more NVIDIA GPUs and PyTorch 2.1 or later built with CUDA (which includes NCCL)
works. NVLink machines (8 × H100 or A100 SXM) show the course's numbers best; PCIe-only machines are cheaper
and show what happens without NVLink, which is worth seeing too. DL2's default model needs about 40 GB per GPU
under DDP; on smaller GPUs pass `ARGS="--size medium"`.

```
git clone <your fork> && cd agent-learning-harness/courses/distributed-gpu-systems/labs/DL1
make quick     # a short check that torchrun, NCCL and the GPUs work
make run       # the measured run; writes results.json on rank 0
```

Run DL1 before DL3 on the same machine: DL3 reads `../DL1/results.json` for its prediction. Copy each
`results.json` home and run `make submit` with Groundwork running, or pass
`GROUNDWORK=http://<your machine>:8765` if the instance can reach it.

## Cost

A multi-GPU instance costs its GPU count times the per-GPU price. At an assumed $3 per GPU-hour, an 8-GPU
machine is about $24 an hour; the three labs fit in one session of 1.5–2 hours if you've written your
predictions and filled in the TODOs beforehand (they need no GPU). A 2- or 4-GPU instance halves or quarters
that. Check your provider's prices, and stop the instance when you're done.

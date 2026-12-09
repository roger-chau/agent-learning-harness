#!/usr/bin/env python3
"""Lab DL2: DDP versus FSDP. Trains the same GPT-style model (synthetic tokens) three ways on every GPU in
this machine: DDP, FSDP with prefetching, and FSDP without it. Reports model-state memory, peak memory and
step time for each, and checks your prediction of the model-state memory.

Before running, fill in predict_state_bytes() below from Chapter 2.2. Use at least 2 GPUs (4 or more makes
the memory difference clearer) with 40 GB or more for the default model, or pass --size medium.
"""
import argparse
import datetime
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import BackwardPrefetch, ShardingStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel as DDP

SIZES = {"small": (768, 12, 12), "medium": (1024, 24, 16), "large": (2048, 24, 16)}   # width, layers, heads
VOCAB = 32000


def predict_state_bytes(n_params: int, world: int, mode: str) -> float:
    """TODO: the model-state bytes per GPU you expect after an optimizer step, for mode "ddp" or "fsdp"
    (full sharding over `world` GPUs). Parameters are fp32, gradients fp32 (kept allocated between steps),
    and AdamW keeps two fp32 moments per parameter. Ignore activations and small buffers."""
    raise NotImplementedError("fill in predict_state_bytes() in lab.py")


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, d, layers, heads):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def worst(x, dev):
    """The largest value over all ranks."""
    t = torch.tensor([float(x)], device=dev, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def run(mode, size, args, dev, world):
    torch.manual_seed(0)
    model = GPT(*SIZES[size]).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    if mode == "ddp":
        model = DDP(model, device_ids=[dev.index], gradient_as_bucket_view=True)
    else:
        model = FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD, auto_wrap_policy=ModuleWrapPolicy({Block}),
                     backward_prefetch=BackwardPrefetch.BACKWARD_PRE if mode == "fsdp" else None,
                     forward_prefetch=mode == "fsdp", device_id=dev, use_orig_params=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    g = torch.Generator(device=dev).manual_seed(1234 + dist.get_rank())
    tokens = torch.randint(0, VOCAB, (args.micro, args.seq + 1), device=dev, generator=g)

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, VOCAB), tokens[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=False)          # keep gradients allocated, as a training loop does

    step()
    torch.cuda.synchronize()
    state = torch.cuda.memory_allocated(dev)      # weights + gradients + optimizer state, no activations
    torch.cuda.reset_peak_memory_stats(dev)
    times = []
    for _ in range(args.steps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    peak = torch.cuda.max_memory_allocated(dev)
    out = {"n_params": n_params, "state_bytes": worst(state, dev), "peak_bytes": worst(peak, dev),
           "step_ms": worst(statistics.median(times), dev)}
    del model, opt, tokens
    torch.cuda.empty_cache()
    dist.barrier()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=list(SIZES), default="large")
    ap.add_argument("--micro", type=int, default=2, help="sequences per GPU per step")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="small model, 3 steps, no results.json")
    a = ap.parse_args()
    if a.quick:
        a.size, a.steps = "small", 3
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if world < 2:
        if rank == 0:
            print("This lab needs at least 2 GPUs.")
        dist.destroy_process_group()
        sys.exit(1)
    res = {m: run(m, a.size, a, dev, world) for m in ("ddp", "fsdp", "fsdp_noprefetch")}
    if rank != 0:
        dist.destroy_process_group()
        return
    n = res["ddp"]["n_params"]
    print(f"{world} GPUs, model '{a.size}' with {n / 1e6:.0f}M parameters, micro-batch {a.micro} × {a.seq}")
    print(f"{'mode':>16} {'state GB':>9} {'peak GB':>9} {'step ms':>9}")
    for m, r in res.items():
        print(f"{m:>16} {r['state_bytes'] / 1e9:>9.2f} {r['peak_bytes'] / 1e9:>9.2f} {r['step_ms']:>9.1f}")
    metrics = {"fsdp_mem_ratio": round(res["fsdp"]["peak_bytes"] / res["ddp"]["peak_bytes"], 3),
               "prefetch_speedup": round(res["fsdp_noprefetch"]["step_ms"] / res["fsdp"]["step_ms"], 3),
               **{f"{m}_step_ms": round(r["step_ms"], 2) for m, r in res.items()},
               **{f"{m}_peak_gb": round(r["peak_bytes"] / 1e9, 3) for m, r in res.items()},
               **{f"{m}_state_gb": round(r["state_bytes"] / 1e9, 3) for m, r in res.items()}}
    try:
        errs = []
        for m in ("ddp", "fsdp"):
            pred = predict_state_bytes(n, world, m)
            errs.append(abs(pred - res[m]["state_bytes"]) / res[m]["state_bytes"] * 100)
            print(f"  {m}: predicted state {pred / 1e9:.2f} GB, measured {res[m]['state_bytes'] / 1e9:.2f} GB")
        metrics["state_pred_err_pct"] = round(max(errs), 1)
    except NotImplementedError as e:
        print(f"  no prediction yet: {e}")
    if a.quick:
        print("quick run: no results.json written")
    else:
        data = {"lab": "DL2", "course": "distributed-gpu-systems", "gpus": world, "gpu": torch.cuda.get_device_name(local),
                "versions": {"torch": torch.__version__},
                "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "config": {"size": a.size, "micro": a.micro, "seq": a.seq, "params": n},
                "metrics": metrics, "checks": {"two_or_more_gpus": world >= 2, "prediction_given": "state_pred_err_pct" in metrics},
                "details": res}
        with open("results.json", "w") as f:
            json.dump(data, f, indent=1)
        print("wrote results.json:", json.dumps(metrics))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

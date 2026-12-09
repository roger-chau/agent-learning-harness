#!/usr/bin/env python3
"""Lab DL3: tensor parallelism by hand. A transformer MLP, y = gelu(x @ W1) @ W2, split column-then-row
over t = 1, 2, 4, … GPUs of this machine with torch.distributed. Checks the result against one GPU, times
the computation and the all-reduce, and compares the all-reduce with the prediction from your Lab DL1 fit.

Fill in shard_weights() and tp_mlp() below (Chapter 3.1), and run Lab DL1 on the same machine first.
"""
import argparse
import datetime
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F


def shard_weights(w1: torch.Tensor, w2: torch.Tensor, rank: int, t: int):
    """TODO: this rank's shards for a column-then-row parallel MLP over t ranks. w1 is (h, 4h): split its
    columns into t equal parts and take part `rank`. w2 is (4h, h): split its rows the same way. Return
    contiguous (w1_shard, w2_shard)."""
    raise NotImplementedError("fill in shard_weights() in lab.py")


def tp_mlp(x: torch.Tensor, w1_shard: torch.Tensor, w2_shard: torch.Tensor, group) -> torch.Tensor:
    """TODO: return gelu(x @ W1) @ W2 on every rank of `group`, computing only this rank's share and using
    exactly one collective (dist.all_reduce(..., group=group)) in the right place."""
    raise NotImplementedError("fill in tp_mlp() in lab.py")


def timed(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=8192)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--quick", action="store_true", help="smaller sizes, no results.json")
    a = ap.parse_args()
    if a.quick:
        a.hidden, a.tokens, a.iters = 2048, 1024, 5
    dist.init_process_group("nccl")
    rank, p = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    h, n = a.hidden, a.tokens
    g = torch.Generator(device=dev).manual_seed(7)
    x = torch.randn(n, h, device=dev, dtype=torch.bfloat16, generator=g)
    w1 = (torch.randn(h, 4 * h, device=dev, dtype=torch.bfloat16, generator=g) / h ** 0.5)
    w2 = (torch.randn(4 * h, h, device=dev, dtype=torch.bfloat16, generator=g) / (4 * h) ** 0.5)
    for tensor in (x, w1, w2):                      # everyone uses rank 0's tensors
        dist.broadcast(tensor, src=0)
    ref = F.gelu(x @ w1) @ w2 if rank == 0 else None

    dl1 = None
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DL1", "results.json")
    if os.path.exists(path):
        dl1 = json.load(open(path))["metrics"]

    ts = [t for t in (1, 2, 4, 8, 16, 32) if t <= p]
    rows, implemented = {}, True
    for t in ts:
        group = dist.new_group(ranks=list(range(t)))  # every rank must call new_group
        if rank < t:
            try:
                s1, s2 = shard_weights(w1, w2, rank, t)
                y = tp_mlp(x, s1, s2, group)
                err = ((y.float() - ref.float()).abs().max() / ref.float().abs().max()).item() if rank == 0 else 0.0
                step = timed(lambda: tp_mlp(x, s1, s2, group), a.iters)
                out = torch.empty(n, h, device=dev, dtype=torch.bfloat16)
                comm = timed(lambda: dist.all_reduce(out, group=group), a.iters) if t > 1 else 0.0
            except NotImplementedError as e:
                implemented = False
                if rank == 0:
                    print(f"  not implemented yet: {e}")
                err, step, comm = float("inf"), 0.0, 0.0
            rows[t] = {"rel_err": err, "step_ms": step, "allreduce_ms": comm}
        flag = torch.tensor([1 if implemented else 0], device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)      # every rank agrees whether to go on
        implemented = bool(flag.item())
        if not implemented:
            break
    if rank == 0:
        print(f"{p} GPUs, h = {h}, {n} tokens, bf16; output all-reduce of {n * h * 2 / 1e6:.0f} MB")
        print(f"{'t':>3} {'rel err':>9} {'step ms':>9} {'all-reduce ms':>14} {'speed-up':>9}")
        base = rows.get(1, {}).get("step_ms") or 0
        for t, r in rows.items():
            sp = base / r["step_ms"] if r["step_ms"] else 0
            print(f"{t:>3} {r['rel_err']:>9.2e} {r['step_ms']:>9.3f} {r['allreduce_ms']:>14.3f} {sp:>9.2f}")
        metrics = {f"step_ms_t{t}": round(r["step_ms"], 4) for t, r in rows.items()}
        metrics.update({f"allreduce_ms_t{t}": round(r["allreduce_ms"], 4) for t, r in rows.items()})
        if implemented:
            metrics["tp_rel_err"] = round(max(r["rel_err"] for r in rows.values()), 5)
        top = max(rows)
        if implemented and dl1 and top > 1:
            alpha, beta = dl1["alpha_us"] * 1e-6, dl1["beta_gbs"] * 1e9
            pred = (2 * (top - 1) * alpha + 2 * (top - 1) / top * n * h * 2 / beta) * 1e3
            meas = rows[top]["allreduce_ms"]
            metrics["comm_pred_ms"] = round(pred, 4)
            metrics["comm_pred_err_pct"] = round(abs(pred - meas) / meas * 100, 1)
            print(f"all-reduce at t = {top}: predicted {pred:.3f} ms from DL1's alpha and beta, measured {meas:.3f} ms")
        elif not dl1:
            print("no ../DL1/results.json: run Lab DL1 on this machine first to get the prediction")
        if a.quick:
            print("quick run: no results.json written")
        else:
            data = {"lab": "DL3", "course": "distributed-gpu-systems", "gpus": p, "gpu": torch.cuda.get_device_name(local),
                    "versions": {"torch": torch.__version__},
                    "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "config": {"hidden": h, "tokens": n}, "metrics": metrics,
                    "checks": {"implemented": implemented, "two_or_more_gpus": p >= 2, "dl1_found": bool(dl1)},
                    "details": rows}
            with open("results.json", "w") as f:
                json.dump(data, f, indent=1)
            print("wrote results.json:", json.dumps(metrics))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

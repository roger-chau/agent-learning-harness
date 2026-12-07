#!/usr/bin/env python3
"""Lab DL1: measure the network. Times all-reduce, all-gather, reduce-scatter and all-to-all from 1 KiB to
1 GiB on every GPU in this machine, reports algorithm and bus bandwidth, fits alpha and beta to the
all-reduce, and predicts all-gather from the fit. Run with `make run` (torchrun, one process per GPU).

Write your predictions in the lab page before running: alpha (µs), beta (GB/s), and all-gather at 256 MiB.
"""
import argparse
import datetime
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist

FACTORS = {  # bytes each rank moves per byte of n, as nccl-tests defines bus bandwidth
    "all_reduce": lambda p: 2 * (p - 1) / p,
    "all_gather": lambda p: (p - 1) / p,
    "reduce_scatter": lambda p: (p - 1) / p,
    "all_to_all": lambda p: (p - 1) / p,
}


def make_op(name, n_elems, p, dev):
    """Returns a zero-argument function running one collective on n_elems float32 values (the 'n' of the
    collective: the full vector for all-reduce and all-to-all, the gathered output and the scattered input)."""
    if name == "all_reduce":
        x = torch.ones(n_elems, device=dev)
        return lambda: dist.all_reduce(x)
    if name == "all_gather":
        out, inp = torch.empty(n_elems, device=dev), torch.ones(n_elems // p, device=dev)
        return lambda: dist.all_gather_into_tensor(out, inp)
    if name == "reduce_scatter":
        out, inp = torch.empty(n_elems // p, device=dev), torch.ones(n_elems, device=dev)
        return lambda: dist.reduce_scatter_tensor(out, inp)
    out, inp = torch.empty(n_elems, device=dev), torch.ones(n_elems, device=dev)
    return lambda: dist.all_to_all_single(out, inp)


def time_op(fn, iters, dev):
    """Mean seconds per call over `iters` back-to-back calls, after warm-up; the slowest rank's time."""
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    t = torch.tensor([start.elapsed_time(end) / iters / 1e3], device=dev, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def nccl_version():
    v = torch.cuda.nccl.version()
    return ".".join(map(str, v)) if isinstance(v, tuple) else str(v)


def fit_line(xs, ys):
    """Least squares y = a + b x, and R² (on the raw values)."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_res = sum((y - a - b * x) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="a few sizes, no results.json")
    ap.add_argument("--max-mib", type=int, default=1024, help="largest message, MiB")
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, p = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    if p < 2:
        if rank == 0:
            print("This lab needs at least 2 GPUs (torchrun --nproc_per_node=2 or more).")
        dist.destroy_process_group()
        sys.exit(1)

    top = 64 if a.quick else a.max_mib
    sizes = [2 ** k for k in range(10, 21 + (top.bit_length() - 1))]          # bytes: 1 KiB … top MiB
    sizes = [s for s in sizes if s <= top * 2 ** 20]
    if rank == 0:
        print(f"{p} GPUs: {torch.cuda.get_device_name(local)}, torch {torch.__version__}, NCCL {nccl_version()}")
        print(f"{'collective':>15} {'bytes':>12} {'time µs':>10} {'algbw GB/s':>11} {'busbw GB/s':>11}")
    table = {}
    for name in FACTORS:
        rows = []
        for n_bytes in sizes:
            n_elems = max(p, (n_bytes // 4) // p * p)
            iters = 50 if n_bytes < 2 ** 24 else 10
            t = time_op(make_op(name, n_elems, p, dev), iters, dev)
            nb = n_elems * 4
            algbw = nb / t / 1e9
            rows.append({"bytes": nb, "seconds": t, "algbw": algbw, "busbw": algbw * FACTORS[name](p)})
            if rank == 0:
                print(f"{name:>15} {nb:>12} {t * 1e6:>10.1f} {algbw:>11.1f} {rows[-1]['busbw']:>11.1f}")
            torch.cuda.empty_cache()
        table[name] = rows

    # alpha-beta fit of the ring model to all-reduce: T = 2(p-1)·alpha + 2(p-1)/p · n/beta
    ar = table["all_reduce"]
    xs, ys = [r["bytes"] for r in ar], [r["seconds"] for r in ar]
    intercept, slope, r2 = fit_line(xs, ys)
    alpha = max(intercept, 0.0) / (2 * (p - 1))
    beta = 2 * (p - 1) / p / slope
    # predict all-gather at 256 MiB (or the largest size) from the same alpha and beta: (p-1)·alpha + (p-1)/p · n/beta
    ag = table["all_gather"]
    target = min(ag, key=lambda r: abs(r["bytes"] - 2 ** 28))
    pred = (p - 1) * alpha + (p - 1) / p * target["bytes"] / beta
    err = abs(pred - target["seconds"]) / target["seconds"] * 100
    if rank == 0:
        print(f"\nfit of all-reduce: alpha = {alpha * 1e6:.2f} µs, beta = {beta / 1e9:.1f} GB/s, R² = {r2:.4f}")
        print(f"all-gather of {target['bytes']} bytes: predicted {pred * 1e6:.0f} µs, measured {target['seconds'] * 1e6:.0f} µs ({err:.1f}% off)")
        if a.quick:
            print("quick run: no results.json written")
        else:
            big = lambda rows: max(rows, key=lambda r: r["bytes"])["busbw"]
            data = {"lab": "DL1", "course": "distributed-gpu-systems", "gpus": p, "gpu": torch.cuda.get_device_name(local),
                    "versions": {"torch": torch.__version__, "nccl": nccl_version()},
                    "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "metrics": {"fit_r2": round(r2, 4), "alpha_us": round(alpha * 1e6, 3), "beta_gbs": round(beta / 1e9, 2),
                                "allgather_pred_err_pct": round(err, 1),
                                **{f"busbw_{k}_largest": round(big(v), 1) for k, v in table.items()}},
                    "checks": {"two_or_more_gpus": p >= 2, "fit_positive": beta > 0 and alpha >= 0},
                    "details": table}
            with open("results.json", "w") as f:
                json.dump(data, f, indent=1)
            print("wrote results.json")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

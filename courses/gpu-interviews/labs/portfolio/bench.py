#!/usr/bin/env python3
"""Portfolio harness: check gemm.matmul and attention.attention against PyTorch on many shapes,
then time them against cuBLAS (torch.matmul) and SDPA, and write results.json.

    python3 bench.py             full run (what `make run` does)
    python3 bench.py --quick     small shapes, no results.json
    python3 bench.py --profile   the main shapes a few times inside an NVTX range "profile" (for ncu/nsys)
"""
import argparse
import contextlib
import datetime
import json
import math
import statistics
import sys
import traceback

PEAK_TFLOPS = {  # dense FP16/BF16 tensor-core peaks; None = unknown here. Override with GW_PEAK_TFLOPS.
    "H100 PCIe": 756.0,
    "H100 NVL": None,
    "H100": 989.4,     # SXM ("NVIDIA H100 80GB HBM3")
    "H200": 989.4,
    "A100": 312.0,
}


def peak_for(name):
    import os
    if os.environ.get("GW_PEAK_TFLOPS"):
        return float(os.environ["GW_PEAK_TFLOPS"])
    for key, v in PEAK_TFLOPS.items():
        if all(part in name for part in key.split()):
            return v
    return None


def timed(torch, fn, reps, flush):
    """Median and 10th/90th percentiles in ms, L2 flushed before every repetition."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return statistics.median(times), times[len(times) // 10], times[(9 * len(times)) // 10]


def check_gemm(torch, matmul, quick):
    cases = [(128, 128, 128, False), (1, 4096, 4096, False), (511, 1025, 257, False), (2048, 2048, 2048, True),
             (64, 64, 8192, False)] + ([] if quick else [(4096, 4096, 4096, False), (3000, 5000, 1000, True)])
    out = []
    for M, N, K, b_transposed in cases:
        g = torch.Generator(device="cuda").manual_seed(M * 7 + N * 13 + K)
        a = torch.randn(M, K, device="cuda", dtype=torch.float16, generator=g)
        if b_transposed:      # a non-contiguous B: the kernel must honour strides
            b = torch.randn(N, K, device="cuda", dtype=torch.float16, generator=g).t()
        else:
            b = torch.randn(K, N, device="cuda", dtype=torch.float16, generator=g)
        c = matmul(a, b)
        ref = a.float() @ b.float()
        shape_ok = tuple(c.shape) == (M, N) and c.dtype == torch.float16
        err = ((c.float() - ref).abs().max() / (ref.abs().max() + 1e-6)).item() if shape_ok else float("inf")
        out.append({"M": M, "N": N, "K": K, "b_transposed": b_transposed, "rel_err": err, "ok": shape_ok and err <= 1e-2})
    return out


def check_attn(torch, F, attention, quick):
    cases = [(1, 1, 1, 64), (2, 3, 257, 64), (1, 4, 1024, 128), (1, 2, 1000, 128)] + ([] if quick else [(2, 8, 4096, 128)])
    out = []
    for B, H, S, D in cases:
        for causal in (False, True):
            g = torch.Generator(device="cuda").manual_seed(B * 31 + H * 17 + S * 3 + D + causal)
            q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float16, generator=g) for _ in range(3))
            scale = 1.0 / math.sqrt(D)
            o = attention(q, k, v, causal, scale)
            ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal, scale=scale)
            shape_ok = tuple(o.shape) == (B, H, S, D) and o.dtype == torch.float16
            err = (o.float() - ref).abs().max().item() if shape_ok else float("inf")
            out.append({"B": B, "H": H, "S": S, "D": D, "causal": causal, "abs_err": err, "ok": shape_ok and err <= 2e-2})
    return out


def sdpa_context(torch):
    """Pin PyTorch's reference to its FlashAttention backend when this PyTorch can, so the baseline is stable."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        return (lambda: sdpa_kernel([SDPBackend.FLASH_ATTENTION])), "flash"
    except Exception:
        return contextlib.nullcontext, "default"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small shapes, no results.json")
    ap.add_argument("--profile", action="store_true", help="run the main shapes inside an NVTX range for ncu/nsys")
    ap.add_argument("--only", choices=["gemm", "attn", "all"], default="all")
    ap.add_argument("--reps", type=int, default=50)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found. Develop correctness on CPU with TRITON_INTERPRET=1 (see README), then run here on a GPU.")
    import triton
    from gemm import matmul
    from attention import attention

    name = torch.cuda.get_device_name()
    cap = ".".join(map(str, torch.cuda.get_device_capability()))
    print(f"{name} (sm {cap}), torch {torch.__version__}, triton {triton.__version__}")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")   # 256 MB: larger than any L2
    do_gemm, do_attn = a.only in ("gemm", "all"), a.only in ("attn", "all")
    gemm_n = [2048] if a.quick else [4096, 8192]
    attn_shape = (2, 8, 1024, 64) if a.quick else (4, 32, 4096, 128)
    ctx, backend = sdpa_context(torch)

    if a.profile:
        x = {n: (torch.randn(n, n, device="cuda", dtype=torch.float16), torch.randn(n, n, device="cuda", dtype=torch.float16)) for n in gemm_n}
        B, H, S, D = attn_shape
        q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
        for _ in range(2):        # warm-up: autotuning and compilation happen outside the profiled range
            [matmul(*x[n]) for n in gemm_n] if do_gemm else None
            [attention(q, k, v, c, 1 / math.sqrt(D)) for c in (False, True)] if do_attn else None
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("profile")
        for _ in range(2):
            if do_gemm:
                for n in gemm_n:
                    matmul(*x[n])
            if do_attn:
                for c in (False, True):
                    attention(q, k, v, c, 1 / math.sqrt(D))
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        print("profiled the main shapes (range 'profile')")
        return

    metrics, checks, details = {}, {}, {"sdpa_backend": backend}
    peak = peak_for(name)

    if do_gemm:
        try:
            rows = check_gemm(torch, matmul, a.quick)
            details["gemm_checks"] = rows
            checks["gemm_correct"] = all(r["ok"] for r in rows)
            for r in rows:
                print(f"  gemm {r['M']}×{r['N']}×{r['K']}{' (Bᵀ view)' if r['b_transposed'] else ''}: rel err {r['rel_err']:.2e} {'ok' if r['ok'] else 'FAIL'}")
        except NotImplementedError as e:
            print(f"  gemm: not implemented yet ({e})")
            checks["gemm_correct"] = False
        except Exception:
            traceback.print_exc()
            checks["gemm_correct"] = False
        if checks["gemm_correct"]:
            ratios = []
            for n in gemm_n:
                x, y = torch.randn(n, n, device="cuda", dtype=torch.float16), torch.randn(n, n, device="cuda", dtype=torch.float16)
                ours, lo, hi = timed(torch, lambda: matmul(x, y), a.reps, flush)
                ref, _, _ = timed(torch, lambda: torch.matmul(x, y), a.reps, flush)
                tf, rtf = 2 * n ** 3 / (ours * 1e-3) / 1e12, 2 * n ** 3 / (ref * 1e-3) / 1e12
                ratios.append(tf / rtf)
                metrics[f"gemm_tflops_{n}"] = round(tf, 1)
                metrics[f"cublas_tflops_{n}"] = round(rtf, 1)
                details[f"gemm_ms_{n}"] = [round(ours, 4), round(lo, 4), round(hi, 4)]
                print(f"  gemm {n}³: {tf:.0f} TFLOP/s (p10–p90 {2 * n ** 3 / (hi * 1e-3) / 1e12:.0f}–{2 * n ** 3 / (lo * 1e-3) / 1e12:.0f}); cuBLAS {rtf:.0f}")
            metrics["gemm_pct_cublas"] = round(100 * sum(ratios) / len(ratios), 1)
            if peak:
                metrics["gemm_pct_peak"] = round(100 * max(metrics[f"gemm_tflops_{n}"] for n in gemm_n) / peak, 1)

    if do_attn:
        try:
            rows = check_attn(torch, F, attention, a.quick)
            details["attn_checks"] = rows
            checks["attn_correct"] = all(r["ok"] for r in rows if not r["causal"])
            checks["attn_causal_correct"] = all(r["ok"] for r in rows if r["causal"])
            for r in rows:
                print(f"  attn B{r['B']} H{r['H']} S{r['S']} D{r['D']}{' causal' if r['causal'] else ''}: abs err {r['abs_err']:.2e} {'ok' if r['ok'] else 'FAIL'}")
        except NotImplementedError as e:
            print(f"  attention: not implemented yet ({e})")
            checks["attn_correct"] = checks["attn_causal_correct"] = False
        except Exception:
            traceback.print_exc()
            checks["attn_correct"] = checks["attn_causal_correct"] = False
        if checks["attn_correct"] and checks["attn_causal_correct"]:
            B, H, S, D = attn_shape
            q, k, v = (torch.randn(B, H, S, D, device="cuda", dtype=torch.float16) for _ in range(3))
            ratios = []
            for causal in (False, True):
                flops = 4 * B * H * S * S * D / (2 if causal else 1)
                ours, lo, hi = timed(torch, lambda: attention(q, k, v, causal, 1 / math.sqrt(D)), a.reps, flush)
                sdpa = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=1 / math.sqrt(D))
                try:
                    with ctx():
                        ref, _, _ = timed(torch, sdpa, a.reps, flush)
                except RuntimeError:      # this GPU or build lacks the flash backend: use PyTorch's default
                    backend = details["sdpa_backend"] = "default"
                    ref, _, _ = timed(torch, sdpa, a.reps, flush)
                tf, rtf = flops / (ours * 1e-3) / 1e12, flops / (ref * 1e-3) / 1e12
                ratios.append(tf / rtf)
                tag = "causal" if causal else "full"
                metrics[f"attn_tflops_{tag}"] = round(tf, 1)
                metrics[f"sdpa_tflops_{tag}"] = round(rtf, 1)
                details[f"attn_ms_{tag}"] = [round(ours, 4), round(lo, 4), round(hi, 4)]
                print(f"  attention {tag} B{B} H{H} S{S} D{D}: {tf:.0f} TFLOP/s; SDPA ({backend}) {rtf:.0f}")
            metrics["attn_pct_sdpa"] = round(100 * sum(ratios) / len(ratios), 1)

    if a.quick:
        print("quick run: no results.json written (run `make run` for the measured run)")
        return
    data = {"lab": "portfolio", "course": "gpu-interviews", "gpu": name, "capability": cap,
            "versions": {"torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda, "python": sys.version.split()[0]},
            "when": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "metrics": metrics, "checks": checks, "details": details}
    with open("results.json", "w") as f:
        json.dump(data, f, indent=1)
    print("wrote results.json:", json.dumps(metrics))


if __name__ == "__main__":
    main()

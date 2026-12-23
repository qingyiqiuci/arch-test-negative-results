"""Re-measure 3-14 inference latency in a (quieter) window from saved checkpoints.

Loads tiny_more_314_ckpt_{token,latent_old,latent_direct}_s{seed}.pt, verifies accuracy,
then runs the same interleaved CUDA-event timing (B=1/32/128 + full test 3000) and
writes the result into tiny_more_314.json under "timing_rerun" (original in-run
"latency" fields stay untouched).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import gen_tracking  # noqa: E402
from tiny_more_314 import NAMES, interleaved_full_eval_timing, interleaved_timing  # noqa: E402
from tiny_more_lib import (DEV, eval_latent_model, eval_token_model, make_model, save_json, stat)  # noqa: E402


def gpu_snapshot():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"unavailable: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="tiny_more_314.json")
    ap.add_argument("--ckpt_dir", default=".")
    ap.add_argument("--m", type=int, default=7)
    ap.add_argument("--n_ops", type=int, default=4)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--reps_scale", type=float, default=1.0)
    ap.add_argument("--label", default="timing_rerun")
    args = ap.parse_args()
    out = json.load(open(args.json, encoding="utf-8"))
    seeds = sorted(int(s) for s in out["seeds"].keys())
    ma = SimpleNamespace(vocab=args.m + 3, out_vocab=args.m, d=args.d, n_layers=args.n_layers, n_heads=args.n_heads,
                         d_ff=args.d_ff, max_len=args.max_len, T=args.T)
    Pte, Cte = gen_tracking(args.n_test, args.m, args.n_ops, seed=999, device=DEV)
    kinds = {"token": "token", "latent_old": "latent", "latent_direct": "latent"}
    g0 = gpu_snapshot()
    print("[start] GPU:", g0, flush=True)
    rerun = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu_start": g0, "reps_scale": args.reps_scale,
             "n_test": args.n_test, "seeds": {}, "aggregate": {}}
    for seed in seeds:
        models = {}
        acc = {}
        for name in NAMES:
            m = make_model(ma, latent=(name != "token"), direct=(name == "latent_direct"))
            sd = torch.load(os.path.join(args.ckpt_dir, f"tiny_more_314_ckpt_{name}_s{seed}.pt"), map_location=DEV, weights_only=True)
            m.load_state_dict(sd); m.eval()
            models[name] = m
            if name == "token":
                te = eval_token_model(m, Pte, Cte, al=1)
                acc[name] = {"answer_acc": te["answer_acc"], "full_chain_exact_acc": te["full_chain_exact_acc"]}
            else:
                te = eval_latent_model(m, Pte, Cte, al=1)
                acc[name] = {"answer_acc": te["answer_acc"], "state_step_acc_mean": te["state_step_acc_mean"]}
        r = {"checkpoint_eval": acc}
        r["B1"] = interleaved_timing(kinds, models, Pte[:1], reps=max(5, int(80 * args.reps_scale)), warmup=15)
        r["B32"] = interleaved_timing(kinds, models, Pte[:32], reps=max(5, int(50 * args.reps_scale)), warmup=10)
        r["B128"] = interleaved_timing(kinds, models, Pte[:128], reps=max(5, int(30 * args.reps_scale)), warmup=8)
        for b, key in ((1, "B1"), (32, "B32"), (128, "B128")):
            for n in NAMES:
                r[key][n]["ms_per_sample"] = r[key][n]["median_ms"] / b
        r["full_test3000"] = interleaved_full_eval_timing(kinds, models, Pte, reps=max(3, int(7 * args.reps_scale)), warmup=2,
                                                          batch_sizes={"token": 1500, "latent_old": 256, "latent_direct": 256})
        rerun["seeds"][str(seed)] = r
        print(f"[s{seed}] B1 ms/sample: " + ", ".join(f"{n}={r['B1'][n]['ms_per_sample']:.4f}" for n in NAMES), flush=True)
        print(f"[s{seed}] full3000 ms/sample: " + ", ".join(f"{n}={r['full_test3000'][n]['median_ms_per_sample']:.5f}" for n in NAMES), flush=True)
        del models; torch.cuda.empty_cache()
    rerun["gpu_end"] = gpu_snapshot()
    for key, field in (("B1_ms_per_sample", lambda L, n: L["B1"][n]["ms_per_sample"]),
                       ("B32_ms_per_sample", lambda L, n: L["B32"][n]["ms_per_sample"]),
                       ("B128_ms_per_sample", lambda L, n: L["B128"][n]["ms_per_sample"]),
                       ("full3000_ms_per_sample", lambda L, n: L["full_test3000"][n]["median_ms_per_sample"])):
        rerun["aggregate"][key] = {n: stat([field(rerun["seeds"][str(s)], n) for s in seeds]) for n in NAMES}
    out[args.label] = rerun
    save_json(args.json, out)
    print("\n=== RERUN AGGREGATE (mean±sd ms/sample) ===", flush=True)
    for key in ("B1_ms_per_sample", "B32_ms_per_sample", "B128_ms_per_sample", "full3000_ms_per_sample"):
        print(key, {n: (round(rerun["aggregate"][key][n]["mean"], 5), round(rerun["aggregate"][key][n]["sd"], 5)) for n in NAMES}, flush=True)
    for key, ref in (("B1_ms_per_sample", "B1"), ("B32_ms_per_sample", "B32"), ("B128_ms_per_sample", "B128"), ("full3000_ms_per_sample", "full3000")):
        g = rerun["aggregate"][key]
        print(f"{key}: direct/old={g['latent_direct']['mean']/g['latent_old']['mean']:.3f}  direct/token={g['latent_direct']['mean']/g['token']['mean']:.3f}", flush=True)
    print("GPU end:", rerun["gpu_end"], flush=True)
    print(f"updated {args.json} under '{args.label}'", flush=True)


if __name__ == "__main__":
    main()

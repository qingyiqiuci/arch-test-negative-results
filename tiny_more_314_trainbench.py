"""Interleaved training-step wall-clock benchmark for 3-14 (old vs direct vs token).

Under shared GPU, full-training wall-clock (train_seconds) is contaminated by drift
in other jobs' load. This script measures ms/step for the three architectures with
round-robin interleaving inside one process (same batch stream, same lr schedule,
same optimizer), 5 rounds x 60 steps each, after a 20-step warmup. It does not
train converged models; it only compares per-step training cost.

Writes result into tiny_more_314.json under "train_bench_rerun".
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import gen_tracking, lr_at  # noqa: E402
from tiny_more_lib import DEV, cuda_time_once, make_model, save_json, set_seed, sync  # noqa: E402

import torch.nn.functional as F  # noqa: E402


def gpu_snapshot():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def train_steps(model, kind, P, C, args, seed, step_start, n_steps):
    """Run n_steps training steps; return total loss mean (for sanity)."""
    torch.manual_seed(seed + step_start)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    N = P.shape[0]
    losses = []
    for k in range(n_steps):
        step = step_start + k + 1
        lr = lr_at(step, args.steps, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), device=DEV)
        p = P[bi]; c = C[bi]
        if kind == "token":
            idx = torch.cat([p, c[:, :-1]], dim=1)
            h = model.token_forward(idx, p.shape[1])
            logits = model.head(h[:, p.shape[1] - 1:])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c.reshape(-1))
        else:
            logits, _ = model.latent_forward(p)
            ce_final = F.cross_entropy(logits[:, -1], c[:, -1])
            ce_steps = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), c[:, :-1].reshape(-1))
            loss = ce_final + ce_steps
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="tiny_more_314.json")
    ap.add_argument("--m", type=int, default=7)
    ap.add_argument("--n_ops", type=int, default=4)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--steps_per_round", type=int, default=60)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="train_bench_rerun")
    args = ap.parse_args()
    args.vocab = args.m + 3
    args.out_vocab = args.m
    set_seed(123)
    Ptr, Ctr = gen_tracking(120000, args.m, args.n_ops, seed=123, device=DEV)
    kinds = {"token": "token", "latent_old": "latent", "latent_direct": "latent_direct"}
    models = {}
    for name, k in kinds.items():
        set_seed(args.seed)
        models[name] = make_model(args, latent=(k != "token"), direct=(k == "latent_direct"))
    g0 = gpu_snapshot()
    print("[start] GPU:", g0, flush=True)
    # warmup (not timed)
    for name, k in kinds.items():
        train_steps(models[name], k, Ptr, Ctr, args, args.seed, 0, args.warmup_steps)
    sync()
    times = {n: [] for n in kinds}
    losses = {n: [] for n in kinds}
    step_cursor = args.warmup_steps
    for r in range(args.rounds):
        for name, k in kinds.items():
            with torch.enable_grad():
                t = cuda_time_once(lambda n=name, kk=k: train_steps(models[n], kk, Ptr, Ctr, args, args.seed, step_cursor, args.steps_per_round))
            times[name].append(t / args.steps_per_round)
        step_cursor += args.steps_per_round
        print(f"round {r+1}/{args.rounds}: " + ", ".join(f"{n}={times[n][-1]:.2f}ms/step" for n in kinds), flush=True)
    g1 = gpu_snapshot()
    res = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu_start": g0, "gpu_end": g1,
           "rounds": args.rounds, "steps_per_round": args.steps_per_round, "warmup_steps": args.warmup_steps,
           "seed": args.seed,
           "note": "interleaved rounds; constant data stream; per-step train time = fwd+bwd+opt; NOT converged-quality runs",
           "ms_per_step": {n: {"per_round": times[n], "median": float(np.median(times[n])), "mean": float(np.mean(times[n])),
                               "min": float(np.min(times[n])), "max": float(np.max(times[n]))} for n in kinds}}
    res["ratios_median"] = {"direct_over_old": res["ms_per_step"]["latent_direct"]["median"] / res["ms_per_step"]["latent_old"]["median"],
                            "direct_over_token": res["ms_per_step"]["latent_direct"]["median"] / res["ms_per_step"]["token"]["median"],
                            "old_over_token": res["ms_per_step"]["latent_old"]["median"] / res["ms_per_step"]["token"]["median"]}
    out = json.load(open(args.json, encoding="utf-8"))
    out[args.label] = res
    save_json(args.json, out)
    print("RESULT", json.dumps({"ms_per_step": {n: round(res["ms_per_step"][n]["median"], 3) for n in kinds}, "ratios": res["ratios_median"]}, indent=1), flush=True)
    print("GPU end:", g1, flush=True)


if __name__ == "__main__":
    main()

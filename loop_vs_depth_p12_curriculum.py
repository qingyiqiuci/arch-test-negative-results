"""D2 (ROUND25_PLAN) curriculum attempt: p=12 single 12-cycle, D=8 via D=4 -> D=8 transfer.

Motivation: plain p=12/D=8 training learns very slowly (800-step pilot ~chance; 3000-step
deep d=128 reaches only .238; d=192 .133).  Curriculum: first train a D=4 model on the
easier 4-step target f^4(x0) (same p=12 single-cycle tables), then transfer all compatible
weights into a D=8 model and fine-tune on f^8(x0):
  deep     : copy blocks 0..3, emb/pos/ln_f/head; new blocks 4..7 random.
  loop_mid : copy pre/mid/post + step_emb rows 0..2; new step rows 3..6.
  loop_all : copy mid block + step_emb rows 0..4; new step rows 5..8.
At each stage all variants apply exactly D blocks per token (equal FLOPs within a stage).
Stage-1 cost is identical across variants; stage-2 FLOPs = D8 hard.py (139.30M/seq for d=128).

Preregistration: loop_more2.md D2 (curriculum allowed). Output: loop_vs_depth_p12_curriculum_runs.json
/_summary.json/.log. No existing files modified.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from loop_periodicity import DEV
from loop_vs_depth import PointerModel
from loop_vs_depth_hard import build_data


def train_stage(model, Xtr, Ytr, Xte, Yte, args, seed, steps, eval_at, gen_offset, name):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = Xtr.shape[0]
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed * 1000 + gen_offset)
    t0 = time.time()
    losses = []
    curve = []
    for step in range(1, steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), generator=gen, device=DEV)
        logits, aux = model(Xtr[bi])
        loss = F.cross_entropy(logits, Ytr[bi]) + args.aux_w * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step in eval_at:
            model.eval()
            with torch.no_grad():
                le = model(Xte)[0]
                ae = float((le.argmax(-1) == Yte).float().mean().item())
            curve.append({"step": step, "acc": ae})
            model.train()
        if step % 600 == 0 or step == 1:
            print(f"[{name}] step {step}/{steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time() - t0:.1f}s", flush=True)
    model.eval()
    with torch.no_grad():
        acc_final = float((model(Xte)[0].argmax(-1) == Yte).float().mean().item())
    return {"acc_final": acc_final, "acc_curve": curve, "train_seconds": time.time() - t0,
            "final_train_loss": float(np.mean(losses[-50:]))}


def copy_stage1_to_stage2(m1, m2, variant, D1, D2):
    sd1 = m1.state_dict()
    sd2 = m2.state_dict()
    copied = []
    for k, v in sd1.items():
        if k.startswith("blocks."):
            idx = int(k.split(".")[1])
            if idx < D1:
                sd2[k] = v.clone()
                copied.append(k)
        elif k.startswith("step_emb."):
            n = v.shape[0]
            assert sd2[k].shape[0] >= n, (k, v.shape, sd2[k].shape)
            sd2[k][:n] = v.clone()
            copied.append(f"{k}[:{n}]")
        elif k in sd2 and tuple(sd2[k].shape) == tuple(v.shape):
            sd2[k] = v.clone()
            copied.append(k)
    m2.load_state_dict(sd2)
    return copied


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="deep,loop_mid,loop_all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--stage1_steps", type=int, default=2000)
    ap.add_argument("--stage2_steps", type=int, default=3000)
    ap.add_argument("--stage1_eval", default="1000,2000")
    ap.add_argument("--stage2_eval", default="300,600,900,1200,1800,2400,3000")
    ap.add_argument("--D1", type=int, default=4)
    ap.add_argument("--D2", type=int, default=8)
    ap.add_argument("--p", type=int, default=12)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--out", default="loop_vs_depth_p12_curriculum_runs.json")
    ap.add_argument("--tag", default="p12_cur4_8")
    args = ap.parse_args()

    out_path = os.path.join(HERE, args.out) if not os.path.isabs(args.out) else args.out
    runs = []
    if os.path.exists(out_path):
        try:
            runs = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            runs = []
    for variant in args.variants.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            if any(x.get("tag") == args.tag and x["variant"] == variant and x["seed"] == seed for x in runs):
                print(f"[{variant} s{seed}] already in runs; skip")
                continue
            print(f"=== curriculum {variant} seed {seed}: D{args.D1} -> D{args.D2} ===", flush=True)
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            (Xtr1, Ytr1), (Xte1, Yte1) = build_data(p=args.p, D=args.D1, seed=args.data_seed, n_rows=args.n_rows,
                                                   n_test=args.n_test, cycle_mode="single")
            Xtr1, Ytr1, Xte1, Yte1 = Xtr1.to(DEV), Ytr1.to(DEV), Xte1.to(DEV), Yte1.to(DEV)
            m1 = PointerModel(p=args.p, seq_len=2 * args.p + 2, D=args.D1, variant=variant, d=args.d,
                              n_heads=args.n_heads, d_ff=args.d_ff, n_experts=args.experts,
                              step_mode="learned").to(DEV)
            ev1 = set(int(x) for x in args.stage1_eval.split(",") if x.strip())
            r1 = train_stage(m1, Xtr1, Ytr1, Xte1, Yte1, args, seed, args.stage1_steps, ev1, 19,
                             f"cur {variant} s{seed} stage1(D{args.D1})")
            print(f"[{variant} s{seed}] stage1 acc {r1['acc_final']:.4f} curve {[(c['step'], round(c['acc'], 3)) for c in r1['acc_curve']]}", flush=True)
            # stage 2
            (Xtr2, Ytr2), (Xte2, Yte2) = build_data(p=args.p, D=args.D2, seed=args.data_seed, n_rows=args.n_rows,
                                                   n_test=args.n_test, cycle_mode="single")
            Xtr2, Ytr2, Xte2, Yte2 = Xtr2.to(DEV), Ytr2.to(DEV), Xte2.to(DEV), Yte2.to(DEV)
            torch.manual_seed(seed * 1000 + 29)        # deterministic init of the new blocks
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed * 1000 + 29)
            m2 = PointerModel(p=args.p, seq_len=2 * args.p + 2, D=args.D2, variant=variant, d=args.d,
                              n_heads=args.n_heads, d_ff=args.d_ff, n_experts=args.experts,
                              step_mode="learned").to(DEV)
            copied = copy_stage1_to_stage2(m1, m2, variant, args.D1, args.D2)
            n_params = sum(q.numel() for q in m2.parameters())
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            ev2 = set(int(x) for x in args.stage2_eval.split(",") if x.strip())
            r2 = train_stage(m2, Xtr2, Ytr2, Xte2, Yte2, args, seed, args.stage2_steps, ev2, 23,
                             f"cur {variant} s{seed} stage2(D{args.D2})")
            peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as fc:
                with torch.no_grad():
                    m2(Xte2[:32])
            flops = float(fc.get_total_flops()) / 32.0
            run = {"tag": args.tag, "variant": variant, "seed": seed, "p": args.p, "D1": args.D1, "D2": args.D2,
                   "d": args.d, "n_params": n_params, "acc_stage1": r1["acc_final"], "acc_stage1_curve": r1["acc_curve"],
                   "acc_stage2": r2["acc_final"], "acc_stage2_curve": r2["acc_curve"],
                   "train_seconds_stage1": r1["train_seconds"], "train_seconds_stage2": r2["train_seconds"],
                   "peak_cuda_mb_stage2": peak_mb, "flops_per_seq_D2": flops,
                   "final_train_loss_stage2": r2["final_train_loss"], "copied_keys": copied}
            runs.append(run)
            json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{variant} s{seed}] stage2 final acc {r2['acc_final']:.4f} curve {[(c['step'], round(c['acc'], 3)) for c in r2['acc_curve']]} params {n_params} FLOPs {flops/1e6:.2f}M", flush=True)

    # aggregate
    agg = {}
    for variant in args.variants.split(","):
        rs = [x for x in runs if x.get("tag") == args.tag and x["variant"] == variant]
        if not rs:
            continue
        A = np.array([x["acc_stage2"] for x in rs], dtype=np.float64)
        agg[variant] = {"n_seeds": len(rs), "seeds": [x["seed"] for x in rs],
                        "acc_final_mean": float(A.mean()),
                        "acc_final_sd": float(A.std(ddof=1)) if len(rs) > 1 else 0.0,
                        "acc_final_per_seed": A.tolist(),
                        "acc_stage1_mean": float(np.mean([x["acc_stage1"] for x in rs])),
                        "params": rs[0]["n_params"], "flops_per_seq_D2": max(x["flops_per_seq_D2"] for x in rs),
                        "train_seconds_stage2": [round(x["train_seconds_stage2"], 1) for x in rs]}
    sum_path = out_path.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(sum_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved", out_path, sum_path)
    for k, a in agg.items():
        print(f"{k}: final {a['acc_final_mean']:.4f}±{a['acc_final_sd']:.4f} per_seed {[round(v,3) for v in a['acc_final_per_seed']]} params {a['params']}")


if __name__ == "__main__":
    main()

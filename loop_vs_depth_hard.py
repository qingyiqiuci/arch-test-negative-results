"""Harder equal-FLOPs control: p=12-state single-cycle pointer chasing, D=8.

Why: D=6/p=8 case saturated after ~1500 steps; external review asked for a
non-saturated task with a real accuracy gap. Here the table has 12 states in a
single 12-cycle (order 12; f^D with D=8 is not identity), prompt length 26,
D=8 block applications per token. Models identical to loop_vs_depth.PointerModel:
  deep     : 8 distinct blocks
  loop_mid : pre + shared mid x 6 + post (3 distinct blocks; step emb)
  loop_all : 1 shared block applied 8 times (step emb)
Every model executes exactly D=8 block applications per token -> equal FLOPs.
Train 2000 steps, bs128, d128, 4 heads, d_ff256, top-1 4 experts; 3 seeds.
Also records intermediate accuracy curve, peak CUDA memory.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_periodicity import DEV
from loop_vs_depth import PointerModel


def random_cycle(p, rng, cycle_mode="single"):
    """Random permutation: single p-cycle, or for p=8 cycle type (5,3) (order 15)."""
    while True:
        vals = list(range(p)); rng.shuffle(vals)
        seen = [False] * p; j = 0; L = 0
        cyc = []
        for i in range(p):
            if not seen[i]:
                j = i; L = 0
                while not seen[j]:
                    seen[j] = True; j = vals[j]; L += 1
                cyc.append(L)
        if cycle_mode == "single" and cyc == [p]:
            return vals
        if cycle_mode == "53" and sorted(cyc) == [3, 5]:
            return vals


def build_data(p=12, D=8, seed=0, n_rows=40000, n_test=2000, cycle_mode="single"):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        f = random_cycle(p, rng, cycle_mode); x0 = rng.randrange(p)
        y = x0
        for _ in range(D):
            y = f[y]
        table = []
        for k in range(p):
            table += [k, f[k]]
        rows.append((table + [x0, p], y))
    rng.shuffle(rows)
    test, train = rows[:n_test], rows[n_test:]
    def pack(rs):
        return (torch.tensor([r[0] for r in rs], dtype=torch.long),
                torch.tensor([r[1] for r in rs], dtype=torch.long))
    return pack(train), pack(test)


def train_one(args, variant, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ytr), (Xte, Yte) = build_data(p=args.p, D=args.D, seed=args.data_seed, n_rows=args.n_rows,
                                       n_test=args.n_test, cycle_mode=args.cycle_mode)
    Xtr, Ytr = Xtr.to(DEV), Ytr.to(DEV); Xte, Yte = Xte.to(DEV), Yte.to(DEV)
    model = PointerModel(p=args.p, seq_len=2 * args.p + 2, D=args.D, variant=variant, d=args.d,
                         n_heads=args.n_heads, d_ff=args.d_ff, n_experts=args.experts,
                         step_mode=args.step_mode).to(DEV)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = Xtr.shape[0]; gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 19)
    t0 = time.time(); losses = []; acc_curve = []
    eval_at = set(int(x) for x in args.eval_at.split(",") if x.strip())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            p = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), generator=gen, device=DEV)
        logits, aux = model(Xtr[bi])
        loss = F.cross_entropy(logits, Ytr[bi]) + args.aux_w * aux
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step in eval_at:
            model.eval()
            with torch.no_grad():
                le = model(Xte)[0]; ae = float((le.argmax(-1) == Yte).float().mean().item())
            acc_curve.append({"step": step, "acc": ae}); model.train()
        if step % 600 == 0 or step == 1:
            print(f"[hard {variant} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
    model.eval()
    with torch.no_grad():
        logits = model(Xte)[0]; acc = float((logits.argmax(-1) == Yte).float().mean().item())
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(Xte[:32])
    flops_per_seq = float(fc.get_total_flops()) / 32.0
    return {"variant": variant, "D": args.D, "p": args.p, "seed": seed, "n_params": n_params,
            "acc": acc, "acc_curve": acc_curve, "peak_cuda_mb": peak_mb,
            "train_seconds": train_s, "final_train_loss": float(np.mean(losses[-50:])),
            "flops_per_seq": flops_per_seq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="deep,loop_mid,loop_all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--p", type=int, default=12)
    ap.add_argument("--D", type=int, default=8)
    ap.add_argument("--cycle_mode", default="single", choices=["single", "53"])
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--step_mode", default="learned", choices=["none", "learned"])
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--eval_at", default="300,600,900,1200,1500,2000")
    ap.add_argument("--out", default="arch_test/loop_vs_depth_hard_runs.json")
    ap.add_argument("--tag", default="lvd_hard")
    args = ap.parse_args()
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for variant in args.variants.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            if any(x.get("tag") == args.tag and x["variant"] == variant and x["seed"] == seed for x in runs):
                continue
            r = train_one(args, variant, seed); r["tag"] = args.tag
            runs.append(r)
            json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[{variant} s{seed}] acc {r['acc']:.4f} curve {[(x['step'],round(x['acc'],3)) for x in r['acc_curve']]} params {r['n_params']} FLOPs {r['flops_per_seq']/1e6:.2f}M peak {r['peak_cuda_mb']:.1f}MB train {r['train_seconds']:.1f}s", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for variant in args.variants.split(","):
        rs = [x for x in tag_runs if x["variant"] == variant]
        if not rs:
            continue
        A = np.array([x["acc_curve"] for x in rs])
        # acc_curve is [seeds, steps, 2]; get acc arrays
        accs = np.array([[a["acc"] for a in r["acc_curve"]] for r in rs])
        steps = [a["step"] for a in rs[0]["acc_curve"]]
        agg[variant] = {"n_seeds": len(rs), "steps": steps,
                        "acc_curve_mean": accs.mean(0).tolist(),
                        "acc_curve_sd": accs.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * accs.shape[1],
                        "acc_final_mean": float(np.mean([x["acc"] for x in rs])),
                        "acc_final_sd": float(np.std([x["acc"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                        "params": rs[0]["n_params"], "flops_per_seq": rs[0]["flops_per_seq"],
                        "peak_cuda_mb_mean": float(np.mean([x["peak_cuda_mb"] for x in rs])),
                        "train_seconds_mean": float(np.mean([x["train_seconds"] for x in rs]))}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: final {a['acc_final_mean']:.4f}±{a['acc_final_sd']:.4f} means " + " ".join(f"{v:.3f}" for v in a["acc_curve_mean"]) + f" params {a['params']} FLOPs {a['flops_per_seq']/1e6:.2f}M peak {a['peak_cuda_mb_mean']:.1f}MB train {a['train_seconds_mean']:.1f}s")


if __name__ == "__main__":
    main()

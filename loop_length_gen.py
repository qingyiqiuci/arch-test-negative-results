"""Experiment #1b: length-dependent target + random vs fixed loop count.

Target depends on K: prompt [x0,a,b,K,SEP] -> f^K(x0), f(x)=(a*x+b) mod 11,
K in 1..10. Here K is part of the input, so the task is "iterate exactly K times".
Training:
  rand : sample K uniformly 1..10 (all K seen)
  fixed: only K=6 rows (model sees loop count 6 only)
Evaluation: for each K=1..10, run the prompt with that K and read the
logit-lens output at cycle K (i.e. forced K loops); accuracy vs f^K(x0).
This tests length generalization / training-loop phase-locking when the target
is non-stationary (unlike #1 where target was fixed n=6 and extra loops plateaued).
Toy proxy; 3-bit? no: 9900 total rows (11*9*10*10), test 990 (99 per K).
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_periodicity import DEV, LoopModel


def build_data(p=11, Ks=tuple(range(1, 11)), seed=0, n_test=990):
    rows = []
    for x0 in range(p):
        for a in range(2, p):
            for b in range(1, p):
                for K in Ks:
                    y = x0
                    for _ in range(K):
                        y = (a * y + b) % p
                    rows.append((x0, a, b, K, y))
    rng = random.Random(seed); rng.shuffle(rows)
    test = rows[:n_test]; train = rows[n_test:]
    Xtr = torch.tensor([[r[0], r[1], r[2], r[3], p] for r in train], dtype=torch.long)
    Ytr = torch.tensor([r[4] for r in train], dtype=torch.long)
    Ktr = torch.tensor([r[3] for r in train], dtype=torch.long)
    Xte = torch.tensor([[r[0], r[1], r[2], r[3], p] for r in test], dtype=torch.long)
    Yte = torch.tensor([r[4] for r in test], dtype=torch.long)
    Kte = torch.tensor([r[3] for r in test], dtype=torch.long)
    return (Xtr, Ytr, Ktr), (Xte, Yte, Kte)


def train_one(args, mode, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ytr, Ktr), (Xte, Yte, Kte) = build_data(p=args.p, seed=args.data_seed, n_test=args.n_test)
    if mode == "fixed":
        m = (Ktr == args.fixed_k)
        Xtr, Ytr, Ktr = Xtr[m], Ytr[m], Ktr[m]
    Xtr, Ytr, Ktr = Xtr.to(DEV), Ytr.to(DEV), Ktr.to(DEV)
    model = LoopModel(p=args.p, seq_len=5, Kmax=args.kmax, d=args.d, n_heads=args.n_heads,
                      d_ff=args.d_ff, n_experts=args.experts, step_mode=args.step_mode, dense=False).to(DEV)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    N = Xtr.shape[0]; gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 19)
    ar = torch.arange(args.bs, device=DEV)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), generator=gen, device=DEV)
        xb = Xtr[bi]; yb = Ytr[bi]
        kk = Ktr[bi].to(DEV) - 1
        out = model(xb)
        logits = out["logits"][kk, ar]     # [B,p] at sampled K cycle
        loss = F.cross_entropy(logits, yb) + args.aux_w * out["aux"]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[len {mode} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    # evaluate per K on test rows of that K; take logits at cycle K
    model.eval()
    acc_by_k, nll_by_k = [], []
    with torch.no_grad():
        for K in range(1, args.kmax + 1):
            m = (Kte == K)
            x = Xte[m].to(DEV); y = Yte[m].to(DEV)
            out = model(x)
            logits = out["logits"][K - 1]      # [n,p]
            acc = (logits.argmax(-1) == y).float().mean().item()
            nll = F.cross_entropy(logits, y).item()
            acc_by_k.append(acc); nll_by_k.append(nll)
    return {"mode": mode, "seed": seed, "n_params": n_params, "n_train": int(N),
            "train_seconds": train_s, "final_train_loss": float(np.mean(losses[-50:])),
            "acc_by_k": acc_by_k, "nll_by_k": nll_by_k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="rand,fixed")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--p", type=int, default=13)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--fixed_k", type=int, default=6)
    ap.add_argument("--n_test", type=int, default=1710)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--step_mode", default="none", choices=["none", "learned"])
    ap.add_argument("--out", default="arch_test/loop_length_gen_runs.json")
    ap.add_argument("--tag", default="lengthgen")
    args = ap.parse_args()
    modes = args.modes.split(","); seeds = [int(s) for s in args.seeds.split(",")]
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for mode in modes:
        for seed in seeds:
            r = train_one(args, mode, seed); r["tag"] = args.tag
            runs = [x for x in runs if not (x.get("tag") == args.tag and x["mode"] == mode and x["seed"] == seed)]
            runs.append(r)
            json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[{mode} s{seed}] acc by K: " + " ".join(f"{v:.3f}" for v in r["acc_by_k"]), flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for mode in sorted(set(r["mode"] for r in tag_runs)):
        rs = [r for r in tag_runs if r["mode"] == mode]
        A = np.array([r["acc_by_k"] for r in rs])
        agg[mode] = {"n_seeds": len(rs), "acc_mean": A.mean(0).tolist(),
                     "acc_sd": A.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * A.shape[1],
                     "acc_per_seed": A.tolist(),
                     "best_cycle_per_seed": (A.argmax(1) + 1).tolist()}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for mode, a in agg.items():
        print(f"\n## {mode}: acc_mean " + " ".join(f"{v:.3f}" for v in a["acc_mean"]))
        print("acc_sd " + " ".join(f"{v:.3f}" for v in a["acc_sd"]))
        print("best K per seed", a["best_cycle_per_seed"])


if __name__ == "__main__":
    main()

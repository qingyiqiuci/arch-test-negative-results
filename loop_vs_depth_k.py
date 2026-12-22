"""Equal-FLOPs control v2: variable-depth pointer chasing (K=3..10) — loop vs deep.

Why: fixed-D=6 pilot saturated (all 1.0). This version asks each model to solve
f^K(x0) for K in {3..10}, reading the answer after exactly K block applications:
  deep     : Dmax=10 distinct blocks, per-layer readout heads; for K use first K blocks+head_K
  loop_mid : pre block + shared mid block applied R=K-2 times + post block (3 distinct blocks);
             learned step embedding for each mid application; total K applications
  loop_all : 1 shared block applied K times (+ step embedding); total K applications
Thus for every K all variants execute the SAME number K of block applications per token
(equal FLOPs), same d/heads/d_ff/experts. Training: 3000 steps, each step samples one K
uniformly from {3..10} for the whole batch (same K stream for all variants/seeds).
Report accuracy by K, mean; params; measured FLOPs at K=6; inference wall-clock at K=6.
Toy proxy; 3 seeds.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_periodicity import DEV, Block, RMSNorm
from loop_vs_depth import random_perm_431


def build_data(Ks=tuple(range(3, 11)), p=8, seed=0, n_rows=40000, n_test=2000):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        f = random_perm_431(p, rng); x0 = rng.randrange(p); K = rng.choice(Ks)
        y = x0
        for _ in range(K):
            y = f[y]
        table = []
        for k in range(p):
            table += [k, f[k]]
        rows.append((table + [x0, p], K, y))
    rng.shuffle(rows)
    test, train = rows[:n_test], rows[n_test:]
    def pack(rs):
        return (torch.tensor([r[0] for r in rs], dtype=torch.long),
                torch.tensor([r[1] for r in rs], dtype=torch.long),
                torch.tensor([r[2] for r in rs], dtype=torch.long))
    return pack(train), pack(test)


class VarDepthModel(nn.Module):
    def __init__(self, p=8, seq_len=18, Kmax=10, variant="deep", d=128, n_heads=4, d_ff=256,
                 n_experts=4, step_mode="learned"):
        super().__init__()
        self.p, self.seq_len, self.Kmax, self.variant = p, seq_len, Kmax, variant
        self.vocab = p + 1; self.sep = p; self.d = d
        self.emb = nn.Embedding(self.vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        if variant == "deep":
            self.blocks = nn.ModuleList([Block(d, n_heads, d_ff, n_experts, dense=False) for _ in range(Kmax)])
            self.heads = nn.ModuleList([nn.Linear(d, p) for _ in range(Kmax)])
        elif variant == "loop_mid":
            self.pre = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.mid = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.post = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.Rmax = Kmax - 2
            self.step_emb = nn.Embedding(self.Rmax + 1, d) if step_mode == "learned" else None
            if self.step_emb is not None:
                nn.init.normal_(self.step_emb.weight, std=0.02)
            self.head = nn.Linear(d, p)
        elif variant == "loop_all":
            self.mid = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.step_emb = nn.Embedding(Kmax + 1, d) if step_mode == "learned" else None
            if self.step_emb is not None:
                nn.init.normal_(self.step_emb.weight, std=0.02)
            self.head = nn.Linear(d, p)
        else:
            raise ValueError(variant)
        self.ln_f = RMSNorm(d)

    def forward(self, idx, K):
        """K: int (same for whole batch). Returns logits [B,p], aux scalar."""
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))[None]
        aux_total = x.new_zeros(())
        def app(blk, z, sv=None):
            z, a, _, _ = blk(z, sv)
            return z, a
        if self.variant == "deep":
            for l in range(K):
                x, a = app(self.blocks[l], x); aux_total = aux_total + a
            logits = self.heads[K - 1](self.ln_f(x[:, -1]))
        elif self.variant == "loop_mid":
            assert K >= 3
            x, a = app(self.pre, x); aux_total = aux_total + a
            for r in range(1, K - 2 + 1):
                sv = self.step_emb(torch.tensor([r], device=idx.device)) if self.step_emb is not None else None
                x, a = app(self.mid, x, sv); aux_total = aux_total + a
            x, a = app(self.post, x); aux_total = aux_total + a
            logits = self.head(self.ln_f(x[:, -1]))
        else:
            for r in range(1, K + 1):
                sv = self.step_emb(torch.tensor([r], device=idx.device)) if self.step_emb is not None else None
                x, a = app(self.mid, x, sv); aux_total = aux_total + a
            logits = self.head(self.ln_f(x[:, -1]))
        return logits, aux_total / float(K)


def train_one(args, variant, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ktr, Ytr), (Xte, Kte, Yte) = build_data(Ks=tuple(range(args.kmin, args.kmax + 1)), seed=args.data_seed,
                                                 n_rows=args.n_rows, n_test=args.n_test)
    Xtr, Ktr, Ytr = Xtr.to(DEV), Ktr.to(DEV), Ytr.to(DEV)
    model = VarDepthModel(p=8, seq_len=18, Kmax=args.kmax, variant=variant, d=args.d, n_heads=args.n_heads,
                          d_ff=args.d_ff, n_experts=args.experts, step_mode=args.step_mode).to(DEV)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = Xtr.shape[0]; gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 19)
    kg = torch.Generator(device=DEV); kg.manual_seed(seed * 77 + 3)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            p = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * p))
        for g in opt.param_groups:
            g["lr"] = lr
        K = int(torch.randint(args.kmin, args.kmax + 1, (1,), generator=kg, device=DEV).item())
        bi = torch.randint(0, N, (args.bs,), generator=gen, device=DEV)
        logits, aux = model(Xtr[bi], K)
        loss = F.cross_entropy(logits, Ytr[bi]) + args.aux_w * aux
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 600 == 0 or step == 1:
            print(f"[lvdK {variant} s{seed}] step {step}/{args.steps} K{K} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    model.eval()
    acc_by_k = []
    with torch.no_grad():
        for K in range(args.kmin, args.kmax + 1):
            m = (Kte == K); x = Xte[m].to(DEV); y = Yte[m].to(DEV)
            logits, _ = model(x, K)
            acc_by_k.append(float((logits.argmax(-1) == y).float().mean().item()))
    # FLOPs at K=6 (32 seqs), inference wall-clock at K=6 (1024 seqs, B=128)
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(Xte[:32].to(DEV), 6)
    flops_per_seq = float(fc.get_total_flops()) / 32.0
    idx = Xte[:1024].to(DEV)
    for i in range(0, 256, 128):
        with torch.no_grad():
            model(idx[i:i + 128], 6)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t1 = time.perf_counter(); reps = 3
    for _ in range(reps):
        for i in range(0, 1024, 128):
            with torch.no_grad():
                model(idx[i:i + 128], 6)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    infer_ms = (time.perf_counter() - t1) * 1000.0 / (1024 * reps)
    return {"variant": variant, "seed": seed, "kmin": args.kmin, "kmax": args.kmax,
            "n_params": n_params, "acc_by_k": acc_by_k, "acc_mean": float(np.mean(acc_by_k)),
            "train_seconds": train_s, "final_train_loss": float(np.mean(losses[-50:])),
            "flops_per_seq_K6": flops_per_seq, "infer_ms_per_seq_K6": infer_ms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="deep,loop_mid,loop_all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--kmin", type=int, default=3)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--step_mode", default="learned", choices=["none", "learned"])
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--out", default="arch_test/loop_vs_depth_k_runs.json")
    ap.add_argument("--tag", default="lvdK_pilot")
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
            print(f"[{variant} s{seed}] acc_by_k " + " ".join(f"{v:.3f}" for v in r["acc_by_k"]) + f" mean {r['acc_mean']:.3f} params {r['n_params']} FLOPs6 {r['flops_per_seq_K6']/1e6:.2f}M train {r['train_seconds']:.1f}s infer6 {r['infer_ms_per_seq_K6']:.3f}ms", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for variant in args.variants.split(","):
        rs = [x for x in tag_runs if x["variant"] == variant]
        if not rs:
            continue
        A = np.array([x["acc_by_k"] for x in rs])
        agg[variant] = {"n_seeds": len(rs), "acc_by_k_mean": A.mean(0).tolist(),
                        "acc_by_k_sd": A.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * A.shape[1],
                        "acc_mean": float(np.mean([x["acc_mean"] for x in rs])),
                        "acc_mean_sd": float(np.std([x["acc_mean"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                        "params": rs[0]["n_params"], "flops_per_seq_K6": rs[0]["flops_per_seq_K6"],
                        "train_seconds_mean": float(np.mean([x["train_seconds"] for x in rs])),
                        "infer_ms_per_seq_K6_mean": float(np.mean([x["infer_ms_per_seq_K6"] for x in rs]))}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: mean {a['acc_mean']:.4f}±{a['acc_mean_sd']:.4f} byK " + " ".join(f"{v:.3f}" for v in a["acc_by_k_mean"]) + f" params {a['params']} FLOPs6 {a['flops_per_seq_K6']/1e6:.2f}M infer6 {a['infer_ms_per_seq_K6_mean']:.3f}ms")


if __name__ == "__main__":
    main()

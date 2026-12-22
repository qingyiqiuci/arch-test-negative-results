"""Experiment #1b-redesign: pointer-chasing iteration with random tables (no algebraic K).

Fixes the p=13 affine confound (a^6=±1 made K=6 special; p=11 K=10 = identity).
Task: random permutation f on 8 states with cycle type (4,3,1) -> order 12, so
f^K is NOT the identity for any K in 1..10 (no globally special K; partial
repetitions only on 3/4-cycles). Table is in the prompt:
  input = [0,f(0),1,f(1),...,7,f(7), x0, SEP]  (18 tokens)
  K is passed separately (K embedding added at SEP position)
  target = f^K(x0), K in 1..10.
Model: 1 shared looped MoE block (LoopModel-style; dense=False top-1, 4 experts);
read logit-lens at cycle K. Training:
  rand : random (table, x0, K) with K uniform 1..10
  fixed: same but only K=6 (so the model never sees target f^K at other K)
Evaluation: per K, test rows of that K; accuracy at cycle K (forced K loops).
Also test learned step embedding vs none. Toy proxy; 3 seeds (pilot 1 seed first).
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_periodicity import DEV, Block, RMSNorm


def random_perm_431(p=8, rng=None):
    """Random permutation on 0..p-1 with cycle lengths sorted == [1,3,4] (order 12)."""
    while True:
        vals = list(range(p)); rng.shuffle(vals)
        # find cycle lengths
        seen = [False] * p; cyc = []
        for i in range(p):
            if not seen[i]:
                j = i; L = 0
                while not seen[j]:
                    seen[j] = True; j = vals[j]; L += 1
                cyc.append(L)
        if sorted(cyc) == [1, 3, 4]:
            return vals


def build_data(p=8, Ks=tuple(range(1, 11)), seed=0, n_rows=40000, n_test=2000):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        f = random_perm_431(p, rng)
        x0 = rng.randrange(p); K = rng.choice(Ks)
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
        X = torch.tensor([r[0] for r in rs], dtype=torch.long)
        K = torch.tensor([r[1] for r in rs], dtype=torch.long)
        Y = torch.tensor([r[2] for r in rs], dtype=torch.long)
        return X, K, Y
    return pack(train), pack(test)


class ChaseModel(nn.Module):
    def __init__(self, p=8, seq_len=18, Kmax=10, d=128, n_heads=4, d_ff=256, n_experts=4,
                 step_mode="none", dense=False):
        super().__init__()
        self.p, self.seq_len, self.Kmax = p, seq_len, Kmax
        self.vocab = p + 1; self.sep = p; self.d = d
        self.emb = nn.Embedding(self.vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        self.k_emb = nn.Embedding(Kmax + 1, d)
        self.block = Block(d, n_heads, d_ff, n_experts, dense=dense)
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, p)
        self.step_mode = step_mode
        if step_mode == "learned":
            self.step_emb = nn.Embedding(Kmax + 1, d)
            nn.init.normal_(self.step_emb.weight, std=0.02)
        else:
            self.step_emb = None

    def forward(self, idx, K):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        # K embedding at SEP position (last token)
        x[:, -1] = x[:, -1] + self.k_emb(K)
        logits = []
        for k in range(1, self.Kmax + 1):
            sv = self.step_emb(torch.tensor([k], device=idx.device)) if self.step_emb is not None else None
            x, aux, route, pr = self.block(x, sv)
            logits.append(self.head(self.ln_f(x[:, -1])))
        return {"logits": torch.stack(logits, 0), "aux": aux}


def train_one(args, mode, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ktr, Ytr), (Xte, Kte, Yte) = build_data(p=args.p, seed=args.data_seed, n_rows=args.n_rows, n_test=args.n_test)
    if mode == "fixed":
        m = (Ktr == args.fixed_k)
        Xtr, Ktr, Ytr = Xtr[m], Ktr[m], Ytr[m]
    Xtr, Ktr, Ytr = Xtr.to(DEV), Ktr.to(DEV), Ytr.to(DEV)
    model = ChaseModel(p=args.p, seq_len=2 * args.p + 2, Kmax=args.kmax, d=args.d, n_heads=args.n_heads,
                       d_ff=args.d_ff, n_experts=args.experts, step_mode=args.step_mode).to(DEV)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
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
        out = model(Xtr[bi], Ktr[bi])
        kk = Ktr[bi] - 1
        loss = F.cross_entropy(out["logits"][kk, ar], Ytr[bi]) + args.aux_w * out["aux"]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[chase {mode} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    model.eval()
    acc_by_k, nll_by_k = [], []
    with torch.no_grad():
        for K in range(1, args.kmax + 1):
            m = (Kte == K)
            x = Xte[m].to(DEV); kt = Kte[m].to(DEV); y = Yte[m].to(DEV)
            out = model(x, kt)
            logits = out["logits"][K - 1]
            acc_by_k.append((logits.argmax(-1) == y).float().mean().item())
            nll_by_k.append(float(F.cross_entropy(logits, y).item()))
    return {"mode": mode, "seed": seed, "n_params": n_params, "n_train": int(N),
            "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
            "acc_by_k": acc_by_k, "nll_by_k": nll_by_k}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="rand,fixed")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--fixed_k", type=int, default=6)
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--step_mode", default="none", choices=["none", "learned"])
    ap.add_argument("--out", default="arch_test/loop_chase_runs.json")
    ap.add_argument("--tag", default="chase_pilot")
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
            if any(x.get("tag") == args.tag and x["mode"] == mode and x["seed"] == seed for x in runs):
                continue
            r = train_one(args, mode, seed); r["tag"] = args.tag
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
                     "acc_per_seed": A.tolist(), "best_cycle_per_seed": (A.argmax(1) + 1).tolist()}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for mode, a in agg.items():
        print(f"\n## {mode}: acc_mean " + " ".join(f"{v:.3f}" for v in a["acc_mean"]))
        print("acc_sd " + " ".join(f"{v:.3f}" for v in a["acc_sd"]))
        print("best K per seed", a["best_cycle_per_seed"])


if __name__ == "__main__":
    main()

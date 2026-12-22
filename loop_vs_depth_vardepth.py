"""#8 follow-up: variable-depth pointer chasing K=3..10, properly conditioned on K.

Why a new script:
  The earlier `loop_vs_depth_k.py` pilot did NOT converge (mean acc ~.36-.40, loss >1.1).
  Inspection shows two task/implementation defects, not a loop-vs-depth result:
    1) K was never given to the model: the prompt contained only table+x0, yet the target
       is f^K(x0), so rows with different K had the same prompt and different labels;
    2) at each step the training loop sampled a batch-level K independently of the rows'
       labels, then called model(X, K) with that unrelated K.
  This script fixes both: K is supplied to every model as a learned K embedding added at
  the SEP position, and batches are drawn from rows whose label was computed with that K.
  All variants still execute exactly K block applications per token for a request of depth K
  (deep: first K blocks + head_K; loop_mid: pre + (K-2) shared middle + post; loop_all:
  1 shared block x K), so FLOPs are equal for every K. K is read from the input prompt;
  computing K blocks is the requested depth, not an oracle that bypasses compute accounting.

Evaluation: accuracy by K, mean over K, params, measured FLOPs at K=6, training time.
Checkpoints are saved so compile / inference-memory benchmarks can reuse them.
Pre-registered read: if all variants learn (mean acc > .80), compare deep vs loop_mid vs
loop_all by K and on mean; otherwise report non-convergence and do not draw a loop conclusion.
Toy proxy; 3 seeds; no AGI claims.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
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


class KVarDepthModel(nn.Module):
    def __init__(self, p=8, seq_len=18, Kmax=10, variant="deep", d=128, n_heads=4, d_ff=256,
                 n_experts=4, step_mode="learned"):
        super().__init__()
        self.p, self.seq_len, self.Kmax, self.variant = p, seq_len, Kmax, variant
        self.vocab = p + 1; self.sep = p; self.d = d
        self.emb = nn.Embedding(self.vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        self.k_emb = nn.Embedding(Kmax + 1, d)       # FIX: K is readable from the prompt
        nn.init.normal_(self.k_emb.weight, std=0.02)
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
        """K: int, same for the whole batch. K conditioning is added at SEP."""
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))[None]
        x = x.clone()
        x[:, -1, :] = x[:, -1, :] + self.k_emb.weight[K]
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


def train_one(args, variant, seed, out_dir):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ktr, Ytr), (Xte, Kte, Yte) = build_data(Ks=tuple(range(args.kmin, args.kmax + 1)), seed=args.data_seed,
                                                 n_rows=args.n_rows, n_test=args.n_test)
    Xtr, Ktr, Ytr = Xtr.to(DEV), Ktr.to(DEV), Ytr.to(DEV)
    Xte, Kte, Yte = Xte.to(DEV), Kte.to(DEV), Yte.to(DEV)
    rows_by_k = {K: (Ktr == K).nonzero(as_tuple=False).squeeze(-1) for K in range(args.kmin, args.kmax + 1)}
    model = KVarDepthModel(p=8, seq_len=18, Kmax=args.kmax, variant=variant, d=args.d, n_heads=args.n_heads,
                           d_ff=args.d_ff, n_experts=args.experts, step_mode=args.step_mode).to(DEV)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 19)
    kg = torch.Generator(device=DEV); kg.manual_seed(seed * 77 + 3)
    t0 = time.time(); losses = []; history = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            pr = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * pr))
        for g in opt.param_groups:
            g["lr"] = lr
        K = int(torch.randint(args.kmin, args.kmax + 1, (1,), generator=kg, device=DEV).item())
        pool = rows_by_k[K]
        bi = pool[torch.randint(0, pool.numel(), (args.bs,), generator=gen, device=DEV)]
        logits, aux = model(Xtr[bi], K)
        loss = F.cross_entropy(logits, Ytr[bi]) + args.aux_w * aux
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 600 == 0 or step == 1:
            print(f"[lvdK2 {variant} s{seed}] step {step}/{args.steps} K{K} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
        if args.eval_at and step in set(int(x) for x in args.eval_at.split(",") if x.strip()):
            model.eval()
            with torch.no_grad():
                accs = []
                for Ke in range(args.kmin, args.kmax + 1):
                    m = (Kte == Ke); lg, _ = model(Xte[m], Ke)
                    accs.append(float((lg.argmax(-1) == Yte[m]).float().mean().item()))
            history.append({"step": step, "acc_by_k": accs, "mean": float(np.mean(accs))})
            print(f"  [eval step {step}] mean {np.mean(accs):.3f} byK " + " ".join(f"{v:.2f}" for v in accs), flush=True)
            model.train()
    train_s = time.time() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
    model.eval()
    acc_by_k = []
    with torch.no_grad():
        for K in range(args.kmin, args.kmax + 1):
            m = (Kte == K); lg, _ = model(Xte[m], K)
            acc_by_k.append(float((lg.argmax(-1) == Yte[m]).float().mean().item()))
    from torch.utils.flop_counter import FlopCounterMode
    kf = 6 if args.kmin <= 6 <= args.kmax else args.kmax
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(Xte[:32], kf)
    flops_per_seq = float(fc.get_total_flops()) / 32.0
    ckpt = out_dir / f"lvd_k2_ckpt_{variant}_s{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "variant": variant, "seed": seed, "config": vars(args)}, ckpt)
    return {"variant": variant, "seed": seed, "kmin": args.kmin, "kmax": args.kmax, "n_params": n_params,
            "acc_by_k": acc_by_k, "acc_mean": float(np.mean(acc_by_k)), "acc_min": float(np.min(acc_by_k)),
            "history": history, "train_seconds": train_s, "final_train_loss": float(np.mean(losses[-50:])),
            "peak_train_cuda_mb": peak_mb, "flops_per_seq_K6": flops_per_seq,
            "ckpt": ckpt.name}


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
    ap.add_argument("--eval_at", default="600,1200,1800,2400")
    ap.add_argument("--out_dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "loop_vs_depth_vardepth_runs.json"))
    ap.add_argument("--tag", default="lvdK2")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(exist_ok=True)
    runs = []
    if os.path.exists(args.out):
        try: runs = json.load(open(args.out, encoding="utf-8"))
        except Exception: runs = []
    for variant in args.variants.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            if any(x.get("tag") == args.tag and x["variant"] == variant and x["seed"] == seed for x in runs):
                continue
            r = train_one(args, variant, seed, out_dir); r["tag"] = args.tag
            runs.append(r)
            json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{variant} s{seed}] mean {r['acc_mean']:.3f} byK " + " ".join(f"{v:.3f}" for v in r["acc_by_k"]) +
                  f" params {r['n_params']} FLOPs6 {r['flops_per_seq_K6']/1e6:.2f}M train {r['train_seconds']:.1f}s", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for variant in args.variants.split(","):
        rs = [x for x in tag_runs if x["variant"] == variant]
        if not rs: continue
        A = np.array([x["acc_by_k"] for x in rs])
        agg[variant] = {"n_seeds": len(rs), "acc_by_k_mean": A.mean(0).tolist(),
                        "acc_by_k_sd": A.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * A.shape[1],
                        "acc_mean": float(np.mean([x["acc_mean"] for x in rs])),
                        "acc_mean_sd": float(np.std([x["acc_mean"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                        "params": rs[0]["n_params"], "flops_per_seq_K6": rs[0]["flops_per_seq_K6"],
                        "train_seconds_mean": float(np.mean([x["train_seconds"] for x in rs]))}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: mean {a['acc_mean']:.4f}±{a['acc_mean_sd']:.4f} byK " + " ".join(f"{v:.3f}" for v in a["acc_by_k_mean"]) + f" params {a['params']} FLOPs6 {a['flops_per_seq_K6']/1e6:.2f}M")


if __name__ == "__main__":
    main()

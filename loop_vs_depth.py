"""Equal-FLOPs control: middle-loop small model vs deeper ordinary Transformer.

Task: pointer chasing on random 8-state permutation table (cycle type 4,3,1);
target f^D(x0) with fixed depth D (no K input). Prompt = table + x0 + SEP (18 tokens).
Models (same d=128, 4 heads, d_ff=256, top-1 4-expert MoE blocks):
  deep     : D distinct blocks
  loop_mid : 1 pre block + 1 shared middle block applied R=D-2 times + 1 post block
             (3 distinct blocks; learned per-iteration step embedding added before
             each middle application) -> total D block applications
  loop_all : 1 shared block applied D times (+ step embedding) -> total D applications
All variants execute exactly D block applications per token -> equal applied FLOPs.
Report: test accuracy, params, measured FLOPs (FlopCounterMode), training time,
inference wall-clock (batch 128, 1024 seqs). Toy proxy; 3 seeds at D=6.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_periodicity import DEV, Block, RMSNorm


def random_perm_431(p=8, rng=None):
    while True:
        vals = list(range(p)); rng.shuffle(vals)
        seen = [False] * p; cyc = []
        for i in range(p):
            if not seen[i]:
                j = i; L = 0
                while not seen[j]:
                    seen[j] = True; j = vals[j]; L += 1
                cyc.append(L)
        if sorted(cyc) == [1, 3, 4]:
            return vals


def build_data(D=6, p=8, seed=0, n_rows=40000, n_test=2000):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_rows):
        f = random_perm_431(p, rng); x0 = rng.randrange(p)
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


class PointerModel(nn.Module):
    def __init__(self, p=8, seq_len=18, D=6, variant="deep", d=128, n_heads=4, d_ff=256,
                 n_experts=4, step_mode="learned"):
        super().__init__()
        self.p, self.seq_len, self.D, self.variant = p, seq_len, D, variant
        self.vocab = p + 1; self.sep = p; self.d = d
        self.emb = nn.Embedding(self.vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        if variant == "deep":
            self.blocks = nn.ModuleList([Block(d, n_heads, d_ff, n_experts, dense=False) for _ in range(D)])
        elif variant == "loop_mid":
            assert D >= 3
            self.R = D - 2
            self.pre = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.mid = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.post = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.step_emb = nn.Embedding(self.R + 1, d) if step_mode == "learned" else None
            if self.step_emb is not None:
                nn.init.normal_(self.step_emb.weight, std=0.02)
        elif variant == "loop_all":
            self.R = D
            self.mid = Block(d, n_heads, d_ff, n_experts, dense=False)
            self.step_emb = nn.Embedding(self.R + 1, d) if step_mode == "learned" else None
            if self.step_emb is not None:
                nn.init.normal_(self.step_emb.weight, std=0.02)
        else:
            raise ValueError(variant)
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, p)

    def forward(self, idx):
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))[None]
        aux_total = x.new_zeros(())
        def app(blk, z, sv=None):
            z, a, _, _ = blk(z, sv)
            return z, a
        if self.variant == "deep":
            for blk in self.blocks:
                x, a = app(blk, x); aux_total = aux_total + a
        elif self.variant == "loop_mid":
            x, a = app(self.pre, x); aux_total = aux_total + a
            for r in range(1, self.R + 1):
                sv = self.step_emb(torch.tensor([r], device=idx.device)) if self.step_emb is not None else None
                x, a = app(self.mid, x, sv); aux_total = aux_total + a
            x, a = app(self.post, x); aux_total = aux_total + a
        else:  # loop_all
            for r in range(1, self.R + 1):
                sv = self.step_emb(torch.tensor([r], device=idx.device)) if self.step_emb is not None else None
                x, a = app(self.mid, x, sv); aux_total = aux_total + a
        logits = self.head(self.ln_f(x[:, -1]))
        return logits, aux_total / max(1, self.D)


def train_one(args, variant, D, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ytr), (Xte, Yte) = build_data(D=D, seed=args.data_seed, n_rows=args.n_rows, n_test=args.n_test)
    Xtr, Ytr = Xtr.to(DEV), Ytr.to(DEV); Xte, Yte = Xte.to(DEV), Yte.to(DEV)
    model = PointerModel(p=8, seq_len=18, D=D, variant=variant, d=args.d, n_heads=args.n_heads,
                         d_ff=args.d_ff, n_experts=args.experts, step_mode=args.step_mode).to(DEV)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = Xtr.shape[0]; gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 19)
    t0 = time.time(); losses = []
    eval_at = set(int(x) for x in args.eval_at.split(",") if x.strip())
    acc_curve = []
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
                logits_ev = model(Xte)[0]
                acc_ev = float((logits_ev.argmax(-1) == Yte).float().mean().item())
            acc_curve.append({"step": step, "acc": acc_ev})
            model.train()
        if step % 600 == 0 or step == 1:
            print(f"[lvd {variant} D{D} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
    model.eval()
    with torch.no_grad():
        logits = model(Xte)[0]
        acc = float((logits.argmax(-1) == Yte).float().mean().item())
    # measured FLOPs (one batch of 32) and wall-clock inference (1024 seqs, B=128)
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            model(Xte[:32])
    flops_per_seq = float(fc.get_total_flops()) / 32.0
    idx = Xte[:1024]
    for i in range(0, 256, 128):
        with torch.no_grad():
            model(idx[i:i + 128])
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t1 = time.perf_counter()
    reps = 3
    for _ in range(reps):
        for i in range(0, 1024, 128):
            with torch.no_grad():
                model(idx[i:i + 128])
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    infer_ms_seq = (time.perf_counter() - t1) * 1000.0 / (1024 * reps)
    return {"variant": variant, "D": D, "seed": seed, "n_params": n_params, "acc": acc,
            "acc_curve": acc_curve, "peak_cuda_mb": peak_mb,
            "train_seconds": train_s, "final_train_loss": float(np.mean(losses[-50:])),
            "flops_per_seq": flops_per_seq, "infer_ms_per_seq": infer_ms_seq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="6")
    ap.add_argument("--variants", default="deep,loop_mid,loop_all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--step_mode", default="learned", choices=["none", "learned"])
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--eval_at", default="")
    ap.add_argument("--out", default="arch_test/loop_vs_depth_runs.json")
    ap.add_argument("--tag", default="lvd_pilot")
    args = ap.parse_args()
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for D in [int(x) for x in args.depths.split(",")]:
        for variant in args.variants.split(","):
            for seed in [int(x) for x in args.seeds.split(",")]:
                if any(x.get("tag") == args.tag and x["variant"] == variant and x["D"] == D and x["seed"] == seed for x in runs):
                    continue
                r = train_one(args, variant, D, seed); r["tag"] = args.tag
                runs.append(r)
                json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"[{variant} D{D} s{seed}] acc {r['acc']:.4f} params {r['n_params']} FLOPs/seq {r['flops_per_seq']/1e6:.2f}M train {r['train_seconds']:.1f}s infer {r['infer_ms_per_seq']:.3f}ms/seq", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for D in [int(x) for x in args.depths.split(",")]:
        for variant in args.variants.split(","):
            rs = [x for x in tag_runs if x["variant"] == variant and x["D"] == D]
            if not rs:
                continue
            agg[f"{variant}_D{D}"] = {"variant": variant, "D": D, "n_seeds": len(rs),
                                      "acc_mean": float(np.mean([x["acc"] for x in rs])),
                                      "acc_sd": float(np.std([x["acc"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                                      "params": rs[0]["n_params"],
                                      "flops_per_seq": rs[0]["flops_per_seq"],
                                      "train_seconds_mean": float(np.mean([x["train_seconds"] for x in rs])),
                                      "infer_ms_per_seq_mean": float(np.mean([x["infer_ms_per_seq"] for x in rs]))}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: acc {a['acc_mean']:.4f}±{a['acc_sd']:.4f} params {a['params']} FLOPs {a['flops_per_seq']/1e6:.2f}M train {a['train_seconds_mean']:.1f}s infer {a['infer_ms_per_seq_mean']:.3f}ms")


if __name__ == "__main__":
    main()

"""Experiment #6: compression-ratio curve with a fixed backbone.

Task: 8 key/value pairs (keys 0..7, random values 0..7) + query q + SEP = 18
tokens; downstream target = 2-hop retrieval v[v[q]] (8 classes).
Inputs are compressed by ratio c = L / M (L=18; c in {1,2,3,6,9}) before a
FIXED 4-layer causal Transformer backbone (d=128, 4 heads, d_ff=256, +CLS token):
  none   : no compression (c=1 baseline)
  avgpool: average embeddings in blocks of c tokens
  learned: per-block linear map from c*d -> d, trained end-to-end
  perceiver: M learned queries cross-attend to all L token embeddings
             (Perceiver/JEPA-style learned latent bottleneck), trained end-to-end
Metric: test CE loss + accuracy vs c (and M = compressed token count before CLS).
Find the knee: how far can we compress before downstream loss/accuracy degrade?
3 seeds per setting; toy proxy; not a language model; no AGI claim.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import DEV, RMSNorm, CausalAttn


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.ln1 = RMSNorm(d); self.attn = CausalAttn(d, n_heads)
        self.ln2 = RMSNorm(d); self.fc1 = nn.Linear(d, d_ff); self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.silu(self.fc1(self.ln2(x))))
        return x


class CompressionModel(nn.Module):
    def __init__(self, vocab=9, d=128, n_layers=4, n_heads=4, d_ff=256, c=2, mode="avgpool",
                 L=18, max_len=64):
        super().__init__()
        assert L % c == 0, (L, c)
        self.mode, self.c, self.M, self.L, self.d = mode, c, L // c, L, d
        self.emb = nn.Embedding(vocab, d)
        self.pos_orig = nn.Embedding(L, d)
        if mode == "avgpool":
            pass
        elif mode == "learned":
            self.fc = nn.Linear(c * d, d)
        elif mode == "perceiver":
            self.queries = nn.Parameter(torch.randn(self.M, d) * 0.02)
            self.cross = nn.MultiheadAttention(d, n_heads, batch_first=True)
            self.cross_ln = nn.LayerNorm(d)
        elif mode == "none":
            pass
        else:
            raise ValueError(mode)
        self.pos_comp = nn.Embedding(self.M + 1, d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, 8)

    def forward(self, idx):
        B, L = idx.shape
        e = self.emb(idx) + self.pos_orig(torch.arange(L, device=idx.device))[None]
        mode = self.mode
        if mode == "none":
            z = e
        elif mode == "avgpool":
            z = e.reshape(B, self.M, self.c, self.d).mean(2)
        elif mode == "learned":
            z = self.fc(e.reshape(B, self.M, self.c * self.d))
        elif mode == "perceiver":
            q = self.queries.unsqueeze(0).expand(B, -1, -1)
            z, _ = self.cross(q, e, e)
            z = self.cross_ln(z + q)
        z = z + self.pos_comp(torch.arange(self.M, device=idx.device))[None]
        z = torch.cat([z, self.cls.expand(B, -1, -1)], dim=1)
        for blk in self.blocks:
            z = blk(z)
        return self.head(self.ln_f(z[:, -1]))


def gen_data(n, seed, device=DEV):
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, 8, size=(n, 8))
    x = np.empty((n, 18), dtype=np.int64)
    for k in range(8):
        x[:, 2 * k] = k
        x[:, 2 * k + 1] = vals[:, k]
    q = rng.integers(0, 8, size=n)
    x[:, 16] = q; x[:, 17] = 8
    ar = np.arange(n)
    s = vals[ar, q]
    u2 = vals[ar, s]
    return torch.tensor(x, dtype=torch.long, device=device), torch.tensor(u2, dtype=torch.long, device=device)


def eval_model(model, X, Y):
    model.eval()
    logits = model(X).float().cpu()
    y = Y.cpu()
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


def train_one(cfg, mode, c, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xtr, Ytr = gen_data(cfg["n_train"], seed=101)
    Xte, Yte = gen_data(cfg["n_test"], seed=202)
    d = cfg["d"]
    model = CompressionModel(vocab=9, d=d, n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                             d_ff=cfg["d_ff"], c=c, mode=mode).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 417 + 11)
    t0 = time.time(); losses = []
    for step in range(1, cfg["steps"] + 1):
        if step <= cfg["warmup"]:
            lr = cfg["lr"] * step / max(1, cfg["warmup"])
        else:
            p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
            lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        logits = model(Xtr[bi])
        loss = F.cross_entropy(logits, Ytr[bi])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[comp {mode} c{c} s{seed}] step {step}/{cfg['steps']} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    loss, acc = eval_model(model, Xte, Yte)
    return {"mode": mode, "c": c, "M": 18 // c, "seed": seed, "n_params": n_params,
            "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
            "test_loss": loss, "test_acc": acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="none:1,avgpool:2,avgpool:3,learned:2,learned:3,perceiver:2,perceiver:3")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--out", default="arch_test/compression_runs.json")
    ap.add_argument("--tag", default="comp_pilot")
    args = ap.parse_args()
    cfg = vars(args); seeds = [int(s) for s in args.seeds.split(",")]
    settings = []
    for s in args.settings.split(","):
        m, c = s.split(":"); settings.append((m, int(c)))
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for mode, c in settings:
        for seed in seeds:
            r = train_one(cfg, mode, c, seed); r["tag"] = args.tag
            runs = [x for x in runs if not (x.get("tag") == args.tag and x["mode"] == mode and x["c"] == c and x["seed"] == seed)]
            runs.append(r)
            json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
            print(f"[{mode} c{c} s{seed}] loss {r['test_loss']:.4f} acc {r['test_acc']:.4f} params {r['n_params']}", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for mode, c in settings:
        rs = [x for x in tag_runs if x["mode"] == mode and x["c"] == c]
        key = f"{mode}_c{c}"
        agg[key] = {"mode": mode, "c": c, "M": 18 // c, "n_seeds": len(rs),
                    "params": rs[0]["n_params"],
                    "loss_mean": float(np.mean([x["test_loss"] for x in rs])),
                    "loss_sd": float(np.std([x["test_loss"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                    "acc_mean": float(np.mean([x["test_acc"] for x in rs])),
                    "acc_sd": float(np.std([x["test_acc"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": cfg, "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, v in agg.items():
        print(f"{k}: M {v['M']} loss {v['loss_mean']:.4f} acc {v['acc_mean']:.4f} params {v['params']}")


if __name__ == "__main__":
    main()

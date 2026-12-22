"""#6b follow-up: EMA-target JEPA-style latent prediction (self-distillation).

#6b's random-target masked latent prediction hurt downstream (jepa_ft < sup_short).
A fairer JEPA-style objective: online compressor sees a masked input; a target
compressor (EMA copy, stop-grad) sees the full input; predictor predicts the
target compressor's latents at the same M positions. Loss = MSE(pred(z_masked), z_full.detach()).
Then attach the fixed backbone and fine-tune (or freeze compressor) on the
supervised 2-hop task; compare to sup_short/sup_long baselines from jepa_compress.py.
Toy proxy; no AGI claims.
"""
import argparse, copy, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compression import CompressionModel, gen_data, eval_model, DEV
from jepa_compress import latents, compressor_params, train_supervised, VALUE_POS, MASK


class LatentPredEMA(nn.Module):
    def __init__(self, d=128, M=3, n_heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(M, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, z):
        B, M, D = z.shape
        q = self.q.unsqueeze(0).expand(B, -1, -1)
        out, _ = self.attn(q, z, z)
        return self.mlp(self.ln(out + q))


def comp_tensors(model):
    ps = []
    for m in compressor_params(model):
        if isinstance(m, nn.Parameter):
            ps.append(m)
        else:
            ps.extend(list(m.parameters()))
    return ps


def mask_values(x, rng):
    B = x.shape[0]
    masked = x.clone()
    pos = torch.tensor(np.stack([rng.choice(8, 4, replace=False) for _ in range(B)]), dtype=torch.long, device=x.device)
    vals = torch.tensor(VALUE_POS, dtype=torch.long, device=x.device)[pos]
    ar = torch.arange(B, device=x.device)[:, None]
    masked[ar, vals] = MASK
    return masked


def train_ema_pre(cfg, model, predictor, tmodel, seed, ema=0.99):
    online = list(model.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(online, lr=cfg["pre_lr"], weight_decay=0.01)
    X, _ = gen_data(cfg["n_train"], seed=101)
    N = X.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 911 + 5)
    rng = np.random.default_rng(seed + 12345)
    t_ps = comp_tensors(tmodel); m_ps = comp_tensors(model)
    t0 = time.time(); losses = []
    for step in range(1, cfg["pre_steps"] + 1):
        if step <= 100:
            lr = cfg["pre_lr"] * step / 100
        else:
            p = (step - 100) / max(1, cfg["pre_steps"] - 100)
            lr = 1e-4 + 0.5 * (cfg["pre_lr"] - 1e-4) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        x = X[bi]
        masked = mask_values(x, rng)
        with torch.no_grad():
            zt = latents(tmodel, x)
        zm = latents(model, masked)
        pred = predictor(zm)
        loss = F.mse_loss(pred, zt.detach())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(online, 1.0); opt.step()
        with torch.no_grad():
            for pt, pm in zip(t_ps, m_ps):
                pt.data.mul_(ema).add_(pm.data, alpha=1 - ema)
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"  [ema pre] step {step}/{cfg['pre_steps']} mse {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    return {"pre_final_mse": float(np.mean(losses[-50:])), "pre_secs": time.time() - t0}


def run_one(cfg, mode, c, cond, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xte, Yte = gen_data(cfg["n_test"], seed=202)
    d = cfg["d"]
    model = CompressionModel(vocab=10, d=d, n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                             d_ff=cfg["d_ff"], c=c, mode=mode).to(DEV)
    predictor = LatentPredEMA(d=d, M=18 // c, n_heads=cfg["n_heads"]).to(DEV)
    tmodel = copy.deepcopy(model)
    for p in tmodel.parameters():
        p.requires_grad = False
    pre = train_ema_pre(cfg, model, predictor, tmodel, seed, ema=cfg["ema"])
    sup = train_supervised(cfg, model, cfg["sup_short"], freeze_compressor=(cond == "ema_frozen"), seed=seed)
    loss, acc = eval_model(model, Xte, Yte)
    return {"mode": mode, "c": c, "M": 18 // c, "cond": cond, "seed": seed,
            "test_loss": loss, "test_acc": acc, **pre, **sup,
            "n_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="perceiver:6,perceiver:9")
    ap.add_argument("--conds", default="ema_ft,ema_frozen")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--pre_steps", type=int, default=1500)
    ap.add_argument("--sup_short", type=int, default=1800)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--pre_lr", type=float, default=1.2e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--out", default="arch_test/jepa_ema_runs.json")
    ap.add_argument("--tag", default="jepa_ema")
    args = ap.parse_args()
    cfg = vars(args); seeds = [int(s) for s in args.seeds.split(",")]
    settings = [(s.split(":")[0], int(s.split(":")[1])) for s in args.settings.split(",")]
    conds = args.conds.split(",")
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for mode, c in settings:
        for cond in conds:
            for seed in seeds:
                if any(x.get("tag") == args.tag and x["mode"] == mode and x["c"] == c and
                       x["cond"] == cond and x["seed"] == seed for x in runs):
                    continue
                r = run_one(cfg, mode, c, cond, seed); r["tag"] = args.tag
                runs.append(r)
                json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"[{mode} c{c} {cond} s{seed}] acc {r['test_acc']:.4f} loss {r['test_loss']:.4f} pre_mse {r['pre_final_mse']:.4f}", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for mode, c in settings:
        for cond in conds:
            rs = [x for x in tag_runs if x["mode"] == mode and x["c"] == c and x["cond"] == cond]
            key = f"{mode}_c{c}_{cond}"
            agg[key] = {"mode": mode, "c": c, "M": 18 // c, "cond": cond, "n_seeds": len(rs),
                        "acc_mean": float(np.mean([x["test_acc"] for x in rs])),
                        "acc_sd": float(np.std([x["test_acc"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                        "loss_mean": float(np.mean([x["test_loss"] for x in rs])),
                        "loss_sd": float(np.std([x["test_loss"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": cfg, "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: acc {a['acc_mean']:.4f}±{a['acc_sd']:.4f} loss {a['loss_mean']:.4f}")


if __name__ == "__main__":
    main()

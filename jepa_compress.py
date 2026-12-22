"""Experiment #6b: JEPA-style predictive pretraining for the compressed front-end.

Task: same synthetic 2-hop table retrieval as #6 (18 tokens, target v[v[q]], 8 classes);
fixed 4-layer d128 backbone; compression c = 18/M.
Front-ends: 'perceiver' (M learned queries cross-attend; failed at c6 in #6) and
'learned' block. Two questions:
  1. Was perceiver c6 only undertrained? Compare sup_short (1800) vs sup_long (3600).
  2. Does a JEPA-style predictive pretraining help?
     Pretrain the compressor (no labels) on MASKED LATENT PREDICTION:
       - randomly mask 4 of the 8 table value tokens (replace with MASK id 9);
       - compressor maps masked input -> M latents z;
       - a predictor (learned position queries cross-attend to z) predicts the
         FROZEN RANDOM TARGET EMBEDDINGS of the masked original tokens;
       - loss = MSE(predicted latent targets, target embeddings).
     Then attach the fixed backbone and train downstream 2-hop classification:
       jepa_ft     : fine-tune pretrained compressor + backbone
       jepa_frozen : freeze pretrained compressor; train backbone/head only
     Baselines: sup_short (1800) and sup_long (3600) supervised-from-scratch.
Toy proxy; target is a frozen random embedding, not EMA/teacher network; no AGI claims.
"""
import argparse, copy, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compression import CompressionModel, gen_data, eval_model, DEV

MASK = 9
VALUE_POS = [1, 3, 5, 7, 9, 11, 13, 15]   # value slots for keys 0..7


class LatentPredictor(nn.Module):
    def __init__(self, d=128, n_heads=4, L=18):
        super().__init__()
        self.pos_q = nn.Parameter(torch.randn(L, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, d)

    def forward(self, z):
        B = z.shape[0]
        q = self.pos_q.unsqueeze(0).expand(B, -1, -1)
        out, _ = self.attn(q, z, z)
        return self.head(self.ln(out + q))


def compressor_params(model):
    ps = [model.emb, model.pos_orig]
    if model.mode == "perceiver":
        ps += [model.queries, model.cross, model.cross_ln]
    elif model.mode == "learned":
        ps += [model.fc]
    return ps


def backbone_params(model):
    ps = [model.pos_comp, model.cls, model.ln_f, model.head] + list(model.blocks)
    return ps


def latents(model, idx):
    B, L = idx.shape
    e = model.emb(idx) + model.pos_orig(torch.arange(L, device=idx.device))[None]
    if model.mode == "perceiver":
        q = model.queries.unsqueeze(0).expand(B, -1, -1)
        z, _ = model.cross(q, e, e)
        z = model.cross_ln(z + q)
    elif model.mode == "learned":
        z = model.fc(e.reshape(B, model.M, model.c * model.d))
    else:
        z = e
    return z


def mask_values(x, mask_pos, rng):
    """x [B,18] long. Mask 4 value slots per row (positions 1,3,..15)."""
    B = x.shape[0]
    masked = x.clone()
    pos = torch.tensor(np.stack([rng.choice(8, 4, replace=False) for _ in range(B)]), dtype=torch.long, device=x.device)
    vals = torch.tensor(VALUE_POS, dtype=torch.long, device=x.device)[pos]     # [B,4]
    ar = torch.arange(B, device=x.device)[:, None]
    masked[ar, vals] = MASK
    return masked, vals


def train_predictive(cfg, model, predictor, target_emb, seed):
    opt = torch.optim.AdamW(list(model.parameters()) + list(predictor.parameters()), lr=cfg["pre_lr"], weight_decay=0.01)
    X, _ = gen_data(cfg["n_train"], seed=101)
    N = X.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 911 + 5)
    rng = np.random.default_rng(seed + 12345)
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
        masked, vals = mask_values(x, None, rng)
        z = latents(model, masked)
        pred = predictor(z)                                    # [B,18,D]
        ar = torch.arange(x.shape[0], device=DEV)[:, None]
        tgt = target_emb(x[ar, vals])                          # [B,4,D] frozen
        pr = pred[ar, vals]
        loss = F.mse_loss(pr, tgt)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(predictor.parameters()), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"  [pre] step {step}/{cfg['pre_steps']} mse {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    return {"pre_final_mse": float(np.mean(losses[-50:])), "pre_secs": time.time() - t0}


def train_supervised(cfg, model, steps, freeze_compressor=False, seed=0):
    if freeze_compressor:
        for mod in compressor_params(model):
            if isinstance(mod, nn.Parameter):
                mod.requires_grad = False
            else:
                for p in mod.parameters():
                    p.requires_grad = False
    else:
        for p in model.parameters():
            p.requires_grad = True
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["wd"])
    Xtr, Ytr = gen_data(cfg["n_train"], seed=101)
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 417 + 11)
    t0 = time.time(); losses = []
    for step in range(1, steps + 1):
        if step <= 100:
            lr = cfg["lr"] * step / 100
        else:
            p = (step - 100) / max(1, steps - 100)
            lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        logits = model(Xtr[bi])
        loss = F.cross_entropy(logits, Ytr[bi])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 600 == 0 or step == 1:
            print(f"  [sup] step {step}/{steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    return {"sup_final_loss": float(np.mean(losses[-50:])), "sup_secs": time.time() - t0}


def run_one(cfg, mode, c, cond, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xte, Yte = gen_data(cfg["n_test"], seed=202)
    d = cfg["d"]
    if cond == "sup_short":
        model = CompressionModel(vocab=10, d=d, n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                                 d_ff=cfg["d_ff"], c=c, mode=mode).to(DEV)
        rs = train_supervised(cfg, model, cfg["sup_short"], freeze_compressor=False, seed=seed)
    elif cond == "sup_long":
        model = CompressionModel(vocab=10, d=d, n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                                 d_ff=cfg["d_ff"], c=c, mode=mode).to(DEV)
        rs = train_supervised(cfg, model, cfg["sup_long"], freeze_compressor=False, seed=seed)
    else:  # jepa_ft / jepa_frozen
        model = CompressionModel(vocab=10, d=d, n_layers=cfg["n_layers"], n_heads=cfg["n_heads"],
                                 d_ff=cfg["d_ff"], c=c, mode=mode).to(DEV)
        predictor = LatentPredictor(d=d, n_heads=cfg["n_heads"], L=18).to(DEV)
        target_emb = nn.Embedding(10, d).to(DEV)
        nn.init.normal_(target_emb.weight, mean=0.0, std=1.0)
        target_emb.requires_grad_(False)
        pre = train_predictive(cfg, model, predictor, target_emb, seed)
        sup = train_supervised(cfg, model, cfg["sup_short"], freeze_compressor=(cond == "jepa_frozen"), seed=seed)
        rs = {**pre, **sup}
    loss, acc = eval_model(model, Xte, Yte)
    rs.update({"mode": mode, "c": c, "M": 18 // c, "cond": cond, "seed": seed,
               "test_loss": loss, "test_acc": acc,
               "n_params": sum(p.numel() for p in model.parameters()),
               "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)})
    return rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", default="perceiver:6,perceiver:9")
    ap.add_argument("--conds", default="sup_short,sup_long,jepa_ft,jepa_frozen")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--pre_steps", type=int, default=1500)
    ap.add_argument("--sup_short", type=int, default=1800)
    ap.add_argument("--sup_long", type=int, default=3600)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--pre_lr", type=float, default=1.2e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--out", default="arch_test/jepa_compress_runs.json")
    ap.add_argument("--tag", default="jepa_pilot")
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
                runs = [x for x in runs if not (x.get("tag") == args.tag and x["mode"] == mode and x["c"] == c and x["cond"] == cond and x["seed"] == seed)]
                runs.append(r)
                json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"[{mode} c{c} {cond} s{seed}] acc {r['test_acc']:.4f} loss {r['test_loss']:.4f} secs {r.get('pre_secs',0)+r.get('sup_secs',0):.1f}", flush=True)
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
                        "loss_sd": float(np.std([x["test_loss"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0,
                        "params": rs[0]["n_params"] if rs else None,
                        "trainable_params": rs[0].get("trainable_params") if rs else None}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": cfg, "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: acc {a['acc_mean']:.4f}±{a['acc_sd']:.4f} loss {a['loss_mean']:.4f}")


if __name__ == "__main__":
    main()

"""Experiment #5: early exit with per-layer exit heads and KV copy/projection.

Synthetic autoregressive task with mixed-difficulty tokens (T=20):
  x[0..7] random in 0..9.
  for i=7..18:
    if i even (easy): x[i+1] = (x[i] + 1) mod 10
    if i odd  (hard): x[i+1] = (x[i-5] + x[i-7]) mod 10
  predict x[i+1] from x[:i+1]. Easy tokens are local; hard tokens need long-range
  attention. Metrics are computed on target positions i=8..18 (6 easy / 5 hard).

Model: L-layer causal Transformer (d=96, 4 heads, d_ff=192) with a separate
linear exit head at every layer; all exit heads are trained with CE (plus final
head). At inference, tokens exit independently when their exit-head confidence
>= threshold. For later layers, exited tokens' K/V are handled by:
  copy  : raw K/V from the exit layer are reused at deeper layers
  proj  : later layers project the exit-layer hidden through their own K/V
          projections (no attention/MLP for exited tokens)
  zero  : zero K/V (control)
Compare against full-depth (all layers) at same threshold sweep.
Toy proxy; 3 seeds; not a language model; no AGI claims.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class MHSA(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.d, self.h, self.hd = d, n_heads, d // n_heads
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.h, self.hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d)); self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.ln1 = RMSNorm(d); self.attn = MHSA(d, n_heads)
        self.ln2 = RMSNorm(d); self.fc1 = nn.Linear(d, d_ff); self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.silu(self.fc1(self.ln2(x))))
        return x


class EarlyExitLM(nn.Module):
    def __init__(self, vocab=10, d=96, n_layers=6, n_heads=4, d_ff=192, max_len=24):
        super().__init__()
        self.vocab, self.d, self.L, self.h, self.hd = vocab, d, n_layers, n_heads, d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.exit_heads = nn.ModuleList([nn.Linear(d, vocab) for _ in range(n_layers)])

    def forward_full(self, idx):
        B, T = idx.shape
        h = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        logits = []
        hiddens = []
        for l, blk in enumerate(self.blocks):
            h = blk(h)
            hiddens.append(h)
            logits.append(self.exit_heads[l](self.ln_f(h)))
        return torch.stack(logits, 0), torch.stack(hiddens, 0)

    @torch.no_grad()
    def forward_early(self, idx, mode="copy", threshold=0.9):
        """Layer-wise token early exit with KV copy/proj/zero. Returns logits [B,T,V], exit_layer [B,T]."""
        B, T = idx.shape
        L, H, hd, D = self.L, self.h, self.hd, self.d
        h = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        exited = torch.zeros(B, T, dtype=torch.bool, device=idx.device)
        stored_k = torch.zeros(B, T, H, hd, device=idx.device)
        stored_v = torch.zeros(B, T, H, hd, device=idx.device)
        stored_h = torch.zeros(B, T, D, device=idx.device)
        exit_layer = torch.full((B, T), L - 1, dtype=torch.long, device=idx.device)
        logits_out = torch.zeros(B, T, self.vocab, device=idx.device)
        for l, blk in enumerate(self.blocks):
            hn = blk.ln1(h)
            q_bt = blk.attn.q_proj(hn).view(B, T, H, hd)
            k_bt = blk.attn.k_proj(hn).view(B, T, H, hd)
            v_bt = blk.attn.v_proj(hn).view(B, T, H, hd)
            if l > 0 and exited.any():
                if mode == "copy":
                    ke = stored_k[exited].clone(); ve = stored_v[exited].clone()
                elif mode == "zero":
                    ke = torch.zeros_like(stored_k[exited]); ve = torch.zeros_like(stored_v[exited])
                elif mode == "proj":
                    he = blk.ln1(stored_h[exited])
                    ke = blk.attn.k_proj(he).view(-1, H, hd)
                    ve = blk.attn.v_proj(he).view(-1, H, hd)
                else:
                    raise ValueError(mode)
                k_bt = k_bt.clone(); v_bt = v_bt.clone()
                k_bt[exited] = ke; v_bt[exited] = ve
            q = q_bt.transpose(1, 2); k = k_bt.transpose(1, 2); v = v_bt.transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).contiguous().view(B, T, D)
            h_new = h + blk.attn.o_proj(a)
            h_new = h_new + blk.fc2(F.silu(blk.fc1(blk.ln2(h_new))))
            h = torch.where(exited.unsqueeze(-1), h, h_new)
            logits_l = self.exit_heads[l](self.ln_f(h))
            if l < L - 1:
                conf = F.softmax(logits_l.float(), dim=-1).max(-1).values
                newly = (~exited) & (conf >= threshold)
                exit_layer[newly] = l
                logits_out[newly] = logits_l[newly]
                stored_k[newly] = k_bt[newly]
                stored_v[newly] = v_bt[newly]
                stored_h[newly] = h_new[newly]
                exited = exited | newly
            else:
                newly = ~exited
                exit_layer[newly] = L - 1
                logits_out[newly] = logits_l[newly]
                exited = exited | newly
        return logits_out, exit_layer


def gen_lm(n, T=20, vocab=10, seed=0, device=DEV):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T), dtype=np.int64)
    x[:, :8] = rng.integers(0, vocab, size=(n, 8))
    for i in range(7, T - 1):
        if i % 2 == 0:
            x[:, i + 1] = (x[:, i] + 1) % vocab
        else:
            x[:, i + 1] = (x[:, i - 5] + x[:, i - 7]) % vocab
    types = np.array([0 if i % 2 == 0 else 1 for i in range(T - 1)])  # target position i -> predicts x[i+1]
    # easy=0, hard=1; only evaluate positions i=8..18
    return torch.tensor(x, dtype=torch.long, device=device), types


def train_one(cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xtr, _ = gen_lm(cfg["n_train"], T=cfg["T"], seed=101)
    Xte, types = gen_lm(cfg["n_test"], T=cfg["T"], seed=202)
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
                        max_len=cfg["T"] + 2).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 313 + 7)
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
        x = Xtr[bi]
        logits, _ = model.forward_full(x[:, :-1])
        tgt = x[:, 1:]
        ce_final = F.cross_entropy(logits[-1].reshape(-1, 10), tgt.reshape(-1))
        ce_exits = mean_exit_ce(logits[:-1], tgt)
        loss = ce_final + cfg["aux_w"] * ce_exits
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 400 == 0 or step == 1:
            print(f"[exit s{seed}] step {step}/{cfg['steps']} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    model.eval()
    # full per-layer / full-depth accuracy on eval positions 8..18
    Xte_in = Xte[:, :-1].contiguous(); tgt = Xte[:, 1:].contiguous()
    logits_full, _ = model.forward_full(Xte_in)
    pe = torch.arange(8, cfg["T"] - 1)        # eval target positions i=8..18
    te = types[pe]                             # [11]
    eval_logits = logits_full[:, :, pe, :].float().cpu()   # [L,B,ne,V]
    gold = tgt[:, pe].cpu()
    layer_easy, layer_hard, layer_all = [], [], []
    for l in range(cfg["L"]):
        pred = eval_logits[l].argmax(-1)
        ok = (pred == gold)
        layer_easy.append(float(ok[:, te == 0].float().mean()))
        layer_hard.append(float(ok[:, te == 1].float().mean()))
        layer_all.append(float(ok.float().mean()))
    full_pred = eval_logits[-1].argmax(-1); full_ok = (full_pred == gold)
    res = {"seed": seed, "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
           "full_acc": float(full_ok.float().mean()),
           "full_easy": float(full_ok[:, te == 0].float().mean()),
           "full_hard": float(full_ok[:, te == 1].float().mean()),
           "layer_easy": layer_easy, "layer_hard": layer_hard, "layer_all": layer_all,
           "thresholds": []}
    # threshold sweep for modes
    for mode in cfg["modes"].split(","):
        for thr in cfg["thresholds"]:
            logits_e, exit_layer = model.forward_early(Xte_in, mode=mode, threshold=thr)
            pred = logits_e[:, pe, :].float().cpu().argmax(-1)
            ok = (pred == gold)
            el = exit_layer.cpu().float() + 1.0     # 1-based layers
            res["thresholds"].append({
                "mode": mode, "threshold": float(thr),
                "acc": float(ok.float().mean()),
                "easy_acc": float(ok[:, te == 0].float().mean()),
                "hard_acc": float(ok[:, te == 1].float().mean()),
                "avg_layers_eval": float(el[:, pe].mean()),
                "avg_layers_all": float(el.mean()),
                "frac_exit_before_last": float((exit_layer.cpu() < cfg["L"] - 1).float().mean()),
                "easy_avg_layers": float(el[:, pe][:, te == 0].mean()),
                "hard_avg_layers": float(el[:, pe][:, te == 1].mean()),
            })
    return res


def mean_exit_ce(logits, tgt):
    # logits [L-1,B,T,V], tgt [B,T]
    Lm, B, T, V = logits.shape
    ce = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1).repeat(Lm), reduction="none")
    return ce.view(Lm, B, T).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=192)
    ap.add_argument("--aux_w", type=float, default=0.5)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--thresholds", default="0.5,0.7,0.8,0.9,0.95,0.99")
    ap.add_argument("--modes", default="copy,proj,zero")
    ap.add_argument("--out", default="arch_test/early_exit_runs.json")
    ap.add_argument("--tag", default="exit_main")
    args = ap.parse_args()
    cfg = vars(args); seeds = [int(s) for s in args.seeds.split(",")]
    cfg["thresholds"] = [float(x) for x in args.thresholds.split(",")]
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for seed in seeds:
        r = train_one(cfg, seed); r["tag"] = args.tag
        runs = [x for x in runs if not (x.get("tag") == args.tag and x["seed"] == seed)]
        runs.append(r)
        json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[s{seed}] full {r['full_acc']:.4f} easy {r['full_easy']:.4f} hard {r['full_hard']:.4f}", flush=True)
        print("  layer_all:", [round(x, 3) for x in r["layer_all"]], flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {"n_seeds": len(tag_runs), "full_acc": float(np.mean([r["full_acc"] for r in tag_runs])),
           "full_easy": float(np.mean([r["full_easy"] for r in tag_runs])),
           "full_hard": float(np.mean([r["full_hard"] for r in tag_runs])),
           "layer_easy_mean": np.array([r["layer_easy"] for r in tag_runs]).mean(0).tolist(),
           "layer_hard_mean": np.array([r["layer_hard"] for r in tag_runs]).mean(0).tolist(),
           "layer_all_mean": np.array([r["layer_all"] for r in tag_runs]).mean(0).tolist(),
           "sweep": {}}
    combos = sorted({(q["mode"], q["threshold"]) for r in tag_runs for q in r["thresholds"]})
    for mode, thr in combos:
        vals = [q for r in tag_runs for q in r["thresholds"] if q["mode"] == mode and q["threshold"] == thr]
        agg["sweep"][f"{mode}@{thr}"] = {k: float(np.mean([v[k] for v in vals])) for k in
                                         ("acc", "easy_acc", "hard_acc", "avg_layers_eval", "avg_layers_all",
                                          "frac_exit_before_last", "easy_avg_layers", "hard_avg_layers")}
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": cfg, "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    print("FULL", agg["full_acc"], "easy", agg["full_easy"], "hard", agg["full_hard"])
    for k, v in agg["sweep"].items():
        print(f"{k}: acc {v['acc']:.4f} easy {v['easy_acc']:.4f} hard {v['hard_acc']:.4f} avgL {v['avg_layers_all']:.2f}/{v['avg_layers_eval']:.2f} exit<last {v['frac_exit_before_last']:.3f}")


if __name__ == "__main__":
    main()

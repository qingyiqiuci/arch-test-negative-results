"""Experiment #2 of the architecture validation plan: Loop + MoE routing.

Question: does per-loop MoE routing change correlate with quality improvement,
and does forcing later loops to reuse the loop-1 expert set hurt quality?

Toy proxy built for comparability with Experiment #1:
  - task: x0, a, b, n, SEP -> f^n(x0), f(x)=(a*x+b) mod 11, n=6, Kmax=10
  - model: 1 shared Transformer block looped K times, top-2 MoE (4 experts)
  - training: K ~ U{6..10}; 3 seeds
  - evaluations:
      * natural routing: logit-lens acc per K, route overlaps, correlations
      * forced reuse: for K>=2, reuse loop-1 top-2 per-token experts (inference only)
  - probe: per-loop top-k expert overlap at SEP token and all tokens;
           cycle-level overlap vs delta accuracy; example-level churn vs gain;
           natural vs forced-reuse quality curves.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop_periodicity import (DEV, RMSNorm, CausalSelfAttention, Expert, build_task)


# ----------------------------------------------------------------------------- top-k MoE
class TopKMoE(nn.Module):
    def __init__(self, d, d_ff, n_experts=4, topk=2, shared_expert=False):
        super().__init__()
        self.n_experts = n_experts
        self.topk = topk
        self.experts = nn.ModuleList([Expert(d, d_ff) for _ in range(n_experts)])
        self.router = nn.Linear(d, n_experts, bias=True)
        self.shared_expert = shared_expert

    def forward(self, x, forced=None):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        logits = self.router(xf)
        probs = F.softmax(logits.float(), dim=-1)            # [BT,E]
        if forced is None:
            top = probs.topk(self.topk, dim=-1).indices      # [BT,k]
        else:
            top = forced.reshape(-1, self.topk).long()
        w = probs.gather(-1, top)                            # [BT,k]
        w = w / (w.sum(-1, keepdim=True) + 1e-9)             # normalize selected gates
        ys = torch.stack([e(xf) for e in self.experts], dim=0)  # [E,BT,D]
        out = torch.zeros_like(xf)
        for j in range(self.topk):
            sel = F.one_hot(top[:, j], self.n_experts).float().permute(1, 0).unsqueeze(-1)  # [E,BT,1]
            out = out + (ys * sel).sum(0) * w[:, j:j + 1]
        # load-balance aux: fraction of tokens selecting expert e (among top-k) * mean router prob
        counts = torch.zeros(self.n_experts, device=x.device, dtype=probs.dtype)
        for j in range(self.topk):
            counts = counts + F.one_hot(top[:, j], self.n_experts).float().sum(0)
        frac = counts / (xf.shape[0] * self.topk)
        aux = self.n_experts * (frac * probs.mean(0)).sum()
        route = top.view(B, T, self.topk)
        return out.view(B, T, D), aux, route, probs.view(B, T, self.n_experts)


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff, n_experts=4, topk=2):
        super().__init__()
        self.ln1 = RMSNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.ln2 = RMSNorm(d)
        self.moe = TopKMoE(d, d_ff, n_experts, topk)

    def forward(self, x, step_vec=None, forced=None):
        h = x + step_vec[:, None, :] if step_vec is not None else x
        x = x + self.attn(self.ln1(h))
        out, aux, route, probs = self.moe(self.ln2(x), forced=forced)
        x = x + out
        return x, aux, route, probs


class LoopModel(nn.Module):
    def __init__(self, p, seq_len, Kmax, d=192, n_heads=4, d_ff=256,
                 n_experts=4, topk=2):
        super().__init__()
        self.p, self.seq_len, self.Kmax = p, seq_len, Kmax
        self.vocab = p + 1
        self.sep = p
        self.d = d
        self.emb = nn.Embedding(self.vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        self.block = Block(d, n_heads, d_ff, n_experts, topk)
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, p)

    def forward(self, idx, force_mode="none", return_states=True):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.emb(idx) + self.pos(pos)[None]
        states, logits, routes, probs, auxes = [], [], [], [], []
        saved = []
        for k in range(1, self.Kmax + 1):
            forced = saved[0] if (force_mode == "loop1" and k > 1) else None
            x, aux, route, pr = self.block(x, forced=forced)
            auxes.append(aux)
            hsep = x[:, -1]
            if return_states:
                states.append(hsep)
            logits.append(self.head(self.ln_f(hsep)))
            routes.append(route[:, -1])          # SEP routes [B,k]
            probs.append(pr[:, -1])
            saved.append(route)
        return {
            "logits": torch.stack(logits, 0),
            "states": torch.stack(states, 0) if return_states else None,
            "routes_sep": torch.stack(routes, 0),        # [K,B,k]
            "probs_sep": torch.stack(probs, 0),          # [K,B,E]
            "routes_all": torch.stack(saved, 0),         # [K,B,T,k]
            "aux": torch.stack(auxes).mean(),
        }


# ----------------------------------------------------------------------------- stats helpers
def _rank(v):
    v = np.asarray(v, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(v)) + 1
    # average ties
    i = 0
    while i < len(v):
        j = i + 1
        while j < len(v) and v[order[j]] == v[order[i]]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(_rank(x), _rank(y))


def jaccard_sets(a, b):
    """a,b: [B,k] int expert indices. Return Jaccard [B]."""
    inter = (a.unsqueeze(2) == b.unsqueeze(1)).any(-1).sum(-1).float()
    union = 2 * a.shape[1] - inter
    return inter / union.clamp_min(1e-9)


# ----------------------------------------------------------------------------- evaluation
def evaluate(model, data, Kmax, p, force_mode="none"):
    model.eval()
    X = data["X"].to(DEV); Y = data["Y"].to(DEV)
    with torch.no_grad():
        out = model(X, force_mode=force_mode)
    logits = out["logits"].float()             # [K,B,p]
    K, B, _ = logits.shape
    logp = F.log_softmax(logits, -1)
    probs = logp.exp()
    ar = torch.arange(B, device=DEV)
    nll = (-logp[..., ar, Y]).cpu().numpy()
    top1 = logits.argmax(-1).cpu().numpy()      # [K,B]
    y = Y.cpu().numpy()
    acc = (top1 == y[None]).mean(1)             # [K]
    acc_ex = (top1 == y[None])                  # [K,B]
    ent = (-(probs * logp).sum(-1)).mean(1).cpu().numpy()
    top1p = probs.max(-1).values.mean(1).cpu().numpy()

    routes_sep = out["routes_sep"].cpu()        # [K,B,topk]
    routes_all = out["routes_all"].cpu()        # [K,B,T,topk]
    topk = routes_sep.shape[-1]
    # overlaps at SEP
    jac_sep_adj = []
    for k in range(K - 1):
        jac_sep_adj.append(float(jaccard_sets(routes_sep[k], routes_sep[k + 1]).mean()))
    jac_sep_from1 = []
    for k in range(1, K):
        jac_sep_from1.append(float(jaccard_sets(routes_sep[0], routes_sep[k]).mean()))
    # overlaps across all tokens
    jac_all_adj = []
    for k in range(K - 1):
        a = routes_all[k].reshape(-1, topk); b = routes_all[k + 1].reshape(-1, topk)
        jac_all_adj.append(float(jaccard_sets(a, b).mean()))
    # expert usage (all tokens, each loop)
    usage = []
    for k in range(K):
        r = routes_all[k].reshape(-1, topk)
        cnt = torch.zeros(model.block.moe.n_experts)
        for j in range(topk):
            cnt += F.one_hot(r[:, j], model.block.moe.n_experts).float().sum(0).cpu()
        usage.append((cnt / r.shape[0]).tolist())
    usage = np.array(usage).T                  # [E,K]
    # route entropy of normalized top-k weights at SEP
    pr_sep = out["probs_sep"].float().cpu().numpy()  # [K,B,E]
    rent = []
    for k in range(K):
        r = routes_sep[k].numpy()
        p = np.take_along_axis(pr_sep[k], r, axis=1)
        p = p / (p.sum(1, keepdims=True) + 1e-12)
        rent.append(float((-(p * np.log(p + 1e-12)).sum(1)).mean()))
    # cycle-level correlation: overlap(k,k+1) vs acc[k+1]-acc[k]
    accg = np.diff(acc)
    corr_cycle = {"pearson": pearson(jac_sep_adj, accg), "spearman": spearman(jac_sep_adj, accg),
                  "n": int(len(accg)), "overlaps": jac_sep_adj, "acc_gains": accg.tolist()}
    # example-level churn vs gains
    jac_ex = torch.stack([jaccard_sets(routes_sep[k], routes_sep[k + 1]) for k in range(K - 1)], 0).numpy()  # [K-1,B]
    churn_ex = 1.0 - jac_ex.mean(0)             # [B]
    gain_1_4 = acc_ex[3].astype(float) - acc_ex[0].astype(float)
    gain_1_3 = acc_ex[2].astype(float) - acc_ex[0].astype(float)
    gain_2_4 = acc_ex[3].astype(float) - acc_ex[1].astype(float)
    corr_ex = {
        "churn_mean_vs_gain_1_to_4": {"pearson": pearson(churn_ex, gain_1_4), "spearman": spearman(churn_ex, gain_1_4)},
        "churn_mean_vs_gain_1_to_3": {"pearson": pearson(churn_ex, gain_1_3), "spearman": spearman(churn_ex, gain_1_3)},
        "churn_mean_vs_gain_2_to_4": {"pearson": pearson(churn_ex, gain_2_4), "spearman": spearman(churn_ex, gain_2_4)},
        "churn_1_2_vs_gain_1_to_3": {"pearson": pearson(1.0 - jac_ex[0], gain_1_3), "spearman": spearman(1.0 - jac_ex[0], gain_1_3)},
        "churn_2_3_vs_gain_2_to_4": {"pearson": pearson(1.0 - jac_ex[1], gain_2_4), "spearman": spearman(1.0 - jac_ex[1], gain_2_4)},
        "churn_mean_mean": float(churn_ex.mean()), "churn_1_2_mean": float((1 - jac_ex[0]).mean()),
        "gain_1_to_4_mean": float(gain_1_4.mean()), "gain_1_to_3_mean": float(gain_1_3.mean()),
    }
    # gain by top/bottom half churn (example-level)
    med = np.median(churn_ex)
    hi = churn_ex >= med; lo = ~hi
    corr_ex["gain_1_to_4_hi_churn"] = float(gain_1_4[hi].mean()) if hi.any() else None
    corr_ex["gain_1_to_4_lo_churn"] = float(gain_1_4[lo].mean()) if lo.any() else None
    return {
        "n_eval": int(B),
        "curves": {
            "acc": [float(v) for v in acc],
            "nll": [float(v) for v in nll.mean(1)],
            "entropy": [float(v) for v in ent],
            "top1p": [float(v) for v in top1p],
            "acc_per_example": acc_ex.astype(float).T.tolist(),
        },
        "routing": {
            "n_experts": int(model.block.moe.n_experts),
            "topk": int(topk),
            "jaccard_adjacent_sep": jac_sep_adj,
            "jaccard_from_loop1_sep": jac_sep_from1,
            "jaccard_adjacent_all_tokens": jac_all_adj,
            "expert_usage_all_tokens": usage.tolist(),   # [E,K]
            "usage_mean": usage.mean(1).tolist(),
            "route_entropy_topk_sep": rent,
            "cycle_corr_overlap_vs_delta_acc": corr_cycle,
            "example_corr_churn_vs_gain": corr_ex,
        },
    }


# ----------------------------------------------------------------------------- training
def train_one(args, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ns = tuple(int(x) for x in args.ns.split(","))
    tr, te = build_task(p=args.p, ns=ns, seed=args.data_seed, n_test=args.n_test)
    model = LoopModel(p=args.p, seq_len=5, Kmax=args.kmax, d=args.d, n_heads=args.n_heads,
                      d_ff=args.d_ff, n_experts=args.experts, topk=args.topk).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    Xtr = tr["X"].to(DEV); Ytr = tr["Y"].to(DEV); Ntr = Xtr.shape[0]
    Ntr_t = tr["N"].to(DEV)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 17)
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
        bi = torch.randint(0, Ntr, (args.bs,), generator=gen, device=DEV)
        xb = Xtr[bi]; yb = Ytr[bi]
        if args.kmin_mode == "n":
            nb = Ntr_t[bi]
            u = torch.rand((args.bs,), generator=gen, device=DEV)
            Kb = nb + (u * (args.kmax - nb + 1).float()).long().clamp(max=args.kmax - nb)
        else:
            Kb = torch.randint(1, args.kmax + 1, (args.bs,), generator=gen, device=DEV)
        out = model(xb)
        logits = out["logits"][Kb - 1, ar]
        loss = F.cross_entropy(logits, yb) + args.aux_w * out["aux"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[routing s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} "
                  f"lr {lr:.2e} elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    ev_nat = evaluate(model, te, args.kmax, args.p, force_mode="none")
    ev_nat_tr = evaluate(model, tr, args.kmax, args.p, force_mode="none")
    ev_force = evaluate(model, te, args.kmax, args.p, force_mode="loop1")
    ev_force_tr = evaluate(model, tr, args.kmax, args.p, force_mode="loop1")
    return {
        "seed": seed, "steps": args.steps, "bs": args.bs, "lr": args.lr, "aux_w": args.aux_w,
        "p": args.p, "kmax": args.kmax, "ns": args.ns, "d": args.d, "n_heads": args.n_heads,
        "d_ff": args.d_ff, "experts": args.experts, "topk": args.topk, "n_params": n_params,
        "n_train": int(Ntr), "n_eval": ev_nat["n_eval"], "train_seconds": train_s,
        "final_train_loss_recent": float(np.mean(losses[-50:])),
        "natural": ev_nat, "natural_train": ev_nat_tr,
        "forced_loop1": ev_force, "forced_loop1_train": ev_force_tr,
    }


def summarize(runs):
    out = {"n_seeds": len(runs), "seeds": [r["seed"] for r in runs]}
    for tag, key in (("natural_train", "natural_train"), ("natural_test", "natural"),
                     ("forced_train", "forced_loop1_train"), ("forced_test", "forced_loop1")):
        A = np.array([r[key]["curves"]["acc"] for r in runs])
        out[tag] = {
            "acc_mean": A.mean(0).tolist(),
            "acc_sd": A.std(0, ddof=1).tolist() if len(runs) > 1 else [0.0] * A.shape[1],
            "acc_per_seed": A.tolist(),
            "best_cycle_per_seed": (A.argmax(1) + 1).tolist(),
            "best_acc_per_seed": A.max(1).tolist(),
            "post6_range_mean": float(np.mean(A[:, 5:].max(1) - A[:, 5:].min(1))),
        }
    # natural vs forced paired difference
    N = np.array([r["natural_train"]["curves"]["acc"] for r in runs])
    Fz = np.array([r["forced_loop1_train"]["curves"]["acc"] for r in runs])
    out["natural_minus_forced_train_mean"] = (N - Fz).mean(0).tolist()
    out["natural_minus_forced_train_per_seed"] = (N - Fz).tolist()
    # route metrics averaged over seeds (train)
    R = [r["natural_train"]["routing"] for r in runs]
    out["routing_train"] = {
        "jaccard_adjacent_sep_mean": np.array([x["jaccard_adjacent_sep"] for x in R]).mean(0).tolist(),
        "jaccard_adjacent_sep_sd": np.array([x["jaccard_adjacent_sep"] for x in R]).std(0, ddof=1).tolist() if len(R) > 1 else None,
        "jaccard_from_loop1_sep_mean": np.array([x["jaccard_from_loop1_sep"] for x in R]).mean(0).tolist(),
        "jaccard_adjacent_all_tokens_mean": np.array([x["jaccard_adjacent_all_tokens"] for x in R]).mean(0).tolist(),
        "expert_usage_mean": np.array([x["expert_usage_all_tokens"] for x in R]).mean(0).tolist(),
        "usage_mean": np.array([x["usage_mean"] for x in R]).mean(0).tolist(),
        "route_entropy_topk_sep_mean": np.array([x["route_entropy_topk_sep"] for x in R]).mean(0).tolist(),
        "cycle_corr_pearson_per_seed": [x["cycle_corr_overlap_vs_delta_acc"]["pearson"] for x in R],
        "cycle_corr_spearman_per_seed": [x["cycle_corr_overlap_vs_delta_acc"]["spearman"] for x in R],
        "example_corr_pearson_per_seed": [x["example_corr_churn_vs_gain"]["churn_mean_vs_gain_1_to_4"]["pearson"] for x in R],
        "example_corr_spearman_per_seed": [x["example_corr_churn_vs_gain"]["churn_mean_vs_gain_1_to_4"]["spearman"] for x in R],
        "example_churn_mean_mean": float(np.mean([x["example_corr_churn_vs_gain"]["churn_mean_mean"] for x in R])),
        "early_churn_1_2_mean": float(np.mean([x["example_corr_churn_vs_gain"]["churn_1_2_mean"] for x in R])),
        "gain_1_to_4_mean": float(np.mean([x["example_corr_churn_vs_gain"]["gain_1_to_4_mean"] for x in R])),
        "gain_hi_churn_mean": float(np.mean([x["example_corr_churn_vs_gain"]["gain_1_to_4_hi_churn"] for x in R])),
        "gain_lo_churn_mean": float(np.mean([x["example_corr_churn_vs_gain"]["gain_1_to_4_lo_churn"] for x in R])),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--p", type=int, default=11)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--ns", default="6")
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--kmin_mode", default="n", choices=["1", "n"])
    ap.add_argument("--out", default="arch_test/loop_routing_runs.json")
    ap.add_argument("--tag", default="route_top2_n6")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for seed in seeds:
        print(f"=== routing top{args.topk} seed {seed} ===", flush=True)
        r = train_one(args, seed); r["tag"] = args.tag
        runs = [x for x in runs if not (x.get("tag") == args.tag and x["seed"] == seed)]
        runs.append(r)
        json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        a = r["natural_train"]["curves"]["acc"]; f = r["forced_loop1_train"]["curves"]["acc"]
        print(f"[s{seed}] natural acc: " + " ".join(f"{v:.3f}" for v in a), flush=True)
        print(f"[s{seed}] forced  acc: " + " ".join(f"{v:.3f}" for v in f), flush=True)
        print(f"[s{seed}] train_s={r['train_seconds']:.1f}", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = summarize(tag_runs)
    out2 = args.out.replace("_runs.json", "_sum.json")
    json.dump({"tag": args.tag, "config": vars(args), "runs": tag_runs, "aggregate": agg},
              open(out2, "w", encoding="utf-8"), ensure_ascii=False)
    print("saved", out2)
    print("natural train acc mean:", " ".join(f"{v:.3f}" for v in agg["natural_train"]["acc_mean"]))
    print("forced  train acc mean:", " ".join(f"{v:.3f}" for v in agg["forced_train"]["acc_mean"]))
    print("natural-forced train mean:", " ".join(f"{v:+.3f}" for v in agg["natural_minus_forced_train_mean"]))


if __name__ == "__main__":
    main()

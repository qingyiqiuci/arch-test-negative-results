"""Loop periodicity diagnostic for the proposed random-loop-count training.

Toy proxy: a small Transformer block (with 4-expert top-1 MoE FFN) is looped
K times on an iterated modular-affine task:
    x0, a, b, n, SEP  ->  f^n(x0),   f(x) = (a*x + b) mod p
where n in {3,4,5,6}.  This forces iterative computation and lets us vary
loop count K = 1..10 at test time.

We compare:
  - rand : K is sampled uniformly per example from {1..Kmax} during training
  - fixed: K is fixed to 6 during training
and measure, for every loop k:
  * logit-lens top-1 accuracy / NLL / entropy / margin
  * ||h_{k+1}-h_k||, relative step, cosine
  * state/centered-state/delta similarity at lags tau
  * per-cycle top-1 symbol sequences (oscillation / period-2 / period-3)
  * MoE routing per cycle (switch rate, route entropy, period)
This is a synthetic diagnostic proxy, not the user's full architecture.
"""
import argparse, json, math, os, random, time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- modules
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.n_heads = d, n_heads
        self.hd = d // n_heads
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)

    def forward(self, x, causal=True):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class Expert(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


class MoE(nn.Module):
    """Top-1 routed MoE with load-balance aux loss. Returns (out, aux, route, probs)."""
    def __init__(self, d, d_ff, n_experts=4):
        super().__init__()
        self.n_experts = n_experts
        self.experts = nn.ModuleList([Expert(d, d_ff) for _ in range(n_experts)])
        self.router = nn.Linear(d, n_experts, bias=True)

    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        logits = self.router(xf)                          # [BT,E]
        probs = F.softmax(logits.float(), dim=-1)         # [BT,E]
        top1 = probs.argmax(-1)                           # [BT]
        w = probs.gather(-1, top1[:, None])              # [BT,1]
        # all expert outputs; weighted sum by selected expert
        ys = torch.stack([e(xf) for e in self.experts], dim=0)  # [E,BT,D]
        sel = F.one_hot(top1, self.n_experts).float().permute(1, 0).unsqueeze(-1)  # [E,BT,1]
        out = (ys * sel).sum(0) * w
        # Switch-style load-balance aux: E * sum_e f_e * p_e
        frac = F.one_hot(top1, self.n_experts).float().mean(0)
        mean_p = probs.mean(0)
        aux = self.n_experts * (frac * mean_p).sum()
        route = top1.view(B, T)
        p = probs.view(B, T, self.n_experts)
        return out.view(B, T, D), aux, route, p


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff, n_experts=4, dense=False):
        super().__init__()
        self.ln1 = RMSNorm(d)
        self.attn = CausalSelfAttention(d, n_heads)
        self.ln2 = RMSNorm(d)
        self.dense = dense
        if dense:
            self.ffn = Expert(d, d_ff)
        else:
            self.moe = MoE(d, d_ff, n_experts)

    def forward(self, x, step_vec=None):
        h = x + step_vec[:, None, :] if step_vec is not None else x
        x = x + self.attn(self.ln1(h))
        h2 = self.ln2(x)
        if self.dense:
            x = x + self.ffn(h2)
            return x, x.new_zeros(()), None, None
        out, aux, route, probs = self.moe(h2)
        x = x + out
        return x, aux, route, probs


class LoopModel(nn.Module):
    def __init__(self, p, seq_len, Kmax, d=192, n_heads=4, d_ff=256,
                 n_experts=4, step_mode="none", dense=False):
        super().__init__()
        self.p, self.seq_len, self.Kmax = p, seq_len, Kmax
        self.vocab = p + 1          # answer values 0..p-1, SEP = p
        self.sep = p
        self.d = d
        self.emb = nn.Embedding(self.vocab, d)
        self.pos = nn.Embedding(seq_len, d)
        self.block = Block(d, n_heads, d_ff, n_experts, dense=dense)
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, p)
        self.step_mode = step_mode
        if step_mode == "learned":
            self.step_emb = nn.Embedding(Kmax + 1, d)
            nn.init.normal_(self.step_emb.weight, std=0.02)
        else:
            self.step_emb = None

    def forward(self, idx, return_states=True):
        """idx [B,T] -> logits [K,B,p] (at SEP pos), states [K,B,D] (SEP) optional,
        routes [K,B] (SEP, or None), probs [K,B,E] (SEP, or None), aux scalar."""
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.emb(idx) + self.pos(pos)[None]
        states, logits, routes, probs = [], [], [], []
        auxes = []
        for k in range(1, self.Kmax + 1):
            sv = self.step_emb(torch.tensor([k], device=idx.device)) if self.step_emb is not None else None
            x, aux, route, pr = self.block(x, sv)
            auxes.append(aux)
            hsep = x[:, -1]
            if return_states:
                states.append(hsep)
            logits.append(self.head(self.ln_f(hsep)))
            if route is not None:
                routes.append(route[:, -1])
                probs.append(pr[:, -1])
        logits = torch.stack(logits, 0)               # [K,B,p]
        aux_mean = torch.stack(auxes).mean()
        return {
            "logits": logits,
            "states": torch.stack(states, 0) if return_states else None,
            "routes": torch.stack(routes, 0) if routes else None,
            "probs": torch.stack(probs, 0) if probs else None,
            "aux": aux_mean,
        }


# ----------------------------------------------------------------------------- data
def affine(x, a, b, p):
    return (a * x + b) % p


def build_task(p=11, ns=(3, 4, 5, 6), seed=0, n_test=400, task="affine"):
    rows = []
    nmax = max(ns)
    if task == "affine":
        for x0 in range(p):
            for a in range(2, p):
                for b in range(1, p):
                    xs_all = [x0]
                    for _ in range(nmax):
                        xs_all.append(affine(xs_all[-1], a, b, p))
                    for n in ns:
                        rows.append((x0, a, b, n, xs_all[n], xs_all))  # xs[k]=f^k(x0), k=0..nmax
    elif task == "negation":
        # f(x) = c-x (period 2). Input keeps 5-token shape; slot a holds c, b unused.
        for x0 in range(p):
            for c in range(p):
                xs_all = [x0]
                for _ in range(nmax):
                    xs_all.append((c - xs_all[-1]) % p)
                for n in ns:
                    rows.append((x0, c, 0, n, xs_all[n], xs_all))
    else:
        raise ValueError(task)
    rng = random.Random(seed)
    rng.shuffle(rows)
    test = rows[:n_test]
    train = rows[n_test:]
    def pack(rs):
        X = torch.tensor([[r[0], r[1], r[2], r[3], p] for r in rs], dtype=torch.long)
        Y = torch.tensor([r[4] for r in rs], dtype=torch.long)
        N = torch.tensor([r[3] for r in rs], dtype=torch.long)
        inter = torch.tensor([r[5] for r in rs], dtype=torch.long)  # [N, nmax+1]
        return {"X": X, "Y": Y, "N": N, "inter": inter}
    return pack(train), pack(test)


# ----------------------------------------------------------------------------- metrics
def mean_sd(x):
    x = np.asarray(x, dtype=np.float64)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0}


def acf_curve(v, max_lag=5):
    """Autocorrelation of a 1-D curve after mean-centering."""
    v = np.asarray(v, dtype=np.float64)
    v = v - v.mean()
    denom = float((v * v).sum())
    out = {}
    for lag in range(1, min(max_lag, len(v) - 1) + 1):
        out[str(lag)] = float((v[:-lag] * v[lag:]).sum() / (denom + 1e-12))
    return out


def fft_period(v):
    """Return power by candidate period 2..5 for a mean-centred mean curve (no detrend)."""
    v = np.asarray(v, dtype=np.float64)
    v = v - v.mean()
    n = len(v)
    sp = np.fft.rfft(v)
    power = (np.abs(sp) ** 2)
    out = {}
    for period in (2, 3, 4, 5):
        # nearest FFT bin to n/period; only meaningful if period <= n/2
        if period > n // 2:
            continue
        f = int(round(n / period))
        out[str(period)] = float(power[f])
    tot = float(power[1:].sum()) + 1e-12
    return {"power": out, "dominant_period": int(max(out, key=out.get)) if out else None,
            "dominant_share": float(max(out.values()) / tot) if out else None}


def periodicity_of_symbols(top1):
    """top1: [N,K] int numpy. Detect per-example symbolic periodicity."""
    N, K = top1.shape
    res = {}
    res["distinct_per_example"] = mean_sd([len(set(r)) for r in top1])
    res["adjacent_switch_rate"] = float(np.mean(top1[:, 1:] != top1[:, :-1]))
    res["longest_run_mean"] = float(np.mean([
        max(len(list(g)) for _, g in __import__("itertools").groupby(r))
        for r in top1
    ]))
    for period in (2, 3, 4):
        ok = np.ones(N, dtype=bool)
        for k in range(K - period):
            ok &= (top1[:, k] == top1[:, k + period])
        # require non-constant to avoid counting flat sequences as period-2
        nonconst = np.array([len(set(r)) > 1 for r in top1])
        res[f"exact_period_{period}_nonconstant_frac"] = float((ok & nonconst).mean())
        res[f"exact_period_{period}_any_frac"] = float(ok.mean())
        # partial pattern fraction (all valid lag positions equal at this period)
        res[f"partial_same_{period}_frac"] = float(np.mean(
            [np.mean([r[k] == r[k + period] for k in range(K - period)]) for r in top1]))
    # post-peak oscillation: top1 in the last 4 cycles alternating?
    last = top1[:, -4:]
    res["last4_alternating_frac"] = float(np.mean(
        (last[:, 0] == last[:, 2]) & (last[:, 1] == last[:, 3]) & (last[:, 0] != last[:, 1])))
    return res


def cos_mean(a, b):
    """Mean cosine over leading dims of two [N,...,D] tensors."""
    a = a.float(); b = b.float()
    return float(F.cosine_similarity(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]), dim=-1).mean())


def evaluate(model, data, Kmax, p):
    model.eval()
    X = data["X"].to(DEV); Y = data["Y"].to(DEV); N = data["N"].to(DEV); inter = data["inter"]
    with torch.no_grad():
        out = model(X)
    logits = out["logits"].float()          # [K,B,p]
    K, B, _ = logits.shape
    logp = F.log_softmax(logits, -1)
    probs = logp.exp()
    ar = torch.arange(B, device=DEV)
    nll = -logp[..., ar, Y].cpu().numpy()   # [K,B]
    top1 = logits.argmax(-1).cpu().numpy()  # [K,B]
    y = Y.cpu().numpy(); n = N.cpu().numpy()
    acc = (top1 == y[None]).mean(1)         # [K]
    ent = (-(probs * logp).sum(-1)).mean(1).cpu().numpy()
    top1p = probs.max(-1).values.mean(1).cpu().numpy()
    sorted_l = logits.sort(-1).values
    margin = (sorted_l[..., -1] - sorted_l[..., -2]).mean(1).cpu().numpy()
    # per-n accuracy
    per_n = {}
    for nv in sorted(set(n.tolist())):
        m = (n == nv)
        per_n[str(nv)] = (top1[:, m] == y[None, m]).mean(1).tolist()
    # logit-lens intermediate match: for examples with k<=n, top1 == f^k(x0)
    inter_match = []
    for k in range(K):
        m = (n >= k + 1)
        if m.sum() == 0:
            inter_match.append(None)
        else:
            idx = np.where(m)[0]
            tgt = np.array([int(inter[i, k + 1]) for i in idx])
            inter_match.append(float((top1[k, m] == tgt).mean()))
    # --- hidden-state diagnostics at SEP
    states = out["states"].float().cpu()     # [K,B,D]
    x = states.permute(1, 0, 2)              # [B,K,D]
    norms = x.norm(dim=-1)                   # [B,K]
    delta_abs = (x[:, 1:] - x[:, :-1]).norm(dim=-1)  # [B,K-1]
    delta_rel = delta_abs / (x[:, :-1].norm(dim=-1) + 1e-8)
    cos_adj = F.cosine_similarity(x[:, 1:], x[:, :-1], dim=-1)  # [B,K-1]
    step = {
        "norm_k": norms.mean(0).numpy().tolist(),
        "delta_abs": delta_abs.mean(0).numpy().tolist(),
        "delta_rel": delta_rel.mean(0).numpy().tolist(),
        "cos_adjacent": cos_adj.mean(0).numpy().tolist(),
    }
    # relative delta at k=1 is undefined (x0? here x_1 is first loop); we index x_k k=1..K
    # autocorrelation / periodicity of scalar curves
    scalar_curves = {
        "delta_abs": step["delta_abs"],
        "delta_rel": step["delta_rel"],
        "entropy": ent.tolist(),
        "top1p": top1p.tolist(),
        "acc": acc.tolist(),
        "margin": margin.tolist(),
    }
    scal = {}
    for name, cv in scalar_curves.items():
        scal[name] = {"values": [float(z) for z in cv], "acf": acf_curve(cv, 5), "fft": fft_period(cv)}
    # hidden geometry lags
    def sim_lag(arr, lags=(1, 2, 3, 4, 5)):
        # arr [B,K,D]
        an = F.normalize(arr, dim=-1)
        out = {}
        for tau in lags:
            if tau >= arr.shape[1]:
                continue
            out[str(tau)] = float((an[:, :-tau] * an[:, tau:]).sum(-1).mean())
        return out
    state_sim = sim_lag(x)
    xc = x - x.mean(1, keepdim=True)
    centered_sim = sim_lag(xc)
    darr = x[:, 1:] - x[:, :-1]
    delta_dir_sim = sim_lag(darr)
    # normalized delta lag similarity already in sim_lag
    hidden = {
        "step": step,
        "state_sim": state_sim,
        "centered_state_sim": centered_sim,
        "delta_direction_sim": delta_dir_sim,
        "norm_cv": float((norms.std(1) / (norms.mean(1) + 1e-8)).mean()),
    }
    # odd/even step norm ratio
    if len(step["delta_rel"]) >= 2:
        dr = np.array(step["delta_rel"])
        odd = dr[0::2].mean(); even = dr[1::2].mean()
        hidden["delta_rel_odd_even"] = {"odd_mean": float(odd), "even_mean": float(even),
                                         "ratio_odd_over_even": float(odd / (even + 1e-12))}
    # symbols
    symbols = periodicity_of_symbols(top1.T)
    # routing
    routing = None
    if out["routes"] is not None:
        routes = out["routes"].cpu().numpy().T   # [B,K]
        pr = out["probs"].float().cpu().numpy()  # [K,B,E]
        E = pr.shape[-1]
        ent_r = (-(pr * np.log(pr + 1e-12)).sum(-1)).mean(1)  # [K]
        maxp = pr.max(-1).mean(1)
        usage = np.stack([(routes == e).mean(0) for e in range(E)], 0)  # [E,K]
        switch = (routes[:, 1:] != routes[:, :-1]).mean(0)  # [K-1]
        # route periodicity per example: smallest period p in 1..4 such that all entries repeat
        per = np.zeros(len(routes), dtype=int)
        for p in (1, 2, 3, 4):
            ok = np.ones(len(routes), dtype=bool)
            for k in range(K - p):
                ok &= (routes[:, k] == routes[:, k + p])
            per[(per == 0) & ok] = p
        per[per == 0] = 5
        routing = {
            "n_experts": int(E),
            "route_entropy_by_k": ent_r.tolist(),
            "route_maxp_by_k": maxp.tolist(),
            "usage_by_expert": usage.tolist(),
            "usage_mean": usage.mean(1).tolist(),
            "switch_rate_overall": float(switch.mean()) if len(switch) else 0.0,
            "switch_rate_by_k": switch.tolist(),
            "constant_route_frac": float((per == 1).mean()),
            "route_period_frac": {str(p): float((per == p).mean()) for p in (1, 2, 3, 4, 5)},
            "exact_route_period2_frac": float((per == 2).mean()),
        }
    return {
        "n_eval": int(B),
        "curves": {
            "acc": [float(v) for v in acc],
            "nll": [float(v) for v in nll.mean(1)],
            "entropy": [float(v) for v in ent],
            "top1p": [float(v) for v in top1p],
            "margin": [float(v) for v in margin],
            "intermediate_match": inter_match,
            "per_n_acc": per_n,
        },
        "hidden": hidden,
        "scalar_periodicity": scal,
        "symbols": symbols,
        "routing": routing,
        "top1_sequences_sample": top1.T[:20].tolist(),
    }


def train_one(args, mode, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ns = tuple(int(x) for x in args.ns.split(","))
    train_data, test_data = build_task(p=args.p, ns=ns, seed=args.data_seed, n_test=args.n_test, task=args.task)
    Kmax = args.kmax
    model = LoopModel(p=args.p, seq_len=5, Kmax=Kmax, d=args.d, n_heads=args.n_heads,
                      d_ff=args.d_ff, n_experts=args.experts,
                      step_mode=args.step_mode, dense=args.dense).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    Xtr = train_data["X"].to(DEV); Ytr = train_data["Y"].to(DEV)
    Ntr_t = train_data["N"].to(DEV)
    Ntr = Xtr.shape[0]
    gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 17)
    ar = torch.arange(args.bs, device=DEV)
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        # lr warmup + cosine
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, Ntr, (args.bs,), generator=gen, device=DEV)
        xb = Xtr[bi]; yb = Ytr[bi]
        if mode == "rand":
            if args.kmin_mode == "n":
                # every sampled K is sufficient: K >= n (target reachable; model must halt at n)
                nb = Ntr_t[bi]
                u = torch.rand((args.bs,), generator=gen, device=DEV)
                extra = (u * (Kmax - nb + 1).float()).long().clamp(max=Kmax - nb)
                Kb = nb + extra
            else:
                Kb = torch.randint(1, Kmax + 1, (args.bs,), generator=gen, device=DEV)
        else:
            Kb = torch.full((args.bs,), args.fixed_k, dtype=torch.long, device=DEV)
        out = model(xb)
        logits = out["logits"][Kb - 1, ar]     # [B,p]
        ce = F.cross_entropy(logits, yb)
        loss = ce + args.aux_w * out["aux"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 250 == 0 or step == 1:
            recent = float(np.mean(losses[-50:]))
            print(f"[{mode} s{seed}] step {step}/{args.steps} loss {recent:.4f} lr {lr:.2e} "
                  f"elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    ev = evaluate(model, test_data, Kmax, args.p)
    # Diagnostic on a subset of training distribution (useful when the toy task is
    # memorized rather than algorithmically generalized; reported separately).
    tr_sub = {k: v[:min(len(v), 1024)] if torch.is_tensor(v) else v for k, v in train_data.items()}
    ev_tr = evaluate(model, tr_sub, Kmax, args.p)
    # train-set loss (diagnostic)
    model.train()
    with torch.no_grad():
        bi = torch.arange(min(Ntr, 1024), device=DEV)
        o = model(Xtr[bi]); ce = F.cross_entropy(o["logits"][-1], Ytr[bi]).item()
    run = {
        "mode": mode, "seed": seed, "fixed_k": args.fixed_k if mode == "fixed" else None,
        "kmax": Kmax, "p": args.p, "task": args.task, "ns": args.ns,
        "d": args.d, "n_heads": args.n_heads, "d_ff": args.d_ff,
        "experts": args.experts, "dense": args.dense, "step_mode": args.step_mode,
        "steps": args.steps, "bs": args.bs, "lr": args.lr, "aux_w": args.aux_w,
        "n_params": n_params, "n_train": int(Ntr), "n_eval": ev["n_eval"],
        "train_seconds": train_s, "final_train_loss_recent": float(np.mean(losses[-50:])),
        "eval": ev,
        "eval_train": ev_tr,
    }
    return run


def summarize(runs):
    agg = {}
    for mode in sorted(set(r["mode"] for r in runs)):
        rs = [r for r in runs if r["mode"] == mode]
        A = np.array([r["eval"]["curves"]["acc"] for r in rs])       # [S,K]
        K = A.shape[1]
        best_idx = A.argmax(1) + 1
        post = A[:, 5:]  # K=6..10
        agg[mode] = {
            "n_seeds": len(rs),
            "acc_mean": A.mean(0).tolist(),
            "acc_sd": A.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * K,
            "best_cycle_per_seed": best_idx.tolist(),
            "best_acc_per_seed": A.max(1).tolist(),
            "mean_best_cycle": float(np.mean(best_idx)),
            "mean_best_acc": float(A.max(1).mean()),
            "acc_at_6": float(A[:, 5].mean()),
            "acc_at_10": float(A[:, 9].mean()),
            "post6_range_per_seed": (post.max(1) - post.min(1)).tolist(),
            "post6_range_mean": float((post.max(1) - post.min(1)).mean()),
            "drop_6_to_10_mean": float((A[:, 5] - A[:, 9]).mean()),
            "nll_mean": np.array([r["eval"]["curves"]["nll"] for r in rs]).mean(0).tolist(),
            "entropy_mean": np.array([r["eval"]["curves"]["entropy"] for r in rs]).mean(0).tolist(),
            "delta_rel_mean": np.array([r["eval"]["hidden"]["step"]["delta_rel"] for r in rs]).mean(0).tolist(),
            "state_sim_mean": {tau: float(np.mean([r["eval"]["hidden"]["state_sim"][tau] for r in rs])) for tau in rs[0]["eval"]["hidden"]["state_sim"]},
            "centered_sim_mean": {tau: float(np.mean([r["eval"]["hidden"]["centered_state_sim"][tau] for r in rs])) for tau in rs[0]["eval"]["hidden"]["centered_state_sim"]},
            "delta_dir_sim_mean": {tau: float(np.mean([r["eval"]["hidden"]["delta_direction_sim"][tau] for r in rs])) for tau in rs[0]["eval"]["hidden"]["delta_direction_sim"]},
            "top1_switch_rate_mean": float(np.mean([r["eval"]["symbols"]["adjacent_switch_rate"] for r in rs])),
            "last4_alternating_frac_mean": float(np.mean([r["eval"]["symbols"]["last4_alternating_frac"] for r in rs])),
            "exact_period2_nonconstant_mean": float(np.mean([r["eval"]["symbols"]["exact_period_2_nonconstant_frac"] for r in rs])),
            "exact_period3_nonconstant_mean": float(np.mean([r["eval"]["symbols"]["exact_period_3_nonconstant_frac"] for r in rs])),
        }
        if rs[0]["eval"]["routing"] is not None:
            agg[mode]["routing"] = {
                "switch_rate_overall": float(np.mean([r["eval"]["routing"]["switch_rate_overall"] for r in rs])),
                "constant_route_frac": float(np.mean([r["eval"]["routing"]["constant_route_frac"] for r in rs])),
                "route_period2_frac": float(np.mean([r["eval"]["routing"]["exact_route_period2_frac"] for r in rs])),
                "route_entropy_by_k_mean": np.array([r["eval"]["routing"]["route_entropy_by_k"] for r in rs]).mean(0).tolist(),
                "usage_mean_mean": np.array([r["eval"]["routing"]["usage_mean"] for r in rs]).mean(0).tolist(),
            }
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="rand,fixed")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--p", type=int, default=11)
    ap.add_argument("--ns", default="3,4,5,6")
    ap.add_argument("--task", default="affine", choices=["affine", "negation"])
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--fixed_k", type=int, default=6)
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--step_mode", default="none", choices=["none", "learned"])
    ap.add_argument("--kmin_mode", default="1", choices=["1", "n"])
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--out", default="arch_test/loop_periodicity_runs.json")
    ap.add_argument("--tag", default="pilot")
    args = ap.parse_args()
    modes = args.modes.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for mode in modes:
        for seed in seeds:
            print(f"=== train {mode} seed {seed} ===", flush=True)
            r = train_one(args, mode, seed)
            r["tag"] = args.tag
            # replace same tag/mode/seed if rerun
            runs = [x for x in runs if not (x.get("tag") == args.tag and x["mode"] == mode and x["seed"] == seed)]
            runs.append(r)
            json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
            ev = r["eval"]["curves"]
            print(f"[{mode} s{seed}] acc per K: " + " ".join(f"{v:.3f}" for v in ev["acc"]), flush=True)
            print(f"[{mode} s{seed}] best K={int(np.argmax(ev['acc'])+1)} acc={max(ev['acc']):.4f} "
                  f"nll6={ev['nll'][5]:.4f} nll10={ev['nll'][9]:.4f} time={r['train_seconds']:.1f}s", flush=True)
    # aggregate only runs of this tag
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = summarize(tag_runs)
    out2 = args.out.replace("_runs.json", ".json")
    json.dump({"tag": args.tag, "config": vars(args), "runs": tag_runs, "aggregate": agg},
              open(out2, "w", encoding="utf-8"), ensure_ascii=False)
    print("saved", out2)
    for mode, a in agg.items():
        print(f"\n## {mode} (seeds={a['n_seeds']})")
        print("acc_mean:", " ".join(f"{v:.3f}" for v in a["acc_mean"]))
        print("acc_sd  :", " ".join(f"{v:.3f}" for v in a["acc_sd"]))
        print("best per seed:", a["best_cycle_per_seed"], "mean best acc:", round(a["mean_best_acc"], 4))
        print("post6 range mean:", round(a["post6_range_mean"], 4), "drop6->10:", round(a["drop_6_to_10_mean"], 4))


if __name__ == "__main__":
    main()

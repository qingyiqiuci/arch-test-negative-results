"""#2 supplementary experiment: inference-time MoE routing interventions.

Companion to the unmodified `loop_routing.py` (which did not save checkpoints).

What it does
------------
1. Retrains the baseline model for seeds 0/1/2 with the EXACT `loop_routing.py`
   recipe (training loop copied line-for-line; only checkpoint saving added) and
   saves `*_ckpt_s{seed}.pt`.
2. Reproduces the published natural / forced-loop1 train curves as a gate.
3. Evaluates additional inference-time routing controls on the same weights:
   - natural
   - forced_loop1       : existing control (K>=2 reuse loop-1 per-token top-2)
   - freeze2_only       : ONLY loop 2 forced to loop-1 top-2; loops 3..K natural
   - freeze2_k2_readout : K=2 readout uses the frozen-loop-2 pass; K>=3 = natural
   - random_all         : every loop & token picks a random 2-subset (R=10 draws)
   - random_from2       : loop 1 natural; loops >=2 random top-2 (R=10 draws)
   - fixed_01           : all loops & tokens forced to experts {0,1}
   - fixed_loop1_group  : all loops & tokens forced to ONE global pair = the
                          top-2 experts by aggregate loop-1 usage on train
   Selected experts keep their current router probabilities (renormalised over
   the selected pair) -- the same convention as TopKMoE(forced=...).

Outputs (default names in this directory; nothing existing is modified):
   loop_routing_more_runs.json     per-seed all condition results
   loop_routing_more_summary.json  aggregate + prereg contrast checks
   loop_routing_more_ckpt_s*.pt    model state_dicts (+ meta)
   (log via Tee-Object, e.g. loop_routing_more.log)

Preregistration: loop_more.md section 3 (written 2026-12-22 22:12, before runs).
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import loop_periodicity as LP
import loop_routing as LR

K_LIST = list(range(1, 11))
KS_PLATEAU = list(range(5, 11))          # K = 5..10, prereg contrast window
CONDS = ["natural", "forced_loop1", "freeze2_only", "freeze2_k2_readout",
         "fixed_01", "fixed_loop1_group", "random_all", "random_from2"]
RANDOM_CONDS = ["random_all", "random_from2"]


# --------------------------------------------------------------------------- utils
def resolve(path):
    if os.path.isabs(path):
        return path
    return os.path.join(HERE, path)


def derive_summary_path(out):
    if out.endswith("_runs.json"):
        return out[:-len("_runs.json")] + "_summary.json"
    root, _ = os.path.splitext(out)
    return root + "_summary.json"


def derive_ckpt_path(out, seed):
    if out.endswith("_runs.json"):
        root = out[:-len("_runs.json")]
    else:
        root, _ = os.path.splitext(out)
    return f"{root}_ckpt_s{seed}.pt"


def mean_of(acc, ks):
    return float(np.mean(np.asarray(acc, dtype=np.float64)[[k - 1 for k in ks]]))


def set_device(dev):
    if dev == "cpu":
        LP.DEV = "cpu"
        LR.DEV = "cpu"
    elif dev == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but torch.cuda.is_available() is False")
        LP.DEV = "cuda"
        LR.DEV = "cuda"
    else:
        target = "cuda" if torch.cuda.is_available() else "cpu"
        LP.DEV = target
        LR.DEV = target
    return LR.DEV


# --------------------------------------------------------------------------- training (copy of loop_routing.train_one)
def train_routing(args, seed):
    """Line-for-line copy of loop_routing.train_one's training loop + checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    DEV = LR.DEV
    ns = tuple(int(x) for x in args.ns.split(","))
    tr, te = LR.build_task(p=args.p, ns=ns, seed=args.data_seed, n_test=args.n_test)
    model = LR.LoopModel(p=args.p, seq_len=5, Kmax=args.kmax, d=args.d, n_heads=args.n_heads,
                         d_ff=args.d_ff, n_experts=args.experts, topk=args.topk).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    Xtr = tr["X"].to(DEV)
    Ytr = tr["Y"].to(DEV)
    Ntr = Xtr.shape[0]
    Ntr_t = tr["N"].to(DEV)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed * 1000 + 17)
    ar = torch.arange(args.bs, device=DEV)
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, Ntr, (args.bs,), generator=gen, device=DEV)
        xb = Xtr[bi]
        yb = Ytr[bi]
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
            print(f"[routing_more s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} "
                  f"lr {lr:.2e} elapsed {time.time() - t0:.1f}s", flush=True)
    train_s = time.time() - t0
    meta = {
        "seed": seed,
        "steps": args.steps, "bs": args.bs, "lr": args.lr, "lr_min": args.lr_min,
        "warmup": args.warmup, "wd": args.wd, "aux_w": args.aux_w,
        "p": args.p, "kmax": args.kmax, "ns": args.ns, "d": args.d, "n_heads": args.n_heads,
        "d_ff": args.d_ff, "experts": args.experts, "topk": args.topk,
        "kmin_mode": args.kmin_mode, "n_test": args.n_test, "data_seed": args.data_seed,
        "n_params": n_params, "n_train": int(Ntr), "train_seconds": train_s,
        "final_train_loss_recent": float(np.mean(losses[-50:])),
        "device": str(DEV),
    }
    return model, meta, tr, te


# --------------------------------------------------------------------------- intervention forward
def _random_pair(rng, B, T, E, topk, device):
    """Uniform random top-k subset per token (scores -> topk), shape [B,T,topk]."""
    scores = torch.rand((B * T, E), generator=rng, device=device)
    return scores.topk(topk, dim=-1).indices.view(B, T, topk)


@torch.no_grad()
def forward_intervene(model, idx, condition, rng=None, fixed_pair=None):
    """One forward pass with an inference-time routing condition (no grad)."""
    DEV = idx.device
    B, T = idx.shape
    moe = model.block.moe
    E, topk = moe.n_experts, moe.topk
    x = model.emb(idx) + model.pos(torch.arange(T, device=DEV))[None]
    loop1_route = None
    logits, routes_sep, probs_sep, routes_all, auxes = [], [], [], [], []
    for k in range(1, model.Kmax + 1):
        forced = None
        if condition == "natural":
            forced = None
        elif condition == "forced_loop1":
            if k > 1:
                forced = loop1_route
        elif condition == "freeze2_only":
            if k == 2:
                forced = loop1_route
        elif condition == "random_all":
            forced = _random_pair(rng, B, T, E, topk, DEV)
        elif condition == "random_from2":
            if k >= 2:
                forced = _random_pair(rng, B, T, E, topk, DEV)
        elif condition == "fixed_01":
            forced = torch.tensor(list(range(topk)), device=DEV, dtype=torch.long).view(1, 1, topk).expand(B, T, topk)
        elif condition == "fixed_loop1_group":
            forced = torch.tensor(list(fixed_pair), device=DEV, dtype=torch.long).view(1, 1, topk).expand(B, T, topk)
        else:
            raise ValueError(f"unknown condition {condition!r}")
        x, aux, route, pr = model.block(x, forced=forced)
        auxes.append(aux)
        hsep = x[:, -1]
        logits.append(model.head(model.ln_f(hsep)))
        routes_sep.append(route[:, -1])
        probs_sep.append(pr[:, -1])
        routes_all.append(route)
        if k == 1:
            loop1_route = route
    return {
        "logits": torch.stack(logits, 0),            # [K,B,p]
        "routes_sep": torch.stack(routes_sep, 0),    # [K,B,topk]
        "routes_all": torch.stack(routes_all, 0),    # [K,B,T,topk]
        "aux": torch.stack(auxes).mean(),
    }


def logits_to_stats(logits, Y):
    """Per-K accuracy / NLL for a [K,B,p] logits tensor and [B] labels."""
    logits = logits.float()
    K, B, _ = logits.shape
    logp = F.log_softmax(logits, -1)
    ar = torch.arange(B, device=logits.device)
    nll = (-logp[..., ar, Y]).mean(1)                  # [K]
    top1 = logits.argmax(-1)                            # [K,B]
    acc = (top1 == Y[None]).float().mean(1)             # [K]
    return {"acc": acc.cpu().tolist(), "nll": nll.cpu().tolist()}


def route_summary(routes_sep, routes_all):
    """SEP / all-token Jaccard diagnostics (same definitions as loop_routing.evaluate)."""
    K = routes_sep.shape[0]
    topk = routes_sep.shape[-1]
    jac_sep_adj = [float(LR.jaccard_sets(routes_sep[k], routes_sep[k + 1]).mean()) for k in range(K - 1)]
    jac_sep_from1 = [float(LR.jaccard_sets(routes_sep[0], routes_sep[k]).mean()) for k in range(1, K)]
    jac_all_adj = []
    for k in range(K - 1):
        a = routes_all[k].reshape(-1, topk)
        b = routes_all[k + 1].reshape(-1, topk)
        jac_all_adj.append(float(LR.jaccard_sets(a, b).mean()))
    return {"jaccard_adjacent_sep": jac_sep_adj,
            "jaccard_from_loop1_sep": jac_sep_from1,
            "jaccard_adjacent_all_tokens": jac_all_adj}


def eval_split(model, data, args, seed, base_seed, loop1_pair):
    """All conditions for one split. Deterministic conditions + R random draws."""
    DEV = LR.DEV
    X = data["X"].to(DEV)
    Y = data["Y"].to(DEV)
    B = X.shape[0]
    out = {"n": int(B)}
    nat = forward_intervene(model, X, "natural")
    frc = forward_intervene(model, X, "forced_loop1")
    frz = forward_intervene(model, X, "freeze2_only")
    f01 = forward_intervene(model, X, "fixed_01")
    fl1 = forward_intervene(model, X, "fixed_loop1_group", fixed_pair=loop1_pair)
    comb_logits = nat["logits"].clone()
    comb_logits[1] = frz["logits"][1]          # K=2 readout: frozen loop-2 pass; K>=3 natural

    det = [("natural", nat, True), ("forced_loop1", frc, True), ("freeze2_only", frz, True),
           ("freeze2_k2_readout", None, False), ("fixed_01", f01, True),
           ("fixed_loop1_group", fl1, True)]
    for name, fw, has_routes in det:
        lg = comb_logits if name == "freeze2_k2_readout" else fw["logits"]
        st = logits_to_stats(lg, Y)
        out[name] = {"acc": st["acc"], "nll": st["nll"]}
        if has_routes:
            out[name]["routing"] = route_summary(fw["routes_sep"], fw["routes_all"])

    for cond in RANDOM_CONDS:
        draws = []
        for d in range(args.random_draws):
            rng = torch.Generator(device=DEV)
            rng_seed = int(base_seed + 1000 * seed + d)
            rng.manual_seed(rng_seed)
            fw = forward_intervene(model, X, cond, rng=rng)
            st = logits_to_stats(fw["logits"], Y)
            draws.append({"draw": d, "rng_seed": rng_seed, "acc": st["acc"], "nll": st["nll"],
                          "routing": route_summary(fw["routes_sep"], fw["routes_all"])})
        accs = np.array([x["acc"] for x in draws], dtype=np.float64)
        nlls = np.array([x["nll"] for x in draws], dtype=np.float64)
        out[cond] = {
            "draws": draws,
            "acc_mean_over_draws": accs.mean(0).tolist(),
            "acc_sd_over_draws": (accs.std(0, ddof=1).tolist() if len(draws) > 1 else [0.0] * len(K_LIST)),
            "nll_mean_over_draws": nlls.mean(0).tolist(),
            "acc_min_over_draws": accs.min(0).tolist(),
            "acc_max_over_draws": accs.max(0).tolist(),
        }
    return out


# --------------------------------------------------------------------------- aggregation / prereg checks
def aggregate(runs, split):
    agg = {}
    for c in CONDS:
        if c in RANDOM_CONDS:
            per_seed = np.array([r[split][c]["acc_mean_over_draws"] for r in runs], dtype=np.float64)
            draw_sd = np.array([r[split][c]["acc_sd_over_draws"] for r in runs], dtype=np.float64)
            all_draws = np.array([[d["acc"] for d in r[split][c]["draws"]] for r in runs], dtype=np.float64)
            all_draws_flat = all_draws.reshape(-1, len(K_LIST))
            agg[c] = {
                "acc_per_seed": per_seed.tolist(),
                "acc_mean": per_seed.mean(0).tolist(),
                "acc_sd": (per_seed.std(0, ddof=1).tolist() if len(runs) > 1 else [0.0] * len(K_LIST)),
                "acc_sd_over_draws_within_seed_mean": draw_sd.mean(0).tolist(),
                "acc_draw_pooled_mean": all_draws_flat.mean(0).tolist(),
                "acc_draw_pooled_sd": (all_draws_flat.std(0, ddof=1).tolist() if all_draws_flat.shape[0] > 1 else [0.0] * len(K_LIST)),
                "n_draws_per_seed": int(all_draws.shape[1]),
                "a_5_10_mean": mean_of(per_seed.mean(0), KS_PLATEAU),
                "a_5_10_per_seed": [mean_of(x, KS_PLATEAU) for x in per_seed],
                "a_5_10_draw_pooled_sd": float(np.std([mean_of(x, KS_PLATEAU) for x in all_draws_flat], ddof=1)) if all_draws_flat.shape[0] > 1 else 0.0,
            }
        else:
            per_seed = np.array([r[split][c]["acc"] for r in runs], dtype=np.float64)
            nll = np.array([r[split][c]["nll"] for r in runs], dtype=np.float64)
            agg[c] = {
                "acc_per_seed": per_seed.tolist(),
                "acc_mean": per_seed.mean(0).tolist(),
                "acc_sd": (per_seed.std(0, ddof=1).tolist() if len(runs) > 1 else [0.0] * len(K_LIST)),
                "nll_mean": nll.mean(0).tolist(),
                "a_5_10_mean": mean_of(per_seed.mean(0), KS_PLATEAU),
                "a_5_10_per_seed": [mean_of(x, KS_PLATEAU) for x in per_seed],
            }
    return agg


def contrasts(agg_train, runs):
    A = lambda c: float(agg_train[c]["a_5_10_mean"])
    n, f, frz = A("natural"), A("forced_loop1"), A("freeze2_only")
    ra, r2 = A("random_all"), A("random_from2")
    g, z = A("fixed_loop1_group"), A("fixed_01")
    ps = lambda c: [float(x) for x in agg_train[c]["a_5_10_per_seed"]]

    c0 = {}
    d_for = max(abs(runs[i]["train"]["forced_loop1"]["acc"][1] - runs[i]["train"]["freeze2_only"]["acc"][1]) for i in range(len(runs)))
    d_rd = max(abs(runs[i]["train"]["forced_loop1"]["acc"][1] - runs[i]["train"]["freeze2_k2_readout"]["acc"][1]) for i in range(len(runs)))
    d_k1 = max(abs(runs[i]["train"]["natural"]["acc"][0] - runs[i]["train"]["freeze2_only"]["acc"][0]) for i in range(len(runs)))
    c0 = {"max_abs_diff_forced_vs_freeze2_at_K2": float(d_for),
          "max_abs_diff_forced_vs_freeze2k2readout_at_K2": float(d_rd),
          "max_abs_diff_natural_vs_freeze2_at_K1": float(d_k1),
          "pass": bool(d_for <= 1e-12 and d_rd <= 1e-12 and d_k1 <= 1e-12)}

    # C1: freeze loop-2 only -> can natural loops>=3 recover?
    d = frz - f
    per_seed_d = [ps("freeze2_only")[i] - ps("forced_loop1")[i] for i in range(len(runs))]
    n_pos = int(sum(1 for v in per_seed_d if v > 0))
    if d >= 0.02 - 1e-12 and n_pos == len(runs):
        c1_dec = "loops_ge3_natural_rerouting_recovers_ge_2pp"
    elif d <= 0.005 + 1e-12:
        c1_dec = "loop2_freeze_alone_mostly_persists"
    else:
        c1_dec = "partial_or_mixed"
    residual = n - frz
    c1 = {
        "a_5_10": {"natural": n, "forced_loop1": f, "freeze2_only": frz},
        "freeze2_minus_forced": float(d), "freeze2_minus_forced_per_seed": [float(v) for v in per_seed_d],
        "n_seeds_positive": n_pos,
        "natural_minus_freeze2_residual": float(residual),
        "natural_minus_freeze2_residual_per_seed": [ps("natural")[i] - ps("freeze2_only")[i] for i in range(len(runs))],
        "natural_minus_forced": float(n - f),
        "decision": c1_dec,
        "residual_decision": "essentially_restored_natural" if residual <= 0.02 else "residual_loss",
        "rule": "d=freeze2_only-forced_loop1 on mean_{K=5..10}; d>=+.02 & 3/3 positive => loops>=3 rerouting recovers >=2pp; d<=+.005 => loop-2 freeze alone persists; else partial.",
    }

    # C2: random re-routing vs frozen vs natural
    if r2 >= n - 0.02:
        c2_dec = "any_rerouting_suffices"
    elif r2 < f - 0.02:
        c2_dec = "random_worse_than_frozen"
    elif r2 <= f + 0.02:
        c2_dec = "random_not_better_than_frozen_within_2pp"
    else:
        c2_dec = "between_frozen_and_natural"
    c2 = {
        "a_5_10": {"natural": n, "forced_loop1": f, "random_from2": r2, "random_all": ra},
        "random_from2_minus_natural": float(r2 - n),
        "random_from2_minus_forced": float(r2 - f),
        "random_all_minus_natural": float(ra - n),
        "random_all_minus_random_from2": float(ra - r2),
        "random_from2_minus_forced_per_seed": [ps("random_from2")[i] - ps("forced_loop1")[i] for i in range(len(runs))],
        "random_all_minus_random_from2_per_seed": [ps("random_all")[i] - ps("random_from2")[i] for i in range(len(runs))],
        "decision": c2_dec,
        "rule": "r=random_from2, n=natural, f=forced_loop1 on mean_{K=5..10}; r>=n-.02 => any rerouting; elif r<f-.02 => random worse than frozen; elif r<=f+.02 => random not better than frozen; else between.",
    }

    # C3: static global expert pairs
    if g >= f - 0.02 and g >= z + 0.03:
        c3_dec = "loop1_global_pair_matches_frozen_and_beats_01"
    elif g >= f - 0.02 and z >= f - 0.02:
        c3_dec = "both_static_pairs_reach_frozen_level"
    elif g < f - 0.03 and z < f - 0.03:
        c3_dec = "static_pairs_far_below_frozen"
    else:
        c3_dec = "mixed_between"
    c3 = {
        "a_5_10": {"natural": n, "forced_loop1": f, "fixed_loop1_group": g, "fixed_01": z},
        "fixed_loop1_group_minus_forced": float(g - f),
        "fixed_01_minus_forced": float(z - f),
        "fixed_loop1_group_minus_fixed_01": float(g - z),
        "decision": c3_dec,
        "rule": "descriptive: g=fixed_loop1_group, z=fixed_01, f=forced_loop1 on mean_{K=5..10}.",
    }
    return {"C0_sanity": c0, "C1_second_loop": c1, "C2_random_routing": c2, "C3_static_pairs": c3}


# --------------------------------------------------------------------------- markdown
def build_markdown(summary):
    L = []
    for split in ("train", "test"):
        agg = summary["aggregate"][split]
        title = "train (590, 主)" if split == "train" else "test (400, 次; OOD≈chance)"
        L.append(f"### routing 干预：{title} acc by K（3 seeds；random 为每 seed 10 draws 的均值）\n")
        L.append("| condition | " + " | ".join(f"K={k}" for k in K_LIST) + " |")
        L.append("|---|" + "---:|" * len(K_LIST))
        for c in CONDS:
            a = agg[c]
            L.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in a["acc_mean"]) + " |")
        L.append("")
        if split == "train":
            L.append("随机条件：draw 内 sd（跨 3 seeds 平均）：\n")
            L.append("| condition | " + " | ".join(f"K={k}" for k in K_LIST) + " |")
            L.append("|---|" + "---:|" * len(K_LIST))
            for c in RANDOM_CONDS:
                a = agg[c]
                L.append(f"| {c} | " + " | ".join(f"{v:.3f}" for v in a["acc_sd_over_draws_within_seed_mean"]) + " |")
            L.append("")
            L.append("A_{5..10}（K=5..10 均值，主对比窗口）：\n")
            L.append("| condition | mean | per-seed |")
            L.append("|---|---:|---|")
            for c in CONDS:
                a = agg[c]
                L.append(f"| {c} | {a['a_5_10_mean']:.4f} | {[round(float(x), 4) for x in a['a_5_10_per_seed']]} |")
            L.append("")
    L.append("预注册对比：\n")
    L.append("```json")
    L.append(json.dumps(summary["contrasts_train"], ensure_ascii=False, indent=1))
    L.append("```")
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1500)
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
    ap.add_argument("--random_draws", type=int, default=10)
    ap.add_argument("--random_base_seed", type=int, default=20261222)
    ap.add_argument("--out", default="loop_routing_more_runs.json")
    ap.add_argument("--baseline", default="loop_routing_sum.json")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--eval_only", action="store_true", help="load checkpoints; never train")
    ap.add_argument("--force_train", action="store_true", help="retrain even if a checkpoint exists")
    args = ap.parse_args()

    DEV = set_device(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]
    out_path = resolve(args.out)
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)
    sum_path = derive_summary_path(out_path)
    print(f"device={DEV} seeds={seeds} out={out_path}", flush=True)

    runs = []
    if os.path.exists(out_path):
        try:
            runs = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            runs = []

    for seed in seeds:
        ckpt_path = derive_ckpt_path(out_path, seed)
        print(f"=== routing_more seed {seed} ===", flush=True)
        if os.path.exists(ckpt_path) and not args.force_train:
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            mk = ck["model_kwargs"]
            model = LR.LoopModel(p=mk["p"], seq_len=5, Kmax=mk["kmax"], d=mk["d"], n_heads=mk["n_heads"],
                                 d_ff=mk["d_ff"], n_experts=mk["experts"], topk=mk["topk"]).to(DEV)
            model.load_state_dict(ck["state_dict"])
            meta = ck["train_meta"]
            print(f"[s{seed}] loaded checkpoint {ckpt_path} (trained_this_run=False)", flush=True)
        else:
            if args.eval_only:
                raise FileNotFoundError(f"--eval_only but no checkpoint at {ckpt_path}")
            model, meta, tr, te = train_routing(args, seed)
            ck = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  "model_kwargs": {"p": args.p, "kmax": args.kmax, "d": args.d, "n_heads": args.n_heads,
                                   "d_ff": args.d_ff, "experts": args.experts, "topk": args.topk},
                  "train_meta": meta, "script": "loop_routing_more.py", "seed": seed}
            torch.save(ck, ckpt_path)
            print(f"[s{seed}] saved checkpoint {ckpt_path}; train_s={meta['train_seconds']:.1f} "
                  f"loss={meta['final_train_loss_recent']:.4f}", flush=True)
        tr, te = LR.build_task(p=args.p, ns=tuple(int(x) for x in args.ns.split(",")),
                               seed=args.data_seed, n_test=args.n_test)
        model.eval()

        # ---- loop-1 global pair from natural routing on TRAIN (all tokens)
        with torch.no_grad():
            nat_tr = forward_intervene(model, tr["X"].to(DEV), "natural")
        r1 = nat_tr["routes_all"][0].reshape(-1, args.topk).cpu()
        E = model.block.moe.n_experts
        counts = torch.bincount(r1.reshape(-1), minlength=E).float()
        order = sorted(range(E), key=lambda e: (-float(counts[e]), e))
        loop1_pair = sorted(order[:args.topk])
        loop1_counts = [int(c) for c in counts.tolist()]
        loop1_frac = [float(c) / float(r1.shape[0]) for c in counts.tolist()]
        print(f"[s{seed}] loop1 global pair (top-{args.topk} by train loop-1 usage) = {loop1_pair}; "
              f"counts={loop1_counts}", flush=True)

        ev_tr = eval_split(model, tr, args, seed, args.random_base_seed, loop1_pair)
        ev_te = eval_split(model, te, args, seed, args.random_base_seed, loop1_pair)

        run = {
            "seed": seed,
            "tag": "routing_more",
            "meta": meta,
            "loop1_group": {"pair": loop1_pair, "counts_all_tokens_train_loop1": loop1_counts,
                            "fractions_all_tokens_train_loop1": loop1_frac,
                            "n_tokens": int(r1.shape[0]), "n_experts": int(E), "topk": int(args.topk),
                            "selection": "top-topk experts by aggregate loop-1 selection count over all train tokens; ties -> lower expert id"},
            "random": {"draws_per_seed": int(args.random_draws), "base_seed": int(args.random_base_seed),
                       "rng_seed_formula": "base_seed + 1000*model_seed + draw",
                       "weights": "current router probs on the randomly selected pair, renormalised (TopKMoE forced convention)"},
            "train": ev_tr,
            "test": ev_te,
        }
        runs = [r for r in runs if r["seed"] != seed]
        runs.append(run)
        runs = sorted(runs, key=lambda r: r["seed"])
        json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
        a_tr = ev_tr["natural"]["acc"]
        a_fr = ev_tr["forced_loop1"]["acc"]
        print(f"[s{seed}] natural train acc: " + " ".join(f"{v:.3f}" for v in a_tr), flush=True)
        print(f"[s{seed}] forced  train acc: " + " ".join(f"{v:.3f}" for v in a_fr), flush=True)

    # ---- reproduction gate vs published loop_routing_sum.json
    baseline_path = resolve(args.baseline)
    repro = {"baseline": os.path.basename(baseline_path), "per_seed": {}, "all_match": False}
    if os.path.exists(baseline_path):
        bl = json.load(open(baseline_path, encoding="utf-8"))
        bl_runs = {int(r["seed"]): r for r in bl.get("runs", [])}
        ok = True
        for r in runs:
            s = int(r["seed"])
            if s not in bl_runs:
                repro["per_seed"][str(s)] = {"available": False}
                ok = False
                continue
            b = bl_runs[s]
            bn = np.array(b["natural_train"]["curves"]["acc"], dtype=np.float64)
            bf = np.array(b["forced_loop1_train"]["curves"]["acc"], dtype=np.float64)
            an = np.array(r["train"]["natural"]["acc"], dtype=np.float64)
            af = np.array(r["train"]["forced_loop1"]["acc"], dtype=np.float64)
            dn = float(np.max(np.abs(an - bn)))
            df = float(np.max(np.abs(af - bf)))
            same_n_params = (b.get("n_params") == r["meta"].get("n_params"))
            match = bool(dn <= 1e-9 and df <= 1e-9 and same_n_params)
            ok = ok and match
            repro["per_seed"][str(s)] = {
                "natural_max_abs_diff": dn, "forced_max_abs_diff": df,
                "n_params_match": bool(same_n_params),
                "final_loss_recent": {"baseline": b.get("final_train_loss_recent"), "rerun": r["meta"].get("final_train_loss_recent")},
                "match": match,
            }
        repro["all_match"] = bool(ok)
        print("reproduction:", json.dumps(repro, ensure_ascii=False), flush=True)
    else:
        print("WARNING: baseline summary not found:", baseline_path, flush=True)

    agg_train = aggregate(runs, "train")
    agg_test = aggregate(runs, "test")
    con = contrasts(agg_train, runs)
    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prereg": "loop_more.md section 3 (written 2026-12-22 22:12, before runs)",
        "tag": "routing_more",
        "config": vars(args),
        "n_seeds": len(runs), "seeds": [int(r["seed"]) for r in runs],
        "reproduction": repro,
        "aggregate": {"train": agg_train, "test": agg_test},
        "contrasts_train": con,
        "loop1_group_per_seed": {str(r["seed"]): r["loop1_group"] for r in runs},
    }
    json.dump(summary, open(sum_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = build_markdown(summary)
    md_path = sum_path.replace("_summary.json", "_tables.md")
    open(md_path, "w", encoding="utf-8").write(md)
    print(md)
    print("saved", out_path)
    print("saved", sum_path)
    print("saved", md_path)
    print("reproduction.all_match =", repro["all_match"], "| contrast decisions =",
          json.dumps({k: v.get("decision") for k, v in con.items() if isinstance(v, dict) and "decision" in v}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""2-03 small supplement (CPU only): structural mediation decomposition of the
natural-vs-forced-loop1 routing gap, using saved routing checkpoints + the train split.

Idea: `forced_loop1` reuses the loop-1 top-k expert set for loops 2..10.  On examples whose
natural routing never changes from the loop-1 set (all tokens/loops), the natural and forced
computations are IDENTICAL (deterministic), so their gain must be 0.  The whole natural-minus-
forced accuracy gap is therefore concentrated on examples whose routes change (M=1).  We report
  - M_all: fraction of examples with any all-token route change in loops 2..10 (vs loop 1)
  - M_sep: same at the SEP token
  - total gap on A510 (mean over readout cycles 5..10), gain on M=1 vs M=0, mediated share
  - within M=1: correlation between churn amount and per-example gain
  - paired t=6 correctness: nat-only-correct vs forced-only-correct, binomial two-sided p
This is a decomposition (not a randomised mediation experiment); it cannot rule out that route
change is a consequence rather than cause, so wording stays "structural/mediation-like".
Caveat: only 1 K value (n=6) in this routing task; 590 train examples; 3 seeds per config.

Run: $env:CUDA_VISIBLE_DEVICES=''; python loop_routing_mediation.py
"""
import json
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loop_routing as LR
import loop_routing_more as LRM

SEEDS = (0, 1, 2)
SOURCES = [
    ("base_e4_top2", "loop_routing_more_ckpt_s{seed}.pt", "more"),
    ("top1_e4", "loop_routing_sens_ckpt/routing_sens_ckpt_top1_e4_s{seed}.pt", "sens"),
    ("e2_top1", "loop_routing_sens_ckpt/routing_sens_ckpt_e2_top1_s{seed}.pt", "sens"),
    ("e2_top2", "loop_routing_sens_ckpt/routing_sens_ckpt_e2_top2_s{seed}.pt", "sens"),
    ("e8_top2", "loop_routing_sens_ckpt/routing_sens_ckpt_e8_top2_s{seed}.pt", "sens"),
    ("aux0_e4", "loop_routing_sens_ckpt/routing_sens_ckpt_aux0_e4_s{seed}.pt", "sens"),
    ("aux10_e4", "loop_routing_sens_ckpt/routing_sens_ckpt_aux10_e4_s{seed}.pt", "sens"),
]


def load_model(path, kind):
    ck = torch.load(os.path.join(HERE, path), map_location="cpu", weights_only=False)
    mt = ck["meta"] if kind == "sens" else ck.get("train_meta", {})
    if kind == "more":
        mk = ck["model_kwargs"]
        m = LR.LoopModel(p=mk["p"], seq_len=5, Kmax=mk["kmax"], d=mk["d"], n_heads=mk["n_heads"],
                         d_ff=mk["d_ff"], n_experts=mk["experts"], topk=mk["topk"])
        meta = {"experts": mk["experts"], "topk": mk["topk"], "aux_w": 0.02}
    else:
        m = LR.LoopModel(p=mt["p"], seq_len=5, Kmax=mt["kmax"], d=mt["d"], n_heads=mt["n_heads"],
                         d_ff=mt["d_ff"], n_experts=mt["experts"], topk=mt["topk"])
        meta = {"experts": mt["experts"], "topk": mt["topk"], "aux_w": mt["aux_w"]}
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, meta


def per_example_jaccard(r1, r2, E):
    """r1,r2: [B,T,k] long -> per-example mean jaccard over tokens [B]."""
    B, T, k = r1.shape
    a = torch.zeros(B * T, E, dtype=torch.bool)
    b = torch.zeros(B * T, E, dtype=torch.bool)
    a.scatter_(1, r1.reshape(-1, k), True)
    b.scatter_(1, r2.reshape(-1, k), True)
    inter = (a & b).sum(-1).float()
    union = (a | b).sum(-1).float().clamp_min(1.0)
    return (inter / union).view(B, T).mean(1)


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return None
    rx = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(np.float64)
    ry = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort").astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def binom_two_sided(a, b):
    n = a + b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(a, b) + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def analyze(model, tr):
    X = tr["X"]; Y = tr["Y"]
    B = X.shape[0]
    nat = LRM.forward_intervene(model, X, "natural")
    frc = LRM.forward_intervene(model, X, "forced_loop1")
    E = model.block.moe.n_experts
    ln, lf = nat["logits"].float(), frc["logits"].float()
    # scores over readout cycles 5..10 (indices 4..9), matching A510
    correct_n = (ln[4:10].argmax(-1) == Y[None]).float()       # [6,B]
    correct_f = (lf[4:10].argmax(-1) == Y[None]).float()
    score_n = correct_n.mean(0)                                # [B]
    score_f = correct_f.mean(0)
    gain = score_n - score_f                                   # [B]
    # route change: natural routing vs loop-1 route
    rs = nat["routes_sep"]                                     # [10,B,k]
    ra = nat["routes_all"]                                     # [10,B,T,k]
    jac_sep = torch.stack([per_example_jaccard(rs[0].unsqueeze(1), rs[k].unsqueeze(1), E) for k in range(1, 10)], 0)  # [9,B]
    jac_all = torch.stack([per_example_jaccard(ra[0], ra[k], E) for k in range(1, 10)], 0)                    # [9,B]
    chg_sep = (jac_sep < 0.999).any(0)                         # [B]
    chg_all = (jac_all < 0.999).any(0)
    churn_all = (1.0 - jac_all).mean(0)                        # amount of route change per example
    # natural vs forced route change (forced sets are loop1 set; report only natural)
    # sanity: on no-change examples natural and forced scores must be identical
    maxdiff_unchanged = float(gain[~chg_all].abs().max()) if (~chg_all).any() else None
    total_gap = float(gain.mean())
    res = {
        "n": int(B), "total_gap_A510": total_gap,
        "M_sep_frac": float(chg_sep.float().mean()), "M_all_frac": float(chg_all.float().mean()),
        "mean_churn_all_on_changed": float(churn_all[chg_all].mean()) if chg_all.any() else None,
        "gain_mean_on_M1": float(gain[chg_all].mean()) if chg_all.any() else None,
        "gain_mean_on_M0": float(gain[~chg_all].mean()) if (~chg_all).any() else None,
        "max_abs_gain_on_M0": maxdiff_unchanged,
        "mediated_contribution": float(gain[chg_all].sum() / B),
        "mediated_share_all": float(gain[chg_all].sum() / (gain.sum() + 1e-12)) if gain.sum() != 0 else None,
        "pearson_churn_vs_gain_on_M1": pearson(churn_all[chg_all], gain[chg_all]) if chg_all.any() else None,
        "spearman_churn_vs_gain_on_M1": spearman(churn_all[chg_all], gain[chg_all]) if chg_all.any() else None,
    }
    # t=6 paired correctness (the trained readout cycle)
    cn = correct_n[1].bool(); cf = correct_f[1].bool()
    nat_only = int((cn & ~cf).sum()); frc_only = int((~cn & cf).sum())
    res.update({"t6_nat_acc": float(cn.float().mean()), "t6_frc_acc": float(cf.float().mean()),
                "t6_nat_only": nat_only, "t6_frc_only": frc_only,
                "t6_mcnemar_binom_p": binom_two_sided(nat_only, frc_only),
                "t6_nat_only_frac_with_route_change": float(chg_all[cn & ~cf].float().mean()) if nat_only else None,
                "t6_frc_only_frac_with_route_change": float(chg_all[~cn & cf].float().mean()) if frc_only else None})
    # gain polarity split
    res["gainers_frac"] = float((gain > 0).float().mean()); res["losers_frac"] = float((gain < 0).float().mean())
    return res


def main():
    tr, te = LR.build_task(p=11, ns=(6,), seed=0, n_test=400)
    out = {"note": "CPU-only structural mediation decomposition on train split (590 examples, K=6, "
                   "A510=cycles 5..10). Natural vs forced_loop1. Causal claim limited: route change is "
                   "measured under natural and cannot be randomised; M=0 => identical computation by determinism.",
           "n_train": int(tr["X"].shape[0]), "n_test": int(te["X"].shape[0]), "configs": {}}
    for name, path, kind in SOURCES:
        runs = []
        for seed in SEEDS:
            p = os.path.join(HERE, path.format(seed=seed))
            if not os.path.exists(p):
                continue
            m, meta = load_model(path.format(seed=seed), kind)
            r = analyze(m, tr)
            r["seed"] = seed
            r["experts"] = meta["experts"]; r["topk"] = meta["topk"]
            runs.append(r)
            def _f(v, nd=4, sign=False):
                if v is None:
                    return "None"
                return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}")
            print(f"{name:12s} s{seed}: gap {r['total_gap_A510']:+.4f} M_all {r['M_all_frac']:.3f} M_sep {r['M_sep_frac']:.3f} "
                  f"gain|M1 {_f(r['gain_mean_on_M1'],4,True)} gain|M0 {_f(r['gain_mean_on_M0'],4,True)} share {_f(r['mediated_share_all'],3)} "
                  f"rho_churn {_f(r['spearman_churn_vs_gain_on_M1'],3)} t6 pair nat_only {r['t6_nat_only']} frc_only {r['t6_frc_only']} p={r['t6_mcnemar_binom_p']:.3g}")
        if not runs:
            continue
        def agg(key):
            vals = [r[key] for r in runs if r[key] is not None]
            return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "per_seed": vals} if vals else None
        out["configs"][name] = {
            "n_seeds": len(runs), "runs": runs,
            "aggregate": {k: agg(k) for k in ["total_gap_A510", "M_sep_frac", "M_all_frac", "gain_mean_on_M1",
                                              "gain_mean_on_M0", "mediated_share_all", "pearson_churn_vs_gain_on_M1",
                                              "spearman_churn_vs_gain_on_M1", "t6_nat_acc", "t6_frc_acc",
                                              "t6_nat_only", "t6_frc_only", "t6_mcnemar_binom_p"]},
        }
    json.dump(out, open(os.path.join(HERE, "loop_routing_mediation.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved loop_routing_mediation.json")


if __name__ == "__main__":
    main()

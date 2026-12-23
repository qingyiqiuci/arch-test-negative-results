"""Analyze the predictor-MSE diagnostic for the 6-02 adaptive pilot.

Loads jepa_adaptive_predictor.json (per-example predictor MSE, K=2 masks,
replayed c9 JEPA pre) and the deployed c9/c6 jepa_ft ckpts; reports AUROC of
predictor MSE for c9 errors, val-selected triage, and cost-adjusted FLOPs.
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from compression import DEV, gen_data
from jepa_v2 import set_seed, make_model


def base_cfg():
    return dict(d=128, n_layers=4, n_heads=4, d_ff=256, d_ff_p=256)


def load_model(mode, c, path, cfg):
    set_seed(0)
    m = make_model(mode, c, cfg)
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


@torch.no_grad()
def logits_of(model, X, bs=256):
    return torch.cat([model(X[i:i + bs]).float().cpu() for i in range(0, X.shape[0], bs)])


def auroc(score, y):
    score = np.asarray(score, float); y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort"); s = score[order]
    ranks = np.empty(len(score)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def triage_at(sig, c9, c6, y, tau):
    rerun = sig > tau
    pred = np.where(rerun, c6, c9)
    wrong = c9 != y
    return {"tau": float(tau) if np.isfinite(tau) else (float("inf") if tau > 0 else float("-inf")),
            "rerun_rate": float(rerun.mean()), "acc": float((pred == y).mean()),
            "c9_error_recall": float((rerun & wrong).sum() / max(1, wrong.sum())),
            "rerun_precision": float((rerun & wrong).sum() / max(1, rerun.sum())),
            "n_rerun": int(rerun.sum()), "n_c9_wrong": int(wrong.sum())}


def main():
    cfg = base_cfg()
    main_j = json.load(open(os.path.join(HERE, "jepa_adaptive.json"), encoding="utf-8"))
    pred_j = json.load(open(os.path.join(HERE, "jepa_adaptive_predictor.json"), encoding="utf-8"))
    c9f = main_j["flops"]["c9_e2e"]; c6f = main_j["flops"]["c6_e2e"]
    Xv, Yv = gen_data(3000, seed=303); Xt, Yt = gen_data(3000, seed=202)
    yv, yt = Yv.cpu().numpy(), Yt.cpu().numpy()
    out = {"flops": {"c9_e2e": c9f, "c6_e2e": c6f}, "per_seed": {}}
    for seed in (0, 1, 2):
        m9 = load_model("perceiver2", 9, os.path.join(HERE, f"jepa_v2_ckpt_jepa_hop2_perceiver2_c9_jepa_ft_s{seed}.pt"), cfg)
        m6 = load_model("perceiver2", 6, os.path.join(HERE, f"jepa_v2_ckpt_jepa_hop2_perceiver2_c6_jepa_ft_s{seed}.pt"), cfg)
        m6s = load_model("perceiver2", 6, os.path.join(HERE, f"jepa_v2_ckpt_perceiver_hop2_perceiver2_c6_sup_long_s{seed}.pt"), cfg)
        p9v = logits_of(m9, Xv).argmax(-1).numpy(); p9t = logits_of(m9, Xt).argmax(-1).numpy()
        p6v = logits_of(m6, Xv).argmax(-1).numpy(); p6t = logits_of(m6, Xt).argmax(-1).numpy()
        p6sv = logits_of(m6s, Xv).argmax(-1).numpy(); p6st = logits_of(m6s, Xt).argmax(-1).numpy()
        del m9, m6, m6s
        rec = pred_j["per_seed"][str(seed)]
        msev = np.array(rec["mse_val"]); mset = np.array(rec["mse_test"])
        extra = rec["extra_flops_total"]
        r = {"extra_flops_total": extra, "pre_final_mse": rec["pre_final_mse"],
             "auroc_val": auroc(msev, p9v != yv), "auroc_test": auroc(mset, p9t != yt),
             "mse_mean_correct_val": float(msev[p9v == yv].mean()), "mse_mean_wrong_val": float(msev[p9v != yv].mean()) if (p9v != yv).any() else None,
             "mse_mean_correct_test": float(mset[p9t == yt].mean()), "mse_mean_wrong_test": float(mset[p9t != yt].mean()) if (p9t != yt).any() else None,
             "selected": {}}
        for cm, p6vv, p6tt in (("c6_jepa_ft", p6v, p6t), ("c6_sup_long", p6sv, p6st)):
            target = float((p6vv == yv).mean())
            best = None
            for tau in np.unique(msev):
                mm = triage_at(msev, p9v, p6vv, yv, tau)
                if mm["acc"] >= target - 1e-12 and (best is None or tau > best[0]):
                    best = (tau, mm)
            if best is None:
                tau = float(msev.min() - 1.0); mv = triage_at(msev, p9v, p6vv, yv, tau)
            else:
                tau, mv = best
            mt = triage_at(mset, p9t, p6tt, yt, tau)
            r["selected"][cm] = {"tau": float(tau), "val": mv, "test": mt,
                                 "test_avg_two_pass_incl_signal": c9f + extra + mt["rerun_rate"] * c6f,
                                 "test_avg_delta_incl_signal": c9f + extra + mt["rerun_rate"] * (c6f - c9f),
                                 "signal_cost_alone": extra}
        out["per_seed"][str(seed)] = r
        print(f"seed {seed}: AUROC val {r['auroc_val']:.3f} test {r['auroc_test']:.3f} | "
              f"mse correct/wrong val {r['mse_mean_correct_val']:.4f}/{r['mse_mean_wrong_val']} test {r['mse_mean_correct_test']:.4f}/{r['mse_mean_wrong_test']} | extra {extra/1e6:.3f}M")
        for cm in ("c6_jepa_ft", "c6_sup_long"):
            z = r["selected"][cm]
            print(f"   {cm}: tau {z['tau']:.5g} test acc {z['test']['acc']:.4f} rerun {z['test']['rerun_rate']:.4f} "
                  f"avg2pass(incl signal) {z['test_avg_two_pass_incl_signal']/1e6:.3f}M avgdelta {z['test_avg_delta_incl_signal']/1e6:.3f}M")
    # aggregate AUROC over seeds with errors
    for key in ("auroc_val", "auroc_test"):
        vals = [out["per_seed"][str(s)][key] for s in (0, 1, 2)]
        out[key + "_mean_nonnan"] = float(np.nanmean(vals))
    with open(os.path.join(HERE, "jepa_adaptive_predictor_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved jepa_adaptive_predictor_analysis.json")
    print("AUROC means (non-NaN):", out["auroc_val_mean_nonnan"], out["auroc_test_mean_nonnan"])


if __name__ == "__main__":
    main()

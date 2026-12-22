"""Aggregate loop_periodicity_runs.json (train-distribution diagnostics + test).
Usage: python arch_test/analyze_loop.py [runs.json] [out.json]
"""
import json, sys
import numpy as np

runs_path = sys.argv[1] if len(sys.argv) > 1 else "arch_test/loop_periodicity_runs.json"
out_path = sys.argv[2] if len(sys.argv) > 2 else "arch_test/loop_periodicity.json"
raw = json.load(open(runs_path, encoding="utf-8"))
runs = raw["runs"] if isinstance(raw, dict) else raw
agg = {}
for mode in sorted(set(r["mode"] for r in runs)):
    rs = [r for r in runs if r["mode"] == mode]
    out = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs]}
    for split in ("eval", "eval_train"):
        evs = [r[split] for r in rs if split in r]
        if not evs:
            continue
        A = np.array([e["curves"]["acc"] for e in evs])
        NLL = np.array([e["curves"]["nll"] for e in evs])
        TOP1P = np.array([e["curves"]["top1p"] for e in evs])
        ENT = np.array([e["curves"]["entropy"] for e in evs])
        DR = np.array([e["hidden"]["step"]["delta_rel"] for e in evs])
        DA = np.array([e["hidden"]["step"]["delta_abs"] for e in evs])
        CA = np.array([e["hidden"]["step"]["cos_adjacent"] for e in evs])
        best = A.argmax(1) + 1
        # plateau start: first K such that all later acc means are >= max(mean)-0.005
        meanA = A.mean(0)
        plate = None
        for k in range(len(meanA)):
            if np.all(meanA[k:] >= meanA.max() - 0.005):
                plate = k + 1
                break
        # per-lag sims
        sim_keys = ["state_sim", "centered_state_sim", "delta_direction_sim"]
        sims = {}
        for key in sim_keys:
            lags = sorted(evs[0]["hidden"][key].keys(), key=int)
            sims[key] = {lag: {"mean": float(np.mean([e["hidden"][key][lag] for e in evs])),
                               "sd": float(np.std([e["hidden"][key][lag] for e in evs], ddof=1)) if len(evs) > 1 else 0.0}
                         for lag in lags}
        # scalar acf / fft
        sc = {}
        for name in evs[0]["scalar_periodicity"]:
            acf = {}
            for lag in evs[0]["scalar_periodicity"][name]["acf"]:
                acf[lag] = float(np.mean([e["scalar_periodicity"][name]["acf"][lag] for e in evs]))
            dom = [e["scalar_periodicity"][name]["fft"]["dominant_period"] for e in evs]
            share = [e["scalar_periodicity"][name]["fft"]["dominant_share"] for e in evs]
            pows = {}
            for p in evs[0]["scalar_periodicity"][name]["fft"]["power"]:
                pows[p] = float(np.mean([e["scalar_periodicity"][name]["fft"]["power"][p] for e in evs]))
            tot = sum(pows.values()) + 1e-12
            sc[name] = {"acf_mean": acf, "fft_power_mean": pows,
                        "fft_share_by_period": {p: v / tot for p, v in pows.items()},
                        "dominant_period_per_seed": dom, "dominant_share_per_seed": share}
        sym = {}
        for key in evs[0]["symbols"]:
            vals = [e["symbols"][key] for e in evs]
            if isinstance(vals[0], dict):
                sym[key] = {kk: float(np.mean([v[kk] for v in vals])) for kk in vals[0]}
            else:
                sym[key] = {"mean": float(np.mean(vals)),
                            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        routing = None
        if evs[0]["routing"] is not None:
            routing = {
                "switch_rate_overall_mean": float(np.mean([e["routing"]["switch_rate_overall"] for e in evs])),
                "switch_rate_by_k_mean": np.array([e["routing"]["switch_rate_by_k"] for e in evs]).mean(0).tolist(),
                "constant_route_frac_mean": float(np.mean([e["routing"]["constant_route_frac"] for e in evs])),
                "route_period2_frac_mean": float(np.mean([e["routing"]["exact_route_period2_frac"] for e in evs])),
                "route_entropy_by_k_mean": np.array([e["routing"]["route_entropy_by_k"] for e in evs]).mean(0).tolist(),
                "usage_mean_mean": np.array([e["routing"]["usage_mean"] for e in evs]).mean(0).tolist(),
            }
        out[split] = {
            "n_eval": evs[0]["n_eval"],
            "acc_mean": meanA.tolist(), "acc_sd": A.std(0, ddof=1).tolist() if len(evs) > 1 else [0.0] * A.shape[1],
            "acc_per_seed": A.tolist(),
            "best_cycle_per_seed": best.tolist(),
            "best_acc_per_seed": A.max(1).tolist(),
            "mean_best_cycle": float(best.mean()), "mean_best_acc": float(A.max(1).mean()),
            "plateau_start_mean": plate,
            "acc_at_4": float(meanA[3]), "acc_at_5": float(meanA[4]), "acc_at_6": float(meanA[5]),
            "acc_at_10": float(meanA[9]),
            "post6_range_mean": float(np.mean(A[:, 5:].max(1) - A[:, 5:].min(1))),
            "drop_5_to_10_mean": float(np.mean(A[:, 4] - A[:, 9])),
            "nll_mean": NLL.mean(0).tolist(),
            "top1p_mean": TOP1P.mean(0).tolist(),
            "entropy_mean": ENT.mean(0).tolist(),
            "delta_abs_mean": DA.mean(0).tolist(),
            "delta_rel_mean": DR.mean(0).tolist(),
            "cos_adjacent_mean": CA.mean(0).tolist(),
            "odd_even_delta_rel_mean": float(np.mean([e["hidden"].get("delta_rel_odd_even", {}).get("ratio_odd_over_even", np.nan) for e in evs])),
            "sims": sims,
            "scalar": sc,
            "symbols": sym,
            "routing": routing,
        }
    agg[mode] = out

summary = {"runs_file": runs_path, "tag": raw.get("tag") if isinstance(raw, dict) else None,
           "config": raw.get("config") if isinstance(raw, dict) else None,
           "aggregate": agg}
json.dump(summary, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out_path)
for mode, o in agg.items():
    for split in ("eval_train", "eval"):
        if split not in o:
            continue
        s = o[split]
        print(f"\n## {mode} / {split} (n={s['n_eval']}, seeds={o['n_seeds']})")
        print("acc      :", " ".join(f"{v:.3f}" for v in s["acc_mean"]))
        print("acc_sd   :", " ".join(f"{v:.3f}" for v in s["acc_sd"]))
        print("nll      :", " ".join(f"{v:.3f}" for v in s["nll_mean"]))
        print("delta_rel:", " ".join(f"{v:.3f}" for v in s["delta_rel_mean"]))
        print("best K per seed:", s["best_cycle_per_seed"], "mean best acc", round(s["mean_best_acc"], 4),
              "plateau from", s["plateau_start_mean"])
        print("acc4/5/6/10:", round(s["acc_at_4"], 4), round(s["acc_at_5"], 4), round(s["acc_at_6"], 4), round(s["acc_at_10"], 4),
              "post6 range", round(s["post6_range_mean"], 4), "drop5->10", round(s["drop_5_to_10_mean"], 4))
        print("centered sim:", {k: round(v["mean"], 3) for k, v in s["sims"]["centered_state_sim"].items()})
        print("delta dir sim:", {k: round(v["mean"], 3) for k, v in s["sims"]["delta_direction_sim"].items()})
        print("symbols: switch", round(s["symbols"]["adjacent_switch_rate"]["mean"], 3),
              "period2", round(s["symbols"]["exact_period_2_nonconstant_frac"]["mean"], 3),
              "period3", round(s["symbols"]["exact_period_3_nonconstant_frac"]["mean"], 3),
              "last4alt", round(s["symbols"]["last4_alternating_frac"]["mean"], 3))
        for name in ("delta_rel", "entropy", "top1p"):
            print(f"  {name} fft share:", {p: round(v, 3) for p, v in s["scalar"][name]["fft_share_by_period"].items()},
                  "acf:", {k: round(v, 3) for k, v in s["scalar"][name]["acf_mean"].items()})
        if s["routing"]:
            r = s["routing"]
            print("routing: entropy_k", [round(v, 2) for v in r["route_entropy_by_k_mean"]],
                  "switch_k", [round(v, 2) for v in r["switch_rate_by_k_mean"]],
                  "const", round(r["constant_route_frac_mean"], 3), "p2", round(r["route_period2_frac_mean"], 3))

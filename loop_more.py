"""#1c supplementary analysis: fixed-K=3/9 scan and random-K + learned step embedding.

Pure CPU, read-only analysis of JSON produced by the unmodified `loop_chase.py`.
It never trains and never modifies existing files; it writes:
  - loop_more_chase_summary.json  (new, combined summary + prereg criteria checks)
  - loop_more_chase_tables.md     (markdown tables generated from the JSON)
(default names; override with --out / --markdown_out).

Preregistration: loop_more.md section 2 (written 2026-12-22 22:12, before runs).

Usage (after the three new runs exist in the arch_test directory):
  python loop_more.py
Usage (smoke artifacts in loop_more_smoke/):
  python loop_more.py --dir loop_more_smoke --fixed3 loop_chase_fixed3_smoke_summary.json \
      --fixed9 loop_chase_fixed9_smoke_summary.json --learned loop_chase_learned_smoke_summary.json \
      --allow-config-mismatch --out loop_more_chase_smoke_summary.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# fields that must be identical between the baseline chase_main config and a new run
SHARED_FIELDS = ["steps", "bs", "lr", "lr_min", "warmup", "p", "kmax", "n_rows", "n_test",
                 "data_seed", "d", "n_heads", "d_ff", "experts", "aux_w"]
FIXED_KS = [3, 6, 9]
K_LIST = list(range(1, 11))


def resolve(path, base):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.join(base, path)


def rel(path, base):
    try:
        return os.path.relpath(path, base).replace("\\", "/")
    except Exception:
        return path


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_dataset(summary_path, runs_path, mode_key, tag, mode, base):
    """Extract one (tag, mode) dataset's per-K accuracy + auxiliary numbers."""
    s = load_json(summary_path)
    cfg = s["config"]
    agg = s["aggregate"][mode_key]
    per_seed = [[float(v) for v in row] for row in agg["acc_per_seed"]]
    acc_mean = [float(v) for v in agg["acc_mean"]]
    acc_sd = [float(v) for v in agg["acc_sd"]]
    out = {
        "source_summary": rel(summary_path, base),
        "source_runs": rel(runs_path, base) if os.path.exists(runs_path) else None,
        "tag": tag,
        "mode": mode,
        "mode_key": mode_key,
        "config": cfg,
        "n_seeds": int(agg["n_seeds"]),
        "acc_mean": acc_mean,
        "acc_sd": acc_sd,
        "acc_per_seed": per_seed,
        "best_k_per_seed": [int(np.argmax(row)) + 1 for row in per_seed],
        "peak_k_mean": int(np.argmax(acc_mean)) + 1,
        "peak_acc_mean": float(np.max(acc_mean)),
        "n_params": None,
        "n_train_per_seed": None,
        "nll_mean": None,
        "nll_sd": None,
        "seeds": list(range(len(per_seed))),
    }
    if os.path.exists(runs_path):
        runs = load_json(runs_path)
        sel = [r for r in runs if r.get("tag", tag) == tag and r.get("mode", mode) == mode]
        if not sel:
            # tolerate smoke tags / renamed metadata: fall back to the summary's own tag
            alt_tag = s.get("tag")
            sel = [r for r in runs if r.get("tag", alt_tag) == alt_tag and r.get("mode", mode) == mode]
            if sel:
                tag = alt_tag
                out["tag"] = tag
        sel = sorted(sel, key=lambda r: r["seed"])
        if sel:
            out["seeds"] = [int(r["seed"]) for r in sel]
            out["n_params"] = [int(r["n_params"]) for r in sel]
            out["n_train_per_seed"] = [int(r["n_train"]) for r in sel]
            nll = np.array([r["nll_by_k"] for r in sel], dtype=np.float64)
            out["nll_mean"] = nll.mean(0).tolist()
            out["nll_sd"] = (nll.std(0, ddof=1).tolist() if len(sel) > 1 else [0.0] * nll.shape[1])
            # sanity: runs-level acc must agree with summary
            acc_runs = np.array([r["acc_by_k"] for r in sel], dtype=np.float64)
            out["runs_vs_summary_max_abs_diff"] = float(np.max(np.abs(acc_runs - np.array(per_seed))))
    return out


def check_compat(ref_cfg, cfg, *, expect_fixed_k=None, expect_step_mode=None):
    """Return list of config mismatches vs the chase_main baseline."""
    problems = []
    for k in SHARED_FIELDS:
        a = ref_cfg.get(k)
        b = cfg.get(k)
        try:
            same = float(a) == float(b)
        except Exception:
            same = a == b
        if not same:
            problems.append(f"{k}: baseline={a!r} new={b!r}")
    if expect_fixed_k is not None and int(cfg.get("fixed_k", -1)) != int(expect_fixed_k):
        problems.append(f"fixed_k: expected {expect_fixed_k}, got {cfg.get('fixed_k')!r}")
    if expect_step_mode is not None and cfg.get("step_mode") != expect_step_mode:
        problems.append(f"step_mode: expected {expect_step_mode!r}, got {cfg.get('step_mode')!r}")
    return problems


def mean_of(acc, ks):
    idx = [k - 1 for k in ks]
    return float(np.mean(np.asarray(acc, dtype=np.float64)[idx]))


def fixed_sweep(rows, fixed_pts):
    """rows: dict label -> dataset; fixed_pts: dict trainK -> label."""
    out_rows = []
    for train_k in FIXED_KS:
        label = fixed_pts[train_k]
        d = rows[label]
        acc_mean = np.asarray(d["acc_mean"], dtype=np.float64)
        other = np.delete(acc_mean, train_k - 1)
        out_rows.append({
            "train_k": train_k, "label": label,
            "source_summary": d["source_summary"], "source_runs": d["source_runs"],
            "seeds": d["seeds"], "n_seeds": d["n_seeds"],
            "acc_mean": d["acc_mean"], "acc_sd": d["acc_sd"],
            "acc_per_seed": d["acc_per_seed"],
            "best_k_per_seed": d["best_k_per_seed"],
            "peak_k_mean": d["peak_k_mean"], "peak_acc_mean": d["peak_acc_mean"],
            "train_k_acc_mean": float(acc_mean[train_k - 1]),
            "train_k_acc_sd": float(d["acc_sd"][train_k - 1]),
            "gap_train_k_minus_other_mean": float(acc_mean[train_k - 1] - other.mean()),
            "gap_to_adjacent": {
                "minus1": (float(acc_mean[train_k - 2] - acc_mean[train_k - 1]) if train_k > 1 else None),
                "plus1": (float(acc_mean[train_k] - acc_mean[train_k - 1]) if train_k < 10 else None),
            },
            "nll_mean": d["nll_mean"], "n_params": d["n_params"],
            "n_train_per_seed": d["n_train_per_seed"],
        })
    # P1: phase-lock peak moves with train K
    p1 = {}
    for train_k in (3, 9):
        r = [x for x in out_rows if x["train_k"] == train_k][0]
        per_seed_peak = [int(v) for v in r["best_k_per_seed"]]
        n_at = int(sum(1 for v in per_seed_peak if v == train_k))
        p1[f"fixed{train_k}"] = {
            "train_k": train_k,
            "mean_peak_k": r["peak_k_mean"],
            "per_seed_peak_k": per_seed_peak,
            "n_seeds_peak_at_train_k": n_at,
            "n_seeds": r["n_seeds"],
            "mean_peak_is_train_k": bool(r["peak_k_mean"] == train_k),
            "pass": bool(r["peak_k_mean"] == train_k and n_at >= 2),
        }
    p1["all_pass"] = bool(all(p1[f"fixed{k}"]["pass"] for k in (3, 9)))
    # P2: diagonal dominance in the 3x10 matrix
    cols = {}
    for k in FIXED_KS:
        vals = {}
        for train_k in FIXED_KS:
            r = [x for x in out_rows if x["train_k"] == train_k][0]
            vals[f"fixed{train_k}"] = float(r["acc_mean"][k - 1])
        diag_label = f"fixed{k}"
        others = [v for lab, v in vals.items() if lab != diag_label]
        cols[str(k)] = {
            "values": vals,
            "diag_model": diag_label,
            "diag_value": vals[diag_label],
            "diag_margin_vs_best_other": float(vals[diag_label] - max(others)),
            "diag_highest": bool(vals[diag_label] > max(others)),
        }
    p2 = {"columns": cols, "all_pass": bool(all(c["diag_highest"] for c in cols.values()))}
    return {"rows": out_rows, "P1": p1, "P2": p2,
            "note": "P2 is secondary/supporting; P1 is the primary criterion."}


def learned_compare(none_d, learned_d, allow_mismatch=False):
    # align per-seed rows by seed id; for real runs both are [0,1,2].
    if none_d["seeds"] != learned_d["seeds"] and not allow_mismatch:
        raise ValueError(f"seed order mismatch: {none_d['seeds']} vs {learned_d['seeds']}")
    common = sorted(set(none_d["seeds"]) & set(learned_d["seeds"]))
    if not common:
        raise ValueError("no common seeds between none and learned runs")
    i_n = [none_d["seeds"].index(s) for s in common]
    i_l = [learned_d["seeds"].index(s) for s in common]
    per_none = np.asarray(none_d["acc_per_seed"], dtype=np.float64)[i_n]
    per_learn = np.asarray(learned_d["acc_per_seed"], dtype=np.float64)[i_l]
    a_none = per_none.mean(0)
    a_learn = per_learn.mean(0)
    delta = a_learn - a_none
    delta_per_seed = per_learn - per_none
    d13 = float(delta[:3].mean())
    d1 = float(delta[0])
    l1 = {"delta_mean_k1_3": d13, "delta_mean_k1": d1,
          "threshold_k1_3": 0.08, "threshold_k1": 0.05,
          "pass": bool(d13 >= 0.08 - 1e-12 and d1 >= 0.05 - 1e-12)}
    hi = list(range(6, 11))
    hi_learn = [float(a_learn[k - 1]) for k in hi]
    hi_delta = [float(delta[k - 1]) for k in hi]
    l2 = {"k_ge_6_learned_mean": hi_learn,
          "k_ge_6_delta": hi_delta,
          "all_learned_k_ge_6_ge_0.95": bool(all(v >= 0.95 - 1e-12 for v in hi_learn)),
          "no_k_ge_6_drop_gt_0.03": bool(all(v >= -0.03 - 1e-12 for v in hi_delta)),
          "pass": bool(all(v >= 0.95 - 1e-12 for v in hi_learn) and all(v >= -0.03 - 1e-12 for v in hi_delta))}
    k1_3_learn = [float(a_learn[k - 1]) for k in (1, 2, 3)]

    def _aligned(d, idx):
        dd = dict(d)
        dd["acc_per_seed"] = [d["acc_per_seed"][i] for i in idx]
        dd["seeds"] = list(common)
        dd["n_seeds"] = len(common)
        arr = np.asarray(dd["acc_per_seed"], dtype=np.float64)
        dd["acc_mean"] = arr.mean(0).tolist()
        dd["acc_sd"] = (arr.std(0, ddof=1).tolist() if len(common) > 1 else [0.0] * arr.shape[1])
        dd["best_k_per_seed"] = [int(np.argmax(row)) + 1 for row in dd["acc_per_seed"]]
        return dd

    out = {
        "none": _aligned(none_d, i_n), "learned": _aligned(learned_d, i_l),
        "aligned_seeds": common, "seed_sets_equal": bool(none_d["seeds"] == learned_d["seeds"]),
        "delta_mean": delta.tolist(),
        "delta_per_seed": delta_per_seed.tolist(),
        "delta_mean_k1_3": d13, "delta_mean_k1": d1,
        "delta_mean_k2": float(delta[1]), "delta_mean_k3": float(delta[2]),
        "L1": l1, "L2": l2,
        "k1_3_learned_mean": k1_3_learn,
        "k1_3_none_mean": [float(a_none[k - 1]) for k in (1, 2, 3)],
        "n_params_none": none_d["n_params"], "n_params_learned": learned_d["n_params"],
        "note": "L1 is the primary criterion; L2 is a guardrail (high-K saturation must hold).",
    }
    return out


def fmt_pm(mean, sd, digits=3):
    return f"{mean:.{digits}f}±{sd:.{digits}f}"


def build_markdown(res):
    L = []
    fs = res["fixed_sweep"]
    L.append("### #1c-A fixed-K 扫描（test acc by K；3 seeds 均值，每 K n=200）\n")
    L.append("| trainK | " + " | ".join(f"K={k}" for k in K_LIST) + " | best-K per seed |")
    L.append("|---|" + "---:|" * len(K_LIST) + "---|")
    for r in fs["rows"]:
        L.append(f"| fixed-{r['train_k']} | " + " | ".join(f"{v:.3f}" for v in r["acc_mean"]) +
                 f" | {r['best_k_per_seed']} |")
    L.append("")
    L.append("sd（3 seeds）：\n")
    L.append("| trainK | " + " | ".join(f"K={k}" for k in K_LIST) + " |")
    L.append("|---|" + "---:|" * len(K_LIST))
    for r in fs["rows"]:
        L.append(f"| fixed-{r['train_k']} | " + " | ".join(f"{v:.3f}" for v in r["acc_sd"]) + " |")
    L.append("")
    L.append("P1（峰值随训练 K 移动）：" + json.dumps(fs["P1"], ensure_ascii=False))
    L.append("")
    L.append("P2（对角线主导，次判据）：" + json.dumps(fs["P2"], ensure_ascii=False))
    L.append("")
    lr = res["learned"]
    L.append("### #1c-B random-K：step_mode learned vs none（test acc by K）\n")
    L.append("| step_mode | " + " | ".join(f"K={k}" for k in K_LIST) + " |")
    L.append("|---|" + "---:|" * len(K_LIST))
    for name, key in (("none（既有 chase_main baseline）", "none"), ("learned（新）", "learned")):
        d = lr[key]
        L.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in d["acc_mean"]) + " |")
    L.append("| Δ（learned − none） | " + " | ".join(f"{v:+.3f}" for v in lr["delta_mean"]) + " |")
    L.append("| none sd | " + " | ".join(f"{v:.3f}" for v in lr["none"]["acc_sd"]) + " |")
    L.append("| learned sd | " + " | ".join(f"{v:.3f}" for v in lr["learned"]["acc_sd"]) + " |")
    L.append("")
    L.append("L1（主判据）：" + json.dumps(lr["L1"], ensure_ascii=False))
    L.append("")
    L.append("L2（护栏）：" + json.dumps(lr["L2"], ensure_ascii=False))
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=HERE, help="directory containing summary/run JSONs")
    ap.add_argument("--baseline", default="loop_chase_summary.json")
    ap.add_argument("--baseline_runs", default="loop_chase_runs.json")
    ap.add_argument("--fixed3", default="loop_chase_fixed3_summary.json")
    ap.add_argument("--fixed3_runs", default="loop_chase_fixed3_runs.json")
    ap.add_argument("--fixed9", default="loop_chase_fixed9_summary.json")
    ap.add_argument("--fixed9_runs", default="loop_chase_fixed9_runs.json")
    ap.add_argument("--learned", default="loop_chase_learned_summary.json")
    ap.add_argument("--learned_runs", default="loop_chase_learned_runs.json")
    ap.add_argument("--out", default="loop_more_chase_summary.json")
    ap.add_argument("--markdown_out", default="loop_more_chase_tables.md")
    ap.add_argument("--allow-config-mismatch", action="store_true")
    args = ap.parse_args()

    base = os.path.abspath(args.dir)
    paths = {k: resolve(getattr(args, k), base) for k in
             ["baseline", "baseline_runs", "fixed3", "fixed3_runs", "fixed9", "fixed9_runs",
              "learned", "learned_runs"]}
    missing = [rel(p, base) for p in paths.values() if p is not None and not os.path.exists(p)]
    if missing:
        print("MISSING inputs:", missing)
        sys.exit(2)

    base_s = load_json(paths["baseline"])
    ref_cfg = base_s["config"]
    base_rand = load_dataset(paths["baseline"], paths["baseline_runs"], "rand", "chase_main", "rand", base)
    base_fixed = load_dataset(paths["baseline"], paths["baseline_runs"], "fixed", "chase_main", "fixed", base)
    f3 = load_dataset(paths["fixed3"], paths["fixed3_runs"], "fixed", "chase_fixed3", "fixed", base)
    f9 = load_dataset(paths["fixed9"], paths["fixed9_runs"], "fixed", "chase_fixed9", "fixed", base)
    lr = load_dataset(paths["learned"], paths["learned_runs"], "rand", "chase_learned", "rand", base)

    checks = {
        "fixed3_vs_baseline": check_compat(ref_cfg, f3["config"], expect_fixed_k=3, expect_step_mode="none"),
        "fixed9_vs_baseline": check_compat(ref_cfg, f9["config"], expect_fixed_k=9, expect_step_mode="none"),
        "learned_vs_baseline": check_compat(ref_cfg, lr["config"], expect_step_mode="learned"),
        "baseline_fixed6_step_mode": ref_cfg.get("step_mode"),
        "seeds": {k: d["seeds"] for k, d in
                  [("baseline_rand", base_rand), ("baseline_fixed", base_fixed),
                   ("fixed3", f3), ("fixed9", f9), ("learned", lr)]},
        "seed_sets_ok": bool(all(d["seeds"] == [0, 1, 2] for d in [base_rand, base_fixed, f3, f9, lr])),
        "n_seeds": {"fixed3": f3["n_seeds"], "fixed9": f9["n_seeds"], "learned": lr["n_seeds"],
                    "baseline_rand": base_rand["n_seeds"], "baseline_fixed": base_fixed["n_seeds"]},
    }
    checks["ok"] = bool(not any(checks[k] for k in
                                ["fixed3_vs_baseline", "fixed9_vs_baseline", "learned_vs_baseline"]) and
                        checks["seed_sets_ok"])
    if not checks["ok"] and not args.allow_config_mismatch:
        print("CONFIG CHECK FAILED (use --allow-config-mismatch only for smoke artifacts):")
        print(json.dumps(checks, ensure_ascii=False, indent=1))
        sys.exit(3)

    rows = {"fixed3": f3, "fixed6": base_fixed, "fixed9": f9}
    fs = fixed_sweep(rows, {3: "fixed3", 6: "fixed6", 9: "fixed9"})
    lcmp = learned_compare(base_rand, lr, allow_mismatch=args.allow_config_mismatch)

    res = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prereg": "loop_more.md section 2 (written 2026-12-22 22:12, before runs)",
        "inputs": {k: rel(v, base) for k, v in paths.items()},
        "config_checks": checks,
        "fixed_sweep": fs,
        "learned": lcmp,
        "criteria": {"P1_phase_lock_moves": fs["P1"]["all_pass"],
                     "P2_diagonal_dominance": fs["P2"]["all_pass"],
                     "L1_shortK_improves": lcmp["L1"]["pass"],
                     "L2_highK_guardrail": lcmp["L2"]["pass"]},
    }
    out_path = resolve(args.out, base)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    md = build_markdown(res)
    md_path = resolve(args.markdown_out, base)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print("saved", out_path)
    print("saved", md_path)
    print("config_checks.ok =", checks["ok"], "| criteria =", json.dumps(res["criteria"], ensure_ascii=False))


if __name__ == "__main__":
    main()

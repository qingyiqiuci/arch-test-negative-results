"""CPU-only verification of the Round-25 supplement (D1-D5) outputs.

Reads the saved JSONs, recomputes head-line numbers / prereg criteria from per-seed values,
and checks them against the summary files.  No GPU, no training.  Writes loop_more2_verify.json.

Run:  python loop_more2_verify.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
checks = []


def load(name):
    p = HERE / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def ck(name, cond, detail=""):
    checks.append({"name": name, "pass": bool(cond), "detail": str(detail)})
    print(("PASS  " if cond else "FAIL  ") + name + ((" | " + str(detail)) if detail else ""))


def main():
    headline = {}

    # =========================================================== D1
    r10 = load("loop_vs_depth_d10_runs.json")
    s10 = load("loop_vs_depth_d10_summary.json")
    if r10 and s10:
        print("\n=== D1 (D10/p8 3 seeds x 3 variants) ===")
        variants = ["deep", "loop_mid", "loop_all"]
        ck("D1 9 runs complete", len(r10) == 9 and
           sorted((x["variant"], x["seed"]) for x in r10) == sorted((v, s) for v in variants for s in (0, 1, 2)))
        steps = [200, 300, 450, 600, 900, 1200, 1500, 1800]
        means = {}
        for v in variants:
            rs = sorted([x for x in r10 if x["variant"] == v], key=lambda x: x["seed"])
            curves = np.array([[p["acc"] for p in x["acc_curve"]] for x in rs])
            a = s10["aggregate"][v]
            means[v] = a["acc_curve_mean"]
            ck(f"D1 {v}: curve mean matches runs", np.allclose(curves.mean(0), a["acc_curve_mean"], atol=1e-9))
            ck(f"D1 {v}: curve step order", [p["step"] for p in rs[0]["acc_curve"]] == steps)
            ck(f"D1 {v}: final acc all 1.0", all(abs(x["acc"] - 1.0) < 1e-12 for x in rs))
            ck(f"D1 {v}: FLOPs 119.81M in runs", all(abs(x["flops_per_seq"] - 119810048.0) < 1 for x in rs))
        ck("D1 equal FLOPs across all 9 runs", len(set(x["flops_per_seq"] for x in r10)) == 1)
        lead_idx = [i for i, s in enumerate(steps) if s in (200, 300, 450, 600)]
        ck("D1 deep leads mean acc at steps 200/300/450/600",
           all(means["deep"][i] > means["loop_mid"][i] and means["deep"][i] > means["loop_all"][i] for i in lead_idx),
           {steps[i]: (round(means["deep"][i], 3), round(means["loop_mid"][i], 3), round(means["loop_all"][i], 3)) for i in lead_idx})
        ck("D1 params (deep/loop_mid/loop_all)", (s10["aggregate"]["deep"]["params"], s10["aggregate"]["loop_mid"]["params"],
                                                   s10["aggregate"]["loop_all"]["params"]) == (3309616, 997268, 336524))
        pk = {v: s10["aggregate"][v]["peak_cuda_mb_mean"] for v in variants}
        ck("D1 training peak memory loop variants < deep", pk["loop_mid"] < pk["deep"] and pk["loop_all"] < pk["deep"],
           {k: round(v, 1) for k, v in pk.items()})
        headline["D1"] = {"curve_mean": {v: [round(float(x), 4) for x in means[v]] for v in variants},
                          "params": {v: s10["aggregate"][v]["params"] for v in variants},
                          "peak_cuda_mb": {v: round(pk[v], 1) for v in variants},
                          "flops_per_seq": s10["aggregate"]["deep"]["flops_per_seq"]}

    # =========================================================== D3
    r3 = load("loop_halt_runs.json")
    s3 = load("loop_halt_summary.json")
    if r3 and s3:
        print("\n=== D3 (adaptive halt) ===")
        ck("D3 6 runs complete (standard/anytime x seeds 0,1,2)",
           len(r3) == 6 and sorted((x["mode"], x["seed"]) for x in r3) ==
           sorted((m, s) for m in ("standard", "anytime") for s in (0, 1, 2)))
        base = load("loop_chase_summary.json")["aggregate"]["rand"]["acc_per_seed"]
        std = sorted([x for x in r3 if x["mode"] == "standard"], key=lambda x: x["seed"])
        diffs = [abs(float(np.mean(x["test"]["acc_at_cycleK"])) - float(np.mean(base[x["seed"]]))) for x in std]
        ck("D3 standard K@K reproduces #1b baseline per seed (<=1e-6)", max(diffs) <= 1e-6, f"maxdiff={max(diffs):.2e}")
        ck("D3 standard: all criteria invalid on calB",
           all(not x["selected"][c]["valid"] for x in std for c in ("conf", "stab", "head")))
        anyr = sorted([x for x in r3 if x["mode"] == "anytime"], key=lambda x: x["seed"])
        ck("D3 anytime: all criteria valid on calB",
           all(x["selected"][c]["valid"] for x in anyr for c in ("conf", "stab", "head")))
        a = s3["aggregate"]["anytime"]
        ak = a["test"]["always_K"]["acc_mean"]
        f10 = a["test"]["full10"]["acc_mean"]
        ak_ms = a["timing"]["always_K"]["median_ms_mean"]
        f10_ms = a["timing"]["full10"]["median_ms_mean"]
        eff = {}
        for c in ("conf", "stab", "head"):
            acc = a["test"][c]["acc_mean"]
            loops = a["test"][c]["mean_loops_mean"]
            ms = a["timing"][c]["median_ms_mean"]
            eff[c] = bool(acc >= ak - 0.005 - 1e-12 and acc >= f10 - 0.005 - 1e-12 and
                          loops <= 5.0 + 1e-12 and ms <= 0.95 * ak_ms + 1e-9)
        ck("D3 primary verdict recomputed == summary",
           eff == {c: s3["verdict"]["criteria"][c]["effective"] for c in eff} and
           s3["verdict"]["effective"] == any(eff.values()),
           f"effective={s3['verdict']['effective']} criteria={s3['verdict']['effective_criteria']}")
        ck("D3 effective criteria == ['stab']", s3["verdict"]["effective_criteria"] == ["stab"])
        # per-seed strict count for stab (honest robustness note)
        stab_ps = 0
        for x in anyr:
            t = x["test"]; tm = x["timing"]
            acc = t["criteria"]["stab"]["acc"]; loops = t["criteria"]["stab"]["mean_loops"]
            ok = (acc >= t["always_K"]["acc"] - 0.005 and acc >= t["full10"]["acc"] - 0.005 and
                  loops <= 5.0 and tm["stab"]["median_ms"] <= 0.95 * tm["always_K"]["median_ms"])
            stab_ps += int(ok)
        ck("D3 stab per-seed strict pass count == 1/3 (honest caveat)", stab_ps == 1, f"{stab_ps}/3")
        sec = {}
        for c in ("conf", "stab", "head"):
            sec[c] = bool(a["test"][c]["acc_mean"] >= f10 - 0.005 - 1e-12 and
                          a["test"][c]["mean_loops_mean"] < 9.0 and
                          a["timing"][c]["median_ms_mean"] <= 0.90 * f10_ms + 1e-9)
        ck("D3 secondary vs full10: all three pass (acc/loops/wall)", all(sec.values()),
           {c: bool(sec[c]) for c in sec})
        # timing ratio consistency (mean of per-seed ratios)
        for c in ("conf", "stab", "head"):
            ratio = float(np.mean([x["timing"][c]["median_ms"] / x["timing"]["always_K"]["median_ms"] for x in anyr]))
            ck(f"D3 timing vs_always_K consistency ({c})", abs(ratio - a["timing"][c]["vs_always_K_mean"]) <= 1e-9,
               f"{ratio:.3f}")
        headline["D3"] = {
            "anytime_test_acc": {k: round(a["test"][k]["acc_mean"], 4) for k in
                                 ("full10", "always_K", "oracle_first_correct", "oracle_sustained", "conf", "stab", "head")},
            "anytime_mean_loops": {k: round(a["test"][k]["mean_loops_mean"], 3) for k in
                                   ("full10", "always_K", "conf", "stab", "head")},
            "anytime_wall_ratio_alwaysK": {c: round(a["timing"][c]["vs_always_K_mean"], 3) for c in ("conf", "stab", "head")},
            "anytime_wall_ratio_full10": {c: round(a["timing"][c]["vs_full10_mean"], 3) for c in ("conf", "stab", "head")},
            "standard_test_acc": {k: round(s3["aggregate"]["standard"]["test"][k]["acc_mean"], 4) for k in
                                  ("full10", "always_K", "conf", "stab", "head")},
            "effective": s3["verdict"]["effective"], "effective_criteria": s3["verdict"]["effective_criteria"],
            "stab_per_seed_strict_pass": stab_ps,
        }

    # =========================================================== D5
    r5 = load("loop_routing_sens_runs.json")
    s5 = load("loop_routing_sens_summary.json")
    if r5 and s5:
        print("\n=== D5 (routing sensitivity) ===")
        cfgs = ["top1_e4", "e2_top1", "e2_top2", "e8_top2", "aux0_e4", "aux10_e4"]
        got = sorted((x["config"], x["seed"]) for x in r5)
        want = sorted((c, s) for c in cfgs for s in (0, 1, 2))
        ck("D5 18 runs complete (6 configs x 3 seeds)", len(r5) == 18 and got == want)
        if len(r5) == 18:
            for cfg in cfgs:
                rs = sorted([x for x in r5 if x["config"] == cfg], key=lambda x: x["seed"])
                gaps = np.array([x["train"]["summary"]["gap_A510"] for x in rs])
                a = s5["aggregate"][cfg]
                ck(f"D5 {cfg}: gap mean matches", abs(gaps.mean() - a["gap_A510_mean"]) < 1e-9,
                   f"gap={a['gap_A510_mean']:+.4f} pos={a['n_gap_positive']}/3 jac12={a['jac_1_2_mean']:.3f} "
                   f"usage_max={a['usage_max_mean']:.3f}")
            b = s5["baseline"]
            ck("D5 baseline matches existing loop_routing_sum (gap .0523)", abs(b["gap_A510_mean"] - 0.0523) < 5e-4,
               f"{b['gap_A510_mean']:+.4f}")
            for cfg in cfgs:
                a = s5["aggregate"][cfg]
                exp = bool(a["gap_A510_mean"] >= 0.02 - 1e-12 and a["n_gap_positive"] == 3)
                ck(f"D5 verdict.robust_direction[{cfg}] recomputed", s5["verdict"]["robust_direction"][cfg] == exp)
            headline["D5"] = {cfg: {"gap": round(s5["aggregate"][cfg]["gap_A510_mean"], 4),
                                    "gap_per_seed": [round(float(x), 4) for x in s5["aggregate"][cfg]["gap_A510_per_seed"]],
                                    "jac12": round(s5["aggregate"][cfg]["jac_1_2_mean"], 3),
                                    "usage_max": round(s5["aggregate"][cfg]["usage_max_mean"], 3)}
                              for cfg in cfgs}
            headline["D5"]["baseline"] = {"gap": round(b["gap_A510_mean"], 4), "jac12": round(float(np.mean([x["jac_1_2"] for x in b["per_seed"]])), 3)}
        else:
            print("D5 incomplete; skipped aggregate checks")

    # =========================================================== D4
    r4 = load("loop_extrap_runs.json")
    s4 = load("loop_extrap_summary.json")
    if r4 and s4:
        print("\n=== D4 (K>10 extrapolation + k_emb OOD control) ===")
        cfgs = ["fixed3", "fixed6", "fixed9", "random_learned", "random_sin", "random_allk"]
        got = sorted((x["name"], x["seed"]) for x in r4)
        want = sorted((c, s) for c in cfgs for s in (0, 1, 2))
        ck("D4 18 runs complete (6 configs x 3 seeds)", len(r4) == 18 and got == want)
        if len(r4) == 18:
            for tk in (3, 6, 9):
                name = f"fixed{tk}"
                rs = sorted([x for x in r4 if x["name"] == name], key=lambda x: x["seed"])
                A = np.array([x["eval"]["acc_std"] for x in rs])
                C = np.array([x["eval"]["acc_kembctrl"] for x in rs])
                a = s4["aggregate"][name]
                ck(f"D4 {name}: acc_std mean matches", np.allclose(A.mean(0), a["acc_std_mean"], atol=1e-9))
                ck(f"D4 {name}: acc_kembctrl mean matches", np.allclose(C.mean(0), a["acc_kembctrl_mean"], atol=1e-9))
                ck(f"D4 {name}: peak std == {tk}", a["peak_t_mean"] == tk, f"peak_std={a['peak_t_mean']}, best_per_seed={a['best_t_per_seed']}")
                ck(f"D4 {name}: peak under kembctrl == {a['peak_t_kembctrl_mean']} (moves={a['peak_moves_under_kembctrl']})",
                   a["peak_t_kembctrl_mean"] == int(np.argmax(C.mean(0)) + 1))
                headline.setdefault("D4", {})[name] = {
                    "acc_std_mean": [round(float(v), 3) for v in a["acc_std_mean"]],
                    "acc_kembctrl_mean": [round(float(v), 3) for v in a["acc_kembctrl_mean"]],
                    "peak_std": a["peak_t_mean"], "peak_kembctrl": a["peak_t_kembctrl_mean"],
                    "best_t_per_seed": a["best_t_per_seed"], "best_t_kembctrl_per_seed": a["best_t_kembctrl_per_seed"],
                }
            for name in ("random_learned", "random_sin", "random_allk"):
                a = s4["aggregate"][name]
                headline.setdefault("D4", {})[name] = {
                    "acc_std_mean": [round(float(v), 3) for v in a["acc_std_mean"]],
                    "mean_acc_6_10": round(a["mean_acc_6_10"], 4), "mean_acc_11_12": round(a["mean_acc_11_12"], 4),
                    "mean_acc_11_12_per_seed": [round(float(v), 4) for v in a["mean_acc_11_12_per_seed"]],
                    "extrap_ok": a["extrap_ok"],
                }
            rep = s4.get("reproduction_at_trainK", {}).get("per_name", {})
            ck("D4 fixed3/6/9 at trainK reproduce Round-22 loop_more (<=1e-6)",
               all(rep.get(f"fixed{tk}", {}).get("match_1e-6") for tk in (3, 6, 9)),
               {k: v.get("max_abs_diff") for k, v in rep.items()})
            rl = s4.get("reproduction_at_trainK", {}).get("random_learned_at_K1_10", {})
            ck("D4 random_learned at K=1..10 reproduces Round-22 random-K per seed (<=1e-6)",
               bool(rl.get("match_1e-6")), f"maxdiff={rl.get('max_abs_diff')}")

    # =========================================================== D2 pilots (summary only)
    print("\n=== D2 p=12/D8 pilots ===")
    d2 = {}
    for name in ("loop_vs_depth_p12_pilot_summary.json", "loop_vs_depth_p12_d192_summary.json",
                 "loop_vs_depth_p12_6000_summary.json", "loop_vs_depth_p12_d192_6000_summary.json",
                 "loop_vs_depth_p12_final_summary.json", "loop_vs_depth_p12_curriculum_summary.json"):
        s = load(name)
        if s:
            a = s["aggregate"].get("deep") or list(s["aggregate"].values())[0]
            d2[name] = {"steps": s["config"].get("steps"), "d": s["config"].get("d"),
                        "acc_final": round(float(a.get("acc_final_mean", a.get("acc_mean", 0))), 4),
                        "params": a.get("params")}
            print(f"  {name}: {d2[name]}")
    headline["D2"] = d2

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "CPU-only post-hoc verification; reads saved JSON; no model rerun.",
           "checks": checks, "n_checks": len(checks),
           "n_pass": int(sum(1 for c in checks if c["pass"])),
           "all_checks_pass": bool(all(c["pass"] for c in checks)) if checks else False,
           "headline": headline}
    json.dump(out, open(HERE / "loop_more2_verify.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nVERIFY: {out['n_pass']}/{out['n_checks']} checks passed; all_checks_pass={out['all_checks_pass']}")
    print("saved loop_more2_verify.json")


if __name__ == "__main__":
    main()

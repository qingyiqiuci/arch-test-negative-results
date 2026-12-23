"""CPU-only verification for the Round-25 D4 (K>10 extrapolation + k_emb OOD control)
and D2 (p=12/D8 6000-step pilot + 3-seed x 3-variant comparison) results, including
cross-checks that the tables/numbers written in loop_more2.md match the JSONs.

Reads only: loop_extrap_runs.json, loop_extrap_summary.json, loop_extrap_tables.md,
loop_more_chase_summary.json, loop_vs_depth_p12_6000_runs.json/_summary.json,
loop_vs_depth_p12_pilot_summary.json, loop_vs_depth_p12_d192_summary.json,
loop_more2.md. Writes: loop_extrap_verify.json, loop_extrap_verify.log.
No GPU / no training. Run: python loop_extrap_verify.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = []
CHECKS = []


def load(name):
    p = HERE / name
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8"))


def ck(name, cond, detail=""):
    cond = bool(cond)
    CHECKS.append({"name": name, "pass": cond, "detail": str(detail)})
    line = ("PASS  " if cond else "FAIL  ") + name + ((" | " + str(detail)) if detail else "")
    print(line)
    OUT.append(line)


def close(a, b, tol=1e-9):
    return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=0))


def fixed_checks(runs, summ, text_d4):
    agg = summ["aggregate"]
    names = ["fixed3", "fixed6", "fixed9", "random_learned", "random_sin", "random_allk"]
    got = sorted((x["name"], x["seed"]) for x in runs)
    want = sorted((n, s) for n in names for s in (0, 1, 2))
    ck("D4: 18 runs = 6 configs x seeds {0,1,2}", len(runs) == 18 and got == want, f"n={len(runs)}")
    ck("D4: summary covers all 6 configs, 3 seeds each",
       all(n in agg and agg[n]["n_seeds"] == 3 for n in names))
    ck("D4: config steps=3000, bs=128, p=8, kmax=12, d=160, lr=1.5e-3, aux_w=.02, data_seed=0",
       summ["config"]["steps"] == 3000 and summ["config"]["bs"] == 128 and summ["config"]["p"] == 8
       and summ["config"]["kmax"] == 12 and summ["config"]["d"] == 160
       and summ["config"]["lr"] == 1.5e-3 and summ["config"]["aux_w"] == 0.02
       and summ["config"]["data_seed"] == 0)
    # ckpt files
    ckpt_dir = HERE / "loop_extrap_ckpt"
    cks = [ckpt_dir / f"extrap_ckpt_{n}_s{s}.pt" for n in names for s in (0, 1, 2)]
    ck("D4: 18 checkpoint files exist", all(p.exists() for p in cks),
       f"found {sum(p.exists() for p in cks)}/18")
    # per-run meta
    ck("D4: all runs eval 12 cycles, 3000 steps, device cuda",
       all(len(x["eval"]["acc_std"]) == 12 and x["meta"]["steps"] == 3000
           and x["meta"]["device"] == "cuda" for x in runs))
    ck("D4: all runs have 12 NLL values too",
       all(len(x["eval"]["nll_std"]) == 12 for x in runs))
    # random/test row counts from log
    log = (HERE / "loop_extrap.log").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"test rows per K: (\{[^}]*\})", log)
    rows = {int(k): int(v) for k, v in re.findall(r"(\d+): (\d+)", m.group(1))} if m else {}
    ck("D4: test rows per K: K=11 -> 190, K=12 -> 210; K=1..10 sum to 2000",
       rows.get(11) == 190 and rows.get(12) == 210 and sum(rows.get(k, 0) for k in range(1, 11)) == 2000,
       rows)
    # per-model aggregates recomputed from runs vs summary
    for n in names:
        rs = sorted([x for x in runs if x["name"] == n], key=lambda x: x["seed"])
        a = agg[n]
        A = np.array([x["eval"]["acc_std"] for x in rs])
        ck(f"D4 {n}: acc_std_mean/sd/per_seed match runs",
           close(A.mean(0), a["acc_std_mean"]) and close(A.std(0, ddof=1), a["acc_std_sd"])
           and close(A, a["acc_std_per_seed"])
           and a["seeds"] == [0, 1, 2])
        ck(f"D4 {n}: best_t_per_seed == argmax(+1) per seed",
           a["best_t_per_seed"] == (A.argmax(1) + 1).tolist())
        ck(f"D4 {n}: peak_t/peak_acc match mean curve",
           a["peak_t_mean"] == int(A.mean(0).argmax() + 1)
           and abs(a["peak_acc_mean"] - float(A.mean(0).max())) < 1e-12)
        if a["mode"] == "fixed":
            C = np.array([x["eval"]["acc_kembctrl"] for x in rs])
            ck(f"D4 {n}: acc_kembctrl_mean/sd/per_seed match runs",
               close(C.mean(0), a["acc_kembctrl_mean"]) and close(C.std(0, ddof=1), a["acc_kembctrl_sd"])
               and close(C, a["acc_kembctrl_per_seed"]))
            ck(f"D4 {n}: kembctrl best_t/peak recomputed",
               a["best_t_kembctrl_per_seed"] == (C.argmax(1) + 1).tolist()
               and a["peak_t_kembctrl_mean"] == int(C.mean(0).argmax() + 1)
               and abs(a["peak_acc_kembctrl_mean"] - float(C.mean(0).max())) < 1e-12)
            ck(f"D4 {n}: peak_t_mean == trainK and kembctrl does not move peak",
               a["peak_t_mean"] == int(n[-1]) and a["peak_t_kembctrl_mean"] == int(n[-1])
               and a["peak_moves_under_kembctrl"] is False)
            ck(f"D4 {n}: at t=trainK std == kembctrl (same k_emb by definition)",
               close(A[:, int(n[-1]) - 1], C[:, int(n[-1]) - 1]))
            ck(f"D4 {n}: fixed n_params=441196, kemb_mode=learned",
               a["n_params"] == 441196 and a["kemb_mode"] == "learned" and a["fixed_k"] == int(n[-1]))
        else:
            m6 = float(A[:, 5:10].mean())
            m11 = float(A[:, 10:12].mean())
            ck(f"D4 {n}: mean_acc_6_10 / mean_acc_11_12 / per-seed recomputed",
               abs(m6 - a["mean_acc_6_10"]) < 1e-12 and abs(m11 - a["mean_acc_11_12"]) < 1e-12
               and close(A[:, 10:12].mean(1), a["mean_acc_11_12_per_seed"]))
            exp_ok = bool(m11 >= 0.90 - 1e-12 and m11 >= m6 - 0.03 - 1e-12)
            ck(f"D4 {n}: extrap_ok recomputed == summary ({a['extrap_ok']}) and == prereg rule",
               a["extrap_ok"] is exp_ok)
    # n_train / params facts
    m_ = {x["name"]: x["meta"] for x in runs if x["seed"] == 0}
    ck("D4: n_params: sin=464876 (+25,760), others=441196",
       m_["random_sin"]["n_params"] == 464876 and all(m_[k]["n_params"] == 441196 for k in names if k != "random_sin"))
    ck("D4: n_train: fixed 3805; random_learned/sin 38000; random_allk 45600",
       m_["fixed3"]["n_train"] == 3805 and m_["random_learned"]["n_train"] == 38000
       and m_["random_sin"]["n_train"] == 38000 and m_["random_allk"]["n_train"] == 45600)
    # prereg verdicts
    learned, sin, allk = agg["random_learned"], agg["random_sin"], agg["random_allk"]
    ck("D4 prereg: random_learned NOT extrapolated (<.90 and < mean6_10-.03)",
       learned["extrap_ok"] is False and learned["mean_acc_11_12"] < 0.90
       and learned["mean_acc_11_12"] < learned["mean_acc_6_10"] - 0.03)
    ck("D4 prereg: random_sin NOT extrapolated (<.90 and < mean6_10-.03)",
       sin["extrap_ok"] is False and sin["mean_acc_11_12"] < 0.90
       and sin["mean_acc_11_12"] < sin["mean_acc_6_10"] - 0.03)
    ck("D4 prereg: sin (no learned k_emb OOD) is NOT higher than learned -> bottleneck is not k_emb OOD only",
       sin["mean_acc_11_12"] < learned["mean_acc_11_12"], f"sin={sin['mean_acc_11_12']:.4f} learned={learned['mean_acc_11_12']:.4f}")
    ck("D4: random_allk (K=1..12 in-distribution reference) reaches t=11,12 acc 1.0, extrap_ok=True",
       allk["extrap_ok"] is True and allk["mean_acc_11_12"] == 1.0
       and all(x == 1.0 for row in allk["acc_std_per_seed"] for x in row[10:12]))
    # reproduction
    r22 = load("loop_more_chase_summary.json")
    r22rows = {int(r["train_k"]): r for r in r22["fixed_sweep"]["rows"]}
    rep_all = summ["reproduction_at_trainK"]
    rep = rep_all["per_name"]
    rl = rep_all["random_learned_at_K1_10"]
    for tk in (3, 6, 9):
        n = f"fixed{tk}"
        rs = sorted([x for x in runs if x["name"] == n], key=lambda x: x["seed"])
        old = np.array(r22rows[tk]["acc_per_seed"], dtype=float)[:, tk - 1]
        new = np.array([x["eval"]["acc_std"][tk - 1] for x in rs], dtype=float)
        d = float(np.max(np.abs(old - new)))
        ck(f"D4 repro {n} @t=trainK: Round-22 old == new per seed (max|diff|<=1e-6)",
           d <= 1e-6 and close(old, new, 1e-12) and rep[n]["match_1e-6"] is True and rep[n]["max_abs_diff"] == d,
           f"max|diff|={d:.3e}; per_seed={[round(float(v), 5) for v in new]}")
    old_rand = np.array(r22["learned"]["none"]["acc_per_seed"], dtype=float)
    rs = sorted([x for x in runs if x["name"] == "random_learned"], key=lambda x: x["seed"])
    new_rand = np.array([x["eval"]["acc_std"][:10] for x in rs], dtype=float)
    d = float(np.max(np.abs(old_rand - new_rand)))
    ck("D4 repro random_learned K=1..10: Round-22 old == new per seed/seam (max|diff|<=1e-6)",
       d <= 1e-6 and rl["match_1e-6"] is True and rl["max_abs_diff"] == d, f"max|diff|={d:.3e}")
    # table md vs summary
    tab = (HERE / "loop_extrap_tables.md").read_text(encoding="utf-8")
    rows_tab = {}
    for line in tab.splitlines():
        mm = re.match(r"^\|\s*(\w+)\s*\((std|kemb=trainK)\)\s*\|\s*(.*?)\s*\|$", line)
        if mm:
            rows_tab[(mm.group(1), mm.group(2))] = [float(x) for x in mm.group(3).split("|")]
    ck("D4 loop_extrap_tables.md: has 9 model rows x 12 t columns", len(rows_tab) == 9 and all(len(v) == 12 for v in rows_tab.values()))
    for n in names:
        a = agg[n]
        if a["mode"] == "fixed":
            ck(f"D4 tables.md {n} (std) matches summary means rounded 3dp",
               close(rows_tab[(n, "std")], [round(float(v), 3) for v in a["acc_std_mean"]], 1e-9))
            ck(f"D4 tables.md {n} (kemb=trainK) matches summary means rounded 3dp",
               close(rows_tab[(n, "kemb=trainK")], [round(float(v), 3) for v in a["acc_kembctrl_mean"]], 1e-9))
        else:
            ck(f"D4 tables.md {n} (std) matches summary means rounded 3dp",
               close(rows_tab[(n, "std")], [round(float(v), 3) for v in a["acc_std_mean"]], 1e-9))
    # report D4 table (embedded in loop_more2.md 3b.2) vs summary
    rows_rep = {}
    for line in text_d4.splitlines():
        mm = re.match(r"^\|\s*(\w+)\s*\((std|kemb=trainK)\)\s*\|\s*(.*?)\s*\|$", line)
        if mm:
            rows_rep[(mm.group(1), mm.group(2))] = [float(x) for x in mm.group(3).split("|")]
    ck("D4 loop_more2.md 3b.2 table: 9 rows, equals JSON means (rounded 3dp) and equals tables.md",
       len(rows_rep) == 9 and all(rows_rep[k] == rows_tab[k] for k in rows_tab))
    # report headline numbers
    def sd11(a):
        return float(np.std(a["mean_acc_11_12_per_seed"], ddof=1))
    def sd610(a):
        A = np.array(a["acc_std_per_seed"])
        return float(np.std(A[:, 5:10].mean(1), ddof=1))
    def dot4(v):
        s = f"{v:.4f}"
        return s[1:] if s.startswith("0.") else s
    toks = [
        f"{dot4(learned['mean_acc_11_12'])}±{dot4(sd11(learned))}",
        f"{dot4(sin['mean_acc_11_12'])}±{dot4(sd11(sin))}",
        f"{dot4(allk['mean_acc_11_12'])}±{dot4(sd11(allk))}",
        f"{dot4(learned['mean_acc_6_10'])}±{dot4(sd610(learned))}",
        f"{dot4(sin['mean_acc_6_10'])}±{dot4(sd610(sin))}",
        f"{dot4(allk['mean_acc_6_10'])}±{dot4(sd610(allk))}",
    ]
    missing = [t for t in toks if t not in text_d4]
    ck("D4 loop_more2.md: 3b.3 headline mean±sd values (K=11,12 and K=6..10) present & match JSON",
       not missing, f"missing={missing}")
    for n in ("fixed3", "fixed6", "fixed9"):
        a = agg[n]
        i = a["peak_t_mean"] - 1
        tok = f".{int(round(a['peak_acc_mean'] * 10000)):04d}±.{int(round(a['acc_std_sd'][i] * 10000)):04d}"
        ck(f"D4 loop_more2.md: {n} peak acc±sd token {tok} present", tok in text_d4)
    # report claims: best_t lists and kembctrl moves False
    for n in ("fixed3", "fixed6", "fixed9"):
        a = agg[n]
        ck(f"D4 loop_more2.md: {n} best_t std/kctrl [{a['best_t_per_seed']}] and peak_t {a['peak_t_mean']} mentioned",
           str(a["best_t_per_seed"]).replace(" ", "") in text_d4.replace(" ", "")
           and f"peak_moves_under_kembctrl=False" in text_d4)
    ck("D4 loop_more2.md: states 18/18 complete and '未外推' verdict for learned & sin",
       "完成 18/18" in text_d4 and text_d4.count("未外推") >= 2 and "extrap_ok=False" in text_d4)
    ck("D4 loop_more2.md: exact-reproduction max|Δ|=0.0 stated",
       "max|Δ|=0.0" in text_d4 and "reproduction_at_trainK" in text_d4)


def d2_checks(text_d2):
    runs = load("loop_vs_depth_p12_6000_runs.json")
    summ = load("loop_vs_depth_p12_6000_summary.json")
    pilot = load("loop_vs_depth_p12_pilot_summary.json")
    d192 = load("loop_vs_depth_p12_d192_summary.json")
    if runs is None or summ is None:
        ck("D2: 6000-step runs/summary files exist", False)
        return
    variants = ["deep", "loop_mid", "loop_all"]
    got = sorted((x["variant"], x["seed"]) for x in runs)
    want = sorted((v, s) for v in variants for s in (0, 1, 2))
    complete = got == want and len(runs) == 9
    ck("D2 6000: 9 runs = 3 variants x seeds {0,1,2}", complete, f"n={len(runs)}; got={got}")
    ck("D2 6000: all runs steps=6000, p=12, D=8, d=128, cycle single, tag p12_6000",
       all(x.get("tag") == "p12_6000" and x["p"] == 12 and x["D"] == 8 for x in runs)
       and summ["config"]["steps"] == 6000 and summ["config"]["p"] == 12 and summ["config"]["D"] == 8
       and summ["config"]["d"] == 128 and summ["config"]["cycle_mode"] == "single"
       and summ["config"]["tag"] == "p12_6000")
    steps = [300, 600, 900, 1200, 1800, 2400, 3000, 3600, 4200, 4800, 5400, 6000]
    ck("D2 6000: each run has 12-point curve at eval_at steps 300..6000",
       all(x.get("acc_curve") is not None and [d["step"] for d in x["acc_curve"]] == steps
           and len(x["acc_curve"]) == 12 for x in runs)
       and [int(s) for s in str(summ["config"]["eval_at"]).split(",")] == steps)
    def curve(x):
        return [d["acc"] for d in x["acc_curve"]]
    # pilot single-seed facts
    p6 = [x for x in runs if x["variant"] == "deep" and x["seed"] == 0][0]
    ck("D2 6000 pilot deep s0 final acc 0.8210 (>= prereg learnability 0.80) and curve matches",
       abs(p6["acc"] - 0.8210) < 1e-6 and len(p6["acc_curve"]) == 12
       and close(curve(p6), [0.0835, 0.096, 0.114, 0.118, 0.2025, 0.3415, 0.507, 0.63, 0.7325, 0.7625, 0.807, 0.821], 1e-6)
       and p6["acc"] >= 0.80, f"final={p6['acc']:.4f}")
    ck("D2 6000 pilot: params 2,650,668; FLOPs 139.30M; peak 462.4MB; cover 0.084->0.821",
       p6["n_params"] == 2650668 and abs(p6["flops_per_seq"] - 139299840.0) < 1e-3
       and abs(p6["peak_cuda_mb"] - 462.3744) < 0.01)
    # old pilots
    pd = pilot["aggregate"]["deep"]
    p192 = d192["aggregate"]["deep"]
    ck("D2 old pilots: 3000-step d=128 deep s0 final .2380; 3000-step d=192 deep s0 final .1330",
       abs(pd["acc_final_mean"] - 0.238) < 1e-6 and abs(p192["acc_final_mean"] - 0.133) < 1e-6,
       f"d128={pd['acc_final_mean']:.4f}, d192={p192['acc_final_mean']:.4f}")
    ck("D2 LR-horizon note: 6000-run at step 3000 (.507) != 3000-pilot final (.238) (cosine horizon differs); both from JSON",
       abs(curve(p6)[6] - 0.507) < 1e-6 and abs(pd["acc_final_mean"] - 0.238) < 1e-6)
    if not complete:
        ck("D2 6000: aggregate consistency (skipped: incomplete runs)", False, "runs incomplete")
        return
    agg = summ["aggregate"]
    ck("D2 6000: summary covers 3 variants with n_seeds=3",
       all(v in agg and agg[v]["n_seeds"] == 3 and agg[v]["steps"] == steps for v in variants))
    for v in variants:
        rs = sorted([x for x in runs if x["variant"] == v], key=lambda x: x["seed"])
        a = agg[v]
        A = np.array([curve(x) for x in rs])
        fin = np.array([x["acc"] for x in rs])
        flops = np.array([x["flops_per_seq"] for x in rs])
        params = np.array([x["n_params"] for x in rs])
        ck(f"D2 {v}: acc_curve_mean/sd, acc_final_mean/sd match runs",
           close(A.mean(0), a["acc_curve_mean"]) and close(A.std(0, ddof=1), a["acc_curve_sd"])
           and abs(A[:, -1].mean() - a["acc_final_mean"]) < 1e-12
           and abs(A[:, -1].std(ddof=1) - a["acc_final_sd"]) < 1e-12 and close(A[:, -1], fin))
        ck(f"D2 {v}: params constant across seeds ({int(params[0])}), FLOPs equal ({flops.mean()/1e6:.2f}M)",
           len(set(params.tolist())) == 1 and abs(flops.max() - flops.min()) < 1e-3)
        ck(f"D2 {v}: summary params/flops match runs", a["params"] == int(params[0]) and abs(a["flops_per_seq"] - flops.mean()) < 1e-3)
    fl_all = sorted(set(round(x["flops_per_seq"], 3) for x in runs))
    ck("D2 6000: equal FLOPs across deep/loop_mid/loop_all (139.30M/seq)", len(fl_all) == 1 and abs(fl_all[0] - 139299840.0) < 1e-3, fl_all)
    # report consistency
    tab = {}
    for line in text_d2.splitlines():
        mm = re.match(r"^\|\s*(deep|loop_mid|loop_all)\s*\|.*\|\s*([0-9.]+)±([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9,.]+)\s*\|\s*([0-9,]+)\s*\|$", line)
        if mm:
            tab[mm.group(1)] = [float(mm.group(2)), float(mm.group(3)), float(mm.group(4)), float(mm.group(5)), mm.group(6), mm.group(7)]
    # generic token checks (independent of exact table columns)
    def has_num(text, val, dec):
        s = f"{val:.{dec}f}"
        return (s in text) or (s.lstrip("0") in text)
    missing = []
    for v in variants:
        a = agg[v]
        if not has_num(text_d2, a["acc_final_mean"], 4):
            missing.append(f"{v}:{a['acc_final_mean']:.4f}")
        # per-seed finals
        for x in sorted([x for x in runs if x["variant"] == v], key=lambda x: x["seed"]):
            if not has_num(text_d2, x["acc"], 4):
                missing.append(f"{v}s{x['seed']}:{x['acc']:.4f}")
    ck("D2 loop_more2.md: per-variant final mean and per-seed finals present & match JSON", not missing, f"missing={missing}")
    missing = []
    for v in variants:
        a = agg[v]
        for i in (0, 6, 7, 8, 9, 10, 11):
            if not has_num(text_d2, a["acc_curve_mean"][i], 3):
                missing.append(f"{v}@{steps[i]}:{a['acc_curve_mean'][i]:.3f}")
    ck("D2 loop_more2.md: selected curve points (300/3000/3600/4200/4800/5400/6000) present & match JSON", not missing, f"missing={missing}")
    ck("D2 loop_more2.md: deep s0 pilot 0.8210 / learnable statement present",
       ("0.8210" in text_d2 or ".8210" in text_d2) and ("可学" in text_d2 and ("≥.80" in text_d2 or "≥ .80" in text_d2)))
    # verdict summary for JSON headline
    finals = {v: {"mean": float(agg[v]["acc_final_mean"]), "sd": float(agg[v]["acc_final_sd"]),
                  "per_seed": [float(x["acc"]) for x in sorted([x for x in runs if x["variant"] == v], key=lambda x: x["seed"])],
                  "params": agg[v]["params"], "peak_mb": float(agg[v]["peak_cuda_mb_mean"])} for v in variants}
    # ---- post-hoc exploratory: deep 12000 steps, 3 seeds
    r12 = load("loop_vs_depth_p12_12000_runs.json")
    s12 = load("loop_vs_depth_p12_12000_summary.json")
    if r12 and s12:
        steps12 = [300, 600, 900, 1200, 1800, 2400, 3000, 3600, 4200, 4800, 5400, 6000, 7200, 8400, 9600, 10800, 12000]
        got12 = sorted((x["variant"], x["seed"]) for x in r12)
        ck("D2 exploratory 12000: 3 runs (deep x seeds 0,1,2)", len(r12) == 3 and got12 == [("deep", 0), ("deep", 1), ("deep", 2)], got12)
        ck("D2 exploratory 12000: tag p12_12000, steps 12000, 17 eval points at 300..12000",
           all(x.get("tag") == "p12_12000" and x["p"] == 12 and x["D"] == 8 and [d["step"] for d in x["acc_curve"]] == steps12 for x in r12)
           and s12["config"]["steps"] == 12000 and s12["config"]["tag"] == "p12_12000")
        a = s12["aggregate"]["deep"]
        A = np.array([curve(x) for x in r12])
        fin = np.array([x["acc"] for x in r12])
        ck("D2 exploratory 12000: summary mean/sd/final match runs; n_seeds=3",
           a["n_seeds"] == 3 and close(A.mean(0), a["acc_curve_mean"]) and close(A.std(0, ddof=1), a["acc_curve_sd"])
           and abs(A[:, -1].mean() - a["acc_final_mean"]) < 1e-12 and abs(A[:, -1].std(ddof=1) - a["acc_final_sd"]) < 1e-12
           and close(A[:, -1], fin))
        ck("D2 exploratory 12000: params 2,650,668 / FLOPs 139.30M / peak 462.4MB same as 6000-step deep",
           a["params"] == 2650668 and abs(a["flops_per_seq"] - 139299840.0) < 1e-3 and abs(a["peak_cuda_mb_mean"] - 462.3744) < 0.01)
        ck("D2 exploratory 12000: per-seed finals .9920/.9985/.9995 and mean .9967±.0041",
           close(fin, [0.9920, 0.9985, 0.9995], 1e-6) and abs(a["acc_final_mean"] - 0.9967) < 1e-4
           and abs(a["acc_final_sd"] - 0.0041) < 1e-4, f"finals={[round(float(v), 4) for v in fin]} mean={a['acc_final_mean']:.6f} sd={a['acc_final_sd']:.6f}")
        missing = []
        for s_ in (0, 1, 2):
            if not has_num(text_d2, float(fin[s_]), 4):
                missing.append(f"s{s_}:{fin[s_]:.4f}")
        if not has_num(text_d2, a["acc_final_mean"], 4):
            missing.append(f"mean:{a['acc_final_mean']:.4f}")
        for i in (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
            if not has_num(text_d2, a["acc_curve_mean"][i], 3):
                missing.append(f"@{steps12[i]}:{a['acc_curve_mean'][i]:.3f}")
        ck("D2 loop_more2.md 4.4: 12000-step mean/sd/per-seed/curve numbers present & match JSON", not missing, f"missing={missing}")
        ck("D2 loop_more2.md 4.4: labeled post-hoc exploratory; compares to loop_mid/loop_all; says main verdict unchanged",
           "post-hoc exploratory" in text_d2 and "12000" in text_d2 and "loop_mid" in text_d2 and "loop_all" in text_d2
           and "不改预注册主判定" in text_d2)
        finals["exploratory_deep_12000"] = {"mean": float(a["acc_final_mean"]), "sd": float(a["acc_final_sd"]),
                                            "per_seed": [float(v) for v in fin], "params": int(a["params"]),
                                            "peak_mb": float(a["peak_cuda_mb_mean"]), "steps": 12000}
    else:
        ck("D2 exploratory 12000: 3 runs + summary exist", False)
    return finals


def main():
    runs = load("loop_extrap_runs.json")
    summ = load("loop_extrap_summary.json")
    md = (HERE / "loop_more2.md").read_text(encoding="utf-8")
    i0 = md.find("## 3b. D4 结果")
    i1 = md.find("## 4. D2", i0)
    text_d4 = md[i0:i1] if i0 >= 0 and i1 > i0 else ""
    i2 = md.find("## 4. D2", i0)
    i3 = md.find("## 5. 补充小分析", i2)
    text_d2 = md[i2:i3] if i2 >= 0 and i3 > i2 else md[i2:] if i2 >= 0 else ""
    print("=== D4 (K>10 extrapolation + k_emb OOD control) ===")
    if runs is None or summ is None:
        ck("D4 files exist", False)
    else:
        fixed_checks(runs, summ, text_d4)
    print("\n=== D2 (p=12/D8 6000 steps: pilot + 3 seeds x 3 variants) ===")
    ck("D2: loop_more2.md has D4 section before ## 4. D2 and a D2 section", i0 >= 0 and i1 > i0 and i2 >= 0)
    finals = d2_checks(text_d2)
    out = {
        "created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "note": "CPU-only verification of D4 (loop_extrap) + D2 (p12/D8 6000) JSONs and report text; no GPU/training.",
        "checks": CHECKS, "n_checks": len(CHECKS),
        "n_pass": int(sum(1 for c in CHECKS if c["pass"])),
        "all_checks_pass": bool(CHECKS and all(c["pass"] for c in CHECKS)),
        "headline": {"D4": {"learned_mean_11_12": round(float(summ["aggregate"]["random_learned"]["mean_acc_11_12"]), 4),
                            "sin_mean_11_12": round(float(summ["aggregate"]["random_sin"]["mean_acc_11_12"]), 4),
                            "allk_mean_11_12": round(float(summ["aggregate"]["random_allk"]["mean_acc_11_12"]), 4),
                            "fixed_peaks": {n: {"std_peak_t": summ["aggregate"][n]["peak_t_mean"],
                                                "kctrl_peak_t": summ["aggregate"][n]["peak_t_kembctrl_mean"],
                                                "peak_acc": round(float(summ["aggregate"][n]["peak_acc_mean"]), 4),
                                                "kctrl_moves": summ["aggregate"][n]["peak_moves_under_kembctrl"]}
                                            for n in ("fixed3", "fixed6", "fixed9")}},
                    "D2": finals},
    }
    json.dump(out, open(HERE / "loop_extrap_verify.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    msg = f"\nVERIFY: {out['n_pass']}/{out['n_checks']} checks passed; all_checks_pass={out['all_checks_pass']}"
    print(msg)
    OUT.append(msg)
    (HERE / "loop_extrap_verify.log").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("saved loop_extrap_verify.json / loop_extrap_verify.log")


if __name__ == "__main__":
    main()

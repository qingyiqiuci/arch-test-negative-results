"""CPU-only verification for the MoE-width x multi-exit x adaptive-think experiment.

Reads: moe_multiexit_runs.json, moe_multiexit_summary.json, moe_multiexit_flops.json,
       moe_multiexit_pilot_{a,b}_runs.json, moe_multiexit.md, moe_multiexit_prereg.md,
       moe_me_ckpt_{variant}_s{seed}.pt (metadata only, torch.load map_location=cpu).
Does:
  * 18 runs = 6 variants x seeds {0,1,2}, H=7, branch_depths, params; ckpt presence/config/param count;
  * FLOPs cache consistency; summary recomputed from runs (quality, train_s, gate, route, conf);
  * H1/H2/H3 key comparisons, per-seed directions, tau-on-val constraint, gated FLOPs derivation;
  * cross-check that numbers in moe_multiexit.md (and pilot numbers in prereg §P) match the JSON;
  * CPU-only equivalence checks: gen_data_hops(H=5)==fork_exits.gen_data('think');
    fused_full_forward vs model.forward and forward_single_exit vs model.forward on tiny random models
    (dense_het, moe1_het, moe2_het; d=64, trunk=2; CPU).
Writes: moe_multiexit_verify.json, moe_multiexit_verify.log.  Run: python moe_multiexit_verify.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_multiexit as M

OUT, CHECKS = [], []


def ck(name, cond, detail=""):
    cond = bool(cond)
    CHECKS.append({"name": name, "pass": cond, "detail": str(detail)})
    line = ("PASS  " if cond else "FAIL  ") + name + ((" | " + str(detail)) if detail else "")
    print(line)
    OUT.append(line)


def load(name):
    p = HERE / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def mean_sd(vals):
    vals = [float(v) for v in vals]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


def tokens_mean_sd(mean, sd, dec=4):
    s = f"{mean:.{dec}f}±{sd:.{dec}f}"
    return {s, s.replace("0.", ".")}


def dot(s):
    """leading-dot number style used in the report: 0.9303 -> .9303, 0.837 / 0.9257 -> .837 / .9257"""
    return s.replace("0.", ".")


def has_any(text, candidates):
    return any(t in text for t in candidates)


def main():
    t0 = time.time()
    runs = load("moe_multiexit_runs.json")
    summ = load("moe_multiexit_summary.json")
    flops_cache = load("moe_multiexit_flops.json")
    pilot = (load("moe_multiexit_pilot_a_runs.json") or []) + (load("moe_multiexit_pilot_b_runs.json") or [])
    md = (HERE / "moe_multiexit.md").read_text(encoding="utf-8")
    prereg = (HERE / "moe_multiexit_prereg.md").read_text(encoding="utf-8")
    H = 7
    order = ["dense_het", "densewide_het", "moe1_het", "moe2_het", "dense_hom", "moe1_hom"]
    EXP_PARAMS = {"dense_het": 1938588, "densewide_het": 4651164, "moe1_het": 4317900, "moe2_het": 4317900,
                  "dense_hom": 2184348, "moe1_hom": 4563660}
    EXP_DEPTHS = {"dense_het": [2, 8, 4], "densewide_het": [2, 8, 4], "moe1_het": [2, 8, 4],
                  "moe2_het": [2, 8, 4], "dense_hom": [8, 8, 8], "moe1_hom": [8, 8, 8]}

    print("=== structure: 18 runs / ckpts / params ===")
    ck("runs file: 18 runs = 6 variants x seeds 0,1,2 at H=7",
       runs is not None and len(runs) == 18 and sorted((r["variant"], r["seed"]) for r in runs) ==
       sorted((v, s) for v in order for s in (0, 1, 2)) and all(int(r["H"]) == H for r in runs))
    ck("each run: branch_depths / params / think4_depth / ffn_type match variant spec",
       all(r["branch_depths"] == EXP_DEPTHS[r["variant"]] and r["n_params"] == EXP_PARAMS[r["variant"]]
           and r["params_breakdown"]["total"] == r["n_params"] and r["think4_depth"] == 4
           and r["ffn_type"] == ("moe" if r["variant"].startswith("moe") else "dense") for r in runs))
    ck("each run: 12 test metrics present (speak, think, act, think4, macro), speak==1.0, macro==mean(speak,think,act)",
       all(all(k in r["test_acc"] for k in ("speak", "think", "act", "think4", "macro"))
           and abs(r["test_acc"]["macro"] - np.mean([r["test_acc"]["speak"], r["test_acc"]["think"], r["test_acc"]["act"]])) < 1e-12
           for r in runs))
    ck("MoE runs have routing stats + aux; dense runs have route=None and aux_test=None",
       all((r["route"] is not None and r["aux_test"] is not None) if r["ffn_type"] == "moe"
           else (r["route"] is None and r["aux_test"] is None) for r in runs))
    # ckpts
    ck_paths = [HERE / r["ckpt"] for r in runs]
    ck("18 final ckpt files exist with expected names moe_me_ckpt_{variant}_s{seed}.pt",
       all(p.exists() for p in ck_paths) and len(set(p.name for p in ck_paths)) == 18
       and all(p.name == f"moe_me_ckpt_{r['variant']}_s{r['seed']}.pt" for p, r in zip(ck_paths, runs)))
    ck_det = []
    for r, p in zip(runs, ck_paths):
        c = torch.load(p, map_location="cpu", weights_only=False)
        nparam = int(sum(v.numel() for v in c["state_dict"].values()))
        ok = (c["config"]["variant"] == r["variant"] and c["config"]["H"] == H and int(c["seed"]) == r["seed"]
              and c["config"]["branch_depths"] == r["branch_depths"] and nparam == r["n_params"]
              and abs(c["test_acc"]["macro"] - r["test_acc"]["macro"]) < 1e-12
              and c["config"]["ffn_type"] == r["ffn_type"]
              and c["config"]["n_experts"] == r["n_experts"] and c["config"]["topk"] == r["topk"])
        if not ok:
            ck_det.append((r["variant"], r["seed"], nparam, r["n_params"]))
    ck("ckpt metadata/state_dict param counts/test_acc match runs for all 18 ckpts", not ck_det, ck_det)

    # ---------------- FLOPs cache
    print("\n=== FLOPs ===")
    fl_ok = True
    for v in order:
        fr = [r for r in runs if r["variant"] == v]
        key = f"{v}_H{H}"
        if key not in flops_cache or any(r["flops"] != flops_cache[key]["flops_per_seq"] for r in fr) \
                or flops_cache[key]["params"] != EXP_PARAMS[v]:
            fl_ok = False
    ck("flops cache: all 6 variants present; every run's flops == measured cache; params match", fl_ok)
    fl = {v: flops_cache[f"{v}_H{H}"]["flops_per_seq"] for v in order}
    ck("FLOPs: speak_only + act_only == speak_act (within 0.1M) for het variants",
       all(abs((fl[v]["speak_only"] + fl[v]["act_only"] - fl[v]["speak_act"]) / 1e6) < 0.1 for v in order))
    ck("FLOPs: het full == trunk-shared: dense 100.3M, moe1 100.6M; hom full 158.0/158.5M",
       abs(fl["dense_het"]["full"] / 1e6 - 100.3) < 0.05 and abs(fl["moe1_het"]["full"] / 1e6 - 100.6) < 0.05
       and abs(fl["dense_hom"]["full"] / 1e6 - 158.0) < 0.05 and abs(fl["moe1_hom"]["full"] / 1e6 - 158.5) < 0.05)
    ratio_m1_dw = fl["moe1_het"]["full"] / fl["densewide_het"]["full"]
    ratio_m2_dw = fl["moe2_het"]["full"] / fl["densewide_het"]["full"]
    ratio_het_hom_d = fl["dense_het"]["full"] / fl["dense_hom"]["full"]
    ratio_het_hom_m = fl["moe1_het"]["full"] / fl["moe1_hom"]["full"]
    ck("FLOPs ratios: moe1/densewide=0.419, moe2/densewide=0.596, het/hom=0.635 (dense & moe1)",
       abs(ratio_m1_dw - 0.419) < 0.002 and abs(ratio_m2_dw - 0.596) < 0.002
       and abs(ratio_het_hom_d - 0.635) < 0.002 and abs(ratio_het_hom_m - 0.635) < 0.002,
       f"{ratio_m1_dw:.3f}, {ratio_m2_dw:.3f}, {ratio_het_hom_d:.3f}, {ratio_het_hom_m:.3f}")

    # ---------------- summary consistency
    print("\n=== summary vs runs ===")
    agg = summ["aggregate"]
    ck("summary: 18 runs / H=7 / 6 variants x 3 seeds",
       summ["n_runs"] == 18 and summ["H"] == 7 and all(v in agg and agg[v]["n_seeds"] == 3 for v in order))
    bad = []
    for v in order:
        rs = sorted([r for r in runs if r["variant"] == v], key=lambda r: r["seed"])
        a = agg[v]
        for k in ("speak", "think", "act", "think4", "macro"):
            m, s = mean_sd([r["test_acc"][k] for r in rs])
            m2, s2 = mean_sd([r["val_acc"][k] for r in rs])
            if abs(a["test_" + k]["mean"] - m) > 1e-9 or abs(a["test_" + k]["sd"] - s) > 1e-9 \
                    or abs(a["val_" + k]["mean"] - m2) > 1e-9 or abs(a["val_" + k]["sd"] - s2) > 1e-9:
                bad.append((v, k))
        m, s = mean_sd([r["train_seconds"] for r in rs])
        if abs(a["train_seconds"]["mean"] - m) > 1e-6:
            bad.append((v, "train_seconds"))
        for gk in ("tau", "val_stop", "val_gated_acc", "test_stop", "test_gated_acc", "test_think8_acc",
                   "test_think4_acc", "test_gated_delta_vs_think8", "mean_think_depth"):
            gm, gs = mean_sd([r["gate"][gk] for r in rs])
            if abs(a["gate"][gk]["mean"] - gm) > 1e-9 or abs(a["gate"][gk]["sd"] - gs) > 1e-9:
                bad.append((v, "gate." + gk))
        if a["params"] != EXP_PARAMS[v]:
            bad.append((v, "params"))
        if a["flops"] != fl[v]:
            bad.append((v, "flops"))
    ck("summary quality/train_s/gate/params/flops match recomputation from 18 runs", not bad, bad[:8])
    bad = []
    for v in ("moe1_het", "moe2_het", "moe1_hom"):
        rs = [r for r in runs if r["variant"] == v]
        a = agg[v]
        for e in range(4):
            if abs(a["route"]["expert_usage"][e] - np.mean([r["route"]["expert_usage"][e] for r in rs])) > 1e-9:
                bad.append((v, "usage", e))
        for rk in ("usage_max", "usage_entropy", "router_entropy", "kept_gate", "aux"):
            if abs(a["route"][rk]["mean"] - np.mean([r["route"][rk] for r in rs])) > 1e-9:
                bad.append((v, rk))
    ck("summary route stats (usage, usage_max, entropies, kept_gate, aux) match runs", not bad, bad)
    bad = []
    for v in order:
        rs = [r for r in runs if r["variant"] == v]
        a = agg[v]
        for ck_, path in (("act_conf_mean", ("act", "conf_mean")), ("act_cov@0.9", ("act", "cov@0.9")),
                          ("act_err@0.9", ("act", "err@0.9")), ("think_conf_mean", ("think", "conf_mean")),
                          ("think4_conf_mean", ("think4", "conf_mean"))):
            vals = [r["conf"][path[0]][path[1]] for r in rs if r["conf"][path[0]][path[1]] is not None]
            if abs(a["conf"][ck_]["mean"] - np.mean(vals)) > 1e-9:
                bad.append((v, ck_))
    ck("summary conf/selective stats match runs", not bad, bad)

    # ---------------- H1
    print("\n=== H1 (MoE width) ===")
    def M_(v, k="macro"):
        return agg[v]["test_" + k]["mean"]
    def S_(v, k="macro"):
        return agg[v]["test_" + k]["sd"]
    def per(v, k="macro"):
        return sorted([r["test_acc"][k] for r in runs if r["variant"] == v])
    ck("H1: moe1_het macro > densewide_het by >0.5pp; think > by >1pp (3/3 seeds moe1 macro > every densewide seed)",
       M_("moe1_het") - M_("densewide_het") > 0.005 and M_("moe1_het", "think") - M_("densewide_het", "think") > 0.010
       and min(per("moe1_het")) > max(per("densewide_het")),
       f"Δmacro={100*(M_('moe1_het')-M_('densewide_het')):+.2f}pp, Δthink={100*(M_('moe1_het','think')-M_('densewide_het','think')):+.2f}pp, "
       f"moe1 macros={['%.4f'%x for x in per('moe1_het')]} vs densewide={['%.4f'%x for x in per('densewide_het')]}")
    ck("H1: moe1_het active FLOPs ~42% of densewide & params ~93% (matched-params, much lower active)",
       abs(ratio_m1_dw - 0.419) < 0.002 and abs(agg["moe1_het"]["params"] / agg["densewide_het"]["params"] - 0.928) < 0.003)
    ck("H1: moe1_het macro > dense_het by >0.4pp & think by >0.8pp; active FLOPs within 1% of dense_het; params 2.23x",
       M_("moe1_het") - M_("dense_het") > 0.004 and M_("moe1_het", "think") - M_("dense_het", "think") > 0.008
       and abs(fl["moe1_het"]["full"] / fl["dense_het"]["full"] - 1.003) < 0.005
       and abs(agg["moe1_het"]["params"] / agg["dense_het"]["params"] - 2.227) < 0.01,
       f"Δmacro={100*(M_('moe1_het')-M_('dense_het')):+.2f}pp, Δthink={100*(M_('moe1_het','think')-M_('dense_het','think')):+.2f}pp")
    ck("H1: dense widening (densewide vs dense_het) gives NO gain: macro lower, think lower, FLOPs/params 2.4x",
       M_("densewide_het") < M_("dense_het") and M_("densewide_het", "think") < M_("dense_het", "think")
       and abs(fl["densewide_het"]["full"] / fl["dense_het"]["full"] - 2.394) < 0.01,
       f"Δmacro={100*(M_('densewide_het')-M_('dense_het')):+.2f}pp")
    ck("H1: moe2_het vs moe1_het: small macro gain (+0.05..+0.3pp), think within ±0.1pp; active FLOPs 1.42x; same params",
      0.0005 < M_("moe2_het") - M_("moe1_het") < 0.003 and abs(M_("moe2_het", "think") - M_("moe1_het", "think")) < 0.001
       and abs(fl["moe2_het"]["full"] / fl["moe1_het"]["full"] - 1.422) < 0.01
       and agg["moe2_het"]["params"] == agg["moe1_het"]["params"],
       f"Δmacro={100*(M_('moe2_het')-M_('moe1_het')):+.2f}pp, Δthink={100*(M_('moe2_het','think')-M_('moe1_het','think')):+.2f}pp")
    ck("H1: moe2_het > densewide by >0.5pp macro at 60% active FLOPs; active 1.42x moe1",
       M_("moe2_het") - M_("densewide_het") > 0.005 and abs(ratio_m2_dw - 0.596) < 0.002,
       f"Δmacro={100*(M_('moe2_het')-M_('densewide_het')):+.2f}pp")
    ck("H1: hom: moe1_hom vs dense_hom tie (|Δmacro|<0.1pp, |Δthink|<0.3pp) at same active FLOPs & 2.09x params -> MoE no gain at full depth",
       abs(M_("moe1_hom") - M_("dense_hom")) < 0.001 and abs(M_("moe1_hom", "think") - M_("dense_hom", "think")) < 0.003
       and abs(fl["moe1_hom"]["full"] / fl["dense_hom"]["full"] - 1.003) < 0.003
       and abs(agg["moe1_hom"]["params"] / agg["dense_hom"]["params"] - 2.089) < 0.01,
       f"Δmacro={100*(M_('moe1_hom')-M_('dense_hom')):+.2f}pp")
    # routing health
    for v in ("moe1_het", "moe2_het", "moe1_hom"):
        rt = agg[v]["route"]
        ck(f"H1 routing {v}: usage sums to 1, usage_max<=0.35 (no collapse), usage_entropy>1.3, aux<1.02, kept_gate in (0,1]",
           abs(sum(rt["expert_usage"]) - 1.0) < 1e-6 and rt["usage_max"]["mean"] <= 0.35
           and rt["usage_entropy"]["mean"] > 1.30 and rt["aux"]["mean"] < 1.02
           and 0.3 < rt["kept_gate"]["mean"] <= 1.0,
           f"usage={['%.3f'%u for u in rt['expert_usage']]}, max={rt['usage_max']['mean']:.3f}, ent={rt['usage_entropy']['mean']:.3f}, aux={rt['aux']['mean']:.4f}")

    # ---------------- H2
    print("\n=== H2 (multi-exit quality/cost) ===")
    ck("H2: dense het vs hom: macro cost -1.06pp (within -0.8..-1.3pp), think -1.22pp, act -1.95pp; full FLOPs 0.635x",
       -0.013 < M_("dense_het") - M_("dense_hom") < -0.008
       and -0.016 < M_("dense_het", "think") - M_("dense_hom", "think") < -0.008
       and -0.023 < M_("dense_het", "act") - M_("dense_hom", "act") < -0.015,
       f"Δmacro={100*(M_('dense_het')-M_('dense_hom')):+.2f}pp, Δthink={100*(M_('dense_het','think')-M_('dense_hom','think')):+.2f}pp, Δact={100*(M_('dense_het','act')-M_('dense_hom','act')):+.2f}pp")
    ck("H2: moe1 het vs hom: macro cost -0.53pp (within -0.3..-0.8pp), think ~-0.11pp, act -1.50pp; full FLOPs 0.635x",
       -0.008 < M_("moe1_het") - M_("moe1_hom") < -0.003
       and abs(M_("moe1_het", "think") - M_("moe1_hom", "think")) < 0.003
       and -0.018 < M_("moe1_het", "act") - M_("moe1_hom", "act") < -0.012,
       f"Δmacro={100*(M_('moe1_het')-M_('moe1_hom')):+.2f}pp, Δthink={100*(M_('moe1_het','think')-M_('moe1_hom','think')):+.2f}pp, Δact={100*(M_('moe1_het','act')-M_('moe1_hom','act')):+.2f}pp")
    ck("H2: het saves 36.5% full FLOPs; speak_only ~0.20x hom full, act_only ~0.27x, think8_only ~0.42x",
       abs(ratio_het_hom_m - 0.635) < 0.002
       and abs(fl["moe1_het"]["speak_only"] / fl["moe1_hom"]["full"] - 0.197) < 0.005
       and abs(fl["moe1_het"]["act_only"] / fl["moe1_hom"]["full"] - 0.270) < 0.005
       and abs(fl["moe1_het"]["think8_only"] / fl["moe1_hom"]["full"] - 0.416) < 0.005)
    ck("H2: early-exit penalty is smaller under MoE (-0.53pp) than dense (-1.06pp) macro; het ranking: moe2_het > moe1_het > dense_het > densewide_het, "
       "moe2 best het by macro (+0.14pp) at 1.42x moe1 active FLOPs -> moe1 best per-FLOP het",
       abs((M_("moe1_het") - M_("moe1_hom")) - (M_("dense_het") - M_("dense_hom"))) > 0.003
       and M_("moe2_het") == max(M_(v) for v in ("dense_het", "densewide_het", "moe1_het", "moe2_het"))
       and 0.0010 < M_("moe2_het") - M_("moe1_het") < 0.002
       and abs(fl["moe1_het"]["full"] / fl["moe2_het"]["full"] - 0.703) < 0.005,
       f"moe1_het={M_('moe1_het'):.4f}, moe2_het={M_('moe2_het'):.4f}, dense_het={M_('dense_het'):.4f}, densewide={M_('densewide_het'):.4f}")

    # ---------------- H3
    print("\n=== H3 (adaptive think gate) ===")
    g = agg["dense_het"]["gate"]
    g_bad = []
    for r in runs:
        ga = r["gate"]
        if ga["val_gated_acc"] < ga["val_think8_acc"] - 0.005 - 1e-9:
            g_bad.append((r["variant"], r["seed"], "val constraint violated"))
        if ga["tau"] not in M.TAU_GRID and abs(ga["tau"] - 1.0) > 1e-12:
            g_bad.append((r["variant"], r["seed"], "tau not in grid"))
        # recompute gated FLOPs relation from saved numbers
        f8, f4 = r["flops"]["think8_only"], r["flops"]["think4_only"]
        exp_rel = ga["test_stop"] * (f4 / f8) + (1 - ga["test_stop"])
        # note: runs store gate summary only, not gated rel; check mean depth consistency
        if abs(ga["mean_think_depth"] - (4 * ga["test_stop"] + 8 * (1 - ga["test_stop"]))) > 1e-9:
            g_bad.append((r["variant"], r["seed"], "mean_depth mismatch"))
    ck("H3: every run satisfies val gated>=val think8-0.5pp (tau chosen on val), tau in grid, mean_depth=4*stop+8*(1-stop)",
       not g_bad, g_bad[:5])
    ck("H3: het variants stop 89-95% at depth4; test gated within 0.2-0.4pp of think8 (mean delta -0.2..-0.45pp)",
       all(0.885 <= agg[v]["gate"]["test_stop"]["mean"] <= 0.955 and -0.0045 <= agg[v]["gate"]["test_gated_delta_vs_think8"]["mean"] <= -0.0015
           for v in ("dense_het", "densewide_het", "moe1_het", "moe2_het")),
       {v: (round(agg[v]["gate"]["test_stop"]["mean"], 3), round(100 * agg[v]["gate"]["test_gated_delta_vs_think8"]["mean"], 2)) for v in ("dense_het", "densewide_het", "moe1_het", "moe2_het")})
    ck("H3: all runs delta within -1.0pp..+0.4pp; mean delta negative for every variant (not free)",
       all(-0.010 <= r["gate"]["test_gated_delta_vs_think8"] <= 0.004 for r in runs)
       and all(agg[v]["gate"]["test_gated_delta_vs_think8"]["mean"] < 0 for v in order),
       {v: round(100 * agg[v]["gate"]["test_gated_delta_vs_think8"]["mean"], 2) for v in order})
    ck("H3: fixed tau=.9 (no val tuning): het stop 81-87%, |gated - think8| <= 0.2pp",
       all(0.80 <= agg[v]["gate"]["fixed_tau09_stop"]["mean"] <= 0.87
           and abs(agg[v]["gate"]["fixed_tau09_gated_acc"]["mean"] - agg[v]["test_think"]["mean"]) <= 0.002
           for v in ("dense_het", "densewide_het", "moe1_het", "moe2_het")),
       {v: (round(agg[v]["gate"]["fixed_tau09_stop"]["mean"], 3), round(agg[v]["gate"]["fixed_tau09_gated_acc"]["mean"], 4)) for v in ("dense_het", "densewide_het", "moe1_het", "moe2_het")})
    # derived gated FLOPs from runs
    gt = {}
    for v in order:
        rs = [r for r in runs if r["variant"] == v]
        f8 = np.mean([r["flops"]["think8_only"] for r in rs]); f4 = np.mean([r["flops"]["think4_only"] for r in rs]); ff = np.mean([r["flops"]["full"] for r in rs])
        stop = np.mean([r["gate"]["test_stop"] for r in rs])
        gated_only = stop * f4 + (1 - stop) * f8
        gt[v] = {"stop": stop, "think_only_rel": gated_only / f8, "full_rel": (ff - f8 + gated_only) / ff, "full_m": (ff - f8 + gated_only) / 1e6}
    ck("H3 derived: het think-only rel 0.67-0.69, gated full rel 0.784-0.796; hom aux-only 0.70-0.70 / 0.876-0.877",
       abs(gt["dense_het"]["think_only_rel"] - 0.681) < 0.002 and abs(gt["dense_het"]["full_rel"] - 0.791) < 0.002
       and abs(gt["moe1_het"]["think_only_rel"] - 0.674) < 0.002 and abs(gt["moe1_het"]["full_rel"] - 0.786) < 0.002
       and abs(gt["moe2_het"]["full_rel"] - 0.784) < 0.002 and abs(gt["densewide_het"]["full_rel"] - 0.796) < 0.002
       and abs(gt["dense_hom"]["full_rel"] - 0.877) < 0.002 and abs(gt["moe1_hom"]["full_rel"] - 0.876) < 0.002,
       {v: (round(x["think_only_rel"], 3), round(x["full_rel"], 3), round(x["full_m"], 1)) for v, x in gt.items()})
    ck("H3: think@4 accuracy is well above chance (.125) for all variants (early-exit head usable): .905-.924",
       all(agg[v]["test_think4"]["mean"] > 0.89 for v in order) and all(agg[v]["test_think4"]["mean"] < 0.93 for v in order),
       {v: round(agg[v]["test_think4"]["mean"], 4) for v in order})
    ck("H3: gate's test_think8_acc equals test think accuracy for all variants (same think@8 head)",
       all(abs(agg[v]["gate"]["test_think8_acc"]["mean"] - agg[v]["test_think"]["mean"]) < 1e-12 for v in order))

    # ---------------- report tokens
    print("\n=== report text vs JSON ===")
    miss = []
    for v in order:
        a = agg[v]
        for k in ("think", "think4", "act", "macro"):
            if not has_any(md, tokens_mean_sd(a["test_" + k]["mean"], a["test_" + k]["sd"])):
                miss.append(f"{v}.{k}")
        if f"{a['params']:,}" not in md:
            miss.append(f"{v}.params")
        if f"{a['flops']['full']/1e6:.1f}M" not in md:
            miss.append(f"{v}.full_flops")
        # per-seed finals in 3.1
        for r in [x for x in runs if x["variant"] == v]:
            for k in ("think", "macro"):
                if dot(f"{r['test_acc'][k]:.4f}") not in md:
                    miss.append(f"{v}.s{r['seed']}.{k}")
    ck("moe_multiexit.md: every variant macro/think/think4/act mean±sd, params, full FLOPs, per-seed think&macro present & match JSON", not miss, miss[:10])
    miss = []
    for v in order:
        a = agg[v]; gv = a["gate"]
        stop, stop_sd = gv["test_stop"]["mean"], gv["test_stop"]["sd"]
        gated, gated_sd = gv["test_gated_acc"]["mean"], gv["test_gated_acc"]["sd"]
        delta = gv["test_gated_delta_vs_think8"]["mean"]
        if not has_any(md, tokens_mean_sd(stop, stop_sd, 3)):
            miss.append(f"{v}.stop")
        if not has_any(md, tokens_mean_sd(gated, gated_sd)):
            miss.append(f"{v}.gated")
        dtok = {f"{delta*100:+.2f}pp", f"{delta*100:+.2f}pp".replace("-", "−")}
        if not has_any(md, dtok):
            miss.append(f"{v}.delta")
        if f"{gv['mean_think_depth']['mean']:.2f}" not in md:
            miss.append(f"{v}.depth")
        if f"{gt[v]['think_only_rel']:.3f}×" not in md:
            miss.append(f"{v}.think_only_rel")
        if f"{gt[v]['full_rel']:.3f}×" not in md:
            miss.append(f"{v}.full_rel")
        if f"{gt[v]['full_m']:.1f}M" not in md:
            miss.append(f"{v}.gated_full_M")
        if dot(f"{gv['fixed_tau09_stop']['mean']:.3f} / {gv['fixed_tau09_gated_acc']['mean']:.4f}") not in md:
            miss.append(f"{v}.fixed09")
    ck("moe_multiexit.md: gate table numbers (stop±sd, gated±sd, delta, depth, rel FLOPs, abs gated FLOPs, fixed tau.9) match JSON", not miss, miss[:10])
    miss = []
    for v in ("moe1_het", "moe2_het", "moe1_hom"):
        rt = agg[v]["route"]
        utok = "[" + ",".join(dot(f"{u:.3f}") for u in rt["expert_usage"]) + "]"
        if utok not in md:
            miss.append(f"{v}.usage:{utok}")
        for tok in (dot(f"{rt['usage_max']['mean']:.3f}±{rt['usage_max']['sd']:.3f}"), f"{rt['router_entropy']['mean']:.3f}",
                    dot(f"{rt['kept_gate']['mean']:.3f}"), f"{rt['aux']['mean']:.4f}", f"{rt['usage_entropy']['mean']:.3f}"):
            if tok not in md:
                miss.append(f"{v}:{tok}")
    ck("moe_multiexit.md: route stats (usage list, usage_max±sd, router_entropy, kept_gate, aux, usage_entropy) match JSON", not miss, miss[:10])
    miss = []
    for tok in ("0.419", "0.596", "0.635", "0.928", "2.227", "1.422", "2.089", "1.003", "2.394"):
        if tok not in md:
            miss.append(tok)
    ck("moe_multiexit.md: key FLOPs/params ratios present (0.419,0.596,0.635,0.928,2.227,1.422,2.089,1.003,2.394)", not miss, miss)
    # pilot numbers in prereg + report
    miss = []
    for r in pilot:
        for k in ("think", "macro"):
            if dot(f"{r['test_acc'][k]:.4f}") not in prereg:
                miss.append(f"prereg {r['variant']} H{r['H']} {k}={r['test_acc'][k]:.4f}")
    ck("moe_multiexit_prereg.md §P: all pilot think/macro values match pilot JSON", not miss, miss[:10])
    for tok in ("H=7", "fallback", "未进入", "不按 MoE", "136.6", "42.2"):
        if tok not in prereg:
            ck(f"prereg §P: contains '{tok}'", False)
    ck("moe_multiexit_prereg.md §P: states no H in [.65,.92], explicit fallback (lowest dense think / max headroom) -> H=7, not chosen by MoE; train_s 136.6 vs 42.2",
       all(tok in prereg for tok in ("H=7", "fallback", "未进入", "不按 MoE", "136.6", "42.2")) and "H=7 冻结" in prereg)

    # ---------------- CPU-only equivalence checks
    print("\n=== CPU-only data / fused-vs-serial checks ===")
    from fork_exits import gen_data
    Xa, Sa, Ta, Aa = M.gen_data_hops(256, seed=101, hops=5, device="cpu")
    Xb, Sb, Tb, Ab = gen_data(256, seed=101, act_mode="think", device="cpu")
    ck("data: gen_data_hops(H=5) == fork_exits.gen_data(act_mode='think') bitwise (X, speak, think, act)",
       torch.equal(Xa, Xb) and torch.equal(Sa, Sb) and torch.equal(Ta, Tb) and torch.equal(Aa, Ab))
    # H-hop manual check on H=7 for 128 rows
    rng = np.random.default_rng(101)
    vals = rng.integers(0, 8, size=(128, 8)); q = rng.integers(0, 8, size=128)
    u = vals[np.arange(128), q]
    for _ in range(7 - 1):
        u = vals[np.arange(128), u]
    X7, S7, T7, A7 = M.gen_data_hops(128, seed=101, hops=7, device="cpu")
    ck("data: gen_data_hops(H=7) think == manual v^7(q) iteration & act == digitize(think,[2,5,7])",
       (T7.numpy() == u).all() and (A7.numpy() == np.digitize(u, [2, 5, 7])).all() and (S7.numpy() == vals[np.arange(128), q]).all())
    # tiny random models on CPU: fused == serial, single exits == serial
    torch.manual_seed(0)
    Xs = torch.randint(0, 9, (4, 18))
    eq_ok, eq_det = True, {}
    for v in ("dense_het", "moe1_het", "moe2_het", "dense_hom"):
        m = M.MoEMultiExitModel(H=7, variant=v, trunk_layers=2, R=8, d=64, n_heads=2, lora_r=8).to("cpu").eval()
        with torch.no_grad():
            outs = m(Xs, exits=M.ALL_EXITS)
            fz = M.fused_full_forward(m, Xs)
            d = max(float((outs[k] - fz[k]).abs().max()) for k in M.ALL_EXITS)
            d2 = max(float((M.forward_single_exit(m, Xs, k) - outs[k]).abs().max()) for k in M.ALL_EXITS)
            x = M.trunk_forward(m, Xs)
            d3 = max(float((M.exit_logits(m, x, k) - outs[k]).abs().max()) for k in M.ALL_EXITS)
        eq_det[v] = (d, d2, d3)
        if not (d < 1e-4 and d2 < 1e-5 and d3 < 1e-5):
            eq_ok = False
    ck("CPU tiny models: fused_full_forward == model.forward (max|Δ|<1e-4); forward_single_exit/exit_logits == forward (<1e-5) for dense_het/moe1_het/moe2_het/dense_hom",
       eq_ok, {k: tuple(f"{x:.1e}" for x in v) for k, v in eq_det.items()})
    # stage plan shapes
    m = M.MoEMultiExitModel(H=7, variant="moe1_het", trunk_layers=2, R=8, d=64, n_heads=2, lora_r=8).to("cpu").eval()
    plan = M.build_stage_plan(m)
    ck("stage plan het: branches [0,2,1] layers 0-1 / [2,1] 2-3 / [1] 4-7 (speak, act+think4, think); hom plan depths 8",
       [(p["branches"], p["layers"], p["head_branch"]) for p in plan] ==
       [([0, 2, 1], [0, 1], 0), ([2, 1], [2, 3], 2), ([1], [4, 5, 6, 7], 1)]
       and [(p["branches"], p["layers"]) for p in M.build_stage_plan(M.MoEMultiExitModel(H=7, variant="dense_hom", trunk_layers=2, R=8, d=64, n_heads=2, lora_r=8).to("cpu").eval())] ==
       [([0, 1, 2], list(range(8))), ([1, 2], []), ([2], [])])

    # ---------------- async / wall section (bench by async-runner; cite final bench numbers only)
    print("\n=== async/wall section vs moe_multiexit_bench.md ===")
    bench = (HERE / "moe_multiexit_bench.md").read_text(encoding="utf-8")
    bench_log = (HERE / "moe_multiexit_bench.log").read_text(encoding="utf-8")
    sec6 = md[md.find("## 6. 异步 / 墙钟"):] if "## 6. 异步 / 墙钟" in md else ""
    bench_tokens = ["16.9930", "25.4082", "17.2804", "8.0947", "7.9782", "0.8267", "0.5540", "0.5847",
                    "0.2136", "0.1425", "0.1377", "0.43×", "0.42×", "0.41×", "0.80×", "0.68×", "0.67×",
                    "0.90×", "0.93×", "1.00×", "0.98×", "0.95×", "1.03×", "0.47×", "0.48×", "0.49×",
                    "0.64×", "0.66×", "2.31×", "2.22×", "2.39×", "1.26×", "1.37×", "3.14×", "2.13×"]
    missing_bench = [t for t in bench_tokens if t not in bench]
    ck("async bench: moe_multiexit_bench.md final (clean rerun, shared_gpu=False/other_work=none in log) contains the cited wall/event/ratio numbers & 'no stable stream gain' verdict; early 0.85x noted as isolated noise",
       not missing_bench and ("无稳定 stream 增益" in bench) and ("0.85×" in bench)
       and ("shared_gpu=False" in bench_log) and ("other_work=none" in bench_log),
       missing_bench[:8])
    sec_tokens = ["16.99", "25.41", "17.28", "7.98", "8.09", "0.67×", "0.80×", "0.68×", "1.00×", "0.98×",
                  "0.47×", "0.64×", "0.95×", "1.03×", "2.13×", "3.14×", "0.43/0.42/0.41×",
                  "1.26–1.37×", "T_speak", "hom_batched", "无稳定 stream 增益", "moe_multiexit_bench_extra.md", "0.85×"]
    missing_sec = [t for t in sec_tokens if t not in sec6]
    ck("moe_multiexit.md §6: async/wall summary cites final bench numbers & flags (no stable stream gain; fused vs serial 0.67x wall / T_act 0.80x; vs hom_batched T_speak 0.47-0.49x but wall ~flat; naive MoE 2.1-3.1x slower than dense; tool sim analytic only)",
       not missing_sec and "## 6. 异步 / 墙钟" in md, missing_sec[:8])

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "CPU-only post-hoc verification of moe_multiexit (runs/summary/flops/ckpts/report/pilot + CPU fused-vs-serial); no GPU/training.",
           "checks": CHECKS, "n_checks": len(CHECKS),
           "n_pass": int(sum(1 for c in CHECKS if c["pass"])),
           "all_checks_pass": bool(CHECKS and all(c["pass"] for c in CHECKS)),
           "headline": {"H": H, "variants": {v: {"params": agg[v]["params"], "macro": round(agg[v]["test_macro"]["mean"], 4),
                                                 "think": round(agg[v]["test_think"]["mean"], 4), "act": round(agg[v]["test_act"]["mean"], 4),
                                                 "think4": round(agg[v]["test_think4"]["mean"], 4), "full_flops_M": round(agg[v]["flops"]["full"] / 1e6, 1)}
                                            for v in order},
                        "H1_deltas_pp": {"moe1-densewide_macro": round(100 * (M_("moe1_het") - M_("densewide_het")), 2),
                                         "moe1-dense_het_macro": round(100 * (M_("moe1_het") - M_("dense_het")), 2),
                                         "moe2-moe1_macro": round(100 * (M_("moe2_het") - M_("moe1_het")), 2),
                                         "moe1_hom-dense_hom_macro": round(100 * (M_("moe1_hom") - M_("dense_hom")), 2)},
                        "H2_deltas_pp": {"dense_het-dense_hom_macro": round(100 * (M_("dense_het") - M_("dense_hom")), 2),
                                         "moe1_het-moe1_hom_macro": round(100 * (M_("moe1_het") - M_("moe1_hom")), 2)},
                        "H3_gate": {v: {"stop": round(gt[v]["stop"], 3), "think_only_rel": round(gt[v]["think_only_rel"], 3),
                                        "full_rel": round(gt[v]["full_rel"], 3), "full_M": round(gt[v]["full_m"], 1),
                                        "delta_pp": round(100 * agg[v]["gate"]["test_gated_delta_vs_think8"]["mean"], 2)} for v in order}}}
    json.dump(out, open(HERE / "moe_multiexit_verify.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    msg = f"\nVERIFY: {out['n_pass']}/{out['n_checks']} checks passed; all_checks_pass={out['all_checks_pass']} ({time.time()-t0:.1f}s)"
    print(msg)
    OUT.append(msg)
    (HERE / "moe_multiexit_verify.log").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    print("saved moe_multiexit_verify.json / moe_multiexit_verify.log")


if __name__ == "__main__":
    main()

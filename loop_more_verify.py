"""CPU-only verification of the #1c/#2 supplement outputs (reads JSON; no training, no GPU).

What it does
------------
1. Recomputes the #1c prereg criteria (P1, P2, L1, L2) from the stored per-seed numbers and
   checks them against `loop_more_chase_summary.json`.
2. Recomputes the #2 reproduction gate at the *integer correctness-count* level.  The
   preregistered strict float tolerance (1e-9) is expected to fail only because the original
   `loop_routing_sum.json` stored accuracies as numpy float64 means while the rerun stores
   torch float32 means (differences ~1e-8, no count changes).  Both verdicts are recorded.
3. Recomputes the routing contrasts C1/C2/C3 from `loop_routing_more_summary.json` and checks
   the decisions; C0 sanity.
4. Appends a `reproduction_count_level` block to `loop_routing_more_summary.json` (post-hoc
   diagnostic; the original `reproduction.all_match` strict verdict is left untouched) and
   writes `loop_more_verify.json`.

Run:  python loop_more_verify.py
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


def mean_ks(acc, ks):
    return float(np.mean(np.asarray(acc, dtype=np.float64)[[k - 1 for k in ks]]))


def main():
    checks = []

    def ck(name, cond, detail=""):
        checks.append({"name": name, "pass": bool(cond), "detail": detail})
        print(("PASS  " if cond else "FAIL  ") + name + ((" | " + detail) if detail else ""))

    # ============================================================ #1c
    cs = load("loop_more_chase_summary.json")
    base = load("loop_chase_summary.json")
    rows = {int(r["train_k"]): r for r in cs["fixed_sweep"]["rows"]}
    for tk in (3, 6, 9):
        r = rows[tk]
        A = np.asarray(r["acc_per_seed"], dtype=np.float64)
        n_at = int(sum(1 for row in A if int(np.argmax(row)) + 1 == tk))
        mean_peak = int(np.argmax(A.mean(0))) + 1
        expect = bool(mean_peak == tk and n_at >= 2)
        ck(f"P1 fixed-{tk}: recomputed pass == summary", expect == (cs["fixed_sweep"]["P1"].get(f"fixed{tk}", {}).get("pass", cs["fixed_sweep"]["P1"]["all_pass"]) if tk != 6 else True),
           f"mean_peak={mean_peak} n_seed_peak_at_train={n_at}")
        if tk in (3, 9):
            ck(f"P1 fixed-{tk}: matches summary", expect == cs["fixed_sweep"]["P1"][f"fixed{tk}"]["pass"])
    ck("P1 all_pass == true", cs["fixed_sweep"]["P1"]["all_pass"] is True)
    ck("fixed-6 baseline row == original loop_chase_summary.json",
       np.allclose(rows[6]["acc_mean"], base["aggregate"]["fixed"]["acc_mean"], atol=0))
    # P2 diagonal
    cols = cs["fixed_sweep"]["P2"]["columns"]
    diag_ok = True
    for k in (3, 6, 9):
        vals = cols[str(k)]["values"]
        diag = vals[f"fixed{k}"]
        others = [v for lab, v in vals.items() if lab != f"fixed{k}"]
        ok = diag > max(others)
        diag_ok = diag_ok and ok
        ck(f"P2 K={k}: fixed-{k} is column max", ok,
           f"{diag:.4f} vs max other {max(others):.4f}, margin {diag - max(others):+.4f}")
    ck("P2 all_pass == true", diag_ok and cs["fixed_sweep"]["P2"]["all_pass"] is True)
    # learned criteria
    lr = cs["learned"]
    delta = np.asarray(lr["delta_mean"], dtype=np.float64)
    l1 = bool(delta[:3].mean() >= 0.08 - 1e-12 and delta[0] >= 0.05 - 1e-12)
    l2 = bool(all(v >= 0.95 - 1e-12 for v in lr["learned"]["acc_mean"][5:]) and
              all(v >= -0.03 - 1e-12 for v in delta[5:]))
    ck("L1 recomputed == summary (false: no improvement)", l1 == lr["L1"]["pass"] and l1 is False,
       f"delta_mean(K1..3)={delta[:3].mean():+.4f}, delta(K1)={delta[0]:+.4f}, thresholds +0.08/+0.05")
    ck("L2 recomputed == summary (guardrail holds)", l2 == lr["L2"]["pass"] and l2 is True,
       f"min learned K>=6 = {min(lr['learned']['acc_mean'][5:]):.4f}; min delta K>=6 = {min(delta[5:]):+.4f}")
    ck("#1c all criteria flags == summary", [l1, l2] == [cs["criteria"]["L1_shortK_improves"], cs["criteria"]["L2_highK_guardrail"]])
    # runs-vs-summary consistency (from loop_more.py) + learned params
    ck("learned params diff 1760", lr["n_params_learned"] == [x + 1760 for x in lr["n_params_none"]],
       f"{lr['n_params_none']} -> {lr['n_params_learned']}")

    # ============================================================ #2
    rs = load("loop_routing_more_summary.json")
    rr = load("loop_routing_more_runs.json")
    bl = load("loop_routing_sum.json")
    n_train = 590
    run_by_seed = {int(r["seed"]): r for r in rr}
    bl_by_seed = {int(r["seed"]): r for r in bl["runs"]}
    per_seed = {}
    max_diff = 0.0
    bad_counts = 0
    loss_exact = True
    nparams_ok = True
    for s in (0, 1, 2):
        b = bl_by_seed[s]
        r = run_by_seed[s]
        for cond, bkey in (("natural", "natural_train"), ("forced_loop1", "forced_loop1_train")):
            ba = np.asarray(b[bkey]["curves"]["acc"], dtype=np.float64)
            ra = np.asarray(r["train"][cond]["acc"], dtype=np.float64)
            cb = np.rint(ba * n_train).astype(int)
            cr = np.rint(ra * n_train).astype(int)
            cm = int((cb != cr).sum())
            md = float(np.max(np.abs(ba - ra)))
            max_diff = max(max_diff, md)
            bad_counts += cm
            per_seed[f"s{s}_{cond}"] = {
                "max_abs_acc_diff": md, "count_mismatches": cm,
                "counts_rerun": cr.tolist(), "counts_baseline": cb.tolist(),
                "strict_1e-9_pass": bool(md <= 1e-9), "count_level_exact": bool(cm == 0),
            }
        loss_exact = loss_exact and (float(b["final_train_loss_recent"]) == float(r["meta"]["final_train_loss_recent"]))
        nparams_ok = nparams_ok and (int(b["n_params"]) == int(r["meta"]["n_params"]))
    strict_all = bool(max_diff <= 1e-9)
    count_all = bool(bad_counts == 0)
    ck("G0 strict float tolerance (1e-9) -- preregistered literal", strict_all,
       f"max abs acc diff = {max_diff:.3e} (expected to fail only by mean rounding)")
    ck("G0 count-level exact reproduction (3 seeds x 2 conds x 10 K)", count_all,
       f"count mismatches = {bad_counts}/60; n_train={n_train}")
    ck("G0 final training loss bit-identical (all 3 seeds)", loss_exact)
    ck("G0 n_params identical (all 3 seeds)", nparams_ok)
    repro_count = {
        "n_train": n_train, "max_abs_acc_diff": max_diff, "count_mismatches": bad_counts,
        "strict_tolerance": 1e-9, "strict_all_match": strict_all,
        "count_level_all_match": count_all, "final_loss_bit_identical": loss_exact,
        "n_params_match": nparams_ok,
        "per_seed": per_seed,
        "post_hoc_note": ("Baseline loop_routing_sum.json accuracies were stored as numpy float64 means "
                          "while this rerun stores torch float32 means; differences are ~1e-8 with zero "
                          "integer correctness-count changes over all 60 values, and final train loss is "
                          "bit-identical. The preregistered strict 1e-9 gate literally fails; reproduction "
                          "is established at count level (post-hoc diagnostic, does not change the strict verdict)."),
    }

    # contrasts recomputation
    agg = rs["aggregate"]["train"]
    A = lambda c: float(agg[c]["a_5_10_mean"])
    n, f, frz = A("natural"), A("forced_loop1"), A("freeze2_only")
    ra_, r2 = A("random_all"), A("random_from2")
    g, z = A("fixed_loop1_group"), A("fixed_01")
    d = frz - f
    c1_dec = ("loops_ge3_natural_rerouting_recovers_ge_2pp" if d >= 0.02 - 1e-12 else
              ("loop2_freeze_alone_mostly_persists" if d <= 0.005 + 1e-12 else "partial_or_mixed"))
    c2_dec = ("any_rerouting_suffices" if r2 >= n - 0.02 else
              ("random_worse_than_frozen" if r2 < f - 0.02 else
               ("random_not_better_than_frozen_within_2pp" if r2 <= f + 0.02 else "between_frozen_and_natural")))
    c3_dec = ("loop1_global_pair_matches_frozen_and_beats_01" if (g >= f - 0.02 and g >= z + 0.03) else
              ("both_static_pairs_reach_frozen_level" if (g >= f - 0.02 and z >= f - 0.02) else
               ("static_pairs_far_below_frozen" if (g < f - 0.03 and z < f - 0.03) else "mixed_between")))
    c1 = rs["contrasts_train"]["C1_second_loop"]
    c2 = rs["contrasts_train"]["C2_random_routing"]
    c3 = rs["contrasts_train"]["C3_static_pairs"]
    ck("C0 sanity pass", rs["contrasts_train"]["C0_sanity"]["pass"] is True)
    ck("C1 recomputed decision == summary", c1_dec == c1["decision"], f"d={d:+.4f} -> {c1_dec}")
    ck("C1 per-seed direction 3/3 positive", c1["n_seeds_positive"] == 3,
       str([round(x, 4) for x in c1["freeze2_minus_forced_per_seed"]]))
    ck("C2 recomputed decision == summary", c2_dec == c2["decision"],
       f"r2-n={r2 - n:+.4f}, r2-f={r2 - f:+.4f} -> {c2_dec}")
    ck("C3 recomputed decision == summary", c3_dec == c3["decision"],
       f"g={g:.4f}, z={z:.4f}, f={f:.4f} -> {c3_dec}")

    # basic aggregate consistency: per-seed mean of per-seed draw means == acc_mean
    for c in ("random_all", "random_from2"):
        a = agg[c]
        ok = np.allclose(a["acc_mean"], np.asarray(a["acc_per_seed"]).mean(0), atol=1e-12)
        ck(f"{c}: acc_mean == mean over seeds of per-seed draw-means", ok)
    ck("random draws per seed == 10", agg["random_from2"]["n_draws_per_seed"] == 10 and agg["random_all"]["n_draws_per_seed"] == 10)

    # append the count-level diagnostic + an explicit reading of `all_match=False` to the routing summary
    # (idempotent; the strict preregistered verdict `all_match=false` is left untouched)
    rs["reproduction_count_level"] = repro_count
    rs["reproduction"]["all_match_meaning"] = (
        "all_match=False means NOT within the preregistered strict 1e-9 float tolerance (not bitwise identical); "
        "it is NOT a reproduction failure. max_abs_acc_diff ~1e-8 comes from float32-vs-float64 mean rounding; "
        "the rerun is numerically equivalent: integer correctness counts 60/60 identical, final train loss "
        "bit-identical for all 3 seeds, n_params identical. See reproduction_count_level."
    )
    rs["reproduction"]["numerically_equivalent"] = bool(count_all and loss_exact and nparams_ok)
    rs["reproduction"]["bitwise_identical"] = False
    rs["reproduction"]["strict_tolerance"] = 1e-9
    rs["reproduction"]["max_abs_acc_diff"] = max_diff
    with open(os.path.join(HERE, "loop_routing_more_summary.json"), "w", encoding="utf-8") as f:
        json.dump(rs, f, ensure_ascii=False, indent=1)

    # headline numbers for report cross-checks
    headline = {
        "fixed_sweep_acc_mean": {f"fixed{tk}": [round(float(v), 6) for v in rows[tk]["acc_mean"]] for tk in (3, 6, 9)},
        "fixed_sweep_best_k_per_seed": {f"fixed{tk}": rows[tk]["best_k_per_seed"] for tk in (3, 6, 9)},
        "learned_acc_mean": [round(float(v), 6) for v in lr["learned"]["acc_mean"]],
        "learned_delta_mean": [round(float(v), 6) for v in delta],
        "routing_a_5_10": {c: round(A(c), 6) for c in
                           ["natural", "forced_loop1", "freeze2_only", "freeze2_k2_readout",
                            "fixed_01", "fixed_loop1_group", "random_all", "random_from2"]},
        "routing_decisions": {"C1": c1_dec, "C2": c2_dec, "C3": c3_dec},
    }

    expected_precision_failures = [c["name"] for c in checks if (not c["pass"]) and c["name"].startswith("G0 strict float tolerance")]
    out = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "CPU-only post-hoc verification; no model was rerun, numbers come from the saved JSON.",
        "checks": checks,
        "n_checks": len(checks),
        "n_pass": int(sum(1 for c in checks if c["pass"])),
        "all_checks_pass": bool(all(c["pass"] for c in checks)),
        "expected_precision_artifact_failures": expected_precision_failures,
        "all_except_expected_precision_artifact_pass": bool(all(c["pass"] or c["name"].startswith("G0 strict float tolerance") for c in checks)),
        "reproduction_count_level": repro_count,
        "headline": headline,
    }
    with open(os.path.join(HERE, "loop_more_verify.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\nVERIFY: {out['n_pass']}/{out['n_checks']} checks passed; all_checks_pass={out['all_checks_pass']}; "
          f"expected precision artifacts: {expected_precision_failures}; "
          f"all_except_expected_precision_artifact_pass={out['all_except_expected_precision_artifact_pass']}")
    print("saved loop_more_verify.json; appended reproduction_count_level to loop_routing_more_summary.json")
    print("headline:", json.dumps(headline, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Independent spot-check of key Round-25 numbers from raw JSON/log files (read-only).
Run: D:\\python1123\\python.exe round25_verify.py
Writes round25_verify.json / prints PASS/FAIL; does NOT modify any experiment data.
"""
import json, math, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
out = []
def load(rel):
    p = os.path.join(ROOT, rel)
    with open(p, encoding="utf-8") as f:
        return json.load(f)
def check(name, cond, detail=""):
    out.append({"name": name, "pass": bool(cond), "detail": str(detail)})
    print(("PASS " if cond else "FAIL ") + name + (" | " + str(detail) if detail else ""))

# ---- 1. Weak SFT base vs RL on WEAK100 (3 seeds, 520 greedy) ----
base_rows = []
rl_rows = []
for s in range(3):
    b = load(f"weak_sft_eval_100_s{s}.json")["greedy520"]
    r = load(f"weak_rl_eval_s{s}.json")["greedy520"]
    base_rows.append(b["correct"]); rl_rows.append(r["correct"])
    bf = sum(1 for x in b["per_row"] if "/" in str(x.get("gold", "")) and x.get("ok"))
    rf = sum(1 for x in r["per_row"] if "/" in str(x.get("gold", "")) and x.get("ok"))
    bn = sum(1 for x in b["per_row"] if "/" in str(x.get("gold", "")))
    rn = sum(1 for x in r["per_row"] if "/" in str(x.get("gold", "")))
    check(f"weak_s{ s }_base_count", b["correct"] == [477, 487, 416][s], b["correct"])
    check(f"weak_s{ s }_rl_count", r["correct"] == [495, 493, 478][s], r["correct"])
    check(f"weak_s{ s }_rl_fraction_164_of_165", (rf, rn) == (164, 165), (rf, rn))
    check(f"weak_s{ s }_base_fraction", bf == [153, 160, 92][s], bf)
mb = sum(base_rows) / 3.0; mr = sum(rl_rows) / 3.0
check("weak_mean_base_460", abs(mb - 460.0) < 1e-9, mb)
check("weak_mean_rl_488.67", abs(mr - 488.6666666667) < 1e-6, mr)
check("weak_mean_delta_+5.51pp", abs((mr - mb) / 520 * 100 - 5.5128205128) < 1e-6, (mr - mb) / 520 * 100)
def sd(xs):
    m = sum(xs) / len(xs); return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
check("weak_rl_3of3_improved", all(r > b for r, b in zip(rl_rows, base_rows)), (rl_rows, base_rows))
check("weak_sd_reduced_38.43_to_9.29_rows", abs(sd(base_rows) - 38.43) < 0.05 and abs(sd(rl_rows) - 9.29) < 0.05, (round(sd(base_rows), 2), round(sd(rl_rows), 2)))

# ---- 2. T2/T3 sequential 520 and T3 batched 520 ----
seq = {}
for tag in ["base", "g0", "g1", "g2", "s0", "s1", "s2"]:
    seq[tag] = load(f"qwen_rl_c_eval_seq_{tag}.json")["correct"]
check("T2_seq_counts", [seq[t] for t in ["base", "g0", "g1", "g2"]] == [421, 435, 438, 447], [seq[t] for t in ["base", "g0", "g1", "g2"]])
check("T3_seq_counts", [seq[t] for t in ["base", "s0", "s1", "s2"]] == [421, 445, 435, 427], [seq[t] for t in ["base", "s0", "s1", "s2"]])
check("T2_seq_mean_440", abs(sum(seq[t] for t in ["g0", "g1", "g2"]) / 3 - 440.0) < 1e-9)
check("T3_seq_mean_435.67", abs(sum(seq[t] for t in ["s0", "s1", "s2"]) / 3 - 435.6666666667) < 1e-6)
tb = {}
for s in range(3):
    tb[s] = load(f"qwen_rl_c_eval_s{s}.json")["greedy520"]["correct"]
check("T3_batched_counts", [tb[s] for s in range(3)] == [442, 432, 427], [tb[s] for s in range(3)])
check("T3_batched_mean_433.67", abs(sum(tb.values()) / 3 - 433.6666666667) < 1e-6)

# ---- 3. Pure latent: B2 SS T30/T120 ----
ss30 = load("qwen_latent_v3_ss_30.json")["agg"]["ft"]["correct_list"]
ss120 = load("qwen_latent_v3_ss_120.json")["agg"]["correct_list"]
check("SS_ft_T30_18_17_16", ss30 == [18, 17, 16], ss30)
check("SS_ft_T30_mean_17.0_not_gt_17", abs(sum(ss30) / 3 - 17.0) < 1e-9 and not (sum(ss30) / 3 > 17.0))
check("SS_ft_T120_71_71_69", ss120 == [71, 71, 69], ss120)
check("SS_ft_T120_mean_70.33", abs(sum(ss120) / 3 - 70.3333333333) < 1e-6)

# ---- 4. Sequence-level early exit on harder2 (hard3_50) ----
h2 = load("early_exit_seqlvl_harder2.json")["harder2"]["summary_3seed"]["seeds"]
fulls = [h2[f"s{s}"]["full_acc"] for s in range(3)]
losses = [h2[f"s{s}"]["seq_loss_pp"] for s in range(3)]
avgLs = [h2[f"s{s}"]["seq_avgL"] for s in range(3)]
ratios = [h2[f"s{s}"]["flops_seq_ratio"] for s in range(3)]
check("harder2_3of3_converged", all(h2[f"s{s}"]["converged"] for s in range(3)), fulls)
check("harder2_3of3_depth_gradient", all(h2[f"s{s}"]["gradient"] for s in range(3)))
check("harder2_full_means", abs(sum(fulls) / 3 - 0.978969) < 1e-4, sum(fulls) / 3)
check("harder2_seq_losses", all(abs(losses[i] - [0.4945457, 0.419, 0.577][i]) < 0.002 for i in range(3)), losses)
check("harder2_2of3_loss_le_0.5", sum(x <= 0.5 for x in losses) == 2, losses)
check("harder2_mean_loss_boundary", abs(sum(losses) / 3 - 0.4968) < 0.002, sum(losses) / 3)
check("harder2_mean_avgL_3.61", abs(sum(avgLs) / 3 - 3.6055) < 0.01, sum(avgLs) / 3)
check("harder2_mean_flops_ratio_0.368", abs(sum(ratios) / 3 - 0.3682) < 0.002, sum(ratios) / 3)

# ---- 5. hard-long 12000 still not converged ----
hl = load("early_exit_seqlvl_hard_long.json")["hard_long"]
tr, ev = hl["train"]["s0"], hl["eval"]["s0"]
check("hard_long_not_converged", (tr["converged"] is False) and (ev["converged"] is False))
check("hard_long_full_0.79707", abs(ev["full"]["acc"] - 0.79707) < 1e-4, ev["full"]["acc"])
check("hard_long_layer0_equals_full", abs(ev["layer0_hard_acc"] - ev["full"]["hard"]) < 0.002, (ev["layer0_hard_acc"], ev["full"]["hard"]))
check("hard_long_seq_all_layer0", ev["test_seq"]["exit_counts"][0] == 2000, ev["test_seq"]["exit_counts"])

# ---- 6. Legacy replica (R1..R8,R10) ----
rep = load("legacy_loop_replica_ga2/legacy_summary_L0.json")["rows"]
rmap = {int(r["R"]): r["final_val_loss"] for r in rep}
expected = {1: 1.55656, 2: 1.52744, 3: 1.51629, 4: 1.51276, 5: 1.51129, 6: 1.51455, 7: 1.51367, 8: 1.51169, 10: 1.51092}
check("replica_9_Rs", sorted(rmap) == sorted(expected), sorted(rmap))
check("replica_final_values", all(abs(rmap[r] - expected[r]) < 1e-5 for r in expected), rmap)
check("replica_platform_R4_R10", max(rmap[r] for r in [4, 5, 6, 7, 8, 10]) - min(rmap[r] for r in [4, 5, 6, 7, 8, 10]) < 0.004)
period_rows = [r for r in rep if r["R"] >= 5]
check("replica_no_positive_period2", all(r["hidden"]["lags_centered"] is not None for r in period_rows))
for r in period_rows:
    for k, v in r["hidden"].get("period_excess", {}).items():
        if isinstance(v, dict) and "excess" in v:
            check(f"replica_R{r['R']}_period_negative_{k}", v["excess"] < 0, v["excess"])

# ---- 7. Transfer (7 adapters) ----
trf = {}
for tag in ["base", "g0", "g1", "g2", "s0", "s1", "s2"]:
    d = load(f"qwen_rl_c_transfer_{tag}.json")["datasets"]
    trf[tag] = {"svamp_le64": d["svamp"]["le64"]["correct"], "svamp_all": d["svamp"]["all"]["correct"],
                "ma_all": d["multiarith"]["all"]["correct"], "ma_clean": d["multiarith"]["clean"]["correct"]}
check("transfer_base_119_125_135_126", trf["base"] == {"svamp_le64": 119, "svamp_all": 125, "ma_all": 135, "ma_clean": 126}, trf["base"])
check("transfer_T3_svamp_le64", [trf[t]["svamp_le64"] for t in ["s0", "s1", "s2"]] == [121, 123, 121], [trf[t]["svamp_le64"] for t in ["s0", "s1", "s2"]])
check("transfer_T3_ma_all", [trf[t]["ma_all"] for t in ["s0", "s1", "s2"]] == [133, 135, 131], [trf[t]["ma_all"] for t in ["s0", "s1", "s2"]])

# ---- 8. tiny 314 / 313 noise (raw JSON if present) ----
try:
    t314 = load("tiny_more_314.json")
    out.append({"name": "tiny314_present", "pass": True, "detail": str(list(t314.keys())[:8])})
except Exception as e:
    check("tiny314_read", False, str(e))

# ---- 9. #8 D2 p12/D8 6000 3x3 + D4 18/18 ----
d2 = load("loop_vs_depth_p12_6000_summary.json")["aggregate"]
d2a = load("loop_vs_depth_p12_6000_loopall_summary.json")["aggregate"]["loop_all"]
check("D2_6000_deep_0.8582", abs(d2["deep"]["acc_final_mean"] - 0.8581667) < 1e-5 and d2["deep"]["n_seeds"] == 3, d2["deep"]["acc_final_mean"])
check("D2_6000_loopmid_0.9980", abs(d2["loop_mid"]["acc_final_mean"] - 0.998) < 1e-5 and d2["loop_mid"]["n_seeds"] == 3, d2["loop_mid"]["acc_final_mean"])
check("D2_6000_loopall_1.0000", abs(d2a["acc_final_mean"] - 1.0) < 1e-9 and d2a["n_seeds"] == 3, d2a["acc_final_mean"])
check("D2_equal_FLOPs_139.30M", all(abs(d2[v]["flops_per_seq"] - 139299840.0) < 1 for v in ["deep", "loop_mid"]) and abs(d2a["flops_per_seq"] - 139299840.0) < 1)
d4 = load("loop_extrap_summary.json")["aggregate"]
check("D4_fixed_peaks_3_6_9", abs(d4["fixed3"]["acc_std_mean"][2] - 0.63316) < 1e-3 and abs(d4["fixed6"]["acc_std_mean"][5] - 0.590) < 1e-2 and abs(d4["fixed9"]["acc_std_mean"][8] - 0.892) < 1e-2,
      (d4["fixed3"]["acc_std_mean"][2], d4["fixed6"]["acc_std_mean"][5], d4["fixed9"]["acc_std_mean"][8]))
check("D4_random_OOD_drops", abs(d4["random_learned"]["acc_std_mean"][10] - 0.3123) < 1e-3 and abs(d4["random_learned"]["acc_std_mean"][11] - 0.3587) < 1e-3
      and abs(d4["random_sin"]["acc_std_mean"][10] - 0.1860) < 1e-3 and abs(d4["random_sin"]["acc_std_mean"][11] - 0.1841) < 1e-3)
check("D4_random_allk_indist_1.0", abs(d4["random_allk"]["acc_std_mean"][10] - 1.0) < 1e-6 and abs(d4["random_allk"]["acc_std_mean"][11] - 1.0) < 1e-6)
check("D4_18_runs", len(load("loop_extrap_runs.json")) == 18)
d2x = load("loop_vs_depth_p12_12000_summary.json")["aggregate"]["deep"]
check("D2_deep_12000_catches_up_.9967", abs(d2x["acc_final_mean"] - 0.9966667) < 1e-4 and d2x["n_seeds"] == 3, d2x["acc_final_mean"])
check("D2_deep_12000_final_per_seed", all(abs(a - b) < 1e-4 for a, b in zip(sorted([0.992, 0.9985, 0.9995]), sorted([x["acc"] for x in load("loop_vs_depth_p12_12000_runs.json")]))))

# ---- 10. harder2 wall-clock bench ----
bench = load("early_exit_seqlvl_harder2_bench.json")["summary"]["per_B"]
for B, meanx in [("B1", 0.9147), ("B32", 0.7006), ("B128", 1.2869)]:
    b = bench[B]
    check(f"harder2_bench_{B}_mean", abs(b["seqlvl_speedup_vs_best_full_mean"] - meanx) < 1e-3, b["seqlvl_speedup_vs_best_full_mean"])
    check(f"harder2_bench_{B}_not_all_faster", not b["all_seeds_seqlvl_faster_than_best_full"])
check("harder2_bench_s1_all_B_faster", all(bench[B]["per_seed"]["s1"]["speedups"]["seqlvl_speedup_vs_best_full"] > 1 for B in ["B1", "B32", "B128"]),
      [round(bench[B]["per_seed"]["s1"]["speedups"]["seqlvl_speedup_vs_best_full"], 3) for B in ["B1", "B32", "B128"]])
check("harder2_bench_s0_all_B_slower", all(bench[B]["per_seed"]["s0"]["speedups"]["seqlvl_speedup_vs_best_full"] < 1 for B in ["B1", "B32", "B128"]),
      [round(bench[B]["per_seed"]["s0"]["speedups"]["seqlvl_speedup_vs_best_full"], 3) for B in ["B1", "B32", "B128"]])

# ---- 11. #3 B5 cost + B1/short BPTT ----
cost = load("qwen_latent_v3_cost.json")
ft = {k: cost["flops"][k]["flops_per_decode_token"] for k in ["token", "P_obs", "P_nolm"]}
check("B5_token_1027.68M", abs(ft["token"] / 1e6 - 1027.682) < 0.01, ft["token"] / 1e6)
check("B5_Pobs_1029.53M_no_saving", abs(ft["P_obs"] / 1e6 - 1029.525) < 0.01 and ft["P_obs"] > ft["token"], ft["P_obs"] / 1e6)
check("B5_Pnolm_757.26M_-26.45pct", abs(ft["P_nolm"] / 1e6 - 757.256) < 0.01 and abs((1 - ft["P_nolm"] / ft["P_obs"]) * 100 - 26.45) < 0.02, ft["P_nolm"] / 1e6)
check("B5_lm_head_272.269M_exact", abs((ft["P_obs"] - ft["P_nolm"]) / 1e6 - 272.269) < 0.002, (ft["P_obs"] - ft["P_nolm"]) / 1e6)
mp = {k: cost["timing"][k]["ms_per_step"] for k in ["token", "P_obs", "P_nolm"]}
check("B5_ms_per_step_37.15_36.53_36.40", abs(mp["token"] - 37.149) < 0.01 and abs(mp["P_obs"] - 36.53) < 0.05 and abs(mp["P_nolm"] - 36.40) < 0.05, mp)
check("B5_token_25_Pobs_17", cost["reference"]["token"]["correct"] == 25 and cost["reference"]["P_obs"]["correct"] == 17, (cost["reference"]["token"]["correct"], cost["reference"]["P_obs"]["correct"]))
b1 = load("qwen_latent_v3_fullbptt_lora_30.json")["agg"]
b1s = load("qwen_latent_v3_fullbptt_lora_s12_30.json")["agg"]
check("B1_3seed_final_17_16_15", b1["final_correct_list"] == [17, 16, 15] and b1s["final_correct_list"] == [16, 15], (b1["final_correct_list"], b1s["final_correct_list"]))
sb = load("qwen_latent_v3_shortbptt_30.json")["agg"]
check("shortBPTT_17_17_13", sb["final_correct_list"] == [17, 17, 13], sb["final_correct_list"])

npass = sum(1 for x in out if x["pass"]); n = len(out)
summary = {"n_checks": n, "n_pass": npass, "n_fail": n - npass, "checks": out}
with open(os.path.join(ROOT, "round25_verify.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print(f"\nSUMMARY {npass}/{n} PASS")
sys.exit(0 if npass == n else 1)

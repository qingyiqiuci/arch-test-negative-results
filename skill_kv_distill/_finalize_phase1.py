"""Finalize Phase-1 summary from already-written runs.json (no GPU, no retraining).

The 22:37:38 formal run completed training + all evals + merge checks and saved every seed incrementally, but
crashed in the summary aggregation on a NameError in the Wilson-CI comprehension (line: `runs["seeds"][str(s)]`
without a `for s in seeds`). This script only recomputes the aggregate summary from the per-seed records already
in skill_kv_distill_runs.json; it does not change any per-example prediction, training result, config or criterion.
"""
import json, os, sys, time
sys.path.insert(0, r'E:\file\ai\survive\skill_kv_distill')
import skill_kv_distill as M

OUT = M.OUT
runs = json.load(open(M.RUNS_JSON, encoding='utf-8'))
seeds = sorted(int(x) for x in runs['seeds'].keys())
assert seeds == [0, 1, 2], seeds
for s in seeds:
    r = runs['seeds'][str(s)]
    assert 'SFT' in r and 'KL' in r and 'derived' in r and 'base' in r and 'teacher' in r
print('loaded seeds', seeds, 'runs mtime', time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(M.RUNS_JSON))))

# rebuild merge check lists from per-seed stored checks
merge_checks, merge_functional_checks = [], []
for s in seeds:
    for g in ('KL', 'SFT'):
        mg = runs['seeds'][str(s)][g]['merged']
        merge_checks.append(mg['check_raw'])
        merge_functional_checks.append(mg['check_functional'])

def ms(vals):
    vals = [float(v) for v in vals]
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
    return {"mean": round(m, 6), "sd": round(sd, 6), "values": vals, "n": len(vals)}

agg = {}
for key in ("base_test", "teacher_test", "teacher_minus_base_pp", "base_ood", "teacher_ood",
            "SFT_test", "KL_test", "SFT_recovery", "KL_recovery", "SFT_minus_base_pp", "KL_minus_base_pp",
            "SFT_ood", "KL_ood", "SFT_ood_drop_pp", "KL_ood_drop_pp",
            "SFT_ood_minus_base_pp", "KL_ood_minus_base_pp", "test_minus_SFT_pp", "ood_drop_KL_minus_SFT_pp"):
    agg[key] = ms([runs["seeds"][str(s)]["derived"][key] for s in seeds])
agg["KL_above_base_count"] = sum(int(runs["seeds"][str(s)]["derived"]["KL_test"] > runs["seeds"][str(s)]["derived"]["base_test"]) for s in seeds)
agg["KL_recovery_ge_0.5_count"] = sum(int(runs["seeds"][str(s)]["derived"]["KL_recovery"] >= 0.5) for s in seeds)
agg["KL_gt_SFT_count"] = sum(int(runs["seeds"][str(s)]["derived"]["KL_test"] > runs["seeds"][str(s)]["derived"]["SFT_test"]) for s in seeds)
h1 = bool(agg["KL_above_base_count"] == 3 and agg["KL_recovery"]["mean"] >= 0.5)
h2a_strict = bool(agg["KL_gt_SFT_count"] == 3)
h2a_lax = bool(agg["test_minus_SFT_pp"]["mean"] >= 2.0 and agg["KL_gt_SFT_count"] >= 2)
h2b = bool(agg["KL_recovery"]["mean"] >= 0.5 and agg["ood_drop_KL_minus_SFT_pp"]["mean"] <= -2.0)
agg["verdicts_prereg"] = {"H1": h1, "H2a_strict": h2a_strict, "H2a_lax": h2a_lax, "H2b": h2b, "H2": bool(h2a_strict or h2a_lax or h2b),
                          "note": "computed for convenience; auditor/lead verify independently; H3 by timer. H1/H2 primary = LoRA adapter eval (per lead)."}
mkl = [runs["seeds"][str(s)]["KL"]["merged"]["test"]["acc"] for s in seeds]
msft = [runs["seeds"][str(s)]["SFT"]["merged"]["test"]["acc"] for s in seeds]
mb = [runs["seeds"][str(s)]["base"]["test"]["acc"] for s in seeds]
mt = [runs["seeds"][str(s)]["teacher"]["test"]["acc"] for s in seeds]
mrec = [(a - b) / max(1e-9, c - b) for a, b, c in zip(mkl, mb, mt)]
agg["verdicts_merged_primary"] = {
    "KL_merged_test": mkl, "SFT_merged_test": msft, "KL_merged_recovery": [round(x, 4) for x in mrec],
    "H1": bool(all(a > b for a, b in zip(mkl, mb)) and sum(mrec) / len(mrec) >= 0.5),
    "H2a_strict": bool(all(a > b for a, b in zip(mkl, msft))),
    "H2b": bool(sum(mrec) / len(mrec) >= 0.5 and agg["ood_drop_KL_minus_SFT_pp"]["mean"] <= -2.0),
    "note": "sensitivity only; H2b OOD uses LoRA SFT/KL (merged OOD not evaluated)"}
agg["mean_total_train_seconds_SFT"] = ms([runs["seeds"][str(s)]["SFT"]["train"]["train_seconds"] for s in seeds])
agg["mean_total_train_seconds_KL"] = ms([runs["seeds"][str(s)]["KL"]["train"]["train_seconds"] for s in seeds])
agg["peak_alloc_MiB_max"] = max(max(runs["seeds"][str(s)][g]["train"]["peak_alloc_MiB"] for g in ("SFT", "KL")) for s in seeds)
agg["all_merge_checks_pass"] = all(c["pass"] for c in merge_checks)
agg["all_merge_functional_pass"] = all(c["pass"] for c in merge_functional_checks)
agg["merged_pred_agreement_test"] = ms([c["prediction_agreement_test"] for c in merge_functional_checks])
agg["merged_greedy_token_ids_agree"] = [c["greedy_token_ids_agree"] for c in merge_functional_checks]
agg["merged_last_token_top1_agree"] = [c["last_token_top1_agreement"] for c in merge_functional_checks]
agg["all_no_nan"] = all(not runs["seeds"][str(s)][g]["train"]["nan_or_inf"] for s in seeds for g in ("SFT", "KL"))
for g in ("SFT", "KL"):
    agg["merged_%s_test" % g] = ms([runs["seeds"][str(s)][g]["merged"]["test"]["acc"] for s in seeds])
agg["merged_ood_evaluated"] = False
agg["merge_check_definitions"] = {
    "raw": "merge_check_for: last-64-positions logits vs LoRA, max_abs<=0.15 & argmax 100% (prereg §3.1 tolerance; kept AS-IS; fails due to bf16 rounding of stored W_eff vs bf16 LoRA path)",
    "functional": "merge_functional_for: on first 16 fixed test prompts: last-token top-1 100%, greedy token ids 100% identical, extracted pred/correct 100% identical; also whole-test prediction agreement_info",
    "note": "merge formula verified in weight space: merged target weights == bf16(fp32(W)+2*B@A), 168/168 targets (auditor/timer independent); bf16 forward rounding causes raw 0.15-threshold fail. H1/H2 primary eval uses LoRA adapter; H3 bench uses merged weights."}
agg["Wilson95_CI"] = {g: {sp: [M.wilson_ci(runs["seeds"][str(s)][g][sp]["n_correct"], runs["seeds"][str(s)][g][sp]["n_total"]) for s in seeds] for sp in ("test", "ood")} for g in ("SFT", "KL")}
agg["Wilson95_CI"]["Base"] = {sp: [M.wilson_ci(runs["seeds"][str(s)]["base"][sp]["n_correct"], runs["seeds"][str(s)]["base"][sp]["n_total"]) for s in seeds] for sp in ("test", "ood")}
agg["Wilson95_CI"]["Teacher"] = {sp: [M.wilson_ci(runs["seeds"][str(s)]["teacher"][sp]["n_correct"], runs["seeds"][str(s)]["teacher"][sp]["n_total"]) for s in seeds] for sp in ("test", "ood")}

runs["summary"] = agg
runs["merge_checks"] = merge_checks
runs["merge_functional_checks"] = merge_functional_checks
runs["meta"]["finished"] = M.C.now_str()
runs["meta"]["ood_protocol"] = "OOD(SVAMP, n=300) evaluated with OOD task's own base prompt (math SYSTEM_PROMPT), NO Skill KV, max_new_tokens=256, eval batch=128 (engineering only), same numeric extractor for Base/Teacher/SFT/KL; Base OOD evaluated once, Teacher OOD == Base OOD (same base weights, no Skill) copied; SFT/KL LoRA OOD evaluated per seed; merged models NOT evaluated on full OOD."
runs["meta"]["base_teacher_test_reuse"] = "Base/Teacher test predictions reused from probe selected attempt 8 per_example (deterministic; same frozen config/prompt); see each block 'reused' flag."
runs["meta"]["budget"] = "SFT_hard and SelfDistill_KL: 240 steps x bs 8 (warmup 20, cosine, lr 3e-4, AdamW, clip 1.0, wd 0, LoRA r32 alpha64); identical init(seed)/data-order/rollouts/steps; only loss differs (hard CE vs forward KL)."
runs["meta"]["merge_primary_note"] = "H1/H2 primary numbers = LoRA adapter eval (derived); merged-weight eval reported as merged_* in runs and summary; raw 0.15 merge check kept with pass=False; functional equivalence check reported."
runs["meta"]["final_log"] = "skill_kv_distill_final.log"
runs["meta"]["finalize_note"] = "22:37:38 formal run completed training+evals+merges and saved every seed; summary aggregation crashed on a Wilson-CI comprehension NameError; this finalize step recomputed ONLY the aggregate summary from the stored per-seed records (no retraining, no eval, no criterion change)."
M.write_json(M.RUNS_JSON, runs)

llog = lambda m: M.log_line(m, M.FINAL_LOG)
llog('=' * 100)
llog("[phase1] SUMMARY over seeds %s (finalized %s from complete per-seed records):" % (seeds, M.C.now_str()))
for key in ("base_test", "teacher_test", "teacher_minus_base_pp", "SFT_test", "KL_test", "SFT_recovery", "KL_recovery",
            "SFT_minus_base_pp", "KL_minus_base_pp", "base_ood", "teacher_ood", "SFT_ood", "KL_ood",
            "SFT_ood_drop_pp", "KL_ood_drop_pp", "test_minus_SFT_pp", "ood_drop_KL_minus_SFT_pp",
            "merged_SFT_test", "merged_KL_test"):
    llog("  %-26s mean=%.4f sd=%.4f values=%s" % (key, agg[key]["mean"], agg[key]["sd"], agg[key]["values"]))
llog("[phase1] verdicts(computed, LoRA primary): %s" % agg["verdicts_prereg"])
llog("[phase1] verdicts_merged_primary: %s" % agg["verdicts_merged_primary"])
llog("[phase1] peak_alloc_MiB_max=%.1f all_merge_raw_pass=%s all_merge_functional_pass=%s all_no_nan=%s" % (
    agg["peak_alloc_MiB_max"], agg["all_merge_checks_pass"], agg["all_merge_functional_pass"], agg["all_no_nan"]))
llog("[phase1] merge greedy ids: %s | pred agreement whole test: %s" % (agg["merged_greedy_token_ids_agree"], agg["merged_pred_agreement_test"]["values"]))
llog("[phase1] ALL DONE %s" % M.C.now_str())
print('WROTE', M.RUNS_JSON, 'summary keys', len(agg))
print('H1', agg['verdicts_prereg']['H1'], 'H2a', agg['verdicts_prereg']['H2a_strict'], 'H2b', agg['verdicts_prereg']['H2b'], 'H2', agg['verdicts_prereg']['H2'])
print('mean recovery KL', agg['KL_recovery']['mean'], 'SFT', agg['SFT_recovery']['mean'], 'mean KL-SFT pp', agg['test_minus_SFT_pp']['mean'], 'mean ood margin', agg['ood_drop_KL_minus_SFT_pp']['mean'])
print('functional pass', agg['all_merge_functional_pass'], 'raw pass', agg['all_merge_checks_pass'], 'agree', agg['merged_pred_agreement_test']['values'])

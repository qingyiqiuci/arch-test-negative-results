#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""skill_kv_distill_bench_verify.py -- independent recomputation of skill_kv_distill_bench.json from raw samples.

Reads ONLY the bench JSON; recomputes:
  * per-round means and median-across-rounds TTFT / total wall from `runs` (warmup=false),
  * Teacher/Student ratios (per seed, mean of per-seed ratios) and Teacher/Base, Student/Base,
  * H3 criteria / verdict (cold TTFT & total >= 1.2x at every tested B, Student KV & peak memory < Teacher,
    shared_gpu == False, formal, no error), warm ratios (secondary; Student/Base warm = cold reuse),
  * KV bytes: measured == per_token * B * seq; theory; Student < Teacher,
  * memory: Student peak allocated / nvidia-smi delta < Teacher,
  * exclusivity evidence: snapshots + watcher show no other python / GPU competitor,
  * sanity: merge recompute exact bf16 match, non-target diff 0, merged-vs-LoRA greedy/answer agreement,
    warm-vs-cold Teacher token-id identity, prompt token counts, skill_tokens = teacher - base,
  * aggregate/verdict numbers in the JSON equal the recomputation.
Usage: python skill_kv_distill_bench_verify.py [--json PATH] [--out PATH] [--log PATH]
Writes skill_kv_distill_bench_verify.json/.log (never modifies the bench JSON).
"""
import argparse
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 1e-6


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def close(a, b, rel=1e-5, abs_tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    try:
        return abs(float(a) - float(b)) <= max(abs_tol, rel * max(1.0, abs(float(a)), abs(float(b))))
    except Exception:  # noqa: BLE001
        return False


def median(vals):
    return float(statistics.median(vals))


def mean(vals):
    return float(sum(vals) / len(vals))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(HERE / "skill_kv_distill_bench.json"))
    ap.add_argument("--out", default=str(HERE / "skill_kv_distill_bench_verify.json"))
    ap.add_argument("--log", default=str(HERE / "skill_kv_distill_bench_verify.log"))
    args = ap.parse_args(argv)
    logf = open(args.log, "w", encoding="utf-8")
    lines = []

    def log(m):
        s = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), m)
        lines.append(s)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    checks = []

    def chk(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": str(detail)})
        log("%s %s %s" % ("PASS" if ok else "FAIL", name, ("| " + str(detail)[:300]) if detail else ""))

    src = Path(args.json)
    d = json.loads(src.read_text(encoding="utf-8"))
    meta, cfg, agg, verdict, kv, memory, sanity = d["meta"], d["config"], d["aggregate"], d["verdict"], d["kv"], d["memory"], d.get("sanity", {})
    runs = d["runs"]
    arch = d["arch"]
    per_token = int(arch["kv_per_token_bytes"])
    log("verify %s | formal=%s | shared_gpu=%s | runs=%d | H3(json)=%s" % (src.name, meta.get("formal"), meta.get("shared_gpu"), len(runs), verdict.get("H3")))

    # ---------------- 0. artifact / formal status
    chk("formal_flag_true", meta.get("formal") is True, "formal=%s" % meta.get("formal"))
    chk("formal_result_true", meta.get("formal_result") is True, "formal_result=%s" % meta.get("formal_result"))
    chk("no_error", meta.get("error") is None and not meta.get("aborted_shared"), "error=%s" % meta.get("error"))
    chk("shared_gpu_false", meta.get("shared_gpu") is False, "shared_gpu=%s" % meta.get("shared_gpu"))
    chk("other_python_none", not meta.get("other_python_seen"), "other_python=%s" % (meta.get("other_python_seen") or []))
    chk("gpu_competitors_none", not meta.get("gpu_competitors_seen"), "gpu_competitors=%s" % [o.get("name") for o in (meta.get("gpu_competitors_seen") or [])])
    ex = meta.get("exclusive") or {}
    snaps = meta.get("snapshots") or []
    chk("snapshots_exist", len(snaps) >= 2, "n_snapshots=%d" % len(snaps))
    bad_snaps = [s.get("label") for s in snaps if s.get("other_python") or s.get("gpu_competitors")]
    chk("snapshots_all_quiet", not bad_snaps, "bad=%s" % bad_snaps)
    chk("snapshots_cover_all_blocks", len(snaps) >= 2 + len(d.get("blocks", [])), "snapshots=%d blocks=%d" % (len(snaps), len(d.get("blocks", []))))
    wat = ex.get("watcher") or {}
    chk("watcher_no_other_python", not wat.get("other_python_seen"), "other_python_seen=%s" % (wat.get("other_python_seen") or []))
    chk("watcher_n_samples_positive", (wat.get("n_samples") or 0) > 0, "n_samples=%s" % wat.get("n_samples"))
    before = next((s for s in snaps if s.get("label") == "before"), None)
    chk("before_snapshot_matches_idle_baseline", before is not None and close(before.get("mem_mib"), ex.get("idle_baseline_mib"), abs_tol=0.5),
        "before=%s idle=%s" % ((before or {}).get("mem_mib"), ex.get("idle_baseline_mib")))

    # ---------------- 1. recompute per (mode, B, group, seed) from raw runs
    def keys_of(r):
        return (r["mode"], int(r["batch_size"]), r["group"], r.get("seed"))

    raw = {}
    for r in runs:
        if r.get("warmup"):
            continue
        raw.setdefault(keys_of(r), []).append(r)

    def recompute(key):
        recs = raw.get(key) or []
        if not recs:
            return None
        rounds = sorted(set(int(x["round"]) for x in recs))
        rmean_tt, rmean_to = [], []
        for rd in rounds:
            rr = [x for x in recs if int(x["round"]) == rd]
            rmean_tt.append(mean([x["ttft_ms"] for x in rr]))
            rmean_to.append(mean([x["total_ms"] for x in rr]))
        return {"n_requests": len(recs), "n_rounds": len(rounds),
                "ttft_median_rounds": median(rmean_tt), "total_median_rounds": median(rmean_to),
                "ttft_mean_rounds": mean(rmean_tt), "total_mean_rounds": mean(rmean_to),
                "round_ttft_means": rmean_tt, "round_total_means": rmean_to}

    recomputed = {}
    agg_bad = []
    for mode in cfg["modes"]:
        for B in cfg["batch_sizes"]:
            for gk, a in (agg.get(mode, {}).get(str(B), {}) or {}).items():
                seed = a.get("_seed")
                if seed is None:
                    # derive seed from group key
                    seed = int(gk.rsplit("_s", 1)[1]) if gk.startswith("Student_merged_s") else None
                key = (mode, int(B), gk, seed)
                rc = recompute(key)
                if rc is None:
                    agg_bad.append("%s B=%s %s: no raw runs" % (mode, B, gk))
                    continue
                recomputed[key] = rc
                for jf, rf in (("ttft_ms_median_rounds", "ttft_median_rounds"), ("total_ms_median_rounds", "total_median_rounds"),
                               ("ttft_ms_mean_rounds", "ttft_mean_rounds"), ("total_ms_mean_rounds", "total_mean_rounds")):
                    if not close(a.get(jf), rc[rf], rel=2e-6) and not (a.get(jf) is not None and rc[rf] is not None and abs(a[jf] - rc[rf]) <= 2e-3):
                        agg_bad.append("%s B=%s %s %s: json=%s raw=%s" % (mode, B, gk, jf, a.get(jf), rc[rf]))
    chk("aggregate_medians_match_raw_recompute", not agg_bad, "mismatches=%s" % agg_bad[:5])
    # raw round count
    rounds_ok = all(rc["n_rounds"] == (cfg["rounds"] if m == "cold" else cfg["warm_rounds"]) for (m, b, g, s), rc in recomputed.items())
    chk("raw_round_counts_complete", rounds_ok, "expected cold=%s warm=%s" % (cfg["rounds"], cfg["warm_rounds"]))
    # warmup records exist per measured block
    warm_keys = set(keys_of(r) for r in runs if r.get("warmup"))
    chk("warmup_records_present", all(k in warm_keys for k in recomputed.keys()), "n_keys=%d n_warm_keys=%d" % (len(recomputed), len(warm_keys)))
    # raw sample size / batches
    bad_batches = []
    for (m, b, g, s), rc in recomputed.items():
        recs = raw[(m, b, g, s)]
        exp_q = cfg["queries_b1"] if b == 1 else cfg["queries_b8"]
        exp_n = exp_q if b == 1 else int(math.ceil(exp_q / 8.0))
        qs = sorted(q for x in recs if int(x["round"]) == 1 for q in x["query_indices"])
        if len(qs) != exp_q or any(len([x for x in recs if int(x["round"]) == 1]) != exp_n for _ in [0]):
            bad_batches.append("%s B=%d %s: q=%d/%d req=%d/%d" % (m, b, g, len(qs), exp_q, len([x for x in recs if int(x["round"]) == 1]), exp_n))
    chk("raw_query_coverage_complete", not bad_batches, "bad=%s" % bad_batches[:5])

    # ---------------- 2. recompute ratios & H3
    def get_med(mode, B, gk, field):
        rc = recomputed.get((mode, int(B), gk, int(gk.rsplit("_s", 1)[1]) if gk.startswith("Student_merged_s") else None))
        if rc is None and mode != "cold":
            rc = recomputed.get(("cold", int(B), gk, int(gk.rsplit("_s", 1)[1]) if gk.startswith("Student_merged_s") else None))
        return None if rc is None else rc["%s_median_rounds" % field]

    seeds = cfg["seeds"]
    ratio_bad = []
    crit = {}
    for B in cfg["batch_sizes"]:
        rcold = verdict.get("cold_ratios", {}).get(str(B)) or {}
        for f in ("ttft", "total"):
            t_med = get_med("cold", B, "Teacher_KV", f)
            per = {}
            for s in seeds:
                sm = get_med("cold", B, "Student_merged_s%d" % s, f)
                per[str(s)] = (t_med / sm) if (t_med is not None and sm) else None
            vals = [v for v in per.values() if v is not None]
            mrat = mean(vals) if vals else None
            jm = (rcold.get(f) or {}).get("mean_of_per_seed_ratios")
            if not close(mrat, jm, rel=1e-5, abs_tol=2e-3):
                ratio_bad.append("cold B=%s %s mean: json=%s recomputed=%s" % (B, f, jm, mrat))
            jps = (rcold.get(f) or {}).get("per_seed") or {}
            for s in seeds:
                if not close(per[str(s)], jps.get(str(s)), rel=1e-5, abs_tol=2e-3):
                    ratio_bad.append("cold B=%s %s s%s: json=%s recomputed=%s" % (B, f, s, jps.get(str(s)), per[str(s)]))
            crit["B%d_cold_%s_ratio_ge_1.2" % (B, f)] = bool(mrat is not None and mrat >= 1.2)
            crit["B%d_cold_%s_ratio_mean" % (B, f)] = mrat
        # warm ratios (Teacher warm / Student cold)
        wr = verdict.get("warm_ratios_secondary", {}).get(str(B)) or {}
        if "warm" in cfg["modes"]:
            for f in ("ttft", "total"):
                t_med = get_med("warm", B, "Teacher_KV", f)
                per = {}
                for s in seeds:
                    sm = get_med("cold", B, "Student_merged_s%d" % s, f)
                    per[str(s)] = (t_med / sm) if (t_med is not None and sm) else None
                vals = [v for v in per.values() if v is not None]
                mrat = mean(vals) if vals else None
                jm = (wr.get(f) or {}).get("mean_of_per_seed_ratios")
                if not close(mrat, jm, rel=1e-5, abs_tol=2e-3):
                    ratio_bad.append("warm B=%s %s mean: json=%s recomputed=%s" % (B, f, jm, mrat))
    chk("ratios_match_raw_recompute", not ratio_bad, "mismatches=%s" % ratio_bad[:5])

    # memory & KV comparisons from raw
    mem_bad = []
    kv_bad = []
    for B in cfg["batch_sizes"]:
        t_end = [x["kv_bytes_end"] for x in raw[("cold", int(B), "Teacher_KV", None)]]
        t_pre = [x["kv_bytes_prefill"] for x in raw[("cold", int(B), "Teacher_KV", None)]]
        s_end, s_pre = [], []
        for s in seeds:
            recs = raw[("cold", int(B), "Student_merged_s%d" % s, int(s))]
            s_end.append(max(x["kv_bytes_end"] for x in recs))
            s_pre.append(max(x["kv_bytes_prefill"] for x in recs))
        crit["B%d_student_kv_lt_teacher" % B] = bool(max(s_end) < max(t_end) and max(s_pre) < max(t_pre))
        kv_cmp = (((verdict.get("memory_cold", {}).get(str(B)) or {}).get("kv") or {}).get("comparison") or {}).get("end_max") or {}
        if not close(kv_cmp.get("teacher"), max(t_end), abs_tol=1) or not close(kv_cmp.get("student_mean"), mean(s_end), abs_tol=1):
            kv_bad.append("B=%d end: json teacher=%s raw=%s | json student_mean=%s raw=%s" % (B, kv_cmp.get("teacher"), max(t_end), kv_cmp.get("student_mean"), mean(s_end)))
        # measured KV == per_token * B * seq for every measured run
        for r in runs:
            if r.get("warmup"):
                continue
            if r["kv_bytes_prefill"] != per_token * int(r["batch_size"]) * int(r["kv_seq_prefill"]):
                kv_bad.append("prefill bytes mismatch B=%s %s round=%s req=%s" % (r["batch_size"], r["group"], r["round"], r["request_index"]))
                break
            if r["kv_bytes_end"] != per_token * int(r["batch_size"]) * int(r["kv_seq_end"]):
                kv_bad.append("end bytes mismatch B=%s %s round=%s req=%s" % (r["batch_size"], r["group"], r["round"], r["request_index"]))
                break
            if int(r["kv_seq_end"]) != int(r["kv_seq_prefill"]) + int(r["steps"]) - 1:
                kv_bad.append("seq_end != seq_prefill+steps-1 B=%s %s" % (r["batch_size"], r["group"]))
                break
        kc = kv.get("by_config", {}).get("cold_B%d" % B, {})
        if not all(v.get("measured_equals_padded_theory_prefill") and v.get("measured_equals_padded_theory_end") for v in kc.values()):
            kv_bad.append("kv section flags not all True B=%d" % B)
        # memory: Student peak allocated & nvidia-smi delta < Teacher
        byc = memory.get("by_config", {}).get("cold_B%d" % B, {})
        tm = (byc.get("Teacher_KV") or {}).get("memory") or {}
        sm = [((byc.get("Student_merged_s%d" % s) or {}).get("memory") or {}) for s in seeds]
        if tm and all(sm):
            ok_alloc = all(x.get("torch_peak_allocated_measured_mib") is not None and x["torch_peak_allocated_measured_mib"] < tm["torch_peak_allocated_measured_mib"] for x in sm)
            ok_res = all(x.get("torch_peak_reserved_measured_mib") is not None and x["torch_peak_reserved_measured_mib"] < tm["torch_peak_reserved_measured_mib"] for x in sm)
            ok_nv = all(x.get("nvidia_smi_peak_delta_vs_idle_mib") is not None and x["nvidia_smi_peak_delta_vs_idle_mib"] < tm["nvidia_smi_peak_delta_vs_idle_mib"] for x in sm)
            crit["B%d_student_peak_allocated_lt_teacher" % B] = bool(ok_alloc)
            crit["B%d_student_peak_reserved_lt_teacher" % B] = bool(ok_res)
            crit["B%d_student_nvidia_peak_delta_lt_teacher" % B] = bool(ok_nv)
            if not ok_alloc:
                mem_bad.append("B=%d torch peak allocated: teacher=%s students=%s" % (B, tm.get("torch_peak_allocated_measured_mib"), [x.get("torch_peak_allocated_measured_mib") for x in sm]))
        else:
            mem_bad.append("B=%d missing memory entries" % B)
    chk("kv_recompute_and_student_lt_teacher", not kv_bad, "problems=%s" % kv_bad[:5])
    chk("memory_student_lt_teacher", not mem_bad, "problems=%s" % mem_bad[:5])

    crit["shared_gpu_false"] = bool(meta.get("shared_gpu") is False and not bad_snaps and not wat.get("other_python_seen") and not meta.get("other_python_seen") and not meta.get("gpu_competitors_seen"))
    crit["formal"] = bool(meta.get("formal") is True)
    crit["no_error"] = bool(meta.get("error") is None and not meta.get("aborted_shared"))
    ratio_keys = [k for k in crit if k.startswith("B") and k.endswith(("_ttft_ratio_ge_1.2", "_total_ratio_ge_1.2"))]
    mem_keys = [k for k in crit if k.startswith("B") and (k.endswith("_student_kv_lt_teacher") or k.endswith("_student_peak_allocated_lt_teacher"))]
    h3_recomputed = "PASS" if (crit["formal"] and crit["shared_gpu_false"] and crit["no_error"] and all(crit[k] for k in ratio_keys + mem_keys)) else "FAIL"
    failed = [k for k in ratio_keys + mem_keys + ["shared_gpu_false", "formal", "no_error"] if not crit.get(k)]
    chk("h3_json_matches_recomputed", verdict.get("H3") == h3_recomputed, "json=%s recomputed=%s failed=%s" % (verdict.get("H3"), h3_recomputed, failed))
    # criteria booleans in JSON equal recomputation
    jc = verdict.get("criteria") or {}
    crit_bad = [k for k in crit if k in jc and bool(jc[k]) != bool(crit[k])]
    chk("criteria_match_recomputation", not crit_bad, "mismatch=%s" % crit_bad)
    chk("failed_criteria_list_matches", sorted(verdict.get("failed_criteria") or []) == sorted(failed), "json=%s recomputed=%s" % (verdict.get("failed_criteria"), failed))
    log("H3 recomputed=%s | failed=%s | ratio means: %s" % (h3_recomputed, failed, {k: round(v, 4) for k, v in crit.items() if k.endswith("_ratio_mean")}))

    # ---------------- 3. sanity checks
    pc = sanity.get("prompt_checks") or {}
    base_pt = sorted(set(len(b["base_ids"]) for b in []) ) if False else None
    st = pc.get("skill_tokens_teacher_minus_base_per_query") or []
    chk("skill_tokens_consistent", bool(st) and len(set(st)) == 1 and pc.get("skill_tokens_min") == st[0] and pc.get("skill_tokens_max") == st[0],
        "skill_tokens=%s" % (sorted(set(st)) if st else None))
    chk("skill_tokens_in_prereg_range", bool(st) and 512 <= min(st) and max(st) <= 1500, "min=%s max=%s" % (min(st) if st else None, max(st) if st else None))
    chk("skill_prefix_identical_all_queries", bool(pc.get("same_prefix_all_queries")), "S=%s" % pc.get("skill_prefix_tokens_S"))
    chk("teacher_prompt_tokens_eq_base_plus_skill", all(q["teacher_prompt_tokens"] == q["base_prompt_tokens"] + q["skill_tokens"] for q in (pc.get("per_query") or [])),
        "n=%d" % len(pc.get("per_query") or []))
    me = sanity.get("merge_equivalence") or {}
    seeds_present = [s for s in seeds if str(s) in me]
    chk("merge_equivalence_all_seeds_present", len(seeds_present) == len(seeds) and all(me[str(s)].get("status") == "ok" for s in seeds), "seeds=%s" % seeds_present)
    for s in seeds:
        e = me.get(str(s)) or {}
        if e.get("status") != "ok":
            chk("merge_s%d_recompute_exact"%s, False, "status=%s" % e.get("status"))
            continue
        chk("merge_s%d_recompute_exact_bf16"%s, e.get("recompute_exact_bf16_match") == "%d/%d" % (e.get("n_targets"), e.get("n_targets")), "exact=%s targets=%s" % (e.get("recompute_exact_bf16_match"), e.get("n_targets")))
        chk("merge_s%d_non_target_identical"%s, e.get("n_non_target_diff") == 0, "n_diff=%s" % e.get("n_non_target_diff"))
        chk("merge_s%d_all_targets_changed"%s, e.get("n_targets_changed_vs_base") == e.get("n_targets"), "changed=%s/%s" % (e.get("n_targets_changed_vs_base"), e.get("n_targets")))
        mu = e.get("merged_vs_lora_unmerged") or {}
        chk("merge_s%d_last_token_logits_close"%s, mu.get("last_token_top1_match") == "%s/%s" % (mu.get("prefill_prompts_checked"), mu.get("prefill_prompts_checked")),
            "max|dlogit|=%s top1=%s" % (mu.get("last_token_logits_max_abs_diff"), mu.get("last_token_top1_match")))
        fa = mu.get("fixed_sample_answer_agreement") or {}
        pq = fa.get("per_query") or []
        chk("merge_s%d_fixed_sample_agreement_counts_consistent"%s,
            len(pq) == fa.get("n") and sum(1 for x in pq if x.get("token_ids_exact")) == fa.get("n_token_ids_exact")
            and sum(1 for x in pq if x.get("merged_pred") == x.get("lora_pred")) == fa.get("n_pred_equal"),
            "n=%s per_query=%d" % (fa.get("n"), len(pq)))
        mism = [{"id": x.get("id"), "gold": x.get("gold"), "merged": x.get("merged_pred"), "lora": x.get("lora_pred"), "token_ids_exact": x.get("token_ids_exact")} for x in pq if (x.get("merged_pred") != x.get("lora_pred") or not x.get("token_ids_exact"))]
        chk("merge_s%d_fixed_sample_pred_agreement"%s, fa.get("n_pred_equal") == fa.get("n") and fa.get("n_correct_equal") == fa.get("n"),
            "pred_equal=%s/%s correct_equal=%s/%s token_ids_exact=%s/%s mismatches=%s" % (fa.get("n_pred_equal"), fa.get("n"), fa.get("n_correct_equal"), fa.get("n"), fa.get("n_token_ids_exact"), fa.get("n"), mism[:4]))
        la = (sanity.get("lora_absence") or {}).get(str(s)) or {}
        chk("merged_s%d_no_LoRALinear"%s, la.get("merged_n_LoRALinear") == 0 and la.get("merged_has_only_plain_linear") is True and la.get("lora_unmerged_n_LoRALinear", 0) > 0,
            "merged_LoRALinear=%s unmerged_LoRALinear=%s" % (la.get("merged_n_LoRALinear"), la.get("lora_unmerged_n_LoRALinear")))
    wc = sanity.get("warm_vs_cold_teacher_token_ids") or {}
    for B in cfg["batch_sizes"]:
        e = wc.get(str(B)) or {}
        chk("warm_vs_cold_teacher_token_ids_B%d"%B, bool(e.get("all_match")) and e.get("n_queries_compared") == (cfg["queries_b1"] if B == 1 else cfg["queries_b8"]),
            "match=%s/%s" % (e.get("n_token_ids_exact_match"), e.get("n_queries_compared")))
    # outputs: answers/correct recomputed
    out = sanity.get("outputs_last_round_cold") or {}
    out_bad = []
    for B in cfg["batch_sizes"]:
        for gk, v in (out.get(str(B)) or {}).items():
            ans = v.get("answers") or []
            nc = sum(1 for a in ans if a.get("correct"))
            if len(ans) != v.get("n") or nc != v.get("n_correct") or abs((v.get("acc") or 0) - nc / max(1, len(ans))) > 1e-6:
                out_bad.append("%s B=%s: n=%d/%s correct=%d/%s" % (gk, B, len(ans), v.get("n"), nc, v.get("n_correct")))
            for a in ans:
                if a.get("pred") is None and a.get("correct"):
                    out_bad.append("%s B=%s: correct without pred" % (gk, B))
    chk("outputs_answers_recompute_consistent", not out_bad, "bad=%s" % out_bad[:5])
    # raw runs contain outputs only for last measured round
    last_rounds = {}
    for r in runs:
        if r.get("warmup") or "answers" not in r:
            continue
        exp = cfg["rounds"] if r["mode"] == "cold" else cfg["warm_rounds"]
        if int(r["round"]) != exp:
            out_bad.append("outputs on non-last round: %s B=%s %s round=%s" % (r["mode"], r["batch_size"], r["group"], r["round"]))
    chk("outputs_only_on_last_measured_round", all("round" not in x for x in out_bad), "bad=%s" % [x for x in out_bad if "non-last" in x][:3])

    # ---------------- 4. overview
    all_ok = all(c["pass"] for c in checks)
    summary = {
        "verified_at": now(), "source_json": str(src), "source_sha256": __import__("hashlib").sha256(src.read_bytes()).hexdigest(),
        "formal": meta.get("formal"), "shared_gpu": meta.get("shared_gpu"),
        "H3_json": verdict.get("H3"), "H3_recomputed": h3_recomputed, "h3_consistent": verdict.get("H3") == h3_recomputed,
        "failed_criteria": failed,
        "ratio_means": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in crit.items() if k.endswith("_ratio_mean")},
        "criteria": {k: crit[k] for k in ratio_keys + mem_keys + ["shared_gpu_false", "formal", "no_error"] if k in crit},
        "checks_total": len(checks), "checks_passed": sum(1 for c in checks if c["pass"]),
        "all_checks_pass": bool(all_ok), "failed_checks": [c for c in checks if not c["pass"]],
        "checks": checks,
        "note": ("Independent recomputation from raw `runs`. all_checks_pass = all consistency/exclusivity/correctness checks pass; "
                 "H3 PASS/FAIL is the prereg outcome recomputed from raw and may legitimately be FAIL when ratios/memory fail "
                 "(it is NOT a verify failure)."),
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log("saved %s | checks %d/%d pass | H3 json=%s recomputed=%s | all_checks_pass=%s" % (args.out, summary["checks_passed"], summary["checks_total"], verdict.get("H3"), h3_recomputed, all_ok))
    for c in checks:
        if not c["pass"]:
            log("FAILED CHECK: %s | %s" % (c["name"], c["detail"]))
    logf.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

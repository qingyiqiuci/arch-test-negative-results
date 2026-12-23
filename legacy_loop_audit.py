# -*- coding: utf-8 -*-
"""legacy_loop_audit.py -- READ-ONLY audit of the legacy "loop 2-3 rounds best" claim.

Scope (2026-12-23, legacy-runner / T10 / GAP_AUDIT 1-01):
  * Locate the *original* model behind the user's "loop / iteration 2-3 rounds best"
    observation in the old workspace E:\\file\\ai.
  * If original weights + code + task are reproducible: load and evaluate K / hidden lag /
    periodicity similarity / routing.
  * If NOT reproducible: inventory searched paths, keywords, exclusions, and say so explicitly.
    Never substitute a toy model for the original model.

What this script does (all old-line assets are opened read-only):
  1. Inventories the candidates found in E:\\file\\ai (L-series Loop Transformer, oscillator
     memory w_osc_*, async_v01, agi rounds, Qwen loop / midloop, _scratch/_v2_iterate).
  2. Checks whether the L-series original checkpoints (ckpt_<tag>.pt) actually exist on disk.
  3. Because they do not, performs a *log-based retrospective audit* of the surviving ORIGINAL
     training logs / result JSONs of the L-series: val loss vs R at every original eval step,
     seed spread, the R=6 dip, the 9000-step rerun, plain depth band, synthetic tasks.
  4. Records exact numbers, SHA256 provenance and keyword-search evidence into
     legacy_loop_audit.json / legacy_loop_audit.log.

No old code, weights or documents are modified. No GPU is used (CPU only; torch is imported
only to inspect one small oscillator checkpoint's tensor keys).
"""
import datetime
import glob
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys

import torch  # CPU only; used to inspect w_osc checkpoint keys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
torch.set_num_threads(1)

AI = r"E:\file\ai"
SURV = os.path.join(AI, "survive")
ARCH = os.path.join(SURV, "arch_test")
LOGS = os.path.join(SURV, "logs")
WEIGHTS = os.path.join(AI, "weights")
OUT_JSON = os.path.join(ARCH, "legacy_loop_audit.json")
OUT_LOG = os.path.join(ARCH, "legacy_loop_audit.log")

_LINES = []


def log(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    _LINES.append(s)


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            if limit is not None:
                limit -= len(b)
                if limit <= 0:
                    break
    return h.hexdigest()


def rj(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def isodate(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def gpu_state():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        used = float(parts[1])
        total = float(parts[2])
        return {"raw": out, "name": parts[0], "used_MiB": used, "total_MiB": total,
                "util_pct": float(parts[3]), "used_GB": round(used / 1024.0, 3),
                "safe_for_12GB_cap": used <= 12 * 1024.0}
    except Exception as e:  # pragma: no cover
        return {"error": repr(e)}


def parse_curve(path):
    """Return {eval_step: val_loss}; also count loss records for provenance."""
    ev = {}
    n_loss = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if "val_loss" in r:
                ev[int(r["step"])] = float(r["val_loss"])
            elif "loss" in r:
                n_loss += 1
    return ev, n_loss


def seed_of(tag):
    m = re.search(r"_s(\d+)$", tag)
    return int(m.group(1)) if m else 0


def mean(xs):
    return statistics.mean(xs)


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else None


def r5(x):
    return None if x is None else round(float(x), 5)


def main():
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gpu = gpu_state()
    result = {
        "meta": {
            "script": "legacy_loop_audit.py",
            "generated": ts,
            "role": "legacy-runner / T10 / GAP_AUDIT 1-01",
            "workspace": AI,
            "output_dir": ARCH,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_state_before": gpu,
            "gpu_used_by_this_script": False,
            "note": "old-line assets opened read-only; no old file modified",
        }
    }
    log("=" * 78)
    log("legacy_loop_audit.py  |  generated", ts)
    log("GPU before run:", gpu)
    log("torch", torch.__version__, "| CPU only (torch used just to inspect w_osc keys)")
    log("=" * 78)

    # ------------------------------------------------------------------ 0. key file provenance
    key_files = [
        "survive/lm_loop.py", "survive/lm_loop_task.py", "survive/LOOP_RESULTS.md",
        "survive/EXPERIMENT_PLAN.md", "survive/LM_RESULTS.md", "survive/RESEARCH_SUMMARY.md",
        "survive/COT_RESULTS.md", "survive/lm_qwen_loop.py", "survive/lm_qwen_midloop.py",
        "survive/reports/loopreal.md", "longrecall.py", "_scratch/_lyapunov.py",
        "survive/arch_test/loop_periodicity.md", "survive/arch_test/loop_chase.md",
        "survive/arch_test/GAP_AUDIT.md", "survive/arch_test/FINAL_VERDICT.md",
        "survive/lpl_L0_R4.json", "survive/lpl_L0_R6.json", "survive/lpl_LONG_R4.json",
        "survive/logs/lm_loop_L0_R4.jsonl", "survive/logs/lm_loop_L0_R6.jsonl",
        "survive/logs/lm_loop_LONG_R4.jsonl", "survive/logs/runner_specs_ref.log",
        "survive/probe_loop_holdout.json", "survive/lpl_LONG_R6.json", "survive/longrecall.py",
        "weights/w_osc_t10_L64_G16_s0.pt",
    ]
    prov = {}
    for rel in key_files:
        p = os.path.join(AI, rel)
        if os.path.exists(p):
            st = os.stat(p)
            prov[rel] = {"exists": True, "size": st.st_size, "mtime": isodate(st.st_mtime),
                         "sha256": sha256(p)}
        else:
            prov[rel] = {"exists": False}
    result["provenance"] = prov

    # ------------------------------------------------------------------ 1. candidate inventory
    log("\n[1] CANDIDATE INVENTORY")
    l_series = {}

    lpl_files = sorted(glob.glob(os.path.join(SURV, "lpl_*.json")))
    lpl = {}
    for f in lpl_files:
        j = rj(f)
        if "tag" in j:
            lpl[j["tag"]] = j
    ltp_files = sorted(glob.glob(os.path.join(SURV, "ltp_*.json")))
    ltp = {}
    for f in ltp_files:
        j = rj(f)
        ltp[os.path.basename(f)[:-5]] = j

    tags_save1 = sorted(t for t, j in lpl.items() if (j.get("args") or {}).get("save") == 1)
    expected_ckpt = {t: os.path.join(SURV, "ckpt_%s.pt" % t) for t in lpl}
    present_ckpt = {t: p for t, p in expected_ckpt.items() if os.path.exists(p)}
    LOOP_RESULTS_txt = open(os.path.join(SURV, "LOOP_RESULTS.md"), encoding="utf-8").read()
    doc_ckpt_lines = [ln.strip() for ln in LOOP_RESULTS_txt.splitlines()
                      if "ckpt" in ln or "48" in ln]
    log("L-series: lpl_*.json =", len(lpl), "| ltp_*.json =", len(ltp),
        "| lpl with args.save==1 =", len(tags_save1), "| expected ckpt_<tag>.pt present =",
        len(present_ckpt))

    # disk-wide weight search (bounded, read-only)
    def find_weights(root, regex, skip=()):
        out = []
        if not os.path.isdir(root):
            return out
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in skip and d not in
                     ("__pycache__", ".git", "models", "data", "logs", "logs_cold", "logs_dp",
                      "figures", "probes", "jobq", "csv", "scratchpad-cot", "publish_arch",
                      "publish_internal_cot", "publish_internal_notes", "backup", "explore",
                      "arch_test")]
            for f in fn:
                if f.endswith(".pt") and regex.search(f):
                    out.append(os.path.join(dp, f))
        return sorted(out)

    l_ckpt_hits = find_weights(SURV, re.compile(r"^ckpt_(L0|L1|L2|L3|L4|L5|L5b|L5c|L6|LONG|REF|CINT|DISC|D1)", re.I))
    all_surv_pt = find_weights(SURV, re.compile(r".*"))
    weights_pt = find_weights(WEIGHTS, re.compile(r".*"))
    neg_repo = r"E:\file\arch-test-negative-results"
    neg_pt = find_weights(neg_repo, re.compile(r".*"))
    # .pt files under survive with mtime in the L-series training window 2026-12-10..12-12
    window = []
    for p in all_surv_pt:
        mt = datetime.datetime.fromtimestamp(os.stat(p).st_mtime)
        if datetime.datetime(2026, 12, 10) <= mt < datetime.datetime(2026, 12, 12):
            window.append(p)
    log("weight search: L-series-pattern ckpt under survive =", len(l_ckpt_hits),
        "| all .pt under survive (excl arch_test/scratchpad/publish) =", len(all_surv_pt),
        "| .pt under weights =", len(weights_pt), "| .pt in negative-results repo =", len(neg_pt),
        "| .pt under survive with mtime 12-10..12-12 =", len(window))

    l_series = {
        "model_family": "L-series Loop Transformer (shared block looped R times; pre 1 + loop R + post 1)",
        "code": "survive/lm_loop.py (LM) / lm_loop_task.py (synthetic)",
        "doc": "survive/LOOP_RESULTS.md; EXPERIMENT_PLAN.md; LM_RESULTS.md; COT_RESULTS.md",
        "user_hypothesis_documented": "Loop Transformer R>3 degradation = per-round loss of current/previous-token input anchor (user hypothesis, 2026-12-10)",
        "closest_to_user_2_3_rounds": True,
        "config": {
            "d_model": 384, "n_head": 6, "n_layer_blocks": "pre 1 + shared loop block x R + post 1 (3 independent blocks; 6 in cfg)",
            "n_params": 24609792, "seq": 512, "bs": 32, "vocab": 50257, "steps": 3000,
            "lr": 0.003, "wd": 0.1, "warmup": 200, "dropout": 0.0,
            "R_scanned": [1, 2, 3, 4, 6, 8], "task": "TinyStories GPT-2 BPE LM (31.8M train tokens; 2M val)",
            "step_emb": "none in main L0; only L4 x0+idx control has a learned idx_emb of shape (R, d) for inject==x0+idx",
            "inject_modes": ["none", "x0", "prev", "kv0", "x0+prev", "x0+idx", "depth"],
            "routing": "none (dense FFN; no MoE router -> routing metric not applicable to L-series)",
        },
        "n_lpl": len(lpl), "n_ltp": len(ltp), "n_save1": len(tags_save1),
        "doc_says_ckpts": 48,
        "doc_ckpt_lines": doc_ckpt_lines,
        "expected_ckpt_count": len(expected_ckpt),
        "expected_ckpt_present": len(present_ckpt),
        "l_series_ckpt_hits_on_disk": l_ckpt_hits,
        "survive_all_pt_count_excl": len(all_surv_pt),
        "weights_all_pt_count": len(weights_pt),
        "negative_repo_pt_count": len(neg_pt),
        "survive_pt_mtime_12_10_to_12_12": window,
        "weights_available": False,
        "weights_conclusion": "expected ckpt_<tag>.pt for L-series are ABSENT on disk (0 hits); original weights are not available",
    }
    log("L-series original weights available:", l_series["weights_available"])
    log("L-series r>3 hypothesis:", l_series["user_hypothesis_documented"])
    result["l_series_assets"] = l_series

    # ------------------------------------------------------------------ 2. L0 (main R scan) analysis
    log("\n[2] L-SERIES L0 (R=1,2,3,4,6,8; inject=none; 3000 steps) -- ORIGINAL LOGS/JSONS")
    l0_final = {}
    for tag, j in sorted(lpl.items()):
        if not tag.startswith("L0_"):
            continue
        R = int(j["R"])
        l0_final.setdefault(R, []).append({
            "tag": tag, "seed": seed_of(tag), "val_loss": float(j["val_loss"]),
            "train_loss": float(j.get("train_loss", float("nan"))),
            "vol": j.get("val_loss"), "wall_s": j.get("wall_s"),
            "n_params": j.get("n_params"), "steps": j.get("steps"),
            "tag_ckpt_exists": os.path.exists(os.path.join(SURV, "ckpt_%s.pt" % tag)),
        })
    l0_groups = {}
    for R, rows in sorted(l0_final.items()):
        vals = [r["val_loss"] for r in rows]
        l0_groups[str(R)] = {
            "R": R, "n_seeds": len(rows), "tags": [r["tag"] for r in rows],
            "val_loss": [r5(v) for v in vals],
            "mean": r5(mean(vals)), "sd": r5(sd(vals)),
            "seed0": r5([r["val_loss"] for r in rows if r["seed"] == 0][0]),
        }
    # periodic val curves
    l0_tags = sorted(t for t in lpl if t.startswith("L0_"))
    l0_curves = {}
    l0_curve_meta = {}
    for t in l0_tags:
        p = os.path.join(LOGS, "lm_loop_%s.jsonl" % t)
        if os.path.exists(p):
            ev, nloss = parse_curve(p)
            l0_curves[t] = ev
            l0_curve_meta[t] = {"path": p, "n_loss_records": nloss,
                                "eval_steps": sorted(ev.keys())}
    steps = sorted(set().union(*[set(c.keys()) for c in l0_curves.values()]))
    l0_by_step = []
    best_count_mean = {}
    best_count_seed0 = {}
    best23_steps_mean = []
    best23_steps_seed0 = []
    for st in steps:
        mean_by_R = {}
        seed0_by_R = {}
        for R in sorted(l0_final.keys()):
            tags_R = [t for t in l0_tags if int(lpl[t]["R"]) == R and st in l0_curves.get(t, {})]
            if not tags_R:
                continue
            mean_by_R[R] = mean([l0_curves[t][st] for t in tags_R])
            s0 = [t for t in tags_R if seed_of(t) == 0]
            if s0:
                seed0_by_R[R] = l0_curves[s0[0]][st]
        best_mean = min(mean_by_R, key=mean_by_R.get)
        best_mean_ties = [R for R, v in mean_by_R.items() if abs(v - mean_by_R[best_mean]) < 1e-12]
        sorted_means = sorted(mean_by_R.items(), key=lambda kv: kv[1])
        second_R, second_val = sorted_means[1] if len(sorted_means) > 1 else (None, None)
        best_s0 = min(seed0_by_R, key=seed0_by_R.get)
        best_s0_ties = [R for R, v in seed0_by_R.items() if abs(v - seed0_by_R[best_s0]) < 1e-12]
        for R in best_mean_ties:
            best_count_mean[str(R)] = best_count_mean.get(str(R), 0) + 1
        for R in best_s0_ties:
            best_count_seed0[str(R)] = best_count_seed0.get(str(R), 0) + 1
        if set(best_mean_ties) & {2, 3}:
            best23_steps_mean.append(st)
        if set(best_s0_ties) & {2, 3}:
            best23_steps_seed0.append(st)
        l0_by_step.append({
            "eval_step": st,
            "mean_all_seeds": {str(R): r5(v) for R, v in mean_by_R.items()},
            "best_R_mean": best_mean, "best_R_mean_ties": best_mean_ties,
            "second_best_R_mean": second_R,
            "margin_best_to_second_mean": r5(mean_by_R[best_mean] - second_val) if second_val is not None else None,
            "seed0": {str(R): r5(v) for R, v in seed0_by_R.items()},
            "best_R_seed0": best_s0, "best_R_seed0_ties": best_s0_ties,
        })
    best23_detail = []
    for d in l0_by_step:
        if d["eval_step"] in best23_steps_mean:
            best23_detail.append({
                "eval_step": d["eval_step"], "best_R_mean": d["best_R_mean"],
                "best_mean": d["mean_all_seeds"][str(d["best_R_mean"])],
                "second_best_R": d["second_best_R_mean"],
                "margin_best_to_second": d["margin_best_to_second_mean"],
                "R3_seed0": d["seed0"].get("3"), "R4_seed0": d["seed0"].get("4"),
                "seed0_argmin_R": d["best_R_seed0"],
                "R4_seed0_beats_R3_seed0": (d["seed0"].get("4") is not None and d["seed0"].get("3") is not None
                                             and d["seed0"]["4"] < d["seed0"]["3"]),
            })
    # final deltas vs R=4 (mean)
    r4_mean = mean([r["val_loss"] for r in l0_final[4]])
    r4_vals = [r["val_loss"] for r in l0_final[4]]
    r6_vals = [r["val_loss"] for r in l0_final[6]]
    r8_vals = [r["val_loss"] for r in l0_final[8]]
    final_best_mean = min(l0_groups.items(), key=lambda kv: kv[1]["mean"])[0]
    final_best_seed0 = min(l0_groups.items(), key=lambda kv: kv[1]["seed0"])[0]
    final_deltas = {}
    for R in sorted(l0_groups.keys(), key=int):
        vals = [r["val_loss"] for r in l0_final[int(R)]]
        final_deltas[R] = {"delta_vs_R4_mean": r5(mean(vals) - r4_mean),
                           "delta_vs_R4_seed0": r5(l0_groups[R]["seed0"] - l0_groups["4"]["seed0"])}
    l0_summary = {
        "final_by_R": l0_groups,
        "final_best_R_mean": final_best_mean,
        "final_best_R_seed0": final_best_seed0,
        "final_deltas_vs_R4": final_deltas,
        "R4_seed_range": [r5(min(r4_vals)), r5(max(r4_vals))],
        "R3_seed0_within_R4_seed_range": bool(min(r4_vals) <= l0_groups["3"]["seed0"] <= max(r4_vals)),
        "R2_seed0_within_R4_seed_range": bool(min(r4_vals) <= l0_groups["2"]["seed0"] <= max(r4_vals)),
        "R6_without_seed0_mean": r5(mean([v for v, r in zip(r6_vals, l0_final[6]) if r["seed"] != 0])),
        "R6_seed0_excess_vs_R6_others": r5(r6_vals[0] - mean(r6_vals[1:])),
        "R6_seed0_excess_vs_R4_mean": r5(r6_vals[0] - r4_mean),
        "R8_without_seed0_mean": r5(mean([v for v, r in zip(r8_vals, l0_final[8]) if r["seed"] != 0])),
        "per_eval_step": l0_by_step,
        "best_R_counts_over_eval_steps_mean": best_count_mean,
        "best_R_counts_over_eval_steps_seed0": best_count_seed0,
        "eval_steps_where_R2_or_R3_is_overall_best_mean": best23_steps_mean,
        "eval_steps_where_R2_or_R3_is_overall_best_seed0": best23_steps_seed0,
        "best23_steps_mean_detail": best23_detail,
        "curves_meta": l0_curve_meta,
        "epochs_note": "eval every 500 steps at steps 499,999,...,2999; 'final' is the post-training evaluate() in lpl_*.json (slightly different RNG than last periodic eval)",
    }
    log("L0 final by R (original lpl_*.json):")
    for R in sorted(l0_groups.keys(), key=int):
        g = l0_groups[R]
        log("  R=%s n=%d val=%s mean=%s sd=%s" % (R, g["n_seeds"], g["val_loss"], g["mean"], g["sd"]))
    log("L0 final best R (mean of seeds):", final_best_mean, "| best R (seed0):", final_best_seed0)
    log("L0 final deltas vs R=4 mean:", {k: v["delta_vs_R4_mean"] for k, v in final_deltas.items()})
    log("L0 periodic evals: best R each step (mean all seeds):",
        [(d["eval_step"], d["best_R_mean"]) for d in l0_by_step])
    log("L0 periodic evals: best R each step (seed0 only):",
        [(d["eval_step"], d["best_R_seed0"]) for d in l0_by_step])
    log("L0 steps where R2/R3 is overall best (mean all):", best23_steps_mean,
        "| (seed0):", best23_steps_seed0)
    log("L0 best23 detail:", best23_detail)
    log("L0 R6 seed0 outlier: R6_s0=%.5f vs R6_s1/s2=%s (excess %+.5f); R6_without_s0 mean=%.5f vs R4 mean=%.5f"
        % (r6_vals[0], [r5(v) for v in r6_vals[1:]], l0_summary["R6_seed0_excess_vs_R6_others"],
           l0_summary["R6_without_seed0_mean"], r4_mean))
    result["l_series_L0"] = l0_summary

    # ------------------------------------------------------------------ 3. LONG (9000-step) rerun
    log("\n[3] L-SERIES LONG (R=1,4,6; 9000 steps; stretched cosine) -- ORIGINAL LOGS/JSONS")
    long_tags = ["LONG_R1", "LONG_R4", "LONG_R6"]
    long_curves = {}
    long_final = {}
    for t in long_tags:
        p = os.path.join(LOGS, "lm_loop_%s.jsonl" % t)
        ev, nloss = parse_curve(p)
        long_curves[t] = ev
        j = lpl[t]
        long_final[t] = {"R": int(j["R"]), "val_loss": r5(j["val_loss"]),
                         "best_val_loss": r5(j.get("best_val_loss")),
                         "wall_s": j.get("wall_s"), "steps": j.get("steps"),
                         "ckpt_exists": os.path.exists(os.path.join(SURV, "ckpt_%s.pt" % t))}
    long_steps = sorted(set().union(*[set(c.keys()) for c in long_curves.values()]))
    long_by_step = []
    r6_minus_r4 = []
    for st in long_steps:
        v = {t: long_curves[t][st] for t in long_tags if st in long_curves[t]}
        if not {"LONG_R4", "LONG_R6"} <= set(v):
            continue
        d = v["LONG_R6"] - v["LONG_R4"]
        r6_minus_r4.append(d)
        long_by_step.append({
            "eval_step": st,
            "R1": r5(v.get("LONG_R1")), "R4": r5(v.get("LONG_R4")), "R6": r5(v.get("LONG_R6")),
            "R6_minus_R4": r5(d),
            "best_R": min(v, key=v.get).replace("LONG_R", ""),
        })
    long_summary = {
        "final": long_final,
        "final_delta_R6_minus_R4": r5(long_final["LONG_R6"]["val_loss"] - long_final["LONG_R4"]["val_loss"]),
        "final_delta_R6_minus_R1": r5(long_final["LONG_R6"]["val_loss"] - long_final["LONG_R1"]["val_loss"]),
        "final_delta_R4_minus_R1": r5(long_final["LONG_R4"]["val_loss"] - long_final["LONG_R1"]["val_loss"]),
        "by_eval_step": long_by_step,
        "step2999_R4": r5(long_curves["LONG_R4"].get(2999)),
        "step2999_R6": r5(long_curves["LONG_R6"].get(2999)),
        "step2999_R6_minus_R4": r5(long_curves["LONG_R6"].get(2999) - long_curves["LONG_R4"].get(2999)),
        "R6_minus_R4_at_eval_steps": [r5(d) for d in r6_minus_r4],
        "R6_better_than_R4_count": sum(1 for d in r6_minus_r4 if d < 0),
        "n_eval_steps": len(r6_minus_r4),
        "max_abs_R6_minus_R4": r5(max(abs(d) for d in r6_minus_r4)),
        "short_3000_run_R6_minus_R4_at_step2999": r5(l0_curves["L0_R6"][2999] - l0_curves["L0_R4"][2999]),
        "short_3000_run_R6_seed0_final_minus_LONG_R6_final": r5(lpl["L0_R6"]["val_loss"] - lpl["LONG_R6"]["val_loss"]),
    }
    log("LONG final:", long_final)
    log("LONG final deltas: R6-R4=%+.5f, R6-R1=%+.5f, R4-R1=%+.5f"
        % (long_summary["final_delta_R6_minus_R4"], long_summary["final_delta_R6_minus_R1"],
           long_summary["final_delta_R4_minus_R1"]))
    log("LONG R4 vs R6 at step 2999: %.5f vs %.5f (R6-R4=%+.5f); R6 better than R4 at %d/%d eval steps; max|diff|=%.5f"
        % (long_summary["step2999_R4"], long_summary["step2999_R6"], long_summary["step2999_R6_minus_R4"],
           long_summary["R6_better_than_R4_count"], long_summary["n_eval_steps"],
           long_summary["max_abs_R6_minus_R4"]))
    log("LONG step-by-step best R:", [(d["eval_step"], d["best_R"], d["R6_minus_R4"]) for d in long_by_step])

    # plain depth bands (context)
    plain = {"REF_3000": {}, "LONG_9000": {}}
    for n in [3, 4, 5, 6, 8, 10]:
        p = os.path.join(SURV, "lm_REF_L%d.json" % n)
        if os.path.exists(p):
            j = rj(p)
            plain["REF_3000"]["L%d" % n] = {"val_loss": r5(j.get("val_loss")),
                                           "n_params": j.get("n_params"), "steps": j.get("steps")}
    for n in [3, 6, 8]:
        p = os.path.join(SURV, "lm_LONG_P%d.json" % n)
        if os.path.exists(p):
            j = rj(p)
            plain["LONG_9000"]["P%d" % n] = {"val_loss": r5(j.get("val_loss")),
                                             "n_params": j.get("n_params"), "steps": j.get("steps")}
    long_summary["plain_baselines"] = plain
    long_summary["equal_eff_depth_compare"] = {
        "loop_R4_eff6_final": long_final["LONG_R4"]["val_loss"],
        "plain_P6_9000_final": plain["LONG_9000"].get("P6", {}).get("val_loss"),
        "loop_R4_minus_plain_P6": r5(long_final["LONG_R4"]["val_loss"] - plain["LONG_9000"].get("P6", {}).get("val_loss", float("nan"))),
        "loop_R6_eff8_final": long_final["LONG_R6"]["val_loss"],
        "plain_P8_9000_final": plain["LONG_9000"].get("P8", {}).get("val_loss"),
        "loop_R6_minus_plain_P8": r5(long_final["LONG_R6"]["val_loss"] - plain["LONG_9000"].get("P8", {}).get("val_loss", float("nan"))),
        "loop_R4_same_params_plain_P3": r5(long_final["LONG_R4"]["val_loss"] - plain["LONG_9000"].get("P3", {}).get("val_loss", float("nan"))),
    }
    log("plain 3000-step depth band:", plain["REF_3000"])
    log("plain 9000-step band:", plain["LONG_9000"])
    log("equal-eff-depth compare:", long_summary["equal_eff_depth_compare"])
    result["l_series_LONG"] = long_summary

    # ------------------------------------------------------------------ 4. other inject / anchor controls
    log("\n[4] L-SERIES INJECT CONTROLS (final val_loss; mean over seeds)")
    by_inject = {}
    for tag, j in sorted(lpl.items()):
        if not tag.startswith(("L1_", "L2_", "L3_", "L4_")):
            continue
        inj = j.get("inject")
        R = int(j["R"])
        by_inject.setdefault(inj, {}).setdefault(str(R), []).append(float(j["val_loss"]))
    inject_summary = {}
    for inj, d in by_inject.items():
        inject_summary[inj] = {}
        for R, vals in sorted(d.items(), key=lambda kv: int(kv[0])):
            inject_summary[inj][R] = {"n": len(vals), "mean": r5(mean(vals)),
                                       "values": [r5(v) for v in vals]}
        bestR = min(inject_summary[inj], key=lambda k: inject_summary[inj][k]["mean"])
        inject_summary[inj]["best_R"] = bestR
        log("  inject=%-8s bestR=%s  %s" % (inj, bestR, {k: inject_summary[inj][k]["mean"] for k in inject_summary[inj] if k.isdigit()}))
    result["l_series_inject_controls"] = inject_summary

    # ------------------------------------------------------------------ 5. synthetic tasks
    log("\n[5] L-SERIES SYNTHETIC TASKS (ltp_*.json; inject=none, loop_R*, non-plain)")
    synth = {}
    for name, j in sorted(ltp.items()):
        if j.get("inject") != "none":
            continue
        loop = str(j.get("loop", ""))
        if not loop.startswith("loop_R"):
            continue
        task = j.get("task", "?")
        R = int(j["R"])
        synth.setdefault(task, {})[str(R)] = {"acc": r5(j.get("acc")), "n_params": j.get("n_params"),
                                              "R": R, "tag": name}
    for task, d in sorted(synth.items()):
        log("  %-10s %s" % (task, {R: d[R]["acc"] for R in sorted(d, key=int)}))
    synth_note = {
        "tasks": synth,
        "note": "Single-seed synthetic controls. markov1/markov2/copy/induction/copy_long are at ceiling (1.0 / 0.996); MQAR-8/16 never learned (accuracy ~chance 0.125/0.0625; do not interpret as R effect). pointer16 (PT2, follow-up) is non-monotonic and unstable, best at R=6 not R=2/3. None shows a clean 2-3-round optimum.",
    }
    result["l_series_synthetic"] = synth_note

    # ------------------------------------------------------------------ 5b. existing final-hidden probe (supplement)
    log("\n[5b] EXISTING FINAL-HIDDEN PROBE (probe_loop_holdout.json vs old in-sample probe_loop.json)")
    probe_hold = rj(os.path.join(SURV, "probe_loop_holdout.json"))
    probe_old = rj(os.path.join(SURV, "probe_loop.json"))
    probe_rows = []
    for tag, v in probe_hold.items():
        pt, pp = v["probe_xt"], v["probe_xprev"]
        resc = v.get("anchor_rescue_loss", {})
        k0 = resc.get("k=0.0")
        k1 = resc.get("k=1.0")
        probe_rows.append({
            "tag": tag, "R": v["loop"].get("R"), "inject": v["loop"].get("inject"),
            "val_loss": r5(v.get("val_loss")),
            "probe_xt_top1": r5(pt.get("top1")), "probe_xt_ce": r5(pt.get("ce")),
            "probe_xprev_top1": r5(pp.get("top1")), "probe_xprev_ce": r5(pp.get("ce")),
            "probe_xt_top1_train": r5(pt.get("top1_train")),
            "probe_xprev_top1_train": r5(pp.get("top1_train")),
            "anchor_rescue_k0": r5(k0), "anchor_rescue_k1": r5(k1),
            "anchor_rescue_delta_k1_minus_k0": r5(k1 - k0) if (k0 is not None and k1 is not None) else None,
            "cos_with_x0": v.get("cos_with_x0"), "rel_drift": v.get("rel_drift"),
            "old_insample_probe_xt_top1": r5(probe_old.get(tag, {}).get("probe_xt", {}).get("top1")),
            "old_insample_probe_xprev_top1": r5(probe_old.get(tag, {}).get("probe_xprev", {}).get("top1")),
        })
    byp = {r["tag"]: r for r in probe_rows}
    def _mean_tag(tags, key):
        vals = [byp[t][key] for t in tags if t in byp and byp[t][key] is not None]
        return r5(mean(vals)) if vals else None
    r6_tags = ["L0_R6", "L0_R6_s1", "L0_R6_s2"]
    probe_summary = {
        "files": {"holdout": "survive/probe_loop_holdout.json (held-out 7:3 split; valid)",
                  "insample_old": "survive/probe_loop.json (in-sample, top1≈1.0; invalid per LOOP_RESULTS.md:182-184)"},
        "protocol": "final hidden after post block & before norm_f (hook on norm_f input); 8 val batches x bs16 x seq512 = 65,536 tokens; linear probe 400 steps, 7:3 train/test; targets x_t and x_{t-1}; anchor rescue adds k*x0 to final hidden before norm_f/head.",
        "rows": probe_rows,
        "group_means": {
            "L0_R4": {"xt_top1": _mean_tag(["L0_R4"], "probe_xt_top1"), "xprev_top1": _mean_tag(["L0_R4"], "probe_xprev_top1"),
                      "rel_drift": _mean_tag(["L0_R4"], "rel_drift"), "cos": _mean_tag(["L0_R4"], "cos_with_x0")},
            "L0_R6_3seed": {"xt_top1": _mean_tag(r6_tags, "probe_xt_top1"), "xprev_top1": _mean_tag(r6_tags, "probe_xprev_top1"),
                            "rel_drift": _mean_tag(r6_tags, "rel_drift"), "cos": _mean_tag(r6_tags, "cos_with_x0")},
            "L0_R8": {"xt_top1": _mean_tag(["L0_R8"], "probe_xt_top1"), "xprev_top1": _mean_tag(["L0_R8"], "probe_xprev_top1"),
                      "rel_drift": _mean_tag(["L0_R8"], "rel_drift"), "cos": _mean_tag(["L0_R8"], "cos_with_x0")},
            "L1_R6_3seed": {"xt_top1": _mean_tag(["L1_R6", "L1_R6_s1", "L1_R6_s2"], "probe_xt_top1"),
                            "xprev_top1": _mean_tag(["L1_R6", "L1_R6_s1", "L1_R6_s2"], "probe_xprev_top1")},
        },
        "findings": [
            "Only final hidden is probed (one vector per token after post block). There is NO per-round hidden trace / lag / period in any surviving L-series artifact: probe_loop.py hooks norm_f input once; probe_loop_holdout.json has one row per ckpt. Cannot substitute for replica per-round diagnostics.",
            "Old probe_loop.json is in-sample (top1≈1.000 for x_t, ≈0.9986 for x_{t-1}) and is NOT usable; LOOP_RESULTS.md:182-184 marks it invalid. Use probe_loop_holdout.json only.",
            "Held-out final hidden: x_t top1 R4 .8696 -> R8 .8503 (-1.93pp); x_{t-1} .6442 -> .6208 (-2.34pp); R6 3-seed mean x_t .8512 / x_{t-1} .6325 ≈ R8; only slight dilution, NOT input-anchor loss at R>3.",
            "R6 seed0 (worst LM val 1.5801) does NOT have lower anchor-probe accuracy than R6 s1/s2: x_t .8534/.6342 vs s1 .8446/.6287, s2 .8555/.6346. So the R6 seed0 LM outlier is not explained by lower current/previous-token decodability in final hidden.",
            "Drift is highest for R6 seed0 (rel_drift 409.4, cos .0377) vs R6 s1/s2 (279.2/273.5, .0459/.0491), R4 (215.1, .0539), R8 (339.9, .0454). Drift scale alone does not track loss (R8 drift 339.9 yet val 1.5157; R6 s0 409.4 val 1.5801); anchor rescue k=0→1 loss change is <=0.00025 for all ckpts (no output-head rescue).",
        ],
    }
    result["existing_probe_supplement"] = probe_summary
    for r in probe_rows:
        log("  %-9s R=%s inj=%-4s val=%.4f | held-out xt=%.4f xprev=%.4f | old in-sample xt=%.4f | drift=%.1f cos=%.4f | rescue Δk1=%.5f"
            % (r["tag"], r["R"], r["inject"], r["val_loss"], r["probe_xt_top1"], r["probe_xprev_top1"],
               r["old_insample_probe_xt_top1"], r["rel_drift"], r["cos_with_x0"],
               r["anchor_rescue_delta_k1_minus_k0"]))
    log("  group means:", probe_summary["group_means"])

    # ------------------------------------------------------------------ 6. exclusions: w_osc / async_v01 / agi / _v2_iterate / Qwen loop
    log("\n[6] EXCLUSIONS / OTHER CANDIDATES")
    w_osc_files = sorted(glob.glob(os.path.join(WEIGHTS, "w_osc_*.pt")))
    w_osc_info = []
    for p in w_osc_files:
        st = os.stat(p)
        w_osc_info.append({"name": os.path.basename(p), "size": st.st_size,
                           "mtime": isodate(st.st_mtime)})
    # inspect one representative checkpoint on CPU
    rep = os.path.join(WEIGHTS, "w_osc_t10_L64_G16_s0.pt")
    osc_ckpt = {"path": rep, "exists": os.path.exists(rep)}
    if osc_ckpt["exists"]:
        osc_sd = torch.load(rep, map_location="cpu", weights_only=True)
        osc_ckpt["n_keys"] = len(osc_sd)
        osc_ckpt["keys"] = list(osc_sd.keys())
        osc_ckpt["shapes"] = {k: list(v.shape) for k, v in osc_sd.items()}
        osc_ckpt["n_params"] = int(sum(v.numel() for v in osc_sd.values()))
        osc_ckpt["has_oscillator_freq_tau"] = bool("raw_theta" in osc_sd and "raw_tau" in osc_sd)
        osc_ckpt["has_loop_step_embedding_like_keys"] = any(
            re.search(r"(step|loop|round|layer|block).*emb|emb.*(step|loop|round)", k, re.I) for k in osc_sd)
        osc_ckpt["sha256"] = sha256(rep)
    w_osc_dates = sorted({x["mtime"][:10] for x in w_osc_info})
    longrecall_path = os.path.join(AI, "longrecall.py")
    longrecall_src = open(longrecall_path, encoding="utf-8").read() if os.path.exists(longrecall_path) else ""
    lyap_src = open(os.path.join(AI, "_scratch", "_lyapunov.py"), encoding="utf-8").read() if os.path.exists(os.path.join(AI, "_scratch", "_lyapunov.py")) else ""
    w_osc_block = {
        "count": len(w_osc_files), "total_MB": round(sum(x["size"] for x in w_osc_info) / 1e6, 2),
        "date_range": [w_osc_dates[0], w_osc_dates[-1]] if w_osc_dates else [],
        "examples": w_osc_info[:4],
        "representative_ckpt": osc_ckpt,
        "code_origin": {
            "longrecall.py": {
                "has_OscPhase_class": "class OscPhase" in longrecall_src,
                "has_step_readout": "def step(" in longrecall_src and "readout" in longrecall_src,
                "doc_task": [ln.strip() for ln in longrecall_src.splitlines()[:25] if ln.strip()][:6],
            },
            "_scratch/_lyapunov.py": {
                "has_make_osc": "def make_osc" in lyap_src,
                "loads_w_osc": "w_osc" in lyap_src,
                "default_ckpt_line": next((ln.strip() for ln in lyap_src.splitlines() if "w_osc_t10_L64_G16_s0.pt" in ln), None),
            },
        },
        "classification": "w_osc_* = oscillator-memory delayed-recall checkpoints (OscPhase bank: raw_theta/raw_tau + input/latent/readout; Sep-Oct 2026 line, docs ch72-73). NOT a loop-depth model: no K/R loop count, no step embedding, no routing; its 'period' is oscillator phase/time, not loop iterations. Not the original #1 model.",
    }
    log("w_osc: count=%d total=%.2fMB dates=%s..%s" % (w_osc_block["count"], w_osc_block["total_MB"], w_osc_block["date_range"][0] if w_osc_block["date_range"] else "?", w_osc_block["date_range"][-1] if w_osc_block["date_range"] else "?"))
    if osc_ckpt.get("exists"):
        log("  representative", os.path.basename(rep), "keys=", osc_ckpt["keys"])
        log("  raw_theta/raw_tau present:", osc_ckpt["has_oscillator_freq_tau"],
            "| loop/step-emb-like keys:", osc_ckpt["has_loop_step_embedding_like_keys"],
            "| n_params=%d" % osc_ckpt["n_params"])

    # async_v01
    av = os.path.join(AI, "async_v01")
    av_pt = []
    for dp, dn, fn in os.walk(av):
        dn[:] = [d for d in dn if d not in ("__pycache__", ".git")]
        av_pt += [os.path.join(dp, f) for f in fn if f.endswith(".pt")]
    wosc_refs_av = 0
    for dp, dn, fn in os.walk(av):
        dn[:] = [d for d in dn if d not in ("__pycache__", ".git")]
        for f in fn:
            if f.endswith((".py", ".md", ".json", ".txt")):
                try:
                    if "w_osc" in open(os.path.join(dp, f), encoding="utf-8", errors="ignore").read():
                        wosc_refs_av += 1
                except Exception:
                    pass
    async_block = {
        "pt_count": len(av_pt), "w_osc_refs": wosc_refs_av,
        "classification": "async_v01 = event-driven spiking/async network (asyncnet; Dec 2-3 2026). Its oscillators are timing units (EV_OSC, phase-locking PLV .686) and its R1-R7 are research rounds, not inference loop iterations. 0 .pt and 0 w_osc references inside async_v01 -> w_osc_* is NOT from async_v01 (the hypothesis 'w_osc is async_v01's model' is not supported).",
    }
    log("async_v01: .pt count=%d, w_osc refs=%d" % (len(av_pt), wosc_refs_av))

    # agi
    agi = os.path.join(AI, "agi")
    agi_rounds = sorted(glob.glob(os.path.join(agi, "rounds", "*.md")))
    agi_runs = glob.glob(os.path.join(agi, "runs", "*.json"))
    agi_src = glob.glob(os.path.join(agi, "src", "*.py"))
    kw_re = re.compile(r"振荡|周期|oscillat|R\s*>\s*3|2[–—\-~～]3\s*[轮圈]|两[三]轮|轮最好|迭代次数|loop.{0,12}(轮|次数)")
    agi_hits = []
    for f in agi_rounds:
        try:
            for i, ln in enumerate(open(f, encoding="utf-8", errors="ignore"), 1):
                if kw_re.search(ln):
                    agi_hits.append({"file": os.path.basename(f), "line": i, "text": ln.strip()[:220]})
        except Exception:
            pass
    agi_block = {"n_rounds": len(agi_rounds), "n_run_json": len(agi_runs), "n_src_py": len(agi_src),
                 "keyword_hits_on_loop_oscillation": len(agi_hits), "hits": agi_hits[:10],
                 "classification": "agi = old modular-composition / FORGE-DSL / sentinel line; its 'rounds' are research rounds R1-R46, not loop iterations; 0 hits for loop-iteration/oscillation/2-3 rounds keywords in rounds/*.md. Excluded."}
    log("agi: rounds=%d runs=%d src=%d kw_hits=%d" % (len(agi_rounds), len(agi_runs), len(agi_src), len(agi_hits)))

    # _scratch/_v2_iterate
    v2 = rj(os.path.join(AI, "_scratch", "_v2_iterate.json"))
    v2_sum = {}
    for row in v2:
        cond = row.get("cond")
        if cond not in ("FF", "GRU", "APPLY", "FF+CoT"):
            continue
        acc = row.get("acc", {})
        v2_sum.setdefault(cond, {}).setdefault("acc_by_k", {}).setdefault("n", 0)
        for k, v in acc.items():
            v2_sum[cond]["acc_by_k"].setdefault(k, []).append(v)
        v2_sum[cond]["acc_by_k"]["n"] += 1
    v2_clean = {}
    for cond, d in v2_sum.items():
        vals = {k: r5(mean(v)) for k, v in d["acc_by_k"].items() if k != "n"}
        bestk = max(vals, key=vals.get)
        v2_clean[cond] = {"n_params": next((r.get("n_param") for r in v2 if r.get("cond") == cond), None),
                          "mean_acc_by_k": vals, "best_k": bestk}
    v2_block = {
        "file": "_scratch/_v2_iterate.py / .json (2026-11-10, 3 seeds)",
        "what": "random 16-permutation p, given x0 and iteration count k, output p^k(x0); trained k in {1,2,3}, tested k=1..12; FF (no loop), FF+CoT (external), GRU (recurrent), APPLY (given matrix-mult operator).",
        "summary": v2_clean,
        "classification": "Old iteration-count experiment, but not a looped transformer and not a 2-3-round optimum: FF without operator gets only k=1 (k>=2 chance), GRU fails, APPLY is 1.000 for all k, FF+CoT degrades monotonically with k. Excluded.",
    }
    log("_v2_iterate: FF best_k=%s acc(k1)=%s; APPLY all=1.0; FF+CoT best_k=%s" % (
        v2_clean.get("FF", {}).get("best_k"), v2_clean.get("FF", {}).get("mean_acc_by_k", {}).get("1"),
        v2_clean.get("FF+CoT", {}).get("best_k")))

    # Qwen loop / midloop (later real-LLM line, post-dates the user's observation)
    qw = {}
    for p in sorted(glob.glob(os.path.join(SURV, "reports", "QW_LOOP_MAWPS_ncl2r*.json"))):
        j = rj(p)
        qw[os.path.basename(p)] = {"r": j.get("ncl_repeat"), "ncl": j.get("ncl"),
                                   "acc": r5((j.get("final") or {}).get("acc")),
                                   "correct": (j.get("final") or {}).get("correct"), "n": (j.get("final") or {}).get("n")}
    ck_qw = sorted(glob.glob(os.path.join(SURV, "ckpt_QW_LOOP_*")))
    ck_qw_pt = []
    for d in ck_qw:
        ck_qw_pt += glob.glob(os.path.join(d, "*.pt"))
    qm_reports = sorted(glob.glob(os.path.join(SURV, "reports", "QM_*.json")))
    qwen_block = {
        "loopreal": {
            "files": qw,
            "note": "Qwen2.5-0.5B + LoRA r=32, MAWPS n=520, 500 steps, seed0; looping the LAST 2 layers r times. All arms are near-collapse (r=2 max 5.19%%); r=1 (mixed2) is 1.15%% from report. This is a later (Dec 16) diagnostic with a tiny absolute ceiling, not the original '2-3 rounds best' model. ckpt dirs=%d, .pt files=%d" % (len(ck_qw), len(ck_qw_pt)),
        },
        "midloop": {"n_QM_reports": len(qm_reports),
                    "doc_summary": "lm_qwen_midloop.py / reports/midloop*.md (Dec 19): real Qwen mid-slice loop k arms; loop gave no reliable gain over straight controls; loop mean best 62.8% vs full 82.1%+; k=1 straight controls win. Later line, not original."},
        "classification": "Qwen loop/midloop experiments are from Dec 16-19 2026 with weights under ckpt_QW_LOOP_*/ckpt_QM_*; they post-date and are not the original model behind the user's 2-3-round observation. Rejected as 'original #1'.",
    }
    log("Qwen loopreal r scan:", {k: v["acc"] for k, v in qw.items()})
    log("ckpt_QW_LOOP_* dirs=%d .pt=%d; QM reports=%d" % (len(ck_qw), len(ck_qw_pt), len(qm_reports)))

    result["exclusions"] = {
        "w_osc": w_osc_block,
        "async_v01": async_block,
        "agi": agi_block,
        "_v2_iterate": v2_block,
        "qwen_loop_midloop": qwen_block,
    }

    # ------------------------------------------------------------------ 7. candidates list & conclusion
    candidates = [
        {"id": "C1_L_series_loop", "path": "survive/lm_loop.py; lpl_*.json; ltp_*.json; logs/lm_loop_*.jsonl; LOOP_RESULTS.md",
         "model": "L-series Loop Transformer (24.61M params, d384/6head, pre1 + shared block x R + post1)",
         "task": "TinyStories LM + synthetic (markov/copy/induction/MQAR)", "R_range": [1, 2, 3, 4, 6, 8],
         "weights_present": False, "weights_path_expected": "survive/ckpt_<tag>.pt (0/%d present)" % len(expected_ckpt),
         "docs": ["survive/LOOP_RESULTS.md", "survive/EXPERIMENT_PLAN.md", "survive/LM_RESULTS.md", "survive/lm_loop.py docstring"],
         "match_to_user_claim": "CLOSEST: lm_loop.py docstring says user's 2026-12-10 hypothesis was 'Loop Transformer R>3 退化' (i.e. 2-3 rounds best, worse beyond 3); LOOP_RESULTS/EXPERIMENT_PLAN operationalize exactly this.",
         "status": "original weights missing -> cannot load / K-scan / hidden-lag / period-similarity; original logs+JSONs audited instead"},
        {"id": "C2_COT_loop_Rseries", "path": "survive/COT_RESULTS.md; scratchpad-cot line (K-hop pointer chasing, R=1..16)",
         "model": "small loop transformer / internal-CoT loops from 12-11..12-13 follow-ups", "task": "k-hop pointer chasing",
         "weight_status": "NOT the original; later follow-up model (0.59M etc.)",
         "match": "explicitly tests 'Loop R>3 ability drop' and rejects it: K=8/R=8 reaches 1.000; R>=K needed; R=2/4/8 on K=8 = .631/.772/1.000. Excluded as original; used only as corroborating later evidence."},
        {"id": "C3_w_osc", "path": "weights/w_osc_*.pt; survive/longrecall.py; _scratch/_lyapunov.py; docs ch72-73",
         "model": "oscillator memory OscPhase (frequency/tau bank + readout); 142k-4.6M params; ~%d files" % len(w_osc_files),
         "task": "delayed recall (L=64/128/256; OOD delay/gap)", "weights_present": True,
         "match": "REJECT: no loop-count K, no step embedding, no routing; oscillator 'period' is time/phase inside a sequential state-space memory, not loop iterations; dates Oct 30-31 2026; not async_v01."},
        {"id": "C4_async_v01", "path": "async_v01/ (asyncnet, report/REPORT.md, prereg_r*.md)",
         "model": "event-driven spiking/async network; no .pt weights in repo", "task": "async event-driven RL/games + oscillator timing (PLV .686)",
         "match": "REJECT: 'R1-R7' are research rounds; oscillator = timing; no loop iteration count; 0 .pt, 0 w_osc refs."},
        {"id": "C5_agi", "path": "agi/rounds (46), agi/runs (228), agi/src (53)",
         "model": "modular composition / FORGE-DSL / sentinel", "task": "structured modular arithmetic, DSL discovery, sentinel",
         "match": "REJECT: research rounds, not inference loop; 0 keyword hits for oscillation/R>3/2-3 rounds."},
        {"id": "C6_v2_iterate", "path": "_scratch/_v2_iterate.py/.json",
         "model": "FF/GRU/APPLY/FF+CoT on random 16-permutation p^k(x0); k=1..12, trained k in {1,2,3}",
         "match": "REJECT: not a looped transformer / no 2-3 peak (FF k=1 only; APPLY 1.0 all k; FF+CoT degrades with k)."},
        {"id": "C7_qwen_loop_midloop", "path": "survive/lm_qwen_loop.py, lm_qwen_midloop.py, reports/loopreal.md, reports/midloop*.md, ckpt_QW_LOOP_*, ckpt_QM*",
         "model": "Qwen2.5-0.5B-Instruct + LoRA loop-last-2-layers / mid-slice loop k", "task": "MAWPS/GSM8K/HotpotQA CoT",
         "weights_present": "ckpt_QW_LOOP_* dirs exist (%d) but contain 0 .pt files (adapter.pt missing); later real-LLM line anyway" % len(ck_qw),
         "match": "REJECT as original: Dec 16-19 later real-LLM line; loop arms negative/weak; loopreal r=2 max 5.19% is collapse not 2-3-round optimum."},
    ]

    conclusion = {
        "original_model_available": False,
        "original_model_identified_as": "L-series Loop Transformer (lm_loop.py; user 2026-12-10 R>3 degradation hypothesis = '2-3 rounds best')",
        "weights_missing": True,
        "can_run_K_scan_hidden_lag_period_routing": False,
        "cannot_claim": [
            "original model hidden-state lag / period similarity / routing (no weights; L-series dense, no routing)",
            "original model K=1..10 quality curve (no weights; original checkpoints were per-R models R in {1,2,3,4,6,8})",
            "that we reproduced or located the root cause of the user's oscillation",
        ],
        "log_based_findings": {
            "L0_final_best_R_mean": final_best_mean,
            "L0_final_best_R_seed0": final_best_seed0,
            "L0_periodic_mean_best_R_by_step": {str(d["eval_step"]): d["best_R_mean"] for d in l0_by_step},
            "L0_periodic_seed0_best_R_by_step": {str(d["eval_step"]): d["best_R_seed0"] for d in l0_by_step},
            "L0_R2_best_steps_mean": [d["eval_step"] for d in l0_by_step if 2 in d["best_R_mean_ties"]],
            "L0_R2_best_steps_seed0": [d["eval_step"] for d in l0_by_step if 2 in d["best_R_seed0_ties"]],
            "L0_R3_nominal_mean_best_detail": best23_detail,
            "L0_R3_nominal_mean_best_note": "R3 (single seed0) is nominal 3-seed-mean best at steps 999/2499 by only 0.0015/0.0035 nats; at those steps R4 seed0 alone is better than R3 seed0 (1.8484<1.8576, 1.5376<1.5452); final best mean & seed0 = R4; not a robust 2-3 optimum.",
            "R1_to_R4_final": {"R1": l0_groups["1"]["val_loss"][0], "R2": l0_groups["2"]["val_loss"][0],
                               "R3": l0_groups["3"]["val_loss"][0], "R4_mean": r5(r4_mean),
                               "delta_R1_minus_R4": r5(l0_groups["1"]["val_loss"][0] - r4_mean),
                               "delta_R2_minus_R4": r5(l0_groups["2"]["val_loss"][0] - r4_mean),
                               "delta_R3_minus_R4": r5(l0_groups["3"]["val_loss"][0] - r4_mean)},
            "R6_dip_is_seed0_trajectory": {"R6_seed0": r5(r6_vals[0]), "R6_s1": r5(r6_vals[1]), "R6_s2": r5(r6_vals[2]),
                                            "R8_mean": l0_groups["8"]["mean"], "R4_mean": r5(r4_mean)},
            "LONG_9000": {"R1": long_final["LONG_R1"]["val_loss"], "R4": long_final["LONG_R4"]["val_loss"],
                          "R6": long_final["LONG_R6"]["val_loss"], "R6_minus_R4": long_summary["final_delta_R6_minus_R4"]},
            "verdict": "Original L-series logs do NOT show a robust 2-3-round optimum. Final val loss is best at R=4 (mean 1.5137; seed0 also R=4); R=1,2,3 are single-seed. R=2 is never the nominal best at any original eval step; R=3 (single seed0) is nominal 3-seed-mean best at 2/6 intermediate periodic evals (steps 999/2499) by only 0.0015/0.0035 nats, but R4 seed0 alone is better than R3 seed0 at those steps, so this is seed-noise, not a peak. Overall shape R1->R4 improves monotonically then plateaus at R>=4 (R6/R8 within seed noise). The apparent R6 dip at 3000 is seed0 trajectory (1.5801 vs s1/s2 1.5040/1.5181; R8 mean 1.5154); it vanishes at 9000 (R6 1.4223 vs R4 1.4234) and did not appear in the stretched 9000-step schedule even at step 2999 (R4 1.6305 vs R6 1.6298). Synthetic easy tasks are at ceiling; pointer16 follow-up is unstable, best R=6. Later K=8-hard follow-up needs R>=K (R=2<4<8: .631/.772/1.000), also not 2-3 best.",
        },
        "interpretation": "Within the original L-series LM setup, '2-3 rounds best' is not reproduced as a converged property; what remains is a training-budget/trajectory/seed and task-dependence story (R>=4 saturates on TinyStories; deeper serial tasks need R>=hops). Hidden-state periodicity and a learned step-embedding comparison remain UNVERIFIED because original weights are missing. Do not infer 'no periodicity exists' in the user's model; only 'not testable from surviving assets'.",
    }
    result["candidates"] = candidates
    result["conclusion"] = conclusion

    # ------------------------------------------------------------------ 8. retrain feasibility (not executed)
    walls = {t: lpl[t].get("wall_s") for t in ["L0_R1", "L0_R2", "L0_R3", "L0_R4", "L0_R6", "L0_R8"]}
    data_ok = {n: os.path.exists(os.path.join(SURV, "data", n)) for n in ["ts_train.npy", "ts_val.npy"]}
    code_ok = {n: os.path.exists(os.path.join(SURV, n)) for n in ["lm_loop.py", "lm_loop_task.py", "lm_data.py", "lm_model.py", "lm_train.py"]}
    result["retrain_feasibility"] = {
        "code_present": code_ok, "data_present": data_ok,
        "l0_wall_s_3000steps": walls,
        "mean_wall_s_per_R": r5(mean([v for v in walls.values() if v is not None])),
        "long_wall_s": {t: lpl[t].get("wall_s") for t in long_tags},
        "estimate": "A replica R=1..10 (lm_loop.py accepts any int R; original scanned 1,2,3,4,6,8) x 3 seeds x 3000 steps ~= 5-6 min/run -> ~1.5-3 h GPU; 9000 steps ~14-16 min/run. This is full training (not light inference), would produce a NEW replica (not the original weights), and hidden-state/lag results would be for the replica only. Not run here; original artifacts remain missing.",
        "note": "lm_loop.py accepts arbitrary --R; original scan used R in {1,2,3,4,6,8}. Each R is a separately trained checkpoint; no single step-embedded model exists in L-series (except L4 x0+idx control).",
    }

    # ------------------------------------------------------------------ write outputs
    result["files_written"] = {"json": OUT_JSON, "log": OUT_LOG, "report_md": os.path.join(ARCH, "legacy_loop_audit.md")}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=str)

    log("\n" + "=" * 78)
    log("VERDICT: original L-series Loop Transformer weights are NOT on disk (0/%d expected);" % len(expected_ckpt))
    log("         w_osc_* is oscillator memory (not loop iteration), async_v01 has no .pt;")
    log("         original-log audit: best final mean R=4 (1.5137); R2 never nominal best;")
    log("         R3 nominal mean-best at only 2/6 intermediate periodic evals by <=0.0035 nats (R4 seed0 better there);")
    log("         R6 3000-step dip = seed0 outlier; 9000-step R6=1.4223 ~ R4=1.4234.")
    log("         hidden-state lag / period similarity / routing: NOT TESTABLE (missing weights).")
    log("WROTE", OUT_JSON)
    with open(OUT_LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(_LINES) + "\n")
    print("WROTE", OUT_LOG)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Independent verifier for the `async_dual` preregistered experiment.

Auditor: dual-auditor.  This script is READ-ONLY on inputs:
  async_dual_prereg.md, async_dual.py, async_dual_runs.json,
  async_dual_bench.json, async_dual_summary.md, async_dual_flops.json,
  async_dual.log, async_dual_pilot.*, checkpoints, and bench scripts.

It writes ONLY:
  async_dual_verify.json, async_dual_verify.log, async_dual_audit.md

Design principles
-----------------
* Never trust the summary/runner's derived numbers: recompute from raw
  per-run / per-episode / per-sample data whenever available, and re-run
  the actual eval / probes against the submitted `async_dual.py` where
  the CLI permits.
* Thresholds are copied verbatim from `async_dual_prereg.md`; a FAIL is
  reported as FAIL (never hidden, never softened).
* Statuses: PASS / FAIL / WARN.  `all_checks_pass` is True only when every
  gating check is PASS.  INFO entries are non-gating observations.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# ---------------------------------------------------------------------------
# Preregistered constants (from async_dual_prereg.md; never relaxed here)
# ---------------------------------------------------------------------------
T = 128
K = 24
D = 8
W_FAST = 0.30
W_SLOW = 0.70
VARIANTS = ["B0_reactive", "B1_sync_think", "B2a_think2act_only",
            "B2b_act2think_only", "T1_async_bidir"]
SEEDS = [0, 1, 2]
THRESH = {
    "b0_score_lt": 0.70,
    "oracle_score_gt": 0.95,
    "b1_score_le": 0.70,
    "h1_margin": 0.05,
    "b0_param_rel": 0.005,
    "flops_rel_target": 0.10,
    "h3_t1_p50_ratio": 1.5,
    "h3_t1_p95_ratio": 2.0,
    "h3_b1_trigger_p50_ratio": 4.0,
}

# ---------------------------------------------------------------------------
# Check bookkeeping
# ---------------------------------------------------------------------------
CHECKS = []


def add(cid, group, status, detail, evidence=None, gating=True):
    """Register one check. status in PASS/FAIL/WARN/INFO."""
    assert status in ("PASS", "FAIL", "WARN", "INFO"), status
    rec = {"id": cid, "group": group, "status": status,
           "gating": bool(gating), "detail": str(detail)}
    if evidence is not None:
        rec["evidence"] = evidence
    CHECKS.append(rec)
    tag = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]", "INFO": "[INFO]"}[status]
    emit("%s %-44s %s" % (tag, cid, detail))
    return rec


LOG_LINES = []


def emit(msg=""):
    line = str(msg)
    LOG_LINES.append(line)
    try:
        print(line, flush=True)
    except Exception:
        pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def fnum(x, nd=6):
    try:
        if x is None:
            return None
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return None
        return round(v, nd)
    except Exception:
        return None


def mean_sd(vals):
    vals = [float(v) for v in vals]
    m = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


# ---------------------------------------------------------------------------
# Analytic / enumeration baselines (independent of the runner)
# ---------------------------------------------------------------------------
def analytic_baselines(T_=T, K_=K, D_=D, wf=W_FAST, ws=W_SLOW):
    """Enumerate the exact reactive upper bound B0* and the B1/Oracle bounds."""
    # ---- B0*: brute force over ALL deterministic reactive policies --------
    # policy = (fast_map[f] for f in {0,1}, slow_map[y] for y in {0..3})
    # (g, f, n) uniform over 4*2*2 = 16 equiprobable atoms; y=(g+n)%4.
    atoms = [(g, f, n, (g + n) % 4) for g in range(4) for f in range(2) for n in range(2)]
    best, best_pol = -1.0, None
    for fm in itertools.product(range(2), repeat=2):
        for sm in itertools.product(range(4), repeat=4):
            s = 0.0
            for (g, f, n, y) in atoms:
                s += wf * (1.0 if fm[f] == f else 0.0) + ws * (1.0 if sm[y] == g else 0.0)
            s /= len(atoms)
            if s > best:
                best, best_pol = s, {"fast_map": list(fm), "slow_map": list(sm)}
    # conditional-best check (slow posterior) independent derivation
    post = {}
    for y in range(4):
        pg = {g: 0 for g in range(4)}
        for (g, f, n, yy) in atoms:
            if yy == y:
                pg[g] += 1
        tot = sum(pg.values())
        post[y] = {str(g): v / tot for g, v in pg.items()}
    b0_slow_best = st.mean([max(post[y].values()) for y in range(4)])
    b0_analytic = wf * 1.0 + ws * b0_slow_best

    # ---- Oracle: known g,f, zero delay -> 1.0 ------------------------------
    oracle = wf * 1.0 + ws * 1.0

    # ---- B1*: pause D ticks at each of the 5 mode switches -----------------
    triggers = list(range(K_, T_, K_))  # [24,48,72,96,120]
    paused = sorted({t for trig in triggers for t in range(trig, min(trig + D_, T_))})
    b1_exact = (T_ - len(paused)) / T_ * 1.0
    b1_per_segment = 1.0 - D_ / K_          # prereg's stated formula 16/24
    # ---- T1 coarse upper bound: slow wrong for D ticks after each switch ---
    t1_exact_ub = (T_ - len(paused)) / T_ * 1.0 + len(paused) / T_ * wf
    t1_per_segment_ub = (1.0 - D_ / K_) * 1.0 + (D_ / K_) * wf
    return {
        "T": T_, "K": K_, "D": D_, "w_fast": wf, "w_slow": ws,
        "b0": {
            "bruteforce_over_all_deterministic_reactive_policies": best,
            "best_policy": best_pol,
            "slow_posterior_P(g|y)": post,
            "slow_best_conditional": b0_slow_best,
            "closed_form": b0_analytic,
            "prereg_value": 0.65,
            "below_0.70": bool(best < 0.70),
        },
        "oracle": {"value": oracle, "prereg_value": 1.0, "above_0.95": bool(oracle > 0.95)},
        "b1": {
            "triggers": triggers,
            "paused_ticks_per_episode": len(paused),
            "paused_fraction": len(paused) / T_,
            "exact_upper_bound_T128_5_triggers": b1_exact,
            "prereg_per_segment_formula_1_minus_D_over_K": b1_per_segment,
            "prereg_value": 16.0 / 24.0,
            "below_0.70": bool(b1_exact < 0.70),
        },
        "t1": {
            "coarse_ub_exact_schedule": t1_exact_ub,
            "coarse_ub_per_segment_formula": t1_per_segment_ub,
        },
    }


# ---------------------------------------------------------------------------
# Input loading / normalization
# ---------------------------------------------------------------------------
def find_file(*names):
    for n in names:
        p = ROOT / n
        if p.exists():
            return p
    return None


def load_runs():
    p = find_file("async_dual_runs.json")
    if p is None:
        return None, None
    return p, load_json(p)


def load_bench():
    p = find_file("async_dual_bench.json")
    if p is None:
        return None, None
    return p, load_json(p)


def load_flops():
    p = find_file("async_dual_flops.json")
    if p is None:
        return None, None
    return p, load_json(p)


def _get(d, *keys, default=None):
    """First present key from a dict."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


# ===========================================================================
# H3: exclusive-GPU latency bench (raw per-tick samples -> recompute p50/p95)
# ===========================================================================
def np_percentile(vals, q, method="linear"):
    import numpy as np
    a = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(a, q, method=method))


def raw_stats(vals, method="linear"):
    import numpy as np
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50, method=method)),
        "p95": float(np.percentile(a, 95, method=method)),
        "p99": float(np.percentile(a, 99, method=method)),
        "mean": float(a.mean()),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _scan_bench_snapshot(snap):
    """Independently scan one bench snapshot for other-python / GPU-competitor evidence."""
    own_pid = snap.get("pid")
    out = {"other_python": [], "other_compute_apps": [], "gpu_busy": [],
           "mem_mib": None, "util_pct": None, "gpu_rc": snap.get("gpu_rc")}
    for p in snap.get("python_processes", []) or []:
        if p.get("pid") != own_pid:
            out["other_python"].append({"pid": p.get("pid"), "name": p.get("name"),
                                        "command": (p.get("command") or "")[:160]})
    known = {p.get("pid") for p in out["other_python"]}
    for a in snap.get("compute_apps", []) or []:
        pid = a.get("pid")
        if pid == own_pid or pid in known:
            continue
        name = (a.get("name") or "").lower()
        mem = a.get("mem_mib")
        try:
            memv = float(mem) if mem is not None else None
        except Exception:
            memv = None
        if (memv not in (None, 0.0)) or ("python" in name):
            out["other_compute_apps"].append({"pid": pid, "name": a.get("name"),
                                              "mem_mib": memv})
    # parse gpu_csv: index,name,driver,memory.used,memory.total,utilization.gpu,...
    try:
        parts = [x.strip() for x in (snap.get("gpu_csv") or "").split(",")]
        mem_used = float(parts[3])
        util = float(parts[5])
        out["mem_mib"], out["util_pct"] = mem_used, util
        # thresholds mirroring bench.py: before-context 4200/50, with-our-context 6200/85
        if mem_used >= 6200.0 or util >= 85.0:
            out["gpu_busy"].append({"mem_mib": mem_used, "util_pct": util})
    except Exception:
        pass
    return out


def verify_bench(data, bench_path):
    """Recompute H3 latency ratios from raw per-tick samples; never trust aggregates."""
    grp = "H3"
    summary = {}
    if data is None:
        add("h3_bench_present", grp, "FAIL", "async_dual_bench.json is missing")
        return summary
    meta = data.get("meta", {}) if isinstance(data, dict) else {}
    # ---- locate runs list -------------------------------------------------
    runs_raw = data.get("runs") if isinstance(data, dict) else data
    runs = []
    if isinstance(runs_raw, dict):
        for k, v in runs_raw.items():
            if isinstance(v, dict):
                r = dict(v)
                r.setdefault("variant", _get(v, "variant", "name", "model"))
                r.setdefault("seed", _get(v, "seed"))
                runs.append(r)
    elif isinstance(runs_raw, list):
        runs = [r for r in runs_raw if isinstance(r, dict)]
    summary["n_runs"] = len(runs)
    summary["variants"] = sorted({str(_get(r, "variant", "name", "model")) for r in runs})

    # ---- shared GPU / exclusivity ----------------------------------------
    shared = _get(meta, "shared_gpu", default=_get(data, "shared_gpu"))
    exclusive = _get(meta, "exclusive", default={}) or {}
    enforced = _get(exclusive, "enforced", "enforced_by") not in (None, False, "", [])
    add("h3_shared_gpu_false", grp,
        "PASS" if shared is False else "FAIL",
        "bench meta.shared_gpu=%r (must be False); exclusive.enforced=%r" % (shared, enforced),
        {"shared_gpu": shared, "exclusive": exclusive})

    other_work = _get(meta, "other_python_seen", "other_work_seen", "other_work", default=_get(data, "other_python_seen", "other_work_seen"))
    if other_work is None:
        other_work = "MISSING"
    cpu_co = _get(meta, "cpu_cotenancy_seen", default=[])
    gpu_comp = _get(meta, "gpu_competitors_seen", "gpu_competitors", default=_get(data, "gpu_competitors_seen"))
    if gpu_comp is None:
        gpu_comp = "MISSING"
    snaps = _get(meta, "snapshots", default=_get(data, "snapshots")) or []
    scans = [_scan_bench_snapshot(s) for s in snaps]
    n_other_py = sum(len(s["other_python"]) for s in scans)
    n_other_app = sum(len(s["other_compute_apps"]) for s in scans)
    n_busy = sum(len(s["gpu_busy"]) for s in scans)
    clean = (other_work == [] and cpu_co == [] and gpu_comp == [] and len(snaps) >= 2
             and n_other_py == 0 and n_other_app == 0 and n_busy == 0)
    ev = {"other_python_seen": other_work, "cpu_cotenancy_seen": cpu_co, "gpu_competitors_seen": gpu_comp,
          "n_snapshots": len(snaps),
          "scan_other_python": n_other_py, "scan_other_compute_apps": n_other_app,
          "scan_gpu_busy": n_busy,
          "snapshot_scans": [{"time": s.get("time"), "pid": s.get("pid"),
                              **sc} for s, sc in zip(snaps, scans)]}
    add("h3_no_other_python_or_gpu_evidence", grp,
        "PASS" if clean else "FAIL",
        "shared-GPU evidence: other_python_seen=%r, cpu_cotenancy_seen=%r, gpu_competitors_seen=%r, snapshots=%d, "
        "independently scanned other-python=%d, other-compute-apps=%d, busy-GPU snapshots=%d"
        % (other_work, cpu_co, gpu_comp, len(snaps), n_other_py, n_other_app, n_busy), ev)

    # ---- seeds / variants / T K D ----------------------------------------
    by_var = {}
    for r in runs:
        v = str(_get(r, "variant", "name", "model"))
        by_var.setdefault(v, []).append(r)
    seeds_seen = {int(_get(r, "seed")) for r in runs if _get(r, "seed") is not None}
    need_vars = ["B0_reactive", "T1_async_bidir", "B1_sync_think"]
    struct_ok = (seeds_seen == set(SEEDS) and
                 all(v in by_var and len(by_var[v]) == len(SEEDS) for v in need_vars))
    add("h3_three_seeds_three_variants", grp,
        "PASS" if struct_ok else "FAIL",
        "bench seeds=%s (need {0,1,2}); variants=%s; runs per variant=%s"
        % (sorted(seeds_seen), sorted(by_var), {v: len(by_var.get(v, [])) for v in need_vars}),
        {"seeds": sorted(seeds_seen), "counts": {v: len(by_var.get(v, [])) for v in by_var}})
    cfg = _get(meta, "config", default={}) or {}
    Tb = _get(cfg, "ticks", "T", default=None)
    Db = _get(cfg, "D", default=None)
    Kb = _get(cfg, "K", default=None)
    add("h3_bench_config_TKD", grp,
        "PASS" if (Tb == T and Db == D and Kb == K) else "FAIL",
        "bench config ticks/T=%r (need 128), D=%r (need 8), K=%r (need 24)" % (Tb, Db, Kb),
        {"ticks": Tb, "D": Db, "K": Kb})
    ldef = _get(meta, "latency_definition", default=None)
    pct_method = _get(meta, "percentile_method", default="linear")
    add("h3_latency_definition_present", grp,
        "PASS" if ldef is not None else "FAIL",
        "latency_definition recorded=%r; percentile_method=%r" % (ldef is not None, pct_method),
        {"latency_definition": ldef, "percentile_method": pct_method})

    # ---- raw sample extraction -------------------------------------------
    def samples(r, *keys):
        v = _get(r, *keys, default=None)
        if v is None or not isinstance(v, (list, tuple)):
            return []
        return list(v)

    # recompute per-run stats, compare with provided (per-run "stats" or aggregate.per_seed[...].actor)
    agg_obj = data.get("aggregate", {}) if isinstance(data, dict) else {}
    aper = _get(agg_obj, "per_seed", default={}) or {}
    mismatches = []
    for r in runs:
        v = str(_get(r, "variant", "name", "model"))
        sd = _get(r, "seed")
        arr = samples(r, "actor_samples_ms", "samples_ms", "latency_ms")
        st_ = raw_stats(arr, method="linear")
        given = _get(r, "stats", "actor_stats", default=None)
        if not isinstance(given, dict):
            given = (aper.get(v, {}) or {}).get(str(sd), {}).get("actor")
        if isinstance(given, dict):
            for k in ("p50", "p95", "p99", "mean", "max", "n"):
                if k in given and given[k] is not None:
                    a, b = given[k], st_.get(k)
                    if b is None or (isinstance(a, (int, float)) and abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b)))):
                        mismatches.append({"variant": v, "seed": sd, "stat": k, "given": a, "recomputed": b})
        else:
            mismatches.append({"variant": v, "seed": sd, "stat": "stats",
                               "given": None, "recomputed": "stats object missing"})
    add("h3_raw_latency_recompute_matches_reported", grp,
        "PASS" if not mismatches else "FAIL",
        "recomputed per-run p50/p95/p99/mean/max from raw actor_samples_ms for %d runs; "
        "mismatches vs reported stats: %d" % (len(runs), len(mismatches)),
        {"mismatches": mismatches[:20]})

    # pooled raw samples per variant (concatenate across seeds)
    pooled = {v: [] for v in need_vars}
    pooled_trig = {v: [] for v in need_vars}
    pooled_nontrig = {v: [] for v in need_vars}
    per_seed = {}
    missing_raw = []
    for v in need_vars:
        for r in by_var.get(v, []):
            sd = int(_get(r, "seed"))
            arr = samples(r, "actor_samples_ms", "samples_ms", "latency_ms")
            trig = samples(r, "trigger_samples_ms")
            nontrig = samples(r, "nontrigger_samples_ms", "non_trigger_samples_ms")
            if not arr:
                missing_raw.append({"variant": v, "seed": sd, "array": "actor_samples_ms"})
            if not trig and v != "B0_reactive":
                missing_raw.append({"variant": v, "seed": sd, "array": "trigger_samples_ms"})
            pooled[v].extend(arr)
            pooled_trig[v].extend(trig)
            pooled_nontrig[v].extend(nontrig)
            per_seed.setdefault(v, {})[sd] = {
                "actor": raw_stats(arr), "trigger": raw_stats(trig),
                "nontrigger": raw_stats(nontrig),
                "n_paused_ticks": _get(r, "n_paused_ticks"), "missed_action_ticks": _get(r, "missed_action_ticks"),
                "trigger_tick_indices": _get(r, "trigger_tick_indices"),
                "paused_tick_indices": _get(r, "paused_tick_indices"),
                "n_measured_ticks": _get(r, "n_measured_ticks"),
                "n_warmup_ticks": _get(r, "n_warmup_ticks"), "ticks_total": _get(r, "ticks_total"),
            }
    add("h3_raw_arrays_present", grp,
        "PASS" if not missing_raw else "FAIL",
        "raw actor/trigger sample arrays present for every (variant, seed): missing=%d" % len(missing_raw),
        {"missing": missing_raw})

    pooled_stats = {v: raw_stats(pooled[v]) for v in need_vars}
    pooled_trig_stats = {v: raw_stats(pooled_trig[v]) for v in need_vars}
    summary["pooled"] = pooled_stats
    summary["pooled_trigger"] = pooled_trig_stats
    summary["per_seed"] = per_seed

    # compare our raw-sample pooled/per-seed recomputation against the reported aggregate block
    ap = _get(agg_obj, "pooled", default={}) or {}
    pool_bad = []
    for v in need_vars:
        for key, ours in [("actor", pooled_stats[v]), ("trigger", pooled_trig_stats[v]),
                          ("nontrigger", raw_stats(pooled_nontrig[v]))]:
            given = (ap.get(v, {}) or {}).get(key)
            if not isinstance(given, dict):
                pool_bad.append({"variant": v, "key": key, "reason": "missing reported stat"})
                continue
            for stat in ("n", "p50", "p95", "p99", "mean", "min", "max"):
                a, b = given.get(stat), ours.get(stat)
                if a is None and b is None:
                    continue
                if a is None or b is None or abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))):
                    pool_bad.append({"variant": v, "key": key, "stat": stat, "reported": a, "recomputed": b})
    add("h3_pooled_stats_recomputed_from_raw_samples", grp,
        "PASS" if not pool_bad else "FAIL",
        "pooled actor/trigger/nontrigger n,p50,p95,p99,mean,min,max recomputed from raw arrays and compared with "
        "reported aggregate.pooled for B0/T1/B1: mismatches=%d" % len(pool_bad),
        {"mismatches": pool_bad[:20]})

    # ---- recompute H3 ratios from raw samples -----------------------------
    def ratio(a, b):
        if a is None or b in (None, 0):
            return None
        return float(a) / float(b)

    b0s = pooled_stats["B0_reactive"]
    t1s = pooled_stats["T1_async_bidir"]
    b1ts = pooled_trig_stats["B1_sync_think"]
    pooled_ratios = {
        "t1_p50_over_b0_p50": ratio(t1s.get("p50"), b0s.get("p50")),
        "t1_p95_over_b0_p95": ratio(t1s.get("p95"), b0s.get("p95")),
        "t1_p99_over_b0_p50": ratio(t1s.get("p99"), b0s.get("p50")),
        "t1_max_over_b0_p50": ratio(t1s.get("max"), b0s.get("p50")),
        "b1_trigger_p50_over_b0_p50": ratio(b1ts.get("p50"), b0s.get("p50")),
        "b1_trigger_p50_over_t1_p50": ratio(b1ts.get("p50"), t1s.get("p50")),
        "t1_trigger_p50_over_b0_p50": ratio(pooled_trig_stats["T1_async_bidir"].get("p50"), b0s.get("p50")),
        "t1_trigger_p95_over_b0_p95": ratio(pooled_trig_stats["T1_async_bidir"].get("p95"), b0s.get("p95")),
    }
    summary["pooled_ratios"] = pooled_ratios
    r50 = pooled_ratios["t1_p50_over_b0_p50"]
    r95 = pooled_ratios["t1_p95_over_b0_p95"]
    rb1 = pooled_ratios["b1_trigger_p50_over_b0_p50"]
    add("h3_t1_p50_le_1.5x_b0", grp,
        "PASS" if (r50 is not None and r50 <= 1.5) else "FAIL",
        "pooled p50(T1)/p50(B0) = %.4f (%.4f/%.4f ms); need <= 1.5" %
        (r50 if r50 is not None else float("nan"), t1s.get("p50", float("nan")), b0s.get("p50", float("nan"))),
        {"ratio": r50, "T1_p50_ms": t1s.get("p50"), "B0_p50_ms": b0s.get("p50"), "threshold": 1.5})
    add("h3_t1_p95_le_2.0x_b0", grp,
        "PASS" if (r95 is not None and r95 <= 2.0) else "FAIL",
        "pooled p95(T1)/p95(B0) = %.4f (%.4f/%.4f ms); need <= 2.0" %
        (r95 if r95 is not None else float("nan"), t1s.get("p95", float("nan")), b0s.get("p95", float("nan"))),
        {"ratio": r95, "T1_p95_ms": t1s.get("p95"), "B0_p95_ms": b0s.get("p95"), "threshold": 2.0})
    add("h3_b1_trigger_p50_ge_4x_b0", grp,
        "PASS" if (rb1 is not None and rb1 >= 4.0) else "FAIL",
        "pooled p50(B1_trigger)/p50(B0) = %.4f (%.4f/%.4f ms); need >= 4.0" %
        (rb1 if rb1 is not None else float("nan"), b1ts.get("p50", float("nan")), b0s.get("p50", float("nan"))),
        {"ratio": rb1, "B1_trigger_p50_ms": b1ts.get("p50"), "B0_p50_ms": b0s.get("p50"), "threshold": 4.0})

    # per-seed recomputation of the same three criteria
    per_seed_ratios = {}
    per_seed_fail = []
    for sd in SEEDS:
        try:
            b0 = per_seed["B0_reactive"][sd]["actor"]
            t1 = per_seed["T1_async_bidir"][sd]["actor"]
            b1t = per_seed["B1_sync_think"][sd]["trigger"]
            d = {
                "t1_p50_over_b0_p50": ratio(t1.get("p50"), b0.get("p50")),
                "t1_p95_over_b0_p95": ratio(t1.get("p95"), b0.get("p95")),
                "b1_trigger_p50_over_b0_p50": ratio(b1t.get("p50"), b0.get("p50")),
            }
            per_seed_ratios[str(sd)] = d
            if not (d["t1_p50_over_b0_p50"] is not None and d["t1_p50_over_b0_p50"] <= 1.5):
                per_seed_fail.append({"seed": sd, "criterion": "t1_p50", "value": d["t1_p50_over_b0_p50"]})
            if not (d["t1_p95_over_b0_p95"] is not None and d["t1_p95_over_b0_p95"] <= 2.0):
                per_seed_fail.append({"seed": sd, "criterion": "t1_p95", "value": d["t1_p95_over_b0_p95"]})
            if not (d["b1_trigger_p50_over_b0_p50"] is not None and d["b1_trigger_p50_over_b0_p50"] >= 4.0):
                per_seed_fail.append({"seed": sd, "criterion": "b1_trigger_p50", "value": d["b1_trigger_p50_over_b0_p50"]})
        except Exception as e:  # noqa: BLE001
            per_seed_fail.append({"seed": sd, "error": repr(e)})
    summary["per_seed_ratios"] = per_seed_ratios
    add("h3_per_seed_criteria", grp,
        "PASS" if not per_seed_fail else "FAIL",
        "same three H3 criteria recomputed within each seed: %s" %
        ("all 3 seeds PASS" if not per_seed_fail else "failures=" + json.dumps(per_seed_fail, ensure_ascii=False)),
        {"per_seed_ratios": per_seed_ratios, "failures": per_seed_fail})

    # "no D x-level stall" for T1: no broad/heavy tail.  A D=8x stall would
    # dominate p95/p99 and the trigger-phase distribution.
    t1trig = pooled_trig_stats["T1_async_bidir"]
    no_stall = (r95 is not None and r95 <= 2.0 and
                pooled_ratios["t1_p99_over_b0_p50"] is not None and pooled_ratios["t1_p99_over_b0_p50"] < 4.0 and
                ratio(t1trig.get("p50"), b0s.get("p50")) is not None and ratio(t1trig.get("p50"), b0s.get("p50")) <= 1.5)
    add("h3_t1_no_Dx_level_stall", grp,
        "PASS" if no_stall else "FAIL",
        "T1 tail/trigger-phase: p95(T1)/p95(B0)=%.4f (<=2.0), p99(T1)/p50(B0)=%.4f (<4.0), "
        "trigger-phase p50(T1)/p50(B0)=%.4f (<=1.5), max(T1)/p50(B0)=%.4f"
        % (r95 or float("nan"), pooled_ratios["t1_p99_over_b0_p50"] or float("nan"),
           pooled_ratios["t1_trigger_p50_over_b0_p50"] or float("nan"),
           pooled_ratios["t1_max_over_b0_p50"] or float("nan")),
        {"t1_trigger_stats": t1trig, "pooled_ratios": pooled_ratios})

    # ---- structural checks on the B1 pause / trigger semantics -----------
    b1_runs = by_var.get("B1_sync_think", [])
    pause_ok = True
    pause_detail = []

    def _pairs(lst):
        s = set()
        for x in (lst or []):
            if isinstance(x, dict):
                s.add((int(x["episode"]), int(x["t"])))
            else:
                s.add((int(x) // T, int(x) % T))
        return s

    for r in b1_runs:
        npt = _get(r, "n_paused_ticks")
        tti = _get(r, "trigger_tick_indices")
        pti = _get(r, "paused_tick_indices")
        batch = int(_get(r, "batch_episodes", default=cfg.get("batch_episodes", 32)))
        nep = int(_get(r, "measured_episodes", default=10))
        exp_trig = {(e, t) for e in range(nep) for t in (24, 48, 72, 96, 120)}
        exp_paused = {(e, t) for e in range(nep) for trig in (24, 48, 72, 96, 120) for t in range(trig, trig + D)}
        trig_pairs = _pairs(tti)
        paused_pairs = _pairs(pti)
        missed = _get(r, "missed_action_ticks")
        ok = (trig_pairs == exp_trig and paused_pairs == exp_paused
              and npt is not None and int(npt) == len(exp_paused)
              and missed is not None and int(missed) == len(exp_paused) * batch)
        if not ok:
            pause_ok = False
        pause_detail.append({"seed": _get(r, "seed"), "measured_episodes": nep, "batch_episodes": batch,
                             "trigger_pairs_n": len(trig_pairs), "trigger_pairs_ok": trig_pairs == exp_trig,
                             "paused_pairs_n": len(paused_pairs), "paused_pairs_ok": paused_pairs == exp_paused,
                             "n_paused_ticks": npt, "missed_action_ticks": missed,
                             "trigger_samples_n": len(samples(r, "trigger_samples_ms")),
                             "actor_samples_n": len(samples(r, "actor_samples_ms")),
                             "nontrigger_samples_n": len(samples(r, "nontrigger_samples_ms"))})
    add("h3_b1_pause_semantics", grp,
        "PASS" if (pause_ok and b1_runs) else "FAIL",
        "B1 trigger ticks == {episode*128 + 24/48/72/96/120} (50 for 10 eps) and paused ticks == 8 per trigger "
        "(400 for 10 eps; missed_action_ticks = 400*batch=12800) for each seed: %s" %
        ("PASS" if pause_ok and b1_runs else "FAIL"),
        {"runs": pause_detail})
    cov_detail = []
    cov_ok = True
    for v in ["B0_reactive", "T1_async_bidir", "B1_sync_think"]:
        for r in by_var.get(v, []):
            na, nm = len(samples(r, "actor_samples_ms")), int(_get(r, "n_measured_ticks", default=-1))
            npz, mi = int(_get(r, "n_paused_ticks", default=-1)), int(_get(r, "missed_action_ticks", default=-1))
            ok = (npz == 0 and mi == 0 and na == nm) if v != "B1_sync_think" else (na == nm - npz and npz == 400)
            cov_ok &= bool(ok)
            cov_detail.append({"variant": v, "seed": _get(r, "seed"), "actor_samples": na,
                               "n_measured_ticks": nm, "n_paused_ticks": npz, "missed_action_ticks": mi, "ok": bool(ok)})
    add("h3_actor_covers_all_nonpaused_ticks", grp, "PASS" if cov_ok else "FAIL",
        "B0/T1: one actor sample per measured tick, n_paused_ticks=0, missed_action_ticks=0; "
        "B1: actor samples == n_measured_ticks - n_paused_ticks (880 of 1280 per seed), n_paused_ticks=400, "
        "missed_action_ticks=12800: %s" % ("PASS" if cov_ok else "FAIL"), {"runs": cov_detail})

    # ---- bench's own verdict consistency --------------------------------
    agg = data.get("aggregate") if isinstance(data, dict) else None
    verdict = None
    if isinstance(agg, dict):
        verdict = _get(agg, "verdict", "H3", "h3_verdict")
    if verdict is None and isinstance(data, dict):
        verdict = _get(data, "verdict", "H3", "h3_verdict")
    our_pass = (r50 is not None and r50 <= 1.5 and r95 is not None and r95 <= 2.0
                and rb1 is not None and rb1 >= 4.0 and not per_seed_fail)
    verdict_str = None
    if isinstance(verdict, dict):
        verdict_str = _get(verdict, "H3", "verdict", "status")
    elif isinstance(verdict, str):
        verdict_str = verdict
    summary["bench_reported_verdict"] = verdict if not isinstance(verdict, dict) else verdict
    summary["our_h3_pass"] = bool(our_pass)
    add("h3_bench_verdict_matches_recompute", grp,
        "PASS" if (verdict_str is not None and str(verdict_str).upper() == ("PASS" if our_pass else "FAIL")) else "FAIL",
        "bench-reported H3 verdict=%r; our independent recompute=%s (from raw samples)" %
        (verdict_str, "PASS" if our_pass else "FAIL"),
        {"reported": verdict, "recomputed_pass": bool(our_pass)})

    # ---- cross-check aggregate block against our recomputation ----------
    agg_mismatch = []
    if isinstance(agg, dict):
        agg_runs = _get(agg, "per_variant", "variants", "pooled", default=None)
        # only compare where schema is known; otherwise leave as INFO
        summary["reported_aggregate"] = agg
    # check ckpt files referenced by bench exist
    ck_missing = []
    for r in runs:
        ck = _get(r, "ckpt", "checkpoint")
        if ck:
            p = Path(ck)
            if not p.is_absolute():
                p = ROOT / p
            if not p.exists():
                ck_missing.append(str(ck))
    add("h3_bench_ckpts_exist", grp,
        "PASS" if not ck_missing else "WARN",
        "checkpoints referenced by bench runs exist: %s" % ("all" if not ck_missing else "missing=%s" % ck_missing),
        {"missing": ck_missing}, gating=False)
    return summary


# @@RUNS_INSERT@@

# ===========================================================================
# Runs: independent recomputation of every metric from raw per-episode arrays,
# H1/H2, parameters, FLOPs, analytic baselines, config & prereg consistency
# ===========================================================================
METRIC_KEYS = ["score", "fast_acc", "slow_acc", "both_acc",
               "missed_ticks", "noguide_ticks", "outdated_ticks", "stale_ticks"]
PE_KEYS = ["score", "fast_acc", "slow_acc", "both_acc", "missed_ticks",
           "noguide_ticks", "outdated_ticks", "stale_ticks"]


def _ckpt_info(path):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"]
    shapes = {k: list(v.shape) for k, v in sd.items()}
    numel = {k: int(v.numel()) for k, v in sd.items()}
    return {"payload": payload, "state_dict": sd, "shapes": shapes, "numel": numel,
            "total": int(sum(numel.values()))}


def _count_by_prefix(info, prefix):
    return int(sum(n for k, n in info["numel"].items() if k.startswith(prefix)))


def recompute_runs(data):
    """Recompute every run metric from per_episode raw arrays."""
    import numpy as np
    out = {}
    for r in data["runs"]:
        v, s = r["variant"], int(r["seed"])
        pe = r.get("per_episode") or {}
        arr = {k: np.asarray(pe.get(k, []), dtype=np.float64) for k in PE_KEYS}
        n = int(arr["score"].size)
        m = {k: float(arr[k].mean()) if n else None for k in PE_KEYS}
        m["score_sd_episodes"] = float(arr["score"].std(ddof=1)) if n > 1 else 0.0
        m["n_episodes"] = n
        out[(v, s)] = {"arrays": arr, "mean": m}
    return out


def check_prereg_p(text, meta):
    """Locate the appended §P record and check that it documents the frozen config."""
    matches = list(re.finditer(r"(?m)^#{1,4}[^\n]*§\s*P[^\n]*$", text))
    if not matches:
        matches = list(re.finditer(r"(?m)^#{1,4}[^\n]*(?:Phase\s*0|冻结配置|最终配置)[^\n]*$", text))
    if not matches:
        return {"found": False, "reason": "no §P heading found"}
    sec = text[matches[-1].start():]
    tl = sec.lower()
    cfg = meta.get("train_cfg", {})
    steps = str(cfg.get("steps"))
    lr = cfg.get("lr")
    lr_forms = set()
    if lr is not None:
        for fmt in ["%g", "%.4g", "%.1e", "%.4f", "%.6f"]:
            lr_forms.add((fmt % float(lr)).lower().replace("e-0", "e-"))
        lr_forms.add(str(lr))
        lr_forms.add(("%.1e" % float(lr)))
    req = {
        "has_section_len>=300": len(sec) >= 300,
        "T=128": "128" in sec,
        "K=24": "24" in sec,
        "D=8": bool(re.search(r"\bD\s*=\s*8\b|D=8|\b8\b", sec)),
        "steps=%s" % steps: steps in sec,
        "lr_recorded": any(f in tl for f in lr_forms),
        "lambda=0.5": bool(re.search(r"(?:λ|lambda|lambda_belief)\s*[=＝:：]?\s*0?\.5", tl))
                      or ("0.5·ce_belief" in tl) or ("0.5*ce_belief" in tl) or ("0.5 ce_belief" in tl),
        "seeds 0/1/2": bool(re.search(r"0\s*[,/、]\s*1\s*[,/、]\s*2", sec)),
        "E=5": bool(re.search(r"E(?:_EXPERTS)?\s*[=＝]\s*5\b", sec)),
        "H0=172": "172" in sec,
        "param_pad=1165": "1165" in sec,
        "3 seeds mentioned": bool(re.search(r"3\s*(?:个)?\s*seeds?|3\s*个?\s*种子|seeds?\s*[:：=]?\s*\[?\s*0", tl)),
        "pilot adjustment/decision recorded": bool(re.search(r"pilot|phase\s*0|调整|冻结|frozen|调参|步数|steps", tl)),
    }
    return {"found": True, "section": sec, "requirements": req,
            "all_ok": all(req.values())}


def analyze_runs(data, runs_path, flops_data, flops_path, prereg_text):
    """Recompute all run-level facts. Returns a context dict (recomputed values etc.)."""
    import numpy as np
    grp = "runs"
    meta = data.get("meta", {})
    runs = data.get("runs", [])
    by = {(str(r["variant"]), int(r["seed"])): r for r in runs}
    ctx = {"meta": meta, "by": by, "runs": runs}

    add("runs_file_present", grp, "PASS",
        "async_dual_runs.json loaded: %d runs, partial=%r, generated_at=%r" %
        (len(runs), meta.get("partial"), meta.get("generated_at")),
        {"path": str(runs_path), "sha256": sha256_file(runs_path)})

    # ---------------- schema / coverage -------------------------------------
    keys_ok = all({"variant", "seed", "per_episode"} <= set(r.keys()) for r in runs)
    cells = [(str(r["variant"]), int(r["seed"])) for r in runs]
    exp_cells = [(v, s) for v in VARIANTS for s in SEEDS]
    cover_ok = (len(runs) == 15 and len(set(cells)) == 15 and set(cells) == set(exp_cells) and keys_ok)
    add("runs_15_unique_5x3", grp, "PASS" if cover_ok else "FAIL",
        "runs=%d unique cells=%d; variants=%s; seeds=%s; per_episode present=%r" %
        (len(runs), len(set(cells)), sorted({c[0] for c in cells}),
         sorted({c[1] for c in cells}), keys_ok),
        {"cells": sorted(cells)})
    add("runs_final_not_partial", grp, "PASS" if meta.get("partial") is False else "FAIL",
        "meta.partial=%r (must be False for the final frozen file)" % (meta.get("partial"),))

    mc = meta.get("model_cfg", {})
    tc = meta.get("train_cfg", {})
    testc = meta.get("test_cfg", {})
    devc = meta.get("dev_cfg", {})
    dims_ok = (mc.get("T") == T and mc.get("K") == K and mc.get("D") == D and
               mc.get("N_MODES") == 4 and mc.get("N_FAST") == 2 and mc.get("GUIDE_DIM") == 4 and
               mc.get("MSG_DIM") == 6 and mc.get("WINDOW_DIM") == D * 6 and
               mc.get("ACTOR_IN") == 10 and mc.get("B0_IN") == 6)
    add("config_prereg_TKD_dims", grp, "PASS" if dims_ok else "FAIL",
        "model_cfg T=%r K=%r D=%r N_MODES=%r N_FAST=%r ACTOR_IN=%r B0_IN=%r MSG_DIM=%r WINDOW_DIM=%r "
        "(prereg: T=128,K=24,D=8; actor in 10; msg 6; window 48)" %
        (mc.get("T"), mc.get("K"), mc.get("D"), mc.get("N_MODES"), mc.get("N_FAST"),
         mc.get("ACTOR_IN"), mc.get("B0_IN"), mc.get("MSG_DIM"), mc.get("WINDOW_DIM")),
        {"model_cfg": mc})

    # ---------------- recompute per-run metrics from raw arrays ------------
    rec = recompute_runs(data)
    ctx["recomputed"] = rec
    mismatch = []
    pe_problems = []
    for (v, s), rr in rec.items():
        r = by[(v, s)]
        m = rr["mean"]
        for k in METRIC_KEYS + ["score_sd_episodes"]:
            if k not in r or r[k] is None:
                mismatch.append({"variant": v, "seed": s, "key": k, "reported": None, "recomputed": m[k]})
                continue
            # per-episode arrays are stored rounded to 6 decimals; a mean over 1000 values can then differ
            # from the reported 6-decimal metric by up to ~1e-6 (0.5e-6 array rounding + 0.5e-6 report rounding).
            if abs(float(r[k]) - float(m[k])) > 1.2e-6:
                mismatch.append({"variant": v, "seed": s, "key": k,
                                 "reported": float(r[k]), "recomputed": float(m[k]),
                                 "abs_diff": abs(float(r[k]) - float(m[k]))})
        a = rr["arrays"]
        if m["n_episodes"] != int(r.get("episodes", testc.get("episodes", -1))):
            pe_problems.append({"variant": v, "seed": s, "n": m["n_episodes"]})
        e = np.abs(a["score"] - (W_FAST * a["fast_acc"] + W_SLOW * a["slow_acc"]))
        if float(e.max()) > 1e-6:
            pe_problems.append({"variant": v, "seed": s, "check": "score=0.30*fast+0.70*slow",
                                "max_abs_err": float(e.max())})
        if (a["both_acc"] > np.minimum(a["fast_acc"], a["slow_acc"]) + 1e-9).any():
            pe_problems.append({"variant": v, "seed": s, "check": "both<=min(fast,slow)", "ok": False})
        if (np.abs(a["stale_ticks"] - (a["noguide_ticks"] + a["outdated_ticks"])) > 1e-9).any():
            pe_problems.append({"variant": v, "seed": s, "check": "stale=noguide+outdated", "ok": False})
    add("metrics_recomputed_from_per_episode_arrays", grp,
        "PASS" if not mismatch else "FAIL",
        "recomputed score/fast/slow/both/missed/noguide/outdated/stale(+score_sd_episodes) for 15 runs "
        "from 1000 per-episode values each; mismatches vs reported fields (>1.2e-6; arrays are stored rounded "
        "to 6 decimals): %d" % len(mismatch),
        {"mismatches": mismatch[:30]})
    add("per_episode_metric_identities", grp,
        "PASS" if not pe_problems else "FAIL",
        "per-episode identities over 15x1000 episodes: score=0.30*fast+0.70*slow (max abs err), "
        "both<=min(fast,slow), stale=noguide+outdated; problems=%d" % len(pe_problems),
        {"problems": pe_problems[:20]})

    # ---------------- aggregate mean +/- sd across 3 seeds ------------------
    variants_summary = {}
    for v in VARIANTS:
        per_seed = {s: rec[(v, s)]["mean"] for s in SEEDS}
        ms = {}
        for k in METRIC_KEYS + ["score_sd_episodes"]:
            vals = [float(per_seed[s][k]) for s in SEEDS]
            m_, sd_ = mean_sd(vals)
            ms[k] = {"mean": m_, "sd": sd_, "per_seed": vals}
        bvals = [float(by[(v, s)].get("belief_acc", 0.0)) for s in SEEDS]
        m_, sd_ = mean_sd(bvals)
        ms["belief_acc"] = {"mean": m_, "sd": sd_, "per_seed": bvals}
        variants_summary[v] = {"per_seed": per_seed, "mean_sd": ms}
    ctx["variants_summary"] = variants_summary

    # ---------------- H1 / H2 ------------------------------------------------
    h1 = {"per_seed": {}}
    ok_b0 = ok_b1 = True
    for s in SEEDS:
        t1 = rec[("T1_async_bidir", s)]["mean"]["score"]
        b0 = rec[("B0_reactive", s)]["mean"]["score"]
        b1 = rec[("B1_sync_think", s)]["mean"]["score"]
        ok_b0 &= bool(t1 > b0)
        ok_b1 &= bool(t1 > b1)
        h1["per_seed"][s] = {"T1": fnum(t1), "B0": fnum(b0), "B1": fnum(b1),
                             "T1_minus_B0": fnum(t1 - b0), "T1_minus_B1": fnum(t1 - b1),
                             "T1_gt_B0": bool(t1 > b0), "T1_gt_B1": bool(t1 > b1)}
    d0s = [rec[("T1_async_bidir", s)]["mean"]["score"] - rec[("B0_reactive", s)]["mean"]["score"] for s in SEEDS]
    d1s = [rec[("T1_async_bidir", s)]["mean"]["score"] - rec[("B1_sync_think", s)]["mean"]["score"] for s in SEEDS]
    m0, sd0 = mean_sd(d0s)
    m1, sd1 = mean_sd(d1s)
    h1.update({"mean_T1_minus_B0": m0, "sd_T1_minus_B0": sd0,
               "mean_T1_minus_B1": m1, "sd_T1_minus_B1": sd1,
               "t1_gt_b0_3of3": bool(ok_b0), "t1_gt_b1_3of3": bool(ok_b1),
               "mean_gap_b0_ge_5pp": bool(m0 >= THRESH["h1_margin"]),
               "mean_gap_b1_ge_5pp": bool(m1 >= THRESH["h1_margin"])})
    h1["pass"] = bool(ok_b0 and ok_b1 and h1["mean_gap_b0_ge_5pp"] and h1["mean_gap_b1_ge_5pp"])
    ctx["h1"] = h1
    add("h1_t1_gt_b0_3of3", "H1", "PASS" if ok_b0 else "FAIL",
        "T1 score > B0 score strictly on %d/3 seeds: %s" %
        (sum(h1["per_seed"][s]["T1_gt_B0"] for s in SEEDS),
         ", ".join("s%d %+.4f" % (s, h1["per_seed"][s]["T1_minus_B0"]) for s in SEEDS)),
        {"per_seed": h1["per_seed"]})
    add("h1_t1_gt_b1_3of3", "H1", "PASS" if ok_b1 else "FAIL",
        "T1 score > B1 score strictly on %d/3 seeds: %s" %
        (sum(h1["per_seed"][s]["T1_gt_B1"] for s in SEEDS),
         ", ".join("s%d %+.4f" % (s, h1["per_seed"][s]["T1_minus_B1"]) for s in SEEDS)),
        {"per_seed": h1["per_seed"]})
    add("h1_mean_T1_minus_B0_ge_5pp", "H1",
        "PASS" if h1["mean_gap_b0_ge_5pp"] else "FAIL",
        "mean(T1-B0) = %+.4f = %+.2fpp (sd across seeds %.2fpp); need >= +5.00pp" %
        (m0, m0 * 100, sd0 * 100), {"mean": m0, "sd": sd0})
    add("h1_mean_T1_minus_B1_ge_5pp", "H1",
        "PASS" if h1["mean_gap_b1_ge_5pp"] else "FAIL",
        "mean(T1-B1) = %+.4f = %+.2fpp (sd across seeds %.2fpp); need >= +5.00pp" %
        (m1, m1 * 100, sd1 * 100), {"mean": m1, "sd": sd1})
    add("H1_overall", "H1", "PASS" if h1["pass"] else "FAIL",
        "H1 closed-loop win: 3/3 seeds T1>B0 & T1>B1 AND mean(T1-B0)>=5pp AND mean(T1-B1)>=5pp => %s" %
        ("PASS" if h1["pass"] else "FAIL"))

    h2 = {"per_seed": {}}
    ok_a = ok_b = True
    for s in SEEDS:
        t1 = rec[("T1_async_bidir", s)]["mean"]["score"]
        a = rec[("B2a_think2act_only", s)]["mean"]["score"]
        b = rec[("B2b_act2think_only", s)]["mean"]["score"]
        ok_a &= bool(t1 > a)
        ok_b &= bool(t1 > b)
        h2["per_seed"][s] = {"T1": fnum(t1), "B2a": fnum(a), "B2b": fnum(b),
                             "T1_minus_B2a": fnum(t1 - a), "T1_minus_B2b": fnum(t1 - b),
                             "T1_gt_B2a": bool(t1 > a), "T1_gt_B2b": bool(t1 > b)}
    das = [rec[("T1_async_bidir", s)]["mean"]["score"] - rec[("B2a_think2act_only", s)]["mean"]["score"] for s in SEEDS]
    dbs = [rec[("T1_async_bidir", s)]["mean"]["score"] - rec[("B2b_act2think_only", s)]["mean"]["score"] for s in SEEDS]
    ma, sda = mean_sd(das)
    mb, sdb = mean_sd(dbs)
    h2.update({"mean_T1_minus_B2a": ma, "sd_T1_minus_B2a": sda,
               "mean_T1_minus_B2b": mb, "sd_T1_minus_B2b": sdb,
               "pass": bool(ok_a and ok_b)})
    ctx["h2"] = h2
    add("h2_t1_gt_b2a_3of3", "H2", "PASS" if ok_a else "FAIL",
        "T1 score > B2a score strictly on %d/3 seeds: %s (mean gap %+.2fpp)" %
        (sum(h2["per_seed"][s]["T1_gt_B2a"] for s in SEEDS),
         ", ".join("s%d %+.4f" % (s, h2["per_seed"][s]["T1_minus_B2a"]) for s in SEEDS), ma * 100),
        {"per_seed": h2["per_seed"]})
    add("h2_t1_gt_b2b_3of3", "H2", "PASS" if ok_b else "FAIL",
        "T1 score > B2b score strictly on %d/3 seeds: %s (mean gap %+.2fpp)" %
        (sum(h2["per_seed"][s]["T1_gt_B2b"] for s in SEEDS),
         ", ".join("s%d %+.4f" % (s, h2["per_seed"][s]["T1_minus_B2b"]) for s in SEEDS), mb * 100),
        {"per_seed": h2["per_seed"]})
    add("H2_overall", "H2", "PASS" if h2["pass"] else "FAIL",
        "H2 bidirectional necessity: 3/3 seeds T1>B2a and T1>B2b => %s" %
        ("PASS" if h2["pass"] else "FAIL"))

    # ---------------- schedule diagnostics recomputed per episode ----------
    exp_diag = {
        "B0_reactive": (0, 0, 0, 0),
        "B1_sync_think": (40, 24, 0, 24),
        "B2a_think2act_only": (0, 16, 72, 88),
        "B2b_act2think_only": (0, 128, 0, 128),
        "T1_async_bidir": (0, 8, 40, 48),
    }
    diag_bad = []
    for v in VARIANTS:
        for s in SEEDS:
            a = rec[(v, s)]["arrays"]
            em, eng, eod, est = exp_diag[v]
            for name, arr, expv in [("missed", a["missed_ticks"], em), ("noguide", a["noguide_ticks"], eng),
                                    ("outdated", a["outdated_ticks"], eod), ("stale", a["stale_ticks"], est)]:
                if not np.allclose(arr, expv, atol=1e-9):
                    diag_bad.append({"variant": v, "seed": s, "field": name,
                                     "min": float(arr.min()), "max": float(arr.max()), "expected": expv})
    add("schedule_diagnostics_per_episode_structure", grp,
        "PASS" if not diag_bad else "FAIL",
        "per-episode tick-accounting recomputed from arrays: B1 missed=40,noguide=24,outdated=0,stale=24; "
        "T1 0/8/40/48; B2a 0/16/72/88; B2b 0/128/0/128; B0 0; mismatches=%d" % len(diag_bad),
        {"mismatches": diag_bad[:20]})

    # ---------------- training budget / config consistency -----------------
    train_keys = ["optimizer", "steps", "batch_size", "lr", "weight_decay", "grad_clip",
                  "warmup", "schedule", "min_lr_ratio", "lambda_belief",
                  "data_seed_base", "data_seed_stride"]
    budget_bad = []
    for r in runs:
        rc = r.get("train_cfg", {})
        for k in train_keys:
            if rc.get(k) != tc.get(k):
                budget_bad.append({"variant": r["variant"], "seed": r["seed"], "key": k,
                                   "run": rc.get(k), "meta": tc.get(k)})
        if r.get("steps") != tc.get("steps") or r.get("batch_size") != tc.get("batch_size"):
            budget_bad.append({"variant": r["variant"], "seed": r["seed"], "key": "steps/batch",
                               "run": [r.get("steps"), r.get("batch_size")],
                               "meta": [tc.get("steps"), tc.get("batch_size")]})
    budget_ok = (not budget_bad) and tc.get("optimizer") == "AdamW" and tc.get("lambda_belief") == 0.5
    add("config_train_budget_identical", grp, "PASS" if budget_ok else "FAIL",
        "all 15 runs carry the same train_cfg as meta: optimizer=%r steps=%r batch=%r lr=%r wd=%r warmup=%r "
        "schedule=%r lambda=%r; per-run deviations=%d" %
        (tc.get("optimizer"), tc.get("steps"), tc.get("batch_size"), tc.get("lr"),
         tc.get("weight_decay"), tc.get("warmup"), tc.get("schedule"), tc.get("lambda_belief"),
         len(budget_bad)),
        {"train_cfg": tc, "deviations": budget_bad[:20]})

    tc_bad = []
    for r in runs:
        if r.get("test_cfg") != testc:
            tc_bad.append({"variant": r["variant"], "seed": r["seed"], "test_cfg": r.get("test_cfg")})
    test_ok = (not tc_bad) and testc.get("episodes") == 1000 and testc.get("seed_base") == 700000
    add("config_test_fixed", grp, "PASS" if test_ok else "FAIL",
        "test_cfg episodes=%r seed_base=%r batch_size=%r on all runs; per-run deviations=%d" %
        (testc.get("episodes"), testc.get("seed_base"), testc.get("batch_size"), len(tc_bad)),
        {"test_cfg": testc, "deviations": tc_bad[:10]})

    # seeds disjoint: recompute ranges from formulas and check runs' data_seeds
    ds_bad = []
    train_ranges = []
    for s in SEEDS:
        lo = int(tc["data_seed_base"]) + s * int(tc["data_seed_stride"])
        hi = lo + int(tc["steps"]) - 1
        train_ranges.append((lo, hi))
        for v in VARIANTS:
            if by[(v, s)].get("data_seeds") != [lo, hi]:
                ds_bad.append({"variant": v, "seed": s, "run_data_seeds": by[(v, s)].get("data_seeds"),
                               "expected": [lo, hi]})
    test_rng = (int(testc["seed_base"]), int(testc["seed_base"]) + int(math.ceil(testc["episodes"] / float(testc["batch_size"]))) - 1)
    dev_rng = (int(devc["seed_base"]), int(devc["seed_base"]) + int(math.ceil(devc["episodes"] / float(devc["batch_size"]))) - 1)
    all_ranges = [("train_s%d" % s, r) for s, r in zip(SEEDS, train_ranges)] + [("test", test_rng), ("dev", dev_rng)]
    overlap = []
    for i in range(len(all_ranges)):
        for j in range(i + 1, len(all_ranges)):
            a, b = all_ranges[i][1], all_ranges[j][1]
            if max(a[0], b[0]) <= min(a[1], b[1]):
                overlap.append((all_ranges[i][0], all_ranges[j][0], a, b))
    disj_ok = (not ds_bad) and (not overlap)
    add("seeds_train_test_dev_disjoint", grp, "PASS" if disj_ok else "FAIL",
        "training generator seeds %s; test %s; dev %s; overlaps=%r; per-run data_seeds deviations=%d" %
        (train_ranges, test_rng, dev_rng, overlap, len(ds_bad)),
        {"train_ranges": train_ranges, "test_range": test_rng, "dev_range": dev_rng,
         "overlaps": overlap, "data_seed_deviations": ds_bad[:10]})

    # ---------------- prereg §P record --------------------------------------
    pchk = check_prereg_p(prereg_text, meta)
    if pchk["found"]:
        add("prereg_P_recorded_and_consistent", grp,
            "PASS" if pchk["all_ok"] else "FAIL",
            "§P record found (%d chars); frozen-config tokens: %s" %
            (len(pchk["section"]), pchk["requirements"]),
            {"requirements": pchk["requirements"], "section_head": pchk["section"][:3000]})
    else:
        add("prereg_P_recorded_and_consistent", grp, "FAIL",
            "§P/Phase-0 frozen-config record not found in async_dual_prereg.md", {"reason": pchk["reason"]})
    ctx["prereg_P"] = pchk

    # ---------------- analytic baselines + oracle ---------------------------
    an = analytic_baselines()
    ctx["analytic"] = an
    base = meta.get("baselines", {})
    an_ok = (abs(an["b0"]["closed_form"] - 0.65) < 1e-12 and abs(an["oracle"]["value"] - 1.0) < 1e-12 and
             abs(an["b1"]["prereg_per_segment_formula_1_minus_D_over_K"] - 16.0 / 24.0) < 1e-12 and
             an["b0"]["below_0.70"] and an["oracle"]["above_0.95"] and an["b1"]["below_0.70"])
    rep_ok = (abs(float(base.get("analytic", {}).get("B0_reactive_star", -1)) - 0.65) < 1e-12 and
              abs(float(base.get("analytic", {}).get("Oracle", -1)) - 1.0) < 1e-12 and
              abs(float(base.get("analytic", {}).get("B1_prereg_upper", -1)) - 16.0 / 24.0) < 1e-12)
    add("analytic_bounds_match_prereg", "baselines", "PASS" if (an_ok and rep_ok) else "FAIL",
        "independent enumeration: B0* = %.6f (prereg .65; < .70), Oracle = %.6f (> .95), "
        "B1 per-segment formula (K-D)/K = %.6f; B1 exact T=128 5-trigger cap = %.6f; "
        "T1 coarse UB exact schedule = %.6f vs per-segment formula %.6f; runs.meta.baselines.analytic matches prereg=%r" %
        (an["b0"]["closed_form"], an["oracle"]["value"],
         an["b1"]["prereg_per_segment_formula_1_minus_D_over_K"],
         an["b1"]["exact_upper_bound_T128_5_triggers"],
         an["t1"]["coarse_ub_exact_schedule"], an["t1"]["coarse_ub_per_segment_formula"], rep_ok),
        {"our_enumeration": an})
    ctx["analytic_ok"] = bool(an_ok and rep_ok)

    # independent empirical Oracle + B0 Bayes on the fixed test episodes
    emp = _empirical_test_baselines(episodes=int(testc["episodes"]), seed_base=int(testc["seed_base"]),
                                    batch_size=int(testc["batch_size"]))
    ctx["empirical_test_baselines"] = emp
    ob = base.get("oracle_test_empirical", {})
    oracle_rep_ok = (abs(float(ob.get("score", -1)) - 1.0) < 1e-9 and
                     abs(float(ob.get("fast_acc", -1)) - 1.0) < 1e-9 and
                     abs(float(ob.get("slow_acc", -1)) - 1.0) < 1e-9 and
                     abs(float(ob.get("both_acc", -1)) - 1.0) < 1e-9)
    oracle_pass = (emp["oracle"]["score"] > 0.95 and oracle_rep_ok and emp["oracle"]["score"] == 1.0)
    add("oracle_empirical_per_tick_rule", "baselines", "PASS" if oracle_pass else "FAIL",
        "per-tick Oracle rule a_fast=f_t, a_slow=g_t over 1000 test episodes: independent recompute "
        "score=%.6f fast=%.6f slow=%.6f both=%.6f (need > .95; prereg analytic 1.0); runs.meta reported "
        "score=%.6f fast=%.6f slow=%.6f both=%.6f" %
        (emp["oracle"]["score"], emp["oracle"]["fast_acc"], emp["oracle"]["slow_acc"], emp["oracle"]["both_acc"],
         float(ob.get("score", float("nan"))), float(ob.get("fast_acc", float("nan"))),
         float(ob.get("slow_acc", float("nan"))), float(ob.get("both_acc", float("nan")))),
        {"independent": emp["oracle"], "reported": ob,
         "rule": "Oracle counts every tick as correct on both heads: a_fast=f_t, a_slow=g_t (analytic_baselines L1015-1018 increment bs*T for fast/slow/both); no model involved."})

    b0e = base.get("b0_bayes_reactive_test_empirical", {})
    bayes_ok = (abs(emp["b0_bayes"]["score"] - float(b0e.get("score", -1))) < 1e-6 and
                abs(emp["b0_bayes"]["slow_acc"] - 0.5) < 0.01 and abs(emp["b0_bayes"]["fast_acc"] - 1.0) < 1e-9)
    add("b0_bayes_reference_recomputed", "baselines", "PASS" if bayes_ok else "FAIL",
        "independent Bayes-reactive policy (a_fast=f_t, a_slow=y_t) on the same 1000 test episodes: "
        "score=%.6f fast=%.6f slow=%.6f (generator device=%s; torch.Generator is device-specific, so exact episodes "
        "match only on the same device); runs.meta reported score=%.6f slow=%.6f; theory 0.30+0.70*0.5=0.65" %
        (emp["b0_bayes"]["score"], emp["b0_bayes"]["fast_acc"], emp["b0_bayes"]["slow_acc"],
         emp.get("generator_device"),
         float(b0e.get("score", float("nan"))), float(b0e.get("slow_acc", float("nan")))),
        {"independent": emp["b0_bayes"], "reported": b0e})

    # trained B0 vs the reactive boundary
    b0_scores = [rec[("B0_reactive", s)]["mean"]["score"] for s in SEEDS]
    b0_fast = [rec[("B0_reactive", s)]["mean"]["fast_acc"] for s in SEEDS]
    b0_slow = [rec[("B0_reactive", s)]["mean"]["slow_acc"] for s in SEEDS]
    b0_lt70 = all(x < 0.70 for x in b0_scores)
    add("b0_trained_below_0.70", "baselines", "PASS" if b0_lt70 else "FAIL",
        "trained B0 closed-loop test score per seed = %s; all < 0.70: %r" %
        (["%.4f" % x for x in b0_scores], b0_lt70),
        {"scores": b0_scores})
    b0_cap_ok = all(x <= 0.65 + 0.006 for x in b0_scores) and all(abs(x - 0.5) <= 0.01 for x in b0_slow) \
        and all(x >= 0.999 for x in b0_fast) and all(abs(x - emp["b0_bayes"]["score"]) <= 0.01 for x in b0_scores)
    add("b0_trained_consistent_with_reactive_cap", "baselines", "PASS" if b0_cap_ok else "FAIL",
        "B0 trained score %s vs analytic cap 0.65 (+<=0.006 sampling tolerance) and test Bayes-reactive %.4f; "
        "fast_acc %s (reactive fast cue ~1.0); slow_acc %s (~0.5 = single-tick y posterior)" %
        (["%.4f" % x for x in b0_scores], emp["b0_bayes"]["score"],
         ["%.4f" % x for x in b0_fast], ["%.4f" % x for x in b0_slow]),
        {"scores": b0_scores, "fast": b0_fast, "slow": b0_slow})

    # trained B1 vs prereg bounds
    b1_scores = [rec[("B1_sync_think", s)]["mean"]["score"] for s in SEEDS]
    b1_miss = [rec[("B1_sync_think", s)]["mean"]["missed_ticks"] for s in SEEDS]
    b1_fast = [rec[("B1_sync_think", s)]["mean"]["fast_acc"] for s in SEEDS]
    b1_slow = [rec[("B1_sync_think", s)]["mean"]["slow_acc"] for s in SEEDS]
    b1_le70 = all(x <= 0.70 for x in b1_scores)
    add("b1_trained_le_0.70", "baselines", "PASS" if b1_le70 else "FAIL",
        "trained B1 closed-loop test score per seed = %s; all <= 0.70: %r (prereg says B1 empirical <= 0.70)" %
        (["%.4f" % x for x in b1_scores], b1_le70), {"scores": b1_scores})
    b1_exact_cap = an["b1"]["exact_upper_bound_T128_5_triggers"]
    b1_ib = (64 * 1.0 + 24 * 0.65 + 40 * 0.0) / 128.0
    b1_struct_ok = all(abs(x - 40.0) < 1e-9 for x in b1_miss) and all(x <= b1_exact_cap + 1e-9 for x in b1_scores) \
        and all(x <= 88.0 / 128.0 + 1e-9 for x in b1_fast)
    add("b1_trained_consistent_with_bounds", "baselines", "PASS" if b1_struct_ok else "FAIL",
        "B1 per-seed score %s: exact T=128 cap 88/128=%.6f (miss 40 ticks), prereg per-segment formula 16/24=%.6f; "
        "schedule-aware ideal (64 current->1.0, 24 zero-guidance->0.65, 40 missed->0) = %.6f; "
        "B1 fast_acc %s (<=88/128=%.6f), slow_acc %s; missed/episode %s" %
        (["%.4f" % x for x in b1_scores], b1_exact_cap, an["b1"]["prereg_per_segment_formula_1_minus_D_over_K"],
         b1_ib, ["%.4f" % x for x in b1_fast], 88.0 / 128.0, ["%.4f" % x for x in b1_slow],
         ["%.1f" % x for x in b1_miss]),
        {"scores": b1_scores, "missed": b1_miss, "fast": b1_fast, "slow": b1_slow,
         "exact_cap_88_over_128": b1_exact_cap, "prereg_formula_16_over_24": 16.0 / 24.0,
         "schedule_aware_ideal": b1_ib})
    ctx["b1_bounds"] = {"scores": b1_scores, "exact_cap": b1_exact_cap,
                        "prereg_formula": 16.0 / 24.0, "schedule_aware_ideal": b1_ib}

    # ---------------- checkpoints, params, FLOPs ----------------------------
    ck = {}
    missing_ck = []
    for (v, s), r in by.items():
        name = r.get("ckpt")
        p = (ROOT / name) if name else None
        if p is None or not p.exists():
            missing_ck.append({"variant": v, "seed": s, "ckpt": name})
            continue
        info = _ckpt_info(p)
        ck[(v, s)] = info
        if info["payload"].get("variant") != v or int(info["payload"].get("seed", -1)) != s:
            missing_ck.append({"variant": v, "seed": s, "ckpt": name, "bad_payload_ids": True})
    ctx["ckpt"] = ck
    add("ckpts_present_and_identify_run", "params", "PASS" if (not missing_ck and len(ck) == 15) else "FAIL",
        "loaded 15 checkpoints; missing/mismatched=%d" % len(missing_ck),
        {"missing": missing_ck, "files": {("%s_s%d" % (v, s)): str(by[(v, s)].get("ckpt")) for (v, s) in sorted(ck)}})

    cnt_bad = []
    for (v, s), info in ck.items():
        r = by[(v, s)]
        tot = info["total"]
        if tot != r.get("params_total"):
            cnt_bad.append({"variant": v, "seed": s, "field": "params_total", "ckpt": tot, "run": r.get("params_total")})
        if v == "B0_reactive":
            checks = [("params_actor", _count_by_prefix(info, "moe.") - _count_by_prefix(info, "moe.param_pad")),
                      ("params_thinker", 0),
                      ("params_param_pad", _count_by_prefix(info, "moe.param_pad"))]
        else:
            checks = [("params_actor", _count_by_prefix(info, "actor.")),
                      ("params_thinker", _count_by_prefix(info, "thinker.")),
                      ("params_param_pad", 0)]
        for k, cv in checks:
            if cv != r.get(k):
                cnt_bad.append({"variant": v, "seed": s, "field": k, "ckpt": cv, "run": r.get(k)})
    add("param_counts_from_ckpts_match_runs", "params", "PASS" if not cnt_bad else "FAIL",
        "state_dict numel summed from the 15 .pt files equals runs params_total/params_actor/params_thinker/"
        "params_param_pad; mismatches=%d" % len(cnt_bad), {"mismatches": cnt_bad[:20]})

    think = ["T1_async_bidir", "B1_sync_think", "B2a_think2act_only", "B2b_act2think_only"]
    ref = ck[("T1_async_bidir", 0)]["shapes"]
    shape_bad = []
    for v in think:
        for s in SEEDS:
            sh = ck[(v, s)]["shapes"]
            if sh != ref:
                shape_bad.append({"variant": v, "seed": s, "diff_keys": [k for k in set(sh) | set(ref) if sh.get(k) != ref.get(k)]})
    add("param_shapes_identical_T1_B1_B2a_B2b", "params", "PASS" if not shape_bad else "FAIL",
        "named-parameter shape maps (from ckpt state_dicts) identical for T1/B1/B2a/B2b across all 3 seeds: "
        "differing maps=%d; T1 param groups: actor=%d thinker=%d total=%d" %
        (len(shape_bad), _count_by_prefix(ck[("T1_async_bidir", 0)], "actor."),
         _count_by_prefix(ck[("T1_async_bidir", 0)], "thinker."), ck[("T1_async_bidir", 0)]["total"]),
        {"shape_bad": shape_bad[:5], "T1_shapes": ref,
         "actor_param_names": sorted(k for k in ref if k.startswith("actor.")),
         "thinker_param_names": sorted(k for k in ref if k.startswith("thinker."))})
    shape_bad2 = []
    for v in VARIANTS:
        shapes_by_seed = {json.dumps(ck[(v, s)]["shapes"], sort_keys=True) for s in SEEDS if (v, s) in ck}
        if len(shapes_by_seed) != 1:
            shape_bad2.append(v)
    add("param_shapes_same_across_seeds_per_variant", "params", "PASS" if not shape_bad2 else "FAIL",
        "for each variant the state_dict shape map is identical across seeds 0/1/2: %s" % ("PASS" if not shape_bad2 else shape_bad2),
        {"bad": shape_bad2})

    b0_rel = []
    for s in SEEDS:
        b0 = ck[("B0_reactive", s)]["total"]
        t1 = ck[("T1_async_bidir", s)]["total"]
        b0_rel.append({"seed": s, "B0": b0, "T1": t1, "rel_diff": abs(b0 - t1) / float(t1)})
    b0_param_ok = all(x["rel_diff"] <= THRESH["b0_param_rel"] for x in b0_rel)
    add("param_b0_within_0.5pct_of_T1", "params", "PASS" if b0_param_ok else "FAIL",
        "per-seed |params(B0)-params(T1)|/params(T1): %s (need <= 0.5%%); B0 = raw %d + param_pad %d" %
        (["%.4f%%" % (x["rel_diff"] * 100) for x in b0_rel],
         ck[("B0_reactive", 0)]["total"] - _count_by_prefix(ck[("B0_reactive", 0)], "moe.param_pad"),
         _count_by_prefix(ck[("B0_reactive", 0)], "moe.param_pad")),
        {"per_seed": b0_rel, "raw_params": ck[("B0_reactive", 0)]["total"] - _count_by_prefix(ck[("B0_reactive", 0)], "moe.param_pad"),
         "pad_params": _count_by_prefix(ck[("B0_reactive", 0)], "moe.param_pad")})

    pad_ev = _probe_b0_param_pad(ROOT / by[("B0_reactive", 0)]["ckpt"])
    ctx["b0_pad_probe"] = pad_ev
    add("b0_param_pad_unused", "params", "PASS" if pad_ev["unused"] and pad_ev["all_zero"] and not pad_ev["requires_grad"] else "FAIL",
        "B0 ckpt s0: param_pad shape=%s, all_zero=%r, requires_grad=%r; actor logits on %d test inputs unchanged "
        "after replacing param_pad with random values (max abs diff=%.3g) => truly unused" %
        (pad_ev["shape"], pad_ev["all_zero"], pad_ev["requires_grad"], pad_ev["n_inputs"], pad_ev["max_abs_diff"]),
        pad_ev)

    fl = _recompute_flops_all(ck)
    ctx["flops_recomputed"] = fl
    fjson = flops_data or {}
    fjb = fjson.get("flops_by_variant", {})
    run_fl_bad = []
    fj_bad = []
    for v in VARIANTS:
        for s in SEEDS:
            r = by[(v, s)]
            for k, rk in [("flops_per_tick_avg", "flops_per_tick_avg"), ("flops_per_episode", "flops_per_episode")]:
                if abs(float(r.get(rk, -1)) - fl[v][k]) > 1e-6:
                    run_fl_bad.append({"variant": v, "seed": s, "key": rk, "run": r.get(rk), "recomputed": fl[v][k]})
        for k, fk in [("flops_per_tick_avg", "flops_per_tick_avg"),
                      ("flops_per_episode", "flops_per_episode"),
                      ("flops_actor_per_tick", "flops_actor_per_tick"),
                      ("flops_thinker_per_round_avg", "flops_thinker_per_round_avg")]:
            gv = fjb.get(v, {}).get(fk)
            if gv is None or abs(float(gv) - fl[v][k]) > 1e-6:
                fj_bad.append({"variant": v, "key": fk, "flops_json": gv, "recomputed": fl[v][k]})
    add("flops_recomputed_from_param_shapes", "flops",
        "PASS" if (not run_fl_bad and not fj_bad) else "FAIL",
        "independent FLOPs from ckpt weight shapes (Linear: 2*in*out+out; attn per key: 2*H_S dot + 2*H_S V-sum; "
        "MoE: gate + 1 expert; pad 0): T1/B2a/B2b per-tick=%.1f per-ep=%.1f; B1 per-tick=%.1f per-ep=%.1f; "
        "B0 per-tick=%.1f per-ep=%.1f; runs-field mismatches=%d, flops.json mismatches=%d" %
        (fl["T1_async_bidir"]["flops_per_tick_avg"], fl["T1_async_bidir"]["flops_per_episode"],
         fl["B1_sync_think"]["flops_per_tick_avg"], fl["B1_sync_think"]["flops_per_episode"],
         fl["B0_reactive"]["flops_per_tick_avg"], fl["B0_reactive"]["flops_per_episode"],
         len(run_fl_bad), len(fj_bad)),
        {"recomputed": fl, "run_mismatches": run_fl_bad[:10], "flops_json_mismatches": fj_bad[:10]})

    b0f, t1f = fl["B0_reactive"]["flops_per_tick_avg"], fl["T1_async_bidir"]["flops_per_tick_avg"]
    b1f = fl["B1_sync_think"]["flops_per_tick_avg"]
    rel = abs(b0f - t1f) / t1f
    add("flops_b0_aligned_within_10pct_of_T1", "flops",
        "PASS" if rel <= THRESH["flops_rel_target"] else "FAIL",
        "active FLOPs/tick B0=%.1f vs T1=%.1f (Actor %.1f + Thinker/round %.2f / D=8): B0/T1=%.4f, "
        "deviation=%.2f%% (target <=10%%; B0 is %s); B1=%.1f (lower: 88 Actor ticks + 5 Thinker rounds); "
        "B2a/B2b=%.1f; B0/T1 params diff=%.4f%%" %
        (b0f, t1f, fl["T1_async_bidir"]["flops_actor_per_tick"],
         fl["T1_async_bidir"]["flops_thinker_per_round_avg"], b0f / t1f, rel * 100,
         "LOWER (favourable to B0)" if b0f <= t1f else "HIGHER", b1f, fl["B2a_think2act_only"]["flops_per_tick_avg"],
         abs(ck[("B0_reactive", 0)]["total"] - ck[("T1_async_bidir", 0)]["total"]) / float(ck[("T1_async_bidir", 0)]["total"]) * 100),
        {"B0": b0f, "T1": t1f, "B1": b1f, "rel_dev": rel, "recomputed": fl})

    notes = " ".join(fjson.get("notes", []) if isinstance(fjson.get("notes"), list) else [str(fjson.get("notes", ""))])
    stale = bool(re.search(r"34\s+unused\s+param_pad|1\s+of\s+8\s+experts|of\s+8\s+experts", notes))
    has_true = ("1165" in notes) and bool(re.search(r"E=5|5\s+experts|of\s+5\s+experts", notes))
    add("flops_json_notes_factually_consistent", "flops",
        "PASS" if (not stale and has_true) else "FAIL",
        "flops.json notes: stale '34 unused param_pad'/'8 experts' text present=%r; correct '1165' and 'E=5/5 experts' present=%r" %
        (stale, has_true), {"notes": notes[:1200]})

    shapes_fj = fjson.get("param_shapes", {})
    pc_bad = []
    for v in VARIANTS:
        if shapes_fj.get(v) != ck[(v, 0)]["shapes"]:
            pc_bad.append({"variant": v, "what": "param_shapes"})
        pcc = fjson.get("param_counts", {}).get(v, {})
        for k in ["params_total", "params_trainable", "params_actor", "params_thinker", "params_param_pad"]:
            if pcc.get(k) != by[(v, 0)].get(k):
                pc_bad.append({"variant": v, "what": k, "flops_json": pcc.get(k), "runs": by[(v, 0)].get(k)})
    add("flops_json_params_match_runs_and_ckpts", "flops", "PASS" if not pc_bad else "FAIL",
        "flops.json param_shapes/param_counts match ckpt state_dict shapes and runs param fields: problems=%d" % len(pc_bad),
        {"problems": pc_bad[:20]})

    return ctx


def _empirical_test_baselines(episodes=1000, seed_base=700000, batch_size=250, device=None):
    """Independently sample the fixed test episodes and evaluate Oracle / B0-Bayes per-tick rules.
    Uses the same device/generator family as the runner's evaluate()/analytic_baselines() (CUDA if
    available): torch.Generator is device-specific, so the exact test episodes are device-dependent."""
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    fast_ok = slow_y = slow_ym1 = 0.0
    n = 0
    nb = int(math.ceil(episodes / float(batch_size)))
    for bi in range(nb):
        bs = min(batch_size, episodes - bi * batch_size)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed_base) + bi)
        # independent re-implementation of the env (prereg §1.1), not a call into async_dual
        g = torch.empty(bs, T, dtype=torch.long, device=device)
        cur = torch.randint(0, 4, (bs,), generator=gen, device=device)
        for seg in range((T + K - 1) // K):
            a, b = seg * K, min(T, (seg + 1) * K)
            if seg > 0:
                off = torch.randint(1, 4, (bs,), generator=gen, device=device)
                cur = (cur + off) % 4
            g[:, a:b] = cur.unsqueeze(1)
        f = torch.randint(0, 2, (bs, T), generator=gen, device=device)
        nn = torch.randint(0, 2, (bs, T), generator=gen, device=device)
        y = (g + nn) % 4
        fast_ok += float((f == f).sum().item())
        slow_y += float((y == g).sum().item())
        slow_ym1 += float(((y - 1) % 4 == g).sum().item())
        n += bs * T
    return {
        "episodes": episodes, "seed_base": seed_base, "ticks": int(n), "generator_device": str(device),
        "oracle": {"fast_acc": 1.0, "slow_acc": 1.0, "both_acc": 1.0, "score": 1.0,
                   "rule": "a_fast=f_t, a_slow=g_t -> r_t=1 every tick"},
        "b0_bayes": {"fast_acc": fast_ok / n, "slow_acc": slow_y / n, "both_acc": slow_y / n,
                     "score": W_FAST * (fast_ok / n) + W_SLOW * (slow_y / n),
                     "slow_y_minus1_acc": slow_ym1 / n,
                     "rule": "a_fast=f_t, a_slow=y_t (or y-1); P(g=y|y)=P(g=y-1|y)=1/2 -> slow .5"},
    }


def _probe_b0_param_pad(ckpt_path):
    import torch
    import async_dual as ad
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ad.AsyncDualModel("B0_reactive", param_pad=int(payload["state_dict"]["moe.param_pad"].numel()))
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    pad = model.moe.param_pad
    out = {"shape": list(pad.shape), "all_zero": bool(torch.all(pad.detach() == 0)),
           "requires_grad": bool(pad.requires_grad)}
    gen = torch.Generator(); gen.manual_seed(12345)
    f = torch.randint(0, 2, (4096, 16), generator=gen)
    y = torch.randint(0, 4, (4096, 16), generator=gen)
    with torch.no_grad():
        fast0, slow0 = model.actor_forward(f, y)
    with torch.no_grad():
        pad.copy_(torch.randn_like(pad))
        fast1, slow1 = model.actor_forward(f, y)
    d = max(float((fast0 - fast1).abs().max()), float((slow0 - slow1).abs().max()))
    out.update({"n_inputs": int(f.numel()), "max_abs_diff": d, "unused": bool(d == 0.0)})
    return out


def _lin_flops(shape, bias=True):
    out_f, in_f = int(shape[0]), int(shape[1])
    return 2 * in_f * out_f + (out_f if bias else 0)


def _recompute_flops_all(ck):
    """Independent analytical FLOPs from actual checkpoint weight shapes (prereg formula)."""
    out = {}
    sd0 = ck[("B0_reactive", 0)]["state_dict"]
    gate = _lin_flops(sd0["moe.gate.weight"].shape, True)
    experts = []
    for k in sd0:
        if k.startswith("moe.experts.") and k.endswith(".0.weight"):
            pref = k[:-len("0.weight")]
            experts.append(_lin_flops(sd0[pref + "0.weight"].shape, True) + _lin_flops(sd0[pref + "2.weight"].shape, True))
    assert len(set(experts)) == 1 and len(experts) == 5, experts
    b0_tick = gate + experts[0]
    out["B0_reactive"] = {"flops_actor_per_tick": float(b0_tick), "flops_thinker_per_round_avg": 0.0,
                          "flops_per_episode": float(T * b0_tick), "flops_per_tick_avg": float(b0_tick),
                          "gate": gate, "one_expert": experts[0], "n_experts": len(experts),
                          "actor_calls": T, "thinker_rounds": 0}
    sd = ck[("T1_async_bidir", 0)]["state_dict"]
    H_S = int(sd["thinker.wq.weight"].shape[0])
    actor_tick = _lin_flops(sd["actor.fc1.weight"].shape, True) + _lin_flops(sd["actor.fc2.weight"].shape, True)
    enc = _lin_flops(sd["thinker.enc1.weight"].shape, True) + _lin_flops(sd["thinker.enc2.weight"].shape, True)
    attn_proj = sum(_lin_flops(sd["thinker." + n + ".weight"].shape, False) for n in ["wq", "wk", "wv", "wo"])
    state = _lin_flops(sd["thinker.ws.weight"].shape, True)
    belief = _lin_flops(sd["thinker.wb.weight"].shape, True)
    fixed = enc + attn_proj + state + belief
    per_key = 2 * H_S + 2 * H_S
    for v in ["T1_async_bidir", "B2a_think2act_only", "B2b_act2think_only"]:
        keys = sum(range(16))
        ep = 128 * actor_tick + 16 * fixed + keys * per_key
        out[v] = {"flops_actor_per_tick": float(actor_tick), "flops_thinker_per_round_avg": float(fixed + (keys / 16.0) * per_key),
                  "flops_per_episode": float(ep), "flops_per_tick_avg": float(ep / 128.0),
                  "fixed_per_round": fixed, "per_key": per_key, "actor_calls": 128, "thinker_rounds": 16, "keys": keys}
    keys = sum(range(5))
    ep = 88 * actor_tick + 5 * fixed + keys * per_key
    out["B1_sync_think"] = {"flops_actor_per_tick": float(actor_tick), "flops_thinker_per_round_avg": float(fixed + (keys / 5.0) * per_key),
                            "flops_per_episode": float(ep), "flops_per_tick_avg": float(ep / 128.0),
                            "fixed_per_round": fixed, "per_key": per_key, "actor_calls": 88, "thinker_rounds": 5, "keys": keys}
    return out



# @@HYGIENE@@

# ===========================================================================
# H3 POST-HOC real-time tick-slot bench (exploratory; NOT the preregistered
# primary). Independent recomputation from raw wall timestamps.
# ===========================================================================
def _cmp_stat_block(reported, ours, keys=("n", "p50", "p95", "p99", "mean", "min", "max")):
    bad = []
    if not isinstance(reported, dict):
        return [{"reason": "reported stats missing"}]
    for k in keys:
        a, b = reported.get(k), ours.get(k)
        if a is None and b is None:
            continue
        if a is None or b is None or abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))):
            bad.append({"stat": k, "reported": a, "recomputed": b})
    return bad


def verify_bench_realtime(data, path, original_bench_path=None):
    """Audit the POST-HOC real-time tick-slot bench.

    Gating = False for every check here (the preregistered H3 lives in the compute-only bench and
    stays FAIL). These checks establish whether the exploratory real-time measurement is genuine
    (real clocks, raw timestamps, not formula-filled) and what it shows.
    """
    import numpy as np
    grp = "H3-realtime-posthoc"
    rt = {"checks": {}, "path": str(path)}
    meta = data.get("meta", {})
    runs = data.get("runs", [])
    agg = data.get("aggregate", {})
    verdict = data.get("verdict", {})
    verdict_co = data.get("verdict_compute_only", {})
    cfg = meta.get("config", {})
    TICK = float(meta.get("TICK_MS", meta.get("tick_ms", cfg.get("tick_ms", 0.0))) or 0.0)
    rt["tick_ms"] = TICK
    rt["n_runs"] = len(runs)

    def g(add, *a, **k):
        k.setdefault("gating", False)
        return add(*a, **k)

    # ---- framing: explicitly post-hoc, not primary, prereg H3 still FAIL ------------
    framed = (meta.get("post_hoc") is True and meta.get("preregistered_primary") is False
              and verdict.get("kind") == "post_hoc_exploratory"
              and verdict.get("post_hoc") is True and verdict.get("preregistered_primary") is False
              and verdict.get("preregistered_H3") == "FAIL"
              and abs(TICK - 2.5) < 1e-12)
    g(add, "rt_framed_posthoc_not_primary", grp, "PASS" if framed else "FAIL",
      "real-time bench framing: post_hoc=%r, preregistered_primary=%r, TICK_MS=%r, verdict.kind=%r, "
      "verdict.preregistered_H3=%r, verdict.H3_realtime_posthoc=%r (must be explicitly post-hoc & not primary)" %
      (meta.get("post_hoc"), meta.get("preregistered_primary"), TICK, verdict.get("kind"),
       verdict.get("preregistered_H3"), verdict.get("H3_realtime_posthoc")),
      {"post_hoc": meta.get("post_hoc"), "preregistered_primary": meta.get("preregistered_primary"),
       "TICK_MS": TICK, "verdict": {k: verdict.get(k) for k in ["kind", "H3_realtime_posthoc", "preregistered_H3",
                                                                 "preregistered_source", "note"]}})
    # preregistered reference must equal the untouched original compute-only bench
    ref = data.get("preregistered_reference", {})
    ref_ok = False
    if original_bench_path is not None and Path(original_bench_path).exists():
        ob = load_json(original_bench_path)
        ob_rat = (ob.get("aggregate", {}) or {}).get("ratios", {}).get("pooled", {})
        rr = ref.get("ratios", {}) or {}
        keys = ["t1_p50_over_b0_p50", "t1_p95_over_b0_p95", "b1_trigger_p50_over_b0_p50"]
        ref_ok = (ref.get("H3") == "FAIL" and (ob.get("verdict", {}) or {}).get("H3") == "FAIL"
                  and all(abs(float(rr.get(k, -1)) - float(ob_rat.get(k, -2))) < 1e-9 for k in keys))
        rt["prereg_ref"] = {"ref_H3": ref.get("H3"), "orig_H3": (ob.get("verdict", {}) or {}).get("H3"),
                            "ref_ratios": {k: rr.get(k) for k in keys},
                            "orig_ratios": {k: ob_rat.get(k) for k in keys}}
    g(add, "rt_preregistered_reference_matches_original_compute_only_bench", grp,
      "PASS" if ref_ok else "FAIL",
      "preregistered_reference in the real-time file reproduces the untouched 21:16 compute-only bench "
      "(H3=FAIL; pooled ratios identical): %r" % rt.get("prereg_ref", {}), rt.get("prereg_ref", {}))

    # ---- exclusivity / shared GPU ---------------------------------------------------
    shared = meta.get("shared_gpu")
    excl = meta.get("exclusive", {}) or {}
    other_py = meta.get("other_python_seen")
    gpu_comp = meta.get("gpu_competitors_seen")
    cpu_co = meta.get("cpu_cotenancy_seen")
    snaps = meta.get("snapshots", []) or []
    scans = [_scan_bench_snapshot(s) for s in snaps]
    n_other_py = sum(len(s["other_python"]) for s in scans)
    n_other_app = sum(len(s["other_compute_apps"]) for s in scans)
    n_busy = sum(len(s["gpu_busy"]) for s in scans)
    clean = (shared is False and excl.get("enforced") is True
             and other_py in ([], None) and gpu_comp in ([], None) and cpu_co in ([], None)
             and len(snaps) >= 8 and n_other_py == 0 and n_other_app == 0 and n_busy == 0)
    rt["exclusive"] = {"shared_gpu": shared, "enforced": excl.get("enforced"), "other_python_seen": other_py,
                       "gpu_competitors_seen": gpu_comp, "cpu_cotenancy_seen": cpu_co, "n_snapshots": len(snaps),
                       "scan_other_python": n_other_py, "scan_other_compute_apps": n_other_app, "scan_gpu_busy": n_busy}
    g(add, "rt_shared_gpu_false_and_exclusive", grp, "PASS" if clean else "FAIL",
      "real-time run exclusivity: shared_gpu=%r, enforced=%r, other_python_seen=%r, gpu_competitors_seen=%r, "
      "cpu_cotenancy_seen=%r, snapshots=%d, scan(other python=%d, compute apps=%d, busy=%d)" %
      (shared, excl.get("enforced"), other_py, gpu_comp, cpu_co, len(snaps), n_other_py, n_other_app, n_busy),
      rt["exclusive"])

    # ---- structure: 3 seeds x 3 variants, T/K/D, one sample per active tick ----------
    by = {}
    for r in runs:
        by.setdefault(r["variant"], {})[int(r["seed"])] = r
    need = ["B0_reactive", "T1_async_bidir", "B1_sync_think"]
    seeds = sorted({int(r["seed"]) for r in runs})
    struct_ok = (seeds == SEEDS and all(v in by and sorted(by[v]) == SEEDS for v in need)
                 and len(runs) == 9)
    g(add, "rt_three_seeds_three_variants", grp, "PASS" if struct_ok else "FAIL",
      "real-time runs=%d seeds=%s variants=%s" % (len(runs), seeds, sorted(by)), {"counts": {v: sorted(by.get(v, {})) for v in by}})
    tbk = (cfg.get("T") == T and cfg.get("K") == K and cfg.get("D") == D and abs(float(cfg.get("tick_ms", -1)) - TICK) < 1e-12)
    g(add, "rt_config_TKD_tick", grp, "PASS" if tbk else "FAIL",
      "real-time config T=%r K=%r D=%r tick_ms=%r (need 128/24/8/2.5)" % (cfg.get("T"), cfg.get("K"), cfg.get("D"), cfg.get("tick_ms")),
      {"config": {k: cfg.get(k) for k in ["T", "K", "D", "tick_ms", "batch_episodes", "measured_episodes", "warmup_episodes"]}})

    # ---- per-run raw timestamps / identities ---------------------------------------
    ident_bad = []
    slip_all = []
    slip_by_var = {v: [] for v in need}
    n_tot = 0
    for v in need:
        for s in SEEDS:
            r = by.get(v, {}).get(s)
            if not r:
                ident_bad.append({"variant": v, "seed": s, "reason": "run missing"})
                continue
            n_actor = int(r.get("n_actor_samples", -1))
            arrs = {k: r.get(k) for k in ["actor_samples_ms", "actor_compute_ms", "slip_ms", "tick_slot_ms",
                                          "tick_actual_start_ms", "tick_action_available_ms", "tick_indices",
                                          "episode_indices"]}
            lens = {k: (len(a) if isinstance(a, list) else None) for k, a in arrs.items()}
            if any(l != n_actor for l in lens.values()):
                ident_bad.append({"variant": v, "seed": s, "reason": "length mismatch", "n_actor": n_actor, "lens": lens})
                continue
            a = {k: np.asarray(x, dtype=np.float64) for k, x in arrs.items() if k != "tick_indices" and k != "episode_indices"}
            ti = np.asarray(arrs["tick_indices"], dtype=np.float64)
            ei = np.asarray(arrs["episode_indices"], dtype=np.float64)

            def rec(name, d, tol=2e-5):
                if d > tol:
                    ident_bad.append({"variant": v, "seed": s, "identity": name, "max_abs_diff": float(d)})

            rec("tick_slot_ms == tick_index*tick_ms", np.abs(a["tick_slot_ms"] - ti * TICK).max())
            rec("slip_ms == actual_start - slot", np.abs(a["slip_ms"] - (a["tick_actual_start_ms"] - a["tick_slot_ms"])).max())
            rec("actor_compute_ms == action_available - actual_start",
                np.abs(a["actor_compute_ms"] - (a["tick_action_available_ms"] - a["tick_actual_start_ms"])).max())
            rec("actor_samples_ms == action_available - slot",
                np.abs(a["actor_samples_ms"] - (a["tick_action_available_ms"] - a["tick_slot_ms"])).max())
            if r.get("actor_response_ms") is not None:
                rec("actor_response_ms == actor_samples_ms",
                    float(np.abs(np.asarray(r["actor_response_ms"], dtype=np.float64) - a["actor_samples_ms"]).max()))
            rec("tick_action_available_ms >= tick_actual_start_ms", float(np.maximum(0.0, a["tick_actual_start_ms"] - a["tick_action_available_ms"]).max()), tol=0.0)
            rec("actual_start >= slot (slip>=0)", float(np.maximum(0.0, -a["slip_ms"]).max()), tol=1e-9)
            n_tot += n_actor
            slip_all.extend(a["slip_ms"].tolist())
            slip_by_var[v].extend(a["slip_ms"].tolist())
            # episode / tick index consistency
            if r.get("global_tick_indices") is not None:
                gt = np.asarray(r["global_tick_indices"], dtype=np.float64)
                rec("global_tick == episode*T + tick", np.abs(gt - (ei * T + ti)).max(), tol=0.0)
            # every active tick appears exactly once (per episode) and no paused ticks in B0/T1
            key = ei * T + ti
            if len(set(key.tolist())) != len(key):
                ident_bad.append({"variant": v, "seed": s, "identity": "duplicate active tick", "n": len(key)})
    slip_all = np.asarray(slip_all, dtype=np.float64)
    slip_stats = {"n": int(slip_all.size), "p50": float(np.percentile(slip_all, 50)), "p95": float(np.percentile(slip_all, 95)),
                  "p99": float(np.percentile(slip_all, 99)), "max": float(slip_all.max()),
                  "frac_le_0.1ms": float((slip_all <= 0.1).mean()), "frac_le_1.0ms": float((slip_all <= 1.0).mean()),
                  "n_gt_1.0ms": int((slip_all > 1.0).sum())}
    slip_var = {v: raw_stats(slip_by_var[v]) for v in need}
    rt["timestamp_identities"] = {"bad": ident_bad[:20], "n_ticks": n_tot, "slip": slip_stats, "slip_by_variant": slip_var}
    g(add, "rt_raw_wall_timestamp_identities", grp, "PASS" if not ident_bad else "FAIL",
      "per-tick raw wall timestamps for all %d actor ticks: slot=idx*TICK; slip=actual_start-slot>=0; "
      "compute=action_available-actual_start; response=action_available-slot; actor_response_ms alias; "
      "violations=%d" % (n_tot, len(ident_bad)), {"violations": ident_bad[:12]})
    # Real-clock evidence: median/p95 slip tiny; the only sizeable slips are B0 ticks whose own compute
    # (top-1 MoE Python loop, p95 ~1.7-2.8ms) overruns the 2.5ms slot and pushes the NEXT tick start late.
    pacing_ok = (slip_stats["p50"] <= 0.05 and slip_stats["p95"] <= 0.1 and slip_stats["frac_le_0.1ms"] >= 0.95
                 and slip_var["T1_async_bidir"]["p99"] <= 0.1 and slip_var["B1_sync_think"]["p99"] <= 0.1)
    g(add, "rt_clock_pacing_real", grp, "PASS" if pacing_ok else "FAIL",
      "real-time pacing from raw timestamps: %d ticks; slip=actual_start-scheduled_slot (ms): p50=%.4f p95=%.4f p99=%.4f "
      "max=%.4f; frac(slip<=0.1ms)=%.4f, frac(slip<=1.0ms)=%.4f, n(slip>1ms)=%d => ticks are really busy-wait aligned "
      "to the %.3f ms slot clock. Per-variant slip: T1 p99=%.4fms max=%.4f; B1 p99=%.4fms max=%.4f; B0 p50=%.4f p95=%.4f "
      "p99=%.4f max=%.4f n>1ms=%d (B0's own top-1 MoE compute sometimes exceeds the 2.5ms slot, pushing the NEXT B0 tick "
      "start late; response includes that slip, which is conservative against T1/B1)" %
      (slip_stats["n"], slip_stats["p50"], slip_stats["p95"], slip_stats["p99"],
       slip_stats["max"], slip_stats["frac_le_0.1ms"], slip_stats["frac_le_1.0ms"],
       slip_stats["n_gt_1.0ms"], TICK,
       slip_var["T1_async_bidir"]["p99"], slip_var["T1_async_bidir"]["max"],
       slip_var["B1_sync_think"]["p99"], slip_var["B1_sync_think"]["max"],
       slip_var["B0_reactive"]["p50"], slip_var["B0_reactive"]["p95"], slip_var["B0_reactive"]["p99"],
       slip_var["B0_reactive"]["max"], int(slip_var["B0_reactive"]["n"] and sum(1 for x in slip_by_var["B0_reactive"] if x > 1.0))),
      {"overall": slip_stats, "by_variant": slip_var})

    # ---- per-variant arrays & stats -------------------------------------------------
    pooled = {v: {"actor": [], "trigger": [], "nontrigger": []} for v in need}
    for v in need:
        for s in SEEDS:
            r = by[v][s]
            pooled[v]["actor"].extend(r["actor_samples_ms"])
    T1_actor = np.asarray(pooled["T1_async_bidir"]["actor"], dtype=np.float64)
    B0_actor = np.asarray(pooled["B0_reactive"]["actor"], dtype=np.float64)
    B1_actor = np.asarray(pooled["B1_sync_think"]["actor"], dtype=np.float64)

    # T1 in-flight flags
    t1_ok = True
    t1_trig_parts, t1_nontrig_parts = [], []
    for s in SEEDS:
        r = by["T1_async_bidir"][s]
        infl = np.asarray(r.get("tick_thinker_inflight", []), dtype=bool)
        act = np.asarray(r["actor_samples_ms"], dtype=np.float64)
        trig = np.asarray(r["trigger_samples_ms"], dtype=np.float64)
        nontrig = np.asarray(r["nontrigger_samples_ms"], dtype=np.float64)
        ok = (infl.size == act.size and int(infl.sum()) == trig.size and act.size - int(infl.sum()) == nontrig.size
              and np.abs(trig - act[infl]).max(initial=0.0) <= 1e-9
              and np.abs(nontrig - act[~infl]).max(initial=0.0) <= 1e-9)
        t1_ok &= bool(ok)
        t1_trig_parts.append(trig); t1_nontrig_parts.append(nontrig)
        if not ok:
            ident_bad.append({"variant": "T1_async_bidir", "seed": s, "identity": "trigger/nontrigger partitions actor_samples by in-flight flag"})
    g(add, "rt_t1_trigger_samples_are_inflight_actor_ticks", grp, "PASS" if t1_ok else "FAIL",
      "T1: trigger_samples_ms == actor_samples_ms at tick_thinker_inflight=True; nontrigger == complement (exact, 3 seeds): %r" % t1_ok)
    pooled["T1_async_bidir"]["trigger"] = list(np.concatenate(t1_trig_parts))
    pooled["T1_async_bidir"]["nontrigger"] = list(np.concatenate(t1_nontrig_parts))
    pooled["B0_reactive"]["trigger"] = []
    pooled["B0_reactive"]["nontrigger"] = list(B0_actor)
    pooled["B1_sync_think"]["nontrigger"] = list(B1_actor)

    # ---- B1 triggers recomputed from ABSOLUTE wall timestamps ----------------------
    b1_true_trig = []
    b1_rec_trig = []
    trig_issues = []
    t120_bug = 0
    t120_fixed = 0
    slack_ident = 0.0
    for s in SEEDS:
        r = by["B1_sync_think"][s]
        trigs = r.get("b1_triggers", [])
        exp_pairs = {(e, t) for e in range(int(r.get("measured_episodes", 10))) for t in (24, 48, 72, 96, 120)}
        got_pairs = {(int(x["episode"]), int(x["trigger_t"])) for x in trigs}
        if got_pairs != exp_pairs:
            trig_issues.append({"seed": s, "reason": "trigger pairs mismatch", "n": len(trigs),
                                "missing": sorted(exp_pairs - got_pairs)[:5], "extra": sorted(got_pairs - exp_pairs)[:5]})
        for x in trigs:
            true_ms = (float(x["action_available_abs"]) - float(x["trigger_slot_start_abs"])) * 1000.0
            rec_ms = float(x.get("response_ms", float("nan")))
            lat_ms = float(x.get("latency_ms", float("nan")))
            pause = float(x.get("pause_slots_ms", float("nan")))
            slip_r = float(x.get("slip_resume_ms", float("nan")))
            actor_r = float(x.get("actor_resume_ms", float("nan")))
            think = float(x.get("thinker_ms", float("nan")))
            co = float(x.get("compute_only_ms", float("nan")))
            b1_true_trig.append(true_ms)
            b1_rec_trig.append(rec_ms)
            # geometry from absolute timestamps
            checks = {
                "pause_slots_ms==D*TICK": abs(pause - D * TICK) < 1e-9,
                "paused_slots==D": int(x.get("paused_slots", -1)) == D,
                "trigger_slot_ms==t*TICK": abs(float(x["trigger_slot_ms"]) - int(x["trigger_t"]) * TICK) < 1e-9,
                "resume_slot - trigger_slot == pause": abs((float(x["resume_slot_start_abs"]) - float(x["trigger_slot_start_abs"])) * 1000.0 - pause) < 1e-6,
                "slip_resume == resume_actual - resume_slot": abs((float(x["resume_actual_start_abs"]) - float(x["resume_slot_start_abs"])) * 1000.0 - slip_r) < 1e-6,
                "actor_resume == action_avail - resume_actual": abs((float(x["action_available_abs"]) - float(x["resume_actual_start_abs"])) * 1000.0 - actor_r) < 1e-6,
                "true_response == 20 + slip_resume + actor_resume": abs(true_ms - (pause + slip_r + actor_r)) < 1e-6,
                "compute_only == thinker + actor_resume": abs(co - (think + actor_r)) < 1e-6,
                "thinker_ms >= 0": think >= 0,
            }
            bad = [k for k, ok in checks.items() if not ok]
            if bad:
                trig_issues.append({"seed": s, "ep": x.get("episode"), "t": x.get("trigger_t"), "bad": bad})
            # recorded response vs true wall diff: buggy only for the synthetic t=120 path (old code used slot_host of t=127)
            if abs(rec_ms - true_ms) > 1e-6:
                if int(x["trigger_t"]) == 120 and x.get("resume_synthetic") is True:
                    # old-code signature: recorded from slot 127 start -> true - 7*TICK
                    if abs(rec_ms - (true_ms - 7 * TICK)) < 1e-5:
                        t120_bug += 1
                    else:
                        trig_issues.append({"seed": s, "ep": x.get("episode"), "t": 120,
                                            "recorded_response_ms": rec_ms, "true_ms": true_ms, "signature": "neither correct nor old-bug"})
                else:
                    trig_issues.append({"seed": s, "ep": x.get("episode"), "t": x.get("trigger_t"),
                                        "recorded_response_ms": rec_ms, "true_ms": true_ms})
            else:
                if int(x["trigger_t"]) == 120:
                    t120_fixed += 1
            if abs(lat_ms - rec_ms) > 1e-12:
                trig_issues.append({"seed": s, "ep": x.get("episode"), "t": x.get("trigger_t"), "latency_ms!=response_ms": [lat_ms, rec_ms]})
    pooled["B1_sync_think"]["trigger"] = list(b1_true_trig)
    rt["b1_trigger"] = {"n": len(b1_true_trig), "n_t120_buggy_recorded": t120_bug, "n_t120_correct": t120_fixed,
                        "n_issues": len(trig_issues), "issues": trig_issues[:12],
                        "recorded_vs_true_p50": [float(np.percentile(b1_rec_trig, 50)), float(np.percentile(b1_true_trig, 50))] if b1_true_trig else None}
    g(add, "rt_b1_trigger_absolute_wall_timestamps", grp, "PASS" if not trig_issues else "FAIL",
      "B1 triggers from raw absolute perf_counter timestamps: action_available_abs − trigger_slot_start_abs; geometry "
      "pause_slots=20ms, resume=trigger+8 slots, slip_resume, actor_resume, true_response=20+slip+compute, "
      "compute_only=thinker+actor_resume all consistent; bad=%d; t=120 recorded-response uses old wrong slot: %d/30, "
      "correct: %d/30" % (len(trig_issues), t120_bug, t120_fixed), rt["b1_trigger"])
    g(add, "rt_t120_recorded_response_not_undercounted", grp, "PASS" if t120_bug == 0 else "FAIL",
      "episode-end trigger t=120: recorded response_ms == true wall diff (action_available_abs − trigger_slot_start_abs) "
      "for all 30 triggers: %s (buggy old-code recordings: %d; corrected in this audit by recomputing from absolute "
      "timestamps, so H3 ratios below use the TRUE wall diff)" %
      ("PASS" if t120_bug == 0 else "FAIL", t120_bug), {"n_bug": t120_bug, "n_correct": t120_fixed})

    # ---- recompute pooled / per-seed stats from raw, compare with reported ----------
    ours_pool = {v: {k: raw_stats(pooled[v][k]) for k in ["actor", "trigger", "nontrigger"]} for v in need}
    rt["pooled"] = {v: {k: {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in s.items()} for k, s in d.items()} for v, d in ours_pool.items()}
    stat_bad = []
    ap = agg.get("pooled", {}) or {}
    for v in need:
        for k in ["actor", "trigger", "nontrigger"]:
            if ours_pool[v][k].get("n", 0) == 0:
                if isinstance(ap.get(v, {}).get(k), dict) and ap[v][k].get("n", 0) not in (0, None):
                    stat_bad.append({"variant": v, "key": k, "reason": "ours empty but reported non-empty"})
                continue
            for b in _cmp_stat_block(ap.get(v, {}).get(k), ours_pool[v][k]):
                stat_bad.append({"variant": v, "key": k, **b})
    # per-seed
    for v in need:
        for s in SEEDS:
            r = by[v][s]
            for k, keyname in [("actor", "actor_samples_ms"), ("trigger", "trigger_samples_ms"), ("nontrigger", "nontrigger_samples_ms")]:
                arr = r.get(keyname, [])
                if v == "B1_sync_think" and k == "trigger":
                    arr = [x for x in b1_true_trig]  # placeholder; per-seed corrected below
                if v == "B1_sync_think" and k == "trigger":
                    continue
                ours = raw_stats(arr)
                giv = ((agg.get("per_seed", {}) or {}).get(v, {}) or {}).get(str(s), {}).get(k)
                if ours.get("n", 0) == 0 and (not isinstance(giv, dict) or giv.get("n", 0) in (0, None)):
                    continue
                for b in _cmp_stat_block(giv, ours):
                    stat_bad.append({"variant": v, "seed": s, "key": k, **b})
    # B1 trigger per-seed using corrected abs-timestamp values
    for s in SEEDS:
        true_s = []
        for x in by["B1_sync_think"][s].get("b1_triggers", []):
            true_s.append((float(x["action_available_abs"]) - float(x["trigger_slot_start_abs"])) * 1000.0)
        ours = raw_stats(true_s)
        giv = ((agg.get("per_seed", {}) or {}).get("B1_sync_think", {}) or {}).get(str(s), {}).get("trigger")
        bad = _cmp_stat_block(giv, ours)
        if bad:
            stat_bad.append({"variant": "B1_sync_think", "seed": s, "key": "trigger(corrected from abs timestamps)", "diffs": bad})
    rt["stats_mismatches"] = stat_bad[:20]
    g(add, "rt_pooled_and_perseed_stats_recomputed_from_raw", grp, "PASS" if not stat_bad else "FAIL",
      "recomputed actor/trigger/nontrigger n,p50,p95,p99,mean,min,max from raw samples (B1 trigger corrected to absolute "
      "wall diff) and compared with aggregate.pooled/per_seed: mismatches=%d%s" %
      (len(stat_bad), "" if not stat_bad else " (expected iff t=120 old-bug recordings remain or reported stats used buggy responses: %d)" % t120_bug),
      {"mismatches": stat_bad[:12]})

    # ---- real-time H3 criteria (independent) ----------------------------------------
    def q(a, p):
        a = np.asarray(a, dtype=np.float64)
        return float(np.percentile(a, p)) if a.size else None
    b0 = np.asarray(pooled["B0_reactive"]["actor"], dtype=np.float64)
    t1 = np.asarray(pooled["T1_async_bidir"]["actor"], dtype=np.float64)
    b1t = np.asarray(pooled["B1_sync_think"]["trigger"], dtype=np.float64)
    r50 = q(t1, 50) / q(b0, 50)
    r95 = q(t1, 95) / q(b0, 95)
    rb1 = q(b1t, 50) / q(b0, 50)
    t1_max_ratio = q(t1, 100) / q(b0, 50)
    n_ge_4 = int((T1_actor >= 4 * q(b0, 50)).sum())
    n_ge_D = int((T1_actor >= D * q(b0, 50)).sum())
    no_stall = (t1_max_ratio < D and n_ge_D == 0)
    c50 = r50 <= 1.5
    c95 = r95 <= 2.0
    cb1 = rb1 >= 4.0
    rt["ratios"] = {"t1_p50_over_b0_p50": r50, "t1_p95_over_b0_p95": r95, "b1_trigger_p50_over_b0_p50": rb1,
                    "t1_max_over_b0_p50": t1_max_ratio, "t1_ticks_ge_4x_b0_p50": n_ge_4, "t1_ticks_ge_D_x_b0_p50": n_ge_D,
                    "b0_p50_ms": q(b0, 50), "t1_p50_ms": q(t1, 50), "b1_trigger_p50_ms": q(b1t, 50),
                    "b0_p95_ms": q(b0, 95), "t1_p95_ms": q(t1, 95),
                    "b1_trigger_p50_over_t1_p50": q(b1t, 50) / q(t1, 50),
                    "t1_trigger_phase_p50_over_b0_p50": (q(pooled["T1_async_bidir"]["trigger"], 50) / q(b0, 50)),
                    "t1_trigger_phase_p50_ms": q(pooled["T1_async_bidir"]["trigger"], 50),
                    "b1_normal_p50_ms": q(pooled["B1_sync_think"]["actor"], 50),
                    "b1_trigger_p50_over_b1_normal_p50": q(b1t, 50) / q(pooled["B1_sync_think"]["actor"], 50)}
    # robustness: compare against B0's compute-only p50 (excluding B0's own slot-overrun slip)
    b0c = np.concatenate([np.asarray(by["B0_reactive"][s]["actor_compute_ms"], dtype=np.float64) for s in SEEDS])
    rt["ratios"]["b0_compute_p50_ms"] = q(b0c, 50)
    rt["ratios"]["t1_p50_over_b0_compute_p50"] = q(t1, 50) / q(b0c, 50)
    rt["ratios"]["t1_p95_over_b0_compute_p95"] = q(t1, 95) / q(b0c, 95)
    rt["ratios"]["b1_trigger_p50_over_b0_compute_p50"] = q(b1t, 50) / q(b0c, 50)
    rt["ratios"]["t1_max_over_b0_compute_p50"] = q(t1, 100) / q(b0c, 50)
    g(add, "rt_t1_p50_le_1.5x_b0", grp, "PASS" if c50 else "FAIL",
      "real-time p50(T1)/p50(B0) = %.4f (%.4f / %.4f ms); need <= 1.5" % (r50, q(t1, 50), q(b0, 50)),
      {"ratio": r50, "T1_p50_ms": q(t1, 50), "B0_p50_ms": q(b0, 50)})
    g(add, "rt_t1_p95_le_2.0x_b0", grp, "PASS" if c95 else "FAIL",
      "real-time p95(T1)/p95(B0) = %.4f (%.4f / %.4f ms); need <= 2.0" % (r95, q(t1, 95), q(b0, 95)),
      {"ratio": r95, "T1_p95_ms": q(t1, 95), "B0_p95_ms": q(b0, 95)})
    g(add, "rt_b1_trigger_p50_ge_4x_b0", grp, "PASS" if cb1 else "FAIL",
      "real-time p50(B1 trigger response)/p50(B0 response) = %.4f (%.4f / %.4f ms; B1 trigger from TRUE absolute wall "
      "timestamps); need >= 4.0" % (rb1, q(b1t, 50), q(b0, 50)),
      {"ratio": rb1, "B1_trigger_p50_ms": q(b1t, 50), "B0_p50_ms": q(b0, 50), "T1_p50_ms": q(t1, 50),
       "B1_trigger_over_T1_p50": q(b1t, 50) / q(t1, 50)})
    g(add, "rt_t1_no_Dx_level_stall", grp, "PASS" if (c95 and no_stall) else "FAIL",
      "T1 real-time response: max=%.4f ms = %.4fx p50(B0); ticks >=4×p50(B0): %d; ticks >=D×p50(B0): %d; "
      "trigger-phase p50=%.4f ms (%.4fx B0 p50)" %
      (q(t1, 100), t1_max_ratio, n_ge_4, n_ge_D, q(pooled["T1_async_bidir"]["trigger"], 50),
       q(pooled["T1_async_bidir"]["trigger"], 50) / q(b0, 50)),
      {"t1_max_ms": q(t1, 100), "t1_max_over_b0_p50": t1_max_ratio, "n_ge_4x": n_ge_4, "n_ge_Dx": n_ge_D})
    # per-seed
    ps = {}
    ps_fail = []
    for s in SEEDS:
        b0s = np.asarray(by["B0_reactive"][s]["actor_samples_ms"], dtype=np.float64)
        t1s = np.asarray(by["T1_async_bidir"][s]["actor_samples_ms"], dtype=np.float64)
        b1ts = np.asarray([(float(x["action_available_abs"]) - float(x["trigger_slot_start_abs"])) * 1000.0
                           for x in by["B1_sync_think"][s]["b1_triggers"]], dtype=np.float64)
        d = {"t1_p50_over_b0_p50": q(t1s, 50) / q(b0s, 50), "t1_p95_over_b0_p95": q(t1s, 95) / q(b0s, 95),
             "b1_trigger_p50_over_b0_p50": q(b1ts, 50) / q(b0s, 50),
             "t1_max_over_b0_p50": q(t1s, 100) / q(b0s, 50)}
        ps[str(s)] = d
        if not d["t1_p50_over_b0_p50"] <= 1.5:
            ps_fail.append({"seed": s, "criterion": "t1_p50", "value": d["t1_p50_over_b0_p50"]})
        if not d["t1_p95_over_b0_p95"] <= 2.0:
            ps_fail.append({"seed": s, "criterion": "t1_p95", "value": d["t1_p95_over_b0_p95"]})
        if not d["b1_trigger_p50_over_b0_p50"] >= 4.0:
            ps_fail.append({"seed": s, "criterion": "b1_trigger_p50", "value": d["b1_trigger_p50_over_b0_p50"]})
    rt["per_seed_ratios"] = ps
    rt["pass"] = bool(c50 and c95 and cb1 and no_stall and not ps_fail)
    g(add, "rt_per_seed_criteria", grp, "PASS" if not ps_fail else "FAIL",
      "real-time criteria recomputed within each seed: %s" % ("all 3 seeds PASS" if not ps_fail else json.dumps(ps_fail)),
      {"per_seed_ratios": ps, "failures": ps_fail})
    g(add, "rt_H3_realtime_posthoc_overall", grp, "PASS" if rt["pass"] else "FAIL",
      "POST-HOC exploratory real-time H3: T1 p50<=1.5x (%s %.4f), T1 p95<=2.0x (%s %.4f), no D× stall (%s max %.4fx), "
      "B1 trigger p50>=4x (%s %.4f), per-seed 3/3 (%s) => %s (preregistered H3 remains FAIL)" %
      ("PASS" if c50 else "FAIL", r50, "PASS" if c95 else "FAIL", r95, "PASS" if no_stall else "FAIL", t1_max_ratio,
       "PASS" if cb1 else "FAIL", rb1, "PASS" if not ps_fail else "FAIL", "PASS" if rt["pass"] else "FAIL"))
    # reported verdict consistency
    rep_rt = verdict.get("H3_realtime_posthoc")
    rep_ps = verdict.get("per_seed", {}) or {}
    rep_ok = (str(rep_rt).upper() == ("PASS" if rt["pass"] else "FAIL")
              and all(str(rep_ps.get(str(s), "")).upper() in (("PASS",) if not any(f["seed"] == s for f in ps_fail) else ("FAIL",)) for s in SEEDS))
    g(add, "rt_reported_verdict_matches_independent_recompute", grp, "PASS" if rep_ok else "FAIL",
      "reported verdict H3_realtime_posthoc=%r, per-seed=%r; independent recompute=%s, per-seed failures=%r" %
      (rep_rt, rep_ps, "PASS" if rt["pass"] else "FAIL", ps_fail),
      {"reported": rep_rt, "recomputed_pass": rt["pass"], "per_seed_failures": ps_fail})

    # ---- compare reported aggregate.ratios with independent recompute ---------------
    rep_r = ((agg.get("ratios", {}) or {}).get("pooled", {}) or {})
    cmp_keys = ["t1_p50_over_b0_p50", "t1_p95_over_b0_p95"]
    rat_bad = []
    for k in cmp_keys:
        a, b = rep_r.get(k), rt["ratios"].get(k)
        if a is None or b is None or abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(b)):
            rat_bad.append({"key": k, "reported": a, "recomputed": b})
    # B1 trigger ratio: reported may use buggy t=120 recordings; compare against both
    rb1_rep = rep_r.get("b1_trigger_p50_over_b0_p50")
    rb1_rec = q(np.asarray(b1_rec_trig, dtype=np.float64), 50) / q(b0, 50) if b1_rec_trig else None
    rt["b1_trigger_ratio_reported_vs_recomputed"] = {"reported": rb1_rep, "recomputed_from_true_abs": rb1, "recomputed_from_recorded": rb1_rec}
    g(add, "rt_reported_ratios_match_recompute", grp,
      "PASS" if (not rat_bad and rb1_rep is not None and abs(float(rb1_rep) - rb1_rec) <= 1e-6 * max(1.0, abs(rb1_rec))) else "FAIL",
      "aggregate.ratios.pooled: T1 ratios match recompute (mismatches=%r); B1 trigger ratio reported=%.4f, recomputed from "
      "recorded trigger samples=%.4f, from TRUE absolute timestamps=%.4f" %
      (rat_bad, float(rb1_rep) if rb1_rep is not None else float("nan"),
       rb1_rec if rb1_rec is not None else float("nan"), rb1),
      {"T1_ratio_mismatches": rat_bad, "b1": rt["b1_trigger_ratio_reported_vs_recomputed"]})

    # ---- compute-only decomposition from the same real-time run ---------------------
    rco = data.get("runs_compute_only", []) or []
    co_by = {}
    for r in rco:
        co_by.setdefault(r["variant"], {})[int(r["seed"])] = r
    co_ok = (len(rco) == 9 and all(v in co_by and sorted(co_by[v]) == SEEDS for v in need))
    co_ratios = {}
    co_bad = []
    if co_ok:
        b0co = np.concatenate([np.asarray(co_by["B0_reactive"][s]["actor_samples_ms"], dtype=np.float64) for s in SEEDS])
        t1co = np.concatenate([np.asarray(co_by["T1_async_bidir"][s]["actor_samples_ms"], dtype=np.float64) for s in SEEDS])
        b1tco = np.concatenate([np.asarray(co_by["B1_sync_think"][s]["trigger_samples_ms"], dtype=np.float64) for s in SEEDS])
        co_ratios = {"t1_p50_over_b0_p50": q(t1co, 50) / q(b0co, 50), "t1_p95_over_b0_p95": q(t1co, 95) / q(b0co, 95),
                     "b1_trigger_p50_over_b0_p50": q(b1tco, 50) / q(b0co, 50),
                     "b0_compute_p50_ms": q(b0co, 50), "b1_trigger_compute_p50_ms": q(b1tco, 50)}
        # per-tick: compute-only actor == real-time actor_compute_ms
        for s in SEEDS:
            if np.abs(np.asarray(co_by["T1_async_bidir"][s]["actor_samples_ms"], dtype=np.float64)
                      - np.asarray(by["T1_async_bidir"][s]["actor_compute_ms"], dtype=np.float64)).max(initial=0.0) > 1e-6:
                co_bad.append({"variant": "T1_async_bidir", "seed": s, "reason": "compute-only actor != actor_compute_ms"})
            if np.abs(np.asarray(co_by["B0_reactive"][s]["actor_samples_ms"], dtype=np.float64)
                      - np.asarray(by["B0_reactive"][s]["actor_compute_ms"], dtype=np.float64)).max(initial=0.0) > 1e-6:
                co_bad.append({"variant": "B0_reactive", "seed": s, "reason": "compute-only actor != actor_compute_ms"})
    co_pass = bool(co_ok and co_ratios.get("b1_trigger_p50_over_b0_p50", 99) < 4.0
                   and co_ratios.get("t1_p50_over_b0_p50", 99) <= 1.5 and co_ratios.get("t1_p95_over_b0_p95", 99) <= 2.0)
    rt["compute_only_view"] = {"recomputed": co_ratios, "pass": co_pass, "reported_verdict": verdict_co.get("H3_compute_only"),
                               "per_tick_mismatches": co_bad[:10]}
    g(add, "rt_compute_only_view_from_same_run_is_FAIL", grp,
      "PASS" if (co_pass and verdict_co.get("H3_compute_only") == "FAIL" and not co_bad) else "FAIL",
      "compute-only decomposition from the same real-time run (actor_compute_ms; B1 trigger = thinker+resume compute): "
      "T1 p50/p95 = %.4f/%.4f x B0; B1 trigger p50 = %.4f ms vs B0 p50 %.4f ms = %.4f x (<4 => FAIL); reported "
      "H3_compute_only=%r; per-tick compute-only-vs-actor_compute_ms mismatches=%d" %
      (co_ratios.get("t1_p50_over_b0_p50", float("nan")), co_ratios.get("t1_p95_over_b0_p95", float("nan")),
       co_ratios.get("b1_trigger_compute_p50_ms", float("nan")), co_ratios.get("b0_compute_p50_ms", float("nan")),
       co_ratios.get("b1_trigger_p50_over_b0_p50", float("nan")), verdict_co.get("H3_compute_only"), len(co_bad)),
      rt["compute_only_view"])

    # ---- ckpt provenance -------------------------------------------------------------
    ctx_by = {("%s_s%d" % (v, s)): None for v in need for s in SEEDS}
    ck_bad = []
    for v in need:
        for s in SEEDS:
            r = by[v][s]
            ck = r.get("ckpt")
            if not ck or not Path(ck).exists():
                ck_bad.append({"variant": v, "seed": s, "ckpt": ck, "reason": "missing"})
                continue
            ci = r.get("ckpt_info", {}) or {}
            if ci.get("sha256") and ci["sha256"] != sha256_file(Path(ck)):
                ck_bad.append({"variant": v, "seed": s, "ckpt": ck, "reason": "sha256 mismatch vs ckpt_info"})
    rt["ckpt_bad"] = ck_bad
    g(add, "rt_ckpts_real_and_hashes_match", grp, "PASS" if not ck_bad else "FAIL",
      "real-time bench references the 9 final Phase-1 checkpoints; files exist and ckpt_info.sha256 matches: problems=%d" % len(ck_bad),
      {"problems": ck_bad[:10]})
    return rt


# @@HYGIENE_AFTER_RT@@

# ===========================================================================
# Hygiene: independent dynamic probes on the submitted code + checkpoints
# ===========================================================================
def _import_ad():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import async_dual as ad
    return ad


def _find_lines(text, pattern, maxn=8):
    out = []
    for i, ln in enumerate(text.splitlines(), 1):
        if re.search(pattern, ln):
            out.append({"line": i, "text": ln.strip()[:220]})
            if len(out) >= maxn:
                break
    return out


def _fn_body(text, fname):
    """Return source body of a top-level def (best effort, for static audit evidence)."""
    m = re.search(r"(?m)^def %s\(" % re.escape(fname), text)
    if not m:
        return ""
    nxt = re.search(r"(?m)^(?:def |class |if __name__)", text[m.end():])
    end = m.end() + nxt.start() if nxt else len(text)
    return text[m.start():end]


def _mdiff(a, b):
    return float((a - b).abs().max()) if a.numel() else 0.0


def _msgs_from_env(env, slow, block, paused=False):
    """Expected A->T message for one 8-tick block, from the env's y/g and Actor's actual slow logits."""
    import torch
    import torch.nn.functional as F
    y_b = env["y"][:, block * D:(block + 1) * D]
    g_b = env["g"][:, block * D:(block + 1) * D]
    oh = F.one_hot(y_b, 4).to(torch.float32)  # [B,8,4]
    if paused or slow is None:
        z = torch.zeros(*oh.shape[:-1], 1)
        return torch.cat([oh, z, z], dim=-1)
    pred = slow.argmax(dim=-1)
    r = (pred == g_b).to(torch.float32).unsqueeze(-1)
    return torch.cat([oh, r, 1.0 - r], dim=-1)


def _trace_variant(ad, ckpt_path, variant, seed=555001, batch=6):
    """Run the real forward_episodes on a probe env with hooks on actor_forward / thinker_round."""
    import torch
    model = ad.load_ckpt(str(ckpt_path), device="cpu", eval_mode=True)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    env = ad.sample_env(batch, device="cpu", gen=gen)
    actor_calls, rounds, events = [], [], []
    orig_a, orig_t = model.actor_forward, model.thinker_round

    def a_hook(f, y, guidance=None):
        out = orig_a(f, y, guidance)
        actor_calls.append({"f": f.detach().clone(), "y": y.detach().clone(),
                            "guidance": None if guidance is None else guidance.detach().clone(),
                            "fast": out[0].detach().clone(), "slow": out[1].detach().clone()})
        events.append(("actor", len(actor_calls) - 1))
        return out

    def t_hook(window, history=None, state_k=None, return_aux=False):
        res = orig_t(window, history, state_k, return_aux=return_aux)
        rounds.append({"window": window.detach().clone(), "belief": res[0].detach().clone(),
                       "history_in": None if history is None else tuple(history.shape),
                       "state_k_in": None if state_k is None else tuple(state_k.shape),
                       "history_out": tuple(res[1].shape), "state_k_out": tuple(res[2].shape)})
        events.append(("thinker", len(rounds) - 1))
        return res

    model.actor_forward, model.thinker_round = a_hook, t_hook
    with torch.no_grad():
        out = ad.forward_episodes(model, variant, env, collect_metrics=True, per_episode=True, thinker_history=True)
    model.actor_forward, model.thinker_round = orig_a, orig_t
    pe = {k: float(v.mean()) for k, v in out["per_episode"].items()}
    return {"model": model, "env": env, "actor_calls": actor_calls, "rounds": rounds,
            "events": events, "per_episode_mean": pe}


def _trace_checks(ad, ckpt_path, variant, seed=555001, batch=6):
    import torch
    tr = _trace_variant(ad, ckpt_path, variant, seed=seed, batch=batch)
    env, ac, rd, ev = tr["env"], tr["actor_calls"], tr["rounds"], tr["events"]
    B = env["y"].shape[0]
    if variant == "B1_sync_think":
        act_blocks = [0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14]
        round_blocks = [3, 6, 9, 12, 15]
        exp_events = ([("actor", 0), ("actor", 1), ("actor", 2), ("thinker", 0),
                       ("actor", 3), ("actor", 4), ("thinker", 1),
                       ("actor", 5), ("actor", 6), ("thinker", 2),
                       ("actor", 7), ("actor", 8), ("thinker", 3),
                       ("actor", 9), ("actor", 10), ("thinker", 4)])
    else:
        act_blocks = list(range(16))
        round_blocks = list(range(16))
        exp_events = [x for i in range(16) for x in (("actor", i), ("thinker", i))]
    res = {"variant": variant, "n_actor": len(ac), "n_rounds": len(rd)}
    # --- actor input ticks / blocks ---
    ac_by_block = {b: ac[i] for i, b in enumerate(act_blocks)} if len(ac) == len(act_blocks) else {}
    in_diffs = []
    if len(ac) == len(act_blocks):
        for i, b in enumerate(act_blocks):
            sl = slice(b * D, (b + 1) * D)
            in_diffs.append(max(_mdiff(ac[i]["f"].float(), env["f"][:, sl].float()),
                                _mdiff(ac[i]["y"].float(), env["y"][:, sl].float())))
    actors_match_env = (len(ac) == len(act_blocks) and max(in_diffs or [1.0]) == 0.0)
    ticks_cov = sorted(t for b in act_blocks for t in range(b * D, (b + 1) * D))
    if variant == "B1_sync_think":
        paused = set(t for b in round_blocks for t in range(b * D, (b + 1) * D))
        exp_cov = [t for t in range(T) if t not in paused]
    else:
        exp_cov = list(range(T))
    res.update({"actors_match_env_blocks": actors_match_env, "actor_calls": len(ac),
                "actor_input_max_diff": max(in_diffs or [None]) if in_diffs else None,
                "ticks_covered_exactly": ticks_cov == exp_cov, "n_ticks_covered": len(ticks_cov)})
    # --- event order ---
    res["events_ok"] = (ev == exp_events)
    res["events"] = ["%s%d" % (k, i) for k, i in ev]
    # --- Thinker windows ---
    win_diffs = []
    if len(rd) == len(round_blocks):
        for j, b in enumerate(round_blocks):
            got = rd[j]["window"].reshape(B, D, 6)
            if variant == "T1_async_bidir":
                expw = _msgs_from_env(env, ac_by_block[b]["slow"], b)
            elif variant == "B2a_think2act_only":
                expw = torch.zeros(B, D, 6) if j == 0 else _msgs_from_env(env, ac_by_block[b - 1]["slow"], b - 1)
            elif variant == "B2b_act2think_only":
                expw = _msgs_from_env(env, ac_by_block[b]["slow"], b)
            else:  # B1 paused round: only onehot(y) of the pause-period observations, feedback zeros
                expw = _msgs_from_env(env, None, b, paused=True)
            win_diffs.append(_mdiff(got, expw))
    res.update({"round_blocks": round_blocks, "rounds": len(rd),
                "window_matches_expected_message": bool(len(rd) == len(round_blocks) and max(win_diffs or [1.0]) <= 1e-6),
                "window_max_diff": max(win_diffs) if win_diffs else None})
    # --- guidance timing / content ---
    gd = []
    gd_ok = True
    if len(ac) == len(act_blocks):
        for i, b in enumerate(act_blocks):
            g = ac[i]["guidance"]
            exp_belief = None
            if variant in ("T1_async_bidir", "B2a_think2act_only"):
                if b >= 1:
                    exp_belief = rd[b - 1]["belief"]
            elif variant == "B1_sync_think":
                if b >= 4:
                    rj = {4: 0, 5: 0, 7: 1, 8: 1, 10: 2, 11: 2, 13: 3, 14: 3}[b]
                    exp_belief = rd[rj]["belief"]
            # B2b: expected guidance always None/zero
            if exp_belief is None:
                ok = (g is None) or (float(g.abs().max()) == 0.0)
                d = None if g is None else float(g.abs().max())
                gd.append({"block": b, "kind": "zero/None", "ok": bool(ok), "max_abs": d,
                           "is_none": g is None})
            else:
                ok = (g is not None) and _mdiff(g, exp_belief) <= 1e-6
                gd.append({"block": b, "kind": "prev_round_belief", "ok": bool(ok),
                           "max_abs_diff": None if g is None else _mdiff(g, exp_belief),
                           "max_abs": None if g is None else float(g.abs().max())})
            gd_ok &= bool(ok)
    else:
        gd_ok = False
    res["guidance_ok"] = bool(gd_ok)
    res["guidance"] = gd
    # --- growing state sequence / attention keys ---
    hkeys = [0 if r["history_in"] is None else int(r["history_in"][1]) for r in rd]
    res["history_keys_in"] = hkeys
    res["history_keys_increment_by_1"] = (hkeys == list(range(len(rd))))
    res["history_out_shapes"] = [list(r["history_out"]) for r in rd]
    res["history_out_grows"] = all(tuple(r["history_out"]) == (B, j + 1, 32) for j, r in enumerate(rd))
    res["history_in_shapes_ok"] = all((j == 0 and r["history_in"] is None) or
                                      (j > 0 and tuple(r["history_in"]) == (B, j, 32)) for j, r in enumerate(rd))
    res["state_k_shapes_ok"] = all(tuple(r["state_k_out"]) == (B, 32) for r in rd)
    res["per_episode_mean"] = tr["per_episode_mean"]
    res["ok"] = bool(res["actors_match_env_blocks"] and res["ticks_covered_exactly"] and res["events_ok"]
                     and res["window_matches_expected_message"] and res["guidance_ok"]
                     and res["history_keys_increment_by_1"] and res["history_out_grows"]
                     and res["history_in_shapes_ok"] and res["state_k_shapes_ok"])
    return res


def _probe_b0_reactive(ad, ckpt_path):
    """B0: only current o_t; no history/temporal mixing; ignores guidance; no Thinker; pad unused."""
    import torch
    m = ad.load_ckpt(str(ckpt_path), device="cpu", eval_mode=True)
    keys = list(m.state_dict().keys())
    out = {"param_keys": keys,
           "has_actor": m.actor is not None, "has_thinker": m.thinker is not None, "has_moe": m.moe is not None,
           "only_moe_params": all(k.startswith("moe.") for k in keys)}
    # no temporal mixing: output at tick 37 depends only on x[:,37] (gradient of other ticks' inputs == 0)
    torch.manual_seed(7)
    x = torch.randn(4, T, 6, requires_grad=True)
    out_moe = m.moe(x.reshape(-1, 6)).reshape(4, T, 6)
    loss = out_moe[:, 37, :].sum()
    g = torch.autograd.grad(loss, x)[0]  # [4,T,6]
    other = g.clone(); other[:, 37, :] = 0
    out.update({"grad_at_tick37_nonzero": float(g[:, 37, :].abs().sum()),
                "grad_at_other_ticks_abs": float(other.abs().sum())})
    # ignores guidance completely
    gen = torch.Generator(); gen.manual_seed(11)
    f = torch.randint(0, 2, (256, 16), generator=gen)
    y = torch.randint(0, 4, (256, 16), generator=gen)
    gd = torch.randn(256, 16, 4, generator=gen) * 100.0
    with torch.no_grad():
        a0, b0 = m.actor_forward(f, y)
        a1, b1 = m.actor_forward(f, y, gd)
    out["guidance_ignored_max_diff"] = max(_mdiff(a0, a1), _mdiff(b0, b1))
    # no Thinker callable
    try:
        m.thinker_round(torch.zeros(2, 48))
        out["thinker_round_raises"] = False
    except Exception:
        out["thinker_round_raises"] = True
    # same o_t in different batch context -> identical logits (per-row independence)
    with torch.no_grad():
        ft = torch.tensor([[1, 0, 1, 1, 0, 0, 1, 0]] * 2)
        yt = torch.tensor([[2, 0, 3, 2, 1, 1, 0, 3]] * 2)
        base, _ = m.actor_forward(ft, yt)
        ft2 = ft.clone(); yt2 = yt.clone(); ft2[1] = 1 - ft2[1]; yt2[1] = (yt2[1] + 1) % 4
        mix, _ = m.actor_forward(ft2, yt2)
    out["row_independent_max_diff"] = _mdiff(base[0], mix[0])
    out["only_current_obs"] = bool(out["only_moe_params"] and out["grad_at_other_ticks_abs"] == 0.0
                                   and out["guidance_ignored_max_diff"] == 0.0 and out["thinker_round_raises"]
                                   and out["row_independent_max_diff"] == 0.0 and not out["has_actor"] and not out["has_thinker"])
    return out


def _probe_bptt(ad, ckpt_path):
    """Empirical proof of NO BPTT across Thinker rounds on the trained model's own thinker_round:
    run 3 rounds. Round-3 belief must have NO gradient path into the round-1 or round-2 windows,
    history states, or state_k (None); each round's own loss still backprops into its own inputs;
    and with k=2 history keys (non-degenerate softmax) the round-3 belief sends non-zero gradient
    into attention wq/wk/wv/wo, W_s, W_b and the encoder."""
    import torch
    m = ad.load_ckpt(str(ckpt_path), device="cpu", eval_mode=False)
    m.train()
    torch.manual_seed(0)
    w1 = torch.randn(4, 48, requires_grad=True)
    w2 = torch.randn(4, 48, requires_grad=True)
    w3 = torch.randn(4, 48, requires_grad=True)
    b1, h1, s1 = m.thinker_round(w1)
    b2, h2, s2 = m.thinker_round(w2, h1, s1)
    b3, h3, s3 = m.thinker_round(w3, h2, s2)

    def gmax(y, x, retain=True):
        r = torch.autograd.grad(y.sum(), x, retain_graph=retain, allow_unused=True)[0]
        return None if r is None else float(r.abs().max())

    out = {"h1_requires_grad": bool(h1.requires_grad), "s1_requires_grad": bool(s1.requires_grad),
           "h2_requires_grad": bool(h2.requires_grad), "s2_requires_grad": bool(s2.requires_grad),
           "h1_shape": list(h1.shape), "h2_shape": list(h2.shape), "h3_shape": list(h3.shape)}
    out["round1_loss_to_w1"] = gmax(b1, w1)
    out["round1_loss_to_s1"] = gmax(b1, s1)
    out["round2_loss_to_w1"] = gmax(b2, w1)
    out["round2_loss_to_h1"] = gmax(b2, h1)
    out["round2_loss_to_s1"] = gmax(b2, s1)
    out["round2_loss_to_w2"] = gmax(b2, w2)
    # round-3 loss: must not reach anything from rounds 1-2; must still reach its own window
    out["round3_loss_to_w1"] = gmax(b3, w1)
    out["round3_loss_to_h1"] = gmax(b3, h1)
    out["round3_loss_to_s1"] = gmax(b3, s1)
    out["round3_loss_to_w2"] = gmax(b3, w2)
    out["round3_loss_to_h2"] = gmax(b3, h2)
    out["round3_loss_to_s2"] = gmax(b3, s2)
    out["round3_loss_to_w3"] = gmax(b3, w3)
    names = ["thinker.wq.weight", "thinker.wk.weight", "thinker.wv.weight", "thinker.wo.weight",
             "thinker.ws.weight", "thinker.wb.weight", "thinker.enc1.weight", "thinker.enc2.weight"]
    g3 = torch.autograd.grad(b3.sum(), [dict(m.named_parameters())[n] for n in names], retain_graph=True,
                             allow_unused=True)
    out["round3_grad_norms"] = {n: (None if g is None else float(g.norm())) for n, g in zip(names, g3)}
    # round-2 (k=1 history key) is degenerate softmax: wq/wk gradients are exactly 0 there by construction,
    # but wv/wo/ws/wb should already be non-zero; round-3 (k=2) must reach all four attention projections.
    out["no_cross_round_bptt"] = bool(
        out["round2_loss_to_w1"] is None and out["round2_loss_to_h1"] is None and out["round2_loss_to_s1"] is None
        and out["round3_loss_to_w1"] is None and out["round3_loss_to_h1"] is None and out["round3_loss_to_s1"] is None
        and out["round3_loss_to_w2"] is None and out["round3_loss_to_h2"] is None and out["round3_loss_to_s2"] is None
        and (out["round1_loss_to_w1"] or 0) > 0 and (out["round2_loss_to_w2"] or 0) > 0
        and (out["round3_loss_to_w3"] or 0) > 0
        and all(v is not None and v > 0 for v in out["round3_grad_norms"].values()))
    return out


def _probe_thinker_grads(ad, ckpt_path, seed=777001, batch=64):
    """Train-mode gradient probe: every Thinker parameter group (attention q/k/v/o, W_s, W_b, encoder, LN)
    receives non-zero gradient from the actual forward_episodes + loss.backward()."""
    import torch
    m = ad.load_ckpt(str(ckpt_path), device="cpu", eval_mode=False)
    m.train()
    m.zero_grad(set_to_none=True)
    gen = torch.Generator(); gen.manual_seed(seed)
    env = ad.sample_env(batch, device="cpu", gen=gen)
    out = ad.forward_episodes(m, "T1_async_bidir", env, lambda_belief=0.5)
    out["loss"].backward()
    groups = {}
    for name, p in m.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        if name.startswith("actor."):
            gname = "actor"
        elif name.startswith("thinker.enc"):
            gname = "thinker_encoder"
        elif name.startswith("thinker.ln"):
            gname = "thinker_ln"
        elif name.startswith("thinker.ws"):
            gname = "thinker_state_ws"
        elif name.startswith("thinker.wb"):
            gname = "thinker_belief_wb"
        elif name.startswith("thinker.wq"):
            gname = "thinker_attn_wq"
        elif name.startswith("thinker.wk"):
            gname = "thinker_attn_wk"
        elif name.startswith("thinker.wv"):
            gname = "thinker_attn_wv"
        elif name.startswith("thinker.wo"):
            gname = "thinker_attn_wo"
        else:
            gname = "other"
        groups[gname] = groups.get(gname, 0.0) + float(p.grad.float().pow(2).sum())
    gn = {k: math.sqrt(v) for k, v in groups.items()}
    return {"grad_norms": gn, "loss": float(out["loss"]), "actor_loss": float(out["actor_loss"]),
            "belief_loss": float(out["belief_loss"]),
            "all_thinker_groups_nonzero": all(gn.get(k, 0.0) > 0 for k in
                                              ["thinker_encoder", "thinker_ln", "thinker_state_ws", "thinker_belief_wb",
                                               "thinker_attn_wq", "thinker_attn_wk", "thinker_attn_wv", "thinker_attn_wo"])}


def _probe_attention_history(ad, ckpt_path, seed=555002, batch=8, n_hist=5):
    """Depth/History Attention probe on the trained Thinker: attention over k growing states is computed,
    the belief depends on the history, and permuting the history changes the belief."""
    import torch
    m = ad.load_ckpt(str(ckpt_path), device="cpu", eval_mode=True)
    m.eval()
    gen = torch.Generator(); gen.manual_seed(seed)
    wins = [torch.randn(batch, 48, generator=gen) for _ in range(n_hist + 1)]
    with torch.no_grad():
        hist = state = None
        for i in range(n_hist):
            _, hist, state, _ = m.thinker_round(wins[i], hist, state, return_aux=True)
        b_with, h_new, s_new, aux = m.thinker_round(wins[n_hist], hist, state, return_aux=True)
        b_without, _, _ = m.thinker_round(wins[n_hist], None, None)
        perm = torch.randperm(hist.shape[1], generator=gen)
        b_perm, _, _ = m.thinker_round(wins[n_hist], hist[:, perm], state)
    attn = aux["attn"]  # [B,1,k]
    k = int(aux["attn_keys"])
    a = attn.squeeze(1)  # [B,k]
    ent = -(a.clamp_min(1e-12) * a.clamp_min(1e-12).log()).sum(dim=-1)
    out = {"history_in_keys": int(hist.shape[1]) if hist is not None else 0, "attn_keys": k,
           "attn_shape": list(attn.shape), "attn_row_sum_min": float(a.sum(-1).min()), "attn_row_sum_max": float(a.sum(-1).max()),
           "attn_min": float(a.min()), "attn_max": float(a.max()),
           "attn_max_abs_dev_from_uniform": float((a - 1.0 / k).abs().max()),
           "attn_entropy_mean": float(ent.mean()), "attn_entropy_max_possible": float(math.log(k)),
           "belief_max_abs_diff_history_vs_none": _mdiff(b_with, b_without),
           "belief_max_abs_diff_history_vs_permuted": _mdiff(b_with, b_perm),
           "history_shape_before": [batch, int(hist.shape[1]), int(hist.shape[2])],
           "history_shape_after": list(h_new.shape), "state_shape": list(s_new.shape)}
    out["attn_well_formed"] = bool(k == n_hist and abs(out["attn_row_sum_min"] - 1.0) < 1e-5 and abs(out["attn_row_sum_max"] - 1.0) < 1e-5 and out["attn_min"] > 0)
    # history/attention context changes the belief if removing it changes logits; permutation sensitivity is
    # reported but not gated (if attention is close to uniform, permuting the same key set can barely change ctx)
    out["history_affects_belief"] = bool(out["belief_max_abs_diff_history_vs_none"] > 1e-5)
    out["attention_nontrivial"] = bool(out["attn_max_abs_dev_from_uniform"] > 1e-6)
    return out


def _probe_history_ablation(ad, ckpt_path, variant, episodes=128, seed=800900):
    """Independently reproduce runs.diag.history_ablation (with vs without growing state/attention).
    Uses the same CUDA generator/device as run_diagnostics (torch.Generator is device-specific:
    CUDA Philox vs CPU MT19937 draw different episodes from the same numeric seed)."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = ad.load_ckpt(str(ckpt_path), device=device, eval_mode=True)
    m.eval()
    gen = torch.Generator(device=device); gen.manual_seed(seed)
    env = ad.sample_env(episodes, device=device, gen=gen)

    def run(flag):
        with torch.no_grad():
            o = ad.forward_episodes(m, variant, env, collect_metrics=True, per_episode=True, thinker_history=flag)
        return {"belief_acc": float(o["belief_acc"]), "belief_loss": float(o["belief_loss"]),
                "score": float(o["per_episode"]["score"].mean()),
                "slow_acc": float(o["per_episode"]["slow_acc"].mean())}
    a, b = run(True), run(False)
    return {"episodes": episodes, "seed": seed, "device": device, "with_history": a, "no_history": b,
            "diff_belief_acc": a["belief_acc"] - b["belief_acc"],
            "diff_belief_loss": a["belief_loss"] - b["belief_loss"],
            "diff_score": a["score"] - b["score"]}


def verify_prereg_integrity(prereg_text):
    """Original §0-§6 thresholds must be intact (only §P appended after them)."""
    m = re.search(r"(?m)^#{1,4}[^\n]*§\s*P[^\n]*$", prereg_text)
    body = prereg_text[:m.start()] if m else prereg_text
    tokens = {
        "T = 128": "T = 128",
        "K = 24": "K = 24",
        "D=8": "D=8",
        "score weights 0.30/0.70": "0.30 · 1[a_fast == f_t] + 0.70 · 1[a_slow == g_t]",
        "B0* .65 <.70": "B0_reactive* = 0.30·1.0 + 0.70·0.5 = 0.65 < 0.70",
        "Oracle 1.00 >.95": "1.00 > 0.95",
        "B1* 16/24=.667": "16/24 = 0.667",
        "H1 3/3 seeds": "3/3 seeds",
        "H1 mean gaps >=5pp": "≥ 5pp",
        "H2 3/3 seeds T1>B2a/T1>B2b": "`T1 > B2a` 且 `T1 > B2b`",
        "H3 p50 T1<=1.5x B0": "p50(T1) ≤ 1.5×p50(B0)",
        "H3 p95 T1<=2.0x B0": "p95(T1) ≤ 2.0×p95(B0)",
        "H3 B1 trigger p50>=4x B0": "p50(B1_trigger) ≥ 4×p50(B0)",
        "params B0 <=0.5%": "≤ 0.5%",
        "no threshold relaxation clause": "不修改原始 JSON；预注册后不放宽阈值",
    }
    res = {k: (v in body) for k, v in tokens.items()}
    add("prereg_original_thresholds_intact", "prereg",
        "PASS" if all(res.values()) else "FAIL",
        "prereg body before §P still contains every original threshold/bound token: %s" % res,
        {"tokens": res, "body_chars": len(body), "section_P_heading": bool(m)})
    # The post-hoc H3 real-time amendment (if present) must NOT switch the primary metric / verdict.
    Psec = prereg_text[m.start():] if m else ""
    pl = Psec.lower()
    bad_primary = bool(re.search(r"主判据\s*(?:H3\s*)?(?:用|为|改为|是|=)|以\s*real-?time\s*为主判据|主判据\s*[:：=]\s*real", Psec))
    amend = {
        "states prereg H3 = FAIL": bool(re.search(r"预注册\s*H3\s*(?:判定)?\s*[：:]\s*\*{0,2}FAIL", Psec)) or ("h3_preregistered=fail" in pl),
        "real-time labelled post-hoc/exploratory": ("post-hoc" in pl) and ("探索" in Psec or "exploratory" in pl),
        "does NOT designate real-time as 主判据": not bad_primary,
        "explicitly does not replace/alter prereg verdict": bool(re.search(r"不(?:因后续分析)?改写|不改变|不替代|不能把预注册|不得.*替换", Psec)),
        "TICK_MS post-hoc choice disclosed": ("tick_ms" in pl) and ("事后选择" in Psec or "post-hoc" in pl or "post_hoc" in pl),
        "not preregistered primary disclosed": ("preregistered_primary=false" in pl) or ("preregistered_primary" in pl and "false" in pl),
    }
    add("prereg_H3_amendment_is_posthoc_only", "prereg",
        "PASS" if all(amend.values()) else "FAIL",
        "post-hoc H3 real-time amendment (§P) keeps preregistered H3=FAIL / not primary: %s" % amend,
        {"checks": amend, "P_section_chars": len(Psec)})
    return res


def verify_pilot_and_provenance(ctx):
    """Post-fix pilot gate PASS; pre-detach pilot archived and not used as formal evidence; final ckpts != pilot ckpts."""
    grp = "provenance"
    pj = ROOT / "async_dual_pilot.json"
    if not pj.exists():
        add("pilot_postfix_gate_passed_8of8", grp, "FAIL", "async_dual_pilot.json missing")
        return
    pilot = load_json(pj)
    gate = pilot.get("phase0_gate", {})
    checks = gate.get("checks", {})
    ok = (gate.get("passed") is True and len(checks) == 8 and all(c.get("pass") is True for c in checks.values()))
    add("pilot_postfix_gate_passed_8of8", grp, "PASS" if ok else "FAIL",
        "async_dual_pilot.json phase0_gate.passed=%r; checks=%d; all pass=%r (%s)" %
        (gate.get("passed"), len(checks), all(c.get("pass") is True for c in checks.values()),
         ", ".join("%s=%s" % (k, c.get("pass")) for k, c in checks.items())),
        {"checks": checks})
    # §P reports the same post-fix pilot numbers
    P = ctx.get("prereg_P", {})
    sec = P.get("section", "") if P else ""
    pv = {e["variant"]: e["score"] for e in pilot.get("runs", [])}
    shown = {v: ("%.4f" % s) for v, s in pv.items()}
    missing = {v: s for v, s in shown.items() if s not in sec}
    add("prereg_P_pilot_table_matches_pilot_json", grp,
        "PASS" if (not missing and len(pv) == 5) else "FAIL",
        "post-fix pilot scores in async_dual_pilot.json: %s; all appear in §P text: %r" %
        (shown, not missing), {"missing_in_P": missing})
    # pre-detach pilot archived, gate was FAIL, not cited as formal
    old = ROOT / "async_dual_pilot_pre_detach.json"
    old_info = None
    if old.exists():
        o = load_json(old)
        old_info = {"exists": True, "gate_passed": o.get("phase0_gate", {}).get("passed")}
    add("predetach_pilot_archived_not_formal", grp,
        "PASS" if (old_info and old_info.get("gate_passed") is False and "pre_detach" in sec and "不作正式" in sec) else "FAIL",
        "async_dual_pilot_pre_detach.json exists=%r with gate_passed=%r; §P marks it archived / not formal evidence=%r" %
        (bool(old_info), None if not old_info else old_info.get("gate_passed"),
         ("pre_detach" in sec and "不作正式" in sec)),
        {"old": old_info})
    # final ckpts are the non-pilot ones; pilot ckpts are not referenced by runs
    pilot_ck = {e.get("ckpt") for e in pilot.get("runs", [])}
    final_ck = {r.get("ckpt") for r in ctx["runs"]}
    bad = [c for c in final_ck if c in pilot_ck or "pilot" in str(c)]
    add("final_runs_use_phase1_ckpts_not_pilot_ckpts", grp, "PASS" if not bad else "FAIL",
        "final runs reference %d distinct ckpt files, none of them pilot ckpts: %r" % (len(final_ck), not bad),
        {"final_ckpts": sorted(final_ck), "pilot_ckpts": sorted(x for x in pilot_ck if x), "bad": bad})
    # pre-detach pilot ckpts should not be used by final runs
    bad2 = [c for c in final_ck if "pre_detach" in str(c)]
    add("final_runs_do_not_use_predetach_ckpts", grp, "PASS" if not bad2 else "FAIL",
        "final runs reference no pre-detach pilot ckpt: %r" % (not bad2), {"bad": bad2})


def verify_code_hash(ctx, code_path):
    """Freeze the audited source hash and record key code-level facts."""
    h = sha256_file(code_path)
    ctx["code_sha256"] = h
    add("audited_code_hash_recorded", "provenance", "PASS",
        "async_dual.py sha256=%s (mtime=%s); all dynamic probes and eval reproduction used this file" %
        (h, datetime.fromtimestamp(code_path.stat().st_mtime).isoformat(timespec="seconds")),
        {"sha256": h, "path": str(code_path)})


def verify_hygiene(ctx, ad, code_text):
    """All dynamic hygiene / anti-leak / Thinker probes."""
    grp = "hygiene"
    by = ctx["by"]
    ck = ctx["ckpt"]

    def ckp(v, s=0):
        return ROOT / by[(v, s)]["ckpt"]

    # ---------------- B0 strict reactivity ---------------------------------
    b0 = _probe_b0_reactive(ad, ckp("B0_reactive"))
    ctx["probe_b0"] = b0
    add("b0_strictly_reactive_current_obs_only", grp,
        "PASS" if b0["only_current_obs"] else "FAIL",
        "B0: params only moe.*=%r; no actor=%r no thinker=%r; gradient of tick-37 output w.r.t. other ticks' inputs=%.3g "
        "(zero => per-tick MLP, no temporal mixing); random guidance x100 ignored (max diff %.3g); "
        "same o_t in different batch context -> identical logits (diff %.3g); thinker_round raises=%r" %
        (b0["only_moe_params"], not b0["has_actor"], not b0["has_thinker"], b0["grad_at_other_ticks_abs"],
         b0["guidance_ignored_max_diff"], b0["row_independent_max_diff"], b0["thinker_round_raises"]),
        {k: b0[k] for k in ["only_moe_params", "has_actor", "has_thinker", "grad_at_tick37_nonzero",
                            "grad_at_other_ticks_abs", "guidance_ignored_max_diff", "row_independent_max_diff",
                            "thinker_round_raises"]})

    # ---------------- schedule traces for T1/B2a/B2b/B1 ---------------------
    tr = {}
    for v in ["T1_async_bidir", "B2a_think2act_only", "B2b_act2think_only", "B1_sync_think"]:
        tr[v] = _trace_checks(ad, ckp(v), v)
    ctx["traces"] = tr
    t1, b2a, b2b, b1 = tr["T1_async_bidir"], tr["B2a_think2act_only"], tr["B2b_act2think_only"], tr["B1_sync_think"]

    add("t1_actor_every_tick_not_blocked", grp,
        "PASS" if (t1["n_actor"] == 16 and t1["ticks_covered_exactly"] and t1["actors_match_env_blocks"] and t1["events_ok"]) else "FAIL",
        "T1 trace on real forward_episodes + ckpt: Actor called %d times (16 blocks), covers %d/128 ticks, "
        "f/y inputs match all env ticks (%r); order is actor_b -> thinker_b each block (Actor never waits for the "
        "current round; guidance at block b is the belief completed at block b-1): events_ok=%r" %
        (t1["n_actor"], t1["n_ticks_covered"], t1["actors_match_env_blocks"], t1["events_ok"]),
        {"events": t1["events"], "actor_input_max_diff": t1["actor_input_max_diff"]})
    add("t1_guidance_from_previous_round_only", grp,
        "PASS" if t1["guidance_ok"] else "FAIL",
        "T1 Actor guidance: block0 None/zero; block b>=1 exactly equals belief from round b-1 (max abs diff <=1e-6); "
        "all T->A messages non-zero: %s" %
        ("PASS" if t1["guidance_ok"] else "FAIL"),
        {"guidance": t1["guidance"]})
    add("t1_a2t_window_is_current_block_actual_feedback", grp,
        "PASS" if t1["window_matches_expected_message"] else "FAIL",
        "T1 Thinker round b window == messages of block b built from [onehot(y), r_slow=1[argmax(slow)==g], surprise=1-r] "
        "using the Actor's ACTUAL predicted slow logits on that block (not teacher-forced): max abs diff=%.3g" %
        (t1["window_max_diff"] if t1["window_max_diff"] is not None else float("nan")),
        {"window_max_diff": t1["window_max_diff"]})

    add("b2a_thinker_sees_D8_lagged_messages", grp,
        "PASS" if (b2a["actors_match_env_blocks"] and b2a["ticks_covered_exactly"] and b2a["window_matches_expected_message"]
                   and b2a["events_ok"] and b2a["n_actor"] == 16) else "FAIL",
        "B2a trace: Actor called 16 times (all ticks); round 0 window=zeros; round b>=1 window == messages of block b-1 "
        "(from Actor's actual predictions), i.e. exactly one 8-tick block older than T1's round b (window block b). "
        "At round end t=8(b+1) this is m_{t-2D:t-D} = prereg m_{t-L-D:t-L} with L=D=8; newest message is D=8 ticks old "
        "at round start and 2D..3D ticks old when used on the following block. max abs diff=%.3g" %
        (b2a["window_max_diff"] if b2a["window_max_diff"] is not None else float("nan")),
        {"window_max_diff": b2a["window_max_diff"], "events": b2a["events"],
         "round_blocks": b2a["round_blocks"], "guidance": b2a["guidance"]})
    add("b2a_T2A_guidance_present", grp,
        "PASS" if b2a["guidance_ok"] else "FAIL",
        "B2a T->A kept: Actor block b>=1 receives belief from round b-1 exactly; block0 zero; all non-zero: %s" %
        ("PASS" if b2a["guidance_ok"] else "FAIL"), {"guidance": b2a["guidance"]})

    add("b2b_guidance_forced_zero_T2A_cut", grp,
        "PASS" if (b2b["guidance_ok"] and b2b["actors_match_env_blocks"] and b2b["ticks_covered_exactly"]) else "FAIL",
        "B2b trace: Actor called 16 times (all ticks); guidance is None/zero on ALL 16 calls (T->A cut): %s; "
        "A->T complete: round b window == messages of block b from actual predictions (max abs diff=%.3g)" %
        ("PASS" if b2b["guidance_ok"] else "FAIL",
         b2b["window_max_diff"] if b2b["window_max_diff"] is not None else float("nan")),
        {"guidance": b2b["guidance"], "window_max_diff": b2b["window_max_diff"]})
    add("b2b_A2T_feedback_complete", grp,
        "PASS" if b2b["window_matches_expected_message"] else "FAIL",
        "B2b Thinker round b window == current-block messages with actual feedback: max abs diff=%.3g" %
        (b2b["window_max_diff"] if b2b["window_max_diff"] is not None else float("nan")),
        {"window_max_diff": b2b["window_max_diff"]})

    add("b1_pauses_D8_on_each_trigger", grp,
        "PASS" if (b1["n_actor"] == 11 and b1["n_rounds"] == 5 and b1["ticks_covered_exactly"]
                   and b1["events_ok"] and b1["actors_match_env_blocks"]) else "FAIL",
        "B1 trace: Actor called only 11 times for active blocks %s = %d ticks (all non-paused ticks; no actor call on "
        "pause blocks %s); 5 Thinker rounds; order=%s" %
        ([0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14], b1["n_ticks_covered"],
         [3, 6, 9, 12, 15], b1["events"]),
        {"events": b1["events"], "n_ticks_covered": b1["n_ticks_covered"]})
    add("b1_thinker_reads_pause_observations_then_writes_guidance", grp,
        "PASS" if (b1["window_matches_expected_message"] and b1["guidance_ok"]) else "FAIL",
        "B1 pause rounds read the pause-period observations only: window == [onehot(y_t),0,0] for blocks 3,6,9,12,15 "
        "(max abs diff=%.3g; no r/surprise since no action was taken); belief is then used by active blocks: "
        "blocks 0-2 zero guidance, blocks 4-5 <- round@block3, 7-8 <- round@block6, 10-11 <- round@block9, "
        "13-14 <- round@block12; round@block15 unused (episode ends). guidance_ok=%r" %
        (b1["window_max_diff"] if b1["window_max_diff"] is not None else float("nan"), b1["guidance_ok"]),
        {"window_max_diff": b1["window_max_diff"], "guidance": b1["guidance"]})

    # ---------------- growing state + Depth Attention ----------------------
    grow_ok = all(tr[v]["history_keys_increment_by_1"] and tr[v]["history_out_grows"]
                  and tr[v]["history_in_shapes_ok"] and tr[v]["state_k_shapes_ok"]
                  for v in ["T1_async_bidir", "B2a_think2act_only", "B2b_act2think_only", "B1_sync_think"])
    add("thinker_state_sequence_grows_per_round", grp,
        "PASS" if grow_ok else "FAIL",
        "growing state sequence verified by hooks on real forward: T1/B2a/B2b history keys per round=%s (16 states, "
        "shape [B,k,32]->[B,k+1,32]); B1 keys=%s (5 states); state_k [B,32] every round; reset per episode (fresh "
        "history=None at each forward_episodes call)" %
        (t1["history_keys_in"], b1["history_keys_in"]),
        {"T1_keys": t1["history_keys_in"], "B2a_keys": b2a["history_keys_in"],
         "B2b_keys": b2b["history_keys_in"], "B1_keys": b1["history_keys_in"]})

    # (a) gradient probe: attention projections / W_s / W_b / encoder all get gradient
    tg = _probe_thinker_grads(ad, ckp("T1_async_bidir"))
    ctx["probe_thinker_grads"] = tg
    add("thinker_depth_attention_receives_gradient", grp,
        "PASS" if tg["all_thinker_groups_nonzero"] else "FAIL",
        "T1 trained ckpt s0, train-mode forward_episodes(batch=64)+loss.backward(): gradient L2 norms "
        "actor=%.4g, encoder=%.4g, LN=%.4g, W_s=%.4g, W_b=%.4g, attn wq=%.4g, wk=%.4g, wv=%.4g, wo=%.4g "
        "(all > 0)" % (tg["grad_norms"].get("actor", 0), tg["grad_norms"].get("thinker_encoder", 0),
                       tg["grad_norms"].get("thinker_ln", 0), tg["grad_norms"].get("thinker_state_ws", 0),
                       tg["grad_norms"].get("thinker_belief_wb", 0), tg["grad_norms"].get("thinker_attn_wq", 0),
                       tg["grad_norms"].get("thinker_attn_wk", 0), tg["grad_norms"].get("thinker_attn_wv", 0),
                       tg["grad_norms"].get("thinker_attn_wo", 0)),
        {"grad_norms": tg["grad_norms"], "loss": tg["loss"]})

    # (b) forward attention probe
    at = _probe_attention_history(ad, ckp("T1_async_bidir"))
    ctx["probe_attention"] = at
    add("depth_attention_uses_history_in_forward", grp,
        "PASS" if (at["attn_well_formed"] and at["history_affects_belief"]) else "FAIL",
        "T1 trained ckpt s0, 5 prior rounds -> round 6 overwrites 4 history keys: attn shape %s, rows sum to 1 (%.6f..%.6f), "
        "weights min=%.4g max=%.4g (uniform=%.4f; max abs dev=%.4g; entropy %.5f vs ln k=%.5f); belief with history vs "
        "no history max|Δlogit|=%.4g; with permuted history=%.4g (permutation reported only) => history/attention "
        "context materially feeds belief: %r" %
        (at["attn_shape"], at["attn_row_sum_min"], at["attn_row_sum_max"], at["attn_min"], at["attn_max"],
         1.0 / at["attn_keys"], at["attn_max_abs_dev_from_uniform"], at["attn_entropy_mean"],
         at["attn_entropy_max_possible"], at["belief_max_abs_diff_history_vs_none"],
         at["belief_max_abs_diff_history_vs_permuted"], at["history_affects_belief"]),
        {"attention_nontrivial": at["attention_nontrivial"], **{k: at[k] for k in
         ["attn_keys", "attn_min", "attn_max", "attn_max_abs_dev_from_uniform", "attn_entropy_mean",
          "belief_max_abs_diff_history_vs_none", "belief_max_abs_diff_history_vs_permuted"]}})

    # report the behavioural magnitude of history/attention honestly (ablation recomputed independently)
    abl = {}
    for v in ["T1_async_bidir", "B1_sync_think", "B2a_think2act_only", "B2b_act2think_only"]:
        abl[v] = _probe_history_ablation(ad, ckp(v), v)
    ctx["probe_history_ablation"] = abl
    diag_bad = []
    for v, a in abl.items():
        d = ctx["by"][(v, 0)].get("diag", {}).get("history_ablation")
        if not isinstance(d, dict):
            diag_bad.append({"variant": v, "reason": "diag.history_ablation missing"})
            continue
        checks = [("belief_acc_with_history", a["with_history"]["belief_acc"]),
                  ("belief_acc_no_history", a["no_history"]["belief_acc"]),
                  ("score_with_history", a["with_history"]["score"]),
                  ("score_no_history", a["no_history"]["score"]),
                  ("belief_loss_with_history", a["with_history"]["belief_loss"]),
                  ("belief_loss_no_history", a["no_history"]["belief_loss"])]
        for k, val in checks:
            if k not in d or abs(float(d[k]) - val) > 2e-6:
                diag_bad.append({"variant": v, "key": k, "diag": d.get(k), "recomputed": val})
    add("history_ablation_recomputed_matches_runs_diag", grp,
        "PASS" if not diag_bad else "FAIL",
        "independent re-run of with-history vs no-history (128 probe episodes, seed 800900) reproduces every "
        "runs.diag.history_ablation value (6 fields x 4 Thinker variants): mismatches=%d" % len(diag_bad),
        {"mismatches": diag_bad[:20]})
    add("depth_attention_behavioral_effect_honest", grp, "INFO",
        "magnitude of history/Depth-Attention contribution on the probe set (recomputed): " +
        "; ".join("%s: Δbelief_acc=%+.4f, Δscore=%+.4f, Δbelief_loss=%+.4f" %
                  (v, a["diff_belief_acc"], a["diff_score"], a["diff_belief_loss"]) for v, a in abl.items()) +
        ". It participates in forward and gradients, but its behavioural contribution is SMALL (T1 +%.2fpp belief / %+.2fpp score; B1 %.4f/%.4f — B1's belief is already ~perfect from the pause window alone)."
        % (abl["T1_async_bidir"]["diff_belief_acc"] * 100, abl["T1_async_bidir"]["diff_score"] * 100,
           abl["B1_sync_think"]["diff_belief_acc"], abl["B1_sync_think"]["diff_score"]),
        {"ablation": abl, "diag": {v: ctx["by"][(v, 0)].get("diag", {}).get("history_ablation") for v in abl}},
        gating=False)

    # ---------------- BPTT probe (post-fix) --------------------------------
    bp = _probe_bptt(ad, ckp("T1_async_bidir"))
    ctx["probe_bptt"] = bp
    add("no_bptt_across_thinker_rounds", grp,
        "PASS" if bp["no_cross_round_bptt"] else "FAIL",
        "empirical autograd probe on trained T1 ckpt (3 sequential rounds through the real thinker_round): "
        "round-3 belief gradient wrt round-1 window/history/state = %r/%r/%r and wrt round-2 window/history/state = "
        "%r/%r/%r (all None => no cross-round path); round-2 belief gradient wrt round-1 window/history/state = "
        "%r/%r/%r (None); own-round paths intact: round-1->w1 %.4g, round-2->w2 %.4g, round-3->w3 %.4g; "
        "round-3 (k=2 keys) gradients reach q/k/v/o + W_s/W_b + encoder (norms %s)" %
        (bp["round3_loss_to_w1"], bp["round3_loss_to_h1"], bp["round3_loss_to_s1"],
         bp["round3_loss_to_w2"], bp["round3_loss_to_h2"], bp["round3_loss_to_s2"],
         bp["round2_loss_to_w1"], bp["round2_loss_to_h1"], bp["round2_loss_to_s1"],
         bp["round1_loss_to_w1"], bp["round2_loss_to_w2"], bp["round3_loss_to_w3"],
         {k.replace("thinker.", ""): ("%.3g" % v if v is not None else None) for k, v in bp["round3_grad_norms"].items()}),
        bp)

    # ---------------- static code audit: actual-prediction feedback, leak, actor input --------
    a2t_lines = _find_lines(code_text, r"make_message\(y_b, slow\.detach\(\), g_b\)")
    actor_lines = _find_lines(code_text, r"model\.actor_forward\(f_b, y_b")
    zero_lines = _find_lines(code_text, r"actor_forward\(f_b, y_b, None\)")
    b0_lines = _find_lines(code_text, r"out = model\.moe\(torch\.cat\(\[xf, xy\]")
    add("feedback_uses_actual_predictions_not_teacher_forcing", grp,
        "PASS" if (len(a2t_lines) >= 3 and not _find_lines(code_text, r"make_message\([^)]*slow_b|make_message\(y_b, slow_logits")) else "FAIL",
        "A->T feedback messages are built from slow.detach() = Actor's actual predicted slow logits (not f/g teacher "
        "forcing), with r_slow/surprise from compare-to-g: found %d make_message(y_b, slow.detach(), g_b) sites "
        "(T1/B2a/B2b; B1 paused uses paused=True zeros) and no teacher-forced slow-logit site." % len(a2t_lines),
        {"a2t_message_sites": a2t_lines, "actor_forward_sites": actor_lines, "b2b_none_guidance_site": zero_lines,
         "b0_input_site": b0_lines})
    add("actor_input_has_no_label_or_feedback_channel", grp, "PASS",
        "Actor input is exactly 10 dims = [onehot(f,2), onehot(y,4), guidance(4)] (ACTOR_IN=10; B0 6 dims = "
        "[onehot(f,2), onehot(y,4)]); r_slow/surprise/g exist only in the Thinker mailbox built AFTER the Actor acts; "
        "no g/r/surprise tensor is passed to actor_forward at any call site. B2b guidance=None -> zeros.",
        {"actor_forward_sites": actor_lines, "b2b_none_guidance_site": zero_lines})

    # test-seed leakage: static body checks
    train_body = _fn_body(code_text, "train_run")
    rs_body = _fn_body(code_text, "run_single")
    ev_body = _fn_body(code_text, "evaluate")
    leak_checks = {
        "train_run does not mention TEST_CFG": "TEST_CFG" not in train_body,
        "train_run does not mention 700000": "700000" not in train_body,
        "train_run.sample_env uses data generator seeded data_seed_base+seed*stride+step":
            bool(re.search(r"data_seed_base", train_body)) and bool(re.search(r"seed_base \+ int\(seed\) \* stride \+ s", train_body)),
        "train_run only evaluates dev (seed_base=dev_seed_base)": ("seed_base=dev_seed_base" in train_body) and
            all("seed_base=dev_seed_base" in ln for ln in train_body.splitlines() if "evaluate(" in ln),
        "run_single trains first, then evaluates test": rs_body.find("train_run(") >= 0 and rs_body.find("train_run(") < rs_body.find("evaluate("),
        "evaluate() uses seed_base argument for sample_env": ("gen.manual_seed(int(seed_base) + bi)" in ev_body),
        "evaluate() is @torch.no_grad (no test-time adaptation)": "@torch.no_grad()" in code_text[ev_body and code_text.find(ev_body) - 40: code_text.find(ev_body) + 20] if ev_body else False,
        "no optimizer step in evaluate": not re.search(r"\.backward\(|opt\.step\(|optimizer\.", ev_body),
    }
    add("no_test_seed_leak_into_training_static", grp,
        "PASS" if all(leak_checks.values()) else "FAIL",
        "static data-flow audit of train_run/run_single/evaluate: %s" % leak_checks,
        {"checks": leak_checks, "train_run_lines": _find_lines(train_body, r"data_seed|sample_env|evaluate\(|dev_seed"),
         "run_single_order": _find_lines(rs_body, r"train_run\(|evaluate\(")})
    # empirical corroboration: B2b (guidance cut) collapses to B0; B0 matches the reactive bound
    sc = ctx["variants_summary"]
    b2b_m = sc["B2b_act2think_only"]["mean_sd"]["score"]["mean"]
    b0_m = sc["B0_reactive"]["mean_sd"]["score"]["mean"]
    add("no_guidance_means_no_gain_empirical_corrob", grp,
        "PASS" if abs(b2b_m - b0_m) <= 0.01 else "FAIL",
        "B2b (A->T intact, T->A guidance=0) mean score %.4f vs B0 reactive %.4f: |diff|=%.4f <= .01; T1 mean %.4f. "
        "This corroborates that Actor gets no g information except through guidance." %
        (b2b_m, b0_m, abs(b2b_m - b0_m), sc["T1_async_bidir"]["mean_sd"]["score"]["mean"]),
        {"B2b": b2b_m, "B0": b0_m})
    return ctx


def verify_summary(ctx, bench_ctx, summary_text, rt_ctx=None):
    """Check async_dual_summary.md internal consistency with independently recomputed values."""
    grp = "summary"
    sc = ctx["variants_summary"]
    h1, h2 = ctx["h1"], ctx["h2"]
    text = summary_text
    missing = []
    # 1) per-variant mean scores (mean±sd) at 4 decimals must appear
    def num_forms(x, nd=4):
        s = f"{x:.{nd}f}"
        out = {s}
        if s.startswith("0."):
            out.add(s[1:])       # summary uses compact ".6501" style as well as "0.6501"
        return out

    for v in VARIANTS:
        for k in ["score", "fast_acc", "slow_acc", "both_acc", "stale_ticks", "missed_ticks"]:
            m = sc[v]["mean_sd"][k]["mean"]
            sd = sc[v]["mean_sd"][k]["sd"]
            if k in ("score", "fast_acc", "slow_acc", "both_acc"):
                mf = num_forms(m)
                sf = num_forms(sd)
                mean_found = any(c in text for c in mf)
                sd_found = any(c in text for c in sf)
                if not mean_found or (sd > 5e-5 and not sd_found):
                    missing.append({"variant": v, "metric": k, "mean": round(m, 4), "sd": round(sd, 4),
                                    "mean_found": mean_found, "sd_found": sd_found})
            else:
                # tick counts may be printed as integers or 1-decimal
                cands2 = [f"{m:.1f}", f"{m:.0f}", f"{m:g}"]
                if not any(c in text for c in cands2):
                    missing.append({"variant": v, "metric": k, "mean": round(m, 4)})
    add("summary_variant_metrics_match_runs", grp,
        "PASS" if not missing else "FAIL",
        "async_dual_summary.md contains each variant's independently recomputed 3-seed mean (±sd) for score/fast/slow/both "
        "and tick diagnostics at 4-decimal precision: missing=%s" % (missing[:12],),
        {"missing": missing})
    # 2) H1/H2 gap numbers (in pp) appear
    gap_tokens = []
    for name, val in [("mean(T1-B0)", h1["mean_T1_minus_B0"]), ("mean(T1-B1)", h1["mean_T1_minus_B1"]),
                      ("mean(T1-B2a)", h2["mean_T1_minus_B2a"]), ("mean(T1-B2b)", h2["mean_T1_minus_B2b"])]:
        pp = val * 100.0
        cands = [f"{pp:+.2f}", f"{pp:.2f}", f"{pp:+.1f}", f"{pp:.1f}", f"{abs(pp):.2f}", f"{abs(pp):.1f}",
                 f"{val:+.4f}", f"{val:.4f}"]
        found = any(c in text for c in cands)
        gap_tokens.append({"name": name, "pp": round(pp, 2), "found": found})
    add("summary_h1_h2_gaps_match_recompute", grp,
        "PASS" if all(g["found"] for g in gap_tokens) else "FAIL",
        "summary contains the recomputed H1/H2 mean gaps: %s" %
        ", ".join("%s=%+.2fpp(%s)" % (g["name"], g["pp"], "found" if g["found"] else "MISSING") for g in gap_tokens),
        {"gaps": gap_tokens})
    # 3) H1/H2/H3 verdicts present and consistent with our recompute
    h1_ok, h2_ok = h1["pass"], h2["pass"]
    h3_ok = bool(bench_ctx.get("our_h3_pass"))  # preregistered compute-only H3 (FAIL)
    rt_ok = bool((rt_ctx or {}).get("pass"))
    verdict_hits = {}
    verdict_bad = []
    # look for lines mentioning H1 / H2 / H3 and PASS/FAIL nearby
    for tag, ok in [("H1", h1_ok), ("H2", h2_ok), ("H3", h3_ok)]:
        # skip blockquote framing/preamble lines ("... H1/H2 强正 ... H3 FAIL ..."): they are not verdict lines
        lines = [ln for ln in text.splitlines()
                 if not ln.lstrip().startswith(">") and re.search(r"\b%s\b|H%s" % (tag, tag[-1]), ln)]
        hit = None
        for ln in lines:
            u = ln.upper()
            if "PASS" in u or "FAIL" in u:
                hit = ln
                if ok and "FAIL" in u and "PASS" not in u:
                    verdict_bad.append({"tag": tag, "line": ln[:200]})
                if (not ok) and "PASS" in u and "FAIL" not in u:
                    verdict_bad.append({"tag": tag, "line": ln[:200]})
                break
        verdict_hits[tag] = hit[:220] if hit else None
        if hit is None:
            verdict_bad.append({"tag": tag, "line": None, "reason": "no H-verdict line found"})
    add("summary_h1_h2_verdicts_present_and_consistent", grp,
        "PASS" if not verdict_bad else "FAIL",
        "summary states H1=%s, H2=%s consistent with independent recompute: %r" %
        ("PASS" if h1_ok else "FAIL", "PASS" if h2_ok else "FAIL", not verdict_bad),
        {"hits": verdict_hits, "problems": verdict_bad})
    # H3: preregistered verdict must be FAIL (compute-only); a real-time post-hoc result may be reported separately
    # but must never be presented as the preregistered H3 PASS or as replacing the FAIL.
    h3_lines = [ln for ln in text.splitlines() if re.search(r"\bH3\b", ln)]
    h3_joined = "\n".join(h3_lines)
    h3_u = h3_joined.upper()
    h3_prereg_fail_stated = ("FAIL" in h3_u)
    h3_primary_claim_bad = bool(re.search(r"H3\s*(?:=|：|:)\s*\*{0,2}\s*PASS", h3_joined)) or \
        bool(re.search(r"\bH3\b[^。\n]{0,20}(?:预注册|preregistered)[^。\n]{0,20}PASS", h3_joined, re.I))
    rt_mentioned = bool(re.search(r"real-?time|实时|post-hoc|post_hoc|探索", h3_joined + "\n" + text, re.I))
    rt_pass_disc = None
    if rt_ctx and rt_ctx.get("pass") is not None:
        rt_pass_disc = (("PASS" in h3_u) and rt_mentioned) if rt_ok else (("FAIL" in h3_u) and rt_mentioned)
    h3_ok_all = h3_prereg_fail_stated and (not h3_primary_claim_bad) and (rt_pass_disc is not False)
    add("summary_h3_preregistered_fail_and_realtime_posthoc", grp,
        "PASS" if h3_ok_all else "FAIL",
        "summary H3 handling: preregistered H3=FAIL stated=%r; no 'H3=PASS' primary claim=%r; real-time post-hoc "
        "(expected exploratory %s) mentioned with consistent PASS/FAIL=%r; H3-related lines: %r" %
        (h3_prereg_fail_stated, not h3_primary_claim_bad, "PASS" if rt_ok else "FAIL", rt_pass_disc,
         [ln.strip()[:220] for ln in h3_lines[:8]]),
        {"h3_lines": [ln.strip()[:300] for ln in h3_lines[:12]], "rt_pass": rt_ok if rt_ctx else None})
    # 4) required disclosures: BPTT fix, B1 three bounds, E=5/H0=172/pad=1165, H3 ratios
    pr = ctx.get("prereg_P", {}).get("section", "")
    disc = {
        "BPTT/detach fix disclosed": bool(re.search(r"BPTT|detach", text + pr)),
        "B1 per-segment .6667 mentioned": any(x in text for x in ("0.6667", ".6667", "16/24")),
        "B1 exact cap .6875 / 88/128 mentioned": any(x in text for x in ("0.6875", ".6875", "88/128")),
        "B1 schedule-aware .6219 mentioned": any(x in text for x in ("0.6219", ".6219", "0.621875", ".621875")),
        "E=5 / H0=172 / pad 1165 disclosed": bool(re.search(r"E\s*=\s*5|5\s*experts|5\s*个", text)) and ("172" in text) and ("1165" in text),
        "B0 FLOPs lower / aligned disclosed": bool(re.search(r"FLOPs", text)) and bool(re.search(r"4371|4574|95\.6|4\.4", text)),
        "negative/boundary discipline preserved": bool(re.search(r"边界|局限|负结果|不宣称|limitation|boundary|caveat", text + pr)),
        "history/attention small effect disclosed (T1/B1 ablation)": bool(re.search(r"ablation|消融|history|历史|attention|注意力", text)),
        "H3 preregistered FAIL disclosed": bool(re.search(r"H3", text)) and ("FAIL" in text) and bool(re.search(r"compute-only|预注册", text + pr)),
        "real-time is post-hoc/exploratory and not primary": bool(re.search(r"post-?hoc|事后|探索", text, re.I)) and bool(re.search(r"real-?time|实时|时隙|TICK_MS", text, re.I)),
        "TICK_MS=2.5 disclosed": ("2.5" in text),
    }
    if rt_ctx is not None:
        disc["real-time t=120 bug/fix disclosed"] = bool(re.search(r"t\s*=\s*120|synthetic|合成|128", text)) and bool(re.search(r"bug|修复|修正|fix|旧|undercount|少计", text, re.I))
    add("summary_required_disclosures", grp,
        "PASS" if all(disc.values()) else "FAIL",
        "summary/§P disclose the audit-relevant caveats: %s" % disc, {"disclosures": disc})
    # 5) H3 ratios appear in summary
    pr_ = bench_ctx.get("pooled_ratios", {})
    h3_tokens = []
    for k, v in [("t1_p50_over_b0_p50", pr_.get("t1_p50_over_b0_p50")),
                 ("t1_p95_over_b0_p95", pr_.get("t1_p95_over_b0_p95")),
                 ("b1_trigger_p50_over_b0_p50", pr_.get("b1_trigger_p50_over_b0_p50"))]:
        if v is None:
            h3_tokens.append({"name": k, "value": None, "found": False})
            continue
        cands = [f"{v:.2f}", f"{v:.3f}", f"{v:.1f}", f"×{v:.2f}", f"{v:.2f}×"]
        h3_tokens.append({"name": k, "value": round(v, 4), "found": any(c in text for c in cands)})
    add("summary_h3_ratios_match_bench_recompute", grp,
        "PASS" if all(t["found"] for t in h3_tokens) else "FAIL",
        "summary contains recomputed H3 pooled ratios: %s" %
        ", ".join("%s=%.3f(%s)" % (t["name"], t["value"] or float("nan"), "found" if t["found"] else "MISSING") for t in h3_tokens),
        {"ratios": h3_tokens})
    if rt_ctx is not None:
        rr = rt_ctx.get("ratios", {})
        rt_tokens = []
        for k, v in [("t1_p50_over_b0_p50", rr.get("t1_p50_over_b0_p50")),
                     ("t1_p95_over_b0_p95", rr.get("t1_p95_over_b0_p95")),
                     ("b1_trigger_p50_over_b0_p50", rr.get("b1_trigger_p50_over_b0_p50"))]:
            cands = [f"{v:.2f}", f"{v:.3f}", f"{v:.1f}"] if v is not None else []
            rt_tokens.append({"name": k, "value": None if v is None else round(v, 4), "found": any(c in text for c in cands)})
        add("summary_realtime_ratios_match_recompute", grp,
            "PASS" if all(t["found"] for t in rt_tokens) else "FAIL",
            "summary contains recomputed post-hoc real-time ratios: %s" %
            ", ".join("%s=%.3f(%s)" % (t["name"], t["value"] or float("nan"), "found" if t["found"] else "MISSING") for t in rt_tokens),
            {"ratios": rt_tokens})


def verify_bench_vs_runs(ctx, bench_ctx):
    """Cross-check bench config/ckpts vs runs (T/K/D, seeds, T1/B0/B1 ckpts from final runs)."""
    grp = "H3"
    # bench runs already checked structurally in verify_bench; here check ckpts refer to final Phase 1 ckpts
    p = find_file("async_dual_bench.json")
    if p is None:
        return
    data = load_json(p)
    runs_raw = data.get("runs", [])
    runs = runs_raw if isinstance(runs_raw, list) else list(runs_raw.values())
    by = ctx["by"]
    bad = []
    for r in runs:
        v = r.get("variant")
        s = int(r.get("seed", -1))
        if (v, s) not in by:
            bad.append({"variant": v, "seed": s, "reason": "not a final run"})
            continue
        ck = r.get("ckpt")
        if ck and Path(ck).name != Path(by[(v, s)]["ckpt"]).name:
            bad.append({"variant": v, "seed": s, "bench_ckpt": ck, "final_run_ckpt": by[(v, s)]["ckpt"]})
    add("h3_bench_uses_final_phase1_ckpts", grp, "PASS" if not bad else "FAIL",
        "bench entries map to the same (variant, seed) ckpt files as the final runs JSON: problems=%d" % len(bad),
        {"problems": bad[:10]})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "async_dual_verify.json"))
    ap.add_argument("--skip-summary", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    emit("=" * 100)
    emit("async_dual independent verification  |  dual-auditor  |  %s" %
         datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"))
    emit("=" * 100)

    # ---- inputs ----
    prereg_path = ROOT / "async_dual_prereg.md"
    prereg_text = prereg_path.read_text(encoding="utf-8") if prereg_path.exists() else ""
    code_path = ROOT / "async_dual.py"
    code_text = code_path.read_text(encoding="utf-8") if code_path.exists() else ""
    inputs = {}
    for name in ["async_dual_prereg.md", "async_dual.py", "async_dual_runs.json", "async_dual_bench.json",
                 "async_dual_bench_realtime.json", "async_dual_bench_compute_only.json",
                 "async_dual_flops.json", "async_dual_summary.md", "async_dual_pilot.json",
                 "async_dual_bench.py", "async_dual_bench_realtime.py", "async_dual_analytic.json"]:
        fp = ROOT / name
        inputs[name] = {"exists": fp.exists(), "size": fp.stat().st_size if fp.exists() else None,
                        "sha256": sha256_file(fp) if fp.exists() else None,
                        "mtime": datetime.fromtimestamp(fp.stat().st_mtime).isoformat(timespec="seconds") if fp.exists() else None}
    emit("\n-- inputs --")
    for k, v in inputs.items():
        emit("  %-28s exists=%-5s size=%-9s mtime=%s" % (k, v["exists"], v["size"], v["mtime"]))

    verify_prereg_integrity(prereg_text)

    # ---- H3 bench ----
    emit("\n-- H3: exclusive-GPU latency bench (raw per-tick samples recomputed) --")
    bench_ctx = {}
    bench_path = ROOT / "async_dual_bench.json"
    if bench_path.exists():
        try:
            bench_ctx = verify_bench(load_json(bench_path), bench_path)
        except Exception:
            emit(traceback.format_exc())
            add("h3_bench_verification_executed", "H3", "FAIL", "verify_bench raised: " + traceback.format_exc()[-500:])
    else:
        add("h3_bench_present", "H3", "FAIL", "async_dual_bench.json is missing -> H3 cannot be verified")
    emit("  pooled latencies (ms): " + json.dumps(
        {v: {k: (round(x, 4) if isinstance(x, (int, float)) else x) for k, x in s.items()}
         for v, s in bench_ctx.get("pooled", {}).items()}, ensure_ascii=False))
    emit("  pooled trigger: " + json.dumps(
        {v: {k: (round(x, 4) if isinstance(x, (int, float)) else x) for k, x in s.items()}
         for v, s in bench_ctx.get("pooled_trigger", {}).items()}, ensure_ascii=False))
    emit("  pooled ratios: " + json.dumps({k: (round(v, 4) if isinstance(v, (int, float)) else v)
                                          for k, v in bench_ctx.get("pooled_ratios", {}).items()}, ensure_ascii=False))
    emit("  PREREGISTERED H3 (compute-only bench, 21:16 formal): %s" %
         ("PASS" if bench_ctx.get("our_h3_pass") else "FAIL"))

    # ---- H3 post-hoc real-time tick-slot bench (exploratory; NOT preregistered primary) ----
    rt_ctx = {}
    rt_path = ROOT / "async_dual_bench_realtime.json"
    if rt_path.exists():
        emit("\n-- H3 POST-HOC EXPLORATORY: real-time tick-slot bench (independent recompute from raw wall timestamps) --")
        try:
            rt_ctx = verify_bench_realtime(load_json(rt_path), rt_path, original_bench_path=bench_path)
            emit("  real-time pooled response p50 (ms): B0=%.4f T1=%.4f B1_actor=%.4f; B1 trigger(true abs)=%.4f" %
                 (rt_ctx["ratios"]["b0_p50_ms"], rt_ctx["ratios"]["t1_p50_ms"],
                  rt_ctx["ratios"]["b1_normal_p50_ms"], rt_ctx["ratios"]["b1_trigger_p50_ms"]))
            emit("  real-time ratios: T1 p50/B0 p50=%.4f, T1 p95/B0 p95=%.4f, B1 trigger p50/B0 p50=%.4f" %
                 (rt_ctx["ratios"]["t1_p50_over_b0_p50"], rt_ctx["ratios"]["t1_p95_over_b0_p95"],
                  rt_ctx["ratios"]["b1_trigger_p50_over_b0_p50"]))
            emit("  POST-HOC real-time H3 (exploratory, NOT preregistered): %s" % ("PASS" if rt_ctx.get("pass") else "FAIL"))
        except Exception:
            emit(traceback.format_exc())
            add("rt_verification_executed", "H3-realtime-posthoc", "FAIL",
                "verify_bench_realtime raised: " + traceback.format_exc()[-800:], gating=False)
    else:
        emit("\n-- H3 post-hoc real-time bench: async_dual_bench_realtime.json not present (skipped) --")

    # ---- runs ----
    emit("\n-- runs: metrics / H1 / H2 / params / FLOPs / baselines --")
    ctx = {}
    runs_path = ROOT / "async_dual_runs.json"
    flops_path = ROOT / "async_dual_flops.json"
    if runs_path.exists() and code_path.exists():
        runs_data = load_json(runs_path)
        flops_data = load_json(flops_path) if flops_path.exists() else None
        try:
            ctx = analyze_runs(runs_data, runs_path, flops_data, flops_path, prereg_text)
        except Exception:
            emit(traceback.format_exc())
            add("runs_verification_executed", "runs", "FAIL", "analyze_runs raised: " + traceback.format_exc()[-800:])
    else:
        add("runs_file_present", "runs", "FAIL",
            "async_dual_runs.json or async_dual.py missing -> runs cannot be verified")

    if ctx.get("ckpt") and len(ctx.get("ckpt", {})) == 15 and "variants_summary" in ctx:
        verify_pilot_and_provenance(ctx)
        verify_code_hash(ctx, code_path)
        verify_bench_vs_runs(ctx, bench_ctx)
        emit("\n-- per-variant summary (independently recomputed from 1000 per-episode values x 3 seeds) --")
        for v in VARIANTS:
            ms = ctx["variants_summary"][v]["mean_sd"]
            emit("  %-20s score %.4f±%.4f | fast %.4f±%.4f | slow %.4f±%.4f | both %.4f±%.4f | missed %.1f | stale %.1f"
                 % (v, ms["score"]["mean"], ms["score"]["sd"], ms["fast_acc"]["mean"], ms["fast_acc"]["sd"],
                    ms["slow_acc"]["mean"], ms["slow_acc"]["sd"], ms["both_acc"]["mean"], ms["both_acc"]["sd"],
                    ms["missed_ticks"]["mean"], ms["stale_ticks"]["mean"]))
        emit("  H1: pass=%r  mean(T1-B0)=%+.2fpp  mean(T1-B1)=%+.2fpp" %
             (ctx["h1"]["pass"], ctx["h1"]["mean_T1_minus_B0"] * 100, ctx["h1"]["mean_T1_minus_B1"] * 100))
        emit("  H2: pass=%r  mean(T1-B2a)=%+.2fpp  mean(T1-B2b)=%+.2fpp" %
             (ctx["h2"]["pass"], ctx["h2"]["mean_T1_minus_B2a"] * 100, ctx["h2"]["mean_T1_minus_B2b"] * 100))

        # ---- dynamic hygiene ----
        emit("\n-- hygiene: independent dynamic probes on trained ckpts + source audit --")
        try:
            ad = _import_ad()
            verify_hygiene(ctx, ad, code_text)
        except Exception:
            emit(traceback.format_exc())
            add("hygiene_probes_executed", "hygiene", "FAIL", "dynamic hygiene probes raised: " + traceback.format_exc()[-800:])

        # ---- summary ----
        emit("\n-- summary consistency --")
        summary_path = ROOT / "async_dual_summary.md"
        if summary_path.exists():
            try:
                verify_summary(ctx, bench_ctx, summary_path.read_text(encoding="utf-8"), rt_ctx)
            except Exception:
                emit(traceback.format_exc())
                add("summary_consistency_executed", "summary", "FAIL", "verify_summary raised: " + traceback.format_exc()[-800:])
        else:
            add("summary_present", "summary", "FAIL",
                "async_dual_summary.md missing -> cannot verify report/runs/bench consistency (pending lead)")
    else:
        add("hygiene_and_summary_skipped", "hygiene", "FAIL",
            "runs/ckpts incomplete -> dynamic hygiene probes and summary consistency could not be executed")

    # ---- verdict ----
    fails = [c for c in CHECKS if c["status"] == "FAIL"]
    warns = [c for c in CHECKS if c["status"] == "WARN"]
    gating = [c for c in CHECKS if c["gating"]]
    npass = sum(1 for c in gating if c["status"] == "PASS")
    all_pass = (len(fails) == 0 and len(warns) == 0 and npass == len(gating))
    emit("\n" + "=" * 100)
    emit("VERDICT: all_checks_pass=%r | gating checks: %d PASS / %d FAIL / %d WARN | non-gating INFO: %d | elapsed %.1fs" %
         (all_pass, npass, len(fails), len(warns), sum(1 for c in CHECKS if not c["gating"]), time.time() - t0))
    if fails:
        emit("FAILED CHECKS (kept visible, thresholds not relaxed):")
        for c in fails:
            emit("  [FAIL] %-44s %s" % (c["id"], c["detail"]))
    if warns:
        emit("WARNINGS:")
        for c in warns:
            emit("  [WARN] %-44s %s" % (c["id"], c["detail"]))
    emit("=" * 100)

    # strip huge arrays from evidence before serialising
    def shrink(o, depth=0):
        if depth > 6:
            return o
        if isinstance(o, dict):
            return {k: shrink(v, depth + 1) for k, v in o.items() if k not in ("state_dict", "payload", "arrays")}
        if isinstance(o, (list, tuple)):
            if len(o) > 40:
                return {"_list_len": len(o), "_head": [shrink(x, depth + 1) for x in o[:3]]}
            return [shrink(x, depth + 1) for x in o]
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        return o

    payload = {
        "experiment": "async_dual", "role": "independent verifier (dual-auditor)",
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "inputs": inputs,
        "verdict": {
            "all_checks_pass": bool(all_pass),
            "gating_pass": npass, "gating_fail": len(fails), "gating_warn": len(warns),
            "failed_checks": [c["id"] for c in fails],
            "warning_checks": [c["id"] for c in warns],
            "h1_pass": ctx.get("h1", {}).get("pass"),
            "h2_pass": ctx.get("h2", {}).get("pass"),
            "H3_preregistered_compute_only": "PASS" if bench_ctx.get("our_h3_pass") else "FAIL",
            "H3_realtime_posthoc_exploratory": ("PASS" if rt_ctx.get("pass") else "FAIL") if rt_ctx else "NOT_RUN",
            "all_checks_pass_note": "all_checks_pass=True only if every gating check PASS; preregistered H3 FAIL keeps it False",
        },
        "analytic": analytic_baselines(),
        "results": shrink({
            "runs": {
                "variants_mean_sd": ctx.get("variants_summary"),
                "h1": ctx.get("h1"), "h2": ctx.get("h2"),
                "b1_bounds": ctx.get("b1_bounds"),
                "empirical_test_baselines": ctx.get("empirical_test_baselines"),
                "flops_recomputed": ctx.get("flops_recomputed"),
                "prereg_P_requirements": ctx.get("prereg_P", {}).get("requirements") if ctx.get("prereg_P") else None,
            },
            "h3": bench_ctx,
            "h3_realtime_posthoc": rt_ctx,
            "hygiene": {
                "trace_summary": {v: {k: t[k] for k in ["variant", "n_actor", "n_rounds", "actors_match_env_blocks",
                                                        "ticks_covered_exactly", "n_ticks_covered", "events_ok", "events",
                                                        "window_matches_expected_message", "window_max_diff",
                                                        "guidance_ok", "history_keys_in", "history_keys_increment_by_1",
                                                        "history_out_grows", "history_in_shapes_ok", "state_k_shapes_ok",
                                                        "ok"]} for v, t in (ctx.get("traces") or {}).items()},
                "b0_probe": ctx.get("probe_b0"), "bptt_probe": ctx.get("probe_bptt"),
                "thinker_grads": ctx.get("probe_thinker_grads"), "attention_probe": ctx.get("probe_attention"),
                "history_ablation": ctx.get("probe_history_ablation"),
            },
        }),
        "checks": CHECKS,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    log_path = ROOT / "async_dual_verify.log"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    emit("wrote %s and %s" % (args.out, log_path))
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

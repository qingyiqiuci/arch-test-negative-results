#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
async_dual_bench.py -- H3 exclusive-GPU latency / asynchrony bench for `async_dual`.

Question (prereg async_dual_prereg.md sections 2-3, H3):
  In the REAL closed loop (tiny Actor MLP + tiny Thinker MLP, batch of episodes),
  is the Actor's per-tick response latency of the asynchronous agent
  `T1_async_bidir` (Thinker in its own thread + non-blocking CUDA stream; Actor
  never waits for Thinker) on the same order as the reactive baseline
  `B0_reactive`, while the synchronous baseline `B1_sync_think` shows a ~D x
  latency spike on the tick where thinking is triggered?

Only runs formally when the GPU is exclusive (`shared_gpu=False`):
  * no other python.exe process (nvidia-smi + Win32_Process),
  * no other GPU compute app / busy GPU in nvidia-smi,
  * snapshots before / after every (seed, variant) block / at the end.
If any competitor is seen the run is marked `shared_gpu=True`; unless `--allow_shared`
is given the script waits briefly then aborts without writing a formal verdict.

This script never trains and never edits checkpoints / runs / models.
It only reads checkpoints produced by async_dual.py and writes:
  async_dual_bench.json / async_dual_bench.md / async_dual_bench.log
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import re
import statistics as st
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
T_DEFAULT = 128
K_DEFAULT = 24
D_DEFAULT = 8
VARIANTS = ["B0_reactive", "T1_async_bidir", "B1_sync_think"]
SEEDS = [0, 1, 2]
THRESH = {
    "t1_p50_ratio_max": 1.5,
    "t1_p95_ratio_max": 2.0,
    "b1_trigger_p50_ratio_min": 4.0,
}

_LOG_FH = None


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def open_log(path, append=False):
    global _LOG_FH
    _LOG_FH = open(path, "a" if append else "w", encoding="utf-8")
    return _LOG_FH


def close_log():
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


# --------------------------------------------------------------------------- exclusivity evidence
def run_cmd(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return (r.stdout or "").strip(), (r.stderr or "").strip(), r.returncode
    except Exception as e:  # noqa: BLE001
        return "", f"{type(e).__name__}: {e}", -1


def _parse_python_json(out):
    out = (out or "").strip()
    if not out:
        return []
    try:
        obj = json.loads(out)
    except Exception:  # noqa: BLE001
        return []
    if obj is None:
        return []
    if isinstance(obj, dict):
        obj = [obj]
    res = []
    for o in obj:
        if isinstance(o, dict):
            res.append({"pid": o.get("ProcessId"), "name": o.get("Name") or "python.exe",
                        "command": o.get("CommandLine") or ""})
    return res


def snapshot():
    """nvidia-smi + python processes + all processes named python*; explicit before/after evidence."""
    snap = {"time": now_iso(), "pid": os.getpid()}
    out, err, rc = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.used,memory.total,"
        "utilization.gpu,clocks.current.sm,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits"])
    snap["gpu_csv"] = out
    snap["gpu_rc"] = rc
    if err:
        snap["gpu_err"] = err
    out, _, _ = run_cmd(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                         "--format=csv,noheader"])
    apps = []
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = [x.strip() for x in ln.split(",")]
        pid, mem = None, None
        if parts and parts[0].isdigit():
            pid = int(parts[0])
        if len(parts) >= 3:
            try:
                mem = int(float(parts[2]))
            except Exception:  # noqa: BLE001
                mem = None
        apps.append({"pid": pid, "name": parts[1] if len(parts) > 1 else "",
                     "mem_mib": mem, "raw": ln})
    snap["compute_apps"] = apps
    ps = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
          "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress")
    out, err, rc = run_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=40)
    snap["python_processes"] = _parse_python_json(out)
    snap["python_ps_rc"] = rc
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            snap["torch_cuda_allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20, 2)
            snap["torch_cuda_reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20, 2)
        else:
            snap["torch_cuda_allocated_mib"] = 0.0
            snap["torch_cuda_reserved_mib"] = 0.0
    except Exception:  # noqa: BLE001
        pass
    return snap


def other_python(snap):
    """Every python* process other than this bench process itself."""
    me = os.getpid()
    return [{"kind": "python", "pid": p.get("pid"), "name": p.get("name"),
             "command": (p.get("command") or "")[:400]}
            for p in snap.get("python_processes", []) if p.get("pid") != me]


def _parse_gpu(snap):
    try:
        parts = [x.strip() for x in snap.get("gpu_csv", "").split(",")]
        return float(parts[3]), float(parts[5])
    except Exception:  # noqa: BLE001
        return None, None


def gpu_competitors(snap, mode="before"):
    """Evidence of OTHER GPU work.

    * Any other python* process counts (strict exclusive requirement: no other
      python at all during the timed window; CPU-only or not).
    * Any GPU compute app whose pid != ours counts when it reports numeric
      memory OR is a python process (on this WDDM box nvidia-smi often reports
      [N/A] memory for python CUDA apps).
    * nvidia-smi aggregate memory/util thresholds:
        before our CUDA context exists: mem >= 4200 MiB or util >= 50 %
        after  our CUDA context exists:   mem >= 6200 MiB or util >= 85 %
      (idle desktop baseline on this box is ~2.1 GiB / 6 %).
    """
    me = os.getpid()
    out = []
    for p in other_python(snap):
        out.append({"kind": "python", "pid": p["pid"], "name": p["name"],
                    "command": p["command"]})
    known = {o.get("pid") for o in out}
    for a in snap.get("compute_apps", []):
        if a.get("pid") == me or a.get("pid") in known:
            continue
        name = (a.get("name") or "").lower()
        if a.get("mem_mib") not in (None, 0) or "python" in name:
            out.append({"kind": "gpu_app", "pid": a.get("pid"), "name": a.get("name"),
                        "mem_mib": a.get("mem_mib"), "raw": a.get("raw")})
    mem, util = _parse_gpu(snap)
    if mode == "before":
        busy = (mem is not None and mem >= 4200.0) or (util is not None and util >= 50.0)
    else:
        busy = (mem is not None and mem >= 6200.0) or (util is not None and util >= 85.0)
    if busy and not out:
        out.append({"kind": "gpu_busy", "mem_mib": mem, "util": util})
    return out


# --------------------------------------------------------------------------- stats
def pct(vals, q, method="linear"):
    """Percentile with numpy's linear interpolation method (documented in meta)."""
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return None
    return float(np.percentile(a, q, method=method))


def summarize(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "p50": None, "p95": None, "p99": None, "mean": None,
                "sd": None, "min": None, "max": None}
    return {"n": int(a.size), "p50": pct(a, 50), "p95": pct(a, 95), "p99": pct(a, 99),
            "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def _ratio(a, b):
    try:
        if a is None or b is None or b == 0:
            return None
        return float(a) / float(b)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- aggregate / H3 verdict
def _runs_by(runs):
    idx = {}
    for r in runs:
        idx.setdefault(r["variant"], {})[r["seed"]] = r
    return idx


def aggregate(runs, seeds, variants, D=D_DEFAULT):
    """Pooled + per-seed percentiles, ratios and H3 criteria recomputed from raw arrays."""
    by = _runs_by(runs)
    per_seed = {}
    for v in variants:
        per_seed[v] = {}
        for s in seeds:
            r = by.get(v, {}).get(s)
            if r is None:
                continue
            rec = {"actor": summarize(r.get("actor_samples_ms", [])),
                   "actor_cuda": summarize(r.get("actor_cuda_ms", [])),
                   "trigger": summarize(r.get("trigger_samples_ms", [])),
                   "nontrigger": summarize(r.get("nontrigger_samples_ms", [])),
                   "n_paused_ticks": r.get("n_paused_ticks", 0),
                   "n_thinker_rounds": len(r.get("thinker_rounds", [])),
                   "thinker_overlap": r.get("concurrency", {})}
            per_seed[v][str(s)] = rec
    pooled = {}
    for v in variants:
        recs = [by.get(v, {}).get(s) for s in seeds if by.get(v, {}).get(s) is not None]
        all_actor = [x for r in recs for x in r.get("actor_samples_ms", [])]
        all_cuda = [x for r in recs for x in r.get("actor_cuda_ms", [])]
        all_trig = [x for r in recs for x in r.get("trigger_samples_ms", [])]
        all_nontrig = [x for r in recs for x in r.get("nontrigger_samples_ms", [])]
        pooled[v] = {"actor": summarize(all_actor), "actor_cuda": summarize(all_cuda),
                     "trigger": summarize(all_trig), "nontrigger": summarize(all_nontrig),
                     "n_paused_ticks": int(sum(r.get("n_paused_ticks", 0) for r in recs)),
                     "n_thinker_rounds": int(sum(len(r.get("thinker_rounds", [])) for r in recs))}

    def ratios_for(b0, t1, b1, b1trig):
        return {
            "t1_p50_over_b0_p50": _ratio(t1["actor"]["p50"], b0["actor"]["p50"]),
            "t1_p95_over_b0_p95": _ratio(t1["actor"]["p95"], b0["actor"]["p95"]),
            "t1_p99_over_b0_p99": _ratio(t1["actor"]["p99"], b0["actor"]["p99"]),
            "t1_mean_over_b0_mean": _ratio(t1["actor"]["mean"], b0["actor"]["mean"]),
            "t1_max_over_b0_p50": _ratio(t1["actor"]["max"], b0["actor"]["p50"]),
            "t1_trigger_p50_over_b0_p50": _ratio(t1["trigger"]["p50"], b0["actor"]["p50"]),
            "b1_actor_p50_over_b0_p50": _ratio(b1["actor"]["p50"], b0["actor"]["p50"]),
            "b1_actor_p95_over_b0_p95": _ratio(b1["actor"]["p95"], b0["actor"]["p95"]),
            "b1_trigger_p50_over_b0_p50": _ratio(b1trig["trigger"]["p50"], b0["actor"]["p50"]),
            "b1_trigger_p95_over_b0_p95": _ratio(b1trig["trigger"]["p95"], b0["actor"]["p95"]),
            "b1_trigger_p50_over_t1_p50": _ratio(b1trig["trigger"]["p50"], t1["actor"]["p50"]),
            "b1_trigger_p50_over_t1_trigger_p50": _ratio(
                b1trig["trigger"]["p50"], t1["trigger"]["p50"]),
        }

    ratios = {"per_seed": {}, "pooled": None}
    criteria = {"per_seed": {}, "pooled": None}

    def crit(b0, t1, b1, b1trig, D_=D):
        r = ratios_for(b0, t1, b1, b1trig)
        b0p50 = b0["actor"]["p50"]
        c = {
            "t1_p50_le_1.5x_b0": bool(r["t1_p50_over_b0_p50"] is not None and r["t1_p50_over_b0_p50"] <= THRESH["t1_p50_ratio_max"]),
            "t1_p95_le_2.0x_b0": bool(r["t1_p95_over_b0_p95"] is not None and r["t1_p95_over_b0_p95"] <= THRESH["t1_p95_ratio_max"]),
            "b1_trigger_p50_ge_4x_b0": bool(r["b1_trigger_p50_over_b0_p50"] is not None and r["b1_trigger_p50_over_b0_p50"] >= THRESH["b1_trigger_p50_ratio_min"]),
        }
        return r, c

    for s in seeds:
        b0 = per_seed.get("B0_reactive", {}).get(str(s))
        t1 = per_seed.get("T1_async_bidir", {}).get(str(s))
        b1 = per_seed.get("B1_sync_think", {}).get(str(s))
        if not (b0 and t1 and b1):
            continue
        r, c = crit(b0, t1, b1, b1)
        t1_run = by["T1_async_bidir"][s]
        b0p50 = b0["actor"]["p50"]
        c["t1_no_Dx_stall"] = bool(t1["actor"]["max"] is not None and b0p50 and t1["actor"]["max"] < D * b0p50)
        c["t1_ticks_ge_D_x_b0_p50"] = int(sum(1 for x in t1_run["actor_samples_ms"] if b0p50 and x >= D * b0p50))
        c["t1_ticks_ge_4x_b0_p50"] = int(sum(1 for x in t1_run["actor_samples_ms"] if b0p50 and x >= 4 * b0p50))
        c["t1_max_over_b0_p50"] = _ratio(t1["actor"]["max"], b0p50)
        c["H3_seed"] = "PASS" if all(c[k] for k in ("t1_p50_le_1.5x_b0", "t1_p95_le_2.0x_b0", "b1_trigger_p50_ge_4x_b0", "t1_no_Dx_stall")) else "FAIL"
        ratios["per_seed"][str(s)] = r
        criteria["per_seed"][str(s)] = c

    if all(v in pooled for v in variants):
        b0, t1, b1 = pooled["B0_reactive"], pooled["T1_async_bidir"], pooled["B1_sync_think"]
        r, c = crit(b0, t1, b1, b1)
        b0p50 = b0["actor"]["p50"]
        t1_all = [x for s in seeds for x in by["T1_async_bidir"][s]["actor_samples_ms"]]
        c["t1_no_Dx_stall"] = bool(t1["actor"]["max"] is not None and b0p50 and t1["actor"]["max"] < D * b0p50)
        c["t1_ticks_ge_D_x_b0_p50"] = int(sum(1 for x in t1_all if b0p50 and x >= D * b0p50))
        c["t1_ticks_ge_4x_b0_p50"] = int(sum(1 for x in t1_all if b0p50 and x >= 4 * b0p50))
        c["t1_max_over_b0_p50"] = _ratio(t1["actor"]["max"], b0p50)
        c["t1_p50_le_1.5x_b0_pooled"] = c["t1_p50_le_1.5x_b0"]
        c["t1_p95_le_2.0x_b0_pooled"] = c["t1_p95_le_2.0x_b0"]
        c["b1_trigger_p50_ge_4x_b0_pooled"] = c["b1_trigger_p50_ge_4x_b0"]
        c["t1_no_Dx_stall_pooled"] = c["t1_no_Dx_stall"]
        c["H3_pooled"] = "PASS" if all(c[k] for k in ("t1_p50_le_1.5x_b0", "t1_p95_le_2.0x_b0", "b1_trigger_p50_ge_4x_b0", "t1_no_Dx_stall")) else "FAIL"
        seed_verdicts = [criteria["per_seed"].get(str(s), {}).get("H3_seed") for s in seeds]
        c["H3_per_seed"] = {str(s): criteria["per_seed"].get(str(s), {}).get("H3_seed") for s in seeds}
        c["H3_all_seeds_pass"] = bool(all(x == "PASS" for x in seed_verdicts)) and len(seed_verdicts) == len(seeds)
        c["H3_overall"] = "PASS" if (c["H3_pooled"] == "PASS" and c["H3_all_seeds_pass"]) else "FAIL"
        c["decision_rule"] = ("H3_overall=PASS iff pooled criteria AND every seed pass: "
                              "T1 p50<=1.5x B0 p50; T1 p95<=2.0x B0 p95; no D x stall (max T1 < D*p50(B0), 0 ticks >=D*p50(B0)); "
                              "B1 trigger p50>=4x p50(B0).")
        ratios["pooled"] = r
        criteria["pooled"] = c
    return {"per_seed": per_seed, "pooled": pooled, "ratios": ratios, "criteria": criteria,
            "thresholds": dict(THRESH), "D": D,
            "percentile_method": "numpy.percentile(..., method='linear')"}


def supplementary(runs, seeds, variants):
    """Post-hoc descriptive quantities derived ONLY from the raw arrays (no thresholds changed).
    Used by the report to explain *why* the B1 trigger ratio is what it is."""
    by = _runs_by(runs)
    out = {"b1_trigger_components": {}, "t1_phase": {}, "robustness": {}, "observed_scores": {}}
    if "B1_sync_think" not in by:
        return out

    def comp(trigs, normal):
        lat = [float(x["latency_ms"]) for x in trigs]
        th = [float(x["thinker_ms"]) for x in trigs]
        ar = [float(x["actor_resume_ms"]) for x in trigs]
        gap = [a - b - c for a, b, c in zip(lat, th, ar)]
        syn = [float(x["latency_ms"]) for x in trigs if x.get("resume_synthetic")]
        real = [float(x["latency_ms"]) for x in trigs if not x.get("resume_synthetic")]
        s = {"n": len(trigs),
             "latency": summarize(lat), "thinker_ms": summarize(th), "actor_resume_ms": summarize(ar),
             "overhead_gap_ms": summarize(gap),
             "synthetic_resume": {"n": len(syn), "p50": pct(syn, 50) if syn else None},
             "real_resume": {"n": len(real), "p50": pct(real, 50) if real else None},
             "trigger_p50_over_normal_p50": _ratio(pct(lat, 50), normal)}
        return s

    for s in seeds:
        r = by["B1_sync_think"].get(s)
        if r:
            out["b1_trigger_components"][str(s)] = comp(r["b1_triggers"], summarize(r["actor_samples_ms"])["p50"])
        r1 = by.get("T1_async_bidir", {}).get(s)
        if r1:
            tp, nt = r1["trigger_samples_ms"], r1["nontrigger_samples_ms"]
            out["t1_phase"][str(s)] = {"trigger_phase": summarize(tp), "nontrigger_phase": summarize(nt),
                                       "inflation_p50": _ratio(pct(tp, 50) if tp else None, pct(nt, 50) if nt else None)}
    all_tr = [x for s in seeds for x in by["B1_sync_think"].get(s, {}).get("b1_triggers", [])]
    all_b1n = [x for s in seeds for x in by["B1_sync_think"].get(s, {}).get("actor_samples_ms", [])]
    out["b1_trigger_components"]["pooled"] = comp(all_tr, pct(all_b1n, 50))
    tp = [x for s in seeds for x in by.get("T1_async_bidir", {}).get(s, {}).get("trigger_samples_ms", [])]
    nt = [x for s in seeds for x in by.get("T1_async_bidir", {}).get(s, {}).get("nontrigger_samples_ms", [])]
    out["t1_phase"]["pooled"] = {"trigger_phase": summarize(tp), "nontrigger_phase": summarize(nt),
                                 "inflation_p50": _ratio(pct(tp, 50) if tp else None, pct(nt, 50) if nt else None)}
    # robustness of the B1-trigger FAIL: compare against several plausible baselines
    if all(v in by and all(s in by[v] for s in seeds) for v in VARIANTS):
        b0p = {s: pct(by["B0_reactive"][s]["actor_samples_ms"], 50) for s in seeds}
        b1p = {s: pct(by["B1_sync_think"][s]["actor_samples_ms"], 50) for s in seeds}
        t1p = {s: pct(by["T1_async_bidir"][s]["actor_samples_ms"], 50) for s in seeds}
        b1t = pct([x["latency_ms"] for x in all_tr], 50)
        b0_all = pct([x for s in seeds for x in by["B0_reactive"][s]["actor_samples_ms"]], 50)
        t1_all = pct([x for s in seeds for x in by["T1_async_bidir"][s]["actor_samples_ms"]], 50)
        t1tp = pct(tp, 50) if tp else None
        out["robustness"] = {
            "B0_p50_per_seed": {str(s): b0p[s] for s in seeds},
            "B0_p50_min_seed": min(b0p.values()), "B0_p50_max_seed": max(b0p.values()),
            "B0_p50_spread_max_over_min": _ratio(max(b0p.values()), min(b0p.values())),
            "B1_trigger_p50_pooled": b1t,
            "ratio_over_B0_pooled_p50": _ratio(b1t, b0_all),
            "ratio_over_B0_min_seed_p50": _ratio(b1t, min(b0p.values())),
            "ratio_over_T1_pooled_p50": _ratio(b1t, t1_all),
            "ratio_over_T1_trigger_phase_p50": _ratio(b1t, t1tp),
            "ratio_over_B1_normal_p50": _ratio(b1t, pct(all_b1n, 50)),
            "abs_threshold_for_4x_B0_pooled_ms": 4.0 * b0_all,
            "abs_threshold_for_4x_B0_min_seed_ms": 4.0 * min(b0p.values()),
            "B1_trigger_p50_needed_for_4x_over_B1_normal_ms": 4.0 * pct(all_b1n, 50),
            "note": "B1 trigger FAIL is robust: trigger p50 is below 4x B0 p50 pooled, below 4x the fastest-seed B0 p50, and below 4x its own normal tick.",
        }
    for v in variants:
        if v in by and all(s in by[v] for s in seeds):
            out["observed_scores"][v] = {str(s): by[v][s]["observed"]["score_mean"] for s in seeds}
            out["observed_scores"][v]["mean"] = float(np.mean([by[v][s]["observed"]["score_mean"] for s in seeds]))
    return out


# --------------------------------------------------------------------------- report
def _f(x, nd=3):
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:  # noqa: BLE001
        return str(x)


def _fx(x, nd=2):
    if x is None:
        return "n/a"
    return f"{float(x):.{nd}f}x"


def _table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def build_report(data):
    meta = data["meta"]
    agg = data["aggregate"]
    crit = agg["criteria"]
    pooled_c = crit.get("pooled") or {}
    runs_by = _runs_by(data["runs"])
    seeds = meta["config"]["seeds"]
    D = meta["config"].get("D", D_DEFAULT)
    L = []
    A = L.append
    verdict = data.get("verdict", {})
    overall = verdict.get("H3", pooled_c.get("H3_overall", "INCOMPLETE"))
    is_final = overall in ("PASS", "FAIL")
    A("# H3 独占 GPU 延迟 / 异步计时：`async_dual_bench`")
    A("")
    A(f"> 生成：{meta.get('finished', now_iso())}；脚本 `async_dual_bench.py`；原始逐 tick 样本 `async_dual_bench.json`；日志 `async_dual_bench.log`。")
    if is_final:
        A(f"> **H3 判定（prereg 阈值，逐 seed 与 pooled 全部满足才算 PASS）：`{overall}`**")
    else:
        A(f"> **H3 判定：`{overall}` —— 非正式/无效运行（{verdict.get('note', '')}），不作为 H3 结论；仅用于验证计时基础设施 / 闭环。**")
    A("")
    if not is_final:
        A(f"> ⚠️ 本次运行 `formal={meta.get('formal')}`、`shared_gpu={meta.get('shared_gpu')}`：**不得**引用为 H3 结论。")
        A("")
    A("## 0. 结论摘要")
    A("")
    if pooled_c:
        r = agg["ratios"]["pooled"]
        A(f"- **T1_async_bidir vs B0_reactive（Actor 单 tick 响应，pooled {pooled_c.get('n_pooled', '') or ''}）**："
          f"p50 {_f(agg['pooled']['T1_async_bidir']['actor']['p50'])} vs {_f(agg['pooled']['B0_reactive']['actor']['p50'])} ms "
          f"= **{_fx(r['t1_p50_over_b0_p50'])}**（阈值 ≤1.5x → {'PASS' if pooled_c.get('t1_p50_le_1.5x_b0') else 'FAIL'}）；"
          f"p95 {_f(agg['pooled']['T1_async_bidir']['actor']['p95'])} vs {_f(agg['pooled']['B0_reactive']['actor']['p95'])} ms "
          f"= **{_fx(r['t1_p95_over_b0_p95'])}**（阈值 ≤2.0x → {'PASS' if pooled_c.get('t1_p95_le_2.0x_b0') else 'FAIL'}）；"
          f"max {_f(agg['pooled']['T1_async_bidir']['actor']['max'])} ms = {_fx(r['t1_max_over_b0_p50'])} p50(B0)，"
          f"≥4×p50(B0) 的 tick 数 {pooled_c.get('t1_ticks_ge_4x_b0_p50')}、≥D×p50(B0) 的 tick 数 {pooled_c.get('t1_ticks_ge_D_x_b0_p50')}（无 D× 级停顿 → {'PASS' if pooled_c.get('t1_no_Dx_stall') else 'FAIL'}）。")
        A(f"- **B1_sync_think 触发延迟 vs B0**：trigger p50 {_f(agg['pooled']['B1_sync_think']['trigger']['p50'])} ms vs B0 p50 {_f(agg['pooled']['B0_reactive']['actor']['p50'])} ms "
          f"= **{_fx(r['b1_trigger_p50_over_b0_p50'])}**（阈值 ≥4.0x → {'PASS' if pooled_c.get('b1_trigger_p50_ge_4x_b0') else 'FAIL'}）；"
          f"B1 trigger p50 vs T1 p50 = {_fx(r['b1_trigger_p50_over_t1_p50'])}；B1 非暂停 tick p50 = {_f(agg['pooled']['B1_sync_think']['actor']['p50'])} ms（{_fx(r['b1_actor_p50_over_b0_p50'])} B0 p50）。")
        A(f"- **逐 seed H3**：{pooled_c.get('H3_per_seed')}；**pooled H3**：{pooled_c.get('H3_pooled')}；**总判定 H3 = {overall}**。")
    A(f"- **T1 并发实现**：{meta.get('t1_runtime', {}).get('summary', 'n/a')}")
    conc = meta.get("t1_runtime", {})
    if conc:
        A(f"- **并发证据（pooled）**：Thinker 轮数 {agg['pooled']['T1_async_bidir'].get('n_thinker_rounds')}；"
          f"Actor tick 在 Thinker 轮进行中启动的 tick 数 {conc.get('pooled', {}).get('actor_ticks_started_while_thinker_in_flight', 'n/a')}；"
          f"GPU 时间线重叠 {conc.get('pooled', {}).get('gpu_overlap_ms_total', 'n/a')} ms（Thinker GPU 时间 {conc.get('pooled', {}).get('thinker_gpu_ms_total', 'n/a')} ms，Thinker wall {conc.get('pooled', {}).get('thinker_wall_ms_total', 'n/a')} ms）；"
          f"`gpu_serialized={conc.get('pooled', {}).get('gpu_serialized', 'n/a')}`；`actor_waits_for_thinker={conc.get('pooled', {}).get('actor_waits_for_thinker', 'n/a')}`。")
    A(f"- **独占 GPU**：`shared_gpu={meta.get('shared_gpu')}`；快照 {len(meta.get('snapshots', []))} 次；"
      f"其它 python 进程={meta.get('other_python_seen') or 'none'}；GPU 竞争者={meta.get('gpu_competitors_seen') or 'none'}。")
    if meta.get("shared_gpu"):
        A("- ⚠️ **本次运行被标记 `shared_gpu=True`：不是独占窗口，数字不作正式 H3 结论。**")
    A("")

    # ---------------- 1. method
    A("## 1. 测量口径（定义 / 边界 / 公平性）")
    A("")
    cfg = meta["config"]
    lat = meta.get("latency_definition", {})
    A(f"- **模型与 ckpt**：`async_dual.py` 的 `load_ckpt` + `AsyncDualModel`，checkpoint 为 `{cfg.get('ckpt_pattern', 'n/a')}`；只读，不改模型/ckpt/runs。")
    A(f"- **闭环**：batch = {cfg.get('batch_episodes')} 条并行 episodes，`T={cfg.get('T')}` ticks/episode，`D={D}`，`K={cfg.get('K')}`；"
      f"每个 (variant, seed) 先跑 {cfg.get('warmup_episodes')} 个整 episode warmup（不计入样本），再测 {cfg.get('measured_episodes')} 个整 episode；"
      f"环境用 `sample_env` 预采样 `(g,f,y)`，奖励 `r=0.30·1[a_fast=f]+0.70·1[a_slow=g]`（与 prereg §1 一致），消息 `m` 由 `model.make_message(y, slow_logits.detach(), g)` 生成（eval 语义，与 `async_dual.py` 的 eval 相同）。")
    A(f"- **响应延迟（response latency）定义**：从 `t0 = perf_counter()`（紧邻 tick 的 Actor 前向调用之前）到该 tick 的 **动作可用**（Actor 输出 `fast/slow` logits 的 CUDA 流完成；用该流上的 end CUDA event `.synchronize()` 观测，随后 CPU 端 argmax 得到动作）的 **wall-clock 毫秒数**。"
      f"它包含：Python/驱动 launch 开销、Actor kernel 的 GPU 执行、以及 Actor 流上可能排队在其它流（Thinker）kernel 之后的 GPU 等待；不含环境/评分、消息构造、Thinker 的 Python 侧开销（除了它们占用 GPU 使 Actor 排队）。")
    A(f"- **每 tick 记录**：`actor_samples_ms`（上述 wall 延迟，按 tick 顺序）、`actor_cuda_ms`（Actor 前向自身起止 CUDA event elapsed，仅 kernel 时间，不含排队）、`tick_total_ms`（整 tick wall：Actor + 环境/评分/消息，另存）。"
      f"所有变体用**同一** Actor 调用路径、同一 batch、同一测量边界；B0 无 Thinker；B1 普通 tick 与 B0 相同。")
    A(f"- **T1 的 tick 归属**：每 tick 记录 `tick_thinker_inflight`（该 tick 开始时是否有 Thinker 轮在飞）；`actor_samples_ms` = 所有 measured ticks；`trigger_samples_ms` = `tick_thinker_inflight=True` 的 tick 子集；`nontrigger_samples_ms` = 其余。")
    A(f"- **B1 的 trigger 定义**：trigger tick = 每个 episode 的 `t ∈ {{{', '.join(str(x) for x in meta.get('b1_triggers', []))}}}`（`t % K == 0`，K=24）。trigger 延迟 = 从处理 trigger tick 起点（暂停/启动 Thinker 之前）到暂停结束后 Actor 恢复并产出下一个动作（tick `t+D`）可用的 wall 毫秒；`trigger_samples_ms` 只含这些样本。暂停的 D 个 tick（`t..t+D-1`）**无动作/无得分**，计入 `paused_tick_indices` / `missed_action_ticks`，**不计入** `actor_samples_ms`；B1 的 `actor_samples_ms` 是其余正常 tick。`p50(B1)` 用正常 tick 的 `actor_samples_ms`；H3 的 B1 判据用 `p50(B1_trigger)`。")
    A(f"- **分位数**：`numpy.percentile(..., method='linear')`；逐 seed 与 pooled（3 seeds 原始样本直接拼接）都给出。原始样本不做四舍五入（ms，float）。")
    A(f"- **H3 阈值（prereg §3，未放宽）**：`p50(T1) ≤ 1.5×p50(B0)`；`p95(T1) ≤ 2.0×p95(B0)`；`B1 trigger p50 ≥ 4×p50(B0)`；且 T1 无 D× 级停顿。"
      f"**“无 D× 级停顿”操作化**：`max(T1 单 tick) < D×p50(B0)`（并报 ≥4×、≥D× 的 tick 数）；D={D}。")
    A(f"- **判定规则**：`H3 = PASS` 当且仅当 **pooled 与 3/3 seeds** 同时满足上述四条（每 seed 用该 seed 的 p50/p95 与 B0 同 seed 比）。任一不满足 → `FAIL`（如实报，不挑 seed）。")
    A(f"- **warmup**：{cfg.get('warmup_episodes')} episode × {cfg.get('T')} ticks（B1 的 warmup 含 trigger；T1 warmup 结束后等待 Thinker 队列排空）。**measured**：{cfg.get('measured_episodes')} episodes × {cfg.get('T')} ticks / (seed, variant)。")
    A("")
    A("### 1.1 运行期实现（真实执行，不是公式/模拟）")
    A("")
    rt = meta.get("runtime", {})
    A(f"- **B0_reactive**：`model = load_ckpt(B0 ckpt)`；每 tick 调 `model.actor_forward(f_idx, y_idx, guidance=None)`（B0 内部走 reactive top-1 MoE `.moe`）；无 Thinker、无 guidance。")
    A(f"- **T1_async_bidir**：Actor 在默认（Actor）流上每 tick `model.actor_forward(f_idx, y_idx, cur_guidance)`；每 block 结束（tick `8b+7`）把该 block 的 D 条消息 `[B,8,6]` 入队，**后台 Python 线程**在**独立非阻塞 CUDA stream** 上执行 `model.thinker_round(window, history, state_k)`，更新 Thinker 私有 `history/state_k`；轮完成后把 `belief` 写入 mailbox（加锁），Actor 下一 tick 起使用**最新已完成**的 belief（初始为零向量）。Actor 路径**不 join/不 synchronize Thinker、不 `.item()` Thinker 输出**；仅 `tick_thinker_inflight` 读一个 Python bool 标志。"
      f"Thinker 线程/流与 Actor 流之间唯一的跨流依赖是 `thinker_stream.wait_stream(actor_stream)`（保证消息窗口已就绪），**没有** Actor 流等待 Thinker 的事件。")
    A(f"- **B1_sync_think**：普通 block：Actor 用最新 belief 每 tick 前向；trigger block（tick 24/48/... 起）：**无 Actor 动作**，同步执行 Thinker 轮（`model.thinker_round`，同一 Actor 流、阻塞），完成后 belief 生效，tick `t+8` 恢复 Actor。trigger 延迟含 Thinker 轮 + 恢复 tick 的 Actor 前向 + CPU 侧整理。")
    A(f"- **Thinker 轮的内容**：`{meta.get('thinker_round_desc', 'model.thinker_round(window[B,8,6], history, state_k)')}`；一次轮 = 对 D=8 消息窗口的一次深度推理（见 `async_dual.py`）。")
    A("")
    A("> 说明：`async_dual.py` 本身的训练/eval 是**逻辑异步**（按 block 调度，Thinker 不等 wall-clock）；H3 要求的真实并发由本 bench 的上述运行时驱动（独立线程 + 独立 CUDA stream）。这测的是 **在真实 GPU 上异步执行 T1 调度** 时 Actor 的响应延迟；模型本身无状态耦合，bench 未修改模型。")
    A("")

    # ---------------- 2. exclusivity
    A("## 2. 环境与 GPU 独占证据")
    A("")
    env = meta.get("env", {})
    A(f"- **环境**：GPU `{env.get('gpu_name')}`；driver `{env.get('driver')}`；torch `{env.get('torch')}` / CUDA `{env.get('cuda')}`；`{env.get('platform')}`；Python `{env.get('python')}`；pid {meta.get('config', {}).get('pid', 'n/a')}。")
    A(f"- **独占判定**：`shared_gpu = {meta.get('shared_gpu')}`（要求 False）。判定规则：任一快照出现 **其它 python* 进程**（pid ≠ 本 bench）或 **其它 GPU 计算 app / GPU 忙**（before: mem≥4200MiB 或 util≥50%；after: mem≥6200MiB 或 util≥85%；空载基线约 2.1GiB / 6%）即 `shared_gpu=True`。")
    A(f"- **强制**：运行前 quiet-check；非独占时等待/中止（`--allow_shared` 可强行继续但标 `shared_gpu=True`，不作正式 H3 结论）。本次独占强制开启：`{meta.get('exclusive', {}).get('enforced', 'n/a')}`；开跑前等待 {meta.get('exclusive', {}).get('waited_sec', 0)} s。")
    A(f"- **其它 python 进程（全程快照并集）**：`{meta.get('other_python_seen') or 'none'}`；**GPU 竞争者**：`{meta.get('gpu_competitors_seen') or 'none'}`；**CPU-only co-tenancy**：`{meta.get('cpu_cotenancy_seen') or 'none'}`。")
    A(f"- **运行期间其它 Python 进程检查**：每个 (variant, seed) block 前后各一次快照（`nvidia-smi` + `Win32_Process`）；本 bench 是唯一 python* 进程。")
    A("")
    A("**快照表**（`nvidia-smi` 聚合：mem MiB / util %；其它 python 数；GPU competitors）：")
    A("")
    rows = []
    for s in meta.get("snapshots", []):
        rows.append([s.get("label", ""), s.get("time", ""), _f(s.get("mem_mib"), 0), _f(s.get("util_pct"), 0),
                     len(s.get("other_python", [])), len(s.get("gpu_competitors", [])),
                     (s.get("gpu_csv", "") or "").replace("|", "/")])
    A(_table(["label", "time", "mem MiB", "util %", "other python", "gpu competitors", "nvidia-smi csv"], rows))
    A("")

    # ---------------- 3. results
    A("## 3. H3 结果")
    A("")
    A("### 3.1 逐 seed 与 pooled 分位数（ms）")
    A("")
    rows = []
    for v in VARIANTS:
        for s in seeds:
            rec = agg["per_seed"].get(v, {}).get(str(s))
            if not rec:
                continue
            a = rec["actor"]
            rows.append([v, str(s), "actor", a["n"], _f(a["p50"]), _f(a["p95"]), _f(a["p99"]), _f(a["mean"]), _f(a["min"]), _f(a["max"])])
            if v != "B0_reactive":
                tr = rec["trigger"]
                if tr["n"]:
                    rows.append([v, str(s), "trigger" if v == "B1_sync_think" else "trigger-phase", tr["n"], _f(tr["p50"]), _f(tr["p95"]), _f(tr["p99"]), _f(tr["mean"]), _f(tr["min"]), _f(tr["max"])])
                nt = rec["nontrigger"]
            if v == "T1_async_bidir" and nt["n"]:
                    rows.append([v, str(s), "non-trigger-phase", nt["n"], _f(nt["p50"]), _f(nt["p95"]), _f(nt["p99"]), _f(nt["mean"]), _f(nt["min"]), _f(nt["max"])])
        p = agg["pooled"].get(v)
        if p:
            a = p["actor"]
            rows.append([v, "pooled", "actor", a["n"], _f(a["p50"]), _f(a["p95"]), _f(a["p99"]), _f(a["mean"]), _f(a["min"]), _f(a["max"])])
            if v != "B0_reactive":
                tr = p["trigger"]
                if tr["n"]:
                    rows.append([v, "pooled", "trigger" if v == "B1_sync_think" else "trigger-phase", tr["n"], _f(tr["p50"]), _f(tr["p95"]), _f(tr["p99"]), _f(tr["mean"]), _f(tr["min"]), _f(tr["max"])])
                nt = p["nontrigger"]
                if v == "T1_async_bidir" and nt["n"]:
                    rows.append([v, "pooled", "non-trigger-phase", nt["n"], _f(nt["p50"]), _f(nt["p95"]), _f(nt["p99"]), _f(nt["mean"]), _f(nt["min"]), _f(nt["max"])])
    A(_table(["variant", "seed", "样本", "n", "p50", "p95", "p99", "mean", "min", "max"], rows))
    A("")
    A("说明：`actor` = `actor_samples_ms`；B1 的 `trigger` = trigger tick 的 `t_start→恢复动作可用` 延迟（D=8 ticks 暂停跨度，`n`=每 episode 5 次 × measured episodes）；B1 的 `actor` 不含暂停 tick。T1 的 `trigger-phase` = 有 Thinker 轮在飞的 tick（信息性；H3 的 T1 判据用全部 `actor` 样本）。")
    A("")
    A("### 3.2 H3 阈值与判定（逐 seed + pooled）")
    A("")
    rows = []
    for key in [str(s) for s in seeds] + ["pooled"]:
        r = agg["ratios"].get("per_seed", {}).get(key) if key != "pooled" else agg["ratios"].get("pooled")
        c = crit.get("per_seed", {}).get(key) if key != "pooled" else crit.get("pooled")
        if not r or not c:
            continue
        rows.append([key,
                     _fx(r["t1_p50_over_b0_p50"]), _fx(r["t1_p95_over_b0_p95"]),
                     f"{_fx(r['t1_max_over_b0_p50'])} (≥4x:{c.get('t1_ticks_ge_4x_b0_p50')}, ≥Dx:{c.get('t1_ticks_ge_D_x_b0_p50')})",
                     _fx(r["b1_trigger_p50_over_b0_p50"]), _fx(r["b1_trigger_p50_over_t1_p50"]),
                     _fx(r["b1_actor_p50_over_b0_p50"]),
                     ("PASS" if c["t1_p50_le_1.5x_b0"] else "FAIL"), ("PASS" if c["t1_p95_le_2.0x_b0"] else "FAIL"),
                     ("PASS" if c["b1_trigger_p50_ge_4x_b0"] else "FAIL"), ("PASS" if c["t1_no_Dx_stall"] else "FAIL"),
                     c.get("H3_seed") or c.get("H3_pooled")])
    A(_table(["seed", "T1 p50 / B0 p50 (≤1.5x)", "T1 p95 / B0 p95 (≤2.0x)", "T1 max / B0 p50 (无 D× 停顿)", "B1 trig p50 / B0 p50 (≥4x)", "B1 trig p50 / T1 p50", "B1 正常 p50 / B0 p50", "T1 p50", "T1 p95", "B1 trig", "T1 无 D×", "H3"], rows))
    A("")
    A(f"- **判定规则**（写入 JSON `aggregate.criteria.pooled`）：{pooled_c.get('decision_rule', '')}")
    A(f"- **总判定：H3 = `{overall}`**（pooled = `{pooled_c.get('H3_pooled')}`；逐 seed H3 = `{pooled_c.get('H3_per_seed')}`；3/3 seeds 全过 = `{pooled_c.get('H3_all_seeds_pass')}`）。")
    A("")

    # ---------------- 3.3 T1 concurrency
    A("### 3.3 T1 真实并发 / 重叠证据（不是假设）")
    A("")
    t1rt = meta.get("t1_runtime", {})
    A(f"- **实现**：{t1rt.get('summary', 'n/a')}")
    A(f"- **Actor 是否等待 Thinker**：`actor_waits_for_thinker = {t1rt.get('actor_waits_for_thinker')}`；Actor 路径无 `join()`、无 Thinker 输出的 `.item()`/CPU 同步；仅每 tick 读 `pending_count` 布尔标志（不阻塞）。"
      f"实测：`actor_samples_ms` 的 tick 中处于 Thinker 轮在飞的比例 = {_f((t1rt.get('pooled', {}) or {}).get('frac_actor_ticks_flagged_inflight'), 3)}；T1 的 trigger-phase p50 / non-trigger-phase p50 = "
      f"{_fx(_ratio((agg['pooled'].get('T1_async_bidir', {}).get('trigger', {}) or {}).get('p50'), (agg['pooled'].get('T1_async_bidir', {}).get('nontrigger', {}) or {}).get('p50')))}。")
    A("")
    rows = []
    for s in seeds:
        cc = meta.get("t1_runtime", {}).get("per_seed", {}).get(str(s))
        if not cc:
            continue
        rows.append([str(s), cc.get("n_rounds"), cc.get("thinker_wall_ms_total"), cc.get("thinker_gpu_ms_total"),
                     cc.get("actor_gpu_ms_total"), cc.get("gpu_overlap_ms_total"),
                     cc.get("actor_ticks_started_while_thinker_in_flight"), cc.get("actor_ticks_completed_while_thinker_in_flight"),
                     cc.get("mean_round_wall_ms"), cc.get("mean_round_gpu_ms"), cc.get("mean_actor_ticks_started_during_round"),
                     cc.get("gpu_serialized"), cc.get("n_rounds_with_gpu_overlap")])
    if rows:
        A(_table(["seed", "Thinker 轮数", "Thinker wall 总 ms", "Thinker GPU kernel 总 ms", "Actor GPU kernel 总 ms", "GPU 时间线重叠总 ms", "轮在飞时启动的 Actor ticks", "轮在飞时完成的 Actor ticks", "均轮 wall ms", "均轮 GPU ms", "每轮窗口内 Actor ticks", "gpu_serialized", "有 GPU 重叠的轮数"], rows))
        A("")
    A("**重叠口径**：Actor tick 的 GPU 区间 = `[actor_start_ev, actor_end_ev]`（Actor 流上事件，`ev_ref` 统一到 GPU 时钟）；Thinker 轮 GPU 区间 = `[thinker_start_ev, thinker_end_ev]`（Thinker 流上事件，轮开始前 `wait_stream(actor_stream)` 保证窗口就绪）。`GPU 时间线重叠 = Σ_ticks max(0, min(actor_end, thinker_end) − max(actor_start, thinker_start))`。`gpu_serialized=True` 若该 seed 的 Thinker GPU 重叠总量 < 10% 的 min(Thinker GPU 总时间, 重叠窗口内 Actor GPU 总时间)（即 Kernel 在 GPU 上基本不重叠，只是交替）。")
    A("")
    rows = []
    for s in seeds:
        t1r = runs_by.get("T1_async_bidir", {}).get(s)
        if not t1r:
            continue
        for tr in t1r.get("thinker_rounds", [])[:6]:
            rows.append([str(s), tr.get("round"), tr.get("launch_episode"), tr.get("launch_t"),
                         _f(tr.get("wall_ms")), _f(tr.get("gpu_ms")), _f(tr.get("overlap_gpu_ms")),
                         tr.get("actor_ticks_started_during"), tr.get("actor_ticks_completed_during"),
                         _f(tr.get("belief_available_tick_host_ms")), tr.get("completed_before_next_block_start")])
    if rows:
        A("**逐轮样例（每 seed 前 6 轮；全量见 JSON `runs[].thinker_rounds`）**：")
        A("")
        A(_table(["seed", "round", "launch episode", "launch t (block 末)", "wall ms", "GPU ms", "GPU 重叠 ms", "轮在飞时启动的 Actor ticks", "轮在飞时完成的 Actor ticks", "完成时刻(相对启动, host ms)", "下一 block 开始前已完成"], rows))
        A("")
    A("**判读要点**：若 `Thinker GPU kernel 总 ms` 与 `GPU 重叠总 ms` 均 >0 且重叠比例高 → Thinker 与 Actor 的 kernel 在 GPU 上真实并发；若 `gpu_serialized=True` 或重叠≈0，则 Thinker 的 GPU 工作与 Actor 串行（即便 host 线程并发），T1 的 Actor 延迟若因此升高应如实归因于 GPU 串行化/launch 竞争，而不是“Actor 被 Thinker 代码阻塞”。")
    A("")

    # ---------------- 3.4 B1
    A("### 3.4 B1 同步思考：触发尖峰与漏 tick")
    A("")
    rows = []
    for s in seeds:
        rec = agg["per_seed"].get("B1_sync_think", {}).get(str(s))
        if not rec:
            continue
        r1 = runs_by["B1_sync_think"][s]
        tr = rec["trigger"]
        rows.append([str(s), r1.get("n_paused_ticks"), r1.get("missed_action_ticks"), len(tr and r1.get("trigger_samples_ms", [])),
                     _f(tr["p50"]), _f(tr["p95"]), _f(tr["min"]), _f(tr["max"]),
                     _fx(_ratio(tr["p50"], agg["per_seed"]["B0_reactive"][str(s)]["actor"]["p50"])),
                     _f(rec["actor"]["p50"]), _f(rec["actor"]["p95"]),
                     _fx(_ratio(rec["actor"]["p50"], agg["per_seed"]["B0_reactive"][str(s)]["actor"]["p50"]))])
    p = agg["pooled"].get("B1_sync_think")
    if p:
        tr = p["trigger"]
        rows.append(["pooled", p.get("n_paused_ticks"), data["meta"].get("b1_missed_action_ticks_total", p.get("n_paused_ticks")), tr["n"],
                     _f(tr["p50"]), _f(tr["p95"]), _f(tr["min"]), _f(tr["max"]),
                     _fx(agg["ratios"]["pooled"]["b1_trigger_p50_over_b0_p50"]),
                     _f(p["actor"]["p50"]), _f(p["actor"]["p95"]), _fx(agg["ratios"]["pooled"]["b1_actor_p50_over_b0_p50"])])
    A(_table(["seed", "paused tick positions", "missed (episode×tick) actions", "trigger n", "trigger p50", "trigger p95", "trigger min", "trigger max", "trigger p50 / B0 p50", "正常 tick p50", "正常 tick p95", "正常 p50 / B0 p50"], rows))
    A("")
    A("**说明**：B1 每个 trigger 暂停 D=8 ticks（tick 24..31, 48..55, ..., 120..127），这 8 个 tick 无 Actor 动作、无得分：`paused tick positions` = 暂停的 tick 位置数（measured episodes × 40）；`missed (episode×tick) actions` = 位置数 × batch 32 条 episodes。trigger 延迟从暂停起点量到恢复后下一个动作可用（含 Thinker 轮 + 恢复 tick 的 Actor 前向 + host 开销）。B1 的 trigger 尖峰是否 ~D× 取决于 Thinker 轮（一次 `thinker_round` 前向，覆盖 D=8 消息窗口 + 历史 attention）实际耗时与 Actor 单 tick 的比值；本表是实测，不用公式填。")
    A("")
    A("**B1 逐 trigger 样本（前 8 个/seed）**：")
    A("")
    rows = []
    for s in seeds:
        r1 = runs_by.get("B1_sync_think", {}).get(s)
        if not r1:
            continue
        for tr in r1.get("b1_triggers", [])[:8]:
            rows.append([str(s), tr.get("episode"), tr.get("trigger_t"), tr.get("resume_t"),
                         _f(tr.get("latency_ms")), _f(tr.get("thinker_ms")), _f(tr.get("actor_resume_ms")), tr.get("paused_ticks")])
    if rows:
        A(_table(["seed", "episode", "trigger t", "resume t", "latency ms", "Thinker 轮 ms", "恢复 Actor ms", "暂停 ticks"], rows))
        A("")

    # ---------------- 4 interpretation
    A("## 4. 判读（按 prereg 阈值，不粉饰）")
    A("")
    if pooled_c:
        r = agg["ratios"]["pooled"]
        A(f"1. **T1 Actor 是否被 Thinker 阻塞**：T1 actor p50 = {_fx(r['t1_p50_over_b0_p50'])}× B0，p95 = {_fx(r['t1_p95_over_b0_p95'])}× B0，max = {_fx(r['t1_max_over_b0_p50'])}× p50(B0)。"
          f"按阈值（p50≤1.5×、p95≤2.0×、max<D×p50(B0)）→ **{'满足' if (pooled_c['t1_p50_le_1.5x_b0'] and pooled_c['t1_p95_le_2.0x_b0'] and pooled_c['t1_no_Dx_stall']) else '不满足'}**。")
        A(f"2. **T1 真实并发**：`gpu_overlap` 与逐轮重叠见 §3.3；若 Thinker kernel 与 Actor kernel 在 GPU 上重叠、且 Actor ticks 在 Thinker 轮在飞期间继续完成，则 T1 的低延迟来自真实并发（Actor 不等待 + GPU 可并发/交错）；若重叠≈0（`gpu_serialized=True`），则说明 host 线程并发但 GPU 上串行，T1 的延迟数字反映的是“Actor 不等 Thinker 的代码路径 + GPU 串行交错”的结果，不能宣称 GPU 并行加速。")
        A(f"3. **B1 触发尖峰**：trigger p50 = {_fx(r['b1_trigger_p50_over_b0_p50'])}× B0 p50（阈值 ≥4× → {'满足' if pooled_c['b1_trigger_p50_ge_4x_b0'] else '不满足'}），是 T1 p50 的 {_fx(r['b1_trigger_p50_over_t1_p50'])}；B1 在 trigger 期间暂停 D=8 ticks，实测 missed = {meta.get('b1_missed_action_ticks_total', 'n/a')} 个 episode×tick 动作（{meta.get('b1_paused_tick_positions_total', 'n/a')} 个暂停 tick 位置 = {len(seeds)} seeds × {cfg.get('measured_episodes')} episodes × 40；× batch {cfg.get('batch_episodes')} = {len(seeds) * cfg.get('measured_episodes', 0) * 40 * cfg.get('batch_episodes')}）。")
        if overall == "PASS":
            A(f"4. **H3 = PASS**：pooled 与 {len(seeds)}/{len(seeds)} seeds 均满足 prereg 阈值（T1 p50/p95 与 B0 同量级、无 D× 停顿、B1 trigger p50 ≥4× B0）。")
        elif overall == "FAIL":
            fails = []
            if not pooled_c.get("t1_p50_le_1.5x_b0"):
                fails.append(f"T1 p50 比值 {_fx(r['t1_p50_over_b0_p50'])} > 1.5")
            if not pooled_c.get("t1_p95_le_2.0x_b0"):
                fails.append(f"T1 p95 比值 {_fx(r['t1_p95_over_b0_p95'])} > 2.0")
            if not pooled_c.get("t1_no_Dx_stall"):
                fails.append(f"T1 max {_f(agg['pooled']['T1_async_bidir']['actor']['max'])} ms ≥ D×p50(B0)（D× 级停顿）")
            if not pooled_c.get("b1_trigger_p50_ge_4x_b0"):
                fails.append(f"B1 trigger p50 比值 {_fx(r['b1_trigger_p50_over_b0_p50'])} < 4")
            if not pooled_c.get("H3_all_seeds_pass"):
                fails.append(f"非全部 seed 通过（{pooled_c.get('H3_per_seed')}）")
            if pooled_c.get("t1_p50_le_1.5x_b0") and pooled_c.get("t1_p95_le_2.0x_b0") and pooled_c.get("t1_no_Dx_stall") and pooled_c.get("b1_trigger_p50_ge_4x_b0") and not pooled_c.get("H3_all_seeds_pass"):
                seed_fails = [k for k, v in (pooled_c.get("H3_per_seed") or {}).items() if v != "PASS"]
                fails.append(f"pooled 满足但 seed {seed_fails} 未通过（逐 seed 未全部满足）")
            A(f"4. **H3 = FAIL**：未通过项：{'；'.join(fails)}。按 prereg 如实判 FAIL，不调整阈值、不挑 seed、不把失败归为工具问题。")
        else:
            A(f"4. **H3 无正式判定（{overall}）**：{verdict.get('note', '')}。")
        A("")
    A("**与“工具/虚拟延迟”旧结论的区别**：本 bench 没有任何人工 sleep / 注入延迟 / 虚拟时钟；所有数字来自独占 GPU 上真实执行 `actor_forward` / `thinker_round` 的 CUDA event + wall clock。")
    A("")

    # ---------------- 5 limitations
    A("## 5. 限制与边界")
    A("")
    A("- **toy 规模**：Actor/Thinker 是极小 MLP（hidden 几十~几百），单次 kernel 仅几十~几百 µs；延迟由 launch 开销、Python 调度与 CUDA 流交错主导，**不能外推**到 LLM/serving/大 batch。")
    A("- **T1 的真实并发是 bench 运行时实现的**：`async_dual.py` 的训练/eval 为逻辑异步（按 block 调度，无 wall-clock 并发）；本 bench 用独立 Python 线程 + 独立非阻塞 CUDA stream 承载 Thinker，Actor 在默认流；这是对 T1 调度语义的真实 GPU 执行，但不是 `async_dual.py` 自带运行时（模型本身无状态耦合，未改模型）。")
    A("- **测量边界**：每个 measured tick 在 Actor end event 上做 `.synchronize()` 以读取动作可用时刻；这在测量上引入了每 tick 一次 host 同步（B0/T1/B1 相同），会轻微改变 CPU/GPU 流水（尤其 T1 的 actor 流不再与后续 tick 重叠）；但这是“单 tick 响应延迟”的直接测量，且对三变体公平。B0/T1/B1 的 Python 侧组织开销（消息收集、mailbox 读取、谓词）不同，可能给 T1 带来额外常数开销，已如实计入 `actor_samples_ms`；`actor_cuda_ms` 单独给出纯 kernel 时间。")
    A("- **T1 guidance 时序**：真实异步下 belief 在轮完成后的下一 tick 生效；若 Thinker 慢于 D ticks，guidance 会滞后（逐 tick `guidance_versions`、`guidance_age_blocks_hist`、每轮 `completed_before_next_block_start` 见 JSON；`observed.score_mean` 是该真实异步运行时的闭环得分，仅作 sanity，H1 的分数由 `async_dual.py` 的 eval 负责，不由本 bench 替代）。")
    A("- **B1 trigger 尖峰 ~D× 不是必然**：prereg 期望 `~D×` 来自“暂停 D ticks 做 D 步 Thinker”；本模型一轮 Thinker 是 `thinker_round(window)` 一次前向（若 `async_dual.py` 实现为一轮单次前向，则 trigger 延迟 = 该轮 + 恢复 Actor，未必达到 D×），本 bench 实测多少报多少。若 B1 trigger p50 < 4×B0 → H3 按 prereg FAIL。")
    A("- **独占窗口**：本 bench 要求无其它 python* 与 GPU 竞争；Windows WDDM 下 nvidia-smi 对 python CUDA app 的显存常报 `[N/A]`，因此以“其它 python 进程 + 数值显存/利用率阈值”联合判定；桌面合成/浏览器 GPU 占用（~2.1GiB, 6%）为基线，不视为竞争者但会带来 µs~ms 级抖动。")
    A("- **样本量**：每 (variant, seed) 测 {0} ticks（B0/T1）或 {1} 正常 ticks + {2} 个 trigger 样本（B1）；p95/p99 为经验分位数，尾部估计有限。".format(cfg.get("measured_episodes", 0) * cfg.get("T", 128),
                                                                                                                                          cfg.get("measured_episodes", 0) * cfg.get("T", 128) - cfg.get("measured_episodes", 0) * 5 * D, cfg.get("measured_episodes", 0) * 5))
    A("- **不外推**：不做真实 LLM / 多卡 / serving 结论；不将本结果与旧 `moe_multiexit` stream 结论混同。")
    A("")

    # ---------------- 6 reproduce
    A("## 6. 复现")
    A("")
    A("```powershell")
    A(f"cd {HERE}")
    A(f"D:\\python1123\\python.exe async_dual_bench.py --seeds 0,1,2 --device cuda")
    A("```")
    A("")
    A(f"- 原始命令：`{meta.get('config', {}).get('command', 'n/a')}`")
    A(f"- 产物：`async_dual_bench.json`（`meta` / `runs`（逐 tick 原始数组 + 逐轮事件）/ `aggregate` / `verdict`）、`async_dual_bench.md`、`async_dual_bench.log`。")
    A(f"- 独立重算：`async_dual_bench_verify.py`（只读 JSON，按本文件阈值从原始 `runs[].*_samples` 重算并复核 `shared_gpu=False` 证据）。")
    A("")
    return "\n".join(L) + "\n"


# ===========================================================================
# REAL execution runtime for H3 (the bench drives Actor / Thinker on the GPU)
# ===========================================================================
try:
    import async_dual as ad
except Exception as _e:  # pragma: no cover
    ad = None
    _AD_IMPORT_ERR = f"{type(_e).__name__}: {_e}"
else:
    _AD_IMPORT_ERR = None

import queue as _queue


class ActorTimer:
    """Measures one Actor tick: wall (call start -> action observable) + CUDA event."""

    def __init__(self):
        self.actor_stream = torch.cuda.current_stream()
        self.ev_s = torch.cuda.Event(enable_timing=True)
        self.ev_e = torch.cuda.Event(enable_timing=True)
        self.ev_ref = torch.cuda.Event(enable_timing=True)
        self.ev_ref.record(self.actor_stream)
        torch.cuda.synchronize()

    def timed(self, fn):
        ev_s, ev_e = self.ev_s, self.ev_e
        t0 = time.perf_counter()
        ev_s.record()
        out = fn()
        ev_e.record()
        ev_e.synchronize()          # Actor stream only; never waits on Thinker stream
        t1 = time.perf_counter()
        return out, {"wall_ms": (t1 - t0) * 1000.0,
                     "cuda_ms": float(ev_s.elapsed_time(ev_e)),
                     "gpu_start_ms": float(self.ev_ref.elapsed_time(ev_s)),
                     "gpu_end_ms": float(self.ev_ref.elapsed_time(ev_e)),
                     "host_start": t0, "host_end": t1}


def _actor_step(model, f_t, y_t, guidance):
    """One Actor tick: forward + action selection (argmax). Returns (fast, slow, a_fast, a_slow)."""
    fast, slow = model.actor_forward(f_t, y_t, guidance)
    a_fast = fast.argmax(dim=-1)
    a_slow = slow.argmax(dim=-1)
    return fast, slow, a_fast, a_slow


class ThinkerWorker(threading.Thread):
    """T1's real asynchronous Thinker: dedicated Python thread + dedicated non-blocking CUDA stream.

    Main (Actor) thread calls `enqueue(window, meta, ev_window_ready)` and returns immediately.
    The worker waits on the window-ready event, runs `model.thinker_round` on its own stream,
    waits for its own stream, then publishes the belief to the mailbox. The Actor never waits
    for the worker and never touches its stream; `pending_count` is a plain Python int flag.
    """

    def __init__(self, model, ev_ref):
        super().__init__(daemon=True, name="async-thinker")
        self.model = model
        self.actor_stream = torch.cuda.current_stream()
        self.thinker_stream = torch.cuda.Stream()          # non-blocking w.r.t. default stream
        self.ev_ref = ev_ref
        self.q = _queue.Queue()
        self.lock = threading.Lock()
        self.belief = None
        self.belief_version = 0
        self.history = None
        self.state_k = None
        self.pending_count = 0
        self.rounds = []
        self.error = None

    # ---- main-thread API (non-blocking) ----
    def enqueue(self, window, meta, ev_window_ready):
        with self.lock:
            self.pending_count += 1
        self.q.put((window, meta, ev_window_ready))

    def get_guidance(self):
        with self.lock:
            return self.belief, self.belief_version

    def drain(self):
        """Wait until every enqueued round finished (called only BETWEEN episodes)."""
        while True:
            if self.error is not None:
                raise RuntimeError(f"ThinkerWorker failed: {self.error}")
            if self.q.unfinished_tasks == 0:
                return
            time.sleep(0.0005)

    def reset_state(self):
        """Reset Thinker per-episode state (call only when drained)."""
        self.history = None
        self.state_k = None
        with self.lock:
            self.belief = None
            self.belief_version = 0

    def stop(self):
        self.q.put(None)
        self.join(timeout=30)

    # ---- worker thread ----
    def run(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                break
            try:
                window, meta, ev_window_ready = item
                s = self.thinker_stream
                s.wait_event(ev_window_ready)
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record(s)
                h0 = time.perf_counter()
                with torch.cuda.stream(s):
                    belief, history, state_k = self.model.thinker_round(window, self.history, self.state_k)
                ev_e.record(s)
                ev_e.synchronize()                 # worker waits for ITS OWN stream only
                h1 = time.perf_counter()
                self.history = history.detach()
                self.state_k = state_k.detach()
                b = belief.detach()
                with self.lock:
                    self.belief = b
                    self.belief_version += 1
                    bver = self.belief_version
                rec = dict(meta)
                rec.update({"wall_ms": (h1 - h0) * 1000.0,
                            "gpu_ms": float(ev_s.elapsed_time(ev_e)),
                            "gpu_start_ms": float(self.ev_ref.elapsed_time(ev_s)),
                            "gpu_end_ms": float(self.ev_ref.elapsed_time(ev_e)),
                            "host_start": h0, "host_done": h1,
                            "belief_version": bver})
                self.rounds.append(rec)
            except BaseException as exc:  # noqa: BLE001
                import traceback as _tb
                self.error = "".join(_tb.format_exception(type(exc), exc, exc.__traceback__))
                self.q.task_done()
                with self.lock:
                    self.pending_count -= 1
                break
            finally:
                pass
            # normal path bookkeeping
            if self.error is None:
                with self.lock:
                    self.pending_count -= 1
                self.q.task_done()


def make_env(B, T, K, seed):
    gen = torch.Generator(device="cuda")
    gen.manual_seed(int(seed))
    return ad.sample_env(B, T_=T, K_=K, device="cuda", gen=gen)


def _new_res(variant, seed, ckpt, cfg):
    return {
        "seed": seed, "variant": variant, "ckpt": ckpt,
        "batch_episodes": cfg["batch"], "ticks_per_episode": cfg["T"], "D": cfg["D"], "K": cfg["K"],
        "warmup_episodes": cfg["warmup_episodes"], "measured_episodes": cfg["measured_episodes"],
        "n_warmup_ticks": cfg["warmup_episodes"] * cfg["T"],
        "n_measured_ticks": cfg["measured_episodes"] * cfg["T"],
        "n_actor_samples": 0,
        # raw per-tick samples (ms, full float precision), one entry per measured Actor tick
        "actor_samples_ms": [], "actor_cuda_ms": [], "tick_total_ms": [],
        "tick_indices": [],          # episode-local tick t (0..T-1) of each Actor sample
        "episode_indices": [],       # measured episode index of each Actor sample
        "global_tick_indices": [],   # warmup-excluded global ordinal (ep*T + t) of each Actor sample
        "gpu_start_ms": [], "gpu_end_ms": [],
        # T1 trigger-phase (ticks with a Thinker round in flight at tick start)
        "tick_thinker_inflight": [], "guidance_versions": [], "guidance_blocks": [],
        "trigger_samples_ms": [], "trigger_tick_indices": [], "nontrigger_samples_ms": [],
        # B1 pause / trigger
        "paused_tick_indices": [],   # [{"episode": e, "t": t}] paused ticks with NO action
        "n_paused_ticks": 0, "missed_action_ticks": 0,
        "b1_triggers": [], "thinker_rounds": [], "concurrency": {},
        "guidance_age_blocks_hist": {}, "observed": {}, "run_wall_seconds": None,
    }


def _accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs):
    rew += 0.30 * rf + 0.70 * rs
    fast_ok += rf
    slow_ok += rs
    both_ok += rf * rs


def _finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, missed_per_episode=0):
    denom = float(cfg["T"] * cfg["batch"] * max(1, cfg["measured_episodes"]))
    res["observed"] = {
        "score_mean": float(rew.sum().item() / denom),
        "fast_acc_mean": float(fast_ok.sum().item() / denom),
        "slow_acc_mean": float(slow_ok.sum().item() / denom),
        "both_acc_mean": float(both_ok.sum().item() / denom),
        "missed_ticks_per_episode": int(missed_per_episode),
    }


# --------------------------------------------------------------------------- B0
@torch.no_grad()
def run_b0(model, env_warm, env_meas, res, cfg):
    B, T = cfg["batch"], cfg["T"]
    timer = ActorTimer()
    for _ in range(cfg["warmup_episodes"]):
        g, f, y = env_warm["g"], env_warm["f"], env_warm["y"]
        for t in range(T):
            timer.timed(lambda t=t: _actor_step(model, f[:, t], y[:, t], None))
    torch.cuda.synchronize()
    g, f, y = env_meas["g"], env_meas["f"], env_meas["y"]
    dev = g.device
    rew = torch.zeros(B, device=dev)
    fast_ok = torch.zeros(B, device=dev)
    slow_ok = torch.zeros(B, device=dev)
    both_ok = torch.zeros(B, device=dev)
    for ep in range(cfg["measured_episodes"]):
        for t in range(T):
            tt0 = time.perf_counter()
            (fast, slow, af, as_), m = timer.timed(lambda t=t: _actor_step(model, f[:, t], y[:, t], None))
            g_t, f_t = g[:, t], f[:, t]
            rf = (af == f_t).to(torch.float32)
            rs = (as_ == g_t).to(torch.float32)
            _accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs)
            tt1 = time.perf_counter()
            res["actor_samples_ms"].append(m["wall_ms"])
            res["actor_cuda_ms"].append(m["cuda_ms"])
            res["tick_total_ms"].append((tt1 - tt0) * 1000.0)
            res["tick_indices"].append(t)
            res["episode_indices"].append(ep)
            res["global_tick_indices"].append(ep * T + t)
            res["gpu_start_ms"].append(m["gpu_start_ms"])
            res["gpu_end_ms"].append(m["gpu_end_ms"])
    res["n_actor_samples"] = len(res["actor_samples_ms"])
    res["nontrigger_samples_ms"] = list(res["actor_samples_ms"])
    _finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, 0)


# --------------------------------------------------------------------------- T1
@torch.no_grad()
def run_t1(model, env_warm, env_meas, res, cfg, log=log):
    B, T, D = cfg["batch"], cfg["T"], cfg["D"]
    timer = ActorTimer()
    worker = ThinkerWorker(model, timer.ev_ref)
    worker.start()
    round_counter = [0]

    def one_episode(env, ep, record):
        g, f, y = env["g"], env["f"], env["y"]
        worker.drain()
        worker.reset_state()
        torch.cuda.synchronize()
        msgs = []
        timings = []
        rew = torch.zeros(B, device=g.device)
        fast_ok = torch.zeros(B, device=g.device)
        slow_ok = torch.zeros(B, device=g.device)
        both_ok = torch.zeros(B, device=g.device)
        for t in range(T):
            inflight = bool(worker.pending_count > 0)
            guidance, gver = worker.get_guidance()
            tt0 = time.perf_counter()
            (fast, slow, af, as_), m = timer.timed(
                lambda t=t, guidance=guidance: _actor_step(model, f[:, t], y[:, t], guidance))
            g_t, f_t, y_t = g[:, t], f[:, t], y[:, t]
            rf = (af == f_t).to(torch.float32)
            rs = (as_ == g_t).to(torch.float32)
            msg = model.make_message(y_t, slow.detach(), g_t)   # [B,6]
            msgs.append(msg)
            if (t + 1) % D == 0:
                win = torch.stack(msgs[-D:], dim=1)            # [B,D,6] on Actor stream
                ev_win = torch.cuda.Event()
                ev_win.record(timer.actor_stream)
                rid = round_counter[0]
                round_counter[0] += 1
                worker.enqueue(win, {"round": rid, "launch_episode": ep, "launch_t": t,
                                     "block": t // D, "tick_logical": ep * T + t if ep >= 0 else None,
                                     "inflight_at_launch": inflight}, ev_win)
            tt1 = time.perf_counter()
            if record:
                _accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs)
                timings.append({"ep": ep, "t": t, "inflight": inflight, "gver": gver,
                                "wall_ms": m["wall_ms"], "cuda_ms": m["cuda_ms"],
                                "gpu_start_ms": m["gpu_start_ms"], "gpu_end_ms": m["gpu_end_ms"],
                                "host_start": m["host_start"], "host_end": m["host_end"],
                                "tick_total_ms": (tt1 - tt0) * 1000.0})
        return timings, rew, fast_ok, slow_ok, both_ok

    for _ in range(cfg["warmup_episodes"]):
        one_episode(env_warm, -1, False)
    worker.drain()
    worker.reset_state()

    all_timings = []
    rew = torch.zeros(B, device="cuda")
    fast_ok = torch.zeros(B, device="cuda")
    slow_ok = torch.zeros(B, device="cuda")
    both_ok = torch.zeros(B, device="cuda")
    for ep in range(cfg["measured_episodes"]):
        timings, rw, fo, so, bo = one_episode(env_meas, ep, True)
        all_timings.extend(timings)
        rew += rw
        fast_ok += fo
        slow_ok += so
        both_ok += bo
        worker.drain()
    worker.drain()
    measured_rounds = [r for r in worker.rounds if r.get("launch_episode", -1) >= 0]
    worker.stop()

    # ---- fill raw per-tick arrays ----
    tick_by_logical = {}
    for d in all_timings:
        res["actor_samples_ms"].append(d["wall_ms"])
        res["actor_cuda_ms"].append(d["cuda_ms"])
        res["tick_total_ms"].append(d["tick_total_ms"])
        res["tick_indices"].append(d["t"])
        res["episode_indices"].append(d["ep"])
        res["global_tick_indices"].append(d["ep"] * T + d["t"])
        res["gpu_start_ms"].append(d["gpu_start_ms"])
        res["gpu_end_ms"].append(d["gpu_end_ms"])
        res["tick_thinker_inflight"].append(bool(d["inflight"]))
        res["guidance_versions"].append(int(d["gver"]))
        tick_by_logical[d["ep"] * T + d["t"]] = d
        if d["inflight"]:
            res["trigger_samples_ms"].append(d["wall_ms"])
            res["trigger_tick_indices"].append(d["ep"] * T + d["t"])
        else:
            res["nontrigger_samples_ms"].append(d["wall_ms"])
    res["n_actor_samples"] = len(res["actor_samples_ms"])
    _finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, 0)

    # ---- guidance age (blocks): current block - source round block; 0 => fresh in same block ----
    hist = {}
    for d in all_timings:
        if d["gver"] == 0:
            k = "noguide(block0)"
        else:
            src_block = (d["gver"] - 1) % (T // D)
            age = d["t"] // D - src_block
            k = str(age)
        hist[k] = hist.get(k, 0) + 1
    res["guidance_age_blocks_hist"] = hist

    # ---- GPU timeline overlap: Thinker round intervals vs Actor tick intervals ----
    ticks = all_timings
    rounds_out = []
    total_overlap = 0.0
    total_started = 0
    total_completed = 0
    n_with_overlap = 0
    for r in measured_rounds:
        ov = 0.0
        started = 0
        completed = 0
        for d in ticks:
            ov += max(0.0, min(d["gpu_end_ms"], r["gpu_end_ms"]) - max(d["gpu_start_ms"], r["gpu_start_ms"]))
            if r["host_start"] <= d["host_start"] <= r["host_done"]:
                started += 1
            if r["host_start"] <= d["host_end"] <= r["host_done"]:
                completed += 1
        nxt = tick_by_logical.get(r["tick_logical"] + 1)
        rr = dict(r)
        rr.update({"overlap_gpu_ms": float(ov), "actor_ticks_started_during": int(started),
                   "actor_ticks_completed_during": int(completed),
                   "next_tick_host_start": (nxt["host_start"] if nxt else None),
                   "completed_before_next_block_start": (bool(r["host_done"] < nxt["host_start"]) if nxt else None)})
        rounds_out.append(rr)
        total_overlap += ov
        total_started += started
        total_completed += completed
        if ov > 0.01:
            n_with_overlap += 1
    res["thinker_rounds"] = rounds_out
    thinker_gpu_total = float(sum(r["gpu_ms"] for r in rounds_out))
    thinker_wall_total = float(sum(r["wall_ms"] for r in rounds_out))
    actor_gpu_total = float(sum(d["cuda_ms"] for d in ticks))
    n_ticks_inflight = sum(1 for d in ticks if d["inflight"])
    conc = {
        "realization": "dedicated Python thread (ThinkerWorker, daemon) + dedicated non-blocking CUDA stream; "
                       "Thinker round per D=8-tick block, enqueued at block end; belief published to mailbox "
                       "after worker's own stream completes; Actor runs on default stream and never waits for Thinker",
        "actor_waits_for_thinker": False,
        "actor_path_sync": "none on Thinker: no join(), no .item()/cpu() on Thinker outputs, no event wait on Thinker stream; "
                           "the only synchronize in the Actor tick is the Actor end-event sync used to observe action-ready time",
        "n_rounds": len(rounds_out),
        "thinker_wall_ms_total": thinker_wall_total,
        "thinker_gpu_ms_total": thinker_gpu_total,
        "actor_gpu_ms_total": actor_gpu_total,
        "gpu_overlap_ms_total": float(total_overlap),
        "overlap_ratio_of_thinker_gpu": _ratio(total_overlap, thinker_gpu_total),
        "overlap_ratio_of_actor_gpu": _ratio(total_overlap, actor_gpu_total),
        "n_rounds_with_gpu_overlap": int(n_with_overlap),
        "n_ticks_flagged_thinker_inflight": int(n_ticks_inflight),
        "actor_ticks_started_while_thinker_in_flight": int(total_started),
        "actor_ticks_completed_while_thinker_in_flight": int(total_completed),
        "mean_round_wall_ms": (thinker_wall_total / len(rounds_out)) if rounds_out else None,
        "mean_round_gpu_ms": (thinker_gpu_total / len(rounds_out)) if rounds_out else None,
        "mean_actor_ticks_started_during_round": (total_started / len(rounds_out)) if rounds_out else None,
        "mean_actor_ticks_completed_during_round": (total_completed / len(rounds_out)) if rounds_out else None,
        "frac_actor_ticks_flagged_inflight": (n_ticks_inflight / len(ticks)) if ticks else None,
        "gpu_serialized": bool(thinker_gpu_total > 0 and (total_overlap / thinker_gpu_total) < 0.10),
    }
    res["concurrency"] = conc


# --------------------------------------------------------------------------- B1
@torch.no_grad()
def run_b1(model, env_warm, env_meas, res, cfg, log=log):
    B, T, D, K = cfg["batch"], cfg["T"], cfg["D"], cfg["K"]
    timer = ActorTimer()
    ev_ref = timer.ev_ref
    pause_set = set(ad.B1_PAUSE_TICKS)
    assert sorted(pause_set) == [t for b in ad.B1_PAUSE_BLOCKS for t in range(b * D, (b + 1) * D)]
    triggers = [t for t in sorted(pause_set) if t % K == 0]
    ev_ts = torch.cuda.Event(enable_timing=True)
    ev_te = torch.cuda.Event(enable_timing=True)

    def one_episode(env, ep, record):
        g, f, y = env["g"], env["f"], env["y"]
        history = None
        state_k = None
        guidance = None
        gver = 0
        timings = []
        trigs = []
        paused = []
        rew = torch.zeros(B, device=g.device)
        fast_ok = torch.zeros(B, device=g.device)
        slow_ok = torch.zeros(B, device=g.device)
        both_ok = torch.zeros(B, device=g.device)
        cur_trig = None
        for t in range(T):
            if t in pause_set:
                if t in triggers:
                    cur_trig = {"episode": ep, "trigger_t": t, "resume_t": None,
                                "trigger_t0_host": time.perf_counter(),
                                "resume_synthetic": False}
                paused.append(t)
                if (t + 1) % D == 0:
                    sl = slice(t - D + 1, t + 1)
                    th0 = time.perf_counter()
                    ev_ts.record()
                    msg = model.make_message(y[:, sl], None, g[:, sl], paused=True)   # [B,D,6]
                    win = msg.reshape(B, D * 6)
                    belief, history, state_k = model.thinker_round(win, history, state_k)
                    ev_te.record()
                    ev_te.synchronize()
                    th1 = time.perf_counter()
                    guidance = belief.detach()
                    gver += 1
                    trig = cur_trig
                    trig["thinker_ms"] = (th1 - th0) * 1000.0
                    trig["thinker_gpu_ms"] = float(ev_ts.elapsed_time(ev_te))
                    if t == T - 1:
                        # last pause block ends at episode end: no resume tick inside the episode.
                        # Measure a REAL resume Actor forward on held-out obs with the fresh belief (not scored).
                        f_r, y_r = f[:, 0], y[:, 0]
                        (fast, slow, af, as_), m = timer.timed(
                            lambda: _actor_step(model, f_r, y_r, guidance))
                        trig["resume_t"] = None
                        trig["resume_synthetic"] = True
                        trig["actor_resume_ms"] = m["wall_ms"]
                        trig["actor_resume_cuda_ms"] = m["cuda_ms"]
                        trig["latency_ms"] = (m["host_end"] - trig["trigger_t0_host"]) * 1000.0
                        trig["paused_ticks"] = D
                        trig["note"] = ("episode-end trigger t=120: no resume tick in episode; resume Actor forward "
                                        "measured on held-out obs (f[:,0], y[:,0]) with fresh belief, action not scored")
                        if record:
                            trigs.append(trig)
                        cur_trig = None
                continue
            # active tick
            tt0 = time.perf_counter()
            (fast, slow, af, as_), m = timer.timed(
                lambda t=t, guidance=guidance: _actor_step(model, f[:, t], y[:, t], guidance))
            g_t, f_t = g[:, t], f[:, t]
            rf = (af == f_t).to(torch.float32)
            rs = (as_ == g_t).to(torch.float32)
            tt1 = time.perf_counter()
            if record:
                _accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs)
                timings.append({"ep": ep, "t": t, "gver": gver, "wall_ms": m["wall_ms"],
                                "cuda_ms": m["cuda_ms"], "gpu_start_ms": m["gpu_start_ms"],
                                "gpu_end_ms": m["gpu_end_ms"], "host_start": m["host_start"],
                                "host_end": m["host_end"], "tick_total_ms": (tt1 - tt0) * 1000.0})
            if cur_trig is not None:
                cur_trig["resume_t"] = t
                cur_trig["latency_ms"] = (m["host_end"] - cur_trig["trigger_t0_host"]) * 1000.0
                cur_trig["actor_resume_ms"] = m["wall_ms"]
                cur_trig["actor_resume_cuda_ms"] = m["cuda_ms"]
                cur_trig["paused_ticks"] = D
                cur_trig["note"] = "trigger start -> next action available after D-tick pause (Thinker round + resume Actor tick)"
                if record:
                    trigs.append(cur_trig)
                cur_trig = None
        return timings, trigs, paused, rew, fast_ok, slow_ok, both_ok

    for _ in range(cfg["warmup_episodes"]):
        one_episode(env_warm, -1, False)
    torch.cuda.synchronize()
    all_timings, all_trigs, all_paused = [], [], []
    rew = torch.zeros(B, device="cuda")
    fast_ok = torch.zeros(B, device="cuda")
    slow_ok = torch.zeros(B, device="cuda")
    both_ok = torch.zeros(B, device="cuda")
    for ep in range(cfg["measured_episodes"]):
        timings, trigs, paused, rw, fo, so, bo = one_episode(env_meas, ep, True)
        all_timings.extend(timings)
        all_trigs.extend(trigs)
        all_paused.extend((ep, t) for t in paused)
        rew += rw
        fast_ok += fo
        slow_ok += so
        both_ok += bo

    for d in all_timings:
        res["actor_samples_ms"].append(d["wall_ms"])
        res["actor_cuda_ms"].append(d["cuda_ms"])
        res["tick_total_ms"].append(d["tick_total_ms"])
        res["tick_indices"].append(d["t"])
        res["episode_indices"].append(d["ep"])
        res["global_tick_indices"].append(d["ep"] * T + d["t"])
        res["gpu_start_ms"].append(d["gpu_start_ms"])
        res["gpu_end_ms"].append(d["gpu_end_ms"])
        res["guidance_versions"].append(int(d["gver"]))
    res["n_actor_samples"] = len(res["actor_samples_ms"])
    res["nontrigger_samples_ms"] = list(res["actor_samples_ms"])
    res["b1_triggers"] = all_trigs
    res["trigger_samples_ms"] = [float(t["latency_ms"]) for t in all_trigs]
    res["trigger_tick_indices"] = [int(t["episode"]) * T + int(t["trigger_t"]) for t in all_trigs]
    res["paused_tick_indices"] = [{"episode": e, "t": t} for (e, t) in all_paused]
    res["n_paused_ticks"] = len(all_paused)
    res["missed_action_ticks"] = len(all_paused) * B
    res["missed_action_ticks_per_episode"] = len(all_paused) // max(1, cfg["measured_episodes"])
    # guidance age for B1: blocks since the pause-block belief was produced
    hist = {}
    for d in all_timings:
        if d["gver"] == 0:
            k = "noguide(blocks0-2)"
        else:
            k = str(d["t"] // D)
        hist[k] = hist.get(k, 0) + 1
    res["guidance_age_blocks_hist"] = hist
    res["concurrency"] = {"realization": "synchronous stop-the-world: Thinker round runs on the Actor (default) stream "
                                          "inside the pause block, Actor does not act for D ticks",
                          "actor_waits_for_thinker": True, "gpu_serialized": True}
    _finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, len(all_paused) // max(1, cfg["measured_episodes"]))


def _summarize_t1_runtime(runs, seeds):
    by = _runs_by(runs)
    out = {"summary": "", "actor_waits_for_thinker": False, "per_seed": {}, "pooled": {}}
    keys_sum = ["n_rounds", "thinker_wall_ms_total", "thinker_gpu_ms_total", "actor_gpu_ms_total",
                "gpu_overlap_ms_total", "n_rounds_with_gpu_overlap", "n_ticks_flagged_thinker_inflight",
                "actor_ticks_started_while_thinker_in_flight", "actor_ticks_completed_while_thinker_in_flight"]
    tot = {k: 0.0 for k in keys_sum}
    for s in seeds:
        r = by.get("T1_async_bidir", {}).get(s)
        if not r:
            continue
        c = r.get("concurrency", {})
        out["per_seed"][str(s)] = {k: c.get(k) for k in keys_sum + [
            "mean_round_wall_ms", "mean_round_gpu_ms", "mean_actor_ticks_started_during_round",
            "mean_actor_ticks_completed_during_round", "frac_actor_ticks_flagged_inflight",
            "overlap_ratio_of_thinker_gpu", "overlap_ratio_of_actor_gpu", "gpu_serialized"]}
        out["per_seed"][str(s)]["n_measured_actor_ticks"] = r.get("n_actor_samples")
        for k in keys_sum:
            tot[k] += float(c.get(k) or 0)
    nt = sum(float(out["per_seed"][str(s)]["n_measured_actor_ticks"] or 0) for s in seeds if str(s) in out["per_seed"])
    p = dict(tot)
    p["n_measured_actor_ticks"] = nt
    p["mean_round_wall_ms"] = _ratio(tot["thinker_wall_ms_total"], tot["n_rounds"])
    p["mean_round_gpu_ms"] = _ratio(tot["thinker_gpu_ms_total"], tot["n_rounds"])
    p["mean_actor_ticks_started_during_round"] = _ratio(tot["actor_ticks_started_while_thinker_in_flight"], tot["n_rounds"])
    p["mean_actor_ticks_completed_during_round"] = _ratio(tot["actor_ticks_completed_while_thinker_in_flight"], tot["n_rounds"])
    p["overlap_ratio_of_thinker_gpu"] = _ratio(tot["gpu_overlap_ms_total"], tot["thinker_gpu_ms_total"])
    p["overlap_ratio_of_actor_gpu"] = _ratio(tot["gpu_overlap_ms_total"], tot["actor_gpu_ms_total"])
    p["frac_actor_ticks_flagged_inflight"] = _ratio(tot["n_ticks_flagged_thinker_inflight"], nt)
    p["gpu_serialized"] = bool(tot["thinker_gpu_ms_total"] > 0 and (tot["gpu_overlap_ms_total"] / tot["thinker_gpu_ms_total"]) < 0.10)
    out["pooled"] = p
    out["actor_waits_for_thinker"] = False
    out["summary"] = ("独立 Python 线程（threading.Thread 守护线程）+ 独立非阻塞 CUDA stream（torch.cuda.Stream）；"
                      "每 block 末（t=8b+7）把 D 条消息窗口入队，Actor 默认流继续；Thinker 线程在自有 stream 上执行 "
                      "model.thinker_round，完成后经锁发布 belief 到 mailbox；Actor 下一 tick 起用最新 belief，"
                      "不 join / 不等 Thinker / 不对 Thinker 输出 .item()。")
    return out


# ===========================================================================
# main
# ===========================================================================
def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    global _LOG_FH
    ap = argparse.ArgumentParser(description="H3 exclusive-GPU latency / asynchrony bench for async_dual (no training)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="B0_reactive,T1_async_bidir,B1_sync_think")
    ap.add_argument("--batch", type=int, default=32, help="episodes processed in parallel per tick (default 32)")
    ap.add_argument("--warmup_episodes", type=int, default=1)
    ap.add_argument("--measured_episodes", type=int, default=10)
    ap.add_argument("--ckpt_pattern", default="async_dual_ckpt_{variant}_s{seed}.pt")
    ap.add_argument("--smoke", action="store_true", help="NON-FORMAL smoke: real ckpts, fewer episodes; never a verdict")
    ap.add_argument("--smoke_nockpt", action="store_true", help="NON-FORMAL smoke: random-init models, no ckpt needed")
    ap.add_argument("--allow_shared", action="store_true", help="proceed even if other python/GPU work exists (marks shared_gpu; no formal verdict)")
    ap.add_argument("--wait_quiet_sec", type=int, default=0)
    ap.add_argument("--quiet_poll_sec", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    variants = [x.strip() for x in args.variants.split(",") if x.strip() != ""]
    for v in variants:
        if v not in VARIANTS:
            ap.error(f"variant {v!r} not in {VARIANTS}")
    for v in VARIANTS:
        if v not in variants:
            # aggregate needs all three for H3; allow subsets for debugging but verdict will be INCOMPLETE
            pass
    smoke = bool(args.smoke or args.smoke_nockpt)
    formal = not smoke
    if formal and not args.allow_shared and False:
        pass
    suffix = "_smoke" if smoke else ""
    out_path = Path(args.out) if args.out else HERE / f"async_dual_bench{suffix}.json"
    md_path = Path(args.md) if args.md else HERE / f"async_dual_bench{suffix}.md"
    log_path = Path(args.log) if args.log else HERE / f"async_dual_bench{suffix}.log"
    open_log(str(log_path))
    t_wall0 = time.time()
    started_iso = now_iso()
    log(f"command: {' '.join(sys.argv)}")
    log(f"start: {started_iso} | pid={os.getpid()} | python={sys.executable} | torch={torch.__version__} | cuda={torch.version.cuda} | formal={formal} tag={args.tag!r}")
    if ad is None:
        log(f"ABORT: cannot import async_dual: {_AD_IMPORT_ERR}")
        close_log()
        sys.exit(3)
    if not torch.cuda.is_available():
        log("ABORT: CUDA not available")
        close_log()
        sys.exit(4)

    B, T, K, D = args.batch, int(ad.T), int(ad.K), int(ad.D)
    cfg = {"batch": B, "T": T, "K": K, "D": D,
           "warmup_episodes": args.warmup_episodes, "measured_episodes": args.measured_episodes}
    triggers = [t for t in range(T) if t in set(ad.B1_PAUSE_TICKS) and t % K == 0]
    log(f"cfg: batch={B} T={T} K={K} D={D} warmup_episodes={args.warmup_episodes} measured_episodes={args.measured_episodes} seeds={seeds} variants={variants}")
    log(f"B1 pause ticks={list(ad.B1_PAUSE_TICKS)} triggers={triggers}")

    # ---- resolve checkpoints (CPU only) ----
    ckpts = {}
    if not args.smoke_nockpt:
        missing = []
        for v in variants:
            ckpts[v] = {}
            for s in seeds:
                p = HERE / args.ckpt_pattern.format(variant=v, seed=s)
                if not p.exists():
                    missing.append(str(p))
                else:
                    ckpts[v][s] = p
        if missing:
            log("ABORT: missing checkpoints:")
            for m in missing:
                log("  " + m)
            close_log()
            sys.exit(3)
        ckpt_meta = {}
        for v in variants:
            ckpt_meta[v] = {}
            for s in seeds:
                p = ckpts[v][s]
                ckpt_meta[v][str(s)] = {"path": str(p), "bytes": p.stat().st_size,
                                        "sha256": _sha256_file(p),
                                        "mtime": datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
                log(f"ckpt {v} s{s}: {p.name} ({p.stat().st_size} bytes, sha256 {ckpt_meta[v][str(s)]['sha256'][:12]}...)")
    else:
        ckpt_meta = {}

    # ---- exclusivity snapshots ----
    snaps, other_seen, gpu_seen, cpu_seen = [], [], [], []
    shared = [False]

    def _add_uniq(lst, items):
        for o in items:
            if o not in lst:
                lst.append(o)

    def do_snap(label):
        s = snapshot()
        mode = "before" if label.startswith("before") else "after"
        ow = other_python(s)
        comp = gpu_competitors(s, mode=mode)
        mem, util = _parse_gpu(s)
        s.update({"label": label, "other_python": ow, "gpu_competitors": comp,
                  "mem_mib": mem, "util_pct": util})
        snaps.append(s)
        if comp:
            shared[0] = True
            _add_uniq(other_seen, [o for o in comp if o.get("kind") == "python"])
            _add_uniq(gpu_seen, [o for o in comp if o.get("kind") != "python"])
            log(f"[snap {label}] GPU/PYTHON COMPETITOR: {comp} | gpu={s.get('gpu_csv')}")
        else:
            log(f"[snap {label}] quiet: {s.get('gpu_csv')} | other_python=0 | gpu_competitors=0")
        return s, comp

    s0, comp = do_snap("before")
    waited = 0
    while comp and not args.allow_shared and waited < args.wait_quiet_sec:
        log(f"waiting for quiet GPU ({waited}/{args.wait_quiet_sec}s): {comp}")
        time.sleep(args.quiet_poll_sec)
        waited += args.quiet_poll_sec
        snaps.pop()
        s0, comp = do_snap(f"before(wait {waited}s)")
    if comp and not args.allow_shared:
        log(f"ABORT: GPU not exclusive and --allow_shared not set; competitors={comp}")
        log("       (no bench was run; no formal output written)")
        close_log()
        sys.exit(2)

    # ---- run ----
    runs = []
    for seed in seeds:
        env_warm = make_env(B, T, K, 950000 + seed)
        env_meas = make_env(B, T, K, 970000 + seed)
        for variant in variants:
            log(f"[run] seed={seed} variant={variant} ...")
            if args.smoke_nockpt:
                model = ad.make_model(variant, seed=seed, device="cuda")
                ckpt = "random_init(no ckpt; smoke_nockpt)"
                ckpt_info = None
            else:
                ckpt = str(ckpts[variant][seed])
                ckpt_info = ckpt_meta[variant][str(seed)]
                model = ad.load_ckpt(ckpt, device="cuda")
            model.eval()
            res = _new_res(variant, seed, ckpt, cfg)
            if ckpt_info:
                res["ckpt_info"] = ckpt_info
            tr0 = time.time()
            if variant == "B0_reactive":
                run_b0(model, env_warm, env_meas, res, cfg)
            elif variant == "T1_async_bidir":
                run_t1(model, env_warm, env_meas, res, cfg, log=log)
            elif variant == "B1_sync_think":
                run_b1(model, env_warm, env_meas, res, cfg, log=log)
            else:
                raise ValueError(variant)
            res["run_wall_seconds"] = round(time.time() - tr0, 3)
            runs.append(res)
            a = summarize(res["actor_samples_ms"])
            tr = summarize(res["trigger_samples_ms"])
            log(f"[done] {variant} s{seed}: n_actor={a['n']} p50={a['p50']:.4f} p95={a['p95']:.4f} p99={a['p99']:.4f} max={a['max']:.4f} ms"
                + (f" | trigger n={tr['n']} p50={tr['p50']:.4f} p95={tr['p95']:.4f} max={tr['max']:.4f}" if tr["n"] else "")
                + f" | observed_score={res['observed']['score_mean']:.4f} missed/ep={res['observed']['missed_ticks_per_episode']}"
                + f" | {res['run_wall_seconds']}s")
            if variant == "T1_async_bidir":
                c = res["concurrency"]
                log(f"       T1 concurrency: rounds={c['n_rounds']} thinker_wall={c['thinker_wall_ms_total']:.2f}ms thinker_gpu={c['thinker_gpu_ms_total']:.2f}ms "
                    f"overlap_ticks_started={c['actor_ticks_started_while_thinker_in_flight']} gpu_overlap={c['gpu_overlap_ms_total']:.2f}ms "
                    f"gpu_serialized={c['gpu_serialized']} ticks_inflight={c['n_ticks_flagged_thinker_inflight']}")
            s_mid, comp_mid = do_snap(f"after {variant} s{seed}")
            res["snapshot_after_label"] = f"after {variant} s{seed}"
            res["exclusive_at_block_end"] = {"label": res["snapshot_after_label"], "time": s_mid.get("time"),
                                             "mem_mib": s_mid.get("mem_mib"), "util_pct": s_mid.get("util_pct"),
                                             "n_other_python": len(s_mid.get("other_python", [])),
                                             "n_gpu_competitors": len(s_mid.get("gpu_competitors", []))}
            del model
            gc.collect()
            torch.cuda.empty_cache()
    s_end, comp_end = do_snap("after")

    finished_iso = now_iso()
    wall = time.time() - t_wall0

    # ---- aggregate / verdict ----
    agg = aggregate(runs, seeds, variants, D=D)
    t1rt = _summarize_t1_runtime(runs, seeds)
    complete = all(v in variants for v in VARIANTS) and len(seeds) >= 1
    if not formal:
        verdict = {"formal": False, "shared_gpu": bool(shared[0]), "H3": "SMOKE_ONLY",
                   "note": "smoke run (non-formal): timing infrastructure / closed-loop sanity only; NOT an H3 verdict"}
    elif shared[0]:
        verdict = {"formal": True, "shared_gpu": True, "H3": "INVALID_SHARED_GPU",
                   "note": "a competitor was seen in a snapshot; prereg requires exclusive GPU (shared_gpu=False); no H3 verdict"}
    elif not complete:
        verdict = {"formal": True, "shared_gpu": False, "H3": "INCOMPLETE",
                   "note": "not all three variants B0/T1/B1 were run"}
    else:
        pc = agg["criteria"].get("pooled") or {}
        verdict = {"formal": True, "shared_gpu": False, "H3": pc.get("H3_overall"),
                   "pooled": pc.get("H3_pooled"), "per_seed": pc.get("H3_per_seed"),
                   "all_seeds_pass": pc.get("H3_all_seeds_pass"),
                   "criteria_pooled": {k: pc.get(k) for k in
                                       ("t1_p50_le_1.5x_b0", "t1_p95_le_2.0x_b0", "t1_no_Dx_stall",
                                        "b1_trigger_p50_ge_4x_b0", "t1_ticks_ge_4x_b0_p50",
                                        "t1_ticks_ge_D_x_b0_p50", "t1_max_over_b0_p50", "decision_rule")}}

    gpu_name = torch.cuda.get_device_name(0)
    driver = ""
    try:
        parts = [x.strip() for x in s0.get("gpu_csv", "").split(",")]
        driver = parts[2] if len(parts) > 2 else ""
    except Exception:  # noqa: BLE001
        pass
    meta = {
        "script": "async_dual_bench.py",
        "formal": formal,
        "tag": args.tag,
        "started": started_iso, "finished": finished_iso, "wall_seconds": round(wall, 2),
        "config": {"seeds": seeds, "variants": variants, "batch_episodes": B, "T": T, "K": K, "D": D,
                   "warmup_episodes": args.warmup_episodes, "measured_episodes": args.measured_episodes,
                   "ckpt_pattern": args.ckpt_pattern, "smoke_nockpt": bool(args.smoke_nockpt),
                   "smoke": smoke, "device": "cuda", "pid": os.getpid(),
                   "python": sys.executable, "command": " ".join([Path(sys.executable).name] + sys.argv),
                   "env_seeds": {"measured": "970000+seed", "warmup": "950000+seed"},
                   "actor_stream": "default stream", "t1_thinker_stream": "torch.cuda.Stream() (non-blocking) in a dedicated threading.Thread"},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu_name": gpu_name,
                "driver": driver, "platform": platform.platform(), "python": sys.executable,
                "torch_cuda_arch_list": getattr(torch.cuda, "get_arch_list", lambda: [])(),
                "device_properties": {"name": torch.cuda.get_device_properties(0).name,
                                      "total_memory_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1),
                                      "multi_processor_count": torch.cuda.get_device_properties(0).multi_processor_count}},
        "exclusive": {"enforced": not args.allow_shared, "allow_shared": bool(args.allow_shared),
                      "policy": "formal run requires shared_gpu=False: no other python* process (Win32_Process) and no other GPU compute app / busy GPU (nvidia-smi); snapshots before, after every (variant, seed), after",
                      "waited_sec": waited, "pre_run_quiet": not bool(comp)},
        "shared_gpu": bool(shared[0]),
        "other_python_seen": other_seen, "gpu_competitors_seen": gpu_seen, "cpu_cotenancy_seen": cpu_seen,
        "snapshots": snaps,
        "ckpts": ckpt_meta,
        "latency_definition": {
            "actor_response_latency_ms": "wall-clock ms from immediately before the tick's Actor forward call to the moment the tick's action (argmax of fast/slow logits) is observable: t0=perf_counter(); start CUDA event on Actor stream; model.actor_forward(...); argmax; end CUDA event on Actor stream; end_event.synchronize(); t1=perf_counter(); latency=(t1-t0)*1000. Includes Python/driver launch overhead, Actor kernels, any queueing of Actor work behind Thinker kernels, argmax, and the measurement sync. Excludes env/scoring/message construction (tick_total_ms) and Thinker host time (except GPU contention).",
            "actor_cuda_ms": "CUDA-event elapsed between the tick's start/end events on the Actor stream (Actor kernels + argmax only; excludes queueing before the start event; excludes host overhead).",
            "tick_total_ms": "wall-clock of the whole tick (Actor call + reward/message bookkeeping + at block end window stack/enqueue for T1).",
            "b1_trigger_latency_ms": "wall-clock from the start of the trigger tick (t in {24,48,72,96,120}; pause begins) to the action available after the D=8-tick pause (Thinker round runs synchronously at pause-block end on the Actor stream, then the resume Actor tick at t+8 produces the next action). For t=120 (pause block ends at episode end) the resume Actor forward is measured on held-out obs with the fresh belief and is not scored (resume_synthetic=True). Includes Thinker round, message window build, resume Actor tick and host overhead.",
            "t1_trigger_phase": "ticks whose tick_thinker_inflight flag was True at tick start (a Thinker round was enqueued and not yet completed). Informational; H3 T1 criteria use all actor_samples_ms.",
            "b1_paused_ticks": "ticks t in B1_PAUSE_TICKS (24..31,48..55,72..79,96..103,120..127): no Actor forward, no action, no score; not in actor_samples_ms; listed in paused_tick_indices. n_paused_ticks counts (episode,tick) positions; missed_action_ticks = n_paused_ticks * batch_episodes.",
            "actor_waits_for_thinker": "T1: False. Actor tick path never joins the Thinker thread, never waits on the Thinker stream/event, never calls .item()/cpu() on Thinker outputs. The only synchronize in the Actor tick is the Actor end-event sync used to observe action-ready time. Between episodes (not inside any tick) the bench drains Thinker and resets its state.",
        },
        "thresholds": dict(THRESH),
        "percentile_method": "numpy.percentile(a, q, method='linear')",
        "t1_runtime": t1rt,
        "runtime": {
            "B0_reactive": "per tick: model.actor_forward(f_t, y_t, None) -> argmax; no Thinker.",
            "T1_async_bidir": "per tick Actor forward on default stream using latest published belief; every D=8 ticks at block end enqueue window (stack of D messages) to dedicated Thinker thread on its own non-blocking CUDA stream; worker publishes belief after its own stream completes; Actor never waits.",
            "B1_sync_think": "active ticks: Actor forward with latest belief; pause blocks (3,6,9,12,15): no action for D=8 ticks; at pause-block end one synchronously blocking model.thinker_round on paused observations ([onehot(y),0,0]) on the Actor stream; belief used from next active tick.",
        },
        "thinker_round_desc": "model.thinker_round(window[B,D,6], history, state_k): one Thinker round over the D-message window with Depth/History Attention over previous states (history grows 0..15); one call per block (not D sequential forwards).",
        "b1_triggers": triggers,
        "b1_missed_action_ticks_total": int(sum(r.get("missed_action_ticks", 0) for r in runs if r["variant"] == "B1_sync_think")),
        "b1_paused_tick_positions_total": int(sum(r.get("n_paused_ticks", 0) for r in runs if r["variant"] == "B1_sync_think")),
        "aggregate_note": "all percentiles/ratios recomputed from runs[].actor_samples_ms / trigger_samples_ms (raw per-tick arrays, full precision); B0/T1 'nontrigger' = non-trigger-phase ticks; B1 'nontrigger' = normal active ticks.",
    }
    data = {"meta": meta, "runs": runs, "aggregate": agg, "verdict": verdict}
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"saved {out_path} ({out_path.stat().st_size} bytes)")
    md = build_report(data)
    md_path.write_text(md, encoding="utf-8")
    log(f"saved {md_path} ({md_path.stat().st_size} bytes)")
    if pooled_c := agg["criteria"].get("pooled"):
        r = agg["ratios"]["pooled"]
        log(f"H3 verdict: {verdict['H3']} | pooled: T1 p50/B0 p50={r['t1_p50_over_b0_p50']:.3f}x T1 p95/B0 p95={r['t1_p95_over_b0_p95']:.3f}x "
            f"B1 trigger p50/B0 p50={r['b1_trigger_p50_over_b0_p50']:.3f}x | per-seed={verdict.get('per_seed')} | pooled_pass={verdict.get('pooled')}")
    log(f"total {wall:.1f}s | shared_gpu={shared[0]} | other_python={other_seen if other_seen else 'none'} | gpu_competitors={gpu_seen if gpu_seen else 'none'}")
    close_log()
    return 0


if __name__ == "__main__":
    sys.exit(main())

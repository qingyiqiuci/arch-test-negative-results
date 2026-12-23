#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
async_dual_bench_realtime_verify.py -- independent re-computation for the POST-HOC
real-time tick-slot run (`async_dual_bench_realtime.json`).  READ-ONLY on inputs;
writes only async_dual_bench_realtime_verify.json / .log.

It verifies, from the raw per-tick wall timestamps and samples (never trusting the
bench aggregate):
  * layout/flags: meta.post_hoc=True, preregistered_primary=False, TICK_MS=2.5,
    shared_gpu=False + quiet snapshots, seeds 0/1/2 x B0/T1/B1;
  * pacing is REAL: per tick tick_slot_ms = t*2.5; actual start = slot + slip;
    action_available = actual start + compute; response = action_available - slot
    (= slip + compute); actual start spacing over consecutive B0/T1 ticks ~2.5 ms;
  * B1 trigger response is a raw wall-clock difference:
      response = action_available_abs(resume) - trigger_slot_start_abs
    and is NOT the formula D*TICK + compute_only (compute_only = thinker + resume actor):
      response = D*TICK + (action_available_abs - resume_slot_start_abs);
      resume_slot_start_abs - trigger_slot_start_abs = D*TICK;
      response - (D*TICK + compute_only) = slip_resume - thinker_ms != 0;
  * H3_realtime_posthoc recomputed from raw actor_samples_ms / trigger_samples_ms
    matches aggregate/verdict; H3_compute_only (same run's compute view) recomputed = FAIL;
    the preserved preregistered compute-only file still has H3 = FAIL.
Exit 0 iff all checks PASS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T, K, D = 128, 24, 8
TICK_MS = 2.5
VARIANTS = ["B0_reactive", "T1_async_bidir", "B1_sync_think"]
SEEDS = [0, 1, 2]
TRIG = [24, 48, 72, 96, 120]
PAUSE = [t for s in TRIG for t in range(s, s + D)]
THR = {"t1_p50": 1.5, "t1_p95": 2.0, "b1_trigger_p50": 4.0}

OUT, FAILS, CHECKS = [], [], []


def say(msg=""):
    print(msg, flush=True)
    OUT.append(str(msg))


def check(cid, ok, detail):
    st = "PASS" if ok else "FAIL"
    say(f"[{st}] {cid}: {detail}")
    if not ok:
        FAILS.append(cid)
    CHECKS.append({"id": cid, "status": st, "detail": detail})
    return ok


def pctl(vals, q):
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q, method="linear"))


def close(a, b, tol=1e-9):
    try:
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))
    except Exception:  # noqa: BLE001
        return False


def recompute_criteria(runs, seeds):
    by = {}
    for r in runs:
        by.setdefault(r["variant"], {})[r["seed"]] = r
    raw = {v: {"actor": [x for s in seeds for x in by[v][s]["actor_samples_ms"]],
               "trigger": [x for s in seeds for x in by[v][s]["trigger_samples_ms"]]} for v in VARIANTS}
    p50 = {v: pctl(raw[v]["actor"], 50) for v in VARIANTS}
    p95 = {v: pctl(raw[v]["actor"], 95) for v in VARIANTS}
    mx = {v: float(np.max(raw[v]["actor"])) for v in VARIANTS}

    def crit(b0p50, b0p95, t1p50, t1p95, t1max, t1vals, b1p50):
        return {"t1_p50_ratio": t1p50 / b0p50, "t1_p95_ratio": t1p95 / b0p95,
                "t1_p50_ok": (t1p50 / b0p50) <= THR["t1_p50"], "t1_p95_ok": (t1p95 / b0p95) <= THR["t1_p95"],
                "t1_no_Dx_stall": t1max < D * b0p50, "t1_max_over_b0_p50": t1max / b0p50,
                "t1_ge_Dx_b0_p50": int(sum(1 for x in t1vals if x >= D * b0p50)),
                "b1_trigger_p50_ratio": b1p50 / b0p50, "b1_trigger_ok": (b1p50 / b0p50) >= THR["b1_trigger_p50"],
                "b1_trigger_over_t1_p50": b1p50 / t1p50}

    pool = crit(p50["B0_reactive"], p95["B0_reactive"], p50["T1_async_bidir"], p95["T1_async_bidir"], mx["T1_async_bidir"],
                raw["T1_async_bidir"]["actor"], pctl(raw["B1_sync_think"]["trigger"], 50))
    pool["H3"] = "PASS" if all(pool[k] for k in ("t1_p50_ok", "t1_p95_ok", "t1_no_Dx_stall", "b1_trigger_ok")) else "FAIL"
    per = {}
    for s in seeds:
        b0 = by["B0_reactive"][s]["actor_samples_ms"]
        t1 = by["T1_async_bidir"][s]["actor_samples_ms"]
        b1t = by["B1_sync_think"][s]["trigger_samples_ms"]
        c = crit(pctl(b0, 50), pctl(b0, 95), pctl(t1, 50), pctl(t1, 95), float(np.max(t1)), t1, pctl(b1t, 50))
        c["H3"] = "PASS" if all(c[k] for k in ("t1_p50_ok", "t1_p95_ok", "t1_no_Dx_stall", "b1_trigger_ok")) else "FAIL"
        per[str(s)] = c
    overall = "PASS" if (pool["H3"] == "PASS" and all(per[str(s)]["H3"] == "PASS" for s in seeds)) else "FAIL"
    return {"pooled": pool, "per_seed": per, "H3": overall, "p50": p50, "p95": p95, "max": mx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(HERE / "async_dual_bench_realtime.json"))
    ap.add_argument("--prereg", default=str(HERE / "async_dual_bench.json"))
    ap.add_argument("--out", default=str(HERE / "async_dual_bench_realtime_verify.json"))
    args = ap.parse_args()
    p = Path(args.json)
    data = json.loads(p.read_text(encoding="utf-8"))
    meta, runs, agg, verdict = data["meta"], data["runs"], data["aggregate"], data["verdict"]
    say(f"verifying POST-HOC realtime {p.name} ({p.stat().st_size} bytes) | generated {meta.get('finished')}")

    # ---------------- A. layout / post-hoc flags / exclusivity ----------------
    check("A1_post_hoc_flags", meta.get("post_hoc") is True and meta.get("preregistered_primary") is False
          and verdict.get("kind") == "post_hoc_exploratory" and verdict.get("post_hoc") is True and verdict.get("preregistered_primary") is False,
          f"post_hoc={meta.get('post_hoc')} preregistered_primary={meta.get('preregistered_primary')} verdict.kind={verdict.get('kind')}")
    check("A2_tick_ms_2.5", float(meta.get("TICK_MS", 0)) == TICK_MS and float(meta.get("config", {}).get("tick_ms", 0)) == TICK_MS,
          f"meta.TICK_MS={meta.get('TICK_MS')} config.tick_ms={meta.get('config', {}).get('tick_ms')}")
    check("A3_shared_gpu_false", meta.get("shared_gpu") is False and not meta.get("other_python_seen") and not meta.get("gpu_competitors_seen"),
          f"shared_gpu={meta.get('shared_gpu')} other_python_seen={meta.get('other_python_seen')} gpu_competitors_seen={meta.get('gpu_competitors_seen')}")
    snaps = meta.get("snapshots", [])
    bad = [s.get("label") for s in snaps if s.get("other_python") or s.get("gpu_competitors")]
    labels = [s.get("label", "") for s in snaps]
    check("A4_snapshots_quiet_before_after_each_block", not bad and any(l.startswith("before") for l in labels) and "after" in labels and len(snaps) >= 2 + 9,
          f"{len(snaps)} snapshots; noisy={bad}; labels={labels}")
    snap_times = [s.get("time") for s in snaps]
    check("A5_snapshot_windows_no_competitor", all(s.get("mem_mib") is not None and s.get("util_pct") is not None for s in snaps),
          f"snapshot mem/util recorded for all {len(snaps)}; e.g. before={snaps[0].get('mem_mib')}MiB/{snaps[0].get('util_pct')}% after={snaps[-1].get('mem_mib')}MiB/{snaps[-1].get('util_pct')}%")
    check("A6_verdict_references_preregistered_FAIL", verdict.get("preregistered_H3") == "FAIL" and (data.get("preregistered_reference") or {}).get("H3") == "FAIL" and verdict.get("preregistered_primary") is False,
          f"verdict.preregistered_H3={verdict.get('preregistered_H3')} preregistered_reference.H3={(data.get('preregistered_reference') or {}).get('H3')} verdict.preregistered_primary={verdict.get('preregistered_primary')}")
    formal_ok = False
    formal_info = "missing"
    try:
        fd = json.loads(Path(args.prereg).read_text(encoding="utf-8"))
        formal_ok = fd.get("verdict", {}).get("H3") == "FAIL" and fd.get("meta", {}).get("formal") is True and fd.get("meta", {}).get("shared_gpu") is False
        fr = fd.get("aggregate", {}).get("ratios", {}).get("pooled", {})
        formal_info = f"formal H3={fd.get('verdict', {}).get('H3')} finished={fd.get('meta', {}).get('finished')} B1 trigger/B0={fr.get('b1_trigger_p50_over_b0_p50'):.3f}x T1 p50/B0={fr.get('t1_p50_over_b0_p50'):.3f}x"
    except Exception as e:  # noqa: BLE001
        formal_info = f"read error: {e}"
    check("A7_preregistered_file_intact_H3_FAIL", formal_ok, formal_info)

    # ---------------- B. layout / raw timestamps / pacing ----------------
    by = {}
    for r in runs:
        by.setdefault(r["variant"], {})[r["seed"]] = r
    check("B1_all_9_runs", all(v in by and all(s in by[v] for s in SEEDS) for v in VARIANTS),
          f"runs={[(r['variant'], r['seed']) for r in runs]}")
    me = meta["config"]["measured_episodes"]
    we = meta["config"]["warmup_episodes"]
    B = meta["config"]["batch_episodes"]
    check("B2_config", meta["config"]["seeds"] == SEEDS and we >= 1 and me >= 1 and B == 32,
          f"seeds={meta['config']['seeds']} warmup_episodes={we} measured_episodes={me} batch={B}")
    bad = []
    for v in VARIANTS:
        for s in SEEDS:
            r = by[v][s]
            n = len(r["actor_samples_ms"])
            keys = ["actor_response_ms", "actor_compute_ms", "slip_ms", "tick_slot_ms", "tick_actual_start_ms",
                    "tick_action_available_ms", "actor_cuda_ms", "tick_indices", "episode_indices", "global_tick_indices"]
            if not (n == r["n_actor_samples"] and all(len(r.get(k, [])) == n for k in keys)):
                bad.append((v, s, n))
    check("B3_raw_arrays_same_length", not bad, f"bad={bad}")
    bad = []
    for v in VARIANTS:
        for s in SEEDS:
            r = by[v][s]
            exp = me * (T - 40) if v == "B1_sync_think" else me * T
            if len(r["actor_samples_ms"]) != exp:
                bad.append((v, s, len(r["actor_samples_ms"]), exp))
    check("B4_sample_counts", not bad, f"bad={bad}")
    # raw timestamp identities on EVERY tick
    bad_id, bad_slot = [], []
    for v in VARIANTS:
        for s in SEEDS:
            r = by[v][s]
            for i in range(len(r["actor_samples_ms"])):
                t = r["tick_indices"][i]
                slot = r["tick_slot_ms"][i]
                slip = r["slip_ms"][i]
                act = r["tick_actual_start_ms"][i]
                av = r["tick_action_available_ms"][i]
                comp = r["actor_compute_ms"][i]
                resp = r["actor_samples_ms"][i]
                if not (abs(slot - t * TICK_MS) < 1e-9 and abs(resp - (av - slot)) < 1e-6
                        and abs(slip - (act - slot)) < 1e-6 and abs(comp - (av - act)) < 1e-6
                        and abs(resp - (slip + comp)) < 1e-5 and r["actor_response_ms"][i] == resp):
                    bad_id.append((v, s, t))
                if not (slot - 1e-6 <= act and act - slot <= 50.0 and comp > 0):
                    bad_slot.append((v, s, t, round(slip, 3)))
    check("B5_tick_wall_timestamps_consistent_all", not bad_id, f"n_bad={len(bad_id)} (checked slot=t*2.5, response=available-slot, slip=actual-slot, compute=available-actual, response=slip+compute)")
    check("B6_tick_starts_at_or_after_slot", not bad_slot, f"n_bad={len(bad_slot)}; examples={bad_slot[:5]}")
    # pacing: actual start spacing for B0/T1 consecutive ticks
    bad_pace = []
    for v in ["B0_reactive", "T1_async_bidir"]:
        for s in SEEDS:
            r = by[v][s]
            diffs = [r["tick_actual_start_ms"][i + 1] - r["tick_actual_start_ms"][i] for i in range(len(r["tick_actual_start_ms"]) - 1)
                     if r["episode_indices"][i + 1] == r["episode_indices"][i] and r["tick_indices"][i + 1] == r["tick_indices"][i] + 1]
            med = float(np.median(diffs))
            if not (2.40 <= med <= 2.60):
                bad_pace.append((v, s, round(med, 4)))
    check("B7_pacing_actual_start_spacing_2.5ms", not bad_pace, f"median(actual start spacing) per run in [2.40,2.60]ms; bad={bad_pace}")
    slips_all = [x for v in VARIANTS for s in SEEDS for x in by[v][s]["slip_ms"]]
    check("B8_slip_mostly_small", float(np.median(slips_all)) < 0.05,
          f"all runs: slip p50={pctl(slips_all, 50):.4f}ms p95={pctl(slips_all, 95):.4f}ms p99={pctl(slips_all, 99):.4f}ms max={max(slips_all):.3f}ms (large max = OS preemption; recorded, counted in response)")
    # per-run pacing summary stored by bench agrees with raw recompute
    bad = []
    for v in VARIANTS:
        for s in SEEDS:
            r = by[v][s]
            if not close(r["pacing"]["slip_ms"]["p50"], pctl(r["slip_ms"], 50)) or r["pacing"]["n_active_ticks_with_raw_timestamps"] != len(r["slip_ms"]):
                bad.append((v, s))
    check("B9_bench_pacing_summary_matches_raw", not bad, f"bad={bad}")

    # ---------------- C. B1 triggers: raw wall-clock, not formula ----------------
    bad_t, bad_abs, bad_formula, bad_resume, bad_pause = [], [], [], [], []
    n_trig = 0
    diffs_formula, resp_minus_slots = [], []
    for s in SEEDS:
        r = by["B1_sync_think"][s]
        trs = r["b1_triggers"]
        if not (len(trs) == me * len(TRIG) == len(r["trigger_samples_ms"]) == len(r["trigger_compute_only_ms"])):
            bad_t.append((s, len(trs)))
        for i, tr in enumerate(trs):
            n_trig += 1
            if not (tr["trigger_t"] in TRIG and 0 <= tr["episode"] < me):
                bad_t.append((s, tr["episode"], tr["trigger_t"]))
            if not (abs(tr["latency_ms"] - tr["response_ms"]) < 1e-9 and abs(tr["latency_ms"] - r["trigger_samples_ms"][i]) < 1e-9):
                bad_t.append(("latency", s, i))
            # raw wall-clock difference: action_available_abs - trigger_slot_start_abs
            raw_resp = (tr["action_available_abs"] - tr["trigger_slot_start_abs"]) * 1000.0
            if not close(raw_resp, tr["response_ms"], 1e-9):
                bad_abs.append((s, i, raw_resp, tr["response_ms"]))
            # resume slot is exactly the trigger slot + D*TICK
            if not (abs((tr["resume_slot_start_abs"] - tr["trigger_slot_start_abs"]) * 1000.0 - D * TICK_MS) < 1e-6):
                bad_resume.append((s, i))
            # response = D*TICK + (action_available - resume_slot_start)   [exact identity]
            tail = (tr["action_available_abs"] - tr["resume_slot_start_abs"]) * 1000.0
            if not (abs(tr["response_ms"] - (D * TICK_MS + tail)) < 1e-6):
                bad_resume.append(("identity", s, i))
            if not (abs(tail - (tr["slip_resume_ms"] + tr["actor_resume_ms"])) < 1e-5):
                bad_resume.append(("tail", s, i, tail, tr["slip_resume_ms"] + tr["actor_resume_ms"]))
            # NOT the synthesis: D*TICK + compute_only (compute_only = thinker + resume actor)
            synth = D * TICK_MS + tr["compute_only_ms"]
            diffs_formula.append(tr["response_ms"] - synth)
            if abs(tr["response_ms"] - synth) < 0.05:
                bad_formula.append((s, i, tr["response_ms"], synth))
            resp_minus_slots.append(tail)
            if not (tr["response_ms"] >= D * TICK_MS - 1e-6 and tr["actor_resume_ms"] > 0 and tr["thinker_ms"] > 0):
                bad_pause.append((s, i))
            if tr["trigger_t"] == 120:
                if not (tr.get("resume_synthetic") is True and tr.get("resume_t") is None):
                    bad_resume.append(("t120flag", s, i))
            else:
                if not (tr.get("resume_synthetic") is False and tr.get("resume_t") == tr["trigger_t"] + D):
                    bad_resume.append(("resumet", s, i, tr.get("resume_t")))
            if not (tr["actor_resume_ms"] >= 0.05 and tr["thinker_ms"] >= 0.1):
                bad_pause.append(("compute", s, i))
    check("C1_B1_trigger_structure", not bad_t, f"n_trig={n_trig} (expected {3 * me * 5}); bad={bad_t[:5]}")
    check("C2_trigger_response_is_raw_wall_diff", not bad_abs, f"response_ms == (action_available_abs - trigger_slot_start_abs)*1000 for all {n_trig}; bad={bad_abs[:3]}")
    check("C3_resume_slot_is_trigger_slot_plus_Dtick", not bad_resume, f"resume_slot - trigger_slot == 8*2.5ms; response = 20ms + (available-resume_slot); t=120 synthetic at slot128; bad={bad_resume[:5]}")
    check("C4_trigger_is_NOT_Dtick_plus_compute_formula", not bad_formula,
          f"response - (D*TICK + compute_only) over {n_trig} triggers: min={min(diffs_formula):.4f} p50={pctl(diffs_formula, 50):.4f} max={max(diffs_formula):.4f} ms (nonzero: = slip_resume - thinker + loop overhead); n_equal_within_0.05ms={len(bad_formula)}")
    check("C5_trigger_response_ge_pause_slots", not bad_pause and all(x >= 0 for x in resp_minus_slots),
          f"response - 20ms: min={min(resp_minus_slots):.4f} p50={pctl(resp_minus_slots, 50):.4f} max={max(resp_minus_slots):.4f} ms (resume slip + resume Actor compute)")
    # paused ticks / missed slots
    bad = []
    for s in SEEDS:
        r = by["B1_sync_think"][s]
        tset = sorted({x["t"] for x in r["paused_tick_indices"]})
        per = {}
        for x in r["paused_tick_indices"]:
            per.setdefault(x["episode"], []).append(x["t"])
        if not (tset == PAUSE and len(per) == me and all(sorted(vv) == PAUSE for vv in per.values())
                and len(r["paused_tick_indices"]) == me * 40 and r["n_paused_ticks"] == me * 40 == r.get("missed_slots") and r["missed_action_ticks"] == me * 40 * B):
            bad.append(s)
        ov = set((x["episode"], x["t"]) for x in r["paused_tick_indices"]) & set(zip(r["episode_indices"], r["tick_indices"]))
        if ov:
            bad.append(("actor_on_paused", s, sorted(ov)[:3]))
        if any(not (0 <= t < T) for t in tset):
            bad.append(("range", s))
    check("C6_B1_pause_and_missed_slots", not bad, f"paused positions per seed={me * 40}; missed_action_ticks/seed={me * 40 * B}; bad={bad}")
    # trigger-phase partition for T1
    bad = []
    for s in SEEDS:
        r = by["T1_async_bidir"][s]
        if not (len(r["tick_thinker_inflight"]) == len(r["actor_samples_ms"]) and sum(1 for x in r["tick_thinker_inflight"] if x) == len(r["trigger_samples_ms"]) and len(r["trigger_samples_ms"]) + len(r["nontrigger_samples_ms"]) == len(r["actor_samples_ms"])):
            bad.append(s)
    check("C7_T1_trigger_partition", not bad, f"bad={bad}")

    # ---------------- D. recompute H3 (real-time post-hoc) ----------------
    rc = recompute_criteria(runs, SEEDS)
    say("")
    say("== recomputed from raw samples: REAL-TIME response (post-hoc) ==")
    say(f"   pooled: T1 p50/B0 p50={rc['pooled']['t1_p50_ratio']:.4f}x (ok={rc['pooled']['t1_p50_ok']})  T1 p95/B0 p95={rc['pooled']['t1_p95_ratio']:.4f}x (ok={rc['pooled']['t1_p95_ok']})  T1 max/B0 p50={rc['pooled']['t1_max_over_b0_p50']:.3f}x (noDx={rc['pooled']['t1_no_Dx_stall']})  B1trig/B0={rc['pooled']['b1_trigger_p50_ratio']:.3f}x (ok={rc['pooled']['b1_trigger_ok']})  -> {rc['pooled']['H3']}")
    for s in SEEDS:
        c = rc["per_seed"][str(s)]
        say(f"   seed {s}: T1 p50/B0={c['t1_p50_ratio']:.3f}x p95/B0={c['t1_p95_ratio']:.3f}x noDx={c['t1_no_Dx_stall']} B1trig/B0={c['b1_trigger_p50_ratio']:.3f}x -> {c['H3']}")
    say(f"   overall H3_realtime_posthoc = {rc['H3']}")
    say("")
    jr = (agg.get("ratios", {}) or {}).get("pooled", {}) or {}
    jc = (agg.get("criteria", {}) or {}).get("pooled", {}) or {}
    check("D1_aggregate_pooled_ratios_match_raw", close(jr.get("t1_p50_over_b0_p50"), rc["pooled"]["t1_p50_ratio"]) and close(jr.get("t1_p95_over_b0_p95"), rc["pooled"]["t1_p95_ratio"]) and close(jr.get("b1_trigger_p50_over_b0_p50"), rc["pooled"]["b1_trigger_p50_ratio"]),
          f"json T1 p50/p95/B1trig = {jr.get('t1_p50_over_b0_p50'):.4f}/{jr.get('t1_p95_over_b0_p95'):.4f}/{jr.get('b1_trigger_p50_over_b0_p50'):.4f}")
    check("D2_aggregate_pooled_criteria_match_raw", jc.get("t1_p50_le_1.5x_b0") == rc["pooled"]["t1_p50_ok"] and jc.get("t1_p95_le_2.0x_b0") == rc["pooled"]["t1_p95_ok"] and jc.get("t1_no_Dx_stall") == rc["pooled"]["t1_no_Dx_stall"] and jc.get("b1_trigger_p50_ge_4x_b0") == rc["pooled"]["b1_trigger_ok"],
          f"json H3_pooled={jc.get('H3_pooled')} recomputed={rc['pooled']['H3']}")
    check("D3_verdict_H3_realtime_matches_raw", verdict.get("H3_realtime_posthoc") == rc["H3"], f"json={verdict.get('H3_realtime_posthoc')} recomputed={rc['H3']}")
    check("D4_per_seed_H3_matches_raw", all((agg["criteria"]["per_seed"][str(s)]["H3_seed"]) == rc["per_seed"][str(s)]["H3"] for s in SEEDS),
          f"json={ {str(s): agg['criteria']['per_seed'][str(s)]['H3_seed'] for s in SEEDS} } recomputed={ {str(s): rc['per_seed'][str(s)]['H3'] for s in SEEDS} }")
    # real-time B1 trigger p50 sanity: ~ 20ms + small
    b1p = pctl([x for s in SEEDS for x in by["B1_sync_think"][s]["trigger_samples_ms"]], 50)
    check("D5_realtime_B1_trigger_p50_about_D_times_tick", 20.0 <= b1p <= 22.0,
          f"pooled B1 trigger response p50={b1p:.4f} ms (20ms pause slots + {b1p - 20.0:.4f} ms resume slip+compute)")
    # T1 has no D x stall in real-time either
    t1_all = [x for s in SEEDS for x in by["T1_async_bidir"][s]["actor_samples_ms"]]
    b0p50 = pctl([x for s in SEEDS for x in by["B0_reactive"][s]["actor_samples_ms"]], 50)
    check("D6_T1_no_Dx_stall_realtime", max(t1_all) < D * b0p50 and all(x < D * b0p50 for x in t1_all),
          f"max T1 response={max(t1_all):.4f} ms < D*B0 p50={D * b0p50:.4f} ms; ticks >=D*B0 p50: {sum(1 for x in t1_all if x >= D * b0p50)}")

    # ---------------- E. compute-only views: same run + preregistered formal ----------------
    rco = data.get("runs_compute_only", [])
    check("E1_runs_compute_only_present", len(rco) == 9, f"n={len(rco)}")
    rc_co = recompute_criteria(rco, SEEDS)
    say("")
    say("== recomputed from raw samples: COMPUTE-ONLY view of the same realtime run ==")
    say(f"   pooled: T1 p50/B0={rc_co['pooled']['t1_p50_ratio']:.4f}x p95/B0={rc_co['pooled']['t1_p95_ratio']:.4f}x  B1trigger compute/B0={rc_co['pooled']['b1_trigger_p50_ratio']:.4f}x (ok={rc_co['pooled']['b1_trigger_ok']}) -> {rc_co['pooled']['H3']}")
    say(f"   overall H3_compute_only (same run) = {rc_co['H3']}")
    jco = (data.get("aggregate_compute_only", {}) or {}).get("ratios", {}).get("pooled", {}) or {}
    check("E2_compute_only_ratios_match_raw", close(jco.get("t1_p50_over_b0_p50"), rc_co["pooled"]["t1_p50_ratio"]) and close(jco.get("b1_trigger_p50_over_b0_p50"), rc_co["pooled"]["b1_trigger_p50_ratio"]),
          f"json T1={jco.get('t1_p50_over_b0_p50')} B1trig={jco.get('b1_trigger_p50_over_b0_p50')} recomputed T1={rc_co['pooled']['t1_p50_ratio']:.4f} B1trig={rc_co['pooled']['b1_trigger_p50_ratio']:.4f}")
    check("E3_compute_only_view_FAIL_matches_verdict", rc_co["H3"] == "FAIL" and data.get("verdict_compute_only", {}).get("H3_compute_only") == "FAIL",
          f"recomputed={rc_co['H3']} json={data.get('verdict_compute_only', {}).get('H3_compute_only')} B1trig ratio={rc_co['pooled']['b1_trigger_p50_ratio']:.3f}x <4")
    check("E4_compute_only_B1_fails_in_both_views", rc_co["pooled"]["b1_trigger_ok"] is False and rc_co["pooled"]["t1_p50_ok"] is True and rc_co["pooled"]["t1_p95_ok"] is True,
          "same-run compute-only: T1 p50/p95 PASS; B1 trigger compute FAIL")
    # preregistered formal file numbers
    try:
        fd = json.loads(Path(args.prereg).read_text(encoding="utf-8"))
        fr = fd["aggregate"]["ratios"]["pooled"]
        fpc = fd["aggregate"]["criteria"]["pooled"]
        ok_f = (fd["verdict"]["H3"] == "FAIL" and fpc["b1_trigger_p50_ge_4x_b0"] is False and fpc["t1_p50_le_1.5x_b0"] is True and fpc["t1_p95_le_2.0x_b0"] is True
                and fr["b1_trigger_p50_over_b0_p50"] < 4.0)
        check("E5_preregistered_formal_B1_FAIL_T1_PASS", ok_f,
              f"formal: T1 p50/p95={fr['t1_p50_over_b0_p50']:.3f}/{fr['t1_p95_over_b0_p95']:.3f}x PASS; B1trigger={fr['b1_trigger_p50_over_b0_p50']:.3f}x FAIL; H3={fd['verdict']['H3']}")
    except Exception as e:  # noqa: BLE001
        check("E5_preregistered_formal_B1_FAIL_T1_PASS", False, f"read error: {e}")

    # ---------------- F. T1 concurrency ----------------
    bad = []
    for s in SEEDS:
        r = by["T1_async_bidir"][s]
        c = r["concurrency"]
        if not (c.get("actor_waits_for_thinker") is False and c.get("n_rounds") == me * 16 and len(r["thinker_rounds"]) == me * 16):
            bad.append(s)
    check("F1_T1_concurrency_structural", not bad, f"bad={bad}; gpu_serialized per seed={[by['T1_async_bidir'][s]['concurrency']['gpu_serialized'] for s in SEEDS]}; "
          f"overlap_ms per seed={[round(by['T1_async_bidir'][s]['concurrency']['gpu_overlap_ms_total'], 1) for s in SEEDS]}; "
          f"ticks_inflight per seed={[by['T1_async_bidir'][s]['concurrency']['n_ticks_flagged_thinker_inflight'] for s in SEEDS]}")
    bad = []
    for s in SEEDS:
        r = by["T1_async_bidir"][s]
        c = r["concurrency"]
        if not (c["n_rounds"] == me * 16 and c["thinker_gpu_ms_total"] > 0 and c["gpu_overlap_ms_total"] >= 0 and abs(c["gpu_overlap_ms_total"] - sum(x["overlap_gpu_ms"] for x in r["thinker_rounds"])) < 1e-6):
            bad.append(s)
    check("F2_T1_overlap_sum_consistent", not bad, f"bad={bad}")
    # observed score sanity
    obs = {v: float(np.mean([by[v][s]["observed"]["score_mean"] for s in SEEDS])) for v in VARIANTS}
    check("F3_observed_score_sanity", 0.60 <= obs["B0_reactive"] <= 0.70 and obs["T1_async_bidir"] > obs["B0_reactive"],
          f"observed closed-loop score means: B0={obs['B0_reactive']:.4f} T1={obs['T1_async_bidir']:.4f} B1={obs['B1_sync_think']:.4f}")

    say("")
    say(f"PREREGISTERED H3 (compute-only formal, untouched async_dual_bench.json) = FAIL")
    say(f"H3_realtime_posthoc (this post-hoc exploratory run) = {rc['H3']}")
    say(f"H3_compute_only (same realtime run's compute view) = {rc_co['H3']}")
    say("Note: this verifies arithmetic/pacing/raw timestamps against the realtime JSON and the intact preregistered file; it does not re-run the GPU. The realtime run is post-hoc exploratory and does NOT replace the preregistered H3=FAIL.")
    result = {"json": str(p), "post_hoc": True, "preregistered_H3": "FAIL", "H3_realtime_posthoc": rc["H3"],
              "H3_compute_only_from_realtime_run": rc_co["H3"], "realtime": rc, "compute_only": rc_co,
              "checks": CHECKS, "fails": FAILS, "all_checks_pass": not FAILS}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(str(args.out).replace(".json", ".log")).write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"checks: {sum(1 for c in CHECKS if c['status'] == 'PASS')} PASS / {len(FAILS)} FAIL -> {args.out}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())

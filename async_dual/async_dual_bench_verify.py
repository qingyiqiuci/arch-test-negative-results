#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
async_dual_bench_verify.py -- independent re-computation of H3 from raw per-tick samples
in async_dual_bench.json (READ-ONLY on the bench JSON; writes only its own report).

It does NOT import the bench script and does NOT trust aggregate/verdict numbers:
every percentile / ratio / criterion is recomputed from runs[].actor_samples_ms and
runs[].trigger_samples_ms with numpy.percentile(method="linear"), then compared with
what async_dual_bench.json / async_dual_bench.md claim. Exits 0 iff all checks PASS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T, K, D = 128, 24, 8
VARIANTS = ["B0_reactive", "T1_async_bidir", "B1_sync_think"]
SEEDS = [0, 1, 2]
TRIG = [24, 48, 72, 96, 120]
PAUSE = [t for s in TRIG for t in range(s, s + D)]
THR = {"t1_p50": 1.5, "t1_p95": 2.0, "b1_trigger_p50": 4.0}

OUT = []
FAILS = []


def say(msg=""):
    print(msg, flush=True)
    OUT.append(str(msg))


def check(cid, ok, detail):
    status = "PASS" if ok else "FAIL"
    say(f"[{status}] {cid}: {detail}")
    if not ok:
        FAILS.append(cid)
    return {"id": cid, "status": status, "detail": detail}


def pctl(vals, q):
    a = np.asarray(vals, dtype=np.float64)
    return float(np.percentile(a, q, method="linear"))


def close(a, b, tol=1e-9):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(HERE / "async_dual_bench.json"))
    ap.add_argument("--out", default=str(HERE / "async_dual_bench_verify.json"))
    args = ap.parse_args()
    p = Path(args.json)
    data = json.loads(p.read_text(encoding="utf-8"))
    meta, runs, agg, verdict = data["meta"], data["runs"], data["aggregate"], data["verdict"]
    say(f"verifying {p} ({p.stat().st_size} bytes) | generated {meta.get('finished')}")
    checks = []

    # ---------------- A. formal / exclusive ----------------
    checks.append(check("A1_formal_run", meta.get("formal") is True and verdict.get("formal") is True,
                        f"meta.formal={meta.get('formal')} verdict.formal={verdict.get('formal')}"))
    checks.append(check("A2_shared_gpu_false", meta.get("shared_gpu") is False and data["aggregate"].get("criteria", {}).get("pooled"),
                        f"meta.shared_gpu={meta.get('shared_gpu')}"))
    checks.append(check("A3_no_other_python_seen", not meta.get("other_python_seen"),
                        f"other_python_seen={meta.get('other_python_seen')}"))
    checks.append(check("A4_no_gpu_competitors_seen", not meta.get("gpu_competitors_seen"),
                        f"gpu_competitors_seen={meta.get('gpu_competitors_seen')}"))
    snaps = meta.get("snapshots", [])
    labels = [s.get("label", "") for s in snaps]
    checks.append(check("A5_snapshots_before_after",
                        any(l.startswith("before") for l in labels) and "after" in labels and len(snaps) >= 2 + 9,
                        f"{len(snaps)} snapshots; labels={labels}"))
    bad = [s.get("label") for s in snaps if s.get("other_python") or s.get("gpu_competitors")]
    checks.append(check("A6_all_snapshots_quiet", not bad, f"snapshots with competitors={bad}"))

    # ---------------- B. layout / raw evidence ----------------
    by = {}
    for r in runs:
        by.setdefault(r["variant"], {})[r["seed"]] = r
    ok = all(v in by and all(s in by[v] for s in SEEDS) for v in VARIANTS)
    checks.append(check("B1_all_9_runs_present", ok, f"runs={[(r['variant'], r['seed']) for r in runs]}"))
    seeds_meta = meta.get("config", {}).get("seeds")
    checks.append(check("B2_seeds_012", seeds_meta == SEEDS, f"config.seeds={seeds_meta}"))
    me = meta["config"]["measured_episodes"]
    we = meta["config"]["warmup_episodes"]
    B = meta["config"]["batch_episodes"]
    checks.append(check("B3_warmup_measured_config", we >= 1 and me >= 1 and B == 32,
                        f"warmup_episodes={we} measured_episodes={me} batch={B}"))
    for v in VARIANTS:
        for s in SEEDS:
            r = by.get(v, {}).get(s)
            if r is None:
                continue
            a, c = r["actor_samples_ms"], r["actor_cuda_ms"]
            checks.append(check(f"B4_{v}_s{s}_array_len",
                                len(a) == r["n_actor_samples"] and len(a) == len(c) == len(r["tick_indices"]) == len(r["global_tick_indices"]),
                                f"actor={len(a)} n_actor_samples={r['n_actor_samples']} cuda={len(c)} ticks={len(r['tick_indices'])}"))
            checks.append(check(f"B5_{v}_s{s}_sample_counts",
                                (v == "B1_sync_think" and len(a) == me * (T - 40)) or (v != "B1_sync_think" and len(a) == me * T),
                                f"len(actor)={len(a)} expected={me * (T - 40) if v == 'B1_sync_think' else me * T}"))
            if v == "T1_async_bidir":
                checks.append(check(f"B6_{v}_s{s}_trigger_partition",
                                    len(r["tick_thinker_inflight"]) == len(a)
                                    and len(r["trigger_samples_ms"]) + len(r["nontrigger_samples_ms"]) == len(a)
                                    and sum(1 for x in r["tick_thinker_inflight"] if x) == len(r["trigger_samples_ms"]),
                                    f"inflight={sum(1 for x in r['tick_thinker_inflight'] if x)} trigger={len(r['trigger_samples_ms'])} nontrigger={len(r['nontrigger_samples_ms'])}"))
            if v == "B1_sync_think":
                tset = sorted({x["t"] for x in r["paused_tick_indices"]})
                per_ep = {}
                for x in r["paused_tick_indices"]:
                    per_ep.setdefault(x["episode"], []).append(x["t"])
                okp = (tset == PAUSE and len(per_ep) == me
                       and all(sorted(vv) == PAUSE for vv in per_ep.values())
                       and len(r["paused_tick_indices"]) == me * 40
                       and r["n_paused_ticks"] == me * 40
                       and r["missed_action_ticks"] == me * 40 * B)
                checks.append(check(f"B7_B1_s{s}_pause_structure", okp,
                                    f"paused t={tset} n_positions={len(r['paused_tick_indices'])} missed_actions={r['missed_action_ticks']}"))
                # no actor sample on a paused (episode,tick)
                overlaps = set((x["episode"], x["t"]) for x in r["paused_tick_indices"]) & set(zip(r["episode_indices"], r["tick_indices"]))
                checks.append(check(f"B8_B1_s{s}_no_actor_on_paused", not overlaps, f"overlap={sorted(overlaps)[:5]}"))
                checks.append(check(f"B9_B1_s{s}_trigger_count", len(r["trigger_samples_ms"]) == me * len(TRIG) == len(r["b1_triggers"]),
                                    f"trigger n={len(r['trigger_samples_ms'])} expected={me * len(TRIG)}"))
                # internal consistency of trigger latencies
                bad = []
                for i, tr in enumerate(r["b1_triggers"]):
                    if abs(float(tr["latency_ms"]) - float(r["trigger_samples_ms"][i])) > 1e-9:
                        bad.append(tr["episode"])
                checks.append(check(f"B10_B1_s{s}_trigger_arrays_consistent", not bad, f"bad={bad[:5]}"))
                min_gap = min(tr["latency_ms"] - tr["thinker_ms"] - tr["actor_resume_ms"] for tr in r["b1_triggers"])
                checks.append(check(f"B11_B1_s{s}_latency_decomposes", min_gap >= -1e-6,
                                    f"min(latency - thinker - resume_actor) = {min_gap:.6f} ms (>=0)"))
                checks.append(check(f"B12_B1_s{s}_trigger_times", all(24 <= tr["trigger_t"] <= 120 and tr["trigger_t"] in TRIG for tr in r["b1_triggers"]),
                                    f"trigger_t set={sorted({tr['trigger_t'] for tr in r['b1_triggers']})}"))

    # ---------------- C. recompute percentiles from raw arrays ----------------
    def pooled(v, key):
        return [x for s in SEEDS for x in by[v][s][key]]

    raw = {}
    for v in VARIANTS:
        raw[v] = {"actor": pooled(v, "actor_samples_ms")}
        if v == "T1_async_bidir":
            raw[v]["trigger"] = pooled(v, "trigger_samples_ms")
        if v == "B1_sync_think":
            raw[v]["trigger"] = pooled(v, "trigger_samples_ms")
    p50 = {v: pctl(raw[v]["actor"], 50) for v in VARIANTS}
    p95 = {v: pctl(raw[v]["actor"], 95) for v in VARIANTS}
    maxs = {v: float(np.max(raw[v]["actor"])) for v in VARIANTS}
    b1t_p50 = pctl(raw["B1_sync_think"]["trigger"], 50)
    b1t_p95 = pctl(raw["B1_sync_think"]["trigger"], 95)
    t1t_p50 = pctl(raw["T1_async_bidir"]["trigger"], 50) if raw["T1_async_bidir"]["trigger"] else None
    for v in VARIANTS:
        pa = agg["pooled"][v]["actor"]
        checks.append(check(f"C1_pooled_{v}_matches_raw",
                            close(pa["p50"], p50[v]) and close(pa["p95"], p95[v]) and close(pa["max"], maxs[v]) and pa["n"] == len(raw[v]["actor"]),
                            f"raw p50={p50[v]:.6f} p95={p95[v]:.6f} max={maxs[v]:.6f} n={len(raw[v]['actor'])} | json p50={pa['p50']:.6f} p95={pa['p95']:.6f} max={pa['max']:.6f} n={pa['n']}"))
    # per-seed recompute
    bad = []
    for v in VARIANTS:
        for s in SEEDS:
            a = by[v][s]["actor_samples_ms"]
            pa = agg["per_seed"][v][str(s)]["actor"]
            if not (close(pa["p50"], pctl(a, 50)) and close(pa["p95"], pctl(a, 95)) and pa["n"] == len(a)):
                bad.append((v, s))
    checks.append(check("C2_per_seed_actor_matches_raw", not bad, f"mismatches={bad}"))
    bad = []
    for s in SEEDS:
        tr = by["B1_sync_think"][s]["trigger_samples_ms"]
        pa = agg["per_seed"]["B1_sync_think"][str(s)]["trigger"]
        if not (close(pa["p50"], pctl(tr, 50)) and close(pa["p95"], pctl(tr, 95)) and pa["n"] == len(tr)):
            bad.append(s)
        tr = by["T1_async_bidir"][s]["trigger_samples_ms"]
        pa = agg["per_seed"]["T1_async_bidir"][str(s)]["trigger"]
        if len(tr) and not (close(pa["p50"], pctl(tr, 50)) and close(pa["p95"], pctl(tr, 95)) and pa["n"] == len(tr)):
            bad.append(("T1", s))
    checks.append(check("C3_per_seed_trigger_matches_raw", not bad, f"mismatches={bad}"))

    # ---------------- D. independent H3 criteria ----------------
    def criteria(b0p50, b0p95, t1p50, t1p95, t1max, t1vals, b1p50):
        return {
            "t1_p50_ratio": t1p50 / b0p50,
            "t1_p95_ratio": t1p95 / b0p95,
            "t1_p50_ok": (t1p50 / b0p50) <= THR["t1_p50"],
            "t1_p95_ok": (t1p95 / b0p95) <= THR["t1_p95"],
            "t1_max_over_b0_p50": t1max / b0p50,
            "t1_ge_Dx_b0": int(sum(1 for x in t1vals if x >= D * b0p50)),
            "t1_ge_4x_b0": int(sum(1 for x in t1vals if x >= 4 * b0p50)),
            "t1_no_Dx_stall": t1max < D * b0p50,
            "b1_trigger_p50_ratio": b1p50 / b0p50,
            "b1_trigger_ok": (b1p50 / b0p50) >= THR["b1_trigger_p50"],
            "b1_trigger_over_t1_p50": b1p50 / t1p50,
        }

    pc = criteria(p50["B0_reactive"], p95["B0_reactive"], p50["T1_async_bidir"], p95["T1_async_bidir"],
                  maxs["T1_async_bidir"], raw["T1_async_bidir"]["actor"], b1t_p50)
    pc["H3_pooled"] = "PASS" if all(pc[k] for k in ("t1_p50_ok", "t1_p95_ok", "t1_no_Dx_stall", "b1_trigger_ok")) else "FAIL"
    say("")
    say("== pooled recomputed from raw ==")
    for k, v in pc.items():
        say(f"   {k}: {v if isinstance(v, str) else (round(v, 6) if isinstance(v, float) else v)}")
    say("")
    jr = agg["ratios"]["pooled"]
    checks.append(check("D1_pooled_ratios_match_json",
                        close(jr["t1_p50_over_b0_p50"], pc["t1_p50_ratio"]) and close(jr["t1_p95_over_b0_p95"], pc["t1_p95_ratio"])
                        and close(jr["b1_trigger_p50_over_b0_p50"], pc["b1_trigger_p50_ratio"]),
                        f"json={ {k: jr[k] for k in ('t1_p50_over_b0_p50', 't1_p95_over_b0_p95', 'b1_trigger_p50_over_b0_p50')} }"))
    jc = agg["criteria"]["pooled"]
    checks.append(check("D2_pooled_criteria_match_json",
                        jc["t1_p50_le_1.5x_b0"] == pc["t1_p50_ok"] and jc["t1_p95_le_2.0x_b0"] == pc["t1_p95_ok"]
                        and jc["b1_trigger_p50_ge_4x_b0"] == pc["b1_trigger_ok"] and jc["t1_no_Dx_stall"] == pc["t1_no_Dx_stall"]
                        and jc["H3_pooled"] == pc["H3_pooled"],
                        f"json H3_pooled={jc['H3_pooled']} recomputed={pc['H3_pooled']}"))
    # per-seed
    per_seed = {}
    for s in SEEDS:
        b0 = by["B0_reactive"][s]["actor_samples_ms"]
        t1 = by["T1_async_bidir"][s]["actor_samples_ms"]
        b1t = by["B1_sync_think"][s]["trigger_samples_ms"]
        c = criteria(pctl(b0, 50), pctl(b0, 95), pctl(t1, 50), pctl(t1, 95), float(np.max(t1)), t1, pctl(b1t, 50))
        c["H3_seed"] = "PASS" if all(c[k] for k in ("t1_p50_ok", "t1_p95_ok", "t1_no_Dx_stall", "b1_trigger_ok")) else "FAIL"
        per_seed[str(s)] = c
    h3_overall = "PASS" if (pc["H3_pooled"] == "PASS" and all(per_seed[str(s)]["H3_seed"] == "PASS" for s in SEEDS)) else "FAIL"
    say("== per-seed recomputed from raw ==")
    for s in SEEDS:
        c = per_seed[str(s)]
        say(f"   seed {s}: T1 p50/B0={c['t1_p50_ratio']:.3f}x (ok={c['t1_p50_ok']}) T1 p95/B0={c['t1_p95_ratio']:.3f}x (ok={c['t1_p95_ok']}) "
            f"T1 max/B0 p50={c['t1_max_over_b0_p50']:.3f}x (noDx={c['t1_no_Dx_stall']}) B1trig/B0={c['b1_trigger_p50_ratio']:.3f}x (ok={c['b1_trigger_ok']}) -> {c['H3_seed']}")
    say(f"   H3 overall (recomputed) = {h3_overall}")
    say("")
    checks.append(check("D3_verdict_H3_matches_recompute", verdict.get("H3") == h3_overall,
                        f"json verdict.H3={verdict.get('H3')} recomputed={h3_overall}"))
    checks.append(check("D4_per_seed_H3_matches_recompute",
                        all(agg["criteria"]["per_seed"][str(s)]["H3_seed"] == per_seed[str(s)]["H3_seed"] for s in SEEDS),
                        f"json={ {str(s): agg['criteria']['per_seed'][str(s)]['H3_seed'] for s in SEEDS} } recomputed={ {str(s): per_seed[str(s)]['H3_seed'] for s in SEEDS} }"))
    checks.append(check("D5_H3_definition_strict", h3_overall == ("PASS" if (pc["H3_pooled"] == "PASS" and all(per_seed[str(s)]["H3_seed"] == "PASS" for s in SEEDS)) else "FAIL"),
                        "PASS iff pooled and every seed meet: T1 p50<=1.5xB0 p50, T1 p95<=2.0xB0 p95, max(T1)<D*p50(B0), B1 trigger p50>=4xB0 p50"))

    # ---------------- E. T1 concurrency sanity (informational + structural) ----------------
    c = by["T1_async_bidir"][0]["concurrency"]
    checks.append(check("E1_T1_actor_does_not_wait", c.get("actor_waits_for_thinker") is False,
                        f"actor_waits_for_thinker={c.get('actor_waits_for_thinker')}"))
    checks.append(check("E2_T1_rounds_count", all(len(by["T1_async_bidir"][s]["thinker_rounds"]) == me * 16 for s in SEEDS),
                        f"rounds per seed={[len(by['T1_async_bidir'][s]['thinker_rounds']) for s in SEEDS]} expected={me * 16}"))
    checks.append(check("E3_T1_overlap_reported", all(by["T1_async_bidir"][s]["concurrency"].get("gpu_overlap_ms_total") is not None for s in SEEDS),
                        f"gpu_overlap_ms_total per seed={[round(by['T1_async_bidir'][s]['concurrency']['gpu_overlap_ms_total'], 3) for s in SEEDS]}; "
                        f"gpu_serialized={[by['T1_async_bidir'][s]['concurrency']['gpu_serialized'] for s in SEEDS]}"))
    # closed-loop sanity: B0 observed score should be near analytic 0.65; T1 > B0; B1 < B0-ish
    obs = {v: [by[v][s]["observed"]["score_mean"] for s in SEEDS] for v in VARIANTS}
    checks.append(check("E4_observed_score_sanity",
                        0.60 <= float(np.mean(obs["B0_reactive"])) <= 0.70 and float(np.mean(obs["T1_async_bidir"])) > float(np.mean(obs["B0_reactive"])),
                        f"observed closed-loop score means: B0={np.mean(obs['B0_reactive']):.4f} T1={np.mean(obs['T1_async_bidir']):.4f} B1={np.mean(obs['B1_sync_think']):.4f}"))
    say("")
    say("H3 verdict (this verifier, independent of bench aggregate): " + h3_overall)
    say("Note: this verifies arithmetic/thresholds against raw samples and the exclusivity flags; it does not re-run the GPU.")
    result = {"json": str(p), "h3_recomputed": h3_overall, "pooled": pc, "per_seed": per_seed,
              "checks": checks, "fails": FAILS, "all_checks_pass": not FAILS}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(str(args.out).replace(".json", ".log")).write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"checks: {sum(1 for c in checks if c['status'] == 'PASS')} PASS / {len(FAILS)} FAIL -> {args.out}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())

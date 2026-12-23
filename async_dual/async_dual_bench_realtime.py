#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
async_dual_bench_realtime.py -- POST-HOC exploratory real-time tick-slot latency measurement
for `async_dual` (H3 follow-up).  NOT the preregistered primary evidence.

Preregistered H3 evidence (compute-only, free-running, 21:16 run) lives UNTOUCHED in
  async_dual_bench.json / .md / .log / async_dual_bench_verify.*  -> H3 = FAIL
  (T1 p50/p95 vs B0 PASS; B1 trigger compute-only 0.674 ms vs B0 0.971 ms = 0.69x < 4x FAIL).

This script answers a post-hoc question (lead/auditor, 21:20): if the world ticks on a real
clock with a fixed slot TICK_MS = 2.5 ms, what is the response latency measured from the
tick's scheduled slot start to the moment the action is observable?
  * B0_reactive / T1_async_bidir / B1 normal ticks: response = action_available - slot_start
    (= slip + compute wall); measured with perf_counter busy-wait alignment.
  * B1 trigger: response = action_available at the resume tick (slot t+D) - slot_start(t)
    = D*TICK_MS pause slots + resume-slot slip + resume compute; the Thinker round computes
    inside the pause slots.  Measured from real wall timestamps (NOT a formula).
  * Every tick and every trigger keeps raw wall timestamps / samples, so pacing, slips and
    percentiles can be independently recomputed.
The script only reads async_dual.py + checkpoints and writes:
  async_dual_bench_realtime.json / .md / .log
It never modifies async_dual_bench.json/.md/.log, checkpoints, runs or models.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import async_dual_bench as ab  # reuse: snapshot/exclusivity, stats, aggregate, ActorTimer, ThinkerWorker, helpers
import async_dual as ad

TICK_MS_DEFAULT = 2.5
LEAD_MS = 0.2  # small lead before the first slot of an episode so t=0 can start on time


def wait_until(t_target):
    """Busy-wait on perf_counter until t_target (seconds). Returns actual perf_counter time."""
    while True:
        now = time.perf_counter()
        if now >= t_target:
            return now


def _new_res(variant, seed, ckpt, cfg):
    return {
        "seed": seed, "variant": variant, "ckpt": ckpt,
        "batch_episodes": cfg["batch"], "ticks_per_episode": cfg["T"], "D": cfg["D"], "K": cfg["K"],
        "tick_ms": cfg["tick_ms"],
        "warmup_episodes": cfg["warmup_episodes"], "measured_episodes": cfg["measured_episodes"],
        "n_warmup_ticks": cfg["warmup_episodes"] * cfg["T"],
        "n_measured_ticks": cfg["measured_episodes"] * cfg["T"],
        "n_actor_samples": 0,
        # ---- primary (real-time response) raw samples, ms, full precision ----
        "actor_samples_ms": [],        # = response: action_available - scheduled slot_start (= slip + compute)
        "actor_response_ms": [],       # explicit alias of actor_samples_ms
        "actor_compute_ms": [],        # compute wall: action_available - actual tick start (excludes waiting/slip)
        "slip_ms": [],                 # actual tick start - scheduled slot_start
        "tick_slot_ms": [],            # scheduled slot offset from episode origin (= t * tick_ms)
        "tick_actual_start_ms": [],    # perf_counter(actual start) - origin, ms
        "tick_action_available_ms": [],# perf_counter(action observable) - origin, ms
        "tick_total_ms": [],           # slot_start -> end of tick bookkeeping
        "actor_cuda_ms": [],           # CUDA-event elapsed of Actor kernels (+argmax), Actor stream only
        "gpu_start_ms": [], "gpu_end_ms": [],
        "tick_indices": [], "episode_indices": [], "global_tick_indices": [],
        "episode_origins_abs": [],     # perf_counter() at each measured episode's origin (raw clock, s)
        # T1 trigger phase (ticks with a Thinker round in flight at tick start)
        "tick_thinker_inflight": [], "guidance_versions": [],
        "trigger_samples_ms": [], "trigger_tick_indices": [], "nontrigger_samples_ms": [],
        "trigger_compute_only_ms": [], "nontrigger_compute_ms": [],
        # B1 pause / trigger
        "paused_tick_indices": [], "n_paused_ticks": 0, "missed_action_ticks": 0, "missed_slots": 0,
        "b1_triggers": [], "trigger_compute_only_ms": [],
        "thinker_rounds": [], "concurrency": {}, "guidance_age_blocks_hist": {}, "observed": {},
        "pacing": {}, "run_wall_seconds": None,
    }


def _rt_record(res, t, ep, m, origin, slot_host, tick_ms):
    """Append one measured Actor tick's raw real-time timestamps/samples."""
    resp = (m["host_end"] - slot_host) * 1000.0
    slip = (m["host_start"] - slot_host) * 1000.0
    comp = float(m["wall_ms"])
    res["actor_samples_ms"].append(resp)
    res["actor_response_ms"].append(resp)
    res["actor_compute_ms"].append(comp)
    res["slip_ms"].append(slip)
    res["tick_slot_ms"].append(t * tick_ms)
    res["tick_actual_start_ms"].append((m["host_start"] - origin) * 1000.0)
    res["tick_action_available_ms"].append((m["host_end"] - origin) * 1000.0)
    res["actor_cuda_ms"].append(float(m["cuda_ms"]))
    res["tick_indices"].append(t)
    res["episode_indices"].append(ep)
    res["global_tick_indices"].append(ep * res["ticks_per_episode"] + t)
    res["gpu_start_ms"].append(float(m["gpu_start_ms"]))
    res["gpu_end_ms"].append(float(m["gpu_end_ms"]))
    return resp, slip, comp


def _pacing(res, tick_ms):
    slips = res.get("slip_ms", [])
    starts = res.get("tick_actual_start_ms", [])
    slots = res.get("tick_slot_ms", [])
    d = [a - b for a, b in zip(starts, slots)]
    comp = res.get("actor_compute_ms", [])
    res["pacing"] = {
        "tick_ms": tick_ms,
        "n_active_ticks_with_raw_timestamps": len(slips),
        "slip_ms": ab.summarize(slips),
        "actual_start_minus_slot_ms_summary": ab.summarize(d),
        "n_slips_gt_0.1ms": int(sum(1 for x in slips if x > 0.1)),
        "n_slips_gt_0.5ms": int(sum(1 for x in slips if x > 0.5)),
        "n_slips_gt_1.0ms": int(sum(1 for x in slips if x > 1.0)),
        "compute_ms": ab.summarize(comp),
        "n_compute_gt_tick_ms": int(sum(1 for x in comp if x > tick_ms)),
    }


def _summarize_rt_runtime(runs, seeds):
    by = ab._runs_by(runs)
    out = {"per_seed": {}, "pooled": {}, "notes": ""}
    for s in seeds:
        r = by.get("T1_async_bidir", {}).get(s)
        if not r:
            continue
        c = r.get("concurrency", {})
        out["per_seed"][str(s)] = {k: c.get(k) for k in [
            "n_rounds", "thinker_wall_ms_total", "thinker_gpu_ms_total", "actor_gpu_ms_total",
            "gpu_overlap_ms_total", "n_rounds_with_gpu_overlap", "n_ticks_flagged_thinker_inflight",
            "actor_ticks_started_while_thinker_in_flight", "actor_ticks_completed_while_thinker_in_flight",
            "mean_round_wall_ms", "mean_round_gpu_ms", "mean_actor_ticks_started_during_round",
            "frac_actor_ticks_flagged_inflight", "overlap_ratio_of_thinker_gpu", "gpu_serialized"]}
        out["per_seed"][str(s)]["n_measured_actor_ticks"] = r.get("n_actor_samples")
    recs = [by.get("T1_async_bidir", {}).get(s) for s in seeds if by.get("T1_async_bidir", {}).get(s)]
    if recs:
        cs = [r["concurrency"] for r in recs]
        tot = {k: float(sum(float(c.get(k) or 0) for c in cs)) for k in [
            "n_rounds", "thinker_wall_ms_total", "thinker_gpu_ms_total", "actor_gpu_ms_total",
            "gpu_overlap_ms_total", "n_rounds_with_gpu_overlap", "n_ticks_flagged_thinker_inflight",
            "actor_ticks_started_while_thinker_in_flight", "actor_ticks_completed_while_thinker_in_flight"]}
        nt = float(sum(r.get("n_actor_samples", 0) for r in recs))
        p = dict(tot)
        p["n_measured_actor_ticks"] = int(nt)
        p["mean_round_wall_ms"] = ab._ratio(tot["thinker_wall_ms_total"], tot["n_rounds"])
        p["mean_round_gpu_ms"] = ab._ratio(tot["thinker_gpu_ms_total"], tot["n_rounds"])
        p["mean_actor_ticks_started_during_round"] = ab._ratio(tot["actor_ticks_started_while_thinker_in_flight"], tot["n_rounds"])
        p["mean_actor_ticks_completed_during_round"] = ab._ratio(tot["actor_ticks_completed_while_thinker_in_flight"], tot["n_rounds"])
        p["overlap_ratio_of_thinker_gpu"] = ab._ratio(tot["gpu_overlap_ms_total"], tot["thinker_gpu_ms_total"])
        p["frac_actor_ticks_flagged_inflight"] = ab._ratio(tot["n_ticks_flagged_thinker_inflight"], nt)
        p["gpu_serialized"] = bool(tot["thinker_gpu_ms_total"] > 0 and (tot["gpu_overlap_ms_total"] / tot["thinker_gpu_ms_total"]) < 0.10)
        out["pooled"] = p
    out["actor_waits_for_thinker"] = False
    out["summary"] = ("独立 Python 线程（ThinkerWorker）+ 独立非阻塞 CUDA stream；每 block 末把 D 条消息窗口入队；"
                      "Actor 默认流每 tick 前向，不 join/不等 Thinker/不对 Thinker 输出 .item()；仅测量边界在 Actor end event 上同步。")
    return out


# --------------------------------------------------------------------------- B0 (real-time)
@torch.no_grad()
def run_b0_rt(model, env_warm, env_meas, res, cfg):
    B, T, tick = cfg["batch"], cfg["T"], cfg["tick_ms"]
    timer = ab.ActorTimer()
    for _ in range(cfg["warmup_episodes"]):
        g, f, y = env_warm["g"], env_warm["f"], env_warm["y"]
        origin = time.perf_counter() + LEAD_MS / 1000.0
        for t in range(T):
            wait_until(origin + t * tick / 1000.0)
            timer.timed(lambda t=t: ab._actor_step(model, f[:, t], y[:, t], None))
    torch.cuda.synchronize()
    g, f, y = env_meas["g"], env_meas["f"], env_meas["y"]
    dev = g.device
    rew = torch.zeros(B, device=dev)
    fast_ok = torch.zeros(B, device=dev)
    slow_ok = torch.zeros(B, device=dev)
    both_ok = torch.zeros(B, device=dev)
    for ep in range(cfg["measured_episodes"]):
        origin = time.perf_counter() + LEAD_MS / 1000.0
        res["episode_origins_abs"].append(origin)
        for t in range(T):
            slot_host = origin + t * tick / 1000.0
            wait_until(slot_host)
            (fast, slow, af, as_), m = timer.timed(lambda t=t: ab._actor_step(model, f[:, t], y[:, t], None))
            g_t, f_t = g[:, t], f[:, t]
            rf = (af == f_t).to(torch.float32)
            rs = (as_ == g_t).to(torch.float32)
            ab._accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs)
            tt1 = time.perf_counter()
            resp, slip, comp = _rt_record(res, t, ep, m, origin, slot_host, tick)
            res["tick_total_ms"].append((tt1 - slot_host) * 1000.0)
    res["n_actor_samples"] = len(res["actor_samples_ms"])
    res["nontrigger_samples_ms"] = list(res["actor_samples_ms"])
    res["nontrigger_compute_ms"] = list(res["actor_compute_ms"])
    ab._finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, 0)
    _pacing(res, tick)


# --------------------------------------------------------------------------- T1 (real-time)
@torch.no_grad()
def run_t1_rt(model, env_warm, env_meas, res, cfg, log=ab.log):
    B, T, D, tick = cfg["batch"], cfg["T"], cfg["D"], cfg["tick_ms"]
    timer = ab.ActorTimer()
    worker = ab.ThinkerWorker(model, timer.ev_ref)
    worker.start()
    round_counter = [0]

    def one_episode(env, ep, record):
        g, f, y = env["g"], env["f"], env["y"]
        worker.drain()
        worker.reset_state()
        torch.cuda.synchronize()
        origin = time.perf_counter() + LEAD_MS / 1000.0
        if record:
            res["episode_origins_abs"].append(origin)
        msgs = []
        timings = []
        rew = torch.zeros(B, device=g.device)
        fast_ok = torch.zeros(B, device=g.device)
        slow_ok = torch.zeros(B, device=g.device)
        both_ok = torch.zeros(B, device=g.device)
        for t in range(T):
            slot_host = origin + t * tick / 1000.0
            wait_until(slot_host)
            inflight = bool(worker.pending_count > 0)
            guidance, gver = worker.get_guidance()
            (fast, slow, af, as_), m = timer.timed(
                lambda t=t, guidance=guidance: ab._actor_step(model, f[:, t], y[:, t], guidance))
            g_t, f_t, y_t = g[:, t], f[:, t], y[:, t]
            rf = (af == f_t).to(torch.float32)
            rs = (as_ == g_t).to(torch.float32)
            msg = model.make_message(y_t, slow.detach(), g_t)
            msgs.append(msg)
            if (t + 1) % D == 0:
                win = torch.stack(msgs[-D:], dim=1)
                ev_win = torch.cuda.Event()
                ev_win.record(timer.actor_stream)
                rid = round_counter[0]
                round_counter[0] += 1
                worker.enqueue(win, {"round": rid, "launch_episode": ep, "launch_t": t,
                                     "block": t // D, "tick_logical": ep * T + t if ep >= 0 else None,
                                     "inflight_at_launch": inflight}, ev_win)
            tt1 = time.perf_counter()
            if record:
                ab._accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs)
                resp = (m["host_end"] - slot_host) * 1000.0
                timings.append({"ep": ep, "t": t, "inflight": inflight, "gver": gver,
                                "slot_ms": t * tick, "origin": origin, "slot_host": slot_host,
                                "host_start": m["host_start"], "host_end": m["host_end"],
                                "actor_ms": resp, "compute_ms": float(m["wall_ms"]),
                                "cuda_ms": float(m["cuda_ms"]),
                                "gpu_start_ms": float(m["gpu_start_ms"]), "gpu_end_ms": float(m["gpu_end_ms"]),
                                "tick_total_ms": (tt1 - slot_host) * 1000.0})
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

    tick_by_logical = {}
    for d in all_timings:
        origin, slot_host = d["origin"], d["slot_host"]
        resp = d["actor_ms"]
        slip = (d["host_start"] - slot_host) * 1000.0
        comp = d["compute_ms"]
        res["actor_samples_ms"].append(resp)
        res["actor_response_ms"].append(resp)
        res["actor_compute_ms"].append(comp)
        res["slip_ms"].append(slip)
        res["tick_slot_ms"].append(d["slot_ms"])
        res["tick_actual_start_ms"].append((d["host_start"] - origin) * 1000.0)
        res["tick_action_available_ms"].append((d["host_end"] - origin) * 1000.0)
        res["tick_total_ms"].append(d["tick_total_ms"])
        res["actor_cuda_ms"].append(d["cuda_ms"])
        res["tick_indices"].append(d["t"])
        res["episode_indices"].append(d["ep"])
        res["global_tick_indices"].append(d["ep"] * T + d["t"])
        res["gpu_start_ms"].append(d["gpu_start_ms"])
        res["gpu_end_ms"].append(d["gpu_end_ms"])
        res["tick_thinker_inflight"].append(bool(d["inflight"]))
        res["guidance_versions"].append(int(d["gver"]))
        tick_by_logical[d["ep"] * T + d["t"]] = d
        if d["inflight"]:
            res["trigger_samples_ms"].append(resp)
            res["trigger_tick_indices"].append(d["ep"] * T + d["t"])
            res["trigger_compute_only_ms"].append(comp)
        else:
            res["nontrigger_samples_ms"].append(resp)
            res["nontrigger_compute_ms"].append(comp)
    res["n_actor_samples"] = len(res["actor_samples_ms"])
    ab._finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, 0)
    _pacing(res, tick)

    hist = {}
    for d in all_timings:
        if d["gver"] == 0:
            k = "noguide(block0)"
        else:
            src_block = (d["gver"] - 1) % (T // D)
            k = str(d["t"] // D - src_block)
        hist[k] = hist.get(k, 0) + 1
    res["guidance_age_blocks_hist"] = hist

    # Thinker/Actor GPU-interval overlap (same definition as compute-only bench)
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
    res["concurrency"] = {
        "realization": "dedicated Python thread (ThinkerWorker, daemon) + dedicated non-blocking CUDA stream; "
                       "Thinker round per D=8-tick block enqueued at block end; belief published to mailbox after "
                       "worker's own stream completes; Actor on default stream, never waits for Thinker",
        "actor_waits_for_thinker": False,
        "actor_path_sync": "no join(), no .item()/cpu() on Thinker outputs, no event wait on Thinker stream; the only "
                           "synchronize in an Actor tick is the Actor end-event sync used to observe action-ready time",
        "n_rounds": len(rounds_out),
        "thinker_wall_ms_total": thinker_wall_total,
        "thinker_gpu_ms_total": thinker_gpu_total,
        "actor_gpu_ms_total": actor_gpu_total,
        "gpu_overlap_ms_total": float(total_overlap),
        "overlap_ratio_of_thinker_gpu": ab._ratio(total_overlap, thinker_gpu_total),
        "overlap_ratio_of_actor_gpu": ab._ratio(total_overlap, actor_gpu_total),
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


# --------------------------------------------------------------------------- B1 (real-time)
@torch.no_grad()
def run_b1_rt(model, env_warm, env_meas, res, cfg, log=ab.log):
    B, T, D, K, tick = cfg["batch"], cfg["T"], cfg["D"], cfg["K"], cfg["tick_ms"]
    timer = ab.ActorTimer()
    pause_set = set(ad.B1_PAUSE_TICKS)
    triggers = [t for t in sorted(pause_set) if t % K == 0]
    ev_ts = torch.cuda.Event(enable_timing=True)
    ev_te = torch.cuda.Event(enable_timing=True)

    def one_episode(env, ep, record):
        g, f, y = env["g"], env["f"], env["y"]
        history = None
        state_k = None
        guidance = None
        gver = 0
        origin = time.perf_counter() + LEAD_MS / 1000.0
        if record:
            res["episode_origins_abs"].append(origin)
        timings = []
        trigs = []
        paused = []
        rew = torch.zeros(B, device=g.device)
        fast_ok = torch.zeros(B, device=g.device)
        slow_ok = torch.zeros(B, device=g.device)
        both_ok = torch.zeros(B, device=g.device)
        cur_trig = None
        for t in range(T):
            slot_host = origin + t * tick / 1000.0
            actual = wait_until(slot_host)
            if t in pause_set:
                if t in triggers:
                    cur_trig = {"episode": ep, "trigger_t": t, "trigger_slot_ms": t * tick,
                                "trigger_slot_start_abs": slot_host,
                                "trigger_actual_start_abs": actual,
                                "slip_trigger_ms": (actual - slot_host) * 1000.0,
                                "pause_slots_ms": D * tick, "resume_t": None, "resume_synthetic": False}
                paused.append(t)
                if (t + 1) % D == 0:
                    sl = slice(t - D + 1, t + 1)
                    th0 = time.perf_counter()
                    ev_ts.record()
                    msg = model.make_message(y[:, sl], None, g[:, sl], paused=True)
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
                    trig["thinker_start_rel_ms"] = (th0 - origin) * 1000.0
                    trig["thinker_end_rel_ms"] = (th1 - origin) * 1000.0
                    trig["slip_pause_block_end_ms"] = (th0 - slot_host) * 1000.0
                    if t == T - 1:
                        # episode-end pause (t=120..127): resume would be slot 128 -> really wait for it and run Actor
                        rslot = origin + (t + 1) * tick / 1000.0
                        ractual = wait_until(rslot)
                        f_r, y_r = f[:, 0], y[:, 0]
                        (fast, slow, af, as_), m = timer.timed(
                            lambda: ab._actor_step(model, f_r, y_r, guidance))
                        trig.update({"resume_t": None, "resume_synthetic": True,
                                     "resume_slot_start_abs": rslot, "resume_actual_start_abs": m["host_start"],
                                     "action_available_abs": m["host_end"],
                                     "slip_resume_ms": (m["host_start"] - rslot) * 1000.0,
                                     "actor_resume_ms": float(m["wall_ms"]),
                                     "actor_resume_cuda_ms": float(m["cuda_ms"])})
                        # response is measured from the TRIGGER tick's slot (t=120), not from the pause-block-end t=127 slot
                        trig["response_ms"] = (m["host_end"] - trig["trigger_slot_start_abs"]) * 1000.0
                        trig["latency_ms"] = trig["response_ms"]
                        trig["compute_only_ms"] = trig["thinker_ms"] + trig["actor_resume_ms"]
                        trig["paused_slots"] = D
                        trig["note"] = ("episode-end trigger t=120: resume tick would be slot 128; measured a REAL Actor "
                                        "forward at slot 128 on held-out obs (f[:,0], y[:,0]) with fresh belief; not scored")
                        if record:
                            trigs.append(trig)
                        cur_trig = None
                continue
            # active tick (actor response measured from slot start)
            (fast, slow, af, as_), m = timer.timed(
                lambda t=t, guidance=guidance: ab._actor_step(model, f[:, t], y[:, t], guidance))
            g_t, f_t = g[:, t], f[:, t]
            rf = (af == f_t).to(torch.float32)
            rs = (as_ == g_t).to(torch.float32)
            tt1 = time.perf_counter()
            if record:
                ab._accumulate_rewards(rew, fast_ok, slow_ok, both_ok, rf, rs)
                resp = _rt_record(res, t, ep, m, origin, slot_host, tick)
                resp = resp[0]
                timings.append({"ep": ep, "t": t, "gver": gver, "actor_ms": resp,
                                "compute_ms": float(m["wall_ms"])})
            if cur_trig is not None:
                cur_trig["resume_t"] = t
                cur_trig["resume_slot_start_abs"] = slot_host
                cur_trig["resume_actual_start_abs"] = m["host_start"]
                cur_trig["action_available_abs"] = m["host_end"]
                cur_trig["slip_resume_ms"] = (m["host_start"] - slot_host) * 1000.0
                cur_trig["actor_resume_ms"] = float(m["wall_ms"])
                cur_trig["actor_resume_cuda_ms"] = float(m["cuda_ms"])
                cur_trig["response_ms"] = (m["host_end"] - cur_trig["trigger_slot_start_abs"]) * 1000.0
                cur_trig["latency_ms"] = cur_trig["response_ms"]
                cur_trig["compute_only_ms"] = cur_trig["thinker_ms"] + cur_trig["actor_resume_ms"]
                cur_trig["paused_slots"] = D
                cur_trig["note"] = ("trigger slot start -> resume tick action available: D*TICK_MS pause slots + resume "
                                    "slip + resume Actor compute; Thinker computes inside the pause slots")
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

    res["n_actor_samples"] = len(res["actor_samples_ms"])
    res["nontrigger_samples_ms"] = list(res["actor_samples_ms"])
    res["nontrigger_compute_ms"] = list(res["actor_compute_ms"])
    res["b1_triggers"] = all_trigs
    res["trigger_samples_ms"] = [float(t["response_ms"]) for t in all_trigs]
    res["trigger_compute_only_ms"] = [float(t["compute_only_ms"]) for t in all_trigs]
    res["trigger_tick_indices"] = [int(t["episode"]) * T + int(t["trigger_t"]) for t in all_trigs]
    res["paused_tick_indices"] = [{"episode": e, "t": t} for (e, t) in all_paused]
    res["n_paused_ticks"] = len(all_paused)
    res["missed_slots"] = len(all_paused)
    res["missed_action_ticks"] = len(all_paused) * B
    res["missed_action_ticks_per_episode"] = len(all_paused) // max(1, cfg["measured_episodes"])
    hist = {}
    for d in all_timings:
        k = "noguide(blocks0-2)" if d["gver"] == 0 else str(d["t"] // D)
        hist[k] = hist.get(k, 0) + 1
    res["guidance_age_blocks_hist"] = hist
    res["concurrency"] = {"realization": "synchronous stop-the-world: Thinker round runs on the Actor (default) stream "
                                          "inside the D-tick pause block; Actor does not act for D tick slots",
                          "actor_waits_for_thinker": True, "gpu_serialized": True}
    ab._finish_observed(res, rew, fast_ok, slow_ok, both_ok, cfg, len(all_paused) // max(1, cfg["measured_episodes"]))
    _pacing(res, tick)


def _compute_view(runs, D):
    """Derive the compute-only view from the same real-time runs (mechanism decomposition):
    actor_samples_ms <- actor_compute_ms; B1 trigger <- thinker_ms + resume Actor compute."""
    out = []
    for r in runs:
        c = dict(r)
        c["actor_samples_ms"] = list(r["actor_compute_ms"])
        c["actor_response_ms"] = list(r["actor_compute_ms"])
        if r["variant"] == "B1_sync_think":
            c["trigger_samples_ms"] = [float(x["compute_only_ms"]) for x in r["b1_triggers"]]
            c["nontrigger_samples_ms"] = list(r["actor_compute_ms"])
            c["b1_triggers"] = [dict(x, latency_ms=float(x["compute_only_ms"])) for x in r["b1_triggers"]]
        elif r["variant"] == "T1_async_bidir":
            c["trigger_samples_ms"] = list(r.get("trigger_compute_only_ms", []))
            c["nontrigger_samples_ms"] = list(r.get("nontrigger_compute_ms", []))
        else:
            c["nontrigger_samples_ms"] = list(r["actor_compute_ms"])
        out.append(c)
    return out


# =========================================================================== report (real-time post-hoc)
def _f(x, nd=3):
    return ab._f(x, nd)


def _fx(x, nd=2):
    return ab._fx(x, nd)


def _table(headers, rows):
    return ab._table(headers, rows)


def build_realtime_report(data):
    meta, agg, ref = data["meta"], data["aggregate"], data.get("preregistered_reference", {})
    supp, supp_co = data.get("supplementary", {}), data.get("supplementary_compute_only", {})
    verdict, verdict_co = data.get("verdict", {}), data.get("verdict_compute_only", {})
    pc = (agg.get("criteria", {}) or {}).get("pooled") or {}
    r = (agg.get("ratios", {}) or {}).get("pooled") or {}
    cfg = meta["config"]
    tick = meta.get("TICK_MS", cfg.get("tick_ms"))
    seeds = cfg["seeds"]
    D = cfg["D"]
    L = []
    A = L.append
    A("# POST-HOC 探索性 real-time tick-slot 延迟测量：`async_dual_bench_realtime`")
    A("")
    A(f"> 生成：{meta.get('finished', ab.now_iso())}；post_hoc={meta.get('post_hoc')}；preregistered_primary={meta.get('preregistered_primary')}；TICK_MS={tick} ms；shared_gpu={meta.get('shared_gpu')}。")
    A(f"> **预注册主判定不变：H3 = `{verdict.get('preregistered_H3', 'FAIL')}`**（compute-only 正式 run `async_dual_bench.json`，21:16；本文件不替换、不覆盖它）。")
    if not meta.get("post_hoc"):
        A("> ⚠️ 本文件不是 post-hoc realtime run（meta.post_hoc 非 True），请勿引用。")
    A("")
    A("## 0. 摘要（先看预注册结论，再看本 post-hoc 探索）")
    A("")
    A(f"- **预注册 H3（compute-only，正式证据 `async_dual_bench.json`/`_compute_only.*`）：`{verdict.get('preregistered_H3')}`**。"
      f"T1 p50/p95 vs B0 = {_fx((ref.get('ratios') or {}).get('t1_p50_over_b0_p50'))} / {_fx((ref.get('ratios') or {}).get('t1_p95_over_b0_p95'))}（两项 PASS）；"
      f"B1 trigger compute-only p50 = {_f((ref.get('b1_trigger') or {}).get('p50'))} ms vs B0 p50 = {_f((ref.get('b0') or {}).get('p50'))} ms = {_fx((ref.get('ratios') or {}).get('b1_trigger_p50_over_b0_p50'))} < 4× → **B1 触发项 FAIL**，故 H3 = FAIL。预注册 H3 判据未被放宽、未被本文件替代。")
    if pc:
        A(f"- **本文件（post-hoc real-time tick-slot，TICK_MS={tick} ms，3 seeds，batch {cfg['batch_episodes']}）：T1 仍低延迟**：response p50 {_f(agg['pooled']['T1_async_bidir']['actor']['p50'])} vs B0 {_f(agg['pooled']['B0_reactive']['actor']['p50'])} ms = **{_fx(r['t1_p50_over_b0_p50'])}**（≤1.5× {'PASS' if pc.get('t1_p50_le_1.5x_b0') else 'FAIL'}）；p95 {_f(agg['pooled']['T1_async_bidir']['actor']['p95'])} vs {_f(agg['pooled']['B0_reactive']['actor']['p95'])} ms = **{_fx(r['t1_p95_over_b0_p95'])}**（≤2.0× {'PASS' if pc.get('t1_p95_le_2.0x_b0') else 'FAIL'}）；max {_f(agg['pooled']['T1_async_bidir']['actor']['max'])} ms = {_fx(r['t1_max_over_b0_p50'])} p50(B0)，≥4×/≥D× 的 tick = {pc.get('t1_ticks_ge_4x_b0_p50')}/{pc.get('t1_ticks_ge_D_x_b0_p50')}（无 D× 停顿 {'PASS' if pc.get('t1_no_Dx_stall') else 'FAIL'}）。")
        A(f"- **B1 触发（real-time response）**：p50 = {_f(agg['pooled']['B1_sync_think']['trigger']['p50'])} ms vs B0 response p50 {_f(agg['pooled']['B0_reactive']['actor']['p50'])} ms = **{_fx(r['b1_trigger_p50_over_b0_p50'])}**（≥4× {'PASS' if pc.get('b1_trigger_p50_ge_4x_b0') else 'FAIL'}）；其中 {tick}ms×{D}={D*tick:.1f}ms 为暂停时隙，另加 resume-slot slip + resume Actor compute；Thinker 轮 compute 藏在暂停时隙内（p50 {_f(((supp.get('b1_trigger_components') or {}).get('pooled') or {}).get('thinker_ms', {}).get('p50'))} ms）。")
        A(f"- **post-hoc real-time 判定：`{verdict.get('H3_realtime_posthoc')}`**（pooled={verdict.get('pooled')}；逐 seed={verdict.get('per_seed')}）。**仅为 post-hoc 探索，不改变预注册 H3=FAIL。**")
        A(f"- **本 real-time run 自带的 compute-only 分解**（`runs_compute_only`：同一批 tick 的 `actor_compute_ms`，B1 trigger = thinker+resume compute）：T1 p50/p95 = {_fx((data.get('aggregate_compute_only', {}).get('ratios', {}) or {}).get('pooled', {}).get('t1_p50_over_b0_p50'))}/{_fx((data.get('aggregate_compute_only', {}).get('ratios', {}) or {}).get('pooled', {}).get('t1_p95_over_b0_p95'))}；B1 trigger compute p50 = {_f(((data.get('aggregate_compute_only', {}).get('pooled', {}) or {}).get('B1_sync_think', {}) or {}).get('trigger', {}).get('p50'))} ms vs B0 compute p50 = {_f(((data.get('aggregate_compute_only', {}).get('pooled', {}) or {}).get('B0_reactive', {}) or {}).get('actor', {}).get('p50'))} ms = {_fx((data.get('aggregate_compute_only', {}).get('ratios', {}) or {}).get('pooled', {}).get('b1_trigger_p50_over_b0_p50'))} → **H3_compute_only = `{verdict_co.get('H3_compute_only')}`**。两口径方向一致：T1 低延迟；compute-only 下 B1 trigger 不达 4×B0；real-time 下 B1 的 ~20ms 尖峰来自 D 个暂停时隙（漏动作），不是 Thinker 算力。")
    A(f"- **独占证据**：`shared_gpu={meta.get('shared_gpu')}`；快照 {len(meta.get('snapshots', []))} 次（before / 每 (variant,seed) 后 / after，另含每 pass）；其它 python={meta.get('other_python_seen') or 'none'}；GPU 竞争者={meta.get('gpu_competitors_seen') or 'none'}。")
    A("")
    A("## 1. 口径（real-time tick-slot；post-hoc）")
    A("")
    A(f"- **时隙**：`TICK_MS = {tick} ms`（选定 > 正式 B0 p95 2.012 ms，留裕量）。每个 measured/warmup episode 设 `origin = perf_counter() + {LEAD_MS} ms`，tick `t∈[0,{cfg['T']})` 的调度起点 `slot_start(t) = origin + t·{tick} ms`；tick 开始前用 `perf_counter()` **busy-wait** 到 `slot_start(t)`；实际开始 `actual_start(t) ≥ slot_start(t)`，`slip_ms = actual_start − slot_start`。每个 episode 独立对齐（episode 间 drain/reset 不计入时隙；T1 的 Thinker 跨 episode 清零）。")
    A(f"- **B0 / T1 / B1 正常 tick 的 real-time response latency**：`response = action_available − slot_start(t)`（action_available = Actor 输出 logits/argmax 在 Actor 流上完成、host 可观测的 perf_counter 时刻）。恒等式 `response = slip + compute_wall`，其中 `compute_wall = action_available − actual_start`。`actor_samples_ms` 存 response，`actor_compute_ms` 存 compute_wall，`slip_ms` 存 slip；逐 tick 原始 wall 时间戳 `tick_slot_ms`、`tick_actual_start_ms`、`tick_action_available_ms`（相对 episode origin，ms）全部保留。")
    A(f"- **B1 trigger real-time response latency**：trigger tick `t ∈ {{24,48,72,96,120}}`；`response = action_available(resume tick t+{D}) − slot_start(t)`，**从真实 wall 时间戳直接相减**（不是 compute + D×TICK 公式）。它自然包含 D={D} 个暂停时隙（{D}×{tick}={D*tick:.1f} ms）+ resume tick 的 slip + resume Actor 的 compute；Thinker 轮在暂停时隙内执行（其 compute {_f(((supp.get('b1_trigger_components') or {}).get('pooled') or {}).get('thinker_ms', {}).get('p50'))} ms 被 {D*tick:.1f} ms 时隙覆盖）。`t=120` 的暂停在 episode 末尾，resume tick 为 slot 128：bench **真实 busy-wait 到 slot 128** 并在 held-out obs `(f[:,0], y[:,0])` 上用新 belief 执行一次真实 Actor forward（不计分，`resume_synthetic=True`）；其余 4 个 trigger 的 resume 就是 tick t+{D} 的真实动作。每个 trigger 保存 `trigger_slot_start_abs`、`trigger_actual_start_abs`、`resume_slot_start_abs`、`resume_actual_start_abs`、`action_available_abs`（perf_counter 原始绝对时间戳，s）、`thinker_ms`、`slip_resume_ms`、`actor_resume_ms`、`response_ms`/`latency_ms`、`compute_only_ms`。")
    A(f"- **B1 漏时隙**：暂停的 D={D} 个 tick 无 Actor 动作/无得分；`paused_tick_indices` 列出（episode, t）；`n_paused_ticks = missed_slots` 为暂停 tick 位置数；`missed_action_ticks = missed_slots × batch {cfg['batch_episodes']}`。B1 正常 tick 的 response/`actor_samples_ms` 不含暂停 tick。")
    A(f"- **T1 trigger-phase**：`tick_thinker_inflight`（tick 开始时 Thinker 轮在飞）为 True 的 tick；`trigger_samples_ms`=这些 tick 的 response；`nontrigger_samples_ms`=其余。H3 的 T1 判据用全部 `actor_samples_ms`。")
    A(f"- **compute-only 口径（对比用）**：`actor_compute_ms = action_available − actual_start`（free-run compute wall 的等价量，不含等待/slip）；B1 trigger compute-only = `thinker_ms + actor_resume_ms`（Thinker 轮 + 恢复 Actor 的 compute 之和，不含暂停时隙）。同一 real-time run 的 compute-only 视图在 `runs_compute_only` / `aggregate_compute_only` / `verdict_compute_only`；正式 free-run compute-only 证据在 `async_dual_bench.json`（未改动）。")
    A(f"- **分位数**：`numpy.percentile(..., method='linear')`；逐 seed 与 pooled（原始样本拼接）。warmup：{cfg['warmup_episodes']} episode（同样按 {tick} ms 时隙对齐，不计样本）；measured：{cfg['measured_episodes']} episodes × {cfg['T']} ticks / (variant, seed)。")
    A(f"- **post-hoc 声明**：本测量是 lead/auditor 在 21:20 左右提出的**探索性**口径（把 D 个暂停 tick 的实时时隙计入响应延迟）。它不改变 prereg 的 H3 判据与 compute-only 主判定（H3=FAIL）；仅用于解释“B1 的 D× 延迟来自漏 tick 时隙，而非 T1 阻塞/Thinker 算力”。")
    A("")
    A("## 2. 环境与 GPU 独占证据")
    A("")
    env = meta.get("env", {})
    A(f"- 环境：GPU `{env.get('gpu_name')}`；driver `{env.get('driver')}`；torch `{env.get('torch')}` / CUDA `{env.get('cuda')}`；`{env.get('platform')}`；Python `{env.get('python')}`；pid {cfg.get('pid')}。")
    A(f"- `shared_gpu = {meta.get('shared_gpu')}`；独占规则同正式 bench（任一快照出现其它 python* 进程、其它 GPU 计算 app、或 GPU 忙（before mem≥4200MiB|util≥50%；after mem≥6200MiB|util≥85%）→ shared_gpu=True，不作正式结果）；本次 dev 强制开启 `{meta.get('exclusive', {}).get('enforced')}`，等待 {meta.get('exclusive', {}).get('waited_sec', 0)} s。")
    A(f"- 其它 python（快照并集）：`{meta.get('other_python_seen') or 'none'}`；GPU 竞争者：`{meta.get('gpu_competitors_seen') or 'none'}`。")
    A("")
    rows = []
    for s in meta.get("snapshots", []):
        rows.append([s.get("label", ""), s.get("time", ""), _f(s.get("mem_mib"), 0), _f(s.get("util_pct"), 0),
                     len(s.get("other_python", [])), len(s.get("gpu_competitors", [])),
                     (s.get("gpu_csv", "") or "").replace("|", "/")])
    A(_table(["label", "time", "mem MiB", "util %", "other python", "gpu competitors", "nvidia-smi csv"], rows))
    A("")
    A("## 3. 结果")
    A("")
    # ---- 3.1 prereg reference
    A("### 3.1 预注册主证据（compute-only 正式 run，`async_dual_bench.json`，未改动）")
    A("")
    if ref:
        rr = ref.get("ratios") or {}
        A(f"- 预注册 H3 = **`{ref.get('H3')}`**（formal={ref.get('formal')}，shared_gpu={ref.get('shared_gpu')}，finished={ref.get('finished')}）。")
        A(f"- T1 actor p50/p95 = {_f((ref.get('t1') or {}).get('p50'))}/{_f((ref.get('t1') or {}).get('p95'))} ms vs B0 {_f((ref.get('b0') or {}).get('p50'))}/{_f((ref.get('b0') or {}).get('p95'))} ms → {_fx(rr.get('t1_p50_over_b0_p50'))} / {_fx(rr.get('t1_p95_over_b0_p95'))}（两项 PASS）。")
        A(f"- B1 trigger（compute-only）p50 = {_f((ref.get('b1_trigger') or {}).get('p50'))} ms vs B0 p50 = {_f((ref.get('b0') or {}).get('p50'))} ms → {_fx(rr.get('b1_trigger_p50_over_b0_p50'))} < 4× → **FAIL**。B1 自身正常 tick p50 = {_f((ref.get('b1_normal') or {}).get('p50'))} ms；trigger/normal = {_fx(ref.get('b1_trigger_over_normal'))}。")
        A(f"- 结论：**compute-only 口径下 B1 的触发延迟不是 ~D× 尖峰**（一个 Thinker 轮是一次前向，约 0.45 ms；B0 的 top-1 MoE 单 tick 约 0.97 ms）；预注册 H3 因此 FAIL，详见 `async_dual_bench.md`。")
    else:
        A("- （未找到异步主证据引用；见 `async_dual_bench.md`。）")
    A("")
    # ---- 3.2 real-time response
    A("### 3.2 real-time response（本文件 post-hoc 主表；ms，从 tick 时隙起点计）")
    A("")
    rows = []
    for v in ab.VARIANTS:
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
                if v == "T1_async_bidir" and rec["nontrigger"]["n"]:
                    nt = rec["nontrigger"]
                    rows.append([v, str(s), "non-trigger-phase", nt["n"], _f(nt["p50"]), _f(nt["p95"]), _f(nt["p99"]), _f(nt["mean"]), _f(nt["min"]), _f(nt["max"])])
        p = agg["pooled"].get(v)
        if p:
            a = p["actor"]
            rows.append([v, "pooled", "actor", a["n"], _f(a["p50"]), _f(a["p95"]), _f(a["p99"]), _f(a["mean"]), _f(a["min"]), _f(a["max"])])
            if v == "B1_sync_think":
                tr = p["trigger"]
                rows.append([v, "pooled", "trigger", tr["n"], _f(tr["p50"]), _f(tr["p95"]), _f(tr["p99"]), _f(tr["mean"]), _f(tr["min"]), _f(tr["max"])])
    A(_table(["variant", "seed", "样本", "n", "p50", "p95", "p99", "mean", "min", "max"], rows))
    A("")
    A("说明：B1 `trigger` = real-time trigger response（trigger 时隙起点 → 恢复动作可用，含 D×TICK 暂停时隙）；B1 `actor` = 正常 tick；T1 `trigger-phase` = Thinker 轮在飞的 tick（信息性）。")
    A("")
    A("**H3 阈值（post-hoc real-time 视图；阈值本身沿用 prereg，未放宽）**：")
    A("")
    rows = []
    for key in [str(s) for s in seeds] + ["pooled"]:
        rr = (agg["ratios"].get("per_seed", {}) or {}).get(key) if key != "pooled" else agg["ratios"].get("pooled")
        cc = (agg["criteria"].get("per_seed", {}) or {}).get(key) if key != "pooled" else agg["criteria"].get("pooled")
        if not rr or not cc:
            continue
        rows.append([key, _fx(rr["t1_p50_over_b0_p50"]), _fx(rr["t1_p95_over_b0_p95"]),
                     f"{_fx(rr['t1_max_over_b0_p50'])} (≥4x:{cc.get('t1_ticks_ge_4x_b0_p50')}, ≥Dx:{cc.get('t1_ticks_ge_D_x_b0_p50')})",
                     _fx(rr["b1_trigger_p50_over_b0_p50"]), _fx(rr["b1_trigger_p50_over_t1_p50"]),
                     ("PASS" if cc["t1_p50_le_1.5x_b0"] else "FAIL"), ("PASS" if cc["t1_p95_le_2.0x_b0"] else "FAIL"),
                     ("PASS" if cc["b1_trigger_p50_ge_4x_b0"] else "FAIL"), ("PASS" if cc["t1_no_Dx_stall"] else "FAIL"),
                     cc.get("H3_seed") or cc.get("H3_pooled")])
    A(_table(["seed", "T1 p50/B0 p50 (≤1.5x)", "T1 p95/B0 p95 (≤2.0x)", "T1 max/B0 p50 (无 D×)", "B1 trig p50/B0 p50 (≥4x)", "B1 trig p50/T1 p50", "T1 p50", "T1 p95", "B1 trig", "T1 无 D×", "H3 realtime"], rows))
    A("")
    A(f"- **post-hoc real-time 判定：`{verdict.get('H3_realtime_posthoc')}`**（pooled=`{verdict.get('pooled')}`，逐 seed=`{verdict.get('per_seed')}`，3/3 seeds 全过=`{verdict.get('all_seeds_pass')}`）。")
    A(f"- 再次强调：此判定是 **post-hoc exploratory**；预注册 H3 仍为 **`{verdict.get('preregistered_H3')}`**（compute-only）。")
    A("")
    # pacing/slips
    A("### 3.3 时隙对齐与 slips（真实时钟证据）")
    A("")
    rows = []
    for v in ab.VARIANTS:
        for s in seeds:
            r0 = next((x for x in data["runs"] if x["variant"] == v and x["seed"] == s), None)
            if not r0:
                continue
            pa = r0.get("pacing", {})
            sl = pa.get("slip_ms", {})
            rows.append([v, str(s), pa.get("n_active_ticks_with_raw_timestamps"), _f(sl.get("p50")), _f(sl.get("p95")), _f(sl.get("max")),
                         pa.get("n_slips_gt_0.1ms"), pa.get("n_slips_gt_0.5ms"), pa.get("n_slips_gt_1.0ms"), pa.get("n_compute_gt_tick_ms")])
    A(_table(["variant", "seed", "n ticks", "slip p50 ms", "slip p95 ms", "slip max ms", "slips>0.1ms", "slips>0.5ms", "slips>1ms", "compute>tick_ms"], rows))
    A("")
    A(f"说明：`slip = actual_start − slot_start`；slip>0 表示上一 tick 的 compute（或 host 调度）越过 slot 边界。B1 的暂停 tick 不产生 Actor 计算（无 slip 记录）；B1 trigger 的 `slip_trigger_ms`/`slip_resume_ms` 见 §3.4。每 tick 原始 `tick_slot_ms` / `tick_actual_start_ms` / `tick_action_available_ms` 在 JSON `runs[].*`，可直接验证 `tick_actual_start_ms ≈ tick_slot_ms` 与 tick 间隔 {tick} ms。")
    A("")
    # ---- 3.4 B1 breakdown
    A("### 3.4 B1 trigger 机制分解（真实时间戳；非公式）")
    A("")
    bc = (supp.get("b1_trigger_components") or {})
    rows = []
    for key in [str(s) for s in seeds] + ["pooled"]:
        c = bc.get(key)
        if not c:
            continue
        lat, th, ar, gap = c["latency"], c["thinker_ms"], c["actor_resume_ms"], c["overhead_gap_ms"]
        rows.append([key, c["n"], _f(lat["p50"]), _f(lat["p95"]), _f(lat["max"]), _f(th["p50"]), _f(ar["p50"]),
                     _f(c["synthetic_resume"]["p50"]), _f(c["real_resume"]["p50"]), _fx(c["trigger_p50_over_normal_p50"])])
    A(_table(["seed", "trigger n", "response p50", "response p95", "response max", "thinker_ms p50", "resume Actor p50", "t=120 synthetic p50", "real-resume p50", "trigger p50 / B1 正常 tick p50"], rows))
    A("")
    A("**逐 trigger 原始时间戳样例（每 seed 前 6 个；全量在 JSON `runs[].b1_triggers`）**：")
    A("")
    rows = []
    for s in seeds:
        r0 = next((x for x in data["runs"] if x["variant"] == "B1_sync_think" and x["seed"] == s), None)
        if not r0:
            continue
        for tr in r0["b1_triggers"][:6]:
            rows.append([str(s), tr["episode"], tr["trigger_t"], tr.get("resume_t"), tr.get("resume_synthetic"),
                         f"{tr['trigger_slot_start_abs']:.6f}", f"{tr['trigger_actual_start_abs']:.6f}",
                         f"{tr['action_available_abs']:.6f}", _f(tr["response_ms"], 4), _f(tr["pause_slots_ms"], 1),
                         _f(tr["slip_resume_ms"], 4), _f(tr["actor_resume_ms"], 4), _f(tr["thinker_ms"], 4), _f(tr["compute_only_ms"], 4)])
    A(_table(["seed", "ep", "trig t", "resume t", "synthetic", "trigger slot_start (abs s)", "trigger actual start (abs s)", "action_available (abs s)", "response ms (wall diff)", "pause slots ms", "slip_resume ms", "resume Actor ms", "Thinker ms", "compute-only=thinker+resume ms"], rows))
    A("")
    A("**读法**：`response_ms = action_available_abs − trigger_slot_start_abs`（真实 wall 差，ms）；它 ≈ `pause_slots_ms(20) + slip_resume_ms + actor_resume_ms`；Thinker 轮的 `thinker_ms` 发生在暂停时隙内部，不额外加到 response 上。由于 resume 时隙的 slip 与 resume Actor 的真实耗时，response 不等于 `20 + compute_only` 的合成值（`compute_only_ms = thinker_ms + actor_resume_ms` 仅是机制分解）。")
    A("")
    # ---- 3.5 compute-only from realtime run
    A("### 3.5 同一 real-time run 的 compute-only 视图（机制分解；`aggregate_compute_only`）")
    A("")
    aco = data.get("aggregate_compute_only", {})
    rows = []
    for v in ab.VARIANTS:
        for s in seeds:
            rec = (aco.get("per_seed", {}) or {}).get(v, {}).get(str(s))
            if not rec:
                continue
            a = rec["actor"]
            rows.append([v, str(s), "actor(compute)", a["n"], _f(a["p50"]), _f(a["p95"]), _f(a["p99"]), _f(a["max"])])
            if v == "B1_sync_think":
                tr = rec["trigger"]
                rows.append([v, str(s), "trigger(compute=thinker+resume)", tr["n"], _f(tr["p50"]), _f(tr["p95"]), _f(tr["p99"]), _f(tr["max"])])
        p = (aco.get("pooled", {}) or {}).get(v)
        if p:
            a = p["actor"]
            rows.append([v, "pooled", "actor(compute)", a["n"], _f(a["p50"]), _f(a["p95"]), _f(a["p99"]), _f(a["max"])])
            if v == "B1_sync_think":
                tr = p["trigger"]
                rows.append([v, "pooled", "trigger(compute=thinker+resume)", tr["n"], _f(tr["p50"]), _f(tr["p95"]), _f(tr["p99"]), _f(tr["max"])])
    A(_table(["variant", "seed", "样本", "n", "p50", "p95", "p99", "max"], rows))
    A("")
    rrco = (aco.get("ratios", {}) or {}).get("pooled", {}) or {}
    ccco = (aco.get("criteria", {}) or {}).get("pooled", {}) or {}
    A(f"- compute-only 视图（同一批 tick）：T1 p50/p95 vs B0 = {_fx(rrco.get('t1_p50_over_b0_p50'))}/{_fx(rrco.get('t1_p95_over_b0_p95'))}；B1 trigger compute p50 / B0 compute p50 = **{_fx(rrco.get('b1_trigger_p50_over_b0_p50'))}**（≥4× {'PASS' if ccco.get('b1_trigger_p50_ge_4x_b0') else 'FAIL'}）→ **H3_compute_only = `{verdict_co.get('H3_compute_only')}`**。与正式 compute-only 文件（B1 0.69×）一致：**B1 触发不满足“≥4×B0”是 compute-only 口径的真实结果**。")
    A("")
    # ---- 3.6 T1 concurrency
    A("### 3.6 T1 并发证据（real-time 运行）")
    A("")
    t1rt = meta.get("t1_runtime", {})
    A(f"- **实现**：{t1rt.get('summary', 'n/a')}")
    A(f"- `actor_waits_for_thinker = {t1rt.get('actor_waits_for_thinker')}`；Actor 路径不 join/不等 Thinker/不 `.item()` Thinker 输出。")
    A("")
    rows = []
    for s in seeds:
        cc = (t1rt.get("per_seed", {}) or {}).get(str(s))
        if not cc:
            continue
        rows.append([str(s), cc.get("n_rounds"), _f(cc.get("thinker_wall_ms_total"), 1), _f(cc.get("thinker_gpu_ms_total"), 1),
                     _f(cc.get("actor_gpu_ms_total"), 1), _f(cc.get("gpu_overlap_ms_total"), 1), _fx(cc.get("overlap_ratio_of_thinker_gpu")),
                     cc.get("actor_ticks_started_while_thinker_in_flight"), cc.get("actor_ticks_completed_while_thinker_in_flight"),
                     _f(cc.get("mean_actor_ticks_started_during_round"), 2), cc.get("gpu_serialized")])
    if rows:
        A(_table(["seed", "Thinker 轮数", "Thinker wall 总 ms", "Thinker GPU 区间总 ms", "Actor GPU 区间总 ms", "GPU 区间重叠总 ms", "重叠/Thinker", "轮在飞时启动的 Actor ticks", "轮在飞时完成的 Actor ticks", "均轮启动 Actor ticks", "gpu_serialized"], rows))
        A("")
    A("说明：GPU 区间 = 流上首→末 CUDA event 的 elapsed（含 host launch 间隙，不是纯 SM 占用）；重叠 = Σ max(0, min(actor_end, thinker_end) − max(actor_start, thinker_start))；`gpu_serialized=True` 若重叠 < 10% Thinker 区间。Actor tick 在 Thinker 轮在飞期间持续完成 = host 级真实并发；区间重叠 = GPU 两流工作交错。")
    A("")
    ph = supp.get("t1_phase", {})
    if ph.get("pooled"):
        tp, nt, pool = ph["pooled"], ph["pooled"]["nontrigger_phase"], ph["pooled"]["trigger_phase"]
        A(f"- **T1 trigger-phase vs non-trigger（real-time response）**：trigger-phase p50 {_f(pool['p50'])} ms（n={pool['n']}） vs non-trigger p50 {_f(nt['p50'])} ms（n={nt['n']}）= {_fx(pool['p50']/nt['p50'] if nt['p50'] else None)}；即 Thinker 轮在飞时 Actor tick 因 GPU 共享/排队/GIL 竞争变慢约此倍数，但仍远低于 B0（{_fx(pool['p50']/agg['pooled']['B0_reactive']['actor']['p50'])} B0 p50）。")
    A("")
    # ---- 3.7 B1 missed slots
    A("### 3.7 B1 暂停/漏时隙")
    A("")
    rows = []
    for s in seeds:
        r0 = next((x for x in data["runs"] if x["variant"] == "B1_sync_think" and x["seed"] == s), None)
        if r0:
            rows.append([str(s), r0.get("n_paused_ticks"), r0.get("missed_slots"), r0.get("missed_action_ticks"),
                         len(r0.get("b1_triggers", [])), _f(r0["observed"]["score_mean"], 4)])
    pooled_b1 = agg["pooled"].get("B1_sync_think", {})
    rows.append(["pooled", pooled_b1.get("n_paused_ticks"), pooled_b1.get("n_paused_ticks"),
                 meta.get("b1_missed_action_ticks_total"), pooled_b1.get("trigger", {}).get("n"),
                 _f(meta.get("observed_mean", {}).get("B1_sync_think"), 4)])
    A(_table(["seed", "paused tick positions", "missed tick slots", "missed (episode×tick) actions", "trigger n", "observed score (real-time loop, sanity)"], rows))
    A("")
    A(f"说明：B1 每 episode 暂停 5×{D}=40 个 tick 时隙（无动作、无得分）；实测 `missed_action_ticks` = paused positions × batch {cfg['batch_episodes']} = {meta.get('b1_missed_action_ticks_total')}（3 seeds × {cfg['measured_episodes']} episodes）。observed score 仅是真实异步/实时运行时的闭环 sanity（T1 的 observed score 见 JSON `runs[].observed`；H1 分数以 async_dual.py eval 为准）。")
    A("")
    A("## 4. 判读")
    A("")
    if pc and rrco:
        A(f"1. **预注册 H3 仍是 FAIL**：compute-only 正式 run 的 B1 trigger p50 = {_f((ref.get('b1_trigger') or {}).get('p50'))} ms vs B0 p50 = {_f((ref.get('b0') or {}).get('p50'))} ms = {_fx((ref.get('ratios') or {}).get('b1_trigger_p50_over_b0_p50'))} < 4×（T1 两项 PASS）。本 real-time 文件不改变它。")
        A(f"2. **real-time tick-slot（post-hoc）下**：T1 response p50/p95 = {_fx(r['t1_p50_over_b0_p50'])}/{_fx(r['t1_p95_over_b0_p95'])}× B0，仍远低于阈值、无 D× 停顿（max {_fx(r['t1_max_over_b0_p50'])}×p50(B0)）；T1 的 Actor 路径在 Thinker 轮在飞时仍持续产出动作（见 §3.6），trigger-phase 的 tick 约 {_fx((ph.get('pooled', {}).get('trigger_phase', {}).get('p50') or 0)/((ph.get('pooled', {}).get('nontrigger_phase', {}) or {}).get('p50') or 1))}× 于空闲 tick（GPU/launch 竞争），但绝对值仍低于 B0。")
        A(f"3. **B1 的 D× 延迟来自 D 个暂停时隙，不是 Thinker 算力**：real-time trigger response p50 = {_f(agg['pooled']['B1_sync_think']['trigger']['p50'])} ms = {_fx(r['b1_trigger_p50_over_b0_p50'])}× B0 response p50（≥4× 成立，post-hoc）；分解为暂停时隙 {D}×{tick}={D*tick:.1f} ms + resume-slot slip + resume Actor compute（p50 {_f((bc.get('pooled') or {}).get('actor_resume_ms', {}).get('p50'))} ms）；Thinker 轮 compute p50 仅 {_f((bc.get('pooled') or {}).get('thinker_ms', {}).get('p50'))} ms 且发生在暂停时隙内。同一批 tick 的 compute-only 视图下 B1 trigger 仅 {_fx(rrco.get('b1_trigger_p50_over_b0_p50'))}× B0 → H3_compute_only={verdict_co.get('H3_compute_only')}。")
        A(f"4. **两口径的关系**：compute-only 检验“思考算力是否造成 ≥4× 延迟尖峰”→ B1 不满足（H3 预注册 FAIL）；real-time tick-slot 检验“暂停 D 个 tick 的实时响应延迟”→ B1 因 8×2.5ms 暂停时隙达到 ~{_f(agg['pooled']['B1_sync_think']['trigger']['p50'], 1)} ms，但这是**漏 tick 的时隙代价**，不是 compute 尖峰。T1 在两口径下都保持低延迟（Actor 不被 Thinker 阻塞）。")
        A(f"5. **post-hoc real-time H3 = `{verdict.get('H3_realtime_posthoc')}`**；不得用它替换预注册 FAIL；仅作探索性解释。")
    A("")
    A("## 5. 限制")
    A("")
    A(f"- **TICK_MS={tick} ms 是 post-hoc 选择**（> 正式 B0 p95 2.012 ms）。时隙长度改变会成比例改变 B1 trigger response；本文件不声称 {tick} ms 是任务内在的 tick 周期。")
    A("- **busy-wait 单线程**：每 episode 从 origin 起按 {0} ms 时隙 busy-wait；OS 调度/其它进程（auditor/lead CPU 活动）可能造成 slip，已逐 tick 记录 `slip_ms`。slip 被计入 response（response = slip + compute）。".format(tick))
    A("- **B1 t=120 的 resume** 在 episode 末尾之外（slot 128），用 held-out obs 真实执行 Actor forward（不计分）；若真实环境在 episode 结束后重置，则该动作语义仅为时延测量。")
    A("- **未改变模型/ckpt/runs**：T1 的真实并发仍由本 bench 的线程+流运行时承载（async_dual.py 训练/eval 为逻辑异步）；`observed.score_mean` 仅 sanity，不是 H1 分数。")
    A("- **post-hoc**：本文件由 lead 在查看 compute-only 结果后提出；不得作为预注册 H3 PASS，也不得替代 `async_dual_bench.json` 的 FAIL 证据。")
    A("")
    A("## 6. 复现")
    A("")
    A("```powershell")
    A(f"cd {HERE}")
    A(f"D:\\python1123\\python.exe async_dual_bench_realtime.py --seeds 0,1,2 --batch 32 --warmup_episodes 1 --measured_episodes 10 --tick_ms {tick}")
    A("```")
    A("")
    A(f"- 原始命令：`{cfg.get('command', 'n/a')}`")
    A("- 产物：`async_dual_bench_realtime.json`（meta/runs/aggregate/supplementary/runs_compute_only/aggregate_compute_only/verdict/verdict_compute_only/preregistered_reference）、`.md`、`.log`；独立重算：`async_dual_bench_realtime_verify.py`。")
    A("- 预注册 compute-only 证据（未改动）：`async_dual_bench.json/.md/.log`、`async_dual_bench_verify.*`；副本：`async_dual_bench_compute_only.*`。")
    A("")
    return "\n".join(L) + "\n"


# =========================================================================== main
def main(argv=None):
    ap = argparse.ArgumentParser(description="POST-HOC real-time tick-slot latency bench for async_dual (exploratory; not preregistered primary)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="B0_reactive,T1_async_bidir,B1_sync_think")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tick_ms", type=float, default=TICK_MS_DEFAULT)
    ap.add_argument("--warmup_episodes", type=int, default=1)
    ap.add_argument("--measured_episodes", type=int, default=10)
    ap.add_argument("--ckpt_pattern", default="async_dual_ckpt_{variant}_s{seed}.pt")
    ap.add_argument("--smoke", action="store_true", help="NON-FORMAL smoke (defaults to *_realtime_smoke.* outputs)")
    ap.add_argument("--allow_shared", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--tag", default="post_hoc_realtime")
    args = ap.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    variants = [x.strip() for x in args.variants.split(",") if x.strip() != ""]
    for v in variants:
        if v not in ab.VARIANTS:
            ap.error(f"variant {v!r} not in {ab.VARIANTS}")
    smoke = bool(args.smoke)
    formal = not smoke
    if not formal:
        # smoke must not touch the real outputs
        if args.out is None:
            args.out = str(HERE / "async_dual_bench_realtime_smoke.json")
        if args.md is None:
            args.md = str(HERE / "async_dual_bench_realtime_smoke.md")
        if args.log is None:
            args.log = str(HERE / "async_dual_bench_realtime_smoke.log")
    out_path = Path(args.out) if args.out else HERE / "async_dual_bench_realtime.json"
    md_path = Path(args.md) if args.md else HERE / "async_dual_bench_realtime.md"
    log_path = Path(args.log) if args.log else HERE / "async_dual_bench_realtime.log"
    ab.open_log(str(log_path))
    t_wall0 = time.time()
    started_iso = ab.now_iso()
    T, K, D = int(ad.T), int(ad.K), int(ad.D)
    B, tick = args.batch, float(args.tick_ms)
    cfg = {"batch": B, "T": T, "K": K, "D": D, "tick_ms": tick,
           "warmup_episodes": args.warmup_episodes, "measured_episodes": args.measured_episodes}
    ab.log(f"command: {' '.join(sys.argv)}")
    ab.log(f"start: {started_iso} | pid={os.getpid()} | post_hoc=True | preregistered_primary=False | TICK_MS={tick} | formal={formal}")
    ab.log(f"cfg: batch={B} T={T} K={K} D={D} warmup={args.warmup_episodes} measured={args.measured_episodes} seeds={seeds} variants={variants}")
    # checkpoints
    ckpts = {}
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
        ab.log("ABORT: missing checkpoints: " + "; ".join(missing))
        ab.close_log()
        sys.exit(3)
    ckpt_meta = {}
    for v in variants:
        ckpt_meta[v] = {}
        for s in seeds:
            p = ckpts[v][s]
            ckpt_meta[v][str(s)] = {"path": str(p), "bytes": p.stat().st_size, "sha256": ab._sha256_file(p),
                                    "mtime": datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
            ab.log(f"ckpt {v} s{s}: {p.name} ({p.stat().st_size} bytes, sha256 {ckpt_meta[v][str(s)]['sha256'][:12]}...)")
    # preregistered reference (read-only)
    ref = {}
    try:
        ref_path = HERE / "async_dual_bench.json"
        if ref_path.exists():
            rd = json.loads(ref_path.read_text(encoding="utf-8"))
            ra, rv = rd.get("aggregate", {}), rd.get("verdict", {})
            ref = {"file": "async_dual_bench.json", "H3": rv.get("H3"), "formal": rd.get("meta", {}).get("formal"),
                   "shared_gpu": rd.get("meta", {}).get("shared_gpu"), "finished": rd.get("meta", {}).get("finished"),
                   "b0": (ra.get("pooled", {}).get("B0_reactive", {}) or {}).get("actor"),
                   "t1": (ra.get("pooled", {}).get("T1_async_bidir", {}) or {}).get("actor"),
                   "b1_trigger": (ra.get("pooled", {}).get("B1_sync_think", {}) or {}).get("trigger"),
                   "b1_normal": (ra.get("pooled", {}).get("B1_sync_think", {}) or {}).get("actor"),
                   "ratios": ra.get("ratios", {}).get("pooled"),
                   "b1_trigger_over_normal": ab._ratio(((ra.get("pooled", {}).get("B1_sync_think", {}) or {}).get("trigger", {}) or {}).get("p50"),
                                                       ((ra.get("pooled", {}).get("B1_sync_think", {}) or {}).get("actor", {}) or {}).get("p50")),
                   "note": "read-only reference to the preregistered compute-only formal run; this realtime file never overwrites it"}
            ab.log(f"preregistered reference: H3={ref['H3']} (compute-only formal, untouched)")
    except Exception as e:  # noqa: BLE001
        ab.log(f"warn: could not read preregistered reference: {e}")

    # exclusivity
    snaps, other_seen, gpu_seen, cpu_seen = [], [], [], []
    shared = [False]

    def do_snap(label):
        s = ab.snapshot()
        mode = "before" if label.startswith("before") else "after"
        ow = ab.other_python(s)
        comp = ab.gpu_competitors(s, mode=mode)
        mem, util = ab._parse_gpu(s)
        s.update({"label": label, "other_python": ow, "gpu_competitors": comp, "mem_mib": mem, "util_pct": util})
        snaps.append(s)
        if comp:
            shared[0] = True
            for o in comp:
                if o.get("kind") == "python":
                    if o not in other_seen:
                        other_seen.append(o)
                else:
                    if o not in gpu_seen:
                        gpu_seen.append(o)
            ab.log(f"[snap {label}] COMPETITOR: {comp} | gpu={s.get('gpu_csv')}")
        else:
            ab.log(f"[snap {label}] quiet: {s.get('gpu_csv')} | other_python=0 | gpu_competitors=0")
        return s, comp

    s0, comp = do_snap("before")
    if comp and not args.allow_shared:
        ab.log(f"ABORT: GPU not exclusive and --allow_shared not set; competitors={comp}")
        ab.close_log()
        sys.exit(2)

    runs = []
    for seed in seeds:
        env_warm = ab.make_env(B, T, K, 950000 + seed)
        env_meas = ab.make_env(B, T, K, 970000 + seed)
        for variant in variants:
            ab.log(f"[run realtime] seed={seed} variant={variant} ...")
            ckpt = str(ckpts[variant][seed])
            model = ad.load_ckpt(ckpt, device="cuda")
            model.eval()
            res = _new_res(variant, seed, ckpt, cfg)
            res["ckpt_info"] = ckpt_meta[variant][str(seed)]
            tr0 = time.time()
            if variant == "B0_reactive":
                run_b0_rt(model, env_warm, env_meas, res, cfg)
            elif variant == "T1_async_bidir":
                run_t1_rt(model, env_warm, env_meas, res, cfg, log=ab.log)
            elif variant == "B1_sync_think":
                run_b1_rt(model, env_warm, env_meas, res, cfg, log=ab.log)
            res["run_wall_seconds"] = round(time.time() - tr0, 3)
            # summary log
            a = ab.summarize(res["actor_samples_ms"])
            c = ab.summarize(res["actor_compute_ms"])
            pa = res["pacing"]
            extra = ""
            if variant == "B1_sync_think":
                tr = ab.summarize(res["trigger_samples_ms"])
                tc = ab.summarize(res["trigger_compute_only_ms"])
                extra = (f" | trigger response n={tr['n']} p50={tr['p50']:.4f} p95={tr['p95']:.4f} max={tr['max']:.4f}"
                         f" | trigger compute n={tc['n']} p50={tc['p50']:.4f} | missed slots={res['n_paused_ticks']}")
            ab.log(f"[done rt] {variant} s{seed}: n_actor={a['n']} response p50={a['p50']:.4f} p95={a['p95']:.4f} max={a['max']:.4f} ms"
                   f" | compute p50={c['p50']:.4f} p95={c['p95']:.4f} | slip p50={pa['slip_ms']['p50']:.4f} max={pa['slip_ms']['max']:.4f}"
                   f"{extra} | observed_score={res['observed']['score_mean']:.4f} | {res['run_wall_seconds']}s")
            if variant == "T1_async_bidir":
                cc = res["concurrency"]
                ab.log(f"       T1: rounds={cc['n_rounds']} ticks_inflight={cc['n_ticks_flagged_thinker_inflight']} "
                       f"gpu_overlap={cc['gpu_overlap_ms_total']:.1f}ms/{cc['thinker_gpu_ms_total']:.1f}ms gpu_serialized={cc['gpu_serialized']}")
            runs.append(res)
            s_mid, _ = do_snap(f"after {variant} s{seed}")
            res["snapshot_after_label"] = f"after {variant} s{seed}"
            res["exclusive_at_block_end"] = {"label": res["snapshot_after_label"], "time": s_mid.get("time"),
                                             "mem_mib": s_mid.get("mem_mib"), "util_pct": s_mid.get("util_pct"),
                                             "n_other_python": len(s_mid.get("other_python", [])),
                                             "n_gpu_competitors": len(s_mid.get("gpu_competitors", []))}
            del model
            gc.collect()
            torch.cuda.empty_cache()
    s_end, _ = do_snap("after")
    finished_iso = ab.now_iso()
    wall = time.time() - t_wall0

    # aggregates: realtime response (primary in this exploratory file) + compute-only view
    agg = ab.aggregate(runs, seeds, variants, D=D)
    runs_co = _compute_view(runs, D)
    agg_co = ab.aggregate(runs_co, seeds, variants, D=D)
    supp = ab.supplementary(runs, seeds, variants)
    supp_co = ab.supplementary(runs_co, seeds, variants)
    t1rt = _summarize_rt_runtime(runs, seeds)

    def _verdict(a, label):
        pc = (a.get("criteria", {}) or {}).get("pooled") or {}
        complete = all(v in variants for v in ab.VARIANTS)
        if not complete:
            return {"kind": "post_hoc_exploratory", "label": label, "H3": "INCOMPLETE"}
        return {"kind": "post_hoc_exploratory", "label": label,
                "H3": pc.get("H3_overall"), "pooled": pc.get("H3_pooled"), "per_seed": pc.get("H3_per_seed"),
                "all_seeds_pass": pc.get("H3_all_seeds_pass"),
                "criteria_pooled": {k: pc.get(k) for k in ("t1_p50_le_1.5x_b0", "t1_p95_le_2.0x_b0", "t1_no_Dx_stall",
                                                           "b1_trigger_p50_ge_4x_b0", "t1_ticks_ge_4x_b0_p50",
                                                           "t1_ticks_ge_D_x_b0_p50", "t1_max_over_b0_p50", "decision_rule")}}

    v_rt = _verdict(agg, "H3_realtime_posthoc")
    v_co = _verdict(agg_co, "H3_compute_only_from_realtime_run")
    verdict = {"kind": "post_hoc_exploratory", "post_hoc": True, "preregistered_primary": False,
               "label": "H3_realtime_posthoc", "H3_realtime_posthoc": v_rt.get("H3"),
               "pooled": v_rt.get("pooled"), "per_seed": v_rt.get("per_seed"), "all_seeds_pass": v_rt.get("all_seeds_pass"),
               "criteria_pooled": v_rt.get("criteria_pooled"),
               "preregistered_H3": ref.get("H3", "FAIL"),
               "preregistered_source": "async_dual_bench.json (compute-only formal run, 21:16; untouched)",
               "preregistered_basis": "compute-only response latency, free-running ticks",
               "note": "real-time tick-slot latency is POST-HOC exploratory (requested 21:20 after compute-only H3=FAIL was seen); it does NOT replace or relax the preregistered H3=FAIL."}
    verdict_compute_only = {"kind": "post_hoc_exploratory", "post_hoc": True, "preregistered_primary": False,
                            "label": "H3_compute_only_from_realtime_run", "H3_compute_only": v_co.get("H3"),
                            "pooled": v_co.get("pooled"), "per_seed": v_co.get("per_seed"),
                            "all_seeds_pass": v_co.get("all_seeds_pass"), "criteria_pooled": v_co.get("criteria_pooled"),
                            "preregistered_H3": ref.get("H3", "FAIL"),
                            "note": "compute-only view derived from the same real-time run (actor_compute_ms; B1 trigger=thinker+resume compute); expected FAIL, consistent with the formal compute-only run."}

    gpu_name = torch.cuda.get_device_name(0)
    driver = ""
    try:
        driver = [x.strip() for x in s0.get("gpu_csv", "").split(",")][2]
    except Exception:  # noqa: BLE001
        pass
    meta = {
        "script": "async_dual_bench_realtime.py",
        "driver_in": "async_dual_bench.py helpers (read-only import); async_dual.py model/eval",
        "post_hoc": True, "preregistered_primary": False,
        "post_hoc_requested": "lead/auditor 21:20 after compute-only H3=FAIL was seen; real-time tick-slot response framing is exploratory only",
        "preregistered_evidence": {"file": "async_dual_bench.json", "md": "async_dual_bench.md", "log": "async_dual_bench.log",
                                    "verify": "async_dual_bench_verify.json", "H3": ref.get("H3", "FAIL"),
                                    "copies": "async_dual_bench_compute_only.*", "untouched_by_this_run": True},
        "formal": formal, "tag": args.tag,
        "started": started_iso, "finished": finished_iso, "wall_seconds": round(wall, 2),
        "TICK_MS": tick, "tick_ms": tick, "LEAD_MS": LEAD_MS,
        "real_time": {"tick_ms": tick, "origin": "per episode: origin = perf_counter() + %.1f ms" % LEAD_MS,
                      "alignment": "perf_counter() busy-wait until origin + t*tick_ms before each tick slot",
                      "slot_start_abs": "origin + t*tick_ms", "B0_T1_normal_response": "action_available - slot_start(t) = slip + compute wall",
                      "B1_trigger_response": "action_available(resume tick t+D at slot t+D) - slot_start(t); raw perf_counter difference; includes D*TICK_MS pause slots + resume slip + resume Actor compute; Thinker computes inside pause slots",
                      "B1_t120_resume": "real Actor forward at slot 128 (after busy-wait) on held-out obs (f[:,0], y[:,0]) with fresh belief; not scored; resume_synthetic=True",
                      "raw_timestamps": "per Actor tick: tick_slot_ms, tick_actual_start_ms, tick_action_available_ms (relative to episode origin), slip_ms; per trigger: trigger_slot_start_abs, trigger_actual_start_abs, resume_slot_start_abs, resume_actual_start_abs, action_available_abs (perf_counter seconds)"},
        "config": {"seeds": seeds, "variants": variants, "batch_episodes": B, "T": T, "K": K, "D": D, "tick_ms": tick,
                   "warmup_episodes": args.warmup_episodes, "measured_episodes": args.measured_episodes,
                   "ckpt_pattern": args.ckpt_pattern, "device": "cuda", "pid": os.getpid(),
                   "python": sys.executable, "command": " ".join([Path(sys.executable).name] + sys.argv),
                   "env_seeds": {"measured": "970000+seed", "warmup": "950000+seed"},
                   "actor_stream": "default stream", "t1_thinker_stream": "torch.cuda.Stream() (non-blocking) in dedicated threading.Thread"},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu_name": gpu_name, "driver": driver,
                "platform": platform.platform(), "python": sys.executable,
                "device_properties": {"name": torch.cuda.get_device_properties(0).name,
                                      "total_memory_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1),
                                      "multi_processor_count": torch.cuda.get_device_properties(0).multi_processor_count}},
        "exclusive": {"enforced": not args.allow_shared, "allow_shared": bool(args.allow_shared),
                      "policy": "shared_gpu=False required: no other python* process (Win32_Process) and no other GPU compute app / busy GPU (nvidia-smi); snapshots before, after every (variant, seed), after",
                      "waited_sec": 0, "pre_run_quiet": not bool(comp)},
        "shared_gpu": bool(shared[0]), "other_python_seen": other_seen, "gpu_competitors_seen": gpu_seen,
        "cpu_cotenancy_seen": cpu_seen, "snapshots": snaps, "ckpts": ckpt_meta,
        "latency_definition": {
            "realtime_response_ms": "PRIMARY in this exploratory file: action_available_ts - scheduled slot_start(t), in ms; action_available = perf_counter() right after the Actor end CUDA event sync (logits + argmax complete on Actor stream). = slip_ms + compute_wall_ms. For B1 trigger: action_available at resume tick t+D - slot_start(t) (raw wall-clock difference).",
            "actor_compute_ms": "action_available_ts - actual tick start (perf_counter after busy-wait) = compute wall excluding waiting/slip; free-run compute-only equivalent.",
            "slip_ms": "actual tick start - scheduled slot_start = busy-wait overshoot or previous-tick overrun.",
            "trigger_compute_only_ms": "B1: thinker_ms + actor_resume_ms (mechanism decomposition; excludes D*TICK_MS pause slots).",
            "pct": "numpy.percentile(..., method='linear')",
        },
        "thresholds": dict(ab.THRESH), "percentile_method": "numpy.percentile(a, q, method='linear')",
        "t1_runtime": t1rt,
        "b1_triggers": [t for t in range(T) if t in set(ad.B1_PAUSE_TICKS) and t % K == 0],
        "b1_missed_action_ticks_total": int(sum(r.get("missed_action_ticks", 0) for r in runs if r["variant"] == "B1_sync_think")),
        "b1_paused_tick_positions_total": int(sum(r.get("n_paused_ticks", 0) for r in runs if r["variant"] == "B1_sync_think")),
        "observed_mean": {v: float(np.mean([r["observed"]["score_mean"] for r in runs if r["variant"] == v])) for v in variants if any(r["variant"] == v for r in runs)},
        "file_layout": {"preregistered_primary": "async_dual_bench.json/.md/.log (+ _compute_only.* copies) -- UNTOUCHED, H3=FAIL",
                        "post_hoc_realtime": "async_dual_bench_realtime.json/.md/.log (this file)",
                        "verify_preregistered": "async_dual_bench_verify.py/.json/.log",
                        "verify_realtime": "async_dual_bench_realtime_verify.py/.json/.log"},
    }
    data = {"meta": meta, "preregistered_reference": ref, "runs": runs, "aggregate": agg, "supplementary": supp,
            "runs_compute_only": runs_co, "aggregate_compute_only": agg_co, "supplementary_compute_only": supp_co,
            "verdict": verdict, "verdict_compute_only": verdict_compute_only}
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    ab.log(f"saved {out_path} ({out_path.stat().st_size} bytes)")
    md = build_realtime_report(data)
    md_path.write_text(md, encoding="utf-8")
    ab.log(f"saved {md_path} ({md_path.stat().st_size} bytes)")
    ab.log(f"PREREGISTERED H3 (compute-only formal, untouched) = {ref.get('H3', 'FAIL')}")
    ab.log(f"H3_realtime_posthoc = {verdict.get('H3_realtime_posthoc')} | pooled ratios: T1 p50/B0={ab._ratio(rr.get('t1_p50_over_b0_p50'), 1) if (rr := (agg.get('ratios', {}) or {}).get('pooled', {}) or {}) else None}")
    ab.log(f"H3_compute_only_from_realtime_run = {verdict_compute_only.get('H3_compute_only')} | B1 trigger compute ratio = {ab._ratio(((agg_co.get('ratios', {}) or {}).get('pooled', {}) or {}).get('b1_trigger_p50_over_b0_p50'), 1)}")
    ab.log(f"total {wall:.1f}s | shared_gpu={shared[0]} | other_python={other_seen if other_seen else 'none'} | gpu_competitors={gpu_seen if gpu_seen else 'none'}")
    ab.close_log()
    return 0


if __name__ == "__main__":
    sys.exit(main())

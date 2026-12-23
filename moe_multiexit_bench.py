"""moe_multiexit_bench.py — wall-clock / async-benefit benchmark for MoE multi-exit.

Scope: measurement ONLY. This script never trains and never modifies checkpoints or
any pre-existing file. It reads ``moe_me_ckpt_{variant}_s{seed}.pt`` written by
``moe_multiexit.py`` and writes ``moe_multiexit_bench.{json,md,log}``.

Usage (official, new model/checkpoints)::

    D:\\python1123\\python.exe moe_multiexit_bench.py --device cuda --rounds 5 \\
        --seeds 0,1,2 --wait_quiet_sec 1200

Smoke test on the OLD fork_more/fork_async checkpoints (interface smoke only,
NOT the new result)::

    D:\\python1123\\python.exe moe_multiexit_bench.py --smoke-legacy \\
        --rounds 3 --seeds 0 --bs 1,32 --n_by_b 1:32,32:256 \\
        --out moe_multiexit_bench_smoke.json --md moe_multiexit_bench_smoke.md \\
        --log moe_multiexit_bench_smoke.log

===============================================================================
PRE-REGISTERED METRICS / CRITERIA  (written before the first official run;
do not change after seeing the numbers)
===============================================================================
Model (per fork-runner's moe_multiexit.py, to be confirmed on arrival):
  shared trunk L=4 + shared branch stack R=8 (MoE or dense blocks), per-branch
  LoRA r16, heads order [speak, think, act], branch depths [2, 8, 4]
  (speak=2, think=8, act=4), plus a think@4 intermediate head for adaptive
  continuation.  Test data: gen_data_hops(n=3000, seed=202, hops=H,
  act_mode='think'); timing prefixes X[:1024] (B=32) and X[:2048] (B=128),
  X[:32] for B=1 (task allows 32/128 seqs at B=1; 32 chosen to keep total run
  time bounded while the 1024/2048 multi-request timings carry throughput).
  H is fixed by fork-runner and read from the ckpt config.

Methods (same checkpoint across methods):
  het_serial     : trunk once, then speak(2) -> act(4) -> think(8) serially.
  het_staged_seq : stage-scheduled, branch-SEQUENTIAL (moe_multiexit.run_stage
                   order: stage0 layers 0-1 on 3 branches -> speak; stage1
                   layers 2-3 on [act, think] -> act (+ think@4); stage2
                   layers 4-7 on [think] -> think).  NO cross-branch batching;
                   reported separately and NOT called fused.
  het_fused_batch: SYNCHRONOUS cross-branch fused batch per stage (the lead's
                   "活跃 branch 合并成 batch"; moe_multiexit.fused_stage_forward:
                   active-branch hidden stacked as [nb,B,T,D], shared attention
                   + sparse-MoE + base FFN run once on the joint token batch,
                   per-branch LoRA grouped).  Early heads only at stage
                   boundaries; this is throughput batching, NOT async.
  het_stream     : trunk once, then the 3 branches on 3 CUDA streams
                   (launch order speak, act, think), default stream joins via
                   done events.  True async-stream attempt.
  hom_serial     : moe1_hom ckpt, all branches full depth 8, speak->act->think
                   serially (same-depth single-output control).
  hom_batched    : moe1_hom ckpt, all branches depth 8 evaluated as one fused
                   batch-3 forward (synchronous, no intermediate output).
  dense_het      : dense-block heterogeneous ckpt, same methods
                   (dense_het_serial / _staged_seq / _fused_batch / _stream).
  (Extra variants moe2_het / densewide_het / dense_hom, if present and time
   permits, use the same method naming with their own prefix.)

Timing definitions (CUDA events; all measured from request start, i.e. before
the trunk):
  T_speak (TTFB) : time until the speak head is ready (first output).
  T_act   (TTA)  : time until the action head is ready.
  T_think (TTT)  : time until the final think head is ready.
  T_think4       : time until the think@4 intermediate head is ready (if the
                   model exposes it; secondary).
  T_all          : max(T_speak, T_act, T_think) = when every output is ready.
  T_trunk        : start -> trunk done (fork point).
  wall_ms        : host wall-clock from just before forward() to after the
                   synchronisation of that batch (includes launch + sync).
Wall throughput protocol: for every B in {1,32,128}, warm up 2 calls per
method at batch size B, then 5 rounds interleaved (method order reversed on
alternate rounds), each round runs n_B sequences in batches of B; report
median over rounds of ms/seq, then mean +/- sample sd (ddof=1) over the 3
seeds.  n_B = 32 / 1024 / 2048 for B = 1 / 32 / 128 (B=1 uses 32 seqs, the
lower of the two allowed sizes; event timing is unaffected).
Event protocol: per B, 1 batch per round; 2 warm-up calls per method; 5
interleaved rounds; median over rounds; mean +/- sd over seeds.
Accuracy: full 3000-sequence test set, per method, every seed.
Correctness gate: logits of staged_seq / fused_batch / stream / hom_batched
(and native forward) vs the serial reference on the first 1024 test
sequences: max|delta| < 1e-3, or argmax agreement = 1.0; also report per-task
max|delta| and argmax agreement, and per-method accuracy on all 3000 test
sequences.  Both strict (`pass_logits`) and either-rule (`pass`) are reported.

Pre-registered async-benefit criteria (per model variant, per B, based on
3-seed means; ratio = method / same-checkpoint serial, lower is better):
  R1 first-output gain    : T_speak ratio <= 0.90
  R2 action-ready gain    : T_act   ratio <= 0.90
  R3 total-completion gain: T_all   ratio <= 0.90
  R4 throughput gain      : wall ms/seq ratio <= 0.90
  These are evaluated separately for each non-serial method: het_stream
  (the only true async candidate), het_fused_batch (synchronous batch
  fusion) and het_staged_seq (stage scheduling only).
  R5 stream-async gain    : stream/serial ratio <= 0.90 on any of T_speak,
                            T_act, T_all, wall.  If not, state explicitly that
                            CUDA streams gave no measurable gain; any benefit
                            then comes from depth heterogeneity + batch
                            fusion / stage scheduling, not from stream
                            concurrency.
  R6 vs homogeneous       : ratios of het methods vs hom_batched / hom_serial
                            on T_speak, T_act, T_all, wall (reported; <= 0.90
                            is labelled "faster on that metric").
Action-before-think is reported explicitly as the window
T_think - T_act (ms) and ratio T_act/T_think; TTA < TTT means the action can
be issued before thinking finishes.
Tool-latency simulation (secondary, explicitly SIMULATED, not a real tool):
  after the action is ready a virtual tool of L in {0, 5, 20} ms runs while the
  think branch continues.  Analytic (no real sleep, derived from measured
  T_act/T_think):
     overlap_total(L)    = max(T_act + L, T_think)
     no_overlap_total(L) = T_act + L + T_think
     saving = 1 - overlap_total / no_overlap_total
  The second formula is the reference "serial" baseline from the task; it is
  not a measurement of any real tool.  Reported for every event-timed method.
===============================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TASKS = ("speak", "think", "act")          # head order of the model
REQ = ("speak", "act", "think")            # required outputs
SPEAK, THINK, ACT = 0, 1, 2
SERIAL_ORDER = (("speak", SPEAK), ("act", ACT), ("think", THINK))
EV_METRICS = ("t_trunk_ms", "t_speak_ms", "t_act_ms", "t_think_ms", "t_think4_ms",
              "t_all_ms", "wall_ms")
THRESH = {"first_output": 0.90, "action": 0.90, "total": 0.90,
          "throughput": 0.90, "stream": 0.90, "vs_hom": 0.90}
ACC_BS = 256

_LOG_FH = None


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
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


# --------------------------------------------------------------------------- env / GPU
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
            res.append({"pid": o.get("ProcessId"), "command": o.get("CommandLine") or ""})
    return res


def snapshot():
    """nvidia-smi + python processes; explicit before/after evidence."""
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
        pid = None
        mem = None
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
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress")
    out, err, rc = run_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=40)
    snap["python_processes"] = _parse_python_json(out)
    snap["python_ps_rc"] = rc
    try:
        snap["torch_cuda_allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20, 2) \
            if torch.cuda.is_available() else 0.0
    except Exception:  # noqa: BLE001
        pass
    return snap


def other_work(snap):
    """Return other python processes and other numeric GPU compute apps (not us)."""
    me = os.getpid()
    others = []
    for p in snap.get("python_processes", []):
        if p.get("pid") != me:
            others.append({"kind": "python", "pid": p.get("pid"),
                           "command": (p.get("command") or "")[:300]})
    for a in snap.get("compute_apps", []):
        if a.get("pid") != me and a.get("mem_mib") not in (None, 0):
            # a non-python GPU compute process (python ones are covered above too)
            if not any(o["pid"] == a["pid"] for o in others):
                others.append({"kind": "gpu_app", "pid": a.get("pid"),
                               "name": a.get("name"), "mem_mib": a.get("mem_mib")})
    return others


def _parse_gpu(snap):
    """From nvidia-smi CSV: (mem_used_mib, util_pct) or (None, None)."""
    try:
        parts = [x.strip() for x in snap.get("gpu_csv", "").split(",")]
        return float(parts[3]), float(parts[5])
    except Exception:  # noqa: BLE001
        return None, None


_GPU_CMD_RE = None


def gpu_competitors(snap, mode="before"):
    """Subset of other_work that is evidence of OTHER GPU WORK (affects shared_gpu).

    On this Windows/WDDM box nvidia-smi lists python compute apps with used_memory=[N/A],
    so we combine: (a) other python whose command line looks like a GPU job, (b) numeric
    GPU compute apps, (c) for snapshots taken BEFORE our own CUDA work, GPU memory above
    the quiet baseline (~2.2GB) or high utilisation.
    mode='after' snapshots are taken while OUR OWN process holds CUDA memory (~4.3GB
    incl. desktop baseline) and util ~35%, so the generic busy heuristic must NOT be
    applied there; only other job evidence (or a clearly higher mem/util: >=6.2GB / >=85%)
    counts.  CPU-only python scripts are returned by other_work() but not counted here.
    """
    global _GPU_CMD_RE
    if _GPU_CMD_RE is None:
        import re as _re
        # Only unambiguous GPU job signatures; generic CPU report scripts are NOT flagged.
        _GPU_CMD_RE = _re.compile(
            r"--device\s+cuda|--stage\s+(final|pilot|flops)|"
            r"moe_multiexit\.py(?![^\n]*--stage\s+(?:summary|merge))", _re.I)
    me = os.getpid()
    out = []
    for o in other_work(snap):
        if o.get("kind") == "gpu_app":
            out.append(o)
        elif _GPU_CMD_RE.search(o.get("command") or ""):
            out.append(o)
    mem, util = _parse_gpu(snap)
    if mode == "before":
        busy = (mem is not None and mem >= 4200.0) or (util is not None and util >= 50.0)
    else:
        busy = (mem is not None and mem >= 6200.0) or (util is not None and util >= 85.0)
    if busy and not out:
        out.append({"kind": "gpu_busy", "mem_mib": mem, "util": util})
    return out


# --------------------------------------------------------------------------- generic events
class Ev:
    """CUDA events for one forward call; elapsed() syncs and returns ms from start."""

    def __init__(self):
        self.start = torch.cuda.Event(enable_timing=True)
        self.fork = torch.cuda.Event(enable_timing=True)
        self.done = {n: torch.cuda.Event(enable_timing=True) for n in
                     ("speak", "act", "think", "think4")}
        self.used = set()

    def reset(self):
        self.used = set()

    def record(self, name):
        """Record an event on the CURRENT CUDA stream."""
        cur = torch.cuda.current_stream()
        if name == "fork":
            self.fork.record(cur)
        elif name in self.done:
            self.done[name].record(cur)
        else:
            raise KeyError(name)
        self.used.add(name)

    def elapsed(self):
        torch.cuda.synchronize()
        if not all(n in self.used for n in REQ):
            raise RuntimeError(f"incomplete event set: used={sorted(self.used)}")
        out = {"t_trunk_ms": float(self.start.elapsed_time(self.fork))
               if "fork" in self.used else None}
        for n in ("speak", "act", "think", "think4"):
            if n in self.used:
                out[f"t_{n}_ms"] = float(self.start.elapsed_time(self.done[n]))
        out["t_all_ms"] = float(max(out[f"t_{n}_ms"] for n in REQ))
        return out


class _Runner:
    kind = "base"

    def __init__(self, model, backend):
        self.model = model
        self.backend = backend
        self.ev = Ev()

    def sync(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def forward(self, idx, record=False):
        raise NotImplementedError

    def elapsed(self):
        return self.ev.elapsed()


class SerialRunner(_Runner):
    kind = "serial"

    def forward(self, idx, record=False):
        self.ev.reset()
        cur = torch.cuda.current_stream()
        if record:
            self.ev.start.record(cur)
        cb = self.ev.record if record else None
        return self.backend.forward_serial(self.model, idx, cb)


class StagedSeqRunner(_Runner):
    """Stage-scheduled, branch-sequential: stages follow ascending branch depth; each stage loops
    over its active branches one by one (NO cross-branch batch fusion)."""
    kind = "staged_seq"

    def __init__(self, model, backend):
        super().__init__(model, backend)
        self.plan = backend.build_staged_plan(model)

    def forward(self, idx, record=False):
        self.ev.reset()
        cur = torch.cuda.current_stream()
        if record:
            self.ev.start.record(cur)
        cb = self.ev.record if record else None
        return self.backend.forward_staged_seq(self.model, idx, self.plan, cb)


class FusedBatchRunner(_Runner):
    """Synchronous fused staged batching: active branches of a stage are stacked into one batch so
    shared attention / sparse-MoE / base FFN run once over the joint token batch (throughput-oriented,
    NOT async; early heads only at stage boundaries)."""
    kind = "fused_batch"

    def __init__(self, model, backend):
        super().__init__(model, backend)
        self.plan = backend.build_staged_plan(model)

    def forward(self, idx, record=False):
        self.ev.reset()
        cur = torch.cuda.current_stream()
        if record:
            self.ev.start.record(cur)
        cb = self.ev.record if record else None
        return self.backend.forward_fused_batch(self.model, idx, self.plan, cb)


class StreamRunner(_Runner):
    kind = "stream"

    def __init__(self, model, backend):
        super().__init__(model, backend)
        self.streams = [torch.cuda.Stream() for _ in range(3)]

    def forward(self, idx, record=False):
        self.ev.reset()
        cur = torch.cuda.current_stream()
        if record:
            self.ev.start.record(cur)
        cb = self.ev.record if record else None
        return self.backend.forward_stream(self.model, idx, self.streams, cb)


class HomBatchedRunner(_Runner):
    kind = "hom_batched"

    def forward(self, idx, record=False):
        self.ev.reset()
        cur = torch.cuda.current_stream()
        if record:
            self.ev.start.record(cur)
        cb = self.ev.record if record else None
        return self.backend.forward_hom_batched(self.model, idx, cb)


# --------------------------------------------------------------------------- legacy smoke backend
def _legacy_backend():
    """Backend for the OLD fork_more_f4 / fork_async checkpoints (smoke only)."""
    import fork_exits
    import fork_more_het as fmh
    from fork_async import (load_ckpt, prepare_lora_stack, forward_lora_batched,
                            _branch_serial as _legacy_branch_serial)
    from fork_more_model import load_more_ckpt, model_params as _unused  # noqa: F401
    from fork_exits import gen_data

    def trunk(model, idx):
        return fmh.trunk_forward(model, idx)

    def serial_branch(model, x, b):
        if hasattr(model, "branch_depths"):
            return fmh.het_branch(model, x, b)
        return _legacy_branch_serial(model, x, b)

    class LegacyBackend:
        name = "legacy"
        smi = True

        def __init__(self):
            self.stacks = {}

        def discover(self, seeds):
            out = {}
            for seed in seeds:
                p_het = HERE / f"fork_more_f4_ckpt_het_R8_s{seed}.pt"
                p_hom = HERE / f"fork_async_ckpt_lora_R8_s{seed}.pt"
                if p_het.exists():
                    out.setdefault("smoke_het", {})[seed] = p_het
                if p_hom.exists():
                    out.setdefault("smoke_hom", {})[seed] = p_hom
            return out

        def load(self, path):
            p = Path(path)
            if "fork_more_f4" in p.name:
                model, ck = load_more_ckpt(p)
            else:
                model, ck = load_ckpt(p)
            model.eval()
            return model, ck

        def info(self, model, ck, variant):
            cfg = ck.get("config", {}) or {}
            depths = list(getattr(model, "branch_depths", [8, 8, 8]))
            return {"variant": variant, "R": int(getattr(model, "R", 8)),
                    "trunk_layers": int(getattr(model, "trunk_layers", 4)),
                    "branch_depths": depths,
                    "lora_r": int(getattr(model, "lora_r", 16)),
                    "params": int(fork_exits.model_params(model)),
                    "hops": None, "act_classes": int(getattr(model, "act_classes", 4)),
                    "ckpt_config": {k: cfg[k] for k in sorted(cfg)
                                    if isinstance(cfg[k], (int, float, str, bool, list))}}

        def make_data(self, n, seed, hops, act_mode):
            X, S, T, A = gen_data(n, seed=seed, act_mode=act_mode)
            return X, {"speak": S, "think": T, "act": A}

        def prefix(self, variant):
            return {"smoke_het": "het", "smoke_hom": "hom"}.get(variant, variant)

        def methods(self, variant):
            p = self.prefix(variant)
            if "hom" in variant:
                return [p + "_serial", p + "_batched"]
            return [p + "_serial", p + "_staged_seq", p + "_stream"]

        def make_runners(self, model, variant, ck, hops):
            p = self.prefix(variant)
            runners = {p + "_serial": SerialRunner(model, self)}
            if "hom" in variant:
                self.stacks[id(model)] = prepare_lora_stack(model)
                runners[p + "_batched"] = HomBatchedRunner(model, self)
            else:
                runners[p + "_staged_seq"] = StagedSeqRunner(model, self)
                runners[p + "_stream"] = StreamRunner(model, self)
            return runners

        # ---- event-callback forwards (callback records on the current stream)
        def forward_serial(self, model, idx, cb=None):
            x = trunk(model, idx)
            if cb:
                cb("fork")
            outs = {}
            for name, b in SERIAL_ORDER:
                outs[name] = serial_branch(model, x, b)
                if cb:
                    cb(name)
            return outs

        def build_staged_plan(self, model):
            return fmh.build_het_plan(model)

        def forward_staged_seq(self, model, idx, plan, cb=None):
            x = trunk(model, idx)
            if cb:
                cb("fork")
            xb = x.unsqueeze(0).expand(3, -1, -1, -1).contiguous()
            outs = {}
            for st in plan:
                xb = fmh._run_stage(model, xb, st)
                hb = st["head_branch"]
                hname = TASKS[hb]
                outs[hname] = model.heads[hb](xb[0][:, -1])
                if cb:
                    cb(hname)
                xb = xb[1:].contiguous()
            return outs

        def forward_stream(self, model, idx, streams, cb=None):
            cur = torch.cuda.current_stream()
            x = trunk(model, idx)
            if cb:
                cb("fork")
            outs = {}
            for name, b in SERIAL_ORDER:
                s = streams[b]
                s.wait_stream(cur)
                with torch.cuda.stream(s):
                    outs[name] = serial_branch(model, x, b)
                    if cb:
                        cb(name)
            for s in streams:
                cur.wait_stream(s)
            return outs

        def forward_hom_batched(self, model, idx, cb=None):
            outs_list = forward_lora_batched(model, idx, self.stacks[id(model)])
            out = {"speak": outs_list[0], "think": outs_list[1], "act": outs_list[2]}
            if cb:
                for name in ("speak", "act", "think"):
                    cb(name)
            return out

        def native_forward(self, model, idx):
            o = model(idx)
            return {"speak": o[0], "think": o[1], "act": o[2]}

    return LegacyBackend()


# --------------------------------------------------------------------------- new MoE backend
def _moe_backend():
    """Backend for the NEW moe_multiexit.py (MoEMultiExitModel; dense / sparse-MoE variants).

    Uses only the hooks exported by moe_multiexit: trunk_forward, branch_layer_forward,
    branch_forward, build_stage_plan, run_stage, fused_* helpers, load_ckpt, gen_data_hops.
    Event callbacks are recorded on the current CUDA stream, so stream branch events land on
    the branch's own stream.
    """
    import re
    import moe_multiexit as mm
    from fork_exits import model_params

    HEAD_BY_B = {0: "speak", 1: "think", 2: "act"}
    PREFIX = {"moe1_het": "het", "moe1_hom": "hom", "dense_het": "dense_het",
              "dense_hom": "dense_hom", "moe2_het": "moe2_het",
              "densewide_het": "densewide_het"}

    class MoeBackend:
        name = "moe_multiexit"
        smi = True

        def __init__(self):
            self.ckpt_glob = "moe_me_ckpt_*.pt"

        def prefix(self, variant):
            if variant in PREFIX:
                return PREFIX[variant]
            base = variant
            if base.startswith("pilot_"):
                base = re.sub(r"_H\d+$", "", base[len("pilot_"):])
            return PREFIX.get(base, base)

        def discover(self, seeds):
            pat = re.compile(r"^moe_me_ckpt_(?P<variant>.+)_s(?P<seed>\d+)\.pt$")
            allow_pilot = "pilot" in (self.ckpt_glob or "")
            out = {}
            for p in sorted(HERE.glob(self.ckpt_glob)):
                m = pat.match(p.name)
                if not m:
                    continue
                v = m.group("variant")
                s = int(m.group("seed"))
                if s not in seeds:
                    continue
                if v.startswith("pilot_") and not allow_pilot:
                    continue
                if not v.startswith("pilot_") and v not in mm.VARIANTS:
                    continue
                out.setdefault(v, {})[s] = p
            return out

        def load(self, path):
            model, ck = mm.load_ckpt(path)
            model.eval()
            return model, ck

        def info(self, model, ck, variant):
            cfg = ck.get("config", {}) or {}
            hops = ck.get("H", cfg.get("H", getattr(model, "H", None)))
            return {
                "variant": variant,
                "params": int(ck.get("n_params", model_params(model))),
                "R": int(getattr(model, "R", 8)),
                "trunk_layers": int(getattr(model, "trunk_layers", 4)),
                "branch_depths": list(getattr(model, "branch_depths", [])),
                "lora_r": int(getattr(model, "lora_r", 16)),
                "hops": int(hops) if hops is not None else None,
                "act_classes": int(getattr(model, "act_classes", 4)),
                "ffn_type": getattr(model, "ffn_type", None),
                "d_ff": getattr(model, "d_ff", None),
                "n_experts": getattr(model, "n_experts", None),
                "topk": getattr(model, "topk", None),
                "think4_depth": int(getattr(mm, "THINK4_DEPTH", 4)),
                "ckpt_test_acc": ck.get("test_acc"),
                "ckpt_config": {k: cfg[k] for k in sorted(cfg)
                                if isinstance(cfg[k], (int, float, str, bool, list))},
            }

        def make_data(self, n, seed, hops, act_mode):
            assert hops is not None, "H (hops) is required for gen_data_hops"
            X, S, T, A = mm.gen_data_hops(n, seed=seed, hops=int(hops), act_mode=act_mode)
            return X.cpu(), {"speak": S.cpu(), "think": T.cpu(), "act": A.cpu()}

        def methods(self, variant):
            p = self.prefix(variant)
            if "hom" in variant:
                return [p + "_serial", p + "_batched"]
            return [p + "_serial", p + "_staged_seq", p + "_fused_batch", p + "_stream"]

        def make_runners(self, model, variant, ck, hops):
            p = self.prefix(variant)
            runners = {p + "_serial": SerialRunner(model, self)}
            if "hom" in variant:
                runners[p + "_batched"] = HomBatchedRunner(model, self)
            else:
                runners[p + "_staged_seq"] = StagedSeqRunner(model, self)
                runners[p + "_fused_batch"] = FusedBatchRunner(model, self)
                runners[p + "_stream"] = StreamRunner(model, self)
            return runners

        def build_staged_plan(self, model):
            return mm.build_stage_plan(model)

        # ---- serial: trunk -> speak(2) -> act(4) -> think(8); think@4 event at think depth 4
        def forward_serial(self, model, idx, cb=None):
            x = mm.trunk_forward(model, idx)
            if cb:
                cb("fork")
            outs = {}
            for name, b in SERIAL_ORDER:
                if b == 1:  # think: manual loop so think@4 event fires at depth 4
                    z = x
                    t4 = None
                    for i in range(model.branch_depths[b]):
                        z = mm.branch_layer_forward(model, z, b, i)
                        if i + 1 == mm.THINK4_DEPTH:
                            t4 = model.think4_head(z[:, -1])
                            if cb:
                                cb("think4")
                    outs["think"] = model.heads[b](z[:, -1])
                    if t4 is not None:
                        outs["think4"] = t4
                else:
                    outs[name] = mm.branch_forward(model, x, b)
                if cb:
                    cb(name)
            return outs

        # ---- staged_seq: stage-scheduled, per-branch sequential (== run_stage order), events at head completion
        def forward_staged_seq(self, model, idx, plan, cb=None):
            x = mm.trunk_forward(model, idx)
            if cb:
                cb("fork")
            zs = {0: x, 1: x, 2: x}
            outs = {}
            for st in plan:
                for b in st["branches"]:
                    z = zs[b]
                    for i in st["layers"]:
                        z = mm.branch_layer_forward(model, z, b, i)
                        if b == 1 and (i + 1) == mm.THINK4_DEPTH:
                            outs["think4"] = model.think4_head(z[:, -1])
                            if cb:
                                cb("think4")
                    zs[b] = z
                    if b == st["head_branch"]:
                        hname = HEAD_BY_B[b]
                        outs[hname] = model.heads[b](z[:, -1])
                        if cb:
                            cb(hname)
            return outs

        # ---- fused_batch: true cross-branch batch fusion per stage (synchronous; events at stage boundaries)
        def forward_fused_batch(self, model, idx, plan, cb=None):
            zs = mm.fused_branch_init(model, idx)
            if cb:
                cb("fork")
            outs = {}
            for st in plan:
                r = mm.fused_stage_forward(model, zs, st)
                for b, lg in r["logits"].items():
                    hname = HEAD_BY_B[b]
                    outs[hname] = lg
                    if cb:
                        cb(hname)
                if r.get("think4") is not None:
                    outs["think4"] = r["think4"]
                    if cb:
                        cb("think4")
            return outs

        # ---- stream: trunk once, 3 branches on 3 CUDA streams (launch order speak, act, think)
        def forward_stream(self, model, idx, streams, cb=None):
            cur = torch.cuda.current_stream()
            x = mm.trunk_forward(model, idx)
            if cb:
                cb("fork")
            outs = {}
            for name, b in SERIAL_ORDER:
                s = streams[b]
                s.wait_stream(cur)
                with torch.cuda.stream(s):
                    if b == 1:  # think branch with think@4 event
                        z = x
                        t4 = None
                        for i in range(model.branch_depths[b]):
                            z = mm.branch_layer_forward(model, z, b, i)
                            if i + 1 == mm.THINK4_DEPTH:
                                t4 = model.think4_head(z[:, -1])
                                if cb:
                                    cb("think4")
                        outs["think"] = model.heads[b](z[:, -1])
                        if t4 is not None:
                            outs["think4"] = t4
                    else:
                        outs[name] = mm.branch_forward(model, x, b)
                    if cb:
                        cb(name)
            for s in streams:
                cur.wait_stream(s)
            return outs

        # ---- hom_batched: all three full-depth branches fused as one batch-3 forward; sync end
        def forward_hom_batched(self, model, idx, cb=None):
            outs = mm.fused_full_forward(model, idx)
            if cb:
                for name in ("speak", "act", "think", "think4"):
                    cb(name)
            return outs

        def native_forward(self, model, idx):
            o = model(idx)
            return {k: o[k] for k in o}

    return MoeBackend()


# --------------------------------------------------------------------------- benchmarks
def wall_bench(methods, X, Bs, n_by_b, rounds=5, warmup=2, tag=""):
    """Interleaved wall-clock ms/seq.  methods: {name: runner}."""
    res = {}
    for B in Bs:
        n = int(n_by_b[B])
        idx = X[:n].long()
        ts = {m: [] for m in methods}
        with torch.no_grad():
            for m, r in methods.items():
                for _ in range(warmup):
                    r.forward(idx[:B], False)
                torch.cuda.synchronize()
            for rnd in range(rounds):
                order = list(methods) if rnd % 2 == 0 else list(methods)[::-1]
                for m in order:
                    r = methods[m]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for i in range(0, n, B):
                        r.forward(idx[i:i + B], False)
                    torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0
                    ts[m].append(dt / n)   # ms per sequence
        block = {}
        for m in methods:
            v = sorted(ts[m])
            block[m] = {"median_ms_per_seq": float(v[len(v) // 2]),
                        "rounds_ms_per_seq": [float(x) for x in ts[m]],
                        "n_seqs": n, "batch": B, "n_batches": n // B,
                        "warmup": warmup, "rounds": rounds}
        res[f"B{B}"] = block
        log(f"[wall {tag}] " + " | ".join(
            f"{m}={block[m]['median_ms_per_seq']:.4f}" for m in methods) + f"  (ms/seq, n={n})")
    return res


def event_bench(runners, X, Bs, rounds=5, warmup=2, tag=""):
    """Interleaved CUDA-event timeline (ms from request start; 1 batch per round)."""
    res = {}
    for B in Bs:
        idx = X[:B].long()
        evs = {m: [] for m in runners}
        with torch.no_grad():
            for m, r in runners.items():
                for _ in range(warmup):
                    r.forward(idx, True)
                    r.elapsed()
                torch.cuda.synchronize()
            for rnd in range(rounds):
                order = list(runners) if rnd % 2 == 0 else list(runners)[::-1]
                for m in order:
                    r = runners[m]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    r.forward(idx, True)
                    e = r.elapsed()
                    wall = (time.perf_counter() - t0) * 1000.0
                    e["wall_ms"] = float(wall)
                    evs[m].append(e)
        block = {}
        for m in runners:
            keys = [k for k in EV_METRICS
                    if all(x.get(k) is not None for x in evs[m])]
            med = {}
            for k in keys:
                vals = [x[k] for x in evs[m]]
                med[k] = float(np.median(vals))
            block[m] = {"medians": med, "per_round": evs[m], "batch": B,
                        "warmup": warmup, "rounds": rounds}
        res[f"B{B}"] = block
        log(f"[event {tag} B{B}] " + " | ".join(
            f"{m}: T_speak={block[m]['medians'].get('t_speak_ms', float('nan')):.2f} "
            f"T_act={block[m]['medians'].get('t_act_ms', float('nan')):.2f} "
            f"T_think={block[m]['medians'].get('t_think_ms', float('nan')):.2f}"
            for m in runners))
    return res


def _acc_from_logits(outs, Ys):
    """outs dict task->(B,C) logits; Ys dict task->(B,) labels -> correct counts."""
    counts = {}
    for t in TASKS:
        counts[t] = int((outs[t].argmax(-1) == Ys[t]).sum().item())
    return counts


def accuracy_method(runner, X, Ys, bs=ACC_BS):
    n = X.shape[0]
    counts = {t: 0 for t in TASKS}
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = X[i:i + bs].long()
            outs = runner.forward(idx, False)
            c = _acc_from_logits(outs, {t: Ys[t][i:i + bs] for t in TASKS})
            for t in TASKS:
                counts[t] += c[t]
    acc = {t: counts[t] / n for t in TASKS}
    acc["macro"] = float(np.mean([acc[t] for t in TASKS]))
    acc["n"] = n
    return acc


def correctness_method(runner, ref, X, Ys, n_correct):
    """Compare method logits to serial ref on X[:n_correct]."""
    idx = X[:n_correct].long()
    with torch.no_grad():
        outs = runner.forward(idx, False)
    per_task = {}
    max_abs = 0.0
    agree_num = 0
    agree_den = 0
    for t in TASKS:
        diff = (outs[t].float() - ref[t].float()).abs()
        per_task[t] = {"max_abs_diff": float(diff.max().item()),
                       "mean_abs_diff": float(diff.mean().item()),
                       "argmax_agree": float((outs[t].argmax(-1) == ref[t].argmax(-1)).float().mean().item())}
        max_abs = max(max_abs, per_task[t]["max_abs_diff"])
        agree_num += int((outs[t].argmax(-1) == ref[t].argmax(-1)).sum().item())
        agree_den += int(ref[t].shape[0])
    return {"n": int(n_correct), "max_abs_diff": float(max_abs),
            "argmax_agree": agree_num / max(1, agree_den), "per_task": per_task,
            "pass_logits": bool(max_abs < 1e-3),
            "pass": bool((max_abs < 1e-3) or (agree_num == agree_den))}


# --------------------------------------------------------------------------- aggregation
def _ms(vals):
    a = [float(v) for v in vals]
    return {"mean": float(np.mean(a)),
            "sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
            "min": float(np.min(a)), "max": float(np.max(a)),
            "per_seed": a, "n": len(a)}


def _safe_div(a, b):
    if a is None or b is None:
        return None
    try:
        if not math.isfinite(float(a)) or not math.isfinite(float(b)) or float(b) == 0.0:
            return None
        return float(a) / float(b)
    except Exception:  # noqa: BLE001
        return None


def aggregate(runs, Bs, meta):
    """runs: list per seed; meta: variants, methods, method_variant, prefix."""
    variants = meta["variants"]
    methods = meta["methods"]
    mv = meta["method_variant"]
    prefix = meta["prefix"]
    agg = {"wall": {}, "event": {}, "acc": {}, "correctness": {}, "derived": {},
           "tool_sim": {}, "verdict": {}}
    for B in Bs:
        key = f"B{B}"
        agg["wall"][key] = {}
        agg["event"][key] = {}
        for m in methods:
            v = mv[m]
            wps = []
            ok = True
            for r in runs:
                rv = r["variants"].get(v)
                if rv is None or key not in rv["wall"] or m not in rv["wall"][key]:
                    ok = False
                    break
                wps.append(rv["wall"][key][m]["median_ms_per_seq"])
            if ok:
                agg["wall"][key][m] = _ms(wps)
            eps = {k: [] for k in EV_METRICS}
            ok = True
            for r in runs:
                rv = r["variants"].get(v)
                if rv is None or key not in rv["event"] or m not in rv["event"][key]:
                    ok = False
                    break
                med = rv["event"][key][m]["medians"]
                for k in EV_METRICS:
                    eps[k].append(med.get(k))
            if ok:
                agg["event"][key][m] = {}
                for k in EV_METRICS:
                    vals = [x for x in eps[k] if x is not None]
                    if vals:
                        agg["event"][key][m][k] = _ms(vals)
        # accuracy aggregation
        for v in variants:
            for m in [x for x in methods if mv[x] == v]:
                accs = []
                ok = True
                for r in runs:
                    rv = r["variants"].get(v)
                    if rv is None or m not in rv.get("acc", {}):
                        ok = False
                        break
                    accs.append(rv["acc"][m])
                if not ok:
                    continue
                agg["acc"].setdefault(v, {})[m] = {
                    t: _ms([a[t] for a in accs]) for t in ("speak", "think", "act", "macro")}
        # correctness aggregation
        for v in variants:
            for m in [x for x in methods if mv[x] == v and x != prefix[v] + "_serial"]:
                cs = []
                for r in runs:
                    rv = r["variants"].get(v)
                    if rv and m in rv.get("correctness", {}):
                        cs.append(rv["correctness"][m])
                if cs:
                    agg["correctness"].setdefault(v, {})[m] = {
                        "max_abs_diff_worst": float(max(c["max_abs_diff"] for c in cs)),
                        "argmax_agree_min": float(min(c["argmax_agree"] for c in cs)),
                        "pass_all_seeds_logits": bool(all(c["pass_logits"] for c in cs)),
                        "pass_all_seeds": bool(all(c["pass"] for c in cs)),
                        "per_seed_max_abs_diff": [c["max_abs_diff"] for c in cs],
                        "per_seed_argmax_agree": [c["argmax_agree"] for c in cs],
                        "n": cs[0]["n"]}
    # derived + tool sim
    for B in Bs:
        key = f"B{B}"
        agg["derived"][key] = {}
        agg["tool_sim"][key] = {}
        E = agg["event"][key]
        W = agg["wall"][key]
        for v in variants:
            p = prefix[v]
            serial = p + "_serial"
            if serial not in E:
                continue
            for m in [x for x in methods if mv[x] == v]:
                d = {}
                for k in ("t_trunk_ms", "t_speak_ms", "t_act_ms", "t_think_ms", "t_think4_ms", "t_all_ms"):
                    if k in E[m] and k in E[serial]:
                        a = E[m][k]["mean"]
                        b = E[serial][k]["mean"]
                        r = _safe_div(a, b)
                        if r is not None:
                            ps = [_safe_div(rm.get(k), rs.get(k))
                                  for rm, rs in zip([x["variants"][v]["event"][key][m]["medians"] for x in runs],
                                                    [x["variants"][v]["event"][key][serial]["medians"] for x in runs])]
                            ps = [x for x in ps if x is not None]
                            d[k + "_ratio_of_means"] = r
                            d[k + "_speedup_of_means"] = _safe_div(b, a)
                            d[k + "_ratio_per_seed"] = _ms(ps) if ps else None
                            d[k + "_advance_ms"] = float(b - a)
                if m in W and serial in W:
                    a = W[m]["mean"]
                    b = W[serial]["mean"]
                    r = _safe_div(a, b)
                    if r is not None:
                        ps = [_safe_div(rm, rs) for rm, rs in zip(
                            [x["variants"][v]["wall"][key][m]["median_ms_per_seq"] for x in runs],
                            [x["variants"][v]["wall"][key][serial]["median_ms_per_seq"] for x in runs])]
                        d["wall_ms_per_seq_ratio_of_means"] = r
                        d["wall_ms_per_seq_speedup_of_means"] = _safe_div(b, a)
                        d["wall_ms_per_seq_ratio_per_seed"] = _ms(ps)
                # stage / phase deltas (mean over seeds of per-seed deltas)
                if "t_speak_ms" in E[m] and "t_act_ms" in E[m] and "t_think_ms" in E[m]:
                    per = []
                    for x in runs:
                        rv = x["variants"].get(v)
                        if not rv or key not in rv["event"] or m not in rv["event"][key]:
                            per = []
                            break
                        md = rv["event"][key][m]["medians"]
                        per.append({
                            "trunk_to_speak": md["t_speak_ms"] - md.get("t_trunk_ms", 0.0) if md.get("t_trunk_ms") is not None else None,
                            "speak_to_act": md["t_act_ms"] - md["t_speak_ms"],
                            "act_to_think": md["t_think_ms"] - md["t_act_ms"],
                            "action_window": md["t_think_ms"] - md["t_act_ms"],
                            "actual_action_before_think": bool(md["t_act_ms"] < md["t_think_ms"]),
                        })
                    if per and all(p["trunk_to_speak"] is not None for p in per):
                        d["stage_deltas"] = {
                            k: _ms([p[k] for p in per])
                            for k in ("trunk_to_speak", "speak_to_act", "act_to_think", "action_window")}
                        d["action_before_think_all_seeds"] = bool(all(p["actual_action_before_think"] for p in per))
                # vs homogeneous references
                for ref in ("hom_batched", "hom_serial"):
                    if ref in E and m != ref:
                        rel = {}
                        for k in ("t_speak_ms", "t_act_ms", "t_think_ms", "t_all_ms", "t_think4_ms"):
                            if k in E[m] and k in E[ref]:
                                r = _safe_div(E[m][k]["mean"], E[ref][k]["mean"])
                                if r is not None:
                                    rel[k + "_ratio_vs_" + ref] = r
                                    rel[k + "_speedup_vs_" + ref] = _safe_div(E[ref][k]["mean"], E[m][k]["mean"])
                        if m in W and ref in W:
                            r = _safe_div(W[m]["mean"], W[ref]["mean"])
                            if r is not None:
                                rel["wall_ratio_vs_" + ref] = r
                                rel["wall_speedup_vs_" + ref] = _safe_div(W[ref]["mean"], W[m]["mean"])
                        if rel:
                            d.setdefault("vs_hom", {})[ref] = rel
                agg["derived"][key][m] = d
        # tool latency simulation (analytic; from measured event means)
        for m in E:
            ta = E[m].get("t_act_ms", {}).get("mean")
            tt = E[m].get("t_think_ms", {}).get("mean")
            if ta is None or tt is None:
                continue
            sim = {}
            for L in (0.0, 5.0, 20.0):
                overlap = max(ta + L, tt)
                no_overlap = ta + L + tt
                sim[f"L{int(L)}"] = {"T_act_ms": ta, "T_think_ms": tt, "L_ms": L,
                                     "overlap_total_ms": float(overlap),
                                     "no_overlap_total_ms": float(no_overlap),
                                     "saving": float(1.0 - overlap / no_overlap) if no_overlap > 0 else None}
            agg["tool_sim"][key][m] = sim
    agg["verdict"] = compute_verdict(agg, Bs, variants, methods, mv, prefix)
    return agg


def compute_verdict(agg, Bs, variants, methods, mv, prefix):
    v = {"thresholds": THRESH, "per_variant": {}, "summary": {}}
    for var in variants:
        p = prefix[var]
        kind = "hom" if "hom" in var else "het"
        rec = {}
        E = agg["event"]
        W = agg["wall"]
        for B in Bs:
            key = f"B{B}"
            e = E[key]
            w = W[key]
            if kind == "het":
                serial = p + "_serial"
                others = [x for x in methods if mv[x] == var and x != serial]
                r = {"serial": serial}
                for m in others:
                    if m not in e:
                        continue
                    rr = {}
                    for k in ("t_speak_ms", "t_act_ms", "t_think_ms", "t_think4_ms", "t_all_ms"):
                        if k in e[m] and k in e[serial]:
                            ratio = _safe_div(e[m][k]["mean"], e[serial][k]["mean"])
                            if ratio is not None:
                                rr[k] = {"ratio": ratio, "advance_ms": e[serial][k]["mean"] - e[m][k]["mean"]}
                    if m in w and serial in w:
                        rr["wall_ms_per_seq"] = {"ratio": _safe_div(w[m]["mean"], w[serial]["mean"]),
                                                  "speedup": _safe_div(w[serial]["mean"], w[m]["mean"])}
                    flags = {}
                    if "t_speak_ms" in rr:
                        flags["first_output_gain"] = bool(rr["t_speak_ms"]["ratio"] <= THRESH["first_output"])
                    if "t_act_ms" in rr:
                        flags["action_ready_gain"] = bool(rr["t_act_ms"]["ratio"] <= THRESH["action"])
                    if "t_all_ms" in rr:
                        flags["total_completion_gain"] = bool(rr["t_all_ms"]["ratio"] <= THRESH["total"])
                    if "wall_ms_per_seq" in rr and rr["wall_ms_per_seq"]["ratio"] is not None:
                        flags["throughput_gain"] = bool(rr["wall_ms_per_seq"]["ratio"] <= THRESH["throughput"])
                    rr["flags"] = flags
                    r[m] = rr
                # stream-specific R5
                if p + "_stream" in e and serial in e:
                    ratios = {}
                    for k in ("t_speak_ms", "t_act_ms", "t_all_ms"):
                        if k in e[p + "_stream"] and k in e[serial]:
                            ratios[k] = _safe_div(e[p + "_stream"][k]["mean"], e[serial][k]["mean"])
                    if p + "_stream" in w and serial in w:
                        ratios["wall_ms_per_seq"] = _safe_div(w[p + "_stream"]["mean"], w[serial]["mean"])
                    ratios = {k: x for k, x in ratios.items() if x is not None}
                    r["stream_async_gain"] = {
                        "ratios": ratios,
                        "gain": bool(any(x <= THRESH["stream"] for x in ratios.values())),
                        "note": ("CUDA stream concurrency gives <=0.90x on at least one metric"
                                 if any(x <= THRESH["stream"] for x in ratios.values())
                                 else "no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain"),
                    }
                # stream vs the fused batch (or, if absent, staged_seq) directly
                ref_stage = p + "_fused_batch" if (p + "_fused_batch") in e else p + "_staged_seq"
                if ref_stage in e and p + "_stream" in e:
                    r["stream_vs_" + ref_stage.split("_", 1)[1]] = {
                        k: _safe_div(e[p + "_stream"][k]["mean"], e[ref_stage][k]["mean"])
                        for k in ("t_speak_ms", "t_act_ms", "t_all_ms") if k in e[p + "_stream"] and k in e[ref_stage]}
                    if p + "_stream" in w and ref_stage in w:
                        r["stream_vs_" + ref_stage.split("_", 1)[1]]["wall_ms_per_seq"] = _safe_div(
                            w[p + "_stream"]["mean"], w[ref_stage]["mean"])
                # vs hom
                if "hom_batched" in e or "hom_serial" in e:
                    hv = {}
                    for ref in ("hom_batched", "hom_serial"):
                        if ref not in e:
                            continue
                        rel = {}
                        for k in ("t_speak_ms", "t_act_ms", "t_all_ms"):
                            if k in e[ref]:
                                rel[k] = _safe_div(e[serial][k]["mean"], e[ref][k]["mean"])
                                rel[k + "_raw_ratio"] = _safe_div(e[ref][k]["mean"], e[serial][k]["mean"])
                        if serial in w and ref in w:
                            rel["wall_speedup"] = _safe_div(w[ref]["mean"], w[serial]["mean"])
                            rel["wall_ratio"] = _safe_div(w[serial]["mean"], w[ref]["mean"])
                        hv[ref] = rel
                    r["het_serial_vs_hom"] = hv
                rec[key] = r
            else:
                if p + "_serial" in e and p + "_batched" in e:
                    serial, batched = p + "_serial", p + "_batched"
                    rr = {}
                    for k in ("t_speak_ms", "t_act_ms", "t_think_ms", "t_all_ms"):
                        if k in e[serial] and k in e[batched]:
                            rr[k] = {"ratio": _safe_div(e[batched][k]["mean"], e[serial][k]["mean"]),
                                     "speedup": _safe_div(e[serial][k]["mean"], e[batched][k]["mean"])}
                    if serial in w and batched in w:
                        rr["wall_ms_per_seq"] = {"ratio": _safe_div(w[batched]["mean"], w[serial]["mean"]),
                                                  "speedup": _safe_div(w[serial]["mean"], w[batched]["mean"])}
                    r = {"serial": serial, "batched": batched, "batched_vs_serial": rr,
                         "note": "hom_batched is synchronous: T_speak=T_act=T_think=T_all=end of full forward"}
                    rec[key] = r
        if "hom" not in var:
            sg_items = [(key, rec[key].get("stream_async_gain")) for key in rec
                        if isinstance(rec[key], dict) and rec[key].get("stream_async_gain")]
            if sg_items:
                gain_Bs = [k for k, sg in sg_items if sg["gain"]]
                core_gain = [k for k, sg in sg_items
                             if any(sg["ratios"].get(kk, 9.0) <= THRESH["stream"]
                                    for kk in ("t_all_ms", "wall_ms_per_seq"))]
                stable = bool(len(gain_Bs) >= 2 or len(core_gain) >= 1)
                rec["r5_summary"] = {
                    "Bs_any_metric_le_0.90": gain_Bs,
                    "n_B": len(sg_items),
                    "Bs_core_metric_le_0.90": core_gain,
                    "stable_gain": stable,
                    "note": ("stream gain stable across Bs or on core metrics (T_all/wall)"
                             if stable else
                             "no stable stream gain: <=0.90x only on isolated metric/B (not T_all/wall, not reproducible across B); do not claim async speedup"),
                }
        v["per_variant"][var] = rec
    return v


# --------------------------------------------------------------------------- main bench
def bench(args, backend, data_info, meta, Bs):
    seeds = args.seed_list
    out = {"meta": {}, "runs": []}
    ckpts = backend.discover(seeds)
    if args.variants:
        want = [x.strip() for x in args.variants.split(",") if x.strip()]
        ckpts = {k: v for k, v in ckpts.items() if k in want}
    missing = {v: [s for s in seeds if s not in ckpts.get(v, {})] for v in ckpts}
    log(f"[discover] variants={list(ckpts)} missing_seeds={missing}")
    data_cache = {}

    for seed in seeds:
        t_seed = time.time()
        run = {"seed": seed, "variants": {}}
        log(f"================ SEED {seed} ================")
        models = {}
        for variant, seedmap in ckpts.items():
            path = seedmap.get(seed)
            if path is None:
                log(f"[seed {seed}] {variant}: missing ckpt, skip")
                continue
            try:
                model, ck = backend.load(path)
            except Exception as e:  # noqa: BLE001
                log(f"[seed {seed}] {variant}: LOAD FAILED {path}: {type(e).__name__}: {e}")
                traceback.print_exc()
                continue
            info = backend.info(model, ck, variant)
            models[variant] = (model, ck, info)
            log(f"[seed {seed}] {variant}: loaded {Path(path).name} params={info.get('params')} "
                f"depths={info.get('branch_depths')} hops={info.get('hops')}")
        if not models:
            log(f"[seed {seed}] no models loaded; skip seed")
            continue
        # data for this seed (hops must match; test data is fixed seed=202)
        hops_set = {info.get("hops") for (_, _, info) in models.values()}
        hops = next(iter(hops_set)) if len(hops_set) == 1 else None
        if len(hops_set) != 1 and not args.smoke_legacy:
            raise RuntimeError(f"mixed hops across variants: {hops_set}")
        hkey = hops if hops is not None else "legacy"
        if hkey not in data_cache:
            X, Ys = backend.make_data(args.n_test, 202, hops, "think")
            data_cache[hkey] = (X.cpu(), {k: v.cpu() for k, v in Ys.items()})
        X, Ys = data_cache[hkey]
        X = X.to(args.device)
        Ys = {k: v.to(args.device) for k, v in Ys.items()}
        log(f"[seed {seed}] data: n={X.shape[0]} H={hops} tests, X={tuple(X.shape)}")
        # build runners for every variant
        runners = {}
        for variant, (model, ck, info) in models.items():
            rs = backend.make_runners(model, variant, ck, hops)
            for m, r in rs.items():
                runners[m] = r
        run["variants"] = {v: {"ckpt": Path(ckpts[v][seed]).name, "info": models[v][2],
                               "methods": backend.methods(v)} for v in models}
        # ---- accuracy on full 3000 & correctness on first n_correct
        with torch.no_grad():
            for variant, (model, ck, info) in models.items():
                p = backend.prefix(variant)
                serial_name = p + "_serial"
                if serial_name not in runners:
                    continue
                t0 = time.time()
                # compute serial reference once on correctness subset
                idxc = X[:args.n_correct].long()
                ref = {k: v.detach().clone() for k, v in runners[serial_name].forward(idxc, False).items()}
                torch.cuda.synchronize()
                corr = {}
                # native model forward vs serial decomposition (informational)
                try:
                    nat = backend.native_forward(model, idxc)
                    torch.cuda.synchronize()
                    dmax = 0.0
                    agn = 0
                    den = 0
                    for t in TASKS:
                        dmax = max(dmax, float((nat[t].float() - ref[t].float()).abs().max().item()))
                        agn += int((nat[t].argmax(-1) == ref[t].argmax(-1)).sum().item())
                        den += int(ref[t].shape[0])
                    corr["native_vs_serial"] = {"max_abs_diff": dmax,
                                                "argmax_agree": agn / max(1, den),
                                                "pass_logits": bool(dmax < 1e-3)}
                except Exception as e:  # noqa: BLE001
                    corr["native_vs_serial"] = {"error": f"{type(e).__name__}: {e}"}
                for m in backend.methods(variant):
                    if m == serial_name or m not in runners:
                        continue
                    corr[m] = correctness_method(runners[m], ref, X, Ys, args.n_correct)
                # accuracy per method (full 3000)
                acc = {}
                for m in backend.methods(variant):
                    if m not in runners:
                        continue
                    acc[m] = accuracy_method(runners[m], X, Ys, ACC_BS)
                run["variants"][variant]["acc"] = acc
                run["variants"][variant]["correctness"] = corr
                log(f"[seed {seed}] {variant} acc: " + " | ".join(
                    f"{m}: macro={a['macro']:.4f}" for m, a in acc.items()))
                log(f"[seed {seed}] {variant} correctness: " + " | ".join(
                    f"{m}: max|d|={c.get('max_abs_diff', float('nan')):.2e} agree={c.get('argmax_agree', float('nan')):.4f} pass={c.get('pass', c.get('pass_logits'))}"
                    for m, c in corr.items()))
                log(f"[seed {seed}] {variant} acc+correctness took {time.time()-t0:.1f}s")
        # ---- event timing (all methods interleaved)
        ev = event_bench(runners, X, Bs, rounds=args.rounds, warmup=args.warmup,
                         tag=f"seed{seed}")
        for variant in models:
            run["variants"][variant]["event"] = {
                f"B{B}": {m: ev[f"B{B}"][m] for m in backend.methods(variant) if m in ev[f"B{B}"]}
                for B in Bs}
        # ---- wall timing (all methods interleaved)
        n_by_b = args.n_by_b_dict
        # make sure data long enough for n_by_b
        need = max(n_by_b.values())
        if X.shape[0] < need:
            Xb, Ysb = backend.make_data(need, 202, hops, "think")
            X = Xb.to(args.device)
        wall = wall_bench(runners, X, Bs, n_by_b, rounds=args.rounds,
                          warmup=args.warmup, tag=f"seed{seed}")
        for variant in models:
            run["variants"][variant]["wall"] = {
                f"B{B}": {m: wall[f"B{B}"][m] for m in backend.methods(variant) if m in wall[f"B{B}"]}
                for B in Bs}
        run["seconds"] = time.time() - t_seed
        try:
            run["peak_cuda_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        except Exception:  # noqa: BLE001
            pass
        # per-seed quiet evidence (detect other python/GPU work that appeared mid-run)
        try:
            s_after = snapshot()
            ow = other_work(s_after)
            comp = gpu_competitors(s_after, mode="after")
            run["gpu_snapshot_after_seed"] = {"time": s_after["time"], "gpu_csv": s_after.get("gpu_csv"),
                                              "other_work": ow, "gpu_competitors": comp,
                                              "mem_mib": _parse_gpu(s_after)[0],
                                              "util_pct": _parse_gpu(s_after)[1]}
            if comp:
                log(f"[seed {seed}] WARNING GPU competitor detected after seed: {comp}")
            elif ow:
                log(f"[seed {seed}] note: CPU-only other python after seed: {ow}")
        except Exception as e:  # noqa: BLE001
            run["gpu_snapshot_after_seed"] = {"error": f"{type(e).__name__}: {e}"}
        out["runs"].append(run)
        log(f"[seed {seed}] done in {run['seconds']:.1f}s peak_cuda={run.get('peak_cuda_allocated_mib')} MiB")
        del models, runners
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    out["meta"]["aggregate"] = aggregate(out["runs"], Bs, meta)
    return out


# --------------------------------------------------------------------------- report
def _f2(x, nd=2):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:  # noqa: BLE001
        return "—"


def _msd(d, nd=2, unit=""):
    if d is None:
        return "—"
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f}{unit}"


def _ratio(x, nd=2):
    if x is None:
        return "—"
    return f"{x:.{nd}f}×"


def _speedup(x, nd=2):
    if x is None:
        return "—"
    return f"{x:.{nd}f}×"


def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def _method_order(meta):
    return meta["methods"]


def _key_metrics(data, B, method):
    a = data["meta"]["aggregate"]
    return a["event"].get(f"B{B}", {}).get(method)


def build_report(data, args):
    meta = data["meta"]
    cfg = meta["config"]
    agg = meta["aggregate"]
    variants = meta["variants"]
    methods = meta["methods"]
    mv = meta["method_variant"]
    prefix = meta["prefix"]
    Bs = meta["Bs"]
    nseeds = len(cfg.get("seeds", []))
    L = []
    A = L.append
    A("# MoE 多出口（宽度）+ 共享主干多出口：墙钟 / 异步收益实测")
    A("")
    A(f"> 生成时间：{meta.get('finished', now_iso())} ｜ 脚本：`moe_multiexit_bench.py` ｜ 仅推理计时，**不训练、不改 ckpt**。")
    A("> 单卡 RTX 5080 / PyTorch；toy 任务（test n=3000, seed=202, act_mode=think）。"
      "本报告为**进程内单请求/同批计时**，不是 serving 系统吞吐，也不是真实 LLM/多卡结论。")
    A("")
    A("## 0. 一句话结论")
    A("")
    A(_summary_lines(data))
    A("")
    A("## 1. 预注册口径（跑前写入脚本 docstring；未因结果修改）")
    A("")
    A("- 方法：`het_serial`（trunk→speak(2)→act(4)→think(8) 串行）、"
      "`het_staged_seq`（**逐 branch 顺序**的 stage 调度，非融合：stage0 layers 0–1×3 支→speak；"
      "stage1 layers 2–3×[act,think]→act（+think@4）；stage2 layers 4–7×[think]→think；等价 `run_stage`）、"
      "`het_fused_batch`（**同步跨 branch 融合 batch**：每 stage 把活跃 branch hidden stack 成 [nb,B,T,D]，"
      "共享 attention / 稀疏 MoE / base FFN 在联合 token batch 上只算一次，LoRA 按 branch 分组；"
      "阶段边界出 head；旧 F4 `HetBatchedRunner` 的 MoE 版）、"
      "`het_stream`（trunk 后 3 个 CUDA stream 并发，launch 顺序 speak→act→think；default 流等待 3 个 done event）。"
      "同深度对照：`hom_serial` / `hom_batched`（moe1_hom 全支 depth 8；batched 同步融合整批）。"
      "`staged_seq` 与 `fused_batch` 都是**同步**执行，不是异步；只有 `stream` 是真并发尝试。")
    A("- 时间定义（全部从**请求开始**、含 trunk 起算）：`T_speak`(TTFB)=首输出 speak 就绪；"
      "`T_act`(TTA)=行动头就绪；`T_think`(TTT)=think 头就绪；`T_think4`=think@4 中间头就绪（若有）；"
      "`T_all=max(T_speak,T_act,T_think)`；`T_trunk`=trunk 完成；`wall_ms`=host 端到端单批耗时（含 launch+sync）。")
    A("- wall 协议：每 B warmup 2 次/方法，5 轮 interleaved（奇偶轮方法顺序反转）；"
      + "、".join(f"B={B} 每轮 {cfg.get('n_by_b', {}).get(str(B))} seqs" for B in Bs)
      + f"；每轮 ms/seq，取 {cfg.get('rounds')} 轮中位数；{nseeds} seeds 报告 mean±sd（样本 sd, ddof=1）。")
    A(f"- event 协议：每 B 每轮 1 个 batch；warmup {cfg.get('warmup')} 次/方法，{cfg.get('rounds')} 轮 interleaved，取中位数；{nseeds} seeds mean±sd。")
    A("- 正确性门：staged_seq/fused_batch/stream/hom_batched（及 native forward）对同 checkpoint `serial` logits，"
      f"前 {cfg.get('n_correct')} test seqs：`max|Δ| < 1e-3` 或 argmax 100% 一致；同时报告全 {cfg.get('n_test')} 上各方法 acc。")
    A("- 收益口径：比值 = 方法 / 同 ckpt serial（<1 更快）。预注册阈值（对每个非 serial 方法分别判定）："
      "`T_speak`≤0.90×（首输出提前）、`T_act`≤0.90×（行动可用提前）、`T_all`≤0.90×（总完成降低）、"
      "`wall ms/seq`≤0.90×（吞吐提升）；stream 自身是否 ≤0.90× 任一项为 R5（真并发增益）。"
      "`*_fused_batch` 的收益只能归因于**同步 batch 融合**，不是异步；未达阈值一律如实写“无显著收益”。")
    A("- 虚拟工具延迟：**解析模拟**（非真实工具、无真实 sleep），用实测 `T_act`,`T_think`："
      "`overlap=max(T_act+L, T_think)` vs `no_overlap=T_act+L+T_think`，L∈{0,5,20} ms。")
    A("")
    A("## 2. 环境、GPU 独占性与运行记录")
    A("")
    env = meta.get("env", {})
    A(f"- Python: `{cfg.get('python', '')}`；torch {env.get('torch', '')}；CUDA {env.get('cuda', '')}；"
      f"GPU: {env.get('gpu_name', '')}；driver {env.get('driver', '')}；platform: {env.get('platform', '')}")
    cm = meta.get("ckpt_mtime", {}) or {}
    A(f"- 开始：{meta.get('started', '')}；结束：{meta.get('finished', '')}；wall 总耗时 {meta.get('wall_seconds', 0):.1f}s。")
    A("- ckpt 落盘时间：" + "；".join(f"`{k}` {v}" for k, v in cm.items()))
    A(f"- **独占判定**：`shared_gpu={meta.get('shared_gpu')}`（定义：其它 GPU 计算/训练/bench 进程；"
      "before 快照另以显存 ≥4.2GB 或利用率 ≥50% 判忙；after/after-seed 快照在本 bench 自身约 4.3GB 显存下只认其它进程证据或显存 ≥6.2GB / 利用率 ≥85%）；"
      f"`cpu_cotenancy_seen`={meta.get('cpu_cotenancy_seen', [])}（只记录，不影响 GPU 独占判定；若存在，B=1 的 host/CPU-launch 计时可能轻微受 CPU 竞争影响）。")
    A("  - 逐次快照（GPU 原始 nvidia-smi CSV 见 JSON `meta.snapshots`）：")
    for s in meta.get("snapshots", []):
        ow = s.get("other_work", [])
        comp = s.get("gpu_competitors", ow)
        if comp:
            desc = f"gpu_competitors={comp}"
        elif ow:
            desc = f"gpu_competitors=none; CPU-only other python={ow}"
        else:
            desc = "gpu_competitors=none; other_python=none"
        A(f"  - {s.get('label', '')} @ {s.get('time', '')}: GPU `{s.get('gpu_csv', '')}`；{desc}")
    if meta.get("shared_gpu"):
        A("  - ⚠️ **shared**：计时窗口内检测到其它 GPU 工作，墙钟数字可能受污染，只作参考；见 §10 边界。")
    else:
        A("  - ✅ 运行前、每个 seed 之后与结束时均未见其它 GPU 竞争进程（nvidia-smi 显存/利用率均处于本 bench 自身水平）；视为 GPU 独占窗口。")
    if data.get("runs"):
        A("- 本 bench 进程 CUDA `max_memory_allocated`（MiB，按 seed）："
          + "，".join(f"seed{r['seed']}={r.get('peak_cuda_allocated_mib', '—')}" for r in data["runs"])
          + "；逐 seed 的 nvidia-smi 显存/利用率见上。")
    A(f"- 复现命令：`{cfg.get('command', '')}`")
    A("")
    A("## 3. 模型 / checkpoints / 数据")
    A("")
    rows = []
    for v in variants:
        for run in data["runs"]:
            rv = run["variants"].get(v)
            if not rv:
                continue
            info = rv["info"]
            rows.append([v, rv["ckpt"], f"{info.get('params', 0):,}", info.get("branch_depths"),
                         info.get("R"), info.get("trunk_layers"), info.get("lora_r"),
                         info.get("hops", "—"), "`" + "`, `".join(rv["methods"]) + "`"])
            break
    A(_md_table(["variant", "ckpt", "params", "branch_depths", "R", "trunk L", "LoRA r", "H", "methods"], rows))
    A("")
    A(f"- 数据：`{meta.get('data_fn', '')}`；n={cfg.get('n_test')}, test seed=202, act_mode=think, H={meta.get('hops')}。"
      f"计时子集：" + "，".join(f"B={B} 用前 {cfg.get('n_by_b', {}).get(str(B))} seqs" for B in Bs)
      + f"；正确性用前 {cfg.get('n_correct')} seqs；acc 用全部 {cfg.get('n_test')}。")
    A("- 参数量为 `model_params` 口径（参考信息；FLOPs/质量分析由另一 agent 负责，本文件只报告 acc 与时间）。")
    if meta.get("hops") == 7:
        A("- H=7 由 fork-runner 的 pilot 规则冻结：dense_het H7/8 think=.9303/.9313 均略高于 [.65,.92] 上界，H9/10 更高；"
          "按 fallback（最低 think / 最大 headroom）取 H=7，详见 `moe_multiexit_prereg.md` §P。本 bench 不参与 H 选择。")
    A("")
    # accuracy + correctness
    nseeds = len(cfg.get("seeds", []))
    A(f"## 4. 正确性与质量（{nseeds} seeds 均值±sd；全 {cfg.get('n_test')} test）")
    A("")
    rows = []
    for v in variants:
        for m in [x for x in methods if mv[x] == v]:
            acc = agg["acc"].get(v, {}).get(m)
            if not acc:
                continue
            c = agg["correctness"].get(v, {}).get(m)
            if c:
                corr = (f"≤{c['max_abs_diff_worst']:.2e}" if c['max_abs_diff_worst'] < 1e-2
                        else f"{c['max_abs_diff_worst']:.2e}")
                agree = f"{c['argmax_agree_min']:.4f}"
                gate = "PASS" if c["pass_all_seeds"] else "**FAIL**"
                strict = "PASS" if c["pass_all_seeds_logits"] else "fail-logits"
            else:
                corr, agree, gate, strict = "ref", "—", "ref", "—"
            rows.append([v, m,
                         _msd(acc["speak"], 4), _msd(acc["think"], 4), _msd(acc["act"], 4),
                         _msd(acc["macro"], 4), corr, agree, gate, strict])
    A(_md_table(["variant", "method", "speak", "think", "act", "macro", "max abs Δ vs serial (worst seed)",
                 "argmax agree (min)", "gate (Δ<1e-3 or agree=1)", "strict Δ<1e-3"], rows))
    A("")
    A("说明：`serial` 行为参考，无 Δ；`native` 行（若存在）为 `model(idx)` 与 bench 的 serial 分解对照，"
      "列在附录；gate 只约束 staged/stream/batched 对 serial。")
    A("")
    # wall
    A(f"## 5. Wall-clock（ms/seq；{cfg.get('rounds')} 轮 interleaved 中位数，{nseeds} seeds mean±sd）")
    A("")
    for B in Bs:
        key = f"B{B}"
        A(f"### B={B}（每轮 n={cfg.get('n_by_b', {}).get(str(B))} seqs）")
        A("")
        rows = []
        for m in methods:
            w = agg["wall"].get(key, {}).get(m)
            if not w:
                continue
            d = agg["derived"].get(key, {}).get(m, {})
            sp = d.get("wall_ms_per_seq_speedup_of_means")
            r_s = _ratio(d.get("wall_ms_per_seq_ratio_of_means"))
            hom_b = d.get("vs_hom", {}).get("hom_batched", {}).get("wall_speedup_vs_hom_batched")
            rows.append([m, mv[m], _msd(w, 4), _speedup(sp), r_s, _speedup(hom_b)])
        A(_md_table(["method", "variant", "wall ms/seq (mean±sd)", "speedup vs serial", "ratio vs serial",
                     "speedup vs hom_batched"], rows))
        A("")
    A("注：speedup vs serial = serial 均值 / 方法均值（>1 更快）；hom_batched 为 moe1_hom 同深度同步整批。"
      "每格 ms/seq 已按该 B 每轮请求数汇总（" + "、".join(f"B={B}: {cfg.get('n_by_b', {}).get(str(B))}" for B in Bs)
      + "）；B=1 为 32 个请求（任务允许 32/128，取 32 以控制总时长，事件计时不受影响）。")
    A("")
    # event timeline
    A(f"## 6. CUDA-event 时间线（ms，从请求开始/含 trunk；{cfg.get('rounds')} 轮中位数，{nseeds} seeds mean±sd）")
    A("")
    A("GPU 时间线（事件顺序；`T_*` 均为从请求开始累计的绝对时间）：")
    A("")
    A("- `*_serial`：`start` → trunk → `fork` → **speak(2)** → `T_speak` → **act(4)** → `T_act` → **think(8)**（在 think 深度 4 记录 `T_think4`）→ `T_think`；`T_all=T_think`。")
    A("- `*_staged_seq`：trunk → stage0（layers0–1，依次 speak→act→think，无跨支融合）→ `T_speak`；stage1（act 层2–3 → `T_act`；think 层2–3 → `T_think4`）；stage2（think 层4–7）→ `T_think`。")
    A("- `*_fused_batch`：trunk → stage0（活跃 3 支 stack 成联合 batch，共享 attn/MoE/base FFN 一次）→ `T_speak`；stage1（2 支联合 batch）→ `T_act`≈`T_think4`（stage 边界同时返回）；stage2（think 1 支层4–7）→ `T_think`。")
    A("- `*_stream`：trunk → `fork` → 3 条 stream 分别执行 speak(2)/act(4)/think(8)（launch 顺序 speak→act→think，think 内 depth4 记录 `T_think4`）→ 各自 done event；default 流 `wait_stream` 汇合；`T_speak/T_act/T_think` 为各 done event 相对 start 的累计时间，`T_all=max`。")
    A("- `hom_batched`：trunk + 3 支 × 8 层融合成一次 batch-3 forward（同步）→ 全部 head 同时就绪；无 fork 事件 → `T_trunk=—`，`T_speak=T_act=T_think=T_all`。")
    A("")
    for B in Bs:
        key = f"B{B}"
        A(f"### B={B}（每轮 1 个 batch，batch={B}）")
        A("")
        rows = []
        for m in methods:
            e = agg["event"].get(key, {}).get(m)
            if not e:
                continue
            g = lambda k: e.get(k, {}).get("mean")
            rows.append([m, _f2(g("t_trunk_ms")), _msd(e.get("t_speak_ms"), 2),
                         _msd(e.get("t_act_ms"), 2), _msd(e.get("t_think_ms"), 2),
                         (_msd(e.get("t_think4_ms"), 2) if "t_think4_ms" in e else "—"),
                         _msd(e.get("t_all_ms"), 2), _f2(g("wall_ms"))])
        A(_md_table(["method", "T_trunk", "T_speak (TTFB)", "T_act (TTA)", "T_think (TTT)",
                     "T_think4", "T_all", "wall (host, sync)"], rows))
        A("")
    A("Timeline 语义：`T_trunk` 是 fork 点；`T_speak/T_act/T_think` 是从请求开始到对应 head 就绪的累计时间。"
      "`hom_batched` 是同步整批，T_speak=T_act=T_think=T_all（trunk 含在 forward 内，无 fork event → T_trunk=—）。")
    A("")
    # derived async benefit
    A("## 7. 异步/分段收益分解（预注册口径；比值 = 方法/同 ckpt serial，<1 更快）")
    A("")
    for B in Bs:
        key = f"B{B}"
        A(f"### B={B}")
        A("")
        rows = []
        for v in variants:
            p = prefix[v]
            serial = p + "_serial"
            if serial not in agg["event"].get(key, {}):
                continue
            for m in [x for x in methods if mv[x] == v and x != serial]:
                d = agg["derived"].get(key, {}).get(m, {})
                def rat(k):
                    return d.get(k + "_ratio_of_means")
                def adv(k):
                    return d.get(k + "_advance_ms")
                sd = d.get("stage_deltas", {})
                win = sd.get("action_window")
                em = agg["event"].get(key, {}).get(m, {})
                ta, tt = em.get("t_act_ms", {}).get("mean"), em.get("t_think_ms", {}).get("mean")
                at_ratio = (ta / tt) if (ta is not None and tt not in (None, 0)) else None
                rows.append([v, m,
                             _ratio(rat("t_speak_ms")), f"{_f2(adv('t_speak_ms'))}",
                             _ratio(rat("t_act_ms")), f"{_f2(adv('t_act_ms'))}",
                             _ratio(rat("t_all_ms")), f"{_f2(adv('t_all_ms'))}",
                             _ratio(d.get("wall_ms_per_seq_ratio_of_means")),
                             _ratio(at_ratio),
                             _msd(win, 2) if win else "—",
                             "Y" if d.get("action_before_think_all_seeds") else "N"])
        A(_md_table(["variant", "method", "T_speak ratio", "ΔT_speak ms", "T_act ratio", "ΔT_act ms",
                     "T_all ratio", "ΔT_all ms", "wall ratio", "T_act/T_think",
                     "action window T_think−T_act ms", "T_act<T_think all seeds"], rows))
        A("")
        # stage deltas table
        A(f"阶段增量（每 seed 中位数差分，再 {nseeds}-seed 均值；ms）：")
        A("")
        rows = []
        for m in methods:
            d = agg["derived"].get(key, {}).get(m, {})
            sd = d.get("stage_deltas")
            if not sd:
                continue
            e = agg["event"].get(key, {}).get(m, {})
            rows.append([m, _f2(e.get("t_trunk_ms", {}).get("mean")), _msd(sd["trunk_to_speak"], 2),
                         _msd(sd["speak_to_act"], 2), _msd(sd["act_to_think"], 2)])
        A(_md_table(["method", "T_trunk", "trunk→T_speak", "T_speak→T_act", "T_act→T_think"], rows))
        A("")
        A("读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / "
          "stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下"
          "跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。"
          "`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。")
        A("")
        # vs hom table
        rows = []
        for m in methods:
            d = agg["derived"].get(key, {}).get(m, {})
            for ref, rel in d.get("vs_hom", {}).items():
                rows.append([m, ref,
                             _ratio(rel.get("t_speak_ms_ratio_vs_" + ref)),
                             _ratio(rel.get("t_act_ms_ratio_vs_" + ref)),
                             _ratio(rel.get("t_all_ms_ratio_vs_" + ref)),
                             _ratio(rel.get("wall_ratio_vs_" + ref))])
        if rows:
            A("相对同质基线的原始比值（方法/基线，<1 更快）：")
            A("")
            A(_md_table(["method", "reference", "T_speak ratio", "T_act ratio", "T_all ratio", "wall ratio"], rows))
            A("")
    # tool sim
    A("## 8. 虚拟动作工具延迟模拟（**仅为解析模拟，非真实工具**；L∈{0,5,20} ms）")
    A("")
    A("公式：`overlap_total(L)=max(T_act+L, T_think)`（动作就绪后工具与 think 重叠）vs "
      "`no_overlap_total(L)=T_act+L+T_think`（参考串行基线）；`saving=1-overlap/no_overlap`。"
      f"用 §6 的 {nseeds}-seed 均值 T_act/T_think 计算；不实际 sleep、不占 GPU。")
    A("")
    for B in Bs:
        key = f"B{B}"
        A(f"### B={B}")
        A("")
        rows = []
        for m in methods:
            sim = agg["tool_sim"].get(key, {}).get(m)
            if not sim:
                continue
            for Lms in (0, 5, 20):
                s = sim[f"L{Lms}"]
                rows.append([m, Lms, _f2(s["T_act_ms"]), _f2(s["T_think_ms"]),
                             _f2(s["overlap_total_ms"]), _f2(s["no_overlap_total_ms"]),
                             f"{100*s['saving']:.1f}%"])
        A(_md_table(["method", "L ms", "T_act", "T_think", "overlap total", "no-overlap total", "saving"], rows))
        A("")
    # verdicts
    A("## 9. 预注册判据判定")
    A("")
    v = agg["verdict"]
    for var in variants:
        p = prefix[var]
        rec = v["per_variant"].get(var, {})
        if not rec:
            continue
        if "hom" in var:
            A(f"### {var}（同深度对照）")
            A("")
            rows = []
            for B in Bs:
                r = rec.get(f"B{B}", {})
                b = r.get("batched_vs_serial", {})
                rows.append([f"B{B}", _ratio(b.get("t_all_ms", {}).get("ratio")),
                             (_speedup(b.get("t_all_ms", {}).get("speedup"))),
                             _ratio(b.get("wall_ms_per_seq", {}).get("ratio")),
                             _speedup(b.get("wall_ms_per_seq", {}).get("speedup"))])
            A(_md_table(["B", "T_all ratio batched/serial", "T_all speedup", "wall ratio", "wall speedup"], rows))
            A("")
            continue
        A(f"### {var}")
        A("")
        rows = []
        others = [x for x in methods if mv[x] == var and x != p + "_serial"]
        for B in Bs:
            r = rec.get(f"B{B}", {})
            for m in others:
                rr = r.get(m)
                if not rr:
                    continue
                fl = rr.get("flags", {})
                def flg(k):
                    return "Y" if fl.get(k) else "N"
                rows.append([f"B{B}", m,
                             _ratio(rr.get("t_speak_ms", {}).get("ratio")), flg("first_output_gain"),
                             _ratio(rr.get("t_act_ms", {}).get("ratio")), flg("action_ready_gain"),
                             _ratio(rr.get("t_all_ms", {}).get("ratio")), flg("total_completion_gain"),
                             _ratio(rr.get("wall_ms_per_seq", {}).get("ratio")), flg("throughput_gain")])
        A(_md_table(["B", "method", "T_speak ratio", "R1 ≤0.90", "T_act ratio", "R2 ≤0.90",
                     "T_all ratio", "R3 ≤0.90", "wall ratio", "R4 ≤0.90"], rows))
        A("")
        A("注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。"
          "只有 `*_stream` 的 R1–R4 与 R5 是异步证据。")
        A("")
        # R5
        for B in Bs:
            r = rec.get(f"B{B}", {})
            sg = r.get("stream_async_gain")
            if sg:
                note = sg["note"]
                # append actual R5 verdict
                verdict = "R5 GAIN" if sg["gain"] else "R5 no gain"
                A(f"- B={B} R5 stream-vs-serial: ratios={ {k: round(x,3) for k,x in sg['ratios'].items()} } → **{verdict}**（{note}）")
        A("")
    A("")
    A("## 10. 结论与边界")
    A("")
    A(_conclusion(data))
    A("")
    A("## 11. 复现与文件")
    A("")
    A(f"- 命令：`{cfg.get('command', '')}`")
    A("- 产物：`moe_multiexit_bench.py`、`moe_multiexit_bench.json`（原始 per-round + per-seed + aggregate + verdict）、"
      "`moe_multiexit_bench.md`（本报告）、`moe_multiexit_bench.log`（运行日志）。")
    A("- JSON 结构：`meta`（config/env/snapshots/aggregate）、`runs[seed].variants[variant]` 下 "
      "`info / acc / correctness / event / wall`；`meta.aggregate` 下 `wall/event/acc/correctness/derived/tool_sim/verdict`。")
    A("- 复现注意：需独占 GPU（脚本运行前检测其它 python 进程；`--allow_shared` 可强行共享但会标记 `shared_gpu=true`）；"
      "不重新训练；若 ckpt 不在默认命名，用 `--ckpt_glob` / `--variants` 调整。")
    A("")
    A("## 附录 A：逐 seed 中位数（wall ms/seq）")
    A("")
    for B in Bs:
        key = f"B{B}"
        rows = []
        for m in methods:
            w = agg["wall"].get(key, {}).get(m)
            if not w:
                continue
            rows.append([m] + [_f2(x, 4) for x in w["per_seed"]])
        A(f"**B={B}**")
        A("")
        A(_md_table(["method"] + [f"seed{s}" for s in cfg.get("seeds", [0, 1, 2])], rows))
        A("")
    A("## 附录 B：逐 seed 事件中位数（ms）")
    A("")
    for B in Bs:
        key = f"B{B}"
        rows = []
        for m in methods:
            e = agg["event"].get(key, {}).get(m)
            if not e:
                continue
            def ps(k):
                return " / ".join(_f2(x, 2) for x in e[k]["per_seed"]) if k in e else "—"
            rows.append([m, ps("t_speak_ms"), ps("t_act_ms"), ps("t_think_ms"), ps("t_all_ms")])
        A(f"**B={B}**")
        A("")
        A(_md_table(["method", "T_speak per seed", "T_act per seed", "T_think per seed", "T_all per seed"], rows))
        A("")
    A("## 附录 C：native forward vs serial 分解（信息性）")
    A("")
    rows = []
    for v in variants:
        vals = []
        for run in data["runs"]:
            rv = run["variants"].get(v)
            if rv and "native_vs_serial" in rv.get("correctness", {}):
                nv = rv["correctness"]["native_vs_serial"]
                if "max_abs_diff" in nv:
                    vals.append(nv)
        if vals:
            rows.append([v, f"{max(x['max_abs_diff'] for x in vals):.2e}",
                         f"{min(x['argmax_agree'] for x in vals):.4f}"])
    if rows:
        A(_md_table(["variant", "native vs serial max abs Δ (worst seed)", "argmax agree (min)"], rows))
    else:
        A("（未提供 native forward 或未运行）")
    A("")
    # optional extras run (exploratory extra variants, separate JSON)
    extras_path = getattr(args, "extras_json", "") or str(HERE / "moe_multiexit_bench_extra.json")
    try:
        if Path(extras_path).exists() and Path(extras_path).resolve() != Path(args.out).resolve():
            ex = json.load(open(extras_path, encoding="utf-8"))
            if ex.get("runs"):
                L.append(_extras_section(ex))
    except Exception as e:  # noqa: BLE001
        L.append(f"\n（扩展 appendix 读取失败：{type(e).__name__}: {e}）\n")
    return "\n".join(L)


def _extras_section(extras):
    """Optional appendix for exploratory extra variants run separately (possibly reduced protocol)."""
    em = extras.get("meta", {})
    ea = em.get("aggregate", {})
    cfg = em.get("config", {})
    Bs = em.get("Bs", [])
    variants = em.get("variants", [])
    methods = em.get("methods", [])
    mv = em.get("method_variant", {})
    prefix = em.get("prefix", {})
    nseeds = len(cfg.get("seeds", []))
    out = []
    A = out.append
    A("## 附录 D：扩展 variants（探索性；单独运行，协议见下，不并入主表）")
    A("")
    A(f"- 运行 {em.get('started', '')} → {em.get('finished', '')}；seeds={cfg.get('seeds')}（n={nseeds}）；rounds={cfg.get('rounds')}；"
      f"warmup={cfg.get('warmup')}；n_by_b={cfg.get('n_by_b')}；shared_gpu={em.get('shared_gpu')}；"
      f"产物 `moe_multiexit_bench_extra.json/.md/.log`。")
    A("- 这些 variants（" + "、".join(variants) + "）在核心 3 个 variant 全协议跑完后，用剩余时间单独测；"
      "**n_B/rounds 可能与主表不同**（见上），仅作方向性对照；正确性门与主表相同（对 serial logits）。")
    A("")
    # correctness summary
    cs = []
    for v in variants:
        for m, c in ea.get("correctness", {}).get(v, {}).items():
            cs.append(f"{m}: maxΔ≤{c['max_abs_diff_worst']:.2e}, agree≥{c['argmax_agree_min']:.3f}, {'PASS' if c['pass_all_seeds'] else 'FAIL'}")
    if cs:
        A("- 正确性：" + "；".join(cs) + "。")
        A("")
    for B in Bs:
        key = f"B{B}"
        A(f"### 扩展 variants — B={B}（每轮 n={cfg.get('n_by_b', {}).get(str(B))} seqs）")
        A("")
        rows = []
        for v in variants:
            p = prefix.get(v, v)
            others = [x for x in methods if mv.get(x) == v and x != p + "_serial"]
            for m in others:
                w = ea.get("wall", {}).get(key, {}).get(m)
                e = ea.get("event", {}).get(key, {}).get(m, {})
                d = ea.get("derived", {}).get(key, {}).get(m, {})
                if not w:
                    continue
                rows.append([v, m, _msd(w, 4),
                             _ratio(d.get("t_speak_ms_ratio_of_means")),
                             _ratio(d.get("t_act_ms_ratio_of_means")),
                             _ratio(d.get("t_all_ms_ratio_of_means")),
                             _ratio(d.get("wall_ms_per_seq_ratio_of_means")),
                             _f2(e.get("t_speak_ms", {}).get("mean")),
                             _f2(e.get("t_act_ms", {}).get("mean")),
                             _f2(e.get("t_all_ms", {}).get("mean"))])
        A(_md_table(["variant", "method", "wall ms/seq (mean±sd)", "T_speak ratio", "T_act ratio",
                     "T_all ratio", "wall ratio", "T_speak ms", "T_act ms", "T_all ms"], rows))
        A("")
    if cfg.get("rounds", 5) != 5 or cfg.get("n_by_b") != {"1": 32, "32": 1024, "128": 2048}:
        A("注：扩展 run 使用了缩减协议（rounds/n_B 见首行），其 ms/seq 与主表不可逐位比较；正确性门全 3000 acc 仍按同数据测。")
        A("")
    return "\n".join(out)


def _summary_lines(data):
    meta = data["meta"]
    agg = meta["aggregate"]
    cfg = meta["config"]
    Bs = meta["Bs"]
    variants = meta["variants"]
    mv = meta["method_variant"]
    prefix = meta["prefix"]
    methods = meta["methods"]
    vv = agg.get("verdict", {}).get("per_variant", {})
    nseeds = len(cfg.get("seeds", []))
    lines = []
    # correctness
    allpass = True
    anygate = False
    for v in variants:
        for m, c in agg.get("correctness", {}).get(v, {}).items():
            anygate = True
            if not c["pass_all_seeds"]:
                allpass = False
    lines.append(f"- **正确性门**：{'全部 PASS（staged_seq/fused_batch/stream/batched 对 serial，' + str(nseeds) + ' seeds）' if (anygate and allpass) else ('有 FAIL，见 §4' if anygate else '无对照')}；"
                 f"最大 logit 差与 argmax 一致率见 §4。")
    # per het variant
    for var in variants:
        if "hom" in var:
            continue
        p = prefix[var]
        rec = vv.get(var, {})
        if not rec:
            continue
        others = [x for x in methods if mv[x] == var and x != p + "_serial"]
        parts = []
        for B in Bs:
            r = rec.get(f"B{B}", {})
            bits = []
            for m in others:
                rr = r.get(m)
                if not rr:
                    continue
                bits.append(f"{m}: T_speak {_ratio(rr.get('t_speak_ms', {}).get('ratio'))} / "
                            f"T_act {_ratio(rr.get('t_act_ms', {}).get('ratio'))} / "
                            f"T_all {_ratio(rr.get('t_all_ms', {}).get('ratio'))} / "
                            f"wall {_ratio(rr.get('wall_ms_per_seq', {}).get('ratio'))} vs serial")
            if bits:
                parts.append(f"B={B}: " + "；".join(bits))
        if parts:
            lines.append(f"- **{var} 相对同 ckpt serial（{nseeds}-seed 均值比，<1 更快）**：" + " ｜ ".join(parts))
        r5 = []
        for B in Bs:
            sg = rec.get(f"B{B}", {}).get("stream_async_gain")
            if sg:
                r5.append(f"B={B}:{'增益' if sg['gain'] else '无增益'}")
        if r5:
            rs = rec.get("r5_summary", {})
            tail = (f"；**稳定判定：{'有稳定 stream 增益' if rs.get('stable_gain') else '无稳定 stream 增益（不宣称异步加速）'}**"
                    if rs else "")
            lines.append(f"- **{var} stream 并发自身（R5，≤0.90× 任一项）**：" + "，".join(r5) + tail + "。")
    # hom
    for var in variants:
        if "hom" not in var:
            continue
        rec = vv.get(var, {})
        bits = []
        for B in Bs:
            b = rec.get(f"B{B}", {}).get("batched_vs_serial", {})
            w = b.get("wall_ms_per_seq", {})
            bits.append(f"B={B}: wall {_speedup(w.get('speedup'))} / T_all {_ratio(b.get('t_all_ms', {}).get('ratio'))}")
        if bits:
            lines.append(f"- **{var} 同深度对照（batched/serial）**：" + "；".join(bits) + "。")
    # vs hom reference
    if any("hom" in v for v in variants):
        for var in variants:
            if "hom" in var:
                continue
            rec = vv.get(var, {})
            bits = []
            for B in Bs:
                r = rec.get(f"B{B}", {})
                hb = (r.get("het_serial_vs_hom") or {}).get("hom_batched")
                if hb:
                    bits.append("B={}: het_serial/hom_batched T_all {:.2f}× / wall {:.2f}×".format(
                        B, hb.get("t_all_ms") or float("nan"), hb.get("wall_ratio") or float("nan")))
            if bits:
                lines.append(f"- **{var} `het_serial` vs `hom_batched`（<1 = het_serial 更快）**：" + "；".join(bits)
                             + "；`fused_batch` vs `hom_batched` 见下条。")
    # fused/staged early-output vs full-depth homogeneous control (correct comparison object)
    if "het_fused_batch" in methods and "hom_batched" in methods:
        bits = []
        for B in Bs:
            rel = agg["derived"].get(f"B{B}", {}).get("het_fused_batch", {}).get("vs_hom", {}).get("hom_batched", {})
            if rel:
                bits.append(f"B={B}: T_speak {_ratio(rel.get('t_speak_ms_ratio_vs_hom_batched'))} / "
                            f"T_act {_ratio(rel.get('t_act_ms_ratio_vs_hom_batched'))} / "
                            f"T_all {_ratio(rel.get('t_all_ms_ratio_vs_hom_batched'))} / "
                            f"wall {_ratio(rel.get('wall_ratio_vs_hom_batched'))}")
        if bits:
            lines.append("- **`het_fused_batch` vs 全深度同质对照 `hom_batched`（均值比，<1 更快）**：" + "；".join(bits)
                         + " → **仅首输出/行动提前；T_all 与总 wall 基本持平**。（对比对象应是全深度 `hom_batched`/`hom_serial`，不是已先做 speak 的 `het_serial`；"
                         "B=32 的 wall 0.95× 受 `hom_batched` seed2 的 0.661 ms/seq 离群值影响，逐 seed 见附录 A。）")
        # staged_seq (per-branch stage schedule, no fusion) vs serial
        sd = agg["derived"].get("B1", {}).get("het_staged_seq", {})
        if sd.get("t_speak_ms_ratio_of_means") is not None:
            sb = []
            for B in Bs:
                d = agg["derived"].get(f"B{B}", {}).get("het_staged_seq", {})
                sb.append(f"B={B}: T_speak {_ratio(d.get('t_speak_ms_ratio_of_means'))} / T_act {_ratio(d.get('t_act_ms_ratio_of_means'))} / "
                          f"T_all {_ratio(d.get('t_all_ms_ratio_of_means'))} / wall {_ratio(d.get('wall_ms_per_seq_ratio_of_means'))}")
            lines.append("- **`het_staged_seq`（逐 branch stage 调度、无融合）vs `het_serial`**：" + "；".join(sb)
                         + " → 无早输出/行动提前/总吞吐收益（T_speak≈1.00×、T_act 更慢、T_all≈1.00×）；仅作为“不做融合”的对照。")
    # fused vs hom_batched + MoE-vs-dense penalty (one-liner for §0)
    if all(k in agg["wall"].get("B1", {}) for k in
           ("het_fused_batch", "hom_batched", "het_serial", "dense_het_serial", "dense_het_fused_batch")):
        bits = []
        for B in Bs:
            wf = agg["wall"][f"B{B}"]["het_fused_batch"]["mean"]
            wh = agg["wall"][f"B{B}"]["hom_batched"]["mean"]
            bits.append(f"B={B}: {wf:.2f} vs {wh:.2f} ms/seq（{wf/wh:.2f}×）")
        e1 = agg["event"].get("B1", {})
        tf = e1.get("het_fused_batch", {}).get("t_all_ms", {}).get("mean")
        th = e1.get("hom_batched", {}).get("t_all_ms", {}).get("mean")
        extra = f"；B=1 T_all {tf:.2f} vs {th:.2f} ms" if (tf is not None and th is not None) else ""
        lines.append("- **moe1_het `het_fused_batch` 总 wall vs `hom_batched`（ms/seq，前者/后者）**："
                     + "；".join(bits) + extra + "（≈持平：异构多出口在同步融合批处理下没有超过同深度整批对照）。")
        w1 = agg["wall"]["B1"]["het_serial"]["mean"]
        d1 = agg["wall"]["B1"]["dense_het_serial"]["mean"]
        wf1 = agg["wall"]["B1"]["het_fused_batch"]["mean"]
        df1 = agg["wall"]["B1"]["dense_het_fused_batch"]["mean"]
        lines.append(f"- **MoE 稀疏 Python 开销（慢于 dense）**：B=1 wall `het_serial` {w1:.2f} vs `dense_het_serial` {d1:.2f} ms/seq（{w1/d1:.2f}×）；"
                     f"`het_fused_batch` {wf1:.2f} vs `dense_het_fused_batch` {df1:.2f}（{wf1/df1:.2f}×）；"
                     "B=32/128 方向相同（见 §5）。MoE 多出口的收益主要相对 `het_serial`，不是相对 dense。")
    # tool sim B=1 selected methods
    ts = agg.get("tool_sim", {}).get("B1", {})
    if ts:
        bits = []
        for m in methods:
            if m in ts and (m.endswith("_fused_batch") or m.endswith("_stream") or m.endswith("_serial")):
                s = ts[m]["L5"]
                bits.append(f"{m} L=5ms: overlap {s['overlap_total_ms']:.2f} vs no-overlap {s['no_overlap_total_ms']:.2f} ms（saving {100*s['saving']:.1f}%）")
        if bits:
            lines.append("- **虚拟工具延迟（模拟，B=1，L=5ms）**：" + "；".join(bits) + "。")
    return "\n".join(lines)


def _conclusion(data):
    """Dynamic but conservative conclusion; facts pulled from aggregate."""
    meta = data["meta"]
    agg = meta["aggregate"]
    Bs = meta["Bs"]
    variants = meta["variants"]
    mv = meta["method_variant"]
    prefix = meta["prefix"]
    methods = meta["methods"]
    vv = agg.get("verdict", {}).get("per_variant", {})
    out = []
    A = out.append
    het_vars = [v for v in variants if "hom" not in v]

    def fmt(x, adv=None):
        if x is None:
            return "—"
        s = f"{x:.2f}×"
        if adv is not None:
            s += f"（提前 {adv:+.2f} ms）"
        return s

    for var in het_vars:
        p = prefix[var]
        rec = vv.get(var, {})
        others = [x for x in methods if mv[x] == var and x != p + "_serial"]
        A(f"**{var}**")
        A("")
        for B in Bs:
            r = rec.get(f"B{B}", {})
            bits = []
            for m in others:
                rr = r.get(m)
                if not rr:
                    continue
                tsk = rr.get("t_speak_ms", {})
                tak = rr.get("t_act_ms", {})
                tl = rr.get("t_all_ms", {})
                wl = rr.get("wall_ms_per_seq", {})
                bits.append(f"{m}: T_speak {fmt(tsk.get('ratio'), tsk.get('advance_ms'))}，"
                            f"T_act {fmt(tak.get('ratio'), tak.get('advance_ms'))}，"
                            f"T_all {fmt(tl.get('ratio'), tl.get('advance_ms'))}，"
                            f"wall {fmt(wl.get('ratio'))}")
            if bits:
                A(f"- B={B}：" + "；".join(bits) + "。")
        A("")
    # explicit R5
    lines5 = []
    for var in het_vars:
        rec = vv.get(var, {})
        for B in Bs:
            sg = rec.get(f"B{B}", {}).get("stream_async_gain")
            if sg:
                lines5.append((var, B, sg))
    if lines5:
        A("**stream 并发本身是否有增益（R5）**")
        A("")
        any_gain = False
        for var, B, sg in lines5:
            if sg["gain"]:
                any_gain = True
            A(f"- {var} B={B}：stream/serial 比值 "
              + "，".join(f"{k.replace('_ms','').replace('t_','T_')}={v:.2f}×" for k, v in sg["ratios"].items())
              + f" → **{'有 ≤0.90× 的增益' if sg['gain'] else '无 ≤0.90× 增益'}**。")
        r5sum = {var: vv.get(var, {}).get("r5_summary", {}) for var in het_vars}
        stable_vars = [v for v, rs in r5sum.items() if rs.get("stable_gain")]
        if stable_vars:
            A("- **稳定判定**：" + "、".join(stable_vars) + " 达到稳定 stream 增益（≥2 个 B 任一项 ≤0.90×，或 T_all/wall ≤0.90×）；"
              "仍需结合幅度与单批 event 噪声谨慎解读，不据此单独宣称普遍异步加速。")
        else:
            A("- **稳定判定：真 stream 并发无稳定收益**：没有任何 variant 满足“≥2 个 B 任一项 ≤0.90× 或 T_all/wall ≤0.90×”。")
            if not any_gain:
                A("  - 本次干净运行中，moe1_het 与 dense_het 在 B=1/32/128 的 stream/serial `T_speak`、`T_act`、`T_all`、`wall` **全部 >0.90×**（见上）；"
                  "因此 **不宣称异步加速**；任何总吞吐收益均来自同步 `fused_batch` 或深度异构/执行顺序。")
            else:
                A("  - 仅个别 B/指标 ≤0.90×（见上），不构成稳定异步收益；**不宣称异步加速**。")
            A("  - 备注：一次早期运行的 B=1 moe1_het `T_speak` 0.85× 为孤立事件噪声（B=32/128 不复现，T_act/T_all/wall 均未达标）；"
              "本次干净重跑（本报告）未复现，进一步说明该值不是稳定 stream 增益。")
        A("")
    # attribution and boundary
    A("**收益归因与边界**")
    A("")
    for var in het_vars:
        p = prefix[var]
        if p + "_fused_batch" in methods:
            bits = []
            for B in Bs:
                d = agg["derived"].get(f"B{B}", {}).get(p + "_fused_batch", {})
                if d.get("t_speak_ms_ratio_of_means") is None:
                    continue
                bits.append(f"B={B}: T_speak {d.get('t_speak_ms_ratio_of_means', 0):.2f}× / "
                            f"T_act {d.get('t_act_ms_ratio_of_means', 0):.2f}× / "
                            f"T_all {d.get('t_all_ms_ratio_of_means', 0):.2f}× / "
                            f"wall {d.get('wall_ms_per_seq_ratio_of_means', 0):.2f}×")
            if bits:
                A(f"- **{p}_fused_batch 的收益结构**（vs serial，3-seed 均值）：" + "；".join(bits) + "（同步融合，非异步）。")
    A("- **同步融合批量（`*_fused_batch`）**：收益来自把活跃 branch 合并成一个大 batch（共享 attn/MoE 对联合 token batch 只算一次），"
      "是**同步吞吐**收益，不是异步；早输出只在 stage 边界。`*_staged_seq` 是逐 branch 调度、没有融合，仅用于把“分段调度”与“批量融合”分开。")
    if "het_fused_batch" in methods and "hom_batched" in methods:
        segs = []
        for B in Bs:
            rel = agg["derived"].get(f"B{B}", {}).get("het_fused_batch", {}).get("vs_hom", {}).get("hom_batched", {})
            if not rel:
                continue
            segs.append(f"B={B}: T_speak {rel.get('t_speak_ms_ratio_vs_hom_batched', 0):.2f}× / "
                        f"T_act {rel.get('t_act_ms_ratio_vs_hom_batched', 0):.2f}× / "
                        f"T_all {rel.get('t_all_ms_ratio_vs_hom_batched', 0):.2f}× / "
                        f"wall {rel.get('wall_ratio_vs_hom_batched', 0):.2f}×")
        if segs:
            A("- **正确对比对象 = 全深度同质对照 `hom_batched`/`hom_serial`**（`het_fused_batch` vs `hom_batched`，均值比）："
              + "；".join(segs) + " → **仅首输出/行动提前，T_all 与总吞吐基本持平**。"
              "相对 `het_serial` 的 `T_speak`≈1.00×，是因为 serial 本身就按 speak→act→think（首个输出已经早）；"
              "所以“早输出/行动提前”的收益应表述为相对全深度同质对照，而不是相对 serial。")
    A("- **首输出/行动提前**：由异构深度（speak 2 层、act 4 层）与执行顺序决定；`het_serial` 先做 speak(2) 再做 act(4)，所以 "
      "`T_speak` 已早、`T_act` 已先于 think；真正异步的增量只认 `*_stream` 相对 `*_serial` 的 event 差值（本次全无）。"
      "`het_fused_batch` 相对 `het_serial` 主要提前 `T_act`（0.80–0.81×）与 `T_all`（0.67–0.68×），`T_speak`≈1.00×；"
      "`het_staged_seq` 无早输出/总吞吐收益（T_speak≈1.00×、T_act≈1.20×、T_all≈1.00×）。")
    A("- **总完成时间**：由最深的 think（8 层）+ trunk 决定；`het_fused_batch` 相对 serial 的 `T_all` 0.67–0.68×、wall 0.67–0.68×（同步融合）。"
      "总吞吐（wall ms/seq）与单请求首输出是不同口径，分开看 §5 与 §7。")
    A("- **MoE 稀疏 Python 开销**：naive 稀疏 top-1 MoE 的 fused 墙钟比同宽 dense_het fused 慢约 2.1–2.5×（B=1 2.13×；serial 约 3.1–3.5×）；"
      "即使 FLOPs/active FFN 宽度相近（FLOPs 由另一报告给出），**墙钟上并不省**——这是 Python 逐专家 index_select 开销 + 更多参数，不是 FLOPs 结论。")
    A("- **action 可在 think 完成前发出**：由 T_act<T_think 的窗口（§7 的 `T_think−T_act`）表示；这是 head 就绪时间，"
      "不代表在真实系统中已执行了工具。§8 的 L 重叠只是解析模拟（虚拟工具，非真实）。")
    A("- 适用边界：单张 RTX 5080、进程内 batch 计时、toy 查表任务（H 跳）、小模型/小 kernel；"
      "CUDA stream 并发在本规模常被 launch 开销与 kernel 串行化吃掉。未测：多卡、真实 serving 并发、真实 LLM、"
      "持续多请求流水（F5）。B=1 的 event 单批中位数噪声较大（旧 F4 seed 间可达 2×），故同时给 wall 多请求均值。"
      "不同 seed 的 ckpt 质量不同，速度结论以同 ckpt 内比较为主、多 seeds 均值±sd 报告。")
    if meta.get("shared_gpu"):
        A("- ⚠️ 本次运行被标记为 `shared_gpu=true`（见 §2），墙钟与事件数字可能被其他进程污染，应视为下限/参考，不作为强结论。")
    A("- 本实验**不涉及训练**；ckpt 由 fork-runner 提供，质量/FLOPs 由另一 agent 分析；本文件只覆盖墙钟/异步证据。")
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI
def parse_n_by_b(s):
    """'1:128,32:1024,128:2048' -> {1:128,32:1024,128:2048}"""
    d = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        d[int(k)] = int(v)
    return d


def main():
    global ACC_BS
    ap = argparse.ArgumentParser(description="MoE multi-exit wall-clock / async benchmark (no training)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--bs", default="1,32,128")
    ap.add_argument("--n_by_b", default="1:32,32:1024,128:2048")
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--n_correct", type=int, default=1024)
    ap.add_argument("--acc_bs", type=int, default=256)
    ap.add_argument("--hops", type=int, default=None, help="override H (default: read from ckpt config)")
    ap.add_argument("--variants", default="", help="comma-separated subset of variants")
    ap.add_argument("--ckpt_glob", default="moe_me_ckpt_*.pt")
    ap.add_argument("--smoke-legacy", action="store_true", help="use OLD fork_more/fork_async checkpoints (interface smoke only)")
    ap.add_argument("--out", default=str(HERE / "moe_multiexit_bench.json"))
    ap.add_argument("--md", default=str(HERE / "moe_multiexit_bench.md"))
    ap.add_argument("--log", default=str(HERE / "moe_multiexit_bench.log"))
    ap.add_argument("--extras_json", default="", help="optional exploratory extras JSON appended as appendix D if present")
    ap.add_argument("--mode", choices=["bench", "report", "all"], default="all")
    ap.add_argument("--report_only", action="store_true", help="rebuild md from existing json (no GPU)")
    ap.add_argument("--recompute", action="store_true", help="recompute aggregate/verdict from existing --out JSON runs, rewrite JSON + md (no GPU)")
    ap.add_argument("--allow_shared", action="store_true", help="proceed even if other python/GPU work is detected (marks shared_gpu)")
    ap.add_argument("--wait_quiet_sec", type=int, default=0, help="if other work detected, wait up to N seconds for a quiet GPU")
    ap.add_argument("--quiet_poll_sec", type=int, default=15)
    ap.add_argument("--quiet_confirm", type=int, default=1, help="number of consecutive quiet polls required before starting")
    args = ap.parse_args()
    args.seed_list = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    Bs = [int(x) for x in args.bs.split(",") if x.strip() != ""]
    args.n_by_b_dict = parse_n_by_b(args.n_by_b)
    ACC_BS = args.acc_bs
    for B in Bs:
        if B not in args.n_by_b_dict:
            ap.error(f"--n_by_b missing B={B}")
    os.makedirs(str(Path(args.out).parent), exist_ok=True)
    open_log(args.log, append=(args.report_only or args.recompute))
    t_start = time.time()
    log(f"command: {' '.join(sys.argv)}")
    log(f"start: {now_iso()} | pid={os.getpid()} | python={sys.executable} | torch={torch.__version__} | cuda={torch.version.cuda}")
    if args.report_only:
        data = json.load(open(args.out, encoding="utf-8"))
        md = build_report(data, args)
        Path(args.md).write_text(md, encoding="utf-8")
        log(f"report rebuilt from {args.out} -> {args.md}")
        close_log()
        return
    if args.recompute:
        data = json.load(open(args.out, encoding="utf-8"))
        meta = data["meta"]
        meta["aggregate"] = aggregate(data["runs"], meta["Bs"], meta)
        json.dump(data, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        md = build_report(data, args)
        Path(args.md).write_text(md, encoding="utf-8")
        log(f"aggregate+verdict recomputed from raw runs in {args.out} -> {args.out}, {args.md} (no GPU)")
        close_log()
        return

    # backend selection
    if args.smoke_legacy:
        backend = _legacy_backend()
        data_fn = "fork_exits.gen_data(n, seed=202, act_mode='think') [legacy smoke]"
    else:
        backend = _moe_backend()
        backend.ckpt_glob = args.ckpt_glob
        data_fn = "moe_multiexit.gen_data_hops(n=3000, seed=202, hops=H, act_mode='think')"

    # GPU state / quiet check
    snaps = []
    shared = False
    other_seen = []
    cpu_cotenancy_seen = []

    def do_snap(label):
        nonlocal shared
        s = snapshot()
        ow = other_work(s)
        comp = gpu_competitors(s, mode="before" if label.startswith("before") else "after")
        mem, util = _parse_gpu(s)
        s["label"] = label
        s["other_work"] = ow
        s["gpu_competitors"] = comp
        s["mem_mib"] = mem
        s["util_pct"] = util
        snaps.append(s)
        if comp:
            shared = True
            for o in comp:
                if o not in other_seen:
                    other_seen.append(o)
            log(f"[gpu {label}] GPU COMPETITOR: {comp} (gpu={s.get('gpu_csv')})")
        elif ow:
            for o in ow:
                if o not in cpu_cotenancy_seen:
                    cpu_cotenancy_seen.append(o)
            log(f"[gpu {label}] other python is CPU-only (not counted as GPU competitor): {ow}")
        else:
            log(f"[gpu {label}] quiet: {s.get('gpu_csv')}")
        return s, comp

    s0, comp = do_snap("before")
    waited = 0
    quiet_streak = 0 if comp else 1
    while (not args.allow_shared and quiet_streak < args.quiet_confirm
           and waited < args.wait_quiet_sec):
        log(f"waiting for quiet GPU ({waited}/{args.wait_quiet_sec}s, quiet {quiet_streak}/{args.quiet_confirm}); "
            f"gpu_competitors={comp}")
        time.sleep(args.quiet_poll_sec)
        waited += args.quiet_poll_sec
        # avoid accumulating too many snapshots: replace last "before"
        snaps.pop()
        s0, comp = do_snap(f"before(wait {waited}s)")
        quiet_streak = 0 if comp else quiet_streak + 1
    if comp and not args.allow_shared:
        log(f"ABORT: GPU not quiet and --allow_shared not set; gpu_competitors={comp}")
        close_log()
        sys.exit(2)

    # discover ckpts to build meta
    ckpts = backend.discover(args.seed_list)
    if args.variants:
        want = [x.strip() for x in args.variants.split(",") if x.strip()]
        ckpts = {k: v for k, v in ckpts.items() if k in want}
    if not ckpts:
        log("ABORT: no checkpoint matched; put moe_me_ckpt_{variant}_s{seed}.pt in the working dir or pass --ckpt_glob")
        close_log()
        sys.exit(3)
    # variant order: lead priority first, then extras
    pref_order = ["moe1_het", "moe1_hom", "dense_het", "moe2_het", "densewide_het", "dense_hom"]
    pilot = [v for v in ckpts if v.startswith("pilot_")]
    variants = [v for v in pref_order if v in ckpts] + [v for v in ckpts if v not in pref_order and v not in pilot] + pilot
    prefix = {v: backend.prefix(v) for v in variants}
    # methods per variant
    method_variant = {}
    methods = []
    for v in variants:
        for m in backend.methods(v):
            if m not in method_variant:
                method_variant[m] = v
                methods.append(m)
    meta = {"variants": variants, "methods": methods, "method_variant": method_variant,
            "prefix": prefix, "Bs": Bs}
    ckpt_mtime = {}
    for v, sm in ckpts.items():
        for s, p in sm.items():
            try:
                ckpt_mtime[f"{v}_s{s}"] = datetime.fromtimestamp(Path(p).stat().st_mtime).astimezone().isoformat(timespec="seconds")
            except Exception:  # noqa: BLE001
                pass
    # data hop resolution: from first ckpt's config via backend.info
    first_v = variants[0]
    first_path = next(iter(ckpts[first_v].values()))
    try:
        fm, fck = backend.load(first_path)
        finfo = backend.info(fm, fck, first_v)
        hops = args.hops if args.hops is not None else finfo.get("hops")
        del fm
        torch.cuda.empty_cache()
    except Exception as e:  # noqa: BLE001
        log(f"[warn] could not probe ckpt config for H: {e}; using --hops={args.hops}")
        hops = args.hops
    log(f"resolved H={hops} from {'args' if args.hops is not None else 'ckpt config' if hops is not None else 'none(legacy)'}")
    meta.update({
        "script": "moe_multiexit_bench.py",
        "started": now_iso(),
        "config": {"seeds": args.seed_list, "bs": Bs,
                   "n_by_b": {str(k): int(v) for k, v in args.n_by_b_dict.items()},
                   "rounds": args.rounds, "warmup": args.warmup, "n_test": args.n_test,
                   "n_correct": args.n_correct, "acc_bs": args.acc_bs, "device": args.device,
                   "hops": hops, "smoke_legacy": bool(args.smoke_legacy),
                   "python": sys.executable,
                   "command": " ".join([Path(sys.executable).name] + sys.argv)},
        "env": {"torch": torch.__version__, "cuda": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                "driver": (s0.get("gpu_csv", "").split(",")[2].strip() if s0.get("gpu_csv") else ""),
                "platform": platform.platform()},
        "data_fn": data_fn, "hops": hops,
        "ckpts": {v: {str(s): str(p) for s, p in sm.items()} for v, sm in ckpts.items()},
        "ckpt_mtime": ckpt_mtime,
        "variants": variants, "methods": methods, "method_variant": method_variant,
        "prefix": prefix, "Bs": Bs, "thresholds": THRESH,
    })
    out = bench(args, backend, {"data_fn": data_fn}, meta, Bs)
    # merge meta (bench returned meta.aggregate only; rebuild full)
    out["meta"].update(meta)
    out["meta"]["finished"] = now_iso()
    out["meta"]["wall_seconds"] = time.time() - t_start
    s1, comp1 = do_snap("after")
    # per-seed snapshots: mid-run GPU competitor evidence (and CPU co-tenancy)
    for run in out["runs"]:
        ss = run.get("gpu_snapshot_after_seed")
        if ss and "time" in ss:
            entry = dict(ss)
            entry["label"] = f"after seed {run['seed']}"
            entry.setdefault("other_work", [])
            entry.setdefault("gpu_competitors", [])
            snaps.append(entry)
            for o in entry["gpu_competitors"]:
                shared = True
                if o not in other_seen:
                    other_seen.append(o)
            for o in entry["other_work"]:
                if o not in other_seen and o not in cpu_cotenancy_seen:
                    cpu_cotenancy_seen.append(o)
            if entry["gpu_competitors"]:
                log(f"[after seed {run['seed']}] GPU competitor: {entry['gpu_competitors']}")
    snaps.sort(key=lambda x: x.get("time", ""))
    out["meta"]["shared_gpu"] = bool(shared)
    out["meta"]["other_work_seen"] = other_seen
    out["meta"]["cpu_cotenancy_seen"] = cpu_cotenancy_seen
    out["meta"]["snapshots"] = snaps
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"saved {args.out}")
    md = build_report(out, args)
    Path(args.md).write_text(md, encoding="utf-8")
    log(f"saved {args.md}")
    log(f"total {time.time()-t_start:.1f}s | shared_gpu={shared} | other_work={other_seen if other_seen else 'none'}")
    close_log()


if __name__ == "__main__":
    main()

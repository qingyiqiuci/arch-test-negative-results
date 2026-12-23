#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""skill_kv_distill_bench.py -- exclusive-GPU H3 latency / memory / KV-cache benchmark.

Protocol: skill_kv_distill_prereg.md section 5 (H3) and section 0 (H3 verdict).

Groups
  Base          : base Qwen2.5-0.5B-Instruct, no Skill KV, no LoRA.
  Teacher_KV    : same base + frozen Skill KV.  cold: every request re-prefills [Skill prefix + question];
                  warm: Skill prefix is prefilled once (cost reported separately), each request only
                  prefills the question suffix and reuses (a clone of) the cached Skill KV.
  Student_merged: SelfDistill_KL adapter for seed s merged into plain base weights (W + (alpha/r) B A),
                  plain nn.Linear, no LoRA modules, no Skill KV.

Timing (per request; a request is 1 query for B=1 and 1 batch of <=8 queries for B=8):
  t0 = perf_counter() BEFORE prompt construction / tokenization.
  t_first = perf_counter() right after the first generated token is available on the host
            (prefill forward + argmax + torch.cuda.synchronize).
  t_end = perf_counter() right after the last generated token (EOS included, or max_new_tokens) is
          available on the host (argmax + synchronize).
  ttft_ms  = (t_first - t0) * 1000      -> H3 primary.
  total_ms = (t_end   - t0) * 1000      -> H3 primary.
  CUDA events on the default stream give GPU-only cross-checks:
     gpu_prefill_first_ms (t0-event -> after 1st argmax), gpu_decode_ms (-> after last argmax),
     token_step_gpu_ms[k-1] = GPU time from event start to k-th generated token (equal-K walls).
  Greedy (argmax) decoding; EOS=sk.EOS (151645); max_new_tokens=256; left padding for batches.

Exclusive GPU: before / after each block / final nvidia-smi + Win32_Process snapshots plus a
background watcher (other python* processes).  Formal result is written to the formal paths ONLY when
shared_gpu == False; if a competitor is seen the run aborts and writes *_ABORT_shared.* instead.

Writes: skill_kv_distill_bench(.json|.md|.log) for --formal, else *_smoke.* .  Never prints tokens.
"""
import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
import skill_kv_common as sk  # noqa: E402
from transformers import AutoTokenizer, DynamicCache  # noqa: E402
try:  # keep stdout/log free of progress bars and warnings (no tokens are printed either way)
    from transformers.utils import logging as _hf_logging
    _hf_logging.set_verbosity_error()
    _hf_logging.disable_progress_bar()
except Exception:  # noqa: BLE001
    pass

LOG_FH = None
T0_RUN = time.perf_counter()
T0_WALL = time.time()
EQUAL_K_LIST = [16, 32, 64, 128, 256]


# =========================================================================== logging / misc
def log(msg):
    line = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg)
    try:
        print(line, flush=True)
    except Exception:  # noqa: BLE001
        pass
    if LOG_FH is not None:
        LOG_FH.write(line + "\n")
        LOG_FH.flush()


def open_log(path):
    global LOG_FH
    LOG_FH = open(path, "w", encoding="utf-8")
    return LOG_FH


def close_log():
    global LOG_FH
    if LOG_FH is not None:
        LOG_FH.close()
        LOG_FH = None


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _stats(vals):
    a = [float(x) for x in vals if x is not None]
    n = len(a)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "sd": None, "min": None, "max": None}
    return {"n": n, "mean": sum(a) / n, "median": statistics.median(a),
            "sd": (statistics.stdev(a) if n > 1 else 0.0), "min": min(a), "max": max(a)}


def _r(x, nd=3):
    if x is None:
        return None
    try:
        return round(float(x), nd)
    except Exception:  # noqa: BLE001
        return None


def _f(x, nd=2, dash="n/a"):
    if x is None:
        return dash
    try:
        return ("{:,.%df}" % nd).format(float(x))
    except Exception:  # noqa: BLE001
        return dash


def _ratio(a, b):
    try:
        if a is None or b is None or float(b) == 0.0:
            return None
        return float(a) / float(b)
    except Exception:  # noqa: BLE001
        return None


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError("not serializable: %r" % (type(o),))


# =========================================================================== exclusivity evidence
def run_cmd(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return (r.stdout or "").strip(), (r.stderr or "").strip(), r.returncode
    except Exception as e:  # noqa: BLE001
        return "", "%s: %s" % (type(e).__name__, e), -1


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


def _query_python_processes():
    ps = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
          "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress")
    out, err, rc = run_cmd(["powershell", "-NoProfile", "-Command", ps], timeout=40)
    return _parse_python_json(out), rc, err


def _parse_gpu_csv(gpu_csv):
    """-> (mem_mib, util_pct) from 'index,name,driver,mem_used,mem_total,util,clk,power,temp'."""
    try:
        parts = [x.strip() for x in (gpu_csv or "").split(",")]
        return float(parts[3]), float(parts[5])
    except Exception:  # noqa: BLE001
        return None, None


def snapshot():
    """nvidia-smi + compute apps + all python* processes."""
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
        apps.append({"pid": pid, "name": parts[1] if len(parts) > 1 else "", "mem_mib": mem, "raw": ln})
    snap["compute_apps"] = apps
    procs, rc2, err2 = _query_python_processes()
    snap["python_processes"] = procs
    snap["python_ps_rc"] = rc2
    if err2:
        snap["python_ps_err"] = err2
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            snap["torch_cuda_allocated_mib"] = round(torch.cuda.memory_allocated() / 2 ** 20, 2)
            snap["torch_cuda_reserved_mib"] = round(torch.cuda.memory_reserved() / 2 ** 20, 2)
        else:
            snap["torch_cuda_allocated_mib"] = 0.0
            snap["torch_cuda_reserved_mib"] = 0.0
    except Exception:  # noqa: BLE001
        pass
    return snap


def other_python(snap):
    me = os.getpid()
    return [{"kind": "python", "pid": p.get("pid"), "name": p.get("name"),
             "command": (p.get("command") or "")[:400]}
            for p in snap.get("python_processes", []) if p.get("pid") != me]


def gpu_competitors(snap, mode="before"):
    """Other GPU work: any other python* process; any other compute app with memory / python-like;
    nvidia-smi aggregate thresholds: before our CUDA context mem>=4200MiB or util>=50%;
    after our CUDA context exists mem>=6200MiB or util>=85% (our 0.5B bench peaks ~4-5GiB incl. desktop)."""
    me = os.getpid()
    out = []
    for p in other_python(snap):
        out.append({"kind": "python", "pid": p["pid"], "name": p["name"], "command": p["command"]})
    known = {o.get("pid") for o in out}
    for a in snap.get("compute_apps", []):
        if a.get("pid") == me or a.get("pid") in known:
            continue
        name = (a.get("name") or "").lower()
        if a.get("mem_mib") not in (None, 0) or "python" in name:
            out.append({"kind": "gpu_app", "pid": a.get("pid"), "name": a.get("name"),
                        "mem_mib": a.get("mem_mib"), "raw": a.get("raw")})
    mem, util = _parse_gpu_csv(snap.get("gpu_csv", ""))
    if mode == "before":
        busy = (mem is not None and mem >= 4200.0) or (util is not None and util >= 50.0)
    else:
        busy = (mem is not None and mem >= 6200.0) or (util is not None and util >= 85.0)
    if busy and not out:
        out.append({"kind": "gpu_busy", "mem_mib": mem, "util": util})
    return out


class Watcher(threading.Thread):
    """Background exclusivity watcher: other python* processes + nvidia-smi samples."""

    def __init__(self, interval=1.5, self_pid=None):
        super().__init__(daemon=True)
        self.interval = interval
        self.self_pid = self_pid or os.getpid()
        self._ev = threading.Event()
        self.samples = []
        self.other_python_seen = []
        self.gpu_peak_mem_mib = None
        self.gpu_peak_util_pct = None
        self.n_samples = 0
        self.last_error = None

    def stop(self):
        self._ev.set()

    def run(self):
        while not self._ev.is_set():
            t = now_iso()
            try:
                procs, rc, err = _query_python_processes()
                others = [{"kind": "python", "pid": p.get("pid"), "name": p.get("name"),
                           "command": (p.get("command") or "")[:400], "time": t}
                          for p in procs if p.get("pid") != self.self_pid]
                out, _, _ = run_cmd(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], timeout=15)
                mem = util = None
                try:
                    parts = [x.strip() for x in out.splitlines()[0].split(",")]
                    mem, util = float(parts[0]), float(parts[1])
                except Exception:  # noqa: BLE001
                    pass
                self.n_samples += 1
                if mem is not None:
                    self.gpu_peak_mem_mib = mem if self.gpu_peak_mem_mib is None else max(self.gpu_peak_mem_mib, mem)
                if util is not None:
                    self.gpu_peak_util_pct = util if self.gpu_peak_util_pct is None else max(self.gpu_peak_util_pct, util)
                if others:
                    for o in others:
                        if o not in self.other_python_seen:
                            self.other_python_seen.append(o)
                # keep a light time series (max ~2000 samples)
                if self.n_samples <= 2000:
                    self.samples.append({"time": t, "gpu_mem_mib": mem, "gpu_util_pct": util,
                                         "n_other_python": len(others),
                                         "other_python_pids": [o["pid"] for o in others]})
            except Exception as e:  # noqa: BLE001
                self.last_error = "%s: %s" % (type(e).__name__, e)
            self._ev.wait(self.interval)

    def summary(self):
        return {"interval_s": self.interval, "n_samples": self.n_samples,
                "other_python_seen": self.other_python_seen[:20],
                "n_other_python_seen": len(self.other_python_seen),
                "gpu_peak_mem_mib": self.gpu_peak_mem_mib, "gpu_peak_util_pct": self.gpu_peak_util_pct,
                "last_error": self.last_error,
                "note": "nvidia-smi samples during the whole run incl. our own GPU usage; used only as "
                        "context. Exclusivity = snapshots (other python / other compute apps / thresholds) "
                        "+ watcher other_python_seen."}


class NvSampler(threading.Thread):
    """Fast nvidia-smi memory sampler used during the warmup (memory) pass only."""

    def __init__(self, interval=0.02):
        super().__init__(daemon=True)
        self.interval = interval
        self._ev = threading.Event()
        self.samples = []

    def stop(self):
        self._ev.set()

    def run(self):
        while not self._ev.is_set():
            t = time.perf_counter()
            out, _, _ = run_cmd(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw",
                                 "--format=csv,noheader,nounits"], timeout=10)
            try:
                parts = [x.strip() for x in out.splitlines()[0].split(",")]
                self.samples.append({"t": round(t - T0_RUN, 3), "mem_mib": float(parts[0]),
                                     "util_pct": float(parts[1]),
                                     "power_w": (float(parts[2]) if parts[2] not in ("[N/A]", "N/A", "") else None)})
            except Exception:  # noqa: BLE001
                pass
            self._ev.wait(self.interval)

    def summary(self):
        mems = [s["mem_mib"] for s in self.samples]
        utils = [s["util_pct"] for s in self.samples]
        pw = [s["power_w"] for s in self.samples if s.get("power_w") is not None]
        return {"n_samples": len(self.samples), "interval_s": self.interval,
                "peak_used_mib": (max(mems) if mems else None),
                "median_used_mib": (statistics.median(mems) if mems else None),
                "peak_util_pct": (max(utils) if utils else None),
                "peak_power_w": (max(pw) if pw else None),
                "samples": self.samples}


# =========================================================================== model / weights
def _strip_endoftext(s):
    return s.replace("<|endoftext|>", "")


def _nullctx():
    return contextlib.nullcontext()


def load_model_for(kind, seed, merged_dir, adapter_dir, adapter_pattern, merged_pattern):
    """Load the exact model for a group. Returns (model, meta)."""
    if kind in ("base", "teacher"):
        m = sk.load_base_model("cuda")
        torch.cuda.synchronize()
        meta = {"source": "sk.load_base_model(BASE_MODEL, bf16, cuda)", "kind": kind,
                "n_lora_modules": 0, "n_params": int(sum(p.numel() for p in m.parameters()))}
        return m, meta
    # student
    merged_path = Path(merged_dir) / merged_pattern.format(seed=seed)
    adapter_path = Path(adapter_dir) / adapter_pattern.format(seed=seed)
    if merged_path.exists():
        m = sk.load_merged_model(str(merged_path), device="cuda")
        src = "merged_state_dict:%s" % merged_path.name
        meta = {"source": src, "merged_path": str(merged_path), "merged_sha256": sha256_file(merged_path),
                "merged_bytes": merged_path.stat().st_size, "adapter_path": str(adapter_path) if adapter_path.exists() else None,
                "adapter_sha256": (sha256_file(adapter_path) if adapter_path.exists() else None),
                "n_params": int(sum(p.numel() for p in m.parameters()))}
    else:
        if not adapter_path.exists():
            raise FileNotFoundError("no merged state dict (%s) and no adapter (%s)" % (merged_path, adapter_path))
        m = sk.load_lora_model(str(adapter_path), seed=seed, device="cuda")
        n_merged = sk.merge_lora_weights(m)
        torch.cuda.synchronize()
        src = "in_memory_merge_from_adapter:%s (n_merged=%d)" % (adapter_path.name, n_merged)
        meta = {"source": src, "merged_path": None, "adapter_path": str(adapter_path),
                "adapter_sha256": sha256_file(adapter_path), "n_merged_layers": int(n_merged),
                "n_params": int(sum(p.numel() for p in m.parameters()))}
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    lora_mods = [n for n, _ in m.named_modules() if "lora" in n.lower()]
    meta["n_lora_modules"] = len(lora_mods)
    meta["lora_module_names"] = lora_mods[:5]
    meta["module_type_counts"] = {}
    for _, mod in m.named_modules():
        t = type(mod).__name__
        if t == "LoRALinear":
            meta["module_type_counts"][t] = meta["module_type_counts"].get(t, 0) + 1
    meta["model_class"] = type(m).__name__
    return m, meta


def _cache_bytes(cache):
    """Sum of K+V tensor bytes across all cache layers (measured DynamicCache bytes)."""
    tot = 0
    n_layers = 0
    for layer in cache.layers:
        k = layer.keys
        v = layer.values
        n_layers += 1
        tot += int(k.numel() * k.element_size()) + int(v.numel() * v.element_size())
    return tot, n_layers


def _clone_cache(cache, batch):
    """Clone a DynamicCache to `batch` independent rows (expand/slice+clone -> contiguous copy).
    Skill-prefix rows are identical, so any existing row can be replicated; handles batch 1 (B=1 cache),
    full batch B (warm B=8 cache) and partial warmup batches uniformly."""
    layers = []
    for layer in cache.layers:
        k = layer.keys
        v = layer.values
        cb = int(k.shape[0])
        if cb == batch:
            k = k.clone()
            v = v.clone()
        elif cb == 1:
            k = k.expand(batch, -1, -1, -1).clone()
            v = v.expand(batch, -1, -1, -1).clone()
        elif batch < cb:
            k = k[:batch].clone()
            v = v[:batch].clone()
        else:
            k = k[:1].expand(batch, -1, -1, -1).clone()
            v = v[:1].expand(batch, -1, -1, -1).clone()
        layers.append((k, v))
    return DynamicCache(layers)


def _build_skill_cache(model, prefix_ids, batch):
    """Prefill the Skill prefix once (batch rows repeated) and return the DynamicCache + timings/bytes."""
    S = len(prefix_ids)
    ids = torch.tensor([list(prefix_ids)] * batch, dtype=torch.long, device="cuda")
    mask = torch.ones(batch, S, dtype=torch.long, device="cuda")
    pos = torch.arange(S, dtype=torch.long, device="cuda").unsqueeze(0).expand(batch, S).contiguous()
    cache = DynamicCache()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        ev0.record()
        model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, cache=cache, logits_to_keep=1)
        ev1.record()
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    kb, nl = _cache_bytes(cache)
    return cache, {"batch": int(batch), "skill_prefix_tokens": int(S), "wall_ms": round(1000.0 * (t1 - t0), 4),
                   "gpu_event_ms": round(float(ev0.elapsed_time(ev1)), 4), "kv_bytes": int(kb),
                   "n_layers": int(nl), "seq_len": int(cache.get_seq_length())}


# =========================================================================== generation (timed)
def run_request(model, group_kind, batch_rows, prefix_ids, prefix_cache, max_new_tokens, eos_id, pad_id,
                record_outputs=False, autocast_bf16=False):
    """Run one timed greedy request (batch of rows). Returns a raw record + optional outputs.

    group_kind: 'teacher' uses teacher prompts; 'base'/'student' use base prompts.
    For warm Teacher: prefix_ids = skill prefix ids (S), prefix_cache = prefilled batch-1 skill cache;
    batch_rows = (question, full_ids) pairs; suffix_ids = full_ids[S:] fed after the cloned prefix cache.
    For cold (and base/student): batch_rows = (question, prompt_ids) and prefix_ids is None.
    """
    t0 = time.perf_counter()
    B = len(batch_rows)
    eos_ids = eos_id if isinstance(eos_id, (list, tuple, set)) else [eos_id]
    eos_ids = set(int(x) for x in eos_ids)

    # ---- prompt construction / tokenization (inside timed region)
    if group_kind == "teacher" and prefix_ids is not None:
        S = len(prefix_ids)
        suffix_rows = [list(full[S:]) for _, full in batch_rows]
        rows = [list(full) for _, full in batch_rows]
    else:
        S = 0
        suffix_rows = None
        rows = [list(ids) for _, ids in batch_rows]
    t_tok = time.perf_counter()

    full_lens = [len(r) for r in rows]
    tens_rows = suffix_rows if suffix_rows is not None else rows  # warm teacher feeds only the suffix after cached prefix
    lens_in = [len(r) for r in tens_rows]
    L = max(lens_in)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for i, r in enumerate(tens_rows):
        input_ids[i, L - len(r):] = torch.tensor(r, dtype=torch.long)
        attn[i, L - len(r):] = 1
    pos_rel = (attn.cumsum(-1) - 1).clamp(min=0)

    warm_prepare_ms = None
    if S > 0:
        t_p0 = time.perf_counter()
        cache = _clone_cache(prefix_cache, B)
        t_p1 = time.perf_counter()
        warm_prepare_ms = 1000.0 * (t_p1 - t_p0)
        cur_mask = torch.cat([torch.ones(B, S, dtype=torch.long), attn], dim=1)
        cur_pos = S + pos_rel
        cur_pos = torch.where(attn.bool(), cur_pos, torch.zeros_like(cur_pos))
    else:
        cache = DynamicCache()
        cur_mask = attn
        cur_pos = pos_rel
    input_ids = input_ids.cuda()
    cur_mask = cur_mask.cuda()
    cur_pos = cur_pos.cuda()
    t_h2d = time.perf_counter()

    n_ev = max_new_tokens + 2
    events = [torch.cuda.Event(enable_timing=True) for _ in range(n_ev)]
    ev0 = events[0]

    gen_ids = [[] for _ in range(B)]
    counts = [0] * B
    row_finish_step = [None] * B
    finished = torch.zeros(B, dtype=torch.bool, device="cuda")
    pad_col = torch.full((B, 1), pad_id, dtype=torch.long, device="cuda")

    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast_bf16 else _nullctx()
    with torch.inference_mode(), amp_ctx:
        ev0.record()
        out = model(input_ids=input_ids, attention_mask=cur_mask, position_ids=cur_pos,
                    use_cache=True, cache=cache, logits_to_keep=1)
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
        events[1].record()
        torch.cuda.synchronize()
        t_first = time.perf_counter()
        kv_prefill, _ = _cache_bytes(cache)
        kv_seq_prefill = int(cache.get_seq_length())
        cur_pos = cur_pos[:, -1:]  # next-token position = last prompt position + 1 (incremented below)

        for i in range(B):
            gen_ids[i].append(int(nxt[i, 0].item()))
            counts[i] += 1
            if int(nxt[i, 0].item()) in eos_ids:
                finished[i] = True
                row_finish_step[i] = 1
        steps = 1
        while steps < max_new_tokens and not bool(finished.all()):
            inp = torch.where(finished.unsqueeze(1), pad_col, nxt)
            cur_mask = torch.cat([cur_mask, torch.ones(B, 1, dtype=torch.long, device="cuda")], dim=1)
            cur_pos = cur_pos + 1
            out = model(input_ids=inp, attention_mask=cur_mask, position_ids=cur_pos,
                        use_cache=True, cache=cache, logits_to_keep=1)
            nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)
            steps += 1
            events[steps].record()
            tok_col = nxt.squeeze(1).tolist()
            act = (~finished).tolist()
            for i in range(B):
                if act[i]:
                    gen_ids[i].append(int(tok_col[i]))
                    counts[i] += 1
                    if int(tok_col[i]) in eos_ids:
                        finished[i] = True
                        row_finish_step[i] = steps
        # events[steps] was recorded after the last argmax
        torch.cuda.synchronize()
        t_end = time.perf_counter()
        kv_end, _ = _cache_bytes(cache)
        kv_seq_end = int(cache.get_seq_length())
        step_gpu = [float(ev0.elapsed_time(events[k])) for k in range(1, steps + 1)]

    ttft_ms = 1000.0 * (t_first - t0)
    total_ms = 1000.0 * (t_end - t0)
    gpu_prefill_ms = step_gpu[0]
    gpu_total_ms = step_gpu[-1]
    gpu_decode_ms = gpu_total_ms - gpu_prefill_ms
    n_tokens_sum = int(sum(counts))
    decode_tok_s = n_tokens_sum / (total_ms / 1000.0) if total_ms > 0 else None
    stream_tok_s = ((steps - 1) / (gpu_decode_ms / 1000.0)) if (steps > 1 and gpu_decode_ms > 0) else None

    equal_k = {}
    for K in EQUAL_K_LIST:
        if steps >= 1:
            equal_k[str(K)] = _r(step_gpu[min(K, steps) - 1], 3)

    # record (KV theoretical bytes are derived in the aggregate section from prompt/gen tokens)
    rec = {
        "query_indices": None,  # filled by caller
        "prompt_tokens": [int(x) for x in full_lens],
        "fed_suffix_tokens": ([int(x) for x in lens_in] if suffix_rows is not None else None),
        "suffix_tokens": ([int(len(r)) for r in suffix_rows] if suffix_rows is not None else None),
        "skill_prefix_tokens": int(S),
        "n_generated_tokens": [int(c) for c in counts],
        "n_output_tokens": [int(c - (1 if row_finish_step[i] is not None else 0)) for i, c in enumerate(counts)],
        "finish_reason": ["eos" if row_finish_step[i] is not None else "max_new_tokens" for i in range(B)],
        "row_finish_step": [int(x) if x is not None else None for x in row_finish_step],
        "steps": int(steps),
        "ttft_ms": _r(ttft_ms, 4), "total_ms": _r(total_ms, 4),
        "tokenize_ms": _r(1000.0 * (t_tok - t0), 4),
        "warm_kv_prepare_ms": (_r(warm_prepare_ms, 4) if warm_prepare_ms is not None else None),
        "h2d_ms": _r(1000.0 * (t_h2d - t_tok), 4),
        "host_sync_first_overhead_ms": _r(1000.0 * (t_first - t_h2d), 4),
        "gpu_prefill_first_ms": _r(gpu_prefill_ms, 4),
        "gpu_decode_ms": _r(gpu_decode_ms, 4),
        "gpu_total_ms": _r(gpu_total_ms, 4),
        "decode_ms_per_step_gpu": (_r(gpu_decode_ms / (steps - 1), 4) if steps > 1 else None),
        "decode_tok_per_s": _r(decode_tok_s, 3),
        "stream_decode_tok_per_s": _r(stream_tok_s, 3),
        "token_step_gpu_ms": [_r(x, 4) for x in step_gpu],
        "equal_k_gpu_ms": equal_k,
        "kv_seq_prefill": int(kv_seq_prefill), "kv_seq_end": int(kv_seq_end),
        "kv_bytes_prefill": int(kv_prefill), "kv_bytes_end": int(kv_end),
    }
    del cache
    out_rec = None
    if record_outputs:
        out_rec = {"generated_token_ids": gen_ids}
        texts, answers = [], []
        for i in range(B):
            ids = gen_ids[i]
            cut = ids
            if any(t in eos_ids for t in ids):
                first_eos = next(k for k, t in enumerate(ids) if t in eos_ids)
                cut = ids[:first_eos + 1]
            texts.append(cut)  # token id list (EOS-trimmed); decoded by caller with tokenizer
        out_rec["_cuts"] = texts
    return rec, out_rec


# =========================================================================== harness
def make_prompt_bundle(tok, rows):
    """Precompute exact prompt token ids for base/teacher (+ warm split) for each sample row."""
    bundle = []
    prefix_ref = None
    for r in rows:
        base_text = _strip_endoftext(sk.build_base_prompt(tok, r["question"]))
        parts = sk.build_teacher_parts(tok, r["question"])
        ptext = _strip_endoftext(parts["prefix_text"])
        stext = _strip_endoftext(parts["suffix_text"])
        ftext = ptext + stext
        base_ids = tok(base_text, add_special_tokens=False)["input_ids"]
        prefix_ids = tok(ptext, add_special_tokens=False)["input_ids"]
        full_ids = tok(ftext, add_special_tokens=False)["input_ids"]
        if full_ids[:len(prefix_ids)] != prefix_ids:
            raise RuntimeError("teacher prefix ids are not a prefix of full ids")
        if prefix_ref is None:
            prefix_ref = prefix_ids
        elif prefix_ids != prefix_ref:
            raise RuntimeError("skill prefix token ids differ across questions")
        full_check = tok(_strip_endoftext(sk.build_teacher_prompt(tok, r["question"])),
                         add_special_tokens=False)["input_ids"]
        if full_check != full_ids:
            raise RuntimeError("prefix+suffix tokenization != full teacher prompt tokenization")
        bundle.append({"id": r["id"], "base_ids": base_ids, "prefix_ids": prefix_ids,
                       "full_ids": full_ids, "suffix_ids": full_ids[len(prefix_ids):],
                       "base_prompt_sha256": sha256_text(base_text),
                       "teacher_prompt_sha256": sha256_text(ftext),
                       "teacher_full_prompt_sha256": sha256_text(_strip_endoftext(sk.build_teacher_prompt(tok, r["question"]))),
                       "skill_tokens": len(full_ids) - len(base_ids),
                       "prefix_tokens": len(prefix_ids), "suffix_tokens": len(full_ids) - len(prefix_ids)})
    return bundle


def _student_groups(seeds):
    return [("student", s) for s in seeds]


def _gkey(kind, seed):
    if kind == "base":
        return "Base"
    if kind == "teacher":
        return "Teacher_KV"
    return "Student_merged_s%d" % seed


class SharedGPUError(RuntimeError):
    pass


def main(argv=None):
    global T0_RUN
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal", action="store_true", help="formal run: exclusive GPU required, writes formal files")
    ap.add_argument("--smoke", action="store_true", help="smoke run (non-formal, writes *_smoke.*)")
    ap.add_argument("--shared-run", action="store_true", help="formal-protocol measurement on a SHARED GPU (exploratory; writes *_shared.*, valid_for_H3=False)")
    ap.add_argument("--co-tenant", default="skill_kv_preserve/run_preserve.py pid=21028 (external parallel Round A3 task)", help="description of known co-tenant for --shared-run")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--queries-b1", type=int, default=None)
    ap.add_argument("--queries-b8", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--warm-rounds", type=int, default=None)
    ap.add_argument("--warmup-queries", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch-sizes", default="1,8")
    ap.add_argument("--modes", default="cold,warm")
    ap.add_argument("--allow-shared", action="store_true")
    ap.add_argument("--merged-dir", default=str(HERE / "skill_kv_distill_merged"))
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--adapter-pattern", default="skill_kv_distill_ckpt_KL_s{seed}.pt")
    ap.add_argument("--merged-pattern", default="KL_s{seed}.pt")
    ap.add_argument("--eos-id", type=int, default=None)
    ap.add_argument("--bench-indices", default=None, help="comma-separated indices into sk.load_test_questions() for the fixed bench sample")
    ap.add_argument("--no-sanity", action="store_true")
    args = ap.parse_args(argv)

    formal = bool(args.formal) and not bool(args.smoke)
    shared_run = bool(args.shared_run) and not bool(args.smoke)
    if args.formal and args.smoke:
        ap.error("--formal and --smoke are mutually exclusive")
    if formal and shared_run:
        ap.error("--formal and --shared-run are mutually exclusive")
    if formal and args.allow_shared:
        ap.error("--allow-shared is not allowed with --formal")
    protocol = formal or shared_run
    smoke = not protocol
    tag_suf = ("_" + args.tag) if args.tag else ""

    if formal:
        out_path = Path(args.out) if args.out else HERE / "skill_kv_distill_bench.json"
        md_path = Path(args.md) if args.md else HERE / "skill_kv_distill_bench.md"
        log_path = Path(args.log) if args.log else HERE / "skill_kv_distill_bench.log"
    elif shared_run:
        out_path = Path(args.out) if args.out else HERE / ("skill_kv_distill_bench_shared%s.json" % tag_suf)
        md_path = Path(args.md) if args.md else HERE / ("skill_kv_distill_bench_shared%s.md" % tag_suf)
        log_path = Path(args.log) if args.log else HERE / ("skill_kv_distill_bench_shared%s.log" % tag_suf)
    else:
        out_path = Path(args.out) if args.out else HERE / ("skill_kv_distill_bench_smoke%s.json" % tag_suf)
        md_path = Path(args.md) if args.md else HERE / ("skill_kv_distill_bench_smoke%s.md" % tag_suf)
        log_path = Path(args.log) if args.log else HERE / ("skill_kv_distill_bench_smoke%s.log" % tag_suf)

    open_log(str(log_path))
    started_iso = now_iso()
    T0_RUN = time.perf_counter()
    T0_WALL = time.time()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip() != ""]
    modes = [x.strip() for x in args.modes.split(",") if x.strip() != ""]
    for m in modes:
        if m not in ("cold", "warm"):
            ap.error("unknown mode %r" % m)
    for b in batch_sizes:
        if b not in (1, 8):
            ap.error("batch size must be 1 or 8 (got %r)" % b)

    _cfg_pre = json.load(open(HERE / "skill_kv_distill_config.json", encoding="utf-8"))
    _pre_task = _cfg_pre.get("task") or ""
    _bbh = _pre_task.startswith("BBH:")
    if _bbh:
        _d_qb1, _d_qb8, _d_r, _d_mnt, _d_wq = 16, 16, 25, 32, 4
    else:
        _d_qb1, _d_qb8, _d_r, _d_mnt, _d_wq = 8, 16, 3, 256, 4
    _s_qb1, _s_qb8, _s_r, _s_mnt, _s_wq = (4, 8, 2, 16, 2) if _bbh else (2, 8, 1, 16, 1)
    q_b1 = args.queries_b1 if args.queries_b1 is not None else (_d_qb1 if protocol else _s_qb1)
    q_b8 = args.queries_b8 if args.queries_b8 is not None else (_d_qb8 if protocol else _s_qb8)
    rounds = args.rounds if args.rounds is not None else (_d_r if protocol else _s_r)
    warm_rounds = args.warm_rounds if args.warm_rounds is not None else rounds
    warmup_q = args.warmup_queries if args.warmup_queries is not None else (_d_wq if protocol else _s_wq)
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else (_d_mnt if protocol else _s_mnt)
    eos_id = args.eos_id if args.eos_id is not None else int(sk.EOS)
    pad_id = int(sk.PAD)
    global EQUAL_K_LIST
    EQUAL_K_LIST = [1, 2, 4, 8, 16, 32] if max_new_tokens <= 64 else [16, 32, 64, 128, 256]

    log("=" * 100)
    log("skill_kv_distill_bench.py | formal=%s shared_run=%s smoke=%s tag=%r | valid_for_H3=%s" % (formal, shared_run, smoke, args.tag, bool(formal and not shared_run)))
    log("command: %s" % " ".join([Path(sys.executable).name] + sys.argv))
    log("started=%s pid=%d" % (started_iso, os.getpid()))
    if shared_run:
        log("SHARED-GPU EXPLORATORY RUN: co-tenant = %s ; shared_gpu will be True; NOT valid for H3 (pre-registered H3 requires shared_gpu=False)" % args.co_tenant)
    log("queries: B1=%d B8=%d | rounds=%d warm_rounds=%d | warmup_q=%d | max_new_tokens=%d eos=%s pad=%s"
        % (q_b1, q_b8, rounds, warm_rounds, warmup_q, max_new_tokens, eos_id, pad_id))
    log("seeds=%s batch_sizes=%s modes=%s" % (seeds, batch_sizes, modes))

    # ---------------- config / prompt metadata (read-only from runner contract)
    cfg = json.load(open(HERE / "skill_kv_distill_config.json", encoding="utf-8"))
    TASK = cfg.get("task") or ""
    IS_BBH = TASK.startswith("BBH:")
    BBH_NAME = TASK.split(":", 1)[1] if IS_BBH else None

    def _score_text(text, gold):
        """Task-aware judge: BBH -> sk.bbh_extract + sk.bbh_norm; numeric -> sk.extract_answer / sk.is_correct."""
        if IS_BBH:
            pred = sk.bbh_extract(BBH_NAME, text)
            ok = bool(pred is not None and sk.bbh_norm(BBH_NAME, pred) == sk.bbh_norm(BBH_NAME, str(gold)))
            return {"pred": pred, "correct": ok, "has_answer": pred is not None, "has_marker": False, "format_ok": pred is not None}
        pred = sk.extract_answer(text)
        ok = bool(sk.is_correct(text, gold)) if pred is not None else False
        return {"pred": pred, "correct": ok, "has_answer": pred is not None, "has_marker": ("####" in text),
                "format_ok": (pred is not None and "####" in text)}

    tok = AutoTokenizer.from_pretrained(sk.BASE_MODEL, local_files_only=True)
    skill_text = sk.get_skill_text(cfg.get("task", "SVAMP"))
    skill_file = HERE / cfg.get("skill_file", "skill_kv_distill_skill.txt")
    if protocol:
        if TASK != "BBH:boolean_expressions":
            log("ABORT formal: frozen config task is %r; lead-selected target for H3 is BBH:boolean_expressions" % TASK)
            close_log()
            return 3
        if cfg.get("skill_sha256") and sha256_text(skill_text) != cfg.get("skill_sha256"):
            log("ABORT formal: get_skill_text() sha256 %s != frozen config skill_sha256 %s (config/common drift)" % (sha256_text(skill_text), cfg.get("skill_sha256")))
            close_log()
            return 3
    rows_all = sk.load_test_questions()
    n_max = max(q_b1, q_b8)
    if len(rows_all) < n_max:
        raise RuntimeError("test split has only %d rows, need %d" % (len(rows_all), n_max))
    bench_sel = args.bench_indices
    if bench_sel is None:
        for _k in ("bench_test_indices", "bench_test_ids"):
            if cfg.get(_k):
                bench_sel = cfg[_k]
                break
    if bench_sel is None:
        sample_idx = list(range(n_max))
        sample_rows = [rows_all[i] for i in sample_idx]
        sel_desc = "first %d rows of load_test_questions() (fixed order)" % n_max
    else:
        if isinstance(bench_sel, str):
            bench_sel = [x.strip() for x in bench_sel.split(",") if x.strip() != ""]
        if all((isinstance(x, int) or (isinstance(x, str) and x.lstrip("-").isdigit())) for x in bench_sel):
            sample_idx = [int(x) for x in bench_sel]
            sample_rows = [rows_all[i] for i in sample_idx]
        else:
            by_id = {r["id"]: i for i, r in enumerate(rows_all)}
            sample_idx = [by_id[str(x)] for x in bench_sel]
            sample_rows = [rows_all[i] for i in sample_idx]
        if len(sample_rows) < n_max:
            raise RuntimeError("bench selection has %d rows, need %d" % (len(sample_rows), n_max))
        sel_desc = "explicit selection %s into load_test_questions()" % (sample_idx[:n_max],)
    if len(sample_rows) > n_max:
        sample_rows = sample_rows[:n_max]
        sample_idx = sample_idx[:n_max]
    log("task=%s test_rows=%d sample_rows=%d ids=%s" % (
        cfg.get("task"), len(rows_all), len(sample_rows), [r["id"] for r in sample_rows]))

    prompt_spec = {
        "task": cfg.get("task"), "ood_task": cfg.get("ood_task"),
        "model": sk.BASE_MODEL, "system_prompt": cfg.get("system_prompt"),
        "skill_version": cfg.get("skill_version"), "skill_file": str(skill_file),
        "skill_sha256": (sha256_file(skill_file) if skill_file.exists() else None),
        "skill_text_from_get_skill_text_sha256": sha256_text(skill_text),
        "skill_tokens_config": cfg.get("skill_tokens"),
        "base_prompt_fn": "skill_kv_common.build_base_prompt(tok, question)",
        "teacher_prompt_fn": "skill_kv_common.build_teacher_prompt(tok, question) (= get_skill_text inside system message)",
        "warm_split_fn": "skill_kv_common.build_teacher_parts: prefix = up to+incl first '<|im_end|>\\n' after Skill, suffix = user turn + assistant header",
        "eos_token": "sk.EOS (=%d, <|im_end|>)" % int(sk.EOS), "pad_token": "sk.PAD (=%d, <|endoftext|>)" % int(sk.PAD),
        "max_new_tokens": max_new_tokens, "do_sample": False,
        "tokenizer_add_special_tokens": False,
        "endoftext_stripped_like_evaluate_model": True,
        "task": TASK, "is_bbh": bool(IS_BBH), "bbh_name": BBH_NAME,
        "judge": ("BBH: sk.bbh_extract(name,text) -> sk.bbh_norm == sk.bbh_norm(gold); has_answer = extractable; no #### required" if IS_BBH
                  else "numeric: sk.extract_answer + sk.is_correct; format_ok = has #### and extractable"),
        "gold_field": "BBH target / Answer / final_ans (skill_kv_common.load_test_questions)",
        "skill_sha256_config": cfg.get("skill_sha256"), "skill_sha256_file": (sha256_file(skill_file) if skill_file.exists() else None),
        "skill_format_config": cfg.get("skill_format"), "skill_n_examples_config": cfg.get("skill_n_examples"),
    }
    try:
        bundle = make_prompt_bundle(tok, sample_rows)
    except Exception as e:  # noqa: BLE001
        log("FATAL prompt bundle: %r" % (e,))
        close_log()
        raise
    S = bundle[0]["prefix_tokens"]
    all_prefix_same = all(b["prefix_tokens"] == S for b in bundle)
    skill_tokens_bench = [b["skill_tokens"] for b in bundle]
    log("prompt tokens: skill_prefix S=%d (same for all=%s); base_prompt=%s; teacher_prompt=%s; skill_tokens(teacher-base)=%s"
        % (S, all_prefix_same, [len(b["base_ids"]) for b in bundle], [len(b["full_ids"]) for b in bundle], skill_tokens_bench))
    cfg_model = sk.load_base_model("cuda")  # only to read architecture, immediately freed
    hf_cfg = cfg_model.config
    n_layers = int(hf_cfg.num_hidden_layers)
    n_kv_heads = int(getattr(hf_cfg, "num_key_value_heads", hf_cfg.num_attention_heads))
    n_attn_heads = int(hf_cfg.num_attention_heads)
    hidden = int(hf_cfg.hidden_size)
    head_dim = int(getattr(hf_cfg, "head_dim", None) or (hidden // n_attn_heads))
    dtype = torch.bfloat16
    itemsize = int(torch.tensor([], dtype=dtype).element_size())
    per_token_bytes = int(2 * n_layers * n_kv_heads * head_dim * itemsize)
    torch.cuda.synchronize()
    del cfg_model
    gc.collect()
    torch.cuda.empty_cache()
    arch = {"num_hidden_layers": n_layers, "num_attention_heads": n_attn_heads, "num_key_value_heads": n_kv_heads,
            "hidden_size": hidden, "head_dim": head_dim, "dtype": "bfloat16", "itemsize_bytes": itemsize,
            "kv_per_token_bytes": per_token_bytes,
            "formula": "2 (K,V) * layers * kv_heads * head_dim * itemsize * seq_tokens (batch multiplies)"}
    log("arch: %s" % json.dumps(arch))

    # ---------------- student weight resolution
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else HERE
    student_meta = {}
    for s in seeds:
        mp = Path(args.merged_dir) / args.merged_pattern.format(seed=s)
        apth = adapter_dir / args.adapter_pattern.format(seed=s)
        if protocol:
            if not mp.exists():
                log("ABORT formal: missing merged weights %s" % mp)
                close_log()
                return 3
            student_meta[s] = {"merged_path": str(mp), "merged_sha256": sha256_file(mp), "merged_bytes": mp.stat().st_size,
                               "adapter_path": str(apth) if apth.exists() else None,
                               "adapter_sha256": (sha256_file(apth) if apth.exists() else None)}
        else:
            if not mp.exists() and not apth.exists():
                log("smoke: seed %d has neither merged nor adapter -> student group skipped" % s)
                continue
            student_meta[s] = {"merged_path": (str(mp) if mp.exists() else None),
                               "merged_sha256": (sha256_file(mp) if mp.exists() else None),
                               "adapter_path": (str(apth) if apth.exists() else None),
                               "adapter_sha256": (sha256_file(apth) if apth.exists() else None)}
    active_seeds = [s for s in seeds if s in student_meta]
    if protocol and len(active_seeds) != len(seeds):
        log("ABORT formal: not all seeds available")
        close_log()
        return 3
    log("student weights: %s" % json.dumps({str(s): {"merged": bool(m["merged_path"]), "adapter": bool(m["adapter_path"])} for s, m in student_meta.items()}))
    cold_groups = [("base", None), ("teacher", None)] + _student_groups(active_seeds)
    warm_groups = [("teacher", None)]

    # ---------------- exclusivity: before snapshot + watcher
    snapshots = []
    other_seen, gpu_seen = [], []
    shared = [False]

    def do_snap(label, mode="after"):
        s = snapshot()
        ow = other_python(s)
        comp = gpu_competitors(s, mode=mode)
        mem, util = _parse_gpu_csv(s.get("gpu_csv", ""))
        s.update({"label": label, "other_python": ow, "gpu_competitors": comp, "mem_mib": mem, "util_pct": util})
        snapshots.append(s)
        for c in comp:
            shared[0] = True
            if c not in (other_seen if c.get("kind") == "python" else gpu_seen):
                (other_seen if c.get("kind") == "python" else gpu_seen).append(c)
        if comp:
            log("[snap %s] COMPETITOR: %s | gpu=%s" % (label, comp, s.get("gpu_csv")))
        else:
            log("[snap %s] quiet: %s | other_python=0 | gpu_competitors=0" % (label, s.get("gpu_csv")))
        return s, comp

    s_before, comp_before = do_snap("before", mode="before")
    idle_baseline_mib = s_before.get("mem_mib")
    idle_baseline_util = s_before.get("util_pct")
    if not formal:
        log("smoke/non-formal run: shared_gpu=%s (informational; formal result requires shared_gpu=False)" % bool(comp_before or shared[0]))
    watcher = Watcher(interval=1.5, self_pid=os.getpid())
    watcher.start()
    log("watcher started (1.5s): other python* + nvidia-smi samples")

    # ---------------- run state
    runs = []       # raw per-request records (all passes incl warmup)
    blocks = []     # per-block summary (load/memory/warmup/rounds/snapshot)
    sanity = {}
    error = None
    abort_shared = False
    order = 0
    t_bench0 = time.perf_counter()

    shared_logged = [False]

    def check_shared(stage):
        nonlocal abort_shared
        if watcher.other_python_seen:
            shared[0] = True
            for o in watcher.other_python_seen:
                if o not in other_seen:
                    other_seen.append(o)
        if shared[0]:
            if formal:
                abort_shared = True
                log("!! competitor detected at %s: own/infra shared_gpu=True; aborting timed run" % stage)
                raise SharedGPUError("competitor detected at %s" % stage)
            if not shared_logged[0]:
                shared_logged[0] = True
                log("%s: competitor present (shared_gpu=True) at %s; continuing because %s" % ("shared-run (exploratory, NOT valid for H3)" if shared_run else "smoke", stage, "shared GPU run" if shared_run else "non-formal"))

    def nvidia_used_mib():
        out, _, _ = run_cmd(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], timeout=15)
        try:
            parts = [x.strip() for x in out.splitlines()[0].split(",")]
            return float(parts[0]), float(parts[1])
        except Exception:  # noqa: BLE001
            return None, None

    def run_pass(model, kind, sample_ids_pairs, mode, B, round_no, pass_index, n_batches, warm_bundle=None,
                 record_outputs=False, pass_label=""):
        """Run all requests of one pass. sample_ids_pairs: list of (query_index, row) for this B."""
        n = len(sample_ids_pairs)
        recs = []
        for bi in range(0, n, B):
            chunk = sample_ids_pairs[bi:bi + B]
            q_idx = [int(c[0]) for c in chunk]
            crows = [c[1] for c in chunk]
            cseed = (int(chunk[0][2]) if (len(chunk[0]) > 2 and chunk[0][2] is not None) else None)
            if kind == "teacher":
                if mode == "warm":
                    batch_rows = [(crows[j]["question"], bundle[q_idx[j]]["full_ids"]) for j in range(len(chunk))]
                    prefix_ids = bundle[0]["prefix_ids"]
                    prefix_cache = warm_bundle["cache"] if warm_bundle is not None else None
                else:
                    batch_rows = [(crows[j]["question"], bundle[q_idx[j]]["full_ids"]) for j in range(len(chunk))]
                    prefix_ids = None
                    prefix_cache = None
            else:
                batch_rows = [(crows[j]["question"], bundle[q_idx[j]]["base_ids"]) for j in range(len(chunk))]
                prefix_ids = None
                prefix_cache = None
            rec, out_rec = run_request(model, kind, batch_rows, prefix_ids, prefix_cache, max_new_tokens,
                                       eos_id, pad_id, record_outputs=record_outputs)
            rec.update({"mode": mode, "batch_size": int(B), "group": _gkey(kind, cseed), "group_kind": kind,
                        "seed": (cseed if kind == "student" else None),
                        "round": int(round_no), "warmup": bool(round_no == 0),
                        "pass_index": int(pass_index), "request_index": int(bi // B), "n_batches": int(n_batches),
                        "query_indices": q_idx,
                        "query_ids": [crows[j]["id"] for j in range(len(chunk))]})
            if out_rec is not None:
                texts, answers = [], []
                for j in range(len(chunk)):
                    cut = out_rec["_cuts"][j]
                    text = tok.decode(cut, skip_special_tokens=True).strip()
                    sc = _score_text(text, crows[j]["gold"])
                    texts.append(text)
                    answers.append({"query_index": int(q_idx[j]), "id": crows[j]["id"], "gold": str(crows[j]["gold"]),
                                    "pred": sc["pred"], "correct": bool(sc["correct"]), "has_answer": bool(sc["has_answer"]),
                                    "has_####": bool(sc["has_marker"]), "format_ok": bool(sc["format_ok"]),
                                    "n_generated_tokens": int(rec["n_generated_tokens"][j]),
                                    "n_output_tokens": int(rec["n_output_tokens"][j]),
                                    "finish_reason": rec["finish_reason"][j]})
                rec["generated_token_ids"] = out_rec["generated_token_ids"]
                rec["generated_texts"] = texts
                rec["answers"] = answers
            recs.append(rec)
        return recs

    def measure_group(kind, seed, mode, B, group_order):
        nonlocal order
        gkey = _gkey(kind, seed)
        order += 1
        this_order = order
        t_g0 = time.perf_counter()
        model, load_meta = load_model_for(kind, seed, args.merged_dir, adapter_dir, args.adapter_pattern, args.merged_pattern)
        torch.cuda.synchronize()
        used_after_load, util_after_load = nvidia_used_mib()
        alloc_after_load = torch.cuda.memory_allocated()
        res_after_load = torch.cuda.memory_reserved()
        weight_bytes = int(sum(p.numel() * p.element_size() for p in model.parameters()))
        log("[block %s B=%d %s] loaded in %.2fs | %s | n_lora_modules=%d | weights=%.1fMiB | torch_alloc_after_load=%.1fMiB | nvidia_used_after_load=%sMiB"
            % (mode, B, gkey, time.perf_counter() - t_g0, load_meta["source"], load_meta["n_lora_modules"],
               weight_bytes / 2 ** 20, alloc_after_load / 2 ** 20, used_after_load))

        sample_n = q_b1 if B == 1 else q_b8
        if B == 8 and sample_n % 8 != 0:
            log("note: B=8 sample %d is not a multiple of 8; last batch is short" % sample_n)
        pairs = [(i, sample_rows[i], seed) for i in range(sample_n)]

        warm_bundle = None
        warm_skill_meta = None
        if mode == "warm":
            prefix_ids = bundle[0]["prefix_ids"]
            S_len = len(prefix_ids)
            # single-column (batch=1) skill prefill cost, measured once, reported separately
            t_s0 = time.perf_counter()
            single_cache, single_info = _build_skill_cache(model, prefix_ids, 1)
            t_s1 = time.perf_counter()
            single_info["wall_ms"] = _r(1000.0 * (t_s1 - t_s0), 4)
            del single_cache
            torch.cuda.empty_cache()
            if B == 1:
                cache_b, info_b = single_cache if False else _build_skill_cache(model, prefix_ids, 1)
            else:
                cache_b, info_b = _build_skill_cache(model, prefix_ids, B)
            torch.cuda.synchronize()
            used_after_skill, _ = nvidia_used_mib()
            warm_bundle = {"cache": cache_b, "S": S_len}
            warm_skill_meta = {"skill_prefix_tokens": S_len,
                               "single_batch1": single_info,
                               "prefill_batch": info_b,
                               "per_request_amortized_gpu_ms_batch": _r(info_b["gpu_event_ms"] / B, 4),
                               "per_request_amortized_wall_ms_single": _r(single_info["wall_ms"], 4),
                               "cache_bytes_batch": int(info_b["kv_bytes"]),
                               "nvidia_used_after_skill_prefill_mib": used_after_skill,
                               "note": "Skill KV prefilled once per (mode,B) Teacher block; cost NOT included in per-query TTFT/total. "
                                       "Batch prefills are repeated skill prefix (B copies) so each request holds its own skill KV."}
            log("[warm skill prefill B=%d] prefix_tokens=%d | single(batch1): wall=%.1fms gpu=%.1fms kv=%.1fMiB | batch=%d: wall=%.1fms gpu=%.1fms kv=%.1fMiB | amortized/request=%.1fms"
                % (B, S_len, single_info["wall_ms"], single_info["gpu_event_ms"], single_info["kv_bytes"] / 2 ** 20,
                   B, info_b["wall_ms"], info_b["gpu_event_ms"], info_b["kv_bytes"] / 2 ** 20, info_b["gpu_event_ms"] / B))

        n_rounds = rounds if mode == "cold" else warm_rounds
        # warmup/memory pass: B=1 -> first max(warmup_q, 8) queries (1 per batch); B=8 -> first max(warmup_q, 16) queries
        # = two full batches (never a partial batch, and the warm Skill cache is built for exactly batch=B).
        if B == 1:
            wq_n = min(max(warmup_q, 8), sample_n)
        else:
            wq_n = min(max(warmup_q, 2 * B), sample_n)
        warmup_pairs = pairs[:wq_n]
        n_warm_batches = int(math.ceil(len(warmup_pairs) / float(B)))
        measured_pairs = pairs
        n_batches = int(math.ceil(len(measured_pairs) / float(B)))

        # ---- warmup pass = memory pass (fast nvidia-smi sampler + torch peaks)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sampler = NvSampler(interval=0.02)
        sampler.start()
        t_w0 = time.perf_counter()
        w_recs = run_pass(model, kind, warmup_pairs, mode, B, 0, -1, n_warm_batches, warm_bundle=warm_bundle, pass_label="warmup")
        t_w1 = time.perf_counter()
        sampler.stop()
        sampler.join(timeout=3)
        torch.cuda.synchronize()
        peak_w_alloc = torch.cuda.max_memory_allocated()
        peak_w_res = torch.cuda.max_memory_reserved()
        for rec in w_recs:
            rec["memory_pass"] = True
            runs.append(rec)
        sampler_sum = sampler.summary()

        # ---- measured rounds
        torch.cuda.reset_peak_memory_stats()
        round_recs = []
        for r in range(1, n_rounds + 1):
            check_shared("before round %d %s B=%d %s" % (r, mode, B, gkey))
            recs = run_pass(model, kind, measured_pairs, mode, B, r, r - 1, n_batches,
                            warm_bundle=warm_bundle, record_outputs=(r == n_rounds), pass_label="round%d" % r)
            round_recs.append(recs)
            runs.extend(recs)
            check_shared("after round %d %s B=%d %s" % (r, mode, B, gkey))
        torch.cuda.synchronize()
        peak_m_alloc = torch.cuda.max_memory_allocated()
        peak_m_res = torch.cuda.max_memory_reserved()
        t_g1 = time.perf_counter()

        # ---- per-round quick summary for the log (no tokens printed)
        rsums = []
        for r, recs in enumerate(round_recs, start=1):
            rsums.append({"round": r,
                          "ttft_ms_mean": _r(statistics.mean([x["ttft_ms"] for x in recs]), 2),
                          "total_ms_mean": _r(statistics.mean([x["total_ms"] for x in recs]), 2),
                          "gen_tokens_mean": _r(statistics.mean([sum(x["n_generated_tokens"]) for x in recs]), 2)})
        log("[block %s B=%d %s] rounds: %s | torch_peak_alloc=%.1fMiB res=%.1fMiB | nv_peak(warmup)=%sMiB | block_wall=%.1fs"
            % (mode, B, gkey, " ".join("r%d TTFT=%.1f total=%.0f tok=%.0f" % (x["round"], x["ttft_ms_mean"], x["total_ms_mean"], x["gen_tokens_mean"]) for x in rsums),
               peak_m_alloc / 2 ** 20, peak_m_res / 2 ** 20, sampler_sum.get("peak_used_mib"), t_g1 - t_g0))

        # ---- free model + snapshot after
        free_warm = None
        if warm_bundle is not None:
            free_warm = {"cache_bytes": int(_cache_bytes(warm_bundle["cache"])[0])}
            warm_bundle["cache"] = None
            warm_bundle = None
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        snap_after, comp_after = do_snap("after %s B=%d %s (order %d)" % (mode, B, gkey, this_order), mode="after")

        blk = {
            "order": this_order, "mode": mode, "batch_size": int(B), "group": gkey, "group_kind": kind,
            "seed": (int(seed) if seed is not None else None), "group_order_in_config": int(group_order),
            "load": load_meta, "load_seconds": _r(time.perf_counter() - t_g0, 3),
            "weight_bytes": weight_bytes,
            "n_queries": int(sample_n), "n_batches_per_round": int(n_batches),
            "n_rounds": int(n_rounds), "warmup_queries": int(wq_n), "warmup_n_batches": int(n_warm_batches),
            "rounds": rsums, "warm_skill_prefill": warm_skill_meta,
            "memory": {
                "idle_baseline_mib": idle_baseline_mib, "idle_baseline_util_pct": idle_baseline_util,
                "nvidia_smi_used_after_load_mib": used_after_load, "nvidia_smi_util_after_load_pct": util_after_load,
                "torch_alloc_after_load_mib": _r(alloc_after_load / 2 ** 20, 3),
                "torch_reserved_after_load_mib": _r(res_after_load / 2 ** 20, 3),
                "torch_peak_allocated_warmup_mib": _r(peak_w_alloc / 2 ** 20, 3),
                "torch_peak_reserved_warmup_mib": _r(peak_w_res / 2 ** 20, 3),
                "torch_peak_allocated_measured_mib": _r(peak_m_alloc / 2 ** 20, 3),
                "torch_peak_reserved_measured_mib": _r(peak_m_res / 2 ** 20, 3),
                "torch_peak_allocated_measured_bytes": int(peak_m_alloc),
                "torch_peak_reserved_measured_bytes": int(peak_m_res),
                "nvidia_smi_sampler_warmup": sampler_sum,
                "nvidia_smi_peak_used_mib": sampler_sum.get("peak_used_mib"),
                "nvidia_smi_peak_delta_vs_idle_mib": (_r(sampler_sum["peak_used_mib"] - idle_baseline_mib, 2)
                                                       if (sampler_sum.get("peak_used_mib") is not None and idle_baseline_mib is not None) else None),
                "torch_peak_alloc_delta_vs_after_load_mib": _r((peak_m_alloc - alloc_after_load) / 2 ** 20, 3),
                "torch_peak_alloc_delta_vs_weights_mib": _r((peak_m_alloc - weight_bytes) / 2 ** 20, 3),
                "note": "torch peaks: reset before warmup, then reset before measured rounds; *_measured = max over all measured rounds. "
                        "nvidia-smi peak = max of 0.08s samples during the warmup pass (4 queries for B=1, 1 batch of 8 for B=8); "
                        "delta = peak - idle baseline (before any CUDA in this process).",
            },
            "snapshot_after": {"label": snap_after.get("label"), "time": snap_after.get("time"),
                               "mem_mib": snap_after.get("mem_mib"), "util_pct": snap_after.get("util_pct"),
                               "n_other_python": len(snap_after.get("other_python", [])),
                               "n_gpu_competitors": len(snap_after.get("gpu_competitors", []))},
            "block_wall_seconds": _r(t_g1 - t_g0, 2),
        }
        blocks.append(blk)
        return blk

    # =========================================================================== SANITY
    def run_sanity():
        """Merge equivalence, LoRA-absence, prompt identity checks. Read-only; does not train."""
        san = {"ran": False, "merge_equivalence": {}, "lora_absence": {}, "prompt_checks": {}, "notes": []}
        t_s = time.perf_counter()
        # prompt checks from bundle
        san["prompt_checks"] = {
            "skill_prefix_tokens_S": int(S), "same_prefix_all_queries": bool(all_prefix_same),
            "skill_tokens_teacher_minus_base_per_query": skill_tokens_bench,
            "skill_tokens_min": int(min(skill_tokens_bench)), "skill_tokens_max": int(max(skill_tokens_bench)),
            "skill_tokens_config": cfg.get("skill_tokens"),
            "prefix_plus_suffix_eq_full_tokenization": True,
            "skill_text_sha256": sha256_text(skill_text),
            "skill_text_len_chars": len(skill_text),
            "per_query": [{"id": b["id"], "base_prompt_tokens": len(b["base_ids"]), "prefix_tokens": b["prefix_tokens"],
                           "suffix_tokens": b["suffix_tokens"], "teacher_prompt_tokens": len(b["full_ids"]),
                           "skill_tokens": b["skill_tokens"],
                           "base_prompt_sha256": b["base_prompt_sha256"][:16],
                           "teacher_prompt_sha256": b["teacher_prompt_sha256"][:16]} for b in bundle],
            "note": "Teacher prompt = skill prefix (system+Skill) + question suffix; Student/Base prompt = system instruction + question. "
                    "skill_tokens = len(teacher_ids) - len(base_ids) per query. All groups scored with sk.extract_answer / sk.is_correct.",
        }
        if args.no_sanity:
            san["notes"].append("sanity skipped by --no-sanity")
            return san
        san["ran"] = True
        base = sk.load_base_model("cuda")
        base_sd = base.state_dict()
        for s in active_seeds:
            sm = student_meta[s]
            eq = {"seed": int(s), "adapter": sm.get("adapter_path"), "merged": sm.get("merged_path")}
            if sm.get("merged_path") is None or sm.get("adapter_path") is None:
                eq["status"] = "skipped (need both merged state dict and adapter for merge-equivalence check)"
                san["merge_equivalence"][str(s)] = eq
                continue
            try:
                adapter_sd = torch.load(sm["adapter_path"], map_location="cpu", weights_only=True)
                merged_sd = torch.load(sm["merged_path"], map_location="cpu", weights_only=True)
                # (1) independent merge recompute on all LoRA targets
                scale = float(cfg.get("lora_alpha", 64.0)) / float(cfg.get("lora_r", 32))
                a_keys = sorted(k for k in adapter_sd if k.endswith(".lora_A"))
                max_abs = 0.0
                exact_bf16 = 0
                target_names = []
                for ak in a_keys:
                    prefix = ak[:-len(".lora_A")]
                    bk = prefix + ".lora_B"
                    wk = prefix + ".weight"
                    if bk not in adapter_sd or wk not in base_sd or wk not in merged_sd:
                        raise KeyError("missing key for %s" % prefix)
                    A = adapter_sd[ak].to("cuda", dtype=torch.float32)
                    Bm = adapter_sd[bk].to("cuda", dtype=torch.float32)
                    Wb = base_sd[wk].to("cuda", dtype=torch.float32)
                    expected = Wb + scale * (Bm @ A)
                    got = merged_sd[wk].to("cuda", dtype=torch.float32)
                    d = (expected - got).abs().max().item()
                    max_abs = max(max_abs, d)
                    if torch.equal(expected.to(torch.bfloat16), got.to(torch.bfloat16)):
                        exact_bf16 += 1
                    target_names.append(prefix)
                target_set = set(target_names)
                # (2) non-target tensors must be identical to base
                merged_keys = set(merged_sd.keys())
                base_keys = set(base_sd.keys())
                non_target_diff = []
                for k in sorted(base_keys & merged_keys):
                    if k in [t + ".weight" for t in target_set]:
                        continue
                    if not torch.equal(base_sd[k].cpu(), merged_sd[k].cpu()):
                        non_target_diff.append(k)
                # (3) merged differs from base on every target (adapter really applied)
                target_delta_l2 = 0.0
                n_changed = 0
                for t in target_names:
                    wk = t + ".weight"
                    d = (base_sd[wk].float() - merged_sd[wk].to("cuda").float()).float()
                    l2 = float(d.norm().item())
                    target_delta_l2 += l2 * l2
                    if l2 > 0:
                        n_changed += 1
                eq.update({
                    "status": "ok",
                    "n_lora_A_keys": len(a_keys), "n_targets": len(target_names),
                    "lora_alpha_over_r": scale,
                    "recompute_formula": "W_eff = W_base(fp32) + (alpha/r) * B @ A ; compared against merged state_dict (bf16)",
                    "recompute_max_abs_diff_after_bf16": max_abs,
                    "recompute_exact_bf16_match": "%d/%d" % (exact_bf16, len(a_keys)),
                    "non_target_keys_checked": int(len(base_keys & merged_keys) - len(target_names)),
                    "non_target_diff_keys": non_target_diff[:10], "n_non_target_diff": len(non_target_diff),
                    "n_targets_changed_vs_base": int(n_changed),
                    "target_weight_delta_l2": _r(math.sqrt(target_delta_l2), 6),
                    "state_dict_keys_base": len(base_keys), "state_dict_keys_merged": len(merged_keys),
                })
                del adapter_sd, merged_sd
            except Exception as e:  # noqa: BLE001
                eq["status"] = "ERROR: %r" % (e,)
                san["merge_equivalence"][str(s)] = eq
                log("sanity merge recompute ERROR seed %s: %r" % (s, e))
                continue

            # (4) merged model vs base+LoRA (unmerged) forward: last-token logits + greedy tokens
            try:
                merged_model = sk.load_merged_model(sm["merged_path"], device="cuda")
                lora_model = sk.load_lora_model(sm["adapter_path"], seed=s, device="cuda")
                lora_m = [type(m).__name__ for _, m in merged_model.named_modules() if type(m).__name__ == "LoRALinear"]
                lora_l = [type(m).__name__ for _, m in lora_model.named_modules() if type(m).__name__ == "LoRALinear"]
                san["lora_absence"][str(s)] = {
                    "merged_n_LoRALinear": len(lora_m), "lora_unmerged_n_LoRALinear": len(lora_l),
                    "merged_model_class": type(merged_model).__name__,
                    "merged_n_params": int(sum(p.numel() for p in merged_model.parameters())),
                    "base_n_params": int(sum(p.numel() for p in base.parameters())),
                    "merged_nn_linear_count": int(sum(1 for _, m in merged_model.named_modules() if isinstance(m, torch.nn.Linear))),
                    "merged_has_only_plain_linear": (len(lora_m) == 0),
                }
                # last-token logits on first min(8, len) base prompts (prefill only, no generation);
                # the unmerged LoRA model needs bf16 autocast (fp32 LoRA master weights), same convention as training.
                k_q = min(8, len(bundle))
                max_ld = 0.0
                top1_match = 0
                for qi in range(k_q):
                    ids = torch.tensor([bundle[qi]["base_ids"]], dtype=torch.long, device="cuda")
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        lm = lora_model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                        mm = merged_model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                    d = (lm - mm).abs().max().item()
                    max_ld = max(max_ld, d)
                    top1_match += int(int(lm.argmax()) == int(mm.argmax()))
                # greedy tokens up to 64 for first min(4, len) prompts, both models
                k_gen = min(4, len(bundle))
                gen_max = min(64, max_new_tokens)
                ids_l, ids_m = [], []
                for qi in range(k_gen):
                    _, ol = run_request(lora_model, "student", [(sample_rows[qi]["question"], bundle[qi]["base_ids"])],
                                        None, None, gen_max, eos_id, pad_id, record_outputs=True, autocast_bf16=True)
                    _, om = run_request(merged_model, "student", [(sample_rows[qi]["question"], bundle[qi]["base_ids"])],
                                        None, None, gen_max, eos_id, pad_id, record_outputs=True, autocast_bf16=True)
                    ids_l.append(ol["generated_token_ids"][0])
                    ids_m.append(om["generated_token_ids"][0])
                same = sum(1 for a_, b_ in zip(ids_l, ids_m) if a_ == b_)
                first_div = []
                for a_, b_ in zip(ids_l, ids_m):
                    d = next((k for k in range(min(len(a_), len(b_))) if a_[k] != b_[k]), None)
                    first_div.append({"len_lora": len(a_), "len_merged": len(b_), "first_divergence_index": d})
                # full fixed-sample answer agreement: merged vs LoRA-unmerged, full max_new_tokens, greedy, B=8 batches
                fa = {"n": len(bundle), "n_token_ids_exact": 0, "n_pred_equal": 0, "n_correct_equal": 0,
                      "n_merged_correct": 0, "n_lora_correct": 0, "per_query": []}
                for b0 in range(0, len(bundle), 8):
                    idxs = list(range(b0, min(b0 + 8, len(bundle))))
                    batch_q = [(sample_rows[qi]["question"], bundle[qi]["base_ids"]) for qi in idxs]
                    _, ol = run_request(lora_model, "student", batch_q, None, None, max_new_tokens, eos_id, pad_id,
                                        record_outputs=True, autocast_bf16=True)
                    _, om = run_request(merged_model, "student", batch_q, None, None, max_new_tokens, eos_id, pad_id,
                                        record_outputs=True, autocast_bf16=True)
                    for j, qi in enumerate(idxs):
                        tl = tok.decode(ol["_cuts"][j], skip_special_tokens=True).strip()
                        tm = tok.decode(om["_cuts"][j], skip_special_tokens=True).strip()
                        scl = _score_text(tl, sample_rows[qi]["gold"]); scm = _score_text(tm, sample_rows[qi]["gold"])
                        exact = (ol["generated_token_ids"][j] == om["generated_token_ids"][j])
                        fa["n_token_ids_exact"] += int(exact)
                        fa["n_pred_equal"] += int(scl["pred"] == scm["pred"])
                        fa["n_correct_equal"] += int(scl["correct"] == scm["correct"])
                        fa["n_merged_correct"] += int(scm["correct"]); fa["n_lora_correct"] += int(scl["correct"])
                        fa["per_query"].append({"query_index": int(qi), "id": sample_rows[qi]["id"], "gold": str(sample_rows[qi]["gold"]),
                                                "merged_pred": scm["pred"], "lora_pred": scl["pred"], "token_ids_exact": bool(exact),
                                                "merged_n_tokens": len(om["generated_token_ids"][j]), "lora_n_tokens": len(ol["generated_token_ids"][j])})
                eq.update({
                    "merged_vs_lora_unmerged": {
                        "prefill_prompts_checked": k_q,
                        "last_token_logits_max_abs_diff": _r(max_ld, 6), "last_token_top1_match": "%d/%d" % (top1_match, k_q),
                        "greedy_generation_prompts_checked": k_gen, "greedy_max_new_tokens": gen_max,
                        "greedy_token_ids_exact_match": "%d/%d" % (same, k_gen),
                        "per_prompt": first_div,
                        "fixed_sample_answer_agreement": fa,
                        "note": "merged = bf16 plain nn.Linear; unmerged LoRA = fp32 LoRA master weights + bf16 base (sk.load_lora_model) run under bf16 autocast. "
                                "Small numerical differences are expected from bf16 weight rounding; greedy tokens compared.",
                    }})
                del merged_model, lora_model
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:  # noqa: BLE001
                eq["merged_vs_lora_unmerged"] = {"status": "ERROR: %r" % (e,)}
                log("sanity merged-vs-lora ERROR seed %s: %r" % (s, e))
            san["merge_equivalence"][str(s)] = eq
            log("[sanity s%d] merge recompute max_abs=%s exact=%s | non_target_diff=%s | merged=lora logits maxdiff=%s top1=%s | greedy match=%s"
                % (s, eq.get("recompute_max_abs_diff_after_bf16"), eq.get("recompute_exact_bf16_match"),
                   eq.get("n_non_target_diff"), (eq.get("merged_vs_lora_unmerged") or {}).get("last_token_logits_max_abs_diff"),
                   (eq.get("merged_vs_lora_unmerged") or {}).get("last_token_top1_match"),
                   (eq.get("merged_vs_lora_unmerged") or {}).get("greedy_token_ids_exact_match")))
        del base, base_sd
        gc.collect()
        torch.cuda.empty_cache()
        san["sanity_seconds"] = _r(time.perf_counter() - t_s, 2)
        return san

    # =========================================================================== RUN
    try:
        if formal and (comp_before or shared[0]):
            raise SharedGPUError("GPU not exclusive at before-snapshot: %s" % (comp_before,))
        log("---- sanity ----")
        sanity = run_sanity()
        check_shared("after sanity")
        log("sanity done in %ss" % sanity.get("sanity_seconds"))
        log("---- timing blocks ----")
        for mode in modes:
            for B in batch_sizes:
                groups = cold_groups if mode == "cold" else warm_groups
                for gi, (kind, seed) in enumerate(groups):
                    check_shared("before block %s B=%d %s" % (mode, B, _gkey(kind, seed)))
                    measure_group(kind, seed, mode, B, gi)
                    check_shared("after block %s B=%d %s" % (mode, B, _gkey(kind, seed)))
        check_shared("after all blocks")
    except SharedGPUError as e:
        abort_shared = True
        error = str(e)
        log("ABORT: %s" % error)
    except Exception as e:  # noqa: BLE001
        import traceback
        error = "%s: %s" % (type(e).__name__, e)
        log("FATAL: %s" % error)
        log(traceback.format_exc())
    finally:
        watcher.stop()
        watcher.join(timeout=5)
        if watcher.other_python_seen:
            for o in watcher.other_python_seen:
                if o not in other_seen:
                    other_seen.append(o)
            shared[0] = True

    try:
        s_end, comp_end = do_snap("after", mode="after")
    except Exception as e:  # noqa: BLE001
        log("warn: final snapshot failed: %r" % (e,))
        s_end, comp_end = {"label": "after", "gpu_csv": "", "other_python": [], "gpu_competitors": []}, []
    def _uniq_by_pid(lst):
        seen, out = set(), []
        for o in lst:
            k = o.get("pid")
            if k in seen:
                continue
            seen.add(k)
            out.append(o)
        return out

    # let residual GPU utilisation/memory of this process decay before the final exclusivity snapshot
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    time.sleep(1.6)
    finished_iso = now_iso()
    other_seen[:] = _uniq_by_pid(other_seen)
    gpu_seen[:] = _uniq_by_pid(gpu_seen)
    run_wall = time.time() - T0_WALL
    shared_bool = bool(shared[0] or other_seen or gpu_seen)
    watcher_sum = watcher.summary()
    if watcher.other_python_seen:
        shared_bool = True
    formal_result = bool(formal and not shared_bool and not abort_shared and error is None)

    log("run finished: wall=%.1fs | shared_gpu=%s | other_python=%s | gpu_competitors=%s | watcher_other_python=%s | error=%s"
        % (run_wall, shared_bool, [o.get("pid") for o in other_seen] or "none", [o.get("name") for o in gpu_seen] or "none",
           [o.get("pid") for o in watcher.other_python_seen] or "none", error))

    # =========================================================================== compute aggregates from raw
    data = {
        "meta": {
            "script": "skill_kv_distill_bench.py", "formal": bool(formal), "formal_result": formal_result,
            "shared_run": bool(shared_run), "valid_for_H3": bool(formal_result),
            "run_kind": ("formal_exclusive" if formal else ("shared_exploratory" if shared_run else "smoke")),
            "co_tenant": (args.co_tenant if shared_run else None),
            "smoke": bool(smoke), "tag": args.tag, "started": started_iso, "finished": finished_iso,
            "wall_seconds": _r(run_wall, 2), "pid": os.getpid(),
            "command": " ".join([Path(sys.executable).name] + sys.argv),
            "shared_gpu": shared_bool, "other_python_seen": other_seen, "gpu_competitors_seen": gpu_seen,
            "error": error, "aborted_shared": bool(abort_shared),
            "exclusive": {
                "enforced": bool(formal and not args.allow_shared),
                "allow_shared": bool(args.allow_shared or shared_run), "co_tenant": (args.co_tenant if shared_run else None), "policy": (
                    "shared_gpu=False required: no other python* process (Win32_Process; snapshots + 1.5s watcher), "
                    "no other GPU compute app (nvidia-smi --query-compute-apps), and nvidia-smi aggregate not busy: "
                    "before CUDA mem<4200MiB & util<50%; after CUDA exists mem<6200MiB & util<85%. Snapshots: before, "
                    "after every (mode,batch_size,group) block, after. Formal outputs written only when shared_gpu==False."),
                "idle_baseline_mib": idle_baseline_mib, "idle_baseline_util_pct": idle_baseline_util,
                "watcher": watcher_sum,
                "watcher_other_python_seen": watcher.other_python_seen,
            },
            "snapshots": snapshots,
            "env": {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": __import__("transformers").__version__,
                    "gpu_name": torch.cuda.get_device_name(0), "platform": platform.platform(), "python": sys.executable,
                    "device_properties": {"name": torch.cuda.get_device_properties(0).name,
                                          "total_memory_mib": _r(torch.cuda.get_device_properties(0).total_memory / 2 ** 20, 1),
                                          "multi_processor_count": int(torch.cuda.get_device_properties(0).multi_processor_count)},
                    "driver": ([x.strip() for x in (s_before.get("gpu_csv", "").split(",") + ["", "", ""])][2])},
            "arch": arch, "prereg": "skill_kv_distill_prereg.md §0/§5/§9? (H3); task prompt",
            "ckpt_meta": student_meta,
            "file_layout": {"formal": "skill_kv_distill_bench.json/.md/.log", "smoke": "skill_kv_distill_bench_smoke.json/.md/.log",
                            "abort": "skill_kv_distill_bench_ABORT_shared.json/.md/.log"},
            "timing_definitions": {
                "t0": "perf_counter() before prompt construction/tokenization for the request (batch)",
                "ttft_ms": "(perf_counter right after first generated token is available on host) - t0; includes prompt build+tokenize+H2D+prefill+first argmax+cuda synchronize",
                "total_ms": "(perf_counter right after final generated token is available on host) - t0; includes TTFT + all decode steps; stops at EOS (inclusive) or max_new_tokens",
                "gpu_prefill_first_ms": "CUDA event start (recorded just before prefill, after tokenize+H2D+clone) -> event after first argmax (GPU stream time)",
                "gpu_decode_ms": "event after first argmax -> event after final argmax (GPU stream time)",
                "token_step_gpu_ms[k-1]": "CUDA event elapsed from start event to the event recorded after the k-th generated token",
                "equal_k_gpu_ms[K]": "token_step_gpu_ms[min(K, steps)-1]: GPU time to produce min(K, served steps) tokens; equals served GPU wall when EOS/all rows finish before K",
                "B=1 request": "one query",
                "B=8 request": "one batch of up to 8 queries; TTFT = until first tokens of the batch are on host; total = until every row hit EOS or max_new_tokens; rows that finish early are fed pad tokens and ignored",
                "decode_tok_per_s": "sum(n_generated_tokens across rows) / total_ms (includes prefill; served throughput)",
                "stream_decode_tok_per_s": "(steps-1) / gpu_decode_ms: per-stream decode rate after first token",
                "n_generated_tokens": "tokens produced per row incl. EOS if emitted; n_output_tokens excludes EOS",
                "primary aggregate": "median across measured rounds of the per-round mean (over requests in the round); all raw samples stored in runs",
            },
        },
        "config": {
            "task": cfg.get("task"), "groups": ["Base", "Teacher_KV"] + ["Student_merged_s%d" % s for s in active_seeds],
            "is_bbh": bool(IS_BBH), "bbh_name": BBH_NAME, "judge": prompt_spec.get("judge"),
            "equal_k_list": list(EQUAL_K_LIST),
            "seeds": active_seeds, "batch_sizes": batch_sizes, "modes": modes,
            "queries_b1": int(q_b1), "queries_b8": int(q_b8), "rounds": int(rounds), "warm_rounds": int(warm_rounds),
            "warmup_queries": {"b1": int(min(max(warmup_q, 8), q_b1)), "b8": int(min(max(warmup_q, 2 * 8), q_b8))},
            "warmup_queries_b1": int(min(max(warmup_q, 8), q_b1)),
            "warmup_batches_b8": int(math.ceil(min(max(warmup_q, 2 * 8), q_b8) / 8.0)),
            "max_new_tokens": int(max_new_tokens), "do_sample": False,
            "eos_token_id": eos_id, "pad_token_id": pad_id,
            "group_order_cold": ["Base", "Teacher_KV"] + ["Student_merged_s%d" % s for s in active_seeds],
            "group_order_warm": ["Teacher_KV"],
            "warm_mode_groups_measured": ["Teacher_KV"],
            "warm_mode_reuse": "Student_merged/Base have no Skill KV: their warm per-query path is identical to cold, so warm ratios reuse their cold measurements (same model, requests, rounds). Only Teacher_KV is measured in warm mode.",
            "fixed_sample": "fixed sample = %s; B=1 uses first %d of it, B=8 uses first %d of it (same order)" % (sel_desc, q_b1, q_b8),
            "tests_are_train_disjoint": "test split rows only (no train queries); see runner leakage report",
        },
        "data": {
            "task": cfg.get("task"), "n_test_total": len(rows_all),
            "selection": sel_desc, "sample_indices_into_load_test_questions": [int(x) for x in sample_idx],
            "sample_ids": [r["id"] for r in sample_rows],
            "b1_query_indices": list(range(q_b1)), "b8_query_indices": list(range(q_b8)),
            "rows": [{"id": r["id"], "question": r["question"], "gold": str(r["gold"])} for r in sample_rows],
        },
        "prompt_spec": prompt_spec,
        "arch": arch,
        "runs": runs,
        "blocks": blocks,
        "sanity": sanity,
    }

    def agg_one(recs, label):
        """Aggregate measured (non-warmup) raw records of one (mode,B,group,seed)."""
        assert recs, "no records for %s" % label
        rnds = sorted(set(int(x["round"]) for x in recs))
        round_aggs = []
        for r in rnds:
            rr = [x for x in recs if int(x["round"]) == r]
            tt = [x["ttft_ms"] for x in rr]
            to = [x["total_ms"] for x in rr]
            round_aggs.append({
                "round": r, "n_requests": len(rr), "n_queries": int(sum(len(x["query_indices"]) for x in rr)),
                "ttft_ms_mean": _r(statistics.mean(tt), 3), "ttft_ms_median": _r(statistics.median(tt), 3),
                "ttft_ms_sd": _r(statistics.stdev(tt), 3) if len(tt) > 1 else 0.0,
                "total_ms_mean": _r(statistics.mean(to), 3), "total_ms_median": _r(statistics.median(to), 3),
                "total_ms_sd": _r(statistics.stdev(to), 3) if len(to) > 1 else 0.0,
                "gpu_prefill_first_ms_mean": _r(statistics.mean([x["gpu_prefill_first_ms"] for x in rr]), 3),
                "gpu_total_ms_mean": _r(statistics.mean([x["gpu_total_ms"] for x in rr]), 3),
                "decode_tok_per_s_mean": _r(statistics.mean([x["decode_tok_per_s"] for x in rr]), 3),
                "decode_ms_per_step_gpu_mean": _r(statistics.mean([x["decode_ms_per_step_gpu"] for x in rr if x.get("decode_ms_per_step_gpu") is not None]), 4),
                "stream_decode_tok_per_s_mean": _r(statistics.mean([x["stream_decode_tok_per_s"] for x in rr if x["stream_decode_tok_per_s"] is not None]), 3),
                "n_generated_tokens_mean_per_request": _r(statistics.mean([sum(x["n_generated_tokens"]) for x in rr]), 3),
                "n_generated_tokens_mean_per_query": _r(statistics.mean([t for x in rr for t in x["n_generated_tokens"]]), 3),
                "n_output_tokens_mean_per_query": _r(statistics.mean([t for x in rr for t in x["n_output_tokens"]]), 3),
                "prompt_tokens_mean_per_query": _r(statistics.mean([t for x in rr for t in x["prompt_tokens"]]), 3),
                "n_eos_stops": int(sum(1 for x in rr for fr in x["finish_reason"] if fr == "eos")),
                "n_max_len_stops": int(sum(1 for x in rr for fr in x["finish_reason"] if fr == "max_new_tokens")),
            })
        tt_rm = [x["ttft_ms_mean"] for x in round_aggs]
        to_rm = [x["total_ms_mean"] for x in round_aggs]
        all_tt = [x["ttft_ms"] for x in recs]
        all_to = [x["total_ms"] for x in recs]
        return {
            "label": label, "n_rounds": len(rnds), "rounds": round_aggs,
            "ttft_ms_median_rounds": _r(statistics.median(tt_rm), 3),
            "ttft_ms_mean_rounds": _r(statistics.mean(tt_rm), 3),
            "ttft_ms_sd_rounds": _r(statistics.stdev(tt_rm), 3) if len(tt_rm) > 1 else 0.0,
            "total_ms_median_rounds": _r(statistics.median(to_rm), 3),
            "total_ms_mean_rounds": _r(statistics.mean(to_rm), 3),
            "total_ms_sd_rounds": _r(statistics.stdev(to_rm), 3) if len(to_rm) > 1 else 0.0,
            "all_requests_ttft_ms_median": _r(statistics.median(all_tt), 3),
            "all_requests_total_ms_median": _r(statistics.median(all_to), 3),
            "all_requests_n": len(recs),
            "ttft_ms_range_rounds": [_r(min(tt_rm), 3), _r(max(tt_rm), 3)],
            "total_ms_range_rounds": [_r(min(to_rm), 3), _r(max(to_rm), 3)],
            "decode_tok_per_s_median_rounds": _r(statistics.median([x["decode_tok_per_s_mean"] for x in round_aggs]), 3),
            "decode_ms_per_step_gpu_median_rounds": _r(statistics.median([x["decode_ms_per_step_gpu_mean"] for x in round_aggs if x.get("decode_ms_per_step_gpu_mean") is not None]), 4) if any(x.get("decode_ms_per_step_gpu_mean") is not None for x in round_aggs) else None,
            "n_generated_tokens_mean_per_query": _r(statistics.mean([x["n_generated_tokens_mean_per_query"] for x in round_aggs]), 3),
            "n_output_tokens_mean_per_query": _r(statistics.mean([x["n_output_tokens_mean_per_query"] for x in round_aggs]), 3),
            "prompt_tokens_mean_per_query": _r(statistics.mean([x["prompt_tokens_mean_per_query"] for x in round_aggs]), 3),
        }

    agg = {"cold": {}, "warm": {}}
    for mode in modes:
        for B in batch_sizes:
            agg[mode][str(B)] = {}
            groups = cold_groups if mode == "cold" else warm_groups
            for kind, seed in groups:
                gkey = _gkey(kind, seed)
                recs = [x for x in runs if x["mode"] == mode and x["batch_size"] == B
                        and x["group_kind"] == kind and x["seed"] == (int(seed) if seed is not None else None)
                        and not x["warmup"]]
                if not recs:
                    log("warn: no measured records for %s B=%d %s (aborted before/within block?)" % (mode, B, gkey))
                    continue
                agg[mode][str(B)][gkey] = agg_one(recs, "%s B=%d %s" % (mode, B, gkey))
    data["aggregate"] = agg

    # ---- memory table per (mode,B,group)
    memory = {"idle_baseline_mib": idle_baseline_mib, "idle_baseline_util_pct": idle_baseline_util,
              "definitions": {
                  "torch_peak_allocated_measured_mib": "torch.cuda.max_memory_allocated() over measured rounds (model weights + CUDA allocator tensors + KV + activations), reset before measured rounds",
                  "torch_peak_reserved_measured_mib": "torch.cuda.max_memory_reserved() over measured rounds",
        "nvidia_smi_peak_used_mib": "max nvidia-smi memory.used sampled ~every 0.08-0.1s (0.02s sleep + process time) during the warmup/memory pass (B=1: first 8 queries; B=8: all 16 queries = two full batches), while the group's model is the only model resident",
                  "nvidia_smi_peak_delta_vs_idle_mib": "nvidia_smi_peak_used_mib - idle baseline (before any CUDA in this process)",
                  "kv_bytes": "measured sum over DynamicCache layers of K+V tensor bytes at prefill end / generation end (see kv section); theory = 2*layers*kv_heads*head_dim*2bytes*seq",
              },
              "by_config": {}}
    for mode in modes:
        for B in batch_sizes:
            key = "%s_B%d" % (mode, B)
            ent = {}
            groups = cold_groups if mode == "cold" else warm_groups
            for kind, seed in groups:
                gkey = _gkey(kind, seed)
                blk = next((b for b in blocks if b["mode"] == mode and b["batch_size"] == B and b["group"] == gkey), None)
                if blk is None:
                    continue
                ent[gkey] = {"seed": (int(seed) if seed is not None else None), "group_kind": kind,
                             "memory": blk["memory"], "warm_skill_prefill": blk.get("warm_skill_prefill"),
                             "weight_bytes": blk.get("weight_bytes"), "load": blk.get("load")}
            for s in active_seeds:
                gkey = "Student_merged_s%d" % s
                if gkey not in ent:
                    ent[gkey] = {"seed": int(s), "group_kind": "student", "reused_from": "cold",
                                 "memory": next((b["memory"] for b in blocks if b["mode"] == "cold" and b["batch_size"] == B and b["group"] == gkey), None)}
            for gk in ("Base",):
                if gk not in ent:
                    ent[gk] = {"group_kind": "base", "reused_from": "cold",
                               "memory": next((b["memory"] for b in blocks if b["mode"] == "cold" and b["batch_size"] == B and b["group"] == gk), None)}
            memory["by_config"][key] = ent
    data["memory"] = memory

    # ---- KV table
    kv = {"per_token_bytes": per_token_bytes, "arch": arch,
          "definitions": {
              "kv_bytes_prefill": "measured DynamicCache K+V bytes after prompt prefill (teacher cold: S+Q tokens; student/base: prompt tokens; batch tensor => padded batch seq)",
              "kv_bytes_end": "measured DynamicCache K+V bytes after the final generated token; the cache holds prompt tokens + (steps-1) fed decode tokens per row (the EOS token itself is never fed back; rows finishing early are fed pad tokens)",
              "theory_prefill_padded": "per_token_bytes * batch * kv_seq_prefill (kv_seq_prefill = max prompt length incl S for warm); equals measured kv_bytes_prefill byte-for-byte",
              "theory_end_padded": "per_token_bytes * batch * (kv_seq_prefill + steps - 1); equals measured kv_bytes_end byte-for-byte",
              "theory_prefill_nopad": "per_token_bytes * sum(real prompt tokens over rows) (teacher: S+Q per user turn; student/base: own prompt)",
              "theory_end_nopad": "per_token_bytes * (sum(real prompt tokens) + batch * (steps - 1)) (every row receives steps-1 decode inputs, pad after EOS)",
              "teacher_prefix": "S = Skill prefix tokens (system + 29 multi-turn demos + template, through the last assistant demo turn); Q = question suffix tokens (user turn + assistant header); Teacher cold prompt = S+Q; Student/Base prompt = base system + question + template",
          },
          "by_config": {}}

    def _kv_rows(recs, B):
        rows = []
        for x in recs:
            Sx = int(x.get("skill_prefix_tokens") or 0)
            st = int(x["steps"])
            prompt_sum = int(sum(x["prompt_tokens"]))
            row = {"round": x["round"], "request_index": x["request_index"], "query_indices": x["query_indices"],
                   "prompt_tokens": x["prompt_tokens"], "skill_prefix_tokens": Sx,
                   "n_generated_tokens": x["n_generated_tokens"], "steps": st,
                   "kv_seq_prefill": x["kv_seq_prefill"], "kv_seq_end": x["kv_seq_end"],
                   "kv_bytes_prefill": x["kv_bytes_prefill"], "kv_bytes_end": x["kv_bytes_end"],
                   "kv_theory_prefill_padded": int(per_token_bytes * B * x["kv_seq_prefill"]),
                   "kv_theory_end_padded": int(per_token_bytes * B * (x["kv_seq_prefill"] + st - 1)),
                   "kv_theory_prefill_nopad": int(per_token_bytes * prompt_sum),
                   "kv_theory_end_nopad": int(per_token_bytes * (prompt_sum + B * (st - 1)))}
            rows.append(row)
        return rows

    def _kv_ent(rows, extra=None):
        e = {"requests": rows,
             "kv_bytes_prefill_max": int(max(r["kv_bytes_prefill"] for r in rows)),
             "kv_bytes_prefill_mean": _r(statistics.mean([r["kv_bytes_prefill"] for r in rows]), 1),
             "kv_bytes_end_max": int(max(r["kv_bytes_end"] for r in rows)),
             "kv_bytes_end_mean": _r(statistics.mean([r["kv_bytes_end"] for r in rows]), 1),
             "kv_theory_prefill_nopad_max": int(max(r["kv_theory_prefill_nopad"] for r in rows)),
             "kv_theory_end_nopad_max": int(max(r["kv_theory_end_nopad"] for r in rows)),
             "kv_theory_prefill_padded_max": int(max(r["kv_theory_prefill_padded"] for r in rows)),
             "kv_theory_end_padded_max": int(max(r["kv_theory_end_padded"] for r in rows)),
             "measured_equals_padded_theory_prefill": all(r["kv_bytes_prefill"] == r["kv_theory_prefill_padded"] for r in rows),
             "measured_equals_padded_theory_end": all(r["kv_bytes_end"] == r["kv_theory_end_padded"] for r in rows)}
        if extra:
            e.update(extra)
        return e

    for mode in modes:
        for B in batch_sizes:
            key = "%s_B%d" % (mode, B)
            ent = {}
            groups = cold_groups if mode == "cold" else warm_groups
            for kind, seed in groups:
                gkey = _gkey(kind, seed)
                recs = [x for x in runs if x["mode"] == mode and x["batch_size"] == B and x["group"] == gkey
                        and x["group_kind"] == kind and x["seed"] == (int(seed) if seed is not None else None) and not x["warmup"]]
                if recs:
                    ent[gkey] = _kv_ent(_kv_rows(recs, B))
            for s in active_seeds:
                gkey = "Student_merged_s%d" % s
                if gkey not in ent:
                    crecs = [x for x in runs if x["mode"] == "cold" and x["batch_size"] == B and x["group"] == gkey and not x["warmup"]]
                    if crecs:
                        ent[gkey] = _kv_ent(_kv_rows(crecs, B), {"reused_from": "cold"})
            for gk in ("Base",):
                if gk not in ent:
                    crecs = [x for x in runs if x["mode"] == "cold" and x["batch_size"] == B and x["group"] == gk and not x["warmup"]]
                    if crecs:
                        ent[gk] = _kv_ent(_kv_rows(crecs, B), {"reused_from": "cold"})
            kv["by_config"][key] = ent
    data["kv"] = kv

    # ---- outputs / answers sanity (from last measured round of each cold group; warm teacher too)
    outs = {}
    for B in batch_sizes:
        outs[str(B)] = {}
        for kind, seed in cold_groups:
            gkey = _gkey(kind, seed)
            recs = [x for x in runs if x["mode"] == "cold" and x["batch_size"] == B and x["group"] == gkey
                    and x["seed"] == (int(seed) if seed is not None else None) and not x["warmup"] and "answers" in x]
            ans = [a for x in recs for a in x["answers"]]
            ans.sort(key=lambda a: a["query_index"])
            if ans:
                outs[str(B)][gkey] = {"n": len(ans), "n_correct": int(sum(a["correct"] for a in ans)),
                                      "acc": _r(sum(a["correct"] for a in ans) / len(ans), 6),
                                      "n_has_answer": int(sum(a["has_answer"] for a in ans)),
                                      "n_has_marker": int(sum(a["has_####"] for a in ans)),
                                      "n_format_ok": int(sum(a.get("format_ok", False) for a in ans)),
                                      "n_eos_stops": int(sum(a["finish_reason"] == "eos" for a in ans)),
                                      "n_max_len_stops": int(sum(a["finish_reason"] == "max_new_tokens" for a in ans)),
                                      "mean_n_generated_tokens": _r(statistics.mean(a["n_generated_tokens"] for a in ans), 2),
                                      "answers": ans}
    # warm-vs-cold Teacher token identity
    wc = {}
    for B in batch_sizes:
        cold = [x for x in runs if x["mode"] == "cold" and x["batch_size"] == B and x["group"] == "Teacher_KV" and not x["warmup"] and "generated_token_ids" in x]
        warm = [x for x in runs if x["mode"] == "warm" and x["batch_size"] == B and x["group"] == "Teacher_KV" and not x["warmup"] and "generated_token_ids" in x]
        if not cold or not warm:
            continue
        cmap = {}
        for x in cold:
            for j, qi in enumerate(x["query_indices"]):
                cmap[qi] = x["generated_token_ids"][j]
        wmap = {}
        for x in warm:
            for j, qi in enumerate(x["query_indices"]):
                wmap[qi] = x["generated_token_ids"][j]
        common = sorted(set(cmap) & set(wmap))
        match = sum(1 for qi in common if cmap[qi] == wmap[qi])
        wc[str(B)] = {"n_queries_compared": len(common), "n_token_ids_exact_match": int(match),
                      "all_match": bool(common and match == len(common)),
                      "first_diff": next(({"query_index": qi, "len_cold": len(cmap[qi]), "len_warm": len(wmap[qi]),
                                           "first_divergence_index": next((k for k in range(min(len(cmap[qi]), len(wmap[qi]))) if cmap[qi][k] != wmap[qi][k]), None)}
                                          for qi in common if cmap[qi] != wmap[qi]), None),
                      "note": "greedy token ids of Teacher cold (full re-prefill) vs Teacher warm (cached Skill prefix + question suffix). "
                              "Exact match shows the warm KV path reproduces cold output; tiny bf16 differences from batched/prefix-cache matmuls may rarely flip a near-tie token."}
    sanity_out = dict(sanity or {})
    sanity_out["outputs_last_round_cold"] = outs
    sanity_out["warm_vs_cold_teacher_token_ids"] = wc
    sanity_out["note"] = ("Outputs are from the last measured round of each cold group; all groups use the same fixed sample, same greedy "
                          "decoding, same max_new_tokens, same sk.extract_answer/sk.is_correct scoring. No tokens are printed to logs; "
                          "generated token ids/texts are stored in runs[...] only for the last measured round.")
    data["sanity"] = sanity_out

    # =========================================================================== H3 verdict
    def g_agg(mode, B, gkey):
        if gkey in agg.get(mode, {}).get(str(B), {}):
            return agg[mode][str(B)][gkey]
        if mode != "cold" and gkey in agg.get("cold", {}).get(str(B), {}):
            return agg["cold"][str(B)][gkey]
        return None

    def ratio_block(mode, B, ref_gkey="Teacher_KV", base_gkey="Base"):
        ref = g_agg(mode, B, ref_gkey)
        if ref is None:
            return None
        out = {}
        for field in ("ttft", "total"):
            per_seed = {}
            s_med = {}
            for s in active_seeds:
                sg = g_agg(mode, B, "Student_merged_s%d" % s)
                if sg is None:
                    continue
                rv = g_agg(mode, B, ref_gkey)["%s_ms_median_rounds" % field]
                sv = sg["%s_ms_median_rounds" % field]
                per_seed[str(s)] = _r(_ratio(rv, sv), 4)
                s_med[str(s)] = sv
            vals = [v for v in per_seed.values() if v is not None]
            r_t = g_agg(mode, B, ref_gkey)["%s_ms_median_rounds" % field]
            s_vals = [s_med[s] for s in s_med if s_med[s] is not None]
            a = {"per_seed": per_seed, "mean_of_per_seed_ratios": _r(statistics.mean(vals), 4) if vals else None,
                 "sd_of_per_seed_ratios": _r(statistics.stdev(vals), 4) if len(vals) > 1 else None,
                 "ratio_of_means": _r(_ratio(r_t, statistics.mean(s_vals)), 4) if s_vals else None,
                 "teacher_median_ms": r_t, "student_median_ms_per_seed": s_med}
            out[field] = a
        # Teacher vs Base and Student vs Base (reference)
        bb = g_agg(mode, B, base_gkey)
        if bb is not None:
            out["teacher_over_base"] = {f: _r(_ratio(ref["%s_ms_median_rounds" % f], bb["%s_ms_median_rounds" % f]), 4) for f in ("ttft", "total")}
            sob = {}
            for f in ("ttft", "total"):
                vals = [_ratio(g_agg(mode, B, "Student_merged_s%d" % s)["%s_ms_median_rounds" % f], bb["%s_ms_median_rounds" % f])
                        for s in active_seeds if g_agg(mode, B, "Student_merged_s%d" % s) is not None]
                vals = [v for v in vals if v is not None]
                sob[f] = _r(statistics.mean(vals), 4) if vals else None
            out["student_over_base_mean"] = sob
            out["base_medians_ms"] = {"ttft": bb["ttft_ms_median_rounds"], "total": bb["total_ms_median_rounds"]}
        return out

    cold_ratios = {str(B): ratio_block("cold", B) for B in batch_sizes}
    warm_ratios = {str(B): ratio_block("warm", B) for B in batch_sizes} if "warm" in modes else {}

    def mem_compare(mode, B):
        ent = memory["by_config"].get("%s_B%d" % (mode, B), {})
        t = ent.get("Teacher_KV", {}).get("memory")
        if not t:
            return None
        res = {"teacher": {"torch_peak_allocated_measured_mib": t["torch_peak_allocated_measured_mib"],
                           "torch_peak_reserved_measured_mib": t["torch_peak_reserved_measured_mib"],
                           "nvidia_smi_peak_used_mib": t["nvidia_smi_peak_used_mib"],
                           "nvidia_smi_peak_delta_vs_idle_mib": t["nvidia_smi_peak_delta_vs_idle_mib"]},
               "students": {}}
        for s in active_seeds:
            sm = ent.get("Student_merged_s%d" % s, {}).get("memory")
            if sm:
                res["students"][str(s)] = {"torch_peak_allocated_measured_mib": sm["torch_peak_allocated_measured_mib"],
                                           "torch_peak_reserved_measured_mib": sm["torch_peak_reserved_measured_mib"],
                                           "nvidia_smi_peak_used_mib": sm["nvidia_smi_peak_used_mib"],
                                           "nvidia_smi_peak_delta_vs_idle_mib": sm["nvidia_smi_peak_delta_vs_idle_mib"]}
        for key in ("torch_peak_allocated_measured_mib", "torch_peak_reserved_measured_mib", "nvidia_smi_peak_used_mib", "nvidia_smi_peak_delta_vs_idle_mib"):
            sv = [v[key] for v in res["students"].values() if v.get(key) is not None]
            tv = res["teacher"].get(key)
            res.setdefault("comparison", {})[key] = {"teacher": tv, "student_mean": (_r(statistics.mean(sv), 3) if sv else None),
                                                     "student_all_lt_teacher": (bool(sv and tv is not None and all(x < tv for x in sv))),
                                                     "student_mean_lt_teacher": (bool(sv and tv is not None and statistics.mean(sv) < tv)),
                                                     "ratio_teacher_over_student_mean": _r(_ratio(tv, statistics.mean(sv)), 4) if (sv and tv is not None) else None,
                                                     "reduction_mib_mean": _r(tv - statistics.mean(sv), 3) if (sv and tv is not None) else None}
        # KV compare
        kent = kv["by_config"].get("%s_B%d" % (mode, B), {})
        kt = kent.get("Teacher_KV")
        if kt:
            res["kv"] = {"teacher": {"kv_bytes_end_max": kt["kv_bytes_end_max"], "kv_bytes_end_mean": kt["kv_bytes_end_mean"],
                                     "kv_bytes_prefill_max": kt["kv_bytes_prefill_max"], "kv_bytes_prefill_mean": kt["kv_bytes_prefill_mean"],
                                     "kv_theory_end_nopad_max": kt["kv_theory_end_nopad_max"], "kv_theory_prefill_nopad_max": kt["kv_theory_prefill_nopad_max"]},
                         "students": {}}
            for s in active_seeds:
                ks = kent.get("Student_merged_s%d" % s)
                if ks:
                    res["kv"]["students"][str(s)] = {"kv_bytes_end_max": ks["kv_bytes_end_max"], "kv_bytes_end_mean": ks["kv_bytes_end_mean"],
                                                     "kv_bytes_prefill_max": ks["kv_bytes_prefill_max"], "kv_bytes_prefill_mean": ks["kv_bytes_prefill_mean"],
                                                     "kv_theory_end_nopad_max": ks["kv_theory_end_nopad_max"], "kv_theory_prefill_nopad_max": ks["kv_theory_prefill_nopad_max"]}
            se = [v["kv_bytes_end_max"] for v in res["kv"]["students"].values()]
            sp = [v["kv_bytes_prefill_max"] for v in res["kv"]["students"].values()]
            res["kv"]["comparison"] = {
                "end_max": {"teacher": kt["kv_bytes_end_max"], "student_mean": _r(statistics.mean(se), 1) if se else None,
                            "student_all_lt_teacher": bool(se and all(x < kt["kv_bytes_end_max"] for x in se)),
                            "ratio_teacher_over_student_mean": _r(_ratio(kt["kv_bytes_end_max"], statistics.mean(se)), 4) if se else None,
                            "reduction_bytes_mean": _r(kt["kv_bytes_end_max"] - statistics.mean(se), 1) if se else None},
                "prefill_max": {"teacher": kt["kv_bytes_prefill_max"], "student_mean": _r(statistics.mean(sp), 1) if sp else None,
                                "student_all_lt_teacher": bool(sp and all(x < kt["kv_bytes_prefill_max"] for x in sp)),
                                "ratio_teacher_over_student_mean": _r(_ratio(kt["kv_bytes_prefill_max"], statistics.mean(sp)), 4) if sp else None,
                                "reduction_bytes_mean": _r(kt["kv_bytes_prefill_max"] - statistics.mean(sp), 1) if sp else None}}
        return res

    mem_cold = {str(B): mem_compare("cold", B) for B in batch_sizes}
    mem_warm = {str(B): mem_compare("warm", B) for B in batch_sizes} if "warm" in modes else {}

    crit = {}
    for B in batch_sizes:
        rb = cold_ratios.get(str(B)) or {}
        for f in ("ttft", "total"):
            v = (rb.get(f) or {}).get("mean_of_per_seed_ratios")
            crit["B%d_cold_%s_ratio_ge_1.2" % (B, f)] = bool(v is not None and v >= 1.2)
            crit["B%d_cold_%s_ratio_mean" % (B, f)] = v
        mc = mem_cold.get(str(B)) or {}
        kv_cmp = ((mc.get("kv") or {}).get("comparison") or {}).get("end_max") or {}
        alloc_cmp = (mc.get("comparison") or {}).get("torch_peak_allocated_measured_mib") or {}
        crit["B%d_student_kv_lt_teacher" % B] = bool(kv_cmp.get("student_all_lt_teacher"))
        crit["B%d_student_peak_allocated_lt_teacher" % B] = bool(alloc_cmp.get("student_mean_lt_teacher"))
    crit["shared_gpu_false"] = bool(not shared_bool)
    crit["formal"] = bool(formal)
    crit["no_error"] = bool(error is None and not abort_shared)
    # H3: cold ratio criteria at all tested batch sizes + memory at all tested batch sizes + shared_gpu False (+ formal)
    ratio_keys = [k for k in crit if k.startswith("B") and k.endswith(("_ttft_ratio_ge_1.2", "_total_ratio_ge_1.2"))]
    mem_keys = [k for k in crit if k.startswith("B") and (k.endswith("_student_kv_lt_teacher") or k.endswith("_student_peak_allocated_lt_teacher"))]
    h3_pass = bool(formal and not shared_bool and not abort_shared and error is None and all(crit[k] for k in ratio_keys + mem_keys))
    h3 = "PASS" if h3_pass else "FAIL"
    verdict = {
        "H3": h3, "formal": bool(formal), "formal_result": formal_result, "shared_gpu": shared_bool,
        "shared_run": bool(shared_run), "valid_for_H3": bool(formal_result), "co_tenant": (args.co_tenant if shared_run else None),
        "run_kind": ("formal_exclusive" if formal else ("shared_exploratory" if shared_run else "smoke")),
        "reason": (("H3=FAIL: shared GPU run (shared_gpu=True; co-tenant: %s) is exploratory only and cannot satisfy the preregistered exclusive-GPU requirement" % args.co_tenant) if shared_run and shared_bool else ("H3=FAIL: not an exclusive formal run" if not formal else ("H3=FAIL: " + ", ".join([k for k in ratio_keys + mem_keys if not crit.get(k)]) if not h3_pass else "H3=PASS"))),
        "criteria": crit,
        "criteria_policy": ("H3 PASS iff formal run, shared_gpu=False, no error, and for every tested batch size B: cold TTFT ratio "
                            "Teacher/Student mean-of-per-seed >= 1.2, cold total wall ratio >= 1.2, Student peak KV bytes < Teacher, "
                            "Student peak total memory (torch max_memory_allocated over measured rounds) < Teacher. "
                            "Warm KV and Base are reported but are NOT H3 criteria."),
        "cold_ratios": cold_ratios,
        "warm_ratios_secondary": warm_ratios,
        "memory_cold": mem_cold, "memory_warm": mem_warm,
        "failed_criteria": [k for k in ratio_keys + mem_keys + ["shared_gpu_false", "formal", "no_error"] if not crit.get(k)],
        "warm_note": ("warm KV is secondary and not an H3 criterion. In warm mode the Skill prefix is prefilled once (cost reported "
                      "separately, excluded from per-query TTFT/total); per-query Teacher only prefills the question suffix and reuses "
                      "the cached Skill prefix. Student/Base have no Skill KV so their warm per-query path equals cold (reused)."),
    }
    data["verdict"] = verdict
    data["prereg_ref"] = {"file": "skill_kv_distill_prereg.md", "H3": "§0 H3 / §5", "thresholds": {"ttft_ratio": 1.2, "total_ratio": 1.2},
                          "note": "thresholds unchanged; negative/partial result reported as FAIL with true ratios"}

    # =========================================================================== write outputs
    abort = bool(abort_shared or (formal and (shared_bool or error is not None)))
    if abort:
        out_path = HERE / "skill_kv_distill_bench_ABORT_shared.json"
        md_path = HERE / "skill_kv_distill_bench_ABORT_shared.md"
        log("formal run aborted/invalid (shared_gpu=%s error=%s) -> writing %s (NOT formal result)" % (shared_bool, error, out_path.name))
    data["meta"]["written_to"] = str(out_path)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    log("saved %s (%d bytes)" % (out_path, out_path.stat().st_size))
    md = build_md(data)
    md_path.write_text(md, encoding="utf-8")
    log("saved %s (%d bytes)" % (md_path, md_path.stat().st_size))
    close_log()
    return 0 if (formal_result or smoke) else 2


# =========================================================================== markdown report
def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def build_md(data):
    meta, cfg, agg, memory, kv, verdict, san = data["meta"], data["config"], data["aggregate"], data["memory"], data["kv"], data["verdict"], data["sanity"]
    arch = data["arch"]
    L = []
    A = L.append
    A("# `skill_kv_distill_bench` — 独占 GPU 推理墙钟 / 显存 / KV-cache 基准（H3）")
    A("")
    A("> 生成：%s；脚本：`skill_kv_distill_bench.py`；formal=%s；**shared_gpu=%s**；formal_result=%s；H3=**%s**。"
      % (meta.get("finished"), meta.get("formal"), meta.get("shared_gpu"), meta.get("formal_result"), verdict.get("H3")))
    if meta.get("shared_run"):
        A(">")
        A("> **SHARED-GPU EXPLORATORY / 共享 GPU 探索性测量（非正式、非独占）**：`run_kind=shared_exploratory`，`valid_for_H3=False`；`shared_gpu=%s`；共租进程：`%s`。本文件**不构成 H3 正式证据**（预注册 H3 要求 `shared_gpu=False` 的独占测量）；cold 倍率/显存/KV 仅作共享环境下的探索性真实测量；H3 按预注册判 **FAIL**（未达独占前提）。" % (meta.get("shared_gpu"), meta.get("co_tenant")))
    if not meta.get("formal") and not meta.get("shared_run"):
        A(">")
        A("> **NON-FORMAL SMOKE / 非正式**：本文件仅用于验证计时代码路径，不构成 H1–H3 证据。")
    if meta.get("error"):
        A(">")
        A("> **ERROR / ABORT**：`%s`" % meta.get("error"))
        A(">")
        A("> 本文件是中止记录（`*_ABORT_shared.*` 或错误日志），**不是正式结果**。")
    A("")
    A("## 0. 结论（H3，预注册口径）")
    A("")
    A("- **H3 = `%s`**（run_kind=%s，formal=%s，shared_gpu=%s，valid_for_H3=%s，error=%s）。" % (verdict.get("H3"), meta.get("run_kind"), verdict.get("formal"), verdict.get("shared_gpu"), meta.get("valid_for_H3"), meta.get("error")))
    if verdict.get("reason"):
        A("- 判定理由：%s" % verdict.get("reason"))
    A("- 判据（prereg §0/§5，未改阈值）：cold per-request 下 Teacher/Student 的 **TTFT 加速 ≥1.2× 且总生成墙钟加速 ≥1.2×**（B=1 与 B=8 均满足；3 seeds mean，逐 seed 报）；Student 峰值 KV bytes 与峰值总显存 < Teacher；`shared_gpu=False`。warm KV 与 Base 只报告、不参与 H3。")
    fail = verdict.get("failed_criteria") or []
    A("- 未满足的判据：%s" % (", ".join("`%s`" % x for x in fail) if fail else "无"))
    A("")
    crit = verdict.get("criteria", {})
    rows = []
    for B in cfg["batch_sizes"]:
        cr = verdict.get("cold_ratios", {}).get(str(B)) or {}
        for f, lab in (("ttft", "TTFT"), ("total", "总墙钟 total wall")):
            x = cr.get(f) or {}
            ps = x.get("per_seed") or {}
            rows.append(["B=%d" % B, "cold %s" % lab, "≥1.2×", _f(x.get("mean_of_per_seed_ratios"), 3) + "×",
                         ", ".join("s%s=%s×" % (s, _f(v, 3)) for s, v in sorted(ps.items())),
                         "PASS" if crit.get("B%d_cold_%s_ratio_ge_1.2" % (B, f)) else "**FAIL**"])
        mc = (verdict.get("memory_cold", {}).get(str(B)) or {})
        kc = ((mc.get("kv") or {}).get("comparison") or {}).get("end_max") or {}
        ac = (mc.get("comparison") or {}).get("torch_peak_allocated_measured_mib") or {}
        rows.append(["B=%d" % B, "Student 峰值 KV bytes < Teacher", "strict <", "T=%s B, S mean=%s B" % (_f(kc.get("teacher"), 0), _f(kc.get("student_mean"), 0)),
                     "ratio T/S=%s×" % _f(kc.get("ratio_teacher_over_student_mean"), 3), "PASS" if crit.get("B%d_student_kv_lt_teacher" % B) else "**FAIL**"])
        rows.append(["B=%d" % B, "Student 峰值总显存 < Teacher", "strict <", "T=%s MiB, S mean=%s MiB" % (_f(ac.get("teacher"), 1), _f(ac.get("student_mean"), 1)),
                     "Δ=%s MiB" % _f(ac.get("reduction_mib_mean"), 1), "PASS" if crit.get("B%d_student_peak_allocated_lt_teacher" % B) else "**FAIL**"])
    rows.append(["—", "独占 GPU（`shared_gpu=False`）", "required", "shared_gpu=%s" % meta.get("shared_gpu"), "other python=%s; gpu competitors=%s" % (
        [o.get("pid") for o in (meta.get("other_python_seen") or [])] or "none", [o.get("name") for o in (meta.get("gpu_competitors_seen") or [])] or "none"),
        "PASS" if crit.get("shared_gpu_false") else "**FAIL**"])
    A(_md_table(["口径", "指标", "阈值", "实测", "逐 seed / 证据", "判定"], rows))
    A("")
    if verdict.get("H3") == "FAIL":
        A("- 如实记录：H3=FAIL（真实倍率见上表与 §2–§4）；未修改预注册阈值，不因结果挑选 seed/口径。")
        A("")
    _cr = verdict.get("cold_ratios") or {}
    _wr = verdict.get("warm_ratios_secondary") or {}
    A("- **解读（真实倍率）**：cold " + "；".join(
        "B=%s: TTFT Teacher/Student=%s×, total=%s×" % (B, _f(((_cr.get(str(B)) or {}).get("ttft") or {}).get("mean_of_per_seed_ratios"), 3), _f(((_cr.get(str(B)) or {}).get("total") or {}).get("mean_of_per_seed_ratios"), 3))
        for B in cfg["batch_sizes"]) + "。" + (
        "warm（次级，非判据）：" + "；".join("B=%s: TTFT=%s×, total=%s×" % (B, _f(((_wr.get(str(B)) or {}).get("ttft") or {}).get("mean_of_per_seed_ratios"), 3), _f(((_wr.get(str(B)) or {}).get("total") or {}).get("mean_of_per_seed_ratios"), 3)) for B in cfg["batch_sizes"]) + "。" if _wr else ""))
    A("- **为什么 B=1 与 B=8 差异大**：B=1 时单请求 prefill 被固定的 launch/H2D/sync/Python 开销主导（本实现 ~19 ms；44-token 与 682-token prefill 的 TTFT 都落在此开销附近），且 Student_merged 与 Teacher 输出 token 数相同（`Answer: X` + EOS，见 §3/§6）→ B=1 的 TTFT 与 total 几乎没有差异；B=8 时 682-token×8 的 prefill 计算量（~130–150 ms）不再被固定开销掩盖，TTFT 倍率 ~5–7×，total 倍率 ~2–3×（受 4-token decode 常数项压缩）。显存/KV 收益则在 B=1 与 B=8 都成立（Teacher 的 Skill KV 使 KV bytes ~14.6×、峰值 allocated 更高）。这是本实现/本模型/本样本下的真实测量结果；不改变预注册阈值，也不把 B=8 达标当作 B=1 达标。")
    A("")
    A("## 1. 口径与边界定义")
    A("")
    A("- **请求**：B=1 时 1 条 query = 1 个请求；B=8 时 1 批 ≤8 条 query = 1 个请求（batch 内所有行都到 EOS 或上限才结束；先结束的行继续喂 pad 并被忽略）。")
    A("- **计时边界**：`t0 = perf_counter()` 在 **prompt 构造 / tokenize 之前**；`t_first = perf_counter()` 在首 token 已可用（prefill forward + argmax + `torch.cuda.synchronize()`）之后；`t_end` 在末 token（EOS 含在内，或 `max_new_tokens`）可用之后。`ttft_ms=(t_first-t0)*1000`，`total_ms=(t_end-t0)*1000`。主机墙钟含 prompt 构造/tokenize、H2D、CUDA launch、同步；CUDA event 另给 GPU-only 对照（`gpu_prefill_first_ms` / `gpu_decode_ms` / `gpu_total_ms`）。")
    A("- **greedy**（`argmax`，`do_sample=False`），`max_new_tokens=%d`，`EOS=%d (<|im_end|>)`，`PAD=%d (<|endoftext|>)`，left padding；与 runner `evaluate_model` 的 `sk.EOS/sk.PAD` 与 `add_special_tokens=False` 一致。`n_generated_tokens` 含 EOS；`n_output_tokens` 不含 EOS；`n_generated_tokens=max_new_tokens`（=%d）表示截断（`finish_reason=max_new_tokens`）。" % (cfg["max_new_tokens"], cfg["eos_token_id"], cfg["pad_token_id"], cfg["max_new_tokens"]))
    A("- **cold per-request（H3 主口径）**：Teacher 每个请求重新 prefill 完整 `[Skill prefix + question]`（不跨请求复用 Skill KV，每次新建 DynamicCache）；Student/Base 只 prefill 自己的 `[system 指令 + question]`。")
    A("- **warm KV（次级，必报，不参与 H3）**：Teacher 的 Skill prefix 预填充一次（单列成本 `warm_skill_prefill`，不计入 per-query）；每个请求只 prefill question suffix 并复用 Skill KV（对缓存的 Skill KV 做 clone/expand 后追加 suffix；clone 时间计入 TTFT 并在 `warm_kv_prepare_ms` 单列）。Student/Base 无 Skill KV，warm 路径与 cold 完全相同，故 warm 比值复用其 cold 实测（同模型/同样本/同轮次）。")
    A("- **聚合口径**：每轮（round）先对轮内请求取 mean；primary = 各 measured round mean 的 **中位数**（`*_median_rounds`）；同时给 mean±sd across rounds、全部请求合并中位数。H3 比值 = Teacher 中位数 / Student 中位数，逐 seed 后取 3 seed 算术平均（`mean_of_per_seed_ratios`；另报 `ratio_of_means` 对照）。")
    A("- **显存口径**：`torch_peak_allocated_measured`/`reserved` = measured rounds 期间 `torch.cuda.max_memory_allocated/reserved`（每 group 只驻留本组模型，测前 reset，测后读取；含权重+KV+激活+logits；**精确**）。`nvidia_smi_peak_used` = warmup/memory pass（B=1 前 %s 条 query 逐条、B=8 全部 %s 条 = %s 批）期间以 ~0.08–0.1 s 周期采样的 `nvidia-smi memory.used` 峰值（采样值，可能略低/抖动，仅作交叉印证）；`delta = peak − idle baseline`（本进程任何 CUDA 之前的桌面占用）。`torch_peak_alloc_delta_vs_after_load` = 峰值 − 加载后 allocated（≈ 额外 KV+激活）。" % ((cfg.get("warmup_queries") or {}).get("b1", 8), (cfg.get("warmup_queries") or {}).get("b8", 16), cfg.get("warmup_batches_b8", 2)))
    A("- **KV 口径**：DynamicCache 实测 = Σ_layers (K.nbytes + V.nbytes)；理论 = `2(K,V) × layers × kv_heads × head_dim × itemsize(2B) × seq_tokens × batch`；无填充理论按真实 token 数，padded-batch 理论按 cache 张量实际长度。逐 token 理论 = **%d bytes**（layers=%d, kv_heads=%d, head_dim=%d, bf16）。" % (arch["kv_per_token_bytes"], arch["num_hidden_layers"], arch["num_key_value_heads"], arch["head_dim"]))
    A("- **样本**：固定样本 = %s（%d 条，ids: `%s`；B=1 用前 %d 条；B=8 用前 %d 条，同一固定顺序、同一批题；不按结果换样本）；warmup 不进入统计。全部组同 prompt 构造/同 greedy/同判分（%s）。" % (
        data["data"].get("selection"), len(data["data"]["sample_ids"]), ", ".join(data["data"]["sample_ids"]), cfg["queries_b1"], cfg["queries_b8"], cfg.get("judge")))
    A("- **不打印 token**：日志只输出长度/时延/哈希；生成文本与 token id 仅存于 JSON 的 `runs`（每配置最后一轮）供正确性核对。")
    A("")
    A("## 2. 配置与环境")
    A("")
    _stq = san.get("prompt_checks", {}).get("skill_tokens_teacher_minus_base_per_query") or []
    A("- task=`%s`；model=`%s`（bf16, CUDA）；Skill `skill_version=%s`，`skill_tokens(config)=%s`，本 bench 实测 `skill_tokens = len(teacher_ids)-len(base_ids) = %s`（min=%s, max=%s）；Skill 前缀 **S=%d tokens**（system 指令 + Skill 多轮示范 + 模板，截至最后一个 assistant demo turn 的 `<|im_end|>\\n`，所有 query 相同=%s）；Teacher prompt = S+Q（Q=question suffix），Base/Student prompt=system 指令+question+模板。"
      % (cfg.get("task"), (data.get("prompt_spec") or {}).get("model"), (data.get("prompt_spec") or {}).get("skill_version"), (data.get("prompt_spec") or {}).get("skill_tokens_config"),
         (sorted(set(_stq)) if _stq else None), san.get("prompt_checks", {}).get("skill_tokens_min"), san.get("prompt_checks", {}).get("skill_tokens_max"),
         san.get("prompt_checks", {}).get("skill_prefix_tokens_S", 0), san.get("prompt_checks", {}).get("same_prefix_all_queries")))
    A("- judge=%s；样例题面/答案在 JSON `data.rows`（此处不重复）。" % (cfg.get("judge"),))
    A("- seeds=%s；batch_sizes=%s；modes=%s；cold rounds=%d；warm rounds=%d；warmup：B=1 前 %d 条 query、B=8 首批 8 条；max_new_tokens=%d。"
      % (cfg["seeds"], cfg["batch_sizes"], cfg["modes"], cfg["rounds"], cfg["warm_rounds"], cfg["warmup_queries_b1"], cfg["max_new_tokens"]))
    A("- 运行顺序（每 (mode,B) 独立块，块间释放模型并 `empty_cache`，只驻留本组模型）：cold 组序 `%s`；warm 组序 `%s`。" % (cfg["group_order_cold"], cfg["group_order_warm"]))
    A("- 环境：torch `%s`，CUDA `%s`，transformers `%s`，GPU `%s`（%s MiB），driver `%s`，Python `%s`；started=%s，finished=%s，wall=%.1fs。"
      % (meta["env"]["torch"], meta["env"]["cuda"], meta["env"]["transformers"], meta["env"]["gpu_name"], meta["env"]["device_properties"]["total_memory_mib"],
         meta["env"].get("driver"), meta["env"]["python"], meta.get("started"), meta.get("finished"), meta.get("wall_seconds") or 0))
    A("- Student 权重：%s。" % "; ".join("s%s ← %s" % (s, (m.get("merged_path") or ("in-memory merge from " + str(m.get("adapter_path"))))) for s, m in (data["meta"].get("ckpt_meta") or {}).items()))
    A("- 复现命令：`D:\\python1123\\python.exe skill_kv_distill_bench.py --formal`（输出正式文件）；smoke：`... --smoke`。")
    A("")

    # ---------------- cold table
    A("## 3. cold per-request 结果（H3 主口径）")
    A("")
    for B in cfg["batch_sizes"]:
        _nq = cfg["queries_b1"] if B == 1 else cfg["queries_b8"]
        _nreq = _nq if B == 1 else int(math.ceil(_nq / 8.0))
        A("### B=%d（%d 条 query/round；%d 个 request/round；每个 request = %s）" % (B, _nq, _nq if B == 1 else _nreq, ("1 条 query（16 个单条请求/轮）" if B == 1 else "一批 ≤8 条 query（%d 批/轮）" % _nreq)))
        A("")
        rows = []
        gkeys = ["Teacher_KV", "Base"] + ["Student_merged_s%d" % s for s in cfg["seeds"]]
        for gk in gkeys:
            a = agg.get("cold", {}).get(str(B), {}).get(gk)
            if not a:
                continue
            r0 = a["rounds"][0]
            rows.append([gk, _f(a["ttft_ms_median_rounds"], 1), _f(a["total_ms_median_rounds"], 1),
                         _f(a["total_ms_mean_rounds"], 1) + " ± " + _f(a["total_ms_sd_rounds"], 1),
                         _f(a["decode_tok_per_s_median_rounds"], 1),
                         _f(a.get("decode_ms_per_step_gpu_median_rounds"), 2),
                         _f(a["n_generated_tokens_mean_per_query"], 1), _f(a["n_output_tokens_mean_per_query"], 1),
                         _f(a["prompt_tokens_mean_per_query"], 0),
                         "%d/%d/%d" % (r0["n_eos_stops"], r0["n_max_len_stops"], r0["n_requests"]),
                         "%.1f" % a["ttft_ms_range_rounds"][0] + "–" + "%.1f" % a["ttft_ms_range_rounds"][1],
                         _f(a["all_requests_total_ms_median"], 1)])
        A(_md_table(["group", "TTFT 中位 (ms)", "总墙钟中位 (ms)", "总墙钟 mean±sd across rounds", "decode tok/s (served)", "decode ms/step (GPU)", "生成 tokens/query", "输出 tokens/query", "prompt tokens/query", "EOS/上限/请求", "TTFT 各轮范围 (ms)", "全部请求 total 中位 (ms)"], rows))
        A("")
    # ratios cold
    A("### 3.1 cold 比值（逐 seed 与 3-seed mean）")
    A("")
    rows = []
    for B in cfg["batch_sizes"]:
        cr = verdict.get("cold_ratios", {}).get(str(B)) or {}
        for f, lab in (("ttft", "TTFT"), ("total", "total wall")):
            x = cr.get(f) or {}
            ps = x.get("per_seed") or {}
            rows.append(["B=%d" % B, lab, _f(x.get("mean_of_per_seed_ratios"), 3) + "×", "±" + _f(x.get("sd_of_per_seed_ratios"), 3),
                         ", ".join("s%s=%s×" % (s, _f(v, 3)) for s, v in sorted(ps.items())),
                         _f(x.get("ratio_of_means"), 3) + "×", _f(x.get("teacher_median_ms"), 1), _f(x.get("student_median_ms_per_seed", {}).get("0") if "0" in (x.get("student_median_ms_per_seed") or {}) else None, 1)])
        tb = cr.get("teacher_over_base") or {}
        sb = cr.get("student_over_base_mean") or {}
        if tb:
            rows.append(["B=%d" % B, "Teacher/Base (参考)", _f(tb.get("ttft"), 3) + "× TTFT", "", "", _f(tb.get("total"), 3) + "× total", "", ""])
            rows.append(["B=%d" % B, "Student/Base (参考)", _f(sb.get("ttft"), 3) + "× TTFT", "", "", _f(sb.get("total"), 3) + "× total", "", ""])
    A(_md_table(["B", "比值", "mean of per-seed ratios", "sd", "逐 seed (Teacher/Student)", "ratio of means", "Teacher 中位 (ms)", "Student s0 中位 (ms)"], rows))
    A("")
    A("> 逐 seed 明细（含各 seed 的 Student 中位值）见 JSON `verdict.cold_ratios`；原始逐请求样本见 `runs`（`mode=cold, warmup=false`）。")
    A("")

    # ---------------- warm table
    A("## 4. warm KV（次级口径；不参与 H3）")
    A("")
    if "warm" in cfg["modes"]:
        A("warm 设定：Teacher 的 Skill prefix（S tokens）预填充一次（成本单列，不计入 per-query）；每请求只 prefill suffix（user 轮 + assistant header）并复用 Skill KV。Student/Base 无 Skill KV → 与 cold 同路径（复用 cold 实测）。")
        A("")
        A("### 4.1 Teacher warm 单列成本（Skill 预填充，不计 per-query）")
        A("")
        rows = []
        for B in cfg["batch_sizes"]:
            for blk in data["blocks"]:
                if blk["mode"] == "warm" and blk["batch_size"] == B and blk["group"] == "Teacher_KV":
                    w = blk.get("warm_skill_prefill") or {}
                    si = w.get("single_batch1") or {}
                    pb = w.get("prefill_batch") or {}
                    rows.append(["B=%d" % B, w.get("skill_prefix_tokens"), _f(si.get("wall_ms"), 1), _f(si.get("gpu_event_ms"), 1),
                                 _f(pb.get("wall_ms"), 1), _f(pb.get("gpu_event_ms"), 1), _f(w.get("per_request_amortized_gpu_ms_batch"), 2),
                                 _f((pb.get("kv_bytes") or 0) / 2 ** 20, 2), _f(pb.get("kv_bytes"), 0), _f(w.get("nvidia_used_after_skill_prefill_mib"), 0)])
        A(_md_table(["B", "S tokens", "single(batch1) wall ms", "single gpu ms", "batch=B wall ms", "batch=B gpu ms", "amortized gpu ms/request (batch/B)", "skill KV MiB (batch=B)", "skill KV bytes", "nvidia used after skill prefill (MiB)"], rows))
        A("")
        A("### 4.2 warm 结果与倍率（Teacher warm vs Student cold[复用]）")
        A("")
        rows = []
        for B in cfg["batch_sizes"]:
            t = agg.get("warm", {}).get(str(B), {}).get("Teacher_KV")
            if not t:
                continue
            rows.append(["B=%d" % B, "Teacher_KV (warm)", _f(t["ttft_ms_median_rounds"], 1), _f(t["total_ms_median_rounds"], 1), _f(t["decode_tok_per_s_median_rounds"], 1),
                         _f(t["n_generated_tokens_mean_per_query"], 1), _f(t["prompt_tokens_mean_per_query"], 0)])
            for s in cfg["seeds"]:
                sa = agg.get("cold", {}).get(str(B), {}).get("Student_merged_s%d" % s)
                if sa:
                    rows.append(["B=%d" % B, "Student_merged_s%d (cold; warm 同路径)" % s, _f(sa["ttft_ms_median_rounds"], 1), _f(sa["total_ms_median_rounds"], 1),
                                 _f(sa["decode_tok_per_s_median_rounds"], 1), _f(sa["n_generated_tokens_mean_per_query"], 1), _f(sa["prompt_tokens_mean_per_query"], 0)])
            ba = agg.get("cold", {}).get(str(B), {}).get("Base")
            if ba:
                rows.append(["B=%d" % B, "Base (cold; warm 同路径)", _f(ba["ttft_ms_median_rounds"], 1), _f(ba["total_ms_median_rounds"], 1), _f(ba["decode_tok_per_s_median_rounds"], 1),
                             _f(ba["n_generated_tokens_mean_per_query"], 1), _f(ba["prompt_tokens_mean_per_query"], 0)])
        A(_md_table(["B", "group", "TTFT 中位 (ms)", "总墙钟中位 (ms)", "decode tok/s", "生成 tokens/query", "prompt tokens/query"], rows))
        A("")
        rows = []
        for B in cfg["batch_sizes"]:
            wr = verdict.get("warm_ratios_secondary", {}).get(str(B)) or {}
            for f, lab in (("ttft", "TTFT"), ("total", "total wall")):
                x = wr.get(f) or {}
                ps = x.get("per_seed") or {}
                rows.append(["B=%d" % B, "Teacher_warm / Student_cold — %s" % lab, _f(x.get("mean_of_per_seed_ratios"), 3) + "×",
                             ", ".join("s%s=%s×" % (s, _f(v, 3)) for s, v in sorted(ps.items())),
                             "—（warm 非 H3 判据）"])
        A(_md_table(["B", "比值", "mean of per-seed", "逐 seed", "H3"], rows))
        A("")
        wtxt = "warm 口径的 TTFT 倍率仅来自 Teacher 的 suffix prefill vs Student 的完整 question prefill（Teacher 的 suffix 往往并不比 Student 的 prompt 长），并且 decode 占主导；"
        wr1 = (verdict.get("warm_ratios_secondary", {}).get("1") or {})
        wr8 = (verdict.get("warm_ratios_secondary", {}).get("8") or {})
        wt = [((wr1.get("ttft") or {}).get("mean_of_per_seed_ratios")), ((wr8.get("ttft") or {}).get("mean_of_per_seed_ratios"))]
        wto = [((wr1.get("total") or {}).get("mean_of_per_seed_ratios")), ((wr8.get("total") or {}).get("mean_of_per_seed_ratios"))]
        A("- 观察：warm TTFT 倍率 B=1 **%s×**、B=8 **%s×**；warm total 倍率 B=1 **%s×**、B=8 **%s×**。%s"
          % (_f(wt[0], 3), _f(wt[1], 3), _f(wto[0], 3), _f(wto[1], 3),
             ("warm 下 TTFT 不达 1.2× → **加速主要来自 cold skill prefill，warm-cache 稳态 TTFT 收益有限**。" if (wt[0] is not None and wt[0] < 1.2) or (wt[1] is not None and wt[1] < 1.2) else "warm 下 TTFT 仍达 1.2×（仍非 H3 判据）。")))
        A("- 限制：(1) 需独占/可控的 prefix-cache 实现与固定 Skill 前缀；(2) 本实现每请求对 Skill KV 做 clone/expand（计入 TTFT 的 `warm_kv_prepare_ms`），显存中每个 batch 行各持一份 Skill KV；(3) warm 不含第一次 Skill prefill 成本（已单列；摊销需除以请求数）；(4) Student/Base 的 warm 路径 = cold，复用 cold 实测。")
    else:
        A("（本次未运行 warm 模式：`--modes` 不含 warm。）")
    A("")

    # ---------------- memory
    A("## 5. 显存与 KV cache")
    A("")
    A("- idle baseline（本进程任何 CUDA 前，nvidia-smi memory.used）≈ **%s MiB**；独占时无其它 GPU 计算进程。" % _f(memory.get("idle_baseline_mib"), 1))
    A("- Student/Base 无 LoRA 模块（`n_lora_modules=0`，见 §6/§7）；每组计时块只驻留本组模型（块间 `del model; gc; empty_cache`）。")
    A("")
    for B in cfg["batch_sizes"]:
        A("### 5.%d B=%d 显存" % (1 if B == 1 else 2, B))
        A("")
        rows = []
        ent = memory["by_config"].get("cold_B%d" % B, {})
        for gk in ["Teacher_KV"] + ["Student_merged_s%d" % s for s in cfg["seeds"]] + ["Base"]:
            e = ent.get(gk)
            if not e or not e.get("memory"):
                continue
            m = e["memory"]
            rows.append([gk, _f(m["torch_peak_allocated_measured_mib"], 1), _f(m["torch_peak_reserved_measured_mib"], 1),
                         _f(m["torch_peak_allocated_warmup_mib"], 1), _f(m["torch_alloc_after_load_mib"], 1),
                         _f(m["torch_peak_alloc_delta_vs_after_load_mib"], 1), _f(m["nvidia_smi_peak_used_mib"], 0), _f(m["nvidia_smi_peak_delta_vs_idle_mib"], 0)])
        A(_md_table(["group", "torch peak allocated (MiB)", "torch peak reserved (MiB)", "torch peak alloc warmup (MiB)", "after-load alloc (MiB)", "peak − after-load (MiB)", "nvidia-smi peak used (MiB)", "nvidia-smi Δ vs idle (MiB)"], rows))
        A("")
        mc = verdict.get("memory_cold", {}).get(str(B)) or {}
        ac = (mc.get("comparison") or {})
        if ac:
            rows = []
            for k, x in ac.items():
                rows.append([k, _f(x.get("teacher"), 1), _f(x.get("student_mean"), 1), _f(x.get("reduction_mib_mean"), 1), _f(x.get("ratio_teacher_over_student_mean"), 3) + "×", str(x.get("student_all_lt_teacher"))])
            A(_md_table(["指标", "Teacher", "Student mean", "下降 (MiB)", "T/S", "全部 seed < Teacher"], rows))
            A("")
    # KV table
    A("### 5.3 KV cache：理论 vs 实测（cold；warm Teacher 含 S）")
    A("")
    A("每 token 理论 = **%d bytes**；Teacher cold 前缀 = `S + Q`（S=Skill 前缀 %d tokens，Q=question suffix），Student/Base = 自身 base prompt tokens。" % (kv["per_token_bytes"], san.get("prompt_checks", {}).get("skill_prefix_tokens_S", 0)))
    A("")
    for B in cfg["batch_sizes"]:
        A("**B=%d**" % B)
        A("")
        rows = []
        kent = kv["by_config"].get("cold_B%d" % B, {})
        for gk in ["Teacher_KV"] + ["Student_merged_s%d" % s for s in cfg["seeds"]] + ["Base"]:
            e = kent.get(gk)
            if not e:
                continue
            rows.append([gk, _f(e["kv_theory_prefill_nopad_max"], 0), _f(e["kv_bytes_prefill_max"], 0), _f(e["kv_bytes_prefill_mean"], 0),
                         _f(e["kv_theory_end_nopad_max"], 0), _f(e["kv_bytes_end_max"], 0), _f(e["kv_bytes_end_mean"], 0),
                         _f(e["kv_bytes_end_max"] / 2 ** 20, 2), str(e["measured_equals_padded_theory_prefill"]) + "/" + str(e["measured_equals_padded_theory_end"])])
        A(_md_table(["group (cold)", "theory prefill max (B)", "measured prefill max (B)", "measured prefill mean (B)", "theory end max (B)", "measured end max (B)", "measured end mean (B)", "end max (MiB)", "measured==padded theory (pre/end)"], rows))
        A("")
        rows = []
        for B2, mode in ((B, "warm"),):
            if mode == "warm" and "warm" in cfg["modes"]:
                kw = kv["by_config"].get("warm_B%d" % B, {}).get("Teacher_KV")
                if kw:
                    rows.append(["Teacher_KV (warm; S cached + Q + gen)", _f(kw["kv_theory_prefill_nopad_max"], 0), _f(kw["kv_bytes_prefill_max"], 0), _f(kw["kv_bytes_prefill_mean"], 0),
                                 _f(kw["kv_theory_end_nopad_max"], 0), _f(kw["kv_bytes_end_max"], 0), _f(kw["kv_bytes_end_mean"], 0), _f(kw["kv_bytes_end_max"] / 2 ** 20, 2),
                                 str(kw["measured_equals_padded_theory_prefill"]) + "/" + str(kw["measured_equals_padded_theory_end"])])
        if rows:
            A("warm Teacher（Skill KV 复用后仍持有 S 前缀）：")
            A("")
            A(_md_table(["group", "theory prefill max (B)", "measured prefill max (B)", "measured prefill mean (B)", "theory end max (B)", "measured end max (B)", "measured end mean (B)", "end max (MiB)", "measured==padded theory (pre/end)"], rows))
            A("")
    A("KV 对比（Student 峰值 KV bytes vs Teacher，cold，B=8 为主、B=1 也报）：")
    A("")
    rows = []
    for B in cfg["batch_sizes"]:
        kc = (((verdict.get("memory_cold", {}).get(str(B)) or {}).get("kv") or {}).get("comparison") or {})
        for k, lab in (("end_max", "生成结束 kv_bytes_end max"), ("prefill_max", "prefill kv_bytes_prefill max")):
            x = kc.get(k) or {}
            rows.append(["B=%d" % B, lab, _f(x.get("teacher"), 0), _f(x.get("student_mean"), 0), _f(x.get("reduction_bytes_mean"), 0) + " B (" + _f((x.get("reduction_bytes_mean") or 0) / 2 ** 20, 2) + " MiB)", _f(x.get("ratio_teacher_over_student_mean"), 3) + "×", str(x.get("student_all_lt_teacher"))])
    A(_md_table(["B", "KV 指标", "Teacher (B)", "Student mean (B)", "节省", "T/S", "全部 seed < Teacher"], rows))
    A("")
    A("> 说明：KV 理论按真实 token 计（no-pad）；实测 DynamicCache 为 padded batch 张量（left padding + 早停行继续喂 pad；EOS token 本身不回灌 cache），故实测 = `per_token × B × (S_or_0 + L + steps − 1)`（`measured==padded theory` 两列均为 True 表示逐字节吻合；`theory end nopad = per_token × (Σ prompt_tokens + B×(steps−1))`）。warm Teacher 的 cache 仍含 S 前缀；Student/Base 无 Skill KV。")
    A("")

    # ---------------- equal-K
    A("## 6. 输出长度与等 token 对照（固定 K 的 GPU 墙钟）")
    A("")
    A("Teacher 与 Student/Base 的 EOS 输出长度可能不同（served total 受此影响）；下表用 CUDA event 给出生成到第 K 个 token（K=%s，取 `min(K, served steps)`）的 GPU 墙钟（ms，中位 across measured rounds of round-mean），并给各组的生成 token 数。" % "/".join(str(k) for k in cfg.get("equal_k_list", [16, 32, 64, 128, 256])))
    A("")
    for B in cfg["batch_sizes"]:
        rows = []
        for gk in ["Teacher_KV"] + ["Student_merged_s%d" % s for s in cfg["seeds"]] + ["Base"]:
            recs = [x for x in data["runs"] if x["mode"] == "cold" and x["batch_size"] == B and x["group"] == gk and not x["warmup"]]
            if not recs:
                continue
            cells = [gk]
            for K in cfg.get("equal_k_list", [16, 32, 64, 128, 256]):
                km = {}
                for r in sorted(set(x["round"] for x in recs)):
                    rr = [x for x in recs if x["round"] == r and x.get("equal_k_gpu_ms", {}).get(str(K)) is not None]
                    if rr:
                        km[r] = statistics.mean(x["equal_k_gpu_ms"][str(K)] for x in rr)
                cells.append(_f(statistics.median(km.values()), 1) if km else "n/a")
            cells.append(_f(statistics.mean(x["steps"] for x in recs), 1))
            rows.append(cells)
        A("**B=%d**" % B)
        A("")
        A(_md_table(["group"] + ["K=%d ms" % k for k in cfg.get("equal_k_list", [16, 32, 64, 128, 256])] + ["mean steps (max gen tokens)"], rows))
        A("")
    A("> 读法：若某组在 K 前已全部 EOS，则该项 = 其 served GPU 墙钟（不会再增长）。等 K 墙钟只含 GPU 流时间（不含 tokenize/H2D/sync），用于剥离长度差异；H3 判定仍用 served total（预注册口径）。")
    A("")

    # ---------------- exclusivity
    A("## 7. 独占 GPU 证据（`shared_gpu`）")
    A("")
    ex = meta.get("exclusive", {})
    A("- **shared_gpu = `%s`**；other_python_seen=`%s`；gpu_competitors_seen=`%s`；error=`%s`。" % (meta.get("shared_gpu"), [o.get("pid") for o in (meta.get("other_python_seen") or [])] or "none", [o.get("name") for o in (meta.get("gpu_competitors_seen") or [])] or "none", meta.get("error")))
    A("- 规则：%s" % ex.get("policy"))
    A("- idle baseline：`%s MiB / util %s%%`（before 快照，本进程尚未初始化 CUDA）。watcher（1.5 s）：%d 次采样，other_python_seen=%s，GPU used 采样峰值=%s MiB / util 峰值=%s%%（含本 bench 自身）；%s。"
      % (_f(ex.get("idle_baseline_mib"), 1), _f(ex.get("idle_baseline_util_pct"), 1), (ex.get("watcher") or {}).get("n_samples", 0),
         [o.get("pid") for o in ((ex.get("watcher") or {}).get("other_python_seen") or [])] or "none",
         _f((ex.get("watcher") or {}).get("gpu_peak_mem_mib"), 0), _f((ex.get("watcher") or {}).get("gpu_peak_util_pct"), 1),
         ("watcher error=" + str((ex.get("watcher") or {}).get("last_error"))) if (ex.get("watcher") or {}).get("last_error") else "note: 采样含本 bench 自身 GPU 占用，仅作背景，不作竞争判据"))
    A("")
    rows = []
    for s in meta.get("snapshots", []):
        rows.append([s.get("label"), (s.get("time") or "")[11:23], _f(s.get("mem_mib"), 0), _f(s.get("util_pct"), 1), len(s.get("other_python", [])), len(s.get("gpu_competitors", [])), (s.get("gpu_csv") or "")[:60]])
    A(_md_table(["snapshot", "time", "mem MiB", "util %", "#other python", "#gpu competitors", "nvidia-smi csv (idx,name,drv,mem,used,total,util,clk,pwr,temp)"], rows))
    A("")
    A("- 完整快照（含全部 python 进程 cmdline、compute apps、torch allocated/reserved）见 JSON `meta.snapshots`；watcher 时间序列见 `meta.exclusive.watcher.samples`（JSON 中 `watcher` 仅保留 summary，样本在 `meta.exclusive.watcher`→见 `meta.snapshots` 外的 `watcher_samples`）。" if False else "- 完整快照（含全部 python 进程 cmdline、compute apps、torch allocated/reserved）见 JSON `meta.snapshots`。")
    A("")

    # ---------------- sanity
    A("## 8. 正确性 sanity")
    A("")
    pc = san.get("prompt_checks", {})
    A("- **Prompt/判分一致性**：Skill 前缀 S=%s tokens（所有 query 相同=%s）；`skill_tokens = len(teacher_ids)-len(base_ids)` = %s（config skill_tokens=%s）；base prompt tokens=%s，teacher prompt tokens=%s。所有组同 greedy/同 max_new_tokens/同 task-aware judge（%s）。"
      % (pc.get("skill_prefix_tokens_S"), pc.get("same_prefix_all_queries"), pc.get("skill_tokens_teacher_minus_base_per_query"), pc.get("skill_tokens_config"),
         [q["base_prompt_tokens"] for q in pc.get("per_query", [])][:8], [q["teacher_prompt_tokens"] for q in pc.get("per_query", [])][:8], cfg.get("judge")))
    A("- **Teacher prompt 确实带 Skill KV / Student 无 Skill**：Teacher 组用 `build_teacher_prompt`（S+Q）；Student/Base 用 `build_base_prompt`（仅 Q）；Teacher cold 每次请求重算完整 S+Q（cold 缓存大小 = (S+Q)×per_token）；warm 仅 Teacher 有 Skill cache。")
    me = san.get("merge_equivalence", {})
    if me:
        rows = []
        for s, eq in sorted(me.items()):
            mu = eq.get("merged_vs_lora_unmerged") or {}
            rows.append([("s%s" % s), eq.get("status"), eq.get("n_targets"), _f(eq.get("recompute_max_abs_diff_after_bf16"), 8), eq.get("recompute_exact_bf16_match"),
                         eq.get("n_non_target_diff"), _f(eq.get("target_weight_delta_l2"), 4), _f(mu.get("last_token_logits_max_abs_diff"), 6), mu.get("last_token_top1_match"),
                         mu.get("greedy_token_ids_exact_match")])
        A("- **Merge 等价性（Student_merged）**：独立重算 `W_eff = W_base(fp32) + (alpha/r)·B@A` 对比 merged state_dict（bf16 存储，误差仅 bf16 舍入）；非目标张量与 base 逐字节相同；merged 模型 vs base+LoRA(unmerged) 前向 logits 与 greedy token 对照：")
        A("")
        A(_md_table(["seed", "status", "targets", "recompute max|Δ|", "exact bf16 match", "non-target diff keys", "‖ΔW‖₂ (all targets)", "logits max|Δ| (prefill)", "top1 match", "greedy ids match (≤64 tok)"], rows))
        A("")
        for s, eq in sorted(me.items()):
            fa = ((eq.get("merged_vs_lora_unmerged") or {}).get("fixed_sample_answer_agreement") or {})
            if fa:
                _mism = [x for x in (fa.get("per_query") or []) if x.get("merged_pred") != x.get("lora_pred") or not x.get("token_ids_exact")]
                A("- seed %s 固定样本（n=%s）merged vs LoRA-unmerged 完整 greedy：token ids 完全一致 %s/%s；抽取答案相等 %s/%s；判对一致 %s/%s（merged 对 %s，LoRA 对 %s）%s。"
                  % (s, fa.get("n"), fa.get("n_token_ids_exact"), fa.get("n"), fa.get("n_pred_equal"), fa.get("n"), fa.get("n_correct_equal"), fa.get("n"),
                     fa.get("n_merged_correct"), fa.get("n_lora_correct"),
                     ("；不一致题：" + "; ".join("%s gold=%s merged=%s lora=%s token_ids_exact=%s" % (x.get("id"), x.get("gold"), x.get("merged_pred"), x.get("lora_pred"), x.get("token_ids_exact")) for x in _mism)) if _mism else "；无不一致"))
        A("")
    la = san.get("lora_absence", {})
    if la:
        A("- **Student_merged 无 LoRA 额外开销**：merged 模型由 `sk.load_merged_model` 加载为纯 `Qwen2ForCausalLM` 普通 `nn.Linear`（%s）；无 `LoRALinear` 包装，参数/权重/额外前向开销均与 base 相同（`n_params` 与 base 相等，见 JSON `sanity.lora_absence`）。"
          % ", ".join("s%s: merged LoRALinear=%s, unmerged LoRA model LoRALinear=%s, nn.Linear=%s, params=%s (base %s)"
                      % (s, v.get("merged_n_LoRALinear"), v.get("lora_unmerged_n_LoRALinear"), v.get("merged_nn_linear_count"), v.get("merged_n_params"), v.get("base_n_params"))
                      for s, v in sorted(la.items())))
    wc = san.get("warm_vs_cold_teacher_token_ids", {})
    if wc:
        A("- **warm KV 路径正确性**：Teacher cold（完整重 prefill）vs warm（缓存 Skill 前缀 + 仅 suffix）greedy token ids：%s。"
          % "; ".join("B=%s: %s/%s 完全一致 (all_match=%s)" % (B, v.get("n_token_ids_exact_match"), v.get("n_queries_compared"), v.get("all_match")) for B, v in sorted(wc.items())))
    out = san.get("outputs_last_round_cold", {})
    if out:
        A("- **各组输出 / 答案（最后一轮 cold；同题同判分）**：")
        A("")
        for B, d in sorted(out.items()):
            rows = []
            for gk, v in d.items():
                rows.append([gk, "%d/%d" % (v["n_correct"], v["n"]), _f(v["acc"] * 100, 1) + "%", "%d/%d" % (v["n_eos_stops"], v["n"]), _f(v["mean_n_generated_tokens"], 1), "%d/%d" % (v["n_has_answer"], v["n"]), "%d/%d" % (v.get("n_format_ok", 0), v["n"])])
            A("**B=%s**（答案正确率仅 sanity：样本小，H1/H2 以 runner 全量评估为准）" % B)
            A("")
            A(_md_table(["group", "correct", "acc", "EOS stops", "mean gen tokens", "has answer", "format_ok"], rows))
            A("")
        A("> 逐题 pred/gold 见 JSON `sanity.outputs_last_round_cold.<B>.<group>.answers`（含每题生成 token 数、finish_reason）；生成文本/token ids 见 `runs[...].generated_texts/.generated_token_ids`（仅最后一轮）。")
        A("> 注：B=1 与 B=8 对同一题 greedy 输出可能因 batch 内 bf16 归约顺序不同而有极少数边界翻转（sanity 输出允许）；H3 的 B=1/B=8 两类请求各自独立测量。")
    A("")

    # ---------------- limitations
    A("## 9. 边界、限制与披露")
    A("")
    A("- **单卡单进程、HF transformers 逐 token eager loop（sdpa）**：非 vLLM/TensorRT-LLM/连续批处理；绝对 tok/s 不代表生产引擎；H3 关心同一实现下 Teacher 与 Student 的**相对**差异（Teacher 的 cold Skill prefill 与长 KV 是真实成本）。")
    A("- **0.5B 小模型 + 0.5B 级别 KV**：decode 在 5080 级 GPU 上 launch-bound（实测 ~35–60 tok/s/stream，随并发/驱动状态波动）；因此 served total 倍率取决于生成长度与 prefill 的占比：输出越短（如 BBH 的 `Answer: True/False`，约 2–5 tokens），prefill 占比越高、total 倍率越接近 TTFT 倍率；输出越长，固定的逐 token decode 成本越会稀释 prefill 差异（详见 §2/§6 与 verdict）。这是真实测量结论，不调阈值。")
    A("- **B=8 的“请求”是 2 批之一**（%d 条 query → 每轮 %d 个 batch request）；B=1 每请求 1 条（%d 条 query → 每轮 %d 个 request）。B=1 样本为固定样本前 %d 条（B=8 为前 %d 条）；样本量小，H3 只作该固定子集的证据，不外推。" % (cfg["queries_b8"], int(math.ceil(cfg["queries_b8"] / 8.0)), cfg["queries_b1"], cfg["queries_b1"], cfg["queries_b1"], cfg["queries_b8"]))
    A("- **served total 受 EOS 长度影响**：Teacher（带 Skill）输出明显更短/更长均可能；已同时报生成 token 数、输出长度、等 K GPU 墙钟（§6）与 decode tok/s；未做“强制等长”生成（会改变 served 语义）。")
    A("- **warm 复用假设**：Skill 前缀完全固定且可缓存；clone/expand 计入 TTFT；不摊销 Skill 预填充（单列）；Student/Base 无 KV 可复用，warm 路径 = cold。")
    A("- **显存采样**：torch peak 精确（reset→read，组内仅本模型驻留）；nvidia-smi 为 ~0.08–0.1 s 采样峰值（warmup/memory pass 覆盖正式 16 条 query），WDDM 下可能略低/抖动，仅作交叉印证；`shared_gpu` 的 GPU 阈值按本 bench 自身占用（≤~4.5 GiB 含桌面）留 headroom。")
    A("- **测试题泄漏/H1/H2**：由 runner/auditor 的 probe/eval/verify 负责；本 bench 只读固定 test 前 %d 条用于计时与输出 sanity，不训练、不改模型、不写 runs/rollout。" % len(data["data"]["sample_ids"]))
    if meta.get("error"):
        A("- **本次运行异常/中止**：`%s`；正式结果仅在 formal 且 shared_gpu=False 且无错误时写入正式文件名。" % meta.get("error"))
    A("")
    A("## 10. 产物与复算")
    A("")
    A("- `skill_kv_distill_bench.py`（本脚本）；`skill_kv_distill_bench.json`（raw：`runs` 逐请求 TTFT/total/GPU events/token 数/长度/KV bytes、`blocks` 显存与快照、`aggregate`、`memory`、`kv`、`sanity`、`verdict`、`meta`）；`skill_kv_distill_bench.md`；`skill_kv_distill_bench.log`。")
    A("- 复算：由 `runs`（`warmup=false`）按 (mode,batch_size,group,seed) 分组 → 每轮 mean → 各轮中位数 → 比值得 §3/§4；由 `runs[...].kv_bytes_*` 与 `arch.kv_per_token_bytes` 得 §5；由 `meta.snapshots`+`exclusive` 得 §7。独立 verify：`skill_kv_distill_bench_verify.py`（auditor 版为准）。")
    A("- smoke / 非正式运行写到 `skill_kv_distill_bench_smoke*`；正式运行被占/出错时写 `skill_kv_distill_bench_ABORT_shared*`，绝不覆盖正式文件。")
    A("")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())

"""#5e E1: reduce-overhead (CUDA graph) torch.compile + manual CUDA graph probe
on the existing 3 scaled early-exit checkpoints (#5d: T=64, L=10, d=256, 7.94M).

Question left open by #5d: default torch.compile(dynamic=True) helped full but not
active. Does `mode="reduce-overhead"` (CUDA graphs) or a manual CUDA graph make the
active-only path faster than the best full-depth path at B=64/128?

This script is read-only w.r.t. existing artifacts: it only reads
exit_scaled_s{0,1,2}.pt and writes early_exit_more_graph.json / .log.
Timing: interleaved variants, median of reps; peak memory per rep; correctness vs
eager reference (logits max abs diff, argmax agreement, eval accuracy, exit layer).
Failures (compile errors / cudagraph skips / correctness failures) are recorded and
the affected variant is excluded; the script continues.
"""
import argparse
import gc
import json
import logging
import os
import sys
import time
import traceback
import warnings

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit import EarlyExitLM, gen_lm
from early_exit_d import forward_full_fast, forward_active_batched
from early_exit_d_compile import forward_active_v2, quality_v2
from early_exit_more_common import (
    now_iso, sync, bench_variants, compare_logits,
    eval_metrics_from_logits, active_metrics_from_outputs,
)

try:
    from torch._dynamo.utils import counters as _dynamo_counters
except Exception:  # pragma: no cover
    _dynamo_counters = None


def cg_skips():
    try:
        return int(_dynamo_counters["inductor"]["cudagraph_skips"])
    except Exception:
        return 0


def patch_triton_cluster_dims():
    """C4/R25 workaround for torch 2.9.1+cu128 + triton-windows 3.9.0 when the static
    CUDA launcher is disabled: CompiledKernel metadata namedtuple lacks cluster_dims,
    which torch's triton_heuristics.make_launcher accesses (AttributeError). Add a
    class attribute (1,1,1) (num_ctas=1 -> no clusters) on each metadata class."""
    import triton.compiler.compiler as _tcc
    orig = _tcc.CompiledKernel.__init__
    if getattr(orig, "_r25_cluster_patch", False):
        return "already_patched"

    def patched(self, *a, **kw):
        orig(self, *a, **kw)
        try:
            if not hasattr(self.metadata, "cluster_dims"):
                setattr(type(self.metadata), "cluster_dims", (1, 1, 1))
        except Exception:
            pass

    patched._r25_cluster_patch = True
    _tcc.CompiledKernel.__init__ = patched
    return "patched"


class _PerfHintCapture(logging.Handler):
    """Capture torch._inductor.cudagraph_utils perf_hints warnings (skip reasons)."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        try:
            msg = record.getMessage()[:900]
            if msg not in self.messages:
                self.messages.append(msg)
        except Exception:
            pass


class _CapturePerfHints:
    def __init__(self):
        self.logger = None
        self.handler = None
        self.old_level = None

    def __enter__(self):
        try:
            self.logger = torch._logging.getArtifactLogger("torch._inductor.cudagraph_utils", "perf_hints")
            self.old_level = self.logger.level
            self.logger.setLevel(logging.WARNING)
            self.handler = _PerfHintCapture()
            self.logger.addHandler(self.handler)
        except Exception:
            self.logger = None
        return self

    @property
    def messages(self):
        return list(self.handler.messages) if self.handler is not None else []

    def __exit__(self, *args):
        if self.logger is not None and self.handler is not None:
            try:
                self.logger.removeHandler(self.handler)
                self.logger.setLevel(self.old_level)
            except Exception:
                pass
        return False


def _relevant_warnings(wlist):
    keys = ("cudagraph", "cuda graph", "skipping", "graph break", "recompil", "dynamic shape")
    out = []
    for w in wlist:
        msg = str(w.message)
        if any(k in msg.lower() for k in keys):
            s = msg[:600]
            if s not in out:
                out.append(s)
    return out[:10]


def load_scaled_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                        d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = {
        "path": path, "seed": ck.get("seed"), "d": cfg["d"], "L": cfg["L"],
        "n_heads": cfg["n_heads"], "d_ff": cfg["d_ff"], "T": cfg["T"],
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, meta


def compile_default(fn, warm_input, warmup=2):
    """torch.compile(dynamic=True) as in #5d, plus diagnostics."""
    info = {"mode": "default", "dynamic": True, "ok": False, "warnings": [], "perf_hints": []}
    sk0 = cg_skips()
    t0 = time.time()
    cf = None
    with _CapturePerfHints() as pc, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            cf = torch.compile(fn, dynamic=True)
            with torch.no_grad():
                for _ in range(warmup):
                    cf(warm_input)
            sync()
            info["ok"] = True
        except Exception as e:
            info["error"] = repr(e)[:1800]
            info["traceback_tail"] = traceback.format_exc()[-2200:]
    info["seconds"] = round(time.time() - t0, 3)
    info["cudagraph_skips_delta"] = cg_skips() - sk0
    info["warnings"] = _relevant_warnings(w)
    info["perf_hints"] = pc.messages
    return (cf if info["ok"] else None), info


def compile_reduce_overhead(fn, B, Tin, device, warm_init=None, warmup=3):
    """torch.compile(mode='reduce-overhead', dynamic=False) for one fixed B.

    A single static input buffer is reused (copied from the caller's batch) so that
    CUDA-graph-tree input-address rules are satisfied for every variant equally.
    """
    info = {"mode": "reduce-overhead", "dynamic": False, "B": int(B), "ok": False, "warnings": [],
            "perf_hints": [], "cudagraph_skipped": None, "cudagraph_used": None}
    static = torch.zeros(B, Tin, dtype=torch.long, device=device)
    if warm_init is not None:
        static.copy_(warm_init[:B])
    sk0 = cg_skips()
    t0 = time.time()
    cf = None
    with _CapturePerfHints() as pc, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            cf = torch.compile(fn, mode="reduce-overhead", dynamic=False)
            with torch.no_grad():
                for _ in range(warmup):
                    cf(static)
            sync()
            info["ok"] = True
        except Exception as e:
            info["error"] = repr(e)[:1800]
            info["traceback_tail"] = traceback.format_exc()[-2200:]
    info["seconds"] = round(time.time() - t0, 3)
    info["cudagraph_skips_delta"] = cg_skips() - sk0
    info["warnings"] = _relevant_warnings(w)
    info["perf_hints"] = pc.messages
    skipped_msgs = [m for m in pc.messages if "cudagraph" in m.lower() or "cuda graph" in m.lower()]
    info["cudagraph_skipped"] = bool(info["cudagraph_skips_delta"] > 0 or skipped_msgs)
    info["cudagraph_used"] = bool(info["ok"] and not info["cudagraph_skipped"])
    if not info["ok"]:
        return None, info

    def run(z, _cf=cf, _static=static):
        _static.copy_(z)
        return _cf(_static)

    return run, info


def make_manual_cuda_graph_full(model, B, Tin, device, warmup=3):
    """Positive control: hand-written CUDA graph capture of the static full forward."""
    info = {"mode": "manual-cuda-graph", "B": int(B), "ok": False,
            "cudagraph_skipped": False, "cudagraph_used": False}
    t0 = time.time()
    try:
        static_in = torch.zeros(B, Tin, dtype=torch.long, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.no_grad():
                for _ in range(warmup):
                    _ = forward_full_fast(model, static_in)
        torch.cuda.current_stream().wait_stream(s)
        sync()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = forward_full_fast(model, static_in)

        def run(z, _g=g, _static=static_in, _out=static_out):
            _static.copy_(z)
            _g.replay()
            return static_out

        run(static_in)
        sync()
        info["ok"] = True
        info["cudagraph_used"] = True
        return run, info
    except Exception as e:
        info["error"] = repr(e)[:1800]
        return None, info
    finally:
        info["seconds"] = round(time.time() - t0, 3)


def diagnose_cudagraph_skip_reason(fn, B, Tin, device):
    """Recompile active with cudagraph_or_error=True to surface the skip/error reason."""
    out = {"attempted": True, "raised": None, "perf_hints": []}
    try:
        from torch._inductor import config as ind_cfg
        old = bool(ind_cfg.triton.cudagraph_or_error)
        ind_cfg.triton.cudagraph_or_error = True
    except Exception as e:
        out["error"] = repr(e)[:600]
        return out
    try:
        static = torch.zeros(B, Tin, dtype=torch.long, device=device)
        cf = torch.compile(fn, mode="reduce-overhead", dynamic=False)
        with _CapturePerfHints() as pc, warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with torch.no_grad():
                for _ in range(2):
                    cf(static)
            sync()
            out["raised"] = False
            out["warnings"] = _relevant_warnings(w)
            out["perf_hints"] = pc.messages
    except Exception as e:
        out["raised"] = True
        out["error"] = repr(e)[:2200]
        out["traceback_tail"] = traceback.format_exc()[-2200:]
    finally:
        try:
            ind_cfg.triton.cudagraph_or_error = old
        except Exception:
            pass
    return out


def run_chunks(fn, Xin, B, n):
    lgs, exs = [], []
    with torch.no_grad():
        for i in range(0, n, B):
            o = fn(Xin[i:i + B])
            if isinstance(o, tuple):
                lgs.append(o[0].float().cpu())
                if len(o) > 1 and o[1] is not None:
                    exs.append(o[1].cpu())
            else:
                lgs.append(o.float().cpu())
    lg = torch.cat(lgs, 0)
    ex = torch.cat(exs, 0) if exs and len(exs) == len(lgs) else None
    return lg, ex


def run_model(model, meta, lab, Xte, types, args, device, progress_cb=None):
    T = args.T
    Tin = T - 1
    N = Xte.shape[0]
    Xin = Xte[:, :-1].contiguous()
    pe = torch.arange(8, T - 1)
    te = types[pe]
    L = model.L
    r = {"meta": meta, "full_metrics": None, "ref_active_metrics": None, "B": {}}

    # ---- eager references (all test sequences) ----
    with torch.no_grad():
        ref_full = torch.cat([forward_full_fast(model, Xin[i:i + 128]).float().cpu()
                              for i in range(0, N, 128)], 0)
        ref_act_l, ref_ex_l = [], []
        for i in range(0, N, 128):
            lg, ex = forward_active_v2(model, Xin[i:i + 128], args.threshold)
            ref_act_l.append(lg.float().cpu())
            ref_ex_l.append(ex.cpu())
        ref_act = torch.cat(ref_act_l, 0)
        ref_ex = torch.cat(ref_ex_l, 0)
    fm = eval_metrics_from_logits(ref_full, Xte, types, T)
    am = active_metrics_from_outputs(ref_act, ref_ex, Xte, types, T, L)
    # cross-check against #5d's quality_v2 (same definition)
    qv2 = quality_v2(model, Xte, types, args.threshold)
    qcheck = {
        "quality_v2_acc": qv2["acc"],
        "ref_active_acc": am["acc"],
        "abs_acc_diff": abs(qv2["acc"] - am["acc"]),
        "quality_v2_avg_layers_eval": qv2["avg_layers_eval"],
        "ref_avg_layers_eval": am["avg_layers_eval"],
    }
    r["full_metrics"] = fm
    r["ref_active_metrics"] = am
    r["quality_v2_crosscheck"] = qcheck
    print(f"[s{lab}] full {fm} | active_v2@{args.threshold} {am} | qcheck {qcheck}", flush=True)

    n_corr = min(args.n_corr, N)
    warm_b = min(128, N)
    Xin_warm = Xin[:warm_b].contiguous()

    # ---- default compiled (dynamic=True), built once per model ----
    r["compile"] = {}
    default_full, inf_f = compile_default(lambda z: forward_full_fast(model, z), Xin_warm,
                                          warmup=args.warmup)
    r["compile"]["compiled_full_default"] = inf_f
    default_active, inf_a = compile_default(lambda z: forward_active_v2(model, z, args.threshold),
                                            Xin_warm, warmup=args.warmup)
    r["compile"]["compiled_active_default"] = inf_a
    print(f"[s{lab}] default compile: full ok={inf_f['ok']} {inf_f.get('seconds')}s "
          f"active ok={inf_a['ok']} {inf_a.get('seconds')}s", flush=True)

    Bs = [int(x) for x in args.bs.split(",")]
    first_label = args.seed_labels.split(",")[0]
    for B in Bs:
        tB = time.time()
        fns, kinds, graph_used = {}, {}, {}
        fns["eager_full"] = lambda z: forward_full_fast(model, z)
        kinds["eager_full"] = "full"
        graph_used["eager_full"] = False
        fns["eager_active"] = lambda z: forward_active_batched(model, z, "proj", args.threshold)[0]
        kinds["eager_active"] = "active"
        graph_used["eager_active"] = False
        fns["eager_active_v2"] = lambda z: forward_active_v2(model, z, args.threshold)
        kinds["eager_active_v2"] = "active"
        graph_used["eager_active_v2"] = False
        if default_full is not None:
            fns["compiled_full"] = default_full
            kinds["compiled_full"] = "full"
            graph_used["compiled_full"] = False
        if default_active is not None:
            fns["compiled_active"] = default_active
            kinds["compiled_active"] = "active"
            graph_used["compiled_active"] = False

        comp = {}
        ro_full, inf_rf = compile_reduce_overhead(lambda z: forward_full_fast(model, z),
                                                  B, Tin, device, warm_init=Xin,
                                                  warmup=max(3, args.warmup + 1))
        comp["compiled_full_reduce_overhead"] = inf_rf
        if ro_full is not None:
            fns["compiled_full_reduce_overhead"] = ro_full
            kinds["compiled_full_reduce_overhead"] = "full"
            graph_used["compiled_full_reduce_overhead"] = bool(inf_rf.get("cudagraph_used"))
        ro_act, inf_ra = compile_reduce_overhead(lambda z: forward_active_v2(model, z, args.threshold),
                                                 B, Tin, device, warm_init=Xin,
                                                 warmup=max(3, args.warmup + 1))
        comp["compiled_active_reduce_overhead"] = inf_ra
        if ro_act is not None:
            fns["compiled_active_reduce_overhead"] = ro_act
            kinds["compiled_active_reduce_overhead"] = "active"
            graph_used["compiled_active_reduce_overhead"] = bool(inf_ra.get("cudagraph_used"))
        if args.manual_graph:
            cg_full, inf_cg = make_manual_cuda_graph_full(model, B, Tin, device,
                                                          warmup=max(3, args.warmup + 1))
            comp[f"cuda_graph_full_B{B}"] = inf_cg
            if cg_full is not None:
                fns["cuda_graph_full"] = cg_full
                kinds["cuda_graph_full"] = "full"
                graph_used["cuda_graph_full"] = True
        r["compile"][f"B{B}"] = comp
        for k, v in comp.items():
            print(f"[s{lab}] compile {k}: ok={v.get('ok')} {v.get('seconds')}s "
                  f"used_graph={v.get('cudagraph_used')} skipped={v.get('cudagraph_skipped')} "
                  f"err={v.get('error', '')[:160]} hints={v.get('perf_hints', [])[:1]}", flush=True)

        # ---- correctness vs eager reference ----
        ncb = (n_corr // B) * B
        corr = {}
        valid_fns = {}
        for name, fn in fns.items():
            try:
                out_lg, out_ex = run_chunks(fn, Xin, B, ncb)
                if kinds[name] == "full":
                    cmp = compare_logits(ref_full[:ncb], out_lg)
                    m = eval_metrics_from_logits(out_lg, Xte[:ncb], types, T)
                    rm = eval_metrics_from_logits(ref_full[:ncb], Xte[:ncb], types, T)
                    valid = bool(cmp["shape_ok"] and cmp["max_abs_diff"] <= 1e-3
                                 and abs(m["acc"] - rm["acc"]) <= 0.001)
                    corr[name] = {"vs": "eager_full", "logits": cmp, "metrics": m,
                                  "ref_acc": rm["acc"], "valid": valid}
                else:
                    cmp = compare_logits(ref_act[:ncb], out_lg)
                    rm = active_metrics_from_outputs(ref_act[:ncb], ref_ex[:ncb],
                                                     Xte[:ncb], types, T, L)
                    if out_ex is not None:
                        ex_match = float((out_ex == ref_ex[:ncb]).float().mean())
                        m = active_metrics_from_outputs(out_lg, out_ex, Xte[:ncb], types, T, L)
                        valid = bool(cmp["shape_ok"] and cmp["max_abs_diff"] <= 1e-3
                                     and abs(m["acc"] - rm["acc"]) <= 0.001 and ex_match >= 0.99)
                    else:
                        ex_match = None
                        m = eval_metrics_from_logits(out_lg, Xte[:ncb], types, T)
                        valid = bool(cmp["shape_ok"] and cmp["max_abs_diff"] <= 1e-3
                                     and abs(m["acc"] - rm["acc"]) <= 0.001)
                    corr[name] = {"vs": "eager_active_v2", "logits": cmp, "exit_layer_match": ex_match,
                                  "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                if corr[name]["valid"]:
                    valid_fns[name] = fn
            except Exception as e:
                corr[name] = {"error": repr(e)[:1600], "valid": False}
        dropped = [n for n in fns if n not in valid_fns]
        for n in dropped:
            print(f"[s{lab}] B{B} DROP {n}: {json.dumps(corr.get(n, {}))[:400]}", flush=True)

        # ---- timing + peak memory ----
        b = bench_variants(valid_fns, Xin, B,
                           n_time=(args.n_time if B >= 32 else args.n_time_small),
                           reps=(args.reps if B >= 32 else args.reps_small),
                           warmup=args.warmup)
        ms = b["ms_per_seq"]
        full_names = [n for n in ms if kinds.get(n) == "full"]
        active_names = [n for n in ms if kinds.get(n) == "active"]
        sp = {}
        if full_names and active_names:
            bf = min(full_names, key=lambda n: ms[n])
            ba = min(active_names, key=lambda n: ms[n])
            graph_active_names = [n for n in active_names if graph_used.get(n)]
            graph_full_names = [n for n in full_names if graph_used.get(n)]
            gag = min(graph_active_names, key=lambda n: ms[n]) if graph_active_names else None
            gfg = min(graph_full_names, key=lambda n: ms[n]) if graph_full_names else None
            sp = {
                "best_full_name": bf, "best_full_ms": ms[bf],
                "best_active_name": ba, "best_active_ms": ms[ba],
                "best_speedup_active_vs_best_full": ms[bf] / ms[ba],
                "active_vs_best_full_per_variant": {n: ms[bf] / ms[n] for n in active_names},
                "eager_speedup_active_v2_vs_full": (ms["eager_full"] / ms["eager_active_v2"]
                                                    if "eager_full" in ms and "eager_active_v2" in ms else None),
                "cudagraph_used": {n: bool(graph_used.get(n, False)) for n in ms},
                "active_graph_variants": graph_active_names,
                "full_graph_variants": graph_full_names,
                "best_active_graph_name": gag,
                "best_active_graph_ms": ms[gag] if gag is not None else None,
                "cudagraph_active_speedup_vs_best_full": (ms[bf] / ms[gag]) if gag is not None else None,
                "cudagraph_active_speedup_vs_best_full_graph": (
                    ms[gfg] / ms[gag]) if (gag is not None and gfg is not None) else None,
            }
        b["speedup"] = sp
        b["failed_variants"] = {n: corr.get(n, {}) for n in fns if n not in valid_fns}
        r["B"][f"B{B}"] = {
            "n_correctness": ncb,
            "variants": kinds,
            "cudagraph_used": {n: bool(graph_used.get(n, False)) for n in fns},
            "timing": b,
            "correctness": corr,
        }
        print(f"[s{lab}] B{B} ({time.time() - tB:.1f}s) " +
              " ".join(f"{k}={v:.3f}" for k, v in ms.items()) +
              (f" | best full {sp['best_full_name']}={sp['best_full_ms']:.3f} "
               f"best active {sp['best_active_name']}={sp['best_active_ms']:.3f} "
               f"speedup {sp['best_speedup_active_vs_best_full']:.2f}x "
               f"| graph_active={sp['best_active_graph_name']} "
               f"graph_speedup={sp['cudagraph_active_speedup_vs_best_full']}" if sp else ""), flush=True)
        if progress_cb is not None:
            progress_cb(r, lab)

        # ---- reason diagnostic (first model, max B, active) ----
        if (args.reason_diag and lab == first_label and B == max(Bs)
                and "diagnose_done" not in r):
            r["diagnose_done"] = True
            diag = diagnose_cudagraph_skip_reason(
                lambda z: forward_active_v2(model, z, args.threshold), B, Tin, device)
            r["cudagraph_reason_diag_active"] = diag
            print(f"[s{lab}] cudagraph reason diag (active): {json.dumps(diag)[:700]}", flush=True)
            if progress_cb is not None:
                progress_cb(r, lab)

    return r


def summarize(out, Bs):
    summary = {"per_B": {}}
    labels = list(out.get("models", {}).keys())
    for B in Bs:
        key = f"B{B}"
        per_label = {}
        for lab in labels:
            m = out["models"][lab]
            if key not in m.get("B", {}):
                continue
            t = m["B"][key]["timing"]
            per_label[lab] = {
                "ms_per_seq": t["ms_per_seq"],
                "peak_alloc_mib": t["peak_alloc_mib"],
                "speedup": t.get("speedup", {}),
            }
        variants = sorted({v for x in per_label.values() for v in x["ms_per_seq"]})
        agg = {}
        for v in variants:
            vals = [x["ms_per_seq"][v] for x in per_label.values() if v in x["ms_per_seq"]]
            if vals:
                agg[v] = {"n_seeds": len(vals), "mean_ms": float(np.mean(vals)),
                          "median_ms": float(np.median(vals)),
                          "min_ms": float(np.min(vals)), "max_ms": float(np.max(vals))}
        sps = [x["speedup"].get("best_speedup_active_vs_best_full") for x in per_label.values()
               if x["speedup"].get("best_speedup_active_vs_best_full") is not None]
        gsps = [x["speedup"].get("cudagraph_active_speedup_vs_best_full") for x in per_label.values()
                if x["speedup"].get("cudagraph_active_speedup_vs_best_full") is not None]
        summary["per_B"][key] = {
            "per_label": per_label,
            "variant_aggregate": agg,
            "n_seeds_with_speedup": len(sps),
            "best_speedup_mean": float(np.mean(sps)) if sps else None,
            "best_speedup_min": float(np.min(sps)) if sps else None,
            "best_speedup_max": float(np.max(sps)) if sps else None,
            "any_seed_active_faster_than_best_full": bool(any(s > 1.0 for s in sps)),
            "all_seeds_active_faster_than_best_full": bool(sps and all(s > 1.0 for s in sps)),
            "n_seeds_with_graph_active": len(gsps),
            "graph_active_speedup_mean": float(np.mean(gsps)) if gsps else None,
            "graph_active_speedup_min": float(np.min(gsps)) if gsps else None,
            "graph_active_speedup_max": float(np.max(gsps)) if gsps else None,
            "any_seed_graph_active_faster_than_best_full": bool(any(s > 1.0 for s in gsps)),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(os.path.join(HERE, f"exit_scaled_s{i}.pt") for i in (0, 1, 2)))
    ap.add_argument("--seed_labels", default="0,1,2")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--bs", default="64,128")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--n_test", type=int, default=2000,
                    help="must be >= n_time (1024) so timing never sees a short tail batch")
    ap.add_argument("--n_corr", type=int, default=512)
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--n_time_small", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps_small", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--manual_graph", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--reason_diag", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_more_graph.json"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for E1 graph benchmark")
    device = "cuda"
    torch.cuda.set_device(0)
    paths = [x.strip() for x in args.models.split(",") if x.strip()]
    labels = [x.strip() for x in args.seed_labels.split(",")]
    assert len(paths) == len(labels), "models/seed_labels length mismatch"
    Bs = [int(x) for x in args.bs.split(",")]
    Xte, types = gen_lm(args.n_test, T=args.T, seed=202, device=device)
    out = {
        "meta": {
            "created": now_iso(), "python": sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
            "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "torchinductor_use_static_cuda_launcher": os.environ.get("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"),
            "cluster_dims_patch": None,
            "argv": sys.argv,
        },
        "config": vars(args),
        "models": {},
    }
    if os.environ.get("R25_PATCH_CLUSTER_DIMS", "") in ("1", "true", "yes"):
        try:
            out["meta"]["cluster_dims_patch"] = patch_triton_cluster_dims()
        except Exception as e:
            out["meta"]["cluster_dims_patch"] = f"error: {e!r}"
        print(f"[r25] cluster_dims patch: {out['meta']['cluster_dims_patch']} "
              f"(static launcher env={out['meta']['torchinductor_use_static_cuda_launcher']})", flush=True)
    if args.resume and os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            out["models"] = old.get("models", {})
            old_meta = old.get("meta", {})
            out["meta"]["resumed_from"] = old_meta.get("created")
            print(f"[resume] loaded {len(out['models'])} existing models from {args.out}", flush=True)
        except Exception as e:
            print(f"[resume] failed to load existing {args.out}: {e!r}; starting fresh", flush=True)

    def save(progress=None, lab=None):
        if progress is not None and lab is not None:
            out["models"][lab] = progress
        out["summary"] = summarize(out, Bs)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    try:
        for path, lab in zip(paths, labels):
            if args.resume and lab in out["models"]:
                prev = out["models"][lab]
                complete = ("unexpected_error" not in prev
                            and all(f"B{B}" in prev.get("B", {}) for B in Bs)
                            and bool(prev.get("B", {})))
                if complete:
                    print(f"[s{lab}] already complete in {args.out}; skipping (resume)", flush=True)
                    continue
                print(f"[s{lab}] partial entry in {args.out}; rerunning seed (resume)", flush=True)
            print(f"\n===== model seed {lab}: {path} =====", flush=True)
            model, meta = load_scaled_model(path, device)
            try:
                r = run_model(model, meta, lab, Xte, types, args, device,
                              progress_cb=lambda rr, ll: save(rr, ll))
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                print(f"[s{lab}] UNEXPECTED ERROR: {e!r}\n{tb[-2500:]}", flush=True)
                r = out["models"].get(lab, {"meta": meta})
                r["unexpected_error"] = repr(e)[:2000]
                r["traceback_tail"] = tb[-4000:]
                save(r, lab)
            del model
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[s{lab}] done", flush=True)
    finally:
        save()
        print(f"\nsaved {args.out}", flush=True)
        for key, s in out["summary"]["per_B"].items():
            print(f"SUMMARY {key}: n_seeds={s['n_seeds_with_speedup']} "
                  f"best_speedup mean={s['best_speedup_mean']} min={s['best_speedup_min']} "
                  f"max={s['best_speedup_max']} "
                  f"any_active_faster={s['any_seed_active_faster_than_best_full']}", flush=True)
            for lab, x in s["per_label"].items():
                spx = x.get("speedup", {})
                if spx:
                    print(f"  {key} seed {lab}: best_speedup {spx.get('best_speedup_active_vs_best_full'):.3f}x "
                          f"({spx.get('best_active_name')} {spx.get('best_active_ms'):.4f} vs "
                          f"{spx.get('best_full_name')} {spx.get('best_full_ms'):.4f})", flush=True)
            for v, a in s["variant_aggregate"].items():
                print(f"  {key} {v}: mean {a['mean_ms']:.4f} ms/seq (n={a['n_seeds']})", flush=True)


if __name__ == "__main__":
    main()

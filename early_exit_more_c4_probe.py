"""#5e C4 (Round 25): try to bypass the reduce-overhead OverflowError.

Previous finding: torch.compile(mode="reduce-overhead", dynamic=False) fails inside
torch/_inductor/runtime/static_cuda_launcher.py:244 (_StaticCudaLauncher._launch_kernel)
with OverflowError('Python int too large to convert to C long') on this Windows setup.
This probe tries env-level workarounds BEFORE importing torch (the env is consulted by
Inductor at import):
  --mode static-off   TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0  (fallback to Triton launcher)
  --mode trees-off    static-off + config.triton.cudagraph_trees=False
  --mode dynamic-true static-off + torch.compile(dynamic=True)
  --mode default      no workaround (reproduce)

For s0 exit_scaled_s0.pt, B=128 (or --B), it attempts reduce-overhead compile/warmup of
full (forward_full_fast) and active (forward_active_v2), checks correctness vs eager on
512 sequences, records cudagraph_used/skips/perf hints, and (if OK) gives quick timing.
Writes a NEW JSON (--out); read-only on existing checkpoints. For timing evidence run
when the GPU is exclusive; otherwise log shows shared/contended context.
"""
import os
import sys

_MODES = ("static-off", "trees-off", "dynamic-true", "static-off-patch", "default")


def _mode_from_argv():
    if "--mode" in sys.argv:
        i = sys.argv.index("--mode")
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return "static-off"


_MODE = _mode_from_argv()
os.environ.setdefault("TRITON_CACHE_DIR", r"C:\triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"C:\triton_cache\inductor")
if _MODE in ("static-off", "trees-off", "dynamic-true", "static-off-patch"):
    os.environ["TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER"] = "0"
else:
    os.environ.pop("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER", None)

import argparse
import json
import time
import traceback
import warnings

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit import gen_lm
from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import (
    now_iso, sync, bench_variants, compare_logits,
    eval_metrics_from_logits, active_metrics_from_outputs,
)
from early_exit_more_graph import (
    load_scaled_model, cg_skips, _CapturePerfHints, _relevant_warnings,
)


def _warm_and_compile(fn, static, mode, args):
    info = {"ok": False, "warnings": [], "perf_hints": [], "cudagraph_skips_delta": None,
            "cudagraph_skipped": None, "cudagraph_used": False}
    sk0 = cg_skips()
    t0 = time.time()
    cf = None
    dynamic = bool(args.dynamic) or (_MODE == "dynamic-true")
    with _CapturePerfHints() as pc, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            cf = torch.compile(fn, mode="reduce-overhead", dynamic=dynamic)
            with torch.no_grad():
                for _ in range(max(3, args.warmup)):
                    cf(static)
            sync()
            info["ok"] = True
        except Exception as e:
            info["error"] = repr(e)[:1800]
            info["traceback_tail"] = traceback.format_exc()[-2500:]
    info["seconds"] = round(time.time() - t0, 3)
    info["dynamic"] = dynamic
    info["cudagraph_skips_delta"] = cg_skips() - sk0
    info["warnings"] = _relevant_warnings(w)
    info["perf_hints"] = pc.messages
    hints = [m for m in pc.messages if "cudagraph" in m.lower() or "cuda graph" in m.lower()]
    info["cudagraph_skipped"] = bool(info["cudagraph_skips_delta"] > 0 or hints)
    info["cudagraph_used"] = bool(info["ok"] and not info["cudagraph_skipped"])
    return (cf if info["ok"] else None), info


def _patch_triton_cluster_dims():
    """Best-effort workaround for torch 2.9.1 + triton-windows 3.9.0:
    CompiledKernel metadata namedtuple lacks cluster_dims; torch's triton_heuristics
    make_launcher accesses it. Add a class attribute (1,1,1) on each metadata class."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=_MODES, default="static-off")
    ap.add_argument("--B", type=int, default=128)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--n_corr", type=int, default=512)
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--dynamic", action="store_true", help="also use dynamic=True for torch.compile")
    ap.add_argument("--model", default=os.path.join(HERE, "exit_scaled_s0.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_more_c4_probe.json"))
    args = ap.parse_args()
    if _MODE != args.mode:
        # env was chosen from raw argv; argparse should agree
        raise SystemExit(f"mode mismatch: env-mode {_MODE} vs parsed {args.mode}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    patch_status = None
    if _MODE == "static-off-patch":
        patch_status = _patch_triton_cluster_dims()
    device = "cuda"
    torch.cuda.set_device(0)
    B, Tin = int(args.B), int(args.T) - 1
    from torch._inductor import config as ind_cfg
    out = {
        "meta": {
            "script": os.path.basename(__file__), "started": now_iso(), "argv": sys.argv,
            "mode": _MODE, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "env": {k: os.environ.get(k) for k in
                    ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                     "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER")},
            "use_static_cuda_launcher": bool(ind_cfg.use_static_cuda_launcher),
            "cudagraph_trees_config": bool(ind_cfg.triton.cudagraph_trees),
            "cluster_dims_patch": patch_status,
        },
        "config": vars(args),
        "variants": {},
        "note": "timing here is single-variant quick probe; for timing evidence use early_exit_more_graph.py under exclusive GPU",
    }

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    if _MODE == "trees-off":
        ind_cfg.triton.cudagraph_trees = False
        out["meta"]["cudagraph_trees_config"] = False
        print("[c4] config.triton.cudagraph_trees=False", flush=True)
    print(f"[c4] mode={_MODE} static_launcher_env={os.environ.get('TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER')} "
          f"use_static_cuda_launcher={out['meta']['use_static_cuda_launcher']} cudagraph_trees={out['meta']['cudagraph_trees_config']}",
          flush=True)
    model, meta = load_scaled_model(args.model, device)
    out["model"] = meta
    Xte, types = gen_lm(args.n_test, T=args.T, seed=202, device=device)
    Xin = Xte[:, :-1].contiguous()
    ncb = (min(args.n_corr, Xin.shape[0]) // B) * B
    static = torch.zeros(B, Tin, dtype=torch.long, device=device)
    with torch.no_grad():
        ref_full = torch.cat([forward_full_fast(model, Xin[i:i + B]).float().cpu()
                              for i in range(0, ncb, B)], 0)
        ref_l, ref_x = [], []
        for i in range(0, ncb, B):
            a, b = forward_active_v2(model, Xin[i:i + B], args.threshold)
            ref_l.append(a.float().cpu()); ref_x.append(b.cpu())
        ref_act, ref_ex = torch.cat(ref_l, 0), torch.cat(ref_x, 0)

    for kind, fn in (("full", lambda z: forward_full_fast(model, z)),
                     ("active", lambda z: forward_active_v2(model, z, args.threshold))):
        rec = {"kind": kind, "B": B, "n_correctness": ncb}
        try:
            cf, cinfo = _warm_and_compile(fn, static, _MODE, args)
            rec["compile"] = cinfo
            print(f"[c4] {_MODE} {kind}: compile ok={cinfo['ok']} {cinfo['seconds']}s "
                  f"cudagraph_used={cinfo['cudagraph_used']} skipped={cinfo['cudagraph_skipped']} "
                  f"err={str(cinfo.get('error', ''))[:200]} hints={cinfo['perf_hints'][:1]}", flush=True)
            if cf is None:
                rec["status"] = "compile_failed"
            else:
                # correctness on ncb sequences using chunks of B through the static buffer
                lgs, exs = [], []
                with torch.no_grad():
                    for i in range(0, ncb, B):
                        static.copy_(Xin[i:i + B])
                        o = cf(static)
                        if isinstance(o, tuple):
                            lgs.append(o[0].float().cpu())
                            if len(o) > 1 and o[1] is not None:
                                exs.append(o[1].cpu())
                        else:
                            lgs.append(o.float().cpu())
                lg = torch.cat(lgs, 0)
                ex = torch.cat(exs, 0) if exs and len(exs) == len(lgs) else None
                if kind == "full":
                    cmp = compare_logits(ref_full, lg)
                    m = eval_metrics_from_logits(lg, Xte[:ncb], types, args.T)
                    rm = eval_metrics_from_logits(ref_full, Xte[:ncb], types, args.T)
                    valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3
                                 and abs(m["acc"] - rm["acc"]) <= 0.001)
                    rec["correctness"] = {"vs": "eager_full", "logits": cmp, "metrics": m,
                                          "ref_acc": rm["acc"], "valid": valid}
                else:
                    cmp = compare_logits(ref_act, lg)
                    em = float((ex == ref_ex).float().mean()) if ex is not None else None
                    m = active_metrics_from_outputs(lg, ex, Xte[:ncb], types, args.T, model.L)
                    rm = active_metrics_from_outputs(ref_act, ref_ex, Xte[:ncb], types, args.T, model.L)
                    valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3
                                 and abs(m["acc"] - rm["acc"]) <= 0.001 and em is not None and em >= 0.99)
                    rec["correctness"] = {"vs": "eager_active_v2", "logits": cmp, "exit_layer_match": em,
                                          "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                rec["status"] = "valid" if valid else "invalid"
                print(f"[c4] {_MODE} {kind}: correctness valid={valid} max|d|={cmp.get('max_abs_diff')} "
                      f"exit_match={rec['correctness'].get('exit_layer_match')} acc={m['acc']:.5f} ref={rm['acc']:.5f}",
                      flush=True)
                if valid:
                    def run(z, _cf=cf, _static=static):
                        _static.copy_(z)
                        return _cf(_static)
                    b = bench_variants({f"compiled_{kind}_reduce_overhead": run}, Xin, B,
                                       n_time=args.n_time, reps=args.reps, warmup=2)
                    rec["timing"] = b
                    print(f"[c4] {_MODE} {kind}: ms/seq={b['ms_per_seq']} peak_alloc_mib={b['peak_alloc_mib']} "
                          f"errors={b.get('errors')}", flush=True)
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = repr(e)[:1800]
            rec["traceback_tail"] = traceback.format_exc()[-2500:]
            print(f"[c4] {_MODE} {kind}: ERROR {e!r}", flush=True)
        out["variants"][kind] = rec
        save()
    sts = [v.get("status") for v in out["variants"].values()]
    out["status"] = ("valid" if sts and all(s == "valid" for s in sts)
                     else "compile_failed" if any(s == "compile_failed" for s in sts)
                     else "invalid" if any(s == "invalid" for s in sts) else "error")
    out["meta"]["finished"] = now_iso()
    save()
    print(f"[c4] mode={_MODE} status={out['status']} saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Short EXCLUSIVE wall-clock bench for harder2 task hard3_50 (3 seeds: s0,s1,s2).

Prepared for Lead's exclusive short window (used<=1.5GB and no python processes, or Lead notice).
Reads early_exit_seqlvl_harder2.json evals (taus/ckpts); for each seed times at per-seed
val-selected tau*:
  eager_full, compiled_full (default torch.compile dynamic=True, if valid),
  eager_active_v2@.5 (token reference), compiled_active_v2 (if valid),
  eager_seqlvl, compiled_seqlvl (if valid)
B=1 (n=128, reps_small=3), B=32/128 (n=1024, reps=5), warmup=2, interleaved median
(bench_variants); correctness gates same as 5-06 (logits max|d|<=1e-3, argmax>=.999,
exit-layer match>=.99 for active/seqlvl, acc diff<=.001). Results:
early_exit_seqlvl_harder2_bench.json / .log, integrated into early_exit_seqlvl_harder2.md.
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import now_iso, bench_variants, compare_logits, eval_metrics_from_logits, active_metrics_from_outputs
from early_exit_seqlvl import load_scaled, forward_seqlvl
from early_exit_seqlvl_more import PRIMARY
from early_exit_seqlvl_harder2 import gen_task

TASK = "hard3_50"
T = 64


def run_chunks(fn, Xin, n, B=128):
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


def bench_seed(seed, args, device):
    base = json.load(open(args.eval_json, encoding="utf-8"))
    evs = base["harder2"].get("evals") or {"s0": base["harder2"]["eval"]}
    ev = evs[f"s{seed}"]
    tau = float(ev["tau_star"]); ckpt = ev["ckpt"]
    model, meta = load_scaled(ckpt, device)
    Xtest, types_test = gen_task(args.n_test, T=T, task=TASK, seed=202, device=str(device))
    Xin = Xtest[:, :-1].contiguous(); N = Xtest.shape[0]
    r = {"seed": seed, "task": TASK, "ckpt": ckpt, "tau": tau, "criterion": PRIMARY,
         "expected": {"avgL": ev["test_seq"]["avgL"], "seq_acc": ev["test_seq"]["acc"],
                      "seq_loss_pp": ev["test_seq"]["quality_loss_pp"],
                      "full_acc": ev["full"]["acc"], "full_hard": ev["full"]["hard"],
                      "layer0_hard": ev["layer0_hard"]}}
    fns = {"eager_full": lambda z: forward_full_fast(model, z),
           "eager_active_v2": lambda z: forward_active_v2(model, z, 0.5),
           "eager_seqlvl": lambda z: forward_seqlvl(model, z, tau, PRIMARY)}
    kinds = {"eager_full": "full", "eager_active_v2": "token", "eager_seqlvl": "seqlvl"}
    compile_info = {}
    if args.compile and N >= 128:
        warm = Xin[:128].contiguous(); ncb = min(256, (N // 128) * 128)
        ref_full, _ = run_chunks(fns["eager_full"], Xin, ncb)
        ref_act, ref_act_ex = run_chunks(fns["eager_active_v2"], Xin, ncb)
        ref_seq, ref_seq_ex = run_chunks(fns["eager_seqlvl"], Xin, ncb)
        specs = [("compiled_full", "full", fns["eager_full"]),
                 ("compiled_active_v2", "token", fns["eager_active_v2"]),
                 ("compiled_seqlvl", "seqlvl", fns["eager_seqlvl"])]
        for name, kind, fn in specs:
            info = {"ok": False, "seconds": None, "error": None}
            t0 = time.time(); cf = None
            try:
                cf = torch.compile(fn, dynamic=True)
                with torch.no_grad():
                    for _ in range(2):
                        cf(warm)
                torch.cuda.synchronize(); info["ok"] = True
            except Exception as e:
                info["error"] = repr(e)[:1500]
            info["seconds"] = round(time.time() - t0, 3)
            if cf is not None and info["ok"]:
                try:
                    lg, ex = run_chunks(cf, Xin, ncb)
                    if kind == "full":
                        cmp = compare_logits(ref_full, lg)
                        m = eval_metrics_from_logits(lg, Xtest[:ncb], types_test, T)
                        rm = eval_metrics_from_logits(ref_full, Xtest[:ncb], types_test, T)
                        valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3 and cmp.get("argmax_match_frac", 0) >= 0.999 and abs(m["acc"] - rm["acc"]) <= 0.001)
                        corr = {"vs": "eager_full", "logits": cmp, "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                    elif kind == "token":
                        cmp = compare_logits(ref_act, lg); em = float((ex == ref_act_ex).float().mean())
                        m = active_metrics_from_outputs(lg, ex, Xtest[:ncb], types_test, T, model.L)
                        rm = active_metrics_from_outputs(ref_act, ref_act_ex, Xtest[:ncb], types_test, T, model.L)
                        valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3 and cmp.get("argmax_match_frac", 0) >= 0.999 and em >= 0.99 and abs(m["acc"] - rm["acc"]) <= 0.001)
                        corr = {"vs": "eager_active_v2", "logits": cmp, "exit_layer_match": em, "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                    else:
                        cmp = compare_logits(ref_seq, lg); em = float((ex == ref_seq_ex).float().mean())
                        m = eval_metrics_from_logits(lg, Xtest[:ncb], types_test, T)
                        rm = eval_metrics_from_logits(ref_seq, Xtest[:ncb], types_test, T)
                        valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3 and cmp.get("argmax_match_frac", 0) >= 0.999 and em >= 0.99 and abs(m["acc"] - rm["acc"]) <= 0.001)
                        corr = {"vs": "eager_seqlvl", "logits": cmp, "exit_layer_match": em, "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                    info["correctness"] = corr
                    if valid:
                        fns[name] = cf; kinds[name] = kind
                    else:
                        print(f"[harder2-bench s{seed}] DROP {name}: gate failed {json.dumps(corr)[:300]}", flush=True)
                except Exception as e:
                    info["correctness"] = {"error": repr(e)[:1200], "valid": False}
                    print(f"[harder2-bench s{seed}] DROP {name}: runtime error {e!r}", flush=True)
            compile_info[name] = info
            print(f"[harder2-bench s{seed}] compile {name}: ok={info['ok']} {info['seconds']}s valid={info.get('correctness', {}).get('valid')} err={str(info.get('error'))[:140]}", flush=True)
    r["compile"] = compile_info
    Bs = [int(x) for x in args.bench_batches.split(",")]
    r["B"] = {}
    for B in Bs:
        n_time = args.n_time if B >= 32 else args.n_time_small
        reps = args.reps if B >= 32 else args.reps_small
        b = bench_variants(fns, Xin, B, n_time=n_time, reps=reps, warmup=args.warmup)
        ms = b["ms_per_seq"]
        full_names = [n for n in ms if kinds[n] == "full"]; seq_names = [n for n in ms if kinds[n] == "seqlvl"]; tok_names = [n for n in ms if kinds[n] == "token"]
        sp = {}
        if full_names:
            bf = min(full_names, key=lambda n: ms[n]); sp.update({"best_full_name": bf, "best_full_ms": ms[bf]})
            if seq_names:
                bs = min(seq_names, key=lambda n: ms[n]); sp.update({"best_seqlvl_name": bs, "best_seqlvl_ms": ms[bs], "seqlvl_speedup_vs_best_full": ms[bf] / ms[bs]})
            if tok_names:
                bt = min(tok_names, key=lambda n: ms[n]); sp.update({"best_token_name": bt, "best_token_ms": ms[bt], "token_speedup_vs_best_full": ms[bf] / ms[bt]})
            if "eager_full" in ms and "eager_seqlvl" in ms:
                sp["eager_speedup_full_over_seqlvl"] = ms["eager_full"] / ms["eager_seqlvl"]
            for fn in ("eager_full", "compiled_full"):
                if fn in ms and "eager_seqlvl" in ms:
                    sp[f"eager_seqlvl_speedup_vs_{fn}"] = ms[fn] / ms["eager_seqlvl"]
        b["speedups"] = sp
        r["B"][f"B{B}"] = {"timing": b, "variants": {n: kinds[n] for n in ms}}
        print(f"[harder2-bench s{seed}] B{B} " + " ".join(f"{k}={v:.4f}" for k, v in ms.items()) + (" | " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in sp.items()) if sp else ""), flush=True)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return r


def summarize(seeds_data, Bs):
    per_B = {}
    for B in Bs:
        key = f"B{B}"
        rows = {}
        variants = set()
        for s, r in seeds_data.items():
            if key not in r.get("B", {}):
                continue
            t = r["B"][key]["timing"]
            rows[s] = {"ms_per_seq": t["ms_per_seq"], "speedups": t.get("speedups", {}),
                       "peak_alloc_mib": t.get("peak_alloc_mib", {})}
            variants.update(t["ms_per_seq"].keys())
        if not rows:
            continue
        vmean = {v: float(np.mean([rows[s]["ms_per_seq"][v] for s in rows if v in rows[s]["ms_per_seq"]])) for v in sorted(variants)}
        ssv = [rows[s]["speedups"].get("seqlvl_speedup_vs_best_full") for s in rows if rows[s]["speedups"].get("seqlvl_speedup_vs_best_full") is not None]
        tkv = [rows[s]["speedups"].get("token_speedup_vs_best_full") for s in rows if rows[s]["speedups"].get("token_speedup_vs_best_full") is not None]
        per_B[key] = {
            "per_seed": rows, "variant_mean_ms": vmean, "n_seeds": len(rows),
            "seqlvl_speedup_vs_best_full_mean": float(np.mean(ssv)) if ssv else None,
            "seqlvl_speedup_vs_best_full_min": float(np.min(ssv)) if ssv else None,
            "seqlvl_speedup_vs_best_full_max": float(np.max(ssv)) if ssv else None,
            "all_seeds_seqlvl_faster_than_best_full": bool(ssv and all(x > 1.0 for x in ssv)),
            "any_seed_seqlvl_faster_than_best_full": bool(any(x > 1.0 for x in ssv)),
            "token_speedup_vs_best_full_mean": float(np.mean(tkv)) if tkv else None,
            "token_speedup_vs_best_full_min": float(np.min(tkv)) if tkv else None,
            "token_speedup_vs_best_full_max": float(np.max(tkv)) if tkv else None,
            "token_all_seeds_faster_than_best_full": bool(tkv and all(x > 1.0 for x in tkv)),
        }
    return per_B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_json", default=os.path.join(HERE, "early_exit_seqlvl_harder2.json"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--bench_batches", default="1,32,128")
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--n_time_small", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps_small", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exclusive_slot", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_seqlvl_harder2_bench.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    out = {"meta": {"script": os.path.basename(__file__), "time": now_iso(), "argv": sys.argv,
                    "task": TASK, "criterion": PRIMARY, "exclusive_slot": bool(args.exclusive_slot),
                    "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                    "torch": torch.__version__,
                    "note": "EXCLUSIVE wall-clock bench; B=1 n=128 reps=3, B=32/128 n=1024 reps=5, warmup=2; compiled=default dynamic=True, correctness-gated; ms/seq = median of reps. Only valid if run in an exclusive GPU slot."},
           "config": {k: v for k, v in vars(args).items() if k not in ("out", "eval_json")}, "seeds": {}}
    if device.type == "cuda":
        print(f"[harder2-bench] device={torch.cuda.get_device_name(0)} alloc_before={torch.cuda.memory_allocated()/2**20:.0f}MiB time={now_iso()}", flush=True)
    for seed in seeds:
        print(f"\n===== harder2 bench seed s{seed} (task {TASK}) =====", flush=True)
        r = bench_seed(seed, args, device)
        out["seeds"][f"s{seed}"] = r
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    out["summary"] = {"per_B": summarize(out["seeds"], [int(x) for x in args.bench_batches.split(",")])}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print("\n[harder2-bench] SUMMARY:")
    for B, s in out["summary"]["per_B"].items():
        print(f"  {B}: n={s['n_seeds']} seqlvl speedup mean={s['seqlvl_speedup_vs_best_full_mean']} min={s['seqlvl_speedup_vs_best_full_min']} max={s['seqlvl_speedup_vs_best_full_max']} all>1={s['all_seeds_seqlvl_faster_than_best_full']} | token mean={s['token_speedup_vs_best_full_mean']} | means={ {k: round(v, 4) for k, v in s['variant_mean_ms'].items()} }", flush=True)
        for sd, row in s["per_seed"].items():
            print(f"    {sd}: full={row['speedups'].get('best_full_name')} {row['speedups'].get('best_full_ms'):.4f} | seq={row['speedups'].get('best_seqlvl_name')} {row['speedups'].get('best_seqlvl_ms'):.4f} | speedup={row['speedups'].get('seqlvl_speedup_vs_best_full'):.3f}x | token speedup={row['speedups'].get('token_speedup_vs_best_full'):.3f}x", flush=True)
    print(f"[harder2-bench] saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

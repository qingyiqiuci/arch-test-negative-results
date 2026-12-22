"""#8 extension: torch.compile + inference peak-memory benchmark for loop-vs-depth.

Fills the explicit gaps in loop_vs_depth.md: no torch.compile / fused benchmark and no
inference peak-memory measurement. Uses random-initialised models of the exact D=6/D=8
architectures (timing and memory do not depend on learned weights; accuracy comes from
the trained runs in loop_vs_depth*.json). Interleaved rounds; median reported.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from loop_vs_depth import PointerModel, build_data, DEV


def make_model(D, variant, seed=0):
    torch.manual_seed(seed)
    m = PointerModel(p=8, seq_len=18, D=D, variant=variant, d=128, n_heads=4, d_ff=256,
                     n_experts=4, step_mode="learned").to(DEV)
    return m.eval()


def mean_peak_mb(model, idx):
    """Total allocated + peak delta for one forward (model+input already resident)."""
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated() / 1e6
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(idx)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e6
    return {"base_mb": base, "peak_mb": peak, "delta_mb": peak - base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="6,8")
    ap.add_argument("--variants", default="deep,loop_mid,loop_all")
    ap.add_argument("--batches", default="128,512")
    ap.add_argument("--n_time", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--out", default=str(HERE / "lvd_compile_mem.json"))
    args = ap.parse_args()
    out = {"config": vars(args), "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
    for D in [int(x) for x in args.depths.split(",")]:
        variants = args.variants.split(",")
        (_, _), (Xte, Yte) = build_data(D=D, seed=0, n_rows=40000, n_test=2048)
        Xte = Xte.to(DEV); Yte = Yte.to(DEV)
        models = {v: make_model(D, v) for v in variants}
        # compile each model; record failures
        compiled = {}; compile_info = {}
        for v, m in models.items():
            t0 = time.time()
            try:
                cm = torch.compile(m, dynamic=True)
                with torch.no_grad(): cm(Xte[:128])
                if torch.cuda.is_available(): torch.cuda.synchronize()
                compiled[v] = cm; compile_info[v] = {"ok": True, "seconds": time.time() - t0}
            except Exception as e:
                compile_info[v] = {"ok": False, "seconds": time.time() - t0, "error": repr(e)[:500]}
                print(f"[D{D} {v}] compile failed: {e!r}", flush=True)
        # correctness of compiled outputs (first batch)
        diff = {}
        with torch.no_grad():
            for v, m in models.items():
                if v not in compiled: continue
                ref = m(Xte[:128])[0]; got = compiled[v](Xte[:128])[0]
                if torch.cuda.is_available(): torch.cuda.synchronize()
                diff[v] = float((ref - got).abs().max().item())
        res = {"params": {v: sum(p.numel() for p in m.parameters()) for v, m in models.items()},
               "compile": compile_info, "max_abs_logit_diff": diff, "timing": {}, "memory": {}}
        # warmup
        for v, m in models.items():
            with torch.no_grad():
                for _ in range(5): m(Xte[:128])
                if v in compiled:
                    for _ in range(5): compiled[v](Xte[:128])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        for B in [int(x) for x in args.batches.split(",")]:
            n = max(B * 4, args.n_time); n = (n // B) * B
            idx = Xte[:n]
            methods = {f"eager_{v}": models[v] for v in variants}
            methods.update({f"compiled_{v}": compiled[v] for v in variants if v in compiled})
            ts = {k: [] for k in methods}
            for rnd in range(args.rounds):
                order = list(methods) if rnd % 2 == 0 else list(methods)[::-1]
                for k in order:
                    f = methods[k]
                    with torch.no_grad():
                        for _ in range(3): f(idx[:B])
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for i in range(0, n, B): f(idx[i:i + B])
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                    ts[k].append((time.perf_counter() - t0) * 1000.0 / n)
            res["timing"][f"B{B}"] = {k: {"median_ms_per_seq": float(np.median(v)), "rounds": v} for k, v in ts.items()}
            print(f"[D{D} B{B}] " + " ".join(f"{k}={np.median(v):.4f}" for k, v in ts.items()), flush=True)
        # inference peak memory, B=128
        for v, m in models.items():
            res["memory"][f"eager_{v}"] = mean_peak_mb(m, Xte[:128])
            if v in compiled:
                res["memory"][f"compiled_{v}"] = mean_peak_mb(compiled[v], Xte[:128])
        out["results"][f"D{D}"] = res
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        del models, compiled
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    print("saved", args.out)


if __name__ == "__main__":
    main()

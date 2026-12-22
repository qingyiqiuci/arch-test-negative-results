"""#8: clean per-variant inference peak GPU memory for loop-vs-depth (D=6/8).

The earlier loop_vs_depth_ext_bench.py measured memory while all three variant models
were resident in one process, so the absolute base/peak included all models. This
script isolates one fresh model per measurement: model + input only, then one forward.
Random-initialised models of the exact trained architectures; memory is shape-only.
"""
import argparse, gc, json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from loop_vs_depth import PointerModel, build_data, DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="6,8")
    ap.add_argument("--variants", default="deep,loop_mid,loop_all")
    ap.add_argument("--batches", default="1,32,128")
    ap.add_argument("--out", default=str(HERE / "lvd_infer_memory.json"))
    args = ap.parse_args()
    out = {"config": vars(args), "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
    for D in [int(x) for x in args.depths.split(",")]:
        (_, _), (Xte, Yte) = build_data(D=D, seed=0, n_rows=40000, n_test=2048)
        Xte = Xte.to(DEV); Yte = Yte.to(DEV)
        for v in args.variants.split(","):
            for B in [int(x) for x in args.batches.split(",")]:
                gc.collect(); torch.cuda.empty_cache()
                torch.manual_seed(0)
                m = PointerModel(p=8, seq_len=18, D=D, variant=v, d=128, n_heads=4, d_ff=256,
                                 n_experts=4, step_mode="learned").to(DEV).eval()
                idx = Xte[:B].to(DEV)
                torch.cuda.synchronize(); torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated() / 1e6
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    m(idx)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() / 1e6
                reserved = torch.cuda.max_memory_reserved() / 1e6
                key = f"D{D}_{v}_B{B}"
                out["results"][key] = {"D": D, "variant": v, "B": B,
                                       "params": sum(p.numel() for p in m.parameters()),
                                       "param_mb": sum(p.numel() for p in m.parameters()) * 4 / 1e6,
                                       "base_mb": float(base), "peak_mb": float(peak),
                                       "activation_delta_mb": float(peak - base),
                                       "peak_reserved_mb": float(reserved)}
                print(f"D{D} {v:9s} B{B:<3d}: params {out['results'][key]['params']/1e6:.3f}M "
                      f"base {base:.2f} MB peak {peak:.2f} MB delta {peak-base:.2f} MB reserved {reserved:.2f} MB", flush=True)
                del m, idx
                gc.collect(); torch.cuda.empty_cache()
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

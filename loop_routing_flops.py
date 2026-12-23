"""2-04 small supplement: FLOPs / params / CPU-wall cost of routing configs (no training).

Uses saved checkpoints only, CPU-only (set CUDA_VISIBLE_DEVICES="" externally).  For each
routing config it reports total FLOPs per sequence (FlopCounterMode), parameters, and an
analytic expert-FFN share.  Note: TopKMoE in loop_routing.py computes ALL E experts
(`ys = torch.stack([e(xf) for e in experts])`) and then weights/masks the selected topk, so
top-1 and top-2 have the SAME FLOPs for fixed E; cost scales with E, not topk.

Run:  $env:CUDA_VISIBLE_DEVICES=''; python loop_routing_flops.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import loop_routing as LR
from torch.utils.flop_counter import FlopCounterMode

torch.manual_seed(0)
P, SEQ, KMAX, D, DFF = 11, 5, 10, 192, 256
B = 32

# name -> (path, kind)
CFG = [
    ("base_e4_top2", "loop_routing_more_ckpt_s0.pt", "more"),
    ("top1_e4", "loop_routing_sens_ckpt/routing_sens_ckpt_top1_e4_s0.pt", "sens"),
    ("e2_top1", "loop_routing_sens_ckpt/routing_sens_ckpt_e2_top1_s0.pt", "sens"),
    ("e2_top2", "loop_routing_sens_ckpt/routing_sens_ckpt_e2_top2_s0.pt", "sens"),
    ("e8_top2", "loop_routing_sens_ckpt/routing_sens_ckpt_e8_top2_s0.pt", "sens"),
    ("aux0_e4", "loop_routing_sens_ckpt/routing_sens_ckpt_aux0_e4_s0.pt", "sens"),
    ("aux10_e4", "loop_routing_sens_ckpt/routing_sens_ckpt_aux10_e4_s0.pt", "sens"),
]


def build(path, kind):
    ck = torch.load(os.path.join(HERE, path), map_location="cpu", weights_only=False)
    if kind == "more":
        mk = ck["model_kwargs"]
        m = LR.LoopModel(p=mk["p"], seq_len=5, Kmax=mk["kmax"], d=mk["d"], n_heads=mk["n_heads"],
                         d_ff=mk["d_ff"], n_experts=mk["experts"], topk=mk["topk"])
        meta = {"experts": mk["experts"], "topk": mk["topk"], "aux_w": 0.02}
    else:
        mt = ck["meta"]
        m = LR.LoopModel(p=mt["p"], seq_len=5, Kmax=mt["kmax"], d=mt["d"], n_heads=mt["n_heads"],
                         d_ff=mt["d_ff"], n_experts=mt["experts"], topk=mt["topk"])
        meta = {"experts": mt["experts"], "topk": mt["topk"], "aux_w": mt["aux_w"]}
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, meta


def main():
    X = torch.randint(0, P + 1, (B, SEQ))
    out = {}
    for name, path, kind in CFG:
        if not os.path.exists(os.path.join(HERE, path)):
            print("SKIP (no ckpt):", name)
            continue
        m, meta = build(path, kind)
        n_params = sum(q.numel() for q in m.parameters())
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                m(X)
        flops = float(fc.get_total_flops()) / B
        # CPU wall (relative only; machine also runs other CPU jobs): median of 7 calls at B=128
        Xw = torch.randint(0, P + 1, (128, SEQ))
        with torch.no_grad():
            m(Xw)
            ts = []
            for _ in range(7):
                t0 = time.perf_counter(); m(Xw); ts.append((time.perf_counter() - t0) * 1000.0)
        E = meta["experts"]
        # analytic expert FFN FLOPs: Expert(d,d_ff) = Linear(d,d_ff)+Linear(d_ff,d); per token per expert:
        # 2*d*d_ff + d_ff + 2*d_ff*d + d
        expert_tok = 2 * D * DFF + DFF + 2 * DFF * D + D
        expert_seq = expert_tok * E * SEQ * KMAX
        out[name] = {"experts": E, "topk": meta["topk"], "aux_w": meta["aux_w"], "n_params": n_params,
                     "flops_per_seq": flops, "flops_per_seq_M": flops / 1e6,
                     "expert_ffn_flops_per_seq_analytic": float(expert_seq),
                     "expert_ffn_share": float(expert_seq / flops) if flops > 0 else None,
                     "cpu_wall_ms_batch128_median": float(np.median(ts)),
                     "cpu_wall_ms_batch128_min": float(np.min(ts))}
        print(f"{name:12s} E={E} topk={meta['topk']} params={n_params} FLOPs/seq={flops/1e6:.2f}M "
              f"(expert FFN analytic {expert_seq/1e6:.2f}M = {100*expert_seq/flops:.0f}%) "
              f"cpu_wall(B128)={np.median(ts):.0f}ms")
    base = out.get("base_e4_top2", {}).get("flops_per_seq")
    for k, v in out.items():
        v["flops_ratio_vs_base_e4_top2"] = float(v["flops_per_seq"] / base) if base else None
        v["params_ratio_vs_base_e4_top2"] = float(v["n_params"] / out["base_e4_top2"]["n_params"]) if base else None
    json.dump({"note": "CPU-only FlopCounterMode on saved routing checkpoints; batch32 for FLOPs; "
                       "TopKMoE computes all E experts so top1/top2 have identical FLOPs; wall is CPU relative only.",
               "configs": out}, open(os.path.join(HERE, "loop_routing_flops.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("saved loop_routing_flops.json")


if __name__ == "__main__":
    main()

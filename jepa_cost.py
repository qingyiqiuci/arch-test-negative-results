"""Experiment #6c (cost): measured FLOPs + wall-clock for the compression front-ends.

For c=1 none / learned c=6,c=9 / perceiver c=6,c=9 / perceiver2 c=6,c=9:
  * FlopCounterMode (forward, eval, no_grad): front-end-only FLOPs, backbone+head
    FLOPs, end-to-end FLOPs per sequence (B=16 for the count; FLOPs scale linearly).
  * Interleaved CUDA-event timing AND time.perf_counter wall timing for
    end-to-end and front-end-only forward, B in {1, 32, 128}; 7 rounds with a
    shuffled variant order each round; median ms/seq reported (plus all rounds).
  * Parameter counts, inference peak CUDA memory at B=128.
  * Training step FLOPs (forward+backward, FlopCounterMode) for the supervised
    step and for the JEPA-v2 pretraining step (perceiver2 c6/c9); these numbers
    are what jepa_v2.py uses to build the FLOP-matched supervised control.

Weights: seed-0 checkpoint from jepa_v2.py when present, otherwise a fixed
seed-0 random initialisation (FLOPs are weight-independent; timing of these
dense eval-mode models is effectively weight-independent too). Only one seed
is timed; the 3-seed accuracy evidence is in jepa_v2.py. No AGI claims.
"""
import argparse, gc, json, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from compression import DEV
from jepa_v2 import (L, Tee, make_model, encode_latents, apply_backbone,
                     compressor_parameters, set_seed, get_data,
                     measure_train_flops)

VARIANTS = [
    ("none", 1),
    ("learned", 6),
    ("learned", 9),
    ("perceiver", 6),
    ("perceiver", 9),
    ("perceiver2", 6),
    ("perceiver2", 9),
]


def base_cfg():
    return dict(d=128, n_layers=4, n_heads=4, d_ff=256, d_ff_p=256, n_train=30000,
                n_test=3000, bs=128, lr=1.2e-3, pre_lr=1.2e-3, lr_min=1e-4,
                wd=0.01, ema=0.99, mask_mode="span", n_blocks=2, block_min=2,
                block_max=4, bank_size=512, mask_seed=0, pred_depth=2, pred_dff=256)


def build_variant(mode, c, cfg, ckpt_dir):
    set_seed(0)
    m = make_model(mode, c, cfg)
    src = "random_init_seed0"
    # only hop2 (2-hop) checkpoints: timing/FLOPs are weight-independent, but
    # keeping the same task keeps the "trained seed-0 checkpoint" claim clean.
    for part, task in (("perceiver", "hop2"), ("jepa", "hop2")):
        for cond in ("sup_long", "jepa_ft", "sup_matched", "sup_short"):
            p = os.path.join(ckpt_dir, f"jepa_v2_ckpt_{part}_{task}_{mode}_c{c}_{cond}_s0.pt")
            if os.path.exists(p):
                sd = torch.load(p, map_location=DEV, weights_only=False)["state_dict"]
                m.load_state_dict(sd)
                src = os.path.basename(p)
                break
        if src != "random_init_seed0":
            break
    m.eval()
    return m, src


def count_flops(model, x):
    """Returns front / backbone / e2e / direct-e2e matmul+SDPA FLOPs for batch x."""
    model.eval()
    with torch.no_grad():
        z = encode_latents(model, x)
    # NB: FlopCounterMode's ModuleTracker registers multi-grad hooks for
    # nn.MultiheadAttention, which asserts when run under torch.no_grad();
    # so the counted forward runs with grad enabled (no backward is taken).
    with FlopCounterMode(display=False) as fc:
        z = encode_latents(model, x)
    front = int(fc.get_total_flops())
    with FlopCounterMode(display=False) as fc:
        _ = apply_backbone(model, z)
    back = int(fc.get_total_flops())
    with FlopCounterMode(display=False) as fc:
        _ = model(x)
    direct = int(fc.get_total_flops())
    return {"frontend_flops": front, "backbone_flops": back,
            "e2e_flops": front + back, "e2e_direct_flops": direct}


def _time_call(fn, xb, n_rep, warmup=5):
    for _ in range(warmup):
        fn(xb)
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    e0.record()
    for _ in range(n_rep):
        fn(xb)
    e1.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cuda_ms = e0.elapsed_time(e1)
    return cuda_ms, wall_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--batch_sizes", default="1,32,128")
    ap.add_argument("--reps", default="100,30,10")
    ap.add_argument("--ckpt_dir", default=HERE)
    ap.add_argument("--out", default=os.path.join(HERE, "jepa_cost.json"))
    ap.add_argument("--log", default=os.path.join(HERE, "jepa_cost.log"))
    ap.add_argument("--tag", default="jepa_cost")
    args = ap.parse_args()
    if args.smoke:
        args.rounds = 2
        args.reps = "3,3,3"
        args.out = os.path.join(HERE, "jepa_cost_smoke.json")
        args.log = os.path.join(HERE, "jepa_cost_smoke.log")
        args.tag = "jepa_cost_smoke"
    log = Tee(args.log)
    cfg = base_cfg()
    log(f"\n===== jepa_cost.py start {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"smoke={args.smoke} torch={torch.__version__} dev={DEV} =====")
    log(f"gpu: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    Bs = [int(x) for x in args.batch_sizes.split(",")]
    reps = [int(x) for x in args.reps.split(",")]
    assert len(Bs) == len(reps)
    Xte, _ = get_data(cfg, "test", "hop2")
    rng = random.Random(1234)
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag,
           "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "rounds": args.rounds, "batch_sizes": Bs, "reps": reps,
           "note": ("FLOPs = FlopCounterMode forward matmul/addmm/bmm/SDPA counts only; "
                    "elementwise, LayerNorm, softmax, embedding lookup and CE are not counted. "
                    "Timing: eval + no_grad, CUDA events around a loop of n_rep forwards; "
                    "median over interleaved rounds; weights = seed-0 checkpoint if present."),
           "variants": {}}
    models = {}
    for mode, c in VARIANTS:
        key = f"{mode}_c{c}"
        m, src = build_variant(mode, c, cfg, args.ckpt_dir)
        models[key] = m
        total = sum(p.numel() for p in m.parameters())
        front = sum(p.numel() for p in compressor_parameters(m))
        fl = count_flops(m, Xte[:16])
        per = {k: v / 16.0 for k, v in fl.items()}
        out["variants"][key] = {"mode": mode, "c": c, "M": L // c, "weights": src,
                                "params": total, "frontend_params": front,
                                "backbone_params": total - front,
                                "flops_per_seq": per,
                                "flops_raw_b16": fl,
                                "timing": {}, "train_flops": {}}
        log(f"[flops] {key}: params {total} (front {front}) front {per['frontend_flops']/1e6:.3f}M "
            f"backbone {per['backbone_flops']/1e6:.3f}M e2e {per['e2e_flops']/1e6:.3f}M "
            f"direct {per['e2e_direct_flops']/1e6:.3f}M")

    # ---- interleaved timing ----
    keys = list(models.keys())
    for B, n_rep in zip(Bs, reps):
        xb = Xte[:B].contiguous()
        acc = {k: {"e2e_cuda": [], "e2e_wall": [], "front_cuda": [], "front_wall": []} for k in keys}
        with torch.no_grad():
            for rnd in range(args.rounds):
                order = keys[:]
                rng.shuffle(order)
                for k in order:
                    m = models[k]
                    ec, ew = _time_call(lambda x, m=m: m(x), xb, n_rep)
                    fc_, fw = _time_call(lambda x, m=m: encode_latents(m, x), xb, n_rep)
                    acc[k]["e2e_cuda"].append(ec / n_rep / B)
                    acc[k]["e2e_wall"].append(ew / n_rep / B)
                    acc[k]["front_cuda"].append(fc_ / n_rep / B)
                    acc[k]["front_wall"].append(fw / n_rep / B)
        for k in keys:
            d = acc[k]
            out["variants"][k]["timing"][f"B{B}"] = {
                "e2e_cuda_ms_per_seq_median": float(np.median(d["e2e_cuda"])),
                "e2e_wall_ms_per_seq_median": float(np.median(d["e2e_wall"])),
                "front_cuda_ms_per_seq_median": float(np.median(d["front_cuda"])),
                "front_wall_ms_per_seq_median": float(np.median(d["front_wall"])),
                "e2e_cuda_all": d["e2e_cuda"], "e2e_wall_all": d["e2e_wall"],
                "front_cuda_all": d["front_cuda"], "front_wall_all": d["front_wall"]}
            log(f"[time B{B}] {k}: e2e {np.median(d['e2e_cuda']):.4f} ms/seq (cuda) "
                f"{np.median(d['e2e_wall']):.4f} (wall) | front {np.median(d['front_cuda']):.4f} "
                f"(cuda) {np.median(d['front_wall']):.4f} (wall)")

    # ---- inference peak memory at B=128 ----
    xb = Xte[:128].contiguous()
    for k in keys:
        m = models[k]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = m(xb)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        out["variants"][k]["infer_peak_mem_mb_b128"] = float(peak)
        log(f"[mem] {k}: infer peak B=128 {peak:.1f} MB")

    # ---- training-step FLOPs (fwd+bwd), used for FLOP-matched controls ----
    for mode, c in [("none", 1), ("learned", 6), ("perceiver", 6), ("perceiver", 9),
                    ("perceiver2", 6), ("perceiver2", 9)]:
        key = f"{mode}_c{c}"
        fs = measure_train_flops(cfg, mode, c, "sup")
        out["variants"][key]["train_flops"]["sup_step_flops"] = int(fs)
        log(f"[trainflops] {key}: sup step {fs/1e9:.3f} GFLOPs (fwd+bwd, B=128)")
    for c in (6, 9):
        key = f"perceiver2_c{c}"
        fp = measure_train_flops(cfg, "perceiver2", c, "pre")
        out["variants"][key]["train_flops"]["pre_step_flops"] = int(fp)
        log(f"[trainflops] {key}: JEPA pre step {fp/1e9:.3f} GFLOPs (fwd+bwd, B=128)")

    # ---- summary ratios vs none_c1 ----
    none_fl = out["variants"]["none_c1"]["flops_per_seq"]["e2e_flops"]
    summary = {}
    for k in keys:
        v = out["variants"][k]
        row = {"params": v["params"], "frontend_params": v["frontend_params"],
               "frontend_flops_per_seq": v["flops_per_seq"]["frontend_flops"],
               "e2e_flops_per_seq": v["flops_per_seq"]["e2e_flops"],
               "e2e_flops_ratio_vs_none": v["flops_per_seq"]["e2e_flops"] / none_fl,
               "infer_peak_mem_mb_b128": v["infer_peak_mem_mb_b128"]}
        for B in Bs:
            t = v["timing"][f"B{B}"]
            row[f"B{B}_e2e_wall_ms_per_seq"] = t["e2e_wall_ms_per_seq_median"]
            row[f"B{B}_e2e_cuda_ms_per_seq"] = t["e2e_cuda_ms_per_seq_median"]
            row[f"B{B}_front_wall_ms_per_seq"] = t["front_wall_ms_per_seq_median"]
            row[f"B{B}_e2e_speedup_vs_none"] = (
                out["variants"]["none_c1"]["timing"][f"B{B}"]["e2e_wall_ms_per_seq_median"] /
                t["e2e_wall_ms_per_seq_median"])
        summary[k] = row
    out["summary"] = summary
    out["none_flops_per_seq"] = none_fl
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"saved {args.out}")
    log("===== summary: e2e FLOPs/seq, wall ms/seq (B1/32/128), peak MB =====")
    for k, r in summary.items():
        log(f"{k}: FLOPs {r['e2e_flops_per_seq']/1e6:.3f}M ({r['e2e_flops_ratio_vs_none']:.3f}x none) "
            f"front {r['frontend_flops_per_seq']/1e6:.3f}M | "
            f"B1 {r['B1_e2e_wall_ms_per_seq']:.4f} B32 {r['B32_e2e_wall_ms_per_seq']:.4f} "
            f"B128 {r['B128_e2e_wall_ms_per_seq']:.4f} ms/seq | mem {r['infer_peak_mem_mb_b128']:.1f}MB")
    log(f"===== jepa_cost.py done {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    log.close()


if __name__ == "__main__":
    main()

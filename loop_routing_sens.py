"""D5 (ROUND25_PLAN): #2 routing sensitivity (top-1/top-2, 2/8 experts, aux_w).

Reuses the exact loop_routing.py recipe (p=11, n=6, Kmax=10, d=192, 4 heads, d_ff=256,
K~U{6..10}, bs=128, lr 1.5e-3 cosine, 1500 steps, seeds 0/1/2, n_test=400) and the
`loop_routing_more.train_routing` copy (checkpointing) + `loop_routing.evaluate`.
Baseline (E=4, topk=2, aux_w=.02) is read from the existing `loop_routing_sum.json`.
New configs: top1_e4, e2_top1, e2_top2, e8_top2, aux0_e4, aux10_e4.

Metrics: natural / forced-loop1 train acc by K (A_{5..10} + gap), route Jaccard,
expert usage / entropy, test acc (OOD), params.  Descriptive; 3 seeds; no significance.

Preregistration: loop_more2.md section D5. Outputs: loop_routing_sens_runs.json,
loop_routing_sens_summary.json, loop_routing_sens_ckpt_*.pt. No existing files modified.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import loop_periodicity as LP
import loop_routing as LR
import loop_routing_more as RM

# name -> (experts, topk, aux_w)
CONFIGS = {
    "top1_e4": (4, 1, 0.02),
    "e2_top1": (2, 1, 0.02),
    "e2_top2": (2, 2, 0.02),
    "e8_top2": (8, 2, 0.02),
    "aux0_e4": (4, 2, 0.0),
    "aux10_e4": (4, 2, 0.10),
}
K_LIST = list(range(1, 11))
KS_PLATEAU = list(range(5, 11))


def mean_ks(acc, ks):
    return float(np.mean(np.asarray(acc, dtype=np.float64)[[k - 1 for k in ks]]))


def trim_eval(ev):
    r = ev["routing"]
    return {
        "n_eval": ev["n_eval"],
        "curves": {"acc": ev["curves"]["acc"], "nll": ev["curves"]["nll"],
                   "entropy": ev["curves"]["entropy"], "top1p": ev["curves"]["top1p"]},
        "routing": {
            "n_experts": r["n_experts"], "topk": r["topk"],
            "jaccard_adjacent_sep": r["jaccard_adjacent_sep"],
            "jaccard_from_loop1_sep": r["jaccard_from_loop1_sep"],
            "jaccard_adjacent_all_tokens": r["jaccard_adjacent_all_tokens"],
            "expert_usage_all_tokens": r["expert_usage_all_tokens"],
            "usage_mean": r["usage_mean"],
            "route_entropy_topk_sep": r["route_entropy_topk_sep"],
            "cycle_corr_overlap_vs_delta_acc": {k: r["cycle_corr_overlap_vs_delta_acc"][k]
                                               for k in ("pearson", "spearman")},
        },
    }


def summarize_one(natural, forced):
    na = natural["curves"]["acc"]; fa = forced["curves"]["acc"]
    r = natural["routing"]
    usage = np.asarray(r["usage_mean"], dtype=np.float64)
    p = usage / max(1e-12, usage.sum())
    ent = float(-(p * np.log(p + 1e-12)).sum())
    out = {
        "natural_acc": na, "forced_acc": fa,
        "natural_A510": mean_ks(na, KS_PLATEAU), "forced_A510": mean_ks(fa, KS_PLATEAU),
        "gap_A510": mean_ks(na, KS_PLATEAU) - mean_ks(fa, KS_PLATEAU),
        "gap_by_K": [float(na[i] - fa[i]) for i in range(10)],
        "jac_adjacent_sep": r["jaccard_adjacent_sep"],
        "jac_1_2": float(r["jaccard_adjacent_sep"][0]),
        "jac_adjacent_mean": float(np.mean(r["jaccard_adjacent_sep"])),
        "jac_from1_mean_last": float(np.mean(r["jaccard_from_loop1_sep"][-3:])),
        "usage_mean": r["usage_mean"],
        "usage_max": float(usage.max()), "usage_min": float(usage.min()),
        "usage_entropy_norm": ent / float(np.log(max(2, len(usage)))),
        "route_entropy_loop1": float(r["route_entropy_topk_sep"][0]),
        "route_entropy_mean": float(np.mean(r["route_entropy_topk_sep"])),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS.keys()))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--p", type=int, default=11)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--ns", default="6")
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--kmin_mode", default="n", choices=["1", "n"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default="loop_routing_sens_runs.json")
    ap.add_argument("--ckpt_dir", default="loop_routing_sens_ckpt")
    ap.add_argument("--baseline", default="loop_routing_sum.json")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--force_train", action="store_true")
    args = ap.parse_args()

    if args.device == "cpu":
        LP.DEV = LR.DEV = "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cuda not available")
        LP.DEV = LR.DEV = "cuda"
    else:
        LP.DEV = LR.DEV = ("cuda" if torch.cuda.is_available() else "cpu")
    device = LR.DEV

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = HERE / ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sum_path = str(out_path).replace("_runs.json", "_summary.json")
    tables_path = str(out_path).replace("_runs.json", "_tables.md")
    configs = [c for c in args.configs.split(",") if c]
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"device={device} configs={configs} seeds={seeds}", flush=True)

    runs = []
    if out_path.exists():
        try:
            runs = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            runs = []

    for cfg in configs:
        experts, topk, aux_w = CONFIGS[cfg]
        for seed in seeds:
            ckpt_path = ckpt_dir / f"routing_sens_ckpt_{cfg}_s{seed}.pt"
            print(f"=== routing_sens {cfg} (E={experts} topk={topk} aux={aux_w}) seed {seed} ===", flush=True)
            if ckpt_path.exists() and not args.force_train:
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                mt = ck["meta"]
                model = LR.LoopModel(p=mt["p"], seq_len=5, Kmax=mt["kmax"], d=mt["d"], n_heads=mt["n_heads"],
                                     d_ff=mt["d_ff"], n_experts=mt["experts"], topk=mt["topk"]).to(device)
                model.load_state_dict(ck["state_dict"])
                meta = mt
                print(f"[{cfg} s{seed}] loaded {ckpt_path.name}", flush=True)
            else:
                if args.eval_only:
                    raise FileNotFoundError(str(ckpt_path))
                ns = SimpleNamespace(
                    p=args.p, ns=args.ns, data_seed=args.data_seed, n_test=args.n_test, kmax=args.kmax,
                    d=args.d, n_heads=args.n_heads, d_ff=args.d_ff, experts=experts, topk=topk,
                    lr=args.lr, wd=args.wd, lr_min=args.lr_min, warmup=args.warmup, steps=args.steps,
                    bs=args.bs, aux_w=aux_w, kmin_mode=args.kmin_mode)
                model, meta, tr, te = RM.train_routing(ns, seed)
                torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            "meta": meta, "script": "loop_routing_sens.py", "config": cfg}, ckpt_path)
                print(f"[{cfg} s{seed}] saved; train_s={meta['train_seconds']:.1f} "
                      f"loss={meta['final_train_loss_recent']:.4f} params={meta['n_params']}", flush=True)
            model.eval()
            tr, te = LR.build_task(p=args.p, ns=tuple(int(x) for x in args.ns.split(",")),
                                   seed=args.data_seed, n_test=args.n_test)
            ev_nat_tr = LR.evaluate(model, tr, args.kmax, args.p, force_mode="none")
            ev_frc_tr = LR.evaluate(model, tr, args.kmax, args.p, force_mode="loop1")
            ev_nat_te = LR.evaluate(model, te, args.kmax, args.p, force_mode="none")
            ev_frc_te = LR.evaluate(model, te, args.kmax, args.p, force_mode="loop1")
            s_tr = summarize_one(ev_nat_tr, ev_frc_tr)
            s_te = summarize_one(ev_nat_te, ev_frc_te)
            run = {"config": cfg, "experts": experts, "topk": topk, "aux_w": aux_w, "seed": seed,
                   "meta": meta, "train": {"natural": trim_eval(ev_nat_tr), "forced_loop1": trim_eval(ev_frc_tr),
                                           "summary": s_tr},
                   "test": {"natural": trim_eval(ev_nat_te), "forced_loop1": trim_eval(ev_frc_te),
                            "summary": s_te}}
            runs = [r for r in runs if not (r["config"] == cfg and r["seed"] == seed)]
            runs.append(run)
            json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{cfg} s{seed}] natural A510 {s_tr['natural_A510']:.4f} forced A510 {s_tr['forced_A510']:.4f} "
                  f"gap {s_tr['gap_A510']:+.4f} jac12 {s_tr['jac_1_2']:.3f} usage_max {s_tr['usage_max']:.3f}", flush=True)

    # ---------------- baseline from existing loop_routing_sum.json
    base = None
    bpath = HERE / args.baseline
    if bpath.exists():
        bs = json.load(open(bpath, encoding="utf-8"))
        brs = bs["runs"]
        nat_acc = [r["natural_train"]["curves"]["acc"] for r in brs]
        frc_acc = [r["forced_loop1_train"]["curves"]["acc"] for r in brs]
        bi = []
        for r in brs:
            s = summarize_one(r["natural_train"], r["forced_loop1_train"])
            s["seed"] = r["seed"]
            s["natural_A510"] = mean_ks(nat_acc[r["seed"]], KS_PLATEAU)
            s["forced_A510"] = mean_ks(frc_acc[r["seed"]], KS_PLATEAU)
            s["gap_A510"] = s["natural_A510"] - s["forced_A510"]
            bi.append(s)
        base = {"config": "base_e4_top2_aux02", "experts": 4, "topk": 2, "aux_w": 0.02,
                "source": "loop_routing_sum.json (existing)", "per_seed": bi,
                "natural_A510_mean": float(np.mean([x["natural_A510"] for x in bi])),
                "natural_A510_sd": float(np.std([x["natural_A510"] for x in bi], ddof=1)),
                "forced_A510_mean": float(np.mean([x["forced_A510"] for x in bi])),
                "forced_A510_sd": float(np.std([x["forced_A510"] for x in bi], ddof=1)),
                "gap_A510_mean": float(np.mean([x["gap_A510"] for x in bi])),
                "gap_A510_sd": float(np.std([x["gap_A510"] for x in bi], ddof=1)),
                "n_seeds": len(bi),
                "natural_acc_mean": np.mean(nat_acc, 0).tolist(),
                "forced_acc_mean": np.mean(frc_acc, 0).tolist(),
                "n_params": brs[0]["n_params"]}

    # ---------------- aggregate new configs
    agg = {}
    for cfg in configs:
        rs = [r for r in runs if r["config"] == cfg]
        if not rs:
            continue
        rs = sorted(rs, key=lambda r: r["seed"])
        experts, topk, aux_w = CONFIGS[cfg]
        s = [r["train"]["summary"] for r in rs]
        A_nat = np.array([x["natural_acc"] for x in s]); A_frc = np.array([x["forced_acc"] for x in s])
        out = {
            "experts": experts, "topk": topk, "aux_w": aux_w, "n_seeds": len(rs), "seeds": [r["seed"] for r in rs],
            "n_params": rs[0]["meta"]["n_params"],
            "train_seconds": [r["meta"]["train_seconds"] for r in rs],
            "natural_A510_mean": float(np.mean([x["natural_A510"] for x in s])),
            "natural_A510_sd": float(np.std([x["natural_A510"] for x in s], ddof=1)) if len(rs) > 1 else 0.0,
            "forced_A510_mean": float(np.mean([x["forced_A510"] for x in s])),
            "forced_A510_sd": float(np.std([x["forced_A510"] for x in s], ddof=1)) if len(rs) > 1 else 0.0,
            "gap_A510_mean": float(np.mean([x["gap_A510"] for x in s])),
            "gap_A510_sd": float(np.std([x["gap_A510"] for x in s], ddof=1)) if len(rs) > 1 else 0.0,
            "gap_A510_per_seed": [x["gap_A510"] for x in s],
            "n_gap_positive": int(sum(1 for x in s if x["gap_A510"] > 0)),
            "natural_acc_mean": A_nat.mean(0).tolist(),
            "natural_acc_sd": (A_nat.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * 10),
            "forced_acc_mean": A_frc.mean(0).tolist(),
            "forced_acc_sd": (A_frc.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * 10),
            "acc_K1_4_natural_mean": [float(A_nat[:, i].mean()) for i in range(4)],
            "jac_1_2_mean": float(np.mean([x["jac_1_2"] for x in s])),
            "jac_1_2_sd": float(np.std([x["jac_1_2"] for x in s], ddof=1)) if len(rs) > 1 else 0.0,
            "jac_adjacent_mean": float(np.mean([x["jac_adjacent_mean"] for x in s])),
            "usage_mean": np.mean([x["usage_mean"] for x in s], 0).tolist(),
            "usage_max_mean": float(np.mean([x["usage_max"] for x in s])),
            "usage_entropy_norm_mean": float(np.mean([x["usage_entropy_norm"] for x in s])),
            "route_entropy_loop1_mean": float(np.mean([x["route_entropy_loop1"] for x in s])),
            "test_natural_A510_mean": float(np.mean([r["test"]["summary"]["natural_A510"] for r in rs])),
            "test_forced_A510_mean": float(np.mean([r["test"]["summary"]["forced_A510"] for r in rs])),
            "train": [{"seed": r["seed"], **r["train"]["summary"]} for r in rs],
        }
        agg[cfg] = out

    # ---------------- verdict (descriptive)
    verdict = {"robust_direction": {}, "collapsed": []}
    all_names = (["base_e4_top2_aux02"] if base else []) + list(agg.keys())
    for cfg in agg:
        a = agg[cfg]
        verdict["robust_direction"][cfg] = bool(a["gap_A510_mean"] >= 0.02 - 1e-12 and a["n_gap_positive"] == a["n_seeds"])
        if a["usage_max_mean"] > 0.70:
            verdict["collapsed"].append(cfg)
    if base:
        verdict["robust_direction"]["base_e4_top2_aux02"] = bool(
            base["gap_A510_mean"] >= 0.02 - 1e-12 and sum(1 for x in base["per_seed"] if x["gap_A510"] > 0) == base["n_seeds"])
    verdict["all_new_robust"] = bool(all(verdict["robust_direction"][c] for c in agg.keys())) if agg else False

    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "prereg": "loop_more2.md section D5 (written 2026-12-23 06:45, before runs)",
               "config": vars(args), "baseline": base, "aggregate": agg, "verdict": verdict}
    json.dump(summary, open(sum_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---------------- markdown
    L = ["### D5 routing sensitivity（train A_{5..10}；3 seeds 均值±sd）\n"]
    L.append("| config | E | topk | aux | natural A510 | forced A510 | gap | gap per seed (pos) | Jaccard 1→2 | usage max | params |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")
    if base:
        L.append(f"| base_e4_top2_aux02 | 4 | 2 | .02 | {base['natural_A510_mean']:.4f}±{base['natural_A510_sd']:.4f} | "
                 f"{base['forced_A510_mean']:.4f}±{base['forced_A510_sd']:.4f} | {base['gap_A510_mean']:+.4f}±{base['gap_A510_sd']:.4f} | "
                 f"{[round(x['gap_A510'],4) for x in base['per_seed']]} ({sum(1 for x in base['per_seed'] if x['gap_A510']>0)}/3) | "
                 f"{np.mean([x['jac_1_2'] for x in base['per_seed']]):.3f} | {np.mean([x['usage_max'] for x in base['per_seed']]):.3f} | {base['n_params']} |")
    for cfg, a in agg.items():
        L.append(f"| {cfg} | {a['experts']} | {a['topk']} | {a['aux_w']:.2f} | {a['natural_A510_mean']:.4f}±{a['natural_A510_sd']:.4f} | "
                 f"{a['forced_A510_mean']:.4f}±{a['forced_A510_sd']:.4f} | {a['gap_A510_mean']:+.4f}±{a['gap_A510_sd']:.4f} | "
                 f"{[round(x,4) for x in a['gap_A510_per_seed']]} ({a['n_gap_positive']}/{a['n_seeds']}) | {a['jac_1_2_mean']:.3f} | {a['usage_max_mean']:.3f} | {a['n_params']} |")
    L.append("")
    L.append("natural acc by K (mean):\n")
    L.append("| config | " + " | ".join(f"K={k}" for k in K_LIST) + " |")
    L.append("|---|" + "---:|" * 10)
    if base:
        L.append("| base | " + " | ".join(f"{v:.3f}" for v in base["natural_acc_mean"]) + " |")
    for cfg, a in agg.items():
        L.append(f"| {cfg} | " + " | ".join(f"{v:.3f}" for v in a["natural_acc_mean"]) + " |")
    L.append("")
    L.append("verdict: " + json.dumps(verdict, ensure_ascii=False))
    open(tables_path, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("saved", out_path, sum_path, tables_path, flush=True)


if __name__ == "__main__":
    main()

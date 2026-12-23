"""#4 F3: LoRA / adapter ablations (new training runs, #4d recipe).

Pre-registration: fork_more_prereg.md F3. Variants (all 24k train seed101, act_mode=think,
bs256, 1000 steps, lr1.5e-3 cosine, warmup100, wd.01, seeds 0,1,2, test 3k seed202):
  lora_r8     : LoRA rank 8  (alpha=16 -> scale=2.0), R6/R8
  lora_r32    : LoRA rank 32 (alpha=16 -> scale=0.5), R6/R8
  lora_ln     : LoRA r16 + per-branch per-layer LayerNorm before each shared block, R6/R8
  adapter_lora: LoRA r16 + per-branch bottleneck Adapter r16 after each shared block, R6/R8
  lora_R4/5/7 : LoRA r16 at R=4/5/7 (R6/R8 anchors from #4d checkpoints)
Anchors: #4d lora R6/R8 and full R6/R8 (fork_async_train.json / fork_more_f1.json acc).
Also merges legacy-recipe seed completions (fork_more_rank128_runs.json, fork_more_shared_runs.json
and old fork_rank128_runs.json / fork_shared_runs.json) into a descriptive table.
Modes: train | report | all.  New checkpoints: fork_more_f3_ckpt_{name}_s{seed}.pt (local).
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_more_model import train_more, aggregate_records, TASKS

EXPS = [
    {"name": "lora_r8", "variant": "lora", "depths": [6, 8], "lora_r": 8},
    {"name": "lora_r32", "variant": "lora", "depths": [6, 8], "lora_r": 32},
    {"name": "lora_ln", "variant": "lora_ln", "depths": [6, 8], "lora_r": 16},
    {"name": "adapter_lora", "variant": "adapter_lora", "depths": [6, 8], "lora_r": 16},
    {"name": "lora_R4", "variant": "lora", "depths": [4], "lora_r": 16},
    {"name": "lora_R5", "variant": "lora", "depths": [5], "lora_r": 16},
    {"name": "lora_R7", "variant": "lora", "depths": [7], "lora_r": 16},
]


def load_old_fork_exits_runs(files):
    runs = []
    for f in files:
        p = Path(f)
        if p.exists():
            try:
                d = json.load(open(p, encoding="utf-8"))
                if isinstance(d, list):
                    runs.extend(d)
            except Exception as e:
                print("warn reading", f, e, flush=True)
    return runs


def merge_legacy_runs(paths, tag_filter=None):
    """Merge per-seed runs from fork_exits-format run lists; return {(variant,R): [records]}."""
    groups = {}
    for r in load_old_fork_exits_runs(paths):
        if tag_filter and r.get("tag") not in tag_filter:
            continue
        groups.setdefault((r["variant"], r["R"]), []).append(r)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default=str(HERE / "fork_more_f3.json"))
    ap.add_argument("--ckpt_prefix", default="fork_more_f3_ckpt")
    ap.add_argument("--only", default="", help="comma-separated exp names to train (default all); for parallel workers")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    modes = args.mode
    if args.out and os.path.exists(args.out):
        try:
            out = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            out = {}
    else:
        out = {}
    out.setdefault("config", vars(args))
    out.setdefault("runs", [])
    exps = [e for e in EXPS if (not args.only or e["name"] in args.only.split(","))]
    if "train" in modes or "all" in modes:
        for exp in exps:
            for R in exp["depths"]:
                for seed in seeds:
                    tag = f"{exp['name']}_R{R}"
                    ckpt = HERE / f"{args.ckpt_prefix}_{tag}_s{seed}.pt"
                    if ckpt.exists():
                        rec = next((x for x in out["runs"] if x.get("name") == exp["name"] and x["R"] == R and x["seed"] == seed), None)
                        if rec is not None:
                            print(f"[F3] skip existing {ckpt.name}", flush=True); continue
                    t0 = time.time()
                    rec = train_more(None, exp["variant"], R, seed, str(HERE), ckpt_prefix=args.ckpt_prefix,
                                     ckpt_tag=tag, lora_r=exp["lora_r"], steps=1000, act_mode="think",
                                     n_train=24000, n_test=3000, bs=256, quiet=False)
                    rec["name"] = exp["name"]; rec["ckpt"] = ckpt.name
                    rec["train_wall_seconds"] = time.time() - t0
                    out["runs"] = [x for x in out["runs"] if not (x.get("name") == exp["name"] and x["R"] == R and x["seed"] == seed)]
                    out["runs"].append(rec)
                    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", args.out, flush=True)

    if "report" in modes or "all" in modes:
        # aggregate new runs
        agg = {"new": {}, "anchors": {}, "legacy": {}}
        names = sorted({x["name"] for x in out["runs"]})
        for name in names:
            for R in sorted({x["R"] for x in out["runs"] if x["name"] == name}):
                rs = [x for x in out["runs"] if x["name"] == name and x["R"] == R]
                a = aggregate_records(rs)
                a.update({"name": name, "R": R, "n_seeds": len(rs), "n_params": rs[0]["n_params"],
                          "lora_r": rs[0].get("lora_r"), "train_seconds_mean": float(np.mean([x["train_seconds"] for x in rs]))})
                agg["new"][f"{name}_R{R}"] = a
        # #4d anchors from fork_async_train.json
        tr = HERE / "fork_async_train.json"
        if tr.exists():
            recs = json.load(open(tr, encoding="utf-8"))
            for variant in ("lora", "full"):
                for R in (6, 8):
                    rs = [x for x in recs if x["variant"] == variant and x["R"] == R]
                    if rs:
                        a = aggregate_records([{"test_acc": x["test_acc"]} for x in rs])
                        a.update({"name": f"#4d_{variant}_r16", "R": R, "n_seeds": len(rs), "n_params": rs[0]["n_params"], "lora_r": 16 if variant == "lora" else None})
                        agg["anchors"][f"#4d_{variant}_R{R}"] = a
        # legacy fork_exits runs: rank128 seed2, shared seeds1/2 + old seeds
        leg = merge_legacy_runs([HERE / "fork_more_rank128_runs.json", HERE / "fork_rank128_runs.json",
                                 HERE / "fork_more_shared_runs.json", HERE / "fork_shared_runs.json"])
        for (variant, R), rs in sorted(leg.items()):
            rs_sorted = sorted(rs, key=lambda x: x["seed"])
            a = aggregate_records([{"test_acc": x["test_acc"]} for x in rs_sorted])
            a.update({"variant": variant, "R": R, "n_seeds": len(rs_sorted), "seeds": [x["seed"] for x in rs_sorted],
                      "n_params": rs_sorted[0]["n_params"], "recipe": "fork_exits default: act_mode=v0, n_train=20000, 1000 steps",
                      "tags": [x.get("tag") for x in rs_sorted]})
            agg["legacy"][f"{variant}_R{R}"] = a
        out["aggregate"] = agg
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("=== F3 aggregate (new) ===", flush=True)
        for k, a in agg["new"].items():
            print(f"{k}: params {a['n_params']} n {a['n_seeds']} speak {a['speak']['mean']:.4f} think {a['think']['mean']:.4f} act {a['act']['mean']:.4f} macro {a['macro']['mean']:.4f}±{a['macro']['sd']:.4f}", flush=True)
        print("=== anchors ===", flush=True)
        for k, a in agg["anchors"].items():
            print(f"{k}: params {a['n_params']} n {a['n_seeds']} think {a['think']['mean']:.4f} macro {a['macro']['mean']:.4f}", flush=True)
        print("=== legacy ===", flush=True)
        for k, a in agg["legacy"].items():
            print(f"{k}: params {a['n_params']} seeds {a['seeds']} speak {a['speak']['mean']:.4f} think {a['think']['mean']:.4f} act {a['act']['mean']:.4f} macro {a['macro']['mean']:.4f}±{a['macro']['sd']:.4f}", flush=True)
        print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()

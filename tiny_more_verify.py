"""Final QA / summary for tiny_more outputs. CPU-only, read-only; prints tables and
asserts invariants. Run after 312/313/314 complete:  python tiny_more_verify.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def load(name):
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        print(f"[missing] {name}")
        return None
    return json.load(open(p, encoding="utf-8"))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def chk(cond, msg):
    print(("  [ok] " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


def fmt(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def summary_312():
    d = load("tiny_more_312.json")
    if not d:
        return
    print("\n=== 3-12 long-chain tracking (T=8) ===")
    seeds = sorted(int(s) for s in d.get("seeds", {}))
    print("seeds:", seeds, "| task:", d.get("task"))
    for c in ("token", "latent_final", "latent_distill"):
        rows = [d["seeds"][str(s)][c] for s in seeds if c in d["seeds"].get(str(s), {})]
        if not rows:
            continue
        print(f"  {c:14s} n={len(rows)} ans={mean(r['answer_acc'] for r in rows):.4f} "
              f"state={mean([r['state_step_acc_mean'] for r in rows if r.get('state_step_acc_mean') is not None] or [float('nan')]):.4f} "
              f"nll={mean([r['answer_nll'] for r in rows if r.get('answer_nll') is not None] or [float('nan')]):.5f} "
              f"train_in={mean(r['train_in_answer_acc'] for r in rows):.4f} gap={mean(r['train_minus_test_answer_acc'] for r in rows):+.4f} "
              f"t={mean(r['train_seconds'] for r in rows):.1f}s params={rows[0]['params']}")
    if seeds:
        chk(len(set(d["seeds"][str(s)][c]["params"] for s in seeds for c in ("token", "latent_final", "latent_distill") if c in d["seeds"][str(s)])) == 1, "params matched across conditions")
        if len(seeds) == 3 and "verdicts" in d and d["verdicts"]:
            print("  verdicts:", {k: (v.get("verdict") if isinstance(v, dict) else v) for k, v in d["verdicts"].items()})
        else:
            print("  [note] not all 3 seeds present yet; verdicts:", d.get("verdicts"))
    tiny = d.get("flops", {}).get("tiny_actual", {})
    if tiny:
        print(f"  tiny FLOPs/sample: token={tiny['token_cot']/1e6:.4f}M old={tiny['latent_old']/1e6:.4f}M direct={tiny['latent_direct']/1e6:.4f}M old/token={tiny['old_over_token']:.4f}")


def summary_313():
    d = load("tiny_more_313.json")
    if not d:
        return
    print("\n=== 3-13 noise / self-generated-chain distillation ===")
    print("device:", d.get("task", {}).get("device"), "| chosen weak steps:", d.get("pilot", {}).get("chosen_weak_steps"))
    conds = [c for c in ("gold", "noise10", "noise25", "noise25_chain", "selfgen_full", "selfgen_weak", "selfgen_mid")
             if any(c in d["seeds"].get(str(s), {}) for s in d.get("seeds", {}))]
    for c in conds:
        ss = sorted(int(s) for s in d["seeds"] if c in d["seeds"][str(s)])
        rows = [d["seeds"][str(s)][c] for s in ss]
        print(f"  {c:12s} seeds={ss} ans={mean(r['answer_acc'] for r in rows):.4f} state={mean(r['state_step_acc_mean'] for r in rows):.4f} "
              f"nll={mean(r['answer_nll'] for r in rows):.5f} t={mean(r['train_seconds'] for r in rows):.1f}s")
        for r in rows:
            chk(not math.isnan(r["answer_acc"]) and not math.isnan(r["final_train_loss"]), f"313 {c} s{r['seed']} finite")
    for seed in sorted(d.get("teachers", {}), key=int):
        t = d["teachers"][seed]
        print(f"  teacher s{seed}: " + " | ".join(f"{k}: chain={v['test']['chain_exact_acc']:.4f} ans={v['test']['answer_acc']:.4f}" for k, v in t.items()))
    comp = d.get("completion")
    print("  completion:", comp if comp else "(not yet; partial run)")
    if comp and comp.get("complete"):
        print("  verdicts:", {k: {kk: vv for kk, vv in v.items() if kk.startswith("verdict") or kk in ("drop_pp_noise10", "drop_pp_noise25", "drop_pp_selfgen_full", "drop_pp_selfgen_weak", "drop_pp_vs_gold", "answer_acc", "state_acc")} for k, v in d.get("verdicts", {}).items() if isinstance(v, dict)})
        chk(len(comp.get("complete_seeds", [])) == 3, "313 has 3 complete seeds")


def summary_314():
    d = load("tiny_more_314.json")
    if not d:
        return
    print("\n=== 3-14 v1 direct-read ===")
    seeds = sorted(int(s) for s in d.get("seeds", {}))
    print("seeds:", seeds)
    for c in ("token", "latent_old", "latent_direct"):
        rows = [d["seeds"][str(s)][c] for s in seeds if c in d["seeds"].get(str(s), {})]
        if not rows:
            continue
        print(f"  {c:14s} n={len(rows)} ans={mean(r['answer_acc'] for r in rows):.4f} state={mean([r['state_step_acc_mean'] for r in rows if r.get('state_step_acc_mean') is not None] or [float('nan')]):.4f} "
              f"nll={mean([r['answer_nll'] for r in rows if r.get('answer_nll') is not None] or [float('nan')]):.5f} train={mean(r['train_seconds'] for r in rows):.1f}s")
    if seeds:
        chk(len(set(d["seeds"][str(s)][c]["params"] for s in seeds for c in ("token", "latent_old", "latent_direct") if c in d["seeds"][str(s)])) == 1, "314 params matched across conditions")
    tiny = d.get("flops", {}).get("tiny_actual", {})
    if tiny:
        print(f"  analytic tiny: token={tiny['token_cot']/1e6:.4f}M old={tiny['latent_old']/1e6:.4f}M direct={tiny['latent_direct']/1e6:.4f}M | old/token={tiny['old_over_token']:.4f} direct/token={tiny['direct_over_token']:.6f}")
        chk(abs(tiny["direct_over_token"] - 1.0) < 1e-9, "314 analytic direct == token")
    if "latency_aggregate" in d:
        for key in ("B1_ms_per_sample", "full3000_ms_per_sample"):
            g = d["latency_aggregate"][key]
            print(f"  latency SHARED {key}: " + " ".join(f"{n}={g[n]['mean']:.5f}" for n in ("token", "latent_old", "latent_direct")))
    if "timing_rerun" in d:
        for key in ("B1_ms_per_sample", "B32_ms_per_sample", "B128_ms_per_sample", "full3000_ms_per_sample"):
            g = d["timing_rerun"]["aggregate"].get(key, {})
            if g:
                print(f"  latency QUIET  {key}: " + " ".join(f"{n}={g[n]['mean']:.5f}" for n in ("token", "latent_old", "latent_direct")))
                print(f"    direct/old={g['latent_direct']['mean']/g['latent_old']['mean']:.3f} direct/token={g['latent_direct']['mean']/g['token']['mean']:.3f}")
    if "train_bench_rerun" in d:
        tb = d["train_bench_rerun"]
        print("  trainbench QUIET ms/step: " + " ".join(f"{n}={tb['ms_per_step'][n]['median']:.3f}" for n in ("token", "latent_old", "latent_direct")) + f" | ratios={ {k: round(v, 3) for k, v in tb['ratios_median'].items()} }")
    if "measured_flops_aggregate" in d:
        m = d["measured_flops_aggregate"]
        print("  measured FLOPs/sample: " + " ".join(f"{n}={m[n]['mean']/1e6:.3f}M" for n in ("token", "latent_old", "latent_direct")))
    if d.get("verdicts"):
        print("  verdicts:", {k: (v.get("verdict") if isinstance(v, dict) and "verdict" in v else "see json") for k, v in d["verdicts"].items()})
    chk(len(seeds) == 3, "314 has 3 seeds")


if __name__ == "__main__":
    summary_312()
    summary_313()
    summary_314()
    print("\nFAILS:", FAILS if FAILS else "none")
    sys.exit(1 if FAILS else 0)

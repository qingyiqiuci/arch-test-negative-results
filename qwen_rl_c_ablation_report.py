"""A6 KL/clip ablation report (same T3 pool, same 20 steps, 3 seeds per config).

Configs:
  both = T3 existing (kl_beta=.05, clip_eps=.2) -> qwen_rl_c_s{0,1,2}.json + qwen_rl_c_eval_s{0,1,2}.json
  none = kl_beta=0, clip_eps=0, ppo_epochs=2 (unclipped 2-epoch PPO)
  kl   = kl_beta=.05, clip_eps=0
  clip = kl_beta=0, clip_eps=.2
Ablation runs: qwen_rl_c_abl_{cfg}_s{seed}.json/.pt and qwen_rl_c_eval_abl_{cfg}_s{seed}.json
(all with ppo_epochs=2, ppo_minibatch=24, 20 steps, same mined pool).
Outputs: qwen_rl_c_ablation_summary.json, qwen_rl_c_ablation_tables.md.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from qwen_rl_c_common import holm_adjust, mcnemar_exact, paired_binary  # noqa: E402
from qwen_rl_c_report import training_summary  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, mean  # noqa: E402

SEEDS = [0, 1, 2]
CFGS = ["none", "kl", "clip", "both"]
N_BOOT = 5000
BS = 12345


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8"))


def eval_path(cfg, seed):
    return (HERE / f"qwen_rl_c_eval_s{seed}.json") if cfg == "both" else (HERE / f"qwen_rl_c_eval_abl_{cfg}_s{seed}.json")


def train_path(cfg, seed):
    return (HERE / f"qwen_rl_c_s{seed}.json") if cfg == "both" else (HERE / f"qwen_rl_c_abl_{cfg}_s{seed}.json")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "qwen_rl_c_ablation_summary.json"))
    ap.add_argument("--tables", default=str(HERE / "qwen_rl_c_ablation_tables.md"))
    args = ap.parse_args()
    mine = load(HERE / "qwen_rl_c_mine.json")
    base = load(HERE / "qwen_rl_c_eval_base.json")
    tr, ev = {c: {} for c in CFGS}, {c: {} for c in CFGS}
    for c in CFGS:
        for s in SEEDS:
            tr[c][s] = load(train_path(c, s))
            ev[c][s] = load(eval_path(c, s))
    present = {c: [s for s in SEEDS if ev[c][s] is not None] for c in CFGS}
    ts = {c: {s: training_summary(tr[c][s], mine) for s in present[c] if tr[c][s] is not None} for c in CFGS}

    # per-config eval means + paired vs base
    means, pairs_base = {}, {}
    for c in CFGS:
        ss = present[c]
        if not ss:
            continue
        rec = {"seeds": ss, "30": [], "120": [], "pass8": [], "any": []}
        for s in ss:
            d = ev[c][s]
            rec["30"].append(d["greedy30"]["correct"])
            rec["120"].append(d["greedy120"]["correct"])
            rec["pass8"].append(d["pass8_120"]["pass@k"]["8"])
            rec["any"].append(sum(1 for p in d["pass8_120"]["per_row"] if any(p["oks"])))
        means[c] = {"seeds": ss, "30_mean": mean(rec["30"]), "120_mean": mean(rec["120"]), "120_acc_mean": mean([x / 120 for x in rec["120"]]),
                    "pass8_mean": mean(rec["pass8"]), "any_mean": mean(rec["any"]), "per_seed": rec}
        if base is not None:
            pb = {"120": {}, "30": {}, "any": {}}
            for s in ss:
                d = ev[c][s]
                pb["120"][s] = paired_binary([p["ok"] for p in base["greedy120"]["per_row"]], [p["ok"] for p in d["greedy120"]["per_row"]], n_boot=N_BOOT, seed=BS)
                pb["30"][s] = paired_binary([p["ok"] for p in base["greedy30"]["per_row"]], [p["ok"] for p in d["greedy30"]["per_row"]], n_boot=N_BOOT, seed=BS)
                pb["any"][s] = paired_binary([any(p["oks"]) for p in base["pass8_120"]["per_row"]], [any(p["oks"]) for p in d["pass8_120"]["per_row"]], n_boot=N_BOOT, seed=BS)
            for fam in pb.values():
                adj = holm_adjust([fam[s]["mcnemar_p"] for s in ss])
                for s, a in zip(ss, adj):
                    fam[s]["mcnemar_p_holm"] = a
            pairs_base[c] = pb

    # pairwise config comparisons on 120 greedy: per-row seed-mean bootstrap + majority McNemar
    pairs_cfg = {}
    for i, a in enumerate(CFGS):
        for b in CFGS[i + 1:]:
            if not present[a] or not present[b]:
                continue
            A = {s: {p["index"]: p["ok"] for p in ev[a][s]["greedy120"]["per_row"]} for s in present[a]}
            B = {s: {p["index"]: p["ok"] for p in ev[b][s]["greedy120"]["per_row"]} for s in present[b]}
            idx = sorted(set.intersection(*[set(x) for x in A.values()], *[set(x) for x in B.values()]))
            am = np.array([[A[s][i] for i in idx] for s in present[a]], dtype=float).mean(axis=0)
            bm = np.array([[B[s][i] for i in idx] for s in present[b]], dtype=float).mean(axis=0)
            rng = np.random.default_rng(BS)
            diffs = [float(bm[ii].mean() - am[ii].mean()) * 100 for ii in (rng.integers(0, len(idx), len(idx)) for _ in range(N_BOOT))]
            lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
            amaj = [sum(A[s][i] for s in present[a]) >= 2 for i in idx]
            bmaj = [sum(B[s][i] for s in present[b]) >= 2 for i in idx]
            aonly = sum(1 for x, y in zip(amaj, bmaj) if x and not y)
            bonly = sum(1 for x, y in zip(amaj, bmaj) if y and not x)
            pairs_cfg[f"{b}_vs_{a}"] = {"a": a, "b": b, "n": len(idx), "diff_pp": float(bm.mean() - am.mean()) * 100,
                                        "ci_pp": [lo, hi], "a_majority": sum(amaj), "b_majority": sum(bmaj),
                                        "a_only": aonly, "b_only": bonly, "mcnemar_p": mcnemar_exact(aonly, bonly)}

    out = {"note": "A6 ablation: same T3 mined pool (8 mixed), 20 steps, bs4xG6, ppo_epochs=2, ppo_minibatch=24, lr=1e-5, length_norm, group adv, 3 seeds per config. both = T3 existing (KL .05 + clip .2). none = KL0+clip0; kl = KL.05 only; clip = clip.2 only.",
           "configs": {"none": {"kl_beta": 0.0, "clip_eps": 0.0}, "kl": {"kl_beta": 0.05, "clip_eps": 0.0}, "clip": {"kl_beta": 0.0, "clip_eps": 0.2}, "both": {"kl_beta": 0.05, "clip_eps": 0.2}},
           "present": present, "training": ts, "means": means, "pairs_vs_base": pairs_base, "pairs_between_configs": pairs_cfg}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# A6 KL/clip ablation — same T3 pool, 20 steps, 3 seeds per config\n",
         "Configs: **both** = T3 existing (KL β=.05 + clip ε=.2); **none** = KL0+clip0; **kl** = KL .05 only; **clip** = clip .2 only. All: same mined pool (8 mixed), 20 steps, bs4×G6, ppo_epochs=2, ppo_minibatch=24 (40 updates), lr=1e-5, length_norm, group adv. 30/120 greedy + 120 pass@8 are batched. Training metrics are from each run's JSON.\n"]
    L.append("## Training dynamics / binding diagnostics (mean over seeds)\n")
    rows = []
    for c in CFGS:
        if not ts[c]:
            continue
        vals = list(ts[c].values())
        rows.append([c, len(vals), f"{mean([v['reward_first'] for v in vals]):.3f}→{mean([v['reward_last'] for v in vals]):.3f}",
                     f"{mean([v['saturation_step_ge_0.99'] for v in vals if v['saturation_step_ge_0.99'] is not None]):.1f}" if any(v['saturation_step_ge_0.99'] is not None for v in vals) else "n/a",
                     f"{mean([v['frac_steps_zero_mixed'] for v in vals]):.2f}",
                     f"{mean([v['kl_k3_mean'] for v in vals]):.5f}", f"{max(v['kl_k3_max'] for v in vals):.5f}",
                     f"{mean([v['clip_frac_mean'] for v in vals])*100:.4f}%", f"{max(v['clip_frac_max'] for v in vals)*100:.4f}%",
                     f"{mean([v['clip_active_frac_mean'] for v in vals])*100:.4f}%", f"{mean([v['grad_norm_mean'] for v in vals]):.3f}",
                     f"{mean([v['train_seconds'] for v in vals]):.1f}"])
    L.append(md_table(["config", "seeds", "R first→last", "sat step", "0-mixed frac", "KL3 mean", "KL3 max", "clip_frac mean", "clip_frac max", "clip_active mean", "grad mean", "train s"], rows))
    L.append("> KL3 = exp(ref−new)−1−(ref−new); clip_frac = fraction of tokens with ratio outside [1−ε,1+ε]; clip_active = fraction where clip branch strictly binds. If KL3 and clip_frac/clip_active are near zero in `both`, KL/clip are not binding; if `none`/`kl`/`clip` accuracy differs from `both`, that is the ablation signal.\n")
    L.append("## Eval: 30/120 greedy + 120 pass@8 (3-seed mean)\n")
    rows = []
    for c in CFGS:
        if c not in means:
            continue
        m = means[c]
        rows.append([c, len(m["seeds"]), f"{m['30_mean']:.2f}/30", f"{m['120_mean']:.2f}/120 ({100*m['120_acc_mean']:.2f}%)", f"{m['pass8_mean']:.3f}", f"{m['any_mean']:.2f}/120", str(m["per_seed"]["120"])])
    L.append(md_table(["config", "seeds", "30 greedy", "120 greedy", "120 pass@8", "pass@8 any-correct", "120 per seed"], rows))
    L.append("## Paired vs base (T2 batched base; 30/120/any-correct)\n")
    rows = []
    for c in CFGS:
        if c not in pairs_base:
            continue
        for s in present[c]:
            for fam, key in (("120", "120"), ("30", "30"), ("any", "any")):
                x = pairs_base[c][fam][s]
                rows.append([c, s, fam, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append(md_table(["config", "seed", "set", "n", "base->RL", "delta", "CI", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    L.append("## Between-config comparisons on 120 greedy (seed-mean per-row, paired bootstrap; majority McNemar)\n")
    rows = []
    for k, x in pairs_cfg.items():
        rows.append([k, x["n"], f"{x['diff_pp']:+.2f}pp", f"[{x['ci_pp'][0]:+.2f},{x['ci_pp'][1]:+.2f}]", f"{x['a_majority']} vs {x['b_majority']}", f"{x['a_only']}/{x['b_only']}", fmt_p(x["mcnemar_p"])])
    L.append(md_table(["comparison (b vs a)", "n", "mean diff", "bootstrap 95% CI", "majority a vs b", "a-only/b-only", "McNemar p"], rows))
    Path(args.tables).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("saved", args.out, args.tables, flush=True)


if __name__ == "__main__":
    main()

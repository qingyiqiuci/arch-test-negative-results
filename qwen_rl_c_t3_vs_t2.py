"""T3 vs T2 comparison on exact sequential 520 (A1 CPU report).

Compares the two RL groups on the same 520 rows:
  * per-row seed-mean correctness: T3 mean - T2 mean (paired bootstrap over rows);
  * majority (>=2/3 seeds correct) and all-3-correct sets: McNemar exact;
  * same-seed pairing s_i vs g_i: McNemar + bootstrap + Holm(3);
  * descriptive means.
Outputs: qwen_rl_c_t3_vs_t2.json, qwen_rl_c_t3_vs_t2.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
from qwen_rl_c_common import holm_adjust, mcnemar_exact  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, pair  # noqa: E402

T2 = ["g0", "g1", "g2"]
T3 = ["s0", "s1", "s2"]
N_BOOT = 5000
SEED = 12345


def load(tag):
    o = json.load(open(HERE / f"qwen_rl_c_eval_seq_{tag}.json", encoding="utf-8"))
    return {r["index"]: bool(pr["oks"][0]) for r, pr in zip(o["rows"], o["per_row"])}


def main():
    maps = {t: load(t) for t in ["base"] + T2 + T3}
    idx = sorted(maps["base"])
    rng = np.random.default_rng(SEED)
    t2m = np.array([[maps[t][i] for i in idx] for t in T2], dtype=float).mean(axis=0)
    t3m = np.array([[maps[t][i] for i in idx] for t in T3], dtype=float).mean(axis=0)
    obs = float(t3m.mean() - t2m.mean()) * 100.0
    diffs = []
    for _ in range(N_BOOT):
        ii = rng.integers(0, len(idx), len(idx))
        diffs.append(float(t3m[ii].mean() - t2m[ii].mean()) * 100.0)
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # majority / all3
    t2maj = [sum(maps[t][i] for t in T2) >= 2 for i in idx]
    t3maj = [sum(maps[t][i] for t in T3) >= 2 for i in idx]
    t2all = [sum(maps[t][i] for t in T2) == 3 for i in idx]
    t3all = [sum(maps[t][i] for t in T3) == 3 for i in idx]
    maj = {"t2_majority": sum(t2maj), "t3_majority": sum(t3maj), "t2_only": sum(1 for a, b in zip(t2maj, t3maj) if a and not b),
           "t3_only": sum(1 for a, b in zip(t2maj, t3maj) if b and not a), "mcnemar_p": mcnemar_exact(sum(1 for a, b in zip(t2maj, t3maj) if a and not b), sum(1 for a, b in zip(t2maj, t3maj) if b and not a))}
    all3 = {"t2_all3": sum(t2all), "t3_all3": sum(t3all), "t2_only": sum(1 for a, b in zip(t2all, t3all) if a and not b),
            "t3_only": sum(1 for a, b in zip(t2all, t3all) if b and not a), "mcnemar_p": mcnemar_exact(sum(1 for a, b in zip(t2all, t3all) if a and not b), sum(1 for a, b in zip(t2all, t3all) if b and not a))}
    # same-seed pairing
    same = {}
    for g, s in zip(T2, T3):
        same[s] = pair([{"index": i, "ok": maps[g][i]} for i in idx], [{"index": i, "ok": maps[s][i]} for i in idx], N_BOOT, SEED)
        same[s]["t2_tag"] = g
    adj = holm_adjust([same[s]["mcnemar_p"] for s in T3])
    for s, a in zip(T3, adj):
        same[s]["mcnemar_p_holm"] = a
    # sign counts of row-level seed-mean difference
    row_t3_better = int(sum(1 for a, b in zip(t3m, t2m) if a > b))
    row_t2_better = int(sum(1 for a, b in zip(t3m, t2m) if a < b))
    row_tie = len(idx) - row_t3_better - row_t2_better
    t2acc = [sum(maps[t][i] for i in idx) / len(idx) for t in T2]
    t3acc = [sum(maps[t][i] for i in idx) / len(idx) for t in T3]
    out = {"note": "T3 vs T2 on exact sequential 520. Seed-mean diff = mean over 3 seeds of per-row correctness (T3 - T2), paired bootstrap over 520 rows. Majority = >=2/3 seeds correct. Same-seed = s_i vs g_i.",
           "t2_correct": [int(sum(maps[t].values())) for t in T2], "t3_correct": [int(sum(maps[t].values())) for t in T3],
           "t2_mean_correct": float(sum(sum(maps[t].values()) for t in T2) / 3), "t3_mean_correct": float(sum(sum(maps[t].values()) for t in T3) / 3),
           "t2_mean_acc": float(np.mean(t2acc)), "t3_mean_acc": float(np.mean(t3acc)),
           "mean_diff_pp": obs, "mean_diff_ci_pp": [lo, hi],
           "row_level_seed_mean": {"t3_better": row_t3_better, "t2_better": row_t2_better, "tie": row_tie},
           "majority": maj, "all3": all3, "same_seed": same}
    (HERE / "qwen_rl_c_t3_vs_t2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# T3 (#7c) vs T2 (#7b) — exact sequential 520\n",
         "Seed-mean difference = mean over 3 seeds of per-row correctness (T3 - T2), paired bootstrap over the 520 rows (5000 resamples, seed 12345). Majority = >=2/3 seeds correct; same-seed = s_i vs g_i. Both groups are RL on the same 500-step SFT base; lower is worse.\n",
         "| group | s0/g0 | s1/g1 | s2/g2 | 3-seed mean | mean acc |", "|---|---:|---:|---:|---:|---:|",
         f"| T2 (#7b, small pool) | {out['t2_correct'][0]}/520 | {out['t2_correct'][1]}/520 | {out['t2_correct'][2]}/520 | {out['t2_mean_correct']:.2f}/520 | {100*out['t2_mean_acc']:.2f}% |",
         f"| T3 (#7c, big pool + KL/clip) | {out['t3_correct'][0]}/520 | {out['t3_correct'][1]}/520 | {out['t3_correct'][2]}/520 | {out['t3_mean_correct']:.2f}/520 | {100*out['t3_mean_acc']:.2f}% |",
         "",
         f"- **Seed-mean T3 - T2 = {obs:+.2f}pp**, paired bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}] → {'CI 跨 0（差异不显著）' if lo < 0 < hi else ('T3 显著更低' if hi < 0 else 'T3 显著更高')}。逐行 seed-mean：T3 更高 {row_t3_better} 行、T2 更高 {row_t2_better} 行、持平 {row_tie} 行。",
         f"- Majority (>=2/3): T2 {maj['t2_majority']}/520 vs T3 {maj['t3_majority']}/520；T2-only {maj['t2_only']}、T3-only {maj['t3_only']}，McNemar p={fmt_p(maj['mcnemar_p'])}。",
         f"- All-3-correct: T2 {all3['t2_all3']}/520 vs T3 {all3['t3_all3']}/520；T2-only {all3['t2_only']}、T3-only {all3['t3_only']}，McNemar p={fmt_p(all3['mcnemar_p'])}。",
         "",
         "## Same-seed pairing (s_i vs g_i, 520 rows)\n",
         md_table(["pair", "g_i", "s_i", "base->RL (for s_i)", "delta", "CI", "g-only/s-only", "McNemar p", "Holm p (3)"],
                  [[s, same[s]["t2_tag"], f"{same[s]['base_correct']}->{same[s]['rl_correct']}", f"{same[s]['delta_pp']:+.2f}pp", f"[{same[s]['boot_ci_low_pp']:+.2f},{same[s]['boot_ci_high_pp']:+.2f}]", f"{same[s]['base_only']}/{same[s]['rl_only']}", fmt_p(same[s]['mcnemar_p']), fmt_p(same[s]['mcnemar_p_holm'])] for s in T3])]
    # fix column labels: pair is s, g_i is g, base->RL is g->s
    L = [x.replace("base->RL (for s_i)", "g_i->s_i") for x in L]
    (HERE / "qwen_rl_c_t3_vs_t2.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

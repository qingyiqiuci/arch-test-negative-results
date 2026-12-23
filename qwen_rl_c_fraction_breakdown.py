"""Fraction-answer breakdown (gold contains '/') for exact sequential 520 RL (T2/T3) and WEAK100 SFT.

Motivated by weak-runner 7-07: WEAK100 gains are almost entirely on the 165 fraction-gold rows
(97 -> 153/160/92; non-fraction 324 -> 324/327/324), suggesting exact-fraction answer form rather
than more faithful reasoning. This script applies the same split to RL:
  * counts/acc by fraction (165) vs non-fraction (355), T2 g0/g1/g2 + T3 s0/s1/s2 vs base;
  * paired McNemar / bootstrap CI (Holm 3 seeds within split; Holm 6 across 2 splits x 3 seeds);
  * T9 strict/first-eq support by split (shows first-eq follows answer, strict does not);
  * RL-only-correct rows by split;
  * WEAK100 eval batched 520 breakdown (weak_sft_eval_100_s*.json) and training-final counts.
Outputs: qwen_rl_c_fraction_breakdown.json, qwen_rl_c_fraction_breakdown.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from transformers import AutoTokenizer  # noqa: E402
from qwen_rl_c_common import cot_metrics, holm_adjust, paired_binary  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, mean  # noqa: E402

TAGS = ["base", "g0", "g1", "g2", "s0", "s1", "s2"]
SEEDS = {"T2": ["g0", "g1", "g2"], "T3": ["s0", "s1", "s2"]}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-0.5B-Instruct"), local_files_only=True)
    rows = {}
    for t in TAGS:
        o = json.load(open(HERE / f"qwen_rl_c_eval_seq_{t}.json", encoding="utf-8"))
        rr = []
        for r, pr in zip(o["rows"], o["per_row"]):
            text = pr["texts"][0]
            c = cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=56)
            rr.append({"index": r["index"], "gold": pr["gold"], "ok": bool(pr["oks"][0]), "frac": "/" in pr["gold"], "cot": c})
        rows[t] = rr
    splits = {"fraction": lambda r: r["frac"], "nonfraction": lambda r: not r["frac"]}

    def stats(t):
        out = {}
        for name, cond in splits.items():
            sub = [r for r in rows[t] if cond(r)]
            n = len(sub)
            out[name] = {"n": n, "correct": sum(r["ok"] for r in sub), "acc": sum(r["ok"] for r in sub) / n,
                         "strict_support": mean([1.0 if r["cot"]["strict_support"] else 0.0 for r in sub]),
                         "first_eq_support": mean([1.0 if r["cot"]["first_eq_support"] else 0.0 for r in sub]),
                         "answer_ok": mean([1.0 if r["ok"] else 0.0 for r in sub]),
                         "both": mean([1.0 if (r["ok"] and r["cot"]["strict_support"]) else 0.0 for r in sub]),
                         "correct_only": mean([1.0 if (r["ok"] and not r["cot"]["strict_support"]) else 0.0 for r in sub])}
        return out

    stats_by = {t: stats(t) for t in TAGS}
    pairs, pairs_cot = {}, {}
    for g, seeds in SEEDS.items():
        pairs[g], pairs_cot[g] = {}, {}
        for s in seeds:
            pairs[g][s], pairs_cot[g][s] = {}, {}
            for name, cond in splits.items():
                b = [r for r in rows["base"] if cond(r)]
                x = [r for r in rows[s] if cond(r)]
                pairs[g][s][name] = paired_binary([r["ok"] for r in b], [r["ok"] for r in x], n_boot=5000, seed=12345)
                pairs_cot[g][s][name] = {k: paired_binary([r["cot"][k] for r in b], [r["cot"][k] for r in x], n_boot=5000, seed=12345)
                                         for k in ("strict_support", "first_eq_support", "answer_ok")}
        for name in splits:
            adj = holm_adjust([pairs[g][s][name]["mcnemar_p"] for s in seeds])
            for s, a in zip(seeds, adj):
                pairs[g][s][name]["mcnemar_p_holm"] = a
            for k in ("strict_support", "first_eq_support", "answer_ok"):
                adj = holm_adjust([pairs_cot[g][s][name][k]["mcnemar_p"] for s in seeds])
                for s, a in zip(seeds, adj):
                    pairs_cot[g][s][name][k]["mcnemar_p_holm"] = a
        fam6 = [(s, name) for s in seeds for name in splits]
        adj = holm_adjust([pairs[g][s][name]["mcnemar_p"] for s, name in fam6])
        for (s, name), a in zip(fam6, adj):
            pairs[g][s][name]["mcnemar_p_holm6"] = a
    # RL-only-correct split
    only = {}
    for g, seeds in SEEDS.items():
        only[g] = {}
        for s in seeds:
            bm = {r["index"]: r for r in rows["base"]}
            rm = {r["index"]: r for r in rows[s]}
            idx = sorted(set(bm) & set(rm))
            rl_only = [rm[i] for i in idx if (not bm[i]["ok"]) and rm[i]["ok"]]
            base_only = [bm[i] for i in idx if bm[i]["ok"] and not rm[i]["ok"]]
            only[g][s] = {"rl_only_n": len(rl_only), "rl_only_fraction": sum(1 for r in rl_only if r["frac"]),
                          "rl_only_nonfraction": sum(1 for r in rl_only if not r["frac"]),
                          "base_only_n": len(base_only), "base_only_fraction": sum(1 for r in base_only if r["frac"]),
                          "base_only_nonfraction": sum(1 for r in base_only if not r["frac"]),
                          "rl_only_fraction_strict": mean([1.0 if r["cot"]["strict_support"] else 0.0 for r in rl_only if r["frac"]]),
                          "rl_only_fraction_first_eq": mean([1.0 if r["cot"]["first_eq_support"] else 0.0 for r in rl_only if r["frac"]])}
    # weak SFT eval batched 520
    weak = {"eval_batched": {}, "training_final_reported": {"s0": {"correct": 477, "n": 520}, "s1": {"correct": 485, "n": 520}, "s2": {"correct": 418, "n": 520},
                                                             "mean_correct": 460.0, "note": "lead/weak-runner training-final numbers; eval batched gives s1=487, s2=416, same 3-seed mean 460.0"}}
    for t in ("s0", "s1", "s2"):
        p = HERE / f"weak_sft_eval_100_{t}.json"
        if not p.exists():
            continue
        o = json.load(open(p, encoding="utf-8"))
        pr = o.get("greedy520", {}).get("per_row")
        if not pr:
            continue
        f = [x for x in pr if "/" in x["gold"]]
        nf = [x for x in pr if "/" not in x["gold"]]
        weak["eval_batched"][t] = {"total": sum(1 for x in pr if x["ok"]), "n": len(pr),
                                   "fraction_correct": sum(1 for x in f if x["ok"]), "fraction_n": len(f),
                                   "nonfraction_correct": sum(1 for x in nf if x["ok"]), "nonfraction_n": len(nf)}
    out = {"note": "Fraction = gold contains '/'. Exact sequential 520 for RL (A1). T9 symbolic proxy. WEAK100 eval batched 520 from weak_sft_eval_100_s*.json.",
           "splits": {"fraction": 165, "nonfraction": 355}, "stats": stats_by, "pairs": pairs, "pairs_cot": pairs_cot,
           "rl_only": only, "weak100": weak}
    (HERE / "qwen_rl_c_fraction_breakdown.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# Fraction vs non-fraction breakdown (exact sequential 520; RL + WEAK100)\n",
         "gold 含 `/` = fraction（520 中 165 题；base 97/165=58.79%）；non-fraction 355 题（base 324/355=91.27%）。T9 为符号代理，不是人类忠实度。\n"]
    L.append("## Accuracy by gold type\n")
    rows_t = []
    for t in TAGS:
        a = stats_by[t]
        rows_t.append([t, f"{a['fraction']['correct']}/{a['fraction']['n']} ({100*a['fraction']['acc']:.2f}%)", f"{a['nonfraction']['correct']}/{a['nonfraction']['n']} ({100*a['nonfraction']['acc']:.2f}%)",
                       f"{a['fraction']['strict_support']*100:.2f}%", f"{a['fraction']['first_eq_support']*100:.2f}%", f"{a['nonfraction']['strict_support']*100:.2f}%", f"{a['nonfraction']['first_eq_support']*100:.2f}%"])
    L.append(md_table(["adapter", "fraction (165)", "non-fraction (355)", "frac strict", "frac first-eq", "non strict", "non first-eq"], rows_t))
    L.append("## Paired RL vs base by gold type (bootstrap 95% CI; McNemar; Holm 3 seeds / Holm 6 = 3 seeds x 2 splits)\n")
    rows_t = []
    for g, seeds in SEEDS.items():
        for s in seeds:
            for name in ("fraction", "nonfraction"):
                x = pairs[g][s][name]
                rows_t.append([g, s, name, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm6"))])
    L.append(md_table(["group", "seed", "split", "n", "base->RL", "delta", "CI", "base-only/RL-only", "McNemar p", "Holm p (3)", "Holm p (6)"], rows_t))
    L.append("## 3-seed means by gold type\n")
    rows_t = []
    for g, seeds in SEEDS.items():
        for name in ("fraction", "nonfraction"):
            b = stats_by["base"][name]
            accs = [stats_by[s][name]["acc"] for s in seeds]
            rows_t.append([g, name, f"{b['correct']}/{b['n']} ({100*b['acc']:.2f}%)", f"{mean(accs)*100:.2f}%", f"{100*(mean(accs)-b['acc']):+.2f}pp", f"{mean([stats_by[s][name]['correct'] for s in seeds]):.2f}"])
    L.append(md_table(["group", "split", "base", "mean RL acc", "mean delta", "mean RL correct"], rows_t))
    L.append("## T9 by gold type (RL vs base)\n")
    rows_t = []
    for g, seeds in SEEDS.items():
        for s in seeds:
            for name in ("fraction", "nonfraction"):
                for k in ("strict_support", "first_eq_support", "answer_ok"):
                    x = pairs_cot[g][s][name][k]
                    rows_t.append([g, s, name, k, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append(md_table(["group", "seed", "split", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p (3)"], rows_t))
    L.append("## RL-only-correct / base-only rows by gold type\n")
    rows_t = []
    for g, seeds in SEEDS.items():
        for s in seeds:
            x = only[g][s]
            rows_t.append([g, s, x["rl_only_n"], x["rl_only_fraction"], x["rl_only_nonfraction"], x["base_only_n"], x["base_only_fraction"], x["base_only_nonfraction"], f"{100*x['rl_only_fraction_strict']:.1f}%", f"{100*x['rl_only_fraction_first_eq']:.1f}%"])
    L.append(md_table(["group", "seed", "RL-only n", "RL-only frac", "RL-only nonfrac", "base-only n", "base-only frac", "base-only nonfrac", "RL-only frac strict", "RL-only frac first-eq"], rows_t))
    L.append("## WEAK100 (100-step SFT) by gold type (eval batched 520)\n")
    rows_t = []
    for t, x in weak["eval_batched"].items():
        rows_t.append([t, f"{x['total']}/520", f"{x['fraction_correct']}/{x['fraction_n']} ({100*x['fraction_correct']/x['fraction_n']:.2f}%)", f"{x['nonfraction_correct']}/{x['nonfraction_n']} ({100*x['nonfraction_correct']/x['nonfraction_n']:.2f}%)"])
    L.append(md_table(["adapter", "520 total (eval batched)", "fraction", "non-fraction"], rows_t))
    L.append(f"- WEAK100 training-final reported: s0 477, s1 485, s2 418 (mean 460/520=88.46%); eval batched: s0 477, s1 487, s2 416 (same mean 460/520=88.46%). Breakdown above uses eval batched per-row (s1 +2, s2 −2 vs training final).")
    L.append("- **关键**：WEAK100 的增益几乎全在 fraction（97→153/160/92，mean 135/165=81.82%，+23.03pp）；non-fraction 324→324/327/324（mean 325/355=91.55%，+0.28pp）。")
    (HERE / "qwen_rl_c_fraction_breakdown.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

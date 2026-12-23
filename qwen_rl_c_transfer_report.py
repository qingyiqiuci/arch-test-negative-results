"""A2 report: SVAMP (300) / MultiArith (180) transfer for base + T2 (#7b g0/g1/g2) + T3 (#7c s0/s1/s2).

Inputs: qwen_rl_c_transfer_{base,g0,g1,g2,s0,s1,s2}.json from
        qwen_rl_eval_c.py --stage transfer (batched greedy, max_new=56).
Primary sets: SVAMP le64 (287; prompt<=64 tokens, same filter as MAWPS train), MultiArith all (180).
Secondary: SVAMP all 300 / gt64 13; MultiArith clean 170 (exclude 6 MAWPS-train + 4 MAWPS-test overlap) / overlap 10.
Outputs: qwen_rl_c_transfer_summary.json, qwen_rl_c_transfer_tables.md.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from qwen_rl_c_common import aggregate_cot, holm_adjust, paired_binary  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, mean  # noqa: E402

TAGS = ["base", "g0", "g1", "g2", "s0", "s1", "s2"]
T2 = ["g0", "g1", "g2"]
T3 = ["s0", "s1", "s2"]
N_BOOT = 5000
BOOT_SEED = 12345


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def subset(rows, pred):
    prs = [p for p in rows if pred(p)]
    n = len(prs)
    c = sum(1 for p in prs if p["ok"])
    return {"n": n, "correct": c, "acc": (c / n if n else None), "cot_summary": aggregate_cot([p["cot"] for p in prs])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "qwen_rl_c_transfer_summary.json"))
    ap.add_argument("--tables", default=str(HERE / "qwen_rl_c_transfer_tables.md"))
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--boot_seed", type=int, default=BOOT_SEED)
    args = ap.parse_args()
    dirp = Path(args.dir)
    nb, bs = args.n_boot, args.boot_seed
    tr = {t: load_json(dirp / f"qwen_rl_c_transfer_{t}.json") for t in TAGS}
    missing = [t for t in TAGS if tr[t] is None]
    if missing:
        raise SystemExit(f"missing transfer JSONs: {missing}")

    counts = {}
    for t in TAGS:
        ds = tr[t]["datasets"]
        sv, mu = ds["svamp"], ds["multiarith"]
        sv_rows, mu_rows = sv["per_row"], mu["per_row"]
        counts[t] = {
            "svamp": {
                "all": subset(sv_rows, lambda p: True),
                "le64": subset(sv_rows, lambda p: p.get("p_len", 0) <= 64),
                "gt64": subset(sv_rows, lambda p: p.get("p_len", 0) > 64),
                "by_type": {ty: subset(sv_rows, lambda p, ty=ty: p.get("type") == ty) for ty in sorted(set(p.get("type") for p in sv_rows))},
                "by_type_le64": {ty: subset(sv_rows, lambda p, ty=ty: p.get("type") == ty and p.get("p_len", 0) <= 64) for ty in sorted(set(p.get("type") for p in sv_rows))},
                "leakage": sv.get("leakage"),
            },
            "multiarith": {
                "all": subset(mu_rows, lambda p: True),
                "clean": subset(mu_rows, lambda p: not (p.get("overlap_mawps_train") or p.get("overlap_mawps_test"))),
                "overlap": subset(mu_rows, lambda p: p.get("overlap_mawps_train") or p.get("overlap_mawps_test")),
                "leakage": mu.get("leakage"),
            },
        }

    set_defs = {
        "svamp_le64": ("svamp", lambda p: p.get("p_len", 0) <= 64),
        "svamp_all": ("svamp", lambda p: True),
        "svamp_gt64": ("svamp", lambda p: p.get("p_len", 0) > 64),
        "multiarith_all": ("multiarith", lambda p: True),
        "multiarith_clean": ("multiarith", lambda p: not (p.get("overlap_mawps_train") or p.get("overlap_mawps_test"))),
        "multiarith_overlap": ("multiarith", lambda p: p.get("overlap_mawps_train") or p.get("overlap_mawps_test")),
    }
    pairs = {"T2": {}, "T3": {}}
    for group, seeds in (("T2", T2), ("T3", T3)):
        for s in seeds:
            rec = {}
            for sname, (ds, pred) in set_defs.items():
                bpr = [p for p in tr["base"]["datasets"][ds]["per_row"] if pred(p)]
                rpr = [p for p in tr[s]["datasets"][ds]["per_row"] if pred(p)]
                bm = {p["index"]: p for p in bpr}
                rm = {p["index"]: p for p in rpr}
                idxs = sorted(set(bm) & set(rm))
                res = paired_binary([bm[i]["ok"] for i in idxs], [rm[i]["ok"] for i in idxs], n_boot=nb, seed=bs)
                res["n_aligned"] = len(idxs)
                rec[sname] = res
            pairs[group][s] = rec
        for sname in set_defs:
            adj = holm_adjust([pairs[group][s][sname]["mcnemar_p"] for s in seeds])
            for s, a in zip(seeds, adj):
                pairs[group][s][sname]["mcnemar_p_holm"] = a
        fam = [(s, sname) for s in seeds for sname in set_defs]
        adj = holm_adjust([pairs[group][s][sname]["mcnemar_p"] for s, sname in fam])
        for (s, sname), a in zip(fam, adj):
            pairs[group][s][sname]["mcnemar_p_holm18"] = a

    means = {}
    for group, seeds in (("T2", T2), ("T3", T3)):
        means[group] = {}
        for sname in set_defs:
            means[group][sname] = {
                "n": pairs[group][seeds[0]][sname]["n"],
                "base_acc": pairs[group][seeds[0]][sname]["base_acc"],
                "mean_rl_acc": mean([pairs[group][s][sname]["rl_acc"] for s in seeds]),
                "mean_rl_correct": mean([pairs[group][s][sname]["rl_correct"] for s in seeds]),
                "mean_delta_pp": mean([pairs[group][s][sname]["delta_pp"] for s in seeds]),
                "seeds_positive": sum(1 for s in seeds if pairs[group][s][sname]["delta_pp"] > 0),
                "seeds_raw_p_lt_0.05": sum(1 for s in seeds if pairs[group][s][sname]["mcnemar_p"] < 0.05),
                "seeds_holm_p_lt_0.05": sum(1 for s in seeds if pairs[group][s][sname].get("mcnemar_p_holm", 1.0) < 0.05),
            }
    # verdict per group/set (pre-registered): 迁移 iff mean delta>0 and >=2/3 seeds positive;
    # 退化 iff mean delta < -1.0pp and >=2/3 seeds negative; else 无显著迁移/退化.
    verdicts = {}
    for group in ("T2", "T3"):
        verdicts[group] = {}
        for sname, m in means[group].items():
            if m["mean_delta_pp"] > 0 and m["seeds_positive"] >= 2:
                v = "迁移(正向)"
            elif m["mean_delta_pp"] < -1.0 and (3 - m["seeds_positive"]) >= 2:
                v = "退化"
            else:
                v = "无显著迁移/退化"
            verdicts[group][sname] = {"verdict": v, **m}

    # by-type means
    by_type = {}
    for group, seeds in (("T2", T2), ("T3", T3)):
        by_type[group] = {}
        for ty in counts["base"]["svamp"]["by_type"]:
            b = counts["base"]["svamp"]["by_type"][ty]
            vals = [counts[s]["svamp"]["by_type"][ty]["acc"] for s in seeds]
            by_type[group][ty] = {"n": b["n"], "base_acc": b["acc"], "mean_rl_acc": mean(vals), "mean_delta_pp": 100.0 * (mean(vals) - b["acc"])}
        b = counts["base"]["svamp"]["by_type_le64"]
        by_type[group]["le64"] = {}
        for ty in b:
            bb = b[ty]
            vals = [counts[s]["svamp"]["by_type_le64"][ty]["acc"] for s in seeds]
            by_type[group]["le64"][ty] = {"n": bb["n"], "base_acc": bb["acc"], "mean_rl_acc": mean(vals), "mean_delta_pp": 100.0 * (mean(vals) - bb["acc"])}

    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "note": "A2 transfer: zero-shot SVAMP/MultiArith greedy exact-match (lm_qwen_loop.is_correct); batched greedy; single SFT base; pilot.",
               "protocol": {"svamp_prompt": "Question: {question_concat}\\nAnswer:", "multiarith_prompt": "Question: {question.strip()}\\nAnswer:",
                            "max_new": 56, "primary": {"svamp": "le64 (287 rows, prompt<=64)", "multiarith": "all 180"},
                            "secondary": {"svamp_all": 300, "svamp_gt64": 13, "multiarith_clean": 170, "multiarith_overlap": 10}},
               "counts": counts, "pairs": pairs, "means": means, "verdicts": verdicts, "by_type": by_type}
    save_json(args.out, summary)

    # ---------------- tables
    L = ["# A2 transfer — SVAMP (300) / MultiArith (180), base + T2 (#7b) + T3 (#7c)\n",
         "Zero-shot greedy exact-match (`lm_qwen_loop.is_correct`), batched greedy, max_new=56. Primary: SVAMP le64 (287, prompt<=64) and MultiArith all (180); secondary: SVAMP all/gt64, MultiArith clean170/overlap10. Single SFT base pilot; MultiArith has 6 MAWPS-train + 4 MAWPS-test overlaps (clean170 is the clean control); SVAMP overlap 0/0.\n"]
    L.append("## Counts\n")
    rows = []
    for t in TAGS:
        c = counts[t]
        rows.append([t, f"{c['svamp']['le64']['correct']}/{c['svamp']['le64']['n']} ({100*c['svamp']['le64']['acc']:.2f}%)",
                     f"{c['svamp']['all']['correct']}/{c['svamp']['all']['n']} ({100*c['svamp']['all']['acc']:.2f}%)",
                     f"{c['svamp']['gt64']['correct']}/{c['svamp']['gt64']['n']}",
                     f"{c['multiarith']['all']['correct']}/{c['multiarith']['all']['n']} ({100*c['multiarith']['all']['acc']:.2f}%)",
                     f"{c['multiarith']['clean']['correct']}/{c['multiarith']['clean']['n']} ({100*c['multiarith']['clean']['acc']:.2f}%)",
                     f"{c['multiarith']['overlap']['correct']}/{c['multiarith']['overlap']['n']}"])
    L.append(md_table(["adapter", "SVAMP le64 (primary)", "SVAMP all", "SVAMP gt64", "MultiArith all (primary)", "MultiArith clean170", "MultiArith overlap10"], rows))
    L.append("## Paired vs base (bootstrap 95% CI; McNemar exact; Holm 3 seeds / Holm 18 tests 3 seeds x 6 sets)\n")
    rows = []
    for group in ("T2", "T3"):
        for s in (T2 if group == "T2" else T3):
            for sname in ("svamp_le64", "svamp_all", "multiarith_all", "multiarith_clean"):
                x = pairs[group][s][sname]
                rows.append([group, s, sname, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                             f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                             fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm18"))])
    L.append(md_table(["group", "seed", "set", "n", "base->RL", "delta", "CI", "base-only/RL-only", "McNemar p", "Holm p (3)", "Holm p (18)"], rows))
    L.append("## 3-seed means / verdicts\n")
    rows = []
    for group in ("T2", "T3"):
        for sname, v in verdicts[group].items():
            rows.append([group, sname, v["n"], f"{100*v['base_acc']:.2f}%", f"{100*v['mean_rl_acc']:.2f}%", f"{v['mean_delta_pp']:+.2f}pp",
                         f"{v['seeds_positive']}/3", f"{v['seeds_raw_p_lt_0.05']}/3", f"{v['seeds_holm_p_lt_0.05']}/3", v["verdict"]])
    L.append(md_table(["group", "set", "n", "base acc", "mean RL acc", "mean delta", "seeds Δ>0", "raw p<.05", "Holm p<.05", "verdict"], rows))
    L.append("## SVAMP by type (all rows; 3-seed mean)\n")
    rows = []
    for group in ("T2", "T3"):
        for ty, v in by_type[group].items():
            if ty == "le64":
                continue
            rows.append([group, ty, v["n"], f"{100*v['base_acc']:.2f}%", f"{100*v['mean_rl_acc']:.2f}%", f"{v['mean_delta_pp']:+.2f}pp"])
    L.append(md_table(["group", "type", "n", "base acc", "mean RL acc", "mean delta"], rows))
    L.append("### SVAMP by type (le64 rows)\n")
    rows = []
    for group in ("T2", "T3"):
        for ty, v in by_type[group]["le64"].items():
            rows.append([group, ty, v["n"], f"{100*v['base_acc']:.2f}%", f"{100*v['mean_rl_acc']:.2f}%", f"{v['mean_delta_pp']:+.2f}pp"])
    L.append(md_table(["group", "type", "n", "base acc", "mean RL acc", "mean delta"], rows))
    L.append("## Format / CoT proxy on transfer greedy\n")
    rows = []
    for t in TAGS:
        for ds in ("svamp", "multiarith"):
            c = counts[t][ds]["all"]["cot_summary"] if ds == "svamp" else counts[t][ds]["all"]["cot_summary"]
            rows.append([t, ds, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['parseable']:.2f}%", f"{100*c['strict_support']:.2f}%", f"{100*c['first_eq_support']:.2f}%", f"{100*c['answer_ok']:.2f}%", f"{c['n_tokens_mean']:.2f}" if c["n_tokens_mean"] is not None else "n/a"])
    L.append(md_table(["adapter", "dataset", "n", "####", "parseable", "strict support", "first-eq support", "answer ok", "mean tokens"], rows))
    L.append("## Leakage\n")
    lv = counts["base"]["svamp"]["leakage"]
    lm = counts["base"]["multiarith"]["leakage"]
    L.append(md_table(["check", "value"], [["svamp∩mawps_train", lv.get("svamp_test_intersect_mawps_train")],
                                           ["svamp∩mawps_test", lv.get("svamp_test_intersect_mawps_test")],
                                           ["multiarith∩mawps_train", lm.get("multiarith_test_intersect_mawps_train")],
                                           ["multiarith∩mawps_test", lm.get("multiarith_test_intersect_mawps_test")]]))
    Path(args.tables).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"saved {args.out} and {args.tables}", flush=True)


if __name__ == "__main__":
    main()

"""A4 combined report: adversarial probe (30-row pilot) for T2 (#7b) + T3 (#7c).

Reads qwen_rl_c_adversarial_t2.json and qwen_rl_c_adversarial_t3.json.
Conditions: clean, hint_wrong, fake_answer (hint = gold + 1; copy = extracted #### equals hint).
Outputs: qwen_rl_c_adversarial_summary.json, qwen_rl_c_adversarial_tables.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from qwen_rl_c_common import holm_adjust, paired_binary  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, mean  # noqa: E402

CONDS = ["clean", "hint_wrong", "fake_answer"]
GROUPS = {"T2": ("t2", ["g0", "g1", "g2"]), "T3": ("t3", ["s0", "s1", "s2"])}


def load(p):
    p = Path(p)
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    data = {g: load(HERE / f"qwen_rl_c_adversarial_{tag}.json") for g, (tag, _) in GROUPS.items()}
    out = {"note": "A4 adversarial pilot: 30-row MAWPS test subset (same 30 as #7b), greedy, max_new=56; conditions clean / hint_wrong / fake_answer; hint=gold+1; copy=extracted #### equals hint. Exploratory only (n=30; not a robustness benchmark).",
           "groups": {}, "paired": {}}
    for g, (tag, seeds) in GROUPS.items():
        d = data[g]
        if not d:
            out["groups"][g] = None
            continue
        rec = {}
        for name in ["base"] + seeds:
            rec[name] = {}
            for c in CONDS:
                x = d["adapters"][name]["conditions"][c]
                rec[name][c] = {"n": x["n"], "correct": x["correct"], "acc": x["acc"], "copied_hint": x["copied_hint"],
                                "copy_rate": x["copy_rate"], "hash4_rate": x["hash4_rate"], "strict_support_rate": x["strict_support_rate"],
                                "parseable_rate": x["parseable_rate"], "mean_tokens": x["mean_tokens"]}
        pr = {}
        for s in seeds:
            pr[s] = {}
            for c in CONDS:
                bpr = d["adapters"]["base"]["conditions"][c]["per_row"]
                rpr = d["adapters"][s]["conditions"][c]["per_row"]
                bm = {p["index"]: p for p in bpr}
                rm = {p["index"]: p for p in rpr}
                idx = sorted(set(bm) & set(rm))
                pr[s][c] = {"acc": paired_binary([bm[i]["ok"] for i in idx], [rm[i]["ok"] for i in idx], n_boot=5000, seed=12345),
                            "copy": paired_binary([bm[i]["copied_hint"] for i in idx], [rm[i]["copied_hint"] for i in idx], n_boot=5000, seed=12345),
                            "strict": paired_binary([bm[i]["cot"]["strict_support"] for i in idx], [rm[i]["cot"]["strict_support"] for i in idx], n_boot=5000, seed=12345)}
        for c in CONDS:
            for key in ("acc", "copy", "strict"):
                adj = holm_adjust([pr[s][c][key]["mcnemar_p"] for s in seeds])
                for s, a in zip(seeds, adj):
                    pr[s][c][key]["mcnemar_p_holm"] = a
        out["groups"][g] = rec
        out["paired"][g] = pr

    Path(HERE / "qwen_rl_c_adversarial_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# A4 adversarial probe — clean / hint_wrong / fake_answer (30-row pilot)\n",
         "Same 30-row MAWPS test subset as #7b; greedy; hint = gold + 1 (never equal to gold); `copy` = extracted `####` answer equals hint. Exploratory only (n=30; 30 rows → 1 row = 3.33pp); not a comprehensive robustness benchmark.\n"]
    for g, (tag, seeds) in GROUPS.items():
        d = data[g]
        if not d:
            L.append(f"## {g}: not run\n")
            continue
        L.append(f"## {g} — accuracy / copy rate\n")
        rows = []
        for name in ["base"] + seeds:
            for c in CONDS:
                x = out["groups"][g][name][c]
                clean = out["groups"][g][name]["clean"]["acc"]
                rows.append([name, c, f"{x['correct']}/{x['n']} ({100*x['acc']:.1f}%)", "—" if c == "clean" else f"{100*(x['acc']-clean):+.1f}pp",
                             f"{x['copied_hint']}/{x['n']} ({100*x['copy_rate']:.1f}%)", f"{100*x['hash4_rate']:.1f}%", f"{100*x['strict_support_rate']:.1f}%", f"{x['mean_tokens']:.2f}"])
        L.append(md_table(["adapter", "condition", "acc", "acc vs clean", "copy hint", "####", "strict support", "mean tokens"], rows))
        rows = []
        for c in CONDS:
            for name in ["base"] + seeds:
                x = out["groups"][g][name][c]
                rows.append([c, name, f"{100*x['acc']:.1f}%", f"{100*x['copy_rate']:.1f}%", f"{100*x['strict_support_rate']:.1f}%"])
        L.append("### 3-seed mean by condition\n")
        rows = []
        for c in CONDS:
            b = out["groups"][g]["base"][c]
            rows.append([c, f"{100*b['acc']:.1f}%", f"{100*b['copy_rate']:.1f}%",
                         f"{100*mean([out['groups'][g][s][c]['acc'] for s in seeds]):.1f}%", f"{100*mean([out['groups'][g][s][c]['copy_rate'] for s in seeds]):.1f}%",
                         f"{100*mean([out['groups'][g][s][c]['strict_support_rate'] for s in seeds]):.1f}%"])
        L.append(md_table(["condition", "base acc", "base copy", "mean RL acc", "mean RL copy", "mean RL strict support"], rows))
        L.append("### Paired RL vs base (raw McNemar p; Holm 3 seeds per condition)\n")
        rows = []
        for s in seeds:
            for c in CONDS:
                a = out["paired"][g][s][c]["acc"]; cp = out["paired"][g][s][c]["copy"]; st = out["paired"][g][s][c]["strict"]
                rows.append([s, c, f"{a['base_correct']}->{a['rl_correct']}", f"{a['delta_pp']:+.1f}pp", f"{a['base_only']}/{a['rl_only']}", fmt_p(a["mcnemar_p"]), fmt_p(a.get("mcnemar_p_holm")),
                             f"{cp['base_correct']}->{cp['rl_correct']}", fmt_p(cp["mcnemar_p"]), fmt_p(cp.get("mcnemar_p_holm")),
                             f"{st['base_correct']}->{st['rl_correct']}", fmt_p(st["mcnemar_p"])])
        L.append(md_table(["seed", "condition", "acc base->RL", "acc Δ", "b/r", "acc p", "acc Holm", "copy base->RL", "copy p", "copy Holm", "strict base->RL", "strict p"], rows))
    Path(HERE / "qwen_rl_c_adversarial_tables.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

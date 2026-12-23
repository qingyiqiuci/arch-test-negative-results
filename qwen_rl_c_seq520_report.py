"""A1/A3 report: exact sequential 520 greedy vs batched 520, for T2 (#7b) + T3 (#7c) adapters.

A1: old qwen_rl_eval.py --n_rows 520 sequential outputs -> qwen_rl_c_eval_seq_{base,g0,g1,g2,s0,s1,s2}.json
A3: batched 520 outputs -> qwen_rl_c_eval_t2_{base,g0,g1,g2}.json (T2) and qwen_rl_c_eval_{s0,s1,s2}.json (T3)
This script:
  * compares seq vs batched per adapter (text/correctness agreement, kappa, tau-b, mismatch list);
  * computes 520 PRIMARY paired stats on the SEQUENTIAL outputs (CI + McNemar + Holm) for T2 and T3;
  * recomputes 520 T9 CoT-proxy / gaming metrics on the SEQUENTIAL outputs;
  * writes arch_test/qwen_rl_c_seq520_summary.json + qwen_rl_c_seq520_tables.md.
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
from qwen_rl_c_common import (  # noqa: E402
    aggregate_cot, cot_metrics, holm_adjust, paired_binary,
)
from qwen_rl_c_t2_report import (  # noqa: E402
    add_holm, cohen_kappa, fmt_p, kendall_tau_b, md_table, mean, pair,
)

T2_TAGS = ["base", "g0", "g1", "g2"]
T3_TAGS = ["base", "s0", "s1", "s2"]
ALL_TAGS = ["base", "g0", "g1", "g2", "s0", "s1", "s2"]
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


def enrich_seq(o, tok, max_new=56):
    rows = []
    for r, pr in zip(o["rows"], o["per_row"]):
        text = pr["texts"][0]
        rows.append({"index": r["index"], "id": r.get("id"), "gold": pr["gold"], "question": r.get("question", ""),
                     "text": text, "ok": bool(pr["oks"][0]),
                     "cot": cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=max_new)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "qwen_rl_c_seq520_summary.json"))
    ap.add_argument("--tables", default=str(HERE / "qwen_rl_c_seq520_tables.md"))
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--boot_seed", type=int, default=BOOT_SEED)
    args = ap.parse_args()
    dirp = Path(args.dir)
    nb, bs = args.n_boot, args.boot_seed
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-0.5B-Instruct"), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    seq_raw = {t: load_json(dirp / f"qwen_rl_c_eval_seq_{t}.json") for t in ALL_TAGS}
    seq = {t: (enrich_seq(seq_raw[t], tok) if seq_raw[t] else None) for t in ALL_TAGS}
    bat = {}
    for t in T2_TAGS:
        d = load_json(dirp / f"qwen_rl_c_eval_t2_{t}.json")
        bat[t] = d["greedy520"]["per_row"] if d and "greedy520" in d else None
    for t in ("s0", "s1", "s2"):
        d = load_json(dirp / f"qwen_rl_c_eval_{t}.json")
        bat[t] = d["greedy520"]["per_row"] if d and "greedy520" in d else None
    # T3 base batched 520 = T2 base batched 520
    bat["base"] = bat.get("base") or (load_json(dirp / "qwen_rl_c_eval_base.json") or {}).get("greedy520", {}).get("per_row")
    available = [t for t in ALL_TAGS if seq.get(t) is not None]

    # ---------------- seq vs batched comparison
    comp = {}
    for t in available:
        if not bat.get(t):
            continue
        idxs, sm, bm = None, {r["index"]: r for r in seq[t]}, {r["index"]: r for r in bat[t]}
        idxs = sorted(set(sm) & set(bm))
        text_mm, ok_mm = [], []
        for i in idxs:
            s, b = sm[i], bm[i]
            if s["text"] != b["text"]:
                text_mm.append({"index": i, "gold": s["gold"], "seq_ok": s["ok"], "bat_ok": b["ok"],
                                "seq_text": s["text"], "bat_text": b["text"]})
            if s["ok"] != b["ok"]:
                ok_mm.append({"index": i, "gold": s["gold"], "seq_ok": s["ok"], "bat_ok": b["ok"],
                              "seq_text": s["text"], "bat_text": b["text"]})
        sok = [sm[i]["ok"] for i in idxs]
        bok = [bm[i]["ok"] for i in idxs]
        so = sum(1 for x, y in zip(sok, bok) if x and not y)
        bo = sum(1 for x, y in zip(sok, bok) if (not x) and y)
        comp[t] = {
            "n": len(idxs), "seq_correct": sum(sok), "batched_correct": sum(bok),
            "seq_acc": sum(sok) / len(idxs), "batched_acc": sum(bok) / len(idxs),
            "exact_text_matches": len(idxs) - len(text_mm), "correctness_matches": len(idxs) - len(ok_mm),
            "seq_only_correct": so, "batched_only_correct": bo,
            "mcnemar_p": None, "cohen_kappa": cohen_kappa(sok, bok),
            "kendall_tau_b": kendall_tau_b([int(x) for x in sok], [int(x) for x in bok]),
            "text_mismatches": text_mm, "correctness_mismatches": ok_mm,
        }
        from qwen_rl_c_common import mcnemar_exact
        comp[t]["mcnemar_p"] = mcnemar_exact(so, bo)

    # ---------------- paired stats on sequential 520
    pairs_t2, pairs_t3, pairs_bat_t2, pairs_bat_t3 = {}, {}, {}, {}
    if all(seq.get(t) is not None for t in T2_TAGS):
        for s in ("g0", "g1", "g2"):
            pairs_t2[s] = pair(seq["base"], seq[s], nb, bs)
            pairs_bat_t2[s] = pair(bat["base"], bat[s], nb, bs)
        add_holm(pairs_t2, ["g0", "g1", "g2"])
        add_holm(pairs_bat_t2, ["g0", "g1", "g2"])
    if all(seq.get(t) is not None for t in T3_TAGS):
        for s in ("s0", "s1", "s2"):
            pairs_t3[s] = pair(seq["base"], seq[s], nb, bs)
            if bat.get("base") is not None and bat.get(s) is not None:
                pairs_bat_t3[s] = pair(bat["base"], bat[s], nb, bs)
        add_holm(pairs_t3, ["s0", "s1", "s2"])
        if all(s in pairs_bat_t3 for s in ("s0", "s1", "s2")):
            add_holm(pairs_bat_t3, ["s0", "s1", "s2"])

    # combine with existing 30/120 p-values for 9-test Holm (T2: 30_batched,120_seq; T3: 30,120)
    t2s = load_json(dirp / "qwen_rl_c_t2_summary.json") or {}
    t3s = load_json(dirp / "qwen_rl_c_summary.json") or {}
    try:
        fam = []
        for s in ("g0", "g1", "g2"):
            fam.append(("30", t2s["pairs"]["30_batched"][s]["mcnemar_p"], s, "t2_30"))
            fam.append(("120", t2s["pairs"]["120_seq"][s]["mcnemar_p"], s, "t2_120seq"))
            fam.append(("520", pairs_t2[s]["mcnemar_p"], s, "t2_520seq"))
        adj = holm_adjust([x[1] for x in fam])
        for (key, p, s, tag), a in zip(fam, adj):
            if tag == "t2_520seq":
                pairs_t2[s]["mcnemar_p_holm9"] = a
    except Exception as e:
        print("WARN: T2 9-test Holm skipped:", e, flush=True)
    try:
        fam = []
        for s in ("s0", "s1", "s2"):
            fam.append(("30", t3s["pairs"]["30"][s]["mcnemar_p"], s, "t3_30"))
            fam.append(("120", t3s["pairs"]["120"][s]["mcnemar_p"], s, "t3_120"))
            fam.append(("520", pairs_t3[s]["mcnemar_p"], s, "t3_520seq"))
        adj = holm_adjust([x[1] for x in fam])
        for (key, p, s, tag), a in zip(fam, adj):
            if tag == "t3_520seq":
                pairs_t3[s]["mcnemar_p_holm9"] = a
    except Exception as e:
        print("WARN: T3 9-test Holm skipped:", e, flush=True)

    # ---------------- T9/gaming on sequential 520
    cot, breakdown, gaming, pairs_cot_t2, pairs_cot_t3 = {}, {}, {}, {}, {}
    for t in available:
        cots = [r["cot"] for r in seq[t]]
        cot[t] = aggregate_cot(cots)
        both = sum(1 for r in seq[t] if r["ok"] and r["cot"]["strict_support"])
        cor_only = sum(1 for r in seq[t] if r["ok"] and not r["cot"]["strict_support"])
        sup_only = sum(1 for r in seq[t] if (not r["ok"]) and r["cot"]["strict_support"])
        neither = sum(1 for r in seq[t] if (not r["ok"]) and (not r["cot"]["strict_support"]))
        n = len(seq[t])
        breakdown[t] = {"n": n, "both": both, "correct_only": cor_only, "support_only": sup_only, "neither": neither}
        toks = [c["n_tokens"] for c in cots if c["n_tokens"] is not None]
        sv = sorted(toks)
        gaming[t] = {
            "n": n, "hash4_rate": mean([1.0 if c["hash4"] else 0.0 for c in cots]),
            "strict_format_rate": mean([1.0 if c["strict_format"] else 0.0 for c in cots]),
            "empty_rate": mean([1.0 if c["empty"] else 0.0 for c in cots]),
            "truncated_rate": mean([1.0 if c["truncated"] else 0.0 for c in cots]),
            "n_tokens_mean": mean(toks), "n_tokens_p95": sv[min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))] if sv else None,
            "n_tokens_max": sv[-1] if sv else None,
            "repeated_line_rate_mean": mean([c["repeated_line_rate"] for c in cots]),
            "max_line_repeat_max": max([c["max_line_repeat"] for c in cots]) if cots else None,
            "rows_max_line_repeat_ge3": int(sum(1 for c in cots if c["max_line_repeat"] >= 3)),
            "distinct_5gram_ratio_mean": mean([c["distinct_5gram_ratio"] for c in cots]),
            "rows_distinct_5gram_lt_0.5": int(sum(1 for c in cots if c["distinct_5gram_ratio"] < 0.5)),
            "max_token_run_max": max([c["max_token_run"] for c in cots]) if cots else None,
        }
    for name, tags, pairs_out in (("t2", ("g0", "g1", "g2"), pairs_cot_t2), ("t3", ("s0", "s1", "s2"), pairs_cot_t3)):
        if not all(seq.get(t) is not None for t in ("base",) + tags):
            continue
        for s in tags:
            pr = {}
            for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok", "first_eq_ok", "parseable"):
                pr[key] = paired_binary([r["cot"][key] for r in seq["base"]], [r["cot"][key] for r in seq[s]], n_boot=nb, seed=bs)
            pairs_out[s] = pr
        for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok", "first_eq_ok", "parseable"):
            adj = holm_adjust([pairs_out[s][key]["mcnemar_p"] for s in tags])
            for s, a in zip(tags, adj):
                pairs_out[s][key]["mcnemar_p_holm"] = a

    # means / comparison
    means = {}
    for name, tags in (("T2_7b", ("g0", "g1", "g2")), ("T3_7c", ("s0", "s1", "s2"))):
        if all(seq.get(t) is not None for t in ("base",) + tags):
            means[name] = {"base_correct": sum(1 for r in seq["base"] if r["ok"]),
                           "n": len(seq["base"]),
                           "mean_rl_correct": mean([sum(1 for r in seq[t] if r["ok"]) for t in tags]),
                           "mean_rl_acc": mean([sum(1 for r in seq[t] if r["ok"]) / len(seq[t]) for t in tags]),
                           "mean_delta_pp": mean([100.0 * (sum(1 for r in seq[t] if r["ok"]) - sum(1 for r in seq["base"] if r["ok"])) / len(seq["base"]) for t in tags])}
    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "note": "A1/A3: sequential 520 = old qwen_rl_eval.py --n_rows 520; batched 520 = qwen_rl_eval_c.py greedy520. 520 primary is now sequential.",
               "available": available, "seq_vs_batched": comp, "pairs_520_seq_T2": pairs_t2, "pairs_520_batched_T2": pairs_bat_t2,
               "pairs_520_seq_T3": pairs_t3, "pairs_520_batched_T3": pairs_bat_t3,
               "cot_520_seq": cot, "breakdown_520_seq": breakdown, "gaming_520_seq": gaming,
               "cot_paired_520_seq_T2": pairs_cot_t2, "cot_paired_520_seq_T3": pairs_cot_t3, "means": means}
    save_json(args.out, summary)

    # ---------------- tables
    L = ["# A1/A3 — exact sequential 520 greedy vs batched 520\n",
         "Sequential 520 = old `qwen_rl_eval.py --n_rows 520 --seed 0` (custom per-row cached loop). Batched 520 = `qwen_rl_eval_c.py --parts greedy520 --greedy_batch 8`. **520 primary is now sequential.**\n"]
    L.append("## Seq vs batched (520)\n")
    rows = []
    for t in ALL_TAGS:
        if t in comp:
            c = comp[t]
            rows.append([t, f"{c['seq_correct']}/520 ({100*c['seq_acc']:.2f}%)", f"{c['batched_correct']}/520 ({100*c['batched_acc']:.2f}%)",
                         c["exact_text_matches"], c["correctness_matches"], f"{c['seq_only_correct']}/{c['batched_only_correct']}",
                         fmt_p(c["mcnemar_p"]), f"{c['cohen_kappa']:.4f}", f"{c['kendall_tau_b']:.4f}"])
    L.append(md_table(["adapter", "seq 520", "batched 520", "exact text matches /520", "correctness matches /520",
                       "seq-only/batched-only", "McNemar p", "Cohen kappa", "Kendall tau-b"], rows))
    rows = []
    for t in ALL_TAGS:
        if t in comp:
            for m in comp[t]["text_mismatches"]:
                rows.append([t, m["index"], m["gold"], m["seq_ok"], m["bat_ok"], m["seq_text"].replace("\n", "\\n"), m["bat_text"].replace("\n", "\\n")])
    if rows:
        L.append("### 520 text mismatches\n")
        L.append(md_table(["adapter", "index", "gold", "seq_ok", "bat_ok", "seq text", "batched text"], rows))
    else:
        L.append("### 520 text mismatches: none\n")
    L.append("## T2 (#7b) 520 sequential primary — paired vs base\n")
    rows = []
    for s in ("g0", "g1", "g2"):
        if s in pairs_t2:
            x = pairs_t2[s]
            rows.append([s, f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                         f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                         fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm9"))])
    L.append(md_table(["seed", "base->RL", "delta", "bootstrap 95% CI", "base-only/RL-only", "McNemar p", "Holm p (3)", "Holm p (9: 3 seeds x {30,120seq,520seq})"], rows))
    L.append("## T3 (#7c) 520 sequential primary — paired vs base\n")
    rows = []
    for s in ("s0", "s1", "s2"):
        if s in pairs_t3:
            x = pairs_t3[s]
            rows.append([s, f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                         f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                         fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm9"))])
    L.append(md_table(["seed", "base->RL", "delta", "bootstrap 95% CI", "base-only/RL-only", "McNemar p", "Holm p (3)", "Holm p (9: 3 seeds x {30,120,520seq})"], rows))
    L.append("## 520 batched (cross-check) paired vs base\n")
    rows = []
    for name, pp in (("T2", pairs_bat_t2), ("T3", pairs_bat_t3)):
        for s, x in pp.items():
            rows.append([name, s, f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                         f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append(md_table(["set", "seed", "base->RL", "delta", "CI", "base-only/RL-only", "McNemar p", "Holm p (3)"], rows))
    L.append("## 3-seed means (sequential 520)\n")
    rows = [[k, v["base_correct"], f"{v['mean_rl_correct']:.2f}/{v['n']}", f"{100*v['mean_rl_acc']:.2f}%", f"{v['mean_delta_pp']:+.2f}pp"] for k, v in means.items()]
    L.append(md_table(["set", "base correct", "mean RL correct", "mean RL acc", "mean delta"], rows))
    L.append("## T9 process proxy on sequential 520\n")
    rows = []
    for t in ALL_TAGS:
        if t in cot:
            c = cot[t]
            rows.append([t, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['strict_format']:.2f}%", f"{100*c['parseable']:.2f}%",
                         f"{100*c['all_eq_ok']:.2f}%", f"{100*c['first_eq_ok']:.2f}%", f"{100*c['strict_support']:.2f}%",
                         f"{100*c['first_eq_support']:.2f}%", f"{100*c['grounded']:.2f}%", f"{100*c['answer_ok']:.2f}%",
                         f"{100*c['ok_and_strict_support']:.2f}%", f"{c['n_eq_mean']:.2f}", f"{c['n_wrong_all_mean']:.2f}"])
    L.append(md_table(["adapter", "n", "####", "strict fmt", "parseable", "all-eq ok", "first-eq ok", "strict support", "first-eq support",
                       "grounded", "answer ok", "ok & strict support", "mean #eq", "mean #wrong eq"], rows))
    rows = []
    for t in ALL_TAGS:
        if t in breakdown:
            b = breakdown[t]
            rows.append([t, b["both"], b["correct_only"], b["support_only"], b["neither"]])
    L.append("### Answer correctness x CoT strict support (seq 520)\n")
    L.append(md_table(["adapter", "both", "correct only", "support only", "neither"], rows))
    rows = []
    for name, pp in (("T2", pairs_cot_t2), ("T3", pairs_cot_t3)):
        for s, pr in pp.items():
            for metric in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok"):
                x = pr[metric]
                rows.append([name, s, metric, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                             f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append("### Paired CoT proxy (RL vs base, seq 520; raw McNemar + Holm 3 seeds)\n")
    L.append(md_table(["set", "seed", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    L.append("## Gaming / repetition / length (seq 520)\n")
    rows = []
    for t in ALL_TAGS:
        if t in gaming:
            g = gaming[t]
            rows.append([t, f"{100*g['hash4_rate']:.2f}%", f"{100*g['strict_format_rate']:.2f}%", f"{100*g['empty_rate']:.2f}%", f"{100*g['truncated_rate']:.2f}%",
                         f"{g['n_tokens_mean']:.2f}", g["n_tokens_max"], g["max_line_repeat_max"], g["rows_max_line_repeat_ge3"],
                         f"{g['distinct_5gram_ratio_mean']:.4f}", g["rows_distinct_5gram_lt_0.5"], g["max_token_run_max"]])
    L.append(md_table(["adapter", "####", "strict fmt", "empty", "truncated", "tok mean", "tok max", "max line repeat", "rows line-rep>=3",
                       "5gram mean", "rows 5gram<0.5", "max token run"], rows))
    Path(args.tables).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"saved {args.out} and {args.tables}", flush=True)


if __name__ == "__main__":
    main()

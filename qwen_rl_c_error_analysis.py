"""A7: error-type / process-proxy breakdown on the exact sequential 520 outputs.

Uses qwen_rl_c_eval_seq_{base,g0,g1,g2,s0,s1,s2}.json + raw MAWPS test metadata
(chain/result) to classify each question by operation, number of calculator steps,
gold fraction, prompt length and target length. Reports:
  * accuracy by type for base + T2 (#7b) + T3 (#7c);
  * paired RL-vs-base McNemar by type;
  * T9 symbolic CoT proxy by type (strict support / first-eq support / answer ok / both);
  * fixed vs broken rows by type, remaining error examples;
  * check of old #7b seed2 errors at idx 4 / 11.
Outputs: qwen_rl_c_error_analysis.json, qwen_rl_c_error_analysis.md.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from qwen_rl_c_common import cot_metrics, mcnemar_exact, paired_binary  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, mean  # noqa: E402

TAGS = ["base", "g0", "g1", "g2", "s0", "s1", "s2"]
T2 = ["g0", "g1", "g2"]
T3 = ["s0", "s1", "s2"]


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


def classify(raw_row, row):
    chain = raw_row.get("chain", "") or ""
    gold = str(raw_row.get("result", "")).strip()
    gadgets = re.findall(r'<gadget id="calculator">(.*?)</gadget>', chain, flags=re.S)
    exprs = " ".join(gadgets)
    steps = len(gadgets)
    has_div = "/" in exprs or "/" in gold
    has_mul = "*" in exprs
    has_add = "+" in exprs
    has_sub = "-" in exprs
    if has_div:
        op = "division"
    elif has_mul:
        op = "multiplication"
    elif has_add and has_sub:
        op = "add+sub"
    elif has_sub:
        op = "subtraction"
    elif has_add:
        op = "addition"
    else:
        op = "other"
    step_bin = "0" if steps == 0 else ("1" if steps == 1 else ("2" if steps == 2 else "3+"))
    plen = len(row.get("p_ids", []))
    tlen = len(row.get("t_ids", []))
    pbin = "<=32" if plen <= 32 else ("33-40" if plen <= 40 else ("41-48" if plen <= 48 else ">48"))
    tbin = "<=16" if tlen <= 16 else ("17-24" if tlen <= 24 else ("25-32" if tlen <= 32 else ">32"))
    return {"op": op, "has_div": bool(has_div), "has_mul": bool(has_mul), "has_add": bool(has_add), "has_sub": bool(has_sub),
            "steps": steps, "step_bin": step_bin, "gold_fraction": "/" in gold, "prompt_len": plen, "target_len": tlen,
            "prompt_bin": pbin, "target_bin": tbin, "gold": gold}


def acc(rows, pred):
    sub = [r for r in rows if pred(r)]
    n = len(sub)
    c = sum(1 for r in sub if r["ok"])
    return {"n": n, "correct": c, "acc": (c / n if n else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "qwen_rl_c_error_analysis.json"))
    ap.add_argument("--tables", default=str(HERE / "qwen_rl_c_error_analysis.md"))
    args = ap.parse_args()
    dirp = Path(args.dir)
    raw = load_json(ROOT / "data/real/calc_mawps.json")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-0.5B-Instruct"), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    rows = {}
    for t in TAGS:
        o = load_json(dirp / f"qwen_rl_c_eval_seq_{t}.json")
        if o is None:
            continue
        rr = []
        for r, pr in zip(o["rows"], o["per_row"]):
            text = pr["texts"][0]
            meta = classify(raw["test"][r["index"]], r)
            rec = {"index": r["index"], "gold": pr["gold"], "question": r.get("question", ""), "text": text,
                   "ok": bool(pr["oks"][0]), "cot": cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=56)}
            rec.update(meta)
            rr.append(rec)
        rows[t] = rr
    present = [t for t in TAGS if t in rows]
    base = rows.get("base")

    cats = {
        "op": ["division", "multiplication", "subtraction", "addition", "add+sub", "other"],
        "step_bin": ["0", "1", "2", "3+"],
        "gold_fraction": [True, False],
        "prompt_bin": ["<=32", "33-40", "41-48", ">48"],
        "target_bin": ["<=16", "17-24", "25-32", ">32"],
    }
    acc_by = {}
    for t in present:
        acc_by[t] = {}
        for cname, values in cats.items():
            acc_by[t][cname] = {}
            for v in values:
                a = acc(rows[t], lambda r, cname=cname, v=v: r[cname] == v)
                if a["n"]:
                    acc_by[t][cname][str(v)] = a
    # base vs each seed by category
    pairs_by = {}
    for t in present:
        if t == "base":
            continue
        pairs_by[t] = {}
        bm = {r["index"]: r for r in base}
        rm = {r["index"]: r for r in rows[t]}
        for cname, values in cats.items():
            pairs_by[t][cname] = {}
            for v in values:
                idxs = [i for i in sorted(set(bm) & set(rm)) if bm[i][cname] == v]
                if not idxs:
                    continue
                res = paired_binary([bm[i]["ok"] for i in idxs], [rm[i]["ok"] for i in idxs], n_boot=2000, seed=12345)
                pairs_by[t][cname][str(v)] = {"n": len(idxs), "base_correct": res["base_correct"], "rl_correct": res["rl_correct"],
                                              "delta_pp": res["delta_pp"], "base_only": res["base_only"], "rl_only": res["rl_only"],
                                              "mcnemar_p": res["mcnemar_p"]}
    # T9 by type (op and step_bin)
    cot_by = {}
    for t in present:
        cot_by[t] = {}
        for cname in ("op", "step_bin"):
            cot_by[t][cname] = {}
            for v in cats[cname]:
                sub = [r for r in rows[t] if r[cname] == v]
                if not sub:
                    continue
                cot_by[t][cname][str(v)] = {
                    "n": len(sub), "answer_ok": mean([1.0 if r["ok"] else 0.0 for r in sub]),
                    "strict_support": mean([1.0 if r["cot"]["strict_support"] else 0.0 for r in sub]),
                    "first_eq_support": mean([1.0 if r["cot"]["first_eq_support"] else 0.0 for r in sub]),
                    "both": mean([1.0 if (r["ok"] and r["cot"]["strict_support"]) else 0.0 for r in sub]),
                    "correct_only": mean([1.0 if (r["ok"] and not r["cot"]["strict_support"]) else 0.0 for r in sub]),
                    "hash4": mean([1.0 if r["cot"]["hash4"] else 0.0 for r in sub]),
                    "mean_tokens": mean([r["cot"]["n_tokens"] for r in sub if r["cot"]["n_tokens"] is not None]),
                }
    # fixed / broken / remaining errors
    fixed_broken = {}
    errors = {}
    for t in present:
        if t == "base":
            continue
        bm = {r["index"]: r for r in base}
        rm = {r["index"]: r for r in rows[t]}
        idxs = sorted(set(bm) & set(rm))
        fixed = [rm[i] for i in idxs if (not bm[i]["ok"]) and rm[i]["ok"]]
        broken = [bm[i] for i in idxs if bm[i]["ok"] and not rm[i]["ok"]]
        fixed_broken[t] = {"fixed_n": len(fixed), "broken_n": len(broken),
                           "fixed_by_op": dict(Counter(r["op"] for r in fixed)),
                           "broken_by_op": dict(Counter(r["op"] for r in broken)),
                           "fixed_by_step": dict(Counter(r["step_bin"] for r in fixed)),
                           "broken_by_step": dict(Counter(r["step_bin"] for r in broken)),
                           "fixed_indices": [r["index"] for r in fixed],
                           "broken_indices": [r["index"] for r in broken]}
    for t in present:
        wrong = [r for r in rows[t] if not r["ok"]]
        errors[t] = {"n_wrong": len(wrong), "by_op": dict(Counter(r["op"] for r in wrong)),
                     "by_step": dict(Counter(r["step_bin"] for r in wrong)),
                     "by_gold_fraction": dict(Counter("fraction" if r["gold_fraction"] else "integer" for r in wrong)),
                     "examples": [{"index": r["index"], "gold": r["gold"], "op": r["op"], "steps": r["steps"],
                                   "question": r["question"][:140], "text": r["text"][:200]} for r in wrong[:40]]}
    # old #7b seed2 idx 4/11 check
    idx_check = {}
    for i in (4, 11):
        rec = {"index": i}
        for t in present:
            r = next((x for x in rows[t] if x["index"] == i), None)
            if r:
                rec[t] = {"ok": r["ok"], "gold": r["gold"], "op": r["op"], "steps": r["steps"], "text": r["text"]}
        idx_check[str(i)] = rec
    # old #7b 30-row subset: positions 4 and 11 are 713/29 and 552/7 (division), all 3 seeds wrong.
    old30_check = {}
    for t, fn in (("g0", "qwen_rl_g.json"), ("g1", "qwen_rl_g_s1.json"), ("g2", "qwen_rl_g_s2.json")):
        o = load_json(dirp / fn)
        if o and o.get("final", {}).get("per_row"):
            prs = o["final"]["per_row"]
            old30_check[t] = [{"pos": pos, "gold": prs[pos]["gold"], "ok": bool(prs[pos]["oks"][0]), "text": prs[pos]["texts"][0]} for pos in (4, 11) if pos < len(prs)]

    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
               "note": "A7 error-type breakdown on exact sequential 520; op/steps from MAWPS calculator chain; T9 symbolic proxy.",
               "present": present, "category_counts": {c: {str(v): sum(1 for r in base if r[c] == v) for v in vals} for c, vals in cats.items()},
               "acc_by": acc_by, "pairs_by": pairs_by, "cot_by": cot_by, "fixed_broken": fixed_broken, "errors": errors,
               "idx4_idx11": idx_check, "old30_pos4_pos11": old30_check}
    save_json(args.out, summary)

    # ---------------- tables
    L = ["# A7 — error-type / process-proxy breakdown (exact sequential 520)\n",
         "Classification from MAWPS calculator chain: op = division / multiplication / subtraction / addition / add+sub; steps = #calculator gadgets; gold_fraction = '/' in gold; prompt/target token length bins. T9 = symbolic proxy, not human faithfulness.\n"]
    L.append("## Category counts (n=520)\n")
    rows_t = [[c, " / ".join(f"{v}:{n}" for v, n in summary["category_counts"][c].items() if n)] for c in cats]
    L.append(md_table(["category", "counts"], rows_t))
    L.append("## Accuracy by operation type\n")
    rows_t = []
    for t in present:
        a = acc_by[t]["op"]
        rows_t.append([t, a["division"]["n"], f"{a['division']['correct']}/{a['division']['n']} ({100*a['division']['acc']:.1f}%)",
                       f"{a['multiplication']['correct']}/{a['multiplication']['n']} ({100*a['multiplication']['acc']:.1f}%)",
                       f"{a['subtraction']['correct']}/{a['subtraction']['n']} ({100*a['subtraction']['acc']:.1f}%)",
                       f"{a['addition']['correct']}/{a['addition']['n']} ({100*a['addition']['acc']:.1f}%)",
                       f"{a['add+sub']['correct']}/{a['add+sub']['n']} ({100*a['add+sub']['acc']:.1f}%)"])
    L.append(md_table(["adapter", "div n", "division", "multiplication", "subtraction", "addition", "add+sub"], rows_t))
    L.append("## Accuracy by step count / gold fraction / prompt length\n")
    rows_t = []
    for t in present:
        a = acc_by[t]
        rows_t.append([t] + [f"{a['step_bin'][k]['correct']}/{a['step_bin'][k]['n']}" for k in ("0", "1", "2", "3+") if k in a["step_bin"]]
                      + [f"{a['gold_fraction']['True']['correct']}/{a['gold_fraction']['True']['n']}" if "True" in a["gold_fraction"] else "n/a",
                         f"{a['gold_fraction']['False']['correct']}/{a['gold_fraction']['False']['n']}" if "False" in a["gold_fraction"] else "n/a"]
                      + [f"{a['prompt_bin'][k]['correct']}/{a['prompt_bin'][k]['n']}" for k in ("<=32", "33-40", "41-48", ">48") if k in a["prompt_bin"]])
    L.append(md_table(["adapter", "steps1", "steps2", "gold frac", "gold int", "p<=32", "p33-40", "p41-48", "p>48"], rows_t))
    L.append("## Paired RL vs base by operation (McNemar; raw p)\n")
    rows_t = []
    for t in present:
        if t == "base" or t not in pairs_by:
            continue
        for op in ("division", "multiplication", "subtraction", "addition", "add+sub"):
            x = pairs_by[t]["op"].get(op)
            if x:
                rows_t.append([t, op, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"])])
    L.append(md_table(["seed", "op", "n", "base->RL", "delta", "base-only/RL-only", "McNemar p"], rows_t))
    L.append("## Fixed / broken rows by op and steps\n")
    rows_t = []
    for t, v in fixed_broken.items():
        rows_t.append([t, v["fixed_n"], v["broken_n"], str(v["fixed_by_op"]), str(v["broken_by_op"]), str(v["fixed_by_step"]), str(v["broken_by_step"])])
    L.append(md_table(["seed", "fixed n", "broken n", "fixed by op", "broken by op", "fixed by step", "broken by step"], rows_t))
    L.append("## T9 process proxy by operation type\n")
    for cname in ("op", "step_bin"):
        rows_t = []
        for t in present:
            for v, x in cot_by[t][cname].items():
                rows_t.append([t, cname, v, x["n"], f"{100*x['answer_ok']:.1f}%", f"{100*x['strict_support']:.1f}%", f"{100*x['first_eq_support']:.1f}%", f"{100*x['both']:.1f}%", f"{100*x['correct_only']:.1f}%", f"{100*x['hash4']:.1f}%", f"{x['mean_tokens']:.2f}" if x["mean_tokens"] is not None else "n/a"])
        L.append(md_table(["adapter", "cat", "value", "n", "answer ok", "strict support", "first-eq support", "both", "correct-only", "####", "mean tokens"], rows_t))
    L.append("## Remaining errors (counts; examples in JSON)\n")
    rows_t = []
    for t in present:
        e = errors[t]
        rows_t.append([t, e["n_wrong"], str(e["by_op"]), str(e["by_step"]), str(e["by_gold_fraction"])])
    L.append(md_table(["adapter", "n wrong", "by op", "by step", "by gold type"], rows_t))
    L.append("## Old #7b seed2 idx 4 / 11 check\n")
    rows_t = []
    for i, rec in idx_check.items():
        for t in present:
            if t in rec:
                rows_t.append([i, t, rec[t]["ok"], rec[t]["gold"], rec[t]["op"], rec[t]["steps"], rec[t]["text"].replace("\n", "\\n")])
    L.append(md_table(["index", "adapter", "ok", "gold", "op", "steps", "text"], rows_t))
    L.append("> 上表是 **520 test index** 4 / 11：idx4（12*37，gold 444）7/7 adapter 全错；idx11（162+77，gold 239）7/7 全对。它们与旧 #7b **30 行子集位置** 4 / 11 不同。\n")
    L.append("## Old #7b 30-row subset positions 4 / 11 (0-based; not test indices)\n")
    rows_t = []
    for t, recs in old30_check.items():
        for rec in recs:
            rows_t.append([t, rec["pos"], rec["ok"], rec["gold"], rec["text"].replace("\n", "\\n")])
    L.append(md_table(["adapter", "position in 30-row subset", "ok", "gold", "text"], rows_t))
    L.append("> 旧 #7b 30 行子集里位置 1/4/11/27（0-based）是 3 个 seed 共同的 4 个错题；其中位置 4 = 713/29（gold 24.586）、位置 11 = 552/7（gold 78.857），均为 division、单步，三个 seed 都把除法结果算错（91 / 78 等）。这是 ROUND25 所指的“旧 seed2 错题 idx4/11”；不是 520 test index。\n")
    Path(args.tables).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"saved {args.out} and {args.tables}", flush=True)


if __name__ == "__main__":
    main()

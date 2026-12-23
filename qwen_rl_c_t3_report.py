"""#7c T3 compressed report: big-pool + KL/PPO-clip RL, 3 seeds, 30/120 greedy + 120 pass@8.

Scope was compressed by lead (2026-12-22 23:20): no full-520 eval, no transfer.
  * T3 primary endpoint = 120-subset greedy (batched); 30 greedy secondary; 120 pass@8.
  * base eval = T2 base (same SFT adapter, same batched greedy/pass@8 protocol; qwen_rl_c_eval_base.json).
  * RL seeds = qwen_rl_c_eval_s{0,1,2}.json (greedy30, greedy120, pass8_120; no greedy520).
  * training = qwen_rl_c_s{0,1,2}.json; mining = qwen_rl_c_mine.json.
Outputs: arch_test/qwen_rl_c_summary.json, arch_test/qwen_rl_c_tables.md.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from qwen_rl_c_common import (  # noqa: E402
    aggregate_cot, cot_metrics, holm_adjust, normq, paired_binary, paired_continuous, pass_at_k,
)
from qwen_rl_c_t2_report import fmt_p, md_table, mean, pair, add_holm  # noqa: E402
from qwen_rl_c_report import training_summary, leakage_checks  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "qwen_rl_c_summary.json"))
    ap.add_argument("--tables", default=str(HERE / "qwen_rl_c_tables.md"))
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--boot_seed", type=int, default=BOOT_SEED)
    args = ap.parse_args()
    dirp = Path(args.dir)
    nb, bs = args.n_boot, args.boot_seed

    base = load_json(dirp / "qwen_rl_c_eval_base.json")
    seeds = sorted([f.stem[len("qwen_rl_c_eval_"):] for f in dirp.glob("qwen_rl_c_eval_s*.json")],
                   key=lambda t: int(t[1:]) if re.fullmatch(r"s\d+", t) else 999)
    seeds = [t for t in seeds if re.fullmatch(r"s\d+", t)]
    evals = {}
    if base is not None:
        evals["base"] = base
    for t in seeds:
        d = load_json(dirp / f"qwen_rl_c_eval_{t}.json")
        if d and "greedy120" in d and "pass8_120" in d:
            evals[t] = d
    if "base" not in evals:
        raise SystemExit("missing qwen_rl_c_eval_base.json (copy T2 base or run eval base)")
    if not seeds:
        raise SystemExit("no qwen_rl_c_eval_s*.json found")
    train = {}
    for f in sorted(dirp.glob("qwen_rl_c_s*.json")):
        mm = re.fullmatch(r"qwen_rl_c_s(\d+)\.json", f.name)
        if mm:
            train["s" + mm.group(1)] = load_json(f)
    mine = load_json(dirp / "qwen_rl_c_mine.json")
    # training summaries
    training = {t: training_summary(tj, mine) for t, tj in train.items() if tj}
    # leakage (base has greedy30/120/520; T3 RL seeds may not have greedy520)
    leakage = leakage_checks(str(dirp), evals, {}, mine, train)

    # A1/A3: exact sequential 520 (primary) + batched 520 (cross-check)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-0.5B-Instruct"), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    seq520, bat520 = {}, {}
    for t in ["base"] + seeds:
        o = load_json(dirp / f"qwen_rl_c_eval_seq_{t}.json")
        if o:
            rows = []
            for r, pr in zip(o["rows"], o["per_row"]):
                text = pr["texts"][0]
                rows.append({"index": r["index"], "id": r.get("id"), "gold": pr["gold"], "question": r.get("question", ""),
                             "text": text, "ok": bool(pr["oks"][0]),
                             "cot": cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=56)})
            seq520[t] = rows
        else:
            seq520[t] = None
        d = evals[t]
        bat520[t] = d["greedy520"]["per_row"] if "greedy520" in d else None
    p520 = {t: (seq520[t] if seq520[t] is not None else bat520[t]) for t in ["base"] + seeds}
    has520 = all(p520[t] is not None for t in ["base"] + seeds)

    # ---------------- main counts / pairs
    counts = {}
    for t in ["base"] + seeds:
        d = evals[t]
        c = {"30": {"n": d["greedy30"]["n"], "correct": d["greedy30"]["correct"], "acc": d["greedy30"]["acc"]},
             "120": {"n": d["greedy120"]["n"], "correct": d["greedy120"]["correct"], "acc": d["greedy120"]["acc"]},
             "pass8_120": {"pass@k": d["pass8_120"]["pass@k"], "mean_reward": d["pass8_120"]["mean_reward"],
                           "passk_agree": d["pass8_120"].get("passk_agree")}}
        if "greedy520" in d:
            c["520"] = {"n": d["greedy520"]["n"], "correct": d["greedy520"]["correct"], "acc": d["greedy520"]["acc"]}
        if p520[t] is not None:
            c["520_seq"] = {"n": 520, "correct": sum(1 for r in p520[t] if r["ok"]),
                            "acc": sum(1 for r in p520[t] if r["ok"]) / 520.0,
                            "protocol": "sequential" if seq520[t] is not None else "batched_fallback"}
        if bat520[t] is not None:
            c["520_batched"] = {"n": 520, "correct": sum(1 for r in bat520[t] if r["ok"]),
                                "acc": sum(1 for r in bat520[t] if r["ok"]) / 520.0}
        counts[t] = c
    pairs = {"30": {}, "120": {}, "520_seq": {}, "520_batched": {}}
    for s in seeds:
        pairs["30"][s] = pair(evals["base"]["greedy30"]["per_row"], evals[s]["greedy30"]["per_row"], nb, bs)
        pairs["120"][s] = pair(evals["base"]["greedy120"]["per_row"], evals[s]["greedy120"]["per_row"], nb, bs)
        if has520:
            pairs["520_seq"][s] = pair(p520["base"], p520[s], nb, bs)
        if bat520["base"] is not None and bat520[s] is not None:
            pairs["520_batched"][s] = pair(bat520["base"], bat520[s], nb, bs)
    for fam in pairs.values():
        if fam and all(s in fam for s in seeds):
            add_holm(fam, seeds)
    fam6 = [(s, key) for s in seeds for key in ("30", "120")]
    adj = holm_adjust([pairs[key][s]["mcnemar_p"] for s, key in fam6])
    for (s, key), a in zip(fam6, adj):
        pairs[key][s]["mcnemar_p_holm6"] = a
    if has520:
        fam9 = [(s, key) for s in seeds for key in ("30", "120", "520_seq")]
        adj = holm_adjust([pairs[key][s]["mcnemar_p"] for s, key in fam9])
        for (s, key), a in zip(fam9, adj):
            pairs[key][s]["mcnemar_p_holm9"] = a
        fam6b = [(s, key) for s in seeds for key in ("120", "520_seq")]
        adj = holm_adjust([pairs[key][s]["mcnemar_p"] for s, key in fam6b])
        for (s, key), a in zip(fam6b, adj):
            pairs[key][s]["mcnemar_p_holm6"] = a
    passk = {}
    for s in seeds:
        pk = {}
        for k in ("1", "2", "4", "8"):
            bvals = [pass_at_k(sum(p["oks"]), len(p["oks"]), int(k)) for p in evals["base"]["pass8_120"]["per_row"]]
            rvals = [pass_at_k(sum(p["oks"]), len(p["oks"]), int(k)) for p in evals[s]["pass8_120"]["per_row"]]
            pk[k] = paired_continuous(bvals, rvals, n_boot=nb, seed=bs)
        pk["mean_reward"] = paired_continuous([sum(p["oks"]) / len(p["oks"]) for p in evals["base"]["pass8_120"]["per_row"]],
                                              [sum(p["oks"]) / len(p["oks"]) for p in evals[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
        pk["any_correct"] = paired_binary([any(p["oks"]) for p in evals["base"]["pass8_120"]["per_row"]],
                                          [any(p["oks"]) for p in evals[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
        passk[s] = pk
    adj = holm_adjust([passk[s]["any_correct"]["mcnemar_p"] for s in seeds])
    for s, a in zip(seeds, adj):
        passk[s]["any_correct"]["mcnemar_p_holm"] = a
    mean_over = {}
    for key in ("30", "120") + (("520_seq",) if has520 else ()):
        mean_over[key] = {"base_correct": pairs[key][seeds[0]]["base_correct"], "n": pairs[key][seeds[0]]["n"],
                          "base_acc": pairs[key][seeds[0]]["base_acc"],
                          "mean_rl_correct": mean([pairs[key][s]["rl_correct"] for s in seeds]),
                          "mean_rl_acc": mean([pairs[key][s]["rl_acc"] for s in seeds]),
                          "mean_delta_pp": mean([pairs[key][s]["delta_pp"] for s in seeds])}
    if has520 and "520_batched" in pairs and all(s in pairs["520_batched"] for s in seeds):
        mean_over["520_batched"] = {"base_correct": pairs["520_batched"][seeds[0]]["base_correct"], "n": 520,
                                    "base_acc": pairs["520_batched"][seeds[0]]["base_acc"],
                                    "mean_rl_correct": mean([pairs["520_batched"][s]["rl_correct"] for s in seeds]),
                                    "mean_rl_acc": mean([pairs["520_batched"][s]["rl_acc"] for s in seeds]),
                                    "mean_delta_pp": mean([pairs["520_batched"][s]["delta_pp"] for s in seeds])}
    mean_over["pass8_120"] = {k: mean([counts[t]["pass8_120"]["pass@k"][k] for t in seeds]) for k in ("1", "2", "4", "8")}
    # T2/#7b batched reference on 120/30 (from T2 eval JSONs)
    ref = {}
    for tag in ("g0", "g1", "g2"):
        d = load_json(dirp / f"qwen_rl_c_eval_t2_{tag}.json")
        if d:
            ref[tag] = {"30": d["greedy30"]["correct"], "120": d["greedy120"]["correct"],
                        "pass8": d["pass8_120"]["pass@k"]["8"]}
    ref["base_30"] = counts["base"]["30"]["correct"]
    ref["base_120"] = counts["base"]["120"]["correct"]
    ref["base_pass8"] = counts["base"]["pass8_120"]["pass@k"]["8"]

    # ---------------- T9 process proxy on 120 greedy + pass@8
    cot = {"greedy120": {}, "pass8_120": {}, "breakdown": {}, "paired_greedy": {}, "paired_pass8": {}}
    for t in ["base"] + seeds:
        rows = evals[t]["greedy120"]["per_row"]
        cot["greedy120"][t] = aggregate_cot([p["cot"] for p in rows])
        both = sum(1 for p in rows if p["ok"] and p["cot"]["strict_support"])
        cor_only = sum(1 for p in rows if p["ok"] and not p["cot"]["strict_support"])
        sup_only = sum(1 for p in rows if (not p["ok"]) and p["cot"]["strict_support"])
        neither = sum(1 for p in rows if (not p["ok"]) and (not p["cot"]["strict_support"]))
        n = len(rows)
        cot["breakdown"][t] = {"n": n, "both": both, "correct_only": cor_only, "support_only": sup_only, "neither": neither,
                               "both_rate": both / n, "correct_only_rate": cor_only / n,
                               "support_only_rate": sup_only / n, "neither_rate": neither / n}
        p8 = evals[t]["pass8_120"]
        cot["pass8_120"][t] = {"sample": p8["cot_summary"], "any_full_support_rate": p8.get("any_full_support_rate"),
                               "any_first_eq_support_rate": p8.get("any_first_eq_support_rate"),
                               "any_answer_ok_rate": p8.get("any_answer_ok_rate"),
                               "mean_unique_ratio": p8.get("mean_unique_ratio"),
                               "rows_all_identical": p8.get("rows_all_identical"),
                               "rows_lt_all_unique": p8.get("rows_lt_all_unique")}
    for s in seeds:
        pg, p8 = {}, {}
        for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                    "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
            pg[key] = paired_binary([p["cot"][key] for p in evals["base"]["greedy120"]["per_row"]],
                                    [p["cot"][key] for p in evals[s]["greedy120"]["per_row"]], n_boot=nb, seed=bs)
        for key, ck in (("full_support", "full_support_count"), ("first_eq_support", "first_eq_support_count"),
                        ("hash4", "hash4_count"), ("answer_ok", "answer_ok_count")):
            p8[key + "_sample_rate"] = paired_continuous(
                [p[ck] / p["n_samples"] for p in evals["base"]["pass8_120"]["per_row"]],
                [p[ck] / p["n_samples"] for p in evals[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
            p8[key + "_any"] = paired_binary([p[ck] > 0 for p in evals["base"]["pass8_120"]["per_row"]],
                                             [p[ck] > 0 for p in evals[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
        cot["paired_greedy"][s] = pg
        cot["paired_pass8"][s] = p8
    for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
        adj = holm_adjust([cot["paired_greedy"][s][key]["mcnemar_p"] for s in seeds])
        for s, a in zip(seeds, adj):
            cot["paired_greedy"][s][key]["mcnemar_p_holm"] = a
    for key in ("full_support", "first_eq_support", "hash4", "answer_ok"):
        adj = holm_adjust([cot["paired_pass8"][s][key + "_any"]["mcnemar_p"] for s in seeds])
        for s, a in zip(seeds, adj):
            cot["paired_pass8"][s][key + "_any"]["mcnemar_p_holm"] = a

    # A1/A3: 520 sequential T9 proxy
    cot["greedy520_seq"] = {}
    cot["breakdown_520_seq"] = {}
    cot["paired_520_seq"] = {}
    for t in ["base"] + seeds:
        if p520[t] is None:
            continue
        rows = p520[t]
        cot["greedy520_seq"][t] = aggregate_cot([p["cot"] for p in rows])
        both = sum(1 for p in rows if p["ok"] and p["cot"]["strict_support"])
        cor_only = sum(1 for p in rows if p["ok"] and not p["cot"]["strict_support"])
        sup_only = sum(1 for p in rows if (not p["ok"]) and p["cot"]["strict_support"])
        neither = sum(1 for p in rows if (not p["ok"]) and (not p["cot"]["strict_support"]))
        n = len(rows)
        cot["breakdown_520_seq"][t] = {"n": n, "both": both, "correct_only": cor_only, "support_only": sup_only, "neither": neither}
    if has520:
        for s in seeds:
            pr = {}
            for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                        "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
                pr[key] = paired_binary([p["cot"][key] for p in p520["base"]], [p["cot"][key] for p in p520[s]], n_boot=nb, seed=bs)
            cot["paired_520_seq"][s] = pr
        for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                    "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
            adj = holm_adjust([cot["paired_520_seq"][s][key]["mcnemar_p"] for s in seeds])
            for s, a in zip(seeds, adj):
                cot["paired_520_seq"][s][key]["mcnemar_p_holm"] = a

    # ---------------- gaming
    gaming = {"greedy120": {}, "greedy520_seq": {}, "pass8_120": {}, "length_vs_correct": {}, "format_gain": {}}
    for t in ["base"] + seeds:
        cots = [p["cot"] for p in evals[t]["greedy120"]["per_row"]]
        toks = [c["n_tokens"] for c in cots if c["n_tokens"] is not None]
        sv = sorted(toks)
        gaming["greedy120"][t] = {
            "n": len(cots), "hash4_rate": mean([1.0 if c["hash4"] else 0.0 for c in cots]),
            "strict_format_rate": mean([1.0 if c["strict_format"] else 0.0 for c in cots]),
            "empty_rate": mean([1.0 if c["empty"] else 0.0 for c in cots]),
            "truncated_rate": mean([1.0 if c["truncated"] else 0.0 for c in cots]),
            "n_tokens_mean": mean(toks), "n_tokens_p95": sv[min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))] if sv else None,
            "n_tokens_max": sv[-1] if sv else None,
            "repeated_line_rate_mean": mean([c["repeated_line_rate"] for c in cots]),
            "max_line_repeat_max": max([c["max_line_repeat"] for c in cots]) if cots else None,
            "rows_max_line_repeat_ge3": int(sum(1 for c in cots if c["max_line_repeat"] >= 3)),
            "distinct_5gram_ratio_mean": mean([c["distinct_5gram_ratio"] for c in cots]),
            "distinct_5gram_ratio_min": min([c["distinct_5gram_ratio"] for c in cots]) if cots else None,
            "rows_distinct_5gram_lt_0.5": int(sum(1 for c in cots if c["distinct_5gram_ratio"] < 0.5)),
            "max_token_run_max": max([c["max_token_run"] for c in cots]) if cots else None}
        cor = [c["n_tokens"] for c in cots if c["answer_ok"] and c["n_tokens"] is not None]
        wro = [c["n_tokens"] for c in cots if (not c["answer_ok"]) and c["n_tokens"] is not None]
        gaming["length_vs_correct"][t] = {"n_correct": len(cor), "n_wrong": len(wro),
                                          "mean_tokens_correct": mean(cor), "mean_tokens_wrong": mean(wro)}
        p8 = evals[t]["pass8_120"]
        gaming["pass8_120"][t] = {"n": p8["n"], "mean_unique_ratio": p8.get("mean_unique_ratio"),
                                  "rows_all_identical": p8.get("rows_all_identical"),
                                  "rows_lt_all_unique": p8.get("rows_lt_all_unique"),
                                  "sample_hash4_rate": p8["cot_summary"].get("hash4"),
                                  "sample_truncated_rate": p8["cot_summary"].get("truncated"),
                                  "sample_mean_tokens": p8["cot_summary"].get("n_tokens_mean")}
    for s in seeds:
        bm = {p["index"]: p for p in evals["base"]["greedy120"]["per_row"]}
        rm = {p["index"]: p for p in evals[s]["greedy120"]["per_row"]}
        idxs = sorted(set(bm) & set(rm))
        rl_only = [rm[i] for i in idxs if (not bm[i]["ok"]) and rm[i]["ok"]]
        base_only = [bm[i] for i in idxs if bm[i]["ok"] and not rm[i]["ok"]]
        gaming["format_gain"][s] = {
            "rl_only_correct_n": len(rl_only),
            "rl_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in rl_only]),
            "rl_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in rl_only]),
            "rl_only_first_eq_support_rate": mean([1.0 if p["cot"]["first_eq_support"] else 0.0 for p in rl_only]),
            "base_only_correct_n": len(base_only),
            "base_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in base_only]),
            "base_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in base_only]),
        }
    for t in ["base"] + seeds:
        if p520[t] is None:
            continue
        cots = [p["cot"] for p in p520[t]]
        toks = [c["n_tokens"] for c in cots if c["n_tokens"] is not None]
        sv = sorted(toks)
        gaming["greedy520_seq"][t] = {
            "n": len(cots), "hash4_rate": mean([1.0 if c["hash4"] else 0.0 for c in cots]),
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
        cor = [c["n_tokens"] for c in cots if c["answer_ok"] and c["n_tokens"] is not None]
        wro = [c["n_tokens"] for c in cots if (not c["answer_ok"]) and c["n_tokens"] is not None]
        gaming["length_vs_correct"]["520_seq:" + t] = {"n_correct": len(cor), "n_wrong": len(wro),
                                                       "mean_tokens_correct": mean(cor), "mean_tokens_wrong": mean(wro)}
    if has520:
        for s in seeds:
            bm = {p["index"]: p for p in p520["base"]}
            rm = {p["index"]: p for p in p520[s]}
            idxs = sorted(set(bm) & set(rm))
            rl_only = [rm[i] for i in idxs if (not bm[i]["ok"]) and rm[i]["ok"]]
            base_only = [bm[i] for i in idxs if bm[i]["ok"] and not rm[i]["ok"]]
            gaming["format_gain"]["520_seq:" + s] = {
                "rl_only_correct_n": len(rl_only),
                "rl_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in rl_only]),
                "rl_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in rl_only]),
                "rl_only_first_eq_support_rate": mean([1.0 if p["cot"]["first_eq_support"] else 0.0 for p in rl_only]),
                "base_only_correct_n": len(base_only),
                "base_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in base_only]),
                "base_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in base_only]),
            }

    # ---------------- verdict (A1/A3: primary = 520 sequential when available, else 120)
    if has520:
        primary = "520_seq"
        d_primary = mean_over["520_seq"]["mean_delta_pp"]
        pset = pairs["520_seq"]
    else:
        primary = "120"
        d_primary = mean_over["120"]["mean_delta_pp"]
        pset = pairs["120"]
    pos = sum(1 for s in seeds if pset[s]["delta_pp"] > 0)
    raw_sig = sum(1 for s in seeds if pset[s]["mcnemar_p"] < 0.05)
    holm_sig = sum(1 for s in seeds if pset[s].get("mcnemar_p_holm", 1.0) < 0.05)
    if d_primary >= 1.0 and pos >= 2 and raw_sig >= 2 and holm_sig >= 1:
        verdict = "明确超 SFT"
    elif d_primary > 0:
        verdict = "弱/混合"
    else:
        verdict = "未超/负"
    verdict_rec = {"criterion": f"T3 primary = {primary}; 明确超 SFT iff mean Δ >= +1.0pp, >=2/3 seeds Δ>0, >=2/3 raw p<.05, >=1 Holm p<.05",
                   "primary": primary, "mean_delta_pp": d_primary, "mean_delta_120_pp": mean_over["120"]["mean_delta_pp"],
                   "mean_delta_520_pp": mean_over.get("520_seq", {}).get("mean_delta_pp"),
                   "seeds_positive": pos, "seeds_raw_p_lt_0.05": raw_sig,
                   "seeds_holm_p_lt_0.05": holm_sig, "verdict": verdict,
                   "note": "A1 exact sequential 520 + A3 batched 520 added after the 25-min compressed run; primary is now 520 sequential. No transfer."}

    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "scope": "T3 (mine_n=300, 20 steps, KL+PPO clip, 3 seeds; 30/120/520 greedy + 120 pass@8; 520 sequential primary + batched cross-check)",
               "stats": {"bootstrap_resamples": nb, "bootstrap_seed": bs, "mcnemar": "two-sided exact; Holm within endpoint family (3 seeds); 9-test family 3 seeds x {30,120,520seq}; 6-test family 3 seeds x {120,520seq}; pass@8 any-correct Holm"},
               "config": {"mine": mine.get("mine_n") if mine else None, "mine_group": mine.get("mine_group") if mine else None,
                          "counts": mine.get("counts") if mine else None, "train_steps": [tj.get("config", {}).get("steps") for tj in train.values() if tj],
                          "kl_beta": [tj.get("config", {}).get("kl_beta") for tj in train.values() if tj],
                          "clip_eps": [tj.get("config", {}).get("clip_eps") for tj in train.values() if tj],
                          "ppo_epochs": [tj.get("config", {}).get("ppo_epochs") for tj in train.values() if tj],
                          "ppo_minibatch": [tj.get("config", {}).get("ppo_minibatch") for tj in train.values() if tj]},
               "leakage": leakage, "training": training, "counts": counts, "pairs": pairs, "passk_120": passk,
               "mean_over_seeds": mean_over, "reference_7b_batched": ref, "cot": cot, "gaming": gaming, "verdict": verdict_rec}
    save_json(args.out, summary)

    # ---------------- tables
    L = ["# T3 tables — #7c big-pool + KL-to-SFT + PPO clip (A1/A3 update)\n",
         "Scope: mine_n=%s, 20 steps bs4xG6, KL β=.05, PPO clip ε=.2, 3 seeds; eval = 30/120 greedy (batched) + 120 pass@8 + **520 greedy (A1 exact sequential primary; A3 batched cross-check)**; no transfer.\n" % (summary["config"]["mine"]),
         "T3 primary endpoint = **520 exact sequential greedy** (original prereg primary; restored by A1/A3). base = SFT (same adapter; 520 seq base from A1). 30/120 remain batched from the compressed run.\n"]
    if mine:
        c = mine.get("counts", {})
        L.append("## Mining\n")
        L.append(md_table(["mine_n", "mined rows", "extended rows", "mixed", "all_wrong", "all_right", "mixed∩test"],
                          [[mine.get("mine_n"), mine.get("mined_rows"), mine.get("extended_rows"), c.get("mixed"), c.get("all_wrong"), c.get("all_right"),
                            mine.get("leakage", {}).get("mixed_intersect_test_all")]]))
    L.append("## Training dynamics\n")
    rows = []
    for t in seeds:
        s = training.get(t)
        if not s:
            continue
        rows.append([t, s["pool_mixed"], s["steps"], s["updates"], f"{s['reward_first']:.3f}", f"{s['reward_last']:.3f}", f"{s['reward_max']:.3f}",
                     s["saturation_step_ge_0.99"], s["first_zero_mixed_step"], f"{s['frac_steps_zero_mixed']:.2f}",
                     f"{s['kl_k1_mean']:.5f}", f"{s['kl_k1_max']:.5f}", f"{s['kl_k3_mean']:.5f}", f"{s['kl_k3_max']:.5f}",
                     f"{s['clip_frac_mean']:.4f}", f"{s['clip_frac_max']:.4f}", f"{s['clip_active_frac_mean']:.4f}",
                     f"{s['grad_norm_mean']:.3f}", f"{s['train_seconds']:.1f}"])
    L.append(md_table(["seed", "mixed pool", "steps", "updates", "R1", "Rlast", "Rmax", "sat step", "first 0-mixed step", "frac 0-mixed",
                       "KL1 mean", "KL1 max", "KL3 mean", "KL3 max", "clip mean", "clip max", "clip-active mean", "grad mean", "train s"], rows))
    rows = []
    for t in seeds:
        s = training.get(t)
        if s:
            rows.append([t, [round(x, 3) for x in s["curves"]["mean_train_reward"]], [round(x, 4) for x in s["curves"]["kl_k3"]],
                         [round(x, 4) for x in s["curves"]["clip_frac"]]])
    L.append(md_table(["seed", "train reward curve", "KL3 curve", "clip-frac curve"], rows))
    L.append("\n## Main counts (30/120 greedy batched; 520 greedy sequential primary + batched; 120 pass@8)\n")
    rows = []
    for t in ["base"] + seeds:
        c = counts[t]
        rows.append([t, f"{c['30']['correct']}/{c['30']['n']} ({100*c['30']['acc']:.2f}%)", f"{c['120']['correct']}/{c['120']['n']} ({100*c['120']['acc']:.2f}%)",
                     (f"{c['520_seq']['correct']}/520 ({100*c['520_seq']['acc']:.2f}%)" if "520_seq" in c else "n/a"),
                     (f"{c['520_batched']['correct']}/520 ({100*c['520_batched']['acc']:.2f}%)" if "520_batched" in c else "n/a"),
                     " / ".join(f"{c['pass8_120']['pass@k'][k]:.3f}" for k in ("1", "2", "4", "8"))])
    L.append(md_table(["adapter", "30 greedy", "120 greedy", "520 greedy SEQ (primary)", "520 greedy batched", "120 pass@1/2/4/8"], rows))
    rows = []
    for fam in ("520_seq", "520_batched", "120", "30"):
        if fam not in pairs or not pairs[fam]:
            continue
        for s in seeds:
            x = pairs[fam][s]
            rows.append([fam, s, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                         f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                         fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm6")), fmt_p(x.get("mcnemar_p_holm9"))])
    L.append("## Paired stats (base vs each seed; Holm 3 seeds / Holm 6 tests / Holm 9 tests)\n")
    L.append(md_table(["endpoint", "seed", "n", "base->RL", "delta", "bootstrap 95% CI", "base-only/RL-only", "McNemar p", "Holm p (3)", "Holm p (6: 120+520seq)", "Holm p (9: 30+120+520seq)"], rows))
    rows = []
    for key in ("520_seq", "520_batched", "120", "30"):
        if key not in mean_over:
            continue
        x = mean_over[key]
        rows.append([key, f"{x['mean_rl_correct']:.2f}/{x['n']}", f"{100*x['base_acc']:.2f}% -> {100*x['mean_rl_acc']:.2f}%", f"{x['mean_delta_pp']:+.2f}pp"])
    rows.append(["pass@1/2/4/8", "", "", " / ".join(f"{mean_over['pass8_120'][k]:.3f}" for k in ("1", "2", "4", "8"))])
    L.append("### 3-seed means\n")
    L.append(md_table(["endpoint", "mean RL correct", "base -> mean RL acc", "mean delta / values"], rows))
    L.append("\n## 120 pass@k (paired bootstrap)\n")
    rows = []
    for s in seeds:
        pk = passk[s]
        rows.append([s] + [f"{pk[k]['base_mean']:.3f}->{pk[k]['rl_mean']:.3f} ({pk[k]['delta_pp']:+.2f}pp, CI [{pk[k]['ci_low_pp']:+.2f},{pk[k]['ci_high_pp']:+.2f}])" for k in ("1", "2", "4", "8")])
    L.append(md_table(["seed", "pass@1", "pass@2", "pass@4", "pass@8"], rows))
    rows = []
    for s in seeds:
        x = passk[s]["any_correct"]
        rows.append([s, f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append(md_table(["seed", "any-correct (pass@8) base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    L.append("\n## Reference: #7b batched 120/30/pass@8 (same protocol) vs #7c\n")
    rows = [["base", ref.get("base_30"), ref.get("base_120"), ref.get("base_pass8")]]
    for tag in ("g0", "g1", "g2"):
        if tag in ref:
            rows.append([f"7b {tag}", ref[tag]["30"], ref[tag]["120"], f"{ref[tag]['pass8']:.3f}"])
    for t in seeds:
        rows.append([f"7c {t}", counts[t]["30"]["correct"], counts[t]["120"]["correct"], f"{counts[t]['pass8_120']['pass@k']['8']:.3f}"])
    L.append(md_table(["adapter", "30 greedy", "120 greedy", "120 pass@8"], rows))
    L.append("\n## T9 process proxy (symbolic; greedy 120, n=120)\n")
    rows = []
    for t in ["base"] + seeds:
        c = cot["greedy120"][t]
        rows.append([t, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['strict_format']:.2f}%", f"{100*c['parseable']:.2f}%",
                     f"{100*c['all_eq_ok']:.2f}%", f"{100*c['first_eq_ok']:.2f}%", f"{100*c['strict_support']:.2f}%",
                     f"{100*c['first_eq_support']:.2f}%", f"{100*c['grounded']:.2f}%", f"{100*c['answer_ok']:.2f}%",
                     f"{100*c['ok_and_strict_support']:.2f}%", f"{c['n_eq_mean']:.2f}", f"{c['n_wrong_all_mean']:.2f}"])
    L.append(md_table(["adapter", "n", "####", "strict fmt", "parseable", "all-eq ok", "first-eq ok", "strict support",
                       "first-eq support", "grounded", "answer ok", "ok & strict support", "mean #eq", "mean #wrong eq"], rows))
    if cot.get("greedy520_seq"):
        L.append("### Greedy 520 (exact sequential primary; n=520)\n")
        rows = []
        for t in ["base"] + seeds:
            if t not in cot["greedy520_seq"]:
                continue
            c = cot["greedy520_seq"][t]
            rows.append([t, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['strict_format']:.2f}%", f"{100*c['parseable']:.2f}%",
                         f"{100*c['all_eq_ok']:.2f}%", f"{100*c['first_eq_ok']:.2f}%", f"{100*c['strict_support']:.2f}%",
                         f"{100*c['first_eq_support']:.2f}%", f"{100*c['grounded']:.2f}%", f"{100*c['answer_ok']:.2f}%",
                         f"{100*c['ok_and_strict_support']:.2f}%", f"{c['n_eq_mean']:.2f}", f"{c['n_wrong_all_mean']:.2f}"])
        L.append(md_table(["adapter", "n", "####", "strict fmt", "parseable", "all-eq ok", "first-eq ok", "strict support",
                           "first-eq support", "grounded", "answer ok", "ok & strict support", "mean #eq", "mean #wrong eq"], rows))
    rows = []
    for t in ["base"] + seeds:
        b = cot["breakdown"][t]
        rows.append([t, b["both"], b["correct_only"], b["support_only"], b["neither"]])
    L.append("### Answer correctness x CoT strict support (greedy 120)\n")
    L.append(md_table(["adapter", "both", "correct only", "support only", "neither"], rows))
    if cot.get("breakdown_520_seq"):
        rows = []
        for t in ["base"] + seeds:
            if t not in cot["breakdown_520_seq"]:
                continue
            b = cot["breakdown_520_seq"][t]
            rows.append([t, b["both"], b["correct_only"], b["support_only"], b["neither"]])
        L.append("### Answer correctness x CoT strict support (greedy 520 seq)\n")
        L.append(md_table(["adapter", "both", "correct only", "support only", "neither"], rows))
    rows = []
    for s in seeds:
        for metric in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok"):
            x = cot["paired_greedy"][s][metric]
            rows.append([s, metric, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                         f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append("### Paired CoT proxy: RL vs base (raw McNemar p; Holm 3 seeds)\n")
    L.append(md_table(["seed", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    if cot.get("paired_520_seq"):
        rows = []
        for s in seeds:
            for metric in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok"):
                x = cot["paired_520_seq"][s][metric]
                rows.append([s, metric, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                             f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
        L.append("### Paired CoT proxy (greedy 520 seq): RL vs base (raw McNemar p; Holm 3 seeds)\n")
        L.append(md_table(["seed", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    rows = []
    for t in ["base"] + seeds:
        c = cot["pass8_120"][t]
        s = c["sample"]
        rows.append([t, s["n"], f"{100*s['hash4']:.2f}%", f"{100*s['parseable']:.2f}%", f"{100*s['all_eq_ok']:.2f}%",
                     f"{100*s['strict_support']:.2f}%", f"{100*s['first_eq_support']:.2f}%", f"{100*s['grounded']:.2f}%",
                     f"{100*c['any_full_support_rate']:.2f}%", f"{100*c['any_first_eq_support_rate']:.2f}%",
                     f"{100*c['any_answer_ok_rate']:.2f}%", f"{100*c['mean_unique_ratio']:.2f}%"])
    L.append("### pass@8 120: CoT proxy (sample level, 960 samples/adapter)\n")
    L.append(md_table(["adapter", "n samples", "####", "parseable", "all-eq ok", "strict support", "first-eq support", "grounded",
                       "any strict support", "any first-eq support", "any answer ok", "mean unique ratio"], rows))
    rows = []
    for s in seeds:
        for key in ("full_support_sample_rate", "first_eq_support_sample_rate", "answer_ok_sample_rate"):
            x = cot["paired_pass8"][s][key]
            rows.append([s, key, f"{100*x['base_mean']:.2f}%->{100*x['rl_mean']:.2f}%", f"{x['delta_pp']:+.2f}pp", f"[{x['ci_low_pp']:+.2f},{x['ci_high_pp']:+.2f}]"])
        for key in ("full_support_any", "first_eq_support_any", "answer_ok_any"):
            x = cot["paired_pass8"][s][key]
            rows.append([s, key, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp", f"p={fmt_p(x['mcnemar_p'])} holm={fmt_p(x.get('mcnemar_p_holm'))}"])
    L.append(md_table(["seed", "metric", "base->RL", "delta", "CI / p"], rows))
    L.append("\n## Gaming / repetition / length (greedy 120)\n")
    rows = []
    for t in ["base"] + seeds:
        g = gaming["greedy120"][t]
        rows.append([t, f"{100*g['hash4_rate']:.2f}%", f"{100*g['strict_format_rate']:.2f}%", f"{100*g['empty_rate']:.2f}%", f"{100*g['truncated_rate']:.2f}%",
                     f"{g['n_tokens_mean']:.2f}", g["n_tokens_max"], g["max_line_repeat_max"], g["rows_max_line_repeat_ge3"],
                     f"{g['distinct_5gram_ratio_mean']:.4f}", g["rows_distinct_5gram_lt_0.5"], g["max_token_run_max"]])
    L.append(md_table(["adapter", "####", "strict fmt", "empty", "truncated", "tok mean", "tok max", "max line repeat", "rows line-rep>=3",
                       "5gram mean", "rows 5gram<0.5", "max token run"], rows))
    if gaming.get("greedy520_seq"):
        rows = []
        for t in ["base"] + seeds:
            if t not in gaming["greedy520_seq"]:
                continue
            g = gaming["greedy520_seq"][t]
            rows.append([t, f"{100*g['hash4_rate']:.2f}%", f"{100*g['strict_format_rate']:.2f}%", f"{100*g['empty_rate']:.2f}%", f"{100*g['truncated_rate']:.2f}%",
                         f"{g['n_tokens_mean']:.2f}", g["n_tokens_max"], g["max_line_repeat_max"], g["rows_max_line_repeat_ge3"],
                         f"{g['distinct_5gram_ratio_mean']:.4f}", g["rows_distinct_5gram_lt_0.5"], g["max_token_run_max"]])
        L.append("### Greedy 520 (exact sequential primary)\n")
        L.append(md_table(["adapter", "####", "strict fmt", "empty", "truncated", "tok mean", "tok max", "max line repeat", "rows line-rep>=3",
                           "5gram mean", "rows 5gram<0.5", "max token run"], rows))
    rows = []
    for t in ["base"] + seeds:
        g = gaming["pass8_120"][t]
        rows.append([t, g["n"], f"{100*g['mean_unique_ratio']:.2f}%", g["rows_all_identical"], g["rows_lt_all_unique"], f"{100*g['sample_hash4_rate']:.2f}%", f"{100*g['sample_truncated_rate']:.2f}%"])
    L.append("### pass@8 120: sample diversity / format\n")
    L.append(md_table(["adapter", "n rows", "mean unique ratio", "rows all identical", "rows <8 unique", "sample ####", "sample truncated"], rows))
    rows = []
    for t in ["base"] + seeds:
        g = gaming["length_vs_correct"][t]
        rows.append([t, g["n_correct"], g["n_wrong"], f"{g['mean_tokens_correct']:.2f}" if g["mean_tokens_correct"] is not None else "n/a", f"{g['mean_tokens_wrong']:.2f}" if g["mean_tokens_wrong"] is not None else "n/a"])
    L.append("### Length vs correctness\n")
    L.append(md_table(["adapter", "n correct", "n wrong", "mean tokens correct", "mean tokens wrong"], rows))
    if any(k.startswith("520_seq:") for k in gaming["length_vs_correct"]):
        rows = []
        for t in ["base"] + seeds:
            g = gaming["length_vs_correct"].get("520_seq:" + t)
            if g:
                rows.append([t, g["n_correct"], g["n_wrong"], f"{g['mean_tokens_correct']:.2f}" if g["mean_tokens_correct"] is not None else "n/a", f"{g['mean_tokens_wrong']:.2f}" if g["mean_tokens_wrong"] is not None else "n/a"])
        L.append("### Length vs correctness (greedy 520 seq)\n")
        L.append(md_table(["adapter", "n correct", "n wrong", "mean tokens correct", "mean tokens wrong"], rows))
    rows = []
    for s in seeds:
        g = gaming["format_gain"][s]
        rows.append([s, g["rl_only_correct_n"], f"{100*g['rl_only_hash4_rate']:.1f}%" if g["rl_only_hash4_rate"] is not None else "n/a",
                     f"{100*g['rl_only_strict_support_rate']:.1f}%" if g["rl_only_strict_support_rate"] is not None else "n/a",
                     f"{100*g['rl_only_first_eq_support_rate']:.1f}%" if g["rl_only_first_eq_support_rate"] is not None else "n/a",
                     g["base_only_correct_n"], f"{100*g['base_only_hash4_rate']:.1f}%" if g["base_only_hash4_rate"] is not None else "n/a"])
    L.append("### Format on RL-only-correct rows\n")
    L.append(md_table(["seed", "RL-only correct n", "RL-only ####", "RL-only strict support", "RL-only first-eq support", "base-only correct n", "base-only ####"], rows))
    if any(k.startswith("520_seq:") for k in gaming["format_gain"]):
        rows = []
        for s in seeds:
            g = gaming["format_gain"].get("520_seq:" + s)
            if not g:
                continue
            rows.append([s, g["rl_only_correct_n"], f"{100*g['rl_only_hash4_rate']:.1f}%" if g["rl_only_hash4_rate"] is not None else "n/a",
                         f"{100*g['rl_only_strict_support_rate']:.1f}%" if g["rl_only_strict_support_rate"] is not None else "n/a",
                         f"{100*g['rl_only_first_eq_support_rate']:.1f}%" if g["rl_only_first_eq_support_rate"] is not None else "n/a",
                         g["base_only_correct_n"], f"{100*g['base_only_hash4_rate']:.1f}%" if g["base_only_hash4_rate"] is not None else "n/a"])
        L.append("### Format on RL-only-correct rows (greedy 520 seq)\n")
        L.append(md_table(["seed", "RL-only correct n", "RL-only ####", "RL-only strict support", "RL-only first-eq support", "base-only correct n", "base-only ####"], rows))
    L.append("\n## Leakage\n")
    rows = [[k, v] for k, v in leakage.items() if not isinstance(v, (dict, list)) and k != "note"]
    L.append(md_table(["check", "value"], rows))
    if leakage.get("mined_pool"):
        m = leakage["mined_pool"]
        L.append(md_table(["mined pool check", "value"], [[k, m[k]] for k in ("n", "n_unique_questions", "all_in_train_raw", "raw_index_available", "all_raw_index_match", "intersect_test30", "intersect_test120", "intersect_test520")]))
    L.append("\n## Verdict (compressed scope)\n")
    L.append(f"- {verdict_rec['criterion']}\n- primary={primary}; mean Δ = {d_primary:+.2f}pp; seeds positive {pos}/{len(seeds)}; raw p<.05 {raw_sig}/{len(seeds)}; Holm p<.05 {holm_sig}/{len(seeds)} → **{verdict}**\n")
    Path(args.tables).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"saved {args.out} and {args.tables}", flush=True)


if __name__ == "__main__":
    main()

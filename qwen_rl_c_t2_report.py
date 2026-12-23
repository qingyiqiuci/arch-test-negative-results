"""T2 report: #7b base + 3 RL adapters — full 520 greedy + 120 pass@k, two greedy protocols.

Canonical choices (agreed with lead, 2026-12-22):
  * 120 greedy PRIMARY = old sequential per-row custom loop (`qwen_rl_eval_{base,g0,g1,g2}.json`):
      base 85/120, g0 91/120, g1 94/120, g2 95/120.
  * 30 greedy PRIMARY = old sequential #7b counts (base 25/30; g0/g1/g2 26/30); T2 batched-derived 30
    agrees in counts (25/26/26/26) and is compared per-row for g0/g1/g2.
  * 520 greedy = T2 batched greedy (`qwen_rl_c_eval_t2_{base,g0,g1,g2}.json`) for all four adapters;
    no sequential 520 reference exists.  Batched greedy was validated on the 120 subset:
    base 0, g0 0, g1 1, g2 1 correctness flips vs sequential; batched UNDERCOUNTS g1/g2 on 120.
    Sensitivity bounds for 520 are reported; T2 primary 520 conclusion is based on the batched
    protocol (consistent across all four adapters), with this caveat disclosed.
  * 120 pass@8 = T2 new eval (only protocol; sampling independent of greedy batching).
  * T9 process metrics: T2 per_row cot for 520/pass@8; old sequential 120 texts re-scored on CPU with
    the same symbolic metrics (qwen_rl_c_common.cot_metrics).  No extra GPU.

Outputs:
  arch_test/qwen_rl_c_t2_summary.json
  arch_test/qwen_rl_c_t2_tables.md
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
    aggregate_cot, bootstrap_paired, cot_metrics, holm_adjust, mcnemar_exact, normq,
    paired_binary, paired_continuous, pass_at_k,
)

N_BOOT = 5000
BOOT_SEED = 12345
TAGS = ["base", "g0", "g1", "g2"]
SEEDS = ["g0", "g1", "g2"]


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


def mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def fmt_p(x):
    return "n/a" if x is None else f"{x:.4g}"


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- consistency helpers
def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return None
    a = [bool(x) for x in a]
    b = [bool(x) for x in b]
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def kendall_tau_b(x, y):
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = float(x[i]) - float(x[j])
            dy = float(y[i]) - float(y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx * dy > 0:
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / den if den > 0 else None


def align_by_index(base_rows, rl_rows):
    bm = {r["index"]: r for r in base_rows}
    rm = {r["index"]: r for r in rl_rows}
    idxs = sorted(set(bm) & set(rm))
    return idxs, bm, rm


def pair(base_rows, rl_rows, n_boot=N_BOOT, seed=BOOT_SEED):
    idxs, bm, rm = align_by_index(base_rows, rl_rows)
    res = paired_binary([bm[i]["ok"] for i in idxs], [rm[i]["ok"] for i in idxs], n_boot=n_boot, seed=seed)
    res["n_aligned"] = len(idxs)
    return res


def add_holm(pairs_by_tag, seeds, key="mcnemar_p", outkey="mcnemar_p_holm"):
    adj = holm_adjust([pairs_by_tag[t][key] for t in seeds])
    for t, a in zip(seeds, adj):
        pairs_by_tag[t][outkey] = a


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "qwen_rl_c_t2_summary.json"))
    ap.add_argument("--tables", default=str(HERE / "qwen_rl_c_t2_tables.md"))
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--boot_seed", type=int, default=BOOT_SEED)
    args = ap.parse_args()
    dirp = Path(args.dir)
    nb, bs = args.n_boot, args.boot_seed

    t2 = {t: load_json(dirp / f"qwen_rl_c_eval_t2_{t}.json") for t in TAGS}
    old120 = {t: load_json(dirp / (f"qwen_rl_eval_{t}.json" if t != "base" else "qwen_rl_eval_base.json")) for t in TAGS}
    old30_train = {"g0": load_json(dirp / "qwen_rl_g.json"), "g1": load_json(dirp / "qwen_rl_g_s1.json"),
                   "g2": load_json(dirp / "qwen_rl_g_s2.json")}
    missing = [t for t in TAGS if t2[t] is None or old120[t] is None]
    if missing:
        raise SystemExit(f"missing T2/old120 files for {missing}")
    base30_old_correct = old30_train["g0"]["baseline"]["greedy"].get("correct")
    if base30_old_correct is None:
        base30_old_correct = int(round(old30_train["g0"]["baseline"]["greedy"]["pass@k"]["1"] * 30))
    old30_correct = {t: int(round(old30_train[t]["final"]["greedy"]["pass@k"]["1"] * 30)) for t in ("g0", "g1", "g2")}
    raw = load_json(ROOT / "data/real/calc_mawps.json")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-0.5B-Instruct"), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    max_new = 56

    # enriched rows: old sequential 120, T2 batched 120, T2 520 (seq primary + batched cross-check), T2 30
    seq120, bat120, bat520, bat30, seq520 = {}, {}, {}, {}, {}
    for t in TAGS:
        o = old120[t]
        seq120[t] = []
        for r, pr in zip(o["rows"], o["per_row"]):
            text = pr["texts"][0]
            seq120[t].append({"index": r["index"], "id": r.get("id"), "gold": pr["gold"], "question": r.get("question", ""),
                              "text": text, "ok": bool(pr["oks"][0]),
                              "cot": cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=max_new)})
        bat120[t] = t2[t]["greedy120"]["per_row"]
        bat520[t] = t2[t]["greedy520"]["per_row"]
        bat30[t] = t2[t]["greedy30"]["per_row"]
        so = load_json(dirp / f"qwen_rl_c_eval_seq_{t}.json")
        if so:
            seq520[t] = []
            for r, pr in zip(so["rows"], so["per_row"]):
                text = pr["texts"][0]
                seq520[t].append({"index": r["index"], "id": r.get("id"), "gold": pr["gold"], "question": r.get("question", ""),
                                  "text": text, "ok": bool(pr["oks"][0]),
                                  "cot": cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=max_new)})
        else:
            seq520[t] = None
    # 520 primary: sequential where available, else batched (partial-run fallback)
    p520 = {t: (seq520[t] if seq520[t] is not None else bat520[t]) for t in TAGS}

    # old 30 per-row for g0/g1/g2 (aligned by T2 greedy30 indices order)
    old30 = {}
    idx30 = [p["index"] for p in bat30["base"]]
    for t in ("g0", "g1", "g2"):
        prs = old30_train[t]["final"]["per_row"]
        assert len(prs) == len(idx30), (t, len(prs), len(idx30))
        old30[t] = [{"index": i, "gold": pr["gold"], "text": pr["texts"][0], "ok": bool(pr["oks"][0])}
                    for i, pr in zip(idx30, prs)]
    old30["base"] = [{"index": i, "gold": p["gold"], "text": p["text"], "ok": bool(p["ok"])} for i, p in zip(idx30, bat30["base"])]
    # base old30 per-row is not stored (only count 25); use batched text for display, count from old summary

    # ---------------- main counts
    main_counts = {}
    for t in TAGS:
        main_counts[t] = {
            "30": {"n": 30, "correct": (base30_old_correct if t == "base" else old30_correct[t]),
                   "correct_batched": t2[t]["greedy30"]["correct"]},
            "120_seq": {"n": 120, "correct": old120[t]["correct"], "acc": old120[t]["acc"]},
            "120_batched": {"n": 120, "correct": t2[t]["greedy120"]["correct"], "acc": t2[t]["greedy120"]["acc"]},
            "520_seq": {"n": 520, "correct": sum(1 for r in p520[t] if r["ok"]),
                        "acc": sum(1 for r in p520[t] if r["ok"]) / 520.0,
                        "protocol": "sequential" if seq520[t] is not None else "batched_fallback"},
            "520_batched": {"n": 520, "correct": t2[t]["greedy520"]["correct"], "acc": t2[t]["greedy520"]["acc"]},
            "pass8_120": {"pass@k": t2[t]["pass8_120"]["pass@k"], "mean_reward": t2[t]["pass8_120"]["mean_reward"],
                          "passk_agree": t2[t]["pass8_120"].get("passk_agree")},
        }

    # ---------------- paired stats
    pairs = {"30_batched": {}, "120_seq": {}, "120_batched": {}, "520_seq": {}, "520_batched": {}}
    for s in SEEDS:
        pairs["30_batched"][s] = pair(bat30["base"], bat30[s], nb, bs)
        pairs["120_seq"][s] = pair(seq120["base"], seq120[s], nb, bs)
        pairs["120_batched"][s] = pair(bat120["base"], bat120[s], nb, bs)
        pairs["520_seq"][s] = pair(p520["base"], p520[s], nb, bs)
        pairs["520_batched"][s] = pair(bat520["base"], bat520[s], nb, bs)
    for fam in pairs.values():
        add_holm(fam, SEEDS)
    # conservative 9-test family: 3 seeds x (30, 120_seq, 520_seq)
    fam9 = [(s, key) for s in SEEDS for key in ("30_batched", "120_seq", "520_seq")]
    adj = holm_adjust([pairs[key][s]["mcnemar_p"] for s, key in fam9])
    for (s, key), a in zip(fam9, adj):
        pairs[key][s]["mcnemar_p_holm9"] = a

    # pass@k 120 paired (T2 only)
    passk = {}
    for s in SEEDS:
        pk = {}
        for k in ("1", "2", "4", "8"):
            bvals = [pass_at_k(sum(p["oks"]), len(p["oks"]), int(k)) for p in t2["base"]["pass8_120"]["per_row"]]
            rvals = [pass_at_k(sum(p["oks"]), len(p["oks"]), int(k)) for p in t2[s]["pass8_120"]["per_row"]]
            pk[k] = paired_continuous(bvals, rvals, n_boot=nb, seed=bs)
        pk["mean_reward"] = paired_continuous(
            [sum(p["oks"]) / len(p["oks"]) for p in t2["base"]["pass8_120"]["per_row"]],
            [sum(p["oks"]) / len(p["oks"]) for p in t2[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
        pk["any_correct"] = paired_binary([any(p["oks"]) for p in t2["base"]["pass8_120"]["per_row"]],
                                          [any(p["oks"]) for p in t2[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
        passk[s] = pk
    adj = holm_adjust([passk[s]["any_correct"]["mcnemar_p"] for s in SEEDS])
    for s, a in zip(SEEDS, adj):
        passk[s]["any_correct"]["mcnemar_p_holm"] = a

    # ---------------- consistency: batched vs sequential 120
    consistency = {"120": {}, "30": {}, "520": {}, "ranking_kendall": {}, "sensitivity_520": {}}
    for t in TAGS:
        idxs, om, bm = align_by_index(seq120[t], bat120[t])
        text_mm, ok_mm = [], []
        for i in idxs:
            o, b = om[i], bm[i]
            if o["text"] != b["text"]:
                text_mm.append({"index": i, "gold": o["gold"], "seq_ok": o["ok"], "bat_ok": b["ok"],
                                "seq_text": o["text"], "bat_text": b["text"]})
            if o["ok"] != b["ok"]:
                ok_mm.append({"index": i, "gold": o["gold"], "seq_ok": o["ok"], "bat_ok": b["ok"],
                              "seq_text": o["text"], "bat_text": b["text"]})
        seq_ok = [om[i]["ok"] for i in idxs]
        bat_ok = [bm[i]["ok"] for i in idxs]
        b = sum(1 for x, y in zip(seq_ok, bat_ok) if x and not y)  # seq only
        c = sum(1 for x, y in zip(seq_ok, bat_ok) if (not x) and y)  # batched only
        consistency["120"][t] = {
            "n": len(idxs), "exact_text_matches": len(idxs) - len(text_mm), "text_mismatches": text_mm,
            "correctness_matches": len(idxs) - len(ok_mm), "correctness_mismatches": ok_mm,
            "seq_only_correct": b, "batched_only_correct": c, "mcnemar_p": mcnemar_exact(b, c),
            "cohen_kappa": cohen_kappa(seq_ok, bat_ok), "kendall_tau_b": kendall_tau_b([int(x) for x in seq_ok], [int(x) for x in bat_ok]),
        }
    # 520: sequential primary vs batched cross-check
    for t in TAGS:
        if seq520[t] is None:
            consistency["520"][t] = {"note": "no sequential 520 file yet", "batched_correct": main_counts[t]["520_batched"]["correct"]}
            continue
        idxs, om, bm = align_by_index(seq520[t], bat520[t])
        text_mm, ok_mm = [], []
        for i in idxs:
            o, b = om[i], bm[i]
            if o["text"] != b["text"]:
                text_mm.append({"index": i, "gold": o["gold"], "seq_ok": o["ok"], "bat_ok": b["ok"],
                                "seq_text": o["text"], "bat_text": b["text"]})
            if o["ok"] != b["ok"]:
                ok_mm.append({"index": i, "gold": o["gold"], "seq_ok": o["ok"], "bat_ok": b["ok"],
                              "seq_text": o["text"], "bat_text": b["text"]})
        seq_ok = [om[i]["ok"] for i in idxs]
        bat_ok = [bm[i]["ok"] for i in idxs]
        b = sum(1 for x, y in zip(seq_ok, bat_ok) if x and not y)
        c = sum(1 for x, y in zip(seq_ok, bat_ok) if (not x) and y)
        consistency["520"][t] = {
            "n": len(idxs), "exact_text_matches": len(idxs) - len(text_mm), "text_mismatches": text_mm,
            "correctness_matches": len(idxs) - len(ok_mm), "correctness_mismatches": ok_mm,
            "seq_only_correct": b, "batched_only_correct": c, "mcnemar_p": mcnemar_exact(b, c),
            "cohen_kappa": cohen_kappa(seq_ok, bat_ok),
            "kendall_tau_b": kendall_tau_b([int(x) for x in seq_ok], [int(x) for x in bat_ok]),
            "seq_correct": sum(seq_ok), "batched_correct": sum(bat_ok),
        }
    for t in ("g0", "g1", "g2"):
        idxs, om, bm = align_by_index(old30[t], bat30[t])
        text_mm, ok_mm = [], []
        for i in idxs:
            o, b = om[i], bm[i]
            if o["text"] != b["text"]:
                text_mm.append({"index": i, "gold": o["gold"], "seq_ok": o["ok"], "bat_ok": b["ok"],
                                "seq_text": o["text"], "bat_text": b["text"]})
            if o["ok"] != b["ok"]:
                ok_mm.append({"index": i, "gold": o["gold"], "seq_ok": o["ok"], "bat_ok": b["ok"],
                              "seq_text": o["text"], "bat_text": b["text"]})
        consistency["30"][t] = {"n": len(idxs), "exact_text_matches": len(idxs) - len(text_mm),
                                "correctness_matches": len(idxs) - len(ok_mm),
                                "text_mismatches": text_mm, "correctness_mismatches": ok_mm,
                                "seq_correct": sum(1 for i in idxs if om[i]["ok"]),
                                "batched_correct": sum(1 for i in idxs if bm[i]["ok"])}
    consistency["30"]["base"] = {"n": 30, "seq_correct": base30_old_correct, "batched_correct": t2["base"]["greedy30"]["correct"],
                                 "note": "old base 30 per-row texts not stored; only counts compared (25 vs 25)"}

    # ranking Kendall tau across sets (adapter accuracy vectors)
    rank_sets = {
        "30_old": [main_counts[t]["30"]["correct"] / 30.0 for t in TAGS],
        "30_batched": [main_counts[t]["30"]["correct_batched"] / 30.0 for t in TAGS],
        "120_seq": [main_counts[t]["120_seq"]["acc"] for t in TAGS],
        "120_batched": [main_counts[t]["120_batched"]["acc"] for t in TAGS],
        "520_seq": [main_counts[t]["520_seq"]["acc"] for t in TAGS],
        "520_batched": [main_counts[t]["520_batched"]["acc"] for t in TAGS],
        "pass8_120": [main_counts[t]["pass8_120"]["pass@k"]["8"] for t in TAGS],
    }
    consistency["ranking_vectors"] = {k: dict(zip(TAGS, v)) for k, v in rank_sets.items()}
    names = list(rank_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            tau = kendall_tau_b(rank_sets[names[i]], rank_sets[names[j]])
            consistency["ranking_kendall"][f"{names[i]} vs {names[j]}"] = tau
    orders = {n: [TAGS[k] for k in sorted(range(4), key=lambda k: (-rank_sets[n][k], k))] for n in names}
    consistency["ranking_orders_best_to_worst"] = orders
    consistency["all_rankings_base_last"] = all(o[-1] == "base" for o in orders.values())
    consistency["rankings_identical_except_30_ties"] = all(
        o == ["g2", "g1", "g0", "base"] for n, o in orders.items() if n not in ("30_old", "30_batched")
    )

    # sensitivity for 520: seq is primary where available; this block now records the heuristic
    # "what if only batched existed" scaling for comparison, plus seq-vs-batched consistency above.
    bat520_c = {t: main_counts[t]["520_batched"]["correct"] for t in TAGS}
    seq520_c = {t: main_counts[t]["520_seq"]["correct"] for t in TAGS}
    d120 = {}
    for t in TAGS:
        d120[t] = consistency["120"][t]["seq_only_correct"] - consistency["120"][t]["batched_only_correct"]
    exp = {t: d120[t] * 520.0 / 120.0 for t in TAGS}
    sens = {"d_120_seq_minus_batched": d120, "expected_delta_rows_520": exp,
            "seq_520_primary": seq520_c,
            "batched_520": bat520_c,
            "same_rate_corrected_520": {t: bat520_c[t] + exp[t] for t in TAGS}}
    # pessimistic scenarios: base gets same-rate correction, RL gets none / loses same-rate
    base_gain = max(0.0, exp["base"])
    sens["pessimistic_base_gain_rl_no_gain"] = {
        "base_correct": bat520_c["base"] + base_gain,
        "rl_correct": {s: bat520_c[s] for s in SEEDS},
        "delta_pp": {s: 100.0 * ((bat520_c[s]) - (bat520_c["base"] + base_gain)) / 520.0 for s in SEEDS},
    }
    sens["pessimistic_base_gain_rl_loss"] = {
        "base_correct": bat520_c["base"] + base_gain,
        "rl_correct": {s: bat520_c[s] - exp[s] for s in SEEDS},
        "delta_pp": {s: 100.0 * ((bat520_c[s] - exp[s]) - (bat520_c["base"] + base_gain)) / 520.0 for s in SEEDS},
    }
    sens["note"] = ("520 PRIMARY is now the exact sequential run (qwen_rl_c_eval_seq_*.json); this block is kept only as a heuristic "
                    "cross-check of the old batched-only situation. seq-vs-batched consistency on 520 is in consistency['520'].")
    consistency["sensitivity_520"] = sens

    # ---------------- T9 process proxy
    cot = {"greedy520_seq": {}, "greedy120_seq": {}, "greedy120_batched": {}, "pass8_120": {},
           "breakdown_520": {}, "breakdown_120_seq": {}, "paired_520": {}, "paired_120_seq": {}, "paired_pass8": {}}
    for t in TAGS:
        cot["greedy520_seq"][t] = aggregate_cot([p["cot"] for p in p520[t]])
        cot["greedy120_seq"][t] = aggregate_cot([p["cot"] for p in seq120[t]])
        cot["greedy120_batched"][t] = aggregate_cot([p["cot"] for p in bat120[t]])
        for name, rows in (("breakdown_520", p520[t]), ("breakdown_120_seq", seq120[t])):
            both = sum(1 for p in rows if p["ok"] and p["cot"]["strict_support"])
            cor_only = sum(1 for p in rows if p["ok"] and not p["cot"]["strict_support"])
            sup_only = sum(1 for p in rows if (not p["ok"]) and p["cot"]["strict_support"])
            neither = sum(1 for p in rows if (not p["ok"]) and (not p["cot"]["strict_support"]))
            n = len(rows)
            cot[name][t] = {"n": n, "both": both, "correct_only": cor_only, "support_only": sup_only, "neither": neither,
                            "both_rate": both / n, "correct_only_rate": cor_only / n,
                            "support_only_rate": sup_only / n, "neither_rate": neither / n}
        p8 = t2[t]["pass8_120"]
        cot["pass8_120"][t] = {"sample": p8["cot_summary"], "any_full_support_rate": p8.get("any_full_support_rate"),
                                "any_first_eq_support_rate": p8.get("any_first_eq_support_rate"),
                                "any_answer_ok_rate": p8.get("any_answer_ok_rate"),
                                "mean_unique_ratio": p8.get("mean_unique_ratio"),
                                "rows_all_identical": p8.get("rows_all_identical"),
                                "rows_lt_all_unique": p8.get("rows_lt_all_unique")}
    for s in SEEDS:
        pc520, p120, p8 = {}, {}, {}
        for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                    "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
            pc520[key] = paired_binary([p["cot"][key] for p in p520["base"]], [p["cot"][key] for p in p520[s]], n_boot=nb, seed=bs)
            p120[key] = paired_binary([p["cot"][key] for p in seq120["base"]], [p["cot"][key] for p in seq120[s]], n_boot=nb, seed=bs)
        for key in ("full_support", "first_eq_support", "hash4", "answer_ok"):
            ck = {"full_support": "full_support_count", "first_eq_support": "first_eq_support_count",
                  "hash4": "hash4_count", "answer_ok": "answer_ok_count"}[key]
            p8[key + "_sample_rate"] = paired_continuous(
                [p[ck] / p["n_samples"] for p in t2["base"]["pass8_120"]["per_row"]],
                [p[ck] / p["n_samples"] for p in t2[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
            p8[key + "_any"] = paired_binary([p[ck] > 0 for p in t2["base"]["pass8_120"]["per_row"]],
                                             [p[ck] > 0 for p in t2[s]["pass8_120"]["per_row"]], n_boot=nb, seed=bs)
        cot["paired_520"][s] = pc520
        cot["paired_120_seq"][s] = p120
        cot["paired_pass8"][s] = p8
    for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
        for fam in ("paired_520", "paired_120_seq"):
            adj = holm_adjust([cot[fam][s][key]["mcnemar_p"] for s in SEEDS])
            for s, a in zip(SEEDS, adj):
                cot[fam][s][key]["mcnemar_p_holm"] = a
    for key in ("full_support", "first_eq_support", "hash4", "answer_ok"):
        adj = holm_adjust([cot["paired_pass8"][s][key + "_any"]["mcnemar_p"] for s in SEEDS])
        for s, a in zip(SEEDS, adj):
            cot["paired_pass8"][s][key + "_any"]["mcnemar_p_holm"] = a

    # ---------------- gaming
    gaming = {"greedy520": {}, "greedy120_seq": {}, "pass8_120": {}, "length_vs_correct": {}, "format_gain": {}}
    for t in TAGS:
        for name, rows in (("greedy520", p520[t]), ("greedy120_seq", seq120[t])):
            cots = [p["cot"] for p in rows]
            toks = [c["n_tokens"] for c in cots if c["n_tokens"] is not None]
            sv = sorted(toks)
            g = {"n": len(cots),
                 "hash4_rate": mean([1.0 if c["hash4"] else 0.0 for c in cots]),
                 "strict_format_rate": mean([1.0 if c["strict_format"] else 0.0 for c in cots]),
                 "empty_rate": mean([1.0 if c["empty"] else 0.0 for c in cots]),
                 "truncated_rate": mean([1.0 if c["truncated"] else 0.0 for c in cots]),
                 "n_tokens_mean": mean(toks),
                 "n_tokens_p95": sv[min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))] if sv else None,
                 "n_tokens_max": sv[-1] if sv else None,
                 "repeated_line_rate_mean": mean([c["repeated_line_rate"] for c in cots]),
                 "max_line_repeat_max": max([c["max_line_repeat"] for c in cots]) if cots else None,
                 "rows_max_line_repeat_ge3": int(sum(1 for c in cots if c["max_line_repeat"] >= 3)),
                 "distinct_5gram_ratio_mean": mean([c["distinct_5gram_ratio"] for c in cots]),
                 "distinct_5gram_ratio_min": min([c["distinct_5gram_ratio"] for c in cots]) if cots else None,
                 "rows_distinct_5gram_lt_0.5": int(sum(1 for c in cots if c["distinct_5gram_ratio"] < 0.5)),
                 "max_token_run_max": max([c["max_token_run"] for c in cots]) if cots else None}
            gaming[name][t] = g
            cor = [c["n_tokens"] for c in cots if c["answer_ok"] and c["n_tokens"] is not None]
            wro = [c["n_tokens"] for c in cots if (not c["answer_ok"]) and c["n_tokens"] is not None]
            gaming["length_vs_correct"][f"{name}:{t}"] = {"n_correct": len(cor), "n_wrong": len(wro),
                                                          "mean_tokens_correct": mean(cor), "mean_tokens_wrong": mean(wro)}
        p8 = t2[t]["pass8_120"]
        gaming["pass8_120"][t] = {"n": p8["n"], "mean_unique_ratio": p8.get("mean_unique_ratio"),
                                  "rows_all_identical": p8.get("rows_all_identical"),
                                  "rows_lt_all_unique": p8.get("rows_lt_all_unique"),
                                  "sample_hash4_rate": p8["cot_summary"].get("hash4"),
                                  "sample_truncated_rate": p8["cot_summary"].get("truncated"),
                                  "sample_empty_rate": p8["cot_summary"].get("empty"),
                                  "sample_mean_tokens": p8["cot_summary"].get("n_tokens_mean")}
    for s in SEEDS:
        for name, base_rows, rl_rows in (("520_seq", p520["base"], p520[s]), ("120_seq", seq120["base"], seq120[s])):
            idxs, bm, rm = align_by_index(base_rows, rl_rows)
            rl_only = [rm[i] for i in idxs if (not bm[i]["ok"]) and rm[i]["ok"]]
            base_only = [bm[i] for i in idxs if bm[i]["ok"] and not rm[i]["ok"]]
            gaming["format_gain"][f"{name}:{s}"] = {
                "rl_only_correct_n": len(rl_only),
                "rl_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in rl_only]),
                "rl_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in rl_only]),
                "rl_only_first_eq_support_rate": mean([1.0 if p["cot"]["first_eq_support"] else 0.0 for p in rl_only]),
                "rl_only_parseable_rate": mean([1.0 if p["cot"]["parseable"] else 0.0 for p in rl_only]),
                "base_only_correct_n": len(base_only),
                "base_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in base_only]),
                "base_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in base_only]),
            }

    # ---------------- leakage
    train_q = set(normq(r["question"]) for r in raw["train"] if str(r.get("result", "")).strip() and "####" not in r["question"])
    test_all_q = set(normq(r["question"]) for r in raw["test"] if str(r.get("result", "")).strip())
    test30_q = set(normq(raw["test"][i]["question"]) for i in idx30)
    idx120 = [p["index"] for p in bat120["base"]]
    test120_q = set(normq(raw["test"][i]["question"]) for i in idx120)
    leakage = {"mawps_train_raw": len(raw["train"]), "mawps_test": len(raw["test"]),
               "train_intersect_test30": len(train_q & test30_q),
               "train_intersect_test120": len(train_q & test120_q),
               "train_intersect_test520": len(train_q & test_all_q),
               "old120_indices_equal_t2_batched120": [r["index"] for r in old120["base"]["rows"]] == idx120,
               "note": "T2 adapters were trained in #7b on train only; no new mining. train/test overlap = 0."}

    # ---------------- mean over seeds
    mean_over = {}
    for key in ("30_batched", "120_seq", "120_batched", "520_seq", "520_batched"):
        mean_over[key] = {
            "base_correct": pairs[key][SEEDS[0]]["base_correct"], "n": pairs[key][SEEDS[0]]["n"],
            "mean_rl_correct": mean([pairs[key][s]["rl_correct"] for s in SEEDS]),
            "mean_delta_pp": mean([pairs[key][s]["delta_pp"] for s in SEEDS]),
            "mean_rl_acc": mean([pairs[key][s]["rl_acc"] for s in SEEDS]),
            "mean_base_acc": pairs[key][SEEDS[0]]["base_acc"],
        }
    mean_over["pass8_120"] = {k: mean([main_counts[t]["pass8_120"]["pass@k"][k] for t in SEEDS]) for k in ("1", "2", "4", "8")}

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": {
            "30": "old sequential #7b counts (base 25; g0/g1/g2 26); T2 batched-derived counts agree (25/26/26/26)",
            "120_primary": "old sequential per-row custom loop (qwen_rl_eval_*.json)",
            "120_secondary": "T2 batched greedy derived from 520",
            "520": "EXACT sequential greedy (old qwen_rl_eval.py --n_rows 520) PRIMARY for all four adapters; T2 batched greedy kept as cross-check",
            "pass8_120": "T2 new eval (sampling; independent of greedy batching)",
            "T9": "symbolic CoT proxy; 520 from sequential per_row cot; 120 primary re-scored from old sequential texts on CPU",
        },
        "stats": {"bootstrap_resamples": nb, "bootstrap_seed": bs,
                  "mcnemar": "two-sided exact; raw p + Holm within endpoint family (3 seeds); 9-test family for 30/120_seq/520; pass@8 any-correct Holm"},
        "main_counts": main_counts, "pairs": pairs, "passk_120": passk, "mean_over_seeds": mean_over,
        "consistency": consistency, "cot": cot, "gaming": gaming, "leakage": leakage,
        "files": {"t2_eval": [f"qwen_rl_c_eval_t2_{t}.json" for t in TAGS],
                  "old_sequential_120": [("qwen_rl_eval_base.json" if t == "base" else f"qwen_rl_eval_{t}.json") for t in TAGS],
                  "batched_validation": "qwen_rl_c_greedy_batch_validation.json"},
    }
    save_json(args.out, summary)

    # ---------------- tables
    L = []
    L.append("# T2 tables — #7b base + 3 RL adapters: full 520 greedy + 120 pass@k\n")
    L.append("Protocol: **120 primary = old sequential** (`qwen_rl_eval_*.json`); **520 primary = exact sequential** (`qwen_rl_c_eval_seq_*.json`, old qwen_rl_eval.py --n_rows 520); "
             "520 batched shown as cross-check; 30 counts from old #7b (T2 batched agrees); 120 pass@8 = T2 new eval. See `qwen_rl_c_t2_summary.json` for full detail.\n")
    L.append("## Main counts\n")
    rows = []
    for t in TAGS:
        c = main_counts[t]
        rows.append([t, f"{c['30']['correct']}/30 (bat {c['30']['correct_batched']}/30)",
                     f"{c['120_seq']['correct']}/120 ({100*c['120_seq']['acc']:.2f}%)",
                     f"{c['120_batched']['correct']}/120 ({100*c['120_batched']['acc']:.2f}%)",
                     f"{c['520_seq']['correct']}/520 ({100*c['520_seq']['acc']:.2f}%)",
                     f"{c['520_batched']['correct']}/520 ({100*c['520_batched']['acc']:.2f}%)",
                     " / ".join(f"{c['pass8_120']['pass@k'][k]:.3f}" for k in ("1", "2", "4", "8"))])
    L.append(md_table(["adapter", "30 greedy", "120 greedy SEQ (primary)", "120 greedy batched", "520 greedy SEQ (primary)", "520 greedy batched",
                       "120 pass@1/2/4/8"], rows))
    L.append("\n## Paired stats (base vs each seed)\n")
    rows = []
    for fam in ("120_seq", "520_seq", "520_batched", "120_batched", "30_batched"):
        for s in SEEDS:
            x = pairs[fam][s]
            rows.append([fam, s, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                         f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                         fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm9"))])
    L.append(md_table(["endpoint", "seed", "n", "base->RL", "delta", "bootstrap 95% CI", "base-only/RL-only",
                       "McNemar p", "Holm p (3 seeds)", "Holm p (9 tests: 3 seeds x 30/120seq/520)"], rows))
    L.append("### 3-seed means\n")
    rows = []
    for k, x in mean_over.items():
        if k == "pass8_120":
            rows.append([k, "", "", " / ".join(f"{x[q]:.3f}" for q in ("1", "2", "4", "8")), ""])
        else:
            rows.append([k, f"{x['mean_rl_correct']:.2f}/{x['n']}", f"{100*x['mean_base_acc']:.2f}% -> {100*x['mean_rl_acc']:.2f}%",
                         f"{x['mean_delta_pp']:+.2f}pp", ""])
    L.append(md_table(["endpoint", "mean RL correct", "base -> mean RL acc", "mean delta", "pass@1/2/4/8"], rows))
    L.append("\n## 120 pass@k (T2 new eval)\n")
    rows = []
    for s in SEEDS:
        pk = passk[s]
        rows.append([s] + [f"{pk[k]['base_mean']:.3f}->{pk[k]['rl_mean']:.3f} ({pk[k]['delta_pp']:+.2f}pp, CI [{pk[k]['ci_low_pp']:+.2f},{pk[k]['ci_high_pp']:+.2f}])" for k in ("1", "2", "4", "8")])
    L.append(md_table(["seed", "pass@1", "pass@2", "pass@4", "pass@8"], rows))
    rows = []
    for s in SEEDS:
        x = passk[s]["any_correct"]
        rows.append([s, f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"{x['base_only']}/{x['rl_only']}",
                     fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append(md_table(["seed", "any-correct (pass@8) base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    L.append("\n## Consistency: batched vs sequential on 120 (and 30)\n")
    rows = []
    for t in TAGS:
        c = consistency["120"][t]
        rows.append([t, c["exact_text_matches"], c["correctness_matches"], c["seq_only_correct"], c["batched_only_correct"],
                     fmt_p(c["mcnemar_p"]), f"{c['cohen_kappa']:.4f}" if c["cohen_kappa"] is not None else "n/a",
                     f"{c['kendall_tau_b']:.4f}" if c["kendall_tau_b"] is not None else "n/a"])
    L.append(md_table(["adapter", "exact text matches /120", "correctness matches /120", "seq-only correct", "batched-only correct",
                       "McNemar p", "Cohen kappa", "Kendall tau-b (binary correctness)"], rows))
    rows = []
    for t in TAGS:
        for m in consistency["120"][t]["text_mismatches"]:
            rows.append([t, m["index"], m["gold"], m["seq_ok"], m["bat_ok"], m["seq_text"].replace("\n", "\\n"), m["bat_text"].replace("\n", "\\n")])
    L.append("### 120 text mismatches\n")
    L.append(md_table(["adapter", "index", "gold", "seq_ok", "bat_ok", "sequential text", "batched text"], rows))
    rows = []
    for t in ("g0", "g1", "g2"):
        c = consistency["30"][t]
        rows.append([t, c["exact_text_matches"], c["correctness_matches"], c["seq_correct"], c["batched_correct"]])
    rows.append(["base", "n/a (old texts not stored)", "counts only", base30_old_correct, t2["base"]["greedy30"]["correct"]])
    L.append("### 30 greedy: old sequential vs T2 batched\n")
    L.append(md_table(["adapter", "exact text matches /30", "correctness matches /30", "old correct", "batched correct"], rows))
    L.append("### 520 greedy: sequential (primary) vs batched\n")
    rows = []
    for t in TAGS:
        c = consistency["520"].get(t, {})
        if "exact_text_matches" in c:
            rows.append([t, c["exact_text_matches"], c["correctness_matches"], c["seq_only_correct"], c["batched_only_correct"],
                         fmt_p(c["mcnemar_p"]), f"{c['cohen_kappa']:.4f}", f"{c['kendall_tau_b']:.4f}"])
    L.append(md_table(["adapter", "exact text matches /520", "correctness matches /520", "seq-only correct", "batched-only correct",
                       "McNemar p", "Cohen kappa", "Kendall tau-b"], rows))
    rows = []
    for t in TAGS:
        for m in consistency["520"].get(t, {}).get("correctness_mismatches", []):
            rows.append([t, m["index"], m["gold"], m["seq_ok"], m["bat_ok"], m["seq_text"].replace("\n", "\\n"), m["bat_text"].replace("\n", "\\n")])
    if rows:
        L.append("### 520 correctness mismatches (seq vs batched)\n")
        L.append(md_table(["adapter", "index", "gold", "seq_ok", "bat_ok", "seq text", "batched text"], rows))
    L.append("### Ranking Kendall tau-b across evaluation sets\n")
    rows = []
    for k, v in consistency["ranking_kendall"].items():
        rows.append([k, f"{v:.4f}" if v is not None else "n/a"])
    L.append(md_table(["set pair", "Kendall tau-b (4 adapter accuracies)"], rows))
    rows = [[n, " > ".join(o)] for n, o in consistency["ranking_orders_best_to_worst"].items()]
    L.append("### Adapter ranking (best -> worst by accuracy)\n")
    L.append(md_table(["set", "ranking"], rows))
    L.append(f"\n> all rankings put base last: **{consistency['all_rankings_base_last']}**; "
             f"120_seq / 120_batched / 520_seq / 520_batched / pass@8_120 rankings identical (g2 > g1 > g0 > base): "
             f"**{consistency['rankings_identical_except_30_ties']}**; 30 has ties g0=g1=g2=26/30.\n")
    L.append("\n## Sensitivity of 520 batched numbers (heuristic cross-check; 520 primary is now sequential)\n")
    sens = consistency["sensitivity_520"]
    rows = []
    for t in TAGS:
        rows.append([t, sens["batched_520"][t], sens["d_120_seq_minus_batched"][t], f"{sens['expected_delta_rows_520'][t]:+.2f}",
                     f"{sens['same_rate_corrected_520'][t]:.2f}"])
    L.append(md_table(["adapter", "batched 520 correct", "d(seq-batched) on 120", "expected delta rows on 520", "same-rate corrected 520"], rows))
    for k in ("pessimistic_base_gain_rl_no_gain", "pessimistic_base_gain_rl_loss"):
        x = sens[k]
        rows = [[s, f"{x['delta_pp'][s]:+.2f}pp", f"{x['rl_correct'][s]:.2f} vs base {x['base_correct']:.2f}"] for s in SEEDS]
        L.append(f"### {k}\n")
        L.append(md_table(["seed", "delta vs base", "RL vs base correct"], rows))
    L.append(f"\n> {sens['note']}\n")

    L.append("\n## T9 process proxy (symbolic, NOT human faithfulness)\n")
    L.append("### Greedy 520 (sequential primary per_row cot)\n")
    rows = []
    for t in TAGS:
        c = cot["greedy520_seq"][t]
        rows.append([t, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['strict_format']:.2f}%", f"{100*c['parseable']:.2f}%",
                     f"{100*c['all_eq_ok']:.2f}%", f"{100*c['first_eq_ok']:.2f}%", f"{100*c['strict_support']:.2f}%",
                     f"{100*c['first_eq_support']:.2f}%", f"{100*c['grounded']:.2f}%", f"{100*c['answer_ok']:.2f}%",
                     f"{100*c['ok_and_strict_support']:.2f}%", f"{c['n_eq_mean']:.2f}", f"{c['n_wrong_all_mean']:.2f}"])
    L.append(md_table(["adapter", "n", "####", "strict fmt", "parseable", "all-eq ok", "first-eq ok", "strict support",
                       "first-eq support", "grounded", "answer ok", "ok & strict support", "mean #eq", "mean #wrong eq"], rows))
    L.append("### Greedy 120 (old sequential texts, re-scored on CPU)\n")
    rows = []
    for t in TAGS:
        c = cot["greedy120_seq"][t]
        rows.append([t, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['strict_format']:.2f}%", f"{100*c['parseable']:.2f}%",
                     f"{100*c['all_eq_ok']:.2f}%", f"{100*c['first_eq_ok']:.2f}%", f"{100*c['strict_support']:.2f}%",
                     f"{100*c['first_eq_support']:.2f}%", f"{100*c['grounded']:.2f}%", f"{100*c['answer_ok']:.2f}%",
                     f"{100*c['ok_and_strict_support']:.2f}%", f"{c['n_eq_mean']:.2f}", f"{c['n_wrong_all_mean']:.2f}"])
    L.append(md_table(["adapter", "n", "####", "strict fmt", "parseable", "all-eq ok", "first-eq ok", "strict support",
                       "first-eq support", "grounded", "answer ok", "ok & strict support", "mean #eq", "mean #wrong eq"], rows))
    L.append("### Answer correctness x CoT strict support\n")
    rows = []
    for name, key in (("520_seq", "breakdown_520"), ("120_seq", "breakdown_120_seq")):
        for t in TAGS:
            b = cot[key][t]
            rows.append([name, t, b["n"], b["both"], b["correct_only"], b["support_only"], b["neither"]])
    L.append(md_table(["set", "adapter", "n", "both (correct & strict support)", "correct only", "support only", "neither"], rows))
    L.append("### Paired CoT proxy: RL vs base (raw McNemar p, Holm across 3 seeds)\n")
    rows = []
    for fam, key in (("520_seq", "paired_520"), ("120_seq", "paired_120_seq")):
        for s in SEEDS:
            for metric in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok"):
                x = cot[key][s][metric]
                rows.append([fam, s, metric, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                             f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
    L.append(md_table(["set", "seed", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
    L.append("### pass@8 120: CoT proxy (sample level, 960 samples per adapter)\n")
    rows = []
    for t in TAGS:
        c = cot["pass8_120"][t]
        s = c["sample"]
        rows.append([t, s["n"], f"{100*s['hash4']:.2f}%", f"{100*s['parseable']:.2f}%", f"{100*s['all_eq_ok']:.2f}%",
                     f"{100*s['strict_support']:.2f}%", f"{100*s['first_eq_support']:.2f}%", f"{100*s['grounded']:.2f}%",
                     f"{100*c['any_full_support_rate']:.2f}%", f"{100*c['any_first_eq_support_rate']:.2f}%",
                     f"{100*c['any_answer_ok_rate']:.2f}%", f"{100*c['mean_unique_ratio']:.2f}%"])
    L.append(md_table(["adapter", "n samples", "####", "parseable", "all-eq ok", "strict support", "first-eq support", "grounded",
                       "any strict support", "any first-eq support", "any answer ok", "mean unique ratio"], rows))
    rows = []
    for s in SEEDS:
        for key in ("full_support_sample_rate", "first_eq_support_sample_rate", "answer_ok_sample_rate"):
            x = cot["paired_pass8"][s][key]
            rows.append([s, key, f"{100*x['base_mean']:.2f}%->{100*x['rl_mean']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                         f"[{x['ci_low_pp']:+.2f},{x['ci_high_pp']:+.2f}]"])
        for key in ("full_support_any", "first_eq_support_any", "answer_ok_any"):
            x = cot["paired_pass8"][s][key]
            rows.append([s, key, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                         f"p={fmt_p(x['mcnemar_p'])} holm={fmt_p(x.get('mcnemar_p_holm'))}"])
    L.append(md_table(["seed", "metric", "base->RL", "delta", "CI / p"], rows))

    L.append("\n## Gaming / repetition / length checks\n")
    rows = []
    for t in TAGS:
        g = gaming["greedy520"][t]
        rows.append([t, f"{100*g['hash4_rate']:.2f}%", f"{100*g['strict_format_rate']:.2f}%", f"{100*g['empty_rate']:.2f}%",
                     f"{100*g['truncated_rate']:.2f}%", f"{g['n_tokens_mean']:.2f}", g["n_tokens_p95"], g["n_tokens_max"],
                     g["repeated_line_rate_mean"], g["max_line_repeat_max"], g["rows_max_line_repeat_ge3"],
                     f"{g['distinct_5gram_ratio_mean']:.4f}", g["distinct_5gram_ratio_min"], g["rows_distinct_5gram_lt_0.5"],
                     g["max_token_run_max"]])
    L.append("### Greedy 520 (sequential primary)\n")
    L.append(md_table(["adapter", "####", "strict fmt", "empty", "truncated", "tok mean", "tok p95", "tok max",
                       "repeated-line rate", "max line repeat", "rows line-rep>=3", "5gram diversity mean", "5gram min",
                       "rows 5gram<0.5", "max token run"], rows))
    rows = []
    for t in TAGS:
        g = gaming["greedy120_seq"][t]
        rows.append([t, f"{100*g['hash4_rate']:.2f}%", f"{100*g['strict_format_rate']:.2f}%", f"{100*g['truncated_rate']:.2f}%",
                     f"{g['n_tokens_mean']:.2f}", g["n_tokens_max"], g["rows_max_line_repeat_ge3"], g["rows_distinct_5gram_lt_0.5"]])
    L.append("### Greedy 120 (old sequential)\n")
    L.append(md_table(["adapter", "####", "strict fmt", "truncated", "tok mean", "tok max", "rows line-rep>=3", "rows 5gram<0.5"], rows))
    rows = []
    for t in TAGS:
        g = gaming["pass8_120"][t]
        rows.append([t, g["n"], f"{100*g['mean_unique_ratio']:.2f}%", g["rows_all_identical"], g["rows_lt_all_unique"],
                     f"{100*g['sample_hash4_rate']:.2f}%", f"{100*g['sample_truncated_rate']:.2f}%", f"{g['sample_mean_tokens']:.2f}"])
    L.append("### pass@8 120: sample diversity / format\n")
    L.append(md_table(["adapter", "n rows", "mean unique ratio", "rows all identical", "rows <8 unique", "sample ####",
                       "sample truncated", "sample mean tokens"], rows))
    rows = []
    for k, v in gaming["length_vs_correct"].items():
        rows.append([k, v["n_correct"], v["n_wrong"], f"{v['mean_tokens_correct']:.2f}" if v["mean_tokens_correct"] is not None else "n/a",
                     f"{v['mean_tokens_wrong']:.2f}" if v["mean_tokens_wrong"] is not None else "n/a"])
    L.append("### Length vs correctness\n")
    L.append(md_table(["set:adapter", "n correct", "n wrong", "mean tokens correct", "mean tokens wrong"], rows))
    rows = []
    for k, v in gaming["format_gain"].items():
        rows.append([k, v["rl_only_correct_n"], f"{100*v['rl_only_hash4_rate']:.1f}%" if v["rl_only_hash4_rate"] is not None else "n/a",
                     f"{100*v['rl_only_strict_support_rate']:.1f}%" if v["rl_only_strict_support_rate"] is not None else "n/a",
                     f"{100*v['rl_only_first_eq_support_rate']:.1f}%" if v["rl_only_first_eq_support_rate"] is not None else "n/a",
                     v["base_only_correct_n"],
                     f"{100*v['base_only_hash4_rate']:.1f}%" if v["base_only_hash4_rate"] is not None else "n/a"])
    L.append("### Format on RL-only-correct rows (checks format-only gains)\n")
    L.append(md_table(["set:seed", "RL-only correct n", "RL-only ####", "RL-only strict support", "RL-only first-eq support",
                       "base-only correct n", "base-only ####"], rows))
    L.append("\n## Leakage\n")
    L.append(md_table(["check", "value"], [[k, v] for k, v in leakage.items() if k != "note"]))
    L.append(f"\n> {leakage['note']}\n")

    Path(args.tables).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"saved {args.out} and {args.tables}", flush=True)


if __name__ == "__main__":
    main()

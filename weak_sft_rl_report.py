# -*- coding: utf-8 -*-
"""CPU-only report builder for GAP 7-07 weak/100-step SFT + RL on WEAK100.

Reads existing JSONs only; writes arch_test/weak_sft_rl_summary.json (new file).
Does not modify any existing file. Reuses stats helpers from qwen_rl_c_common.
"""
import json
import math
import os
import random
import sys
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from qwen_rl_c_common import (aggregate_cot, cot_metrics, holm_adjust, mcnemar_exact,
                              paired_binary, paired_continuous, pass_at_k)
from transformers import AutoTokenizer

P = lambda *a: HERE.joinpath(*a)


def lj(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print("WARN load", path, e)
        return None


def mean(xs):
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [float(x) for x in xs]
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def rnd(x, n=4):
    if x is None:
        return None
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return round(x, n)
    return x


TOK = AutoTokenizer.from_pretrained(str(ROOT / "models/Qwen2.5-0.5B-Instruct"), local_files_only=True)
RAW = json.load(open(ROOT / "data/real/calc_mawps.json", encoding="utf-8"))
RAW_TEST = RAW["test"]


def questions_520():
    """Questions in kept-order for the 520 test rows (all 520 kept per stats)."""
    qs = []
    for r in RAW_TEST:
        gold = str(r.get("result", "")).strip()
        if not gold or "####" in r["question"]:
            continue
        qs.append(r["question"].strip())
    return qs


def behavior_from_texts(texts, golds, questions, max_new=56):
    ms = [cot_metrics(t or "", g, question=q or "", tok=TOK, max_new=max_new)
          for t, g, q in zip(texts, golds, questions)]
    n = len(ms)
    lens = sorted(m["n_tokens"] for m in ms if m.get("n_tokens") is not None)
    eqs = [m["n_eq"] for m in ms]
    out = {
        "n": n,
        "ok": sum(1 for m in ms if m["answer_ok"]),
        "acc": sum(1 for m in ms if m["answer_ok"]) / n if n else None,
        "len_mean": mean(lens), "len_median": (lens[len(lens) // 2] if lens else None),
        "len_max": (lens[-1] if lens else None), "len_min": (lens[0] if lens else None),
        "len_gt40": sum(1 for x in lens if x > 40), "len_gt48": sum(1 for x in lens if x > 48),
        "hash4_rate": mean([m["hash4"] for m in ms]),
        "strict_format_rate": mean([m["strict_format"] for m in ms]),
        "parseable_rate": mean([m["parseable"] for m in ms]),
        "all_eq_ok_rate": mean([m["all_eq_ok"] for m in ms]),
        "first_eq_ok_rate": mean([m["first_eq_ok"] for m in ms]),
        "strict_support_rate": mean([m["strict_support"] for m in ms]),
        "first_eq_support_rate": mean([m["first_eq_support"] for m in ms]),
        "grounded_rate": mean([m["grounded"] for m in ms]),
        "ok_and_strict_support": sum(1 for m in ms if m["ok_and_strict_support"]),
        "ok_and_first_eq_support": sum(1 for m in ms if m["ok_and_first_eq_support"]),
        "correct_only_strict": sum(1 for m in ms if m["answer_ok"] and not m["strict_support"]),
        "support_only_strict": sum(1 for m in ms if (not m["answer_ok"]) and m["strict_support"]),
        "neither_strict": sum(1 for m in ms if (not m["answer_ok"]) and (not m["strict_support"])),
        "both_strict": sum(1 for m in ms if m["answer_ok"] and m["strict_support"]),
        "empty_rate": mean([m["empty"] for m in ms]),
        "truncated_rate": mean([m["truncated"] for m in ms]),
        "mean_n_eq": mean(eqs), "median_n_eq": sorted(eqs)[len(eqs) // 2] if eqs else None,
        "n_eq_1_rate": mean([1 if e == 1 else 0 for e in eqs]),
        "n_eq_ge2_rate": mean([1 if e >= 2 else 0 for e in eqs]),
        "max_line_repeat_ge2": sum(1 for m in ms if m["max_line_repeat"] >= 2),
        "max_line_repeat_ge3": sum(1 for m in ms if m["max_line_repeat"] >= 3),
        "distinct_5gram_mean": mean([m["distinct_5gram_ratio"] for m in ms]),
        "max_token_run_max": max([m["max_token_run"] for m in ms]) if ms else None,
    }
    return out


def div_split(per_row_index_ok, per_row_index_gold):
    """Accuracy split by gold contains '/' (division/ratio answers) vs not."""
    idx = sorted(set(per_row_index_ok) & set(per_row_index_gold))
    out = {}
    for name, pred in (("gold_has_slash", lambda g: "/" in str(g)),
                       ("gold_no_slash", lambda g: "/" not in str(g))):
        ids = [i for i in idx if pred(per_row_index_gold[i])]
        c = sum(1 for i in ids if per_row_index_ok[i])
        out[name] = {"n": len(ids), "correct": c, "acc": (c / len(ids) if ids else None)}
    return out


def prompt_len_split(per_row_index_ok, per_row_index_plen):
    idx = sorted(per_row_index_ok)
    plens = sorted(per_row_index_plen[i] for i in idx)
    if not plens:
        return {}
    qs = [plens[int((len(plens) - 1) * q)] for q in (0.25, 0.5, 0.75)]
    out = {}
    for name, pred in (("p_len_q1", lambda x: x <= qs[0]),
                       ("p_len_q2", lambda x: qs[0] < x <= qs[1]),
                       ("p_len_q3", lambda x: qs[1] < x <= qs[2]),
                       ("p_len_q4", lambda x: x > qs[2])):
        ids = [i for i in idx if pred(per_row_index_plen[i])]
        c = sum(1 for i in ids if per_row_index_ok[i])
        out[name] = {"n": len(ids), "correct": c, "acc": (c / len(ids) if ids else None)}
    out["quartile_cuts_tokens"] = [round(q, 1) for q in qs]
    return out


# ---------------------------------------------------------------- step curve / internal reports
CURVE_TAGS = ["WEAK25_s0", "WEAK50_s0", "WEAK75_s0", "WEAK100_s0", "WEAK100_s1", "WEAK100_s2",
              "WEAK150_s0", "WEAK200_s0", "WEAK300_s0"]
FULL = "QM8_MAWPS_full_s0"
QS = questions_520()


def internal_run_summary(name, path):
    d = lj(path)
    if d is None:
        return None
    fin = d.get("final", {})
    preds = fin.get("preds") or []
    golds = [str(p.get("gold", "")) for p in preds]
    texts = [p.get("gen", "") for p in preds]
    oks = [bool(p.get("ok")) for p in preds]
    qs = QS[:len(preds)] if len(preds) == len(QS) else [""] * len(preds)
    beh = behavior_from_texts(texts, golds, qs)
    p_len = [len(TOK.encode("Question: %s\nAnswer:" % q, add_special_tokens=False)) for q in qs]
    ok_by_i = {i: oks[i] for i in range(len(oks))}
    gold_by_i = {i: golds[i] for i in range(len(oks))}
    plen_by_i = {i: p_len[i] for i in range(len(oks))}
    return {
        "tag": name, "file": str(path), "steps": d.get("steps"), "seed": d.get("seed"),
        "a": d.get("a"), "b": d.get("b"), "k": d.get("k"), "chain_pre": d.get("chain_pre"),
        "chain_layer_apps": d.get("chain_layer_apps"), "kind": d.get("kind"),
        "meta": {"op": d.get("op"), "kind": d.get("kind"), "a": d.get("a"), "b": d.get("b"), "k": d.get("k"),
                 "chain_pre": d.get("chain_pre"), "chain_layer_apps": d.get("chain_layer_apps"),
                 "n_train": d.get("n_train"), "n_test": d.get("n_test"), "steps": d.get("steps"),
                 "bs": d.get("bs"), "lr": d.get("lr"), "warmup": d.get("warmup"),
                 "S": d.get("S"), "Lmax": d.get("Lmax"), "trainable_params": d.get("trainable_params"),
                 "lora_params": d.get("lora_params"), "adapter_path": d.get("adapter_path"),
                 "data_stats": d.get("data_stats")},
        "train_seconds": d.get("train_seconds"), "ms_per_step": d.get("ms_per_step"),
        "train_loss_first50": d.get("train_loss_first50"), "train_loss_last50": d.get("train_loss_last50"),
        "trainable_params": d.get("trainable_params"),
        "final_correct": fin.get("correct"), "final_n": fin.get("n"), "final_acc": fin.get("acc"),
        "n_preds": len(preds), "oks": oks, "golds": golds,
        "behavior": beh,
        "by_gold_slash": div_split(ok_by_i, gold_by_i),
        "by_prompt_len": prompt_len_split(ok_by_i, plen_by_i),
        "file_preds": preds,
    }


# ---------------------------------------------------------------- external eval summaries
def external_eval_summary(tag, path):
    d = lj(path)
    if d is None:
        return None
    out = {"tag": tag, "file": str(path), "adapter": d.get("adapter")}
    for k in ("greedy520", "greedy30", "greedy120", "pass8_120"):
        x = d.get(k)
        if not x:
            continue
        if k == "pass8_120":
            out[k] = {"n": x.get("n"), "pass@k": x.get("pass@k"),
                      "any_answer_ok_rate": x.get("any_answer_ok_rate"),
                      "mean_reward": x.get("mean_reward"),
                      "mean_unique_ratio": x.get("mean_unique_ratio"),
                      "rows_all_identical": x.get("rows_all_identical"),
                      "rows_lt_all_unique": x.get("rows_lt_all_unique"),
                      "cot": {kk: x.get("cot_summary", {}).get(kk) for kk in
                              ("hash4", "strict_format", "parseable", "all_eq_ok", "first_eq_ok",
                               "strict_support", "first_eq_support", "grounded", "answer_ok",
                               "n_eq_mean", "n_tokens_mean", "empty", "truncated")}}
        else:
            pr = x.get("per_row") or []
            by_i = {p["index"]: p for p in pr}
            out[k] = {"n": x.get("n"), "correct": x.get("correct"), "acc": x.get("acc"),
                      "per_row": [{"index": p["index"], "gold": p.get("gold"), "ok": bool(p.get("ok")),
                                   "text": p.get("text", ""), "question": p.get("question", ""),
                                   "cot": p.get("cot")} for p in pr]}
    return out


def paired_from_rows(base, rl, key="greedy520", n_boot=5000, seed=12345):
    b = base.get(key)
    r = rl.get(key)
    if not b or not r:
        return None
    bm = {p["index"]: p for p in b["per_row"]}
    rm = {p["index"]: p for p in r["per_row"]}
    ids = sorted(set(bm) & set(rm))
    if not ids:
        return None
    b_oks = [bm[i]["ok"] for i in ids]
    r_oks = [rm[i]["ok"] for i in ids]
    pb = paired_binary(b_oks, r_oks, n_boot=n_boot, seed=seed)
    pb["indices"] = ids
    return pb


def passk_paired(base, rl, n_boot=5000, seed=12345):
    b = base.get("pass8_120")
    r = rl.get("pass8_120")
    if not b or not r:
        return None
    bm = {p["index"]: p for p in b["per_row"]}
    rm = {p["index"]: p for p in r["per_row"]}
    ids = sorted(set(bm) & set(rm))
    if not ids:
        return None
    out = {"n": len(ids), "k": {}}
    for kk in ("1", "2", "4", "8"):
        bv = [bm[i]["pass_at_k"][kk] for i in ids]
        rv = [rm[i]["pass_at_k"][kk] for i in ids]
        out["k"][kk] = paired_continuous(bv, rv, n_boot=n_boot, seed=seed)
    b_any = [1.0 if bm[i]["answer_ok_count"] > 0 else 0.0 for i in ids]
    r_any = [1.0 if rm[i]["answer_ok_count"] > 0 else 0.0 for i in ids]
    any_pb = paired_binary(b_any, r_any, n_boot=n_boot, seed=seed)
    out["any_correct"] = any_pb
    return out


def add_holm(pairwise, key_order=("greedy30", "greedy120", "greedy520")):
    """pairwise: list of dicts with seed, metrics; add raw + Holm within each endpoint x 3 seeds."""
    for mk in key_order:
        vals = [(i, p[mk]["mcnemar_p"]) for i, p in enumerate(pairwise) if p.get(mk)]
        ps = [v for _, v in vals]
        adj = holm_adjust(ps)
        for (i, _), a in zip(vals, adj):
            pairwise[i][mk]["holm_3seeds_p"] = a
    # 9-test conservative Holm (3 seeds x 3 endpoints) when complete
    flat = []
    for i, p in enumerate(pairwise):
        for mk in key_order:
            if p.get(mk):
                flat.append((i, mk, p[mk]["mcnemar_p"]))
    if len(flat) == 9:
        adj = holm_adjust([x[2] for x in flat])
        for (i, mk, _), a in zip(flat, adj):
            pairwise[i][mk]["holm_9tests_p"] = a
    return pairwise


def strong_comparators():
    t2 = {}
    for tag, fn in (("base", "qwen_rl_c_eval_t2_base.json"), ("g0", "qwen_rl_c_eval_t2_g0.json"),
                    ("g1", "qwen_rl_c_eval_t2_g1.json"), ("g2", "qwen_rl_c_eval_t2_g2.json")):
        d = lj(P(fn))
        if d:
            t2[tag] = {k: {"correct": d[k]["correct"], "n": d[k]["n"], "acc": d[k]["acc"]} for k in
                       ("greedy520", "greedy30", "greedy120") if k in d}
            if "pass8_120" in d:
                t2[tag]["pass8_120"] = {"pass@k": d["pass8_120"]["pass@k"], "any_rate": d["pass8_120"].get("any_answer_ok_rate")}
    t2seq = {}
    for tag, fn in (("base", "qwen_rl_c_eval_seq_base.json"), ("g0", "qwen_rl_c_eval_seq_g0.json"),
                    ("g1", "qwen_rl_c_eval_seq_g1.json"), ("g2", "qwen_rl_c_eval_seq_g2.json")):
        d = lj(P(fn))
        if d:
            t2seq[tag] = {"correct": d.get("correct"), "n": d.get("n"), "acc": d.get("acc")}
    t3 = {}
    for tag, fn in (("s0", "qwen_rl_c_eval_s0.json"), ("s1", "qwen_rl_c_eval_s1.json"), ("s2", "qwen_rl_c_eval_s2.json")):
        d = lj(P(fn))
        if d:
            t3[tag] = {k: {"correct": d[k]["correct"], "n": d[k]["n"], "acc": d[k]["acc"]} for k in
                       ("greedy30", "greedy120") if k in d}
            if "pass8_120" in d:
                t3[tag]["pass8_120"] = {"pass@k": d["pass8_120"]["pass@k"], "any_rate": d["pass8_120"].get("any_answer_ok_rate")}
    out = {"t2_batched": t2, "t2_seq520": t2seq, "t3_compressed": t3}
    # strong-base RL division/slash breakdown + behavior from sequential 520 per-row (T2 main)
    seq_split = {}
    seq_oks_by_tag = {}
    for tag, fn in (("base", "qwen_rl_c_eval_seq_base.json"), ("g0", "qwen_rl_c_eval_seq_g0.json"),
                    ("g1", "qwen_rl_c_eval_seq_g1.json"), ("g2", "qwen_rl_c_eval_seq_g2.json")):
        d = lj(P(fn))
        if not d or not d.get("rows") or not d.get("per_row"):
            continue
        rows = d["rows"]; pr = d["per_row"]
        if len(rows) != len(pr):
            continue
        ok_by_i, gold_by_i, plen_by_i = {}, {}, {}
        for k, (r, p) in enumerate(zip(rows, pr)):
            i = int(r.get("index", k))
            ok_by_i[i] = bool(p["oks"][0])
            gold_by_i[i] = str(p["gold"])
            plen_by_i[i] = len(TOK.encode(r.get("prompt", ""), add_special_tokens=False))
        seq_oks_by_tag[tag] = ok_by_i
        seq_split[tag] = {"by_gold_slash": div_split(ok_by_i, gold_by_i), "by_prompt_len": prompt_len_split(ok_by_i, plen_by_i)}
        if tag == "base":
            texts = [p["texts"][0] for p in pr]
            out["full500_seq_behavior"] = behavior_from_texts(texts, [str(p["gold"]) for p in pr],
                                                              [r.get("question", "") for r in rows])
    out["t2_seq_by_slash"] = seq_split
    # add/lost by division between weak100 external and full500 external seq
    if seq_oks_by_tag.get("base"):
        full_ok = seq_oks_by_tag["base"]
        for nm, fn in (("weak100_s0", "weak_sft_eval_100_s0.json"), ("weak100_s1", "weak_sft_eval_100_s1.json"),
                       ("weak100_s2", "weak_sft_eval_100_s2.json")):
            e = lj(P(fn))
            if not e or "greedy520" not in e:
                continue
            pr = e["greedy520"]["per_row"]
            w_ok = {int(p["index"]): bool(p["ok"]) for p in pr}
            gold = {int(p["index"]): str(p["gold"]) for p in pr}
            ids = sorted(set(full_ok) & set(w_ok))
            rec = {}
            for nm2, pred in (("gold_has_slash", lambda g: "/" in g), ("gold_no_slash", lambda g: "/" not in g)):
                sel = [i for i in ids if pred(gold[i])]
                rec[nm2] = {"n": len(sel),
                            "weak_only": sum(1 for i in sel if w_ok[i] and not full_ok[i]),
                            "full_only": sum(1 for i in sel if full_ok[i] and not w_ok[i]),
                            "both": sum(1 for i in sel if full_ok[i] and w_ok[i]),
                            "neither": sum(1 for i in sel if not full_ok[i] and not w_ok[i])}
            out.setdefault("weak100_vs_full500_external_addlost_by_slash", {})[nm] = rec
    t2sum = lj(P("qwen_rl_c_t2_summary.json"))
    if t2sum:
        out["t2_cot_520_seq"] = t2sum.get("cot", {}).get("greedy520_seq")
        out["t2_breakdown_520"] = t2sum.get("cot", {}).get("breakdown_520")
        out["t2_mean_over_seeds"] = t2sum.get("mean_over_seeds")
        out["t2_gaming"] = t2sum.get("gaming")

    if all(k in t2 for k in ("base", "g0", "g1", "g2")):
        rl = [t2[k]["greedy520"]["correct"] for k in ("g0", "g1", "g2")]
        base = t2["base"]["greedy520"]["correct"]
        out["t2_batched_summary"] = {
            "base_520": base, "rl_520": rl, "rl_mean_520": mean(rl),
            "delta_pp": [100.0 * (x - base) / 520 for x in rl],
            "mean_delta_pp": mean([100.0 * (x - base) / 520 for x in rl]),
        }
    if all(k in t2seq for k in ("base", "g0", "g1", "g2")):
        rl = [t2seq[k]["correct"] for k in ("g0", "g1", "g2")]
        base = t2seq["base"]["correct"]
        out["t2_seq520_summary"] = {
            "base_520": base, "rl_520": rl, "rl_mean_520": mean(rl),
            "mean_delta_pp": mean([100.0 * (x - base) / 520 for x in rl]),
        }
    return out


# ---------------------------------------------------------------- RL summaries
def rl_train_summary(tag, path):
    d = lj(path)
    if d is None:
        return None
    st = d.get("steps") or []
    if not st:
        return {"tag": tag, "file": str(path), "error": "no steps"}
    rew = [s["mean_train_reward"] for s in st]
    sat = next((s["step"] for s in st if s["mean_train_reward"] >= 0.99), None)
    def series(k):
        return [s.get(k) for s in st if s.get(k) is not None]
    out = {
        "tag": tag, "file": str(path), "config": d.get("config"), "device": d.get("device"),
        "train_seconds": d.get("train_seconds"), "total_seconds": d.get("total_seconds"),
        "n_steps": len(st), "steps_meta": d.get("mine"),
        "reward_first": rew[0], "reward_last": rew[-1], "reward_min": min(rew), "reward_max": max(rew),
        "reward_mean": mean(rew), "reward_last5_mean": mean(rew[-5:]),
        "reward_sat_step_ge99": sat,
        "frac_mixed_groups": {"first": st[0]["frac_mixed_groups"], "last": st[-1]["frac_mixed_groups"],
                              "mean": mean([s["frac_mixed_groups"] for s in st]),
                              "zero_steps": [s["step"] for s in st if s["frac_mixed_groups"] == 0]},
        "frac_zero_adv_groups_mean": mean([s.get("frac_zero_adv_groups", 0.0) for s in st]),
        "mean_adv_abs_mean": mean([s.get("mean_adv_abs", 0.0) for s in st]),
        "mean_comp_tokens_mean": mean([s.get("mean_comp_tokens", 0.0) for s in st]),
        "kl_k1": {"mean": mean(series("kl_k1")), "max": max(series("kl_k1")) if series("kl_k1") else None,
                  "min": min(series("kl_k1")) if series("kl_k1") else None},
        "kl_k3": {"mean": mean(series("kl_k3")), "max": max(series("kl_k3")) if series("kl_k3") else None},
        "ppo_kl": {"mean": mean(series("ppo_kl")), "max": max(series("ppo_kl")) if series("ppo_kl") else None},
        "clip_frac": {"mean": mean(series("clip_frac")), "max": max(series("clip_frac")) if series("clip_frac") else None},
        "clip_active_frac": {"mean": mean(series("clip_active_frac")), "max": max(series("clip_active_frac")) if series("clip_active_frac") else None},
        "mean_ratio": {"mean": mean(series("mean_ratio")), "min": min(series("mean_ratio")) if series("mean_ratio") else None,
                       "max": max(series("mean_ratio")) if series("mean_ratio") else None},
        "grad_norm": {"mean": mean(series("grad_norm")), "max": max(series("grad_norm")) if series("grad_norm") else None},
        "loss_mean": mean(series("loss")),
        "step_seconds_mean": mean([s.get("step_seconds") for s in st]),
        "per_step": [{"step": s["step"], "reward": s["mean_train_reward"], "frac_mixed": s["frac_mixed_groups"],
                      "frac_zero_adv": s.get("frac_zero_adv_groups"), "loss": s.get("loss"),
                      "kl_k1": s.get("kl_k1"), "kl_k3": s.get("kl_k3"), "ppo_kl": s.get("ppo_kl"),
                      "clip_frac": s.get("clip_frac"), "clip_active_frac": s.get("clip_active_frac"),
                      "mean_ratio": s.get("mean_ratio"), "grad_norm": s.get("grad_norm"),
                      "step_seconds": s.get("step_seconds")} for s in st],
        "saved_adapters": d.get("saved_adapters"),
    }
    return out


def main():
    t0 = time.time()
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "weak_sft_rl_report.py"}
    out["prereg"] = lj(P("weak_sft_rl_prereg.json"))

    # ---- step curve internal
    curve = []
    for tag in CURVE_TAGS:
        s = internal_run_summary(tag, P("..", "reports", "weak_sft_%s.json" % tag))
        if s:
            curve.append(s)
    full = internal_run_summary(FULL, P("..", "reports", "QM8_MAWPS_full_s0.json"))
    if full:
        full["tag"] = "full500_s0"
    out["step_curve_internal"] = [{
        "tag": s["tag"], "steps": s["steps"], "seed": s["seed"], "correct": s["final_correct"],
        "n": s["final_n"], "acc": s["final_acc"], "train_seconds": s["train_seconds"],
        "ms_per_step": s["ms_per_step"], "loss_first50": s["train_loss_first50"],
        "loss_last50": s["train_loss_last50"],
        "len_mean": s["behavior"]["len_mean"], "len_median": s["behavior"]["len_median"],
        "hash4_rate": s["behavior"]["hash4_rate"], "parseable_rate": s["behavior"]["parseable_rate"],
        "all_eq_ok_rate": s["behavior"]["all_eq_ok_rate"], "first_eq_ok_rate": s["behavior"]["first_eq_ok_rate"],
        "strict_support_rate": s["behavior"]["strict_support_rate"],
        "first_eq_support_rate": s["behavior"]["first_eq_support_rate"],
        "grounded_rate": s["behavior"]["grounded_rate"],
        "mean_n_eq": s["behavior"]["mean_n_eq"], "n_eq_1_rate": s["behavior"]["n_eq_1_rate"],
        "truncated_rate": s["behavior"]["truncated_rate"],
        "by_gold_slash": s["by_gold_slash"], "by_prompt_len": s["by_prompt_len"],
    } for s in curve] + ([{
        "tag": full["tag"], "steps": full["steps"], "seed": full["seed"], "correct": full["final_correct"],
        "n": full["final_n"], "acc": full["final_acc"], "train_seconds": full["train_seconds"],
        "ms_per_step": full["ms_per_step"], "loss_first50": full["train_loss_first50"],
        "loss_last50": full["train_loss_last50"],
        "len_mean": full["behavior"]["len_mean"], "len_median": full["behavior"]["len_median"],
        "hash4_rate": full["behavior"]["hash4_rate"], "parseable_rate": full["behavior"]["parseable_rate"],
        "all_eq_ok_rate": full["behavior"]["all_eq_ok_rate"], "first_eq_ok_rate": full["behavior"]["first_eq_ok_rate"],
        "strict_support_rate": full["behavior"]["strict_support_rate"],
        "first_eq_support_rate": full["behavior"]["first_eq_support_rate"],
        "grounded_rate": full["behavior"]["grounded_rate"],
        "mean_n_eq": full["behavior"]["mean_n_eq"], "n_eq_1_rate": full["behavior"]["n_eq_1_rate"],
        "truncated_rate": full["behavior"]["truncated_rate"],
        "by_gold_slash": full["by_gold_slash"], "by_prompt_len": full["by_prompt_len"],
    }] if full else [])

    # full behavior detail
    out["full500_behavior"] = full["behavior"] if full else None
    out["run_meta"] = {s["tag"]: s["meta"] for s in curve}
    if full:
        out["run_meta"][full["tag"]] = full["meta"]
    out["full500_by_gold_slash"] = full["by_gold_slash"] if full else None
    out["full500_by_prompt_len"] = full["by_prompt_len"] if full else None
    # leakage check (raw question normalisation; train vs test)
    def normq(s):
        return " ".join(str(s).lower().split())
    trq = set(normq(r["question"]) for r in RAW["train"] if str(r.get("result", "")).strip() and "####" not in r["question"])
    teq = set(normq(r["question"]) for r in RAW_TEST if str(r.get("result", "")).strip())
    out["leakage_check"] = {"raw_train_q": len(trq), "raw_test_q": len(teq), "raw_train_intersect_test": len(trq & teq),
                            "train_rows_used": 1074, "test_rows_eval": 520,
                            "note": "lm_qwen_loop.build_data trains only on raw['train']; test split only used in evaluate_mid (greedy) and eval_tf_mid"}

    # ---- WEAK100 internal seeds
    w100 = []
    for sd_ in (0, 1, 2):
        s = internal_run_summary("WEAK100_s%d" % sd_, P("..", "reports", "weak_sft_WEAK100_s%d.json" % sd_))
        if s:
            w100.append(s)
    base_mean_internal = None
    if len(w100) == 3:
        cs = [s["final_correct"] for s in w100]
        base_mean_internal = {"corrects": cs, "mean_correct": mean(cs), "mean_acc": mean(cs) / 520,
                              "sd_pp": sd([100.0 * c / 520 for c in cs]), "n": 520}
    out["weak100_internal"] = {"seeds": [{"seed": s["seed"], "correct": s["final_correct"], "n": s["final_n"],
                                          "acc": s["final_acc"], "train_seconds": s["train_seconds"]} for s in w100],
                               "mean": base_mean_internal}

    # ---- external evals
    ext_files = {}
    for name, fn in (("weak100_s0", "weak_sft_eval_100_s0.json"), ("weak100_s1", "weak_sft_eval_100_s1.json"),
                     ("weak100_s2", "weak_sft_eval_100_s2.json")):
        ext_files[name] = fn
    for name in ("weak_rl_base", "weak_rl_s0", "weak_rl_s1", "weak_rl_s2"):
        ext_files[name] = "%s.json" % ("weak_sft_eval_selected_base" if name == "weak_rl_base" else name.replace("weak_rl", "weak_rl_eval"))
    for name, fn in (("weak25_s0", "weak_sft_eval_25_s0.json"), ("weak50_s0", "weak_sft_eval_50_s0.json"),
                     ("weak75_s0", "weak_sft_eval_75_s0.json"), ("weak200_s0", "weak_sft_eval_200_s0.json")):
        ext_files[name] = fn
    # pass8 for selected weak base: separate file weak_rl_eval_base.json (preferred) or weak_sft_eval_base.json
    evals = {}
    for name, fn in ext_files.items():
        e = external_eval_summary(name, P(fn))
        if e:
            evals[name] = e
    # allow base eval to live in weak_rl_eval_base.json
    if "weak_rl_base" not in evals:
        e = external_eval_summary("weak_rl_base", P("weak_rl_eval_base.json"))
        if e:
            evals["weak_rl_base"] = e
    out["external_evals"] = {}
    for name, e in evals.items():
        rec = {"adapter": e.get("adapter")}
        for k in ("greedy30", "greedy120", "greedy520"):
            if k in e:
                rec[k] = {"correct": e[k]["correct"], "n": e[k]["n"], "acc": e[k]["acc"]}
        if "pass8_120" in e:
            rec["pass8_120"] = {"n": e["pass8_120"]["n"], "pass@k": e["pass8_120"]["pass@k"],
                                "any_answer_ok_rate": e["pass8_120"]["any_answer_ok_rate"],
                                "cot": e["pass8_120"]["cot"]}
        out["external_evals"][name] = rec

    # WEAK100 external 3 seeds
    if all(("weak100_s%d" % sd_) in evals for sd_ in (0, 1, 2)):
        w_ext = {}
        for k in ("greedy520", "greedy120", "greedy30"):
            if not all(k in evals["weak100_s%d" % sd_] for sd_ in (0, 1, 2)):
                continue
            cs = [evals["weak100_s%d" % sd_][k]["correct"] for sd_ in (0, 1, 2)]
            ns = [evals["weak100_s%d" % sd_][k]["n"] for sd_ in (0, 1, 2)]
            w_ext[k] = {"corrects": cs, "ns": ns, "mean_correct": mean(cs),
                        "mean_acc": mean([c / n for c, n in zip(cs, ns)]),
                        "sd_pp": sd([100.0 * c / n for c, n in zip(cs, ns)])}
        out["weak100_external"] = w_ext

    # behavior for external weak100 (using greedy520 where available)
    out["weak100_external_behavior"] = {}
    for nm in ("weak100_s0", "weak100_s1", "weak100_s2"):
        e = evals.get(nm)
        if e and "greedy520" in e:
            pr = e["greedy520"]["per_row"]
            out["weak100_external_behavior"][nm] = behavior_from_texts(
                [p["text"] for p in pr], [p["gold"] for p in pr], [p["question"] for p in pr])

    # ---- RL
    mine = lj(P("weak_rl_mine.json"))
    mines = {}
    for sd_ in (0, 1, 2):
        m_ = lj(P("weak_rl_mine_s%d.json" % sd_))
        if m_:
            mines["s%d" % sd_] = m_
    if mine and not mines:
        mines["shared"] = mine
    if mines:
        def mine_summary(m_):
            mp = m_.get("mixed_pool") or []
            return {
                "mine_n": m_.get("mine_n"), "mine_group": m_.get("mine_group"), "mine_seed": m_.get("mine_seed"),
                "min_mixed": m_.get("min_mixed"), "mined_rows": m_.get("mined_rows"),
                "extended_rows": m_.get("extended_rows"), "counts": m_.get("counts"),
                "mine_seconds": m_.get("mine_seconds"), "leakage": m_.get("leakage"),
                "mixed_golds": [x.get("gold") for x in mp],
                "mixed_n_correct": [x.get("n_correct") for x in mp],
                "mixed_train_index": [x.get("train_index") for x in mp],
            }
        out["rl_mine"] = {"by_seed": {k: mine_summary(v) for k, v in mines.items()}}
        if len(mines) == 1:
            out["rl_mine"].update(mine_summary(list(mines.values())[0]))
    rl_runs = {}
    for sd_ in (0, 1, 2):
        r = rl_train_summary("weak_rl_s%d" % sd_, P("weak_rl_s%d.json" % sd_))
        if r:
            rl_runs[sd_] = r
    out["rl_runs"] = rl_runs

    # external greedy520 behavior + division split for every adapter with greedy520
    ext_behavior, ext_split, ext_oks = {}, {}, {}
    for nm, e in evals.items():
        if "greedy520" not in e:
            continue
        pr = e["greedy520"]["per_row"]
        prs = sorted(pr, key=lambda p: p["index"])
        ext_behavior[nm] = behavior_from_texts([p["text"] for p in prs], [p["gold"] for p in prs],
                                               [p["question"] for p in prs])
        ok_i = {int(p["index"]): bool(p["ok"]) for p in prs}
        gold_i = {int(p["index"]): str(p["gold"]) for p in prs}
        plen_i = {int(p["index"]): len(TOK.encode("Question: %s\nAnswer:" % (p.get("question") or ""), add_special_tokens=False)) for p in prs}
        ext_oks[nm] = ok_i
        ext_split[nm] = {"by_gold_slash": div_split(ok_i, gold_i), "by_prompt_len": prompt_len_split(ok_i, plen_i)}
    out["external_behavior_520"] = ext_behavior
    out["external_by_gold_slash_520"] = {k: v["by_gold_slash"] for k, v in ext_split.items()}
    out["external_by_prompt_len_520"] = {k: v["by_prompt_len"] for k, v in ext_split.items()}

    # slash-row CoT support (does the division-gold gain come with strict support or only first-eq?)
    def slash_support_from_cots(items):
        # items: list of (gold, ok, cot_dict)
        res = {}
        for nm2, pred in (("gold_has_slash", lambda g: "/" in g), ("gold_no_slash", lambda g: "/" not in g)):
            sel = [(g, ok, c) for g, ok, c in items if pred(g)]
            res[nm2] = {"n": len(sel), "ok": sum(1 for g, ok, c in sel if ok),
                        "first_eq_support": sum(1 for g, ok, c in sel if c.get("first_eq_support")),
                        "strict_support": sum(1 for g, ok, c in sel if c.get("strict_support")),
                        "ok_and_first_eq": sum(1 for g, ok, c in sel if ok and c.get("first_eq_support")),
                        "ok_and_strict": sum(1 for g, ok, c in sel if ok and c.get("strict_support"))}
        return res
    out["slash_support_520"] = {}
    for nm, e in evals.items():
        if "greedy520" in e:
            prs = sorted(e["greedy520"]["per_row"], key=lambda p: p["index"])
            out["slash_support_520"][nm] = slash_support_from_cots(
                [(str(p["gold"]), bool(p["ok"]), p.get("cot") or {}) for p in prs])
    fs_ = lj(P("qwen_rl_c_eval_seq_base.json"))
    if fs_ and fs_.get("rows") and fs_.get("per_row"):
        items = []
        for r, p in zip(fs_["rows"], fs_["per_row"]):
            cm = cot_metrics(p["texts"][0], str(p["gold"]), question=r.get("question", ""), max_new=56)
            items.append((str(p["gold"]), bool(p["oks"][0]), cm))
        out["slash_support_520"]["full500_external_seq"] = slash_support_from_cots(items)

    def addlost_by_slash(base_ok, rl_ok, gold):
        ids = sorted(set(base_ok) & set(rl_ok) & set(gold))
        rec = {}
        for nm2, pred in (("gold_has_slash", lambda g: "/" in g), ("gold_no_slash", lambda g: "/" not in g)):
            sel = [i for i in ids if pred(gold[i])]
            rec[nm2] = {"n": len(sel),
                        "rl_only": sum(1 for i in sel if rl_ok[i] and not base_ok[i]),
                        "base_only": sum(1 for i in sel if base_ok[i] and not rl_ok[i]),
                        "both": sum(1 for i in sel if base_ok[i] and rl_ok[i]),
                        "neither": sum(1 for i in sel if not base_ok[i] and not rl_ok[i])}
        return rec

    # gold map for external rows
    gold_map = {}
    for nm, e in evals.items():
        if "greedy520" in e:
            for p in e["greedy520"]["per_row"]:
                gold_map[int(p["index"])] = str(p["gold"])


    # pairwise: RL seed s vs matched weak base s
    base_keys = {0: "weak100_s0", 1: "weak100_s1", 2: "weak100_s2"}
    rl_keys = {0: "weak_rl_s0", 1: "weak_rl_s1", 2: "weak_rl_s2"}
    pairwise = []
    for sd_ in (0, 1, 2):
        b = evals.get(base_keys[sd_])
        r = evals.get(rl_keys[sd_])
        if not b or not r:
            continue
        rec = {"seed": sd_, "base": base_keys[sd_], "rl": rl_keys[sd_]}
        for k in ("greedy30", "greedy120", "greedy520"):
            rec[k] = paired_from_rows(b, r, k)
        rec["pass8_120"] = passk_paired(b, r)
        rec["addlost_by_slash"] = addlost_by_slash(ext_oks.get(base_keys[sd_], {}), ext_oks.get(rl_keys[sd_], {}), gold_map)
        pairwise.append(rec)
    # also RL seeds vs WEAK100_s0 base (common-base view) and vs external base mean
    pairwise_s0 = []
    for sd_ in (0, 1, 2):
        b = evals.get("weak100_s0")
        r = evals.get(rl_keys[sd_])
        if not b or not r:
            continue
        rec = {"seed": sd_, "base": "weak100_s0", "rl": rl_keys[sd_]}
        for k in ("greedy30", "greedy120", "greedy520"):
            rec[k] = paired_from_rows(b, r, k)
        rec["pass8_120"] = passk_paired(b, r)
        rec["addlost_by_slash"] = addlost_by_slash(ext_oks.get("weak100_s0", {}), ext_oks.get(rl_keys[sd_], {}), gold_map)
        pairwise_s0.append(rec)
    if pairwise:
        pairwise = add_holm(pairwise)
    if pairwise_s0:
        pairwise_s0 = add_holm(pairwise_s0)
    out["rl_pairwise_matched_base"] = pairwise
    out["rl_pairwise_common_s0"] = pairwise_s0

    # RL 3-seed mean external
    if all(rl_keys[sd_] in evals for sd_ in (0, 1, 2)):
        rl_mean = {}
        for k in ("greedy520", "greedy120", "greedy30"):
            cs = [evals[rl_keys[sd_]][k]["correct"] for sd_ in (0, 1, 2)]
            ns = [evals[rl_keys[sd_]][k]["n"] for sd_ in (0, 1, 2)]
            rl_mean[k] = {"corrects": cs, "ns": ns, "mean_correct": mean(cs), "mean_acc": mean([c / n for c, n in zip(cs, ns)]),
                          "sd_pp": sd([100.0 * c / n for c, n in zip(cs, ns)])}
        out["rl_external_mean"] = rl_mean

    # matched base external mean (same 3 bases s0/s1/s2)
    if all((base_keys[sd_] in evals and all(k in evals[base_keys[sd_]] for k in ("greedy520", "greedy120", "greedy30"))) for sd_ in (0, 1, 2)):
        bm = {}
        for k in ("greedy520", "greedy120", "greedy30"):
            cs = [evals[base_keys[sd_]][k]["correct"] for sd_ in (0, 1, 2)]
            ns = [evals[base_keys[sd_]][k]["n"] for sd_ in (0, 1, 2)]
            bm[k] = {"corrects": cs, "mean_correct": mean(cs), "mean_acc": mean([c / n for c, n in zip(cs, ns)]),
                     "sd_pp": sd([100.0 * c / n for c, n in zip(cs, ns)])}
        out["matched_base_external_mean"] = bm

    # ---- behavior: internal weak100 vs full500 and external s1/s2 vs full base (batched/seq)
    def pair_behavior(a, b):
        if not a or not b:
            return None
        oa = a["oks"]; ob = b["oks"]
        n = min(len(oa), len(ob))
        both = sum(1 for i in range(n) if oa[i] and ob[i])
        a_only = sum(1 for i in range(n) if oa[i] and not ob[i])
        b_only = sum(1 for i in range(n) if (not oa[i]) and ob[i])
        neither = sum(1 for i in range(n) if (not oa[i]) and (not ob[i]))
        pb = paired_binary(ob[:n], oa[:n], n_boot=5000, seed=12345)
        return {"n": n, "a_correct": sum(oa[:n]), "b_correct": sum(ob[:n]), "both_correct": both,
                "a_only": a_only, "b_only": b_only, "neither": neither,
                "mcnemar_p": mcnemar_exact(a_only, b_only),
                "delta_pp": 100.0 * (sum(oa[:n]) - sum(ob[:n])) / n,
                "boot_ci_low_pp": pb.get("boot_ci_low_pp"), "boot_ci_high_pp": pb.get("boot_ci_high_pp")}
    beh_pairs = {}
    for s in w100:
        if full:
            beh_pairs["%s_vs_full500_internal" % s["tag"]] = pair_behavior(s, full)
    # external weak s1/s2 vs external full base (seq 520 and t2 batched 520)
    full_ext_pr = None
    fseq = lj(P("qwen_rl_c_eval_seq_base.json"))
    if fseq and fseq.get("rows") and fseq.get("per_row"):
        full_ext_pr = {int(r["index"]): bool(p["oks"][0]) for r, p in zip(fseq["rows"], fseq["per_row"])}
    out["pair_behavior_internal"] = beh_pairs
    if full_ext_pr:
        full_ext_oks = [full_ext_pr[i] for i in sorted(full_ext_pr)]
        full_ext = {"oks": full_ext_oks}
        for nm in ("weak100_s0", "weak100_s1", "weak100_s2"):
            e = evals.get(nm)
            if e and "greedy520" in e:
                # reorder weak external by index
                prs = sorted(e["greedy520"]["per_row"], key=lambda p: p["index"])
                w = {"oks": [p["ok"] for p in prs]}
                beh_pairs["%s_vs_full500_external_seq" % nm] = pair_behavior(w, full_ext)
                # division split
                oks_i = {p["index"]: p["ok"] for p in prs}
                gold_i = {p["index"]: p["gold"] for p in prs}
                out.setdefault("weak_external_by_gold_slash", {})[nm] = div_split(oks_i, gold_i)

    # ---- optional exploratory RL on the true weak base WEAK25_s0 (1 seed, if run)
    w25 = {}
    for nm, fn in (("base", "weak_sft_eval_25_s0.json"), ("rl_s0", "weak_rl25_eval_s0.json")):
        e = external_eval_summary(nm, P(fn))
        if e:
            w25[nm] = e
    if w25:
        w25out = {}
        for nm, e in w25.items():
            rec = {"adapter": e.get("adapter")}
            for k in ("greedy30", "greedy120", "greedy520"):
                if k in e:
                    rec[k] = {"correct": e[k]["correct"], "n": e[k]["n"], "acc": e[k]["acc"]}
            if "pass8_120" in e:
                rec["pass8_120"] = {"pass@k": e["pass8_120"]["pass@k"], "any_answer_ok_rate": e["pass8_120"].get("any_answer_ok_rate")}
            w25out[nm] = rec
        rl_tr = rl_train_summary("weak_rl25_s0", P("weak_rl25_s0.json"))
        if rl_tr:
            w25out["train"] = rl_tr
        m25 = lj(P("weak_rl25_mine.json"))
        if m25:
            w25out["mine"] = {"counts": m25.get("counts"), "mine_seconds": m25.get("mine_seconds"),
                              "extended_rows": m25.get("extended_rows"), "min_mixed": m25.get("min_mixed")}
        if "base" in w25 and "rl_s0" in w25:
            rec = {"seed": 0, "base": "weak25_s0", "rl": "weak_rl25_s0"}
            for k in ("greedy30", "greedy120", "greedy520"):
                rec[k] = paired_from_rows(w25["base"], w25["rl_s0"], k)
            rec["pass8_120"] = passk_paired(w25["base"], w25["rl_s0"])
            add_holm([rec])
            w25out["pairwise"] = rec
            w25out["base_behavior"] = behavior_from_texts(
                [p["text"] for p in sorted(w25["base"]["greedy520"]["per_row"], key=lambda p: p["index"])],
                [p["gold"] for p in sorted(w25["base"]["greedy520"]["per_row"], key=lambda p: p["index"])],
                [p["question"] for p in sorted(w25["base"]["greedy520"]["per_row"], key=lambda p: p["index"])])
            w25out["rl_behavior"] = behavior_from_texts(
                [p["text"] for p in sorted(w25["rl_s0"]["greedy520"]["per_row"], key=lambda p: p["index"])],
                [p["gold"] for p in sorted(w25["rl_s0"]["greedy520"]["per_row"], key=lambda p: p["index"])],
                [p["question"] for p in sorted(w25["rl_s0"]["greedy520"]["per_row"], key=lambda p: p["index"])])
        out["weak25_exploratory"] = w25out

    # ---- comparators
    out["strong_comparators"] = strong_comparators()

    # ---- verdict
    verdict = {"note": "computed from available files at generation time"}
    bm = out.get("matched_base_external_mean")
    rm = out.get("rl_external_mean")
    if bm and rm and "greedy520" in bm and "greedy520" in rm:
        b_accs = [100.0 * c / 520 for c in bm["greedy520"]["corrects"]]
        r_accs = [100.0 * c / 520 for c in rm["greedy520"]["corrects"]]
        deltas = [r - b for r, b in zip(r_accs, b_accs)]
        mean_delta = mean(deltas)
        # strong comparators
        sc = out["strong_comparators"]
        thr_seq = sc.get("t2_seq520_summary", {}).get("mean_delta_pp", 3.65)
        thr_bat = sc.get("t2_batched_summary", {}).get("mean_delta_pp", 3.59)
        strong_rl_bat = round(100.0 * sc.get("t2_batched_summary", {}).get("rl_mean_520", 439.6667) / 520, 4)
        strong_rl_seq = round(100.0 * sc.get("t2_seq520_summary", {}).get("rl_mean_520", 440.0) / 520, 4)
        strong_base_bat = round(100.0 * sc.get("t2_batched_summary", {}).get("base_520", 421) / 520, 4)
        weak100_mean_ext = None
        if out.get("weak100_external") and "greedy520" in out["weak100_external"]:
            weak100_mean_ext = 100.0 * out["weak100_external"]["greedy520"]["mean_acc"]
        stats_clear = False
        if pairwise:
            n_pos = sum(1 for p in pairwise if p.get("greedy520") and p["greedy520"]["delta_pp"] > 0)
            n_sig = sum(1 for p in pairwise if p.get("greedy520") and p["greedy520"]["mcnemar_p"] < 0.05)
            n_holm = sum(1 for p in pairwise if p.get("greedy520") and p.get("greedy520", {}).get("holm_3seeds_p", 1.0) < 0.05)
            stats_clear = (mean_delta > 0 and n_pos >= 2 and n_sig >= 2 and n_holm >= 1)
            verdict.update({"n_pos_520": n_pos, "n_raw_p_lt_05_520": n_sig, "n_holm3_lt_05_520": n_holm,
                            "n_seeds": len(pairwise), "stats_clear": stats_clear})
        verdict.update({
            "matched_base_520_accs_pp": b_accs, "rl_520_accs_pp": r_accs, "paired_delta_pp": deltas,
            "mean_delta_pp": mean_delta, "strong_base_500_sft_520_pp": strong_base_bat,
            "strong_rl_500_3seed_mean_520_pp_batched": strong_rl_bat, "strong_rl_500_3seed_mean_520_pp_seq": strong_rl_seq,
            "strong_threshold_seq_pp": thr_seq, "strong_threshold_batched_pp": thr_bat,
            "weak100_base_3seed_mean_external_520_pp": weak100_mean_ext,
            "larger_gain_than_strong": bool(mean_delta > thr_seq),
            "larger_gain_than_strong_batched_thr": bool(mean_delta > thr_bat),
            "rl_mean_gt_weak100_base3_mean": bool(weak100_mean_ext is not None and mean(rm["greedy520"]["corrects"]) / 520 * 100.0 > weak100_mean_ext),
            "rl_mean_gt_strong_base": bool(mean(r_accs) > strong_base_bat),
            "rl_mean_gt_strong_rl": bool(mean(r_accs) > strong_rl_bat),
        })
        if mean_delta > thr_seq and mean(r_accs) > strong_rl_bat:
            cat = "YES: larger gain than strong-base RL mean AND higher absolute than strong RL mean"
        elif mean_delta > thr_seq and mean(r_accs) <= strong_rl_bat:
            cat = "PARTIAL_A: larger gain than strong-base RL mean BUT absolute mean still below strong RL mean"
        elif mean(r_accs) > strong_rl_bat and mean_delta <= thr_seq:
            cat = "PARTIAL_B: absolute mean above strong RL mean BUT gain not larger than strong-base mean"
        elif mean_delta <= thr_seq and mean(r_accs) <= strong_base_bat:
            cat = "NO: gain not larger than strong-base mean AND absolute mean below strong 500-step SFT base"
        else:
            cat = "NO/BOUNDARY: gain not larger and absolute not above strong RL mean"
        verdict["category_vs_strong500"] = cat
        verdict["stats_label"] = "clear" if stats_clear else ("weak/mixed" if mean_delta > 0 else "negative")
        # weak100-specific
        if weak100_mean_ext is not None:
            verdict["vs_weak100_3seed_mean"] = {
                "weak100_base_mean_pp": weak100_mean_ext, "rl_mean_pp": mean(r_accs),
                "rl_minus_weak100mean_pp": mean(r_accs) - weak100_mean_ext,
                "rl_mean_gt_weak100_base_mean": bool(mean(r_accs) > weak100_mean_ext),
            }
    out["verdict"] = verdict
    out["report_seconds"] = time.time() - t0

    # save (strip huge per-row duplicates? keep moderate: drop file_preds and per_row from eval summary already not stored)
    outp = P("weak_sft_rl_summary.json")
    tmp = str(outp) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, outp)
    print("saved", outp)
    print("verdict:", json.dumps(verdict, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()

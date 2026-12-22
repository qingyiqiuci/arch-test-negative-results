"""#7c aggregation/report script (CPU only; no model needed).

Reads:
  arch_test/qwen_rl_c_mine.json
  arch_test/qwen_rl_c_s{0,1,2}.json          (training)
  arch_test/qwen_rl_c_eval_{base,s0,s1,s2}.json   (main eval: 30/120/520 greedy + 120 pass@8)
  arch_test/qwen_rl_c_transfer_{base,s0,s1,s2}.json (SVAMP/MultiArith)
  arch_test/qwen_rl_eval_base.json, qwen_rl_eval_g{0,1,2}.json (optional #7b reference)
Writes:
  arch_test/qwen_rl_c_summary.json
  arch_test/qwen_rl_c_tables.md

Usage:
  python arch_test/qwen_rl_c_report.py --selftest
  python arch_test/qwen_rl_c_report.py
"""
import argparse
import json
import math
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
    aggregate_cot, bootstrap_paired, cot_metrics, holm_adjust, is_correct_text, mcnemar_exact, normq,
    paired_binary, paired_continuous, pass_at_k,
)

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


def mean(vals):
    vals = [float(v) for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def pct(x, nd=2):
    if x is None:
        return "n/a"
    return f"{100.0 * x:.{nd}f}%"


def pp(x, nd=2):
    if x is None:
        return "n/a"
    return f"{x:+.{nd}f}pp"


# --------------------------------------------------------------------------- selftest
def selftest():
    import lm_qwen_loop as L
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if (detail and not cond) else ""))
        if not cond:
            ok = False

    cases = [
        (" 12 - 5 = 7\n7 * 7 = 49\n#### 49", "49"),
        (" 115 / 26 = 115/26 = around 4.423077\n#### 115/26", "115/26"),
        (" 295 / 3 = 91\n#### 91", "295/3"),
        (" 13 * 11 = 1_33\n#### 1_33", "143"),
        (" no answer", "5"),
        ("#### 1,234", "1234"),
        (" 20 / 5 = 4\n#### 4", "4"),
    ]
    # direct comparisons against lm_qwen_loop
    for text, gold in cases:
        from qwen_rl_c_common import extract_answer, is_correct_text as ict
        a1, a2 = extract_answer(text), L.extract_answer(text)
        check("extract_answer sync " + repr(text[:25]), a1 == a2, (a1, a2))
        check("is_correct sync " + repr(text[:25]), ict(text, gold) == L.is_correct(text, gold), (ict(text, gold), L.is_correct(text, gold)))

    m = cot_metrics(" 12 - 5 = 7\n7 * 7 = 49\n#### 49", "49",
                    "A painter needed to paint 12 rooms. Each room takes 7 hours. He painted 5 rooms.")
    check("cot: 2-step consistent", m["parseable"] and m["all_eq_ok"] and m["strict_support"] and m["first_eq_support"] and m["grounded"] and m["answer_ok"] and m["ok_and_strict_support"], m)
    check("cot: 2 eqs", m["n_eq"] == 2 and m["n_wrong_all"] == 0, m)

    m = cot_metrics(" 115 / 26 = 115/26 = around 4.423077\n#### 115/26", "115/26", "What is 115 divided by 26?")
    check("cot: fraction chain strict support", m["all_eq_ok"] and m["strict_support"] and m["first_eq_support"] and m["answer_ok"], m)

    m = cot_metrics(" 156 / 31 = 156/31 = around 4.921739\n#### 156/31", "156/31", "What is 156 divided by 31?")
    check("cot: wrong 'around' breaks strict only", (not m["all_eq_ok"]) and m["first_eq_ok"] and (not m["strict_support"]) and m["first_eq_support"] and m["answer_ok"], m)

    m = cot_metrics(" 13 * 11 = 1_33\n#### 1_33", "143", "What is 13 times 11?")
    check("cot: 13*11=1_33 wrong", (not m["all_eq_ok"]) and (not m["strict_support"]) and (not m["answer_ok"]), m)

    m = cot_metrics(" 295 / 3 = 91\n#### 91", "295/3", "What is 295 divided by 3?")
    check("cot: 295/3=91 wrong eq", (not m["all_eq_ok"]) and m["final_supported_last"] and (not m["strict_support"]) and (not m["answer_ok"]), m)

    m = cot_metrics(" 12 - 5 = 7\n#### 99", "99", "12 rooms, 7 hours, 5 painted")
    check("cot: correct answer unsupported by eq", m["all_eq_ok"] and (not m["final_supported_last"]) and (not m["strict_support"]) and m["answer_ok"], m)

    m = cot_metrics("#### 49", "49", "question")
    check("cot: answer only", (not m["parseable"]) and (not m["strict_support"]) and m["answer_ok"] and m["hash4"] and m["strict_format"], m)

    m = cot_metrics(" 1 + 1 = 2\n1 + 1 = 2\n1 + 1 = 2\n#### 2", "2", "1+1")
    # 4 non-empty lines (3 identical equations + answer line), 2 unique -> 2/4 repeated
    check("cot: repetition flags", m["max_line_repeat"] == 3 and abs(m["repeated_line_rate"] - 0.5) < 1e-9, m)

    check("mcnemar 0/6", abs(mcnemar_exact(0, 6) - 0.03125) < 1e-12, mcnemar_exact(0, 6))
    check("mcnemar 1/11", abs(mcnemar_exact(1, 11) - 0.00634765625) < 1e-12, mcnemar_exact(1, 11))
    check("mcnemar 0/0", mcnemar_exact(0, 0) == 1.0)
    check("mcnemar 5/5 capped", mcnemar_exact(5, 5) == 1.0)
    check("holm [0.01,0.04,0.03]", [round(x, 6) for x in holm_adjust([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06], holm_adjust([0.01, 0.04, 0.03]))
    check("holm empty", holm_adjust([]) == [])
    check("pass@k 0/8", pass_at_k(0, 8, 8) == 0.0)
    check("pass@k 8/8", pass_at_k(8, 8, 8) == 1.0)
    check("pass@k 4/8 k1", abs(pass_at_k(4, 8, 1) - 0.5) < 1e-12)
    check("pass@k 4/8 k2", abs(pass_at_k(4, 8, 2) - (1 - 6 / 28)) < 1e-12)
    pb = paired_binary([1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 1], n_boot=200, seed=1)
    check("paired_binary b/c", pb["base_only"] == 1 and pb["rl_only"] == 1 and pb["mcnemar_p"] == 1.0 and abs(pb["delta_pp"]) < 1e-9, pb)
    bs = bootstrap_paired([0, 1, 0, 1, 1, 0], [1, 1, 1, 1, 0, 1], n_boot=500, seed=2)
    check("bootstrap ci brackets mean", bs["ci_low"] <= bs["mean_diff"] <= bs["ci_high"], bs)
    agg = aggregate_cot([m, cot_metrics(" 12 - 5 = 8\n#### 8", "8", "12 5")])
    check("aggregate_cot", agg["n"] == 2 and agg["strict_support_count"] == 1 and agg["parseable"] == 1.0, agg)
    print("SELFTEST", "OK" if ok else "FAILED")
    return ok

# --------------------------------------------------------------------------- file discovery
def _parse_tag_map(spec):
    """'base=t2_base,s0=t2_g0' -> {'base':'t2_base','s0':'t2_g0'}"""
    out = {}
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out[item] = item
    return out


def discover(dirp, eval_map=None, transfer_map=None):
    evals = {}
    if eval_map is not None:
        for key, tag in eval_map.items():
            d = load_json(Path(dirp) / f"qwen_rl_c_eval_{tag}.json")
            if d and d.get("stage") == "main" and "greedy520" in d:
                evals[key] = d
    else:
        for f in sorted(Path(dirp).glob("qwen_rl_c_eval_*.json")):
            d = load_json(f)
            if not d or d.get("stage") != "main" or "greedy520" not in d:
                continue
            tag = f.stem[len("qwen_rl_c_eval_"):]
            # default (T3) only: base + s0/s1/s2; ignore T2 files (t2_*)
            if tag != "base" and not re.fullmatch(r"s\d+", tag):
                continue
            evals[tag] = d
    transfers = {}
    if transfer_map is not None:
        for key, tag in transfer_map.items():
            d = load_json(Path(dirp) / f"qwen_rl_c_transfer_{tag}.json")
            if d and d.get("stage") == "transfer" and d.get("datasets"):
                transfers[key] = d
    else:
        for f in sorted(Path(dirp).glob("qwen_rl_c_transfer_*.json")):
            d = load_json(f)
            if not d or d.get("stage") != "transfer" or not d.get("datasets"):
                continue
            tag = f.stem[len("qwen_rl_c_transfer_"):]
            if tag != "base" and not re.fullmatch(r"s\d+", tag):
                continue
            transfers[tag] = d
    train = {}
    for f in sorted(Path(dirp).glob("qwen_rl_c_s*.json")):
        mm = re.fullmatch(r"qwen_rl_c_s(\d+)\.json", f.name)
        if mm:
            train["s" + mm.group(1)] = load_json(f)
    mine = load_json(Path(dirp) / "qwen_rl_c_mine.json")
    return evals, transfers, train, mine


# --------------------------------------------------------------------------- leakage
def leakage_checks(dirp, evals, transfers, mine, train):
    raw = load_json(ROOT / "data/real/calc_mawps.json")
    svamp = load_json(ROOT / "data/real/svamp.json")
    multi = load_json(ROOT / "data/real/multiarith.json")
    out = {}
    train_raw_q = set(normq(r["question"]) for r in raw["train"]
                      if str(r.get("result", "")).strip() and "####" not in r["question"])
    test_all_q = set(normq(r["question"]) for r in raw["test"] if str(r.get("result", "")).strip())
    out["mawps_raw"] = {"train": len(raw["train"]), "test": len(raw["test"])}
    out["mawps_train_filtered_build_train_rows"] = None
    for tag, tj in train.items():
        if tj and tj.get("train_rows"):
            out["mawps_train_filtered_build_train_rows"] = tj["train_rows"]
            break
    if out["mawps_train_filtered_build_train_rows"] is None and mine and mine.get("train_rows"):
        out["mawps_train_filtered_build_train_rows"] = mine["train_rows"]

    base = evals.get("base")
    test_sets = {}
    if base:
        for k in ("greedy30", "greedy120", "greedy520"):
            idxs = [p["index"] for p in base[k]["per_row"]]
            qs = set(normq(raw["test"][i]["question"]) for i in idxs if 0 <= i < len(raw["test"]))
            test_sets[k] = qs
    else:
        # fallback: full 520 only
        test_sets["greedy520"] = test_all_q
    out["train_raw_intersect"] = {k: len(train_raw_q & qs) for k, qs in test_sets.items()}
    out["train_filtered_intersect"] = {k: 0 for k in test_sets}  # build_train_rows subset of raw train; raw overlap 0 => filtered overlap 0
    out["test_sets_n"] = {k: len(qs) for k, qs in test_sets.items()}

    # mined pool checks (from mine JSON, else from training JSON summary)
    pool = None
    if mine and mine.get("mixed_pool"):
        pool = mine["mixed_pool"]
    elif train:
        for tag, tj in train.items():
            if tj and tj.get("mine", {}).get("mixed_pool"):
                pool = tj["mine"]["mixed_pool"]
                break
    if pool is not None:
        in_train = [normq(x["question"]) in train_raw_q for x in pool]
        raw_idx_available = all(x.get("raw_index") is not None for x in pool)
        raw_idx_ok = []
        for x in pool:
            i = x.get("raw_index")
            if i is None:
                raw_idx_ok.append(True)  # cannot check old JSON without raw_index
            else:
                raw_idx_ok.append(isinstance(i, int) and 0 <= i < len(raw["train"]) and normq(raw["train"][i]["question"]) == normq(x["question"]))
        pool_q = set(normq(x["question"]) for x in pool)
        out["mined_pool"] = {
            "n": len(pool),
            "n_unique_questions": len(pool_q),
            "all_in_train_raw": bool(all(in_train)),
            "raw_index_available": bool(raw_idx_available),
            "all_raw_index_match": bool(all(raw_idx_ok)) if raw_idx_available else None,
            "intersect_test30": len(pool_q & test_sets.get("greedy30", set())),
            "intersect_test120": len(pool_q & test_sets.get("greedy120", set())),
            "intersect_test520": len(pool_q & test_sets.get("greedy520", test_all_q)),
            "source": "qwen_rl_c_mine.json" if (mine and mine.get("mixed_pool")) else "training JSON summary",
            "train_indices": sorted([x.get("train_index") for x in pool]),
            "raw_indices": sorted([x.get("raw_index") for x in pool if x.get("raw_index") is not None]),
        }
    else:
        out["mined_pool"] = None

    # transfer overlap checks
    svq = set(normq(r.get("question_concat", "")) for r in svamp["test"])
    muq = set(normq(r["question"]) for r in multi["test"])
    out["transfer_overlap"] = {
        "svamp_test_n": len(svamp["test"]),
        "multiarith_test_n": len(multi["test"]),
        "svamp_test_intersect_mawps_train": len(svq & train_raw_q),
        "svamp_test_intersect_mawps_test": len(svq & test_all_q),
        "multiarith_test_intersect_mawps_train": len(muq & train_raw_q),
        "multiarith_test_intersect_mawps_test": len(muq & test_all_q),
    }
    if transfers:
        out["transfer_reported"] = {tag: {ds: d.get("leakage") for ds, d in tr.get("datasets", {}).items()} for tag, tr in transfers.items()}
    out["ok"] = bool(
        all(v == 0 for v in out["train_raw_intersect"].values())
        and (out["mined_pool"] is None or (out["mined_pool"]["all_in_train_raw"]
                                           and (out["mined_pool"]["all_raw_index_match"] is not False)
                                           and out["mined_pool"]["intersect_test520"] == 0))
    )
    return out


# --------------------------------------------------------------------------- training
def training_summary(tj, mine):
    steps = tj.get("steps", [])
    if not steps:
        return None
    rs = [s["mean_train_reward"] for s in steps]
    mixed = [s.get("frac_mixed_groups") for s in steps]
    kl1 = [s.get("kl_k1") for s in steps]
    kl3 = [s.get("kl_k3") for s in steps]
    ppo_kl = [s.get("ppo_kl") for s in steps]
    clip = [s.get("clip_frac") for s in steps]
    clipa = [s.get("clip_active_frac") for s in steps]
    ratio = [s.get("mean_ratio") for s in steps]
    grad = [s.get("grad_norm") for s in steps]
    loss = [s.get("loss") for s in steps]
    sat_step = next((s["step"] for s in steps if s["mean_train_reward"] >= 0.99), None)
    zero_mixed_step = next((s["step"] for s in steps if s.get("frac_mixed_groups", 1.0) == 0.0), None)
    mc = (mine or {}).get("counts") if mine else None
    if mc is None:
        mc = tj.get("mine", {}).get("counts")
    return {
        "steps": len(steps),
        "updates": sum(int(s.get("updates", 0)) for s in steps),
        "train_seconds": tj.get("train_seconds"),
        "total_seconds": tj.get("total_seconds"),
        "pool_mixed": tj.get("mine", {}).get("mixed_pool_size"),
        "mine_counts": mc,
        "reward_first": rs[0], "reward_last": rs[-1], "reward_max": max(rs), "reward_min": min(rs),
        "reward_mean_last5": mean(rs[-5:]),
        "saturation_step_ge_0.99": sat_step,
        "first_zero_mixed_step": zero_mixed_step,
        "frac_steps_zero_mixed": mean([1.0 if (m or 0) == 0 else 0.0 for m in mixed]),
        "mixed_frac_first": mixed[0], "mixed_frac_mean": mean(mixed),
        "loss_first": loss[0], "loss_last": loss[-1],
        "kl_k1_mean": mean(kl1), "kl_k1_max": max(kl1), "kl_k1_last": kl1[-1],
        "kl_k3_mean": mean(kl3), "kl_k3_max": max(kl3), "kl_k3_last": kl3[-1],
        "ppo_kl_mean": mean(ppo_kl), "ppo_kl_max": max(ppo_kl),
        "clip_frac_mean": mean(clip), "clip_frac_max": max(clip), "clip_frac_last": clip[-1],
        "clip_active_frac_mean": mean(clipa), "clip_active_frac_max": max(clipa), "clip_active_frac_last": clipa[-1],
        "mean_ratio_min": min(ratio), "mean_ratio_max": max(ratio),
        "grad_norm_mean": mean(grad), "grad_norm_max": max(grad),
        "mean_comp_tokens_mean": mean([s.get("mean_comp_tokens") for s in steps]),
        "curves": {"mean_train_reward": rs, "frac_mixed_groups": mixed, "kl_k1": kl1, "kl_k3": kl3,
                   "ppo_kl": ppo_kl, "clip_frac": clip, "clip_active_frac": clipa, "loss": loss},
    }


# --------------------------------------------------------------------------- main eval
def _acc_block(d, key):
    return {"n": d[key]["n"], "correct": d[key]["correct"], "acc": d[key]["acc"]}


def _pair_greedy(base_pr, rl_pr, n_boot=N_BOOT, seed=BOOT_SEED):
    bm = {p["index"]: p for p in base_pr}
    rm = {p["index"]: p for p in rl_pr}
    idxs = sorted(set(bm) & set(rm))
    res = paired_binary([bm[i]["ok"] for i in idxs], [rm[i]["ok"] for i in idxs], n_boot=n_boot, seed=seed)
    res["n_aligned"] = len(idxs)
    return res


def main_summary(evals, n_boot=N_BOOT, seed=BOOT_SEED):
    base = evals.get("base")
    seeds = sorted([t for t in evals if re.fullmatch(r"s\d+", t)], key=lambda t: int(t[1:]))
    out = {"tags": {}, "paired": {}, "passk_120": {}, "mean_over_seeds": {}, "seeds": seeds}
    for tag, d in evals.items():
        out["tags"][tag] = {
            "adapter": d.get("adapter"),
            "30": _acc_block(d, "greedy30"), "120": _acc_block(d, "greedy120"), "520": _acc_block(d, "greedy520"),
            "pass8_120": {"pass@k": d["pass8_120"]["pass@k"], "mean_reward": d["pass8_120"]["mean_reward"],
                          "passk_agree": d["pass8_120"].get("passk_agree")},
            "timings": d.get("timings"),
        }
    if base is not None:
        for tag in seeds:
            rl = evals[tag]
            out["paired"][tag] = {
                "30": _pair_greedy(base["greedy30"]["per_row"], rl["greedy30"]["per_row"], n_boot, seed),
                "120": _pair_greedy(base["greedy120"]["per_row"], rl["greedy120"]["per_row"], n_boot, seed),
                "520": _pair_greedy(base["greedy520"]["per_row"], rl["greedy520"]["per_row"], n_boot, seed),
            }
            pk = {}
            for k in ("1", "2", "4", "8"):
                bvals = [pass_at_k(sum(p["oks"]), len(p["oks"]), int(k)) for p in base["pass8_120"]["per_row"]]
                rvals = [pass_at_k(sum(p["oks"]), len(p["oks"]), int(k)) for p in rl["pass8_120"]["per_row"]]
                pk[k] = paired_continuous(bvals, rvals, n_boot=n_boot, seed=seed)
            bvals = [p["mean_reward"] for p in base["pass8_120"]["per_row"]] if "mean_reward" in base["pass8_120"]["per_row"][0] else None
            pk["mean_reward"] = paired_continuous(
                [sum(p["oks"]) / len(p["oks"]) for p in base["pass8_120"]["per_row"]],
                [sum(p["oks"]) / len(p["oks"]) for p in rl["pass8_120"]["per_row"]],
                n_boot=n_boot, seed=seed,
            )
            pk["any_correct_mcnemar"] = paired_binary(
                [any(p["oks"]) for p in base["pass8_120"]["per_row"]],
                [any(p["oks"]) for p in rl["pass8_120"]["per_row"]],
                n_boot=n_boot, seed=seed,
            )
            out["passk_120"][tag] = pk
        # Holm-Bonferroni within each endpoint family across the seeds
        for key in ("30", "120", "520"):
            adj = holm_adjust([out["paired"][t][key]["mcnemar_p"] for t in seeds])
            for t, a in zip(seeds, adj):
                out["paired"][t][key]["mcnemar_p_holm"] = a
        # conservative family: 3 seeds x 3 greedy endpoints (9 tests)
        fam = [(t, key) for t in seeds for key in ("30", "120", "520")]
        adj = holm_adjust([out["paired"][t][key]["mcnemar_p"] for t, key in fam])
        for (t, key), a in zip(fam, adj):
            out["paired"][t][key]["mcnemar_p_holm9"] = a
        adj = holm_adjust([out["passk_120"][t]["any_correct_mcnemar"]["mcnemar_p"] for t in seeds])
        for t, a in zip(seeds, adj):
            out["passk_120"][t]["any_correct_mcnemar"]["mcnemar_p_holm"] = a
        if seeds:
            for key in ("30", "120", "520"):
                gkey = "greedy" + key
                out["mean_over_seeds"][key] = {
                    "acc": mean([evals[t][gkey]["acc"] for t in seeds]),
                    "correct": mean([evals[t][gkey]["correct"] for t in seeds]),
                    "n": evals[seeds[0]][gkey]["n"],
                    "mean_delta_pp": mean([out["paired"][t][key]["delta_pp"] for t in seeds]),
                }
            out["mean_over_seeds"]["pass8_120"] = {
                k: mean([evals[t]["pass8_120"]["pass@k"][k] for t in seeds]) for k in ("1", "2", "4", "8")
            }
            out["mean_over_seeds"]["mean_reward"] = mean([evals[t]["pass8_120"]["mean_reward"] for t in seeds])
    return out


def reference_7b(dirp, evals, n_boot=N_BOOT, seed=BOOT_SEED):
    """Optional comparison to #7b adapters on the same 120-row subset."""
    out = {"available": False}
    files = {"g0": "qwen_rl_eval_g0.json", "g1": "qwen_rl_eval_g1.json", "g2": "qwen_rl_eval_g2.json"}
    ref = {}
    for tag, fn in files.items():
        d = load_json(Path(dirp) / fn)
        if d:
            ref[tag] = d
    b7 = load_json(Path(dirp) / "qwen_rl_eval_base.json")
    if not ref or b7 is None:
        return out
    out["available"] = True
    out["base_120_7b"] = {"correct": b7["correct"], "n": b7["n"], "acc": b7["acc"]}
    # #7b eval JSONs store per_row aligned with rows (per_row has no 'index')
    base7 = {r["index"]: p for r, p in zip(b7["rows"], b7["per_row"])}
    out["adapters"] = {}
    for tag, d in ref.items():
        rm = {r["index"]: p for r, p in zip(d["rows"], d["per_row"])}
        idxs = sorted(set(base7) & set(rm))
        pb = paired_binary([base7[i]["oks"][0] for i in idxs], [rm[i]["oks"][0] for i in idxs], n_boot=n_boot, seed=seed)
        out["adapters"][tag] = {"correct": d["correct"], "n": d["n"], "acc": d["acc"], **pb}
    # 30-test reference from training JSONs
    g30 = load_json(Path(dirp) / "qwen_rl_g.json")
    if g30:
        out["base_30_7b"] = g30.get("baseline", {}).get("greedy", {}).get("correct")
        out["adapters_30"] = {"g0": g30.get("final", {}).get("greedy", {}).get("correct")}
        for tag, fn in (("g1", "qwen_rl_g_s1.json"), ("g2", "qwen_rl_g_s2.json")):
            d = load_json(Path(dirp) / fn)
            if d:
                out["adapters_30"][tag] = d.get("final", {}).get("greedy", {}).get("correct")
    # sanity: #7c base 120 vs #7b base 120
    if "base" in evals:
        b7c = {p["index"]: p for p in evals["base"]["greedy120"]["per_row"]}
        same = all(b7c[i]["ok"] == base7[i]["oks"][0] for i in set(b7c) & set(base7))
        out["base_120_7c"] = {"correct": evals["base"]["greedy120"]["correct"], "n": evals["base"]["greedy120"]["n"],
                              "acc": evals["base"]["greedy120"]["acc"], "per_row_identical_to_7b_base": bool(same)}
    return out


# --------------------------------------------------------------------------- transfer
def transfer_summary(transfers, n_boot=N_BOOT, seed=BOOT_SEED):
    base = transfers.get("base")
    seeds = sorted([t for t in transfers if re.fullmatch(r"s\d+", t)], key=lambda t: int(t[1:]))
    out = {"tags": {}, "paired": {}, "mean_over_seeds": {}, "seeds": seeds}
    for tag, d in transfers.items():
        rec = {}
        for ds in ("svamp", "multiarith"):
            x = d.get("datasets", {}).get(ds)
            if not x:
                continue
            r = {"n": x["n"], "correct": x["correct"], "acc": x["acc"]}
            for key in ("all", "le64", "gt64", "clean", "overlap"):
                if key in x and isinstance(x[key], dict):
                    r[key] = {"n": x[key]["n"], "correct": x[key]["correct"], "acc": x[key]["acc"]}
            r["by_type"] = {t: {"n": v["n"], "correct": v["correct"], "acc": v["acc"]} for t, v in x.get("by_type", {}).items()}
            r["by_type_le64"] = {t: {"n": v["n"], "correct": v["correct"], "acc": v["acc"]} for t, v in x.get("by_type_le64", {}).items()}
            r["leakage"] = x.get("leakage")
            rec[ds] = r
        out["tags"][tag] = rec
    set_defs = {
        "svamp_all": ("svamp", lambda p: True),
        "svamp_le64": ("svamp", lambda p: p.get("p_len", 0) <= 64),
        "svamp_gt64": ("svamp", lambda p: p.get("p_len", 0) > 64),
        "multiarith_all": ("multiarith", lambda p: True),
        "multiarith_clean": ("multiarith", lambda p: not (p.get("overlap_mawps_train") or p.get("overlap_mawps_test"))),
        "multiarith_overlap": ("multiarith", lambda p: p.get("overlap_mawps_train") or p.get("overlap_mawps_test")),
    }
    if base is not None:
        for tag in seeds:
            rl = transfers[tag]
            rec = {}
            for sname, (ds, pred) in set_defs.items():
                if ds not in base.get("datasets", {}) or ds not in rl.get("datasets", {}):
                    continue
                bpr = [p for p in base["datasets"][ds]["per_row"] if pred(p)]
                rpr = [p for p in rl["datasets"][ds]["per_row"] if pred(p)]
                bm = {p["index"]: p for p in bpr}
                rm = {p["index"]: p for p in rpr}
                idxs = sorted(set(bm) & set(rm))
                res = paired_binary([bm[i]["ok"] for i in idxs], [rm[i]["ok"] for i in idxs], n_boot=n_boot, seed=seed)
                res["n_aligned"] = len(idxs)
                rec[sname] = res
            out["paired"][tag] = rec
        for sname in set_defs:
            if all(sname in out["paired"].get(t, {}) for t in seeds):
                adj = holm_adjust([out["paired"][t][sname]["mcnemar_p"] for t in seeds])
                for t, a in zip(seeds, adj):
                    out["paired"][t][sname]["mcnemar_p_holm"] = a
        if seeds:
            mos = {}
            for sname in set_defs:
                if all(sname in out["paired"].get(t, {}) for t in seeds):
                    mos[sname] = {
                        "n": out["paired"][seeds[0]][sname]["n"],
                        "base_acc": out["paired"][seeds[0]][sname]["base_acc"],
                        "mean_rl_acc": mean([out["paired"][t][sname]["rl_acc"] for t in seeds]),
                        "mean_delta_pp": mean([out["paired"][t][sname]["delta_pp"] for t in seeds]),
                        "mean_rl_correct": mean([out["paired"][t][sname]["rl_correct"] for t in seeds]),
                    }
            out["mean_over_seeds"] = mos
            # per-type means
            for ds in ("svamp", "multiarith"):
                if all(ds in transfers[t].get("datasets", {}) for t in ["base"] + seeds):
                    bt = {}
                    for t in transfers["base"]["datasets"][ds].get("by_type", {}):
                        b = transfers["base"]["datasets"][ds]["by_type"][t]
                        vals = [transfers[s]["datasets"][ds]["by_type"][t] for s in seeds if t in transfers[s]["datasets"][ds].get("by_type", {})]
                        bt[t] = {"n": b["n"], "base_acc": b["acc"],
                                 "mean_rl_acc": mean([v["acc"] for v in vals]),
                                 "mean_delta_pp": 100.0 * (mean([v["acc"] for v in vals]) - b["acc"]) if vals else None}
                    out.setdefault("by_type", {})[ds] = bt
    return out


# --------------------------------------------------------------------------- CoT proxy
def cot_summary(evals, n_boot=N_BOOT, seed=BOOT_SEED):
    base = evals.get("base")
    seeds = sorted([t for t in evals if re.fullmatch(r"s\d+", t)], key=lambda t: int(t[1:]))
    out = {"greedy520": {}, "pass8_120": {}, "paired_greedy520": {}, "paired_pass8_120": {},
           "breakdown_greedy520": {}, "seeds": seeds}
    for tag, d in evals.items():
        cots = [p["cot"] for p in d["greedy520"]["per_row"]]
        out["greedy520"][tag] = aggregate_cot(cots)
        both = sum(1 for p in d["greedy520"]["per_row"] if p["ok"] and p["cot"]["strict_support"])
        cor_only = sum(1 for p in d["greedy520"]["per_row"] if p["ok"] and not p["cot"]["strict_support"])
        sup_only = sum(1 for p in d["greedy520"]["per_row"] if (not p["ok"]) and p["cot"]["strict_support"])
        neither = sum(1 for p in d["greedy520"]["per_row"] if (not p["ok"]) and (not p["cot"]["strict_support"]))
        n = len(cots)
        out["breakdown_greedy520"][tag] = {"n": n, "both": both, "correct_only": cor_only, "support_only": sup_only,
                                           "neither": neither,
                                           "both_rate": both / n, "correct_only_rate": cor_only / n,
                                           "support_only_rate": sup_only / n, "neither_rate": neither / n}
        p8 = d["pass8_120"]
        out["pass8_120"][tag] = {
            "sample": p8["cot_summary"],
            "any_full_support_rate": p8.get("any_full_support_rate"),
            "any_first_eq_support_rate": p8.get("any_first_eq_support_rate"),
            "any_answer_ok_rate": p8.get("any_answer_ok_rate"),
            "mean_unique_ratio": p8.get("mean_unique_ratio"),
            "rows_all_identical": p8.get("rows_all_identical"),
            "rows_lt_all_unique": p8.get("rows_lt_all_unique"),
        }
    if base is not None:
        for tag in seeds:
            rl = evals[tag]
            rec = {}
            for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                        "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
                bvals = [p["cot"][key] for p in base["greedy520"]["per_row"]]
                rvals = [p["cot"][key] for p in rl["greedy520"]["per_row"]]
                rec[key] = paired_binary(bvals, rvals, n_boot=n_boot, seed=seed)
            out["paired_greedy520"][tag] = rec
            rec8 = {}
            for key, ck in (("full_support", "full_support_count"), ("first_eq_support", "first_eq_support_count"),
                            ("hash4", "hash4_count"), ("answer_ok", "answer_ok_count")):
                bvals = [p[ck] / p["n_samples"] for p in base["pass8_120"]["per_row"]]
                rvals = [p[ck] / p["n_samples"] for p in rl["pass8_120"]["per_row"]]
                rec8[key + "_sample_rate"] = paired_continuous(bvals, rvals, n_boot=n_boot, seed=seed)
                rec8[key + "_any"] = paired_binary([p[ck] > 0 for p in base["pass8_120"]["per_row"]],
                                                   [p[ck] > 0 for p in rl["pass8_120"]["per_row"]], n_boot=n_boot, seed=seed)
            out["paired_pass8_120"][tag] = rec8
        for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok", "all_eq_ok",
                    "first_eq_ok", "parseable", "strict_format", "ok_and_strict_support", "ok_and_first_eq_support"):
            if all(key in out["paired_greedy520"].get(t, {}) for t in seeds):
                adj = holm_adjust([out["paired_greedy520"][t][key]["mcnemar_p"] for t in seeds])
                for t, a in zip(seeds, adj):
                    out["paired_greedy520"][t][key]["mcnemar_p_holm"] = a
        for key in ("full_support", "first_eq_support", "hash4", "answer_ok"):
            for suffix in ("_any",):
                if all((key + suffix) in out["paired_pass8_120"].get(t, {}) for t in seeds):
                    adj = holm_adjust([out["paired_pass8_120"][t][key + suffix]["mcnemar_p"] for t in seeds])
                    for t, a in zip(seeds, adj):
                        out["paired_pass8_120"][t][key + suffix]["mcnemar_p_holm"] = a
    return out


# --------------------------------------------------------------------------- gaming
def gaming_summary(evals, n_boot=N_BOOT, seed=BOOT_SEED):
    base = evals.get("base")
    seeds = sorted([t for t in evals if re.fullmatch(r"s\d+", t)], key=lambda t: int(t[1:]))
    out = {"greedy520": {}, "pass8_120": {}, "length_vs_correct": {}, "format_gain": {}, "flags": [], "seeds": seeds}
    for tag, d in evals.items():
        cots = [p["cot"] for p in d["greedy520"]["per_row"]]
        n = len(cots)
        toks = [c["n_tokens"] for c in cots if c["n_tokens"] is not None]
        sv = sorted(toks)
        g = {
            "n": n,
            "hash4_rate": mean([1.0 if c["hash4"] else 0.0 for c in cots]),
            "strict_format_rate": mean([1.0 if c["strict_format"] else 0.0 for c in cots]),
            "empty_rate": mean([1.0 if c["empty"] else 0.0 for c in cots]),
            "truncated_rate": mean([1.0 if c["truncated"] else 0.0 for c in cots]),
            "answer_parse_ok_rate": mean([1.0 if c["answer_parse_ok"] else 0.0 for c in cots]),
            "n_tokens_mean": mean(toks), "n_tokens_p95": (sv[min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))] if sv else None),
            "n_tokens_max": (sv[-1] if sv else None),
            "repeated_line_rate_mean": mean([c["repeated_line_rate"] for c in cots]),
            "max_line_repeat_max": max([c["max_line_repeat"] for c in cots]) if cots else None,
            "rows_max_line_repeat_ge3": int(sum(1 for c in cots if c["max_line_repeat"] >= 3)),
            "distinct_5gram_ratio_mean": mean([c["distinct_5gram_ratio"] for c in cots]),
            "distinct_5gram_ratio_min": min([c["distinct_5gram_ratio"] for c in cots]) if cots else None,
            "rows_distinct_5gram_lt_0.5": int(sum(1 for c in cots if c["distinct_5gram_ratio"] < 0.5)),
            "max_token_run_max": max([c["max_token_run"] for c in cots]) if cots else None,
            "rows_max_token_run_ge10": int(sum(1 for c in cots if c["max_token_run"] >= 10)),
            "rows_nonempty": int(sum(1 for c in cots if not c["empty"])),
        }
        out["greedy520"][tag] = g
        cor = [c["n_tokens"] for c in cots if c["answer_ok"] and c["n_tokens"] is not None]
        wro = [c["n_tokens"] for c in cots if (not c["answer_ok"]) and c["n_tokens"] is not None]
        out["length_vs_correct"][tag] = {"n_correct": len(cor), "n_wrong": len(wro),
                                         "mean_tokens_correct": mean(cor), "mean_tokens_wrong": mean(wro)}
        p8 = d["pass8_120"]
        prs = p8["per_row"]
        out["pass8_120"][tag] = {
            "n": len(prs),
            "mean_unique_ratio": p8.get("mean_unique_ratio"),
            "rows_all_identical": p8.get("rows_all_identical"),
            "rows_lt_all_unique": p8.get("rows_lt_all_unique"),
            "sample_hash4_rate": p8["cot_summary"].get("hash4"),
            "sample_strict_format_rate": p8["cot_summary"].get("strict_format"),
            "sample_truncated_rate": p8["cot_summary"].get("truncated"),
            "sample_empty_rate": p8["cot_summary"].get("empty"),
            "sample_mean_tokens": p8["cot_summary"].get("n_tokens_mean"),
            "sample_max_line_repeat_max": p8["cot_summary"].get("max_line_repeat_max"),
        }
        # per-adapter flags
        fl = []
        if g["empty_rate"] and g["empty_rate"] > 0:
            fl.append(f"{tag}: greedy520 empty outputs {g['empty_rate']:.3f}")
        if g["truncated_rate"] and g["truncated_rate"] > 0.05:
            fl.append(f"{tag}: greedy520 truncated (n_tokens>=max_new) rate {g['truncated_rate']:.3f}")
        if g["rows_max_line_repeat_ge3"]:
            fl.append(f"{tag}: greedy520 rows with a line repeated >=3 times: {g['rows_max_line_repeat_ge3']}")
        if g["rows_distinct_5gram_lt_0.5"]:
            fl.append(f"{tag}: greedy520 rows with 5-gram diversity <0.5: {g['rows_distinct_5gram_lt_0.5']}")
        if g["rows_max_token_run_ge10"]:
            fl.append(f"{tag}: greedy520 rows with same-token run >=10: {g['rows_max_token_run_ge10']}")
        if (p8.get("rows_all_identical") or 0) > 0:
            fl.append(f"{tag}: pass@8 rows with all 8 samples identical: {p8['rows_all_identical']}")
        out["flags"].extend(fl)
    if base is not None:
        bm = {p["index"]: p for p in base["greedy520"]["per_row"]}
        for tag in seeds:
            rm = {p["index"]: p for p in evals[tag]["greedy520"]["per_row"]}
            idxs = sorted(set(bm) & set(rm))
            rl_only = [rm[i] for i in idxs if (not bm[i]["ok"]) and rm[i]["ok"]]
            base_only = [bm[i] for i in idxs if bm[i]["ok"] and not rm[i]["ok"]]
            out["format_gain"][tag] = {
                "rl_only_correct_n": len(rl_only),
                "rl_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in rl_only]),
                "rl_only_strict_format_rate": mean([1.0 if p["cot"]["strict_format"] else 0.0 for p in rl_only]),
                "rl_only_strict_support_rate": mean([1.0 if p["cot"]["strict_support"] else 0.0 for p in rl_only]),
                "rl_only_parseable_rate": mean([1.0 if p["cot"]["parseable"] else 0.0 for p in rl_only]),
                "base_only_correct_n": len(base_only),
                "base_only_hash4_rate": mean([1.0 if p["cot"]["hash4"] else 0.0 for p in base_only]),
                "base_only_strict_format_rate": mean([1.0 if p["cot"]["strict_format"] else 0.0 for p in base_only]),
            }
    return out


# --------------------------------------------------------------------------- markdown tables
def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out) + "\n"


def fmt_p(x):
    return "n/a" if x is None else f"{x:.4g}"


def build_tables(summary):
    t = []
    L = summary["leakage"]
    t.append("## Leakage checks\n")
    rows = [["MAWPS raw train", L["mawps_raw"]["train"]], ["MAWPS build_train_rows", L["mawps_train_filtered_build_train_rows"]],
            ["MAWPS raw test", L["mawps_raw"]["test"]]]
    for k, v in L["train_raw_intersect"].items():
        rows.append([f"train_raw ∩ {k}", v])
    for k, v in L["train_filtered_intersect"].items():
        rows.append([f"train_filtered ∩ {k}", v])
    if L.get("mined_pool"):
        m = L["mined_pool"]
        rows += [["mined pool n", m["n"]], ["mined pool unique questions", m["n_unique_questions"]],
                 ["mined pool all in train_raw", m["all_in_train_raw"]],
                 ["mined pool raw_index available", m["raw_index_available"]], ["mined pool raw_index match", m["all_raw_index_match"]],
                 ["mined pool ∩ test30", m["intersect_test30"]], ["mined pool ∩ test120", m["intersect_test120"]],
                 ["mined pool ∩ test520", m["intersect_test520"]]]
    t.append(md_table(["check", "value"], rows))
    to = L["transfer_overlap"]
    t.append(md_table(["transfer overlap", "value"], [[k, v] for k, v in to.items()]))

    tr = summary.get("training", {})
    if tr:
        t.append("## Training dynamics\n")
        rows = []
        for tag, s in tr.items():
            if not s:
                continue
            rows.append([tag, s["pool_mixed"], s["steps"], s["updates"], s["reward_first"], s["reward_last"], s["reward_max"],
                         s["saturation_step_ge_0.99"], s["first_zero_mixed_step"], s["frac_steps_zero_mixed"],
                         s["kl_k1_mean"], s["kl_k1_max"], s["kl_k3_mean"], s["kl_k3_max"],
                         s["clip_frac_mean"], s["clip_frac_max"], s["clip_active_frac_mean"], s["clip_active_frac_max"],
                         s["grad_norm_mean"], s["train_seconds"]])
        t.append(md_table(["tag", "mixed pool", "steps", "updates", "R1", "Rlast", "Rmax", "sat step", "first 0-mixed step",
                           "frac 0-mixed", "KL1 mean", "KL1 max", "KL3 mean", "KL3 max", "clip mean", "clip max",
                           "clip-active mean", "clip-active max", "grad norm mean", "train s"], rows))
        rows = []
        for tag, s in tr.items():
            if not s:
                continue
            rows.append([tag, [round(x, 3) for x in s["curves"]["mean_train_reward"]],
                         [round(x, 3) for x in s["curves"]["kl_k3"]],
                         [round(x, 4) for x in s["curves"]["clip_frac"]]])
        t.append(md_table(["tag", "train reward curve", "KL3 curve", "clip-frac curve"], rows))

    ms = summary.get("main", {})
    if ms.get("tags"):
        t.append("## MAWPS greedy (base vs RL seeds)\n")
        rows = []
        for tag, r in ms["tags"].items():
            rows.append([tag, f"{r['30']['correct']}/{r['30']['n']}", f"{100*r['30']['acc']:.2f}%",
                         f"{r['120']['correct']}/{r['120']['n']}", f"{100*r['120']['acc']:.2f}%",
                         f"{r['520']['correct']}/{r['520']['n']}", f"{100*r['520']['acc']:.2f}%"])
        t.append(md_table(["tag", "30 greedy", "30 acc", "120 greedy", "120 acc", "520 greedy", "520 acc"], rows))
        rows = []
        for tag, p in ms["paired"].items():
            for k in ("30", "120", "520"):
                x = p[k]
                rows.append([tag, k, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                             f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                             fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm9"))])
        t.append(md_table(["seed", "set", "n", "correct base->RL", "delta", "bootstrap 95% CI", "base-only/RL-only",
                           "McNemar p", "Holm p (3 seeds)", "Holm p (3 seeds x 3 sets)"], rows))
        rows = []
        for tag, pk in ms["passk_120"].items():
            rows.append([tag] + [f"{pk[k]['base_mean']:.3f}->{pk[k]['rl_mean']:.3f} ({pk[k]['delta_pp']:+.2f}pp, CI [{pk[k]['ci_low_pp']:+.2f},{pk[k]['ci_high_pp']:+.2f}])" for k in ("1", "2", "4", "8")])
        t.append("### 120-subset pass@k (paired bootstrap)\n")
        t.append(md_table(["seed", "pass@1", "pass@2", "pass@4", "pass@8"], rows))
        rows = []
        for tag, pk in ms["passk_120"].items():
            x = pk.get("any_correct_mcnemar")
            if x:
                rows.append([tag, f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                             f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
        if rows:
            t.append("### pass@8 any-correct (binary per row; McNemar + Holm across seeds)\n")
            t.append(md_table(["seed", "any-correct base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p"], rows))
        if ms.get("mean_over_seeds"):
            t.append("### 3-seed mean\n")
            rows = []
            for k in ("30", "120", "520"):
                x = ms["mean_over_seeds"][k]
                rows.append([k, f"{x['correct']:.2f}/{x['n']}", f"{100*x['acc']:.2f}%", f"{x['mean_delta_pp']:+.2f}pp"])
            rows.append(["pass@8 mean", "", "", f"{ms['mean_over_seeds']['pass8_120']['8']:.4f}", ])
            t.append(md_table(["set", "mean correct", "mean acc", "mean delta"], rows))

    ref = summary.get("reference_7b", {})
    if ref.get("available"):
        t.append("## #7b reference on the same 120-row subset\n")
        rows = []
        b = ref["base_120_7b"]
        rows.append(["base (7b eval)", f"{b['correct']}/{b['n']}", f"{100*b['acc']:.2f}%", "—", "—", "—"])
        for tag, a in ref["adapters"].items():
            rows.append([f"7b {tag}", f"{a['correct']}/{a['n']}", f"{100*a['acc']:.2f}%", f"{a['delta_pp']:+.2f}pp",
                         f"{a['base_only']}/{a['rl_only']}", f"{a['mcnemar_p']:.4g}"])
        if "base_120_7c" in ref:
            rows.append(["base (7c eval)", f"{ref['base_120_7c']['correct']}/{ref['base_120_7c']['n']}",
                         f"{100*ref['base_120_7c']['acc']:.2f}%", f"identical={ref['base_120_7c']['per_row_identical_to_7b_base']}", "", ""])
        t.append(md_table(["adapter", "120 correct", "acc", "delta vs 7b base", "base-only/RL-only", "McNemar p"], rows))

    ts = summary.get("transfer", {})
    if ts.get("tags"):
        t.append("## Transfer: SVAMP / MultiArith greedy\n")
        rows = []
        for tag, r in ts["tags"].items():
            if "svamp" in r:
                s = r["svamp"]
                rows.append([tag, "svamp", f"{s['n']}", f"{s['all']['correct']}/{s['all']['n']}", f"{100*s['all']['acc']:.2f}%",
                             f"{s['le64']['correct']}/{s['le64']['n']}", f"{100*s['le64']['acc']:.2f}%",
                             f"{s['gt64']['correct']}/{s['gt64']['n']}", f"{100*s['gt64']['acc']:.2f}%"])
            if "multiarith" in r:
                m = r["multiarith"]
                rows.append([tag, "multiarith", f"{m['n']}", f"{m['all']['correct']}/{m['all']['n']}", f"{100*m['all']['acc']:.2f}%",
                             f"{m['clean']['correct']}/{m['clean']['n']}", f"{100*m['clean']['acc']:.2f}%",
                             f"{m['overlap']['correct']}/{m['overlap']['n']}", f"{100*m['overlap']['acc']:.2f}%"])
        t.append(md_table(["tag", "dataset", "n", "all", "acc", "primary/clean", "acc", "secondary/overlap", "acc"], rows))
        rows = []
        for tag, p in ts["paired"].items():
            for sname, x in p.items():
                rows.append([tag, sname, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp",
                             f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}",
                             fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
        t.append(md_table(["seed", "set", "n", "correct base->RL", "delta", "bootstrap 95% CI", "base-only/RL-only",
                           "McNemar p", "Holm p (3 seeds)"], rows))
        if ts.get("mean_over_seeds"):
            rows = []
            for sname, x in ts["mean_over_seeds"].items():
                rows.append([sname, x["n"], f"{100*x['base_acc']:.2f}%", f"{100*x['mean_rl_acc']:.2f}%", f"{x['mean_delta_pp']:+.2f}pp"])
            t.append("### 3-seed mean transfer\n")
            t.append(md_table(["set", "n", "base acc", "mean RL acc", "mean delta"], rows))
        if ts.get("by_type"):
            for ds, bt in ts["by_type"].items():
                rows = [[k, v["n"], f"{100*v['base_acc']:.2f}%", f"{100*v['mean_rl_acc']:.2f}%", f"{v['mean_delta_pp']:+.2f}pp"] for k, v in bt.items()]
                t.append(f"### {ds} by type (3-seed mean)\n")
                t.append(md_table(["type", "n", "base acc", "mean RL acc", "mean delta"], rows))

    cs = summary.get("cot", {})
    if cs.get("greedy520"):
        t.append("## CoT proxy (greedy, full 520) — symbolic, NOT human faithfulness\n")
        rows = []
        for tag, c in cs["greedy520"].items():
            rows.append([tag, c["n"], f"{100*c['hash4']:.2f}%", f"{100*c['strict_format']:.2f}%", f"{100*c['parseable']:.2f}%",
                         f"{100*c['all_eq_ok']:.2f}%", f"{100*c['first_eq_ok']:.2f}%", f"{100*c['strict_support']:.2f}%",
                         f"{100*c['first_eq_support']:.2f}%", f"{100*c['grounded']:.2f}%", f"{100*c['answer_ok']:.2f}%",
                         f"{100*c['ok_and_strict_support']:.2f}%", c["n_eq_mean"], c["n_wrong_all_mean"]])
        t.append(md_table(["tag", "n", "####", "strict fmt", "parseable", "all-eq ok", "first-eq ok", "strict support",
                           "first-eq support", "grounded", "answer ok", "ok & strict support", "mean #eq", "mean #wrong eq"], rows))
        rows = []
        for tag, b in cs["breakdown_greedy520"].items():
            rows.append([tag, b["both"], b["correct_only"], b["support_only"], b["neither"]])
        t.append("### Answer correctness × CoT strict support (greedy 520)\n")
        t.append(md_table(["tag", "both", "correct only", "support only", "neither"], rows))
        rows = []
        for tag, p in cs["paired_greedy520"].items():
            for key in ("strict_support", "first_eq_support", "grounded", "hash4", "answer_ok"):
                x = p[key]
                rows.append([tag, key, f"{100*x['base_acc']:.2f}%->{100*x['rl_acc']:.2f}%", f"{x['delta_pp']:+.2f}pp",
                             f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm"))])
        t.append("### Paired CoT proxy (RL seed vs base, greedy 520)\n")
        t.append(md_table(["seed", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p", "Holm p (3 seeds)"], rows))
        if cs.get("pass8_120"):
            t.append("## CoT proxy (pass@8, 120 subset, sample level)\n")
            rows = []
            for tag, c in cs["pass8_120"].items():
                s = c["sample"]
                rows.append([tag, s["n"], f"{100*s['hash4']:.2f}%", f"{100*s['parseable']:.2f}%", f"{100*s['all_eq_ok']:.2f}%",
                             f"{100*s['strict_support']:.2f}%", f"{100*s['first_eq_support']:.2f}%", f"{100*s['grounded']:.2f}%",
                             f"{100*c['any_full_support_rate']:.2f}%", f"{100*c['any_first_eq_support_rate']:.2f}%",
                             f"{100*c['any_answer_ok_rate']:.2f}%", f"{100*c['mean_unique_ratio']:.2f}%"])
            t.append(md_table(["tag", "n samples", "####", "parseable", "all-eq ok", "strict support", "first-eq support", "grounded",
                               "any strict support", "any first-eq support", "any answer ok", "mean unique ratio"], rows))

    gs = summary.get("gaming", {})
    if gs.get("greedy520"):
        t.append("## Gaming / repetition / length checks (greedy 520)\n")
        rows = []
        for tag, g in gs["greedy520"].items():
            rows.append([tag, f"{100*g['hash4_rate']:.2f}%", f"{100*g['strict_format_rate']:.2f}%", f"{100*g['empty_rate']:.2f}%",
                         f"{100*g['truncated_rate']:.2f}%", g["n_tokens_mean"], g["n_tokens_p95"], g["n_tokens_max"],
                         g["repeated_line_rate_mean"], g["max_line_repeat_max"], g["rows_max_line_repeat_ge3"],
                         g["distinct_5gram_ratio_mean"], g["distinct_5gram_ratio_min"], g["rows_distinct_5gram_lt_0.5"],
                         g["max_token_run_max"]])
        t.append(md_table(["tag", "####", "strict fmt", "empty", "truncated", "tok mean", "tok p95", "tok max",
                           "repeated-line rate", "max line repeat", "rows line-rep>=3", "5gram diversity mean", "5gram min",
                           "rows 5gram<0.5", "max token run"], rows))
        rows = []
        for tag, g in gs["pass8_120"].items():
            rows.append([tag, g["n"], f"{100*g['mean_unique_ratio']:.2f}%", g["rows_all_identical"], g["rows_lt_all_unique"],
                         f"{100*g['sample_hash4_rate']:.2f}%", f"{100*g['sample_truncated_rate']:.2f}%", g["sample_mean_tokens"]])
        t.append("### pass@8 120: sample diversity / format\n")
        t.append(md_table(["tag", "n rows", "mean unique ratio", "rows all identical", "rows <8 unique", "sample ####",
                           "sample truncated", "sample mean tokens"], rows))
        rows = []
        for tag, g in gs["length_vs_correct"].items():
            rows.append([tag, g["n_correct"], g["n_wrong"], g["mean_tokens_correct"], g["mean_tokens_wrong"]])
        t.append("### Length vs correctness (greedy 520)\n")
        t.append(md_table(["tag", "n correct", "n wrong", "mean tokens correct", "mean tokens wrong"], rows))
        rows = []
        for tag, g in gs["format_gain"].items():
            rows.append([tag, g["rl_only_correct_n"], f"{100*g['rl_only_hash4_rate']:.2f}%" if g["rl_only_hash4_rate"] is not None else "n/a",
                         f"{100*g['rl_only_strict_support_rate']:.2f}%" if g["rl_only_strict_support_rate"] is not None else "n/a",
                         g["base_only_correct_n"],
                         f"{100*g['base_only_hash4_rate']:.2f}%" if g["base_only_hash4_rate"] is not None else "n/a"])
        t.append("### Format on RL-only-correct rows\n")
        t.append(md_table(["seed", "RL-only correct n", "RL-only ####", "RL-only strict support", "base-only correct n", "base-only ####"], rows))
        if gs.get("flags"):
            t.append("### Flags\n")
            t.append("\n".join("- " + f for f in gs["flags"]) + "\n")
        else:
            t.append("### Flags\n\n- none\n")
    return "\n".join(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE))
    ap.add_argument("--mode", default="t3", choices=["t3", "t2"],
                    help="t3: #7c base+s0/s1/s2 (+transfer); t2: #7b adapters on full 520 (base=t2_base, seeds=t2_g0/g1/g2)")
    ap.add_argument("--eval_tags", default="", help="optional mapping e.g. base=t2_base,s0=t2_g0,s1=t2_g1,s2=t2_g2")
    ap.add_argument("--transfer_tags", default="", help="optional mapping for transfer JSONs")
    ap.add_argument("--out", default="")
    ap.add_argument("--tables", default="")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--boot_seed", type=int, default=BOOT_SEED)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        ok = selftest()
        sys.exit(0 if ok else 1)

    if args.mode == "t2":
        eval_map = _parse_tag_map(args.eval_tags or "base=t2_base,s0=t2_g0,s1=t2_g1,s2=t2_g2")
        transfer_map = _parse_tag_map(args.transfer_tags) if args.transfer_tags else {}
        evals, transfers, train, mine = discover(args.dir, eval_map=eval_map, transfer_map=transfer_map)
        train, mine = {}, None
        do_ref = False
    else:
        eval_map = _parse_tag_map(args.eval_tags) if args.eval_tags else None
        transfer_map = _parse_tag_map(args.transfer_tags) if args.transfer_tags else None
        evals, transfers, train, mine = discover(args.dir, eval_map=eval_map, transfer_map=transfer_map)
        do_ref = True
    out_path = args.out or str(HERE / ("qwen_rl_c_t2_summary.json" if args.mode == "t2" else "qwen_rl_c_summary.json"))
    tables_path = args.tables or str(HERE / ("qwen_rl_c_t2_tables.md" if args.mode == "t2" else "qwen_rl_c_tables.md"))
    summary = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "dir": str(Path(args.dir).resolve()),
               "mode": args.mode,
               "stats": {"bootstrap_resamples": args.n_boot, "bootstrap_seed": args.boot_seed,
                         "mcnemar": "two-sided exact binomial; raw p + Holm-Bonferroni adjusted p (families: 3 seeds per endpoint; 3 seeds x 3 greedy sets; 3 seeds per metric)",
                         "ci": "paired bootstrap percentile 95% CI (resample rows)"},
               "warnings": []}
    if not evals:
        summary["warnings"].append("no complete main eval JSONs found (qwen_rl_c_eval_*.json with greedy520)")
    if not transfers:
        summary["warnings"].append("no transfer JSONs found (qwen_rl_c_transfer_*.json)")
    summary["leakage"] = leakage_checks(args.dir, evals, transfers, mine, train)
    summary["training"] = {tag: training_summary(tj, mine) for tag, tj in train.items() if tj}
    summary["main"] = main_summary(evals, args.n_boot, args.boot_seed)
    summary["reference_7b"] = reference_7b(args.dir, evals, args.n_boot, args.boot_seed) if do_ref else {"available": False}
    summary["transfer"] = transfer_summary(transfers, args.n_boot, args.boot_seed)
    summary["cot"] = cot_summary(evals, args.n_boot, args.boot_seed)
    summary["gaming"] = gaming_summary(evals, args.n_boot, args.boot_seed)
    summary["files"] = {"evals": sorted(evals), "transfers": sorted(transfers), "train": sorted(train),
                        "mine": mine is not None}
    save_json(out_path, summary)
    tables = build_tables(summary)
    Path(tables_path).write_text(tables, encoding="utf-8")
    print(tables)
    print(f"saved {out_path} and {tables_path}", flush=True)
    if summary["warnings"]:
        print("WARNINGS:", summary["warnings"], flush=True)


if __name__ == "__main__":
    main()

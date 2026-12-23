"""A5 T3b report: full-train mining (mine_n=1074) -> if mixed>=20, 3-seed T3b (same T3 recipe, 20 steps)
evaluated on 30/120/520 greedy + 120 pass@8 (batched greedy; 520 batched is primary for T3b).

Files:
  qwen_rl_c_mine_full.json
  qwen_rl_c_s{0,1,2}b.json/.pt   (T3b training; --mine_from_json qwen_rl_c_mine_full.json --steps 20 ...)
  qwen_rl_c_eval_s{0,1,2}b.json  (greedy520 + pass8_120; 30/120 derived from 520)
  base = qwen_rl_c_eval_base.json (T2 batched base: greedy30/120/520/pass8)
Outputs: qwen_rl_c_t3b_summary.json, qwen_rl_c_t3b_tables.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from qwen_rl_c_common import aggregate_cot, holm_adjust, paired_binary  # noqa: E402
from qwen_rl_c_report import training_summary  # noqa: E402
from qwen_rl_c_t2_report import fmt_p, md_table, mean, pair  # noqa: E402

SEEDS = ["s0b", "s1b", "s2b"]


def load(p):
    p = Path(p)
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    mine = load(HERE / "qwen_rl_c_mine_full.json")
    base = load(HERE / "qwen_rl_c_eval_base.json")
    train = {s: load(HERE / f"qwen_rl_c_{s}.json") for s in SEEDS}
    ev = {s: load(HERE / f"qwen_rl_c_eval_{s}.json") for s in SEEDS}
    present = [s for s in SEEDS if ev[s] is not None and train[s] is not None]
    if mine is None:
        raise SystemExit("missing qwen_rl_c_mine_full.json")
    counts = mine.get("counts", {})
    decision = {"mine_n": mine.get("mine_n"), "mined_rows": mine.get("mined_rows"), "extended_rows": mine.get("extended_rows"),
                "mixed": counts.get("mixed"), "all_wrong": counts.get("all_wrong"), "all_right": counts.get("all_right"),
                "min_mixed_for_t3b": 20, "t3b_run": len(present) == 3, "present": present}
    (HERE / "qwen_rl_c_t3b_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=1), encoding="utf-8")
    if len(present) < 3:
        L = ["# A5 T3b decision\n", f"Full-train mining (mine_n={decision['mine_n']}): mixed = **{decision['mixed']}** (all_wrong={decision['all_wrong']}, all_right={decision['all_right']}); T3b threshold mixed>=20 → **not run** (present={present}).",
             "No T3b training/eval was started. This is the ceiling of the current mining protocol at G4 on the full 1074-row train set."]
        (HERE / "qwen_rl_c_t3b_tables.md").write_text("\n".join(L), encoding="utf-8")
        print("\n".join(L))
        return

    # counts / pairs
    counts_ev = {}
    for s in SEEDS:
        d = ev[s]
        counts_ev[s] = {"30": d["greedy30"], "120": d["greedy120"], "520": d["greedy520"], "pass8": d["pass8_120"]}
    counts_ev["base"] = {"30": base["greedy30"], "120": base["greedy120"], "520": base["greedy520"], "pass8": base["pass8_120"]}
    pairs = {"30": {}, "120": {}, "520": {}}
    for s in SEEDS:
        for k, key in (("30", "greedy30"), ("120", "greedy120"), ("520", "greedy520")):
            pairs[k][s] = pair(base[key]["per_row"], ev[s][key]["per_row"], 5000, 12345)
    for k in ("30", "120", "520"):
        add = holm_adjust([pairs[k][s]["mcnemar_p"] for s in SEEDS])
        for s, a in zip(SEEDS, add):
            pairs[k][s]["mcnemar_p_holm"] = a
    fam9 = [(s, k) for s in SEEDS for k in ("30", "120", "520")]
    adj = holm_adjust([pairs[k][s]["mcnemar_p"] for s, k in fam9])
    for (s, k), a in zip(fam9, adj):
        pairs[k][s]["mcnemar_p_holm9"] = a
    passk = {}
    for s in SEEDS:
        pk = {}
        for k in ("1", "2", "4", "8"):
            pk[k] = paired_binary([any(p["oks"]) for p in base["pass8_120"]["per_row"]], [any(p["oks"]) for p in ev[s]["pass8_120"]["per_row"]], n_boot=5000, seed=12345)
        passk[s] = pk
    # T9/gaming on 520
    cot, gaming = {}, {}
    for t in ["base"] + SEEDS:
        d = ev[t] if t != "base" else base
        cots = [p["cot"] for p in d["greedy520"]["per_row"]]
        cot[t] = aggregate_cot(cots)
        toks = [c["n_tokens"] for c in cots if c["n_tokens"] is not None]
        sv = sorted(toks)
        gaming[t] = {"n": len(cots), "hash4_rate": mean([1.0 if c["hash4"] else 0.0 for c in cots]),
                     "strict_format_rate": mean([1.0 if c["strict_format"] else 0.0 for c in cots]),
                     "empty_rate": mean([1.0 if c["empty"] else 0.0 for c in cots]),
                     "truncated_rate": mean([1.0 if c["truncated"] else 0.0 for c in cots]),
                     "n_tokens_mean": mean(toks), "n_tokens_max": sv[-1] if sv else None,
                     "max_line_repeat_max": max([c["max_line_repeat"] for c in cots]) if cots else None,
                     "distinct_5gram_ratio_mean": mean([c["distinct_5gram_ratio"] for c in cots])}
    ts = {s: training_summary(train[s], mine) for s in SEEDS}
    means = {}
    for k in ("30", "120", "520"):
        means[k] = {"base_correct": pairs[k][SEEDS[0]]["base_correct"], "n": pairs[k][SEEDS[0]]["n"],
                    "mean_rl_correct": mean([pairs[k][s]["rl_correct"] for s in SEEDS]),
                    "mean_rl_acc": mean([pairs[k][s]["rl_acc"] for s in SEEDS]),
                    "mean_delta_pp": mean([pairs[k][s]["delta_pp"] for s in SEEDS])}
    means["pass8"] = {k: mean([ev[s]["pass8_120"]["pass@k"][k] for s in SEEDS]) for k in ("1", "2", "4", "8")}
    out = {"note": "A5 T3b: full-train mining (mine_n=1074, G4) then 3 seeds with same T3 recipe (20 steps, bs4xG6, KL .05, clip .2, ppo_epochs=2, ppo_minibatch=24, lr 1e-5, length_norm, group adv). Eval: 30/120/520 greedy batched + 120 pass@8. 520 batched is primary for T3b (no sequential 520 for b tags).",
           "decision": decision, "mine": mine.get("counts"), "training": ts, "counts": {s: {"30": {"n": ev[s]["greedy30"]["n"], "correct": ev[s]["greedy30"]["correct"]}, "120": {"n": ev[s]["greedy120"]["n"], "correct": ev[s]["greedy120"]["correct"]}, "520": {"n": ev[s]["greedy520"]["n"], "correct": ev[s]["greedy520"]["correct"]}, "pass8": ev[s]["pass8_120"]["pass@k"]} for s in SEEDS},
           "base": {"30": base["greedy30"]["correct"], "120": base["greedy120"]["correct"], "520": base["greedy520"]["correct"], "pass8": base["pass8_120"]["pass@k"]},
           "pairs": pairs, "pass8_any": passk, "means": means, "cot": cot, "gaming": gaming}
    (HERE / "qwen_rl_c_t3b_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    L = ["# A5 T3b — full-train mining (1074) + 3-seed RL (same T3 recipe, 20 steps)\n",
         f"Full-train mining mine_n={decision['mine_n']}: **mixed={decision['mixed']}** (all_wrong={decision['all_wrong']}, all_right={decision['all_right']}, extended={decision['extended_rows']}). T3b run={decision['t3b_run']} (3 seeds, same T3 recipe: 20 steps, bs4×G6, KL .05, clip .2, ppo_epochs=2, ppo_minibatch=24; 3 seeds share the full mined pool). Eval: 30/120/520 greedy batched + 120 pass@8. **520 batched is primary for T3b; no sequential 520 for b tags.**\n"]
    rows = []
    for s in SEEDS:
        x = ts[s]
        rows.append([s, x["pool_mixed"], f"{x['reward_first']:.3f}→{x['reward_last']:.3f}", x["saturation_step_ge_0.99"], f"{x['frac_steps_zero_mixed']:.2f}", f"{x['kl_k3_mean']:.5f}", f"{x['clip_frac_mean']*100:.4f}%", f"{x['train_seconds']:.1f}"])
    L.append("## Training\n")
    L.append(md_table(["seed", "mixed pool", "R first→last", "sat step", "0-mixed frac", "KL3 mean", "clip_frac mean", "train s"], rows))
    L.append("## Main counts (batched greedy; 520 = primary for T3b)\n")
    rows = [["base", f"{base['greedy30']['correct']}/30", f"{base['greedy120']['correct']}/120", f"{base['greedy520']['correct']}/520", " / ".join(f"{base['pass8_120']['pass@k'][k]:.3f}" for k in ("1", "2", "4", "8"))]]
    for s in SEEDS:
        rows.append([s, f"{ev[s]['greedy30']['correct']}/30", f"{ev[s]['greedy120']['correct']}/120", f"{ev[s]['greedy520']['correct']}/520", " / ".join(f"{ev[s]['pass8_120']['pass@k'][k]:.3f}" for k in ("1", "2", "4", "8"))])
    L.append(md_table(["adapter", "30 greedy", "120 greedy", "520 greedy (batched, T3b primary)", "120 pass@1/2/4/8"], rows))
    rows = []
    for k in ("30", "120", "520"):
        for s in SEEDS:
            x = pairs[k][s]
            rows.append([k, s, x["n"], f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"[{x['boot_ci_low_pp']:+.2f},{x['boot_ci_high_pp']:+.2f}]", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"]), fmt_p(x.get("mcnemar_p_holm")), fmt_p(x.get("mcnemar_p_holm9"))])
    L.append("## Paired vs base\n")
    L.append(md_table(["set", "seed", "n", "base->RL", "delta", "CI", "base-only/RL-only", "McNemar p", "Holm p (3)", "Holm p (9)"], rows))
    rows = [[k, f"{v['mean_rl_correct']:.2f}/{v['n']}", f"{v['mean_delta_pp']:+.2f}pp"] for k, v in means.items() if k != "pass8"]
    rows.append(["pass@1/2/4/8", "", " / ".join(f"{means['pass8'][k]:.3f}" for k in ("1", "2", "4", "8"))])
    L.append("## 3-seed means\n")
    L.append(md_table(["endpoint", "mean RL correct", "mean delta / values"], rows))
    rows = []
    for s in SEEDS:
        for k in ("1", "2", "4", "8"):
            x = passk[s][k]
            rows.append([s, f"pass@{k}", f"{x['base_correct']}->{x['rl_correct']}", f"{x['delta_pp']:+.2f}pp", f"{x['base_only']}/{x['rl_only']}", fmt_p(x["mcnemar_p"])])
    L.append("## 120 pass@k any-correct (paired)\n")
    L.append(md_table(["seed", "metric", "base->RL", "delta", "base-only/RL-only", "McNemar p"], rows))
    rows = []
    for t in ["base"] + SEEDS:
        c = cot[t]; g = gaming[t]
        rows.append([t, f"{100*c['hash4']:.1f}%", f"{100*c['strict_support']:.1f}%", f"{100*c['first_eq_support']:.1f}%", f"{100*c['answer_ok']:.1f}%", f"{100*c['ok_and_strict_support']:.1f}%", f"{g['n_tokens_mean']:.2f}", g["n_tokens_max"], g["max_line_repeat_max"]])
    L.append("## 520 T9 / gaming (batched per_row)\n")
    L.append(md_table(["adapter", "####", "strict support", "first-eq support", "answer ok", "ok & strict", "tok mean", "tok max", "max line repeat"], rows))
    (HERE / "qwen_rl_c_t3b_tables.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

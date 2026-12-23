"""3-13: distillation-source quality sensitivity -- noisy gold CoT / self-generated
chains -> latent student, on variable tracking (T=5, m=7, n_ops=4, 3 seeds).

Conditions (all: latent + step-distill on all 5 positions, eval vs gold test):
  gold          : gold chain as targets (control, re-run here)
  noise10       : intermediate targets v1..v4 each corrupted w.p. 0.10 to a random
                  WRONG value; final-answer target stays gold
  noise25       : same, p=0.25
  selfgen_full  : token CoT teacher trained 2500 steps (same seed) greedily generates
                  chains on all 120k train prompts; all 5 positions supervised by the
                  generated chain (incl. its final answer)
  selfgen_weak  : weak token teacher (300 steps; calibrated from 100/300/600 pilot),
                  same self-generated procedure

Incremental/resumable: JSON is saved after the pilot, after each seed's teachers and
after every completed condition; `--append` skips already-saved conditions/seeds.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import gen_tracking  # noqa: E402
from tiny_more_lib import (DEV, aggregate_condition, cuda_mem, eval_latent_model, fmt_stat,  # noqa: E402
                           generate_token_chunked, make_model, save_json, set_seed, stat,
                           train_latent_model, train_token_model)

LATENT_KEYS = ["answer_acc", "state_step_acc_mean", "answer_nll", "full_chain_exact_acc", "intermediate_token_acc",
               "train_seconds", "final_train_loss"]


def corrupt_intermediate(C, p, m, seed):
    """Corrupt first T-1 columns with prob p to a uniformly random WRONG value; last column untouched."""
    rng = np.random.default_rng(seed)
    Cn = C.detach().cpu().numpy().copy()
    N, T = Cn.shape
    mask = rng.random((N, T - 1)) < p
    wrong = (Cn[:, :T - 1] + rng.integers(1, m, size=(N, T - 1))) % m
    Cn[:, :T - 1][mask] = wrong[mask]
    info = {"p": p, "n_train": int(N), "n_intermediate_labels": int(N * (T - 1)),
            "n_corrupted_labels": int(mask.sum()), "actual_corrupt_fraction": float(mask.mean()),
            "n_programs_with_any_corruption": int(mask.any(1).sum()),
            "fraction_programs_with_any_corruption": float(mask.any(1).mean()),
            "final_answer_target_corrupted": False, "rng_seed": int(seed)}
    return torch.tensor(Cn, dtype=torch.long, device=C.device), info


def corrupt_all(C, p, m, seed):
    """POST-HOC exploratory: corrupt ALL T targets (incl. final answer) w.p. p to a uniformly random WRONG value."""
    rng = np.random.default_rng(seed)
    Cn = C.detach().cpu().numpy().copy()
    N, T = Cn.shape
    mask = rng.random((N, T)) < p
    wrong = (Cn + rng.integers(1, m, size=(N, T))) % m
    Cn[mask] = wrong[mask]
    info = {"p": p, "n_train": int(N), "n_labels": int(N * T), "n_corrupted_labels": int(mask.sum()),
            "actual_corrupt_fraction": float(mask.mean()), "n_programs_with_any_corruption": int(mask.any(1).sum()),
            "fraction_programs_with_any_corruption": float(mask.any(1).mean()),
            "final_answer_target_corrupted": True,
            "n_final_answer_targets_corrupted": int(mask[:, -1].sum()),
            "fraction_final_answer_targets_corrupted": float(mask[:, -1].mean()), "rng_seed": int(seed)}
    return torch.tensor(Cn, dtype=torch.long, device=C.device), info


def teacher_report(gen_train, Ctr, gen_test, Cte):
    def rep(g, c):
        return {"chain_exact_acc": float((g == c).all(1).float().mean()),
                "token_acc": float((g == c).float().mean()),
                "answer_acc": float((g[:, -1] == c[:, -1]).float().mean()),
                "intermediate_token_acc": float((g[:, :-1] == c[:, :-1]).float().mean())}
    return {"train_in": rep(gen_train, Ctr), "test": rep(gen_test, Cte)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=7)
    ap.add_argument("--n_ops", type=int, default=4)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--weak_steps", type=int, default=300)
    ap.add_argument("--pilot_steps", default="100,300,600")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_train", type=int, default=120000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--noise_rates", default="0.10,0.25")
    ap.add_argument("--out", default="tiny_more_313.json")
    ap.add_argument("--append", action="store_true", help="resume: load existing JSON, skip completed pilot/teachers/conditions")
    ap.add_argument("--with_mid", action="store_true", help="EXPLORATORY post-hoc: add selfgen_mid with a mid-quality token teacher")
    ap.add_argument("--mid_steps", type=int, default=800)
    ap.add_argument("--with_chain_noise", action="store_true", help="EXPLORATORY post-hoc: add noise25_chain (all 5 targets incl. final answer corrupted w.p. 0.25)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rates = [float(x) for x in args.noise_rates.split(",")]
    args.vocab = args.m + 3
    args.out_vocab = args.m
    cond_names = ["gold"] + [f"noise{int(round(r * 100))}" for r in rates] + ["selfgen_full", "selfgen_weak"]
    if args.with_mid:
        cond_names.append("selfgen_mid")
    if args.with_chain_noise:
        cond_names.append("noise25_chain")
    t_start = time.time()
    if args.append and os.path.exists(args.out):
        out = json.load(open(args.out, encoding="utf-8"))
        out["config"] = vars(args)
        out.setdefault("seeds", {}); out.setdefault("teachers", {}); out.setdefault("pilot", {})
        out["task"]["device"] = str(DEV)
        print(f"append mode: saved seeds {sorted(out['seeds'].keys())}; pilot={'yes' if out['pilot'].get('chosen_weak_steps') is not None else 'no'}", flush=True)
    else:
        out = {"tag": "tiny_more_313", "task": {"name": "tracking", "m": args.m, "n_ops": args.n_ops, "T": args.T,
                                                 "prompt_len": 3 * args.n_ops + 4, "n_train": args.n_train,
                                                 "n_test": args.n_test, "noise_rates": rates,
                                                 "requested_weak_steps": args.weak_steps, "device": str(DEV)},
               "config": vars(args), "seeds": {}, "teachers": {}, "pilot": {}, "aggregate": {}, "verdicts": {}}
    Ptr, Ctr = gen_tracking(args.n_train, args.m, args.n_ops, seed=123, device=DEV)
    Pte, Cte = gen_tracking(args.n_test, args.m, args.n_ops, seed=999, device=DEV)
    Lp = Ptr.shape[1]
    print(f"task tracking m={args.m} n_ops={args.n_ops}: prompt_len={Lp} chain_len={Ctr.shape[1]} train={args.n_train} test={args.n_test}", flush=True)

    # ---------------- weak-teacher calibration pilot on seed 0 (token teacher only, cheap)
    if out["pilot"].get("chosen_weak_steps") is None:
        pilot_steps = [int(x) for x in args.pilot_steps.split(",") if x.strip()]
        pilot = {}
        for ws in sorted(set(pilot_steps + [args.weak_steps])):
            set_seed(0)
            pt = make_model(args, latent=False)
            a_p = copy.copy(args); a_p.steps = ws; a_p.warmup = min(args.warmup, ws)
            tr = train_token_model(pt, Ptr, Ctr, a_p, 0, f"pilot_token_{ws}", log_every=10 ** 9)
            gen = generate_token_chunked(pt, Ptr[:5000], Ctr.shape[1], Lp, bs=2000)
            chain_acc = float((gen == Ctr[:5000]).all(1).float().mean())
            pilot[str(ws)] = {"train_seconds": tr["train_seconds"], "train_chain_exact_acc_5k": chain_acc,
                              "train_answer_acc_5k": float((gen[:, -1] == Ctr[:5000, -1]).float().mean())}
            print(f"[pilot weak teacher {ws} steps] in-sample train chain acc {chain_acc:.4f} ({tr['train_seconds']:.1f}s)", flush=True)
            del pt; torch.cuda.empty_cache()
        weak_step_choice = args.weak_steps
        base_acc = pilot[str(args.weak_steps)]["train_chain_exact_acc_5k"]
        if base_acc < 0.10 or base_acc > 0.70:
            cand = [ws for ws in pilot if 0.15 <= pilot[str(ws)]["train_chain_exact_acc_5k"] <= 0.80] or list(pilot)
            weak_step_choice = min(cand, key=lambda ws: abs(pilot[str(ws)]["train_chain_exact_acc_5k"] - 0.60))
        out["pilot"] = {"token_only_train_chain_acc": pilot, "requested_weak_steps": args.weak_steps,
                        "chosen_weak_steps": int(weak_step_choice),
                        "rule": "keep 300 if in-sample train chain acc in [0.10,0.70]; else pick pilot budget with acc closest to 0.60"}
        out["task"]["weak_steps_used"] = int(weak_step_choice)
        print("weak teacher steps used:", weak_step_choice, flush=True)
        save_json(args.out, out)
    else:
        weak_step_choice = int(out["pilot"]["chosen_weak_steps"])
        print("reusing pilot; weak teacher steps:", weak_step_choice, flush=True)

    for seed in seeds:
        res = out["seeds"].setdefault(str(seed), {})
        done = [c for c in cond_names if c in res]
        if len(done) == len(cond_names) and str(seed) in out["teachers"]:
            print(f"seed {seed}: all conditions already saved; skip", flush=True)
            continue
        # ================= teachers (self-generated chains) =================
        set_seed(seed); tfull = make_model(args, latent=False)
        tr_f = train_token_model(tfull, Ptr, Ctr, args, seed, "teacher_full")
        gen_tr_f = generate_token_chunked(tfull, Ptr, Ctr.shape[1], Lp, bs=3000)
        gen_te_f = generate_token_chunked(tfull, Pte, Ctr.shape[1], Lp, bs=3000)
        rep_f = teacher_report(gen_tr_f, Ctr, gen_te_f, Cte)
        rep_f["train_seconds"] = tr_f["train_seconds"]
        print(f"[s{seed}] full teacher: train chain {rep_f['train_in']['chain_exact_acc']:.4f} | test chain {rep_f['test']['chain_exact_acc']:.4f} answer {rep_f['test']['answer_acc']:.4f}", flush=True)
        del tfull; torch.cuda.empty_cache()

        set_seed(seed); tw = make_model(args, latent=False)
        a_w = copy.copy(args); a_w.steps = int(weak_step_choice); a_w.warmup = min(args.warmup, int(weak_step_choice))
        tr_w = train_token_model(tw, Ptr, Ctr, a_w, seed, "teacher_weak", log_every=max(1, int(weak_step_choice) // 3))
        gen_tr_w = generate_token_chunked(tw, Ptr, Ctr.shape[1], Lp, bs=3000)
        gen_te_w = generate_token_chunked(tw, Pte, Ctr.shape[1], Lp, bs=3000)
        rep_w = teacher_report(gen_tr_w, Ctr, gen_te_w, Cte)
        rep_w["train_seconds"] = tr_w["train_seconds"]
        print(f"[s{seed}] weak teacher ({weak_step_choice} steps): train chain {rep_w['train_in']['chain_exact_acc']:.4f} | test chain {rep_w['test']['chain_exact_acc']:.4f} answer {rep_w['test']['answer_acc']:.4f}", flush=True)
        del tw; torch.cuda.empty_cache()
        out["teachers"][str(seed)] = {"full": rep_f, "weak": rep_w}
        gen_tr_m = None
        if args.with_mid:
            set_seed(seed); tm = make_model(args, latent=False)
            a_m = copy.copy(args); a_m.steps = int(args.mid_steps); a_m.warmup = min(args.warmup, int(args.mid_steps))
            tr_m = train_token_model(tm, Ptr, Ctr, a_m, seed, "teacher_mid", log_every=max(1, int(args.mid_steps) // 3))
            gen_tr_m = generate_token_chunked(tm, Ptr, Ctr.shape[1], Lp, bs=3000)
            gen_te_m = generate_token_chunked(tm, Pte, Ctr.shape[1], Lp, bs=3000)
            rep_m = teacher_report(gen_tr_m, Ctr, gen_te_m, Cte)
            rep_m["train_seconds"] = tr_m["train_seconds"]
            print(f"[s{seed}] mid teacher ({args.mid_steps} steps): train chain {rep_m['train_in']['chain_exact_acc']:.4f} | test chain {rep_m['test']['chain_exact_acc']:.4f} answer {rep_m['test']['answer_acc']:.4f}", flush=True)
            del tm; torch.cuda.empty_cache()
            out["teachers"][str(seed)]["mid"] = rep_m

        # ================= targets =================
        targets = {"gold": Ctr}
        noise_info = {}
        for r in rates:
            Cnoisy, info = corrupt_intermediate(Ctr, r, args.m, seed=seed * 1000 + int(round(r * 100)))
            targets[f"noise{int(round(r * 100))}"] = Cnoisy
            noise_info[f"noise{int(round(r * 100))}"] = info
        if args.with_chain_noise:
            Cnc, info_c = corrupt_all(Ctr, 0.25, args.m, seed=seed * 1000 + 525)
            targets["noise25_chain"] = Cnc
            noise_info["noise25_chain"] = info_c
        targets["selfgen_full"] = gen_tr_f
        targets["selfgen_weak"] = gen_tr_w
        if gen_tr_m is not None:
            targets["selfgen_mid"] = gen_tr_m
        res["noise_targets"] = noise_info
        res["cuda_mem"] = cuda_mem()
        save_json(args.out, out)

        # ================= latent students (save after each condition) =================
        for cond in cond_names:
            if cond in res:
                print(f"[s{seed}] {cond}: already saved; skip", flush=True)
                continue
            set_seed(seed); m = make_model(args, latent=True)
            npar = sum(p.numel() for p in m.parameters())
            tr = train_latent_model(m, Ptr, targets[cond], args, seed, al=1, distill_w=1.0, log_prefix=cond)
            te = eval_latent_model(m, Pte, Cte, al=1)
            d = {"seed": seed, "params": npar, "train_seconds": tr["train_seconds"],
                 "final_train_loss": tr["final_train_loss"], "test": te,
                 "answer_acc": te["answer_acc"], "state_step_acc_mean": te["state_step_acc_mean"],
                 "answer_nll": te["answer_nll"], "full_chain_exact_acc": te["full_chain_exact_acc"],
                 "intermediate_token_acc": te["intermediate_token_acc"],
                 "per_step_acc_vs_gold": te["per_step_acc_vs_gold"]}
            res[cond] = d
            res["cuda_mem"] = cuda_mem()
            save_json(args.out, out)
            print(f"[s{seed}] {cond:12s}: answer {te['answer_acc']:.4f} state {te['state_step_acc_mean']:.4f} "
                  f"nll {te['answer_nll']:.4f} per-step {[round(x,3) for x in te['per_step_acc_vs_gold']]} t={tr['train_seconds']:.1f}s", flush=True)
            del m; torch.cuda.empty_cache()
        print(f"--- saved {args.out} after seed {seed} ({time.time()-t_start:.1f}s)", flush=True)

    # ---------------- aggregate (over whatever is complete) ----------------
    all_seeds = sorted(int(x) for x in out["seeds"])
    agg = {}
    for cond in cond_names:
        ss = [s for s in all_seeds if cond in out["seeds"][str(s)]]
        if not ss:
            continue
        agg[cond] = aggregate_condition([out["seeds"][str(s)][cond] for s in ss], LATENT_KEYS)
        psteps = np.array([out["seeds"][str(s)][cond]["per_step_acc_vs_gold"] for s in ss])
        agg[cond]["per_step_acc_vs_gold_mean_steps"] = psteps.mean(0).tolist()
        agg[cond]["per_step_acc_vs_gold_sd_steps"] = psteps.std(0, ddof=1).tolist() if len(ss) > 1 else [0.0] * psteps.shape[1]
        agg[cond]["seeds"] = ss
    out["aggregate"] = agg
    tseeds = sorted(int(x) for x in out.get("teachers", {}))
    teach = {}
    for kind in ("full", "weak"):
        if not tseeds:
            break
        teach[kind] = {}
        for split in ("train_in", "test"):
            for key in ("chain_exact_acc", "token_acc", "answer_acc", "intermediate_token_acc"):
                teach[kind][f"{split}_{key}"] = stat([out["teachers"][str(s)][kind][split][key] for s in tseeds])
        teach[kind]["train_seconds"] = stat([out["teachers"][str(s)][kind]["train_seconds"] for s in tseeds])
    out["teacher_aggregate"] = teach
    if teach and "mid" in out["teachers"][str(tseeds[0])]:
        teach["mid"] = {}
        for split in ("train_in", "test"):
            for key in ("chain_exact_acc", "token_acc", "answer_acc", "intermediate_token_acc"):
                teach["mid"][f"{split}_{key}"] = stat([out["teachers"][str(s)]["mid"][split][key] for s in tseeds])
        teach["mid"]["train_seconds"] = stat([out["teachers"][str(s)]["mid"]["train_seconds"] for s in tseeds])
    missing = {c: [s for s in seeds if c not in out["seeds"].get(str(s), {})] for c in cond_names}
    missing = {c: v for c, v in missing.items() if v}
    complete = not missing
    out["completion"] = {"requested_seeds": seeds, "complete_seeds": [s for s in seeds if all(c in out["seeds"].get(str(s), {}) for c in cond_names)],
                         "missing": missing, "complete": complete}
    if complete:
        A = {c: {k: (v["mean"] if isinstance(v, dict) else v) for k, v in agg[c].items()} for c in cond_names}
        v = {}
        gold, n10, n25 = A["gold"], A["noise10"], A["noise25"]
        sgf, sgw = A["selfgen_full"], A["selfgen_weak"]
        drop10 = gold["answer_acc"] - n10["answer_acc"]
        drop25 = gold["answer_acc"] - n25["answer_acc"]
        v["H13a"] = {
            "gold_answer_acc": gold["answer_acc"], "noise10_answer_acc": n10["answer_acc"], "noise25_answer_acc": n25["answer_acc"],
            "drop_pp_noise10": 100 * drop10, "drop_pp_noise25": 100 * drop25,
            "gold_state_acc": gold["state_step_acc_mean"], "noise10_state_acc": n10["state_step_acc_mean"], "noise25_state_acc": n25["state_step_acc_mean"],
            "verdict_noise10": "robust" if (n10["answer_acc"] >= 0.95 and drop10 <= 0.02) else "sensitive_or_degraded",
            "verdict_noise25": "robust" if (n25["answer_acc"] >= 0.90 and drop25 <= 0.05) else "sensitive_or_degraded",
            "rule": "noise10 robust if acc>=.95 and drop<=2pp; noise25 robust if acc>=.90 and drop<=5pp; intermediate-only label noise, final target stays gold"}
        drop_full = gold["answer_acc"] - sgf["answer_acc"]
        drop_weak = gold["answer_acc"] - sgw["answer_acc"]
        v["H13b"] = {
            "gold_answer_acc": gold["answer_acc"], "selfgen_full_answer_acc": sgf["answer_acc"], "selfgen_weak_answer_acc": sgw["answer_acc"],
            "drop_pp_selfgen_full": 100 * drop_full, "drop_pp_selfgen_weak": 100 * drop_weak,
            "teacher_full_test_chain_acc": teach["full"]["test_chain_exact_acc"]["mean"],
            "teacher_weak_test_chain_acc": teach["weak"]["test_chain_exact_acc"]["mean"],
            "teacher_weak_test_answer_acc": teach["weak"]["test_answer_acc"]["mean"],
            "teacher_weak_train_chain_acc": teach["weak"]["train_in_chain_exact_acc"]["mean"],
            "selfgen_full_state_acc": sgf["state_step_acc_mean"], "selfgen_weak_state_acc": sgw["state_step_acc_mean"],
            "verdict_selfgen_full": "matches_gold" if (sgf["answer_acc"] >= 0.95 and drop_full <= 0.01) else "degrades_vs_gold",
            "verdict_selfgen_weak": "sensitive_to_weak_source" if (drop_weak > 0.05 or sgw["answer_acc"] < 0.90) else "robust_to_weak_source",
            "rule": "selfgen_full matches gold if acc>=.95 and drop<=1pp; weak source sensitive if drop>5pp or acc<.90"}
        if "selfgen_mid" in A:
            sgm = A["selfgen_mid"]
            v["selfgen_mid_exploratory"] = {
                "note": "POST-HOC exploratory, not in tiny_more_prereg.md; added after CPU pilot showed 800-step token teacher ~57% chain acc (between 600-step weak ~10% and 2500-step full 100%)",
                "selfgen_mid_answer_acc": sgm["answer_acc"], "state_acc": sgm["state_step_acc_mean"],
                "drop_pp_vs_gold": 100 * (gold["answer_acc"] - sgm["answer_acc"]),
                "teacher_mid_test_chain_acc": teach["mid"]["test_chain_exact_acc"]["mean"],
                "teacher_mid_test_answer_acc": teach["mid"]["test_answer_acc"]["mean"],
                "teacher_mid_train_chain_acc": teach["mid"]["train_in_chain_exact_acc"]["mean"]}
        if "noise25_chain" in A:
            nxc = A["noise25_chain"]
            v["noise25_chain_exploratory"] = {
                "note": "POST-HOC exploratory, not in tiny_more_prereg.md: 25% of ALL 5 targets incl. the final answer target are corrupted to random wrong values (independent label noise on the whole chain); expected answer acc <= ~0.75 if the student fits the noisy final labels (25% of test final targets are wrong)",
                "answer_acc": nxc["answer_acc"], "state_acc": nxc["state_step_acc_mean"], "answer_nll": nxc["answer_nll"],
                "per_step_acc_vs_gold_mean_steps": agg["noise25_chain"]["per_step_acc_vs_gold_mean_steps"],
                "drop_pp_vs_gold": 100 * (gold["answer_acc"] - nxc["answer_acc"]),
                "final_answer_target_corrupted_fraction": out["seeds"][str(all_seeds[0])]["noise_targets"]["noise25_chain"]["fraction_final_answer_targets_corrupted"],
                "verdict": "sensitive_when_final_answers_corrupted" if nxc["answer_acc"] < 0.90 else "unexpectedly_robust"}
        chance = 1.0 / args.m
        v["H13c"] = {"chance_level": chance,
                     "answer_acc_by_condition": {c: A[c]["answer_acc"] for c in cond_names},
                     "final_train_loss_by_condition": {c: A[c]["final_train_loss"] for c in cond_names},
                     "collapse_to_chance_or_below": [c for c in cond_names if A[c]["answer_acc"] <= chance + 0.02],
                     "nonfinite_loss_any": any(not np.isfinite(out["seeds"][str(s)][c]["final_train_loss"]) for s in seeds for c in cond_names)}
        out["verdicts"] = v
    else:
        out["verdicts"] = {"status": "incomplete_pending_resume", "missing": missing}
    out["elapsed_seconds"] = time.time() - t_start
    out["cuda_mem"] = cuda_mem()
    save_json(args.out, out)
    print("\n=== AGGREGATE (mean±sd over completed seeds) ===", flush=True)
    for c in cond_names:
        if c not in agg:
            continue
        print(f"{c:12s} seeds={agg[c]['seeds']}", " ".join(f"{k}={fmt_stat(agg[c].get(k))}" for k in ("answer_acc", "state_step_acc_mean", "answer_nll", "train_seconds")), "per-step", [round(x, 4) for x in agg[c]["per_step_acc_vs_gold_mean_steps"]], flush=True)
    if teach:
        print("TEACHERS full:", {k: round(teach["full"][k]["mean"], 4) for k in ("train_in_chain_exact_acc", "test_chain_exact_acc", "test_answer_acc")}, flush=True)
        print("TEACHERS weak:", {k: round(teach["weak"][k]["mean"], 4) for k in ("train_in_chain_exact_acc", "test_chain_exact_acc", "test_answer_acc")}, flush=True)
        if "mid" in teach:
            print("TEACHERS mid:", {k: round(teach["mid"][k]["mean"], 4) for k in ("train_in_chain_exact_acc", "test_chain_exact_acc", "test_answer_acc")}, flush=True)
    print("COMPLETION", json.dumps(out["completion"], ensure_ascii=False), flush=True)
    print("VERDICTS", json.dumps(out["verdicts"], ensure_ascii=False, indent=1), flush=True)
    print(f"saved {args.out}; elapsed {out['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

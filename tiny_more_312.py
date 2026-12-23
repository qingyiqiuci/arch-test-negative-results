"""3-12: longer-chain variable tracking (T=8, 7 assignment ops) -- token CoT vs
latent feedback (final-only / gold-CoT distill), 3 seeds, plus train-in vs
held-out baseline and analytic FLOPs. Prereg: tiny_more_prereg.md §1.

Task: prompt = [a0,b0,SEP, (d,s,k)*7, q] (25 tokens); chain = [v1..v7, answer]
(8 tokens). Same TinyLM (d=128, 2 layers, 4 heads, d_ff=256, max_len=48),
matched params (token chain adapter == latent proj), same budget as the
original tracking run: 2500 steps, bs=256, lr 1.5e-3 cosine, warmup 100;
120k train programs / 3000 new test programs; train-in = first 3000 of the
training pool.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import gen_tracking  # noqa: E402
from tiny_more_lib import (DEV, aggregate_condition, analytic_flops, cuda_mem, eval_latent_model,  # noqa: E402
                           eval_token_model, fmt_stat, make_model, save_json, set_seed, stat,
                           train_latent_model, train_token_model)

KEYS = ["answer_acc", "state_step_acc_mean", "answer_nll", "intermediate_token_acc", "full_chain_exact_acc",
        "token_acc", "teacher_forced_token_acc", "train_seconds", "final_train_loss",
        "train_in_answer_acc", "train_minus_test_answer_acc", "train_in_state_step_acc_mean"]


def flat(tr, te, trin, params, seed):
    d = {"seed": seed, "params": params, "train_seconds": tr["train_seconds"],
         "final_train_loss": tr["final_train_loss"], "test": te, "train_in": trin,
         "answer_acc": te["answer_acc"],
         "state_step_acc_mean": te.get("state_step_acc_mean"),
         "answer_nll": te.get("answer_nll"),
         "intermediate_token_acc": te.get("intermediate_token_acc"),
         "full_chain_exact_acc": te.get("full_chain_exact_acc"),
         "token_acc": te.get("token_acc"),
         "teacher_forced_token_acc": te.get("teacher_forced_token_acc"),
         "train_in_answer_acc": trin["answer_acc"],
         "train_minus_test_answer_acc": trin["answer_acc"] - te["answer_acc"],
         "train_in_state_step_acc_mean": trin.get("state_step_acc_mean")}
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=7)
    ap.add_argument("--n_ops", type=int, default=7)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=48)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_train", type=int, default=120000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--n_trainin", type=int, default=3000)
    ap.add_argument("--out", default="tiny_more_312.json")
    ap.add_argument("--append", action="store_true", help="merge new seeds into existing out JSON (keeps already-saved seeds)")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    args.vocab = args.m + 3
    args.out_vocab = args.m
    if args.append and os.path.exists(args.out):
        out = json.load(open(args.out, encoding="utf-8"))
        out["config"] = vars(args)
        print(f"append mode: existing seeds {sorted(out['seeds'].keys())}, adding {seeds}", flush=True)
    else:
        out = {"tag": "tiny_more_312", "task": {"name": "tracking_long", "m": args.m, "n_ops": args.n_ops,
                                                 "T": args.T, "prompt_len": 3 * args.n_ops + 4,
                                                 "n_train": args.n_train, "n_test": args.n_test,
                                                 "n_trainin": args.n_trainin},
               "config": vars(args), "seeds": {}, "aggregate": {}, "verdicts": {}}
    t_start = time.time()
    set_seed(123)
    Ptr, Ctr = gen_tracking(args.n_train, args.m, args.n_ops, seed=123, device=DEV)
    Pte, Cte = gen_tracking(args.n_test, args.m, args.n_ops, seed=999, device=DEV)
    Pin, Cin = Ptr[:args.n_trainin].clone(), Ctr[:args.n_trainin].clone()
    Lp = Ptr.shape[1]
    out["task"]["actual_prompt_len"] = int(Lp)
    out["task"]["actual_chain_len"] = int(Ctr.shape[1])
    assert Ctr.shape[1] == args.T
    out["flops"] = analytic_flops(args.d, args.n_layers, args.d_ff, args.out_vocab, Lp, args.T)
    print(f"task tracking-long m={args.m} n_ops={args.n_ops}: prompt_len={Lp} chain_len={Ctr.shape[1]} "
          f"train={args.n_train} test={args.n_test} train_in={args.n_trainin}", flush=True)
    print("FLOPs", json.dumps(out["flops"], indent=1), flush=True)
    save_json(args.out, out)

    for seed in seeds:
        res = {}
        # ---- token CoT
        set_seed(seed); tok = make_model(args, latent=False)
        npar = sum(p.numel() for p in tok.parameters())
        print(f"=== seed {seed}: token params {npar}", flush=True)
        tr = train_token_model(tok, Ptr, Ctr, args, seed, "token")
        te = eval_token_model(tok, Pte, Cte, al=1)
        trin = eval_token_model(tok, Pin, Cin, al=1)
        res["token"] = flat(tr, te, trin, npar, seed)
        print(f"[s{seed}] TOKEN test ans {te['answer_acc']:.4f} full {te['full_chain_exact_acc']:.4f} "
              f"train-in ans {trin['answer_acc']:.4f} t={tr['train_seconds']:.1f}s", flush=True)
        del tok; torch.cuda.empty_cache()
        # ---- latent final-only
        set_seed(seed); lf = make_model(args, latent=True)
        npar_l = sum(p.numel() for p in lf.parameters())
        tr = train_latent_model(lf, Ptr, Ctr, args, seed, al=1, distill_w=0.0, log_prefix="latent_final")
        te = eval_latent_model(lf, Pte, Cte, al=1)
        trin = eval_latent_model(lf, Pin, Cin, al=1)
        res["latent_final"] = flat(tr, te, trin, npar_l, seed)
        print(f"[s{seed}] LATENT_FINAL test ans {te['answer_acc']:.4f} state {te['state_step_acc_mean']:.4f} "
              f"train-in ans {trin['answer_acc']:.4f} t={tr['train_seconds']:.1f}s", flush=True)
        del lf; torch.cuda.empty_cache()
        # ---- latent + gold CoT distill
        set_seed(seed); ld = make_model(args, latent=True)
        tr = train_latent_model(ld, Ptr, Ctr, args, seed, al=1, distill_w=1.0, log_prefix="latent_distill")
        te = eval_latent_model(ld, Pte, Cte, al=1)
        trin = eval_latent_model(ld, Pin, Cin, al=1)
        res["latent_distill"] = flat(tr, te, trin, npar_l, seed)
        res["latent_distill"]["per_step_acc_vs_gold"] = te["per_step_acc_vs_gold"]
        print(f"[s{seed}] LATENT_DISTILL test ans {te['answer_acc']:.4f} state {te['state_step_acc_mean']:.4f} "
              f"train-in ans {trin['answer_acc']:.4f} t={tr['train_seconds']:.1f}s", flush=True)
        res["cuda_mem"] = cuda_mem()
        del ld; torch.cuda.empty_cache()
        out["seeds"][str(seed)] = res
        # aggregate so far
        have = sorted(int(x) for x in out["seeds"])
        out["aggregate"] = {c: aggregate_condition([out["seeds"][str(s)][c] for s in have], KEYS)
                            for c in ("token", "latent_final", "latent_distill") if all(c in out["seeds"].get(str(s), {}) for s in have)}
        out["elapsed_seconds"] = time.time() - t_start
        save_json(args.out, out)
        print(f"--- saved {args.out} after seed {seed} ({time.time()-t_start:.1f}s)", flush=True)

    # ---- aggregate + prereg verdicts
    all_seeds = sorted(int(x) for x in out["seeds"])
    agg = {}
    for c in ("token", "latent_final", "latent_distill"):
        agg[c] = aggregate_condition([out["seeds"][str(s)][c] for s in all_seeds], KEYS)
    out["aggregate"] = agg
    A = {c: {k: (v["mean"] if isinstance(v, dict) else v) for k, v in agg[c].items()} for c in agg}
    v = {}
    tok, dist, fin = A["token"], A["latent_distill"], A["latent_final"]
    if tok["answer_acc"] < 0.90:
        v["H12a"] = {"verdict": "inconclusive_token_not_learned", "token": tok["answer_acc"], "latent_distill": dist["answer_acc"]}
    else:
        gap = tok["answer_acc"] - dist["answer_acc"]
        if dist["answer_acc"] >= 0.95 and dist["answer_acc"] >= 0.90 and gap <= 0.02:
            verdict = "latent_parity_holds_T8"
        elif dist["answer_acc"] < 0.90 or gap > 0.05:
            verdict = "latent_degrades_or_fails_T8"
        else:
            verdict = "partial"
        v["H12a"] = {"verdict": verdict, "token_answer_acc": tok["answer_acc"], "latent_distill_answer_acc": dist["answer_acc"],
                     "gap_pp": 100 * gap, "rule": "parity if dist>=.95 and gap<=2pp; fail if dist<.90 or gap>5pp"}
    v["H12b"] = {"verdict": "final_only_still_fails" if fin["answer_acc"] < 0.50 else ("final_only_partially_learns" if fin["answer_acc"] < 0.80 else "final_only_learns"),
                 "latent_final_answer_acc": fin["answer_acc"], "latent_distill_answer_acc": dist["answer_acc"],
                 "latent_final_state_acc": fin.get("state_step_acc_mean"), "rule": "fail if <.50, partial .5-.8, learns >=.80"}
    gaps = {c: A[c]["train_minus_test_answer_acc"] for c in A}
    v["H12c"] = {"train_minus_test_answer_acc": gaps,
                 "verdict": "no_memorization_explanation" if all(abs(g) <= 0.02 for g in gaps.values()) else "check_memory_gap",
                 "rule": "|train-in minus test| <=2pp for all conditions -> accuracy not attributable to memorized programs"}
    v["H12c"]["train_in_answer_acc"] = {c: A[c]["train_in_answer_acc"] for c in A}
    out["verdicts"] = v
    out["elapsed_seconds"] = time.time() - t_start
    out["cuda_mem"] = cuda_mem()
    save_json(args.out, out)
    print("\n=== AGGREGATE (mean±sd over seeds) ===", flush=True)
    for c in agg:
        print(c, " ".join(f"{k}={fmt_stat(agg[c].get(k))}" for k in ("answer_acc", "state_step_acc_mean", "answer_nll", "train_seconds", "train_in_answer_acc", "train_minus_test_answer_acc")), flush=True)
    print("VERDICTS", json.dumps(v, ensure_ascii=False, indent=1), flush=True)
    print(f"saved {args.out}; elapsed {out['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

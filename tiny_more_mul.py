"""Optional 3-12 supplement: 3-digit x 1-digit multiplication -- train-in vs
held-out (partial-memorization baseline) + v1-direct latent variant, 3 seeds.

train split = 6200 of the 7200 (a,b) combos; test = 1000 held-out combos.
Conditions per seed: token CoT, latent_final, latent_distill, latent_direct_distill
(v1 read directly from prompt last hidden state, T-1 feedback steps, gold distill).
Train-in = accuracy on the full 6200 training combos; test = 1000 held-out combos.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot_mul import build_mul_data  # noqa: E402
from tiny_more_lib import (DEV, aggregate_condition, analytic_flops, cuda_mem, eval_latent_model,  # noqa: E402
                           eval_token_model, fmt_stat, make_model, save_json, set_seed, stat,
                           train_latent_model, train_token_model)

KEYS = ["answer_acc", "answer_digit_acc", "state_step_acc_mean", "answer_nll", "full_chain_exact_acc",
        "intermediate_token_acc", "train_seconds", "final_train_loss", "train_in_answer_acc",
        "train_minus_test_answer_acc", "train_in_state_step_acc_mean"]
CONDS = ["token", "latent_final", "latent_distill", "latent_direct_distill"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--answer_len", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=32)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="tiny_more_mul.json")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    args.vocab = 11
    args.out_vocab = 10
    out = {"tag": "tiny_more_mul", "task": {"name": "mul3x1", "T": args.T, "answer_len": args.answer_len,
                                             "prompt_len": 5, "train_combos": 6200, "test_combos": args.n_test},
           "config": vars(args), "seeds": {}, "aggregate": {}, "verdicts": {}}
    t_start = time.time()
    (Ptr, Ctr), (Pte, Cte) = build_mul_data(args.n_test, seed=0, device=DEV)
    Lp = Ptr.shape[1]
    out["flops"] = analytic_flops(args.d, args.n_layers, args.d_ff, args.out_vocab, Lp, args.T)
    print(f"mul3x1: prompt_len={Lp} chain_len={Ctr.shape[1]} train={Ptr.shape[0]} test={Pte.shape[0]}", flush=True)
    print("analytic FLOPs tiny:", json.dumps(out["flops"]["tiny_actual"], indent=1), flush=True)
    save_json(args.out, out)

    for seed in seeds:
        res = {}
        # ---- token
        set_seed(seed); tok = make_model(args, latent=False)
        np_ = sum(p.numel() for p in tok.parameters())
        tr = train_token_model(tok, Ptr, Ctr, args, seed, "token")
        te = eval_token_model(tok, Pte, Cte, al=args.answer_len)
        trin = eval_token_model(tok, Ptr, Ctr, al=args.answer_len)
        res["token"] = {"seed": seed, "params": np_, "train_seconds": tr["train_seconds"], "final_train_loss": tr["final_train_loss"],
                        "test": te, "train_in": trin,
                        "answer_acc": te["answer_acc"], "answer_digit_acc": te["answer_digit_acc"],
                        "state_step_acc_mean": te["intermediate_token_acc"], "full_chain_exact_acc": te["full_chain_exact_acc"],
                        "intermediate_token_acc": te["intermediate_token_acc"],
                        "train_in_answer_acc": trin["answer_acc"], "train_minus_test_answer_acc": trin["answer_acc"] - te["answer_acc"],
                        "train_in_state_step_acc_mean": trin["intermediate_token_acc"]}
        print(f"[s{seed}] token test {te['answer_acc']:.4f} train-in {trin['answer_acc']:.4f} gap {trin['answer_acc']-te['answer_acc']:+.4f} t={tr['train_seconds']:.1f}s", flush=True)
        del tok; torch.cuda.empty_cache()

        specs = [("latent_final", False, 0.0), ("latent_distill", False, 1.0), ("latent_direct_distill", True, 1.0)]
        for name, direct, dw in specs:
            set_seed(seed); m = make_model(args, latent=True, direct=direct)
            np_ = sum(p.numel() for p in m.parameters())
            tr = train_latent_model(m, Ptr, Ctr, args, seed, al=args.answer_len, distill_w=dw, log_prefix=name)
            te = eval_latent_model(m, Pte, Cte, al=args.answer_len)
            trin = eval_latent_model(m, Ptr, Ctr, al=args.answer_len)
            res[name] = {"seed": seed, "params": np_, "train_seconds": tr["train_seconds"], "final_train_loss": tr["final_train_loss"],
                         "test": te, "train_in": trin, "per_step_acc_vs_gold": te["per_step_acc_vs_gold"],
                         "answer_acc": te["answer_acc"], "answer_digit_acc": te["answer_digit_acc"],
                         "state_step_acc_mean": te["state_step_acc_mean"], "answer_nll": te["answer_nll"],
                         "full_chain_exact_acc": te["full_chain_exact_acc"], "intermediate_token_acc": te["intermediate_token_acc"],
                         "train_in_answer_acc": trin["answer_acc"], "train_minus_test_answer_acc": trin["answer_acc"] - te["answer_acc"],
                         "train_in_state_step_acc_mean": trin["state_step_acc_mean"]}
            print(f"[s{seed}] {name}: test {te['answer_acc']:.4f} state {te['state_step_acc_mean']:.4f} train-in {trin['answer_acc']:.4f} gap {trin['answer_acc']-te['answer_acc']:+.4f} t={tr['train_seconds']:.1f}s", flush=True)
            del m; torch.cuda.empty_cache()
        res["cuda_mem"] = cuda_mem()
        out["seeds"][str(seed)] = res
        save_json(args.out, out)
        print(f"--- saved {args.out} after seed {seed} ({time.time()-t_start:.1f}s)", flush=True)

    agg = {c: aggregate_condition([out["seeds"][str(s)][c] for s in seeds], KEYS) for c in CONDS}
    out["aggregate"] = agg
    A = {c: {k: (v["mean"] if isinstance(v, dict) else v) for k, v in agg[c].items()} for c in CONDS}
    v = {}
    gaps = {c: A[c]["train_minus_test_answer_acc"] for c in CONDS}
    v["memory_baseline"] = {"train_in_answer_acc": {c: A[c]["train_in_answer_acc"] for c in CONDS},
                            "test_answer_acc": {c: A[c]["answer_acc"] for c in CONDS},
                            "train_minus_test_answer_acc": gaps,
                            "verdict": "no_memorization_gap_gt_2pp" if all(abs(g) <= 0.02 for g in gaps.values()) else "some_conditions_show_train_in_advantage",
                            "rule": "|train-in minus held-out| <=2pp for all conditions -> accuracy not explained by memorizing the 6200 combos"}
    v["direct_vs_old_mul"] = {"latent_distill_answer_acc": A["latent_distill"]["answer_acc"],
                              "latent_direct_distill_answer_acc": A["latent_direct_distill"]["answer_acc"],
                              "direct_minus_old_pp": 100 * (A["latent_direct_distill"]["answer_acc"] - A["latent_distill"]["answer_acc"]),
                              "latent_distill_state_acc": A["latent_distill"]["state_step_acc_mean"],
                              "latent_direct_distill_state_acc": A["latent_direct_distill"]["state_step_acc_mean"],
                              "old_train_seconds": A["latent_distill"]["train_seconds"],
                              "direct_train_seconds": A["latent_direct_distill"]["train_seconds"],
                              "train_speedup_old_over_direct": A["latent_distill"]["train_seconds"] / A["latent_direct_distill"]["train_seconds"],
                              "verdict": "direct_holds_quality" if (A["latent_direct_distill"]["answer_acc"] >= 0.95 and 100 * (A["latent_direct_distill"]["answer_acc"] - A["latent_distill"]["answer_acc"]) >= -1.0) else "direct_degrades_or_fails"}
    out["verdicts"] = v
    out["elapsed_seconds"] = time.time() - t_start
    out["cuda_mem"] = cuda_mem()
    save_json(args.out, out)
    print("\n=== AGGREGATE (mean±sd over seeds) ===", flush=True)
    for c in CONDS:
        print(f"{c:22s}", " ".join(f"{k}={fmt_stat(agg[c].get(k))}" for k in ("answer_acc", "state_step_acc_mean", "answer_nll", "train_in_answer_acc", "train_minus_test_answer_acc", "train_seconds")), flush=True)
    print("VERDICTS", json.dumps(v, ensure_ascii=False, indent=1), flush=True)
    print(f"saved {args.out}; elapsed {out['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

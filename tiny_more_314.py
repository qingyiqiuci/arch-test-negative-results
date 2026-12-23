"""3-14: v1 direct-read latent feedback (prompt's last hidden state directly yields v1,
T-1 feedback steps) vs old latent (T feedback steps) vs token CoT on variable
tracking T=5, 3 seeds. Measures quality, analytic KV-cache FLOPs (tiny + Qwen
reference), measured executed FLOPs (FlopCounterMode, uncached reference
implementation), training wall-clock and inference latency (interleaved, CUDA events).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import gen_tracking  # noqa: E402
from tiny_more_lib import (DEV, aggregate_condition, analytic_flops, cuda_mem, cuda_time_once,  # noqa: E402
                           eval_latent_model, eval_token_model, fmt_stat, make_model,
                           measure_ops_flops, save_json, set_seed, stat, sync, train_latent_model,
                           train_token_model)

KEYS = ["answer_acc", "state_step_acc_mean", "answer_nll", "full_chain_exact_acc", "intermediate_token_acc",
        "train_seconds", "final_train_loss"]
NAMES = ["token", "latent_old", "latent_direct"]


@torch.no_grad()
def timed_forward(kind, model, P):
    if kind == "token":
        return model.token_generate(P, model.T, P.shape[1])
    return model.latent_forward(P)


@torch.no_grad()
def eval_pass(kind, model, P, bs):
    for i in range(0, P.shape[0], bs):
        q = P[i:i + bs]
        if kind == "token":
            model.token_generate(q, model.T, q.shape[1])
        else:
            model.latent_forward(q)


@torch.no_grad()
def interleaved_timing(kinds, models, P, reps, warmup):
    """Alternate models every repetition so shared-GPU drift affects all equally."""
    for name in NAMES:
        for _ in range(warmup):
            timed_forward(kinds[name], models[name], P)
    sync()
    times = {name: [] for name in NAMES}
    for _ in range(reps):
        for name in NAMES:
            times[name].append(cuda_time_once(lambda n=name: timed_forward(kinds[n], models[n], P)))
    out = {}
    for name in NAMES:
        a = np.array(times[name])
        out[name] = {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()), "min_ms": float(a.min()),
                     "max_ms": float(a.max()), "reps": reps, "samples": int(P.shape[0])}
    return out


@torch.no_grad()
def interleaved_full_eval_timing(kinds, models, P, reps, warmup, batch_sizes):
    for name in NAMES:
        for _ in range(warmup):
            eval_pass(kinds[name], models[name], P, batch_sizes[name])
    sync()
    times = {name: [] for name in NAMES}
    for _ in range(reps):
        for name in NAMES:
            times[name].append(cuda_time_once(lambda n=name: eval_pass(kinds[n], models[n], P, batch_sizes[n])))
    out = {}
    for name in NAMES:
        a = np.array(times[name])
        out[name] = {"median_ms_total": float(np.median(a)), "mean_ms_total": float(a.mean()),
                     "median_ms_per_sample": float(np.median(a) / P.shape[0]), "reps": reps, "n_samples": int(P.shape[0])}
    return out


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
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_train", type=int, default=120000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--out", default="tiny_more_314.json")
    ap.add_argument("--ckpt_dir", default=".")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    args.vocab = args.m + 3
    args.out_vocab = args.m
    out = {"tag": "tiny_more_314", "task": {"name": "tracking", "m": args.m, "n_ops": args.n_ops, "T": args.T,
                                             "prompt_len": 3 * args.n_ops + 4, "n_train": args.n_train,
                                             "n_test": args.n_test},
           "config": vars(args), "seeds": {}, "aggregate": {}, "verdicts": {},
           "timing_note": "shared GPU (concurrent Qwen jobs); models interleaved round-by-round within one process; CUDA events; medians reported; latency is comparative not absolute.",
           "flops_note": "analytic = KV-cache inference formula; measured = FlopCounterMode over the uncached reference implementation (each feedback step recomputes the whole prefix)"}
    t_start = time.time()
    set_seed(123)
    Ptr, Ctr = gen_tracking(args.n_train, args.m, args.n_ops, seed=123, device=DEV)
    Pte, Cte = gen_tracking(args.n_test, args.m, args.n_ops, seed=999, device=DEV)
    Lp = Ptr.shape[1]
    out["task"]["prompt_len"] = int(Lp)
    out["flops"] = analytic_flops(args.d, args.n_layers, args.d_ff, args.out_vocab, Lp, args.T)
    print(f"task tracking m={args.m} n_ops={args.n_ops}: prompt_len={Lp} chain_len={Ctr.shape[1]} train={args.n_train} test={args.n_test}", flush=True)
    print("analytic FLOPs tiny:", json.dumps(out["flops"]["tiny_actual"], indent=1), flush=True)
    print("analytic FLOPs qwen:", json.dumps(out["flops"]["qwen_ref"], indent=1), flush=True)
    save_json(args.out, out)

    kinds = {"token": "token", "latent_old": "latent", "latent_direct": "latent"}
    for seed in seeds:
        res = {}
        models = {}
        # ---- train (each model init explicitly seeded; training loop re-seeds identically)
        set_seed(seed); tok = make_model(args, latent=False)
        tr = train_token_model(tok, Ptr, Ctr, args, seed, "token")
        te = eval_token_model(tok, Pte, Cte, al=1)
        res["token"] = {"seed": seed, "params": sum(p.numel() for p in tok.parameters()), **tr, "test": te,
                        "answer_acc": te["answer_acc"], "state_step_acc_mean": te.get("state_step_acc_mean"),
                        "full_chain_exact_acc": te["full_chain_exact_acc"], "intermediate_token_acc": te.get("intermediate_token_acc")}
        models["token"] = tok
        torch.save(tok.state_dict(), os.path.join(args.ckpt_dir, f"tiny_more_314_ckpt_token_s{seed}.pt"))
        print(f"[s{seed}] token ans {te['answer_acc']:.4f} full {te['full_chain_exact_acc']:.4f} t={tr['train_seconds']:.1f}s", flush=True)

        for name in ("latent_old", "latent_direct"):
            set_seed(seed)
            m = make_model(args, latent=True, direct=(name == "latent_direct"))
            tr = train_latent_model(m, Ptr, Ctr, args, seed, al=1, distill_w=1.0, log_prefix=name)
            te = eval_latent_model(m, Pte, Cte, al=1)
            res[name] = {"seed": seed, "params": sum(p.numel() for p in m.parameters()), **tr, "test": te,
                         "answer_acc": te["answer_acc"], "state_step_acc_mean": te["state_step_acc_mean"],
                         "answer_nll": te["answer_nll"], "full_chain_exact_acc": te["full_chain_exact_acc"],
                         "intermediate_token_acc": te["intermediate_token_acc"]}
            models[name] = m
            torch.save(m.state_dict(), os.path.join(args.ckpt_dir, f"tiny_more_314_ckpt_{name}_s{seed}.pt"))
            print(f"[s{seed}] {name} ans {te['answer_acc']:.4f} state {te['state_step_acc_mean']:.4f} nll {te['answer_nll']:.4f} t={tr['train_seconds']:.1f}s", flush=True)

        # ---- measured executed FLOPs (reference uncached implementation, batch 16)
        fl = {}
        for name in NAMES:
            with torch.no_grad():
                f = measure_ops_flops(kinds[name], models[name], Pte[:16])
            fl[name] = {"batch": 16, "total_flops": f, "per_sample_flops": f / 16}
        res["measured_flops"] = fl
        res["measured_flops_per_sample_ratio_vs_old"] = {n: fl[n]["per_sample_flops"] / fl["latent_old"]["per_sample_flops"] for n in NAMES}
        print(f"[s{seed}] measured executed FLOPs/sample: " + ", ".join(f"{n}={fl[n]['per_sample_flops']/1e6:.3f}M" for n in NAMES), flush=True)

        # ---- inference latency (interleaved)
        lat = {"B1": interleaved_timing(kinds, models, Pte[:1], reps=60, warmup=15),
               "B32": interleaved_timing(kinds, models, Pte[:32], reps=40, warmup=10),
               "B128": interleaved_timing(kinds, models, Pte[:128], reps=25, warmup=8)}
        # convert to per-sample ms
        for b, key in ((1, "B1"), (32, "B32"), (128, "B128")):
            for n in NAMES:
                lat[key][n]["ms_per_sample"] = lat[key][n]["median_ms"] / b
        lat["full_test3000"] = interleaved_full_eval_timing(kinds, models, Pte, reps=5, warmup=2,
                                                             batch_sizes={"token": 1500, "latent_old": 256, "latent_direct": 256})
        res["latency"] = lat
        res["cuda_mem"] = cuda_mem()
        out["seeds"][str(seed)] = res
        print(f"[s{seed}] ms/sample B1: " + ", ".join(f"{n}={lat['B1'][n]['ms_per_sample']:.4f}" for n in NAMES), flush=True)
        print(f"[s{seed}] ms/sample full3000: " + ", ".join(f"{n}={lat['full_test3000'][n]['median_ms_per_sample']:.4f}" for n in NAMES), flush=True)
        del models; torch.cuda.empty_cache()
        save_json(args.out, out)
        print(f"--- saved {args.out} after seed {seed} ({time.time()-t_start:.1f}s)", flush=True)

    # ---------------- aggregate ----------------
    agg = {c: aggregate_condition([out["seeds"][str(s)][c] for s in seeds], KEYS) for c in NAMES}
    out["aggregate"] = agg
    A = {c: {k: (v["mean"] if isinstance(v, dict) else v) for k, v in agg[c].items()} for c in NAMES}

    def lat_stat(fn):
        return {n: stat([fn(out["seeds"][str(s)]["latency"], n) for s in seeds]) for n in NAMES}

    latagg = {"B1_ms_per_sample": lat_stat(lambda L, n: L["B1"][n]["ms_per_sample"]),
              "B32_ms_per_sample": lat_stat(lambda L, n: L["B32"][n]["ms_per_sample"]),
              "B128_ms_per_sample": lat_stat(lambda L, n: L["B128"][n]["ms_per_sample"]),
              "full3000_ms_per_sample": lat_stat(lambda L, n: L["full_test3000"][n]["median_ms_per_sample"])}
    out["latency_aggregate"] = latagg
    mf = {n: stat([out["seeds"][str(s)]["measured_flops"][n]["per_sample_flops"] for s in seeds]) for n in NAMES}
    out["measured_flops_aggregate"] = mf

    tiny = out["flops"]["tiny_actual"]; qref = out["flops"]["qwen_ref"]
    oldv, directv, tokv = A["latent_old"], A["latent_direct"], A["token"]
    v = {}
    d_gap = oldv["answer_acc"] - directv["answer_acc"]
    if directv["answer_acc"] >= 0.95 and d_gap <= 0.01 and directv["state_step_acc_mean"] >= 0.98:
        verdict = "quality_held"
    elif directv["answer_acc"] < 0.90 or d_gap > 0.02:
        verdict = "quality_degraded"
    else:
        verdict = "partial"
    v["H14a"] = {"verdict": verdict, "token_answer_acc": tokv["answer_acc"], "latent_old_answer_acc": oldv["answer_acc"],
                 "latent_direct_answer_acc": directv["answer_acc"], "old_minus_direct_pp": 100 * d_gap,
                 "state_acc_old": oldv["state_step_acc_mean"], "state_acc_direct": directv["state_step_acc_mean"],
                 "rule": "held if direct>=.95, old-direct<=1pp, state>=.98; degraded if direct<.90 or gap>2pp"}
    v["H14b"] = {"tiny_analytic": {k: tiny[k] for k in ("token_cot", "latent_old", "latent_direct", "old_over_token", "direct_over_token", "direct_saving_vs_old_pct")},
                 "qwen_ref": qref,
                 "verdict": "direct_equals_token_flops_at_all_scales; old_extra_step_is_cheap_vs_heads_at_qwen_scale" if abs(tiny["direct_over_token"] - 1) < 1e-9 else "check_formula",
                 "note": "direct = prompt + (T-1)*(proj+backbone) + T*head == token CoT analytic FLOPs exactly; old = prompt + T*(proj+backbone) + 1*head"}
    l1 = {n: latagg["B1_ms_per_sample"][n]["mean"] for n in NAMES}
    lf = {n: latagg["full3000_ms_per_sample"][n]["mean"] for n in NAMES}
    tb = {n: A[n]["train_seconds"] for n in NAMES}
    v["H14c"] = {"train_seconds": tb, "train_direct_over_old": tb["latent_direct"] / tb["latent_old"],
                 "train_direct_over_token": tb["latent_direct"] / tb["token"],
                 "B1_ms_per_sample": l1, "full3000_ms_per_sample": lf,
                 "B1_direct_over_old": l1["latent_direct"] / l1["latent_old"],
                 "full_direct_over_old": lf["latent_direct"] / lf["latent_old"],
                 "B1_direct_over_token": l1["latent_direct"] / l1["token"],
                 "full_direct_over_token": lf["latent_direct"] / lf["token"],
                 "verdict": "direct_faster_than_old" if (l1["latent_direct"] < l1["latent_old"] and lf["latent_direct"] < lf["latent_old"] and tb["latent_direct"] < tb["latent_old"]) else "mixed_or_no_gain"}
    mfa = {n: mf[n]["mean"] for n in NAMES}
    v["H14d"] = {"measured_flops_per_sample": mfa,
                 "measured_direct_over_old": mfa["latent_direct"] / mfa["latent_old"],
                 "measured_direct_over_token": mfa["latent_direct"] / mfa["token"],
                 "predicted_direct_over_old_uncached": (args.T * Lp + (args.T - 1) * args.T / 2) / ((args.T + 1) * Lp + args.T * (args.T + 1) / 2),
                 "predicted_direct_over_token_uncached": 1.0,
                 "uncached_token_forward_units": {"token": args.T * Lp + (args.T - 1) * args.T / 2,
                                                  "latent_old": (args.T + 1) * Lp + args.T * (args.T + 1) / 2,
                                                  "latent_direct": args.T * Lp + (args.T - 1) * args.T / 2},
                 "note": "uncached reference impl: old runs prompt + T prefix-recompute steps; direct/token run prompt + (T-1) steps"}
    out["verdicts"] = v
    out["elapsed_seconds"] = time.time() - t_start
    out["cuda_mem"] = cuda_mem()
    save_json(args.out, out)
    print("\n=== AGGREGATE (mean±sd over seeds) ===", flush=True)
    for c in NAMES:
        print(f"{c:14s}", " ".join(f"{k}={fmt_stat(agg[c].get(k))}" for k in ("answer_acc", "state_step_acc_mean", "answer_nll", "train_seconds")), flush=True)
    print("latency B1:", {n: round(latagg["B1_ms_per_sample"][n]["mean"], 4) for n in NAMES}, flush=True)
    print("latency full3000:", {n: round(latagg["full3000_ms_per_sample"][n]["mean"], 5) for n in NAMES}, flush=True)
    print("measured FLOPs/sample:", {n: round(mf[n]["mean"] / 1e6, 3) for n in NAMES}, "M", flush=True)
    print("VERDICTS", json.dumps(v, ensure_ascii=False, indent=1), flush=True)
    print(f"saved {args.out}; elapsed {out['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""5-06 harder2 pilot: find a convergent mid-hard NEW task with a layer0 depth gradient.

Pre-registered in early_exit_seqlvl_harder2_prereg.md (2026-12-23 10:58, before any run).
Candidates (7.94M, seed0, 1600 steps each, same recipe as 5-06):
  hard2_60 : hard positions i%5 in {0,1,2} (33/55=60.0% hard); hard rule = 2-term (x[i-5]+x[i-7])
  hard3_50 : hard positions odd (27/55=49.09% hard);       hard rule = 3-term (x[i-3]+x[i-5]+x[i-7])
  hard3_60 : hard positions i%5 in {0,1,2} (60.0% hard);   hard rule = 3-term (x[i-3]+x[i-5]+x[i-7])
easy rule all: x[i+1]=(x[i]+1)%10; prefix x[0..7] random; T=64.
Success = test full>=.95 & hard>=.90 AND layer0_hard < full_hard - 1.0pp.
Train candidates in order C2->C1->C3; first success stops candidate search and is evaluated
(5-06 same protocol: val seed303 selects tau* for mean_conf; test seed202; FLOPs; ECE; token
active_v2@.5; OOD 999/777; high-hard stratum = top25% by layer0 hard errors k0_hard).
Stages: train / eval / all.
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit import EarlyExitLM, mean_exit_ce
from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import now_iso, ece_binary
from early_exit_seqlvl import (
    load_scaled, full_layer_logits, apply_tau, sweep_thresholds, pick_from_sweep,
    forward_seqlvl, temperature_report,
)
from early_exit_seqlvl_more import (
    layer_stats, run_seqlvl_split, run_active_v2, token_metrics, ece_from_arrays,
    ece_from_pe_logits, gather_exit_logits, seq_metrics_arrays, PRIMARY,
)

TRAIN_T = 64
TASKS = ["hard2_60", "hard3_50", "hard3_60"]


def gen_task(n, T=64, task="hard2_60", seed=0, vocab=10, device="cpu"):
    """New mid-hard tasks on the existing pattern-generator style. types: 0=easy, 1=hard."""
    def is_hard(i):
        if task == "hard2_60" or task == "hard3_60":
            return (i % 5) in (0, 1, 2)
        if task == "hard3_50":
            return (i % 2) == 1
        raise ValueError(task)
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T), dtype=np.int64)
    x[:, :8] = rng.integers(0, vocab, size=(n, 8))
    for i in range(7, T - 1):
        if is_hard(i):
            if task == "hard2_60":
                x[:, i + 1] = (x[:, i - 5] + x[:, i - 7]) % vocab
            else:  # hard3_50, hard3_60
                x[:, i + 1] = (x[:, i - 3] + x[:, i - 5] + x[:, i - 7]) % vocab
        else:
            x[:, i + 1] = (x[:, i] + 1) % vocab
    types = np.array([1 if is_hard(i) else 0 for i in range(T - 1)], dtype=np.int64)
    return torch.tensor(x, dtype=torch.long, device=device), types


def task_desc(task):
    return {
        "hard2_60": {"hard_rule": "(x[i-5]+x[i-7])%10", "hard_positions": "i%5 in {0,1,2}", "n_eval_hard": 33, "n_eval_easy": 22, "hard_frac": 33 / 55},
        "hard3_50": {"hard_rule": "(x[i-3]+x[i-5]+x[i-7])%10", "hard_positions": "i odd", "n_eval_hard": 27, "n_eval_easy": 28, "hard_frac": 27 / 55},
        "hard3_60": {"hard_rule": "(x[i-3]+x[i-5]+x[i-7])%10", "hard_positions": "i%5 in {0,1,2}", "n_eval_hard": 33, "n_eval_easy": 22, "hard_frac": 33 / 55},
    }[task]


def evaluate_full(model, X, types, device):
    L = model.L
    logits = full_layer_logits(model, X, 100, device)
    st, at, et, ht, conft, okt = layer_stats(logits, X, types, TRAIN_T, [PRIMARY])
    full_acc = float(at[L - 1].mean()); full_hard = float(ht[L - 1].mean()); full_easy = float(et[L - 1].mean())
    l0_hard = float(ht[0].mean()); l0_all = float(at[0].mean())
    converged = bool(full_acc >= 0.95 and full_hard >= 0.90)
    gradient = bool(l0_hard < full_hard - 0.01)
    return {"full_acc": full_acc, "full_easy": full_easy, "full_hard": full_hard,
            "layer0_hard": l0_hard, "layer0_all": l0_all,
            "layer0_vs_full_hard_pp": float((full_hard - l0_hard) * 100.0),
            "layer_all": [float(x.mean()) for x in at], "layer_easy": [float(x.mean()) for x in et],
            "layer_hard": [float(x.mean()) for x in ht],
            "converged": converged, "depth_gradient": gradient,
            "success": bool(converged and gradient)}, logits, st, at, et, ht, conft, okt


def train_candidate(args, task, device, out, save):
    seed = int(args.seed)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    Xtr, _ = gen_task(args.n_train, T=TRAIN_T, task=task, seed=101, device=str(device))
    Xte, types_test = gen_task(args.n_test, T=TRAIN_T, task=task, seed=202, device=str(device))
    model = EarlyExitLM(vocab=10, d=256, n_layers=10, n_heads=8, d_ff=1024, max_len=TRAIN_T + 2).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    N = Xtr.shape[0]; bs = args.bs
    g = torch.Generator(device=str(device)); g.manual_seed(seed * 313 + 7)
    steps = int(args.steps)
    t0 = time.time(); losses = []
    print(f"\n===== harder2 candidate {task}: {steps} steps, n_params={n_params:,}, 74.5%-free mid-hard =====", flush=True)
    for step in range(1, steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            p = (step - args.warmup) / max(1, steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (bs,), generator=g, device=device)
        x = Xtr[bi]
        logits, _ = model.forward_full(x[:, :-1])
        tgt = x[:, 1:]
        ce_final = F.cross_entropy(logits[-1].reshape(-1, 10), tgt.reshape(-1))
        ce_exits = mean_exit_ce(logits[:-1], tgt)
        loss = ce_final + args.aux_w * ce_exits
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 100 == 0 or step == 1:
            print(f"[harder2 {task}] step {step}/{steps} loss {np.mean(losses[-50:]):.4f} lr {lr:.2e} elapsed {time.time()-t0:.1f}s max_alloc {torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0:.0f}MiB", flush=True)
    train_s = time.time() - t0
    model.eval()
    ev, logits, st, at, et, ht, conft, okt = evaluate_full(model, Xte, types_test, device)
    ckpt_path = os.path.join(HERE, f"exit_seqlvl_harder2_s{seed}_{task}.pt")
    torch.save({"state_dict": model.state_dict(),
                "config": {"d": 256, "L": 10, "n_heads": 8, "d_ff": 1024, "T": TRAIN_T, "vocab": 10,
                           "hard": True, "task": task, "hard_rule": task_desc(task)["hard_rule"]},
                "seed": 0, "task": task, "steps": steps, "train_seconds_shared": train_s,
                "n_params": n_params, "eval_at_save": ev}, ckpt_path)
    rec = {"task": task, "desc": task_desc(task), "seed": 0, "steps": steps, "n_params": n_params,
           "train_seconds_shared": train_s, "final_loss_mean_last50": float(np.mean(losses[-50:])),
           "checkpoint": ckpt_path, "eval": ev,
           "success": ev["success"], "converged": ev["converged"], "depth_gradient": ev["depth_gradient"]}
    out.setdefault("harder2", {}).setdefault("candidates_by_seed", {}).setdefault(f"s{seed}", {})[task] = rec
    if seed == 0:
        out["harder2"].setdefault("candidates", {})[task] = rec
    save()
    print(f"[harder2 {task}] DONE train {train_s:.1f}s loss {rec['final_loss_mean_last50']:.4f} | full {ev['full_acc']:.5f} easy {ev['full_easy']:.4f} hard {ev['full_hard']:.4f} | layer0 hard {ev['layer0_hard']:.4f} (all {ev['layer0_all']:.4f}) | depth_gap {ev['layer0_vs_full_hard_pp']:.3f}pp | converged={ev['converged']} gradient={ev['depth_gradient']} SUCCESS={ev['success']}", flush=True)
    print("   layer_hard: " + " ".join(f"{x:.3f}" for x in ev["layer_hard"]), flush=True)
    del model, logits; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def run_train(args, device, out, save):
    seed = int(args.seed)
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]
    selected = None
    t_start = time.time()
    for task in tasks:
        if args.max_gpu_seconds > 0 and (time.time() - t_start) > args.max_gpu_seconds:
            print(f"[harder2] time box reached ({args.max_gpu_seconds}s); skipping remaining candidates", flush=True)
            break
        if (time.time() - t_start) > args.max_wall_seconds:
            print(f"[harder2] wall box reached; skipping remaining candidates", flush=True)
            break
        rec = train_candidate(args, task, device, out, save)
        if rec["success"]:
            selected = task
            print(f"[harder2] SUCCESS candidate = {task}; stopping candidate search", flush=True)
            break
    out["harder2"]["selected"] = selected
    out["harder2"]["candidate_order"] = tasks
    out["harder2"]["train_elapsed_seconds"] = round(time.time() - t_start, 1)
    if selected is None:
        # classify why all failed
        cs = out["harder2"].get("candidates_by_seed", {}).get(f"s{seed}", {})
        any_conv = any(c["converged"] for c in cs.values())
        any_grad = any((not c["converged"]) is False and c["depth_gradient"] for c in cs.values())
        verdict = ("no_candidate_succeeded: " + ("some converged but layer0>=full-1pp (no depth gradient); " if any_conv else "none converged; ") + "stop per prereg, no tuning")
    else:
        verdict = f"success_candidate={selected} (converged & layer0_hard<full_hard-1pp); proceed to 5-06 evaluation"
    out["harder2"].setdefault("verdict_by_seed", {})[f"s{seed}"] = verdict
    out["harder2"].setdefault("selected_by_seed", {})[f"s{seed}"] = selected
    out["harder2"].setdefault("candidate_order_by_seed", {})[f"s{seed}"] = tasks
    out["harder2"].setdefault("train_elapsed_by_seed", {})[f"s{seed}"] = round(time.time() - t_start, 1)
    if seed == 0:
        out["harder2"]["verdict"] = verdict
        out["harder2"]["selected"] = selected
        out["harder2"]["candidate_order"] = tasks
        out["harder2"]["train_elapsed_seconds"] = round(time.time() - t_start, 1)
    save()
    print(f"[harder2 s{seed}] selected={selected} verdict={verdict}", flush=True)
    return selected


def run_eval(args, task, device, out, save):
    seed = int(args.seed)
    ckpt = os.path.join(HERE, f"exit_seqlvl_harder2_s{seed}_{task}.pt")
    if args.ckpt:
        ckpt = args.ckpt
    print(f"\n===== harder2 MAIN EVAL task={task}: {ckpt} =====", flush=True)
    model, meta = load_scaled(ckpt, device)
    L = model.L; T = TRAIN_T
    Xval, types_val = gen_task(args.n_val, T=T, task=task, seed=303, device=str(device))
    Xtest, types_test = gen_task(args.n_test, T=T, task=task, seed=202, device=str(device))
    logits_val = full_layer_logits(model, Xval, 100, device)
    logits_test = full_layer_logits(model, Xtest, 100, device)
    sv, av, ev, hv, confv, okv = layer_stats(logits_val, Xval, types_val, T, [PRIMARY])
    st, at, et, ht, conft, okt = layer_stats(logits_test, Xtest, types_test, T, [PRIMARY])
    pe = torch.arange(8, T - 1); te = types_test[pe.numpy()]
    N = Xtest.shape[0]; ar = np.arange(N); gold = Xtest[:, 1:][:, pe].cpu()
    full_acc = float(at[L - 1].mean()); full_hard = float(ht[L - 1].mean()); full_easy = float(et[L - 1].mean())
    l0_hard = float(ht[0].mean()); l0_all = float(at[0].mean())
    layer_acc = {"all": [float(x.mean()) for x in at], "easy": [float(x.mean()) for x in et], "hard": [float(x.mean()) for x in ht]}
    converged = bool(full_acc >= args.conv_acc and full_hard >= args.conv_hard)
    gradient = bool(l0_hard < full_hard - 0.01)
    full_ece_raw = ece_from_pe_logits(logits_test[L - 1][:, pe, :], gold, 1.0)
    # val tau* for mean_conf
    taus, avgLs, accs = sweep_thresholds(sv[PRIMARY], av, L)
    sel = pick_from_sweep(taus, avgLs, accs, float(av[L - 1].mean()), args.tol_pp / 100.0)
    tau = float(sel["tau"])
    ex = apply_tau(st[PRIMARY], tau, L).astype(int)
    seq_m = seq_metrics_arrays(at, et, ht, ex, L, full_acc)
    seq_acc_by_seq = at[ex, ar]
    seq_ok_by_seq = okt[ex, ar]  # [N,P]
    ece_raw = ece_from_arrays(conft, okt, ex)
    lg_sel, gold_sel, ok_sel = gather_exit_logits(logits_test, ex, Xtest, types_test, T)
    ex_val = apply_tau(sv[PRIMARY], tau, L).astype(int)
    lg_val_sel, gold_val_sel, ok_val_sel = gather_exit_logits(logits_val, ex_val, Xval, types_val, T)
    tr = temperature_report(lg_val_sel, gold_val_sel, ok_val_sel, lg_sel, gold_sel, ok_sel, args.n_bins)
    # online verify
    lg_on, ex_on = run_seqlvl_split(model, Xtest, tau, PRIMARY, chunk=100)
    same = ex_on.numpy() == ex
    lg_off = logits_test[torch.tensor(ex, dtype=torch.long), torch.arange(N)][:, pe, :]
    diff = float((lg_on[:, pe, :] - lg_off).abs().max())
    ok_on = lg_on[:, pe, :].argmax(-1) == gold
    online_m = {"acc": float(ok_on.float().mean()), "easy": float(ok_on[:, te == 0].float().mean()),
                "hard": float(ok_on[:, te == 1].float().mean()), "avgL": float((ex_on.float() + 1.0).mean()),
                "exit_counts": np.bincount(ex_on.numpy(), minlength=L).astype(int).tolist()}
    # token active_v2
    lg_tok, ex_tok = run_active_v2(model, Xtest, 0.5, chunk=256)
    token = token_metrics(lg_tok, ex_tok, Xtest, types_test, T, L)
    token_ev = {k: token[k] for k in ("acc", "easy", "hard", "avg_layers_eval", "avg_layers_all", "frac_exit_before_last")}
    token_ev["loss_pp"] = float((full_acc - token["acc"]) * 100.0)
    token_ev["hard_diff_pp"] = float((full_hard - token["hard"]) * 100.0)
    # FLOPs B=64
    from torch.utils.flop_counter import FlopCounterMode
    nf = min(args.flops_batch, N); Xf = Xtest[:nf, :-1].contiguous()
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            forward_full_fast(model, Xf)
        f_full = float(fc.get_total_flops())
        with FlopCounterMode(display=False) as fc:
            forward_active_v2(model, Xf, 0.5)
        f_tok = float(fc.get_total_flops())
        with FlopCounterMode(display=False) as fc:
            forward_seqlvl(model, Xf, tau, PRIMARY)
        f_seq = float(fc.get_total_flops())
    flops = {"batch": int(nf), "full_mflops_per_seq": f_full / nf / 1e6,
             "token_active_v2_mflops_per_seq": f_tok / nf / 1e6,
             "seqlvl_mflops_per_seq": f_seq / nf / 1e6,
             "seqlvl_vs_full_ratio": f_seq / f_full, "token_vs_full_ratio": f_tok / f_full,
             "seqlvl_saved_pct": (1.0 - f_seq / f_full) * 100.0}
    # high-hard stratification (pre-registered: top25%/top50% by k0_hard)
    hard_m = te == 1
    k0_hard = (~okt[0][:, hard_m]).sum(-1).astype(int)
    l0_mean_conf = conft[0].mean(-1)
    order = np.lexsort((ar, l0_mean_conf, -k0_hard))
    masks = {"all": np.ones(N, bool), "high_hard_top25": np.zeros(N, bool),
             "high_hard_top50": np.zeros(N, bool), "rest_75": np.ones(N, bool), "rest_50": np.ones(N, bool)}
    masks["high_hard_top25"][order[:N // 4]] = True
    masks["high_hard_top50"][order[:N // 2]] = True
    masks["rest_75"] = ~masks["high_hard_top25"]; masks["rest_50"] = ~masks["high_hard_top50"]
    strata = {}
    for name, m in masks.items():
        n = int(m.sum())
        if n == 0:
            continue
        strata[name] = {
            "n": n, "k0_hard_mean": float(k0_hard[m].mean()), "k0_hard_max": int(k0_hard[m].max()),
            "layer0_hard": float(okt[0][m][:, hard_m].mean()), "layer0_all": float(okt[0][m].mean()),
            "full_acc": float(at[L - 1][m].mean()),
            "full_hard": float(ht[L - 1][m].mean()),
            "seq_acc": float(seq_acc_by_seq[m].mean()),
            "seq_hard": float(ht[ex[m], ar[m]].mean()),
            "seq_loss_pp": float((at[L - 1][m].mean() - seq_acc_by_seq[m].mean()) * 100.0),
            "seq_avgL": float((ex[m] + 1.0).mean()),
            "exit_counts": np.bincount(ex[m], minlength=L).astype(int).tolist(),
            "seq_easy": float(et[ex[m], ar[m]].mean()),
            "token_active_avgL_eval": float(token["per_seq_mean_eval"][m].mean()),
        }
    # OOD secondary (fixed tau, val-T)
    ood = {}
    if args.ood:
        temp_val = float(tr["temperature"])
        for tseed in [int(x) for x in args.ood_seeds.split(",")]:
            Xo, to = gen_task(args.n_test, T=T, task=task, seed=tseed, device=str(device))
            lo = full_layer_logits(model, Xo, 100, device)
            so, ao, eo, ho, co, oo = layer_stats(lo, Xo, to, T, [PRIMARY])
            fo = float(ao[L - 1].mean()); fho = float(ho[L - 1].mean())
            lgo, exo = run_seqlvl_split(model, Xo, tau, PRIMARY, chunk=100)
            peo = torch.arange(8, T - 1); go = Xo[:, 1:][:, peo].cpu(); teo = to[peo.numpy()]
            oko = lgo[:, peo, :].argmax(-1) == go
            so_m = {"acc": float(oko.float().mean()), "easy": float(oko[:, teo == 0].float().mean()),
                    "hard": float(oko[:, teo == 1].float().mean()),
                    "avgL": float((exo.float() + 1.0).mean()),
                    "exit_counts": np.bincount(exo.numpy(), minlength=L).astype(int).tolist(),
                    "loss_pp": float((fo - float(oko.float().mean())) * 100.0)}
            exo_off = apply_tau(so[PRIMARY], tau, L).astype(int)
            so_m["exit_match_frac"] = float((exo.numpy() == exo_off).mean())
            er = ece_from_pe_logits(lgo[:, peo, :], go, 1.0)
            et_sc = ece_from_pe_logits(lgo[:, peo, :], go, temp_val)
            ood[str(tseed)] = {"full_acc": fo, "full_hard": fho, "seq": so_m, "seq_ece_raw": er["ece"],
                               "seq_ece_valT": et_sc["ece"], "full_ece_raw": ece_from_pe_logits(lo[L - 1][:, peo, :], go, 1.0)["ece"]}
            print(f"[harder2-eval {task}] OOD {tseed}: full {fo:.5f} hard {fho:.4f} | seq {so_m['acc']:.5f} loss {so_m['loss_pp']:+.3f}pp avgL {so_m['avgL']:.3f} exit {so_m['exit_counts'][:6]} | ECE {er['ece']:.5f}/{et_sc['ece']:.5f}", flush=True)
            del lo, lgo; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    rec = {"task": task, "desc": task_desc(task), "seed": seed, "ckpt": ckpt, "meta": meta,
           "converged": converged, "depth_gradient": gradient,
           "success": bool(converged and gradient),
           "full": {"acc": full_acc, "easy": full_easy, "hard": full_hard},
           "layer0_hard": l0_hard, "layer0_all": l0_all,
           "layer0_vs_full_hard_pp": float((full_hard - l0_hard) * 100.0),
           "layer_acc": layer_acc, "full_ece_raw": full_ece_raw,
           "val_selection": sel, "tau_star": tau, "test_seq": seq_m,
           "ece_raw": ece_raw, "ece_temp": tr,
           "token_active_v2": token_ev, "flops": flops,
           "online_check": {"exit_layer_match_frac": float(same.mean()), "exit_mismatch": int((~same).sum()),
                            "logits_max_abs_diff_vs_offline": diff, "online_metrics": online_m,
                            "acc_online_vs_offline_diff": abs(online_m["acc"] - seq_m["acc"])},
           "high_hard_strata": strata, "ood": ood,
           "note": "single seed0 pilot; shared GPU; FLOPs deterministic; no wall-clock measured."}
    if not converged:
        verdict = "not_converged (full<.95 or hard<.90; prereg stop/no tuning)"
    elif not gradient:
        verdict = "converged_but_no_depth_gradient (layer0_hard >= full_hard-1pp; not a layer0-insufficient task)"
    elif seq_m["quality_loss_pp"] <= args.tol_pp and seq_m["avgL"] < L - 1e-9 and f_seq < f_full:
        verdict = f"SUCCESS: converged+gradient; 5-06 holds (seq loss {seq_m['quality_loss_pp']:+.3f}pp<=.5; avgL {seq_m['avgL']:.3f}<10; FLOPs ratio {flops['seqlvl_vs_full_ratio']:.3f}); single seed0 pilot"
    else:
        verdict = "converged+gradient but 5-06 limited (quality loss >.5pp or avgL~10 or no FLOPs saving)"
    rec["verdict"] = verdict
    out["harder2"].setdefault("evals", {})[f"s{seed}"] = rec
    if seed == 0:
        out["harder2"]["eval"] = rec
        out["harder2"]["eval_task"] = task
    save()
    print(f"[harder2-eval {task}] full {full_acc:.5f} (easy {full_easy:.4f} hard {full_hard:.4f}) l0 hard {l0_hard:.4f} (gap {rec['layer0_vs_full_hard_pp']:.3f}pp) converged={converged} gradient={gradient}", flush=True)
    print(f"[harder2-eval {task}] seq tau {tau:.5f} acc {seq_m['acc']:.5f} loss {seq_m['quality_loss_pp']:+.3f}pp avgL {seq_m['avgL']:.3f} exit {seq_m['exit_counts']} | token acc {token['acc']:.5f} hard {token['hard']:.4f} avgL {token['avg_layers_eval']:.3f} loss {token_ev['loss_pp']:+.2f}pp | FLOPs seq/full {flops['seqlvl_vs_full_ratio']:.3f} tok/full {flops['token_vs_full_ratio']:.3f} | ECE {ece_raw['ece']:.5f}->{tr['ece_test_scaled']:.5f} | online match {same.mean():.4f} diff {diff:.2e} | VERDICT: {verdict}", flush=True)
    for l in range(L):
        print(f"   layer {l}: all {layer_acc['all'][l]:.4f} easy {layer_acc['easy'][l]:.4f} hard {layer_acc['hard'][l]:.4f}", flush=True)
    for name in ("all", "high_hard_top25", "rest_75", "high_hard_top50", "rest_50"):
        s = strata.get(name)
        if s:
            print(f"   strata {name}: n={s['n']} k0={s['k0_hard_mean']:.1f} l0hard={s['layer0_hard']:.3f} full={s['full_acc']:.5f} seq={s['seq_acc']:.5f} loss={s['seq_loss_pp']:+.3f}pp avgL={s['seq_avgL']:.3f} exit={s['exit_counts'][:5]} tokenAvgL={s['token_active_avgL_eval']:.3f}", flush=True)
    del model, logits_val, logits_test, confv, conft, okv, okt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default="hard2_60,hard3_50,hard3_60")
    ap.add_argument("--task", default=None, help="eval task override (default: selected from train record)")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--aux_w", type=float, default=0.5)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--conv_acc", type=float, default=0.95)
    ap.add_argument("--conv_hard", type=float, default=0.90)
    ap.add_argument("--tol_pp", type=float, default=0.5)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--flops_batch", type=int, default=64)
    ap.add_argument("--ood", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ood_seeds", default="999,777")
    ap.add_argument("--max_gpu_seconds", type=float, default=1500.0)
    ap.add_argument("--max_wall_seconds", type=float, default=1500.0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_seqlvl_harder2.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    out = None
    if os.path.exists(args.out):
        try:
            out = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            out = None
    if out is None:
        out = {"meta": {"script": os.path.basename(__file__), "started": now_iso(), "argv": sys.argv,
                        "torch": torch.__version__, "device": str(device),
                        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                        "prereg": "early_exit_seqlvl_harder2_prereg.md (2026-12-23 10:58, before run)"},
               "prereg": {"candidates": TASKS, "order": ["hard2_60", "hard3_50", "hard3_60"],
                          "converged": "full>=.95 & hard>=.90", "depth_gradient": "layer0_hard < full_hard - 1.0pp",
                          "success": "converged & depth_gradient; first success stops candidate search",
                          "eval": "5-06 same protocol: val seed303 tau* mean_conf; test seed202 n=2000; FLOPs B=64; ECE raw+valT; token active_v2@.5; high-hard = top25%/50% by k0_hard; OOD 999/777 secondary; no wall-clock"}}
    else:
        out.setdefault("meta", {})["resumed"] = now_iso()
    out.setdefault("harder2", {})
    # migrate original seed-0 layout into per-seed maps (idempotent)
    h = out["harder2"]
    if "eval" in h and "evals" not in h:
        h["evals"] = {"s0": h["eval"]}
    if "candidates" in h and "candidates_by_seed" not in h:
        h["candidates_by_seed"] = {"s0": h["candidates"]}
    if "selected" in h and "selected_by_seed" not in h:
        h["selected_by_seed"] = {"s0": h["selected"]}
    if "verdict" in h and "verdict_by_seed" not in h:
        h["verdict_by_seed"] = {"s0": h["verdict"]}

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    if device.type == "cuda":
        print(f"[harder2] device={torch.cuda.get_device_name(0)} alloc_before={torch.cuda.memory_allocated()/2**20:.0f}MiB", flush=True)
    selected = out["harder2"].get("selected_by_seed", {}).get(f"s{args.seed}")
    if args.stage in ("train", "all"):
        selected = run_train(args, device, out, save)
    if args.stage in ("eval", "all"):
        task = args.task or selected or out["harder2"].get("selected_by_seed", {}).get(f"s{args.seed}")
        if task is None:
            print("[harder2] no successful candidate; skipping main eval per prereg", flush=True)
        else:
            run_eval(args, task, device, out, save)
    out["meta"]["finished"] = now_iso()
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""5-06 key open question: longer training (seed 0, 7.94M, harder 4-term/74.5%-hard task,
total cosine 12000 steps, checkpoints 8000/10000/12000, early stop at first converged).

Pre-registered in early_exit_seqlvl_hard_long_prereg.md (2026-12-23 08:30, before GPU run).
Only training budget/schedule changes vs the 1600-step harder pilot; task/model/optimizer
hyperparameters are identical. Stages:
  train : fresh seed-0 training (12000-step cosine, same recipe); evaluate full test acc at
          steps 8000/10000/12000; stop at first converged (full>=.95 & hard>=.90) else at 12000.
  eval  : quality/ECE/FLOPs on the selected checkpoint (hard val seed303/test seed202; val tau*);
          optional OOD test seeds 999/777 (secondary); FLOPs B=64.
  bench : exclusive-GPU wall-clock B=1/32/128 (eager full/active_v2/seqlvl + optional compiled);
          only run in an exclusive slot; shared timings are not used.
  all   : train + eval (bench only if --bench).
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
from early_exit_more_common import now_iso, sync, bench_variants, compare_logits, eval_metrics_from_logits, active_metrics_from_outputs
from early_exit_seqlvl import (
    load_scaled, full_layer_logits, apply_tau, sweep_thresholds, pick_from_sweep,
    exit_metrics, forward_seqlvl, temperature_report,
)
from early_exit_seqlvl_more import (
    gen_hard_lm, layer_stats, run_seqlvl_split, run_active_v2, token_metrics,
    ece_from_arrays, ece_from_pe_logits, gather_exit_logits, seq_metrics_arrays, PRIMARY,
)

TRAIN_T = 64


# ---------------------------------------------------------------- train
def quick_full_eval(model, X, types):
    L = model.L
    logits_all = full_layer_logits(model, X, 100, next(model.parameters()).device)
    st, at, et, ht, conft, okt = layer_stats(logits_all, X, types, TRAIN_T, [PRIMARY])
    return {"full_acc": float(at[L - 1].mean()), "easy": float(et[L - 1].mean()),
            "hard": float(ht[L - 1].mean())}


def train_long(args, device, out, save):
    seed = int(args.seed)
    total = int(args.steps_total)
    check_steps = [int(x) for x in args.check_steps.split(",")]
    ckpt_dir = args.ckpt_dir if os.path.isabs(args.ckpt_dir) else os.path.join(HERE, args.ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)
    resume_path = os.path.join(ckpt_dir, f"exit_seqlvl_hard_long_s{seed}_resume.pt")
    print(f"\n===== hard-long train seed {seed}: fresh cosine {total} steps; checkpoints {check_steps} =====", flush=True)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    Xtr, _ = gen_hard_lm(args.n_train, T=TRAIN_T, seed=101, device=str(device))
    Xte, types_test = gen_hard_lm(args.n_test, T=TRAIN_T, seed=202, device=str(device))
    model = EarlyExitLM(vocab=10, d=256, n_layers=10, n_heads=8, d_ff=1024, max_len=TRAIN_T + 2).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    N = Xtr.shape[0]; bs = int(args.bs)
    g = torch.Generator(device=str(device)); g.manual_seed(seed * 313 + 7)
    start_step = 0; losses = []; t0 = time.time()
    if args.resume and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        g.set_state(ck["g_state"])
        torch.set_rng_state(ck["rng_torch"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        np.random.set_state(ck["rng_np"]); random.setstate(ck["rng_py"])
        losses = list(ck.get("losses", []))
        t0 = time.time() - float(ck.get("elapsed", 0.0))
        print(f"[hard-long-train] resumed from step {start_step} ({resume_path})", flush=True)
    model.train()
    ckpts = {}
    selected_step = None
    converged = False
    for step in range(start_step + 1, total + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            p = (step - args.warmup) / max(1, total - args.warmup)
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
        if step % args.log_every == 0 or step == 1:
            print(f"[hard-long s{seed}] step {step}/{total} loss {np.mean(losses[-50:]):.4f} lr {lr:.2e} elapsed {time.time()-t0:.1f}s max_alloc {torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0:.0f}MiB", flush=True)
        if step % args.resume_every == 0 and step < total:
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "g_state": g.get_state(), "rng_torch": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                        "rng_np": np.random.get_state(), "rng_py": random.getstate(),
                        "losses": losses[-200:], "elapsed": time.time() - t0}, resume_path)
        if step in check_steps:
            model.eval()
            q = quick_full_eval(model, Xte, types_test)
            conv = bool(q["full_acc"] >= args.conv_acc and q["hard"] >= args.conv_hard)
            ckpt_path = os.path.join(ckpt_dir, f"exit_seqlvl_hard_long_s{seed}_step{step}.pt")
            torch.save({"state_dict": model.state_dict(),
                        "config": {"d": 256, "L": 10, "n_heads": 8, "d_ff": 1024, "T": TRAIN_T, "vocab": 10,
                                   "hard": True, "hard_rule": "i%4==0 easy (x[i]+1); else (x[i-1]+x[i-3]+x[i-5]+x[i-7])%10"},
                        "seed": seed, "task": "harder_4term_75pct", "step": step, "steps_total": total,
                        "train_seconds_shared": time.time() - t0, "n_params": n_params,
                        "full_test_check": q}, ckpt_path)
            ck = {"step": step, "full_acc": q["full_acc"], "easy": q["easy"], "hard": q["hard"],
                  "converged": conv, "checkpoint": ckpt_path, "loss_mean_last50": float(np.mean(losses[-50:]))}
            ckpts[str(step)] = ck
            out.setdefault("hard_long", {}).setdefault("train", {}).setdefault(f"s{seed}", {})
            out["hard_long"]["train"][f"s{seed}"].update({"checkpoints": ckpts, "progress": out["hard_long"]["train"][f"s{seed}"].get("progress", [])})
            save()
            print(f"[hard-long s{seed}] CHECK step {step}: full {q['full_acc']:.5f} easy {q['easy']:.4f} hard {q['hard']:.4f} -> converged={conv} | saved {ckpt_path}", flush=True)
            model.train()
            if conv and selected_step is None:
                selected_step = step; converged = True; break
    train_s = time.time() - t0
    if selected_step is None:
        selected_step = total
        converged = bool(ckpts.get(str(total), {}).get("converged", False))
    selected_ckpt = ckpts[str(selected_step)]["checkpoint"]
    tr = {"seed": seed, "task": "harder_4term_75pct", "params": n_params, "steps_total": total,
          "steps_completed": int(sorted(int(x) for x in ckpts.keys())[-1]) if ckpts else 0,
          "check_steps": check_steps, "checkpoints": ckpts,
          "selected_step": selected_step, "selected_ckpt": selected_ckpt, "converged": converged,
          "converged_at_step": selected_step if converged else None,
          "train_seconds_shared": train_s, "final_loss_mean_last50": float(np.mean(losses[-50:])),
          "loss_at_steps": {str(k): ckpts[k]["loss_mean_last50"] for k in ckpts},
          "recipe": {"lr": args.lr, "lr_min": args.lr_min, "warmup": args.warmup, "wd": args.wd,
                     "bs": args.bs, "aux_w": args.aux_w, "n_train": args.n_train},
          "note": "shared GPU unless noted; train seconds only wall reference, not a timing result; fresh 12000-step cosine (same recipe as 1600-step harder pilot), early stop at first converged checkpoint per prereg."}
    out.setdefault("hard_long", {})["train"][f"s{seed}"] = tr
    save()
    print(f"[hard-long-train s{seed}] DONE selected_step={selected_step} converged={converged} train_seconds={train_s:.1f}s selected_ckpt={selected_ckpt}", flush=True)
    if converged:
        try:
            os.remove(resume_path)
        except Exception:
            pass
    return tr


# ---------------------------------------------------------------- eval
def eval_long(args, device, out, save):
    seed = int(args.seed)
    tr = out.get("hard_long", {}).get("train", {}).get(f"s{seed}")
    if args.ckpt:
        ckpt_path = args.ckpt if os.path.isabs(args.ckpt) else os.path.join(HERE, args.ckpt)
    elif tr is not None:
        ckpt_path = tr["selected_ckpt"]
    else:
        raise RuntimeError("no checkpoint specified and no train record")
    print(f"\n===== hard-long eval seed {seed}: {ckpt_path} =====", flush=True)
    model, meta = load_scaled(ckpt_path, device)
    L = model.L; T = TRAIN_T
    Xval, types_val = gen_hard_lm(args.n_val, T=T, seed=303, device=str(device))
    Xtest, types_test = gen_hard_lm(args.n_test, T=T, seed=202, device=str(device))
    logits_val = full_layer_logits(model, Xval, 100, device)
    logits_test = full_layer_logits(model, Xtest, 100, device)
    sv, av, ev, hv, confv, okv = layer_stats(logits_val, Xval, types_val, T, [PRIMARY])
    st, at, et, ht, conft, okt = layer_stats(logits_test, Xtest, types_test, T, [PRIMARY])
    pe = torch.arange(8, T - 1); te = types_test[pe.numpy()]
    N = Xtest.shape[0]; ar = np.arange(N); gold = Xtest[:, 1:][:, pe].cpu()
    full_acc = float(at[L - 1].mean()); full_hard = float(ht[L - 1].mean()); full_easy = float(et[L - 1].mean())
    layer_acc = {"all": [float(x.mean()) for x in at], "easy": [float(x.mean()) for x in et], "hard": [float(x.mean()) for x in ht]}
    layer0_hard = float(ht[0].mean())
    converged = bool(full_acc >= args.conv_acc and full_hard >= args.conv_hard)
    # full ECE raw
    ece_full_raw = ece_from_pe_logits(logits_test[L - 1][:, pe, :], gold, 1.0)
    # seq threshold on val
    taus, avgLs, accs = sweep_thresholds(sv[PRIMARY], av, L)
    sel = pick_from_sweep(taus, avgLs, accs, float(av[L - 1].mean()), args.tol_pp / 100.0)
    tau = float(sel["tau"])
    ex = apply_tau(st[PRIMARY], tau, L).astype(int)
    seq_m = seq_metrics_arrays(at, et, ht, ex, L, full_acc)
    ece_raw = ece_from_arrays(conft, okt, ex)
    lg_sel, gold_sel, ok_sel = gather_exit_logits(logits_test, ex, Xtest, types_test, T)
    ex_val = apply_tau(sv[PRIMARY], tau, L).astype(int)
    lg_val_sel, gold_val_sel, ok_val_sel = gather_exit_logits(logits_val, ex_val, Xval, types_val, T)
    tr_ece = temperature_report(lg_val_sel, gold_val_sel, ok_val_sel, lg_sel, gold_sel, ok_sel, args.n_bins)
    # online verify
    lg_on, ex_on = run_seqlvl_split(model, Xtest, tau, PRIMARY, chunk=100)
    same = ex_on.numpy() == ex
    lg_off = logits_test[torch.tensor(ex, dtype=torch.long), torch.arange(N)][:, pe, :]
    diff = float((lg_on[:, pe, :] - lg_off).abs().max())
    ok_on = lg_on[:, pe, :].argmax(-1) == gold
    online_m = {"acc": float(ok_on.float().mean()), "easy": float(ok_on[:, te == 0].float().mean()),
                "hard": float(ok_on[:, te == 1].float().mean()),
                "avgL": float((ex_on.float() + 1.0).mean()),
                "exit_counts": np.bincount(ex_on.numpy(), minlength=L).astype(int).tolist()}
    # token active_v2@0.5
    lg_tok, ex_tok = run_active_v2(model, Xtest, 0.5, chunk=256)
    token = token_metrics(lg_tok, ex_tok, Xtest, types_test, T, L)
    token_ev = {k: token[k] for k in ("acc", "easy", "hard", "avg_layers_eval", "avg_layers_all", "frac_exit_before_last")}
    token_ev["loss_pp"] = float((full_acc - token["acc"]) * 100.0)
    token_ev["hard_diff_pp"] = float((full_hard - token["hard"]) * 100.0)
    # FLOPs B=64
    from torch.utils.flop_counter import FlopCounterMode
    nf = min(args.flops_batch, N)
    Xf = Xtest[:nf, :-1].contiguous()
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
    # OOD secondary
    ood = {}
    if args.ood:
        temp_val = float(tr_ece["temperature"])
        for tseed in [int(x) for x in args.ood_seeds.split(",")]:
            Xo, to = gen_hard_lm(args.n_test, T=T, seed=tseed, device=str(device))
            lo = full_layer_logits(model, Xo, 100, device)
            so, ao, eo, ho, co, oo = layer_stats(lo, Xo, to, T, [PRIMARY])
            fo = float(ao[L - 1].mean()); hoa = float(ho[L - 1].mean())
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
            ood[str(tseed)] = {"full_acc": fo, "full_hard": hoa, "seq": so_m, "seq_ece_raw": er["ece"],
                               "seq_ece_valT": et_sc["ece"], "full_ece_raw": ece_from_pe_logits(lo[L - 1][:, peo, :], go, 1.0)["ece"]}
            print(f"[hard-long-eval s{seed}] OOD {tseed}: full {fo:.5f} hard {hoa:.4f} seq {so_m['acc']:.5f} loss {so_m['loss_pp']:+.3f}pp avgL {so_m['avgL']:.3f} exit {so_m['exit_counts'][:6]} ECE {er['ece']:.5f}/{et_sc['ece']:.5f}", flush=True)
            del lo, lgo; gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    rec = {"seed": seed, "ckpt": ckpt_path, "meta": meta, "converged": converged,
           "convergence_rule": {"full_acc_min": args.conv_acc, "hard_acc_min": args.conv_hard},
           "full": {"acc": full_acc, "easy": full_easy, "hard": full_hard},
           "full_ece_raw": ece_full_raw, "layer0_hard_acc": layer0_hard,
           "layer0_insufficient": bool(layer0_hard < 0.95), "layer_acc": layer_acc,
           "val_selection": sel, "tau_star": tau, "test_seq": seq_m,
           "ece_raw": ece_raw, "ece_temp": tr_ece,
           "token_active_v2": token_ev, "flops": flops,
           "online_check": {"exit_layer_match_frac": float(same.mean()), "exit_mismatch": int((~same).sum()),
                            "logits_max_abs_diff_vs_offline": diff, "online_metrics": online_m,
                            "acc_online_vs_offline_diff": abs(online_m["acc"] - seq_m["acc"])},
           "ood": ood, "task": "harder_4term_75pct", "note": "shared GPU; FLOPs deterministic; wall-clock only if separate exclusive bench run."}
    # verdict
    if not converged:
        verdict = "not_converged (full<.95 or hard<.90 at selected/final checkpoint; per prereg stop, no tuning; seq numbers exploratory only)"
    elif not rec["layer0_insufficient"]:
        verdict = "converged_but_layer0_sufficient (layer0_hard>=.95 after long training; task became easy for layer0; not a 'layer0-insufficient' test)"
    elif seq_m["quality_loss_pp"] <= args.tol_pp and seq_m["avgL"] < L - 1e-9 and f_seq < f_full:
        verdict = f"converged_and_5-06_extends (seq loss {seq_m['quality_loss_pp']:+.3f}pp<=.5; avgL {seq_m['avgL']:.3f}<10; FLOPs ratio {flops['seqlvl_vs_full_ratio']:.3f})"
    else:
        verdict = "converged_but_5-06_limited (quality loss >0.5pp or avgL~10 or no FLOPs saving)"
    rec["verdict"] = verdict
    out.setdefault("hard_long", {}).setdefault("eval", {})[f"s{seed}"] = rec
    save()
    print(f"[hard-long-eval s{seed}] full {full_acc:.5f} (easy {full_easy:.4f} hard {full_hard:.4f}) converged={converged} | layer0 hard {layer0_hard:.4f} | "
          f"seq tau {tau:.5f} acc {seq_m['acc']:.5f} loss {seq_m['quality_loss_pp']:+.3f}pp avgL {seq_m['avgL']:.3f} exit {seq_m['exit_counts']} | "
          f"token acc {token['acc']:.5f} hard {token['hard']:.4f} avgL {token['avg_layers_eval']:.3f} loss {token_ev['loss_pp']:+.2f}pp | "
          f"FLOPs seq/full {flops['seqlvl_vs_full_ratio']:.3f} tok/full {flops['token_vs_full_ratio']:.3f} | ECE {ece_raw['ece']:.5f}->{tr_ece['ece_test_scaled']:.5f} | "
          f"online match {same.mean():.4f} diff {diff:.2e} | VERDICT: {verdict}", flush=True)
    for l in range(L):
        print(f"   layer {l}: all {layer_acc['all'][l]:.4f} easy {layer_acc['easy'][l]:.4f} hard {layer_acc['hard'][l]:.4f}", flush=True)
    del model, logits_val, logits_test, confv, conft, okv, okt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


# ---------------------------------------------------------------- exclusive bench
def bench_long(args, device, out, save):
    seed = int(args.seed)
    ev = out.get("hard_long", {}).get("eval", {}).get(f"s{seed}")
    if ev is None:
        raise RuntimeError("run eval stage before bench")
    tau = float(ev["tau_star"]); ckpt_path = ev["ckpt"]
    model, meta = load_scaled(ckpt_path, device)
    Xtest, types_test = gen_hard_lm(args.n_test, T=TRAIN_T, seed=202, device=str(device))
    Xin = Xtest[:, :-1].contiguous(); N = Xtest.shape[0]
    r = {"seed": seed, "ckpt": ckpt_path, "tau": tau, "criterion": PRIMARY}
    fns = {"eager_full": lambda z: forward_full_fast(model, z),
           "eager_active_v2": lambda z: forward_active_v2(model, z, 0.5),
           "seqlvl": lambda z: forward_seqlvl(model, z, tau, PRIMARY)}
    kinds = {"eager_full": "full", "eager_active_v2": "token", "seqlvl": "seqlvl"}
    compile_info = {}
    if args.compile and N >= 128:
        warm = Xin[:128].contiguous(); ncb = min(256, (N // 128) * 128)
        def run_chunks(fn):
            lgs, exs = [], []
            with torch.no_grad():
                for i in range(0, ncb, 128):
                    o = fn(Xin[i:i + 128])
                    if isinstance(o, tuple):
                        lgs.append(o[0].float().cpu()); exs.append(o[1].cpu())
                    else:
                        lgs.append(o.float().cpu())
            return torch.cat(lgs, 0), (torch.cat(exs, 0) if exs and len(exs) == len(lgs) else None)
        ref_full, _ = run_chunks(fns["eager_full"])
        ref_act, ref_act_ex = run_chunks(fns["eager_active_v2"])
        ref_seq, ref_seq_ex = run_chunks(fns["seqlvl"])
        for name, kind, fn in [("compiled_full", "full", fns["eager_full"]),
                               ("compiled_active_v2", "token", fns["eager_active_v2"]),
                               ("compiled_seqlvl", "seqlvl", fns["seqlvl"])]:
            info = {"ok": False, "seconds": None, "error": None}
            t0 = time.time(); cf = None
            try:
                cf = torch.compile(fn, dynamic=True)
                with torch.no_grad():
                    for _ in range(2):
                        cf(warm)
                sync(); info["ok"] = True
            except Exception as e:
                info["error"] = repr(e)[:1200]
            info["seconds"] = round(time.time() - t0, 3)
            if cf is not None and info["ok"]:
                try:
                    lg, ex = run_chunks(cf)
                    if kind == "full":
                        cmp = compare_logits(ref_full, lg); m = eval_metrics_from_logits(lg, Xtest[:ncb], types_test, TRAIN_T)
                        rm = eval_metrics_from_logits(ref_full, Xtest[:ncb], types_test, TRAIN_T)
                        valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3 and cmp.get("argmax_match_frac", 0) >= 0.999 and abs(m["acc"] - rm["acc"]) <= 0.001)
                    elif kind == "token":
                        cmp = compare_logits(ref_act, lg); em = float((ex == ref_act_ex).float().mean())
                        m = active_metrics_from_outputs(lg, ex, Xtest[:ncb], types_test, TRAIN_T, model.L)
                        rm = active_metrics_from_outputs(ref_act, ref_act_ex, Xtest[:ncb], types_test, TRAIN_T, model.L)
                        valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3 and cmp.get("argmax_match_frac", 0) >= 0.999 and em >= 0.99 and abs(m["acc"] - rm["acc"]) <= 0.001)
                    else:
                        cmp = compare_logits(ref_seq, lg); em = float((ex == ref_seq_ex).float().mean())
                        m = eval_metrics_from_logits(lg, Xtest[:ncb], types_test, TRAIN_T)
                        rm = eval_metrics_from_logits(ref_seq, Xtest[:ncb], types_test, TRAIN_T)
                        valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3 and cmp.get("argmax_match_frac", 0) >= 0.999 and em >= 0.99 and abs(m["acc"] - rm["acc"]) <= 0.001)
                    info["correctness"] = {"vs": "eager", "logits": cmp, "exit_layer_match": (em if kind != "full" else None), "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                    if valid:
                        fns[name] = cf; kinds[name] = kind
                except Exception as e:
                    info["correctness"] = {"error": repr(e)[:1000], "valid": False}
            compile_info[name] = info
    r["compile"] = compile_info
    Bs = [int(x) for x in args.bench_batches.split(",")]
    r["B"] = {}
    for B in Bs:
        n_time = args.n_time if B >= 32 else args.n_time_small
        reps = args.reps if B >= 32 else args.reps_small
        b = bench_variants(fns, Xin, B, n_time=n_time, reps=reps, warmup=args.bench_warmup)
        ms = b["ms_per_seq"]
        full_names = [n for n in ms if kinds[n] == "full"]; seq_names = [n for n in ms if kinds[n] == "seqlvl"]; tok_names = [n for n in ms if kinds[n] == "token"]
        sp = {}
        if full_names:
            bf = min(full_names, key=lambda n: ms[n]); sp.update({"best_full_name": bf, "best_full_ms": ms[bf]})
            if seq_names:
                bs = min(seq_names, key=lambda n: ms[n]); sp.update({"best_seqlvl_name": bs, "best_seqlvl_ms": ms[bs], "seqlvl_speedup_vs_best_full": ms[bf] / ms[bs]})
            if tok_names:
                bt = min(tok_names, key=lambda n: ms[n]); sp.update({"best_token_name": bt, "best_token_ms": ms[bt], "token_speedup_vs_best_full": ms[bf] / ms[bt]})
            if "eager_full" in ms and "seqlvl" in ms:
                sp["eager_speedup_full_over_seqlvl"] = ms["eager_full"] / ms["seqlvl"]
        b["speedups"] = sp
        r["B"][f"B{B}"] = {"timing": b, "variants": {n: kinds[n] for n in ms}}
        print(f"[hard-long-bench s{seed}] B{B} " + " ".join(f"{k}={v:.4f}" for k, v in ms.items()) + (" | " + " ".join(f"{k}={v}" for k, v in sp.items()) if sp else ""), flush=True)
    out.setdefault("hard_long", {}).setdefault("bench", {})[f"s{seed}"] = r
    out["hard_long"].setdefault("bench_meta", {})["exclusive"] = bool(args.exclusive_slot)
    out["hard_long"]["bench_meta"]["time"] = now_iso()
    save()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval", "bench", "all"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps_total", type=int, default=12000)
    ap.add_argument("--check_steps", default="8000,10000,12000")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--aux_w", type=float, default=0.5)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--resume_every", type=int, default=2000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt_dir", default=HERE)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--conv_acc", type=float, default=0.95)
    ap.add_argument("--conv_hard", type=float, default=0.90)
    ap.add_argument("--tol_pp", type=float, default=0.5)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--ood", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ood_seeds", default="999,777")
    ap.add_argument("--flops_batch", type=int, default=64)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exclusive_slot", action="store_true")
    ap.add_argument("--bench_batches", default="1,32,128")
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--n_time_small", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps_small", type=int, default=1)
    ap.add_argument("--bench_warmup", type=int, default=2)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_seqlvl_hard_long.json"))
    args = ap.parse_args()
    args.ckpt_dir = args.ckpt_dir if os.path.isabs(args.ckpt_dir) else os.path.join(HERE, args.ckpt_dir)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    # load existing output (preserve analysis/other seeds)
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
                        "prereg": "early_exit_seqlvl_hard_long_prereg.md (2026-12-23 08:30, before run)",
                        "task": "harder_4term_75pct", "model": "EarlyExitLM 7,937,892 params T=64 L=10 d=256"},
               "config": {k: v for k, v in vars(args).items() if k != "out"},
               "prereg": {"total_steps": 12000, "check_steps": [8000, 10000, 12000],
                          "stopping": "stop at first checkpoint with full>=.95 & hard>=.90; else stop at 12000 (not_converged, no tuning)",
                          "schedule": "fresh cosine 1.5e-3->1e-4, warmup 100, 12000 horizon; same recipe as 1600-step harder pilot",
                          "eval_protocol": "5-06 same protocol; val seed303 selects tau*; test seed202 n=2000; OOD 999/777 secondary; FLOPs B=64; wall-clock only exclusive"}}
    else:
        out.setdefault("meta", {})["resumed"] = now_iso()
        out["meta"]["argv_last"] = sys.argv
    out.setdefault("hard_long", {})

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    if device.type == "cuda":
        print(f"[hard-long] device={torch.cuda.get_device_name(0)} alloc_before={torch.cuda.memory_allocated()/2**20:.0f}MiB", flush=True)
    if args.stage in ("train", "all"):
        train_long(args, device, out, save)
    if args.stage in ("eval", "all"):
        eval_long(args, device, out, save)
    if args.stage == "bench" or args.bench:
        bench_long(args, device, out, save)
    out.setdefault("meta", {})["finished"] = now_iso()
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

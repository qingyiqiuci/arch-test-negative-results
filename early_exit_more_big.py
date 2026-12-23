"""#5e E2: bigger early-exit LM scale study (d=512, L=10, d_ff=2048, n_heads=16,
T=64 -> 31.60M params, ~4x #5d FLOPs) on the same synthetic task/recipe as #5d.

Stages (run from arch_test/ with GPU available; outputs stay in arch_test/):
  train : seed 0 (+ seed 1 only if seed 0 is fast) 1600 steps, same recipe as #5d;
          a 10-step smoke timing gate aborts training if projected time > 15 min.
          Saves exit_big_s{seed}.pt (NEW files; existing exit_scaled_* untouched)
          and early_exit_more_big_train.json.
  bench : full / proj@.5 quality, FlopCounterMode FLOPs, eager full vs active_v2
          (and active base) wall-clock at B=1/32/128, plus default torch.compile
          variants when available; peak memory; correctness. Writes
          early_exit_more_big_bench.json. "auto" uses trained ckpts that exist;
          if none exist (e.g. training gate aborted) it uses random-init weights
          and labels weight_source="random_init" everywhere.
  all   : train then bench (default).

Nothing here is a new #5 try: it only tests whether more compute-dominant scale
reverses the #5d wall-clock negative. Single synthetic toy task; not an LLM.
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit import EarlyExitLM, gen_lm, mean_exit_ce
from early_exit_d import forward_full_fast, forward_active_batched
from early_exit_d_compile import forward_active_v2, quality_v2
from early_exit_more_common import (
    now_iso, sync, bench_variants, compare_logits,
    eval_metrics_from_logits, active_metrics_from_outputs,
)


def cfg_from_args(args):
    return {"vocab": 10, "T": args.T, "L": args.L, "d": args.d,
            "n_heads": args.n_heads, "d_ff": args.d_ff}


def build_model(cfg, device):
    return EarlyExitLM(vocab=cfg["vocab"], d=cfg["d"], n_layers=cfg["L"],
                       n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
                       max_len=cfg["T"] + 2).to(device)


def quality_status(full_acc):
    if full_acc >= 0.95:
        return "converged"
    if full_acc >= 0.90:
        return "partial"
    return "not_converged"


def ckpt_path_for(tag, seed):
    """Round-25 optional tag: '' keeps exit_big_s{seed}.pt; 'r25' -> exit_big_r25_s{seed}.pt."""
    tag = (tag or "").strip()
    return os.path.join(HERE, f"exit_big_{tag}_s{seed}.pt") if tag else os.path.join(HERE, f"exit_big_s{seed}.pt")


@torch.no_grad()
def evaluate_model(model, Xte, types, args, thresholds, device):
    """Per-layer full-depth acc + active_v2 proj metrics at each threshold (same eval positions as #5d)."""
    T = args.T
    L = model.L
    N = Xte.shape[0]
    Xin = Xte[:, :-1].contiguous()
    pe = torch.arange(8, T - 1)
    te = types[pe]
    gold = Xte[:, 1:][:, pe].cpu()
    eb = max(1, min(args.eval_bs, N))
    layer_ok = [torch.zeros(0, dtype=torch.bool) for _ in range(L)]
    for i in range(0, N, eb):
        lf, _ = model.forward_full(Xin[i:i + eb])
        lg = lf[:, :, pe, :].float().cpu()
        g = gold[i:i + eb]
        for l in range(L):
            layer_ok[l] = torch.cat([layer_ok[l], (lg[l].argmax(-1) == g).reshape(-1)], 0)
    layer_easy, layer_hard, layer_all = [], [], []
    for l in range(L):
        ok = layer_ok[l].view(-1, len(pe))
        layer_easy.append(float(ok[:, te == 0].float().mean()))
        layer_hard.append(float(ok[:, te == 1].float().mean()))
        layer_all.append(float(ok.float().mean()))
    full_ok = layer_ok[-1].view(-1, len(pe))
    res = {
        "full_acc": float(full_ok.float().mean()),
        "full_easy": float(full_ok[:, te == 0].float().mean()),
        "full_hard": float(full_ok[:, te == 1].float().mean()),
        "layer_easy": layer_easy, "layer_hard": layer_hard, "layer_all": layer_all,
        "thresholds": [],
    }
    for thr in thresholds:
        ok_l, ex_l = [], []
        for i in range(0, N, eb):
            lg, ex = forward_active_v2(model, Xin[i:i + eb], float(thr))
            ok_l.append(lg[:, pe, :].float().cpu().argmax(-1) == gold[i:i + eb])
            ex_l.append(ex.cpu())
        ok = torch.cat(ok_l, 0).view(-1, len(pe))
        ex = torch.cat(ex_l, 0)
        el = ex.float() + 1.0
        el_pe = el[:, pe]
        res["thresholds"].append({
            "mode": "proj", "threshold": float(thr),
            "acc": float(ok.float().mean()),
            "easy_acc": float(ok[:, te == 0].float().mean()),
            "hard_acc": float(ok[:, te == 1].float().mean()),
            "avg_layers_eval": float(el_pe.mean()),
            "avg_layers_all": float(el.mean()),
            "easy_avg_layers": float(el_pe[:, te == 0].mean()),
            "hard_avg_layers": float(el_pe[:, te == 1].mean()),
            "frac_exit_before_last": float((ex < L - 1).float().mean()),
        })
    return res


def train_one(args, seed, device):
    """Same recipe as early_exit_scaled_train.py, scaled d/d_ff/n_heads, plus smoke gate."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = cfg_from_args(args)
    Xtr, _ = gen_lm(args.n_train, T=args.T, seed=101, device=device)
    Xte, types = gen_lm(args.n_test, T=args.T, seed=202, device=device)
    model = build_model(cfg, device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    N = Xtr.shape[0]
    g = torch.Generator(device=device)
    g.manual_seed(seed * 313 + 7)
    losses, step_times = [], []
    status = "completed"
    smoke_est_seconds = None
    steps_run = 0
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ts = time.perf_counter()
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            p = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), generator=g, device=device)
        x = Xtr[bi]
        logits, _ = model.forward_full(x[:, :-1])
        tgt = x[:, 1:]
        ce_final = F.cross_entropy(logits[-1].reshape(-1, 10), tgt.reshape(-1))
        ce_exits = mean_exit_ce(logits[:-1], tgt)
        loss = ce_final + args.aux_w * ce_exits
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        step_times.append(time.perf_counter() - ts)
        steps_run = step
        if step % args.log_every == 0 or step == 1:
            print(f"[big s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} "
                  f"elapsed {time.time() - t0:.1f}s", flush=True)
        if args.smoke_steps and step == min(args.smoke_steps, args.steps) and step < args.steps:
            elapsed = time.time() - t0
            tail = step_times[1:] if len(step_times) > 1 else step_times
            avg = float(np.mean(tail))
            smoke_est_seconds = elapsed + (args.steps - step) * avg
            print(f"[big s{seed}] smoke gate @step {step}: elapsed {elapsed:.2f}s avg {avg * 1000:.1f} ms/step "
                  f"-> projected {smoke_est_seconds:.1f}s for {args.steps} steps "
                  f"(gate {args.max_train_seconds:.0f}s)", flush=True)
            if smoke_est_seconds > args.max_train_seconds:
                status = "aborted_smoke_gate"
                print(f"[big s{seed}] ABORT training by smoke gate; no checkpoint saved", flush=True)
                break
        if time.time() - t0 > args.hard_max_train_seconds:
            status = "aborted_hard_wall_clock"
            print(f"[big s{seed}] ABORT training: elapsed {time.time() - t0:.1f}s exceeds hard cap "
                  f"{args.hard_max_train_seconds:.0f}s (shared-GPU slowdown); no checkpoint saved", flush=True)
            break
    train_seconds = time.time() - t0
    rec = {
        "seed": seed, "status": status, "n_params": n_params, "config": cfg,
        "steps_run": steps_run, "steps_target": args.steps,
        "smoke_steps": args.smoke_steps, "smoke_est_seconds": smoke_est_seconds,
        "max_train_seconds": args.max_train_seconds,
        "hard_max_train_seconds": args.hard_max_train_seconds,
        "train_seconds": float(train_seconds),
        "final_train_loss": float(np.mean(losses[-50:])) if losses else None,
        "avg_step_ms_tail": float(np.mean(step_times[1:]) * 1000.0) if len(step_times) > 1 else None,
        "train_loss_trace": losses[::max(1, len(losses) // 20)] if losses else [],
    }
    if status != "completed":
        rec["quality_status"] = "not_trained"
        return rec, None
    model.eval()
    ckpt_path = ckpt_path_for(getattr(args, "ckpt_tag", ""), seed)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "seed": seed,
                "train_record": {k: v for k, v in rec.items() if k != "train_loss_trace"},
                "created": now_iso()}, ckpt_path)
    print(f"[big s{seed}] trained {args.steps} steps in {train_seconds:.1f}s; saved {ckpt_path}", flush=True)
    r = evaluate_model(model, Xte, types, args, [float(x) for x in args.thresholds.split(",")], device)
    rec.update(r)
    rec["quality_status"] = quality_status(r["full_acc"])
    rec["ckpt"] = ckpt_path
    print(f"[big s{seed}] full_acc {r['full_acc']:.4f} easy {r['full_easy']:.4f} hard {r['full_hard']:.4f} "
          f"quality_status {rec['quality_status']}", flush=True)
    for t in r["thresholds"]:
        print(f"  [big s{seed}] proj@{t['threshold']}: acc {t['acc']:.4f} easy {t['easy_acc']:.4f} "
              f"hard {t['hard_acc']:.4f} avgL eval {t['avg_layers_eval']:.2f}/all {t['avg_layers_all']:.2f} "
              f"exit<last {t['frac_exit_before_last']:.3f}", flush=True)
    return rec, model


def run_train(args, device):
    out_path = args.train_out
    runs = []
    if args.resume and os.path.exists(out_path):
        try:
            old = json.load(open(out_path, encoding="utf-8"))
            runs = old.get("runs", [])
            print(f"[train resume] loaded {len(runs)} runs from {out_path}", flush=True)
        except Exception as e:
            print(f"[train resume] failed: {e!r}; fresh", flush=True)
    seeds = [int(x) for x in args.seeds.split(",")]
    skipped = []
    for idx, seed in enumerate(seeds):
        ckpt_path = ckpt_path_for(getattr(args, "ckpt_tag", ""), seed)
        old = next((r for r in runs if r.get("seed") == seed), None)
        if (old is not None and old.get("status") == "completed" and args.resume
                and os.path.exists(ckpt_path)):
            rec = old
            print(f"[big s{seed}] already trained in {out_path}; reuse record (resume)", flush=True)
        elif os.path.exists(ckpt_path) and args.reuse_ckpt and not args.overwrite_ckpt:
            if old is not None and old.get("status") in ("completed", "reused_existing_ckpt"):
                rec = dict(old)
                rec["reused_ckpt_without_retrain"] = True
                if rec.get("status") != "completed":
                    rec["status"] = "reused_existing_ckpt"
            else:
                rec = {"seed": seed, "status": "reused_existing_ckpt", "ckpt": ckpt_path,
                       "n_params": None, "train_seconds": None, "steps_run": None,
                       "quality_status": "unknown_reused", "full_acc": None}
            print(f"[big s{seed}] {ckpt_path} exists; reuse without overwriting (pass --overwrite_ckpt to retrain)", flush=True)
        else:
            print(f"\n===== big model train seed {seed}: d={args.d} L={args.L} d_ff={args.d_ff} "
                  f"heads={args.n_heads} steps={args.steps} =====", flush=True)
            rec, _model = train_one(args, seed, device)
            if _model is not None:
                del _model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        runs = [r for r in runs if r.get("seed") != seed] + [rec]
        out = {"meta": {"updated": now_iso(), "stage": "train", "argv": sys.argv,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                        "torch": torch.__version__, "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR")},
               "config": vars(args), "runs": runs,
               "summary": {"seeds": [r["seed"] for r in runs],
                           "statuses": {str(r["seed"]): r.get("status") for r in runs},
                           "skipped": skipped}}
        json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
        # auto second-seed gate (only relevant when more seeds are requested)
        if rec.get("status") != "completed":
            rem = seeds[idx + 1:]
            for s2 in rem:
                skipped.append({"seed": s2, "reason": f"first seed status={rec.get('status')}"})
            if rem:
                print(f"[big] skipping remaining seeds {rem} because seed {seed} status={rec.get('status')}", flush=True)
            break
        if idx == 0 and len(seeds) > 1 and args.auto_second_seed:
            gate_reasons = []
            if rec.get("train_seconds", 0) > args.second_seed_limit_seconds:
                gate_reasons.append(f"seed0 train_seconds {rec.get('train_seconds'):.1f}s > {args.second_seed_limit_seconds}s")
            if rec.get("quality_status") != "converged":
                gate_reasons.append(f"seed0 quality_status={rec.get('quality_status')} (needs converged, full_acc>=0.95)")
            if gate_reasons:
                reason = "; ".join(gate_reasons)
                for s2 in seeds[idx + 1:]:
                    skipped.append({"seed": s2, "reason": reason})
                print(f"[big] skipping remaining seeds {seeds[idx + 1:]} ({reason})", flush=True)
                break
    out = {"meta": {"updated": now_iso(), "stage": "train", "argv": sys.argv,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                    "torch": torch.__version__, "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR")},
           "config": vars(args), "runs": runs, "skipped_seeds": skipped}
    trained = [r for r in runs if r.get("status") in ("completed", "reused_existing_ckpt")]
    agg = {"n_trained": len(trained),
           "seeds_trained": [r["seed"] for r in trained],
           "statuses": {str(r["seed"]): r.get("status") for r in runs}}
    comp = [r for r in trained if r.get("full_acc") is not None]
    if comp:
        agg["full_acc_mean"] = float(np.mean([r["full_acc"] for r in comp]))
        for thr in [float(x) for x in args.thresholds.split(",")]:
            vals = [next((t for t in r.get("thresholds", []) if t["threshold"] == thr), None) for r in comp]
            vals = [v for v in vals if v is not None]
            if vals:
                agg[f"proj@{thr}"] = {
                    "acc_mean": float(np.mean([v["acc"] for v in vals])),
                    "avg_layers_eval_mean": float(np.mean([v["avg_layers_eval"] for v in vals])),
                }
    out["summary"] = agg
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(f"[train] saved {out_path}; summary {json.dumps(agg)[:600]}", flush=True)
    return out


def _compile_big(fn, warm_input, warmup=2):
    info = {"dynamic": True, "ok": False, "warnings": []}
    t0 = time.time()
    cf = None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            cf = torch.compile(fn, dynamic=True)
            with torch.no_grad():
                for _ in range(warmup):
                    cf(warm_input)
            sync()
            info["ok"] = True
        except Exception as e:
            info["error"] = repr(e)[:1800]
    info["seconds"] = round(time.time() - t0, 3)
    info["warnings"] = [str(x.message)[:400] for x in w if "cudagraph" in str(x.message).lower()
                        or "skipping" in str(x.message).lower()][:6]
    return (cf if info["ok"] else None), info


@torch.no_grad()
def run_bench(args, device):
    Xte, types = gen_lm(args.n_test, T=args.T, seed=202, device=device)
    N = Xte.shape[0]
    Xin = Xte[:, :-1].contiguous()
    seeds = [int(x) for x in args.seeds.split(",")]
    ckpts = {s: ckpt_path_for(getattr(args, "ckpt_tag", ""), s) for s in seeds}
    if args.weights == "auto":
        use_seeds = [s for s in seeds if os.path.exists(ckpts[s])]
        if not use_seeds:
            # Pre-registered fallback: timing-only, seed 0 random init only (seed 1 was never
            # authorized when training did not complete). Explicit --weights random can still
            # request more init seeds, but each is labeled as an init seed, not a trained seed.
            use_seeds = [seeds[0]]
            selection = ("no trained checkpoints found -> random-init timing-only for seed0 only; "
                         "not a trained model; no quality conclusion")
            weight_source = "random_init"
        else:
            selection = ("using existing trained checkpoints (quality_status per checkpoint; "
                         "non-converged checkpoints are timing-only); missing seeds skipped")
            weight_source = "trained"
    elif args.weights == "trained":
        use_seeds = list(seeds)
        for s in use_seeds:
            if not os.path.exists(ckpts[s]):
                raise FileNotFoundError(f"--weights trained but {ckpts[s]} missing")
        selection = "trained checkpoints (explicit)"
        weight_source = "trained"
    else:
        use_seeds = list(seeds)
        selection = "random-init weights (explicit; timing-only, not trained; no quality conclusion)"
        weight_source = "random_init"
    print(f"[bench] seeds={use_seeds} weight_source={weight_source} ({selection})", flush=True)

    out_path = args.bench_out
    out = {"meta": {"created": now_iso(), "tol": "time.perf_counter + cuda sync; median of reps; "
                                             "interleaved variants; peak memory per rep",
                    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                    "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"), "argv": sys.argv},
           "config": vars(args), "meta_selection": {"weight_source": weight_source, "note": selection},
           "models": {}}
    Bs = [int(x) for x in args.bs.split(",")]
    thresholds = [float(x) for x in args.thresholds.split(",")]
    thr_main = thresholds[0]

    def save():
        out["summary"] = summarize_big(out, Bs)
        json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)

    for seed in use_seeds:
        t_seed = time.time()
        r = {"seed": seed, "weight_source": weight_source, "full_acc": None}
        if weight_source == "trained":
            ck = torch.load(ckpts[seed], map_location=device, weights_only=False)
            cfg = ck["config"]
            model = build_model(cfg, device)
            model.load_state_dict(ck["state_dict"])
            model.eval()
            r["ckpt"] = ckpts[seed]
            r["ckpt_train_record"] = ck.get("train_record")
        else:
            cfg = cfg_from_args(args)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            model = build_model(cfg, device)
            model.eval()
            r["ckpt"] = None
        r["model_config"] = cfg
        r["n_params"] = int(sum(p.numel() for p in model.parameters()))
        T, L, Tin = args.T, model.L, args.T - 1

        # ---------------- quality ----------------
        ev = evaluate_model(model, Xte, types, args, thresholds, device)
        r["quality"] = ev
        r["full_acc"] = ev["full_acc"]
        r["quality_status"] = "random_init" if weight_source == "random_init" else quality_status(ev["full_acc"])
        t05 = next((t for t in ev["thresholds"] if abs(t["threshold"] - 0.5) < 1e-9), None)
        margin05 = (ev["full_acc"] - t05["acc"]) if t05 is not None else None
        r["quality_checks"] = {
            "full_acc_ge_0.95_converged": bool(ev["full_acc"] >= 0.95),
            "quality_status": r["quality_status"],
            "proj@0.5_acc": t05["acc"] if t05 is not None else None,
            "proj@0.5_loss_pp_vs_full": margin05 * 100.0 if margin05 is not None else None,
            "proj@0.5_within_0.5pp": bool(margin05 is not None and margin05 <= 0.005),
        }
        r["quality_valid_for_tradeoff"] = bool(
            weight_source == "trained" and ev["full_acc"] >= 0.95
            and margin05 is not None and margin05 <= 0.005)
        print(f"[bench s{seed}] source={weight_source} full_acc {ev['full_acc']:.4f} "
              f"quality_status {r['quality_status']}", flush=True)
        for t in ev["thresholds"]:
            print(f"  [bench s{seed}] proj@{t['threshold']}: acc {t['acc']:.4f} easy {t['easy_acc']:.4f} "
                  f"hard {t['hard_acc']:.4f} avgL eval {t['avg_layers_eval']:.2f} all {t['avg_layers_all']:.2f}", flush=True)

        # ---------------- FLOPs (FlopCounterMode, B=64) ----------------
        from torch.utils.flop_counter import FlopCounterMode
        nf = min(64, N)
        Xf = Xin[:nf].contiguous()
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                forward_full_fast(model, Xf)
            f_full = float(fc.get_total_flops())
            with FlopCounterMode(display=False) as fc:
                forward_active_batched(model, Xf, "proj", thr_main)
            f_base = float(fc.get_total_flops())
            with FlopCounterMode(display=False) as fc:
                _lg64, ex64 = forward_active_v2(model, Xf, thr_main)
            f_v2 = float(fc.get_total_flops())
        ex64 = ex64.cpu()
        pe = torch.arange(8, T - 1)
        r["flops"] = {
            "counter": "torch.utils.flop_counter.FlopCounterMode (matmul/addmm/bmm/SDPA only; excludes elementwise/norm/softmax/CE)",
            "batch": int(nf), "threshold": thr_main,
            "full_mflops_per_seq": f_full / nf / 1e6,
            "active_base_mflops_per_seq": f_base / nf / 1e6,
            "active_v2_mflops_per_seq": f_v2 / nf / 1e6,
            "active_v2_vs_full_ratio": f_v2 / f_full,
            "active_base_vs_full_ratio": f_base / f_full,
            "active_v2_vs_full_saved_pct": (1.0 - f_v2 / f_full) * 100.0,
            "token_layer_ratio_v2": float((ex64.float() + 1.0).mean() / L),
            "avg_layers_all_v2": float((ex64.float() + 1.0).mean()),
            "avg_layers_eval_v2": float((ex64[:, pe].float() + 1.0).mean()),
            "frac_exit_before_last_v2": float((ex64 < L - 1).float().mean()),
            "exit_kv_projects_per_seq": float(((L - 1 - ex64).clamp(min=0)).float().sum() / nf),
            "exit_kv_projects_total_batch": float(((L - 1 - ex64).clamp(min=0)).float().sum()),
            "exit_kv_note": "proj rule: token exiting at layer l gets K/V projected in each later layer l+1..L-1, count = L-1-l",
        }
        print(f"[bench s{seed}] FLOPs MFLOPs/seq full {r['flops']['full_mflops_per_seq']:.2f} "
              f"active_base {r['flops']['active_base_mflops_per_seq']:.2f} "
              f"active_v2 {r['flops']['active_v2_mflops_per_seq']:.2f} "
              f"ratio_v2 {r['flops']['active_v2_vs_full_ratio']:.3f}", flush=True)

        # ---------------- dense forward_early (proj) cross-check vs active_v2 at thr .5 ----------------
        try:
            n_dc = min(128, N)
            with torch.no_grad():
                lg_d, ex_d = model.forward_early(Xin[:n_dc], mode="proj", threshold=thr_main)
                lg_a, ex_a = forward_active_v2(model, Xin[:n_dc], thr_main)
            dm = active_metrics_from_outputs(lg_d.float().cpu(), ex_d.cpu(), Xte[:n_dc], types, T, L)
            am = active_metrics_from_outputs(lg_a.float().cpu(), ex_a.cpu(), Xte[:n_dc], types, T, L)
            r["dense_crosscheck"] = {
                "n": int(n_dc), "threshold": thr_main,
                "logits": compare_logits(lg_d.float().cpu(), lg_a.float().cpu()),
                "exit_layer_match": float((ex_d.cpu() == ex_a.cpu()).float().mean()),
                "dense_metrics": dm, "active_v2_metrics": am,
                "acc_diff": abs(dm["acc"] - am["acc"]),
                "avg_layers_eval_diff": abs(dm["avg_layers_eval"] - am["avg_layers_eval"]),
            }
            print(f"[bench s{seed}] dense forward_early vs active_v2 (n={n_dc}): "
                  f"logit max|d| {r['dense_crosscheck']['logits'].get('max_abs_diff', float('nan')):.2e} "
                  f"exit_match {r['dense_crosscheck']['exit_layer_match']:.4f} "
                  f"acc_diff {r['dense_crosscheck']['acc_diff']:.4f}", flush=True)
        except Exception as e:
            r["dense_crosscheck"] = {"error": repr(e)[:1200]}
            print(f"[bench s{seed}] dense_crosscheck failed: {e!r}", flush=True)

        # ---------------- compile (default dynamic=True) ----------------
        r["compile"] = {}
        fns = {
            "eager_full": lambda z: forward_full_fast(model, z),
            "eager_active": lambda z: forward_active_batched(model, z, "proj", thr_main)[0],
            "eager_active_v2": lambda z: forward_active_v2(model, z, thr_main),
        }
        kinds = {"eager_full": "full", "eager_active": "active", "eager_active_v2": "active"}
        if args.compile:
            Xin_warm = Xin[:min(128, N)].contiguous()
            cf_full, inf_f = _compile_big(lambda z: forward_full_fast(model, z), Xin_warm, warmup=2)
            r["compile"]["compiled_full"] = inf_f
            cf_act, inf_a = _compile_big(lambda z: forward_active_v2(model, z, thr_main), Xin_warm, warmup=2)
            r["compile"]["compiled_active_v2"] = inf_a
            for nm, cf, kd in (("compiled_full", cf_full, "full"), ("compiled_active_v2", cf_act, "active")):
                if cf is None:
                    continue
                # correctness vs eager on first n_corr sequences (chunks of 128)
                ncb = min(args.n_corr, (N // 128) * 128)
                try:
                    lg_c = torch.cat([cf(Xin[i:i + 128]).float().cpu() if kd == "full"
                                      else cf(Xin[i:i + 128])[0].float().cpu()
                                      for i in range(0, ncb, 128)], 0)
                    with torch.no_grad():
                        if kd == "full":
                            ref = torch.cat([forward_full_fast(model, Xin[i:i + 128]).float().cpu()
                                             for i in range(0, ncb, 128)], 0)
                            cmp = compare_logits(ref, lg_c)
                            m = eval_metrics_from_logits(lg_c, Xte[:ncb], types, T)
                            rm = eval_metrics_from_logits(ref, Xte[:ncb], types, T)
                            valid = bool(cmp["shape_ok"] and cmp["max_abs_diff"] <= 1e-3
                                         and abs(m["acc"] - rm["acc"]) <= 0.001)
                            r["compile"][nm + "_correctness"] = {"vs": "eager_full", "logits": cmp, "metrics": m,
                                                                 "ref_acc": rm["acc"], "valid": valid}
                        else:
                            ref_l, ref_x = [], []
                            for i in range(0, ncb, 128):
                                a, b = forward_active_v2(model, Xin[i:i + 128], thr_main)
                                ref_l.append(a.float().cpu()); ref_x.append(b.cpu())
                            ref = torch.cat(ref_l, 0); rx = torch.cat(ref_x, 0)
                            ex_l = torch.cat([cf(Xin[i:i + 128])[1].cpu() for i in range(0, ncb, 128)], 0)
                            cmp = compare_logits(ref, lg_c)
                            exm = float((ex_l == rx).float().mean())
                            m = active_metrics_from_outputs(lg_c, ex_l, Xte[:ncb], types, T, L)
                            rm = active_metrics_from_outputs(ref, rx, Xte[:ncb], types, T, L)
                            valid = bool(cmp["shape_ok"] and cmp["max_abs_diff"] <= 1e-3
                                         and abs(m["acc"] - rm["acc"]) <= 0.001 and exm >= 0.99)
                            r["compile"][nm + "_correctness"] = {"vs": "eager_active_v2", "logits": cmp,
                                                                 "exit_layer_match": exm, "metrics": m,
                                                                 "ref_acc": rm["acc"], "valid": valid}
                    if valid:
                        fns[nm] = cf
                        kinds[nm] = kd
                    else:
                        print(f"[bench s{seed}] DROP {nm}: correctness failed {r['compile'][nm + '_correctness']}", flush=True)
                except Exception as e:
                    r["compile"][nm + "_correctness"] = {"error": repr(e)[:1500], "valid": False}
                    print(f"[bench s{seed}] DROP {nm}: runtime error {e!r}", flush=True)
        print(f"[bench s{seed}] compile info: " +
              " ".join(f"{k}=ok:{v.get('ok')}/{v.get('seconds')}s" for k, v in r["compile"].items() if isinstance(v, dict) and "ok" in v),
              flush=True)

        # ---------------- wall-clock (B=1/32/128) ----------------
        r["B"] = {}
        for B in Bs:
            n_time = args.n_time if B >= 32 else args.n_time_small
            reps = args.reps if B >= 32 else args.reps_small
            b = bench_variants(fns, Xin, B, n_time=n_time, reps=reps, warmup=args.warmup)
            ms = b["ms_per_seq"]
            full_names = [n for n in ms if kinds.get(n) == "full"]
            active_names = [n for n in ms if kinds.get(n) == "active"]
            sp = {}
            if full_names and active_names:
                bf = min(full_names, key=lambda n: ms[n])
                ba = min(active_names, key=lambda n: ms[n])
                sp = {
                    "best_full_name": bf, "best_full_ms": ms[bf],
                    "best_active_name": ba, "best_active_ms": ms[ba],
                    "best_speedup_active_vs_best_full": ms[bf] / ms[ba],
                    "active_vs_best_full_per_variant": {n: ms[bf] / ms[n] for n in active_names},
                }
            b["speedup"] = sp
            r["B"][f"B{B}"] = {"timing": b, "variants": {n: kinds[n] for n in ms}}
            print(f"[bench s{seed}] B{B} " + " ".join(f"{k}={v:.4f}" for k, v in ms.items()) +
                  (f" | best full {sp['best_full_name']}={sp['best_full_ms']:.4f} "
                   f"best active {sp['best_active_name']}={sp['best_active_ms']:.4f} "
                   f"speedup {sp['best_speedup_active_vs_best_full']:.3f}x" if sp else ""), flush=True)
        out["models"][str(seed)] = r
        save()
        print(f"[bench s{seed}] done in {time.time() - t_seed:.1f}s", flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save()
    print(f"\n[bench] saved {out_path}", flush=True)
    for B in Bs:
        key = f"B{B}"
        for seed, r in out["models"].items():
            if key in r.get("B", {}):
                sp = r["B"][key]["timing"].get("speedup", {})
                print(f"SUMMARY {key} seed {seed} ({r['weight_source']}): best_speedup "
                      f"{sp.get('best_speedup_active_vs_best_full')} ({sp.get('best_active_name')} vs {sp.get('best_full_name')})", flush=True)
    return out


def summarize_big(out, Bs):
    summary = {"per_B": {}, "models": {}}
    for seed, r in out.get("models", {}).items():
        summary["models"][seed] = {
            "weight_source": r.get("weight_source"),
            "full_acc": r.get("full_acc"), "quality_status": r.get("quality_status"),
            "quality_valid_for_tradeoff": r.get("quality_valid_for_tradeoff"),
            "n_params": r.get("n_params"),
            "flops": r.get("flops", {}),
        }
        for key, bb in r.get("B", {}).items():
            summary["per_B"].setdefault(key, {})[seed] = {
                "ms_per_seq": bb["timing"]["ms_per_seq"],
                "peak_alloc_mib": bb["timing"].get("peak_alloc_mib", {}),
                "speedup": bb["timing"].get("speedup", {}),
                "weight_source": r.get("weight_source"),
            }
    for B in Bs:
        key = f"B{B}"
        d = summary["per_B"].get(key, {})
        if not d:
            continue
        variants = sorted({v for x in d.values() for v in x["ms_per_seq"]})
        agg = {}
        for v in variants:
            vals = [x["ms_per_seq"][v] for x in d.values() if v in x["ms_per_seq"]]
            if vals:
                agg[v] = {"n": len(vals), "mean_ms": float(np.mean(vals)),
                          "min_ms": float(np.min(vals)), "max_ms": float(np.max(vals))}
        sps = [x["speedup"].get("best_speedup_active_vs_best_full") for x in d.values()
               if x["speedup"].get("best_speedup_active_vs_best_full") is not None]
        summary["per_B"][key]["aggregate"] = {
            "variant_ms": agg,
            "n_models": len(d),
            "best_speedup_mean": float(np.mean(sps)) if sps else None,
            "best_speedup_min": float(np.min(sps)) if sps else None,
            "best_speedup_max": float(np.max(sps)) if sps else None,
            "any_speedup_gt_1": bool(any(s > 1.0 for s in sps)),
            "all_speedup_gt_1": bool(sps and all(s > 1.0 for s in sps)),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "bench", "all"], default="all")
    ap.add_argument("--seeds", default="0,1", help="train seeds (train/all) or candidate labels (bench)")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--L", type=int, default=10)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--n_heads", type=int, default=16)
    ap.add_argument("--d_ff", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--bs", type=int, default=128, help="training batch size")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100, help="training LR warmup steps")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--aux_w", type=float, default=0.5)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--eval_bs", type=int, default=64)
    ap.add_argument("--thresholds", default="0.5,0.7,0.9")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--smoke_steps", type=int, default=10)
    ap.add_argument("--max_train_seconds", type=float, default=900.0,
                    help="smoke-gate: abort training if projected 1600-step time exceeds this")
    ap.add_argument("--hard_max_train_seconds", type=float, default=1200.0,
                    help="failsafe: abort training (no ckpt) if actual wall time exceeds this")
    ap.add_argument("--auto_second_seed", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--second_seed_limit_seconds", type=float, default=300.0)
    ap.add_argument("--reuse_ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ckpt_tag", default="", help="optional tag for checkpoints: 'r25' -> exit_big_r25_s{seed}.pt; empty = exit_big_s{seed}.pt")
    ap.add_argument("--overwrite_ckpt", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--weights", choices=["auto", "trained", "random"], default="auto")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bench_batches", default="1,32,128")
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--n_time_small", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps_small", type=int, default=1)
    ap.add_argument("--n_corr", type=int, default=256)
    ap.add_argument("--warmup_bench", type=int, default=2)
    ap.add_argument("--train_out", default=os.path.join(HERE, "early_exit_more_big_train.json"))
    ap.add_argument("--bench_out", default=os.path.join(HERE, "early_exit_more_big_bench.json"))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for E2 big-model training/bench")
    device = "cuda"
    torch.cuda.set_device(0)
    if args.stage in ("train", "all"):
        run_train(args, device)
    if args.stage in ("bench", "all"):
        # bench has its own batch list / warmup names; keep train args intact
        bench_args = argparse.Namespace(**vars(args))
        bench_args.bs = args.bench_batches
        bench_args.warmup = args.warmup_bench
        run_bench(bench_args, device)


if __name__ == "__main__":
    main()

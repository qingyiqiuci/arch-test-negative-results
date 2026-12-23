# -*- coding: utf-8 -*-
"""legacy_loop_replica.py -- L0-configured REPLICA retraining + per-round hidden diagnostics.

PURPOSE (T10 / GAP_AUDIT 1-01 follow-up; see legacy_loop_replica_prereg.md)
  The original L-series checkpoints are missing (legacy_loop_audit.md).  This script trains a
  *replica* of the original L0 config using the ORIGINAL read-only code/data modules
  (survive/lm_loop.py, lm_data.py, lm_train.py, lm_model.py) and records:
    * final val_loss + periodic val_loss at the original eval steps (499, 999, ..., 2999);
    * per-round "logit-lens" readout CE / top-1 accuracy from h_r (after r shared-block
      applications, i.e. LoopLM.hidden hist[r]), r=1..R, plus final output after post block;
    * hidden-state trajectory similarity: lag l=1..5 cos(h_r, h_{r-l}) raw & centered,
      increment cos(delta_r, delta_{r-l}), mean norms / relative step sizes;
    * routing: NOT APPLICABLE for L0 (dense FFN, no MoE/router) -> explicitly recorded as N/A.

WHAT THIS SCRIPT DOES NOT DO
  * It never edits E:\\file\\ai\\survive old code/data/logs/weights.  Old modules are imported
    read-only.  All new files go under --out-dir (default: arch_test/legacy_loop_replica/).
  * It does NOT claim to be the original model.  Every output marks replica=True.
  * It does NOT run unless the GPU memory gate passes (exact replica peak from the original
    logs is 7.24-9.68 GB allocated for R=1..8; R10 projected ~10.4 GB; plus margin).  The gate
    refuses to start a run that would exceed --mem-cap-gb (default 12.0).

USAGE
  CPU smoke (tiny dims; no GPU; does not need lead's window):
    D:\\python1123\\python.exe legacy_loop_replica.py --smoke
  Real run (AFTER lead releases the GPU; check nvidia-smi yourself too):
    D:\\python1123\\python.exe legacy_loop_replica.py ^
        --R-list 1,2,3,4,5,6,8,10 --seeds 0 --steps 3000
  Full scan 1..10:      --R-list 1,2,3,4,5,6,7,8,9,10
  Long follow-up only:  --run-label LONG --R-list 1,4,6 --seeds 0,1,2 --steps 9000
  Summarize only:       --summarize-only --R-list 1,2,3,4,5,6,8,10 --seeds 0

Design notes / exactness:
  * Model = lm_loop.LoopLM(cfg, R=R, inject='none', pre=1, post=1, anchor='emb', inj_scale=1.0,
    discrete=0, aux_each=0, commit_int=0) -- identical to original L0.
  * Training loop mirrors lm_loop.run(): torch.manual_seed(seed); np.random.seed(seed);
    rng=np.random.default_rng(seed); AdamW configure_optimizers(lr=3e-3, wd=0.1);
    cosine_lr(step, steps, lr, warmup=200); TokenData.get_batch('train', 32, 512, rng, dev);
    autocast bf16; clip_grad_norm 1.0; eval every 500 steps on 20 val batches drawn from rng.
  * trace_hidden() mirrors LoopLM.hidden() for L0 (inject='none', discrete=0, aux_each=0,
    commit_int=0, depth=None) and appends h after each shared-block application.  At smoke start
    we assert trace loss == model(x,y) loss, and eval_with_rounds val_loss == lm_loop.evaluate
    val_loss on copied RNG states (same RNG consumption).
"""
import argparse
import contextlib
import copy
import datetime
import gc
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ARCH = os.path.dirname(os.path.abspath(__file__))
SURR = os.path.dirname(ARCH)  # E:\file\ai\survive
AI = os.path.dirname(SURR)    # E:\file\ai
sys.path.insert(0, SURR)  # read-only import of old modules
import lm_loop  # noqa: E402
import lm_train  # noqa: E402
from lm_data import TokenData  # noqa: E402
from lm_model import Cfg  # noqa: E402

# Original L0 seed0 final val_loss (survive/lpl_L0_*.json); used only for replica-fidelity check.
ORIG_FINAL_SEED0 = {1: 1.55652, 2: 1.52864, 3: 1.52014, 4: 1.51207, 6: 1.58006, 8: 1.51569}
# Original L0 seed0 periodic val_loss (survive/logs/lm_loop_L0_R*.jsonl); fidelity reference.
ORIG_PERIODIC_SEED0 = {
    1: {499: 2.16244, 999: 1.90922, 1499: 1.76336, 1999: 1.66882, 2499: 1.58191, 2999: 1.56427},
    2: {499: 2.12414, 999: 1.86897, 1499: 1.72674, 1999: 1.64034, 2499: 1.55449, 2999: 1.53715},
    3: {499: 2.09790, 999: 1.85764, 1499: 1.71846, 1999: 1.62961, 2499: 1.54522, 2999: 1.52723},
    4: {499: 2.11140, 999: 1.84837, 1499: 1.70805, 1999: 1.61798, 2499: 1.53756, 2999: 1.51971},
    6: {499: 2.09305, 999: 1.96745, 1499: 1.77977, 1999: 1.70984, 2499: 1.60994, 2999: 1.58695},
    8: {499: 2.09172, 999: 1.85033, 1499: 1.70949, 1999: 1.62112, 2499: 1.53968, 2999: 1.52415},
}
# Original peak allocated GPU memory (GB) from lpl_L0_*.json (R in {1,2,3,4,6,8}); R5/7/9/10 extrapolated.
ORIG_PEAK_GB = {1: 7.24, 2: 7.59, 3: 7.94, 4: 8.29, 6: 8.98, 8: 9.68}
ORIG_WALL_S = {1: 234.9, 2: 251.1, 3: 267.5, 4: 283.9, 6: 317.0, 8: 349.6}

_LOG_LINES = []


def say(msg):
    line = "[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    _LOG_LINES.append(line)


def est_peak_gb(R):
    if R in ORIG_PEAK_GB:
        return ORIG_PEAK_GB[R]
    return round(6.891 + 0.3486 * R, 2)


def nvidia_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=20).strip()
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"name": p[0], "used_mib": float(p[1]), "total_mib": float(p[2]),
                "util_pct": float(p[3]), "raw": out}
    except Exception as e:
        return {"error": repr(e)}


def settle_gpu_memory(max_wait=15.0, target_mib=1400.0):
    """After our previous R is freed, nvidia-smi used can lag several seconds (cached/WDDM).
    Poll until it drops to near baseline (or stabilises above target = other process)."""
    t0 = time.time()
    last = 1e12
    g = {"error": "no sample"}
    while time.time() - t0 < max_wait:
        g = nvidia_used_mib()
        if "error" in g:
            return g
        used = g["used_mib"]
        if used <= target_mib:
            return g
        if time.time() - t0 > 2.5 and used >= last - 25:  # stabilised above target
            return g
        last = used
        time.sleep(1.0)
    return g


def mem_gate(R, cap_gb, margin_gb, exact=True):
    """Refuse to start R if current other-process usage + estimated replica peak + margin > cap."""
    g = settle_gpu_memory()
    est = est_peak_gb(R)
    if "error" in g:
        return False, {"error": g["error"], "est_peak_gb": est}
    used_gb = g["used_mib"] / 1024.0
    need_gb = used_gb + est + margin_gb
    ok = need_gb <= cap_gb
    return ok, {"gpu": g, "used_gb": round(used_gb, 3), "est_peak_alloc_gb": est,
                "margin_gb": margin_gb, "projected_total_gb": round(need_gb, 3),
                "cap_gb": cap_gb, "ok": ok,
                "note": "est_peak is the ORIGINAL lpl peak_memory_allocated for R in {1,2,3,4,6,8}, extrapolated otherwise; +margin for reserved/context"}


# ------------------------------------------------------------------ model trace (L0 only)
def check_l0_model(model):
    assert getattr(model, "inject", None) == "none", "replica only supports L0 inject=none"
    assert int(getattr(model, "discrete", 0)) == 0
    assert float(getattr(model, "aux_each", 0.0)) == 0.0
    assert int(getattr(model, "commit_int", 0)) == 0
    assert getattr(model, "depth", None) is None
    assert len(model.pre) == 1 and len(model.post) == 1 and len(model.loop) == 1


def trace_hidden(model, x):
    """Mirror LoopLM.hidden() for L0; return (list hist[h_1..h_R], final_h after post+norm_f)."""
    B, T = x.shape
    cos, sin = model._rope(T, x.device, model.tok_emb.weight.dtype)
    emb = model.drop(model.tok_emb(x))
    h = emb
    for blk in model.pre:
        h, _ = blk(h, cos, sin)
    hist = []
    for r in range(model.R):
        for blk in model.loop:
            h, _ = blk(h, cos, sin, None)
        hist.append(h)
    for blk in model.post:
        h, _ = blk(h, cos, sin)
    return hist, model.norm_f(h)


def ce_acc_sum(model, h, y, logits_chunk=128):
    """Sum CE (nats) and top-1 correct over all B*T tokens; matches lm_loop._logits_ce chunking."""
    B, T, _ = h.shape
    V = model.cfg.vocab
    ce_sum = 0.0
    correct = 0
    n = 0
    for i in range(0, T, logits_chunk):
        j = min(T, i + logits_chunk)
        lg = model.head(h[:, i:j])              # (B, j-i, V)
        tt = y[:, i:j]
        ce_sum += float(F.cross_entropy(lg.reshape(-1, V), tt.reshape(-1),
                                        reduction="sum"))
        correct += int((lg.argmax(-1) == tt).sum())
        n += int(tt.numel())
    return ce_sum, correct, n


def _norm_rows(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _mean_cos(a, b):
    """mean over rows of cosine(a_i, b_i); a,b: (N,D) float32."""
    an = _norm_rows(a)
    bn = _norm_rows(b)
    return float((an * bn).sum(dim=-1).mean())


def hidden_batch_stats(hist):
    """Per-batch raw / centered / delta cosine for lags 1..5 + norm diagnostics."""
    R = len(hist)
    B, T, D = hist[0].shape
    N = B * T
    xs = [h.reshape(N, D).float() for h in hist]
    xc = [x - x.mean(dim=0, keepdim=True) for x in xs]
    out = {"lags_raw": {}, "lags_centered": {}, "delta_lags": {}, "delta_lags_centered": {},
           "round_norm_mean": [float(x.norm(dim=-1).mean()) for x in xs],
           "delta_norm_mean": [None] + [float((xs[i] - xs[i - 1]).norm(dim=-1).mean())
                                         for i in range(1, R)],
           "cos_h1_raw": {}, "cos_h1_centered": {}}
    for lag in range(1, min(5, R - 1) + 1):
        raw = [_mean_cos(xs[i], xs[i - lag]) for i in range(lag, R)]
        cen = [_mean_cos(xc[i], xc[i - lag]) for i in range(lag, R)]
        out["lags_raw"][str(lag)] = float(np.mean(raw))
        out["lags_centered"][str(lag)] = float(np.mean(cen))
        # increments: d[i] = h_{i+1} - h_i (1-indexed delta_{i+1}); pairs (delta_k, delta_{k-lag})
        if R - 1 > lag:
            ds = [xs[i] - xs[i - 1] for i in range(1, R)]
            dsc = [xc[i] - xc[i - 1] for i in range(1, R)]
            d_raw = [_mean_cos(ds[i], ds[i - lag]) for i in range(lag, len(ds))]
            d_cen = [_mean_cos(dsc[i], dsc[i - lag]) for i in range(lag, len(dsc))]
            out["delta_lags"][str(lag)] = float(np.mean(d_raw))
            out["delta_lags_centered"][str(lag)] = float(np.mean(d_cen))
    for i in range(R):
        out["cos_h1_raw"][str(i + 1)] = _mean_cos(xs[i], xs[0])
        out["cos_h1_centered"][str(i + 1)] = _mean_cos(xc[i], xc[0])
    out["_n_tokens"] = N
    return out


def _merge_hidden(acc, cur):
    """Accumulate batch hidden stats weighted by token count."""
    n = cur["_n_tokens"]
    for key in ("lags_raw", "lags_centered", "delta_lags", "delta_lags_centered"):
        for lag, val in cur[key].items():
            a = acc.setdefault(key, {}).setdefault(lag, {"sum_w": 0.0, "w": 0.0})
            a["sum_w"] += val * n
            a["w"] += n
    for key, idx_key in (("round_norm_mean", None), ("delta_norm_mean", None)):
        for i, val in enumerate(cur[key]):
            if val is None:
                continue
            a = acc.setdefault(key, {}).setdefault(str(i + 1), {"sum_w": 0.0, "w": 0.0})
            a["sum_w"] += val * n
            a["w"] += n
    for key in ("cos_h1_raw", "cos_h1_centered"):
        for r, val in cur[key].items():
            a = acc.setdefault(key, {}).setdefault(r, {"sum_w": 0.0, "w": 0.0})
            a["sum_w"] += val * n
            a["w"] += n


def _finalize_hidden(acc):
    out = {}
    for key, d in acc.items():
        out[key] = {k: (v["sum_w"] / v["w"] if v["w"] else None) for k, v in d.items()}
    return out


def eval_with_rounds(model, data, bs, seq, n_batches, dev, rng, autocast_ctx):
    """Draw exactly n_batches val batches from rng (same RNG consumption as lm_loop.evaluate),
    compute val_loss + per-round readout CE/acc + hidden trajectory stats.  Returns dict."""
    check_l0_model(model)
    was_training = model.training
    model.eval()
    R = model.R
    round_ce = [0.0] * R
    round_cor = [0] * R
    final_ce = 0.0
    final_cor = 0
    n_tok = 0
    hid_acc = {}
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = data.get_batch("val", bs, seq, rng, dev)
            with autocast_ctx():
                hist, hfin = trace_hidden(model, x)
                for r in range(R):
                    ce_sum, cor, n = ce_acc_sum(model, model.norm_f(hist[r]), y)
                    round_ce[r] += ce_sum
                    round_cor[r] += cor
                ce_f, cor_f, n2 = ce_acc_sum(model, hfin, y)
                final_ce += ce_f
                final_cor += cor_f
                n_tok += n2
                hb = hidden_batch_stats(hist)
            _merge_hidden(hid_acc, hb)
    val_loss = final_ce / n_tok
    rounds = []
    for r in range(R):
        rounds.append({"r": r + 1, "ce": round(round_ce[r] / n_tok, 5),
                       "acc": round(round_cor[r] / n_tok, 6)})
    final = {"ce": round(final_ce / n_tok, 5), "acc": round(final_cor / n_tok, 6)}
    # hidden summary
    hidden = _finalize_hidden(hid_acc)
    # round norms relative to round 1
    n1 = hidden.get("round_norm_mean", {}).get("1")
    if n1:
        hidden["round_norm_rel_to_r1"] = {k: round(v / n1, 5)
                                          for k, v in hidden.get("round_norm_mean", {}).items()}
        hidden["delta_norm_rel_to_r1"] = {k: round(v / n1, 5) for k, v in
                                          hidden.get("delta_norm_mean", {}).items() if v is not None}
    for key in ("lags_raw", "lags_centered", "delta_lags", "delta_lags_centered",
                "cos_h1_raw", "cos_h1_centered"):
        hidden[key] = {k: round(v, 6) for k, v in hidden.get(key, {}).items()}
    # period excess diagnostics (level & increment); None when lag unavailable
    lc = hidden.get("lags_centered", {})
    dl = hidden.get("delta_lags", {})
    pe = {}
    for p in (2, 3):
        if str(p) in lc and str(p - 1) in lc and str(p + 1) in lc:
            pe["period%d_level_centered" % p] = {
                "c_p": lc[str(p)],
                "neighbors": [lc[str(p - 1)], lc[str(p + 1)]],
                "excess": round(lc[str(p)] - max(lc[str(p - 1)], lc[str(p + 1)]), 6),
            }
        if str(p) in dl and str(p - 1) in dl and str(p + 1) in dl:
            pe["period%d_delta" % p] = {
                "d_p": dl[str(p)],
                "neighbors": [dl[str(p - 1)], dl[str(p + 1)]],
                "excess": round(dl[str(p)] - max(dl[str(p - 1)], dl[str(p + 1)]), 6),
            }
    out = {
        "val_loss": round(val_loss, 5),
        "n_batches": n_batches, "n_tokens": n_tok,
        "rounds": rounds,
        "final": final,
        "best_round_by_ce": int(min(range(R), key=lambda i: rounds[i]["ce"])) + 1,
        "best_round_by_acc": int(max(range(R), key=lambda i: rounds[i]["acc"])) + 1,
        "hidden": hidden,
        "period_excess": pe,
        "routing": "N/A (L0 dense FFN; no MoE router)",
    }
    if was_training:
        model.train()
    return out


# ------------------------------------------------------------------ training one (R, seed)
def build_model(args, R, dev):
    cfg = Cfg(d_model=args.d_model, n_layer=args.pre + R + args.post, n_head=args.n_head,
              d_ff=args.d_ff, seq=args.seq, dropout=args.dropout, window=args.window)
    model = lm_loop.LoopLM(cfg, R=R, inject="none", pre=args.pre, post=args.post,
                           anchor="emb", inj_scale=1.0, discrete=0, aux_each=0.0,
                           commit_int=0).to(dev)
    check_l0_model(model)
    return model, cfg


def make_optimizer(model, args, dev):
    try:
        return model.configure_optimizers(args.lr, args.wd)
    except Exception as e:
        if dev == "cpu":
            say("configure_optimizers(fused=True) failed on CPU (%r); CPU smoke fallback AdamW(fused=False)" % (e,))
            decay, no_decay = [], []
            for n, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                (decay if p.dim() >= 2 else no_decay).append(p)
            return torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                                      {"params": no_decay, "weight_decay": 0.0}],
                                     lr=args.lr, betas=(0.9, 0.95), fused=False)
        raise


def paths_for(args, R, seed):
    base = os.path.join(args.out_dir, "legacy_%s_R%d_s%d" % (args.run_label, R, seed))
    return {"ckpt": base + ".pt", "metrics": base + ".metrics.json", "trainlog": base + ".train.jsonl"}


def run_one(args, R, seed, dev, autocast_ctx):
    pa = paths_for(args, R, seed)
    tag = "%s_R%d_s%d_replica" % (args.run_label, R, seed)
    if os.path.exists(pa["metrics"]) and not args.force:
        say("SKIP (metrics exists) %s" % os.path.basename(pa["metrics"]))
        return json.load(open(pa["metrics"], encoding="utf-8")), "skipped"
    gate = None
    if args.device != "cpu" and not args.smoke and not args.no_mem_gate:
        ok, gate = mem_gate(R, args.mem_cap_gb, args.mem_margin_gb)
        say("MEM GATE R=%d: used=%.2fGB + est_peak=%.2fGB + margin=%.2fGB = %.2fGB <= cap %.2fGB -> %s"
            % (R, gate.get("used_gb", -1), gate.get("est_peak_alloc_gb", -1), gate.get("margin_gb", -1),
               gate.get("projected_total_gb", -1), gate.get("cap_gb", args.mem_cap_gb), ok))
        if not ok:
            say("REFUSING to start R=%d: projected total exceeds cap.  See pre-reg memory section. "
                "Wait until other GPU processes free memory (or obtain lead approval for a different protocol)." % R)
            raise MemoryError("mem_gate R=%d projected %.2fGB > cap %.2fGB" %
                              (R, gate.get("projected_total_gb", 0), args.mem_cap_gb))
    # seeding exactly like lm_loop.run()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, cfg = build_model(args, R, dev)
    n_params = model.n_params()
    opt = make_optimizer(model, args, dev)
    rng = np.random.default_rng(seed)
    data = TokenData()  # read-only mmap of old data/ts_{train,val}.npy
    say("START %s params=%.2fM R=%d eff_depth=%d d=%d heads=%d seq=%d bs=%d steps=%d dev=%s"
        % (tag, n_params / 1e6, R, model.eff_depth(), args.d_model, args.n_head, args.seq, args.bs,
           args.steps, dev))
    eff_bs = args.bs * args.grad_accum
    say("VARIANT %s: micro_bs=%d grad_accum=%d eff_bs=%d (eval uses eff_bs=%d) | equivalent to bs=%d when grad_accum>1 and no dropout (dropout=%.2f)"
        % ("lowmem-ga%d" % args.grad_accum if args.grad_accum > 1 else "exact-bs%d" % args.bs,
           args.bs, args.grad_accum, eff_bs, eff_bs, eff_bs, args.dropout))
    if torch.cuda.is_available() and dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    resumed_from_ckpt = False
    if os.path.exists(pa["ckpt"]) and not args.force:
        ck = torch.load(pa["ckpt"], map_location=dev, weights_only=False)
        model.load_state_dict(ck["state"])
        resumed_from_ckpt = True
        say("resumed weights from existing ckpt (training skipped; final eval only): %s" % pa["ckpt"])
    train_records = []
    evals = []
    tok_seen = 0
    lossf = float("nan")
    if not resumed_from_ckpt:
        os.makedirs(args.out_dir, exist_ok=True)
        logf = open(pa["trainlog"], "w", encoding="utf-8")
        model.train()
        for step in range(args.steps):
            lr = lm_loop.cosine_lr(step, args.steps, args.lr, args.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            # Draw the FULL effective batch once from rng (exactly like the original bs=32 draw),
            # then split into micro-batches for gradient accumulation.  This preserves the original
            # data order and rng stream.
            x_full, y_full = data.get_batch("train", eff_bs, args.seq, rng, dev)
            total_tok = x_full.numel()
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for m in range(args.grad_accum):
                xm = x_full[m * args.bs:(m + 1) * args.bs].contiguous()
                ym = y_full[m * args.bs:(m + 1) * args.bs].contiguous()
                with autocast_ctx():
                    loss_m, _ = model(xm, ym)
                    if step == 0 and m == 0 and not args.no_trace_check:
                        # trace equivalence check on the first micro-batch (before backward)
                        hist0, hfin0 = trace_hidden(model, xm)
                        loss_tr = model._logits_ce(hfin0, ym, 128)
                        diff = abs(float(loss_m.detach()) - float(loss_tr.detach()))
                        say("TRACE EQUIV check: |loss_orig - loss_trace| = %.3e (R=%d, step0, micro=0)" % (diff, R))
                        assert diff < 1e-3, "trace_hidden diverges from original model.forward: %g" % diff
                    w = xm.numel() / total_tok
                    loss_scaled = loss_m * w
                loss_scaled.backward()
                step_loss += float(loss_m.detach()) * w
                del loss_m, loss_scaled, xm, ym
            del x_full, y_full
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tok_seen += total_tok
            lossf = float(step_loss)
            if step % args.log_every == 0 or step == args.steps - 1:
                rec = {"step": step, "loss": round(lossf, 5), "lr": lr,
                       "tok_s": round(tok_seen / max(1e-9, time.time() - t0)),
                       "wall": round(time.time() - t0, 1)}
                train_records.append(rec)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                if step % max(args.log_every, 250) == 0 or step == args.steps - 1:
                    say("[%s] step %d/%d loss=%.4f lr=%.2e tok/s=%.0f wall=%.0fs"
                        % (tag, step, args.steps, lossf, lr, rec["tok_s"], rec["wall"]))
            if args.eval_every and (step + 1) % args.eval_every == 0:
                ev = eval_with_rounds(model, data, eff_bs, args.seq, args.val_batches, dev, rng,
                                      autocast_ctx)
                ev["step"] = step
                ev["wall"] = round(time.time() - t0, 1)
                evals.append(ev)
                logf.write(json.dumps({"step": step, "val_loss": ev["val_loss"],
                                       "best_round_by_ce": ev["best_round_by_ce"]}) + "\n")
                logf.flush()
                say("[%s] step %d VAL loss=%.5f | best_round_by_ce=%d ce=%s acc=%s"
                    % (tag, step, ev["val_loss"], ev["best_round_by_ce"],
                       [x["ce"] for x in ev["rounds"]], [x["acc"] for x in ev["rounds"]]))
        logf.close()
    # final eval (original evaluate draws 20 val batches; same RNG stream as original)
    model.eval()
    final_ev = eval_with_rounds(model, data, eff_bs, args.seq, args.val_batches, dev, rng,
                                autocast_ctx)
    final_ev["step"] = args.steps - 1
    final_ev["wall"] = round(time.time() - t0, 1)
    wall = time.time() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev == "cuda" else None
    peak_res = round(torch.cuda.max_memory_reserved() / 1e9, 3) if dev == "cuda" else None
    # save ckpt (new dir; same keys as old ckpt_<tag>.pt + replica markers)
    os.makedirs(args.out_dir, exist_ok=True)
    ck_out = {"cfg": cfg.to_dict(), "state": model.state_dict(),
              "loop": {"R": R, "inject": "none", "pre": args.pre, "post": args.post,
                       "anchor": "emb", "inj_scale": 1.0},
              "tag": tag, "val_loss": final_ev["val_loss"], "seed": seed,
              "replica": True, "script": "legacy_loop_replica.py",
              "variant": ("lowmem-ga%d_micro%d" % (args.grad_accum, args.bs)) if args.grad_accum > 1 else ("exact-bs%d" % args.bs),
              "micro_bs": args.bs, "grad_accum": args.grad_accum, "eff_bs": eff_bs}
    torch.save(ck_out, pa["ckpt"])
    out = {
        "meta": {"script": "legacy_loop_replica.py", "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                 "replica": True, "original_weights_used": False,
                 "old_modules_read_only": ["survive/lm_loop.py", "survive/lm_data.py",
                                           "survive/lm_train.py", "survive/lm_model.py"],
                 "tag": tag, "run_label": args.run_label, "R": R, "seed": seed,
                 "smoke": bool(args.smoke),
                 "variant": ("lowmem-ga%d_micro%d" % (args.grad_accum, args.bs)) if args.grad_accum > 1 else ("exact-bs%d" % args.bs),
                 "micro_bs": args.bs, "grad_accum": args.grad_accum, "eff_bs": eff_bs,
                 "protocol_note": "gradient accumulation variant: full effective batch drawn once, split into micro-batches, token-weighted CE/backward; dropout=0; mathematically equivalent to bs=eff_bs up to bf16/matmul rounding; NOT the original exact-bs32 kernel path" if args.grad_accum > 1 else "exact bs=32 path"},
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "cfg": cfg.to_dict(), "n_params": n_params, "eff_depth": model.eff_depth(),
        "train": {"steps": args.steps, "tokens": tok_seen, "wall_s": round(wall, 1),
                  "micro_bs": args.bs, "grad_accum": args.grad_accum, "eff_bs": eff_bs,
                  "final_train_loss": round(lossf, 5) if lossf == lossf else None,
                  "peak_mem_gb_allocated": peak_alloc, "peak_mem_gb_reserved": peak_res,
                  "resumed_from_ckpt": resumed_from_ckpt,
                  "orig_seed0_final_val_loss": ORIG_FINAL_SEED0.get(R) if seed == 0 else None,
                  "orig_seed0_peak_gb": ORIG_PEAK_GB.get(R),
                  "orig_seed0_wall_s": ORIG_WALL_S.get(R)},
        "mem_gate": gate,
        "evals": evals,
        "final_eval": final_ev,
        "ckpt": pa["ckpt"],
    }
    if not args.smoke and seed == 0 and R in ORIG_FINAL_SEED0:
        orig = ORIG_FINAL_SEED0[R]
        out["train"]["replica_minus_orig_final"] = round(final_ev["val_loss"] - orig, 5)
        out["train"]["replica_fidelity_ok_0p01"] = bool(abs(final_ev["val_loss"] - orig) <= 0.010)
        if args.steps == 3000 and R in ORIG_PERIODIC_SEED0:
            pd = {}
            for ev in evals:
                st = ev["step"] + 1  # eval at (step+1)%500==0 -> eval_step key in original = 499 etc.
                key = {500: 499, 1000: 999, 1500: 1499, 2000: 1999, 2500: 2499, 3000: 2999}.get(st)
                if key and key in ORIG_PERIODIC_SEED0[R]:
                    pd[str(key)] = round(ev["val_loss"] - ORIG_PERIODIC_SEED0[R][key], 5)
            out["train"]["periodic_minus_orig"] = pd
    out["train"]["nvidia_smi_after"] = nvidia_used_mib()
    with open(pa["metrics"], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    say("DONE %s final_val=%.5f best_round_ce=%d wall=%.1fs peak_alloc=%sGB peak_res=%sGB ckpt=%s"
        % (tag, final_ev["val_loss"], final_ev["best_round_by_ce"], wall, peak_alloc, peak_res,
           os.path.basename(pa["ckpt"])))
    torch.cuda.synchronize() if dev == "cuda" else None
    del model, opt
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
        time.sleep(1.0)
    return out, "ran"


# ------------------------------------------------------------------ summary / decision flags
def summarize(args):
    rows = []
    all_ok = []
    for seed in args.seeds:
        for R in args.Rs:
            pa = paths_for(args, R, seed)
            if not os.path.exists(pa["metrics"]):
                continue
            m = json.load(open(pa["metrics"], encoding="utf-8"))
            fe = m["final_eval"]
            rows.append({"R": R, "seed": seed, "final_val_loss": fe["val_loss"],
                         "variant": m.get("meta", {}).get("variant"),
                         "metrics_path": pa["metrics"],
                         "final_ce": fe["final"]["ce"], "final_acc": fe["final"]["acc"],
                         "best_round_by_ce": fe["best_round_by_ce"],
                         "best_round_by_acc": fe["best_round_by_acc"],
                         "rounds_ce": [x["ce"] for x in fe["rounds"]],
                         "rounds_acc": [x["acc"] for x in fe["rounds"]],
                         "hidden": fe["hidden"], "period_excess": fe["period_excess"],
                         "train": m["train"], "metrics_path": pa["metrics"]})
    # paired same-seed summary
    summary = {"generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
               "run_label": args.run_label, "steps": args.steps, "seeds": args.seeds,
               "R_list": args.Rs, "micro_bs": args.bs, "grad_accum": args.grad_accum,
               "eff_bs": args.bs * args.grad_accum,
               "variant": ("lowmem-ga%d_micro%d" % (args.grad_accum, args.bs)) if args.grad_accum > 1 else ("exact-bs%d" % args.bs),
               "rows": rows}
    decisions = {}
    for seed in args.seeds:
        srows = [r for r in rows if r["seed"] == seed]
        if not srows:
            continue
        byR = {r["R"]: r for r in srows}
        dec = {"n_R": len(srows)}
        # E1 fidelity
        fid = [{"R": r["R"], "replica": r["final_val_loss"],
                "orig": ORIG_FINAL_SEED0.get(r["R"]),
                "diff": (round(r["final_val_loss"] - ORIG_FINAL_SEED0[r["R"]], 5)
                         if r["R"] in ORIG_FINAL_SEED0 else None)}
               for r in srows if r["R"] in ORIG_FINAL_SEED0]
        if seed == 0 and args.steps == 3000:
            dec["E1_replica_fidelity"] = fid
        # E2 final quality peak
        best_final = min(srows, key=lambda r: r["final_val_loss"])
        r_le3 = [r for r in srows if r["R"] <= 3]
        r_gt3 = [r for r in srows if r["R"] > 3]
        min_le3 = min(r["final_val_loss"] for r in r_le3) if r_le3 else None
        min_gt3 = min(r["final_val_loss"] for r in r_gt3) if r_gt3 else None
        dec["E2_final"] = {
            "best_R": best_final["R"], "best_val_loss": best_final["final_val_loss"],
            "peak_at_2_3": best_final["R"] in (2, 3),
            "min_val_loss_R_le3": min_le3, "min_val_loss_R_gt3": min_gt3,
            "margin_le3_better_than_gt3": (round(min_gt3 - min_le3, 5) if (min_le3 is not None and min_gt3 is not None) else None),
            "H_peak_final_supported": bool(best_final["R"] in (2, 3) and min_gt3 is not None and best_final["final_val_loss"] + 0.010 < min_gt3),
            "H_degrade_Rgt3_final_supported": bool(min_le3 is not None and min_gt3 is not None and min_le3 + 0.010 < min_gt3),
        }
        # E3 per-round readout peaks within each model R>=4
        e3 = []
        for r in srows:
            if r["R"] < 4:
                continue
            ce = r["rounds_ce"]
            acc = r["rounds_acc"]
            best_ce_r = r["best_round_by_ce"]
            best_acc_r = r["best_round_by_acc"]
            ce_gt3 = [ce[i] for i in range(len(ce)) if i + 1 > 3]
            min_gt3 = min(ce_gt3) if ce_gt3 else None
            acc_gt3 = [acc[i] for i in range(len(acc)) if i + 1 > 3]
            max_gt3 = max(acc_gt3) if acc_gt3 else None
            e3.append({"R": r["R"], "best_round_by_ce": best_ce_r, "best_round_by_acc": best_acc_r,
                       "ce_at_best": ce[best_ce_r - 1], "min_ce_after3": min_gt3,
                       "ce_peak23_clear": bool(best_ce_r in (2, 3) and min_gt3 is not None and ce[best_ce_r - 1] + 0.010 < min_gt3),
                       "acc_at_best": acc[best_acc_r - 1], "max_acc_after3": max_gt3,
                       "acc_peak23_clear": bool(best_acc_r in (2, 3) and max_gt3 is not None and acc[best_acc_r - 1] > max_gt3 + 0.005),
                       "rounds_ce": ce, "rounds_acc": acc})
        n_e3 = len(e3)
        n_ce_peak = sum(1 for x in e3 if x["ce_peak23_clear"])
        n_acc_peak = sum(1 for x in e3 if x["acc_peak23_clear"])
        dec["E3_readout"] = {"models_Rge4": e3, "n_models": n_e3,
                             "n_ce_peak23_clear": n_ce_peak, "n_acc_peak23_clear": n_acc_peak,
                             "H_readout_peak23_supported": bool(n_e3 > 0 and n_ce_peak >= (n_e3 + 1) // 2 and n_acc_peak >= (n_e3 + 1) // 2)}
        # E4 hidden periodicity signals per model R>=5 (need lag 1..4 for p=2/3)
        e4 = []
        for r in srows:
            if r["R"] < 5:
                continue
            pe = r["period_excess"]
            sig = {}
            for p in (2, 3):
                lv = pe.get("period%d_level_centered" % p)
                dl = pe.get("period%d_delta" % p)
                if lv and dl:
                    sig["period%d" % p] = {
                        "level_excess": lv["excess"], "delta_excess": dl["excess"],
                        "level_c": lv["c_p"], "delta_c": dl["d_p"],
                        "positive": bool(lv["excess"] >= 0.05 and lv["c_p"] > 0.30 and
                                         dl["excess"] >= 0.05 and dl["d_p"] > 0.20),
                    }
            e4.append({"R": r["R"], "lags_centered": r["hidden"].get("lags_centered"),
                       "delta_lags": r["hidden"].get("delta_lags"),
                       "lags_raw": r["hidden"].get("lags_raw"),
                       "period_signals": sig})
        n_e4 = len(e4)
        n_p2 = sum(1 for x in e4 if x["period_signals"].get("period2", {}).get("positive"))
        n_p3 = sum(1 for x in e4 if x["period_signals"].get("period3", {}).get("positive"))
        dec["E4_hidden_periodicity"] = {"models_Rge5": e4, "n_models": n_e4,
                                        "n_positive_period2": n_p2, "n_positive_period3": n_p3,
                                        "H_period2_supported": bool(n_e4 > 0 and n_p2 >= (n_e4 + 1) // 2),
                                        "H_period3_supported": bool(n_e4 > 0 and n_p3 >= (n_e4 + 1) // 2)}
        # E5 routing
        dec["E5_routing"] = {"applicable": False, "reason": "L0 dense FFN; no MoE/router; routing metric N/A"}
        # escalation trigger (pre-registered)
        need_escalate = bool(dec["E2_final"]["H_peak_final_supported"] or
                             dec["E2_final"]["H_degrade_Rgt3_final_supported"] or
                             dec["E3_readout"]["H_readout_peak23_supported"])
        dec["escalation_triggered_seed0"] = need_escalate if seed == 0 else None
        dec["overall_H_2_3_peak_or_Rgt3_degrade_supported"] = bool(
            dec["E2_final"]["H_peak_final_supported"] or dec["E2_final"]["H_degrade_Rgt3_final_supported"] or
            dec["E3_readout"]["H_readout_peak23_supported"] or
            dec["E4_hidden_periodicity"]["H_period2_supported"] or dec["E4_hidden_periodicity"]["H_period3_supported"])
        decisions["seed%d" % seed] = dec
    summary["decisions"] = decisions
    out_path = os.path.join(args.out_dir, "legacy_summary_%s.json" % args.run_label)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary, out_path


# ------------------------------------------------------------------ args / main
def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R-list", default="1,2,3,4,5,6,8,10",
                    help="comma R values; default pilot set {1,2,3,4,5,6,8,10}; full 1..10 = 1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-head", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=0)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1,
                    help="micro-batches per optimizer step; low-memory protocol: --bs 16 --grad-accum 2. Effective batch=bs*grad_accum (32) for both train & eval; full effective batch drawn once from rng then split (preserves data order/rng).")
    ap.add_argument("--pre", type=int, default=1)
    ap.add_argument("--post", type=int, default=1)
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--run-label", default="L0")
    ap.add_argument("--out-dir", default=os.path.join(ARCH, "legacy_loop_replica"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-mem-gate", action="store_true")
    ap.add_argument("--mem-cap-gb", type=float, default=12.0)
    ap.add_argument("--mem-margin-gb", type=float, default=0.75)
    ap.add_argument("--no-trace-check", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="CPU tiny self-test; no GPU, no real outputs")
    ap.add_argument("--mem-check-only", action="store_true", help="print memory gate projection for --R-list and exit (no CUDA/training)")
    ap.add_argument("--summarize-only", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    args.Rs = [int(x) for x in str(args.R_list).split(",") if x.strip()]
    args.seeds = [int(x) for x in str(args.seeds).split(",") if x.strip()]
    if args.smoke:
        args.R_list = "1,2,3,4,5,6"
        args.Rs = [1, 2, 3, 4, 5, 6]
        args.seeds = [0]
        args.steps = 8
        args.eval_every = 4
        args.val_batches = 2
        args.log_every = 2
        args.d_model = 64
        args.n_head = 2
        args.d_ff = 0
        args.seq = 32
        args.bs = 4
        args.warmup = 2
        args.run_label = "smoke"
        args.out_dir = os.path.join(ARCH, "legacy_loop_replica_smoke")
        args.device = "cpu"
        args.no_mem_gate = True
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = args.device
    os.makedirs(args.out_dir, exist_ok=True)
    say("legacy_loop_replica.py | out=%s | dev=%s | R=%s seeds=%s steps=%d smoke=%s"
        % (args.out_dir, dev, args.Rs, args.seeds, args.steps, args.smoke))
    say("nvidia-smi before: %s" % nvidia_used_mib())
    autocast_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if dev == "cuda" else contextlib.nullcontext
    if args.mem_check_only:
        for R in args.Rs:
            ok, gate = mem_gate(R, args.mem_cap_gb, args.mem_margin_gb)
            say("MEM-CHECK-ONLY R=%d ok=%s used=%.2fGB est_peak=%.2fGB margin=%.2fGB projected=%.2fGB cap=%.2fGB"
                % (R, ok, gate.get("used_gb", -1), gate.get("est_peak_alloc_gb", -1),
                   gate.get("margin_gb", -1), gate.get("projected_total_gb", -1), gate.get("cap_gb", -1)))
        return
    if args.smoke:
        # Self-test 1: trace equivalence + eval val_loss equivalence on copied RNG states.
        torch.manual_seed(0)
        np.random.seed(0)
        model, cfg = build_model(args, 4, "cpu")
        model.eval()
        data = TokenData()
        rng0 = np.random.default_rng(123)
        x, y = data.get_batch("val", args.bs, args.seq, rng0, "cpu")
        with torch.no_grad():
            loss_m = model(x, y)[0]
            hist, hfin = trace_hidden(model, x)
            loss_tr = model._logits_ce(hfin, y, 128)
        diff = abs(float(loss_m) - float(loss_tr))
        say("SMOKE trace-equiv: |model.forward - trace| = %.3e (must be tiny)" % diff)
        assert diff < 1e-6, "trace mismatch"
        rng_a = np.random.default_rng(777)
        rng_b = copy.deepcopy(rng_a)
        with torch.no_grad():
            v_orig = lm_train.evaluate(model, data, args.bs, args.seq, args.val_batches, "cpu", rng_a)
            v_ours = eval_with_rounds(model, data, args.bs, args.seq, args.val_batches, "cpu", rng_b, autocast_ctx)
        say("SMOKE eval-equiv: lm_train.evaluate=%.6f vs eval_with_rounds=%.6f (diff %.2e)"
            % (v_orig, v_ours["val_loss"], abs(v_orig - v_ours["val_loss"])))
        assert abs(v_orig - v_ours["val_loss"]) < 1e-5, "eval mismatch"
        assert rng_a.bit_generator.state == rng_b.bit_generator.state, "RNG consumption differs from original evaluate!"
        say("SMOKE RNG state identical after evaluate: True")
        say("SMOKE round readout CE=%s acc=%s | hidden lags_centered=%s | period_excess=%s"
            % ([r["ce"] for r in v_ours["rounds"]], [r["acc"] for r in v_ours["rounds"]],
               v_ours["hidden"].get("lags_centered"), v_ours["period_excess"]))
        del model
    status = []
    if not args.summarize_only:
        for seed in args.seeds:
            for R in args.Rs:
                try:
                    out, st = run_one(args, R, seed, dev, autocast_ctx)
                    status.append({"R": R, "seed": seed, "status": st,
                                   "final_val_loss": out["final_eval"]["val_loss"]})
                except MemoryError as e:
                    say("MEMORY GATE STOP at R=%d seed=%d: %s" % (R, seed, e))
                    status.append({"R": R, "seed": seed, "status": "refused_mem_gate"})
                    break
                except Exception as e:
                    say("ERROR R=%d seed=%d: %r" % (R, seed, e))
                    raise
            else:
                continue
            break
    summary, out_path = summarize(args)
    say("SUMMARY -> %s" % out_path)
    for seed, dec in summary["decisions"].items():
        say("  %s E1_fidelity=%s" % (seed, [(x["R"], x["diff"]) for x in dec.get("E1_replica_fidelity", [])]))
        say("  %s E2_final=%s" % (seed, {k: dec["E2_final"][k] for k in
                                        ("best_R", "best_val_loss", "H_peak_final_supported", "H_degrade_Rgt3_final_supported")}))
        e3 = dec["E3_readout"]
        say("  %s E3_readout: n_models=%d n_ce_peak23=%d n_acc_peak23=%d supported=%s"
            % (seed, e3["n_models"], e3["n_ce_peak23_clear"], e3["n_acc_peak23_clear"],
               e3["H_readout_peak23_supported"]))
        for x in e3["models_Rge4"]:
            say("      R=%d best_round_ce=%d (%s) acc=%d | ce=%s"
                % (x["R"], x["best_round_by_ce"], x["ce_peak23_clear"],
                   x["best_round_by_acc"], x["rounds_ce"]))
        e4 = dec["E4_hidden_periodicity"]
        say("  %s E4_hidden: n_models=%d p2=%d p3=%d supported p2=%s p3=%s"
            % (seed, e4["n_models"], e4["n_positive_period2"], e4["n_positive_period3"],
               e4["H_period2_supported"], e4["H_period3_supported"]))
        for x in e4["models_Rge5"]:
            say("      R=%d lags_centered=%s delta_lags=%s period_signals=%s"
                % (x["R"], x["lags_centered"], x["delta_lags"],
                   {k: (v["level_excess"], v["delta_excess"], v["positive"]) for k, v in x["period_signals"].items()}))
        say("  %s E5_routing=%s" % (seed, dec["E5_routing"]))
        say("  %s escalation_triggered_seed0=%s overall_H_supported=%s"
            % (seed, dec.get("escalation_triggered_seed0"), dec["overall_H_2_3_peak_or_Rgt3_degrade_supported"]))
    with open(os.path.join(args.out_dir, "legacy_run.log"), "a", encoding="utf-8") as f:
        f.write("\n".join(_LOG_LINES) + "\n")
    say("DONE")


if __name__ == "__main__":
    main()

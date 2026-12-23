"""5-06: sequence-level early exit on the existing #5d scaled early-exit models.

Whole-sequence early exit: at layer l < L-1, if a sequence-level confidence statistic
of exit-head logits over the evaluated positions P={8..62} is >= tau, the whole
sequence outputs layer-l exit-head logits and skips layers l+1..L-1. Active sequences
at each layer form a dense sub-batch (row gather by sequence only; no per-token
indices/masks), so an exited sequence costs zero compute in later layers.

Stages:
  analyze : full-depth layer logits on val/test -> per-layer sequence statistics ->
            val threshold selection per criterion -> test quality/exit layers/ECE ->
            online forward_seqlvl verification; pooled selection across seeds.
  bench   : FLOPs (FlopCounterMode) + wall-clock B=1/32/128 (eager_full / eager
            active_v2 token reference / seqlvl; optional default torch.compile
            variants if valid) at each seed's val-selected tau* for primary mean_conf.
  all     : analyze + bench.

Primary criterion (pre-registered in early_exit_seqlvl.md): mean_conf = mean over P of
max softmax at the layer's exit head. Secondary sensitivity criteria: min_conf,
margin_mean, last_conf. Threshold candidates are unique val stat values (+above max);
selection on val only: acc >= full_val_acc - tol, minimize avgL, tie higher acc then
larger tau. Pre-registration lives in early_exit_seqlvl.md (not edited by this file).
"""
import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit import EarlyExitLM, gen_lm
from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import (
    now_iso, sync, bench_variants, compare_logits, ece_binary, nll_temperature,
    eval_metrics_from_logits, active_metrics_from_outputs,
)

CRITERIA = ["mean_conf", "min_conf", "margin_mean", "last_conf"]
PRIMARY = "mean_conf"


def load_scaled(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                        d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    meta = {"path": path, "seed": ck.get("seed"), "d": cfg["d"], "L": cfg["L"],
            "n_heads": cfg["n_heads"], "d_ff": cfg["d_ff"], "T": cfg["T"],
            "n_params": int(sum(p.numel() for p in model.parameters()))}
    return model, meta


# ---------------------------------------------------------------- sequence-level forward
def seq_stat(logits, criterion, pe):
    """logits [n,T,V] -> [n] sequence-level statistic over eval positions pe."""
    lg = logits[:, pe, :].float()
    probs = F.softmax(lg, dim=-1)
    conf = probs.max(-1).values  # [n, |P|]
    if criterion == "mean_conf":
        return conf.mean(-1)
    if criterion == "min_conf":
        return conf.min(-1).values
    if criterion == "last_conf":
        return conf[:, -1]
    if criterion == "margin_mean":
        top2 = probs.topk(2, dim=-1).values
        return (top2[..., 0] - top2[..., 1]).mean(-1)
    raise ValueError(criterion)


@torch.no_grad()
def forward_seqlvl(model, idx, threshold, criterion=PRIMARY):
    """Whole-sequence early exit; dense active sub-batch per layer (sequence-row gather only)."""
    model.eval()
    B, T = idx.shape
    dev = idx.device
    L = model.L
    # idx has length T = full_T - 1 (63); evaluated target positions are i=8..full_T-2=62,
    # i.e. arange(8, T) here (55 positions); must match layer_arrays/offline definition.
    pe = torch.arange(8, T, device=dev)
    h = model.emb(idx) + model.pos(torch.arange(T, device=dev))[None]
    logits_out = torch.zeros(B, T, model.vocab, device=dev)
    exit_layer = torch.full((B,), L - 1, dtype=torch.long, device=dev)
    ar = torch.arange(B, device=dev)
    for l, blk in enumerate(model.blocks):
        h = blk(h)                                      # [na, T, D] active sequences only
        logits_a = model.exit_heads[l](model.ln_f(h))
        if l < L - 1:
            stat = seq_stat(logits_a, criterion, pe)    # [na]
            newly = stat >= threshold
            if bool(newly.any()):
                nr = ar[newly]
                logits_out[nr] = logits_a[newly]
                exit_layer[nr] = l
                keep = ~newly
                if not bool(keep.any()):
                    break
                ar = ar[keep]
                h = h[keep]
        else:
            logits_out[ar] = logits_a
            exit_layer[ar] = L - 1
    return logits_out, exit_layer


# ---------------------------------------------------------------- offline layer logits & sweeps
@torch.no_grad()
def full_layer_logits(model, X, bs, device):
    """[L,N,T,V] float32 CPU logits from forward_full for all layers (chunked)."""
    N = X.shape[0]
    outs = []
    for i in range(0, N, bs):
        lg, _ = model.forward_full(X[i:i + bs, :-1].contiguous())
        outs.append(lg.float().cpu())
    return torch.cat(outs, dim=1)


def layer_arrays(logits_all, X, types, T, criteria):
    """Per-layer per-sequence eval accuracy and sequence-level stats (numpy)."""
    L, N = int(logits_all.shape[0]), int(logits_all.shape[1])
    pe = torch.arange(8, T - 1)
    te = types[pe.numpy()]
    gold = X[:, 1:][:, pe].cpu()
    acc = np.zeros((L, N), np.float32)
    easy = np.zeros((L, N), np.float32)
    hard = np.zeros((L, N), np.float32)
    stats = {c: np.zeros((L - 1, N), np.float32) for c in criteria}
    for l in range(L):
        lg = logits_all[l][:, pe, :].float()
        probs = F.softmax(lg, dim=-1)
        conf = probs.max(-1).values
        pred = lg.argmax(-1)
        ok = pred == gold
        acc[l] = ok.float().mean(-1).numpy()
        easy[l] = ok[:, te == 0].float().mean(-1).numpy()
        hard[l] = ok[:, te == 1].float().mean(-1).numpy()
        if l < L - 1:
            for c in criteria:
                if c == "mean_conf":
                    stats[c][l] = conf.mean(-1).numpy()
                elif c == "min_conf":
                    stats[c][l] = conf.min(-1).values.numpy()
                elif c == "last_conf":
                    stats[c][l] = conf[:, -1].numpy()
                elif c == "margin_mean":
                    top2 = probs.topk(2, dim=-1).values
                    stats[c][l] = (top2[..., 0] - top2[..., 1]).mean(-1).numpy()
    return stats, acc, easy, hard


def apply_tau(stats, tau, L):
    """Exit layer per sequence for threshold tau (first layer with stat>=tau, else L-1)."""
    hit = stats.astype(np.float64) >= float(tau)
    any_hit = hit.any(axis=0)
    first = hit.argmax(axis=0)
    return np.where(any_hit, first, L - 1).astype(np.int64)


def sweep_thresholds(stats, acc, L):
    """Exact sweep over all unique stat thresholds; returns taus asc, mean avgL, val acc."""
    Lm, N = stats.shape
    flat = stats.astype(np.float64).reshape(-1)
    order = np.argsort(-flat, kind="stable")
    cur = np.full(N, L - 1, dtype=np.int64)
    acc_sum = float(acc[L - 1].sum())
    taus = [float(flat.max()) + 1e-4] if flat.size else [1.0]
    avgLs = [float(L)]
    accs = [acc_sum / N]
    i = 0
    while i < flat.size:
        v = flat[order[i]]
        j = i
        while j < flat.size and flat[order[j]] == v:
            k = int(order[j]); l = k // N; b = k % N
            if l < cur[b]:
                acc_sum += float(acc[l, b] - acc[cur[b], b])
                cur[b] = l
            j += 1
        taus.append(v)
        avgLs.append(float((cur + 1).mean()))
        accs.append(acc_sum / N)
        i = j
    return np.array(taus[::-1]), np.array(avgLs[::-1]), np.array(accs[::-1])


def sweep_thresholds_multi(stats_list, acc_list, L):
    """Pooled sweep across seeds: taus asc, mean avgL (equal weight), mean val acc."""
    vals, sids, layers, seqs = [], [], [], []
    for s, st in enumerate(stats_list):
        Lm, N = st.shape
        flat = st.astype(np.float64).reshape(-1)
        idx = np.arange(Lm * N)
        vals.append(flat)
        sids.append(np.full(Lm * N, s))
        layers.append(idx // N)
        seqs.append(idx % N)
    vals = np.concatenate(vals); sids = np.concatenate(sids)
    layers = np.concatenate(layers); seqs = np.concatenate(seqs)
    order = np.argsort(-vals, kind="stable")
    cur = [np.full(st.shape[1], L - 1, dtype=np.int64) for st in stats_list]
    acc_sums = [float(ac[L - 1].sum()) for ac in acc_list]
    Ns = [st.shape[1] for st in stats_list]
    taus = [float(vals.max()) + 1e-4] if vals.size else [1.0]
    avgLs = [float(L)]
    accs = [float(np.mean([a / n for a, n in zip(acc_sums, Ns)]))]
    i = 0
    while i < vals.size:
        v = vals[order[i]]
        j = i
        while j < vals.size and vals[order[j]] == v:
            k = int(order[j]); s = int(sids[k]); l = int(layers[k]); b = int(seqs[k])
            if l < cur[s][b]:
                acc_sums[s] += float(acc_list[s][l, b] - acc_list[s][cur[s][b], b])
                cur[s][b] = l
            j += 1
        taus.append(v)
        avgLs.append(float(np.mean([(c + 1).mean() for c in cur])))
        accs.append(float(np.mean([a / n for a, n in zip(acc_sums, Ns)])))
        i = j
    return np.array(taus[::-1]), np.array(avgLs[::-1]), np.array(accs[::-1])


def pick_from_sweep(taus, avgLs, accs, full_acc, tol):
    """Pick min-avgL threshold among val acc >= full-tol; tie higher acc then larger tau."""
    elig = np.where(accs >= full_acc - tol - 1e-12)[0]
    if elig.size == 0:
        idx = len(taus) - 1
        return {"tau": float(taus[idx]), "avgL": float(avgLs[idx]), "val_acc": float(accs[idx]),
                "n_candidates": int(len(taus)), "eligible": False, "fallback_all_last": True}
    best_avg = float(avgLs[elig].min())
    cand = elig[avgLs[elig] <= best_avg + 1e-12]
    max_acc = float(accs[cand].max())
    cand2 = cand[accs[cand] >= max_acc - 1e-12]
    idx = int(cand2[np.argmax(taus[cand2])])
    return {"tau": float(taus[idx]), "avgL": float(avgLs[idx]), "val_acc": float(accs[idx]),
            "n_candidates": int(len(taus)), "eligible": True, "fallback_all_last": False,
            "n_eligible": int(elig.size)}


def exit_metrics(acc, easy, hard, ex, L):
    N = len(ex); ar = np.arange(N)
    counts = np.bincount(ex, minlength=L).astype(int)
    return {
        "acc": float(acc[ex, ar].mean()), "easy": float(easy[ex, ar].mean()),
        "hard": float(hard[ex, ar].mean()), "avgL": float((ex + 1).mean()),
        "exit_counts": counts.tolist(), "exit_frac": (counts / N).tolist(),
    }


@torch.no_grad()
def online_eval(model, X, types, T, tau, criterion, chunk, device, L, n_bins=10):
    """Run forward_seqlvl over the split in chunks; returns metrics, ECE, outputs, exit layers."""
    N = X.shape[0]
    pe = torch.arange(8, T - 1)
    te = types[pe.numpy()]
    gold = X[:, 1:][:, pe].cpu()
    lgs, exs = [], []
    for i in range(0, N, chunk):
        lg, ex = forward_seqlvl(model, X[i:i + chunk, :-1].contiguous(), float(tau), criterion)
        lgs.append(lg.float().cpu()); exs.append(ex.cpu())
    lg = torch.cat(lgs, 0); ex = torch.cat(exs, 0)
    lg_pe = lg[:, pe, :]
    pred = lg_pe.argmax(-1)
    ok = pred == gold
    conf = torch.softmax(lg_pe, dim=-1).max(-1).values
    e = ece_binary(conf.numpy().ravel(), ok.numpy().ravel(), n_bins)
    counts = np.bincount(ex.numpy(), minlength=L).astype(int)
    m = {
        "acc": float(ok.float().mean()), "easy": float(ok[:, te == 0].float().mean()),
        "hard": float(ok[:, te == 1].float().mean()), "avgL": float((ex.float() + 1).mean()),
        "exit_counts": counts.tolist(), "exit_frac": (counts / N).tolist(),
    }
    ece = {"ece": e["ece"], "mce": e["mce"], "mean_conf": e["mean_conf"],
           "mean_acc": e["mean_acc"], "n": e["n"], "bins": e["bins"]}
    return m, ece, lg, ex


def ece_from_logits(logits_all, ex_np, X, types, T, n_bins=10):
    """Raw ECE at exit layers using offline full-layer logits."""
    N = int(logits_all.shape[1])
    pe = torch.arange(8, T - 1)
    gold = X[:, 1:][:, pe].cpu()
    ex = torch.tensor(ex_np, dtype=torch.long)
    ar = torch.arange(N)
    lg = logits_all[ex, ar][:, pe, :].float()
    pred = lg.argmax(-1)
    ok = pred == gold
    conf = torch.softmax(lg, dim=-1).max(-1).values
    e = ece_binary(conf.numpy().ravel(), ok.numpy().ravel(), n_bins)
    return {"ece": e["ece"], "mce": e["mce"], "mean_conf": e["mean_conf"],
            "mean_acc": e["mean_acc"], "n": e["n"], "bins": e["bins"]}, lg, gold, ok


def temperature_report(lg_val, gold_val, ok_val, lg_test, gold_test, ok_test, n_bins=10):
    """Fit a single temperature on val selected exit logits; report test ECE/NLL raw and scaled."""
    V = lg_val.shape[-1]
    fit = nll_temperature(lg_val.reshape(-1, V), gold_val.reshape(-1))
    T = float(fit["temperature"])
    out = {"temperature": T,
           "nll_val_raw": float(F.cross_entropy(lg_val.reshape(-1, V), gold_val.reshape(-1))),
           "nll_val_scaled": float(fit["nll_scaled"]),
           "nll_test_raw": float(F.cross_entropy(lg_test.reshape(-1, V), gold_test.reshape(-1)))}
    ev = torch.softmax(lg_val / T, dim=-1).max(-1).values
    et = torch.softmax(lg_test / T, dim=-1).max(-1).values
    evr = ece_binary(ev.numpy().ravel(), ok_val.numpy().ravel(), n_bins)
    etr = ece_binary(et.numpy().ravel(), ok_test.numpy().ravel(), n_bins)
    out.update({"ece_val_scaled": evr["ece"], "mce_val_scaled": evr["mce"],
                "ece_test_scaled": etr["ece"], "mce_test_scaled": etr["mce"],
                "mean_conf_test_scaled": etr["mean_conf"],
                "nll_test_scaled": float(F.cross_entropy(lg_test.reshape(-1, V) / T, gold_test.reshape(-1))),
                "bins_test_scaled": etr["bins"]})
    return out


# ---------------------------------------------------------------- analyze
def analyze_seed(model, meta, lab, Xval, types_val, Xtest, types_test,
                 logits_val, logits_test, vstats, vacc, veasy, vhard,
                 tstats, tacc, teas, thard, args, device):
    T, L = args.T, model.L
    Nval, Ntest = Xval.shape[0], Xtest.shape[0]
    full_val_acc = float(vacc[L - 1].mean())
    full_test_acc = float(tacc[L - 1].mean())
    full_ece_val, _, _, _ = ece_from_logits(logits_val, np.full(Nval, L - 1), Xval, types_val, T, args.n_bins)
    full_ece_test, _, _, _ = ece_from_logits(logits_test, np.full(Ntest, L - 1), Xtest, types_test, T, args.n_bins)
    r = {"meta": meta,
         "val_full": {"acc": full_val_acc, "easy": float(veasy[L - 1].mean()),
                      "hard": float(vhard[L - 1].mean()), "avgL": float(L)},
         "test_full": {"acc": full_test_acc, "easy": float(teas[L - 1].mean()),
                       "hard": float(thard[L - 1].mean()), "avgL": float(L)},
         "full_ece": {"val": full_ece_val, "test": full_ece_test},
         "criteria": {}}
    for crit in CRITERIA:
        taus, avgLs, accs = sweep_thresholds(vstats[crit], vacc, L)
        sel = pick_from_sweep(taus, avgLs, accs, full_val_acc, args.tol_pp / 100.0)
        ex_val = apply_tau(vstats[crit], sel["tau"], L)
        ex_test = apply_tau(tstats[crit], sel["tau"], L)
        val_m = exit_metrics(vacc, veasy, vhard, ex_val, L)
        test_m = exit_metrics(tacc, teas, thard, ex_test, L)
        test_m["quality_loss_pp"] = float((full_test_acc - test_m["acc"]) * 100.0)
        ece_test, lg_test_sel, gold_test, ok_test = ece_from_logits(logits_test, ex_test, Xtest, types_test, T, args.n_bins)
        c = {"tau_star": sel["tau"], "selection": sel, "val": val_m, "test": test_m,
             "ece": {"raw": ece_test}}
        if crit == PRIMARY:
            ece_val, lg_val_sel, gold_val, ok_val = ece_from_logits(logits_val, ex_val, Xval, types_val, T, args.n_bins)
            c["ece"]["raw_val"] = ece_val
            c["ece"]["temp"] = temperature_report(lg_val_sel, gold_val, ok_val,
                                                  lg_test_sel, gold_test, ok_test, args.n_bins)
            try:
                om, oe, lg_on, ex_on = online_eval(model, Xtest, types_test, T, sel["tau"], crit,
                                                    args.eval_bs, device, L, args.n_bins)
                off_ex = torch.tensor(ex_test, dtype=torch.long)
                same = ex_on == off_ex
                lg_off = logits_test[off_ex, torch.arange(Ntest)]
                diff = float((lg_on - lg_off).abs().max()) if lg_on.numel() else 0.0
                diff_same = float((lg_on[same] - lg_off[same]).abs().max()) if bool(same.any()) else 0.0
                mis_idx = (~same).nonzero().flatten().tolist()[:16]
                mis_details = []
                for i in mis_idx:
                    mis_details.append({
                        "seq": int(i), "offline_exit": int(ex_test[i]),
                        "online_exit": int(ex_on[i].item()),
                        "tau": float(sel["tau"]),
                        "stats_layers": [float(x) for x in tstats[crit][:, i]],
                    })
                c["online"] = {
                    "exit_layer_match_frac": float(same.float().mean()),
                    "exit_mismatch": int((~same).sum()),
                    "full_exit_match": bool(same.all()),
                    "logits_max_abs_diff_vs_offline": diff,
                    "logits_max_abs_diff_on_exit_matched": diff_same,
                    "mismatch_details": mis_details,
                    "metrics": om, "ece_raw": oe,
                    "acc_offline_vs_online_diff": abs(om["acc"] - test_m["acc"]),
                    "avgL_offline_vs_online_diff": abs(om["avgL"] - test_m["avgL"]),
                }
            except Exception as e:
                c["online"] = {"error": repr(e)[:1500], "traceback_tail": traceback.format_exc()[-2000:]}
        r["criteria"][crit] = c
        print(f"[s{lab}] {crit}: tau*={sel['tau']:.6f} val acc {val_m['acc']:.5f} avgL {val_m['avgL']:.3f} | "
              f"test acc {test_m['acc']:.5f} (loss {test_m['quality_loss_pp']:+.3f}pp) "
              f"easy {test_m['easy']:.4f} hard {test_m['hard']:.4f} avgL {test_m['avgL']:.3f} "
              f"exit_counts {test_m['exit_counts']} | ECE {ece_test['ece']:.5f}"
              + (f" | online exit_match {c['online'].get('exit_layer_match_frac')} "
                 f"logits_diff {c['online'].get('logits_max_abs_diff_vs_offline')}" if "online" in c else ""),
              flush=True)
    return r


def compute_pooled(cache, labels, Xval, types_val, Xtest, types_test, args):
    T = args.T
    L = int(cache[labels[0]]["L"])
    full_val_mean = float(np.mean([cache[l]["full_val_acc"] for l in labels]))
    full_test_mean = float(np.mean([cache[l]["full_test_acc"] for l in labels]))
    out = {"criterion": PRIMARY, "full_val_acc_mean": full_val_mean,
           "full_test_acc_mean": full_test_mean, "per_criterion": {}}
    for crit in CRITERIA:
        stats_list = [cache[l]["vstats"][crit] for l in labels]
        acc_list = [cache[l]["vacc"] for l in labels]
        taus, avgLs, accs = sweep_thresholds_multi(stats_list, acc_list, L)
        sel = pick_from_sweep(taus, avgLs, accs, full_val_mean, args.tol_pp / 100.0)
        per = {}
        accs_m, avgs, eces, eces_t, losses = [], [], [], [], []
        tau = sel["tau"]
        for lab in labels:
            c = cache[lab]
            ex_t = apply_tau(c["tstats"][crit], tau, L)
            ex_v = apply_tau(c["vstats"][crit], tau, L)
            tm = exit_metrics(c["tacc"], c["teas"], c["thard"], ex_t, L)
            vm = exit_metrics(c["vacc"], c["veasy"], c["vhard"], ex_v, L)
            tm["quality_loss_pp"] = float((c["full_test_acc"] - tm["acc"]) * 100.0)
            e, lgt, gt, okt = ece_from_logits(c["logits_test"], ex_t, Xtest, types_test, T, args.n_bins)
            ev, lgv, gv, okv = ece_from_logits(c["logits_val"], ex_v, Xval, types_val, T, args.n_bins)
            tr = temperature_report(lgv, gv, okv, lgt, gt, okt, args.n_bins)
            per[lab] = {"tau_star": tau, "val": vm, "test": tm, "ece_raw": e["ece"],
                        "ece_temp_val": tr["ece_test_scaled"], "temp": tr["temperature"]}
            accs_m.append(tm["acc"]); avgs.append(tm["avgL"]); eces.append(e["ece"])
            eces_t.append(tr["ece_test_scaled"]); losses.append(tm["quality_loss_pp"])
        out["per_criterion"][crit] = {
            "tau_star": tau, "selection": sel,
            "val_acc_mean": sel["val_acc"], "val_avgL_mean": sel["avgL"],
            "test_acc_mean": float(np.mean(accs_m)), "test_avgL_mean": float(np.mean(avgs)),
            "test_quality_loss_pp_mean": float((full_test_mean - np.mean(accs_m)) * 100.0),
            "test_ece_raw_mean": float(np.mean(eces)), "test_ece_temp_val_mean": float(np.mean(eces_t)),
            "per_seed": per,
        }
    return out


def analyze_all(models, labels, Xval, types_val, Xtest, types_test, args, device, out, save):
    out["models"] = {}
    cache = {}
    for path, lab in zip(models, labels):
        print(f"\n===== 5-06 analyze seed {lab}: {path} =====", flush=True)
        model, meta = load_scaled(path, device)
        logits_val = full_layer_logits(model, Xval, args.full_bs, device)
        logits_test = full_layer_logits(model, Xtest, args.full_bs, device)
        vstats, vacc, veasy, vhard = layer_arrays(logits_val, Xval, types_val, args.T, CRITERIA)
        tstats, tacc, teas, thard = layer_arrays(logits_test, Xtest, types_test, args.T, CRITERIA)
        r = analyze_seed(model, meta, lab, Xval, types_val, Xtest, types_test,
                         logits_val, logits_test, vstats, vacc, veasy, vhard,
                         tstats, tacc, teas, thard, args, device)
        out["models"][lab] = r
        cache[lab] = {"L": model.L, "vstats": vstats, "vacc": vacc, "veasy": veasy, "vhard": vhard,
                      "tstats": tstats, "tacc": tacc, "teas": teas, "thard": thard,
                      "logits_val": logits_val, "logits_test": logits_test,
                      "full_val_acc": r["val_full"]["acc"], "full_test_acc": r["test_full"]["acc"]}
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        save()
    out["pooled"] = compute_pooled(cache, labels, Xval, types_val, Xtest, types_test, args)
    pc = out["pooled"]["per_criterion"]
    print("\n[pooled] tau* / val acc / val avgL / test acc / test avgL / loss pp / ECE raw / ECE(Tval):", flush=True)
    for crit in CRITERIA:
        x = pc[crit]
        print(f"  {crit}: tau*={x['tau_star']:.6f} val {x['val_acc_mean']:.5f}/{x['val_avgL_mean']:.3f} "
              f"test {x['test_acc_mean']:.5f}/{x['test_avgL_mean']:.3f} loss {x['test_quality_loss_pp_mean']:+.3f}pp "
              f"ECE {x['test_ece_raw_mean']:.5f}/{x['test_ece_temp_val_mean']:.5f}", flush=True)
    del cache
    gc.collect()
    return out


# ---------------------------------------------------------------- bench
def _run_chunks_fn(fn, Xin, n, B=128):
    lgs, exs = [], []
    with torch.no_grad():
        for i in range(0, n, B):
            o = fn(Xin[i:i + B])
            if isinstance(o, tuple):
                lgs.append(o[0].float().cpu())
                if len(o) > 1 and o[1] is not None:
                    exs.append(o[1].cpu())
            else:
                lgs.append(o.float().cpu())
    lg = torch.cat(lgs, 0)
    ex = torch.cat(exs, 0) if exs and len(exs) == len(lgs) else None
    return lg, ex


def _make_compiled(fn, warm_input, warmup=2):
    info = {"ok": False, "seconds": None, "error": None, "warnings": []}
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
            info["error"] = repr(e)[:1600]
            info["traceback_tail"] = traceback.format_exc()[-2000:]
    info["seconds"] = round(time.time() - t0, 3)
    info["warnings"] = [str(x.message)[:300] for x in w][:4]
    return (cf if info["ok"] else None), info


def bench_all(out, args, device, save):
    labels = list(out.get("models", {}).keys())
    Xtest, types_test = gen_lm(args.test_n, T=args.T, seed=args.test_seed, device=device)
    N = Xtest.shape[0]
    Xin = Xtest[:, :-1].contiguous()
    Bs = [int(x) for x in args.bench_batches.split(",")]
    out["bench"] = {}
    for lab in labels:
        prim = out["models"][lab]["criteria"][PRIMARY]
        tau = float(prim["tau_star"])
        model, meta = load_scaled(out["models"][lab]["meta"]["path"], device)
        r = {"seed": lab, "tau": tau, "criterion": PRIMARY,
             "test_quality": {"acc": prim["test"]["acc"], "avgL": prim["test"]["avgL"],
                              "quality_loss_pp": prim["test"]["quality_loss_pp"],
                              "exit_counts": prim["test"]["exit_counts"]}}
        print(f"\n===== 5-06 bench seed {lab}: tau*={tau:.6f} =====", flush=True)

        # ---- FLOPs (FlopCounterMode, B=64) ----
        from torch.utils.flop_counter import FlopCounterMode
        nf = min(args.flops_batch, N)
        Xf = Xin[:nf].contiguous()
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                forward_full_fast(model, Xf)
            f_full = float(fc.get_total_flops())
            with FlopCounterMode(display=False) as fc:
                forward_active_v2(model, Xf, 0.5)
            f_tok = float(fc.get_total_flops())
            with FlopCounterMode(display=False) as fc:
                _lgs, ex_f = forward_seqlvl(model, Xf, tau, PRIMARY)
            f_seq = float(fc.get_total_flops())
        ex_f = ex_f.cpu().numpy()
        counts_f = np.bincount(ex_f, minlength=model.L).astype(int)
        r["flops"] = {
            "counter": "FlopCounterMode (matmul/addmm/bmm/SDPA only; excludes elementwise/norm/softmax/exit-criteria/CE)",
            "batch": int(nf), "threshold": 0.5, "seqlvl_tau": tau, "criterion": PRIMARY,
            "full_mflops_per_seq": f_full / nf / 1e6,
            "token_active_v2_mflops_per_seq": f_tok / nf / 1e6,
            "seqlvl_mflops_per_seq": f_seq / nf / 1e6,
            "seqlvl_vs_full_ratio": f_seq / f_full,
            "token_active_v2_vs_full_ratio": f_tok / f_full,
            "seqlvl_saved_pct": (1.0 - f_seq / f_full) * 100.0,
            "seqlvl_avgL_batch": float((ex_f + 1).mean()),
            "seqlvl_exit_counts_batch": counts_f.tolist(),
            "seqlvl_exit_frac_batch": (counts_f / nf).tolist(),
        }
        print(f"[bench s{lab}] FLOPs MFLOPs/seq full {r['flops']['full_mflops_per_seq']:.2f} "
              f"token_active_v2 {r['flops']['token_active_v2_mflops_per_seq']:.2f} "
              f"seqlvl {r['flops']['seqlvl_mflops_per_seq']:.2f} "
              f"(seq/full {r['flops']['seqlvl_vs_full_ratio']:.3f}, avgL_batch {r['flops']['seqlvl_avgL_batch']:.2f})", flush=True)

        # ---- variants: eager + optional default compiled ----
        fns = {
            "eager_full": lambda z: forward_full_fast(model, z),
            "eager_active_v2": lambda z: forward_active_v2(model, z, 0.5),
            "seqlvl": lambda z: forward_seqlvl(model, z, tau, PRIMARY),
        }
        kinds = {"eager_full": "full", "eager_active_v2": "token", "seqlvl": "seqlvl"}
        compile_info = {}
        if args.compile and N >= 128:
            warm = Xin[:128].contiguous()
            ncb = min(256, (N // 128) * 128)
            ref_full, _ = _run_chunks_fn(lambda z: forward_full_fast(model, z), Xin, ncb, 128)
            ref_act, ref_act_ex = _run_chunks_fn(lambda z: forward_active_v2(model, z, 0.5), Xin, ncb, 128)
            ref_seq, ref_seq_ex = _run_chunks_fn(lambda z: forward_seqlvl(model, z, tau, PRIMARY), Xin, ncb, 128)
            specs = [
                ("compiled_full", "full", lambda z: forward_full_fast(model, z)),
                ("compiled_active_v2", "token", lambda z: forward_active_v2(model, z, 0.5)),
                ("compiled_seqlvl", "seqlvl", lambda z: forward_seqlvl(model, z, tau, PRIMARY)),
            ]
            for name, kind, fn in specs:
                cf, info = _make_compiled(fn, warm, warmup=2)
                try:
                    if cf is not None:
                        o_lg, o_ex = _run_chunks_fn(cf, Xin, ncb, 128)
                        if kind == "full":
                            cmp = compare_logits(ref_full, o_lg)
                            m = eval_metrics_from_logits(o_lg, Xtest[:ncb], types_test, args.T)
                            rm = eval_metrics_from_logits(ref_full, Xtest[:ncb], types_test, args.T)
                            valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3
                                         and cmp.get("argmax_match_frac", 0) >= 0.999
                                         and abs(m["acc"] - rm["acc"]) <= 0.001)
                            info["correctness"] = {"vs": "eager_full", "logits": cmp, "metrics": m,
                                                   "ref_acc": rm["acc"], "valid": valid}
                        elif kind == "token":
                            cmp = compare_logits(ref_act, o_lg)
                            em = float((o_ex == ref_act_ex).float().mean())
                            m = active_metrics_from_outputs(o_lg, o_ex, Xtest[:ncb], types_test, args.T, model.L)
                            rm = active_metrics_from_outputs(ref_act, ref_act_ex, Xtest[:ncb], types_test, args.T, model.L)
                            valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3
                                         and cmp.get("argmax_match_frac", 0) >= 0.999 and em >= 0.99
                                         and abs(m["acc"] - rm["acc"]) <= 0.001)
                            info["correctness"] = {"vs": "eager_active_v2", "logits": cmp, "exit_layer_match": em,
                                                   "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                        else:
                            cmp = compare_logits(ref_seq, o_lg)
                            em = float((o_ex == ref_seq_ex).float().mean())
                            m = eval_metrics_from_logits(o_lg, Xtest[:ncb], types_test, args.T)
                            rm = eval_metrics_from_logits(ref_seq, Xtest[:ncb], types_test, args.T)
                            valid = bool(cmp.get("shape_ok") and cmp.get("max_abs_diff", 9) <= 1e-3
                                         and cmp.get("argmax_match_frac", 0) >= 0.999 and em >= 0.99
                                         and abs(m["acc"] - rm["acc"]) <= 0.001)
                            info["correctness"] = {"vs": "eager_seqlvl", "logits": cmp, "exit_layer_match": em,
                                                   "metrics": m, "ref_acc": rm["acc"], "valid": valid}
                        if valid:
                            fns[name] = cf
                            kinds[name] = kind
                        else:
                            print(f"[bench s{lab}] DROP {name}: correctness gate failed "
                                  f"{json.dumps(info['correctness'])[:300]}", flush=True)
                except Exception as e:
                    info["correctness"] = {"error": repr(e)[:1200], "valid": False}
                    print(f"[bench s{lab}] DROP {name}: runtime error {e!r}", flush=True)
                compile_info[name] = info
                print(f"[bench s{lab}] compile {name}: ok={info['ok']} {info['seconds']}s "
                      f"valid={info.get('correctness', {}).get('valid')} err={str(info.get('error'))[:140]}", flush=True)
        r["compile"] = compile_info

        # ---- timing ----
        r["B"] = {}
        for B in Bs:
            n_time = args.n_time if B >= 32 else args.n_time_small
            reps = args.reps if B >= 32 else args.reps_small
            b = bench_variants(fns, Xin, B, n_time=n_time, reps=reps, warmup=args.warmup)
            ms = b["ms_per_seq"]
            full_names = [n for n in ms if kinds[n] == "full"]
            seq_names = [n for n in ms if kinds[n] == "seqlvl"]
            tok_names = [n for n in ms if kinds[n] == "token"]
            sp = {}
            if full_names:
                bf = min(full_names, key=lambda n: ms[n])
                sp.update({"best_full_name": bf, "best_full_ms": ms[bf]})
                if seq_names:
                    bs = min(seq_names, key=lambda n: ms[n])
                    sp.update({"best_seqlvl_name": bs, "best_seqlvl_ms": ms[bs],
                               "seqlvl_speedup_vs_best_full": ms[bf] / ms[bs]})
                if tok_names:
                    bt = min(tok_names, key=lambda n: ms[n])
                    sp.update({"best_token_name": bt, "best_token_ms": ms[bt],
                               "token_speedup_vs_best_full": ms[bf] / ms[bt]})
                if "eager_full" in ms and "seqlvl" in ms:
                    sp["eager_speedup_full_over_seqlvl"] = ms["eager_full"] / ms["seqlvl"]
            b["speedups"] = sp
            r["B"][f"B{B}"] = {"timing": b, "variants": {n: kinds[n] for n in ms}}
            print(f"[bench s{lab}] B{B} " + " ".join(f"{k}={v:.4f}" for k, v in ms.items())
                  + (" | " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in sp.items()) if sp else ""),
                  flush=True)
        out["bench"][lab] = r
        save()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out["summary"] = summarize(out, Bs)
    save()
    return out


def summarize(out, Bs):
    labels = list(out.get("bench", {}).keys())
    per_B = {}
    for B in Bs:
        key = f"B{B}"
        rows = {}
        variants = set()
        for lab in labels:
            br = out["bench"][lab]
            if key not in br.get("B", {}):
                continue
            t = br["B"][key]["timing"]
            rows[lab] = {"ms_per_seq": t["ms_per_seq"], "speedups": t.get("speedups", {}),
                         "peak_alloc_mib": t.get("peak_alloc_mib", {})}
            variants.update(t["ms_per_seq"].keys())
        if not rows:
            continue
        vmean = {v: float(np.mean([rows[l]["ms_per_seq"][v] for l in rows if v in rows[l]["ms_per_seq"]]))
                 for v in sorted(variants)}
        ssv = [r["speedups"].get("seqlvl_speedup_vs_best_full") for r in rows.values()
               if r["speedups"].get("seqlvl_speedup_vs_best_full") is not None]
        tkv = [r["speedups"].get("token_speedup_vs_best_full") for r in rows.values()
               if r["speedups"].get("token_speedup_vs_best_full") is not None]
        per_B[key] = {
            "per_seed": rows, "variant_mean_ms": vmean, "n_seeds": len(rows),
            "n_seeds_with_seqlvl_speedup": len(ssv),
            "seqlvl_speedup_vs_best_full_mean": float(np.mean(ssv)) if ssv else None,
            "seqlvl_speedup_vs_best_full_min": float(np.min(ssv)) if ssv else None,
            "seqlvl_speedup_vs_best_full_max": float(np.max(ssv)) if ssv else None,
            "all_seeds_seqlvl_faster_than_best_full": bool(ssv and all(s > 1.0 for s in ssv)),
            "any_seed_seqlvl_faster_than_best_full": bool(any(s > 1.0 for s in ssv)),
            "n_seeds_with_token_speedup": len(tkv),
            "token_speedup_vs_best_full_mean": float(np.mean(tkv)) if tkv else None,
            "token_speedup_vs_best_full_min": float(np.min(tkv)) if tkv else None,
            "token_speedup_vs_best_full_max": float(np.max(tkv)) if tkv else None,
        }
    flops = {lab: out["bench"][lab].get("flops", {}) for lab in labels}
    qual = {}
    for lab in out.get("models", {}):
        c = out["models"][lab]["criteria"][PRIMARY]
        qual[lab] = {"tau_star": c["tau_star"], "test_acc": c["test"]["acc"],
                     "test_full_acc": out["models"][lab]["test_full"]["acc"],
                     "quality_loss_pp": c["test"]["quality_loss_pp"],
                     "avgL": c["test"]["avgL"], "exit_counts": c["test"]["exit_counts"],
                     "ece_raw": c["ece"]["raw"]["ece"],
                     "ece_temp_val": c["ece"]["temp"]["ece_test_scaled"]}
    return {"criterion": PRIMARY, "per_B": per_B, "flops": flops, "quality": qual,
            "quality_ok_all_seeds": bool(qual and all(q["quality_loss_pp"] <= 0.5 for q in qual.values())),
            "all_seeds_flops_lt_full": bool(flops and all(v.get("seqlvl_vs_full_ratio", 9) < 1.0 for v in flops.values()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["analyze", "bench", "all"], default="all")
    ap.add_argument("--models", default=",".join(os.path.join(HERE, f"exit_scaled_s{i}.pt") for i in (0, 1, 2)))
    ap.add_argument("--seed_labels", default="0,1,2")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--val_n", type=int, default=2000)
    ap.add_argument("--val_seed", type=int, default=303)
    ap.add_argument("--test_n", type=int, default=2000)
    ap.add_argument("--test_seed", type=int, default=202)
    ap.add_argument("--tol_pp", type=float, default=0.5)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--full_bs", type=int, default=100)
    ap.add_argument("--eval_bs", type=int, default=256)
    ap.add_argument("--bench_batches", default="1,32,128")
    ap.add_argument("--flops_batch", type=int, default=64)
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--n_time_small", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--reps_small", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action="store_true", help="bench stage: reuse analysis from existing --out")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_seqlvl.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    paths = [x.strip() for x in args.models.split(",") if x.strip()]
    labels = [x.strip() for x in args.seed_labels.split(",") if x.strip()]
    assert len(paths) == len(labels), "models/seed_labels mismatch"
    out = {"meta": {"script": os.path.basename(__file__), "started": now_iso(), "argv": sys.argv,
                    "torch": torch.__version__, "device": str(device),
                    "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                    "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
                    "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR")},
           "config": vars(args), "criterion_primary": PRIMARY, "criteria": CRITERIA,
           "models": {}, "pooled": None}

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    if device.type == "cuda":
        print(f"[seqlvl] device={torch.cuda.get_device_name(0)}; alloc used before start: "
              f"{(torch.cuda.memory_allocated() / 2**20):.1f} MiB", flush=True)
    Xval, types_val = gen_lm(args.val_n, T=args.T, seed=args.val_seed, device=str(device))
    Xtest, types_test = gen_lm(args.test_n, T=args.T, seed=args.test_seed, device=str(device))

    existing_ok = False
    if args.stage == "bench" and args.resume and os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            if old.get("models") and old.get("pooled") is not None:
                out = old
                out["meta"]["resumed_for_bench"] = now_iso()
                out["meta"]["argv"] = sys.argv
                existing_ok = True
                print(f"[seqlvl] reused analysis from {args.out} ({len(out['models'])} seeds)", flush=True)
            else:
                print("[seqlvl] existing JSON lacks analysis; will run analyze", flush=True)
        except Exception as e:
            print(f"[seqlvl] failed to load {args.out}: {e!r}; will run analyze", flush=True)

    if args.stage in ("analyze", "all") or not existing_ok:
        analyze_all(paths, labels, Xval, types_val, Xtest, types_test, args, device, out, save)
        save()
        print(f"[seqlvl] analysis saved to {args.out}", flush=True)

    if args.stage in ("bench", "all"):
        bench_all(out, args, device, save)
        print(f"\n[seqlvl] bench saved to {args.out}", flush=True)
        for key, s in out.get("summary", {}).get("per_B", {}).items():
            print(f"SUMMARY {key}: n={s['n_seeds']} seqlvl speedup vs best full mean={s['seqlvl_speedup_vs_best_full_mean']} "
                  f"min={s['seqlvl_speedup_vs_best_full_min']} max={s['seqlvl_speedup_vs_best_full_max']} "
                  f"all>1={s['all_seeds_seqlvl_faster_than_best_full']} | token speedup mean={s['token_speedup_vs_best_full_mean']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

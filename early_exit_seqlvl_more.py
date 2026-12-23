"""5-06 follow-up robustness/boundary study (items 1,2,3,4,5; prereg in early_exit_seqlvl_more.md).

Sections / stages:
  analyze    : (1) difficulty stratification + slowest-token mechanism + hard-fraction
               stratified resampling for existing exit_scaled_s0/1/2; (2) OOD test seeds
               999/777 with fixed val-selected tau*; (3) zero-shot T in {32,48,64,65,66,67}
               (+ T=80 not-runnable record); (5) optional hard_mean_conf (mean over hard
               positions only). Offline full-layer stats + online forward_seqlvl verification.
  train_hard : (4) train ONE 7.94M model (seed 0, 1600 steps, same recipe) on the harder
               4-term / 74.5%-hard generator; save exit_seqlvl_hard_s0.pt. No tuning.
  hard_eval  : (4) eval hard-pilot: full / seqlvl (val-selected tau*) / token active_v2@0.5,
               quality, avgL, exit distribution, ECE, FLOPs; convergence/verdict.
  all        : analyze + (train_hard if checkpoint missing) + hard_eval.

Pre-registered in early_exit_seqlvl_more.md (2026-12-23 08:03, before any run). Shared GPU is
allowed for this small model; no wall-clock primary claims in this follow-up (FLOPs only).
"""
import argparse
import gc
import json
import math
import os
import random
import subprocess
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

from early_exit import EarlyExitLM, gen_lm, mean_exit_ce
from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import (
    now_iso, sync, eval_metrics_from_logits, active_metrics_from_outputs,
    ece_binary, nll_temperature,
)
from early_exit_seqlvl import (
    load_scaled, full_layer_logits, apply_tau, sweep_thresholds, pick_from_sweep,
    exit_metrics, forward_seqlvl, online_eval, ece_from_logits, temperature_report,
)

PRIMARY = "mean_conf"
CRIT = ["mean_conf", "hard_mean_conf"]
TRAIN_T = 64


# ---------------------------------------------------------------- generators
def gen_hard_lm(n, T=64, vocab=10, seed=0, device="cpu"):
    """Harder task (pre-registered): prefix 8 random; for i=7..T-2:
    i%4==0 -> easy (x[i]+1)%10; else hard (x[i-1]+x[i-3]+x[i-5]+x[i-7])%10.
    types: 0=easy if i%4==0 else 1=hard (target position i -> x[i+1])."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T), dtype=np.int64)
    x[:, :8] = rng.integers(0, vocab, size=(n, 8))
    for i in range(7, T - 1):
        if i % 4 == 0:
            x[:, i + 1] = (x[:, i] + 1) % vocab
        else:
            x[:, i + 1] = (x[:, i - 1] + x[:, i - 3] + x[:, i - 5] + x[:, i - 7]) % vocab
    types = np.array([0 if i % 4 == 0 else 1 for i in range(T - 1)], dtype=np.int64)
    return torch.tensor(x, dtype=torch.long, device=device), types


# ---------------------------------------------------------------- stats / helpers
def layer_stats(logits_all, X, types, T, criteria=("mean_conf", "hard_mean_conf")):
    """[L,N,T,V] logits -> per-seq per-layer accuracy + sequence stats + per-token conf/ok."""
    L, N = int(logits_all.shape[0]), int(logits_all.shape[1])
    pe = torch.arange(8, T - 1)
    te = types[pe.numpy()]
    gold = X[:, 1:][:, pe].cpu()
    P = len(pe)
    acc = np.zeros((L, N), np.float32)
    easy = np.zeros((L, N), np.float32)
    hard = np.zeros((L, N), np.float32)
    conf_all = np.zeros((L, N, P), np.float32)
    ok_all = np.zeros((L, N, P), bool)
    stats = {c: np.zeros((L - 1, N), np.float32) for c in criteria}
    for l in range(L):
        lg = logits_all[l][:, pe, :].float()
        probs = F.softmax(lg, dim=-1)
        conf = probs.max(-1).values
        pred = lg.argmax(-1)
        ok = pred == gold
        conf_all[l] = conf.numpy()
        ok_all[l] = ok.numpy()
        acc[l] = ok.float().mean(-1).numpy()
        easy[l] = ok[:, te == 0].float().mean(-1).numpy()
        hard[l] = ok[:, te == 1].float().mean(-1).numpy()
        if l < L - 1:
            for c in criteria:
                if c == "mean_conf":
                    stats[c][l] = conf.mean(-1).numpy()
                elif c == "hard_mean_conf":
                    stats[c][l] = conf[:, te == 1].mean(-1).numpy()
                elif c == "easy_mean_conf":
                    stats[c][l] = conf[:, te == 0].mean(-1).numpy()
                else:
                    raise ValueError(c)
    return stats, acc, easy, hard, conf_all, ok_all


@torch.no_grad()
def run_seqlvl_split(model, X, tau, criterion=PRIMARY, chunk=100):
    lgs, exs = [], []
    for i in range(0, X.shape[0], chunk):
        lg, ex = forward_seqlvl(model, X[i:i + chunk, :-1].contiguous(), float(tau), criterion)
        lgs.append(lg.float().cpu())
        exs.append(ex.cpu())
    return torch.cat(lgs, 0), torch.cat(exs, 0)


@torch.no_grad()
def run_active_v2(model, X, thr=0.5, chunk=256):
    lgs, exs = [], []
    for i in range(0, X.shape[0], chunk):
        lg, ex = forward_active_v2(model, X[i:i + chunk, :-1].contiguous(), float(thr))
        lgs.append(lg.float().cpu())
        exs.append(ex.cpu())
    return torch.cat(lgs, 0), torch.cat(exs, 0)


def token_metrics(lg, ex, X, types, T, L):
    pe = torch.arange(8, T - 1)
    te = types[pe.numpy()]
    gold = X[:, 1:][:, pe].cpu()
    ok = lg[:, pe, :].float().argmax(-1).cpu() == gold
    exf = ex[:, pe].float() + 1.0
    return {
        "acc": float(ok.float().mean()), "easy": float(ok[:, te == 0].float().mean()),
        "hard": float(ok[:, te == 1].float().mean()),
        "avg_layers_eval": float(exf.mean()), "avg_layers_all": float((ex.float() + 1.0).mean()),
        "frac_exit_before_last": float((ex < L - 1).float().mean()),
        "per_seq_mean_eval": exf.mean(-1).numpy(), "per_seq_max_eval": exf.max(-1).values.numpy(),
        "per_seq_mean_all": (ex.float() + 1.0).mean(-1).numpy(),
    }


def ece_from_arrays(conf_all, ok_all, ex):
    N = len(ex)
    ar = np.arange(N)
    conf = conf_all[ex, ar].reshape(-1)
    ok = ok_all[ex, ar].reshape(-1)
    return ece_binary(conf, ok, 10)


def ece_from_pe_logits(lg_pe, gold, temp=1.0):
    lg = lg_pe.float() / float(temp)
    conf = F.softmax(lg, dim=-1).max(-1).values
    ok = lg.argmax(-1) == gold
    return ece_binary(conf.numpy().ravel(), ok.numpy().ravel(), 10)


def gather_exit_logits(logits_all, ex, X, types, T):
    pe = torch.arange(8, T - 1)
    gold = X[:, 1:][:, pe].cpu()
    N = len(ex)
    ar = torch.arange(N)
    lg = logits_all[torch.tensor(ex, dtype=torch.long), ar][:, pe, :].float()
    ok = lg.argmax(-1) == gold
    return lg, gold, ok


def seq_metrics_arrays(at, et, ht, ex, L, full_acc):
    m = exit_metrics(at, et, ht, ex, L)
    m["quality_loss_pp"] = float((full_acc - m["acc"]) * 100.0)
    return m


# ================================================================ item 1: stratification
def build_strata(lab, st, at, et, ht, conft, okt, ex, tau, token, L, te, X):
    N = len(ex)
    ar = np.arange(N)
    hard_m = te == 1
    easy_m = te == 0
    P = int(hard_m.sum() + easy_m.sum())
    k0_hard = (~okt[0][:, hard_m]).sum(-1).astype(int)
    k0_easy = (~okt[0][:, easy_m]).sum(-1).astype(int)
    e0_all = (~okt[0]).sum(-1).astype(int)
    l0_hard_conf = conft[0][:, hard_m].mean(-1)
    l0_mean_conf = conft[0].mean(-1)
    full_acc_seq = at[L - 1]
    seq_acc = at[ex, ar]
    seq_easy = et[ex, ar]
    seq_hard = ht[ex, ar]
    seq_ok = okt[ex, ar]                       # [N,P] at selected exit layer
    seq_avgL = (ex + 1.0)
    # oracle earliest correct per token
    any_ok = okt.any(0)
    e = np.where(any_ok, okt.argmax(0), L - 1)  # [N,P]
    token_oracle = 1.0 + float(e.mean())          # 1-based layers (exit at e+1)
    slowest = e.max(-1)
    seq_oracle = 1.0 + float(slowest.mean())
    frac_any_err0 = float((~okt[0].all(-1)).mean())
    # token-level active_v2 per-seq layers
    tok_mean_eval = token["per_seq_mean_eval"]
    tok_max_eval = token["per_seq_max_eval"]
    tok_mean_all = token["per_seq_mean_all"]

    def sub(mask, name):
        n = int(mask.sum())
        if n == 0:
            return {"name": name, "n": 0}
        exm = ex[mask]
        cnt = np.bincount(exm, minlength=L).astype(int).tolist()
        lo = float(seq_acc[mask].mean())
        return {
            "name": name, "n": n,
            "k0_hard_mean": float(k0_hard[mask].mean()),
            "e0_all_mean": float(e0_all[mask].mean()),
            "layer0_all": float(okt[0][mask].mean()), "layer0_easy": float(okt[0][mask][:, easy_m].mean()),
            "layer0_hard": float(okt[0][mask][:, hard_m].mean()),
            "layer0_hard_conf_mean": float(l0_hard_conf[mask].mean()),
            "full_acc": float(full_acc_seq[mask].mean()),
            "seq_acc": lo, "seq_loss_pp": float((full_acc_seq[mask].mean() - lo) * 100.0),
            "seq_easy": float(seq_easy[mask].mean()), "seq_hard": float(seq_hard[mask].mean()),
            "seq_avgL": float(seq_avgL[mask].mean()),
            "exit_counts": cnt,
            "token_active_avgL_eval": float(tok_mean_eval[mask].mean()),
            "token_active_avgL_all": float(tok_mean_all[mask].mean()),
            "token_slowest_token_layer_eval": float(tok_max_eval[mask].mean()),
            "slowest_oracle_layer": float(1.0 + slowest[mask].mean()),
        }

    # deterministic pre-registered orderings
    order_k = np.lexsort((ar, l0_mean_conf, -k0_hard))
    order_e = np.lexsort((ar, l0_mean_conf, -e0_all))
    q25 = max(1, N // 4)
    q50 = max(1, N // 2)
    m_top25_k = np.zeros(N, bool); m_top25_k[order_k[:q25]] = True
    m_top50_k = np.zeros(N, bool); m_top50_k[order_k[:q50]] = True
    m_bot25_k = np.zeros(N, bool); m_bot25_k[order_k[-q25:]] = True
    m_top25_e = np.zeros(N, bool); m_top25_e[order_e[:q25]] = True
    m_top50_e = np.zeros(N, bool); m_top50_e[order_e[:q50]] = True
    m_ex0 = ex == 0
    m_ex1 = ex == 1
    m_exge2 = ex >= 2
    m_l0all = okt[0].all(-1)
    m_l0err = ~m_l0all

    strata = {
        "all": sub(np.ones(N, bool), "all"),
        "hardest_top25_k0_hard": sub(m_top25_k, "hardest_top25_k0_hard"),
        "hardest_top50_k0_hard": sub(m_top50_k, "hardest_top50_k0_hard"),
        "easiest_top25_k0_hard": sub(m_bot25_k, "easiest_top25_k0_hard"),
        "hardest_top25_e0_all": sub(m_top25_e, "hardest_top25_e0_all"),
        "hardest_top50_e0_all": sub(m_top50_e, "hardest_top50_e0_all"),
        "layer0_all_correct": sub(m_l0all, "layer0_all_correct"),
        "layer0_has_error": sub(m_l0err, "layer0_has_error"),
        "exit_layer0": sub(m_ex0, "exit_layer0"),
        "exit_layer1": sub(m_ex1, "exit_layer1"),
        "exit_layer_ge2": sub(m_exge2, "exit_layer_ge2"),
    }
    # layer accuracy easy/hard/all (val/test not needed here)
    mech = {
        "hard_positions": int(hard_m.sum()), "easy_positions": int(easy_m.sum()),
        "P_positions": P, "hard_fraction": float(hard_m.mean()),
        "layer_all_acc": [float(x.mean()) for x in at],
        "layer_easy_acc": [float(x.mean()) for x in et],
        "layer_hard_acc": [float(x.mean()) for x in ht],
        "k0_hard_mean": float(k0_hard.mean()), "k0_hard_quantiles": [float(q) for q in np.percentile(k0_hard, [0, 25, 50, 75, 100])],
        "k0_hard_hist": np.bincount(k0_hard, minlength=28).tolist(),
        "e0_all_mean": float(e0_all.mean()), "e0_all_quantiles": [float(q) for q in np.percentile(e0_all, [0, 25, 50, 75, 100])],
        "layer0_all_correct_frac": float(okt[0].all(-1).mean()),
        "any_layer0_error_frac": frac_any_err0,
        "layer0_easy_acc": float(okt[0][:, easy_m].mean()), "layer0_hard_acc": float(okt[0][:, hard_m].mean()),
        "layer0_easy_conf_mean": float(conft[0][:, easy_m].mean()), "layer0_hard_conf_mean": float(conft[0][:, hard_m].mean()),
        "layer0_all_conf_mean": float(conft[0].mean()),
        "layer0_wrong_hard_conf_mean": float(conft[0][:, hard_m][~okt[0][:, hard_m]].mean()) if (~okt[0][:, hard_m]).any() else None,
        "layer0_right_hard_conf_mean": float(conft[0][:, hard_m][okt[0][:, hard_m]].mean()) if okt[0][:, hard_m].any() else None,
        "token_oracle_avgL": token_oracle, "seq_oracle_avgL": seq_oracle,
        "frac_seq_requires_gt1_layer": float((slowest > 0).mean()),
        "frac_seq_requires_ge2_layers": float((slowest >= 1).mean()),
        "seq_actual_avgL": float(seq_avgL.mean()),
        "token_active_v2_avgL_eval": token["avg_layers_eval"],
        "token_active_v2_avgL_all": token["avg_layers_all"],
        "token_active_v2_acc": token["acc"], "token_active_v2_hard": token["hard"],
        "token_mean_seq_layer_eval": float(tok_mean_eval.mean()),
        "token_slowest_token_layer_eval_mean": float(tok_max_eval.mean()),
        "wait_gap_seq_minus_token_active_avgL": float(seq_avgL.mean() - token["avg_layers_eval"]),
        "wait_gap_seq_minus_token_oracle": float(seq_avgL.mean() - token_oracle),
        "gap_token_active_minus_token_oracle": float(token["avg_layers_eval"] - token_oracle),
        "slowest_token_oracle_minus_token_oracle": float(seq_oracle - token_oracle),
        "k0_hard_mean_exit0": float(k0_hard[m_ex0].mean()) if m_ex0.any() else None,
        "k0_hard_mean_exit1": float(k0_hard[m_ex1].mean()) if m_ex1.any() else None,
        "k0_hard_mean_exit_ge2": float(k0_hard[m_exge2].mean()) if m_exge2.any() else None,
        "exit_counts": np.bincount(ex, minlength=L).tolist(),
        "tau": float(tau),
    }
    return strata, mech


def reweight_seed(lab, st_val, st_test, sv, av, ev, hv, confv, okv,
                  stt, at, et, ht, conft, okt, types, T, args, L):
    """Hard-fraction stratified token-pool resampling (pre-registered approximation)."""
    pe = torch.arange(8, T - 1)
    te = types[pe.numpy()]
    rng = np.random.default_rng(args.rw_seed + int(lab) * 101)

    def pools(conf_all, ok_all):
        hard = te == 1
        any_ok = ok_all.any(0)
        e = np.where(any_ok, ok_all.argmax(0), L - 1)
        out = {}
        for name, m in (("hard", hard), ("easy", ~hard)):
            out[name] = {
                "conf0": conf_all[0][:, m].reshape(-1).astype(np.float32),
                "corr0": ok_all[0][:, m].reshape(-1).astype(np.float32),
                "corr1": ok_all[1][:, m].reshape(-1).astype(np.float32) if L > 1 else ok_all[0][:, m].reshape(-1).astype(np.float32),
                "e": e[:, m].reshape(-1).astype(np.int64),
            }
        return out

    pv = pools(confv, okv)
    pt = pools(conft, okt)
    P = len(pe)
    R = args.rw_R

    def sim(pl, rho, rng_):
        nh = rng_.binomial(P, float(rho), size=R)
        hard_mask = np.arange(P)[None, :] < nh[:, None]
        idxh = rng_.integers(0, len(pl["hard"]["conf0"]), size=(R, P))
        idxe = rng_.integers(0, len(pl["easy"]["conf0"]), size=(R, P))
        conf0 = np.where(hard_mask, pl["hard"]["conf0"][idxh], pl["easy"]["conf0"][idxe])
        corr0 = np.where(hard_mask, pl["hard"]["corr0"][idxh], pl["easy"]["corr0"][idxe])
        corr1 = np.where(hard_mask, pl["hard"]["corr1"][idxh], pl["easy"]["corr1"][idxe])
        e = np.where(hard_mask, pl["hard"]["e"][idxh], pl["easy"]["e"][idxe])
        return {
            "mean_conf": conf0.mean(-1).astype(np.float64),
            "a0": corr0.mean(-1).astype(np.float64),
            "a1": corr1.mean(-1).astype(np.float64),
            "max_e": e.max(-1).astype(np.float64),
            "mean_e": e.mean(-1).astype(np.float64),
        }

    def choose_tau(sv_, full_val, tol):
        m = sv_["mean_conf"]; a0 = sv_["a0"]; a1 = sv_["a1"]
        order = np.argsort(m, kind="stable")
        ms = m[order]; a0s = a0[order]; a1s = a1[order]
        # suffix sums for exit (m>=v): sum a0; prefix for rest: sum a1
        suf0 = np.concatenate([np.cumsum(a0s[::-1])[::-1], [0.0]])
        pre1 = np.concatenate([[0.0], np.cumsum(a1s)])
        # candidates: unique values of ms (exit m>=v) + above max (none exit)
        vals, first_idx = np.unique(ms, return_index=True)
        cand = []
        for v, k in zip(vals, first_idx):
            n_exit = R - k
            avgL = 1.0 + (1.0 - n_exit / R)
            acc = (suf0[k] + pre1[k]) / R
            cand.append((float(v), float(avgL), float(acc)))
        cand.append((float(ms.max()) + 1e-4, 2.0, float(a1.mean())))
        best = None
        for tau, avgL, acc in cand:
            if acc >= full_val - tol - 1e-12:
                if best is None or avgL < best[1] - 1e-12 or (abs(avgL - best[1]) <= 1e-12 and (acc > best[2] + 1e-12 or (abs(acc - best[2]) <= 1e-12 and tau > best[0]))):
                    best = (tau, avgL, acc)
        if best is None:
            best = cand[-1]
        return best

    res = {"rho": [], "rows": []}
    for rho in args.rw_rhos:
        rho = float(rho)
        sv_ = sim(pv, rho, rng)
        st_ = sim(pt, rho, rng)
        full_val = float(sv_["a1"].mean())
        full_test = float(st_["a1"].mean())
        tau, val_avgL, val_acc = choose_tau(sv_, full_val, args.tol_pp / 100.0)
        exit0 = st_["mean_conf"] >= tau
        test_avgL = float(1.0 + (1.0 - exit0.mean()))
        test_acc = float(np.where(exit0, st_["a0"], st_["a1"]).mean())
        loss_pp = float((full_test - test_acc) * 100.0)
        # deterministic all-correct conservative avgL from observed per-layer acc by type
        a_e = [float(et[l].mean()) for l in range(L)]
        a_h = [float(ht[l].mean()) for l in range(L)]
        n_h = P * rho
        n_e = P * (1.0 - rho)
        terms = []
        for l in range(L - 1):
            pa = (a_e[l] ** n_e) * (a_h[l] ** n_h)
            terms.append(1.0 - float(pa))
        all_correct_avgL = float(1.0 + sum(terms))
        res["rho"].append(rho)
        res["rows"].append({
            "rho": rho, "tau_sim": tau,
            "val_full_sim": full_val, "val_avgL_sim": val_avgL, "val_acc_sim": val_acc,
            "test_full_sim": full_test, "test_avgL_sim": test_avgL, "test_acc_sim": test_acc,
            "loss_pp_sim": loss_pp, "exit_layer0_frac_sim": float(exit0.mean()),
            "slowest_oracle_avgL_test": float(1.0 + st_["max_e"].mean()),
            "token_oracle_avgL_test": float(1.0 + st_["mean_e"].mean()),
            "all_correct_conservative_avgL_test": all_correct_avgL,
            "observed_layer1_hard_acc_test": a_h[1] if L > 1 else None,
            "observed_layer0_hard_acc_test": a_h[0],
            "upper_bound_L": L,
            "practical_upper_bound_s1_s2_or_s0": float(2.0 if a_h[1] >= 0.999 else L),
        })
    return {
        "R": R, "rho_grid": list(map(float, args.rw_rhos)), "rng_seed": int(args.rw_seed),
        "assumption": "token-pool stratified resampling by type (easy/hard) x layer; independent tokens; observed token (conf,correct) distributions unchanged; only layers 0/1 simulated (layer1 observed near-perfect); approximation, not retraining.",
        "rows": res["rows"],
    }


def analyze_strat(models, labels, args, device, base5, out, save):
    print("\n===== item 1: difficulty stratification / slowest-token / hard-fraction resampling =====", flush=True)
    res = {"per_seed": {}, "reweight": {"per_seed": {}}}
    T = args.T
    for path, lab in zip(models, labels):
        t0 = time.time()
        model, meta = load_scaled(path, device)
        L = model.L
        Xval, types_val = gen_lm(args.n_val, T=T, seed=303, device=str(device))
        Xtest, types_test = gen_lm(args.n_test, T=T, seed=202, device=str(device))
        logits_val = full_layer_logits(model, Xval, args.full_bs, device)
        logits_test = full_layer_logits(model, Xtest, args.full_bs, device)
        crit = ["mean_conf", "hard_mean_conf"]
        sv, av, ev, hv, confv, okv = layer_stats(logits_val, Xval, types_val, T, crit)
        st, at, et, ht, conft, okt = layer_stats(logits_test, Xtest, types_test, T, crit)
        tau = float(base5["models"][lab]["criteria"][PRIMARY]["tau_star"])
        temp5 = float(base5["models"][lab]["criteria"][PRIMARY]["ece"]["temp"]["temperature"])
        pe = torch.arange(8, T - 1)
        te = types_test[pe.numpy()]
        N = Xtest.shape[0]
        ar = np.arange(N)
        ex = apply_tau(st["mean_conf"], tau, L).astype(int)
        full_acc = float(at[L - 1].mean())
        # token active_v2@0.5
        lg_tok, ex_tok = run_active_v2(model, Xtest, 0.5, chunk=args.active_bs)
        token = token_metrics(lg_tok, ex_tok, Xtest, types_test, T, L)
        strata, mech = build_strata(lab, st, at, et, ht, conft, okt, ex, tau, token, L, te, Xtest)
        # primary ECE + hard_mean_conf (item 5)
        ece_raw = ece_from_arrays(conft, okt, ex)
        lg_sel, gold_sel, ok_sel = gather_exit_logits(logits_test, ex, Xtest, types_test, T)
        ece_scaled = ece_from_pe_logits(lg_sel, gold_sel, temp5)
        # hard_mean_conf selection on val
        taus_h, avgLs_h, accs_h = sweep_thresholds(sv["hard_mean_conf"], av, L)
        sel_h = pick_from_sweep(taus_h, avgLs_h, accs_h, float(av[L - 1].mean()), args.tol_pp / 100.0)
        ex_h = apply_tau(st["hard_mean_conf"], sel_h["tau"], L).astype(int)
        seq_h = seq_metrics_arrays(at, et, ht, ex_h, L, full_acc)
        ece_h_raw = ece_from_arrays(conft, okt, ex_h)
        lg_h, gold_h, ok_h = gather_exit_logits(logits_test, ex_h, Xtest, types_test, T)
        ece_h_scaled = ece_from_pe_logits(lg_h, gold_h, temp5)
        hardmc = {
            "criterion": "hard_mean_conf (mean max-softmax over 27 hard-rule positions)",
            "tau_star": float(sel_h["tau"]), "val": sel_h,
            "test": seq_h, "ece_raw": ece_h_raw, "ece_val_temp": ece_h_scaled,
            "val_temp_used": temp5,
            "primary_for_compare": {
                "tau_star": tau, "test": seq_metrics_arrays(at, et, ht, ex, L, full_acc),
                "ece_raw": ece_raw, "ece_val_temp": ece_scaled,
            },
        }
        # reweighting using val + test pools
        rw = reweight_seed(lab, sv, st, sv, av, ev, hv, confv, okv, st, at, et, ht, conft, okt,
                           types_test, T, args, L)
        sec = {"meta": meta, "tau_primary": tau, "val_temp_used": temp5,
               "primary": {"test": seq_metrics_arrays(at, et, ht, ex, L, full_acc),
                           "ece_raw": ece_raw, "ece_val_temp": ece_scaled},
               "token_active_v2": {k: token[k] for k in ("acc", "easy", "hard", "avg_layers_eval", "avg_layers_all", "frac_exit_before_last")},
               "strata": strata, "mechanism": mech,
               "hard_mean_conf": hardmc,
               "seconds": round(time.time() - t0, 2)}
        res["per_seed"][lab] = sec
        res["reweight"]["per_seed"][lab] = rw
        out["stratification"] = res
        save()
        print(f"[s{lab}] primary acc {sec['primary']['test']['acc']:.5f} loss {sec['primary']['test']['quality_loss_pp']:+.3f}pp avgL {sec['primary']['test']['avgL']:.3f} | "
              f"token active acc {token['acc']:.5f} avgL {token['avg_layers_eval']:.3f} | oracle token {mech['token_oracle_avgL']:.3f} seq-oracle {mech['seq_oracle_avgL']:.3f} | "
              f"k0_hard mean {mech['k0_hard_mean']:.2f} exit0 k0 {mech['k0_hard_mean_exit0']} exit1 k0 {mech['k0_hard_mean_exit1']} | "
              f"hardmc tau {sel_h['tau']:.4f} loss {seq_h['quality_loss_pp']:+.3f}pp avgL {seq_h['avgL']:.3f} | {sec['seconds']}s", flush=True)
        print(f"   strata: " + " | ".join(f"{k}: n={v['n']} k0={v.get('k0_hard_mean',0):.1f} seqAcc={v.get('seq_acc',0):.4f} avgL={v.get('seq_avgL',0):.2f} exit0={v.get('exit_counts',[0])[0]}" for k, v in strata.items() if v["n"] > 0), flush=True)
        print(f"   reweight rows (rho: avgL/acc/loss): " + " ".join(f"{r['rho']:.2f}:{r['test_avgL_sim']:.2f}/{r['test_acc_sim']:.4f}/{r['loss_pp_sim']:+.3f}" for r in rw["rows"]), flush=True)
        del model, logits_val, logits_test, sv, st, confv, conft, okv, okt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    out["stratification"] = res
    save()
    return res


# ================================================================ item 2: OOD test seeds
def analyze_ood(models, labels, args, device, base5, out, save):
    print("\n===== item 2: OOD / alternate test seeds (fixed val tau*) =====", flush=True)
    T = args.T
    res = {"per_seed": {}, "test_seeds": [int(x) for x in args.ood_seeds.split(",")]}
    for path, lab in zip(models, labels):
        model, meta = load_scaled(path, device)
        L = model.L
        tau = float(base5["models"][lab]["criteria"][PRIMARY]["tau_star"])
        temp5 = float(base5["models"][lab]["criteria"][PRIMARY]["ece"]["temp"]["temperature"])
        # val for ECE temp? use 5-06 val-fitted temp; just eval val for reference full/seq? Optional.
        per_test = {}
        for tseed in res["test_seeds"]:
            X, types = gen_lm(args.n_test, T=T, seed=tseed, device=str(device))
            logits_all = full_layer_logits(model, X, args.full_bs, device)
            st, at, et, ht, conft, okt = layer_stats(logits_all, X, types, T, [PRIMARY])
            pe = torch.arange(8, T - 1)
            te = types[pe.numpy()]
            gold = X[:, 1:][:, pe].cpu()
            N = X.shape[0]
            ar = np.arange(N)
            full_acc = float(at[L - 1].mean())
            full_m = {"acc": full_acc, "easy": float(et[L - 1].mean()), "hard": float(ht[L - 1].mean())}
            ece_full_raw = ece_from_pe_logits(logits_all[L - 1][:, pe, :], gold, 1.0)
            ece_full_valT = ece_from_pe_logits(logits_all[L - 1][:, pe, :], gold, temp5)
            # online seqlvl at fixed tau
            lg_on, ex_on = run_seqlvl_split(model, X, tau, PRIMARY, chunk=args.eval_bs)
            ex_off = apply_tau(st[PRIMARY], tau, L).astype(int)
            same = ex_on.numpy() == ex_off
            lg_off = logits_all[torch.tensor(ex_off, dtype=torch.long), torch.arange(N)][:, pe, :]
            diff = float((lg_on[:, pe, :] - lg_off).abs().max()) if lg_on.numel() else 0.0
            ok_on = lg_on[:, pe, :].argmax(-1) == gold
            exf = ex_on.float() + 1.0
            seq_m = {
                "acc": float(ok_on.float().mean()), "easy": float(ok_on[:, te == 0].float().mean()),
                "hard": float(ok_on[:, te == 1].float().mean()), "avgL": float(exf.mean()),
                "exit_counts": np.bincount(ex_on.numpy(), minlength=L).astype(int).tolist(),
                "quality_loss_pp": float((full_acc - float(ok_on.float().mean())) * 100.0),
            }
            ece_seq_raw = ece_from_pe_logits(lg_on[:, pe, :], gold, 1.0)
            ece_seq_valT = ece_from_pe_logits(lg_on[:, pe, :], gold, temp5)
            lg_tok, ex_tok = run_active_v2(model, X, 0.5, chunk=args.active_bs)
            token = token_metrics(lg_tok, ex_tok, X, types, T, L)
            per_test[str(tseed)] = {
                "full": full_m, "full_ece_raw": ece_full_raw, "full_ece_valT": ece_full_valT,
                "seq": seq_m, "seq_ece_raw": ece_seq_raw, "seq_ece_valT": ece_seq_valT,
                "seq_tau": tau, "val_temp_used": temp5,
                "online_check": {"exit_layer_match_frac": float(same.mean()), "exit_mismatch": int((~same).sum()),
                                 "logits_max_abs_diff_vs_offline": diff},
                "token_active_v2": {k: token[k] for k in ("acc", "easy", "hard", "avg_layers_eval", "avg_layers_all", "frac_exit_before_last")},
            }
            print(f"[s{lab}] OOD seed {tseed}: full acc {full_acc:.5f} hard {full_m['hard']:.4f} | seq acc {seq_m['acc']:.5f} loss {seq_m['quality_loss_pp']:+.3f}pp avgL {seq_m['avgL']:.3f} exit {seq_m['exit_counts'][:3]} | "
                  f"ECE full raw {ece_full_raw['ece']:.5f} seq raw {ece_seq_raw['ece']:.5f} seq valT {ece_seq_valT['ece']:.5f} | token acc {token['acc']:.5f} avgL {token['avg_layers_eval']:.3f} | online match {same.mean():.4f} diff {diff:.2e}", flush=True)
            del logits_all, lg_on, lg_tok
            gc.collect()
        res["per_seed"][lab] = {"meta": meta, "tau_primary": tau, "val_temp_used": temp5, "tests": per_test}
        out["ood"] = res
        save()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return res


# ================================================================ item 3: T / length
def analyze_length(models, labels, args, device, base5, out, save):
    print("\n===== item 3: zero-shot T / length change =====", flush=True)
    res = {"per_seed": {}, "T_list": [int(x) for x in args.T_list.split(",")],
           "T_fail": int(args.T_fail), "fail_record": None}
    # Record T=80 failure WITHOUT launching an out-of-bounds CUDA gather in this process
    # (a CUDA device-side assert poisons this process's context; do a CPU probe in a child).
    model0, meta0 = load_scaled(models[0], "cpu")
    pos_max = int(model0.pos.num_embeddings)
    del model0
    if int(args.T_fail) - 1 > pos_max:
        probe = (
            "import sys,torch\n"
            "sys.path.insert(0,'.')\n"
            "from early_exit import EarlyExitLM, gen_lm\n"
            "ck=torch.load('exit_scaled_s0.pt',map_location='cpu',weights_only=False)\n"
            "c=ck['config']\n"
            "m=EarlyExitLM(vocab=10,d=c['d'],n_layers=c['L'],n_heads=c['n_heads'],d_ff=c['d_ff'],max_len=c['T']+2)\n"
            "m.load_state_dict(ck['state_dict']); m.eval()\n"
            "X,_=gen_lm(8,T=80,seed=202,device='cpu')\n"
            "m.forward_full(X[:,:-1])\n"
        )
        env = dict(os.environ); env["PYTHONIOENCODING"] = "utf-8"; env["PYTHONUTF8"] = "1"
        pr = subprocess.run([sys.executable, "-c", probe], cwd=HERE, capture_output=True, text=True,
                            timeout=90, env=env)
        err_lines = [x for x in (pr.stderr or "").strip().splitlines() if x.strip()]
        res["fail_record"] = {
            "T": int(args.T_fail), "runnable": False,
            "pos_emb_num_embeddings": pos_max, "input_len": int(args.T_fail) - 1,
            "probe": "CPU forward probe in child process (avoid poisoning main CUDA context)",
            "probe_returncode": int(pr.returncode),
            "probe_error_last_lines": err_lines[-4:],
            "reason": "input length T-1 exceeds fixed positional embedding table (max_len=66); zero-shot not runnable without changing weights/pos table",
            "note": "A direct CUDA attempt in the earlier run produced a device-side assert (index out of bounds in pos embedding gather); recorded from that run, then re-run avoided CUDA OOB. T=80 not runnable is the pre-registered expected outcome.",
        }
        print(f"[T={args.T_fail}] not runnable: pos_emb={pos_max}, input_len={args.T_fail-1}; CPU probe rc={pr.returncode}: {err_lines[-1] if err_lines else ''}", flush=True)
    else:
        res["fail_record"] = {"T": int(args.T_fail), "runnable": True, "note": "unexpectedly within pos_emb range"}
    for T in res["T_list"]:
        T = int(T)
        per_seed = {}
        for path, lab in zip(models, labels):
            t0 = time.time()
            model, meta = load_scaled(path, device)
            L = model.L
            Xval, types_val = gen_lm(args.n_val, T=T, seed=303, device=str(device))
            Xtest, types_test = gen_lm(args.n_test, T=T, seed=202, device=str(device))
            logits_val = full_layer_logits(model, Xval, args.full_bs, device)
            logits_test = full_layer_logits(model, Xtest, args.full_bs, device)
            sv, av, ev, hv, confv, okv = layer_stats(logits_val, Xval, types_val, T, [PRIMARY])
            st, at, et, ht, conft, okt = layer_stats(logits_test, Xtest, types_test, T, [PRIMARY])
            pe = torch.arange(8, T - 1)
            N = Xtest.shape[0]
            ar = np.arange(N)
            full_acc = float(at[L - 1].mean())
            # val-selected tau at this T
            taus, avgLs, accs = sweep_thresholds(sv[PRIMARY], av, L)
            sel = pick_from_sweep(taus, avgLs, accs, float(av[L - 1].mean()), args.tol_pp / 100.0)
            tau = float(sel["tau"])
            ex = apply_tau(st[PRIMARY], tau, L).astype(int)
            seq_m = seq_metrics_arrays(at, et, ht, ex, L, full_acc)
            ece_raw = ece_from_arrays(conft, okt, ex)
            lg_sel, gold_sel, ok_sel = gather_exit_logits(logits_test, ex, Xtest, types_test, T)
            ex_val = apply_tau(sv[PRIMARY], tau, L).astype(int)
            lg_val_sel, gold_val_sel, ok_val_sel = gather_exit_logits(logits_val, ex_val, Xval, types_val, T)
            tr = temperature_report(lg_val_sel, gold_val_sel, ok_val_sel,
                                    lg_sel, gold_sel, ok_sel, args.n_bins)
            rec = {
                "T": T, "meta": meta, "tau_T_star": tau, "val_selection": sel,
                "val_full_acc": float(av[L - 1].mean()),
                "test_full": {"acc": full_acc, "easy": float(et[L - 1].mean()), "hard": float(ht[L - 1].mean())},
                "test_seq": seq_m, "test_ece_raw": ece_raw,
                "test_ece_val_temp": {"temperature": tr["temperature"], "ece": tr["ece_test_scaled"],
                                      "mce": tr["mce_test_scaled"], "nll_raw": tr["nll_test_raw"],
                                      "nll_scaled": tr["nll_test_scaled"]},
            }
            # fixed T=64 tau transfer (secondary)
            tau64 = float(base5["models"][lab]["criteria"][PRIMARY]["tau_star"])
            temp64 = float(base5["models"][lab]["criteria"][PRIMARY]["ece"]["temp"]["temperature"])
            ex_fix = apply_tau(st[PRIMARY], tau64, L).astype(int)
            seq_fix = seq_metrics_arrays(at, et, ht, ex_fix, L, full_acc)
            ece_fix = ece_from_arrays(conft, okt, ex_fix)
            rec["fixed_tau64_transfer"] = {"tau": tau64, "test_seq": seq_fix, "ece_raw": ece_fix,
                                           "ece_val_temp64": ece_from_pe_logits(logits_test[torch.tensor(ex_fix, dtype=torch.long), ar][:, pe, :], Xtest[:, 1:][:, pe].cpu(), temp64)}
            # positional split for T>64: trained positions i<=62 vs unseen i>=63
            if T > 64:
                pen = pe.numpy()
                mtr = pen <= 62
                mun = pen >= 63
                te = types_test[pe.numpy()]
                mtr_e = mtr & (te == 0); mtr_h = mtr & (te == 1)
                mun_e = mun & (te == 0); mun_h = mun & (te == 1)
                ok_full = okt[L - 1]
                ok_seq = okt[ex, ar]
                rec["positional_split"] = {
                    "trained_positions": int(mtr.sum()), "unseen_positions": int(mun.sum()),
                    "full_acc_trained": float(ok_full[:, mtr].mean()), "full_acc_unseen": float(ok_full[:, mun].mean()) if mun.any() else None,
                    "seq_acc_trained": float(ok_seq[:, mtr].mean()), "seq_acc_unseen": float(ok_seq[:, mun].mean()) if mun.any() else None,
                    "full_easy_trained": float(ok_full[:, mtr_e].mean()) if mtr_e.any() else None,
                    "full_hard_trained": float(ok_full[:, mtr_h].mean()) if mtr_h.any() else None,
                    "full_easy_unseen": float(ok_full[:, mun_e].mean()) if mun_e.any() else None,
                    "full_hard_unseen": float(ok_full[:, mun_h].mean()) if mun_h.any() else None,
                }
            # online verify
            try:
                lg_on, ex_on = run_seqlvl_split(model, Xtest, tau, PRIMARY, chunk=args.eval_bs)
                same = ex_on.numpy() == ex
                lg_off = logits_test[torch.tensor(ex, dtype=torch.long), torch.arange(N)][:, pe, :]
                diff = float((lg_on[:, pe, :] - lg_off).abs().max())
                rec["online_check"] = {"exit_layer_match_frac": float(same.mean()), "exit_mismatch": int((~same).sum()),
                                       "logits_max_abs_diff_vs_offline": diff}
            except Exception as e:
                rec["online_check"] = {"error": repr(e)[:800]}
            per_seed[lab] = rec
            print(f"[T={T} s{lab}] tau {tau:.5f} full acc {full_acc:.5f} (easy {rec['test_full']['easy']:.4f}/hard {rec['test_full']['hard']:.4f}) | "
                  f"seq acc {seq_m['acc']:.5f} loss {seq_m['quality_loss_pp']:+.3f}pp avgL {seq_m['avgL']:.3f} exit {seq_m['exit_counts'][:4]} | "
                  f"ECE raw {ece_raw['ece']:.5f} valT {tr['ece_test_scaled']:.5f} | T64tau acc {seq_fix['acc']:.5f} avgL {seq_fix['avgL']:.3f}"
                  + (f" | pos split full {rec['positional_split']['full_acc_trained']:.4f}/{rec['positional_split']['full_acc_unseen']:.4f} seq {rec['positional_split']['seq_acc_trained']:.4f}/{rec['positional_split']['seq_acc_unseen']:.4f}" if T > 64 else ""),
                  flush=True)
            del model, logits_val, logits_test, sv, st, confv, conft, okv, okt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        res["per_seed"][str(T)] = per_seed
        out["length"] = res
        save()
    return res


# ================================================================ item 4: hard pilot training
def train_hard(args, device, out, save):
    print("\n===== item 4: training harder-pilot 7.94M model (seed 0, 1600 steps, shared GPU) =====", flush=True)
    T = args.T
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)
    Xtr, _ = gen_hard_lm(args.hard_n_train, T=T, seed=101, device=str(device))
    model = EarlyExitLM(vocab=10, d=args.hard_d, n_layers=args.hard_L, n_heads=args.hard_heads,
                        d_ff=args.hard_d_ff, max_len=T + 2).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.hard_lr, weight_decay=args.hard_wd)
    N = Xtr.shape[0]
    g = torch.Generator(device=str(device)); g.manual_seed(0 * 313 + 7)
    steps = int(args.hard_steps); bs = int(args.hard_bs)
    t0 = time.time(); losses = []; log_steps = []
    print(f"[hard-train] params={n_params:,} steps={steps} bs={bs} train_n={N} shared_gpu={device.type=='cuda'} alloc_start={torch.cuda.memory_allocated()/2**20 if device.type=='cuda' else 0:.0f}MiB", flush=True)
    for step in range(1, steps + 1):
        if step <= args.hard_warmup:
            lr = args.hard_lr * step / max(1, args.hard_warmup)
        else:
            p = (step - args.hard_warmup) / max(1, steps - args.hard_warmup)
            lr = args.hard_lr_min + 0.5 * (args.hard_lr - args.hard_lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (bs,), generator=g, device=device)
        x = Xtr[bi]
        logits, _ = model.forward_full(x[:, :-1])
        tgt = x[:, 1:]
        ce_final = F.cross_entropy(logits[-1].reshape(-1, 10), tgt.reshape(-1))
        ce_exits = mean_exit_ce(logits[:-1], tgt)
        loss = ce_final + args.hard_aux_w * ce_exits
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step == 1 or step % 100 == 0 or step == steps:
            msg = {"step": step, "loss_mean_last50": float(np.mean(losses[-50:])), "lr": lr, "elapsed_s": round(time.time() - t0, 1)}
            log_steps.append(msg)
            print(f"[hard-train] step {step}/{steps} loss {msg['loss_mean_last50']:.4f} lr {lr:.2e} elapsed {msg['elapsed_s']}s max_alloc {torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0:.0f}MiB", flush=True)
            out.setdefault("hard_pilot", {}).setdefault("train", {})["progress"] = log_steps
            save()
    train_s = time.time() - t0
    model.eval()
    ck = {
        "state_dict": model.state_dict(),
        "config": {"d": args.hard_d, "L": args.hard_L, "n_heads": args.hard_heads, "d_ff": args.hard_d_ff,
                   "T": T, "vocab": 10, "hard": True, "hard_rule": "i%4==0 easy (x[i]+1); else (x[i-1]+x[i-3]+x[i-5]+x[i-7])%10"},
        "seed": 0, "task": "harder_4term_75pct", "steps": steps, "bs": bs,
        "train_seconds_shared": train_s, "n_params": n_params,
        "final_loss_mean_last50": float(np.mean(losses[-50:])),
    }
    torch.save(ck, args.hard_ckpt_path)
    tr = {"n_params": n_params, "steps": steps, "bs": bs, "train_seconds_shared": train_s,
          "final_loss_mean_last50": float(np.mean(losses[-50:])), "progress": log_steps,
          "checkpoint": args.hard_ckpt_path, "recipe": {k: getattr(args, k) for k in
          ("hard_lr", "hard_lr_min", "hard_warmup", "hard_wd", "hard_aux_w", "hard_n_train")},
          "note": "shared GPU; train_seconds only wall reference, not a timing result"}
    out.setdefault("hard_pilot", {})["train"] = tr
    save()
    print(f"[hard-train] saved {args.hard_ckpt_path} params={n_params:,} final_loss={tr['final_loss_mean_last50']:.4f} elapsed={train_s:.1f}s (shared)", flush=True)
    return tr


# ================================================================ item 4: hard pilot eval
def hard_eval(args, device, out, save):
    print("\n===== item 4: hard-pilot evaluation (hard generator; val seed303/test seed202) =====", flush=True)
    if not os.path.exists(args.hard_ckpt_path):
        raise FileNotFoundError(args.hard_ckpt_path)
    ck = torch.load(args.hard_ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                        d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(device)
    model.load_state_dict(ck["state_dict"]); model.eval()
    L = model.L; T = int(args.T)
    meta = {"path": args.hard_ckpt_path, "seed": 0, "d": cfg["d"], "L": L, "n_params": int(sum(p.numel() for p in model.parameters())),
            "task": "harder_4term_75pct"}
    Xval, types_val = gen_hard_lm(args.n_val, T=T, seed=303, device=str(device))
    Xtest, types_test = gen_hard_lm(args.n_test, T=T, seed=202, device=str(device))
    logits_val = full_layer_logits(model, Xval, args.full_bs, device)
    logits_test = full_layer_logits(model, Xtest, args.full_bs, device)
    sv, av, ev, hv, confv, okv = layer_stats(logits_val, Xval, types_val, T, [PRIMARY])
    st, at, et, ht, conft, okt = layer_stats(logits_test, Xtest, types_test, T, [PRIMARY])
    pe = torch.arange(8, T - 1)
    te = types_test[pe.numpy()]
    N = Xtest.shape[0]; ar = np.arange(N)
    full_acc = float(at[L - 1].mean()); full_hard = float(ht[L - 1].mean()); full_easy = float(et[L - 1].mean())
    converged = bool(full_acc >= args.hard_conv_acc and full_hard >= args.hard_conv_hard)
    layer0_hard = float(ht[0].mean())
    layer0_insufficient = bool(layer0_hard < args.hard_layer0_thresh)
    # val selection
    taus, avgLs, accs = sweep_thresholds(sv[PRIMARY], av, L)
    sel = pick_from_sweep(taus, avgLs, accs, float(av[L - 1].mean()), args.tol_pp / 100.0)
    tau = float(sel["tau"])
    ex = apply_tau(st[PRIMARY], tau, L).astype(int)
    seq_m = seq_metrics_arrays(at, et, ht, ex, L, full_acc)
    ece_raw = ece_from_arrays(conft, okt, ex)
    lg_sel, gold_sel, ok_sel = gather_exit_logits(logits_test, ex, Xtest, types_test, T)
    lg_val_sel, gold_val_sel, ok_val_sel = gather_exit_logits(logits_val, apply_tau(sv[PRIMARY], tau, L).astype(int), Xval, types_val, T)
    tr = temperature_report(lg_val_sel, gold_val_sel, ok_val_sel, lg_sel, gold_sel, ok_sel, args.n_bins)
    # online verify
    lg_on, ex_on = run_seqlvl_split(model, Xtest, tau, PRIMARY, chunk=args.eval_bs)
    same = ex_on.numpy() == ex
    lg_off = logits_test[torch.tensor(ex, dtype=torch.long), torch.arange(N)][:, pe, :]
    diff = float((lg_on[:, pe, :] - lg_off).abs().max())
    om = {"acc": float((lg_on[:, pe, :].argmax(-1) == Xtest[:, 1:][:, pe].cpu()).float().mean())}
    # token active_v2 @0.5
    lg_tok, ex_tok = run_active_v2(model, Xtest, 0.5, chunk=args.active_bs)
    token = token_metrics(lg_tok, ex_tok, Xtest, types_test, T, L)
    token_hard = {"acc": token["acc"], "easy": token["easy"], "hard": token["hard"], "avg_layers_eval": token["avg_layers_eval"],
                  "avg_layers_all": token["avg_layers_all"], "loss_pp": float((full_acc - token["acc"]) * 100.0),
                  "hard_acc_diff_pp": float((full_hard - token["hard"]) * 100.0)}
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
    # layer-wise accuracies
    layer_acc = {"all": [float(x.mean()) for x in at], "easy": [float(x.mean()) for x in et], "hard": [float(x.mean()) for x in ht]}
    # exploratory exit counts etc.
    if not converged:
        verdict = "not_converged (same recipe 1600 steps did not reach full_acc>=0.95 & hard>=0.90; no tuning performed; seq-level numbers exploratory only)"
    elif (seq_m["quality_loss_pp"] <= args.tol_pp) and (seq_m["avgL"] < L - 1e-9) and (f_seq < f_full):
        verdict = "extends_to_harder_task (converged; seq-level quality within tol; avgL<10; FLOPs<full; single seed)"
    else:
        verdict = "does_not_extend_or_limited (converged; seq-level quality/avgL/FLOPs tradeoff not satisfied)"
    rec = {
        "meta": meta, "converged": converged, "convergence_rule": {"full_acc_min": args.hard_conv_acc, "hard_acc_min": args.hard_conv_hard},
        "full": {"acc": full_acc, "easy": full_easy, "hard": full_hard},
        "layer0_hard_acc": layer0_hard, "layer0_insufficient": layer0_insufficient,
        "layer_acc": layer_acc,
        "val_selection": sel, "tau_star": tau,
        "test_seq": seq_m, "ece_raw": ece_raw, "ece_temp": tr,
        "token_active_v2": token_hard,
        "online_check": {"exit_layer_match_frac": float(same.mean()), "exit_mismatch": int((~same).sum()),
                         "logits_max_abs_diff_vs_offline": diff, "online_acc": om["acc"]},
        "flops": flops, "verdict": verdict,
        "task": {"kind": "harder_4term_75pct", "eval_positions": 55, "hard_positions": int((te == 1).sum()),
                 "easy_positions": int((te == 0).sum()), "hard_fraction": float((te == 1).mean())},
        "note": "single seed 0; shared GPU; no wall-clock measured in this follow-up (FLOPs only).",
    }
    out.setdefault("hard_pilot", {})["eval"] = rec
    out.setdefault("hard_pilot", {})["verdict"] = verdict
    save()
    print(f"[hard-eval] full acc {full_acc:.5f} (easy {full_easy:.4f} hard {full_hard:.4f}) converged={converged} | layer0 hard {layer0_hard:.4f} layer0_all {layer_acc['all'][0]:.4f} -> layer1 all {layer_acc['all'][1]:.4f} hard {layer_acc['hard'][1]:.4f} | "
          f"seq tau {tau:.5f} acc {seq_m['acc']:.5f} loss {seq_m['quality_loss_pp']:+.3f}pp avgL {seq_m['avgL']:.3f} exit {seq_m['exit_counts']} | "
          f"token acc {token['acc']:.5f} hard {token['hard']:.4f} avgL {token['avg_layers_eval']:.3f} | FLOPs seq/full {flops['seqlvl_vs_full_ratio']:.3f} tok/full {flops['token_vs_full_ratio']:.3f} | {verdict}", flush=True)
    for l in range(L):
        print(f"   layer {l}: all {layer_acc['all'][l]:.4f} easy {layer_acc['easy'][l]:.4f} hard {layer_acc['hard'][l]:.4f}", flush=True)
    return rec


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["analyze", "train_hard", "hard_eval", "all"], default="all")
    ap.add_argument("--models", default=",".join(os.path.join(HERE, f"exit_scaled_s{i}.pt") for i in (0, 1, 2)))
    ap.add_argument("--seed_labels", default="0,1,2")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--tol_pp", type=float, default=0.5)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--full_bs", type=int, default=100)
    ap.add_argument("--eval_bs", type=int, default=100)
    ap.add_argument("--active_bs", type=int, default=256)
    ap.add_argument("--ood_seeds", default="999,777")
    ap.add_argument("--T_list", default="32,48,64,65,66,67")
    ap.add_argument("--T_fail", type=int, default=80)
    ap.add_argument("--rw_R", type=int, default=20000)
    ap.add_argument("--rw_rhos", default="0,0.2,0.35,0.4909,0.6,0.75,0.9,1.0")
    ap.add_argument("--rw_seed", type=int, default=12345)
    # harder pilot
    ap.add_argument("--hard_n_train", type=int, default=30000)
    ap.add_argument("--hard_steps", type=int, default=1600)
    ap.add_argument("--hard_bs", type=int, default=128)
    ap.add_argument("--hard_lr", type=float, default=1.5e-3)
    ap.add_argument("--hard_lr_min", type=float, default=1e-4)
    ap.add_argument("--hard_warmup", type=int, default=100)
    ap.add_argument("--hard_wd", type=float, default=0.01)
    ap.add_argument("--hard_aux_w", type=float, default=0.5)
    ap.add_argument("--hard_d", type=int, default=256)
    ap.add_argument("--hard_L", type=int, default=10)
    ap.add_argument("--hard_heads", type=int, default=8)
    ap.add_argument("--hard_d_ff", type=int, default=1024)
    ap.add_argument("--hard_ckpt", default="exit_seqlvl_hard_s0.pt")
    ap.add_argument("--hard_conv_acc", type=float, default=0.95)
    ap.add_argument("--hard_conv_hard", type=float, default=0.90)
    ap.add_argument("--hard_layer0_thresh", type=float, default=0.95)
    ap.add_argument("--flops_batch", type=int, default=64)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_seqlvl_more.json"))
    ap.add_argument("--base5", default=os.path.join(HERE, "early_exit_seqlvl.json"))
    args = ap.parse_args()
    args.hard_ckpt_path = args.hard_ckpt if os.path.isabs(args.hard_ckpt) else os.path.join(HERE, args.hard_ckpt)
    args.rw_rhos = [float(x) for x in args.rw_rhos.split(",")]
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) or args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    paths = [x.strip() for x in args.models.split(",") if x.strip()]
    labels = [x.strip() for x in args.seed_labels.split(",") if x.strip()]
    assert len(paths) == len(labels)
    existing = None
    if args.stage in ("train_hard", "hard_eval", "all") and os.path.exists(args.out):
        try:
            existing = json.load(open(args.out, encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = None
        except Exception:
            existing = None
    if existing is not None:
        out = existing
        out.setdefault("meta", {})
        out["meta"]["resumed_stage"] = args.stage
        out["meta"]["resumed_at"] = now_iso()
        out["meta"]["argv_last"] = sys.argv
        out["config"] = {k: v for k, v in vars(args).items() if k != "out"}
        print(f"[more] resumed existing JSON {args.out} for stage={args.stage}", flush=True)
    else:
        out = {"meta": {"script": os.path.basename(__file__), "started": now_iso(), "argv": sys.argv,
                        "torch": torch.__version__, "device": str(device),
                        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                        "shared_gpu": device.type == "cuda",
                        "prereg": "early_exit_seqlvl_more.md (2026-12-23 08:03, before run)",
                        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
                        "torchinductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR")},
               "config": {k: v for k, v in vars(args).items() if k != "out"},
               "prereg_items": "1 difficulty strata+slowest-token+hard-fraction resampling; 2 OOD seeds 999,777; 3 T grid 32..67, T=80 fail record; 4 harder pilot 7.94M s0 1600 steps; 5 hard_mean_conf diagnostic"}

    def save():
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    base5 = json.load(open(args.base5, encoding="utf-8")) if os.path.exists(args.base5) else None
    if device.type == "cuda":
        print(f"[more] device={torch.cuda.get_device_name(0)} alloc_before={torch.cuda.memory_allocated()/2**20:.0f}MiB", flush=True)
    if args.stage in ("analyze", "all"):
        if base5 is None:
            raise FileNotFoundError(args.base5)
        analyze_strat(paths, labels, args, device, base5, out, save)
        analyze_ood(paths, labels, args, device, base5, out, save)
        analyze_length(paths, labels, args, device, base5, out, save)
        print(f"\n[more] analyze sections saved to {args.out}", flush=True)
    if args.stage in ("train_hard", "all"):
        if not os.path.exists(args.hard_ckpt_path):
            train_hard(args, device, out, save)
        else:
            print(f"[more] hard ckpt exists, skipping training: {args.hard_ckpt_path}", flush=True)
    if args.stage in ("hard_eval", "all"):
        hard_eval(args, device, out, save)
        print(f"\n[more] hard pilot eval saved to {args.out}", flush=True)
    out["meta"]["finished"] = now_iso()
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

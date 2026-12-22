"""Shared CPU/GPU helpers for #5e early-exit follow-ups (new file, no side effects on import).

Timing convention (same as #5d): torch.cuda.synchronize() before/after a loop over
n batches of fixed size B; report milliseconds per sequence = wall * 1000 / n.
Peak memory is measured per timed rep with reset_peak_memory_stats() so it reflects
the live allocations of that variant (plus its persistent CUDA-graph pool), not
stale allocator cache from earlier variants.
"""
import datetime
import math
import time

import numpy as np
import torch


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bench_variants(fns, X_in, B, n_time, reps=5, warmup=2):
    """Interleaved timing of callables fn(idx[B,T]) -> tensor | (tensor, tensor).

    X_in: int64 [N,T] inputs already sliced to model inputs (e.g. X[:, :-1]).
    Returns ms/seq (median over reps), peak allocated/reserved MiB (max over reps),
    raw per-rep ms/seq, and per-variant errors (a failing variant is skipped).
    """
    n_req = (int(n_time) // int(B)) * int(B)
    n_avail = (int(X_in.shape[0]) // int(B)) * int(B)
    n = min(n_req, n_avail)
    if n < B:
        raise ValueError(f"not enough sequences for B={B}: requested n_time={n_time}, "
                         f"X_in has {X_in.shape[0]} rows")
    idx = X_in[:n]
    errors = {}
    ok = {}
    for name, fn in fns.items():
        try:
            with torch.no_grad():
                for _ in range(max(1, warmup)):
                    fn(idx[:B])
            sync()
            ok[name] = fn
        except Exception as e:  # keep going; record exact failure
            errors[name] = repr(e)[:1200]
    raw = {name: [] for name in ok}
    peak_alloc = {name: [] for name in ok}
    peak_res = {name: [] for name in ok}
    names = list(ok)
    for r in range(reps):
        order = names if r % 2 == 0 else list(reversed(names))
        for name in order:
            fn = ok[name]
            try:
                sync()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                with torch.no_grad():
                    for i in range(0, n, B):
                        fn(idx[i:i + B])
                sync()
                dt = time.perf_counter() - t0
                raw[name].append(dt * 1000.0 / n)
                if torch.cuda.is_available():
                    peak_alloc[name].append(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
                    peak_res[name].append(torch.cuda.max_memory_reserved() / (1024.0 ** 2))
            except Exception as e:
                errors[name] = repr(e)[:1200]
                ok.pop(name, None)
                raw.pop(name, None)
                peak_alloc.pop(name, None)
                peak_res.pop(name, None)
                names = [x for x in names if x != name]
                break
    ms = {name: float(np.median(v)) for name, v in raw.items() if v}
    return {
        "B": int(B), "n": int(n), "n_requested": int(n_req), "reps": int(reps),
        "ms_per_seq": ms,
        "peak_alloc_mib": {k: float(max(v)) for k, v in peak_alloc.items() if v},
        "peak_reserved_mib": {k: float(max(v)) for k, v in peak_res.items() if v},
        "raw_ms_per_seq": raw,
        "errors": errors,
    }


def compare_logits(ref, out):
    """Compare two CPU float tensors of identical shape."""
    ref = ref.float()
    out = out.float()
    if ref.shape != out.shape:
        return {"shape_ok": False, "ref_shape": list(ref.shape), "out_shape": list(out.shape)}
    d = (out - ref).abs()
    ra = ref.argmax(-1)
    oa = out.argmax(-1)
    return {
        "shape_ok": True,
        "max_abs_diff": float(d.max()) if d.numel() else 0.0,
        "mean_abs_diff": float(d.mean()) if d.numel() else 0.0,
        "argmax_match_frac": float((ra == oa).float().mean()) if ra.numel() else 1.0,
        "n_elements": int(ref.numel()),
    }


def eval_metrics_from_logits(logits, X, types, T):
    """Metrics on target positions i=8..T-2 (same as #5d). logits [N,T_eval_or_T,V]."""
    pe = torch.arange(8, T - 1)
    te = types[pe]
    gold = X[:, 1:][:, pe].cpu()
    lg = logits[:, :T - 1][:, pe] if logits.dim() == 3 else logits
    pred = lg.float().cpu().argmax(-1)
    ok = pred == gold
    return {
        "acc": float(ok.float().mean()),
        "easy": float(ok[:, te == 0].float().mean()),
        "hard": float(ok[:, te == 1].float().mean()),
    }


def active_metrics_from_outputs(logits, exit_layer, X, types, T, L):
    """Quality + exit-layer stats for forward_active_v2-like outputs (logits [N,T,V], exit [N,T])."""
    pe = torch.arange(8, T - 1)
    te = types[pe]
    gold = X[:, 1:][:, pe].cpu()
    lg = logits.float().cpu()
    ex = exit_layer.cpu()
    ok = lg[:, pe].argmax(-1) == gold
    el_pe = ex[:, pe].float() + 1.0
    return {
        "acc": float(ok.float().mean()),
        "easy": float(ok[:, te == 0].float().mean()),
        "hard": float(ok[:, te == 1].float().mean()),
        "avg_layers_eval": float(el_pe.mean()),
        "avg_layers_all": float((ex.float() + 1.0).mean()),
        "frac_exit_before_last": float((ex < L - 1).float().mean()),
    }


def ece_binary(conf, correct, n_bins=10):
    """Expected / max calibration error for binary correctness with equal-width bins.

    conf: 1-D probabilities in [0,1]; correct: 1-D bool/0-1. Empty bins are skipped and
    ECE = sum_m (n_m/N) |acc_m - conf_m|. Returns ECE, MCE and the bin table.
    """
    conf = np.asarray(conf, dtype=np.float64).reshape(-1)
    correct = np.asarray(correct, dtype=np.float64).reshape(-1)
    n = int(conf.size)
    if n == 0:
        return {"ece": 0.0, "mce": 0.0, "n": 0, "n_bins": int(n_bins),
                "mean_conf": None, "mean_acc": None, "bins": []}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin index: values == 1.0 go to the last bin
    bi = np.clip(np.searchsorted(edges[1:-1], conf, side="right"), 0, n_bins - 1)
    rows, sq = [], 0.0
    mce = 0.0
    for m in range(n_bins):
        sel = bi == m
        cnt = int(sel.sum())
        if cnt == 0:
            rows.append({"lo": float(edges[m]), "hi": float(edges[m + 1]), "count": 0,
                         "conf_mean": None, "acc_mean": None, "abs_gap": None})
            continue
        cm = float(conf[sel].mean())
        am = float(correct[sel].mean())
        gap = abs(am - cm)
        sq += (cnt / n) * gap
        mce = max(mce, gap)
        rows.append({"lo": float(edges[m]), "hi": float(edges[m + 1]), "count": cnt,
                     "conf_mean": cm, "acc_mean": am, "abs_gap": gap})
    return {"ece": float(sq), "mce": float(mce), "n": n, "n_bins": int(n_bins),
            "mean_conf": float(conf.mean()), "mean_acc": float(correct.mean()), "bins": rows}


def nll_temperature(logits, targets, t_min=0.05, t_max=20.0, n_grid=200, max_fit_n=20000):
    """Global temperature scaling: find T>0 minimizing CE(softmax(logits/T), targets).

    logits: torch float [N,V]; targets: torch long [N]. Deterministic log-grid + golden
    search; for speed the search uses an evenly spaced subsample of at most max_fit_n
    examples, while nll_raw/nll_scaled are evaluated on all N. No optimizer dependency.
    """
    logits = logits.float().cpu()
    targets = targets.long().cpu()
    n = int(targets.numel())
    if n == 0:
        return {"temperature": 1.0, "nll_raw": 0.0, "nll_scaled": 0.0, "n": 0}
    if n > max_fit_n:
        fidx = torch.linspace(0, n - 1, max_fit_n).long()
        fit_logits, fit_targets = logits[fidx], targets[fidx]
    else:
        fit_logits, fit_targets = logits, targets
    def nll_fit(t):
        return float(torch.nn.functional.cross_entropy(fit_logits / float(t), fit_targets, reduction="mean"))
    def nll_all(t):
        return float(torch.nn.functional.cross_entropy(logits / float(t), targets, reduction="mean"))
    raw = nll_all(1.0)
    grid = np.exp(np.linspace(math.log(t_min), math.log(t_max), n_grid))
    vals = [nll_fit(t) for t in grid]
    j = int(np.argmin(vals))
    # local golden-section refinement in log-space around best grid point
    lo = math.log(grid[max(0, j - 1)]) if j > 0 else math.log(t_min)
    hi = math.log(grid[min(n_grid - 1, j + 1)]) if j < n_grid - 1 else math.log(t_max)
    for _ in range(40):
        m1 = lo + 0.382 * (hi - lo)
        m2 = lo + 0.618 * (hi - lo)
        if nll_fit(math.exp(m1)) <= nll_fit(math.exp(m2)):
            hi = m2
        else:
            lo = m1
    t_best = float(math.exp(0.5 * (lo + hi)))
    return {"temperature": t_best, "nll_raw": raw, "nll_scaled": nll_all(t_best), "n": n,
            "n_fit": int(fit_targets.numel())}

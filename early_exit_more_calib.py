"""#5e E4 (low-priority, cheap): validation-calibrated exit threshold + ECE on the
existing #5d scaled checkpoints (no retraining; read-only).

Uses a NEW held-out validation split gen_lm(2000, T=64, seed=303) (train seed 101,
test seed 202 as in #5d) and the existing test split seed=202.

For each seed / threshold in {0.1,...,0.99}:
  - run forward_active_v2 (the actual batched active path; proj KV rule)
  - val/test accuracy + exit-layer stats
  - ECE of exit-head confidence vs correctness at eval target positions i=8..62
Threshold selection (pre-registered): on val, among thresholds whose val accuracy
is within 0.5pp of full-depth val accuracy, pick the one with minimum average
layers on eval positions (tie: higher val acc, then smaller threshold). Report the
selected threshold's test accuracy and ECE.

Calibration: on val, fit one global temperature T (NLL-minimizing, log-grid +
golden search on up to 20k evenly spaced tokens; raw/scaled NLL evaluated on all
tokens) for the full head and for active exit logits at every threshold. Apply the
VAL-fitted T to the disjoint test split and report test ECE/NLL after scaling
(plus an in-split-on-test T fit only as a reference). This is a diagnostic; it
does not reopen the #5d stop-loss or claim latency gains.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from early_exit import EarlyExitLM, gen_lm
from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import ece_binary, nll_temperature, now_iso


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                        d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, {"path": path, "seed": ck.get("seed"), "d": cfg["d"], "L": cfg["L"],
                   "n_heads": cfg["n_heads"], "d_ff": cfg["d_ff"], "T": cfg["T"],
                   "n_params": int(sum(p.numel() for p in model.parameters()))}


@torch.no_grad()
def full_logits(model, Xin, bs):
    return torch.cat([forward_full_fast(model, Xin[i:i + bs]).float().cpu()
                      for i in range(0, Xin.shape[0], bs)], 0)


@torch.no_grad()
def active_out(model, Xin, thr, bs):
    lgs, exs = [], []
    for i in range(0, Xin.shape[0], bs):
        lg, ex = forward_active_v2(model, Xin[i:i + bs], float(thr))
        lgs.append(lg.float().cpu())
        exs.append(ex.cpu())
    return torch.cat(lgs, 0), torch.cat(exs, 0)


def raw_calibration(logits_eval, gold_eval, ok_eval, n_bins):
    """Raw ECE/MCE/NLL of max-softmax confidence on the evaluated target positions."""
    V = logits_eval.shape[-1]
    conf = torch.softmax(logits_eval, dim=-1).max(-1).values
    e = ece_binary(conf.numpy(), ok_eval.numpy(), n_bins)
    nll = float(F.cross_entropy(logits_eval.reshape(-1, V), gold_eval.reshape(-1)))
    return {"ece": e["ece"], "mce": e["mce"], "mean_conf": e["mean_conf"],
            "mean_acc": e["mean_acc"], "nll": nll, "bins": e["bins"]}


def scaled_calibration(logits_eval, gold_eval, ok_eval, T, n_bins):
    """ECE/MCE/NLL after dividing logits by a fixed temperature T (>0)."""
    V = logits_eval.shape[-1]
    T = float(T)
    conf = torch.softmax(logits_eval / T, dim=-1).max(-1).values
    e = ece_binary(conf.numpy(), ok_eval.numpy(), n_bins)
    nll = float(F.cross_entropy(logits_eval.reshape(-1, V) / T, gold_eval.reshape(-1)))
    return {"ece": e["ece"], "mce": e["mce"], "mean_conf": e["mean_conf"],
            "mean_acc": e["mean_acc"], "nll": nll, "bins": e["bins"]}


def fit_temperature(logits_eval, gold_eval):
    V = logits_eval.shape[-1]
    fit = nll_temperature(logits_eval.reshape(-1, V), gold_eval.reshape(-1))
    return float(fit["temperature"]), fit


def full_stats(logits, X, types, T, n_bins):
    pe = torch.arange(8, T - 1)
    te = types[pe]
    gold = X[:, 1:][:, pe].cpu()
    lg = logits[:, pe, :].float()
    pred = lg.argmax(-1)
    ok = pred == gold
    raw = raw_calibration(lg, gold, ok, n_bins)
    return {
        "acc": float(ok.float().mean()),
        "easy": float(ok[:, te == 0].float().mean()),
        "hard": float(ok[:, te == 1].float().mean()),
        "raw": raw,
        "logits_eval": lg, "gold_eval": gold, "ok_eval": ok,
    }


def active_stats(logits, exit_layer, X, types, T, L, n_bins):
    pe = torch.arange(8, T - 1)
    te = types[pe]
    gold = X[:, 1:][:, pe].cpu()
    lg = logits[:, pe, :].float()
    pred = lg.argmax(-1)
    ok = pred == gold
    raw = raw_calibration(lg, gold, ok, n_bins)
    ex = exit_layer.float()
    el = ex + 1.0
    el_pe = el[:, pe]
    return {
        "acc": float(ok.float().mean()),
        "easy": float(ok[:, te == 0].float().mean()),
        "hard": float(ok[:, te == 1].float().mean()),
        "avg_layers_eval": float(el_pe.mean()),
        "avg_layers_all": float(el.mean()),
        "easy_avg_layers": float(el_pe[:, te == 0].mean()),
        "hard_avg_layers": float(el_pe[:, te == 1].mean()),
        "frac_exit_before_last": float((exit_layer < L - 1).float().mean()),
        "raw": raw,
        "logits_eval": lg, "gold_eval": gold, "ok_eval": ok,
    }


def select_threshold(val_table, full_val_acc, tol=0.005):
    """val acc within tol of full; minimize avg_layers_eval; tie: higher acc, then smaller thr."""
    elig = [r for r in val_table if r["acc"] >= full_val_acc - tol]
    if not elig:
        return None
    elig.sort(key=lambda r: (r["avg_layers_eval"], -r["acc"], r["threshold"]))
    return elig[0]["threshold"]


def row_from_stats(st, T_used, n_bins, split, val_temps=None):
    """Flatten a stats dict into a JSON row; for test apply val-fitted temperature."""
    raw = st["raw"]
    row = {k: v for k, v in st.items() if k not in ("logits_eval", "gold_eval", "ok_eval", "raw")}
    row.update({
        "ece_raw": raw["ece"], "mce_raw": raw["mce"], "mean_conf_raw": raw["mean_conf"],
        "mean_acc": raw["mean_acc"], "nll_raw": raw["nll"], "bins": raw["bins"],
    })
    if split == "val":
        T, fit = fit_temperature(st["logits_eval"], st["gold_eval"])
        sc = scaled_calibration(st["logits_eval"], st["gold_eval"], st["ok_eval"], T, n_bins)
        row.update({
            "temperature_fit": "val_in_split", "temperature": T,
            "ece_scaled": sc["ece"], "mce_scaled": sc["mce"],
            "mean_conf_scaled": sc["mean_conf"], "nll_scaled": sc["nll"],
            "bins_scaled": sc["bins"],
            "temperature_fit_note": f"fit n={fit.get('n_fit')}; raw/scaled NLL on all {fit.get('n')}",
        })
        return row, T
    # test split: primary = val-fitted temperature; in-split-on-test fit is reference only
    T = float(val_temps)
    sc = scaled_calibration(st["logits_eval"], st["gold_eval"], st["ok_eval"], T, n_bins)
    T_test, _ = fit_temperature(st["logits_eval"], st["gold_eval"])
    sc_test = scaled_calibration(st["logits_eval"], st["gold_eval"], st["ok_eval"], T_test, n_bins)
    row.update({
        "temperature_fit": "val_fitted_applied_to_test", "temperature": T,
        "ece_scaled": sc["ece"], "mce_scaled": sc["mce"],
        "mean_conf_scaled": sc["mean_conf"], "nll_scaled": sc["nll"],
        "bins_scaled": sc["bins"],
        "temperature_in_split_test": T_test,
        "ece_scaled_in_split_test": sc_test["ece"], "nll_scaled_in_split_test": sc_test["nll"],
    })
    return row, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(os.path.join(HERE, f"exit_scaled_s{i}.pt") for i in (0, 1, 2)))
    ap.add_argument("--seed_labels", default="0,1,2")
    ap.add_argument("--thresholds", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99")
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--val_n", type=int, default=2000)
    ap.add_argument("--val_seed", type=int, default=303)
    ap.add_argument("--test_n", type=int, default=2000)
    ap.add_argument("--test_seed", type=int, default=202)
    ap.add_argument("--eval_bs", type=int, default=128)
    ap.add_argument("--n_bins", type=int, default=10)
    ap.add_argument("--tolerance_pp", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_more_calib.json"))
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed model entries from existing --out (same schema)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for E4 calibration")
    device = "cuda"
    torch.cuda.set_device(0)
    paths = [x.strip() for x in args.models.split(",") if x.strip()]
    labels = [x.strip() for x in args.seed_labels.split(",")]
    assert len(paths) == len(labels), "models/seed_labels length mismatch"
    thresholds = [float(x) for x in args.thresholds.split(",")]
    tol = args.tolerance_pp / 100.0
    Xval, types_val = gen_lm(args.val_n, T=args.T, seed=args.val_seed, device=device)
    Xtest, types_test = gen_lm(args.test_n, T=args.T, seed=args.test_seed, device=device)
    out = {
        "meta": {"created": now_iso(), "argv": sys.argv, "torch": torch.__version__,
                 "gpu": torch.cuda.get_device_name(0),
                 "splits": {"val": {"n": args.val_n, "seed": args.val_seed,
                                    "note": "NEW held-out split; same generator as #5d"},
                            "test": {"n": args.test_n, "seed": args.test_seed,
                                     "note": "same split as #5d"},
                            "train": {"n": 30000, "seed": 101, "note": "same as #5d"}},
                 "ece_bins": args.n_bins,
                 "ece_definition": "10 equal-width [0,1] bins on eval positions i=8..62; confidence = max softmax at the chosen exit layer (full: final head); empty bins skipped; ECE = sum (n_m/N)|acc_m-conf_m|",
                 "selection_rule": "val acc >= full_val_acc - 0.5pp; minimize avg_layers_eval on eval positions; tie higher acc then smaller threshold",
                 "temperature_rule": "global scalar T fitted on val (NLL-min); test rows' primary scaled ECE/NLL use the VAL-fitted T; in-split-on-test fit is reference only"},
        "config": vars(args), "models": {},
    }
    if args.resume and os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            for lab, m in old.get("models", {}).items():
                if isinstance(m, dict) and "splits" in m and "val_temperatures" in m:
                    out["models"][lab] = m
            out["meta"]["resumed_from"] = old.get("meta", {}).get("created")
            print(f"[resume] reused {list(out['models'].keys())} completed models", flush=True)
        except Exception as e:
            print(f"[resume] failed to load {args.out}: {e!r}; starting fresh", flush=True)

    def save():
        out["summary"] = build_summary(out, thresholds, tol, args)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1, default=str)

    for path, lab in zip(paths, labels):
        if args.resume and lab in out["models"]:
            print(f"[s{lab}] already complete in {args.out}; skipping (resume)", flush=True)
            continue
        print(f"\n===== calibration seed {lab}: {path} =====", flush=True)
        model, meta = load_model(path, device)
        T, L = args.T, model.L
        r = {"meta": meta, "splits": {}, "val_temperatures": {}}
        logit_cache = {}
        val_temps = {}
        for split, X, types in (("val", Xval, types_val), ("test", Xtest, types_test)):
            Xin = X[:, :-1].contiguous()
            fl = full_logits(model, Xin, args.eval_bs)
            fs = full_stats(fl, X, types, T, args.n_bins)
            sres = {"full": None, "thresholds": {}}
            if split == "val":
                row, Tfit = row_from_stats(fs, None, args.n_bins, "val")
                val_temps["full"] = Tfit
                r["val_temperatures"]["full"] = Tfit
            else:
                row, _ = row_from_stats(fs, None, args.n_bins, "test", val_temps=val_temps["full"])
            sres["full"] = row
            print(f"[s{lab} {split}] FULL: acc {row['acc']:.4f} easy {row['easy']:.4f} hard {row['hard']:.4f} "
                  f"ECE {row['ece_raw']:.4f} (conf {row['mean_conf_raw']:.3f} acc {row['mean_acc']:.3f}) "
                  f"T {row['temperature']:.3f} ECE* {row['ece_scaled']:.4f} NLL {row['nll_raw']:.4f}->{row['nll_scaled']:.4f}",
                  flush=True)
            for thr in thresholds:
                key = f"{thr:g}"
                lg, ex = active_out(model, Xin, thr, args.eval_bs)
                logit_cache[(split, thr)] = (lg, ex)
                st = active_stats(lg, ex, X, types, T, L, args.n_bins)
                if split == "val":
                    row, Tfit = row_from_stats(st, None, args.n_bins, "val")
                    val_temps[thr] = Tfit
                    r["val_temperatures"][key] = Tfit
                else:
                    row, _ = row_from_stats(st, None, args.n_bins, "test", val_temps=val_temps[thr])
                sres["thresholds"][key] = row
                print(f"[s{lab} {split}] thr {thr:.2f}: acc {row['acc']:.4f} easy {row['easy']:.4f} "
                      f"hard {row['hard']:.4f} avgL eval {row['avg_layers_eval']:.2f} "
                      f"ECE {row['ece_raw']:.4f} (conf {row['mean_conf_raw']:.3f} acc {row['mean_acc']:.3f}) "
                      f"T {row['temperature']:.3f} ECE* {row['ece_scaled']:.4f} NLL {row['nll_raw']:.4f}->{row['nll_scaled']:.4f}",
                      flush=True)
            r["splits"][split] = sres

        # ---- per-seed val threshold selection ----
        val_thr_rows = [dict(threshold=thr, **{kk: r["splits"]["val"]["thresholds"][f"{thr:g}"][kk]
                                               for kk in ("acc", "avg_layers_eval", "ece_raw")})
                        for thr in thresholds]
        full_val_acc = r["splits"]["val"]["full"]["acc"]
        tau = select_threshold(val_thr_rows, full_val_acc, tol)
        sel = {"criterion": f"val acc >= full_val_acc({full_val_acc:.6f}) - {args.tolerance_pp}pp; "
                            "min avg_layers_eval; tie higher acc then smaller thr",
               "tau_star": tau,
               "val_candidates": [{"threshold": x["threshold"], "acc": x["acc"],
                                   "avg_layers_eval": x["avg_layers_eval"],
                                   "eligible": x["acc"] >= full_val_acc - tol} for x in val_thr_rows]}
        if tau is not None:
            k = f"{tau:g}"
            vt = r["splits"]["val"]["thresholds"][k]
            tt = r["splits"]["test"]["thresholds"][k]
            keep = ("acc", "easy", "hard", "avg_layers_eval", "avg_layers_all", "easy_avg_layers",
                    "hard_avg_layers", "frac_exit_before_last", "ece_raw", "mce_raw", "mean_conf_raw",
                    "nll_raw", "ece_scaled", "mce_scaled", "mean_conf_scaled", "nll_scaled")
            sel.update({
                "val_at_tau": {kk: vt[kk] for kk in keep},
                "test_at_tau": {kk: tt[kk] for kk in keep},
                "test_full": {kk: r["splits"]["test"]["full"][kk] for kk in
                              ("acc", "easy", "hard", "ece_raw", "ece_scaled", "nll_raw", "nll_scaled")},
                "val_full": {kk: r["splits"]["val"]["full"][kk] for kk in
                             ("acc", "easy", "hard", "ece_raw", "ece_scaled", "nll_raw", "nll_scaled")},
                "temp_from_val": r["val_temperatures"][k],
                "test_quality_loss_pp_vs_full": (r["splits"]["test"]["full"]["acc"] - tt["acc"]) * 100.0,
                "test_avg_layers_saved_vs_full_L": L - tt["avg_layers_eval"],
            })
        r["selection"] = sel
        out["models"][lab] = r
        save()
        print(f"[s{lab}] tau* {tau} | val acc@tau {sel.get('val_at_tau', {}).get('acc')} avgL {sel.get('val_at_tau', {}).get('avg_layers_eval')} "
              f"| test acc@tau {sel.get('test_at_tau', {}).get('acc')} avgL {sel.get('test_at_tau', {}).get('avg_layers_eval')} "
              f"ECE {sel.get('test_at_tau', {}).get('ece_raw')} ECE*(T_val) {sel.get('test_at_tau', {}).get('ece_scaled')}", flush=True)
        del model, logit_cache
        torch.cuda.empty_cache()

    save()
    print(f"\n[saved] {args.out}", flush=True)
    print(json.dumps({k: v for k, v in out["summary"].items() if k in ("per_seed", "pooled", "full_mean")},
                     ensure_ascii=False)[:2500], flush=True)


def build_summary(out, thresholds, tol, args):
    summary = {"per_seed": {}, "pooled": {}, "fixed_thresholds_mean": {}, "full_mean": {}}
    labs = list(out.get("models", {}).keys())
    if not labs:
        return summary
    for lab in labs:
        r = out["models"][lab]
        s = r["selection"]
        if s.get("tau_star") is None:
            continue
        summary["per_seed"][lab] = {
            "tau_star": s["tau_star"],
            "val_full_acc": s["val_full"]["acc"], "val_acc_at_tau": s["val_at_tau"]["acc"],
            "test_full_acc": s["test_full"]["acc"], "test_acc_at_tau": s["test_at_tau"]["acc"],
            "test_quality_loss_pp_vs_full": s["test_quality_loss_pp_vs_full"],
            "val_avg_layers_eval_at_tau": s["val_at_tau"]["avg_layers_eval"],
            "test_avg_layers_eval_at_tau": s["test_at_tau"]["avg_layers_eval"],
            "val_ece_at_tau": s["val_at_tau"]["ece_raw"], "test_ece_at_tau": s["test_at_tau"]["ece_raw"],
            "test_ece_at_tau_with_val_temp": s["test_at_tau"]["ece_scaled"],
            "test_nll_at_tau_raw": s["test_at_tau"]["nll_raw"],
            "test_nll_at_tau_with_val_temp": s["test_at_tau"]["nll_scaled"],
            "temp_from_val": s["temp_from_val"],
            "val_full_ece": s["val_full"]["ece_raw"], "test_full_ece": s["test_full"]["ece_raw"],
            "test_full_ece_with_val_temp": s["test_full"]["ece_scaled"],
            "val_full_ece_with_val_temp": s["val_full"]["ece_scaled"],
            "test_full_nll_raw": s["test_full"]["nll_raw"],
            "test_full_nll_with_val_temp": s["test_full"]["nll_scaled"],
        }
    for thr in thresholds:
        k = f"{thr:g}"
        rows_val = [out["models"][l]["splits"]["val"]["thresholds"][k] for l in labs]
        rows_test = [out["models"][l]["splits"]["test"]["thresholds"][k] for l in labs]
        summary["fixed_thresholds_mean"][k] = {
            "val_acc": float(np.mean([x["acc"] for x in rows_val])),
            "val_avg_layers_eval": float(np.mean([x["avg_layers_eval"] for x in rows_val])),
            "test_acc": float(np.mean([x["acc"] for x in rows_test])),
            "test_easy": float(np.mean([x["easy"] for x in rows_test])),
            "test_hard": float(np.mean([x["hard"] for x in rows_test])),
            "test_avg_layers_eval": float(np.mean([x["avg_layers_eval"] for x in rows_test])),
            "test_avg_layers_all": float(np.mean([x["avg_layers_all"] for x in rows_test])),
            "test_ece_raw": float(np.mean([x["ece_raw"] for x in rows_test])),
            "test_ece_temp_from_val": float(np.mean([x["ece_scaled"] for x in rows_test])),
            "test_nll_raw": float(np.mean([x["nll_raw"] for x in rows_test])),
            "test_nll_temp_from_val": float(np.mean([x["nll_scaled"] for x in rows_test])),
            "test_mean_conf_raw": float(np.mean([x["mean_conf_raw"] for x in rows_test])),
            "test_mean_acc": float(np.mean([x["mean_acc"] for x in rows_test])),
            "temp_from_val_mean": float(np.mean([out["models"][l]["val_temperatures"][k] for l in labs])),
        }
    full_val = [out["models"][l]["splits"]["val"]["full"] for l in labs]
    full_test = [out["models"][l]["splits"]["test"]["full"] for l in labs]
    summary["full_mean"] = {
        "val_acc": float(np.mean([x["acc"] for x in full_val])),
        "val_ece_raw": float(np.mean([x["ece_raw"] for x in full_val])),
        "val_ece_temp_from_val": float(np.mean([x["ece_scaled"] for x in full_val])),
        "val_nll_raw": float(np.mean([x["nll_raw"] for x in full_val])),
        "val_nll_temp_from_val": float(np.mean([x["nll_scaled"] for x in full_val])),
        "test_acc": float(np.mean([x["acc"] for x in full_test])),
        "test_easy": float(np.mean([x["easy"] for x in full_test])),
        "test_hard": float(np.mean([x["hard"] for x in full_test])),
        "test_ece_raw": float(np.mean([x["ece_raw"] for x in full_test])),
        "test_ece_temp_from_val": float(np.mean([x["ece_scaled"] for x in full_test])),
        "test_nll_raw": float(np.mean([x["nll_raw"] for x in full_test])),
        "test_nll_temp_from_val": float(np.mean([x["nll_scaled"] for x in full_test])),
        "test_mean_conf_raw": float(np.mean([x["mean_conf_raw"] for x in full_test])),
        "test_mean_acc": float(np.mean([x["mean_acc"] for x in full_test])),
        "temp_from_val_mean": float(np.mean([out["models"][l]["val_temperatures"]["full"] for l in labs])),
    }
    mean_full_val = summary["full_mean"]["val_acc"]
    pooled_val_thr = [dict(threshold=thr,
                           acc=summary["fixed_thresholds_mean"][f"{thr:g}"]["val_acc"],
                           avg_layers_eval=summary["fixed_thresholds_mean"][f"{thr:g}"]["val_avg_layers_eval"])
                      for thr in thresholds]
    tau_pool = select_threshold(pooled_val_thr, mean_full_val, tol)
    summary["pooled"] = {
        "full_val_acc_mean": mean_full_val,
        "full_test_acc_mean": summary["full_mean"]["test_acc"],
        "full_val_ece_mean": summary["full_mean"]["val_ece_raw"],
        "full_test_ece_mean": summary["full_mean"]["test_ece_raw"],
        "tau_star_pooled": tau_pool,
        "val_threshold_table": pooled_val_thr,
        "test_threshold_table": [{"threshold": thr, **{kk: summary["fixed_thresholds_mean"][f"{thr:g}"][kk]
                                                      for kk in ("test_acc", "test_avg_layers_eval", "test_ece_raw",
                                                                 "test_ece_temp_from_val", "test_nll_temp_from_val")}}
                                  for thr in thresholds],
    }
    if tau_pool is not None:
        kp = f"{tau_pool:g}"
        x = summary["fixed_thresholds_mean"][kp]
        summary["pooled"]["at_tau_star_pooled"] = {
            "test_acc_mean": x["test_acc"],
            "test_avg_layers_eval_mean": x["test_avg_layers_eval"],
            "test_ece_raw_mean": x["test_ece_raw"],
            "test_ece_temp_from_val_mean": x["test_ece_temp_from_val"],
            "test_nll_raw_mean": x["test_nll_raw"],
            "test_nll_temp_from_val_mean": x["test_nll_temp_from_val"],
            "temp_from_val_mean": x["temp_from_val_mean"],
            "test_quality_loss_pp_vs_full": (summary["full_mean"]["test_acc"] - x["test_acc"]) * 100.0,
        }
    return summary


if __name__ == "__main__":
    main()

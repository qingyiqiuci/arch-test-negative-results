"""6-02 adaptive compression pilot (Round 25 optional, timeboxed).

Two-stage triage: run the cheap c9 model (perceiver2 c9, e2e 6.877M FLOPs);
use a FREE error signal from the c9 logits (entropy / 1-maxprob / -margin;
no extra c6 run, no extra forward) and a threshold tau chosen on a fresh val
set (seed 303) to decide whether to rerun the c6 model (e2e 8.619M) and use
its prediction. Test = fixed 3000 examples (seed 202), evaluated once with the
val-selected tau.

The JEPA predictor weights were NOT saved in jepa_v2 checkpoints, and a
predictor-MSE signal would require a second masked front-end forward
(3.711M) + predictor (~2M) -> not free. `--mode predictor` replays the c9
JEPA pre-training (deterministic seed) to recover the predictor and reports
the predictor-MSE diagnostic with its extra FLOPs (expected non-viable).

Outputs: jepa_adaptive.json, jepa_adaptive.log (main); optional
jepa_adaptive_predictor.json + jepa_adaptive_pred_c9_s*.pt (diagnostic).
No exclusive timing; FLOPs are analytic from jepa_cost.json. No AGI claims.
"""
import argparse, copy, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from compression import DEV, gen_data
from jepa_v2 import (L, Tee, make_model, set_seed, encode_latents, DeepPredictor,
                     make_mask_bank, apply_mask_bank, train_jepa_pre)


def base_cfg():
    return dict(d=128, n_layers=4, n_heads=4, d_ff=256, d_ff_p=256, n_train=30000,
                n_test=3000, bs=128, lr=1.2e-3, pre_lr=1.2e-3, lr_min=1e-4,
                wd=0.01, ema=0.99, mask_mode="span", n_blocks=2, block_min=2,
                block_max=4, bank_size=512, mask_seed=0, pred_depth=2, pred_dff=256)


def load_model(mode, c, path, cfg):
    set_seed(0)
    m = make_model(mode, c, cfg)
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


@torch.no_grad()
def logits_of(model, X, bs=256):
    out = []
    for i in range(0, X.shape[0], bs):
        out.append(model(X[i:i + bs]).float().cpu())
    return torch.cat(out)


def signals_from_logits(logits):
    p = torch.softmax(logits, dim=-1)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    maxprob_err = 1.0 - p.max(-1).values
    top2 = logits.topk(2, dim=-1).values
    margin_neg = -(top2[:, 0] - top2[:, 1])
    return {"entropy": ent.numpy(), "maxprob_err": maxprob_err.numpy(),
            "margin_neg": margin_neg.numpy()}


def auroc(score, y):
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=bool)
    n1 = int(y.sum())
    n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(score), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def triage_at(sig, c9_pred, c6_pred, y, tau):
    """rerun c6 where sig > tau; returns metrics."""
    rerun = sig > tau
    pred = np.where(rerun, c6_pred, c9_pred)
    c9_wrong = c9_pred != y
    n = len(y)
    return {
        "tau": float(tau) if np.isfinite(tau) else (float("inf") if tau > 0 else float("-inf")),
        "rerun_rate": float(rerun.mean()),
        "acc": float((pred == y).mean()),
        "accepted_c9_acc": float((c9_pred[~rerun] == y[~rerun]).mean()) if (~rerun).any() else None,
        "rerun_c9_acc": float((c9_pred[rerun] == y[rerun]).mean()) if rerun.any() else None,
        "rerun_c6_acc": float((c6_pred[rerun] == y[rerun]).mean()) if rerun.any() else None,
        "n_rerun": int(rerun.sum()),
        "n_c9_wrong": int(c9_wrong.sum()),
        "c9_error_recall": float((rerun & c9_wrong).sum() / max(1, c9_wrong.sum())),
        "rerun_precision": float((rerun & c9_wrong).sum() / max(1, rerun.sum())),
        "n_fixed_by_c6": int((rerun & c9_wrong & (c6_pred == y)).sum()),
        "n_harmed_by_c6": int((rerun & (~c9_wrong) & (c6_pred != y)).sum()),
    }


def flops_avg(r, c9f, c6f):
    return {"two_pass": c9f + r * c6f, "delta": c9f + r * (c6f - c9f)}


def run_main(args, log):
    cfg = base_cfg()
    cost = json.load(open(os.path.join(HERE, "jepa_cost.json"), encoding="utf-8"))
    c9f = cost["variants"]["perceiver2_c9"]["flops_per_seq"]["e2e_flops"]
    c6f = cost["variants"]["perceiver2_c6"]["flops_per_seq"]["e2e_flops"]
    log(f"FLOPs/seq: c9 {c9f/1e6:.3f}M, c6 {c6f/1e6:.3f}M, delta {(c6f-c9f)/1e6:.3f}M")
    Xval, Yval = gen_data(args.n_val, seed=args.val_seed)
    Xtest, Ytest = gen_data(args.n_test, seed=args.test_seed)
    yv = Yval.cpu().numpy()
    yt = Ytest.cpu().numpy()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {k: v for k, v in vars(args).items()},
           "flops": {"c9_e2e": c9f, "c6_e2e": c6f, "delta": c6f - c9f},
           "val": {"n": args.n_val, "seed": args.val_seed},
           "test": {"n": args.n_test, "seed": args.test_seed},
           "per_seed": {}}
    signals = ["entropy", "maxprob_err", "margin_neg"]
    corr_models = ["c6_jepa_ft", "c6_sup_long"]
    for seed in seeds:
        c9path = os.path.join(HERE, f"jepa_v2_ckpt_jepa_hop2_perceiver2_c9_jepa_ft_s{seed}.pt")
        c6jpath = os.path.join(HERE, f"jepa_v2_ckpt_jepa_hop2_perceiver2_c6_jepa_ft_s{seed}.pt")
        c6spath = os.path.join(HERE, f"jepa_v2_ckpt_perceiver_hop2_perceiver2_c6_sup_long_s{seed}.pt")
        m9 = load_model("perceiver2", 9, c9path, cfg)
        m6j = load_model("perceiver2", 6, c6jpath, cfg)
        m6s = load_model("perceiver2", 6, c6spath, cfg)
        lv9, lt9 = logits_of(m9, Xval), logits_of(m9, Xtest)
        lv6j, lt6j = logits_of(m6j, Xval), logits_of(m6j, Xtest)
        lv6s, lt6s = logits_of(m6s, Xval), logits_of(m6s, Xtest)
        del m9, m6j, m6s
        p9v, p9t = lv9.argmax(-1).numpy(), lt9.argmax(-1).numpy()
        p6jv, p6jt = lv6j.argmax(-1).numpy(), lt6j.argmax(-1).numpy()
        p6sv, p6st = lv6s.argmax(-1).numpy(), lt6s.argmax(-1).numpy()
        sv = signals_from_logits(lv9)
        st = signals_from_logits(lt9)
        rec = {"c9_only": {"val_acc": float((p9v == yv).mean()), "test_acc": float((p9t == yt).mean())},
               "c6_jepa_ft": {"val_acc": float((p6jv == yv).mean()), "test_acc": float((p6jt == yt).mean())},
               "c6_sup_long": {"val_acc": float((p6sv == yv).mean()), "test_acc": float((p6st == yt).mean())},
               "signals": {}}
        log(f"[seed {seed}] c9-only val {rec['c9_only']['val_acc']:.4f} test {rec['c9_only']['test_acc']:.4f} | "
            f"c6_jepa_ft val {rec['c6_jepa_ft']['val_acc']:.4f} test {rec['c6_jepa_ft']['test_acc']:.4f} | "
            f"c6_sup_long val {rec['c6_sup_long']['val_acc']:.4f} test {rec['c6_sup_long']['test_acc']:.4f}")
        for sig in signals:
            s = {"auroc_val": auroc(sv[sig], p9v != yv), "auroc_test": auroc(st[sig], p9t != yt),
                 "selected": {}}
            for cm in corr_models:
                p6v = p6jv if cm == "c6_jepa_ft" else p6sv
                p6t = p6jt if cm == "c6_jepa_ft" else p6st
                target = float((p6v == yv).mean())  # match correction model's own val acc
                # candidate taus: sorted unique signal values; rerun = sig > tau
                cands = np.unique(sv[sig])
                best = None
                for tau in cands:
                    m = triage_at(sv[sig], p9v, p6v, yv, tau)
                    if m["acc"] >= target - 1e-12:
                        if best is None or tau > best[0]:
                            best = (tau, m)
                if best is None:
                    # rerun all (tau = -inf) always reproduces c6-only
                    tau = float(np.min(sv[sig]) - 1.0)
                    mval = triage_at(sv[sig], p9v, p6v, yv, tau)
                    note = "no finite tau reaches target; tau=-inf (rerun all)"
                else:
                    tau, mval = best
                    note = "largest tau with val_acc >= target"
                mtest = triage_at(st[sig], p9t, p6t, yt, tau)
                fv = flops_avg(mval["rerun_rate"], c9f, c6f)
                ft = flops_avg(mtest["rerun_rate"], c9f, c6f)
                s["selected"][cm] = {
                    "target_val_acc": target, "tau": float(tau) if np.isfinite(tau) else (float("inf") if tau > 0 else float("-inf")),
                    "note": note, "val": {**mval, **{f"avg_flops_{k}": v for k, v in fv.items()}},
                    "test": {**mtest, **{f"avg_flops_{k}": v for k, v in ft.items()}},
                    "test_honest_saving_vs_c6": bool(ft["two_pass"] < c6f),
                    "test_delta_saving_vs_c6": bool(ft["delta"] < c6f),
                    "test_acc_ge_9999": bool(mtest["acc"] >= 0.9999),
                    "test_acc_ge_c6": bool(mtest["acc"] >= (p6t == yt).mean()),
                }
                log(f"  [seed {seed} {sig} {cm}] target_val {target:.4f} tau {tau:.5g} ({note}) | "
                    f"val acc {mval['acc']:.4f} r {mval['rerun_rate']:.4f} | "
                    f"test acc {mtest['acc']:.4f} r {mtest['rerun_rate']:.4f} "
                    f"avg2pass {ft['two_pass']/1e6:.3f}M avgdelta {ft['delta']/1e6:.3f}M")
            # fixed rerun-rate sweep on val/test (descriptive)
            sweep = []
            for r in (0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, 1.0):
                if r <= 0:
                    tau = float(np.max(sv[sig]) + 1.0)
                elif r >= 1:
                    tau = float(np.min(sv[sig]) - 1.0)
                else:
                    tau = float(np.quantile(sv[sig], 1.0 - r))
                mv = triage_at(sv[sig], p9v, p6jv, yv, tau)
                mt = triage_at(st[sig], p9t, p6jt, yt, tau)
                sweep.append({"target_r": r, "tau": tau,
                              "val_acc": mv["acc"], "val_rerun_rate": mv["rerun_rate"],
                              "test_acc": mt["acc"], "test_rerun_rate": mt["rerun_rate"],
                              "test_avg2pass": c9f + mt["rerun_rate"] * c6f,
                              "test_avgdelta": c9f + mt["rerun_rate"] * (c6f - c9f)})
            s["sweep_c6_jepa_ft"] = sweep
            # oracle: rerun exactly the c9 errors
            orc_v = triage_at(np.where(p9v != yv, 1.0, 0.0), p9v, p6jv, yv, 0.5)
            orc_t = triage_at(np.where(p9t != yt, 1.0, 0.0), p9t, p6jt, yt, 0.5)
            s["oracle_c6_jepa_ft"] = {"val": {**orc_v, "avg_flops_two_pass": c9f + orc_v["rerun_rate"] * c6f},
                                      "test": {**orc_t, "avg_flops_two_pass": c9f + orc_t["rerun_rate"] * c6f}}
            rec["signals"][sig] = s
        out["per_seed"][str(seed)] = rec

    # aggregate over seeds: primary = entropy, both correction models
    agg = {}
    for sig in signals:
        for cm in corr_models:
            for split in ("val", "test"):
                accs = [out["per_seed"][str(s)]["signals"][sig]["selected"][cm][split]["acc"] for s in seeds]
                rs = [out["per_seed"][str(s)]["signals"][sig]["selected"][cm][split]["rerun_rate"] for s in seeds]
                tp = [out["per_seed"][str(s)]["signals"][sig]["selected"][cm][split]["avg_flops_two_pass"] for s in seeds]
                dl = [out["per_seed"][str(s)]["signals"][sig]["selected"][cm][split]["avg_flops_delta"] for s in seeds]
                agg[f"{sig}|{cm}|{split}"] = {
                    "acc_mean": float(np.mean(accs)), "acc_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                    "acc_per_seed": [float(x) for x in accs],
                    "rerun_rate_mean": float(np.mean(rs)), "rerun_rate_per_seed": [float(x) for x in rs],
                    "avg_flops_two_pass_mean": float(np.mean(tp)),
                    "avg_flops_delta_mean": float(np.mean(dl))}
    out["aggregate"] = agg
    # also aggregate c9-only / c6-only test acc
    base = {}
    for k in ("c9_only", "c6_jepa_ft", "c6_sup_long"):
        for split in ("val", "test"):
            v = [out["per_seed"][str(s)][k][f"{split}_acc"] for s in seeds]
            base[f"{k}|{split}"] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                                     "per_seed": [float(x) for x in v]}
    out["baselines"] = base
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"saved {args.out}")
    log("===== aggregate (val-selected tau) =====")
    for k, a in agg.items():
        log(f"{k}: acc {a['acc_mean']:.4f}±{a['acc_sd']:.4f} rerun {a['rerun_rate_mean']:.4f} "
            f"avg2pass {a['avg_flops_two_pass_mean']/1e6:.3f}M avgdelta {a['avg_flops_delta_mean']/1e6:.3f}M")
    return out


def run_predictor(args, log):
    """Exploratory diagnostic: replay c9 JEPA pre-training to recover the
    predictor, compute per-example predictor MSE, and report its AUROC and
    cost-adjusted triage. NOT part of the primary free-signal criterion."""
    cfg = base_cfg()
    cfg["pre_steps"] = args.predictor_steps
    cost = json.load(open(os.path.join(HERE, "jepa_cost.json"), encoding="utf-8"))
    c9f = cost["variants"]["perceiver2_c9"]["flops_per_seq"]["e2e_flops"]
    c6f = cost["variants"]["perceiver2_c6"]["flops_per_seq"]["e2e_flops"]
    Xval, Yval = gen_data(args.n_val, seed=args.val_seed)
    Xtest, Ytest = gen_data(args.n_test, seed=args.test_seed)
    yv, yt = Yval.cpu().numpy(), Ytest.cpu().numpy()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": ("predictor weights were not saved in jepa_v2 ckpts; we replay the c9 "
                    "JEPA pre-training with the same seed to recover predictor + EMA target, "
                    "then compute per-example predictor MSE on val/test. Extra inference cost "
                    "= K * (masked c9 front-end forward + predictor forward) per example; "
                    "target full-input latents are reused from the first c9 pass."),
           "flops": {"c9_e2e": c9f, "c6_e2e": c6f, "delta": c6f - c9f},
           "per_seed": {}}
    for seed in seeds:
        set_seed(seed)
        model = make_model("perceiver2", 9, cfg)
        predictor = DeepPredictor(d=cfg["d"], M=L // 9, n_heads=cfg["n_heads"],
                                  depth=cfg["pred_depth"], d_ff=cfg["pred_dff"]).to(DEV)
        tmodel = copy.deepcopy(model)
        for p in tmodel.parameters():
            p.requires_grad_(False)
        bank_dev = make_mask_bank(cfg["mask_mode"], cfg["n_blocks"], cfg["block_min"],
                                  cfg["block_max"], cfg["bank_size"], cfg["mask_seed"]).to(DEV)
        log(f"[predictor seed {seed}] replaying c9 JEPA pre {args.predictor_steps} steps ...")
        pre = train_jepa_pre(cfg, model, predictor, tmodel, bank_dev, seed, log=log,
                             log_every=600, tag=f"c9 jepa_ft s{seed} replay",
                             pre_steps=args.predictor_steps)
        torch.save({"predictor_state_dict": predictor.state_dict(),
                    "seed": seed, "c": 9, "mode": "perceiver2",
                    "pre_final_mse": pre["pre_final_mse"]},
                   os.path.join(HERE, f"jepa_adaptive_pred_c9_s{seed}.pt"))
        # extra FLOPs of one masked front-end forward + predictor forward
        xb = Xval[:64]
        g = torch.Generator(device=DEV)
        g.manual_seed(seed * 7 + 3)
        with torch.no_grad():
            xm, _ = apply_mask_bank(xb, bank_dev, g)
        model.train(); predictor.train()
        def _fn():
            zm = encode_latents(model, xm)
            _ = predictor(zm)
        _fn()
        with FlopCounterMode(display=False) as fc:
            _fn()
        extra_per_example = fc.get_total_flops() / xb.shape[0]
        model.eval(); predictor.eval()
        # per-example predictor MSE: average over K mask patterns (deterministic)
        res = {"pre_final_mse": pre["pre_final_mse"], "pre_secs": pre["pre_secs"],
               "extra_flops_per_pattern": extra_per_example, "K": args.pred_mask_k}
        c9log_v = logits_of(model, Xval)  # pre-ft compressor classifier is not the deployed one; only latents used
        # c9 error labels from the deployed c9 jepa_ft checkpoint (logits in main JSON)
        for split, X, y in (("val", Xval, yv), ("test", Xtest, yt)):
            mses = []
            with torch.no_grad():
                zt = encode_latents(tmodel, X)
                for k in range(args.pred_mask_k):
                    gg = torch.Generator(device=DEV)
                    gg.manual_seed(seed * 1000 + k + (0 if split == "val" else 500))
                    xm, _ = apply_mask_bank(X, bank_dev, gg)
                    zm = encode_latents(model, xm)
                    pr = predictor(zm)
                    mses.append(((pr - zt) ** 2).mean(dim=(1, 2)).cpu().numpy())
            res[f"mse_{split}"] = np.mean(mses, axis=0).tolist()
        res["extra_flops_total"] = extra_per_example * args.pred_mask_k
        out["per_seed"][str(seed)] = res
        log(f"[predictor seed {seed}] pre_mse {pre['pre_final_mse']:.4f}; extra FLOPs/pattern "
            f"{extra_per_example/1e6:.3f}M x K={args.pred_mask_k} = {res['extra_flops_total']/1e6:.3f}M")
    with open(args.pred_out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"saved {args.pred_out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="main", choices=["main", "predictor", "all"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_val", type=int, default=3000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--val_seed", type=int, default=303)
    ap.add_argument("--test_seed", type=int, default=202)
    ap.add_argument("--predictor_steps", type=int, default=3000)
    ap.add_argument("--pred_mask_k", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "jepa_adaptive.json"))
    ap.add_argument("--pred_out", default=os.path.join(HERE, "jepa_adaptive_predictor.json"))
    ap.add_argument("--log", default=os.path.join(HERE, "jepa_adaptive.log"))
    args = ap.parse_args()
    log = Tee(args.log)
    log(f"\n===== jepa_adaptive.py start {time.strftime('%Y-%m-%d %H:%M:%S')} mode={args.mode} "
        f"torch={torch.__version__} dev={DEV} =====")
    if args.mode in ("main", "all"):
        run_main(args, log)
    if args.mode in ("predictor", "all"):
        run_predictor(args, log)
    log(f"===== jepa_adaptive.py done {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    log.close()


if __name__ == "__main__":
    main()

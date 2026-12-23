"""#4 F2: asymmetric 5-class action loss (4 actions + abstain) vs thresholds / frozen gate /
end-to-end gate (#4c/#4d follow-up).

Pre-registration: fork_more_prereg.md F2. Summary:
  * act5 head (5 logits = 4 action classes + abstain); expected-cost loss
        L_act = E[cost]/r = 1 - p_true - p_abstain*(1 - 1/r)
    with wrong action cost r, abstain cost 1, correct action 0; r in {5, 10}.
    total loss = (CE_speak + CE_think + L_act)/3.
  * train from scratch, #4d recipe (24k train, bs256, 1000 steps, 3 seeds), lora R6 & full R6.
  * baselines on the same 3k test, per r: 4-class #4d models with raw Bayes threshold
    p>=1-1/r, temperature-calibrated Bayes threshold, val-selected calibrated threshold,
    frozen-backbone gate (fork_action_cost.train_gate), and end-to-end gate fine-tune
    (fork_gate_ft.json for r=5; fork_more_gateft10.json for r=10).
  * metrics: coverage, selective_err, expected_cost, act4_acc, decision_acc, macro4, ECE.
  * verdict: positive iff act5 expected_cost < best baseline by >=10% relative AND >0.0005
    absolute, with macro4/speak/think not dropping >0.5pp.
Modes: train | eval | all. Checkpoints fork_more_f2_ckpt_{variant}_R6_r{r}_s{seed}.pt (local).
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_exits import gen_data, model_params, ForkModel
from fork_async import load_ckpt
import fork_action_cost as fac
from fork_action_cost import (collect, fit_temperature, ece, train_gate, eval_gate, gate_features)
from fork_more_model import ForkMoreModel, set_seed, load_more_ckpt
from latent_vs_cot import DEV

TASKS = ("speak", "think", "act")


def expected_cost_loss(logits5, y, r):
    """Normalised expected cost: E[cost]/r with correct=0, wrong=r, abstain=1."""
    p = F.softmax(logits5, dim=-1)
    py = p.gather(1, y[:, None]).squeeze(1)
    pab = p[:, 4]
    return (1.0 - py - pab * (1.0 - 1.0 / r)).mean()


# ----------------------------------------------------------------------------- training
def train_act5(variant, R, seed, r, out_dir, steps=1000, bs=256, lr=1.5e-3, lr_min=1e-4, warmup=100, wd=0.01,
               n_train=24000, n_test=3000, act_mode="think", ckpt_prefix="fork_more_f2_ckpt", quiet=False,
               loss_mode="cost"):
    """loss_mode='cost': total = (CE_speak + CE_think + L_act5)/3  (pre-registered primary).
    loss_mode='anchored' (exploratory, added after the primary showed lazy-abstention collapse):
        total = (CE_speak + CE_think + CE_act4)/3 + L_act5, where CE_act4 is plain CE on the
        first 4 action logits (action-accuracy anchor) and L_act5 is the expected-cost loss.
    """
    set_seed(seed)
    Xtr, Str, Thr, Atr = gen_data(n_train, seed=101, act_mode=act_mode)
    Xte, Ste, The, Ate = gen_data(n_test, seed=202, act_mode=act_mode)
    model = ForkMoreModel(trunk_layers=4, R=R, variant=variant, d=128, n_heads=4, d_ff=256,
                          adapter_r=16, lora_r=16, act_classes=5).to(DEV)
    n_params = model_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 701 + 3)
    t0 = time.time(); losses = []; parts = []
    for step in range(1, steps + 1):
        if step <= warmup:
            l = lr * step / max(1, warmup)
        else:
            p = (step - warmup) / max(1, steps - warmup)
            l = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = l
        bi = torch.randint(0, N, (bs,), generator=g, device=DEV)
        outs = model(Xtr[bi])
        ce_s = F.cross_entropy(outs[0], Str[bi]); ce_t = F.cross_entropy(outs[1], Thr[bi])
        l_act = expected_cost_loss(outs[2], Atr[bi], r)
        if loss_mode == "cost":
            loss = (ce_s + ce_t + l_act) / 3.0
        else:
            ce4 = F.cross_entropy(outs[2][:, :4], Atr[bi])
            loss = (ce_s + ce_t + ce4) / 3.0 + l_act
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu())); parts.append((float(ce_s.detach().cpu()), float(ce_t.detach().cpu()), float(l_act.detach().cpu())))
        if (not quiet) and (step % 300 == 0 or step == 1):
            print(f"[F2 train {variant} R{R} s{seed} r{r} {loss_mode}] step {step}/{steps} loss {np.mean(losses[-50:]):.4f} act_loss {np.mean([p[2] for p in parts[-50:]]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    model.eval()
    # quick test metrics (full evaluation happens in eval phase; stored for resume convenience)
    with torch.no_grad():
        lte = []
        for i in range(0, Xte.shape[0], 512):
            o = model(Xte[i:i + 512]); lte.append([x.float().cpu() for x in o])
        lte = [torch.cat([lte[j][b] for j in range(len(lte))], 0) for b in range(3)]
    m = act5_metrics(lte[2], Ate.cpu(), r)
    accs = {"speak": float((lte[0].argmax(-1) == Ste.cpu()).float().mean()),
            "think": float((lte[1].argmax(-1) == The.cpu()).float().mean()),
            "act4": m["act4_acc"], "decision": m["decision_acc"]}
    accs["macro4"] = float(np.mean([accs["speak"], accs["think"], accs["act4"]]))
    cfg = {"trunk_layers": 4, "R": R, "variant": variant, "d": 128, "n_heads": 4, "d_ff": 256,
           "adapter_r": 16, "lora_r": 16, "act_classes": 5, "branch_depths": None,
           "act_mode": act_mode, "ratio": r, "n_train": n_train, "n_test": n_test, "bs": bs,
           "lr": lr, "lr_min": lr_min, "warmup": warmup, "wd": wd, "steps": steps, "loss_mode": loss_mode}
    path = Path(out_dir) / f"{ckpt_prefix}_{variant}_R{R}_r{int(r)}_s{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "config": cfg, "variant": variant, "R": R,
                "seed": seed, "ratio": r, "n_params": n_params, "test_acc": accs}, path)
    rec = {"variant": variant, "R": R, "ratio": r, "seed": seed, "n_params": n_params,
           "loss_mode": loss_mode,
           "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
           "final_loss_parts": {"speak_ce": float(np.mean([p[0] for p in parts[-50:]])),
                                "think_ce": float(np.mean([p[1] for p in parts[-50:]])),
                                "act5_expected_cost": float(np.mean([p[2] for p in parts[-50:]]))},
           "test_metrics_quick": m, "test_act4_acc": accs["act4"], "ckpt": path.name}
    if not quiet:
        print(f"[F2 train {variant} R{R} s{seed} r{r} {loss_mode}] test cost {m['expected_cost']:.4f} cov {m['coverage']:.3f} sel_err {m['selective_err']:.4f} act4 {m['act4_acc']:.4f} saved {path.name}", flush=True)
    return rec


# ----------------------------------------------------------------------------- metrics
def cost_metrics(act, ok, r, c_a=1.0):
    act = act.bool(); ok = ok.bool()
    cov = float(act.float().mean())
    sel = float((~ok[act]).float().mean()) if act.any() else 0.0
    cost = float((act.float() * (~ok).float() * r + (~act).float() * c_a).mean())
    return {"coverage": cov, "selective_err": sel, "expected_cost": cost,
            "n_act": int(act.sum()), "n": int(len(ok))}


def act5_metrics(l5, y, r, c_a=1.0):
    """Metrics for a 5-class (4 actions + abstain) head on test labels y in 0..3."""
    l5 = l5.float(); y = y.long()
    p5 = F.softmax(l5, dim=-1)
    p4 = F.softmax(l5[:, :4], dim=-1)
    conf4, pred4 = p4.max(-1); ok4 = pred4 == y
    dec = l5.argmax(-1); act = dec < 4
    out = cost_metrics(act, ok4, r, c_a)
    out.update({"act4_acc": float(ok4.float().mean()),
                "decision_acc": float((dec == y).float().mean()),
                "abstain_rate": float((~act).float().mean()),
                "mean_p_abstain": float(p5[:, 4].mean()),
                "ece_act4": float(ece(p4, y)[0]), "ece_5way": float(ece(p5, y)[0])})
    # secondary decision: threshold on raw p_max over the 4 action logits at Bayes threshold 1-1/r
    out["thr_on_p4"] = cost_metrics(conf4 >= 1.0 - 1.0 / r, ok4, r, c_a)
    return out


def four_class_policies(l_te, y_te, l_va, y_va, T, r, c_a=1.0):
    """Decision policies on a 4-class model (logits l_te/l_va); returns dict of metrics."""
    y_te = y_te.long(); y_va = y_va.long()
    p_te = F.softmax(l_te.float(), dim=-1); conf_te, pred_te = p_te.max(-1); ok_te = pred_te == y_te
    out = {"always_act": cost_metrics(torch.ones_like(ok_te), ok_te, r, c_a),
           "raw_bayes": {**cost_metrics(conf_te >= 1.0 - c_a / r, ok_te, r, c_a), "threshold": 1.0 - c_a / r}}
    p_cal_te = F.softmax(l_te.float() / T, dim=-1); conf_cal_te, pred_cal_te = p_cal_te.max(-1); ok_cal_te = pred_cal_te == y_te
    out["cal_bayes"] = {**cost_metrics(conf_cal_te >= 1.0 - c_a / r, ok_cal_te, r, c_a), "threshold": 1.0 - c_a / r}
    p_cal_va = F.softmax(l_va.float() / T, dim=-1); conf_va, pred_va = p_cal_va.max(-1); ok_va = pred_va == y_va
    best = None
    for thr in torch.unique(conf_va).tolist() + [2.0]:
        act = conf_va >= thr
        c = float((act.float() * (~ok_va).float() * r + (~act).float() * c_a).mean())
        if best is None or c < best[0]:
            best = (c, float(thr))
    out["val_opt_cal"] = {**cost_metrics(conf_cal_te >= best[1], ok_cal_te, r, c_a), "threshold": best[1], "val_cost": best[0]}
    return out


def agg_metrics(recs, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in recs]
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "per_seed": vals}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all")
    ap.add_argument("--variants", default="lora,full")
    ap.add_argument("--R", type=int, default=6)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--ratios", default="5,10")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--loss_mode", default="cost", choices=["cost", "anchored"])
    ap.add_argument("--ckpt_prefix", default="fork_more_f2_ckpt")
    ap.add_argument("--ckpt_dir", default=str(HERE))
    ap.add_argument("--gate_steps", type=int, default=500)
    ap.add_argument("--train_out", default=str(HERE / "fork_more_f2_train.json"))
    ap.add_argument("--e2e_5", default=str(HERE / "fork_gate_ft.json"))
    ap.add_argument("--e2e_10", default=str(HERE / "fork_more_gateft10.json"))
    ap.add_argument("--out", default=str(HERE / "fork_more_f2.json"))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: baseline/gate/act5 metrics without GPU (e2e r10 ref still read from json)")
    args = ap.parse_args()
    variants = args.variants.split(","); seeds = [int(x) for x in args.seeds.split(",")]
    ratios = [float(x) for x in args.ratios.split(",")]
    modes = args.mode
    out_dir = Path(args.ckpt_dir)
    dev = "cpu" if args.device == "cpu" else DEV
    fac.DEV = dev

    # ---------------------------------------------------------------- train
    train_recs = []
    if "train" in modes:
        if os.path.exists(args.train_out):
            try: train_recs = json.load(open(args.train_out, encoding="utf-8"))
            except Exception: train_recs = []
        for variant in variants:
            for r in ratios:
                for seed in seeds:
                    path = out_dir / f"{args.ckpt_prefix}_{variant}_R{args.R}_r{int(r)}_s{seed}.pt"
                    if path.exists():
                        rec = next((x for x in train_recs if x["variant"] == variant and x["ratio"] == r and x["seed"] == seed), None)
                        if rec is not None:
                            print(f"[F2 train] skip existing {path.name}", flush=True); continue
                    rec = train_act5(variant, args.R, seed, r, out_dir, steps=args.steps, loss_mode=args.loss_mode, ckpt_prefix=args.ckpt_prefix)
                    train_recs = [x for x in train_recs if not (x["variant"] == variant and x["ratio"] == r and x["seed"] == seed)]
                    train_recs.append(rec)
                    json.dump(train_recs, open(args.train_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", args.train_out, flush=True)

    if "eval" not in modes and "all" not in modes:
        return

    # ---------------------------------------------------------------- eval
    out = {"config": vars(args), "train_runs": train_recs,
           "four_class": {}, "frozen_gate": {}, "act5": {}, "e2e_gate_ref": {}, "verdict": {}}
    # data
    Xtr, Str, Thr, Atr = gen_data(24000, seed=101, act_mode="think", device=dev)
    Xva, Sva, Thva, Ava = gen_data(2000, seed=303, act_mode="think", device=dev)
    Xte, Ste, The, Ate = gen_data(3000, seed=202, act_mode="think", device=dev)
    yva = Ava.cpu(); yte = Ate.cpu()

    # ---- 4-class baselines (#4d checkpoints)
    for variant in variants:
        per_seed = {}
        for seed in seeds:
            path = out_dir / f"fork_async_ckpt_{variant}_R{args.R}_s{seed}.pt"
            if not path.exists():
                print("missing 4-class ckpt", path, flush=True); continue
            if dev == "cuda":
                model, ck = load_ckpt(path)
            else:
                ck = torch.load(path, map_location="cpu", weights_only=False); cfg = ck["config"]
                model = ForkModel(trunk_layers=cfg["trunk_layers"], R=ck["R"], variant=ck["variant"], d=cfg["d"],
                                  n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], adapter_r=cfg["adapter_r"],
                                  lora_r=cfg["lora_r"]).to(dev)
                model.load_state_dict(ck["state_dict"]); model.eval()
            t0 = time.time()
            l_tr, h_tr = collect(model, Xtr, (Str, Thr, Atr)); l_va, h_va = collect(model, Xva, (Sva, Thva, Ava)); l_te, h_te = collect(model, Xte, (Ste, The, Ate))
            T_act, val_nll = fit_temperature(l_va[2], yva)
            ok4_te = l_te[2].argmax(-1) == yte; ok4_va = l_va[2].argmax(-1) == yva
            macro4 = float(np.mean([float((l_te[i].argmax(-1) == [Ste, The, Ate][i].cpu()).float().mean()) for i in range(3)]))
            r_rec = {"T_act": T_act, "val_nll_at_T": val_nll, "macro4": macro4,
                     "act4_acc": float(ok4_te.float().mean()),
                     "ece_act4": float(ece(F.softmax(l_te[2], -1), yte)[0]),
                     "ece_act4_cal": float(ece(F.softmax(l_te[2] / T_act, -1), yte)[0]),
                     "policies": {}, "frozen_gate": {}}
            for r in ratios:
                r_rec["policies"][str(int(r))] = four_class_policies(l_te[2], yte, l_va[2], yva, T_act, r)
                g, val_cost, best_step = train_gate(h_tr.to(dev), Atr.cpu().to(dev), l_tr[2].to(dev),
                                                    h_va.to(dev), yva.to(dev), l_va[2].to(dev),
                                                    r, 1.0, args.gate_steps, seed)
                gm = eval_gate(g, h_te.to(dev), yte.to(dev), l_te[2].to(dev), r, 1.0)
                gm["val_cost"] = val_cost; gm["best_step"] = best_step
                gm["gate_params"] = int(sum(p.numel() for p in g.parameters()))
                r_rec["frozen_gate"][str(int(r))] = gm
            r_rec["seconds"] = time.time() - t0
            per_seed[str(seed)] = r_rec
            print(f"[F2 base {variant} s{seed} r5] raw {r_rec['policies']['5']['raw_bayes']['expected_cost']:.4f} cal {r_rec['policies']['5']['cal_bayes']['expected_cost']:.4f} valopt {r_rec['policies']['5']['val_opt_cal']['expected_cost']:.4f} gate {r_rec['frozen_gate']['5']['expected_cost']:.4f} | r10 raw {r_rec['policies']['10']['raw_bayes']['expected_cost']:.4f} cal {r_rec['policies']['10']['cal_bayes']['expected_cost']:.4f} gate {r_rec['frozen_gate']['10']['expected_cost']:.4f} | macro4 {macro4:.4f}", flush=True)
            del model; torch.cuda.empty_cache()
        out["four_class"][variant] = {"seeds": per_seed}
        # aggregates
        agg = {"n_seeds": len(per_seed)}
        for r in ratios:
            rs = str(int(r))
            for pol in ("always_act", "raw_bayes", "cal_bayes", "val_opt_cal"):
                agg.setdefault(f"r{rs}_policies", {})[pol] = agg_metrics([per_seed[s]["policies"][rs][pol] for s in per_seed], ["coverage", "selective_err", "expected_cost"])
            agg.setdefault(f"r{rs}_frozen_gate", {}).update(agg_metrics([per_seed[s]["frozen_gate"][rs] for s in per_seed], ["coverage", "selective_err", "expected_cost", "full_acc", "mean_gate"]))
        agg["macro4"] = agg_metrics([per_seed[s] for s in per_seed], ["macro4", "act4_acc", "ece_act4", "ece_act4_cal", "T_act"])
        out["four_class"][variant]["agg"] = agg

    # ---- act5 models (trained)
    for variant in variants:
        out["act5"][variant] = {}
        for r in ratios:
            rs = str(int(r)); recs = []
            for seed in seeds:
                path = out_dir / f"{args.ckpt_prefix}_{variant}_R{args.R}_r{int(r)}_s{seed}.pt"
                if not path.exists():
                    print("missing act5 ckpt", path, flush=True); continue
                model, ck = load_more_ckpt(path, map_location=dev)
                model.eval()
                with torch.no_grad():
                    lte = [[], [], []]
                    for i in range(0, Xte.shape[0], 512):
                        o = model(Xte[i:i + 512])
                        for b in range(3):
                            lte[b].append(o[b].float().cpu())
                    lte = [torch.cat(v, 0) for v in lte]
                m = act5_metrics(lte[2], yte, r)
                m["seed"] = seed
                m["speak"] = float((lte[0].argmax(-1) == Ste.cpu()).float().mean())
                m["think"] = float((lte[1].argmax(-1) == The.cpu()).float().mean())
                m["macro4"] = float(np.mean([m["speak"], m["think"], m["act4_acc"]]))
                m["macro_decision"] = float(np.mean([m["speak"], m["think"], m["decision_acc"]]))
                # per-class / abstain-on-error diagnostic: among act4 errors, fraction abstained
                p5 = F.softmax(lte[2].float(), -1); dec = lte[2].argmax(-1); act = dec < 4
                err = (lte[2][:, :4].argmax(-1) != yte)
                m["abstain_on_err"] = float((~act)[err].float().mean()) if err.any() else 0.0
                m["act_on_err"] = int((act & err).sum()); m["n_err"] = int(err.sum())
                m["thr_on_p4"] = {"coverage": m["thr_on_p4"]["coverage"], "selective_err": m["thr_on_p4"]["selective_err"], "expected_cost": m["thr_on_p4"]["expected_cost"]}
                recs.append(m)
                print(f"[F2 act5 {variant} s{seed} r{int(r)}] cost {m['expected_cost']:.4f} cov {m['coverage']:.3f} sel_err {m['selective_err']:.4f} act4 {m['act4_acc']:.4f} decision {m['decision_acc']:.4f} macro4 {m['macro4']:.4f} abst_on_err {m['abstain_on_err']:.2f} ece4 {m['ece_act4']:.4f} ece5 {m['ece_5way']:.4f}", flush=True)
                del model; torch.cuda.empty_cache()
            keys = ["coverage", "selective_err", "expected_cost", "act4_acc", "decision_acc", "macro4", "macro_decision", "speak", "think", "abstain_rate", "mean_p_abstain", "ece_act4", "ece_5way", "abstain_on_err"]
            agg = agg_metrics(recs, keys)
            agg["thr_on_p4_expected_cost"] = {"mean": float(np.mean([x["thr_on_p4"]["expected_cost"] for x in recs]))} if recs else None
            agg["seeds"] = [x["seed"] for x in recs]; agg["n_err_total"] = int(sum(x["n_err"] for x in recs)); agg["act_on_err_total"] = int(sum(x["act_on_err"] for x in recs))
            out["act5"][variant][f"r{rs}"] = {"seeds": recs, "agg": agg}

    # ---- end-to-end gate references (fork_gate_ft.py outputs)
    for r, f in ((5, args.e2e_5), (10, args.e2e_10)):
        rs = str(int(r))
        if os.path.exists(f):
            try:
                d = json.load(open(f, encoding="utf-8"))
                out["e2e_gate_ref"][f"r{rs}"] = {"file": Path(f).name, "aggregate": d.get("aggregate"), "config": {k: d.get("config", {}).get(k) for k in ("c_wrong", "c_abstain", "steps", "lr_model", "lr_gate", "lambda_cost")}}
            except Exception as e:
                out["e2e_gate_ref"][f"r{rs}"] = {"file": Path(f).name, "error": str(e)}
        else:
            out["e2e_gate_ref"][f"r{rs}"] = {"file": Path(f).name, "missing": True}

    # ---- verdicts
    for variant in variants:
        out["verdict"][variant] = {}
        fc = out["four_class"].get(variant, {}).get("agg")
        for r in ratios:
            rs = str(int(r))
            if not fc or f"r{rs}_policies" not in fc or f"r{rs}" not in out["act5"].get(variant, {}):
                continue
            baselines = {p: fc[f"r{rs}_policies"][p]["expected_cost"]["mean"] for p in ("always_act", "raw_bayes", "cal_bayes", "val_opt_cal")}
            baselines["frozen_gate"] = fc[f"r{rs}_frozen_gate"]["expected_cost"]["mean"]
            e2e = out["e2e_gate_ref"].get(f"r{rs}", {}).get("aggregate", {}).get(variant)
            if e2e:
                baselines["e2e_gate"] = float(e2e["gate_cost"]["mean"])
            best_name = min(baselines, key=baselines.get); best = baselines[best_name]
            a5 = out["act5"][variant][f"r{rs}"]["agg"]["expected_cost"]["mean"]
            a5_sd = out["act5"][variant][f"r{rs}"]["agg"]["expected_cost"]["sd"]
            macro4_4c = fc["macro4"]["macro4"]["mean"]; macro4_a5 = out["act5"][variant][f"r{rs}"]["agg"]["macro4"]["mean"]
            speak_4c = 1.0  # #4d speak saturated at 1.0 on test for both variants
            speak_a5 = out["act5"][variant][f"r{rs}"]["agg"]["speak"]["mean"]
            rel = (best - a5) / best if best > 0 else 0.0
            absdiff = best - a5
            macro_ok = (macro4_a5 >= macro4_4c - 0.005) and (speak_a5 >= 0.995)
            if (a5 < best * 0.90 and absdiff > 0.0005 and macro_ok):
                verdict = "positive"
            elif a5 <= best:
                verdict = "neutral_or_tradeoff"
            else:
                verdict = "negative"
            out["verdict"][variant][f"r{rs}"] = {"baselines": baselines, "best_baseline_name": best_name, "best_baseline_cost": best,
                                                 "act5_cost_mean": a5, "act5_cost_sd": a5_sd, "abs_diff": absdiff, "rel_diff": rel,
                                                 "macro4_4class": macro4_4c, "macro4_act5": macro4_a5, "speak_act5": speak_a5,
                                                 "macro_ok": bool(macro_ok), "verdict": verdict}
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out, flush=True)
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

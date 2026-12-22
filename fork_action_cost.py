"""#4c: calibration / ECE and a learned abstention gate under asymmetric action cost.

Loads the #4d re-trained fork checkpoints (LoRA r16 and full, R=6, 3 seeds) and adds:
  1. temperature scaling per task (fit on val NLL) + ECE/NLL before/after;
  2. selective risk-coverage with calibrated vs raw confidence;
  3. a learned action-abstention gate trained with an asymmetric expected-cost objective
     (correct action=0, wrong action=5, abstain=1). The backbone is frozen; the gate sees
     the act-branch hidden state + raw action probabilities and outputs P(act). At test,
     act if gate>=0.5, else abstain. This is a trained abstain policy (not a hand-set
     confidence threshold) but NOT full backbone fine-tuning with an asymmetric loss.
Baseline: threshold on calibrated p (Bayes threshold 1 - c_a/c_w = .8 for 5:1),
plus raw-prob threshold and val-optimal threshold. Test is used only for final metrics.
Pre-registered read: gate is useful if mean test expected cost < min(raw threshold,
calibrated Bayes threshold) by a clear margin; otherwise report negative/neutral.
Toy action classification proxy, 3 seeds; not real action / real cost.
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_exits import ForkModel, block_lora, gen_data, eval_model
from latent_vs_cot import DEV


def load_model(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    cfg = ck["config"]
    m = ForkModel(trunk_layers=cfg["trunk_layers"], R=ck["R"], variant=ck["variant"], d=cfg["d"],
                  n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], adapter_r=cfg["adapter_r"],
                  lora_r=cfg["lora_r"]).to(DEV)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck


def act_forward(model, idx):
    """Return (act_logits, act_branch_last_hidden). Mirrors ForkModel.forward for b=2."""
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    for blk in model.trunk:
        x = blk(x)
    b = 2
    if model.variant == "full":
        z = x
        for blk in model.branches[b]:
            z = blk(z)
    elif model.variant == "lora":
        z = x
        for i, blk in enumerate(model.branch):
            z = block_lora(blk, z, model.loras[b][i], model.n_heads, model.hd)
    elif model.variant == "adapter":
        z = x
        for i, blk in enumerate(model.branch):
            z = blk(z); z = model.adapters[b][i](z)
    else:
        z = x
        for blk in model.branch:
            z = blk(z)
    h = z[:, -1]
    return model.heads[b](h), h


@torch.no_grad()
def collect(model, X, Ys, bs=512):
    logits = [[], [], []]; feats = []
    for i in range(0, X.shape[0], bs):
        outs = model(X[i:i + bs])
        for b in range(3): logits[b].append(outs[b].float().cpu())
        al, h = act_forward(model, X[i:i + bs])
        feats.append(h.float().cpu())
    logits = [torch.cat(v, 0) for v in logits]
    return logits, torch.cat(feats, 0)


def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(-1)
    correct = (pred == labels).float()
    bins = torch.linspace(0, 1, n_bins + 1)
    val = 0.0; parts = []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1] if i < n_bins - 1 else conf <= 1.0)
        if m.any():
            acc = float(correct[m].mean()); c = float(conf[m].mean()); cnt = int(m.sum())
            val += cnt / len(labels) * abs(acc - c)
            parts.append({"lo": float(bins[i]), "hi": float(bins[i + 1]), "n": cnt, "acc": acc, "conf": c})
    return float(val), parts


def fit_temperature(logits, labels, lo=0.3, hi=3.0, iters=100):
    """Grid + golden-section-ish refinement minimising val NLL."""
    def nll(T):
        return F.cross_entropy((logits / T).double(), labels).item()
    bestT, best = 1.0, nll(1.0)
    for T in np.linspace(lo, hi, 55):
        v = nll(float(T))
        if v < best: best, bestT = v, float(T)
    step = 0.05
    for _ in range(8):
        for cand in (bestT - step, bestT + step):
            if lo <= cand <= hi:
                v = nll(cand)
                if v < best: best, bestT = v, cand
        step *= 0.5
    return bestT, float(best)


def select_metrics(logits, labels, c_w=5.0, c_a=1.0):
    """Decision curve for abstain iff max prob < threshold; expected cost per sample."""
    p = F.softmax(logits, dim=-1); conf, pred = p.max(-1); ok = (pred == labels)
    out = {}
    for name, thr in (("raw_bayes", 1 - c_a / c_w), ("raw_0.5", 0.5), ("raw_0.9", 0.9)):
        act = conf >= thr
        cov = float(act.float().mean())
        err = float((1 - ok[act].float().mean())) if act.any() else 0.0
        cost = float((act.float() * (~ok).float() * c_w + (~act).float() * c_a).mean())
        out[name] = {"threshold": thr, "coverage": cov, "selective_err": err, "expected_cost": cost,
                     "n_act": int(act.sum()), "full_acc": float(ok.float().mean())}
    # val-optimal threshold for expected cost
    best = None
    for thr in np.unique(conf.numpy()).tolist() + [2.0]:
        act = conf >= thr
        cost = float((act.float() * (~ok).float() * c_w + (~act).float() * c_a).mean())
        if best is None or cost < best[0]:
            best = (cost, thr, float(act.float().mean()), float((1 - ok[act].float().mean())) if act.any() else 0.0)
    out["thr_opt"] = {"threshold": float(best[1]), "coverage": best[2], "selective_err": best[3],
                      "expected_cost": best[0], "full_acc": float(ok.float().mean())}
    return out, p, conf, ok


class Gate(nn.Module):
    def __init__(self, d, hidden=64, extra=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + extra, hidden), nn.GELU(), nn.Linear(hidden, 1))
    def forward(self, h, extra):
        return self.net(torch.cat([h, extra], -1)).squeeze(-1)


def gate_features(logits):
    p = F.softmax(logits, dim=-1)
    conf, top = p.max(-1)
    ent = -(p * p.clamp_min(1e-9).log()).sum(-1)
    top2 = p.topk(2, dim=-1).values
    gap = top2[:, 0] - top2[:, 1]
    return torch.stack([conf, ent, gap, top2[:, 0], top2[:, 1], p[:, 0]], -1)


def train_gate(h_tr, y_tr, l_tr, h_va, y_va, l_va, c_w=5.0, c_a=1.0, steps=500, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    d = h_tr.shape[1]
    g = Gate(d).to(DEV)
    opt = torch.optim.AdamW(g.parameters(), lr=2e-3, weight_decay=1e-3)
    xtra_tr = gate_features(l_tr); xtra_va = gate_features(l_va)
    p_tr = F.softmax(l_tr, dim=-1); ptrue_tr = p_tr.gather(1, y_tr[:, None]).squeeze(1)
    N = h_tr.shape[0]; gen = torch.Generator(device=DEV); gen.manual_seed(seed + 7)
    best = None; best_step = 0
    for step in range(1, steps + 1):
        bi = torch.randint(0, N, (512,), generator=gen, device=DEV)
        gv = g(h_tr[bi], xtra_tr[bi])
        gate_p = torch.sigmoid(gv)
        # expected cost if act: c_w*(1-p_true); if abstain: c_a
        loss = (gate_p * c_w * (1 - ptrue_tr[bi]) + (1 - gate_p) * c_a).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                pv = torch.sigmoid(g(h_va, xtra_va))
                ptrue_va = F.softmax(l_va, dim=-1).gather(1, y_va[:, None]).squeeze(1)
                cost_va = float((pv * c_w * (1 - ptrue_va) + (1 - pv) * c_a).mean())
            if best is None or cost_va < best[0]:
                best = (cost_va, step, {k: v.detach().clone() for k, v in g.state_dict().items()})
    g.load_state_dict(best[2])
    return g, best[0], best[1]


@torch.no_grad()
def eval_gate(g, h, y, l, c_w=5.0, c_a=1.0):
    gv = torch.sigmoid(g(h, gate_features(l)))
    act = gv >= 0.5
    pred = l.argmax(-1); ok = pred == y
    cost = float((act.float() * (~ok).float() * c_w + (~act).float() * c_a).mean())
    return {"coverage": float(act.float().mean()), "selective_err": float((1 - ok[act].float().mean())) if act.any() else 0.0,
            "expected_cost": cost, "full_acc": float(ok.float().mean()), "n_act": int(act.sum()),
            "n": int(len(y)), "mean_gate": float(gv.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=str(HERE))
    ap.add_argument("--variants", default="lora,full")
    ap.add_argument("--R", type=int, default=6)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--c_wrong", type=float, default=5.0)
    ap.add_argument("--c_abstain", type=float, default=1.0)
    ap.add_argument("--gate_steps", type=int, default=500)
    ap.add_argument("--out", default=str(HERE / "fork_action_cost.json"))
    args = ap.parse_args()
    Xtr, Str, Thr, Atr = gen_data(24000, seed=101, act_mode="think")
    Xva, Sva, Thva, Ava = gen_data(2000, seed=303, act_mode="think")
    Xte, Ste, The, Ate = gen_data(3000, seed=202, act_mode="think")
    out = {"config": vars(args), "runs": []}
    for variant in args.variants.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            path = Path(args.ckpt_dir) / f"fork_async_ckpt_{variant}_R{args.R}_s{seed}.pt"
            t0 = time.time()
            model, ck = load_model(path)
            l_tr, h_tr = collect(model, Xtr, (Str, Thr, Atr)); l_va, h_va = collect(model, Xva, (Sva, Thva, Ava)); l_te, h_te = collect(model, Xte, (Ste, The, Ate))
            r = {"variant": variant, "R": args.R, "seed": seed, "test_acc": ck["test_acc"], "tasks": {}}
            # calibration + ECE for all tasks
            for ti, name in enumerate(["speak", "think", "act"]):
                ytr = [Str, Thr, Atr][ti].cpu(); yva = [Sva, Thva, Ava][ti].cpu(); yte = [Ste, The, Ate][ti].cpu()
                T, nll_cal = fit_temperature(l_va[ti], yva)
                raw_p = F.softmax(l_te[ti], dim=-1); cal_p = F.softmax(l_te[ti] / T, dim=-1)
                e_raw, _ = ece(raw_p, yte); e_cal, bins = ece(cal_p, yte)
                nll_raw = float(F.cross_entropy(l_te[ti], yte)); nll_after = float(F.cross_entropy(l_te[ti] / T, yte))
                r["tasks"][name] = {"temperature": T, "ece_raw": e_raw, "ece_cal": e_cal,
                                    "nll_raw": nll_raw, "nll_cal": nll_after,
                                    "val_nll_at_T": nll_cal, "reliability": bins}
            # action decisions
            yva = Ava.cpu(); yte = Ate.cpu()
            T_act = r["tasks"]["act"]["temperature"]
            raw_m, _, _, _ = select_metrics(l_te[2], yte, args.c_wrong, args.c_abstain)
            cal_logits = l_te[2] / T_act
            cal_m, _, _, _ = select_metrics(cal_logits, yte, args.c_wrong, args.c_abstain)
            # val-optimal threshold on calibrated probabilities (then apply to test)
            val_cal_p = F.softmax(l_va[2] / T_act, dim=-1); conf_v, pred_v = val_cal_p.max(-1)
            ok_v = pred_v == yva
            # choose threshold grid on val for expected cost
            best = None
            for thr in np.unique(conf_v.numpy()).tolist() + [2.0]:
                act = conf_v >= thr
                cost = float((act.float() * (~ok_v).float() * args.c_wrong + (~act).float() * args.c_abstain).mean())
                if best is None or cost < best[0]: best = (cost, float(thr))
            act = cal_p.max(-1).values >= best[1]
            ok_t = cal_p.argmax(-1) == yte
            cal_m["val_opt_thr"] = {"threshold": best[1], "coverage": float(act.float().mean()),
                                    "selective_err": float((1 - ok_t[act].float().mean())) if act.any() else 0.0,
                                    "expected_cost": float((act.float() * (~ok_t).float() * args.c_wrong + (~act).float() * args.c_abstain).mean()),
                                    "full_acc": float(ok_t.float().mean())}
            # learned abstention gate (trained on train, early-stop on val, test once)
            g, val_cost, best_step = train_gate(h_tr.to(DEV), Atr.cpu().to(DEV), l_tr[2].to(DEV),
                                                 h_va.to(DEV), yva.to(DEV), l_va[2].to(DEV),
                                                 args.c_wrong, args.c_abstain, args.gate_steps, seed)
            gm = eval_gate(g, h_te.to(DEV), yte.to(DEV), l_te[2].to(DEV), args.c_wrong, args.c_abstain)
            r["action"] = {"raw": raw_m, "calibrated": cal_m, "gate": gm, "gate_val_cost": val_cost, "gate_best_step": best_step, "gate_params": sum(p.numel() for p in g.parameters())}
            r["seconds"] = time.time() - t0
            out["runs"].append(r)
            json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{variant} s{seed}] T_act {T_act:.3f} ECE raw/cal {r['tasks']['act']['ece_raw']:.4f}/{r['tasks']['act']['ece_cal']:.4f} | raw thr cost {raw_m['raw_bayes']['expected_cost']:.3f} | cal thr cost {cal_m['raw_bayes']['expected_cost']:.3f} | val-opt cost {cal_m['val_opt_thr']['expected_cost']:.3f} | gate cost {gm['expected_cost']:.3f} cov {gm['coverage']:.3f}", flush=True)
            del model; torch.cuda.empty_cache()
    # aggregate
    agg = {}
    for variant in args.variants.split(","):
        rs = [x for x in out["runs"] if x["variant"] == variant]
        if not rs: continue
        def m(vals): return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        agg[variant] = {"n_seeds": len(rs),
                        "ece_act_raw": m([x["tasks"]["act"]["ece_raw"] for x in rs]),
                        "ece_act_cal": m([x["tasks"]["act"]["ece_cal"] for x in rs]),
                        "T_act": m([x["tasks"]["act"]["temperature"] for x in rs]),
                        "raw_bayes_cost": m([x["action"]["raw"]["raw_bayes"]["expected_cost"] for x in rs]),
                        "cal_bayes_cost": m([x["action"]["calibrated"]["raw_bayes"]["expected_cost"] for x in rs]),
                        "cal_valopt_cost": m([x["action"]["calibrated"]["val_opt_thr"]["expected_cost"] for x in rs]),
                        "gate_cost": m([x["action"]["gate"]["expected_cost"] for x in rs]),
                        "gate_coverage": m([x["action"]["gate"]["coverage"] for x in rs]),
                        "gate_err": m([x["action"]["gate"]["selective_err"] for x in rs])}
    out["aggregate"] = agg
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("AGG", json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

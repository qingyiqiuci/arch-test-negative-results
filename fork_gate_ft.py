"""#4c follow-up: end-to-end fine-tune of a learned abstention gate with an asymmetric
expected-cost objective (backbone unfrozen), vs #4c frozen-backbone gate and calibrated
confidence threshold.

Start from #4d checkpoints (LoRA r16 / full, R=6, 3 seeds). Add a small Gate(h, p, ...) and
fine-tune all model params + gate for 300 steps on train with:
    loss = CE_speak + CE_think + CE_act + 1.0 * E[cost]
    E[cost] = g * 5 * (1 - p_true) + (1 - g) * 1,   g = sigmoid(Gate)
where p_true is the 4-class act softmax at the true label. Val expected cost at end of each
50 steps selects the checkpoint; test evaluated once. Pre-registered read: positive if test
expected cost < calibrated threshold baseline and action accuracy is not materially worse;
report coverage/err/cost honestly (negative is fine). Toy coarse action proxy.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_exits import gen_data
from fork_action_cost import load_model, collect, act_forward, Gate, gate_features, select_metrics
from latent_vs_cot import DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default=str(HERE))
    ap.add_argument("--variants", default="lora,full")
    ap.add_argument("--R", type=int, default=6)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--c_wrong", type=float, default=5.0)
    ap.add_argument("--c_abstain", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr_model", type=float, default=5e-5)
    ap.add_argument("--lr_gate", type=float, default=2e-3)
    ap.add_argument("--lambda_cost", type=float, default=1.0)
    ap.add_argument("--out", default=str(HERE / "fork_gate_ft.json"))
    args = ap.parse_args()
    Xtr, Str, Thr, Atr = gen_data(24000, seed=101, act_mode="think")
    Xva, Sva, Thva, Ava = gen_data(2000, seed=303, act_mode="think")
    Xte, Ste, The, Ate = gen_data(3000, seed=202, act_mode="think")
    out = {"config": vars(args), "runs": []}
    for variant in args.variants.split(","):
        for seed in [int(x) for x in args.seeds.split(",")]:
            t0 = time.time()
            model, ck = load_model(Path(args.ckpt_dir) / f"fork_async_ckpt_{variant}_R{args.R}_s{seed}.pt")
            for p in model.parameters(): p.requires_grad = True
            gate = Gate(model.emb.embedding_dim, hidden=64).to(DEV)
            opt = torch.optim.AdamW([
                {"params": list(model.parameters()), "lr": args.lr_model},
                {"params": list(gate.parameters()), "lr": args.lr_gate}], weight_decay=1e-3)
            # global rng for batch sampling; deterministic per seed
            torch.manual_seed(seed * 13 + 7); np.random.seed(seed); 
            gen = torch.Generator(device=DEV); gen.manual_seed(seed * 1000 + 31)
            N = Xtr.shape[0]
            val_hist = []
            best = None
            for step in range(1, args.steps + 1):
                model.train(); gate.train()
                prog = step / args.steps
                lr_mult = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))
                for grp, base_lr in zip(opt.param_groups, (args.lr_model, args.lr_gate)):
                    grp["lr"] = base_lr * lr_mult
                bi = torch.randint(0, N, (args.bs,), generator=gen, device=DEV)
                xb = Xtr[bi]
                outs = model(xb)
                al, h = act_forward(model, xb)
                ce = (F.cross_entropy(outs[0], Str[bi]) + F.cross_entropy(outs[1], Thr[bi]) +
                      F.cross_entropy(al, Atr[bi]))
                gv = torch.sigmoid(gate(h.float(), gate_features(al.float())))
                ptrue = F.softmax(al.float(), dim=-1).gather(1, Atr[bi, None]).squeeze(1)
                ec = (gv * args.c_wrong * (1 - ptrue) + (1 - gv) * args.c_abstain).mean()
                loss = ce + args.lambda_cost * ec
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(gate.parameters()), 1.0)
                opt.step()
                if step % 50 == 0 or step == args.steps:
                    model.eval(); gate.eval()
                    with torch.no_grad():
                        lva, hva = collect(model, Xva, (Sva, Thva, Ava))
                        gva = torch.sigmoid(gate(hva.to(DEV), gate_features(lva[2].to(DEV))))
                        pt = F.softmax(lva[2].to(DEV), dim=-1).gather(1, Ava.cpu().to(DEV)[:, None]).squeeze(1)
                        vc = float((gva * args.c_wrong * (1 - pt) + (1 - gva) * args.c_abstain).mean())
                    val_hist.append({"step": step, "val_expected_cost": vc, "train_loss": float(loss.detach().cpu())})
                    if best is None or vc < best[0]:
                        best = (vc, step, {k: v.detach().clone() for k, v in model.state_dict().items()},
                                {k: v.detach().clone() for k, v in gate.state_dict().items()})
            if best is not None:
                model.load_state_dict(best[2]); gate.load_state_dict(best[3])
            model.eval(); gate.eval()
            with torch.no_grad():
                lte, hte = collect(model, Xte, (Ste, The, Ate))
                gte = torch.sigmoid(gate(hte.to(DEV), gate_features(lte[2].to(DEV))))
                act = gte >= 0.5; pred = lte[2].to(DEV).argmax(-1); yte = Ate.cpu().to(DEV); ok = pred == yte
                cost = float((act.float() * (~ok).float() * args.c_wrong + (~act).float() * args.c_abstain).mean())
                gate_m = {"coverage": float(act.float().mean()), "selective_err": float((1 - ok[act].float().mean())) if act.any() else 0.0,
                          "expected_cost": cost, "full_acc": float(ok.float().mean()), "n_act": int(act.sum()), "n": int(len(yte)),
                          "mean_gate": float(gte.mean())}
                raw_m, _, _, _ = select_metrics(lte[2], Ate.cpu(), args.c_wrong, args.c_abstain)
                # final test quality all tasks
                full = model(Xte)
                acc = {name: float((full[i].argmax(-1).cpu() == [Ste, The, Ate][i].cpu()).float().mean()) for i, name in enumerate(["speak", "think", "act"])}
            r = {"variant": variant, "R": args.R, "seed": seed, "gate": gate_m, "raw": raw_m,
                 "best_val_cost": best[0], "best_step": best[1], "val_hist": val_hist,
                 "test_acc_after": acc, "seconds": time.time() - t0}
            out["runs"].append(r)
            json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{variant} s{seed}] gate cost {cost:.4f} cov {gate_m['coverage']:.3f} err {gate_m['selective_err']:.4f} | raw Bayes cost {raw_m['raw_bayes']['expected_cost']:.4f} | test_acc {acc} | best val {best[0]:.4f}@{best[1]}", flush=True)
            del model, gate
            torch.cuda.empty_cache()
    agg = {}
    for variant in args.variants.split(","):
        rs = [x for x in out["runs"] if x["variant"] == variant]
        if not rs: continue
        def m(vals): return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        agg[variant] = {"n_seeds": len(rs),
                        "raw_bayes_cost": m([x["raw"]["raw_bayes"]["expected_cost"] for x in rs]),
                        "gate_cost": m([x["gate"]["expected_cost"] for x in rs]),
                        "gate_coverage": m([x["gate"]["coverage"] for x in rs]),
                        "gate_err": m([x["gate"]["selective_err"] for x in rs]),
                        "test_macro": m([np.mean(list(x["test_acc_after"].values())) for x in rs]),
                        "test_act": m([x["test_acc_after"]["act"] for x in rs])}
    out["aggregate"] = agg
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("AGG", json.dumps(agg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

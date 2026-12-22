"""#5d step 1: train scaled early-exit LM (T=64, L=10, d=256) on the synthetic task,
save checkpoints and evaluate full-depth vs proj early-exit quality for 3 seeds.

Task / model classes from early_exit.py. Larger T/L/d than #5 (T=20, L=6, d=96) so
compute can dominate Python/indexing overhead in the latency test.
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_exit import EarlyExitLM, gen_lm, mean_exit_ce, DEV


def train_one(args, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xtr, _ = gen_lm(args.n_train, T=args.T, seed=101)
    Xte, types = gen_lm(args.n_test, T=args.T, seed=202)
    model = EarlyExitLM(vocab=10, d=args.d, n_layers=args.L, n_heads=args.n_heads, d_ff=args.d_ff,
                        max_len=args.T + 2).to(DEV)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 313 + 7)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            p = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), generator=g, device=DEV)
        x = Xtr[bi]
        logits, _ = model.forward_full(x[:, :-1])
        tgt = x[:, 1:]
        ce_final = F.cross_entropy(logits[-1].reshape(-1, 10), tgt.reshape(-1))
        ce_exits = mean_exit_ce(logits[:-1], tgt)
        loss = ce_final + args.aux_w * ce_exits
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 400 == 0 or step == 1:
            print(f"[scaled s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    train_s = time.time() - t0
    model.eval()
    torch.save({"state_dict": model.state_dict(), "config": vars(args), "seed": seed},
               os.path.join("arch_test", f"exit_scaled_s{seed}.pt"))
    Xte_in = Xte[:, :-1].contiguous(); tgt = Xte[:, 1:].contiguous()
    pe = torch.arange(8, args.T - 1)
    te = types[pe]
    gold = tgt[:, pe].cpu()
    eb = args.eval_bs
    # chunked full-depth / layer-wise evaluation (avoid huge [L,B,T,D] hidden stack)
    layer_ok = [torch.zeros(0, dtype=torch.bool) for _ in range(args.L)]
    with torch.no_grad():
        for i in range(0, args.n_test, eb):
            lf, _ = model.forward_full(Xte_in[i:i + eb])
            lg = lf[:, :, pe, :].float().cpu()
            for l in range(args.L):
                layer_ok[l] = torch.cat([layer_ok[l], (lg[l].argmax(-1) == gold[i:i + eb]).reshape(-1)], 0)
    layer_easy, layer_hard, layer_all = [], [], []
    for l in range(args.L):
        ok = layer_ok[l].view(-1, len(pe))
        layer_easy.append(float(ok[:, te == 0].float().mean()))
        layer_hard.append(float(ok[:, te == 1].float().mean()))
        layer_all.append(float(ok.float().mean()))
    full_ok = layer_ok[-1].view(-1, len(pe))
    res = {"seed": seed, "n_params": n_params, "train_seconds": train_s,
           "final_train_loss": float(np.mean(losses[-50:])),
           "full_acc": float(full_ok.float().mean()), "full_easy": float(full_ok[:, te == 0].float().mean()),
           "full_hard": float(full_ok[:, te == 1].float().mean()),
           "layer_easy": layer_easy, "layer_hard": layer_hard, "layer_all": layer_all, "thresholds": []}
    for thr in [float(x) for x in args.thresholds.split(",")]:
        ok_all = []; el_all = []; el_pe = []; el_last = []
        with torch.no_grad():
            for i in range(0, args.n_test, eb):
                le, ex = model.forward_early(Xte_in[i:i + eb], mode="proj", threshold=thr)
                ok_all.append((le[:, pe, :].float().cpu().argmax(-1) == gold[i:i + eb]))
                el = ex.cpu().float() + 1.0
                el_all.append(el); el_pe.append(el[:, pe]); el_last.append((ex.cpu() < args.L - 1))
        ok = torch.cat(ok_all, 0).view(-1, len(pe))
        el_all = torch.cat(el_all, 0); el_pe = torch.cat(el_pe, 0)
        frac_exit = float(torch.cat(el_last, 0).float().mean())
        res["thresholds"].append({"mode": "proj", "threshold": thr,
                                  "acc": float(ok.float().mean()),
                                  "easy_acc": float(ok[:, te == 0].float().mean()),
                                  "hard_acc": float(ok[:, te == 1].float().mean()),
                                  "avg_layers_eval": float(el_pe.mean()),
                                  "avg_layers_all": float(el_all.mean()),
                                  "easy_avg_layers": float(el_pe[:, te == 0].mean()),
                                  "hard_avg_layers": float(el_pe[:, te == 1].mean()),
                                  "frac_exit_before_last": frac_exit})
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--L", type=int, default=10)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--d_ff", type=int, default=1024)
    ap.add_argument("--aux_w", type=float, default=0.5)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--eval_bs", type=int, default=128)
    ap.add_argument("--thresholds", default="0.5,0.7,0.9")
    ap.add_argument("--out", default="arch_test/early_exit_scaled_runs.json")
    ap.add_argument("--tag", default="exit_scaled")
    args = ap.parse_args()
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        if any(x.get("tag") == args.tag and x["seed"] == seed for x in runs):
            continue
        r = train_one(args, seed); r["tag"] = args.tag
        runs.append(r)
        json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"[s{seed}] full {r['full_acc']:.4f} easy {r['full_easy']:.4f} hard {r['full_hard']:.4f} layer_all " + " ".join(f"{v:.3f}" for v in r["layer_all"]), flush=True)
        for t in r["thresholds"]:
            print(f"  proj@{t['threshold']}: acc {t['acc']:.4f} easy {t['easy_acc']:.4f} hard {t['hard_acc']:.4f} avgL eval {t['avg_layers_eval']:.2f} all {t['avg_layers_all']:.2f} exit<last {t['frac_exit_before_last']:.3f}", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {"n_seeds": len(tag_runs),
           "full_acc": float(np.mean([r["full_acc"] for r in tag_runs])),
           "full_hard": float(np.mean([r["full_hard"] for r in tag_runs])),
           "thresholds": []}
    for thr in [float(x) for x in args.thresholds.split(",")]:
        ts = [next(t for t in r["thresholds"] if t["threshold"] == thr) for r in tag_runs]
        agg["thresholds"].append({"threshold": thr,
                                  "acc": float(np.mean([t["acc"] for t in ts])),
                                  "hard_acc": float(np.mean([t["hard_acc"] for t in ts])),
                                  "avg_layers_eval": float(np.mean([t["avg_layers_eval"] for t in ts])),
                                  "avg_layers_all": float(np.mean([t["avg_layers_all"] for t in ts]))})
    json.dump({"tag": args.tag, "config": vars(args), "aggregate": agg},
              open(args.out.replace("_runs.json", "_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

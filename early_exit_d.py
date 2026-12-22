"""#5d: can optimized early-exit latency beat full-depth on a larger model?

Model: scaled early-exit LM from early_exit_scaled_train.py (T=64, L=10, d=256,
d_ff=1024, 8 heads; ~? params), trained 3 seeds; full acc ~1.0, proj early exit
at thr .5/.7/.9 keeps acc >= .9996 while evaluated positions exit after ~1.46/10
layers. Compare END-TO-END forward latency for:
  full_fast : standard full-depth forward, final head only (fair full baseline)
  full_heads: forward_full (computes/stacks all exit heads; reference only)
  active    : batched active-only (flatten active tokens; exited tokens only get
              projected K/V; exit head computed only for active tokens)
  compiled  : torch.compile(active) and torch.compile(full_fast) if compilable
Stop-loss (pre-registered): if the best optimized early-exit latency is not
strictly lower than full_fast (speedup > 1.0) on the scaled model while keeping
quality within 0.5pp, stop the early-exit line.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_exit import EarlyExitLM, gen_lm, DEV


@torch.no_grad()
def forward_full_fast(model, idx):
    """Standard full-depth inference: all L blocks, only final-layer head."""
    B, T = idx.shape
    h = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    for blk in model.blocks:
        h = blk(h)
    return model.exit_heads[-1](model.ln_f(h))


@torch.no_grad()
def forward_active_batched(model, idx, mode="proj", threshold=0.5):
    """Batched active-only early exit, optimized: exit-head computed only for active tokens,
    causal mask precomputed, projected K/V for exited tokens."""
    model.eval()
    B, T = idx.shape; dev = idx.device
    L, H, hd, D = model.L, model.h, model.hd, model.d
    h = model.emb(idx) + model.pos(torch.arange(T, device=dev))[None]
    exited = torch.zeros(B, T, dtype=torch.bool, device=dev)
    sk = torch.zeros(B, T, H, hd, device=dev); sv = torch.zeros(B, T, H, hd, device=dev)
    sh = torch.zeros(B, T, D, device=dev)
    exit_layer = torch.full((B, T), L - 1, dtype=torch.long, device=dev)
    logits_out = torch.zeros(B, T, model.vocab, device=dev)
    pos = torch.arange(T, device=dev)
    causal = pos[None, :] <= pos[:, None]                 # [T,T] True => allowed
    active_ops = 0; exit_kv = 0
    for l, blk in enumerate(model.blocks):
        active = ~exited
        idx_flat = active.nonzero(as_tuple=False)
        rows, cols = idx_flat[:, 0], idx_flat[:, 1]
        na = rows.numel()
        if na == 0:
            break
        active_ops += na
        ha = h[rows, cols]
        hn = blk.ln1(ha)
        q = blk.attn.q_proj(hn).view(na, H, hd)
        ka = blk.attn.k_proj(hn).view(na, H, hd)
        va = blk.attn.v_proj(hn).view(na, H, hd)
        k_full = torch.zeros(B, T, H, hd, device=dev); v_full = torch.zeros(B, T, H, hd, device=dev)
        k_full[rows, cols] = ka; v_full[rows, cols] = va
        if l > 0 and exited.any():
            ex = exited.nonzero(as_tuple=False); er, ec = ex[:, 0], ex[:, 1]
            if mode == "copy":
                ke = sk[er, ec]; ve = sv[er, ec]
            elif mode == "zero":
                ke = torch.zeros_like(sk[er, ec]); ve = torch.zeros_like(sv[er, ec])
            elif mode == "proj":
                he = blk.ln1(sh[er, ec])
                ke = blk.attn.k_proj(he).view(-1, H, hd)
                ve = blk.attn.v_proj(he).view(-1, H, hd)
                exit_kv += ex.shape[0]
            else:
                raise ValueError(mode)
            k_full[er, ec] = ke; v_full[er, ec] = ve
        k_rows = k_full[rows]; v_rows = v_full[rows]
        scores = torch.einsum("nhd,nthd->nht", q, k_rows) / math.sqrt(hd)
        allow = causal[cols]                             # [na,T]
        scores = scores.masked_fill(~allow[:, None, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        a = torch.einsum("nht,nthd->nhd", probs, v_rows).reshape(na, D)
        h_new = ha + blk.attn.o_proj(a)
        h_new = h_new + blk.fc2(F.silu(blk.fc1(blk.ln2(h_new))))
        h[rows, cols] = h_new
        logits_a = model.exit_heads[l](model.ln_f(h_new))    # only active tokens
        if l < L - 1:
            conf = F.softmax(logits_a.float(), dim=-1).max(-1).values
            newly = conf >= threshold
            if newly.any():
                nr, nc = rows[newly], cols[newly]
                exit_layer[nr, nc] = l
                logits_out[nr, nc] = logits_a[newly]
                sk[nr, nc] = ka[newly]; sv[nr, nc] = va[newly]
                sh[nr, nc] = h_new[newly]
                exited[nr, nc] = True
        else:
            exit_layer[rows, cols] = L - 1
            logits_out[rows, cols] = logits_a
            exited[:] = True
    return logits_out, exit_layer, {"active_token_layers": active_ops, "exit_kv_projects": exit_kv}


@torch.no_grad()
def quality(model, X, types, thr, bs=256):
    T = X.shape[1]; pe = torch.arange(8, T - 1); te = types[pe]
    gold = X[:, 1:][:, pe].cpu()
    preds = []; exs = []
    for i in range(0, X.shape[0], bs):
        lg, ex, _ = forward_active_batched(model, X[i:i + bs, :-1], "proj", thr)
        preds.append(lg[:, pe].argmax(-1).cpu()); exs.append(ex[:, pe].cpu())
    pred = torch.cat(preds, 0); ex = torch.cat(exs, 0)
    ok = pred == gold
    return {"acc": float(ok.float().mean()), "easy": float(ok[:, te == 0].float().mean()),
            "hard": float(ok[:, te == 1].float().mean()),
            "avg_layers_eval": float((ex.float() + 1).mean())}


@torch.no_grad()
def bench(fn_full, fn_active, X, n_time, B, reps=5, warmup_batches=3):
    n = (n_time // B) * B
    idx = X[:n, :-1].contiguous()
    def time_fn(fn, reps=reps):
        for i in range(min(n, warmup_batches * B), 0, -B):
            fn(idx[i - B:i])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            for i in range(0, n, B):
                fn(idx[i:i + B])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / (n * reps)
    # interleave full/active to reduce thermal/order bias
    tf, ta = [], []
    for r in range(3):
        if r % 2 == 0:
            tf.append(time_fn(fn_full)); ta.append(time_fn(fn_active))
        else:
            ta.append(time_fn(fn_active)); tf.append(time_fn(fn_full))
    tf.sort(); ta.sort()
    return {"B": B, "n": n, "full_ms_per_seq": tf[len(tf)//2], "active_ms_per_seq": ta[len(ta)//2],
            "speedup_active_vs_full": tf[len(tf)//2] / ta[len(ta)//2],
            "full_all": tf, "active_all": ta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="arch_test/exit_scaled_s0.pt,arch_test/exit_scaled_s1.pt,arch_test/exit_scaled_s2.pt")
    ap.add_argument("--seed_labels", default="0,1,2")
    ap.add_argument("--thresholds", default="0.5,0.9")
    ap.add_argument("--batches", default="1,16,32,64,128")
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--n_time_small", type=int, default=128)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--out", default="arch_test/early_exit_d.json")
    args = ap.parse_args()
    Xte, types = gen_lm(args.n_test, T=64, seed=202)
    out = {"config": {"T": 64, "L": 10, "d": 256, "d_ff": 1024, "h": 8}, "models": {}, "args": vars(args)}
    for path, lab in zip(args.models.split(","), args.seed_labels.split(",")):
        ck = torch.load(path, map_location=DEV, weights_only=False)
        cfg = ck["config"]
        model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                            d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(DEV)
        model.load_state_dict(ck["state_dict"]); model.eval()
        print(f"[model {lab}] loaded {path}", flush=True)
        with torch.no_grad():
            lf = forward_full_fast(model, Xte[:, :-1])
            pe = torch.arange(8, 64 - 1); te = types[pe]; gold = Xte[:, 1:][:, pe].cpu()
            okf = lf[:, pe].cpu().argmax(-1) == gold
            full_acc = float(okf.float().mean())
            full_heads_ms = None
        r = {"path": path, "full_acc": full_acc, "sweeps": []}
        print(f"  full_acc {full_acc:.4f}", flush=True)
        for thr in [float(x) for x in args.thresholds.split(",")]:
            q = quality(model, Xte, types, thr)
            print(f"  thr {thr}: active quality {q}", flush=True)
            r["sweeps"].append({"threshold": thr, "quality": q, "bench": []})
        if not hasattr(model, "_bench_done"):
            model._bench_done = True
        out["models"][lab] = r
        # benches for each threshold; reuse full model
        for sw in r["sweeps"]:
            thr = sw["threshold"]
            fn_full = lambda z: forward_full_fast(model, z)
            fn_active = lambda z, thr=thr: forward_active_batched(model, z, "proj", thr)[0]
            for B in [int(x) for x in args.batches.split(",")]:
                reps = 5 if B >= 32 else 1
                ntime = args.n_time if B >= 32 else args.n_time_small
                b = bench(fn_full, fn_active, Xte, ntime, B, reps=reps)
                sw["bench"].append(b)
                print(f"  B{B}: full {b['full_ms_per_seq']:.3f} active {b['active_ms_per_seq']:.3f} ms/seq speedup {b['speedup_active_vs_full']:.2f}x", flush=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # summary
    summary = {"models": {}, "any_speedup": False}
    for lab, r in out["models"].items():
        best = None
        for sw in r["sweeps"]:
            for b in sw["bench"]:
                if best is None or b["speedup_active_vs_full"] > best["speedup"]:
                    best = {"speedup": b["speedup_active_vs_full"], "threshold": sw["threshold"], "B": b["B"],
                            "full_ms": b["full_ms_per_seq"], "active_ms": b["active_ms_per_seq"]}
        summary["models"][lab] = {"full_acc": r["full_acc"], "best": best, "sweeps": r["sweeps"]}
        if best and best["speedup"] > 1.0: summary["any_speedup"] = True
    json.dump(summary, open(args.out.replace(".json", "_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SUMMARY best speedup per model:")
    for lab, s in summary["models"].items(): print(lab, s["best"])


if __name__ == "__main__":
    main()

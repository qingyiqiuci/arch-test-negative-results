"""#5d kernel optimization attempt: active-v2 (fewer syncs/allocations, maintained
active/exited lists) + torch.compile, vs full_fast on the scaled early-exit LM.

Stop-loss: if even the best optimized early-exit (eager-v2 or compiled) is not
faster than the best full-depth baseline, the early-exit line is stopped.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_exit import EarlyExitLM, gen_lm, DEV
from early_exit_d import forward_full_fast, forward_active_batched


@torch.no_grad()
def forward_active_v2(model, idx, threshold=0.5):
    """Batched active-only v2: no .any() syncs, preallocated K/V buffers, maintained lists."""
    model.eval()
    B, T = idx.shape; dev = idx.device
    L, H, hd, D = model.L, model.h, model.hd, model.d
    h = model.emb(idx) + model.pos(torch.arange(T, device=dev))[None]
    k_full = torch.zeros(B, T, H, hd, device=dev); v_full = torch.zeros(B, T, H, hd, device=dev)
    sh = torch.zeros(B, T, D, device=dev)
    exit_layer = torch.full((B, T), L - 1, dtype=torch.long, device=dev)
    logits_out = torch.zeros(B, T, model.vocab, device=dev)
    pos = torch.arange(T, device=dev)
    causal = pos[None, :] <= pos[:, None]
    grid = torch.cartesian_prod(torch.arange(B, device=dev), torch.arange(T, device=dev))
    ar = grid[:, 0]; ac = grid[:, 1]
    er = torch.zeros(0, dtype=torch.long, device=dev); ec = torch.zeros(0, dtype=torch.long, device=dev)
    for l, blk in enumerate(model.blocks):
        na = ar.numel()
        if na == 0:
            break
        ha = h[ar, ac]
        hn = blk.ln1(ha)
        q = blk.attn.q_proj(hn).view(na, H, hd)
        ka = blk.attn.k_proj(hn).view(na, H, hd)
        va = blk.attn.v_proj(hn).view(na, H, hd)
        k_full[ar, ac] = ka; v_full[ar, ac] = va
        if l > 0:
            he = blk.ln1(sh[er, ec])
            ke = blk.attn.k_proj(he).view(-1, H, hd)
            ve = blk.attn.v_proj(he).view(-1, H, hd)
            k_full[er, ec] = ke; v_full[er, ec] = ve
        k_rows = k_full[ar]; v_rows = v_full[ar]
        scores = torch.einsum("nhd,nthd->nht", q, k_rows) / math.sqrt(hd)
        scores = scores.masked_fill(~causal[ac][:, None, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        a = torch.einsum("nht,nthd->nhd", probs, v_rows).reshape(na, D)
        h_new = ha + blk.attn.o_proj(a)
        h_new = h_new + blk.fc2(F.silu(blk.fc1(blk.ln2(h_new))))
        h[ar, ac] = h_new
        logits_a = model.exit_heads[l](model.ln_f(h_new))
        if l < L - 1:
            conf = F.softmax(logits_a.float(), dim=-1).max(-1).values
            newly = conf >= threshold
            nr = ar[newly]; nc = ac[newly]
            exit_layer[nr, nc] = l
            logits_out[nr, nc] = logits_a[newly]
            sh[nr, nc] = h_new[newly]
            if nr.numel() > 0:
                er = torch.cat([er, nr]); ec = torch.cat([ec, nc])
            keep = ~newly
            ar = ar[keep]; ac = ac[keep]
        else:
            exit_layer[ar, ac] = L - 1
            logits_out[ar, ac] = logits_a
    return logits_out, exit_layer


@torch.no_grad()
def quality_v2(model, X, types, thr, bs=256):
    T = X.shape[1]; pe = torch.arange(8, T - 1); te = types[pe]; gold = X[:, 1:][:, pe].cpu()
    preds = []; exs = []
    for i in range(0, X.shape[0], bs):
        lg, ex = forward_active_v2(model, X[i:i + bs, :-1], thr)
        preds.append(lg[:, pe].argmax(-1).cpu()); exs.append(ex[:, pe].cpu())
    pred = torch.cat(preds); ex = torch.cat(exs); ok = pred == gold
    return {"acc": float(ok.float().mean()), "easy": float(ok[:, te == 0].float().mean()),
            "hard": float(ok[:, te == 1].float().mean()), "avg_layers_eval": float((ex.float() + 1).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="arch_test/exit_scaled_s0.pt,arch_test/exit_scaled_s1.pt,arch_test/exit_scaled_s2.pt")
    ap.add_argument("--seed_labels", default="0,1,2")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--bs", default="64,128")
    ap.add_argument("--out", default="arch_test/early_exit_d_compile.json")
    args = ap.parse_args()
    Xte, types = gen_lm(args.n_test, T=64, seed=202)
    out = {"config": vars(args), "models": {}}
    for path, lab in zip(args.models.split(","), args.seed_labels.split(",")):
        ck = torch.load(path, map_location=DEV, weights_only=False); cfg = ck["config"]
        model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                            d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(DEV)
        model.load_state_dict(ck["state_dict"]); model.eval()
        q2 = quality_v2(model, Xte, types, args.threshold)
        print(f"[s{lab}] active_v2 quality {q2}", flush=True)
        r = {"quality_v2": q2, "variants": {}}
        fn = {
            "eager_full": lambda z: forward_full_fast(model, z),
            "eager_active": lambda z: forward_active_batched(model, z, "proj", args.threshold)[0],
            "eager_active_v2": lambda z: forward_active_v2(model, z, args.threshold),
        }
        # compile (may be slow / graph break); record separately
        compiled = {}
        for name, base in [("compiled_full", fn["eager_full"]), ("compiled_active", fn["eager_active_v2"])]:
            t0 = time.time()
            try:
                cf = torch.compile(base, dynamic=True)
                # warmup once at largest batch
                with torch.no_grad():
                    cf(Xte[:int(args.bs.split(",")[-1]), :-1].contiguous())
                torch.cuda.synchronize()
                compiled[name] = cf
                r["variants"].setdefault(name + "_compile_seconds", time.time() - t0)
                print(f"[s{lab}] compiled {name} in {time.time()-t0:.1f}s", flush=True)
            except Exception as e:
                r["variants"][name + "_error"] = repr(e)[:500]
                print(f"[s{lab}] compile {name} failed: {e}", flush=True)
        fns = dict(fn); fns.update(compiled)
        for B in [int(x) for x in args.bs.split(",")]:
            n = (args.n_time // B) * B; idx = Xte[:n, :-1].contiguous()
            res = {}
            for name, f in fns.items():
                with torch.no_grad():
                    for _ in range(3):
                        f(idx[:B])
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                    ts = []
                    for rep in range(5):
                        t0 = time.perf_counter()
                        for i in range(0, n, B):
                            f(idx[i:i + B])
                        if torch.cuda.is_available(): torch.cuda.synchronize()
                        ts.append((time.perf_counter() - t0) * 1000.0 / n)
                ts.sort(); res[name] = ts[len(ts) // 2]
            best_full = min(res.get("eager_full", 9e9), res.get("compiled_full", 9e9))
            best_active = min(res.get("eager_active", 9e9), res.get("eager_active_v2", 9e9), res.get("compiled_active", 9e9))
            r["variants"][f"B{B}"] = {"ms_per_seq": res,
                                     "best_full_ms": best_full, "best_active_ms": best_active,
                                     "best_speedup_vs_best_full": best_full / best_active}
            print(f"[s{lab}] B{B} " + " ".join(f"{k}={v:.3f}" for k, v in res.items()) + f" | best speedup {best_full/best_active:.2f}x", flush=True)
        out["models"][lab] = r
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

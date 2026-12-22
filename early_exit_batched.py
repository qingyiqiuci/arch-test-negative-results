"""#5c: batched active-only early exit — can we get a real wall-clock speedup?

#5b implemented active-only but B=1 naive Python loop -> slower than full (3.4-4.8x).
Here we implement a BATCHED active-only forward: flatten all active tokens across the
batch, use batched einsum attention against the mixed K/V rows, scatter hidden back.
Only active tokens do Q/K/V/O/MLP; exited tokens only get K/V via copy/proj/zero.
We verify quality matches dense simulation, then benchmark batch sizes B=32/64/128
against full forward and dense simulation on the same trained models (seed0/1).
"""
import argparse, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_exit import EarlyExitLM, gen_lm, DEV


@torch.no_grad()
def forward_active_batched(model, idx, mode="proj", threshold=0.5):
    model.eval()
    B, T = idx.shape
    dev = idx.device
    L, H, hd, D = model.L, model.h, model.hd, model.d
    h = model.emb(idx) + model.pos(torch.arange(T, device=dev))[None]    # [B,T,D]
    exited = torch.zeros(B, T, dtype=torch.bool, device=dev)
    sk = torch.zeros(B, T, H, hd, device=dev); sv = torch.zeros(B, T, H, hd, device=dev)
    sh = torch.zeros(B, T, D, device=dev)
    exit_layer = torch.full((B, T), L - 1, dtype=torch.long, device=dev)
    logits_out = torch.zeros(B, T, model.vocab, device=dev)
    pos = torch.arange(T, device=dev)
    active_ops = 0; exit_kv = 0
    for l, blk in enumerate(model.blocks):
        active = ~exited
        na = int(active.sum().item())
        if na == 0:
            break
        active_ops += na
        idx_flat = active.nonzero(as_tuple=False)
        rows, cols = idx_flat[:, 0], idx_flat[:, 1]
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
                exit_kv += int(ex.shape[0])
            else:
                raise ValueError(mode)
            k_full[er, ec] = ke; v_full[er, ec] = ve
        # active queries attend to all keys <= their own position in their row
        k_rows = k_full[rows]                    # [na,T,H,hd]
        v_rows = v_full[rows]
        scores = torch.einsum("nhd,nthd->nht", q, k_rows) / math.sqrt(hd)
        allow = pos[None, :] <= cols[:, None]     # [na,T]
        scores = scores.masked_fill(~allow[:, None, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        a = torch.einsum("nht,nthd->nhd", probs, v_rows).reshape(na, D)
        h_new = ha + blk.attn.o_proj(a)
        h_new = h_new + blk.fc2(F.silu(blk.fc1(blk.ln2(h_new))))
        h[rows, cols] = h_new
        logits_l = model.exit_heads[l](model.ln_f(h))
        if l < L - 1:
            conf = F.softmax(logits_l[rows, cols].float(), dim=-1).max(-1).values
            newly = conf >= threshold
            if newly.any():
                nr, nc = rows[newly], cols[newly]
                exit_layer[nr, nc] = l
                logits_out[nr, nc] = logits_l[nr, nc]
                sk[nr, nc] = ka[newly]; sv[nr, nc] = va[newly]
                sh[nr, nc] = h_new[newly]
                exited[nr, nc] = True
        else:
            rem = ~exited
            rr, cc = rem.nonzero(as_tuple=False)[:, 0], rem.nonzero(as_tuple=False)[:, 1]
            exit_layer[rr, cc] = L - 1
            logits_out[rr, cc] = logits_l[rr, cc]
            exited[:] = True
    return logits_out, exit_layer, {"active_token_layers": active_ops, "exit_kv_projects": exit_kv}


@torch.no_grad()
def eval_batched(model, X, types, mode, thr, bs=256):
    B, T = X.shape; pe = torch.arange(8, T - 1); te = types[pe]
    preds = []; exs = []
    for i in range(0, B, bs):
        lg, ex, _ = forward_active_batched(model, X[i:i + bs, :-1], mode=mode, threshold=thr)
        preds.append(lg[:, pe].argmax(-1).cpu()); exs.append(ex[:, pe].cpu())
    pred = torch.cat(preds, 0); ex = torch.cat(exs, 0)
    gold = X[:, 1:][:, pe].cpu(); ok = pred == gold
    return {"acc": float(ok.float().mean()), "easy": float(ok[:, te == 0].float().mean()),
            "hard": float(ok[:, te == 1].float().mean()),
            "avg_layers_all": float((ex.float() + 1).mean())}


@torch.no_grad()
def bench(model, X, n, B, mode, thr, reps=3):
    idx = X[:n, :-1].contiguous(); n = (n // B) * B
    idx = idx[:n].contiguous()
    def run(fn):
        # warmup
        for i in range(0, min(n, 2 * B), B):
            fn(idx[i:i + B])
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        for _ in range(reps):
            for i in range(0, n, B):
                fn(idx[i:i + B])
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        return (time.perf_counter() - t0) * 1000.0 / (n * reps)
    t_full = run(lambda z: model.forward_full(z))
    t_dense = run(lambda z: model.forward_early(z, mode=mode, threshold=thr))
    t_act = run(lambda z: forward_active_batched(model, z, mode=mode, threshold=thr))
    return {"B": B, "n": n, "mode": mode, "threshold": thr,
            "full_ms_per_seq": t_full, "dense_sim_ms_per_seq": t_dense, "active_ms_per_seq": t_act,
            "speedup_active_vs_full": t_full / t_act,
            "speedup_active_vs_dense_sim": t_dense / t_act}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="arch_test/exit_active_s0.pt,arch_test/exit_active_s1.pt")
    ap.add_argument("--seed_labels", default="0,1")
    ap.add_argument("--thresholds", default="0.5,0.7,0.9")
    ap.add_argument("--batches", default="32,64,128")
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--n_time", type=int, default=1024)
    ap.add_argument("--out", default="arch_test/early_exit_batched.json")
    args = ap.parse_args()
    cfg = {"steps": 1600, "bs": 128, "lr": 1.5e-3, "lr_min": 1e-4, "warmup": 100, "wd": 0.01,
           "L": 6, "d": 96, "n_heads": 4, "d_ff": 192, "aux_w": 0.5, "n_train": 30000,
           "n_test": args.n_test, "T": 20}
    Xte, types = gen_lm(args.n_test, T=cfg["T"], seed=202)
    out = {"config": cfg, "models": {}, "args": vars(args)}
    for path, lab in zip(args.models.split(","), args.seed_labels.split(",")):
        model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
                            max_len=cfg["T"] + 2).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV))
        model.eval()
        logits_full, _ = model.forward_full(Xte[:, :-1]); pe = torch.arange(8, cfg["T"] - 1)
        te = types[pe]; gold = Xte[:, 1:][:, pe].cpu(); pf = logits_full[-1][:, pe].cpu().argmax(-1); ok = pf == gold
        r = {"path": path, "full_acc": float(ok.float().mean()), "full_easy": float(ok[:, te == 0].float().mean()),
             "full_hard": float(ok[:, te == 1].float().mean()), "sweeps": []}
        print(f"[model {lab}] full {r['full_acc']:.4f} easy {r['full_easy']:.4f} hard {r['full_hard']:.4f}", flush=True)
        for thr in [float(x) for x in args.thresholds.split(",")]:
            # verify batched active == dense simulation
            qa = eval_batched(model, Xte, types, "proj", thr)
            logits_e, exit_layer = model.forward_early(Xte[:, :-1], mode="proj", threshold=thr)
            pred_e = logits_e[:, pe].cpu().argmax(-1); ok_e = pred_e == gold
            qd = {"acc": float(ok_e.float().mean()), "easy": float(ok_e[:, te == 0].float().mean()),
                  "hard": float(ok_e[:, te == 1].float().mean()),
                  "avg_layers_all": float((exit_layer.cpu().float() + 1).mean())}
            rec = {"threshold": thr, "batched_active_quality": qa, "dense_quality": qd, "benches": []}
            print(f" thr {thr}: batched active acc {qa['acc']:.4f}/{qd['acc']:.4f} avgL {qa['avg_layers_all']:.2f}/{qd['avg_layers_all']:.2f}", flush=True)
            for B in [int(x) for x in args.batches.split(",")]:
                bm = bench(model, Xte, min(args.n_time, args.n_test), B, "proj", thr)
                rec["benches"].append(bm)
                print(f"   B{B}: full {bm['full_ms_per_seq']:.3f} dense {bm['dense_sim_ms_per_seq']:.3f} active {bm['active_ms_per_seq']:.3f} ms/seq; speedup vs full {bm['speedup_active_vs_full']:.2f}x", flush=True)
            r["sweeps"].append(rec)
        out["models"][lab] = r
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

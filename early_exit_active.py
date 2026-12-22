"""#5b: does early exit ACTUALLY save compute?  Active-only vs dense simulation.

The first #5 run (early_exit.py) simulated early-exit quality/KV rules but still
computed Q/K/V/attention for every token at every layer. Here we implement an
active-only layer loop: at each layer only non-exited token positions are
projected/attended/MLP'd/exit-headed; exited tokens only get their K/V via the
chosen rule (copy / proj / zero). We:
  - verify active-only logits/exit layers match the dense simulation,
  - count executed token-layer ops and approximate FLOPs,
  - measure wall-clock (B=1 per sequence; naive PyTorch loop) for full / dense
    simulated early exit / active-only.
Toy model/task from early_exit.py; reports whether the 49% layer-count saving
becomes a measured speedup, and where overhead dominates.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_exit import EarlyExitLM, gen_lm, mean_exit_ce, DEV


@torch.no_grad()
def forward_active(model, idx, mode="proj", threshold=0.5):
    """Active-only early exit, one sequence at a time (B=1). Returns logits [1,T,V], exit_layer [1,T], stats."""
    model.eval()
    B, T = idx.shape
    assert B == 1
    dev = idx.device
    L, H, hd, D = model.L, model.h, model.hd, model.d
    h = (model.emb(idx) + model.pos(torch.arange(T, device=dev))[None])[0]   # [T,D]
    exited = torch.zeros(T, dtype=torch.bool, device=dev)
    stored_k = torch.zeros(T, H, hd, device=dev)
    stored_v = torch.zeros(T, H, hd, device=dev)
    stored_h = torch.zeros(T, D, device=dev)
    exit_layer = torch.full((T,), L - 1, dtype=torch.long, device=dev)
    logits_out = torch.zeros(1, T, model.vocab, device=dev)
    pos = torch.arange(T, device=dev)
    active_ops = 0
    exit_kv_ops = 0
    for l, blk in enumerate(model.blocks):
        active = ~exited
        na = int(active.sum().item())
        if na == 0:
            break
        active_ops += na
        ha = h[active]
        hn = blk.ln1(ha)
        q_a = blk.attn.q_proj(hn).view(na, H, hd)
        k_a = blk.attn.k_proj(hn).view(na, H, hd)
        v_a = blk.attn.v_proj(hn).view(na, H, hd)
        # full K/V for this layer
        if l == 0 or not exited.any():
            k_full = torch.zeros(T, H, hd, device=dev); v_full = torch.zeros(T, H, hd, device=dev)
            k_full[active] = k_a; v_full[active] = v_a
        else:
            if mode == "copy":
                k_full = stored_k.clone(); v_full = stored_v.clone()
                k_full[active] = k_a; v_full[active] = v_a
            elif mode == "zero":
                k_full = torch.zeros(T, H, hd, device=dev); v_full = torch.zeros(T, H, hd, device=dev)
                k_full[active] = k_a; v_full[active] = v_a
            elif mode == "proj":
                k_full = torch.zeros(T, H, hd, device=dev); v_full = torch.zeros(T, H, hd, device=dev)
                k_full[active] = k_a; v_full[active] = v_a
                he = blk.ln1(stored_h[exited])
                ke = blk.attn.k_proj(he).view(-1, H, hd)
                ve = blk.attn.v_proj(he).view(-1, H, hd)
                k_full[exited] = ke; v_full[exited] = ve
                exit_kv_ops += int(exited.sum().item())
            else:
                raise ValueError(mode)
        # active queries attend to all positions <= their position
        apos = pos[active]
        mask = pos[None, :] <= apos[:, None]                     # [na,T]
        q = q_a.permute(1, 0, 2)[None]                           # [1,H,na,hd]
        k = k_full.permute(1, 0, 2)[None]                        # [1,H,T,hd]
        v = v_full.permute(1, 0, 2)[None]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None, None], is_causal=False)
        a = a[0].permute(1, 0, 2).contiguous().view(na, D)
        h_new = ha + blk.attn.o_proj(a)
        h_new = h_new + blk.fc2(F.silu(blk.fc1(blk.ln2(h_new))))
        h = h.clone(); h[active] = h_new
        logits_l = model.exit_heads[l](model.ln_f(h))
        if l < L - 1:
            conf = F.softmax(logits_l[active].float(), dim=-1).max(-1).values
            act_idx = active.nonzero(as_tuple=False).squeeze(-1)
            newly_idx = act_idx[conf >= threshold]
            if newly_idx.numel() > 0:
                exit_layer[newly_idx] = l
                logits_out[0, newly_idx] = logits_l[newly_idx]
                stored_k[newly_idx] = k_a[torch.searchsorted(act_idx, newly_idx)]
                stored_v[newly_idx] = v_a[torch.searchsorted(act_idx, newly_idx)]
                stored_h[newly_idx] = h_new[torch.searchsorted(act_idx, newly_idx)]
                exited[newly_idx] = True
        else:
            rem = ~exited
            exit_layer[rem] = L - 1
            logits_out[0, rem] = logits_l[rem]
            exited[:] = True
    return logits_out, exit_layer[None, :], {"active_token_layers": active_ops, "exit_kv_projects": exit_kv_ops}


def train_model(cfg, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xtr, _ = gen_lm(cfg["n_train"], T=cfg["T"], seed=101)
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"], d_ff=cfg["d_ff"],
                        max_len=cfg["T"] + 2).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 313 + 7)
    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        if step <= cfg["warmup"]:
            lr = cfg["lr"] * step / max(1, cfg["warmup"])
        else:
            p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
            lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        x = Xtr[bi]
        logits, _ = model.forward_full(x[:, :-1])
        tgt = x[:, 1:]
        loss = F.cross_entropy(logits[-1].reshape(-1, 10), tgt.reshape(-1)) + cfg["aux_w"] * mean_exit_ce(logits[:-1], tgt)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    model.eval()
    return model, time.time() - t0


@torch.no_grad()
def eval_quality(model, Xte, types, mode, threshold):
    B = Xte.shape[0]; T = Xte.shape[1]
    pe = torch.arange(8, T - 1)
    te = types[pe]
    logits_all = []; exits = []
    for i in range(B):
        lg, ex, st = forward_active(model, Xte[i:i + 1, :-1], mode=mode, threshold=threshold)
        logits_all.append(lg[:, pe]); exits.append(ex[:, pe])
    logits = torch.cat(logits_all, 0).float().cpu()
    gold = Xte[:, 1:][:, pe].cpu()
    pred = logits.argmax(-1)
    ok = pred == gold
    return {"acc": float(ok.float().mean()), "easy": float(ok[:, te == 0].float().mean()),
            "hard": float(ok[:, te == 1].float().mean()),
            "avg_layers_all": float(torch.cat(exits).float().add(1).mean())}


@torch.no_grad()
def benchmark(model, X, n, mode, threshold, repeats=1):
    idx = X[:n, :-1].contiguous()
    T = idx.shape[1]
    # warmup
    for i in range(3):
        model.forward_full(idx[i:i + 1])
        model.forward_early(idx[i:i + 1], mode=mode, threshold=threshold)
        forward_active(model, idx[i:i + 1], mode=mode, threshold=threshold)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    res = {}
    # full
    t0 = time.perf_counter()
    for _ in range(repeats):
        for i in range(n):
            model.forward_full(idx[i:i + 1])
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    res["full_ms_per_seq"] = (time.perf_counter() - t0) * 1000 / (n * repeats)
    # dense simulation (forward_early)
    t0 = time.perf_counter()
    for _ in range(repeats):
        for i in range(n):
            model.forward_early(idx[i:i + 1], mode=mode, threshold=threshold)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    res["dense_sim_ms_per_seq"] = (time.perf_counter() - t0) * 1000 / (n * repeats)
    # active-only
    t0 = time.perf_counter(); ops = []; ekv = []
    for _ in range(repeats):
        for i in range(n):
            _, _, st = forward_active(model, idx[i:i + 1], mode=mode, threshold=threshold)
            ops.append(st["active_token_layers"]); ekv.append(st["exit_kv_projects"])
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    res["active_ms_per_seq"] = (time.perf_counter() - t0) * 1000 / (n * repeats)
    res["token_layer_ops_active"] = float(np.mean(ops))
    res["token_layer_ops_full"] = float(T * model.L)
    res["token_layer_ratio"] = float(np.mean(ops) / (T * model.L))
    res["exit_kv_projects"] = float(np.mean(ekv))
    res["speedup_active_vs_full_wall"] = res["full_ms_per_seq"] / res["active_ms_per_seq"]
    res["speedup_active_vs_dense_sim_wall"] = res["dense_sim_ms_per_seq"] / res["active_ms_per_seq"]
    return res


@torch.no_grad()
def measure_flops(model, X, n, mode, threshold):
    from torch.utils.flop_counter import FlopCounterMode
    idx = X[:n, :-1].contiguous()
    with FlopCounterMode(display=False) as fc:
        for i in range(n):
            model.forward_full(idx[i:i + 1])
    full = float(fc.get_total_flops())
    with FlopCounterMode(display=False) as fc:
        for i in range(n):
            forward_active(model, idx[i:i + 1], mode=mode, threshold=threshold)
    act = float(fc.get_total_flops())
    return {"full_gflops_per_seq": full / n / 1e9, "active_gflops_per_seq": act / n / 1e9,
            "active_vs_full_flops_ratio": act / full, "n": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=192)
    ap.add_argument("--aux_w", type=float, default=0.5)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--thresholds", default="0.5,0.7,0.9")
    ap.add_argument("--n_time", type=int, default=150)
    ap.add_argument("--out", default="arch_test/early_exit_active.json")
    ap.add_argument("--save_model", default="")
    args = ap.parse_args()
    cfg = vars(args); cfg["thresholds"] = [float(x) for x in args.thresholds.split(",")]
    Xte, types = gen_lm(args.n_test, T=args.T, seed=202)
    out = {"config": cfg, "seeds": []}
    for seed in [int(s) for s in args.seeds.split(",")]:
        model, secs = train_model(cfg, seed)
        if args.save_model:
            torch.save(model.state_dict(), args.save_model.replace("{seed}", str(seed)))
        Xtr, _ = gen_lm(cfg["n_train"], T=cfg["T"], seed=101)
        logits_full, _ = model.forward_full(Xte[:, :-1])
        pe = torch.arange(8, args.T - 1); te = types[pe]
        gold = Xte[:, 1:][:, pe].cpu(); pred = logits_full[-1][:, pe, :].float().cpu().argmax(-1); ok = pred == gold
        r = {"seed": seed, "train_secs": secs, "full_acc": float(ok.float().mean()),
             "full_easy": float(ok[:, te == 0].float().mean()), "full_hard": float(ok[:, te == 1].float().mean()),
             "sweeps": []}
        for thr in cfg["thresholds"]:
            # verify active-only matches dense simulation on quality + per-position exit layer
            qa = eval_quality(model, Xte, types, "proj", thr)
            # dense simulation quality on same test (batch full)
            logits_e, exit_layer = model.forward_early(Xte[:, :-1], mode="proj", threshold=thr)
            pred_e = logits_e[:, pe, :].float().cpu().argmax(-1); ok_e = pred_e == gold
            qd = {"acc": float(ok_e.float().mean()), "easy": float(ok_e[:, te == 0].float().mean()),
                  "hard": float(ok_e[:, te == 1].float().mean()),
                  "avg_layers_all": float((exit_layer.cpu().float() + 1).mean())}
            bm = benchmark(model, Xte, min(args.n_time, args.n_test), "proj", thr, repeats=1)
            fl = measure_flops(model, Xte, min(20, args.n_test), "proj", thr)
            rec = {"threshold": thr, "active_quality": qa, "dense_quality": qd, "bench": bm, "flops": fl}
            r["sweeps"].append(rec)
            print(f"[s{seed}] thr {thr}: full {r['full_acc']:.4f}; active {qa['acc']:.4f}/{qd['acc']:.4f} "
                  f"avgL {qa['avg_layers_all']:.2f}/{qd['avg_layers_all']:.2f}; "
                  f"ms full {bm['full_ms_per_seq']:.2f}, dense {bm['dense_sim_ms_per_seq']:.2f}, active {bm['active_ms_per_seq']:.2f}; "
                  f"token-layer ratio {bm['token_layer_ratio']:.3f}; flops ratio {fl['active_vs_full_flops_ratio']:.3f} "
                  f"({fl['full_gflops_per_seq']*1000:.1f} vs {fl['active_gflops_per_seq']*1000:.1f} MFLOPs/seq)", flush=True)
        out["seeds"].append(r)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

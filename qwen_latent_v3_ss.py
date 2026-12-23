"""Round-25 B2: scheduled-sampling P (SS-P) for pure-latent inference, 3 seeds.

Training-data collection (per seed, behaviour policy = P_s{seed}, no grad):
  for each of the 400 DAgger-style rollout rows (train rows with 10<=len(t_ids)<=28,
  shuffled by random.Random(seed+5)):
    h_0 = prompt forward (no gold CoT tokens fed);
    for j=0..L_t-2:
        record (h_j, W[t_j]);
        if j < L_t-2:
            alpha ~ Uniform{0, 0.25, 0.5, 0.75, 1.0}   (iid; random.Random(seed+9001))
            x = (1-alpha)*W[t_j] + alpha*P_s(h_j)      (fp32 -> bf16 inputs_embeds)
            h_{j+1} = Qwen(cache, x)
  alpha=0 -> pure teacher input; alpha=1 -> pure P_s on-policy input; mixed otherwise.

Variants (both pure-latent at inference: e = P(h), run_proj):
  SS-ft     : init P_s{seed}; train_mixed with 512 teacher + 512 SS pairs/step, 800 steps,
              bs=1024, lr=5e-4 cosine, wd=1e-4 (identical to DAgger recipe except on-policy -> mixed-alpha pairs)
  SS-scratch: P from scratch on teacher pairs (19430) U SS pairs (~6945), 90/10 row split by seed,
              2500 steps, bs=1024, lr=1e-3 cosine, wd=1e-4
T120: --eval_only --n 120 --variant ft|scratch (if T30 mean >17).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import lm_qwen_loop as L
from qwen_latent_proj import Proj, build_train_rows, extract_pairs
from qwen_latent_v3_lib import (HERE, ROOT, add_base_args, normalize_args, start_logging, base_cfg, load_env, load_p,
                                get_selected, eval_on, summarize, verdict_t30, verdict_t120, free_cuda,
                                parse_int_list, parse_float_list, sha_or_none, save_json, REF, resolve_device)
from qwen_latent_v3_dagger import train_mixed


@torch.no_grad()
def collect_ss(m, W, P, rows, alphas, rng, row_idx_list, device, log_every=50, log=print):
    H, T, rid = [], [], []
    counts = {str(a): 0 for a in alphas}
    for ri, row in enumerate(rows):
        p_ids, t_ids = row["p_ids"], row["t_ids"]
        Lt = len(t_ids)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        cache = DynamicCache()
        out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][0, -1]
        for j in range(Lt - 1):
            H.append(h.float().cpu())
            T.append(W[t_ids[j]].float().cpu())
            rid.append(int(row_idx_list[ri]))
            if j < Lt - 2:
                a = rng.choice(alphas)
                counts[str(a)] += 1
                p = P(h.float().reshape(1, -1)).reshape(-1)            # fp32 [d]
                x = (1.0 - a) * W[t_ids[j]].float() + a * p
                e = x.view(1, 1, -1).to(torch.bfloat16)
                out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
                h = out.hidden_states[-1][0, -1]
        if (ri + 1) % log_every == 0:
            log("  ss collect %d/%d rows, pairs=%d, alpha_counts=%s" % (ri + 1, len(rows), len(H), counts))
    return torch.stack(H, 0), torch.stack(T, 0), torch.tensor(rid, dtype=torch.long), counts


def train_scratch(H_all, T_all, row_ids, n_rows, d, hidden, steps, bs, lr, seed, device, log=print):
    """Train P from scratch on (H_all,T_all) with per-seed 90/10 row split; mirrors qwen_latent_proj.train_proj."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    P = Proj(d, hidden).to(device)
    opt = torch.optim.AdamW(P.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_rows)
    n_val = max(1, int(0.1 * n_rows))
    val_rows = set(perm[:n_val].tolist())
    mask_val = torch.tensor([int(r) in val_rows for r in row_ids.tolist()], dtype=torch.bool)
    Htr, Ttr = H_all[~mask_val].to(device), T_all[~mask_val].to(device)
    Hva, Tva = H_all[mask_val].to(device), T_all[mask_val].to(device)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 7)
    N = int(Htr.shape[0])
    t0 = time.time()
    losses = []
    for step in range(1, steps + 1):
        prog = step / steps
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        bi = torch.randint(0, N, (bs,), generator=g, device=device)
        pred = P(Htr[bi])
        loss = F.mse_loss(pred, Ttr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 400 == 0 or step == 1:
            log("  [ss-scratch seed %d] step %d/%d mse %.7f elapsed %.1fs" % (seed, step, steps, float(np.mean(losses[-50:])), time.time() - t0))

    @torch.no_grad()
    def stats(Hv, Tv):
        pred = P(Hv.to(device)).float()
        tgt = Tv.to(device).float()
        return {"mse": F.mse_loss(pred, tgt).item(),
                "cos": F.cosine_similarity(pred, tgt, dim=-1).mean().item(),
                "norm_ratio": (pred.norm(dim=-1).mean() / tgt.norm(dim=-1).mean()).item(),
                "n_pairs": int(Hv.shape[0])}

    P.eval()
    st = {"train": stats(Htr, Ttr), "val": stats(Hva, Tva), "train_seconds": time.time() - t0,
          "final_mse": float(np.mean(losses[-50:])), "steps": steps, "bs": bs, "lr": lr}
    return P, st


def ss_ckpt(variant, seed):
    return HERE / ("qwen_latent_v3_ss_%s_s%d.pt" % (variant, int(seed)))


def run_eval_only(args, tok, selected, device, log, cfg, out_path):
    out = {"config": cfg, "method": "ss_eval_only", "variant": args.variant, "selection": args._sel_meta,
           "ref": REF, "seeds": {}, "agg": {}}
    for seed in parse_int_list(args.seeds):
        m, tok2, W, Wf, runner = load_env(args, device, log)
        P = Proj(896, args.hidden).to(device)
        p = ss_ckpt(args.variant, seed)
        P.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True), strict=True)
        P.eval()
        per_row, ev = eval_on(runner, P, selected, args.max_new)
        out["seeds"][str(seed)] = {"eval": ev, "per_row": per_row, "ckpt": str(p), "ckpt_sha256": sha_or_none(p)}
        log("[ss eval_only %s seed %d] %d/%d = %.3f in %.1fs" % (args.variant, seed, ev["correct"], ev["n"], ev["acc"], ev["eval_seconds"]))
        save_json(out, out_path)
        free_cuda(m, runner, P, tok2)
    corr = [out["seeds"][str(s)]["eval"]["correct"] for s in parse_int_list(args.seeds)]
    out["agg"] = {"correct_list": corr, "mean_correct": float(np.mean(corr)), "n": args.n}
    out["agg"].update(verdict_t30(out["agg"]["mean_correct"]) if args.n == 30 else verdict_t120(out["agg"]["mean_correct"]))
    return out


def main():
    ap = argparse.ArgumentParser(description="Round-25 B2: scheduled-sampling P (SS-P), 3 seeds")
    ap = add_base_args(ap)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="ft,scratch")
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--ft_steps", type=int, default=800)
    ap.add_argument("--ft_lr", type=float, default=5e-4)
    ap.add_argument("--scratch_steps", type=int, default=2500)
    ap.add_argument("--scratch_lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--init_prefix", default="arch_test/qwen_latent_proj_s")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--variant", default="ft", choices=["ft", "scratch"])
    ap.add_argument("--max_len", type=int, default=64)
    args = ap.parse_args()
    normalize_args(args)
    out_path = Path(args.out) if args.out else (HERE / ("qwen_latent_v3_ss_%d.json" % args.n))
    out_path, tee = start_logging(out_path)
    log = lambda msg: print(msg, flush=True)
    device = resolve_device(args.device)
    t_start = time.time()
    alphas = parse_float_list(args.alphas)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    log("=== qwen_latent_v3_ss | n=%d | seeds=%s | variants=%s | alphas=%s | device=%s | %s ===" %
        (args.n, args.seeds, variants, alphas, device, time.strftime("%Y-%m-%d %H:%M:%S")))
    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    selected, sel_meta = get_selected(tok0, args, args.n, log)
    args._sel_meta = sel_meta
    cfg = base_cfg(args, "ss", device)
    cfg.update({"seeds": parse_int_list(args.seeds), "variants": variants, "rows": args.rows, "alphas": alphas,
                "ft_steps": args.ft_steps, "ft_lr": args.ft_lr, "scratch_steps": args.scratch_steps,
                "scratch_lr": args.scratch_lr, "bs": args.bs, "init_prefix": args.init_prefix,
                "eval_only": bool(args.eval_only), "variant": args.variant})
    if args.eval_only:
        out = run_eval_only(args, tok0, selected, device, log, cfg, out_path)
        out["total_seconds"] = time.time() - t_start
        save_json(out, out_path)
        log("[done eval_only] %s -> %s" % (out["agg"], out_path))
        return

    m, tok, W, Wf, runner = load_env(args, device, log)
    d = int(W.shape[1])
    train_rows = build_train_rows(tok, str(args.data), max_len=args.max_len)
    row_to_idx = {id(r): i for i, r in enumerate(train_rows)}
    n_rows = len(train_rows)
    t0 = time.time()
    H_teach, T_teach, row_ids_teach = extract_pairs(m, W, train_rows, device)
    log("[teacher] H %s T %s in %.1fs" % (tuple(H_teach.shape), tuple(T_teach.shape), time.time() - t0))
    out = {"config": cfg, "selection": sel_meta, "ref": REF,
           "teacher_pairs": {"n_pairs": int(H_teach.shape[0]), "n_train_rows": n_rows}, "seeds": {}, "agg": {}}
    save_json(out, out_path)

    for seed in parse_int_list(args.seeds):
        log("\n=== SS-P seed %d ===" % seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        P0 = load_p(seed, device, args.init_prefix)
        P0.eval()
        # rollout rows (same rule as DAgger)
        rng2 = random.Random(seed + 5)
        cand = [r for r in train_rows if 10 <= len(r["t_ids"]) <= 28]
        rng2.shuffle(cand)
        rollout_rows = cand[:min(args.rows, len(cand))]
        rollout_idx = [row_to_idx[id(r)] for r in rollout_rows]
        log("[seed %d] SS rollout rows=%d; collecting mixed-alpha pairs ..." % (seed, len(rollout_rows)))
        t1 = time.time()
        alpha_rng = random.Random(seed + 9001)
        H_ss, T_ss, rid_ss, alpha_counts = collect_ss(m, W, P0, rollout_rows, alphas, alpha_rng, rollout_idx, device,
                                                      log_every=50, log=log)
        log("[seed %d] SS pairs %s in %.1fs; alpha_counts=%s" % (seed, tuple(H_ss.shape), time.time() - t1, alpha_counts))
        rec = {"seed": seed, "rollout_rows": len(rollout_rows), "alpha_counts": alpha_counts,
               "collect_seconds": time.time() - t1, "variants": {}}
        out["seeds"][str(seed)] = rec
        save_json(out, out_path)

        # per-seed teacher split (for SS-ft and for validation)
        rng_np = np.random.default_rng(seed)
        perm = rng_np.permutation(n_rows)
        n_val = max(1, int(0.1 * n_rows))
        val_rows = set(perm[:n_val].tolist())
        mask_val_t = torch.tensor([int(r) in val_rows for r in row_ids_teach.tolist()], dtype=torch.bool)
        Htr_t, Ttr_t = H_teach[~mask_val_t].to(device), T_teach[~mask_val_t].to(device)
        Hva_t, Tva_t = H_teach[mask_val_t].to(device), T_teach[mask_val_t].to(device)

        if "ft" in variants:
            P = load_p(seed, device, args.init_prefix)
            t2 = time.time()
            tr = train_mixed(P, Htr_t, Ttr_t, H_ss.to(device), T_ss.to(device), steps=args.ft_steps, bs=args.bs,
                             lr=args.ft_lr, seed=seed + 1, device=device, log=log)
            P.eval()
            with torch.no_grad():
                pred = P(Hva_t).float()
                val_stats = {"mse": F.mse_loss(pred, Tva_t).item(), "cos": F.cosine_similarity(pred, Tva_t, dim=-1).mean().item()}
            per_row, ev = eval_on(runner, P, selected, args.max_new)
            p_ck = ss_ckpt("ft", seed)
            tmp = str(p_ck) + ".tmp"
            torch.save({k: v.detach().cpu() for k, v in P.state_dict().items()}, tmp)
            os.replace(tmp, str(p_ck))
            rec["variants"]["ft"] = {"eval": ev, "per_row": per_row, "train": tr, "val_teacher": val_stats,
                                     "train_seconds_total": time.time() - t2, "ckpt": str(p_ck), "ckpt_sha256": sha_or_none(p_ck)}
            log("[seed %d] SS-ft: %d/%d = %.3f val_mse %.3e cos %.5f (%.1fs)" %
                (seed, ev["correct"], ev["n"], ev["acc"], val_stats["mse"], val_stats["cos"], time.time() - t2))
            out["seeds"][str(seed)] = rec
            save_json(out, out_path)
            free_cuda(P)

        if "scratch" in variants:
            H_all = torch.cat([H_teach, H_ss], 0)
            T_all = torch.cat([T_teach, T_ss], 0)
            rid_all = torch.cat([row_ids_teach, rid_ss], 0)
            t2 = time.time()
            P, st = train_scratch(H_all, T_all, rid_all, n_rows, d, args.hidden, args.scratch_steps, args.bs,
                                  args.scratch_lr, seed, device, log=log)
            # teacher-val pairs only, for comparability with P's val
            mask_tv = torch.tensor([int(r) in val_rows for r in row_ids_teach.tolist()], dtype=torch.bool)
            Hva2, Tva2 = H_teach[mask_tv].to(device), T_teach[mask_tv].to(device)
            with torch.no_grad():
                pred = P(Hva2).float()
                val_stats = {"mse": F.mse_loss(pred, Tva2).item(), "cos": F.cosine_similarity(pred, Tva2, dim=-1).mean().item()}
            per_row, ev = eval_on(runner, P, selected, args.max_new)
            p_ck = ss_ckpt("scratch", seed)
            tmp = str(p_ck) + ".tmp"
            torch.save({k: v.detach().cpu() for k, v in P.state_dict().items()}, tmp)
            os.replace(tmp, str(p_ck))
            rec["variants"]["scratch"] = {"eval": ev, "per_row": per_row, "train": st, "val_teacher": val_stats,
                                          "train_seconds_total": time.time() - t2, "ckpt": str(p_ck), "ckpt_sha256": sha_or_none(p_ck)}
            log("[seed %d] SS-scratch: %d/%d = %.3f val_mse %.3e cos %.5f (%.1fs)" %
                (seed, ev["correct"], ev["n"], ev["acc"], val_stats["mse"], val_stats["cos"], time.time() - t2))
            out["seeds"][str(seed)] = rec
            save_json(out, out_path)
            free_cuda(P)
        free_cuda(P0)

    seeds = parse_int_list(args.seeds)
    agg = {}
    for v in variants:
        cl = [out["seeds"][str(s)]["variants"][v]["eval"]["correct"] for s in seeds]
        rec_v = {"correct_list": cl, "mean_correct": float(np.mean(cl))}
        if args.n == 30:
            rec_v.update(verdict_t30(rec_v["mean_correct"]))
        else:
            rec_v.update(verdict_t120(rec_v["mean_correct"]))
        agg[v] = rec_v
    out["agg"] = agg
    out["total_seconds"] = time.time() - t_start
    out["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, out_path)
    log("[done] SS-P n=%d agg=%s total=%.1fs -> %s" % (args.n, {k: (v["correct_list"], round(v["mean_correct"], 3)) for k, v in agg.items()}, out["total_seconds"], out_path))
    free_cuda(m, runner)


if __name__ == "__main__":
    main()

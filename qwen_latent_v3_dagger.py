"""Round-25 B3a: DAgger / on-policy projection refinement, 3 seeds (2 rounds each).

Same recipe as qwen_latent_dagger.py (seed0: 17 -> 17 -> 16), now with:
  - init P = qwen_latent_proj_s{seed}.pt (old qwen_latent_proj.pt == P_s0 numerically)
  - eval always T30 (n=30, 10-40, eval_seed=0), independent of training seed
  - rollout rows: 400 train rows with 10 <= len(t_ids) <= 28, shuffled by random.Random(seed+5)
  - teacher pairs: extract_pairs once (19430); per-seed 90/10 row split (np.random.default_rng(seed))
  - each round: collect on-policy (P(h) feedback, no grad) -> train_mixed (512 teacher + 512 on-policy,
    800 steps, bs 1024, lr 5e-4 cosine, wd 1e-4, generator seed+round) -> eval T30 + teacher-val MSE/cos
  - saves best/final P per seed; --eval_only --n 120 [--which best|final] for T120 if T30 passes.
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
                                parse_int_list, sha_or_none, save_json, REF, resolve_device)


@torch.no_grad()
def collect_dagger(m, W, P, rows, device, log_every=100, log=print):
    H, T = [], []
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
            if j < Lt - 2:
                e = P(h.float().reshape(1, -1)).view(1, 1, -1).to(torch.bfloat16)
                out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
                h = out.hidden_states[-1][0, -1]
        if (ri + 1) % log_every == 0:
            log("  dagger collect %d/%d rows, pairs=%d" % (ri + 1, len(rows), len(H)))
    return torch.stack(H, 0), torch.stack(T, 0)


def train_mixed(P, H_teacher, T_teacher, H_on, T_on, steps=800, bs=1024, lr=5e-4, seed=0, device="cpu", log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    opt = torch.optim.AdamW(P.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator(device=device)
    g.manual_seed(seed + 13)
    n_t = int(H_teacher.shape[0])
    n_o = int(H_on.shape[0])
    t0 = time.time()
    losses = []
    for step in range(1, steps + 1):
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        half = bs // 2
        bi_t = torch.randint(0, n_t, (half,), generator=g, device=device)
        bi_o = torch.randint(0, n_o, (half,), generator=g, device=device)
        pred_t = P(H_teacher[bi_t])
        pred_o = P(H_on[bi_o])
        loss = 0.5 * F.mse_loss(pred_t, T_teacher[bi_t]) + 0.5 * F.mse_loss(pred_o, T_on[bi_o])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 200 == 0 or step == 1:
            log("  [P mix seed %d] step %d/%d mse %.7f elapsed %.1fs" % (seed, step, steps, float(np.mean(losses[-50:])), time.time() - t0))
    return {"train_seconds": time.time() - t0, "final_mse": float(np.mean(losses[-50:])), "steps": steps, "bs": bs, "lr": lr}


def ckpt_paths(seed, which):
    return HERE / ("qwen_latent_v3_dagger_s%d_%s.pt" % (int(seed), which))


def save_p(P, seed, which):
    p = ckpt_paths(seed, which)
    tmp = str(p) + ".tmp"
    torch.save({k: v.detach().cpu() for k, v in P.state_dict().items()}, tmp)
    os.replace(tmp, str(p))
    return str(p)


def run_eval_only(args, tok, selected, device, log, cfg, out_path):
    out = {"config": cfg, "method": "dagger_eval_only", "which": args.which, "selection": args._sel_meta,
           "ref": REF, "seeds": {}, "agg": {}}
    for seed in parse_int_list(args.seeds):
        m, tok2, W, Wf, runner = load_env(args, device, log)
        P = Proj(896, args.hidden).to(device)
        p = ckpt_paths(seed, args.which)
        P.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True), strict=True)
        P.eval()
        per_row, ev = eval_on(runner, P, selected, args.max_new)
        out["seeds"][str(seed)] = {"eval": ev, "per_row": per_row, "ckpt": str(p), "ckpt_sha256": sha_or_none(p)}
        log("[dagger eval_only seed %d] %d/%d = %.3f in %.1fs" % (seed, ev["correct"], ev["n"], ev["acc"], ev["eval_seconds"]))
        save_json(out, out_path)
        free_cuda(m, runner, P, tok2)
    corr = [out["seeds"][str(s)]["eval"]["correct"] for s in parse_int_list(args.seeds)]
    out["agg"] = {"correct_list": corr, "mean_correct": float(np.mean(corr)), "n": args.n}
    out["agg"].update(verdict_t30(out["agg"]["mean_correct"]) if args.n == 30 else verdict_t120(out["agg"]["mean_correct"]))
    return out


def main():
    ap = argparse.ArgumentParser(description="Round-25 B3a: DAgger 3 seeds (2 rounds)")
    ap = add_base_args(ap)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--init_prefix", default="arch_test/qwen_latent_proj_s")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--which", default="best", choices=["best", "final"])
    ap.add_argument("--max_len", type=int, default=64)
    args = ap.parse_args()
    normalize_args(args)
    out_path = Path(args.out) if args.out else (HERE / ("qwen_latent_v3_dagger_%d.json" % args.n))
    out_path, tee = start_logging(out_path)
    log = lambda msg: print(msg, flush=True)
    device = resolve_device(args.device)
    t_start = time.time()
    log("=== qwen_latent_v3_dagger | n=%d | seeds=%s | device=%s | %s ===" % (args.n, args.seeds, device, time.strftime("%Y-%m-%d %H:%M:%S")))
    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    selected, sel_meta = get_selected(tok0, args, args.n, log)
    args._sel_meta = sel_meta
    cfg = base_cfg(args, "dagger", device)
    cfg.update({"seeds": parse_int_list(args.seeds), "rounds": args.rounds, "rows": args.rows, "steps": args.steps,
                "lr": args.lr, "init_prefix": args.init_prefix, "eval_only": bool(args.eval_only), "which": args.which})
    if args.eval_only:
        out = run_eval_only(args, tok0, selected, device, log, cfg, out_path)
        out["total_seconds"] = time.time() - t_start
        save_json(out, out_path)
        log("[done eval_only] %s -> %s" % (out["agg"], out_path))
        return

    # teacher pairs + env loaded once (LoRA stays frozen; only P is trained)
    m, tok, W, Wf, runner = load_env(args, device, log)
    train_rows = build_train_rows(tok, str(args.data), max_len=args.max_len)
    t0 = time.time()
    H_all, T_all, row_ids = extract_pairs(m, W, train_rows, device)
    log("[teacher] H %s T %s in %.1fs" % (tuple(H_all.shape), tuple(T_all.shape), time.time() - t0))
    n_rows = len(train_rows)
    out = {"config": cfg, "selection": sel_meta, "ref": REF, "teacher_pairs": {"n_pairs": int(H_all.shape[0]), "n_train_rows": n_rows},
           "seeds": {}, "agg": {}}
    save_json(out, out_path)
    for seed in parse_int_list(args.seeds):
        log("\n=== DAgger seed %d ===" % seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        P = load_p(seed, device, args.init_prefix)
        P.eval()
        rec = {"seed": seed, "rounds": [], "rollout_rows": None}
        # row split (same as qwen_latent_proj_seeds.py / qwen_latent_dagger.py)
        rng_np = np.random.default_rng(seed)
        perm = rng_np.permutation(n_rows)
        n_val = max(1, int(0.1 * n_rows))
        val_rows = set(perm[:n_val].tolist())
        mask_val = torch.tensor([int(r) in val_rows for r in row_ids.tolist()], dtype=torch.bool)
        Htr, Ttr = H_all[~mask_val].to(device), T_all[~mask_val].to(device)
        Hva, Tva = H_all[mask_val].to(device), T_all[mask_val].to(device)
        # rollout rows: same rule as old qwen_latent_dagger.py
        rng2 = random.Random(seed + 5)
        cand = [r for r in train_rows if 10 <= len(r["t_ids"]) <= 28]
        rng2.shuffle(cand)
        rollout_rows = cand[:min(args.rows, len(cand))]
        rec["rollout_rows"] = {"n": len(rollout_rows), "len_quantiles": np.quantile([len(r["t_ids"]) for r in rollout_rows], [0.1, 0.5, 0.9]).round(1).tolist()}
        log("[seed %d] rollout rows %d (target len quantiles %s); teacher train/val pairs %d/%d" %
            (seed, len(rollout_rows), rec["rollout_rows"]["len_quantiles"], int(Htr.shape[0]), int(Hva.shape[0])))

        def do_eval(rd):
            P.eval()
            per_row, ev = eval_on(runner, P, selected, args.max_new)
            with torch.no_grad():
                pred = P(Hva).float()
                val_stats = {"mse": F.mse_loss(pred, Tva).item(),
                             "cos": F.cosine_similarity(pred, Tva, dim=-1).mean().item(),
                             "n_pairs": int(Hva.shape[0])}
            return per_row, ev, val_stats

        # round 0
        per_row, ev, val_stats = do_eval(0)
        rec["rounds"].append({"round": 0, "eval": ev, "val_teacher": val_stats, "per_row": per_row})
        rec["best_correct"] = ev["correct"]
        rec["best_round"] = 0
        rec["ckpts"] = {"best_pt": save_p(P, seed, "best")}
        log("[seed %d] ROUND0 eval %d/%d = %.3f val_mse %.3e cos %.5f (%.1fs)" %
            (seed, ev["correct"], ev["n"], ev["acc"], val_stats["mse"], val_stats["cos"], ev["eval_seconds"]))
        out["seeds"][str(seed)] = rec
        save_json(out, out_path)

        for rd in range(1, args.rounds + 1):
            log("=== seed %d DAgger round %d/%d ===" % (seed, rd, args.rounds))
            t2 = time.time()
            H_on, T_on = collect_dagger(m, W, P, rollout_rows, device, log_every=100, log=log)
            log("  on-policy pairs %s in %.1fs" % (tuple(H_on.shape), time.time() - t2))
            tr = train_mixed(P, Htr, Ttr, H_on.to(device), T_on.to(device), steps=args.steps, bs=1024, lr=args.lr,
                             seed=seed + rd, device=device, log=log)
            P.eval()
            per_row, ev, val_stats = do_eval(rd)
            rec["rounds"].append({"round": rd, "eval": ev, "val_teacher": val_stats, "train": tr,
                                  "on_policy_pairs": int(H_on.shape[0]), "per_row": per_row})
            log("[seed %d] ROUND%d eval %d/%d = %.3f val_mse %.3e cos %.5f (%.1fs)" %
                (seed, rd, ev["correct"], ev["n"], ev["acc"], val_stats["mse"], val_stats["cos"], ev["eval_seconds"]))
            if ev["correct"] >= rec["best_correct"]:
                rec["best_correct"] = ev["correct"]
                rec["best_round"] = rd
                rec["ckpts"]["best_pt"] = save_p(P, seed, "best")
                log("[seed %d] new best %d at round %d -> saved" % (seed, ev["correct"], rd))
            rec["ckpts"]["final_pt"] = save_p(P, seed, "final")
            out["seeds"][str(seed)] = rec
            save_json(out, out_path)
        rec["final"] = rec["rounds"][-1]["eval"]
        rec["ckpt_shas"] = {"best_pt": sha_or_none(rec["ckpts"]["best_pt"]), "final_pt": sha_or_none(rec["ckpts"].get("final_pt"))}
        out["seeds"][str(seed)] = rec
        save_json(out, out_path)
        free_cuda(P)

    seeds = parse_int_list(args.seeds)
    rounds = args.rounds
    per_round = {}
    for rd in range(0, rounds + 1):
        cl = [out["seeds"][str(s)]["rounds"][rd]["eval"]["correct"] for s in seeds]
        per_round["round%d" % rd] = {"correct_list": cl, "mean_correct": float(np.mean(cl))}
    final_list = per_round["round%d" % rounds]["correct_list"]
    best_list = [out["seeds"][str(s)]["best_correct"] for s in seeds]
    out["agg"] = {"per_round": per_round, "final_correct_list": final_list, "mean_final": float(np.mean(final_list)),
                  "best_correct_list": best_list, "mean_best": float(np.mean(best_list))}
    if args.n == 30:
        out["agg"].update(verdict_t30(out["agg"]["mean_final"]))
        out["agg"]["best_mean_gate"] = bool(np.mean(best_list) > 17.0)
    else:
        out["agg"].update(verdict_t120(out["agg"]["mean_final"]))
    out["total_seconds"] = time.time() - t_start
    out["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, out_path)
    log("[done] DAgger n=%d final=%s mean=%.3f best=%s mean=%.3f total=%.1fs -> %s" %
        (args.n, final_list, out["agg"]["mean_final"], best_list, out["agg"]["mean_best"], out["total_seconds"], out_path))
    free_cuda(m, runner)


if __name__ == "__main__":
    main()

"""Round-25 B1/B3b: token-level BPTT for pure-latent P (P-only or P+LoRA), 3 seeds.

B1  : tag=fullbptt_lora, --train_lora, chunk=24, s0_prob=1.0, steps=60, chunks=2, lr=2e-5, lr_lora=2e-5, mse_w=0.5
      (full-chain from prompt; P + all LoRA trainable; init P_s{seed})
B3b : tag=shortbptt, P-only, chunk=8, s0_prob=0.5, steps=24, chunks=2, lr=1e-5, mse_w=0.5
      (old qwen_latent_bptt_smoke3 recipe, now 3 seeds; init P_s{seed})
Eval: T30 (eval_seed=0) via qwen_latent_proj.run_proj after every eval_every steps; main metric = final step.
T120: use --eval_only --n 120 [--which best|final] after a method passes T30 (>17).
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
from qwen_latent_proj import Proj, build_train_rows
from qwen_latent_v3_lib import (HERE, ROOT, add_base_args, normalize_args, start_logging, base_cfg, load_env, load_p,
                                get_selected, eval_on, summarize, verdict_t30, verdict_t120, free_cuda,
                                parse_int_list, sha_or_none, save_json, REF)


def chunk_loss(m, W, P, row, s, S, mse_w, device):
    """Same as qwen_latent_bptt.chunk_loss, with explicit device."""
    p_ids, t_ids = row["p_ids"], row["t_ids"]
    prefix_ids = torch.tensor([p_ids + t_ids[:s]], dtype=torch.long, device=device)
    cache = DynamicCache()
    with torch.no_grad():
        out = m(input_ids=prefix_ids, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][:, -1].detach()
    ce_sum = 0.0
    mse_sum = 0.0
    for k in range(S):
        x = P(h.float()).to(torch.bfloat16).view(1, 1, -1)
        out = m(inputs_embeds=x, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][:, -1]
        logits = out.logits[0, -1].float()
        target = int(t_ids[s + 1 + k])
        ce_sum = ce_sum + F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=device))
        if mse_w > 0:
            tgt_emb = W[int(t_ids[s + k])].float()
            mse_sum = mse_sum + F.mse_loss(x.float().reshape(-1), tgt_emb)
    return ce_sum / S, (mse_sum / max(1, S))


def ckpt_paths(tag, seed, which):
    return HERE / ("qwen_latent_v3_%s_s%d_%s.pt" % (tag, int(seed), which)), HERE / ("qwen_latent_v3_%s_s%d_%s.lora" % (tag, int(seed), which))


def save_ckpt(P, m, tag, seed, which, train_lora):
    p_pt, p_lora = ckpt_paths(tag, seed, which)
    tmp = str(p_pt) + ".tmp"
    torch.save({k: v.detach().cpu() for k, v in P.state_dict().items()}, tmp)
    os.replace(tmp, str(p_pt))
    if train_lora:
        sd = {n: p.detach().cpu() for n, p in m.named_parameters() if ("lora_A" in n or "lora_B" in n)}
        tmp2 = str(p_lora) + ".tmp"
        torch.save(sd, tmp2)
        os.replace(tmp2, str(p_lora))
    return str(p_pt), (str(p_lora) if train_lora else None)


def run_eval_only(args, tok, selected, device, log, cfg, out_path):
    out = {"config": cfg, "method": "bptt_eval_only", "tag": args.tag, "which": args.which,
           "selection": args._sel_meta, "ref": REF, "seeds": {}, "agg": {}}
    for seed in parse_int_list(args.seeds):
        m, tok2, W, Wf, runner = load_env(args, device, log)
        p_pt, p_lora = ckpt_paths(args.tag, seed, args.which)
        P = Proj(896, args.hidden).to(device)
        P.load_state_dict(torch.load(str(p_pt), map_location="cpu", weights_only=True), strict=True)
        P.eval()
        lora_info = None
        if p_lora.exists():
            sd = torch.load(str(p_lora), map_location="cpu", weights_only=True)
            missing, unexpected = m.load_state_dict(sd, strict=False)
            bad = [k for k in sd if k not in m.state_dict()]
            lora_info = {"path": str(p_lora), "n_keys": len(sd), "missing": len(missing), "unexpected": len(unexpected),
                         "bad": bad[:3], "sha256": sha_or_none(p_lora)}
            if bad:
                raise RuntimeError("LoRA keys not in model: %s" % bad[:3])
            m.eval()
        per_row, ev = eval_on(runner, P, selected, args.max_new)
        rec = {"eval": ev, "per_row": per_row, "ckpt_pt": str(p_pt), "ckpt_lora": lora_info,
               "ckpt_pt_sha256": sha_or_none(p_pt)}
        out["seeds"][str(seed)] = rec
        log("[eval_only %s seed %d] %d/%d = %.3f in %.1fs" % (args.tag, seed, ev["correct"], ev["n"], ev["acc"], ev["eval_seconds"]))
        save_json(out, out_path)
        free_cuda(m, runner, P, tok2)
    corr = [out["seeds"][str(s)]["eval"]["correct"] for s in parse_int_list(args.seeds)]
    out["agg"] = {"correct_list": corr, "mean_correct": float(np.mean(corr)), "n": args.n}
    out["agg"].update(verdict_t30(out["agg"]["mean_correct"]) if args.n == 30 else verdict_t120(out["agg"]["mean_correct"]))
    return out


def main():
    ap = argparse.ArgumentParser(description="Round-25 B1/B3b: BPTT for pure-latent P (P-only / P+LoRA), 3 seeds")
    ap = add_base_args(ap)
    ap.add_argument("--tag", default="fullbptt_lora")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--chunks_per_step", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--s0_prob", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr_lora", type=float, default=2e-5)
    ap.add_argument("--mse_w", type=float, default=0.5)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--train_lora", action="store_true")
    ap.add_argument("--init_prefix", default="arch_test/qwen_latent_proj_s")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--which", default="final", choices=["final", "best"])
    ap.add_argument("--max_len", type=int, default=64)
    args = ap.parse_args()
    normalize_args(args)
    default_out = "qwen_latent_v3_%s_%d.json" % (args.tag, args.n)
    out_path = Path(args.out) if args.out else (HERE / default_out)
    out_path, tee = start_logging(out_path)
    log = lambda msg: print(msg, flush=True)
    device = resolve_device_safe(args.device)
    t_start = time.time()
    log("=== qwen_latent_v3_bptt | tag=%s | n=%d | seeds=%s | device=%s | %s ===" %
        (args.tag, args.n, args.seeds, device, time.strftime("%Y-%m-%d %H:%M:%S")))
    log("[config] train_lora=%s chunk=%d s0_prob=%g steps=%d chunks_per_step=%d lr=%g lr_lora=%g mse_w=%g eval_every=%d eval_only=%s" %
        (args.train_lora, args.chunk, args.s0_prob, args.steps, args.chunks_per_step, args.lr, args.lr_lora, args.mse_w, args.eval_every, args.eval_only))

    # tokenizer + selection (needs no GPU)
    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    selected, sel_meta = get_selected(tok0, args, args.n, log)
    args._sel_meta = sel_meta
    cfg = base_cfg(args, "bptt", device)
    cfg.update({"tag": args.tag, "seeds": parse_int_list(args.seeds), "steps": args.steps, "chunks_per_step": args.chunks_per_step,
                "chunk": args.chunk, "s0_prob": args.s0_prob, "lr": args.lr, "lr_lora": args.lr_lora, "mse_w": args.mse_w,
                "eval_every": args.eval_every, "train_lora": bool(args.train_lora), "init_prefix": args.init_prefix,
                "eval_only": bool(args.eval_only), "which": args.which})

    if args.eval_only:
        out = run_eval_only(args, tok0, selected, device, log, cfg, out_path)
        out["total_seconds"] = time.time() - t_start
        save_json(out, out_path)
        log("[done eval_only] %s -> %s" % (out["agg"], out_path))
        return

    out = {"config": cfg, "selection": sel_meta, "ref": REF, "seeds": {}, "agg": {}}
    save_json(out, out_path)

    for seed in parse_int_list(args.seeds):
        log("\n=== %s seed %d ===" % (args.tag, seed))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        m, tok, W, Wf, runner = load_env(args, device, log)
        d = int(W.shape[1])
        P = load_p(seed, device, args.init_prefix)
        P.eval()
        # freeze everything, then unfreeze P (+ LoRA if requested)
        for p in m.parameters():
            p.requires_grad = False
        lora_params = []
        if args.train_lora:
            for n, p in m.named_parameters():
                if "lora_A" in n or "lora_B" in n:
                    p.requires_grad = True
                    lora_params.append(p)
        for p in P.parameters():
            p.requires_grad = True
        trainable = [p for p in P.parameters()] + lora_params
        log("[seed %d] trainable: P=%d params, LoRA=%d tensors (%d params)" %
            (seed, sum(p.numel() for p in P.parameters()), len(lora_params), sum(p.numel() for p in lora_params)))
        groups = [{"params": list(P.parameters()), "lr": args.lr, "base_lr": args.lr}]
        if lora_params:
            groups.append({"params": lora_params, "lr": args.lr_lora, "base_lr": args.lr_lora})
        opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)

        # step-0 eval (= init P_s{seed} + SFT adapter)
        P.eval()
        per0, ev0 = eval_on(runner, P, selected, args.max_new)
        log("[%s seed %d] EVAL step 0: %d/%d = %.3f in %.1fs" % (args.tag, seed, ev0["correct"], ev0["n"], ev0["acc"], ev0["eval_seconds"]))
        rec = {"seed": seed, "rounds": [{"step": 0, "eval": ev0, "per_row": per0}],
               "best_correct": ev0["correct"], "best_step": 0, "n_nonfinite_steps": 0,
               "train": {"elapsed_seconds": 0.0, "steps_done": 0, "ce_mean_last": None, "mse_mean_last": None,
                         "grad_norm_mean": None, "grad_norm_max": None, "chunks_done": 0, "n_nonfinite_steps": 0}}
        out["seeds"][str(seed)] = rec
        # save step-0 as best (copy of init P; LoRA = initial adapter)
        best_pt, best_lora = save_ckpt(P, m, args.tag, seed, "best", args.train_lora)
        rec["ckpts"] = {"best_pt": best_pt, "best_lora": best_lora}
        save_json(out, out_path)

        train_rows = build_train_rows(tok, str(args.data), max_len=args.max_len)
        log("[seed %d] train rows=%d; training ..." % (seed, len(train_rows)))
        rng = np.random.default_rng(seed + 77)
        t0 = time.time()
        ces, mses, gns = [], [], []
        P.train()
        for step in range(1, args.steps + 1):
            factor = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps))
            for grp in opt.param_groups:
                grp["lr"] = grp["base_lr"] * factor
            opt.zero_grad(set_to_none=True)
            step_ces, step_mses = [], []
            bad = False
            for _ in range(args.chunks_per_step):
                row = train_rows[int(rng.integers(0, len(train_rows)))]
                Lt = len(row["t_ids"])
                max_s = max(0, Lt - 1 - args.chunk)
                if rng.random() < args.s0_prob:
                    s = 0
                else:
                    s = int(rng.integers(0, max_s + 1)) if max_s > 0 else 0
                S = min(args.chunk, Lt - 1 - s)
                if S <= 0:
                    continue
                ce, mse = chunk_loss(m, W, P, row, s, S, args.mse_w, device)
                loss = ce + args.mse_w * mse
                if not bool(torch.isfinite(loss).item()):
                    bad = True
                    log("[%s seed %d] step %d NONFINITE loss; skip optimizer step" % (args.tag, seed, step))
                    break
                loss.backward()
                step_ces.append(float(ce.detach().cpu()))
                step_mses.append(float(mse.detach().cpu()))
            if bad:
                rec["n_nonfinite_steps"] += 1
                opt.zero_grad(set_to_none=True)
                P.zero_grad(set_to_none=True)
                continue
            gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            if not math.isfinite(gn):
                rec["n_nonfinite_steps"] += 1
                log("[%s seed %d] step %d NONFINITE grad norm; skip optimizer step" % (args.tag, seed, step))
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            ces.extend(step_ces)
            mses.extend(step_mses)
            gns.append(gn)
            if step % 10 == 0 or step == 1:
                log("[%s seed %d] step %d/%d ce %.5f mse %.7f grad %.3f elapsed %.1fs" %
                    (args.tag, seed, step, args.steps, float(np.mean(step_ces)), float(np.mean(step_mses)), gn, time.time() - t0))
            if step % args.eval_every == 0 or step == args.steps:
                P.eval()
                per, ev = eval_on(runner, P, selected, args.max_new)
                log("[%s seed %d] EVAL step %d: %d/%d = %.3f in %.1fs (elapsed %.1fs)" %
                    (args.tag, seed, step, ev["correct"], ev["n"], ev["acc"], ev["eval_seconds"], time.time() - t0))
                rec["rounds"].append({"step": step, "eval": ev, "per_row": per})
                if ev["correct"] > rec["best_correct"]:
                    rec["best_correct"] = ev["correct"]
                    rec["best_step"] = step
                    best_pt, best_lora = save_ckpt(P, m, args.tag, seed, "best", args.train_lora)
                    rec["ckpts"]["best_pt"] = best_pt
                    rec["ckpts"]["best_lora"] = best_lora
                    log("[%s seed %d] new best %d/%d at step %d -> saved" % (args.tag, seed, ev["correct"], ev["n"], step))
                P.train()
                rec["train"] = {"elapsed_seconds": time.time() - t0, "steps_done": step,
                                "ce_mean_last": float(np.mean(ces[-50:])) if ces else None,
                                "mse_mean_last": float(np.mean(mses[-50:])) if mses else None,
                                "grad_norm_mean": float(np.mean(gns)) if gns else None,
                                "grad_norm_max": float(np.max(gns)) if gns else None,
                                "chunks_done": len(ces), "n_nonfinite_steps": rec["n_nonfinite_steps"]}
                save_json(out, out_path)
        # final checkpoint + final eval
        P.eval()
        final_pt, final_lora = save_ckpt(P, m, args.tag, seed, "final", args.train_lora)
        rec["ckpts"]["final_pt"] = final_pt
        rec["ckpts"]["final_lora"] = final_lora
        rec["ckpt_shas"] = {"best_pt": sha_or_none(best_pt), "final_pt": sha_or_none(final_pt),
                            "best_lora": sha_or_none(best_lora), "final_lora": sha_or_none(final_lora)}
        last_round = rec["rounds"][-1]
        if last_round["step"] != args.steps:
            per, ev = eval_on(runner, P, selected, args.max_new)
            rec["rounds"].append({"step": args.steps, "eval": ev, "per_row": per})
            last_round = rec["rounds"][-1]
        rec["final"] = last_round["eval"]
        rec["train"]["elapsed_seconds"] = time.time() - t0
        log("[%s seed %d] FINAL step %d: %d/%d; best %d@step%d; train %.1fs" %
            (args.tag, seed, last_round["step"], rec["final"]["correct"], rec["final"]["n"], rec["best_correct"], rec["best_step"], time.time() - t0))
        out["seeds"][str(seed)] = rec
        save_json(out, out_path)
        free_cuda(m, runner, P, tok)

    seeds = parse_int_list(args.seeds)
    final_list = [out["seeds"][str(s)]["final"]["correct"] for s in seeds]
    best_list = [out["seeds"][str(s)]["best_correct"] for s in seeds]
    out["agg"] = {"final_correct_list": final_list, "mean_final": float(np.mean(final_list)),
                  "best_correct_list": best_list, "mean_best": float(np.mean(best_list))}
    if args.n == 30:
        out["agg"].update(verdict_t30(out["agg"]["mean_final"]))
        out["agg"]["best_mean_gate"] = bool(np.mean(best_list) > 17.0)
    else:
        out["agg"].update(verdict_t120(out["agg"]["mean_final"]))
    out["total_seconds"] = time.time() - t_start
    out["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, out_path)
    log("[done] tag=%s n=%d final=%s mean=%.3f best=%s mean=%.3f total=%.1fs -> %s" %
        (args.tag, args.n, final_list, out["agg"]["mean_final"], best_list, out["agg"]["mean_best"], out["total_seconds"], out_path))


def resolve_device_safe(name):
    from qwen_latent_v2 import resolve_device
    return resolve_device(name)


if __name__ == "__main__":
    main()

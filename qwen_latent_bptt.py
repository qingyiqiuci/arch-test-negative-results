"""Experiment #3 Qwen follow-up: token-level truncated BPTT for projector P.

Why: one-step teacher distillation P gave 17/30 (raw 0/30, token 25/30), and
embedding-MSE DAgger did not improve accuracy (17->17->16). Here we optimize
next-token CE THROUGH the frozen Qwen model for short latent-feedback chunks:

  prefix = prompt + gold tokens[:s]  (teacher-forced, no grad; KV cache built)
  h = last hidden of prefix          (predicts token s)
  for k=0..S-1:
      x_k = P(h)                      (next input vector; no token lookup)
      h, logits = Qwen(cache, x_k)    (1 new token; grad through Qwen to P)
      loss += CE(logits, token[s+1+k])
      aux += MSE(x_k, embed(token[s+k]))  (optional smaller regularizer)
  truncated BPTT over S steps; only P is trained; Qwen+LoRA frozen.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import Proj, build_train_rows, run_proj, DEV


@torch.no_grad()
def eval_quick(runner, P, selected, max_new):
    rows = run_proj(runner, P, selected, max_new)
    return {"correct": int(sum(r["ok"] for r in rows)), "n": len(rows),
            "accuracy": float(np.mean([r["ok"] for r in rows]))}, rows


def chunk_loss(m, W, P, row, s, S, mse_w):
    p_ids, t_ids = row["p_ids"], row["t_ids"]
    prefix_ids = torch.tensor([p_ids + t_ids[:s]], dtype=torch.long, device=DEV)
    cache = DynamicCache()
    with torch.no_grad():
        out = m(input_ids=prefix_ids, use_cache=True, cache=cache,
                output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][:, -1].detach()
    ce_sum = 0.0; mse_sum = 0.0
    for k in range(S):
        x = P(h.float()).to(torch.bfloat16).view(1, 1, -1)
        out = m(inputs_embeds=x, use_cache=True, cache=cache,
                output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][:, -1]
        logits = out.logits[0, -1].float()
        target = int(t_ids[s + 1 + k])
        ce_sum = ce_sum + F.cross_entropy(logits.unsqueeze(0), torch.tensor([target], device=DEV))
        if mse_w > 0:
            tgt_emb = W[int(t_ids[s + k])].float()
            mse_sum = mse_sum + F.mse_loss(x.float().reshape(-1), tgt_emb)
    return ce_sum / S, (mse_sum / max(1, S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proj_in", default="arch_test/qwen_latent_proj.pt")
    ap.add_argument("--out_json", default="arch_test/qwen_latent_bptt.json")
    ap.add_argument("--out_pt", default="arch_test/qwen_latent_bptt.pt")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--chunks_per_step", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--s0_prob", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--train_lora", action="store_true")
    ap.add_argument("--lr_lora", type=float, default=5e-5)
    ap.add_argument("--mse_w", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--hidden", type=int, default=512)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows_all, selected, sel_meta = LF.select_rows(tok, args.data, args.report, args.n, 10, 40, args.seed)
    train_rows = build_train_rows(tok, args.data, max_len=64)
    print(f"test selected {len(selected)}; train rows {len(train_rows)}", flush=True)
    import types
    m = L.load_model(types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0), DEV,
                     lora=True, adapter_path=args.adapter_path)
    m.eval(); m.config.use_cache = True
    for p in m.parameters():
        p.requires_grad = False
    if args.train_lora:
        lora_params = []
        for n, p in m.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.requires_grad = True
                lora_params.append(p)
        print(f"train_lora ON: {len(lora_params)} LoRA tensors unfrozen", flush=True)
    else:
        lora_params = []
    W = m.model.embed_tokens.weight.detach()
    Wf = W.float(); emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    d = int(W.shape[1])
    runner = LF.Runner(m, tok, W, emb_norms, DEV)
    P = Proj(d, args.hidden).to(DEV)
    P.load_state_dict(torch.load(str(ROOT / args.proj_in), map_location="cpu", weights_only=True))
    P.eval()
    for p in P.parameters():
        p.requires_grad = True
    groups = [{"params": list(P.parameters()), "lr": args.lr, "base_lr": args.lr}]
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lr_lora, "base_lr": args.lr_lora})
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed + 77)
    out = {"config": vars(args), "selection": sel_meta, "rounds": [],
           "baseline": {"correct": 17, "n": 30}}
    t0 = time.time()
    # evaluate start
    base, base_rows = eval_quick(runner, P, selected, args.max_new)
    print(f"START eval {base} in {time.time()-t0:.1f}s", flush=True)
    out["rounds"].append({"step": 0, "eval": base, "train_ce": None})
    best = base["correct"]; best_step = 0
    for step in range(1, args.steps + 1):
        factor = (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for grp in opt.param_groups:
            grp["lr"] = grp.get("base_lr", args.lr) * factor
        opt.zero_grad(set_to_none=True)
        ces, mses = [], []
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
            ce, mse = chunk_loss(m, W, P, row, s, S, args.mse_w)
            loss = ce + args.mse_w * mse
            loss.backward()
            ces.append(float(ce.detach().cpu())); mses.append(float(mse.detach().cpu()))
        torch.nn.utils.clip_grad_norm_(P.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == 1:
            print(f"[bptt] step {step}/{args.steps} ce {np.mean(ces):.4f} mse {np.mean(mses):.6f} elapsed {time.time()-t0:.1f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            P.eval()
            t1 = time.time()
            ev, rows = eval_quick(runner, P, selected, args.max_new)
            print(f"EVAL step {step}: {ev} in {time.time()-t1:.1f}s", flush=True)
            out["rounds"].append({"step": step, "eval": ev, "train_ce": float(np.mean(ces)), "train_mse": float(np.mean(mses))})
            if ev["correct"] > best:
                best = ev["correct"]; best_step = step
                torch.save(P.state_dict(), str(ROOT / args.out_pt))
                if lora_params:
                    torch.save({n: p.detach().cpu() for n, p in m.named_parameters() if "lora_A" in n or "lora_B" in n},
                               str(ROOT / args.out_pt) + ".lora")
            json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            P.train()
    out["best_correct"] = best; out["best_step"] = best_step
    # final evaluation + per-row
    P.eval()
    final, rows = eval_quick(runner, P, selected, args.max_new)
    out["final"] = final; out["final_per_row"] = rows
    json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out_json, "final", final, "best", best, "at", best_step, flush=True)


if __name__ == "__main__":
    main()

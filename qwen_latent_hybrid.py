"""Experiment #3b: inference-time hybrid of latent projection P(h) and discrete token embedding.

Pure latent feedback P(h) gets 17/30; token feedback 25/30. Before more expensive
BPTT, test whether the remaining gap is a readout/token-anchor issue by mixing:
  token      : e = W[argmax]                         (token CoT, 25/30)
  proj       : e = P(h)                              (pure latent, 17/30)
  blend(a)   : e = a*W[argmax] + (1-a)*P(h)          a in {0.25,0.5,0.75}
  resid(b)   : e = W[argmax] + b*P(h)                b in {0.25,0.5,1.0}
  soft       : e = softmax(logits/T) @ W             (soft token feedback, 25/30)
All inputs are still continuous vectors fed as inputs_embeds; only inference-time
readout uses the argmax token embedding. Evaluate 30 test rows (same selection).
Toy pilot; not AGI.
"""
import argparse, json, math, os, sys, time, types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import Proj, run_proj, DEV


def backbone_rollout(runner, P, selected_rows, max_new, variant, alpha=0.5):
    m, W, Wf = runner.m, runner.W, runner.Wf
    per_row = []
    for row in selected_rows:
        inp = torch.tensor([row["p_ids"]], dtype=torch.long, device=runner.device)
        cache = DynamicCache()
        out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h_post = out.hidden_states[-1][0, -1]
        logits = out.logits[0, -1].float()
        gen_ids = []
        for t in range(max_new):
            l = logits.reshape(-1).float()
            l_safe = torch.nan_to_num(l, nan=-1e30, posinf=1e30, neginf=-1e30)
            probs = torch.softmax(l_safe, dim=-1)
            nxt = int(probs.argmax().item())
            gen_ids.append(nxt)
            if nxt == L.EOS or t == max_new - 1:
                break
            p_vec = P(h_post.float().reshape(1, -1)).view(-1)          # float [d]
            tok_vec = Wf[nxt]                                          # float [d]
            if variant == "token":
                e = tok_vec
            elif variant == "proj":
                e = p_vec
            elif variant == "blend":
                e = alpha * tok_vec + (1 - alpha) * p_vec
            elif variant == "resid":
                e = tok_vec + alpha * p_vec
            elif variant == "soft":
                e = probs @ Wf
            elif variant in ("blend_wrong", "blend_prev"):
                top2 = int(probs.topk(2).indices[1].item())
                wrong = top2
                if variant == "blend_prev" and len(gen_ids) >= 2:
                    wrong = gen_ids[-2]
                e = alpha * Wf[wrong] + (1 - alpha) * p_vec
            elif variant == "resid_wrong":
                top2 = int(probs.topk(2).indices[1].item())
                e = Wf[top2] + alpha * p_vec
            elif variant == "zeroP":
                # only alpha * token embedding; no P(h) at all (norm/scale control)
                e = alpha * tok_vec
            elif variant == "noiseP":
                # P replaced by matched-norm Gaussian noise; alpha * token + (1-alpha) * noise
                noise = torch.randn_like(p_vec)
                noise = noise / noise.norm().clamp_min(1e-9) * p_vec.norm().clamp_min(1e-9)
                e = alpha * tok_vec + (1 - alpha) * noise
            elif variant == "noise_only":
                noise = torch.randn_like(p_vec)
                e = noise / noise.norm().clamp_min(1e-9) * p_vec.norm().clamp_min(1e-9)
            else:
                raise ValueError(variant)
            e = e.view(1, 1, -1).to(torch.bfloat16)
            out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
            h_post = out.hidden_states[-1][0, -1]
            logits = out.logits[0, -1].float()
        per_row.append(runner._summarize_row(row, {"mode": f"{variant}:{alpha}"}, gen_ids, [], None))
    return per_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--length_min", type=int, default=10)
    ap.add_argument("--length_max", type=int, default=40)
    ap.add_argument("--eval_seed", type=int, default=0)
    ap.add_argument("--variants", default="token:0,proj:0,blend:0.25,blend:0.5,blend:0.75,resid:0.25,resid:0.5,resid:1.0,soft:0")
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proj_path", default="arch_test/qwen_latent_proj.pt")
    ap.add_argument("--out", default="arch_test/qwen_latent_hybrid.json")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows_all, selected, sel_meta = LF.select_rows(tok, args.data, args.report, args.n, args.length_min, args.length_max, args.eval_seed)
    m = L.load_model(types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0), DEV,
                     lora=True, adapter_path=args.adapter_path)
    m.eval(); m.config.use_cache = True
    W = m.model.embed_tokens.weight.detach(); Wf = W.float()
    emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    runner = LF.Runner(m, tok, W, emb_norms, DEV)
    P = Proj(int(W.shape[1]), 512).to(DEV)
    P.load_state_dict(torch.load(str(ROOT / args.proj_path), map_location="cpu", weights_only=True))
    P.eval()
    variants = []
    for s in args.variants.split(","):
        v, a = s.split(":"); variants.append((v, float(a)))
    out = {"config": vars(args), "selection": sel_meta, "variants": {}}
    for variant, alpha in variants:
        t0 = time.time()
        per_row = backbone_rollout(runner, P, selected, args.max_new, variant, alpha)
        acc = float(np.mean([r["ok"] for r in per_row]))
        out["variants"][f"{variant}_{alpha}"] = {"variant": variant, "alpha": alpha, "acc": acc,
                                                "correct": int(sum(r["ok"] for r in per_row)),
                                                "per_row": per_row, "seconds": time.time() - t0}
        print(f"{variant} a={alpha}: {int(sum(r['ok'] for r in per_row))}/{len(per_row)} = {acc:.3f} ({time.time()-t0:.1f}s)", flush=True)
        json.dump(out, open(ROOT / args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

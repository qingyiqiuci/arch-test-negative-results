"""Experiment #3, Qwen follow-up: train a projector P(h) -> input embedding from
teacher-forced MAWPS CoT hidden states, then test recurrent latent feedback.

Key idea (cheap one-step distillation, no BPTT through Qwen):
  Teacher path (gold tokens y0..y_{L-1}):
    h_j = post-norm hidden at position predicting y_j   (j=0..L-2)
  Train P so that P(h_j) ~= embed(y_j).
  Inference (latent feedback):
    prompt -> h_0 -> token argmax, feed P(h_0) as next inputs_embeds -> h_1 ...
    (the next input is a learned projected vector, NOT a token embedding)
This directly targets the zero-shot failure in latent_feedback.json (raw h 0/30).
"""
import argparse, json, math, os, random, sys, time, types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Proj(nn.Module):
    def __init__(self, d, hidden=512):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, h):
        return self.fc2(F.gelu(self.fc1(self.ln(h))))


def build_train_rows(tok, data_path, max_len=64):
    raw = json.load(open(data_path, encoding="utf-8"))["train"]
    rows = []
    kept = 0
    for i, r in enumerate(raw):
        gold = str(r.get("result", "")).strip()
        if not gold or "####" in r["question"]:
            continue
        prompt = "Question: %s\nAnswer:" % r["question"].strip()
        p_ids = tok.encode(prompt, add_special_tokens=False)
        target_text = L.mawps_chain_to_text(r.get("chain", ""), gold)
        t_ids = tok.encode(target_text, add_special_tokens=False) + [L.EOS]
        if len(p_ids) > max_len or len(t_ids) > max_len:
            continue
        rows.append({"index": i, "gold": gold, "question": r["question"].strip(),
                     "p_ids": p_ids, "t_ids": t_ids, "target_text": target_text})
    return rows


@torch.no_grad()
def extract_pairs(m, W, rows, dev, log_every=200):
    H_list, T_list, row_ids = [], [], []
    for ri, row in enumerate(rows):
        p_ids, t_ids = row["p_ids"], row["t_ids"]
        inp = torch.tensor([p_ids + t_ids[:-1]], dtype=torch.long, device=dev)
        out = m(input_ids=inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[-1][0]                 # post norm [Lp+Lt-1,d]
        Lp, Lt = len(p_ids), len(t_ids)
        H = hs[Lp - 1: Lp - 1 + (Lt - 1)].float().cpu()  # [Lt-1,d]
        T = W[t_ids[:Lt - 1]].float().cpu()              # [Lt-1,d] target embed
        H_list.append(H); T_list.append(T)
        row_ids.extend([ri] * (Lt - 1))
        if (ri + 1) % log_every == 0:
            print(f"extract {ri+1}/{len(rows)} rows, pairs={sum(x.shape[0] for x in H_list)}", flush=True)
    H = torch.cat(H_list, 0)
    T = torch.cat(T_list, 0)
    return H, T, torch.tensor(row_ids)


def train_proj(H_tr, T_tr, H_va, T_va, d, hidden, steps=2000, bs=1024, lr=1e-3, seed=0, out_path=""):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    P = Proj(d, hidden).to(DEV)
    opt = torch.optim.AdamW(P.parameters(), lr=lr, weight_decay=1e-4)
    N = H_tr.shape[0]
    g = torch.Generator(device=DEV); g.manual_seed(seed + 7)
    t0 = time.time(); losses = []
    for step in range(1, steps + 1):
        prog = step / steps
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        bi = torch.randint(0, N, (bs,), generator=g, device=DEV)
        h = H_tr[bi]; t = T_tr[bi]
        pred = P(h)
        loss = F.mse_loss(pred, t)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 400 == 0 or step == 1:
            print(f"[proj] step {step}/{steps} mse {np.mean(losses[-50:]):.6f} elapsed {time.time()-t0:.1f}s", flush=True)

    @torch.no_grad()
    def stats(Hv, Tv):
        pred = P(Hv.to(DEV)).float()
        mse = F.mse_loss(pred, Tv).item()
        cos = F.cosine_similarity(pred, Tv, dim=-1).mean().item()
        pn = pred.norm(dim=-1); tn = Tv.norm(dim=-1)
        return {"mse": mse, "cos": cos, "pred_norm_mean": pn.mean().item(), "target_norm_mean": tn.mean().item(),
                "norm_ratio": (pn.mean() / tn.mean()).item(), "n_pairs": int(Hv.shape[0])}
    st = {"train": stats(H_tr, T_tr), "val": stats(H_va, T_va),
          "train_seconds": time.time() - t0, "final_mse": float(np.mean(losses[-50:])), "steps": steps}
    if out_path:
        torch.save(P.state_dict(), out_path)
    return P, st


@torch.no_grad()
def run_proj(runner, P, selected_rows, max_new):
    m, W, Wf = runner.m, runner.W, runner.Wf
    per_row = []
    for row in selected_rows:
        p_ids = row["p_ids"]
        inp = torch.tensor([p_ids], dtype=torch.long, device=runner.device)
        cache = DynamicCache()
        out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h_post = out.hidden_states[-1][0, -1]
        h_pre = runner.cap["pre"][0, -1]
        logits = out.logits[0, -1].float()
        gen_ids = []; steps = []
        for t in range(max_new):
            l = logits.reshape(-1).float()
            n_nonfinite = int((~torch.isfinite(l)).sum().item())
            l_safe = torch.nan_to_num(l, nan=-1e30, posinf=1e30, neginf=-1e30)
            probs = torch.softmax(l_safe, dim=-1)
            top1_t, arg_t = torch.max(probs, dim=-1)
            top1 = float(top1_t.item()); nxt = int(arg_t.item())
            ent = float(-(probs * probs.clamp_min(1e-30).log()).sum().item())
            hnorm = float(h_post.float().norm().item()); prenorm = float(h_pre.float().norm().item())
            w_am = Wf[nxt].reshape(1, -1)
            cos_post = float(F.cosine_similarity(h_post.float().reshape(1, -1), w_am).item())
            cos_pre = float(F.cosine_similarity(h_pre.float().reshape(1, -1), w_am).item())
            rec = {"t": t, "argmax": nxt, "is_eos": nxt == L.EOS, "top1": top1, "entropy": ent,
                   "h_norm": hnorm, "prenorm_norm": prenorm, "argmax_embed_norm": float(Wf[nxt].norm().item()),
                   "cos_postnorm_h_vs_argmax_embed": cos_post, "cos_prenorm_h_vs_argmax_embed": cos_pre,
                   "nonfinite_logits": n_nonfinite,
                   "nonfinite_h": int((not math.isfinite(hnorm)) or (not math.isfinite(prenorm))),
                   "input_norm": None}
            gen_ids.append(nxt); steps.append(rec)
            if nxt == L.EOS or t == max_new - 1:
                break
            # learned projector feedback: P(h_post) becomes the next input vector
            e = P(h_post.float().reshape(1, -1)).view(1, 1, -1).to(torch.bfloat16)
            steps[-1]["input_norm"] = float(e.float().norm().item())
            out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
            h_post = out.hidden_states[-1][0, -1]
            h_pre = runner.cap["pre"][0, -1]
            logits = out.logits[0, -1].float()
        per_row.append(runner._summarize_row(row, {"mode": "learned_proj"}, gen_ids, steps, None))
    return per_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out_json", default="arch_test/qwen_latent_proj.json")
    ap.add_argument("--proj_path", default="arch_test/qwen_latent_proj.pt")
    ap.add_argument("--skip_train", action="store_true", help="load existing projector and only evaluate")
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows_all, selected, sel_meta = LF.select_rows(tok, args.data, args.report, args.n, 10, 40, args.seed)
    train_rows = build_train_rows(tok, args.data, max_len=64)
    print(f"test selected {len(selected)}; train rows {len(train_rows)}", flush=True)
    m_args = types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0)
    m = L.load_model(m_args, DEV, lora=True, adapter_path=args.adapter_path)
    m.eval(); m.config.use_cache = True
    W = m.model.embed_tokens.weight.detach()
    Wf = W.float()
    emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    d = int(W.shape[1])
    runner = LF.Runner(m, tok, W, emb_norms, DEV)
    P_path = str(ROOT / args.proj_path)
    out = {"config": vars(args), "selection": sel_meta,
           "train": {}, "eval": {}, "baseline_reference": {}}
    if not args.skip_train:
        t0 = time.time()
        H, T, row_ids = extract_pairs(m, W, train_rows, DEV)
        print(f"extracted H {tuple(H.shape)}, T {tuple(T.shape)} in {time.time()-t0:.1f}s", flush=True)
        # split by row
        n_rows = len(train_rows); rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n_rows); n_val = max(1, int(0.1 * n_rows)); val_rows = set(perm[:n_val].tolist())
        mask_val = torch.tensor([int(r) in val_rows for r in row_ids.tolist()])
        Htr, Ttr = H[~mask_val].to(DEV), T[~mask_val].to(DEV)
        Hva, Tva = H[mask_val].to(DEV), T[mask_val].to(DEV)
        P, st = train_proj(Htr, Ttr, Hva, Tva, d, args.hidden, args.steps, args.bs, args.lr, args.seed, P_path)
        out["train"] = st
        print("PROJ_STATS", json.dumps(st, ensure_ascii=False), flush=True)
    else:
        P = Proj(d, args.hidden).to(DEV)
        P.load_state_dict(torch.load(P_path, map_location="cpu", weights_only=True))
        print("loaded", P_path, flush=True)
    P.eval()
    t1 = time.time()
    per_row = run_proj(runner, P, selected, args.max_new)
    print(f"proj eval {len(per_row)} rows in {time.time()-t1:.1f}s", flush=True)

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    import collections
    content_ids = [int(t) for r in per_row for t in r["gen_ids"]]
    n_rows = len(per_row)
    n_tok = len(content_ids)
    cnt = collections.Counter(content_ids)
    top_tok = cnt.most_common(1)[0] if cnt else (None, 0)
    eq_rows = sum(1 for r in per_row if r["has_equals"])
    hash_rows = sum(1 for r in per_row if r["has_hash4"])
    parse_lines = sum(r["n_parseable_arith_lines"] for r in per_row)
    summary = {
        "n_rows": n_rows, "correct": int(sum(1 for r in per_row if r["ok"])),
        "accuracy": float(np.mean([r["ok"] for r in per_row])),
        "answered": int(sum(1 for r in per_row if r["answered"])),
        "total_content_tokens": n_tok,
        "distinct_token_ratio": len(cnt) / max(1, n_tok),
        "top_token": {"id": int(top_tok[0]), "piece": tok.convert_ids_to_tokens(int(top_tok[0])),
                      "decoded": tok.decode([int(top_tok[0])], skip_special_tokens=False, errors="replace"),
                      "count": int(top_tok[1]), "frac": top_tok[1] / max(1, n_tok)},
        "longest_identical_token_run": max((r["longest_identical_token_run"] for r in per_row), default=0),
        "mean_row_longest_run": mean([r["longest_identical_token_run"] for r in per_row]),
        "immediate_repeat_fraction": (sum(r["n_immediate_repeats"] for r in per_row) /
                                      max(1, sum(max(0, r["n_content_tokens"] - 1) for r in per_row))),
        "mean_top1_prob": mean([r["row_mean_top1"] for r in per_row]),
        "mean_entropy_nats": mean([r["row_mean_entropy"] for r in per_row]),
        "rows_with_equals": int(eq_rows), "rows_with_hash4": int(hash_rows),
        "total_parseable_arith_lines": int(parse_lines),
        "rows_with_parseable_arith_line": int(sum(1 for r in per_row if r["n_parseable_arith_lines"] > 0)),
        "rows_single_unique_char_text": int(sum(1 for r in per_row if r["single_unique_char_text"])),
        "rows_top_char_ge_0.5": int(sum(1 for r in per_row if r["top_char_ge_0.5"])),
        "mean_top_token_frac_first10": mean([r["top_token_frac_first10"] for r in per_row]),
        "mean_top_token_frac_last10": mean([r["top_token_frac_last10"] for r in per_row]),
        "mean_distinct_tokens_last10": mean([r["distinct_last10"] for r in per_row]),
        "non_ascii_token_frac": sum(r["cat_counts"].get("non_ascii", 0) for r in per_row) / max(1, n_tok),
        "train_seconds": out.get("train", {}).get("train_seconds"),
        "eval_seconds": time.time() - t1,
    }
    out["eval"]["learned_proj"] = summary
    out["eval"]["per_row"] = per_row
    # load baseline reference numbers from latent_feedback.json if available
    lf_path = ROOT / "arch_test" / "latent_feedback.json"
    if lf_path.exists():
        ref = json.load(open(lf_path, encoding="utf-8"))
        out["baseline_reference"] = {k: {kk: ref["conditions"][k]["aggregate"].get(kk) for kk in
                                         ("correct", "n_rows", "mean_top1_prob", "mean_entropy_nats",
                                          "immediate_repeat_fraction", "longest_identical_token_run",
                                          "total_parseable_arith_lines", "rows_with_equals", "rows_with_hash4")}
                                     for k in ("token_feedback", "raw_postnorm_h", "soft_embed_full") if k in ref["conditions"]}
    json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("SUMMARY", json.dumps(summary, ensure_ascii=True), flush=True)
    print("saved", args.out_json)


if __name__ == "__main__":
    main()

"""Experiment #3 Qwen follow-up: DAgger / on-policy projection refinement.

One-step teacher-forced projection P scored 17/30 recurrently vs 25/30 token CoT
(exposure bias). Here we collect hidden states from P's OWN rollouts on train
rows (no teacher token embeddings fed) and train P to map each on-policy hidden
state to the gold next CoT token embedding (DAgger). Mix with teacher pairs to
avoid forgetting. No Qwen BPTT; P only.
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
from qwen_latent_proj import (Proj, build_train_rows, extract_pairs, run_proj, DEV)


@torch.no_grad()
def collect_dagger(m, W, P, rows, dev, log_every=100):
    H, T = [], []
    for ri, row in enumerate(rows):
        p_ids, t_ids = row["p_ids"], row["t_ids"]
        Lt = len(t_ids)
        inp = torch.tensor([p_ids], dtype=torch.long, device=dev)
        cache = DynamicCache()
        out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h = out.hidden_states[-1][0, -1]         # h_0 predicts t_0
        for j in range(Lt - 1):
            H.append(h.float().cpu()); T.append(W[t_ids[j]].float().cpu())
            if j < Lt - 2:
                e = P(h.float().reshape(1, -1)).view(1, 1, -1).to(torch.bfloat16)
                out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
                h = out.hidden_states[-1][0, -1]
        if (ri + 1) % log_every == 0:
            print(f"  dagger collect {ri+1}/{len(rows)} rows, pairs={len(H)}", flush=True)
    return torch.stack(H, 0), torch.stack(T, 0)


def train_mixed(P, H_teacher, T_teacher, H_on, T_on, steps=800, bs=1024, lr=5e-4, seed=0):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    opt = torch.optim.AdamW(P.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator(device=DEV); g.manual_seed(seed + 13)
    n_t = H_teacher.shape[0]; n_o = H_on.shape[0]
    t0 = time.time(); losses = []
    for step in range(1, steps + 1):
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        half = bs // 2
        bi_t = torch.randint(0, n_t, (half,), generator=g, device=DEV)
        bi_o = torch.randint(0, n_o, (half,), generator=g, device=DEV)
        pred_t = P(H_teacher[bi_t]); pred_o = P(H_on[bi_o])
        loss = 0.5 * F.mse_loss(pred_t, T_teacher[bi_t]) + 0.5 * F.mse_loss(pred_o, T_on[bi_o])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 200 == 0 or step == 1:
            print(f"  [P mix] step {step}/{steps} mse {np.mean(losses[-50:]):.6f} elapsed {time.time()-t0:.1f}s", flush=True)
    return {"train_seconds": time.time() - t0, "final_mse": float(np.mean(losses[-50:]))}


def quick_acc(per_row):
    n = len(per_row)
    return {"correct": int(sum(1 for r in per_row if r["ok"])), "n": n,
            "accuracy": float(np.mean([r["ok"] for r in per_row]))}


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
    ap.add_argument("--out_json", default="arch_test/qwen_latent_dagger.json")
    ap.add_argument("--out_pt", default="arch_test/qwen_latent_dagger.pt")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--rows", type=int, default=400)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--hidden", type=int, default=512)
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows_all, selected, sel_meta = LF.select_rows(tok, args.data, args.report, args.n, 10, 40, args.seed)
    train_rows = build_train_rows(tok, args.data, max_len=64)
    print(f"test selected {len(selected)}; train rows {len(train_rows)}", flush=True)
    # select shorter/medium train rows for on-policy rollouts (faster, same distribution family)
    rng = random.Random(args.seed + 5)
    cand = [r for r in train_rows if 10 <= len(r["t_ids"]) <= 28]
    rng.shuffle(cand)
    rollout_rows = cand[:min(args.rows, len(cand))]
    print(f"rollout rows {len(rollout_rows)} (target len 10..28); "
          f"len quantiles {np.quantile([len(r['t_ids']) for r in rollout_rows], [0.1,0.5,0.9]).round(1).tolist()}", flush=True)
    import lm_qwen_loop as LL
    import types
    m = LL.load_model(types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0), DEV,
                      lora=True, adapter_path=args.adapter_path)
    m.eval(); m.config.use_cache = True
    W = m.model.embed_tokens.weight.detach()
    Wf = W.float(); emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    d = int(W.shape[1])
    runner = LF.Runner(m, tok, W, emb_norms, DEV)
    P = Proj(d, args.hidden).to(DEV)
    P.load_state_dict(torch.load(str(ROOT / args.proj_in), map_location="cpu", weights_only=True))
    P.eval()

    # teacher pairs for mix (all train rows)
    t0 = time.time()
    H_all, T_all, _ = extract_pairs(m, W, train_rows, DEV)
    print(f"teacher pairs {tuple(H_all.shape)} extracted in {time.time()-t0:.1f}s", flush=True)
    # split teacher pairs by row? For simplicity use 90/10 row split as before
    rng_np = np.random.default_rng(args.seed)
    perm = rng_np.permutation(len(train_rows)); n_val = max(1, int(0.1 * len(train_rows)))
    val_rows = set(perm[:n_val].tolist())
    # need row_ids; recompute cheaply by lengths
    row_ids = []
    for i, r in enumerate(train_rows):
        row_ids.extend([i] * (len(r["t_ids"]) - 1))
    row_ids = torch.tensor(row_ids)
    mval = torch.tensor([int(r) in val_rows for r in row_ids.tolist()])
    Htr, Ttr = H_all[~mval].to(DEV), T_all[~mval].to(DEV)
    Hva, Tva = H_all[mval].to(DEV), T_all[mval].to(DEV)

    out = {"config": vars(args), "selection": sel_meta, "rounds": [],
           "baseline": {"correct": 17, "n": 30, "accuracy": 17 / 30,
                        "note": "from qwen_latent_proj.json"} }
    # evaluate starting P
    t1 = time.time()
    per_row = run_proj(runner, P, selected, args.max_new)
    base = quick_acc(per_row)
    print(f"ROUND0 eval {base} in {time.time()-t1:.1f}s", flush=True)
    # If baseline differs from 17, record actual
    out["baseline"]["actual"] = base
    best = base["correct"]
    for rd in range(1, args.rounds + 1):
        print(f"=== DAgger round {rd}/{args.rounds} ===", flush=True)
        t2 = time.time()
        H_on, T_on = collect_dagger(m, W, P, rollout_rows, DEV)
        print(f"  on-policy pairs {tuple(H_on.shape)} in {time.time()-t2:.1f}s", flush=True)
        tr = train_mixed(P, Htr, Ttr, H_on.to(DEV), T_on.to(DEV), steps=args.steps, bs=1024, lr=args.lr, seed=args.seed + rd)
        P.eval()
        t3 = time.time()
        per_row = run_proj(runner, P, selected, args.max_new)
        acc = quick_acc(per_row)
        # teacher val stats
        with torch.no_grad():
            pred = P(Hva).float(); val_stats = {"mse": F.mse_loss(pred, Tva).item(),
                                               "cos": F.cosine_similarity(pred, Tva, dim=-1).mean().item()}
        rec = {"round": rd, "train": tr, "eval": acc, "val_teacher": val_stats,
               "on_policy_pairs": int(H_on.shape[0]), "eval_seconds": time.time() - t3}
        out["rounds"].append(rec)
        print(f"ROUND{rd} eval {acc} val {val_stats} in {time.time()-t3:.1f}s", flush=True)
        if acc["correct"] >= best:
            best = acc["correct"]
            torch.save(P.state_dict(), str(ROOT / args.out_pt))
        json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    out["final_per_row"] = per_row
    out["best_correct"] = best
    json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out_json, "best_correct", best, flush=True)


if __name__ == "__main__":
    main()

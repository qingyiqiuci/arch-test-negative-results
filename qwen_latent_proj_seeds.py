"""Seed audit + 3-seed pure projector P evaluation (30 test, seed 0 selection).
Extract teacher (H,T) pairs once; train P with seeds 0,1,2; evaluate pure latent
feedback (proj) for each. Single-checkpoint Qwen results are flagged; this makes
the projector experiment 3-seed (training seed varies; data split varies with seed).
Criterion from external review: pure latent must exceed 17/30; larger test set
(120) is a separate, stricter check (not run here unless --n 120).
"""
import argparse, json, os, random, sys, time, types
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import Proj, build_train_rows, extract_pairs, train_proj, run_proj, DEV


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
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--out", default="arch_test/qwen_latent_proj_seeds.json")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows_all, selected, sel_meta = LF.select_rows(tok, args.data, args.report, args.n, args.length_min, args.length_max, args.eval_seed)
    train_rows = build_train_rows(tok, args.data, max_len=64)
    print(f"test {len(selected)}; train rows {len(train_rows)}", flush=True)
    m = L.load_model(types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0), DEV,
                     lora=True, adapter_path=args.adapter_path)
    m.eval(); m.config.use_cache = True
    W = m.model.embed_tokens.weight.detach(); Wf = W.float()
    emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    runner = LF.Runner(m, tok, W, emb_norms, DEV)
    t0 = time.time()
    H, T, row_ids = extract_pairs(m, W, train_rows, DEV)
    print(f"extracted H {tuple(H.shape)} in {time.time()-t0:.1f}s", flush=True)
    out = {"config": vars(args), "selection": sel_meta, "train": {}, "seeds": {}}
    for seed in [int(x) for x in args.seeds.split(",")]:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        n_rows = len(train_rows); rng = np.random.default_rng(seed)
        perm = rng.permutation(n_rows); n_val = max(1, int(0.1 * n_rows)); val_rows = set(perm[:n_val].tolist())
        mask_val = torch.tensor([int(r) in val_rows for r in row_ids.tolist()])
        Htr, Ttr = H[~mask_val].to(DEV), T[~mask_val].to(DEV)
        Hva, Tva = H[mask_val].to(DEV), T[mask_val].to(DEV)
        P, st = train_proj(Htr, Ttr, Hva, Tva, int(W.shape[1]), args.hidden, args.steps, 1024, 1e-3, seed,
                           str(ROOT / f"arch_test/qwen_latent_proj_s{seed}.pt"))
        P.eval()
        t1 = time.time()
        per_row = run_proj(runner, P, selected, args.max_new)
        acc = float(np.mean([r["ok"] for r in per_row]))
        correct = int(sum(r["ok"] for r in per_row))
        out["seeds"][str(seed)] = {"correct": correct, "n": len(per_row), "acc": acc,
                                   "train": st, "eval_seconds": time.time() - t1, "per_row": per_row}
        print(f"[P seed {seed}] {correct}/{len(per_row)} = {acc:.3f} val_cos {st['val']['cos']:.4f} ({time.time()-t1:.1f}s)", flush=True)
        json.dump(out, open(ROOT / args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    accs = [v["correct"] for v in out["seeds"].values()]
    out["agg"] = {"correct": accs, "mean_correct": float(np.mean(accs)),
                  "min": int(min(accs)), "max": int(max(accs))}
    json.dump(out, open(ROOT / args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("AGG", out["agg"])


if __name__ == "__main__":
    main()

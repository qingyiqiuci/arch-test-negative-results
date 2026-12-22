"""#7b follow-up: evaluate SFT vs RL adapter greedy on a larger fixed MAWPS test subset."""
import argparse, json, os, sys, time, types
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_rl import eval_accuracy, DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--n_rows", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--out", default="arch_test/qwen_rl_eval_base.json")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained("models/Qwen2.5-0.5B-Instruct", local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    rows_all, selected, meta = LF.select_rows(tok, "data/real/calc_mawps.json",
                                              "reports/QM8_MAWPS_full_s0.json", args.n_rows, 0, 999, args.seed)
    print("selected", len(selected), meta, flush=True)
    m = L.load_model(types.SimpleNamespace(model_dir="models/Qwen2.5-0.5B-Instruct", lora_r=32, lora_alpha=64.0),
                     DEV, lora=True, adapter_path=args.adapter_path)
    t0 = time.time()
    ev = eval_accuracy(m, tok, selected, group=1, do_sample=False, max_new=args.max_new, batch=8, pad_id=pad_id)
    n = len(selected); correct = int(round(ev["pass@k"]["1"] * n))
    print(f"adapter {args.adapter_path}: greedy {correct}/{n} = {ev['pass@k']['1']:.4f} in {time.time()-t0:.1f}s", flush=True)
    out = {"adapter": args.adapter_path, "n": n, "correct": correct, "acc": ev["pass@k"]["1"],
           "selection": meta, "rows": selected, "per_row": ev["per_row"], "seconds": time.time() - t0}
    json.dump(out, open(ROOT / args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()

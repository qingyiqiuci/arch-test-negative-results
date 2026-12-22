"""Validate batched greedy against the existing sequential greedy outputs (#7b base, 120 rows).

The reference is arch_test/qwen_rl_eval_base.json (produced by the old per-row
qwen_rl._sample_one_group cached loop).  Greedy is deterministic, so texts must
match exactly for every row.  Run on GPU once (or CPU for a tiny subset).

Usage (from E:\\file\\ai\\survive):
  python arch_test/qwen_rl_c_validate_batched.py --device cuda --batch 8 --out arch_test/qwen_rl_c_greedy_batch_validation.json
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import lm_qwen_loop as L          # noqa: E402
import latent_feedback as LF      # noqa: E402
import qwen_rl as QR              # noqa: E402
from qwen_rl_eval_c import resolve, sample_greedy_batched, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--reference", default="arch_test/qwen_rl_eval_base.json")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="arch_test/qwen_rl_c_greedy_batch_validation.json")
    args = ap.parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    QR.DEV = device
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(str(resolve(args.model_dir)), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    _, rows, meta = LF.select_rows(tok, str(resolve(args.data)), str(resolve(args.report)), args.n, 0, 999, 0)
    ref = json.load(open(resolve(args.reference), encoding="utf-8"))
    ref_texts = [pr["texts"][0] for pr in ref["per_row"]]
    assert [r["index"] for r in rows] == [r["index"] for r in ref["rows"]], "selection mismatch"
    m = L.load_model(types.SimpleNamespace(model_dir=str(resolve(args.model_dir)), lora_r=32, lora_alpha=64.0),
                     device, lora=True, adapter_path=str(resolve(args.adapter_path)))
    t0 = time.time()
    comps = sample_greedy_batched(m, tok, rows, max_new=args.max_new, batch=args.batch, device=device, pad_id=pad_id)
    dt = time.time() - t0
    texts = [tok.decode([t for t in c if t != L.EOS], skip_special_tokens=True) for c in comps]
    mismatches = []
    for i, (r, t, rt) in enumerate(zip(rows, texts, ref_texts)):
        if t != rt:
            mismatches.append({"i": i, "index": r["index"], "gold": r["gold"], "batched": t, "sequential": rt})
    oks = [bool(L.is_correct(t, r["gold"])) for t, r in zip(texts, rows)]
    ref_oks = [bool(pr["oks"][0]) for pr in ref["per_row"]]
    out = {
        "reference": args.reference, "adapter": args.adapter_path, "n": len(rows),
        "batch": args.batch, "max_new": args.max_new, "device": device,
        "exact_text_matches": len(rows) - len(mismatches), "mismatches": mismatches,
        "correct_batched": int(sum(oks)), "correct_reference": int(sum(ref_oks)),
        "oks_match": bool(oks == ref_oks), "seconds": dt,
        "per_row_seconds": dt / len(rows) if rows else None,
        "note": "greedy is deterministic; exact text match on all rows => batched loop equivalent to sequential custom loop",
    }
    save_json(resolve(args.out), out)
    print(json.dumps({k: v for k, v in out.items() if k != "mismatches"}, ensure_ascii=False, indent=1), flush=True)
    if mismatches:
        print("MISMATCHES (first 3):", json.dumps(mismatches[:3], ensure_ascii=False)[:1000], flush=True)
    print("saved", resolve(args.out), flush=True)


if __name__ == "__main__":
    main()

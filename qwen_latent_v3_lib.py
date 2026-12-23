"""Shared helpers for Round-25 pure-latent follow-ups (B1-B5), experiment #3e.

All inference/eval goes through qwen_latent_proj.run_proj (same rollout as the earlier pure-P
results) and latent_feedback.Runner._summarize_row / lm_qwen_loop.is_correct.
"""
import gc
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import Proj, build_train_rows, extract_pairs, run_proj
from qwen_latent_v2 import (Tee, save_json, sha256_file, root_path, resolve_device, classify_t30,
                            classify_t120, NO_TOKEN_ANCHOR, proj_ckpt)

# reference numbers from previous rounds (T30 = n=30, 10-40, eval_seed=0; T120 = n=120, 0-999, eval_seed=0)
REF = {
    "T30": {"token": 25, "P_s0": 17, "P_s1": 16, "P_s2": 13, "P_mean": 15.333333333333334,
            "ensemble": 16, "P_rev": [10, 10, 11], "P_rev_mean": 10.333333333333334,
            "ema_b025_s0": 12, "dagger_s0": [17, 17, 16], "shortbptt_s0": [17, 17, 17],
            "fullbptt_s0": [17, 15, 15, 15], "shortbptt_lora_s0": [17, 16, 14]},
    "T120": {"token": 85, "P_s0": 67, "P_s1": 67, "P_s2": 67, "P_mean": 67.0},
    "thresholds": {"OLD_BEST_T30": 17.0, "TOKEN_T30": 25.0, "OLD_T120": 67.0, "CLEAR_T120": 77.0, "TOKEN_T120": 85.0},
}


def parse_int_list(s):
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def parse_float_list(s):
    return [float(x) for x in str(s).split(",") if x.strip() != ""]


def add_base_args(ap):
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "cuda:0"])
    ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=30, help="T30: 30 (length 10-40); T120: 120 (length 0-999)")
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--hidden", type=int, default=512)
    return ap


def normalize_args(args):
    args.model_dir = str(root_path(args.model_dir))
    args.adapter_path = str(root_path(args.adapter_path))
    args.data = str(root_path(args.data))
    args.report = str(root_path(args.report))
    return args


def start_logging(out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tee = Tee(str(out_path.with_suffix(".log")))
    sys.stdout = tee
    sys.stderr = tee
    return out_path, tee


def base_cfg(args, method, device):
    return {
        "script": Path(sys.argv[0]).name, "method": method, "prereg": "arch_test/qwen_latent_v3.md",
        "device": device, "torch": torch.__version__, "numpy": np.__version__,
        "model_dir": str(args.model_dir), "adapter_path": str(args.adapter_path),
        "data": str(args.data), "report": str(args.report),
        "n": args.n, "max_new": args.max_new, "hidden": args.hidden, "greedy": True,
        "eos_token_id": int(L.EOS), "no_token_anchor": NO_TOKEN_ANCHOR, "ref": REF,
    }


def load_env(args, device, log):
    """Load Qwen + adapter + tokenizer + Runner (fresh); returns m, tok, W, Wf, runner."""
    t0 = time.time()
    m = L.load_model(types.SimpleNamespace(model_dir=str(args.model_dir), lora_r=32, lora_alpha=64.0),
                     device, lora=True, adapter_path=str(args.adapter_path))
    m.eval()
    m.config.use_cache = True
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    W = m.model.embed_tokens.weight.detach()
    Wf = W.float()
    emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    runner = LF.Runner(m, tok, W, emb_norms, device)
    log("[load] Qwen+adapter+tokenizer in %.1fs on %s" % (time.time() - t0, device))
    return m, tok, W, Wf, runner


def load_p(seed, device, prefix="arch_test/qwen_latent_proj_s"):
    p = proj_ckpt(seed, prefix)
    if not p.exists():
        raise FileNotFoundError("missing P checkpoint: %s" % p)
    P = Proj(896, 512).to(device)
    P.load_state_dict(torch.load(str(p), map_location="cpu", weights_only=True), strict=True)
    P.eval()
    return P


def get_selected(tok, args, n, log):
    lo, hi = (10, 40) if int(n) == 30 else (0, 999)
    _, sel, meta = LF.select_rows(tok, str(args.data), str(args.report), int(n), lo, hi, 0)
    log("[select] n=%d length=[%d,%d] eval_seed=0 -> %d rows; indices=%s" % (n, lo, hi, len(sel), [r["index"] for r in sel]))
    return sel, meta


def summarize(per_row, seconds=None):
    n = len(per_row)
    correct = int(sum(1 for r in per_row if r["ok"]))
    out = {"correct": correct, "n": n, "acc": (correct / n if n else None)}
    if seconds is not None:
        out["eval_seconds"] = float(seconds)
    out["answered"] = int(sum(1 for r in per_row if r["answered"]))
    out["ended_with_eos"] = int(sum(1 for r in per_row if r["ended_with_eos"]))
    out["mean_content_tokens"] = float(np.mean([r["n_content_tokens"] for r in per_row]))
    reps = [r["immediate_repeat_fraction"] for r in per_row if r["immediate_repeat_fraction"] is not None]
    out["immediate_repeat_fraction"] = float(np.mean(reps)) if reps else None
    out["max_identical_run"] = int(max(r["longest_identical_token_run"] for r in per_row))
    t1 = [r["row_mean_top1"] for r in per_row if r["row_mean_top1"] is not None]
    en = [r["row_mean_entropy"] for r in per_row if r["row_mean_entropy"] is not None]
    out["mean_top1"] = float(np.mean(t1)) if t1 else None
    out["mean_entropy"] = float(np.mean(en)) if en else None
    out["rows_with_hash4"] = int(sum(1 for r in per_row if r["has_hash4"]))
    out["rows_with_equals"] = int(sum(1 for r in per_row if r["has_equals"]))
    return out


def eval_on(runner, P, selected, max_new):
    """Pure-latent rollout via run_proj; returns (per_row, summary)."""
    t0 = time.time()
    per_row = run_proj(runner, P, selected, max_new)
    return per_row, summarize(per_row, time.time() - t0)


def verdict_t30(mean_correct):
    return {"t30": classify_t30(mean_correct), "mean_correct": float(mean_correct),
            "t120_gate": bool(mean_correct > 17.0)}


def verdict_t120(mean_correct):
    return {"t120": classify_t120(mean_correct), "mean_correct": float(mean_correct),
            "exceeds_old_p": bool(mean_correct > 67.0)}


def free_cuda(*objs):
    for o in objs:
        try:
            del o
        except Exception:  # noqa: BLE001
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def sha_or_none(p):
    if p is None or str(p) == "":
        return None
    p = Path(p)
    return sha256_file(p) if p.exists() else None

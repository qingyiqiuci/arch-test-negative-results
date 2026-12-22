"""Evaluate 3-seed pure P checkpoints on the 120-row test subset (same as #7b)."""
import json, os, sys, time, types
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import Proj, run_proj, DEV


def main():
    ap_seed = int(os.environ.get("SEED", "1"))
    pass


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained("models/Qwen2.5-0.5B-Instruct", local_files_only=True)
    _, selected, sel_meta = LF.select_rows(tok, "data/real/calc_mawps.json", "reports/QM8_MAWPS_full_s0.json", 120, 0, 999, 0)
    m = L.load_model(types.SimpleNamespace(model_dir="models/Qwen2.5-0.5B-Instruct", lora_r=32, lora_alpha=64.0), DEV,
                     lora=True, adapter_path="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    m.eval(); m.config.use_cache = True
    W = m.model.embed_tokens.weight.detach(); Wf = W.float(); emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    runner = LF.Runner(m, tok, W, emb_norms, DEV)
    out = {"selection": sel_meta, "seeds": {}}
    for seed in [0, 1, 2]:
        P = Proj(int(W.shape[1]), 512).to(DEV)
        P.load_state_dict(torch.load(str(ROOT / f"arch_test/qwen_latent_proj_s{seed}.pt"), map_location="cpu", weights_only=True))
        P.eval(); t0 = time.time()
        per_row = run_proj(runner, P, selected, 56)
        correct = int(sum(r["ok"] for r in per_row))
        out["seeds"][str(seed)] = {"correct": correct, "n": len(per_row), "acc": correct / len(per_row), "per_row": per_row}
        print(f"[P seed {seed}] 120: {correct}/120 = {correct/120:.4f} ({time.time()-t0:.1f}s)", flush=True)
        json.dump(out, open(ROOT / "arch_test/qwen_latent_proj_seeds_120.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("AGG", {k: v["correct"] for k, v in out["seeds"].items()})

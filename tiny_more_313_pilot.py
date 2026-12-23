"""CPU preliminary calibration for 3-13 weak-teacher budget (no GPU): token CoT at
100/300/600 steps trained on the 120k tracking train set; in-sample chain accuracy
on first 5000 train prompts. The 3-13 GPU run re-runs this pilot itself; this file
is only an early look so the weak-teacher choice is not a surprise.
"""
import copy
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import gen_tracking  # noqa: E402
from tiny_more_lib import DEV, generate_token_chunked, make_model, set_seed, stat, train_token_model  # noqa: E402

if __name__ == "__main__":
    args = SimpleNamespace(m=7, n_ops=4, T=5, max_len=32, d=128, n_layers=2, n_heads=4, d_ff=256,
                           steps=300, bs=256, lr=1.5e-3, lr_min=1e-4, warmup=100, wd=0.01,
                           vocab=10, out_vocab=7, n_train=120000, n_test=3000)
    torch.set_num_threads(8)
    Ptr, Ctr = gen_tracking(args.n_train, args.m, args.n_ops, seed=123, device=DEV)
    out = {"device": str(DEV), "task": "tracking m=7 n_ops=4 T=5", "pilot": {}}
    for ws in (100, 300, 600, 800, 1000, 1200):
        t0 = time.time()
        set_seed(0)
        m = make_model(args, latent=False)
        a = copy.copy(args); a.steps = ws; a.warmup = min(100, ws)
        tr = train_token_model(m, Ptr, Ctr, a, 0, f"cpu_pilot_{ws}", log_every=10 ** 9)
        gen = generate_token_chunked(m, Ptr[:5000], 5, Ptr.shape[1], bs=1000)
        chain_acc = float((gen == Ctr[:5000]).all(1).float().mean())
        ans_acc = float((gen[:, -1] == Ctr[:5000, -1]).float().mean())
        out["pilot"][str(ws)] = {"train_seconds_cpu": tr["train_seconds"], "in_sample_train_chain_exact_acc_5k": chain_acc,
                                 "in_sample_train_answer_acc_5k": ans_acc, "final_train_loss": tr["final_train_loss"]}
        print(ws, out["pilot"][str(ws)], flush=True)
    json.dump(out, open("tiny_more_313_pilot_cpu.json", "w", encoding="utf-8"), indent=1)
    print("saved tiny_more_313_pilot_cpu.json")
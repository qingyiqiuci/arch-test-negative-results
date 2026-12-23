"""CPU-only self-test for D3 adaptive-halt inference (active-set dynamic loop).

Checks that `loop_halt.inference_dynamic(model, X, K, halt_idx)` (0-based halt cycle index)
returns exactly the logits of the halted cycle (argmax identical; max abs diff < 1e-5 due to
different batch composition) for random / always_K / full / threshold-based halt indices.
This catches the off-by-one bug that was fixed after the first D3 timing run.

Run:  python loop_halt_selftest.py   (CPU only, ~1s)
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import loop_periodicity as LP
import loop_chase as LC
import loop_halt as LH

LP.DEV = LC.DEV = "cpu"
torch.manual_seed(0)
rs = np.random.RandomState(0)
checks = []


def ck(name, cond, extra=""):
    checks.append(bool(cond))
    print(("PASS  " if cond else "FAIL  ") + name + ((" | " + extra) if extra else ""))
    if not cond:
        raise AssertionError(name)


ckpt = os.path.join(HERE, "loop_halt_ckpt", "halt_ckpt_standard_s0.pt")
if not os.path.exists(ckpt):
    print("SKIP: no checkpoint", ckpt)
    sys.exit(0)
model, meta = LH.load_model(None, torch.device("cpu"), ckpt)
_, (X, K, Y) = LC.build_data(p=8, seed=0, n_rows=40000, n_test=2000)
m = 64
X, K, Y = X[:m], K[:m], Y[:m]
lg, st = LH.forward_data(model, X, K, torch.device("cpu"))
pmax, ent, margin, pred = LH.logit_feats(lg)
cases = {
    "random": torch.tensor(rs.randint(0, 10, m), dtype=torch.long),
    "always_K": (K - 1).long(),
    "full": torch.full((m,), 9, dtype=torch.long),
    "conf_0.9": LH.halt_from_score(pmax, 0.9),
    "first_cycle": torch.zeros(m, dtype=torch.long),
    "last_cycle": torch.full((m,), 9, dtype=torch.long),
}
for name, hi in cases.items():
    out = LH.inference_dynamic(model, X, K, hi)
    ref = lg[hi.long(), torch.arange(m)]
    md = float((out - ref).abs().max().item())
    ck(f"{name}: dynamic == reference logits at halted cycle (argmax)",
       bool((out.argmax(-1) == ref.argmax(-1)).all()) and md < 1e-5,
       f"loops={float((hi + 1).float().mean()):.2f} maxdiff={md:.2e}")
ck("halt_from_score: first hit logic", bool((LH.halt_from_score(torch.tensor([[0.1, 0.2], [0.5, 0.9]]), 0.4) == torch.tensor([1, 1])).all()))
ck("halt_from_score: no hit -> T-1", bool((LH.halt_from_score(torch.tensor([[0.1, 0.2], [0.5, 0.3]]), 0.99) == torch.tensor([1, 1])).all()))
print(f"\nHALT SELFTEST OK: {sum(checks)}/{len(checks)} checks passed (CPU only).")

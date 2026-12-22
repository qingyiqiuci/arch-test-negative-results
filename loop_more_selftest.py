"""CPU-only self-test for the new #1c/#2 supplements (no GPU, no training).

Checks:
  1. loop_routing_more.forward_intervene("natural") reproduces loop_routing.evaluate(force_mode="none")
     exactly (acc, NLL, Jaccard diagnostics) on a tiny random model.
  2. forced_loop1 reproduces loop_routing.evaluate(force_mode="loop1").
  3. C0 identities: forced_loop1 / freeze2_only / freeze2_k2_readout agree at K=2;
     freeze2_only == natural at K=1; readout variant == natural for K>=3.
  4. random top-2 routing: deterministic given RNG seed, valid distinct pair per token, differs across seeds;
     random_from2 keeps loop-1 routes identical to natural.
  5. fixed_01 / fixed_loop1_group force the requested pair on every loop/token.
  6. loop_chase ChaseModel(step_mode="learned") adds exactly 11*160=1760 params over step_mode="none".
  7. state_dict save/load reproduces logits.

Run:  python loop_more_selftest.py   (CPU only; writes nothing except stdout)
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import loop_periodicity as LP
import loop_routing as LR
import loop_routing_more as RM
import loop_chase as LC

LP.DEV = "cpu"
LR.DEV = "cpu"
LC.DEV = "cpu"
torch.manual_seed(0)
np.random.seed(0)

CHECKS = []


def check(name, cond, extra=""):
    CHECKS.append((name, bool(cond)))
    print(("PASS  " if cond else "FAIL  ") + name + (("  | " + extra) if extra else ""), flush=True)
    if not cond:
        raise AssertionError(name + " " + extra)


# ---- tiny loop model + data
model = LR.LoopModel(p=6, seq_len=5, Kmax=10, d=24, n_heads=4, d_ff=32, n_experts=4, topk=2).to("cpu")
tr, te = LR.build_task(p=6, ns=(6,), seed=0, n_test=20)
X, Y = te["X"], te["Y"]
model.eval()

with torch.no_grad():
    nat = RM.forward_intervene(model, X, "natural")
    frc = RM.forward_intervene(model, X, "forced_loop1")
    frz = RM.forward_intervene(model, X, "freeze2_only")
    f01 = RM.forward_intervene(model, X, "fixed_01")
    fl1 = RM.forward_intervene(model, X, "fixed_loop1_group", fixed_pair=[2, 3])

# ---- 1. natural vs existing evaluate()
ev = LR.evaluate(model, te, 10, 6, force_mode="none")
st = RM.logits_to_stats(nat["logits"], Y)
rs = RM.route_summary(nat["routes_sep"], nat["routes_all"])
check("natural acc == loop_routing.evaluate acc", np.allclose(ev["curves"]["acc"], st["acc"], atol=1e-7),
      f"maxdiff={np.max(np.abs(np.array(ev['curves']['acc']) - np.array(st['acc']))):.2e}")
check("natural nll == loop_routing.evaluate nll", np.allclose(ev["curves"]["nll"], st["nll"], atol=1e-6))
check("natural SEP adjacent Jaccard == evaluate", np.allclose(ev["routing"]["jaccard_adjacent_sep"], rs["jaccard_adjacent_sep"], atol=1e-7))
check("natural from-loop1 SEP Jaccard == evaluate", np.allclose(ev["routing"]["jaccard_from_loop1_sep"], rs["jaccard_from_loop1_sep"], atol=1e-7))
check("natural all-token adjacent Jaccard == evaluate", np.allclose(ev["routing"]["jaccard_adjacent_all_tokens"], rs["jaccard_adjacent_all_tokens"], atol=1e-7))

# ---- 2. forced_loop1 vs existing evaluate(force_mode="loop1")
evf = LR.evaluate(model, te, 10, 6, force_mode="loop1")
stf = RM.logits_to_stats(frc["logits"], Y)
rsf = RM.route_summary(frc["routes_sep"], frc["routes_all"])
check("forced_loop1 acc == loop_routing.evaluate acc", np.allclose(evf["curves"]["acc"], stf["acc"], atol=1e-7),
      f"maxdiff={np.max(np.abs(np.array(evf['curves']['acc']) - np.array(stf['acc']))):.2e}")
check("forced_loop1 nll == loop_routing.evaluate nll", np.allclose(evf["curves"]["nll"], stf["nll"], atol=1e-6))
check("forced_loop1 SEP adjacent Jaccard == evaluate", np.allclose(evf["routing"]["jaccard_adjacent_sep"], rsf["jaccard_adjacent_sep"], atol=1e-7))

# ---- 3. C0 identities
check("C0: forced_loop1 == freeze2_only at K=2 (logits)", torch.allclose(frc["logits"][1], frz["logits"][1], atol=1e-7))
check("C0: freeze2_only == natural at K=1 (logits)", torch.allclose(frz["logits"][0], nat["logits"][0], atol=1e-7))
comb = nat["logits"].clone()
comb[1] = frz["logits"][1]
check("C0: readout variant == natural for K>=3", torch.allclose(comb[2:], nat["logits"][2:], atol=0))
check("C0: readout variant K=2 == freeze2_only K=2", torch.allclose(comb[1], frz["logits"][1], atol=0))
check("C0: readout variant K=1 == natural K=1", torch.allclose(comb[0], nat["logits"][0], atol=0))

# ---- 4. random routing
g1 = torch.Generator(device="cpu"); g1.manual_seed(20261222 + 1000 * 0 + 0)
g2 = torch.Generator(device="cpu"); g2.manual_seed(20261222 + 1000 * 0 + 0)
g3 = torch.Generator(device="cpu"); g3.manual_seed(20261222 + 1000 * 0 + 1)
with torch.no_grad():
    ra = RM.forward_intervene(model, X, "random_all", rng=g1)
    rb = RM.forward_intervene(model, X, "random_all", rng=g2)
    rc = RM.forward_intervene(model, X, "random_all", rng=g3)
check("random_all deterministic under same RNG seed", torch.equal(ra["logits"], rb["logits"]))
check("random_all differs across RNG seeds", not torch.allclose(ra["logits"], rc["logits"]))
rr = ra["routes_all"]
check("random_all routes shape [10,B,5,2]", tuple(rr.shape) == (10, X.shape[0], 5, 2), str(tuple(rr.shape)))
check("random_all pairs are distinct", bool((rr[..., 0] != rr[..., 1]).all()))
check("random_all expert ids in [0,4)", bool((rr >= 0).all() and (rr < 4).all()))
g4 = torch.Generator(device="cpu"); g4.manual_seed(12345)
with torch.no_grad():
    rfrom2 = RM.forward_intervene(model, X, "random_from2", rng=g4)
check("random_from2 keeps loop-1 routes identical to natural", torch.equal(rfrom2["routes_all"][0], nat["routes_all"][0]))
check("random_from2 loop-2..10 all distinct pairs", bool((rfrom2["routes_all"][1:][..., 0] != rfrom2["routes_all"][1:][..., 1]).all()))

# ---- 5. fixed pairs
check("fixed_01 uses experts [0,1] on every loop/token", bool((f01["routes_all"] == torch.tensor([0, 1])).all()))
check("fixed_loop1_group uses the requested pair [2,3] everywhere", bool((fl1["routes_all"] == torch.tensor([2, 3])).all()))

# ---- 6. learned step embedding parameter count
n0 = sum(p.numel() for p in LC.ChaseModel(p=8, seq_len=18, Kmax=10, d=160, n_heads=4, d_ff=256, n_experts=4, step_mode="none").parameters())
n1 = sum(p.numel() for p in LC.ChaseModel(p=8, seq_len=18, Kmax=10, d=160, n_heads=4, d_ff=256, n_experts=4, step_mode="learned").parameters())
check("ChaseModel learned adds 11*160=1760 params", (n1 - n0) == 1760, f"n0={n0} n1={n1} diff={n1 - n0}")

# ---- 7. state_dict round-trip
sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
m2 = LR.LoopModel(p=6, seq_len=5, Kmax=10, d=24, n_heads=4, d_ff=32, n_experts=4, topk=2).to("cpu")
m2.load_state_dict(sd)
m2.eval()
with torch.no_grad():
    r2 = RM.forward_intervene(m2, X, "natural")
check("state_dict round-trip reproduces logits", torch.allclose(r2["logits"], nat["logits"], atol=0))

print(f"\nSELFTEST OK: {sum(1 for _, ok in CHECKS if ok)}/{len(CHECKS)} checks passed (CPU only).")

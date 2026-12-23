"""Smoke test for moe_multiexit.py (CPU/GPU; tiny; not a result). Run: python moe_me_smoke.py"""
import sys, time, json
from pathlib import Path
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moe_multiexit as M
from fork_exits import gen_data

DEV = M.DEV
print("DEV", DEV, "cuda?", torch.cuda.is_available())

# 1) data: H=5 gen_data_hops must equal fork_exits.gen_data(act_mode='think')
X1, S1, T1, A1 = M.gen_data_hops(256, seed=101, hops=5)
X0, S0, T0, A0 = gen_data(256, seed=101, act_mode="think")
print("data H=5 match old gen_data:", bool(torch.equal(X1.cpu(), X0.cpu()) and torch.equal(S1.cpu(), S0.cpu()) and torch.equal(T1.cpu(), T0.cpu()) and torch.equal(A1.cpu(), A0.cpu())))
# H-hop sanity via manual
rng = __import__("numpy").random.default_rng(101)
vals = rng.integers(0, 8, size=(256, 8)); q = rng.integers(0, 8, size=256)
u = vals[__import__("numpy").arange(256), q]
for _ in range(5 - 1):
    u = vals[__import__("numpy").arange(256), u]
print("H=5 target manual match:", bool((u == T1.cpu().numpy()).all()), "chance-ish acc:", float((T1.cpu() == 0).float().mean()))

# 2) variants: params + forward/backward + fused equivalence + low-level hooks
torch.manual_seed(0)
X = torch.randint(0, 9, (16, 18), device=DEV)
ys = (torch.randint(0, 8, (16,), device=DEV), torch.randint(0, 8, (16,), device=DEV), torch.randint(0, 4, (16,), device=DEV))
for v in M.VARIANTS:
    m = M.build_model(v, H=7).to(DEV)
    n = M.model_params(m)
    t0 = time.time()
    outs, aux, st = m(X, exits=M.ALL_EXITS, return_aux=True, collect_stats=True)
    loss = (F.cross_entropy(outs["speak"], ys[0]) + F.cross_entropy(outs["think"], ys[1]) + F.cross_entropy(outs["act"], ys[2])
            + 0.5 * F.cross_entropy(outs["think4"], ys[1]) + (0.02 * aux if m.ffn_type == "moe" else 0.0))
    loss.backward()
    with torch.no_grad():
        o2 = m(X, exits=M.ALL_EXITS)
        fz = M.fused_full_forward(m, X)
        maxdiff = max(float((o2[k] - fz[k]).abs().max()) for k in M.ALL_EXITS)
        # low-level single exits
        diff_single = 0.0
        for name in ("speak", "act", "think", "think4"):
            lg = M.forward_single_exit(m, X, name)
            diff_single = max(diff_single, float((lg - o2[name]).abs().max()))
        # branch_forward / exit_logits
        x = M.trunk_forward(m, X)
        diff_exit = max(float((M.exit_logits(m, x, name) - o2[name]).abs().max()) for name in M.ALL_EXITS)
    print(f"{v:14s} params={n:,} breakdown={M._param_breakdown(m)} aux={float(aux):.4f} route_usage={[round(u,3) for u in st['expert_usage']] if st else None} "
          f"fused_maxdiff={maxdiff:.2e} single_maxdiff={diff_single:.2e} exit_maxdiff={diff_exit:.2e} fwd+bwd={time.time()-t0:.2f}s")
    # stage plan
    plan = M.build_stage_plan(m)
    print("   plan:", [(p["branches"], p["layers"], p["head_branch"]) for p in plan])
    # ckpt roundtrip
    p = HERE / f"moe_me_smoke_{v}.pt"
    M.save_ckpt(m, p, 0, 7, n, {"macro": 0.0}, {"note": "smoke"})
    m2, ck = M.load_ckpt(p, map_location=DEV)
    with torch.no_grad():
        f2 = M.fused_full_forward(m2, X)
        dd = max(float((o2[k] - f2[k]).abs().max()) for k in M.ALL_EXITS)
    print("   ckpt roundtrip fused maxdiff:", f"{dd:.2e}")
    p.unlink()

# 3) FLOPs measurement (one MoE + one dense)  (writes moe_multiexit_flops.json -- remove smoke keys after)
import os
for v in ("dense_het", "moe1_het"):
    t0 = time.time()
    r = M.measure_flops(v, H=7, force=True)
    print(v, "flops(M):", {k: round(x / 1e6, 2) for k, x in r["flops_per_seq"].items()}, "t=%.1fs" % (time.time() - t0))
# clean the smoke flops cache (real runs will regenerate for final H)
os.remove(M.FLOPS_PATH)
print("SMOKE OK")

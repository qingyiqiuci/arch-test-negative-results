"""Interleaved clean timing for loop-vs-depth (D=6/8), to control GPU order/thermal bias.
Warms all models, then alternates variant order each round; reports median across rounds."""
import argparse, json, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, "arch_test")
from loop_vs_depth import PointerModel, build_data, DEV

ap = argparse.ArgumentParser(); ap.add_argument("--D", type=int, default=8)
ap.add_argument("--out", default="arch_test/lvd_timing_interleaved_d8.json"); args = ap.parse_args()
D = args.D
models = {}
for v in ("deep", "loop_mid", "loop_all"):
    torch.manual_seed(0)
    models[v] = PointerModel(p=8, seq_len=18, D=D, variant=v, d=128, n_heads=4, d_ff=256,
                             n_experts=4, step_mode="learned").to(DEV)
(Xtr, Ytr), (Xte, Yte) = build_data(D=D, seed=0, n_rows=40000, n_test=2048)
idx = Xte[:1024].to(DEV); xb = Xtr[:128].to(DEV); yb = Ytr[:128].to(DEV)
# warmup all
for v, m in models.items():
    m.eval()
    with torch.no_grad():
        for _ in range(10): m(idx[:128])
torch.cuda.synchronize()
infer = {v: [] for v in models}; train = {v: [] for v in models}
for rnd in range(5):
    order = ["deep", "loop_mid", "loop_all"] if rnd % 2 == 0 else ["loop_all", "loop_mid", "deep"]
    for v in order:
        m = models[v]; m.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            for i in range(0, 1024, 128): m(idx[i:i+128])
            torch.cuda.synchronize()
            infer[v].append((time.perf_counter() - t0) * 1000 / 1024)
# training step timing interleaved
opts = {v: torch.optim.AdamW(m.parameters(), lr=1e-3) for v, m in models.items()}
for v, m in models.items():
    m.train()
    for _ in range(2):
        logits, aux = m(xb); loss = F.cross_entropy(logits, yb) + 0.02 * aux
        opts[v].zero_grad(set_to_none=True); loss.backward(); opts[v].step()
torch.cuda.synchronize()
for rnd in range(6):
    order = ["deep", "loop_mid", "loop_all"] if rnd % 2 == 0 else ["loop_all", "loop_mid", "deep"]
    for v in order:
        m = models[v]; m.train()
        t0 = time.perf_counter()
        logits, aux = m(xb); loss = F.cross_entropy(logits, yb) + 0.02 * aux
        opts[v].zero_grad(set_to_none=True); loss.backward(); opts[v].step()
        torch.cuda.synchronize()
        train[v].append((time.perf_counter() - t0) * 1000)
out = {"D": D, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
for v in models:
    infer[v].sort(); train[v].sort()
    out["results"][v] = {"params": sum(p.numel() for p in models[v].parameters()),
                         "infer_ms_per_seq_median": infer[v][len(infer[v])//2], "infer_all": infer[v],
                         "train_step_ms_median_b128": train[v][len(train[v])//2], "train_all": train[v]}
    print(v, out["results"][v], flush=True)
json.dump(out, open(args.out, "w"), indent=1); print("saved", args.out)

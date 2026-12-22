"""Clean timing for equal-FLOPs loop-vs-depth (D=6 or D=8): warm up GPU, measure repeated inference
and one forward+backward training step for deep / loop_mid / loop_all."""
import argparse, json, sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, "arch_test")
from loop_vs_depth import PointerModel, build_data, DEV

ap = argparse.ArgumentParser(); ap.add_argument("--D", type=int, default=6)
ap.add_argument("--out", default="arch_test/lvd_timing.json")
args = ap.parse_args(); D = args.D
models = {}
for v in ("deep", "loop_mid", "loop_all"):
    torch.manual_seed(0)
    models[v] = PointerModel(p=8, seq_len=18, D=D, variant=v, d=128, n_heads=4, d_ff=256,
                             n_experts=4, step_mode="learned").to(DEV)
(Xtr, Ytr), (Xte, Yte) = build_data(D=D, seed=0, n_rows=40000, n_test=2048)
idx = Xte[:1024].to(DEV)
out = {"D": D, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}
for v, m in models.items():
    m.eval()
    with torch.no_grad():
        for _ in range(10):
            m(idx[:128])
    torch.cuda.synchronize()
    times = []
    reps = 5
    for _ in range(reps):
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, 1024, 128):
                m(idx[i:i + 128])
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000 / 1024)
    times.sort()
    infer_med = times[len(times) // 2]
    # one training step timing (B=128)
    m.train(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    xb = Xtr[:128].to(DEV); yb = Ytr[:128].to(DEV)
    for _ in range(3):
        logits, aux = m(xb)
        loss = F.cross_entropy(logits, yb) + 0.02 * aux
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize()
    tt = []
    for _ in range(10):
        t0 = time.perf_counter()
        logits, aux = m(xb)
        loss = F.cross_entropy(logits, yb) + 0.02 * aux
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
        tt.append((time.perf_counter() - t0) * 1000)
    tt.sort()
    out["results"][v] = {"params": sum(p.numel() for p in m.parameters()),
                         "infer_ms_per_seq_median": infer_med,
                         "infer_ms_per_seq_all": times,
                         "train_step_ms_median_b128": tt[len(tt) // 2],
                         "train_step_ms_all": tt}
    print(v, out["results"][v], flush=True)
json.dump(out, open(args.out, "w"), indent=1)
print("saved", args.out)

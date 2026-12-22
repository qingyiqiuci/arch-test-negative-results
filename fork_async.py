"""#4d: async / parallel branch execution and streaming-output benchmark for fork exits.

What this fills
---------------
#4/#4b trained the fork-exit toy model and reported quality / parameters / analytic FLOPs,
but never measured wall-clock latency or any asynchronous/parallel branch execution.
This script:
  1. re-trains the #4b configs (LoRA r16 and full, R=6/8, 3 seeds) and saves checkpoints;
  2. benchmarks, on the same trained checkpoints:
       - full_serial      : 3 independent full branches, current serial loop (baseline);
       - lora_serial      : shared branch + per-branch LoRA, current serial loop;
       - lora_stream      : same LoRA model; trunk once, then 3 branches launched on
                            separate CUDA streams; each output can be consumed when its
                            stream event is ready (time-to-first-output measured);
       - lora_batched     : same LoRA model; three branches evaluated together as a
                            batch-3 vectorised forward (synchronous vectorisation);
     for batch sizes B in {1, 32, 128, 512}, R in {6, 8}, 3 seeds.
  3. measures:
       - wall-clock ms/seq (end-to-end; sync at batch-loop end), interleaved rounds;
       - TFO = time-to-first-output-ready and TTA = time-to-all-outputs-ready (CUDA events);
       - max abs logit difference vs serial (correctness of streams/batched path);
       - test accuracy of every checkpoint (must reproduce #4b quality).
Pre-registered reading (written before running):
  * "async/parallel helps end-to-end" iff best stream/batched total latency is <= 0.90x
    serial latency at same quality (>=10% lower) and outputs match (max abs diff < 1e-3).
  * "async streaming helps first usable output" iff TFO is <= 0.70x serial TFO at same
    quality (all three tasks in this proxy need all outputs for an end-to-end decision,
    so TFO is a secondary metric, not a claim of cheaper joint inference).
  * Anything else is a negative result; toy proxy, single RTX 5080, no multi-GPU.
Scope note: this is a single-GPU concurrency test, not distributed/multi-device serving.
"""
import argparse, copy, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_exits import ForkModel, block_lora, gen_data, eval_model, model_params
from latent_vs_cot import DEV

def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- helpers
def _branch_serial(model, x, b):
    if model.variant == "full":
        z = x
        for blk in model.branches[b]:
            z = blk(z)
    elif model.variant == "lora":
        z = x
        for i, blk in enumerate(model.branch):
            z = block_lora(blk, z, model.loras[b][i], model.n_heads, model.hd)
    elif model.variant == "adapter":
        z = x
        for i, blk in enumerate(model.branch):
            z = blk(z); z = model.adapters[b][i](z)
    else:
        z = x
        for blk in model.branch:
            z = blk(z)
    return model.heads[b](z[:, -1])


def _trunk(model, idx):
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    for blk in model.trunk:
        x = blk(x)
    return x


class StreamRunner:
    """Pre-created CUDA streams + events for branch-concurrent execution."""
    def __init__(self, n=3, device="cuda"):
        self.streams = [torch.cuda.Stream(device=device) for _ in range(n)]
        self.start_ev = torch.cuda.Event(enable_timing=True)
        self.done_ev = [torch.cuda.Event(enable_timing=True) for _ in range(n)]

    def forward(self, model, idx, record_events=False):
        cur = torch.cuda.current_stream()
        x = _trunk(model, idx)
        if record_events:
            self.start_ev.record(cur)
        outs = [None, None, None]
        for b in range(3):
            s = self.streams[b]
            s.wait_stream(cur)
            if record_events:
                s.wait_event(self.start_ev)
            with torch.cuda.stream(s):
                outs[b] = _branch_serial(model, x, b)
                if record_events:
                    self.done_ev[b].record(s)
        for b in range(3):
            if record_events:
                cur.wait_event(self.done_ev[b])
            else:
                cur.wait_stream(self.streams[b])
        return outs

    def elapsed_ms(self, cur):
        """Only valid after forward(..., record_events=True) + synchronize."""
        cur.synchronize()
        vals = [self.start_ev.elapsed_time(e) for e in self.done_ev]
        return float(min(vals)), float(max(vals)), [float(v) for v in vals]
    last_elapsed = elapsed_ms


class SerialEventRunner:
    """Serial execution with event timestamps at branch completion (no streams)."""
    def __init__(self):
        self.start_ev = torch.cuda.Event(enable_timing=True)
        self.done_ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def forward(self, model, idx, record_events=False):
        cur = torch.cuda.current_stream()
        x = _trunk(model, idx)
        if record_events:
            self.start_ev.record(cur)
        outs = []
        for b in range(3):
            outs.append(_branch_serial(model, x, b))
            if record_events:
                self.done_ev[b].record(cur)
        return outs

    def elapsed_ms(self, cur):
        cur.synchronize()
        vals = [self.start_ev.elapsed_time(e) for e in self.done_ev]
        return float(min(vals)), float(max(vals)), [float(v) for v in vals]
    last_elapsed = elapsed_ms


def prepare_lora_stack(model):
    """Pre-stack per-branch LoRA weights for batch-3 vectorised execution."""
    stack = []
    for i in range(model.R):
        layer = {}
        for name in ("qkv", "o", "fc1", "fc2"):
            A = torch.stack([getattr(model.loras[b][i], name + "_A").weight for b in range(3)], 0)
            B = torch.stack([getattr(model.loras[b][i], name + "_B").weight for b in range(3)], 0)
            layer[name] = (A, B)
        stack.append(layer)
    return stack


def forward_lora_batched(model, idx, stack=None):
    """Same math as 3 serial LoRA branches, evaluated as one batch-3 forward.

    Shared base linears + attention run once on batch 3*B; per-branch LoRA deltas use
    batch-3 bmm. Outputs are a list of 3 (B, n_classes) tensors in [speak, think, act].
    """
    if stack is None:
        stack = prepare_lora_stack(model)
    B, T = idx.shape
    x = _trunk(model, idx)
    x3 = x.unsqueeze(0).expand(3, -1, -1, -1).contiguous()  # (3,B,T,D)
    D = model.emb.embedding_dim
    BT = B * T
    for i, blk in enumerate(model.branch):
        A_qkv, B_qkv = stack[i]["qkv"]; A_o, B_o = stack[i]["o"]
        A_f1, B_f1 = stack[i]["fc1"]; A_f2, B_f2 = stack[i]["fc2"]
        h = blk.ln1(x3).reshape(3, BT, D)
        qkv = F.linear(h, blk.attn.qkv.weight, blk.attn.qkv.bias)
        qkv = qkv + model.loras[0][i].scale * torch.bmm(torch.bmm(h, A_qkv.transpose(1, 2)), B_qkv.transpose(1, 2))
        qkv = qkv.reshape(3, B, T, 3 * D)
        q, k, v = qkv.chunk(3, dim=-1)
        H = model.n_heads; hd = model.hd
        q = q.view(3, B, T, H, hd).transpose(2, 3)
        k = k.view(3, B, T, H, hd).transpose(2, 3)
        v = v.view(3, B, T, H, hd).transpose(2, 3)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(2, 3).contiguous().reshape(3, BT, D)
        o = F.linear(a, blk.attn.o.weight, blk.attn.o.bias)
        o = o + model.loras[0][i].scale * torch.bmm(torch.bmm(a, A_o.transpose(1, 2)), B_o.transpose(1, 2))
        o = o.reshape(3, B, T, D)
        x3 = x3 + o
        h2 = blk.ln2(x3).reshape(3, BT, D)
        f = F.linear(h2, blk.fc1.weight, blk.fc1.bias)
        f = f + model.loras[0][i].scale * torch.bmm(torch.bmm(h2, A_f1.transpose(1, 2)), B_f1.transpose(1, 2))
        f = F.silu(f)
        f2 = F.linear(f, blk.fc2.weight, blk.fc2.bias)
        f2 = f2 + model.loras[0][i].scale * torch.bmm(torch.bmm(f, A_f2.transpose(1, 2)), B_f2.transpose(1, 2))
        x3 = x3 + f2.reshape(3, B, T, D)
    last = x3[:, :, -1, :]
    outs = [F.linear(last[b], model.heads[b].weight, model.heads[b].bias) for b in range(3)]
    return outs


# ----------------------------------------------------------------------------- training
def train_fork(cfg, variant, R, seed, out_dir):
    set_seed(seed)
    act_mode = cfg.get("act_mode", "think")
    Xtr, Str, Thr, Atr = gen_data(cfg["n_train"], seed=101, act_mode=act_mode)
    Xte, Ste, The, Ate = gen_data(cfg["n_test"], seed=202, act_mode=act_mode)
    model = ForkModel(trunk_layers=cfg["trunk_layers"], R=R, variant=variant, d=cfg["d"], n_heads=cfg["n_heads"],
                      d_ff=cfg["d_ff"], adapter_r=cfg["adapter_r"], lora_r=cfg["lora_r"]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 701 + 3)
    t0 = time.time(); losses = []
    for step in range(1, cfg["steps"] + 1):
        if step <= cfg["warmup"]:
            lr = cfg["lr"] * step / max(1, cfg["warmup"])
        else:
            p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
            lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        outs = model(Xtr[bi])
        loss = (F.cross_entropy(outs[0], Str[bi]) + F.cross_entropy(outs[1], Thr[bi]) +
                F.cross_entropy(outs[2], Atr[bi])) / 3.0
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[train {variant} R{R} s{seed}] step {step}/{cfg['steps']} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    accs, _, _ = eval_model(model, Xte, (Ste, The, Ate))
    path = out_dir / f"fork_async_ckpt_{variant}_R{R}_s{seed}.pt"
    torch.save({"state_dict": model.state_dict(), "variant": variant, "R": R, "seed": seed, "config": cfg,
                "test_acc": accs}, path)
    rec = {"variant": variant, "R": R, "seed": seed, "n_params": model_params(model),
           "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
           "test_acc": accs, "ckpt": str(path.name)}
    print(f"[train {variant} R{R} s{seed}] acc {accs} params {rec['n_params']} saved {path.name}", flush=True)
    return rec


def load_ckpt(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    cfg = ck["config"]
    model = ForkModel(trunk_layers=cfg["trunk_layers"], R=ck["R"], variant=ck["variant"], d=cfg["d"],
                      n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], adapter_r=cfg["adapter_r"],
                      lora_r=cfg["lora_r"]).to(DEV)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck


# ----------------------------------------------------------------------------- benchmark
def time_loop(fn, X, B, rounds=7, warmup=3, total_n=2048):
    """Measure total wall ms/seq for a forward fn using interleaved rounds outside."""
    n = max(B * 4, total_n)
    n = ((n + B - 1) // B) * B
    idx = X[:n]
    ts = []
    for r in range(rounds):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, n, B):
            fn(idx[i:i + B])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0 / n)
    ts.sort()
    return float(np.median(ts)), ts


def event_timing(fn, runner, X, B, rounds=9, warmup=3):
    """For event-aware runners: returns per-round (tfo, tta, per-branch) in ms (wall-clock)."""
    cur = torch.cuda.current_stream()
    for _ in range(warmup):
        fn(X[:B], record_events=True)
        cur.synchronize()
    vals = []
    for r in range(rounds):
        cur.synchronize()
        t0 = time.perf_counter()
        fn(X[:B], record_events=True)
        tfo, tta, per = runner.last_elapsed(cur)
        wall = (time.perf_counter() - t0) * 1000.0
        vals.append({"tfo_ms": tfo, "tta_ms": tta, "wall_ms": wall, "per_branch_ms": per})
    return vals


def bench_one(model, ck, cfg, X, Bs, n_time=2048, rounds=5):
    variant = ck["variant"]; R = ck["R"]; seed = ck["seed"]
    serial = SerialEventRunner()
    stream = StreamRunner(3) if torch.cuda.is_available() else None
    stack = prepare_lora_stack(model) if variant == "lora" else None
    fns = {
        "serial": (lambda z: model(z)),
        "serial_evt": (lambda z, record_events=False: serial.forward(model, z, record_events)),
        "batched": ((lambda z: forward_lora_batched(model, z, stack)) if variant == "lora" else None),
    }
    fns["stream"] = (lambda z, record_events=False: stream.forward(model, z, record_events))
    # correctness check on a fixed batch
    chk = {}
    with torch.no_grad():
        idxc = X[:128]
        ref = model(idxc)
        for name, f in fns.items():
            if name in ("serial", "serial_evt") or f is None: continue
            if name == "batched":
                o = f(idxc)
            else:
                o = f(idxc, False)
                torch.cuda.synchronize()
            chk[name] = float(max((a - b).abs().max().item() for a, b in zip(ref, o)))
        # stream correctness must wait for stream results before compare
        if "stream" in fns:
            o = fns["stream"](idxc, False); torch.cuda.synchronize()
            chk["stream"] = float(max((a - b).abs().max().item() for a, b in zip(ref, o)))
    res = {"variant": variant, "R": R, "seed": seed, "n_params": model_params(model),
           "test_acc": ck.get("test_acc"), "max_abs_diff": chk, "timing": {}, "event_timing": {}}
    for B in Bs:
        # steady-state wall time; interleave methods within each round to control drift
        methods = ["serial", "stream"] + (["batched"] if variant == "lora" else [])
        ts = {m: [] for m in methods}
        for rnd in range(rounds):
            order = methods if rnd % 2 == 0 else methods[::-1]
            for m in order:
                f = fns[m]
                fn = (lambda z, m=m: f(z))
                if m == "serial": fn = lambda z: model(z)
                n = max(B * 4, 32 if B <= 4 else n_time); n = ((n + B - 1) // B) * B
                idx = X[:n]
                if rnd == 0:
                    for _ in range(3): fn(idx[:B])
                    if torch.cuda.is_available(): torch.cuda.synchronize()
                if torch.cuda.is_available(): torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(0, n, B): fn(idx[i:i + B])
                if torch.cuda.is_available(): torch.cuda.synchronize()
                ts[m].append((time.perf_counter() - t0) * 1000.0 / n)
        for m in methods:
            ts[m].sort()
            res["timing"].setdefault(f"B{B}", {})[m] = {"median_ms_per_seq": ts[m][len(ts[m]) // 2], "rounds": ts[m]}
        # event timing (TFO / TTA), one batch per round
        ev_methods = ["serial_evt", "stream"]
        ev = {m: [] for m in ev_methods}
        for rnd in range(5):
            order = ev_methods if rnd % 2 == 0 else ev_methods[::-1]
            for m in order:
                if m == "serial_evt":
                    vals = event_timing(fns["serial_evt"], serial, X, B, rounds=1, warmup=0)
                else:
                    vals = event_timing(fns["stream"], stream, X, B, rounds=1, warmup=0)
                ev[m].extend(vals)
        for m in ev_methods:
            tfo = float(np.median([v["tfo_ms"] for v in ev[m]]))
            tta = float(np.median([v["tta_ms"] for v in ev[m]]))
            wall = float(np.median([v["wall_ms"] for v in ev[m]]))
            res["event_timing"].setdefault(f"B{B}", {})[m] = {"tfo_ms": tfo, "tta_ms": tta, "wall_ms": wall, "n": len(ev[m])}
    return res


def aggregate_runs(runs, Bs):
    """Aggregate across seeds by (variant,R,B)."""
    agg = {}
    for r in runs:
        key = f"{r['variant']}_R{r['R']}"
        agg.setdefault(key, {"variant": r["variant"], "R": r["R"], "seeds": []})["seeds"].append(r)
    out = {}
    for key, g in agg.items():
        rr = {"variant": g["variant"], "R": g["R"], "n_seeds": len(g["seeds"]),
              "acc": {k: float(np.mean([s["test_acc"][k] for s in g["seeds"]])) for k in ("speak", "think", "act", "macro")},
              "params": int(np.mean([s["n_params"] for s in g["seeds"]])),
              "max_abs_diff": {k: float(max(s["max_abs_diff"].get(k, 0.0) for s in g["seeds"])) for k in ("stream", "batched")},
              "timing": {}, "event_timing": {}}
        for B in Bs:
            rr["timing"][f"B{B}"] = {}
            for m in g["seeds"][0]["timing"][f"B{B}"]:
                vals = [s["timing"][f"B{B}"][m]["median_ms_per_seq"] for s in g["seeds"]]
                rr["timing"][f"B{B}"][m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "per_seed": vals}
            rr["event_timing"][f"B{B}"] = {}
            for m in g["seeds"][0]["event_timing"][f"B{B}"]:
                tfo = [s["event_timing"][f"B{B}"][m]["tfo_ms"] for s in g["seeds"]]
                tta = [s["event_timing"][f"B{B}"][m]["tta_ms"] for s in g["seeds"]]
                rr["event_timing"][f"B{B}"][m] = {"tfo_mean": float(np.mean(tfo)), "tta_mean": float(np.mean(tta)),
                                                  "tfo_seeds": tfo, "tta_seeds": tta}
        out[key] = rr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="train,bench", help="train,bench")
    ap.add_argument("--variants", default="lora,full")
    ap.add_argument("--depths", default="6,8")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--trunk_layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--adapter_r", type=int, default=16)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--act_mode", default="think")
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_train", type=int, default=24000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--out_dir", default=str(HERE))
    ap.add_argument("--train_out", default=str(HERE / "fork_async_train.json"))
    ap.add_argument("--out", default=str(HERE / "fork_async_bench.json"))
    ap.add_argument("--bench_bs", default="1,32,128,512")
    ap.add_argument("--n_time", type=int, default=2048)
    args = ap.parse_args()
    cfg = vars(args)
    out_dir = Path(args.out_dir); out_dir.mkdir(exist_ok=True)
    variants = args.variants.split(","); depths = [int(x) for x in args.depths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    modes = args.mode.split(",")
    if "train" in modes:
        recs = []
        if os.path.exists(args.train_out):
            recs = json.load(open(args.train_out, encoding="utf-8"))
        for variant in variants:
            for R in depths:
                for seed in seeds:
                    exists = out_dir / f"fork_async_ckpt_{variant}_R{R}_s{seed}.pt"
                    if exists.exists():
                        ck = torch.load(exists, map_location="cpu", weights_only=False)
                        rec = {"variant": variant, "R": R, "seed": seed, "n_params": ck.get("n_params"),
                               "test_acc": ck.get("test_acc"), "ckpt": exists.name, "resumed": True}
                        print(f"[train] skip existing {exists.name}", flush=True)
                    else:
                        rec = train_fork(cfg, variant, R, seed, out_dir)
                    recs = [x for x in recs if not (x["variant"] == variant and x["R"] == R and x["seed"] == seed)]
                    recs.append(rec)
                    json.dump(recs, open(args.train_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", args.train_out)
    if "bench" in modes:
        Bs = [int(x) for x in args.bench_bs.split(",")]
        runs = []
        if os.path.exists(args.out):
            try: runs = json.load(open(args.out, encoding="utf-8")).get("runs", [])
            except Exception: runs = []
        Xte, Ste, The, Ate = gen_data(args.n_test, seed=202, act_mode=args.act_mode)
        Xtime, _, _, _ = gen_data(max(args.n_time, max(Bs) * 4), seed=999, act_mode=args.act_mode)
        for variant in variants:
            for R in depths:
                for seed in seeds:
                    path = out_dir / f"fork_async_ckpt_{variant}_R{R}_s{seed}.pt"
                    if not path.exists():
                        print("missing", path, flush=True); continue
                    model, ck = load_ckpt(path)
                    t0 = time.time()
                    r = bench_one(model, ck, cfg, Xtime, Bs, n_time=args.n_time, rounds=5)
                    r["bench_seconds"] = time.time() - t0
                    runs = [x for x in runs if not (x["variant"] == variant and x["R"] == R and x["seed"] == seed)]
                    runs.append(r)
                    print(f"[bench {variant} R{R} s{seed}] diff {r['max_abs_diff']} ok", flush=True)
                    for B in Bs:
                        tt = r["timing"][f"B{B}"]; ee = r["event_timing"][f"B{B}"]
                        print(f"  B{B}: " + " ".join(f"{k}={v['median_ms_per_seq']:.4f}" for k, v in tt.items()) +
                              f" | TFO serial={ee['serial_evt']['tfo_ms']:.3f} stream={ee.get('stream', {}).get('tfo_ms', float('nan')):.3f}" +
                              f" TTA serial={ee['serial_evt']['tta_ms']:.3f} stream={ee.get('stream', {}).get('tta_ms', float('nan')):.3f}", flush=True)
                    json.dump({"config": cfg, "runs": runs}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                    del model
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
        agg = aggregate_runs(runs, Bs)
        json.dump({"config": cfg, "aggregate": agg}, open(args.out.replace(".json", "_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", args.out, "and summary")


if __name__ == "__main__":
    main()

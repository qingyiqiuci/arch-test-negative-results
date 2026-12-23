"""#4 F4: heterogeneous branch depths (speak shallow 2 / act 4 / think 8, shared trunk + shared
branch blocks with per-branch LoRA r16) and true async-stream / staged execution timing.

Pre-registration: fork_more_prereg.md F4. Main config (only one): trunk 4 layers + shared branch
stack R=8 layers + per-branch LoRA r16; branch depths: speak 2, act 4, think 8 (total 6/8/12).
Training: #4d recipe (24k train seed101, act_mode=think, bs256, 1000 steps, 3 seeds 0/1/2).
Execution (same checkpoint):
  het_serial  : trunk then speak(2) -> act(4) -> think(8) serially;
  het_stream  : trunk once, 3 branches on 3 CUDA streams;
  het_batched : staged batch-vectorised: layers 0-1 on 3B (then speak head), layers 2-3 on 2B
                (act, think; then act head), layers 4-7 on B (think head);
  baselines   : homogeneous lora_serial / lora_batched R6 and R8 (#4d checkpoints), same process.
Timing: exclusive GPU only. Wall ms/seq B in {1,32,128,512} (5 interleaved rounds);
TTFB/TTA/TFO via CUDA events (5 rounds x 1 batch; TTFB measured from request start incl. trunk;
TFO from the fork point after trunk). Homogeneous lora_batched is synchronous: ttfb=tta=total.
Prereg verdicts: see aggregate_f4()/fork_more_prereg.md.
New checkpoints: fork_more_f4_ckpt_het_R8_s{seed}.pt (local). Output fork_more_f4.json.
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_exits import gen_data, model_params, block_lora
from fork_async import load_ckpt, prepare_lora_stack, forward_lora_batched, _branch_serial
from fork_more_model import ForkMoreModel, train_more, load_more_ckpt, set_seed
from latent_vs_cot import DEV

NAMES = ("speak", "think", "act")   # head / output order of ForkModel & ForkMoreModel
SPEAK, THINK, ACT = 0, 1, 2


def trunk_forward(model, idx):
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    for blk in model.trunk:
        x = blk(x)
    return x


def het_branch(model, x, b):
    z = x
    for i in range(model.branch_depths[b]):
        z = block_lora(model.branch[i], z, model.loras[b][i], model.n_heads, model.hd)
    return model.heads[b](z[:, -1])


def het_serial_raw(model, idx, results=None):
    x = trunk_forward(model, idx)
    outs = [None, None, None]
    for b in (SPEAK, THINK, ACT):   # serial order: speak -> act -> think
        outs[b] = het_branch(model, x, b)
    return outs


# ------------------------------------------------------------------ event runners
class _Ev:
    def __init__(self, n=3):
        self.start = torch.cuda.Event(enable_timing=True)
        self.fork = torch.cuda.Event(enable_timing=True)
        self.done = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
        self.done_idx = {SPEAK: 0, THINK: 1, ACT: 2}

    def record_elapsed(self, cur):
        cur.synchronize()
        done_ms = [self.start.elapsed_time(e) for e in self.done]
        return {"ttfb_ms": done_ms[self.done_idx[SPEAK]],
                "tta_ms": float(max(done_ms)),
                "tfo_fork_ms": self.fork.elapsed_time(self.done[self.done_idx[SPEAK]]),
                "tta_fork_ms": float(max(self.fork.elapsed_time(e) for e in self.done)),
                "trunk_ms": self.start.elapsed_time(self.fork),
                "done_ms": {"speak": done_ms[self.done_idx[SPEAK]], "act": done_ms[self.done_idx[ACT]], "think": done_ms[self.done_idx[THINK]]}}


class HetSerialRunner:
    def __init__(self):
        self.ev = _Ev(3)

    def forward(self, model, idx, record_events=False):
        cur = torch.cuda.current_stream()
        if record_events:
            self.ev.start.record(cur)
        x = trunk_forward(model, idx)
        if record_events:
            self.ev.fork.record(cur)
        outs = [None, None, None]
        for b in (SPEAK, THINK, ACT):
            outs[b] = het_branch(model, x, b)
            if record_events:
                self.ev.done[self.ev.done_idx[b]].record(cur)
        return outs

    def last_elapsed(self, cur):
        return self.ev.record_elapsed(cur)


class HetStreamRunner:
    def __init__(self, n=3):
        self.streams = [torch.cuda.Stream(device=DEV) for _ in range(n)]
        self.ev = _Ev(3)

    def forward(self, model, idx, record_events=False):
        cur = torch.cuda.current_stream()
        if record_events:
            self.ev.start.record(cur)
        x = trunk_forward(model, idx)
        if record_events:
            self.ev.fork.record(cur)
        outs = [None, None, None]
        for b in (SPEAK, THINK, ACT):
            s = self.streams[b]
            s.wait_stream(cur)
            if record_events:
                s.wait_event(self.ev.fork)
            with torch.cuda.stream(s):
                outs[b] = het_branch(model, x, b)
                if record_events:
                    self.ev.done[self.ev.done_idx[b]].record(s)
        for b in range(3):
            if record_events:
                cur.wait_event(self.ev.done[b])
            else:
                cur.wait_stream(self.streams[b])
        return outs

    def last_elapsed(self, cur):
        return self.ev.record_elapsed(cur)


def build_het_plan(model):
    """Stage plan for staged batch-3 vectorised het forward (ascending branch depth)."""
    depths = model.branch_depths
    order = sorted(range(3), key=lambda b: depths[b])
    plan = []; prev = 0
    for k in range(3):
        br = order[k:]
        d_end = depths[order[k]]
        layers = list(range(prev, d_end))
        stacks = []
        for i in layers:
            st = {}
            for name in ("qkv", "o", "fc1", "fc2"):
                A = torch.stack([getattr(model.loras[b][i], name + "_A").weight for b in br], 0)
                B = torch.stack([getattr(model.loras[b][i], name + "_B").weight * float(model.loras[b][i].scale) for b in br], 0)
                st[name] = (A, B)
            stacks.append(st)
        plan.append({"branches": br, "layers": layers, "stacks": stacks, "head_branch": order[k]})
        prev = d_end
    return plan


def _run_stage(model, xb, stage):
    nb, B, T, D = xb.shape
    BT = B * T
    H, hd = model.n_heads, model.hd
    for i, st in zip(stage["layers"], stage["stacks"]):
        blk = model.branch[i]
        A_qkv, B_qkv = st["qkv"]; A_o, B_o = st["o"]; A_f1, B_f1 = st["fc1"]; A_f2, B_f2 = st["fc2"]
        xf = xb.reshape(nb, BT, D)
        h = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.ln1.weight
        qkv = F.linear(h, blk.attn.qkv.weight, blk.attn.qkv.bias)
        qkv = qkv + torch.bmm(torch.bmm(h, A_qkv.transpose(1, 2)), B_qkv.transpose(1, 2))
        qkv = qkv.reshape(nb, B, T, 3 * D)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(nb, B, T, H, hd).transpose(2, 3)
        k = k.view(nb, B, T, H, hd).transpose(2, 3)
        v = v.view(nb, B, T, H, hd).transpose(2, 3)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(2, 3).contiguous().reshape(nb, BT, D)
        o = F.linear(a, blk.attn.o.weight, blk.attn.o.bias)
        o = o + torch.bmm(torch.bmm(a, A_o.transpose(1, 2)), B_o.transpose(1, 2))
        xb = xb + o.reshape(nb, B, T, D)
        xf = xb.reshape(nb, BT, D)
        h2 = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.ln2.weight
        f = F.linear(h2, blk.fc1.weight, blk.fc1.bias)
        f = f + torch.bmm(torch.bmm(h2, A_f1.transpose(1, 2)), B_f1.transpose(1, 2))
        f = F.silu(f)
        f2 = F.linear(f, blk.fc2.weight, blk.fc2.bias)
        f2 = f2 + torch.bmm(torch.bmm(f, A_f2.transpose(1, 2)), B_f2.transpose(1, 2))
        xb = xb + f2.reshape(nb, B, T, D)
    return xb


class HetBatchedRunner:
    def __init__(self, model):
        self.plan = build_het_plan(model)
        self.ev = _Ev(3)

    def forward(self, model, idx, record_events=False):
        cur = torch.cuda.current_stream()
        if record_events:
            self.ev.start.record(cur)
        x = trunk_forward(model, idx)
        if record_events:
            self.ev.fork.record(cur)
        B, T = idx.shape
        xb = x.unsqueeze(0).expand(3, -1, -1, -1).contiguous()
        outs = [None, None, None]
        for st in self.plan:
            xb = _run_stage(model, xb, st)
            hb = st["head_branch"]
            logits = model.heads[hb](xb[0][:, -1])
            outs[hb] = logits
            if record_events:
                self.ev.done[self.ev.done_idx[hb]].record(cur)
            xb = xb[1:].contiguous()
        return outs

    def last_elapsed(self, cur):
        return self.ev.record_elapsed(cur)


# homogeneous baselines with events (start before call; fork/ttfb semantics noted)
class HomSerialRunner:
    def __init__(self, model):
        self.model = model
        self.ev = _Ev(3)

    def forward(self, idx, record_events=False):
        cur = torch.cuda.current_stream()
        if record_events:
            self.ev.start.record(cur)
        x = trunk_forward(self.model, idx)
        if record_events:
            self.ev.fork.record(cur)
        outs = [None, None, None]
        for b in (SPEAK, THINK, ACT):
            outs[b] = _branch_serial(self.model, x, b)
            if record_events:
                self.ev.done[self.ev.done_idx[b]].record(cur)
        return outs

    def last_elapsed(self, cur):
        return self.ev.record_elapsed(cur)


class HomBatchedRunner:
    """Synchronous batch-3 vectorised LoRA forward: no output before the full forward ends,
    so TTFB = TTA = total forward (measured from request start)."""
    def __init__(self, model):
        self.model = model
        self.stack = prepare_lora_stack(model)
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)

    def forward(self, idx, record_events=False):
        cur = torch.cuda.current_stream()
        if record_events:
            self.start.record(cur)
        outs = forward_lora_batched(self.model, idx, self.stack)
        if record_events:
            self.end.record(cur)
        return outs

    def last_elapsed(self, cur):
        cur.synchronize()
        v = self.start.elapsed_time(self.end)
        return {"ttfb_ms": v, "tta_ms": v, "tfo_fork_ms": v, "tta_fork_ms": v, "trunk_ms": float("nan"),
                "done_ms": {"speak": v, "act": v, "think": v}}


# ------------------------------------------------------------------ timing
def wall_bench(methods, X, Bs, rounds=5, n_time=2048):
    """Interleaved wall-clock ms/seq; methods = {name: zero-arg fn(idx)}."""
    res = {}
    for B in Bs:
        n = max(B * 4, 32 if B <= 4 else n_time)
        n = ((n + B - 1) // B) * B
        idx = X[:n]
        ts = {m: [] for m in methods}
        for m, fn in methods.items():
            fn(idx[:B]); fn(idx[:B])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        for rnd in range(rounds):
            order = list(methods) if rnd % 2 == 0 else list(methods)[::-1]
            for m in order:
                fn = methods[m]
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(0, n, B):
                    fn(idx[i:i + B])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ts[m].append((time.perf_counter() - t0) * 1000.0 / n)
        block = {}
        for m in methods:
            v = sorted(ts[m])
            block[m] = {"median_ms_per_seq": v[len(v) // 2], "rounds": ts[m]}
        res[f"B{B}"] = block
    return res


def event_bench(runners, X, Bs, rounds=5):
    """Interleaved event timing (5 rounds x 1 batch). runners = {name: (runner, fn)}."""
    res = {}
    for B in Bs:
        idx = X[:B]
        ev = {m: [] for m in runners}
        # warmup
        for m, (runner, fn) in runners.items():
            fn(True); torch.cuda.synchronize()
        for rnd in range(rounds):
            order = list(runners) if rnd % 2 == 0 else list(runners)[::-1]
            for m in order:
                runner, fn = runners[m]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(True)
                e = runner.last_elapsed(torch.cuda.current_stream())
                wall = (time.perf_counter() - t0) * 1000.0
                e["wall_ms"] = wall
                ev[m].append(e)
        block = {}
        for m in runners:
            block[m] = {k: float(np.median([x[k] for x in ev[m]])) for k in ("ttfb_ms", "tta_ms", "tfo_fork_ms", "tta_fork_ms", "wall_ms")}
            block[m]["n"] = len(ev[m])
        res[f"B{B}"] = block
    return res


# ------------------------------------------------------------------ train
def train_het(seed, R, speak_d, act_d, think_d, out_dir, steps=1000, quiet=False):
    branch_depths = [speak_d, think_d, act_d]   # head order: speak, think, act
    rec = train_more(None, "lora", R, seed, out_dir, ckpt_prefix="fork_more_f4_ckpt", ckpt_tag=f"het_R{R}",
                     branch_depths=branch_depths, lora_r=16, steps=steps, act_mode="think",
                     n_train=24000, n_test=3000, bs=256, quiet=quiet)
    rec["depths"] = {"speak": speak_d, "act": act_d, "think": think_d}
    return rec


# ------------------------------------------------------------------ aggregate / verdicts
def _ms(vals):
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "per_seed": vals}


def aggregate_f4(runs, Bs):
    agg = {"quality": {}, "event": {}, "wall": {}, "correctness": {}, "verdict": {}}
    for model_key in ("het", "lora_R6", "lora_R8"):
        agg["quality"][model_key] = {}
        for k in ("speak", "think", "act", "macro"):
            agg["quality"][model_key][k] = _ms([r["quality"][model_key][k] for r in runs])
    # correctness maxima
    agg["correctness"] = {}
    for m in runs[0]["correctness"]:
        agg["correctness"][m] = float(max(r["correctness"][m]["max_abs_diff"] for r in runs))
    methods = list(runs[0]["wall"][f"B{Bs[0]}"].keys())
    ev_methods = list(runs[0]["event"][f"B{Bs[0]}"].keys())
    for B in Bs:
        agg["wall"][f"B{B}"] = {m: _ms([r["wall"][f"B{B}"][m]["median_ms_per_seq"] for r in runs]) for m in methods}
        agg["event"][f"B{B}"] = {m: {k: _ms([r["event"][f"B{B}"][m][k] for r in runs]) for k in ("ttfb_ms", "tta_ms", "tfo_fork_ms", "tta_fork_ms", "wall_ms") if k in runs[0]["event"][f"B{B}"][m]} for m in ev_methods}
    # verdicts
    v = {"quality_gate": {}}
    hq = agg["quality"]["het"]
    gate = {"speak": 0.995, "act": 0.980, "think": 0.985, "macro": 0.990}
    for k, g in gate.items():
        v["quality_gate"][k] = {"het": hq[k]["mean"], "threshold": g, "pass": bool(hq[k]["mean"] >= g)}
    v["quality_gate"]["all_pass"] = bool(all(x["pass"] for x in v["quality_gate"].values()))
    h4a = {}
    for B in Bs:
        e = agg["event"][f"B{B}"]
        het_names = [m for m in e if m.startswith("het_")]
        best_het = min(het_names, key=lambda m: e[m]["ttfb_ms"]["mean"])
        r8 = e["lora_batched_R8"]["ttfb_ms"]["mean"]; r6 = e["lora_batched_R6"]["ttfb_ms"]["mean"]
        h4a[f"B{B}"] = {"best_het_ttfb_method": best_het, "het_ttfb_ms": e[best_het]["ttfb_ms"]["mean"],
                        "lora_batched_R8_ttfb_ms": r8, "lora_batched_R6_ttfb_ms": r6,
                        "ratio_vs_R8": e[best_het]["ttfb_ms"]["mean"] / r8, "ratio_vs_R6": e[best_het]["ttfb_ms"]["mean"] / r6,
                        "pass_vs_R8_0.60": bool(e[best_het]["ttfb_ms"]["mean"] <= 0.60 * r8),
                        "pass_vs_R6_0.70": bool(e[best_het]["ttfb_ms"]["mean"] <= 0.70 * r6)}
    v["H4a_ttfb"] = h4a
    v["H4a_pass"] = bool(h4a.get("B1", {}).get("pass_vs_R8_0.60") and h4a.get("B1", {}).get("pass_vs_R6_0.70")
                         and h4a.get("B128", {}).get("pass_vs_R8_0.60") and h4a.get("B128", {}).get("pass_vs_R6_0.70"))
    h4b = {}
    n_pass = 0
    for B in Bs:
        w = agg["wall"][f"B{B}"]
        het_names = [m for m in w if m.startswith("het_")]
        best_het = min(het_names, key=lambda m: w[m]["mean"])
        r8 = w["lora_batched_R8"]["mean"]; r6 = w["lora_batched_R6"]["mean"]
        h4b[f"B{B}"] = {"best_het_method": best_het, "het_ms": w[best_het]["mean"], "lora_batched_R8_ms": r8, "lora_batched_R6_ms": r6,
                        "ratio_vs_R8": w[best_het]["mean"] / r8, "ratio_vs_R6": w[best_het]["mean"] / r6,
                        "pass_vs_R8_0.90": bool(w[best_het]["mean"] <= 0.90 * r8)}
        if B in (1, 32, 128) and w[best_het]["mean"] <= 0.90 * r8:
            n_pass += 1
    v["H4b_total_wall"] = h4b; v["H4b_pass"] = bool(n_pass >= 2)
    h4c = {}
    for B in Bs:
        w = agg["wall"][f"B{B}"]; e = agg["event"][f"B{B}"]
        h4c[f"B{B}"] = {"stream_over_serial_wall": w["het_stream"]["mean"] / w["het_serial"]["mean"],
                        "batched_over_serial_wall": w["het_batched"]["mean"] / w["het_serial"]["mean"],
                        "stream_over_serial_ttfb": e["het_stream"]["ttfb_ms"]["mean"] / e["het_serial"]["ttfb_ms"]["mean"],
                        "stream_over_batched_ttfb": e["het_stream"]["ttfb_ms"]["mean"] / e["het_batched"]["ttfb_ms"]["mean"],
                        "stream_over_batched_wall": w["het_stream"]["mean"] / w["het_batched"]["mean"]}
    v["H4c_stream_vs_serial"] = h4c
    v["H4c_stream_gain"] = bool(any(h4c[f"B{B}"]["stream_over_serial_wall"] <= 0.90 or h4c[f"B{B}"]["stream_over_serial_ttfb"] <= 0.90 for B in Bs))
    agg["verdict"] = v
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", help="train|bench|all")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--speak_depth", type=int, default=2)
    ap.add_argument("--act_depth", type=int, default=4)
    ap.add_argument("--think_depth", type=int, default=8)
    ap.add_argument("--bench_bs", default="1,32,128,512")
    ap.add_argument("--ev_bs", default="1,32,128,512")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--n_time", type=int, default=2048)
    ap.add_argument("--train_out", default=str(HERE / "fork_more_f4_train.json"))
    ap.add_argument("--out", default=str(HERE / "fork_more_f4.json"))
    ap.add_argument("--only_seeds", default="", help="bench only these seeds (comma sep); default all --seeds")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    Bs = [int(x) for x in args.bench_bs.split(",")]
    ev_bs = [int(x) for x in args.ev_bs.split(",")]
    modes = args.mode
    if "train" in modes or "all" in modes:
        recs = []
        if os.path.exists(args.train_out):
            try: recs = json.load(open(args.train_out, encoding="utf-8"))
            except Exception: recs = []
        for seed in seeds:
            tag = f"het_R{args.R}_s{seed}"
            ckpt = HERE / f"fork_more_f4_ckpt_{tag}.pt"
            if ckpt.exists() and any(x.get("seed") == seed and x.get("R") == args.R for x in recs):
                print(f"[F4 train] skip existing {ckpt.name}", flush=True); continue
            rec = train_het(seed, args.R, args.speak_depth, args.act_depth, args.think_depth, str(HERE))
            recs = [x for x in recs if not (x.get("seed") == seed and x.get("R") == args.R)]
            recs.append(rec)
            json.dump(recs, open(args.train_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("saved", args.train_out, flush=True)
    if "bench" not in modes and "all" not in modes:
        return
    out = {"config": vars(args), "runs": [], "aggregate": {}}
    if os.path.exists(args.out):
        try:
            old = json.load(open(args.out, encoding="utf-8"))
            if old.get("config", {}).get("seeds") == args.seeds and old.get("runs"):
                out = old; out["config"] = vars(args)
                if args.only_seeds:
                    keep = {int(x) for x in args.only_seeds.split(",")}
                    out["runs"] = [r for r in out["runs"] if r["seed"] not in keep]
        except Exception:
            pass
    Xtime, _, _, _ = gen_data(max(args.n_time, max(Bs) * 4, 512), seed=999, act_mode="think")
    bench_seeds = [int(x) for x in args.only_seeds.split(",")] if args.only_seeds else seeds
    for seed in bench_seeds:
        t0 = time.time()
        het_path = HERE / f"fork_more_f4_ckpt_het_R{args.R}_s{seed}.pt"
        hom6 = HERE / f"fork_async_ckpt_lora_R6_s{seed}.pt"
        hom8 = HERE / f"fork_async_ckpt_lora_R8_s{seed}.pt"
        if not (het_path.exists() and hom6.exists() and hom8.exists()):
            print("missing ckpt(s)", het_path, hom6, hom8, flush=True); continue
        het, het_ck = load_more_ckpt(het_path)
        m6, ck6 = load_ckpt(hom6); m8, ck8 = load_ckpt(hom8)
        for m in (het, m6, m8):
            m.eval()
        # quality (full 3k test)
        Xte, Ste, The, Ate = gen_data(3000, seed=202, act_mode="think")
        Ys = (Ste, The, Ate)
        from fork_more_model import _eval
        with torch.no_grad():
            q = {}
            for key, m in (("het", het), ("lora_R6", m6), ("lora_R8", m8)):
                accs, _, _ = _eval(m, Xte, Ys)
                q[key] = accs
        # correctness vs references
        with torch.no_grad():
            idxc = Xtime[:128].long()
            ref_het = [t.detach().clone() for t in het(idxc)]
            ref6 = [t.detach().clone() for t in m6(idxc)]
            ref8 = [t.detach().clone() for t in m8(idxc)]
            cs = {}
            o = het_serial_raw(het, idxc); torch.cuda.synchronize()
            cs["het_serial"] = {"max_abs_diff": float(max((a.float() - b.float()).abs().max().item() for a, b in zip(ref_het, o))), "ok": True}
            for name, o, ref in (("het_stream", HetStreamRunner().forward(het, idxc, False), ref_het),
                                 ("het_batched", HetBatchedRunner(het).forward(het, idxc, False), ref_het),
                                 ("lora_batched_R6", forward_lora_batched(m6, idxc, prepare_lora_stack(m6)), ref6),
                                 ("lora_batched_R8", forward_lora_batched(m8, idxc, prepare_lora_stack(m8)), ref8)):
                torch.cuda.synchronize()
                cs[name] = {"max_abs_diff": float(max((a.float() - b.float()).abs().max().item() for a, b in zip(ref, o))), "ok": True}
            for k in cs:
                cs[k]["ok"] = bool(cs[k]["max_abs_diff"] < 1e-3)
        print(f"[F4 s{seed}] quality het {q['het']} | lora_R6 {q['lora_R6']} | lora_R8 {q['lora_R8']}", flush=True)
        print(f"[F4 s{seed}] correctness " + " ".join(f"{k}={v['max_abs_diff']:.2e}" for k, v in cs.items()), flush=True)
        # runners
        hs = HetSerialRunner(); hst = HetStreamRunner(); hb = HetBatchedRunner(het)
        h6s = HomSerialRunner(m6); h6b = HomBatchedRunner(m6)
        h8s = HomSerialRunner(m8); h8b = HomBatchedRunner(m8)
        ev_specs = {
            "het_serial": (hs, lambda idx, rec: hs.forward(het, idx, rec)),
            "het_stream": (hst, lambda idx, rec: hst.forward(het, idx, rec)),
            "het_batched": (hb, lambda idx, rec: hb.forward(het, idx, rec)),
            "lora_serial_R6": (h6s, lambda idx, rec: h6s.forward(idx, rec)),
            "lora_batched_R6": (h6b, lambda idx, rec: h6b.forward(idx, rec)),
            "lora_serial_R8": (h8s, lambda idx, rec: h8s.forward(idx, rec)),
            "lora_batched_R8": (h8b, lambda idx, rec: h8b.forward(idx, rec)),
        }
        ev = _event_bench(ev_specs, Xtime, ev_bs, rounds=args.rounds)
        # wall methods
        stack6 = prepare_lora_stack(m6); stack8 = prepare_lora_stack(m8)
        wmeth = {
            "het_serial": lambda z: het_serial_raw(het, z),
            "het_stream": lambda z: hst.forward(het, z, False),
            "het_batched": lambda z: hb.forward(het, z, False),
            "lora_serial_R6": lambda z: m6(z),
            "lora_batched_R6": lambda z: forward_lora_batched(m6, z, stack6),
            "lora_serial_R8": lambda z: m8(z),
            "lora_batched_R8": lambda z: forward_lora_batched(m8, z, stack8),
        }
        with torch.no_grad():
            wall = wall_bench(wmeth, Xtime, Bs, rounds=args.rounds, n_time=args.n_time)
        for B in Bs:
            print(f"[F4 s{seed}] wall B{B}: " + " ".join(f"{m}={v['median_ms_per_seq']:.4f}" for m, v in wall[f"B{B}"].items()), flush=True)
        for B in ev_bs:
            e = ev[f"B{B}"]
            print(f"[F4 s{seed}] event B{B}: " + " | ".join(f"{m} ttfb={v['ttfb_ms']:.3f} tta={v['tta_ms']:.3f}" for m, v in e.items()), flush=True)
        rec = {"seed": seed, "R": args.R, "depths": {"speak": args.speak_depth, "act": args.act_depth, "think": args.think_depth},
               "quality": q, "correctness": cs, "event": ev, "wall": wall, "seconds": time.time() - t0,
               "het_params": int(model_params(het)), "lora_R6_params": int(model_params(m6)), "lora_R8_params": int(model_params(m8))}
        out["runs"] = [r for r in out["runs"] if r["seed"] != seed]
        out["runs"].append(rec)
        out["runs"] = sorted(out["runs"], key=lambda r: r["seed"])
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        del het, m6, m8
        torch.cuda.empty_cache()
    if out["runs"] and len(out["runs"]) == len(seeds):
        out["aggregate"] = aggregate_f4(out["runs"], Bs)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        v = out["aggregate"]["verdict"]
        print("=== F4 verdict ===", flush=True)
        print(json.dumps({k: v[k] for k in ("quality_gate", "H4a_pass", "H4b_pass", "H4c_stream_gain")}, ensure_ascii=False, indent=1), flush=True)
    print("saved", args.out, flush=True)


def _event_bench(specs, X, Bs, rounds=5):
    """specs: {name: (runner, fn(idx, record_events)->outs)}; interleaved event timing."""
    res = {}
    for B in Bs:
        idx = X[:B]
        ev = {m: [] for m in specs}
        for m, (runner, fn) in specs.items():
            fn(idx, True); torch.cuda.synchronize()
        for rnd in range(rounds):
            order = list(specs) if rnd % 2 == 0 else list(specs)[::-1]
            for m in order:
                runner, fn = specs[m]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(idx, True)
                e = runner.last_elapsed(torch.cuda.current_stream())
                wall = (time.perf_counter() - t0) * 1000.0
                e["wall_ms"] = wall
                ev[m].append(e)
        block = {}
        for m in specs:
            block[m] = {k: float(np.median([x[k] for x in ev[m]])) for k in ("ttfb_ms", "tta_ms", "tfo_fork_ms", "tta_fork_ms", "wall_ms")}
            block[m]["n"] = len(ev[m])
            block[m]["per_round"] = [{k: x[k] for k in ("ttfb_ms", "tta_ms", "tfo_fork_ms", "tta_fork_ms", "wall_ms")} for x in ev[m]]
        res[f"B{B}"] = block
    return res


if __name__ == "__main__":
    main()

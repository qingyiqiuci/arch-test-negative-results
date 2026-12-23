"""#4 F1: fair wall-clock comparison of full vs LoRA after giving full the SAME
engineering optimisations: (a) batch-3 grouped/batched forward with per-branch stacked
weights (`full_batched`, mirrors `lora_batched`), (b) torch.compile (inductor) of
full_serial / full_batched; and sym. compiled LoRA variants.

Pre-registration: see fork_more_prereg.md F1 (written before running). Summary:
  * same #4d checkpoints fork_async_ckpt_{lora,full}_R{6,8}_s{0,1,2}.pt;
  * B in {1,32,128,512}; 5 interleaved rounds per B per method; median ms/seq per seed;
    report 3-seed mean+-sd; exclusive GPU only.
  * per B: "LoRA still has an advantage" iff lora_batched <= 0.90 x best_full;
            "reversal (full faster)" iff best_full <= 0.90 x lora_batched;
            else "parity (+-10%)".
  * correctness: max abs logit diff vs the serial reference must be < 1e-3.
Run modes: --mode correct (correctness + compile smoke only) | bench | both.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

# Triton on Windows decodes env values as UTF-8; torchinductor's default cache dir
# contains the non-ASCII Windows user name. Pin ASCII cache dirs BEFORE importing torch.
_tmp = os.environ.get("TEMP") or os.environ.get("TMP") or r"C:\Temp"
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(_tmp, "triton_cache_fork"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(_tmp, "torchinductor_fork"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_async import load_ckpt, prepare_lora_stack, forward_lora_batched
from fork_exits import gen_data, model_params
from latent_vs_cot import DEV

EPS = 1e-6


# ------------------------------------------------------------------ full batched forward
def prepare_full_stack(model):
    """Stack per-branch full weights so the 3 branches can run as one grouped batch."""
    stack = []
    for i in range(model.R):
        s = {}
        s["ln1_w"] = torch.stack([model.branches[b][i].ln1.weight for b in range(3)], 0)          # (3,D)
        s["qkv_W"] = torch.stack([model.branches[b][i].attn.qkv.weight for b in range(3)], 0)     # (3,3D,D)
        s["qkv_b"] = torch.stack([model.branches[b][i].attn.qkv.bias for b in range(3)], 0)       # (3,3D)
        s["o_W"] = torch.stack([model.branches[b][i].attn.o.weight for b in range(3)], 0)         # (3,D,D)
        s["o_b"] = torch.stack([model.branches[b][i].attn.o.bias for b in range(3)], 0)           # (3,D)
        s["ln2_w"] = torch.stack([model.branches[b][i].ln2.weight for b in range(3)], 0)          # (3,D)
        s["fc1_W"] = torch.stack([model.branches[b][i].fc1.weight for b in range(3)], 0)          # (3,dff,D)
        s["fc1_b"] = torch.stack([model.branches[b][i].fc1.bias for b in range(3)], 0)            # (3,dff)
        s["fc2_W"] = torch.stack([model.branches[b][i].fc2.weight for b in range(3)], 0)          # (3,D,dff)
        s["fc2_b"] = torch.stack([model.branches[b][i].fc2.bias for b in range(3)], 0)            # (3,D)
        stack.append(s)
    return stack


def _rmsnorm(x, w):
    # x: (3, N, D); w: (3, D)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w[:, None, :]


def forward_full_batched(model, idx, stack=None):
    """Same math as 3 independent full branches; batch-3 grouped GEMMs + one SDPA(3B).

    Per layer: 1 bmm for qkv, 1 SDPA over 3B, 1 bmm for o, 1 bmm for fc1, 1 bmm for fc2
    (vs 3 separate linears / 3 SDPAs / 3 Python loop iterations in full_serial).
    """
    if stack is None:
        stack = prepare_full_stack(model)
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]   # (B,T,D)
    for blk in model.trunk:
        x = blk(x)
    D = model.emb.embedding_dim
    H, hd = model.n_heads, model.hd
    BT = B * T
    x3 = x.unsqueeze(0).expand(3, -1, -1, -1).contiguous()                     # (3,B,T,D)
    for i, s in enumerate(stack):
        h = _rmsnorm(x3.reshape(3, BT, D), s["ln1_w"])
        qkv = torch.bmm(h, s["qkv_W"].transpose(1, 2)) + s["qkv_b"][:, None, :]
        qkv = qkv.reshape(3, B, T, 3 * D)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(3, B, T, H, hd).transpose(2, 3)
        k = k.view(3, B, T, H, hd).transpose(2, 3)
        v = v.view(3, B, T, H, hd).transpose(2, 3)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(2, 3).contiguous().reshape(3, BT, D)
        o = torch.bmm(a, s["o_W"].transpose(1, 2)) + s["o_b"][:, None, :]
        x3 = x3 + o.reshape(3, B, T, D)
        h2 = _rmsnorm(x3.reshape(3, BT, D), s["ln2_w"])
        f = torch.bmm(h2, s["fc1_W"].transpose(1, 2)) + s["fc1_b"][:, None, :]
        f = F.silu(f)
        f2 = torch.bmm(f, s["fc2_W"].transpose(1, 2)) + s["fc2_b"][:, None, :]
        x3 = x3 + f2.reshape(3, B, T, D)
    last = x3[:, :, -1, :]
    return [F.linear(last[b], model.heads[b].weight, model.heads[b].bias) for b in range(3)]


# ------------------------------------------------------------------ compilable LoRA forwards
# On this Windows box torch.compile(inductor) of the existing nn.Module LoRA path falls back to
# CPU C++ codegen ("Compiler: cl is not found") whenever a Python float (lora.scale / list
# element / default arg) enters the traced graph (Dynamo lifts it as a CPU scalar). Folding the
# LoRA scale into copies of the B weights removes the float multiply from the traced graph;
# these functions are numerically identical to ForkModel.forward(lora) / forward_lora_batched
# (max diff checked against the original serial reference, tolerance 1e-3).
def _folded_lora(model):
    """Per-branch list of scale-folded LoRA weight dicts (B weights pre-multiplied by scale)."""
    folded = []
    for b in range(3):
        fb = []
        for l in model.loras[b]:
            s = float(l.scale)
            fb.append({"A_qkv": l.qkv_A.weight, "B_qkv": l.qkv_B.weight * s,
                       "A_o": l.o_A.weight, "B_o": l.o_B.weight * s,
                       "A_f1": l.fc1_A.weight, "B_f1": l.fc1_B.weight * s,
                       "A_f2": l.fc2_A.weight, "B_f2": l.fc2_B.weight * s})
        folded.append(fb)
    return folded


def _lora_delta(h, A, B):
    return F.linear(F.linear(h, A), B)


def _block_lora_f(blk, x, w, n_heads, hd):
    B, L, D = x.shape
    h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.ln1.weight
    qkv = blk.attn.qkv(h) + _lora_delta(h, w["A_qkv"], w["B_qkv"])
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(B, L, n_heads, hd).transpose(1, 2)
    k = k.view(B, L, n_heads, hd).transpose(1, 2)
    v = v.view(B, L, n_heads, hd).transpose(1, 2)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).contiguous().view(B, L, D)
    o = blk.attn.o(a) + _lora_delta(a, w["A_o"], w["B_o"])
    x = x + o
    h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.ln2.weight
    f = blk.fc1(h2) + _lora_delta(h2, w["A_f1"], w["B_f1"])
    f = F.silu(f)
    f = blk.fc2(f) + _lora_delta(f, w["A_f2"], w["B_f2"])
    return x + f


def forward_lora_serial_f(model, idx, folded=None):
    if folded is None:
        folded = _folded_lora(model)
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    for blk in model.trunk:
        x = blk(x)
    outs = []
    for b in range(3):
        z = x
        for i, blk in enumerate(model.branch):
            z = _block_lora_f(blk, z, folded[b][i], model.n_heads, model.hd)
        outs.append(model.heads[b](z[:, -1]))
    return outs


def prepare_lora_stack_scaled(model):
    """Like fork_async.prepare_lora_stack but with LoRA B weights pre-multiplied by scale."""
    stack = []
    for i in range(model.R):
        layer = {}
        for name in ("qkv", "o", "fc1", "fc2"):
            A = torch.stack([getattr(model.loras[b][i], name + "_A").weight for b in range(3)], 0)
            B = torch.stack([getattr(model.loras[b][i], name + "_B").weight * float(model.loras[b][i].scale)
                             for b in range(3)], 0)
            layer[name] = (A, B)
        stack.append(layer)
    return stack


def forward_lora_batched_f(model, idx, stack):
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    for blk in model.trunk:
        x = blk(x)
    x3 = x.unsqueeze(0).expand(3, -1, -1, -1).contiguous()
    D = model.emb.embedding_dim
    BT = B * T
    H, hd = model.n_heads, model.hd
    for i, blk in enumerate(model.branch):
        A_qkv, B_qkv = stack[i]["qkv"]; A_o, B_o = stack[i]["o"]
        A_f1, B_f1 = stack[i]["fc1"]; A_f2, B_f2 = stack[i]["fc2"]
        xf = x3.reshape(3, BT, D)
        h = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.ln1.weight
        qkv = F.linear(h, blk.attn.qkv.weight, blk.attn.qkv.bias)
        qkv = qkv + torch.bmm(torch.bmm(h, A_qkv.transpose(1, 2)), B_qkv.transpose(1, 2))
        qkv = qkv.reshape(3, B, T, 3 * D)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(3, B, T, H, hd).transpose(2, 3)
        k = k.view(3, B, T, H, hd).transpose(2, 3)
        v = v.view(3, B, T, H, hd).transpose(2, 3)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(2, 3).contiguous().reshape(3, BT, D)
        o = F.linear(a, blk.attn.o.weight, blk.attn.o.bias)
        o = o + torch.bmm(torch.bmm(a, A_o.transpose(1, 2)), B_o.transpose(1, 2))
        x3 = x3 + o.reshape(3, B, T, D)
        xf = x3.reshape(3, BT, D)
        h2 = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * blk.ln2.weight
        f = F.linear(h2, blk.fc1.weight, blk.fc1.bias)
        f = f + torch.bmm(torch.bmm(h2, A_f1.transpose(1, 2)), B_f1.transpose(1, 2))
        f = F.silu(f)
        f2 = F.linear(f, blk.fc2.weight, blk.fc2.bias)
        f2 = f2 + torch.bmm(torch.bmm(f, A_f2.transpose(1, 2)), B_f2.transpose(1, 2))
        x3 = x3 + f2.reshape(3, B, T, D)
    last = x3[:, :, -1, :]
    return [F.linear(last[b], model.heads[b].weight, model.heads[b].bias) for b in range(3)]


# ------------------------------------------------------------------ method construction
def _compile(fn, mode):
    kw = {}
    if mode and mode != "default":
        kw["mode"] = mode
    # dynamic=True: one graph handles all batch sizes B (avoids 4 recompiles / round).
    return torch.compile(fn, dynamic=True, **kw)


def build_methods(model, ck, compile_mode="default", compile_methods=("full_compiled", "full_batched_compiled",
                                                                      "lora_compiled", "lora_batched_compiled")):
    """Return {name: zero-arg fn(idx)->list[3 logits]} and {name: compile error str}."""
    variant = ck["variant"]
    fns, errs = {}, {}
    compiled_cache = {}

    def maybe_compile(name, base_fn):
        if name not in compile_methods:
            return
        try:
            t0 = time.time()
            cf = _compile(base_fn, compile_mode)
            cf(torch.zeros(1, 18, dtype=torch.long, device=DEV))   # trigger compile (dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            compiled_cache[name] = time.time() - t0
            fns[name] = cf
        except Exception as e:  # noqa
            errs[name] = f"{type(e).__name__}: {e}"
            print(f"[compile-fail] {name}: {errs[name][:300]}", flush=True)

    if variant == "full":
        stack = prepare_full_stack(model)
        fns["full_serial"] = lambda z: model(z)
        fns["full_batched"] = lambda z: forward_full_batched(model, z, stack)
        maybe_compile("full_compiled", lambda z: model(z))
        maybe_compile("full_batched_compiled", lambda z: forward_full_batched(model, z, stack))
    elif variant == "lora":
        stack = prepare_lora_stack(model)
        folded = _folded_lora(model)
        sstack = prepare_lora_stack_scaled(model)
        fns["lora_serial"] = lambda z: model(z)
        fns["lora_batched"] = lambda z: forward_lora_batched(model, z, stack)
        maybe_compile("lora_compiled", lambda z: forward_lora_serial_f(model, z, folded))
        maybe_compile("lora_batched_compiled", lambda z: forward_lora_batched_f(model, z, sstack))
    else:
        raise ValueError(variant)
    return fns, errs, compiled_cache


def correctness(fns, X, n=128):
    idx = X[:n]
    ref_name = "full_serial" if "full_serial" in fns else "lora_serial"
    with torch.no_grad():
        ref = [t.detach().clone() for t in fns[ref_name](idx)]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out = {}
        for name, fn in fns.items():
            if name == ref_name:
                continue
            try:
                o = fn(idx)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                d = float(max((a.float() - b.float()).abs().max().item() for a, b in zip(ref, o)))
                out[name] = {"max_abs_diff": d, "ok": bool(d < 1e-3)}
            except Exception as e:  # noqa
                out[name] = {"error": f"{type(e).__name__}: {e}", "ok": False}
        out[ref_name] = {"max_abs_diff": 0.0, "ok": True}
    return out


def bench_methods(fns, X, Bs, rounds=5, n_time=2048):
    """Interleaved rounds per B; returns {B: {method: {median_ms_per_seq, rounds}}}."""
    res = {}
    for B in Bs:
        n = max(B * 4, 32 if B <= 4 else n_time)
        n = ((n + B - 1) // B) * B
        idx = X[:n]
        ts = {m: [] for m in fns}
        # warmup / compile per method
        for m, fn in fns.items():
            with torch.no_grad():
                fn(idx[:B]); fn(idx[:B])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        for rnd in range(rounds):
            order = list(fns) if rnd % 2 == 0 else list(fns)[::-1]
            for m in order:
                fn = fns[m]
                with torch.no_grad():
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for i in range(0, n, B):
                        fn(idx[i:i + B])
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0 / n
                ts[m].append(float(dt))
        block = {}
        for m in fns:
            v = sorted(ts[m])
            block[m] = {"median_ms_per_seq": v[len(v) // 2], "rounds": ts[m]}
        res[f"B{B}"] = block
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="correct")
    ap.add_argument("--ckpt_dir", default=str(HERE))
    ap.add_argument("--variants", default="full,lora")
    ap.add_argument("--depths", default="6,8")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--bench_bs", default="1,32,128,512")
    ap.add_argument("--n_time", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--compile_mode", default="default")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--out", default=str(HERE / "fork_more_f1.json"))
    args = ap.parse_args()
    Bs = [int(x) for x in args.bench_bs.split(",")]
    variants = args.variants.split(","); depths = [int(x) for x in args.depths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    compile_methods = () if args.no_compile else ("full_compiled", "full_batched_compiled",
                                                  "lora_compiled", "lora_batched_compiled")
    out = {"config": vars(args), "runs": [], "checks": {}}
    if os.path.exists(args.out) and args.mode == "bench":
        try:
            out = json.load(open(args.out, encoding="utf-8"))
            out["config"] = vars(args)
        except Exception:
            pass
    Xtime, _, _, _ = gen_data(max(args.n_time, max(Bs) * 4), seed=999, act_mode="think")
    for variant in variants:
        for R in depths:
            for seed in seeds:
                path = Path(args.ckpt_dir) / f"fork_async_ckpt_{variant}_R{R}_s{seed}.pt"
                if not path.exists():
                    print("missing", path, flush=True); continue
                model, ck = load_ckpt(path)
                t0 = time.time()
                fns, errs, comp_secs = build_methods(model, ck, args.compile_mode, compile_methods)
                P = model_params(model)
                with torch.no_grad():
                    chk = correctness(fns, Xtime, n=128)
                print(f"[F1 {variant} R{R} s{seed}] params {P} compile {comp_secs} errs {errs}", flush=True)
                print("   diff", {k: (round(v['max_abs_diff'], 8) if 'max_abs_diff' in v else v['error']) for k, v in chk.items()}, flush=True)
                rec = {"variant": variant, "R": R, "seed": seed, "n_params": P,
                       "test_acc": ck.get("test_acc"), "compile_seconds": comp_secs,
                       "compile_errors": errs, "correctness": chk, "timing": {}, "compile_time": time.time() - t0}
                if args.mode in ("bench", "both"):
                    with torch.no_grad():
                        tm = bench_methods(fns, Xtime, Bs, rounds=args.rounds, n_time=args.n_time)
                    rec["timing"] = tm
                    for B in Bs:
                        print(f"   B{B}: " + " ".join(f"{m}={v['median_ms_per_seq']:.4f}" for m, v in tm[f"B{B}"].items()), flush=True)
                rec["bench_seconds"] = time.time() - t0
                out["runs"] = [x for x in out["runs"] if not (x["variant"] == variant and x["R"] == R and x["seed"] == seed)]
                out["runs"].append(rec)
                json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                del model, fns
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    # aggregate + classification
    if out["runs"] and all("timing" in r and r["timing"] for r in out["runs"]):
        agg = aggregate_f1(out["runs"], Bs)
        out["aggregate"] = agg
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out, flush=True)
    if "aggregate" in out:
        print(json.dumps(out["aggregate"].get("verdict", {}), ensure_ascii=False, indent=1))


def aggregate_f1(runs, Bs):
    """3-seed mean+-sd per (variant,R,method,B); per-B verdict vs prereg criteria."""
    groups = {}
    for r in runs:
        groups.setdefault(f"{r['variant']}_R{r['R']}", []).append(r)
    agg = {"by_group": {}, "verdict": {}}
    for key, rs in groups.items():
        variant = rs[0]["variant"]; R = rs[0]["R"]
        methods = list(rs[0]["timing"][f"B{Bs[0]}"].keys())
        g = {"variant": variant, "R": R, "n_seeds": len(rs),
             "acc": {k: {"mean": float(np.mean([s["test_acc"][k] for s in rs])),
                         "sd": float(np.std([s["test_acc"][k] for s in rs], ddof=1)) if len(rs) > 1 else 0.0}
                     for k in ("speak", "think", "act", "macro")},
             "max_abs_diff": {m: max(s["correctness"].get(m, {}).get("max_abs_diff", float("nan")) for s in rs) for m in methods},
             "timing": {}, "compile_seconds": {}}
        for m in methods:
            g["compile_seconds"][m] = float(np.mean([s["compile_seconds"].get(m, 0.0) for s in rs]))
        for B in Bs:
            g["timing"][f"B{B}"] = {}
            for m in methods:
                vals = [s["timing"][f"B{B}"][m]["median_ms_per_seq"] for s in rs]
                g["timing"][f"B{B}"][m] = {"mean": float(np.mean(vals)),
                                           "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                           "per_seed": vals}
        agg["by_group"][key] = g
    # verdicts for each R: need both full & lora groups
    for R in sorted({g["R"] for g in agg["by_group"].values()}):
        fk, lk = f"full_R{R}", f"lora_R{R}"
        if fk not in agg["by_group"] or lk not in agg["by_group"]:
            continue
        fg, lg = agg["by_group"][fk], agg["by_group"][lk]
        v = {}
        for B in Bs:
            full_methods = {m: x["mean"] for m, x in fg["timing"][f"B{B}"].items()}
            lora_methods = {m: x["mean"] for m, x in lg["timing"][f"B{B}"].items()}
            best_full_name = min(full_methods, key=full_methods.get)
            best_full = full_methods[best_full_name]
            lora_b = lora_methods["lora_batched"]
            best_lora_name = min(lora_methods, key=lora_methods.get)
            best_lora = lora_methods[best_lora_name]
            ratio_lb_bf = lora_b / best_full
            if ratio_lb_bf <= 0.90:
                label = "LoRA_advantage"
            elif best_full / lora_b <= 0.90:
                label = "reversal_full_faster"
            else:
                label = "parity"
            v[f"B{B}"] = {
                "best_full": best_full_name, "best_full_ms": best_full,
                "lora_batched_ms": lora_b, "lora_best": best_lora_name, "lora_best_ms": best_lora,
                "full_serial_ms": full_methods.get("full_serial"),
                "ratio_lora_batched_over_best_full": ratio_lb_bf,
                "ratio_best_full_over_lora_batched": best_full / lora_b,
                "speedup_best_full_vs_full_serial": full_methods.get("full_serial", float("nan")) / best_full,
                "speedup_lora_batched_vs_full_serial": full_methods.get("full_serial", float("nan")) / lora_b,
                "label": label,
            }
        primary = [v[f"B{B}"]["label"] for B in Bs if B in (1, 32, 128)]
        n_adv = sum(1 for x in primary if x == "LoRA_advantage")
        n_rev = sum(1 for x in primary if x == "reversal_full_faster")
        if n_adv >= 2:
            overall = "fair_optimisation_LoRA_still_faster"
        elif n_rev >= 2:
            overall = "reversal_full_faster"
        else:
            overall = "LoRA_advantage_gone_or_parity"
        agg["verdict"][f"R{R}"] = {"per_B": v, "overall_B1_32_128": overall,
                                   "n_LoRA_advantage": n_adv, "n_reversal": n_rev}
    return agg


if __name__ == "__main__":
    main()

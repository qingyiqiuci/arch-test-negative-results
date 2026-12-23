"""#5e E3 (optional, narrow): ONE fused Triton kernel for the active-only MLP.

Scope: only #5d scaled EarlyExitLM (T=64, L=10, d=256, d_ff=1024, 8 heads) and
exit_scaled_s{0,1,2}.pt. `fused_mlp_triton` replaces only the active-token MLP:
  x + fc2(silu(fc1(rmsnorm(x)*ln_w)))   [RMSNorm: x*rsqrt(mean(x^2)+eps)*ln_w]
Attention, projected K/V for exited tokens, exit-head rules, threshold/logits are
copied exactly from early_exit_d_compile.forward_active_v2. One kernel, not a full
fused graph; toy/setup-specific, no claims about real LLMs.
Kernel: BLOCK_M=32 active rows/program, loop over d_ff in BLOCK_FF=32 chunks,
fp32 tl.dot(input_precision="ieee"); coalesced weight tiles loaded [BFF,D]/[D,BFF]
then tl.trans; rows beyond na masked; na=0 returns empty without launching. CUDA
only; compiled by Triton on first call; no torch.compile.
Stages: check = kernel vs PyTorch MLP over several na (incl. 0/non-multiples) and
forward_active_v2_triton vs eager forward_active_v2 on gen_lm(n_test,T=64,seed=202)
per seed (logits, argmax, eval acc, exit-layer match). bench = correctness-gated
interleaved timing (eager_full, eager_active_v2, active_v2_triton; B=64/128, T=64,
thr=0.5) plus kernel-vs-PyTorch-MLP microbench on active-row counts; check runs
first as gate. Errors/mismatches are caught and saved as status "failed"/"invalid"
in early_exit_more_triton.json; invalid/failed seeds are never timed as valid;
the script exits 0 after saving JSON.
"""
import argparse, json, math, os, sys, traceback
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from early_exit import EarlyExitLM, gen_lm
from early_exit_d import forward_full_fast
from early_exit_d_compile import forward_active_v2
from early_exit_more_common import (
    now_iso, sync, bench_variants, compare_logits, active_metrics_from_outputs,
)

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE, TRITON_IMPORT_ERROR = True, None
except Exception as e:  # keep checks/JSON possible even if Triton is missing
    triton = tl = None
    TRITON_AVAILABLE, TRITON_IMPORT_ERROR = False, repr(e)

D_MODEL, D_FF = 256, 1024
# Round 25 (C1): previous (32,32,warps=8,stages=2) needed 102,400 B shared memory > 101,376 B
# available on RTX 5080 (sm_120). Defaults are a safe smaller config; CLI --block_m/--block_ff/
# --num_warps/--num_stages override, and --stage tune sweeps candidates.
BLOCK_M, BLOCK_FF = 16, 32
NUM_WARPS, NUM_STAGES = 4, 2
KERNEL_CONFIGS = [
    (16, 32, 4, 2), (16, 32, 8, 2), (32, 16, 8, 2), (32, 16, 4, 2),
    (32, 32, 8, 1), (16, 64, 4, 1), (8, 32, 4, 2), (16, 16, 4, 2),
]
TOLS = {"kernel_max_abs_diff": 1e-3, "forward_logits_max_abs_diff": 1e-3, "argmax_match_min": 0.999,
        "exit_layer_match_min": 0.99, "eval_acc_abs_delta_max": 0.001}
MICRO_REPS = 30


def set_kernel_config(block_m, block_ff, num_warps, num_stages):
    global BLOCK_M, BLOCK_FF, NUM_WARPS, NUM_STAGES
    BLOCK_M, BLOCK_FF = int(block_m), int(block_ff)
    NUM_WARPS, NUM_STAGES = int(num_warps), int(num_stages)


def kernel_config():
    return {"block_m": BLOCK_M, "block_ff": BLOCK_FF,
            "num_warps": NUM_WARPS, "num_stages": NUM_STAGES}

if TRITON_AVAILABLE:
    @triton.jit(do_not_specialize=["n_rows", "eps"])
    def _fused_mlp_kernel(x_ptr, out_ptr, ln_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr,
                          n_rows, eps, D: tl.constexpr, FF: tl.constexpr,
                          BM: tl.constexpr, BFF: tl.constexpr):
        pid = tl.program_id(0)
        offs_m = pid * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < n_rows
        x = tl.load(x_ptr + offs_m[:, None] * D + offs_d[None, :],
                    mask=mask_m[:, None], other=0.0)
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
        norm = x * rstd[:, None] * tl.load(ln_ptr + offs_d)[None, :]
        acc = tl.zeros((BM, D), dtype=tl.float32)
        for k in range(0, FF, BFF):
            offs_k = k + tl.arange(0, BFF)
            # w1 [FF,D] and w2 [D,FF]: coalesced [BFF,D]/[D,BFF] tiles, then transpose.
            w1 = tl.load(w1_ptr + offs_k[:, None] * D + offs_d[None, :])
            pre = tl.dot(norm, tl.trans(w1), input_precision="ieee") + tl.load(b1_ptr + offs_k)[None, :]
            h = pre * tl.sigmoid(pre)  # SiLU
            w2 = tl.load(w2_ptr + offs_d[:, None] * FF + offs_k[None, :])
            acc = tl.dot(h, tl.trans(w2), acc, input_precision="ieee")
        out = x + acc + tl.load(b2_ptr + offs_d)[None, :]
        tl.store(out_ptr + offs_m[:, None] * D + offs_d[None, :], out, mask=mask_m[:, None])

def fused_mlp_triton(x, ln_w, fc1_w, fc1_b, fc2_w, fc2_b, eps=1e-6):
    """x [na,256] fp32 CUDA -> x + fc2(silu(fc1(rmsnorm(x)*ln_w)))."""
    if not TRITON_AVAILABLE:
        raise RuntimeError(f"triton unavailable: {TRITON_IMPORT_ERROR}")
    if x.dim() != 2 or x.shape[1] != D_MODEL or x.dtype != torch.float32:
        raise ValueError(f"expected fp32 x [na,{D_MODEL}], got {tuple(x.shape)} {x.dtype}")
    if fc1_w.shape != (D_FF, D_MODEL) or fc2_w.shape != (D_MODEL, D_FF):
        raise ValueError(f"only scaled dims d={D_MODEL}, d_ff={D_FF} supported")
    if not x.is_cuda:
        raise RuntimeError("fused_mlp_triton requires a CUDA tensor")
    if x.shape[0] == 0:
        return torch.empty_like(x)
    x = x.contiguous()
    ln_w, fc1_w, fc1_b, fc2_w, fc2_b = (t.contiguous().float() for t in (ln_w, fc1_w, fc1_b, fc2_w, fc2_b))
    out = torch.empty_like(x); na = int(x.shape[0])
    _fused_mlp_kernel[(triton.cdiv(na, BLOCK_M),)](
        x, out, ln_w, fc1_w, fc1_b, fc2_w, fc2_b, na, float(eps),
        D_MODEL, D_FF, BLOCK_M, BLOCK_FF, num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    return out

def pytorch_mlp(x, ln_w, fc1_w, fc1_b, fc2_w, fc2_b, eps=1e-6):
    rms = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * ln_w
    return x + F.linear(F.silu(F.linear(rms, fc1_w, fc1_b)), fc2_w, fc2_b)

def _mlp_weights(blk):
    return (blk.ln2.weight, blk.fc1.weight, blk.fc1.bias, blk.fc2.weight, blk.fc2.bias)

@torch.no_grad()
def forward_active_v2_triton(model, idx, threshold=0.5):
    """forward_active_v2 copied exactly; only the active-token MLP line is replaced."""
    model.eval()
    B, T = idx.shape; dev = idx.device
    L, H, hd, D = model.L, model.h, model.hd, model.d
    h = model.emb(idx) + model.pos(torch.arange(T, device=dev))[None]
    k_full = torch.zeros(B, T, H, hd, device=dev); v_full = torch.zeros(B, T, H, hd, device=dev)
    sh = torch.zeros(B, T, D, device=dev)
    exit_layer = torch.full((B, T), L - 1, dtype=torch.long, device=dev)
    logits_out = torch.zeros(B, T, model.vocab, device=dev)
    pos = torch.arange(T, device=dev); causal = pos[None, :] <= pos[:, None]
    grid = torch.cartesian_prod(torch.arange(B, device=dev), torch.arange(T, device=dev))
    ar = grid[:, 0]; ac = grid[:, 1]
    er = torch.zeros(0, dtype=torch.long, device=dev); ec = torch.zeros(0, dtype=torch.long, device=dev)
    for l, blk in enumerate(model.blocks):
        na = ar.numel()
        if na == 0:
            break
        ha = h[ar, ac]; hn = blk.ln1(ha)
        q = blk.attn.q_proj(hn).view(na, H, hd)
        ka = blk.attn.k_proj(hn).view(na, H, hd); va = blk.attn.v_proj(hn).view(na, H, hd)
        k_full[ar, ac] = ka; v_full[ar, ac] = va
        if l > 0:
            he = blk.ln1(sh[er, ec])
            k_full[er, ec] = blk.attn.k_proj(he).view(-1, H, hd)
            v_full[er, ec] = blk.attn.v_proj(he).view(-1, H, hd)
        k_rows = k_full[ar]; v_rows = v_full[ar]
        scores = torch.einsum("nhd,nthd->nht", q, k_rows) / math.sqrt(hd)
        scores = scores.masked_fill(~causal[ac][:, None, :], -1e9)
        probs = torch.softmax(scores, dim=-1)
        a = torch.einsum("nht,nthd->nhd", probs, v_rows).reshape(na, D)
        h_new = ha + blk.attn.o_proj(a)
        h_new = fused_mlp_triton(h_new, *_mlp_weights(blk), eps=blk.ln2.eps)  # only replaced line
        h[ar, ac] = h_new
        logits_a = model.exit_heads[l](model.ln_f(h_new))
        if l < L - 1:
            conf = F.softmax(logits_a.float(), dim=-1).max(-1).values
            newly = conf >= threshold
            nr = ar[newly]; nc = ac[newly]
            exit_layer[nr, nc] = l; logits_out[nr, nc] = logits_a[newly]; sh[nr, nc] = h_new[newly]
            if nr.numel() > 0:
                er = torch.cat([er, nr]); ec = torch.cat([ec, nc])
            keep = ~newly; ar = ar[keep]; ac = ac[keep]
        else:
            exit_layer[ar, ac] = L - 1; logits_out[ar, ac] = logits_a
    return logits_out, exit_layer

@torch.no_grad()
def kernel_check(model, device):
    blk = model.blocks[0]; w = _mlp_weights(blk); eps = blk.ln2.eps
    sizes = [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 513]
    gen = torch.Generator(device=device); gen.manual_seed(12345)
    rows, worst, finite = [], 0.0, True
    for n in sizes:
        x = torch.randn(n, D_MODEL, device=device, dtype=torch.float32, generator=gen)
        out = fused_mlp_triton(x, *w, eps=eps); d = (out - pytorch_mlp(x, *w, eps=eps)).abs()
        maxd = float(d.max()) if d.numel() else 0.0
        fin = bool(torch.isfinite(out).all()) if out.numel() else True
        shape_ok = tuple(out.shape) == (n, D_MODEL) and out.dtype == torch.float32
        worst = max(worst, maxd); finite = finite and fin
        rows.append({"n": n, "max_abs_diff": maxd, "shape_ok": shape_ok, "finite": fin,
                     "mean_abs_diff": float(d.mean()) if d.numel() else 0.0})
    return {"sizes": sizes, "tol": TOLS["kernel_max_abs_diff"], "max_abs_diff": worst,
            "passed": bool(finite and worst <= TOLS["kernel_max_abs_diff"] and all(r["shape_ok"] for r in rows)),
            "by_size": rows}

@torch.no_grad()
def check_forward(model, Xte, types, threshold, batch=128):
    n, T = int(Xte.shape[0]), int(Xte.shape[1])
    ref_lg, tri_lg, ref_ex, tri_ex = [], [], [], []
    for i in range(0, n, batch):
        xb = Xte[i:i + batch, :-1].contiguous()
        lr, er = forward_active_v2(model, xb, threshold)
        lt, et = forward_active_v2_triton(model, xb, threshold)
        ref_lg.append(lr.float().cpu()); tri_lg.append(lt.float().cpu())
        ref_ex.append(er.cpu()); tri_ex.append(et.cpu())
    ref_lg, tri_lg = torch.cat(ref_lg, 0), torch.cat(tri_lg, 0)
    ref_ex, tri_ex = torch.cat(ref_ex, 0), torch.cat(tri_ex, 0)
    lg = compare_logits(ref_lg, tri_lg); same = ref_ex == tri_ex
    ex_match = float(same.float().mean()) if ref_ex.numel() else 1.0
    d_tok = (tri_lg - ref_lg).abs().max(-1).values
    m_ref = active_metrics_from_outputs(ref_lg, ref_ex, Xte, types, T, model.L)
    m_tri = active_metrics_from_outputs(tri_lg, tri_ex, Xte, types, T, model.L)
    acc_delta = abs(m_tri["acc"] - m_ref["acc"])
    passed = bool(lg.get("shape_ok", False)
                  and lg.get("max_abs_diff", float("inf")) <= TOLS["forward_logits_max_abs_diff"]
                  and lg.get("argmax_match_frac", 0.0) >= TOLS["argmax_match_min"]
                  and ex_match >= TOLS["exit_layer_match_min"]
                  and acc_delta <= TOLS["eval_acc_abs_delta_max"]
                  and bool(torch.isfinite(tri_lg).all()))
    return {"n_seqs": n, "batch": int(batch), "threshold": float(threshold), "logits": lg,
            "exit_layer_match_frac": ex_match, "exit_layer_mismatch_count": int((~same).sum()),
            "logits_max_abs_diff_on_exit_match": float(d_tok[same].max()) if same.any() else 0.0,
            "eval_ref": m_ref, "eval_triton": m_tri, "eval_acc_abs_delta": acc_delta,
            "tolerances": TOLS, "passed": passed}

@torch.no_grad()
def microbench_mlp(model, counts, device, reps=MICRO_REPS):
    blk = model.blocks[0]; w = _mlp_weights(blk); eps = blk.ln2.eps
    sizes = sorted({int(n) for n in counts if int(n) > 0}) or [1]
    gen = torch.Generator(device=device); gen.manual_seed(777); rows = []
    for n in sizes:
        x = torch.randn(n, D_MODEL, device=device, dtype=torch.float32, generator=gen)
        maxd = float((fused_mlp_triton(x, *w, eps=eps) - pytorch_mlp(x, *w, eps=eps)).abs().max()) if n else 0.0
        def _time(fn, _reps=reps):
            for _ in range(5):
                fn()
            sync(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(_reps):
                fn()
            e.record(); sync()
            return float(s.elapsed_time(e)) / float(_reps)

        t_tri = _time(lambda: fused_mlp_triton(x, *w, eps=eps)); t_pt = _time(lambda: pytorch_mlp(x, *w, eps=eps))
        rows.append({"n_rows": n, "triton_ms": t_tri, "torch_ms": t_pt,
                     "speedup_torch_over_triton": (t_pt / t_tri) if t_tri > 0 else None, "max_abs_diff": maxd})
    return {"reps": int(reps), "input": "randn fp32 [na,256]", "weights": "model.blocks[0] MLP", "by_rows": rows}

TUNE_SIZES = (64, 256, 1024, 2048, 4032, 8064)
TUNE_EDGE = (0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 513)


@torch.no_grad()
def tune_kernels(model, device, configs, sizes=TUNE_SIZES, edge_sizes=TUNE_EDGE, reps=MICRO_REPS):
    """C1 sweep: for each (BM,BFF,warps,stages) run full kernel check incl edge sizes + events timing."""
    blk = model.blocks[0]; w = _mlp_weights(blk); eps = blk.ln2.eps
    rows = []
    for cfg in configs:
        set_kernel_config(*cfg)
        rec = {"config": kernel_config(), "passed": False}
        try:
            gen = torch.Generator(device=device); gen.manual_seed(2468)
            all_sizes = list(edge_sizes) + [s for s in sizes if s not in edge_sizes]
            worst, finite, shape_ok, by = 0.0, True, True, []
            for n in all_sizes:
                x = torch.randn(n, D_MODEL, device=device, dtype=torch.float32, generator=gen)
                out = fused_mlp_triton(x, *w, eps=eps)
                ref = pytorch_mlp(x, *w, eps=eps)
                d = (out - ref).abs()
                maxd = float(d.max()) if d.numel() else 0.0
                fin = bool(torch.isfinite(out).all()) if out.numel() else True
                sok = tuple(out.shape) == (n, D_MODEL) and out.dtype == torch.float32
                worst = max(worst, maxd); finite = finite and fin; shape_ok = shape_ok and sok
                by.append({"n": int(n), "max_abs_diff": maxd, "finite": fin, "shape_ok": sok})
            rec.update({"max_abs_diff": worst, "finite": finite, "shape_ok": shape_ok, "by_size": by})

            def _time(fn):
                for _ in range(5):
                    fn()
                sync(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(reps):
                    fn()
                e.record(); sync()
                return float(s.elapsed_time(e)) / float(reps)

            timing = []
            for n in sizes:
                x = torch.randn(n, D_MODEL, device=device, dtype=torch.float32, generator=gen)
                t_tri = _time(lambda: fused_mlp_triton(x, *w, eps=eps))
                t_pt = _time(lambda: pytorch_mlp(x, *w, eps=eps))
                timing.append({"n_rows": int(n), "triton_ms": t_tri, "torch_ms": t_pt,
                               "torch_over_triton": (t_pt / t_tri) if t_tri > 0 else None,
                               "max_abs_diff": float((fused_mlp_triton(x, *w, eps=eps) - pytorch_mlp(x, *w, eps=eps)).abs().max())})
            rec["timing"] = timing
            main = [t["triton_ms"] for t in timing if t["n_rows"] >= 1024]
            rec["main_triton_ms_geomean"] = (float(math.exp(sum(math.log(max(v, 1e-12)) for v in main) / len(main)))
                                             if main else None)
            rec["passed"] = bool(finite and shape_ok and worst <= TOLS["kernel_max_abs_diff"]
                                 and rec["main_triton_ms_geomean"] is not None)
        except Exception as e:
            rec["error"] = repr(e)[:1600]
            rec["traceback"] = traceback.format_exc()[-2500:]
            rec["passed"] = False
        rows.append(rec)
    return rows


@torch.no_grad()
def _run_tune(args, out, device):
    if not TRITON_AVAILABLE:
        out.update(status="failed", error=f"triton import failed: {TRITON_IMPORT_ERROR}"); return
    ck = torch.load(os.path.join(HERE, "exit_scaled_s0.pt"), map_location=device, weights_only=False)
    cfg = ck["config"]
    model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                        d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(device)
    model.load_state_dict(ck["state_dict"]); model.eval()
    out["candidates"] = [list(c) for c in KERNEL_CONFIGS]
    out["results"] = []
    for cfg_t in KERNEL_CONFIGS:
        rec = tune_kernels(model, device, [cfg_t])[0]
        out["results"].append(rec)
        _save(out, args.out)
        if rec.get("passed"):
            tr = " ".join(f"na{t['n_rows']}:tri={t['triton_ms']:.4f}/pt={t['torch_ms']:.4f}" for t in rec["timing"])
            print(f"[triton tune] cfg BM={cfg_t[0]} BFF={cfg_t[1]} warps={cfg_t[2]} stages={cfg_t[3]} PASS "
                  f"max|d|={rec['max_abs_diff']:.2e} geomean_na>=1024={rec['main_triton_ms_geomean']:.4f}ms | {tr}", flush=True)
        else:
            print(f"[triton tune] cfg BM={cfg_t[0]} BFF={cfg_t[1]} warps={cfg_t[2]} stages={cfg_t[3]} FAIL: "
                  f"{rec.get('error', '')[:160]}", flush=True)
    passed = [r for r in out["results"] if r.get("passed")]
    if passed:
        passed.sort(key=lambda r: r["main_triton_ms_geomean"])
        best = passed[0]
        c = best["config"]
        out["selected"] = {"config": c, "tuple": [c["block_m"], c["block_ff"], c["num_warps"], c["num_stages"]],
                           "main_triton_ms_geomean": best["main_triton_ms_geomean"],
                           "max_abs_diff": best["max_abs_diff"],
                           "n_passed": len(passed), "n_candidates": len(out["results"])}
        out["status"] = "completed"
        print(f"[triton tune] SELECTED tuple={out['selected']['tuple']} geomean={best['main_triton_ms_geomean']:.4f}ms "
              f"({len(passed)}/{len(out['results'])} passed)", flush=True)
    else:
        out["selected"] = None
        out["status"] = "failed"
        print("[triton tune] NO VALID CONFIG", flush=True)

def _ratio(a, b):
    return float(a / b) if (a is not None and b is not None and b > 0) else None

@torch.no_grad()
def bench_model(model, Xte, args, bs_list, device, res):
    X_in = Xte[:, :-1].contiguous()
    fns = {"eager_full": lambda z: forward_full_fast(model, z),
           "eager_active_v2": lambda z: forward_active_v2(model, z, args.threshold),
           "active_v2_triton": lambda z: forward_active_v2_triton(model, z, args.threshold)}
    res.update({"threshold": float(args.threshold), "B": {}, "microbench": None, "triton_ok": True,
                "errors": {}, "counts_errors": {}})
    all_counts, ok = [], True
    for B in bs_list:
        b = bench_variants(fns, X_in, B, args.n_time, reps=args.reps); ms = b["ms_per_seq"]
        try:
            _, ex = forward_active_v2_triton(model, X_in[:B].contiguous(), args.threshold)
            counts = [int((ex >= l).sum().item()) for l in range(model.L)]
        except Exception as e:
            counts = []; res["counts_errors"][f"B{B}"] = repr(e)[:800]; ok = False
        b["active_rows_per_layer"] = counts
        b["speedups"] = {"full_over_active_v2_triton": _ratio(ms.get("eager_full"), ms.get("active_v2_triton")),
                         "active_v2_over_triton": _ratio(ms.get("eager_active_v2"), ms.get("active_v2_triton")),
                         "full_over_eager_active_v2": _ratio(ms.get("eager_full"), ms.get("eager_active_v2"))}
        all_counts.extend(counts); res["B"][str(B)] = b
        if "active_v2_triton" not in ms or "active_v2_triton" in b.get("errors", {}):
            ok = False; res["errors"][f"B{B}"] = b.get("errors", {})
        print(f"[triton] B{B} ms/seq " + " ".join(f"{k}={v:.4f}" for k, v in ms.items())
              + f" | speedup triton vs full={b['speedups']['full_over_active_v2_triton']} vs eager_active_v2={b['speedups']['active_v2_over_triton']}", flush=True)
    if ok:
        try:
            res["microbench"] = microbench_mlp(model, all_counts, device)
            for r in res["microbench"]["by_rows"]:
                print(f"[triton] microbench na={r['n_rows']}: triton={r['triton_ms']:.4f}ms torch={r['torch_ms']:.4f}ms speedup={r['speedup_torch_over_triton']}", flush=True)
        except Exception as e:
            res["microbench_error"] = repr(e)[:1200]; ok = False
    res["triton_ok"] = bool(ok)
    return res

def _clean(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    return {k: _clean(x) for k, x in v.items()} if isinstance(v, dict) else ([_clean(x) for x in v] if isinstance(v, (list, tuple)) else v)

def _save(out, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(out), f, ensure_ascii=False, indent=1, allow_nan=False)

@torch.no_grad()
def _run(args, out, seeds, bs_list, device):
    if not TRITON_AVAILABLE:
        out.update(status="failed", error=f"triton import failed: {TRITON_IMPORT_ERROR}"); return
    Xte, types = gen_lm(args.n_test, T=64, seed=202, device=device)
    for seed in seeds:
        rec = {"status": "pending", "checkpoint": os.path.join(HERE, f"exit_scaled_s{seed}.pt"), "error": None}
        out["models"][str(seed)] = rec
        try:
            ck = torch.load(rec["checkpoint"], map_location=device, weights_only=False); cfg = ck["config"]
            if (cfg["d"], cfg["d_ff"], cfg["n_heads"], cfg["L"], cfg["T"]) != (D_MODEL, D_FF, 8, 10, 64):
                raise ValueError(f"not the scaled d=256/d_ff=1024/T=64 model: {cfg}")
            model = EarlyExitLM(vocab=10, d=cfg["d"], n_layers=cfg["L"], n_heads=cfg["n_heads"],
                                d_ff=cfg["d_ff"], max_len=cfg["T"] + 2).to(device)
            model.load_state_dict(ck["state_dict"]); model.eval()
            kc = kernel_check(model, device); rec["kernel_check"] = kc
            print(f"[triton s{seed}] kernel max|d|={kc['max_abs_diff']:.3e} (tol {TOLS['kernel_max_abs_diff']:g}) pass={kc['passed']}", flush=True)
            fc = check_forward(model, Xte, types, args.threshold); rec["forward_check"] = fc
            print(f"[triton s{seed}] forward logits max|d|={fc['logits'].get('max_abs_diff')} argmax={fc['logits'].get('argmax_match_frac')} "
                  f"exit_match={fc['exit_layer_match_frac']:.6f} acc ref/triton={fc['eval_ref']['acc']:.4f}/{fc['eval_triton']['acc']:.4f} pass={fc['passed']}", flush=True)
        except Exception as e:
            rec.update(status="failed", error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:])
            print(f"[triton s{seed}] FAILED: {e!r}", flush=True); _save(out, args.out); continue
        if not (kc["passed"] and fc["passed"]):
            rec["status"] = "invalid"; print(f"[triton s{seed}] INVALID (not timed): kernel_pass={kc['passed']} forward_pass={fc['passed']}", flush=True)
            _save(out, args.out); continue
        rec["status"] = "valid"; _save(out, args.out)
        if args.stage in ("bench", "all"):
            rec["bench"] = {"B": {}, "microbench": None}
            try:
                rec["bench"] = br = bench_model(model, Xte, args, bs_list, device, rec["bench"])
                if not br.get("triton_ok", False):
                    rec["status"] = "failed"
                    rec["error"] = ("triton bench/microbench failed: " + json.dumps(br.get("errors", {}), default=str)[:1500]
                                    + str(br.get("microbench_error", ""))[:500] + str(br.get("counts_errors", ""))[:500])
            except Exception as e:
                rec.update(status="failed", error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:])
                print(f"[triton s{seed}] bench FAILED: {e!r}", flush=True)
            _save(out, args.out); print(f"[triton s{seed}] final status {rec['status']}", flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["tune", "check", "bench", "all"], default="all",
                    help="tune=kernel config sweep; check=correctness; bench=correctness-gated timing; all=both")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--bs", default="64,128", help="bench batch sizes")
    ap.add_argument("--n_test", type=int, default=1000); ap.add_argument("--n_time", type=int, default=1024, help="sequences per timed rep (rounded down to a multiple of B)")
    ap.add_argument("--threshold", type=float, default=0.5); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--block_m", type=int, default=BLOCK_M); ap.add_argument("--block_ff", type=int, default=BLOCK_FF)
    ap.add_argument("--num_warps", type=int, default=NUM_WARPS); ap.add_argument("--num_stages", type=int, default=NUM_STAGES)
    ap.add_argument("--out", default=os.path.join(HERE, "early_exit_more_triton.json"))
    args = ap.parse_args()
    set_kernel_config(args.block_m, args.block_ff, args.num_warps, args.num_stages)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    bs_list = [int(x) for x in args.bs.split(",") if x.strip() != ""]
    if not seeds or not bs_list or args.n_test <= 0 or args.n_time <= 0 or args.reps <= 0:
        ap.error("need non-empty --seeds/--bs and positive --n_test/--n_time/--reps")
    out = {"meta": {"script": os.path.basename(__file__), "started": now_iso(), "argv": sys.argv,
                    "torch": torch.__version__, "triton": getattr(triton, "__version__", None) if TRITON_AVAILABLE else None,
                    "triton_import_error": TRITON_IMPORT_ERROR, "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_device": None, "cuda_capability": None, "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)},
           "config": {**vars(args), "seeds": seeds, "bs": bs_list, "T": 64},
           "kernel": {"name": "_fused_mlp_kernel", "d": D_MODEL, "d_ff": D_FF, **kernel_config(),
                      "dot_precision": "ieee", "tolerances": TOLS},
           "status": "running", "error": None, "models": {}}
    _save(out, args.out); print(f"[triton] saving {args.out}", flush=True)
    try:
        if not torch.cuda.is_available():
            out.update(status="failed", error="CUDA is not available; the Triton kernel needs a CUDA device")
            print("[triton] FAILED: CUDA not available", flush=True)
        else:
            out["meta"]["cuda_device"] = torch.cuda.get_device_name(0); out["meta"]["cuda_capability"] = list(torch.cuda.get_device_capability(0))
            if args.stage == "tune":
                _run_tune(args, out, torch.device("cuda"))
            else:
                _run(args, out, seeds, bs_list, torch.device("cuda"))
    except Exception as e:
        out.update(status="failed", error=repr(e)[:2000], traceback=traceback.format_exc()[-3000:])
        print(f"[triton] FAILED (top-level): {e!r}", flush=True)
    if out["status"] == "running":
        st = [r.get("status") for r in out["models"].values()]
        out["status"] = ("failed" if any(s == "failed" for s in st) else "invalid" if any(s == "invalid" for s in st)
                         else "valid" if st and all(s == "valid" for s in st) else "failed")
    out["meta"]["finished"] = now_iso(); _save(out, args.out)
    print(f"[triton] {out['status']}: " + " ".join(f"s{k}={r.get('status')}" for k, r in out["models"].items()), flush=True)
    print(f"saved {args.out}", flush=True)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())

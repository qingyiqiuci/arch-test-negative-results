"""Round-25 B5: same-KV-cache-loop cost of token feedback vs pure-P feedback (Qwen2.5-0.5B MAWPS).

Modes (batch=1, T30 rows, max_new=56, greedy, bf16 inputs_embeds, same DynamicCache loop):
  token   : nxt = argmax(logits); e = W[nxt]  -> next step; EOS stops.        (token baseline; lm_head needed)
  P_obs   : nxt = argmax(logits) for EOS only; e = P_s0(h_post) -> next step; EOS stops.
            (the real pure-latent cost as in run_proj; lm_head computed every step for observation/EOS)
  P_nolm  : backbone only (m.model, lm_head skipped); e = P_s0(h_post); no EOS observation;
            runs the same number of steps as P_obs for that row (equal token budget) -> optimistic lower bound.
Also reported: an estimate of "no lm_head + fixed max_new=56 (no EOS)" from P_nolm ms per step.

Measures: wall-clock with CUDA events (per row, interleaved modes, warmup, repeats -> per-row median),
FLOPs with torch.utils.flop_counter.FlopCounterMode (full loop + prefill-only => per-decode-token FLOPs),
torch.cuda peak memory (per-process), EOS/step counts, and correctness/parity vs saved results:
  token content gen_ids == latent_feedback.json token_feedback per_row gen_ids (25/30)
  P_obs content gen_ids == qwen_latent_proj_seeds.json seed0 per_row gen_ids (17/30)
  P_nolm hidden sequence == P_obs hidden sequence on row 0.
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, DynamicCache
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import lm_qwen_loop as L
from qwen_latent_proj import Proj
from qwen_latent_v3_lib import (HERE, ROOT, add_base_args, normalize_args, start_logging, base_cfg, load_env, load_p,
                                get_selected, verdict_t30, free_cuda, save_json, REF, resolve_device)


def gpu_query():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                                       "--format=csv,noheader"], text=True, timeout=10).strip()
        return out
    except Exception as e:  # noqa: BLE001
        return "nvidia-smi failed: %r" % (e,)


def _prompt(row, device):
    return torch.tensor([row["p_ids"]], dtype=torch.long, device=device)


def loop_token(m, P, row, Wf, max_new, device):
    inp = _prompt(row, device)
    cache = DynamicCache()
    out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
    logits = out.logits[0, -1].float()
    gen = []
    for t in range(max_new):
        nxt = int(logits.argmax().item())
        gen.append(nxt)
        if nxt == L.EOS or t == max_new - 1:
            break
        e = Wf[nxt].view(1, 1, -1).to(torch.bfloat16)
        out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        logits = out.logits[0, -1].float()
    return gen


def loop_proj_obs(m, P, row, Wf, max_new, device, record_hidden=False):
    inp = _prompt(row, device)
    cache = DynamicCache()
    out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
    h_post = out.hidden_states[-1][0, -1]
    logits = out.logits[0, -1].float()
    gen = []
    hs = [h_post.float().clone()] if record_hidden else None
    for t in range(max_new):
        nxt = int(logits.argmax().item())
        gen.append(nxt)
        if nxt == L.EOS or t == max_new - 1:
            break
        e = P(h_post.float().reshape(1, -1)).view(1, 1, -1).to(torch.bfloat16)
        out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h_post = out.hidden_states[-1][0, -1]
        logits = out.logits[0, -1].float()
        if record_hidden:
            hs.append(h_post.float().clone())
    return gen, hs


def loop_proj_nolm(m, P, row, Wf, max_new, device, n_steps, record_hidden=False):
    """Backbone-only (no lm_head). Runs exactly n_steps steps (same as P_obs gen length) and has no EOS/argmax."""
    inp = _prompt(row, device)
    cache = DynamicCache()
    out = m.model(input_ids=inp, use_cache=True, cache=cache)
    h_post = out.last_hidden_state[0, -1]
    hs = [h_post.float().clone()] if record_hidden else None
    for t in range(n_steps - 1):
        e = P(h_post.float().reshape(1, -1)).view(1, 1, -1).to(torch.bfloat16)
        out = m.model(inputs_embeds=e, use_cache=True, cache=cache)
        h_post = out.last_hidden_state[0, -1]
        if record_hidden:
            hs.append(h_post.float().clone())
    return [0] * n_steps, hs


def run_timed(fn, device):
    """Time fn() with CUDA events; returns (result, ms)."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    res = fn()
    end.record()
    torch.cuda.synchronize()
    return res, float(start.elapsed_time(end))


def prefill_flops(m, P, row, Wf, mode, device):
    inp = _prompt(row, device)
    cache = DynamicCache()
    with FlopCounterMode(display=False) as fc:
        if mode == "P_nolm":
            out = m.model(input_ids=inp, use_cache=True, cache=cache)
            _ = out.last_hidden_state[0, -1]
        else:
            out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
            _ = out.hidden_states[-1][0, -1]
            _ = out.logits[0, -1]
    return int(fc.get_total_flops())


def loop_flops(m, P, row, Wf, mode, device, max_new, n_steps=None):
    with FlopCounterMode(display=False) as fc:
        if mode == "token":
            gen = loop_token(m, P, row, Wf, max_new, device)
            n = len(gen)
        elif mode == "P_obs":
            gen, _ = loop_proj_obs(m, P, row, Wf, max_new, device)
            n = len(gen)
        elif mode == "P_nolm":
            assert n_steps is not None
            loop_proj_nolm(m, P, row, Wf, max_new, device, n_steps)
            n = n_steps
        else:
            raise ValueError(mode)
    return int(fc.get_total_flops()), int(n)


def decode_content(gen):
    return gen[:-1] if (gen and gen[-1] == L.EOS) else list(gen)


def main():
    ap = argparse.ArgumentParser(description="Round-25 B5: token vs pure-P cost in same KV-cache loop")
    ap = add_base_args(ap)
    ap.add_argument("--modes", default="token,P_obs,P_nolm")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--warmup_rows", type=int, default=2)
    ap.add_argument("--flops_rows", type=int, default=4)
    ap.add_argument("--init_prefix", default="arch_test/qwen_latent_proj_s")
    ap.add_argument("--window_note", default="")
    args = ap.parse_args()
    normalize_args(args)
    out_path = Path(args.out) if args.out else (HERE / "qwen_latent_v3_cost.json")
    out_path, tee = start_logging(out_path)
    log = lambda msg: print(msg, flush=True)
    device = resolve_device(args.device)
    if not str(device).startswith("cuda"):
        raise SystemExit("cost benchmark requires --device cuda")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    t_start = time.time()
    log("=== qwen_latent_v3_cost | modes=%s | device=%s | %s ===" % (modes, device, time.strftime("%Y-%m-%d %H:%M:%S")))
    log("[gpu before] %s" % gpu_query())
    from transformers import AutoTokenizer as _AT
    tok0 = _AT.from_pretrained(str(args.model_dir), local_files_only=True)
    selected, sel_meta = get_selected(tok0, args, 30, log)
    m, tok, W, Wf, runner = load_env(args, device, log)
    P = load_p(0, device, args.init_prefix)
    cfg = base_cfg(args, "cost", device)
    cfg.update({"modes": modes, "repeats": args.repeats, "warmup_rows": args.warmup_rows, "flops_rows": args.flops_rows,
                "window_note": args.window_note, "gpu_before": gpu_query(),
                "note": ("lightweight loops: only argmax+EOS bookkeeping (no softmax/entropy/cos/norm metrics); "
                         "token and P_obs both compute lm_head logits every step (logits_to_keep=1); P_nolm uses m.model (no lm_head) "
                         "and has no EOS observation; P_nolm is run for the same number of steps as P_obs per row.")})
    out = {"config": cfg, "selection": sel_meta, "ref": REF, "window": {}, "reference": {}, "timing": {},
           "flops": {}, "memory": {}, "parity": {}, "agg": {}}
    save_json(out, out_path)

    # ---------------- reference runs: correctness + gen_ids + step counts + row0 hidden parity
    log("[ref] running token / P_obs reference passes ...")
    ref = {"token": [], "P_obs": []}
    h_ref = {"P_obs": None, "P_nolm": None}
    for mode in ("token", "P_obs"):
        for ri, row in enumerate(selected):
            if mode == "token":
                gen = loop_token(m, P, row, Wf, args.max_new, device)
            else:
                gen, hs = loop_proj_obs(m, P, row, Wf, args.max_new, device, record_hidden=(ri == 0))
                if ri == 0:
                    h_ref["P_obs"] = hs
            ref[mode].append(gen)
    # P_nolm row0 hidden parity
    _, hs_nolm = loop_proj_nolm(m, P, selected[0], Wf, args.max_new, device, len(ref["P_obs"][0]), record_hidden=True)
    h_ref["P_nolm"] = hs_nolm

    # correctness + parity vs old JSON
    old_tok = json.load(open(str(HERE / "latent_feedback.json"), encoding="utf-8"))["conditions"]["token_feedback"]["per_row"]
    old_p0 = json.load(open(str(HERE / "qwen_latent_proj_seeds.json"), encoding="utf-8"))["seeds"]["0"]["per_row"]
    def acc_of(gens):
        n_ok = 0
        oks = []
        for gen, row in zip(gens, selected):
            text = tok.decode(decode_content(gen), skip_special_tokens=True)
            ok = bool(L.is_correct(text, row["gold"]))
            oks.append(ok)
            n_ok += int(ok)
        return n_ok, oks
    n_tok, oks_tok = acc_of(ref["token"])
    n_obs, oks_obs = acc_of(ref["P_obs"])
    def gen_parity(gens, old_rows):
        mism = []
        for i, (g, o) in enumerate(zip(gens, old_rows)):
            c = [int(x) for x in decode_content(g)]
            og = [int(x) for x in o["gen_ids"]]
            if c != og:
                mism.append({"row": i, "index": int(selected[i]["index"]), "new_len": len(c), "old_len": len(og)})
        return mism
    mism_tok = gen_parity(ref["token"], old_tok)
    mism_obs = gen_parity(ref["P_obs"], old_p0)
    hd = float((h_ref["P_obs"][0] - h_ref["P_nolm"][0]).abs().max()) if h_ref["P_obs"] and h_ref["P_nolm"] else None
    hd_all = max(float((a - b).abs().max()) for a, b in zip(h_ref["P_obs"], h_ref["P_nolm"])) if h_ref["P_obs"] and h_ref["P_nolm"] else None
    out["reference"] = {
        "token": {"correct": n_tok, "n": len(selected), "oks": oks_tok, "gen_ids": ref["token"]},
        "P_obs": {"correct": n_obs, "n": len(selected), "oks": oks_obs, "gen_ids": ref["P_obs"]},
        "steps": {"token": [len(g) for g in ref["token"]], "P_obs": [len(g) for g in ref["P_obs"]]},
        "n_steps": {"token": int(sum(len(g) for g in ref["token"])), "P_obs": int(sum(len(g) for g in ref["P_obs"]))},
    }
    out["parity"] = {
        "token_vs_latent_feedback_token_feedback": {"correct_match": bool(n_tok == 25), "mismatch_rows": mism_tok,
                                                    "note": "content gen_ids (terminal EOS excluded); old correct=25/30"},
        "P_obs_vs_qwen_latent_proj_seeds_s0": {"correct_match": bool(n_obs == 17), "mismatch_rows": mism_obs,
                                               "note": "content gen_ids; old correct=17/30"},
        "P_nolm_vs_P_obs_row0_hidden_max_abs_diff": hd,
        "P_nolm_vs_P_obs_all_steps_row0_hidden_max_abs_diff": hd_all,
        "P_nolm_same_steps_as_P_obs": True,
    }
    log("[ref] token %d/30 (old 25, gen mismatches %d); P_obs %d/30 (old 17, gen mismatches %d); P_nolm row0 hidden maxdiff=%s" %
        (n_tok, len(mism_tok), n_obs, len(mism_obs), hd))
    save_json(out, out_path)

    # ---------------- warmup
    for ri, row in enumerate(selected[:max(0, args.warmup_rows)]):
        loop_token(m, P, row, Wf, args.max_new, device)
        loop_proj_obs(m, P, row, Wf, args.max_new, device)
        loop_proj_nolm(m, P, row, Wf, args.max_new, device, len(ref["P_obs"][ri]))
    torch.cuda.synchronize()

    # ---------------- timing (interleaved)
    per_mode_times = {md: {i: [] for i in range(len(selected))} for md in modes}
    for rep in range(args.repeats):
        for ri, row in enumerate(selected):
            order = modes[(ri + rep) % len(modes):] + modes[:(ri + rep) % len(modes)]
            for md in order:
                if md == "token":
                    fn = lambda r=row: loop_token(m, P, r, Wf, args.max_new, device)
                elif md == "P_obs":
                    fn = lambda r=row: loop_proj_obs(m, P, r, Wf, args.max_new, device)[0]
                elif md == "P_nolm":
                    nst = len(ref["P_obs"][ri])
                    fn = lambda r=row, n=nst: loop_proj_nolm(m, P, r, Wf, args.max_new, device, n)[0]
                else:
                    raise ValueError(md)
                _, ms = run_timed(fn, device)
                per_mode_times[md][ri].append(ms)
        log("[timing] repeat %d/%d done (elapsed %.1fs)" % (rep + 1, args.repeats, time.time() - t_start))

    timing = {}
    for md in modes:
        row_ms = [float(statistics.median(per_mode_times[md][i])) for i in range(len(selected))]
        row_ms_mean = [float(np.mean(per_mode_times[md][i])) for i in range(len(selected))]
        steps = [len(ref[md][i]) if md in ref else len(ref["P_obs"][i]) for i in range(len(selected))]
        total_ms = float(sum(row_ms))
        total_steps = int(sum(steps))
        feedback_steps = int(sum(s - 1 for s in steps))
        timing[md] = {"row_ms_median": row_ms, "row_ms_mean": row_ms_mean, "row_ms_all_repeats": {str(i): per_mode_times[md][i] for i in range(len(selected))},
                      "total_ms": total_ms, "mean_row_ms": total_ms / len(selected),
                      "median_row_ms": float(statistics.median(row_ms)),
                      "total_steps": total_steps, "total_feedback_steps": feedback_steps,
                      "ms_per_step": total_ms / total_steps if total_steps else None,
                      "ms_per_feedback_step": total_ms / feedback_steps if feedback_steps else None,
                      "steps": steps}
        log("[timing] %-7s total %.1f ms, mean row %.1f ms, steps %d, ms/step %.2f" %
            (md, total_ms, timing[md]["mean_row_ms"], total_steps, timing[md]["ms_per_step"]))
    out["timing"] = timing
    save_json(out, out_path)

    # ---------------- FLOPs (FlopCounterMode) on a subset of rows
    nfr = min(args.flops_rows, len(selected))
    flops = {}
    for md in modes:
        rows_f = list(range(nfr))
        totals, prefill, nsteps = [], [], []
        for ri in rows_f:
            row = selected[ri]
            nst = len(ref["P_obs"][ri])
            tot, n = loop_flops(m, P, row, Wf, md, device, args.max_new, n_steps=nst)
            pf = prefill_flops(m, P, row, Wf, md, device)
            totals.append(tot)
            prefill.append(pf)
            nsteps.append(n)
        decode = [t - p for t, p in zip(totals, prefill)]
        n_dec = [n - 1 for n in nsteps]
        flops[md] = {"rows": rows_f, "total_flops": int(sum(totals)), "prefill_flops": int(sum(prefill)),
                     "decode_flops": int(sum(decode)), "n_steps": int(sum(nsteps)), "n_decode_steps": int(sum(n_dec)),
                     "flops_per_step_total": float(sum(totals) / sum(nsteps)),
                     "flops_per_decode_token": float(sum(decode) / sum(n_dec)) if sum(n_dec) else None,
                     "per_row": [{"row": ri, "total": int(t), "prefill": int(p), "decode": int(d), "n_steps": n}
                                 for ri, t, p, d, n in zip(rows_f, totals, prefill, decode, nsteps)]}
        log("[flops] %-7s total/step %.3f MFLOP, per decode token %.3f MFLOP (prefill %.3f MFLOP)" %
            (md, flops[md]["flops_per_step_total"] / 1e6, (flops[md]["flops_per_decode_token"] or 0) / 1e6,
             sum(prefill) / max(1, len(prefill)) / 1e6))
    lm_head_analytic = 2 * 896 * 151936
    flops["analytic"] = {"lm_head_flops_per_token": int(lm_head_analytic),
                         "lm_head_share_of_P_obs_decode_flops": (lm_head_analytic / flops["P_obs"]["flops_per_decode_token"]) if flops.get("P_obs") and flops["P_obs"].get("flops_per_decode_token") else None,
                         "P_obs_minus_P_nolm_decode_flops_per_token": (flops["P_obs"]["flops_per_decode_token"] - flops["P_nolm"]["flops_per_decode_token"]) if ("P_obs" in flops and "P_nolm" in flops and flops["P_obs"].get("flops_per_decode_token") and flops["P_nolm"].get("flops_per_decode_token")) else None}
    out["flops"] = flops
    save_json(out, out_path)

    # ---------------- memory (per-process peak, one full T30 pass per mode)
    mem = {}
    for md in modes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        for ri, row in enumerate(selected):
            if md == "token":
                loop_token(m, P, row, Wf, args.max_new, device)
            elif md == "P_obs":
                loop_proj_obs(m, P, row, Wf, args.max_new, device)
            else:
                loop_proj_nolm(m, P, row, Wf, args.max_new, device, len(ref["P_obs"][ri]))
        torch.cuda.synchronize()
        mem[md] = {"peak_allocated_gb": float(torch.cuda.max_memory_allocated() / 1e9),
                   "peak_reserved_gb": float(torch.cuda.max_memory_reserved() / 1e9),
                   "base_allocated_gb": float(base / 1e9)}
        log("[memory] %-7s peak allocated %.2f GB, reserved %.2f GB" % (md, mem[md]["peak_allocated_gb"], mem[md]["peak_reserved_gb"]))
    out["memory"] = mem

    # ---------------- summary
    agg = {"correct": {"token": n_tok, "P_obs": n_obs, "P_nolm": None},
           "note": "P_nolm has no lm_head -> no argmax/EOS -> correctness not defined (same steps as P_obs)."}
    if "token" in timing and "P_obs" in timing:
        agg["P_obs_vs_token_total_ms"] = timing["P_obs"]["total_ms"] - timing["token"]["total_ms"]
        agg["P_obs_vs_token_total_pct"] = 100.0 * (timing["P_obs"]["total_ms"] / timing["token"]["total_ms"] - 1.0)
    if "P_obs" in timing and "P_nolm" in timing:
        agg["P_nolm_vs_P_obs_total_ms"] = timing["P_nolm"]["total_ms"] - timing["P_obs"]["total_ms"]
        agg["P_nolm_vs_P_obs_total_pct"] = 100.0 * (timing["P_nolm"]["total_ms"] / timing["P_obs"]["total_ms"] - 1.0)
        agg["P_nolm_vs_token_total_ms"] = timing["P_nolm"]["total_ms"] - timing["token"]["total_ms"]
        agg["P_nolm_vs_token_total_pct"] = 100.0 * (timing["P_nolm"]["total_ms"] / timing["token"]["total_ms"] - 1.0)
    if "P_obs" in flops and "P_nolm" in flops and flops["P_obs"].get("flops_per_decode_token"):
        agg["lm_head_flops_share_of_P_obs"] = lm_head_analytic / flops["P_obs"]["flops_per_decode_token"]
        agg["P_nolm_decode_flops_saving_pct"] = 100.0 * (1.0 - flops["P_nolm"]["flops_per_decode_token"] / flops["P_obs"]["flops_per_decode_token"])
    if "P_nolm" in timing:
        # estimate: no lm_head, no EOS observation, fixed max_new=56 steps for every row (prefill + 55 feedback steps)
        agg["P_nolm_fixed56_est_total_ms"] = float(timing["P_nolm"]["ms_per_feedback_step"] * 55.0 * len(selected))
        agg["P_nolm_fixed56_est_note"] = ("rough estimate: P_nolm ms per feedback step * 55 * 30 rows; ignores prefill and cache-length growth, "
                                          "so it is a lower-ish bound for 'no lm_head + no EOS + fixed 56 steps'")
    agg["accuracy_gap_P_vs_token"] = {"P_obs": n_obs, "token": n_tok, "gap": n_obs - n_tok, "n": len(selected)}
    out["agg"] = agg
    out["window"] = {"gpu_before": cfg["gpu_before"], "gpu_after": gpu_query(), "window_note": args.window_note,
                     "shared_gpu": None}
    out["total_seconds"] = time.time() - t_start
    out["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(out, out_path)
    log("[done] cost: %s" % json.dumps(agg, ensure_ascii=False))
    log("[gpu after] %s" % gpu_query())
    log("saved %s" % out_path)
    free_cuda(m, runner, P)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""latent_feedback.py -- empirical test: feeding a CoT model's output hidden vector
directly back into the input side (no vocabulary / token-embedding lookup), vs
standard token feedback, norm-matched hidden feedback, and soft-embedding controls.

Setup: Qwen2.5-0.5B-Instruct + MAWPS full-depth CoT LoRA adapter (s0) on 30 MAWPS
test rows, custom incremental greedy decoding with KV cache (batch=1).

Conditions
----------
  token_feedback              standard: next input = embed(argmax token)        [baseline]
  raw_postnorm_h              next input = post-final-RMSNorm output h (the vector fed to lm_head)
  raw_prenorm_h               next input = residual stream entering final RMSNorm
  normmatched_h_x{0.25,0.5,1,2.0}
                              next input = h_post * (alpha * target_L2 / ||h_post||)
  prenorm_matched_h_x1.0      next input = h_pre  * (target_L2 / ||h_pre||)
  vocabmean_matched_h_x1.0    next input = h_post * (vocab_mean_L2 / ||h_post||)
  soft_embed_full             next input = softmax(logits/T) @ embed.weight
  soft_embed_topk64           next input = top-64 softmax(logits/T) @ embed.weight

Primary norm target = mean L2 norm of the token embeddings occurring in this subset's
baseline (token-feedback) CoT outputs; vocab-mean L2 is reported and used as a robustness
target.  RMS norm = L2 / sqrt(d), d=896.

Usage
-----
  D:\\python1123\\python.exe E:\\file\\ai\\survive\\arch_test\\latent_feedback.py
  ... --n 30 --max_new 56 --seed 0 --conditions all --out_json .../latent_feedback.json
  ... --quick   (self-check: 2 rows, token_feedback + raw_postnorm_h + soft_embed_full)

Writes only inside arch_test (json output); reads the existing adapter/data/report.
"""
import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import time
import types
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # E:\file\ai\survive
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import lm_qwen_loop as L                   # noqa: E402  (existing model/LoRA/data helpers)
from transformers import AutoTokenizer, DynamicCache, __version__ as TRANSFORMERS_VERSION  # noqa: E402


# --------------------------------------------------------------------------- arithmetic-line parser
# Local copy of E:\\file\\ai\\agi\\src\\sentinel_probe.py::safe_eval / parse_lines semantics
# (kept local so this script only reads data/model/report and never imports from agi/).
def safe_eval(expr):
    s = expr.strip()
    if not s or len(s) > 80:
        return None
    if not re.fullmatch(r"[0-9eE+\-*/().\s]+", s):
        return None
    try:
        v = eval(s, {"__builtins__": {}}, {})
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            return float(v)
    except Exception:
        return None
    return None


NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def parse_lines(gen):
    """Return list of equation dicts (same acceptance rules as sentinel_probe.parse_lines)."""
    out = []
    line_start = 0
    for raw_line in gen.split("\n"):
        line = raw_line
        ls = line_start
        line_start += len(raw_line) + 1
        s = line.strip()
        if not s or "####" in s or "=" not in s:
            continue
        eq = line.rfind("=")
        left = line[:eq].strip()
        right = line[eq + 1:].strip()
        lv = safe_eval(left)
        if lv is None:
            continue
        m = NUM.search(right)
        if not m:
            continue
        try:
            rv = float(m.group(0))
        except Exception:
            continue
        m2 = re.search(r"[-+]?\d", line[eq + 1:])
        if not m2:
            continue
        char_pos = ls + eq + 1 + m2.start()
        wrong = not math.isclose(lv, rv, rel_tol=1e-4, abs_tol=1e-6)
        out.append({"left": left, "right": right, "value": lv, "rhs": rv, "char_pos": char_pos,
                    "wrong": bool(wrong), "line": line})
    return out


# --------------------------------------------------------------------------- small numeric helpers
def fnum(x):
    try:
        x = float(x)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def mean(vals):
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    return sum(vals) / len(vals) if vals else None


def quantile(vals, q):
    vals = sorted(v for v in vals if v is not None and math.isfinite(v))
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return float(vals[lo] * (1 - frac) + vals[hi] * frac)


def vstat(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None, "p5": None, "p95": None}
    return {"n": len(vals), "mean": mean(vals), "median": float(statistics.median(vals)),
            "min": min(vals), "max": max(vals), "p5": quantile(vals, 0.05), "p95": quantile(vals, 0.95)}


def frac(n, d):
    return (float(n) / float(d)) if d else None


def safe_round(x, nd=6):
    x = fnum(x)
    return None if x is None else round(x, nd)


# --------------------------------------------------------------------------- row selection
def select_rows(tok, data_path, report_path, n_rows, length_min, length_max, seed):
    raw = json.load(open(data_path, encoding="utf-8"))["test"]
    rep = json.load(open(report_path, encoding="utf-8"))["final"]["preds"]
    rows = []
    kept = 0
    for i, r in enumerate(raw):
        gold = str(r.get("result", "")).strip()
        if not gold or "####" in r["question"]:
            continue
        rep_idx = kept
        kept += 1
        prompt = "Question: %s\nAnswer:" % r["question"].strip()
        p_ids = tok.encode(prompt, add_special_tokens=False)
        target_text = L.mawps_chain_to_text(r.get("chain", ""), gold)
        t_ids = tok.encode(target_text, add_special_tokens=False) + [L.EOS]
        if len(p_ids) > 64 or len(t_ids) > 64:
            continue
        rows.append({
            "index": i, "rep_idx": rep_idx, "id": r.get("id"), "question": r["question"].strip(),
            "gold": gold, "prompt": prompt, "p_ids": p_ids, "t_ids": t_ids,
            "target_text": target_text,
            "report_gen": rep[rep_idx]["gen"] if rep_idx < len(rep) else None,
            "report_ok": bool(rep[rep_idx]["ok"]) if rep_idx < len(rep) else None,
        })
    eligible = [k for k, r in enumerate(rows) if length_min <= len(r["t_ids"]) <= length_max]
    if n_rows > len(eligible):
        raise SystemExit("requested %d rows but only %d eligible" % (n_rows, len(eligible)))
    rng = random.Random(seed)
    chosen = sorted(rng.sample(eligible, n_rows))
    return rows, [rows[k] for k in chosen], {"raw_test_total": len(raw), "kept_after_filter": kept,
                                             "eligible_length_range": [length_min, length_max],
                                             "n_eligible": len(eligible), "n_selected": n_rows,
                                             "selection": "random.Random(seed).sample(sorted eligible row indices), then sorted by test index"}


# --------------------------------------------------------------------------- model + run state
class Runner:
    def __init__(self, m, tok, W, emb_norms, device):
        self.m = m
        self.tok = tok
        self.W = W                       # bf16 tied embedding weight [V,d]
        self.Wf = W.float()              # fp32 for soft rows / cosines / norms
        self.emb_norms = emb_norms       # fp32 [V] L2 norms
        self.device = device
        self.cap = {}
        self._piece_cache = {}
        self._cat_cache = {}
        self.special_ids = set(int(x) for x in tok.all_special_ids)

        def pre_hook(mod, inp):
            self.cap["pre"] = inp[0].detach()

        self.hook = m.model.norm.register_forward_pre_hook(pre_hook)

    def piece(self, tid):
        tid = int(tid)
        if tid not in self._piece_cache:
            self._piece_cache[tid] = self.tok.decode([tid], skip_special_tokens=False, errors="replace")
        return self._piece_cache[tid]

    def token_cats(self, tid):
        tid = int(tid)
        if tid not in self._cat_cache:
            p = self.piece(tid)
            cats = []
            if p.startswith("\ufffd") or any(ord(ch) > 127 for ch in p):
                cats.append("non_ascii")
            if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn") for ch in p):
                cats.append("control")
            if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Co", "Cn") and ch not in " \t\n\r" for ch in p):
                cats.append("control_nonws")
            if p != "" and p.strip() == "":
                cats.append("whitespace_only")
            if p == "":
                cats.append("empty")
            self._cat_cache[tid] = cats
        return self._cat_cache[tid]

    def token_info(self, tid):
        tid = int(tid)
        return {"id": tid, "piece": self.tok.convert_ids_to_tokens(tid), "decoded": self.piece(tid)}

    @torch.no_grad()
    def run_condition(self, spec, selected_rows, max_new):
        """Run one feedback condition on all selected rows; return examples/per-row raw data."""
        m, W, Wf = self.m, self.W, self.Wf
        mode = spec["mode"]
        per_row = []
        steps_by_row = []
        for row in selected_rows:
            p_ids = row["p_ids"]
            inp = torch.tensor([p_ids], dtype=torch.long, device=self.device)
            cache = DynamicCache()
            out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
            h_post = out.hidden_states[-1][0, -1]                    # [d] bf16, post final norm
            h_pre = self.cap["pre"][0, -1]                            # [d] bf16, enters final norm
            logits = out.logits[0, -1].float()
            sanity_lmhead = None
            if spec.get("_sanity", False):
                ref = m.lm_head(h_post.view(1, 1, -1)).float().reshape(-1)
                sanity_lmhead = float((ref - logits).abs().max())

            gen_ids = []          # all generated ids including optional terminal EOS
            steps = []
            for t in range(max_new):
                l = logits.reshape(-1).float()
                finite_mask = torch.isfinite(l)
                n_nonfinite_logits = int((~finite_mask).sum().item())
                l_safe = torch.nan_to_num(l, nan=-1e30, posinf=1e30, neginf=-1e30)
                probs = torch.softmax(l_safe, dim=-1)
                top1_t, arg_t = torch.max(probs, dim=-1)
                top1 = float(top1_t.item())
                ent = float(-(probs * probs.clamp_min(1e-30).log()).sum().item())
                nxt = int(arg_t.item())
                # top-k list for logging / soft controls
                hnorm = float(h_post.float().norm().item())
                prenorm = float(h_pre.float().norm().item())
                emb_am = float(self.emb_norms[nxt].item())
                w_am = Wf[nxt].reshape(1, -1)
                cos_post = float(F.cosine_similarity(h_post.float().reshape(1, -1), w_am).item())
                cos_pre = float(F.cosine_similarity(h_pre.float().reshape(1, -1), w_am).item())
                rec = {
                    "t": t, "argmax": nxt, "is_eos": nxt == L.EOS,
                    "top1": top1, "entropy": ent,
                    "h_norm": hnorm, "prenorm_norm": prenorm,
                    "argmax_embed_norm": emb_am,
                    "cos_postnorm_h_vs_argmax_embed": fnum(cos_post),
                    "cos_prenorm_h_vs_argmax_embed": fnum(cos_pre),
                    "nonfinite_logits": n_nonfinite_logits,
                    "nonfinite_h": int((not math.isfinite(hnorm)) or (not math.isfinite(prenorm))),
                    "input_norm": None,
                }
                gen_ids.append(nxt)
                steps.append(rec)
                if nxt == L.EOS or t == max_new - 1:
                    break
                # ---------------- build the next input vector (the only between-condition difference)
                if mode == "token":
                    e = W[nxt].view(1, 1, -1).to(torch.bfloat16)
                elif mode == "raw_post":
                    e = h_post.view(1, 1, -1).to(torch.bfloat16)
                elif mode == "raw_pre":
                    e = h_pre.view(1, 1, -1).to(torch.bfloat16)
                elif mode == "matched_post":
                    v = h_post.float().reshape(-1)
                    target = float(spec["target_l2"]) * float(spec["alpha"])
                    e = (v * (target / v.norm().clamp_min(1e-12))).view(1, 1, -1).to(torch.bfloat16)
                elif mode == "matched_pre":
                    v = h_pre.float().reshape(-1)
                    target = float(spec["target_l2"]) * float(spec["alpha"])
                    e = (v * (target / v.norm().clamp_min(1e-12))).view(1, 1, -1).to(torch.bfloat16)
                elif mode == "soft_full":
                    p = torch.softmax(l_safe / float(spec["soft_temperature"]), dim=-1)
                    e = (p @ Wf).view(1, 1, -1).to(torch.bfloat16)
                elif mode == "soft_topk":
                    k = min(int(spec["topk"]), l_safe.numel())
                    tv, ti = torch.topk(l_safe / float(spec["soft_temperature"]), k)
                    p = torch.softmax(tv, dim=-1)
                    e = (p @ Wf[ti]).view(1, 1, -1).to(torch.bfloat16)
                else:
                    raise ValueError("unknown mode %r" % (mode,))
                steps[-1]["input_norm"] = float(e.float().norm().item())
                out = m(inputs_embeds=e, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
                h_post = out.hidden_states[-1][0, -1]
                h_pre = self.cap["pre"][0, -1]
                logits = out.logits[0, -1].float()

            per_row.append(self._summarize_row(row, spec, gen_ids, steps, sanity_lmhead))
            steps_by_row.append(steps)
        return per_row, steps_by_row

    # ------------------------------------------------------------------ per-row metrics
    def _summarize_row(self, row, spec, gen_ids, steps, sanity_lmhead):
        tok = self.tok
        ended_eos = bool(gen_ids and gen_ids[-1] == L.EOS)
        content = gen_ids[:-1] if ended_eos else list(gen_ids)
        text = tok.decode(content, skip_special_tokens=True)
        n_steps = len(steps)
        n_content = len(content)
        cnt = Counter(content)
        distinct = len(cnt)
        top_tid, top_count = (cnt.most_common(1)[0] if cnt else (None, 0))
        top3 = [{"id": int(t), **{k: v for k, v in self.token_info(t).items() if k != "id"}, "count": int(c),
                 "frac": frac(c, n_content)} for t, c in cnt.most_common(3)]
        # runs of identical token ids within row
        runs = []
        if content:
            cur = 1
            for a, b in zip(content[:-1], content[1:]):
                if a == b:
                    cur += 1
                else:
                    runs.append(cur)
                    cur = 1
            runs.append(cur)
        longest_run = max(runs) if runs else 0
        n_runs = len(runs)
        # immediate repeats
        n_pairs = max(n_content - 1, 0)
        n_repeats = sum(1 for t in range(1, n_content) if content[t] == content[t - 1])
        first_repeat = next((t for t in range(1, n_content) if content[t] == content[t - 1]), None)
        first_triple = next((t for t in range(0, n_content - 2)
                             if content[t] == content[t + 1] == content[t + 2]), None)
        first10, last10 = content[:10], content[-10:] if content else []
        def top_share(ids):
            if not ids:
                return None
            return max(Counter(ids).values()) / len(ids)
        def nuniq(ids):
            return len(set(ids)) if ids else 0
        # char stats
        ch = Counter(text)
        total_chars = len(text)
        nonspace = Counter({c: n for c, n in ch.items() if not c.isspace()})
        top_char = ch.most_common(1)[0] if ch else (None, 0)
        top_nonws = nonspace.most_common(1)[0] if nonspace else (None, 0)
        # '=' / '####' / arithmetic lines
        eq_count = text.count("=")
        has_eq = eq_count > 0
        has_hash4 = "####" in text
        eq_lines = sum(1 for ln in text.split("\n") if "=" in ln)
        parsed = parse_lines(text)
        n_parse = len(parsed)
        n_wrong = sum(1 for e in parsed if e["wrong"])
        n_arith_ok = n_parse - n_wrong
        answer = L.extract_answer(text)
        ok = bool(L.is_correct(text, row["gold"]))
        # token categories
        cat_counts = Counter()
        for tid in content:
            for c in self.token_cats(tid):
                cat_counts[c] += 1
        # step aggregates for this row
        def s_mean(key, pred=None):
            vals = [float(s[key]) for s in steps if s.get(key) is not None and (pred is None or pred(s))]
            return fnum(mean(vals))
        trace = []
        for s in steps[:12]:
            trace.append({"t": s["t"], "token_id": s["argmax"], "piece": self.piece(s["argmax"]),
                          "is_eos": s["is_eos"], "top1": safe_round(s["top1"], 5),
                          "entropy": safe_round(s["entropy"], 5), "h_norm": safe_round(s["h_norm"], 3),
                          "prenorm_norm": safe_round(s["prenorm_norm"], 3),
                          "input_norm": safe_round(s["input_norm"], 5) if s["input_norm"] is not None else None})
        return {
            "index": row["index"], "id": row["id"], "gold": row["gold"], "question": row["question"],
            "prompt_tokens": len(row["p_ids"]), "target_tokens": len(row["t_ids"]),
            "report_gen": row["report_gen"], "report_ok": row["report_ok"],
            "text": text, "gen_ids": [int(x) for x in content], "n_steps": n_steps,
            "n_content_tokens": n_content, "ended_with_eos": ended_eos,
            "matches_report_pred": bool(text == row["report_gen"]),
            "answer": answer, "answered": answer is not None, "ok": ok,
            "ok_matches_report": bool(ok == row["report_ok"]),
            "distinct_tokens": distinct, "distinct_token_ratio": frac(distinct, n_content),
            "top_token": ({"id": int(top_tid), **{k: v for k, v in self.token_info(top_tid).items() if k != "id"},
                           "count": int(top_count), "frac": frac(top_count, n_content)} if top_tid is not None else None),
            "top_tokens_top3": top3,
            "longest_identical_token_run": int(longest_run), "n_runs": int(n_runs),
            "mean_run_length": frac(n_content, n_runs), "n_immediate_repeats": int(n_repeats),
            "immediate_repeat_fraction": frac(n_repeats, n_pairs),
            "first_repeat_step": first_repeat, "first_triple_step": first_triple,
            "top_token_frac_first10": fnum(top_share(first10)), "top_token_frac_last10": fnum(top_share(last10)),
            "distinct_first10": nuniq(first10), "distinct_last10": nuniq(last10),
            "total_chars": total_chars, "distinct_chars": len(ch),
            "top_char": ({"char": top_char[0], "count": int(top_char[1]), "frac": frac(top_char[1], total_chars)} if total_chars else None),
            "top_nonwhitespace_char": ({"char": top_nonws[0], "count": int(top_nonws[1]),
                                        "frac": frac(top_nonws[1], total_chars)} if total_chars else None),
            "top_char_frac": fnum(frac(top_char[1], total_chars)) if total_chars else None,
            "top_char_ge_0.5": bool(total_chars and top_char[1] / total_chars >= 0.5),
            "top_char_ge_0.9": bool(total_chars and top_char[1] / total_chars >= 0.9),
            "single_unique_char_text": bool(total_chars > 1 and len(ch) == 1),
            "single_unique_token_row": bool(n_content > 1 and distinct == 1),
            "has_equals": has_eq, "equals_count": int(eq_count), "equals_lines": int(eq_lines),
            "has_hash4": has_hash4,
            "n_parseable_arith_lines": int(n_parse), "n_arith_correct_lines": int(n_arith_ok),
            "n_arith_wrong_lines": int(n_wrong),
            "parsed_lines": [{"line": e["line"], "left": e["left"], "value": e["value"], "rhs": e["rhs"],
                              "wrong": bool(e["wrong"])} for e in parsed],
            "cat_counts": {k: int(v) for k, v in cat_counts.items()},
            "row_mean_top1": s_mean("top1"), "row_mean_entropy": s_mean("entropy"),
            "row_mean_top1_feedback": s_mean("top1", lambda s: s["t"] >= 1),
            "row_mean_entropy_feedback": s_mean("entropy", lambda s: s["t"] >= 1),
            "row_mean_h_norm": s_mean("h_norm"), "row_mean_prenorm_norm": s_mean("prenorm_norm"),
            "row_mean_cos_post": s_mean("cos_postnorm_h_vs_argmax_embed"),
            "row_mean_cos_pre": s_mean("cos_prenorm_h_vs_argmax_embed"),
            "row_finite": all(s["nonfinite_logits"] == 0 and s["nonfinite_h"] == 0 for s in steps),
            "sanity_lmhead_max_abs_diff": sanity_lmhead,
            "trace_first12": trace,
        }

    # ------------------------------------------------------------------ per-condition aggregate
    def aggregate(self, cond_name, spec, per_row, steps_by_row, ctx):
        V = ctx["V"]
        target = ctx["target_l2"]
        vocab_mean = ctx["vocab_mean_l2"]
        vocab_min = ctx["vocab_min_l2"]
        vocab_max = ctx["vocab_max_l2"]
        vocab_p1 = ctx["vocab_p1_l2"]
        vocab_p99 = ctx["vocab_p99_l2"]
        base_min = ctx["baseline_token_min_l2"]
        base_max = ctx["baseline_token_max_l2"]

        all_steps = [s for ss in steps_by_row for s in ss]
        total_steps = len(all_steps)
        content_ids = [int(tid) for r in per_row for tid in r["gen_ids"]]
        total_content = len(content_ids)
        gcnt = Counter(content_ids)
        n_rows = len(per_row)

        # ---- token stats
        distinct_global = len(gcnt)
        top_token_global = None
        if gcnt:
            tid, c = gcnt.most_common(1)[0]
            top_token_global = {"id": int(tid), **{k: v for k, v in self.token_info(tid).items() if k != "id"},
                                "count": int(c), "frac": frac(c, total_content)}
        top_tokens = [{"id": int(tid), **{k: v for k, v in self.token_info(tid).items() if k != "id"},
                       "count": int(c), "frac": frac(c, total_content)} for tid, c in gcnt.most_common(8)]

        # ---- chars
        all_text = "".join(r["text"] for r in per_row)
        ch = Counter(all_text)
        nonspace = Counter({c: n for c, n in ch.items() if not c.isspace()})
        total_chars = len(all_text)
        top_chars = [{"char": c, "count": int(n), "frac": frac(n, total_chars)} for c, n in ch.most_common(8)]
        top_nonws_chars = [{"char": c, "count": int(n), "frac": frac(n, total_chars)} for c, n in nonspace.most_common(8)]

        # ---- runs / repeats
        n_runs_total = sum(r["n_runs"] for r in per_row)
        rep_num = sum(r["n_immediate_repeats"] for r in per_row)
        rep_den = sum(max(r["n_content_tokens"] - 1, 0) for r in per_row)

        # ---- truth / parse / equals
        n_correct = sum(1 for r in per_row if r["ok"])
        n_answered = sum(1 for r in per_row if r["answered"])
        rows_eq = sum(1 for r in per_row if r["has_equals"])
        rows_hash4 = sum(1 for r in per_row if r["has_hash4"])
        parse_total = sum(r["n_parseable_arith_lines"] for r in per_row)
        arith_ok = sum(r["n_arith_correct_lines"] for r in per_row)
        arith_wrong = sum(r["n_arith_wrong_lines"] for r in per_row)
        rows_parse = sum(1 for r in per_row if r["n_parseable_arith_lines"] > 0)
        rows_eq_no_parse = sum(1 for r in per_row if r["has_equals"] and r["n_parseable_arith_lines"] == 0)

        # ---- token categories
        cats = Counter()
        for r in per_row:
            for k, v in r["cat_counts"].items():
                cats[k] += v

        # ---- norm blocks
        def block(vals, ref_target):
            vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            st = vstat(vals)
            outside_v = sum(1 for v in vals if v < vocab_min or v > vocab_max)
            outside_p = sum(1 for v in vals if v < vocab_p1 or v > vocab_p99)
            outside_b = sum(1 for v in vals if v < base_min or v > base_max)
            st.update({
                "ratio_mean_to_target_l2": frac(st["mean"], ref_target) if st["mean"] is not None else None,
                "ratio_mean_to_vocab_mean_l2": frac(st["mean"], vocab_mean) if st["mean"] is not None else None,
                "n_outside_vocab_minmax": int(outside_v), "frac_outside_vocab_minmax": frac(outside_v, len(vals)),
                "n_outside_vocab_p1_p99": int(outside_p), "frac_outside_vocab_p1_p99": frac(outside_p, len(vals)),
                "n_outside_baseline_token_minmax": int(outside_b), "frac_outside_baseline_token_minmax": frac(outside_b, len(vals)),
            })
            return st

        h_all = [s["h_norm"] for s in all_steps]
        h_fb = [s["h_norm"] for s in all_steps if s["t"] >= 1]
        pre_all = [s["prenorm_norm"] for s in all_steps]
        pre_fb = [s["prenorm_norm"] for s in all_steps if s["t"] >= 1]
        inp_norms = [s["input_norm"] for s in all_steps if s["input_norm"] is not None]

        cos_post_all = [s["cos_postnorm_h_vs_argmax_embed"] for s in all_steps]
        cos_post_fb = [s["cos_postnorm_h_vs_argmax_embed"] for s in all_steps if s["t"] >= 1]
        cos_pre_all = [s["cos_prenorm_h_vs_argmax_embed"] for s in all_steps]
        cos_pre_fb = [s["cos_prenorm_h_vs_argmax_embed"] for s in all_steps if s["t"] >= 1]
        argmax_emb_norms = [s["argmax_embed_norm"] for s in all_steps]

        # ---- per-step records for bucket/by-step tables
        flat = []
        for rr, ss in zip(per_row, steps_by_row):
            prev_content = None
            for s in ss:
                prev_same = None
                if not s["is_eos"]:
                    if s["t"] >= 1 and prev_content is not None:
                        prev_same = bool(prev_content == s["argmax"])
                    prev_content = s["argmax"]
                flat.append((s["t"], s, prev_same))

        def step_table(entries):
            top1s = [e[1]["top1"] for e in entries]
            ents = [e[1]["entropy"] for e in entries]
            hns = [e[1]["h_norm"] for e in entries]
            prs = [e[1]["prenorm_norm"] for e in entries]
            ins = [e[1]["input_norm"] for e in entries if e[1]["input_norm"] is not None]
            content = [e for e in entries if not e[1]["is_eos"]]
            tids = [e[1]["argmax"] for e in content]
            tc = Counter(tids)
            top_t = None
            if tc:
                tid, c = tc.most_common(1)[0]
                top_t = {"id": int(tid), "decoded": self.piece(tid), "count": int(c), "frac": frac(c, len(tids))}
            cats_b = Counter()
            for tid in tids:
                for c in self.token_cats(tid):
                    cats_b[c] += 1
            rep = [e[2] for e in entries if e[2] is not None]
            return {
                "n_steps": len(entries), "n_content_steps": len(content),
                "mean_top1": mean(top1s), "mean_entropy": mean(ents),
                "mean_h_norm": mean(hns), "mean_prenorm_norm": mean(prs),
                "mean_input_norm": mean(ins),
                "distinct_argmax_tokens": len(tc), "top_argmax_token": top_t,
                "argmax_repeat_prev_frac": frac(sum(1 for x in rep if x), len(rep)),
                "non_ascii_token_frac": frac(cats_b["non_ascii"], len(tids)),
                "whitespace_only_token_frac": frac(cats_b["whitespace_only"], len(tids)),
            }

        buckets_spec = [("step0", 0, 0), ("steps1_4", 1, 4), ("steps5_9", 5, 9), ("steps10_19", 10, 19),
                        ("steps20_39", 20, 39), ("steps40_55", 40, 55)]
        by_bucket = {}
        for name, lo, hi in buckets_spec:
            ent = [(t, s, p) for (t, s, p) in flat if lo <= t <= hi]
            if ent:
                by_bucket[name] = step_table(ent)
        by_step = {}
        for t in range(ctx["max_new"]):
            ent = [(tt, s, p) for (tt, s, p) in flat if tt == t]
            if ent:
                by_step[str(t)] = step_table(ent)

        first_tokens = Counter(r["gen_ids"][0] for r in per_row if r["gen_ids"])
        first_token_top = [{"id": int(tid), "decoded": self.piece(tid), "count": int(c),
                            "frac": frac(c, sum(first_tokens.values()))} for tid, c in first_tokens.most_common(5)]

        first_rep = [r["first_repeat_step"] for r in per_row if r["first_repeat_step"] is not None]
        first_tri = [r["first_triple_step"] for r in per_row if r["first_triple_step"] is not None]

        # examples
        full = [{"index": r["index"], "id": r["id"], "gold": r["gold"], "text": r["text"], "ok": r["ok"],
                 "n_content_tokens": r["n_content_tokens"], "ended_with_eos": r["ended_with_eos"],
                 "top_token": r["top_token"]}
                for r in per_row[:5]]
        short_rows = sorted(per_row, key=lambda r: (r["n_content_tokens"], r["index"]))[:2]
        short = [{"index": r["index"], "id": r["id"], "gold": r["gold"], "text": r["text"], "ok": r["ok"],
                  "n_content_tokens": r["n_content_tokens"], "ended_with_eos": r["ended_with_eos"]}
                 for r in short_rows]

        return {
            "spec": {k: v for k, v in spec.items() if not k.startswith("_")},
            "n_rows": n_rows,
            "correct": int(n_correct), "accuracy": frac(n_correct, n_rows),
            "answered": int(n_answered), "answer_parse_rate": frac(n_answered, n_rows),
            "rows_ending_eos": int(sum(1 for r in per_row if r["ended_with_eos"])),
            "rows_ending_eos_rate": frac(sum(1 for r in per_row if r["ended_with_eos"]), n_rows),
            "total_steps": int(total_steps), "total_content_tokens": int(total_content),
            "total_distinct_tokens": int(distinct_global),
            "distinct_token_ratio": frac(distinct_global, total_content),
            "mean_row_distinct_token_ratio": mean([r["distinct_token_ratio"] for r in per_row]),
            "median_row_distinct_token_ratio": fnum(statistics.median([r["distinct_token_ratio"] for r in per_row
                                                                        if r["distinct_token_ratio"] is not None]))
            if any(r["distinct_token_ratio"] is not None for r in per_row) else None,
            "mean_row_distinct_tokens": mean([r["distinct_tokens"] for r in per_row]),
            "top_token": top_token_global, "top_tokens_top8": top_tokens,
            "total_chars": int(total_chars), "total_distinct_chars": len(ch),
            "top_chars_top8": top_chars, "top_nonwhitespace_chars_top8": top_nonws_chars,
            "top_char": top_chars[0] if top_chars else None,
            "top_nonwhitespace_char": top_nonws_chars[0] if top_nonws_chars else None,
            "rows_top_char_ge_0.5": int(sum(1 for r in per_row if r["top_char_ge_0.5"])),
            "rows_top_char_ge_0.9": int(sum(1 for r in per_row if r["top_char_ge_0.9"])),
            "rows_single_unique_char_text": int(sum(1 for r in per_row if r["single_unique_char_text"])),
            "rows_single_unique_token": int(sum(1 for r in per_row if r["single_unique_token_row"])),
            "longest_identical_token_run": int(max((r["longest_identical_token_run"] for r in per_row), default=0)),
            "mean_row_longest_identical_run": mean([r["longest_identical_token_run"] for r in per_row]),
            "mean_run_length_all_runs": frac(total_content, n_runs_total),
            "mean_row_mean_run_length": mean([r["mean_run_length"] for r in per_row]),
            "n_immediate_repeats": int(rep_num), "immediate_repeat_denominator": int(rep_den),
            "immediate_repeat_fraction": frac(rep_num, rep_den),
            "mean_row_immediate_repeat_fraction": mean([r["immediate_repeat_fraction"] for r in per_row]),
            "mean_top1_prob": mean([s["top1"] for s in all_steps]),
            "mean_row_mean_top1_prob": mean([r["row_mean_top1"] for r in per_row]),
            "mean_entropy_nats": mean([s["entropy"] for s in all_steps]),
            "mean_row_mean_entropy_nats": mean([r["row_mean_entropy"] for r in per_row]),
            "feedback_steps_mean_top1_prob": mean([s["top1"] for s in all_steps if s["t"] >= 1]),
            "feedback_steps_mean_entropy_nats": mean([s["entropy"] for s in all_steps if s["t"] >= 1]),
            "step0_mean_top1_prob": mean([s["top1"] for s in all_steps if s["t"] == 0]),
            "step0_mean_entropy_nats": mean([s["entropy"] for s in all_steps if s["t"] == 0]),
            "max_entropy_uniform_nats": math.log(V),
            "by_step": by_step, "by_bucket": by_bucket,
            "first_token_top5": first_token_top,
            "first_repeat_step": ({"n_rows_with_repeat": len(first_rep), "mean": mean(first_rep),
                                   "median": fnum(statistics.median(first_rep)) if first_rep else None,
                                   "min": min(first_rep) if first_rep else None, "max": max(first_rep) if first_rep else None,
                                   "n_rows_repeat_by_step5": int(sum(1 for x in first_rep if x <= 5)),
                                   "n_rows_repeat_by_step10": int(sum(1 for x in first_rep if x <= 10))}),
            "first_triple_step": ({"n_rows_with_triple": len(first_tri),
                                   "median": fnum(statistics.median(first_tri)) if first_tri else None,
                                   "min": min(first_tri) if first_tri else None, "max": max(first_tri) if first_tri else None,
                                   "n_rows_triple_by_step5": int(sum(1 for x in first_tri if x <= 5)),
                                   "n_rows_triple_by_step10": int(sum(1 for x in first_tri if x <= 10))}),
            "mean_top_token_frac_first10": mean([r["top_token_frac_first10"] for r in per_row]),
            "mean_top_token_frac_last10": mean([r["top_token_frac_last10"] for r in per_row]),
            "rows_top_token_frac_first10_ge_0.8": int(sum(1 for r in per_row if (r["top_token_frac_first10"] or 0) >= 0.8)),
            "rows_top_token_frac_last10_ge_0.8": int(sum(1 for r in per_row if (r["top_token_frac_last10"] or 0) >= 0.8)),
            "mean_distinct_tokens_first10": mean([r["distinct_first10"] for r in per_row]),
            "mean_distinct_tokens_last10": mean([r["distinct_last10"] for r in per_row]),
            "token_categories": {
                "total_content_tokens": int(total_content),
                "non_ascii": int(cats["non_ascii"]), "non_ascii_frac": frac(cats["non_ascii"], total_content),
                "control": int(cats["control"]), "control_frac": frac(cats["control"], total_content),
                "control_nonws": int(cats["control_nonws"]), "control_nonws_frac": frac(cats["control_nonws"], total_content),
                "whitespace_only": int(cats["whitespace_only"]), "whitespace_only_frac": frac(cats["whitespace_only"], total_content),
                "empty_decoded_piece": int(cats["empty"]), "empty_decoded_piece_frac": frac(cats["empty"], total_content),
                "special_in_content": int(sum(1 for tid in content_ids if tid in self.special_ids)),
            },
            "equals_hash_arith": {
                "rows_with_equals": int(rows_eq), "rows_with_equals_frac": frac(rows_eq, n_rows),
                "rows_with_hash4": int(rows_hash4), "rows_with_hash4_frac": frac(rows_hash4, n_rows),
                "total_equals_chars": int(sum(r["equals_count"] for r in per_row)),
                "total_equals_lines": int(sum(r["equals_lines"] for r in per_row)),
                "total_parseable_arith_lines": int(parse_total),
                "rows_with_parseable_arith_line": int(rows_parse),
                "rows_with_equals_but_no_parseable_arith": int(rows_eq_no_parse),
                "arith_correct_lines": int(arith_ok), "arith_wrong_lines": int(arith_wrong),
            },
            "postnorm_h_norm": {"all_steps": block(h_all, target), "feedback_steps": block(h_fb, target)},
            "prenorm_h_norm": {"all_steps": block(pre_all, target), "feedback_steps": block(pre_fb, target)},
            "feedback_input_norm": block(inp_norms, target),
            "argmax_embed_norm": vstat(argmax_emb_norms),
            "cos_postnorm_h_vs_argmax_embed": {"all_steps": vstat(cos_post_all), "feedback_steps": vstat(cos_post_fb)},
            "cos_prenorm_h_vs_argmax_embed": {"all_steps": vstat(cos_pre_all), "feedback_steps": vstat(cos_pre_fb)},
            "nonfinite": {
                "steps_with_nonfinite_logits": int(sum(1 for s in all_steps if s["nonfinite_logits"] > 0)),
                "steps_with_nonfinite_h": int(sum(1 for s in all_steps if s["nonfinite_h"] > 0)),
                "max_nonfinite_logits_in_a_step": int(max((s["nonfinite_logits"] for s in all_steps), default=0)),
                "rows_all_finite": int(sum(1 for r in per_row if r["row_finite"])),
            },
            "examples": {"full_outputs": full, "short_outputs": short},
            "per_row": per_row,
        }


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Latent/hidden-vector feedback vs token feedback on Qwen2.5-0.5B + MAWPS LoRA")
    ap.add_argument("--model_dir", default=r"models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default=r"ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default=r"data/real/calc_mawps.json")
    ap.add_argument("--report", default=r"reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--out_json", default=str(HERE / "latent_feedback.json"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--length_min", type=int, default=10)
    ap.add_argument("--length_max", type=int, default=40)
    ap.add_argument("--alphas", default="0.25,0.5,1.0,2.0")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--soft_temperature", type=float, default=1.0)
    ap.add_argument("--conditions", default="all",
                    help="'all' or comma list from: token_feedback,raw_postnorm_h,raw_prenorm_h,"
                         "normmatched_h_x*,prenorm_matched_h_x1.0,vocabmean_matched_h_x1.0,soft_embed_full,soft_embed_topk64")
    ap.add_argument("--quick", action="store_true", help="smoke test: token_feedback + raw_postnorm_h + soft_embed_full (use with --n 2)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log_path", default="")
    args = ap.parse_args()

    out_json = Path(args.out_json)
    if not out_json.is_absolute():
        out_json = (ROOT / out_json).resolve()
    log_lines = []

    def log(msg):
        line = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        log_lines.append(line)
        if args.log_path:
            try:
                Path(args.log_path).write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            except Exception:
                pass

    def set_seed(seed):
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    set_seed(args.seed)
    t_start = time.time()
    dev = args.device
    log("torch %s transformers %s cuda %s" % (torch.__version__, TRANSFORMERS_VERSION, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"))

    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    rows_all, selected, sel_meta = select_rows(tok, args.data, args.report, args.n, args.length_min, args.length_max, args.seed)
    for r in selected:
        r["p_ids"] = r["p_ids"]   # keep; serialized separately below
    log("selected %d rows (indices=%s)" % (len(selected), [r["index"] for r in selected]))

    # ---------------- model + adapter
    m_args = types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0)
    t0 = time.time()
    m = L.load_model(m_args, dev, lora=True, adapter_path=args.adapter_path)
    load_seconds = time.time() - t0
    lora_sd = torch.load(args.adapter_path, map_location="cpu", weights_only=True)
    m_keys = set(m.state_dict().keys())
    bad = [k for k in lora_sd if k not in m_keys]
    missing = [k for k in lora_sd if k not in m_keys]
    n_lora_model = sum(1 for n, _ in m.named_parameters() if ("lora_A" in n) or ("lora_B" in n))
    log("adapter loaded: %d tensors, bad=%d, lora params=%d, %.2fs" % (len(lora_sd), len(bad), n_lora_model, load_seconds))
    if bad:
        raise RuntimeError("adapter keys missing from model: %s" % bad[:3])
    m.eval()
    m.config.use_cache = True

    W = m.model.embed_tokens.weight.detach()          # [V,d] bf16 (tied with lm_head)
    Wf = W.float()
    emb_norms = torch.linalg.vector_norm(Wf, dim=-1)  # L2 norms, fp32 [V]
    V, d = int(W.shape[0]), int(W.shape[1])

    def tensor_stat(t):
        vals = [float(x) for x in t.detach().float().cpu().reshape(-1).tolist()]
        return {"n": len(vals), "mean": mean(vals), "median": float(statistics.median(vals)), "std": float(statistics.pstdev(vals)),
                "min": min(vals), "max": max(vals), "p1": quantile(vals, 0.01), "p5": quantile(vals, 0.05),
                "p95": quantile(vals, 0.95), "p99": quantile(vals, 0.99)}

    vocab_stats = tensor_stat(emb_norms)
    log("vocab embed L2: mean=%.4f median=%.4f min=%.4f max=%.4f" % (vocab_stats["mean"], vocab_stats["median"], vocab_stats["min"], vocab_stats["max"]))

    # ---------------- condition specs (baseline first, target computed after it)
    alphas = [float(a) for a in args.alphas.split(",") if a.strip()]
    all_names = ["token_feedback"] + [a for a in ["raw_postnorm_h", "raw_prenorm_h"]]
    all_names += ["normmatched_h_x%s" % str(a) for a in alphas]
    all_names += ["prenorm_matched_h_x1.0", "vocabmean_matched_h_x1.0", "soft_embed_full", "soft_embed_topk64"]
    if args.quick:
        chosen_names = ["token_feedback", "raw_postnorm_h", "soft_embed_full"]
    elif args.conditions == "all":
        chosen_names = all_names
    else:
        chosen_names = [c.strip() for c in args.conditions.split(",") if c.strip()]
        for c in chosen_names:
            if c not in all_names:
                raise SystemExit("unknown condition %r; valid: %s" % (c, all_names))

    runner = Runner(m, tok, W, emb_norms, dev)
    results = {}
    baseline_per_row = None
    baseline_steps = None
    target_info = None
    baseline_report_exact = None

    def save_json():
        payload = {
            "meta": {
                "script": "latent_feedback.py", "created_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds_so_far": round(time.time() - t_start, 2),
                "python": sys.version.split()[0], "torch": torch.__version__, "transformers": TRANSFORMERS_VERSION,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device,
            },
            "config": config,
            "selection": {**sel_meta, "selected": [
                {"index": r["index"], "id": r["id"], "gold": r["gold"], "question": r["question"],
                 "prompt_tokens": len(r["p_ids"]), "target_tokens": len(r["t_ids"]),
                 "report_gen": r["report_gen"], "report_ok": r["report_ok"],
                 "baseline_ok": results["token_feedback"]["per_row"][k]["ok"] if "token_feedback" in results else None,
                 "baseline_matches_report": results["token_feedback"]["per_row"][k]["matches_report_pred"] if "token_feedback" in results else None,
                 "baseline_text": results["token_feedback"]["per_row"][k]["text"] if "token_feedback" in results else None}
                for k, r in enumerate(selected)]},
            "embedding_stats": {"d_model": d, "vocab_size": V, "vocab_l2_norms": vocab_stats,
                                "vocab_l2_mean": vocab_mean_l2, "vocab_rms_mean": quantile_rms(vocab_mean_l2, d)},
            "norm_targets": target_info,
            "baseline_vs_report": baseline_report_exact,
            "conditions": results,
            "head_to_head": head_to_head,
        }
        tmp = out_json.with_suffix(out_json.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
        os.replace(tmp, out_json)

    vocab_mean_l2 = float(emb_norms.mean().item())
    config = {
        "model_dir": args.model_dir, "adapter_path": args.adapter_path, "lora_r": 32, "lora_alpha": 64.0,
        "n_rows": args.n, "max_new": args.max_new, "seed": args.seed, "greedy": True,
        "selection_length_range_tokens": [args.length_min, args.length_max], "alphas": alphas,
        "soft_temperature": args.soft_temperature, "soft_topk": args.topk,
        "prompt_format": "Question: {question}\\nAnswer:", "prompt_padding": "none (batch=1, KV-cache loop; report used left-pad S=64 with pad masked)",
        "eos_token_id": int(L.EOS), "pad_token_id": int(L.PAD), "eos_stop": True,
        "adapter_tensors_loaded": len(lora_sd), "adapter_lora_params_in_model": n_lora_model, "model_load_seconds": load_seconds,
        "dtype": "bfloat16 base; fp32 LoRA branch; logits/metrics fp32; soft rows computed fp32 then cast bf16 for inputs_embeds",
        "norm_definition": "L2 norm; RMS = L2/sqrt(d); primary target = mean L2 over token embeddings of this subset's baseline CoT outputs; alpha sweep multiplies target by alpha",
        "definitions": {
            "content_tokens": "generated ids excluding terminal EOS; all token/char/repeat metrics use content tokens; top1/entropy/h-norm use all decoding steps incl. EOS step unless stated 'feedback_steps' (t>=1)",
            "immediate_repeat_fraction": "share of adjacent content-token pairs within a row with identical token id",
            "mean_run_length_all_runs": "total content tokens / number of maximal runs of identical token ids",
            "parseable_arith_line": "sentinel_probe.parse_lines rule: line without '####', contains '=', left side safe_eval-able, number after last '='; arithmetic-correct if close to rhs",
            "top1_prob": "max softmax(logits) in fp32", "entropy_nats": "Shannon entropy of softmax(logits) in nats; uniform max = ln(151936)=11.93",
            "feedback_input_norm": "L2 norm of the exact vector fed as inputs_embeds at each feedback transition (after any scaling/cast)",
            "token_category": "per-token tok.decode([id], errors='replace'): non-ASCII, control (Cc/Cf/Cs/Co/Cn), whitespace-only, special",
        },
    }
    head_to_head = None
    results = {}

    def make_spec(name, target_l2):
        if name == "token_feedback":
            return {"name": name, "mode": "token", "family": "baseline", "_sanity": True,
                    "description": "standard feedback: inputs_embeds = token embedding of argmax token"}
        if name == "raw_postnorm_h":
            return {"name": name, "mode": "raw_post", "family": "raw_hidden",
                    "description": "inputs_embeds = h_post (the post-final-RMSNorm hidden vector that produced the logits); norm not adjusted"}
        if name == "raw_prenorm_h":
            return {"name": name, "mode": "raw_pre", "family": "raw_hidden",
                    "description": "inputs_embeds = residual-stream vector entering the final RMSNorm (captured by forward_pre_hook on model.norm); norm not adjusted"}
        if name.startswith("normmatched_h_x"):
            a = float(name[len("normmatched_h_x"):])
            return {"name": name, "mode": "matched_post", "family": "normmatched_hidden",
                    "alpha": a, "target_l2": float(target_l2), "target_norm_name": "baseline_selected_cot_tokens_mean_l2",
                    "description": "inputs_embeds = h_post * (alpha*target_L2 / ||h_post||_2), target=%.6f, alpha=%g" % (target_l2, a)}
        if name == "prenorm_matched_h_x1.0":
            return {"name": name, "mode": "matched_pre", "family": "normmatched_hidden",
                    "alpha": 1.0, "target_l2": float(target_l2), "target_norm_name": "baseline_selected_cot_tokens_mean_l2",
                    "description": "inputs_embeds = h_pre * (target_L2 / ||h_pre||_2) (pre-final-norm residual stream, norm matched)"}
        if name == "vocabmean_matched_h_x1.0":
            return {"name": name, "mode": "matched_post", "family": "normmatched_hidden",
                    "alpha": 1.0, "target_l2": float(vocab_mean_l2), "target_norm_name": "vocab_mean_l2",
                    "description": "inputs_embeds = h_post * (vocab_mean_L2 / ||h_post||_2), vocab_mean_L2=%.6f" % vocab_mean_l2}
        if name == "soft_embed_full":
            return {"name": name, "mode": "soft_full", "family": "soft_embedding", "soft_temperature": args.soft_temperature,
                    "description": "inputs_embeds = softmax(logits/T) @ embed_tokens.weight, T=%g, full vocab" % args.soft_temperature}
        if name == "soft_embed_topk64":
            return {"name": name, "mode": "soft_topk", "family": "soft_embedding", "soft_temperature": args.soft_temperature,
                    "topk": args.topk, "description": "inputs_embeds = top-k softmax(logits/T) @ embed_tokens.weight, k=%d, T=%g" % (args.topk, args.soft_temperature)}
        raise ValueError(name)

    def quantile_rms(l2, dim):
        return l2 / math.sqrt(dim)

    # ---------------- run conditions
    for ci, name in enumerate(chosen_names):
        t_c = time.time()
        if name == "token_feedback":
            spec = make_spec(name, 0.0)
        else:
            if target_info is None:
                raise SystemExit("token_feedback baseline must run before/with other conditions so the norm target is defined")
            spec = make_spec(name, target_info["primary_target"]["l2"])
        log("RUN %-32s (%d/%d) ..." % (name, ci + 1, len(chosen_names)))
        per_row, steps_by_row = runner.run_condition(spec, selected, args.max_new)
        results[name] = {"spec": spec, "per_row": per_row, "_steps": steps_by_row}
        if name == "token_feedback":
            baseline_per_row, baseline_steps = per_row, steps_by_row
            base_ids = [int(tid) for r in per_row for tid in r["gen_ids"]]
            base_norms = [float(emb_norms[tid].item()) for tid in base_ids]
            # full report CoT token occurrences (all 520 rows) for reference
            rep_full = json.load(open(args.report, encoding="utf-8"))["final"]["preds"]
            rep_ids = []
            for p in rep_full:
                rep_ids += tok.encode(p["gen"], add_special_tokens=False)
            rep_norms = [float(emb_norms[tid].item()) for tid in rep_ids] if rep_ids else []
            target_l2 = float(mean(base_norms))
            target_info = {
                "primary_target": {"name": "baseline_selected_cot_tokens_mean_l2", "l2": target_l2,
                                   "rms": target_l2 / math.sqrt(d), "n_token_occurrences": len(base_norms),
                                   "n_unique_tokens": len(set(base_ids)),
                                   "min_token_norm": min(base_norms), "max_token_norm": max(base_norms),
                                   "std_token_norm": float(statistics.pstdev(base_norms)),
                                   "median_token_norm": float(statistics.median(base_norms))},
                "secondary_vocab_mean_target": {"name": "vocab_mean_l2", "l2": vocab_mean_l2,
                                                "rms": vocab_mean_l2 / math.sqrt(d), "vocab_size": V},
                "report_full_520_rows_cot_tokens": {"n_token_occurrences": len(rep_norms),
                                                    "n_unique_tokens": len(set(rep_ids)),
                                                    "mean_l2": mean(rep_norms), "median_l2": float(statistics.median(rep_norms)) if rep_norms else None,
                                                    "min_l2": min(rep_norms) if rep_norms else None, "max_l2": max(rep_norms) if rep_norms else None},
                "alpha_sweep_targets_l2": {("%g" % a): target_l2 * a for a in alphas},
                "ratios": {
                    "raw_postnorm_h_vs_target": None, "raw_prenorm_h_vs_target": None,  # filled after those conditions
                },
            }
            baseline_report_exact = {
                "n": len(per_row),
                "exact_text_match_count": int(sum(1 for r in per_row if r["matches_report_pred"])),
                "ok_match_count": int(sum(1 for r in per_row if r["ok_matches_report"])),
                "report_ok_count_on_subset": int(sum(1 for r in per_row if r["report_ok"])),
                "custom_ok_count_on_subset": int(sum(1 for r in per_row if r["ok"])),
                "report_acc_on_subset": mean([1.0 if r["report_ok"] else 0.0 for r in per_row]),
                "custom_acc_on_subset": mean([1.0 if r["ok"] else 0.0 for r in per_row]),
                "sanity_lmhead_max_abs_diff_first_row": per_row[0]["sanity_lmhead_max_abs_diff"],
            }
            log("baseline: correct=%d/%d exact_report=%d/%d target_L2=%.5f vocab_mean_L2=%.5f (%.2fs)" % (
                baseline_report_exact["custom_ok_count_on_subset"], len(per_row),
                baseline_report_exact["exact_text_match_count"], len(per_row), target_l2, vocab_mean_l2, time.time() - t_c))

        # aggregate with the current context (target_info must exist for non-baseline; for baseline create temp ctx)
        if target_info is None:
            # baseline-only partial run: cannot form target yet; defer with placeholder context (not used for final json unless baseline only)
            base_ids_tmp = [int(tid) for r in per_row for tid in r["gen_ids"]]
            base_norms_tmp = [float(emb_norms[tid].item()) for tid in base_ids_tmp]
            tmp_target = float(mean(base_norms_tmp))
            ctx = {"V": V, "max_new": args.max_new, "target_l2": tmp_target, "vocab_mean_l2": vocab_mean_l2,
                   "vocab_min_l2": vocab_stats["min"], "vocab_max_l2": vocab_stats["max"],
                   "vocab_p1_l2": vocab_stats["p1"], "vocab_p99_l2": vocab_stats["p99"],
                   "baseline_token_min_l2": min(base_norms_tmp), "baseline_token_max_l2": max(base_norms_tmp)}
        else:
            ctx = {"V": V, "max_new": args.max_new, "target_l2": target_info["primary_target"]["l2"], "vocab_mean_l2": vocab_mean_l2,
                   "vocab_min_l2": vocab_stats["min"], "vocab_max_l2": vocab_stats["max"],
                   "vocab_p1_l2": vocab_stats["p1"], "vocab_p99_l2": vocab_stats["p99"],
                   "baseline_token_min_l2": target_info["primary_target"]["min_token_norm"],
                   "baseline_token_max_l2": target_info["primary_target"]["max_token_norm"]}
        agg = runner.aggregate(name, spec, per_row, steps_by_row, ctx)
        results[name] = {"spec": agg["spec"], "aggregate": agg, "per_row": per_row, "examples": agg["examples"]}
        elapsed = time.time() - t_c
        log("  done %-32s %5.1fs | acc=%s distinct_ratio=%.4f top_tok=%r frac=%.3f top1=%.4f ent=%.3f eq_rows=%d parse_lines=%d" % (
            name, elapsed, ("%d/%d" % (agg["correct"], agg["n_rows"])),
            agg["distinct_token_ratio"] or 0.0,
            (agg["top_token"] or {}).get("decoded"), (agg["top_token"] or {}).get("frac") or 0.0,
            agg["mean_top1_prob"] or float("nan"), agg["mean_entropy_nats"] or float("nan"),
            agg["equals_hash_arith"]["rows_with_equals"], agg["equals_hash_arith"]["total_parseable_arith_lines"]))
        # snapshot (without internal _steps) after each condition
        try:
            snapshot = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
            payload_tmp = {"meta": {"script": "latent_feedback.py", "elapsed_seconds_so_far": round(time.time() - t_start, 2)},
                           "config": config, "selection": sel_meta, "embedding_stats": {"d_model": d, "vocab_size": V, "vocab_l2_norms": vocab_stats},
                           "norm_targets": target_info, "baseline_vs_report": baseline_report_exact, "conditions": snapshot}
            tmp = out_json.with_suffix(out_json.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload_tmp, f, ensure_ascii=False, indent=1, allow_nan=False)
            os.replace(tmp, out_json)
        except Exception as e:
            log("WARN snapshot save failed: %r" % (e,))
        if target_info is not None and name == "raw_postnorm_h":
            target_info["ratios"]["raw_postnorm_h_vs_target"] = {
                "mean_h_norm_all_steps_over_target_l2": agg["postnorm_h_norm"]["all_steps"]["mean"] / ctx["target_l2"],
                "mean_h_norm_feedback_steps_over_target_l2": agg["postnorm_h_norm"]["feedback_steps"]["mean"] / ctx["target_l2"],
                "mean_h_norm_all_steps_over_vocab_mean_l2": agg["postnorm_h_norm"]["all_steps"]["mean"] / vocab_mean_l2,
            }
        if target_info is not None and name == "raw_prenorm_h":
            target_info["ratios"]["raw_prenorm_h_vs_target"] = {
                "mean_prenorm_norm_all_steps_over_target_l2": agg["prenorm_h_norm"]["all_steps"]["mean"] / ctx["target_l2"],
                "mean_prenorm_norm_feedback_steps_over_target_l2": agg["prenorm_h_norm"]["feedback_steps"]["mean"] / ctx["target_l2"],
                "mean_prenorm_norm_all_steps_over_vocab_mean_l2": agg["prenorm_h_norm"]["all_steps"]["mean"] / vocab_mean_l2,
            }

    runner.hook.remove()

    # ---------------- head-to-head compact table
    head_to_head = {}
    for name, res in results.items():
        ag = res["aggregate"]
        head_to_head[name] = {
            "n_rows": ag["n_rows"], "correct": ag["correct"], "accuracy": ag["accuracy"],
            "total_content_tokens": ag["total_content_tokens"], "distinct_token_ratio": ag["distinct_token_ratio"],
            "top_token": ag["top_token"], "top_char": ag["top_char"], "top_nonwhitespace_char": ag["top_nonwhitespace_char"],
            "longest_identical_token_run": ag["longest_identical_token_run"],
            "mean_run_length_all_runs": ag["mean_run_length_all_runs"],
            "immediate_repeat_fraction": ag["immediate_repeat_fraction"],
            "mean_top1_prob": ag["mean_top1_prob"], "mean_entropy_nats": ag["mean_entropy_nats"],
            "rows_with_equals": ag["equals_hash_arith"]["rows_with_equals"],
            "rows_with_hash4": ag["equals_hash_arith"]["rows_with_hash4"],
            "total_parseable_arith_lines": ag["equals_hash_arith"]["total_parseable_arith_lines"],
            "rows_with_parseable_arith_line": ag["equals_hash_arith"]["rows_with_parseable_arith_line"],
            "non_ascii_token_frac": ag["token_categories"]["non_ascii_frac"],
            "control_token_frac": ag["token_categories"]["control_frac"],
            "whitespace_only_token_frac": ag["token_categories"]["whitespace_only_frac"],
            "postnorm_h_mean": ag["postnorm_h_norm"]["all_steps"]["mean"],
            "prenorm_h_mean": ag["prenorm_h_norm"]["all_steps"]["mean"],
            "feedback_input_norm_mean": ag["feedback_input_norm"]["mean"],
            "feedback_input_norm_frac_outside_vocab_range": ag["feedback_input_norm"]["frac_outside_vocab_minmax"],
            "rows_ending_eos": ag["rows_ending_eos"],
        }

    log("all conditions done in %.1fs; saving %s" % (time.time() - t_start, out_json))
    save_json()
    log("saved %s (%.1f KB)" % (out_json, out_json.stat().st_size / 1024.0))
    # compact console summary
    for name, h in head_to_head.items():
        log("SUMMARY %-32s acc=%s tok=%d distinct=%.4f top_tok=%r(%.2f) top1=%.3f H=%.3f runmax=%d rep=%.2f arith=%d eqrows=%d" % (
            name, ("%d/%d" % (h["correct"], h["n_rows"])), h["total_content_tokens"],
            h["distinct_token_ratio"] or 0.0, (h["top_token"] or {}).get("decoded"), (h["top_token"] or {}).get("frac") or 0.0,
            h["mean_top1_prob"] or float("nan"), h["mean_entropy_nats"] or float("nan"),
            h["longest_identical_token_run"], h["immediate_repeat_fraction"] or 0.0,
            h["total_parseable_arith_lines"], h["rows_with_equals"]))


if __name__ == "__main__":
    main()

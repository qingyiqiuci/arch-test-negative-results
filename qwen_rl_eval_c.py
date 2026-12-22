"""#7c evaluation: MAWPS full 520 + 120-subset pass@8 + SVAMP/MultiArith transfer.

Per adapter (SFT base or one #7c RL seed) this script can run:
  main:
    * greedy on the full 520-row MAWPS test set (custom cached loop, max_new=56)
      -> greedy30 / greedy120 are derived from the same greedy outputs by index
         (greedy is deterministic and per-row, so no separate runs are needed)
    * pass@8 sampling on the fixed 120-row test subset (temp 1.0, top_p .95)
  transfer:
    * SVAMP test (300 rows; primary = 287 rows with prompt <= 64 tokens, the
      same prompt-length filter used to build the MAWPS train/eval rows)
    * MultiArith test (180 rows; primary = all 180; secondary = 170 rows that
      do not overlap MAWPS train/test questions)
  pilot:
    * --pilot N: greedy on the first N test rows (used for CPU smoke only)

Each output row stores the generated text, correctness (lm_qwen_loop.is_correct)
and symbolic CoT-proxy metrics (qwen_rl_c_common.cot_metrics).  JSON is saved
after every part so partial progress is never lost; re-running without --force
resumes (skips parts already present).

Run examples (from E:\\file\\ai\\survive):
  python arch_test/qwen_rl_eval_c.py --tag base --adapter_path ckpt_QM8_MAWPS_full_s0/adapter.pt
  python arch_test/qwen_rl_eval_c.py --tag s0 --adapter_path arch_test/qwen_rl_c_s0.pt
  # CPU smoke (1 row, 8 tokens):
  python arch_test/qwen_rl_eval_c.py --tag smoke --adapter_path arch_test/qwen_rl_c_smoke.pt ^
      --device cpu --pilot 1 --max_new 8 --out arch_test/qwen_rl_c_smoke_eval.json
"""
import argparse
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import lm_qwen_loop as L          # noqa: E402
import latent_feedback as LF      # noqa: E402
import qwen_rl as QR              # noqa: E402
from qwen_rl_c_common import (    # noqa: E402
    aggregate_cot, cot_metrics, normq, pass_at_k,
)


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


def load_json(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"WARN: could not read {path}: {e}", flush=True)
        return None


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default="", help="main eval JSON; default arch_test/qwen_rl_c_eval_<tag>.json")
    ap.add_argument("--out_transfer", default="", help="transfer JSON; default arch_test/qwen_rl_c_transfer_<tag>.json")
    ap.add_argument("--stage", default="all", choices=["main", "transfer", "all"])
    ap.add_argument("--parts", default="greedy520,pass8_120",
                    help="main parts: greedy520, greedy30, greedy120, pass8_120 (or all)")
    ap.add_argument("--datasets", default="svamp,multiarith")
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--passk", type=int, default=8)
    ap.add_argument("--n30", type=int, default=30)
    ap.add_argument("--n120", type=int, default=120)
    ap.add_argument("--n520", type=int, default=520)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--pilot", type=int, default=0, help="if >0: greedy on first N test rows only, then exit")
    ap.add_argument("--greedy_batch", type=int, default=8,
                    help="batch size for batched greedy (0 or --sequential_greedy = old per-row loop)")
    ap.add_argument("--sequential_greedy", action="store_true", help="use the old per-row cached loop for greedy")
    return ap.parse_args()


@torch.no_grad()
def sample_greedy_batched(m, tok, rows, max_new=56, batch=8, device="cuda", pad_id=151643):
    """Greedy decoding with left-padded batches, correct position_ids and KV cache.

    Semantically identical to qwen_rl._sample_one_group(do_sample=False, group=1);
    validated against existing sequential greedy outputs on 120 base rows (see
    qwen_rl_c_greedy_batch_validation.json / .log).
    """
    m.eval()
    out_rows = []
    EOS = L.EOS
    for start in range(0, len(rows), batch):
        chunk = rows[start:start + batch]
        B = len(chunk)
        prompts = [r["p_ids"] for r in chunk]
        lens = torch.tensor([len(p) for p in prompts], dtype=torch.long, device=device)
        S = int(lens.max().item())
        ids = torch.full((B, S), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((B, S), dtype=torch.long, device=device)
        for i, p in enumerate(prompts):
            ids[i, S - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
            attn[i, S - len(p):] = 1
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        cache = DynamicCache()
        out = m(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=True, cache=cache, logits_to_keep=1)
        logits = out.logits[:, -1, :].float()
        gens = [[] for _ in range(B)]
        done = [False] * B
        cur_pos = lens.clone()
        for t in range(max_new):
            nxt = logits.argmax(-1).tolist()
            for i in range(B):
                if done[i]:
                    continue
                tid = int(nxt[i])
                gens[i].append(tid)
                if tid == EOS:
                    done[i] = True
            if all(done):
                break
            if t == max_new - 1:
                break
            nt = torch.tensor(nxt, dtype=torch.long, device=device)
            e = m.model.embed_tokens.weight[nt].view(B, 1, -1).to(torch.bfloat16)
            attn = torch.cat([attn, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1)
            out = m(inputs_embeds=e, attention_mask=attn, position_ids=cur_pos.unsqueeze(-1),
                    use_cache=True, cache=cache, logits_to_keep=1)
            logits = out.logits[:, -1, :].float()
            cur_pos = cur_pos + 1
        out_rows.extend(gens)
    return out_rows


def eval_greedy(m, tok, rows, args, pad_id):
    """Greedy eval: batched custom loop by default, old per-row loop if requested."""
    use_batched = (not args.sequential_greedy) and args.greedy_batch > 0 and len(rows) > 1
    if not use_batched:
        return QR.eval_accuracy(m, tok, rows, group=1, do_sample=False, max_new=args.max_new,
                                batch=8, pad_id=pad_id)
    comps = sample_greedy_batched(m, tok, rows, max_new=args.max_new, batch=args.greedy_batch,
                                  device=QR.DEV, pad_id=pad_id)
    per_row = []
    for r, c in zip(rows, comps):
        _, text, ok = QR.reward_of(tok, c, r["gold"])
        per_row.append({"gold": r["gold"], "texts": [text], "oks": [ok]})
    n = len(per_row)
    cor = sum(1 for p in per_row if p["oks"][0])
    return {"n": n, "samples_per_row": 1, "pass@k": {"1": (cor / n if n else None)},
            "mean_reward": (cor / n if n else None), "per_row": per_row}


def enrich_greedy(per_row, rows, tok, max_new):
    out = []
    for pr, r in zip(per_row, rows):
        text = pr["texts"][0] if pr.get("texts") else ""
        ok = bool(pr["oks"][0]) if pr.get("oks") else False
        rec = {
            "index": r.get("index"), "id": r.get("id"), "gold": pr["gold"],
            "question": r.get("question", ""), "prompt": r.get("prompt", ""),
            "text": text, "ok": ok,
            "cot": cot_metrics(text, pr["gold"], question=r.get("question", ""), tok=tok, max_new=max_new),
        }
        for k in ("type", "p_len", "overlap_mawps_train", "overlap_mawps_test"):
            if k in r:
                rec[k] = r[k]
        out.append(rec)
    return out


def summarize_greedy(per_row, rows, tok, max_new):
    enr = enrich_greedy(per_row, rows, tok, max_new)
    n = len(enr)
    correct = sum(1 for p in enr if p["ok"])
    return {"n": n, "correct": int(correct), "acc": (correct / n if n else None),
            "per_row": enr, "cot_summary": aggregate_cot([p["cot"] for p in enr])}


def summarize_passk(per_row, rows, tok, max_new, passk):
    out_rows, all_ms = [], []
    for pr, r in zip(per_row, rows):
        texts = list(pr["texts"])
        oks = [bool(x) for x in pr["oks"]]
        cms = [cot_metrics(t, pr["gold"], question=r.get("question", ""), tok=tok, max_new=max_new) for t in texts]
        all_ms.extend(cms)
        c = sum(oks)
        n = len(oks)
        prk = {str(k): pass_at_k(c, n, k) for k in (1, 2, 4, 8) if k <= passk and k <= n}
        out_rows.append({
            "index": r.get("index"), "id": r.get("id"), "gold": pr["gold"],
            "question": r.get("question", ""), "prompt": r.get("prompt", ""),
            "texts": texts, "oks": oks, "n_samples": n, "n_unique": len(set(texts)),
            "pass_at_k": prk,
            "full_support_count": int(sum(1 for m in cms if m["strict_support"])),
            "first_eq_support_count": int(sum(1 for m in cms if m["first_eq_support"])),
            "hash4_count": int(sum(1 for m in cms if m["hash4"])),
            "answer_ok_count": int(c),
            "cot_summary": aggregate_cot(cms),
        })
    n = len(out_rows)
    passk_mean = {}
    for k in (1, 2, 4, 8):
        if k <= passk and n:
            passk_mean[str(k)] = float(sum(pass_at_k(sum(p["oks"]), len(p["oks"]), k) for p in out_rows) / n)
    total_samples = sum(p["n_samples"] for p in out_rows)
    mean_reward = float(sum(sum(p["oks"]) for p in out_rows) / total_samples) if total_samples else None
    return {
        "n": n, "samples_per_row": passk, "pass@k": passk_mean, "mean_reward": mean_reward,
        "per_row": out_rows, "cot_summary": aggregate_cot(all_ms),
        "any_full_support_rate": (sum(1 for p in out_rows if p["full_support_count"] > 0) / n if n else None),
        "any_first_eq_support_rate": (sum(1 for p in out_rows if p["first_eq_support_count"] > 0) / n if n else None),
        "any_answer_ok_rate": (sum(1 for p in out_rows if p["answer_ok_count"] > 0) / n if n else None),
        "mean_unique_ratio": (sum(p["n_unique"] / p["n_samples"] for p in out_rows) / n if n else None),
        "rows_all_identical": int(sum(1 for p in out_rows if p["n_unique"] == 1)),
        "rows_lt_all_unique": int(sum(1 for p in out_rows if p["n_unique"] < p["n_samples"])),
    }


def subset_greedy(enriched, indices):
    pos = {p["index"]: p for p in enriched}
    prs = [pos[i] for i in indices if i in pos]
    n = len(prs)
    correct = sum(1 for p in prs if p["ok"])
    return {"n": n, "correct": int(correct), "acc": (correct / n if n else None),
            "indices": list(indices), "per_row": prs,
            "cot_summary": aggregate_cot([p["cot"] for p in prs])}


def subset_stats(enriched, pred):
    prs = [p for p in enriched if pred(p)]
    n = len(prs)
    correct = sum(1 for p in prs if p["ok"])
    return {"n": n, "correct": int(correct), "acc": (correct / n if n else None),
            "cot_summary": aggregate_cot([p["cot"] for p in prs])}


def run_pilot(m, tok, args, pad_id):
    out_path = resolve(args.out) if args.out else (HERE / f"qwen_rl_c_pilot_{args.tag}.json")
    _, rows520, meta520 = LF.select_rows(tok, str(resolve(args.data)), str(resolve(args.report)),
                                         args.n520, 0, 999, 0)
    rows = rows520[:args.pilot]
    t0 = time.time()
    ev = eval_greedy(m, tok, rows, args, pad_id)
    sg = summarize_greedy(ev["per_row"], rows, tok, args.max_new)
    out = {"tag": args.tag, "adapter": args.adapter_path, "stage": "pilot",
           "config": {"pilot": args.pilot, "max_new": args.max_new, "device": args.device},
           "selection": meta520, "pilot": sg, "seconds": time.time() - t0}
    save_json(out_path, out)
    print(f"[pilot {args.tag}] {sg['correct']}/{sg['n']} in {time.time()-t0:.1f}s -> {out_path}", flush=True)
    for p in sg["per_row"]:
        print(f"  idx {p['index']} gold={p['gold']!r} ok={p['ok']} text={p['text']!r}", flush=True)


def run_main(m, tok, args, pad_id):
    out_path = resolve(args.out) if args.out else (HERE / f"qwen_rl_c_eval_{args.tag}.json")
    out = load_json(out_path) or {}
    out["tag"] = args.tag
    out["adapter"] = args.adapter_path
    out["stage"] = "main"
    out["config"] = {
        "n30": args.n30, "n120": args.n120, "n520": args.n520, "max_new": args.max_new,
        "temp": args.temp, "top_p": args.top_p, "passk": args.passk, "device": args.device,
        "model_dir": args.model_dir, "data": args.data, "report": args.report,
        "greedy_batch": args.greedy_batch, "sequential_greedy": args.sequential_greedy,
        "selection": "LF.select_rows: 30=(10,40,seed0); 120=(0,999,seed0); 520=(0,999,seed0)",
    }
    out.setdefault("timings", {})
    out.setdefault("parts_done", [])
    data_path, report_path = str(resolve(args.data)), str(resolve(args.report))
    _, rows30, meta30 = LF.select_rows(tok, data_path, report_path, args.n30, 10, 40, 0)
    _, rows120, meta120 = LF.select_rows(tok, data_path, report_path, args.n120, 0, 999, 0)
    _, rows520, meta520 = LF.select_rows(tok, data_path, report_path, args.n520, 0, 999, 0)
    out["selection"] = {"30": meta30, "120": meta120, "520": meta520}
    parts = [p.strip() for p in str(args.parts).split(",") if p.strip()]
    if "all" in parts:
        parts = ["greedy520", "pass8_120", "greedy30", "greedy120"]
    t_main = time.time()

    if "greedy520" in parts and (args.force or "greedy520" not in out):
        t0 = time.time()
        ev = eval_greedy(m, tok, rows520, args, pad_id)
        sg = summarize_greedy(ev["per_row"], rows520, tok, args.max_new)
        out["greedy520"] = sg
        out["timings"]["greedy520"] = time.time() - t0
        out["parts_done"] = sorted(set(out["parts_done"] + ["greedy520"]))
        save_json(out_path, out)
        print(f"[eval {args.tag}] greedy520 {sg['correct']}/{sg['n']} = {sg['acc']:.4f} in {time.time()-t0:.1f}s", flush=True)

    # derive 30/120 from full-520 greedy (deterministic per-row outputs)
    if "greedy520" in out:
        enr = out["greedy520"]["per_row"]
        recompute_subsets = args.force or (("greedy520" in parts) and ("greedy30" not in out or "greedy120" not in out))
        for name, rows_sub in (("greedy30", rows30), ("greedy120", rows120)):
            if (name not in out) or recompute_subsets:
                sub = subset_greedy(enr, [r["index"] for r in rows_sub])
                out[name] = sub
                out["parts_done"] = sorted(set(out["parts_done"] + [name]))
                print(f"[eval {args.tag}] {name} (derived) {sub['correct']}/{sub['n']} = {sub['acc']:.4f}", flush=True)
        save_json(out_path, out)

    if "greedy30" in parts and "greedy30" not in out:
        t0 = time.time()
        ev = eval_greedy(m, tok, rows30, args, pad_id)
        sg = summarize_greedy(ev["per_row"], rows30, tok, args.max_new)
        out["greedy30"] = sg
        out["timings"]["greedy30"] = time.time() - t0
        out["parts_done"] = sorted(set(out["parts_done"] + ["greedy30"]))
        save_json(out_path, out)
        print(f"[eval {args.tag}] greedy30 {sg['correct']}/{sg['n']} = {sg['acc']:.4f} in {time.time()-t0:.1f}s", flush=True)

    if "greedy120" in parts and "greedy120" not in out:
        t0 = time.time()
        ev = eval_greedy(m, tok, rows120, args, pad_id)
        sg = summarize_greedy(ev["per_row"], rows120, tok, args.max_new)
        out["greedy120"] = sg
        out["timings"]["greedy120"] = time.time() - t0
        out["parts_done"] = sorted(set(out["parts_done"] + ["greedy120"]))
        save_json(out_path, out)
        print(f"[eval {args.tag}] greedy120 {sg['correct']}/{sg['n']} = {sg['acc']:.4f} in {time.time()-t0:.1f}s", flush=True)

    if "pass8_120" in parts and (args.force or "pass8_120" not in out):
        t0 = time.time()
        ev = QR.eval_accuracy(m, tok, rows120, group=args.passk, do_sample=True, temp=args.temp, top_p=args.top_p,
                              max_new=args.max_new, batch=8, pad_id=pad_id, pass_k=args.passk)
        sp = summarize_passk(ev["per_row"], rows120, tok, args.max_new, args.passk)
        # cross-check our pass@k against eval_accuracy's unbiased estimator
        sp["passk_eval_accuracy"] = ev["pass@k"]
        sp["passk_agree"] = all(abs(sp["pass@k"][k] - ev["pass@k"][k]) < 1e-9 for k in ev["pass@k"])
        out["pass8_120"] = sp
        out["timings"]["pass8_120"] = time.time() - t0
        out["parts_done"] = sorted(set(out["parts_done"] + ["pass8_120"]))
        save_json(out_path, out)
        print(f"[eval {args.tag}] pass@8_120 {[(k, round(v, 3)) for k, v in sp['pass@k'].items()]} "
              f"mean_reward {sp['mean_reward']:.3f} in {time.time()-t0:.1f}s", flush=True)

    out["seconds"] = time.time() - t_main
    save_json(out_path, out)
    print(f"[eval {args.tag}] main done -> {out_path} ({out['seconds']:.1f}s this run)", flush=True)


def build_svamp_rows(tok):
    raw = json.load(open(resolve("data/real/svamp.json"), encoding="utf-8"))["test"]
    rows = []
    for i, r in enumerate(raw):
        q = (r.get("question_concat") or ((r.get("Body", "") + " " + r.get("Question", "")).strip())).strip()
        prompt = "Question: %s\nAnswer:" % q
        p_ids = tok.encode(prompt, add_special_tokens=False)
        rows.append({"index": i, "id": r.get("ID", f"svamp_{i}"), "question": q, "prompt": prompt,
                     "gold": str(r.get("Answer", "")).strip(), "p_ids": p_ids,
                     "type": r.get("Type", ""), "p_len": len(p_ids)})
    return rows


def build_multiarith_rows(tok, mawps_raw):
    raw = json.load(open(resolve("data/real/multiarith.json"), encoding="utf-8"))["test"]
    mawps_train_q = set(normq(r["question"]) for r in mawps_raw["train"]
                        if str(r.get("result", "")).strip() and "####" not in r["question"])
    mawps_test_q = set(normq(r["question"]) for r in mawps_raw["test"] if str(r.get("result", "")).strip())
    rows = []
    for i, r in enumerate(raw):
        q = str(r.get("question", "")).strip()
        prompt = "Question: %s\nAnswer:" % q
        p_ids = tok.encode(prompt, add_special_tokens=False)
        rows.append({"index": i, "id": r.get("id", f"multiarith_{i}"), "question": q, "prompt": prompt,
                     "gold": str(r.get("final_ans", "")).strip(), "p_ids": p_ids, "type": "multiarith",
                     "p_len": len(p_ids),
                     "overlap_mawps_train": normq(q) in mawps_train_q,
                     "overlap_mawps_test": normq(q) in mawps_test_q})
    return rows, mawps_train_q, mawps_test_q


def run_transfer(m, tok, args, pad_id):
    out_path = resolve(args.out_transfer) if args.out_transfer else (HERE / f"qwen_rl_c_transfer_{args.tag}.json")
    out = load_json(out_path) or {}
    out["tag"] = args.tag
    out["adapter"] = args.adapter_path
    out["stage"] = "transfer"
    out["config"] = {"max_new": args.max_new, "device": args.device, "model_dir": args.model_dir,
                     "datasets": args.datasets,
                     "greedy_batch": args.greedy_batch, "sequential_greedy": args.sequential_greedy,
                     "svamp_prompt": "Question: {question_concat}\\nAnswer:  (question_concat = Body + ' ' + Question)",
                     "multiarith_prompt": "Question: {question.strip()}\\nAnswer:",
                     "gold": "SVAMP.Answer / MultiArith.final_ans; compared with lm_qwen_loop.is_correct"}
    out.setdefault("datasets", {})
    out.setdefault("timings", {})
    requested = [x.strip() for x in str(args.datasets).split(",") if x.strip()]
    mawps_raw = json.load(open(resolve(args.data), encoding="utf-8"))
    mawps_train_q = set(normq(r["question"]) for r in mawps_raw["train"]
                        if str(r.get("result", "")).strip() and "####" not in r["question"])
    mawps_test_q = set(normq(r["question"]) for r in mawps_raw["test"] if str(r.get("result", "")).strip())

    if "svamp" in requested and (args.force or "svamp" not in out["datasets"]):
        t0 = time.time()
        rows = build_svamp_rows(tok)
        ev = eval_greedy(m, tok, rows, args, pad_id)
        enr = enrich_greedy(ev["per_row"], rows, tok, args.max_new)
        by_type, by_type_le64 = {}, {}
        for t in sorted(set(r["type"] for r in rows)):
            by_type[t] = subset_stats(enr, lambda p, t=t: p.get("type") == t)
            by_type_le64[t] = subset_stats(enr, lambda p, t=t: p.get("type") == t and p.get("p_len", 0) <= 64)
        svq = set(normq(r["question"]) for r in rows)
        res = {
            "n": len(rows), "correct": sum(1 for p in enr if p["ok"]),
            "acc": sum(1 for p in enr if p["ok"]) / len(rows),
            "all": subset_stats(enr, lambda p: True),
            "le64": subset_stats(enr, lambda p: p.get("p_len", 0) <= 64),
            "gt64": subset_stats(enr, lambda p: p.get("p_len", 0) > 64),
            "by_type": by_type, "by_type_le64": by_type_le64,
            "per_row": enr,
            "leakage": {"svamp_test_intersect_mawps_train": len(svq & mawps_train_q),
                        "svamp_test_intersect_mawps_test": len(svq & mawps_test_q)},
        }
        out["datasets"]["svamp"] = res
        out["timings"]["svamp"] = time.time() - t0
        save_json(out_path, out)
        print(f"[transfer {args.tag}] svamp all {res['all']['correct']}/{res['all']['n']} le64 {res['le64']['correct']}/{res['le64']['n']} "
              f"in {time.time()-t0:.1f}s", flush=True)

    if "multiarith" in requested and (args.force or "multiarith" not in out["datasets"]):
        t0 = time.time()
        rows, mtrain, mtest = build_multiarith_rows(tok, mawps_raw)
        ev = eval_greedy(m, tok, rows, args, pad_id)
        enr = enrich_greedy(ev["per_row"], rows, tok, args.max_new)
        res = {
            "n": len(rows), "correct": sum(1 for p in enr if p["ok"]),
            "acc": sum(1 for p in enr if p["ok"]) / len(rows),
            "all": subset_stats(enr, lambda p: True),
            "clean": subset_stats(enr, lambda p: not (p.get("overlap_mawps_train") or p.get("overlap_mawps_test"))),
            "overlap": subset_stats(enr, lambda p: p.get("overlap_mawps_train") or p.get("overlap_mawps_test")),
            "per_row": enr,
            "leakage": {"multiarith_test_intersect_mawps_train": int(sum(1 for p in enr if p.get("overlap_mawps_train"))),
                        "multiarith_test_intersect_mawps_test": int(sum(1 for p in enr if p.get("overlap_mawps_test")))},
        }
        out["datasets"]["multiarith"] = res
        out["timings"]["multiarith"] = time.time() - t0
        save_json(out_path, out)
        print(f"[transfer {args.tag}] multiarith all {res['all']['correct']}/{res['all']['n']} clean {res['clean']['correct']}/{res['clean']['n']} "
              f"overlap {res['leakage']} in {time.time()-t0:.1f}s", flush=True)

    save_json(out_path, out)
    print(f"[transfer {args.tag}] done -> {out_path}", flush=True)


def main():
    args = parse_args()
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("WARN: cuda requested but not available; using cpu", flush=True)
        device = "cpu"
    QR.DEV = device
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(str(resolve(args.model_dir)), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    t_load = time.time()
    m = L.load_model(types.SimpleNamespace(model_dir=str(resolve(args.model_dir)), lora_r=32, lora_alpha=64.0),
                     device, lora=True, adapter_path=str(resolve(args.adapter_path)))
    print(f"loaded adapter {args.adapter_path} on {device} in {time.time()-t_load:.1f}s", flush=True)
    if args.pilot > 0:
        run_pilot(m, tok, args, pad_id)
        return
    if args.stage in ("main", "all"):
        run_main(m, tok, args, pad_id)
    if args.stage in ("transfer", "all"):
        run_transfer(m, tok, args, pad_id)


if __name__ == "__main__":
    main()

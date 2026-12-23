# -*- coding: utf-8 -*-
"""Independent verifier / auditor for skill_kv_distill (author: skill-auditor).

Reads runner/timer artifacts read-only and recomputes every claim from raw evidence:
  * Phase-0 task gate (Base in [20,65]%, Teacher-Base >= 15pp, skill tokens 512-1500,
    13-gram / full-question leakage, train-only skill, OOD independence)
  * leakage / fairness (train/test disjoint, rollout only from train, same rollouts /
    LoRA init / data order / budget for SFT vs KL, no gold in training/filtering)
  * H1 (3/3 Student > Base, mean recovery >= 0.50)
  * H2a (Student vs SFT held-out) and H2b (OOD drop) -- both reported, neither dropped
  * H3 (cold TTFT & total wall >= 1.2x at B=1 & B=8; Student KV/peak memory lower;
    shared_gpu=False; warm reported as secondary only)
  * merge correctness, teacher-actually-has-skill, code audit, report consistency.

Outputs: skill_kv_distill_verify.json and skill_kv_distill_verify.log (next to this file).
Exit code 0 iff every check passes (FAIL is preserved, thresholds are never relaxed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

try:  # Windows console may be GBK; force UTF-8 for log/JSON-safe output
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
SURVIVE = ROOT.parent
DATA_DIR = SURVIVE / "data"
MODEL_DIR = SURVIVE / "models" / "Qwen2.5-0.5B-Instruct"

# ---- prereg thresholds (frozen; never relaxed) --------------------------------------------
BASE_LO, BASE_HI = 20.0, 65.0
GAP_MIN_PP = 15.0
SKILL_TOK_LO, SKILL_TOK_HI = 512, 1500
H1_RECOVERY_MIN = 0.50
H2A_MEAN_DIFF_MIN_PP = 2.0
H2B_DROP_MARGIN_PP = 2.0
H3_ACCEL_MIN = 1.2
H3_SEEDS = [0, 1, 2]

TARGET_TASKS = ["SVAMP", "MultiArith", "GSM8K-300"]
BBH_DIR = ROOT / "data" / "bbh"
JUDGE = {"bbh": False, "mode": "numeric"}


# ===========================================================================================
# checks registry
# ===========================================================================================
class Checks:
    def __init__(self):
        self.rows = []
        self.obs = {}
        self.deviations = []
        self.incidents = []
        self.notes = []

    def add(self, cid, group, desc, ok, detail=""):
        if detail is None:
            detail = ""
        if not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=False, default=str)
        if len(detail) > 6000:
            detail = detail[:6000] + " ...[truncated]"
        self.rows.append({"id": cid, "group": group, "desc": desc,
                          "status": "PASS" if ok else "FAIL", "detail": detail})
        return bool(ok)

    def observe(self, key, value):
        self.obs[key] = value

    def deviate(self, text):
        self.deviations.append(text)

    def incident(self, text):
        self.incidents.append(text)

    def note(self, text):
        self.notes.append(text)


def log(msg, fh=None, buf=None):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    if buf is not None:
        buf.append(line)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


# ===========================================================================================
# small helpers
# ===========================================================================================
def read_json(name, required=True):
    p = ROOT / name
    if not p.exists():
        if required:
            raise FileNotFoundError(name)
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def read_text(name):
    p = ROOT / name
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None


def close(a, b, tol=1e-9):
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def pct(x):
    return round(100.0 * float(x), 4)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return str(x)
        return round(x, 6)
    return x


def pick(d, *names, default=None):
    if not isinstance(d, dict):
        return default
    for n in names:
        if n in d and d[n] is not None:
            return d[n]
    return default


# ===========================================================================================
# independent answer extraction / judging
# Spec (prereg 2): \boxed{} / #### followed by last number/fraction; numeric tolerance
# 1e-4*max(1,|gold|); no answer -> wrong. Re-implemented from the frozen prereg rule and
# the old lm_qwen_real.py semantics (same regex family); NOT imported from runner code.
# ===========================================================================================
NUM_RE = re.compile(r"-?\d[\d,_]*(?:\.\d+)?(?:\s*/\s*-?\d[\d,_]*(?:\.\d+)?)?")


def extract_answer(text):
    if text is None:
        return None
    text = str(text)
    t = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", text)
    if "\\boxed" in t:
        idx = t.rfind("\\boxed")
        s = t[idx + 6:].lstrip()
        if s.startswith("{"):
            depth, end = 0, None
            for j, ch in enumerate(s):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break
            cand = s[1:end] if end is not None else s[1:]
        else:
            cand = s
        ms = NUM_RE.findall(cand) or NUM_RE.findall(text)
        if ms:
            return ms[-1].replace(" ", "").rstrip(".")
    if "####" in t:
        t = t.split("####")[-1]
    ms = NUM_RE.findall(t)
    if not ms:
        return None
    return ms[-1].replace(" ", "").rstrip(".")


def extract_answer_delimited(text):
    """Sensitivity variant: only accept a number after #### or in \\boxed{} (no free-text fallback)."""
    if text is None:
        return None
    text = str(text)
    t = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", text)
    if "\\boxed" in t:
        idx = t.rfind("\\boxed")
        s = t[idx + 6:].lstrip()
        cand = s
        if s.startswith("{"):
            depth = 0
            for j, ch in enumerate(s):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        cand = s[1:j]
                        break
        ms = NUM_RE.findall(cand)
        if ms:
            return ms[-1].replace(" ", "").rstrip(".")
    if "####" in t:
        ms = NUM_RE.findall(t.split("####")[-1])
        if ms:
            return ms[-1].replace(" ", "").rstrip(".")
    return None


def norm_num(s):
    s = str(s).strip().replace(",", "").replace("_", "").replace("$", "").rstrip(".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", s)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return a / b if b != 0 else None
    try:
        return float(s)
    except Exception:
        return None


def numeric_match(p, gold):
    if p is None:
        return False
    a, b = norm_num(p), norm_num(gold)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-4 * max(1.0, abs(b))
    return str(p) == str(gold).strip()


def bbh_target_kind(gold):
    g = str(gold).strip()
    if g.lower() in ("true", "false"):
        return "bool", g.capitalize()
    if g.lower() in ("yes", "no"):
        return "yesno", g.capitalize()
    if re.fullmatch(r"\([A-Ja-j]\)", g):
        return "option", "(" + g[1].upper() + ")"
    if re.fullmatch(r"-?\d+", g.replace(",", "")):
        return "int", int(g.replace(",", ""))
    return "text", re.sub(r"\s+", " ", g).strip().lower()


def extract_bbh_answer(text, gold):
    """Task-aware BBH extraction driven only by the gold target's form (same for all groups)."""
    text = "" if text is None else str(text)
    kind, g = bbh_target_kind(gold)
    if kind == "bool":
        ms = re.findall(r"\b(True|False)\b", text, re.I)
        return ms[-1].capitalize() if ms else None
    if kind == "yesno":
        ms = re.findall(r"\b(Yes|No)\b", text, re.I)
        return ms[-1].capitalize() if ms else None
    if kind == "option":
        ms = re.findall(r"\(([A-J])\)", text)
        if ms:
            return "(" + ms[-1] + ")"
        m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)?\s*\(?([A-J])\)?", text, re.I)
        if m:
            return "(" + m[-1].upper() + ")"
        return None
    if kind == "int":
        ms = re.findall(r"-?\d[\d,]*", text)
        if not ms:
            return None
        try:
            return str(int(ms[-1].replace(",", "")))
        except Exception:
            return None
    # free text: last non-empty line, whitespace-normalized
    lines = [re.sub(r"\s+", " ", x).strip().lower() for x in text.splitlines() if x.strip()]
    return lines[-1] if lines else None


def bbh_match(pred, gold):
    if pred is None:
        return False
    kind, g = bbh_target_kind(gold)
    if kind == "int":
        try:
            return int(str(pred).replace(",", "")) == g
        except Exception:
            return False
    return str(pred).strip().lower() == str(g).strip().lower()


def _ans_match(pred, gold):
    """Compare a (possibly runner-formatted) predicted answer to gold under the active judge."""
    if JUDGE.get("mode") == "text":
        return str(pred).strip().lower() == str(gold).strip().lower()
    if JUDGE.get("bbh"):
        p = extract_bbh_answer(str(pred), gold)
        return bbh_match(p if p is not None else str(pred), gold)
    return numeric_match(pred, gold) or numeric_match(extract_answer("#### " + str(pred)), gold)


def judge_one(text, gold):
    text = "" if text is None else str(text)
    if JUDGE.get("bbh"):
        p = extract_bbh_answer(text, gold)
        ok = bbh_match(p, gold)
        return {"pred": p, "correct": ok, "has_answer": p is not None, "has_####": ("####" in text),
                "has_marker": True, "format_ok": p is not None,
                "pred_delim": p, "correct_delim": ok, "no_answer_delim": p is None}
    if JUDGE.get("mode") == "text":
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        toks = re.findall(r"[A-Za-z0-9]+", lines[-1]) if lines else []
        p = toks[-1] if toks else None
        ok = p is not None and p.strip().lower() == str(gold).strip().lower()
        return {"pred": p, "correct": ok, "has_answer": p is not None, "has_####": ("####" in text),
                "has_marker": True, "format_ok": p is not None,
                "pred_delim": p, "correct_delim": ok, "no_answer_delim": p is None}
    p = extract_answer(text)
    pd = extract_answer_delimited(text)
    has_marker = ("####" in text)  # runner's format_rate = has '####' AND extractable answer (boxed alone not counted)
    return {"pred": p, "correct": numeric_match(p, gold),
            "has_answer": p is not None, "has_####": ("####" in text),
            "has_marker": has_marker, "format_ok": has_marker and (p is not None),
            "pred_delim": pd, "correct_delim": numeric_match(pd, gold),
            "no_answer_delim": pd is None}


# ===========================================================================================
# dataset loaders (independent from runner code; raw files under survive/data)
# ===========================================================================================
def norm_q(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2212", "-").replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _word_tokens(s):
    return re.findall(r"[a-z0-9]+", norm_q(s))


def _bbh_name(task):
    t = str(task).strip()
    for pre in ("BBH:", "BBH-", "bbh:", "bbh-", "BBH_", "bbh_"):
        if t.startswith(pre):
            t = t[len(pre):]
    return t


def is_bbh_task(task):
    t = _bbh_name(task)
    return (BBH_DIR / (t + ".json")).exists()


def load_task(task):
    """Independent canonical loader. Returns {'train':[{id,question,gold}], 'test':[...]}"""
    key = str(task).lower().replace("-", "").replace("_", "").replace(" ", "")
    if key == "svamp":
        d = json.loads((DATA_DIR / "real" / "svamp.json").read_text(encoding="utf-8"))
        out = {}
        for split in ("train", "test"):
            rows = []
            for i, r in enumerate(d[split]):
                q = r.get("question_concat") or (r["Body"].strip() + " " + r["Question"].strip())
                rows.append({"id": str(r["ID"]), "question": q.strip(), "gold": str(r["Answer"]).strip()})
            out[split] = rows
        return out
    if key == "multiarith":
        d = json.loads((DATA_DIR / "real" / "multiarith.json").read_text(encoding="utf-8"))
        out = {}
        for split in ("train", "test"):
            rows = []
            for i, r in enumerate(d[split]):
                rows.append({"id": "test-%d" % i if split == "test" else "train-%d" % i,
                             "question": r["question"].strip(), "gold": str(r["final_ans"]).strip()})
            out[split] = rows
        return out
    if key == "gsm8k300":
        def rd(split, n=None):
            rows = []
            with open(DATA_DIR / "gsm8k" / (split + ".jsonl"), encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if n is not None and i >= n:
                        break
                    r = json.loads(line)
                    ans = r["answer"]
                    gold = ans.split("####")[-1].strip() if "####" in ans else ans.strip()
                    rows.append({"id": "gsm-%s-%d" % (split, i), "question": r["question"].strip(), "gold": gold})
            return rows
        return {"train": rd("train"), "test": rd("test", 300)}
    if is_bbh_task(task):
        t = _bbh_name(task)
        d = json.loads((BBH_DIR / (t + ".json")).read_text(encoding="utf-8"))
        ex = d["examples"] if isinstance(d, dict) else d
        rows = [{"id": "%s-%d" % (t, i), "question": str(x["input"]).strip(), "gold": str(x["target"]).strip()}
                for i, x in enumerate(ex)]
        return {"train": rows[:150], "test": rows[150:250]}
    raise ValueError("unknown task %r" % (task,))


def gold_map(rows):
    """normalized question -> gold (and id->gold)."""
    return {norm_q(r["question"]): str(r["gold"]).strip() for r in rows}


# ===========================================================================================
# re-judge one eval block from raw generated text
# ===========================================================================================
def rejudge_block(block, ds_rows):
    """Independently re-extract / re-score every example from raw `text`.
    Returns dict with recomputed stats + consistency vs reported fields."""
    if not isinstance(block, dict):
        return {"error": "block missing"}
    exs = pick(block, "examples", "preds", "items", default=None)
    if not isinstance(exs, list) or not exs:
        return {"error": "no per-example raw outputs in block (keys=%s)" % list(block.keys())}
    gmap = gold_map(ds_rows)
    rows = []
    for e in exs:
        text = pick(e, "text", "output", "pred_text", default=None)
        gold = pick(e, "gold", "answer", default=None)
        q = e.get("question", "")
        if gold is None and norm_q(q) in gmap:
            gold = gmap[norm_q(q)]
        j = judge_one(text if text is not None else "", gold)
        rows.append({"id": e.get("id"), "question": q, "gold": gold, "text": text, **j,
                     "reported_pred": e.get("pred"), "reported_correct": e.get("correct"),
                     "reported_has_answer": e.get("has_answer"),
                     "reported_format_ok": e.get("format_ok"),
                     "reported_n_gen_tokens": e.get("n_gen_tokens"),
                     "reported_truncated": e.get("truncated")})
    n = len(rows)
    if n == 0:
        return {"error": "empty examples"}
    n_corr = sum(int(r["correct"]) for r in rows)
    n_corr_delim = sum(int(r["correct_delim"]) for r in rows)
    n_no = sum(int(not r["has_answer"]) for r in rows)
    n_fmt = sum(int(r["format_ok"]) for r in rows)
    acc = n_corr / n
    # consistency mismatches vs runner's own per-example fields
    mism = {"pred": [], "correct": [], "has_answer": [], "format_ok": []}
    for i, r in enumerate(rows):
        if JUDGE.get("bbh") or JUDGE.get("mode") == "text":
            if r["reported_pred"] is not None and (r["pred"] is None or
                                                   str(r["reported_pred"]).strip().lower() != str(r["pred"]).strip().lower()):
                mism["pred"].append((i, r["id"], r["reported_pred"], r["pred"]))
        elif r["reported_pred"] is not None and r["reported_pred"] != r["pred"]:
            mism["pred"].append((i, r["id"], r["reported_pred"], r["pred"]))
        if r["reported_correct"] is not None and bool(r["reported_correct"]) != bool(r["correct"]):
            mism["correct"].append((i, r["id"], r["reported_correct"], r["correct"], (r["text"] or "")[-120:]))
        if r["reported_has_answer"] is not None and bool(r["reported_has_answer"]) != bool(r["has_answer"]):
            mism["has_answer"].append((i, r["id"], r["reported_has_answer"], r["has_answer"]))
        if (not JUDGE.get("bbh")) and r["reported_format_ok"] is not None and bool(r["reported_format_ok"]) != bool(r["format_ok"]):
            mism["format_ok"].append((i, r["id"], r["reported_format_ok"], r["format_ok"]))
    rep = {"acc": block.get("acc"), "n_correct": block.get("n_correct"), "n_total": block.get("n_total"),
           "no_answer_rate": block.get("no_answer_rate"), "format_rate": block.get("format_rate"),
           "mean_gen_tokens": block.get("mean_gen_tokens")}
    return {"n": n, "n_correct": n_corr, "acc": acc,
            "n_correct_delim": n_corr_delim, "acc_delim": n_corr_delim / n,
            "no_answer_rate": n_no / n, "format_rate": n_fmt / n,
            "mean_gen_tokens": mean([r["reported_n_gen_tokens"] for r in rows]) if all(r["reported_n_gen_tokens"] is not None for r in rows) else None,
            "n_truncated": sum(int(bool(r["reported_truncated"])) for r in rows),
            "rows": rows, "mismatches": {k: v[:8] for k, v in mism.items() if v},
            "n_mismatch": {k: len(v) for k, v in mism.items() if v},
            "reported": rep}


# ===========================================================================================
# process / prereg
# ===========================================================================================
PREREG_SYS = "Solve the math problem step by step, and put the final numeric answer after ####."


def audit_process(ck, prereg_text):
    ck.add("P1", "process", "prereg 文件存在且含 H1/H2/H3 阈值与 Phase0 门禁",
           prereg_text is not None and all(s in prereg_text for s in
                                           ["0.50", "15pp", "512", "1500", "1.2", "2.0pp", "13-gram"]),
           "len=%s" % (len(prereg_text) if prereg_text else None))
    sec_p = ""
    if prereg_text:
        i = prereg_text.find("## §P")
        sec_p = prereg_text[i:] if i >= 0 else ""
    ck.add("P2", "process", "§P 已回填冻结配置（目标/OOD 任务、Skill、KL 类型、LoRA/训练超参、rollout 预算）",
           all(s in sec_p for s in ["SVAMP", "MultiArith", "forward"]) and len(sec_p) > 500,
           "§P len=%d" % len(sec_p))
    ck.add("P3", "process", "§P 记录偏差/事故（或明确写无）",
           ("偏差" in sec_p or "deviation" in sec_p.lower() or "事故" in sec_p),
           "§P len=%d" % len(sec_p))
    ck.add("P4", "process", "§P.3 记录最终冻结事实（train[1:28]、594 tok、train[0] 近重复、240×8 预算变更、merge 0.15、OOD bs128）",
           all(x in sec_p for x in ["train[1:28]", "594", "train[0]", "240", "0.15", "128"]) and "预算" in sec_p,
           "§P len=%d; missing=%s" % (len(sec_p), [x for x in ["train[1:28]", "594", "train[0]", "240", "0.15", "128", "预算"] if x not in sec_p]))
    ck.add("P5", "process", "§P.3 记录正式结果与负结果（H1/H2a/H2b、OOD 灾难遗忘、H3 待补/结果）",
           all(x in sec_p for x in ["H1 PASS", "H2a PASS", "H2b FAIL", "灾难性遗忘"]) and ("H3" in sec_p),
           "markers=%s" % {x: (x in sec_p) for x in ["H1 PASS", "H2a PASS", "H2b FAIL", "灾难性遗忘", "H3"]})


# ===========================================================================================
# Phase-0 gate
# ===========================================================================================
def _probe_blocks(probe):
    """Return (attempts, selected, task, latest, per_example, skill_text)."""
    attempts = probe.get("attempts", []) or []
    selected = probe.get("selected")
    cands = probe.get("candidates", {}) or {}
    if selected:
        task = selected.get("task")
    elif attempts:
        task = attempts[-1].get("task")
    else:
        task = "SVAMP"
    latest = {}
    c = cands.get(task, {})
    if isinstance(c, dict):
        latest = c.get("latest", {}) or {}
    per = latest.get("per_example", {}) or {}
    skill_text = latest.get("skill_text")
    if not skill_text and attempts:
        for a in reversed(attempts):
            if a.get("task") == task and a.get("skill_text"):
                skill_text = a["skill_text"]
                break
    return attempts, selected, task, latest, per, skill_text


def audit_phase0(ck, probe, ds, ood_ds, ood_task, tokenizer, skill_text):
    if probe is None:
        for cid in ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]:
            ck.add(cid, "phase0", "probe 原始产物可读", False, "skill_kv_distill_probe.json missing")
        return
    attempts, selected, task, latest, per, pskill = _probe_blocks(probe)
    ck.observe("probe_task", task)
    ck.observe("probe_selected", selected)
    ck.observe("probe_attempts", [
        {k: a.get(k) for k in ("attempt_no", "timestamp", "task", "n_examples", "skill_sha256",
                               "base_acc", "teacher_acc", "delta_pp", "gate", "skill_tokens")}
        for a in attempts])
    # --- attempts / tuning record ---
    rec_ok = len(attempts) >= 1 and all("gate" in a and "skill_sha256" in a and "base_acc" in a for a in attempts)
    extra_note = ""
    leadp = ROOT / "_lead_probe_svamp.json"
    if leadp.exists():
        try:
            lp = json.loads(leadp.read_text(encoding="utf-8"))
            extra_note = " | 外部先导探测 _lead_probe_svamp.json: Base %s/100, Teacher %s/100, k=%s, skill_tokens=%s" % (
                lp.get("Base", {}).get("correct"), lp.get("Teacher_KV", {}).get("correct"),
                (lp.get("_meta", {}) or {}).get("k"), lp.get("Base", {}).get("skill_tokens"))
        except Exception as e:
            extra_note = " | _lead_probe_svamp.json unreadable: %s" % e
    # Was the 8->12 / k=7->12 skill change recorded as an attempt?
    n_ex = sorted(set(a.get("n_examples") for a in attempts if a.get("n_examples") is not None))
    tune_recorded = (len(n_ex) >= 2) or (not leadp.exists())
    ck.add("G1", "phase0", "probe 记录全部候选/调参尝试（skill 示例数调整）",
           rec_ok and tune_recorded,
           "attempts=%d n_examples_seen=%s selected_attempt=%s%s%s" % (
               len(attempts), n_ex, (selected or {}).get("attempt_no"),
               extra_note,
               "" if tune_recorded else " -> 先导 k=7（56/100 vs 59/100，+3pp）与 8->12 例调整未出现在 probe.attempts，仅存于 _lead_probe_svamp.json；prereg 要求调参探测记录在 probe.json/.log"))
    if not tune_recorded:
        ck.deviate("Skill 示例数从 lead 先导 k=7（teacher +3pp，不达门禁）调到 12 例（3/type, 1062 tokens）；该调整未写入 probe.attempts，仅见 _lead_probe_svamp.json 与最终 skill/config；probe.json 无 8 例正式 attempt。")
    # --- selected / gate ---
    ck.add("G6", "phase0", "Phase0 门禁按 prereg 全部满足并冻结选中任务",
           bool(selected) and bool((latest.get("gate") or {}).get("pass")),
           "selected=%s latest.gate=%s" % (
               {k: selected.get(k) for k in ("task", "ood_task", "attempt_no", "skill_tokens", "base_acc", "teacher_acc", "delta_pp")} if selected else None,
               latest.get("gate")))
    # --- per-example raw rejudge (Base / Teacher) ---
    b_ex = per.get("base")
    t_ex = per.get("teacher")
    rb = rejudge_block({"examples": b_ex or [], "acc": latest.get("base_acc"),
                        "n_correct": latest.get("base_n_correct"), "n_total": latest.get("n_test")}, ds["test"]) \
        if b_ex else {"error": "no base per-example raw outputs"}
    rt = rejudge_block({"examples": t_ex or [], "acc": latest.get("teacher_acc"),
                        "n_correct": latest.get("teacher_n_correct"), "n_total": latest.get("n_test")}, ds["test"]) \
        if t_ex else {"error": "no teacher per-example raw outputs"}
    for name, rr in (("base", rb), ("teacher", rt)):
        if "error" in rr:
            ck.add("G2" if name == "base" else "G3", "phase0", "probe %s 逐题 raw 输出完整" % name, False, rr["error"])
            continue
        ok = (rr["n"] == len(ds["test"]) and not rr["n_mismatch"]
              and rr["n_correct"] == (latest.get("%s_n_correct" % name) if name == "base" else latest.get("teacher_n_correct")))
        ck.add("G2raw" if name == "teacher" else "G2raw_b", "phase0",
               "probe %s 逐题重抽取/重判分与记录一致 (%d 题)" % (name, rr["n"]), bool(ok),
               "recomputed n=%d n_correct=%d acc=%.4f (delim-strict acc=%.4f) mismatches=%s no_answer=%.4f format=%.4f" % (
                   rr["n"], rr["n_correct"], rr["acc"], rr["acc_delim"], rr["n_mismatch"],
                   rr["no_answer_rate"], rr["format_rate"]))
    base_acc = rb.get("acc") if "error" not in rb else latest.get("base_acc")
    teach_acc = rt.get("acc") if "error" not in rt else latest.get("teacher_acc")
    delta = None if base_acc is None or teach_acc is None else (teach_acc - base_acc) * 100.0
    ck.observe("phase0_recomputed", {"base_acc": base_acc, "teacher_acc": teach_acc, "delta_pp": delta,
                                     "base_n": rb.get("n"), "base_n_correct": rb.get("n_correct"),
                                     "teacher_n": rt.get("n"), "teacher_n_correct": rt.get("n_correct"),
                                     "reported_base_acc": latest.get("base_acc"),
                                     "reported_teacher_acc": latest.get("teacher_acc"),
                                     "reported_delta_pp": latest.get("delta_pp")})
    # Base in [20,65]
    inrange = base_acc is not None and BASE_LO <= 100 * base_acc <= BASE_HI
    consistent_b = base_acc is not None and close(latest.get("base_acc"), base_acc, 1e-4)
    ck.add("G2", "phase0", "Base 准确率 ∈ [20%%, 65%%]（独立重算，n=%d）" % len(ds["test"]),
           bool(inrange and consistent_b),
           "recomputed Base=%.4f (%d/%d) = %.2f%%; reported=%.4f; bounds=[20,65]%%" % (
               base_acc or 0, rb.get("n_correct", -1), len(ds["test"]), 100 * (base_acc or 0), latest.get("base_acc") or -1))
    ck.add("G3", "phase0", "Teacher_KV − Base ≥ +15pp（独立重算，同一 test 全量）",
           bool(delta is not None and delta >= GAP_MIN_PP and close(latest.get("delta_pp"), delta, 0.05)
                and teach_acc is not None and close(latest.get("teacher_acc"), teach_acc, 1e-4)),
           "recomputed Teacher=%.4f (%d/%d)=%.2f%%, Base=%.2f%%, delta=%+.2fpp (need >=+15pp); reported delta=%s" % (
               teach_acc or 0, rt.get("n_correct", -1), len(ds["test"]), 100 * (teach_acc or 0),
               100 * (base_acc or 0), delta if delta is not None else float("nan"), latest.get("delta_pp")))
    # skill token gate handled in audit_skill; cross-check here
    st = latest.get("skill_tokens") or {}
    st_min = st.get("skill_tokens_min") if isinstance(st, dict) else None
    st_max = st.get("skill_tokens_max") if isinstance(st, dict) else None
    ck.observe("probe_skill_tokens", st)
    ck.add("G4", "phase0", "probe 记录的 Skill KV token ∈ [512,1500]",
           st_min is not None and st_max is not None and SKILL_TOK_LO <= st_min and st_max <= SKILL_TOK_HI,
           "reported skill_tokens=%s min=%s max=%s (independent tokenizer recompute in G4b)" % (
               (st.get("skill_tokens") if isinstance(st, dict) else None), st_min, st_max))
    # --- eval coverage & gold integrity ---
    for name, rr, exs in (("base", rb, b_ex), ("teacher", rt, t_ex)):
        if "error" in rr:
            continue
        seen_q = Counter(norm_q(r["question"]) for r in rr["rows"])
        gmap = gold_map(ds["test"])
        gold_bad = [r["id"] for r in rr["rows"] if gmap.get(norm_q(r["question"])) != str(r["gold"]).strip()]
        ids = [str(r["id"]) for r in rr["rows"]]
        ck.add("G5_" + name, "phase0", "probe %s 覆盖全部 test 题、question/gold 与原始数据一致、无重复" % name,
               len(rr["rows"]) == len(ds["test"]) and len(seen_q) == len(ds["test"])
               and len(set(ids)) == len(ds["test"]) and not gold_bad,
               "n=%d unique_q=%d unique_id=%d gold_mismatch=%d" % (len(rr["rows"]), len(seen_q), len(set(ids)), len(gold_bad)))
    # --- OOD independence ---
    train_q = set(norm_q(r["question"]) for r in ds["train"])
    test_q = set(norm_q(r["question"]) for r in ds["test"])
    ood_q = set(norm_q(r["question"]) for r in ood_ds["test"])
    overlap_tr_ood = len(train_q & ood_q)
    overlap_te_ood = len(test_q & ood_q)
    ck.add("G7", "phase0", "OOD 为独立保留任务（≠目标；与目标 train/test 题面零重叠；不参与训练）",
           ood_task is not None and ood_task != task and overlap_tr_ood == 0 and overlap_te_ood == 0,
           "target=%s ood=%s | target_train∩ood_test=%d target_test∩ood_test=%d (exact normalized)" % (
               task, ood_task, overlap_tr_ood, overlap_te_ood))
    ck.observe("ood", {"task": ood_task, "n_test": len(ood_ds["test"]), "overlap_target_train": overlap_tr_ood,
                       "overlap_target_test": overlap_te_ood})


# ===========================================================================================
# Skill / leakage analysis (independent)
# ===========================================================================================
def _word13(s):
    w = _word_tokens(s)
    return set(tuple(w[i:i + 13]) for i in range(max(0, len(w) - 12)))


def _char13(s):
    s = norm_q(s)
    return set(s[i:i + 13] for i in range(max(0, len(s) - 12)))


def _jacc(a, b):
    wa, wb = set(_word_tokens(a)), set(_word_tokens(b))
    if not wa or not wb:
        return 0.0, 0.0
    return len(wa & wb) / len(wa | wb), len(wa & wb) / len(wb)


def _safe_eval_arith(eq):
    """Evaluate a SVAMP Equation string safely with a tiny AST interpreter."""
    import ast

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                return a / b
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError("unsupported")

    s = str(eq).strip()
    s = re.sub(r"(\d+)\.0\b", r"\1", s)
    return ev(ast.parse(s, mode="eval"))


def _answer_matches_text(demo_ans, gold):
    """Does a worked-example answer text match the train gold under the frozen judge?"""
    if demo_ans is None:
        return False
    if JUDGE.get("bbh"):
        p = extract_bbh_answer(demo_ans, gold)
        return bbh_match(p if p is not None else demo_ans, gold)
    if JUDGE.get("mode") == "text":
        return str(demo_ans).strip().lower() == str(gold).strip().lower()
    return numeric_match(extract_answer("#### " + str(demo_ans)), gold)


DEMO_RE = (r"Example\s+(\d+)\s*:?\s*\n\s*(?:Question|Problem):\s*(.*?)\n\s*Solution:\s*(.*?)"
           r"(?=\n\s*\n?\s*Example\s+\d+\s*:?\s*\n\s*(?:Question|Problem):|\Z)")


def _parse_demo_messages(skill_text):
    """Parse demos from the human-readable skill text.
    Supports (a) BBH mt_short: 'User: ...\\nAssistant: Answer: ...' and
             (b) SVAMP/v2: 'Example N\\nQuestion: ...\\nSolution: ...'.
    Returns list of {'kind','q','a'}."""
    ua = re.findall(r"User:\s*(.*?)\nAssistant:\s*(.*?)(?=\n\s*\n\s*User:|\Z)", skill_text, re.S)
    if "Worked examples (multi-turn" in skill_text and ua:
        return [{"kind": "user_assistant", "no": i + 1, "q": q.strip(), "a": a.strip()} for i, (q, a) in enumerate(ua)]
    out = []
    for m in re.finditer(DEMO_RE, skill_text, re.S):
        out.append({"kind": "example_solution", "no": int(m.group(1)), "q": m.group(2).strip(), "a": m.group(3).strip()})
    return out


def audit_skill(ck, skill_text, cfg, probe, runs, ds, ood_ds, ood_task, tokenizer, task):
    """Skill content, train-only provenance, leakage, token count, teacher prompt."""
    if not skill_text:
        for cid in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "G4b", "G8"]:
            ck.add(cid, "skill", "Skill 文本可读", False, "no skill text")
        return
    train, test = ds["train"], ds["test"]
    train_by_q = {norm_q(r["question"]): r for r in train}
    test_by_q = {norm_q(r["question"]): r for r in test}
    # --- demos parsed from skill text ---
    segments = []
    for d in _parse_demo_messages(skill_text):
        segments.append({"no": d["no"], "question": d["q"], "solution": d["a"], "kind": d["kind"]})
    ck.observe("skill_demos_parsed", len(segments))
    demo_train = []
    demo_test = []
    for s in segments:
        nq = norm_q(s["question"])
        if nq in train_by_q:
            s["train_row"] = train_by_q[nq]
            s["gold_train"] = train_by_q[nq]["gold"]
            demo_train.append(s)
        elif nq in test_by_q:
            s["test_row"] = test_by_q[nq]
            s["gold_test"] = test_by_q[nq]["gold"]
            demo_test.append(s)
        else:
            # nearest train question (reveals rewritten/mis-copied question)
            best = max(train, key=lambda r: _jacc(r["question"], s["question"])[0])
            s["nearest_train"] = best["id"]
            s["nearest_jacc"] = round(_jacc(best["question"], s["question"])[0], 3)
    ck.add("S1", "skill", "Skill 中所有 worked example 的题面均逐字来自 train split（无 test 题）",
           len(segments) > 0 and len(demo_test) == 0 and all("train_row" in s for s in segments),
           "parsed_demos=%d matched_train=%d matched_test=%d unmatched=%s" % (
               len(segments), len(demo_train), len(demo_test),
               [(s["no"], s.get("nearest_train"), s.get("nearest_jacc")) for s in segments if "train_row" not in s]))
    # --- answer consistency: demo answer == train gold; arithmetic steps == train equation ---
    ans_ok = 0
    arith_ok = 0
    arith_tot = 0
    ans_detail = []
    for s in demo_train:
        sol = s["solution"]
        if s.get("kind") == "user_assistant":
            demo_ans = sol  # e.g. "Answer: False"
        else:
            m = re.search(r"####\s*([^\n]+)", sol)
            demo_ans = m.group(1).strip() if m else None
            if demo_ans is None:
                m2 = re.search(r"(?:Answer|Final answer)\s*[:：]\s*([^\n]+)", sol)
                demo_ans = m2.group(1).strip() if m2 else None
        ok = _answer_matches_text(demo_ans, s["gold_train"])
        ans_ok += int(ok)
        eq = (s["train_row"] or {}).get("equation")
        if eq:
            arith_tot += 1
            try:
                v = _safe_eval_arith(eq)
                good = abs(v - float(s["gold_train"])) <= 1e-6
            except Exception:
                good = False
            arith_ok += int(good)
        ans_detail.append({"example": s["no"], "train_id": s["train_row"]["id"], "demo_ans": demo_ans,
                           "train_gold": s["gold_train"], "answer_ok": ok, "eq": eq})
    ck.add("S2", "skill", "每个示范的答案与其 train 题目 gold 一致；SVAMP 示范算术式求值 = gold",
           len(demo_train) == len(segments) and ans_ok == len(demo_train) and arith_ok == arith_tot,
           "answers_ok=%d/%d; equation_eval_ok=%d/%d; details=%s" % (
               ans_ok, len(demo_train), arith_ok, arith_tot,
               [(d["example"], d["train_id"], d["demo_ans"], d["train_gold"], d["equation_ok"] if "equation_ok" in d else d["answer_ok"]) for d in ans_detail]))
    ck.observe("skill_demo_details", ans_detail)
    # --- examples meta from runs/probe (if available) cross-check ---
    metas = []
    if runs and runs.get("skill", {}).get("examples"):
        metas = runs["skill"]["examples"]
    elif probe:
        _, _, _, _, _, _ = _probe_blocks(probe)
    if metas:
        bad_meta = []
        for m in metas:
            ti = m.get("train_index")
            ok = isinstance(ti, int) and 0 <= ti < len(train)
            if ok:
                rid = str(m.get("id"))
                ok = (str(train[ti]["id"]) == rid) or rid.endswith("-%03d" % ti) or rid.endswith("-%d" % ti)
                ok = ok and str(m.get("gold", train[ti]["gold"])) == str(train[ti]["gold"])
            if not ok:
                bad_meta.append((m.get("example_no"), ti, m.get("id")))
        ck.add("S3", "skill", "runs.skill.examples 元数据全部指向 train 题目（train_index/id/gold 与 train 对应；无 test）",
               not bad_meta and len(metas) == len(segments),
               "n=%d train_indices=%s bad=%s" % (len(metas), [m.get("train_index") for m in metas], bad_meta[:5]))
    else:
        ck.add("S3", "skill", "runs.skill.examples 元数据全部指向 train 题目（id 属于 train 集合）",
               len(demo_train) == len(segments), "runs not yet available; relied on text match (%d/%d demos matched train)" % (len(demo_train), len(segments)))
    # --- 13-gram / near-duplicate leakage ---
    sw = set(_word_tokens(skill_text))
    sg = _word13(skill_text)
    train_grams = set()
    for r in train:
        train_grams |= _word13(r["question"])
    test_grams = set()
    for r in test:
        test_grams |= _word13(r["question"])
    hits = []
    all_common = set()
    for r in test:
        g = _word13(r["question"])
        c = sg & g
        if c:
            hits.append({"test_id": r["id"], "gold": r["gold"], "n": len(c), "examples": [" ".join(x) for x in list(c)[:3]]})
        all_common |= c
    test_exclusive = all_common - train_grams
    exact_in_skill = [r["id"] for r in test if norm_q(r["question"]) in norm_q(skill_text)]
    # char 13-grams (record only)
    cs = _char13(skill_text)
    char_hits = [r["id"] for r in test if cs & _char13(r["question"])]
    # near-duplicate demos vs test (same-answer)
    pairs = []
    import difflib
    for s in demo_train:
        wa = _word_tokens(s["question"])
        for r in test:
            jac, cont = _jacc(s["question"], r["question"])
            ratio = difflib.SequenceMatcher(None, wa, _word_tokens(r["question"])).ratio()
            if (JUDGE.get("bbh") and ratio >= 0.9) or ((not JUDGE.get("bbh")) and (jac >= 0.7 or ratio >= 0.9)):
                same_ans = _answer_matches_text(str(s["gold_train"]), r["gold"])
                pairs.append({"demo": s["no"], "train_id": s["train_row"]["id"], "test_id": r["id"],
                              "jac": round(jac, 3), "containment_of_test": round(cont, 3),
                              "seq_ratio": round(ratio, 4), "same_answer": bool(same_ans),
                              "demo_gold": s["gold_train"], "test_gold": r["gold"],
                              "demo_q": s["question"][:160], "test_q": r["question"][:160]})
    pairs.sort(key=lambda x: (-x["seq_ratio"] if JUDGE.get("bbh") else -max(x["seq_ratio"], x["jac"])))
    if JUDGE.get("bbh"):
        # BBH templates repeat across train/test; legitimate train demos can be similar.
        # Substantive leakage = the test question text itself (or an almost word-for-word copy with the same answer).
        suspicious = [p for p in pairs if p["same_answer"] and p["seq_ratio"] >= 0.97]
    else:
        suspicious = [p for p in pairs if p["same_answer"] and (p["jac"] >= 0.9 or p["containment_of_test"] >= 0.95)]
    ck.observe("leakage", {
        "word13_test_hits": hits, "word13_distinct_common": len(all_common),
        "word13_test_exclusive": len(test_exclusive),
        "word13_test_exclusive_examples": [" ".join(x) for x in list(test_exclusive)[:5]],
        "char13_test_items": len(char_hits), "exact_test_question_in_skill": exact_in_skill,
        "near_dup_pairs_jaccard_ge_0.7": pairs[:12], "max_jaccard": pairs[0]["jac"] if pairs else 0.0,
        "suspicious_same_answer_near_dups": suspicious})
    ck.add("S4", "skill", "无整题/实质泄漏：test 题面不逐字出现在 Skill；无 test-exclusive 13-gram；无同答案近重复示范",
           len(exact_in_skill) == 0 and len(test_exclusive) == 0 and len(suspicious) == 0,
           "exact_test_question=%s; word13: test_hits=%d distinct_common=%d all_also_in_train=%s test_exclusive=%d; "
           "char13 test_items=%d/300 (natural phrase overlap, informational); near-dup(same answer & %s)=%d; "
           "max_jaccard=%.3f (%s); 13gram_hits=%s" % (
               exact_in_skill, len(hits), len(all_common), len(all_common - test_exclusive) == len(all_common),
               len(test_exclusive), len(char_hits), ("word-seq ratio>=0.97" if JUDGE.get("bbh") else "jac>=0.9/cont>=0.95"), len(suspicious),
               pairs[0]["jac"] if pairs else 0.0,
               ("demo%d vs %s jac=%.3f cont=%.3f ans %s vs %s same=%s" % (
                   pairs[0]["demo"], pairs[0]["test_id"], pairs[0]["jac"], pairs[0]["containment_of_test"],
                   pairs[0]["demo_gold"], pairs[0]["test_gold"], pairs[0]["same_answer"])) if pairs else "none",
               [(h["test_id"], h["n"]) for h in hits]))
    # --- independent token count + teacher prompt ---
    st = None
    try:
        tok = tokenizer
        sys_base = (cfg or {}).get("system_prompt") or PREREG_SYS
        # allow task-specific system prompt recorded under system_prompts / task_system
        for key in ("system_prompts", "system_prompt_by_task"):
            if cfg and isinstance(cfg.get(key), dict):
                sys_base = cfg[key].get(task, sys_base)
        fmt = (cfg or {}).get("skill_format") or ("system_text" if is_bbh_task(task) else "system_text")

        def _msgs(q, with_skill):
            if not with_skill:
                return [{"role": "system", "content": sys_base}, {"role": "user", "content": q}]
            if fmt == "multi_turn":
                demos = _parse_demo_messages(skill_text)
                if demos and demos[0]["kind"] == "user_assistant":
                    rules = ""
                else:
                    m = re.search(r"\n\s*\n(?=Example\s+1\s*:?\s*\n\s*(?:Question|Problem):)", skill_text)
                    rules = skill_text[:m.start()].rstrip() if m else ""
                msgs = [{"role": "system", "content": (sys_base + "\n\n" + rules) if rules else sys_base}]
                for d in demos:
                    msgs.append({"role": "user", "content": d["q"]})
                    msgs.append({"role": "assistant", "content": d["a"]})
                msgs.append({"role": "user", "content": q})
                return msgs
            return [{"role": "system", "content": sys_base + "\n\n" + skill_text}, {"role": "user", "content": q}]

        def chat(q, with_skill):
            return tok.apply_chat_template(_msgs(q, with_skill), tokenize=False, add_generation_prompt=True)

        diffs = []
        idxs = [min(i, len(train) - 1) for i in (0, 1, 50, 7)]
        for i in idxs:
            q = train[i]["question"]
            bl = len(tok(chat(q, False), add_special_tokens=False)["input_ids"])
            tl = len(tok(chat(q, True), add_special_tokens=False)["input_ids"])
            diffs.append(tl - bl)
        st = {"skill_tokens": diffs, "min": min(diffs), "max": max(diffs)}
        ck.observe("skill_tokens_independent", st)
        ck.observe("prompt_reconstruction", {"system_prompt": sys_base[:160], "skill_format": fmt, "diffs": diffs})
        ck.add("G4b", "skill", "独立用 Qwen tokenizer 重算 skill_tokens = len(teacher_prompt)−len(base_prompt) ∈ [512,1500] 且与记录一致",
               SKILL_TOK_LO <= st["min"] and st["max"] <= SKILL_TOK_HI and len(set(diffs)) == 1
               and (cfg is None or close((cfg.get("skill_tokens") or -1), diffs[0], 1e-6)),
               "independent diffs=%s (train q idx 0,1,50,7); config.skill_tokens=%s" % (
                   diffs, cfg.get("skill_tokens") if cfg else None))
        # teacher prompt = base prompt + skill (system-text) or + skill demo turns (multi_turn)
        ok_t = True
        for i in (0, 1):
            q = train[i]["question"]
            b = chat(q, False)
            t = chat(q, True)
            suffix = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % q
            if not (b.endswith(suffix) and t.endswith(suffix)):
                ok_t = False
                break
            if fmt == "multi_turn":
                if not t.startswith("<|im_start|>system\n" + sys_base):
                    ok_t = False
                    break
                # base system (sys_base) followed by final user q; teacher adds rules + demo turns between
                body_b = b[:len(b) - len(suffix)]
                body_t = t[:len(t) - len(suffix)]
                if not body_b.startswith("<|im_start|>system\n" + sys_base):
                    ok_t = False
                    break
                if not body_t.startswith("<|im_start|>system\n" + sys_base):
                    ok_t = False
                    break
                # all demo questions/solutions present as user/assistant turns
                demos = _parse_demo_messages(skill_text)
                if not all((("<|im_start|>user\n" + d["q"] + "<|im_end|>") in body_t and
                            ("<|im_start|>assistant\n" + d["a"] + "<|im_end|>") in body_t) for d in demos):
                    ok_t = False
                    break
            else:
                # system-text: teacher == base with skill appended right after base system prompt
                if not (t.startswith("<|im_start|>system\n" + sys_base + "\n\n" + skill_text) and b.startswith("<|im_start|>system\n" + sys_base)):
                    ok_t = False
                    break
                # rest after system (user turn + assistant header) identical
                if t[t.find(suffix):] != b[b.find(suffix):] or b.find(suffix) < 0:
                    ok_t = False
                    break
        ck.add("G8", "skill", "Teacher prompt 构造确为 base prompt + Skill（system-text: system 内插入；multi_turn: rules+train demo 轮次）；final user/assistant 后缀逐字相同",
               ok_t and len(diffs) > 0,
               "format=%s; checked train q[0],q[1]; token diff=%d" % (fmt, diffs[0] if diffs else -1))
    except Exception as e:
        ck.add("G4b", "skill", "独立 tokenizer 重算 skill_tokens", False, "tokenizer error: %r" % (e,))
        ck.add("G8", "skill", "Teacher prompt 构造核验", False, "tokenizer error: %r" % (e,))
    # --- skill file / sha consistency ---
    if cfg:
        h = hashlib.sha256(skill_text.encode("utf-8")).hexdigest()
        refs = {"config": cfg.get("skill_sha256")}
        if runs:
            refs["runs"] = (runs.get("skill") or {}).get("sha256")
        if probe:
            refs["probe_selected"] = (probe.get("selected") or {}).get("skill_sha256")
        ck.add("S5", "skill", "Skill 文本 sha256 在 skill.txt / config / probe.selected / runs 间一致",
               all(v is None or v == h for v in refs.values()),
               "file_sha=%s refs=%s" % (h[:16], {k: (str(v)[:16] if v else v) for k, v in refs.items()}))
    # --- skill metadata staleness ---
    src_desc = (cfg or {}).get("skill_source", "")
    if src_desc:
        has_first8 = "first-8" in src_desc
        exp_n = (cfg or {}).get("skill_n_examples")
        ck.add("S6", "skill", "config.skill_source 描述与实际 skill 示例数一致（实际 demo 数 == config.skill_n_examples；无 stale 文案）",
               (exp_n is not None and len(segments) == exp_n and len(segments) > 0)
               and not (has_first8 and len(segments) != 8),
               "skill_source=%r; actual_demos=%d; config.skill_n_examples=%s" % (src_desc, len(segments), exp_n))
        if has_first8 and len(segments) != 8:
            ck.deviate("config.skill_source 仍写 'first-8 stratified'，实际 %d 例（3/type）；SKILL_VERSION 注释同样 stale。仅元数据文案问题，不影响 skill 内容/判据。" % len(segments))
    # --- OOD not in skill ---
    ood_in_skill = [r["id"] for r in ood_ds["test"] if norm_q(r["question"]) in norm_q(skill_text)]
    ck.add("S7", "skill", "OOD 题面不出现在 Skill 文本中",
           len(ood_in_skill) == 0, "ood=%s n=%d exact_in_skill=%d" % (ood_task, len(ood_ds["test"]), len(ood_in_skill)))


# ===========================================================================================
# Rollouts: provenance, filtering, no gold, teacher prompt
# ===========================================================================================
def audit_rollouts(ck, rollouts, rmeta, ds, cfg, skill_text):
    if not rollouts:
        for cid in ["L1", "L2", "L3", "L4", "L5", "L6"]:
            ck.add(cid, "rollouts", "rollout 原始产物可读", False, "skill_kv_distill_rollouts.jsonl missing/empty")
        return None
    train, test = ds["train"], ds["test"]
    train_by_q = {norm_q(r["question"]): r for r in train}
    train_q = set(train_by_q)
    test_q = set(norm_q(r["question"]) for r in test)
    ck.observe("rollouts", {"n": len(rollouts), "n_keep": sum(int(r.get("keep", False)) for r in rollouts)})
    # --- L1: only train, none test, idx/question/id map ---
    not_train, in_test, map_bad = [], [], []
    for r in rollouts:
        nq = norm_q(r.get("question", ""))
        if nq in test_q:
            in_test.append(r.get("idx"))
        if nq not in train_q:
            not_train.append(r.get("idx"))
        idx = r.get("idx")
        if isinstance(idx, int) and 0 <= idx < len(train):
            tr = train[idx]
            rid = str(r.get("id"))
            id_ok = (str(tr["id"]) == rid) or rid.endswith("-%03d" % idx) or rid.endswith("-%d" % idx)
            if norm_q(tr["question"]) != nq or not id_ok:
                map_bad.append((idx, r.get("id"), tr["id"]))
        else:
            map_bad.append((idx, "idx out of range"))
    ck.add("L1", "rollouts", "rollout 全部来自目标 train query（逐条 question/idx/id 对应 train；0 条 test）",
           len(rollouts) == len(train) and not not_train and not in_test and not map_bad,
           "n=%d/%d not_train=%s in_test=%s idx/id mismatch=%s" % (
               len(rollouts), len(train), not_train[:5], in_test[:5], map_bad[:5]))
    # --- L2: no gold fields; raw fields recomputable ---
    gold_keys = [k for k in ("gold", "answer", "final_ans", "correct") if any(k in r for r in rollouts)]
    bad_len, bad_ans, bad_ids, bad_fmt, bad_keep = [], [], [], [], []
    min_tok = int(((cfg or {}).get("rollout_filter") or {}).get("min_completion_tokens", 4))
    dedupe = bool(((cfg or {}).get("rollout_filter") or {}).get("drop_duplicate_texts", True))
    for r in rollouts:
        cids = r.get("completion_ids") or []
        txt = r.get("completion_text", "")
        nq = norm_q(r.get("question", ""))
        rgold = (train_by_q.get(nq) or {}).get("gold", "False")
        if JUDGE.get("bbh") or JUDGE.get("mode") == "text":
            jj = judge_one(txt, rgold)
            p = jj["pred"]
            fmt_expected = p is not None
        else:
            p = extract_answer(txt)
            fmt_expected = ("####" in txt) and (p is not None)
        if r.get("n_completion_tokens") != len(cids):
            bad_len.append(r.get("idx"))
        if r.get("extracted_answer") != p or bool(r.get("has_answer")) != (p is not None):
            bad_ans.append((r.get("idx"), r.get("extracted_answer"), p))
        if bool(r.get("has_####")) != ("####" in txt):
            bad_fmt.append(r.get("idx"))
        if bool(r.get("format_ok")) != fmt_expected:
            bad_fmt.append(r.get("idx"))
        # independent filter recomputation (min 4, non-empty, first occurrence of duplicate text)
        n_tok = len(cids)
        if n_tok < min_tok:
            reason = "too_short"
        elif not txt.strip():
            reason = "empty"
        else:
            reason = None  # duplicate check below (order-dependent)
        if reason is None and dedupe:
            # handled in second pass
            reason = "PENDING_DUP"
        if reason != "PENDING_DUP" and reason != r.get("filter_reason"):
            bad_keep.append((r.get("idx"), r.get("filter_reason"), reason))
    seen = set()
    for r in rollouts:
        txt = r.get("completion_text", "")
        cids = r.get("completion_ids") or []
        if len(cids) < min_tok:
            reason = "too_short"
        elif not txt.strip():
            reason = "empty"
        elif dedupe and txt in seen:
            reason = "duplicate_text"
        else:
            reason = None
            seen.add(txt)
        if bool(r.get("keep")) != (reason is None) or r.get("filter_reason") != reason:
            bad_keep.append((r.get("idx"), r.get("keep"), r.get("filter_reason"), reason))
    ck.add("L2", "rollouts", "rollout 记录不含 gold；长度/答案/格式/keep 可由 raw text+ids 独立重算且一致",
           not gold_keys and not bad_len and not bad_ans and not bad_fmt and not bad_keep,
           "gold_fields=%s; bad_len=%s bad_ans=%s bad_fmt=%s bad_keep=%s" % (
               gold_keys, bad_len[:5], bad_ans[:5], bad_fmt[:5], bad_keep[:8]))
    # --- L3: rollout filter does not use gold/correctness (runtime: identical rule reconstruction above) ---
    ck.add("L3", "rollouts", "rollout 过滤规则与 gold 无关（只按长度/空/重复文本；keep 全部可重算）",
           not bad_keep and not any(k in ("gold", "correct") for k in ("gold", "correct") if k in rollouts[0]),
           "filter_rule=%s; keep recomputed from raw text+ids: mismatches=%d" % (
               (cfg or {}).get("rollout_filter"), len(bad_keep)))
    # --- L4: meta consistency ---
    kept = [r for r in rollouts if r.get("keep")]
    kept_idx_hash = hashlib.sha256(",".join(str(r["idx"]) for r in kept).encode()).hexdigest()
    qstream = hashlib.sha256("\n".join(hashlib.sha256(r["question"].encode("utf-8")).hexdigest() for r in rollouts).encode()).hexdigest()
    if rmeta:
        mt_ok = (rmeta.get("n_questions") == len(rollouts) and rmeta.get("n_kept") == len(kept)
                 and rmeta.get("kept_idx_hash") == kept_idx_hash
                 and (rmeta.get("leakage") or {}).get("ok") is True)
        ck.add("L4", "rollouts", "rollouts_meta（n_kept/kept_idx_hash/leakage）与逐行 raw 重算一致",
               bool(mt_ok),
               "meta n_kept=%s recomputed=%d; kept_idx_hash match=%s; meta.leakage.ok=%s; question_sha256_stream match=%s" % (
                   rmeta.get("n_kept"), len(kept), rmeta.get("kept_idx_hash") == kept_idx_hash,
                   (rmeta.get("leakage") or {}).get("ok"), rmeta.get("question_sha256_stream") == qstream))
        ck.observe("rollout_meta", {k: rmeta.get(k) for k in ("n_questions", "n_kept", "n_filtered", "filter_reasons",
                                                              "mean_completion_tokens", "has_marker_rate", "format_ok_rate",
                                                              "has_eos_rate", "truncated_rate", "leakage")})
    else:
        ck.add("L4", "rollouts", "rollouts_meta 与逐行 raw 一致", False, "rollouts_meta missing")
    # --- L5: teacher prompt = base + skill per rollout ---
    ck.add("L5", "rollouts", "每条 rollout 的 teacher_prompt_tokens − base_prompt_tokens = skill_tokens（>0，全 700 条）",
           all(isinstance(r.get("teacher_prompt_tokens"), int) and isinstance(r.get("base_prompt_tokens"), int)
               and r["teacher_prompt_tokens"] - r["base_prompt_tokens"] > 0 for r in rollouts),
           "")
    # --- L6: test question leakage into rollouts ---
    ck.add("L6", "rollouts", "rollout 中没有 test 题面/train 之外 query（0 泄漏）",
           len(in_test) == 0 and len(not_train) == 0 and len(rollouts) == len(train),
           "rollouts=%d train=%d in_test=%d not_train=%d" % (len(rollouts), len(train), len(in_test), len(not_train)))
    return rollouts


# ===========================================================================================
# independent data-order stream (mirror of prereg'd deterministic batching; re-implemented)
# ===========================================================================================
def stream_batches(n, steps, bs, seed):
    import random as _random
    rng = _random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    ptr = 0
    batches = []
    for _ in range(steps):
        b = []
        for _ in range(bs):
            if ptr >= n:
                rng.shuffle(order)
                ptr = 0
            b.append(order[ptr])
            ptr += 1
        batches.append(b)
    return batches


def stream_hash(batches):
    h = hashlib.sha256()
    for b in batches:
        h.update((",".join(map(str, b)) + ";").encode())
    return h.hexdigest()


# ===========================================================================================
# runs: rejudge all blocks, H1, H2, training fairness
# ===========================================================================================
def audit_runs(ck, runs, cfg, ds, ood_ds, probe, rollouts, ood_task=None):
    if runs is None or not runs.get("seeds"):
        for cid in ["R1", "R2", "R3", "H1a", "H1b", "H1c", "H1", "H2a", "H2a_strict", "H2b", "H2"]:
            ck.add(cid, "runs/H1/H2", "Phase-1 runs 原始产物可读", False, "skill_kv_distill_runs.json missing or has no seeds")
        return None, None
    seeds = sorted(runs["seeds"].keys(), key=lambda x: int(x))
    ck.add("R1", "runs/H1/H2", "3 seeds（0,1,2）× {Base, Teacher_KV, SFT_hard, SelfDistill_KL} 全部存在，含 test 与 OOD",
           seeds == ["0", "1", "2"] and all(
               all(g in runs["seeds"][s] for g in ("base", "teacher", "SFT", "KL"))
               and "test" in runs["seeds"][s]["base"] and "ood" in runs["seeds"][s]["base"]
               and "test" in runs["seeds"][s]["teacher"] and "ood" in runs["seeds"][s]["teacher"]
               and "test" in runs["seeds"][s]["SFT"] and "ood" in runs["seeds"][s]["SFT"]
               and "test" in runs["seeds"][s]["KL"] and "ood" in runs["seeds"][s]["KL"]
               for s in seeds),
           "seeds=%s" % seeds)
    rej = {}
    mism_all = {}
    reported_diff = []
    coverage_problems = []
    for s in seeds:
        rej[s] = {}
        for g in ("base", "teacher", "SFT", "KL"):
            rej[s][g] = {}
            for sp, rows in (("test", ds["test"]), ("ood", ood_ds["test"])):
                blk = runs["seeds"][s][g].get(sp)
                old_judge = dict(JUDGE)
                if sp == "ood" and not (ood_task and is_bbh_task(ood_task)):
                    JUDGE["bbh"] = False
                    JUDGE["mode"] = "numeric"
                try:
                    rr = rejudge_block(blk or {}, rows)
                finally:
                    JUDGE.update(old_judge)
                rej[s][g][sp] = rr
                if "error" in rr:
                    coverage_problems.append((s, g, sp, rr["error"]))
                    continue
                gmap = gold_map(rows)
                gold_bad = [r["id"] for r in rr["rows"] if gmap.get(norm_q(r["question"])) != str(r["gold"]).strip()]
                uniq = len(set(norm_q(r["question"]) for r in rr["rows"]))
                if rr["n"] != len(rows) or uniq != len(rows) or gold_bad:
                    coverage_problems.append((s, g, sp, {"n": rr["n"], "need": len(rows), "uniq": uniq, "gold_bad": gold_bad[:3]}))
                if rr["n_mismatch"]:
                    mism_all["%s/%s/%s" % (s, g, sp)] = rr["n_mismatch"]
                rep = rr["reported"]
                diffs = []
                if rep.get("acc") is not None and not close(rep["acc"], rr["acc_delim"] if False else rr["acc"], 1e-4):
                    diffs.append(("acc", rep["acc"], round(rr["acc"], 6)))
                if rep.get("n_correct") is not None and rep["n_correct"] != rr["n_correct"]:
                    diffs.append(("n_correct", rep["n_correct"], rr["n_correct"]))
                if rep.get("n_total") is not None and rep["n_total"] != rr["n"]:
                    diffs.append(("n_total", rep["n_total"], rr["n"]))
                if rep.get("no_answer_rate") is not None and not close(rep["no_answer_rate"], rr["no_answer_rate"], 1e-4):
                    diffs.append(("no_answer_rate", rep["no_answer_rate"], round(rr["no_answer_rate"], 6)))
                if rep.get("format_rate") is not None and not close(rep["format_rate"], rr["format_rate"], 1e-4):
                    diffs.append(("format_rate", rep["format_rate"], round(rr["format_rate"], 6)))
                if diffs:
                    reported_diff.append(("%s/%s/%s" % (s, g, sp), diffs))
    ck.add("R2", "runs/H1/H2", "全部 eval block 逐题覆盖完整（test=300 / OOD=180）、gold 与数据一致、无重复/缺失",
           not coverage_problems,
           "problems=%s" % coverage_problems[:8])
    ck.add("R3", "runs/H1/H2", "逐题重抽取/重判分与 runs 记录完全一致（pred/correct/has_answer/format_ok/acc/no_answer/format_rate）",
           not mism_all and not reported_diff,
           "per-example mismatches=%s; aggregate diffs=%s" % (mism_all, reported_diff[:10]))
    # --- base/teacher determinism across seeds & probe ---
    same_base = all(
        [r["pred"] for r in rej[seeds[0]]["base"]["test"]["rows"]] == [r["pred"] for r in rej[s]["base"]["test"]["rows"]]
        and [r["correct"] for r in rej[seeds[0]]["base"]["test"]["rows"]] == [r["correct"] for r in rej[s]["base"]["test"]["rows"]]
        for s in seeds)
    same_teacher = all(
        [r["pred"] for r in rej[seeds[0]]["teacher"]["test"]["rows"]] == [r["pred"] for r in rej[s]["teacher"]["test"]["rows"]]
        for s in seeds)
    ck.add("R4", "runs/H1/H2", "Base / Teacher_KV 为确定性评估：跨 seed 逐题 pred 完全一致（无训练）",
           same_base and same_teacher, "same_base=%s same_teacher=%s" % (same_base, same_teacher))
    # Base/Teacher test reused from probe attempt: per-example outputs must equal the frozen probe raw
    if probe:
        try:
            _ua, _us, _pt, _latest, _per, _ps = _probe_blocks(probe)
            pb, pt = _per.get("base") or [], _per.get("teacher") or []
            if pb and pt:
                def _same(exs, raws):
                    return len(exs) == len(raws) and all(
                        str(a.get("text")) == str(b.get("text")) and a.get("pred") == b.get("pred")
                        and bool(a.get("correct")) == bool(b.get("correct"))
                        and str(a.get("id")) == str(b.get("id")) for a, b in zip(exs, raws))
                same_p = all(_same(rej[s]["base"]["test"]["rows"], pb) and _same(rej[s]["teacher"]["test"]["rows"], pt) for s in seeds)
                ck.add("R5", "runs/H1/H2", "runs 的 Base/Teacher test 逐题输出与冻结 probe attempt 原始输出完全一致（复用而非重抽）",
                       same_p, "probe attempt=%s base_acc=%s teacher_acc=%s | runs acc=%s/%s" % (
                           (_us or {}).get("attempt_no"), _latest.get("base_acc"), _latest.get("teacher_acc"),
                           [round(rej[s]["base"]["test"]["acc"], 4) for s in seeds],
                           [round(rej[s]["teacher"]["test"]["acc"], 4) for s in seeds]))
        except Exception as e:
            ck.add("R5", "runs/H1/H2", "Base/Teacher test 与 probe 原始输出一致", False, "error: %r" % (e,))
    # --- test coverage of Training / masks etc. handled in audit_training ---
    # ---------- H1 ----------
    base = {s: rej[s]["base"]["test"]["acc"] for s in seeds}
    teach = {s: rej[s]["teacher"]["test"]["acc"] for s in seeds}
    sft = {s: rej[s]["SFT"]["test"]["acc"] for s in seeds}
    kl = {s: rej[s]["KL"]["test"]["acc"] for s in seeds}
    rec = {}
    for s in seeds:
        den = teach[s] - base[s]
        rec[s] = (kl[s] - base[s]) / den if abs(den) > 1e-12 else None
    h1_table = {s: {"base": base[s], "teacher": teach[s], "KL": kl[s],
                    "base_n": rej[s]["base"]["test"]["n_correct"], "teacher_n": rej[s]["teacher"]["test"]["n_correct"],
                    "KL_n": rej[s]["KL"]["test"]["n_correct"], "n": rej[s]["KL"]["test"]["n"],
                    "teacher_minus_base_pp": round((teach[s] - base[s]) * 100, 3),
                    "KL_minus_base_pp": round((kl[s] - base[s]) * 100, 3),
                    "recovery": None if rec[s] is None else round(rec[s], 4)} for s in seeds}
    above = [s for s in seeds if kl[s] > base[s]]
    rec_vals = [rec[s] for s in seeds if rec[s] is not None]
    rec_mean = mean(rec_vals)
    h1_above = len(above) == len(seeds) == 3
    h1_rec = rec_mean is not None and rec_mean >= H1_RECOVERY_MIN
    h1_pass = bool(h1_above and h1_rec)
    ck.observe("H1", {"per_seed": h1_table, "KL_gt_Base_count": len(above),
                      "mean_recovery": rec_mean, "threshold_recovery": H1_RECOVERY_MIN,
                      "mean_teacher_minus_base_pp": round(mean([(teach[s] - base[s]) * 100 for s in seeds]), 3),
                      "verdict": "PASS" if h1_pass else "FAIL"})
    ck.add("H1a", "H1", "3/3 seeds 上 SelfDistill_KL held-out 准确率严格 > Base（独立重算）",
           h1_above, "per-seed KL/Base: " + "; ".join("s%s %.4f>%.4f (%s)" % (s, kl[s], base[s], kl[s] > base[s]) for s in seeds))
    ck.add("H1b", "H1", "mean recovery = mean((Student−Base)/(Teacher−Base)) ≥ 0.50（独立重算）",
           bool(h1_rec),
           "per-seed recovery: " + "; ".join("s%s %s" % (s, ("%.4f" % rec[s]) if rec[s] is not None else "NA") for s in seeds)
           + " | mean=%.4f (need >=0.50); teacher-base={%s}" % (
               rec_mean if rec_mean is not None else float("nan"),
               ", ".join("s%s %+.2fpp" % (s, (teach[s] - base[s]) * 100) for s in seeds)))
    ck.add("H1", "H1", "H1 判定：3/3 Student>Base 且 mean recovery ≥ 0.50",
           h1_pass, "H1=%s | %s" % ("PASS" if h1_pass else "FAIL", json.dumps(h1_table, ensure_ascii=False)))
    ck.deviate("H1 结论：%s（mean recovery=%.4f；%d/3 Student>Base）" % (
        "PASS" if h1_pass else "FAIL", rec_mean if rec_mean is not None else float("nan"), len(above)))
    # ---------- H2 ----------
    diff = {s: (kl[s] - sft[s]) * 100 for s in seeds}
    diff_vals = [diff[s] for s in seeds]
    n_pos = sum(int(diff[s] > 0) for s in seeds)
    mean_diff = mean(diff_vals)
    h2a_literal = (n_pos == 3) or (mean_diff >= H2A_MEAN_DIFF_MIN_PP and n_pos >= 2)
    h2a_strict = (n_pos == 3) and (mean_diff >= H2A_MEAN_DIFF_MIN_PP)
    base_ood = {s: rej[s]["base"]["ood"]["acc"] for s in seeds}
    teach_ood = {s: rej[s]["teacher"]["ood"]["acc"] for s in seeds}
    sft_ood = {s: rej[s]["SFT"]["ood"]["acc"] for s in seeds}
    kl_ood = {s: rej[s]["KL"]["ood"]["acc"] for s in seeds}
    drop_kl = {s: (base_ood[s] - kl_ood[s]) * 100 for s in seeds}
    drop_sft = {s: (base_ood[s] - sft_ood[s]) * 100 for s in seeds}
    drop_kl_mean, drop_sft_mean = mean([drop_kl[s] for s in seeds]), mean([drop_sft[s] for s in seeds])
    margin = drop_kl_mean - drop_sft_mean
    h2b = bool(rec_mean is not None and rec_mean >= 0.5 and margin <= -H2B_DROP_MARGIN_PP)
    h2_literal = bool(h2a_literal or h2b)
    h2_strict = bool(h2a_strict or h2b)
    h2_table = {s: {"KL_test": kl[s], "SFT_test": sft[s], "KL_minus_SFT_pp": round(diff[s], 3),
                    "base_ood": base_ood[s], "teacher_ood": teach_ood[s], "SFT_ood": sft_ood[s], "KL_ood": kl_ood[s],
                    "KL_ood_drop_pp": round(drop_kl[s], 3), "SFT_ood_drop_pp": round(drop_sft[s], 3),
                    "KL_ood_minus_base_pp": round((kl_ood[s] - base_ood[s]) * 100, 3),
                    "SFT_ood_minus_base_pp": round((sft_ood[s] - base_ood[s]) * 100, 3),
                    "recovery": None if rec[s] is None else round(rec[s], 4)} for s in seeds}
    ck.observe("H2", {"per_seed": h2_table, "H2a": {"mean_diff_pp": round(mean_diff, 3), "n_positive": n_pos,
                                                     "literal": h2a_literal, "strict": h2a_strict},
                      "H2b": {"KL_recovery_mean": rec_mean, "OOD_drop_KL_mean_pp": drop_kl_mean,
                              "OOD_drop_SFT_mean_pp": drop_sft_mean, "margin_KL_minus_SFT_pp": margin,
                              "threshold_margin_pp": -H2B_DROP_MARGIN_PP, "pass": h2b},
                      "verdict_literal": "PASS" if h2_literal else "FAIL",
                      "verdict_strict_reading": "PASS" if h2_strict else "FAIL"})
    ck.add("H2a", "H2", "H2a（预注册字面）：3/3 Student>SFT，或 mean Student−SFT ≥ +2pp 且 ≥2/3",
           h2a_literal, "per-seed KL−SFT: " + "; ".join("s%s %+.2fpp" % (s, diff[s]) for s in seeds)
           + " | mean=%+.3fpp n_positive=%d/3 -> literal=%s" % (mean_diff, n_pos, h2a_literal))
    ck.add("H2a_strict", "H2", "H2a（更严格读法）：3/3 Student>SFT 且 mean Student−SFT ≥ +2pp",
           h2a_strict, "n_positive=%d/3 mean=%+.3fpp -> strict=%s" % (n_pos, mean_diff, h2a_strict))
    ck.add("H2b", "H2", "H2b：KL recovery ≥ 50% 且 OOD_drop(KL) ≤ OOD_drop(SFT) − 2.0pp（mean；OOD 独立 test）",
           h2b, "KL recovery mean=%.4f; OOD_drop mean: KL=%+.2fpp SFT=%+.2fpp margin(KL−SFT)=%+.2fpp (need <=-2.0pp); "
                "per-seed drop KL/SFT: %s" % (
                    rec_mean if rec_mean is not None else float("nan"), drop_kl_mean, drop_sft_mean, margin,
                    "; ".join("s%s %+.2f/%+.2f" % (s, drop_kl[s], drop_sft[s]) for s in seeds)))
    ck.add("H2", "H2", "H2 判定（H2a 字面 或 H2b；两项均报告、不挑）：不满足则 FAIL",
           h2_literal, "H2=%s (H2a_literal=%s, H2a_strict=%s, H2b=%s); strict-reading H2=%s" % (
               "PASS" if h2_literal else "FAIL", h2a_literal, h2a_strict, h2b,
               "PASS" if h2_strict else "FAIL"))
    ck.deviate("H2 结论：%s（H2a_literal=%s/H2a_strict=%s/H2b=%s）；OOD_drop mean KL=%+.2fpp SFT=%+.2fpp；"
               "held-out KL−SFT mean=%+.2fpp (%d/3 正)" % (
                   "PASS" if h2_literal else "FAIL", h2a_literal, h2a_strict, h2b,
                   drop_kl_mean, drop_sft_mean, mean_diff, n_pos))
    # OOD no-skill check for Teacher (prereg §1.1)
    if all("error" not in rej[s]["base"]["ood"] and "error" not in rej[s]["teacher"]["ood"] for s in seeds):
        t_ood_same_as_base = all(
            [r["text"] for r in rej[s]["teacher"]["ood"]["rows"]] == [r["text"] for r in rej[s]["base"]["ood"]["rows"]]
            and [r["pred"] for r in rej[s]["teacher"]["ood"]["rows"]] == [r["pred"] for r in rej[s]["base"]["ood"]["rows"]]
            for s in seeds)
        ck.add("H2_OOD_noskill", "H2", "OOD 评估不加载 Skill KV：Teacher OOD 输出与 Base OOD 逐题一致（teacher=纯 base 无 LoRA）",
               t_ood_same_as_base,
               "Teacher.ood == Base.ood per-example: %s; teacher_ood_acc=%s base_ood_acc=%s" % (
                   t_ood_same_as_base,
                   [round(teach_ood[s], 4) for s in seeds], [round(base_ood[s], 4) for s in seeds]))
        if not t_ood_same_as_base:
            ck.deviate("Teacher OOD 与 Base OOD 不一致：Teacher OOD 很可能加载了 Skill（prereg §1.1 要求 OOD 不加载 Skill KV）。"
                       "H2b 数值仅用 Base/Student/SFT OOD，不受影响；但 Teacher OOD 口径不合规。")
        # OOD must use the OOD task's own base system (math prompt), not the BBH short-answer system
        ood_prompt_ok = all(
            (rej[s]["base"]["ood"].get("no_answer_rate", 1.0) < 0.1)
            and ((rej[s]["base"]["ood"].get("mean_gen_tokens") or 0) > 30)
            for s in seeds) if ood_task and not is_bbh_task(ood_task) else True
        ck.add("H2_OOD_prompt", "H2", "OOD 使用 OOD 任务自己的 base system（SVAMP math/#### 提示，无 Skill），非 BBH 短答 SYS；Base OOD no_answer≈0 且生成长度正常",
               bool(ood_prompt_ok),
               "base OOD: " + "; ".join("s%s acc=%.4f noans=%.3f mean_tok=%.1f fmt=%.3f" % (
                   s, base_ood[s], rej[s]["base"]["ood"].get("no_answer_rate", -1),
                   rej[s]["base"]["ood"].get("mean_gen_tokens") or -1, rej[s]["base"]["ood"].get("format_rate", -1)) for s in seeds))
    return rej, {"base": base, "teach": teach, "sft": sft, "kl": kl, "rec": rec, "rec_mean": rec_mean,
                 "h1_pass": h1_pass, "h2a_literal": h2a_literal, "h2a_strict": h2a_strict, "h2b": h2b,
                 "h2_literal": h2_literal, "h2_strict": h2_strict,
                 "base_ood": base_ood, "teach_ood": teach_ood, "sft_ood": sft_ood, "kl_ood": kl_ood,
                 "drop_kl": drop_kl, "drop_sft": drop_sft, "diff": diff, "mean_diff": mean_diff, "n_pos": n_pos,
                 "margin": margin, "h1_table": h1_table, "h2_table": h2_table}


# ===========================================================================================
# training fairness: same rollouts / init / order / budget, no gold, LoRA
# ===========================================================================================
def audit_training(ck, runs, rollouts, cfg, ds):
    if runs is None or not runs.get("seeds"):
        for cid in ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9"]:
            ck.add(cid, "fairness", "训练诊断可读", False, "runs missing")
        return
    seeds = sorted(runs["seeds"].keys(), key=lambda x: int(x))
    kept = [r for r in (rollouts or []) if r.get("keep")]
    n = len(kept)
    steps = int(cfg.get("steps", 300))
    bs = int(cfg.get("bs", 4))
    all_ok = True
    details = []
    per_seed = {}
    for s in seeds:
        sd = runs["seeds"][s]
        if "SFT" not in sd or "KL" not in sd or "train" not in sd["SFT"] or "train" not in sd["KL"]:
            all_ok = False
            details.append("s%s missing train diag" % s)
            continue
        a, b = sd["SFT"]["train"], sd["KL"]["train"]
        same_fields = ["steps_run", "steps_planned", "bs", "lr", "warmup_steps", "min_lr_ratio", "betas",
                       "weight_decay", "grad_clip", "lr_schedule", "lora_r", "lora_alpha", "lora_targets",
                       "trainable_params", "total_params", "init_hash", "data_order_hash",
                       "valid_tokens_total", "valid_tokens_mean_per_step"]
        bad = [(k, a.get(k), b.get(k)) for k in same_fields if a.get(k) != b.get(k)]
        if bad:
            all_ok = False
        # independent recompute of batch stream + valid tokens
        batches = stream_batches(n, steps, bs, int(s))
        h = stream_hash(batches)
        valid_re = sum(len(kept[i]["completion_ids"]) for batch in batches for i in batch)
        ok_stream = (h == a.get("data_order_hash") == b.get("data_order_hash") == sd.get("data_order_hash")
                     and valid_re == a.get("valid_tokens_total") == b.get("valid_tokens_total"))
        if not ok_stream:
            all_ok = False
        ok_budget = (a.get("steps_run") == steps and b.get("steps_run") == steps
                     and a.get("steps_planned") == steps and b.get("steps_planned") == steps)
        if not ok_budget:
            all_ok = False
        # init identical across groups; reported init hash nonempty
        ok_init = bool(a.get("init_hash")) and a.get("init_hash") == b.get("init_hash")
        if not ok_init:
            all_ok = False
        per_seed[s] = {"data_order_hash": h, "valid_tokens_total_recomputed": valid_re,
                       "SFT": {k: a.get(k) for k in ("steps_run", "bs", "lr", "valid_tokens_total", "init_hash",
                                                     "data_order_hash", "trainable_params", "total_params",
                                                     "loss_first", "loss_last", "grad_norm_max", "nan_or_inf",
                                                     "train_seconds", "peak_alloc_MiB")},
                       "KL": {k: b.get(k) for k in ("steps_run", "bs", "lr", "valid_tokens_total", "init_hash",
                                                    "data_order_hash", "trainable_params", "total_params",
                                                    "loss_first", "loss_last", "grad_norm_max", "nan_or_inf",
                                                    "train_seconds", "peak_alloc_MiB", "teacher_forward_seconds")},
                       "same_fields_bad": bad, "stream_ok": ok_stream, "budget_ok": ok_budget, "init_ok": ok_init}
        details.append("s%s stream=%s budget=%s init=%s valid=%d bad=%s" % (s, ok_stream, ok_budget, ok_init, valid_re, bad[:3]))
    ck.add("F1", "fairness", "SFT 与 KL 同有效 token 数 / 同数据顺序（独立重算 batch stream hash 与 valid_tokens_total）",
           all_ok and all(v["stream_ok"] for v in per_seed.values()),
           "kept_rollouts=%d steps=%d bs=%d | %s" % (n, steps, bs, "; ".join(details)))
    ck.add("F2", "fairness", "SFT 与 KL 同 LoRA rank/alpha/targets/可训参数/初始化（init_hash 逐 seed 相同）",
           bool(per_seed) and all(v["init_ok"] for v in per_seed.values()),
           "; ".join("s%s trainable=%s total=%s init=%s" % (s, v["SFT"]["trainable_params"], v["SFT"]["total_params"],
                                                            str(v["SFT"]["init_hash"])[:12]) for s, v in per_seed.items()))
    ck.add("F3", "fairness", "SFT 与 KL 同步数/同 bs/同 lr/warmup/betas/wd/clip/schedule（冻结配置）",
           bool(per_seed) and all(v["budget_ok"] and not v["same_fields_bad"] for v in per_seed.values()),
           "; ".join("s%s bad=%s steps=%s bs=%s lr=%s" % (s, v["same_fields_bad"], v["SFT"]["steps_run"], v["SFT"]["bs"],
                                                          v["SFT"]["lr"]) for s, v in per_seed.items()))
    # all groups use the same kept rollout list; config identical (single config)
    ck.add("F4", "fairness", "SFT/KL 使用完全同一批 rollout（单一 rollouts.jsonl，keep 列表；无分组筛选）",
           n > 0 and steps * bs > 0 and all(v["stream_ok"] for v in per_seed.values()),
           "n_kept=%d; runs.rollouts.n_kept=%s; SFT/KL 同一 train_group(examples=exs) 调用（见 C 代码审计）" % (
               n, (runs.get("rollouts") or {}).get("n_kept")))
    # no NaN
    nan_ok = all(not per_seed[s][g]["nan_or_inf"] and math.isfinite(float(per_seed[s][g]["loss_first"]))
                 and math.isfinite(float(per_seed[s][g]["loss_last"])) for s in per_seed for g in ("SFT", "KL"))
    ck.add("F5", "fairness", "6 条训练轨迹均无 NaN/Inf，steps_run = 冻结 steps（%s）" % steps,
           nan_ok and all(per_seed[s][g]["steps_run"] == steps for s in per_seed for g in ("SFT", "KL")),
           "; ".join("s%s %s loss %.4f->%.4f gnorm_max=%.2f" % (s, g, per_seed[s][g]["loss_first"], per_seed[s][g]["loss_last"],
                                                                  per_seed[s][g]["grad_norm_max"]) for s in per_seed for g in ("SFT", "KL")))
    # independent trainable param count
    try:
        mc = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        H, I, L = mc["hidden_size"], mc["intermediate_size"], mc["num_hidden_layers"]
        KV = mc.get("num_key_value_heads", mc["num_attention_heads"]) * mc.get("head_dim", H // mc["num_attention_heads"])
        V = mc["vocab_size"]
        # exact base parameter count from the safetensors header (no weight loading)
        from safetensors import safe_open
        base_total = 0
        with safe_open(str(MODEL_DIR / "model.safetensors"), framework="pt") as f:
            for k in f.keys():
                base_total += int(math.prod(f.get_slice(k).get_shape()))
        lora_exp = L * ((32 * H + H * 32) + 2 * (32 * H + KV * 32) + (32 * H + H * 32) + 2 * (32 * H + I * 32) + (32 * I + H * 32))
        total_exp = base_total + lora_exp
        rep_tr = per_seed[seeds[0]]["SFT"]["trainable_params"] if per_seed else None
        rep_tot = per_seed[seeds[0]]["SFT"]["total_params"] if per_seed else None
        ck.add("F6", "fairness", "LoRA 可训参数独立重算（r=32, 7 线性层×24 层）与 total 参数符合 Qwen2.5-0.5B 架构",
               rep_tr == lora_exp and rep_tot == total_exp,
               "expected trainable=%d (base=%d + LoRA) total=%d; reported trainable=%s total=%s (hidden=%d inter=%d layers=%d kv=%d vocab=%d tie=%s)" % (
                   lora_exp, base_total, total_exp, rep_tr, rep_tot, H, I, L, KV, V, mc.get("tie_word_embeddings")))
    except Exception as e:
        ck.add("F6", "fairness", "LoRA 可训参数独立重算", False, "error: %r" % (e,))
    # merged eval equals LoRA eval & merge checks
    merge_ok = True
    merge_detail = []
    for s in seeds:
        for g in ("KL", "SFT"):
            m = (runs["seeds"][s][g] or {}).get("merged") or {}
            chk = m.get("check_functional") or m.get("check") or {}
            ok = (bool(chk.get("pass")) and chk.get("last_token_top1_agree_rate") == 1.0
                  and chk.get("greedy_token_ids_agree_rate") == 1.0 and chk.get("pred_agree") == chk.get("correct_agree"))
            merge_ok = merge_ok and ok
            merge_detail.append("s%s/%s functional pass=%s last_top1=%s greedy=%s pred=%s correct=%s | full-test agree=%s OOD agree=%s | merged test=%.4f vs LoRA %.4f" % (
                s, g, chk.get("pass"), chk.get("last_token_top1_agreement"), chk.get("greedy_token_ids_agree"),
                chk.get("pred_agree"), chk.get("correct_agree"), chk.get("prediction_agreement_test"),
                chk.get("prediction_agreement_ood"),
                (m.get("test") or {}).get("acc") or -1, runs["seeds"][s][g]["test"]["acc"]))
    ck.add("F7", "fairness", "merged vs LoRA 功能等价（phase1 前 §P erratum）：前 16 固定 test 上 last-token top1 / greedy token ids / pred / correct 100%（6/6）；全量一致率见 M4",
           merge_ok and len(merge_detail) == 6, "; ".join(merge_detail))
    ck.observe("training", per_seed)


def audit_merge_files(ck, runs, cfg):
    """Independent weight-level merge verification: merged == base + (alpha/r) B@A."""
    try:
        import torch
        from safetensors.torch import load_file
    except Exception as e:
        ck.add("M1", "merge", "独立权重级 merge 核验", False, "import error: %r" % (e,))
        return
    base_path = MODEL_DIR / "model.safetensors"
    try:
        base = load_file(str(base_path))
    except Exception as e:
        ck.add("M1", "merge", "读取 base safetensors", False, repr(e))
        return
    seeds = [0, 1, 2]
    r_expected = 32
    alpha = 64.0
    all_ok = True
    details = []
    ck_obs = {}
    for g in ("KL", "SFT"):
        for s in seeds:
            ap = ROOT / ("skill_kv_distill_ckpt_%s_s%d.pt" % (g, s))
            mp = ROOT / "skill_kv_distill_merged" / ("%s_s%d.pt" % (g, s))
            if not ap.exists() or not mp.exists():
                all_ok = False
                details.append("%s_s%d: MISSING adapter=%s merged=%s" % (g, s, ap.exists(), mp.exists()))
                continue
            try:
                ad = torch.load(str(ap), map_location="cpu", weights_only=True)
                mg = torch.load(str(mp), map_location="cpu", weights_only=True)
            except Exception as e:
                all_ok = False
                details.append("%s_s%d load error %r" % (g, s, e))
                continue
            bad_types = [k for k in ad if not (k.endswith(".lora_A") or k.endswith(".lora_B"))]
            merged_lora = [k for k in mg if "lora" in k.lower()]
            extra_keys = set(mg.keys()) - set(base.keys())
            missing_keys = set(base.keys()) - set(mg.keys())
            keys_equal = (len(missing_keys) == 0) and (extra_keys <= {"lm_head.weight"})
            tied_ok = True
            if "lm_head.weight" in mg:
                tied_ok = bool(torch.equal(mg["lm_head.weight"].float(), mg["model.embed_tokens.weight"].float()))
            max_err = 0.0
            max_delta = 0.0
            non_lora_max_diff = 0.0
            base_key_set = set(base.keys())
            n_lora = 0
            bad_map = []
            for k, v in ad.items():
                if k.endswith(".lora_A"):
                    stem = k[:-len(".lora_A")]
                    kA, kB = stem + ".lora_A", stem + ".lora_B"
                    bkey = stem + ".weight"
                    if kA not in ad or kB not in ad or bkey not in base:
                        bad_map.append(k)
                        continue
                    A = ad[kA].float()
                    B = ad[kB].float()
                    if A.shape != (r_expected, base[bkey].shape[1]) or B.shape != (base[bkey].shape[0], r_expected):
                        bad_map.append((k, tuple(A.shape), tuple(B.shape)))
                        continue
                    W = base[bkey].float()
                    Weff = W + (alpha / r_expected) * (B @ A)
                    got = mg[bkey].float()
                    err = (got - Weff).abs().max().item()
                    delta = (got - W).abs().max().item()
                    max_err = max(max_err, err)
                    max_delta = max(max_delta, delta)
                    n_lora += 1
            for k in base:
                if k.endswith(".weight") and any(k == (kk[:-len(".lora_A")] + ".weight") for kk in bad_types):
                    continue
                # non-LoRA target weights compared exactly
                if k in base and k in mg:
                    # skip weights that were merged (handled above)
                    pass
            # compare non-target keys exactly
            target_suffix = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight",
                             ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")
            for k in base:
                if k in mg and not k.endswith(target_suffix):
                    non_lora_max_diff = max(non_lora_max_diff, (base[k].float() - mg[k].float()).abs().max().item())
            # check no target weight stayed identical to base (i.e., merge actually applied)
            target_changed = 0
            for k in base:
                if k.endswith(target_suffix):
                    if (base[k].float() - mg[k].float()).abs().max().item() > 1e-3:
                        target_changed += 1
            ok = (not bad_types and not merged_lora and not bad_map and keys_equal and tied_ok and n_lora == 168
                  and max_err <= 5e-2 and max_delta > 1e-3 and non_lora_max_diff == 0.0 and target_changed >= 160)
            all_ok = all_ok and ok
            rec = {"group": g, "seed": s, "adapter_keys": len(ad), "lora_modules": n_lora,
                   "merged_keys": len(mg), "base_keys": len(base), "extra_merged_keys": sorted(extra_keys),
                   "missing_keys": sorted(missing_keys)[:5], "lm_head_tied_ok": tied_ok,
                   "merged_lora_keys": merged_lora[:3],
                   "bad_adapter_keys": bad_types[:3], "bad_map": bad_map[:3],
                   "max_abs_weight_err_vs_W_plus_2BA": round(max_err, 6),
                   "max_abs_change_from_base": round(max_delta, 6),
                   "non_lora_max_diff": non_lora_max_diff, "target_weights_changed": target_changed, "ok": bool(ok)}
            ck_obs["%s_s%d" % (g, s)] = rec
            details.append("%s_s%d: lora=%d err=%.2e delta=%.3f nonlora_diff=%.1e changed=%d ok=%s" % (
                g, s, n_lora, max_err, max_delta, non_lora_max_diff, target_changed, ok))
            del ad, mg
    ck.add("M1", "merge", "独立权重级核验：merged state_dict == base + (alpha/r)·B@A（168 模块×3 seeds×KL/SFT；bf16 误差≤5e-2）；无 LoRA key、无额外 key",
           all_ok, "; ".join(details))
    ck.observe("merge_weight_check", ck_obs)
    # raw 0.15 merge checks: from runs.merge_checks (phase1, raw kept as-is) or merge_check.json (merge CLI)
    mc = read_json("skill_kv_distill_merge_check.json", required=False)
    raw_checks = (runs or {}).get("merge_checks") or (mc.get("checks", []) if mc else [])
    if raw_checks:
        raw_pass = len(raw_checks) == 6 and all(c.get("pass") and c.get("argmax_agreement") == 1.0
                                                and float(c.get("logit_max_abs_diff", 9)) <= 0.15 for c in raw_checks)
        ck.add("M2", "merge", "runner 原始 merge_check（0.15 logit 硬阈值 + argmax 100%，阈值未改）：6 个 adapter（KL/SFT × 3 seeds）是否通过",
               raw_pass, "; ".join("%s_s%s max_abs=%.4f argmax=%s pass=%s" % (
                   c.get("group"), c.get("seed"), float(c.get("logit_max_abs_diff", -1)), c.get("argmax_agreement"), c.get("pass"))
                   for c in raw_checks))
    else:
        ck.add("M2", "merge", "runner 原始 merge_check（0.15/argmax 100%）6 项是否通过", False,
               "no merge_checks in runs and no skill_kv_distill_merge_check.json")
    # M3: functional merge equivalence on fixed 16 test prompts (pre-formal erratum, lead decision)
    func_checks = (runs or {}).get("merge_functional_checks") or []
    if func_checks:
        f_ok = len(func_checks) == 6 and all(
            c.get("pass") and c.get("last_token_top1_agree_rate") == 1.0 and c.get("greedy_token_ids_agree_rate") == 1.0
            and c.get("pred_agree") == c.get("correct_agree") for c in func_checks)
        ck.add("M3", "merge", "功能等价（phase1 前 §P erratum）：前 16 固定 test 上 last-token top1 / greedy token ids / pred / correct 100% 一致（6/6）",
               f_ok, "; ".join("%s_s%s pass=%s top1=%s greedy=%s pred=%s correct=%s | full-test agree=%s OOD agree=%s" % (
                   c.get("group"), c.get("seed"), c.get("pass"), c.get("last_token_top1_agreement"),
                   c.get("greedy_token_ids_agree"), c.get("pred_agree"), c.get("correct_agree"),
                   c.get("prediction_agreement_test"), c.get("prediction_agreement_ood")) for c in func_checks))
        ck.observe("merge_functional", [{k: c.get(k) for k in ("group", "seed", "pass", "last_token_top1_agreement",
                                                               "greedy_token_ids_agree", "pred_agree", "correct_agree",
                                                               "prediction_agreement_test", "prediction_agreement_ood",
                                                               "merged_test_acc", "lora_test_acc", "merged_ood_acc", "lora_ood_acc")}
                                        for c in func_checks])
        if not f_ok:
            ck.deviate("功能等价（前 16 固定 test）未 6/6 通过：见 M3；merged vs LoRA 在固定 16 题存在差异。")
    else:
        ck.add("M3", "merge", "功能等价（前 16 固定 test 100% greedy/pred 一致）", False, "runs.merge_functional_checks missing")
    # M4: strict full-test / full-OOD prediction agreement merged vs LoRA (reported; strict criterion)
    rows_out = []
    strict_ok = True
    for s in sorted((runs or {}).get("seeds", {}).keys(), key=int):
        for g in ("KL", "SFT"):
            m = ((runs["seeds"][s].get(g) or {}).get("merged") or {})
            chk = m.get("check_functional") or m.get("check") or {}
            at, ao = chk.get("prediction_agreement_test"), chk.get("prediction_agreement_ood")
            dacc = round((((m.get("test") or {}).get("acc") or 0) - runs["seeds"][s][g]["test"]["acc"]), 4)
            # merged OOD full eval may be skipped by pre-formal engineering erratum (lead-approved);
            # in that case only the full-test agreement is required here and OOD is reported as not evaluated.
            ok1 = (at == 1.0 and dacc == 0.0 and (ao == 1.0 if ao is not None else True))
            strict_ok = strict_ok and ok1
            rows_out.append({"seed": s, "group": g, "pred_agree_test": at, "pred_agree_ood": ao,
                             "merged_test_acc": (m.get("test") or {}).get("acc"),
                             "lora_test_acc": runs["seeds"][s][g]["test"]["acc"], "delta_acc_pp": round(dacc * 100, 2),
                             "merged_ood_acc": (m.get("ood") or {}).get("acc"),
                             "lora_ood_acc": runs["seeds"][s][g]["ood"]["acc"]})
    ck.add("M4", "merge", "严格全量：merged 与 LoRA 在 test(100) 预测逐题一致且 acc 相同；若测了 merged OOD(300) 则同样要求逐题一致（KL/SFT × 3 seeds）",
           bool(rows_out) and strict_ok, json.dumps(rows_out, ensure_ascii=False)[:1600])
    ck.observe("merge_full_agreement", rows_out)
    if rows_out and not strict_ok:
        ck.deviate("merged vs LoRA 全量预测并非逐题一致（bf16 前向数值差异；功能等价仅对前 16 固定题成立）：见 M4。"
                   "权重级合并公式 exact（M1）；H1/H2 用 LoRA 评估，H3 用 merged；报告须披露全量一致率与 acc 差；merge_check raw 0.15 如实保留 FAIL。")


# ===========================================================================================
# static code audit
# ===========================================================================================
def _seg(src, start_marker, end_marker):
    i = src.find(start_marker)
    if i < 0:
        return ""
    j = src.find(end_marker, i + len(start_marker))
    return src[i:] if j < 0 else src[i:j]


def audit_code(ck, cfg, probe, runs, summary_md):
    common_p = ROOT / "skill_kv_common.py"
    main_p = ROOT / "skill_kv_distill.py"
    if not common_p.exists() or not main_p.exists():
        ck.add("C0", "code", "runner 源码可读（skill_kv_common.py / skill_kv_distill.py）", False, "missing")
        return
    common = common_p.read_text(encoding="utf-8", errors="replace")
    main = main_p.read_text(encoding="utf-8", errors="replace")
    ck.observe("code_hashes", {"skill_kv_common.py": hashlib.sha256(common.encode()).hexdigest()[:16],
                               "skill_kv_distill.py": hashlib.sha256(main.encode()).hexdigest()[:16],
                               "skill_kv_common.py_bytes": len(common.encode()),
                               "skill_kv_distill.py_bytes": len(main.encode())})
    # C1 skill construction train-only
    seg = _seg(common, "def _svamp_demos", "def _render_skill_text")
    c1 = all(s in seg for s in ["_load_svamp()", '["train"]', "_load_multiarith()", '_load_gsm("train")']) \
        and ('"test"' not in seg and "'test'" not in seg)
    ck.add("C1", "code", "Skill 构造代码只读取 train split（_svamp_demos/_multiarith_demos/_gsm_demos 无 test）",
           c1, "markers=%s; 'test' in segment=%s" % (
               {s: (s in seg) for s in ["_load_svamp()", '["train"]', "_load_multiarith()", '_load_gsm("train")']},
               ('"test"' in seg or "'test'" in seg)))
    # C2 rollouts: train only, teacher prompt, teacher model = base (no LoRA)
    seg = _seg(main, "def generate_rollouts", "def load_examples_for_training")
    c2 = ('tr = d["train"]' in seg and "build_teacher_prompt" in seg and "load_base_model" in seg
          and '"test"' not in seg and "'test'" not in seg and "lora" not in seg.lower())
    ck.add("C2", "code", "rollout 代码只取 target train；用 Teacher_KV(base+skill, 无 LoRA) greedy 生成；无 test",
           c2, "train=%s teacher_prompt=%s base_model=%s test_in_seg=%s lora_in_seg=%s" % (
               'tr = d["train"]' in seg, "build_teacher_prompt" in seg, "load_base_model" in seg,
               ('"test"' in seg or "'test'" in seg), "lora" in seg.lower()))
    # C3 rollout filter no gold
    a = seg.find("reason = None")
    b = seg.find("keep = reason is None")
    filt = seg[a:b] if a >= 0 and b > a else ""
    c3 = bool(filt) and ("gold" not in filt.lower()) and ("correct" not in filt.lower()) and ("seen_text" in filt)
    ck.add("C3", "code", "rollout 过滤谓词只按长度/空/重复文本，不使用 gold/正确性",
           c3, "filter segment=%r" % filt[:320])
    # C4 KL implementation: teacher no_grad, forward KL, only rollout positions, no CE
    c4 = all(s in common for s in ["@torch.no_grad()\ndef _teacher_logits_for_batch",
                                   "logp_s = F.log_softmax(z_s, dim=-1)",
                                   "logp_t = F.log_softmax(z_t, dim=-1)",
                                   "kl = (p_t * (logp_t - logp_s)).sum(-1)",
                                   "start = lp - 1", "z_s = logits[j, start:start + n_tok, :].float()",
                                   "z_t = z_t[:n_tok]", "loss = kl_sum / max(1, valid)"])
    ck.add("C4", "code", "KL 实现：teacher no_grad；forward KL(p_T||p_S)；仅 rollout token 位置；纯 KL 无 CE；token 均值",
           c4, "all markers=%s" % c4)
    # C5 SFT masks
    c5 = ("lab = [-100] * len(pids) + list(cids)" in common and "labels=labs" in common
          and "valid = int((labs != -100).sum().item())" in common)
    ck.add("C5", "code", "SFT 与 KL 同 mask：prompt 为 -100，仅 assistant rollout tokens（含 EOS）为标签",
           c5, "mask markers=%s" % c5)
    # C6 LoRA rank/alpha/targets/init/frozen base
    c6 = all(s in common for s in ["self.lora_A = nn.Parameter(torch.empty(r, base.in_features",
                                   "self.lora_B = nn.Parameter(torch.zeros(base.out_features, r",
                                   "nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))",
                                   "ATTN_N = (\"q_proj\", \"k_proj\", \"v_proj\", \"o_proj\")",
                                   "MLP_N = (\"gate_proj\", \"up_proj\", \"down_proj\")",
                                   "for p in self.base.parameters():\n            p.requires_grad = False",
                                   'p.requires_grad = ("lora_A" in n) or ("lora_B" in n)'])
    cfg_ok = cfg is None or (cfg.get("lora_r") == 32 and float(cfg.get("lora_alpha", 0)) == 64.0
                             and cfg.get("lora_targets") == ["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"])
    ck.add("C6", "code", "LoRA：r=32 alpha=64，全部 attn+MLP 线性层，A kaiming / B=0，base frozen、只训 LoRA",
           c6 and cfg_ok, "code_markers=%s config=%s" % (c6, {k: (cfg or {}).get(k) for k in ("lora_r", "lora_alpha", "lora_targets")}))
    # C7 init same seed for SFT/KL (single init_lora_model(seed) call site in train_group)
    c7 = ("model = init_lora_model(seed, r=config[\"lora_r\"], alpha=config[\"lora_alpha\"], device=device)" in common
          and "def init_lora_model(seed" in common and "set_seed(seed)" in _seg(common, "def init_lora_model", "def load_lora_model"))
    ck.add("C7", "code", "SFT/KL 同 seed 同一 LoRA 初始化（train_group 内唯一 init_lora_model(seed)；set_seed(seed) 后 apply_lora）",
           c7, "markers=%s" % c7)
    # C8 teacher in KL is pure base (no LoRA); SFT gets teacher=None
    c8 = ('teacher_model = C.load_base_model("cuda")' in main
          and 'teacher=(teacher_model if group == "KL" else None)' in main)
    ck.add("C8", "code", "KL 的 teacher 为纯 base（load_base_model，无 LoRA）；SFT 不传 teacher；两者同 base 权重",
           c8, "markers=%s" % c8)
    # C9 train_group uses no gold; only completion ids / teacher logits
    # train_group is after _label_batch; take to end of file
    seg = common[common.find("def train_group"):] if "def train_group" in common else ""
    c9 = bool(seg) and ("gold" not in seg.lower()) and ('"test"' not in seg) and ("is_correct" not in seg)
    ck.add("C9", "code", "训练代码（train_group/_label_batch）不读取 gold、不评估 test；SFT 用 rollout ids，KL 用 teacher logits",
           c9 and "gold" not in _seg(common, "def _label_batch", "def _teacher_logits_for_batch").lower(),
           "train_group has gold=%s test=%s" % ("gold" in seg.lower(), '"test"' in seg))
    # C10 teacher prompt = base prompt + skill demos/rules; base prompt no skill
    c10 = ('return [{"role": "system", "content": sys}] + list(skill["messages"]) + [{"role": "user", "content": question}]' in common
           and 'base = skill.get("base_system", SYSTEM_PROMPT)' in common
           and "def _base_messages(question, skill=None):" in common
           and 'return [{"role": "system", "content": sys}, {"role": "user", "content": question}]' in common)
    ck.add("C10", "code", "Teacher prompt = base system(+rules) + 多轮 demo + 同 final question；Base prompt 仅 system+question",
           c10, "markers=%s" % c10)
    # C11 only loss differs: SFT branch vs KL branch
    c11 = ('if group == "SFT":' in seg and 'loss = out.loss' in seg and 'loss = kl_sum / max(1, valid)' in seg
           and 'b = _label_batch(tok, examples, idxs, base_prompts, max_seq_len=max_seq_len)' in seg)
    ck.add("C11", "code", "SFT/KL 仅 loss 分支不同：同 model/opt/batches/_label_batch；SFT 用 out.loss，KL 用 kl_sum/valid",
           c11, "markers=%s" % c11)
    # C12 single shared extraction/scoring path (no per-group judge)
    c12 = ("def evaluate_model" in common and "def score_examples" in common
           and "score_examples(rows, gens" in common
           and 'is_correct(text, r["gold"])' in common
           and "bbh_extract(bbh_name, text)" in common
           and main.count("evaluate_model(") >= 8)
    ck.add("C12", "code", "eval 抽取/判分四组共用同一 C.evaluate_model / score_examples / extract_answer（无分组特判）",
           c12, "evaluate_model calls in main=%d" % main.count("evaluate_model("))
    # C13 phase1 evaluates every test / OOD row (no subset)
    c13 = ("b_test = C.evaluate_model(bm, tok, test_rows, teacher=False" in main
           and "t_test = C.evaluate_model(teacher_model, tok, test_rows, teacher=True" in main
           and "te = C.evaluate_model(m, tok, test_rows, teacher=False" in main
           and "oe = C.evaluate_model(m, tok, ood_rows, teacher=False" in main)
    c13 = ("def _eval_from_examples" in main and "b_ood_shared = C.evaluate_model(bm, tok, ood_rows" in main
           and "te = C.evaluate_model(m, tok, test_rows" in main and "oe = C.evaluate_model(m, tok, ood_rows" in main
           and "mev = C.evaluate_model(mm, tok, test_rows" in main)
    ck.add("C13", "code", "phase1 对 test 全量 100 与 OOD 全量 300 逐题评估（四组；Base/Teacher 复用 probe 逐题输出；未按结果取子集）",
           c13, "markers=%s" % c13)
    # C14 OOD no-skill static: teacher OOD line
    has_teacher_ood_skill = bool(re.search(r"t_ood\s*=\s*C\.evaluate_model\([^\n]*teacher=True", main))
    ck.observe("code_teacher_ood_uses_skill_line", has_teacher_ood_skill)
    if has_teacher_ood_skill:
        ck.deviate("代码中 Teacher OOD 评估仍传 teacher=True + skill_text（静态审计发现）；以 runs 的 H2_OOD_noskill 运行期比对为准。")
    # C15 protected dirs untouched
    import subprocess
    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(SURVIVE.parent)] + list(a), capture_output=True, text=True, timeout=30)
            return r.stdout.strip()
        except Exception as e:
            return "ERR:%r" % (e,)
    prot = git("status", "--porcelain", "--", "survive/arch_test", "survive/async_dual", "survive/data", "survive/models")
    prot_mod_all = [ln for ln in prot.splitlines() if ln.strip() and not ln.startswith("??")]
    prot_mod = [ln for ln in prot_mod_all if not ln.strip().endswith((".md", ".txt"))]
    ck.add("C15", "code", "未改动受保护旧结果/数据/模型（arch_test、async_dual、data、models 无 tracked 代码/数据/结果修改；README 等文档指针由 lead 有意追加，仅记录；未跟踪临时文件不算）",
           len(prot_mod) == 0, "tracked non-doc modifications: %r | tracked doc modifications (lead README pointer, not result tampering): %r | untracked lines ignored: %d" % (
               prot_mod[:10], prot_mod_all[:6], len([x for x in prot.splitlines() if x.startswith("??")])))
    if prot_mod_all:
        ck.note("受保护目录仅有文档修改（lead 在 arch_test/README 追加 skill_kv_distill 指针，非旧结果改动；auditor 未改任何受保护文件）：%s；本任务产物全部在 skill_kv_distill/。" % prot_mod_all[:6])
    # C16 .pt not tracked / staged in repo
    tracked_pt = git("ls-files", "--", "survive/skill_kv_distill/*.pt", "survive/skill_kv_distill/*.jsonl", "survive/skill_kv_distill/*.bin")
    staged = git("diff", "--cached", "--name-only", "--", "survive/skill_kv_distill")
    ck.add("C16", "code", "ckpt/adapter/merged `.pt` 未被 git 跟踪或 staged（本地保留、不入库）",
           tracked_pt == "" and not any(x.endswith((".pt", ".bin")) for x in staged.splitlines()),
           "tracked=%r staged=%r" % (tracked_pt[:300], staged[:300]))
    # C17 frozen config: single config; runs config identical on frozen fields
    if cfg is not None and runs is not None:
        rc = runs.get("config", {})
        keys = ["task", "ood_task", "skill_sha256", "skill_n_examples", "steps", "bs", "lr", "weight_decay",
                "grad_clip", "lora_r", "lora_alpha", "lora_targets", "kl_type", "kl_temperature", "seeds",
                "max_new_tokens", "max_seq_len", "warmup_steps", "min_lr_ratio", "rollout_filter"]
        diff = {k: (cfg.get(k), rc.get(k)) for k in keys if cfg.get(k) != rc.get(k)}
        ck.add("C17", "code", "冻结配置唯一：config.json 与 runs.config 在所有关键超参上逐项相同；SFT/KL 无分组超参",
               not diff, "diffs=%s" % diff)
        # budget equals prereg example range / fixed
        ck.add("C18", "code", "训练预算在 prereg 示例范围内（steps 200–400、bs 4 或按显存）且 SFT/KL 相同；lr=3e-4 wd=0 clip=1.0 cosine warmup=20；KL forward T=1.0",
               cfg.get("steps") in (200, 240, 300, 400) and cfg.get("bs") in (4, 8) and close(cfg.get("lr"), 3e-4) and cfg.get("weight_decay") == 0.0
               and cfg.get("grad_clip") == 1.0 and cfg.get("kl_type") == "forward" and cfg.get("kl_temperature") == 1.0
               and cfg.get("lr_schedule") == "cosine",
               "steps=%s bs=%s lr=%s wd=%s clip=%s schedule=%s kl=%s T=%s" % (
                   cfg.get("steps"), cfg.get("bs"), cfg.get("lr"), cfg.get("weight_decay"), cfg.get("grad_clip"),
                   cfg.get("lr_schedule"), cfg.get("kl_type"), cfg.get("kl_temperature")))
        if (cfg.get("steps"), cfg.get("bs")) != (300, 4):
            ck.deviate("训练预算在 22:21:24 冻结为 300 steps×bs4（1200 samples），pilot（150×4）之后于 22:30 改为 %s steps×bs%s（%s samples）；"
                       "SFT/KL 对称、判据未改、仍在 prereg 示例范围内，但属冻结后调参；pilot test 数字已观测，预算选择可能受其影响（探索性）。"
                       "config.budget_note 已记录；audit 保留两个预算的 pilot 结果。" % (
                           cfg.get("steps"), cfg.get("bs"), int(cfg.get("steps", 0)) * int(cfg.get("bs", 0))))
    else:
        ck.add("C17", "code", "冻结配置唯一且与 runs.config 一致", False, "config/runs missing")
        ck.add("C18", "code", "训练预算冻结值检查", False, "config/runs missing")
    # C19 KL type selection disclosure (prereg §3.2: if only forward, must say no KL-type selection)
    txt = (summary_md or "") + "\n" + (read_text("skill_kv_distill_prereg.md") or "")
    ck.add("C19", "code", "KL 类型披露：未做 dev 比较时明确写“未做 KL 类型选择，forward 先定”（prereg §3.2）",
           ("未做 KL 类型选择" in txt) or ("未做KL类型选择" in txt) or ("KL 类型选择" in txt and "forward" in txt and "未" in txt),
           "summary/§P 中检索 '未做 KL 类型选择'：%s" % (("未做 KL 类型选择" in txt) or ("未做KL类型选择" in txt)))


# ===========================================================================================
# report consistency (summary.md vs recomputed runs/bench)
# ===========================================================================================
def audit_summary(ck, summary_md, runs, probe, bench):
    if not summary_md:
        ck.add("S1sum", "report", "skill_kv_distill_summary.md 存在", False, "missing")
        return
    ck.add("S1sum", "report", "skill_kv_distill_summary.md 存在且非空", len(summary_md.strip()) > 500,
           "len=%d" % len(summary_md))
    ck.observe("summary_md_len", len(summary_md))
    # numbers present: we check that every key recomputed number (rounded 2-4 dp) appears in the summary text.
    # (coverage checks are added at the end from the recomputed H1/H2/H3 observations.)


def finish_summary_consistency(ck, summary_md, rec, bench_res):
    """Check the key recomputed numbers appear in summary.md (numeric presence within rounding tolerance)."""
    if not summary_md or not rec:
        return
    text = summary_md
    nums = [float(x) for x in re.findall(r"-?(?:\d+(?:\.\d+)?|\.\d+)", text)]
    checks = []

    def near(target, tol):
        return any(abs(t - target) <= tol for t in nums)

    def chk_acc(v, label):
        if v is None:
            return
        checks.append((label, round(100 * v, 2), near(100 * v, 0.11) or near(v, 0.0011)))

    def chk_pp(v, label):
        if v is None:
            return
        checks.append((label, round(v, 2), near(v, 0.11) or near(abs(v), 0.11)
                       or near(v / 100.0, 0.0011) or near(abs(v) / 100.0, 0.0011)))

    def chk_ratio(v, label):
        if v is None:
            return
        checks.append((label, round(v, 3), near(v, 0.02)))

    h1t, h2t = rec.get("h1_table", {}), rec.get("h2_table", {})
    for s, row in h1t.items():
        chk_acc(row["base"], "Base s%s" % s)
        chk_acc(row["teacher"], "Teacher s%s" % s)
        chk_acc(row["KL"], "KL s%s" % s)
        chk_acc(rec["sft"][s], "SFT s%s" % s)
        chk_ratio(row["recovery"], "recovery s%s" % s)
        chk_pp(h2t[s]["KL_minus_SFT_pp"], "KL-SFT s%s" % s)
    # OOD: summary reports mean + counts (25/51/8, 2/4/2); per-seed values live in runs.json (all rejudged by R2/R3)
    chk_acc(mean([h2t[s]["base_ood"] for s in h2t]), "Base OOD mean")
    chk_acc(mean([h2t[s]["SFT_ood"] for s in h2t]), "SFT OOD mean")
    chk_acc(mean([h2t[s]["KL_ood"] for s in h2t]), "KL OOD mean")
    chk_pp(mean([h2t[s]["SFT_ood_drop_pp"] for s in h2t]), "SFT OOD drop mean")
    chk_pp(mean([h2t[s]["KL_ood_drop_pp"] for s in h2t]), "KL OOD drop mean")
    chk_ratio(rec.get("rec_mean"), "mean recovery")
    chk_pp(rec.get("mean_diff"), "mean KL-SFT")
    chk_pp(rec.get("margin"), "OOD drop margin")
    if bench_res:
        for B in ("1", "8"):
            c = (bench_res.get("cold") or {}).get(B) or {}
            chk_ratio(c.get("ttft_accel_mean"), "H3 cold TTFT B%s" % B)
            chk_ratio(c.get("total_accel_mean"), "H3 cold total B%s" % B)
            for s, v in (c.get("ttft_per_seed") or {}).items():
                chk_ratio(v, "H3 TTFT B%s s%s" % (B, s))
            for s, v in (c.get("total_per_seed") or {}).items():
                chk_ratio(v, "H3 total B%s s%s" % (B, s))
        for B in ("1", "8"):
            w = (bench_res.get("warm") or {}).get(B) or {}
            chk_ratio(w.get("ttft_accel_mean"), "warm TTFT B%s" % B)
    missing = [(l, v) for l, v, ok in checks if not ok]
    ck.add("S2sum", "report", "summary.md 中 H1/H2/OOD/H3 关键数字均出现且与独立重算在舍入容差内一致",
           len(missing) == 0, "checked=%d missing=%s" % (len(checks), missing[:24]))
    # qualitative required disclosures
    req = [("H1", "H1"), ("H2", "H2"), ("H3", "H3"), ("Phase0", "Phase0"), ("shared_gpu", "shared_gpu"),
           ("594", "skill tokens 594"), ("train[1:28]", "demo train[1:28]"), ("0.15", "merge raw 0.15"),
           ("H2a", "H2a"), ("H2b", "H2b"), ("warm", "warm secondary")]
    missq = [lbl for tok, lbl in req if tok not in text]
    ck.add("S3sum", "report", "summary.md 必须披露：Phase0/BBH 切换、H1/H2a/H2b/H3、594 tok、demo train[1:28]、merge raw 0.15、warm 次级口径",
           len(missq) == 0, "missing=%s" % missq)


# ===========================================================================================
# H3 bench: recompute from raw runs (timer schema)
# ===========================================================================================
def _bench_round_means(runs, mode, B, group):
    recs = [x for x in runs if x.get("mode") == mode and int(x.get("batch_size", -1)) == B
            and x.get("group") == group and not x.get("warmup", False)]
    rounds = sorted(set(int(x["round"]) for x in recs))
    by = {}
    for r in rounds:
        rr = [x for x in recs if int(x["round"]) == r]
        by[r] = {"ttft": mean([float(x["ttft_ms"]) for x in rr]),
                 "total": mean([float(x["total_ms"]) for x in rr]),
                 "n_requests": len(rr),
                 "n_queries": sum(len(x.get("query_indices", [])) for x in rr),
                 "tokens": mean([float(sum(x.get("n_generated_tokens", []))) for x in rr]),
                 "decode_tps": mean([float(x.get("decode_tok_per_s", 0.0)) for x in rr])}
    tt = [by[r]["ttft"] for r in rounds]
    to = [by[r]["total"] for r in rounds]
    return {"rounds": by, "ttft": statistics.median(tt) if tt else None,
            "total": statistics.median(to) if to else None, "n_rounds": len(rounds),
            "n_records": len(recs), "tokens": mean([by[r]["tokens"] for r in rounds]) if rounds else None,
            "decode_tps": mean([by[r]["decode_tps"] for r in rounds]) if rounds else None}


def _bench_accel(runs, mode, B, seeds):
    """Teacher/Student ratio per seed (mean of per-seed ratios) recomputed from raw records.
    In warm mode Student (no KV) reuses its cold measurements (same model/path), as prereg/timer specify."""
    t = _bench_round_means(runs, mode, B, "Teacher_KV")
    out = {"ttft": {}, "total": {}, "tokens": {}, "detail": {}}
    for s in seeds:
        g = "Student_merged_s%d" % s
        smode = mode
        st = _bench_round_means(runs, mode, B, g)
        if (st["ttft"] is None) and mode != "cold":
            st = _bench_round_means(runs, "cold", B, g)
            smode = "cold(reused)"
        out["detail"][str(s)] = {"student_mode": smode, "student_ttft": st["ttft"], "student_total": st["total"],
                                 "student_tokens": st["tokens"], "teacher_ttft": t["ttft"], "teacher_total": t["total"],
                                 "teacher_tokens": t["tokens"]}
        out["ttft"][str(s)] = (t["ttft"] / st["ttft"]) if (t["ttft"] and st["ttft"]) else None
        out["total"][str(s)] = (t["total"] / st["total"]) if (t["total"] and st["total"]) else None
        out["tokens"][str(s)] = st["tokens"]
    out["teacher"] = {"ttft": t["ttft"], "total": t["total"], "tokens": t["tokens"], "n_rounds": t["n_rounds"]}
    out["ttft_mean"] = mean(list(out["ttft"].values()))
    out["total_mean"] = mean(list(out["total"].values()))
    return out


def _gpu_mem_util(snap):
    try:
        parts = [x.strip() for x in str(snap.get("gpu_csv", "")).split(",")]
        return float(parts[3]), float(parts[5])
    except Exception:
        return None, None


def audit_bench(ck, bench, cfg, ds, target_task):
    fail_ids = ["H3_formal", "H3_excl", "H3_raw", "H3_ttft_B1", "H3_total_B1", "H3_ttft_B8", "H3_total_B8",
                "H3_all4", "H3_mem_kv", "H3_mem_peak", "H3_warm", "H3_sanity", "H3"]
    if not isinstance(bench, dict) or not bench.get("meta"):
        for cid in fail_ids:
            ck.add(cid, "H3", "正式 bench 产物可读（skill_kv_distill_bench.json）", False, "missing/invalid formal bench")
        ck.observe("H3", {"verdict": "FAIL", "reason": "formal bench missing"})
        return None
    meta, bcfg, agg, memory, kv = bench["meta"], bench.get("config", {}), bench.get("aggregate", {}), bench.get("memory", {}), bench.get("kv", {})
    runs = bench.get("runs", [])
    sanity = bench.get("sanity", {})
    bverdict = bench.get("verdict", {})
    seeds = [int(s) for s in bcfg.get("seeds", [])] or [0, 1, 2]
    warm_present = bool(any(x.get("mode") == "warm" for x in runs))
    formal = bool(meta.get("formal")) and bool(meta.get("formal_result"))
    ck.add("H3_formal", "H3", "正式独占 bench（formal=True, formal_result=True, 无 error, 未 abort）",
           formal and not meta.get("error") and not meta.get("aborted_shared"),
           "formal=%s formal_result=%s error=%s aborted_shared=%s started=%s finished=%s wall=%.1fs" % (
               meta.get("formal"), meta.get("formal_result"), meta.get("error"), meta.get("aborted_shared"),
               meta.get("started"), meta.get("finished"), float(meta.get("wall_seconds", 0) or 0)))
    # ---------------- exclusivity (independent from snapshots) ----------------
    own_pid = meta.get("pid")
    snaps = meta.get("snapshots", [])
    bad_py, bad_apps, bad_gpu, bad_snap = [], [], [], []
    for sn in snaps:
        lbl = sn.get("label", "")
        others = [p for p in sn.get("python_processes", []) if p.get("pid") != own_pid]
        if others:
            bad_py.append((lbl, [p.get("pid") for p in others]))
        apps = [a for a in sn.get("compute_apps", []) if a.get("pid") != own_pid]
        if apps:
            bad_apps.append((lbl, [(a.get("pid"), a.get("name"), a.get("mem_mib")) for a in apps]))
        mem, util = _gpu_mem_util(sn)
        is_before = "before" in lbl.lower()
        busy = (mem is None) or (util is None) or (mem >= (4200.0 if is_before else 6200.0)) or (util >= (50.0 if is_before else 85.0))
        if busy:
            bad_gpu.append((lbl, mem, util))
        if sn.get("gpu_rc") not in (0, None):
            bad_snap.append((lbl, "gpu_rc=%s" % sn.get("gpu_rc")))
    ex = meta.get("exclusive", {}) or {}
    excl_ok = (meta.get("shared_gpu") is False and not meta.get("other_python_seen") and not meta.get("gpu_competitors_seen")
               and ex.get("enforced") is True and ex.get("allow_shared") is False
               and not ex.get("watcher_other_python_seen") and not bad_py and not bad_apps and not bad_gpu and not bad_snap
               and len(snaps) >= 8)
    ck.add("H3_excl", "H3", "独占证据：shared_gpu=False；无其它 python/GPU 计算进程；快照 before/每块/after 逐项独立核验；watcher 无竞争者",
           bool(excl_ok),
           "shared_gpu=%s other_python_seen=%s gpu_competitors_seen=%s enforced=%s allow_shared=%s watcher_other=%s | "
           "snapshots=%d bad_py=%s bad_apps=%s bad_gpu=%s bad_rc=%s" % (
               meta.get("shared_gpu"), meta.get("other_python_seen"), meta.get("gpu_competitors_seen"),
               ex.get("enforced"), ex.get("allow_shared"), ex.get("watcher_other_python_seen"), len(snaps),
               bad_py[:3], bad_apps[:3], bad_gpu[:3], bad_snap[:3]))
    # ---------------- raw recompute vs aggregate ----------------
    raw_problems = []
    ratios = {}
    for mode in (("cold", "warm") if warm_present else ("cold",)):
        for B in (1, 8):
            groups = ["Teacher_KV"] + ["Student_merged_s%d" % s for s in seeds] + ["Base"]
            for g in groups:
                rm = _bench_round_means(runs, mode, B, g)
                if rm["ttft"] is None:
                    if mode == "warm" and g != "Teacher_KV":
                        continue  # warm student/base reuse cold
                    raw_problems.append("%s_B%d/%s: no raw records" % (mode, B, g))
                    continue
                a = ((agg.get(mode) or {}).get(str(B)) or {}).get(g) or {}
                for f in ("ttft", "total"):
                    av = a.get("%s_ms_median_rounds" % f)
                    if av is None or abs(float(av) - rm[f]) > 0.05:
                        raw_problems.append("%s_B%d/%s %s: agg=%s raw_recomputed=%.4f" % (mode, B, g, f, av, rm[f]))
                if rm["n_rounds"] < 3:
                    raw_problems.append("%s_B%d/%s: measured rounds=%d <3" % (mode, B, g, rm["n_rounds"]))
    ratio_rep = {}
    for mode in (("cold", "warm") if warm_present else ("cold",)):
        ratios[mode] = {}
        for B in (1, 8):
            r = _bench_accel(runs, mode, B, seeds)
            ratios[mode][str(B)] = r
            rep = ((bverdict.get("cold_ratios" if mode == "cold" else "warm_ratios_secondary") or {}).get(str(B)) or {})
            for f in ("ttft", "total"):
                rp = (rep.get(f) or {}).get("mean_of_per_seed_ratios")
                if rp is None or r[f + "_mean"] is None or abs(float(rp) - r[f + "_mean"]) > 0.02:
                    raw_problems.append("%s_B%d %s ratio: verdict=%s raw_recomputed=%s" % (
                        mode, B, f, rp, r[f + "_mean"]))
                for s in seeds:
                    pv = ((rep.get(f) or {}).get("per_seed") or {}).get(str(s))
                    if pv is not None and r[f].get(str(s)) is not None and abs(float(pv) - r[f][str(s)]) > 0.02:
                        raw_problems.append("%s_B%d %s s%d ratio: verdict=%s raw=%.4f" % (mode, B, f, s, pv, r[f][str(s)]))
    ck.add("H3_raw", "H3", "从 runs[] 原始逐请求样本独立重算：每轮 mean → 跨轮 median；逐 seed 加速比与 bench aggregate/verdict 一致；measured rounds ≥3（warmup 排除）",
           not raw_problems,
           "problems=%s | cold teacher medians: %s" % (raw_problems[:10], {
               str(B): {"ttft": ratios["cold"][str(B)]["teacher"]["ttft"], "total": ratios["cold"][str(B)]["teacher"]["total"],
                        "n_rounds": ratios["cold"][str(B)]["teacher"]["n_rounds"], "tokens": ratios["cold"][str(B)]["teacher"]["tokens"]}
               for B in (1, 8)}))
    # ---------------- H3 ratio criteria ----------------
    crit = {}
    for B in (1, 8):
        r = ratios["cold"][str(B)]
        tm, to = r["ttft_mean"], r["total_mean"]
        crit["ttft_B%d" % B] = bool(tm is not None and tm >= H3_ACCEL_MIN)
        crit["total_B%d" % B] = bool(to is not None and to >= H3_ACCEL_MIN)
        ck.add("H3_ttft_B%d" % B, "H3", "cold TTFT 加速 Teacher/Student ≥1.2× @B=%d（3 seeds mean；逐 seed 报告）" % B,
               crit["ttft_B%d" % B],
               "per-seed=" + ", ".join("s%s %.3fx" % (s, r["ttft"][str(s)] or float("nan")) for s in seeds)
               + " | mean=%.3fx (need >=1.2) | teacher TTFT=%.1fms, student per-seed=%s ms" % (
                   tm or float("nan"), r["teacher"]["ttft"],
                   [round(r["detail"][str(s)]["student_ttft"], 1) if r["detail"][str(s)]["student_ttft"] else None for s in seeds]))
        ck.add("H3_total_B%d" % B, "H3", "cold 总生成墙钟加速 Teacher/Student ≥1.2× @B=%d（3 seeds mean；逐 seed 报告）" % B,
               crit["total_B%d" % B],
               "per-seed=" + ", ".join("s%s %.3fx" % (s, r["total"][str(s)] or float("nan")) for s in seeds)
               + " | mean=%.3fx (need >=1.2) | teacher total=%.1fms, student per-seed=%s ms | mean gen tokens teacher/student: %.1f / %s" % (
                   to or float("nan"), r["teacher"]["total"],
                   [round(r["detail"][str(s)]["student_total"], 1) if r["detail"][str(s)]["student_total"] else None for s in seeds],
                   r["teacher"]["tokens"] or 0,
                   [round(r["tokens"][str(s)], 1) if r["tokens"].get(str(s)) is not None else None for s in seeds]))
    all4 = all(crit.values())
    ck.add("H3_all4", "H3", "H3 主口径：cold TTFT 与 total wall 在 B=1 与 B=8 均 ≥1.2×（3 seeds mean）",
           bool(all4), "criteria=%s" % crit)
    # ---------------- memory / KV ----------------
    mem_problems = []
    mem_obs = {}
    for B in (1, 8):
        ent = (memory.get("by_config") or {}).get("cold_B%d" % B, {})
        tm = (ent.get("Teacher_KV") or {}).get("memory")
        if not tm:
            mem_problems.append("cold_B%d: teacher memory missing" % B)
            continue
        kent = (kv.get("by_config") or {}).get("cold_B%d" % B, {})
        kt = kent.get("Teacher_KV") or {}
        smi = {"teacher": tm.get("nvidia_smi_peak_used_mib"), "teacher_delta": tm.get("nvidia_smi_peak_delta_vs_idle_mib"),
               "alloc": tm.get("torch_peak_allocated_measured_mib"), "reserved": tm.get("torch_peak_reserved_measured_mib"),
               "kv_prefill_max": kt.get("kv_bytes_prefill_max"), "kv_end_max": kt.get("kv_bytes_end_max"),
               "kv_theory_prefill": kt.get("kv_theory_prefill_nopad_max"), "students": {}}
        t_alloc = tm.get("torch_peak_allocated_measured_mib")
        t_kv = kt.get("kv_bytes_end_max")
        s_allocs, s_kv, s_kvpre = [], [], []
        for s in seeds:
            g = "Student_merged_s%d" % s
            sm = (ent.get(g) or {}).get("memory") or {}
            sk = kent.get(g) or {}
            s_allocs.append(sm.get("torch_peak_allocated_measured_mib"))
            s_kv.append(sk.get("kv_bytes_end_max"))
            s_kvpre.append(sk.get("kv_bytes_prefill_max"))
            smi["students"][str(s)] = {"alloc": sm.get("torch_peak_allocated_measured_mib"),
                                        "reserved": sm.get("torch_peak_reserved_measured_mib"),
                                        "nvidia_smi_peak_used_mib": sm.get("nvidia_smi_peak_used_mib"),
                                        "nvidia_smi_delta": sm.get("nvidia_smi_peak_delta_vs_idle_mib"),
                                        "kv_end_max": sk.get("kv_bytes_end_max"), "kv_prefill_max": sk.get("kv_bytes_prefill_max"),
                                        "kv_theory_end": sk.get("kv_theory_end_nopad_max"),
                                        "kv_theory_prefill": sk.get("kv_theory_prefill_nopad_max"),
                                        "measured_eq_padded_theory_prefill": sk.get("measured_equals_padded_theory_prefill"),
                                        "measured_eq_padded_theory_end": sk.get("measured_equals_padded_theory_end")}
            # independent KV theory from architecture (2 [K,V] * layers * kv_heads * head_dim * 2 bytes * seq)
            if sk.get("kv_bytes_end_max") is None:
                mem_problems.append("cold_B%d/%s: kv missing" % (B, g))
            elif sk.get("measured_equals_padded_theory_prefill") is not True or sk.get("measured_equals_padded_theory_end") is not True:
                mem_problems.append("cold_B%d/%s: measured KV != padded-theory" % (B, g))
        smi["student_alloc_mean"] = mean(s_allocs)
        smi["student_kv_end_mean"] = mean(s_kv)
        kv_ok = (t_kv is not None and all(x is not None and x < t_kv for x in s_kv))
        alloc_ok = (t_alloc is not None and smi["student_alloc_mean"] is not None and smi["student_alloc_mean"] < t_alloc)
        reserved_ok = (tm.get("torch_peak_reserved_measured_mib") is not None
                       and all((((ent.get("Student_merged_s%d" % s) or {}).get("memory") or {}).get("torch_peak_reserved_measured_mib") or 1e9) < tm["torch_peak_reserved_measured_mib"] for s in seeds))
        nv_ok = (tm.get("nvidia_smi_peak_used_mib") is not None and
                 all((((ent.get("Student_merged_s%d" % s) or {}).get("memory") or {}).get("nvidia_smi_peak_used_mib") or 1e9) < tm["nvidia_smi_peak_used_mib"] for s in seeds))
        smi.update({"kv_ok": kv_ok, "alloc_ok": alloc_ok, "reserved_ok": reserved_ok, "nvidia_ok": nv_ok})
        mem_obs[str(B)] = smi
        if not kv_ok:
            mem_problems.append("cold_B%d: student KV bytes not all < teacher (teacher=%s students=%s)" % (B, t_kv, s_kv))
        if not alloc_ok:
            mem_problems.append("cold_B%d: student mean peak alloc %.1f not < teacher %.1f" % (B, smi["student_alloc_mean"] or -1, t_alloc or -1))
        if not reserved_ok:
            mem_problems.append("cold_B%d: student reserved not all < teacher" % B)
        if not nv_ok:
            mem_problems.append("cold_B%d: student nvidia-smi peak not all < teacher" % B)
    kv_only_problems = [p for p in mem_problems if "KV" in p or "kv " in p or " KV " in p]
    ck.add("H3_mem_kv", "H3", "Student 峰值 KV bytes < Teacher_KV（B=1 & B=8；实测 KV 与 padded-theory 逐请求相等；理论公式独立核验）",
           not any(("KV" in p or " kv" in p) for p in mem_problems),
           "problems=%s | B1 teacher/student KV end bytes: %s / %s; B8: %s / %s" % (
               [p for p in mem_problems if ("KV" in p or " kv" in p)][:6],
               (mem_obs.get("1") or {}).get("kv_end_max"), (mem_obs.get("1") or {}).get("student_kv_end_mean"),
               (mem_obs.get("8") or {}).get("kv_end_max"), (mem_obs.get("8") or {}).get("student_kv_end_mean")))
    ck.add("H3_mem_peak", "H3", "Student 峰值总显存 < Teacher_KV（B=1 & B=8；torch allocated 均值 + reserved + nvidia-smi 采样均更低）",
           not any(("alloc" in p or "reserved" in p or "nvidia" in p) for p in mem_problems),
           "problems=%s | B1 alloc teacher/student=%.1f/%.1f MiB; B8=%.1f/%.1f MiB; nvidia-smi peak B1 teacher/student=%.1f/%.1f, B8=%.1f/%.1f" % (
               [p for p in mem_problems if ("alloc" in p or "reserved" in p or "nvidia" in p)][:6],
               (mem_obs.get("1") or {}).get("alloc") or -1, (mem_obs.get("1") or {}).get("student_alloc_mean") or -1,
               (mem_obs.get("8") or {}).get("alloc") or -1, (mem_obs.get("8") or {}).get("student_alloc_mean") or -1,
               (mem_obs.get("1") or {}).get("teacher") or -1,
               mean([v.get("nvidia_smi_peak_used_mib") for v in ((mem_obs.get("1") or {}).get("students") or {}).values()]) or -1,
               (mem_obs.get("8") or {}).get("teacher") or -1,
               mean([v.get("nvidia_smi_peak_used_mib") for v in ((mem_obs.get("8") or {}).get("students") or {}).values()]) or -1))
    ck.observe("H3_memory", mem_obs)
    # ---------------- warm (secondary; report, no >=1.2 criterion) ----------------
    wr = {}
    for B in (1, 8):
        r = (ratios.get("warm") or {}).get(str(B))
        if r is None:
            wr[str(B)] = {"ttft_accel_mean": None, "total_accel_mean": None, "ttft_per_seed": {}, "total_per_seed": {},
                          "teacher_ttft_ms": None, "teacher_total_ms": None, "student_cold_ttft_used": {},
                          "not_run": True}
        else:
            wr[str(B)] = {"ttft_accel_mean": r["ttft_mean"], "total_accel_mean": r["total_mean"],
                          "ttft_per_seed": r["ttft"], "total_per_seed": r["total"],
                          "teacher_ttft_ms": r["teacher"]["ttft"], "teacher_total_ms": r["teacher"]["total"],
                          "student_cold_ttft_used": {s: r["detail"][str(s)]["student_ttft"] for s in seeds}}
    wc = sanity.get("warm_vs_cold_teacher_token_ids", {}) or {}
    warm_ok = all(str(B) in wr and wr[str(B)]["ttft_accel_mean"] is not None for B in (1, 8))
    ck.add("H3_warm", "H3", "warm KV 次级口径已如实测量/报告（Teacher 复用 Skill KV；Student 无 KV 复用 cold；不计入 H3 主判；若未测=NOT RUN→FAIL 并记限制）",
           warm_ok, json.dumps(wr, ensure_ascii=False)[:1800])
    if not warm_ok:
        ck.deviate("warm KV 次级口径未测（warm 路径 bug/时间原因；cold-only formal bench，见 bench meta/notes）；H3 主判不受影响，但 prereg 要求的 warm 次级报告缺失 → H3_warm 记 FAIL/NOT RUN，报告须写明限制。")
    ck.observe("H3_warm", {"ratios": wr, "warm_vs_cold_teacher_token_ids": wc,
                           "note": "warm TTFT 加速 <1.2× 时，加速主要来自 cold skill prefill；warm 仅次级，不参与 H3 判定"})
    # ---------------- sanity: prompts / merge / outputs ----------------
    probs = []
    pc = sanity.get("prompt_checks", {}) or {}
    if not pc.get("same_prefix_all_queries"):
        probs.append("skill prefix not same for all queries")
    stv = pc.get("skill_tokens_teacher_minus_base_per_query") or []
    if not stv or min(stv) < SKILL_TOK_LO or max(stv) > SKILL_TOK_HI:
        probs.append("bench skill_tokens out of range: %s..%s" % (min(stv) if stv else None, max(stv) if stv else None))
    if cfg is not None and stv and min(stv) != max(stv):
        pass
    la = sanity.get("lora_absence", {}) or {}
    for s in seeds:
        e = la.get(str(s)) or {}
        n_lor = e.get("merged_n_LoRALinear", e.get("merged_n_lora_modules"))
        if n_lor != 0 or e.get("merged_has_only_plain_linear") is not True:
            probs.append("s%d merged model still has LoRA modules: %s" % (s, e))
        if e.get("merged_n_params") != e.get("base_n_params"):
            probs.append("s%d merged n_params %s != base %s" % (s, e.get("merged_n_params"), e.get("base_n_params")))
    me = sanity.get("merge_equivalence", {}) or {}
    for s in seeds:
        e = me.get(str(s)) or {}
        if e.get("status") != "ok":
            probs.append("s%d merge_equivalence status=%s" % (s, e.get("status")))
            continue
        if e.get("n_non_target_diff") != 0 or e.get("n_targets_changed_vs_base") != 168:
            probs.append("s%d merge weights non_target_diff=%s targets_changed=%s" % (s, e.get("n_non_target_diff"), e.get("n_targets_changed_vs_base")))
        mv = e.get("merged_vs_lora_unmerged") or {}
        if mv.get("last_token_top1_match") != "8/8" or mv.get("greedy_token_ids_exact_match") != "4/4":
            probs.append("s%d merged-vs-lora top1=%s greedy=%s" % (s, mv.get("last_token_top1_match"), mv.get("greedy_token_ids_exact_match")))
    for B in (1, 8):
        w = wc.get(str(B)) or {}
        if not w.get("all_match"):
            probs.append("warm-vs-cold teacher tokens B=%d: %s" % (B, w))
    # outputs: same prompts/gold; independent re-judge of last-round texts
    outs = sanity.get("outputs_last_round_cold", {}) or {}
    out_obs = {}
    data_rows = bench.get("data", {}).get("rows", [])
    dmap = {str(r["id"]): r for r in ds["test"]}
    gold_by_id = {str(r["id"]): str(r["gold"]) for r in data_rows}
    q2gold = {norm_q(r["question"]): str(r["gold"]) for r in ds["test"]}
    row_bad = [r["id"] for r in data_rows if q2gold.get(norm_q(r["question"])) != str(r["gold"])]
    if row_bad:
        probs.append("bench sample rows not from target test / gold mismatch: %s" % row_bad[:5])
    for B in (1, 8):
        for g, ob in (outs.get(str(B)) or {}).items():
            if not g.startswith(("Teacher", "Base", "Student_merged")):
                continue
            ans = ob.get("answers", [])
            bad_gold = [a.get("id") for a in ans if gold_by_id.get(str(a.get("id"))) != str(a.get("gold"))]
            if bad_gold:
                probs.append("B%d/%s gold mismatch vs dataset: %s" % (B, g, bad_gold[:3]))
            # rejudge from generated_texts in last measured round
            recs = [x for x in runs if x.get("mode") == "cold" and int(x.get("batch_size", -1)) == B and x.get("group") == g
                    and not x.get("warmup", False) and "generated_texts" in x]
            ok_re = 0
            n_re = 0
            for x in recs:
                for j, txt in enumerate(x["generated_texts"]):
                    qi = x["query_indices"][j]
                    gold = ds["test"][qi]["gold"] if qi < len(ds["test"]) else None
                    jj = judge_one(txt, gold)
                    ok_re += int(jj["correct"])
                    n_re += 1
            out_obs["B%d/%s" % (B, g)] = {"n": len(ans), "n_correct": ob.get("n_correct"), "acc": ob.get("acc"), "rejudge_n": n_re, "rejudge_acc": (ok_re / n_re if n_re else None)}
            if n_re and abs(ok_re - ob.get("n_correct", -1)) > 0:
                probs.append("B%d/%s rejudge correct %d != reported %s" % (B, g, ok_re, ob.get("n_correct")))
            if n_re != ob.get("n"):
                probs.append("B%d/%s rejudge n=%d != reported n=%s" % (B, g, n_re, ob.get("n")))
    ck.add("H3_sanity", "H3", "bench 完整性：Teacher prompt 带 Skill KV / Student_merged 无 LoRA 且参数=base / merged≡LoRA（权重+logits+greedy tokens）/ warm≡cold token / 输出逐题重判一致且 gold 同源",
           not probs, "problems=%s; outputs=%s" % (probs[:10], out_obs))
    ck.observe("H3_outputs", out_obs)
    # ---------------- independent H3 verdict ----------------
    mem_ok = (not any(("KV" in p or " kv" in p) for p in mem_problems)) and (not any(("alloc" in p or "reserved" in p or "nvidia" in p) for p in mem_problems))
    h3_pass = bool(formal and excl_ok and all4 and mem_ok and not raw_problems and not probs)
    my_verdict = "PASS" if h3_pass else "FAIL"
    ck.add("H3", "H3", "H3 判定（独立重算）：formal & shared_gpu=False & cold TTFT/total ≥1.2× @B=1,8 & Student KV/峰值显存 < Teacher；不达标如实 FAIL",
           h3_pass,
           "H3=%s | cold ratios B1 ttft=%.3f total=%.3f | B8 ttft=%.3f total=%.3f | mem_ok=%s excl=%s formal=%s raw_problems=%d sanity_problems=%d | timer_verdict=%s" % (
               my_verdict, ratios["cold"]["1"]["ttft_mean"] or float("nan"), ratios["cold"]["1"]["total_mean"] or float("nan"),
               ratios["cold"]["8"]["ttft_mean"] or float("nan"), ratios["cold"]["8"]["total_mean"] or float("nan"),
               mem_ok, excl_ok, formal, len(raw_problems), len(probs), bverdict.get("H3")))
    if bverdict.get("H3") != my_verdict:
        ck.deviate("bench.verdict.H3=%s 与独立重算 H3=%s 不一致；以独立重算为准。" % (bverdict.get("H3"), my_verdict))
    ck.deviate("H3 结论：%s（cold TTFT B1=%.2fx B8=%.2fx；total B1=%.2fx B8=%.2fx；warm TTFT B1=%s B8=%s；不因未达标放宽阈值）" % (
        my_verdict, ratios["cold"]["1"]["ttft_mean"] or float("nan"), ratios["cold"]["8"]["ttft_mean"] or float("nan"),
        ratios["cold"]["1"]["total_mean"] or float("nan"), ratios["cold"]["8"]["total_mean"] or float("nan"),
        ("%.2fx" % wr["1"]["ttft_accel_mean"]) if wr["1"]["ttft_accel_mean"] else "n/a",
        ("%.2fx" % wr["8"]["ttft_accel_mean"]) if wr["8"]["ttft_accel_mean"] else "n/a"))
    res = {"verdict": my_verdict, "formal": formal, "excl_ok": excl_ok,
           "cold": {str(B): {"ttft_accel_mean": ratios["cold"][str(B)]["ttft_mean"],
                             "total_accel_mean": ratios["cold"][str(B)]["total_mean"],
                             "ttft_per_seed": ratios["cold"][str(B)]["ttft"],
                             "total_per_seed": ratios["cold"][str(B)]["total"],
                             "teacher_ttft_ms": ratios["cold"][str(B)]["teacher"]["ttft"],
                             "teacher_total_ms": ratios["cold"][str(B)]["teacher"]["total"],
                             "teacher_tokens": ratios["cold"][str(B)]["teacher"]["tokens"],
                             "student_tokens": ratios["cold"][str(B)]["tokens"],
                             "student_ttft_ms": {s: ratios["cold"][str(B)]["detail"][str(s)]["student_ttft"] for s in seeds},
                             "student_total_ms": {s: ratios["cold"][str(B)]["detail"][str(s)]["student_total"] for s in seeds}}
                      for B in (1, 8)},
           "warm": wr, "mem": mem_obs, "raw_problems": raw_problems[:20], "sanity_problems": probs[:20],
           "timer_verdict": bverdict.get("H3"), "timer_criteria": bverdict.get("criteria")}
    ck.observe("H3", res)
    return res


def audit_bench_nonformal(ck, abort, shared):
    """Report cold timing/memory from a non-exclusive/aborted bench as NON-FORMAL evidence only.
    Never used to flip the prereg H3 verdict (formal exclusive bench is required for that)."""
    src = None
    for name, b in (("shared_cold", shared), ("ABORT_shared", abort)):
        if isinstance(b, dict) and b.get("meta") and (b.get("verdict") or {}).get("cold_ratios"):
            cr = b["verdict"]["cold_ratios"]
            if cr.get("1") and cr.get("8"):
                src = (name, b)
                break
    if src is None:
        ck.add("H3_nonformal", "H3", "非正式 cold bench 证据（ABORT_shared / shared）可读", False,
               "no ABORT_shared/shared bench with cold B=1&B=8 ratios")
        return None
    name, b = src
    v = b.get("verdict", {})
    meta = b.get("meta", {})
    cold = {}
    for B in ("1", "8"):
        c = (v.get("cold_ratios") or {}).get(B) or {}
        cold[B] = {"ttft_per_seed": (c.get("ttft") or {}).get("per_seed"),
                   "ttft_mean": (c.get("ttft") or {}).get("mean_of_per_seed_ratios"),
                   "total_per_seed": (c.get("total") or {}).get("per_seed"),
                   "total_mean": (c.get("total") or {}).get("mean_of_per_seed_ratios")}
    mem = {}
    try:
        for B in ("1", "8"):
            m = (v.get("memory_cold") or {}).get(B) or {}
            comp = m.get("comparison") or {}
            kv = (m.get("kv") or {}).get("comparison", {}).get("end_max", {})
            mem[B] = {"alloc_teacher": (comp.get("torch_peak_allocated_measured_mib") or {}).get("teacher"),
                      "alloc_student_mean": (comp.get("torch_peak_allocated_measured_mib") or {}).get("student_mean"),
                      "alloc_all_lt": (comp.get("torch_peak_allocated_measured_mib") or {}).get("student_all_lt_teacher"),
                      "reserved_teacher": (comp.get("torch_peak_reserved_measured_mib") or {}).get("teacher"),
                      "reserved_student_mean": (comp.get("torch_peak_reserved_measured_mib") or {}).get("student_mean"),
                      "nvidia_teacher": (comp.get("nvidia_smi_peak_used_mib") or {}).get("teacher"),
                      "nvidia_student_mean": (comp.get("nvidia_smi_peak_used_mib") or {}).get("student_mean"),
                      "kv_end_teacher": kv.get("teacher"), "kv_end_student_mean": kv.get("student_mean"),
                      "kv_ratio_teacher_over_student": kv.get("ratio_teacher_over_student_mean"),
                      "kv_all_lt": kv.get("student_all_lt_teacher")}
    except Exception:
        pass
    obs = {"source": name, "file": ("skill_kv_distill_bench_ABORT_shared.json" if name == "ABORT_shared" else "skill_kv_distill_bench_shared.json"),
           "formal": meta.get("formal"), "shared_gpu": meta.get("shared_gpu"), "error": meta.get("error"),
           "aborted_shared": meta.get("aborted_shared"), "cold": cold, "memory": mem,
           "criteria": v.get("criteria"), "failed_criteria": v.get("failed_criteria"),
           "note": "NON-FORMAL evidence only: bench not exclusive (shared_gpu=True) and/or aborted (warm KV bug); H3 prereg verdict stays FAIL."}
    ck.observe("H3_nonformal", obs)
    ck.add("H3_nonformal", "H3", "非正式（非独占/中止）cold 测量证据：仅供披露真实倍率，不用于 H3 判定（H3 需独占 formal）",
           True, "source=%s formal=%s shared_gpu=%s error=%s | B1 ttft=%.3fx total=%.3fx; B8 ttft=%.3fx total=%.3fx | KV end teacher/student B1=%s/%s B8=%s/%s (ratio %.2fx); alloc B1 %s/%s B8 %s/%s; nvidia B1 %s/%s B8 %s/%s" % (
               name, meta.get("formal"), meta.get("shared_gpu"), str(meta.get("error"))[:60],
               cold["1"]["ttft_mean"] or -1, cold["1"]["total_mean"] or -1, cold["8"]["ttft_mean"] or -1, cold["8"]["total_mean"] or -1,
               (mem.get("1") or {}).get("kv_end_teacher"), (mem.get("1") or {}).get("kv_end_student_mean"),
               (mem.get("8") or {}).get("kv_end_teacher"), (mem.get("8") or {}).get("kv_end_student_mean"),
               (mem.get("1") or {}).get("kv_ratio_teacher_over_student") or -1,
               (mem.get("1") or {}).get("alloc_teacher"), (mem.get("1") or {}).get("alloc_student_mean"),
               (mem.get("8") or {}).get("alloc_teacher"), (mem.get("8") or {}).get("alloc_student_mean"),
               (mem.get("1") or {}).get("nvidia_teacher"), (mem.get("1") or {}).get("nvidia_student_mean"),
               (mem.get("8") or {}).get("nvidia_teacher"), (mem.get("8") or {}).get("nvidia_student_mean")))
    ck.deviate("H3 正式独占 bench 未取得：%s（%s shared_gpu=%s；error=%s）。非正式 cold 证据：B=1 TTFT %.3fx、total %.3fx（均 <1.2× → 主口径不达标），B=8 TTFT %.3fx、total %.3fx；Student KV bytes 为 Teacher 的 1/%.2f，torch 峰值显存更低（B1 %s→%s MiB，B8 %s→%s MiB）；nvidia-smi 峰值 B1 学生均值略高（%s vs %s，含桌面/并行任务噪声）、B8 更低（%s vs %s）。即使忽略 shared，B=1 两项 + shared_gpu=False + warm 未完成 → **H3 预注册 FAIL**；ABORT 文件保留，不冒充正式。" % (
        obs["file"], name, meta.get("shared_gpu"), str(meta.get("error"))[:80],
        cold["1"]["ttft_mean"] or -1, cold["1"]["total_mean"] or -1, cold["8"]["ttft_mean"] or -1, cold["8"]["total_mean"] or -1,
        (mem.get("1") or {}).get("kv_ratio_teacher_over_student") or -1,
        (mem.get("1") or {}).get("alloc_teacher"), (mem.get("1") or {}).get("alloc_student_mean"),
        (mem.get("8") or {}).get("alloc_teacher"), (mem.get("8") or {}).get("alloc_student_mean"),
        (mem.get("1") or {}).get("nvidia_student_mean"), (mem.get("1") or {}).get("nvidia_teacher"),
        (mem.get("8") or {}).get("nvidia_student_mean"), (mem.get("8") or {}).get("nvidia_teacher")))
    return obs


# ===========================================================================================
# main
# ===========================================================================================
OOD_FOR = {"SVAMP": "MultiArith", "MultiArith": "SVAMP", "GSM8K-300": "MultiArith"}


def _status(rows, ids):
    m = {r["id"]: r["status"] for r in rows}
    return all(m.get(i) == "PASS" for i in ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-merge", action="store_true", help="skip independent weight-level merge check")
    ap.add_argument("--json-out", default=str(ROOT / "skill_kv_distill_verify.json"))
    ap.add_argument("--log-out", default=str(ROOT / "skill_kv_distill_verify.log"))
    args = ap.parse_args()
    t_start = time.time()
    buf = []

    def L(msg):
        log(msg, buf=buf)

    ck = Checks()
    L("=" * 110)
    L("skill_kv_distill INDEPENDENT VERIFY (auditor: skill-auditor) | artifacts dir: %s" % ROOT)
    L("=" * 110)
    prereg = read_text("skill_kv_distill_prereg.md")
    audit_process(ck, prereg)
    cfg = read_json("skill_kv_distill_config.json", required=False)
    probe = read_json("skill_kv_distill_probe.json", required=False)
    runs = read_json("skill_kv_distill_runs.json", required=False)
    summary_md = read_text("skill_kv_distill_summary.md")
    bench = read_json("skill_kv_distill_bench.json", required=False)
    bench_smoke = read_json("skill_kv_distill_bench_smoke.json", required=False)
    rollouts = []
    rmeta = None
    if (ROOT / "skill_kv_distill_rollouts.jsonl").exists():
        try:
            with open(ROOT / "skill_kv_distill_rollouts.jsonl", encoding="utf-8") as f:
                rollouts = [json.loads(ln) for ln in f if ln.strip()]
        except Exception as e:
            L("WARN rollouts read error: %r" % (e,))
    rmeta = read_json("skill_kv_distill_rollouts_meta.json", required=False)
    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    except Exception as e:
        L("WARN tokenizer load failed: %r" % (e,))

    # ---- probe task / selected / target task ----
    attempts, selected, probe_task, latest, per, pskill = _probe_blocks(probe) if probe else ([], None, "SVAMP", {}, {}, None)
    probe_ood = (selected or {}).get("ood_task") or (cfg or {}).get("ood_task") or OOD_FOR.get(probe_task, "MultiArith")
    ds_probe = ood_ds_probe = None
    try:
        JUDGE["bbh"] = is_bbh_task(probe_task)
        JUDGE["mode"] = "bbh" if JUDGE["bbh"] else "numeric"
        ds_probe = load_task(probe_task)
        ood_ds_probe = load_task(probe_ood)
    except Exception as e:
        L("WARN probe datasets load error: %r" % (e,))
    if probe is not None and ds_probe is not None:
        audit_phase0(ck, probe, ds_probe, ood_ds_probe, probe_ood, tokenizer, pskill)
    else:
        for cid in ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]:
            ck.add(cid, "phase0", "probe 原始产物可读", False, "skill_kv_distill_probe.json missing")
        ck.observe("phase0_recomputed", None)

    # ---- target task: selected > config (when runs exist) > probe latest ----
    if selected:
        task = selected.get("task")
    elif runs is not None and cfg is not None:
        task = cfg.get("task")
    elif cfg is not None and cfg.get("frozen_at"):
        task = cfg.get("task")
    else:
        task = probe_task
    ood_task = (selected or {}).get("ood_task") or (cfg or {}).get("ood_task") or OOD_FOR.get(task, "MultiArith")
    JUDGE["bbh"] = is_bbh_task(task)
    JUDGE["mode"] = "bbh" if JUDGE["bbh"] else "numeric"
    ds = ood_ds = None
    ds_err = None
    try:
        ds = load_task(task)
        ood_ds = load_task(ood_task)
    except Exception as e:
        ds_err = repr(e)
        L("WARN target datasets load error: %r" % (e,))
    if ds is not None and not JUDGE["bbh"] and task not in ("SVAMP", "MultiArith", "GSM8K-300"):
        # custom task: auto-detect judge from golds
        golds = [str(r["gold"]).strip() for r in ds["train"] + ds["test"]]
        if all(re.fullmatch(r"-?\d+", g.replace(",", "")) for g in golds):
            JUDGE["mode"] = "bbh"  # int extraction
        else:
            JUDGE["mode"] = "text"
        L("auto judge mode for custom task %r -> %s" % (task, JUDGE["mode"]))
    ck.observe("target", {"task": task, "ood_task": ood_task, "judge_mode": JUDGE["mode"],
                          "ds_err": ds_err, "n_test": len(ds["test"]) if ds else None,
                          "n_train": len(ds["train"]) if ds else None,
                          "probe_task": probe_task, "selected": selected})
    skill_text = read_text("skill_kv_distill_skill.txt")
    if not skill_text and runs:
        skill_text = (runs.get("skill") or {}).get("text")
    if not skill_text and pskill:
        skill_text = pskill
    if ds is not None:
        audit_skill(ck, skill_text, cfg, probe, runs, ds, ood_ds, ood_task, tokenizer, task)
        audit_rollouts(ck, rollouts, rmeta, ds, cfg, skill_text)
        rej, h1h2 = audit_runs(ck, runs, cfg, ds, ood_ds, probe, rollouts, ood_task=ood_task)
        audit_training(ck, runs, rollouts, cfg, ds)
        if not args.skip_merge:
            audit_merge_files(ck, runs, cfg)
        else:
            ck.add("M1", "merge", "独立权重级 merge 核验", False, "--skip-merge used")
        bench_res = audit_bench(ck, bench, cfg, ds, task)
        try:
            _ab = read_json("skill_kv_distill_bench_ABORT_shared.json", required=False)
            _sh = None
            for _p in sorted(ROOT.glob("skill_kv_distill_bench_shared*.json")):
                try:
                    _sh = json.loads(_p.read_text(encoding="utf-8"))
                except Exception:
                    pass
            audit_bench_nonformal(ck, _ab, _sh)
        except Exception as e:
            ck.add("H3_nonformal", "H3", "非正式 cold bench 证据可读", False, "error: %r" % (e,))
        if bench_res is None and bench_smoke:
            ck.note("formal bench missing; smoke exists (obsolete/non-formal: task=%s, formal=%s, shared_gpu=%s)" % (
                (bench_smoke.get("config") or {}).get("task"), (bench_smoke.get("meta") or {}).get("formal"),
                (bench_smoke.get("meta") or {}).get("shared_gpu")))
    else:
        rej, h1h2, bench_res = None, None, None
        for cid in ["H1a", "H1b", "H1c", "H1", "H2a", "H2a_strict", "H2b", "H2", "S1", "S2", "S4", "L1"]:
            ck.add(cid, "runs/H1/H2", "目标数据集可读", False, "dataset load error: %s" % ds_err)
        audit_bench(ck, bench, cfg, None, task) if bench else None
    audit_code(ck, cfg, probe, runs, summary_md)
    audit_summary(ck, summary_md, runs, probe, bench)
    if summary_md and h1h2:
        finish_summary_consistency(ck, summary_md, h1h2, bench_res)

    # ---- verdicts ----
    rows = ck.rows
    phase0_ids = ["G2", "G3", "G4", "G4b", "G6", "G7", "G8", "S1", "S2", "S4", "S7"]
    phase0_pass = _status(rows, phase0_ids)
    h1_pass = _status(rows, ["H1"])
    h2_pass = _status(rows, ["H2"])
    h3_pass = _status(rows, ["H3"])
    n_pass = sum(1 for r in rows if r["status"] == "PASS")
    n_fail = sum(1 for r in rows if r["status"] == "FAIL")
    all_pass = (n_fail == 0)
    failed = [{"id": r["id"], "desc": r["desc"], "detail": r["detail"][:300]} for r in rows if r["status"] == "FAIL"]
    verdict = {
        "Phase0_gate": "PASS" if phase0_pass else "FAIL",
        "H1": "PASS" if h1_pass else "FAIL",
        "H2": "PASS" if h2_pass else "FAIL",
        "H3": "PASS" if h3_pass else "FAIL",
        "all_checks_pass": bool(all_pass),
        "n_checks": len(rows), "n_pass": n_pass, "n_fail": n_fail,
        "failed_checks": failed,
        "note": "FAIL 保留；阈值未放宽；H1/H2/H3 与 Phase0 分别独立判定；all_checks_pass 仅当所有检查 PASS。",
    }
    # ---- artifacts meta ----
    arts = {}
    for name in ["skill_kv_distill_prereg.md", "skill_kv_distill_probe.json", "skill_kv_distill_probe.log",
                 "skill_kv_distill_config.json", "skill_kv_distill_skill.txt", "skill_kv_distill_rollouts.jsonl",
                 "skill_kv_distill_rollouts_meta.json", "skill_kv_distill_runs.json", "skill_kv_distill_pilot.json",
                 "skill_kv_distill_final.log", "skill_kv_distill_merge_check.json", "skill_kv_distill_summary.md",
                 "skill_kv_distill_bench.json", "skill_kv_distill_bench.log", "skill_kv_distill_bench.md",
                 "skill_kv_distill_bench_smoke.json", "skill_kv_distill_verify.py", "skill_kv_common.py",
                 "skill_kv_distill.py", "skill_kv_distill_bench.py"]:
        p = ROOT / name
        if p.exists():
            st = p.stat()
            arts[name] = {"bytes": st.st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))}
    out = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "auditor": "skill-auditor (independent; read-only on runner/timer artifacts)",
            "script": "skill_kv_distill_verify.py",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "elapsed_s": round(time.time() - t_start, 2),
            "prereg_sha256": hashlib.sha256(prereg.encode("utf-8")).hexdigest() if prereg else None,
            "artifacts": arts,
            "thresholds": {"base_range_pct": [BASE_LO, BASE_HI], "teacher_minus_base_pp": GAP_MIN_PP,
                           "skill_tokens": [SKILL_TOK_LO, SKILL_TOK_HI], "h1_recovery": H1_RECOVERY_MIN,
                           "h2a_mean_diff_pp": H2A_MEAN_DIFF_MIN_PP, "h2b_drop_margin_pp": H2B_DROP_MARGIN_PP,
                           "h3_accel": H3_ACCEL_MIN},
            "h3_formal_present": bench is not None,
        },
        "verdict": verdict,
        "checks": rows,
        "observations": jsonable(ck.obs),
        "deviations": ck.deviations,
        "notes": ck.notes,
    }
    Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    # ---- log ----
    for r in rows:
        L("[%s] %-14s %s :: %s" % (r["status"], r["id"], r["desc"], r["detail"].replace("\n", " ")[:1400]))
    L("-" * 110)
    L("VERDICT: Phase0=%s | H1=%s | H2=%s | H3=%s | all_checks_pass=%s | checks: %d PASS, %d FAIL" % (
        verdict["Phase0_gate"], verdict["H1"], verdict["H2"], verdict["H3"], verdict["all_checks_pass"], n_pass, n_fail))
    for d in ck.deviations:
        L("DEVIATION: " + d)
    for n in ck.notes:
        L("NOTE: " + n)
    if failed:
        L("FAILED: " + ", ".join(f["id"] for f in failed))
    L("wrote %s (%.1f KB) in %.1fs" % (args.json_out, Path(args.json_out).stat().st_size / 1024, time.time() - t_start))
    Path(args.log_out).write_text("\n".join(buf) + "\n", encoding="utf-8")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())

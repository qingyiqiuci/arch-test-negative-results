# -*- coding: utf-8 -*-
"""Shared code for skill_kv_distill (Skill KV-Cache self-distillation, Qwen2.5-0.5B-Instruct).

Everything here is deterministic/reproducible; no test labels are ever used for training,
skill construction, or hyper-parameter selection (test is only used for the Phase-0 task gate).
"""
import collections
import hashlib
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:  # same harmless shim as lm_qwen_real.py (some transformers builds probe kernels)
    from transformers import PreTrainedModel as _PTM
    _PTM.set_use_kernels = lambda self, *a, **k: None
except Exception:
    pass

# --------------------------------------------------------------------------- paths / constants
ROOT = os.path.dirname(os.path.abspath(__file__))
SURVIVE = os.path.dirname(ROOT)
BASE_MODEL = os.path.join(SURVIVE, "models", "Qwen2.5-0.5B-Instruct")
DATA_DIR = os.path.join(SURVIVE, "data")
SVAMP_PATH = os.path.join(DATA_DIR, "real", "svamp.json")
MULTIARITH_PATH = os.path.join(DATA_DIR, "real", "multiarith.json")
GSM_TRAIN = os.path.join(DATA_DIR, "gsm8k", "train.jsonl")
GSM_TEST = os.path.join(DATA_DIR, "gsm8k", "test.jsonl")

EOS = 151645      # <|im_end|>
PAD = 151643      # <|endoftext|>
SYSTEM_PROMPT = "Solve the math problem step by step, and put the final numeric answer after ####."
NUM_RE = re.compile(r"-?\d[\d,_]*(?:\.\d+)?(?:\s*/\s*-?\d[\d,_]*(?:\.\d+)?)?")

SKILL_VERSION = "v2"          # v1 = system-text demos (probe attempt 1, failed gate); v2 = multi-turn demos
SKILL_FORMAT = "multi_turn"   # "multi_turn" (worked demos as user/assistant turns) or "system_text"
# NOTE: skill text is train-only; it contains NO chat special tokens (no <|im_start|>/<|im_end|>/<|endoftext|>).
SKILL_N_EXAMPLES = 12

# frozen generation / evaluation settings
MAX_NEW_TOKENS = 256
EVAL_BS = 8          # same batch size as lead's BBH probe (reproduces Base 53/100, Teacher 69/100)
ROLLOUT_BS = 16

# frozen Phase-0 candidate protocol (prereg §1.1)
GATE_BASE_RANGE = (0.20, 0.65)
GATE_MIN_DELTA_PP = 15.0
GATE_SKILL_TOKENS = (512, 1500)
OOD_FOR = {"SVAMP": "MultiArith", "MultiArith": "SVAMP", "GSM8K-300": "MultiArith"}
BBH_DIR = os.path.join(ROOT, "data", "bbh")
BBH_TRAIN_N = 150          # BBH: train = examples[:150] (skill demos & rollout queries only)
BBH_TEST_RANGE = (150, 250)  # BBH: held-out test = examples[150:250] (100 examples, fixed)
BBH_DEMO_START = 1         # mt_short demos = train[start:start+n_examples] = train[1:30] (train[0] is near-dup of test[85]; erratum)
BBH_NUMERIC_TASKS = ("multistep_arithmetic_two", "object_counting")
BBH_BOOL_TASKS = ("boolean_expressions",)
BBH_YESNO_TASKS = ("web_of_lies",)


# --------------------------------------------------------------------------- misc
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num_str(x):
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return ("%.10g" % x)


# --------------------------------------------------------------------------- data
def _load_svamp():
    d = json.load(open(SVAMP_PATH, encoding="utf-8"))
    out = {}
    for split in ("train", "test"):
        rows = []
        for i, r in enumerate(d[split]):
            q = r.get("question_concat") or (r["Body"].strip() + " " + r["Question"].strip())
            rows.append({"id": str(r["ID"]), "question": q.strip(), "gold": str(r["Answer"]).strip(),
                         "equation": r.get("Equation", ""), "type": r.get("Type", ""), "split": split})
        out[split] = rows
    return out


def _load_multiarith():
    d = json.load(open(MULTIARITH_PATH, encoding="utf-8"))
    out = {}
    for split in ("train", "test"):
        rows = []
        for i, r in enumerate(d[split]):
            rows.append({"id": "%s-%d" % (split, i), "question": r["question"].strip(),
                         "gold": str(r["final_ans"]).strip(), "equation": "", "type": "", "split": split})
        out[split] = rows
    return out


def _load_gsm(split, n=None):
    rows = []
    with open(GSM_TRAIN if split == "train" else GSM_TEST, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if n is not None and i >= n:
                break
            r = json.loads(line)
            ans = r["answer"]
            gold = ans.split("####")[-1].strip() if "####" in ans else ans.strip()
            rows.append({"id": "gsm-%s-%d" % (split, i), "question": r["question"].strip(),
                         "gold": gold, "cot": ans, "equation": "", "type": "", "split": split})
    return rows


def _load_bbh(name):
    path = os.path.join(BBH_DIR, name + ".json")
    d = json.load(open(path, encoding="utf-8"))
    ex = d["examples"] if isinstance(d, dict) else d
    rows = []
    for i, r in enumerate(ex):
        rows.append({"id": "bbh-%s-%03d" % (name, i), "question": r["input"].strip(), "gold": str(r["target"]).strip(),
                     "raw_index": i, "split": "train" if i < BBH_TRAIN_N else "test"})
    train = rows[:BBH_TRAIN_N]
    test = rows[BBH_TEST_RANGE[0]:BBH_TEST_RANGE[1]]
    return {"train": train, "test": test, "all": rows}


def load_task(task, test_n=None):
    """Return {'train': [...], 'test': [...]} with unified fields id/question/gold."""
    if task == "SVAMP":
        d = _load_svamp()
    elif task == "MultiArith":
        d = _load_multiarith()
    elif task == "GSM8K-300":
        d = {"train": _load_gsm("train"), "test": _load_gsm("test", n=300)}
    elif task.startswith("BBH:"):
        d = _load_bbh(task.split(":", 1)[1])
    else:
        raise ValueError("unknown task %r" % (task,))
    if test_n is not None:
        d["test"] = d["test"][:test_n]
    return d


# --------------------------------------------------------------------------- skill construction (train-only)
def equation_to_steps(eq):
    """Parse a SVAMP Equation like '( 7.0 - ( 3.0 + 2.0 ) )' into ordered arithmetic steps."""
    toks = re.findall(r"\(|\)|[+\-*/]|-?\d+(?:\.\d+)?", eq)
    pos = [0]
    steps = []

    def parse():
        t = toks[pos[0]]
        pos[0] += 1
        if t == "(":
            lv = parse()
            op = toks[pos[0]]
            pos[0] += 1
            rv = parse()
            assert toks[pos[0]] == ")"
            pos[0] += 1
            if op == "+":
                v = lv + rv
            elif op == "-":
                v = lv - rv
            elif op == "*":
                v = lv * rv
            elif op == "/":
                v = lv / rv if rv != 0 else float("nan")
            else:
                raise ValueError("bad op %r in %r" % (op, eq))
            steps.append("%s %s %s = %s" % (_num_str(lv), op, _num_str(rv), _num_str(v)))
            return v
        return float(t)

    v = parse()
    return steps, v


SKILL_RULES_MT = """[Skill: solving arithmetic word problems]

Follow these steps for the final problem:
1. Identify exactly what quantity the question asks for.
2. Keep only the numbers needed for it; ignore extra facts and distractors.
3. Choose the operation from the wording:
   - "in all", "altogether", "total", "sum" -> addition.
   - "how many more", "how many left", "fewer", "difference", "have left" -> subtraction.
   - "each", "per", "equally", "split", "shared" -> division.
   - "groups of", "times", "each ... in all" -> multiplication.
4. Write the arithmetic with the actual numbers; for a two-step problem do the inner operation first.
5. End with the final number after ####, for example: #### 42.

Solve the final problem in the same style as the worked examples.
"""

_GSM_RULES_MT = """[Skill: solving multi-step math word problems]

Follow these steps for the final problem:
1. Read the question and identify what quantity is asked for.
2. Work through the problem one step at a time; write each intermediate calculation with its numbers.
3. Ignore numbers that are not needed for the question.
4. End with the final numeric answer after the marker ####.

Solve the final problem in the same style as the worked examples.
"""


def _sol_from_steps(steps, gold):
    if len(steps) == 1:
        return "%s. #### %s" % (steps[0], gold)
    return "First " + ", then ".join(steps) + ". #### %s" % gold


def _svamp_demos(n_examples):
    d = _load_svamp()
    tr = d["train"]
    quotas = collections.Counter()
    order_types = ["Subtraction", "Addition", "Common-Division", "Multiplication"]
    base_q, extra = divmod(n_examples, len(order_types))
    for j, tt in enumerate(order_types):
        quotas[tt] = base_q + (1 if j < extra else 0)
    demos, meta = [], []
    for i, r in enumerate(tr):
        t = "Common-Division" if r["type"] == "Common-Divison" else r["type"]
        if quotas[t] <= 0:
            continue
        try:
            steps, v = equation_to_steps(r["equation"])
            g = float(str(r["gold"]).replace(",", ""))
        except Exception:
            continue
        if not steps or abs(v - g) > 1e-4 * max(1.0, abs(g)):
            continue
        quotas[t] -= 1
        sol = _sol_from_steps(steps, r["gold"])
        demos.append({"role": "user", "content": r["question"]})
        demos.append({"role": "assistant", "content": sol})
        meta.append({"example_no": len(meta) + 1, "train_index": i, "id": r["id"], "type": r["type"],
                     "equation": r["equation"], "steps": steps, "gold": r["gold"], "solution": sol})
        if len(meta) >= n_examples:
            break
    return demos, meta


def _multiarith_demos(n_examples):
    d = _load_multiarith()
    tr = d["train"]
    demos, meta = [], []
    for i, r in enumerate(tr[:n_examples]):
        sol = "The final answer is #### %s" % r["gold"]
        demos.append({"role": "user", "content": r["question"]})
        demos.append({"role": "assistant", "content": sol})
        meta.append({"example_no": i + 1, "train_index": i, "id": r["id"], "gold": r["gold"], "solution": sol})
    return demos, meta


def _gsm_demos(n_examples):
    tr = _load_gsm("train")
    demos, meta = [], []
    for i, r in enumerate(tr[:n_examples]):
        demos.append({"role": "user", "content": r["question"]})
        demos.append({"role": "assistant", "content": r["cot"].strip()})
        meta.append({"example_no": i + 1, "train_index": i, "id": r["id"], "gold": r["gold"]})
    return demos, meta


def _render_skill_text(rules, demos):
    parts = [rules.rstrip()]
    for j in range(0, len(demos), 2):
        parts.append("Example %d\nQuestion: %s\nSolution: %s" % (j // 2 + 1, demos[j]["content"], demos[j + 1]["content"]))
    return "\n\n".join(parts) + "\n"


# --------------------------------------------------------------------------- BBH skill / judge
# Rule texts follow the lead's `_lead_bbh_probe.py` screening probe (task-selection protocol, prereg §1.1).
BBH_RULES = {
    "boolean_expressions": ("Evaluate the boolean expression exactly, respecting parentheses and precedence: NOT first, then AND, then OR. True/False are case-sensitive values; 'not' flips the value; 'and' is true only if both sides are true; 'or' is true if at least one side is true. Work inside the innermost parentheses first.", "Answer: True or False"),
    "multistep_arithmetic_two": ("Evaluate the integer arithmetic expression exactly. Work inside parentheses first, then multiplication and division left to right, then addition and subtraction left to right. Be very careful with negative numbers and with subtracting a negative number.", "Answer: <integer>"),
    "tracking_shuffled_objects_three_objects": ("Track the three objects with a table. Start from the initial owner of each object. Process each exchange in order: swap the objects between the two named people. Ignore all other descriptive details. At the end, read the table to answer who has which object.", "Answer: (A), (B), or (C)"),
    "date_understanding": ("Compute the date carefully. Recall month lengths and leap years. When a date format or a relative expression is ambiguous, follow the stated convention. Move forward or backward by the requested number of days/weeks/months, then select the matching option.", "Answer: (A)-(F)"),
    "logical_deduction_three_objects": ("List the three positions (1, 2, 3) and the three objects, then apply each clue as a constraint. Eliminate impossible placements and find the unique ordering consistent with all clues.", "Answer: (A)-(C)"),
    "web_of_lies": ("Track truth values through the chain. Each person either always tells the truth or always lies. A statement 'X says Y tells the truth' is true iff Y is truthful; 'X says Y lies' is true iff Y is a liar. The statement's truth value must match whether X is truthful or a liar. Work backward/forward consistently.", "Answer: Yes or No"),
    "object_counting": ("Count only the requested category of objects. Read every item and its quantity (a/an = 1, two = 2, three = 3, four = 4, ...). Ignore items that are not in the requested category. Sum the quantities and answer with the total number.", "Answer: <integer>"),
    "ruin_names": ("Choose the option that is a humorous edit of the given artist or movie name: it should be a minimal, pun-like alteration (often changing one letter or a small part) that sounds like a funny phrase. Compare all options and select the best one.", "Answer: (A)-(D)"),
    "word_sorting": ("Sort the given words alphabetically, comparing them letter by letter. Output the sorted words in order, separated by single spaces.", "Answer: the sorted words"),
}


BBH_FMT_SYS = {
    "boolean_expressions": "End with exactly one line `Answer: True` or `Answer: False`.",
    "web_of_lies": "End with exactly one line `Answer: Yes` or `Answer: No`.",
    "multistep_arithmetic_two": "End with exactly one line `Answer: <integer>`.",
    "object_counting": "End with exactly one line `Answer: <integer>`.",
}


def bbh_base_system(name):
    return "Solve the problem carefully and follow the required output format. %s." % BBH_RULES[name][1]


def _bbh_skill_text(name, demo_rows):
    rule, fmt = BBH_RULES[name]
    out = ["SKILL: %s" % name.replace("_", " "), rule, "Output format: %s." % fmt]
    for i, x in enumerate(demo_rows, 1):
        q = x.get("question", x.get("input"))
        g = x.get("gold", x.get("target"))
        out.append("Example %d:\nProblem: %s\nSolution: Work carefully using the procedure above. %s %s\nAnswer: %s" % (
            i, q, fmt.replace("Answer:", "The final answer is"), g, g))
    return "\n\n".join(out)


def _bbh_skill(task, n_examples=None, style="lead"):
    name = task.split(":", 1)[1]
    d = _load_bbh(name)
    tr = d["train"]
    if style == "steps" and name == "multistep_arithmetic_two":
        demos, meta, rule = _arith_demos(tr, 3 if n_examples is None else n_examples)
        return demos, meta, rule, name
    rows = tr[:n_examples] if n_examples is not None else tr
    text = _bbh_skill_text(name, rows)
    meta = [{"example_no": i + 1, "train_index": i, "id": r["id"], "gold": r["gold"]}
            for i, r in enumerate(rows[:n_examples] if n_examples is not None else rows)]
    return text, meta, name


def _arith_demos(train_rows, n_examples):
    """Rich step-by-step worked demos for multistep_arithmetic_two (auto-generated from the expression)."""
    rule = ("Evaluate the integer arithmetic expression exactly by following the order of operations. "
            "Work inside parentheses first (innermost pair first); inside a group, do multiplication and division "
            "before addition and subtraction; for operators of the same precedence, evaluate from left to right. "
            "Write every intermediate calculation on its own line with its numbers, then replace the evaluated pair "
            "with its result and continue until one number remains. Be very careful with negative numbers and with "
            "subtracting a negative number. Finish with the final number after ####.")
    demos, meta = [], []
    for i, r in enumerate(train_rows):
        if len(demos) >= n_examples:
            break
        try:
            steps, v = arithmetic_to_steps(r["question"])
            g = int(str(r["gold"]).replace(",", ""))
        except Exception:
            continue
        if not steps or int(round(v)) != g:
            continue
        sol = "Evaluate step by step:\n" + "\n".join(steps) + "\n#### %d" % g
        demos.append({"role": "user", "content": r["question"]})
        demos.append({"role": "assistant", "content": sol})
        meta.append({"example_no": len(meta) + 1, "train_index": i, "id": r["id"], "gold": r["gold"],
                     "steps": steps, "solution": sol})
    return demos, meta, rule


def arithmetic_to_steps(expr):
    """Parse an integer arithmetic expression (with parentheses, unary minus) and emit step-by-step evaluations."""
    expr = expr.strip().rstrip("=").strip()
    toks = re.findall(r"\(|\)|[+\-*/]|\d+", expr.replace(" ", ""))
    pos = [0]
    steps = []

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def parse_expr():
        v = parse_term()
        while peek() in ("+", "-"):
            op = toks[pos[0]]
            pos[0] += 1
            r = parse_term()
            v = v + r if op == "+" else v - r
            steps.append("%s %s %s = %s" % (_num_str(v - r if op == "+" else v + r), op, _num_str(r), _num_str(v)))
        return v

    def parse_term():
        v = parse_factor()
        while peek() in ("*", "/"):
            op = toks[pos[0]]
            pos[0] += 1
            r = parse_factor()
            old = v
            if op == "*":
                v = v * r
            else:
                v = v / r
            steps.append("%s %s %s = %s" % (_num_str(old), op, _num_str(r), _num_str(v)))
        return v

    def parse_factor():
        t = toks[pos[0]]
        if t == "-":
            pos[0] += 1
            return -parse_factor()
        if t == "+":
            pos[0] += 1
            return parse_factor()
        if t == "(":
            pos[0] += 1
            v = parse_expr()
            assert toks[pos[0]] == ")", "paren mismatch"
            pos[0] += 1
            return v
        pos[0] += 1
        return int(t)

    v = parse_expr()
    assert pos[0] == len(toks), "unparsed tokens in %r" % expr
    return steps, v


def _render_skill_text_generic(skill):
    return skill


def build_skill(task="SVAMP", n_examples=None, fmt=None, style="lead", start=None):
    """Build skill (train split only).

    Returns dict: format, task, version, base_system (system for Base/Student), rules (text appended to the
    system message for Teacher), messages (multi-turn demo messages or []), text (canonical skill text used for
    sha256 / leakage checks), examples (metadata), n_examples.
    """
    fmt = fmt or SKILL_FORMAT
    if task == "SVAMP":
        n = SKILL_N_EXAMPLES if n_examples is None else n_examples
        demos, meta = _svamp_demos(n)
        return {"task": task, "version": SKILL_VERSION, "format": fmt, "base_system": SYSTEM_PROMPT,
                "rules": SKILL_RULES_MT, "messages": demos, "text": _render_skill_text(SKILL_RULES_MT, demos),
                "examples": meta, "n_examples": len(meta)}
    if task == "MultiArith":
        n = 12 if n_examples is None else n_examples
        demos, meta = _multiarith_demos(n)
        return {"task": task, "version": SKILL_VERSION, "format": fmt, "base_system": SYSTEM_PROMPT,
                "rules": SKILL_RULES_MT, "messages": demos, "text": _render_skill_text(SKILL_RULES_MT, demos),
                "examples": meta, "n_examples": len(meta)}
    if task == "GSM8K-300":
        n = 6 if n_examples is None else n_examples
        demos, meta = _gsm_demos(n)
        return {"task": task, "version": SKILL_VERSION, "format": fmt, "base_system": SYSTEM_PROMPT,
                "rules": _GSM_RULES_MT, "messages": demos, "text": _render_skill_text(_GSM_RULES_MT, demos),
                "examples": meta, "n_examples": len(meta)}
    if task.startswith("BBH:"):
        name = task.split(":", 1)[1]
        if style == "mt_short":
            # lead's updated multi-turn BBH screening format: system = task format instruction; demos are
            # multi-turn user/assistant turns whose assistant content is just "Answer: <target>".
            fs = BBH_FMT_SYS.get(name, "End with exactly one line `Answer: (X)` where X is the single correct option letter, e.g. `Answer: (B)`.")
            base_sys = "Solve the problem carefully. " + fs
            rows = _load_bbh(name)["train"]
            n = 12 if n_examples is None else n_examples
            start = BBH_DEMO_START if start is None else start
            sel = rows[start:start + n]
            demos = []
            for r in sel:
                demos.append({"role": "user", "content": r["question"]})
                demos.append({"role": "assistant", "content": "Answer: %s" % r["gold"]})
            text = "SKILL: %s\n%s\n\nWorked examples (multi-turn; assistant replies are only the final answer; demos = train[%d:%d]):\n%s\n" % (
                name.replace("_", " "), fs, start, start + len(sel),
                "\n\n".join("User: %s\nAssistant: %s" % (demos[j]["content"], demos[j + 1]["content"]) for j in range(0, len(demos), 2)))
            meta = [{"example_no": i + 1, "train_index": start + i, "id": r["id"], "gold": r["gold"]}
                    for i, r in enumerate(sel)]
            return {"task": task, "version": SKILL_VERSION, "format": "multi_turn", "base_system": base_sys,
                    "rules": "", "messages": demos, "text": text, "examples": meta, "n_examples": len(meta),
                    "demo_start": start, "demo_end": start + len(sel),
                    "note": "same format as lead _lead_bbh_probe.py --style multi_turn; assistant demo turns contain only 'Answer: <target>'"}
        if style == "steps" and name == "multistep_arithmetic_two":
            demos, meta, rule = _arith_demos(_load_bbh(name)["train"], 9 if n_examples is None else n_examples)
            parts = [rule + "\n\nWorked examples:"]
            for j in range(0, len(demos), 2):
                parts.append("Example %d:\nProblem: %s\nSolution: %s" % (j // 2 + 1, demos[j]["content"], demos[j + 1]["content"]))
            text = "\n\n".join(parts) + "\n"
            return {"task": task, "version": SKILL_VERSION, "format": "system_text", "base_system": SYSTEM_PROMPT,
                    "rules": text, "messages": [], "text": text, "examples": meta, "n_examples": len(meta)}
        n = n_examples
        rows = _load_bbh(name)["train"]
        if n is None:
            # choose k (3..16) whose skill text token length is closest to 850 (prereg: 512-1500, prefer 800-1300)
            best = None
            for k in range(3, 17):
                txt = _bbh_skill_text(name, rows[:k])
                # approximate: count on rendered text; exact diff measured after prompt assembly
                nt = len(txt.split())
                if best is None or abs(nt - 140) < abs(best[1] - 140):
                    best = (k, nt)
            n = best[0] if best else 8
        text = _bbh_skill_text(name, rows[:n])
        meta = [{"example_no": i + 1, "train_index": i, "id": r["id"], "gold": r["gold"]} for i, r in enumerate(rows[:n])]
        return {"task": task, "version": SKILL_VERSION, "format": "system_text", "base_system": bbh_base_system(name),
                "rules": text, "messages": [], "text": text, "examples": meta, "n_examples": len(meta)}
    raise ValueError(task)


_SKILL_CACHE = {"key": None, "skill": None}


def current_skill_spec():
    """Frozen spec from skill_kv_distill_config.json (task / skill_format / skill_n_examples)."""
    path = os.path.join(ROOT, "skill_kv_distill_config.json")
    try:
        cfg = json.load(open(path, encoding="utf-8"))
        return {"task": cfg.get("task", "SVAMP"), "format": cfg.get("skill_format", SKILL_FORMAT),
                "n_examples": cfg.get("skill_n_examples", SKILL_N_EXAMPLES),
                "style": cfg.get("skill_style", "lead"), "demo_start": cfg.get("skill_demo_start", BBH_DEMO_START),
                "sha256": cfg.get("skill_sha256")}
    except Exception:
        return {"task": "SVAMP", "format": SKILL_FORMAT, "n_examples": SKILL_N_EXAMPLES, "style": "lead",
                "demo_start": BBH_DEMO_START, "sha256": None}


def get_skill(task=None, n_examples=None, fmt=None, style=None, start=None):
    spec = current_skill_spec()
    task = task or spec["task"]
    fmt = fmt or spec["format"]
    style = style or spec.get("style", "lead")
    if n_examples is None:
        n_examples = spec["n_examples"] if task == spec["task"] else None
    if start is None and task == spec["task"]:
        start = spec.get("demo_start", BBH_DEMO_START)
    key = (task, fmt, n_examples, style, start)
    if _SKILL_CACHE["key"] != key:
        _SKILL_CACHE["skill"] = build_skill(task, n_examples=n_examples, fmt=fmt, style=style, start=start)
        _SKILL_CACHE["key"] = key
    return _SKILL_CACHE["skill"]


def ood_base_skill(task):
    """OOD prompt = OOD task's own base prompt (math SYSTEM_PROMPT; NO Skill KV). Use for all OOD evals."""
    return {"task": task, "format": "none", "base_system": SYSTEM_PROMPT, "rules": "", "messages": [], "text": ""}


def get_skill_text(task=None):
    return get_skill(task)["text"]


def ood_for(task):
    if task in OOD_FOR:
        return OOD_FOR[task]
    if task.startswith("BBH:"):
        return "SVAMP"   # lead decision: OOD = SVAMP test 300 (Base 56.7%, within [20,65]); no Skill loaded
    raise ValueError("no OOD mapping for %r" % (task,))


def demo_questions_for(skill):
    """Questions of the skill's worked demos (for leakage near-duplicate audit)."""
    qs = [m["content"] for m in skill.get("messages", []) if m["role"] == "user"]
    if qs:
        return qs
    try:
        tr = load_task(skill["task"])["train"]
        return [r["question"] for r in tr[:skill["n_examples"]]]
    except Exception:
        return []


# --------------------------------------------------------------------------- prompt construction (frozen)
def _base_messages(question, skill=None):
    sys = (skill or {}).get("base_system", SYSTEM_PROMPT)
    return [{"role": "system", "content": sys}, {"role": "user", "content": question}]


def _teacher_messages(question, skill):
    base = skill.get("base_system", SYSTEM_PROMPT)
    sys = base if not skill["rules"] else (base + "\n\n" + skill["rules"].rstrip())
    return [{"role": "system", "content": sys}] + list(skill["messages"]) + [{"role": "user", "content": question}]


def build_base_prompt(tok, question, skill=None):
    if skill is None:
        skill = get_skill()
    return tok.apply_chat_template(_base_messages(question, skill), tokenize=False, add_generation_prompt=True)


def build_teacher_prompt(tok, question, skill=None):
    if skill is None:
        skill = get_skill()
    if isinstance(skill, str):  # legacy: raw system-text blob
        skill = {"rules": skill, "messages": []}
    return tok.apply_chat_template(_teacher_messages(question, skill), tokenize=False, add_generation_prompt=True)


_SUFFIX_FMT = "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"


def build_teacher_parts(tok, question, skill=None):
    """Split the frozen Teacher prompt into (skill_prefix, suffix) with prefix_text + suffix_text == full_text.

    prefix_text = <|im_start|>system ... <|im_end|>\\n  +  all worked-example user/assistant turns (the Skill KV span)
    suffix_text = <|im_start|>user\\n{question}<|im_end|>\\n<|im_start|>assistant\\n
    For WARM KV: prefill prefix once and reuse its KV for every query; cold: prefill prefix+suffix per request.
    """
    if skill is None:
        skill = get_skill()
    if isinstance(skill, str):
        skill = {"rules": skill, "messages": []}
    full = build_teacher_prompt(tok, question, skill)
    prefix_text = tok.apply_chat_template(_teacher_messages("", skill)[:-1], tokenize=False,
                                          add_generation_prompt=False) if skill["messages"] else \
        tok.apply_chat_template([_teacher_messages("", skill)[0]], tokenize=False, add_generation_prompt=False)
    suffix_text = _SUFFIX_FMT.format(q=question)
    assert prefix_text + suffix_text == full, "teacher prompt split mismatch"
    return {"prefix_text": prefix_text, "suffix_text": suffix_text, "full_text": full}


def split_teacher_ids(tok, question, skill=None):
    """Token-level split: prefix_ids = tokenize(prefix_text); suffix_ids = full_ids[len(prefix_ids):]."""
    parts = build_teacher_parts(tok, question, skill)
    prefix_ids = tok(parts["prefix_text"], add_special_tokens=False)["input_ids"]
    full_ids = tok(parts["full_text"], add_special_tokens=False)["input_ids"]
    concat_ids = prefix_ids + tok(parts["suffix_text"], add_special_tokens=False)["input_ids"]
    if concat_ids != full_ids:
        assert full_ids[:len(prefix_ids)] == prefix_ids, "prefix_ids is not a prefix of full_ids"
    return {"prefix_ids": prefix_ids, "suffix_ids": full_ids[len(prefix_ids):], "full_ids": full_ids,
            "concat_equals_full": concat_ids == full_ids}


def load_test_questions(task=None, ood=False):
    """Fixed-order evaluation rows: [{'id','question','gold'}]. task=None -> frozen config task (or OOD if ood)."""
    if task is None:
        cfg = json.load(open(os.path.join(ROOT, "skill_kv_distill_config.json"), encoding="utf-8"))
        task = cfg["ood_task"] if ood else cfg["task"]
    return load_task(task)["test"]


def prompt_ids(tok, prompt, device=None):
    ids = tok(prompt, add_special_tokens=False, return_tensors=None)["input_ids"]
    if device is not None:
        return torch.tensor([ids], dtype=torch.long, device=device)
    return ids


def skill_token_stats(tok, skill=None, task=None):
    """skill_tokens = len(teacher_prompt_ids) - len(base_prompt_ids) per prereg §1.1 (3 train probe questions)."""
    if skill is None:
        skill = get_skill(task)
    tr = load_task(skill["task"])["train"]
    qs = [tr[0]["question"], tr[1]["question"], tr[50]["question"]]
    diffs, b_lens, t_lens = [], [], []
    for q in qs:
        b = tok(build_base_prompt(tok, q, skill), add_special_tokens=False)["input_ids"]
        t = tok(build_teacher_prompt(tok, q, skill), add_special_tokens=False)["input_ids"]
        b_lens.append(len(b))
        t_lens.append(len(t))
        diffs.append(len(t) - len(b))
    return {"skill_tokens": diffs, "skill_tokens_min": min(diffs), "skill_tokens_max": max(diffs),
            "skill_tokens_mean": round(sum(diffs) / len(diffs), 1),
            "base_prompt_tokens": b_lens, "teacher_prompt_tokens": t_lens,
            "train_probe_indices": [0, 1, 50], "definition": "len(teacher_prompt_ids)-len(base_prompt_ids)"}


def extract_answer(text):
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


def is_correct(pred_text, gold):
    p = extract_answer(pred_text)
    if p is None:
        return False
    a, b = norm_num(p), norm_num(gold)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-4 * max(1.0, abs(b))
    return p == str(gold).strip()


# --------------------------------------------------------------------------- LoRA (hand-written, no peft)
class LoRALinear(nn.Module):
    def __init__(self, base, r=32, alpha=64.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))   # fp32 master weights
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        # autocast handles the mixed bf16/fp32 matmul (same convention as lm_qwen_real.py)
        lora = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out + lora.to(out.dtype)


ATTN_N = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_N = ("gate_proj", "up_proj", "down_proj")
LORA_TARGETS = ATTN_N + MLP_N


def apply_lora(model, r=32, alpha=64.0):
    for layer in model.model.layers:
        for name in ATTN_N:
            base = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, LoRALinear(base, r, alpha))
        for name in MLP_N:
            base = getattr(layer.mlp, name)
            setattr(layer.mlp, name, LoRALinear(base, r, alpha))
    return model


def _load_base(device="cuda"):
    m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, local_files_only=True, torch_dtype=torch.bfloat16)
    m.eval()
    return m.to(device)


def load_base_model(device="cuda"):
    for p in (m for m in []):
        pass
    m = _load_base(device)
    for p in m.parameters():
        p.requires_grad = False
    return m


def init_lora_model(seed, r=32, alpha=64.0, device="cuda"):
    """Fresh base + LoRA; deterministic init from `seed` (SFT and KL must share it)."""
    m = _load_base(device)
    set_seed(seed)
    apply_lora(m, r, alpha)
    for n, p in m.named_parameters():
        p.requires_grad = ("lora_A" in n) or ("lora_B" in n)
    m.eval()
    return m


def load_lora_model(adapter_path, seed=None, r=32, alpha=64.0, device="cuda"):
    if seed is None:
        seed = 0
    m = init_lora_model(seed, r, alpha, device)
    sd = torch.load(adapter_path, map_location="cpu", weights_only=True)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    bad = [k for k in sd if k not in m.state_dict()]
    if bad:
        raise RuntimeError("adapter keys not in model: %s" % bad[:5])
    m.eval()
    return m


def adapter_state(model):
    return {n: p.detach().cpu().float().clone() for n, p in model.named_parameters()
            if ("lora_A" in n or "lora_B" in n)}


def save_adapter(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(adapter_state(model), tmp)
    os.replace(tmp, path)


def lora_param_count(model):
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    return tr, tot


def adapter_init_hash(model):
    h = hashlib.sha256()
    for n, p in sorted(model.named_parameters()):
        if "lora_" in n:
            h.update(n.encode())
            h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def merge_lora_weights(model, r=32, alpha=64.0):
    """In-place: replace LoRALinear with plain nn.Linear holding W_eff = W + (alpha/r) B@A (fp32 math, bf16 storage)."""
    scale = alpha / r
    n_merged = 0
    for layer in model.model.layers:
        for mod, names in ((layer.self_attn, ATTN_N), (layer.mlp, MLP_N)):
            for name in names:
                lin = getattr(mod, name)
                if not isinstance(lin, LoRALinear):
                    continue
                with torch.no_grad():
                    W = lin.base.weight.detach().float()
                    A = lin.lora_A.detach().float()
                    B = lin.lora_B.detach().float()
                    W_eff = W + scale * (B @ A)
                    new = nn.Linear(lin.base.in_features, lin.base.out_features,
                                    bias=(lin.base.bias is not None), device=W.device, dtype=torch.bfloat16)
                    new.weight.copy_(W_eff.to(torch.bfloat16))
                    if lin.base.bias is not None:
                        new.bias.copy_(lin.base.bias.detach().to(torch.bfloat16))
                setattr(mod, name, new)
                n_merged += 1
    return n_merged


def build_merged_model(adapter_path, seed=0, r=32, alpha=64.0, device="cuda"):
    """Load LoRA model from adapter, merge into plain linears; returns a pure-base-architecture model."""
    m = load_lora_model(adapter_path, seed=seed, r=r, alpha=alpha, device=device)
    merge_lora_weights(m, r=r, alpha=alpha)
    m.eval()
    return m


def save_merged_state(adapter_path, out_path, seed=0, r=32, alpha=64.0, device="cuda"):
    m = build_merged_model(adapter_path, seed=seed, r=r, alpha=alpha, device=device)
    sd = {k: v.detach().cpu().to(torch.bfloat16).clone() for k, v in m.state_dict().items()}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, out_path)
    del m
    torch.cuda.empty_cache()
    return out_path


def load_merged_model(merged_path, device="cuda"):
    m = _load_base(device)
    sd = torch.load(merged_path, map_location="cpu", weights_only=True)
    m.load_state_dict(sd, strict=True)
    m.eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


# --------------------------------------------------------------------------- generation / evaluation
@torch.no_grad()
def generate_texts(model, tok, prompts, max_new_tokens=MAX_NEW_TOKENS, bs=EVAL_BS, device="cuda"):
    """Greedy generation for a list of prompt strings. Left padding; EOS stops. Returns per-prompt dicts."""
    model.eval()
    old_side = tok.padding_side
    tok.padding_side = "left"
    outs = []
    try:
        for i in range(0, len(prompts), bs):
            batch = prompts[i:i + bs]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            in_len = enc["input_ids"].shape[1]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=PAD, eos_token_id=EOS,
                                     use_cache=True, return_dict_in_generate=False)
            new = gen[:, in_len:].detach().cpu()
            for j in range(len(batch)):
                ids = new[j].tolist()
                # truncate at first EOS (EOS included in completion ids)
                if EOS in ids:
                    ids = ids[:ids.index(EOS) + 1]
                else:
                    while ids and ids[-1] == PAD:
                        ids.pop()
                has_eos = bool(ids) and ids[-1] == EOS
                text = tok.decode(ids, skip_special_tokens=True).strip() if ids else ""
                outs.append({"text": text, "ids": ids, "n_gen_tokens": len(ids),
                             "has_eos": has_eos, "truncated": (not has_eos) and len(ids) >= max_new_tokens})
    finally:
        tok.padding_side = old_side
    return outs


# --------------------------------------------------------------------------- BBH judge (task-shape aware)
def bbh_extract(name, text):
    """Extract the predicted answer for a BBH task from generated text (lead probe semantics + robust fallbacks)."""
    t = text.strip()
    if name in BBH_BOOL_TASKS:
        ms = re.findall(r"\b(True|False)\b", t, re.I)
        return ms[-1].capitalize() if ms else None
    if name in BBH_YESNO_TASKS:
        ms = re.findall(r"\b(Yes|No)\b", t, re.I)
        if ms:
            return ms[-1].capitalize()
        return None
    if name in BBH_NUMERIC_TASKS:
        seg = t.split("####")[-1] if "####" in t else t
        ms = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", seg)
        if not ms:
            ms = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", t)
        return ms[-1].replace(",", "") if ms else None
    # multiple-choice tasks: (A)-(F)
    seg = t.split("####")[-1] if "####" in t else t
    ms = re.findall(r"\(([A-F])\)", seg)
    if not ms:
        ms = re.findall(r"(?:Answer|answer)\s*[:：]?\s*\(?([A-F])\)?", seg)
    if not ms:
        ms = re.findall(r"\(([A-F])\)", t)
    if ms:
        return "(%s)" % ms[-1]
    # word sorting / free string: text after #### or last non-empty line
    cand = t.split("####")[-1].strip() if "####" in t else t
    lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
    return lines[-1] if lines else None


def bbh_norm(name, s):
    if s is None:
        return None
    if name in BBH_BOOL_TASKS or name in BBH_YESNO_TASKS:
        return s.strip().capitalize()
    if name in BBH_NUMERIC_TASKS:
        try:
            return str(int(float(str(s).replace(",", ""))))
        except Exception:
            return str(s).strip()
    if name in ("tracking_shuffled_objects_three_objects", "date_understanding",
                "logical_deduction_three_objects", "ruin_names"):
        return s.strip().upper()
    return re.sub(r"\s+", " ", str(s).strip().lower())


def bbh_is_correct(name, text, gold):
    pred = bbh_extract(name, text)
    if pred is None:
        return False
    return bbh_norm(name, pred) == bbh_norm(name, gold)


def score_examples(rows, gens, task=None):
    """rows: [{'id','question','gold'}], gens: from generate_texts. Returns eval block."""
    preds = []
    n_correct = 0
    n_no = 0
    n_fmt = 0
    is_bbh = bool(task and task.startswith("BBH:"))
    bbh_name = task.split(":", 1)[1] if is_bbh else None
    for r, g in zip(rows, gens):
        text = g["text"]
        has_marker = "####" in text
        if is_bbh:
            pred = bbh_extract(bbh_name, text)
            ok = bool(pred is not None and bbh_norm(bbh_name, pred) == bbh_norm(bbh_name, r["gold"]))
            has_answer = pred is not None
            fmt_ok = has_answer
        else:
            pred = extract_answer(text)
            ok = False
            if pred is not None:
                ok = is_correct(text, r["gold"])
            has_answer = pred is not None
            fmt_ok = has_marker and has_answer
        n_correct += int(ok)
        n_no += int(not has_answer)
        n_fmt += int(fmt_ok)
        preds.append({"id": r["id"], "question": r["question"], "gold": str(r["gold"]), "text": text,
                      "pred": pred, "correct": bool(ok), "has_answer": bool(has_answer),
                      "has_####": bool(has_marker), "format_ok": bool(fmt_ok),
                      "n_gen_tokens": g["n_gen_tokens"], "truncated": g["truncated"]})
    n = len(rows)
    return {"acc": round(n_correct / n, 6) if n else 0.0, "n_correct": n_correct, "n_total": n,
            "no_answer_rate": round(n_no / n, 6) if n else 0.0,
            "format_rate": round(n_fmt / n, 6) if n else 0.0,
            "mean_gen_tokens": round(sum(p["n_gen_tokens"] for p in preds) / n, 2) if n else 0.0,
            "n_truncated": sum(int(p["truncated"]) for p in preds),
            "judge": ("bbh:" + bbh_name) if is_bbh else "numeric:extract_answer+norm_num (lm_qwen_real semantics)",
            "format_definition": ("extractable answer" if is_bbh else "has #### and extractable answer"),
            "examples": preds}


def evaluate_model(model, tok, rows, teacher=False, task="SVAMP", max_new_tokens=MAX_NEW_TOKENS,
                   bs=EVAL_BS, device="cuda", skill=None):
    if skill is None:
        skill = get_skill()
    prompts = [build_teacher_prompt(tok, r["question"], skill) if teacher
               else build_base_prompt(tok, r["question"], skill) for r in rows]
    prompts = [p.replace("<|endoftext|>", "") for p in prompts]
    t0 = time.time()
    gens = generate_texts(model, tok, prompts, max_new_tokens=max_new_tokens, bs=bs, device=device)
    res = score_examples(rows, gens, task=task)
    res["eval_seconds"] = round(time.time() - t0, 2)
    res["n_prompts"] = len(prompts)
    return res


# --------------------------------------------------------------------------- leakage / overlap checks
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def _words(s):
    return _WORD_RE.findall(s.lower())


def ngram_overlap(text_a, text_b, n=13):
    """Max/any shared word n-grams between text_a (skill) and text_b (question)."""
    wa, wb = _words(text_a), _words(text_b)
    ga = set(tuple(wa[i:i + n]) for i in range(max(0, len(wa) - n + 1)))
    gb = set(tuple(wb[i:i + n]) for i in range(max(0, len(wb) - n + 1)))
    common = ga & gb
    return len(common), ([" ".join(x) for x in list(common)[:3]] if common else [])


def leakage_report(task, skill_text, train_rows=None, test_rows=None, demo_questions=None):
    """Leakage audit. Skill must contain no test question/answer.

    ok = no train/test ID or question overlap, no whole test question inside skill, and no
    TEST-EXCLUSIVE word 13-gram shared between skill and a test question. Shared 13-grams that also
    occur in the train split are natural template-phrase overlaps (reported, not leakage) per prereg §1.1.
    """
    d = load_task(task)
    tr = d["train"] if train_rows is None else train_rows
    te = d["test"] if test_rows is None else test_rows
    tr_ids = set(r["id"] for r in tr)
    te_ids = set(r["id"] for r in te)
    tr_q = set(r["question"].strip().lower() for r in tr)
    te_q = set(r["question"].strip().lower() for r in te)
    # word 13-grams present in any train question
    tr_grams = set()
    for r in tr:
        w = _words(r["question"])
        for i in range(max(0, len(w) - 12)):
            tr_grams.add(tuple(w[i:i + 13]))
    hits, exclusive_hits = [], []
    max_ov = 0
    for r in te:
        wb = _words(r["question"])
        gb = set(tuple(wb[i:i + 13]) for i in range(max(0, len(wb) - 12)))
        wa = _words(skill_text)
        ga = set(tuple(wa[i:i + 13]) for i in range(max(0, len(wa) - 12)))
        common = ga & gb
        excl = [g for g in common if g not in tr_grams]
        if common:
            hits.append({"test_id": r["id"], "n_common_13grams": len(common),
                         "n_test_exclusive_13grams": len(excl),
                         "examples": [" ".join(x) for x in list(common)[:3]]})
        if excl:
            exclusive_hits.append({"test_id": r["id"], "n_test_exclusive_13grams": len(excl),
                                   "examples": [" ".join(x) for x in excl[:3]]})
        max_ov = max(max_ov, len(common))

    def lcs_len(a, b):
        best = 0
        prev = [0] * (len(b) + 1)
        for ch in a:
            cur = [0] * (len(b) + 1)
            for j, c2 in enumerate(b):
                if ch == c2:
                    cur[j + 1] = prev[j] + 1
                    if cur[j + 1] > best:
                        best = cur[j + 1]
            prev = cur
        return best

    lcs = 0
    lcs_id = None
    for r in te:
        v = lcs_len(r["question"].lower(), skill_text.lower())
        if v > lcs:
            lcs, lcs_id = v, r["id"]
    exact_in_skill = [r["id"] for r in te if r["question"].strip().lower() in skill_text.lower()]
    # near-duplicate check: word Jaccard between demo questions and test questions; same-gold near-dups are the risk
    demo_qs = [r["question"] for r in tr] if not demo_questions else list(demo_questions)
    demo_set = set(q.strip().lower() for q in demo_qs)
    demo_rows = [r for r in tr if r["question"].strip().lower() in demo_set]
    pairs = []
    max_j = 0.0
    for dr in demo_rows:
        wa = set(_words(dr["question"]))
        for r in te:
            wb = set(_words(r["question"]))
            if not wa or not wb:
                continue
            j = len(wa & wb) / len(wa | wb)
            if j > max_j:
                max_j = j
            if j >= 0.6:
                try:
                    same_gold = abs(float(str(dr["gold"]).replace(",", "")) - float(str(r["gold"]).replace(",", ""))) < 1e-9
                except Exception:
                    same_gold = str(dr["gold"]).strip() == str(r["gold"]).strip()
                pairs.append({"demo_id": dr["id"], "test_id": r["id"], "word_jaccard": round(j, 3),
                              "demo_gold": dr["gold"], "test_gold": r["gold"], "same_gold": bool(same_gold)})
    pairs.sort(key=lambda x: -x["word_jaccard"])
    return {"n_train": len(tr), "n_test": len(te),
            "train_test_id_overlap": sorted(tr_ids & te_ids),
            "train_test_question_overlap": sorted(tr_q & te_q),
            "skill_test_13gram_hits": hits,
            "skill_test_13gram_hit_test_ids": [h["test_id"] for h in hits],
            "skill_test_max_13gram_overlap": max_ov,
            "skill_test_13gram_hits_test_exclusive": exclusive_hits,
            "n_test_exclusive_13gram_hit_test_ids": len(exclusive_hits),
            "skill_test_longest_common_substring_chars": lcs,
            "skill_test_lcs_test_id": lcs_id,
            "skill_vs_test_exact_question_match": exact_in_skill,
            "demo_test_near_duplicate_pairs_jaccard_ge_0.6": pairs[:10],
            "demo_test_near_dup_same_gold_pairs": [p for p in pairs if p["same_gold"]],
            "demo_test_max_word_jaccard": round(max_j, 3),
            "ok": (len(tr_ids & te_ids) == 0 and len(tr_q & te_q) == 0 and len(exact_in_skill) == 0
                   and len(exclusive_hits) == 0),
            "ok_definition": "no train/test id or question overlap; no whole test question in skill; no test-exclusive word-13gram shared between skill and test; shared 13-grams that also occur in train are reported as natural template overlap (not leakage)"}


def check_rollout_leakage(rollouts, task):
    te = load_task(task)["test"]
    tr = load_task(task)["train"]
    te_q = set(r["question"].strip().lower() for r in te)
    tr_q = set(r["question"].strip().lower() for r in tr)
    qs = [r["question"].strip().lower() for r in rollouts]
    return {"n_rollouts": len(rollouts), "rollout_question_in_test": sum(1 for q in qs if q in te_q),
            "rollout_question_not_in_train": sum(1 for q in qs if q not in tr_q),
            "ok": all(q in tr_q and q not in te_q for q in qs)}


# --------------------------------------------------------------------------- deterministic batch order
def make_batch_indices(n, steps, bs, seed):
    """Deterministic stream of batches: per-seed shuffle, re-shuffled each epoch. Same for SFT & KL."""
    rng = random.Random(seed)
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


def batch_stream_hash(batches):
    h = hashlib.sha256()
    for b in batches:
        h.update((",".join(map(str, b)) + ";").encode())
    return h.hexdigest()


# --------------------------------------------------------------------------- training (SFT_hard / SelfDistill_KL)
def _label_batch(tok, examples, bs_indices, base_prompts, max_seq_len=2048):
    """Right-padded student batch: prompt (labels -100) + completion tokens (labels = ids, EOS included)."""
    rows = [examples[i] for i in bs_indices]
    seqs, labels = [], []
    for ex, bp in zip(rows, base_prompts):
        pids = ex["base_prompt_ids"]
        cids = ex["completion_ids"]
        ids = pids + cids
        lab = [-100] * len(pids) + list(cids)
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            lab = lab[:max_seq_len]
        seqs.append(ids)
        labels.append(lab)
    L = max(len(x) for x in seqs)
    B = len(seqs)
    input_ids = torch.full((B, L), PAD, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    labs = torch.full((B, L), -100, dtype=torch.long)
    for i, (ids, lab) in enumerate(zip(seqs, labels)):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        attn[i, :len(ids)] = 1
        labs[i, :len(lab)] = torch.tensor(lab)
    return {"input_ids": input_ids, "attention_mask": attn, "labels": labs,
            "prompt_lens": [len(ex["base_prompt_ids"]) for ex in rows],
            "comp_lens": [len(ex["completion_ids"]) for ex in rows]}


@torch.no_grad()
def _teacher_logits_for_batch(teacher, examples, bs_indices, max_seq_len=2048, device="cuda"):
    """Teacher (base + Skill text) forward over [teacher_prompt + completion]; returns list of [n_comp, V] fp32."""
    rows = [examples[i] for i in bs_indices]
    seqs = []
    for ex in rows:
        ids = ex["teacher_prompt_ids"] + ex["completion_ids"]
        seqs.append(ids[:max_seq_len])
    L = max(len(x) for x in seqs)
    B = len(seqs)
    input_ids = torch.full((B, L), PAD, dtype=torch.long, device=device)
    attn = torch.zeros((B, L), dtype=torch.long, device=device)
    for i, ids in enumerate(seqs):
        input_ids[i, :len(ids)] = torch.tensor(ids, device=device)
        attn[i, :len(ids)] = 1
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = teacher(input_ids=input_ids, attention_mask=attn, use_cache=False)
    logits = out.logits  # [B,L,V] bf16
    res = []
    for i, ex in enumerate(rows):
        lt = len(ex["teacher_prompt_ids"])
        nc = len(ex["completion_ids"])
        start = lt - 1
        end = start + nc
        if end > L:  # truncated sequence safety (should not happen for SVAMP rollouts)
            end = L
        z = logits[i, start:end, :].detach().float()
        res.append(z)
    return res


def _kl_loss_tokens(z_s, z_t, kl_type="forward", temperature=1.0):
    """z_s,z_t: [n,V] float32. Returns per-token KL (sum over vocab)."""
    if temperature != 1.0:
        z_s = z_s / temperature
        z_t = z_t / temperature
    logp_s = F.log_softmax(z_s, dim=-1)
    logp_t = F.log_softmax(z_t, dim=-1)
    p_t = logp_t.exp()
    if kl_type == "forward":
        kl = (p_t * (logp_t - logp_s)).sum(-1)
    elif kl_type == "reverse":
        p_s = logp_s.exp()
        kl = (p_s * (logp_s - logp_t)).sum(-1)
    elif kl_type == "js":
        m = 0.5 * (p_t + logp_s.exp())
        logm = m.clamp_min(1e-30).log()
        kl = 0.5 * (p_t * (logp_t - logm)).sum(-1) + 0.5 * (logp_s.exp() * (logp_s - logm)).sum(-1)
    else:
        raise ValueError(kl_type)
    return kl


def train_group(group, examples, batches, seed, config, tok, out_dir, teacher=None, log=print,
                device="cuda", init_adapter_path=None):
    """Train SFT_hard (CE on teacher rollout tokens) or SelfDistill_KL (soft KL to Teacher_KV).

    Both groups: identical base/LoRA init(seed), identical batches, identical steps/bs/lr/optimizer.
    Teacher logits are computed online (no_grad) on [skill prompt + question + rollout prefix].
    """
    steps = config["steps"]
    bs = config["bs"]
    lr = config["lr"]
    max_seq_len = config["max_seq_len"]
    kl_type = config["kl_type"]
    temperature = config["kl_temperature"]
    max_new = config["max_new_tokens"]

    t_start = time.time()
    model = init_lora_model(seed, r=config["lora_r"], alpha=config["lora_alpha"], device=device)
    if init_adapter_path:
        sd = torch.load(init_adapter_path, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=False)
    init_hash = adapter_init_hash(model)
    params = [p for p in model.parameters() if p.requires_grad]
    n_train_params, n_total_params = lora_param_count(model)
    opt = torch.optim.AdamW(params, lr=lr, betas=tuple(config["betas"]), weight_decay=config["weight_decay"])

    warmup = config["warmup_steps"]
    min_lr_ratio = config["min_lr_ratio"]

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, steps - warmup))
        return lr * (min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))

    torch.cuda.reset_peak_memory_stats(device)
    losses, grad_norms, valid_tokens_per_step = [], [], []
    nan_or_inf = False
    teacher_time = 0.0
    t_train0 = time.time()
    first_loss = None
    last_log = time.time()

    # precompute base prompt ids once
    base_prompts = [build_base_prompt(tok, ex["question"]) for ex in examples]
    base_prompt_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in base_prompts]
    for ex, ids in zip(examples, base_prompt_ids):
        ex["base_prompt_ids"] = ids

    for step in range(steps):
        model.train()
        idxs = batches[step]
        cur_lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        if group == "SFT":
            b = _label_batch(tok, examples, idxs, base_prompts, max_seq_len=max_seq_len)
            input_ids = b["input_ids"].to(device)
            attn = b["attention_mask"].to(device)
            labs = b["labels"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn, labels=labs, use_cache=False)
                loss = out.loss
            valid = int((labs != -100).sum().item())
        else:
            # ---- teacher logits (no grad) on teacher prompt + completion
            tt = time.time()
            z_t_list = _teacher_logits_for_batch(teacher, examples, idxs, max_seq_len=max_seq_len, device=device)
            teacher_time += time.time() - tt
            # ---- student forward over base prompt + completion
            b = _label_batch(tok, examples, idxs, base_prompts, max_seq_len=max_seq_len)
            input_ids = b["input_ids"].to(device)
            attn = b["attention_mask"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn, use_cache=False)
            logits = out.logits  # [B,L,V]
            kl_sum = None
            valid = 0
            for j, ex in enumerate([examples[i] for i in idxs]):
                lp = len(ex["base_prompt_ids"])
                nc = len(ex["completion_ids"])
                start = lp - 1
                end = min(start + nc, logits.shape[1])
                z_t = z_t_list[j]
                n_tok = min(end - start, z_t.shape[0])
                z_s = logits[j, start:start + n_tok, :].float()
                z_t = z_t[:n_tok]
                # chunk over tokens to bound memory
                for c0 in range(0, n_tok, 64):
                    kl = _kl_loss_tokens(z_s[c0:c0 + 64], z_t[c0:c0 + 64], kl_type=kl_type, temperature=temperature)
                    part = kl.sum()
                    kl_sum = part if kl_sum is None else (kl_sum + part)
                valid += n_tok
            loss = kl_sum / max(1, valid)
        if not torch.isfinite(loss):
            nan_or_inf = True
            log("[train:%s s%d] NON-FINITE loss at step %d: %r" % (group, seed, step, float(loss)))
            break
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, config["grad_clip"])
        opt.step()

        lv = float(loss.detach().item())
        losses.append(lv)
        grad_norms.append(float(gn))
        valid_tokens_per_step.append(int(valid))
        if first_loss is None:
            first_loss = lv
        if (step + 1) % 25 == 0 or step == 0 or step == steps - 1:
            el = time.time() - t_train0
            avg = sum(losses[-25:]) / len(losses[-25:])
            log("[train:%s s%d] step %d/%d loss %.4f (avg25 %.4f) lr %.2e gnorm %.2f tok %d elapsed %.1fs (%.0f ms/step)" % (
                group, seed, step + 1, steps, lv, avg, cur_lr, float(gn), valid, el, 1000 * el / (step + 1)))
    train_sec = time.time() - t_train0
    peak_alloc = torch.cuda.max_memory_allocated(device) / 2 ** 20
    peak_res = torch.cuda.max_memory_reserved(device) / 2 ** 20

    adapter_path = os.path.join(out_dir, "skill_kv_distill_ckpt_%s_s%d.pt" % (group, seed))
    save_adapter(model, adapter_path)

    diag = {"group": group, "seed": seed, "steps_run": len(losses), "steps_planned": steps, "bs": bs, "lr": lr,
            "warmup_steps": warmup, "min_lr_ratio": min_lr_ratio, "betas": list(config["betas"]),
            "weight_decay": config["weight_decay"], "grad_clip": config["grad_clip"],
            "lr_schedule": config["lr_schedule"], "lora_r": config["lora_r"], "lora_alpha": config["lora_alpha"],
            "lora_targets": list(LORA_TARGETS), "trainable_params": n_train_params,
            "total_params": n_total_params, "init_hash": init_hash,
            "kl_type": (None if group == "SFT" else kl_type),
            "kl_temperature": (None if group == "SFT" else temperature),
            "loss_first": first_loss, "loss_last": (losses[-1] if losses else None),
            "loss_mean_last25": (round(sum(losses[-25:]) / len(losses[-25:]), 6) if losses else None),
            "loss_min": (min(losses) if losses else None), "loss_max": (max(losses) if losses else None),
            "grad_norm_mean": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
            "grad_norm_max": round(max(grad_norms), 4) if grad_norms else None,
            "valid_tokens_total": int(sum(valid_tokens_per_step)),
            "valid_tokens_mean_per_step": round(sum(valid_tokens_per_step) / max(1, len(valid_tokens_per_step)), 2),
            "nan_or_inf": bool(nan_or_inf),
            "train_seconds": round(train_sec, 2), "ms_per_step": round(1000 * train_sec / max(1, len(losses)), 1),
            "teacher_forward_seconds": round(teacher_time, 2),
            "peak_alloc_MiB": round(peak_alloc, 1), "peak_reserved_MiB": round(peak_res, 1),
            "adapter_path": adapter_path,
            "data_order_hash": batch_stream_hash(batches),
            "losses": [round(x, 5) for x in losses]}
    del model, opt
    torch.cuda.empty_cache()
    return diag

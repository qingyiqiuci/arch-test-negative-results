"""Pure-Python helpers for #7c: CoT-proxy metrics + paired statistics.

Used by qwen_rl_eval_c.py (per-output metrics) and qwen_rl_c_report.py
(aggregation).  No torch/transformers import here, so the report script can run
without loading a model.

IMPORTANT: the "CoT" metrics below are *symbolic proxies* for process
faithfulness: is there a parseable arithmetic equation, are all '=' segments of
that equation line consistent, does the final #### answer match the last
equation's value, is every operand grounded in the question or a previous
result, and is the answer line well formed.  They are NOT a human/LLM-judged
faithfulness evaluation, and a model can produce a consistent chain that does
not reflect its internal computation (or a correct answer via an inconsistent
chain).

Kept in sync with lm_qwen_loop.extract_answer / norm_num / is_correct via the
selftest in qwen_rl_c_report.py --selftest.
"""
import math
import random
import re
from collections import Counter

# same numeric regex as lm_qwen_loop.NUM_RE
NUM_RE = re.compile(r"-?\d[\d,_]*(?:\.\d+)?(?:\s*/\s*-?\d[\d,_]*(?:\.\d+)?)?")
PLAIN_NUM_RE = re.compile(r"\d[\d,_]*(?:\.\d+)?")
_LEAD_APPROX = re.compile(r"^\s*(?:around|approx\.?|approximately|≈)\s*", re.I)
_ALLOWED_EXPR = re.compile(r"^[0-9eE+\-*/().\s]+$")
_STRICT_ANSWER_LINE = re.compile(
    r"####\s*[-+]?\d[\d,_]*(?:\.\d+)?(?:\s*/\s*[-+]?\d[\d,_]*(?:\.\d+)?)?\s*\.?"
)


# --------------------------------------------------------------------------- answer parsing
def extract_answer(text):
    """Copy of lm_qwen_loop.extract_answer (kept in sync by selftest)."""
    if "####" in text:
        text = text.split("####")[-1]
    elif "\\boxed" in text:
        text = text.split("\\boxed")[-1]
    ms = NUM_RE.findall(text)
    if not ms:
        return None
    return ms[-1].replace(" ", "").rstrip(".")


def norm_num(s):
    """Copy of lm_qwen_loop.norm_num."""
    s = str(s).strip().replace(",", "").replace("_", "").replace("$", "").rstrip(".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", s)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return a / b if b != 0 else None
    try:
        return float(s)
    except Exception:
        return None


def is_correct_text(pred_text, gold):
    """Copy of lm_qwen_loop.is_correct."""
    p = extract_answer(pred_text)
    if p is None:
        return False
    a, b = norm_num(p), norm_num(gold)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-4 * max(1.0, abs(b))
    return p == str(gold).strip()


# --------------------------------------------------------------------------- CoT proxy
def _close(a, b):
    return abs(a - b) <= 1e-4 * max(1.0, abs(a), abs(b)) + 1e-12


def _eval_segment(seg):
    """Evaluate one '=' segment: arithmetic expression, a/b fraction, or 'around X'."""
    s = seg.strip().rstrip(".").strip()
    s = _LEAD_APPROX.sub("", s)
    s = s.replace(",", "").replace("_", "")
    if not s or len(s) > 80 or not _ALLOWED_EXPR.match(s):
        return None
    try:
        v = eval(s, {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def parse_equations(text):
    """Parse arithmetic equation lines (excluding the #### answer line).

    A line may be a chain of '=' segments, e.g. the MAWPS target format
    '115 / 26 = 115/26 = around 4.423077'.  All evaluable segments are
    evaluated; the line is self-consistent iff all values agree (rel 1e-4).
    Returns a list of dicts with values/first_ok/all_ok/operands.
    """
    eqs = []
    for raw in (text or "").split("\n"):
        s = raw.strip()
        if not s or "####" in s or "=" not in s:
            continue
        parts = [p.strip() for p in s.split("=")]
        vals = [_eval_segment(p) for p in parts]
        fallback = False
        if any(v is None for v in vals):
            # tolerate prose around the equation: take the last arithmetic '=' chunk
            m = re.search(
                r"([-+]?\d[\d,_]*(?:\.\d+)?(?:\s*[+\-*/]\s*[-+]?\d[\d,_]*(?:\.\d+)?)+)\s*=\s*(.+)$",
                s,
            )
            if not m:
                continue
            parts = [m.group(1).strip()] + [p.strip() for p in m.group(2).split("=")]
            vals = [_eval_segment(p) for p in parts]
            fallback = True
            if any(v is None for v in vals):
                continue
        if len(vals) < 2:
            continue
        first_ok = _close(vals[0], vals[1])
        all_ok = all(_close(v, vals[0]) for v in vals[1:])
        operands = [float(x.replace(",", "").replace("_", "")) for x in PLAIN_NUM_RE.findall(parts[0])]
        eqs.append(
            {
                "line": s,
                "parts": parts,
                "values": vals,
                "first_ok": bool(first_ok),
                "all_ok": bool(all_ok),
                "operands": operands,
                "fallback": bool(fallback),
            }
        )
    return eqs


BOOL_KEYS = [
    "answer_parse_ok",
    "answer_ok",
    "hash4",
    "strict_format",
    "parseable",
    "all_eq_ok",
    "first_eq_ok",
    "final_supported_last",
    "final_supported_first",
    "strict_support",
    "first_eq_support",
    "grounded",
    "ok_and_strict_support",
    "ok_and_first_eq_support",
    "empty",
    "truncated",
]
NUM_KEYS = [
    "n_eq",
    "n_wrong_all",
    "n_wrong_first",
    "grounded_eq_rate",
    "n_chars",
    "n_ws_tokens",
    "n_tokens",
    "n_lines",
    "max_line_repeat",
    "repeated_line_rate",
    "distinct_5gram_ratio",
    "max_token_run",
]


def cot_metrics(text, gold, question="", tok=None, max_new=None):
    """Symbolic CoT/format/repetition metrics for one completion."""
    text = text or ""
    ans = extract_answer(text)
    answer_ok = is_correct_text(text, gold)
    eqs = parse_equations(text)
    prompt_nums = [float(x.replace(",", "").replace("_", "")) for x in PLAIN_NUM_RE.findall(question or "")]
    prior = []
    grounded_flags = []
    for e in eqs:
        ops = e["operands"]
        pool = prompt_nums + prior
        g = bool(ops) and all(any(_close(o, p) for p in pool) for o in ops)
        grounded_flags.append(g)
        # stated result of this equation = first RHS (e.g. 115/26 in the chain format)
        prior.append(e["values"][1])
    n_eq = len(eqs)
    n_wrong_all = sum(1 for e in eqs if not e["all_ok"])
    n_wrong_first = sum(1 for e in eqs if not e["first_ok"])
    all_eq_ok = n_eq > 0 and n_wrong_all == 0
    first_eq_ok = n_eq > 0 and n_wrong_first == 0
    ans_num = norm_num(ans) if ans is not None else None
    last_value = eqs[-1]["values"][-1] if eqs else None
    last_first_rhs = eqs[-1]["values"][1] if eqs else None
    final_supported_last = bool(ans_num is not None and last_value is not None and _close(ans_num, last_value))
    final_supported_first = bool(
        ans_num is not None and last_first_rhs is not None and _close(ans_num, last_first_rhs)
    )
    strict_support = bool(all_eq_ok and final_supported_last)
    first_eq_support = bool(first_eq_ok and final_supported_first)
    grounded = bool(n_eq > 0 and all(grounded_flags))

    nonempty = [ln.strip() for ln in text.split("\n") if ln.strip()]
    n_lines = len(nonempty)
    last_line = nonempty[-1] if nonempty else ""
    hash4 = "####" in text
    strict_format = bool(_STRICT_ANSWER_LINE.fullmatch(last_line))
    cnt = Counter(nonempty)
    max_line_repeat = max(cnt.values()) if cnt else 0
    repeated_line_rate = (n_lines - len(cnt)) / n_lines if n_lines else 0.0
    toks = text.split()
    n_ws = len(toks)
    if n_ws >= 5:
        grams = [" ".join(toks[i:i + 5]) for i in range(n_ws - 4)]
        distinct_5gram_ratio = len(set(grams)) / len(grams)
    else:
        distinct_5gram_ratio = 1.0
    max_token_run = 1 if n_ws else 0
    run = 1
    for i in range(1, n_ws):
        if toks[i] == toks[i - 1]:
            run += 1
            max_token_run = max(max_token_run, run)
        else:
            run = 1
    n_tokens = None
    if tok is not None:
        try:
            n_tokens = len(tok.encode(text, add_special_tokens=False))
        except Exception:
            n_tokens = None
    truncated = bool(max_new is not None and n_tokens is not None and n_tokens >= max_new)
    empty = len(text.strip()) == 0

    return {
        "answer_extracted": ans,
        "answer_parse_ok": bool(ans is not None),
        "answer_ok": bool(answer_ok),
        "hash4": bool(hash4),
        "strict_format": bool(strict_format),
        "n_eq": int(n_eq),
        "n_wrong_all": int(n_wrong_all),
        "n_wrong_first": int(n_wrong_first),
        "parseable": bool(n_eq > 0),
        "all_eq_ok": bool(all_eq_ok),
        "first_eq_ok": bool(first_eq_ok),
        "final_supported_last": bool(final_supported_last),
        "final_supported_first": bool(final_supported_first),
        "strict_support": bool(strict_support),
        "first_eq_support": bool(first_eq_support),
        "grounded": bool(grounded),
        "grounded_eq_rate": float(sum(grounded_flags) / n_eq) if n_eq else 0.0,
        "ok_and_strict_support": bool(answer_ok and strict_support),
        "ok_and_first_eq_support": bool(answer_ok and first_eq_support),
        "empty": bool(empty),
        "n_chars": int(len(text)),
        "n_ws_tokens": int(n_ws),
        "n_tokens": (int(n_tokens) if n_tokens is not None else None),
        "truncated": truncated,
        "n_lines": int(n_lines),
        "max_line_repeat": int(max_line_repeat),
        "repeated_line_rate": float(repeated_line_rate),
        "distinct_5gram_ratio": float(distinct_5gram_ratio),
        "max_token_run": int(max_token_run),
    }


def aggregate_cot(metrics_list):
    """Aggregate a list of cot_metrics dicts into rates/means/counts."""
    ms = [m for m in metrics_list if m is not None]
    n = len(ms)
    out = {"n": n}
    for k in BOOL_KEYS:
        vals = [bool(m[k]) for m in ms if m.get(k) is not None]
        out[k] = (sum(1 for v in vals if v) / len(vals)) if vals else None
        out[k + "_count"] = int(sum(1 for v in vals if v)) if vals else 0
    for k in NUM_KEYS:
        vals = [float(m[k]) for m in ms if m.get(k) is not None]
        if vals:
            sv = sorted(vals)
            out[k + "_mean"] = sum(vals) / len(vals)
            out[k + "_max"] = sv[-1]
            out[k + "_min"] = sv[0]
            out[k + "_p95"] = sv[min(len(sv) - 1, int(round(0.95 * (len(sv) - 1))))]
        else:
            out[k + "_mean"] = None
            out[k + "_max"] = None
            out[k + "_min"] = None
            out[k + "_p95"] = None
    return out


# --------------------------------------------------------------------------- stats
def pass_at_k(c, n, k):
    """Unbiased pass@k estimator (same as qwen_rl.eval_accuracy)."""
    kk = min(k, n)
    if n - c < kk:
        return 1.0
    return 1.0 - math.comb(n - c, kk) / math.comb(n, kk)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value (binomial, p=0.5) for discordant counts b,c."""
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(int(b), int(c)) + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvals):
    """Holm-Bonferroni step-down adjusted p-values (same order as input)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[i]))
        running = max(running, val)
        adj[i] = running
    return adj


def bootstrap_paired(base, rl, n_boot=5000, seed=12345):
    """Paired bootstrap of mean(rl - base) over rows (percentile 95% CI)."""
    diffs = [float(r) - float(b) for b, r in zip(base, rl)]
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None, "n_boot": int(n_boot), "seed": int(seed)}
    mean = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(int(n_boot)):
        idx = rng.choices(range(n), k=n)
        boots.append(sum(diffs[i] for i in idx) / n)
    boots.sort()
    lo = boots[int(0.025 * (len(boots) - 1))]
    hi = boots[int(0.975 * (len(boots) - 1))]
    return {"n": n, "mean_diff": mean, "ci_low": lo, "ci_high": hi, "n_boot": int(n_boot), "seed": int(seed)}


def paired_binary(base_oks, rl_oks, n_boot=5000, seed=12345):
    """Paired comparison of two binary correctness vectors (aligned rows)."""
    b_oks = [bool(x) for x in base_oks]
    r_oks = [bool(x) for x in rl_oks]
    if len(b_oks) != len(r_oks):
        raise ValueError("length mismatch: %d vs %d" % (len(b_oks), len(r_oks)))
    n = len(b_oks)
    nb = sum(b_oks)
    nr = sum(r_oks)
    b_only = sum(1 for x, y in zip(b_oks, r_oks) if x and not y)
    rl_only = sum(1 for x, y in zip(b_oks, r_oks) if (not x) and y)
    bs = bootstrap_paired([1.0 if x else 0.0 for x in b_oks], [1.0 if x else 0.0 for x in r_oks], n_boot=n_boot, seed=seed)
    return {
        "n": n,
        "base_correct": int(nb),
        "rl_correct": int(nr),
        "base_acc": (nb / n) if n else None,
        "rl_acc": (nr / n) if n else None,
        "delta_pp": (100.0 * (nr - nb) / n) if n else None,
        "base_only": int(b_only),
        "rl_only": int(rl_only),
        "mcnemar_p": mcnemar_exact(b_only, rl_only),
        "boot_ci_low_pp": (100.0 * bs["ci_low"]) if bs["ci_low"] is not None else None,
        "boot_ci_high_pp": (100.0 * bs["ci_high"]) if bs["ci_high"] is not None else None,
        "boot_n": int(n_boot),
        "boot_seed": int(seed),
    }


def paired_continuous(base_vals, rl_vals, n_boot=5000, seed=12345, scale=100.0):
    """Paired bootstrap for a continuous per-row score (e.g. pass@k in [0,1])."""
    bs = bootstrap_paired(base_vals, rl_vals, n_boot=n_boot, seed=seed)
    n = len(base_vals)
    mb = sum(float(x) for x in base_vals) / n if n else None
    mr = sum(float(x) for x in rl_vals) / n if n else None
    return {
        "n": n,
        "base_mean": mb,
        "rl_mean": mr,
        "mean_diff": bs["mean_diff"],
        "delta_pp": (scale * bs["mean_diff"]) if bs["mean_diff"] is not None else None,
        "ci_low_pp": (scale * bs["ci_low"]) if bs["ci_low"] is not None else None,
        "ci_high_pp": (scale * bs["ci_high"]) if bs["ci_high"] is not None else None,
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def normq(s):
    """Normalise a question string for overlap checks (lowercase, collapse whitespace)."""
    return " ".join(str(s).lower().split())


if __name__ == "__main__":
    # tiny self-check (full selftest lives in qwen_rl_c_report.py --selftest)
    m = cot_metrics(" 12 - 5 = 7\n7 * 7 = 49\n#### 49", "49", "A painter had 12 rooms, 7 hours, painted 5 rooms.")
    assert m["strict_support"] and m["answer_ok"] and m["grounded"], m
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-12
    assert pass_at_k(0, 8, 8) == 0.0 and pass_at_k(8, 8, 8) == 1.0
    print("qwen_rl_c_common selftest OK")

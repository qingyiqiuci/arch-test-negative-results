# -*- coding: utf-8 -*-
"""skill_kv_distill: Skill KV-Cache self-distillation on Qwen2.5-0.5B-Instruct.

CLI:
  prepare  : write frozen skill text + config
  probe    : Phase-0 task gate (Base vs Teacher_KV on candidate test sets; test used ONLY for gate)
  pilot    : Phase-0 single-seed smoke (rollouts -> SFT/KL short train -> eval -> merge check)
  phase1   : 3 seeds x {SFT_hard, SelfDistill_KL}, Base/Teacher eval, OOD, merge
  merge    : build merged HF state dicts for adapters + logit-equivalence check
"""
import argparse
import copy
import json
import os
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skill_kv_common as C  # noqa: E402

OUT = C.ROOT
PROBE_JSON = os.path.join(OUT, "skill_kv_distill_probe.json")
PROBE_LOG = os.path.join(OUT, "skill_kv_distill_probe.log")
SKILL_TXT = os.path.join(OUT, "skill_kv_distill_skill.txt")
CONFIG_JSON = os.path.join(OUT, "skill_kv_distill_config.json")
ROLLOUTS_JSONL = os.path.join(OUT, "skill_kv_distill_rollouts.jsonl")
ROLLOUTS_META = os.path.join(OUT, "skill_kv_distill_rollouts_meta.json")
RUNS_JSON = os.path.join(OUT, "skill_kv_distill_runs.json")
PILOT_JSON = os.path.join(OUT, "skill_kv_distill_pilot.json")
PILOT_LOG = os.path.join(OUT, "skill_kv_distill_pilot.log")
FINAL_LOG = os.path.join(OUT, "skill_kv_distill_final.log")
MERGE_CHECK_JSON = os.path.join(OUT, "skill_kv_distill_merge_check.json")
MERGED_DIR = os.path.join(OUT, "skill_kv_distill_merged")

TASK = "SVAMP"
OOD_TASK = "MultiArith"

DEFAULT_CONFIG = {
    "experiment": "skill_kv_distill",
    "prereg": "skill_kv_distill/skill_kv_distill_prereg.md",
    "model": C.BASE_MODEL,
    "task": TASK,
    "ood_task": OOD_TASK,
    "task_data": {"SVAMP": {"path": C.SVAMP_PATH, "question_field": "question_concat (train & test; = Body + Question)",
                            "gold_field": "Answer", "id_field": "ID", "split": "train 700 / test 300 (test = full test, fixed order)"},
                  "MultiArith": {"path": C.MULTIARITH_PATH, "question_field": "question (stripped)", "gold_field": "final_ans",
                                 "split": "train 420 / test 180 (test = full, fixed order)"},
                  "GSM8K-300": {"path": C.GSM_TRAIN + " ; " + C.GSM_TEST, "question_field": "question",
                                "gold_field": "answer after ####", "split": "train 7473 / test first 300 fixed"},
                  "BBH": {"path": C.BBH_DIR + "/<task>.json", "question_field": "input (stripped)", "gold_field": "target (stripped)",
                          "split": "train = examples[:150] (skill demos + rollout queries); test = examples[150:250] (100, fixed); dev = examples[60:100] used only for lead screening; no test/dev in skill"}},
    "ood_max_new_tokens": 256,
    "skill_style": "lead",
    "eos_token_id": C.EOS, "pad_token_id": C.PAD,
    "generation": {"do_sample": False, "max_new_tokens": C.MAX_NEW_TOKENS, "eos_token_id": C.EOS,
                   "pad_token_id": C.PAD, "stop_on_eos": True, "prompt_is_preformatted_chat_string": True},
    "chat_messages": {"base": [{"role": "system", "content": C.SYSTEM_PROMPT}, {"role": "user", "content": "{question}"}],
                      "teacher": "multi_turn: [{'role':'system','content':SYSTEM_PROMPT+'\\n\\n'+RULES}] + 12 x [{'role':'user','content':demo_question},{'role':'assistant','content':demo_solution}] + [{'role':'user','content':'{question}'}]",
                      "teacher_system_content": C.SYSTEM_PROMPT + "\\n\\n" + C.SKILL_RULES_MT,
                      "add_generation_prompt": True, "tokenize": False,
                      "note": "apply_chat_template(messages, tokenize=False, add_generation_prompt=True); tokenizer.add_special_tokens=False; Qwen2.5 template ends with '<|im_start|>assistant\\n'. Skill KV = teacher-only prefix: teacher system (incl. rules) + worked-example turns, i.e. everything before the final user question. build_teacher_parts()/split_teacher_ids() give prefix/suffix text+ids for WARM KV."},
    "system_prompt": C.SYSTEM_PROMPT,
    "skill_version": C.SKILL_VERSION,
    "skill_format": C.SKILL_FORMAT,
    "skill_source": "task train split only (see skill_source_task); SVAMP/MultiArith/GSM8K = multi-turn worked demos + rules; BBH = system-text rule + worked examples from train[:k]",
    "max_new_tokens": C.MAX_NEW_TOKENS,
    "eval_bs": C.EVAL_BS,
    "rollout_bs": C.ROLLOUT_BS,
    "lora_r": 32,
    "lora_alpha": 64.0,
    "lora_dropout": 0.0,
    "lora_targets": list(C.LORA_TARGETS),
    "dtype": "bfloat16",
    "lora_master_weights": "float32 (autocast bf16 forward; same as lm_qwen_real.py)",
    "optimizer": "AdamW",
    "steps": 300,
    "bs": 4,
    "lr": 0.0003,
    "betas": [0.9, 0.95],
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "lr_schedule": "cosine",
    "warmup_steps": 20,
    "min_lr_ratio": 0.1,
    "kl_type": "forward",
    "kl_temperature": 1.0,
    "kl_lambda": 1.0,
    "sft_loss": "hard-label CE on teacher rollout tokens (EOS included, prompt masked -100)",
    "max_seq_len": 2048,
    "rollout_filter": {"min_completion_tokens": 4, "drop_non_eos_at_limit": False, "drop_duplicate_texts": True},
    "seeds": [0, 1, 2],
    "pilot_steps": 150,
    "judge": "SVAMP/MultiArith/GSM8K: numeric extract_answer + norm_num (lm_qwen_real semantics); BBH: task-shape aware bbh_extract/bbh_norm (True/False, Yes/No, integer, (A)-(F), string)",
}


# --------------------------------------------------------------------------- io helpers
def log_line(msg, path=None):
    print(msg, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def read_json(path, default=None):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def get_tokenizer():
    tok = C.AutoTokenizer.from_pretrained(C.BASE_MODEL, local_files_only=True)
    tok.padding_side = "left"
    return tok


def gpu_name():
    try:
        return torch.cuda.get_device_name(0)
    except Exception:
        return "unknown"


def write_skill_and_config(overrides=None):
    """Write frozen skill text + config; returns (skill_dict, config)."""
    cfg = dict(DEFAULT_CONFIG)
    if overrides:
        cfg.update(overrides)
    skill = C.build_skill(cfg["task"], n_examples=cfg.get("skill_n_examples"), fmt=cfg.get("skill_format"), style=cfg.get("skill_style", "lead"), start=cfg.get("skill_demo_start"))
    stats = C.skill_token_stats(tok=get_tokenizer(), skill=skill)
    skill["token_stats"] = stats
    skill["sha256"] = C.sha256_text(skill["text"])
    with open(SKILL_TXT, "w", encoding="utf-8", newline="\n") as f:
        f.write(skill["text"])
    cfg["skill_sha256"] = skill["sha256"]
    cfg["skill_file"] = "skill_kv_distill_skill.txt"
    cfg["skill_format"] = skill["format"]
    cfg["skill_n_examples"] = skill["n_examples"]
    cfg["skill_tokens"] = stats["skill_tokens_mean"]
    cfg["skill_tokens_min"] = stats["skill_tokens_min"]
    cfg["skill_tokens_max"] = stats["skill_tokens_max"]
    write_json(CONFIG_JSON, cfg)
    return skill, cfg


def load_frozen_config():
    cfg = read_json(CONFIG_JSON)
    if cfg is None:
        raise SystemExit("no config; run prepare/probe first")
    return cfg


def verify_skill_against_config(cfg):
    cur = C.build_skill(cfg["task"], n_examples=cfg.get("skill_n_examples"), fmt=cfg.get("skill_format"), style=cfg.get("skill_style", "lead"), start=cfg.get("skill_demo_start"))
    sha = C.sha256_text(cur["text"])
    if sha != cfg.get("skill_sha256"):
        raise RuntimeError("skill text changed since frozen! current=%s frozen=%s" % (sha, cfg.get("skill_sha256")))
    return cur


# --------------------------------------------------------------------------- probe
def _max_new_for(task):
    return 32 if task.startswith("BBH:") else 256


def _judge_desc(task):
    if task.startswith("BBH:"):
        name = task.split(":", 1)[1]
        if name == "boolean_expressions":
            return "extract_boolean: last \\b(True|False)\\b in generated text (case-insensitive) -> capitalize; gold raw 'True'/'False'; no-answer = wrong; same extractor for Base/Teacher/SFT/KL"
        return "bbh task-shape aware: bbh_extract/bbh_norm for %s" % name
    return "numeric: extract_answer (####/boxed/last number) + norm_num, |pred-gold| <= 1e-4*max(1,|gold|); no-answer = wrong; same extractor for all groups"


def _auto_k_bbh(tok, task, style, start=None):
    """Pick k so skill_tokens is in [512,1500] and closest to 850 (prefer 800-1300); train-only."""
    best = None
    kmax = 71 if style == "mt_short" else 16
    for k in range(2, kmax + 1):
        sk = C.build_skill(task, n_examples=k, style=style, start=start)
        st = C.skill_token_stats(tok, skill=sk)
        m = st["skill_tokens_mean"]
        if m > 1500:
            break
        if st["skill_tokens_min"] < 512 or st["skill_tokens_max"] > 1500:
            continue
        if best is None or abs(m - 850) < abs(best[1] - 850):
            best = (k, m)
    return best[0] if best else 8


def _candidate_block(tok, base_model, task, skill, test_rows, attempts_log, gate_cfg):
    t0 = time.time()
    skill_text = skill["text"]
    stats = C.skill_token_stats(tok, skill=skill)
    leak = C.leakage_report(task, skill_text, demo_questions=C.demo_questions_for(skill))
    n = len(test_rows)
    mn = _max_new_for(task)
    log = lambda m: log_line(m, PROBE_LOG)
    b = C.evaluate_model(base_model, tok, test_rows, teacher=False, task=task, skill=skill, max_new_tokens=mn)
    log("[probe:%s] Base      acc=%.4f (%d/%d) no_ans=%.3f fmt=%.3f mean_tok=%.1f sec=%.1f" % (
        task, b["acc"], b["n_correct"], n, b["no_answer_rate"], b["format_rate"], b["mean_gen_tokens"], b["eval_seconds"]))
    t = C.evaluate_model(base_model, tok, test_rows, teacher=True, task=task, skill=skill, max_new_tokens=mn)
    log("[probe:%s] TeacherKV acc=%.4f (%d/%d) no_ans=%.3f fmt=%.3f mean_tok=%.1f sec=%.1f" % (
        task, t["acc"], t["n_correct"], n, t["no_answer_rate"], t["format_rate"], t["mean_gen_tokens"], t["eval_seconds"]))
    delta_pp = round((t["acc"] - b["acc"]) * 100.0, 3)
    gate = {
        "base_in_range": bool(gate_cfg["base_range"][0] <= b["acc"] <= gate_cfg["base_range"][1]),
        "delta_ge_min_pp": bool(delta_pp >= gate_cfg["min_delta_pp"]),
        "skill_tokens_in_range": bool(gate_cfg["skill_tokens"][0] <= stats["skill_tokens_min"] and stats["skill_tokens_max"] <= gate_cfg["skill_tokens"][1]),
        "no_leakage": bool(leak["ok"]),
    }
    gate["pass"] = bool(all(gate.values()))
    block = {"task": task, "n_test": n, "max_new_tokens": mn, "base_acc": b["acc"], "teacher_acc": t["acc"],
             "delta_pp": delta_pp, "base_n_correct": b["n_correct"], "teacher_n_correct": t["n_correct"],
             "skill_tokens": stats, "leakage": leak, "gate": gate,
             "base": b, "teacher": t, "seconds": round(time.time() - t0, 1)}
    log("[probe:%s] delta=%+.2fpp skill_tokens=%s gate=%s" % (task, delta_pp, stats["skill_tokens"], gate))
    return block


def cmd_probe(args):
    if os.path.exists(PROBE_LOG):
        os.remove(PROBE_LOG)
    tok = get_tokenizer()
    candidates = [x.strip() for x in args.candidates.split(",") if x.strip()]
    probe = read_json(PROBE_JSON, default=None)
    if probe is None:
        probe = {"meta": {"created": C.now_str(), "prereg": "skill_kv_distill_prereg.md",
                          "purpose": "Phase-0 task/skill selection gate (prereg §1.1); test labels used ONLY for this gate",
                          "gpu": gpu_name(), "torch": torch.__version__},
                 "gate_thresholds": {"base_range": list(C.GATE_BASE_RANGE), "min_delta_pp": C.GATE_MIN_DELTA_PP,
                                     "skill_tokens_range": list(C.GATE_SKILL_TOKENS),
                                     "ood_for": dict(C.OOD_FOR, **{"BBH:*": "SVAMP"})},
                 "attempts": [], "candidates": {}, "selected": None}
    probe["meta"]["updated"] = C.now_str()
    fmt = args.skill_format or C.SKILL_FORMAT
    style = args.skill_style or "lead"
    demo_start = args.skill_demo_start
    log_line("=" * 100, PROBE_LOG)
    log_line("[probe] start %s candidates=%s skill_examples=%s skill_format=%s skill_style=%s skill_source=%s demo_start=%s" % (
        C.now_str(), candidates, args.skill_examples, fmt, style, args.skill_source, demo_start), PROBE_LOG)
    base_model = C.load_base_model("cuda")

    for task in candidates:
        skill_task = args.skill_source or task
        n_examples = args.skill_examples
        if task.startswith("BBH:") and n_examples is None:
            n_examples = _auto_k_bbh(tok, skill_task, style, start=demo_start)
            log_line("[probe:%s] auto k=%d (target ~850 skill tokens)" % (task, n_examples), PROBE_LOG)
        skill = C.build_skill(skill_task, n_examples=n_examples, fmt=fmt, style=style, start=demo_start)
        d = C.load_task(task)
        block = _candidate_block(tok, base_model, task, skill, d["test"], probe["attempts"], {
            "base_range": C.GATE_BASE_RANGE, "min_delta_pp": C.GATE_MIN_DELTA_PP, "skill_tokens": C.GATE_SKILL_TOKENS})
        attempt = {"attempt_no": len(probe["attempts"]) + 1, "timestamp": C.now_str(), "task": task,
                   "skill_version": C.SKILL_VERSION, "skill_format": skill["format"], "skill_style": style,
                   "skill_source_task": skill["task"], "n_examples": skill["n_examples"],
                   "demo_start": skill.get("demo_start"), "demo_end": skill.get("demo_end"),
                   "demo_train_indices": [e.get("train_index") for e in skill["examples"]],
                   "skill_sha256": C.sha256_text(skill["text"]), "skill_rules": skill["rules"],
                   "base_system": skill["base_system"],
                   "examples": [{k: e[k] for k in ("example_no", "train_index", "id", "type", "equation", "steps", "gold", "solution") if k in e} for e in skill["examples"]],
                   "skill_text": skill["text"], "base_acc": block["base_acc"], "teacher_acc": block["teacher_acc"],
                   "delta_pp": block["delta_pp"], "skill_tokens": block["skill_tokens"], "leakage": block["leakage"],
                   "gate": block["gate"], "seconds": block["seconds"], "max_new_tokens": block["max_new_tokens"]}
        probe["attempts"].append(attempt)
        probe["candidates"].setdefault(task, {})["latest"] = {k: v for k, v in block.items() if k not in ("base", "teacher")}
        probe["candidates"][task]["latest"]["attempt_no"] = attempt["attempt_no"]
        probe["candidates"][task]["latest"]["per_example"] = {"base": block["base"]["examples"],
                                                               "teacher": block["teacher"]["examples"]}
        probe["candidates"][task]["latest"]["skill_text"] = skill["text"]
        probe["candidates"][task].setdefault("history", []).append(
            {k: attempt[k] for k in ("attempt_no", "timestamp", "skill_format", "skill_style", "skill_source_task",
                                     "n_examples", "skill_sha256", "base_acc", "teacher_acc", "delta_pp", "skill_tokens", "gate")})
        if block["gate"]["pass"] and probe.get("selected") is None:
            ood = C.ood_for(task)
            mn = _max_new_for(task)
            probe["selected"] = {
                "task": task, "ood_task": ood,
                "ood_test_n": len(C.load_task(ood)["test"]),
                "attempt_no": attempt["attempt_no"], "skill_sha256": attempt["skill_sha256"],
                "skill_tokens": block["skill_tokens"], "base_acc": block["base_acc"], "teacher_acc": block["teacher_acc"],
                "delta_pp": block["delta_pp"], "selected_at": C.now_str(),
                "note": "frozen after Phase-0 gate; no further skill edits allowed",
            }
            with open(SKILL_TXT, "w", encoding="utf-8", newline="\n") as f:
                f.write(skill["text"])
            cfg = dict(DEFAULT_CONFIG)
            cfg["task"] = task
            cfg["ood_task"] = ood
            # actual prompt metadata (frozen, must match the construction used for eval/rollouts)
            cfg["system_prompt"] = skill["base_system"]
            if skill["format"] == "multi_turn":
                cfg["chat_messages"] = {
                    "base": [{"role": "system", "content": skill["base_system"]}, {"role": "user", "content": "{question}"}],
                    "teacher": "multi_turn: [{'role':'system','content':base_system}] + %d x [{'role':'user','content':demo_question},{'role':'assistant','content':demo_answer}] + [{'role':'user','content':'{question}'}]" % skill["n_examples"],
                    "teacher_system_content": skill["base_system"],
                    "demo_assistant_content_examples": [m["content"] for m in skill["messages"] if m["role"] == "assistant"][:3],
                    "add_generation_prompt": True, "tokenize": False,
                    "note": "apply_chat_template(messages, tokenize=False, add_generation_prompt=True); tokenizer.add_special_tokens=False; token_ids = tok(prompt, add_special_tokens=False)['input_ids']. Skill KV span = everything before the final user turn (see build_teacher_parts/split_teacher_ids)."}
            else:
                cfg["chat_messages"] = {
                    "base": [{"role": "system", "content": skill["base_system"]}, {"role": "user", "content": "{question}"}],
                    "teacher": [{"role": "system", "content": skill["base_system"] + "\\n\\n<SKILL_TEXT>"}, {"role": "user", "content": "{question}"}],
                    "add_generation_prompt": True, "tokenize": False}
            cfg["skill_format"] = skill["format"]
            cfg["skill_style"] = style
            cfg["skill_sha256"] = attempt["skill_sha256"]
            cfg["skill_n_examples"] = skill["n_examples"]
            cfg["skill_tokens"] = block["skill_tokens"]["skill_tokens_mean"]
            cfg["skill_tokens_min"] = block["skill_tokens"]["skill_tokens_min"]
            cfg["skill_tokens_max"] = block["skill_tokens"]["skill_tokens_max"]
            cfg["skill_file"] = "skill_kv_distill_skill.txt"
            if style == "mt_short":
                cfg["skill_demo_start"] = skill.get("demo_start", 0)
                cfg["skill_demo_end"] = skill.get("demo_end", skill["n_examples"])
                cfg["skill_demo_train_indices"] = [e.get("train_index") for e in skill["examples"]]
                cfg["skill_source"] = "%s train split only: multi-turn chat demos train[%d:%d] (%d demos; train[0] excluded because it is a near-duplicate of test[85]); assistant turns contain ONLY 'Answer: <target>'; system = SYS format instruction, NO rules text; no test/dev content" % (
                    skill["task"], cfg["skill_demo_start"], cfg["skill_demo_end"], skill["n_examples"])
            else:
                cfg["skill_source"] = "%s train split only: %s (style=%s, k=%d); no test/dev content" % (
                    skill["task"], "system-text rule + worked examples" if skill["format"] == "system_text" else "multi-turn worked demos + rules",
                    style, skill["n_examples"])
            cfg["max_new_tokens"] = mn
            cfg["ood_max_new_tokens"] = 256
            cfg["judge"] = _judge_desc(task)
            cfg["eval_bs"] = C.EVAL_BS
            cfg["rollout_bs"] = C.ROLLOUT_BS
            if task.startswith("BBH:"):
                cfg["rollout_filter"] = {"min_completion_tokens": 2, "drop_non_eos_at_limit": False,
                                         "drop_duplicate_texts": False,
                                         "note": "BBH answers are short (e.g. 'Answer: True'); do NOT dedupe (binary answers would be biased); min length 2 (1 content token + EOS)"}
            cfg["generation"] = {"do_sample": False, "max_new_tokens": mn, "ood_max_new_tokens": 256,
                                 "eos_token_id": C.EOS, "pad_token_id": C.PAD, "stop_on_eos": True,
                                 "prompt_is_preformatted_chat_string": True}
            cfg["test_questions"] = "%s test (n=%d), fixed order; use skill_kv_common.load_test_questions()" % (task, len(d["test"]))
            cfg["ood_questions"] = "%s test (n=%d), fixed order; use load_test_questions(ood=True)" % (ood, len(C.load_task(ood)["test"]))
            cfg["frozen_at"] = C.now_str()
            cfg["frozen_after_probe_attempt"] = attempt["attempt_no"]
            write_json(CONFIG_JSON, cfg)
            attempt["skill_text_path"] = SKILL_TXT
            log_line("[probe] SELECTED task=%s ood=%s (attempt %d)" % (task, ood, attempt["attempt_no"]), PROBE_LOG)
        write_json(PROBE_JSON, probe)
        if probe.get("selected") is not None and args.stop_on_first:
            break
    log_line("[probe] done %s selected=%s" % (C.now_str(), (probe.get("selected") or {}).get("task")), PROBE_LOG)
    del base_model
    torch.cuda.empty_cache()
    return probe


# --------------------------------------------------------------------------- rollouts
def _skill_for_selected(cfg):
    verify_skill_against_config(cfg)
    return C.build_skill(cfg["task"], n_examples=cfg.get("skill_n_examples"), fmt=cfg.get("skill_format"), style=cfg.get("skill_style", "lead"), start=cfg.get("skill_demo_start"))


def generate_rollouts(tok, cfg, force=False):
    """Teacher_KV greedy rollouts on ALL target-task train queries (no gold used)."""
    skill = _skill_for_selected(cfg)
    d = C.load_task(cfg["task"])
    tr = d["train"]
    meta = read_json(ROLLOUTS_META)
    if (not force) and os.path.exists(ROLLOUTS_JSONL) and meta and meta.get("skill_sha256") == cfg["skill_sha256"] \
            and meta.get("n_questions") == len(tr):
        log_line("[rollout] reusing existing rollouts (%d queries, skill_sha match)" % len(tr))
        rows = []
        with open(ROLLOUTS_JSONL, encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
        return rows, meta
    log_line("[rollout] generating Teacher_KV greedy rollouts on %d train queries (max_new=%d, bs=%d) ..." % (
        len(tr), cfg["max_new_tokens"], cfg["rollout_bs"]))
    t0 = time.time()
    teacher = C.load_base_model("cuda")
    torch.cuda.reset_peak_memory_stats("cuda")
    prompts = [C.build_teacher_prompt(tok, r["question"], skill) for r in tr]
    gens = C.generate_texts(teacher, tok, prompts, max_new_tokens=cfg["max_new_tokens"], bs=cfg["rollout_bs"])
    peak = torch.cuda.max_memory_allocated("cuda") / 2 ** 20
    del teacher
    torch.cuda.empty_cache()
    rows = []
    seen_text = {}
    for i, (r, g) in enumerate(zip(tr, gens)):
        text = g["text"]
        cids = g["ids"]
        n_tok = len(cids)
        is_bbh = cfg["task"].startswith("BBH:")
        bbh_name = cfg["task"].split(":", 1)[1] if is_bbh else None
        pred = C.bbh_extract(bbh_name, text) if is_bbh else C.extract_answer(text)
        has_marker = "####" in text
        fmt_ok = (pred is not None) if is_bbh else bool(has_marker and pred is not None)
        reason = None
        if n_tok < cfg["rollout_filter"]["min_completion_tokens"]:
            reason = "too_short"
        elif not text.strip():
            reason = "empty"
        elif cfg["rollout_filter"].get("drop_duplicate_texts") and text in seen_text:
            reason = "duplicate_text"
        keep = reason is None
        if keep:
            seen_text[text] = i
        rows.append({"idx": i, "id": r["id"], "question": r["question"], "question_sha256": C.sha256_text(r["question"]),
                     "teacher_prompt_tokens": len(C.prompt_ids(tok, prompts[i])),
                     "base_prompt_tokens": len(C.prompt_ids(tok, C.build_base_prompt(tok, r["question"], skill))),
                     "completion_text": text, "completion_ids": cids, "n_completion_tokens": n_tok,
                     "has_eos": g["has_eos"], "truncated": g["truncated"], "has_####": has_marker,
                     "has_answer": pred is not None, "extracted_answer": pred, "format_ok": fmt_ok,
                     "keep": keep, "filter_reason": reason})
    kept = [r for r in rows if r["keep"]]
    meta = {"created": C.now_str(), "task": cfg["task"], "split": "train", "n_questions": len(tr),
            "n_kept": len(kept), "n_filtered": len(rows) - len(kept),
            "filter_reasons": dict(C.collections.Counter(r["filter_reason"] for r in rows if not r["keep"])),
            "filter_rule": cfg["rollout_filter"], "skill_sha256": cfg["skill_sha256"],
            "rollout_filter_uses_gold": False, "teacher_greedy": True,
            "max_new_tokens": cfg["max_new_tokens"], "rollout_bs": cfg["rollout_bs"],
            "rollout_seconds": round(time.time() - t0, 1), "peak_alloc_MiB": round(peak, 1),
            "mean_completion_tokens": round(sum(r["n_completion_tokens"] for r in kept) / max(1, len(kept)), 1),
            "mean_completion_tokens_all": round(sum(r["n_completion_tokens"] for r in rows) / max(1, len(rows)), 1),
            "has_marker_rate": round(sum(int(r["has_####"]) for r in kept) / max(1, len(kept)), 4),
            "has_answer_rate": round(sum(int(r["has_answer"]) for r in kept) / max(1, len(kept)), 4),
            "format_ok_rate": round(sum(int(r["format_ok"]) for r in kept) / max(1, len(kept)), 4),
            "format_ok_definition": ("extractable answer (BBH judge)" if cfg["task"].startswith("BBH:") else "has #### and extractable answer"),
            "answer_accuracy_on_rollouts_diagnostic_only": round(sum(int(r["extracted_answer"] is not None and ((C.bbh_norm(cfg["task"].split(":", 1)[1], r["extracted_answer"]) == C.bbh_norm(cfg["task"].split(":", 1)[1], tr[r["idx"]]["gold"])) if cfg["task"].startswith("BBH:") else C.is_correct(r["completion_text"], tr[r["idx"]]["gold"]))) for r in kept) / max(1, len(kept)), 4),
            "has_eos_rate": round(sum(int(r["has_eos"]) for r in kept) / max(1, len(kept)), 4),
            "truncated_rate": round(sum(int(r["truncated"]) for r in kept) / max(1, len(kept)), 4),
            "leakage": C.check_rollout_leakage(rows, cfg["task"]),
            "question_sha256_stream": C.sha256_text("\n".join(r["question_sha256"] for r in rows)),
            "kept_idx_hash": C.sha256_text(",".join(str(r["idx"]) for r in kept))}
    tmp = ROLLOUTS_JSONL + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, ROLLOUTS_JSONL)
    write_json(ROLLOUTS_META, meta)
    log_line("[rollout] done %.1fs kept=%d/%d mean_tok=%.1f format_ok=%.3f has_eos=%.3f peak=%.0fMiB" % (
        meta["rollout_seconds"], meta["n_kept"], meta["n_questions"], meta["mean_completion_tokens"],
        meta["format_ok_rate"], meta["has_eos_rate"], meta["peak_alloc_MiB"]))
    return rows, meta


def load_examples_for_training(tok, cfg, rows):
    """Kept rollouts with base/teacher prompt ids precomputed (same list/order for SFT and KL)."""
    skill = _skill_for_selected(cfg)
    exs = []
    for r in rows:
        if not r["keep"]:
            continue
        bp = C.build_base_prompt(tok, r["question"], skill)
        tp = C.build_teacher_prompt(tok, r["question"], skill)
        exs.append({"idx": r["idx"], "id": r["id"], "question": r["question"],
                    "base_prompt_ids": tok(bp, add_special_tokens=False)["input_ids"],
                    "teacher_prompt_ids": tok(tp, add_special_tokens=False)["input_ids"],
                    "completion_ids": list(r["completion_ids"]), "completion_text": r["completion_text"]})
    return exs


# --------------------------------------------------------------------------- merge check helpers
def _logits_for_prompts(model, tok, prompts, device="cuda"):
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(input_ids=ids, use_cache=False).logits[0, -64:, :].float()
            out.append(z.detach().cpu())
    return out


def merge_check_for(adapter_path, merged_path, seed, cfg, tok, limit_examples=None):
    """Compare LoRA-model logits vs merged-weight logits on fixed test prompts (no labels used)."""
    te = C.load_task(cfg["task"])["test"]
    qs = [te[i]["question"] for i in ([0, 1, 2, 3] if limit_examples is None else range(limit_examples))]
    skill = _skill_for_selected(cfg)
    prompts = [C.build_base_prompt(tok, q, skill) for q in qs]
    lora = C.load_lora_model(adapter_path, seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    merged = C.load_merged_model(merged_path)
    zl = _logits_for_prompts(lora, tok, prompts)
    zm = _logits_for_prompts(merged, tok, prompts)
    max_abs, mean_abs, top1_match, top1_tot = 0.0, 0.0, 0, 0
    for a, b in zip(zl, zm):
        d = (a - b).abs()
        max_abs = max(max_abs, float(d.max()))
        mean_abs += float(d.mean()) / len(zl)
        top1_match += int((a.argmax(-1) == b.argmax(-1)).sum())
        top1_tot += a.shape[0]
    del lora, merged
    torch.cuda.empty_cache()
    res = {"seed": seed, "adapter": os.path.basename(adapter_path), "merged": os.path.basename(merged_path),
           "n_prompts": len(prompts), "positions_compared": "last 64 per prompt",
           "logit_max_abs_diff": round(max_abs, 6), "logit_mean_abs_diff": round(mean_abs, 8),
           "argmax_agreement": round(top1_match / max(1, top1_tot), 6),
           "tolerance": {"max_abs_diff": 0.15, "argmax_agreement": 1.0},
           "pass": bool(max_abs <= 0.15 and top1_match == top1_tot)}
    return res


def _task_pred(task, text):
    if task.startswith("BBH:"):
        return C.bbh_extract(task.split(":", 1)[1], text)
    return C.extract_answer(text)


def _task_correct(task, text, gold):
    if task.startswith("BBH:"):
        return C.bbh_is_correct(task.split(":", 1)[1], text, gold)
    return C.is_correct(text, gold)


def merge_functional_for(adapter_path, merged_path, seed, cfg, tok, n_prompts=16):
    """Functional merge equivalence (lead decision after timer/runner diagnosis).

    The merge formula is exact in state_dict space: merged target weights == bf16(fp32(W) + (alpha/r)*B@A)
    (168/168 targets; checked in save_merged_state / auditor / timer). LoRA-vs-merged logits differ only by
    bf16 rounding of the stored W_eff vs the bf16 autocast LoRA path, so the PASS criteria are functional:
      - last-token top-1 agreement == 100%
      - greedy generated token ids identical on all fixed test prompts
      - extracted pred and correctness identical on all fixed test prompts
    Per-position last-64 logits max|Δ| / mean|Δ| and last-token max|Δ| are reported for information only
    (not a hard threshold).
    """
    te = C.load_task(cfg["task"])["test"]
    qs = [te[i]["question"] for i in range(min(n_prompts, len(te)))]
    golds = [te[i]["gold"] for i in range(min(n_prompts, len(te)))]
    skill = _skill_for_selected(cfg)
    prompts = [C.build_base_prompt(tok, q, skill) for q in qs]
    lora = C.load_lora_model(adapter_path, seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    merged = C.load_merged_model(merged_path)
    last_l, last_m, win_l, win_m = [], [], [], []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], dtype=torch.long, device="cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                zl = lora(input_ids=ids, use_cache=False).logits[0].float().cpu()
                zm = merged(input_ids=ids, use_cache=False).logits[0].float().cpu()
            last_l.append(zl[-1])
            last_m.append(zm[-1])
            win_l.append(zl[-64:])
            win_m.append(zm[-64:])
    last_max = max(float((a - b).abs().max()) for a, b in zip(last_l, last_m))
    last_mean = sum(float((a - b).abs().mean()) for a, b in zip(last_l, last_m)) / len(last_l)
    win_max = max(float((a - b).abs().max()) for a, b in zip(win_l, win_m))
    win_mean = sum(float((a - b).abs().mean()) for a, b in zip(win_l, win_m)) / len(win_l)
    last_top1 = sum(int(a.argmax() == b.argmax()) for a, b in zip(last_l, last_m))

    gl = C.generate_texts(lora, tok, prompts, max_new_tokens=cfg["max_new_tokens"], bs=cfg["eval_bs"])
    gm = C.generate_texts(merged, tok, prompts, max_new_tokens=cfg["max_new_tokens"], bs=cfg["eval_bs"])
    tok_agree = sum(int(a["ids"] == b["ids"]) for a, b in zip(gl, gm))
    pred_agree = 0
    corr_agree = 0
    for a, b, g in zip(gl, gm, golds):
        pa, pb = _task_pred(cfg["task"], a["text"]), _task_pred(cfg["task"], b["text"])
        ca, cb = _task_correct(cfg["task"], a["text"], g), _task_correct(cfg["task"], b["text"], g)
        pred_agree += int(pa == pb)
        corr_agree += int(ca == cb)
    n = len(prompts)
    res = {"seed": seed, "adapter": os.path.basename(adapter_path), "merged": os.path.basename(merged_path),
           "n_prompts": n, "prompt_source": "first %d rows of %s test (fixed order)" % (n, cfg["task"]),
           "last_token_logit_max_abs_diff": round(last_max, 6),
           "last_token_logit_mean_abs_diff": round(last_mean, 8),
           "last64_logit_max_abs_diff_info_only": round(win_max, 6),
           "last64_logit_mean_abs_diff_info_only": round(win_mean, 8),
           "last_token_top1_agreement": "%d/%d" % (last_top1, n), "last_token_top1_agree_rate": round(last_top1 / n, 6),
           "greedy_token_ids_agree": "%d/%d" % (tok_agree, n), "greedy_token_ids_agree_rate": round(tok_agree / n, 6),
           "pred_agree": "%d/%d" % (pred_agree, n), "correct_agree": "%d/%d" % (corr_agree, n),
           "lora_predictions": [{"text": a["text"], "ids": a["ids"], "pred": _task_pred(cfg["task"], a["text"]),
                                 "correct": bool(_task_correct(cfg["task"], a["text"], g))} for a, g in zip(gl, golds)],
           "merged_predictions": [{"text": b["text"], "ids": b["ids"], "pred": _task_pred(cfg["task"], b["text"]),
                                   "correct": bool(_task_correct(cfg["task"], b["text"], g))} for b, g in zip(gm, golds)],
           "pass_criteria": "last_token_top1 100% AND greedy token ids 100% identical AND pred 100% identical AND correct 100% identical",
           "pass": bool(last_top1 == n and tok_agree == n and pred_agree == n and corr_agree == n),
           "note": "merge formula W_eff = W + (alpha/r)*B@A in fp32 then stored bf16; per-position logits differences are bf16 rounding only (info, no hard threshold)."}
    del lora, merged
    torch.cuda.empty_cache()
    return res


def save_merged_all(cfg, tok, groups=("KL", "SFT"), seed_list=(0, 1, 2), write_check=True, log=print):
    os.makedirs(MERGED_DIR, exist_ok=True)
    checks = read_json(MERGE_CHECK_JSON, default={"checks": []})
    checks["meta"] = {"updated": C.now_str(), "merged_dir": MERGED_DIR,
                      "merged_format": "full HF state_dict (all base keys, bf16); load: base.from_pretrained + load_state_dict(strict=True)",
                      "merge_formula": "W_eff = W + (alpha/r) * B @ A computed in fp32, stored bf16",
                      "adapter_format": "LoRA state_dict only (lora_A/lora_B, fp32 master weights)"}
    for group in groups:
        for seed in seed_list:
            ap = os.path.join(OUT, "skill_kv_distill_ckpt_%s_s%d.pt" % (group, seed))
            mp = os.path.join(MERGED_DIR, "%s_s%d.pt" % (group, seed))
            if not os.path.exists(ap):
                log("[merge] skip %s s%d: no adapter" % (group, seed))
                continue
            t0 = time.time()
            C.save_merged_state(ap, mp, seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            log("[merge] saved %s (%.1f MB) in %.1fs" % (os.path.basename(mp), os.path.getsize(mp) / 2 ** 20, time.time() - t0))
            if write_check:
                chk = merge_check_for(ap, mp, seed, cfg, tok)
                chk["group"] = group
                checks["checks"] = [c for c in checks["checks"] if not (c.get("group") == group and c.get("seed") == seed)]
                checks["checks"].append(chk)
                write_json(MERGE_CHECK_JSON, checks)
                log("[merge] check %s s%d: max_abs=%.6f argmax_agree=%.4f pass=%s" % (
                    group, seed, chk["logit_max_abs_diff"], chk["argmax_agreement"], chk["pass"]))
    return checks


# --------------------------------------------------------------------------- pilot
def cmd_pilot(args):
    if os.path.exists(PILOT_LOG):
        os.remove(PILOT_LOG)
    llog = lambda m: log_line(m, PILOT_LOG)
    cfg = load_frozen_config()
    seed = 0
    steps = args.steps if args.steps else cfg.get("pilot_steps", cfg["steps"] // 2)
    cfg_run = dict(cfg)
    cfg_run["steps"] = steps
    tok = get_tokenizer()
    llog("=" * 100)
    llog("[pilot] start %s seed=%d steps=%d kl=%s bs=%d lr=%g lora_r=%d alpha=%g" % (
        C.now_str(), seed, steps, cfg["kl_type"], cfg["bs"], cfg["lr"], cfg["lora_r"], cfg["lora_alpha"]))
    rows, rmeta = generate_rollouts(tok, cfg)
    exs = load_examples_for_training(tok, cfg, rows)
    llog("[pilot] kept examples=%d; completion mean_tok=%.1f" % (len(exs), rmeta["mean_completion_tokens"]))

    d = C.load_task(cfg["task"])
    ood = C.load_task(cfg["ood_task"])
    test_rows, ood_rows = d["test"], ood["test"]
    _skill_pilot = _skill_for_selected(cfg)
    base_prompts = [C.build_base_prompt(tok, r["question"], _skill_pilot) for r in test_rows]
    llog("[pilot] test=%s n=%d prompt_tokens(mean)=%.1f | ood=%s n=%d" % (
        cfg["task"], len(test_rows), sum(len(C.prompt_ids(tok, p)) for p in base_prompts) / len(base_prompts),
        cfg["ood_task"], len(ood_rows)))

    # OOD prompt = OOD task's own base prompt (math SYSTEM_PROMPT), NO Skill KV (prereg §1.1)
    ood_skill = C.ood_base_skill(cfg["ood_task"])
    # shared teacher model for KL training
    teacher = C.load_base_model("cuda")
    batches = C.make_batch_indices(len(exs), steps, cfg["bs"], seed)
    order_hash = C.batch_stream_hash(batches)
    diags, evals = {}, {}
    peak_overall = 0.0
    for group in ("SFT", "KL"):
        torch.cuda.reset_peak_memory_stats("cuda")
        diag = C.train_group(group, exs, batches, seed, cfg_run, tok, OUT, teacher=teacher, log=llog)
        diag["adapter_path"] = os.path.join(OUT, "skill_kv_distill_pilot_ckpt_%s_s%d.pt" % (group, seed))
        os.replace(os.path.join(OUT, "skill_kv_distill_ckpt_%s_s%d.pt" % (group, seed)), diag["adapter_path"])
        diags[group] = diag
        peak_overall = max(peak_overall, diag["peak_alloc_MiB"])
        llog("[pilot] %s s%d done: train=%.1fs loss %.4f->%.4f gnorm_max=%.2f peak_alloc=%.0fMiB nan=%s" % (
            group, seed, diag["train_seconds"], diag["loss_first"], diag["loss_last"], diag["grad_norm_max"],
            diag["peak_alloc_MiB"], diag["nan_or_inf"]))
        m = C.load_lora_model(diag["adapter_path"], seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
        ev = C.evaluate_model(m, tok, test_rows, teacher=False, task=cfg["task"], skill=_skill_pilot,
                              max_new_tokens=cfg["max_new_tokens"])
        oe = C.evaluate_model(m, tok, ood_rows, teacher=False, task=cfg["ood_task"], skill=ood_skill,
                              max_new_tokens=cfg["ood_max_new_tokens"])
        evals[group] = {"test": ev, "ood": oe}
        llog("[pilot] %s s%d TEST acc=%.4f (%d/%d) | OOD(%s) acc=%.4f (%d/%d) no_ans=%.3f mean_tok=%.1f" % (
            group, seed, ev["acc"], ev["n_correct"], ev["n_total"], cfg["ood_task"], oe["acc"], oe["n_correct"],
            oe["n_total"], oe["no_answer_rate"], oe["mean_gen_tokens"]))
        del m
        torch.cuda.empty_cache()
    del teacher
    torch.cuda.empty_cache()
    # Base / Teacher eval on test + Base OOD (no skill; Teacher OOD == Base OOD same weights/prompts)
    bm = C.load_base_model("cuda")
    base_ev = C.evaluate_model(bm, tok, test_rows, teacher=False, task=cfg["task"], skill=_skill_pilot,
                               max_new_tokens=cfg["max_new_tokens"])
    teacher_ev = C.evaluate_model(bm, tok, test_rows, teacher=True, task=cfg["task"], skill=_skill_pilot,
                                  max_new_tokens=cfg["max_new_tokens"])
    base_ood = C.evaluate_model(bm, tok, ood_rows, teacher=False, task=cfg["ood_task"], skill=ood_skill,
                                max_new_tokens=cfg["ood_max_new_tokens"])
    teacher_ood = C.evaluate_model(bm, tok, ood_rows, teacher=False, task=cfg["ood_task"], skill=ood_skill,
                                   max_new_tokens=cfg["ood_max_new_tokens"])
    llog("[pilot] Base TEST acc=%.4f | TeacherKV TEST acc=%.4f | delta=%.2fpp" % (
        base_ev["acc"], teacher_ev["acc"], (teacher_ev["acc"] - base_ev["acc"]) * 100))
    llog("[pilot] Base OOD(%s) acc=%.4f (%d/%d) no_ans=%.3f mean_tok=%.1f | Teacher(no skill) OOD=%.4f (identical=%s)" % (
        cfg["ood_task"], base_ood["acc"], base_ood["n_correct"], base_ood["n_total"], base_ood["no_answer_rate"],
        base_ood["mean_gen_tokens"], teacher_ood["acc"], base_ood["acc"] == teacher_ood["acc"]))
    for g, ev in evals.items():
        ev["test"]["delta_vs_base_pp"] = round((ev["test"]["acc"] - base_ev["acc"]) * 100, 2)
        ev["test"]["recovery"] = round((ev["test"]["acc"] - base_ev["acc"]) / max(1e-9, teacher_ev["acc"] - base_ev["acc"]), 4)
        ev["ood"]["ood_drop_pp"] = round((base_ood["acc"] - ev["ood"]["acc"]) * 100, 2)

    # merge checks for both groups (raw logits check kept as-is + functional greedy/pred equivalence)
    torch.cuda.reset_peak_memory_stats("cuda")
    os.makedirs(MERGED_DIR, exist_ok=True)
    mchk, fchk, merged_evals = {}, {}, {}
    for group in ("KL", "SFT"):
        ap = diags[group]["adapter_path"]
        mp = os.path.join(MERGED_DIR, "PILOT_%s_s0.pt" % group)
        C.save_merged_state(ap, mp, seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
        raw = merge_check_for(ap, mp, seed, cfg, tok)
        raw["group"] = group + "_pilot"
        raw["merged_path"] = mp
        fun = merge_functional_for(ap, mp, seed, cfg, tok)
        fun["group"] = group + "_pilot"
        fun["merged_path"] = mp
        mm = C.load_merged_model(mp)
        mev = C.evaluate_model(mm, tok, test_rows, teacher=False, task=cfg["task"], skill=_skill_pilot,
                               max_new_tokens=cfg["max_new_tokens"])
        moev = C.evaluate_model(mm, tok, ood_rows, teacher=False, task=cfg["ood_task"], skill=ood_skill,
                                max_new_tokens=cfg["ood_max_new_tokens"])
        del mm
        torch.cuda.empty_cache()
        raw["merged_test_acc"] = mev["acc"]
        raw["lora_test_acc"] = evals[group]["test"]["acc"]
        raw["merged_ood_acc"] = moev["acc"]
        raw["lora_ood_acc"] = evals[group]["ood"]["acc"]
        raw["prediction_agreement_test"] = round(sum(int(a["correct"] == b["correct"] and a["pred"] == b["pred"]) for a, b in zip(mev["examples"], evals[group]["test"]["examples"])) / len(mev["examples"]), 4)
        raw["prediction_agreement_ood"] = round(sum(int(a["correct"] == b["correct"] and a["pred"] == b["pred"]) for a, b in zip(moev["examples"], evals[group]["ood"]["examples"])) / len(moev["examples"]), 4)
        mchk[group] = raw
        fchk[group] = fun
        merged_evals[group] = {"test": mev, "ood": moev}
        llog("[pilot] %s merge raw: last64_max=%.4f argmax_agree=%.4f pass(0.15)=%s | functional: last_top1=%s greedy_ids=%s pred=%s pass=%s | merged test=%.4f ood=%.4f | pred agree test=%.4f ood=%.4f" % (
            group, raw["logit_max_abs_diff"], raw["argmax_agreement"], raw["pass"], fun["last_token_top1_agreement"],
            fun["greedy_token_ids_agree"], fun["pred_agree"], fun["pass"], mev["acc"], moev["acc"],
            raw["prediction_agreement_test"], raw["prediction_agreement_ood"]))
    del bm
    torch.cuda.empty_cache()
    nvidia = None
    try:
        import subprocess
        nvidia = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        pass
    kl_ood_drop = round((base_ood["acc"] - evals["KL"]["ood"]["acc"]) * 100, 2)
    sft_ood_drop = round((base_ood["acc"] - evals["SFT"]["ood"]["acc"]) * 100, 2)
    out = {"meta": {"timestamp": C.now_str(), "purpose": "Phase-0 single-seed smoke; NOT formal H1-H3 evidence",
                    "prereg": "skill_kv_distill_prereg.md", "gpu": gpu_name(), "nvidia_smi_after": nvidia,
                    "demo_selection": "Skill demos = train[1:30] (train[0] excluded: near-duplicate of test[85]; erratum)",},
           "config": cfg_run, "skill": {"sha256": cfg["skill_sha256"], "n_examples": cfg["skill_n_examples"],
                                        "skill_tokens": cfg["skill_tokens"], "skill_tokens_min": cfg["skill_tokens_min"],
                                        "skill_tokens_max": cfg["skill_tokens_max"], "text": _skill_pilot["text"],
                                        "format": _skill_pilot["format"], "base_system": _skill_pilot["base_system"],
                                        "demo_start": _skill_pilot.get("demo_start"), "demo_end": _skill_pilot.get("demo_end"),
                                        "demo_train_indices": [e.get("train_index") for e in _skill_pilot["examples"]]},
           "rollouts": {k: v for k, v in rmeta.items() if k not in ("question_sha256_stream",)},
           "data_order_hash": order_hash, "data_order_hash_identical_SFT_KL": diags["SFT"]["data_order_hash"] == diags["KL"]["data_order_hash"],
           "init_hash_identical_SFT_KL": diags["SFT"]["init_hash"] == diags["KL"]["init_hash"],
           "teacher": {"test": teacher_ev, "ood": teacher_ood, "ood_note": "Teacher OOD = base weights, NO Skill; same prompts as Base OOD; identical to base.ood"},
           "base": {"test": base_ev, "ood": base_ood},
           "SFT": {"train": diags["SFT"], "test": evals["SFT"]["test"], "ood": evals["SFT"]["ood"], "merged": merged_evals["SFT"]},
           "KL": {"train": diags["KL"], "test": evals["KL"]["test"], "ood": evals["KL"]["ood"], "merged": merged_evals["KL"]},
           "merge_check_raw": mchk, "merge_functional": fchk,
           "derived": {"base_test": base_ev["acc"], "teacher_test": teacher_ev["acc"], "base_ood": base_ood["acc"],
                       "SFT_test": evals["SFT"]["test"]["acc"], "KL_test": evals["KL"]["test"]["acc"],
                       "SFT_recovery": round((evals["SFT"]["test"]["acc"] - base_ev["acc"]) / max(1e-9, teacher_ev["acc"] - base_ev["acc"]), 4),
                       "KL_recovery": round((evals["KL"]["test"]["acc"] - base_ev["acc"]) / max(1e-9, teacher_ev["acc"] - base_ev["acc"]), 4),
                       "SFT_ood": evals["SFT"]["ood"]["acc"], "KL_ood": evals["KL"]["ood"]["acc"],
                       "SFT_ood_drop_pp": sft_ood_drop, "KL_ood_drop_pp": kl_ood_drop,
                       "ood_drop_KL_minus_SFT_pp": round(kl_ood_drop - sft_ood_drop, 2),
                       "test_minus_SFT_pp": round((evals["KL"]["test"]["acc"] - evals["SFT"]["test"]["acc"]) * 100, 2)},
           "memory": {"peak_alloc_MiB_max_over_training": round(peak_overall, 1), "limit_MiB": 12288,
                      "within_12GB": bool(peak_overall <= 12288)},
           "sanity": {"no_nan": not (diags["SFT"]["nan_or_inf"] or diags["KL"]["nan_or_inf"]),
                      "rollout_leakage_ok": rmeta["leakage"]["ok"],
                      "merge_raw_logits_0.15_pass": bool(mchk["KL"]["pass"] and mchk["SFT"]["pass"]),
                      "merge_functional_pass": bool(fchk["KL"]["pass"] and fchk["SFT"]["pass"]),
                      "within_12GB": bool(peak_overall <= 12288),
                      "same_data_order": diags["SFT"]["data_order_hash"] == diags["KL"]["data_order_hash"],
                      "same_init": diags["SFT"]["init_hash"] == diags["KL"]["init_hash"]}}
    write_json(PILOT_JSON, out)
    llog("[pilot] SUMMARY base=%.4f teacher=%.4f SFT=%.4f(rec %.3f) KL=%.4f(rec %.3f) | OOD base=%.4f SFT=%.4f(drop %.1f) KL=%.4f(drop %.1f) | peak=%.0fMiB | sanity=%s" % (
        base_ev["acc"], teacher_ev["acc"], evals["SFT"]["test"]["acc"], out["derived"]["SFT_recovery"],
        evals["KL"]["test"]["acc"], out["derived"]["KL_recovery"], base_ood["acc"], evals["SFT"]["ood"]["acc"],
        sft_ood_drop, evals["KL"]["ood"]["acc"], kl_ood_drop, peak_overall, out["sanity"]))
    llog("[pilot] done %s" % C.now_str())
    return out


# --------------------------------------------------------------------------- phase 1
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_block_short(ev):
    return {k: ev[k] for k in ("acc", "n_correct", "n_total", "no_answer_rate", "format_rate",
                               "mean_gen_tokens", "n_truncated", "eval_seconds")}


def _eval_from_examples(task, examples, note=""):
    """Rebuild an eval block from stored per-example predictions (reuse of deterministic Base/Teacher eval)."""
    n = len(examples)
    nc = sum(int(e.get("correct", 0)) for e in examples)
    no = sum(int(not e.get("has_answer", False)) for e in examples)
    nf = sum(int(e.get("format_ok", False)) for e in examples)
    return {"acc": round(nc / n, 6) if n else 0.0, "n_correct": nc, "n_total": n,
            "no_answer_rate": round(no / n, 6) if n else 0.0,
            "format_rate": round(nf / n, 6) if n else 0.0,
            "mean_gen_tokens": round(sum(int(e.get("n_gen_tokens", 0)) for e in examples) / n, 2) if n else 0.0,
            "n_truncated": sum(int(e.get("truncated", False)) for e in examples),
            "judge": _judge_desc(task), "examples": examples, "reused": True, "reuse_note": note}


def cmd_phase1(args):
    if os.path.exists(FINAL_LOG):
        os.remove(FINAL_LOG)
    llog = lambda m: log_line(m, FINAL_LOG)
    cfg = load_frozen_config()
    tok = get_tokenizer()
    skill = _skill_for_selected(cfg)
    d = C.load_task(cfg["task"])
    ood = C.load_task(cfg["ood_task"])
    test_rows, ood_rows, train_rows = d["test"], ood["test"], d["train"]
    llog("=" * 100)
    llog("[phase1] start %s | task=%s test=%d ood=%s(%d) | skill_sha=%s skill_tokens=%.1f | steps=%d bs=%d lr=%g kl=%s T=%g seeds=%s" % (
        C.now_str(), cfg["task"], len(test_rows), cfg["ood_task"], len(ood_rows), cfg["skill_sha256"][:12],
        cfg["skill_tokens"], cfg["steps"], cfg["bs"], cfg["lr"], cfg["kl_type"], cfg["kl_temperature"], args.seeds))

    rows, rmeta = generate_rollouts(tok, cfg)
    exs = load_examples_for_training(tok, cfg, rows)
    llog("[phase1] rollouts: kept=%d/%d mean_tok=%.1f has_####=%.3f format_ok=%.3f has_eos=%.3f leak_ok=%s" % (
        rmeta["n_kept"], rmeta["n_questions"], rmeta["mean_completion_tokens"], rmeta["has_marker_rate"],
        rmeta["format_ok_rate"], rmeta["has_eos_rate"], rmeta["leakage"]["ok"]))
    # leakage: skill vs test, train/test, rollouts
    leak_skill = C.leakage_report(cfg["task"], skill["text"], train_rows, test_rows,
                                  demo_questions=C.demo_questions_for(skill))
    mn = cfg["max_new_tokens"]
    omn = cfg.get("ood_max_new_tokens", 256)
    llog("[phase1] leakage: skill-test 13gram hits=%d lcs=%d id_overlap=%d q_overlap=%d ok=%s" % (
        len(leak_skill["skill_test_13gram_hits"]), leak_skill["skill_test_longest_common_substring_chars"],
        len(leak_skill["train_test_id_overlap"]), len(leak_skill["train_test_question_overlap"]), leak_skill["ok"]))

    seeds = [int(x) for x in args.seeds.split(",")]
    runs = {"meta": {"started": C.now_str(), "experiment": "skill_kv_distill", "task": cfg["task"],
                     "ood_task": cfg["ood_task"], "gpu": gpu_name(), "torch": torch.__version__,
                     "prereg": "skill_kv_distill_prereg.md", "purpose": "Phase-1 formal 3-seed runs; H1/H2 evidence"},
            "config": cfg,
            "skill": {"sha256": cfg["skill_sha256"], "n_examples": cfg["skill_n_examples"],
                      "skill_tokens": cfg["skill_tokens"], "skill_tokens_min": cfg["skill_tokens_min"],
                      "skill_tokens_max": cfg["skill_tokens_max"],
                      "token_stats": C.skill_token_stats(tok, skill=skill),
                      "format": skill["format"], "base_system": skill["base_system"], "rules": skill["rules"],
                      "text": skill["text"], "examples": skill["examples"]},
            "leakage": {"skill_vs_test": leak_skill,
                        "rollouts_vs_test": rmeta["leakage"],
                        "train_test_id_overlap": leak_skill["train_test_id_overlap"],
                        "train_test_question_overlap": leak_skill["train_test_question_overlap"]},
            "rollouts": {k: v for k, v in rmeta.items() if k != "question_sha256_stream"},
            "seeds": {}, "summary": {}}

    # ---- Base & Teacher_KV deterministic evals (pure engineering reuse, no criterion change)
    # Test: reuse probe's per-example predictions for the selected frozen attempt (same config/prompts; deterministic; Base 53/100, Teacher 69/100).
    # OOD: OOD task's own base prompt (math SYSTEM_PROMPT), NO Skill KV, max_new=256, batch=ood_eval_bs=128; evaluated ONCE for Base;
    #      Teacher OOD = same base weights, no Skill, same prompts => identical to Base OOD (copied; not re-evaluated).
    ood_skill = C.ood_base_skill(cfg["ood_task"])
    omn_bs = cfg.get("ood_eval_bs", 128)
    probe = read_json(PROBE_JSON) or {}
    sel = probe.get("selected") or {}
    latest = (probe.get("candidates", {}).get(cfg["task"], {}) or {}).get("latest", {})
    reused = None
    if sel.get("task") == cfg["task"] and latest.get("attempt_no") == sel.get("attempt_no") and "per_example" in latest:
        reused = {"base": _eval_from_examples(cfg["task"], latest["per_example"]["base"],
                                              "reused from probe attempt %s per_example (deterministic; same frozen config)" % latest["attempt_no"]),
                  "teacher": _eval_from_examples(cfg["task"], latest["per_example"]["teacher"],
                                                 "reused from probe attempt %s per_example (deterministic; same frozen config)" % latest["attempt_no"])}
        llog("[phase1] Base/Teacher TEST reused from probe attempt %s: Base %.4f (%d/%d), Teacher %.4f (%d/%d)" % (
            latest["attempt_no"], reused["base"]["acc"], reused["base"]["n_correct"], reused["base"]["n_total"],
            reused["teacher"]["acc"], reused["teacher"]["n_correct"], reused["teacher"]["n_total"]))
    bm = C.load_base_model("cuda")
    teacher_model = C.load_base_model("cuda")
    if reused is None:
        reused = {"base": C.evaluate_model(bm, tok, test_rows, teacher=False, task=cfg["task"], skill=skill, max_new_tokens=mn, bs=cfg["eval_bs"]),
                  "teacher": C.evaluate_model(bm, tok, test_rows, teacher=True, task=cfg["task"], skill=skill, max_new_tokens=mn, bs=cfg["eval_bs"])}
    t0 = time.time()
    b_ood_shared = C.evaluate_model(bm, tok, ood_rows, teacher=False, task=cfg["ood_task"], skill=ood_skill,
                                    max_new_tokens=omn, bs=omn_bs)
    llog("[phase1] Base OOD(%s, math prompt, no Skill, bs=%d) acc=%.4f (%d/%d) no_ans=%.3f fmt=%.3f mean_tok=%.1f sec=%.1f" % (
        cfg["ood_task"], omn_bs, b_ood_shared["acc"], b_ood_shared["n_correct"], b_ood_shared["n_total"],
        b_ood_shared["no_answer_rate"], b_ood_shared["format_rate"], b_ood_shared["mean_gen_tokens"], b_ood_shared["eval_seconds"]))
    base_out, teacher_out = {}, {}
    for seed in seeds:
        base_out[str(seed)] = {"test": copy.deepcopy(reused["base"]), "ood": copy.deepcopy(b_ood_shared)}
        teacher_out[str(seed)] = {"test": copy.deepcopy(reused["teacher"]), "ood": copy.deepcopy(b_ood_shared),
                                  "ood_note": "teacher.ood = base model, NO Skill (prereg §1.1: OOD does not load Skill KV); identical to base.ood (same weights/prompts); deterministic => copied, not re-evaluated."}
    del bm
    torch.cuda.empty_cache()

    merge_checks, merge_functional_checks = [], []
    for seed in seeds:
        torch.cuda.reset_peak_memory_stats("cuda")
        llog("-" * 90)
        llog("[phase1] seed %d: rollouts n=%d; batches=%d x %d = %d samples" % (seed, len(exs), cfg["steps"], cfg["bs"], cfg["steps"] * cfg["bs"]))
        batches = C.make_batch_indices(len(exs), cfg["steps"], cfg["bs"], seed)
        order_hash = C.batch_stream_hash(batches)
        sres = {"seed": seed, "data_order_hash": order_hash}
        for group in ("SFT", "KL"):
            torch.cuda.reset_peak_memory_stats("cuda")
            t0 = time.time()
            diag = C.train_group(group, exs, batches, seed, cfg, tok, OUT, teacher=(teacher_model if group == "KL" else None), log=llog)
            diag["wall_seconds_including_save"] = round(time.time() - t0, 1)
            sres[group] = {"train": diag}
            llog("[phase1] s%d %s train=%.1fs loss %.4f->%.4f gnorm_max=%.2f peak=%.0fMiB nan=%s" % (
                seed, group, diag["train_seconds"], diag["loss_first"], diag["loss_last"], diag["grad_norm_max"],
                diag["peak_alloc_MiB"], diag["nan_or_inf"]))
            m = C.load_lora_model(diag["adapter_path"], seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            te = C.evaluate_model(m, tok, test_rows, teacher=False, task=cfg["task"], skill=skill, max_new_tokens=mn, bs=cfg["eval_bs"])
            oe = C.evaluate_model(m, tok, ood_rows, teacher=False, task=cfg["ood_task"], skill=ood_skill, max_new_tokens=omn, bs=omn_bs)
            del m
            torch.cuda.empty_cache()
            sres[group]["test"] = te
            sres[group]["ood"] = oe
            sres[group]["trainable_params"] = diag["trainable_params"]
            sres[group]["total_params"] = diag["total_params"]
            llog("[phase1] s%d %s TEST acc=%.4f (%d/%d) no_ans=%.3f fmt=%.3f | OOD acc=%.4f (%d/%d)" % (
                seed, group, te["acc"], te["n_correct"], te["n_total"], te["no_answer_rate"], te["format_rate"],
                oe["acc"], oe["n_correct"], oe["n_total"]))
        # ---- merge KL & SFT for this seed: raw logits check (0.15 hard threshold kept as-is) + functional greedy/pred check
        for group in ("KL", "SFT"):
            ap = sres[group]["train"]["adapter_path"]
            mp = os.path.join(MERGED_DIR, "%s_s%d.pt" % (group, seed))
            os.makedirs(MERGED_DIR, exist_ok=True)
            C.save_merged_state(ap, mp, seed=seed, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            raw = merge_check_for(ap, mp, seed, cfg, tok)
            raw["group"] = group
            raw["merged_path"] = mp
            fun = merge_functional_for(ap, mp, seed, cfg, tok)
            fun["group"] = group
            fun["merged_path"] = mp
            mm = C.load_merged_model(mp)
            mev = C.evaluate_model(mm, tok, test_rows, teacher=False, task=cfg["task"], skill=skill, max_new_tokens=mn, bs=cfg["eval_bs"])
            del mm
            torch.cuda.empty_cache()
            n = len(mev["examples"])
            for chk in (raw, fun):
                chk["merged_test_acc"] = mev["acc"]
                chk["lora_test_acc"] = sres[group]["test"]["acc"]
                chk["prediction_agreement_test"] = round(sum(int(a["pred"] == b["pred"] and a["correct"] == b["correct"])
                                                              for a, b in zip(mev["examples"], sres[group]["test"]["examples"])) / n, 4)
                chk["merged_ood_evaluated"] = False
                chk["ood_note"] = "merged full OOD NOT evaluated (engineering timebox; H2b uses LoRA SFT/KL OOD; merge functional equivalence checked on 16 fixed prompts + whole test 100)"
            sres[group]["merged"] = {"test": mev, "check_raw": raw, "check_functional": fun}
            merge_checks.append(raw)
            merge_functional_checks.append(fun)
            llog("[phase1] s%d %s merge RAW(0.15): last64_max=%.4f argmax=%.4f pass=%s | FUNCTIONAL: last_top1=%s greedy_ids=%s pred=%s pass=%s | pred agree test=%.4f | merged test=%.4f (LoRA test=%.4f)" % (
                seed, group, raw["logit_max_abs_diff"], raw["argmax_agreement"], raw["pass"],
                fun["last_token_top1_agreement"], fun["greedy_token_ids_agree"], fun["pred_agree"], fun["pass"],
                raw["prediction_agreement_test"], mev["acc"], sres[group]["test"]["acc"]))
        sres["base"] = base_out[str(seed)]
        sres["teacher"] = teacher_out[str(seed)]
        # ---- derived metrics (primary = LoRA eval; merged reported separately & identical)
        b_t, t_t = base_out[str(seed)]["test"]["acc"], teacher_out[str(seed)]["test"]["acc"]
        b_o, t_o = base_out[str(seed)]["ood"]["acc"], teacher_out[str(seed)]["ood"]["acc"]
        sm = {"base_test": b_t, "teacher_test": t_t, "teacher_minus_base_pp": round((t_t - b_t) * 100, 2),
              "base_ood": b_o, "teacher_ood": t_o}
        for group in ("SFT", "KL"):
            g_t = sres[group]["test"]["acc"]
            g_o = sres[group]["ood"]["acc"]
            sm[group + "_test"] = g_t
            sm[group + "_ood"] = g_o
            sm[group + "_minus_base_pp"] = round((g_t - b_t) * 100, 2)
            sm[group + "_recovery"] = round((g_t - b_t) / max(1e-9, t_t - b_t), 4)
            sm[group + "_ood_drop_pp"] = round((b_o - g_o) * 100, 2)
            sm[group + "_ood_minus_base_pp"] = round((g_o - b_o) * 100, 2)
        sm["test_minus_SFT_pp"] = round((sres["KL"]["test"]["acc"] - sres["SFT"]["test"]["acc"]) * 100, 2)
        sm["ood_drop_KL_minus_SFT_pp"] = round(sm["KL_ood_drop_pp"] - sm["SFT_ood_drop_pp"], 2)
        sres["derived"] = sm
        runs["seeds"][str(seed)] = sres
        write_json(RUNS_JSON, runs)  # incremental save
        llog("[phase1] s%d summary: Base=%.4f Teacher=%.4f SFT=%.4f (rec %.3f) KL=%.4f (rec %.3f) | OOD Base=%.4f Teacher=%.4f SFT=%.4f KL=%.4f" % (
            seed, b_t, t_t, sres["SFT"]["test"]["acc"], sm["SFT_recovery"], sres["KL"]["test"]["acc"], sm["KL_recovery"],
            b_o, t_o, sres["SFT"]["ood"]["acc"], sres["KL"]["ood"]["acc"]))
    del teacher_model
    torch.cuda.empty_cache()

    # ---- aggregate summary
    def ms(vals):
        vals = [float(v) for v in vals]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return {"mean": round(m, 6), "sd": round(sd, 6), "values": vals, "n": len(vals)}

    agg = {}
    for key in ("base_test", "teacher_test", "teacher_minus_base_pp", "base_ood", "teacher_ood",
                "SFT_test", "KL_test", "SFT_recovery", "KL_recovery", "SFT_minus_base_pp", "KL_minus_base_pp",
                "SFT_ood", "KL_ood", "SFT_ood_drop_pp", "KL_ood_drop_pp",
                "SFT_ood_minus_base_pp", "KL_ood_minus_base_pp", "test_minus_SFT_pp", "ood_drop_KL_minus_SFT_pp"):
        agg[key] = ms([runs["seeds"][str(s)]["derived"][key] for s in seeds])
    agg["KL_above_base_count"] = sum(int(runs["seeds"][str(s)]["derived"]["KL_test"] > runs["seeds"][str(s)]["derived"]["base_test"]) for s in seeds)
    agg["KL_recovery_ge_0.5_count"] = sum(int(runs["seeds"][str(s)]["derived"]["KL_recovery"] >= 0.5) for s in seeds)
    agg["KL_gt_SFT_count"] = sum(int(runs["seeds"][str(s)]["derived"]["KL_test"] > runs["seeds"][str(s)]["derived"]["SFT_test"]) for s in seeds)
    # prereg H1/H2 verdicts (computed, NOT final authority: auditor/lead verify)
    h1 = bool(agg["KL_above_base_count"] == 3 and agg["KL_recovery"]["mean"] >= 0.5)
    h2a_strict = bool(agg["KL_gt_SFT_count"] == 3)
    h2a_lax = bool(agg["test_minus_SFT_pp"]["mean"] >= 2.0 and agg["KL_gt_SFT_count"] >= 2)
    h2b = bool(agg["KL_recovery"]["mean"] >= 0.5 and agg["ood_drop_KL_minus_SFT_pp"]["mean"] <= -2.0)
    agg["verdicts_prereg"] = {"H1": h1, "H2a_strict": h2a_strict, "H2a_lax": h2a_lax, "H2b": h2b, "H2": bool(h2a_strict or h2a_lax or h2b),
                              "note": "computed for convenience; auditor/lead verify independently; H3 by timer. H1/H2 primary = LoRA adapter eval (per lead)."}
    # sensitivity: same verdicts using merged-weight test acc (H3/bench weights)
    mkl = [runs["seeds"][str(s)]["KL"]["merged"]["test"]["acc"] for s in seeds]
    msft = [runs["seeds"][str(s)]["SFT"]["merged"]["test"]["acc"] for s in seeds]
    mb = [runs["seeds"][str(s)]["base"]["test"]["acc"] for s in seeds]
    mt = [runs["seeds"][str(s)]["teacher"]["test"]["acc"] for s in seeds]
    mrec = [(a - b) / max(1e-9, c - b) for a, b, c in zip(mkl, mb, mt)]
    agg["verdicts_merged_primary"] = {
        "KL_merged_test": mkl, "SFT_merged_test": msft, "KL_merged_recovery": [round(x, 4) for x in mrec],
        "H1": bool(all(a > b for a, b in zip(mkl, mb)) and sum(mrec) / len(mrec) >= 0.5),
        "H2a_strict": bool(all(a > b for a, b in zip(mkl, msft))),
        "H2b": bool(sum(mrec) / len(mrec) >= 0.5 and agg["ood_drop_KL_minus_SFT_pp"]["mean"] <= -2.0),
        "note": "sensitivity only; H2b OOD uses LoRA SFT/KL (merged OOD not evaluated)"}
    agg["mean_total_train_seconds_SFT"] = ms([runs["seeds"][str(s)]["SFT"]["train"]["train_seconds"] for s in seeds])
    agg["mean_total_train_seconds_KL"] = ms([runs["seeds"][str(s)]["KL"]["train"]["train_seconds"] for s in seeds])
    agg["peak_alloc_MiB_max"] = max(max(runs["seeds"][str(s)][g]["train"]["peak_alloc_MiB"] for g in ("SFT", "KL")) for s in seeds)
    agg["all_merge_checks_pass"] = all(c["pass"] for c in merge_checks)
    agg["all_merge_functional_pass"] = all(c["pass"] for c in merge_functional_checks)
    agg["merged_pred_agreement_test"] = ms([merge_functional_checks[i]["prediction_agreement_test"] for i in range(len(merge_functional_checks))])
    agg["merged_greedy_token_ids_agree"] = [c["greedy_token_ids_agree"] for c in merge_functional_checks]
    agg["merged_last_token_top1_agree"] = [c["last_token_top1_agreement"] for c in merge_functional_checks]
    agg["all_no_nan"] = all(not runs["seeds"][str(s)][g]["train"]["nan_or_inf"] for s in seeds for g in ("SFT", "KL"))
    # merged-weight reference numbers (H3/bench use merged; H1/H2 primary = LoRA per lead); merged OOD not evaluated
    for g in ("SFT", "KL"):
        agg["merged_%s_test" % g] = ms([runs["seeds"][str(s)][g]["merged"]["test"]["acc"] for s in seeds])
    agg["merged_ood_evaluated"] = False
    agg["merge_check_definitions"] = {
        "raw": "merge_check_for: last-64-positions logits vs LoRA, max_abs<=0.15 & argmax 100% (prereg §3.1 tolerance; kept AS-IS; fails due to bf16 rounding of stored W_eff vs bf16 LoRA path)",
        "functional": "merge_functional_for: on first 16 fixed test prompts: last-token top-1 100%, greedy token ids 100% identical, extracted pred/correct 100% identical; also whole-test prediction agreement_info",
        "note": "merge formula verified in weight space: merged target weights == bf16(fp32(W)+2*B@A), 168/168 targets (auditor/timer independent); bf16 forward rounding causes raw 0.15-threshold fail. H1/H2 primary eval uses LoRA adapter; H3 bench uses merged weights."}
    agg["Wilson95_CI"] = {g: {sp: [wilson_ci(runs["seeds"][str(s)][g][sp]["n_correct"], runs["seeds"][str(s)][g][sp]["n_total"]) for s in seeds] for sp in ("test", "ood")} for g in ("SFT", "KL")}
    agg["Wilson95_CI"]["Base"] = {sp: [wilson_ci(runs["seeds"][str(s)]["base"][sp]["n_correct"], runs["seeds"][str(s)]["base"][sp]["n_total"]) for s in seeds] for sp in ("test", "ood")}
    agg["Wilson95_CI"]["Teacher"] = {sp: [wilson_ci(runs["seeds"][str(s)]["teacher"][sp]["n_correct"], runs["seeds"][str(s)]["teacher"][sp]["n_total"]) for s in seeds] for sp in ("test", "ood")}
    runs["summary"] = agg
    runs["merge_checks"] = merge_checks
    runs["merge_functional_checks"] = merge_functional_checks
    runs["meta"]["finished"] = C.now_str()
    runs["meta"]["ood_protocol"] = "OOD(%s, n=%d) evaluated with OOD task's own base prompt (math SYSTEM_PROMPT), NO Skill KV, max_new_tokens=%d, eval batch=%d (engineering only), same numeric extractor for Base/Teacher/SFT/KL; Base OOD evaluated once, Teacher OOD == Base OOD (same base weights, no Skill) copied; SFT/KL LoRA OOD evaluated per seed; merged models NOT evaluated on full OOD." % (cfg["ood_task"], len(ood_rows), omn, cfg.get("ood_eval_bs", 128))
    runs["meta"]["base_teacher_test_reuse"] = "Base/Teacher test predictions reused from probe selected attempt per_example (deterministic; same frozen config/prompt); see each block 'reused' flag."
    runs["meta"]["budget"] = "SFT_hard and SelfDistill_KL: 240 steps x bs 8 (warmup 20, cosine, lr 3e-4, AdamW, clip 1.0, wd 0, LoRA r32 alpha64); identical init(seed)/data-order/rollouts/steps; only loss differs (hard CE vs forward KL)."
    runs["meta"]["merge_primary_note"] = "H1/H2 primary numbers = LoRA adapter eval (derived); merged-weight eval reported as merged_* in runs and summary; raw 0.15 merge check kept with pass=False; functional equivalence check reported."
    runs["meta"]["final_log"] = "skill_kv_distill_final.log"
    write_json(RUNS_JSON, runs)
    llog("=" * 100)
    llog("[phase1] SUMMARY over seeds %s:" % seeds)
    for key in ("base_test", "teacher_test", "SFT_test", "KL_test", "SFT_recovery", "KL_recovery",
                "base_ood", "teacher_ood", "SFT_ood", "KL_ood", "SFT_ood_drop_pp", "KL_ood_drop_pp", "test_minus_SFT_pp"):
        llog("  %-24s mean=%.4f sd=%.4f values=%s" % (key, agg[key]["mean"], agg[key]["sd"], agg[key]["values"]))
    llog("[phase1] verdicts(computed): %s" % agg["verdicts_prereg"])
    llog("[phase1] peak_alloc_MiB_max=%.1f all_merge_pass=%s all_no_nan=%s" % (agg["peak_alloc_MiB_max"], agg["all_merge_checks_pass"], agg["all_no_nan"]))
    llog("[phase1] done %s" % C.now_str())
    return runs


# --------------------------------------------------------------------------- merge
def cmd_merge(args):
    cfg = load_frozen_config()
    tok = get_tokenizer()
    groups = [g.strip() for g in args.groups.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    chk = save_merged_all(cfg, tok, groups=groups, seed_list=seeds, write_check=True, log=print)
    return chk


# --------------------------------------------------------------------------- selftest
def cmd_selftest(args):
    """Fast checks of parser/skill/leakage logic; no GPU."""
    tok = get_tokenizer()
    skill = C.build_skill("SVAMP", fmt="multi_turn")
    stats = C.skill_token_stats(tok, skill=skill)
    leak = C.leakage_report("SVAMP", skill["text"], demo_questions=C.demo_questions_for(skill))
    print("skill n_examples=%d chars=%d tokens=%s" % (skill["n_examples"], len(skill["text"]), stats))
    print("leakage ok=%s id_overlap=%s q_overlap=%s 13gram_hits=%d lcs=%d" % (
        leak["ok"], leak["train_test_id_overlap"], leak["train_test_question_overlap"],
        len(leak["skill_test_13gram_hits"]), leak["skill_test_longest_common_substring_chars"]))
    # answer parser checks
    cases = [("#### 145", "145", True), ("The answer is #### 145.", "145", True), ("\\boxed{7}", "7", True),
             ("so 24/2 = 12 #### 12", "12", True), ("nothing here", "5", False), ("#### 0.5", "1/2", True),
             ("#### 1,200", "1200", True), ("#### -3", "-3", True)]
    for txt, gold, exp in cases:
        got = C.is_correct(txt, gold)
        assert got == exp, (txt, gold, exp, got)
    # equation steps sanity
    for eq in ["( 290.0 / 2.0 )", "( 7.0 - ( 3.0 + 2.0 ) )", "( ( 41.0 + 26.0 ) + 4.0 )", "( 35.0 * ( 4.0 / 2.0 ) )"]:
        st, v = C.equation_to_steps(eq)
        print("  ", eq, "->", st, "=", v)
    # prompt structure
    q = C.load_task("SVAMP")["train"][0]["question"]
    bp = C.build_base_prompt(tok, q, skill)
    tp = C.build_teacher_prompt(tok, q, skill)
    print("base prompt len=%d teacher prompt len=%d diff=%d" % (len(C.prompt_ids(tok, bp)), len(C.prompt_ids(tok, tp)), len(C.prompt_ids(tok, tp)) - len(C.prompt_ids(tok, bp))))
    print("base prompt head:", repr(bp[:160]))
    print("teacher prompt head:", repr(tp[:220]))
    # BBH checks
    for name in ("boolean_expressions", "multistep_arithmetic_two", "web_of_lies", "date_understanding", "object_counting"):
        task = "BBH:" + name
        sk = C.build_skill(task, n_examples=8, style="lead")
        st = C.skill_token_stats(tok, skill=sk)
        d = C.load_task(task)
        print("BBH %-42s n_ex=%d skill_tokens=%s base_sys=%r" % (name, sk["n_examples"], st["skill_tokens"], sk["base_system"][:60]))
        assert len(d["train"]) == 150 and len(d["test"]) == 100
    # arithmetic step generator
    for expr, gold in [("((-1 + 2 + 9 * 5) - (-2 + -4 + -4 * -7)) =", 24), ("((3 * -3 * 6 + -5) - (-2 + -7 - 7 - -7)) =", -50)]:
        st, v = C.arithmetic_to_steps(expr)
        assert int(round(v)) == gold, (expr, v, gold)
        print("  arith:", expr, "->", st, "=", v)
    # BBH judge checks
    assert C.bbh_is_correct("boolean_expressions", "so the answer is True", "True")
    assert C.bbh_is_correct("web_of_lies", "Answer: No", "No")
    assert C.bbh_is_correct("multistep_arithmetic_two", "step 1: 2+3=5\n#### 24", "24")
    assert C.bbh_is_correct("date_understanding", "The answer is (B).", "(B)")
    assert not C.bbh_is_correct("date_understanding", "The answer is (C).", "(B)")
    assert C.bbh_is_correct("word_sorting", "#### syndrome therefrom", "syndrome therefrom")
    print("SELFTEST OK")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("prepare")
    p.add_argument("--task", default="SVAMP")
    p.add_argument("--n-examples", type=int, default=None)

    p = sub.add_parser("probe")
    p.add_argument("--candidates", default="SVAMP")
    p.add_argument("--skill-examples", type=int, default=None)
    p.add_argument("--skill-format", default=None, choices=["multi_turn", "system_text"])
    p.add_argument("--skill-style", default=None, choices=["lead", "mt_short", "steps"])
    p.add_argument("--skill-demo-start", type=int, default=None, help="mt_short demos = train[start:start+k]; default 1")
    p.add_argument("--skill-source", default=None, help="build skill from another train split (e.g. GSM8K-300 style demos)")
    p.add_argument("--stop-on-first", action="store_true", default=False)

    p = sub.add_parser("pilot")
    p.add_argument("--steps", type=int, default=None)

    p = sub.add_parser("phase1")
    p.add_argument("--seeds", default="0,1,2")

    p = sub.add_parser("merge")
    p.add_argument("--groups", default="KL,SFT")
    p.add_argument("--seeds", default="0,1,2")

    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "prepare":
        skill, cfg = write_skill_and_config({"task": args.task, "ood_task": C.ood_for(args.task)})
        print("wrote", SKILL_TXT, CONFIG_JSON, "sha", skill["sha256"][:16], "tokens", skill["token_stats"])
    elif args.cmd == "probe":
        cmd_probe(args)
    elif args.cmd == "pilot":
        cmd_pilot(args)
    elif args.cmd == "phase1":
        cmd_phase1(args)
    elif args.cmd == "merge":
        cmd_merge(args)
    elif args.cmd == "selftest":
        cmd_selftest(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

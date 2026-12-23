# skill_kv_distill — runner summary input (final; for lead/auditor; do not edit summary.md/prereg/verify/bench)

> Updated 2026-12-23 22:45 (Asia/Shanghai) by `skill-runner`. Final formal Phase-1 run: started **22:37:38**, training+evals+merges complete for seeds 0/1/2 (per-seed records written incrementally), summary finalized **22:43:46** (CPU-only `_finalize_phase1.py`, see §7). GPU released to timer; no GPU use after 22:43.
> **H3 numbers are timer's** (`skill_kv_distill_bench.*`); this file covers Phase 0/1 (H1/H2) and the frozen config/artifacts.

## 1. Frozen target / prompt / Skill

- **Target task**: BBH `boolean_expressions` (`data/bbh/boolean_expressions.json`), `train = examples[:150]`, **`test = examples[150:250]` (n=100, fixed order)**. `dev = train[60:120]` used only for demo selection/screening (never test for tuning).
- **OOD**: SVAMP `test` n=300 (`data/real/svamp.json`), evaluated with **SVAMP's own math prompt**, no Skill KV, `max_new_tokens=256`, `eval batch=128` (engineering only), numeric extractor. Teacher OOD = Base OOD (same base weights, no Skill; evaluated once, copied).
- **SYS (Base = Student = Teacher)**: `Solve the problem carefully. End with exactly one line \`Answer: True\` or \`Answer: False\`.`
- **Base/Student prompt**: `chat([{system: SYS}, {user: question}])` → **44 tokens**.
- **Teacher_KV prompt**: `chat([{system: SYS}] + for ex in train[1:28]: [{user: ex.input}, {assistant: "Answer: " + ex.target}] + [{user: question}])` → **638 tokens**. **Skill KV delta = 638 − 44 = 594 tokens** (∈[512,1500]; below the preferred 800–1300 → deviation recorded). No rules text in system; assistant demo turns contain only `Answer: True/False`.
- **Demos = `train[1:28]` (27 examples, indices 1..27)**; `train[0]` excluded because it is a near-duplicate of `test[85]` (same answer after paren removal). Skill train-only; no test/dev content. `train[29:150]` unused by Skill; all `train[:150]` used only as unlabeled rollout queries.
- **Judge**: last `\b(True|False)\b` (case-insensitive) → capitalize; gold raw `True/False`; no-answer = wrong; same extractor for Base/Teacher/SFT/KL.
- **Prompt API** (frozen in `skill_kv_common.py`, reads `skill_kv_distill_config.json`): `get_skill()`, `get_skill_text()`, `build_base_prompt(tok,q)`, `build_teacher_prompt(tok,q)`, `build_teacher_parts(tok,q)` (WARM KV prefix/suffix), `split_teacher_ids(tok,q)`, `load_test_questions()` (BBH test 100 fixed order), `load_test_questions(ood=True)` (SVAMP 300), `bbh_extract(name,text)` / `bbh_norm(name,s)`.
- **WARM split** (verified, real config): prefix `skill, system+demos` = **621** tokens; suffix `user(question)+assistant header` = **17**; 621+17 = 638; prefix_ids+suffix_ids == full_ids; `concat_equals_full=True`. Teacher prompt token may vary by ±1–2 with question length (question is in suffix), skill delta constant 594.

## 2. Frozen training/eval config (`skill_kv_distill_config.json`)

| item | frozen value |
|---|---|
| base | `E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct`, bf16, frozen |
| LoRA | hand-written `LoRALinear` (no peft), r=32, alpha=64, scale=2, targets q,k,v,o,gate,up,down (168 linears); A kaiming, B=0; fp32 master weights; dropout 0 |
| trainable / total params | **17,596,416 / 511,629,184** (3.44%) |
| optimizer | AdamW, lr=3e-4, betas=(0.9,0.95), wd=0.0, clip=1.0, cosine, warmup=20, min_lr_ratio=0.1 |
| budget (both groups) | **240 steps × bs=8 = 1920 samples** (12.8 epochs over 150 rollouts); SFT_hard & SelfDistill_KL identical |
| SFT loss | hard-label CE on teacher rollout tokens (prompt masked −100, EOS included) |
| KL loss | **forward KL** `KL(p_T‖p_S)`, T=1.0, λ=1.0, mean over rollout tokens; teacher no_grad, online forward on `[teacher prompt + rollout]`; **no dev comparison of KL types → "未做 KL 类型选择，forward 预注册先定"** |
| rollouts | Teacher_KV greedy on **train[:150]**, `max_new_tokens=32`, bs=16; filter: `n_completion_tokens>=2`, non-empty, **no dedupe** (binary answers), no gold used; kept **150/150**, mean completion **4.0 tokens**, EOS 100%, extractable 100% |
| generation target eval | greedy, `max_new_tokens=32`, `eval_bs=8`, EOS 151645, pad 151643 |
| generation OOD eval | greedy, `max_new_tokens=256`, `eval_bs=128`, same math prompt, numeric judge |
| SFT/KL same init & data order | `init_hash` identical SFT vs KL all 3 seeds; `data_order_hash` identical all 3 seeds (per-seed shuffle, same batch stream) |
| seeds | 0,1,2 |

## 3. FINAL Phase-1 results (primary = **LoRA adapter** eval, per lead; merged sensitivity in §4)

| group | test 100 s0 / s1 / s2 | mean ± sd | recovery (s0/s1/s2; mean) |
|---|---|---|---|
| Base (no Skill) | **53/100 = .530** (deterministic; reused from probe) | .530 | — |
| Teacher_KV | **69/100 = .690** (deterministic; reused from probe) | .690 | — |
| SFT_hard | 62 / 62 / 58 = **.62 / .62 / .58** | **.6067 ± .0189** | .5625 / .5625 / .3125; **.4792** |
| SelfDistill_KL | 67 / 64 / 68 = **.67 / .64 / .68** | **.6633 ± .0170** (population sd) | .875 / .6875 / .9375; **.8333** |

- **H1**: KL > Base **3/3**; mean recovery **0.8333 ≥ 0.50** → **PASS**.
- **H2a**: KL > SFT **3/3** (s0 +5pp, s1 +2pp, s2 +10pp; mean **+5.67pp**) → **strict PASS** (so both strict and lax readings pass).
- **H2b**: OOD drop (Base OOD − Student OOD; Base OOD=.5567):
  - SFT drop: 47.33 / 38.67 / 53.00 pp → **mean 46.33pp**
  - KL drop: 55.00 / 54.33 / 55.00 pp → **mean 54.78pp**
  - `OOD_drop(KL) − OOD_drop(SFT) = +8.44pp` (KL forgets **more**, not ≤ −2.0pp) → **FAIL**.
- **H2 = PASS via H2a only; H2b FAIL.** Both reported. (If H2b judged strictly alone: FAIL; "at least one" per prereg → H2 passes via H2a.)
- No NaN/inf; peak alloc during training **3758.8 MiB** (≤12GB); SFT train 19.97–20.75s, KL 51.56–51.94s per seed (bs=8, 240 steps).
- Wilson 95% CI per seed stored in `summary.Wilson95_CI`.

### OOD SVAMP (n=300, math prompt, no Skill, bs=128, max_new 256, numeric judge)
| group | s0 | s1 | s2 | mean |
|---|---|---|---|---|
| Base | 167/300=.5567 | same | same | .5567 |
| Teacher (no skill) | =Base | =Base | =Base | .5567 |
| SFT_hard | 25/300=.0833 | 51/300=.1700 | 8/300=.0267 | **.0933** |
| SelfDistill_KL | 2/300=.0067 | 4/300=.0133 | 2/300=.0067 | **.0089** |

- **Both SFT and KL suffer catastrophic OOD forgetting** (KL even worse; KL outputs are near-degenerate short `Answer:`-style strings on SVAMP). Report as real negative result; not rescued/tuned on test.
- Note: old SVAMP *Base* probe at bs=32 gave 170/300=.5667; final OOD at bs=128 gives **167/300=.5567** (~1pp batch-size numeric difference; disclosed). All final OOD numbers use the same bs=128 + math prompt. Old pilot OOD numbers (0–2%) were produced with the BBH system prompt by mistake → **invalid, archived only**.

## 4. Merge equivalence & merged-weight sensitivity

- Merge formula: `W_eff = W + (alpha/r)·B@A` (fp32 math, stored bf16); in-place plain `nn.Linear`. Weight-level exact: merged target weights == `bf16(fp32(W)+2·B@A)`, 168/168 (independent auditor/timer checks); non-target weights unchanged.
- **RAW check (`merge_check_for`, prereg 0.15 tolerance, kept AS-IS)**: all 6 adapters **pass=False** — bf16 rounding of stored `W_eff` vs bf16 autocast LoRA path causes per-position logits differences on last-64 positions: max|Δ| 1.625–4.379, mean|Δ| ~0.05–0.09, argmax agreement .9545–.9943. **Do not treat this as a formula bug; threshold not relaxed.**
- **Functional check (`merge_functional_for`)**: on the **first 16 fixed test prompts** (raw indices 150..165), per pair: last-token top-1 agreement, greedy token-id identity, pred/correct identity:
  - 6 pairs: 5 pass 16/16; **KL s0 = 15/16** (1 prompt differs in greedy token ids & pred) → `all_merge_functional_pass=False` (5/6).
  - whole test-100 pred/correct agreement: KL .97 / 1.00 / .97; SFT 1.00 / 1.00 / 1.00.
- **Merged test-100 acc** (H3 weights): KL **66 / 63 / 64** (mean .6433), SFT **62 / 62 / 58** (mean .6067); merged OOD not evaluated (engineering timebox; H2b uses LoRA SFT/KL OOD).
- Merged-primary sensitivity: H1 still **PASS** (KL merged > Base 3/3; recovery .8125/.625/.6875; mean .7083); H2a strict **PASS**; H2b **FAIL**.
- H1/H2 primary = LoRA (lead decision); H3 bench uses merged `skill_kv_distill_merged/{KL,SFT}_s{seed}.pt`.

## 5. Leakage / data protocol (final run)

- Skill demos = `train[1:28]` (27) — all from train; `train[0]` excluded (near-duplicate of test[85]).
- `leakage.skill_vs_test`: train/test ID overlap 0; question overlap 0; exact test question in skill 0; word-13gram hits **0**; longest common substring 32 chars (natural phrase); ok=True.
- `leakage.rollouts_vs_test`: all 150 rollout questions in train[:150], 0 in test; ok=True.
- Rollouts only from train; gold never used for filtering/selection/weighting (rollout answer accuracy is a diagnostic only).
- Probe attempt 8 per-example Base/Teacher reused in runs (`reused=True`); deterministic; Base 53 / Teacher 69 matches probe exactly.

## 6. Phase-0 probe history / negative attempts (`skill_kv_distill_probe.json`, attempts 1–8)

| # | target / skill | tokens | Base | Teacher | Δ | gate |
|---|---|---|---|---|---|---|
| 1 | SVAMP, system-text rules+12 demos (train stratified) | 1062 | 170/300=.567 | 170/300=.567 | +0.0pp | FAIL (delta; also old 13-gram ok def) |
| 2 | SVAMP, multi-turn 12 demos | 1019 | 170/300=.567 | 140/300=.467 | −10.0pp | FAIL |
| 3 | BBH:boolean_expressions, mt_short auto k=39 | 858 | 51/100 | 64/100 | +13.0pp | FAIL |
| 4 | BBH:boolean_expressions, mt_short k=29, demos train[:29], old skill.txt render sha 2e6465d2 | 638 | 53/100 | 69/100 | +16.0pp | PASS (superseded: demo near-dup + text render) |
| 5–6 | same as 4 with corrected canonical skill.txt render sha d34795f0 (prompts identical) | 638 | 53/100 | 69/100 | +16.0pp | PASS (superseded: train[0] near-dup) |
| 7 | BBH:boolean_expressions, mt_short k=29, demos **train[1:30]** | 638 | 53/100 | 67/100 | +14.0pp | **FAIL** (train[0] was contributing 2/100) |
| **8** | **BBH:boolean_expressions, mt_short k=27, demos train[1:28] (selected/frozen)** | **594** | **53/100=.530** | **69/100=.690** | **+16.0pp** | **PASS** |

- External lead probes (referenced in probe.meta.external_probes): SVAMP lead system-text +3pp / multi-turn −11pp / plain −17pp; GSM8K-300 lead Base=Teacher=23/80; BBH screen on dev60: boolean k=29 .417→.750, logical deduction .300→.325, tracking .350→.275, web_of_lies .525→.525.
- Runner also probed `BBH:multistep_arithmetic_two` on dev train[60:100] with lead/steps styles: Base **1/40=.025** (below 20% gate; teacher 0–1/40) → not viable, not run on test.
- Dev scan (train[60:120], n=60; Base .4167; **never test**) for start=1/2, k=24..40: start=1 k=27 → teacher .8167 (594 tok) was top; k=24 .800; start=2 k=24 .8167, k=30 .8167, k=36 .7833, start=1 k=29 .7667, k=33 .7833. k=27 chosen on dev, then single test gate probe (attempt 8).
- No MultiArith/GSM8K-300 full test probes by runner (GSM8K had lead dev probe 23/80; SVAMP/MultiArith priority superseded by lead BBH decision). Recorded as external/dev notes; lead's `_lead_probe*.json`, `_lead_bbh_*.json` in same dir.

## 7. Run history / what changed between 22:31 and 22:37 (disclosure)

- **22:31:14–22:36:42** run: all 3 seeds trained/evaluated, merged written, runs.json written incrementally; crashed in summary aggregation: `TypeError: 'int' object is not subscriptable` (`agg["KL_above_base_count"]["mean"]`).
- Code fix: int fields used directly; added `verdicts_merged_primary` sensitivity (summary only). **No change to config, prompt, skill, data, training, eval, merge, or criteria.**
- **22:37:38–22:43:03** formal run: identical configuration, identical numbers reproduced (s0 .62/.67, s1 .62/.64, s2 .58/.68; OOD s0 25/2, s1 51/4, s2 8/2); merged files rewritten (22:39–22:42).
- After 22:37 run, summary crashed on a Wilson-CI comprehension `NameError: name 's' is not defined` (line used `runs["seeds"][str(s)]` without `for s in seeds`). **`_finalize_phase1.py`** (CPU-only, 22:43:46) recomputed **only the aggregate summary** from the complete per-seed records already in runs.json, then wrote `summary`, `merge_checks` (rebuilt from `seeds[s][g].merged.check_raw`), `merge_functional_checks`, and appended summary to `skill_kv_distill_final.log`. No GPU, no retrain, no eval, no criterion change. `runs.meta.finalize_note` records this. The 22:31 run's runs.json was overwritten by the 22:37 run; both logs show same numbers.

## 8. Errata / §P addendum texts (for lead to fold into prereg §P; runner did NOT edit prereg)

1. **Task pivot**: SVAMP (attempts 1–2) and lead GSM8K probe failed Phase-0 separation gate → per prereg §1.1 candidate-change, target switched to **BBH `boolean_expressions`** (real structured rule-reasoning benchmark, 250 examples; train=[:150], test=[150:250], dev=train[60:120] only for skill selection); OOD = **SVAMP test 300**; gate thresholds unchanged (Base∈[20,65]%, Δ≥+15pp, skill 512–1500 tok, no leakage).
2. **Demo-selection erratum**: lead-selected train[:29] (k=29, 638 tok) passed test 53/69 but `train[0]` is a near-duplicate of `test[85]` (same answer after paren removal). Auditor proposed excluding train[0]; **train[1:30] k=29 then failed the gate (53/67, +14pp)**. Dev-only scan (train[60:120]) picked **k=27 with demos train[1:28]** (594 tok); test gate **53/69 (+16.0pp), 0 near-dup pairs, 0 test-exclusive 13-grams** → frozen. Skill is train-only; no train[0]; no test/dev content.
3. **Skill canonical text render fix**: attempt 4's human-readable `skill.txt` had `Answer: Answer: False`; corrected to `Answer: False` for attempts 5–8 (sha 2e6465d2→d34795f0→16319e6c after k change). Actual prompt messages were `Answer: <target>` throughout; numbers/tokens unchanged (638 for k=29).
4. **OOD prompt erratum**: early pilot OOD (and `_pilot_finish`) passed the BBH skill/base_system to SVAMP → invalid 0–2% numbers (archived only). Final OOD uses `C.ood_base_skill("SVAMP")` = `Solve the math problem step by step, and put the final numeric answer after ####.`, no Skill KV, max_new 256, numeric judge, same for Base/Teacher/SFT/KL; Teacher OOD = Base OOD (no Skill; copied). **OOD eval batch = 128** (engineering; test eval batch = 8). Base OOD at bs=128 = 167/300=.5567 (vs 170/300=.5667 at old bs=32 probe; ~1pp batch numeric difference disclosed).
5. **Budget**: pilot 150 steps×bs4 (600 samples) gave SFT .55 / KL .60 → not used; frozen Phase-1 budget **240 steps × bs=8** (same recipe as old 240×8 pilot which gave .64/.63), chosen from pilot convergence / dev only, not from test criteria.
6. **Merged OOD not evaluated** (engineering timebox); H2b uses LoRA SFT/KL OOD; merged used for H3 test/bench + 16-prompt functional merge check + whole-test-100 agreement. Raw 0.15 logits merge check kept and **FAILS all 6** (bf16 rounding); functional check 5/6 pass (KL s0 15/16 greedy); merged-vs-LoRA test acc KL 66/67, 63/64, 64/68; SFT identical.
7. **594 skill tokens**: within hard range [512,1500] but below preferred 800–1300 → H3 prefill benefit may be smaller; disclosed; not changed after freeze.
8. **H2**: H2a strict PASS (KL>SFT 3/3, mean +5.67pp); **H2b FAIL** (OOD drop KL 54.78pp > SFT 46.33pp, margin +8.44pp worse); H2 passes only via H2a; both OOD/held-out reported. OOD forgetting is catastrophic for both students (KL worse) — negative result retained, not rescued.
9. **Finalize step**: see §7 (summary-only recomputation after aggregation code bug; no result changes; 22:37 run unique formal run).
10. **KL type**: forward KL T=1.0 λ=1.0 fixed from prereg; **no dev comparison of forward/reverse/JS** ("未做 KL 类型选择，forward 预注册先定").

## 9. File manifest (in `E:\file\ai\survive\skill_kv_distill\`)

- Code: `skill_kv_distill.py` (CLI: prepare/probe/pilot/phase1/merge/selftest), `skill_kv_common.py` (data/prompt/Skill/LoRA/merge/eval/judge/BBH), `_finalize_phase1.py` (summary-only finalize), `_patch_phase1_opt.py`, `_patch_meta.py`, `_debug_merge.py`, `_pilot_finish.py` (scratch diagnostics).
- Frozen: `skill_kv_distill_config.json` (22:31, incl. `budget_note`, `ood_eval_bs`, `skill_demo_start=1`, `skill_n_examples=27`, `skill_sha256=16319e6c…`), `skill_kv_distill_skill.txt` (27 demos, train[1:28]), `skill_kv_distill_probe.json` (attempts 1–8, selected attempt 8, dev_scans, external_probes), `skill_kv_distill_probe.log`.
- Results: `skill_kv_distill_runs.json` (22:43:46, 3.96MB; 3 seeds × base/teacher/SFT/KL + per-example test 100 & OOD 300 + merged test + raw/functional merge checks + summary + verdicts), `skill_kv_distill_final.log`, `skill_kv_distill_rollouts.jsonl` (150 train rollouts, per-token ids/text/pred/keep), `skill_kv_distill_rollouts_meta.json`.
- Pilot archive: `skill_kv_distill_pilot.json` (reconstructed archive of two pilot runs; NOT formal evidence), `skill_kv_distill_pilot.log` (150-step run), `_pilot_finish.json/.log` (old train[:29] pilot, **OOD invalid**), `pilot_stdout.tmp`, `probe_stdout.tmp`, `phase1_stdout.tmp`.
- Checkpoints (local, not for git): `skill_kv_distill_ckpt_{SFT,KL}_s{0,1,2}.pt` (LoRA state_dict only, fp32 lora_A/B; ~70MB); `skill_kv_distill_merged/{KL,SFT}_s{0,1,2}.pt` (full plain HF state_dict bf16; ~1.26GB; KL mtime 22:39:17 / 22:40:55 / 22:42:49); `skill_kv_distill_merged/PILOT_KL_s0.pt` (old pilot, ignore).
- Not touched: `skill_kv_distill_summary.md`, `skill_kv_distill_prereg.md`, `skill_kv_distill_verify.py`, `skill_kv_distill_bench.py`; old `arch_test`/`async_dual` untouched; no git push.

## 10. API for timer/auditor

- `sys.path.insert(0, r"E:\file\ai\survive\skill_kv_distill"); import skill_kv_common as C`
- Base/Teacher prompts: `C.build_base_prompt(tok, q)`, `C.build_teacher_prompt(tok, q)` (use config; BBH `mt_short`); WARM: `C.build_teacher_parts(tok, q)` → `prefix_text`, `suffix_text`; `C.split_teacher_ids(tok,q)` → `prefix_ids`, `suffix_ids`, `full_ids` (621/17/638).
- Models: `C.load_base_model("cuda")`; `C.load_lora_model(adapter_path, seed=seed)`; `C.load_merged_model(merged_path)` (plain bf16, no LoRA); `C.merge_lora_weights(model)`; `C.save_merged_state(adapter, out, seed, r, alpha)`.
- Eval: `C.evaluate_model(model, tok, rows, teacher=False, task=..., skill=..., max_new_tokens=..., bs=...)`; `C.load_test_questions()` / `C.load_test_questions(ood=True)`; judge `C.bbh_extract("boolean_expressions", text)` + `C.bbh_norm` / `C.is_correct` for SVAMP.
- BBH frozen prompt builder: `C.get_skill()` returns `{base_system=SYS, rules="", messages=demo turns, n_examples=27, demo_start=1, ...}`; `C.build_teacher_parts` prefix = system + 27×[user, assistant].

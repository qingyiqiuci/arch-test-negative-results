# `skill_kv_distill` 独立审计报告（skill-auditor）

> **审计对象**：`E:\file\ai\survive\skill_kv_distill\` —— Skill KV-Cache 自蒸馏（Qwen2.5-0.5B-Instruct，真实 LLM；In-Context → In-Weights）。
> **审计员**：`skill-auditor`（独立于 runner / timer；只读 runner/timer 产物，只写 `skill_kv_distill_verify.py`、`skill_kv_distill_verify.json/.log`、`skill_kv_distill_audit.md`；未改模型/数据/runs/rollouts/bench 原始文件；未 push）。
> **生成时间**：2026-12-23 22:58（Asia/Shanghai）。
> **可复现命令**：`D:\python1123\python.exe -X utf8 E:\file\ai\survive\skill_kv_distill\skill_kv_distill_verify.py`（纯 CPU；tokenizer + 逐题重抽取/重判分 + 独立权重级 merge 核验 + raw bench 重算；不占 GPU）。
> **机器可读结果**：`skill_kv_distill_verify.json`（每项 PASS/FAIL、逐 seed 表、observations）与 `skill_kv_distill_verify.log`。

---

## 0. 结论摘要（独立判定；阈值全部沿用预注册，未放宽）

| 判定 | 结果 | 一句话依据 |
|---|---|---|
| **Phase 0 门禁** | **PASS** | 最终选定 `BBH:boolean_expressions`：Base **53/100=53.0%**（∈[20,65]%）、Teacher **69/100=69.0%**、**+16.0pp ≥ +15pp**；Skill KV **594 tokens**（∈[512,1500]）；Skill 仅来自 train[1:28]（27 例），无 test 题/答案、无 test-exclusive 13-gram、无同答案近重复；OOD=SVAMP 与 BBH 零重叠。全部旧候选负结果保留。 |
| **H1** | **PASS** | 3/3 seeds KL > Base：KL **67/64/68** vs Base **53/53/53**；recovery **0.875/0.6875/0.9375**，mean **0.8333 ≥ 0.50**。 |
| **H2** | **PASS（仅凭 H2a；H2b FAIL）** | **H2a PASS（3/3 且严格读法也 PASS）**：KL−SFT = **+5.0 / +2.0 / +10.0pp**，mean **+5.67pp**；**H2b FAIL**：OOD_drop(KL) mean **54.78pp** 反而大于 OOD_drop(SFT) **46.33pp**（margin **+8.44pp**，需 ≤−2.0pp）→ H2 仅凭 H2a 成立；两项均报告。 |
| **H3** | **FAIL** | 未取得 `shared_gpu=False` 的正式 `bench.json`（warm B=8 KV bug 致 ABORT；ABORT `shared_gpu=True`）；即使看 ABORT cold 非正式数据：**B=1 TTFT 0.951× / total 0.961×（均 <1.2×）→ 主口径 FAIL**；B=8 TTFT 5.725× / total 2.373×（达标）；Student KV 13.64× 更小、torch 峰值显存更低；warm B=1 TTFT 0.838× / total 0.932×（<1.2×，收益为负）、warm B=8 NOT RUN。详见 §7。 |
| **all_checks_pass** | **False** | 90 项检查：**72 PASS / 18 FAIL**；未通过项：**H2b, F7, M2, M3, M4, H3_formal, H3_excl, H3_raw, H3_ttft_B1, H3_total_B1, H3_ttft_B8, H3_total_B8, H3_all4, H3_mem_kv, H3_mem_peak, H3_warm, H3_sanity, H3**。FAIL 全部保留，未改阈值。 |

**一句话总结**：在 BBH `boolean_expressions` 上，594-token 的 Teacher Skill KV 使 Base 53%→69%（+16pp）；3 seeds 的纯 KL 自蒸馏把 Student 提到 67/64/68%（mean recovery 83.3%，H1 PASS），且 held-out 优于同预算硬 SFT（+5/+2/+10pp，H2a PASS，3/3）；但 **OOD（SVAMP）保留失败**：SFT 掉 46.3pp、KL 掉 54.8pp，KL 的遗忘反而更重（H2b FAIL）；**H3 主口径未全部达标**（cold B=1 加速不足；详见 §7）；merged 与 LoRA 在 bf16 下并非逐题等价（权重级合并 exact；功能等价仅部分成立，详见 §8）。

---

## 1. 审计方法与独立性

- **独立实现**（`skill_kv_distill_verify.py`，不 import runner 的判分/抽取/合并代码）：
  - 答案抽取/判分：按 §P 冻结规则重写。BBH boolean：最后一个 `\b(True|False)\b`（忽略大小写）→ capitalize；SVAMP OOD：`####`/`\boxed` 后最后数值/分数（与旧 `lm_qwen_real.py` 语义一致），数值容差 `1e-4·max(1,|gold|)`，无答案判错。逐题从 raw `text` 重抽取、重判分，再与 runner 记录的 `pred/correct/has_answer/format_ok/acc/no_answer_rate/format_rate` 逐项比对。
  - 指标：从 per-example 重算 Base/Teacher/SFT/KL 的 held-out 与 OOD 准确率、recovery、KL−SFT 差、OOD drop；不读 runner 的 summary 判定。
  - 提示词重建：用 Qwen tokenizer 按 §P 构造 `[system SYS] + 27×(user train[i], assistant "Answer: <target>") + [user q]`，独立重算 skill_tokens=638−44=594，并验证 teacher/base prompt 逐字关系。
  - 泄漏：独立计算 train/test 精确题面重叠、word 13-gram / char 13-gram、整题包含、同答案词序列近重复（`difflib` ratio）、demo→train 映射、demo 答案一致性。
  - 训练公平性：独立重实现 `make_batch_indices`，重算 data-order hash 与 `valid_tokens_total`；核对 SFT/KL 的 init_hash、超参、有效 token 数；独立重算 LoRA 可训参数量（17,596,416）与总参数量（494,032,768 base + LoRA = 511,629,184）。
  - merge：独立用 `model.safetensors` + adapter 权重重算 `W_eff = W + (alpha/r)·B@A` 并逐模块与 merged state_dict 比对（168 模块 × KL/SFT × 3 seeds）；核验无 LoRA key、非目标权重不变、`lm_head` 与 embedding 绑定。
  - H3：从 `runs[]` flat per-request 原始记录重算每轮 mean → 跨轮 median、逐 seed 加速比、KV bytes、峰值显存；独立从 `meta.snapshots` 重算“无其它 python/GPU 进程 + GPU 空闲阈值”。
- **没有做的事（边界）**：未在 GPU 上重跑模型/重生成（CPU 为主，避免与正式 bench 争 GPU）；逐题重判分基于 runner 落盘的 raw `text`，因此“生成文本真实来自所述模型”依赖 runner 代码路径审计 + merge/权重核验 + bench 的 prompt/模型 sanity。未重训模型。未重算大模型 logits（用 runner `merge_check` raw + 独立权重级 exact 核验 + 全量预测一致率替代）。

---

## 2. 时间线、预注册与偏差（全部保留，不掩盖）

### 2.1 关键时间线（文件 mtime，Asia/Shanghai，2026-12-23）

| 时间 | 事件 |
|---|---|
| 21:41:46 / 21:43:05 | `skill_kv_distill_prereg.md` 写定并回填 §P（文本曾写“21:45”，比 mtime 晚 ~3min；属笔误/时钟，已记 deviation；预注册先于任何模型评估成立） |
| 21:46–21:47 | lead 先导探测（SVAMP k=7：Base 56/100、Teacher 59/100，+3pp；不达门禁） |
| 21:48–21:50 | runner probe attempt 1：SVAMP v1（12 demos, 1062 tok）Base 56.67%、Teacher 56.67%（+0.00pp）→ FAIL |
| 21:54–21:55 | attempt 2：SVAMP v2 multi-turn（12 demos, 1019 tok）Base 56.67%、Teacher 46.67%（−10.00pp）→ FAIL |
| 22:02 | attempt 3：BBH boolean k=39（858 tok）Base 51%、Teacher 64%（+13pp）→ FAIL；lead 的 BBH 筛选（其他 8 个任务均不达门禁：Base 过低或无提升；GSM8K +0；SVAMP multi-turn/plain 更差） |
| 22:06:53 | attempt 4：BBH boolean k=29（=train[:29]；638 tok）Base 53%、Teacher 69%（+16pp）→ **PASS**；首次冻结 |
| 22:07:56 / 22:08:17 | attempt 5/6：修正 skill.txt 可读渲染的 “Answer: Answer:” 重复文案（实际 prompt 未变；sha 2e6465d2→d34795f0；两次 Base 53/Teacher 69/638 tok 完全一致）→ 以 attempt 6 重冻结 |
| 22:09–22:15 | 旧 pilot（train[:29]）：SFT 64/100、KL 63/100；**OOD 因误传 BBH skill 作 prompt 而无效**（Base OOD .2867/SFT .0233/KL 0；仅留档）；merge raw `logit_max_abs=2.117, argmax=.9886, pass=False`；KL merged test 64 vs LoRA 63（97/100 一致） |
| 22:19:48 | attempt 7：demo=train[1:30]（29 例，638 tok；移除 near-dup train[0]）→ Base 53、Teacher 67（**+14pp**，差 1 题未过门禁）；auditor 独立诊断发现该窗口仍不达，建议干净窗口；另测 train[2:31] 亦干净且 Teacher 69 |
| 22:21:11–22:21:24 | attempt 8：demo=**train[1:28]**（27 例，**594 tok**）→ Base 53、Teacher 69、+16pp、gate PASS；**正式冻结**（sha 16319e6c…，frozen_at 22:21:24） |
| 22:21:57–22:29 | 新 pilot（150×4，train[1:28]，OOD math prompt）：SFT test .55/OOD 0.000（noans .99，mean_tok 251）；KL test .60/OOD .0067（noans .97）→ 被 kill（OOD 太慢）；仅作 sanity；pilot `recovery`：SFT .5625、KL .4375（<0.5，pilot 未达 H1） |
| 22:30:50 | config 预算由 300×4（1200 samples）改为 **240×8（1920 samples）**；`eval_bs=8`（=probe attempt 8/lead 的 bs=8）；`ood_eval_bs=128`（工程）；见 §2.2 |
| 22:31:15–22:36:42 | 第一轮 phase1（3 seeds 全跑完；runs.json 完整 seeds 但无 summary/merge 列表） |
| 22:37:27–22:37:38 | runner 修 summary/写盘相关 bug 后重启 phase1（结果逐位复现；本报告用最终轮） |
| 22:44:52–22:48:33 | timer 正式独占 bench 启动；warm B=8 因 KV batch bug 崩溃 → 写 `bench_ABORT_shared.*`（非正式）；`shared_gpu=True` 来自崩溃后异常清理把本进程残留记 busy（cold 窗口 10 块快照 other_python=0 / gpu_competitors=0；外部 `skill_kv_preserve` 22:49:58 才起） |
| 22:49:58– | 外部并行任务 `skill_kv_preserve/run_preserve.py` 占用 GPU（非本轮任务，不能协调）；timer `--shared-run --modes cold` 仅完成 Base B=1 即被 lead 终止（22:53:24；无 `bench_shared.json`，不作证据） |
| 22:53:00–22:56:00 | lead 回填 §P.3/§P.4 与 summary H3 段；summary 更新至 22:55:25；auditor 最终 verify 22:56:00（90 checks: 72 PASS/18 FAIL） |
| 22:58 | 本 verify/audit 定稿（无正式 `bench.json`；H3=FAIL；不重跑 bench） |

### 2.2 偏差 / 事故 / erratum（逐条）

1. **候选集扩展（BBH，预先记录）**：prereg §1.1 只列 SVAMP / MultiArith / GSM8K-300；SVAMP v1/v2 与 GSM8K 均不达 +15pp。lead 按用户任务书“结构化规则推理”扩展候选到 BBH，并在 BBH 正式运行前把候选、切分、判分写入 §P；SVAMP v1/v2、BBH 其他任务、BBH k=39、train[1:30]（+14pp）全部作为负/失败 attempt 保留。**属预注册候选扩展，不是事后换任务**；但确实是在看到 SVAMP/GSM8K 负结果后换的任务，报告如实披露。
2. **OOD 任务与判分口径**：目标=BBH 时 OOD 定为 SVAMP test 300（prereg 未预定义 BBH 的 OOD；§P 记录）；OOD 用 **SVAMP 自己的 math system `Solve the math problem step by step... ####`**、无 Skill、`max_new_tokens=256`、batch=128（工程），四组同抽取/判分。**旧 pilot 的 OOD 数字因误用 BBH system/Skill 作废（仅留档）**；正式 OOD 以修正后为准。`ood_eval_bs` 32→128 为纯工程变更，Base OOD=167/300=55.67%（不是 lead 预估的 56.67%；同一协议下比较，不影响 H2b 定义）。
3. **Skill demo 选择变更（诚实披露，已在正式 phase1 前）**：初版 train[:29]（attempt 4–6，638 tok，Base 53/Teacher 69）中 demo1=train[0] 与 test[85] 的词序列完全相同（仅括号不同）、同答案 False、语义等价（BBH 原始 train/test 本身有 27 对这类近重复）。严格按 prereg “无实质泄漏”，auditor 判为 1/100 实质近重复并报 lead；lead 裁决换 demo。train[1:30]（移除 train[0]）Teacher 降为 67（+14pp，差 1 题失败）；最终 train[1:28]（27 例，594 tok）无同答案近重复且 Base 53/Teacher 69（+16pp）过门禁。旧 attempts 4–7 全部保留。**Train/test 精确题面始终 0 重叠；Skill 始终只含 train 题。**
4. **Skill token 594 < 优选 800–1300**：仍在硬门禁 [512,1500] 内，但低于 prereg §2 的“优选 800–1300”，H3 的 Teacher prefill 成本因此偏小；已记 deviation，H3 真实倍率如实报告。
5. **训练预算冻结后变更（pilot 后）**：22:21:24 冻结 `steps=300, bs=4`（1200 samples）；150×4 pilot（SFT .55/KL .60，KL recovery .4375<0.5）之后，22:30 改为 `steps=240, bs=8`（1920 samples；warmup 20、优化器/LR/判据不变）。pilot 的 **test** 数字已观测，且 runner 的 `budget_note` 引用了更早 pre-fix 240×8 pilot 的 .64/.63 → **预算选择可能受 test/pilot 影响，属探索性调参**。SFT/KL 完全对称、仍在 prereg 示例范围（steps 200–400、bs 4 或按显存），H1/H2 阈值未动；H1/H2 以最终 3 seeds 重测为准；报告保留 150×4 与 240×8 两组 pilot 结果。**这是本次审计最需要读者注意的偏差。**
6. **merge 口径（pilot 后、正式 phase1 前）**：权重级合并 exact（168/168 bf16 exact、非目标 0 diff）；但 bf16 前向使 merged 与 LoRA 的 logits 有差（pilot raw：max_abs 2.117、argmax 98.86%、0.15 阈值 pass=False）。runner 的 raw 0.15 检查保留原样（未改阈值，正式 6/6 均 pass=False）；另加“功能等价”检查（前 16 固定 test：last-token top1 / greedy token ids / pred / correct 100%）。正式结果：**s0 KL 功能等价 15/16（FAIL）**、s1/s2 KL 16/16、SFT 3/3 16/16（详见 §8）；全 test 预测一致率 KL s0 97/100、s1 97/100、s2 96/100（merged 66/63/64% vs LoRA 67/64/68%），SFT 3/3 100/100。H1/H2 用 LoRA 评估，H3 用 merged；报告披露全部一致率与 acc 差。`M2`（raw 0.15）与 `M4`（全量逐题一致）判 **FAIL**，`M3` 功能等价亦因 s0 KL 判 **FAIL**；不掩饰。
7. **元数据 erratum**：config 的 `system_prompt`/`chat_messages` 曾短暂保留 SVAMP 旧文案（22:06:53 冻结），22:08:17 重新冻结时已改为 BBH SYS + multi-turn 29 demos；最终 config 与 probe/selected/skill sha 一致。skill.txt 渲染曾出现 “Answer: Answer:” 重复（已修；实际 prompt 始终为 `Answer: <target>`；attempt 4/5/6 逐题与 token 数一致）。
8. **OOD prompt 事故**：旧 pilot（train[:29]）OOD 传了 BBH skill 作 base_system（导致 0–2% 假遗忘）；auditor 发现后 runner 加 `ood_base_skill()`，正式 OOD 用 SVAMP math prompt（Base OOD 55.67%、noans 0、mean_tok 176.9），**旧数字仅留档、不用于 H2b**。
9. **预注册文本口径**：prereg §2 数值抽取/`####` 规则不适用于 BBH boolean；§P 将判分改为 `extract_boolean`（最后一个 True/False→capitalize；无答案错；四组同 parse），system prompt 改为 BBH SYS；Skill 由 system-text 改为 multi-turn chat demos。均已在正式运行前写入 config/§P（见 §P 最终版本），auditor 按该规则独立重判。
10. **外部 lead 探测记录**：`_lead_probe_svamp.json`、`_lead_probe_gsm8k.json`、`_lead_probe2_*.json`、`_lead_bbh_screen.json`、`_lead_bbh_test.json` 与 `_lead_*.py` 留在同目录；其中仅 lead k=7（SVAMP）被我的 G1 自动读到；**其他 lead BBH 任务筛选未进 `probe.attempts`**（probe.attempts 只含 SVAMP v1/v2、BBH boolean 的 39/29/29/29/27 共 8 次 formal attempts）。负结果可查于上述文件与 §P；记为 deviation（记录位置不完整，但无隐藏成功候选）。
11. **预测截断/无答案**：BBH 答案短（2–4 tokens），无截断；SVAMP 旧 v1 probe 中 Base 有截断（max_new=256，mean_tok 176.8），最终正式任务为 BBH，不涉及。OOD 上 SFT 在 SVAMP 常生成 256-token 长文（noans 99%、mean_tok 251）→ OOD 评测慢但有效（无答案判错）。
12. **`eval_bs=8`**：与 probe attempt 8 / lead 的 bs=8 一致（Base/Teacher 53/69 逐题复现）；test eval 用 8，OOD 用 128；均写入 config/runs.meta.ood_protocol。

---

## 3. Phase 0 门禁独立核验（最终选定：`BBH:boolean_expressions`）

### 3.1 候选/调参 attempts（`skill_kv_distill_probe.json`，全部保留）

| attempt | 时间 | 任务 | demos / tokens | Base | Teacher_KV | Δ | gate |
|---|---|---|---|---|---|---|---|
| 1 | 21:50:10 | SVAMP v1 system-text | 12 / 1062 | 170/300=.5667 | 170/300=.5667 | +0.00pp | FAIL |
| 2 | 21:55:19 | SVAMP v2 multi-turn | 12 / 1019 | 170/300=.5667 | 140/300=.4667 | −10.00pp | FAIL |
| 3 | 22:02:37 | BBH boolean | 39 / 858 | 51/100=.51 | 64/100=.64 | +13.00pp | FAIL |
| 4 | 22:06:53 | BBH boolean train[:29] | 29 / 638 | 53/100=.53 | 69/100=.69 | +16.00pp | PASS（后因近重复弃用） |
| 5 | 22:07:56 | 同上（skill.txt 渲染修正） | 29 / 638 | 53 | 69 | +16.00pp | PASS |
| 6 | 22:08:17 | 同上（重冻结） | 29 / 638 | 53 | 69 | +16.00pp | PASS |
| 7 | 22:19:48 | BBH boolean train[1:30] | 29 / 638 | 53 | 67 | +14.00pp | FAIL |
| **8** | **22:21:24** | **BBH boolean train[1:28]** | **27 / 594** | **53/100=.53** | **69/100=.69** | **+16.00pp** | **PASS（最终冻结）** |

- **外部 lead 先导**（存档于同目录，不进入 probe.attempts）：SVAMP k=7：Base 56/100、Teacher 59/100（+3pp）；GSM8K k=6：23/80 vs 23/80（+0）；SVAMP multi-turn k=5：49/80 vs 40/80（−11.25pp）；SVAMP plain k=7：15/80 vs 1/80；GSM8K plain k=5：7/80 vs 6/80；BBH 其他任务 dev 筛选：tracking Base .10–.35/Teacher .20–.275、logical_deduction Base .075–.30/Teacher .30–.45、ruin_names .325/.025–.333、web_of_lies .533/.50、object_counting .067/.167、date .05/0、multistep .033/.033、boolean k=18 .625/.50 → 均不满足（Base 过低或无提升）。这些支持“候选扩展/负结果”记录；其中 BBH 其他任务未写入 probe.attempts（见偏差 10）。

### 3.2 最终 attempt 8 独立重算（auditor 自己的抽取/判分）

| 指标 | 记录值 | 独立重算 | 判定 |
|---|---|---|---|
| Base 正确/总数 | 53/100 = .5300 | **53/100 = .5300**（逐题 0 mismatch；无答案 0；格式合法 1.000） | PASS；∈[20,65]% |
| Teacher_KV 正确/总数 | 69/100 = .6900 | **69/100 = .6900**（0 mismatch） | PASS |
| Teacher−Base | +16.00pp | **+16.00pp**（5/69 作） | PASS；≥+15pp |
| Skill KV tokens | 594（teacher 638 − base 44，3 个 probe 题恒定） | **独立 tokenizer 重算 594**（train q[0],q[1],q[50],q[7] 均 594；teacher 638/base 44） | PASS；∈[512,1500] |
| 逐题覆盖 | 100/100，无重复 | 100/100；id/question/gold 与 `data/bbh/boolean_expressions.json` test[150:250] 全一致 | PASS |
| OOD 独立性 | SVAMP | BBH train∩SVAMP test=0；BBH test∩SVAMP test=0；SVAMP 题面不在 Skill | PASS |
| 选中/冻结 | selected=attempt 8；gate.pass=True；frozen_at 22:21:24 | 一致 | PASS |

### 3.3 Skill 构成与泄漏（独立核验）

- Skill 文本：`SKILL: boolean expressions` + `End with exactly one line Answer: True or Answer: False.` + “Worked examples (multi-turn; assistant replies are only the final answer)” + **27 个 `User:/Assistant: Answer: <target>` 示范**。
- **Demo 来源**：27/27 题面逐字匹配 BBH **train**（train_index 1..27；id `bbh-boolean_expressions-001..027`）；0 个匹配 test；demo 答案 27/27 与对应 train gold 一致（`Answer: True/False`）。`runs.skill.examples` 的 train_index/id/gold 也全部对回 train。
- **整题/13-gram/近重复**：
  - test 题面**整题**出现在 Skill 中：**0**（精确归一化子串检查）。
  - word 13-gram：Skill 与 test 共享 **0** 个（test-exclusive=0）；char 13-gram 命中 98/300 test 题（短 boolean 表达式的通用词/模板短语，属自然重合，仅记录）。
  - 同答案近重复（BBH 布尔词表极小，集合 Jaccard 无意义；采用**词序列 `difflib` ratio ≥0.97 且同答案**为“实质近重复”）：**0 对**（最大同答案 ratio < 0.97；最大 jaccard=1.0 的 demo6↔test183 为同词集不同词序且答案相反 False vs True，不构成泄漏）。
  - 对照：旧 train[:29] 有唯一 1 对近重复（train[0]↔test[85]，ratio=1.0、词序列相同、同答案 False、仅括号差异）；train[1:30] 为 0 对但 +14pp 未过门禁；最终 train[1:28] 0 对。BBH 原始 train[:150] 与 test[150:250] 之间有 27 对“词序列相同且同答案”的近重复（数据生成属性；精确题面重叠 0）；结论：**Skill 仅来自 train、无 test 题/答案；Skill 与 test 无实质近重复**。
- **Teacher prompt 独立重建**：`[system SYS] + 27×(user demo_q, assistant "Answer: <target>") + [user q]` 与 runner prompt token 数一致；`len(teacher_ids)−len(base_ids)=594`（train q 0/1/7/50 均 594）；Teacher prompt 仅在 base prompt 基础上插入 27 个 demo 轮次，final user/assistant 后缀逐字相同；Base/Student prompt = `[system SYS, user q]`，无 Skill。**Skill 与训练目标隔离**：Student 只见 base prompt + rollout tokens；demo 不直接进入 Student 目标（仅通过 Teacher 在无标签 train query 上的 rollout 间接影响，符合 prereg）。
- **说明**：训练 queries 为全部 150 条 train（含 27 条 demo 题）；两者都属 train，无 test；prereg 允许 train 保留清单。Student 在 demo 题上也会收到 Teacher rollout 训练，不构成 test 泄漏。

---

## 4. 泄漏 / 公平性 / 数据审计

| # | 检查 | 结果 | 证据 |
|---|---|---|---|
| L1 | rollout 仅来自 train query（逐条 idx/id/question 对应；0 test） | PASS | 150/150 行对应 BBH train[0:150]；in_test=0；not_train=0 |
| L2 | rollout 记录无 gold 字段；长度/答案/格式/keep 可独立重算 | PASS | gold_fields=[]；n_completion_tokens==len(ids) 150/150；`extracted_answer`/`has_answer`/`format_ok` 独立重算一致；keep 按 `min_completion_tokens=2`、非空、不去重（BBH 二元答案不去重，避免偏置）重算一致 |
| L3 | rollout 过滤不看 gold/正确性 | PASS | 代码审计 C3：谓词仅 `n_tok<2`、空文本、重复（本次关）→ keep 重算 0 mismatch |
| L4 | rollouts_meta 与逐行 raw 一致 | PASS | n_kept=150/150；kept_idx_hash、question_sha256_stream、leakage.ok=True 均一致 |
| L5 | 每条 rollout：teacher_prompt_tokens − base_prompt_tokens = Skill tokens | PASS | 150/150 条差=594（teacher 638, base 44） |
| L6 | rollout 无 test 题面/无 train 外 query | PASS | 0 泄漏 |
| F1 | SFT/KL 同有效 token 数、同数据顺序 | PASS | 独立重算 batch stream hash（`sha256("i,j;...")`）与 `valid_tokens_total=7680`（240×8 样本 × 4 tokens）与 SFT/KL diag 完全一致，逐 seed 相同 |
| F2 | 同 LoRA rank/alpha/targets/初始化 | PASS | r=32 alpha=64，7 线性层×24；SFT/KL `init_hash` 逐 seed 完全相同；独立重算 trainable=17,596,416（=168 模块 × A/B）、total=511,629,184（base 494,032,768 + LoRA）；adapter 实际 336 keys、全为 lora_A/lora_B |
| F3 | 同 steps/bs/lr/warmup/betas/wd/clip/schedule | PASS | SFT/KL 训练诊断逐项相同：240 steps、bs=8、lr=3e-4、wd=0、clip=1.0、cosine warmup=20、min_lr_ratio=0.1、betas(0.9,0.95) |
| F4 | 完全同一批 rollout | PASS | 单一 rollouts.jsonl；`runs.rollouts.n_kept=150`；同一 `exs` 列表与同一 `batches` 分别传入 SFT/KL；数据流 hash 相同 |
| F5 | 无 NaN/Inf；steps_run=240 | PASS | 6/6 轨迹 loss 有限、nan_or_inf=False；KL loss 0.48/0.92/…→0.0003–0.0005，SFT 0.77/1.35/1.07→~0.0001 |
| F6 | 可训/total 参数符合 Qwen2.5-0.5B | PASS | 见 F2（base 参数由 safetensors header 独立求和） |
| F7 | merged vs LoRA 功能等价 | **FAIL** | s0 KL 前 16 题 greedy 15/16、pred 15/16（merged 66% vs LoRA 67%）；s1/s2 KL 与 SFT 3/3 为 16/16。见 §8 |
| M1 | 独立权重级 merge | PASS | 6/6 adapter：168/168 模块 `W_eff=W+2·B@A` 与 merged 误差 ≤1.9e-3（bf16 舍入）；非目标权重与 base 逐位相同；merged 无 lora key；`lm_head` 与 embed 绑定；target 权重 161–168/168 相对 base 有变化（部分 B 行为 0） |
| M2 | runner raw 0.15/argmax 100% | **FAIL** | 6/6 raw 均 pass=False：last-64 logit max_abs ≈ 1.63–4.38（阈值 0.15）；argmax 97.2–98.9%（非 100%）；原始数字保留、阈值未改 |
| M3 | 功能等价（前 16 固定 test 100% greedy/pred） | **FAIL** | 5/6：s0 KL 15/16 失败；其余 16/16 |
| M4 | 全量 test 预测逐题一致 | **FAIL** | KL：s0 97/100（merged 66% vs LoRA 67%）、s1 97/100（63 vs 64）、s2 96/100（64 vs 68）；SFT：s0/s1/s2 均 100/100；merged 未做全 OOD（仅 16 题功能 sanity；H2 用 LoRA 全 300） |

- **SFT/KL 唯一区别 = loss**：SFT = 对 rollout tokens（含 EOS，prompt mask −100）的 hard-label CE（`out.loss`）；KL = 同 mask/同 token 位置/同有效 token 数的 token-level forward KL（`KL(p_T||p_S)=Σp_T(log p_T−log p_S)`，temperature=1.0，λ=1.0，纯软蒸馏无 CE，按有效 token 平均）；Teacher 仅 KL 前向（`@torch.no_grad()`，纯 base 无 LoRA）；student logits 与 teacher logits 均取 rollout token 位置（`start=prompt_len−1`，`n_tok=nc`）；teacher 带 Skill KV，student 不带。
- **无 gold 用于训练/过滤**：代码审计 C3/C9 + rollout 记录无 gold 字段；训练只消费 `completion_ids` / teacher logits，无 `gold`/`is_correct`；模型选择不基于 test（除 Phase0 门禁/候选与预算调整偏差已披露）。
- **eval 抽取/判分一致**：四组共用 `C.evaluate_model → C.score_examples → bbh_extract/bbh_is_correct`（BBH）或 `extract_answer/is_correct`（OOD SVAMP）；auditor 按 §P 独立重判，test 4 组 × 3 seeds 与 OOD 4 组 × 3 seeds 共 24 个 block 全部 0 mismatch、0 缺失、0 重复，gold 全对源。OOD 四组无 Skill（Teacher OOD 与 Base OOD 逐题完全相同：167/300）。
- **3 seeds**：SFT/KL 各 seed 0,1,2 adapter + merged 齐全；Base/Teacher 复用 probe attempt 8（逐题输出与 probe 完全一致），OOD Base/Teacher 只评一次并跨 seed 复用（确定性）。

---

## 5. H1（技能内化与泛化）——独立重算

判据：3/3 seeds 上 KL held-out > Base，且 mean recovery = mean((KL−Base)/(Teacher−Base)) ≥ 0.50。

| seed | Base | Teacher_KV | Student(KL) | KL−Base | recovery |
|---|---|---|---|---|---|
| 0 | 53/100 = .5300 | 69/100 = .6900 | **67/100 = .6700** | +14.0pp | **0.8750** |
| 1 | 53/100 = .5300 | 69/100 = .6900 | **64/100 = .6400** | +11.0pp | **0.6875** |
| 2 | 53/100 = .5300 | 69/100 = .6900 | **68/100 = .6800** | +15.0pp | **0.9375** |
| mean | .5300 | .6900 | **.6633** | +13.33pp | **0.8333** |

- KL > Base：**3/3**（67>53、64>53、68>53）。
- mean recovery = (0.8750+0.6875+0.9375)/3 = **0.8333 ≥ 0.50**。
- **H1 = PASS**。KL held-out 的 3 seeds 为 64–68%（mean 66.33%）；相对 Teacher 69%，收回了约 83% 的 Teacher−Base 差距。
- 参考（不用于 H1 判定）：SFT held-out 62/62/58%；merged KL（H3 权重）**66/63/64（mean 64.33%）**，LoRA 为 67/64/68（mean 66.33%）；按 merged-primary 做敏感性：H1 mean recovery = (0.8125+0.625+0.6875)/3 = **0.7083**，3/3 > Base，仍 PASS（H2a 以 merged 计：66−62=+4、63−62=+1、64−58=+6 → 3/3、mean +3.67pp，仍 PASS；H2b 仍 FAIL）；正式 H1/H2 以 prereg 指定的 LoRA eval 为准，merged 结果仅敏感性。

---

## 6. H2（分布保持 / 抗遗忘）——H2a 与 H2b 两项都报告

### 6.1 H2a：held-out 优于 SFT_hard

判据（prereg 字面）：3/3 seeds Student > SFT，**或** mean Student−SFT ≥ +2pp 且 ≥2/3；更严格读法：3/3 且 mean ≥ +2pp。

| seed | KL | SFT_hard | KL−SFT |
|---|---|---|---|
| 0 | .6700 (67) | .6200 (62) | **+5.00pp** |
| 1 | .6400 (64) | .6200 (62) | **+2.00pp** |
| 2 | .6800 (68) | .5800 (58) | **+10.00pp** |
| mean | .6633 | .6067 | **+5.67pp** |

- 3/3 seeds KL > SFT（+5/+2/+10pp），mean +5.67pp ≥ +2pp → **H2a PASS（预注册字面与更严格读法均 PASS）**。
- SFT 的 held-out recovery = 0.5625 / 0.5625 / 0.3125（mean **0.4792**，未过 50%；H1 只判 KL）；KL recovery mean 0.8333。即 KL 既更接近 Teacher，也比硬 SFT 高 5.67pp。

### 6.2 H2b：OOD 保留（SVAMP test 300；无 Skill；math prompt；max_new=256）

判据：KL recovery mean ≥ 0.50 **且** mean OOD_drop(KL) ≤ mean OOD_drop(SFT) − 2.0pp，其中 OOD_drop = Base_OOD − Student_OOD。

| seed | Base_OOD | SFT_OOD | KL_OOD | OOD_drop(SFT) | OOD_drop(KL) | margin(KL−SFT) |
|---|---|---|---|---|---|---|
| 0 | 167/300=.5567 | 25/300=.0833 | 2/300=.0067 | 47.33pp | **55.00pp** | +7.67pp |
| 1 | 167/300=.5567 | 51/300=.1700 | 4/300=.0133 | 38.67pp | **54.33pp** | +15.67pp |
| 2 | 167/300=.5567 | 8/300=.0267 | 2/300=.0067 | 53.00pp | **55.00pp** | +2.00pp |
| mean | .5567 | .0933 | .0089 | **46.33pp** | **54.78pp** | **+8.44pp** |

- KL recovery mean = 0.8333 ≥ 0.50 ✓，但 mean OOD_drop(KL)=54.78pp **大于** mean OOD_drop(SFT)=46.33pp，margin=+8.44pp，远不满足“≤ OOD_drop(SFT) − 2.0pp”（需 ≤ −2.0pp）。→ **H2b FAIL**。
- 真实图景：在 BBH 上训练（无论 SFT 还是 KL）都会严重破坏 SVAMP 算术能力：Base OOD 55.67% → SFT 9.33%（仍保留少量）、KL 0.89%；**KL 的 OOD 遗忘比 SFT 更重**（与“软目标保留分布”的期待相反；可能因 KL 学生更贴近 Teacher 的 BBH 短答分布）。SFT 在 SVAMP 上常输出 256-token 长文（noans 99%，mean_tok 251）；KL 输出极短（mean_tok 3.1，noans 97%），几乎全无答案 → 两者 OOD 均远低于 Base。
- OOD 口径核验：Teacher OOD 与 Base OOD 逐题文本/预测完全相同（无 Skill、无 LoRA；167/300）；Base OOD noans=0、fmt(####)=0、mean_tok=176.9 → 确认使用 SVAMP 自己的 math prompt 而非 BBH SYS；四组同抽取/判分（numeric）。
- **H2 总判定：PASS（仅凭 H2a；H2b FAIL）**。按 prereg “至少一条且无严重退化”：H2a 满足，故 H2=PASS；但必须同时看到 **H2b 明确 FAIL、KL 的 OOD 掉点比 SFT 更大（54.78pp vs 46.33pp）、KL OOD 仅 0.89%**——这是严重的分布保持失败，H2 的 PASS 不能解读为“抗遗忘”。若读者要求“无严重退化”须同时成立，则 H2 应读作“仅 held-out 优势成立、OOD 保持失败”。auditor 不改变 prereg 的 OR 判定，但明确记录此限制。

### 6.3 参考：pilot（非正式证据，保留）

- 新 pilot（150×4，train[1:28]，修正 OOD）：SFT test 55/100=.550、OOD 0/300（noans .99，mean_tok 251）；KL test 60/100=.600、OOD 2/300=.0067（noans .97）；Base test 53、Teacher test 69；pilot H1：KL recovery=(60−53)/16=.4375 <0.5（未达）；H2a：KL 60>SFT 55（+5pp，单 seed）；H2b：OOD drop KL 55.0 vs SFT 55.67 → margin −0.67pp（仍不满足 ≤−2pp）。
- 旧 pilot（pre-fix，240×8，train[:29]；OOD 用错 BBH prompt，作废仅留档）：SFT test .640、KL test .630；Base OOD .2867（无效）、SFT OOD .0233、KL OOD 0（无效）。
- 旧 pilot merge：raw `logit_max_abs=2.117, argmax=.9886, pass=False`；KL merged test .640 vs LoRA .630（97/100 一致）；SFT merged .640 vs LoRA .640（84/100 一致，16 题翻转）。

---

## 7. H3（真实推理墙钟 / 显存）—— 独立判定 **FAIL**

**预注册判据**：独占 GPU（`shared_gpu=False`；无其它 python / GPU 计算进程）；cold per-request TTFT 加速 ≥1.2× **且** 总生成墙钟加速 ≥1.2×，**B=1 与 B=8 均满足**（3 seeds mean；逐 seed 报）；Student 峰值 KV/总显存 < Teacher（B=1 & B=8）；warm 次级必报（不作主判据）。

### 7.1 正式 bench 状态：未取得独占正式结果 → H3 = FAIL

- **`skill_kv_distill_bench.json/.md` 不存在**（正式独占 run 未成功）。因此 verify 的所有 formal H3 检查（`H3_formal/excl/raw/ttft_B1/total_B1/ttft_B8/total_B8/all4/mem_kv/mem_peak/warm/sanity/H3`）**全部 FAIL**（“missing/invalid formal bench”）。
- **`skill_kv_distill_bench_ABORT_shared.{json,md,log}`（22:48:33，7,023,137 B）是中止记录，不是正式结果**：
  - warm B=8 时 KV cache batch bug：`RuntimeError: The expanded size of the tensor (4) must match the existing size (8) ... Target [4,-1,-1,-1] Tensor [8,2,621,64]`；`meta.error` 非空、`meta.shared_gpu=True`、warm B=8 无数据 → 不构成 formal。
  - `shared_gpu=True` 的归因（timer）：cold 窗口 22:44:56–22:48:03 的 **10 个块后快照均为 other_python=0 / gpu_competitors=0**；外部并行任务 `skill_kv_preserve/run_preserve.py` 22:49:58 才启动（cold 结束后）；ABORT 的 shared 标志来自**崩溃异常路径未清理**（最后 `after` 快照把本进程残留 3614MiB/95% 记为 busy）+ warm B=8 崩溃，而非 cold 期间的竞争者。auditor 记录该归因，但按预注册 ABORT 仍**不能**作为正式独占结果。
  - timer 随后 `--shared-run --modes cold`（22:52:20）仅完成 Base B=1 即被 lead 终止（`skill_kv_distill_bench_shared.log` 22:53:24；受外部 preserve 占用 75% GPU 污染；**无 `bench_shared.json`**）→ 不作任何证据。
- **H3 判定 = FAIL**：即使把 ABORT cold 当作 explorer（见 7.2），**B=1 的 TTFT 与 total 均 <1.2×**（预注册合取不满足）；且无 `shared_gpu=False` 的完整正式 run、warm B=8 未测、warm 次级未完整。不能宣称“去掉 Skill KV 后推理更便宜”。

### 7.2 ABORT cold 数据（非正式、exploratory；raw 完整：B=1/B=8 × Base/Teacher/Student s0–2 × 25 measured rounds × 16 题；warmup 排除）

auditor 从 ABORT JSON `runs[]` 原始逐请求样本独立核验：每轮 mean → 跨轮 median；逐 seed 加速比；与 ABORT `verdict.cold_ratios` 一致（其 `verdict.H3=FAIL`）。

| cold 口径 | B=1 Teacher / Student s0,s1,s2 | B=1 加速 Teacher/Student (per-seed → mean) | B=8 Teacher / Student s0,s1,s2 | B=8 加速 (per-seed → mean) | 判据（≥1.2×） |
|---|---|---|---|---|---|
| **TTFT** | T 19.1ms；S 19.4 / 20.5 / 20.2ms | **0.983 / 0.928 / 0.942 → 0.951×** | T 120.0ms；S 21.1 / 20.9 / 20.9ms | **5.681 / 5.744 / 5.751 → 5.725×** | B=1 **FAIL**；B=8 PASS |
| **total wall** | T 69.1ms；S 69.3 / 74.7 / 71.9ms | **0.997 / 0.925 / 0.961 → 0.961×** | T 172.1ms；S 72.9 / 72.8 / 71.9ms | **2.361 / 2.364 / 2.393 → 2.373×** | B=1 **FAIL**；B=8 PASS |

- Base（参考）：B=1 TTFT 22.1ms / total 54.0ms；B=8 TTFT 21.6ms / total 74.3ms。
- 输出长度：Teacher 与 Student 均约 4 tokens（`Answer: True/False` + EOS），无长度混杂；B=1 的 Teacher 与 Student 总时延几乎相同（固定 launch/sync + 4 token decode 主导），B=8 的 Teacher 因 621-token Skill prefix 的 **批量 prefill** 明显变慢（TTFT 120ms vs 21ms）→ 加速来自 batch prefill，不是单请求。
- **B=1 两项均 <1.2×（0.951× / 0.961×）** → 预注册 H3 主口径（B=1 与 B=8 均满足）**不成立**；B=8 的 5.725× / 2.373× 达标。

### 7.3 KV / 显存（ABORT cold；非正式）

| 指标 | B=1 Teacher | B=1 Student（3 seeds mean） | B=8 Teacher | B=8 Student（mean） |
|---|---|---|---|---|
| KV bytes end（实测，padded theory 逐请求相等） | 7,876,608 B | 577,536 B（**13.64× 更小**；prefill 14.5×↓） | 63,012,864 B | 4,620,288 B（**13.64× 更小**） |
| KV 理论 per-token | 12,288 B/token（2(K,V)×24 层×2 kv heads×64×2B） | 同 | 同 | 同 |
| torch 峰值 allocated（measured rounds） | 1032.0 MiB | 961.5 MiB（**−70.5 MiB，1.073×**） | 1535.5 MiB | 977.4 MiB（**−558.1 MiB，1.571×**） |
| torch 峰值 reserved | 1066.0 MiB | 1014.0 MiB | 1674.0 MiB | 1022.0 MiB |
| nvidia-smi 采样峰值（warmup/memory pass，0.08s） | 2706.0 MiB | 2762.3 MiB（B=1 学生均值略高；桌面/采样噪声） | 3379.0 MiB | 3075.0 MiB |

- **Student KV bytes 明确低于 Teacher（13.64×）且实测 == padded theory**；torch 峰值 allocated/reserved 均更低（B=1 −70.5 MiB；B=8 −558.1 MiB）。**nvidia-smi 采样 B=1 学生均值反而略高**（含桌面/并行 preserve 噪声；timer 明示勿作判据）→ “峰值总显存更低”仅在 torch allocator 口径成立；nvidia-smi 口径 B=1 不稳定，如实报告。
- 显存判据（Student KV/峰值 < Teacher）：ABORT 的 criteria 为 `B1/B8_student_kv_lt_teacher=True`、`B1/B8_student_peak_allocated_lt_teacher=True`；但正式 run 未取得，不能据此判过。

### 7.4 warm 次级口径（必须报；ABORT / 未完成）

- **warm B=1**（Teacher 复用 Skill KV；Student/Base 无 KV 的 warm 路径 = cold，复用 cold 数据）：Teacher warm TTFT **16.8ms** / total **67.0ms** vs Student cold → TTFT **0.838×**（per-seed 0.866/0.818/0.830）、total **0.932×**（0.967/0.898/0.932）。→ **warm 下 TTFT 不达 1.2×（实为负收益）**；按 prereg 必须明确写“**加速主要来自 cold skill prefill，warm-cache 稳态 TTFT 收益有限（本任务为负）**”。Skill 预填充 single(batch1) GPU 24.5ms、KV 7,630,848 B。
- **warm B=8：NOT RUN**（warm B=8 的 KV batch bug；代码已修并有 non-formal 单测 `smoke_warm8fix.*`，未正式重测）。**ABORT md 中 warm B=8 行（5.725×/2.373×）是缺失 Teacher_warm 时 fallback 到 cold 的假值，不得当 warm 引用**（ABORT JSON `sanity.warm_vs_cold_teacher_token_ids` 只有 "1"）。
- `H3_warm` 记 FAIL（warm 次级报告不完整），并记 deviation。

### 7.5 ABORT 内的 model/merge sanity（非正式；与 H1/H2 的 LoRA 一致性）

- 权重级 recompute：**168/168 exact**（max|Δ| 0.00150 / 0.00123 / 0.00188；non-target 0；changed 168/168）→ 与 auditor 独立 M1 一致。
- merged vs LoRA（bench）：last-token logits max|Δ| 0.375 / 0.297 / 0.243、top1 **8/8**、greedy64 **4/4**；**固定 16 题完整 greedy：s0 15/16**（token ids / pred / correct 均 15/16；merged 12 vs LoRA 13；不一致题 `bbh-boolean_expressions-159` gold=True，merged=False，LoRA=True）、**s1 16/16**（11 vs 11）、**s2 16/16**（12 vs 12）→ **与 §8 M3（s0 KL 功能等价 15/16 FAIL）完全一致**（bench 的 4/4 只是前 4 题，未覆盖 159）。
- merged 模型 `n_LoRALinear=0`（unmerged 168；params 494,032,768=base）；warm-vs-cold token ids 仅 B=1 可算：16/16 一致。
- 最后轮 cold 答案（16 题）：B=1 Base 10/16、Teacher 11/16、S0 12/16、S1 11/16、S2 12/16；B=8 Base 12/16、Teacher 12/16、S0 12/16、S1 11/16、S2 12/16；全部 EOS；Teacher 638 / Base 44 / Student 621 / skill 594 tokens。

### 7.6 H3 结论

**H3 = FAIL**。原因（独立于“是否 ABORT”）：
1. **B=1 cold TTFT 0.951× 与 total 0.961× 均 <1.2×**（预注册要求 B=1 与 B=8 均满足；B=8 5.725×/2.373× 达标）——即使把 ABORT cold 当 explorer，主口径已不成立；
2. 没有 `shared_gpu=False` 的正式完整 run（warm B=8 bug 致 ABORT；`shared_gpu` 标志为 True；之后 shared-run 只完成 Base B=1 块即终止）；
3. warm 次级不完整：warm B=1 为 0.838×/0.932×（<1.2×，收益为负），warm B=8 NOT RUN。
正面事实：Student KV bytes 只有 Teacher 的 1/13.64，torch 峰值显存更低（−70.5 / −558.1 MiB）；B=8 批量下 Teacher 的 Skill prefill 成本显著（5.725×/2.373×）。**因此“去掉 Skill KV 更便宜”只在 B≥8 的批量 prefill 场景成立；B=1 单请求不成立。**

---

## 8. merge 等价性（权重级 / 原始 logit / 功能 / 全量；不掩饰 FAIL）

1. **权重级（auditor 独立，PASS）**：对 KL/SFT × seed 0/1/2 的 adapter（336 keys、全为 lora_A/lora_B、fp32）与 merged state_dict 独立重算：`W_eff = W_base.fp32 + (alpha/r)·B@A`（alpha/r=2），转 bf16 后与 merged 对应 target 权重比较：**168/168 模块 bf16 精确相等**（max fp32 误差 1.2–1.9e-3，即 bf16 舍入级）；非目标权重与 base 逐位相同（0 diff）；merged 无任何 lora key；`lm_head.weight` 存在且与 `model.embed_tokens.weight` 完全相同（base safetensors 290 keys，merged 291 keys，唯一多出 `lm_head.weight`）。target 权重相对 base 的最大改变量 0.008–0.013；164/168（s0 KL）、161/168（s1 KL）、… 有 >1e-3 变化（个别 B 行为 0 属训练结果）。→ **合并公式/权重正确，merged 确为 KL/SFT adapter 的合并权重，无 LoRA/KV 残留**。
2. **原始 logit 检查（runner 原阈值 0.15 / argmax 100%，保留不改；FAIL）**：6/6 adapter 均 `pass=False`；last-64 logits `max_abs` = **1.625 / 2.000 / 2.375 / 2.6875 / 2.7891 / 4.3789**（KL s0/s1/s2 = 2.000/4.379/2.789；SFT s0/s1/s2 = 1.625/2.375/2.688；阈值 0.15），argmax 一致率 **95.45–99.43%**（非 100%）。原因是 bf16 结合律/舍入：LoRA 前向在 bf16 autocast 下分别算 `Wx + 2·B(Ax)`（中间激活每层 bf16），merged 是 `bf16(W+2BA)x`；auditor 在 CPU 上复现（2–8 prompts：max 0.62–0.88 logit diff），并试了 3 种合并公式（fp32 BA / bf16 AB / bf16 delta）均不能消除 → 属 bf16 数值本质，非公式错误。**阈值未改，raw pass=False 如实保留。**
3. **功能等价（pilot 后、phase1 前 §P erratum；FAIL）**：前 16 固定 test（raw 150..165）上：last-token top-1 **6/6 adapter 均 16/16**；greedy token ids / pred / correct：s0 KL **15/16、15/16、15/16 → pass=False**；s1 KL 16/16 pass；s2 KL 16/16 pass；SFT 3/3 16/16 pass。→ **M3 = FAIL（5/6）**：即使在固定 16 题上，KL s0 仍有一题因 bf16 数值翻转（merged test .66 vs LoRA .67）。
4. **全量 test 预测一致率（FAIL）**：KL：s0 97/100（merged 66% vs LoRA 67%）、s1 97/100（63% vs 64%）、s2 96/100（64% vs 68%）；SFT：s0/s1/s2 100/100。**merged KL 的 held-out 为 66/63/64 与 LoRA 67/64/68 不完全一致（s0/s1 −1pp、s2 −4pp）**；全 OOD 未评（仅固定 16 题功能 sanity；OOD 用 LoRA 全 300）。→ **“输出与 LoRA 版逐题一致”不成立**；`M4` FAIL。
5. **对 H1/H2/H3 的影响**：H1/H2 主口径用 LoRA 评估（prereg 指定）；H3 用 merged。merged KL 仍 > Base（如 s0 66>53、s1 63>53），H1 结论不变；H2a 的 KL−SFT 差以 LoRA 为准。**H3 的 Student_merged 与 H1/H2 的 Student 不是逐题同一模型**；H3 的计时/显存结论应带此限制（并且 H3 主判已因 B=1 未达而 FAIL，见 §7）。
6. **未重训 merge**（lead 裁决）；未用 merged OOD 全量；未把 0.15 改成硬通过。

---

## 9. 代码 / 数据 / 产物审计

### 9.1 代码静态审计（`skill_kv_common.py` / `skill_kv_distill.py`；auditor 逐项读码 + 运行时交叉验证）

| # | 检查 | 结果 | 说明 |
|---|---|---|---|
| C1 | Skill 构造只读 train | PASS | `_svamp_demos/_multiarith_demos/_gsm_demos/_bbh_skill` 仅 `train`；BBH mt_short `rows=train`，`demo_start=1`，`rows[1:28]`；段内无 test |
| C2 | rollout 仅 train、Teacher_KV(base+Skill) greedy、无 test | PASS | `generate_rollouts`: `tr=d["train"]`；`build_teacher_prompt`；`load_base_model`（无 LoRA）；无 test |
| C3 | rollout 过滤不看 gold | PASS | 谓词仅 `n_tok < min_completion_tokens` / 空 / 重复（BBH 关 dedupe）；无 gold/correct；逐行重算 keep 0 mismatch |
| C4 | KL 实现：teacher no_grad、forward KL、仅 rollout token、无 CE | PASS | `@torch.no_grad() _teacher_logits_for_batch`；`logp=F.log_softmax`；`kl=(p_t*(logp_t−logp_s)).sum(-1)`；`start=lp−1`、`z_t=z_t[:n_tok]`；`loss=kl_sum/valid`；无 CE；T=1.0；teacher 纯 base |
| C5 | SFT/KL 同 mask | PASS | `_label_batch`: `lab=[−100]*len(pids)+list(cids)`；EOS 在 completion_ids 内；SFT `labels=labs`；KL 同切片/同 n_tok；`valid_tokens_total` 相等（7680） |
| C6 | LoRA：r=32 α=64、7 线性层、A kaiming/B=0、base frozen、只训 LoRA | PASS | 逐项 markers；adapter 实际形状校验（A: 32×in，B: out×32；168 模块） |
| C7 | SFT/KL 同 seed 同初始化 | PASS | `init_lora_model(seed)` 内 `set_seed(seed)` 后 `apply_lora`；SFT/KL `init_hash` 逐 seed 相同；`train_group` 内唯一 init 调用 |
| C8 | KL teacher 为纯 base（无 LoRA）；SFT 不传 teacher | PASS | `teacher_model = load_base_model`；`teacher=(teacher_model if group=="KL" else None)` |
| C9 | 训练代码不读 gold、不评 test | PASS | `train_group`/`_label_batch` 无 gold/is_correct/test |
| C10 | Teacher prompt = base + Skill（multi-turn demos）；Base 无 Skill | PASS | `_teacher_messages`: `[system base_system(+rules)] + demos + [user q]`；`_base_messages`: `[system base_system, user q]`；BBH rules="" → system 仅 SYS |
| C11 | SFT/KL 仅 loss 分支不同 | PASS | 同 model/opt/batches/`_label_batch`；SFT `out.loss`，KL `kl_sum/valid`；无其它分组逻辑 |
| C12 | eval 四组共用同一抽取/判分 | PASS | 单一 `evaluate_model → score_examples`；BBH `bbh_extract/bbh_is_correct`；SVAMP `extract_answer/is_correct` |
| C13 | phase1 逐题全量评 test 100 + OOD 300 | PASS | Base/Teacher test 复用 probe 逐题输出（R5 核对一致）；Base OOD 1 次、Teacher OOD=Base 同对象；SFT/KL OOD 各 seed 全 300；merged test 100；无按结果取子集 |
| C14 | Teacher OOD 无 Skill（带 Skill 仅 diagnostic） | PASS | `t_ood`/`b_ood` 用 `ood_skill`（SVAMP math，无 Skill）；`teacher.ood == base.ood` 逐题同；带 Skill 仅 `ood_with_skill_diagnostic`（不用于 H2b） |
| C15 | 未改受保护旧结果/数据/模型 | PASS | `git status` 对 `arch_test/async_dual/data/models` 无 tracked 修改（未跟踪临时文件不计） |
| C16 | `.pt` 不入库 | PASS | `git ls-files` 中本任务 `.pt/.jsonl/.bin` = 0；staged=0；`.pt` 仅本地（adapter 70MB、merged ~1.2GB） |
| C17 | 冻结配置唯一、config==runs.config、SFT/KL 无分组超参 | PASS | 22 个关键字段逐项相同（task/ood/skill sha/tokens/steps/bs/lr/wd/clip/r/alpha/targets/kl_type/T/seeds/max_new/max_seq/warmup/min_lr_ratio/rollout_filter 等） |
| C18 | 预算合理且 SFT/KL 相同 | PASS | 240 steps×bs8（1920 samples）在 prereg 示例（steps 200–400、bs 4 或按显存）内；lr=3e-4、wd=0、clip=1.0、cosine warmup=20、min_lr_ratio=0.1、betas(0.9,0.95)；KL forward、T=1.0；**预算变更记 deviation（§2.2-5）** |
| C19 | KL 类型披露 | PASS | §P/summary 检索到“未做 KL 类型选择，forward 先定” |
| C20 | 数据切分/判分冻结 | PASS | 见 §3；`config.judge` = extract_boolean；`config.system_prompt`=BBH SYS；`config.skill_n_examples=27`、`skill_demo_start=1`、`skill_tokens=594` |

- **参数/模型**：base = `models/Qwen2.5-0.5B-Instruct`（bf16，frozen）；LoRA 手写（无 peft）；`trainable=17,596,416`，`total=511,629,184`（含 LoRA；base 494,032,768）。merged 权重 bf16，与 base 同架构（`Qwen2ForCausalLM`，无 `LoRALinear`，169 nn.Linear）。
- **数据**：SVAMP/MultiArith/GSM8K 只读；BBH 数据在 `skill_kv_distill/data/bbh/`（未改原始数据）；任务切分 `train[:150] / test[150:250]`；OOD=SVAMP test 300；无数据/模型目录 tracked 改动。

### 9.2 产物完整性

- 必需产物：`prereg`（+§P，22:40:33 更新，含 §P.3 最终事实）、`probe.json/.log`、`config.json`、`skill.txt`、`rollouts.jsonl`、`rollouts_meta.json`、`runs.json`（22:43:46，summary+merge 列表）、`pilot.log`、`final.log`（22:43:46）、`merged/*.pt`、`ckpt_*.pt`、`summary.md`（22:43:00；H3 段由 lead 回填）、`bench_ABORT_shared.*`（非正式，保留）、`verify.py/.json/.log`、`audit.md`。**正式独占 `bench.json` 未取得**（外部并行任务占用 GPU + warm bug；见 §7）；`summary.md` 的 H3 段/`§P.3` 的 H3 行由 lead 用非正式 cold 证据回填并标注 FAIL/限制。@@ARTIFACTS@@
- `.pt`：本地保留（adapter 336 keys × 6 + merged 291 keys × 6），未入库（C16）。
- 旧/中间产物（`_lead_*.py/json`、`_pilot_finish.*`、`_debug_merge.py`、旧 pilot ckpt、`PILOT_KL_s0.pt`、smoke bench、`_verify_partial.txt` 等）保留为过程证据；不作为正式数字来源。
- 无 `.pt` 入库（C16）；`git status` 受保护目录无 tracked 修改（C15）。

---

## 10. 报告/摘要数字一致性（summary.md）

@@SUMMARYSECTION@@

---

## 11. 边界与局限（必须与结论同时阅读）

1. **单任务、单模型、单轮**：BBH `boolean_expressions`（100 test、150 train）+ Qwen2.5-0.5B-Instruct；不能外推到 7B/14B、GSM8K 级数学、长 Skill（2k–8k）或开放任务。任务切换（SVAMP/GSM8K 失败→BBH）与预算变更均为事后/探索性，见 §2.2。
2. **Phase0 已看 test**：任务门禁/候选与 demo 数量选择使用 test 100（prereg 允许任务选择时用 test；调参仅 dev，但 lead 的 k=29/k=59 筛选与 BBH 任务选择部分基于 test/dev；预算与 demo 数量在 pilot/test 观测后调整）→ H1/H2 的效应量可能被高估；无独立复现测试集。BBH boolean 的 test 与 train 模板高度相似（27 对词序列同答案近重复、13-gram 模板重合普遍），泛化结论有限。
3. **Skill 594 tokens < 优选 800–1300**：H3 的 Teacher prefill 成本偏小；TTFT 加速与真实长 Skill（800–1500/2k–8k）不可直接类比。
4. **OOD 灾难性遗忘**：Base SVAMP 55.67% → SFT 9.33%、KL 0.89%（drop 46.3/54.8pp）；H2b FAIL、KL 比 SFT 更差。H2 的 PASS 仅来自 held-out 优势；本实验**不支持**“KL 更会保留 OOD”的假设；反而支持“BBH 短答训练严重损害算术能力，KL 更甚”。
5. **H3 主口径 FAIL 的原因**：B=1 时 Teacher 的 594-token prefill 在 0.5B + 短 4-token 生成下仅 ~20ms，与 Student 的 44-token prompt 几乎同量级（TTFT 比 ~1.0×），total 也 ~1.0×；B=8 才有显著加速（TTFT ~6.5×、total ~2.5×）；warm 下次级。因此**“去掉 Skill KV 后推理更便宜”在 B=1 单请求不成立**；仅在批量/高并发下成立；真实倍率见 §7。任务选择本身使 Teacher/Student 输出都只有 ~4 tokens，total 墙钟由固定开销主导。
6. **merge**：权重级 exact，但 bf16 下 merged 与 LoRA 非逐题一致（KL 3/100 test 翻转，s0 固定 16 题也有 1 题翻转；SFT 0/100）；H1/H2 用 LoRA、H3 用 merged；merged KL 的 held-out 66/63/…% 与 LoRA 67/64/68% 差 ~1pp。`merge_check` 原始 0.15 阈值 6/6 FAIL，未放宽。
7. **小样本/方差**：100 题、3 seeds；每 seed 1pp=1 题；H2a 的 s1 仅 +2pp（2 题）、mean +5.67pp 受 s2 +10pp 拉动；种子方差大（KL 64–68%、SFT 58–62%、OOD 2–51/300）；无置信区间检验（Wilson 仅参考，见 runs.summary）。H1/H2 PASS 不应解读为稳健显著。
8. **OOD 评测成本/工程**：OOD batch 128、Base/Teacher OOD 只评一次、merged 不评全 OOD；均为预注册后工程优化（§2.2），不改变模型/判分/max_new，但 Base OOD 为 167/300（55.67%，bs128）而非 SVAMP probe 的 170/300（56.67%，bs32）→ batch 数值/评测差异 1pp；四组同协议比较，H2b 不受影响。
9. **未做**：未重训/未重评 GPU；未独立重跑大模型生成；未做 KL 类型（forward/reverse/JS）比较（仅 forward，prereg 允许但须声明）；未做 dev 超参扫描记录（仅 pilot）；未做 7B/14B、长 Skill、多任务。
10. **过程文件**：`_scratch`、`_lead_*`、`_patch_*`、`_pilot_finish.*` 等临时文件留在任务目录；正式数字只取 `probe/runs/rollouts/bench/summary` 与 verify。

---

## 12. 复现与文件

- 独立核验：`D:\python1123\python.exe -X utf8 E:\file\ai\survive\skill_kv_distill\skill_kv_distill_verify.py` → 写 `skill_kv_distill_verify.json` / `.log`；退出码 0 当且仅当全部 checks PASS。
- 本报告：`skill_kv_distill_audit.md`；机器结果：`skill_kv_distill_verify.json`（`checks[]` 每项 id/group/desc/status/detail、`verdict`、`observations`、`deviations`）。
- 关键原始产物：`skill_kv_distill_probe.json`（attempts 1–8）、`skill_kv_distill_runs.json`（3 seeds + summary + merge_checks + merge_functional_checks）、`skill_kv_distill_rollouts.jsonl`、`skill_kv_distill_bench.json`、`skill_kv_distill_summary.md`、`skill_kv_distill_prereg.md`（§P）。
- 审计脚本/报告哈希：见 verify.json `meta.script_sha256`；本报告与 verify 生成时间见 `meta.generated_at`。
- 未 push；未改模型/数据/runs/rollouts/bench 原始文件。

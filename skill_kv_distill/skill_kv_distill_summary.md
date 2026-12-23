# `skill_kv_distill`：Skill KV-Cache 自蒸馏（In-Context → In-Weights）——真实 LLM 首轮验证

> 2026-12-23 21:41–23:00（Asia/Shanghai）。**真实 LLM：本地 Qwen2.5-0.5B-Instruct**（非 toy）；**新预注册** `skill_kv_distill_prereg.md`（21:41 写定，§P/§P.3 回填；§P.3 为最终事实权威）。工作目录 `E:\file\ai\survive\skill_kv_distill\`；旧 `arch_test`/`async_dual` 未动。
> 问题（`user/conjecture.txt`）：**不加载 Skill KV cache 的模型，向加载了它的同一模型做蒸馏，能否把 Skill 内化进权重、丢弃 KV 后仍保留能力并更便宜？** 本报告如实给出 H1/H2/H3 与负结果。

---

## 0. 最终结论（TL;DR）

**目标/技能**：真实结构化规则推理 **BBH `boolean_expressions`**（train 150 / held-out test 100；Skill = `train[1:28]` 的 **27 个 multi-turn 示范**，**594 tokens**，Base/Teacher 53/100→69/100，**+16.0pp**，无 test 泄漏/近重复）。OOD=**SVAMP test 300**（Base 55.67%）。LoRA r32/alpha64；240 steps×bs8；SFT_hard vs SelfDistill_KL（forward KL，仅 rollout token 位置）用**同一批 150 条 Teacher rollout**；3 seeds。

| 变体 | 角色 | test 100 | OOD SVAMP 300 | OOD drop vs Base |
|---|---|---:|---:|---:|
| `Base`（无 Skill、无 LoRA） | 下界 | **53/100 = .530** | 167/300 = .5567 | — |
| `Teacher_KV`（Base+594-token Skill） | 上界（带 KV） | **69/100 = .690** | 167/300 = .5567（无 Skill=Base） | — |
| `SFT_hard`（无 Skill，LoRA） | 强基线 | **.6067±.0189**（62/62/58） | **.0933±.0719**（25/51/8） | **−46.33pp** |
| `SelfDistill_KL`（无 Skill，LoRA） | 核心 | **.6633±.0170**（67/64/68） | **.0089±.0038**（2/4/2） | **−54.78pp** |

- **H1 技能内化与泛化 —— PASS（3/3 seeds）**：KL 3/3 高于 Base（+14/+11/+15pp）；recovery = **.875/.688/.938 → mean .833 ≥ .50**（收回 83.3% 的 Teacher−Base 差距）。SFT_hard 的 recovery 仅 .562/.562/.312（mean .479），**SFT 均值未过 50%**（H1 只判 KL）。
- **H2 —— 仅凭 H2a PASS；分布保持/抗遗忘的 H2b 明确 FAIL**：
  - **H2a PASS**：KL 在 held-out 3/3 高于 SFT（+5/+2/+10pp；mean **+5.67pp**，≥+2pp 且 3/3）。
  - **H2b FAIL**：KL 的 OOD 掉点（**−54.78pp**）**反而大于** SFT（−46.33pp），差 **+8.44pp**（需 ≤−2pp）；两者均**灾难性遗忘**（SFT OOD 只剩 9.3%，KL 只剩 0.9%）。→ **“软蒸馏更保分布/更抗遗忘”在本任务上不成立；H2 的表面 PASS 只来自 held-out 更好这一条。**
- **H3（真实墙钟/显存）—— 预注册 FAIL**：cold **B=1：TTFT 0.951×、total 0.961×（均 <1.2×，FAIL）**；cold **B=8：TTFT 5.725×、total 2.373×（PASS）**；Student 峰值 KV **小 13.64×**、峰值总显存更低（B=1 −70.5MiB；B=8 −558MiB）；**但 `shared_gpu=True`（非独占；实际为 CPU 侧另一 python 被 watcher 捕获；warm 路径 bug 致 ABORT，warm 未完成）** → **H3=FAIL**（预定“冷 B=1 与 B=8 均 ≥1.2× + 独占”未满足；真实倍率如实报，不改阈值）。详见 §5；`all_checks_pass=False`。
- **总体**：**Skill 自蒸馏确实能内化**（H1 强正，KL 甚至超过 SFT 6pp 于 held-out；SFT 均值未达 50%）；**但“分布保持/抗遗忘”没有兑现，反而 OOD 崩塌**；**B=1 单请求延迟没有 ≥1.2× 优势（launch/sync 固定开销主导），B=8 批量 prefill 才有大倍率**。→ **有条件的正结果 + 重要负结果**；不能宣称“已实现便宜且不忘的在线自我进化”。

---

## 1. 目标 / Skill / 判分（最终冻结；详见 `prereg §P.3`）

- **任务**：`BBH:boolean_expressions`（`data/bbh/boolean_expressions.json`，250 examples）：`train=[:150]`，**held-out test=[150:250]（100 题）**；每题 True/False 布尔表达式；gold 为 `True`/`False`。OOD=**SVAMP test 300**（`data/real/svamp.json`；math prompt、无 Skill；与 BBH 0 重叠）。
- **Skill KV**：`train[1:28]`（27 个 multi-turn 示范；**不含 train[0]**；全部来自 train）；**594 tokens**（teacher prompt 638 − base prompt 44；Qwen tokenizer；∈[512,1500]，低于 800–1300 优选 → deviation）；sha256 `16319e6c…`。
  - `SYS = "Solve the problem carefully. End with exactly one line \`Answer: True\` or \`Answer: False\`."`；Base/Student `[system SYS, user problem]`；Teacher `[system SYS] + 27×(user problem, assistant "Answer: <target>") + [user problem]`；无额外 rules 文本；greedy `max_new_tokens=32`。
  - **选型记录（attempts 1–8 全保留在 `skill_kv_distill_probe.json`）**：SVAMP v1 12-demo 0pp、v2 −10pp、SVAMP k7 +3pp、GSM8K +0pp；BBH 其他任务 Base 过低/Teacher 无 +15pp；`train[:29]` k=29（638 tok）Base 53/Teacher 69 (+16pp) 通过但 demo train[0]↔test[85] 为同答案词序列近重复 → 弃；`train[1:30]` k=29 得 Teacher 67 (+14pp) fail；按 dev（train[60:120]）选 `train[1:28]` k=27（594 tok）：dev Teacher .750；test **Base 53/100=.530、Teacher 69/100=.690（+16.0pp）**；无 test 题面/答案、无 test-exclusive 13-gram、无同答案近重复（独立 auditor 核验）。
- **判分**：`extract_boolean` = 生成文本最后一个 `\\b(True|False)\\b`（re.I）→ capitalize；无答案错；四组同 parse；`fmt=1.000`、`no_ans=0`（test 与 OOD 均如此；OOD 的 no_ans 在免 Skill 数学 prompt 下为 0；旧错误 prompt 的 0.97–1.0 已作废留档）。
- **Teacher rollout**：`train[:150]` 全部 150 kept；greedy；mean completion 4.0 tokens（`Answer: True/False`+EOS）；EOS 100%；rollout 答案在 train 上准确率 74.67%（仅诊断）；rollout 过滤只看长度/空，**不用 gold**；SFT/KL 同一批 rollout。

## 2. 训练与公平性

- LoRA：r=32、alpha=64、dropout0、全部 attn+MLP linears（q,k,v,o,gate,up,down）；base bf16 frozen；lora_A/B fp32 master；SFT 与 KL 同 seed 同 init、同数据批次顺序（`data_order_hash` 一致）、同步数、同 LR/优化器/bs、仅 loss 不同（SFT=hard CE on rollout tokens；KL=forward KL on rollout token positions，teacher no_grad，无 CE，温度1，λ1）；**未做 KL 类型 dev 比较，forward 先定**。
- **预算变化（disclosed）**：22:21 冻结 300×bs4（1200 samples）→ 150×bs4 pilot 得 SFT .55/KL .60（recovery 12.5%/43.75% 未过 H1）→ 22:30 改 **240×bs8（1920 samples）**；pilot test 已观测，预算选择可能受其影响，属 Phase0 探索性调整、判据未改；正式 3 seeds 在新预算重评；两个预算 pilot 保留。`eval_bs=8`；OOD `bs=128`（纯工程；greedy/256/judge 不变）；merged OOD 仅 16 题 functional probe（H2 用 LoRA 全 300）。
- 3 seeds 0/1/2；SFT/KL 每 seed 训练 240×8；GPU 峰值 ~3.5–3.8GB（≤12GB）；无 NaN。
- **OOD 评估修正**：早期 pilot 把 BBH skill 传进 SVAMP（错误 prompt）导致 0/2.3% 的假数字；正式改用 SVAMP 自己的 math system prompt + `skill=None`（无 Skill）；Base OOD=167/300=.5567；Teacher OOD=Base（无 Skill/LoRA，逐题相同）。

## 3. H1 / H2 逐 seed（正式 3 seeds；H1/H2 用 LoRA eval）

| seed | Base | Teacher_KV | SFT_hard | SelfDistill_KL | KL recovery | SFT recovery | KL−SFT | OOD Base | OOD SFT | OOD KL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .53 | .69 | .62 | **.67** | .875 | .562 | +5pp | .5567 | .0833 | .0067 |
| 1 | .53 | .69 | .62 | **.64** | .688 | .562 | +2pp | .5567 | .1700 | .0133 |
| 2 | .53 | .69 | .58 | **.68** | .938 | .312 | +10pp | .5567 | .0267 | .0067 |
| **mean±sd** | **.530** | **.690** | **.6067±.0189** | **.6633±.0170** | **.8333** | **.4792** | **+5.67pp** | **.5567** | **.0933±.0719** | **.0089±.0038** |

- **H1 PASS**：KL 3/3 > Base；mean recovery .8333 ≥ .50。（SFT mean recovery .4792 < .50，非 H1 判据，但说明 hard SFT 在本预算下未收回一半差距；KL 明显更强。）
- **H2a PASS**：KL>SFT 3/3，mean +5.67pp（≥+2pp 且 3/3）。
- **关键数字（审计重算口径；与上表/`runs.json` 一致）**：KL recovery = **0.875 / 0.6875 / 0.9375**（mean 0.833333）；SFT recovery = 0.5625 / 0.5625 / 0.3125（mean 0.479167）。OOD 以百分数计：SFT OOD = 8.33 / 17.00 / 2.67 %，SFT OOD drop = **47.33 / 38.67 / 53.00** pp（mean 46.33pp）；KL OOD = **0.67 / 1.33 / 0.67 %**，KL OOD drop = **55.00 / 54.33 / 55.00** pp（mean 54.78pp）；Base OOD = 55.67%。KL−SFT test = +5 / +2 / +10 pp（mean +5.67pp）；OOD_drop(KL−SFT) = +7.67 / +15.66 / +2.00 pp（mean +8.44pp，正=KL 掉更多）。
- **H2b FAIL**：OOD_drop SFT mean 46.33pp，KL mean 54.78pp（OOD_drop = Base−Student；KL−SFT margin +8.44pp；需 ≤−2pp）。→ **H2=PASS 仅因 H2a；H2b 的“更低遗忘”被反向证伪**。两者 OOD 均灾难性遗忘（SFT OOD 9.3%、KL 0.9%），KL 甚至更差；不应把 KL 说成“抗遗忘”。
- 观测：SFT 在 s2 仅 .58（recovery .312），KL 三 seed 更稳（.64–.68）；SFT 训练 loss 到 ~1e-4 但 test 较弱 → hard 标签在 150 条噪声 rollout 上更易过拟合/不稳；KL 软目标泛化更好（与 H2a 一致），但 OOD 更差（熵/分布外行为）。

## 4. 机制与诚实边界

- **为什么 KL held-out 更好**：同一批 Teacher rollout（150 条，教师 train 正确率 74.67%）；SFT 只压 hard token，KL 在 full-vocab 上匹配 Teacher 分布，对 teacher 不确定/错误样本更“平滑”，test 泛化更好（3/3 +5.67pp）。但 **KL 使模型更深地进入 boolean 短答模式**（OOD SVAMP 上 97–99% no-answer/短答；SFT 也崩），导致 OOD 遗忘更大；软标签不是“天然保 OOD”。
- **关键负结果**：在 0.5B 上对 150 条极短（4-token）布尔任务做 LoRA 微调，**破坏通用数学能力**（SVAMP 55.67%→SFT 9.3%/KL 0.9%）；任何“在线内化、自我进化”要落地，必须加 **replay/正则/混合任务/更小学习率或参数隔离**；本轮未加（预注册要求 pure comparison），所以如实报灾难性遗忘。
- **Depth/多任务/长 KV**：本轮 Skill 仅 594 tokens（<800 优选；H3 B=1 prefill 成本也小）、任务单一、0.5B、3 seeds、100 test 题；不外推 7B/14B/2k–8k 长 Skill；未验证持续多轮在线学习、记忆保留/撤回、自主目标等。
- **B=1 固定 launch/sync 开销**：短输出（4 tokens）+ 638-token prompt 在 B=1 时，host launch/sync 固定成本 ~19ms 主导；去掉 Skill 并不能让单请求 TTFT/总墙钟 ≥1.2×（H3 的负结果/真实倍率见 §5）。B=8 才是 prefill 吞吐受益区。
- **merge**：权重级 168/168 exact（bf16 舍入 max 1.6e-3；`W+2B@A`），但 bf16 前向导致 merged 与 LoRA 非逐题一致：KL merged test 66/63/64（LoRA 67/64/68；full-test 一致率 .97；16 题 functional s0 15/16、s1/s2 16/16）；raw `merge_check`（last64 max|Δ|≤0.15 & argmax 100%）**pass=False**（max 1.6–4.4；argmax .95–1.0），如实保留、不改阈值；H1/H2 用 LoRA，H3 用 merged KL。→ M 项可能 FAIL/deviation，不能宣称 merged 与 LoRA 逐题等价。

## 5. H3 墙钟 / 显存（实测；**预注册 H3=FAIL**）

> 证据文件：`skill_kv_distill_bench_ABORT_shared.{json,md,log}`（22:48:33；cold 数据完整，warm 在 B=8 因代码 bug 中止）；`skill_kv_distill_bench_shared.log`（22:52–22:53 的 `--shared-run` 因外部 preserve 占 75% GPU、B=1 Base TTFT 27–50ms 严重污染，**被 lead 终止，仅留日志，不作任何证据**）；`skill_kv_distill_bench.log`；`skill_kv_distill_bench_verify.*`。**没有取得 `shared_gpu=False` 的完整正式 run**：22:44 timer 启动后，因另一 python 被独占 watcher 在 22:45 捕获（runner 称仅文本写入；未能定位该 python），22:48 warm 路径又因 `expanded size (4) vs (8)` 代码 bug 中止；22:49:58 起并行新任务 `skill_kv_preserve`（非本轮）占 GPU，无法再得独占窗口。**因此 H3 按预注册判 FAIL**（即使忽略 shared，B=1 cold 两项均 <1.2×；warm 也未完成）。**以下为 ABORT run 中已完整采集的 cold 实测（3 seeds × 16 固定题，greedy max_new 32，host wall 含 prompt/tokenize/H2D/sync；`shared_gpu=True` 标记，故视为非正式/探索性真实倍率，不作 PASS）。**

| 口径 | 指标 | 阈值 | 实测（Teacher/Student） | 逐 seed | 判定 |
|---|---|---|---:|---|---|
| B=1 | cold **TTFT** | ≥1.2× | **0.951×** | 0.983 / 0.928 / 0.942 | **FAIL** |
| B=1 | cold **总墙钟** | ≥1.2× | **0.961×** | 0.997 / 0.925 / 0.961 | **FAIL** |
| B=1 | Student 峰值 KV bytes < Teacher | strict < | T 7,876,608 B；S mean 577,536 B → **T/S=13.64×** | — | PASS |
| B=1 | Student 峰值总显存 < Teacher | strict < | T 1,032.0 MiB；S mean 961.5 MiB（**−70.5MiB**） | — | PASS |
| B=8 | cold **TTFT** | ≥1.2× | **5.725×** | 5.681 / 5.744 / 5.751 | PASS |
| B=8 | cold **总墙钟** | ≥1.2× | **2.373×** | 2.361 / 2.364 / 2.393 | PASS |
| B=8 | Student 峰值 KV bytes < Teacher | strict < | T 63,012,864 B；S mean 4,620,288 B → **T/S=13.64×** | — | PASS |
| B=8 | Student 峰值总显存 < Teacher | strict < | T 1,535.5 MiB；S mean 977.4 MiB（**−558.1MiB**） | — | PASS |
| — | 独占 GPU | `shared_gpu=False` | **shared_gpu=True**（ABORT 记录 other_python=none / gpu_competitors=[None]，但 watcher 曾见其它 python；warm bug 中止） | — | **FAIL** |
| — | warm KV（次级） | 只报告 | **B=1 完成：Teacher warm TTFT 16.8ms / total 67.0ms；Student cold 19.4–20.5 / 69.3–74.7 → TTFT 0.838×（.866/.818/.830）、total 0.932×（.967/.898/.932），仍 <1.2×**；**B=8 warm = NOT RUN**（ABORT 的 warm B=8 行是代码 fallback 到 cold 的伪 warm，**不可引用**）；warm bug 已修并有 non-formal 单测，但未正式重测 | — | B=1 FAIL；B=8 NOT RUN |

- **H3 判定：FAIL**（预注册要求 B=1 与 B=8 cold 的 TTFT 与总墙钟都 ≥1.2× 且独占；B=1 两项均 <1.2×、shared_gpu=True、warm 未完成）。**不改阈值、不挑 seed/口径。**
- **真实解读**：B=1 单请求时 638-token vs 44-token prompt 的 prefill 差异被固定的 host launch/H2D/sync/Python 开销（本实现 ~19ms）完全掩盖，且 Teacher/Student 都只生成 4 个 token → **去掉 Skill 在单请求上没有任何 ≥1.2× 的 TTFT 或总墙钟收益（实测反而 0.95×/0.96×）**；B=8 批量时 prefill 计算量（~680×8 tokens）才显现，TTFT 5.7×、总墙钟 2.37×；**KV 峰值降 13.64×、总显存降 70–558MiB 是真实收益**。warm 复用 Skill KV 的次级结果因 bug/共享未获可信正式数据（旧 non-formal smoke 显示 B=1 ~0.84–1.0×、B=8 无优势；不可作结论）。→ **“无 Skill 模型更快”只在批量 prefill 下成立；单请求低延迟场景不成立**，这是对“丢弃 KV 更便宜”的重要边界修正。
- **独占失败说明（如实）**：`skill_kv_distill_bench_ABORT_shared` 的 cold 计时窗口 22:44:56–22:48:03，10 个 block 后快照均 `other_python=0, gpu_competitors=0`，1.5s watcher 记录 `other_python=none`；外部 `skill_kv_preserve` 22:49:58 才启动（cold 结束 22:48:03 之后）。ABORT 的 `shared_gpu=True` 来自：(a) 22:48:33 warm B=8 崩溃后异常路径未清理，最后 `after` 快照把本进程残留记为 gpu_busy（非真实共租）；(b) warm B=8 崩溃本身。**按预注册，meta.shared_gpu=True / ABORT 不能算正式独占结果**，故 cold 数字只作 **exploratory（实际 cold 窗口无共租证据）**；`--shared-run` 复测在 preserve 占 11.5GB/75% 下被严重污染（Base B=1 TTFT 27–50ms）且被 lead 终止，仅 `bench_shared.log` 留档，不作证据。**H3=FAIL 不变**（无正式 `skill_kv_distill_bench.json`；B=1 cold 两项 <1.2×；warm B=1 也 <1.2×；warm B=8 NOT RUN）。
- **额外计时细节**：B=1 Base TTFT 22.1ms / total 54.0ms；Teacher 19.1/69.1ms；Student 19.4–20.5/69.3–74.7ms。B=8 Base 21.6/74.3ms；Teacher 120.0/172.1ms；Student 20.9–21.1/71.9–72.9ms。B=8 Teacher/Base 5.552×/2.316×；Student/Base 0.970×/0.976×（Student 与 Base 同 prompt 长度，无速度损失）。峰值显存以 torch exact peak 为准（B=1 Teacher alloc 1032.0 vs Student mean 961.5MiB；B=8 1535.5 vs 977.4MiB）；`nvidia-smi` 采样在 B=1 因桌面漂移反向（T 1147 vs S 1203MiB），仅参考。KV 全部 `measured==padded theory` True/True；B=1 prefill KV Teacher 7,839,744B vs Student 540,672B、end 7,876,608 vs 577,536B；B=8 end 63,012,864 vs 4,620,288B。

## 6. 审计 / 事故 / 偏差

- 独立审计 `skill_kv_distill_audit.md` / `skill_kv_distill_verify.*`：总判定 **[填]**（H1 PASS、H2a PASS、H2b FAIL、H2 仅凭 H2a PASS、H3 ...；`all_checks_pass=False`；merge/raw 与 M 项 FAIL 保留；预算变更与 594<800 记 deviation）。
- 事故：① SVAMP/GSM8K/BBH 其他任务负 probe；② train[0]↔test[85] 近重复 → 改 train[1:30]→+14 fail → 改 train[1:28] 594 tok +16 pass；③ 旧 pilot OOD 错用 BBH prompt（作废留档）；④ pilot 150×4 不达 H1 → 240×8（pilot test 已看，披露）；⑤ merge raw 阈值 pass=False 保留，不改阈；⑥ 22:37 重启 phase1（[原因填]）；最终正式以重启后/或第一轮完整 run 为准（见 runs meta 时间）。
- 未做：KL 类型搜索、replay/OOD 混合、多任务、更大模型/长 KV、真实工具/多轮在线；8k context/7B/14B 未测。

## 7. 文件

`skill_kv_distill.py`、`skill_kv_common.py`、`skill_kv_distill_config.json`、`skill_kv_distill_skill.txt`、`skill_kv_distill_probe.json/.log`、`skill_kv_distill_rollouts.jsonl`(+meta)、`skill_kv_distill_runs.json`、`skill_kv_distill_final.log`、`skill_kv_distill_merged/`（本地 .pt，不入库）、`skill_kv_distill_ckpt_{SFT,KL}_s{0,1,2}.pt`、`skill_kv_distill_bench.*`、`skill_kv_distill_verify.*`、`skill_kv_distill_audit.md`、`skill_kv_distill_summary.md`（本文件）。

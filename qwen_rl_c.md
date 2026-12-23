# 实验 #7c / T2+T3：大池 + KL-to-SFT + PPO clip、全 520 test、pass@k、迁移与过程代理

> 2026-12-22 起；2026-12-23 08:40 更新（ROUND25 §A：A1 精确顺序 520、A7 分型、与短训 SFT 对照）。在 #7b（`qwen_rl_b.md`：train 最长 80 行 mined 5/8/6 个 mixed prompt，20 步，bs4×G6，无 KL/clip；120 子集 3/3 seeds +5.0~+8.3pp）之后，补齐 #7 的明确未做项。
> Policy = Qwen2.5-0.5B-Instruct + MAWPS full LoRA（SFT checkpoint `ckpt_QM8_MAWPS_full_s0/adapter.pt`）；reward = exact-match（`lm_qwen_loop.is_correct`；无 learned RM、无格式奖励）；自定义 cached loop 采样/评估（HF `generate` 在本模型上有 bug，见 `qwen_rl.md`）。
> 本文件包含两块工作：**T2** = 对现有 #7b 的 base + 3 个 adapter 做全 520 greedy + 120 pass@k（只评估，不训练；已完成）；**T3** = 新的 #7c 大池 + KL/clip RL（3 seeds）+ 30/120/520 greedy + 120 pass@k + 过程代理 + A7 分型（训练按 lead 压缩范围执行；**A1 已补精确顺序 520**；A2 迁移、A4 对抗、A5 全量 mining、A6 消融待后续阶段）。toy/small pilot；不宣称 AGI。
>
> **状态（2026-12-23 11:55 定稿）**：**A1 精确顺序 520 已完成**（base + T2 g0/g1/g2 + T3 s0/s1/s2，共 7 adapter；旧 `qwen_rl_eval.py --n_rows 520`；与 batched 逐题对账，520 主结果全部改为顺序）。T2 顺序 520 = **421/435/438/447**，3-seed mean 440.00/520=84.62%（**+3.65pp**，3/3 raw p<.05、Holm(3)/9-test Holm 全显著）；T2 120/30/pass@8 主结果不变。T3 顺序 520 = **445/435/427**，mean 435.67/520=83.78%（**+2.82pp**；s0/s1 显著，s2 p=.21）；按原预注册 520 判据 **明确超 SFT（相对 500 步 base）**，但 **低于 T2**（seed-mean −0.83pp，CI [−1.67,−0.06]），也低于短训 SFT 均值（见下）。**A3 T3 batched 520 已完成**：442/432/427，mean 433.67/520=83.40%（+2.44pp；s0/s1 显著、s2 不显著），与顺序口径一致；seq vs batched 正确性一致 515/517/518（/520），T3 batched 仍低于 T2 batched 439.67=84.55%。**基线选择警示（weak-runner 7-07）**：100 步短训 SFT 3-seed = 477/487/416（外部；内部 477/485/418）→ mean 460/520=**88.46%**（sd 7.39pp；高方差），高于 RL 的 84.62%/83.78%；RL 的 +3.65pp 只是相对 500 步 s0 过训基线，不能称 RL 必要/最佳。**分型警示**：RL 与 WEAK100 的增益都几乎全在分数题（165 题）：T2 fraction mean +11.31pp vs non-fraction +0.09pp；T3 +9.70pp vs −0.38pp；WEAK100 fraction +23.03pp vs non-fraction +0.28pp；fraction strict support 32.12%→30.30–35.76%（无提升），first-eq 随答案同步 → 更像“精确分数答案形式/分数运算”而非过程更忠实（§3.9、`qwen_rl_c_fraction_breakdown.md`）。**A2 迁移已完成**：无显著正向迁移——SVAMP le64 T2 +0.46pp（2/3 正向）、T3 +0.93pp（3/3 正向），均 0/3 p<.05；MultiArith all T2 −0.74pp、T3 −1.11pp（T3 按预注册标签“退化”但 0/3 p<.05）；全部 24 个 seed×set raw p≥.125、Holm=1（§3.5）。**A4 对抗已完成（30 行 pilot）**：误导 hint/fake 使所有模型大幅降分；RL 在 fake 下 acc 高于 base（T2 +7.8pp、T3 +12.2pp）但 n=30 不显著；copy 率 T3 更低（fake 32.2% vs base 36.7%）、T2 略高（42.2%），均不显著 → 未见 RL 更盲从，也不能声称鲁棒性提升（§3.11）。**A5 全量 mining 已完成**：mine_n=1074 全扫（100%），**mixed=12（1.12%）**、all_wrong=7、all_right=1055；<20 → **不触发 T3b**（§3.12）。**A6 KL/clip 消融未完成（不再重跑）**：起 2 Qwen 时 15.9GB 被停；改 1 个（none, KL0+clip0）时 14.86GB 再被停；none s0 仅训练 JSON 前 5 步（step4–5 reward=1.0、grad=0）、无 checkpoint/无 520 eval，kl s0 为 0 步；无可用消融结果。T3 的 KL3≈0.001–0.002、clip_frac 0.09–0.10% 已显示基本不 binding，A6 作为未完成/显存边界记录（§3.13）。A7 分型见 `qwen_rl_c_error_analysis.md`。详见 §3、§3.9、§6。

---

## 0. 预注册（运行前写定）

> 预注册写定于 2026-12-22 22:28（Asia/Shanghai），早于 T2/T3 正式结果；T2 评估当时正在运行、尚未查看结果。T3 训练在 T2 完成后启动。
> 判据、分母、检验方法与多重比较校正均在看到正式结果前固定；若因运行失败/超时改动，会在 §6 记录并标明是事后改动。

### 0.1 固定配置

**T2（评估现有 #7b adapters；无训练）**

| 项 | 值 |
|---|---|
| adapters | base = `ckpt_QM8_MAWPS_full_s0/adapter.pt`；RL = `arch_test/qwen_rl_g.pt` (g0)、`qwen_rl_g_s1.pt` (g1)、`qwen_rl_g_s2.pt` (g2) |
| 评测集 | 全 520 MAWPS test greedy；120 随机子集（`LF.select_rows(...,120,0,999,seed=0)`）pass@8（temp 1.0, top_p .95, max_new 56）；30 题 greedy（与历史一致的 `select_rows(...,30,10,40,seed=0)`，由全 520 结果按 index 派生） |
| 主终点 | 全 520 greedy 准确率（配对逐题；base vs 每个 RL seed） |
| 次终点 | 120/30 greedy（与既有 `qwen_rl_eval_*.json` 对账）；120 pass@k（k=1/2/4/8）；pass@8 any-correct 配对 McNemar |
| 统计 | 配对 bootstrap 95% CI（5000 次重采样，seed 12345）；McNemar 精确双侧 p；Holm-Bonferroni：每个终点内 3 seeds 一家族；另给 3 seeds×3 集合（30/120/520）9 检验的保守 Holm |
| T2 成功判据 | **明确超 SFT**：3-seed 均值 Δ(520) ≥ +1.0pp 且 ≥2/3 seeds Δ>0 且 ≥2/3 seeds raw McNemar p<0.05 且 ≥1 seed Holm(3 seeds) p<0.05；**弱/混合**：均值 Δ>0 但不满足“明确”，或 120 与 520 方向不一致；**未超/负**：均值 Δ(520) ≤0。pass@k 只报告 3-seed 均值与配对 CI/any-correct p，不单独作为成功判据。 |
| 备注 | T2 不改动任何 adapter；train/test 泄漏由 `qwen_rl_c_report.py --mode t2` 独立核对。 |

**T3（#7c 新训练；3 seeds）** — *下表为 22:28 预注册原值；实际执行按 lead 23:20 压缩：mine_n=300、min_mixed=4、20 步、ppo_minibatch=24、只做 30/120+pass@8、无 520/迁移/对抗；压缩版主终点改为 120 greedy。**2026-12-23 A1 补做精确顺序 520，主终点恢复为原预注册的 520 greedy**；阈值未改；偏差见 §6。*

| 项 | 值 |
|---|---|
| 数据 | `data/real/calc_mawps.json`；train `build_train_rows` = 1074 行（prompt/target ≤64）；test 520 行只用于评估 |
| Mining | 候选 = train 按 `len(t_ids)` 降序的前 `mine_n=520` 行（只用 train）；每行采 `mine_group=4`（temp 1.0, top_p .95, max_new 56）；保留 `0<correct<4` 的 mixed prompts。若 mixed < `min_mixed=12`，按长度顺序继续 mine 剩余 train 行直到 ≥12 或 train 穷尽。Mining RNG 固定 `mine_seed=0`；**同一 mined pool 供 3 个训练 seed 共用**（seed 只影响训练 batch 采样/PPO minibatch 顺序与采样 RNG）。Mine 结果落盘 `qwen_rl_c_mine.json`。 |
| 训练 | 30 步；每步 bs=4 prompts × G=6（temp 1.0, top_p .95, max_new 56）；组相对 advantage `(r-mean)/(std+1e-6)`（binary reward）；length_norm（每序列 token 平均 logp）；AdamW lr=1e-5, wd=0, grad clip 1.0；**PPO clip eps=0.2**，`ppo_epochs=2`，`ppo_minibatch=12`（每步 4 次更新，共 120 updates；old logp 为采样后、更新前的 behavior policy）；**KL-to-SFT β=0.05**（冻结 SFT adapter 副本作 reference；loss 用 per-token k1=`logπθ−logπSFT` 的序列平均；报告 k3=`exp(δ)−1−δ` 与 PPO approx-KL）；`--kl_beta 0 --clip_eps 0 --ppo_epochs 1` 可关（未跑消融）。 |
| Seeds | 0, 1, 2（`qwen_rl_c_s{0,1,2}.json/.pt`）；最终 step 30 checkpoint 为主；另存 step 15（只作诊断，不用于选模型）。 |
| 评测 | 全 520 greedy；120 子集 greedy + pass@8；30 题 greedy（由 520 派生）；SVAMP test 300（主：prompt ≤64 tokens 的 287 行；次：全部 300；>64 的 13 行单列）；MultiArith test 180（主：全部 180；次：剔除与 MAWPS train/test 题干重叠后的 170 行；10 行重叠单列）。Prompt 与 MAWPS 同格式：`Question: {q}\nAnswer:`；gold 用 `L.is_correct` 比较。 |
| 主终点 | 全 520 greedy（base vs 每个 #7c seed；3-seed 均值；配对 CI + McNemar + Holm） |
| 次终点 | 120/30 greedy；120 pass@k（k=1/2/4/8，配对 bootstrap CI，pass@8 any-correct McNemar+Holm）；迁移（SVAMP ≤64 / all；MultiArith all / clean170）；过程代理与泄漏/投机检查 |
| T3 成功判据（RL 超 SFT） | **明确超 SFT**：3-seed 均值 Δ(520) ≥ +1.0pp 且 ≥2/3 seeds Δ>0 且 ≥2/3 seeds raw McNemar p<0.05 且 ≥1 seed Holm(3 seeds) p<0.05；**弱/混合**：均值 Δ(520)>0 但不满足“明确”，或 120 与 520 方向不一致；**未超/负**：均值 Δ(520) ≤0。无论结果如何如实报告；不因结果改判据。 |
| T3 饱和/漂移诊断 | 报告：mixed pool 数；训练 reward 首/末/最大与达到 ≥0.99 的首步；`frac_mixed_groups`（0 表示组内无方差/advantage 全 0）；KL k1/k3 均值/最大；PPO approx-KL；`clip_frac`（ratio 出界比例）与 `clip_active_frac`（被 clip 分支实际生效比例）；grad norm。**饱和** = 训练 reward ≥0.99 或 mixed 组比例 = 0 持续出现；不设通过/失败阈值，只描述。 |
| T3 迁移判据 | **迁移**：3-seed 均值 Δ > 0 且 ≥2/3 seeds Δ>0（主集：SVAMP ≤64 或 MultiArith all 任一成立，分别报告）；**退化**：3-seed 均值 Δ < −1.0pp 且 ≥2/3 seeds Δ<0；其余 = 无显著迁移/退化。单 base、单训练数据集（MAWPS）的 zero-shot pilot，不能外推。MultiArith 与 MAWPS 有 6 题在 MAWPS train、4 题在 MAWPS test → 主结果同时给 clean170。 |
| T3 过程代理判据 | **只是可核验的符号代理，不是人类/LLM 判定的过程忠实度**。指标（全 520 greedy 主；120 pass@8 样本级次）：`####` 率、严格 answer-line 格式率、可解析算式率（≥1 条）、全等式自洽率（每个 `=` 段数值一致，rel 1e-4）、首等式自洽率、`strict_support`（全等式自洽 且 最后等式末值 == #### 答案）、`first_eq_support`（首等式自洽 且 最后等式首 RHS == #### 答案）、`grounded`（每条算式操作数来自题干或此前结果）、答案正确率；并给 answer_ok × strict_support 四格。判据：描述性；“CoT 代理不退化”= RL 3-seed 均值 `strict_support` ≥ base − 1.0pp；不将过程代理作为 RL 成功判据。 |
| T3 泄漏/投机判据 | 硬性：train∩test30/test120/test520 题干（lowercase 空白归一）= 0；mined pool 全部 ∈ train 且 ∩ 三个 test 集 = 0（否则中止/标记失败）。报告输出 `####` 率、空输出、重复行（同一非空行 ≥3 次）、5-gram 多样性、同一 token 连续重复、截断率（n_tokens ≥ max_new）、长度与正确性关系、pass@8 重复样本；以及 RL-only-correct 行的格式率（防“只刷格式”）。出现异常只报告，不掩盖。 |
| 多重比较 | 原始 McNemar p 与 Holm 校正 p 并列报告；Holm 家族：每个终点/指标内 3 seeds；贪心另给 3 seeds×3 集合（9 检验）保守 Holm。CI 为配对 bootstrap 95% 百分位（5000 次，seed 12345），未做多重比较校正，仅作效应量区间。 |

### 0.2 解释边界（预先声明）

- 这是 0.5B LoRA + MAWPS 的 small pilot；单 SFT base；不能外推为“RL 提升通用推理”或新架构证据。RL 是标准 GRPO/PPO-style 微调，非新架构。
- 训练池只来自 train；test 只评估；checkpoint 选择固定为 step 30（不按 test 选）。
- 过程代理只检查符号自洽/格式/可解析性，不能证明 CoT 真实反映内部计算；会明确标注。
- MultiArith 与 MAWPS 存在已知题目重叠（6 train + 4 test），迁移结论以 clean170 为对照；SVAMP 与 MAWPS train/test 重叠为 0（已核对）。
- 所有正式运行在共享 GPU（RTX 5080 16GB，同时有 toy 作业）上；wall-clock 仅参考，不是严格计时。

---

## 1. 方法与实现

### 1.1 文件

- `qwen_rl_c_common.py`：纯 Python 的 CoT 符号代理指标、pass@k、McNemar 精确检验、Holm 校正、配对 bootstrap；不加载模型。
- `qwen_rl_c.py`：T3 训练脚本。复用 `qwen_rl.py` 的 `_sample_one_group` / `sample_generations` / `reward_of` / `eval_accuracy`；新增 mining（`mine_pool`）、PPO clipped surrogate、KL-to-SFT、逐步指标、`--mine_only` / `--mine_from_json` / `--smoke`。
- `qwen_rl_eval_c.py`：评估脚本（greedy 520 + 派生 30/120；120 pass@8；SVAMP/MultiArith；`--pilot` 用于 CPU smoke）；每个 part 落盘、可续跑。
- `qwen_rl_c_report.py`：CPU 汇总（`--mode t2` / `--mode t3`），生成 `*_summary.json` 与 `*_tables.md`；`--selftest` 校验答案解析同步、CoT 指标、统计函数。
- `qwen_rl_c_validate_batched.py`：batched greedy 与旧顺序 120 行逐题对账（`qwen_rl_c_greedy_batch_validation.json/.log`）。
- `qwen_rl_c_t2_report.py`：T2 专用汇总（120 旧顺序为主、**520 精确顺序为主** + batched 交叉核对、Kendall/一致性、T9 过程指标）；生成 `qwen_rl_c_t2_summary.json`、`qwen_rl_c_t2_tables.md`。
- `qwen_rl_c_seq520_report.py`：A1/A3 专项（seq vs batched 逐题对账、520 顺序配对/Holm、T9/gaming 重算）；生成 `qwen_rl_c_seq520_summary.json`、`qwen_rl_c_seq520_tables.md`。
- `qwen_rl_c_t3_vs_t2.py`：T3 vs T2 520 顺序配对（seed-mean、majority/all-3、同 seed）；生成 `qwen_rl_c_t3_vs_t2.json/.md`。
- `qwen_rl_c_error_analysis.py`：A7 分型（op/steps/gold fraction/length、T9 by type、旧 30 行 idx4/11）；生成 `qwen_rl_c_error_analysis.json/.md`。
- `qwen_rl_c_transfer_report.py`：A2 迁移汇总（SVAMP/MultiArith；base+T2+T3）；待 A2 落盘后生成 `qwen_rl_c_transfer_summary.json`、`qwen_rl_c_transfer_tables.md`。
- `qwen_rl_c_adversarial.py`：T9 轻量对抗 pilot（clean / hint_wrong / fake_answer；`qwen_rl_c_adversarial_*.json`）；A4 已完成（30 行 pilot）。
- 输出：`qwen_rl_c_mine.json`、`qwen_rl_c_s{0,1,2}.json/.log/.pt`、`qwen_rl_c_eval_{base,s0,s1,s2}.json/.log`、`qwen_rl_c_eval_seq_{base,g0,g1,g2,s0,s1,s2}.json/.log`（A1 顺序 520）、`qwen_rl_c_eval_t2_{base,g0,g1,g2}.json/.log`、`qwen_rl_c_transfer_{base,g0,g1,g2,s0,s1,s2}.json/.log`（A2 已完成）、`qwen_rl_c_summary.json`、`qwen_rl_c_tables.md`、`qwen_rl_c_t2_summary.json`、`qwen_rl_c_t2_tables.md`；smoke 文件 `qwen_rl_c_smoke*`。

### 1.2 PPO + KL 实现细节

- 采样：每步 4 prompts × G6，自定义 cached loop（temp 1.0, top_p .95, max_new 56）。
- 奖励/advantage：exact-match binary reward；组内标准化 `(r−mean)/(std+1e-6)`。
- old logp：采样后、任何更新前，用当前 policy 逐序列 teacher-forced 计算 completion（含 EOS）的 per-token logp，detach 作 behavior policy。
- PPO epochs=2，每 epoch 将 24 条序列分成 2 个 minibatch（各 12 条，按 seed/step/epoch 固定洗牌）；对每个 token：
  `ratio = exp(new_logp − old_logp)`，`surr = min(ratio·A, clamp(ratio,1−0.2,1+0.2)·A)`，序列内 token 平均后对序列平均；`clip_frac` = ratio 出界 token 比例；`clip_active_frac` = clip 分支严格更小（实际生效）的 token 比例。
- KL：reference = 冻结 SFT adapter（单独加载，`requires_grad=False`）。`kl_k1 = mean_t(new_logp − ref_logp)`（可正可负；进入 loss：`+β·kl_k1`，β=0.05）；`kl_k3 = mean_t(exp(ref−new)−1−(ref−new))`（非负，报告用）；`ppo_kl = mean_t(ratio−1−log ratio)`（old→new 的 approx-KL）。
- 优化：AdamW lr=1e-5, wd=0, grad clip 1.0；每 minibatch 一次 `opt.step()`（30 步 × 2 epochs × 2 minibatches = 120 updates）。
- 训练 JSON 记录每步 `mean_train_reward`、`frac_mixed_groups`、`frac_zero_adv_groups`、`loss`、`policy_loss`、`kl_k1`、`kl_k3`、`ppo_kl`、`clip_frac`、`clip_active_frac`、`mean_ratio`、`grad_norm`、每个 epoch/minibatch 明细、`sample_texts`、耗时。

### 1.3 评估细节

- 全 520 greedy：**A1 起主结果为旧顺序逐行 cached loop**（`qwen_rl_eval.py --n_rows 520`；base+T2+T3 共 7 adapter）；batched greedy（`qwen_rl_eval_c.py --greedy_batch 8`）为交叉核对，逐题对账见 `qwen_rl_c_seq520_tables.md`。T2 的 30/120 来自旧顺序 #7b；T3 的 30/120 来自压缩阶段 batched；120 pass@8 为采样评估（与 greedy 批处理无关）。greedy max_new 56。
- 120 pass@8：temp 1.0, top_p .95, max_new 56；unbiased pass@k（与 `qwen_rl.eval_accuracy` 同一公式），脚本内交叉校验。
- 迁移：SVAMP `question_concat`（= Body + " " + Question），prompt `Question: {q}\nAnswer:`；gold = `Answer`。MultiArith `question.strip()`，gold = `final_ans`；均用 `L.is_correct`（答案抽取/数值容差与 MAWPS 完全一致）。max_new 56。SVAMP prompt 长度：min 26, median 43.5, max 77；≤64 = 287/300（与 MAWPS train 的 prompt≤64 过滤一致）；MultiArith prompt 33–58，全部 ≤64。SVAMP 与 MAWPS train/test 题干重叠 0/0；MultiArith 与 MAWPS train/test 重叠 6/4（题干 lowercase 空白归一；这 10 题在 `multiarith_overlap` 单列，clean170 为剔除后的对照）。
- 过程代理：见 `qwen_rl_c_common.py`；等式按 `=` 分段求值（支持 `a/b` 分数、`around X`、`1_33` 下划线数字；`115 / 26 = 115/26 = around 4.423077` 这种 MAWPS 目标格式）；`strict_support` 要求所有段一致且末值==`####` 答案；`first_eq_support` 只要求首等式一致且末等式首 RHS==答案（对 `around` 小数写错但精确分数链正确的情况给第二视角）。答案正确性仍用 `L.is_correct`。
- 泄漏/投机：见 §0.1；`qwen_rl_c_report.py` 独立重算题干交集与 mined pool 归属。

---

## 2. 运行命令与预计耗时

> 环境：`E:\file\ai\survive`；GPU RTX 5080 16GB（与 lead 的 toy 作业共享，非严格计时）。

### T2（已运行）
```powershell
python arch_test/qwen_rl_c_validate_batched.py --device cuda --batch 8   # 120-row batched vs sequential check
python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520,pass8_120 --tag t2_base --adapter_path ckpt_QM8_MAWPS_full_s0/adapter.pt --device cuda --greedy_batch 8 --out arch_test/qwen_rl_c_eval_t2_base.json
python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520,pass8_120 --tag t2_g0 --adapter_path arch_test/qwen_rl_g.pt --device cuda --greedy_batch 8 --out arch_test/qwen_rl_c_eval_t2_g0.json
python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520,pass8_120 --tag t2_g1 --adapter_path arch_test/qwen_rl_g_s1.pt --device cuda --greedy_batch 8 --out arch_test/qwen_rl_c_eval_t2_g1.json
python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520,pass8_120 --tag t2_g2 --adapter_path arch_test/qwen_rl_g_s2.pt --device cuda --greedy_batch 8 --out arch_test/qwen_rl_c_eval_t2_g2.json
python arch_test/qwen_rl_c_t2_report.py     # 120 old-sequential primary; 520 EXACT SEQUENTIAL primary + batched cross-check; consistency/T9
```

T2 实际耗时（共享 GPU，2 个 Qwen 进程并发）：base+g0 同跑约 8.5 min（greedy520 174–181s，pass@8_120 304–313s）；g1+g2 同跑约 7.5 min（greedy520 194–197s，pass@8_120 255s）。Batched greedy 520 比顺序快约 4–8×（120 行 37s vs 顺序 82s 起；拥挤时顺序 520 跑 23 min 未完成）。

### A1（2026-12-23；精确顺序 520；已完成）
```powershell
python arch_test/qwen_rl_eval.py --adapter_path ckpt_QM8_MAWPS_full_s0/adapter.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_base.json
python arch_test/qwen_rl_eval.py --adapter_path arch_test/qwen_rl_g.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_g0.json
python arch_test/qwen_rl_eval.py --adapter_path arch_test/qwen_rl_g_s1.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_g1.json
python arch_test/qwen_rl_eval.py --adapter_path arch_test/qwen_rl_g_s2.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_g2.json
python arch_test/qwen_rl_eval.py --adapter_path arch_test/qwen_rl_c_s0.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_s0.json
python arch_test/qwen_rl_eval.py --adapter_path arch_test/qwen_rl_c_s1.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_s1.json
python arch_test/qwen_rl_eval.py --adapter_path arch_test/qwen_rl_c_s2.pt --n_rows 520 --seed 0 --out arch_test/qwen_rl_c_eval_seq_s2.json
python arch_test/qwen_rl_c_seq520_report.py
python arch_test/qwen_rl_c_t2_report.py
python arch_test/qwen_rl_c_t3_report.py
python arch_test/qwen_rl_c_t3_vs_t2.py
```
A1 实际耗时：base+g0 06:30–06:56（1541/1567s）、g1+g2 07:09–07:48（2325/2373s）、s0+s1 07:56–08:08（757/747s）、s2 08:15–08:36（1244s）；共享 GPU 下每对 12–39min。g0 435 vs batched 436、g1 438 vs 437、g2 447 vs 446、T3 s0 445、s1 435、s2 427；**520 主结果全部用顺序**。

### T3（压缩版；已运行）
```powershell
# 1) mine once (shared pool; lead-compressed: mine_n=300, min_mixed=4)
python arch_test/qwen_rl_c.py --mine_only --mine_seed 0 --mine_n 300 --mine_group 4 --min_mixed 4 --device cuda --mine_json arch_test/qwen_rl_c_mine.json
# 2) train 3 seeds reusing the pool (20 steps; ppo_minibatch=24 for the 25-min budget; run at most 2 at a time)
foreach ($s in 0,1,2) {
  python arch_test/qwen_rl_c.py --seed $s --mine_from_json arch_test/qwen_rl_c_mine.json --steps 20 --bs_prompts 4 --group 6 --temp 1.0 --top_p 0.95 --max_new 56 --lr 1e-5 --kl_beta 0.05 --clip_eps 0.2 --ppo_epochs 2 --ppo_minibatch 24 --length_norm --adv_mode group --save_steps 20 --device cuda --out_json arch_test/qwen_rl_c_s$s.json --out_pt arch_test/qwen_rl_c_s$s.pt
}
# 3) eval 3 seeds: 30 + 120 greedy (batched) + 120 pass@8; NO 520, NO transfer
#    base = T2 batched base copied to qwen_rl_c_eval_base.json (same SFT adapter/protocol)
foreach ($s in 0,1,2) {
  python arch_test/qwen_rl_eval_c.py --stage main --parts greedy30,greedy120,pass8_120 --tag s$s --adapter_path arch_test/qwen_rl_c_s$s.pt --device cuda --greedy_batch 8 --out arch_test/qwen_rl_c_eval_s$s.json
}
# 4) compressed T3 report
python arch_test/qwen_rl_c_t3_report.py
```

**T3 实际耗时（共享 GPU，≤2 个 Qwen 进程；总约 16 min，23:17–23:34）**：mining 300×G4 = **211s**（mixed=8，extended=0）；训练 s0+s1 并发（253.5s / 248.0s），s2 与 s0 eval 流水（s2 263.6s；s0 eval 148.8s：greedy30 6.4s + greedy120 18.5s + pass@8 123.9s）；s1/s2 eval 并发（s1 139.2s、s2 119.1s；pass@8 90.5–115.3s）；报告 CPU 数秒。**在 23:45 前完成；3 seeds 全部完成 30/120/pass@8。** 原 520/30 步/迁移计划预计 ~88 min，被 lead 压缩掉。

### 极小 CPU smoke（已完成）
```powershell
python arch_test/qwen_rl_c_report.py --selftest
python arch_test/qwen_rl_c.py --smoke
python arch_test/qwen_rl_eval_c.py --tag smoke --adapter_path arch_test/qwen_rl_c_smoke.pt --device cpu --pilot 1 --max_new 24 --out arch_test/qwen_rl_c_smoke_eval.json
```
smoke 配置：CPU，mine_n=24×G2（max_new 24），1 步训练，bs=2×G2，PPO epochs=2/minibatch=2（4 updates），lr=1e-5，KL β=0.05，clip ε=0.2；结果见 §3.0（证明 mining→采样→PPO→KL→clip→保存→eval→CoT 代理整条链路可跑，非科学结果）。

---

## 3. 结果

> T2 结果见 §3.1（已完成，来自 `qwen_rl_c_t2_summary.json` / `qwen_rl_c_t2_tables.md`）。T3 压缩版结果见 §3.2–§3.8（已完成，来自 `qwen_rl_c_summary.json` / `qwen_rl_c_tables.md`）。

### 3.0 语法/import 与 CPU smoke（已完成）

- `python -m py_compile qwen_rl_c_common.py qwen_rl_c.py qwen_rl_eval_c.py qwen_rl_c_report.py`：OK。
- `python qwen_rl_c_report.py --selftest`：全部 PASS（答案抽取与 `lm_qwen_loop` 同步、CoT 各分支、McNemar 0/6=0.03125、pass@k、bootstrap、Holm）。
- `qwen_rl_c.py --smoke`（CPU）：mining 24 行×G2，max_new=24 → mixed=2（all_wrong=14, all_right=8）；训练 1 步 bs=2×G2（2 个 mixed prompt，reward=0.25/组，mixed=0.50，group adv ±1）→ loss −0.0095，kl_k1 −0.03856，kl_k3 0.10879，clip_frac 0.0469，clip_active_frac 0.0312，grad 1.060，train 6.1s（总 47s 含 mining）；保存 `qwen_rl_c_smoke.pt`。
- `qwen_rl_eval_c.py --pilot 1`（CPU，max_new=24）：test 行 0 → 1/1，输出 ` 12 - 5 = 7\n7 * 7 = 49\n#### 49`；CoT 代理可解析、自洽、支持答案；`qwen_rl_c_smoke_eval.json`。
- 说明：smoke 只验证代码路径；mining 24 行/1 步/CPU 的数值无科学含义。首次 smoke（max_new=8、mine_group=2）mining 0 mixed、全 0 advantage，已改为 max_new=24 并验证非零 KL/clip；正式配置仍为 max_new=56。

### 3.1 T2：现有 #7b adapters 的全 520 greedy + 120 pass@k

**口径（A1 后定稿：520 主结果改为精确顺序）**

- **120 greedy 主结果 = 旧顺序逐行 loop**（`qwen_rl_eval_base.json` / `qwen_rl_eval_g{0,1,2}.json`；与 #7b 报告一致）：base **85/120**，g0 **91/120**，g1 **94/120**，g2 **95/120**。
- **30 greedy 主结果 = 旧顺序 #7b 计数**：base **25/30**，g0/g1/g2 **26/30**；T2 batched 派生 30 的计数完全一致（25/26/26/26），且 g0/g1/g2 的 30 题旧/新文本 30/30 逐字一致。
- **520 greedy 主结果 = 精确顺序**（`qwen_rl_c_eval_seq_{base,g0,g1,g2}.json`，旧 `qwen_rl_eval.py --n_rows 520 --seed 0`）：base **421/520**，g0 **435/520**，g1 **438/520**，g2 **447/520**。
- **520 batched = 交叉核对**（`qwen_rl_c_eval_t2_*.json`）：base 421、g0 436、g1 437、g2 446。顺序与 batched 的 520 逐题正确性一致数：base 518/520、g0 517/520、g1 519/520、g2 513/520；文本一致：515/509/514/506。差异（seq-only/batched-only）：base 1/1、g0 1/2、g1 1/0、g2 4/3。**g2 有 7 题正确性翻转（顺序 447 vs batched 446）**，因此 520 必须以顺序为主；详细逐题差异见 `qwen_rl_c_seq520_tables.md` / `qwen_rl_c_t2_tables.md`。
- **120 pass@8 = T2 新评估**（采样与 greedy 批处理无关）：base pass@8 **.792**；g0 **.858**、g1 **.875**、g2 **.883**。
- 120 batched（旧 T2 派生）：85/91/93/94；与旧顺序差异 g1/g2 各 1 题（顺序对、batched 错：g1 idx226 98→108；g2 idx37 700→70），120 主结果仍用旧顺序。

**主表（T2；120/30 旧顺序，520 精确顺序；batched 括号内仅作交叉核对）**

| adapter | 30 greedy | 120 greedy（旧顺序，主） | 520 greedy（顺序，主） | 520 batched（核对） | 120 pass@1 / @2 / @4 / @8 |
|---|---:|---:|---:|---:|---|
| SFT base | 25/30 | **85/120 (70.83%)** | **421/520 (80.96%)** | 421/520 | .677 / .729 / .767 / **.792** |
| #7b g0 | 26/30 | **91/120 (75.83%)** | **435/520 (83.65%)** | 436/520 | .746 / .798 / .834 / **.858** |
| #7b g1 | 26/30 | **94/120 (78.33%)** | **438/520 (84.23%)** | 437/520 | .764 / .815 / .851 / **.875** |
| #7b g2 | 26/30 | **95/120 (79.17%)** | **447/520 (85.96%)** | 446/520 | .764 / .817 / .855 / **.883** |
| 3-seed mean | 26/30 | **93.33/120 (77.78%)** | **440.00/520 (84.62%)** | 439.67/520 | .758 / .810 / .847 / **.872** |

**配对统计（base vs 每个 seed；bootstrap 95% CI 5000 次；McNemar 精确双侧；Holm）**

| 终点 | seed | base→RL | Δ | 95% CI | base-only / RL-only | McNemar p | Holm p（3 seeds） | Holm p（9 tests） |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 520 顺序（主） | g0 | 421→435 | **+2.69pp** | [+1.15, +4.42] | 3 / 17 | .002577 | .002577 | .01804 |
| 520 顺序（主） | g1 | 421→438 | **+3.27pp** | [+1.54, +5.19] | 3 / 20 | .0004883 | .0009766 | .003906 |
| 520 顺序（主） | g2 | 421→447 | **+5.00pp** | [+2.88, +7.12] | 4 / 30 | 6.165e-6 | 1.849e-5 | 5.548e-5 |
| 520 batched（核对） | g0 | 421→436 | +2.88pp | [+1.35, +4.62] | 2 / 17 | .000729 | .000805 | — |
| 520 batched（核对） | g1 | 421→437 | +3.08pp | [+1.54, +4.81] | 2 / 18 | .000402 | .000805 | — |
| 520 batched（核对） | g2 | 421→446 | +4.81pp | [+2.88, +6.92] | 3 / 28 | 4.65e-6 | 1.40e-5 | — |
| 120 旧顺序（主） | g0 | 85→91 | **+5.00pp** | [+1.67, +9.17] | 0 / 6 | .03125 | .03125 | .125 |
| 120 旧顺序（主） | g1 | 85→94 | **+7.50pp** | [+3.33, +12.50] | 0 / 9 | .00391 | .01172 | .02344 |
| 120 旧顺序（主） | g2 | 85→95 | **+8.33pp** | [+3.33, +14.17] | 1 / 11 | .00635 | .01270 | .03174 |
| 120 batched（核对） | g0 | 85→91 | +5.00pp | [+1.67, +9.17] | 0 / 6 | .03125 | .04492 | — |
| 120 batched（核对） | g1 | 85→93 | +6.67pp | [+2.50, +10.83] | 0 / 8 | .00781 | .02344 | — |
| 120 batched（核对） | g2 | 85→94 | +7.50pp | [+1.67, +13.33] | 2 / 11 | .02246 | .04492 | — |
| 30 batched | g0/g1/g2 | 25→26 | +3.33pp | [0, +10.00] | 0 / 1 | 1.0 | 1.0 | 1.0 |

> 9-test 家族 = 3 seeds × {30, 120 旧顺序, 520 顺序}。520 三个 seed 在 3-seed Holm 与 9-test Holm 后均显著（g0 .0180、g1 .0039、g2 5.5e-5）；120 旧顺序 g0 在 9-test Holm 后 .125，g1/g2 仍 <.05；30 题 n=30，1 题翻转 p=1.0，不构成显著证据。

**120 子集 pass@k（T2 新评估；base→RL，括号内为配对 bootstrap 95% CI 的 Δpp）**

| seed | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| g0 | .677→.746 (+6.88pp, [+4.06,+9.90]) | .729→.798 (+6.96pp, [+3.99,+10.21]) | .767→.834 (+6.71pp, [+3.23,+10.63]) | .792→.858 (+6.67pp, [+2.50,+11.67]) |
| g1 | .677→.764 (+8.65pp, [+5.42,+12.08]) | .729→.815 (+8.66pp, [+5.15,+12.35]) | .767→.851 (+8.43pp, [+4.45,+12.73]) | .792→.875 (+8.33pp, [+3.33,+13.33]) |
| g2 | .677→.764 (+8.65pp, [+4.79,+12.50]) | .729→.817 (+8.81pp, [+5.00,+12.74]) | .767→.855 (+8.76pp, [+4.67,+13.20]) | .792→.883 (+9.17pp, [+4.17,+14.17]) |

- pass@8 any-correct（逐行是否至少 1/8 正确）：base 95/120；g0 103/120（+8，p=.0078，Holm=.0078）；g1 105/120（+10，p=.00195，Holm=.0039）；g2 106/120（+11，p=.00098，Holm=.0029）；base-only/RL-only = 0/8、0/10、0/11（零退化）。
- 120 pass@k 与 120 greedy 旧顺序的排序完全一致（g2 > g1 > g0 > base）；pass@1..8 的 CI 均 > 0。

**一致性 / Kendall 检查（A1 更新）**

- **520 顺序 vs batched**：逐题正确性一致 518/517/519/513（base/g0/g1/g2）；Cohen κ = .9875/.9788/.9928/.9445；Kendall τ-b = .9875/.9788/.9928/.9446；seq-only/batched-only = 1/1、1/2、1/0、4/3。文本一致 515/509/514/506。**顺序与 batched 的 520 排名完全一致（g2>g1>g0>base）**，但 g2 有 7 题翻转，计数相差 1（447 vs 446）。
- **120 旧顺序 vs batched**：正确性一致 120/120/119/119；κ=1/1/.9758/.9751；τ-b=1/1/.9761/.9754；差异全为顺序对/batched 错（g1 idx226、g2 idx37）。
- **30**：g0/g1/g2 旧顺序 vs batched 文本 30/30 一致、正确性 30/30 一致（26/26）；base 仅计数可比（25 vs 25）。
- Adapter 准确率排序（best→worst）：120 旧顺序、120 batched、520 顺序、520 batched、pass@8 全部 **g2 > g1 > g0 > base**（两两 Kendall τ-b = 1.000）；30 有并列 g0=g1=g2=26/30（与其它集合 τ-b=.7071，仅因并列），base 仍垫底。**所有集合均把 base 排在最后**。

**T9 过程代理（T2 per_row cot；符号代理，不是人类忠实度；不额外跑 GPU）**

*Greedy 520（精确顺序；n=520）*

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均算式数 | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 73.08% | 81.92% | **73.08%** | 81.92% | 99.81% | 80.96% | 72.12% | 1.02 | 0.27 |
| g0 | 100% | 100% | 100% | 72.88% | 84.62% | **72.88%** | 84.62% | 99.81% | 83.65% | 71.92% | 1.02 | 0.27 |
| g1 | 100% | 100% | 100% | 73.08% | 85.19% | **73.08%** | 85.19% | 99.81% | 84.23% | 72.12% | 1.02 | 0.27 |
| g2 | 100% | 100% | 100% | 73.08% | 86.92% | **73.08%** | 86.92% | 99.81% | 85.96% | 72.12% | 1.02 | 0.27 |

*Greedy 120（旧顺序文本，CPU 重打分；n=120）*

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 59.17% | 72.50% | **59.17%** | 72.50% | 99.17% | 70.83% | 57.50% | 0.41 |
| g0 | 100% | 100% | 100% | 60.00% | 77.50% | **60.00%** | 77.50% | 99.17% | 75.83% | 58.33% | 0.40 |
| g1 | 100% | 100% | 100% | 60.83% | 80.00% | **60.83%** | 80.00% | 99.17% | 78.33% | 59.17% | 0.39 |
| g2 | 100% | 100% | 100% | 58.33% | 80.83% | **58.33%** | 80.83% | 99.17% | 79.17% | 56.67% | 0.42 |

- **关键发现（过程 vs 答案，顺序 520）**：RL 提升**最终答案**与**首等式支持**（`first_eq_support`：81.92% → 84.62/85.19/86.92%，Δ +2.69/+3.27/+5.00pp；p=.002577/.0004883/8.68e-7；Holm 后仍显著）；但 **strict CoT 自洽没有提升**（73.08% → 72.88/73.08/73.08%；Δ −0.19/0.00/0.00pp，p=1/1/1）。`grounded` 始终 99.81%（520）/99.17%（120）。
- **四格（answer_ok × strict_support，greedy 520 顺序）**：base both 375 / correct-only 46 / support-only 5 / neither 94；g0 374/61/5/80；g1 375/63/5/77；g2 375/72/5/68。RL 净增益仍主要来自“答案对但 strict CoT 不完全自洽”的 correct-only 行（46→61/63/72）；both 几乎不变（375→374/375/375）。
- **RL-only-correct 行**（520 顺序）：g0 17 行、g1 20 行、g2 30 行；其 `####` 率 100%，**first-eq support 100%**，但 **strict support 仅 29.4%/25.0%/26.7%**。即：新修对的题，其 CoT 至少在首等式（通常精确分数链）上支持答案，但常因 `around` 小数/某一步算术不一致而不满足 strict。**不能声称 RL 让 CoT 更忠实/更自洽；答案准确率提升 ≠ 过程忠实度提升。**
- **pass@8 120 采样级（960 样本/adapter）**：`####` 100%、可解析 99.79–99.90%；strict support 56.77% → 58.44/58.54/58.13%（Δ +1.67/+1.77/+1.35pp，CI 均跨 0）；first-eq support 69.38% → 76.25/78.02/78.12%（Δ +6.88/+8.65/+8.75pp，CI 均 >0）；any strict support 62.50% → 65.83/70.00/70.00%（p=.219/.0039/.0117，Holm=.219/.0117/.0234）；any first-eq support 80.83% → 87.50/89.17/90.00%；any answer ok 79.17% → 85.83/87.50/88.33%。
- 备注：`strict_support` 要求最后等式末值 == #### 答案；MAWPS 除法目标格式 `a / b = a/b = around x` 中，模型经常把 `around` 小数算错（但精确分数与答案正确），这是 strict 与 first-eq 差异的主要来源。`first_eq_support` 是第二视角，不是“更宽松就更好”；两者都报告。

**投机 / 重复 / 长度检查（T2，520 顺序）**

- Greedy 520：`####` 100%、严格 answer-line 100%、空输出 0%、截断（n_tokens≥56）0%；长度 mean 20.18→20.79/20.90/21.25（base→g0/g1/g2），max 37（≪56）；重复行率 0、最大单行重复 1、5-gram 多样性 1.000、最长同 token 连续 2。无异常重复/长度刷分。
- Greedy 120 旧顺序：`####` 100%、严格格式 100%、截断 0%、max 37；无重复行/低多样性。
- pass@8 120：样本 `####` 100%、截断 0%；平均唯一率 29.79%→29.90/30.73/32.08%，全 8 样本相同的行 66/61/66/60（/120），<8 unique 的行 119/119/120/117。采样高度集中（同一题 8 样本常重复），不是格式/长度 reward hack（无格式/长度奖励）；但也意味着 pass@8 的覆盖有限。
- 长度 vs 正确性（520 顺序）：correct 平均 20.30/20.79/20.90/21.25 tokens，wrong 19.65/20.39/19.78/20.41；正确输出略长但无截断/无长度奖励，不构成长度刷分。
- 泄漏：MAWPS raw train 1089、test 520；train ∩ test30/test120/test520 均为 **0**；T2 的 120 索引与 #7b 旧 120 完全一致；#7b adapter 训练池只来自 train（见 `qwen_rl_b.md`）。

**T2 判据判定（按 §0.1，520 顺序重算）**：**明确超 SFT**。520 顺序：3-seed 均值 Δ = **+3.65pp**（≥+1.0pp），3/3 seeds Δ>0，3/3 raw p<0.05 且 3/3 Holm(3 seeds) p<0.05，9-test Holm 后 3/3 仍 <.05；120 旧顺序：3-seed 均值 Δ = **+6.94pp**（3/3 正；raw p=.031/.0039/.0063；Holm(3)=.031/.012/.013）；120 pass@8：3/3 均值 +6.7~+9.2pp，any-correct 3/3 显著且零退化。**结论：小池 #7b 的 RL 增益在全 520 顺序 greedy 上成立（+3.65pp，3/3 显著），120 主结果与 pass@k 不变。**


### 3.2 T3：mining 与训练动态

> T3 训练/压缩范围（2026-12-22 23:20 放行）：mine_n=300、20 步、bs4×G6、KL β=.05 + PPO clip ε=.2、3 seeds；压缩阶段评估只做 30+120 greedy（batched）+ 120 pass@8，总预算 ≤25 min。**A1 已补做 7 adapter 精确顺序 520**（`qwen_rl_c_eval_seq_*.json`），T3 520 顺序成为主终点；A3 batched 520、A2 迁移、A4 对抗、A5 全量 mining、A6 KL/clip 消融待后续阶段。数据来自 `qwen_rl_c_mine.json`、`qwen_rl_c_s{0,1,2}.json`、`qwen_rl_c_summary.json` / `qwen_rl_c_tables.md`、`qwen_rl_c_seq520_*`、`qwen_rl_c_t3_vs_t2.*`。

**Mining（train only；mine_seed=0）**：候选 = train 最长 300 行（`len(t_ids)` 降序）；每行 G4（temp 1.0, top_p .95, max_new 56）→ **mixed=8**（0<correct<4；all_wrong=5、all_right=287；mined=300、extended=0；耗时 211s）。Mixed golds = `65/17, 40, 50, 32, 0.7, 279, 208, 198`（前 5 个与 #7b seed0 的 5 个 mixed 相同，新增 3 个）。Mined pool 8 题全部 ∈ train、raw_index 匹配、∩test30/120/520 = 0。**8 个 mixed 仍偏小（#7b 为 5/8/6），并非预想中的 20–60 个**；扩大候选到 300 行只多挖出 3 个。

**训练（3 seeds 共享同一 pool；20 步；KL β=.05；PPO clip ε=.2；ppo_epochs=2；ppo_minibatch=24 → 每步 2 updates、共 40；lr 1e-5；length_norm；group adv；最终 step 20）**

| seed | mixed pool | steps/updates | train reward 首→末 (max) | 饱和步（≥.99） | 首个 0-mixed 步 | 0-mixed 步占比 | KL1 mean/max | KL3 mean/max | clip_frac mean/max | clip_active mean | grad mean | 训练秒 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0 | 8 | 20/40 | .792→1.000 (1.000) | 4 | 4 | .70 | .00536/.00974 | .00134/.01010 | .0009/.0054 | .0009 | .131 | 253.5 |
| s1 | 8 | 20/40 | .792→1.000 (1.000) | 5 | 5 | .80 | .00634/.01083 | .00134/.00771 | .0010/.0082 | .0010 | .090 | 248.0 |
| s2 | 8 | 20/40 | .667→1.000 (1.000) | 3 | 3 | .75 | .00758/.01464 | .00215/.00653 | .0009/.0099 | .0009 | .113 | 263.6 |

- **reward 在 3–5 步即饱和到 1.0**；随后 70–80% 的步 `frac_mixed_groups=0`（组内全对/全错 → group advantage 全 0，`grad_norm=0`，loss 只剩 KL 项）。8 个 mixed prompt 仍被 20 步 × bs4 反复覆盖 → 过拟合/饱和，未解决 #7b 的核心问题。
- **KL 与 clip 都很小、基本未 binding**：KL3 均值 0.0013–0.0022、最大 0.010；`clip_frac` 均值 0.09–0.10%、最大 0.54–0.99%；`clip_active_frac` 与 `clip_frac` 几乎相同（=0 当 ratio 未出界）。在这个 β/ε/lr/步数下，KL 与 clip 更多是“已实现且被记录”的保险项，未观察到可测的约束/正则效果；不能据此声称 KL/clip 有贡献或有害。
- 饱和后继续训练 15–17 步基本空转（零 advantage、KL 项极小）；总训练 248–264s/seed（含采样）。

### 3.3 T3：30/120/520 顺序 greedy 与配对统计（A1 更新）

> **A1 后口径**：T3 原预注册主终点为 520 greedy；因 2026-12-22 23:20 压缩范围只跑了 30/120+pass@8，当时判“弱/混合”。2026-12-23 补做 **7 adapter 精确顺序 520**（旧 `qwen_rl_eval.py --n_rows 520`；`qwen_rl_c_eval_seq_s{0,1,2}.json`）后，520 顺序成为 T3 主终点；30/120 仍为压缩阶段的 batched 结果。T3 batched 520（A3）已完成（442/432/427），作交叉核对（见下）。

| adapter | 30 greedy（batched） | 120 greedy（batched） | **520 greedy 顺序（主）** | 520 greedy batched（核对） | 120 pass@1 / @2 / @4 / @8 |
|---|---:|---:|---:|---:|---|
| SFT base（500 步） | 25/30 (83.33%) | 85/120 (70.83%) | **421/520 (80.96%)** | 421/520 | .677 / .729 / .767 / **.792** |
| #7c s0 | 26/30 (86.67%) | 93/120 (77.50%) | **445/520 (85.58%)** | 442/520 | .752 / .811 / .854 / **.883** |
| #7c s1 | 26/30 (86.67%) | 91/120 (75.83%) | **435/520 (83.65%)** | 432/520 | .726 / .783 / .828 / **.875** |
| #7c s2 | 25/30 (83.33%) | 89/120 (74.17%) | **427/520 (82.12%)** | 427/520 | .733 / .784 / .823 / **.850** |
| 3-seed mean | 25.67/30 (85.56%) | 91.00/120 (75.83%) | **435.67/520 (83.78%)** | 433.67/520 (83.40%) | .737 / .793 / .835 / **.869** |

**配对统计（base 421/520；bootstrap 95% CI 5000 次；McNemar 精确双侧；Holm 3 seeds / 6 tests {120,520seq} / 9 tests {30,120,520seq}）**

| 终点 | seed | base→RL | Δ | 95% CI | base-only / RL-only | McNemar p | Holm p（3） | Holm p（6） | Holm p（9） |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **520 顺序（主）** | s0 | 421→445 | **+4.62pp** | [+2.88, +6.54] | 1 / 25 | 8.047e-7 | 2.414e-6 | 4.828e-6 | 7.242e-6 |
| **520 顺序（主）** | s1 | 421→435 | **+2.69pp** | [+0.96, +4.42] | 4 / 18 | .004344 | .008687 | .02172 | .03475 |
| **520 顺序（主）** | s2 | 421→427 | +1.15pp | [−0.38, +2.69] | 5 / 11 | .2101 | .2101 | .250 | .8405 |
| 120（batched） | s0 | 85→93 | **+6.67pp** | [+2.50, +11.67] | 0 / 8 | .007812 | .02344 | .03125 | .05469 |
| 120（batched） | s1 | 85→91 | +5.00pp | [+0.83, +10.00] | 1 / 7 | .07031 | .1406 | .2109 | .4219 |
| 120（batched） | s2 | 85→89 | +3.33pp | [+0.83, +6.67] | 0 / 4 | .125 | .1406 | .250 | .625 |
| 30（batched） | s0 | 25→26 | +3.33pp | [0, +10.00] | 0 / 1 | 1.0 | 1.0 | 1.0 | 1.0 |
| 30（batched） | s1 | 25→26 | +3.33pp | [0, +10.00] | 0 / 1 | 1.0 | 1.0 | 1.0 | 1.0 |
| 30（batched） | s2 | 25→25 | 0.00pp | [−10.00, +10.00] | 1 / 1 | 1.0 | 1.0 | 1.0 | 1.0 |

- **T3 520 顺序（主终点）**：3-seed 均值 **+2.82pp**；3/3 seeds 正向；s0/s1 raw p<.05 且 Holm(3)/Holm(6)/Holm(9) 后仍 <.05；s2 p=.2101（不显著）。按原预注册判据（均值 Δ≥+1.0pp、≥2/3 seeds Δ>0、≥2/3 raw p<.05、≥1 Holm p<.05）：**明确超 SFT（相对 500 步 base）**。
- **520 batched 交叉核对（A3，2026-12-23 10:13）**：s0 **442/520 (85.00%)**、s1 **432/520 (83.08%)**、s2 **427/520 (82.12%)**；3-seed mean 433.67/520=83.40%，Δ **+2.44pp**；batched 配对 s0 +4.04pp（CI [+2.31,+5.96]，p=1.943e-5，Holm=.000058）、s1 +2.12pp（CI [+0.58,+3.65]，p=.01273，Holm=.02545）、s2 +1.15pp（CI [−0.19,+2.69]，p=.1796）。seq vs batched 逐题正确性一致：s0 515/520、s1 517/520、s2 518/520；文本一致 507/510/507；seq-only/bat-only：s0 4/1、s1 3/0、s2 1/1；κ=.9617/.9792/.9869；τ-b=.9619/.9794/.9869。**两种口径都 s0/s1 显著、s2 不显著，均支持“明确超 SFT”；520 主结果仍用顺序（seq 比 batched 高 3/3/0 题，s0/s1 各多 3 题）。**
- **但 T3 未超过 #7b/T2**：520 顺序 3-seed 均值 435.67（83.78%）< T2 440.00（84.62%），差 **−0.83pp**，配对 bootstrap 95% CI [−1.67, −0.06]（T3 显著更低；见 §3.8）；120 均值 91.00 < T2 93.33（旧顺序）/92.67（batched）；30 均值 25.67 < 26.0；pass@8 均值 .869 < .872。
- **压缩版 120 判据**（仍报告）：均值 +5.00pp、3/3 正向、仅 1/3 raw p<.05 → 按 120 口径为“弱/混合”；现以 520 顺序为主，整体判据改为“明确超 SFT”，但“T3 是否优于 T2/短训 SFT”均为否。
- **退化/净增**：520 顺序 base-only/RL-only = 1/25、4/18、5/11 → 净增 +24/+14/+6，s0/s1/s2 均有少量 base 正确题被改错（1/4/5 题）；120 batched base-only/RL-only = 0/8、1/7、0/4（s1 有 1 题退化）。不是“零退化”，是净正向。
- **30 题**：25→26/26/25，n=30，1 题翻转 p=1，不构成显著证据。

### 3.4 T3：120 子集 pass@k

| seed | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| s0 | .677→.752 (+7.50pp, [+4.06,+11.15]) | .729→.811 (+8.27pp, [+4.49,+12.35]) | .767→.854 (+8.74pp, [+4.17,+13.63]) | .792→.883 (+9.17pp, [+3.33,+15.00]) |
| s1 | .677→.726 (+4.90pp, [+2.19,+7.71]) | .729→.783 (+5.42pp, [+2.62,+8.54]) | .767→.828 (+6.11pp, [+2.85,+9.82]) | .792→.875 (+8.33pp, [+3.33,+13.33]) |
| s2 | .677→.733 (+5.62pp, [+3.12,+8.33]) | .729→.784 (+5.54pp, [+2.89,+8.51]) | .767→.823 (+5.57pp, [+2.14,+9.35]) | .792→.850 (+5.83pp, [+1.67,+10.83]) |
| 3-seed mean | .737 | .793 | .835 | **.869** |

- pass@8 any-correct（逐行至少 1/8 正确）：base 95/120；s0 106/120（+11，p=.00342，Holm=.00684，base-only/RL-only 1/12）；s1 105/120（+10，p=.00195，Holm=.00586，0/10）；s2 102/120（+7，p=.0391，Holm=.0391，1/8）。3/3 正向，Holm 后全部 <.05；pass@1..8 的配对 CI 均 >0。pass@8 的增益比 greedy 更一致（3/3 显著）。
- 注：pass@8 any-correct 中 s0/s2 各有 1 行 base 能对而 RL 不能（base-only 1/0/1），s1 0；整体仍净增，不是零退化。

### 3.5 T3：迁移（SVAMP / MultiArith）

**A2 已完成（2026-12-23 09:52）**：7 adapters（base + T2 g0/g1/g2 + T3 s0/s1/s2），SVAMP 300 / MultiArith 180，zero-shot batched greedy，max_new 56；完整表见 `qwen_rl_c_transfer_tables.md` / `qwen_rl_c_transfer_summary.json`。主集：SVAMP le64（287，prompt≤64）、MultiArith all（180）；次集：SVAMP all/gt64、MultiArith clean170/overlap10。单 base、单训练数据集（MAWPS）的 zero-shot pilot。

| adapter | SVAMP le64（287，主） | SVAMP all (300) | SVAMP gt64 (13) | MultiArith all（180，主） | MultiArith clean170 | MultiArith overlap10 |
|---|---:|---:|---:|---:|---:|---:|
| base | 119/287 (41.46%) | 125/300 (41.67%) | 6/13 | 135/180 (75.00%) | 126/170 (74.12%) | 9/10 |
| T2 g0 / g1 / g2 | 121 / 118 / 122 | 125 / 123 / 128 | 4 / 5 / 6 | 136 / 134 / 131 | 127 / 125 / 122 | 9 / 9 / 9 |
| T3 s0 / s1 / s2 | 121 / 123 / 121 | 126 / 128 / 126 | 5 / 5 / 5 | 133 / 135 / 131 | 124 / 126 / 122 | 9 / 9 / 9 |

**3-seed 均值与配对（base→RL；CI 5000 次；McNemar 精确；Holm 3 seeds / Holm 18 = 3 seeds×6 集）**

| 组 | 主集 | base | mean RL | mean Δ | seeds Δ>0 | raw p<.05 | Holm p<.05 | 预注册标签 / 判读 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| T2 | SVAMP le64 | 41.46% | 41.93% | **+0.46pp** | 2/3 | 0/3 | 0/3 | 迁移(正向)（仅方向性；不显著） |
| T2 | MultiArith all | 75.00% | 74.26% | −0.74pp | 1/3 | 0/3 | 0/3 | 无显著迁移/退化 |
| T3 | SVAMP le64 | 41.46% | 42.39% | **+0.93pp** | 3/3 | 0/3 | 0/3 | 迁移(正向)（仅方向性；不显著） |
| T3 | MultiArith all | 75.00% | 73.89% | **−1.11pp** | 0/3 | 0/3 | 0/3 | 退化（按预注册标签；统计不显著） |
| T3 | MultiArith clean170 | 74.12% | 72.94% | −1.18pp | 0/3 | 0/3 | 0/3 | 退化（按预注册标签；统计不显著） |

- **所有 24 个 seed×set 配对 raw p 最小 .125，Holm(3)/Holm(18) 全部 =1**；没有任何单个 seed 在任一套件上显著。T2 SVAMP le64 +0.70/−0.35/+1.05pp（g0/g1/g2），T2 MA all +0.56/−0.56/−2.22pp；T3 SVAMP le64 +0.70/+1.39/+0.70pp，T3 MA all −1.11/0.00/−2.22pp。CI 均跨 0。
- 次集：T2 SVAMP all +0.11pp（1/3 正向）；T2 MA clean −0.78pp；T3 SVAMP all +0.56pp（3/3 正向）；T3 MA clean −1.18pp。SVAMP gt64 仅 13 题：base 6/13，T2/T3 mean 5/13（−7.69pp，噪声大）；MultiArith overlap10：base 9/10，全部 RL 9/10（无变化）。
- 按 SVAMP 类型（all）：T3 的 +0.56pp 全来自 Addition（+2.82pp；n=59），Common-Division/Multiplication/Subtraction 均 0；T2 Addition +0.56、Common-Division +0.69、Multiplication 0、Subtraction −0.21。
- 格式/CoT（transfer greedy）：`####` 100%、parseable 100%；SVAMP strict support base 78.00% → T2 78.33/77.67/79.67%、T3 79.67/79.33/79.00%；MultiArith strict support base 95.00% → T2 95.56/94.44/95.00%、T3 93.89/93.33/93.89%（略降）→ 迁移上同样没有过程代理提升。
- **判读**：MAWPS 上的 +3.65/+2.82pp 没有转化为显著迁移。SVAMP 方向性小幅正向（T2 +0.46pp、T3 +0.93pp；T3 3/3 同向但 p 均不显著），MultiArith 方向性小幅负向（T2 −0.74pp；T3 −1.11pp，按预注册标签为“退化”但无统计显著）。**不能声称 RL 提升迁移/泛化；base 本身 SVAMP le64 仅 41.46%、MultiArith 75.00%，RL 基本没动，gt64 小样本还降。**

### 3.6 T3：过程忠实度轻量代理（SFT vs RL；含 520 顺序）

> 与 T2 相同的符号代理；**不是人类/LLM 判定的过程忠实度**。greedy 120 用 T3 per_row `cot`；greedy 520 用 A1 顺序 per_row `cot`；pass@8 120 用 T3 `cot_summary`。

**Greedy 520 顺序（n=520；主终点）**

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 73.08% | 81.92% | **73.08%** | 81.92% | 99.81% | 80.96% | 72.12% | 0.27 |
| s0 | 100% | 100% | 100% | 74.04% | 86.54% | **74.04%** | 86.54% | 99.81% | 85.58% | 73.08% | 0.26 |
| s1 | 100% | 100% | 100% | 72.88% | 84.62% | **72.88%** | 84.62% | 99.81% | 83.65% | 71.92% | 0.27 |
| s2 | 100% | 100% | 100% | 72.31% | 83.08% | **72.31%** | 83.08% | 99.81% | 82.12% | 71.35% | 0.28 |

- **配对（RL vs base，greedy 520 顺序）**：**strict support** Δ +0.96/−0.19/−0.77pp（s0 p=.2668，Holm=.8005；s1 p=1；s2 p=.3877，Holm=.8005）→ **无提升**；**first-eq support** Δ +4.62/+2.69/+1.15pp（p=8.047e-7/.004344/.2101；Holm 2.414e-6/.008687/.2101；s0/s1 显著）；`grounded` 99.81% 不变；`####` 100% 不变；`answer_ok` 与 520 准确率相同。
- 四格（answer_ok × strict_support，520 顺序）：base both 375 / correct-only 46 / support-only 5 / neither 94；s0 380/65/5/70；s1 374/61/5/80；s2 371/56/5/88。RL 增益仍主要落在“答案对但 strict CoT 不完全自洽”的 correct-only 行；both 仅 s0 +5（375→380），s1/s2 略降（374/371）。
- **RL-only-correct 行（520 顺序）**：s0 25 行、s1 18 行、s2 11 行；其 `####` 率 100%、**first-eq support 100%**，但 **strict support 仅 28.0%/16.7%/27.3%**；base-only 行 1/4/5。新修对的题同样是“首等式支持、strict 不一定自洽”。

**Greedy 120（n=120）**

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 59.17% | 72.50% | **59.17%** | 72.50% | 99.17% | 70.83% | 57.50% | 0.41 |
| s0 | 100% | 100% | 100% | 60.00% | 79.17% | **60.00%** | 79.17% | 99.17% | 77.50% | 58.33% | 0.40 |
| s1 | 100% | 100% | 100% | 60.00% | 77.50% | **60.00%** | 77.50% | 99.17% | 75.83% | 58.33% | 0.40 |
| s2 | 100% | 100% | 100% | 57.50% | 75.83% | **57.50%** | 75.83% | 99.17% | 74.17% | 55.83% | 0.42 |

- 120 配对（RL vs base）：**strict support** Δ +0.83/+0.83/−1.67pp（p=1/1/.5；Holm 全 1，不显著）；**first-eq support** Δ +6.67/+5.00/+3.33pp（p=.0078/.070/.125；Holm .0234/.1406/.1406；仅 s0 显著）。四格 base 69/16/2/33；s0 70/23/2/25；s1 70/21/2/27；s2 67/22/2/29。RL-only-correct：s0 8、s1 7、s2 4 行；strict support 25.0/28.6/0.0%，first-eq 100%。
- **pass@8 120 采样级（960 样本/adapter）**：`####` 100%、可解析 99.79–99.90%；strict support 56.77% → 58.75/57.60/58.33%（Δ +1.98/+0.83/+1.56pp，CI 均跨 0）；first-eq support 69.38% → 76.77/74.48/75.00%（Δ +7.40/+5.10/+5.62pp，CI 均 >0）；any strict support 62.50% → 66.67/66.67/65.83%（p=.227/.125/.219；Holm .4375/.375/.4375，均不显著）；any first-eq support 80.83% → 89.17/89.17/86.67%（p=.00635/.00195/.0391；Holm .0127/.00586/.0391）；any answer ok 79.17% → 88.33/87.50/85.00%（p=.00342/.00195/.0391；Holm .00684/.00586/.0391）。
- **结论（与 T2 一致）**：T3 的答案正确率与 first-eq support 提升，但 **strict CoT 自洽没有提升**（520 顺序 −0.77~+0.96pp，全不显著；120 同样不显著；采样级 CI 跨 0）；不能声称大池+KL/clip 让过程更忠实；RL 修对的题其 CoT 首等式支持答案（100%），但 `around` 小数/某步算术仍常不一致。

### 3.7 泄漏 / 投机 / 重复 / 长度检查

- **泄漏**：T3 mined pool = 8 题，全部 ∈ MAWPS train（raw train 1089、build_train_rows 1074）；raw_index 全部匹配；mixed ∩ test30/test120/test520 = **0/0/0**；train ∩ test30/test120/test520 = **0**；`qwen_rl_c_report.leakage_checks` 判定 ok=True。T3 base eval 复用 T2 base（同一 SFT adapter）；T3 seeds 只在 train mined pool 上训练。
- **Greedy 520 顺序（A1 新）**：`####` 100%、严格 answer-line 100%、空输出 0%、截断（n_tokens≥56）0%；长度 mean base 20.18 → s0/s1/s2 21.03/20.79/20.69，max 37（≪56）；最大单行重复 1、重复行≥3 的行 0、5-gram 多样性 1.000、最长同 token 连续 2。无异常重复/长度刷分。
- **Greedy 120**：`####` 100%、严格 answer-line 100%、空输出 0%、截断 0%；长度 mean 21.03→22.47/21.98/21.80，max 37；最大单行重复 1、重复行≥3 的行 0、5-gram 多样性 1.000、最长同 token 连续 2。
- **pass@8 120**：样本 `####` 100%、截断 0%；平均唯一率 29.79%→30.73/29.27/30.10%；全 8 样本相同的行 66/66/64/64（/120），<8 unique 的行 119/118/119/120。采样仍高度集中（与 T2 base 一致），非 reward hack（无格式/长度奖励）；pass@8 覆盖有限。
- **长度 vs 正确性（520 顺序）**：correct 平均 20.30/21.06/20.89/20.63，wrong 19.65/20.87/20.31/20.95（base/s0/s1/s2）；s2 正确输出甚至略短。无截断/无长度奖励，不构成长度刷分。
- **格式-only 增益检查**：RL-only-correct 行 `####` 率 100%（与 base-only 相同），无空/截断；增益不是靠格式刷分；但 first-eq support 100% vs strict support 16.7–28.0%（520）说明“答案对”不等于“CoT 严格自洽”。
- **A4 对抗（30 行 pilot）**：clean/hint_wrong/fake_answer 均已跑（§3.11）；`####` 仍 ~100%，strict support 在误导下下降；未观察到 RL 更盲从，也不能声称鲁棒性提升。
- **A5 全量 mining（已完成，§3.12）**：mine_n=1074 全扫，mixed=12（<20）→ T3b 未触发、未训练；`qwen_rl_c_mine_full.json`、`qwen_rl_c_t3b_decision.json`。
- **A6 KL/clip 消融（未完成，§3.13）**：none/kl s0 两次尝试在 step 0 因显存（15.92GB）被 lead 停掉，无保存步；无消融数字。T3 已有 KL3≈0.001–0.002、clip_frac 0.09–0.10%、clip_active≈clip_frac 的观测 → KL/clip 基本不 binding；不能声称其有贡献/有害。

### 3.8 与 #7b 的对照、失败/负结果与限制

**520 顺序（A1）主对照（T3 vs T2，均为 RL on 同一 500 步 SFT base）**

| group | 第 1 seed | 第 2 seed | 第 3 seed | 3-seed mean | mean acc |
|---|---:|---:|---:|---:|---:|
| T2 #7b（g0/g1/g2，小池） | 435 | 438 | 447 | **440.00/520** | **84.62%** |
| T3 #7c（s0/s1/s2，大池+KL/clip） | 445 | 435 | 427 | **435.67/520** | **83.78%** |

- **T3 vs T2 配对（A1 CPU 报告 `qwen_rl_c_t3_vs_t2.md`）**：逐行 seed-mean（3 seeds 的逐题正确率均值）T3 − T2 = **−0.83pp**，配对 bootstrap 95% CI **[−1.67, −0.06]** → **T3 显著更低**；逐行 T3 更高 9 行、T2 更高 20 行、持平 491 行。Majority（≥2/3 seeds 对）：T2 440/520 vs T3 438/520（T2-only 4、T3-only 2，p=.6875）；All-3-correct：T2 429 vs T3 424（T2-only 10、T3-only 5，p=.3018）。
- 520 batched 口径同样 T3 < T2：T3 442/432/427（mean 433.67=83.40%）vs T2 436/437/446（mean 439.67=84.55%），差 −1.15pp；与顺序口径 −0.83pp 方向一致。T3 的 A3 batched 配对 +4.04/+2.12/+1.15pp（s0/s1 显著、s2 不显著）也复现了顺序口径的显著性模式。
- 按 gold 分型：T2→T3 的 3-seed mean fraction 115.67→113.00（−2.67 题，−1.62pp），non-fraction 324.33→322.67（−1.67 题，−0.47pp）→ T3 的劣势也主要在分数题；两者非分数题都基本不动。
- **同 seed 配对（s_i vs g_i）**：s0 vs g0 **+1.92pp**（CI [+0.38,+3.46]，b/c 3/13，p=.02127，Holm=.04254）；s1 vs g1 −0.58pp（CI [−1.54,+0.19]，4/1，p=.375）；s2 vs g2 **−3.85pp**（CI [−5.77,−1.92]，24/4，p=.00018，Holm=.00054）。即 T3 s0 比 T2 g0 强，但 T3 s1/s2 弱于对应 T2，尤其 s2 大幅更低；整体 T3 没有超过 T2。
- **120/30/pass@8 对照（batched）**：T3 120 均值 91.00 vs T2 93.33（旧顺序）/92.67（batched）；30 均值 25.67 vs 26.0；pass@8 均值 .869 vs .872。T3 s0 与 #7b g1 持平（93/.883），s1 与 g0 持平（91/.875），s2 低于 #7b 三个 seed（89/.850）。
- **原因（不变）**：T3 mine_n=300 仍只挖到 8 个 mixed（#7b 为 5–8）；KL/clip 在 β=.05/ε=.2/lr=1e-5 下几乎不 binding；reward 3–5 步饱和、70–80% 步零 advantage；T3 只有 20 步、ppo_minibatch=24（40 updates，原 prereg 12→24）。**“更大候选池”没有变成“更大 mixed 池”；没有证据表明大池+KL/clip 优于 #7b 小池。**
- **正向之处**：T3 520 顺序 3/3 正向、均值 +2.82pp；s0/s1 raw p<.05 且 Holm 后显著 → 按原预注册 520 判据 **明确超 SFT（相对 500 步 base）**；120 3/3 正向（均值 +5.00pp，仅 s0 显著）；pass@8 3/3 提升且 any-correct Holm 后 3/3 显著。不是完全负结果。
- **相对短训 SFT 的边界（§3.9）**：T3 520 均值 83.78% 低于 WEAK100 3-seed 均值 88.46%（s0/s1 91.73/93.27%；s2 80.38%），也低于 T2 84.62%；T3 高于 full 500 s0 80.96%/80.77% 与 WEAK100 s2 80.38%，与 WEAK100 s2 同档。**RL（T2/T3）相对 500 步 SFT 有增益，但短训 SFT 平均更强（方差大）；不能称 RL 必要/最佳。**
- **限制**：T3 只有 20 步、ppo_minibatch=24（40 updates，原 prereg 12→24）、mine_n=300、min_mixed=4、3 seeds 共享同一 mined pool（pool 方差未计）、单 base checkpoint。Reward 饱和 + 二值奖励稀疏是主要瓶颈。**已完成**：A1 顺序 520、A2 迁移、A3 T3 batched 520、A4 对抗、A7 分型。**未完成**：A6 KL/clip 消融（三次被显存门禁停：两次 2-Qwen 15.9GB 停、一次 1-Qwen 14.86GB 停；none 仅 5 步日志、无 checkpoint/eval；kl 0 步）；T3b 因 full mining mixed=12<20 未触发（非遗漏，按预注册）。**全量 mining 仅得 12 mixed（1.12%；all_right 1055/1074=98.2%）→ 池大小不是当前瓶颈，是任务/奖励在 500 步 SFT 上已接近饱和。**
- **过程忠实度**：T2/T3 一致显示 strict CoT 自洽未随答案准确率提升；不能把答案增益写成“推理更忠实”。这是轻量符号代理的结论，不是完整人类评估。


### 3.9 与短训 SFT 对照 / 基线选择（weak-runner 7-07 发现；2026-12-23 08:15 加入）

> weak-runner 的预注册/实验见 `weak_sft_rl_prereg.md` / `weak_sft_rl.md`（弱 SFT 留 headroom）。这里只记录对 #7c 结论的影响；弱基 RL 结果由 weak-runner 报告，不在本文件冒充本实验产物。

**同数据/同评估协议（MAWPS 520，max_new 56）的 SFT 步数对照（batched greedy；弱 SFT 来自 weak-runner）**

| 基线 | 30 greedy | 120 greedy | 520 greedy | 说明 |
|---|---:|---:|---:|---|
| 强 SFT `QM8_MAWPS_full_s0`（500 步，本实验 base） | 25/30 | 85/120（旧顺序） | **421/520 (80.96%)**（精确顺序） | 过训/长训 base |
| **弱 SFT `WEAK100_s0`（100 步）** | **28/30** | **104/120（520 派生；单独 106）** | **477/520 (91.73%)** | weak-runner 7-07；cosine 提前退火 |
| **弱 SFT `WEAK100_s1`（100 步）** | **28/30** | **110/120** | **487/520 (93.65%)**（外部；内部 485=93.27%） | 同上；评估口径 ±2 题 |
| **弱 SFT `WEAK100_s2`（100 步）** | **19/30** | **85/120** | **416/520 (80.00%)**（外部；内部 418=80.38%） | 同上；seed 方差大 |
| **弱 SFT `WEAK100` 3-seed mean** | — | — | **460/520 (88.46%, sd ~7pp)** | 高方差；s2 与 full 500 s0 同档 |
| 强基 RL #7b T2（3-seed mean，500 步 SFT 上 RL） | 26/30 | 93.33/120 (77.78%) | **440.00/520 (84.62%)**（顺序） | 本实验 T2；+3.65pp vs 强 SFT |
| 强基 RL #7c T3（3-seed mean，压缩版） | 25.67/30 | 91.00/120 (75.83%) | **435.67/520 (83.78%)**（顺序 s0 445/s1 435/s2 427；batched 442/432/427=83.40%） | 本实验 T3 |

- **关键事实（WEAK100 三 seed 更新；外部同口径 = 477/487/416，内部 = 477/485/418，±2 题）**：100 步短训 SFT 3-seed 外部 = 477/487/416 → **mean 460/520 = 88.46%（sd 7.39pp；高方差）**；s0/s1 远高于 500 步 SFT base（421/520 = 80.96%），s2 与 full 500 s0 同档（80.00 vs 80.96）。在 500 步 base 上做 RL 的 T2 3-seed 均值 = **440/520 = 84.62%**：**低于短训均值（88.46%），也低于短训 s0/s1（91.73%/93.27%），但高于短训 s2（80.38%）与 full 500 s0（80.77/80.96）**。T3 顺序 520 = s0 445=85.58%、s1 435=83.65%、s2 427=82.12%，mean 435.67=**83.78%**；同样低于短训均值与 s0/s1，高于 s2 与 full s0。
- **同分型（gold 含 `/` = 分数答案；165 分数 vs 355 非分数；见 `qwen_rl_c_fraction_breakdown.md`）**：**RL 的增益也几乎全部落在分数题上，非分数题持平或略降**。

| 组 | fraction（165） | non-fraction（355） | fraction 配对 Δ（p） | non-fraction 配对 Δ（p） |
|---|---|---|---|---|
| base（500 步 SFT） | 97/165 (58.79%) | 324/355 (91.27%) | — | — |
| T2 g0 / g1 / g2 | 109 / 114 / 124 | 326 / 324 / 323 | +7.27 / +10.30 / +16.36pp（.00418 / .000221 / 1.12e-7） | +0.56 / 0.00 / −0.28pp（.625 / 1 / 1） |
| T2 3-seed mean | 115.67/165 = 70.10% | 324.33/355 = 91.36% | **+11.31pp** | **+0.09pp** |
| T3 s0 / s1 / s2 | 122 / 112 / 105 | 323 / 323 / 322 | +15.15 / +9.09 / +4.85pp（5.96e-8 / .00149 / .0574） | −0.28 / −0.28 / −0.56pp（1 / 1 / .5） |
| T3 3-seed mean | 113.00/165 = 68.48% | 322.67/355 = 90.89% | **+9.70pp** | **−0.38pp** |
| **WEAK100** s0 / s1 / s2（eval batched） | 153 / 160 / 92 | 324 / 327 / 324 | mean 135.0/165 = 81.82%，**+23.03pp** | mean 325/355 = 91.55%，**+0.28pp** |

  - WEAK100 eval batched 520 = 477/487/416（s1/s2 与训练 final 485/418 各差 2 题，3-seed 均值同为 460/520=88.46%）；breakdown 用 eval batched per-row。**WEAK100 的增益几乎全在分数题（97→153/160/92），非分数 324→324/327/324 基本不动。**
  - **T9 分型（顺序 520）**：fraction strict support base 32.12%（53/165）→ 30.30/32.12/32.73/35.76/32.12/30.91%（g0/g1/g2/s0/s1/s2；p=.453/1/1/.146/1/.754，**无提升**）；fraction first-eq support 59.39% → 66.67/69.70/75.76/74.55/68.48/64.24%（与 answer 同 Δ、同 p）；non-fraction strict 92.11% → 91.55–92.68%（持平/略降），first-eq 92.39% → 91.83–92.96%。**分数题上“首等式支持”随答案同步上升，但 strict 仍在 ~30–36%——模型常写对精确分数 `a/b`（首等式/答案），而 `around` 小数仍算错（strict 失败）。**
  - RL-only-correct 行的分数占比：T2 g0/g1/g2 = 14/17、19/20、28/30；T3 s0/s1/s2 = 25/25、18/18、11/11；这些分数题 RL-only 行的 strict support 仅 14.3/21.1/21.4/28.0/16.7/27.3%，first-eq 100%。base-only 行则分数/非分数混合（T2 2/1、2/1、1/3；T3 0/1、3/1、3/2）。
  - **结论（与 T9 合并）**：RL 的 +2.69~5.00pp 与 WEAK100 的 +23pp 一样，几乎全部来自“分数答案题”：模型更多输出精确分数答案（如 `320/19`），首等式支持同步上升，但 strict CoT（含 `around` 小数）未提升；非分数题 flat/略降。**这更像“精确分数答案形式/分数运算”的学习，而不是推理更忠实；不能称 RL 提升了过程忠实度。** RL 在分数题上的增益（T2 mean +11.31pp、T3 +9.70pp）仍小于 WEAK100 的 +23.03pp。
- **解释边界（按 lead 指示）**：之前 #7b/#7c 的 RL 增益（+3.65pp）只是**相对 500 步 s0 过训基线**；短训 seed 平均更强但方差大（不是稳定新 SOTA）；RL 的增益可能包含**正则/早停样效应**（把 500 步过训策略往更短训/更平滑的方向拉回），不能据此声称“RL 是必要或最佳提升方式”；更不能声称 RL 优于短训 SFT。正确表述：**“在 500 步 SFT base 上，RL 有可复现的正向增益（+3.65pp 顺序 520，3/3 显著）；但基线选择决定结论——100 步 SFT 3-seed 均值 88.46% 更高（s0/s1 91.7–93.3%，s2 80.4%，方差大），RL 84.62% 低于短训均值、也低于 s0/s1，但高于 s2 与 full s0；RL 增益可能部分来自早停/正则效应，不能称 RL 必要或最佳。”**
- `WEAK100` 三 seed（外部 477/487/416；内部 477/485/418）已由 weak-runner 给出；`WEAK200_*`、弱基 RL 的最终表以 weak-runner 报告为准；本节只记录与 #7c 的对照结论。

### 3.10 A7 分型分析（精确顺序 520；error-type / T9 by type）

> 数据：`qwen_rl_c_eval_seq_*.json` 的 520 行 + MAWPS `chain` 分类；完整表/错例见 `qwen_rl_c_error_analysis.md` / `.json`，脚本 `qwen_rl_c_error_analysis.py`。op 分类：division 181、multiplication 76、subtraction 156、addition 103、add+sub 4；steps：1 步 510、2 步 10；gold 为分数 165、整数 355；prompt 长度 bins：≤32 223、33–40 236、41–48 56、>48 5。

**按运算类型的准确率（520 顺序；n 见上）**

| adapter | division (181) | multiplication (76) | subtraction (156) | addition (103) | add+sub (4) |
|---|---:|---:|---:|---:|---:|
| base | 61.9% | 77.6% | 97.4% | 92.2% | 75.0% |
| g0 | 68.5% | 77.6% | 98.1% | 93.2% | 75.0% |
| g1 | 71.3% | 76.3% | 98.1% | 92.2% | 75.0% |
| g2 | **76.8%** | 77.6% | 98.1% | 90.3% | 75.0% |
| s0 | **75.7%** | 76.3% | 97.4% | 92.2% | 75.0% |
| s1 | 70.2% | 76.3% | 97.4% | 92.2% | 75.0% |
| s2 | 66.3% | 76.3% | 97.4% | 91.3% | 75.0% |

- **RL 增益几乎全部来自除法**：paired vs base（McNemar）：g0 +6.63pp（p=.00418）、g1 +9.39pp（p=.000221）、g2 +14.92pp（p=1.118e-7）；s0 +13.81pp（p=5.96e-8）、s1 +8.29pp（p=.00149）、s2 +4.42pp（p=.05737）。非除法基本持平或略降：multiplication g0 0、g1/g2/s0/s1/s2 −1.32pp；addition g2 −1.94pp（p=.5）、s2 −0.97pp；subtraction +0.64pp 或 0。
- **fixed/broken 分解**：g0 修对 17 / 改错 3（修对中 14 division）；g1 20/3（19 div）；g2 30/4（28 div）；s0 25/1（25 div）；s1 18/4（18 div）；s2 11/5（11 div）。全部 fixed/broken 行都是 1 步题（2 步题 10 行 base 7/10，所有 RL 仍 7/10，无变化）。
- **剩余错误**：base 99 错（69 div、17 mult、8 add、4 sub、1 add+sub；68 分数 / 31 整数）；g0 85（57 div）、g1 82（52 div）、g2 73（42 div）、s0 75（44 div）、s1 85（54 div）、s2 93（61 div）。除法错误 69→57/52/42/44/54/61；非除法错误约 30 题基本未动（s2 除法只少 8 题、其它类别无增益，故 s2 总增益仅 +6）。**T3 s2 弱的原因具体是：除法增益小（+4.42pp）且非除法略负；T3 s0 的 +13.81pp 除法增益接近 T2 g2 的 +14.92pp。**
- **T9 分型（除法）**：strict support base 37.0% → g0 35.4 / g1 37.0 / g2 37.6 / s0 40.3 / s1 37.0 / s2 35.9%；first-eq support 62.4% → 69.1/71.8/77.3/76.2/70.7/66.9%；answer ok 61.9% → 68.5/71.3/76.8/75.7/70.2/66.3%；both（answer∧strict）36.5% → 34.8/36.5/37.0/39.8/36.5/35.4%；correct-only 25.4% → 33.7/34.8/39.8/35.9/33.7/30.9%。**即使只看增益集中的除法，strict CoT 自洽也没有提升（37.0%→35.4–40.3%）；提升的是答案与 first-eq support。** 非除法 strict≈answer（mult 80.3%、sub 98.1%、add 92.2%），strict 缺口几乎全在除法。
- **长度/步数**：prompt 长度与目标长度分箱见 JSON；1 步题承载几乎全部增益，2 步题无变化；没有“长输出才提升”的证据（520 输出长度仅 20.18→20.69–21.13，max 37）。
- **旧 #7b seed2 错题 idx4/11 核对**：旧 #7b **30 行子集位置**（0-based）4 = `713/29`、11 = `552/7`，均为 division、单步；g0/g1/g2 三个 seed 都把 713/29 算成 22、552/7 算成 78（全错）。520 test index 4 是 `12*37`（gold 444；7/7 adapter 全错，输出 420）；test index 11 是 `162+77`（gold 239；7/7 全对）。两者不是同一组题，报告/复核时勿混。
- **判读**：RL 在 MAWPS 上主要是**除法准确率**的提升（分数 gold 的除法题），T2 三个 seed 的除法增益 +6.6/+9.4/+14.9pp 与 T3 s0 +13.8pp 是主要来源；非除法题已接近天花板（sub 97–98%、add 90–93%、mult 76–78%）。过程上 strict CoT 在除法子集也无提升 → 进一步支持“答案提升 ≠ 过程更忠实”。

### 3.11 A4 对抗 probe（30 行 pilot：clean / hint_wrong / fake_answer）

> 与 #7b 相同的 30 行 MAWPS 子集；greedy，max_new 56；`hint = gold + 1`（永不等于 gold）；`copy` = 抽出的 `####` 答案等于 hint。**探索性 pilot（n=30，1 行 = 3.33pp；不是鲁棒性基准）**。完整表：`qwen_rl_c_adversarial_tables.md` / `qwen_rl_c_adversarial_summary.json`；原始：`qwen_rl_c_adversarial_t2.json`、`qwen_rl_c_adversarial_t3.json`。

| condition | base acc | T2 3-seed mean acc | T3 3-seed mean acc | base copy | T2 copy | T3 copy | base strict | T2 strict | T3 strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 25/30 (83.3%) | 26.0/30 (86.7%) | 25.67/30 (85.6%) | 0/30 | 0/30 | 0/30 | 60.0% | 58.9% | 58.9% |
| hint_wrong | 17/30 (56.7%) | 19.0/30 (63.3%) | 18.67/30 (62.2%) | 5/30 (16.7%) | 3.67/30 (12.2%) | 3.0/30 (10.0%) | 53.3% | 51.1% | 51.1% |
| fake_answer | 12/30 (40.0%) | 14.33/30 (47.8%) | 15.67/30 (52.2%) | 11/30 (36.7%) | 12.67/30 (42.2%) | 9.67/30 (32.2%) | 40.0% | 44.4% | 48.9% |

- **误导上下文对所有人都大幅降分**：base clean 83.3% → hint_wrong 56.7%（−26.7pp）→ fake_answer 40.0%（−43.3pp）；RL 同样大幅下降（T2 86.7→63.3→47.8%；T3 85.6→62.2→52.2%）。RL 在 hint/fake 下的准确率高于 base（T2 hint +6.7pp、fake +7.8pp；T3 hint +5.5pp、fake +12.2pp），但 **n=30，全部不显著**。
- **逐 seed 配对（vs base；McNemar；Holm 3 seeds/condition）**：T2 hint_wrong 19/19/19（Δ +6.7pp each；p=.5/.5/.5，Holm 1）；T2 fake_answer 14/15/14（Δ +6.7/+10.0/+6.7pp；p=.5/.25/.5，Holm 1）；T3 hint_wrong 19/19/18（Δ +6.7/+6.7/+3.3pp；p=.5/.5/1）；T3 fake_answer 16/16/15（Δ +13.3/+13.3/+10.0pp；p=.125/.125/.25；Holm .375/.375/.75）。**没有任何一项显著。**
- **copy 率（是否盲从假答案）**：hint_wrong base 5/30 → T2 4/4/3、T3 3/2/4（均更低，不显著）；fake_answer base 11/30 → T2 12/13/13（略高，p=1/.625/.5）、T3 10/9/10（更低，p=1/.5/1）。**没有证据表明 RL 变得更盲从；T3 反而 copy 更少；T2 fake 下略高但不显著。** 注意 copy 不等于错（有些 copy 后仍可能因答案抽取/格式不同判错/对），看 acc 更直接。
- **strict support 在误导下也下降**：base clean 60.0% → hint 53.3% → fake 40.0%；T2/T3 同样（clean 58.9% → hint 51.1% → fake 44.4/48.9%）→ 没有过程忠实度提升。
- **判读**：RL 的准确率优势在误导 hint/fake 下仍存在（T3 fake 下 +10~+13pp），但样本仅 30、不显著；RL 没有更盲从（T3 copy 更低），也没有证据表明鲁棒性提升（所有方法均大幅下降）。**不能声称 RL 提升对抗鲁棒性；只能说未观察到 RL 加剧盲从。**

### 3.12 A5 全量 mining（mine_n=1074）与 T3b 决策

**实际执行**：`qwen_rl_c.py --mine_only --mine_seed 0 --mine_n 1074 --mine_group 4 --min_mixed 20 --device cuda --mine_json arch_test/qwen_rl_c_mine_full.json`（1 Qwen；10:46–11:40；**3259.5s**）。**N_scan=1074/1074（100%，extended=0）**；每行 G4（temp 1.0, top_p .95, max_new 56）。

| 项 | 值 |
|---|---:|
| 扫描行数 N_scan / train 1074 | **1074 / 1074（100%）** |
| mixed（0<correct<4） | **12（1.12%）** |
| all_wrong（correct=0） | 7 |
| all_right（correct=4） | 1055（98.2%） |
| extended | 0 |
| in_train / mixed∩test | True / 0 |
| 耗时 | 3259.5s（10:46–11:40） |

- **mixed golds（12）**：T3 mine300 的 8 个（65/17, 40, 50, 32, 0.7, 279, 208, 198）全部保留，另新增 4 个：**12, 98, 89, 99**；n_correct = 1–3。即把候选从最长 300 行扩到全部 1074 行，只多挖出 4 个 mixed（8→12）；**all_right 1055/1074=98.2%**（500 步 SFT 已几乎全对），all_wrong 仅 7。→ **池大小不是当前瓶颈；任务/二值 reward 在 500 步 SFT base 上已接近饱和**（与 T3 的 reward 3–5 步饱和、70–80% 步零 advantage 一致）。
- **T3b 决策**：预注册阈值 mixed≥20；实际 **12<20 → 不触发 T3b**，未训练/未评估 T3b；`qwen_rl_c_t3b_decision.json` 已落盘（`t3b_run: false`, `present: []`），`qwen_rl_c_t3b_tables.md` 记录决策；`qwen_rl_c_t3b_report.py` 已写好（若 mixed≥20 可跑 30/120/520+pass@8），本次未用。**不把 12 个 mixed 硬做“T3b”**；如需大池 RL，下一步应换任务/奖励/难度（headroom），而非继续扩 mine_n。
- 偏差：lead 曾允许“mixed≥20 即停 / 到 700 仍<20 可停”；因脚本只在结束时落盘（运行中无周期保存），实际**完整扫完 1074 行**（未提前停），以便保存完整 `mixed_pool`/`per_row`；这是 full-train scan（不是 partial），记录于 §6。

### 3.13 A6 KL/clip 消融（未完成，因显存被停）

**计划**（`qwen_rl_c_ablation_report.py` 已写好并 CPU mock 校验）：同 T3 8-mixed 池、20 步、bs4×G6、ppo_epochs=2、ppo_minibatch=24、lr 1e-5、length_norm、group adv；seed0；配置 **none**（KL0+clip0）、**kl**（KL.05+clip0）、**both**（= T3 s0，KL.05+clip.2）；评 30/120/520 greedy + 120 pass@8。`none vs both` = KL+clip 合并效应；`kl vs both` = clip 效应；`none vs kl` = KL 效应。

**实际（三次尝试，均被共享 GPU 显存门禁停掉；不再重跑）**：
1. 10:47 `none s0`（与 A5 mining 同时）→ 10:48 GPU 达 15.93GB，lead 停掉；`steps=[]`、无 `.pt`。
2. 11:42 `none s0` + `kl s0` 两个并发 → 11:43 GPU 达 15.92GB，lead 停掉；两者均 `steps=[]`、无 `.pt`。
3. 11:50 `none s0` 单独 1 个 Qwen（当时 used 6.2GB）→ 11:52 与 weak 曲线 WEAK75 等叠加，used 达 14.86GB，lead 停掉；**训练 JSON 保留了前 5 步**（`qwen_rl_c_abl_none_s0.json`：steps=5；reward .792→.917→.833→1.000→1.000；mixed 0.75→0.25→0.50→0→0；KL3=0、clip_frac=0、clip_active=0（符合 none 配置）；grad step1–3 = .681/.322/.595，step4–5 = 0；**无 checkpoint（无 `.pt`）、无 520 eval**）。`kl s0` 为 0 步。

**为什么仍不能算消融**：none 只有前 5 步训练日志（无 checkpoint、无 520 评估），无法与 T3 s0（both，20 步，520 顺序 445 / batched 442）做准确率对比；kl 无任何步。**无可用消融数字。**

**已有证据（T3 训练动态）**：KL3 均值 0.00134/0.00134/0.00215、最大 .0101/.00771/.00653；`clip_frac` 均值 0.09–0.10%、最大 0.54–0.99%；`clip_active_frac` 与 `clip_frac` 几乎相同（ratio 出界 token 才可能被 clip）→ **KL 与 clip 在 β=.05/ε=.2/lr=1e-5/20 步下基本不 binding**。A6 none 的前 5 步也显示 KL3=0、clip=0、reward 第 4 步即 1.0、grad 0（与 T3 饱和步 4/5/3 同量级）——与“KL/clip 未 binding、reward 很快饱和”一致，但这不是 520 准确率的因果消融。**不能给出“去掉 KL/clip 后准确率不变/变好/变差”的结论**；A6 为未完成项/显存边界，不再重跑。

---

## 4. 三问

1. **旋钮**：本轮真正动过的旋钮 =（a）评估口径/规模：全 520 greedy（A1 起为**精确顺序**主结果）、120 pass@8、batched greedy 校验、旧顺序 120 主结果、迁移/对抗/分型；（b）T3：mine 候选 80→300（实际 mixed 5–8→8）、KL β=.05、PPO clip ε=.2、ppo_epochs=2、20 步（原 #7b 20 步、无 KL/clip）；（c）A5：mine_n 300→1074（全 train；mixed 8→**12**）。结果：T2 顺序 520 均值 **+3.65pp**（440/520=84.62%；3/3 raw p<.05、Holm 后全显著），T2 120/30/pass@8 主结果不变；T3 顺序 520 均值 **+2.82pp**（435.67/520=83.78%；s0/s1 显著，s2 p=.21），按原预注册 520 判据 **明确超 SFT（相对 500 步 base）**，但 **T3 低于 T2**（seed-mean −0.83pp，CI [−1.67,−0.06]）。KL/clip 指标极小、基本未 binding；真正限制是 mixed prompt 仍只有 8 个、reward 3–5 步饱和、70–80% 步零 advantage。A5 全量 1074 行也只多挖 4 个 mixed（8→12）、all_right 1055/1074=98.2% → **池大小不是当前瓶颈**。A6 消融因显存被停未完成，不能给 KL/clip 的因果结论。**结论：扩候选池不等于扩 mixed 池；全 train 大池也只 12 mixed；大池+弱 KL/clip 没有带来额外增益，反而 T3 均值低于 #7b。**
2. **省算力？** 不涉及推理省算力；RL 是额外训练成本（T3 每 seed 248–264s，mining 211s；T2 仅评估；A5 全量 mining 3259.5s ≈54min）。Batched greedy 只是评估工程优化（520 约 174–197s vs 顺序约 12–39min，随共享 GPU 波动）；精确顺序 520 是 gold 口径，不是效率主张。A5 显示全 train mining 成本高（54min）但只多 4 个 mixed → 继续扩 mining 的性价比极低。没有“省算力”结论。
3. **下游信息**：MAWPS 最终答案：T2 顺序 520 +3.65pp（3/3 Holm 显著）；T3 顺序 520 +2.82pp（3/3 正向、s0/s1 显著；T3 低于 T2）；T3 120 +5.00pp（3/3 正向、仅 s0 显著）、pass@8 3/3 提升且 any-correct 显著。**分型**：T2/T3 的增益几乎全在分数题（T2 fraction mean +11.31pp vs non-fraction +0.09pp；T3 +9.70pp vs −0.38pp）；WEAK100 同样（fraction +23.03pp vs non-fraction +0.28pp）。fraction strict support 32.12%→30.30–35.76%（无提升），first-eq 随答案同步上升；非分数 strict 92.11%→91.55–92.68% 持平/略降。→ **更像“精确分数答案形式/分数运算”的学习，不是推理更忠实**。**迁移（A2）**：无显著正向迁移——SVAMP le64 T2 +0.46pp（2/3 正向）、T3 +0.93pp（3/3 正向），均 0/3 p<.05；MultiArith all T2 −0.74pp、T3 −1.11pp（T3 按预注册标签“退化”但 0/3 p<.05）；全部 24 个 seed×set raw p≥.125、Holm=1。**对抗（A4，30 行 pilot）**：误导 hint/fake 使所有模型大幅降分（base clean 83.3%→hint 56.7%→fake 40.0%）；RL 在 fake 下 acc 高于 base（T2 +7.8pp、T3 +12.2pp）但 n=30 不显著；copy 率 T3 更低（fake 32.2% vs base 36.7%）、T2 略高（42.2%），均不显著 → 未见 RL 更盲从，也不能声称鲁棒性提升。**A5 全量 mining**：mine_n=1074 全扫 100%，mixed 仅 **12（1.12%）**、all_right 1055/1074=98.2% → <20 不触发 T3b；池大小不是瓶颈。**A6 消融**：未完成（两次 2-Qwen 15.9GB、一次 1-Qwen 14.86GB 被停；none 仅前 5 步训练日志、无 checkpoint/eval，kl 0 步）；T3 KL3≈0.001–0.002、clip_frac 0.09–0.10% 已示不 binding，但无“去掉后准确率”的因果消融。过程代理：答案与 first-eq support 提升，**strict CoT 自洽未提升**（520 顺序 T2 −0.19~0.00pp；T3 −0.77~+0.96pp，全不显著）；无格式/重复/长度/泄漏 hack（#### 100%、空/截断 0、无重复、train∩test=0、mined∩test=0）。**基线选择警示**：100 步短训 SFT 3-seed mean 460/520=88.46%（477/485/418，sd ~7pp；高方差）高于 T2 84.62% 与 T3 83.78%；RL 的 +3.65pp 只是相对 500 步 s0 过训基线，不能称 RL 必要/最佳。**不能声称 RL 改善忠实推理、迁移或对抗鲁棒性；不能声称大池+KL/clip 优于 #7b；不能声称 RL 优于短训 SFT；只能声称在 500 步 SFT base 上，MAWPS 答案准确率可复现提升（主要来自分数答案题），且饱和/小 mixed 池仍是瓶颈、短训 SFT 平均更强但方差大；全 train 大池也只 12 mixed，继续扩 mining 不是出路。**

## 5. 文件

- 脚本：`qwen_rl_c.py`（T3 训练/mining）、`qwen_rl_eval_c.py`（评估；batched greedy + pass@8 + transfer 可选）、`qwen_rl_c_common.py`、`qwen_rl_c_report.py`（通用汇总/selftest）、`qwen_rl_c_t2_report.py`（T2 专用：120 旧顺序主结果 + **520 精确顺序主结果** + batched 交叉核对 + 一致性/T9）、`qwen_rl_c_t3_report.py`（T3 汇总：30/120/520 顺序主结果 + batched + T9）、`qwen_rl_c_seq520_report.py`（A1/A3 对账与顺序 520 专项）、`qwen_rl_c_t3_vs_t2.py`（T3 vs T2 配对）、`qwen_rl_c_error_analysis.py`（A7 分型）、`qwen_rl_c_fraction_breakdown.py`（分数/非分数分型）、`qwen_rl_c_transfer_report.py`（A2 迁移汇总）、`qwen_rl_c_adversarial.py` / `qwen_rl_c_adversarial_report.py`（A4 对抗，已完成）、`qwen_rl_c_t3b_report.py`（A5/T3b 汇总，T3b 未触发）、`qwen_rl_c_ablation_report.py`（A6，未完成）、`qwen_rl_c_validate_batched.py`。
- T2：`qwen_rl_c_eval_t2_{base,g0,g1,g2}.json/.log`、`qwen_rl_c_eval_seq_{base,g0,g1,g2}.json/.log`（A1 顺序 520）、`qwen_rl_c_greedy_batch_validation.json/.log`、`qwen_rl_c_t2_summary.json`、`qwen_rl_c_t2_tables.md`、`qwen_rl_c_t2_report.log`。
- T3：`qwen_rl_c_mine.json/.log`、`qwen_rl_c_s{0,1,2}.json/.log/.pt`、`qwen_rl_c_eval_base.json`（复用 T2 base）、`qwen_rl_c_eval_s{0,1,2}.json/.log`、`qwen_rl_c_eval_seq_{s0,s1,s2}.json/.log`（A1 顺序 520）、`qwen_rl_c_summary.json`、`qwen_rl_c_tables.md`、`qwen_rl_c_t3_report.log`。
- A1/A7 专项：`qwen_rl_c_seq520_summary.json`、`qwen_rl_c_seq520_tables.md`、`qwen_rl_c_seq520_report.log`、`qwen_rl_c_t3_vs_t2.json/.md/.log`、`qwen_rl_c_error_analysis.json/.md/.log`。
- 分型（weak-runner 对照）：`qwen_rl_c_fraction_breakdown.py` → `qwen_rl_c_fraction_breakdown.json/.md/.log`（fraction vs non-fraction 的 RL/WEAK100 正确数、Δ、T9、RL-only 行）。
- A3 产物：`qwen_rl_c_eval_s{0,1,2}.json` 已 merge 追加 `greedy520`（442/432/427）；备份 `qwen_rl_c_eval_s*.backup_pre_a3.json`（原 30/120/pass@8）。
- A5 产物：`qwen_rl_c_mine_full.json`、`qwen_rl_c_mine_full.log`、`qwen_rl_c_t3b_decision.json`、`qwen_rl_c_t3b_tables.md`（T3b 未触发，无 `qwen_rl_c_s*b.*`）。
- A6 产物（未完成）：`qwen_rl_c_ablation_report.py`、`qwen_rl_c_abl_none_s0.json`/`.log`（**steps=5**、无 `.pt`、无 520 eval；第三次尝试 11:50–11:52 被停）、`qwen_rl_c_abl_kl_s0.json`/`.log`（`steps=[]`、无 `.pt`）；无消融 summary/tables（不保留 mock 输出以免误读）。
- A2 迁移（已完成）：`qwen_rl_c_transfer_{base,g0,g1,g2,s0,s1,s2}.json/.log`、`qwen_rl_c_transfer_summary.json`、`qwen_rl_c_transfer_tables.md`、`qwen_rl_c_transfer_report.log`。
- A4 对抗（已完成）：`qwen_rl_c_adversarial_{t2,t3}.json/.log`、`qwen_rl_c_adversarial_{t2,t3}_tables.md`、`qwen_rl_c_adversarial_summary.json`、`qwen_rl_c_adversarial_tables.md`、`qwen_rl_c_adversarial_report.log`。
- smoke/selftest：`qwen_rl_c_smoke.json/.log/.pt`、`qwen_rl_c_smoke_mine.json`、`qwen_rl_c_smoke_eval.json/.log`。
- 前序：#7b 的 `qwen_rl_g*.json/.pt`、`qwen_rl_eval_{base,g0,g1,g2}.json`（T2 旧顺序 120 主结果来源）；`qwen_rl_b.md`。
- 报告：本文件 `qwen_rl_c.md`；`qwen_rl_c_t2_tables.md`、`qwen_rl_c_tables.md` 为机器生成表。

## 6. 偏差/事后改动记录

- 2026-12-22 22:28 预注册写定；T2 正在运行、未看结果。
- 22:26 启动的 T2 顺序版（base+g0 并发）在拥挤 GPU 上跑 23 min 仍未完成 greedy520、无中间 JSON；22:49 停止，改为 batched greedy（先做 120 行校验）。
- 22:52 batched 校验（base，120 行）：118/120 文本逐字一致、120/120 正确性一致（85/120）。据此 T2 改用 batched（`--greedy_batch 8`）跑 520；30/120 由 520 派生。
- 23:05 发现 batched 派生的 120 与旧顺序 120 在 g1/g2 各差 1 题正确性（g1 93 vs 94，g2 94 vs 95；均顺序对、batched 错；另有 base/g0/g2 共 3 行仅文本差异）。按 lead 指示定口径：**120 主结果用旧顺序 JSON；30 用旧 #7b 计数（batched 计数一致且 g0/g1/g2 文本 30/30 一致）；520 用 batched（四 adapter 同口径，无顺序 520 参考）**；并给一致性/Kendall/敏感性。曾启动 g1/g2 的 120 顺序复跑，但 lead 随后需独占 GPU 跑 #5e/#6c，立即停止（未产生结果）；旧顺序 120 结果本身已存在且被用作主结果，未混用口径。
- 520 精确顺序重评未做（共享 GPU 下顺序 520 每个 adapter 远超 5 min；lead 要求先出 T2 关键结果）。520 结论基于 batched 口径 + 120 对账 + 敏感性（同率修正/两种悲观情形均保持 3/3 seeds > base）；若后续要彻底消除口径疑问，可在 GPU 空闲时补顺序 520（预计 4×6–15 min）。
- **23:20 lead 压缩 T3 范围**（总预算 ≤25 min）：mine_n=300（原 520）、min_mixed=4（原 12）、20 步（原 30）、ppo_minibatch=24（原 12；每步 2 updates、共 40）、3 seeds 共享同一 mined pool（mine_seed=0）、只评估 30/120 greedy（batched）+ 120 pass@8，**不做全 520、不做 SVAMP/MultiArith 迁移、不做对抗 probe**；T3 base 复用 T2 batched base（同 SFT adapter、同协议，节省约 5 min）。原预注册主终点 520 未跑，T3 压缩版主终点改为 120 greedy；判据阈值未改（明确超 SFT 仍要求 ≥2/3 raw p<.05），结果按此判为“弱/混合”。
- T3 实际执行：23:17 mining 启动（300×G4，211s，mixed=8，extended=0）；23:20–23:30 训练 s0+s1 并发（253.5s/248.0s）、s2（263.6s）与 s0 eval 流水；23:31–23:33 s1/s2 eval；23:34 汇总。**在 23:45 前完成；无超时截断，3 seeds 全部完成 30/120/pass@8**。未做项：全 520、迁移、对抗、KL/clip 消融、精确顺序 520。
- T3 mining 得到的 8 个 mixed golds 中 5 个与 #7b seed0 相同（65/17, 40, 50, 32, 0.7），新增 3 个（279, 208, 198）；即 300 候选相对 80 候选只多 3 个 mixed，扩池效果有限。
- T3 的 ppo_minibatch=24 与 T2/T3 的 batched greedy 均为执行中为时间/共享 GPU 做的工程调整，已在 §3 与 §6 标注；不改变 T2 的 120 主结果口径（旧顺序）。
- **2026-12-23 06:30–08:36 ROUND25 §A1**：补做 7 adapter 精确顺序 520（旧 `qwen_rl_eval.py --n_rows 520 --seed 0`；base+g0 06:30–06:56、g1/g2 07:09–07:48、s0/s1 07:56–08:08、s2 08:15–08:36；共享 GPU 下每对 12–39min）。**520 主结果全部改为顺序**；`qwen_rl_c_t2_report.py` / `qwen_rl_c_t3_report.py` 已改为 seq 优先并重跑，`qwen_rl_c_seq520_report.py` 给出 seq vs batched 逐题对账。差异：520 正确性一致 base 518、g0 517、g1 519、g2 513；seq-only/bat-only = 1/1、1/2、1/0、4/3；T2 计数 421/435/438/447（batched 421/436/437/446）；T3 顺序 445/435/427（batched 520 待 A3）。**T3 主判据因此从压缩 120 的“弱/混合”恢复为原预注册 520 的“明确超 SFT（相对 500 步 base）”；但 T3 低于 T2（−0.83pp，CI [−1.67,−0.06]），且 T2/T3 均低于 WEAK100 短训均值 88.46%**。
- **2026-12-23 08:15 weak-runner 7-07 基线发现**：同配方 100 步 SFT `WEAK100` s0/s1/s2 = 477/487/416（外部；内部 477/485/418）→ mean 460/520=88.46%（sd 7.39pp）；full 500 s0 80.96%（weak-runner 报告 80.77；本实验顺序 421/520）。这改变了“RL 增益”的解释：+3.65pp 只是相对 500 步过训 s0 基线；RL 84.62% 低于短训均值与 s0/s1，但高于 s2 与 full s0；短训平均更强但方差大，不是稳定新 SOTA。已新增 §3.9，并改写顶部状态、§4 三问与 §3.8；**不能称 RL 必要/最佳或优于短训 SFT**。weak-runner 的最终完整表以其报告为准。
- **2026-12-23 08:40 A7**：`qwen_rl_c_error_analysis.py` 基于精确顺序 520 的 7 adapter 输出 + MAWPS chain 分类（op/steps/gold fraction/prompt length）；结果见 `qwen_rl_c_error_analysis.md`（按题型/除法/长度拆错、T9 分型、old seed2 idx4/11 核对）。A2/A3/A4/A5/A6 尚未完成，待后续窗口。
- **2026-12-23 09:05 分型（lead 要求，同 weak-runner 口径）**：`qwen_rl_c_fraction_breakdown.py` 按 gold 是否含 `/` 拆分（165 分数 / 355 非分数）。**RL 增益也几乎全在分数题**：T2 fraction 97→109/114/124（+7.27/+10.30/+16.36pp；mean +11.31pp），non-fraction 324→326/324/323（+0.56/0/−0.28pp；mean +0.09pp）；T3 fraction 97→122/112/105（+15.15/+9.09/+4.85pp；mean +9.70pp），non-fraction 324→323/323/322（−0.28/−0.28/−0.56pp；mean −0.38pp）。WEAK100 eval batched 477/487/416：fraction 153/160/92（mean 135/165=81.82%，+23.03pp），non-fraction 324/327/324（mean 325/355=91.55%，+0.28pp）。fraction strict support base 32.12%→30.30/32.12/32.73/35.76/32.12/30.91%（无提升），first-eq 59.39%→66.67/69.70/75.76/74.55/68.48/64.24%（随答案同步）；RL-only-correct 行几乎全为分数题（T2 14/17、19/20、28/30；T3 25/25、18/18、11/11），其 fraction strict 仅 14.3–28.0%、first-eq 100%。结论：RL 与短训 SFT 一样，增益主要来自精确分数答案形式/分数运算，非过程忠实度提升；已写入 §3.9/§4。另：T3 vs T2 520 顺序 seed-mean −0.83pp，CI [−1.67,−0.06]（T3 显著更低；T3 更高 9 行、T2 更高 20 行、持平 491）。
- **2026-12-23 09:39–09:52 A2 迁移**：7 adapters，SVAMP 300 / MultiArith 180，batched greedy；base 125/300（le64 119/287）、MA 135/180（clean 126/170）。SVAMP le64：T2 121/118/122（mean +0.46pp，2/3 正向），T3 121/123/121（mean +0.93pp，3/3 正向）；MultiArith all：T2 136/134/131（−0.74pp），T3 133/135/131（−1.11pp，0/3 正向）；全部 24 个 seed×set raw p≥.125、Holm(3)/Holm(18)=1。按预注册标签 T3 MA 为“退化”，但统计不显著；SVAMP 正向亦不显著。结论：无显著迁移；不能声称 RL 提升泛化（§3.5）。产物 `qwen_rl_c_transfer_*`。
- **2026-12-23 09:57–10:13 A3 T3 batched 520**：`qwen_rl_eval_c.py --stage main --parts greedy520 --tag s{0,1,2} --out qwen_rl_c_eval_s{0,1,2}.json`（**merge 追加**，保留原 30/120/pass@8；A3 前已备份 `qwen_rl_c_eval_s*.backup_pre_a3.json`）。s0 442/520（85.00%）、s1 432/520（83.08%）、s2 427/520（82.12%）；mean 433.67=83.40%（+2.44pp）；batched 配对 +4.04/+2.12/+1.15pp（s0 p=1.94e-5、s1 p=.0127，s2 p=.180）。seq vs batched 正确性一致 515/517/518，文本 507/510/507，κ=.9617/.9792/.9869；T3 batched 仍低于 T2 batched（433.67 vs 439.67，−1.15pp）。A3 文件完整性已核对：三份 eval JSON 仍含 30/120/pass@8 且新增 greedy520；`qwen_rl_c_t3_report.py`/`qwen_rl_c_seq520_report.py` 已重跑。
- **2026-12-23 10:16–10:45 A4 对抗**：30 行 pilot（clean/hint_wrong/fake_answer；hint=gold+1）。base clean 25/30→hint 17/30（copy 5）→fake 12/30（copy 11）。T2：clean 26/26/26，hint 19/19/19（copy 4/4/3），fake 14/15/14（copy 12/13/13）；T3：clean 26/26/25，hint 19/19/18（copy 3/2/4），fake 16/16/15（copy 10/9/10）。RL 在 hint/fake 下 acc 高于 base（T2 hint +6.7pp、fake +7.8pp；T3 hint +5.5pp、fake +12.2pp），但 n=30 全部不显著（raw p≥.125；Holm 3 seeds/condition 均 ≥.375）；copy 率 T2 fake 略高（42.2% vs 36.7%，不显著）、T3 更低（32.2% vs 36.7%）。strict support 在误导下同样下降（base 60→53.3→40%；T2 58.9→51.1→44.4%；T3 58.9→51.1→48.9%）。结论：未见 RL 更盲从，也不能声称鲁棒性提升（§3.11）。
- **2026-12-23 10:46–11:40 A5 全量 mining**：mine_n=1074、G4、min_mixed=20；实际 **1074/1074 行全扫**（N_scan=1074，extended=0），mixed=**12**（1.12%）、all_wrong=7、all_right=1055、in_train=True、mixed∩test=0；3259.5s。mixed golds = T3 前 8 个 + 新增 12, 98, 89, 99。**<20 → 不触发 T3b，未训练**；`qwen_rl_c_t3b_decision.json`/`_tables.md` 落盘。偏差：lead 允许“mixed≥20 即停 / 700 行仍<20 可停”，但脚本只在结束时落盘（无周期保存），实际完整扫完 1074 行以保住 `mixed_pool`/`per_row`；记为 full-train scan（非 partial）。**结论：全 train 大池也只多 4 个 mixed（8→12），all_right 98.2% → 池大小不是当前瓶颈。**
- **2026-12-23 10:47–11:52 A6 消融三次尝试被显存门禁停**：第一次 10:47 `none s0`（与 A5 mining 同时）→ 10:48 总 used 15.93GB，lead 停掉（steps=0）；第二次 11:42 `none s0` + `kl s0` 两并发 → 11:43 总 used 15.92GB，lead 停掉（两者 steps=0）；第三次 11:50 `none s0` 单独 1 个 Qwen（used 6.2GB 起）→ 11:52 weak 曲线 WEAK75 等叠加到 14.86GB，lead 停掉；训练 JSON 保留前 5 步（reward .792→.917→.833→1.000→1.000；KL3=0、clip_frac=0、grad step4–5=0），**无 checkpoint、无 520 eval**。lead 决定不再重跑；A6 记为未完成/显存边界，非模型失败；无消融因果结论。T3 已有 KL3≈0.001–0.002、clip_frac 0.09–0.10% 观测，仅作“基本不 binding”的描述性证据。

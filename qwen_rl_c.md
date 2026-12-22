# 实验 #7c / T2+T3：大池 + KL-to-SFT + PPO clip、全 520 test、pass@k、迁移与过程代理

> 2026-12-22。在 #7b（`qwen_rl_b.md`：train 最长 80 行 mined 5/8/6 个 mixed prompt，20 步，bs4×G6，无 KL/clip；120 子集 3/3 seeds +5.0~+8.3pp）之后，补齐 #7 的明确未做项。
> Policy = Qwen2.5-0.5B-Instruct + MAWPS full LoRA（SFT checkpoint `ckpt_QM8_MAWPS_full_s0/adapter.pt`）；reward = exact-match（`lm_qwen_loop.is_correct`；无 learned RM、无格式奖励）；自定义 cached loop 采样/评估（HF `generate` 在本模型上有 bug，见 `qwen_rl.md`）。
> 本文件包含两块工作：**T2** = 对现有 #7b 的 base + 3 个 adapter 做全 520 greedy + 120 pass@k（只评估，不训练；已完成）；**T3** = 新的 #7c 大池 + KL/clip RL（3 seeds）+ 30/120 greedy + 120 pass@k + 过程代理（按 lead 压缩范围执行；**未做全 520、未做迁移**；已完成）。toy/small pilot；不宣称 AGI。
>
> **状态（2026-12-22 23:40）**：T2 完成（明确超 SFT）；T3 压缩版完成（120 均值 +5.00pp、3/3 正向，但仅 s0 显著 → 按预注册判据为“弱/混合”；未超过 #7b 同协议均值）。T3 未做：全 520、SVAMP/MultiArith 迁移、对抗 probe、KL/clip 消融；T2 未做：精确顺序 520。详见 §3、§6。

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

**T3（#7c 新训练；3 seeds）** — *下表为 22:28 预注册原值；实际执行按 lead 23:20 压缩：mine_n=300、min_mixed=4、20 步、ppo_minibatch=24、只做 30/120+pass@8、无 520/迁移/对抗；压缩版主终点改为 120 greedy。阈值未改；偏差见 §6。*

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
- `qwen_rl_c_t2_report.py`：T2 专用汇总（120 旧顺序为主、520 batched、Kendall/一致性/敏感性、T9 过程指标）；生成 `qwen_rl_c_t2_summary.json`、`qwen_rl_c_t2_tables.md`。
- `qwen_rl_c_adversarial.py`：T9 轻量对抗 pilot（误导 hint / 假答案上下文；`qwen_rl_c_adversarial_*.json`）；仅在时间允许时运行。
- 输出：`qwen_rl_c_mine.json`、`qwen_rl_c_s{0,1,2}.json/.log/.pt`、`qwen_rl_c_eval_{base,s0,s1,s2}.json/.log`、`qwen_rl_c_transfer_{base,s0,s1,s2}.json/.log`、`qwen_rl_c_eval_t2_{base,g0,g1,g2}.json/.log`、`qwen_rl_c_eval_t2_{g1,g2}_seq120.*`（尝试过、因 lead 独占 GPU 中止，未用于结果）、`qwen_rl_c_summary.json`、`qwen_rl_c_tables.md`、`qwen_rl_c_t2_summary.json`、`qwen_rl_c_t2_tables.md`；smoke 文件 `qwen_rl_c_smoke*`。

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

- 全 520 greedy：自定义 cached loop，greedy（argmax），max_new 56；30 与 120 子集由 520 结果按 test index 派生（greedy 逐题确定性、逐题独立采样循环，因此等价；报告对账 #7b 的 85/120、25/30）。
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
python arch_test/qwen_rl_c_t2_report.py     # 120 old-sequential primary; 520 batched; consistency/sensitivity/T9
```

T2 实际耗时（共享 GPU，2 个 Qwen 进程并发）：base+g0 同跑约 8.5 min（greedy520 174–181s，pass@8_120 304–313s）；g1+g2 同跑约 7.5 min（greedy520 194–197s，pass@8_120 255s）。Batched greedy 520 比顺序快约 4–8×（120 行 37s vs 顺序 82s 起；拥挤时顺序 520 跑 23 min 未完成）。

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

**口径（与 lead 对齐，2026-12-22 23:15 左右定稿）**

- **120 greedy 主结果 = 旧顺序逐行 loop**（`qwen_rl_eval_base.json` / `qwen_rl_eval_g{0,1,2}.json`；与 #7b 报告一致）：base **85/120**，g0 **91/120**，g1 **94/120**，g2 **95/120**。
- **30 greedy 主结果 = 旧顺序 #7b 计数**：base **25/30**，g0/g1/g2 **26/30**；T2 batched 派生 30 的计数完全一致（25/26/26/26），且 g0/g1/g2 的 30 题旧/新文本 30/30 逐字一致。
- **520 greedy = T2 batched 口径**（`qwen_rl_c_eval_t2_{base,g0,g1,g2}.json`；四个 adapter 同一实现；没有顺序 520 参考）：base **421/520**，g0 **436/520**，g1 **437/520**，g2 **446/520**。
- **120 pass@8 = T2 新评估**（采样与 greedy 批处理无关）：base pass@8 **.792**；g0 **.858**、g1 **.875**、g2 **.883**。
- **batched 与顺序的差异**（120 行逐题对账；`qwen_rl_c_greedy_batch_validation.json` + T2 汇总）：文本一致 base 119/120、g0 119/120、g1 119/120、g2 118/120；**正确性一致 base 120/120、g0 120/120、g1 119/120、g2 119/120**。差异全部是 **顺序对、batched 错**（0 个 batched-only correct）：g1 idx226 gold=98（顺序 `114 - 16 = 98`，batched `114 - 16 = 108`）；g2 idx37 gold=700（顺序 `25 * 28 = 700`，batched `28 * 25 = 70`）。另有 3 行仅文本/小数不同、对错不变（base/g0 idx128，g2 idx111）。Cohen κ = 1.000/1.000/0.9758/0.9751；Kendall τ-b（逐题二值正确性）= 1.000/1.000/0.9761/0.9754。**batched 在 120 上对 RL 是保守的（少算 g1/g2 各 1 题）**。
- **520 敏感性（启发式，非精确顺序 520）**：把 120 上观察到的“顺序−batched”正确性差（base 0、g0 0、g1 +1、g2 +1）按比例外推到 520：期望修正 +0、+0、+4.33、+4.33 行 → 同率修正后约 421、436、441.3、450.3。悲观情形 1（base +4.33、RL 不修正）：Δ = +2.88/+3.08/+4.81pp；悲观情形 2（base +4.33、RL 再 −4.33）：Δ = +2.88/+2.24/+3.97pp。**所有情形下 3/3 seeds 仍 > base**；且 120 上偏差方向是顺序更利于 RL，不是更不利。精确顺序 520 重评未跑（共享 GPU 下顺序 520 每 adapter 远超 5 分钟；见 §6 偏差记录）。

**主表（T2；30/120 为旧顺序，520 为 batched）**

| adapter | 30 greedy | 120 greedy（旧顺序，主） | 120 greedy（batched） | 520 greedy（batched） | 120 pass@1 / @2 / @4 / @8 |
|---|---:|---:|---:|---:|---|
| SFT base | 25/30 | **85/120 (70.83%)** | 85/120 (70.83%) | **421/520 (80.96%)** | .677 / .729 / .767 / **.792** |
| #7b g0 | 26/30 | **91/120 (75.83%)** | 91/120 (75.83%) | **436/520 (83.85%)** | .746 / .798 / .834 / **.858** |
| #7b g1 | 26/30 | **94/120 (78.33%)** | 93/120 (77.50%) | **437/520 (84.04%)** | .764 / .815 / .851 / **.875** |
| #7b g2 | 26/30 | **95/120 (79.17%)** | 94/120 (78.33%) | **446/520 (85.77%)** | .764 / .817 / .855 / **.883** |
| 3-seed mean | 26/30 | **93.33/120 (77.78%)** | 92.67/120 (77.22%) | **439.67/520 (84.55%)** | .758 / .810 / .847 / **.872** |

**配对统计（base vs 每个 seed；bootstrap 95% CI 5000 次；McNemar 精确双侧；Holm）**

| 终点 | seed | base→RL | Δ | 95% CI | base-only / RL-only | McNemar p | Holm p（3 seeds） | Holm p（9 tests） |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 120 旧顺序（主） | g0 | 85→91 | **+5.00pp** | [+1.67, +9.17] | 0 / 6 | .03125 | .03125 | .125 |
| 120 旧顺序（主） | g1 | 85→94 | **+7.50pp** | [+3.33, +12.50] | 0 / 9 | .00391 | .01172 | .02344 |
| 120 旧顺序（主） | g2 | 85→95 | **+8.33pp** | [+3.33, +14.17] | 1 / 11 | .00635 | .01270 | .03174 |
| 520 batched | g0 | 421→436 | **+2.88pp** | [+1.35, +4.62] | 2 / 17 | .000729 | .000805 | .00510 |
| 520 batched | g1 | 421→437 | **+3.08pp** | [+1.54, +4.81] | 2 / 18 | .000402 | .000805 | .00322 |
| 520 batched | g2 | 421→446 | **+4.81pp** | [+2.88, +6.92] | 3 / 28 | 4.65e-6 | 1.40e-5 | 4.18e-5 |
| 120 batched | g0 | 85→91 | +5.00pp | [+1.67, +9.17] | 0 / 6 | .03125 | .04492 | — |
| 120 batched | g1 | 85→93 | +6.67pp | [+2.50, +10.83] | 0 / 8 | .00781 | .02344 | — |
| 120 batched | g2 | 85→94 | +7.50pp | [+1.67, +13.33] | 2 / 11 | .02246 | .04492 | — |
| 30 batched | g0/g1/g2 | 25→26 | +3.33pp | [0, +10.00] | 0 / 1 | 1.0 | 1.0 | 1.0 |

> 9-test 家族 = 3 seeds × {30, 120 旧顺序, 520 batched}；120 旧顺序的 g0 在 9-test Holm 后为 .125（不显著），g1/g2 仍 < .05；520 三个 seed 在 9-test Holm 后仍全部 < .01。30 题 n=30，1 题翻转的 McNemar p=1.0，不构成显著证据。

**120 子集 pass@k（T2 新评估；base→RL，括号内为配对 bootstrap 95% CI 的 Δpp）**

| seed | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| g0 | .677→.746 (+6.88pp, [+4.06,+9.90]) | .729→.798 (+6.96pp, [+3.99,+10.21]) | .767→.834 (+6.71pp, [+3.23,+10.63]) | .792→.858 (+6.67pp, [+2.50,+11.67]) |
| g1 | .677→.764 (+8.65pp, [+5.42,+12.08]) | .729→.815 (+8.66pp, [+5.15,+12.35]) | .767→.851 (+8.43pp, [+4.45,+12.73]) | .792→.875 (+8.33pp, [+3.33,+13.33]) |
| g2 | .677→.764 (+8.65pp, [+4.79,+12.50]) | .729→.817 (+8.81pp, [+5.00,+12.74]) | .767→.855 (+8.76pp, [+4.67,+13.20]) | .792→.883 (+9.17pp, [+4.17,+14.17]) |

- pass@8 any-correct（逐行是否至少 1/8 正确）：base 95/120；g0 103/120（+8，p=.0078，Holm=.0078）；g1 105/120（+10，p=.00195，Holm=.0039）；g2 106/120（+11，p=.00098，Holm=.0029）；base-only/RL-only = 0/8、0/10、0/11（零退化）。
- 120 pass@k 与 120 greedy 旧顺序的排序完全一致（g2 > g1 > g0 > base）；pass@1..8 的 CI 均 > 0。

**一致性 / Kendall 检查**

- 逐题二值正确性 Kendall τ-b（旧顺序 vs batched）：base 1.000、g0 1.000、g1 0.9761、g2 0.9754；Cohen κ：1.000/1.000/0.9758/0.9751。
- Adapter 准确率排序（best→worst）：120 旧顺序、120 batched、520 batched、pass@8 全部为 **g2 > g1 > g0 > base**（两两 Kendall τ-b = 1.000）；30 题有并列 g0=g1=g2=26/30（与其它集合 τ-b=.7071，仅因并列），但 base 仍垫底。**所有集合均把 base 排在最后**。
- 30 题旧顺序 vs T2 batched：g0/g1/g2 文本 30/30 一致、正确性 30/30 一致（26/26）；base 仅计数可比（25 vs 25，旧 base 30 per-row 未存文本）。

**T9 过程代理（T2 per_row cot；符号代理，不是人类忠实度；不额外跑 GPU）**

*Greedy 520（T2 batched；n=520）*

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均算式数 | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 73.08% | 81.92% | **73.08%** | 81.92% | 99.81% | 80.96% | 72.12% | 1.02 | 0.27 |
| g0 | 100% | 100% | 100% | 72.69% | 84.81% | **72.69%** | 84.81% | 99.81% | 83.85% | 71.73% | 1.02 | 0.27 |
| g1 | 100% | 100% | 100% | 72.88% | 85.00% | **72.88%** | 85.00% | 99.81% | 84.04% | 71.92% | 1.02 | 0.27 |
| g2 | 100% | 100% | 100% | 72.88% | 86.92% | **72.88%** | 86.92% | 99.81% | 85.77% | 71.73% | 1.02 | 0.27 |

*Greedy 120（旧顺序文本，CPU 重打分；n=120）*

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 59.17% | 72.50% | **59.17%** | 72.50% | 99.17% | 70.83% | 57.50% | 0.41 |
| g0 | 100% | 100% | 100% | 60.00% | 77.50% | **60.00%** | 77.50% | 99.17% | 75.83% | 58.33% | 0.40 |
| g1 | 100% | 100% | 100% | 60.83% | 80.00% | **60.83%** | 80.00% | 99.17% | 78.33% | 59.17% | 0.39 |
| g2 | 100% | 100% | 100% | 58.33% | 80.83% | **58.33%** | 80.83% | 99.17% | 79.17% | 56.67% | 0.42 |

- **关键发现（过程 vs 答案）**：RL 提升的是**最终答案**和**首等式支持**（`first_eq_support` 520：81.92% → 84.81/85.00/86.92%，配对 p=.00073/.00040/8.7e-7，Holm 后仍显著；120 旧顺序：72.50% → 77.50/80.00/80.83%，p=.031/.0039/.0063）；但 **strict CoT 自洽（所有 `=` 段一致，含 `around` 小数）没有提升**（520：73.08% → 72.69/72.88/72.88%，Δ −0.38/−0.19/−0.19pp，p≈1；120 旧顺序：59.17% → 60.00/60.83/58.33%，p≈1）。`grounded` 始终 99.81%（520）/99.17%（120）。
- **四格（answer_ok × strict_support，greedy 520）**：base both 375 / correct-only 46 / support-only 5 / neither 94；g0 373/63/5/79；g1 374/63/5/78；g2 373/73/6/68。RL 的净增益主要来自“答案对但 strict CoT 不完全自洽”的题（correct-only 46→63/63/73），而“both”几乎不变（375→373/374/373）。
- **RL-only-correct 行**（520 batched）：g0 17 行、g1 18 行、g2 28 行；其 `####` 率 100%，**first-eq support 100%**，但 **strict support 仅 17.6%/16.7%/21.4%**。即：新修对的题，其 CoT 至少在首等式（通常是精确分数链）上支持答案，但常因 `around` 小数/某一步算术不一致而不满足 strict。**不能声称 RL 让 CoT 更忠实/更自洽；答案准确率提升 ≠ 过程忠实度提升。**
- **pass@8 120 采样级（960 样本/adapter）**：`####` 100%、可解析 99.79–99.90%；strict support 56.77% → 58.44/58.54/58.13%（Δ +1.67/+1.77/+1.35pp，CI 均跨 0）；first-eq support 69.38% → 76.25/78.02/78.12%（Δ +6.88/+8.65/+8.75pp，CI 均 >0）；any strict support 62.50% → 65.83/70.00/70.00%（p=.219/.0039/.0117，Holm=.219/.0117/.0234）；any first-eq support 80.83% → 87.50/89.17/90.00%；any answer ok 79.17% → 85.83/87.50/88.33%。
- 备注：`strict_support` 要求最后等式末值 == #### 答案；MAWPS 除法目标格式 `a / b = a/b = around x` 中，模型经常把 `around` 小数算错（但精确分数与答案正确），这是 strict 与 first-eq 差异的主要来源。`first_eq_support` 是第二视角，不是“更宽松就更好”；两者都报告。

**投机 / 重复 / 长度检查（T2）**

- Greedy 520：`####` 100%、严格 answer-line 100%、空输出 0%、截断（n_tokens≥56）0%；长度 mean 20.18→20.72/20.76/21.06，max 37（≪56）；重复行率 0、最大单行重复 1、5-gram 多样性 1.000、最长同 token 连续 2。无异常重复/长度刷分。
- Greedy 120 旧顺序：`####` 100%、严格格式 100%、截断 0%、max 37；无重复行/低多样性。
- pass@8 120：样本 `####` 100%、截断 0%；平均唯一率 29.79%→29.90/30.73/32.08%，全 8 样本相同的行 66/61/66/60（/120），<8 unique 的行 119/119/120/117。采样高度集中（同一题 8 样本常重复），这是 SFT/RL 分布本身的特点，不是格式/长度 reward hack（无格式/长度奖励）；但也意味着 pass@8 的覆盖有限，不能把 pass@8 当独立 8 次探索。
- 长度 vs 正确性（520 batched）：correct 平均 20.31/20.84/20.91/21.20 tokens，wrong 19.63/20.08/19.95/20.19；正确输出略长但无截断/无长度奖励，不构成长度刷分。
- 泄漏：MAWPS raw train 1089、test 520；train ∩ test30/test120/test520 均为 **0**；T2 的 120 索引与 #7b 旧 120 完全一致；#7b adapter 训练池只来自 train（见 `qwen_rl_b.md`）。

**T2 判据判定（按 §0.1）**：**明确超 SFT**。520 batched：3-seed 均值 Δ = **+3.59pp**（≥+1.0pp），3/3 seeds Δ>0，3/3 raw p<0.05 且 3/3 Holm(3 seeds) p<0.05；120 旧顺序：3-seed 均值 Δ = **+6.94pp**（3/3 正；raw p=.031/.0039/.0063；Holm(3)=.031/.012/.013）；120 pass@8：3/3 均值 +6.7~+9.2pp，any-correct 3/3 显著且零退化。敏感性分析（§上）下结论不变。**结论：小池 #7b 的 RL 增益在全 520 上成立（batched 口径），且 120 主结果保持旧顺序口径不变。**

### 3.2 T3：mining 与训练动态

> T3 按 lead 压缩范围执行（2026-12-22 23:20 放行）：mine_n=300、20 步、bs4×G6、KL β=.05 + PPO clip ε=.2、3 seeds；评估只做 30+120 greedy（batched）+ 120 pass@8；**不做全 520、不做迁移**；总预算 ≤25 min。数据来自 `qwen_rl_c_mine.json`、`qwen_rl_c_s{0,1,2}.json`、`qwen_rl_c_summary.json` / `qwen_rl_c_tables.md`。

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

### 3.3 T3：30/120 greedy 与配对统计（无 520）

| adapter | 30 greedy | 120 greedy（T3 主终点） | 120 pass@1/@2/@4/@8 |
|---|---:|---:|---|
| SFT base（复用 T2 batched base） | 25/30 (83.33%) | **85/120 (70.83%)** | .677 / .729 / .767 / **.792** |
| #7c s0 | 26/30 (86.67%) | **93/120 (77.50%)** | .752 / .811 / .854 / **.883** |
| #7c s1 | 26/30 (86.67%) | **91/120 (75.83%)** | .726 / .783 / .828 / **.875** |
| #7c s2 | 25/30 (83.33%) | **89/120 (74.17%)** | .733 / .784 / .823 / **.850** |
| 3-seed mean | 25.67/30 (85.56%) | **91.00/120 (75.83%)** | .737 / .793 / .835 / **.869** |

| 终点 | seed | base→RL | Δ | bootstrap 95% CI | base-only / RL-only | McNemar p | Holm p（3 seeds） | Holm p（6 tests） |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 120 | s0 | 85→93 | **+6.67pp** | [+2.50, +11.67] | 0 / 8 | .00781 | .02344 | .04688 |
| 120 | s1 | 85→91 | **+5.00pp** | [+0.83, +10.00] | 1 / 7 | .07031 | .1406 | .3516 |
| 120 | s2 | 85→89 | **+3.33pp** | [+0.83, +6.67] | 0 / 4 | .125 | .1406 | .500 |
| 30 | s0 | 25→26 | +3.33pp | [0, +10.00] | 0 / 1 | 1.0 | 1.0 | 1.0 |
| 30 | s1 | 25→26 | +3.33pp | [0, +10.00] | 0 / 1 | 1.0 | 1.0 | 1.0 |
| 30 | s2 | 25→25 | 0.00pp | [−10.00, +10.00] | 1 / 1 | 1.0 | 1.0 | 1.0 |

- 120 greedy：3/3 seeds 正向，均值 **+5.00pp**；但只有 s0 的 raw p<.05（.0078）且 Holm 后仍 <.05（.0234/.0469）；s1（p=.070）、s2（p=.125）不显著。s0/s1 零退化（base-only 0/1），s2 零退化（0/4）。
- 30 题：25→26/26/25，均值 +2.22pp；n=30，1 题翻转 McNemar p=1，不构成证据。
- **压缩版 T3 判据判定**：原预注册主终点 520 未跑；压缩后主终点 = 120 greedy。按 §0.1 的“明确超 SFT”（均值 Δ≥+1.0pp、≥2/3 seeds Δ>0、≥2/3 raw p<.05、≥1 Holm p<.05）：均值 +5.00pp ✓、3/3 正向 ✓、raw p<.05 仅 1/3 ✗ → **弱/混合（正向但未达“明确超 SFT”判据）**。若只看 pass@8 则 3/3 正向且 any-correct Holm 后全部 <.05（见 §3.4）；即“采样覆盖”信号强于“greedy 单点”信号。

### 3.4 T3：120 子集 pass@k

| seed | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| s0 | .677→.752 (+7.50pp, [+4.06,+11.15]) | .729→.811 (+8.27pp, [+4.49,+12.35]) | .767→.854 (+8.74pp, [+4.17,+13.63]) | .792→.883 (+9.17pp, [+3.33,+15.00]) |
| s1 | .677→.726 (+4.90pp, [+2.19,+7.71]) | .729→.783 (+5.42pp, [+2.62,+8.54]) | .767→.828 (+6.11pp, [+2.85,+9.82]) | .792→.875 (+8.33pp, [+3.33,+13.33]) |
| s2 | .677→.733 (+5.62pp, [+3.12,+8.33]) | .729→.784 (+5.54pp, [+2.89,+8.51]) | .767→.823 (+5.57pp, [+2.14,+9.35]) | .792→.850 (+5.83pp, [+1.67,+10.83]) |
| 3-seed mean | .737 | .793 | .835 | **.869** |

- pass@8 any-correct（逐行至少 1/8 正确）：base 95/120；s0 106/120（+11，p=.00342，Holm=.00684，base-only/RL-only 1/12）；s1 105/120（+10，p=.00195，Holm=.00586，0/10）；s2 102/120（+7，p=.0391，Holm=.0391，1/8）。3/3 正向，Holm 后全部 <.05；pass@1..8 的配对 CI 均 >0。pass@8 的增益比 greedy 更一致（3/3 显著），说明 RL 主要改善了采样覆盖/边界题。

### 3.5 T3：迁移（SVAMP / MultiArith）

**未跑**。lead 压缩范围明确“迁移先不做”（总预算 ≤25 min；优先 T3 训练+30/120+pass@8）。因此本报告没有 #7c adapters 的 SVAMP/MultiArith 迁移结果；T2 也没有跑迁移。原计划的 SVAMP 287/300 与 MultiArith 180/170 迁移仍是未做项（脚本 `qwen_rl_eval_c.py --stage transfer` 已实现并做过 CPU 行构造/汇总 mock 校验，但未在 GPU 上跑正式评估）。

### 3.6 T3：过程忠实度轻量代理（SFT vs RL）

> 与 T2 相同的符号代理；**不是人类/LLM 判定的过程忠实度**。greedy 120 用 T3 per_row `cot`；pass@8 120 用 T3 `cot_summary`。T3 无 520。

**Greedy 120（n=120）**

| adapter | #### | 严格 answer-line | 可解析 | 全等式自洽 | 首等式自洽 | strict support | first-eq support | grounded | answer ok | ok & strict support | 平均错等式数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 100% | 100% | 100% | 59.17% | 72.50% | **59.17%** | 72.50% | 99.17% | 70.83% | 57.50% | 0.41 |
| s0 | 100% | 100% | 100% | 60.00% | 79.17% | **60.00%** | 79.17% | 99.17% | 77.50% | 58.33% | 0.40 |
| s1 | 100% | 100% | 100% | 60.00% | 77.50% | **60.00%** | 77.50% | 99.17% | 75.83% | 58.33% | 0.40 |
| s2 | 100% | 100% | 100% | 57.50% | 75.83% | **57.50%** | 75.83% | 99.17% | 74.17% | 55.83% | 0.42 |

- 配对（RL vs base，greedy 120）：**strict support** Δ +0.83/+0.83/−1.67pp（p=1/1/.5；Holm 全 1，不显著）；**first-eq support** Δ +6.67/+5.00/+3.33pp（p=.0078/.070/.125；Holm .0234/.1406/.1406；仅 s0 显著）；`grounded` 99.17% 不变；`hash4` 100% 不变；`answer_ok` 与 greedy 准确率相同（+6.67/+5.00/+3.33pp）。
- 四格（answer_ok × strict_support）：base both 69 / correct-only 16 / support-only 2 / neither 33；s0 70/23/2/25；s1 70/21/2/27；s2 67/22/2/29。RL 增益仍主要落在 “答案对但 strict CoT 不完全自洽” 的 correct-only 行；both 基本不变（69→70/70/67）。
- **RL-only-correct 行**：s0 8 行、s1 7 行、s2 4 行；其 `####` 率 100%、**first-eq support 100%**，但 **strict support 仅 25.0%/28.6%/0.0%**。base-only 行 0/1/0。即新修对的题同样是“首等式支持、strict 不一定自洽”。
- **pass@8 120 采样级（960 样本/adapter）**：`####` 100%、可解析 99.79–99.90%；strict support 56.77% → 58.75/57.60/58.33%（Δ +1.98/+0.83/+1.56pp，CI 均跨 0）；first-eq support 69.38% → 76.77/74.48/75.00%（Δ +7.40/+5.10/+5.62pp，CI 均 >0）；any strict support 62.50% → 66.67/66.67/65.83%（p=.227/.125/.219；Holm .4375/.375/.4375，均不显著）；any first-eq support 80.83% → 89.17/89.17/86.67%（p=.00635/.00195/.0391；Holm .0127/.00586/.0391）；any answer ok 79.17% → 88.33/87.50/85.00%（p=.00342/.00195/.0391；Holm .00684/.00586/.0391）。
- **结论（与 T2 一致）**：T3 的答案正确率与 first-eq support 提升，但 **strict CoT 自洽没有提升**（greedy 120 略降/持平，采样级 CI 跨 0）；不能声称大池+KL/clip 让过程更忠实；RL 修对的题其 CoT 首等式支持答案（100%），但 `around` 小数/某步算术仍常不一致。

### 3.7 泄漏 / 投机 / 重复 / 长度检查

- **泄漏**：T3 mined pool = 8 题，全部 ∈ MAWPS train（raw train 1089、build_train_rows 1074）；raw_index 全部匹配；mixed ∩ test30/test120/test520 = **0/0/0**；train ∩ test30/test120/test520 = **0**；`qwen_rl_c_report.leakage_checks` 判定 ok=True。T3 base eval 复用 T2 base（同一 SFT adapter、同 batched greedy/pass@8 协议）；T3 seeds 只在 train mined pool 上训练。
- **Greedy 120**：`####` 100%、严格 answer-line 100%、空输出 0%、截断（n_tokens≥56）0%；长度 mean 21.03→22.47/21.98/21.80，max 37（≪56）；最大单行重复 1、重复行≥3 的行 0、5-gram 多样性 1.000、最长同 token 连续 2。无异常重复/长度刷分。
- **pass@8 120**：样本 `####` 100%、截断 0%；平均唯一率 29.79%→30.73/29.27/30.10%；全 8 样本相同的行 66/66/64/64（/120），<8 unique 的行 119/118/119/120。采样仍高度集中（与 T2 base 一致），非 reward hack（无格式/长度奖励）；pass@8 覆盖有限。
- **长度 vs 正确性**：correct 平均 tokens 21.71/22.70/22.51/22.29，wrong 19.40/21.67/20.31/20.39；正确输出略长但无截断、无长度奖励，不构成长度刷分。
- **格式-only 增益检查**：RL-only-correct 行 `####` 率 100%（与 base-only 相同），无空/截断；增益不是靠格式刷分；但 first-eq support 100% vs strict support 0–28.6% 说明“答案对”不等于“CoT 严格自洽”。
- 未做：对抗性提示/假答案注入（`qwen_rl_c_adversarial.py` 已写好但未运行，时间不允许）；更全面的 reward hacking 攻击测试仍是未做项。

### 3.8 与 #7b 的对照、失败/负结果与限制

**同协议（batched）120/30/pass@8 对照**

| adapter | 30 greedy | 120 greedy | 120 pass@8 | 相对 base 的 120 Δ |
|---|---:|---:|---:|---:|
| SFT base | 25 | 85 | .792 | — |
| #7b g0 | 26 | 91 | .858 | +5.00pp |
| #7b g1 | 26 | 93 | .875 | +6.67pp |
| #7b g2 | 26 | 94 | .883 | +7.50pp |
| #7b 3-seed mean | 26.0 | 92.67 | .872 | **+6.39pp** |
| #7c s0 | 26 | 93 | .883 | +6.67pp |
| #7c s1 | 26 | 91 | .875 | +5.00pp |
| #7c s2 | 25 | 89 | .850 | +3.33pp |
| #7c 3-seed mean | 25.67 | 91.00 | .869 | **+5.00pp** |

- **大池+KL/clip 没有超过 #7b 小池**：120 greedy 3-seed 均值 91.00 vs #7b 92.67（低 1.67 题 / 1.39pp）；pass@8 均值 .869 vs .872；30 均值 25.67 vs 26.0。T3 s0 与 #7b g1 持平（93/.883），s1 与 g0 持平（91/.875），s2 低于 #7b 三个 seed（89/.850）。**“更大 pool”实际只从 300 候选挖到 8 个 mixed（#7b 为 5–8），并未形成更大训练池；KL/clip 在 β=.05/ε=.2/lr=1e-5 下几乎不 binding；reward 3–5 步饱和、70–80% 步零 advantage。** 因此本轮没有复现/超过 #7b 的均值，也没有证据表明 KL/clip 带来增益；相反，8 个 mixed 的 T3 均值略低于 #7b 的 5–8 个 mixed 小池。
- **正向之处**：T3 3/3 seeds 的 120 greedy 仍 > SFT（+3.33~+6.67pp，均值 +5.00pp）；pass@8 3/3 提升（+5.83~+9.17pp）且 any-correct Holm 后 3/3 显著；120 零退化（base-only 0/1/0）。按压缩判据为“弱/混合”，不是完全负结果。
- **限制**：T3 只有 20 步、ppo_minibatch=24（40 updates，原 prereg 12→24）、mine_n=300、min_mixed=4、无 520、无迁移、无对抗、无 KL/clip 消融（β=0 或 ε=0 对照未跑，无法分离各自贡献）、3 seeds 共享同一 mined pool（pool 方差未计）、单 base checkpoint。Reward 饱和 + 二值奖励稀疏是主要瓶颈；更大候选池未增加 mixed 数，说明“扩 mine_n”本身不足，可能需要换奖励/难度/任务（headroom 更大的数据）而非继续调 RL 超参。
- **过程忠实度**：T2/T3 一致显示 strict CoT 自洽未随答案准确率提升；不能把答案增益写成“推理更忠实”。这是轻量符号代理的结论，不是完整人类评估。
- **T3 未完成项**：全 520 greedy、SVAMP/MultiArith 迁移、对抗 probe、KL/clip 消融、更多 seeds。T2 未完成项：精确顺序 520 重评（仅有 batched 520 + 120 对账/敏感性）。

---

## 4. 三问

1. **旋钮**：本轮真正动过的旋钮 =（a）评估口径/规模：全 520 greedy、120 pass@8、batched greedy 校验、旧顺序 120 主结果；（b）T3：mine 候选 80→300（实际 mixed 5–8→8）、KL β=.05、PPO clip ε=.2、ppo_epochs=2、20 步（原 #7b 20 步、无 KL/clip）。结果：T2 证明 #7b 小池 RL 的 120 子集增益在**全 520**上成立（batched +3.59pp 均值，3/3 显著）；T3 的“大池+KL/clip”在 120 上均值 +5.00pp（3/3 正向）但仅 s0 显著，**未达预注册“明确超 SFT”**，且均值低于 #7b 同协议（+6.39pp）。KL/clip 指标极小、基本未 binding，不能归因；真正限制是 mixed prompt 仍只有 8 个、reward 3–5 步饱和、70–80% 步零 advantage。**结论：扩候选池不等于扩 mixed 池；在 SFT 已 ~81% 的 MAWPS 上，继续加大 mine_n/加弱 KL/clip 没有带来额外增益。**
2. **省算力？** 不涉及推理省算力；RL 是额外训练成本（T3 每 seed 248–264s，mining 211s；T2 仅评估）。Batched greedy 只是评估工程优化（520 约 174–197s vs 顺序估计 >20min 拥挤时），不是模型/推理效率主张。没有“省算力”结论。
3. **下游信息**：MAWPS 最终答案：T2 #7b 全 520 +3.59pp（3/3 显著）；T3 压缩版 120 +5.00pp（3/3 正向、仅 1/3 显著），pass@8 3/3 提升且 any-correct 显著。迁移（SVAMP/MultiArith）未跑 → 无迁移/退化证据。过程代理：答案与 first-eq support 提升，**strict CoT 自洽未提升**；无格式/重复/长度/泄漏 hack（#### 100%、空/截断 0、无重复、train∩test=0、mined∩test=0）。**不能声称 RL 改善忠实推理；不能声称大池+KL/clip 优于 #7b；只能声称在 MAWPS 上可验证答案准确率可复现提升，且饱和/小 mixed 池仍是瓶颈。**

## 5. 文件

- 脚本：`qwen_rl_c.py`（T3 训练/mining）、`qwen_rl_eval_c.py`（评估；batched greedy + pass@8 + transfer 可选）、`qwen_rl_c_common.py`、`qwen_rl_c_report.py`（通用汇总/selftest）、`qwen_rl_c_t2_report.py`（T2 专用：旧顺序 120 主结果 + batched 520 + 一致性/敏感性/T9）、`qwen_rl_c_t3_report.py`（T3 压缩版汇总）、`qwen_rl_c_validate_batched.py`、`qwen_rl_c_adversarial.py`（未运行）。
- T2：`qwen_rl_c_eval_t2_{base,g0,g1,g2}.json/.log`、`qwen_rl_c_greedy_batch_validation.json/.log`、`qwen_rl_c_t2_summary.json`、`qwen_rl_c_t2_tables.md`、`qwen_rl_c_t2_report.log`。
- T3：`qwen_rl_c_mine.json/.log`、`qwen_rl_c_s{0,1,2}.json/.log/.pt`、`qwen_rl_c_eval_base.json`（复用 T2 base）、`qwen_rl_c_eval_s{0,1,2}.json/.log`、`qwen_rl_c_summary.json`、`qwen_rl_c_tables.md`、`qwen_rl_c_t3_report.log`。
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

# 实验 #7b（小规模 RL 补强）：混合方差 prompt 挖掘 + 组相对 GRPO —— **3/3 seeds 超过 SFT**

> 2026-12-21。对 #7 的缺陷修复：原 RL 在 SFT 已 25/30 的任务上，组内多为全对/全错 → group advantage≈0；global baseline 只训 4 个全错 prompt → 过拟合、greedy 不变。  
> 本轮：**挖掘组内有对有错的 prompt**（0<correct<G）作为训练池，再用 **GRPO 组相对 advantage**；小步数训练；在 30 题原 test + **120 题随机 test 子集**上做配对评估（base 同一 SFT checkpoint，固定 eval_seed=0）。  
> Policy = Qwen2.5-0.5B-Instruct + MAWPS full LoRA；reward=exact match（可验证、无学习 RM、无格式奖励）；自定义 cached loop 采样/评估（HF generate 在本模型上有 bug，见 `qwen_rl.md`）；toy/small pilot；不宣称 AGI。

## 0. 一句话

- **混合方差 prompt 挖掘**：在 train 最长 80 行中，每行采样 G=4（temp1.0, top_p .95）；选出 **0<correct<4** 的 prompt：
  - seed0: **5** mixed / 4 all-wrong / 71 all-right；
  - seed1: **8** mixed / 3 all-wrong / 69 all-right；
  - seed2: **6** mixed / 3 all-wrong / 71 all-right。
- 只用 mixed prompts 做 **GRPO 组相对**训练（20 步，bs=4 prompts×G6，lr 1e-5，length_norm）；3 seeds 都出现 **训练 reward 0.50–0.79 → 1.00**（3–15 步内饱和，小池过拟合）。
- **test 结果（3/3 seeds 一致超过 SFT）**：
  - 原 30 题：SFT greedy **25/30** → 3/3 RL **26/30**；pass@8 均值 **.889 → .944**；pass@1 均值 .725→.810；pass@4 均值 .861→.918。
  - **120 题随机 test 子集**（配对）：SFT **85/120 = 70.83%** → RL **91/120 (75.83%, +5.0pp, McNemar p=.031)** / **94/120 (78.33%, +7.5pp, p=.0039)** / **95/120 (79.17%, +8.3pp, p=.0064)**；3 seeds 均值 **77.78% (+6.94pp)**；配对 discordant：base-only 0/0/1 vs RL-only 6/9/11 → 几乎全是**严格修对、不退化**。
  - 剩余错误仍以**除法**为主（base 错 35 题中 23 题 gold 含 `/`；RL 各 seed 错 25–29 题中 13–18 题含 `/`）。
- **Reward hacking 检查**：exact match、无格式奖励；30/30 与 120/120 输出都含 `####`，保持 CoT 形式，无空输出/格式刷分；增益来自答对题而非格式。小样本不能证明抗攻击。
- 结论：**在 SFT 接近天花板（30 题 25/30）的 MAWPS 上，混合方差 prompt + 组相对 GRPO 仍能稳定把 greedy 提到 26/30，并在 120 题子集 +5.0~+8.3pp（3 seeds 均正）；#7 的“未超 SFT”缺陷已修复**。但训练池仅 5–8 题、reward 很快饱和、绝对增益仍小（120 题仍有 25–29 错，主要除法），不能过度外推。

## 1. 方法

- **为什么之前失败**：
  - #7 run1/run2：hard pool = 4 个全错 + 8 个对（12 行），global baseline + length norm；group mixed 0–.25，多数步 advantage≈0；训练 reward 升但 test greedy 25/30 不变（`qwen_rl.md`）。
  - 组相对 GRPO 在“全对/全错”组上 advantage=0 → 不学习。
- **#7b 修复**：
  1. **Mixed-variance mining**：候选 = train 最长 80 行（递归 `len(t_ids)` 降序；不用 test）；每行采 `mine_group=4` 个样本（temp 1.0, top_p .95, max_new 56，自定义 cached loop）；保留 `0 < sum(ok) < 4` 的 prompt 作为 `train_pool`（全部为 mixed；不使用 all-wrong/right）。
  2. **GRPO 组相对 advantage**：每步采 4 prompts × G=6；`adv=(r-mean_group)/(std_group+1e-6)`；loss = `-mean(adv * (logp_sum / n_tokens))`（length_norm）；AdamW lr=1e-5，clip 1.0；20 步；无 KL 参考模型、无 PPO clip、无 value model。
  3. **固定评测**：`eval_seed=0` 固定选择 30 题 test（与历史一致）；另取 120 题随机 test 子集（`LF.select_rows(..., n_rows=120, length_min=0, length_max=999, seed=0)`；同一子集用于 base 与三个 RL adapter）；greedy 用自定义 cached loop；配对 McNemar 精确检验。
  4. 训练 reward 与 mixed_groups 比例逐步记录；test 仅评估，不参与池选择/checkpoint 选择（固定 step 20 的最终模型；step10 也记录）。
- **3 seeds**：`--seed 0/1/2`；其余超参相同（`--lr 1e-5 --bs_prompts 4 --group 6 --steps 20 --temp 1.0 --top_p 0.95 --train_mode mixed_groups --mine_n 80 --mine_group 4 --adv_mode group --length_norm`）。

## 2. 训练与 30 题 test 结果

| seed | mixed 池（/80） | train reward（第1步→末） | greedy test（base→RL） | pass@1 base→RL | pass@4 base→RL | pass@8 base→RL |
|---:|---:|---|---:|---|---|---|
| 0 | 5 | .583 → 1.000（step3 起） | 25/30 → **26/30** | .742 → **.804** | .873 → **.900** | .900 → **.933** |
| 1 | 8 | .500 → 1.000（step15） | 25/30 → **26/30** | .708 → **.817** | .845 → **.935** | .867 → **.967** |
| 2 | 6 | .792 → 1.000（step5 起） | 25/30 → **26/30** | .725 → **.808** | .866 → **.919** | .900 → **.933** |
| mean | 6.3 | — | 25/30 → **26/30** | .725 → **.810** | .861 → **.918** | .889 → **.944** |

- 3/3 seeds greedy 25→26；step10 与 step20 都是 26/30（未退化）；pass@k 3 seeds 全部上升。
- 采样的 baseline pass@k 每次略有随机波动（seed 固定但采样不同）：pass@8 base 为 .900/.867/.900；RL 后 .933/.967/.933。
- 混合组比例：step1–4 约 .75–1.0；step5 起多为 0（reward 饱和）；训练池小（5–8 行）→ 迅速过拟合。
- test 30 题里零样本 0/8 的题：SFT 有 3 道（行 1=`295/3`、4=`713/29`、11=`552/7`）；RL seed0 降到 2 道（4,11；修好 1）；seed1 降到 1 道（11）；seed2 降到 2 道（4,11；由 `qwen_rl_g_s2.json` 的 `final.passk_per_row` 16×`oks` 全 0 核对，2026-12-22）。`295/3`（行 1）在 seed1/seed2 均被修好。 
- **Reward hacking**：final 30/30 有 `####`；无空/重复刷格式；训练 reward 到 1.0 对应确实答对 5–8 个训练题；test 增益非格式造成。

## 3. 120 题 test 子集（配对，同一 SFT base；更强统计）

| adapter | 正确/120 | acc | Δ vs base | base-only / RL-only | McNemar 精确 p | 输出含 #### |
|---|---:|---:|---:|---|---:|---:|
| SFT base | 85/120 | .7083 | — | — | — | 120/120 |
| RL seed0 | 91/120 | **.7583** | **+5.0pp** | 0 / 6 | **.03125** | 120/120 |
| RL seed1 | 94/120 | **.7833** | **+7.5pp** | 0 / 9 | **.00391** | 120/120 |
| RL seed2 | 95/120 | **.7917** | **+8.3pp** | 1 / 11 | **.00635** | 120/120 |
| RL 3-seed mean | 93.33/120 | **.7778** | **+6.94pp** | — | — | 120/120 |

- 配对分析：seed0/1 **零退化**（base-only=0），seed2 仅 1 题退化但新增 11 题；净增益 +6/+9/+10 题；McNemar 精确 p=.031/.0039/.0064，3 seeds 都显著（未做多重比较校正；作为 pilot 证据）。
- 错误构成：base 错 35 题（23 题 gold 含 `/`）；RL 各 seed 错 29/26/25（18/15/13 题含 `/`）→ 除法仍是主要残留错误，但数量下降。示例仍错：`75/8`、`295/3`、`143`、`308`、`3`（`42/14=9`）；修对的包含除法与普通题。
- `qwen_rl_eval_base.json` 的 120 子集 base acc 70.83% 低于全 520 test 的 report acc 80.77%（随机子集偏差/不同正确率分布；不能直接比较绝对值；配对 Δ 才是本实验的对照）。

## 4. 三问

1. **旋钮**：prompt 选择策略（**混合方差挖掘** vs 全错/随机）+ advantage 形式（**组相对 GRPO** vs global baseline）；训练步数/lr/采样温度；本轮只改 mining+group advantage，效果明显（从“不超 SFT”到 3/3 seeds 胜出）。
2. **真省算力？** 不涉及推理节省——RL 只是训练成本（每 seed 训练约 196–229s，另加 mining/baseline 评估约 2 分钟；推理与 SFT 完全相同）。没有“省算力”主张；变好的是**准确率**。
3. **下游信息**：MAWPS 答案正确率提高（30 题 25→26；120 题 70.8→75.8–79.2%），主要修除法错误；仍有 25–29/120 错。无格式退化/reward hacking 迹象。说明 RL 可改善可验证的最终答案，但**没证明过程 CoT 更忠实/更可读**（未做过程评估）。

## 5. 限制与下一步（#7c）

- **训练池极小**（5–8 prompts）；reward 在 3–15 步饱和；20 步；仅单 base checkpoint、单数据集 MAWPS；lr/KL/PPO clip/value model 均未调；无 KL → 可能漂移（本实验未见退化）。
- 测试：30 题太小；120 子集仍是 520 的一部分，未跑全 520 greedy / 未在 120 上做 pass@k；多种子 p 值未校正；评估使用同一 120 子集做 3 seeds（仅报告，不用于选 seed/模型）。
- Reward hacking：仅 exact match + 格式检查；没有对抗性提示/攻击测试；但无格式奖励减少了可被刷的表面。
- 下一步 #7c：扩大 mixed 池（如 mine_n 300–520 或对 train 分层采样，得到 30–60 个混合 prompt）；加 KL-to-SFT / PPO clip；3+ seeds；全 520 test + pass@k；SVAMP/multiarith 迁移；按题型（除法/多步）分析；过程 CoT 忠实度评估。
- 目前 #7 状态：**首轮完成（未超 SFT）→ #7b 修复（3/3 seeds 超 SFT；120 题 +5.0~+8.3pp）**；#7c 可继续放大/加固。

## 6. 文件

- 脚本：`arch_test/qwen_rl.py`（新增 `train_mode=mixed_groups`、`mine_group`、`eval_seed`）；`arch_test/qwen_rl_eval.py`（120 题子集 greedy 评估）
- 运行（30 题 + 120 题评估）：`qwen_rl_g.json/.log/.pt`（seed0）、`qwen_rl_g_s1.*`（seed1）、`qwen_rl_g_s2.*`（seed2）；`qwen_rl_eval_base.json/.log`、`qwen_rl_eval_g{0,1,2}.json/.log`
- 前序：`qwen_rl.md`（#7 首轮，含 HF generate bug 诊断）；`diag_rl.py/.log`
- 计划：`arch_test/VALIDATION_PLAN.md`

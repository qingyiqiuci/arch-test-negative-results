# 实验 #7：小规模推理 RL（Qwen2.5-0.5B + MAWPS，可验证奖励）—— **弱结果：未超过 SFT**

> 2026-12-21。Policy = Qwen2.5-0.5B-Instruct + MAWPS full LoRA（SFT checkpoint；token CoT）；30 题 test 与 #3 相同；train 1074 rows。  
> RL 算法：组相对/全局基线 REINFORCE（GRPO 风格，on-policy，无 PPO clipping、无 KL 参考模型）；reward = **exact-match**（可验证，无学习奖励模型、无格式奖励）。  
> 性质：小规模 pilot，单 seed、30 test、20–40 步；**不是 RL 有效性的强证据**；不宣称 AGI。

## 0. 一句话

- **SFT baseline（重评）**：greedy **25/30 = 83.3%**；采样 temp1.0/top_p.95：pass@1 .738、pass@8 **.867**。
- **RL 两个 run**（hard-prompt pool 12 行，global baseline + length norm，lr 1e-5 / 1.5e-5，20/40 步，bs=4 prompts×G=6/8，temp 1.0）：
  - **greedy 始终 25/30**（step10/20/40 均不变）；
  - 采样 **pass@8 .867 → .900**（两 run 都到 .900）；pass@4 .845→.880–.891；pass@1 .738→.742–.758；**小幅、处于 30 题噪声范围内**；
  - 训练池 reward 从 ~0.50 升到 ~0.92–1.00（12 行过拟合），但 **test greedy 无提升**。
- **结论：本轮 RL 管线能跑、奖励可验证、无 reward hacking 迹象，但没有超过 SFT**；主要问题是 SFT 已在 25/30、剩余错误集中在少数除法题，且 binary reward 使组内多为全对/全错 → 梯度稀疏；hard 池仅 12 行，过拟合。
- **重要实现 bug（已修）**：HF `m.generate` 在该 LoRA-wrapped 模型上 greedy 只给 **16/30**，而训练/既有 token CoT 用的 **自定义 cached loop** 是 **25/30**（见 §2）。RL 的采样与评估全部改用自定义 loop；不使用 `m.generate`。

## 1. 方法

- 数据/任务：`data/real/calc_mawps.json`；train `build_train_rows` 1074 行；test 30 题（与 `qwen_latent_proj` 相同选择，seed 0，长度 10–40）。
- 策略：`L.load_model(..., lora=True, adapter_path="ckpt_QM8_MAWPS_full_s0/adapter.pt")`；只训练 336 个 LoRA 张量（17.60M 参数），base/head 冻结。
- 采样：自定义 KV-cache 循环（prompt 前向；每步对 `logits/temperature` + top-p 采样，喂 `embed_tokens[next]`；EOS 停；max_new 56）；**同 prompt 重复 group 次，不使用 HF generate**。
- Reward：`1` if `L.is_correct(text, gold)` else `0`（exact-match；无格式/长度/学习奖励）。解码后检查 `####`/答案解析。
- 训练：每步从 pool 采 4 prompts × G=6/8；组内/全局标准化 advantage；loss = `-mean(adv * mean_logp_per_token)`（length_norm；或 sum 版本）；AdamW，lr 1e-5 / 1.5e-5，clip 1.0；20 / 40 步；无 KL、无 PPO clip、无 value model。
- **Hard-prompt pool**：取 train 中最长 100 行，SFT greedy 错 4 行（gold `1.37, 35.52, 0.33335, 65_057`）；mixed pool = 4 错 + 8 随机对 = **12 行**（checkpoint 选择完全不用 test）。
- 评估：test greedy（自定义 loop，max_new 56）；pass@k（temp 1.0, top_p .95, k=1/2/4/8，每行 8 样本，unbiased 估计）。

## 2. 发现的实现 bug（关键）

| 采样实现 | test greedy |
|---|---:|
| 自定义 cached loop（喂 `embed_tokens[next]`，与训练/既有 token baseline 一致） | **25/30** |
| HF `m.generate`（同模型同 prompt，greedy） | **16/30**（no-pad 与 left-pad 都 16/30） |

- 诊断脚本 `arch_test/diag_rl.py` + `diag_rl.log`：同一行 prompt 的自定义输出与 `m.generate` 输出前几行相同，但总体正确率差 9 题（如 `713/29` 等）；说明 HF generate 的 cache/position/调用路径与该 LoRA-wrapped 模型不兼容（不是 prompt 或解码问题）。
- 修复：`qwen_rl.py` 的 `_sample_one_group`/`sample_generations`/`logprob_sums` 全部用**自定义 cached loop / 无 padding 逐序列前向**；修复后 baseline greedy=25/30，与历史 token CoT 25/30 一致。此前用 HF generate 的 smoke 结果（17/30 等）作废。

## 3. 结果

### 3.1 SFT baseline（30 test）

- greedy **25/30 (.8333)**。
- 采样（8/行，temp 1.0, top_p .95）：pass@1 **.738**、pass@2 .810、pass@4 .845、pass@8 **.867**。
- 错题：greedy 错 5 题（含 `295/3`、`713/29`、`552/7` 等除法/长行）；8 样本下始终 0/8 的 3 行是 **1, 4, 11**（`295/3`, `713/29`, `552/7`）。

### 3.2 RL runs

| run | 设置 | 训练池 | train reward | greedy test | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SFT | — | — | — | **25/30** | .738 | .810 | .845 | **.867** |
| run1 | 20 步, G6, lr1e-5, global baseline + length_norm | 12 (4 错+8 对) | .50 → .92 | **25/30** (@10, @20) | .758 | .843 | .891 | **.900** |
| run2 | 40 步, G8, lr1.5e-5, 同 | 12 | .50 → 1.00 | **25/30** (@20, @40) | .742 | .823 | .880 | **.900** |

- **greedy 没有提升**（25/30 → 25/30）；pass@k 有小幅上升（pass@8 +3.3pp），但 test 仅 30 行，两 run 的 pass@8 都恰好 .900 → 更像“采样覆盖略好/噪声”，**不能当作显著 RL 增益**。
- 训练池 reward 上升（.50→.92–1.00），但 test 错误仍集中在同样的 3 道除法题（0/8）→ **RL 没有泛化到那些题**；训练池只 12 行、4 个错题与 test 错题不重叠。
- 组相对（GRPO 组内 baseline）尝试：因为每组 6 个样本常全对或全错（`mixed_groups` 0–.25 多数为 0），组内 advantage=0，loss≈0，不学习；改为 **global baseline** 后才产生有效梯度。这说明在 SFT 已高分的任务上，binary exact reward 的组内方差不足。
- **Reward hacking 检查**：exact-match、无格式奖励、无 learned RM；最终 30/30 test 输出都含 `####`；输出保持 CoT 形式（长度 19–49 tokens），无空输出/重复刷格式；未观察到 reward hacking。但这是小样本 pilot，不能证明抗攻击；稀疏 reward 也意味着模型没有足够信号去“hack”。 
- 保存：`qwen_rl.pt`（run1 LoRA）、`qwen_rl_s2.pt`（run2 LoRA）；JSON 中有每步 reward/loss/sample text 与 final per-row。

## 4. 三问

1. **旋钮**：RL 算法（组内 GRPO vs 全局 baseline）、采样 temperature/group、lr、训练池（hard-prompt mining / mixed）、KL/长度归一化；本实验只扫了少量。
2. **省算力？** 不涉及——RL 是训练成本，不是推理加速；本 pilot 训练 20/40 步约 196/368 秒（不含 baseline 评估）；推理与 SFT 相同。
3. **下游信息**：test greedy 未提升；pass@k 小幅↑但噪声级；错误模式不变（除法题）。**不能声称 RL 改善了推理**；只能说管线跑通、有可验证奖励、暴露了稀疏奖励/组内同质/hard 池过小三个缺陷。

## 5. 限制与下一步（#7b）

- 30 test、单 seed、小步数、12 行 hard 池；无 KL 参考、无 PPO clip、无 value model；无格式/过程 reward；无多 seed 误差条；只有 MAWPS 单数据集。
- **改进方向**：
  1. 更大 hard-prompt 池：采样挖掘 **组内有对有错** 的 prompts（0<reward<G）；用 GRPO 组内 advantage，而不是仅 4 个全错 prompt；或课程式逐步加难。
  2. 加 KL-to-SFT 或 PPO clip 防漂移；多 seed；更长训练。
  3. 用 **验证过的中间奖励**（如答案数值/格式）需谨慎防 hacking；或先用可验证的子目标（例如先修 1 步算术，再全链）。
  4. 先做 **RL from direct answer / weaker SFT** 留出更大提升空间；MAWPS 上 SFT 25/30 已接近天花板，RL 的 headroom 小。
  5. 更大 test（≥200）与多数据集，才能给 pass@k 的置信区间。
- 当前 #7 状态：**首轮完成（管线可复现、有负结果）；未过“超过 SFT”判据** → 记录为缺陷，下轮可做 #7b；#3 Qwen、#4 adapter、#5 FLOPs、#6 JEPA 也各留回访项。

## 6. 文件

- 脚本：`arch_test/qwen_rl.py`（RL）、`arch_test/diag_rl.py`（HF generate vs 自定义 loop 诊断）
- 运行 1：`qwen_rl.json`、`qwen_rl.log`、`qwen_rl.pt`
- 运行 2：`qwen_rl_s2.json`、`qwen_rl_s2.log`、`qwen_rl_s2.pt`
- smoke（旧 HF generate，作废）：`qwen_rl_smoke.*`
- 诊断：`diag_rl.log`
- 计划：`arch_test/VALIDATION_PLAN.md`

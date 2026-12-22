# 实验 #3（Qwen 训练版第二步）：DAgger / on-policy 投影微调（未改善）

> 2026-12-21。Qwen2.5-0.5B + MAWPS full LoRA（冻结）；只训练投影 P（LayerNorm+MLP512，~0.92M）；30 test 题同前。  
> 前置：`qwen_latent_proj.md`（一步 teacher 蒸馏 P：递归 **17/30**，token 25/30，raw 0/30）。  
> 性质：只做 P 的 on-policy MSE 微调（**不穿过 Qwen 反传**）；不是端到端 BPTT；不宣称 AGI。

## 0. 一句话

针对一步蒸馏的 exposure bias，收集 P **自己 rollout** 的隐状态（不喂 teacher token embedding），用 gold 下一 token 的 embedding 做 DAgger 回归（每轮 400 个 train rows、6945 对；与 teacher pairs 50/50 混合，800 步只训 P）。结果：
- **round0 (一步 P)**：17/30（56.7%）；teacher-val cos .9888 / MSE 6.58e-6。
- **round1**：**17/30**（不变）；val cos **.99595**、MSE 2.40e-6（嵌入回归明显更好）。
- **round2**：**16/30**（−1）；val cos **.99715**、MSE 1.69e-6（更好）。
- → **继续把 `P(h)` 拟合到 gold embedding 不再提升答案正确率**；17/30 的瓶颈不是“P 的嵌入重建误差”，而是**token 级决策/算术误差**（MSE 目标与 next-token CE 不一致；或冻结 Qwen 在隐前缀下本身就有偏移）。下一步需 **token-level 截断 BPTT**（CE 穿过 Qwen）或同时适配 Qwen 层。

## 1. 方法

- 数据：train 1074 条；选 400 条 target 长度 10–28 的 rows（长度分位 16/18/20）用于 on-policy rollout；30 test 不变。
- 一步 teacher pairs：1074 行 → 19340 对；按行 90/10（17438/1992）；与 `qwen_latent_proj.py` 相同。
- 每轮 on-policy 收集（no_grad）：
  - 对每个 row：prompt 前向得 `h_0`；对 j=0..Lt-2：记录 `(h_j, embed(t_j))`（gold 下一 token 的 embedding）；下一步输入 `P(h_j)`（**不喂 gold token**）→ 新 `h_{j+1}`；继续。  
  - 每轮 400 rows → 6945 对（写两个 round 均同数量；rollout 用当前 P）。
- 训练：只更新 P；每步 0.5×MSE(teacher pairs) + 0.5×MSE(on-policy pairs)；bs=1024（各 512），800 步，lr 5e-4 cosine，AdamW wd=1e-4；每轮 ~1.7s（GPU）。每轮后评估 30 test。
- 评估：与 `qwen_latent_proj.py::run_proj` 完全一致（递归 P，max_new=56，greedy，EOS 停）；`ok` 用 `extract_answer/is_correct`；teacher-val 指标：在 held-out train rows 的 teacher hidden 上 `P(H)` vs `T`。

## 2. 结果

| 轮次 | 额外训练 | test 正确 | teacher-val MSE | teacher-val cos |
|---|---|---:|---:|---:|
| round0（一步 P） | — | **17/30** | 6.58e-6 | .9888 |
| round1 | DAgger 6945 对 + mix 800 步 | **17/30** | 2.40e-6 | .99595 |
| round2 | 同上（用 round1 的 P 重新 rollout） | **16/30** | 1.69e-6 | .99715 |

- 每轮 on-policy pairs：6945；round0 baseline 现场复评也 = 17/30（与 `qwen_latent_proj.json` 一致）。
- **teacher/on-policy embedding 回归单调变好**（MSE 6.6e-6→2.4e-6→1.7e-6；cos .989→.996→.997），但 **test 答案不升反降**（17→17→16）。
- 30 题里具体变化：round1 与 round0 的正确集合可能略有不同但总数同为 17；round2 掉 1。未逐题对齐（可在 JSON 里查）；`best_correct=17`，`qwen_latent_dagger.pt` 保存的是 round1 P（val cos .99595）。 
- 说明：`P` 的拟合精度已不是瓶颈；即便 P 在自己 roll-out 的 hidden 上也能以 cos .997 重建 gold token embedding，生成时仍出现 `69/4=64.5` 这类算术错误。要改变这些决策，需要把 **next-token CE 的梯度穿过 Qwen**（或改 Qwen adapter），而不是只回归 embedding。 

## 3. 三问

1. **旋钮**：P 的训练分布/目标——从 teacher-forced 隐状态 MSE → on-policy 隐状态 MSE（DAgger），仍只训练 P；Qwen/LoRA 冻结。
2. **省算力？** 不涉及省算力（P 很小；训练 P 很便宜，rollout 收集约 5 分钟/轮）；推理与 raw/latent 相同。当前精度未改善。
3. **下游信息？** teacher/on-policy embedding 信息保持更好（cos .997），但**下游 token 决策未保住**（算术错误仍在）→ 信息在 embedding 级保留不等于任务级正确；需要 token-level 损失/适配。

## 4. 限制与下一步

- 只 2 轮 DAgger、400 行/轮、单 seed、30 test、只 P 微调；lr/混合比/正则未扫；on-policy rollout 用当前 P 但在 prompt+latent 上只走 gold 长度（没做 early stop）。
- 未测 **token-level 截断 BPTT**：以 gold prompt/prefix 为上下文，unroll S=4–6 步隐反馈，用 CE(next token) 反传 P（可同时 LoRA）；这是当前最直接的下一步。
- 未测同时训练 Qwen LoRA / 更多参数；未测不同 P 结构/初始化（如 mean-embed 初始化/identity residual）；未测 RL/可验证奖励。
- 30 题小样本；MAWPS 单数据集；单投影 seed；不要在 Qwen 上直接套用 tiny 100% 的结论。

## 5. 文件

- 脚本：`arch_test/qwen_latent_dagger.py`
- 结果：`arch_test/qwen_latent_dagger.json`（round0/1/2、val、per_row）、`arch_test/qwen_latent_dagger.pt`（round1 P）、`arch_test/qwen_latent_dagger.log`
- 前序：`arch_test/qwen_latent_proj.md` / `.json` / `.pt`、`arch_test/latent_feedback.md`
- 计划：`arch_test/VALIDATION_PLAN.md`

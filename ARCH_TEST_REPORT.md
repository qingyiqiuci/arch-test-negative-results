# 构想验证 #1：Loop 周期性与 CoT 隐向量直接反馈

> **2026-12-23（Round 25）更新**：本文件是 #1 的早期主报告（历史）；**最新结论以 [`FINAL_VERDICT.md`](FINAL_VERDICT.md) §8、[`NEGATIVE_RESULT_RECORD.md`](NEGATIVE_RESULT_RECORD.md) §0.2、[`ROUND25_REPORT.md`](ROUND25_REPORT.md) 为准**。原模型回查：原 L 系列权重缺失；原日志最终最佳 R4（非 2–3），R6 短训凹陷是 seed0 离群、9000 步 R6≈R4；**低显存等效 replica（R1–R8,R10，seed0）R4–R10 平台 1.5109–1.5146，无 2–3 峰/无 R>3 退化/无隐状态周期**（`legacy_loop_audit.md`、`legacy_loop_replica.md`）。

**日期**：2026-12-21（Asia/Shanghai）  
**环境**：RTX 5080 16GB，PyTorch 2.9.1+cu128；Qwen2.5-0.5B-Instruct + MAWPS full LoRA（`ckpt_QM8_MAWPS_full_s0`）；另有一个小型 looped MoE Transformer（d=192，1 个共享块，4 experts top-1）。  
**性质**：这是对用户提案的**受控 proxy 测试**，不是用户完整架构的训练结果，也不是 AGI 证据。所有脚本、JSON、日志在 `E:\file\ai\survive\arch_test\`。**最终验收与结论汇总见 [`FINAL_VERDICT.md`](FINAL_VERDICT.md)**（7 项验收表、外评修正、#8 等 FLOPs loop-vs-depth、明确阻塞与下一步）。  
**后续（2026-12-22 更新）**：完整 7 项验证计划与每轮状态见 [`VALIDATION_PLAN.md`](VALIDATION_PLAN.md)；实验 #2（Loop+MoE top-2 路由、强制沿用 loop-1 专家对照）见 [`loop_routing.md`](loop_routing.md)；#1b 重设计（无代数混淆 pointer-chasing：fixed-K phase-lock、random-K 无振荡 K≥6 饱和）见 [`loop_chase.md`](loop_chase.md)；实验 #3：变量追踪 [`latent_vs_cot.md`](latent_vs_cot.md)、长乘法 [`latent_vs_cot_mul.md`](latent_vs_cot_mul.md)、Qwen 投影 [`qwen_latent_proj.md`](qwen_latent_proj.md)/[`qwen_latent_dagger.md`](qwen_latent_dagger.md)/[`qwen_latent_bptt.md`](qwen_latent_bptt.md)/[`qwen_latent_hybrid.md`](qwen_latent_hybrid.md)（hybrid 读出 23–24/30；full-chain BPTT 15/30）；实验 #4 分叉出口见 [`fork_exits.md`](fork_exits.md)，#4b LoRA 适配层+行动保守门控见 [`fork_exits_act.md`](fork_exits_act.md)；实验 #5 早退出见 [`early_exit.md`](early_exit.md)，#5b active-only 实测见 [`early_exit_active.md`](early_exit_active.md)，#5c batched active-only 见 [`early_exit_batched.md`](early_exit_batched.md)；实验 #6 压缩比曲线见 [`compression.md`](compression.md)，#6b 感知器长训+JEPA 预训练见 [`jepa_compress.md`](jepa_compress.md)；实验 #7 小规模 RL 首轮见 [`qwen_rl.md`](qwen_rl.md)，#7b 混合方差挖掘+组相对 GRPO（3/3 seeds 超 SFT）见 [`qwen_rl_b.md`](qwen_rl_b.md)。**7 项首轮 + 回访：#1b 重设计完成、#4b LoRA≈full（省参数不省 FLOPs）、#5b/#5c FLOPs −32~−39% 但 wall-clock 未省、#6b perceiver 长训 .861 / JEPA 预训练未超多训、#7b 120 题 +5.0~+8.3pp；#3 Qwen 纯隐反馈阻塞（17/30；hybrid 23–24/30；full-chain BPTT 15/30），Goal 保持 active。**

**外评修正（2026-12-22 19:30 更新）**：
- **#3c 对照**：120 题上 token 85/120、proj 67、blend .25 82、blend .5 83、resid .25 = **85=token**；30 题 controls：wrong-token .25=10、.5=0；zero-P .25=0、.5=20、**.75=25**；noise-P .25=0、.5=4。→ 不再称“P 保留大部分信息”：低锚点区 P 必要且正确 token 关键，但单靠放大 token embedding 也到 token 水平；hybrid 仍需 token 解码、不省算力，不是纯 latent 的胜利。
- **RL 泄漏**：train 1074 与 test30/test120 question 交集均 0；RL 训练池仅来自 train；#7b 是标准 LoRA GRPO，不是新架构证据。
- **外评优先对照 #8 等 FLOPs loop vs depth**（[`loop_vs_depth.md`](loop_vs_depth.md)）：D=6（71.89 MFLOPs/seq）与 D=8（95.85 MFLOPs/seq）两组，三者每 token 的 block 应用数完全相同。**D=6**：最终都 1.000；非饱和 curve step600 deep **.952±.048** vs loop_mid .825±.120 / loop_all .862±.140；达 ≥95% 步数 667/800/867（≈17.1/21.8(+27%)/24.5(+43%)s）；峰值显存 279.4/282.0/271.4MB（参数 50%/17% 但峰值不省）；interleaved infer .03209/.03492(+8.8%)/.03626(+13.0%) ms/seq。**D=8**（cycle(5,3)，3 seeds）：step300 deep **.717±.037** vs loop_mid .593±.126 / loop_all .483±.032；step450 .974/.978（loop_mid 追平）/.901；最终都 1.000；params 2.649M / 0.997M（37.6%）/ 0.336M（12.7%）；峰值显存 342.9/316.4(−7.7%)/308.3(−10.1%)MB；interleaved infer .04245/.04703(+10.8%)/.04745(+11.8%) ms/seq。→ **跨 D6/D8：loop 无准确率/速度优势；仅省静态参数（D8 略省峰值显存 8–10%）；推理 wall-clock 慢 9–13%，训练时间 +0.5~4%；早期 deep 更快（D8 loop_mid 450 步追平）**。variable-depth 与 p=12 未收敛；更大任务/compile 待测。
- 所有 toy 结论标为 **“机制可行（toy）”** 而非真实架构通过；JEPA 简化代理负结果不否定 JEPA 想法；#1 的周期未复现，原始模型的最优轮数/周期需在原模型查。

**Round 24 收口补测（2026-12-22 晚）**：[`FINAL_VERDICT.md`](FINAL_VERDICT.md) §7 与 [`NEGATIVE_RESULT_RECORD.md`](NEGATIVE_RESULT_RECORD.md) §0.1 为最新增补；新报告 [`fork_async.md`](fork_async.md)（#4d/#4c：CUDA streams 无收益；batch-3 向量化 LoRA 在 toy/单卡/B≤128 比原串行 full 快 10–23%，B512 反转；ECE/门控）、[`loop_vs_depth_more.md`](loop_vs_depth_more.md)（compile/推理显存、variable-depth bug 修复后 deep .996 vs loop_mid .963/loop_all .858）、[`loop_more.md`](loop_more.md)（fixed-K 3/9 phase-lock；learned step-emb 负；#2 干预）、[`jepa_v2.md`](jepa_v2.md)（perceiver2 c6 1.000/c9 .999；JEPA c6 ceiling；前端 FLOPs 降但 wall-clock 未普遍加速）、[`qwen_rl_c.md`](qwen_rl_c.md)（全 520 +3.59pp 均值；pass@8 提升；过程 strict support 未升）、[`qwen_latent_v2.md`](qwen_latent_v2.md)（集成/EMA/P_rev 均负）、[`early_exit_more.md`](early_exit_more.md)（止损复测仍无收益；31.6M 未收敛；Triton 失败）。此前“未测/未做”的准确边界以这些报告为准；本报告正文保留 2026-12-22 白天历史快照。

---

## 0. 结论摘要

### A. Loop 周期性（实验 #1）——随机圈数训练在 proxy 上通过：单调上升 → 平整，无周期

- 任务：迭代仿射映射 `x ← (a·x+b) mod 11`，固定需要 **n=6 步**；训练时每样本随机采样 **K∼U{6,…,10}**（充分圈数，隔离“额外圈数是否震荡”），3 seeds。
- **质量 vs 圈数（train 分布诊断，n=590）**：logit-lens top-1 准确率  
  **K=1: 18.9% → K=2: 66.4% → K=3: 96.3% → K=4: 99.94% → K=5…10: 100%**（3 seeds，sd≤4.3pp）。  
  → **单调上升后完全平整**；最佳圈 = **K=5**（首个 3/3 seed 都 100%；K=4 已 99.94%；逐 seed argmax = 5 / 4 / 4）。K≥5 后无任何下降或震荡（post-6 range = 0.0pp）。
- **周期长度：未检出**。  
  - 符号层：exact period-2 nonconstant = **0%**，period-3 = **0%**，last-4 alternating = **0%**；top-1 相邻切换率 11.1%，平均最长同符号 run = 8.8/10 步。  
  - 隐状态层：中心化 state cosine（lag 1…5）= **+0.850, +0.529, +0.106, −0.391, −0.850**（单调衰减；若是 period-2 应为 lag1≈−1、lag2≈+1，见阳性对照）。  
  - 相对步长 `‖h_{k+1}−h_k‖/‖h_k‖` = **0.864 → 0.593 → 0.409 → 0.292 → 0.220 → 0.173 → 0.143 → 0.121 → 0.106**（单调衰减）；相邻 cosine 0.815→0.998。  
  - FFT：10 圈曲线的能量主要在最低频趋势（step norm 的 f=1 占 57.7%；logit-lens entropy/top1p 的 f=1 占 46.8% / 46.6%）；**period-2 频 bin 仅占 5.8%（entropy） / 5.5%（top1p） / 9.3%（step norm）**，没有显著周期分量。  
  - 检测器阳性对照（`detector_sanity.py`）：合成 period-2 轨迹给出 centered sim lag1=−1.000、lag2=+1.000、exact period-2=86.7%；period-3 给出 lag3=+1.000、exact period-3=81.3%。说明若真有 +1/−1 周期，本检测器会报出来。
- **Fixed-K=6 对照**：K=1 20.5% → K=2 63.5% → K=3 96.6% → K=4…9 100% → K=10 99.94%；逐 seed 最佳都是 **K=4**，同样没有 phase-locking 或震荡。  
  另做 2 seeds 的 **learned per-loop step embedding** 对照：rand 与 fixed 都是 K=4 到 100% 后平稳，仍无周期。
- **MoE 路由**：路由确实在“抖”——route entropy 0.93→1.24 nats，相邻圈 expert 切换率 28.8%→43.3%，全 10 圈恒定同一 expert 的样本只有 15.3%，exact route period-2 仅 0.0%。但与此同时 **输出已 100% 稳定、状态已收敛**。  
  → 在本 proxy 中，“路由抖动”是存在的，但它**没有造成输出震荡**；不能把输出周期性归因于路由抖动。
- **判断**：在这个共享权重、状态收敛的 loop 里，质量单调/平稳，**没有符号震荡，没有训练圈数 phase-locking**；路由抖动与输出解耦。若你的真实模型仍出现周期，更可能来自**不收敛的状态/KV 增长、每圈改变的有效计算（门控/自适应停机/位置编码）、或任务本身的周期结构**，而不是“loop 权重本身必然振荡”。（限制见 §1.5：本 toy 是记忆/convergent 的，held-out 泛化≈chance；且未使用难例/多难度。）

### B. CoT 隐向量直接反馈——零训练直接喂回：胡话 + 退化成单 token 复读；norm 匹配也救不回

- 设置：30 道 MAWPS test 题；Qwen2.5-0.5B + MAWPS full adapter；自定义 KV-cache 逐步 greedy 解码（max_new=56）。基线 token 反馈 **25/30 正确（83.3%）**、20/30 行有可解析算术等式，与完整 520 题报告的 80.77% 一致（sanity 通过）。
- **raw hidden 反馈**（把每步送入 lm_head 的最终输出向量 h 直接当下一步的 input embedding，不经过 token 查表）：
  - **0/30 正确；0/30 可解析算术行；0/30 出现 `####`；6/30 行出现 `=`**（都是坏行）。
  - **85.7% 相邻 token 立刻重复**；最长同 token run 平均 **26.7**（单行最长 42/56）；后 10 步平均只有 **1.07 个不同 token**，后 10 步 top token 占比 **97.7%**；**28/30 行后 10 步 ≥80% 是同一个 token**。
  - 输出多为乱码/多语言碎片后复读：`＼`（34.3%）、`≒`、` suç`、`möglich`、` Switch`、` ch`；非 ASCII token 占 60.3%。
  - 模型并不“自信地只出一个字”：top1 概率均值只有 **0.244**（基线 0.979），entropy **4.39 nats**（基线 0.061）。即：高熵胡话，然后掉进单 token 复读吸引子。
- **raw pre-norm residual 反馈**（最后一层输入给 final RMSNorm 之前的 h）：更糟——**0/30**、0 parse、最长 run 56（整行）、其中 **2/30 行整行只有 1 个不同字符**、top token ` ch` 48.5%。
- **norm 匹配**（把 h 缩放到 CoT 生成的 token embedding 平均 L2=0.522；alpha=0.25/0.5/1/2× 及 pre-norm/vocab-mean 目标）：**全部 0/30、0/30 可解析**；只是在 `\n`（50–65%）或空格（35–57%）上复读。**缩放不能救回。**
- **soft embedding 对照**（`softmax(logits) @ embed.weight`，full 或 top-64，仍在 embedding 流形上）：**25/30**，top1p .974、entropy .073、20 行可解析，几乎等同标准 token 反馈。
- **为什么**：raw post-norm h 的 L2 均值 **403.1**（反馈步 405.7），而基线 CoT token embedding L2 均值 **0.522** → **约 771×**；全部反馈步都落在基线 token embedding 范数范围之外。并且方向也 off-manifold：raw h 与它自己 argmax token embedding 的平均 cosine 仅 **0.093**（token 反馈里对应 cosine 0.267）。所以既不是“只差一个 scale”，也不是“连续向量本身会坏”（soft embed 是好的）。
- **回答用户的问题**：  
  1. 是否说胡话？**是**，raw h 第一步之后就开始乱码/碎片，然后重复。  
  2. 是否输出单一字符？**不是整段只一个字符**（raw post-norm 下 0/30 行整段 single-char；raw pre-norm 2/30 行是），但**几乎每行都塌缩到单 token 复读**（28/30 行尾部 ≥80% 同一 token；平均最长 run 26.7）。  
  3. 直接喂回可行吗？**零训练不可行**；norm 匹配不够。需要**训练过的投影/归一化/反馈路径**（正是提案里“把 CoT 蒸馏进 latent feedback”的训练项）；本次只测了零训练的 naive 直接反馈。  
- **成本视角**：若 CoT 阶段真的完全不经过词表，可以省掉每步的 lm_head：0.272 GFLOPs / token，占 full 24 层每 token 前向约 **27.6%**（(0.272)/(0.716+0.272)）；但 naive 隐反馈 0/30，且我们的观测解码仍调用了 lm_head，若部署时也要日志/说法仍需部分开销。这是“省算力 vs 把成本转移到训练/稳定性”的典型 trade-off；没有免费的午餐。

---

## 1. 实验 #1：Loop 周期性细节

### 1.1 设计（为什么用这个 proxy）

- 任务：`x0, a, b, n, SEP` → `f^n(x0)`，`f(x)=(a·x+b) mod 11`，n=6；答案 0..10，必须迭代 6 步。
- 模型：token embedding + 位置 embedding → **1 个共享 Transformer block 循环 K 次**（4 头 causal attention + 4-expert top-1 MoE，d=192，d_ff=256）→ final RMSNorm + linear head 预测最终值。无 per-loop step embedding（主实验）；另做 learned step embedding 对照。参数约 0.5M。
- 训练：每步每样本采样 K∼U{6..10}（全部 ≥ n，所以目标可达；固定难度，只随机圈数）；loss 只加在**该样本采样的 K** 对应的 logit-lens 输出上；辅助 load-balance loss 0.02；1800 步，bs=128，lr 1.5e-3 cosine，AdamW。3 seeds。
- 固定对照：K 固定为 6 训练，其余相同。
- 评估：train 分布 590 题（模型拟合了该分布；held-out 400 题仅作泛化诊断，见 1.5）；每个样本跑满 Kmax=10 圈，每圈把 SEP 位置的残差流 `h_k` 经 final norm + head 读出（logit lens），记录 top-1/准确率/NLL/entropy/top1p；记录 hidden step、lag 相似度、MoE route。

### 1.2 质量随圈数：单调 → 平稳（通过）

random-K 训练，train 分布（n=590，3 seeds，均值±sd）：

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | .189±.009 | .664±.042 | .963±.011 | .9994±.0010 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| NLL | 4.475 | 1.269 | .121 | .003 | .000 | .000 | .000 | .000 | .000 | .000 |
| top1p | .718 | .834 | .958 | .998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| entropy | .780 | .455 | .121 | .010 | .001 | .000 | .000 | .000 | .000 | .000 |

- **最佳圈 K=5**（首次 3 seeds 都是 100%）；K=4 已 99.94%；逐 seed argmax=5/4/4。**K≥5 平整**：post-6 range 0.0pp，K=5→10 差 0.0pp。
- 通过标准（质量单调或平稳、不震荡）：**在这个 proxy 上通过**。

Fixed-K=6 对照（train，3 seeds）：

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | .205 | .635 | .966 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | .9994 |

逐 seed 最佳 K=4/4/4；**没有 phase-locking**，额外圈数没有退化。learned step-embedding（2 seeds）同样 rand/fixed 都在 K=4 到 100% 后平稳。

### 1.3 周期/震荡诊断

- **符号层**（每个样本 10 圈的 top-1 输出序列）：
  - `exact_period_2_nonconstant` = 0.0%；`exact_period_3` = 0.0%；`last4_alternating` = 0.0%。
  - 相邻圈 top-1 切换率仅 **11.1%**；每条样本平均不同 top-1 符号数 **1.99**；最长同符号 run 8.8/10。
  - 也就是说：前 4 圈上升期之后，最后 6 圈输出符号几乎完全冻结。
- **隐状态层**（SEP 位置残差流 `h_k`，K=10；3 seeds 均值）：

| lag τ | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| state cosine `cos(h_k,h_{k+τ})` | .964 | .907 | .847 | .782 | .709 |
| **centered cosine**（去每样本均值） | **.850** | **.529** | **.106** | **−.391** | **−.850** |
| delta-direction cosine `cos(Δ_k,Δ_{k+τ})` | .884 | .827 | .746 | .660 | .570 |

  - centered cosine 单调衰减，**没有 lag 处回升到 +1**：这是“收敛到不动点”的几何，不是周期轨道。阳性对照中 period-2 的 centered cosine 是 lag1=−1.000、lag2=+1.000；period-3 是 lag3=+1.000（`detector_sanity.json`）。
  - 相对步长 `‖Δ_k‖/‖h_k‖` 0.864→0.106 单调下降；绝对步长 20.8→13.1（幅度仍大，但方向变化越来越小）；相邻 cosine .815→.998。
- **标量曲线 FFT**（10 圈均值曲线，去均值）：step norm 的频域能量 57.7% 在最低频（trend），**period-2 bin 9.3%**；entropy/top1p 的 trend 46.6–48.6%，**period-2 bin 5.5–6.2%**。没有显著振荡频率。ACF（lag1…5）例如 entropy：0.486, 0.068, −0.077, −0.116, −0.145（单调衰减）。
- **Positive control**：合成轨迹（`detector_sanity.py`/`.json`）——convergent 给 centered cosine .775,.498,.143,−.002,−.202；period-2 给 −1.000,+1.000,−1.000,+1.000,−1.000；period-3 给 −.495,−.513,+1.000,−.495,−.524。detector 对 2/3 周期是灵敏的，故“未检出”不是检测器失灵。

### 1.4 路由抖动：存在，但与输出解耦

random-K / train（3 seeds 均值）：

| 圈 k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| route entropy (nats) | .93 | .78 | .84 | .96 | 1.05 | 1.12 | 1.17 | 1.20 | 1.22 | 1.24 |
| 相邻圈 expert 切换率 | .29 | .22 | .22 | .26 | .28 | .33 | .37 | .39 | .43 | — |

- 4 experts 使用率整体均衡（约 24/23/29/24%）。
- 全 10 圈恒定同一 expert 的样本仅 **15.3%**；exact route period-2 **0.0%**；route entropy 随圈数**上升**；但 top-1 输出早已冻结（top-1 切换率 11.1%）、hidden 已收敛。
- → 这是“**输出收敛 + 路由持续抖动**”的分离；路由抖动本身没有造成输出周期。若在真实模型里观测到“路由翻转”与“质量周期性”同时出现，需要检查 hidden state 本身是否也周期，不要直接把相关性当原因。
- **补充：周期-2 任务的 1-seed pilot**（`neg5_runs.json`）：把任务换成 `f(x)=c−x (mod 11)`（天然 period 2），n=5，random-K（K∈{5..10}），101 个训练样本；train logit-lens 准确率 K=1 44.6% → K=2 91.1% → K=3 100%，并保持到 K=10，exact period-2 = 0%。也就是模型学会在目标上停住，而不是跟着任务的 2 周期继续翻转。该 pilot 的 held-out 20 题是 OOD 记忆失败（0/20），仅用于说明“随机 K 下没出现符号周期”。

### 1.5 限制（必须读）

- **这是记忆型 toy**：同一批 590 个训练分布样本上，模型在 K=4 就 100% 记住目标；held-out 400 个新样本上的准确率≈chance（random-K: 5.8→13.3%；fixed-K: 7.6→13.7%）。因此：
  - 结论只对“**拟合该分布的 loop 状态动力学**”有效，不能当作“学会了模 11 仿射迭代算法”的证据，更不能外推为真实 LLM/AGI 的 loop 行为。
  - 它仍能干净回答：**共享 loop block + random K 训练，在可达且可收敛的任务上，质量是否单调/平稳、是否出现周期**；答案是不出现。
- 只测了一个难度 n=6、K∈{6..10}、充分圈数；没有测 K<n（欠算力）、多难度统一模型、跨任务；没有 RL/语言生成。K∈{1..10} 的欠圈数 pilot 没有收敛（loss≈2.0），未作为主结果。
- 1 个 block、d=192、4 experts top-1；非用户完整架构；无 per-loop KV 增长、无自适应停机、无“每圈不同有效参数/门控”。
- 没有测下游任务信息保留；只测了输出准确率与状态几何。
- Fixed-K 对照在 K=4 就已收敛，所以它没有机会展示“继续迭代导致 overshoot”；这本身是结果（该 proxy 下固定圈数不导致振荡），但不能排除在**非收敛任务**上 fixed-K 会 phase-lock。用户如要直接检验，建议在实际 loop 上加 **learned step embedding / per-loop gating** 并比较 fixed-K vs random-K。

---

## 2. 实验 #2：CoT 隐向量直接反馈细节

### 2.1 设置

- 模型：Qwen2.5-0.5B-Instruct（bf16 base）+ MAWPS full LoRA adapter（`ckpt_QM8_MAWPS_full_s0/adapter.pt`，全部 24 层 LoRA r=32/α=64，336 tensors，原完整评估 520 题 80.77%）。
- 数据：从 520 道 MAWPS test 中选 30 道，目标链长度 10–40 tokens（固定 seed 0）；prompt=`Question: {question}\nAnswer:`；逐题 greedy，max_new=56，KV cache。
- 条件（全部在**同一 30 题、同一 from-scratch 步进循环**）：
  1. `token_feedback`：标准 argmax → embedding。
  2. `raw_postnorm_h`：每步把送进 lm_head 的最终 h（post final RMSNorm）直接作为下一步 input embedding。
  3. `raw_prenorm_h`：同上，但用 final RMSNorm 之前的残差 h。
  4. `normmatched_h_x{0.25,0.5,1,2}`：把 post-norm h 缩放到目标 token embedding 平均 L2（0.522）× α。
  5. `prenorm_matched_h_x1.0` / `vocabmean_matched_h_x1.0`：pre-norm h 匹配目标；post h 匹配 vocab 平均 L2（0.453）。
  6. `soft_embed_full` / `soft_embed_topk64`：`softmax(logits) @ embed.weight`（连续、仍在 embedding 流形上）。
- 评估：每步仍用 lm_head 解码（只为观测，隐反馈本身不把 token 喂回去）；统计输出 token / 字符 / 重复 / 熵 / top1p / 可解析算术行（`sentinel_probe.parse_lines`）/ `####` / 答案正确率。JSON：`latent_feedback.json`；日志：`latent_feedback_run.log`；详细中文版：`latent_feedback.md`。

### 2.2 结果总表（30 题；全部 greedy 56 步）

| 条件 | 正确 | top1p | 熵(nats) | 立即重复率 | 最长同 token run | 后10步 top token 占比 | 后10步 distinct | 非ASCII token | 含`=`行 | 可解析算术行 | 整行单字符行 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| token feedback | **25/30** | .979 | .061 | 2.4% | 4 | .220 | 7.10 | 0% | 30 | **20** | 0 |
| raw post-norm h | **0/30** | .244 | 4.387 | **85.7%** | **42** | **.977** | **1.07** | 60.3% | 6 | 0 | 0 |
| raw pre-norm h | **0/30** | .279 | 5.188 | **94.4%** | **56** | **.970** | **1.07** | 5.7% | 0 | 0 | **2** |
| norm-match ×0.25 | 0/30 | .329 | 4.804 | 86.5% | 48 | .863 | 1.70 | 2.1% | 25 | 0 | 0 |
| norm-match ×0.50 | 0/30 | .333 | 4.650 | 89.7% | 50 | .970 | 1.23 | 0.2% | 15 | 0 | 1 |
| norm-match ×1.00 | 0/30 | .366 | 4.280 | 88.1% | 49 | .923 | 1.37 | 0% | 6 | 0 | 0 |
| norm-match ×2.00 | 0/30 | .227 | 4.913 | 64.8% | 51 | .693 | 2.37 | 0.3% | 0 | 0 | 0 |
| pre-norm matched ×1 | 0/30 | .358 | 4.350 | 84.2% | 49 | .868 | 1.57 | 1.8% | 18 | 0 | 0 |
| vocab-mean matched ×1 | 0/30 | .346 | 4.402 | 89.0% | 49 | .970 | 1.20 | 0.1% | 6 | 0 | 0 |
| soft embed full | **25/30** | .974 | .073 | 2.5% | 4 | .223 | 7.13 | 0% | 30 | 20 | 0 |
| soft embed top-64 | **25/30** | .973 | .075 | 2.5% | 4 | .223 | 7.17 | 0% | 30 | 20 | 0 |

### 2.3 范数/方向：为什么直接喂会坏

| 条件 | 输入向量 L2 均值 | / 目标 embedding L2 (0.522) | 输入范数在基线 token 范数范围外 | post h 与自身 argmax token embed 的 cos |
|---|---:|---:|---:|---:|
| token feedback | 0.522 | 1.00× | 0% | .267 |
| raw post-norm h | 402.4 | **771×** | **100%** | **.093** |
| raw pre-norm h | 6841.0 | **13107×** | 100% | .129 |
| norm-match ×1.0 | 0.522 | 1.00× | 0% | .095 |
| soft embed full | 0.519 | .99× | 2.3% | .266 |

- 基线 CoT token embedding L2：均值 0.522，范围约 0.42–0.60；raw post h 的反馈步均值 405.7，范围 243–459，**100% 在基线 token 范围之外**。
- 即使范数匹配，输入方向与 token embedding 平均 cosine 仅 **.095**（近正交）；norm 匹配后模型把 `\n` 当成了“安全”输出（50–65%），仍然 0 可解析行。
- soft embedding 的范数/方向仍在 embedding 流形上（cos .266），所以能保持 25/30。

### 2.4 输出样例（raw post-norm h；完整见 `latent_feedback.json`）

- gold 235，token 反馈：` 78 + 157 = 235\n#### 235`（正确）。raw h：  
  `    Present,DB,DB,DB,DB,DB,DB,DB,DB,DB,DB＼＼＼…（连续 42 个 `＼`）`
- gold 295/3，token：` 295 / 3 = 91\n#### 91`（错但格式/算术）。raw h：  
  `  ",__=Value,DB,DB,…,möglichmöglich＼＼≒≒＼＼…`
- gold 352，token：` 22 * 16 = 352\n#### 352`（正确）。raw h：  
  `   Convert Payment Switch Switch Switch Switch Text Text … suç suç suç…（37 个 ` suç`）`
- 另：norm 匹配 ×1.0 的典型输出为 12 个空格 + 40 多个 `\n`；×2.0 为空格/短碎片。  
- 32 字符唯一性/单字符：raw post 整行 unique char 不是 1（0/30），但尾部 10 步单 token 占比 97.7%；raw pre 有 2/30 行整行只一个字符。

### 2.5 限制

- **零训练反馈路径**：adapter 训练时从未见过 h 当作 embedding；直接喂回是 OOD。结论只说明“naive 直接反馈不可用”，**不**否定“经过训练/投影的 latent feedback”。提案的训练计划（CoT → latent feedback 蒸馏、投影/归一化、读出头）正是缺失的部分；还需测 trained projector、feedback 稳定性、与读出头共享等。
- 30 题单数据集/单模型、greedy、max 56、只测 CoT 阶段；不是完整长链或 fork/async；raw h 的 off-manifold 结果依赖 Qwen 的 RMSNorm 尺度（其他模型范数可能不同，但方向 mismatch 大概率仍在）。
- 观测时仍调用了 lm_head；真正省掉词表投影的部署需另行验证。

---

## 3. 三个问题（按提案的评估口径）

| 实验 | 旋钮是什么 | 实际省算力，还是转移成本？ | 下游信息是否保留？ |
|---|---|---|---|
| Loop 周期（#1） | K 的采样分布 / 每圈状态动力学；随机 K vs 固定 K | 额外圈数在 K=4–5 后**没有质量收益**；random-K 不会让 K 更省，只是让质量可预测；本 toy 的 fixed-K 也没多花算力得到更好结果。 | 本 toy 仅测输出准确率与 hidden 几何；K≥5 后 top-1 稳定，训练分布内信息保留；held-out 泛化≈chance，不能当算法泛化。 |
| CoT 隐反馈（#2） | 反馈路径（token 查表 vs 直接 h）/ 投影与归一化 | 若真绕过词表，可省每 CoT token 的 lm_head ≈ **27.6% full forward FLOPs**（0.272/0.988 GFLOPs）；但 naive 隐反馈 0/30，成本转移到了**训练一个可用的 latent feedback 投影/稳定机制**；否则代价是质量。 | 零训练 raw h：可用 token 身份/算术信息基本丢失（0 可解析、尾部 97.7% 单 token）；soft embedding（on-manifold）保留（25/30）；训练过的投影未测。 |

---

## 4. 直接回答 / 建议

1. **Loop 周期性**：在这个受控 proxy 上，随机圈数训练让质量 **K=1→4 单调上升，K=5 起 100% 平稳**；**没有可检出的周期（2/3/4 周期均 0）**；最佳圈 **K=5**（K=4 已 99.94%）。固定 K=6 也平稳，未复现 training-loop phase-locking。**路由在抖（切换率升至 43%、每 10 圈仅 15% 样本路由恒定），但输出不抖**——路由抖动不是输出震荡的充分原因。  
   如果你在真实模型里看到周期：优先查 (i) hidden state / KV 是否真的周期（centered cosine lag1≈−1、lag2≈+1？）→ 符号/状态震荡；(ii) 是否只在训练过的 K 附近好 → 训练 phase-locking（尤其有 learned step embedding/per-loop gate 时）；(iii) 路由翻转是否与 hidden 周期同步，否则更像解耦噪声。建议把 **learned step embedding 的 fixed-K vs random-K** 作为你的下一个直接对照；本 proxy 只有 1 block + 平滑权重，未复现该现象。
2. **CoT 直接喂 h**：按字面“最后输出向量不经过词表直接喂回输入头”，**零训练会胡话并塌缩到单 token 复读**（raw post-norm：0/30 正确、0/30 可解析、28/30 尾部 ≥80% 同一 token、平均最长 run 26.7）。**单字符**：整行只一个字符仅在 raw pre-norm 2/30 出现；更准确说是“多 token 乱码 → 单 token 复读”。**norm 匹配不救**（全部 0/30）。因此这条路径必须**训练**（投影/归一化/反馈稳定 + 读出头），不能直接接；在训练前，先用 soft embedding（25/30，与 token 反馈持平）作为上界对照。

---

## 5. 文件索引

- Loop：
  - 脚本：`arch_test/loop_periodicity.py`，分析：`arch_test/analyze_loop.py`
  - 数据：`arch_test/loop_periodicity_runs.json`（6 个正式 runs：rand/fixed × 3 seeds，1800 步；train 诊断 + test），`arch_test/loop_periodicity.json`（含 eval_train 聚合），日志 `arch_test/loop_periodicity_final.log`
  - 额外对照：`arch_test/stepemb_n6_runs.json` / `stepemb_n6_summary.json`（2 seeds learned step-embedding）；`arch_test/neg5_runs.json`（1 seed 周期-2 任务 pilot：random-K 在 K=3 即 100%，无 period-2；见 §1.4 补充）
  - 检测器阳性对照：`arch_test/detector_sanity.py` / `detector_sanity.json`
- Latent feedback：
  - 主脚本/结果/表：`arch_test/latent_feedback.py`，`arch_test/latent_feedback.json`，`arch_test/latent_feedback_run.log`，`arch_test/latent_feedback.md`（子 agent 详细报告）；汇总表：`arch_test/latent_table.txt`
  - 快速 sanity：`arch_test/quick_test.json`（3 条件的 30 题重现）
- 先前的 MAWPS 基线：`reports/QM8_MAWPS_full_s0.json`（80.77%）；`reports/QM8_analysis.txt`。

> **一句话**：随机圈数在受控 toy 上确实把 loop 质量做成“单调→平整”；周期检测器没看到符号震荡，也看到路由抖动与输出解耦。而把最终 h 直接喂回输入、不训练，是即时的灾难（0/30、尾部单 token 复读），norm 匹配不救；必须训练 latent feedback 路径，才谈得上省掉词表投影的 27.6% FLOPs。

---

## 外评后更新（Round 22，2026-12-22 20:35）

- **Seed 审计**：见 [`SEED_AUDIT.md`](SEED_AUDIT.md)。准确说法是“7 项主实验多数 3 seeds”；**Qwen #3（P/DAgger/BPTT/hybrid）是 seed0 单 checkpoint**，#5b/#5c 2 seeds、#4 rank64/128 2 seeds、shared 1 seed、#7 首轮 1 seed。已补 **纯 P 3 seeds**：30 test 17/16/13（mean 15.33，val cos .9888/.9925/.9911），均未超过 17/30；120 test 见 `qwen_latent_proj_seeds_120.json`。
- **#5d（用户指定唯一优先）**：见 [`early_exit_d.md`](early_exit_d.md)。scaled early-exit LM（T=64,L=10,d=256,d_ff=1024, 7.94M params, 3 seeds）：full 1.000；proj@.5 .9996/.9998/1.000；evaluated 平均 1.46/1.00/1.00 层（of 10）；**FLOPs 1031.87→375.5/339.1 MFLOPs/seq（−64~−67%）**；但 wall-clock B1 3.034→10.903、B32 .119→.434、B64 .075→.234、B128 .053→.169 ms/seq（3 seeds 均值；speedup 0.27–0.32×）；active-v2 无提升；安装 `triton-windows` 后 `torch.compile` 可用（compiled_full B128 .042–.043，compiled_active .156–.162 ≈ eager），最优早退/最优 full speedup **0.26–0.34×**（慢 3–4×）。→ **跑前写定的止损线触发：停止早退出线**（不再投入 kernel 工程；除非从零写 fused/sparse Triton/CUDA kernel + CUDA graph，未做）。
- **最终结论文档** [`FINAL_VERDICT.md`](FINAL_VERDICT.md) 已同步 #5d 止损、seed 审计、纯 P 3-seed 结果与“#8 天花板”说明；hybrid 已按外评收掉。
- **Round 23 收尾**：67/67/67 审计见 [`ANOMALY_67_AUDIT.md`](ANOMALY_67_AUDIT.md)（权重哈希不同、逐题预测不同、正确集合不同 → 真实巧合；55.83% 可引用但须说明正确集合不同、67<68、远低 token 85/120）；最终负结果记录见 [`NEGATIVE_RESULT_RECORD.md`](NEGATIVE_RESULT_RECORD.md)。措辞收窄：#5d 只限本 PyTorch 实现 + 7.94M 规模、full=1.000/任务太简单不能外推真实 LLM；纯 latent 只写“当前训练方法下没超过 17/30”，不写“不可行”。

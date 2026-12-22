# 实验 #3（首轮 pilot）：训练过的隐状态回灌 vs token CoT —— 变量追踪

> 2026-12-21。RTX 5080 16GB。3 seeds × 2500 步，120k 训练程序 / 3000 测试程序。  
> **任务**：2 寄存器（A,B）mod 7；4 步赋值 `regs[dst]=(regs[src]+k) mod 7`；问最终某寄存器值。  
> **性质**：小模型合成任务；不是长乘法；不是 Qwen 规模；不宣称 AGI。零训练 Qwen 直接回灌的失败见 `ARCH_TEST_REPORT.md` / `latent_feedback.md`。

## 0. 一句话

在**参数量完全相同（288,007）**、同一 2 层 Transformer 主干、同一数据/预算下：  
- **token CoT**（输出可读中间值 `v1,v2,v3,v4,answer`，5 tokens）：**100.00%** 答案正确（3/3 seeds）。  
- **latent feedback 只用最终答案训练**（no distill）：**21.17±1.35%**，中间状态 logit-lens 14.48%≈chance（7 类 14.3%）——**学不会**。  
- **latent feedback + CoT 蒸馏**（每一步用 gold 中间值做辅助监督）：**99.96±0.05%**（per-seed 100 / 99.97 / 99.90），每步中间状态 logit-lens **100%**，答案 NLL 0.0010——**追平 token CoT**。  
→ **隐状态回灌不是天然可用；CoT→隐状态的逐步蒸馏是让它工作的关键**。在受控 toy 上，“回灌不输 CoT”成立，但**必须训练**。

## 1. 任务与模型

- 任务（register tracking mod 7）：  
  - prompt（16 tokens）：`[a0, b0, SEP, d1, s1, k1, d2, s2, k2, d3, s3, k3, d4, s4, k4, q]`；`d,s∈{A,B}`，`k∈0..6`；每个 op 执行 `regs[d] = (regs[s] + k) mod 7`；`q` 是查询寄存器。
  - readable CoT = `[v1, v2, v3, v4, answer]`，其中 `v_t` 是第 t 步更新后的 dst 值（5 个值 token）。
  - train 120,000 随机程序 / test 3,000（固定 seed 123 / 999；程序空间大，测试覆盖新组合）。
- 主干：2 层 causal Transformer，d=128，4 heads，d_ff=256，vocab=10（0..6 + A/B/SEP），输出头 7 类（值 0..6）；pos 长度 32；T=5。
- **Token CoT**：输入 `[prompt; v1..v4]`，next-token CE 监督 `[v1,v2,v3,v4,answer]`；测试时 greedy 生成 5 tokens，第 5 个为答案。链位置使用 `adapter(embed(token)) + step_emb[t]`（为了和 latent 的投影/步嵌入匹配参数量）。
- **Latent feedback**：先跑 prompt 得到 `h_0`；对 t=1..5：`x_t = proj(h_{t-1}) + pos(Lp+t-1) + step_emb[t]`，把 `x_t` 作为**向量**追加到序列（**不经过 token 查表/词表**；推理时也不经过输出头直到最后一步），得到 `h_t`；每一步 `head(ln_f(h_t))` 可读出 logit-lens 值。
  - 训练：`latent_final` 只在第 5 步对答案 y 做 CE；`latent_distill` 另在 t=1..4 用 gold `[v1..v4]` 做每一步 CE（蒸馏/CoT 监督）。蒸馏权重 1.0。
- **参数匹配**：两边都是 288,007 参数（token 的 chain adapter + step_emb 与 latent 的 proj + step_emb 同形；`params_match=True`）。没有共享/复制别的模型。
- 训练：2500 步，bs=256，lr 1.5e-3 cosine，AdamW，wd=0.01，warmup 100；3 seeds（0,1,2）。

## 2. 结果（test 3000，3 seeds）

| 条件 | 答案正确率 | 中间状态准确率（logit-lens） | 答案 NLL | 训练时间/seed | 参数 |
|---|---:|---:|---:|---:|---:|
| **Token CoT** | **100.00% ± 0** | chain 100% | — | 14.9 s | 288,007 |
| **Latent final-only** | **21.17% ± 1.35** | 14.48% ± 0.11（≈chance 14.3%） | 1.8045 | 56.0 s | 288,007 |
| **Latent + CoT distill** | **99.96% ± 0.05** | **100.00%**（每步都 1.000） | 0.0010 | 56.2 s | 288,007 |

- Latent distill per-seed 答案：1.000 / 0.99967 / 0.99900；token CoT 3/3 = 1.000。
- Latent distill 每步（t=1..5）状态准确率：每 seed 都 `[1.0, 1.0, 1.0, 1.0, 1.0]`（第 5 步为最终答案）。
- Final-only 的 state_step_acc 约 14.5%，即隐状态里没有可读的中间状态；即使答案 21% 也只略高于 chance（1/7）。**“只给最终答案、靠反传自己悟出隐式迭代”在本预算下失败**；蒸馏提供每步目标后才学起来。
- 训练时间：latent 56s vs token 15s（约 **3.8×**，因为 latent 需按时间步串行反传；token CoT 的 teacher forcing 可并行）。token 训练 15s 与 latent 56s 都是同 2500 步/bs256 的墙钟，不含额外的数据生成。

## 3. 算力：tiny 实际 vs Qwen 规模解析

**tiny 实际（本脚本推导，KV-cache 推理）**

| | token CoT | latent feedback | 比 |
|---|---:|---:|---:|
| FLOPs / 样本 | 10.63 M | 11.18 M | **1.052×（latent 更贵 +5.2%）** |

- 在 tiny 配置里，词表输出头只有 7 类（每步 ~1.8k FLOPs），而 `proj`（d×d）每步 ~32.8k FLOPs，且 latent 当前设计比 token 多一个串行步（token 由 prompt 直接给 v1，4 个链 token 给后续；latent 5 个反馈步）。所以 **toy 里 latent 并不省算力**；它只证明了“精度可以追平”。

**Qwen2.5-0.5B 规模的解析估计**（24 层，d=896，d_ff=4864，V=151936；per-token layer 29.81888 MFLOPs，lm_head 272.269312 MFLOPs；T=5 链 token；含 proj=1.606 MFLOPs/step；不是实测）

| prompt 长度 | token CoT GFLOPs | latent GFLOPs | latent/token | 省 |
|---|---:|---:|---:|---:|
| 16 | 1.964 | 0.906 | 0.462 | **53.8%** |
| 50 | 2.978 | 1.920 | 0.645 | **35.5%** |

- 省算力的来源：token CoT 每生成一个链 token 都要过一次 **lm_head（272M）**（5 个输出头）；latent 只需在最后做一次输出头（1 个），每步用 proj（1.6M）代替。**当 V 很大、链较短时，省幅显著**；长 prompt 摊薄后仍有 35%+。  
- 但这是**解析估计**，不是训练过的 Qwen latent 模型实测；且**训练成本是转移而非消失**：latent 串行 BPTT 约慢 3.8×；长链/多 seed 训练成本需要另算。  
- 另：latent 当前多走一个反馈步；若让 prompt 的最后隐状态直接读出 v1（token CoT 正是这样），latent 可少一步，tiny 下就会接近/低于 token（未实现，留作优化）。 

## 4. 三问（按提案口径）

1. **调的是哪个旋钮？** 反馈路径 + 监督：token 查表 vs 训练过的 `h→proj→input` 隐反馈；以及是否用 CoT 中间步骤蒸馏（final-only vs distill）。数据/主干/参数（288,007）/步数/bs 全相同。
2. **真省算力还是挪位置？**  
   - 精度：distill 版追平 token CoT（99.96 vs 100%）。  
   - 计算：tiny 实际 **不省**（+5.2%）；Qwen 规模解析显示推理 **省 35–54%**（V 大时跳过 4/5 次 lm_head）；训练**更贵**（3.8× 墙钟，串行 BPTT）。所以目前只能说“**有规模依赖的推理省算力潜力，成本部分转移到训练**”，不能说已全面 less compute。
3. **下游信息保住了吗？** 在本题：**保住了**——每步中间状态 logit-lens 100%（中间值可解码），答案 99.96%；但没测长链外推、不同任务、噪声 CoT、多寄存器/长乘法；最终答案只在 0..6，信息容量小。

## 5. 限制（诚实）

- 只做了**变量追踪**（2 寄存器、4 步、mod 7、加常数）；**长乘法尚未做**（下一轮）。任务空间/答案窄；120k 训练程序；没有长度外推、没有多任务、没有噪声。
- **T=5 链长**固定；latent 反馈步数固定 5；没测更长/更短链或自适应步数。
- **蒸馏用的是带 gold 中间值的 teacher forcing**：即“用可读 CoT 监督每一步的隐状态”。不是 self-generated CoT，不是 RL；若 CoT 有错/不完整，蒸馏质量未测（这是提案里“保留出声模式作为监督通道”的直接实现，但用了 gold chain）。
- final-only 失败是**在这个预算/配置**下（2500 步、bs256、d128、2 层）；更多步数/课程/辅助损失可能让它学会，未测。
- 参数量虽匹配（288,007），latent 多了 `proj`+`step_emb` 而 token 用同形 adapter；两者并非逐层权重共享；训练/推断的 FLOPs 以 matmul 近似，不含 attention 随长度增长、softmax、数据生成等。
- Qwen 侧只有零训练直接回灌（0/30）和解析 FLOPs；**训练过的 Qwen latent feedback 尚未做**。tiny 成功不等于 Qwen 上可直接成功。
- 结论只到“**该任务/小模型上，训练过的隐反馈可以追平 token CoT，蒸馏是关键**”，不是“隐反馈全面优于 CoT”。

## 6. 下一轮（#3 续 + #1b）

1. **长乘法**：2 位×1 位或 3 位×1 位，逐步进位链（token CoT 写中间乘积/进位；latent 用投影反馈 + 每步蒸馏）；同参数量/同预算，看是否复制“final-only 失败、distill 追平”的结论，以及链更长时误差累积/状态漂移。
2. **Qwen 训练版投影**：在 MAWPS 用 gold CoT 训练 `h→input` 投影（+LoRA/小 adapter，BPTT 截断），再测零训练前置的同一 30 题；对照 token CoT 与 soft embed。
3. **#1b**：把 #1 的 toy 换成非记忆化/非收敛或带 learned step-embedding 的固定 K 设置，确认是否可复现用户所说的周期；否则把“未复现”作为负结果定稿。
4. 之后 #4 分叉出口、#5 早退出、#6 压缩比、#7 RL。

## 7. 文件

- 脚本：`arch_test/latent_vs_cot.py`（任务/模型/训练/评估/FLOPs），`arch_test/analyze_latent_serial.py`
- 原始：`arch_test/tracking_seed0.json`, `tracking_seed1.json`, `tracking_seed2.json`；日志 `tracking_seed*.log`；pilot `tracking_pilot2.json` / `.log`
- 聚合：`arch_test/latent_vs_cot_tracking_summary.json`，`arch_test/tracking_summary.txt`
- 计划：`arch_test/VALIDATION_PLAN.md`；#1 报告 `loop_periodicity.md`；#2 报告 `loop_routing.md`；总报告 `ARCH_TEST_REPORT.md`

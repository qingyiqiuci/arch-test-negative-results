# 实验 #2：Loop + MoE 路由（top-2）诊断报告

> 2026-12-21。RTX 5080 16GB。3 seeds × 1500 步。  
> 性质：与实验 #1 同一 toy 任务/同一 loop 结构的受控 proxy；**不是用户完整架构**，不能外推为真实 LLM/AGI 证据。

## 0. 一句话

在 top-2 MoE（4 experts）looped Transformer 上：自然路由下准确率 **K=4 已达 99.9%、K=5–10 100%**；**强制 K≥2 沿用 loop-1 的专家集合**后，K≥4 只剩 **94.7%→94.2%**（比自然路由低 **4.8–5.8pp**，3/3 seeds 同向）。逐圈 top-2 专家 Jaccard 从 loop1→2 的 **0.748** 升到 ~**0.90–0.92**；**循环级**“相邻圈重合率 vs 准确率增益”相关为 **Pearson −0.913/−0.934/−0.917**（3 seeds；Spearman −0.842/−0.913/−0.772）：**低重合（路由变化大）的早期圈对应更大质量增益**。但**样本级** churn 与 gain 相关≈0（+.02~+.03），高低 churn 组 gain 0.830 vs 0.817——路由变化是**循环级/干预级必要**，不是逐样本预测器。  
→ **通过判据（路由变化与质量提升相关；强制沿用第一圈会掉质量）在本 proxy 成立**。

## 1. 设计

- 任务：与 #1 完全相同——`[x0,a,b,n,SEP]` → `f^n(x0) mod 11`，`f(x)=(a·x+b) mod 11`，**固定 n=6**，答案 0..10；train 590 / test 400（train 分布用于动力学诊断）。
- 模型：与 #1 相同 looped Transformer（1 个共享 block，d=192，4 heads，d_ff=256，Kmax=10），但 MoE 改为 **top-2**（4 experts；过 router 取概率最高 2 个 expert，权重在 2 个内归一化；load-balance aux 权重 0.02）。无 per-loop step embedding。
- 训练：每样本 K∼U{6..10}；loss 加在采样 K 那一圈的 logit-lens 输出；bs=128，lr 1.5e-3 cosine，1500 步，AdamW；seeds 0/1/2。
- 评估（同一 checkpoint，推理时两种模式）：
  1. **natural**：每圈按当前 hidden state 正常路由。
  2. **forced-loop1**：K=1 正常；**K≥2 的所有 token 全部沿用第 1 圈选出的同一 top-2 专家集合**（比“只第 2 圈沿用”更强的对照），routing 权重仍在当前 logits 上归一化；hidden state 继续演化。
- 指标：逐圈 logit-lens acc；SEP 与全 token 的相邻圈 top-2 Jaccard、loop1-vs-k Jaccard；expert 使用率；top-2 权重熵；循环级/样本级相关。

## 2. 质量：natural vs 强制沿用 loop-1 专家（train，3 seeds 均值）

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| natural | .175 | .606 | .941 | .999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| forced loop1 | .175 | .589 | .889 | .947 | .951 | .952 | .950 | .946 | .945 | .942 |
| natural−forced | .000 | **+.017** | **+.051** | **+.052** | +.049 | +.048 | +.050 | +.054 | +.055 | **+.058** |

- natural 逐 seed 最佳圈 = **4 / 5 / 4**；K=4 99.9%，K=5 起 3/3 100%。
- forced 3 seeds 在 K≥4 约 **94–95%**，且不随 K 继续上升（K=10 94.2%）；natural−forced 在 K≥3 的 3 个 seed 上全部为正（+5.1~+6.3pp）。  
  → **冻结 loop-1 的专家选择会稳定损失约 4–6pp**；路由的跨圈自适应是达到最后 ~5pp 的必要条件之一。
- forced 仍有 94%：说明即使专家集合固定，剩余 hidden state 演化/共享 attention 也能完成大部分计算；路由变化不是“全部能力”的来源。

## 3. 路由几何

### 3.1 相邻圈 top-2 专家重合率（Jaccard；3 seeds 均值±sd）

| 圈对 k→k+1 | 1→2 | 2→3 | 3→4 | 4→5 | 5→6 | 6→7 | 7→8 | 8→9 | 9→10 |
|---|---|---|---|---|---|---|---|---|---|
| SEP Jaccard | **.748±.024** | .828±.008 | .858±.009 | .882±.003 | .899±.030 | .902±.020 | .919±.008 | .909±.005 | .904±.015 |
| 全 token Jaccard | .736 | .820 | .855 | .878 | .894 | .899 | .904 | .888 | .881 |

- **loop1→loop2 变化最大（Jaccard .748，即 2 个专家平均换掉约 0.5 个）**；之后变稳，~.90–.92。
- loop1 vs loop k 的 Jaccard：**.748, .642, .570, .520, .491, .476, .457, .450, .443**（逐步远离 loop1，但相邻圈只小步调整）。
- 4 experts 总使用率均衡：**.497 / .499 / .506 / .497**（top-2 选择频率；每圈每个 expert 约 50% token 选中）；无路由塌缩。
- top-2 权重熵：**.403 → .586 nats**（最大 ln2=.693），后期权重更平；早期更“尖”。

### 3.2 路由变化与质量提升相关

**循环级**（9 个 transition 的 Jaccard vs Δacc）：

| seed | Pearson | Spearman |
|---|---|---|
| 0 | **−0.913** | −0.842 |
| 1 | **−0.934** | −0.913 |
| 2 | **−0.917** | −0.772 |

- 负相关含义：**重合率越低（路由变化越大），该圈质量增益越大**。增益集中在 K=1→4 的 early cycles；K≥4 后 Δacc≈0 且 Jaccard 高（.88–.92）。
- 例（seed0）：overlaps [.753,.834,.847,.885,.918,.923,.929,.915,.895]，gains [.432,.319,.054,0,0,…]。

**样本级**（每样本 churn = 1−相邻 Jaccard 均值；gain = acc(K=4)−acc(K=1)）：

- Pearson = **+.032 / +.027 / +.021**；Spearman = +.033 / +.013 / +.008：**≈ 0，不预测哪个样本涨分**。
- churn 高低分组 gain：高 churn .830 vs 低 churn .817（几乎无差，3 seeds 均值）。
- → 路由变化是**循环阶段层面的需求**（所有样本在早期都需要探索路由；冻结就整体掉 5pp），不是“churn 越大样本越好”的逐样本规律。

## 4. 判断：回答 #2 的通过判据

- **“路由变化与质量提升相关”**：**成立（循环级 + 干预）**。早期低重合/大变化对应大增益；把路由冻在 loop1 会掉 ~5pp。
- **“强制第二圈沿用第一圈专家做对照”**：本实验强制**所有 K≥2 圈**都沿用 loop1（更强）；K≥4 质量从 99.9–100% 降到 94.7%，K=10 从 100% 降到 94.2%。  
  单看 K=2 只掉 +1.7pp；K=3 才出现 +5.1pp —— 说明**不是“第二圈必须换专家”这么单点，而是 loop2→3 及以后的连续重路由**在起作用。
- **不是纯路由抖动噪声**：在 top-2 模型里路由变化与质量 plateau 同步（K≥4 后低变化且无增益）；而在 #1 的 top-1 模型里路由持续抖但输出已收敛。两者一起说明：**“有路由变化”本身不够，关键是有没有用变化去改进当前状态**；top-1 的后期抖动可能是无关探索。
- **三问**：
  1. 旋钮：MoE 路由（top-2 专家选择随圈数自适应）；不是宽度/参数量的变化（fixed 4 experts）。
  2. 真省算力？**本实验不支持省算力**：top-2 每 token 每圈做 2 个 expert FFN（约 2× top-1 FFN 计算；近似 0.393 vs 0.197 MFLOPs/token/loop，d=192,d_ff=256；不含 attention/router），自然路由不是 cheaper，而是用更多专家计算换质量。若要省，需在“低难度早停/稀疏激活”上做（#5）。
  3. 下游信息：强制 loop1 路由仍有 ~94%，说明共享 attention/residual 保住了大部分；被冻结丢掉的是最后 ~5pp 的精确迭代能力；可读性/其他下游任务未测。

## 5. 限制

- 同一 memorized toy（train 590 题；held-out OOD 准确率 ≈chance，未作为主结果）；只说明 loop 状态动力学，不是算法泛化。
- top-2、4 experts、1 个 block、d=192；只有 3 seeds；1500 步；n=6 固定、K∈{6..10}。
- 只测了“全 K≥2 冻结 loop1”一个干预；未测“只第二圈 freeze”、随机路由、每圈固定同一组专家、不同 top-k/专家数、load-balance 权重敏感性。
- 循环级相关只有 9 个 transition；但 3 seeds 方向一致；未做因果 mediation 的正式统计检验。
- 未测 FLOPs/墙钟/显存；上面 FLOPs 只是专家层解析估算。
- 与 #1 一致的 caveat：本 proxy 未复现用户真实模型的振荡；#2 的“路由变化有用”不等于“路由抖动导致振荡”。

## 6. 文件

- `arch_test/loop_routing.py`：top-2 MoE loop 模型、训练、natural/forced 评估
- `arch_test/loop_routing_runs.json`：3 seeds 全部 runs（含每样本 acc、路由统计）
- `arch_test/loop_routing_sum.json`：聚合（natural/forced 曲线、Jaccard、相关、usage）
- `arch_test/loop_routing.log`：训练输出
- `arch_test/pilot_top2_*`：1-seed 1200 步 pilot（与最终同向）
- 实验 #1 报告：`arch_test/loop_periodicity.md`；总报告：`arch_test/ARCH_TEST_REPORT.md`；计划：`arch_test/VALIDATION_PLAN.md`

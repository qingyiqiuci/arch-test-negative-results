# 实验 #6：压缩比曲线（固定主干，改输入压缩前端）

> 2026-12-21。合成 2-hop 查表任务；固定 4 层 causal Transformer 主干（d=128，4 heads，d_ff=256，+CLS）；3 seeds × 1800 步；30k train / 3k test。  
> 性质：合成 proxy；压缩前端不是完整 JEPA（无预测/EMA 目标）；不宣称 AGI。

## 0. 一句话

输入 18 tokens（8 项 key→value 表 + query + SEP），下游目标 **2-hop `v[v[q]]`**（8 类）；固定主干接收压缩后的 M 个 token + CLS。压缩前端：
- **avgpool**（固定分组平均）：c=2 仍 100%，**c=3 掉到 56.1%**，c≥6 只剩 39–40% → 拐点在 **2×**。
- **learned**（每 c 个 token 过一层线性块 `c·d→d`，端到端）：c=2/3 100%，**c=6（18→3 tokens，6×）仍 99.93%**，**c=9（2 tokens）掉到 60.5%**，c=18（1 token）39.8% → **拐点在 6×–9× 之间；6× 几乎无损，9× 开始崩**。
- **perceiver**（M 个可学习 latent query 交叉注意整段输入）：c=2/3 近 100%，**c=6（3 queries）掉到 46.6%**，c=9 40.5% → 本预算下拐点在 **3×–6×**（M=6 可、M=3 不行；可能欠训练）。
- 固定主干质量≈100% 时：**“能压多少”强依赖前端**——avgpool 只能 2×；learned 可到 6×；perceiver（当前训练）到 3×。到 9× 时 2-hop 查表信息（键值绑定）明显丢失。
- 注意：压缩确实减少**主干 token 数**（19→4 @c6），但没有实测 wall-clock/FLOPs；且这不是 JEPA 的预测式训练，只是可学习的压缩前端。

## 1. 设置

- 输入：`[0,v0,1,v1,…,7,v7,q,SEP]`（18 tokens，vocab 9；v 随机 0..7；q∈0..7）；目标 `u = v[v[q]]`（2-hop，8 类）。30k train / 3k test，固定 seed 数据。
- **固定主干**：4 层 pre-LN causal Transformer，d=128，4 heads，d_ff=256；输入压缩后的 M 个向量 + 1 个 CLS token（共 M+1 tokens）→ 最后 CLS 过 head 分类。主干/头在所有压缩设置下结构相同（约 0.53M 参数）；不同设置只换压缩前端。
- 压缩设置（c = 18/M）：
  - `none`（c=1，M=18，基线）。
  - `avgpool`：每 c 个连续原始 token embedding 取平均（不学参数；位置 embedding 在压缩前加到原 token 上）。
  - `learned`：每块 c 个 token embedding 拼接 → `Linear(c*d, d)`（端到端学；参数量随 c 增长）。
  - `perceiver`：M 个可学习 query 通过 `nn.MultiheadAttention` 交叉注意全部 18 个输入 embedding（加位置），输出 M 个 latent（端到端学）。
- 训练：1800 步，bs=128，lr 1.2e-3 cosine，warmup 100，AdamW wd=.01；3 seeds。指标：test CE loss 与 accuracy（均值±sd）；总参数量。

## 2. 结果（3 seeds 均值；acc（CE loss）；M=压缩后 token 数，主干输入=M+1）

| c（压缩倍数） | M | 主干 tokens | none | avgpool | learned | perceiver |
|---:|---:|---:|---|---|---|---|
| 1× | 18 | 19 | **1.000 (.0001)** | — | — | — |
| 2× | 9 | 10 | — | **1.000 (.0001)** | **1.000 (.0001)** | **.9998 (.0011)** |
| 3× | 6 | 7 | — | .5609 (.9203) | **1.000 (.0002)** | **1.000 (.0044)** |
| 6× | 3 | 4 | — | .3948 (1.4542) | **.9993 (.0029)** | .4656 (1.3121) |
| 9× | 2 | 3 | — | .3791 (1.5312) | **.6046 (.9173)** | .4050 (1.4335) |
| 18× | 1 | 2 | — | .3551 (1.5661) | **.3984 (1.4517)** | — |

- sd 很小：learned c6 acc .9993±.0006，c9 .6046±.0152，c18 .3984±.0037；avgpool c3 .5609±.0025；perceiver c6 .4656±.0438（seed 差异较大），c9 .4050±.0209。  
- 参数量：主干约 0.536M；avgpool 0.534M；learned 0.568M(c2)→0.829M(c18)（c6 0.633M，+18%）；perceiver 0.600–0.602M（+12%）。
- **拐点/可压上限**：
  - avgpool：2× 无损（把每个 key+value 对平均成 1 个 token，仍能解码）；3× 开始把不同 pair 混在一起 → 56%；≥6× 退化到接近常数预测/机会附近（chance 12.5%）。
  - learned：≤6× 基本无损（c6 把 18 tokens 压成 3 个 latent + CLS）；**9× 开始明显丢失（60.5%）**；18×（1 token）≈40% → 拐点在 **6×–9×**。
  - perceiver：本训练预算下 3× 无损、6× 就崩（46.6%）；比同 M 的 learned 差很多（M=3: .466 vs .9993）。可能是 3 个 query 的交叉注意优化不足/容量瓶颈；**不能据此说 JEPA 式瓶颈只能 3×**，只能说本实现/预算下如此。
- 下游信息：在 c≤6 的 learned 中，2-hop 查表所需的键值绑定基本保留；到了 9×（2 个 latent），信息不足以定位两层映射，准确率掉 ~40pp；18× 接近丢失任务信息。**“压多少”取决于前端：固定 avgpool 在 3× 就崩，学习式线性块能撑到 6×。**

## 3. 三问

1. **旋钮**：压缩前端的类型（avgpool / learned block / perceiver latent queries）与压缩比 c（18→M）；主干固定。
2. **真省算力？** 压缩后主干 token 数 19→4（c=6），理论 backbone 计算（尤其 attention 随序列平方）显著下降；learned 前端额外成本约每序列 18·d²=0.3M 乘加（+每块 bias），远小于主干 4 tokens 的成本。**但本实验没有实测 FLOPs/wall-clock**；且 perceiver 的交叉注意成本也需计入。能说的是“主干 token 数实打实减少”，不是已测量的端到端加速。
3. **下游信息**：learned 在 c≤6 保留 ~100% 的 2-hop 检索信息；c=9 丢 ~40pp；avgpool c=3 就丢 ~44pp。信息损失不是压缩比的单一函数，**压缩前端能不能保住键值绑定决定拐点**。

## 4. 限制与下一步

- 合成 2-hop 查表；单任务；3 seeds；主干 4 层 d128；未测真实语言/图像/长序列；未见 JEPA 的预测式目标（latent prediction/EMA target/masked modeling）——本实验的 perceiver 只是“可学习 latent 瓶颈”的近似；**不能把结果当成 JEPA 有效性证据**。
- perceptron/perceiver 在 c6 崩可能是欠训练/query 初始化/只有单层 cross-attn；未做更长训练或调参；learned 线性块在 c9 崩说明容量/压缩到 2 tokens 不够；需要测试更强压缩器（多层、residual、vector-quantized）与预测辅助损失。
- 未实测 FLOPs/wall-clock；未做变长/逐 token 自适应压缩（与 #5 早退结合）；未测压缩对下游生成（CoT）而非分类的影响。
- 下一步：**#7 小规模推理 RL**；之后回访 #6b（真实 JEPA 预测目标、长训练、perceiver 调优）、#4b/#5b/#3。

## 5. 文件

- 脚本：`arch_test/compression.py`
- 原始：`arch_test/compression_runs.json`、`compression.log`
- 聚合：`arch_test/compression_summary.json`
- pilot：`compression_pilot_runs.json`、`compression_pilot_summary.json`、`compression_pilot.log`
- 计划：`arch_test/VALIDATION_PLAN.md`

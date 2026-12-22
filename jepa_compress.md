# 实验 #6b（压缩前端补强）：感知器欠训练修复 + JEPA 式预测预训练（随机目标 / EMA 目标）

> 2026-12-21。对 #6 两个缺陷的修复：(1) perceiver c6 崩到 .466，可能只是欠训练；(2) #6 只是有监督压缩，没有 JEPA 的预测式目标。  
> 任务同 #6：8 项 key→value 表 + 查询 q（18 tokens）→ 目标 2-hop `v[v[q]]`（8 类）；固定 4 层 d128 主干；压缩比 c=6（M=3）与 c=9（M=2）；3 seeds；30k train / 3k test。  
> 性质：合成 proxy；JEPA 目标是简化实现（冻结随机嵌入 target / EMA target），不是完整 I-JEPA/teacher network；不宣称 AGI。

## 0. 一句话

- **perceiver c6 崩的主因是欠训练（至少一部分）**：同一 perceiver、超参不变，训练从 1800 步加到 3600 步：
  - c6：**.487±.079 → .861±.194**（seeds .638 / .996 / .949；seed0 仍偏低 → 高方差）；
  - c9：**.407±.016 → .477±.011**（仍远低于 learned block 的 .605 → M=2 时 perceiver 瓶颈确实不够）。
  - → #6 的“perceiver 只能 3×”是**预算相关**的结论，不是架构定论；但 c6 仍需长训练且 seed 方差大。
- **随机目标 JEPA 式 masked latent prediction（冻结随机嵌入 target）**：**负面**——c6 .445±.022（vs sup_short .487）、c9 .399±.006（vs .407）；冻结压缩器更差（c6 .357、c9 .354）。预测任意随机嵌入不是有用的自监督信号。
- **EMA 目标 JEPA 式预测（stop-grad EMA 压缩器预测全输入 latents，更接近 JEPA self-distillation）**：
  - c6：**.619±.098**（seeds .711/.517/.630）> sup_short .487（**+13.2pp**），但 **< sup_long .861（仍差 24pp）**；
  - c9：**.407±.008** ≈ sup_short .407，**< sup_long .477**；
  - 冻结压缩器版本 c6 .381 / c9 .373（差）。
  - → EMA 目标是三者中唯一对 c6 有正帮助的预测预训练，但**不如把同等算力直接用于更长的有监督训练**；在 M=2（c9）没有帮助。
- 结论：**“JEPA 预测预训练”在本 toy 里没证明能替代更长有监督训练；perceiver 的高压缩失败更多是优化/训练预算问题，M=2 时架构瓶颈仍在。** 本次提供了两种 JEPA 式目标的可复现负/弱结果，并修正了 #6 的“perceiver 3× 拐点”结论。

## 1. 方法

- 压缩前端：`perceiver`（M 个可学习 query 交叉注意 18 个输入 token；#6 原实现）或 `learned` block；主干固定 4 层 causal Transformer（d=128，4 heads，d_ff=256，+CLS），head 分类 8 类。
- 条件（3 seeds 每组）：
  - `sup_short`：有监督 2-hop 训练 1800 步（≈#6 的预算；c6 .466 复现为 .487 略高因 seeds 不同）。
  - `sup_long`：有监督 3600 步（检验欠训练；与 JEPA 总步数接近）。
  - **随机目标 JEPA**（`jepa_compress.py`）：
    - 每样本随机 mask 8 个 value token 中的 4 个（替换为 MASK id=9）；
    - 压缩器把 masked 输入压成 M latents；`LatentPredictor`（18 个位置 query 交叉注意 z）预测被 mask 位置的**冻结随机 target embedding**（target = 独立随机 Embedding(10,d)，std1，不参与训练，stop-grad）；
    - loss=MSE(predicted latent target, target embedding)；预训练 1500 步；
    - 然后接主干做下游：`jepa_ft`（压缩器+主干 1800 步微调）或 `jepa_frozen`（冻结压缩器，只训主干+head 1800 步）。
  - **EMA 目标 JEPA**（`jepa_ema.py`）：
    - 在线压缩器看 masked 输入 zm；目标压缩器（在线权重的 EMA，decay .99，stop-grad）看**完整输入**得 zt；
    - 预测器 `LatentPredEMA`（M 个 query 交叉注意 zm）预测 zt；loss=MSE(pred, zt.detach())；
    - 预训练 1500 步；下游 `ema_ft` / `ema_frozen`（1800 步）。
  - 所有条件同一 30k train / 3k test、bs=128、lr=1.2e-3 cosine、3 seeds；只压缩前端+主干（参数 <1.2M）。
- 指标：test accuracy / CE loss；预训练最终 MSE；trainable params。

## 2. 主结果（3 seeds 均值±sd；test 3k）

### 2.1 perceiver c6（M=3；18→3 latents）

| 条件 | 额外步骤 | test acc | CE loss | 说明 |
|---|---:|---:|---:|---|
| `sup_short` | 1800 sup | .487±.079 | 1.276 | ≈#6 的 .466 |
| **`sup_long`** | 3600 sup | **.861±.194** | .379 | seeds .638/.996/.949；**欠训练是主因之一** |
| `jepa_ft`（random target） | 1500 pre + 1800 sup | .445±.022 | 1.359 | 低于 sup_short |
| `jepa_frozen`（random target） | 1500 pre + 1800（冻结前端） | .357±.002 | 1.569 | 很差 |
| **`ema_ft`**（EMA target） | 1500 pre + 1800 sup | **.619±.098** | .965 | seeds .711/.517/.630；> sup_short，< sup_long |
| `ema_frozen`（EMA target） | 1500 pre + 1800（冻结前端） | .381±.008 | 1.517 | 冻结前端差 |

- 预训练 final MSE：random target c6 ≈ .85（很难预测随机嵌入）；EMA target c6 ≈ .26–.29（可预测但非零）。
- **欠训练修复**：c6 sup_long 从 .487 提到 .861；但 3 seeds 差异极大（.638/.996/.949），说明 perceiver 对初始化/优化敏感；比 learned block c6 .9993 仍差。
- **JEPA 预训练**：random target 负；EMA target 对 c6 有正帮助（+13pp vs sup_short）但**不及直接多训 1800 步的 sup_long（+37pp）**；冻结压缩器都差 → 预测预训练需与下游联合微调，不能冻结。

### 2.2 perceiver c9（M=2；18→2 latents）

| 条件 | test acc | CE loss |
|---|---:|---:|
| `sup_short` | .407±.016 | 1.428 |
| **`sup_long`** | **.477±.011** | 1.317 |
| `jepa_ft`（random） | .399±.006 | 1.441 |
| `jepa_frozen`（random） | .354±.004 | 1.568 |
| `ema_ft` | .407±.008 | 1.425 |
| `ema_frozen` | .373±.004 | 1.522 |

- c9 即使 3600 步也仅 .477（learned block c9 .605，见 #6）→ **M=2 时 perceiver 的瓶颈不是靠多训能解决**；EMA 预训练无帮助。 
- 说明 #6 的“perceiver 拐点在 3×–6×”应修正为：**c6 经长训练可达 .861（仍不如 learned .999）；c9 任何当前设置都不佳（.477 vs learned .605）**；learned 仍是最佳高压缩前端。

## 3. 三问

1. **旋钮**：训练步数（1800 vs 3600）；预训练目标（无 / 随机嵌入 latent target / EMA-target latent prediction）；下游是否微调压缩器（ft vs frozen）；压缩前端（perceiver vs learned）与压缩比 c=6/9。
2. **真省算力？** 本实验关注“压缩后主干算力”，但**未实测 wall-clock/FLOPs**（#6 只有主干 token 19→4 @c6 的解析估计）。JEPA 预训练本身**增加了**训练算力（pre 1500 步，约 6–10s/seed；换来 c6 +13pp vs sup_short 但不如 sup_long），目前不是“省算力”的净收益；推理仍需主干跑 M+1 tokens。 
3. **下游信息**：c6 在 long/EMA 下能保住更多 2-hop 信息（.861/.619 vs .487），但距 learned .999 仍有差距；c9 信息保留不足（.407–.477 vs learned .605）；随机 target 预训练反而丢信息。冻结前端会丢大量信息（.35–.38）。

## 4. 限制与下一步

- 合成 2-hop 查表；30k train / 3k test；3 seeds；perceiver 仅 1 层 cross-attn、1 组 M queries；未做更多层/多头 cross-attn、query 初始化、温度/ema 衰减、预训练步数扫描；未用真实 teacher network/I-JEPA 多块 masking/EMA schedule；未在真实语言/图像前端测。
- **随机 target** 是一个弱/不公平的 JEPA 代理（随机嵌入不可预测）；**EMA target** 是更近的代理，但只做了 1 种 predictor/EMA 0.99/1500 步；不排除更好设计会有效。
- sup_long 只 3600 步；c6 的 seed0（.638）仍未收敛，需更长/更多 seeds；计算预算比较需按总 steps/FLOPs 严格对齐（本实验 pre+sup=3300 vs sup_long 3600）。
- 下一步优先级：**#1b** 非代数任务重设计（当前 #1b 有代数混淆）或 **#3b** Qwen 端新方法；#6c 可选（多层 perceiver / 更好 EMA target / 实测 FLOPs）。#7c/#4c 可选。

## 5. 文件

- 脚本：`arch_test/jepa_compress.py`（random-target JEPA + sup_long）、`arch_test/jepa_ema.py`（EMA-target JEPA）
- 结果：`jepa_compress_runs.json`、`jepa_compress_summary.json`、`jepa_compress.log`；`jepa_ema_runs.json`、`jepa_ema_summary.json`、`jepa_ema.log`；smoke：`jepa_smoke_runs.json`、`jepa_ema_smoke_runs.json`
- 前序：`compression.md`（#6 主）
- 计划：`arch_test/VALIDATION_PLAN.md`

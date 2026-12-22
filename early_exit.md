# 实验 #5：早退出（各层出口头 + KV 复制/投影处理）

> 2026-12-21。合成自回归任务，T=20；6 层 causal Transformer，d=96，4 heads，d_ff=192；3 seeds × 1600 步。  
> 性质：小模型 synthetic LM proxy；**质量仿真 + 平均层数（计算节省 proxy）**；实现没有真正跳过已退出 token 的 Q/K/V 计算，未测 FLOPs/wall-clock；不宣称 AGI。

## 0. 一句话

任务每 2 个位置交替 easy（local `x+1 mod 10`）/ hard（长程 `x[i-5]+x[i-7] mod 10`）；**每层单独 exit head 都用 CE 训练**。结果：
- **分层能力差异明显**：easy token 在**第 1 层**已 100%；hard token 第 1 层 64.4% → 第 2 层 90.6% → 第 3 层 94.4% → 第 6 层 94.75%。所以 easy token 可早退，hard 需要 ~2–3 层。
- **KV 处理规则决定成败**：把 exit 层原始 K/V **直接复制**到深层（copy）或清零（zero）会让 hard token 掉到 **59–61%**（总 acc 81–82%）；**投影规则 proj**（深层用自己的 `k_proj/v_proj` 投影 exit-layer hidden 生成 K/V，跳过该 token 后续 attention/MLP）可把 total acc 保持 **96.6–97.5%**（full 97.6%），hard **92.5–94.4%**（full 94.75%），easy 100%。
- **用 proj@thr0.5**：avg 层数（全位置）**3.05/6（−49%）**、被评估目标位置 **1.34/6（−78%）**；easy 平均 1.00 层、hard 1.74 层；60.8% token 在最后一层前退出；质量代价 **−1.0pp**（hard −2.2pp）。**proj@0.99**：avg 3.47/6，acc 97.5%（仅 −0.14pp）、hard 94.4%；接近无损。
- 判据“简单 token 提前退出、质量损失可控”：**在 proj 规则下基本成立**；raw copy 不成立；但真正的 FLOPs 节省尚未实现/测量（见限制）。

## 1. 任务与模型

- 序列 `x[0..19]`：x[0..7] 随机 0..9；对 i=7..18：
  - i 偶（easy）：`x[i+1] = (x[i]+1) mod 10`（局部、1 层可学）。
  - i 奇（hard）：`x[i+1] = (x[i-5]+x[i-7]) mod 10`（需长程 attention；i≥7 可用）。
  - 评估目标位置 **i=8..18**（6 个 easy / 5 个 hard）；`easy`/`hard` 按目标位置 i 的奇偶。
- 模型：6 层 pre-LN causal Transformer；**每层一个独立线性 exit head**（6 个 head，均 `d→vocab 10`）；训练 loss = final CE + 0.5 × 平均中间层 exit CE（各 exit head 独立 CE、联合优化 backbone）。1600 步，bs=128，lr 1.5e-3 cosine；3 seeds；30k train / 2k test。
- 推理早退：每个 token 独立；对各层 exit head 的 softmax max-prob 设**全局阈值**；一旦 ≥ 阈值就在该层退出、读该层 logits。到最后一层强制退出。
- **KV 处理**（对已退出 token 在更深层的 K/V）：
  - `copy`：直接复用 exit 层算出的原始 K/V。
  - `zero`：更深层 K/V 置 0（对照）。
  - **`proj`**：把退出时保存的 hidden 用深层自己的 `ln1` 与 `k_proj/v_proj` 投影成该层 K/V（每层子空间一致；跳过该 token 后续 attention/MLP）。
  - `full`：不退出的上界（每层都算）。
- 指标：full / early 的 total、easy、hard acc；平均 exit 层（全位置/评估位置，按 1-based 层数）；easy/hard 平均层数；exit<last 比例。

## 2. 分层准确率（full 模型，3 seeds 均值；目标位置 i=8..18）

| 层（1-based） | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| easy | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard | .644 | .906 | .944 | .946 | .947 | .947 |
| all | .838 | .957 | .974 | .975 | .976 | .976 |

- **easy token 第 1 层就 100%**；**hard token 到第 3 层才 94.4%**、第 4 层后饱和 → 非常适合按 token 难度动态早退。
- full 总体 **97.61%**（easy 100%、hard 94.75%）；但 seed 方差大：seed0 full 92.84（hard 84.25），seed1/2 均 100%——seed0 欠拟合，早退质量损失部分来自 seed0。

## 3. 早退结果（3 seeds 均值；模式 × 阈值）

| 模式@阈值 | total acc | easy | hard | avg 层（全位置） | avg 层（评估位置） | easy 平均层 | hard 平均层 | exit<last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **full** | **.9761** | 1.000 | .9475 | 6.00 | 6.00 | 6.00 | 6.00 | — |
| **proj@0.50** | **.9660** | 1.000 | .9252 | **3.05** | **1.34** | **1.00** | **1.74** | .614 |
| proj@0.70 | .9699 | 1.000 | .9338 | 3.09 | 1.38 | 1.00 | 1.84 | .613 |
| proj@0.90 | .9710 | 1.000 | .9362 | 3.17 | 1.51 | 1.004 | 2.12 | .610 |
| proj@0.99 | **.9747** | 1.000 | .9444 | 3.47 | 1.93 | 1.22 | 2.78 | .603 |
| copy@0.90 | .8140 | 1.000 | **.5908** | 3.45 | 1.99 | 1.00 | 3.17 | .553 |
| zero@0.90 | .8249 | 1.000 | **.6149** | 3.46 | 2.01 | 1.00 | 3.22 | .552 |
| copy@0.50 | .8339 | 1.000 | .6346 | 3.11 | 1.43 | 1.00 | 3.05 | .607 |
| zero@0.50 | .8342 | 1.000 | .6353 | 3.15 | 1.50 | 1.00 | 3.05 | .597 |

- **raw K/V 复制/清零都失败**：hard 从 94.75% 掉到 59–64%；说明“被省掉的层”的 K/V 不能直接拿 exit 层原始值充数（各层 K/V 子空间不同）。
- **proj 规则有效**：深层用自己的 K/V 投影对 exit hidden 重新生成 K/V，hard 保持 92.5–94.4%；阈值越低越省：proj@0.5 用 49% 层数（全位置）/ 78%（评估目标位置）换 **−1.0pp total**；proj@0.99 几乎无损（−0.14pp）但省得少（3.47/6）。
- **简单 token 早退**：easy 平均 1.00 层（阈值 .5），hard 1.74 层；但**初始 8 个随机 token 从不早退**（不可预测），所以 avg 层（全位置）3.05 远高于评估位置 1.34。真实 LM 的 prompt/困难 token 也会保持全深度——这是省算力的重要限制。
- 阈值越低 total acc 略低（0.966→0.975），hard 0.925→0.944；质量损失大致可控，可按部署要求选阈值（例如 .99 近无损、.5 省一半层）。

## 4. 三问

1. **旋钮**：早退置信阈值 + **KV 处理规则**（copy/proj/zero）+ 各层 exit head 的独立训练；simple token 早退、hard token 继续。
2. **真省算力？** **目前只证明了“平均退出层数”这个 proxy，没有真正实现/测量 FLOPs 节省**：代码里对已退出 token 仍计算 Q/K/V 与 attention（只 masked 后续 hidden 更新），所以 wall-clock/FLOPs 未下降；真正节省要把 active-token 行压缩、跳过 attention/MLP 行并实现更快的稀疏 kernel。平均层数 3.05 vs 6（−49%）说明如果实现正确，理论上可省；`proj` 还要为退出 token 在深层做 K/V 投影（额外投影开销，但远小于 attention+MLP）。**不能说已实测省算力**。
3. **下游信息**：easy token 100% 保住；hard 在 proj@0.5 掉 2.2pp、proj@0.99 掉 0.3pp；total 掉 1.0/0.14pp。说明 proj 规则保住了大部分下游信息；copy/zero 丢掉 hard 信息 ~35pp，不可用。

## 5. 限制

- 合成 next-token 任务（T=20、6 层、d=96、vocab 10）；不是语言模型；3 seeds，seed0 欠拟合；n=2k test。
- **质量仿真**：`forward_early` 用 exit head 的 logits 与 mixed K/V 做层循环，但**未真正跳过已退出 token 的 QKV/attention 计算**；因此 avg layers 只是理论计算量 proxy，实际 FLOPs/wall-clock 未测。要得到“真省”，需 active-token 稀疏实现（并且板上测量）。
- 早退决策仅基于单层 exit head 置信度，未做阈值校准/逐层阈值；未测校准（ECE）或“连续两层一致”等门控；未测多 token 同时退出对后续 attention 的影响（已通过 KV 规则模拟了部分）。
- KV `proj` 是零额外参数规则（深层自带 k_proj/v_proj 投影 exit hidden）；未与可学习的 cross-layer KV 投影比较，也未测 GQA/MQA；copy 的失败说明 K/V 子空间重要。
- 未在 Qwen/LoRA 或真实 MAWPS 上做；未测生成任务/束搜索/长序列；未和 #4 分叉出口组合。
- 改进方向：active-only 计算 + 实测 FLOPs；可学习 KV 投影；校准/逐层阈值；用 #4 的 trunk+heads 结构做早退；与 #3 隐反馈组合。

## 6. 文件

- 脚本：`arch_test/early_exit.py`
- 原始：`arch_test/early_exit_runs.json`、`early_exit.log`
- 聚合：`arch_test/early_exit_summary.json`
- pilot：`early_exit_pilot_runs.json`、`early_exit_pilot_summary.json`、`early_exit_pilot.log`
- 计划：`arch_test/VALIDATION_PLAN.md`

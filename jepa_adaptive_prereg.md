# 6-02 自适应压缩小 pilot — 预注册（先于运行；2026-12-23 11:35 Asia/Shanghai）

> 时间盒：30–40 min；1 个 GPU 进程（~1GB）；启动前 `nvidia-smi` used ≤12.5GB（目标 ≤11.5 再起）；不动其他 R25 文件；落盘 `jepa_adaptive.json` / `jepa_adaptive.md`。  
> 性质：toy 2-hop 分类（无下游生成）；3 seeds；只用已有 checkpoint；**不做新的独占计时**；FLOPs 用 23:11 独占测得的 `jepa_cost.json` 解析计账。

## 0. 问题

先用便宜的 **c9** 前端（perceiver2 c9；e2e **6.877M FLOPs/seq**）做预测；用一个**不需要额外跑 c6** 的便宜误差信号判断是否要改跑 **c6**（e2e **8.619M**；若 rerun 需再付 c6 成本）。目标：**test acc 追平 c6（≥.9999 或 ≥ c6 自身 acc）且平均 FLOPs < c6 8.619M**。若 c9 几乎全对/误差不可预测导致 rerun 多或 acc 掉，如实报负结果。

## 1. 模型与数据

- **draft（c9）**：`jepa_v2_ckpt_jepa_hop2_perceiver2_c9_jepa_ft_s{0,1,2}.pt`（perceiver2 c9，JEPA 3000 pre + 1800 ft；Part B/c9 实测 test acc .9938±.0076，逐 seed .9853/.9960/1.0000）。
- **correction（c6）**：
  - 主：`jepa_v2_ckpt_jepa_hop2_perceiver2_c6_jepa_ft_s{0,1,2}.pt`（test acc .9989±.0019，逐 seed 1.0000/.9967/1.0000）——按 lead 指定用 c6 `jepa_ft`。
  - 次（exploratory）：`jepa_v2_ckpt_perceiver_hop2_perceiver2_c6_sup_long_s{0,1,2}.pt`（**c6 最佳**：test acc **1.0000±.0000**，3/3）——用于检验“目标 ≥ c6 1.0 / ≥.9999”在 c6 本身为 1.0000 时是否可达。**两套 correction 都报**，不混。
- 数据：**val = `gen_data(3000, seed=303)`**（训练未见；只用于选 τ / 诊断）；**test = `gen_data(3000, seed=202)`**（与之前所有实验相同的 3000 test；**只在 τ 选定后评一次**；不用于选 τ）。两套 3 seeds 配对（c9 s 与 c6 s 同 seed）。
- 评测：eval + `no_grad`，bs=256；acc = argmax 正确率；逐 example 保存 c9/c6 logits、预测、正确性。

## 2. 便宜误差信号（不跑 c6）

**主信号（free，0 额外 FLOPs）**：c9 logits 的 **entropy** `H = −Σ p log p`（p=softmax(c9 logits)）。  
**次要信号（free）**：`maxprob` = `1 − max p`；`margin` = `top1_logit − top2_logit`（越小越不确定；统一按“越大越可能错”的方向使用）。  
**诊断（非部署）**：`oracle` = c9 真实错误（用 label；上界）；`c9_c6_disagree` = c9/c6 预测不一致（用 c6，不是便宜信号）。

**关于 JEPA predictor MSE（lead 提到的“per-example predictor MSE”）**：
- v2 的 `jepa_v2_ckpt_*` **只保存了 model state_dict，没有保存 predictor**（`save_ckpt` 未含 `DeepPredictor`）；所以无法直接取“已有 predictor 权重”。
- 即使重训/重放 predictor，计算 per-example predictor MSE 需要**第二次 masked 前向**（c9 前端 3.711M FLOPs）+ predictor 前向（约 2M 级）——**仅这一项就 ≥5M FLOPs**，超过 c6−c9 差（1.742M），甚至超过 c6 e2e（8.619M）本身；因此 **predictor-MSE 不能作为“免费” triage 信号**，不可能在 FLOPs 上优于 c6。
- 若时间允许，作为 **exploratory 诊断**：按原 seed 重放 c9 的 JEPA pre（`train_jepa_pre`，确定性）以恢复 predictor，计算 per-example predictor MSE，报告它与 c9 error 的 AUROC 及**计入额外 FLOPs 后**的 triage（预计为负/不划算）。**不进入主判据**；若时间/显存不够则标注未做。

**主方案只用 free 的 c9 logits 不确定性**（entropy 为主）；这是“预测误差/置信度”代理，不是重建误差。

## 3. 两阶段 triage 规则与 FLOPs 计账

- 规则：先跑 c9；若 `signal > τ` → 再跑 c6 并采用 c6 预测；否则采用 c9 预测。
- **FLOPs（每 seq）**：
  - `c9_only = 6.877 M`；`c6_only = 8.619 M`；`Δ = c6 − c9 = 1.742 M`（来自 `jepa_cost.json`，perceiver2 c9/c6）。
  - **主计账（honest two-pass）**：`avg = 6.877 + r · 8.619`（c9 已先跑，rerun 再付整个 c6）。→ 要 < 8.619 需 **r < 20.2%**。
  - **lead 的 delta 计账（乐观；假设 c6 修正只付 c6−c9）**：`avg_delta = 6.877 + r · 1.742`（r<1 即 < c6）。
  - 两者都报；**成功判据用 honest two-pass**；若仅 delta 计账满足，标为“条件性/取决于 c9 成本可复用”，不算真实省 FLOPs。
- 不额外跑 c6 来选 τ；val 上只用 c9 logits + label。

## 4. τ 选择（只用 val）

对每个 (seed, signal, correction model)：
1. 候选 τ = 该 signal 在 val 上的排序唯一值（等价于所有可能的 rerun 集合；用 `signal > τ` 触发）。
2. 令 `target_val = acc_c6_only(val)`（即“追平 correction 模型本身”）；若 c6-only val acc = 1.0（预期 c6 sup_long），target=1.0；同时记录是否 ≥.9999。
3. 在所有使 `val_acc(τ) ≥ target_val` 的 τ 中，取 **最大 τ**（=最少 rerun；若并列取更小 rerun）→ `τ*`。若不存在（只有 τ→−∞ 即全 rerun 才能达到；全 rerun 时 val_acc = c6-only，恒可行）→ 取 `τ* = −∞`（全 rerun；标“triage 无增益”）。若 τ*=0 附近导致 r=100%，记“无节省”。
4. 用 `τ*` 在 **test 3000** 上评一次；同时报 val 结果。
5. 额外报固定 rerun 率曲线（val 选分位点；test 描述性）：r ∈ {0, 1%, 2%, 5%, 10%, 20%, 50%, 100%} 的 acc/avg FLOPs；不用于选 τ。

**主判据（预注册）**：
- **P1**：test acc ≥ .9999 **且** honest two-pass avg FLOPs < 8.619M → “自适应压缩正 pilot（真实省 FLOPs 且达 c6 级）”。
- **P2（次级）**：test acc ≥ c6-only test acc（匹配 c6）且 honest avg < 8.619M → “匹配 c6 且省 FLOPs”（若 c6-only=1.0 则与 P1 重合）。
- **N1**：若只能靠 delta 计账满足 → “仅条件性/乐观计账下省 FLOPs，真实 two-pass 不省”。
- **N2**：若没有任何 τ 在 honest avg < 8.619M 下达到 c6 级 acc（或最优也掉 acc）→ “负结果：c9 误差不可由 free 信号便宜地识别 / rerun 成本过高”。
- 同时报：接受 c9 比例、rerun 比例、overall acc、accepted-c9 acc、rerun 子集 c9/c6 acc、c9 error recall、precision、AUROC、oracle 上界、逐 seed 与 mean±sd。

## 5. 风险与边界

- c9 误差很少（均值 .9938 → 约 19/3000；seed2 为 0）；val 上错误数 ~18，τ 选择噪声大；报告逐 seed，不以单 seed 夸大。
- c6 `jepa_ft` 自身 test 均值 .9989（<.9999），所以“≥.9999”对它不可达；对此用“匹配 c6-only acc”作 target，并明确标注；c6 `sup_long` 为 1.0000，可检验 ≥.9999/1.0 目标。
- entropy 可能过度自信（c9 是 NLL 训练的，但 ce loss .019 不小）；若 AUROC 低 → 负结果。
- FLOPs 为解析计账（不含 elementwise/norm、不含 data movement）；wall-clock 未测（不做独占计时）；实际 two-pass 还有 kernel/launch 开销 → 即使 FLOPs 省，wall-clock 未必（参见 jepa_v2 成本结论）。
- 不做下游生成；不外推到真实 LLM/长序列；3 seeds；toy。

## 6. 输出

- 脚本：`arch_test/jepa_adaptive.py`
- 结果：`arch_test/jepa_adaptive.json`（逐 seed/逐信号/阈值曲线/选 τ 结果）、`arch_test/jepa_adaptive.md`（报告，含预注册摘要、表、判据判定、负结果/边界）、`arch_test/jepa_adaptive.log`；可选 `jepa_adaptive_pred_c9_s*.pt`（重放 predictor）与 `jepa_adaptive_predictor.json`（诊断）。
- 不修改 `jepa_v2.md` / `jepa_v3.md` / 其他 R25 文件（除非在回报中提及；本轮只新建 `jepa_adaptive*`）。

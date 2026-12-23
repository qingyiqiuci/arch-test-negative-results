# 6-02 自适应压缩小 pilot（c9 draft → 便宜误差信号 → c6 修正）

> 状态：**完成（2026-12-23 11:49）**：主 triage 11:41；predictor-MSE 诊断 11:42–11:48（重放 c9 JEPA pre 3 seeds）+ 分析 11:49。预注册见 [`jepa_adaptive_prereg.md`](jepa_adaptive_prereg.md)（11:35 写入，早于运行）。  
> 时间盒 30–40 min；1 进程；未做新独占计时；FLOPs 用 23:11 独占的 `jepa_cost.json` 解析计账。toy 2-hop 分类，无下游生成；3 seeds；不宣称 AGI。

## 0. 一句话

**在 honest two-pass FLOPs 计账下，free 的 c9 logit entropy triage 达到了 c6 级准确率并省 ~11% FLOPs（mean-level 正 pilot）**：用 c6 `sup_long`（1.0000）作 correction 时，test **1.0000±.0000**、rerun **9.16%**、平均 **7.666M FLOPs/seq**（vs c6-only 8.619M，−11.1%）；用 c6 `jepa_ft`（.9989）作 correction 时，test **.9996±.0008**、rerun 8.73%、**7.630M**（−11.5%，匹配 c6 `jepa_ft`，但未达 .9999）。  
**但正结果有条件**：(i) seed0（c9 最弱 .9853）需 rerun 25.7% → honest avg **9.095M > c6 8.619M**（该 seed 不省）；均值靠 seed1/2 的低 rerun 拉回；(ii) 若用固定 rerun 预算 5%（val 分位阈值，descriptive sweep），3 seeds 均 test **1.0000**、平均 **7.289M**（−15.4%），比“val 上追平 c6”的选 τ 规则更优；(iii) 不测 wall-clock；tiny eager PyTorch 下 FLOPs 节省未必转化为墙钟（见 `jepa_v2.md` §4.3）。

## 1. 设置（与预注册一致）

- **draft c9**：`jepa_v2_ckpt_jepa_hop2_perceiver2_c9_jepa_ft_s{0,1,2}.pt`（test .9853/.9960/1.0000 → **.9938±.0076**）。
- **correction c6**：
  - 主（lead 指定）：`jepa_v2_ckpt_jepa_hop2_perceiver2_c6_jepa_ft_s*.pt`（test 1.0000/.9967/1.0000 → **.9989±.0019**）。
  - 次（c6 最佳）：`jepa_v2_ckpt_perceiver_hop2_perceiver2_c6_sup_long_s*.pt`（test **1.0000±.0000**，3/3）。
- **数据**：val = `gen_data(3000, seed=303)`（未见；选 τ/诊断）；test = `gen_data(3000, seed=202)`（固定 3000；τ 选定后只评一次）。
- **FLOPs/seq**：c9 **6.877M**、c6 **8.619M**、Δ **1.742M**（`jepa_cost.json`：c9 e2e 6,877,184；c6 8,619,008）。
  - **honest two-pass（主）**：`avg = 6.877 + r·8.619`（c9 先跑；rerun 再付整个 c6）→ < c6 需 **r < 20.2%**。
  - **lead delta（乐观）**：`avg_delta = 6.877 + r·1.742`。
- **free 信号**（0 额外 FLOPs，只从 c9 logits 算）：主 **entropy**；次 `maxprob_err = 1−max p`、`margin_neg = −(top1−top2 logit)`；诊断 oracle（真实 c9 错误）。
- **JEPA predictor MSE**：v2 checkpoint **未保存 predictor**；重放 c9 JEPA pre 可恢复 predictor（见 §4 诊断）。但每 example 需 **第二次 masked 前向 3.711M + predictor 前向**，实测每 pattern **5.890M**（K=2 → 11.78M）→ 不是免费信号，**单独就 > c6 8.619M**，不可能在 FLOPs 上优于 c6；故**主方案用 free logit 信号**。

## 2. 主结果（val 选 τ：使 val acc ≥ c6-only val acc 的最大 τ）

**基线（test 3000）**

| 模型 | test acc（mean±sd） | 逐 seed | FLOPs/seq |
|---|---:|---|---:|
| c9 only | .9938 ± .0076 | .9853/.9960/1.0000 | 6.877M |
| c6 `jepa_ft` only | .9989 ± .0019 | 1.0000/.9967/1.0000 | 8.619M |
| c6 `sup_long` only | **1.0000 ± .0000** | 1/1/1 | 8.619M |

**Triage（val-selected τ；test 3000；mean±sd over 3 seeds）**

| 信号 | correction | test acc | 逐 seed | rerun rate（逐 seed） | honest two-pass avg | delta avg | 判定 |
|---|---|---:|---|---|---:|---:|---|
| **entropy（主）** | c6 `sup_long` | **1.0000±.0000** | 1/1/1 | **.0916**（.2573/.0157/.0017） | **7.666M** | 7.037M | **P1 PASS（mean-level）**；per-seed：s0 9.095M（fail FLOPs）/s1 7.012M/s2 6.892M |
| **entropy（主）** | c6 `jepa_ft` | **.9996±.0008** | 1.0000/.9987/1.0000 | .0873（.2573/.0030/.0017） | **7.630M** | 7.029M | **P2 PASS**（匹配 c6 jepa_ft .9989；honest 省 11.5%）；P1 fail（<.9999） |
| maxprob_err | c6 `sup_long` | 1.0000±.0000 | 1/1/1 | .0918（.2587/.0153/.0013） | 7.668M | 7.037M | P1 PASS（同 entropy） |
| maxprob_err | c6 `jepa_ft` | .9992±.0013 | 1.0000/.9977/1.0000 | .0872（.2587/.0017/.0013） | 7.629M | 7.029M | P2 PASS |
| margin_neg | c6 `sup_long` | 1.0000±.0000 | 1/1/1 | .0976（.2773/.0143/.0010） | 7.718M | 7.047M | P1 PASS |
| margin_neg | c6 `jepa_ft` | .9992±.0013 | 1.0000/.9977/1.0000 | .0936（.2773/.0023/.0010） | 7.684M | 7.040M | P2 PASS |

- **P1（test acc ≥.9999 且 honest two-pass < 8.619M）**：c6 `sup_long` + entropy → **PASS（mean-level）**：1.0000，7.666M（−11.1% vs c6）。maxprob/margin 也 PASS（7.668/7.718M）。
- **P2（≥ c6-only acc 且 honest < 8.619M）**：c6 `jepa_ft` + entropy → **PASS**：.9996 ≥ .9989，7.630M（−11.5%）；**但 c6 jepa_ft 本身 .9989 <.9999，所以绝对 .9999 目标对它不可达**（按预注册用“匹配 c6”）。
- **seed 级注意**：seed0（c9 .9853，test 44/3000 错）rerun 25.7% → **9.095M > c6 8.619M**，该 seed 不省；seed1 rerun 1.57% → 7.012M；seed2 rerun 0.17% → 6.892M。**均值 7.666M 由 seed1/2 拉低；2/3 seeds 在 honest 计账下省 FLOPs**。
- **delta 计账（乐观）**：entropy + c6 sup_long 7.037M（−18.4% vs c6）；即使 seed0 也 7.325M < 8.619M（delta 下所有 seed 都省）。→ 若 c9 成本可复用/豁免则更乐观，但 **honest two-pass 才是主判据**。

**逐 seed 细节（entropy，test 3000）**

| seed | c9 acc | c6 jepa_ft acc | c6 sup_long acc | c9 errors | τ（entropy） | rerun | acc（c6 sup_long） | c9-error recall | rerun precision | fixed / harmed | oracle acc / avg |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | .9853 | 1.0000 | 1.0000 | 44 | 0.01281 | 25.73% | 1.0000 | 1.000 | .057 | 44 / 0 | 1.0000 / 7.004M |
| 1 | .9960 | .9967 | 1.0000 | 12 | 0.09080 | 1.57% | 1.0000 | 1.000 | .255 | 12 / 0 | 1.0000 / 6.912M |
| 2 | 1.0000 | 1.0000 | 1.0000 | 0 | 0.18269 | 0.17% | 1.0000 | — | 0 | 0 / 0 | 1.0000 / 6.877M |

- **free 信号质量（AUROC：signal 检测 c9 error）**：entropy test **.994（s0）/.999（s1）**，val .988/.998；maxprob 同；margin .992/.999。seed2 无错误 → NaN。→ **c9 的 logit 不确定性对 c9 错误有极强排序能力**（AUROC ~.99+），是这次正结果的关键；precision 在 seed0 很低（5.7%：为在 val 上追平 1.0 需把 τ 压得很低，rerun 772 个只含 44 个真错）。
- **oracle（完美信号，rerun 恰好 c9 错误）**：avg **6.931M**（7.004/6.912/6.877），acc 1.0000 → 理想上界（比我们的 7.666M 再省 ~0.74M）；差距来自 seed0 低 precision。
- **固定 rerun 预算 sweep（descriptive；entropy + c6 jepa_ft；阈值取 val 分位）**：

| 目标 rerun 预算 | test acc（mean） | 逐 seed acc | test 实际 rerun | honest avg |
|---:|---:|---|---:|---:|
| 0% | .9938 | .9853/.9960/1.0000 | 0% | 6.877M |
| 1% | .9969 | .991/.9997/1.0 | 0.86% | 6.951M |
| 2% | .9988 | .9963/1.0/1.0 | 1.97% | 7.047M |
| **5%** | **1.0000** | **1.0/1.0/1.0** | **4.78%** | **7.289M（−15.4% vs c6）** |
| 10% | 1.0000 | 1/1/1 | 10.39% | 7.773M |
| 20% | 1.0000 | 1/1/1 | 19.97% | 8.598M ≈ c6 |
| 50% | 1.0000 | 1/1/1 | 51.03% | 11.276M |
| 100% | .9989 | 1.0/.9967/1.0 | 100% | 15.496M（c9+c6） |

→ **固定 5% rerun 预算**（val 分位阈值）在 3 seeds 上都达到 test **1.0000**，平均 **7.289M**（−15.4% vs c6）；这比“val 上追平 c6”的选 τ 规则（7.666M）更优，但它是预注册里列为 descriptive 的固定预算策略，**不是主选 τ 规则**。→ 实际部署建议用 **固定预算 5%**（更稳，不依赖 val 上达到 1.0）。

## 3. 判定与解读

- **P1 PASS（mean-level）**：entropy（或 maxprob/margin）+ c6 `sup_long`：test 1.0000，rerun 9.16%，honest avg 7.666M < 8.619M（−11.1%）。**这是“自适应压缩”的正 pilot**：c9 先跑（6.877M），仅对 ~9% 高熵样本补跑 c6，达到 c6 级 1.0000，平均 FLOPs 比纯 c6 低 ~11%。
- **P2 PASS**：entropy + c6 `jepa_ft`：.9996 ≥ c6 jepa_ft .9989，7.630M（−11.5%）；但未达 .9999（c6 jepa_ft 本身只有 .9989，绝对目标不可达）。
- **seed 依赖**：seed0（c9 最弱 .9853）在“val 追平 c6”规则下 rerun 25.7% → honest 9.095M > c6（不省）；其 entropy 对 c9 error 的 AUROC 仍 .994，但阈值需很低（precision 5.7%）。**固定 5% 预算**下 seed0 也 test 1.0000、avg 7.29M → 更稳。→ 结论应写“**mean-level 正 pilot，2/3 seeds honest 省；最差 seed 需固定预算策略才省**”，不写成“所有 seed 都省”。
- **不是“预测误差/重建误差”**：主信号是 **c9 分类 logits 的 entropy**（free），不是 JEPA predictor MSE / 重建误差；原因：predictor 权重未保存，且 predictor MSE 需额外 masked 前向（实测 5.89M/pattern）→ 不免费、成本上不可行（见 §4）。因此本 pilot 证明的是“**free 的分类不确定性可作为有效的 c9→c6 triage 信号**”，不是“JEPA 预测误差可用于 triage”。
- **负结果/边界**：(i) 固定 5% 预算下仍要付 c9 全量 6.877M + 5%×c6；若实际 two-pass kernel/launch 开销使 c9 的 6.877M 不能如 FLOPs 那样便宜（tiny eager PyTorch 常见），wall-clock 未必省——**未测 wall-clock**；(ii) seed0 在 val-选 τ 规则下不省；(iii) c6 jepa_ft 达不到 .9999；(iv) 3 seeds、toy 2-hop、无生成下游；不外推真实 LLM/长序列。

## 4. JEPA predictor MSE 诊断（exploratory）→ **弱信号 + 成本不可行（负）**

**做法**：v2 checkpoint 未保存 predictor；按原 seed 重放 c9 JEPA pre 3000 步（`train_jepa_pre`，确定性）恢复 predictor + EMA target；pre final MSE **逐 seed 复现原值**（.3428/.3430/.3382，与原 c9 jepa_ft run 的 pre_mse 完全一致）→ 重放正确。用 pre-ft compressor（与 predictor 同时训练）计算 per-example predictor MSE（K=2 mask patterns，val/test 各 3000）；再与**部署的 c9 jepa_ft** 的错误对齐（注意：部署模型是 post-ft compressor，predictor 是在 pre-ft compressor 上训练的 → 信号对齐本身有 mismatch，见下）。

**结果（`jepa_adaptive_predictor_analysis.json`）**

| seed | AUROC（predictor MSE → c9 error）val / test | MSE 均值：c9 对 / c9 错（val） | MSE 均值：c9 对 / c9 错（test） | 选 τ 后 test rerun（c6 jepa_ft / c6 sup_long） | test acc（c6 jepa_ft / c6 sup_long） | 含信号成本 avg（two-pass；c6 jepa_ft） |
|---:|---|---|---|---|---|---:|
| 0 | .526 / .518 | .3472 / .3613 | .3456 / .3546 | 97.0% / 97.0% | .9990 / .9990 | **27.02M** |
| 1 | .550 / .678 | .3476 / .3626 | .3481 / .4255 | 54.4% / 98.6% | .9977 / 1.0000 | **23.35M / 27.16M** |
| 2 | NaN（无错误） | .3461 / — | .3424 / — | 0% / 0% | 1.0000 / 1.0000 | 18.66M（含信号） |

- **信号质量弱**：AUROC val 均值 **.538**、test 均值 **.598**（seed0 .518、seed1 .678；seed2 无错误）→ predictor MSE 对 c9 错误仅略高于随机；正确/错误样本 MSE 分布高度重叠。
- **成本不可行**：每 example 每 pattern 额外 **5.890M FLOPs**（masked c9 前端前向 + predictor 前向；实测 `FlopCounterMode`）；K=2 → **11.78M**。triage 总成本 = c9 6.877M + 信号 11.78M + r·8.619M ≥ **18.66M**（即使 r=0）→ 远高于 c6-only 8.619M（约 2.2×）。**即使 predictor MSE 是完美信号也不可能省 FLOPs**。
- **结论**：**JEPA predictor MSE 不能作为 c9→c6 的便宜 triage 信号**（弱相关 + 成本 11.78M > c6−c9 差 1.742M，甚至 > c6 本身）。这是对 lead 提议的“用 JEPA 预测误差 triage”的**负诊断**；本 pilot 的正结果来自 **free 的 c9 logit entropy**。可能原因：(i) predictor 在 pre-ft compressor 上训练，而部署 c9 是 post-ft（mismatch）；(ii) predictor MSE 是 latent 回归误差，与分类错误并不一致；(iii) c9 的错误少（~0.6%），回归误差的排序能力弱。未尝试“在 post-ft compressor 上重训 predictor”或“用 classifier 隐藏态训练 error head”——若要做，应作为新的便宜信号设计（且需控制成本 <1.742M）。

## 5. 文件

- 预注册：`arch_test/jepa_adaptive_prereg.md`；报告：本文件。
- 脚本：`arch_test/jepa_adaptive.py`（`--mode main|predictor|all`）、`arch_test/jepa_adaptive_pred_analyze.py`（predictor-MSE 分析）。
- 结果：`arch_test/jepa_adaptive.json`（逐 seed/信号/阈值/选 τ/固定预算 sweep/oracle）、`jepa_adaptive.log`、`jepa_adaptive_console.log`；predictor 诊断：`jepa_adaptive_predictor.json`、`jepa_adaptive_predictor_analysis.json`、`jepa_adaptive_pred_c9_s{0,1,2}.pt`。
- 未修改 `jepa_v2.md` / `jepa_v3.md` 或其他 R25 文件。

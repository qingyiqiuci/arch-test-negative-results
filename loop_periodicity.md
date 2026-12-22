# Loop 周期性与随机圈数训练：toy proxy 诊断报告

> 2026-12-21。RTX 5080 16GB；PyTorch 2.9.1+cu128。
> **性质**：对用户“随机采样圈数训练 + 每圈 logit lens + ‖h(t+1)−h(t)‖ + 周期相似度”验证方案的受控 proxy；不是用户完整架构，不是 AGI 证据。

## 0. 一句话

在“迭代模 11 仿射映射、n=6 步”的小型 looped MoE Transformer 上，**随机圈数 K∼U{6..10} 训练 3 seeds** 得到：准确率 **K=1 18.9% → K=2 66.4% → K=3 96.3% → K=4 99.94% → K=5..10 100%**；最佳圈 **K=5**（首个 3/3 seed 都 100%；K=4 已 99.94%）；之后完全平整 **无震荡**。**周期长度：未检出**（period-2/3 精确比例均 0；centered state cosine lag1..5 = +0.850,+0.529,+0.106,−0.391,−0.850 单调衰减）。**固定 K=6 对照也平稳**（K=4 起 100%），本 proxy 没有复现 training-loop phase-locking。MoE 路由确实持续抖动（entropy 0.93→1.24，相邻圈切换率 29%→43%，仅 15.3% 样本 10 圈路由恒定），但输出/隐状态早已收敛——**路由抖动与输出解耦**。

## 1. 任务与模型

- 输入 `[x0, a, b, n, SEP]`，目标 `f^n(x0) mod 11`，`f(x)=(a*x+b) mod 11`，**固定 n=6**；答案 0..10。必须迭代 6 次。
- 小型 Transformer：token emb + learned pos emb → **1 个共享 block 循环 K 次**（causal attn 4 头 + 4-expert top-1 MoE；d=192，d_ff=256）→ final RMSNorm + linear head 输出 11 类；无 per-loop step embedding（主实验）。约 0.5M 参数。
- 训练：每个样本独立采样 **K∼U{6..10}**（全部 ≥ n，目标可达；固定难度只随机圈数）；loss 加在“该样本采样 K 的那一圈”的 logit-lens 输出上；辅助 load-balance loss 0.02；1800 步，bs=128，lr 1.5e-3 cosine，AdamW；3 seeds。
- 对照：fixed-K=6 训练（其余相同）；另做 2 seeds 的 learned step-embedding 对照。
- 评估：train 分布 590 题（见局限：held-out 是 OOD）；跑满 Kmax=10 圈，每圈把 SEP 位置残差流 `h_k` 经 final norm + head 读出（logit lens）；记录每圈 acc/NLL/entropy/top1p、hidden step、lag 余弦、MoE route。

## 2. 质量 vs 圈数（train，3 seeds 均值±sd）

random-K：

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | .189±.009 | .664±.042 | .963±.011 | .9994±.0010 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| NLL | 4.475 | 1.269 | .121 | .003 | .000 | .000 | .000 | .000 | .000 | .000 |
| top1p | .718 | .834 | .958 | .998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

- **最佳圈 = K=5**；逐 seed argmax = 5 / 4 / 4；K=4 已经 99.94%；**K≥5 平整**（post-6 range 0.0pp，K=5→10 0.0pp）。
- 通过标准（质量随圈数单调或平稳、不震荡）：**通过（仅此 proxy）**。

fixed-K=6 对照：

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | .205 | .635 | .966 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | .9994 |

逐 seed 最佳 K=4/4/4；**没有 phase-locking**。learned step-embedding（2 seeds）同样 rand/fixed 都在 K=4 到 100% 后平稳。

## 3. 周期诊断

### 3.1 符号层（top-1 输出序列）

- `exact_period_2_nonconstant` = **0%**；`exact_period_3` = **0%**；`last4_alternating` = **0%**。
- 相邻圈 top-1 切换率 **11.1%**；每条样本平均不同 top-1 符号数 **1.99**；最长同符号 run 平均 **8.8/10** 步。
- 即：K=4 以后输出符号基本冻结，没有 2/3/4 周期。

### 3.2 隐状态层（SEP 残差流 h_k，3 seeds 均值）

| lag τ | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `cos(h_k,h_{k+τ})` | .964 | .907 | .847 | .782 | .709 |
| **centered** `cos(h_k−mean,h_{k+τ}−mean)` | **.850** | **.529** | **.106** | **−.391** | **−.850** |
| delta-direction `cos(Δ_k,Δ_{k+τ})` | .884 | .827 | .746 | .660 | .570 |

- centered cosine 单调衰减，无回升到 +1 的 lag → **收敛到不动点，不是周期轨道**。
- 相对步长 `‖h_{k+1}−h_k‖/‖h_k‖` = **0.864 → 0.593 → 0.409 → 0.292 → 0.220 → 0.173 → 0.143 → 0.121 → 0.106**（单调下降）；绝对步长 20.8→13.1；相邻 cosine .815→.998。
- FFT（10 圈均值曲线，去均值）：step norm 的能量 57.7% 在最低频 trend，**period-2 bin 仅 9.3%**；entropy/top1p 的 trend 46.8% / 46.6%，**period-2 bin 5.8% / 5.5%**。ACF（lag1..5）如 entropy：0.486, 0.068, −0.077, −0.116, −0.145（单调衰减）。
- **检测器阳性对照**（`detector_sanity.py`）：合成 period-2 给 centered cosine **−1.000, +1.000, −1.000, +1.000, −1.000**，exact period-2 86.7%；period-3 给 lag3=+1.000，exact period-3 81.3%；convergent 给 .775,.498,.143,−.002,−.202。说明检测器对 2/3 周期是灵敏的，“未检出”不是失灵。

### 3.3 路由层：存在抖动，但与输出解耦

| 圈 k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| route entropy (nats) | .93 | .78 | .84 | .96 | 1.05 | 1.12 | 1.17 | 1.20 | 1.22 | 1.24 |
| 相邻圈 expert 切换率 | .29 | .22 | .22 | .26 | .28 | .33 | .37 | .39 | .43 | — |

- 4 experts 使用率约 24/23/29/24%；**全 10 圈恒定同一 expert 的样本仅 15.3%**；exact route period-2 **0%**；route entropy 随圈数**上升**。
- 同时 top-1 输出已冻结、hidden 已收敛。→ 本 proxy 中 **路由抖动没有造成输出周期**；若真实模型里两者同时出现，需要检查 hidden state 是否本身周期，不能把相关性当原因。

### 3.4 补充：周期-2 任务 pilot

`f(x)=c−x (mod 11)`（天然 period 2），n=5，random-K∈{5..10}，1 seed，101 训练样本：train logit-lens 准确率 K=1 44.6% → K=2 91.1% → K=3 100%，保持到 K=10；exact period-2 = 0%。随机 K 下模型学会停在目标上，而不是跟着任务周期继续翻转。该 pilot held-out 20 题是 OOD（0/20），仅用于说明“没出现符号周期”。

## 4. 判断：符号震荡、phase-locking、还是路由抖动？

在这个受控 proxy：
- **不是符号震荡**：top-1 序列、exact period-2/3 都为 0，状态单调收敛。
- **没有训练圈数 phase-locking**：fixed-K=6 在 K=4..9 都是 100%、K=10 99.94%，与 random-K 基本一致；加 learned step embedding 后也相同。
- **路由抖动存在，但输出已稳定**：路由翻转率随圈数上升，却与 top-1 输出冻结解耦。
- 所以若真实 loop 模型出现质量周期，优先查：① hidden/KV 是否真的周期（centered cosine lag2≈+1 或 lag1≈−1）；② 是否只在训练过的 K 附近好（尤其有 learned step embedding / per-loop gate / 自适应停机时）；③ 路由翻转是否和 hidden 周期同步；④ 任务/状态本身是否周期或不收敛。**“loop 权重共享”本身在本 proxy 中不导致周期**。

## 5. 限制（诚实）

- **记忆型 toy**：同一 590 个训练样本，K=4 就 100%；held-out 400 新样本准确率≈chance（random 5.8→13.3%，fixed 7.6→13.7%）。所以只对“拟合该分布的 loop 状态动力学”有效，**不是学会了模 11 算法**，更不能外推到真实 LLM。
- 只测 n=6 / K∈{6..10} 的充分圈数；未测欠圈数（K<n）、多难度统一模型；`K∈{1..10}` 的欠圈数 pilot 不收敛（loss≈2.0），未作主结果。
- 1 个 block、d=192、4 experts top-1；非用户完整架构；无 per-loop KV 增长、无自适应停机、无每圈不同有效参数。
- 未测下游信息保留；只测输出与状态几何。
- fixed-K 在 K=4 已收敛，所以没机会展示 overshoot；这不排除在**非收敛任务**上 fixed-K 会 phase-lock。直接检验建议：在实际 loop 里加 learned step embedding/per-loop gating，比较 fixed-K vs random-K。

## 6. 文件

- `arch_test/loop_periodicity.py`（训练/评估/指标），`arch_test/analyze_loop.py`（聚合）
- `arch_test/loop_periodicity_runs.json`：6 个正式 runs（rand/fixed × seeds 0,1,2，1800 步；含 train 与 test）
- `arch_test/loop_periodicity.json`：聚合（eval_train 与 eval 两套）
- `arch_test/loop_periodicity_final.log`
- `arch_test/stepemb_n6_runs.json` / `stepemb_n6_summary.json`：learned step-embedding 对照（2 seeds）
- `arch_test/neg5_runs.json`：周期-2 任务 pilot
- `arch_test/detector_sanity.py` / `detector_sanity.json`：检测器阳性对照
- 总报告：`arch_test/ARCH_TEST_REPORT.md`

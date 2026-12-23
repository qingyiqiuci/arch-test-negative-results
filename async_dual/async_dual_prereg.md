# 预注册：`async_dual` —— 真正的异步双流闭环（Fast Actor + Slow Thinker，双向通信 + 跨深度状态）

> **写定时间**：2026-12-23 20:47（Asia/Shanghai；**先于任何 pilot/训练/GPU 运行**）。
> **新实验目录**：`E:\file\ai\survive\async_dual\`。**不改** `arch_test` / `arch_test-negative-results` 旧结果和旧 ckpt。
> **背景**：`ROUND25_REPORT.md §9` / `moe_multiexit` 已给出负向边界：单次前向挂多出口 + CUDA streams 不是真正的异步认知（stream 零增益，fused 只提前首输出/行动、总 wall 持平）。`agi/FINAL_SYNTHESIS.md §4` 的 **CONCURRENT（共享主干异步 Actor/Thinker）** 是原始构想中唯一未验证项。本实验只验证该核心闭环，不做 sparse kernel / 多出口吞吐修补。
> **性质**：toy/受控在线环境 + 极小神经网络；**不宣称真实 LLM/AGI**。按用户（委托方）2026-12-23 20:44 的任务书执行。

---

## 0. 一句话假设（H1–H3）

在实时、双时间尺度、隐藏规则动态切换的闭环任务中，**同时运行、独立进度、双向通信的 Fast Actor + Slow Thinker（`T1_async_bidir`）**，在同参数量/同预算口径下，闭环总分显著高于（a）纯反应快流 `B0_reactive`、（b）同步停下思考 `B1_sync_think`；且（c）**双向通信缺一不可**（去掉任一方向都会退化）；且（d）`T1` 的 Actor 单 tick 响应延迟不被 Thinker 阻塞，而 `B1` 在思考触发时出现约 `D×` 延迟尖峰。

---

## 1. 环境（双时间尺度在线任务；可完全复现、解析可算）

### 1.1 时间尺度与事件
- Episode 长度 `T = 128` ticks；`K = 24` ticks 为一个全局模式段（段起点 `0,24,48,72,96,120`；即 episode 内有 **5 次模式切换**，初始模式在 `t=0` 随机；每次切换 `g' ∈ {0,1,2,3}\{g}` 均匀）。
- 慢时间尺度：隐藏全局模式 `g_t ∈ {0,1,2,3}`，段内恒定、段间切换。
- 快时间尺度：每 tick 到达局部观测 `o_t = (f_t, y_t)`：
  - `f_t ∈ {0,1}` 均匀：**fast cue**；`fast action = f_t`（2 类，反应式即可 100% 解）。
  - `y_t = (g_t + n_t) mod 4`，`n_t ∈ {0,1}` 独立均匀（每 tick 重新加噪）；**单 tick `y_t` 只把 `g_t` 限定在 `{y_t, y_t−1}` 两个候选**；多 tick 取交集才能确定 `g_t`。
- **动作**：每 tick Actor 必须输出 `a_t = (a_fast ∈ {0,1}, a_slow ∈ {0,1,2,3})`；硬截止 = 当前 tick；**若因思考停顿而错过 tick，则该 tick 无动作、得分 0**（不接受复用旧动作）。
- **每 tick 奖励/总分**（闭环主指标）：
  `r_t = 0.30 · 1[a_fast == f_t] + 0.70 · 1[a_slow == g_t]`；
  `score = mean_t r_t`（test episodes）。
  - 同时记录：`fast_acc`、`slow_acc`、`both_acc = P(a_fast==f_t 且 a_slow==g_t)`、`missed_ticks`、`stale_ticks`（看各变体质量结构）。

### 1.2 三条精确/解析基线（先算，不等训练）
1. **B0 reactive 解析上限**：只依赖当前 `o_t=(f_t,y_t)`。`fast` 可 1.0；`slow` 由单 tick `y_t` 后验 `g∈{y_t, y_t−1}` 各 1/2 → 最优 `slow_acc = 0.5`；故
   **`B0_reactive* = 0.30·1.0 + 0.70·0.5 = 0.65 < 0.70`**（严格解析上限；任意 reactive 函数不可能超过）。
2. **Oracle**（已知 `g_t` 与 `f_t`、零延迟）：`fast=1.0, slow=1.0 → 1.00 > 0.95`。
3. **B1_sync_think 延迟代价**：每次思考触发暂停 `D=8` ticks；`K=24` 段内共 `D/K=1/3` ticks 无动作 → 即使思考后 slow 完美，**上界 `B1* = (K−D)/K · 1.0 + (D/K)·0 = 16/24 = 0.667`**；相对 Oracle 损失 ≥33.3pp，且损失来自真实“停下思考”的漏 tick。

> 结论：环境难度落在目标区间（B0 < 0.70，Oracle > 0.95，B1 有明显延迟代价）；解析上限已写入，Phase 0 只做经验确认。

### 1.3 证据/反馈语义
- 每 tick 动作后，环境返回 `r_fast,r_slow`（或统一 `r_t`）与 `slow_correct`；**Actor 的反馈/惊奇消息**定义为
  `m_{A→T,t} = [onehot(y_t,4), r_slow,t, surprise_t] ∈ R^6`，其中 `r_slow=1[a_slow==g_t]`，`surprise=1−r_slow`（由 Actor 观察到的结果/惊奇写邮箱）。
  - 说明：Actor 自己不做跨 tick 信念维护；“看到 `y_t` 并转交 + 结果惊奇”是它的反馈职责；只有 Thinker 维护状态序列/历史并推导 `g`。
- **Thinker→Actor 指导消息**：`m_{T→A,k} = belief_k ∈ R^4`（对 `g` 的 logits；或等价的 softmax 概率；实现中固定为 logits 4 维）；Actor 将最新 guidance 与当前 `o_t` 拼接后输出动作。

---

## 2. 架构与公平对照

### 2.1 共享模块（T1 / B1 / B2a / B2b 完全相同参数量；B0 独立对齐）
- **Fast Actor** `A_θ`：MLP；输入 `[onehot(f_t,2), onehot(y_t,4), guidance(4)]`（10 维；guidance 缺失/消融时填 0）；hidden `H_a`；输出 `fast_logits(2)` + `slow_logits(4)`。每 tick 1 次前向。
- **Slow Thinker** `T_φ`：每 `D=8` ticks 完成一轮深度推理（T1/B2a/B2b）；或仅在切换触发时（B1）。
  - 邮箱窗：最近 `D` 条 `m_{A→T}`，flatten `D×6=48` 维。
  - 编码 `h_cur = MLP_enc(窗口)` → `H_s`；
  - **跨深度/跨历史状态**：维护不断增长的状态序列 `[S_1,...,S_{k-1}]`（`S_j∈R^{H_s}`，每轮 append 新状态 `S_k`）；**Depth/History Attention**：`q=W_q h_cur`，`K,V = W_k S_{1:k-1}, W_v S_{1:k-1}`（无历史时 context=0），`h_att = LayerNorm(h_cur + W_o(attn))`；
  - 新状态 `S_k = tanh(W_s [h_att, S_{k-1}] + b)`（首轮 `S_0=0`）；append 到状态序列；`belief_k = W_b S_k`（4 维 logits）；把 `belief_k` 写入 `m_{T→A}` 邮箱（下一 tick 起 Actor 使用）。
  - 状态序列在 episode 内持续增长（`k ≤ T/D`）；跨 episode 清零；**不做 BPTT 跨轮反传**（每轮 detach 历史状态，仅当前轮参数梯度；状态本身仍随轮更新）。
- **消息缺失/消融**：
  - `B2a_think2act_only`：**Actor 不向 Thinker 发送反馈/惊奇**；Thinker 只能看到**滞后 `L=D=8` ticks 的旧消息**（即窗口为 `m_{t-L-D:t-L}`；等价于滞后/稀疏观测；深度推理仍运行，但信息滞后 8 ticks；T→A 仍保留）。`A→T` 方向缺；`T→A` 存在。
  - `B2b_act2think_only`：`A→T` 完整；Thinker 更新状态/信念；但 **`m_{T→A}=0`（Thinker 不回传调制 Actor）**。
  - `T1_async_bidir`：双向完整；Thinker 慢节拍独立运行，不阻塞 Actor。
- **B1_sync_think**：与 T1 相同 `A_θ,T_φ` 参数/结构；但**同步停等**：在每次模式切换触发（`t=24,48,72,96,120`）时，Actor 暂停 `D=8` ticks，Thinker 在这 `D` ticks 内读取新观测 `y_t` 做一轮推理（等价于 T1 的一轮窗口），完成后把 guidance 写回，Actor 才恢复；暂停的 `D` ticks 无动作、得分 0；其余 ticks Actor 正常（用最新 guidance）。
  - 注：B1 的 Thinker 在暂停期间直接读观测（信息量不少于 T1 的反馈消息），因此是**偏强**的同步基线；其损失只来自真实停等/漏 tick。
- **B0_reactive**：纯反应快流，**无 Thinker、无历史/状态、无 guidance**；仅当前 `o_t` 一次前向。为 **参数量与 active FLOPs 双重对齐**，B0 实现为 **reactive top-1 MoE MLP**：`E=8` 个同构小 expert（每个 `Linear(6,H0)→ReLU→Linear(H0,6)`）+ gate `Linear(6,E)` top-1；输入仅 `[f_t,y_t]` 6 维，无状态/无历史。其函数类仍严格 reactive（所有 expert 只看当前 `o_t`；解析上限 0.65 不变）；通过选择 `H0,E` 使总参数 ≈ T1 总参数、每 tick active FLOPs ≈ T1 每 tick FLOPs（Actor + Thinker/D）；不足部分用透明的 `param_pad`（未使用参数向量，不计 FLOPs）精确补齐；记录原始/补齐后 params 与 FLOPs。**若实现复杂度超时，退化为 wider reactive MLP + param_pad，并标注 active FLOPs 更高（对 B0 更有利）**。
- **可选的 T2_shared_vs_split（加分项，H1–H3 通过后再做）**：Actor/Thinker 共享主干参数 vs 分离；若时间不足，明确标“未做”，不冒充。

### 2.2 参数/算力预算
- `T1/B1/B2a/B2b` 共享同一 `A_θ,T_φ` 初始化/结构；**总参数量逐字节相同**（同一模型类的不同调度/通信开关；同一 seed 下参数形状一致）。训练相互独立。
- `H_a,H_s,H_t` 等由实现选定（例如 `H_a=48,H_t=64,H_s=32`；实现可调，但 prereg 写定后所有变体一致；最终记录精确值）。B0 按 §2.1 对齐到 `|params(B0)−params(T1)|/params(T1) ≤ 0.5%`，且报告 active FLOPs/tick（对齐目标 `FLOPs(B0) ≈ FLOPs(T1)`，偏差 ≤10% 或如实标注）；如实报告。
- **每 tick 逻辑算力**：T1 = Actor 每 tick + Thinker 每 D ticks 摊薄；B1 = 非暂停 ticks 的 Actor + 每 K ticks 一轮 D-step Thinker（实际 FLOPs 较低，因漏 1/3 ticks；记录）；B2a/B2b = 与 T1 相同；B0 = 每 tick reactive 前向。用 `FlopCounterMode`/手算记录 per-tick、per-episode 与训练/推理 FLOPs。
- 记录 `params`、`flops_per_tick`、`flops_per_episode`、`train_seconds`（仅附注）、`wall`（独立 bench）。

---

## 3. 训练与评估协议

- **数据**：在线 episodes，`T=128,K=24`；训练 sees 固定 seed range；监督信号 = oracle `fast=f_t`、`slow=g_t`；`B0` 用相同数据。训练样本数/步数/优化器/学习率/批大小/3 seeds 全部固定并在报告中写定（实现先 pilot 定训练步数，**Phase 1 所有变体相同预算**）。
- **训练目标**（所有变体相同监督口径，仅输入/调度不同）：
  - `L = CE_fast(a_fast; f) + CE_slow(a_slow; g) + λ·CE_belief(belief; g_window)`（Thinker 的 belief 用其窗口对应模式 `g` 监督；T1/B1/B2a/B2b 同；`B0` 无 belief 项；λ=0.5 先定，pilot 调一次并记录）。
  - B1 只在非暂停 ticks 计 Actor loss；暂停 ticks 无动作（loss 0）；Thinker belief 用暂停期观测窗口对应的 `g` 监督。
  - B2a 的 Thinker 输入窗口为滞后 8 ticks 的旧消息，belief 监督其窗口所属的旧 `g`（符合“只看滞后观测”）。
  - Actor 的 `a_slow` 由 `slow_logits` 的 argmax；`r_slow`/`surprise` 输入消息为离散量（eval 用实际；训练用 teacher-forced 动作或实际预测——实现固定为**实际预测**，不引入泄露）。
- **Phase 0（Sanity Gate，≤15 分钟；单 seed 快速 smoke）**：
  - 先跑解析上限枚举/解析式（无需训练）：B0*=.65、Oracle=1.0、B1*=.667；
  - 训练/eval 一个 seed：B0、B1、T1（可加 B2a/B2b 快速）闭环；
  - **通过门槛**：B0 经验 score <0.70；Oracle 1.0（或实测 >0.95）；B1 明显体现延迟代价（B1 相对 T1 低 ≥3pp，且暂停/漏 tick 结构出现；B1 经验 score ≤0.70）；T1 未出现退化（> B0，且明显 > B1 或接近）；训练/推理无 NaN/泄漏/错位。
  - 若任务太简单/太难/不收敛：**允许调环境难度参数 `p/权重/K/D` 或训练步数，但必须在 `async_dual_prereg.md` §P 和最终报告记录“Phase 0 调整”及原因**；H1–H3 判据不放宽。若调不动，如实停/报负结果，不硬凑。
- **Phase 1（主实验，3 seeds：0,1,2）**：
  - 5 个必需变体：`B0_reactive`、`B1_sync_think`、`B2a_think2act_only`、`B2b_act2think_only`、`T1_async_bidir`；每个 3 seeds → 15 runs。
  - 测试集：独立 episodes（例如 1000 episodes；与训练 seed 不同；固定）；闭环逐 tick，记录 score/fast_acc/slow_acc/both_acc/missed/stale。
  - 汇总 mean±sd、逐 seed；**不做事后挑 seed**。
- **H1–H3 判定（预注册；不改）**：
  - **H1 闭环胜出**：**3/3 seeds** 上 `T1` 的闭环 `score` 同时严格高于 `B0` 与 `B1`；且 **mean(T1−B0) ≥ 5pp 且 mean(T1−B1) ≥ 5pp**。→ PASS；否则 FAIL/部分。
  - **H2 双向必要**：**3/3 seeds** 上 `T1 > B2a` 且 `T1 > B2b`（闭环 score；均值幅度一并报告；若某 seed 不满足则 FAIL，不宣称）。
  - **H3 真实低延迟**：独占 GPU 计时，`shared_gpu=False`；`T1` 的 Actor 单 tick 响应延迟与 `B0` 同量级（**p50(T1) ≤ 1.5×p50(B0)，p95(T1) ≤ 2.0×p95(B0)**；且无 `D×` 级停顿）；`B1` 在思考触发时的响应延迟出现约 `D×` 尖峰（**p50(B1_trigger) ≥ 4×p50(B0)**，并报告 vs T1）；若实测不满足则 H3 FAIL，如实报。
  - 补充：记录 `T1` Thinker 是否在独立 stream 上真正并发/是否滞后；若 GPU 串行化导致 T1 Actor 延迟升高，如实归因，不宣称“真并发”。
- **负结果/边界纪律**：任何 FAIL 或异常（如 B2a 未退化、B1 未体现延迟、B0≥.70、H3 不达标）必须保留在 `async_dual_summary.md` 和 `async_dual_verify.py` 的判定中；不修改原始 JSON；预注册后不放宽阈值。

---

## 4. Phase 0 预检记录（待运行后回填 §P）

- 解析：B0* = .65 (<.70)；Oracle=1.00 (>.95)；B1* = .6667；T1 预算上界（慢流在切换后最多丢 D ticks、快流保留）≈ (K−D)/K·1 + D/K·0.30 = .767（若 Thinker 能即时更新）；B2a/B2b 预期 ≈.65（actor 仍可用当前 y）；具体以训练结果为准。
- Phase 0 单 seed 结果、是否调参、最终冻结配置：**见文末 §P（运行后补）**。

---

## 5. 交付物与验收

- `async_dual.py`（环境/模型/训练/评估/CLI；可复现）；`async_dual_bench.py`（独占 GPU 延迟/异步 trace）；`async_dual_verify.py` + `.json/.log`（独立核验全项 PASS）；`async_dual_runs.json`（15 runs 原始）；`async_dual_bench.json`；`async_dual_summary.md`（数字表+H1–H3 判定+负结果+边界）。
- `async_dual_prereg.md`（本文件，含 §P）；`async_dual_pilot.*`（Phase 0）；`async_dual.log`。
- 参数量/FLOPs：`async_dual_flops.json`（或 runs 内记录）；核验 `|params(B0)−params(T1)|/params(T1) ≤ 0.5%`；B1/B2a/B2b/T1 params 完全一致；记录 FLOPs/独占墙钟/`shared_gpu`。
- 保持旧仓库/旧结果不动；最后按 lead 要求同步并汇报（不自行 push，除 lead 明确指示）。

---

## 6. 与长期目标的关系（只作定位，不作外推）

- 本实验只检验 **CONCURRENT 最小闭环**：独立进度 + 双向通信 + 跨轮状态/Depth Attention 是否比“纯反应”和“停下思考”更好；以及“Actor 不被 Thinker 阻塞”的真实延迟属性。
- **不是**真实 LLM、不是完整持续认知型 AI、不是多卡/serving、不是真实工具/视觉/自主目标；不宣称 AGI。
- 若 H1/H2/H3 全过：给出“真正异步双流闭环”的首个受控正证据；若不过：如实记录边界，不把“单次前向多出口/stream”旧负结果洗成正结果。

---

## §P Phase 0 Sanity Gate 与冻结记录（2026-12-23 21:10，post-fix）

> 本节为 Phase 0 运行后回填；预注册正文 §0–§6 未因结果修改。运行时间线：20:47 写定 prereg；20:55–21:05 实现 `async_dual.py`；21:07 首轮 pilot（pre-detach）完成；21:08–21:09 修 BPTT detach / gate 符号 / flops 注释；21:09–21:10 重跑正式 pilot（post-fix，PASS 8/8）；21:10 起 Phase 1。旧 pre-detach pilot 留档 `async_dual_pilot_pre_detach.*`（旧 ckpt 名带 `_pre_detach`），**不作正式 Phase 0/1 证据**。

### P.1 解析/理想参考（`async_dual_analytic.py/.json`；Bayes ideal 为 5000 episodes 模拟）
- **B0_reactive 解析上限**：`0.30·1 + 0.70·0.5 = 0.65 < 0.70`（单 tick `y∈{y,y−1}` 各半；B0 严格只看当前 `o_t`）。
- **Oracle**：`1.00 > 0.95`（test 1000 实测 1.0000）。
- **B1_sync_think**：周期公式 `(K−D)/K = 16/24 = 0.6667`（仅 per-segment 公式）；**T=128 实际 5 个 trigger → 40 paused ticks → 绝对 fast cap `88/128 = 0.6875`**；再计入 blocks 0–2 无 guidance（slow 先验/单 tick）与 pause 后 Bayesian slow≈.9963，**schedule-aware ideal ≈ .6219**；实测 .6235，吻合。
- **T1 参考**：仅用 belief（stale 时不用当前 y）的 Bayes 模拟 T1≈.7462；**Actor 同时用当前 y + stale guidance 的最优上界**（dual-runner 解析）T1≈.8688、B2a≈.7594、B2b≈.65；T1 实测 .8334；B2b 实测 .6510≈B0 .6516（T→A=0 后回到 reactive）。
- 说明：以上理想值为参考/上界，**不是达标线**；H1/H2/H3 判据以 §3 为准。

### P.2 首轮 pilot（pre-detach）与修正
- 21:07 首轮 5 变体 seed0（400 步）：T1 .8328 / B0 .6516 / B1 .6234 / B2a .6929 / B2b .6510；gate 仅因 `T1−B1` 符号写反显示 FAIL。
- 独立审计（dual-auditor）发现：`Thinker.forward`/`forward_episodes` 未 detach `history`/`state_k` → **跨轮 BPTT，违反 §2.1**（docstring 声称 detached 但代码未 detach；各 Thinker 变体同受，比较仍内部公平，但不能带病进 Phase1）。
- 修正：`Thinker.forward` 内 `hist = history.detach()`、`prev_in = state_k.detach()`；返回的 `history_new` 仍由当前轮 `s_k` 组成（`s_k` 对当前轮参数可导，供当前轮梯度；下一轮再 detach）→ 每轮只对当前轮参数反传，无跨轮 BPTT；state 仍跨轮递推/历史仍增长。gate 改 `T1−B1 ≥ +3pp`；flops 旧注释更新为 E=5/H0=172/pad=1165；旧 pilot 留档。
- 修正后正式 pilot（post-fix）与 pre-detach 几乎一致（≤0.2pp），说明 BPTT 不是本任务结果来源；正式结果只用 post-fix。

### P.3 正式 Phase 0（post-fix；seed0，400 步，test 1000 episodes）
| variant | score | fast_acc | slow_acc | both_acc | missed | stale | noguide | outdated | belief_acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_reactive | 0.6516 | 1.0000 | 0.5023 | 0.5023 | 0 | 0 | 0 | 0 | — |
| B1_sync_think | 0.6235 | 0.6875 | 0.5960 | 0.5960 | 40 | 24 | 24 | 0 | 0.9980 |
| B2a_think2act_only | 0.6909 | 1.0000 | 0.5585 | 0.5585 | 0 | 88 | 16 | 72 | 0.9985 |
| B2b_act2think_only | 0.6510 | 1.0000 | 0.5015 | 0.5015 | 0 | 128 | 128 | 0 | 0.9985 |
| **T1_async_bidir** | **0.8334** | 1.0000 | 0.7621 | 0.7621 | 0 | 48 | 8 | 40 | 0.9985 |

- **Gate 8/8 PASS**：B0 .6516<.70；Oracle 1.0>.95；B1 .6235≤.70 且 missed=40；T1 missed=0；T1>B0（+18.18pp）；T1−B1=+20.99pp≥3pp；所有指标 finite。
- **分方向余量（pilot，仅 sanity）**：T1−B2a=+14.25pp；T1−B2b=+18.24pp。
- 结论：任务难度与信号均落在 target 区间；**不调环境参数、不调超参迭代**。

### P.4 冻结配置（Phase 1 与 formal pilot 相同；不做 per-variant 调参）
- 环境：`T=128,K=24,D=8`；`g∈{0..3}` 段内恒定、5 次切换；`f_t∈{0,1}`；`y_t=(g_t+n_t) mod 4, n_t∈{0,1}`；`score=0.30·fast+0.70·slow`；B1 pause blocks `{3,6,9,12,15}`（40 ticks）。
- 模型：Actor `H_A=48`；Thinker `H_T=64,H_S=32`；B0 reactive top-1 MoE `E=5,H0=172,param_pad=1165`（raw 11245 + pad 1165 = **12410 == T1 参数精确相等**）；B0 active FLOPs 4371/tick vs T1 4574.5/tick（**95.6%，−4.4%**；B0 略低，如实记录）；B1 avg 1998.3/tick（暂停无计算）。
- 训练（全部变体同预算）：`steps=400`，`batch=128`，AdamW `lr=1.5e-3`，`wd=.01`，`grad_clip=1.0`，warmup 20 linear，cosine→0.05×；`loss=CE_fast+CE_slow+0.5·CE_belief`；`data_seed_base=20261223, stride=10000, seed∈{0,1,2}`；测试 `1000 episodes, seed_base=700000`；dev `256, seed_base=800000`。训练数据与 test seeds 不相交。
- **Phase 1**：5 变体×3 seeds=15 runs，同一冻结配置；`async_dual_runs.json`、`async_dual_flops.json`、`async_dual_final.log`。
- 备注：首轮 pilot 的 BPTT 未 detach 是**实现 bug**，已修并重跑；H1/H2 判据、阈值未改；B0 的 E/H0/pad 与 B1 三口径为 Phase 0 冻结/记录项，不是结果后调参。

### P.5 H3 测量口径补充与预注册判定（2026-12-23 21:20；审计后更正）

- 首次正式 bench（21:16，**`async_dual_bench.*` 原样保留**）只测了 **compute-only**：`T1` Actor p50 .349ms vs `B0` .971ms（0.36×，≤1.5× PASS）；p95 .773 vs 2.012（0.38×，≤2.0× PASS）；T1 无 D× 停顿（max 1.396ms <8×.971）；但 **B1 trigger compute-only p50 .674ms vs B0 .971ms = 0.69× → 按 prereg ≥4× 阈值 FAIL**。原因：B1 的逻辑代价是**暂停 D=8 个 ticks、漏 40 个 tick**；compute-only 只算 Thinker round+actor 计算，没有把 **D 个暂停 tick 的实时时隙**计入“到下一个动作的响应延迟”。
- **预注册 H3 判定：FAIL**（B1 子判据不达标；T1 两项子判据 PASS 不改变 H3 需全部满足的预注册合取）。**不因后续分析改写此判定**；`async_dual_verify` 的 `all_checks_pass=False`，H3_preregistered=FAIL。
- **post-hoc 探索性补充（不改变主判据；21:20 后写定/运行）**：为解释 compute-only 失败来源，另跑独立 `async_dual_bench_realtime.*`（原 `async_dual_bench.*` 不动），固定 `TICK_MS=2.5ms`（>B0 p95 2.012ms 留裕量；**事后选择，非预注册参数**），每 tick 用 perf_counter busy-wait 对齐实时时钟；B1 trigger 从 trigger tick 的 wall start 到恢复 tick 动作可用的 wall timestamp 实测（真实等待，含 D 个暂停时隙；非公式合成）；T1/B0 同样实测。meta 明示 `post_hoc=true, preregistered_primary=false`。若实测达标，仅说明 **B1 的 D× 响应等待来自 D 个漏 tick 时隙，而非 Thinker 算力本身（compute-only 仅 .69×B0）；T1 Actor 计算未被 Thinker 阻塞**；**不能把预注册 H3 翻成 PASS**。若 real-time 实测不达标也如实 FAIL。
- 预注册 H3 阈值未改；P.5 是审计后对测量口径的披露与 post-hoc 探索记录。审计（dual-auditor）独立复核。

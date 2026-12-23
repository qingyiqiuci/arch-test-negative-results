# `async_dual`：真正异步双流闭环（Fast Actor + Slow Thinker，双向通信 + 跨深度状态）—— 验证总结

> 2026-12-23 20:47–21:35（Asia/Shanghai）。**新预注册** `async_dual_prereg.md`（20:47 写定，先于任何 pilot/训练；§P 回填 Phase 0 / 偏差 / H3 口径）。工作目录 `E:\file\ai\survive\async_dual\`；未改 `arch_test` 旧结果/ckpt。
> 回答用户（委托方 20:44 任务书）的 CONCURRENT 核心问题：**同时运行、独立进度、双向通信的 Fast Actor + Slow Thinker，在双时间尺度实时闭环里，是否显著优于纯反应快流和同步停下思考；双向通信是否缺一不可；T1 的 Actor 是否不被 Thinker 阻塞、而 B1 出现 D× 延迟尖峰。**
> 性质：toy 8-key/18-token 级在线环境 + 极小 MLP（Actor 822 + Thinker 11588 参数）；**不是真实 LLM/AGI**。**H1/H2 均 PASS；H3 按预注册判定为 FAIL**（详见 §0/§4），不粉饰。

---

## 0. 结论先行（3 seeds，test 1000 episodes；mean±sd）

| 变体 | 闭环 score | fast_acc | slow_acc | missed ticks | stale ticks | belief_acc | params | FLOPs/tick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_reactive`（纯反应） | **.6501±.0023** | 1.0000 | .5002±.0033 | 0 | 0 | — | 12410 | 4371 |
| `B1_sync_think`（同步停下思考） | **.6215±.0017** | .6875 | .5933±.0024 | **40** | 24 | .9977 | 12410 | 1998.3 |
| `B2a_think2act_only`（A→T 滞后 8 ticks） | **.6914±.0015** | 1.0000 | .5592±.0022 | 0 | 88 | .9986 | 12410 | 4574.5 |
| `B2b_act2think_only`（T→A=0） | **.6496±.0012** | 1.0000 | .4994±.0018 | 0 | 128 | .9985 | 12410 | 4574.5 |
| **`T1_async_bidir`** | **.8324±.0011** | 1.0000 | **.7605±.0016** | **0** | 48 | .9985 | 12410 | 4574.5 |


**Auditor 4-decimal 核对表（3-seed mean±sample sd；tick 为均值）**

| variant | score | fast_acc | slow_acc | both_acc | stale_ticks | missed_ticks |
|---|---:|---:|---:|---:|---:|---:|
| B0_reactive | 0.6501±0.0023 | 1.0000±0.0000 | 0.5002±0.0033 | 0.5002±0.0033 | 0.0 | 0.0 |
| B1_sync_think | 0.6215±0.0017 | 0.6875±0.0000 | 0.5933±0.0024 | 0.5933±0.0024 | 24.0 | 40.0 |
| B2a_think2act_only | 0.6914±0.0015 | 1.0000±0.0000 | 0.5592±0.0022 | 0.5592±0.0022 | 88.0 | 0.0 |
| B2b_act2think_only | 0.6496±0.0012 | 1.0000±0.0000 | 0.4994±0.0018 | 0.4994±0.0018 | 128.0 | 0.0 |
| T1_async_bidir | 0.8324±0.0011 | 1.0000±0.0000 | 0.7605±0.0016 | 0.7605±0.0016 | 48.0 | 0.0 |


- **H1（闭环胜出）—— PASS（3/3 seeds）**：T1 > B0（逐 seed +18.18/+18.49/+18.00pp；**mean +18.22pp**，sd .25pp）；T1 > B1（+20.99/+21.15/+21.11pp；**mean +21.08pp**，sd .08pp）；两者均 ≥5pp。逐 seed：`.8334/.8324/.8313` vs B0 `.6516/.6475/.6513`、B1 `.6235/.6209/.6202`。
- **H2（双向必要）—— PASS（3/3 seeds）**：T1 > B2a（逐 seed +14.25/+14.21/+13.81pp；**mean +14.09pp**）；T1 > B2b（+18.24/+18.33/+18.25pp；**mean +18.28pp**）。
- **H3（预注册，compute-only 延迟）—— FAIL**：
  - T1 两项子判据 **PASS**：Actor 响应 p50 **.349 vs B0 .971ms = 0.36×**（≤1.5×）；p95 **.773 vs 2.012ms = 0.38×**（≤2.0×）；max 1.396ms；≥4×/≥D×B0 的 tick = **0 / 0**（无 D× 停顿）。
  - **B1 触发项 FAIL**：trigger compute-only p50 **.674ms vs B0 .971ms = 0.69× < 4×**（B1 trigger/T1 p50=1.93×）。原因：B1 的逻辑代价是**暂停 D=8 ticks、漏 40 ticks**；compute-only 只量 Thinker round+resume Actor 的计算，**不包含 D 个暂停 tick 的实时时隙**。按 prereg“全部子判据满足才 PASS” → **H3 = FAIL**。
- **post-hoc 探索（不改变预注册判定）**：独立 `async_dual_bench_realtime.*`（固定 `TICK_MS=2.5ms`、真实 busy-wait 对齐、从 wall 时间戳实测；`post_hoc=True, preregistered_primary=False`）：T1 response p50 **.365 vs B0 1.029ms = 0.35×**、p95 **.802 vs 2.221ms = 0.36×**、max 1.284ms；B1 trigger response p50 **20.254 vs 1.029ms = 19.69×**（含 8×2.5=20ms 暂停时隙）→ **post-hoc real-time PASS**（3/3 seeds）；同一 run 的 compute-only 视图 B1 trigger **.816 vs 1.025=.80× → FAIL**。→ 解释：**B1 的 D× 延迟尖峰来自 D 个漏掉的动作时隙，不是 Thinker 计算本身；T1 Actor 计算未被 Thinker 阻塞（甚至比 B0 更快，因为 B0 是参数量对齐的宽 reactive MoE）**。**不能把预注册 H3 改写成 PASS**；`async_dual_verify` 的 `all_checks_pass=False`（H1/H2 PASS，H3_preregistered=FAIL）。
- **机制读法（B2a/B2b/B1）**：
  - **A→T 不可少**：B2a 的 Thinker belief_acc 仍 .9986（它能看到滞后 8 ticks 的窗口），但指导滞后 → slow .5592、score .6914（−14.09pp vs T1）。
  - **T→A 不可少**：B2b 的 Thinker belief_acc 仍 .9985（它“知道”），但不回传 → Actor 只能靠当前 y，slow .4994≈chance、score .6496≈B0 .6501（−18.28pp）。→ **“Thinker 知道”不等于“Actor 用到”；双向通信缺一不可。**
  - **B1 的代价是真实的漏 tick**：B1 slow .5933、fast .6875（40/128 ticks 无动作）、score .6215，几乎精确吻合 schedule-aware ideal .6219（blocks 0–2 无 guidance、每 K 暂停 D=8 后恢复）；B0 .6501 几乎精确在解析上限 .65。→ B1 不是训练不足，是同步停等的真实延迟代价（−21.08pp vs T1）。
  - T1 的 48 个 stale ticks（8 noguide + 40 outdated）仍保持 slow .7605：**Actor 用当前 y + 最新 guidance 的组合**在切换后未更新期间仍能部分推断；说明“异步不停 + 双向消息”整体有效，而非仅 Thinker 预测准确。

**一句话**：**CONCURRENT 核心机制在本受控 toy 上得到强正证据：真正同时运行、双向通信的双流 T1 以 +21.1pp 超过“停下思考”的 B1、+18.2pp 超过纯反应 B0；A→T 或 T→A 去掉任一方向都显著退化（−14.1/−18.3pp），且 B2b 证明光有 Thinker 知识不够、必须回传调制 Actor。T1 的 Actor 不被 Thinker 阻塞（p50/p95 仅 0.36×/0.38× B0，无 D× 停顿）；但预注册 H3 的 B1 compute-only 子判据 FAIL（B1 的 D× 尖峰是漏 tick 时隙而非算力；post-hoc real-time 口径 19.69×B0 PASS，不能翻转预注册判定）。**

---

## 1. 环境、解析基线与 Phase 0（详见 prereg §1/§P）

- `T=128` ticks/episode；`K=24` 全局模式段（5 次切换：24/48/72/96/120；段内 `g∈{0..3}` 恒定，段间换不同值）。
- 每 tick：`f_t∈{0,1}` 均匀（fast cue，`a_fast=f_t`）；`y_t=(g_t+n_t) mod 4, n_t∈{0,1}`（单 tick 只把 `g` 限定在 `{y,y−1}` 两个候选）；动作 `(a_fast∈{0,1}, a_slow∈{0,1,2,3})`；**score = mean_t [0.30·1(a_fast=f_t)+0.70·1(a_slow=g_t)]**；漏 tick=0。
- **B0 解析上限 = .65 < .70**（fast 1.0，slow 单 tick 后验 .5）；**Oracle = 1.0 > .95**（test 实测 1.0000；B0 Bayes 实测 .6501，trained B0 .6501）。**B1**：per-segment 公式 16/24=0.6667；T=128 实际 5 个 trigger→40 paused→绝对 fast cap `88/128=0.6875`；schedule-aware ideal **0.6219**；实测 0.6215。Bayes D=8 窗口后验 slow=.9963；T1 belief_acc .9985。
- Phase 0（正式 post-fix pilot，seed0，400 步，test 1000）：B0 .6516 / B1 .6235 / B2a .6909 / B2b .6510 / T1 .8334；gate **8/8 PASS**；**未调环境参数、未调超参迭代**；Phase 1 用同一配置。
- 冻结超参：`steps=400, batch=128, AdamW lr=1.5e-3, wd=.01, clip=1.0, warmup=20, cosine→0.05×, λ_belief=.5`；train seeds `20261223+seed*10000+step`；test 1000 episodes `seed_base=700000`；dev 256 `800000`；不相交。

## 2. 模型 / 参数对齐 / FLOPs

- **Actor** `H_A=48`：输入 `[onehot(f,2), onehot(y,4), guidance(4)]`→48→输出 fast(2)+slow(4)。**Thinker** `H_T=64,H_S=32`：每 D=8 ticks 一轮；输入最近 8 条消息 `[onehot(y),r_slow,surprise]`（48 维）→enc→`h_cur`；**Depth/History Attention** 对增长状态序列 `[S_1..S_{k-1}]` 做 q/k/v 注意力（`S_k=tanh(W_s[h_att,S_{k-1}])`；T1 每 episode 16 轮、状态 1→16 增长；B1 5 轮）；belief 4 logits 写回 guidance；**每轮对 history/state_k detach（无跨轮 BPTT）**。
- **T1/B1/B2a/B2b 参数完全相同**：Actor 822 + Thinker 11588 = **12410**（参数形状逐项一致；同 seed 同初始化；不同训练 seed 独立）。
- **B0_reactive**：纯当前 `o_t`、无 Thinker/无历史/无 guidance；`E=5` top-1 专家 `H0=172`（gate+5 experts）+ `param_pad=1165`（未使用零参数、不计 FLOPs）→ raw 11245 + pad 1165 = **12410，与 T1 精确相等（0.0000%）**；**active FLOPs 4371/tick vs T1 4574.5（95.6%，−4.4%）**；B0 pad 经扰动确认未参与前向。→ 参数精确对齐、active 算力 B0 略低 4.4%，如实记录；B0 解析上限仍 .65。
- **B1**：与 T1 同模型/同初始化；在每个切换 trigger block（`t=24,48,72,96,120`）暂停 D=8 ticks（共 40 ticks 无动作；`missed=40`），暂停期 Thinker 读取该窗口原始观测并更新 belief；其余 88 ticks Actor 使用最新 guidance。FLOPS avg 1998.3/tick（暂停无计算），低于 T1；这是同步停等的真实代价，不是算力优势。
- 训练配置/数据同上；`async_dual_flops.json`（含 FlopCounterMode 交叉：Actor T1 1536 / B0 4188；Thinker round k0 16640 与解析一致；T1 4574.5、B0 4371、B1 1998.3）；训练秒数仅附注（T1 15.8–17.5s、B2 16.1–16.7s、B0 1.7–2.5s、B1 6.0–8.0s；单卡共享环境，不作效率结论）。

## 3. H1 / H2 逐 seed 与汇总（test 1000 episodes；runs 原始见 `async_dual_runs.json`）

| seed | T1 | B0 | B1 | B2a | B2b | T1−B0 | T1−B1 | T1−B2a | T1−B2b |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | .8334 | .6516 | .6235 | .6909 | .6510 | +18.18 | +20.99 | +14.25 | +18.24 |
| 1 | .8324 | .6475 | .6209 | .6902 | .6490 | +18.49 | +21.15 | +14.21 | +18.33 |
| 2 | .8313 | .6513 | .6202 | .6932 | .6488 | +18.00 | +21.11 | +13.81 | +18.25 |
| **mean±sd** | **.8324±.0011** | **.6501±.0023** | **.6215±.0017** | **.6914±.0015** | **.6496±.0012** | **+18.22±.25pp** | **+21.08±.08pp** | **+14.09±.24pp** | **+18.28±.05pp** |

- H1：3/3 T1>B0、3/3 T1>B1；mean gaps ≥5pp → **PASS**。
- H2：3/3 T1>B2a、3/3 T1>B2b → **PASS**。
- B2b（.6496）≈ B0（.6501）：去掉 T→A 后，Actor 回到纯反应；B2a（.6914）高于 B0 但仍远低于 T1：滞后反馈让 Slow Thinker 的指导“过时”，即使 belief_acc .9986 也无法及时修正 Actor。→ 双向通信不是装饰，**时间对齐**（A→T 及时反馈）与**回传调制**（T→A）都必需。
- B1（.6215）低于 B0（.6501）−2.86pp：40 个漏 tick 的 fast 损失（.3×40/128=9.38pp）超过 B1 在非暂停时用 guidance 的 slow 收益；与 schedule-aware ideal .6219 吻合。

## 4. H3：预注册 FAIL + post-hoc real-time 探索

### 4.1 预注册 H3（正式证据：`async_dual_bench.json/.md`，21:16；`shared_gpu=False`，3 seeds，batch 32，10 episodes/seed，独占快照 11 次/other python=none）
- **T1 Actor 单 tick compute-only 响应**：p50 **.349ms vs B0 .971ms = 0.36×**（≤1.5× PASS）；p95 **.773 vs 2.012ms = 0.38×**（≤2.0× PASS）；max 1.396ms；≥4×/≥D×B0 的 tick **0/0**；T1 并发结构：Thinker 独立线程+独立非阻塞 CUDA stream，Thinker 轮 480、Actor tick 在 Thinker 轮进行中启动 778、GPU 时间线重叠 370.5ms、`gpu_serialized=False`。
- **B1 trigger compute-only**：p50 **.674ms vs B0 .971ms = 0.69×**（<4× → **FAIL**）；B1 trigger/T1 p50=1.93×；B1 非暂停 tick p50 .204ms（0.21×B0）。→ **H3（全部子判据合取）= FAIL**；`H3_preregistered=FAIL`。
- 失败机制：B1 暂停的是 **D 个完整 tick（漏动作）**，不是“Thinker 做 D 倍 Actor 算力”；其 Thinker round compute 只有 ~0.5–0.8ms，且 B0 是参数对齐的宽 reactive MoE（每 tick active 4371 FLOPs，比 T1 Actor 1590 重）→ **compute-only 下 B1 不会出现 D× 算力尖峰**。这是本实现/本任务的一个重要边界：**“B1 的 D× 延迟”只在“到下一个动作的实时响应时隙”里出现，不在单次 Thinker 计算里。**

### 4.2 post-hoc 探索（不改变预注册）：`async_dual_bench_realtime.*`（21:26–21:27；`post_hoc=True, preregistered_primary=False, TICK_MS=2.5ms`；真实 perf_counter busy-wait 对齐 + wall 时间戳；3 seeds；`shared_gpu=False`）
- T1 response p50 **.365 vs B0 1.029ms = 0.35×**（PASS）；p95 **.802 vs 2.221ms = 0.36×**（PASS）；max 1.284ms；≥4×/≥D×B0 tick 0/0。
- B1 trigger response（从 trigger tick 的 slot_start 到 t+D 动作可用的真实 wall）p50 **20.254 vs B0 1.029ms = 19.69×**（≥4× PASS；3/3 seeds）；其中 8×2.5=20ms 为暂停时隙；Thinker compute 被时隙覆盖。
- 同一 real-time run 的 compute-only 视图：T1 p50/p95 .353×/.412×；B1 trigger .816 vs 1.025=.80× → FAIL（与正式 compute-only 结论一致，排除“只是选值不同”）。
- **判定**：`H3_realtime_posthoc=PASS`；**仅作 post-hoc 解释**：B1 的 D× 响应等待确实来自 D 个漏 tick 时隙（`missed=40`），不是 T1 被阻塞，也不是 Thinker 算力；**不改变 H3_preregistered=FAIL，不放宽阈值**。审计独立确认（`async_dual_bench_realtime_verify.*`；修复过 t=120 trigger 的 wall 计算 bug 后重跑）。
- 备注：H3 的“响应延迟”预注册文本原意更接近真实时隙延迟，但原 bench 操作化为 compute-only 并经三方对齐后执行；按“预注册后不因结果改主判据”的纪律，保留 FAIL。

## 5. 偏差、事故与审计

1. **BPTT detach 事故（已修）**：首轮 pilot（21:07，pre-detach）后 auditor 发现 `Thinker.forward` 未 detach `history/state_k`，跨轮反传，违反 prereg §2.1；首轮 pilot gate 还因 `T1−B1` 符号写反显示 FAIL。修复：history/state_k `.detach()`（仅当前轮参数梯度；state 仍跨轮递推）；gate 改 `T1−B1≥+3pp`；flops 旧注释（E=8/pad34）更新为 E=5/H0=172/pad1165；**正式 pilot 重跑（post-fix）** PASS 8/8，与 pre-detach 几乎一致（≤0.2pp）；旧 pilot 留档 `async_dual_pilot_pre_detach.*`。**正式 Phase 1 只用 post-fix 代码。**
2. **B0 公平性调整（Phase 0 期间，不是结果后调参）**：最初 E=8,H0=118（active 1.59k，比 T1 低 30%）；为“同参数量、同 active 算力”改成 E=5,H0=172+pad1165 → active 4371 vs T1 4574.5（−4.4%），参数精确相等；B0 仍是严格 reactive。训练/测试数据、Loss、步数、LR 全程未因结果改。
3. **H3 口径事故（保留 FAIL）**：首次正式 bench 的 compute-only 测出 B1 trigger 0.69×B0 → FAIL；随后新增 real-time tick-slot post-hoc（TICK_MS=2.5ms，事后选 >B0 p95；不是预注册参数）。原 `async_dual_bench.*` 保留字节不动；real-time 存独立文件；**预注册 H3=FAIL**，verify `all_checks_pass=False`；两口径均披露。
4. **real-time bench 的 t=120 bug（已修）**：auditor 发现原 smoke 中 t=120 trigger 的 response 用了 loop 末尾 slot（2.718ms vs 实际 20.218ms，差 7×2.5ms）；修后重跑 formal（21:26），原 bug 版本仅留 smoke；修后 verify 独立重算通过。
5. **独立性**：`dual-runner` 实现/训练；`dual-timer` 独立计时；`dual-auditor` 独立重算 15×1000 per-episode、参数/FLOPs/pad 扰动、B2a lag/B2b guidance/T1 调度/state 增长/attention 非均匀/梯度探针、bench raw 重算；lead 写 prereg/§P/总结/入库。`async_dual_verify.*` 由 auditor 写（`all_checks_pass=False` 因 H3 预注册 FAIL；H1/H2/hygiene 等 PASS）。
6. **未做**：`T2_shared_vs_split`（加分项，时间未做）；Depth/History Attention 的单独消融（T1 有 history 状态增长与 attention 非均匀证据，但未做 no-attention 对照，不能把 H1/H2 增益单独归因于 attention）；更长训练/更多 seeds/更大模型；真实工具/闭环动作/多轮异步/多卡/serving。
7. **Phase 0 之前**：prereg 20:47 写定；analytic/Bayesian 参考 `async_dual_analytic.*`；未跑任何训练/GPU 后再改假设/阈值。

## 6. 边界（不可外推）

- 单一 toy 在线环境（4 模式、2 fast、8-key 量级）、单一 `T=128,K=24,D=8`、单一模型规模（12,410 参数）、手工特征/确定性观测模型；**不是 LLM/视觉/真实机器人/真实工具**。
- B0 的 reactive MoE 是“参数/active-FLOPs 对齐的强反应式基线”，其解析上限 .65 由任务结构保证；其他任务 B0 可能更强/更弱。
- T1/B2a/B2b 的 belief 监督用环境 `g` 标签（行为克隆/ oracle 监督）；不是 RL/自监督/纯反馈学习；真实部署需自监督/结果反馈，未验证。
- B1 的“同步停下思考”是用暂停 D ticks 的离散调度模拟；真实墙钟中的停等可能包含更多调度/系统开销，未测。
- H3 预注册 FAIL；real-time post-hoc PASS 依赖事后选定的 `TICK_MS=2.5ms` 与“响应时隙”口径；不能当作预注册 H3 通过。`all_checks_pass=False`。
- 3 seeds、无显著性检验；幅度大（+18–21pp）但任务/toy 特定；不宣称 AGI/持续认知完整实现；跨深度状态/记忆沉淀/自主目标/世界模型均未在本实验验证。

## 7. 文件与复现

- 预注册：`async_dual_prereg.md`（§P: pilot/修 bug/冻结配置/H3 口径）；解析：`async_dual_analytic.py/.json/.log`。
- 模型/训练/评估：`async_dual.py`（`specs/pilot/phase1/eval-ckpt`）；`async_dual_pilot.*`（正式 post-fix）、`async_dual_pilot_pre_detach.*` 留档；`async_dual_runs.json`（15 runs，含 1000 per-episode 数组）；`async_dual_final.log`；`async_dual_flops.json`；`async_dual_summary_input.md`；`async_dual_ckpt_{variant}_s{0,1,2}.pt`（15，`.pt` 不入库；pilot ckpt 另行保留）。
- 计时：**预注册** `async_dual_bench.json/.md/.log`、`async_dual_bench_verify.*`、`async_dual_bench_compute_only.*`；**post-hoc** `async_dual_bench_realtime.json/.md/.log`、`async_dual_bench_realtime.py`、`async_dual_bench_realtime_verify.*`。
- 独立核验：`async_dual_verify.py/.json/.log`（auditor；**85 PASS / 2 FAIL / 0 WARN**；2 个 FAIL 恰为预注册 H3 的 `h3_b1_trigger_p50_ge_4x_b0` 与 `h3_per_seed_criteria`；H1/H2/参数/FLOPs/hygiene/泄漏/反传/summary 一致性全 PASS；`all_checks_pass=False` 因 H3 预注册 FAIL；`H3_realtime_posthoc_exploratory=PASS`）；`async_dual_audit.md`（如已生成）；`async_dual_bench_verify.*`（compute-only，62 PASS/0 FAIL，H3=FAIL）；`async_dual_bench_realtime_verify.*`（post-hoc，37 PASS/0 FAIL）。
- 复现：`& D:\python1123\python.exe async_dual.py phase1 --device cuda --log async_dual_final.log`（约 3min，15 runs）；`async_dual.py eval-ckpt --ckpt ...`；计时命令见 `async_dual_bench*.md` 头部/`--help`。

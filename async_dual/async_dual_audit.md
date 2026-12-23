# `async_dual` 独立审计报告（dual-auditor）

> 审计人：`dual-auditor`（独立于 `dual-runner` 的实现/训练、`dual-timer` 的计时）。
> 审计时间：2026-12-23 20:53–21:34（Asia/Shanghai）。
> 工作目录：`E:\file\ai\survive\async_dual\`。
> 审计范围：只读 `async_dual_prereg.md`、`async_dual.py`、`async_dual_runs.json`、`async_dual_flops.json`、15 个 ckpt、`async_dual_pilot.*`、`async_dual_bench*.{json,py,md,log}`、`async_dual_summary.md`、`async_dual_analytic.*`；**未改**模型/数据/runs/bench/prereg/summary 原始文件；**只写** `async_dual_verify.py`、`async_dual_verify.json`、`async_dual_verify.log`、`async_dual_audit.md`；未 push git。
> 审计机器可复核产物：`async_dual_verify.py`（约 2.3 s 全量跑完）+ `async_dual_verify.json` + `async_dual_verify.log`（本次最终运行 21:32:52 左右；以日志/JSON 的 `generated_at` 与 `inputs` 哈希为准）。

---

## 0. 最终判定（独立结论）

| 项目 | 独立判定 | 说明 |
|---|---|---|
| **H1 闭环胜出** | **PASS** | 3/3 seeds T1>B0 且 T1>B1；mean(T1−B0)=**+18.22pp**、mean(T1−B1)=**+21.08pp**，均 ≥5pp |
| **H2 双向必要** | **PASS** | 3/3 seeds T1>B2a 且 T1>B2b；mean(T1−B2a)=**+14.09pp**、mean(T1−B2b)=**+18.28pp** |
| **H3 预注册（compute-only，`async_dual_bench.json` 21:16 正式）** | **FAIL** | T1 两项子判据 PASS（p50 0.36×、p95 0.38×，无 D× 停顿）；**B1 trigger compute-only p50 0.674 ms / B0 0.971 ms = 0.694× < 4× → FAIL**；逐 seed 0/1/2 均 FAIL（1.02×/0.74×/0.74×）；预注册 H3 为合取 → **H3 = FAIL** |
| **H3 post-hoc real-time 时隙口径（探索性，`async_dual_bench_realtime.json` 21:26，`post_hoc=true, preregistered_primary=false, TICK_MS=2.5ms`）** | **PASS（仅探索，不改变上项）** | T1 p50/p95 = 0.354×/0.361× B0；无 D× 停顿（max 1.284 ms，0 tick ≥D×p50(B0)）；B1 trigger 真实 wall 差 p50 = **20.254 ms / 1.029 ms = 19.69×**（3/3 seeds 17.6×–29.8×）；同一 run 的 compute-only 视图 B1 trigger 0.796× → FAIL，与正式 compute-only 结论一致 |
| **`all_checks_pass`** | **`False`** | gating：**85 PASS / 2 FAIL / 0 WARN**（2 FAIL 恰为预注册 H3 的 B1 trigger 汇总项与逐 seed 项）；非 gating 23 项（21 项 realtime 探索 PASS + 1 项 bench ckpt 存在性 PASS + 1 项 INFO）；共 110 项检查 |
| H1/H2 之外的卫生、参数、FLOPs、基线、摘要一致性 | **PASS** | 见 §2–§6；`async_dual_summary.md` 7/7 一致性检查 PASS |

**一句话**：独立重算确认 **H1 PASS、H2 PASS**；**按预注册口径 H3 FAIL**（B1 的 D× 延迟是“漏 D 个实时 tick 时隙”，不是 Thinker 算力，compute-only 下不会出现 ≥4×B0 的尖峰）；事后补充的 real-time 时隙测量在**真实时钟**下 PASS，但它是**在看到 compute-only FAIL 之后、且 TICK_MS=2.5ms 未预注册**的探索性口径，**只能解释失败来源，不能把 H3 翻成 PASS**。`all_checks_pass=False`。

---

## 1. 输入冻结哈希（verify 运行时记录）

| 文件 | mtime | sha256（前 16 位） | 大小 |
|---|---|---|---:|
| `async_dual_prereg.md`（含 §P；21:19:55 版） | 2026-12-23 21:19:55 | `807f64ea63787692` | 21,707 |
| `async_dual.py`（最终代码，pilot 后仅非训练改动） | 21:11:45 | `fb2ec244d6c2c66d` | 100,735 |
| `async_dual_runs.json`（15 runs，partial=false） | 21:14:52 | `317234d0373f72c7` | 1,630,194 |
| `async_dual_flops.json` | 21:11:54 | `af6566b9dbb3cf72` | 12,824 |
| **`async_dual_bench.json`（预注册 compute-only 正式；含 `_compute_only.*` 副本，逐字节相同）** | 21:16:54 | `817871eeb5eb3fed` | 2,494,902 |
| `async_dual_bench_realtime.json`（post-hoc 探索） | 21:26:51 | `b2d646e8cbea9bc9` | 8,320,805 |
| `async_dual_summary.md`（审计后修订版） | 21:32:22 | `5e6c9a58b3f2b70d` | 18,960 |
| `async_dual_pilot.json`（post-fix 正式 pilot） | 21:09:44 | `b655823e8f0e401c` | 545,561 |

- `async_dual_bench.json` 与 `async_dual_bench_compute_only.json` 哈希相同 → **预注册证据未被 real-time 运行覆盖/改写**。
- 预注册 §0–§6 原文阈值全部保留（`T=128,K=24,D=8`、权重 .30/.70、`B0*=.65<.70`、Oracle `1.0>.95`、`B1*=16/24=.667`、H1 3/3 且 ≥5pp、H2 3/3、H3 `p50(T1)≤1.5×`/`p95(T1)≤2.0×`/`p50(B1_trigger)≥4×`、B0 参数 ≤0.5%、不放宽阈值），由 `prereg_original_thresholds_intact` 逐 token 校验 PASS。
- §P 的 H3 补充（21:20 修订后）明确“**预注册 H3 判定：FAIL**”“real-time 仅 post-hoc 探索、非主判据、事后选 `TICK_MS=2.5ms`”“不因后续分析改写此判定”；`prereg_H3_amendment_is_posthoc_only` PASS（不再含“主判据 H3 用 real-time”字样）。

---

## 2. 独立重算方法（不读 summary 的数字）

1. **逐 episode 原始数组**：`async_dual_runs.json` 每个 run 含 `per_episode` 8 个数组各 1000 值。verify 从这 15×1000 个原始值重算 `score/fast_acc/slow_acc/both_acc/missed_ticks/noguide_ticks/outdated_ticks/stale_ticks/score_sd_episodes`，再与 run 顶层报告字段比对：**0 mismatch**（阈值 1.2e-6；数组与报告均存 6 位小数，理论最大舍入差 ~1e-6，实测最大 5.56e-7）。
2. **逐 episode 恒等式**：`score = 0.30·fast_acc + 0.70·slow_acc`（max abs err ≤1e-6；即权重确实是 .30/.70）、`both_acc ≤ min(fast,slow)`、`stale = noguide + outdated`：0 违例。
3. **tick 结构逐 episode 重算**：B1 每 episode `missed=40, noguide=24, outdated=0, stale=24`；T1 `0/8/40/48`；B2a `0/16/72/88`；B2b `0/128/0/128`；B0 全 0：0 mismatch。
4. **ckpt 复评（补充证据，非 verify gating check）**：用最终 `async_dual.py eval-ckpt --device cuda` 独立重跑 5 个 ckpt（T1 s0/s1、B0 s0、B1 s0、B2a s2），重算指标与 `reported_test` 的 `abs_diff`：score 2.4e-7–4.3e-7、fast 0、slow/both ≤4.4e-7、missed/stale 0、belief ≤3.3e-7；`matches_reported=True` 5/5。说明 ckpt→报告可复现（独立于 per-episode 数组）。
5. **设备/RNG 说明（可复现性 caveat）**：`torch.Generator` 是设备相关的（CUDA Philox vs CPU MT19937）。同一数字 seed 在 CPU 上生成的是**另一组** test/probe episodes（如 B0-Bayes：CUDA .650082/.500117；CPU .649059/.498656，差 ~1e-3 ≈ 抽样噪声）。正式 eval/diag 均在 **CUDA** 上；本审计的基准/消融复算使用 **CUDA 语义**（`generator_device=cuda`）后与报告**逐位一致**。跨设备复现需固定 generator device；这是可复现性注记，不是数据问题。
6. **pilot/Phase 1 代码哈希差**：正式 pilot 由 `D08D85…` 产出，Phase 1 由 `FB2EC2…` 产出；之后改动仅 `_h1_h2` partial 容错、summary 文本、flop_counter_crosscheck（不参与训练/前向/eval）。证据：**最终代码 Phase 1 seed0 的 5 个 score 与 pilot 逐位相同（max|Δ|=0）**（B0 .651641、B1 .623466、B2a .690944、B2b .651034、T1 .833449），且本审计从 per-episode 重算的 Phase 1 seed0 与 pilot 表一致；旧 pre-detach pilot 留档且不作正式证据。

---

## 3. H1 / H2（独立重算，3 seeds × 1000 test episodes）

| variant | score mean±sd | 逐 seed score | fast_acc | slow_acc | both_acc | missed | stale | belief_acc |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| B0_reactive | **0.6501±0.0023** | .6516/.6475/.6513 | 1.0000 | 0.5002±0.0033 | 0.5002 | 0 | 0 | — |
| B1_sync_think | **0.6215±0.0017** | .6235/.6209/.6202 | 0.6875 | 0.5933±0.0024 | 0.5933 | 40 | 24 | .9977 |
| B2a_think2act_only | **0.6914±0.0015** | .6909/.6902/.6932 | 1.0000 | 0.5592±0.0022 | 0.5592 | 0 | 88 | .9986 |
| B2b_act2think_only | **0.6496±0.0012** | .6510/.6490/.6488 | 1.0000 | 0.4994±0.0018 | 0.4994 | 0 | 128 | .9985 |
| T1_async_bidir | **0.8324±0.0011** | .8334/.8324/.8313 | 1.0000 | 0.7605±0.0016 | 0.7605 | 0 | 48 | .9985 |

**H1**（预注册：3/3 seeds `T1>B0` 且 `T1>B1` 严格；mean 差均 ≥5pp）：
- 逐 seed T1−B0：s0 **+18.18pp**、s1 **+18.49pp**、s2 **+18.00pp** → 3/3；mean **+18.22pp**（sd .25pp）。
- 逐 seed T1−B1：s0 **+20.99pp**、s1 **+21.15pp**、s2 **+21.11pp** → 3/3；mean **+21.08pp**（sd .08pp）。
- → **PASS**（`h1_*` 5 项 + `H1_overall` 全 PASS）。

**H2**（预注册：3/3 seeds `T1>B2a` 且 `T1>B2b`）：
- 逐 seed T1−B2a：+14.25/+14.21/+13.81pp → 3/3；mean **+14.09pp**。
- 逐 seed T1−B2b：+18.24/+18.33/+18.25pp → 3/3；mean **+18.28pp**。
- → **PASS**（`h2_*` 3 项全 PASS）。

**机制一致性（独立观察）**：B2b（A→T 完整、T→A=0）0.6496 ≈ B0 0.6501（|Δ|=0.0005）→ 没有 guidance 时 Actor 得不到 g 信息；B2a（窗口滞后 1 个 8-tick block）0.6914 介于 B0 与 T1 之间；B1 0.6215 略低于 B0（漏 40 tick 的 fast 损失 9.38pp > 有效 guidance 的 slow 收益）——与其 schedule-aware ideal 0.6219 几乎重合。

---

## 4. 解析基线 / 训练预算 / 配置

- **B0 解析上限**：verify 用**穷举所有确定性 reactive 策略**（4 种 fast 映射 × 4^4=256 种 slow 映射，16 个等概率 (g,f,n) 原子）得最优 **0.650000**；解析条件最优 slow 后验 .5、fast 1.0 → 0.65。`B0* = .65 < .70` PASS；理论/预注册/`meta.baselines.analytic` 一致。
- **Oracle**：per-tick 规则 `a_fast=f_t, a_slow=g_t` → 每 tick 奖励 1；独立重采样 1000 test episodes（4×250，CUDA generator）重算 `score=fast=slow=both=1.000000`；`runs.meta.baselines.oracle_test_empirical`=1.0000；`>0.95` PASS；代码中 Oracle 直接以 `bs*T` 计入 fast/slow/both（不经过任何模型），无隐藏假设。
- **B1 三口径**（预注册公式、精确调度、schedule-aware）：
  - per-segment 公式：`(K−D)/K = 16/24 = 0.6667`（预注册 §1.2 原文）。
  - **T=128 实际调度精确上界**：5 个 trigger（24/48/72/96/120）× D=8 = **40 paused ticks** → `88/128 = 0.6875`（pilot 的 `analytic.json` 也以 `missed_frac=.3125` 记录）。预注册 .6667 是 per-segment 近似；两者均 <.70。
  - schedule-aware ideal：B1 在 blocks 0–2（24 ticks）无 guidance（slow≈.65），其余 64 active ticks 若 current guidance 完美（reward 1.0），40 missed=0 → `(64·1 + 24·.65)/128 = 0.621875`。实测 **0.6215**，吻合。
  - 训练 B1 逐 seed：score .6235/.6209/.6202 全部 ≤.70、≤.6667（更严的 runner gate 也过）、≤.6875；`fast_acc=.6875=88/128` 恰为 active ticks 比例；`missed=40`；`slow_acc .5933`。→ 与三口径一致，PASS。
- **B0 训练结果 vs reactive 边界**：逐 seed .6516/.6475/.6513，全部 <.70；与解析上限 .65 偏差 ≤.0016（~1.2σ，128k tick/seed 的抽样 SE≈.0013）；fast_acc=1.0000；slow_acc .5002±.0033≈.5 —— 训练 B0 行为与“严格 reactive、slow 只能 .5”一致。
- **训练预算完全一致**：15 个 run 的 `train_cfg` 与 `meta.train_cfg` 逐字段相同：AdamW、`steps=400`、`batch=128`、`lr=1.5e-3`、`wd=.01`、`warmup=20`、cosine→0.05×、`grad_clip=1.0`、`λ_belief=0.5`、`data_seed_base=20261223, stride=10000`；B0 同样 400 步/128 batch/同 LR。`λ=0.5` 未被调整（§P 记录），无 per-variant 调参。
- **数据划分**：训练 generator seeds `20261223/30261223/40261223` + 0..399；test `700000..700003`（1000 eps=4×250）；dev `800000`（256 eps=1×256）；三者两两不相交；15 个 run 的 `data_seeds` 与公式一致。`evaluate()` 在 `@torch.no_grad()` 下、仅 `seed_base` 驱动、无 optimizer/backward；`train_run` 仅用 dev 做监控、不接触 test；`run_single` 先 train 后 test。静态 8 项数据流检查全 True；`schedule_diagnostics`/`no_guidance` 实证亦与“无 test 泄漏”一致（B2b≈B0）。
- **prereg §P 记录**：`check_prereg_p` 全 13 项 True（T/K/D、steps=400、lr=1.5e-3、λ=.5、seeds 0/1/2、E=5、H0=172、pad=1165、pilot/冻结/调整记录）；§P 表内 pilot 数字与 `async_dual_pilot.json` 的 5 个 score 一致；post-fix pilot gate 8/8 PASS；pre-detach pilot 归档且 gate=False；Phase 1 ckpt 非 pilot/pre-detach ckpt。

---

## 5. 参数对齐 / FLOPs（从 15 个 ckpt 的 `state_dict` 独立重建）

- **参数量（从 .pt 文件逐个 tensor 求和）**：T1/B1/B2a/B2b = **12,410**（Actor 822 + Thinker 11,588）；四个 Thinker 变体在 3 seeds 上的**参数名→shape 映射完全相同**（`param_shapes_identical…` PASS；跨 seed 形状亦相同）。
- **B0**：`moe.gate` + 5 experts（`E=5,H0=172`）+ `param_pad`=**1,165** → raw **11,245** + pad 1,165 = **12,410**；与 T1 的 `|Δ|/T1 = 0.0000% ≤ 0.5%`（3 seeds 全部）。
- **param_pad 确未使用**：ckpt 中为全 0、`requires_grad=False`；将 pad 替换为随机值后，对 65,536 个 (f,y) 输入的 fast/slow logits **max|Δ|=0** → 仅参数计数对齐，不参与计算（也不计 FLOPs）。
- **B0 严格 reactive 的动态证明**：B0 仅 `moe.*` 参数、无 actor/thinker；输出对 tick-37 求梯度，其余 127 个 tick 的输入梯度**全 0**（逐 tick 独立 MLP，无时间混合）；随机 guidance×100 被完全忽略（max|Δ|=0）；同一 `o_t` 放在不同 batch 上下文中 logits 相同（max|Δ|=0）；`thinker_round` 抛错。
- **FLOPs 独立重算**（从 ckpt 权重 shape；Linear `2·in·out+out`，attn 每 key `2·H_S` dot + `2·H_S` V-sum，MoE 只计 gate+1 expert，pad 0）：

| variant | Actor/tick | Thinker/round 均摊 | per-tick | per-episode | 与 runs/flops.json 偏差 |
|---|---:|---:|---:|---:|---|
| T1 / B2a / B2b | 1,590 | 23,876.0 | **4,574.5** | 585,536 | 0 |
| B1 | 1,590 | 23,172.0 | **1,998.3** | 255,780 | 0 |
| B0 | 4,371（gate 65 + 1 expert 4,306） | 0 | **4,371.0** | 559,488 | 0 |

  - **B0/T1 = 0.9555 → B0 active FLOPs 比 T1 低 4.45%**（≤10% 目标；方向对 B0 有利，已如实记录）；B0 参数精确相等（0%）。B1 因 40 tick 无计算，avg FLOPs 更低（这是停等代价，不是算力优势）。
  - `flops.json` 的 `param_shapes/param_counts` 与 ckpt/runs 一致；旧注释（“34 unused pad / 8 experts”）已修，现为 `E=5,H0=172,pad=1165,raw=11245,total=12410`（`flops_json_notes_factually_consistent` PASS）。

---

## 6. 实现卫生 / 反泄漏 / Thinker 探针（全部在**训练后的 ckpt** 上跑真实 `forward_episodes`/`thinker_round`）

### 6.1 调度与消息语义（hooks 记录实际调用；期望值由 verify 独立按 env 构造，非读 runner 诊断）

- **T1**：Actor 被调 **16 次**（每 block 一次，覆盖 128/128 ticks）；调用序严格 `actor_b → thinker_b`；block0 guidance=None，block b≥1 的 guidance **逐位等于** round b−1 的 belief（≤1e-6）；Thinker round b 的 48 维窗口 **逐位等于** block b 的 `[onehot(y), r_slow, surprise]`，其中 `r_slow=1[argmax(actor 实际 slow logits)==g]`（**实际预测反馈，非 teacher forcing**）。→ Actor 从不等待当前 Thinker 轮；无停顿。
- **B2a**：Actor 16 次/全 tick；round0 窗口全零；round b≥1 窗口 **逐位等于 block b−1 的消息**（来自 Actor 实际预测）——即比 T1 的 round b（block b）**恰好晚 1 个 8-tick block**；在 round 结束 t=8(b+1) 口径即 `m_{t−2D:t−D}`（= prereg `m_{t−L−D:t−L}`，L=D=8）；T→A 保留（block b≥1 guidance=round b−1 belief，非零）。max|Δ|=0。
- **B2b**：Actor 16 次/全 tick；**16/16 次 guidance 均为 None/零**（T→A 切断）；但 round b 窗口逐位等于 block b 的当前消息（A→T 完整、实际预测反馈）。max|Δ|=0。
- **B1**：Actor 仅被调 **11 次**，对应 active blocks `{0,1,2,4,5,7,8,10,11,13,14}` = 88/128 ticks（覆盖所有非暂停 tick，暂停 blocks `{3,6,9,12,15}` **无任何 actor 调用**）；5 次 Thinker round 仅在暂停 blocks 运行，窗口逐位等于 `[onehot(y_pause), 0, 0]`（暂停期无动作、无 r/surprise）；belief 使用：blocks 0–2 零 guidance；4–5←round@3；7–8←round@6；10–11←round@9；13–14←round@12；round@15 不被使用（episode 结束）。调用序 16 事件完全吻合。max|Δ|=0。
- **per-episode 计数**从 15×1000 数组重算：见 §2/§3（B1 missed=40 等）。

### 6.2 Thinker 状态增长 + Depth/History Attention 实际参与

- **状态序列增长**：hooks 显示 T1/B2a/B2b 每 episode 16 轮，`history` 输入 keys = `[0,1,2,…,15]`、输出 shape 从 `[B,0→1,32]` 增至 `[B,16,32]`；B1 5 轮 keys `[0..4]`；`state_k` 每轮 `[B,32]`；每次 `forward_episodes` 重新 `history=None`（按 episode 清零）。
- **Attention 前向**：T1 ckpt 在 5 个历史状态下做第 6 轮：`attn` shape `[8,1,5]`、每行和=1；权重 min=0.1225 / max=0.3581（均匀=0.2000；最大偏离 0.158；熵 1.5784 vs ln5=1.6094）→ **非均匀、确实在历史状态上做加权**；同一窗口在“有 history”vs“无 history”下 belief logits **max|Δ|=0.817** → 历史/注意力上下文实质进入 belief（置换 history 仅 4.8e-7，因为权重较接近均匀；不作门控）。
- **训练期梯度**：T1 ckpt s0、`forward_episodes(batch=64)+loss.backward()`：actor .182、encoder 3.9e-2、LN 2.1e-3、W_s 6.7e-3、W_b 1.1e-2、**attn wq 1.6e-5、wk 1.6e-5、wv 6.9e-3、wo 3.4e-3**（全 >0）。3 轮 `thinker_round` 手算梯度（round-3，k=2 keys）：wq .115、wk .0948、wv 3.03、wo 2.41、W_s 13.0、W_b 22.9、enc1 18.3、enc2 14.3。
- **行为贡献（诚实报告，重要）**：独立复算 with-history vs no-history（128 probe episodes, seed 800900, CUDA；与 `runs.diag.history_ablation` 6 字段×4 变体 **0 mismatch**）：
  - T1：belief_acc .99854→.99609（**+0.24pp**），score .83137→.83077（**+0.06pp**），belief_loss .01138→.01390；
  - B1：belief_acc/score **完全不变**（.99687/.62619；其 belief 在仅窗口时已≈完美），belief_loss .01353→.01291；
  - B2a：belief_acc +0.10pp，score **−0.17pp**；B2b：belief_acc +0.05pp，score 0。
  - → **Depth/History Attention 在计算与梯度上真实参与（PASS）；但其行为贡献很小，尤其 B1 为 0；不能把 H1/H2 的 +18–21pp 主要归因于 attention/历史状态**（主要来自双向通信与调度）。预注册要求的“是否实际参与”按计算/形状/梯度判定 PASS；该幅度限制已写入 summary/§P；独立“no-attention 对照”未做（runner/lead 已列“未做”）。

### 6.3 BPTT / detach（历史事故的独立复核）

- **事故**：首轮实现 `Thinker.forward` 未 detach `history/state_k`，跨轮反传（auditor 于 21:07 发现并报 lead/runner）；违反 prereg §2.1“不做 BPTT 跨轮反传（每轮 detach）”。首轮 pilot（pre-detach）gate 还因 `T1−B1` 符号写反显示 FAIL。
- **修复**：现版 `Thinker.forward`：`hist=history.detach()`、`prev_in=state_k.detach()`，`history_new=cat([hist, s_k])`（`s_k` 对当前轮可导）。pilot 与 Phase 1 均用修后代码（旧 pilot 留档 `async_dual_pilot_pre_detach.*`）。
- **独立 3 轮 autograd 探针（T1 ckpt s0）**：round-3 belief 对 round-1 的 window/history/state 梯度全 **None**，对 round-2 的 window/history/state 也全 **None**；round-2 对 round-1 三者全 None；各自 round 对自身 window 梯度非零（.522/.467/.887）；round-3 梯度仍到达 wq/wk/wv/wo/W_s/W_b/encoder（全 >0）。→ **无跨轮 BPTT，当前轮梯度完整**，与代码一致。
- 注：修复前后 pilot 分数差 ≤0.2pp（lead/runner 报告），与“BPTT 非本任务结果来源”一致。

### 6.4 反泄漏（静态 + 实证）

- Actor 输入恒为 10 维 `[onehot(f,2), onehot(y,4), guidance(4)]`（B0 6 维仅 f,y）；`g`、`r_slow`、`surprise` 只在 Actor 动作之后写入 Thinker 邮箱；无任何调用点把 g/r/surprise 传给 `actor_forward`。B2b guidance 全零；B0 无 guidance/Thinker/history。
- `make_message` 的 `r_slow/surprise` 由**实际** `argmax(slow_logits)` 与 g 比较得到（3 个 A→T 站点：T1/B2a/B2b；B1 暂停用 paused=True 零反馈），无 teacher-forcing slow 的站点。
- 训练/测试种子不相交（§4）；`train_run` 不含 `TEST_CFG`/700000、仅以 dev 评估；`run_single` 先训练后 test；`evaluate` 无梯度/无优化器；test episodes 现场由 test seed 生成、不参与训练或模型选择。B2b≈B0 实证佐证 Actor 无其它 g 通道。
- 注：`eval-ckpt` 5 个 ckpt 复评与报告一致（§2.4）；test 集对 CUDA generator 固定（§2.5 设备 caveat）。

---

## 7. H3：预注册 FAIL + post-hoc real-time 探索（本审计最关键判断）

### 7.1 预注册 H3（正式证据：`async_dual_bench.json`，21:16，compute-only；未改动）

| 判据 | 独立重算 | 结果 |
|---|---|---|
| T1 p50 ≤ 1.5×B0 | 0.3492 vs 0.9712 ms = **0.3595×** | PASS |
| T1 p95 ≤ 2.0×B0 | 0.7728 vs 2.0119 ms = **0.3841×** | PASS |
| T1 无 D× 停顿 | max 1.3958 ms = 1.437×p50(B0)；≥4×/≥D×p50(B0) tick = 0/0；trigger-phase p50/B0 p50=0.474；p99(T1)/p50(B0)=1.04 | PASS |
| B1_trigger p50 ≥ 4×B0 | **0.6736 vs 0.9712 ms = 0.6936×**；逐 seed 1.024×/0.739×/0.739× | **FAIL（汇总+3/3 seeds）** |
| **H3 合取** | 4 项须全过 | **FAIL** |

- 证据链核验：`shared_gpu=False`、`exclusive.enforced=True`、11 次快照（前/每 block 后/后）独立扫描：其它 python=0、其它 compute app=0、busy GPU=0；`other_python_seen=[]`、`gpu_competitors_seen=[]`、`cpu_cotenancy_seen=[]`；3 seeds × 3 变体；`T/K/D=128/24/8`；raw actor/trigger 数组齐全；pooled/per-seed n、p50、p95、p99、mean、min、max 从原始样本重算与报告 **0 mismatch**；B1 每 seed 50 trigger ticks（10 eps×5），400 paused ticks（10×40），`missed_action_ticks=12800`（400×32），actor samples=880=1280−400；T1/B0 全 1280 actor samples；bench 自身 `H3=FAIL` 与独立重算一致。
- 机制：B1 的 D=8 延迟是**暂停 8 个动作时隙**；compute-only 的 trigger 只量 Thinker round + resume Actor 前向（0.674 ms），不含 8 个被跳过的实时时隙；而 B0 是参数对齐的宽 top-1 MoE（0.971 ms/tick），T1 Actor 是窄 MLP（0.349 ms）。因此 compute-only 下 B1 trigger **本来就不会**出现 ≥4×B0 的算力尖峰。**按预注册文本与三方 21:00 对齐的 bench 操作化，H3=FAIL 是真实结果，保留。**

### 7.2 post-hoc real-time tick-slot（`async_dual_bench_realtime.json`，21:26–21:27；非预注册）

- **框架**：`meta.post_hoc=True`、`preregistered_primary=False`、`TICK_MS=2.5ms`、`verdict.kind=post_hoc_exploratory`、`verdict.preregistered_H3=FAIL`；`preregistered_reference` 逐项复现 21:16 原始 bench（H3=FAIL；池化 ratios 逐位相同）；原始 `async_dual_bench.*` 未动（哈希相同）。`prereg` 的 `prereg_H3_amendment_is_posthoc_only` 在 21:20 修订后 PASS（不再称“主判据”）。
- **真实时钟核验（不是公式填充）**：10,320 个 actor tick 的原始 wall 数组齐全；逐 tick 恒等：`slot=t·2.5ms`、`slip=actual_start−slot≥0`、`compute=action_available−actual_start`、`response=action_available−slot`、`actor_response_ms` 别名；**0 违例**（10,320 ticks）。
  - slip：总体 p50 **0.0007 ms**、p95 0.0033 ms；**T1** p99 0.0092 ms / max 0.0935 ms；**B1** p99 0.0025 ms / max 0.4498 ms；**B0** p50 0.0005、p95 0.0045、p99 **4.917 ms**、max **12.491 ms**、**140 ticks >1 ms**（3,840 中 3.6%）——**B0 自身 top-1 MoE 计算有时超过 2.5 ms 时隙**（B0 compute p95≈1.7–2.8 ms，max 3.86 ms），下一 tick 起步被推迟。这是真实发现/限制：B0 在 2.5 ms 实时时隙下会偶发 overrun；其 response 含 slip，**对 T1/B1 的比例更有利（保守）**。
  - B1 trigger：150 个（3 seeds×10 eps×5），逐一由**绝对 perf_counter 时间戳** `action_available_abs − trigger_slot_start_abs` 重算；几何恒等全过：`pause_slots_ms=20`、`resume=trigger+8 slots`、`slip_resume`、`actor_resume`、`true_response = 20 + slip_resume + actor_resume`（≤1e-6）、`compute_only=thinker+actor_resume`；**`response_ms` 记录值与绝对时间戳差 0 违例**（t=120 的 30 个全部修正后 20.2–20.6 ms）。
  - T1 trigger/nontrigger 样本严格按 `tick_thinker_inflight` 切分（0 违例）；pooled/per-seed 统计从 raw 重算与报告 **0 mismatch**；ckpt 哈希与最终 runs 对应。
- **独立重算结果**（真实 wall 差，B1 trigger 用绝对时间戳）：

| 口径（real-time response） | 独立重算 | 预注册阈值 | 结果 |
|---|---|---|---|
| T1 p50 / B0 p50 | 0.3646 / 1.0285 ms = **0.3545×** | ≤1.5× | PASS |
| T1 p95 / B0 p95 | 0.8024 / 2.2208 ms = **0.3613×** | ≤2.0× | PASS |
| T1 无 D× 停顿 | max 1.284 ms = 1.248×p50(B0)；≥4×/≥D× 的 tick=0/0 | 无 D× | PASS |
| B1 trigger p50 / B0 p50 | 20.2538 / 1.0285 ms = **19.6925×** | ≥4× | PASS（post-hoc） |
| 逐 seed T1 p50/B0 | 0.779× / 0.282× / 0.343× | ≤1.5× | 3/3 PASS |
| 逐 seed T1 p95/B0 | 0.544× / 0.113× / 0.450× | ≤2.0× | 3/3 PASS |
| 逐 seed B1 trigger p50/B0 | **29.78× / 17.55× / 20.66×** | ≥4× | 3/3 PASS |
| **robustness：对 B0 compute-only p50（去 slip）** | T1 p50 **0.3556×**、T1 p95 0.4128×、B1 trigger **19.756×** | 同阈值 | 仍全 PASS |
| 同一 run 的 compute-only 视图 | T1 .353×/.412×；B1 trigger 0.8156/1.0252 = **0.7955×** → FAIL | ≥4× | FAIL（与正式 compute-only 一致） |

- **独立判定**：
  - **预注册 H3 = FAIL**，不因 real-time 结果改写；`all_checks_pass=False`。
  - **post-hoc real-time（探索）= PASS**：真实时钟、真实时间戳、3/3 seeds、且对“B0 去掉 overrun slip”仍稳健；**但 `TICK_MS=2.5ms` 是事后选定（>B0 p95 2.012 ms 留裕量）、时隙口径未预注册、且是在看到 compute-only FAIL 后新增**。它支持的解释是：**B1 的 ~D× 响应等待来自 8 个被跳过的实时动作时隙（8×2.5=20 ms）+ resume，而非 Thinker 算力（compute-only 0.69–0.80×B0）或 T1 被阻塞（T1 两口径均远低于 B0）**。
  - **B0 overrun caveat**：在 2.5 ms 时隙下 B0（宽 MoE）p99 slip 4.9 ms、max 12.5 ms，会抬高 B0 的 response p50/p95，从而使 T1/B1 的 real-time 比值更漂亮；但 T1 自身 compute 0.35–0.53 ms 远小于 B0，且用 B0 compute-only 作分母仍 PASS；此限制必须随 real-time 结果一起披露。
  - **不接受**把 real-time 称为“主判据/预注册 H3 PASS”；lead 在 21:20 修订 §P 后已按“预注册 FAIL + post-hoc 探索”呈现，summary 亦如此（verify 的 `summary_h3_preregistered_fail_and_realtime_posthoc` 等 7 项 PASS）。

### 7.3 real-time bench 的 t=120 bug（审计发现；已修；正式数据干净）

- Smoke 数据（21:24，`async_dual_bench_realtime_smoke.*`）：B1 s0 trigger[4]（t=120，`resume_synthetic=True`）`trigger_slot_start_abs=97741.2149237`、`action_available_abs=97741.2351418` → 真实差 **20.218 ms**，但记录 `response_ms=latency_ms=2.718 ms`；差 17.5 ms=7×2.5 ms。原因：`run_b1_rt` 在循环 t=127 内用 `slot_host`（=origin+127×2.5ms）而非 `trig["trigger_slot_start_abs"]`（t=120）计算 response（`async_dual_bench_realtime.py` 旧 L463）。仅影响 t=120 的 synthetic trigger（每 episode 1/5）；p50 仍≈20 ms（80% real-resume 正确），但逐 trigger 值/均值错误。
- 审计立即告知 timer/lead；timer 修为 `(m["host_end"] − trig["trigger_slot_start_abs"])*1000` 并重跑 formal（21:26:51；新脚本 21:26:06）。正式数据：150/150 trigger 的 `response_ms` 与绝对时间戳差一致（t=120 的 30 个 20.2–20.6 ms）；`rt_t120_recorded_response_not_undercounted` PASS；旧 bug 版本仅留在 smoke 文件。审计在重算中一律用**绝对时间戳差**（不依赖记录的 response 字段），结论与修后数据一致。

---

## 8. 审计发现/事故清单（按时间）

| # | 发现 | 处置 | 审计复核 |
|---|---|---|---|
| F1 | **pre-detach BPTT**：`Thinker.forward`/`forward_episodes` 未 detach history/state_k → 跨轮反传，违反 prereg §2.1；首轮 pilot gate 还因 `T1−B1` 符号写反显示 FAIL | 21:08–21:09 修 detach + gate 符号（`d>=0.03`）+ flops 旧注释；pre-detach pilot 归档；post-fix pilot 重跑 8/8 PASS；Phase 1 重训 | 现版 3 轮 autograd 探针：跨轮梯度全 None、当前轮全非零；pilot/Phase1 seed0 逐位一致；旧 pilot 不用于正式证据 |
| F2 | **flops.json/代码旧注释**（“34 unused param_pad / 8 experts”）与常量 E=5、pad=1165 不符 | 21:09 更新为 E=5/H0=172/pad=1165/raw=11245/total=12410；新增 FlopCounter crosscheck | `flops_json_notes_factually_consistent` PASS；独立重算 FLOPs 与 runs/flops.json 0 偏差 |
| F3 | **B1 预注册上界 .6667 vs 实际调度**：T=128 仅 5 个 trigger→40 paused→精确 cap 88/128=.6875；B1 前 24 tick 无 guidance→schedule-aware ideal .6219 | 作为口径披露写进 §P/verify/summary；gate 保留更严的 ≤.6667；阈值不变 | 三口径 + 实测 .6215 一致；`b1_trained_consistent_with_bounds` PASS |
| F4 | **H3 口径缺失 / post-hoc real-time**：compute-only 只测 Thinker+resume compute（B1 trigger .69×B0 → FAIL），未含 D 个暂停时隙；real-time 时隙口径后补（TICK_MS=2.5 事后选） | 原始 bench 保留不动；新增独立 realtime 文件（post_hoc 标志）；§P 21:20 修订为“预注册 H3=FAIL；real-time 仅探索”；不得改主判据 | 预注册 H3 仍 FAIL（verify 2 个 gating FAIL）；real-time 以绝对时间戳独立重算 PASS；`prereg_H3_amendment_is_posthoc_only` PASS；`all_checks_pass=False` |
| F5 | **real-time t=120 bug**（上述 §7.3） | timer 修 + 重跑 formal；smoke 留档 | 150/150 trigger 绝对时间戳一致；旧 bug 0 个 |
| F6 | **B0 overrun**：2.5ms 实时时隙下 B0 自身 MoE 偶发超时（slip p99 4.9ms/max 12.5ms，140/10320 tick >1ms） | 记录为 real-time 解释的 caveat；不影响预注册 H3 | slip 逐变体统计；对 B0 compute-only 分母的稳健性检验仍 PASS |
| F7 | **设备相关 RNG**：torch.Generator(cuda) vs CPU 同 seed 抽不同 episodes | 审计用 CUDA generator 复算（与报告一致）；写入可复现性 caveat | CUDA 下 B0-Bayes .650082 与报告逐位同；CPU 差 ~1e-3（抽样） |
| F8 | **pilot/final hash 差**（D08D85…→FB2EC2…） | 仅非训练代码改动；不重跑 pilot；以 Phase 1 seed0 精确复现 pilot 佐证 | 5 个 seed0 score 与 pilot 逐位相同（max\|Δ\|=0）；`async_dual_runner_check.json` 亦记录 |
| F9 | **B0 用 E=5 而非 prereg 举例的 E=8** | prereg 允许“选择 H0,E”；§P 记录 E=5/H0=172/pad=1165 | B0 仍严格 reactive；param 0% 差、FLOPs −4.45%；函数类上限 .65 不变 |
| F10 | **Attention 行为贡献小**：T1 history 消融仅 +0.24pp belief/+0.06pp score；B1 0；B2a score −0.17pp | 计算/梯度参与 PASS；幅度写入 summary/§P；“未做独立 no-attention 对照”已列未做 | 消融独立复算与 diag 0 mismatch；不能把 H1/H2 归因于 attention |
| F11 | **summary 初版格式与 verify 解析不匹配**（compact `.6501±.0023`、preamble 含 H1/H2/H3 混排） | 修 verify 解析（compact 数字、跳过 blockquote）；lead 加 4-decimal 核对表与 B1 三口径/消融说明 | summary 7/7 PASS；`all_checks_pass=False` 一致 |

---

## 9. 审计限制（未做/不可外推）

- 未重训/未改任何模型/数据；不对“换种子/换任务/更大模型”外推；仅 3 seeds、无显著性检验（预注册要求 3/3 与 5pp，已满足）。
- 未独立实现一个训练器复现训练曲线；训练可复现性由 pilot/Phase1 seed0 逐位一致 + ckpt 复评 + 固定数据 seed 公式佐证。
- 未做 T2（shared vs split）；未做独立 no-attention 对照；attention 结论限于“前向/梯度参与 + 消融幅度小”。
- H3 real-time 的 `TICK_MS=2.5ms` 是事后选择；不同时隙会成比例改变 B1 trigger 响应（比例阈值 ≥4× 在 B0 实时/compute 分母下对 TICK≥~0.4ms 均成立，但该口径本身未预注册）。
- 测试/诊断 episode 依赖 CUDA generator；跨设备**不是**同一组 episodes（统计等价）。
- 审计机为同一台 Windows/RTX 5080；未做跨机器重复。`async_dual_summary.md`、`prereg` §P 与 `async_dual_runner_check.json` 由 lead/runner 撰写；本审计只对数字/口径/一致性负责。

---

## 10. 给 lead 的结论与入库建议

1. **可入库的判定**：`H1=PASS`、`H2=PASS`、`H3_preregistered=FAIL`、`H3_realtime_posthoc_exploratory=PASS`（仅探索，带 `TICK_MS=2.5ms` 事后选择与 B0 overrun caveat）、`all_checks_pass=False`。
2. **summary/§P 已按此表述**（本审计核对的 `async_dual_summary.md` 21:32:22 版：H1/H2 PASS、H3 预注册 FAIL、real-time post-hoc PASS 仅探索、BPTT/detach、B0 E=5/H0=172/pad=1165、B1 三口径、t=120 bug/修复、attention 消融、`all_checks_pass=False` 均在；7/7 摘要一致性 PASS）。若此后 summary/prereg 再改动，需重跑 `async_dual_verify.py` 确认。
3. **不要**把 real-time 写成预注册 H3 PASS；**不要**删 `async_dual_bench_compute_only.*` 或改原始 `async_dual_bench.json`（哈希已记录）。
4. 审计产物：`async_dual_verify.py`（可复跑，约 2–3 s）、`async_dual_verify.json`、`async_dual_verify.log`、本 `async_dual_audit.md`。复跑命令：`& D:\python1123\python.exe async_dual_verify.py`（需 CUDA 以精确复现 test/probe episodes；退出码 1 表示 `all_checks_pass=False`，属预期）。

---

*审计结束。独立重算优先于 summary；所有 FAIL 保留、阈值未改；`all_checks_pass=False` 是预注册 H3 的真实 FAIL，不是审计脚本失败。*

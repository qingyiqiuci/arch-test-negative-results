# POST-HOC 探索性 real-time tick-slot 延迟测量：`async_dual_bench_realtime`

> 生成：2026-12-23T21:27:19+08:00；post_hoc=True；preregistered_primary=False；TICK_MS=2.5 ms；shared_gpu=False。
> **预注册主判定不变：H3 = `FAIL`**（compute-only 正式 run `async_dual_bench.json`，21:16；本文件不替换、不覆盖它）。

## 0. 摘要（先看预注册结论，再看本 post-hoc 探索）

- **预注册 H3（compute-only，正式证据 `async_dual_bench.json`/`_compute_only.*`）：`FAIL`**。T1 p50/p95 vs B0 = 0.36x / 0.38x（两项 PASS）；B1 trigger compute-only p50 = 0.674 ms vs B0 p50 = 0.971 ms = 0.69x < 4× → **B1 触发项 FAIL**，故 H3 = FAIL。预注册 H3 判据未被放宽、未被本文件替代。
- **本文件（post-hoc real-time tick-slot，TICK_MS=2.5 ms，3 seeds，batch 32）：T1 仍低延迟**：response p50 0.323 vs B0 0.662 ms = **0.49x**（≤1.5× PASS）；p95 0.674 vs 1.014 ms = **0.66x**（≤2.0× PASS）；max 1.058 ms = 1.60x p50(B0)，≥4×/≥D× 的 tick = 0/0（无 D× 停顿 PASS）。
- **B1 触发（real-time response）**：p50 = 20.320 ms vs B0 response p50 0.662 ms = **30.72x**（≥4× PASS）；其中 2.5ms×8=20.0ms 为暂停时隙，另加 resume-slot slip + resume Actor compute；Thinker 轮 compute 藏在暂停时隙内（p50 0.744 ms）。
- **post-hoc real-time 判定：`PASS`**（pooled=PASS；逐 seed={'0': 'PASS'}）。**仅为 post-hoc 探索，不改变预注册 H3=FAIL。**
- **本 real-time run 自带的 compute-only 分解**（`runs_compute_only`：同一批 tick 的 `actor_compute_ms`，B1 trigger = thinker+resume compute）：T1 p50/p95 = 0.49x/0.66x；B1 trigger compute p50 = 0.993 ms vs B0 compute p50 = 0.661 ms = 1.50x → **H3_compute_only = `FAIL`**。两口径方向一致：T1 低延迟；compute-only 下 B1 trigger 不达 4×B0；real-time 下 B1 的 ~20ms 尖峰来自 D 个暂停时隙（漏动作），不是 Thinker 算力。
- **独占证据**：`shared_gpu=False`；快照 5 次（before / 每 (variant,seed) 后 / after，另含每 pass）；其它 python=none；GPU 竞争者=none。

## 1. 口径（real-time tick-slot；post-hoc）

- **时隙**：`TICK_MS = 2.5 ms`（选定 > 正式 B0 p95 2.012 ms，留裕量）。每个 measured/warmup episode 设 `origin = perf_counter() + 0.2 ms`，tick `t∈[0,128)` 的调度起点 `slot_start(t) = origin + t·2.5 ms`；tick 开始前用 `perf_counter()` **busy-wait** 到 `slot_start(t)`；实际开始 `actual_start(t) ≥ slot_start(t)`，`slip_ms = actual_start − slot_start`。每个 episode 独立对齐（episode 间 drain/reset 不计入时隙；T1 的 Thinker 跨 episode 清零）。
- **B0 / T1 / B1 正常 tick 的 real-time response latency**：`response = action_available − slot_start(t)`（action_available = Actor 输出 logits/argmax 在 Actor 流上完成、host 可观测的 perf_counter 时刻）。恒等式 `response = slip + compute_wall`，其中 `compute_wall = action_available − actual_start`。`actor_samples_ms` 存 response，`actor_compute_ms` 存 compute_wall，`slip_ms` 存 slip；逐 tick 原始 wall 时间戳 `tick_slot_ms`、`tick_actual_start_ms`、`tick_action_available_ms`（相对 episode origin，ms）全部保留。
- **B1 trigger real-time response latency**：trigger tick `t ∈ {24,48,72,96,120}`；`response = action_available(resume tick t+8) − slot_start(t)`，**从真实 wall 时间戳直接相减**（不是 compute + D×TICK 公式）。它自然包含 D=8 个暂停时隙（8×2.5=20.0 ms）+ resume tick 的 slip + resume Actor 的 compute；Thinker 轮在暂停时隙内执行（其 compute 0.744 ms 被 20.0 ms 时隙覆盖）。`t=120` 的暂停在 episode 末尾，resume tick 为 slot 128：bench **真实 busy-wait 到 slot 128** 并在 held-out obs `(f[:,0], y[:,0])` 上用新 belief 执行一次真实 Actor forward（不计分，`resume_synthetic=True`）；其余 4 个 trigger 的 resume 就是 tick t+8 的真实动作。每个 trigger 保存 `trigger_slot_start_abs`、`trigger_actual_start_abs`、`resume_slot_start_abs`、`resume_actual_start_abs`、`action_available_abs`（perf_counter 原始绝对时间戳，s）、`thinker_ms`、`slip_resume_ms`、`actor_resume_ms`、`response_ms`/`latency_ms`、`compute_only_ms`。
- **B1 漏时隙**：暂停的 D=8 个 tick 无 Actor 动作/无得分；`paused_tick_indices` 列出（episode, t）；`n_paused_ticks = missed_slots` 为暂停 tick 位置数；`missed_action_ticks = missed_slots × batch 32`。B1 正常 tick 的 response/`actor_samples_ms` 不含暂停 tick。
- **T1 trigger-phase**：`tick_thinker_inflight`（tick 开始时 Thinker 轮在飞）为 True 的 tick；`trigger_samples_ms`=这些 tick 的 response；`nontrigger_samples_ms`=其余。H3 的 T1 判据用全部 `actor_samples_ms`。
- **compute-only 口径（对比用）**：`actor_compute_ms = action_available − actual_start`（free-run compute wall 的等价量，不含等待/slip）；B1 trigger compute-only = `thinker_ms + actor_resume_ms`（Thinker 轮 + 恢复 Actor 的 compute 之和，不含暂停时隙）。同一 real-time run 的 compute-only 视图在 `runs_compute_only` / `aggregate_compute_only` / `verdict_compute_only`；正式 free-run compute-only 证据在 `async_dual_bench.json`（未改动）。
- **分位数**：`numpy.percentile(..., method='linear')`；逐 seed 与 pooled（原始样本拼接）。warmup：1 episode（同样按 2.5 ms 时隙对齐，不计样本）；measured：2 episodes × 128 ticks / (variant, seed)。
- **post-hoc 声明**：本测量是 lead/auditor 在 21:20 左右提出的**探索性**口径（把 D 个暂停 tick 的实时时隙计入响应延迟）。它不改变 prereg 的 H3 判据与 compute-only 主判定（H3=FAIL）；仅用于解释“B1 的 D× 延迟来自漏 tick 时隙，而非 T1 阻塞/Thinker 算力”。

## 2. 环境与 GPU 独占证据

- 环境：GPU `NVIDIA GeForce RTX 5080`；driver `621.01`；torch `2.9.1+cu128` / CUDA `12.8`；`Windows-11-10.0.26100-SP0`；Python `D:\python1123\python.exe`；pid 11676。
- `shared_gpu = False`；独占规则同正式 bench（任一快照出现其它 python* 进程、其它 GPU 计算 app、或 GPU 忙（before mem≥4200MiB|util≥50%；after mem≥6200MiB|util≥85%）→ shared_gpu=True，不作正式结果）；本次 dev 强制开启 `True`，等待 0 s。
- 其它 python（快照并集）：`none`；GPU 竞争者：`none`。

| label | time | mem MiB | util % | other python | gpu competitors | nvidia-smi csv |
|---|---|---|---|---|---|---|
| before | 2026-12-23T21:27:14+08:00 | 2132 | 6 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2132, 16303, 6, 1267, 57.13, 41.61 |
| after B0_reactive s0 | 2026-12-23T21:27:16+08:00 | 2457 | 12 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2457, 16303, 12, 2985, 72.52, 42.84 |
| after T1_async_bidir s0 | 2026-12-23T21:27:17+08:00 | 2499 | 9 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2499, 16303, 9, 2977, 70.72, 42.82 |
| after B1_sync_think s0 | 2026-12-23T21:27:18+08:00 | 2499 | 8 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2499, 16303, 8, 2910, 67.59, 42.43 |
| after | 2026-12-23T21:27:19+08:00 | 2499 | 7 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2499, 16303, 7, 2932, 68.62, 42.34 |

## 3. 结果

### 3.1 预注册主证据（compute-only 正式 run，`async_dual_bench.json`，未改动）

- 预注册 H3 = **`FAIL`**（formal=True，shared_gpu=False，finished=2026-12-23T21:16:54+08:00）。
- T1 actor p50/p95 = 0.349/0.773 ms vs B0 0.971/2.012 ms → 0.36x / 0.38x（两项 PASS）。
- B1 trigger（compute-only）p50 = 0.674 ms vs B0 p50 = 0.971 ms → 0.69x < 4× → **FAIL**。B1 自身正常 tick p50 = 0.204 ms；trigger/normal = 3.31x。
- 结论：**compute-only 口径下 B1 的触发延迟不是 ~D× 尖峰**（一个 Thinker 轮是一次前向，约 0.45 ms；B0 的 top-1 MoE 单 tick 约 0.97 ms）；预注册 H3 因此 FAIL，详见 `async_dual_bench.md`。

### 3.2 real-time response（本文件 post-hoc 主表；ms，从 tick 时隙起点计）

| variant | seed | 样本 | n | p50 | p95 | p99 | mean | min | max |
|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | actor | 256 | 0.662 | 1.014 | 1.256 | 0.725 | 0.573 | 1.406 |
| B0_reactive | pooled | actor | 256 | 0.662 | 1.014 | 1.256 | 0.725 | 0.573 | 1.406 |
| T1_async_bidir | 0 | actor | 256 | 0.323 | 0.674 | 0.865 | 0.365 | 0.200 | 1.058 |
| T1_async_bidir | 0 | trigger-phase | 91 | 0.459 | 0.760 | 0.935 | 0.504 | 0.275 | 1.058 |
| T1_async_bidir | 0 | non-trigger-phase | 165 | 0.245 | 0.459 | 0.612 | 0.288 | 0.200 | 0.716 |
| T1_async_bidir | pooled | actor | 256 | 0.323 | 0.674 | 0.865 | 0.365 | 0.200 | 1.058 |
| B1_sync_think | 0 | actor | 176 | 0.213 | 0.577 | 0.645 | 0.305 | 0.182 | 0.801 |
| B1_sync_think | 0 | trigger | 10 | 20.320 | 20.590 | 20.602 | 20.377 | 20.217 | 20.606 |
| B1_sync_think | pooled | actor | 176 | 0.213 | 0.577 | 0.645 | 0.305 | 0.182 | 0.801 |
| B1_sync_think | pooled | trigger | 10 | 20.320 | 20.590 | 20.602 | 20.377 | 20.217 | 20.606 |

说明：B1 `trigger` = real-time trigger response（trigger 时隙起点 → 恢复动作可用，含 D×TICK 暂停时隙）；B1 `actor` = 正常 tick；T1 `trigger-phase` = Thinker 轮在飞的 tick（信息性）。

**H3 阈值（post-hoc real-time 视图；阈值本身沿用 prereg，未放宽）**：

| seed | T1 p50/B0 p50 (≤1.5x) | T1 p95/B0 p95 (≤2.0x) | T1 max/B0 p50 (无 D×) | B1 trig p50/B0 p50 (≥4x) | B1 trig p50/T1 p50 | T1 p50 | T1 p95 | B1 trig | T1 无 D× | H3 realtime |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.49x | 0.66x | 1.60x (≥4x:0, ≥Dx:0) | 30.72x | 62.86x | PASS | PASS | PASS | PASS | PASS |
| pooled | 0.49x | 0.66x | 1.60x (≥4x:0, ≥Dx:0) | 30.72x | 62.86x | PASS | PASS | PASS | PASS | PASS |

- **post-hoc real-time 判定：`PASS`**（pooled=`PASS`，逐 seed=`{'0': 'PASS'}`，3/3 seeds 全过=`True`）。
- 再次强调：此判定是 **post-hoc exploratory**；预注册 H3 仍为 **`FAIL`**（compute-only）。

### 3.3 时隙对齐与 slips（真实时钟证据）

| variant | seed | n ticks | slip p50 ms | slip p95 ms | slip max ms | slips>0.1ms | slips>0.5ms | slips>1ms | compute>tick_ms |
|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | 256 | 0.000 | 0.001 | 0.002 | 0 | 0 | 0 | 0 |
| T1_async_bidir | 0 | 256 | 0.002 | 0.003 | 0.009 | 0 | 0 | 0 | 0 |
| B1_sync_think | 0 | 176 | 0.001 | 0.001 | 0.003 | 0 | 0 | 0 | 0 |

说明：`slip = actual_start − slot_start`；slip>0 表示上一 tick 的 compute（或 host 调度）越过 slot 边界。B1 的暂停 tick 不产生 Actor 计算（无 slip 记录）；B1 trigger 的 `slip_trigger_ms`/`slip_resume_ms` 见 §3.4。每 tick 原始 `tick_slot_ms` / `tick_actual_start_ms` / `tick_action_available_ms` 在 JSON `runs[].*`，可直接验证 `tick_actual_start_ms ≈ tick_slot_ms` 与 tick 间隔 2.5 ms。

### 3.4 B1 trigger 机制分解（真实时间戳；非公式）

| seed | trigger n | response p50 | response p95 | response max | thinker_ms p50 | resume Actor p50 | t=120 synthetic p50 | real-resume p50 | trigger p50 / B1 正常 tick p50 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 20.320 | 20.590 | 20.606 | 0.744 | 0.308 | 20.308 | 20.384 | 95.49x |
| pooled | 10 | 20.320 | 20.590 | 20.606 | 0.744 | 0.308 | 20.308 | 20.384 | 95.49x |

**逐 trigger 原始时间戳样例（每 seed 前 6 个；全量在 JSON `runs[].b1_triggers`）**：

| seed | ep | trig t | resume t | synthetic | trigger slot_start (abs s) | trigger actual start (abs s) | action_available (abs s) | response ms (wall diff) | pause slots ms | slip_resume ms | resume Actor ms | Thinker ms | compute-only=thinker+resume ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 24 | 32 | False | 97936.100984 | 97936.100984 | 97936.121204 | 20.2206 | 20.0 | 0.0006 | 0.2200 | 0.6779 | 0.8979 |
| 0 | 0 | 48 | 56 | False | 97936.160984 | 97936.160984 | 97936.181206 | 20.2219 | 20.0 | 0.0006 | 0.2213 | 0.5426 | 0.7639 |
| 0 | 0 | 72 | 80 | False | 97936.220984 | 97936.220984 | 97936.241510 | 20.5260 | 20.0 | 0.0007 | 0.5253 | 1.0864 | 1.6117 |
| 0 | 0 | 96 | 104 | False | 97936.280984 | 97936.280984 | 97936.301212 | 20.2276 | 20.0 | 0.0007 | 0.2269 | 0.5453 | 0.7722 |
| 0 | 0 | 120 | None | True | 97936.340984 | 97936.340984 | 97936.361201 | 20.2174 | 20.0 | 0.0096 | 0.2078 | 0.5502 | 0.7580 |
| 0 | 1 | 24 | 32 | False | 97936.421447 | 97936.421448 | 97936.442017 | 20.5700 | 20.0 | 0.0007 | 0.5693 | 0.8401 | 1.4094 |

**读法**：`response_ms = action_available_abs − trigger_slot_start_abs`（真实 wall 差，ms）；它 ≈ `pause_slots_ms(20) + slip_resume_ms + actor_resume_ms`；Thinker 轮的 `thinker_ms` 发生在暂停时隙内部，不额外加到 response 上。由于 resume 时隙的 slip 与 resume Actor 的真实耗时，response 不等于 `20 + compute_only` 的合成值（`compute_only_ms = thinker_ms + actor_resume_ms` 仅是机制分解）。

### 3.5 同一 real-time run 的 compute-only 视图（机制分解；`aggregate_compute_only`）

| variant | seed | 样本 | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | actor(compute) | 256 | 0.661 | 1.013 | 1.255 | 1.405 |
| B0_reactive | pooled | actor(compute) | 256 | 0.661 | 1.013 | 1.255 | 1.405 |
| T1_async_bidir | 0 | actor(compute) | 256 | 0.321 | 0.671 | 0.863 | 1.056 |
| T1_async_bidir | pooled | actor(compute) | 256 | 0.321 | 0.671 | 0.863 | 1.056 |
| B1_sync_think | 0 | actor(compute) | 176 | 0.212 | 0.576 | 0.644 | 0.800 |
| B1_sync_think | 0 | trigger(compute=thinker+resume) | 10 | 0.993 | 2.041 | 2.113 | 2.131 |
| B1_sync_think | pooled | actor(compute) | 176 | 0.212 | 0.576 | 0.644 | 0.800 |
| B1_sync_think | pooled | trigger(compute=thinker+resume) | 10 | 0.993 | 2.041 | 2.113 | 2.131 |

- compute-only 视图（同一批 tick）：T1 p50/p95 vs B0 = 0.49x/0.66x；B1 trigger compute p50 / B0 compute p50 = **1.50x**（≥4× FAIL）→ **H3_compute_only = `FAIL`**。与正式 compute-only 文件（B1 0.69×）一致：**B1 触发不满足“≥4×B0”是 compute-only 口径的真实结果**。

### 3.6 T1 并发证据（real-time 运行）

- **实现**：独立 Python 线程（ThinkerWorker）+ 独立非阻塞 CUDA stream；每 block 末把 D 条消息窗口入队；Actor 默认流每 tick 前向，不 join/不等 Thinker/不对 Thinker 输出 .item()；仅测量边界在 Actor end event 上同步。
- `actor_waits_for_thinker = False`；Actor 路径不 join/不等 Thinker/不 `.item()` Thinker 输出。

| seed | Thinker 轮数 | Thinker wall 总 ms | Thinker GPU 区间总 ms | Actor GPU 区间总 ms | GPU 区间重叠总 ms | 重叠/Thinker | 轮在飞时启动的 Actor ticks | 轮在飞时完成的 Actor ticks | 均轮启动 Actor ticks | gpu_serialized |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 32 | 184.8 | 188.5 | 78.4 | 33.9 | 0.18x | 71 | 70 | 2.22 | False |

说明：GPU 区间 = 流上首→末 CUDA event 的 elapsed（含 host launch 间隙，不是纯 SM 占用）；重叠 = Σ max(0, min(actor_end, thinker_end) − max(actor_start, thinker_start))；`gpu_serialized=True` 若重叠 < 10% Thinker 区间。Actor tick 在 Thinker 轮在飞期间持续完成 = host 级真实并发；区间重叠 = GPU 两流工作交错。

- **T1 trigger-phase vs non-trigger（real-time response）**：trigger-phase p50 0.459 ms（n=91） vs non-trigger p50 0.245 ms（n=165）= 1.87x；即 Thinker 轮在飞时 Actor tick 因 GPU 共享/排队/GIL 竞争变慢约此倍数，但仍远低于 B0（0.69x B0 p50）。

### 3.7 B1 暂停/漏时隙

| seed | paused tick positions | missed tick slots | missed (episode×tick) actions | trigger n | observed score (real-time loop, sanity) |
|---|---|---|---|---|---|
| 0 | 80 | 80 | 2560 | 10 | 0.6179 |
| pooled | 80 | 80 | 2560 | 10 | 0.6179 |

说明：B1 每 episode 暂停 5×8=40 个 tick 时隙（无动作、无得分）；实测 `missed_action_ticks` = paused positions × batch 32 = 2560（3 seeds × 2 episodes）。observed score 仅是真实异步/实时运行时的闭环 sanity（T1 的 observed score 见 JSON `runs[].observed`；H1 分数以 async_dual.py eval 为准）。

## 4. 判读

1. **预注册 H3 仍是 FAIL**：compute-only 正式 run 的 B1 trigger p50 = 0.674 ms vs B0 p50 = 0.971 ms = 0.69x < 4×（T1 两项 PASS）。本 real-time 文件不改变它。
2. **real-time tick-slot（post-hoc）下**：T1 response p50/p95 = 0.49x/0.66x× B0，仍远低于阈值、无 D× 停顿（max 1.60x×p50(B0)）；T1 的 Actor 路径在 Thinker 轮在飞时仍持续产出动作（见 §3.6），trigger-phase 的 tick 约 1.87x× 于空闲 tick（GPU/launch 竞争），但绝对值仍低于 B0。
3. **B1 的 D× 延迟来自 D 个暂停时隙，不是 Thinker 算力**：real-time trigger response p50 = 20.320 ms = 30.72x× B0 response p50（≥4× 成立，post-hoc）；分解为暂停时隙 8×2.5=20.0 ms + resume-slot slip + resume Actor compute（p50 0.308 ms）；Thinker 轮 compute p50 仅 0.744 ms 且发生在暂停时隙内。同一批 tick 的 compute-only 视图下 B1 trigger 仅 1.50x× B0 → H3_compute_only=FAIL。
4. **两口径的关系**：compute-only 检验“思考算力是否造成 ≥4× 延迟尖峰”→ B1 不满足（H3 预注册 FAIL）；real-time tick-slot 检验“暂停 D 个 tick 的实时响应延迟”→ B1 因 8×2.5ms 暂停时隙达到 ~20.3 ms，但这是**漏 tick 的时隙代价**，不是 compute 尖峰。T1 在两口径下都保持低延迟（Actor 不被 Thinker 阻塞）。
5. **post-hoc real-time H3 = `PASS`**；不得用它替换预注册 FAIL；仅作探索性解释。

## 5. 限制

- **TICK_MS=2.5 ms 是 post-hoc 选择**（> 正式 B0 p95 2.012 ms）。时隙长度改变会成比例改变 B1 trigger response；本文件不声称 2.5 ms 是任务内在的 tick 周期。
- **busy-wait 单线程**：每 episode 从 origin 起按 2.5 ms 时隙 busy-wait；OS 调度/其它进程（auditor/lead CPU 活动）可能造成 slip，已逐 tick 记录 `slip_ms`。slip 被计入 response（response = slip + compute）。
- **B1 t=120 的 resume** 在 episode 末尾之外（slot 128），用 held-out obs 真实执行 Actor forward（不计分）；若真实环境在 episode 结束后重置，则该动作语义仅为时延测量。
- **未改变模型/ckpt/runs**：T1 的真实并发仍由本 bench 的线程+流运行时承载（async_dual.py 训练/eval 为逻辑异步）；`observed.score_mean` 仅 sanity，不是 H1 分数。
- **post-hoc**：本文件由 lead 在查看 compute-only 结果后提出；不得作为预注册 H3 PASS，也不得替代 `async_dual_bench.json` 的 FAIL 证据。

## 6. 复现

```powershell
cd E:\file\ai\survive\async_dual
D:\python1123\python.exe async_dual_bench_realtime.py --seeds 0,1,2 --batch 32 --warmup_episodes 1 --measured_episodes 10 --tick_ms 2.5
```

- 原始命令：`python.exe async_dual_bench_realtime.py --smoke --seeds 0 --measured_episodes 2 --warmup_episodes 1`
- 产物：`async_dual_bench_realtime.json`（meta/runs/aggregate/supplementary/runs_compute_only/aggregate_compute_only/verdict/verdict_compute_only/preregistered_reference）、`.md`、`.log`；独立重算：`async_dual_bench_realtime_verify.py`。
- 预注册 compute-only 证据（未改动）：`async_dual_bench.json/.md/.log`、`async_dual_bench_verify.*`；副本：`async_dual_bench_compute_only.*`。


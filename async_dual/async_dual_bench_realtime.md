# POST-HOC 探索性 real-time tick-slot 延迟测量：`async_dual_bench_realtime`

> 生成：2026-12-23T21:26:51+08:00；post_hoc=True；preregistered_primary=False；TICK_MS=2.5 ms；shared_gpu=False。
> **预注册主判定不变：H3 = `FAIL`**（compute-only 正式 run `async_dual_bench.json`，21:16；本文件不替换、不覆盖它）。

## 0. 摘要（先看预注册结论，再看本 post-hoc 探索）

- **预注册 H3（compute-only，正式证据 `async_dual_bench.json`/`_compute_only.*`）：`FAIL`**。T1 p50/p95 vs B0 = 0.36x / 0.38x（两项 PASS）；B1 trigger compute-only p50 = 0.674 ms vs B0 p50 = 0.971 ms = 0.69x < 4× → **B1 触发项 FAIL**，故 H3 = FAIL。预注册 H3 判据未被放宽、未被本文件替代。
- **本文件（post-hoc real-time tick-slot，TICK_MS=2.5 ms，3 seeds，batch 32）：T1 仍低延迟**：response p50 0.365 vs B0 1.029 ms = **0.35x**（≤1.5× PASS）；p95 0.802 vs 2.221 ms = **0.36x**（≤2.0× PASS）；max 1.284 ms = 1.25x p50(B0)，≥4×/≥D× 的 tick = 0/0（无 D× 停顿 PASS）。
- **B1 触发（real-time response）**：p50 = 20.254 ms vs B0 response p50 1.029 ms = **19.69x**（≥4× PASS）；其中 2.5ms×8=20.0ms 为暂停时隙，另加 resume-slot slip + resume Actor compute；Thinker 轮 compute 藏在暂停时隙内（p50 0.567 ms）。
- **post-hoc real-time 判定：`PASS`**（pooled=PASS；逐 seed={'0': 'PASS', '1': 'PASS', '2': 'PASS'}）。**仅为 post-hoc 探索，不改变预注册 H3=FAIL。**
- **本 real-time run 自带的 compute-only 分解**（`runs_compute_only`：同一批 tick 的 `actor_compute_ms`，B1 trigger = thinker+resume compute）：T1 p50/p95 = 0.35x/0.41x；B1 trigger compute p50 = 0.816 ms vs B0 compute p50 = 1.025 ms = 0.80x → **H3_compute_only = `FAIL`**。两口径方向一致：T1 低延迟；compute-only 下 B1 trigger 不达 4×B0；real-time 下 B1 的 ~20ms 尖峰来自 D 个暂停时隙（漏动作），不是 Thinker 算力。
- **独占证据**：`shared_gpu=False`；快照 11 次（before / 每 (variant,seed) 后 / after，另含每 pass）；其它 python=none；GPU 竞争者=none。

## 1. 口径（real-time tick-slot；post-hoc）

- **时隙**：`TICK_MS = 2.5 ms`（选定 > 正式 B0 p95 2.012 ms，留裕量）。每个 measured/warmup episode 设 `origin = perf_counter() + 0.2 ms`，tick `t∈[0,128)` 的调度起点 `slot_start(t) = origin + t·2.5 ms`；tick 开始前用 `perf_counter()` **busy-wait** 到 `slot_start(t)`；实际开始 `actual_start(t) ≥ slot_start(t)`，`slip_ms = actual_start − slot_start`。每个 episode 独立对齐（episode 间 drain/reset 不计入时隙；T1 的 Thinker 跨 episode 清零）。
- **B0 / T1 / B1 正常 tick 的 real-time response latency**：`response = action_available − slot_start(t)`（action_available = Actor 输出 logits/argmax 在 Actor 流上完成、host 可观测的 perf_counter 时刻）。恒等式 `response = slip + compute_wall`，其中 `compute_wall = action_available − actual_start`。`actor_samples_ms` 存 response，`actor_compute_ms` 存 compute_wall，`slip_ms` 存 slip；逐 tick 原始 wall 时间戳 `tick_slot_ms`、`tick_actual_start_ms`、`tick_action_available_ms`（相对 episode origin，ms）全部保留。
- **B1 trigger real-time response latency**：trigger tick `t ∈ {24,48,72,96,120}`；`response = action_available(resume tick t+8) − slot_start(t)`，**从真实 wall 时间戳直接相减**（不是 compute + D×TICK 公式）。它自然包含 D=8 个暂停时隙（8×2.5=20.0 ms）+ resume tick 的 slip + resume Actor 的 compute；Thinker 轮在暂停时隙内执行（其 compute 0.567 ms 被 20.0 ms 时隙覆盖）。`t=120` 的暂停在 episode 末尾，resume tick 为 slot 128：bench **真实 busy-wait 到 slot 128** 并在 held-out obs `(f[:,0], y[:,0])` 上用新 belief 执行一次真实 Actor forward（不计分，`resume_synthetic=True`）；其余 4 个 trigger 的 resume 就是 tick t+8 的真实动作。每个 trigger 保存 `trigger_slot_start_abs`、`trigger_actual_start_abs`、`resume_slot_start_abs`、`resume_actual_start_abs`、`action_available_abs`（perf_counter 原始绝对时间戳，s）、`thinker_ms`、`slip_resume_ms`、`actor_resume_ms`、`response_ms`/`latency_ms`、`compute_only_ms`。
- **B1 漏时隙**：暂停的 D=8 个 tick 无 Actor 动作/无得分；`paused_tick_indices` 列出（episode, t）；`n_paused_ticks = missed_slots` 为暂停 tick 位置数；`missed_action_ticks = missed_slots × batch 32`。B1 正常 tick 的 response/`actor_samples_ms` 不含暂停 tick。
- **T1 trigger-phase**：`tick_thinker_inflight`（tick 开始时 Thinker 轮在飞）为 True 的 tick；`trigger_samples_ms`=这些 tick 的 response；`nontrigger_samples_ms`=其余。H3 的 T1 判据用全部 `actor_samples_ms`。
- **compute-only 口径（对比用）**：`actor_compute_ms = action_available − actual_start`（free-run compute wall 的等价量，不含等待/slip）；B1 trigger compute-only = `thinker_ms + actor_resume_ms`（Thinker 轮 + 恢复 Actor 的 compute 之和，不含暂停时隙）。同一 real-time run 的 compute-only 视图在 `runs_compute_only` / `aggregate_compute_only` / `verdict_compute_only`；正式 free-run compute-only 证据在 `async_dual_bench.json`（未改动）。
- **分位数**：`numpy.percentile(..., method='linear')`；逐 seed 与 pooled（原始样本拼接）。warmup：1 episode（同样按 2.5 ms 时隙对齐，不计样本）；measured：10 episodes × 128 ticks / (variant, seed)。
- **post-hoc 声明**：本测量是 lead/auditor 在 21:20 左右提出的**探索性**口径（把 D 个暂停 tick 的实时时隙计入响应延迟）。它不改变 prereg 的 H3 判据与 compute-only 主判定（H3=FAIL）；仅用于解释“B1 的 D× 延迟来自漏 tick 时隙，而非 T1 阻塞/Thinker 算力”。

## 2. 环境与 GPU 独占证据

- 环境：GPU `NVIDIA GeForce RTX 5080`；driver `621.01`；torch `2.9.1+cu128` / CUDA `12.8`；`Windows-11-10.0.26100-SP0`；Python `D:\python1123\python.exe`；pid 18920。
- `shared_gpu = False`；独占规则同正式 bench（任一快照出现其它 python* 进程、其它 GPU 计算 app、或 GPU 忙（before mem≥4200MiB|util≥50%；after mem≥6200MiB|util≥85%）→ shared_gpu=True，不作正式结果）；本次 dev 强制开启 `True`，等待 0 s。
- 其它 python（快照并集）：`none`；GPU 竞争者：`none`。

| label | time | mem MiB | util % | other python | gpu competitors | nvidia-smi csv |
|---|---|---|---|---|---|---|
| before | 2026-12-23T21:26:15+08:00 | 2132 | 6 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2132, 16303, 6, 1237, 56.89, 43.16 |
| after B0_reactive s0 | 2026-12-23T21:26:19+08:00 | 2457 | 12 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2457, 16303, 12, 2970, 76.57, 44.50 |
| after T1_async_bidir s0 | 2026-12-23T21:26:23+08:00 | 2499 | 10 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2499, 16303, 10, 2377, 70.75, 44.02 |
| after B1_sync_think s0 | 2026-12-23T21:26:27+08:00 | 2499 | 8 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2499, 16303, 8, 1980, 64.20, 43.32 |
| after B0_reactive s1 | 2026-12-23T21:26:31+08:00 | 2501 | 15 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2501, 16303, 15, 2842, 77.42, 44.64 |
| after T1_async_bidir s1 | 2026-12-23T21:26:35+08:00 | 2523 | 10 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2523, 16303, 10, 2302, 68.41, 43.69 |
| after B1_sync_think s1 | 2026-12-23T21:26:39+08:00 | 2534 | 8 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2534, 16303, 8, 1950, 65.09, 43.18 |
| after B0_reactive s2 | 2026-12-23T21:26:42+08:00 | 2523 | 14 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2523, 16303, 14, 2550, 73.90, 44.11 |
| after T1_async_bidir s2 | 2026-12-23T21:26:46+08:00 | 2545 | 10 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2545, 16303, 10, 2400, 69.76, 43.52 |
| after B1_sync_think s2 | 2026-12-23T21:26:50+08:00 | 2545 | 8 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2545, 16303, 8, 2070, 65.60, 42.96 |
| after | 2026-12-23T21:26:50+08:00 | 2545 | 6 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2545, 16303, 6, 1710, 63.69, 42.62 |

## 3. 结果

### 3.1 预注册主证据（compute-only 正式 run，`async_dual_bench.json`，未改动）

- 预注册 H3 = **`FAIL`**（formal=True，shared_gpu=False，finished=2026-12-23T21:16:54+08:00）。
- T1 actor p50/p95 = 0.349/0.773 ms vs B0 0.971/2.012 ms → 0.36x / 0.38x（两项 PASS）。
- B1 trigger（compute-only）p50 = 0.674 ms vs B0 p50 = 0.971 ms → 0.69x < 4× → **FAIL**。B1 自身正常 tick p50 = 0.204 ms；trigger/normal = 3.31x。
- 结论：**compute-only 口径下 B1 的触发延迟不是 ~D× 尖峰**（一个 Thinker 轮是一次前向，约 0.45 ms；B0 的 top-1 MoE 单 tick 约 0.97 ms）；预注册 H3 因此 FAIL，详见 `async_dual_bench.md`。

### 3.2 real-time response（本文件 post-hoc 主表；ms，从 tick 时隙起点计）

| variant | seed | 样本 | n | p50 | p95 | p99 | mean | min | max |
|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | actor | 1280 | 0.679 | 1.702 | 2.074 | 0.839 | 0.568 | 2.506 |
| B0_reactive | 1 | actor | 1280 | 1.154 | 5.753 | 10.273 | 1.785 | 0.934 | 14.650 |
| B0_reactive | 2 | actor | 1280 | 0.982 | 1.779 | 4.583 | 1.183 | 0.627 | 6.702 |
| B0_reactive | pooled | actor | 3840 | 1.029 | 2.221 | 7.146 | 1.269 | 0.568 | 14.650 |
| T1_async_bidir | 0 | actor | 1280 | 0.529 | 0.926 | 1.091 | 0.508 | 0.184 | 1.284 |
| T1_async_bidir | 0 | trigger-phase | 273 | 0.585 | 1.056 | 1.193 | 0.625 | 0.237 | 1.284 |
| T1_async_bidir | 0 | non-trigger-phase | 1007 | 0.525 | 0.726 | 0.961 | 0.477 | 0.184 | 1.154 |
| T1_async_bidir | 1 | actor | 1280 | 0.325 | 0.651 | 0.928 | 0.354 | 0.180 | 1.198 |
| T1_async_bidir | 1 | trigger-phase | 322 | 0.495 | 0.874 | 1.027 | 0.525 | 0.213 | 1.198 |
| T1_async_bidir | 1 | non-trigger-phase | 958 | 0.306 | 0.469 | 0.623 | 0.297 | 0.180 | 0.953 |
| T1_async_bidir | 2 | actor | 1280 | 0.337 | 0.801 | 0.990 | 0.398 | 0.182 | 1.201 |
| T1_async_bidir | 2 | trigger-phase | 344 | 0.490 | 0.908 | 1.125 | 0.533 | 0.236 | 1.201 |
| T1_async_bidir | 2 | non-trigger-phase | 936 | 0.280 | 0.669 | 0.886 | 0.348 | 0.182 | 1.180 |
| T1_async_bidir | pooled | actor | 3840 | 0.365 | 0.802 | 1.021 | 0.420 | 0.180 | 1.284 |
| B1_sync_think | 0 | actor | 880 | 0.219 | 0.501 | 0.656 | 0.268 | 0.173 | 0.780 |
| B1_sync_think | 0 | trigger | 50 | 20.236 | 20.456 | 20.562 | 20.277 | 20.211 | 20.572 |
| B1_sync_think | 1 | actor | 880 | 0.235 | 0.625 | 0.744 | 0.318 | 0.179 | 0.954 |
| B1_sync_think | 1 | trigger | 50 | 20.254 | 20.561 | 20.616 | 20.348 | 20.221 | 20.649 |
| B1_sync_think | 2 | actor | 880 | 0.221 | 0.554 | 0.651 | 0.286 | 0.177 | 0.844 |
| B1_sync_think | 2 | trigger | 50 | 20.289 | 20.560 | 20.669 | 20.328 | 20.212 | 20.696 |
| B1_sync_think | pooled | actor | 2640 | 0.225 | 0.567 | 0.690 | 0.291 | 0.173 | 0.954 |
| B1_sync_think | pooled | trigger | 150 | 20.254 | 20.558 | 20.645 | 20.318 | 20.211 | 20.696 |

说明：B1 `trigger` = real-time trigger response（trigger 时隙起点 → 恢复动作可用，含 D×TICK 暂停时隙）；B1 `actor` = 正常 tick；T1 `trigger-phase` = Thinker 轮在飞的 tick（信息性）。

**H3 阈值（post-hoc real-time 视图；阈值本身沿用 prereg，未放宽）**：

| seed | T1 p50/B0 p50 (≤1.5x) | T1 p95/B0 p95 (≤2.0x) | T1 max/B0 p50 (无 D×) | B1 trig p50/B0 p50 (≥4x) | B1 trig p50/T1 p50 | T1 p50 | T1 p95 | B1 trig | T1 无 D× | H3 realtime |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.78x | 0.54x | 1.89x (≥4x:0, ≥Dx:0) | 29.78x | 38.25x | PASS | PASS | PASS | PASS | PASS |
| 1 | 0.28x | 0.11x | 1.04x (≥4x:0, ≥Dx:0) | 17.55x | 62.36x | PASS | PASS | PASS | PASS | PASS |
| 2 | 0.34x | 0.45x | 1.22x (≥4x:0, ≥Dx:0) | 20.66x | 60.21x | PASS | PASS | PASS | PASS | PASS |
| pooled | 0.35x | 0.36x | 1.25x (≥4x:0, ≥Dx:0) | 19.69x | 55.55x | PASS | PASS | PASS | PASS | PASS |

- **post-hoc real-time 判定：`PASS`**（pooled=`PASS`，逐 seed=`{'0': 'PASS', '1': 'PASS', '2': 'PASS'}`，3/3 seeds 全过=`True`）。
- 再次强调：此判定是 **post-hoc exploratory**；预注册 H3 仍为 **`FAIL`**（compute-only）。

### 3.3 时隙对齐与 slips（真实时钟证据）

| variant | seed | n ticks | slip p50 ms | slip p95 ms | slip max ms | slips>0.1ms | slips>0.5ms | slips>1ms | compute>tick_ms |
|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | 1280 | 0.001 | 0.001 | 0.399 | 1 | 0 | 0 | 1 |
| B0_reactive | 1 | 1280 | 0.001 | 3.504 | 12.491 | 137 | 130 | 117 | 70 |
| B0_reactive | 2 | 1280 | 0.001 | 0.001 | 4.312 | 39 | 28 | 23 | 14 |
| T1_async_bidir | 0 | 1280 | 0.002 | 0.004 | 0.087 | 0 | 0 | 0 | 0 |
| T1_async_bidir | 1 | 1280 | 0.002 | 0.004 | 0.094 | 0 | 0 | 0 | 0 |
| T1_async_bidir | 2 | 1280 | 0.002 | 0.004 | 0.046 | 0 | 0 | 0 | 0 |
| B1_sync_think | 0 | 880 | 0.001 | 0.001 | 0.017 | 0 | 0 | 0 | 0 |
| B1_sync_think | 1 | 880 | 0.001 | 0.001 | 0.450 | 1 | 0 | 0 | 0 |
| B1_sync_think | 2 | 880 | 0.001 | 0.001 | 0.037 | 0 | 0 | 0 | 0 |

说明：`slip = actual_start − slot_start`；slip>0 表示上一 tick 的 compute（或 host 调度）越过 slot 边界。B1 的暂停 tick 不产生 Actor 计算（无 slip 记录）；B1 trigger 的 `slip_trigger_ms`/`slip_resume_ms` 见 §3.4。每 tick 原始 `tick_slot_ms` / `tick_actual_start_ms` / `tick_action_available_ms` 在 JSON `runs[].*`，可直接验证 `tick_actual_start_ms ≈ tick_slot_ms` 与 tick 间隔 2.5 ms。

### 3.4 B1 trigger 机制分解（真实时间戳；非公式）

| seed | trigger n | response p50 | response p95 | response max | thinker_ms p50 | resume Actor p50 | t=120 synthetic p50 | real-resume p50 | trigger p50 / B1 正常 tick p50 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 50 | 20.236 | 20.456 | 20.572 | 0.560 | 0.234 | 20.265 | 20.235 | 92.36x |
| 1 | 50 | 20.254 | 20.561 | 20.649 | 0.579 | 0.253 | 20.265 | 20.254 | 86.22x |
| 2 | 50 | 20.289 | 20.560 | 20.696 | 0.561 | 0.288 | 20.229 | 20.321 | 91.81x |
| pooled | 150 | 20.254 | 20.558 | 20.696 | 0.567 | 0.251 | 20.235 | 20.258 | 89.88x |

**逐 trigger 原始时间戳样例（每 seed 前 6 个；全量在 JSON `runs[].b1_triggers`）**：

| seed | ep | trig t | resume t | synthetic | trigger slot_start (abs s) | trigger actual start (abs s) | action_available (abs s) | response ms (wall diff) | pause slots ms | slip_resume ms | resume Actor ms | Thinker ms | compute-only=thinker+resume ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 24 | 32 | False | 97882.351029 | 97882.351029 | 97882.371249 | 20.2203 | 20.0 | 0.0006 | 0.2197 | 0.4081 | 0.6278 |
| 0 | 0 | 48 | 56 | False | 97882.411029 | 97882.411029 | 97882.431399 | 20.3698 | 20.0 | 0.0006 | 0.3692 | 0.5670 | 0.9362 |
| 0 | 0 | 72 | 80 | False | 97882.471029 | 97882.471029 | 97882.491246 | 20.2166 | 20.0 | 0.0007 | 0.2159 | 0.5595 | 0.7754 |
| 0 | 0 | 96 | 104 | False | 97882.531029 | 97882.531029 | 97882.551251 | 20.2219 | 20.0 | 0.0006 | 0.2213 | 0.5491 | 0.7704 |
| 0 | 0 | 120 | None | True | 97882.591029 | 97882.591029 | 97882.611261 | 20.2320 | 20.0 | 0.0098 | 0.2222 | 0.5625 | 0.7847 |
| 0 | 1 | 24 | 32 | False | 97882.671508 | 97882.671508 | 97882.691735 | 20.2275 | 20.0 | 0.0006 | 0.2269 | 0.4028 | 0.6297 |
| 1 | 0 | 24 | 32 | False | 97893.850693 | 97893.850693 | 97893.870936 | 20.2437 | 20.0 | 0.0006 | 0.2431 | 0.7069 | 0.9500 |
| 1 | 0 | 48 | 56 | False | 97893.910693 | 97893.910693 | 97893.931140 | 20.4476 | 20.0 | 0.0006 | 0.4470 | 0.5503 | 0.9973 |
| 1 | 0 | 72 | 80 | False | 97893.970693 | 97893.970693 | 97893.991243 | 20.5508 | 20.0 | 0.0007 | 0.5501 | 1.0598 | 1.6099 |
| 1 | 0 | 96 | 104 | False | 97894.030693 | 97894.030693 | 97894.050929 | 20.2369 | 20.0 | 0.0008 | 0.2361 | 0.5692 | 0.8053 |
| 1 | 0 | 120 | None | True | 97894.090693 | 97894.090693 | 97894.110927 | 20.2344 | 20.0 | 0.0100 | 0.2244 | 0.5565 | 0.7809 |
| 1 | 1 | 24 | 32 | False | 97894.171173 | 97894.171173 | 97894.191396 | 20.2226 | 20.0 | 0.0006 | 0.2220 | 0.4066 | 0.6286 |
| 2 | 0 | 24 | 32 | False | 97905.340708 | 97905.340708 | 97905.360968 | 20.2598 | 20.0 | 0.0007 | 0.2591 | 0.4506 | 0.7097 |
| 2 | 0 | 48 | 56 | False | 97905.400708 | 97905.400708 | 97905.420933 | 20.2254 | 20.0 | 0.0007 | 0.2247 | 0.6923 | 0.9170 |
| 2 | 0 | 72 | 80 | False | 97905.460708 | 97905.460708 | 97905.480936 | 20.2278 | 20.0 | 0.0006 | 0.2272 | 0.5610 | 0.7882 |
| 2 | 0 | 96 | 104 | False | 97905.520708 | 97905.520708 | 97905.541035 | 20.3267 | 20.0 | 0.0008 | 0.3259 | 0.7246 | 1.0505 |
| 2 | 0 | 120 | None | True | 97905.580708 | 97905.580708 | 97905.600934 | 20.2260 | 20.0 | 0.0092 | 0.2168 | 0.5902 | 0.8070 |
| 2 | 1 | 24 | 32 | False | 97905.661180 | 97905.661180 | 97905.681514 | 20.3340 | 20.0 | 0.0006 | 0.3334 | 0.3943 | 0.7277 |

**读法**：`response_ms = action_available_abs − trigger_slot_start_abs`（真实 wall 差，ms）；它 ≈ `pause_slots_ms(20) + slip_resume_ms + actor_resume_ms`；Thinker 轮的 `thinker_ms` 发生在暂停时隙内部，不额外加到 response 上。由于 resume 时隙的 slip 与 resume Actor 的真实耗时，response 不等于 `20 + compute_only` 的合成值（`compute_only_ms = thinker_ms + actor_resume_ms` 仅是机制分解）。

### 3.5 同一 real-time run 的 compute-only 视图（机制分解；`aggregate_compute_only`）

| variant | seed | 样本 | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | actor(compute) | 1280 | 0.679 | 1.701 | 2.070 | 2.505 |
| B0_reactive | 1 | actor(compute) | 1280 | 1.139 | 2.770 | 3.367 | 3.864 |
| B0_reactive | 2 | actor(compute) | 1280 | 0.978 | 1.744 | 2.520 | 2.975 |
| B0_reactive | pooled | actor(compute) | 3840 | 1.025 | 1.944 | 3.031 | 3.864 |
| T1_async_bidir | 0 | actor(compute) | 1280 | 0.527 | 0.923 | 1.090 | 1.282 |
| T1_async_bidir | 1 | actor(compute) | 1280 | 0.322 | 0.648 | 0.926 | 1.196 |
| T1_async_bidir | 2 | actor(compute) | 1280 | 0.333 | 0.798 | 0.988 | 1.200 |
| T1_async_bidir | pooled | actor(compute) | 3840 | 0.362 | 0.800 | 1.019 | 1.282 |
| B1_sync_think | 0 | actor(compute) | 880 | 0.218 | 0.500 | 0.649 | 0.779 |
| B1_sync_think | 0 | trigger(compute=thinker+resume) | 50 | 0.786 | 1.304 | 1.745 | 1.794 |
| B1_sync_think | 1 | actor(compute) | 880 | 0.234 | 0.622 | 0.721 | 0.944 |
| B1_sync_think | 1 | trigger(compute=thinker+resume) | 50 | 0.909 | 1.717 | 1.837 | 1.921 |
| B1_sync_think | 2 | actor(compute) | 880 | 0.220 | 0.553 | 0.650 | 0.843 |
| B1_sync_think | 2 | trigger(compute=thinker+resume) | 50 | 0.839 | 1.706 | 1.770 | 1.822 |
| B1_sync_think | pooled | actor(compute) | 2640 | 0.225 | 0.565 | 0.687 | 0.944 |
| B1_sync_think | pooled | trigger(compute=thinker+resume) | 150 | 0.816 | 1.694 | 1.808 | 1.921 |

- compute-only 视图（同一批 tick）：T1 p50/p95 vs B0 = 0.35x/0.41x；B1 trigger compute p50 / B0 compute p50 = **0.80x**（≥4× FAIL）→ **H3_compute_only = `FAIL`**。与正式 compute-only 文件（B1 0.69×）一致：**B1 触发不满足“≥4×B0”是 compute-only 口径的真实结果**。

### 3.6 T1 并发证据（real-time 运行）

- **实现**：独立 Python 线程（ThinkerWorker）+ 独立非阻塞 CUDA stream；每 block 末把 D 条消息窗口入队；Actor 默认流每 tick 前向，不 join/不等 Thinker/不对 Thinker 输出 .item()；仅测量边界在 Actor end event 上同步。
- `actor_waits_for_thinker = False`；Actor 路径不 join/不等 Thinker/不 `.item()` Thinker 输出。

| seed | Thinker 轮数 | Thinker wall 总 ms | Thinker GPU 区间总 ms | Actor GPU 区间总 ms | GPU 区间重叠总 ms | 重叠/Thinker | 轮在飞时启动的 Actor ticks | 轮在飞时完成的 Actor ticks | 均轮启动 Actor ticks | gpu_serialized |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 160 | 590.3 | 597.8 | 571.1 | 129.7 | 0.22x | 237 | 179 | 1.48 | False |
| 1 | 160 | 678.9 | 693.7 | 381.0 | 128.1 | 0.18x | 254 | 248 | 1.59 | False |
| 2 | 160 | 729.2 | 740.7 | 439.8 | 140.3 | 0.19x | 281 | 262 | 1.76 | False |

说明：GPU 区间 = 流上首→末 CUDA event 的 elapsed（含 host launch 间隙，不是纯 SM 占用）；重叠 = Σ max(0, min(actor_end, thinker_end) − max(actor_start, thinker_start))；`gpu_serialized=True` 若重叠 < 10% Thinker 区间。Actor tick 在 Thinker 轮在飞期间持续完成 = host 级真实并发；区间重叠 = GPU 两流工作交错。

- **T1 trigger-phase vs non-trigger（real-time response）**：trigger-phase p50 0.511 ms（n=939） vs non-trigger p50 0.324 ms（n=2901）= 1.58x；即 Thinker 轮在飞时 Actor tick 因 GPU 共享/排队/GIL 竞争变慢约此倍数，但仍远低于 B0（0.50x B0 p50）。

### 3.7 B1 暂停/漏时隙

| seed | paused tick positions | missed tick slots | missed (episode×tick) actions | trigger n | observed score (real-time loop, sanity) |
|---|---|---|---|---|---|
| 0 | 400 | 400 | 12800 | 50 | 0.6179 |
| 1 | 400 | 400 | 12800 | 50 | 0.6092 |
| 2 | 400 | 400 | 12800 | 50 | 0.6279 |
| pooled | 1200 | 1200 | 38400 | 150 | 0.6183 |

说明：B1 每 episode 暂停 5×8=40 个 tick 时隙（无动作、无得分）；实测 `missed_action_ticks` = paused positions × batch 32 = 38400（3 seeds × 10 episodes）。observed score 仅是真实异步/实时运行时的闭环 sanity（T1 的 observed score 见 JSON `runs[].observed`；H1 分数以 async_dual.py eval 为准）。

## 4. 判读

1. **预注册 H3 仍是 FAIL**：compute-only 正式 run 的 B1 trigger p50 = 0.674 ms vs B0 p50 = 0.971 ms = 0.69x < 4×（T1 两项 PASS）。本 real-time 文件不改变它。
2. **real-time tick-slot（post-hoc）下**：T1 response p50/p95 = 0.35x/0.36x× B0，仍远低于阈值、无 D× 停顿（max 1.25x×p50(B0)）；T1 的 Actor 路径在 Thinker 轮在飞时仍持续产出动作（见 §3.6），trigger-phase 的 tick 约 1.58x× 于空闲 tick（GPU/launch 竞争），但绝对值仍低于 B0。
3. **B1 的 D× 延迟来自 D 个暂停时隙，不是 Thinker 算力**：real-time trigger response p50 = 20.254 ms = 19.69x× B0 response p50（≥4× 成立，post-hoc）；分解为暂停时隙 8×2.5=20.0 ms + resume-slot slip + resume Actor compute（p50 0.251 ms）；Thinker 轮 compute p50 仅 0.567 ms 且发生在暂停时隙内。同一批 tick 的 compute-only 视图下 B1 trigger 仅 0.80x× B0 → H3_compute_only=FAIL。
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

- 原始命令：`python.exe async_dual_bench_realtime.py --seeds 0,1,2 --batch 32 --warmup_episodes 1 --measured_episodes 10 --tick_ms 2.5`
- 产物：`async_dual_bench_realtime.json`（meta/runs/aggregate/supplementary/runs_compute_only/aggregate_compute_only/verdict/verdict_compute_only/preregistered_reference）、`.md`、`.log`；独立重算：`async_dual_bench_realtime_verify.py`。
- 预注册 compute-only 证据（未改动）：`async_dual_bench.json/.md/.log`、`async_dual_bench_verify.*`；副本：`async_dual_bench_compute_only.*`。


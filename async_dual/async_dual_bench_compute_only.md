# H3 独占 GPU 延迟 / 异步计时：`async_dual_bench`

> 生成：2026-12-23T21:16:54+08:00；脚本 `async_dual_bench.py`；原始逐 tick 样本 `async_dual_bench.json`；日志 `async_dual_bench.log`。
> **H3 判定（prereg 阈值，逐 seed 与 pooled 全部满足才算 PASS）：`FAIL`**

## 0. 结论摘要

- **T1_async_bidir vs B0_reactive（Actor 单 tick 响应，pooled ）**：p50 0.349 vs 0.971 ms = **0.36x**（阈值 ≤1.5x → PASS）；p95 0.773 vs 2.012 ms = **0.38x**（阈值 ≤2.0x → PASS）；max 1.396 ms = 1.44x p50(B0)，≥4×p50(B0) 的 tick 数 0、≥D×p50(B0) 的 tick 数 0（无 D× 级停顿 → PASS）。
- **B1_sync_think 触发延迟 vs B0**：trigger p50 0.674 ms vs B0 p50 0.971 ms = **0.69x**（阈值 ≥4.0x → FAIL）；B1 trigger p50 vs T1 p50 = 1.93x；B1 非暂停 tick p50 = 0.204 ms（0.21x B0 p50）。
- **逐 seed H3**：{'0': 'FAIL', '1': 'FAIL', '2': 'FAIL'}；**pooled H3**：FAIL；**总判定 H3 = FAIL**。
- **T1 并发实现**：独立 Python 线程（threading.Thread 守护线程）+ 独立非阻塞 CUDA stream（torch.cuda.Stream）；每 block 末（t=8b+7）把 D 条消息窗口入队，Actor 默认流继续；Thinker 线程在自有 stream 上执行 model.thinker_round，完成后经锁发布 belief 到 mailbox；Actor 下一 tick 起用最新 belief，不 join / 不等 Thinker / 不对 Thinker 输出 .item()。
- **并发证据（pooled）**：Thinker 轮数 480；Actor tick 在 Thinker 轮进行中启动的 tick 数 778.0；GPU 时间线重叠 370.51038360595703 ms（Thinker GPU 时间 720.668862849474 ms，Thinker wall 733.8461999461288 ms）；`gpu_serialized=False`；`actor_waits_for_thinker=n/a`。
- **独占 GPU**：`shared_gpu=False`；快照 11 次；其它 python 进程=none；GPU 竞争者=none。

## 1. 测量口径（定义 / 边界 / 公平性）

- **模型与 ckpt**：`async_dual.py` 的 `load_ckpt` + `AsyncDualModel`，checkpoint 为 `async_dual_ckpt_{variant}_s{seed}.pt`；只读，不改模型/ckpt/runs。
- **闭环**：batch = 32 条并行 episodes，`T=128` ticks/episode，`D=8`，`K=24`；每个 (variant, seed) 先跑 1 个整 episode warmup（不计入样本），再测 10 个整 episode；环境用 `sample_env` 预采样 `(g,f,y)`，奖励 `r=0.30·1[a_fast=f]+0.70·1[a_slow=g]`（与 prereg §1 一致），消息 `m` 由 `model.make_message(y, slow_logits.detach(), g)` 生成（eval 语义，与 `async_dual.py` 的 eval 相同）。
- **响应延迟（response latency）定义**：从 `t0 = perf_counter()`（紧邻 tick 的 Actor 前向调用之前）到该 tick 的 **动作可用**（Actor 输出 `fast/slow` logits 的 CUDA 流完成；用该流上的 end CUDA event `.synchronize()` 观测，随后 CPU 端 argmax 得到动作）的 **wall-clock 毫秒数**。它包含：Python/驱动 launch 开销、Actor kernel 的 GPU 执行、以及 Actor 流上可能排队在其它流（Thinker）kernel 之后的 GPU 等待；不含环境/评分、消息构造、Thinker 的 Python 侧开销（除了它们占用 GPU 使 Actor 排队）。
- **每 tick 记录**：`actor_samples_ms`（上述 wall 延迟，按 tick 顺序）、`actor_cuda_ms`（Actor 前向自身起止 CUDA event elapsed，仅 kernel 时间，不含排队）、`tick_total_ms`（整 tick wall：Actor + 环境/评分/消息，另存）。所有变体用**同一** Actor 调用路径、同一 batch、同一测量边界；B0 无 Thinker；B1 普通 tick 与 B0 相同。
- **T1 的 tick 归属**：每 tick 记录 `tick_thinker_inflight`（该 tick 开始时是否有 Thinker 轮在飞）；`actor_samples_ms` = 所有 measured ticks；`trigger_samples_ms` = `tick_thinker_inflight=True` 的 tick 子集；`nontrigger_samples_ms` = 其余。
- **B1 的 trigger 定义**：trigger tick = 每个 episode 的 `t ∈ {24, 48, 72, 96, 120}`（`t % K == 0`，K=24）。trigger 延迟 = 从处理 trigger tick 起点（暂停/启动 Thinker 之前）到暂停结束后 Actor 恢复并产出下一个动作（tick `t+D`）可用的 wall 毫秒；`trigger_samples_ms` 只含这些样本。暂停的 D 个 tick（`t..t+D-1`）**无动作/无得分**，计入 `paused_tick_indices` / `missed_action_ticks`，**不计入** `actor_samples_ms`；B1 的 `actor_samples_ms` 是其余正常 tick。`p50(B1)` 用正常 tick 的 `actor_samples_ms`；H3 的 B1 判据用 `p50(B1_trigger)`。
- **分位数**：`numpy.percentile(..., method='linear')`；逐 seed 与 pooled（3 seeds 原始样本直接拼接）都给出。原始样本不做四舍五入（ms，float）。
- **H3 阈值（prereg §3，未放宽）**：`p50(T1) ≤ 1.5×p50(B0)`；`p95(T1) ≤ 2.0×p95(B0)`；`B1 trigger p50 ≥ 4×p50(B0)`；且 T1 无 D× 级停顿。**“无 D× 级停顿”操作化**：`max(T1 单 tick) < D×p50(B0)`（并报 ≥4×、≥D× 的 tick 数）；D=8。
- **判定规则**：`H3 = PASS` 当且仅当 **pooled 与 3/3 seeds** 同时满足上述四条（每 seed 用该 seed 的 p50/p95 与 B0 同 seed 比）。任一不满足 → `FAIL`（如实报，不挑 seed）。
- **warmup**：1 episode × 128 ticks（B1 的 warmup 含 trigger；T1 warmup 结束后等待 Thinker 队列排空）。**measured**：10 episodes × 128 ticks / (seed, variant)。

### 1.1 运行期实现（真实执行，不是公式/模拟）

- **B0_reactive**：`model = load_ckpt(B0 ckpt)`；每 tick 调 `model.actor_forward(f_idx, y_idx, guidance=None)`（B0 内部走 reactive top-1 MoE `.moe`）；无 Thinker、无 guidance。
- **T1_async_bidir**：Actor 在默认（Actor）流上每 tick `model.actor_forward(f_idx, y_idx, cur_guidance)`；每 block 结束（tick `8b+7`）把该 block 的 D 条消息 `[B,8,6]` 入队，**后台 Python 线程**在**独立非阻塞 CUDA stream** 上执行 `model.thinker_round(window, history, state_k)`，更新 Thinker 私有 `history/state_k`；轮完成后把 `belief` 写入 mailbox（加锁），Actor 下一 tick 起使用**最新已完成**的 belief（初始为零向量）。Actor 路径**不 join/不 synchronize Thinker、不 `.item()` Thinker 输出**；仅 `tick_thinker_inflight` 读一个 Python bool 标志。Thinker 线程/流与 Actor 流之间唯一的跨流依赖是 `thinker_stream.wait_stream(actor_stream)`（保证消息窗口已就绪），**没有** Actor 流等待 Thinker 的事件。
- **B1_sync_think**：普通 block：Actor 用最新 belief 每 tick 前向；trigger block（tick 24/48/... 起）：**无 Actor 动作**，同步执行 Thinker 轮（`model.thinker_round`，同一 Actor 流、阻塞），完成后 belief 生效，tick `t+8` 恢复 Actor。trigger 延迟含 Thinker 轮 + 恢复 tick 的 Actor 前向 + CPU 侧整理。
- **Thinker 轮的内容**：`model.thinker_round(window[B,D,6], history, state_k): one Thinker round over the D-message window with Depth/History Attention over previous states (history grows 0..15); one call per block (not D sequential forwards).`；一次轮 = 对 D=8 消息窗口的一次深度推理（见 `async_dual.py`）。

> 说明：`async_dual.py` 本身的训练/eval 是**逻辑异步**（按 block 调度，Thinker 不等 wall-clock）；H3 要求的真实并发由本 bench 的上述运行时驱动（独立线程 + 独立 CUDA stream）。这测的是 **在真实 GPU 上异步执行 T1 调度** 时 Actor 的响应延迟；模型本身无状态耦合，bench 未修改模型。

## 2. 环境与 GPU 独占证据

- **环境**：GPU `NVIDIA GeForce RTX 5080`；driver `621.01`；torch `2.9.1+cu128` / CUDA `12.8`；`Windows-11-10.0.26100-SP0`；Python `D:\python1123\python.exe`；pid 18804。
- **独占判定**：`shared_gpu = False`（要求 False）。判定规则：任一快照出现 **其它 python* 进程**（pid ≠ 本 bench）或 **其它 GPU 计算 app / GPU 忙**（before: mem≥4200MiB 或 util≥50%；after: mem≥6200MiB 或 util≥85%；空载基线约 2.1GiB / 6%）即 `shared_gpu=True`。
- **强制**：运行前 quiet-check；非独占时等待/中止（`--allow_shared` 可强行继续但标 `shared_gpu=True`，不作正式 H3 结论）。本次独占强制开启：`True`；开跑前等待 0 s。
- **其它 python 进程（全程快照并集）**：`none`；**GPU 竞争者**：`none`；**CPU-only co-tenancy**：`none`。
- **运行期间其它 Python 进程检查**：每个 (variant, seed) block 前后各一次快照（`nvidia-smi` + `Win32_Process`）；本 bench 是唯一 python* 进程。

**快照表**（`nvidia-smi` 聚合：mem MiB / util %；其它 python 数；GPU competitors）：

| label | time | mem MiB | util % | other python | gpu competitors | nvidia-smi csv |
|---|---|---|---|---|---|---|
| before | 2026-12-23T21:16:40+08:00 | 2133 | 6 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2133, 16303, 6, 1252, 56.33, 41.08 |
| after B0_reactive s0 | 2026-12-23T21:16:43+08:00 | 2450 | 23 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2450, 16303, 23, 3157, 86.53, 43.74 |
| after T1_async_bidir s0 | 2026-12-23T21:16:44+08:00 | 2493 | 13 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2493, 16303, 13, 3157, 83.73, 43.83 |
| after B1_sync_think s0 | 2026-12-23T21:16:45+08:00 | 2493 | 20 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2493, 16303, 20, 3052, 78.12, 43.91 |
| after B0_reactive s1 | 2026-12-23T21:16:47+08:00 | 2495 | 23 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2495, 16303, 23, 3150, 85.78, 44.33 |
| after T1_async_bidir s1 | 2026-12-23T21:16:49+08:00 | 2517 | 15 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2517, 16303, 15, 3127, 84.83, 44.36 |
| after B1_sync_think s1 | 2026-12-23T21:16:50+08:00 | 2517 | 17 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2517, 16303, 17, 2700, 76.61, 44.28 |
| after B0_reactive s2 | 2026-12-23T21:16:52+08:00 | 2517 | 19 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2517, 16303, 19, 3142, 84.80, 44.61 |
| after T1_async_bidir s2 | 2026-12-23T21:16:53+08:00 | 2539 | 19 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2539, 16303, 19, 3142, 77.67, 44.64 |
| after B1_sync_think s2 | 2026-12-23T21:16:54+08:00 | 2539 | 23 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2539, 16303, 23, 2235, 77.28, 44.36 |
| after | 2026-12-23T21:16:54+08:00 | 2539 | 6 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2539, 16303, 6, 3157, 74.12, 43.35 |

## 3. H3 结果

### 3.1 逐 seed 与 pooled 分位数（ms）

| variant | seed | 样本 | n | p50 | p95 | p99 | mean | min | max |
|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | actor | 1280 | 0.655 | 1.100 | 1.353 | 0.733 | 0.550 | 1.894 |
| B0_reactive | 1 | actor | 1280 | 1.159 | 2.998 | 3.416 | 1.491 | 0.945 | 3.999 |
| B0_reactive | 2 | actor | 1280 | 0.885 | 1.560 | 1.751 | 1.022 | 0.594 | 2.125 |
| B0_reactive | pooled | actor | 3840 | 0.971 | 2.012 | 3.187 | 1.082 | 0.550 | 3.999 |
| T1_async_bidir | 0 | actor | 1280 | 0.288 | 0.638 | 0.926 | 0.340 | 0.169 | 1.244 |
| T1_async_bidir | 0 | trigger-phase | 435 | 0.398 | 0.829 | 0.984 | 0.444 | 0.205 | 1.244 |
| T1_async_bidir | 0 | non-trigger-phase | 845 | 0.217 | 0.553 | 0.721 | 0.286 | 0.169 | 0.962 |
| T1_async_bidir | 1 | actor | 1280 | 0.530 | 0.921 | 1.108 | 0.540 | 0.175 | 1.396 |
| T1_async_bidir | 1 | trigger-phase | 183 | 0.827 | 1.136 | 1.224 | 0.778 | 0.215 | 1.396 |
| T1_async_bidir | 1 | non-trigger-phase | 1097 | 0.524 | 0.709 | 0.910 | 0.500 | 0.175 | 1.131 |
| T1_async_bidir | 2 | actor | 1280 | 0.286 | 0.596 | 0.830 | 0.325 | 0.177 | 1.344 |
| T1_async_bidir | 2 | trigger-phase | 317 | 0.456 | 0.791 | 1.031 | 0.479 | 0.203 | 1.344 |
| T1_async_bidir | 2 | non-trigger-phase | 963 | 0.272 | 0.474 | 0.587 | 0.274 | 0.177 | 0.752 |
| T1_async_bidir | pooled | actor | 3840 | 0.349 | 0.773 | 1.011 | 0.402 | 0.169 | 1.396 |
| T1_async_bidir | pooled | trigger-phase | 935 | 0.460 | 0.977 | 1.168 | 0.521 | 0.203 | 1.396 |
| T1_async_bidir | pooled | non-trigger-phase | 2905 | 0.293 | 0.625 | 0.800 | 0.363 | 0.169 | 1.131 |
| B1_sync_think | 0 | actor | 880 | 0.202 | 0.575 | 0.721 | 0.286 | 0.169 | 0.952 |
| B1_sync_think | 0 | trigger | 50 | 0.671 | 1.641 | 1.884 | 0.862 | 0.483 | 2.029 |
| B1_sync_think | 1 | actor | 880 | 0.246 | 0.535 | 0.654 | 0.271 | 0.168 | 0.962 |
| B1_sync_think | 1 | trigger | 50 | 0.857 | 1.446 | 1.796 | 0.856 | 0.483 | 1.841 |
| B1_sync_think | 2 | actor | 880 | 0.199 | 0.405 | 0.594 | 0.228 | 0.164 | 0.868 |
| B1_sync_think | 2 | trigger | 50 | 0.655 | 1.040 | 1.129 | 0.692 | 0.478 | 1.188 |
| B1_sync_think | pooled | actor | 2640 | 0.204 | 0.544 | 0.664 | 0.262 | 0.164 | 0.962 |
| B1_sync_think | pooled | trigger | 150 | 0.674 | 1.580 | 1.796 | 0.803 | 0.478 | 2.029 |

说明：`actor` = `actor_samples_ms`；B1 的 `trigger` = trigger tick 的 `t_start→恢复动作可用` 延迟（D=8 ticks 暂停跨度，`n`=每 episode 5 次 × measured episodes）；B1 的 `actor` 不含暂停 tick。T1 的 `trigger-phase` = 有 Thinker 轮在飞的 tick（信息性；H3 的 T1 判据用全部 `actor` 样本）。

### 3.2 H3 阈值与判定（逐 seed + pooled）

| seed | T1 p50 / B0 p50 (≤1.5x) | T1 p95 / B0 p95 (≤2.0x) | T1 max / B0 p50 (无 D× 停顿) | B1 trig p50 / B0 p50 (≥4x) | B1 trig p50 / T1 p50 | B1 正常 p50 / B0 p50 | T1 p50 | T1 p95 | B1 trig | T1 无 D× | H3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.44x | 0.58x | 1.90x (≥4x:0, ≥Dx:0) | 1.02x | 2.33x | 0.31x | PASS | PASS | FAIL | PASS | FAIL |
| 1 | 0.46x | 0.31x | 1.20x (≥4x:0, ≥Dx:0) | 0.74x | 1.62x | 0.21x | PASS | PASS | FAIL | PASS | FAIL |
| 2 | 0.32x | 0.38x | 1.52x (≥4x:0, ≥Dx:0) | 0.74x | 2.29x | 0.22x | PASS | PASS | FAIL | PASS | FAIL |
| pooled | 0.36x | 0.38x | 1.44x (≥4x:0, ≥Dx:0) | 0.69x | 1.93x | 0.21x | PASS | PASS | FAIL | PASS | FAIL |

- **判定规则**（写入 JSON `aggregate.criteria.pooled`）：H3_overall=PASS iff pooled criteria AND every seed pass: T1 p50<=1.5x B0 p50; T1 p95<=2.0x B0 p95; no D x stall (max T1 < D*p50(B0), 0 ticks >=D*p50(B0)); B1 trigger p50>=4x p50(B0).
- **总判定：H3 = `FAIL`**（pooled = `FAIL`；逐 seed H3 = `{'0': 'FAIL', '1': 'FAIL', '2': 'FAIL'}`；3/3 seeds 全过 = `False`）。

### 3.3 T1 真实并发 / 重叠证据（不是假设）

- **实现**：独立 Python 线程（threading.Thread 守护线程）+ 独立非阻塞 CUDA stream（torch.cuda.Stream）；每 block 末（t=8b+7）把 D 条消息窗口入队，Actor 默认流继续；Thinker 线程在自有 stream 上执行 model.thinker_round，完成后经锁发布 belief 到 mailbox；Actor 下一 tick 起用最新 belief，不 join / 不等 Thinker / 不对 Thinker 输出 .item()。
- **Actor 是否等待 Thinker**：`actor_waits_for_thinker = False`；Actor 路径无 `join()`、无 Thinker 输出的 `.item()`/CPU 同步；仅每 tick 读 `pending_count` 布尔标志（不阻塞）。实测：`actor_samples_ms` 的 tick 中处于 Thinker 轮在飞的比例 = 0.243；T1 的 trigger-phase p50 / non-trigger-phase p50 = 1.57x。

| seed | Thinker 轮数 | Thinker wall 总 ms | Thinker GPU kernel 总 ms | Actor GPU kernel 总 ms | GPU 时间线重叠总 ms | 轮在飞时启动的 Actor ticks | 轮在飞时完成的 Actor ticks | 均轮 wall ms | 均轮 GPU ms | 每轮窗口内 Actor ticks | gpu_serialized | 有 GPU 重叠的轮数 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 160 | 310.4155000037281 | 305.3927991390228 | 386.9037760794163 | 149.35511779785156 | 343 | 340 | 1.9400968750233005 | 1.9087049946188928 | 2.14375 | False | 150 |
| 1 | 160 | 182.99159994057845 | 179.88550314307213 | 614.7157442048192 | 105.43470001220703 | 168 | 76 | 1.1436974996286153 | 1.1242843946442007 | 1.05 | False | 150 |
| 2 | 160 | 240.43910000182223 | 235.390560567379 | 370.3776633925736 | 115.72056579589844 | 267 | 233 | 1.502744375011389 | 1.4711910035461186 | 1.66875 | False | 150 |

**重叠口径**：Actor tick 的 GPU 区间 = `[actor_start_ev, actor_end_ev]`（Actor 流上事件，`ev_ref` 统一到 GPU 时钟）；Thinker 轮 GPU 区间 = `[thinker_start_ev, thinker_end_ev]`（Thinker 流上事件，轮开始前 `wait_stream(actor_stream)` 保证窗口就绪）。`GPU 时间线重叠 = Σ_ticks max(0, min(actor_end, thinker_end) − max(actor_start, thinker_start))`。`gpu_serialized=True` 若该 seed 的 Thinker GPU 重叠总量 < 10% 的 min(Thinker GPU 总时间, 重叠窗口内 Actor GPU 总时间)（即 Kernel 在 GPU 上基本不重叠，只是交替）。

**逐轮样例（每 seed 前 6 轮；全量见 JSON `runs[].thinker_rounds`）**：

| seed | round | launch episode | launch t (block 末) | wall ms | GPU ms | GPU 重叠 ms | 轮在飞时启动的 Actor ticks | 轮在飞时完成的 Actor ticks | 完成时刻(相对启动, host ms) | 下一 block 开始前已完成 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 16 | 0 | 7 | 1.421 | 1.344 | 0.572 | 1 | 1 | n/a | False |
| 0 | 17 | 0 | 15 | 2.466 | 2.436 | 1.160 | 3 | 3 | n/a | False |
| 0 | 18 | 0 | 23 | 2.763 | 2.684 | 1.408 | 3 | 3 | n/a | False |
| 0 | 19 | 0 | 31 | 2.593 | 2.511 | 1.345 | 3 | 3 | n/a | False |
| 0 | 20 | 0 | 39 | 2.739 | 2.739 | 1.252 | 4 | 4 | n/a | False |
| 0 | 21 | 0 | 47 | 1.577 | 1.578 | 0.870 | 2 | 2 | n/a | False |
| 1 | 16 | 0 | 7 | 2.207 | 2.206 | 0.744 | 3 | 3 | n/a | False |
| 1 | 17 | 0 | 15 | 1.719 | 1.743 | 0.579 | 2 | 2 | n/a | False |
| 1 | 18 | 0 | 23 | 1.782 | 1.784 | 0.724 | 2 | 1 | n/a | False |
| 1 | 19 | 0 | 31 | 0.997 | 0.999 | 0.758 | 1 | 0 | n/a | False |
| 1 | 20 | 0 | 39 | 1.709 | 1.671 | 1.046 | 1 | 1 | n/a | False |
| 1 | 21 | 0 | 47 | 0.980 | 0.981 | 0.700 | 1 | 0 | n/a | False |
| 2 | 16 | 0 | 7 | 1.199 | 1.108 | 0.436 | 1 | 1 | n/a | False |
| 2 | 17 | 0 | 15 | 2.094 | 1.987 | 1.059 | 2 | 2 | n/a | False |
| 2 | 18 | 0 | 23 | 0.983 | 0.896 | 0.463 | 1 | 1 | n/a | False |
| 2 | 19 | 0 | 31 | 1.764 | 1.785 | 0.900 | 2 | 2 | n/a | False |
| 2 | 20 | 0 | 39 | 1.201 | 1.199 | 0.687 | 1 | 1 | n/a | False |
| 2 | 21 | 0 | 47 | 1.388 | 1.174 | 0.632 | 2 | 1 | n/a | False |

**判读要点**：若 `Thinker GPU kernel 总 ms` 与 `GPU 重叠总 ms` 均 >0 且重叠比例高 → Thinker 与 Actor 的 kernel 在 GPU 上真实并发；若 `gpu_serialized=True` 或重叠≈0，则 Thinker 的 GPU 工作与 Actor 串行（即便 host 线程并发），T1 的 Actor 延迟若因此升高应如实归因于 GPU 串行化/launch 竞争，而不是“Actor 被 Thinker 代码阻塞”。

### 3.4 B1 同步思考：触发尖峰与漏 tick

| seed | paused tick positions | missed (episode×tick) actions | trigger n | trigger p50 | trigger p95 | trigger min | trigger max | trigger p50 / B0 p50 | 正常 tick p50 | 正常 tick p95 | 正常 p50 / B0 p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 400 | 12800 | 50 | 0.671 | 1.641 | 0.483 | 2.029 | 1.02x | 0.202 | 0.575 | 0.31x |
| 1 | 400 | 12800 | 50 | 0.857 | 1.446 | 0.483 | 1.841 | 0.74x | 0.246 | 0.535 | 0.21x |
| 2 | 400 | 12800 | 50 | 0.655 | 1.040 | 0.478 | 1.188 | 0.74x | 0.199 | 0.405 | 0.22x |
| pooled | 1200 | 38400 | 150 | 0.674 | 1.580 | 0.478 | 2.029 | 0.69x | 0.204 | 0.544 | 0.21x |

**说明**：B1 每个 trigger 暂停 D=8 ticks（tick 24..31, 48..55, ..., 120..127），这 8 个 tick 无 Actor 动作、无得分：`paused tick positions` = 暂停的 tick 位置数（measured episodes × 40）；`missed (episode×tick) actions` = 位置数 × batch 32 条 episodes。trigger 延迟从暂停起点量到恢复后下一个动作可用（含 Thinker 轮 + 恢复 tick 的 Actor 前向 + host 开销）。B1 的 trigger 尖峰是否 ~D× 取决于 Thinker 轮（一次 `thinker_round` 前向，覆盖 D=8 消息窗口 + 历史 attention）实际耗时与 Actor 单 tick 的比值；本表是实测，不用公式填。

**B1 逐 trigger 样本（前 8 个/seed）**：

| seed | episode | trigger t | resume t | latency ms | Thinker 轮 ms | 恢复 Actor ms | 暂停 ticks |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 24 | 32 | 0.512 | 0.311 | 0.193 | 8 |
| 0 | 0 | 48 | 56 | 0.641 | 0.433 | 0.202 | 8 |
| 0 | 0 | 72 | 80 | 0.619 | 0.402 | 0.211 | 8 |
| 0 | 0 | 96 | 104 | 0.668 | 0.450 | 0.211 | 8 |
| 0 | 0 | 120 | None | 1.604 | 1.049 | 0.538 | 8 |
| 0 | 1 | 24 | 32 | 0.721 | 0.412 | 0.299 | 8 |
| 0 | 1 | 48 | 56 | 1.310 | 1.046 | 0.254 | 8 |
| 0 | 1 | 72 | 80 | 0.878 | 0.447 | 0.424 | 8 |
| 1 | 0 | 24 | 32 | 0.791 | 0.439 | 0.340 | 8 |
| 1 | 0 | 48 | 56 | 0.884 | 0.593 | 0.282 | 8 |
| 1 | 0 | 72 | 80 | 1.141 | 0.767 | 0.364 | 8 |
| 1 | 0 | 96 | 104 | 1.069 | 0.650 | 0.412 | 8 |
| 1 | 0 | 120 | None | 0.614 | 0.411 | 0.189 | 8 |
| 1 | 1 | 24 | 32 | 0.483 | 0.287 | 0.188 | 8 |
| 1 | 1 | 48 | 56 | 0.636 | 0.430 | 0.200 | 8 |
| 1 | 1 | 72 | 80 | 0.866 | 0.642 | 0.217 | 8 |
| 2 | 0 | 24 | 32 | 0.494 | 0.289 | 0.198 | 8 |
| 2 | 0 | 48 | 56 | 0.624 | 0.419 | 0.198 | 8 |
| 2 | 0 | 72 | 80 | 0.891 | 0.655 | 0.229 | 8 |
| 2 | 0 | 96 | 104 | 0.869 | 0.541 | 0.322 | 8 |
| 2 | 0 | 120 | None | 0.638 | 0.412 | 0.213 | 8 |
| 2 | 1 | 24 | 32 | 0.503 | 0.300 | 0.195 | 8 |
| 2 | 1 | 48 | 56 | 0.623 | 0.409 | 0.208 | 8 |
| 2 | 1 | 72 | 80 | 0.694 | 0.473 | 0.214 | 8 |

## 4. 判读（按 prereg 阈值，不粉饰）

1. **T1 Actor 是否被 Thinker 阻塞**：T1 actor p50 = 0.36x× B0，p95 = 0.38x× B0，max = 1.44x× p50(B0)。按阈值（p50≤1.5×、p95≤2.0×、max<D×p50(B0)）→ **满足**。
2. **T1 真实并发**：`gpu_overlap` 与逐轮重叠见 §3.3；若 Thinker kernel 与 Actor kernel 在 GPU 上重叠、且 Actor ticks 在 Thinker 轮在飞期间继续完成，则 T1 的低延迟来自真实并发（Actor 不等待 + GPU 可并发/交错）；若重叠≈0（`gpu_serialized=True`），则说明 host 线程并发但 GPU 上串行，T1 的延迟数字反映的是“Actor 不等 Thinker 的代码路径 + GPU 串行交错”的结果，不能宣称 GPU 并行加速。
3. **B1 触发尖峰**：trigger p50 = 0.69x× B0 p50（阈值 ≥4× → 不满足），是 T1 p50 的 1.93x；B1 在 trigger 期间暂停 D=8 ticks，实测 missed = 38400 个 episode×tick 动作（1200 个暂停 tick 位置 = 3 seeds × 10 episodes × 40；× batch 32 = 38400）。
4. **H3 = FAIL**：未通过项：B1 trigger p50 比值 0.69x < 4；非全部 seed 通过（{'0': 'FAIL', '1': 'FAIL', '2': 'FAIL'}）。按 prereg 如实判 FAIL，不调整阈值、不挑 seed、不把失败归为工具问题。

**与“工具/虚拟延迟”旧结论的区别**：本 bench 没有任何人工 sleep / 注入延迟 / 虚拟时钟；所有数字来自独占 GPU 上真实执行 `actor_forward` / `thinker_round` 的 CUDA event + wall clock。

## 5. 限制与边界

- **toy 规模**：Actor/Thinker 是极小 MLP（hidden 几十~几百），单次 kernel 仅几十~几百 µs；延迟由 launch 开销、Python 调度与 CUDA 流交错主导，**不能外推**到 LLM/serving/大 batch。
- **T1 的真实并发是 bench 运行时实现的**：`async_dual.py` 的训练/eval 为逻辑异步（按 block 调度，无 wall-clock 并发）；本 bench 用独立 Python 线程 + 独立非阻塞 CUDA stream 承载 Thinker，Actor 在默认流；这是对 T1 调度语义的真实 GPU 执行，但不是 `async_dual.py` 自带运行时（模型本身无状态耦合，未改模型）。
- **测量边界**：每个 measured tick 在 Actor end event 上做 `.synchronize()` 以读取动作可用时刻；这在测量上引入了每 tick 一次 host 同步（B0/T1/B1 相同），会轻微改变 CPU/GPU 流水（尤其 T1 的 actor 流不再与后续 tick 重叠）；但这是“单 tick 响应延迟”的直接测量，且对三变体公平。B0/T1/B1 的 Python 侧组织开销（消息收集、mailbox 读取、谓词）不同，可能给 T1 带来额外常数开销，已如实计入 `actor_samples_ms`；`actor_cuda_ms` 单独给出纯 kernel 时间。
- **T1 guidance 时序**：真实异步下 belief 在轮完成后的下一 tick 生效；若 Thinker 慢于 D ticks，guidance 会滞后（逐 tick `guidance_versions`、`guidance_age_blocks_hist`、每轮 `completed_before_next_block_start` 见 JSON；`observed.score_mean` 是该真实异步运行时的闭环得分，仅作 sanity，H1 的分数由 `async_dual.py` 的 eval 负责，不由本 bench 替代）。
- **B1 trigger 尖峰 ~D× 不是必然**：prereg 期望 `~D×` 来自“暂停 D ticks 做 D 步 Thinker”；本模型一轮 Thinker 是 `thinker_round(window)` 一次前向（若 `async_dual.py` 实现为一轮单次前向，则 trigger 延迟 = 该轮 + 恢复 Actor，未必达到 D×），本 bench 实测多少报多少。若 B1 trigger p50 < 4×B0 → H3 按 prereg FAIL。
- **独占窗口**：本 bench 要求无其它 python* 与 GPU 竞争；Windows WDDM 下 nvidia-smi 对 python CUDA app 的显存常报 `[N/A]`，因此以“其它 python 进程 + 数值显存/利用率阈值”联合判定；桌面合成/浏览器 GPU 占用（~2.1GiB, 6%）为基线，不视为竞争者但会带来 µs~ms 级抖动。
- **样本量**：每 (variant, seed) 测 1280 ticks（B0/T1）或 880 正常 ticks + 50 个 trigger 样本（B1）；p95/p99 为经验分位数，尾部估计有限。
- **不外推**：不做真实 LLM / 多卡 / serving 结论；不将本结果与旧 `moe_multiexit` stream 结论混同。

## 6. 复现

```powershell
cd E:\file\ai\survive\async_dual
D:\python1123\python.exe async_dual_bench.py --seeds 0,1,2 --device cuda
```

- 原始命令：`python.exe async_dual_bench.py --seeds 0,1,2 --variants B0_reactive,T1_async_bidir,B1_sync_think --batch 32 --warmup_episodes 1 --measured_episodes 10 --tag formal_h3`
- 产物：`async_dual_bench.json`（`meta` / `runs`（逐 tick 原始数组 + 逐轮事件）/ `aggregate` / `verdict`）、`async_dual_bench.md`、`async_dual_bench.log`。
- 独立重算：`async_dual_bench_verify.py`（只读 JSON，按本文件阈值从原始 `runs[].*_samples` 重算并复核 `shared_gpu=False` 证据）。


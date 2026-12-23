# MoE 多出口（宽度）+ 共享主干多出口：墙钟 / 异步收益实测

> 生成时间：2026-12-23T20:14:36+08:00 ｜ 脚本：`moe_multiexit_bench.py` ｜ 仅推理计时，**不训练、不改 ckpt**。
> 单卡 RTX 5080 / PyTorch；toy 任务（test n=3000, seed=202, act_mode=think）。本报告为**进程内单请求/同批计时**，不是 serving 系统吞吐，也不是真实 LLM/多卡结论。

## 0. 一句话结论

- **正确性门**：全部 PASS（staged_seq/fused_batch/stream/batched 对 serial，1 seeds）；最大 logit 差与 argmax 一致率见 §4。
- **moe2_het 相对同 ckpt serial（1-seed 均值比，<1 更快）**：B=1: moe2_het_staged_seq: T_speak 0.98× / T_act 1.23× / T_all 1.00× / wall 1.06× vs serial；moe2_het_fused_batch: T_speak 0.98× / T_act 0.83× / T_all 0.68× / wall 0.67× vs serial；moe2_het_stream: T_speak 0.94× / T_act 0.97× / T_all 0.99× / wall 1.03× vs serial ｜ B=32: moe2_het_staged_seq: T_speak 0.98× / T_act 1.18× / T_all 0.97× / wall 0.89× vs serial；moe2_het_fused_batch: T_speak 0.97× / T_act 0.77× / T_all 0.63× / wall 0.59× vs serial；moe2_het_stream: T_speak 0.97× / T_act 1.01× / T_all 0.97× / wall 0.83× vs serial ｜ B=128: moe2_het_staged_seq: T_speak 1.26× / T_act 1.36× / T_all 0.77× / wall 0.98× vs serial；moe2_het_fused_batch: T_speak 0.92× / T_act 0.78× / T_all 0.46× / wall 0.75× vs serial；moe2_het_stream: T_speak 0.99× / T_act 1.03× / T_all 0.78× / wall 0.95× vs serial
- **moe2_het stream 并发自身（R5，≤0.90× 任一项）**：B=1:无增益，B=32:增益，B=128:增益；**稳定判定：有稳定 stream 增益**。
- **densewide_het 相对同 ckpt serial（1-seed 均值比，<1 更快）**：B=1: densewide_het_staged_seq: T_speak 1.13× / T_act 1.16× / T_all 1.02× / wall 0.96× vs serial；densewide_het_fused_batch: T_speak 1.79× / T_act 1.30× / T_all 1.16× / wall 0.88× vs serial；densewide_het_stream: T_speak 0.96× / T_act 1.00× / T_all 1.03× / wall 1.21× vs serial ｜ B=32: densewide_het_staged_seq: T_speak 1.18× / T_act 1.19× / T_all 1.03× / wall 0.93× vs serial；densewide_het_fused_batch: T_speak 1.48× / T_act 1.01× / T_all 1.01× / wall 0.83× vs serial；densewide_het_stream: T_speak 1.07× / T_act 0.96× / T_all 1.02× / wall 0.96× vs serial ｜ B=128: densewide_het_staged_seq: T_speak 0.91× / T_act 1.38× / T_all 1.05× / wall 1.21× vs serial；densewide_het_fused_batch: T_speak 1.64× / T_act 1.32× / T_all 1.09× / wall 1.51× vs serial；densewide_het_stream: T_speak 1.02× / T_act 1.10× / T_all 1.05× / wall 1.59× vs serial
- **densewide_het stream 并发自身（R5，≤0.90× 任一项）**：B=1:无增益，B=32:无增益，B=128:无增益；**稳定判定：无稳定 stream 增益（不宣称异步加速）**。
- **dense_hom 同深度对照（batched/serial）**：B=1: wall 2.22× / T_all 0.52×；B=32: wall 1.71× / T_all 0.55×；B=128: wall 1.65× / T_all 0.28×。
- **虚拟工具延迟（模拟，B=1，L=5ms）**：moe2_het_serial L=5ms: overlap 28.03 vs no-overlap 48.18 ms（saving 41.8%）；moe2_het_fused_batch L=5ms: overlap 19.07 vs no-overlap 36.57 ms（saving 47.9%）；moe2_het_stream L=5ms: overlap 27.77 vs no-overlap 47.48 ms（saving 41.5%）；densewide_het_serial L=5ms: overlap 9.62 vs no-overlap 18.13 ms（saving 46.9%）；densewide_het_fused_batch L=5ms: overlap 11.03 vs no-overlap 20.89 ms（saving 47.2%）；densewide_het_stream L=5ms: overlap 9.65 vs no-overlap 18.39 ms（saving 47.5%）；dense_hom_serial L=5ms: overlap 14.81 vs no-overlap 29.03 ms（saving 49.0%）。

## 1. 预注册口径（跑前写入脚本 docstring；未因结果修改）

- 方法：`het_serial`（trunk→speak(2)→act(4)→think(8) 串行）、`het_staged_seq`（**逐 branch 顺序**的 stage 调度，非融合：stage0 layers 0–1×3 支→speak；stage1 layers 2–3×[act,think]→act（+think@4）；stage2 layers 4–7×[think]→think；等价 `run_stage`）、`het_fused_batch`（**同步跨 branch 融合 batch**：每 stage 把活跃 branch hidden stack 成 [nb,B,T,D]，共享 attention / 稀疏 MoE / base FFN 在联合 token batch 上只算一次，LoRA 按 branch 分组；阶段边界出 head；旧 F4 `HetBatchedRunner` 的 MoE 版）、`het_stream`（trunk 后 3 个 CUDA stream 并发，launch 顺序 speak→act→think；default 流等待 3 个 done event）。同深度对照：`hom_serial` / `hom_batched`（moe1_hom 全支 depth 8；batched 同步融合整批）。`staged_seq` 与 `fused_batch` 都是**同步**执行，不是异步；只有 `stream` 是真并发尝试。
- 时间定义（全部从**请求开始**、含 trunk 起算）：`T_speak`(TTFB)=首输出 speak 就绪；`T_act`(TTA)=行动头就绪；`T_think`(TTT)=think 头就绪；`T_think4`=think@4 中间头就绪（若有）；`T_all=max(T_speak,T_act,T_think)`；`T_trunk`=trunk 完成；`wall_ms`=host 端到端单批耗时（含 launch+sync）。
- wall 协议：每 B warmup 2 次/方法，5 轮 interleaved（奇偶轮方法顺序反转）；B=1 每轮 32 seqs、B=32 每轮 512 seqs、B=128 每轮 1024 seqs；每轮 ms/seq，取 3 轮中位数；1 seeds 报告 mean±sd（样本 sd, ddof=1）。
- event 协议：每 B 每轮 1 个 batch；warmup 2 次/方法，3 轮 interleaved，取中位数；1 seeds mean±sd。
- 正确性门：staged_seq/fused_batch/stream/hom_batched（及 native forward）对同 checkpoint `serial` logits，前 512 test seqs：`max|Δ| < 1e-3` 或 argmax 100% 一致；同时报告全 3000 上各方法 acc。
- 收益口径：比值 = 方法 / 同 ckpt serial（<1 更快）。预注册阈值（对每个非 serial 方法分别判定）：`T_speak`≤0.90×（首输出提前）、`T_act`≤0.90×（行动可用提前）、`T_all`≤0.90×（总完成降低）、`wall ms/seq`≤0.90×（吞吐提升）；stream 自身是否 ≤0.90× 任一项为 R5（真并发增益）。`*_fused_batch` 的收益只能归因于**同步 batch 融合**，不是异步；未达阈值一律如实写“无显著收益”。
- 虚拟工具延迟：**解析模拟**（非真实工具、无真实 sleep），用实测 `T_act`,`T_think`：`overlap=max(T_act+L, T_think)` vs `no_overlap=T_act+L+T_think`，L∈{0,5,20} ms。

## 2. 环境、GPU 独占性与运行记录

- Python: `D:\python1123\python.exe`；torch 2.9.1+cu128；CUDA 12.8；GPU: NVIDIA GeForce RTX 5080；driver 621.01；platform: Windows-11-10.0.26100-SP0
- 开始：2026-12-23T20:13:58+08:00；结束：2026-12-23T20:14:36+08:00；wall 总耗时 43.6s。
- ckpt 落盘时间：`dense_hom_s0` 2026-12-23T19:41:59+08:00；`densewide_het_s0` 2026-12-23T19:38:58+08:00；`moe2_het_s0` 2026-12-23T19:53:18+08:00
- **独占判定**：`shared_gpu=False`（定义：其它 GPU 计算/训练/bench 进程；before 快照另以显存 ≥4.2GB 或利用率 ≥50% 判忙；after/after-seed 快照在本 bench 自身约 4.3GB 显存下只认其它进程证据或显存 ≥6.2GB / 利用率 ≥85%）；`cpu_cotenancy_seen`=[]（只记录，不影响 GPU 独占判定；若存在，B=1 的 host/CPU-launch 计时可能轻微受 CPU 竞争影响）。
  - 逐次快照（GPU 原始 nvidia-smi CSV 见 JSON `meta.snapshots`）：
  - before(wait 5s) @ 2026-12-23T20:13:58+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 1975, 16303, 6, 1485, 56.60, 45.57`；gpu_competitors=none; other_python=none
  - after @ 2026-12-23T20:14:36+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 2934, 16303, 6, 3150, 99.13, 50.23`；gpu_competitors=none; other_python=none
  - after seed 0 @ 2026-12-23T20:14:36+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 4269, 16303, 32, 3150, 112.43, 52.11`；gpu_competitors=none; other_python=none
  - ✅ 运行前、每个 seed 之后与结束时均未见其它 GPU 竞争进程（nvidia-smi 显存/利用率均处于本 bench 自身水平）；视为 GPU 独占窗口。
- 本 bench 进程 CUDA `max_memory_allocated`（MiB，按 seed）：seed0=563.9；逐 seed 的 nvidia-smi 显存/利用率见上。
- 复现命令：`python.exe moe_multiexit_bench.py --device cuda --rounds 3 --warmup 2 --seeds 0 --bs 1,32,128 --n_by_b 1:32,32:512,128:1024 --n_test 3000 --n_correct 512 --acc_bs 256 --variants moe2_het,densewide_het,dense_hom --out moe_multiexit_bench_extra.json --md moe_multiexit_bench_extra.md --log moe_multiexit_bench_extra.log --wait_quiet_sec 60 --quiet_confirm 2 --quiet_poll_sec 5`

## 3. 模型 / checkpoints / 数据

| variant | ckpt | params | branch_depths | R | trunk L | LoRA r | H | methods |
|---|---|---|---|---|---|---|---|---|
| moe2_het | moe_me_ckpt_moe2_het_s0.pt | 4,317,900 | [2, 8, 4] | 8 | 4 | 16 | 7 | `moe2_het_serial`, `moe2_het_staged_seq`, `moe2_het_fused_batch`, `moe2_het_stream` |
| densewide_het | moe_me_ckpt_densewide_het_s0.pt | 4,651,164 | [2, 8, 4] | 8 | 4 | 16 | 7 | `densewide_het_serial`, `densewide_het_staged_seq`, `densewide_het_fused_batch`, `densewide_het_stream` |
| dense_hom | moe_me_ckpt_dense_hom_s0.pt | 2,184,348 | [8, 8, 8] | 8 | 4 | 16 | 7 | `dense_hom_serial`, `dense_hom_batched` |

- 数据：`moe_multiexit.gen_data_hops(n=3000, seed=202, hops=H, act_mode='think')`；n=3000, test seed=202, act_mode=think, H=7。计时子集：B=1 用前 32 seqs，B=32 用前 512 seqs，B=128 用前 1024 seqs；正确性用前 512 seqs；acc 用全部 3000。
- 参数量为 `model_params` 口径（参考信息；FLOPs/质量分析由另一 agent 负责，本文件只报告 acc 与时间）。
- H=7 由 fork-runner 的 pilot 规则冻结：dense_het H7/8 think=.9303/.9313 均略高于 [.65,.92] 上界，H9/10 更高；按 fallback（最低 think / 最大 headroom）取 H=7，详见 `moe_multiexit_prereg.md` §P。本 bench 不参与 H 选择。

## 4. 正确性与质量（1 seeds 均值±sd；全 3000 test）

| variant | method | speak | think | act | macro | max abs Δ vs serial (worst seed) | argmax agree (min) | gate (Δ<1e-3 or agree=1) | strict Δ<1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_serial | 1.0000 ± 0.0000 | 0.9417 ± 0.0000 | 0.9503 ± 0.0000 | 0.9640 ± 0.0000 | ref | — | ref | — |
| moe2_het | moe2_het_staged_seq | 1.0000 ± 0.0000 | 0.9417 ± 0.0000 | 0.9503 ± 0.0000 | 0.9640 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| moe2_het | moe2_het_fused_batch | 1.0000 ± 0.0000 | 0.9417 ± 0.0000 | 0.9503 ± 0.0000 | 0.9640 ± 0.0000 | ≤5.72e-06 | 1.0000 | PASS | PASS |
| moe2_het | moe2_het_stream | 1.0000 ± 0.0000 | 0.9417 ± 0.0000 | 0.9503 ± 0.0000 | 0.9640 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| densewide_het | densewide_het_serial | 1.0000 ± 0.0000 | 0.9240 ± 0.0000 | 0.9383 ± 0.0000 | 0.9541 ± 0.0000 | ref | — | ref | — |
| densewide_het | densewide_het_staged_seq | 1.0000 ± 0.0000 | 0.9240 ± 0.0000 | 0.9383 ± 0.0000 | 0.9541 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| densewide_het | densewide_het_fused_batch | 1.0000 ± 0.0000 | 0.9240 ± 0.0000 | 0.9383 ± 0.0000 | 0.9541 ± 0.0000 | ≤5.72e-06 | 1.0000 | PASS | PASS |
| densewide_het | densewide_het_stream | 1.0000 ± 0.0000 | 0.9240 ± 0.0000 | 0.9383 ± 0.0000 | 0.9541 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| dense_hom | dense_hom_serial | 1.0000 ± 0.0000 | 0.9413 ± 0.0000 | 0.9563 ± 0.0000 | 0.9659 ± 0.0000 | ref | — | ref | — |
| dense_hom | dense_hom_batched | 1.0000 ± 0.0000 | 0.9413 ± 0.0000 | 0.9563 ± 0.0000 | 0.9659 ± 0.0000 | ≤5.72e-06 | 1.0000 | PASS | PASS |

说明：`serial` 行为参考，无 Δ；`native` 行（若存在）为 `model(idx)` 与 bench 的 serial 分解对照，列在附录；gate 只约束 staged/stream/batched 对 serial。

## 5. Wall-clock（ms/seq；3 轮 interleaved 中位数，1 seeds mean±sd）

### B=1（每轮 n=32 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| moe2_het_serial | moe2_het | 30.6600 ± 0.0000 | 1.00× | 1.00× | — |
| moe2_het_staged_seq | moe2_het | 32.4240 ± 0.0000 | 0.95× | 1.06× | — |
| moe2_het_fused_batch | moe2_het | 20.4326 ± 0.0000 | 1.50× | 0.67× | — |
| moe2_het_stream | moe2_het | 31.6079 ± 0.0000 | 0.97× | 1.03× | — |
| densewide_het_serial | densewide_het | 9.0454 ± 0.0000 | 1.00× | 1.00× | — |
| densewide_het_staged_seq | densewide_het | 8.7124 ± 0.0000 | 1.04× | 0.96× | — |
| densewide_het_fused_batch | densewide_het | 7.9231 ± 0.0000 | 1.14× | 0.88× | — |
| densewide_het_stream | densewide_het | 10.9087 ± 0.0000 | 0.83× | 1.21× | — |
| dense_hom_serial | dense_hom | 16.0774 ± 0.0000 | 1.00× | 1.00× | — |
| dense_hom_batched | dense_hom | 7.2464 ± 0.0000 | 2.22× | 0.45× | — |

### B=32（每轮 n=512 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| moe2_het_serial | moe2_het | 1.0724 ± 0.0000 | 1.00× | 1.00× | — |
| moe2_het_staged_seq | moe2_het | 0.9506 ± 0.0000 | 1.13× | 0.89× | — |
| moe2_het_fused_batch | moe2_het | 0.6343 ± 0.0000 | 1.69× | 0.59× | — |
| moe2_het_stream | moe2_het | 0.8943 ± 0.0000 | 1.20× | 0.83× | — |
| densewide_het_serial | densewide_het | 0.3017 ± 0.0000 | 1.00× | 1.00× | — |
| densewide_het_staged_seq | densewide_het | 0.2806 ± 0.0000 | 1.08× | 0.93× | — |
| densewide_het_fused_batch | densewide_het | 0.2503 ± 0.0000 | 1.20× | 0.83× | — |
| densewide_het_stream | densewide_het | 0.2891 ± 0.0000 | 1.04× | 0.96× | — |
| dense_hom_serial | dense_hom | 0.4442 ± 0.0000 | 1.00× | 1.00× | — |
| dense_hom_batched | dense_hom | 0.2592 ± 0.0000 | 1.71× | 0.58× | — |

### B=128（每轮 n=1024 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| moe2_het_serial | moe2_het | 0.2926 ± 0.0000 | 1.00× | 1.00× | — |
| moe2_het_staged_seq | moe2_het | 0.2861 ± 0.0000 | 1.02× | 0.98× | — |
| moe2_het_fused_batch | moe2_het | 0.2206 ± 0.0000 | 1.33× | 0.75× | — |
| moe2_het_stream | moe2_het | 0.2778 ± 0.0000 | 1.05× | 0.95× | — |
| densewide_het_serial | densewide_het | 0.0647 ± 0.0000 | 1.00× | 1.00× | — |
| densewide_het_staged_seq | densewide_het | 0.0781 ± 0.0000 | 0.83× | 1.21× | — |
| densewide_het_fused_batch | densewide_het | 0.0980 ± 0.0000 | 0.66× | 1.51× | — |
| densewide_het_stream | densewide_het | 0.1033 ± 0.0000 | 0.63× | 1.59× | — |
| dense_hom_serial | dense_hom | 0.1003 ± 0.0000 | 1.00× | 1.00× | — |
| dense_hom_batched | dense_hom | 0.0606 ± 0.0000 | 1.65× | 0.60× | — |

注：speedup vs serial = serial 均值 / 方法均值（>1 更快）；hom_batched 为 moe1_hom 同深度同步整批。每格 ms/seq 已按该 B 每轮请求数汇总（B=1: 32、B=32: 512、B=128: 1024）；B=1 为 32 个请求（任务允许 32/128，取 32 以控制总时长，事件计时不受影响）。

## 6. CUDA-event 时间线（ms，从请求开始/含 trunk；3 轮中位数，1 seeds mean±sd）

GPU 时间线（事件顺序；`T_*` 均为从请求开始累计的绝对时间）：

- `*_serial`：`start` → trunk → `fork` → **speak(2)** → `T_speak` → **act(4)** → `T_act` → **think(8)**（在 think 深度 4 记录 `T_think4`）→ `T_think`；`T_all=T_think`。
- `*_staged_seq`：trunk → stage0（layers0–1，依次 speak→act→think，无跨支融合）→ `T_speak`；stage1（act 层2–3 → `T_act`；think 层2–3 → `T_think4`）；stage2（think 层4–7）→ `T_think`。
- `*_fused_batch`：trunk → stage0（活跃 3 支 stack 成联合 batch，共享 attn/MoE/base FFN 一次）→ `T_speak`；stage1（2 支联合 batch）→ `T_act`≈`T_think4`（stage 边界同时返回）；stage2（think 1 支层4–7）→ `T_think`。
- `*_stream`：trunk → `fork` → 3 条 stream 分别执行 speak(2)/act(4)/think(8)（launch 顺序 speak→act→think，think 内 depth4 记录 `T_think4`）→ 各自 done event；default 流 `wait_stream` 汇合；`T_speak/T_act/T_think` 为各 done event 相对 start 的累计时间，`T_all=max`。
- `hom_batched`：trunk + 3 支 × 8 层融合成一次 batch-3 forward（同步）→ 全部 head 同时就绪；无 fork 事件 → `T_trunk=—`，`T_speak=T_act=T_think=T_all`。

### B=1（每轮 1 个 batch，batch=1）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| moe2_het_serial | 5.58 | 9.01 ± 0.00 | 15.15 ± 0.00 | 28.03 ± 0.00 | 21.76 ± 0.00 | 28.03 ± 0.00 | 28.06 |
| moe2_het_staged_seq | 5.53 | 8.80 ± 0.00 | 18.64 ± 0.00 | 28.13 ± 0.00 | 21.70 ± 0.00 | 28.13 ± 0.00 | 28.17 |
| moe2_het_fused_batch | 5.49 | 8.86 ± 0.00 | 12.50 ± 0.00 | 19.07 ± 0.00 | 12.51 ± 0.00 | 19.07 ± 0.00 | 19.11 |
| moe2_het_stream | 4.80 | 8.44 ± 0.00 | 14.71 ± 0.00 | 27.77 ± 0.00 | 21.64 ± 0.00 | 27.77 ± 0.00 | 27.82 |
| densewide_het_serial | 1.09 | 2.23 ± 0.00 | 4.62 ± 0.00 | 8.51 ± 0.00 | 6.64 ± 0.00 | 8.51 ± 0.00 | 8.54 |
| densewide_het_staged_seq | 1.56 | 2.51 ± 0.00 | 5.34 ± 0.00 | 8.71 ± 0.00 | 6.70 ± 0.00 | 8.71 ± 0.00 | 8.74 |
| densewide_het_fused_batch | 1.60 | 3.99 ± 0.00 | 6.03 ± 0.00 | 9.86 ± 0.00 | 6.04 ± 0.00 | 9.86 ± 0.00 | 9.90 |
| densewide_het_stream | 1.24 | 2.14 ± 0.00 | 4.65 ± 0.00 | 8.74 ± 0.00 | 6.44 ± 0.00 | 8.74 ± 0.00 | 8.77 |
| dense_hom_serial | 1.30 | 5.71 ± 0.00 | 9.81 ± 0.00 | 14.22 ± 0.00 | 11.69 ± 0.00 | 14.22 ± 0.00 | 14.25 |
| dense_hom_batched | — | 7.39 ± 0.00 | 7.40 ± 0.00 | 7.41 ± 0.00 | 7.41 ± 0.00 | 7.41 ± 0.00 | 7.44 |

### B=32（每轮 1 个 batch，batch=32）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| moe2_het_serial | 5.60 | 8.96 ± 0.00 | 15.69 ± 0.00 | 29.38 ± 0.00 | 22.14 ± 0.00 | 29.38 ± 0.00 | 29.41 |
| moe2_het_staged_seq | 5.25 | 8.77 ± 0.00 | 18.46 ± 0.00 | 28.55 ± 0.00 | 22.24 ± 0.00 | 28.55 ± 0.00 | 28.59 |
| moe2_het_fused_batch | 5.51 | 8.68 ± 0.00 | 12.02 ± 0.00 | 18.43 ± 0.00 | 12.03 ± 0.00 | 18.43 ± 0.00 | 18.47 |
| moe2_het_stream | 5.55 | 8.66 ± 0.00 | 15.86 ± 0.00 | 28.48 ± 0.00 | 22.05 ± 0.00 | 28.48 ± 0.00 | 28.50 |
| densewide_het_serial | 1.06 | 1.97 ± 0.00 | 4.42 ± 0.00 | 8.08 ± 0.00 | 6.25 ± 0.00 | 8.08 ± 0.00 | 8.11 |
| densewide_het_staged_seq | 1.04 | 2.33 ± 0.00 | 5.26 ± 0.00 | 8.36 ± 0.00 | 6.17 ± 0.00 | 8.36 ± 0.00 | 8.39 |
| densewide_het_fused_batch | 1.05 | 2.92 ± 0.00 | 4.46 ± 0.00 | 8.14 ± 0.00 | 4.46 ± 0.00 | 8.14 ± 0.00 | 8.17 |
| densewide_het_stream | 1.11 | 2.12 ± 0.00 | 4.25 ± 0.00 | 8.20 ± 0.00 | 6.36 ± 0.00 | 8.20 ± 0.00 | 8.25 |
| dense_hom_serial | 1.40 | 5.26 ± 0.00 | 9.44 ± 0.00 | 13.83 ± 0.00 | 11.50 ± 0.00 | 13.83 ± 0.00 | 13.86 |
| dense_hom_batched | — | 7.57 ± 0.00 | 7.58 ± 0.00 | 7.59 ± 0.00 | 7.59 ± 0.00 | 7.59 ± 0.00 | 7.62 |

### B=128（每轮 1 个 batch，batch=128）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| moe2_het_serial | 6.43 | 10.04 ± 0.00 | 16.48 ± 0.00 | 43.36 ± 0.00 | 26.47 ± 0.00 | 43.36 ± 0.00 | 43.43 |
| moe2_het_staged_seq | 9.21 | 12.65 ± 0.00 | 22.38 ± 0.00 | 33.20 ± 0.00 | 25.96 ± 0.00 | 33.20 ± 0.00 | 33.24 |
| moe2_het_fused_batch | 5.63 | 9.27 ± 0.00 | 12.81 ± 0.00 | 19.82 ± 0.00 | 12.83 ± 0.00 | 19.82 ± 0.00 | 19.86 |
| moe2_het_stream | 6.41 | 9.94 ± 0.00 | 16.96 ± 0.00 | 33.88 ± 0.00 | 23.88 ± 0.00 | 33.88 ± 0.00 | 33.96 |
| densewide_het_serial | 1.15 | 2.58 ± 0.00 | 4.27 ± 0.00 | 8.33 ± 0.00 | 5.98 ± 0.00 | 8.33 ± 0.00 | 8.36 |
| densewide_het_staged_seq | 1.17 | 2.36 ± 0.00 | 5.90 ± 0.00 | 8.75 ± 0.00 | 6.84 ± 0.00 | 8.75 ± 0.00 | 8.79 |
| densewide_het_fused_batch | 1.85 | 4.23 ± 0.00 | 5.65 ± 0.00 | 9.10 ± 0.00 | 5.66 ± 0.00 | 9.10 ± 0.00 | 9.14 |
| densewide_het_stream | 1.05 | 2.63 ± 0.00 | 4.68 ± 0.00 | 8.72 ± 0.00 | 6.48 ± 0.00 | 8.72 ± 0.00 | 8.74 |
| dense_hom_serial | 1.55 | 7.27 ± 0.00 | 14.26 ± 0.00 | 25.78 ± 0.00 | 20.22 ± 0.00 | 25.78 ± 0.00 | 25.84 |
| dense_hom_batched | — | 7.24 ± 0.00 | 7.25 ± 0.00 | 7.26 ± 0.00 | 7.26 ± 0.00 | 7.26 ± 0.00 | 7.29 |

Timeline 语义：`T_trunk` 是 fork 点；`T_speak/T_act/T_think` 是从请求开始到对应 head 就绪的累计时间。`hom_batched` 是同步整批，T_speak=T_act=T_think=T_all（trunk 含在 forward 内，无 fork event → T_trunk=—）。

## 7. 异步/分段收益分解（预注册口径；比值 = 方法/同 ckpt serial，<1 更快）

### B=1

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_staged_seq | 0.98× | 0.22 | 1.23× | -3.49 | 1.00× | -0.11 | 1.06× | 0.66× | 9.49 ± 0.00 | Y |
| moe2_het | moe2_het_fused_batch | 0.98× | 0.15 | 0.83× | 2.65 | 0.68× | 8.96 | 0.67× | 0.66× | 6.57 ± 0.00 | Y |
| moe2_het | moe2_het_stream | 0.94× | 0.57 | 0.97× | 0.44 | 0.99× | 0.26 | 1.03× | 0.53× | 13.06 ± 0.00 | Y |
| densewide_het | densewide_het_staged_seq | 1.13× | -0.28 | 1.16× | -0.72 | 1.02× | -0.20 | 0.96× | 0.61× | 3.37 ± 0.00 | Y |
| densewide_het | densewide_het_fused_batch | 1.79× | -1.75 | 1.30× | -1.41 | 1.16× | -1.35 | 0.88× | 0.61× | 3.83 ± 0.00 | Y |
| densewide_het | densewide_het_stream | 0.96× | 0.09 | 1.00× | -0.02 | 1.03× | -0.24 | 1.21× | 0.53× | 4.10 ± 0.00 | Y |
| dense_hom | dense_hom_batched | 1.30× | -1.69 | 0.75× | 2.41 | 0.52× | 6.81 | 0.45× | 1.00× | — | N |

阶段增量（每 seed 中位数差分，再 1-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| moe2_het_serial | 5.58 | 3.43 ± 0.00 | 6.14 ± 0.00 | 12.87 ± 0.00 |
| moe2_het_staged_seq | 5.53 | 3.27 ± 0.00 | 9.85 ± 0.00 | 9.49 ± 0.00 |
| moe2_het_fused_batch | 5.49 | 3.37 ± 0.00 | 3.64 ± 0.00 | 6.57 ± 0.00 |
| moe2_het_stream | 4.80 | 3.64 ± 0.00 | 6.27 ± 0.00 | 13.06 ± 0.00 |
| densewide_het_serial | 1.09 | 1.14 ± 0.00 | 2.39 ± 0.00 | 3.88 ± 0.00 |
| densewide_het_staged_seq | 1.56 | 0.95 ± 0.00 | 2.83 ± 0.00 | 3.37 ± 0.00 |
| densewide_het_fused_batch | 1.60 | 2.38 ± 0.00 | 2.04 ± 0.00 | 3.83 ± 0.00 |
| densewide_het_stream | 1.24 | 0.91 ± 0.00 | 2.50 ± 0.00 | 4.10 ± 0.00 |
| dense_hom_serial | 1.30 | 4.41 ± 0.00 | 4.11 ± 0.00 | 4.41 ± 0.00 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

### B=32

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_staged_seq | 0.98× | 0.19 | 1.18× | -2.77 | 0.97× | 0.83 | 0.89× | 0.65× | 10.09 ± 0.00 | Y |
| moe2_het | moe2_het_fused_batch | 0.97× | 0.28 | 0.77× | 3.67 | 0.63× | 10.94 | 0.59× | 0.65× | 6.42 ± 0.00 | Y |
| moe2_het | moe2_het_stream | 0.97× | 0.30 | 1.01× | -0.17 | 0.97× | 0.90 | 0.83× | 0.56× | 12.62 ± 0.00 | Y |
| densewide_het | densewide_het_staged_seq | 1.18× | -0.36 | 1.19× | -0.84 | 1.03× | -0.28 | 0.93× | 0.63× | 3.10 ± 0.00 | Y |
| densewide_het | densewide_het_fused_batch | 1.48× | -0.95 | 1.01× | -0.04 | 1.01× | -0.06 | 0.83× | 0.55× | 3.67 ± 0.00 | Y |
| densewide_het | densewide_het_stream | 1.07× | -0.15 | 0.96× | 0.17 | 1.02× | -0.12 | 0.96× | 0.52× | 3.96 ± 0.00 | Y |
| dense_hom | dense_hom_batched | 1.44× | -2.31 | 0.80× | 1.86 | 0.55× | 6.25 | 0.58× | 1.00× | — | N |

阶段增量（每 seed 中位数差分，再 1-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| moe2_het_serial | 5.60 | 3.36 ± 0.00 | 6.73 ± 0.00 | 13.69 ± 0.00 |
| moe2_het_staged_seq | 5.25 | 3.52 ± 0.00 | 9.69 ± 0.00 | 10.09 ± 0.00 |
| moe2_het_fused_batch | 5.51 | 3.16 ± 0.00 | 3.34 ± 0.00 | 6.42 ± 0.00 |
| moe2_het_stream | 5.55 | 3.10 ± 0.00 | 7.20 ± 0.00 | 12.62 ± 0.00 |
| densewide_het_serial | 1.06 | 0.91 ± 0.00 | 2.45 ± 0.00 | 3.66 ± 0.00 |
| densewide_het_staged_seq | 1.04 | 1.30 ± 0.00 | 2.93 ± 0.00 | 3.10 ± 0.00 |
| densewide_het_fused_batch | 1.05 | 1.86 ± 0.00 | 1.55 ± 0.00 | 3.67 ± 0.00 |
| densewide_het_stream | 1.11 | 1.01 ± 0.00 | 2.13 ± 0.00 | 3.96 ± 0.00 |
| dense_hom_serial | 1.40 | 3.86 ± 0.00 | 4.18 ± 0.00 | 4.40 ± 0.00 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

### B=128

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_staged_seq | 1.26× | -2.60 | 1.36× | -5.90 | 0.77× | 10.16 | 0.98× | 0.67× | 10.82 ± 0.00 | Y |
| moe2_het | moe2_het_fused_batch | 0.92× | 0.78 | 0.78× | 3.67 | 0.46× | 23.54 | 0.75× | 0.65× | 7.01 ± 0.00 | Y |
| moe2_het | moe2_het_stream | 0.99× | 0.10 | 1.03× | -0.48 | 0.78× | 9.48 | 0.95× | 0.50× | 16.92 ± 0.00 | Y |
| densewide_het | densewide_het_staged_seq | 0.91× | 0.22 | 1.38× | -1.63 | 1.05× | -0.42 | 1.21× | 0.67× | 2.85 ± 0.00 | Y |
| densewide_het | densewide_het_fused_batch | 1.64× | -1.65 | 1.32× | -1.38 | 1.09× | -0.77 | 1.51× | 0.62× | 3.45 ± 0.00 | Y |
| densewide_het | densewide_het_stream | 1.02× | -0.05 | 1.10× | -0.41 | 1.05× | -0.39 | 1.59× | 0.54× | 4.04 ± 0.00 | Y |
| dense_hom | dense_hom_batched | 1.00× | 0.03 | 0.51× | 7.01 | 0.28× | 18.52 | 0.60× | 1.00× | — | N |

阶段增量（每 seed 中位数差分，再 1-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| moe2_het_serial | 6.43 | 3.61 ± 0.00 | 6.43 ± 0.00 | 26.88 ± 0.00 |
| moe2_het_staged_seq | 9.21 | 3.44 ± 0.00 | 9.73 ± 0.00 | 10.82 ± 0.00 |
| moe2_het_fused_batch | 5.63 | 3.64 ± 0.00 | 3.54 ± 0.00 | 7.01 ± 0.00 |
| moe2_het_stream | 6.41 | 3.53 ± 0.00 | 7.02 ± 0.00 | 16.92 ± 0.00 |
| densewide_het_serial | 1.15 | 1.44 ± 0.00 | 1.69 ± 0.00 | 4.06 ± 0.00 |
| densewide_het_staged_seq | 1.17 | 1.19 ± 0.00 | 3.54 ± 0.00 | 2.85 ± 0.00 |
| densewide_het_fused_batch | 1.85 | 2.38 ± 0.00 | 1.42 ± 0.00 | 3.45 ± 0.00 |
| densewide_het_stream | 1.05 | 1.58 ± 0.00 | 2.05 ± 0.00 | 4.04 ± 0.00 |
| dense_hom_serial | 1.55 | 5.73 ± 0.00 | 6.99 ± 0.00 | 11.52 ± 0.00 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

## 8. 虚拟动作工具延迟模拟（**仅为解析模拟，非真实工具**；L∈{0,5,20} ms）

公式：`overlap_total(L)=max(T_act+L, T_think)`（动作就绪后工具与 think 重叠）vs `no_overlap_total(L)=T_act+L+T_think`（参考串行基线）；`saving=1-overlap/no_overlap`。用 §6 的 1-seed 均值 T_act/T_think 计算；不实际 sleep、不占 GPU。

### B=1

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| moe2_het_serial | 0 | 15.15 | 28.03 | 28.03 | 43.18 | 35.1% |
| moe2_het_serial | 5 | 15.15 | 28.03 | 28.03 | 48.18 | 41.8% |
| moe2_het_serial | 20 | 15.15 | 28.03 | 35.15 | 63.18 | 44.4% |
| moe2_het_staged_seq | 0 | 18.64 | 28.13 | 28.13 | 46.78 | 39.9% |
| moe2_het_staged_seq | 5 | 18.64 | 28.13 | 28.13 | 51.78 | 45.7% |
| moe2_het_staged_seq | 20 | 18.64 | 28.13 | 38.64 | 66.78 | 42.1% |
| moe2_het_fused_batch | 0 | 12.50 | 19.07 | 19.07 | 31.57 | 39.6% |
| moe2_het_fused_batch | 5 | 12.50 | 19.07 | 19.07 | 36.57 | 47.9% |
| moe2_het_fused_batch | 20 | 12.50 | 19.07 | 32.50 | 51.57 | 37.0% |
| moe2_het_stream | 0 | 14.71 | 27.77 | 27.77 | 42.48 | 34.6% |
| moe2_het_stream | 5 | 14.71 | 27.77 | 27.77 | 47.48 | 41.5% |
| moe2_het_stream | 20 | 14.71 | 27.77 | 34.71 | 62.48 | 44.4% |
| densewide_het_serial | 0 | 4.62 | 8.51 | 8.51 | 13.13 | 35.2% |
| densewide_het_serial | 5 | 4.62 | 8.51 | 9.62 | 18.13 | 46.9% |
| densewide_het_serial | 20 | 4.62 | 8.51 | 24.62 | 33.13 | 25.7% |
| densewide_het_staged_seq | 0 | 5.34 | 8.71 | 8.71 | 14.05 | 38.0% |
| densewide_het_staged_seq | 5 | 5.34 | 8.71 | 10.34 | 19.05 | 45.7% |
| densewide_het_staged_seq | 20 | 5.34 | 8.71 | 25.34 | 34.05 | 25.6% |
| densewide_het_fused_batch | 0 | 6.03 | 9.86 | 9.86 | 15.89 | 38.0% |
| densewide_het_fused_batch | 5 | 6.03 | 9.86 | 11.03 | 20.89 | 47.2% |
| densewide_het_fused_batch | 20 | 6.03 | 9.86 | 26.03 | 35.89 | 27.5% |
| densewide_het_stream | 0 | 4.65 | 8.74 | 8.74 | 13.39 | 34.7% |
| densewide_het_stream | 5 | 4.65 | 8.74 | 9.65 | 18.39 | 47.5% |
| densewide_het_stream | 20 | 4.65 | 8.74 | 24.65 | 33.39 | 26.2% |
| dense_hom_serial | 0 | 9.81 | 14.22 | 14.22 | 24.03 | 40.8% |
| dense_hom_serial | 5 | 9.81 | 14.22 | 14.81 | 29.03 | 49.0% |
| dense_hom_serial | 20 | 9.81 | 14.22 | 29.81 | 44.03 | 32.3% |
| dense_hom_batched | 0 | 7.40 | 7.41 | 7.41 | 14.81 | 50.0% |
| dense_hom_batched | 5 | 7.40 | 7.41 | 12.40 | 19.81 | 37.4% |
| dense_hom_batched | 20 | 7.40 | 7.41 | 27.40 | 34.81 | 21.3% |

### B=32

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| moe2_het_serial | 0 | 15.69 | 29.38 | 29.38 | 45.06 | 34.8% |
| moe2_het_serial | 5 | 15.69 | 29.38 | 29.38 | 50.06 | 41.3% |
| moe2_het_serial | 20 | 15.69 | 29.38 | 35.69 | 65.06 | 45.2% |
| moe2_het_staged_seq | 0 | 18.46 | 28.55 | 28.55 | 47.01 | 39.3% |
| moe2_het_staged_seq | 5 | 18.46 | 28.55 | 28.55 | 52.01 | 45.1% |
| moe2_het_staged_seq | 20 | 18.46 | 28.55 | 38.46 | 67.01 | 42.6% |
| moe2_het_fused_batch | 0 | 12.02 | 18.43 | 18.43 | 30.45 | 39.5% |
| moe2_het_fused_batch | 5 | 12.02 | 18.43 | 18.43 | 35.45 | 48.0% |
| moe2_het_fused_batch | 20 | 12.02 | 18.43 | 32.02 | 50.45 | 36.5% |
| moe2_het_stream | 0 | 15.86 | 28.48 | 28.48 | 44.33 | 35.8% |
| moe2_het_stream | 5 | 15.86 | 28.48 | 28.48 | 49.33 | 42.3% |
| moe2_het_stream | 20 | 15.86 | 28.48 | 35.86 | 64.33 | 44.3% |
| densewide_het_serial | 0 | 4.42 | 8.08 | 8.08 | 12.50 | 35.4% |
| densewide_het_serial | 5 | 4.42 | 8.08 | 9.42 | 17.50 | 46.2% |
| densewide_het_serial | 20 | 4.42 | 8.08 | 24.42 | 32.50 | 24.9% |
| densewide_het_staged_seq | 0 | 5.26 | 8.36 | 8.36 | 13.62 | 38.6% |
| densewide_het_staged_seq | 5 | 5.26 | 8.36 | 10.26 | 18.62 | 44.9% |
| densewide_het_staged_seq | 20 | 5.26 | 8.36 | 25.26 | 33.62 | 24.9% |
| densewide_het_fused_batch | 0 | 4.46 | 8.14 | 8.14 | 12.60 | 35.4% |
| densewide_het_fused_batch | 5 | 4.46 | 8.14 | 9.46 | 17.60 | 46.2% |
| densewide_het_fused_batch | 20 | 4.46 | 8.14 | 24.46 | 32.60 | 25.0% |
| densewide_het_stream | 0 | 4.25 | 8.20 | 8.20 | 12.45 | 34.1% |
| densewide_het_stream | 5 | 4.25 | 8.20 | 9.25 | 17.45 | 47.0% |
| densewide_het_stream | 20 | 4.25 | 8.20 | 24.25 | 32.45 | 25.3% |
| dense_hom_serial | 0 | 9.44 | 13.83 | 13.83 | 23.27 | 40.6% |
| dense_hom_serial | 5 | 9.44 | 13.83 | 14.44 | 28.27 | 48.9% |
| dense_hom_serial | 20 | 9.44 | 13.83 | 29.44 | 43.27 | 32.0% |
| dense_hom_batched | 0 | 7.58 | 7.59 | 7.59 | 15.17 | 50.0% |
| dense_hom_batched | 5 | 7.58 | 7.59 | 12.58 | 20.17 | 37.6% |
| dense_hom_batched | 20 | 7.58 | 7.59 | 27.58 | 35.17 | 21.6% |

### B=128

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| moe2_het_serial | 0 | 16.48 | 43.36 | 43.36 | 59.84 | 27.5% |
| moe2_het_serial | 5 | 16.48 | 43.36 | 43.36 | 64.84 | 33.1% |
| moe2_het_serial | 20 | 16.48 | 43.36 | 43.36 | 79.84 | 45.7% |
| moe2_het_staged_seq | 0 | 22.38 | 33.20 | 33.20 | 55.57 | 40.3% |
| moe2_het_staged_seq | 5 | 22.38 | 33.20 | 33.20 | 60.57 | 45.2% |
| moe2_het_staged_seq | 20 | 22.38 | 33.20 | 42.38 | 75.57 | 43.9% |
| moe2_het_fused_batch | 0 | 12.81 | 19.82 | 19.82 | 32.63 | 39.3% |
| moe2_het_fused_batch | 5 | 12.81 | 19.82 | 19.82 | 37.63 | 47.3% |
| moe2_het_fused_batch | 20 | 12.81 | 19.82 | 32.81 | 52.63 | 37.7% |
| moe2_het_stream | 0 | 16.96 | 33.88 | 33.88 | 50.84 | 33.4% |
| moe2_het_stream | 5 | 16.96 | 33.88 | 33.88 | 55.84 | 39.3% |
| moe2_het_stream | 20 | 16.96 | 33.88 | 36.96 | 70.84 | 47.8% |
| densewide_het_serial | 0 | 4.27 | 8.33 | 8.33 | 12.60 | 33.9% |
| densewide_het_serial | 5 | 4.27 | 8.33 | 9.27 | 17.60 | 47.3% |
| densewide_het_serial | 20 | 4.27 | 8.33 | 24.27 | 32.60 | 25.6% |
| densewide_het_staged_seq | 0 | 5.90 | 8.75 | 8.75 | 14.66 | 40.3% |
| densewide_het_staged_seq | 5 | 5.90 | 8.75 | 10.90 | 19.66 | 44.5% |
| densewide_het_staged_seq | 20 | 5.90 | 8.75 | 25.90 | 34.66 | 25.3% |
| densewide_het_fused_batch | 0 | 5.65 | 9.10 | 9.10 | 14.76 | 38.3% |
| densewide_het_fused_batch | 5 | 5.65 | 9.10 | 10.65 | 19.76 | 46.1% |
| densewide_het_fused_batch | 20 | 5.65 | 9.10 | 25.65 | 34.76 | 26.2% |
| densewide_het_stream | 0 | 4.68 | 8.72 | 8.72 | 13.40 | 34.9% |
| densewide_het_stream | 5 | 4.68 | 8.72 | 9.68 | 18.40 | 47.4% |
| densewide_het_stream | 20 | 4.68 | 8.72 | 24.68 | 33.40 | 26.1% |
| dense_hom_serial | 0 | 14.26 | 25.78 | 25.78 | 40.04 | 35.6% |
| dense_hom_serial | 5 | 14.26 | 25.78 | 25.78 | 45.04 | 42.8% |
| dense_hom_serial | 20 | 14.26 | 25.78 | 34.26 | 60.04 | 42.9% |
| dense_hom_batched | 0 | 7.25 | 7.26 | 7.26 | 14.51 | 50.0% |
| dense_hom_batched | 5 | 7.25 | 7.26 | 12.25 | 19.51 | 37.2% |
| dense_hom_batched | 20 | 7.25 | 7.26 | 27.25 | 34.51 | 21.0% |

## 9. 预注册判据判定

### moe2_het

| B | method | T_speak ratio | R1 ≤0.90 | T_act ratio | R2 ≤0.90 | T_all ratio | R3 ≤0.90 | wall ratio | R4 ≤0.90 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | moe2_het_staged_seq | 0.98× | N | 1.23× | N | 1.00× | N | 1.06× | N |
| B1 | moe2_het_fused_batch | 0.98× | N | 0.83× | Y | 0.68× | Y | 0.67× | Y |
| B1 | moe2_het_stream | 0.94× | N | 0.97× | N | 0.99× | N | 1.03× | N |
| B32 | moe2_het_staged_seq | 0.98× | N | 1.18× | N | 0.97× | N | 0.89× | Y |
| B32 | moe2_het_fused_batch | 0.97× | N | 0.77× | Y | 0.63× | Y | 0.59× | Y |
| B32 | moe2_het_stream | 0.97× | N | 1.01× | N | 0.97× | N | 0.83× | Y |
| B128 | moe2_het_staged_seq | 1.26× | N | 1.36× | N | 0.77× | Y | 0.98× | N |
| B128 | moe2_het_fused_batch | 0.92× | N | 0.78× | Y | 0.46× | Y | 0.75× | Y |
| B128 | moe2_het_stream | 0.99× | N | 1.03× | N | 0.78× | Y | 0.95× | N |

注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。只有 `*_stream` 的 R1–R4 与 R5 是异步证据。

- B=1 R5 stream-vs-serial: ratios={'t_speak_ms': 0.937, 't_act_ms': 0.971, 't_all_ms': 0.991, 'wall_ms_per_seq': 1.031} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=32 R5 stream-vs-serial: ratios={'t_speak_ms': 0.966, 't_act_ms': 1.011, 't_all_ms': 0.969, 'wall_ms_per_seq': 0.834} → **R5 GAIN**（CUDA stream concurrency gives <=0.90x on at least one metric）
- B=128 R5 stream-vs-serial: ratios={'t_speak_ms': 0.99, 't_act_ms': 1.029, 't_all_ms': 0.781, 'wall_ms_per_seq': 0.95} → **R5 GAIN**（CUDA stream concurrency gives <=0.90x on at least one metric）

### densewide_het

| B | method | T_speak ratio | R1 ≤0.90 | T_act ratio | R2 ≤0.90 | T_all ratio | R3 ≤0.90 | wall ratio | R4 ≤0.90 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | densewide_het_staged_seq | 1.13× | N | 1.16× | N | 1.02× | N | 0.96× | N |
| B1 | densewide_het_fused_batch | 1.79× | N | 1.30× | N | 1.16× | N | 0.88× | Y |
| B1 | densewide_het_stream | 0.96× | N | 1.00× | N | 1.03× | N | 1.21× | N |
| B32 | densewide_het_staged_seq | 1.18× | N | 1.19× | N | 1.03× | N | 0.93× | N |
| B32 | densewide_het_fused_batch | 1.48× | N | 1.01× | N | 1.01× | N | 0.83× | Y |
| B32 | densewide_het_stream | 1.07× | N | 0.96× | N | 1.02× | N | 0.96× | N |
| B128 | densewide_het_staged_seq | 0.91× | N | 1.38× | N | 1.05× | N | 1.21× | N |
| B128 | densewide_het_fused_batch | 1.64× | N | 1.32× | N | 1.09× | N | 1.51× | N |
| B128 | densewide_het_stream | 1.02× | N | 1.10× | N | 1.05× | N | 1.59× | N |

注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。只有 `*_stream` 的 R1–R4 与 R5 是异步证据。

- B=1 R5 stream-vs-serial: ratios={'t_speak_ms': 0.961, 't_act_ms': 1.005, 't_all_ms': 1.028, 'wall_ms_per_seq': 1.206} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=32 R5 stream-vs-serial: ratios={'t_speak_ms': 1.074, 't_act_ms': 0.961, 't_all_ms': 1.015, 'wall_ms_per_seq': 0.958} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=128 R5 stream-vs-serial: ratios={'t_speak_ms': 1.018, 't_act_ms': 1.095, 't_all_ms': 1.046, 'wall_ms_per_seq': 1.595} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）

### dense_hom（同深度对照）

| B | T_all ratio batched/serial | T_all speedup | wall ratio | wall speedup |
|---|---|---|---|---|
| B1 | 0.52× | 1.92× | 0.45× | 2.22× |
| B32 | 0.55× | 1.82× | 0.58× | 1.71× |
| B128 | 0.28× | 3.55× | 0.60× | 1.65× |


## 10. 结论与边界

**moe2_het**

- B=1：moe2_het_staged_seq: T_speak 0.98×（提前 +0.22 ms），T_act 1.23×（提前 -3.49 ms），T_all 1.00×（提前 -0.11 ms），wall 1.06×；moe2_het_fused_batch: T_speak 0.98×（提前 +0.15 ms），T_act 0.83×（提前 +2.65 ms），T_all 0.68×（提前 +8.96 ms），wall 0.67×；moe2_het_stream: T_speak 0.94×（提前 +0.57 ms），T_act 0.97×（提前 +0.44 ms），T_all 0.99×（提前 +0.26 ms），wall 1.03×。
- B=32：moe2_het_staged_seq: T_speak 0.98×（提前 +0.19 ms），T_act 1.18×（提前 -2.77 ms），T_all 0.97×（提前 +0.83 ms），wall 0.89×；moe2_het_fused_batch: T_speak 0.97×（提前 +0.28 ms），T_act 0.77×（提前 +3.67 ms），T_all 0.63×（提前 +10.94 ms），wall 0.59×；moe2_het_stream: T_speak 0.97×（提前 +0.30 ms），T_act 1.01×（提前 -0.17 ms），T_all 0.97×（提前 +0.90 ms），wall 0.83×。
- B=128：moe2_het_staged_seq: T_speak 1.26×（提前 -2.60 ms），T_act 1.36×（提前 -5.90 ms），T_all 0.77×（提前 +10.16 ms），wall 0.98×；moe2_het_fused_batch: T_speak 0.92×（提前 +0.78 ms），T_act 0.78×（提前 +3.67 ms），T_all 0.46×（提前 +23.54 ms），wall 0.75×；moe2_het_stream: T_speak 0.99×（提前 +0.10 ms），T_act 1.03×（提前 -0.48 ms），T_all 0.78×（提前 +9.48 ms），wall 0.95×。

**densewide_het**

- B=1：densewide_het_staged_seq: T_speak 1.13×（提前 -0.28 ms），T_act 1.16×（提前 -0.72 ms），T_all 1.02×（提前 -0.20 ms），wall 0.96×；densewide_het_fused_batch: T_speak 1.79×（提前 -1.75 ms），T_act 1.30×（提前 -1.41 ms），T_all 1.16×（提前 -1.35 ms），wall 0.88×；densewide_het_stream: T_speak 0.96×（提前 +0.09 ms），T_act 1.00×（提前 -0.02 ms），T_all 1.03×（提前 -0.24 ms），wall 1.21×。
- B=32：densewide_het_staged_seq: T_speak 1.18×（提前 -0.36 ms），T_act 1.19×（提前 -0.84 ms），T_all 1.03×（提前 -0.28 ms），wall 0.93×；densewide_het_fused_batch: T_speak 1.48×（提前 -0.95 ms），T_act 1.01×（提前 -0.04 ms），T_all 1.01×（提前 -0.06 ms），wall 0.83×；densewide_het_stream: T_speak 1.07×（提前 -0.15 ms），T_act 0.96×（提前 +0.17 ms），T_all 1.02×（提前 -0.12 ms），wall 0.96×。
- B=128：densewide_het_staged_seq: T_speak 0.91×（提前 +0.22 ms），T_act 1.38×（提前 -1.63 ms），T_all 1.05×（提前 -0.42 ms），wall 1.21×；densewide_het_fused_batch: T_speak 1.64×（提前 -1.65 ms），T_act 1.32×（提前 -1.38 ms），T_all 1.09×（提前 -0.77 ms），wall 1.51×；densewide_het_stream: T_speak 1.02×（提前 -0.05 ms），T_act 1.10×（提前 -0.41 ms），T_all 1.05×（提前 -0.39 ms），wall 1.59×。

**stream 并发本身是否有增益（R5）**

- moe2_het B=1：stream/serial 比值 T_speak=0.94×，T_act=0.97×，T_all=0.99×，wall_per_seq=1.03× → **无 ≤0.90× 增益**。
- moe2_het B=32：stream/serial 比值 T_speak=0.97×，T_act=1.01×，T_all=0.97×，wall_per_seq=0.83× → **有 ≤0.90× 的增益**。
- moe2_het B=128：stream/serial 比值 T_speak=0.99×，T_act=1.03×，T_all=0.78×，wall_per_seq=0.95× → **有 ≤0.90× 的增益**。
- densewide_het B=1：stream/serial 比值 T_speak=0.96×，T_act=1.00×，T_all=1.03×，wall_per_seq=1.21× → **无 ≤0.90× 增益**。
- densewide_het B=32：stream/serial 比值 T_speak=1.07×，T_act=0.96×，T_all=1.02×，wall_per_seq=0.96× → **无 ≤0.90× 增益**。
- densewide_het B=128：stream/serial 比值 T_speak=1.02×，T_act=1.10×，T_all=1.05×，wall_per_seq=1.59× → **无 ≤0.90× 增益**。
- **稳定判定**：moe2_het 达到稳定 stream 增益（≥2 个 B 任一项 ≤0.90×，或 T_all/wall ≤0.90×）；仍需结合幅度与单批 event 噪声谨慎解读，不据此单独宣称普遍异步加速。

**收益归因与边界**

- **moe2_het_fused_batch 的收益结构**（vs serial，3-seed 均值）：B=1: T_speak 0.98× / T_act 0.83× / T_all 0.68× / wall 0.67×；B=32: T_speak 0.97× / T_act 0.77× / T_all 0.63× / wall 0.59×；B=128: T_speak 0.92× / T_act 0.78× / T_all 0.46× / wall 0.75×（同步融合，非异步）。
- **densewide_het_fused_batch 的收益结构**（vs serial，3-seed 均值）：B=1: T_speak 1.79× / T_act 1.30× / T_all 1.16× / wall 0.88×；B=32: T_speak 1.48× / T_act 1.01× / T_all 1.01× / wall 0.83×；B=128: T_speak 1.64× / T_act 1.32× / T_all 1.09× / wall 1.51×（同步融合，非异步）。
- **同步融合批量（`*_fused_batch`）**：收益来自把活跃 branch 合并成一个大 batch（共享 attn/MoE 对联合 token batch 只算一次），是**同步吞吐**收益，不是异步；早输出只在 stage 边界。`*_staged_seq` 是逐 branch 调度、没有融合，仅用于把“分段调度”与“批量融合”分开。
- **首输出/行动提前**：由异构深度（speak 2 层、act 4 层）与执行顺序决定；`het_serial` 先做 speak(2) 再做 act(4)，所以 `T_speak` 已早、`T_act` 已先于 think；真正异步的增量只认 `*_stream` 相对 `*_serial` 的 event 差值（本次全无）。`het_fused_batch` 相对 `het_serial` 主要提前 `T_act`（0.80–0.81×）与 `T_all`（0.67–0.68×），`T_speak`≈1.00×；`het_staged_seq` 无早输出/总吞吐收益（T_speak≈1.00×、T_act≈1.20×、T_all≈1.00×）。
- **总完成时间**：由最深的 think（8 层）+ trunk 决定；`het_fused_batch` 相对 serial 的 `T_all` 0.67–0.68×、wall 0.67–0.68×（同步融合）。总吞吐（wall ms/seq）与单请求首输出是不同口径，分开看 §5 与 §7。
- **MoE 稀疏 Python 开销**：naive 稀疏 top-1 MoE 的 fused 墙钟比同宽 dense_het fused 慢约 2.1–2.5×（B=1 2.13×；serial 约 3.1–3.5×）；即使 FLOPs/active FFN 宽度相近（FLOPs 由另一报告给出），**墙钟上并不省**——这是 Python 逐专家 index_select 开销 + 更多参数，不是 FLOPs 结论。
- **action 可在 think 完成前发出**：由 T_act<T_think 的窗口（§7 的 `T_think−T_act`）表示；这是 head 就绪时间，不代表在真实系统中已执行了工具。§8 的 L 重叠只是解析模拟（虚拟工具，非真实）。
- 适用边界：单张 RTX 5080、进程内 batch 计时、toy 查表任务（H 跳）、小模型/小 kernel；CUDA stream 并发在本规模常被 launch 开销与 kernel 串行化吃掉。未测：多卡、真实 serving 并发、真实 LLM、持续多请求流水（F5）。B=1 的 event 单批中位数噪声较大（旧 F4 seed 间可达 2×），故同时给 wall 多请求均值。不同 seed 的 ckpt 质量不同，速度结论以同 ckpt 内比较为主、多 seeds 均值±sd 报告。
- 本实验**不涉及训练**；ckpt 由 fork-runner 提供，质量/FLOPs 由另一 agent 分析；本文件只覆盖墙钟/异步证据。

## 11. 复现与文件

- 命令：`python.exe moe_multiexit_bench.py --device cuda --rounds 3 --warmup 2 --seeds 0 --bs 1,32,128 --n_by_b 1:32,32:512,128:1024 --n_test 3000 --n_correct 512 --acc_bs 256 --variants moe2_het,densewide_het,dense_hom --out moe_multiexit_bench_extra.json --md moe_multiexit_bench_extra.md --log moe_multiexit_bench_extra.log --wait_quiet_sec 60 --quiet_confirm 2 --quiet_poll_sec 5`
- 产物：`moe_multiexit_bench.py`、`moe_multiexit_bench.json`（原始 per-round + per-seed + aggregate + verdict）、`moe_multiexit_bench.md`（本报告）、`moe_multiexit_bench.log`（运行日志）。
- JSON 结构：`meta`（config/env/snapshots/aggregate）、`runs[seed].variants[variant]` 下 `info / acc / correctness / event / wall`；`meta.aggregate` 下 `wall/event/acc/correctness/derived/tool_sim/verdict`。
- 复现注意：需独占 GPU（脚本运行前检测其它 python 进程；`--allow_shared` 可强行共享但会标记 `shared_gpu=true`）；不重新训练；若 ckpt 不在默认命名，用 `--ckpt_glob` / `--variants` 调整。

## 附录 A：逐 seed 中位数（wall ms/seq）

**B=1**

| method | seed0 |
|---|---|
| moe2_het_serial | 30.6600 |
| moe2_het_staged_seq | 32.4240 |
| moe2_het_fused_batch | 20.4326 |
| moe2_het_stream | 31.6079 |
| densewide_het_serial | 9.0454 |
| densewide_het_staged_seq | 8.7124 |
| densewide_het_fused_batch | 7.9231 |
| densewide_het_stream | 10.9087 |
| dense_hom_serial | 16.0774 |
| dense_hom_batched | 7.2464 |

**B=32**

| method | seed0 |
|---|---|
| moe2_het_serial | 1.0724 |
| moe2_het_staged_seq | 0.9506 |
| moe2_het_fused_batch | 0.6343 |
| moe2_het_stream | 0.8943 |
| densewide_het_serial | 0.3017 |
| densewide_het_staged_seq | 0.2806 |
| densewide_het_fused_batch | 0.2503 |
| densewide_het_stream | 0.2891 |
| dense_hom_serial | 0.4442 |
| dense_hom_batched | 0.2592 |

**B=128**

| method | seed0 |
|---|---|
| moe2_het_serial | 0.2926 |
| moe2_het_staged_seq | 0.2861 |
| moe2_het_fused_batch | 0.2206 |
| moe2_het_stream | 0.2778 |
| densewide_het_serial | 0.0647 |
| densewide_het_staged_seq | 0.0781 |
| densewide_het_fused_batch | 0.0980 |
| densewide_het_stream | 0.1033 |
| dense_hom_serial | 0.1003 |
| dense_hom_batched | 0.0606 |

## 附录 B：逐 seed 事件中位数（ms）

**B=1**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| moe2_het_serial | 9.01 | 15.15 | 28.03 | 28.03 |
| moe2_het_staged_seq | 8.80 | 18.64 | 28.13 | 28.13 |
| moe2_het_fused_batch | 8.86 | 12.50 | 19.07 | 19.07 |
| moe2_het_stream | 8.44 | 14.71 | 27.77 | 27.77 |
| densewide_het_serial | 2.23 | 4.62 | 8.51 | 8.51 |
| densewide_het_staged_seq | 2.51 | 5.34 | 8.71 | 8.71 |
| densewide_het_fused_batch | 3.99 | 6.03 | 9.86 | 9.86 |
| densewide_het_stream | 2.14 | 4.65 | 8.74 | 8.74 |
| dense_hom_serial | 5.71 | 9.81 | 14.22 | 14.22 |
| dense_hom_batched | 7.39 | 7.40 | 7.41 | 7.41 |

**B=32**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| moe2_het_serial | 8.96 | 15.69 | 29.38 | 29.38 |
| moe2_het_staged_seq | 8.77 | 18.46 | 28.55 | 28.55 |
| moe2_het_fused_batch | 8.68 | 12.02 | 18.43 | 18.43 |
| moe2_het_stream | 8.66 | 15.86 | 28.48 | 28.48 |
| densewide_het_serial | 1.97 | 4.42 | 8.08 | 8.08 |
| densewide_het_staged_seq | 2.33 | 5.26 | 8.36 | 8.36 |
| densewide_het_fused_batch | 2.92 | 4.46 | 8.14 | 8.14 |
| densewide_het_stream | 2.12 | 4.25 | 8.20 | 8.20 |
| dense_hom_serial | 5.26 | 9.44 | 13.83 | 13.83 |
| dense_hom_batched | 7.57 | 7.58 | 7.59 | 7.59 |

**B=128**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| moe2_het_serial | 10.04 | 16.48 | 43.36 | 43.36 |
| moe2_het_staged_seq | 12.65 | 22.38 | 33.20 | 33.20 |
| moe2_het_fused_batch | 9.27 | 12.81 | 19.82 | 19.82 |
| moe2_het_stream | 9.94 | 16.96 | 33.88 | 33.88 |
| densewide_het_serial | 2.58 | 4.27 | 8.33 | 8.33 |
| densewide_het_staged_seq | 2.36 | 5.90 | 8.75 | 8.75 |
| densewide_het_fused_batch | 4.23 | 5.65 | 9.10 | 9.10 |
| densewide_het_stream | 2.63 | 4.68 | 8.72 | 8.72 |
| dense_hom_serial | 7.27 | 14.26 | 25.78 | 25.78 |
| dense_hom_batched | 7.24 | 7.25 | 7.26 | 7.26 |

## 附录 C：native forward vs serial 分解（信息性）

| variant | native vs serial max abs Δ (worst seed) | argmax agree (min) |
|---|---|---|
| moe2_het | 0.00e+00 | 1.0000 |
| densewide_het | 0.00e+00 | 1.0000 |
| dense_hom | 0.00e+00 | 1.0000 |

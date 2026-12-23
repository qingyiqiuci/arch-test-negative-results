# MoE 多出口（宽度）+ 共享主干多出口：墙钟 / 异步收益实测

> 生成时间：2026-12-23T19:34:22+08:00 ｜ 脚本：`moe_multiexit_bench.py` ｜ 仅推理计时，**不训练、不改 ckpt**。
> 单卡 RTX 5080 / PyTorch；toy 任务（test n=3000, seed=202, act_mode=think）。本报告为**进程内单请求/同批计时**，不是 serving 系统吞吐，也不是真实 LLM/多卡结论。

## 0. 一句话结论

- **正确性门**：全部 PASS（staged_seq/fused_batch/stream/batched 对 serial，1 seeds）；最大 logit 差与 argmax 一致率见 §4。
- **pilot_dense_het_H8 相对同 ckpt serial（1-seed 均值比，<1 更快）**：B=1: dense_het_staged_seq: T_speak 1.04× / T_act 1.18× / T_all 0.98× / wall 0.97× vs serial；dense_het_fused_batch: T_speak 1.29× / T_act 1.00× / T_all 0.89× / wall 0.82× vs serial；dense_het_stream: T_speak 1.14× / T_act 1.09× / T_all 1.02× / wall 0.93× vs serial
- **pilot_dense_het_H8 stream 并发自身（R5，≤0.90× 任一项）**：B=1:无增益。
- **pilot_moe1_het_H8 相对同 ckpt serial（1-seed 均值比，<1 更快）**：B=1: het_staged_seq: T_speak 0.86× / T_act 1.05× / T_all 0.91× / wall 0.87× vs serial；het_fused_batch: T_speak 0.96× / T_act 0.73× / T_all 0.64× / wall 0.73× vs serial；het_stream: T_speak 0.83× / T_act 0.85× / T_all 0.90× / wall 1.06× vs serial
- **pilot_moe1_het_H8 stream 并发自身（R5，≤0.90× 任一项）**：B=1:增益。
- **虚拟工具延迟（模拟，B=1，L=5ms）**：dense_het_serial L=5ms: overlap 9.20 vs no-overlap 17.37 ms（saving 47.0%）；dense_het_fused_batch L=5ms: overlap 9.21 vs no-overlap 16.51 ms（saving 44.2%）；dense_het_stream L=5ms: overlap 9.57 vs no-overlap 17.91 ms（saving 46.6%）；het_serial L=5ms: overlap 27.71 vs no-overlap 48.75 ms（saving 43.2%）；het_fused_batch L=5ms: overlap 17.66 vs no-overlap 34.44 ms（saving 48.7%）；het_stream L=5ms: overlap 25.01 vs no-overlap 43.71 ms（saving 42.8%）。

## 1. 预注册口径（跑前写入脚本 docstring；未因结果修改）

- 方法：`het_serial`（trunk→speak(2)→act(4)→think(8) 串行）、`het_staged_seq`（**逐 branch 顺序**的 stage 调度，非融合：stage0 layers 0–1×3 支→speak；stage1 layers 2–3×[act,think]→act（+think@4）；stage2 layers 4–7×[think]→think；等价 `run_stage`）、`het_fused_batch`（**同步跨 branch 融合 batch**：每 stage 把活跃 branch hidden stack 成 [nb,B,T,D]，共享 attention / 稀疏 MoE / base FFN 在联合 token batch 上只算一次，LoRA 按 branch 分组；阶段边界出 head；旧 F4 `HetBatchedRunner` 的 MoE 版）、`het_stream`（trunk 后 3 个 CUDA stream 并发，launch 顺序 speak→act→think；default 流等待 3 个 done event）。同深度对照：`hom_serial` / `hom_batched`（moe1_hom 全支 depth 8；batched 同步融合整批）。`staged_seq` 与 `fused_batch` 都是**同步**执行，不是异步；只有 `stream` 是真并发尝试。
- 时间定义（全部从**请求开始**、含 trunk 起算）：`T_speak`(TTFB)=首输出 speak 就绪；`T_act`(TTA)=行动头就绪；`T_think`(TTT)=think 头就绪；`T_think4`=think@4 中间头就绪（若有）；`T_all=max(T_speak,T_act,T_think)`；`T_trunk`=trunk 完成；`wall_ms`=host 端到端单批耗时（含 launch+sync）。
- wall 协议：每 B warmup 2 次/方法，5 轮 interleaved（奇偶轮方法顺序反转）；B=1 每轮 16 seqs；每轮 ms/seq，取 2 轮中位数；1 seeds 报告 mean±sd（样本 sd, ddof=1）。
- event 协议：每 B 每轮 1 个 batch；warmup 1 次/方法，2 轮 interleaved，取中位数；1 seeds mean±sd。
- 正确性门：staged_seq/fused_batch/stream/hom_batched（及 native forward）对同 checkpoint `serial` logits，前 64 test seqs：`max|Δ| < 1e-3` 或 argmax 100% 一致；同时报告全 64 上各方法 acc。
- 收益口径：比值 = 方法 / 同 ckpt serial（<1 更快）。预注册阈值（对每个非 serial 方法分别判定）：`T_speak`≤0.90×（首输出提前）、`T_act`≤0.90×（行动可用提前）、`T_all`≤0.90×（总完成降低）、`wall ms/seq`≤0.90×（吞吐提升）；stream 自身是否 ≤0.90× 任一项为 R5（真并发增益）。`*_fused_batch` 的收益只能归因于**同步 batch 融合**，不是异步；未达阈值一律如实写“无显著收益”。
- 虚拟工具延迟：**解析模拟**（非真实工具、无真实 sleep），用实测 `T_act`,`T_think`：`overlap=max(T_act+L, T_think)` vs `no_overlap=T_act+L+T_think`，L∈{0,5,20} ms。

## 2. 环境、GPU 独占性与运行记录

- Python: `D:\python1123\python.exe`；torch 2.9.1+cu128；CUDA 12.8；GPU: NVIDIA GeForce RTX 5080；driver 621.01；platform: Windows-11-10.0.26100-SP0
- 开始：2026-12-23T19:34:14+08:00；结束：2026-12-23T19:34:22+08:00；wall 总耗时 7.9s。
- ckpt 落盘时间：`pilot_dense_het_H8_s0` 2026-12-23T19:31:37+08:00；`pilot_moe1_het_H8_s0` 2026-12-23T19:33:57+08:00
- **独占判定**：`shared_gpu=False`（定义：其它 GPU 计算/训练/bench 进程，或 nvidia-smi 显存 >4.2GB / 利用率 ≥50%）；`cpu_cotenancy_seen`=[]（只记录，不影响 GPU 独占判定；若存在，B=1 的 host/CPU-launch 计时可能轻微受 CPU 竞争影响）。
  - 逐次快照（GPU 原始 nvidia-smi CSV 见 JSON `meta.snapshots`）：
  - before @ 2026-12-23T19:34:14+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 2320, 16303, 5, 1267, 56.07, 42.17`；gpu_competitors=none; other_python=none
  - after @ 2026-12-23T19:34:22+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 2998, 16303, 25, 3150, 86.75, 44.50`；gpu_competitors=none; other_python=none
  - ✅ 运行前、每个 seed 之后与结束时均未见其它 GPU 竞争进程（nvidia-smi 显存/利用率均处于本 bench 自身水平）；视为 GPU 独占窗口。
- 本 bench 进程 CUDA `max_memory_allocated`（MiB，按 seed）：seed0=147.5；逐 seed 的 nvidia-smi 显存/利用率见上。
- 复现命令：`python.exe moe_multiexit_bench.py --device cuda --rounds 2 --warmup 1 --seeds 0 --bs 1 --n_by_b 1:16 --n_test 64 --n_correct 64 --ckpt_glob moe_me_ckpt_pilot_*_H8_s0.pt --variants pilot_dense_het_H8,pilot_moe1_het_H8 --out moe_multiexit_bench_smoke.json --md moe_multiexit_bench_smoke.md --log moe_multiexit_bench_smoke.log`

## 3. 模型 / checkpoints / 数据

| variant | ckpt | params | branch_depths | R | trunk L | LoRA r | H | methods |
|---|---|---|---|---|---|---|---|---|
| pilot_dense_het_H8 | moe_me_ckpt_pilot_dense_het_H8_s0.pt | 1,938,588 | [2, 8, 4] | 8 | 4 | 16 | 8 | `dense_het_serial`, `dense_het_staged_seq`, `dense_het_fused_batch`, `dense_het_stream` |
| pilot_moe1_het_H8 | moe_me_ckpt_pilot_moe1_het_H8_s0.pt | 4,317,900 | [2, 8, 4] | 8 | 4 | 16 | 8 | `het_serial`, `het_staged_seq`, `het_fused_batch`, `het_stream` |

- 数据：`moe_multiexit.gen_data_hops(n=3000, seed=202, hops=H, act_mode='think')`；n=64, test seed=202, act_mode=think, H=8。计时子集：B=1 用前 16 seqs；正确性用前 64 seqs；acc 用全部 64。
- 参数量为 `model_params` 口径（参考信息；FLOPs/质量分析由另一 agent 负责，本文件只报告 acc 与时间）。

## 4. 正确性与质量（1 seeds 均值±sd；全 64 test）

| variant | method | speak | think | act | macro | max abs Δ vs serial (worst seed) | argmax agree (min) | gate (Δ<1e-3 or agree=1) | strict Δ<1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| pilot_dense_het_H8 | dense_het_serial | 1.0000 ± 0.0000 | 0.8750 ± 0.0000 | 0.8750 ± 0.0000 | 0.9167 ± 0.0000 | ref | — | ref | — |
| pilot_dense_het_H8 | dense_het_staged_seq | 1.0000 ± 0.0000 | 0.8750 ± 0.0000 | 0.8750 ± 0.0000 | 0.9167 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| pilot_dense_het_H8 | dense_het_fused_batch | 1.0000 ± 0.0000 | 0.8750 ± 0.0000 | 0.8750 ± 0.0000 | 0.9167 ± 0.0000 | ≤3.81e-06 | 1.0000 | PASS | PASS |
| pilot_dense_het_H8 | dense_het_stream | 1.0000 ± 0.0000 | 0.8750 ± 0.0000 | 0.8750 ± 0.0000 | 0.9167 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| pilot_moe1_het_H8 | het_serial | 1.0000 ± 0.0000 | 0.9062 ± 0.0000 | 0.9219 ± 0.0000 | 0.9427 ± 0.0000 | ref | — | ref | — |
| pilot_moe1_het_H8 | het_staged_seq | 1.0000 ± 0.0000 | 0.9062 ± 0.0000 | 0.9219 ± 0.0000 | 0.9427 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| pilot_moe1_het_H8 | het_fused_batch | 1.0000 ± 0.0000 | 0.9062 ± 0.0000 | 0.9219 ± 0.0000 | 0.9427 ± 0.0000 | ≤4.17e-06 | 1.0000 | PASS | PASS |
| pilot_moe1_het_H8 | het_stream | 1.0000 ± 0.0000 | 0.9062 ± 0.0000 | 0.9219 ± 0.0000 | 0.9427 ± 0.0000 | ≤0.00e+00 | 1.0000 | PASS | PASS |

说明：`serial` 行为参考，无 Δ；`native` 行（若存在）为 `model(idx)` 与 bench 的 serial 分解对照，列在附录；gate 只约束 staged/stream/batched 对 serial。

## 5. Wall-clock（ms/seq；2 轮 interleaved 中位数，1 seeds mean±sd）

### B=1（每轮 n=16 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| dense_het_serial | pilot_dense_het_H8 | 9.9979 ± 0.0000 | 1.00× | 1.00× | — |
| dense_het_staged_seq | pilot_dense_het_H8 | 9.7166 ± 0.0000 | 1.03× | 0.97× | — |
| dense_het_fused_batch | pilot_dense_het_H8 | 8.1997 ± 0.0000 | 1.22× | 0.82× | — |
| dense_het_stream | pilot_dense_het_H8 | 9.2599 ± 0.0000 | 1.08× | 0.93× | — |
| het_serial | pilot_moe1_het_H8 | 40.1078 ± 0.0000 | 1.00× | 1.00× | — |
| het_staged_seq | pilot_moe1_het_H8 | 34.8797 ± 0.0000 | 1.15× | 0.87× | — |
| het_fused_batch | pilot_moe1_het_H8 | 29.4154 ± 0.0000 | 1.36× | 0.73× | — |
| het_stream | pilot_moe1_het_H8 | 42.3730 ± 0.0000 | 0.95× | 1.06× | — |

注：speedup vs serial = serial 均值 / 方法均值（>1 更快）；hom_batched 为 moe1_hom 同深度同步整批。每格 ms/seq 已按该 B 每轮请求数汇总（B=1: 16）；B=1 为 32 个请求（任务允许 32/128，取 32 以控制总时长，事件计时不受影响）。

## 6. CUDA-event 时间线（ms，从请求开始/含 trunk；2 轮中位数，1 seeds mean±sd）

GPU 时间线（事件顺序；`T_*` 均为从请求开始累计的绝对时间）：

- `*_serial`：`start` → trunk → `fork` → **speak(2)** → `T_speak` → **act(4)** → `T_act` → **think(8)**（在 think 深度 4 记录 `T_think4`）→ `T_think`；`T_all=T_think`。
- `*_staged_seq`：trunk → stage0（layers0–1，依次 speak→act→think，无跨支融合）→ `T_speak`；stage1（act 层2–3 → `T_act`；think 层2–3 → `T_think4`）；stage2（think 层4–7）→ `T_think`。
- `*_fused_batch`：trunk → stage0（活跃 3 支 stack 成联合 batch，共享 attn/MoE/base FFN 一次）→ `T_speak`；stage1（2 支联合 batch）→ `T_act`≈`T_think4`（stage 边界同时返回）；stage2（think 1 支层4–7）→ `T_think`。
- `*_stream`：trunk → `fork` → 3 条 stream 分别执行 speak(2)/act(4)/think(8)（launch 顺序 speak→act→think，think 内 depth4 记录 `T_think4`）→ 各自 done event；default 流 `wait_stream` 汇合；`T_speak/T_act/T_think` 为各 done event 相对 start 的累计时间，`T_all=max`。
- `hom_batched`：trunk + 3 支 × 8 层融合成一次 batch-3 forward（同步）→ 全部 head 同时就绪；无 fork 事件 → `T_trunk=—`，`T_speak=T_act=T_think=T_all`。

### B=1（每轮 1 个 batch，batch=1）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| dense_het_serial | 1.14 | 2.10 ± 0.00 | 4.20 ± 0.00 | 8.17 ± 0.00 | 6.28 ± 0.00 | 8.17 ± 0.00 | 8.21 |
| dense_het_staged_seq | 1.20 | 2.17 ± 0.00 | 4.95 ± 0.00 | 8.01 ± 0.00 | 5.92 ± 0.00 | 8.01 ± 0.00 | 8.04 |
| dense_het_fused_batch | 1.10 | 2.70 ± 0.00 | 4.21 ± 0.00 | 7.30 ± 0.00 | 4.22 ± 0.00 | 7.30 ± 0.00 | 7.33 |
| dense_het_stream | 1.23 | 2.38 ± 0.00 | 4.57 ± 0.00 | 8.34 ± 0.00 | 6.45 ± 0.00 | 8.34 ± 0.00 | 8.38 |
| het_serial | 5.64 | 9.20 ± 0.00 | 16.04 ± 0.00 | 27.71 ± 0.00 | 21.77 ± 0.00 | 27.71 ± 0.00 | 27.75 |
| het_staged_seq | 5.18 | 7.90 ± 0.00 | 16.82 ± 0.00 | 25.33 ± 0.00 | 19.71 ± 0.00 | 25.33 ± 0.00 | 25.37 |
| het_fused_batch | 5.38 | 8.84 ± 0.00 | 11.78 ± 0.00 | 17.66 ± 0.00 | 11.79 ± 0.00 | 17.66 ± 0.00 | 17.70 |
| het_stream | 4.79 | 7.66 ± 0.00 | 13.70 ± 0.00 | 25.01 ± 0.00 | 19.40 ± 0.00 | 25.01 ± 0.00 | 25.06 |

Timeline 语义：`T_trunk` 是 fork 点；`T_speak/T_act/T_think` 是从请求开始到对应 head 就绪的累计时间。`hom_batched` 是同步整批，T_speak=T_act=T_think=T_all（trunk 含在 forward 内，无 fork event → T_trunk=—）。

## 7. 异步/分段收益分解（预注册口径；比值 = 方法/同 ckpt serial，<1 更快）

### B=1

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_dense_het_H8 | dense_het_staged_seq | 1.04× | -0.08 | 1.18× | -0.75 | 0.98× | 0.16 | 0.97× | 0.62× | 3.06 ± 0.00 | Y |
| pilot_dense_het_H8 | dense_het_fused_batch | 1.29× | -0.60 | 1.00× | -0.01 | 0.89× | 0.88 | 0.82× | 0.58× | 3.08 ± 0.00 | Y |
| pilot_dense_het_H8 | dense_het_stream | 1.14× | -0.28 | 1.09× | -0.37 | 1.02× | -0.16 | 0.93× | 0.55× | 3.77 ± 0.00 | Y |
| pilot_moe1_het_H8 | het_staged_seq | 0.86× | 1.31 | 1.05× | -0.78 | 0.91× | 2.38 | 0.87× | 0.66× | 8.51 ± 0.00 | Y |
| pilot_moe1_het_H8 | het_fused_batch | 0.96× | 0.36 | 0.73× | 4.26 | 0.64× | 10.05 | 0.73× | 0.67× | 5.88 ± 0.00 | Y |
| pilot_moe1_het_H8 | het_stream | 0.83× | 1.54 | 0.85× | 2.33 | 0.90× | 2.70 | 1.06× | 0.55× | 11.31 ± 0.00 | Y |

阶段增量（每 seed 中位数差分，再 1-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| dense_het_serial | 1.14 | 0.95 ± 0.00 | 2.10 ± 0.00 | 3.97 ± 0.00 |
| dense_het_staged_seq | 1.20 | 0.97 ± 0.00 | 2.78 ± 0.00 | 3.06 ± 0.00 |
| dense_het_fused_batch | 1.10 | 1.59 ± 0.00 | 1.52 ± 0.00 | 3.08 ± 0.00 |
| dense_het_stream | 1.23 | 1.15 ± 0.00 | 2.18 ± 0.00 | 3.77 ± 0.00 |
| het_serial | 5.64 | 3.56 ± 0.00 | 6.83 ± 0.00 | 11.67 ± 0.00 |
| het_staged_seq | 5.18 | 2.71 ± 0.00 | 8.92 ± 0.00 | 8.51 ± 0.00 |
| het_fused_batch | 5.38 | 3.46 ± 0.00 | 2.94 ± 0.00 | 5.88 ± 0.00 |
| het_stream | 4.79 | 2.87 ± 0.00 | 6.04 ± 0.00 | 11.31 ± 0.00 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

## 8. 虚拟动作工具延迟模拟（**仅为解析模拟，非真实工具**；L∈{0,5,20} ms）

公式：`overlap_total(L)=max(T_act+L, T_think)`（动作就绪后工具与 think 重叠）vs `no_overlap_total(L)=T_act+L+T_think`（参考串行基线）；`saving=1-overlap/no_overlap`。用 §6 的 1-seed 均值 T_act/T_think 计算；不实际 sleep、不占 GPU。

### B=1

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| dense_het_serial | 0 | 4.20 | 8.17 | 8.17 | 12.37 | 33.9% |
| dense_het_serial | 5 | 4.20 | 8.17 | 9.20 | 17.37 | 47.0% |
| dense_het_serial | 20 | 4.20 | 8.17 | 24.20 | 32.37 | 25.2% |
| dense_het_staged_seq | 0 | 4.95 | 8.01 | 8.01 | 12.96 | 38.2% |
| dense_het_staged_seq | 5 | 4.95 | 8.01 | 9.95 | 17.96 | 44.6% |
| dense_het_staged_seq | 20 | 4.95 | 8.01 | 24.95 | 32.96 | 24.3% |
| dense_het_fused_batch | 0 | 4.21 | 7.30 | 7.30 | 11.51 | 36.6% |
| dense_het_fused_batch | 5 | 4.21 | 7.30 | 9.21 | 16.51 | 44.2% |
| dense_het_fused_batch | 20 | 4.21 | 7.30 | 24.21 | 31.51 | 23.2% |
| dense_het_stream | 0 | 4.57 | 8.34 | 8.34 | 12.91 | 35.4% |
| dense_het_stream | 5 | 4.57 | 8.34 | 9.57 | 17.91 | 46.6% |
| dense_het_stream | 20 | 4.57 | 8.34 | 24.57 | 32.91 | 25.3% |
| het_serial | 0 | 16.04 | 27.71 | 27.71 | 43.75 | 36.7% |
| het_serial | 5 | 16.04 | 27.71 | 27.71 | 48.75 | 43.2% |
| het_serial | 20 | 16.04 | 27.71 | 36.04 | 63.75 | 43.5% |
| het_staged_seq | 0 | 16.82 | 25.33 | 25.33 | 42.15 | 39.9% |
| het_staged_seq | 5 | 16.82 | 25.33 | 25.33 | 47.15 | 46.3% |
| het_staged_seq | 20 | 16.82 | 25.33 | 36.82 | 62.15 | 40.8% |
| het_fused_batch | 0 | 11.78 | 17.66 | 17.66 | 29.44 | 40.0% |
| het_fused_batch | 5 | 11.78 | 17.66 | 17.66 | 34.44 | 48.7% |
| het_fused_batch | 20 | 11.78 | 17.66 | 31.78 | 49.44 | 35.7% |
| het_stream | 0 | 13.70 | 25.01 | 25.01 | 38.71 | 35.4% |
| het_stream | 5 | 13.70 | 25.01 | 25.01 | 43.71 | 42.8% |
| het_stream | 20 | 13.70 | 25.01 | 33.70 | 58.71 | 42.6% |

## 9. 预注册判据判定

### pilot_dense_het_H8

| B | method | T_speak ratio | R1 ≤0.90 | T_act ratio | R2 ≤0.90 | T_all ratio | R3 ≤0.90 | wall ratio | R4 ≤0.90 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | dense_het_staged_seq | 1.04× | N | 1.18× | N | 0.98× | N | 0.97× | N |
| B1 | dense_het_fused_batch | 1.29× | N | 1.00× | N | 0.89× | Y | 0.82× | Y |
| B1 | dense_het_stream | 1.14× | N | 1.09× | N | 1.02× | N | 0.93× | N |

注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。只有 `*_stream` 的 R1–R4 与 R5 是异步证据。

- B=1 R5 stream-vs-serial: ratios={'t_speak_ms': 1.136, 't_act_ms': 1.087, 't_all_ms': 1.02, 'wall_ms_per_seq': 0.926} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）

### pilot_moe1_het_H8

| B | method | T_speak ratio | R1 ≤0.90 | T_act ratio | R2 ≤0.90 | T_all ratio | R3 ≤0.90 | wall ratio | R4 ≤0.90 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | het_staged_seq | 0.86× | Y | 1.05× | N | 0.91× | N | 0.87× | Y |
| B1 | het_fused_batch | 0.96× | N | 0.73× | Y | 0.64× | Y | 0.73× | Y |
| B1 | het_stream | 0.83× | Y | 0.85× | Y | 0.90× | N | 1.06× | N |

注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。只有 `*_stream` 的 R1–R4 与 R5 是异步证据。

- B=1 R5 stream-vs-serial: ratios={'t_speak_ms': 0.833, 't_act_ms': 0.854, 't_all_ms': 0.903, 'wall_ms_per_seq': 1.056} → **R5 GAIN**（CUDA stream concurrency gives <=0.90x on at least one metric）


## 10. 结论与边界

**pilot_dense_het_H8**

- B=1：dense_het_staged_seq: T_speak 1.04×（提前 -0.08 ms），T_act 1.18×（提前 -0.75 ms），T_all 0.98×（提前 +0.16 ms），wall 0.97×；dense_het_fused_batch: T_speak 1.29×（提前 -0.60 ms），T_act 1.00×（提前 -0.01 ms），T_all 0.89×（提前 +0.88 ms），wall 0.82×；dense_het_stream: T_speak 1.14×（提前 -0.28 ms），T_act 1.09×（提前 -0.37 ms），T_all 1.02×（提前 -0.16 ms），wall 0.93×。

**pilot_moe1_het_H8**

- B=1：het_staged_seq: T_speak 0.86×（提前 +1.31 ms），T_act 1.05×（提前 -0.78 ms），T_all 0.91×（提前 +2.38 ms），wall 0.87×；het_fused_batch: T_speak 0.96×（提前 +0.36 ms），T_act 0.73×（提前 +4.26 ms），T_all 0.64×（提前 +10.05 ms），wall 0.73×；het_stream: T_speak 0.83×（提前 +1.54 ms），T_act 0.85×（提前 +2.33 ms），T_all 0.90×（提前 +2.70 ms），wall 1.06×。

**stream 并发本身是否有增益（R5）**

- pilot_dense_het_H8 B=1：stream/serial 比值 T_speak=1.14×，T_act=1.09×，T_all=1.02×，wall_per_seq=0.93× → **无 ≤0.90× 增益**。
- pilot_moe1_het_H8 B=1：stream/serial 比值 T_speak=0.83×，T_act=0.85×，T_all=0.90×，wall_per_seq=1.06× → **有 ≤0.90× 的增益**。
- 至少一个 B/变体达到 R5；需结合幅度与时序噪声判断，不据此单独宣称普遍异步加速。

**收益归因与边界**

- **同步融合批量（`*_fused_batch`）**：收益来自把活跃 branch 合并成一个大 batch（共享 attn/MoE 对联合 token batch 只算一次），是**同步吞吐**收益，不是异步；早输出只在 stage 边界。`*_staged_seq` 是逐 branch 调度、没有融合，仅用于把“分段调度”与“批量融合”分开。
- **首输出/行动提前**：由异构深度（speak 2 层、act 4 层）与执行顺序决定；serial 本身先做 speak(2) 再做 act(4)，所以 `T_speak` 已早；`T_act` 若在 serial 中已先于 think 完成（T_act<T_think），那是串行顺序的功劳，不是异步。真正异步的增量只认 `*_stream` 相对 `*_serial` 的 event 差值。
- **总完成时间**：由最深的 think（8 层）+ trunk 决定；若 `*_fused_batch`/`*_stream` 的 T_all 没有 ≤0.90×，则不能宣称总延迟收益。总吞吐（wall ms/seq）与单请求首输出是不同口径，分开看 §5 与 §7。
- **action 可在 think 完成前发出**：由 T_act<T_think 的窗口（§7 的 `T_think−T_act`）表示；这是 head 就绪时间，不代表在真实系统中已执行了工具。§8 的 L 重叠只是解析模拟（虚拟工具，非真实）。
- 适用边界：单张 RTX 5080、进程内 batch 计时、toy 查表任务（H 跳）、小模型/小 kernel；CUDA stream 并发在本规模常被 launch 开销与 kernel 串行化吃掉。未测：多卡、真实 serving 并发、真实 LLM、持续多请求流水（F5）。B=1 的 event 单批中位数噪声较大（旧 F4 seed 间可达 2×），故同时给 wall 多请求均值。不同 seed 的 ckpt 质量不同，速度结论以同 ckpt 内比较为主、多 seeds 均值±sd 报告。
- 本实验**不涉及训练**；ckpt 由 fork-runner 提供，质量/FLOPs 由另一 agent 分析；本文件只覆盖墙钟/异步证据。

## 11. 复现与文件

- 命令：`python.exe moe_multiexit_bench.py --device cuda --rounds 2 --warmup 1 --seeds 0 --bs 1 --n_by_b 1:16 --n_test 64 --n_correct 64 --ckpt_glob moe_me_ckpt_pilot_*_H8_s0.pt --variants pilot_dense_het_H8,pilot_moe1_het_H8 --out moe_multiexit_bench_smoke.json --md moe_multiexit_bench_smoke.md --log moe_multiexit_bench_smoke.log`
- 产物：`moe_multiexit_bench.py`、`moe_multiexit_bench.json`（原始 per-round + per-seed + aggregate + verdict）、`moe_multiexit_bench.md`（本报告）、`moe_multiexit_bench.log`（运行日志）。
- JSON 结构：`meta`（config/env/snapshots/aggregate）、`runs[seed].variants[variant]` 下 `info / acc / correctness / event / wall`；`meta.aggregate` 下 `wall/event/acc/correctness/derived/tool_sim/verdict`。
- 复现注意：需独占 GPU（脚本运行前检测其它 python 进程；`--allow_shared` 可强行共享但会标记 `shared_gpu=true`）；不重新训练；若 ckpt 不在默认命名，用 `--ckpt_glob` / `--variants` 调整。

## 附录 A：逐 seed 中位数（wall ms/seq）

**B=1**

| method | seed0 |
|---|---|
| dense_het_serial | 9.9979 |
| dense_het_staged_seq | 9.7166 |
| dense_het_fused_batch | 8.1997 |
| dense_het_stream | 9.2599 |
| het_serial | 40.1078 |
| het_staged_seq | 34.8797 |
| het_fused_batch | 29.4154 |
| het_stream | 42.3730 |

## 附录 B：逐 seed 事件中位数（ms）

**B=1**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| dense_het_serial | 2.10 | 4.20 | 8.17 | 8.17 |
| dense_het_staged_seq | 2.17 | 4.95 | 8.01 | 8.01 |
| dense_het_fused_batch | 2.70 | 4.21 | 7.30 | 7.30 |
| dense_het_stream | 2.38 | 4.57 | 8.34 | 8.34 |
| het_serial | 9.20 | 16.04 | 27.71 | 27.71 |
| het_staged_seq | 7.90 | 16.82 | 25.33 | 25.33 |
| het_fused_batch | 8.84 | 11.78 | 17.66 | 17.66 |
| het_stream | 7.66 | 13.70 | 25.01 | 25.01 |

## 附录 C：native forward vs serial 分解（信息性）

| variant | native vs serial max abs Δ (worst seed) | argmax agree (min) |
|---|---|---|
| pilot_dense_het_H8 | 0.00e+00 | 1.0000 |
| pilot_moe1_het_H8 | 0.00e+00 | 1.0000 |

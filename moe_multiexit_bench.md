# MoE 多出口（宽度）+ 共享主干多出口：墙钟 / 异步收益实测

> 生成时间：2026-12-23T20:10:02+08:00 ｜ 脚本：`moe_multiexit_bench.py` ｜ 仅推理计时，**不训练、不改 ckpt**。
> 单卡 RTX 5080 / PyTorch；toy 任务（test n=3000, seed=202, act_mode=think）。本报告为**进程内单请求/同批计时**，不是 serving 系统吞吐，也不是真实 LLM/多卡结论。

## 0. 一句话结论

- **正确性门**：全部 PASS（staged_seq/fused_batch/stream/batched 对 serial，3 seeds）；最大 logit 差与 argmax 一致率见 §4。
- **moe1_het 相对同 ckpt serial（3-seed 均值比，<1 更快）**：B=1: het_staged_seq: T_speak 1.00× / T_act 1.20× / T_all 1.00× / wall 0.99× vs serial；het_fused_batch: T_speak 1.00× / T_act 0.80× / T_all 0.68× / wall 0.67× vs serial；het_stream: T_speak 1.00× / T_act 1.00× / T_all 1.00× / wall 1.00× vs serial ｜ B=32: het_staged_seq: T_speak 0.99× / T_act 1.22× / T_all 1.00× / wall 0.99× vs serial；het_fused_batch: T_speak 0.98× / T_act 0.80× / T_all 0.67× / wall 0.67× vs serial；het_stream: T_speak 0.99× / T_act 1.00× / T_all 0.99× / wall 1.01× vs serial ｜ B=128: het_staged_seq: T_speak 1.00× / T_act 1.22× / T_all 1.00× / wall 1.01× vs serial；het_fused_batch: T_speak 1.00× / T_act 0.81× / T_all 0.67× / wall 0.67× vs serial；het_stream: T_speak 0.98× / T_act 1.01× / T_all 1.01× / wall 0.99× vs serial
- **moe1_het stream 并发自身（R5，≤0.90× 任一项）**：B=1:无增益，B=32:无增益，B=128:无增益；**稳定判定：无稳定 stream 增益（不宣称异步加速）**。
- **dense_het 相对同 ckpt serial（3-seed 均值比，<1 更快）**：B=1: dense_het_staged_seq: T_speak 1.01× / T_act 1.24× / T_all 1.01× / wall 1.12× vs serial；dense_het_fused_batch: T_speak 1.26× / T_act 1.00× / T_all 0.90× / wall 0.99× vs serial；dense_het_stream: T_speak 1.02× / T_act 1.04× / T_all 1.01× / wall 1.02× vs serial ｜ B=32: dense_het_staged_seq: T_speak 1.03× / T_act 1.23× / T_all 1.00× / wall 1.05× vs serial；dense_het_fused_batch: T_speak 1.27× / T_act 0.99× / T_all 0.90× / wall 0.94× vs serial；dense_het_stream: T_speak 1.04× / T_act 1.00× / T_all 1.01× / wall 0.98× vs serial ｜ B=128: dense_het_staged_seq: T_speak 1.02× / T_act 1.27× / T_all 1.01× / wall 1.00× vs serial；dense_het_fused_batch: T_speak 1.37× / T_act 1.07× / T_all 0.93× / wall 0.92× vs serial；dense_het_stream: T_speak 1.10× / T_act 1.04× / T_all 1.03× / wall 1.01× vs serial
- **dense_het stream 并发自身（R5，≤0.90× 任一项）**：B=1:无增益，B=32:无增益，B=128:无增益；**稳定判定：无稳定 stream 增益（不宣称异步加速）**。
- **moe1_hom 同深度对照（batched/serial）**：B=1: wall 2.31× / T_all 0.43×；B=32: wall 2.22× / T_all 0.42×；B=128: wall 2.39× / T_all 0.41×。
- **moe1_het `het_serial` vs `hom_batched`（<1 = het_serial 更快）**：B=1: het_serial/hom_batched T_all 1.48× / wall 1.47×；B=32: het_serial/hom_batched T_all 1.53× / wall 1.41×；B=128: het_serial/hom_batched T_all 1.54× / wall 1.55×；`fused_batch` vs `hom_batched` 见下条。
- **dense_het `het_serial` vs `hom_batched`（<1 = het_serial 更快）**：B=1: het_serial/hom_batched T_all 0.48× / wall 0.47×；B=32: het_serial/hom_batched T_all 0.46× / wall 0.44×；B=128: het_serial/hom_batched T_all 0.45× / wall 0.45×；`fused_batch` vs `hom_batched` 见下条。
- **`het_fused_batch` vs 全深度同质对照 `hom_batched`（均值比，<1 更快）**：B=1: T_speak 0.47× / T_act 0.64× / T_all 1.00× / wall 0.98×；B=32: T_speak 0.48× / T_act 0.66× / T_all 1.02× / wall 0.95×；B=128: T_speak 0.49× / T_act 0.68× / T_all 1.04× / wall 1.03× → **仅首输出/行动提前；T_all 与总 wall 基本持平**。（对比对象应是全深度 `hom_batched`/`hom_serial`，不是已先做 speak 的 `het_serial`；B=32 的 wall 0.95× 受 `hom_batched` seed2 的 0.661 ms/seq 离群值影响，逐 seed 见附录 A。）
- **`het_staged_seq`（逐 branch stage 调度、无融合）vs `het_serial`**：B=1: T_speak 1.00× / T_act 1.20× / T_all 1.00× / wall 0.99×；B=32: T_speak 0.99× / T_act 1.22× / T_all 1.00× / wall 0.99×；B=128: T_speak 1.00× / T_act 1.22× / T_all 1.00× / wall 1.01× → 无早输出/行动提前/总吞吐收益（T_speak≈1.00×、T_act 更慢、T_all≈1.00×）；仅作为“不做融合”的对照。
- **moe1_het `het_fused_batch` 总 wall vs `hom_batched`（ms/seq，前者/后者）**：B=1: 16.99 vs 17.28 ms/seq（0.98×）；B=32: 0.55 vs 0.58 ms/seq（0.95×）；B=128: 0.14 vs 0.14 ms/seq（1.03×）；B=1 T_all 19.25 vs 19.24 ms（≈持平：异构多出口在同步融合批处理下没有超过同深度整批对照）。
- **MoE 稀疏 Python 开销（慢于 dense）**：B=1 wall `het_serial` 25.41 vs `dense_het_serial` 8.09 ms/seq（3.14×）；`het_fused_batch` 16.99 vs `dense_het_fused_batch` 7.98（2.13×）；B=32/128 方向相同（见 §5）。MoE 多出口的收益主要相对 `het_serial`，不是相对 dense。
- **虚拟工具延迟（模拟，B=1，L=5ms）**：het_serial L=5ms: overlap 28.46 vs no-overlap 48.88 ms（saving 41.8%）；het_fused_batch L=5ms: overlap 19.25 vs no-overlap 36.62 ms（saving 47.4%）；het_stream L=5ms: overlap 28.42 vs no-overlap 48.83 ms（saving 41.8%）；hom_serial L=5ms: overlap 44.72 vs no-overlap 81.42 ms（saving 45.1%）；dense_het_serial L=5ms: overlap 9.67 vs no-overlap 18.84 ms（saving 48.7%）；dense_het_fused_batch L=5ms: overlap 9.69 vs no-overlap 17.92 ms（saving 45.9%）；dense_het_stream L=5ms: overlap 9.86 vs no-overlap 19.10 ms（saving 48.4%）。

## 1. 预注册口径（跑前写入脚本 docstring；未因结果修改）

- 方法：`het_serial`（trunk→speak(2)→act(4)→think(8) 串行）、`het_staged_seq`（**逐 branch 顺序**的 stage 调度，非融合：stage0 layers 0–1×3 支→speak；stage1 layers 2–3×[act,think]→act（+think@4）；stage2 layers 4–7×[think]→think；等价 `run_stage`）、`het_fused_batch`（**同步跨 branch 融合 batch**：每 stage 把活跃 branch hidden stack 成 [nb,B,T,D]，共享 attention / 稀疏 MoE / base FFN 在联合 token batch 上只算一次，LoRA 按 branch 分组；阶段边界出 head；旧 F4 `HetBatchedRunner` 的 MoE 版）、`het_stream`（trunk 后 3 个 CUDA stream 并发，launch 顺序 speak→act→think；default 流等待 3 个 done event）。同深度对照：`hom_serial` / `hom_batched`（moe1_hom 全支 depth 8；batched 同步融合整批）。`staged_seq` 与 `fused_batch` 都是**同步**执行，不是异步；只有 `stream` 是真并发尝试。
- 时间定义（全部从**请求开始**、含 trunk 起算）：`T_speak`(TTFB)=首输出 speak 就绪；`T_act`(TTA)=行动头就绪；`T_think`(TTT)=think 头就绪；`T_think4`=think@4 中间头就绪（若有）；`T_all=max(T_speak,T_act,T_think)`；`T_trunk`=trunk 完成；`wall_ms`=host 端到端单批耗时（含 launch+sync）。
- wall 协议：每 B warmup 2 次/方法，5 轮 interleaved（奇偶轮方法顺序反转）；B=1 每轮 32 seqs、B=32 每轮 1024 seqs、B=128 每轮 2048 seqs；每轮 ms/seq，取 5 轮中位数；3 seeds 报告 mean±sd（样本 sd, ddof=1）。
- event 协议：每 B 每轮 1 个 batch；warmup 2 次/方法，5 轮 interleaved，取中位数；3 seeds mean±sd。
- 正确性门：staged_seq/fused_batch/stream/hom_batched（及 native forward）对同 checkpoint `serial` logits，前 1024 test seqs：`max|Δ| < 1e-3` 或 argmax 100% 一致；同时报告全 3000 上各方法 acc。
- 收益口径：比值 = 方法 / 同 ckpt serial（<1 更快）。预注册阈值（对每个非 serial 方法分别判定）：`T_speak`≤0.90×（首输出提前）、`T_act`≤0.90×（行动可用提前）、`T_all`≤0.90×（总完成降低）、`wall ms/seq`≤0.90×（吞吐提升）；stream 自身是否 ≤0.90× 任一项为 R5（真并发增益）。`*_fused_batch` 的收益只能归因于**同步 batch 融合**，不是异步；未达阈值一律如实写“无显著收益”。
- 虚拟工具延迟：**解析模拟**（非真实工具、无真实 sleep），用实测 `T_act`,`T_think`：`overlap=max(T_act+L, T_think)` vs `no_overlap=T_act+L+T_think`，L∈{0,5,20} ms。

## 2. 环境、GPU 独占性与运行记录

- Python: `D:\python1123\python.exe`；torch 2.9.1+cu128；CUDA 12.8；GPU: NVIDIA GeForce RTX 5080；driver 621.01；platform: Windows-11-10.0.26100-SP0
- 开始：2026-12-23T20:05:44+08:00；结束：2026-12-23T20:10:02+08:00；wall 总耗时 267.4s。
- ckpt 落盘时间：`dense_het_s0` 2026-12-23T19:36:28+08:00；`dense_het_s1` 2026-12-23T19:37:17+08:00；`dense_het_s2` 2026-12-23T19:38:05+08:00；`moe1_het_s0` 2026-12-23T19:38:13+08:00；`moe1_het_s1` 2026-12-23T19:41:09+08:00；`moe1_het_s2` 2026-12-23T19:43:39+08:00；`moe1_hom_s0` 2026-12-23T19:46:29+08:00；`moe1_hom_s1` 2026-12-23T19:49:01+08:00；`moe1_hom_s2` 2026-12-23T19:51:31+08:00
- **独占判定**：`shared_gpu=False`（定义：其它 GPU 计算/训练/bench 进程；before 快照另以显存 ≥4.2GB 或利用率 ≥50% 判忙；after/after-seed 快照在本 bench 自身约 4.3GB 显存下只认其它进程证据或显存 ≥6.2GB / 利用率 ≥85%）；`cpu_cotenancy_seen`=[]（只记录，不影响 GPU 独占判定；若存在，B=1 的 host/CPU-launch 计时可能轻微受 CPU 竞争影响）。
  - 逐次快照（GPU 原始 nvidia-smi CSV 见 JSON `meta.snapshots`）：
  - before(wait 8s) @ 2026-12-23T20:05:43+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 2175, 16303, 5, 1147, 54.09, 42.12`；gpu_competitors=none; other_python=none
  - after seed 0 @ 2026-12-23T20:07:06+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 4317, 16303, 38, 3157, 102.17, 47.23`；gpu_competitors=none; other_python=none
  - after seed 1 @ 2026-12-23T20:08:31+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 4441, 16303, 38, 3157, 101.03, 47.03`；gpu_competitors=none; other_python=none
  - after @ 2026-12-23T20:10:02+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 3102, 16303, 14, 3127, 102.59, 45.37`；gpu_competitors=none; other_python=none
  - after seed 2 @ 2026-12-23T20:10:02+08:00: GPU `0, NVIDIA GeForce RTX 5080, 621.01, 4622, 16303, 35, 3157, 100.92, 47.14`；gpu_competitors=none; other_python=none
  - ✅ 运行前、每个 seed 之后与结束时均未见其它 GPU 竞争进程（nvidia-smi 显存/利用率均处于本 bench 自身水平）；视为 GPU 独占窗口。
- 本 bench 进程 CUDA `max_memory_allocated`（MiB，按 seed）：seed0=625.0，seed1=685.1，seed2=746.2；逐 seed 的 nvidia-smi 显存/利用率见上。
- 复现命令：`python.exe moe_multiexit_bench.py --device cuda --rounds 5 --warmup 2 --seeds 0,1,2 --bs 1,32,128 --n_by_b 1:32,32:1024,128:2048 --n_test 3000 --n_correct 1024 --acc_bs 256 --variants moe1_het,moe1_hom,dense_het --wait_quiet_sec 300 --quiet_confirm 2 --quiet_poll_sec 8`

## 3. 模型 / checkpoints / 数据

| variant | ckpt | params | branch_depths | R | trunk L | LoRA r | H | methods |
|---|---|---|---|---|---|---|---|---|
| moe1_het | moe_me_ckpt_moe1_het_s0.pt | 4,317,900 | [2, 8, 4] | 8 | 4 | 16 | 7 | `het_serial`, `het_staged_seq`, `het_fused_batch`, `het_stream` |
| moe1_hom | moe_me_ckpt_moe1_hom_s0.pt | 4,563,660 | [8, 8, 8] | 8 | 4 | 16 | 7 | `hom_serial`, `hom_batched` |
| dense_het | moe_me_ckpt_dense_het_s0.pt | 1,938,588 | [2, 8, 4] | 8 | 4 | 16 | 7 | `dense_het_serial`, `dense_het_staged_seq`, `dense_het_fused_batch`, `dense_het_stream` |

- 数据：`moe_multiexit.gen_data_hops(n=3000, seed=202, hops=H, act_mode='think')`；n=3000, test seed=202, act_mode=think, H=7。计时子集：B=1 用前 32 seqs，B=32 用前 1024 seqs，B=128 用前 2048 seqs；正确性用前 1024 seqs；acc 用全部 3000。
- 参数量为 `model_params` 口径（参考信息；FLOPs/质量分析由另一 agent 负责，本文件只报告 acc 与时间）。
- H=7 由 fork-runner 的 pilot 规则冻结：dense_het H7/8 think=.9303/.9313 均略高于 [.65,.92] 上界，H9/10 更高；按 fallback（最低 think / 最大 headroom）取 H=7，详见 `moe_multiexit_prereg.md` §P。本 bench 不参与 H 选择。

## 4. 正确性与质量（3 seeds 均值±sd；全 3000 test）

| variant | method | speak | think | act | macro | max abs Δ vs serial (worst seed) | argmax agree (min) | gate (Δ<1e-3 or agree=1) | strict Δ<1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| moe1_het | het_serial | 1.0000 ± 0.0000 | 0.9352 ± 0.0032 | 0.9413 ± 0.0046 | 0.9589 ± 0.0009 | ref | — | ref | — |
| moe1_het | het_staged_seq | 1.0000 ± 0.0000 | 0.9352 ± 0.0032 | 0.9413 ± 0.0046 | 0.9589 ± 0.0009 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| moe1_het | het_fused_batch | 1.0000 ± 0.0000 | 0.9352 ± 0.0032 | 0.9413 ± 0.0046 | 0.9589 ± 0.0009 | ≤7.63e-06 | 1.0000 | PASS | PASS |
| moe1_het | het_stream | 1.0000 ± 0.0000 | 0.9352 ± 0.0032 | 0.9413 ± 0.0046 | 0.9589 ± 0.0009 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| moe1_hom | hom_serial | 1.0000 ± 0.0000 | 0.9363 ± 0.0127 | 0.9563 ± 0.0079 | 0.9642 ± 0.0068 | ref | — | ref | — |
| moe1_hom | hom_batched | 1.0000 ± 0.0000 | 0.9363 ± 0.0127 | 0.9563 ± 0.0079 | 0.9642 ± 0.0068 | ≤7.63e-06 | 1.0000 | PASS | PASS |
| dense_het | dense_het_serial | 1.0000 ± 0.0000 | 0.9253 ± 0.0111 | 0.9364 ± 0.0032 | 0.9539 ± 0.0047 | ref | — | ref | — |
| dense_het | dense_het_staged_seq | 1.0000 ± 0.0000 | 0.9253 ± 0.0111 | 0.9364 ± 0.0032 | 0.9539 ± 0.0047 | ≤0.00e+00 | 1.0000 | PASS | PASS |
| dense_het | dense_het_fused_batch | 1.0000 ± 0.0000 | 0.9253 ± 0.0111 | 0.9364 ± 0.0032 | 0.9539 ± 0.0047 | ≤6.68e-06 | 1.0000 | PASS | PASS |
| dense_het | dense_het_stream | 1.0000 ± 0.0000 | 0.9253 ± 0.0111 | 0.9364 ± 0.0032 | 0.9539 ± 0.0047 | ≤0.00e+00 | 1.0000 | PASS | PASS |

说明：`serial` 行为参考，无 Δ；`native` 行（若存在）为 `model(idx)` 与 bench 的 serial 分解对照，列在附录；gate 只约束 staged/stream/batched 对 serial。

## 5. Wall-clock（ms/seq；5 轮 interleaved 中位数，3 seeds mean±sd）

### B=1（每轮 n=32 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| het_serial | moe1_het | 25.4082 ± 0.3782 | 1.00× | 1.00× | 0.68× |
| het_staged_seq | moe1_het | 25.2599 ± 0.4838 | 1.01× | 0.99× | 0.68× |
| het_fused_batch | moe1_het | 16.9930 ± 0.2959 | 1.50× | 0.67× | 1.02× |
| het_stream | moe1_het | 25.3749 ± 0.4351 | 1.00× | 1.00× | 0.68× |
| hom_serial | moe1_hom | 39.9824 ± 1.4415 | 1.00× | 1.00× | 0.43× |
| hom_batched | moe1_hom | 17.2804 ± 0.7262 | 2.31× | 0.43× | — |
| dense_het_serial | dense_het | 8.0947 ± 0.1441 | 1.00× | 1.00× | 2.13× |
| dense_het_staged_seq | dense_het | 9.0935 ± 1.7220 | 0.89× | 1.12× | 1.90× |
| dense_het_fused_batch | dense_het | 7.9782 ± 1.2328 | 1.01× | 0.99× | 2.17× |
| dense_het_stream | dense_het | 8.2471 ± 0.1500 | 0.98× | 1.02× | 2.10× |

### B=32（每轮 n=1024 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| het_serial | moe1_het | 0.8267 ± 0.0157 | 1.00× | 1.00× | 0.71× |
| het_staged_seq | moe1_het | 0.8213 ± 0.0147 | 1.01× | 0.99× | 0.71× |
| het_fused_batch | moe1_het | 0.5540 ± 0.0092 | 1.49× | 0.67× | 1.06× |
| het_stream | moe1_het | 0.8366 ± 0.0182 | 0.99× | 1.01× | 0.70× |
| hom_serial | moe1_hom | 1.2956 ± 0.0242 | 1.00× | 1.00× | 0.45× |
| hom_batched | moe1_hom | 0.5847 ± 0.0668 | 2.22× | 0.45× | — |
| dense_het_serial | dense_het | 0.2591 ± 0.0181 | 1.00× | 1.00× | 2.26× |
| dense_het_staged_seq | dense_het | 0.2721 ± 0.0397 | 0.95× | 1.05× | 2.15× |
| dense_het_fused_batch | dense_het | 0.2435 ± 0.0359 | 1.06× | 0.94× | 2.40× |
| dense_het_stream | dense_het | 0.2536 ± 0.0039 | 1.02× | 0.98× | 2.31× |

### B=128（每轮 n=2048 seqs）

| method | variant | wall ms/seq (mean±sd) | speedup vs serial | ratio vs serial | speedup vs hom_batched |
|---|---|---|---|---|---|
| het_serial | moe1_het | 0.2136 ± 0.0142 | 1.00× | 1.00× | 0.64× |
| het_staged_seq | moe1_het | 0.2161 ± 0.0189 | 0.99× | 1.01× | 0.64× |
| het_fused_batch | moe1_het | 0.1425 ± 0.0087 | 1.50× | 0.67× | 0.97× |
| het_stream | moe1_het | 0.2124 ± 0.0118 | 1.01× | 0.99× | 0.65× |
| hom_serial | moe1_hom | 0.3297 ± 0.0180 | 1.00× | 1.00× | 0.42× |
| hom_batched | moe1_hom | 0.1377 ± 0.0076 | 2.39× | 0.42× | — |
| dense_het_serial | dense_het | 0.0615 ± 0.0038 | 1.00× | 1.00× | 2.24× |
| dense_het_staged_seq | dense_het | 0.0616 ± 0.0040 | 1.00× | 1.00× | 2.24× |
| dense_het_fused_batch | dense_het | 0.0567 ± 0.0035 | 1.08× | 0.92× | 2.43× |
| dense_het_stream | dense_het | 0.0624 ± 0.0034 | 0.99× | 1.01× | 2.21× |

注：speedup vs serial = serial 均值 / 方法均值（>1 更快）；hom_batched 为 moe1_hom 同深度同步整批。每格 ms/seq 已按该 B 每轮请求数汇总（B=1: 32、B=32: 1024、B=128: 2048）；B=1 为 32 个请求（任务允许 32/128，取 32 以控制总时长，事件计时不受影响）。

## 6. CUDA-event 时间线（ms，从请求开始/含 trunk；5 轮中位数，3 seeds mean±sd）

GPU 时间线（事件顺序；`T_*` 均为从请求开始累计的绝对时间）：

- `*_serial`：`start` → trunk → `fork` → **speak(2)** → `T_speak` → **act(4)** → `T_act` → **think(8)**（在 think 深度 4 记录 `T_think4`）→ `T_think`；`T_all=T_think`。
- `*_staged_seq`：trunk → stage0（layers0–1，依次 speak→act→think，无跨支融合）→ `T_speak`；stage1（act 层2–3 → `T_act`；think 层2–3 → `T_think4`）；stage2（think 层4–7）→ `T_think`。
- `*_fused_batch`：trunk → stage0（活跃 3 支 stack 成联合 batch，共享 attn/MoE/base FFN 一次）→ `T_speak`；stage1（2 支联合 batch）→ `T_act`≈`T_think4`（stage 边界同时返回）；stage2（think 1 支层4–7）→ `T_think`。
- `*_stream`：trunk → `fork` → 3 条 stream 分别执行 speak(2)/act(4)/think(8)（launch 顺序 speak→act→think，think 内 depth4 记录 `T_think4`）→ 各自 done event；default 流 `wait_stream` 汇合；`T_speak/T_act/T_think` 为各 done event 相对 start 的累计时间，`T_all=max`。
- `hom_batched`：trunk + 3 支 × 8 层融合成一次 batch-3 forward（同步）→ 全部 head 同时就绪；无 fork 事件 → `T_trunk=—`，`T_speak=T_act=T_think=T_all`。

### B=1（每轮 1 个 batch，batch=1）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| het_serial | 5.53 | 8.99 ± 1.88 | 15.42 ± 3.13 | 28.46 ± 5.72 | 21.88 ± 4.37 | 28.46 ± 5.72 | 28.52 |
| het_staged_seq | 5.56 | 8.96 ± 1.86 | 18.53 ± 3.84 | 28.39 ± 5.68 | 21.79 ± 4.46 | 28.39 ± 5.68 | 28.42 |
| het_fused_batch | 5.62 | 9.01 ± 1.89 | 12.37 ± 2.43 | 19.25 ± 4.00 | 12.38 ± 2.44 | 19.25 ± 4.00 | 19.29 |
| het_stream | 5.56 | 9.03 ± 1.86 | 15.41 ± 3.16 | 28.42 ± 5.74 | 21.88 ± 4.42 | 28.42 ± 5.74 | 28.47 |
| hom_serial | 5.61 | 18.75 ± 3.89 | 31.70 ± 6.31 | 44.72 ± 8.77 | 38.23 ± 7.81 | 44.72 ± 8.77 | 44.75 |
| hom_batched | — | 19.22 ± 4.01 | 19.23 ± 4.01 | 19.24 ± 4.01 | 19.24 ± 4.01 | 19.24 ± 4.01 | 19.27 |
| dense_het_serial | 1.26 | 2.44 ± 0.52 | 4.67 ± 0.90 | 9.17 ± 1.79 | 6.94 ± 1.33 | 9.17 ± 1.79 | 9.20 |
| dense_het_staged_seq | 1.25 | 2.46 ± 0.49 | 5.81 ± 1.14 | 9.24 ± 1.87 | 7.01 ± 1.35 | 9.24 ± 1.87 | 9.29 |
| dense_het_fused_batch | 1.24 | 3.07 ± 0.62 | 4.69 ± 1.03 | 8.23 ± 1.64 | 4.71 ± 1.03 | 8.23 ± 1.64 | 8.26 |
| dense_het_stream | 1.33 | 2.49 ± 0.56 | 4.86 ± 0.87 | 9.23 ± 1.84 | 7.05 ± 1.38 | 9.23 ± 1.84 | 9.28 |

### B=32（每轮 1 个 batch，batch=32）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| het_serial | 5.91 | 9.52 ± 1.86 | 16.14 ± 3.08 | 29.92 ± 5.63 | 22.96 ± 4.51 | 29.92 ± 5.63 | 29.96 |
| het_staged_seq | 5.92 | 9.45 ± 1.67 | 19.72 ± 3.57 | 29.96 ± 5.73 | 23.12 ± 4.23 | 29.96 ± 5.73 | 30.00 |
| het_fused_batch | 5.86 | 9.34 ± 1.84 | 12.92 ± 2.69 | 19.95 ± 4.11 | 12.93 ± 2.70 | 19.95 ± 4.11 | 20.01 |
| het_stream | 5.83 | 9.38 ± 1.79 | 16.21 ± 3.05 | 29.63 ± 5.60 | 22.97 ± 4.25 | 29.63 ± 5.60 | 29.72 |
| hom_serial | 5.82 | 19.47 ± 3.94 | 33.21 ± 6.51 | 47.00 ± 9.26 | 40.00 ± 7.88 | 47.00 ± 9.26 | 47.04 |
| hom_batched | — | 19.59 ± 4.04 | 19.61 ± 4.05 | 19.61 ± 4.04 | 19.62 ± 4.03 | 19.61 ± 4.04 | 19.69 |
| dense_het_serial | 1.24 | 2.35 ± 0.50 | 4.68 ± 0.88 | 9.10 ± 1.81 | 6.81 ± 1.34 | 9.10 ± 1.81 | 9.14 |
| dense_het_staged_seq | 1.24 | 2.43 ± 0.41 | 5.74 ± 1.19 | 9.08 ± 1.76 | 6.84 ± 1.40 | 9.08 ± 1.76 | 9.12 |
| dense_het_fused_batch | 1.25 | 2.99 ± 0.61 | 4.65 ± 0.94 | 8.19 ± 1.65 | 4.67 ± 0.93 | 8.19 ± 1.65 | 8.23 |
| dense_het_stream | 1.26 | 2.45 ± 0.57 | 4.67 ± 1.01 | 9.22 ± 1.92 | 6.93 ± 1.46 | 9.22 ± 1.92 | 9.26 |

### B=128（每轮 1 个 batch，batch=128）

| method | T_trunk | T_speak (TTFB) | T_act (TTA) | T_think (TTT) | T_think4 | T_all | wall (host, sync) |
|---|---|---|---|---|---|---|---|
| het_serial | 5.34 | 8.40 ± 0.26 | 14.39 ± 0.25 | 26.66 ± 0.36 | 20.64 ± 0.43 | 26.66 ± 0.36 | 26.71 |
| het_staged_seq | 5.30 | 8.37 ± 0.17 | 17.57 ± 0.35 | 26.54 ± 0.44 | 20.58 ± 0.35 | 26.54 ± 0.44 | 26.58 |
| het_fused_batch | 5.35 | 8.40 ± 0.27 | 11.73 ± 0.36 | 17.97 ± 0.49 | 11.74 ± 0.36 | 17.97 ± 0.49 | 18.01 |
| het_stream | 5.22 | 8.24 ± 0.22 | 14.59 ± 0.36 | 26.84 ± 0.45 | 20.78 ± 0.28 | 26.84 ± 0.45 | 26.89 |
| hom_serial | 5.30 | 17.27 ± 0.40 | 29.69 ± 0.56 | 41.83 ± 0.65 | 35.76 ± 0.65 | 41.83 ± 0.65 | 41.87 |
| hom_batched | — | 17.31 ± 0.25 | 17.33 ± 0.26 | 17.33 ± 0.26 | 17.34 ± 0.26 | 17.33 ± 0.26 | 17.37 |
| dense_het_serial | 1.11 | 2.06 ± 0.02 | 3.96 ± 0.19 | 7.75 ± 0.15 | 5.85 ± 0.18 | 7.75 ± 0.15 | 7.78 |
| dense_het_staged_seq | 1.10 | 2.10 ± 0.08 | 5.02 ± 0.06 | 7.84 ± 0.13 | 6.01 ± 0.10 | 7.84 ± 0.13 | 7.88 |
| dense_het_fused_batch | 1.12 | 2.83 ± 0.04 | 4.24 ± 0.11 | 7.19 ± 0.15 | 4.25 ± 0.11 | 7.19 ± 0.15 | 7.22 |
| dense_het_stream | 1.20 | 2.26 ± 0.01 | 4.11 ± 0.12 | 7.95 ± 0.09 | 5.97 ± 0.07 | 7.95 ± 0.09 | 8.00 |

Timeline 语义：`T_trunk` 是 fork 点；`T_speak/T_act/T_think` 是从请求开始到对应 head 就绪的累计时间。`hom_batched` 是同步整批，T_speak=T_act=T_think=T_all（trunk 含在 forward 内，无 fork event → T_trunk=—）。

## 7. 异步/分段收益分解（预注册口径；比值 = 方法/同 ckpt serial，<1 更快）

### B=1

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe1_het | het_staged_seq | 1.00× | 0.03 | 1.20× | -3.11 | 1.00× | 0.07 | 0.99× | 0.65× | 9.85 ± 1.83 | Y |
| moe1_het | het_fused_batch | 1.00× | -0.02 | 0.80× | 3.05 | 0.68× | 9.21 | 0.67× | 0.64× | 6.88 ± 1.58 | Y |
| moe1_het | het_stream | 1.00× | -0.04 | 1.00× | 0.01 | 1.00× | 0.04 | 1.00× | 0.54× | 13.01 ± 2.59 | Y |
| moe1_hom | hom_batched | 1.02× | -0.47 | 0.61× | 12.47 | 0.43× | 25.48 | 0.43× | 1.00× | — | N |
| dense_het | dense_het_staged_seq | 1.01× | -0.02 | 1.24× | -1.14 | 1.01× | -0.07 | 1.12× | 0.63× | 3.43 ± 0.73 | Y |
| dense_het | dense_het_fused_batch | 1.26× | -0.63 | 1.00× | -0.02 | 0.90× | 0.94 | 0.99× | 0.57× | 3.54 ± 0.62 | Y |
| dense_het | dense_het_stream | 1.02× | -0.06 | 1.04× | -0.19 | 1.01× | -0.07 | 1.02× | 0.53× | 4.37 ± 0.97 | Y |

阶段增量（每 seed 中位数差分，再 3-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| het_serial | 5.53 | 3.46 ± 0.63 | 6.43 ± 1.26 | 13.04 ± 2.59 |
| het_staged_seq | 5.56 | 3.40 ± 0.71 | 9.57 ± 2.00 | 9.85 ± 1.83 |
| het_fused_batch | 5.62 | 3.39 ± 0.79 | 3.36 ± 0.54 | 6.88 ± 1.58 |
| het_stream | 5.56 | 3.47 ± 0.65 | 6.38 ± 1.31 | 13.01 ± 2.59 |
| hom_serial | 5.61 | 13.14 ± 2.80 | 12.94 ± 2.42 | 13.02 ± 2.46 |
| dense_het_serial | 1.26 | 1.17 ± 0.26 | 2.24 ± 0.39 | 4.49 ± 0.89 |
| dense_het_staged_seq | 1.25 | 1.21 ± 0.25 | 3.36 ± 0.65 | 3.43 ± 0.73 |
| dense_het_fused_batch | 1.24 | 1.82 ± 0.40 | 1.63 ± 0.41 | 3.54 ± 0.62 |
| dense_het_stream | 1.33 | 1.17 ± 0.30 | 2.37 ± 0.32 | 4.37 ± 0.97 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

相对同质基线的原始比值（方法/基线，<1 更快）：

| method | reference | T_speak ratio | T_act ratio | T_all ratio | wall ratio |
|---|---|---|---|---|---|
| het_serial | hom_batched | 0.47× | 0.80× | 1.48× | 1.47× |
| het_serial | hom_serial | 0.48× | 0.49× | 0.64× | 0.64× |
| het_staged_seq | hom_batched | 0.47× | 0.96× | 1.48× | 1.46× |
| het_staged_seq | hom_serial | 0.48× | 0.58× | 0.63× | 0.63× |
| het_fused_batch | hom_batched | 0.47× | 0.64× | 1.00× | 0.98× |
| het_fused_batch | hom_serial | 0.48× | 0.39× | 0.43× | 0.43× |
| het_stream | hom_batched | 0.47× | 0.80× | 1.48× | 1.47× |
| het_stream | hom_serial | 0.48× | 0.49× | 0.64× | 0.63× |
| hom_serial | hom_batched | 0.98× | 1.65× | 2.32× | 2.31× |
| hom_batched | hom_serial | 1.02× | 0.61× | 0.43× | 0.43× |
| dense_het_serial | hom_batched | 0.13× | 0.24× | 0.48× | 0.47× |
| dense_het_serial | hom_serial | 0.13× | 0.15× | 0.20× | 0.20× |
| dense_het_staged_seq | hom_batched | 0.13× | 0.30× | 0.48× | 0.53× |
| dense_het_staged_seq | hom_serial | 0.13× | 0.18× | 0.21× | 0.23× |
| dense_het_fused_batch | hom_batched | 0.16× | 0.24× | 0.43× | 0.46× |
| dense_het_fused_batch | hom_serial | 0.16× | 0.15× | 0.18× | 0.20× |
| dense_het_stream | hom_batched | 0.13× | 0.25× | 0.48× | 0.48× |
| dense_het_stream | hom_serial | 0.13× | 0.15× | 0.21× | 0.21× |

### B=32

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe1_het | het_staged_seq | 0.99× | 0.07 | 1.22× | -3.58 | 1.00× | -0.04 | 0.99× | 0.66× | 10.25 ± 2.18 | Y |
| moe1_het | het_fused_batch | 0.98× | 0.17 | 0.80× | 3.22 | 0.67× | 9.97 | 0.67× | 0.65× | 7.03 ± 1.43 | Y |
| moe1_het | het_stream | 0.99× | 0.13 | 1.00× | -0.07 | 0.99× | 0.29 | 1.01× | 0.55× | 13.42 ± 2.55 | Y |
| moe1_hom | hom_batched | 1.01× | -0.12 | 0.59× | 13.60 | 0.42× | 27.39 | 0.45× | 1.00× | — | N |
| dense_het | dense_het_staged_seq | 1.03× | -0.08 | 1.23× | -1.06 | 1.00× | 0.02 | 1.05× | 0.63× | 3.34 ± 0.57 | Y |
| dense_het | dense_het_fused_batch | 1.27× | -0.64 | 0.99× | 0.03 | 0.90× | 0.91 | 0.94× | 0.57× | 3.54 ± 0.72 | Y |
| dense_het | dense_het_stream | 1.04× | -0.10 | 1.00× | 0.01 | 1.01× | -0.12 | 0.98× | 0.51× | 4.55 ± 0.92 | Y |

阶段增量（每 seed 中位数差分，再 3-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| het_serial | 5.91 | 3.61 ± 0.77 | 6.62 ± 1.24 | 13.78 ± 2.55 |
| het_staged_seq | 5.92 | 3.53 ± 0.61 | 10.27 ± 1.91 | 10.25 ± 2.18 |
| het_fused_batch | 5.86 | 3.49 ± 0.66 | 3.58 ± 0.84 | 7.03 ± 1.43 |
| het_stream | 5.83 | 3.55 ± 0.71 | 6.82 ± 1.26 | 13.42 ± 2.55 |
| hom_serial | 5.82 | 13.65 ± 2.86 | 13.74 ± 2.57 | 13.79 ± 2.75 |
| dense_het_serial | 1.24 | 1.11 ± 0.25 | 2.33 ± 0.37 | 4.42 ± 0.93 |
| dense_het_staged_seq | 1.24 | 1.19 ± 0.17 | 3.31 ± 0.79 | 3.34 ± 0.57 |
| dense_het_fused_batch | 1.25 | 1.73 ± 0.31 | 1.67 ± 0.33 | 3.54 ± 0.72 |
| dense_het_stream | 1.26 | 1.19 ± 0.30 | 2.22 ± 0.44 | 4.55 ± 0.92 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

相对同质基线的原始比值（方法/基线，<1 更快）：

| method | reference | T_speak ratio | T_act ratio | T_all ratio | wall ratio |
|---|---|---|---|---|---|
| het_serial | hom_batched | 0.49× | 0.82× | 1.53× | 1.41× |
| het_serial | hom_serial | 0.49× | 0.49× | 0.64× | 0.64× |
| het_staged_seq | hom_batched | 0.48× | 1.01× | 1.53× | 1.40× |
| het_staged_seq | hom_serial | 0.49× | 0.59× | 0.64× | 0.63× |
| het_fused_batch | hom_batched | 0.48× | 0.66× | 1.02× | 0.95× |
| het_fused_batch | hom_serial | 0.48× | 0.39× | 0.42× | 0.43× |
| het_stream | hom_batched | 0.48× | 0.83× | 1.51× | 1.43× |
| het_stream | hom_serial | 0.48× | 0.49× | 0.63× | 0.65× |
| hom_serial | hom_batched | 0.99× | 1.69× | 2.40× | 2.22× |
| hom_batched | hom_serial | 1.01× | 0.59× | 0.42× | 0.45× |
| dense_het_serial | hom_batched | 0.12× | 0.24× | 0.46× | 0.44× |
| dense_het_serial | hom_serial | 0.12× | 0.14× | 0.19× | 0.20× |
| dense_het_staged_seq | hom_batched | 0.12× | 0.29× | 0.46× | 0.47× |
| dense_het_staged_seq | hom_serial | 0.12× | 0.17× | 0.19× | 0.21× |
| dense_het_fused_batch | hom_batched | 0.15× | 0.24× | 0.42× | 0.42× |
| dense_het_fused_batch | hom_serial | 0.15× | 0.14× | 0.17× | 0.19× |
| dense_het_stream | hom_batched | 0.12× | 0.24× | 0.47× | 0.43× |
| dense_het_stream | hom_serial | 0.13× | 0.14× | 0.20× | 0.20× |

### B=128

| variant | method | T_speak ratio | ΔT_speak ms | T_act ratio | ΔT_act ms | T_all ratio | ΔT_all ms | wall ratio | T_act/T_think | action window T_think−T_act ms | T_act<T_think all seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| moe1_het | het_staged_seq | 1.00× | 0.03 | 1.22× | -3.18 | 1.00× | 0.12 | 1.01× | 0.66× | 8.97 ± 0.24 | Y |
| moe1_het | het_fused_batch | 1.00× | -0.00 | 0.81× | 2.66 | 0.67× | 8.69 | 0.67× | 0.65× | 6.25 ± 0.16 | Y |
| moe1_het | het_stream | 0.98× | 0.16 | 1.01× | -0.20 | 1.01× | -0.17 | 0.99× | 0.54× | 12.25 ± 0.22 | Y |
| moe1_hom | hom_batched | 1.00× | -0.03 | 0.58× | 12.36 | 0.41× | 24.50 | 0.42× | 1.00× | — | N |
| dense_het | dense_het_staged_seq | 1.02× | -0.04 | 1.27× | -1.06 | 1.01× | -0.10 | 1.00× | 0.64× | 2.83 ± 0.07 | Y |
| dense_het | dense_het_fused_batch | 1.37× | -0.77 | 1.07× | -0.29 | 0.93× | 0.56 | 0.92× | 0.59× | 2.95 ± 0.06 | Y |
| dense_het | dense_het_stream | 1.10× | -0.20 | 1.04× | -0.16 | 1.03× | -0.20 | 1.01× | 0.52× | 3.84 ± 0.03 | Y |

阶段增量（每 seed 中位数差分，再 3-seed 均值；ms）：

| method | T_trunk | trunk→T_speak | T_speak→T_act | T_act→T_think |
|---|---|---|---|---|
| het_serial | 5.34 | 3.06 ± 0.13 | 5.99 ± 0.08 | 12.28 ± 0.13 |
| het_staged_seq | 5.30 | 3.07 ± 0.13 | 9.20 ± 0.18 | 8.97 ± 0.24 |
| het_fused_batch | 5.35 | 3.05 ± 0.20 | 3.32 ± 0.43 | 6.25 ± 0.16 |
| het_stream | 5.22 | 3.02 ± 0.19 | 6.35 ± 0.16 | 12.25 ± 0.22 |
| hom_serial | 5.30 | 11.97 ± 0.18 | 12.42 ± 0.20 | 12.14 ± 0.47 |
| dense_het_serial | 1.11 | 0.95 ± 0.05 | 1.90 ± 0.19 | 3.79 ± 0.08 |
| dense_het_staged_seq | 1.10 | 1.00 ± 0.09 | 2.92 ± 0.14 | 2.83 ± 0.07 |
| dense_het_fused_batch | 1.12 | 1.70 ± 0.06 | 1.42 ± 0.07 | 2.95 ± 0.06 |
| dense_het_stream | 1.20 | 1.05 ± 0.14 | 1.86 ± 0.13 | 3.84 ± 0.03 |

读法：serial 的三个增量为 speak / act / think 分支各自的执行时长；`staged_seq` 为 stage0(3 支 layers0–1) / stage1(2 支 layers2–3) / stage2(1 支 layers4–7) 按 branch 顺序执行的实际用时；`fused_batch` 为同一 stage 划分下跨 branch 融合 batch 后的实际用时；stream 的增量为完成先后间隔（不表示串行工作量）。`speak→act` 对 staged/fused 同时是 act 与 think@4 可用的 stage 边界（think@4 事件在 depth 4 记录）。

相对同质基线的原始比值（方法/基线，<1 更快）：

| method | reference | T_speak ratio | T_act ratio | T_all ratio | wall ratio |
|---|---|---|---|---|---|
| het_serial | hom_batched | 0.49× | 0.83× | 1.54× | 1.55× |
| het_serial | hom_serial | 0.49× | 0.48× | 0.64× | 0.65× |
| het_staged_seq | hom_batched | 0.48× | 1.01× | 1.53× | 1.57× |
| het_staged_seq | hom_serial | 0.48× | 0.59× | 0.63× | 0.66× |
| het_fused_batch | hom_batched | 0.49× | 0.68× | 1.04× | 1.03× |
| het_fused_batch | hom_serial | 0.49× | 0.39× | 0.43× | 0.43× |
| het_stream | hom_batched | 0.48× | 0.84× | 1.55× | 1.54× |
| het_stream | hom_serial | 0.48× | 0.49× | 0.64× | 0.64× |
| hom_serial | hom_batched | 1.00× | 1.71× | 2.41× | 2.39× |
| hom_batched | hom_serial | 1.00× | 0.58× | 0.41× | 0.42× |
| dense_het_serial | hom_batched | 0.12× | 0.23× | 0.45× | 0.45× |
| dense_het_serial | hom_serial | 0.12× | 0.13× | 0.19× | 0.19× |
| dense_het_staged_seq | hom_batched | 0.12× | 0.29× | 0.45× | 0.45× |
| dense_het_staged_seq | hom_serial | 0.12× | 0.17× | 0.19× | 0.19× |
| dense_het_fused_batch | hom_batched | 0.16× | 0.24× | 0.41× | 0.41× |
| dense_het_fused_batch | hom_serial | 0.16× | 0.14× | 0.17× | 0.17× |
| dense_het_stream | hom_batched | 0.13× | 0.24× | 0.46× | 0.45× |
| dense_het_stream | hom_serial | 0.13× | 0.14× | 0.19× | 0.19× |

## 8. 虚拟动作工具延迟模拟（**仅为解析模拟，非真实工具**；L∈{0,5,20} ms）

公式：`overlap_total(L)=max(T_act+L, T_think)`（动作就绪后工具与 think 重叠）vs `no_overlap_total(L)=T_act+L+T_think`（参考串行基线）；`saving=1-overlap/no_overlap`。用 §6 的 3-seed 均值 T_act/T_think 计算；不实际 sleep、不占 GPU。

### B=1

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| het_serial | 0 | 15.42 | 28.46 | 28.46 | 43.88 | 35.1% |
| het_serial | 5 | 15.42 | 28.46 | 28.46 | 48.88 | 41.8% |
| het_serial | 20 | 15.42 | 28.46 | 35.42 | 63.88 | 44.6% |
| het_staged_seq | 0 | 18.53 | 28.39 | 28.39 | 46.92 | 39.5% |
| het_staged_seq | 5 | 18.53 | 28.39 | 28.39 | 51.92 | 45.3% |
| het_staged_seq | 20 | 18.53 | 28.39 | 38.53 | 66.92 | 42.4% |
| het_fused_batch | 0 | 12.37 | 19.25 | 19.25 | 31.62 | 39.1% |
| het_fused_batch | 5 | 12.37 | 19.25 | 19.25 | 36.62 | 47.4% |
| het_fused_batch | 20 | 12.37 | 19.25 | 32.37 | 51.62 | 37.3% |
| het_stream | 0 | 15.41 | 28.42 | 28.42 | 43.83 | 35.2% |
| het_stream | 5 | 15.41 | 28.42 | 28.42 | 48.83 | 41.8% |
| het_stream | 20 | 15.41 | 28.42 | 35.41 | 63.83 | 44.5% |
| hom_serial | 0 | 31.70 | 44.72 | 44.72 | 76.42 | 41.5% |
| hom_serial | 5 | 31.70 | 44.72 | 44.72 | 81.42 | 45.1% |
| hom_serial | 20 | 31.70 | 44.72 | 51.70 | 96.42 | 46.4% |
| hom_batched | 0 | 19.23 | 19.24 | 19.24 | 38.47 | 50.0% |
| hom_batched | 5 | 19.23 | 19.24 | 24.23 | 43.47 | 44.3% |
| hom_batched | 20 | 19.23 | 19.24 | 39.23 | 58.47 | 32.9% |
| dense_het_serial | 0 | 4.67 | 9.17 | 9.17 | 13.84 | 33.8% |
| dense_het_serial | 5 | 4.67 | 9.17 | 9.67 | 18.84 | 48.7% |
| dense_het_serial | 20 | 4.67 | 9.17 | 24.67 | 33.84 | 27.1% |
| dense_het_staged_seq | 0 | 5.81 | 9.24 | 9.24 | 15.06 | 38.6% |
| dense_het_staged_seq | 5 | 5.81 | 9.24 | 10.81 | 20.06 | 46.1% |
| dense_het_staged_seq | 20 | 5.81 | 9.24 | 25.81 | 35.06 | 26.4% |
| dense_het_fused_batch | 0 | 4.69 | 8.23 | 8.23 | 12.92 | 36.3% |
| dense_het_fused_batch | 5 | 4.69 | 8.23 | 9.69 | 17.92 | 45.9% |
| dense_het_fused_batch | 20 | 4.69 | 8.23 | 24.69 | 32.92 | 25.0% |
| dense_het_stream | 0 | 4.86 | 9.23 | 9.23 | 14.10 | 34.5% |
| dense_het_stream | 5 | 4.86 | 9.23 | 9.86 | 19.10 | 48.4% |
| dense_het_stream | 20 | 4.86 | 9.23 | 24.86 | 34.10 | 27.1% |

### B=32

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| het_serial | 0 | 16.14 | 29.92 | 29.92 | 46.07 | 35.0% |
| het_serial | 5 | 16.14 | 29.92 | 29.92 | 51.07 | 41.4% |
| het_serial | 20 | 16.14 | 29.92 | 36.14 | 66.07 | 45.3% |
| het_staged_seq | 0 | 19.72 | 29.96 | 29.96 | 49.68 | 39.7% |
| het_staged_seq | 5 | 19.72 | 29.96 | 29.96 | 54.68 | 45.2% |
| het_staged_seq | 20 | 19.72 | 29.96 | 39.72 | 69.68 | 43.0% |
| het_fused_batch | 0 | 12.92 | 19.95 | 19.95 | 32.87 | 39.3% |
| het_fused_batch | 5 | 12.92 | 19.95 | 19.95 | 37.87 | 47.3% |
| het_fused_batch | 20 | 12.92 | 19.95 | 32.92 | 52.87 | 37.7% |
| het_stream | 0 | 16.21 | 29.63 | 29.63 | 45.84 | 35.4% |
| het_stream | 5 | 16.21 | 29.63 | 29.63 | 50.84 | 41.7% |
| het_stream | 20 | 16.21 | 29.63 | 36.21 | 65.84 | 45.0% |
| hom_serial | 0 | 33.21 | 47.00 | 47.00 | 80.21 | 41.4% |
| hom_serial | 5 | 33.21 | 47.00 | 47.00 | 85.21 | 44.8% |
| hom_serial | 20 | 33.21 | 47.00 | 53.21 | 100.21 | 46.9% |
| hom_batched | 0 | 19.61 | 19.61 | 19.61 | 39.22 | 50.0% |
| hom_batched | 5 | 19.61 | 19.61 | 24.61 | 44.22 | 44.4% |
| hom_batched | 20 | 19.61 | 19.61 | 39.61 | 59.22 | 33.1% |
| dense_het_serial | 0 | 4.68 | 9.10 | 9.10 | 13.78 | 34.0% |
| dense_het_serial | 5 | 4.68 | 9.10 | 9.68 | 18.78 | 48.5% |
| dense_het_serial | 20 | 4.68 | 9.10 | 24.68 | 33.78 | 26.9% |
| dense_het_staged_seq | 0 | 5.74 | 9.08 | 9.08 | 14.82 | 38.7% |
| dense_het_staged_seq | 5 | 5.74 | 9.08 | 10.74 | 19.82 | 45.8% |
| dense_het_staged_seq | 20 | 5.74 | 9.08 | 25.74 | 34.82 | 26.1% |
| dense_het_fused_batch | 0 | 4.65 | 8.19 | 8.19 | 12.84 | 36.2% |
| dense_het_fused_batch | 5 | 4.65 | 8.19 | 9.65 | 17.84 | 45.9% |
| dense_het_fused_batch | 20 | 4.65 | 8.19 | 24.65 | 32.84 | 24.9% |
| dense_het_stream | 0 | 4.67 | 9.22 | 9.22 | 13.89 | 33.6% |
| dense_het_stream | 5 | 4.67 | 9.22 | 9.67 | 18.89 | 48.8% |
| dense_het_stream | 20 | 4.67 | 9.22 | 24.67 | 33.89 | 27.2% |

### B=128

| method | L ms | T_act | T_think | overlap total | no-overlap total | saving |
|---|---|---|---|---|---|---|
| het_serial | 0 | 14.39 | 26.66 | 26.66 | 41.05 | 35.0% |
| het_serial | 5 | 14.39 | 26.66 | 26.66 | 46.05 | 42.1% |
| het_serial | 20 | 14.39 | 26.66 | 34.39 | 61.05 | 43.7% |
| het_staged_seq | 0 | 17.57 | 26.54 | 26.54 | 44.11 | 39.8% |
| het_staged_seq | 5 | 17.57 | 26.54 | 26.54 | 49.11 | 46.0% |
| het_staged_seq | 20 | 17.57 | 26.54 | 37.57 | 64.11 | 41.4% |
| het_fused_batch | 0 | 11.73 | 17.97 | 17.97 | 29.70 | 39.5% |
| het_fused_batch | 5 | 11.73 | 17.97 | 17.97 | 34.70 | 48.2% |
| het_fused_batch | 20 | 11.73 | 17.97 | 31.73 | 49.70 | 36.2% |
| het_stream | 0 | 14.59 | 26.84 | 26.84 | 41.43 | 35.2% |
| het_stream | 5 | 14.59 | 26.84 | 26.84 | 46.43 | 42.2% |
| het_stream | 20 | 14.59 | 26.84 | 34.59 | 61.43 | 43.7% |
| hom_serial | 0 | 29.69 | 41.83 | 41.83 | 71.52 | 41.5% |
| hom_serial | 5 | 29.69 | 41.83 | 41.83 | 76.52 | 45.3% |
| hom_serial | 20 | 29.69 | 41.83 | 49.69 | 91.52 | 45.7% |
| hom_batched | 0 | 17.33 | 17.33 | 17.33 | 34.66 | 50.0% |
| hom_batched | 5 | 17.33 | 17.33 | 22.33 | 39.66 | 43.7% |
| hom_batched | 20 | 17.33 | 17.33 | 37.33 | 54.66 | 31.7% |
| dense_het_serial | 0 | 3.96 | 7.75 | 7.75 | 11.71 | 33.8% |
| dense_het_serial | 5 | 3.96 | 7.75 | 8.96 | 16.71 | 46.4% |
| dense_het_serial | 20 | 3.96 | 7.75 | 23.96 | 31.71 | 24.4% |
| dense_het_staged_seq | 0 | 5.02 | 7.84 | 7.84 | 12.86 | 39.0% |
| dense_het_staged_seq | 5 | 5.02 | 7.84 | 10.02 | 17.86 | 43.9% |
| dense_het_staged_seq | 20 | 5.02 | 7.84 | 25.02 | 32.86 | 23.9% |
| dense_het_fused_batch | 0 | 4.24 | 7.19 | 7.19 | 11.43 | 37.1% |
| dense_het_fused_batch | 5 | 4.24 | 7.19 | 9.24 | 16.43 | 43.8% |
| dense_het_fused_batch | 20 | 4.24 | 7.19 | 24.24 | 31.43 | 22.9% |
| dense_het_stream | 0 | 4.11 | 7.95 | 7.95 | 12.06 | 34.1% |
| dense_het_stream | 5 | 4.11 | 7.95 | 9.11 | 17.06 | 46.6% |
| dense_het_stream | 20 | 4.11 | 7.95 | 24.11 | 32.06 | 24.8% |

## 9. 预注册判据判定

### moe1_het

| B | method | T_speak ratio | R1 ≤0.90 | T_act ratio | R2 ≤0.90 | T_all ratio | R3 ≤0.90 | wall ratio | R4 ≤0.90 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | het_staged_seq | 1.00× | N | 1.20× | N | 1.00× | N | 0.99× | N |
| B1 | het_fused_batch | 1.00× | N | 0.80× | Y | 0.68× | Y | 0.67× | Y |
| B1 | het_stream | 1.00× | N | 1.00× | N | 1.00× | N | 1.00× | N |
| B32 | het_staged_seq | 0.99× | N | 1.22× | N | 1.00× | N | 0.99× | N |
| B32 | het_fused_batch | 0.98× | N | 0.80× | Y | 0.67× | Y | 0.67× | Y |
| B32 | het_stream | 0.99× | N | 1.00× | N | 0.99× | N | 1.01× | N |
| B128 | het_staged_seq | 1.00× | N | 1.22× | N | 1.00× | N | 1.01× | N |
| B128 | het_fused_batch | 1.00× | N | 0.81× | Y | 0.67× | Y | 0.67× | Y |
| B128 | het_stream | 0.98× | N | 1.01× | N | 1.01× | N | 0.99× | N |

注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。只有 `*_stream` 的 R1–R4 与 R5 是异步证据。

- B=1 R5 stream-vs-serial: ratios={'t_speak_ms': 1.005, 't_act_ms': 0.999, 't_all_ms': 0.999, 'wall_ms_per_seq': 0.999} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=32 R5 stream-vs-serial: ratios={'t_speak_ms': 0.986, 't_act_ms': 1.004, 't_all_ms': 0.99, 'wall_ms_per_seq': 1.012} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=128 R5 stream-vs-serial: ratios={'t_speak_ms': 0.981, 't_act_ms': 1.014, 't_all_ms': 1.006, 'wall_ms_per_seq': 0.995} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）

### moe1_hom（同深度对照）

| B | T_all ratio batched/serial | T_all speedup | wall ratio | wall speedup |
|---|---|---|---|---|
| B1 | 0.43× | 2.32× | 0.43× | 2.31× |
| B32 | 0.42× | 2.40× | 0.45× | 2.22× |
| B128 | 0.41× | 2.41× | 0.42× | 2.39× |

### dense_het

| B | method | T_speak ratio | R1 ≤0.90 | T_act ratio | R2 ≤0.90 | T_all ratio | R3 ≤0.90 | wall ratio | R4 ≤0.90 |
|---|---|---|---|---|---|---|---|---|---|
| B1 | dense_het_staged_seq | 1.01× | N | 1.24× | N | 1.01× | N | 1.12× | N |
| B1 | dense_het_fused_batch | 1.26× | N | 1.00× | N | 0.90× | Y | 0.99× | N |
| B1 | dense_het_stream | 1.02× | N | 1.04× | N | 1.01× | N | 1.02× | N |
| B32 | dense_het_staged_seq | 1.03× | N | 1.23× | N | 1.00× | N | 1.05× | N |
| B32 | dense_het_fused_batch | 1.27× | N | 0.99× | N | 0.90× | N | 0.94× | N |
| B32 | dense_het_stream | 1.04× | N | 1.00× | N | 1.01× | N | 0.98× | N |
| B128 | dense_het_staged_seq | 1.02× | N | 1.27× | N | 1.01× | N | 1.00× | N |
| B128 | dense_het_fused_batch | 1.37× | N | 1.07× | N | 0.93× | N | 0.92× | N |
| B128 | dense_het_stream | 1.10× | N | 1.04× | N | 1.03× | N | 1.01× | N |

注意：`*_staged_seq`、`*_fused_batch` 是同步执行；R1–R4 对它们只说明“早出/批量”收益，不说明异步。只有 `*_stream` 的 R1–R4 与 R5 是异步证据。

- B=1 R5 stream-vs-serial: ratios={'t_speak_ms': 1.024, 't_act_ms': 1.04, 't_all_ms': 1.007, 'wall_ms_per_seq': 1.019} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=32 R5 stream-vs-serial: ratios={'t_speak_ms': 1.041, 't_act_ms': 0.998, 't_all_ms': 1.013, 'wall_ms_per_seq': 0.979} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）
- B=128 R5 stream-vs-serial: ratios={'t_speak_ms': 1.095, 't_act_ms': 1.039, 't_all_ms': 1.026, 'wall_ms_per_seq': 1.015} → **R5 no gain**（no <=0.90x metric: CUDA-stream concurrency itself gave no measurable gain）


## 10. 结论与边界

**moe1_het**

- B=1：het_staged_seq: T_speak 1.00×（提前 +0.03 ms），T_act 1.20×（提前 -3.11 ms），T_all 1.00×（提前 +0.07 ms），wall 0.99×；het_fused_batch: T_speak 1.00×（提前 -0.02 ms），T_act 0.80×（提前 +3.05 ms），T_all 0.68×（提前 +9.21 ms），wall 0.67×；het_stream: T_speak 1.00×（提前 -0.04 ms），T_act 1.00×（提前 +0.01 ms），T_all 1.00×（提前 +0.04 ms），wall 1.00×。
- B=32：het_staged_seq: T_speak 0.99×（提前 +0.07 ms），T_act 1.22×（提前 -3.58 ms），T_all 1.00×（提前 -0.04 ms），wall 0.99×；het_fused_batch: T_speak 0.98×（提前 +0.17 ms），T_act 0.80×（提前 +3.22 ms），T_all 0.67×（提前 +9.97 ms），wall 0.67×；het_stream: T_speak 0.99×（提前 +0.13 ms），T_act 1.00×（提前 -0.07 ms），T_all 0.99×（提前 +0.29 ms），wall 1.01×。
- B=128：het_staged_seq: T_speak 1.00×（提前 +0.03 ms），T_act 1.22×（提前 -3.18 ms），T_all 1.00×（提前 +0.12 ms），wall 1.01×；het_fused_batch: T_speak 1.00×（提前 -0.00 ms），T_act 0.81×（提前 +2.66 ms），T_all 0.67×（提前 +8.69 ms），wall 0.67×；het_stream: T_speak 0.98×（提前 +0.16 ms），T_act 1.01×（提前 -0.20 ms），T_all 1.01×（提前 -0.17 ms），wall 0.99×。

**dense_het**

- B=1：dense_het_staged_seq: T_speak 1.01×（提前 -0.02 ms），T_act 1.24×（提前 -1.14 ms），T_all 1.01×（提前 -0.07 ms），wall 1.12×；dense_het_fused_batch: T_speak 1.26×（提前 -0.63 ms），T_act 1.00×（提前 -0.02 ms），T_all 0.90×（提前 +0.94 ms），wall 0.99×；dense_het_stream: T_speak 1.02×（提前 -0.06 ms），T_act 1.04×（提前 -0.19 ms），T_all 1.01×（提前 -0.07 ms），wall 1.02×。
- B=32：dense_het_staged_seq: T_speak 1.03×（提前 -0.08 ms），T_act 1.23×（提前 -1.06 ms），T_all 1.00×（提前 +0.02 ms），wall 1.05×；dense_het_fused_batch: T_speak 1.27×（提前 -0.64 ms），T_act 0.99×（提前 +0.03 ms），T_all 0.90×（提前 +0.91 ms），wall 0.94×；dense_het_stream: T_speak 1.04×（提前 -0.10 ms），T_act 1.00×（提前 +0.01 ms），T_all 1.01×（提前 -0.12 ms），wall 0.98×。
- B=128：dense_het_staged_seq: T_speak 1.02×（提前 -0.04 ms），T_act 1.27×（提前 -1.06 ms），T_all 1.01×（提前 -0.10 ms），wall 1.00×；dense_het_fused_batch: T_speak 1.37×（提前 -0.77 ms），T_act 1.07×（提前 -0.29 ms），T_all 0.93×（提前 +0.56 ms），wall 0.92×；dense_het_stream: T_speak 1.10×（提前 -0.20 ms），T_act 1.04×（提前 -0.16 ms），T_all 1.03×（提前 -0.20 ms），wall 1.01×。

**stream 并发本身是否有增益（R5）**

- moe1_het B=1：stream/serial 比值 T_speak=1.00×，T_act=1.00×，T_all=1.00×，wall_per_seq=1.00× → **无 ≤0.90× 增益**。
- moe1_het B=32：stream/serial 比值 T_speak=0.99×，T_act=1.00×，T_all=0.99×，wall_per_seq=1.01× → **无 ≤0.90× 增益**。
- moe1_het B=128：stream/serial 比值 T_speak=0.98×，T_act=1.01×，T_all=1.01×，wall_per_seq=0.99× → **无 ≤0.90× 增益**。
- dense_het B=1：stream/serial 比值 T_speak=1.02×，T_act=1.04×，T_all=1.01×，wall_per_seq=1.02× → **无 ≤0.90× 增益**。
- dense_het B=32：stream/serial 比值 T_speak=1.04×，T_act=1.00×，T_all=1.01×，wall_per_seq=0.98× → **无 ≤0.90× 增益**。
- dense_het B=128：stream/serial 比值 T_speak=1.10×，T_act=1.04×，T_all=1.03×，wall_per_seq=1.01× → **无 ≤0.90× 增益**。
- **稳定判定：真 stream 并发无稳定收益**：没有任何 variant 满足“≥2 个 B 任一项 ≤0.90× 或 T_all/wall ≤0.90×”。
  - 本次干净运行中，moe1_het 与 dense_het 在 B=1/32/128 的 stream/serial `T_speak`、`T_act`、`T_all`、`wall` **全部 >0.90×**（见上）；因此 **不宣称异步加速**；任何总吞吐收益均来自同步 `fused_batch` 或深度异构/执行顺序。
  - 备注：一次早期运行的 B=1 moe1_het `T_speak` 0.85× 为孤立事件噪声（B=32/128 不复现，T_act/T_all/wall 均未达标）；本次干净重跑（本报告）未复现，进一步说明该值不是稳定 stream 增益。

**收益归因与边界**

- **het_fused_batch 的收益结构**（vs serial，3-seed 均值）：B=1: T_speak 1.00× / T_act 0.80× / T_all 0.68× / wall 0.67×；B=32: T_speak 0.98× / T_act 0.80× / T_all 0.67× / wall 0.67×；B=128: T_speak 1.00× / T_act 0.81× / T_all 0.67× / wall 0.67×（同步融合，非异步）。
- **dense_het_fused_batch 的收益结构**（vs serial，3-seed 均值）：B=1: T_speak 1.26× / T_act 1.00× / T_all 0.90× / wall 0.99×；B=32: T_speak 1.27× / T_act 0.99× / T_all 0.90× / wall 0.94×；B=128: T_speak 1.37× / T_act 1.07× / T_all 0.93× / wall 0.92×（同步融合，非异步）。
- **同步融合批量（`*_fused_batch`）**：收益来自把活跃 branch 合并成一个大 batch（共享 attn/MoE 对联合 token batch 只算一次），是**同步吞吐**收益，不是异步；早输出只在 stage 边界。`*_staged_seq` 是逐 branch 调度、没有融合，仅用于把“分段调度”与“批量融合”分开。
- **正确对比对象 = 全深度同质对照 `hom_batched`/`hom_serial`**（`het_fused_batch` vs `hom_batched`，均值比）：B=1: T_speak 0.47× / T_act 0.64× / T_all 1.00× / wall 0.98×；B=32: T_speak 0.48× / T_act 0.66× / T_all 1.02× / wall 0.95×；B=128: T_speak 0.49× / T_act 0.68× / T_all 1.04× / wall 1.03× → **仅首输出/行动提前，T_all 与总吞吐基本持平**。相对 `het_serial` 的 `T_speak`≈1.00×，是因为 serial 本身就按 speak→act→think（首个输出已经早）；所以“早输出/行动提前”的收益应表述为相对全深度同质对照，而不是相对 serial。
- **首输出/行动提前**：由异构深度（speak 2 层、act 4 层）与执行顺序决定；`het_serial` 先做 speak(2) 再做 act(4)，所以 `T_speak` 已早、`T_act` 已先于 think；真正异步的增量只认 `*_stream` 相对 `*_serial` 的 event 差值（本次全无）。`het_fused_batch` 相对 `het_serial` 主要提前 `T_act`（0.80–0.81×）与 `T_all`（0.67–0.68×），`T_speak`≈1.00×；`het_staged_seq` 无早输出/总吞吐收益（T_speak≈1.00×、T_act≈1.20×、T_all≈1.00×）。
- **总完成时间**：由最深的 think（8 层）+ trunk 决定；`het_fused_batch` 相对 serial 的 `T_all` 0.67–0.68×、wall 0.67–0.68×（同步融合）。总吞吐（wall ms/seq）与单请求首输出是不同口径，分开看 §5 与 §7。
- **MoE 稀疏 Python 开销**：naive 稀疏 top-1 MoE 的 fused 墙钟比同宽 dense_het fused 慢约 2.1–2.5×（B=1 2.13×；serial 约 3.1–3.5×）；即使 FLOPs/active FFN 宽度相近（FLOPs 由另一报告给出），**墙钟上并不省**——这是 Python 逐专家 index_select 开销 + 更多参数，不是 FLOPs 结论。
- **action 可在 think 完成前发出**：由 T_act<T_think 的窗口（§7 的 `T_think−T_act`）表示；这是 head 就绪时间，不代表在真实系统中已执行了工具。§8 的 L 重叠只是解析模拟（虚拟工具，非真实）。
- 适用边界：单张 RTX 5080、进程内 batch 计时、toy 查表任务（H 跳）、小模型/小 kernel；CUDA stream 并发在本规模常被 launch 开销与 kernel 串行化吃掉。未测：多卡、真实 serving 并发、真实 LLM、持续多请求流水（F5）。B=1 的 event 单批中位数噪声较大（旧 F4 seed 间可达 2×），故同时给 wall 多请求均值。不同 seed 的 ckpt 质量不同，速度结论以同 ckpt 内比较为主、多 seeds 均值±sd 报告。
- 本实验**不涉及训练**；ckpt 由 fork-runner 提供，质量/FLOPs 由另一 agent 分析；本文件只覆盖墙钟/异步证据。

## 11. 复现与文件

- 命令：`python.exe moe_multiexit_bench.py --device cuda --rounds 5 --warmup 2 --seeds 0,1,2 --bs 1,32,128 --n_by_b 1:32,32:1024,128:2048 --n_test 3000 --n_correct 1024 --acc_bs 256 --variants moe1_het,moe1_hom,dense_het --wait_quiet_sec 300 --quiet_confirm 2 --quiet_poll_sec 8`
- 产物：`moe_multiexit_bench.py`、`moe_multiexit_bench.json`（原始 per-round + per-seed + aggregate + verdict）、`moe_multiexit_bench.md`（本报告）、`moe_multiexit_bench.log`（运行日志）。
- JSON 结构：`meta`（config/env/snapshots/aggregate）、`runs[seed].variants[variant]` 下 `info / acc / correctness / event / wall`；`meta.aggregate` 下 `wall/event/acc/correctness/derived/tool_sim/verdict`。
- 复现注意：需独占 GPU（脚本运行前检测其它 python 进程；`--allow_shared` 可强行共享但会标记 `shared_gpu=true`）；不重新训练；若 ckpt 不在默认命名，用 `--ckpt_glob` / `--variants` 调整。

## 附录 A：逐 seed 中位数（wall ms/seq）

**B=1**

| method | seed0 | seed1 | seed2 |
|---|---|---|---|
| het_serial | 25.5008 | 25.7316 | 24.9924 |
| het_staged_seq | 24.9001 | 25.8100 | 25.0697 |
| het_fused_batch | 16.8176 | 17.3346 | 16.8268 |
| het_stream | 24.9817 | 25.8423 | 25.3007 |
| hom_serial | 39.0733 | 41.6445 | 39.2294 |
| hom_batched | 16.7683 | 18.1115 | 16.9614 |
| dense_het_serial | 8.0011 | 8.2607 | 8.0224 |
| dense_het_staged_seq | 8.0002 | 8.2019 | 11.0785 |
| dense_het_fused_batch | 7.1048 | 7.4415 | 9.3883 |
| dense_het_stream | 8.0819 | 8.2846 | 8.3748 |

**B=32**

| method | seed0 | seed1 | seed2 |
|---|---|---|---|
| het_serial | 0.8086 | 0.8365 | 0.8350 |
| het_staged_seq | 0.8059 | 0.8351 | 0.8229 |
| het_fused_batch | 0.5436 | 0.5609 | 0.5574 |
| het_stream | 0.8162 | 0.8429 | 0.8508 |
| hom_serial | 1.2696 | 1.3175 | 1.2997 |
| hom_batched | 0.5370 | 0.5561 | 0.6611 |
| dense_het_serial | 0.2450 | 0.2528 | 0.2794 |
| dense_het_staged_seq | 0.2447 | 0.2540 | 0.3177 |
| dense_het_fused_batch | 0.2188 | 0.2270 | 0.2847 |
| dense_het_stream | 0.2491 | 0.2553 | 0.2563 |

**B=128**

| method | seed0 | seed1 | seed2 |
|---|---|---|---|
| het_serial | 0.2018 | 0.2095 | 0.2294 |
| het_staged_seq | 0.2012 | 0.2097 | 0.2373 |
| het_fused_batch | 0.1351 | 0.1403 | 0.1520 |
| het_stream | 0.2038 | 0.2076 | 0.2259 |
| hom_serial | 0.3161 | 0.3230 | 0.3501 |
| hom_batched | 0.1320 | 0.1348 | 0.1464 |
| dense_het_serial | 0.0586 | 0.0601 | 0.0657 |
| dense_het_staged_seq | 0.0585 | 0.0602 | 0.0661 |
| dense_het_fused_batch | 0.0538 | 0.0558 | 0.0606 |
| dense_het_stream | 0.0597 | 0.0612 | 0.0662 |

## 附录 B：逐 seed 事件中位数（ms）

**B=1**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| het_serial | 7.58 / 8.26 / 11.13 | 13.27 / 13.97 / 19.02 | 24.79 / 25.54 / 35.05 | 24.79 / 25.54 / 35.05 |
| het_staged_seq | 7.91 / 7.87 / 11.11 | 16.02 / 16.62 / 22.96 | 24.68 / 25.56 / 34.92 | 24.68 / 25.56 / 34.92 |
| het_fused_batch | 7.87 / 7.96 / 11.19 | 10.93 / 11.01 / 15.17 | 16.72 / 17.18 / 23.86 | 16.72 / 17.18 / 23.86 |
| het_stream | 7.75 / 8.18 / 11.16 | 13.32 / 13.86 / 19.05 | 24.76 / 25.46 / 35.04 | 24.76 / 25.46 / 35.04 |
| hom_serial | 16.26 / 16.76 / 23.23 | 27.82 / 28.29 / 38.97 | 39.36 / 39.96 / 54.84 | 39.36 / 39.96 / 54.84 |
| hom_batched | 16.60 / 17.23 / 23.83 | 16.61 / 17.24 / 23.84 | 16.61 / 17.25 / 23.85 | 16.61 / 17.25 / 23.85 |
| dense_het_serial | 2.07 / 2.21 / 3.03 | 4.07 / 4.24 / 5.71 | 7.95 / 8.32 / 11.22 | 7.95 / 8.32 / 11.22 |
| dense_het_staged_seq | 2.26 / 2.10 / 3.02 | 5.20 / 5.12 / 7.13 | 8.21 / 8.11 / 11.40 | 8.21 / 8.11 / 11.40 |
| dense_het_fused_batch | 2.57 / 2.86 / 3.76 | 3.95 / 4.26 / 5.87 | 7.14 / 7.42 / 10.11 | 7.14 / 7.42 / 10.11 |
| dense_het_stream | 2.20 / 2.15 / 3.14 | 4.29 / 4.44 / 5.86 | 8.08 / 8.27 / 11.35 | 8.08 / 8.27 / 11.35 |

**B=32**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| het_serial | 8.26 / 8.64 / 11.65 | 14.31 / 14.41 / 19.70 | 26.52 / 26.83 / 36.42 | 26.52 / 26.83 / 36.42 |
| het_staged_seq | 8.62 / 8.36 / 11.37 | 17.59 / 17.73 / 23.83 | 26.24 / 27.09 / 36.57 | 26.24 / 27.09 / 36.57 |
| het_fused_batch | 8.11 / 8.46 / 11.46 | 11.12 / 11.63 / 16.01 | 17.36 / 17.81 / 24.68 | 17.36 / 17.81 / 24.68 |
| het_stream | 8.20 / 8.50 / 11.45 | 14.27 / 14.63 / 19.73 | 25.95 / 26.86 / 36.08 | 25.95 / 26.86 / 36.08 |
| hom_serial | 16.89 / 17.51 / 24.00 | 28.90 / 30.04 / 40.69 | 40.93 / 42.42 / 57.66 | 40.93 / 42.42 / 57.66 |
| hom_batched | 17.26 / 17.26 / 24.25 | 17.27 / 17.27 / 24.28 | 17.28 / 17.28 / 24.28 | 17.28 / 17.28 / 24.28 |
| dense_het_serial | 2.04 / 2.08 / 2.93 | 4.15 / 4.20 / 5.69 | 8.12 / 7.99 / 11.19 | 8.12 / 7.99 / 11.19 |
| dense_het_staged_seq | 2.18 / 2.21 / 2.90 | 4.93 / 5.19 / 7.11 | 7.97 / 8.17 / 11.10 | 7.97 / 8.17 / 11.10 |
| dense_het_fused_batch | 2.58 / 2.69 / 3.69 | 3.98 / 4.25 / 5.72 | 7.11 / 7.37 / 10.09 | 7.11 / 7.37 / 10.09 |
| dense_het_stream | 2.08 / 2.15 / 3.11 | 4.01 / 4.17 / 5.83 | 8.12 / 8.10 / 11.43 | 8.12 / 8.10 / 11.43 |

**B=128**

| method | T_speak per seed | T_act per seed | T_think per seed | T_all per seed |
|---|---|---|---|---|
| het_serial | 8.16 / 8.68 / 8.35 | 14.11 / 14.61 / 14.44 | 26.31 / 27.04 / 26.64 | 26.31 / 27.04 / 26.64 |
| het_staged_seq | 8.18 / 8.52 / 8.42 | 17.17 / 17.79 / 17.74 | 26.14 / 27.01 / 26.48 | 26.14 / 27.01 / 26.48 |
| het_fused_batch | 8.24 / 8.71 / 8.26 | 11.37 / 11.73 / 12.08 | 17.43 / 18.10 / 18.39 | 17.43 / 18.10 / 18.39 |
| het_stream | 8.03 / 8.47 / 8.22 | 14.20 / 14.91 / 14.66 | 26.33 / 27.02 / 27.16 | 26.33 / 27.02 / 27.16 |
| hom_serial | 16.82 / 17.54 / 17.46 | 29.05 / 29.94 / 30.08 | 41.23 / 42.53 / 41.75 | 41.23 / 42.53 / 41.75 |
| hom_batched | 17.03 / 17.53 / 17.36 | 17.04 / 17.54 / 17.40 | 17.05 / 17.54 / 17.40 | 17.05 / 17.54 / 17.40 |
| dense_het_serial | 2.04 / 2.07 / 2.07 | 3.82 / 3.87 / 4.18 | 7.60 / 7.75 / 7.90 | 7.60 / 7.75 / 7.90 |
| dense_het_staged_seq | 2.14 / 2.15 / 2.01 | 4.99 / 4.98 / 5.09 | 7.76 / 7.78 / 8.00 | 7.76 / 7.78 / 8.00 |
| dense_het_fused_batch | 2.78 / 2.87 / 2.82 | 4.18 / 4.36 / 4.18 | 7.14 / 7.36 / 7.06 | 7.14 / 7.36 / 7.06 |
| dense_het_stream | 2.26 / 2.25 / 2.26 | 4.08 / 4.25 / 4.01 | 7.93 / 8.04 / 7.87 | 7.93 / 8.04 / 7.87 |

## 附录 C：native forward vs serial 分解（信息性）

| variant | native vs serial max abs Δ (worst seed) | argmax agree (min) |
|---|---|---|
| moe1_het | 0.00e+00 | 1.0000 |
| moe1_hom | 0.00e+00 | 1.0000 |
| dense_het | 0.00e+00 | 1.0000 |

## 附录 D：扩展 variants（探索性；单独运行，协议见下，不并入主表）

- 运行 2026-12-23T20:13:58+08:00 → 2026-12-23T20:14:36+08:00；seeds=[0]（n=1）；rounds=3；warmup=2；n_by_b={'1': 32, '32': 512, '128': 1024}；shared_gpu=False；产物 `moe_multiexit_bench_extra.json/.md/.log`。
- 这些 variants（moe2_het、densewide_het、dense_hom）在核心 3 个 variant 全协议跑完后，用剩余时间单独测；**n_B/rounds 可能与主表不同**（见上），仅作方向性对照；正确性门与主表相同（对 serial logits）。

- 正确性：moe2_het_staged_seq: maxΔ≤0.00e+00, agree≥1.000, PASS；moe2_het_fused_batch: maxΔ≤5.72e-06, agree≥1.000, PASS；moe2_het_stream: maxΔ≤0.00e+00, agree≥1.000, PASS；densewide_het_staged_seq: maxΔ≤0.00e+00, agree≥1.000, PASS；densewide_het_fused_batch: maxΔ≤5.72e-06, agree≥1.000, PASS；densewide_het_stream: maxΔ≤0.00e+00, agree≥1.000, PASS；dense_hom_batched: maxΔ≤5.72e-06, agree≥1.000, PASS。

### 扩展 variants — B=1（每轮 n=32 seqs）

| variant | method | wall ms/seq (mean±sd) | T_speak ratio | T_act ratio | T_all ratio | wall ratio | T_speak ms | T_act ms | T_all ms |
|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_staged_seq | 32.4240 ± 0.0000 | 0.98× | 1.23× | 1.00× | 1.06× | 8.80 | 18.64 | 28.13 |
| moe2_het | moe2_het_fused_batch | 20.4326 ± 0.0000 | 0.98× | 0.83× | 0.68× | 0.67× | 8.86 | 12.50 | 19.07 |
| moe2_het | moe2_het_stream | 31.6079 ± 0.0000 | 0.94× | 0.97× | 0.99× | 1.03× | 8.44 | 14.71 | 27.77 |
| densewide_het | densewide_het_staged_seq | 8.7124 ± 0.0000 | 1.13× | 1.16× | 1.02× | 0.96× | 2.51 | 5.34 | 8.71 |
| densewide_het | densewide_het_fused_batch | 7.9231 ± 0.0000 | 1.79× | 1.30× | 1.16× | 0.88× | 3.99 | 6.03 | 9.86 |
| densewide_het | densewide_het_stream | 10.9087 ± 0.0000 | 0.96× | 1.00× | 1.03× | 1.21× | 2.14 | 4.65 | 8.74 |
| dense_hom | dense_hom_batched | 7.2464 ± 0.0000 | 1.30× | 0.75× | 0.52× | 0.45× | 7.39 | 7.40 | 7.41 |

### 扩展 variants — B=32（每轮 n=512 seqs）

| variant | method | wall ms/seq (mean±sd) | T_speak ratio | T_act ratio | T_all ratio | wall ratio | T_speak ms | T_act ms | T_all ms |
|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_staged_seq | 0.9506 ± 0.0000 | 0.98× | 1.18× | 0.97× | 0.89× | 8.77 | 18.46 | 28.55 |
| moe2_het | moe2_het_fused_batch | 0.6343 ± 0.0000 | 0.97× | 0.77× | 0.63× | 0.59× | 8.68 | 12.02 | 18.43 |
| moe2_het | moe2_het_stream | 0.8943 ± 0.0000 | 0.97× | 1.01× | 0.97× | 0.83× | 8.66 | 15.86 | 28.48 |
| densewide_het | densewide_het_staged_seq | 0.2806 ± 0.0000 | 1.18× | 1.19× | 1.03× | 0.93× | 2.33 | 5.26 | 8.36 |
| densewide_het | densewide_het_fused_batch | 0.2503 ± 0.0000 | 1.48× | 1.01× | 1.01× | 0.83× | 2.92 | 4.46 | 8.14 |
| densewide_het | densewide_het_stream | 0.2891 ± 0.0000 | 1.07× | 0.96× | 1.02× | 0.96× | 2.12 | 4.25 | 8.20 |
| dense_hom | dense_hom_batched | 0.2592 ± 0.0000 | 1.44× | 0.80× | 0.55× | 0.58× | 7.57 | 7.58 | 7.59 |

### 扩展 variants — B=128（每轮 n=1024 seqs）

| variant | method | wall ms/seq (mean±sd) | T_speak ratio | T_act ratio | T_all ratio | wall ratio | T_speak ms | T_act ms | T_all ms |
|---|---|---|---|---|---|---|---|---|---|
| moe2_het | moe2_het_staged_seq | 0.2861 ± 0.0000 | 1.26× | 1.36× | 0.77× | 0.98× | 12.65 | 22.38 | 33.20 |
| moe2_het | moe2_het_fused_batch | 0.2206 ± 0.0000 | 0.92× | 0.78× | 0.46× | 0.75× | 9.27 | 12.81 | 19.82 |
| moe2_het | moe2_het_stream | 0.2778 ± 0.0000 | 0.99× | 1.03× | 0.78× | 0.95× | 9.94 | 16.96 | 33.88 |
| densewide_het | densewide_het_staged_seq | 0.0781 ± 0.0000 | 0.91× | 1.38× | 1.05× | 1.21× | 2.36 | 5.90 | 8.75 |
| densewide_het | densewide_het_fused_batch | 0.0980 ± 0.0000 | 1.64× | 1.32× | 1.09× | 1.51× | 4.23 | 5.65 | 9.10 |
| densewide_het | densewide_het_stream | 0.1033 ± 0.0000 | 1.02× | 1.10× | 1.05× | 1.59× | 2.63 | 4.68 | 8.72 |
| dense_hom | dense_hom_batched | 0.0606 ± 0.0000 | 1.00× | 0.51× | 0.28× | 0.60× | 7.24 | 7.25 | 7.26 |

注：扩展 run 使用了缩减协议（rounds/n_B 见首行），其 ms/seq 与主表不可逐位比较；正确性门全 3000 acc 仍按同数据测。

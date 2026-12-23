# 实验 #5e：早退出止损后的定向复测（reduce-overhead / CUDA graph、31.6M 放大、val 校准；可选专用 kernel）

> **运行状态（2026-12-22 23:17 更新，运行后追加；预注册正文未改）**：独占 GPU 窗口内已完成 **E1（最终，3 seeds × B64/128）→ E4（3 seeds）→ E3（失败，未验证）**；**E2 train** 已于 22:49–22:51 共享 GPU 阶段落盘（seed0 未收敛）；**E2 bench 按 Lead 23:16 指示在启动后立即停止、未运行**（无 JSON/计时）。结果见 **§4**。
>
> **Round 25 状态（2026-12-23 07:07 更新）**：**C1** Triton kernel 已修复（8/8 配置可跑，选定 16/32/4/2；3 seeds 数值/退出正确性全过；独占计时仍无端到端收益，B128 慢 ~15%）；**C2** 31.6M 4800 步仍不收敛（full **.6792**，比 1600 步 .7282 更差；seed1 跳过）；**C3** 对 4800 步 ckpt 的 **timing-only** bench 完成（active 0.24–0.27× full；FLOPs −33.6%；未收敛故不作质量结论）；**C4** reduce-overhead 绕过失败（static launcher OverflowError ↔ 关闭后 `KernelMetadata.cluster_dims` 不兼容）。预注册见 **§5 开头**，结果见 **§5 C1/C2/C3/C4**。
>
> **Round 25 更新（2026-12-23 07:56，运行后追加）**：**C4 后续绕过成功**——`TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` + 运行时给 Triton `KernelMetadata` 补 `cluster_dims=(1,1,1)`；**真 active CUDA graph 已跑通且正确**（cudagraph_used=True、exit-match 1.0），但 active 仍 **0.26–0.27×** best full；full RO 成为最快 full（B128 .0397）。详见 **§5 C4 补充**。另：**新项 5-06 序列级早退**已完成并**转正**（3 seeds，B=1/32/128 全快于 best full，均值 1.63×/1.84×/3.60×，质量损失 +0.12pp，FLOPs −86.6%；见 `early_exit_seqlvl.md`）。
>
> **预注册写定时间：2026-12-22 22:36 (+08:00)**，在任何 #5e GPU 运行之前（当时 GPU 仍被其他实验占用，约 6.5 GB / 82% 利用率）。本文件先写定设计、口径与判定；运行后只在「结果」部分追加，不改写预注册段落。
>
> 负责人：`exit-runner`（Lead 分配）。工作目录 `E:\file\ai\survive\arch_test`；运行 cwd `E:\file\ai\survive`。
>
> 性质：**#5d 止损线已触发后的定向复测**，不是重开 #5d 的阈值/调参扫描；#5d“在本 PyTorch 实现 + 7.94M/T=64 下早退出无 wall-clock 收益”的止损结论保持不变。本实验只回答 `GAP_AUDIT.md` 5-01 / 5-03 / 5-05 列出的明确未试项：
> ① `torch.compile(mode="reduce-overhead")` / CUDA graph；
> ② 放大模型到计算更主导（d=512,L=10,d_ff=2048,16 heads → **31,604,324 参数**，约 4× FLOPs），看 active 能否转正；
> ③（可选/时间允许）一个范围明确的手写 Triton/CUDA 专用 kernel；
> ④（可选、低优先）用现有 scaled 权重做 val 校准 threshold / ECE。
>
> **不改任何已有文件/checkpoints**（不碰 `FINAL_VERDICT.md`、`VALIDATION_PLAN.md`、`NEGATIVE_RESULT_RECORD.md`、`early_exit_d.md`、`exit_scaled_*.pt` 等）；只新增 `early_exit_more*`、`run_early_exit_more.ps1`、`exit_big_s*.pt`（新文件）。**所有负结果/失败/降级如实保留并标注。**

## 0. 已知事实（起点，来自 #5d）

- 模型：`EarlyExitLM`，T=64、L=10、d=256、d_ff=1024、8 heads，**7,937,892 参数**；3 seeds（0,1,2）×1600 步；同一合成任务（train seed 101 / 30k，test seed 202 / 2k，评估 target positions i=8..62，55 个位置：**28 easy / 27 hard**；先前草稿误写 27/28，已按 `early_exit.py:156` 的 i%2==0→easy 更正）。
- 质量：full **1.000**；proj@.5 **.9996 / .9998 / 1.000**；evaluated 平均 1.46 / 1.00 / 1.00 层（of 10）；88.9% tokens 早于最后一层退出。
- FLOPs（FlopCounterMode，B=64）：full **1031.87 MFLOPs/seq** → active 375.5 / 339.1 / 339.1（36.4% / 32.9% / 32.9%，**−64% ~ −67%**）。
- wall-clock（eager/v2/compile 最优）：B=1 3.034→10.903 ms/seq（0.278×）；B=32 0.119→0.434（0.274×）；B=64 0.075→0.234（0.320×）；B=128 0.053→0.169（0.315×）。最优 active vs 最优 full（含 compiled full B128 **0.042–0.043 ms/seq**、compiled active **0.156–0.162**）≈ **0.26–0.34×（慢 3–4×）** → 止损线触发。
- 未做/未测：CUDA graph / reduce-overhead、更大模型（计算更主导）、手写 Triton/CUDA kernel、val 校准 threshold/ECE、逐层阈值。

## 1. 预注册：问题、假设与判定（写于运行前）

### E1 — reduce-overhead / CUDA graph（3 个现有 scaled checkpoints）

- **问题**：`torch.compile(mode="reduce-overhead", dynamic=False)`（CUDA graph 树）能否把 active-only 的 kernel 启动/调度开销压下来，使其快过（同样优化后的）full？
- **假设 H1（单侧）**：在 B=64 或 B=128、T=64、thr=0.5 下，存在 active 变体（eager active / eager active_v2 / default compiled active / reduce-overhead compiled active）的 wall-clock **严格低于**同一批测得的 full 最优变体（eager full / default compiled full / reduce-overhead full / manual CUDA-graph full），且正确性与质量门槛满足。
- **零假设 H0**：即使加 reduce-overhead / CUDA graph，best active ≥ best full（speedup ≤ 1.0）。
- **判定规则（预注册）**：
  - 每个 seed、每个 B 报 `best_active_ms / best_full_ms` 与 speedup = best_full / best_active；`best_full` 取所有 full 变体最小中位数，`best_active` 取所有 active 变体最小中位数（都含 eager 与 compiled；不能只拿 active 的优化版比 full 的 eager 版）。
  - “支持 H1”：**3 个 seeds 在同一 B 上全部 speedup > 1.0**，且 active 变体正确性通过（见下）并且对应 active 质量在 full 的 0.5pp 内。只 1–2 个 seeds 为正 → 记“部分/不稳定，不结论为已兑现”；0.95–1.05 记为“噪声内/临界”，不声称加速。
  - “不支持 H1”：3 seeds 在 B=64 与 B=128 均无 speedup > 1.0（或 CUDA graph 路径编译失败/被跳过且 eager 也不快）→ 记录失败原因，止损结论不变。
- **变体（每个 seed，B=64 与 B=128 分别）**：
  `eager_full`、`eager_active`（#5c base，`forward_active_batched`）、`eager_active_v2`（`forward_active_v2`）、`compiled_full`、`compiled_active`（`torch.compile(dynamic=True)`，同 #5d 的 default 模式，**复测**）、`compiled_full_reduce_overhead`、`compiled_active_reduce_overhead`（`torch.compile(mode="reduce-overhead", dynamic=False)`，**每个 B 单独编译**）、`cuda_graph_full`（手写 `torch.cuda.CUDAGraph` 静态捕获的 full，作为“CUDA graph 在本机可用”的阳性对照/参照）。
  - active 只用 **proj KV 规则、阈值 0.5**（#5d 主设置）；不扫阈值。
  - reduce-overhead 变体复用静态输入 buffer（每次把真实 batch `copy_` 进去），避免 graph tree 输入地址规则误伤；copy 成本计入计时（很小）。full 的手写 graph 也走同样 copy+replay 流程，保证参照公平。
  - 若 data-dependent 退出控制流导致 compile 错误/ graph break / cudagraph 被跳过：**记录原始错误/警告/cudagraph_skips 计数**，该变体不进计时；其余变体继续。对 s0/B128 额外用 `cudagraph_or_error=True` 复编译一次 active 以取得被跳过/报错原因（只诊断，不影响正常计时）。
- **正确性门槛（每个 compiled/graph 变体，在 512 条 test 序列上 vs eager 参考）**：
  full 变体：与 `eager_full` 的 logits `max|Δ| ≤ 1e-3`，评估 acc 差 ≤ 0.1pp；
  active 变体：与 `eager_active_v2` 的 logits `max|Δ| ≤ 1e-3`、评估 acc 差 ≤ 0.1pp、exit layer 一致率 ≥ 0.99。
  不满足 → 标 `valid=False`、**不进入计时/不用于结论**，保留错误输出。
- **计时口径**：`time.perf_counter` + `torch.cuda.synchronize()` 包住整段循环；每变体先 warmup（默认 2 次），再交错（奇偶轮反转顺序）测 5 reps（B=64/128；1024 seqs/rep）；报每 rep 的 ms/seq 的中位数、raw 值、以及每次 rep 的 `max_memory_allocated` / `max_memory_reserved`（MiB，取 max）。计时期间 GPU 需独占（放行后运行）；与 #5d 同机 RTX 5080、torch 2.9.1+cu128、triton 3.9.0。
- **脚本**：`early_exit_more_graph.py` → `early_exit_more_graph.json` / `.log`。

### E2 — 更大模型 scale study（d=512, L=10, d_ff=2048, n_heads=16, T=64）

- **参数/规模（已按实际构造计算，CPU）**：`EarlyExitLM(vocab=10, d=512, n_layers=10, n_heads=16, d_ff=2048, max_len=66)` = **31,604,324 参数**（#5d 7,937,892 的 **3.98×**）；每层 3,151,360 参数；线性投影 FLOPs 约 **4×** #5d（full 约 4 GFLOPs/seq 量级，具体以 FlopCounterMode 实测为准）。仍是同一合成 pattern 任务、同一 toy LM，不是真实 LLM。
- **训练配方（与 #5d 相同，仅放大 d/d_ff/heads）**：T=64；train seed 101、30,000 序列；test seed 202、2,000 序列；AdamW lr 1.5e-3 → cosine 到 1e-4，warmup 100，wd 0.01，bs 128，1600 步，loss = CE(final) + 0.5×mean_exit_ce；梯度 clip 1.0；评估 target positions i=8..62。
- **smoke / 时间闸门（预注册）**：训练循环内置前 **10 步**计时；若按第 2–10 步均速外推的 1600 步耗时 **> 900 s（15 min）** → 立即中止该 seed 训练、不保存 checkpoint，记录 `aborted_smoke_gate` 与外推值；不硬跑。
- **seeds**：seed 0 必训（若通过闸门）；**仅当 seed 0 实际训练时间 < 300 s 且 full 收敛（≥0.95）才追加 seed 1**；最多 2 seeds（单次实验预算）。报告实际 seeds 数；不得写成 3 seeds。
- **收敛判据（预注册）**：full test acc ≥ **0.95** = converged；0.90–0.95 = partial；<0.90 = not_converged。若训练完成但 full_acc < 0.90（或闸门中止）：该结果标为失败/未收敛，**不做“质量保持”或“计算主导下转正”的结论**；timing 只作 timing-only 参考并明确标注权重来源（若闸门中止/无 checkpoint，则降级为随机初始化权重 timing-only，`weight_source="random_init"`；若已训练但未收敛，仍用该训练权重但标 `quality_status`，不冒充随机）。
- **评估（训练完成后，test 2,000）**：
  - full：per-layer easy/hard/all acc，full 最终 acc；
  - proj@.5（主）、.7、.9：acc/easy/hard、avg_layers_eval/all、exit<last 比例（`forward_active_v2`，与 #5d `forward_early` 质量口径交叉验证：同模型同阈值 acc 应一致/差 <0.1pp）。
  - FLOPs：`FlopCounterMode(display=False)`，B=64、T=63 输入、no_grad；分别测 full、`eager_active`（#5c base）、`active_v2`；报 MFLOPs/seq、active/full、active_token-layer 比例、exit KV 投影次数/层统计。
- **wall-clock（B=1 / 32 / 128；T=64；thr=0.5）**：
  - eager：`eager_full`、`eager_active`（#5c base）、`eager_active_v2`；
  - compiled（若可用）：`torch.compile(dynamic=True)` 的 full 与 active_v2（默认模式，与 #5d 一致；能编则测，失败/不合法则记录并排除）；E1 已覆盖 reduce-overhead，不要求在 E2 重复。
  - 口径同 E1：交错、B=1 用 128 seqs×1 rep、B=32/128 用 1024 seqs×5 reps、warmup 2、median ms/seq、peak memory；正确性对 eager 验证（同 E1 门槛）。
- **判定规则（预注册）**：
  - “转正”：在**训练完成且 full_acc ≥ 0.95**的模型上，任一 B∈{1,32,128} 的 best active（含 eager active/v2、compiled active 若合法）**严格快于** best full（含 eager/compiled full），且 proj@.5 acc 在 full 的 0.5pp 内、正确性通过。若成立：**只作为本 toy/本规模的新结果**如实报告（含 full 质量、active 质量、seeds 数、FLOPs 与各 B 数字），不外推真实 LLM；若不成立：报告“即使放到 31.6M/~4× FLOPs 的本 toy，active 仍未转正”，并限定结论范围。
  - 若训练中止/未收敛/只有随机权重：只能报 timing-only 与失败原因，**不能**回答“计算占比足够大时是否转正”。
- **脚本**：`early_exit_more_big.py` → `early_exit_more_big_train.json`、`early_exit_more_big_bench.json`、`exit_big_s*.pt`、对应 `.log`。

### E4 — val 校准 threshold / ECE（低优先，现有 weights，不重训）

- **数据**：新增 held-out val 划分 `gen_lm(2000, T=64, seed=303)`（训练 101 / 测试 202 之外，同分布同生成器）；test 仍用 seed=202、2,000 条。3 个现有 `exit_scaled_s{0,1,2}.pt`（只读）。
- **阈值网格**：`0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99`；用 `forward_active_v2`（proj）在 val/test 上各跑一遍，记录 acc/easy/hard、avg_layers_eval/all、exit<last。
- **阈值选择（预注册）**：在 val 上，满足 `val_acc ≥ val_full_acc − 0.5pp` 的阈值中，选 **val avg_layers_eval 最小**者；并列取 val acc 更高者，再并列取更小阈值。报每个 seed 的 `τ*`，以及跨 3 seeds 的 pooled `τ*`（对阈值先取 3-seed 均值再按同规则选）。在 test 上报 τ* 的 acc/avg layers，与固定 .5/.7/.9 和 full 对比。
- **ECE 口径**：对评估位置 i=8..62 的每个 token，取实际退出层的 exit-head logits 的 `max softmax` 作为 confidence（full 用 final head），`correct = argmax == gold`；10 个等宽 [0,1] 分箱；`ECE = Σ (n_m/N)|acc_m − conf_m|`，空箱跳过；同时报 MCE、mean conf、mean acc 和分箱表。另在 val 上拟合**单一全局温度 T**（最小化 NLL，log 网格+局部精化），报 test 上缩放前后 ECE 与 NLL（τ* 处；温度仅在 val 拟合，val→test 迁移结果单列；test 自身拟合温度仅作参考）。
- **判定**：诊断性，无 pass/fail；不因结果重开止损线。若 val 选出的 τ* 与 .5 不同，如实报告质量/层数/ECE 的差别；不把 val 校准包装成“加速”。
- **脚本**：`early_exit_more_calib.py` → `early_exit_more_calib.json` / `.log`。

### E3 —（可选/时间允许）手写 Triton/CUDA 专用 kernel

- **范围（预先限定，避免“堆无关代码”）**：只做**一个** active-only 的小 kernel：优先 **融合 active MLP**（对 active tokens：ln2 → fc1 → SiLU → fc2 + residual，尾维 d=256/d_ff=1024，即 scaled 模型），或若该 kernel 不可行则改做 active-only attention 的融合 QK^T/softmax（二选一，不并做多个）。仅替换 `forward_active_v2` 中对应段，其余路径不变；先做 kernel 级正确性（vs PyTorch max|Δ|）与计时，再看端到端 active 总时间是否变化。
- **判定**：若实测端到端 active 仍明显慢于 full（>1.0×），记为负结果（“单 kernel 不够，需整套 fused/sparse 图”）；若 kernel 写不出来/数值不一致/时间不够，明确记 **未做/失败**，**不声称验证**。仅在 E1/E2/E4 完成且 GPU 窗口足够时尝试。

## 2. 运行顺序、预算与命令（放行后）

1. E1 `early_exit_more_graph.py`（3 seeds，B64/128）— 预计 **3–6 min**（含编译；若 reduce-overhead 报错会更快）。
2. E2 `early_exit_more_big.py --stage train`（10 步闸门 → 1600 步 × 1–2 seeds）→ `--stage bench`（质量/FLOPs/计时/默认 compile）— 预计 **6–10 min**（2 seeds；单 seed 约 3–5 min；若闸门中止则 <1 min 训练 + bench）。
3. E4 `early_exit_more_calib.py` — 预计 **1–2 min**。
4. E3（可选）：仅在上述完成且窗口足够时尝试；否则在报告中注明未做。

总计预计 **10–18 min 独占 GPU**（不含 E3）；全部输出落在 `arch_test/`，已有文件只读。

主命令（新 runner，串行、每步 tee 日志；某步失败不会阻止后续独立步骤）：

```powershell
cd E:\file\ai\survive\arch_test
pwsh -File run_early_exit_more.ps1
```

等价分步命令（环境：`TRITON_CACHE_DIR=C:\triton_cache`、`PYTHONIOENCODING=utf-8`，cwd=`E:\file\ai\survive`）：

```powershell
$env:TRITON_CACHE_DIR='C:\triton_cache'; $env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'
D:\python1123\python.exe arch_test\early_exit_more_graph.py --resume
D:\python1123\python.exe arch_test\early_exit_more_big.py --stage train --resume
D:\python1123\python.exe arch_test\early_exit_more_big.py --stage bench --weights auto
D:\python1123\python.exe arch_test\early_exit_more_calib.py
```

## 3. 风险、降级与边界

- **GPU 非独占**会污染所有计时：必须在 Lead 放行/独占窗口运行；若窗口被抢，计时结果需重跑（JSON 的 `meta` 记录时间/GPU，最终报告注明）。
- **`reduce-overhead` 在 Windows/该环境**可能不支持 CUDA graph，或 data-dependent 退出控制流导致 graph break / 动态形状使 cudagraph 被跳过 / 编译报错：全部捕获记录，不使脚本崩溃；不影响 eager 结果。
- **手写 CUDA graph 只对 full 做**（静态形状）；active 的退出数是数据相关，静态捕获会重放旧形状/旧决策，**不正确**，故不做“手写 active graph”的假结果；由 `reduce-overhead` 的自动尝试与诊断给出证据。
- **显存**：RTX 5080 16GB（桌面上已用约 4.5–6.5GB）；大模型 31.6M 参数 fp32 + AdamW 约 0.5GB，B=128 激活 <2GB，预计可行；若 OOM，记录并降级（如 `--bs 64` 训练/更小 eval_bs，标注配置变化）。
- **训练时间**：10 步烟测外推；超 15 min 中止（不硬跑）；seed1 仅当 seed0 <5 min 且收敛；训练后若 full 不收敛按预注册规则标注/降级。
- **E3 kernel**：时间风险最高，属可选；未做则明确写“未做，未验证”，不用“已尝试”措辞。
- **结论边界**：E1/E2 均为同一合成 toy 任务、同一 `EarlyExitLM` 实现；E2 是 31.6M 单/双 seed，不是 3 seeds、也不是真实 LLM。任何“转正”或“未转正”都只限本实验设定；#5d 止损线不因本实验被追溯改写。
- **状态**：预注册完成（22:36）；等待 Lead 放行 GPU。结果见下节（运行后追加）。

> **运行前补充（2026-12-22 22:48，Lead 放行说明后、E2 启动前）**：Lead 指示 E2/E4 可先在**共享 GPU** 上启动（只影响耗时；E1 计时必须等独占）。为遵守“训练超过 ~20 min 即降级”的原意，`early_exit_more_big.py` 在 10 步烟测闸门（外推 >900 s 即 `aborted_smoke_gate`）之外增加硬墙保护：**实际训练墙钟超过 1200 s 立即中止（`aborted_hard_wall_clock`，不保存半截 checkpoint）**。共享 GPU 下若触发任一闸门，如实记为 aborted；可在独占窗口重试同配置。
>
> **运行记录（2026-12-22 22:48–22:55，共享 GPU 阶段；非 E1，不计入计时结论）**：
> - **E2 train**：启动共享 GPU 训练；step 1 为 1.3 s；10 步烟测均速 **97.8 ms/step → 外推 157.7 s**（<900 s 闸门）→ 继续；1600 步实际 **166.2 s**；保存 **`exit_big_s0.pt`**；评估（test 2000）full acc **0.7282**（easy 1.0000 / hard 0.4464）→ `quality_status = not_converged`（<0.95）→ 按预注册**跳过 seed1**（`skipped_seeds=[{seed:1, reason: "seed0 quality_status=not_converged ..."}]`）；已落盘 `early_exit_more_big_train.json`。**这不是“计算主导下早退出能否转正”的质量结论，只记为“31.6M/同配方 1600 步未收敛（hard 44.6%）”。**
> - **E4**：启动校准；seed0 完整跑完并已写入 JSON；跑 seed1 中途 Lead 因并行任务 OOM 停止了 E4（s1 未完成）。已把只含 s0 的旧 JSON 另存为 **`early_exit_more_calib_s0_partial_killed.json`**（旧口径：test 温度在 test 内拟合）；主输出 `early_exit_more_calib.json` 待独占后按修正口径（val 拟合温度→test）重跑 3 seeds。
> - **E1**：未启动（按 Lead 要求等独占 GPU）；无计时结果。
> - 按 Lead 指示已暂停所有 GPU 任务。随后（CPU-only）按独立 review 修复：E1 `n_test` 默认 2000 且 bench 防御性 clamp（避免 1024 计时请求只有 1000 行导致尾批/短批）；E1 记录 `cudagraph_used/skipped` 与 perf_hints（区分“真 CUDA graph”与静默回退）；E4 改为 val 拟合温度迁移到 test 并报 NLL、加 `--resume`；E2 收敛判据统一为 `full_acc ≥ 0.95`（含 proj@.5 0.5pp 边距检查）、补齐 `forward_early` dense 对拍与 exit-KV 投影计数、修复 resume/random fallback 种子口径；runner 增加异常退出码。以上修订均发生在最终 E1/E4 运行前。

## 4. 结果（运行后追加）

> 运行环境：RTX 5080 16 GB；E1/E4/E3 在 **GPU 独占**窗口运行（起跑前 `nvidia-smi`：851 MiB、0%、无其它 GPU 进程；每个进程单独启动，没有并行 GPU 任务）。torch 2.9.1+cu128、triton 3.9.0、Python 3.12.9；`TRITON_CACHE_DIR=C:\triton_cache`、**`TORCHINDUCTOR_CACHE_DIR=C:\triton_cache\inductor`**（见 §4.1 环境问题）、`PYTHONIOENCODING=utf-8`、`PYTHONUTF8=1`。E1 最终运行约 1 min，E4 约 1 min，E3 <10 s 失败；E2 train 为共享 GPU 阶段 166 s。**总计远低于 10–12 min 预算。**

### 4.1 E1 — reduce-overhead / CUDA graph（3 seeds × B64/128，thr=0.5，proj）

**结论：H1（CUDA graph/reduce-overhead 让 active 快过 best full）不支持；H0 维持 → 止损结论不变。** 但需区分三层事实：

1. **`torch.compile(mode="reduce-overhead", dynamic=False)` 在本机对 full 与 active 都编译失败**（OverflowError），不是“慢”，因此 **reduce-overhead 的 active 计时不存在**，不能把 fallback 当 CUDA graph 结果。
2. **手写 `torch.cuda.CUDAGraph` 对 full 成功**（阳性对照，`cudagraph_used=True`，正确性通过）；但仍慢于 default compiled full（B64 0.0631 vs 0.0564；B128 0.0452 vs 0.0412 ms/seq），只比 eager full 快约 7–10%。active 的 data-dependent 退出形状无法静态捕获，未做“假 graph”。
3. **default compiled active（dynamic=True，ASCII Inductor cache 下）复测可用**，但相对 eager active 无加速（B128 均值 0.1731 vs eager_active 0.1548 / eager_active_v2 0.1638）；**best active vs best full = 0.23–0.30×（慢 3.4–4.4×）**，3 seeds 全部 <1。

**E1 每变体 ms/seq（3-seed 均值；同批交错、median of 5 reps、1024 seqs/rep；`early_exit_more_graph.json`）**

| 变体 | B64 mean ms/seq | B128 mean ms/seq | CUDA graph? |
|---|---:|---:|:--:|
| eager_full（只 final head） | 0.0704 | 0.0484 | 否 |
| eager_active（#5c base） | 0.2221 | 0.1548 | 否 |
| eager_active_v2 | 0.2227 | 0.1638 | 否 |
| compiled_full（default，dynamic=True） | **0.0564** | **0.0412** | 否 |
| compiled_active（default，dynamic=True） | 0.2409 | 0.1731 | 否 |
| compiled_full_reduce_overhead | **失败**（OverflowError） | **失败**（OverflowError） | 未生成 |
| compiled_active_reduce_overhead | **失败**（OverflowError） | **失败**（OverflowError） | 未生成 |
| cuda_graph_full（手写静态图，含输入 copy） | 0.0631 | 0.0452 | **是** |

**每 seed 的 best active vs best full（best 取全部合法变体最小中位数；含 eager/compiled/manual graph）**

| seed | B64 best active（ms） | B64 best full（ms） | B64 speedup | B128 best active（ms） | B128 best full（ms） | B128 speedup |
|:--:|---|---:|---:|---|---:|---:|
| 0 | eager_active_v2 0.2169 | compiled_full 0.0565 | **0.261×** | eager_active 0.1732 | compiled_full 0.0412 | **0.238×** |
| 1 | eager_active_v2 0.1999 | compiled_full 0.0565 | **0.283×** | eager_active 0.1390 | compiled_full 0.0412 | **0.297×** |
| 2 | eager_active 0.2464 | compiled_full 0.0562 | **0.228×** | eager_active_v2 0.1400 | compiled_full 0.0412 | **0.294×** |
| **mean / min–max** | | | **0.257× / 0.228–0.283×** | | | **0.276× / 0.238–0.297×** |

- `any_seed_active_faster_than_best_full = False`（两个 B 均如此）；`graph_active_seeds = 0`（没有任何 active 变体真正用到 CUDA graph）。
- **正确性**：所有被计时的变体 `valid=True`。compiled_full vs eager full：logits max|Δ| 1.6e-5–2.2e-5，argmax 一致率 1.000；compiled_active vs eager_active_v2：logits max|Δ| 1.7e-5–4.7e-5、argmax 1.000、exit-layer 一致率 1.000、评估 acc 差 0。质量复现 #5d：full 1.000/1.000/1.000；active_v2@.5 **.99964/.99984/1.000**（avgL eval 1.4616/1.0001/1.0000）。eager 变体对 128-chunk 参考的 1e-5 级差仅来自 batch 分块数值顺序。
- **峰值显存（`max_memory_allocated`，每次 rep reset 后取 max，MiB，3-seed 均值）**：B64 eager_full 106.9、compiled_full 90.9、cuda_graph_full 67.0 vs active 各变体 **866.9–875.5**；B128 eager_full 153.2、compiled_full 121.2、cuda_graph_full 73.5 vs active **1673–1689**。active 路径的物化/gather/scatter 峰值分配约为 full 的 5–11×，与“FLOPs 少但显存/带宽流量大”一致（仅本实现）。
- **失败原文（两 B、3 seeds 全同）**：`OverflowError('Python int too large to convert to C long')`；traceback（`early_exit_more_envdiag.log`，另见 JSON `traceback_tail`）落在 `torch/_inductor/runtime/static_cuda_launcher.py:244 _StaticCudaLauncher._launch_kernel` → `triton_heuristics.py` 的 autotune benchmark → 编译 `triton_red_fused_add_arange_embedding_mean_mul_pow_rsqrt_unsqueeze_0`；由 `cudagraph_trees.py` 的 CUDA-graph 编译路径触发。尝试 `ind_cfg.triton.cudagraph_trees=False` 仍同一错误（`early_exit_more_envdiag2.log`）。诊断用 `cudagraph_or_error=True` 也在同一位置报错（`raised=True`）。→ 这是本机 Windows/Triton 3.9 静态 launcher 的 64-bit 问题，CUDA graph 根本没有进入 replay。
- **环境问题（重要，且 #5d 未记录）**：默认 `TEMP` 与 `USERNAME` 含中文（`C:\Users\ROG\AppData\Local\Temp` 下 `torchinductor_清漪秋辞`）；默认 compiled_active 因 Inductor 读回生成的 .py 报 `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xc7`。设 `TORCHINDUCTOR_CACHE_DIR=C:\triton_cache\inductor` 后 compiled_active 正常（s0 首次 1.09 s）。**首轮（无此环境变量）E1 已另存 `early_exit_more_graph_attempt1.json/.log`**：其中 compiled_active 失败、其余 eager 结果与最终一致；最终 JSON 是设变量后的重跑。`run_early_exit_more.ps1` 已加该变量。

**E1 判定**：`best_speedup_active_vs_best_full` 3 seeds 全为 0.23–0.30× → **H1 不支持**；reduce-overhead 无有效计时 → **不能声称“CUDA graph 对 active 也无效”**，准确表述是“本机 reduce-overhead 编译失败，未生成 active CUDA graph；手写 graph 只对 full 可行且未快过 compiled full”。止损结论保持。

### 4.2 E2 — 31.6M 放大（d=512,L=10,d_ff=2048,16 heads,T=64 → 31,604,324 参数，3.98× #5d）

**结论：训练按预注册跑完 1600 步但 full 未收敛（0.7282 < 0.95）→ seed1 跳过、不能回答“计算更主导时 active 能否转正”；仅记为 31.6M/同配方训练失败。E2 bench 按 Lead 指示未运行。**

- **配置/过程**（`early_exit_more_big_train.json`、`early_exit_more_big_train.log`、`exit_big_s0.pt`）：d=512、L=10、d_ff=2048、n_heads=16、T=64、vocab=10，**31,604,324 参数**；任务/优化配方同 #5d（train 30k seed101 / test 2k seed202；AdamW lr 1.5e-3→1e-4 cosine，warmup 100，wd .01，bs 128，1600 步，loss=CE(final)+0.5×mean_exit_ce，clip 1.0）。共享 GPU 下 10 步烟测 **97.8 ms/step → 外推 157.7 s**（<900 s 闸门）→ 继续；1600 步实际 **166.2 s**（尾部均步 103.1 ms），final train loss **1.3109**。
- **质量（test 2000，i=8..62）**：**full acc 0.72823**（easy **1.0000** / hard **0.4464**）→ `quality_status = not_converged`；proj@.5 **0.62350**（easy .9997 / hard .2334；avgL eval **5.2266** / all 5.83；exit<last .554）；@.7 acc .62234（avgL eval 5.41）；@.9 acc .62232（avgL 5.43）。active 比 full 低 10.5pp，远不满足 0.5pp 质量边距。
- **seed 口径**：seed0 `status=completed` 但 `not_converged` → 按预注册自动闸门**跳过 seed1**（`skipped_seeds=[{seed:1, reason:"seed0 quality_status=not_converged (needs converged, full_acc>=0.95)"}]`），**n_trained=1，不是 2 或 3 seeds**；未调参/未重训/未换配方。
- **未做**：`early_exit_more_big_bench` 没有运行（按 Lead 23:16“不再跑 E2 bench/重试 Triton”，启动的进程在打印首行后被终止；`early_exit_more_big_bench.log` 仅 1 行，无 `early_exit_more_big_bench.json`）。因此 **31.6M 的 FLOPs、peak memory、B=1/32/128 计时均无数据**；不能给“放大后 speedup”数字。若未来要补 timing-only：`python early_exit_more_big.py --stage bench --weights auto` 会用未收敛 `exit_big_s0.pt` 并标 `quality_status=not_converged`（仅 timing；仍不构成质量/转正结论）；random-init 版本须另标 `random_init`（仅 seed0）。
- **解读边界**：E2 只证明了“同配方在 31.6M 上 1600 步不收敛（hard 规则 44.6%）”，**没有**证明“计算占比足够大时 active 不能转正”，也**没有**证明能转正；该问题在本轮仍**未回答**。可能原因（未验证）：更大 d/模型在相同步数/LR 下优化不足、hard 依赖更长训练；按要求不调参。

### 4.3 E3 —（可选）Triton 融合 active-MLP kernel：**失败，未验证（没有数值/计时）**

- 脚本 `early_exit_more_triton.py`（新）：单个 `_fused_mlp_kernel`（RMSNorm→fc1→SiLU→fc2+residual，active rows，d=256/d_ff=1024，fp32 IEEE dot；`BLOCK_M=32, BLOCK_FF=32, num_warps=8, num_stages=2`），只替换 `forward_active_v2` 的 MLP 行；含正确性门与 `bench_variants` 计时。
- **运行结果**：3 seeds 全部在首次 `kernel_check`（kernel 编译/launch）失败：**`OutOfResources(102400, 101376, 'shared memory')`** —— 该 launch 配置需 102,400 bytes 共享内存，超过 RTX 5080（sm_120）单 block 可用 101,376 bytes。**kernel 从未执行**，无正确性、无 microbench、无端到端计时；`early_exit_more_triton.json` 顶层 `status="failed"`，每 seed 带 error/traceback；log `early_exit_more_triton.log`。
- 按 Lead 指示**未重试/未调小 block**。→ 只能写“手写 Triton kernel 尝试失败（shared memory 超限），未验证”；**不能**写“试过 kernel 后仍然慢”或任何关于 kernel 性能的结论。若未来重启：先降 `BLOCK_M/num_stages`（如 BLOCK_M=16 或 stages=1）并重跑正确性门；本轮未做。

### 4.4 E4 — val 校准 threshold 与 ECE（3 个现有 scaled 权重；`early_exit_more_calib.json` / `.log`）

**口径**：val = 新 held-out `gen_lm(2000,T=64,seed=303)`；test = seed202、2000；train = seed101（同 #5d）。阈值网格 `{.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99}`，`forward_active_v2`（proj）。阈值规则（预注册）：val acc ≥ val full acc − 0.5pp 中取 val avgL eval 最小（并列取更高 acc、再取更小阈值）。ECE：评估位置 i=8..62 的 exit-head 最大值 softmax 为 confidence，correct=argmax==gold；10 个等宽 [0,1] 箱；空箱跳过；`ECE=Σ(n_m/N)|acc_m−conf_m|`。温度：val 上拟合单标量 T（最小化 NLL；最多 20k 均匀子样本搜索、全量报 NLL），**应用到 test**；test 自身拟合温度仅参考。full 的 confidence 用 final head。

**每 seed 选出的 τ* 与 test 结果**

| seed | val full | τ* | val acc@τ* | val avgL@τ* | test full | test acc@τ* | test avgL@τ* | test 质量损失 | test ECE raw@τ* | test ECE(val-T)@τ* | test NLL raw→val-T@τ* | val-T |
|:--:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 1.0000 | **0.4** | 0.99879 | 1.4605 | 1.0000 | 0.99902 | 1.4604 | **−0.098pp** | 0.00538 | **0.00074** | 0.00894 → 0.00401 | 0.507 |
| 1 | 1.0000 | **0.1** | 0.99979 | 1.0000 | 1.0000 | 0.99979 | 1.0000 | −0.021pp | 0.00573 | **0.00005** | 0.00638 → 0.00051 | 0.189 |
| 2 | 1.0000 | **0.1** | 1.00000 | 1.0000 | 1.0000 | 1.00000 | 1.0000 | 0.000pp | 0.00206 | **≈0.00000** | 0.00208 → ≈0 | 0.050* |

**跨 3 seeds 固定阈值均值（`summary.fixed_thresholds_mean`；test 列全部为 test；`*` 表示温度命中下界 0.05，ECE 趋 0 是极端锐化的结果，解读需谨慎）**

| thr | val acc | val avgL | test acc | test avgL | test ECE raw | test ECE(val-T) | test NLL raw→val-T | val-T mean |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0.1 | 0.88284 | 1.0000 | 0.88265 | 1.0000 | 0.00454 | 0.00310 | 0.24872 → 0.24470 | 0.312 |
| 0.2 | 0.88284 | 1.0000 | 0.88266 | 1.0000 | 0.00454 | 0.00310 | 0.24871 → 0.24468 | 0.312 |
| **0.3（pooled τ*）** | 0.99759 | 1.1509 | 0.99794 | 1.1511 | 0.00447 | 0.00081 | 0.00954 → 0.00548 | 0.273 |
| 0.4 | 0.99953 | 1.1535 | 0.99960 | 1.1535 | 0.00439 | 0.00026 | 0.00580 → 0.00151 | 0.249 |
| **0.5（#5d 主设置）** | 0.99979 | 1.1540 | 0.99982 | 1.1539 | 0.00437 | 0.00007 | 0.00522 → 0.00083 | 0.226 |
| 0.6 | 0.99994 | 1.1548 | 0.99993 | 1.1546 | 0.00414 | 0.00003 | 0.00468 → 0.00049 | 0.195 |
| 0.7 | 0.99997 | 1.1565 | 0.99997 | 1.1565 | 0.00358 | 0.00001 | 0.00386 → 0.00022 | 0.229 |
| 0.8 | 0.99999 | 1.1593 | 0.99999 | 1.1592 | 0.00296 | 0.00001 | 0.00308 → 0.00063 | 0.050* |
| 0.9 | 1.00000 | 1.1634 | 0.99999 | 1.1633 | 0.00239 | 0.00001 | 0.00248 → 0.00092 | 0.050* |
| 0.95 | 0.99999 | 1.1688 | 0.99999 | 1.1687 | 0.00206 | 0.00002 | 0.00214 → 0.00073 | 0.224 |
| 0.99 | 0.99993 | 1.2212 | 0.99992 | 1.2207 | 0.00124 | 0.00007 | 0.00150 → 0.00337 | 0.246 |
| **full（final head）** | 1.00000 | — | 1.00000 | — | **0.000054** | 0.00000 | 0.000054 → ≈0 | 0.05* |

（完整每阈值/每 seed 行、分箱表与 NLL 见 `early_exit_more_calib.json`。固定 .5 时各 seed test：s0 acc .99964/avgL 1.4616/ECE raw .00533/val-T ECE .00016；s1 .99984/1.0001/.00572/.00004；s2 1.00000/1.0000/.00206/0.00000。pooled 数字：**τ*_pooled = 0.3**，test acc 0.99794（−0.206pp）、test avgL eval 1.1511、ECE raw 0.00447 → val-T **0.00081**、NLL 0.00954 → **0.00548**、val-T 均值 0.273。注意 pooled 规则只约束 **3-seed 均值**：在 τ=.3 时 **s0 单独不达标**（val acc .9930，−0.70pp；test acc .9940，−0.60pp > 0.5pp）；按 per-seed 规则 s0 取 τ=.4（val −0.12pp、test −0.10pp）。）

**解读**
- **阈值校准**：s0 必须 τ≥0.4 才满足 val −0.5pp（τ=.3 时 val .9930，掉 0.70pp；τ=.1/.2 时全部 token 在 layer 0 退出，val acc .6487）；s1/s2 在 τ=.1–.8 全部满足（val ≥.9998，avgL=1.00），最小可行 τ 为 0.1。因此**按 seed 的 τ* = 0.4 / 0.1 / 0.1**，**pooled τ* = 0.3**（val 均值 .99759 ≥ .995，avgL 1.151）。s0 在 τ*=0.4 时 test acc .99902 vs #5d 固定 .5 的 .99964（**−0.06pp**），avgL 1.4604 vs 1.4616（几乎不变）；说明 **s0 上 .5 并非“成本最低的可行点”，可降到 .4，但节省的层数几乎为零**（1.4604 vs 1.4616），因为少量难 token 仍占主导。s1/s2 在 τ=.1 时 avgL=1.00、准确率仍 ≥.9998，是因为第一层 exit head 已极准；**但 avgL 已经是 1.0 的下限，降到 .1 不再省层数**（且 .1/.2 对 s0 直接崩到 .65，pooled 下不可用）。pooled τ*=0.3 的 test 质量损失 .206pp（在 .5pp 内），avgL 从 1.154 降到 1.151 —— **几乎没有计算量变化，更谈不上 wall-clock 收益**。
- **ECE**：raw exit-head ECE 很小（pooled @.5 0.0044；@τ*=.3 为 0.0045；full 0.000054），方向是 **轻微 under-confident**（如 pooled @.5 mean conf .994 vs acc ~1.000）；单一 val 温度 T<1（约 0.19–0.51，部分高阶阈值命中下界 .05）锐化后 test ECE 降到 ≤0.0008。注意：在 full≈1.000 的饱和任务上 ECE 主要反映极少数错误与置信度尾部的微小失配，**不能外推为 LLM 校准结论**；10 箱在 acc≈0.999 时每箱几乎全正确，ECE 数值对分箱/任务饱和非常敏感，仅作诊断。
- 与 #5d 结论关系：E4 是诊断，不改变止损；val 校准阈值后**质量仍可保持（s0 −0.10pp / pooled −0.21pp）**，但没有带来有意义的层数/时间节省；#5d 的质量–时间权衡结论不变。

### 4.5 三问（更新）

1. **旋钮**：`torch.compile(mode="reduce-overhead", dynamic=False)`（full/active 各 B 单独编译）；手写 full CUDA graph；default compiled active/full（ASCII cache）；模型放大 3.98×（31.6M）；可选 Triton fused active-MLP（失败）；val 校准阈值 + 单温度 ECE。
2. **真省算力/时间？**
   - E1：**没有**。best active vs best full 0.23–0.30×（慢 3.4–4.4×）；reduce-overhead 编译失败（OverflowError，无 active CUDA graph）；手写 full graph 0.0631/0.0452 ms 仍慢于 compiled_full 0.0564/0.0412；default compiled active 0.2409/0.1731 ms 不优于 eager active；active 峰值显存约 full 的 5–11×。
   - E2：**无计时/FLOPs 数据**（bench 未跑）；训练未收敛，不能作转正结论。
   - E3：**无数据**（kernel 未执行，shared memory 超限）。
   - E4：阈值可保持质量，但 avgL 1.154→1.151（pooled）几乎无节省；无时间收益。
3. **下游/质量**：E1 质量复现 #5d（full 1.0；active .99964/.99984/1.000）；E2 full .7282（hard .4464）未收敛；E4 建议：若部署此 toy，s0 可用 τ=.4（test −0.10pp，avgL 同），s1/s2 可用更低但无层数收益；pooled τ=.3 −0.21pp；ECE 原始 ≤0.006、val 温度后 ≤0.001。

### 4.6 最终判定与限制

- **止损线维持**：#5d 结论（本 PyTorch 实现 + 7.94M/T=64 下，FLOPs 真降但 wall-clock 慢 3–4×）在本轮 E1 复测中**被再次确认**（0.23–0.30×）；**没有**任何 active 路径快过 best full。
- **reduce-overhead 结论的准确表述**：在 RTX 5080 + Windows + torch 2.9.1+cu128 + triton 3.9.0 下，`mode="reduce-overhead", dynamic=False` 对 full 与 active 均在 Triton static CUDA launcher 处 `OverflowError` 编译失败（`cudagraph_trees=False` 同样失败），因此**本实验没有测到“reduce-overhead 对 active 的加速/不加速”**；只测到手动 full CUDA graph 可用且未超过 compiled_full。这是本环境的工程阻塞，不外推其它平台。
- **E2 限制**：只有 1 个 seed 且**未收敛**（0.7282）；44.6% hard 说明任务远未学会；同配方 1600 步/bs128/lr1.5e-3 不适用于 31.6M（未调参验证）。**E2 仍不能回答“计算更主导时是否转正”**；若重启需更长训练/合适 LR/更多 seeds，并先过质量闸门。E2 的 FLOPs/wall-clock **没有测**。
- **E3 限制**：单 kernel 设计（仅替换 active MLP，attention/exit 不变）在首次 launch 即因 shared memory 102400>101376 失败；无任何正确性/性能数据；不是“已否定 Triton 路线”。
- **E4 限制**：合成 toy 任务近饱和（full=1.0）；ECE 10 箱、val/test 各 2000；单温度在若干阈值命中下界 0.05（ECE 趋 0 是锐化到极端的结果，不可过度解读）；阈值网格粗（.1 步长）；未做逐层阈值/连续两层一致；无 latency 重测（E1 已覆盖该点）。
- **共同限制**：全部为同一 toy `EarlyExitLM`/合成 pattern 任务、teacher-forced 全位置前向，不是自回归生成、不是真实 LLM；E1 3 seeds；E4 3 seeds（诊断）；E2 1 seed 未收敛；E3 0 seed 有效。不修正/改写 #5d 报告与 FINAL_VERDICT 等已有文件（按任务约束只新增本文件与脚本/JSON/log）。

### 4.7 文件与运行记录

- **脚本（新）**：`early_exit_more_common.py`、`early_exit_more_graph.py`（E1）、`early_exit_more_big.py`（E2 train/bench）、`early_exit_more_calib.py`（E4）、`early_exit_more_triton.py`（E3，可选）、`run_early_exit_more.ps1`（runner；未使用单条 runner，因 Lead 要求按 E1→E4→E3→E2 顺序并在 E2 bench 前停止；已更新 `TORCHINDUCTOR_CACHE_DIR`）。
- **结果**：`early_exit_more_graph.json`（E1 最终）、`early_exit_more_graph.log`、`early_exit_more_graph_attempt1.json/.log`（首轮非 ASCII cache 环境失败记录）、`early_exit_more_envdiag.log` / `early_exit_more_envdiag2.log`（reduce-overhead traceback 诊断）、`early_exit_more_calib.json` / `early_exit_more_calib.log`（E4 全 3 seeds）、`early_exit_more_calib_s0_partial_killed.json`（22:51 被 OOM 中断的旧口径 s0 存档）、`early_exit_more_big_train.json` / `early_exit_more_big_train.log` / `exit_big_s0.pt`（E2 seed0 未收敛）、`early_exit_more_big_bench.log`（仅 1 行，E2 bench 已中止；无 JSON）、`early_exit_more_triton.json` / `early_exit_more_triton.log`（E3 失败）。
- **时间线**：22:36 预注册；22:48 补充硬墙；22:49–22:51 E2 seed0 训练+评估（共享 GPU）；22:51 E4 s0 完成、s1 被 OOM 杀、随后修复脚本；23:12 起独占窗口：E1 首轮（非 ASCII cache，compiled_active 失败）→ E1 诊断（ASCII cache 修 compiled_active；reduce-overhead 仍 OverflowError）→ E1 最终 3 seeds（~1 min）→ E4 3 seeds（~1 min）→ E3（23:16:16，数秒失败）→ E2 bench 启动后按 Lead 指示于 23:16:32 前后立即终止（无结果）→ 23:17 起整理本文件与 JSON 核对（仅 CPU）。

---

## 5. Round 25（C1–C4）：预注册与结果（`ROUND25_PLAN.md` §C）

> **预注册写定时间：2026-12-23 06:33 (+08:00)**，在本轮任何 C1–C4 GPU 运行之前。背景：上一轮 E3 Triton 因 shared memory 失败、E2 31.6M 1600 步未收敛、E2 bench 未跑、reduce-overhead 因 `_StaticCudaLauncher` OverflowError 未测。本轮 GPU 与 RL 共享（最多 2 个 Qwen），**显存安全优先**：每次 GPU 启动前看 `nvidia-smi`，`used > 10GB` 则等待；**E2 大模型训练/重训单独一个进程，不与我方其它 GPU 任务叠加**；kernel/compile/端到端计时与 bench 尽量在**独占窗口**（确认无其它 GPU 进程）运行，若共享则明确标注非独占、不计为计时主证据。不覆盖已有 checkpoint/JSON（新文件加 `_r25` 或新 tag；旧的 E3 失败 JSON 先归档）。

### C1 — Triton fused active-MLP kernel 修复

- **假设**：上次失败是 launch 配置（BLOCK_M=32,BLOCK_FF=32,warps=8,stages=2）所需 shared memory 102,400 B 超过 RTX 5080 可用 101,376 B；降低 `BLOCK_M/BLOCK_FF/NUM_STAGES`（及必要 `NUM_WARPS`）后 kernel 可编译/launch 且数值正确。
- **配置扫描（kernel 级，先做）**：候选至少包含
  `(BM,BFF,warps,stages)`：`(16,32,4,2)`、`(16,32,8,2)`、`(32,16,8,2)`、`(32,16,4,2)`、`(32,32,8,1)`、`(16,64,4,1)`、`(8,32,4,2)`（以实际 shared memory 编译成功为准；失败记录异常继续）。
  每个可运行配置做：`kernel_check`（17 个 na：0,1,7,15,16,17,31,32,33,63,64,65,127,128,129,257,513；fp32 vs PyTorch MLP，max|Δ|≤1e-3、finite、shape）；`kernel` 级独立计时用 CUDA events（warmup≥5、reps=30）在 na∈{64,256,1024,2048,4032,8064} 上对 Triton 与 PyTorch MLP 计时。
  **选择规则（预注册）**：只考虑 kernel_check 全过的配置；按 `na∈{1024,2048,4032,8064}`（端到端实际 active 行数量级）上的 Triton 时间几何均值最小者为主配置；并列（差 <5%）优先 stages 更低/更小 BM；选择结果写入 JSON。**若所有配置都失败/数值不过 → 如实记失败，不声称验证**。
- **端到端验证与计时**：选定配置后，3 个现有 `exit_scaled_s{0,1,2}.pt`，`forward_active_v2_triton`（只替换 active MLP 行，其余与 `forward_active_v2` 完全一致）：2000 条 test（seed202）正确性门（forward logits max|Δ|≤1e-3、argmax 一致率≥0.999、exit-layer 一致率≥0.99、评估 acc 差≤0.001）；通过后 **B=64/128、T=64、thr=0.5**（1024 seqs/rep、5 reps、交错、median）对比 `eager_full`、`eager_active_v2`、`active_v2_triton`；并报实际 active rows 与每层 MLP 微基准。
- **判定**：C1“修复”= kernel 与 full forward 正确性全过并给出端到端计时；性能如实报（`active_v2_triton` vs `eager_active_v2`、vs `eager_full`）。只有 3 seeds 在某个 B 上 triton active **快过 best full** 且质量在 full ±0.5pp 内，才谈“端到端转正”；否则记录“单 kernel 仍不足以翻转/可能更慢”。计时需独占（若不能独占，标 shared，仅参考）。

### C2 — E2 31.6M 收敛复测（延长训练）

- **假设**：1600 步不足；同配方延长到 **4800 步**（3×；cosine 周期 4800，其余不变）可使 full test acc ≥ **0.95**（收敛判据不变）。
- **配置（与 #5d/#5e E2 相同，仅 steps 与 cosine horizon）**：d=512,L=10,d_ff=2048,n_heads=16,T=64,vocab=10（31,604,324 参数）；train 30k seed101 / test 2k seed202；bs=128；AdamW lr 1.5e-3→1e-4 cosine，warmup=100，wd=.01；loss=CE(final)+0.5×mean_exit_ce；clip=1.0；**steps=4800，从零训练**；保存 **`exit_big_r25_s0.pt`**（不覆盖旧 `exit_big_s0.pt`），JSON `early_exit_more_big_r25_train.json`。
- **时间闸门（预注册，适配共享 GPU）**：10 步烟测外推 4800 步；若外推 > **1500 s** 立即中止（`aborted_smoke_gate`，不保存半截 ckpt）；循环内实际墙钟 > **1800 s** 硬中止（`aborted_hard_wall_clock`）。训练单独进程、启动前 `nvidia-smi used ≤ 10GB`、训练期间不叠加我方其它 GPU 任务。
- **seed**：先 seed0；**仅当 seed0 收敛（full≥0.95）且 GPU 可用时追加 seed1**（同 4800 步，存 `exit_big_r25_s1.pt`）；否则 n=1 并记录。
- **判定**：full_acc≥0.95 = converged。收敛 → 进入 C3（质量/FLOPs/bench）并如实回答“计算更主导时 active 是否转正”（toy/本规模；seed 数如实）；仍 <0.95 → 记“4800 步同配方仍不收敛（附 full/easy/hard、train loss 曲线）”，不再无限调参/加步；**若未收敛，E2 转正问题仍不作质量结论**，C3 只作 timing-only。不修改学习率/容量等其它配方。

### C3 — E2 31.6M bench（收敛 checkpoint 或未收敛 timing-only）

- **对象**：`exit_big_r25_s{seed}.pt`（`--ckpt_tag r25 --weights auto`）；若有旧 1600 步 ckpt 可另作 timing 参考但不混入均值。若有 seed1 且收敛，两 seed 都 bench；若 seed1 未收敛，只 bench 收敛 seed0 并在 JSON 标 quality_status。
- **内容**：`evaluate_model` 质量（full per-layer，proj@.5/.7/.9 的 acc/easy/hard、avgL eval/all、exit<last；`forward_active_v2`）＋ dense `forward_early` 对拍；FlopCounterMode（B=64：full、active_base、active_v2、active/full、exit-KV 投影计数）；B=**1/32/128** 墙钟（eager_full、eager_active、eager_active_v2；default `torch.compile(dynamic=True)` full/active 若可用并过正确性门）；peak memory；错误/无效变体记录。
- **判据**：与 E1/E2 预注册一致——**best active（所有合法 active 变体）< best full** 且 proj@.5 在 full ±0.5pp 内、正确性通过 → 记“本 toy/本规模 active 转正（含 seed 数）”，否则“未转正”。若未收敛，bench 结论仅 timing-only，不回答质量—时间权衡。**计时尽量独占**（确认无其它 GPU 进程）；若共享则 JSON/log 标注 shared-only、主结论不依赖它。输出 `early_exit_more_big_r25_bench.json/.log`。

### C4 — reduce-overhead / CUDA graph 绕过排查（可选）

- **根因线索（上轮 `early_exit_more_envdiag*.log`）**：`mode="reduce-overhead", dynamic=False` 编译时，Inductor 生成的 Triton 归约 kernel 走 `torch/_inductor/runtime/static_cuda_launcher.py:244 _StaticCudaLauncher._launch_kernel` 抛 `OverflowError: Python int too large to convert to C long`（autotune benchmark 内）。
- **绕过尝试（按序，记录每步）**：
  1. 环境变量 **`TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`**（禁用自定义 static launcher，回退 Triton 自带 launcher）+ `TORCHINDUCTOR_CACHE_DIR=C:\triton_cache\inductor`；对 s0 分别编译 `forward_full_fast` 与 `forward_active_v2`（`mode="reduce-overhead", dynamic=False`，B=64/128 各自静态输入 buffer），记录成功/异常、`cudagraph_used/skipped`、正确性（vs eager，≤1e-3、exit match≥0.99）。
  2. 若 1 仍失败：记录错误；可再试 `TORCHINDUCTOR_STRICT_STATIC_CUDA_LAUNCHER=0`、`torch._inductor.config.triton.cudagraph_trees=False`、`dynamic=True`（若 cudagraph 被跳过则不算 graph 证据）；不无限尝试（总时长控制 ~10 min）。
  3. 手动 `torch.cuda.CUDAGraph` 仅对 full 静态图有效（上轮已测）；**不对 active 做静态捕获假图**（退出形状 data-dependent）；若 1 成功，则 RO 变体按 E1 流程对 3 seeds×B64/128 复测（新输出 `early_exit_more_graph_r25.json`），判据同 E1：3 seeds 同一 B 全部 best active < best full 才支持 H1；否则记录仍不转正。
- **判定**：若成功绕过且 RO active 通过正确性 → 给真 CUDA-graph active 计时与结论；若无法绕过/仍跳过/编译失败 → 明确记录“本环境 reduce-overhead 仍被 static launcher 阻塞/跳过，未得到 active graph 结果”，不把 fallback 或手动 full 图冒充 active graph。计时需独占。

### 顺序与预算（预注册）

1. **C1**（独占优先；当前 06:30 GPU idle 891MB/0%）：配置扫描 + 3 seeds 正确性/端到端 ≈ 5–8 min。
2. **C2**（单独进程；可与 RL Qwen 共享但 used≤10GB；不与我方它任务并行）：seed0 4800 步 ≈ 9–15 min（若共享变慢，闸门 25 min 外推/30 min 硬墙）；收敛才加 seed1（≈ 再 9–15 min）。
3. **C3**：载入 r25 ckpt，质量/FLOPs/计时 ≈ 3–6 min；需要独占时先确认/等 lead 放行；共享则标 shared。
4. **C4**：环境绕过测试 ≈ 2–5 min；成功则 E1 复测 ≈ 2–3 min（独占）。
每项完成即回报 Lead 并落盘 JSON/log；结果追加于本节之后（分项 C1–C4）。

### C1 结果（Round 25，共享 GPU 初测）— **Triton kernel 已修复（launch + 数值正确性全过），但未带来端到端加速；独占复核见后文 C1 独占结果**

> 运行时间：2026-12-23 06:33–06:36。**GPU 非独占**：RL 的 Qwen 进程同时运行（`nvidia-smi` 约 4.6–5.2GB used、81–82% util；4 个 python GPU 进程）。因此本轮 **kernel 级与端到端时间均为 shared-GPU 污染值，仅作方向参考，不作最终计时结论**；正确性不受影响。独占窗口将重跑 `--stage all`（写回 `early_exit_more_triton_r25.json`），shared 结果已存档 `early_exit_more_triton_r25_shared.json` / `early_exit_more_triton_r25_shared_run.log`。旧失败 JSON 已归档 `early_exit_more_triton_attempt1_sharedmem_fail.json/.log`。

**1) 配置扫描（`--stage tune`，`early_exit_more_triton_tune.json` / `.log`；s0 模型，shared GPU）**

- 候选 8 个 `(BM,BFF,warps,stages)` **全部通过** kernel_check（17 个 na：0,1,7,15,16,17,31,32,33,63,64,65,127,128,129,257,513；fp32 max|Δ| 全部 **6.68e-06** ≤1e-3、finite、shape ok）——说明上次 `OutOfResources(102400,101376)` 确由 launch 配置 shared memory 超限造成，降低 BM/BFF/stages 即可修复。
- kernel 级主指标（na∈{1024,2048,4032,8064} 的 Triton 时间几何均值，shared GPU；越小越好）：
  `(16,32,4,2)=0.842 ms`（**选中**）、`(16,32,8,2)=0.924`、`(32,16,8,2)=0.973`、`(32,16,4,2)=0.984`、`(8,32,4,2)=1.055`、`(32,32,8,1)=1.120`、`(16,16,4,2)=0.874`、`(16,64,4,1)=9.334`（异常慢）。选择规则（预注册）按该几何均值选 **`(BLOCK_M=16, BLOCK_FF=32, num_warps=4, num_stages=2)`**，已设为 `early_exit_more_triton.py` 新默认。
- 但**与 PyTorch MLP 对比，Triton kernel 在真实 active 行数范围明显更慢**（同轮同卡 shared 计时）：na=1024 0.35 vs 0.12 ms；2048 0.66–0.68 vs 0.17 ms；4032 1.02 vs 0.26–0.27 ms；8064 2.07 vs 0.42–0.43 ms（**Triton 约慢 3–5×**）；仅很小 na（64/256）Triton 略快（0.34 vs 0.47–0.55 ms，但实际层几乎不会只有 64 行）。原因（结构性的，非调参能解）：本 kernel 每个 program 只处理 BM=16 行 active token，却要为每个 program 从全局内存重复读取整份 `W1[1024,256]` 与 `W2[256,1024]`（约 8 MB/program）——na 大时 program 数多，权重流量 ≈ #programs×8MB，严重 memory-bound；cuBLAS 的 PyTorch MLP 对 M 大时有权重复用。**这是 naive fused MLP kernel 的固有限制**；不是“Triton 不行”，但本实现确实未跑赢 cuBLAS。

**2) 端到端正确性（3 seeds，`--stage all --n_test 2000`，`early_exit_more_triton_r25.json`）**

- 全部 `status=valid`：kernel max|Δ| = 5.72e-6 / 1.10e-5 / 1.43e-5（tol 1e-3）；forward logits vs eager_active_v2 max|Δ| = 5.67e-5 / 9.54e-6 / 8.58e-6（tol 1e-3）；argmax 一致率 **1.000**；exit-layer 一致率 **1.000**；评估 acc ref/triton = **0.99964/0.99964、0.99984/0.99984、1.00000/1.00000**（完全一致）。→ **C1 的“kernel 可运行 + 数值/退出规则正确”已达成。**

**3) 端到端计时（shared-GPU 污染值，仅方向参考；3 seeds 均值 ms/seq）**

| 变体 | B64 | B128 |
|---|---:|---:|
| eager_full | 0.0892 | 0.0608 |
| eager_active_v2 | 0.6370 | 0.3456 |
| active_v2_triton（替换 MLP） | 0.6346 | 0.3686 |
| triton vs eager_active_v2 | **1.004×（≈持平）** | **0.938×（慢约 6.7%）** |
| triton vs eager_full | 0.141× | 0.165× |

- 实际 active 行数（B64/B128）：s0 `[4032,2137,448,448,…,448]` / `[8064,4278,896,896,…,896]`；s1/s2 `[4032,448,448,…]` / `[8064,896,896,…]`——即每层 MLP 的 na 是 896/4032/8064 等，正好落在 Triton 比 PyTorch 慢 3–5× 的区间；但 MLP 只占 active 总时间一小部分（attention/einsum/gather/scatter/exit 逻辑仍在），所以端到端只慢约 0（B64，含噪声）到 6.7%（B128）。
- **判定（暂定，等独占复核）**：C1 修复成功；单靠此 kernel **没有**把 active 提速，B128 方向为略慢；active 仍远慢于 full（~0.14–0.17×，shared 数字下 full 被拖慢更明显，实际 exclusive 上轮为 0.24–0.30×）。**无“端到端正向”证据**；待独占窗口重测（预期结论不变：naive kernel 慢于 cuBLAS MLP，无法翻转）。

### C2 结果（Round 25）— **4800 步仍未收敛（full 0.6792 < 0.95），且比 1600 步更差；seed1 跳过；按预注册停止加步/不调参**

> 运行：06:34:17 启动，单独进程；共享 GPU（RL 同时运行，启动时 ~5.2GB/82%，训练中 ~9.6–10.8GB/95%）。10 步烟测 85.5 ms/step → 外推 **411.5 s**（<1500 s 闸门）→ 继续；4800 步实际 **434.0 s**（~90.4 ms/step），final train loss **1.3937**；保存 **`exit_big_r25_s0.pt`**（126,474,753 B；31,604,324 params；不覆盖旧 `exit_big_s0.pt`）；`early_exit_more_big_r25_train.json/.log`。配置与预注册一致：from scratch，4800 步（cosine 周期 4800），d=512,L=10,d_ff=2048,heads=16,T=64，train 30k seed101 / test 2k seed202，bs128，lr 1.5e-3→1e-4，warmup100，wd.01，aux_w .5，clip1.0。

**test（2000，i=8..62）结果**

| 指标 | 1600 步（旧 `exit_big_s0.pt`） | **4800 步（`exit_big_r25_s0.pt`）** |
|---|---:|---:|
| full acc | 0.72823 | **0.67925** |
| full easy | 1.0000 | 0.99968 |
| full hard | 0.4464 | **0.3469** |
| proj@.5 acc (easy/hard) | 0.6235 (.9997/.2334) | **0.6219** (.9996/.2302) |
| proj@.5 avgL eval / all | 5.2266 / 5.83 | **5.395 / 5.977** |
| proj@.5 exit<last | 0.554 | 0.462 |
| proj@.7 / @.9 acc | .6223 / .6223 | .6218 / .6218 |
| final train loss | 1.3109 | 1.3937 |
| quality_status | not_converged | **not_converged** |

- per-layer full acc（0→9 层）：`layer_all = [.608,.611,.615,.616,.617,.618,.632,.647,.666,.679]`；`layer_hard = [.203,.209,.216,.217,.220,.223,.251,.280,.319,.347]` → 全程欠拟合、深层仅有小幅提升；easy 已 99.97% 学会，**hard 规则是主要失败项**。
- **未收敛 → 按预注册自动跳过 seed1**（`skipped_seeds=[{seed:1, reason:"seed0 quality_status=not_converged (needs converged, full_acc>=0.95)"}]`；n_trained=1）；**未再调参/加步**（4800 已在上限 3000–5000 内）。**结论：在 31.6M/同配方下，把训练从 1600 延长到 4800 步并未实现收敛，反而 full 0.728→0.679、hard .446→.347 变差**——这不是“步数不够”的简单问题（更长的高 lr 平台+不同退火时点使优化更差/欠拟合）；**E2 的“计算更主导时 active 能否转正”仍不能作质量结论**；C3 仅对该未收敛 checkpoint 做 timing-only（并标 `quality_status=not_converged`）。不把“容量/任务上限”说死：仅记录本配方/本预算（≤4800 步、bs128、lr1.5e-3 cosine）未收敛；进一步需不同优化配方/更大容量，属预注册范围外，未做。

### C1 独占复核结果（Round 25，2026-12-23 07:04:4x–07:05，独占窗口 20.9 s；**最终** `early_exit_more_triton_r25.json` / `early_exit_more_triton_r25.log`）

> 窗口开始前 `nvidia-smi`：897 MiB / 0% / 无 python 进程（Lead 确认独占）；C1 结束后 904 MiB / 3%。shared 版已存档 `early_exit_more_triton_r25_shared.json` / `..._shared_run.log`；以下是**独占清洁计时**（1024 seqs/rep、5 reps、交错、median；3 seeds 均值，括号为 min–max）。

**正确性（3 seeds，全部 valid）**：kernel max|Δ| **5.722e-6 / 1.097e-5 / 1.431e-5**（tol 1e-3）；forward logits vs eager_active_v2 max|Δ| **5.674e-5 / 9.537e-6 / 8.583e-6**；argmax 一致率 **1.000**；exit-layer 一致率 **1.000**；eval acc ref/triton **完全相同**（.99964/.99984/1.00000）。→ **C1 修复目标（launch + 数值/退出正确）达成**。

| 变体（ms/seq） | B64 均值 (min–max) | B128 均值 (min–max) |
|---|---:|---:|
| eager_full | **0.0705** (.0704–.0706) | **0.0485** (.0484–.0487) |
| eager_active_v2 | 0.2665 (.2010–.3452) | 0.1506 (.1400–.1715) |
| **active_v2_triton** | **0.2479** (.2275–.2655) | **0.1739** (.1642–.1928) |
| triton / eager_active_v2（per-seed） | .726 / 1.048 / 1.132（**均值 .930×**，即均值快 7%，但 2/3 seeds 更慢；s0 的 eager_active_v2 计时异常高 .345，raw reps 0.216–0.386，噪声大） | **1.124 / 1.170 / 1.176（均值 1.155×，即 Triton 慢 12–18%；3/3 seeds 一致更慢）** |
| triton / eager_full | 3.516× 慢 | 3.582× 慢 |
| triton / best full（E1 的 compiled_full .0564/.0412） | 0.228× | 0.237× |

**kernel 级微基准（独占；triton ms vs PyTorch MLP ms，按 seed）**：na=448：`.281/.090, .281/.123, .282/.264`；na=896：`.283/.096, .283/.101, .284/.171`；na=2137：`.559/.142`；na=4032：`.839/.219, .840/.219, .842/.222`；na=4278：`1.104/.211`；na=8064：`1.670/.347, 1.671/.347, 1.675/.351`。→ 在实际活跃规模（na≥896）**Triton kernel 比 cuBLAS/PyTorch MLP 慢 2.6–4.8×**；na=448 也慢 1.1–3.1×。根因与预判一致：每 program 重读整份 W1/W2（≈8MB），na 大时 #programs 多→memory-bound；不是好的 GEMM 分块/权重复用设计。

**C1 判定**：修复成功、正确性全过；**端到端没有加速**：B128 3/3 seeds 慢 ~15.5%（均值）；B64 混杂（均值 −7% 由 s0 的 eager_active_v2 高噪声驱动；per-seed 2/3 更慢）；active 仍为 full 的 0.23–0.35×（无论 eager 还是 triton）。**结论：naive fused active-MLP Triton kernel 不改变早退出 wall-clock 负结果；“写过并跑通 kernel”≠“加速”。**

### C3 结果（Round 25，07:05:1x–07:05:47 独占 48.3 s）— **E2 31.6M timing-only（4800 步未收敛 ckpt）：active 仍 0.24–0.27× full；FLOPs −33.6%；不作质量结论**

> 运行于同一独占窗口（GPU 904MiB/3% 前后无其它进程/仅本任务）；输出 `early_exit_more_big_r25_bench.json` / `.log`。对象：`exit_big_r25_s0.pt`（`--ckpt_tag r25 --weights auto`，31,604,324 参数；仅 seed0 存在 → 只 bench seed0；`weight_source=trained`、**`quality_status=not_converged`、`quality_valid_for_tradeoff=False`**）。

**1) 质量（test 2000；与 C2 训练评估一致）**：full_acc **0.67925**（easy .99968 / hard .34694）；layer_all `[.608,.611,.615,.616,.617,.618,.632,.647,.666,.679]`、layer_hard `[.203,.209,.216,.217,.220,.223,.251,.280,.319,.347]`。proj@.5 acc **0.6219**（easy .9996 / hard .2302；比 full **−5.73pp**，远超 0.5pp 边距）；avgL eval **5.395** / all 5.977；exit<last .462；@.7 acc .6218（avgL 5.419）；@.9 acc .6218（avgL 5.423）。**dense 对拍**（n=128，`forward_early(proj)` vs `forward_active_v2`）：logits max|Δ| **9.97e-5**、exit-layer 1.0000、eval acc 差 0.0000、avgL 差 0.0000 → active_v2 质量口径正确。

**2) FLOPs（FlopCounterMode，B=64、thr=.5；matmul/SDPA only）**：full **4045.55 MFLOPs/seq**；active_base **2685.30**；active_v2 **2685.30**；ratio **0.6638**（**−33.62%**）；token-layer ratio .5971；avgL all 5.971 / eval 5.388；exit<last .4645；exit-KV 投影 **253.81 次/seq**（batch 64 共 16,244）。→ 因模型未收敛、平均只在 5.4 层退出（且 attention 仍 attend 全 T、exit head/KV 投影仍在），FLOPs 仅省 1/3，远小于 #5d 的 −64~−67%。

**3) 墙钟（独占；ms/seq）**

| 变体 | B=1 | B=32 | B=128 |
|---|---:|---:|---:|
| eager_full | **2.8770** | **0.2069** | **0.1565** |
| eager_active（#5c base） | 11.8603 | 0.7861 | 0.6168 |
| eager_active_v2 | 12.7877 | 0.7802 | 0.6142 |
| compiled_active_v2（default dynamic=True，正确性通过） | 12.5411 | **0.7595** | **0.6111** |
| compiled_full（default） | 未计时（被正确性门剔除） | 未计时 | 未计时 |
| **best active vs best full → speedup** | eager_active **11.860 / 2.877 = 0.2426×**（慢 4.12×） | compiled_active_v2 **.7595/.2069 = 0.2724×**（慢 3.67×） | compiled_active_v2 **.6111/.1565 = 0.2561×**（慢 3.90×） |
| 峰值 `max_memory_allocated`（MiB） | full 254.7；active 278.6–278.8 | full 293.1；active 1053.5–1061.4（≈3.6×） | full 410.9；active 3451.7–3483.7（**≈8.4×**） |

**compiled 变体说明**：`compiled_full` 编译成功（9.175 s）但被预注册正确性门**剔除**：vs eager_full logits max|Δ|=**3.86e-3** >1e-3（mean|Δ| 2.97e-6、argmax 一致率 1.0、eval acc 完全相同 .67791）；属数值精度门（可能融合/重排）非 argmax 错误。`compiled_active_v2`（编译 1.384 s）**有效**：vs eager_active_v2 max|Δ|=9.99e-5、argmax 1.0、exit-layer 1.0、eval acc .62287 对 .62287、avgL 一致。**注**：compiled_full 未计入 best full；若其更快，只会让 best_full 更小、active speedup 更低（对 active 更不利），故不改变“active 仍慢 ~4×”方向；但“compiled full 在 31.6M 上的具体耗时”本轮未测（被门剔除）。

**C3 判定**：**timing-only**（模型未收敛，proj@.5 比 full 低 5.73pp，不满足 0.5pp；不回答质量—时间权衡、也不回答“计算主导时转正”）。事实：31.6M、非收敛、平均 5.4 层退出 → FLOPs −33.6%，wall-clock active **0.24–0.27×（慢 3.7–4.1×）**；default compiled active 小幅改善（B32/B128 为最快 active）但仍远慢于 full；B=1 active 约 4× 慢。与 E1 7.94M 的 0.23–0.30× 同量级——**仅就本实现与本（未收敛）模型：放大 4× 参数/FLOPs 仍未让 active 变快**；因质量不达标，不能外推为“收敛模型上也不转正”。

### C4 结果（Round 25）— **无法绕过：static launcher OverflowError ↔ 关闭后 Triton metadata `cluster_dims` 不兼容；未得到 active CUDA graph 结果**

> 预注册：先试 `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` 关闭 Inductor 自编译 static CUDA launcher；失败则 `trees-off` 等；无有效结果则记录失败。运行：07:06:0x（仍在独占窗口，GPU 904MiB/0–3%）；`early_exit_more_c4_probe.py --mode static-off --B 128`（s0，full+active，`mode="reduce-overhead", dynamic=False`），`early_exit_more_c4_probe.json/.log`。

1. **尝试 A — `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`（probe 确认 `ind_cfg.use_static_cuda_launcher=False`、`TORCHINDUCTOR_CACHE_DIR=C:\triton_cache\inductor`）**：
   - `full`：compile **ok=False**（3.006 s）→ `InductorError("AttributeError: 'KernelMetadata' object has no attribute 'cluster_dims'")`；
   - `active`：compile **ok=False**（0.6 s）→ 同一错误；
   - traceback 定位：`torch/_inductor/runtime/triton_heuristics.py:1757` `make_launcher()`：`(binary.metadata.num_ctas, *binary.metadata.cluster_dims)`；在加载 Inductor 生成模块并 precompile Triton kernel 时（如 `triton_per_fused_add_mean_mul_pow_rsqrt_0`）发生。即 **torch 2.9.1+cu128 期望 Triton `KernelMetadata.cluster_dims`，而 triton-windows 3.9.0.post30 的 metadata 没有该字段** → 关闭 static launcher 后落入另一处版本不兼容，仍无法编译。
2. **尝试 B — `trees-off`（`cudagraph_trees=False`）**：(i) static launcher 开时，上一轮 `early_exit_more_envdiag2.log` 已实测 `ind_cfg.triton.cudagraph_trees=False` 仍报原 `OverflowError`；(ii) static launcher 关时，本轮 `run_r25_exclusive.ps1` 的 trees-off 步骤在 probe 自身读取配置属性时崩溃（`triton.use_static_cuda_launcher` 应为顶层 `use_static_cuda_launcher`；已修复），**修复后按 Lead 指示释放窗口、未重跑 trees-off**。因 `cluster_dims` 错误发生在 Triton 预编译（与 cudagraph trees 无关），预期同样失败，但**未独立验证**——如实记为未测。
3. **未尝试**：`dynamic=True`+reduce-overhead（无窗口）、unwrap/patch `KernelMetadata.cluster_dims`、手写静态 active graph（dynamically-shaped exits 不适配；不做假图）。
4. **已有的正/负证据**：手写 `torch.cuda.CUDAGraph` 对 **full**（静态形状）可捕获/重放且正确（上一轮 E1：B64 0.0631、B128 0.0452 ms/seq，仍慢于 default compiled full .0564/.0412）；**active** 无任何 CUDA graph 计时（reduce-overhead 两条路径均编译失败）。

**C4 判定**：**本环境（RTX 5080 + Windows + torch 2.9.1+cu128 + triton-windows 3.9.0.post30）reduce-overhead 无法绕过**：默认 static launcher → `_StaticCudaLauncher._launch_kernel` 的 `OverflowError: Python int too large to convert to C long`；关闭 static launcher → `KernelMetadata.cluster_dims` AttributeError。**没有 active CUDA graph 的加速/不加速结论**；需兼容的 torch/Triton 版本或上游修复后才可测。止损结论不变；不把 fallback/default compiled 或手动 full 图冒充 active graph。

### Round 25 最终判定（C1–C4）

- **C1**：修复成功（launch + kernel 数值 + 3-seed forward/退出正确）；**性能负**：kernel 微基准比 cuBLAS MLP 慢 2.6–4.8×（na≥896）；独占端到端 B128 慢 **15.5%**（3/3 seeds），B64 混杂/均值 −7%（噪声）；active 仍 0.23–0.35× full。naive fused MLP 受重复权重读取 memory-bound 限制，不是“Triton 不可行”的定论；改进需真正分块/复用权重的 GEMM（或融合 attention+MLP+exit 的完整 kernel），属后续工程。
- **C2**：4800 步（cosine 4800）**仍未收敛**（full **.6792** / hard **.3469**；比 1600 步 .7282 / .4464 更差），seed1 跳过；**不能回答 31.6M 上 active 是否转正**；记录“本配方在 ≤4800 步/bs128/lr1.5e-3 下未收敛；延长时间窗反而更差”，不调参、不宣称任务容量上限。
- **C3**：未收敛 ckpt 的 **timing-only**：FLOPs **−33.6%**（full 4045.55 → active 2685.30 MFLOPs/seq），但 wall-clock active **0.24–0.27×**（B1 0.243、B32 0.272、B128 0.256；慢 3.7–4.1×）；default compiled active 是最快 active（B32/B128）；compiled full 被数值门剔除（未计时）；active 峰值显存最高 ≈8.4× full；proj@.5 比 full 低 5.73pp → 仅 timing-only，**不作质量/转正结论**。
- **C4**：无法绕过；`reduce-overhead` 在本机仍无 active 结果；仅手动 full CUDA graph 可用且不优于 compiled full。
- **总**：#5d 止损维持；R25 没找到任何让 active wall-clock 快过 full 的证据（E1 0.23–0.30×；C1 0.23–0.35×；C3 0.24–0.27×），**且新识别出硬件无关的两条工程阻塞**（Triton naive MLP 带宽瓶颈；torch/Triton Windows 版本不兼容导致 reduce-overhead 不可用）与**训练收敛失败**（31.6M 同配方 1600/4800 步均 far from 0.95）。所有结论限本 toy/合成任务/本实现/本机环境。
- **耗时**：06:33 预注册 → C1 shared（06:33–06:36）→ C2（06:34–06:42，434 s）→ 等独占 → 独占窗口（07:04:32 起：C1 20.9 s、C3 48.3 s、C4 probe 两次 ~few s）→ 07:06:20 前我方 GPU 进程全部结束并释放（无残留；07:07 后出现的 python 为其它 runner）；07:07–07:1x CPU 汇总写入。

### C4 补充（Round 25 后续，2026-12-23 07:20–07:55）— **绕过成功：static launcher off + `cluster_dims` monkeypatch；真 active CUDA graph 已跑通且正确，但仍不转正（0.26–0.27×）**

> 本节**更新/取代**上文“C4 无法绕过”的结论（原预注册 C4 内容未改；初始尝试记录保留在 C4 结果）。背景：`KernelMetadata.cluster_dims` 缺失只是关闭 static launcher 后的 Triton metadata API 不兼容；补上该字段后 non-static 路径即可工作。

**1) 绕过方法（运行时、不改 site-packages/已有文件）**
- env `TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`（回退 Triton 自带 launcher，避开 `_StaticCudaLauncher._launch_kernel` 的 OverflowError）+ 在 `triton.compiler.compiler.CompiledKernel.__init__` 包一层：构造后将 `cluster_dims=(1,1,1)` 设为该 metadata namedtuple 类的类属性（torch 2.9.1 的 `triton_heuristics.make_launcher` 访问 `binary.metadata.cluster_dims`；`num_ctas=1`，sm_120 无 cluster，`(1,1,1)` 语义正确）。
- 实现：`early_exit_more_c4_probe.py --mode static-off-patch`（probe）；`early_exit_more_graph.py` 在 env `R25_PATCH_CLUSTER_DIMS=1` 时启用同一 patch（默认不启用，原 E1 行为不变）；`early_exit_more_c4_probe.py --mode static-off-patch` 在 `early_exit_more_c4_probe_patch.json/.log` 记录。
- 第一次验证（共享 GPU、非计时；07:20）：probe s0 B128：full RO compile ok 4.234 s、`cudagraph_used=True skipped=False`、valid（max|Δ|=2.17e-5、acc 1.000=ref）；active RO compile ok 2.081 s、`cudagraph_used=True skipped=False`、valid（max|Δ|=4.39e-5、exit-match 1.0、acc .99968=ref）；shared 粗测 .0552/.6704 ms/seq 仅参考（active 触发 `recompile_limit (8)` 警告：活跃序列数随层变化 → 多 shape 重编译）。**这是首次真正执行 active CUDA graph 并通过正确性。**

**2) 独占 E1 复测（`R25_PATCH_CLUSTER_DIMS=1 TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0`；`early_exit_more_graph_r25.json/.log`；3 seeds × B64/128；07:54:09–07:55:17 独占，跑前 GPU 897 MiB/0% 无 python；约 70 s）**

- **全部 RO 变体编译成功、真实使用 CUDA graph、正确性 valid**（`cudagraph_used=True, cudagraph_skipped=False`；`cudagraph_or_error` 诊断 `raised=False`）：
  - full RO：B64 max|Δ| **2.05e-5 / 1.24e-5 / 1.43e-5**；B128 **2.17e-5 / 1.63e-5 / 6.33e-6**；argmax 1.0、acc 1.000 全过。
  - active RO：B64 max|Δ| **4.67e-5 / 3.05e-5 / 1.62e-5**；B128 **0.0 / 0.0 / 0.0**；argmax 1.0、**exit-layer 一致率 1.0**、eval acc 与 eager 一致（.99964/.99984/1.000）。
  - 编译耗时：full RO 首次 2.55 s（s0 B64；B128 0.43 s）；active RO 首次 1.16 s（B64；B128 0.36 s）；s1/s2 命中缓存 ≤0.14 s。
- **墙钟（独占；3-seed 均值 ms/seq；per-seed 见 JSON）**

| 变体（本轮同 env：static-off + patch） | B=64 mean（3 seeds） | B=128 mean（3 seeds） |
|---|---:|---:|
| eager_full | .0701 | .0486 |
| eager_active（token） | .2047 | .1673 |
| eager_active_v2（token） | .2109 | .1675 |
| compiled_full（default，非 graph） | .0559 | .0413 |
| compiled_active（default，非 graph） | .2865 | .1490 |
| 手写 `cuda_graph_full`（输入 copy+replay） | .0633 | .0453 |
| **`compiled_full_reduce_overhead`（真 CUDA graph）** | **.0526**（.0524/.0524/.0530） | **.0397**（.0397/.0397/.0398） |
| **`compiled_active_reduce_overhead`（真 CUDA graph）** | **.3008**（.316/.223/.364） | **.1494**（.1606/.1435/.1441） |

- **Full RO** 成为最快 full：B64 比 compiled_full 快 ~5.9%、比 eager_full 快 ~25%；B128 比 compiled_full 快 ~3.9%、比 eager_full 快 ~18%。
- **Active RO 无收益**：B64 均值 .3008，慢于 eager_active .2047 与 compiled_active .2865（s0 log 出现 `recompile_limit (8)`：layer0 期望 4032 行、实际 2154 行等活跃形状变化引发重编译；active 的 data-dependent 活跃 batch 大小使 CUDA graph 需按形状重录/重编译，开销抵消收益）；B128 均值 .1494 ≈ compiled_active .1490（.1586/.1471/.1415 vs .1606/.1435/.1441），略快于 eager_active .1673，但仅与 default compiled 持平，仍为 full RO 的 ~3.76×。
- **best active vs best full（同 run；best full 均为 compiled_full_reduce_overhead）**：
  - B64：best active = eager_active .2171/.1993/.1976（graph active 不是最优）；speedup **.241/.263/.268 → 均值 0.257×**（min .241–max .268）；`any_active_faster=False`。
  - B128：best active = eager_active s0 .1571、graph active s1 .1435、eager_active s2 .1386；speedup **.253/.277/.287 → 均值 0.272×**（min .253–max .287）；`any_active_faster=False`。
  - 仅看 graph-active 变体 vs best full：B64 mean **0.182×**（.146–.235）；B128 mean **0.267×**（.247–.277）。
- **峰值显存（`max_memory_allocated`，MiB）**：B64 full RO 42.3–60.2 vs active RO 837.2–855.6；B128 full RO 60.3–60.4 vs active RO 1659.9–1660.0（active ~27× full RO）。full RO 峰值比 eager/compiled full 更低（cudagraph 池复用）。

**C4 更新判定**：**绕过成功 → 真 active CUDA graph 已实测且正确**；但结果仍**不支持 H1**：即便有可用的 CUDA graph，active 在 B64 更慢、B128 仅与 default compiled 持平，**best active 仍为 best full 的 0.25–0.29×（慢 3.5–4.0×）**；full graph 只给 full 带来 ~4–6% 增益（相对 compiled_full）→ 反而拉大差距。止损结论维持，且证据比“编译失败”更强：**在本实现/本机，active 的 data-dependent 形状重编译与物化开销使 CUDA graph 无法兑现**。`trees-off` / `dynamic-true` 因 patch 路已成功未再尝试（记录为未做）；patch 属版本兼容 workaround（torch 2.9.1+cu128 vs triton-windows 3.9.0.post30），不外推到其它版本/任务。

### Round 25 最终判定（更新，含 C4 补充）

- **C1**：修复成功、正确性全过；性能负（kernel 慢 cuBLAS MLP 2.6–4.8×；B128 端到端慢 15.5%）。→ 单 naive fused MLP 不足。
- **C2**：4800 步仍不收敛（full .6792 < 1600 步 .7282）；seed1 跳过；未调参。→ 计算主导下 active 是否转正仍无质量结论。
- **C3**：timing-only：31.6M 未收敛 ckpt FLOPs −33.6%，active 0.24–0.27× full（慢 3.7–4.1×）；compiled_full 被数值门剔除；质量损失 5.73pp。
- **C4**（更新）：绕过成功（static-off + `cluster_dims` patch）→ 真 active CUDA graph 跑通且正确；但 active RO 仍 **0.26–0.27×** best full（B64 .3008 慢、B128 .1494 仅持平 compiled_active），H1 不支持；full RO 最快 full（.0526/.0397）进一步拉大相对差距。trees-off/dynamic-true 未试。
- **总**：在 **token-level active / 更大模型 / 手写 kernel / CUDA graph** 四条路上，本轮仍**没有任何 active wall-clock 快过 full 的证据**（E1 0.23–0.30×；C1 0.23–0.35×；C3 0.24–0.27×；C4 0.26–0.27×），止损维持；同时识别并验证了环境 workaround（C4）与两类限制（naive kernel 带宽；31.6M 同配方不收敛）。**独立新项 5-06 序列级早退**（见 `early_exit_seqlvl.md`）则在本 toy 上**转正**（3 seeds，B1/32/128 均值 1.63×/1.84×/3.60× 快于 best full，FLOPs −86.6%，质量损失 +0.12pp，峰值显存≈full）；两者粒度不同、结论不同，不互相覆盖：**token-level 止损不变；sequence-level 是本 toy/本实现下的正结果，不能外推真实 LLM**。
- **R25 耗时/释放**：06:33 预注册 → C1/C2（06:33–06:42）→ C4 patch probe 共享验证（07:20，~15 s）→ 独占短槽 07:52:53–07:55:17（5-06 bench ~20 s + C4 E1 R25 ~70 s；跑前/后 GPU 891/897 MiB、0%、无我方 python 进程）→ 07:56–08:0x CPU 写报告；无残留 GPU 进程。

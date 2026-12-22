# 实验 #5e：早退出止损后的定向复测（reduce-overhead / CUDA graph、31.6M 放大、val 校准；可选专用 kernel）

> **运行状态（2026-12-22 23:17 更新，运行后追加；预注册正文未改）**：独占 GPU 窗口内已完成 **E1（最终，3 seeds × B64/128）→ E4（3 seeds）→ E3（失败，未验证）**；**E2 train** 已于 22:49–22:51 共享 GPU 阶段落盘（seed0 未收敛）；**E2 bench 按 Lead 23:16 指示在启动后立即停止、未运行**（无 JSON/计时）。结果见 **§4**。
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

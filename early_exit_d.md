# 实验 #5d：更大模型 + 优化 kernel 后，早退出能否换来真实耗时下降？——**止损线触发，停止该线**

> 2026-12-22。用户外评指定唯一优先实验：早退出是目前唯一实测降 FLOPs 的路线，需验证“更大模型 + 优化 kernel”能否转成端到端耗时下降；并预先设定止损线。  
> **止损线（跑前写定）**：在更大模型（T=64, L=10, d=256）上，用优化的 active-only 实现 + `torch.compile`，若**最优早退出延迟仍不低于完整模型（speedup ≤ 1.0）**、且质量保持在 full ±0.5pp 内，则**停止早退出线**。  
> 结果：**触发止损线 → 停止 #5 线**。FLOPs 降到 33–36%，但最优早退出 wall-clock 仍比 full 慢约 **3–4×**（speedup 0.26–0.34×）。

## 0. 一句话

- **更大模型/T 确实做出**：T=64、L=10、d=256、d_ff=1024、8 heads，7.94M 参数（#5 原模型 0.45M 的约 17.6×；T=20→64）；3 seeds×1600 步；full **1.000**；早退出 proj@.5 **.9996 / .9998 / 1.000**（质量 −0.00~−0.04pp，满足质量判据）；evaluated positions 平均只用 **1.46 / 1.00 / 1.00 层（of 10）**，所有位置 2.42 / 2.00 / 2.00 层；88.9% tokens 在最后一层前退出。
- **FLOPs 真降**：FlopCounterMode 实测 full **1031.87 MFLOPs/seq** → active **375.5**（s0，**36.4%**）或 **339.1**（s1/s2，**32.9%**）→ **−64% ~ −67% FLOPs**（#5 原模型只 −32~−39%）。
- **但 wall-clock 仍不降**（3 seeds；active 优化版，B=1…128）：
  - B=1：full 3.034 → active **10.903 ms/seq**（**0.28×**，慢 3.6×）
  - B=16：0.159 → **0.728**（0.22×）
  - B=32：0.119 → **0.434**（0.27×）
  - B=64：0.075 → **0.234**（0.32×）
  - B=128：0.053 → **0.169**（0.32×）
- **优化 kernel 尝试**：
  - active-v2（维护 active/exited 列表、预分配 K/V、去掉 `.any()` sync、exit head 只算 active）基本无提升；质量与 base active 完全一致。
  - 安装 `triton-windows 3.9.0.post30` 后 `torch.compile` 可用（需设 `TRITON_CACHE_DIR=C:\triton_cache` 等绕过 Windows 非 UTF-8 环境路径）；**compiled_full 变快**（B128 0.050→**0.043** ms/seq），但 **compiled_active 与 eager active 相近**（0.156–0.162；graph break/data-dependent 控制流/索引开销仍在）。
  - 最优早退出 vs 最优 full（取 eager/compiled 最好）：**speedup 0.26–0.30×**（慢 3.3–3.8×）→ **触发止损线**。
- **决定：停止早退出线（#5d 不为继续优化）**。结论限定为：**在这套 PyTorch 实现和 7.94M/T=64 规模下，早退出即使 FLOPs 真降 64–67%，也没有省下实际时间（反而慢 3–4×）**；要兑现需专用 fused/sparse kernel（Triton/CUDA，逐 token 退出且无 Python 层调度），本实验未实现，按止损线停止投入。  
- **任务/规模限制（必须同时说明）**：full 准确率 1.000（easy/hard 全 1.0），evaluated 位置平均仅 1.00–1.46 层（s1/s2 全部第一层退出），88.9% tokens 早于最后一层退出——**任务太简单、模型太小（7.94M）**，因此本结果**不能外推到真实 LLM**；止损线是在本实现/本规模下的合理停止决定，不等于早退出在真实 LLM + 专用 kernel 下不可行。

## 1. 模型与训练（3 seeds）

- 任务同 #5：`x[0..7]` random；i=7..T-2：easy(i even) `x[i+1]=x[i]+1`，hard(i odd) `x[i+1]=x[i-5]+x[i-7]` mod10；评估 target positions i=8..T-2（T=64 → 55 个位置，27 easy / 28 hard）。
- 模型：`EarlyExitLM`（`early_exit.py`）：T=64，L=10，d=256，n_hands=8，d_ff=1024；7,937,892 params；每层 exit head；训练 CE(final)+0.5×mean_exit_ce；AdamW lr1.5e-3 cosine，bs128，1600 步，3 seeds（0,1,2）；每 seed ~42–43s。
- 检查点：`exit_scaled_s{0,1,2}.pt`；评估 chunked（避免 [L,B,T,D] 大 hidden 堆叠导致显存缓存占满）。
- 3 seeds 结果：

| seed | full acc | easy/hard | proj@.5 acc (easy/hard) | avgL eval /10 | avgL all /10 | exit<last |
|---:|---:|---|---:|---:|---:|---:|
| 0 | 1.000 | 1.0 / 1.0 | .9996 (.9993 hard) | 1.46 | 2.42 | .889 |
| 1 | 1.000 | 1.0 / 1.0 | .9998 (.9997 hard) | 1.00 | 2.00 | .889 |
| 2 | 1.000 | 1.0 / 1.0 | 1.000 (1.000) | 1.00 | 2.00 | .889 |

（thr .7/.9 质量更高/相同；thr .5 是计算最少、质量仍在 .5pp 内的点，作为主延迟设置。）

## 2. FLOPs（FlopCounterMode，batch=64，T=63 input）

| seed | full MFLOPs/seq | active MFLOPs/seq | active/full | token-layer ratio | exit KV projects |
|---:|---:|---:|---:|---:|---:|
| 0 | 1031.87 | 375.5 | **0.364** | 0.242 | 30,567 |
| 1 | 1031.87 | 339.1 | **0.329** | 0.200 | 32,256 |
| 2 | 1031.87 | 339.1 | **0.329** | 0.200 | 32,256 |

→ **FLOPs 降 63.6% / 67.1%**（对比 #5 原模型 17.9→11.0–12.1 MFLOPs，−32~−39%）。

## 3. 端到端延迟（3 seeds，ms/seq；normalized per sequence）

**a) 公平 full 基线**：`forward_full_fast` = 标准全深度 forward，只算最后一层 head（不算中间 exit heads）。
**b) 早退出**：`forward_active_batched`（active-only：只对未退出 token 做 Q/K/V/O/MLP；exit 后仅用其 exit hidden 做 K/V proj；exit head 只对 active 计算；eager PyTorch）。

| B | full（3 seeds 均值） | active（3 seeds 均值） | speedup active/full | 慢多少 |
|---:|---:|---:|---:|---:|
| 1 | 3.034 | **10.903** | **0.278×** | 3.6× |
| 16 | 0.159 | **0.728** | **0.218×** | 4.6× |
| 32 | 0.119 | **0.434** | **0.274×** | 3.6× |
| 64 | 0.075 | **0.234** | **0.320×** | 3.1× |
| 128 | 0.053 | **0.169** | **0.315×** | 3.2× |

（B=1/16 用 128 序列 1 rep（长序列 B1 成本高）；B=32/64/128 用 1024 序列、5 reps、full/active 交替；RTX 5080。）

**c) kernel 优化尝试（active-v2 + torch.compile，3 seeds，B64/B128）**

- active-v2：维护 active/exited 索引列表、预分配 `k_full/v_full`、去掉 `if newly.any()`/`.any()` 同步、exit head 仅 active；质量与 base active 完全相同（.9997/.9999/1.0）。延迟：eager_active_v2 ≈ eager_active（无实质提升；见 `early_exit_d_compile*.json`）。
- `torch.compile(dynamic=True)`（Triton 环境修复后可用）：
  - **compiled_full**：B128 **0.042–0.043 ms/seq**（比 eager full 0.050–0.053 快 ~15–18%）；B64 0.057–0.062 vs 0.070–0.077。
  - **compiled_active**：B128 **0.156–0.162**、B64 0.229–0.277 ms/seq（与 eager active 0.144–0.164 同量级，无加速；data-dependent 退出控制流/索引使 compile 收益很小）。
  - 最优早退出（min over eager/v2/compiled）vs 最优 full（min eager/compiled）：B64/B128 **speedup 0.23–0.30×**（慢 3.3–4.3×）。
- 结论：**即使放大模型 + active-v2 + torch.compile，早退出 wall-clock 仍显著慢于 full → 止损线触发。**

**d) 为什么 FLOPs −65% 却不快（诊断）**
- active-only 每层需要 `nonzero`/索引（同步）、gather/scatter `[na,T,H,hd]` 的 K/V、`einsum` attention 仍对全部 T 个 key 计算、`softmax/mask`、在新形状上调用多个小 kernel；10 层 Python 调度 + 数据依赖退出判定；GPU 在 B≤128 时严重 underutilized。
- full 基线是连续 dense + SDPA +（compiled 后）融合 kernel；GPU 对 dense 更友好。active 的 token-layer 虽只有 20–24%，但 **active 路径的 kernel 启动/物化/同步开销 > 节省的 64–67% 计算**。只有在专用 fused/sparse kernel（无 Python 循环、按 active 紧凑张量直接算 attention+MLP，或 CUDA graph）下才可能兑现；本实验未实现，按止损线不再投入。

## 4. 三问

1. **旋钮**：缩放（T=20→64、d=96→256、L=6→10、参数 0.45M→7.94M）；退出阈值（.5/.7/.9）；KV `proj` 规则；active 实现（#5b B=1 / #5c batched / 本轮 v2+compile）。
2. **真省算力？** **FLOPs：是，−64~−67%**（实测计数器）；**end-to-end wall-clock：否，反而慢 3–4×**（B=1…128；best optimized speedup 0.26–0.34×）。训练时间：3 seeds ~42–43s/seed（正常）。
3. **下游信息**：full 1.0；proj@.5 **.9996–1.000**（−0.00~−0.04pp，在 0.5pp 质量判据内）；easy 100%；hard .9994–1.0。质量保住，但**质量×时间 trade-off 不成立**（省 FLOPs 但更慢）。仅合成 pattern 任务；阈值未做 val 校准。

## 5. 止损线结论与后续

- **止损线条件**：最优优化早退出（eager/v2/compile）延迟不低于 full（speedup ≤1.0）且质量在 ±0.5pp 内 → 实际：质量满足，speedup **0.26–0.34×**（全部 <1）→ **条件触发**。
- **执行：停止早退出线（不再投入 #5d 的 kernel 工程）**；后续若要重启，唯一合理路径是**从头写 fused/sparse Triton/CUDA kernel + CUDA graph**（或换到 sequence-level/batch-level 早退，但本任务每序列含 easy+hard，序列级收益有限），且需在更大模型/更长生成上证明；当前证据不支持继续。
- #5 最终结论：**早退出的 FLOPs 收益是真，但在本 PyTorch 实现下无 wall-clock 收益；放大模型 + active-v2 + torch.compile 仍未改变；止损。**

## 6. 限制

- 合成 LM（T=64，L=10，d=256，7.94M 参数；55 个评估目标）；teacher-forced 全位置前向，不是自回归 KV-cache 生成；无真实 LM/更长久生成；3 seeds；RTX 5080 + PyTorch 2.9.1+cu128 + triton-windows 3.9.0.post30；`torch.compile` 只测了 B64/B128 前向（dynamic=True，未 compile 整个 generation/训练）；未写自定义 Triton/CUDA kernel（本止损线正是因 torch.compile 不够而停止）；B1/16 计时样本 128 seqs，B32/64/128 用 1024 seqs；full_fast 不算中间 exit heads（公平 full；若算会更慢，但不影响“full 仍比 active 快”的结论——因为 full 已达 0.043ms/seq，active 0.156ms/seq）。
- 环境注记：`torch.compile` 起初因无 Triton 失败；装 `triton-windows` 后又因 Windows 环境路径非 UTF-8 报 `UnicodeDecodeError`，设 `TRITON_CACHE_DIR=C:\triton_cache` 后可用。这只影响编译实验，不影响 eager 结论。

## 7. 文件

- 训练：`early_exit_scaled_train.py`、`early_exit_scaled_runs.json/_summary.json`、`early_exit_scaled_train*.log`、`exit_scaled_s{0,1,2}.pt`
- 延迟：`early_exit_d.py`、`early_exit_d.json`、`early_exit_d.log`（3 seeds eager）；`early_exit_d_compile.py`、`early_exit_d_compile_s0.json`、`early_exit_d_compile_s12.json`、`early_exit_d_compile*.log`（v2+compile，3 seeds）
- 前序：#5 `early_exit.md`；#5b `early_exit_active.md`；#5c `early_exit_batched.md`
- Seed 审计：`SEED_AUDIT.md`（#5b/#5c 是 2 seeds，本轮 #5d 是 3 seeds）
- 计划：`VALIDATION_PLAN.md`

# #8 补充：torch.compile、推理峰值显存、修复 variable-depth、更难非饱和任务

> 2026-12-22（Round 24）。补齐 `loop_vs_depth.md` 明确未做的四块：
> ① `torch.compile` 推理墙钟（8-02 toy 部分）；② 推理峰值显存（8-03）；
> ③ variable-depth K=3..10（8-01 的一部分；原 pilot 未收敛，本轮定位为任务 bug 并修复）；
> ④ 更难非饱和等 FLOPs 任务（8-01；D=10/p=8 与 p=12/D=8 pilot 尝试）。
> 仍为 toy/单 RTX 5080；不宣称真实 Qwen/真实规模结论。

## 0. 一句话（截至已完成部分）

- **torch.compile 对所有 variant 都加速 1.4–2.3×，但不改变 loop vs deep 的相对结论**：编译后 D6/D8、B128/B512 的差异只有 −4%~+4%，方向不稳定；compile 前 loop 略慢（9–13%），compile 后差距基本消失但没有一致优势。
- **推理峰值显存确有节省**（隔离单模型测）：B=128 时 D6 deep 32.13MB → loop_mid 29.34MB（−8.7%）/ loop_all 26.70MB（−16.9%）；D8 deep 34.77MB → 29.34/26.70MB（−15.6%/−23.2%）。此前只测了训练峰值（D6 不省、D8 省 8–10%），**推理显存是更清楚的局部正结果**，但这是参数/状态少带来的，不是速度或准确率优势。
- **variable-depth 旧 pilot 不收敛是 bug，不是 loop 结论**：旧 `loop_vs_depth_k.py` 既没把 K 输入模型，又在 batch 内把随机 K 与各行标签错配；修复后的 `loop_vs_depth_vardepth.py` 让所有 variant 都从 K 条件输入学习（deep seed0 step600 mean .732 → step1200 .939 → 最终 1.000）。3 seeds 各 variant 结果见 §3。
- 结论不变：等 FLOPs 下 loop 没有准确率/速度优势；只省静态参数/显存；compile 不是 loop 的独特优势。

## 1. torch.compile 推理（`loop_vs_depth_ext_bench.py`）

- 设置：D=6/8、p=8、d=128、4 heads、d_ff=256、top-1 4 experts；**随机初始化模型**（编译/计时/显存只依赖形状与计算图；准确率用 `loop_vs_depth*.json` 的已训结果）。`torch.compile(model, dynamic=True)`，`TRITON_CACHE_DIR=C:\triton_cache`；interleaved 7 轮，报告 7 轮中位数；B=128 每轮 1024 seqs，B=512 每轮 2048 seqs。compile 自身耗时 6.5–21.9s/variant；与 eager 的最大 logit 差 ≤4.8×10⁻⁷。
- 结果（ms/seq，7 轮中位数；括号为 compile 相对 eager 加速）：

| 深度 | B | variant | eager | compiled | 加速 |
|---|---:|---|---:|---:|---:|
| D6 | 128 | deep | .0318 | .0160 | 1.99× |
| D6 | 128 | loop_mid | .0346 | .0156 | 2.21× |
| D6 | 128 | loop_all | .0349 | .0156 | 2.25× |
| D6 | 512 | deep | .0084 | .0058 | 1.44× |
| D6 | 512 | loop_mid | .0094 | .0060 | 1.56× |
| D6 | 512 | loop_all | .0098 | .0058 | 1.69× |
| D8 | 128 | deep | .0580 | .0282 | 2.06× |
| D8 | 128 | loop_mid | .0634 | .0290 | 2.19× |
| D8 | 128 | loop_all | .0622 | .0271 | 2.30× |
| D8 | 512 | deep | .0154 | .0079 | 1.94× |
| D8 | 512 | loop_mid | .0153 | .0076 | 2.01× |
| D8 | 512 | loop_all | .0161 | .0080 | 2.01× |

- 读法：compile 后 loop_mid/all 相对 deep 的差异为 D6 B128 −2.5%/−2.5%、D8 B128 +2.8%/−3.9%、D8 B512 −3.8%/+1.3%，都在 ±4% 内且方向不一致；**没有“loop 经 compile 后更快”的稳定证据**。compile 主要消除的是所有 variant 共同的 Python/小 kernel 开销。

## 2. 推理峰值显存（`lvd_memory.py`，隔离单模型）

- **为什么另写脚本**：`loop_vs_depth_ext_bench.py` 早期把三个 variant 同时驻留，绝对 base/peak 包含其它模型，不应用于报告；`lvd_memory.py` 每次 `gc + empty_cache` 后只构建一个模型 + 一个输入 batch，再 `reset_peak_memory_stats` 做一次 forward。随机初始化、同形状；内存只依赖形状。
- 结果（MB；`allocated peak`；括号为相对 deep 的 peak 变化）：

| 深度 | B | deep | loop_mid | loop_all |
|---|---:|---:|---:|---:|
| D6 | 1 | 17.95 | 13.99 (−22.1%) | 11.35 (−36.8%) |
| D6 | 32 | 21.41 | 17.74 (−17.1%) | 15.09 (−29.5%) |
| D6 | 128 | 32.13 | 29.34 (−8.7%) | 26.70 (−16.9%) |
| D8 | 1 | 20.59 | 13.99 (−32.1%) | 11.35 (−44.9%) |
| D8 | 32 | 24.05 | 17.74 (−26.2%) | 15.10 (−37.2%) |
| D8 | 128 | 34.77 | 29.34 (−15.6%) | 26.70 (−23.2%) |

- `reserved`（B=128）：D6 deep 52.43 / loop_mid 48.23 / loop_all 46.14 MB；D8 deep 54.53 / loop_mid 48.23 / loop_all 46.14 MB。`base_mb`（模型+输入）D6 deep 17.83、loop_mid 13.87、loop_all 11.22；D8 deep 20.48、loop_mid 13.87、loop_all 11.22。
- 读法：**推理峰值显存 loop_mid/all 均低于 deep**，D6 省 9–37%、D8 省 16–45%（随 B 变化）。这是“省静态参数/状态”的局部正结果；与推理速度无关（推理 wall-clock loop 仍慢 9–13%，compile 后无一致优势）。注意这是单 forward、非完整服务；未计 KV cache/生成循环/多请求。

## 3. Variable-depth K=3..10：旧 bug 与修复（`loop_vs_depth_vardepth.py`）

### 3.1 旧 `loop_vs_depth_k.py` 为什么不收敛（设计/实现 bug，不是 loop 失败）

- 旧 `build_data` 给每行生成一个 K 和 `f^K(x0)` 标签，但 **prompt 只有 table+x0+SEP，没有 K**；同一 prompt 对应不同 K 的不同标签，任务对任何模型都不可辨识。
- 旧训练循环每步又独立采样一个 **batch 级 K** 并调用 `model(X[bi], K)`，没有按行 K 过滤 batch；模型收到的 K 与标签的 K 不一致。
- 因此旧 pilot mean acc .34–.40（step3000，loss >1.1）只能说明该实现失败，**不能用于“loop 做不了 variable-depth”结论**；旧 `loop_vs_depth_k_*` 保留为失败记录。

### 3.2 新设置与预注册

- 输入加入 K 条件：在 SEP 位置加 learned K embedding；每步采样 K 后，只从 `Ktr==K` 的行取样（标签严格匹配 K）。K∈{3..10}，p=8，cycle type (4,3,1)，3 seeds，3000 步，bs128，d128，4 heads，d_ff256，top-1 4 experts，aux_w .02；评测按 K 分组，test 2000。
- 所有 variant 对同一 K 都执行恰好 K 次 block 应用：deep 用前 K 个 block + 第 K 个 head；loop_mid = pre + (K−2) 个 shared mid + post；loop_all = 1 个 shared block × K。因此同一 K 下 FLOPs 相同；K 从输入读，不绕过算力记账。
- 预注册读法：若各 variant 学会（mean >.80），比较 deep/loop_mid/loop_all 的 by-K 曲线与均值；否则报未收敛、不引 loop 结论。

### 3.3 结果（3 seeds；`loop_vs_depth_vardepth_runs.json` / `_summary.json` / `.log`）

最终 test acc（by K 均值；3 seeds 均值±sd）：

| variant | params | K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deep | 3,320,312 | .965 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **.9957±.0059** |
| loop_mid | 998,676 | .849 | .925 | .995 | .993 | .995 | .996 | .985 | .967 | **.9633±.0334** |
| loop_all | 337,932 | .884 | .831 | .856 | .883 | .805 | .865 | .889 | .853 | **.8582±.1427** |

学习曲线（mean over 3 seeds；每 600 步 eval；test 全部 K 平均）：

| step | deep | loop_mid | loop_all |
|---:|---:|---:|---:|
| 600 | **.709** | .429 | .400 |
| 1200 | **.938** | .600 | .475 |
| 1800 | **.983** | .831 | .612 |
| 2400 | **.993** | .936 | .786 |
| 3000 | **.996** | .963 | .858 |

- 每 K FLOPs 相等（K=6 时三者 71.89 MFLOPs/seq，FLOPs 校验）；参数不同：deep 3.32M / loop_mid .999M（30.1%）/ loop_all .338M（10.2%）。
- **读法**：修复 K 条件后三个 variant 都能学（mean >.80，任务可解）；但**等 FLOPs 下 deep 学得明显更快、最终更高**：step600 deep .709 vs loop .43/.40；最终 .996 vs .963/.858。loop_mid 在 K=3–8 接近 deep，但 K=1–2 明显更低（.849/.925 vs .965/1.000）；loop_all 全 K 都低且 seed 方差大（最终 seed：.943/.938/.693）。**没有任何 loop 优势**；这与此前 D6/D8 的“deep 学得更快、loop 只省参数”方向一致，且在 variable-depth 任务上更强（loop_all 最终也未追平）。
- 注意：deep 参数量更大；这是等**应用 FLOPs** 对照，不是等参数对照。3 seeds，toy；train_seconds 是在共享 GPU 下测得（deep 131s / loop_mid 171s / loop_all 277s 均值），**不作墙钟结论**。

## 4. 更难非饱和等 FLOPs 任务（D=10/p=8；p=12/D=8 旧 pilot）

- **D=10/p=8, cycle type (5,3), order 15**（1-seed **pilot**，1800 步；`loop_vs_depth_d10_runs.json/.log`）：每个 token 10 次 block 应用，三者 **119.81 MFLOPs/seq**（FlopCounterMode，等 FLOPs）。deep 与 loop_mid 均在 step200–450 非饱和、最终 1.000：

| variant | step200 | step300 | step450 | step600 | step1200 | final | params |
|---|---:|---:|---:|---:|---:|---:|---:|
| deep s0 | .641 | .872 | .986 | .994 | 1.000 | 1.000 | 3,309,616 |
| loop_mid s0 | .614 | .899 | .997 | .996 | 1.000 | 1.000 | 997,268 |

  - loop_mid 在这条 1-seed 更难 task 上曲线与 deep 基本重合（甚至略高 2–3pp），没有 deep 的明显早期优势；与 D6/D8 的 “deep 更早” 不同，说明早期差距是任务/深度相关的。**但这是 1-seed pilot，且 loop_all 未完成**（OOM 事件时中止），不能作为“loop 更强/等价”的 3-seed 证据；只能说明 D=10 是一个可学的非饱和候选任务，后续需 3 seeds + loop_all 重跑。
  - 训练耗时 deep 184s / loop_mid 205s（共享 GPU，不可作墙钟结论）；训练峰值显存 421.5 / 384.5 MB（单次记录）。
- **p=12/D=8 旧 pilot**：800 步仅 ~chance（.10–.14，loss 2.3），未学会，未作结论；本轮未重跑。说明当前容量/步数下 p=12 单 12-cycle 仍太难以致不可辨；不是 loop 的结论。
- 综上：D=10/p=8 给出了**非饱和且可学**的 1-seed 任务候选（deep/loop_mid 均第 450 步前未饱和）；但完整 3-seed 等 FLOPs 对照未完成，不能用于架构结论。variable-depth (§3) 的 3-seed 结果是本轮 #8 的主要新证据。

## 5. 限制与文件

- compile/内存均为随机初始化模型、形状级测量；准确率来自已训模型。torch.compile 的版本/缓存目录（CUDA 12.8 / PyTorch 2.9.1+cu128 / Triton 3.9；`TRITON_CACHE_DIR=C:\triton_cache`）影响绝对值；只测固定 T=18、d=128 toy。
- 未测真实 Qwen loop、真实语言任务、CUDA graph 捕获、手写 fused kernel（#8 范围外）；compile 未测训练。
- 推理显存是单 forward allocated/reserved，不是服务端峰值；不同 GPU/allocator 可能不同。
- 文件：`loop_vs_depth_ext_bench.py/.log`、`lvd_compile_mem.json`、`lvd_memory.py/.log`、`lvd_infer_memory.json`、`loop_vs_depth_vardepth.py/.log`、`loop_vs_depth_vardepth_runs.json/_summary.json`、`loop_vs_depth_d10_runs.json/.log`（1-seed pilot）、`lvd_k2_ckpt_*.pt`（本地，gitignore）。

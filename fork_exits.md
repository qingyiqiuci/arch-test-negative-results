# 实验 #4：分叉出口（共享 trunk + 三分支）—— 共享层+适配层 vs 完整副本

> 2026-12-21。合成多任务 toy；3 seeds × 1000 步（主扫描）；20k train / 3k test；固定 trunk=4 层，分支深度 R=4..8（总深度 8..12）。  
> 任务：8 项 key→value 表 + 查询 q（18 tokens）：**speak**=v[q]（1-hop, 8 类）；**think**=v⁴(q)（4-hop, 8 类）；**act**=v[0] 的 4 档分类。三任务共享输入、但需不同 attention 查询。  
> 性质：合成 proxy，不是语言模型；不宣称 AGI。  
> **结论先行**：**“适配层质量接近完整副本”在本 proxy 未达标**——rank16 适配层（参数量仅 full 46–53%）在难任务 think 上低 **6–10pp**（macro 低 2–3.3pp）；easy 任务 speak/act 都 100% 到顶。**完整副本从 R=4 到 R=6 提升（think .984→.995）后饱和；适配层无随深度改善趋势（.883–.933）**。rank128 大适配层可把 gap 缩到 think 3–4pp / macro ~1pp、参数 ~65% full，但仅 2 seeds 且 seed 方差大，不足以宣称“接近”。另：**“行动出口更保守”本轮没测到**（act 100% 饱和，selective risk 无差异）。

## 1. 设计

- 输入：`[0,v0,1,v1,…,7,v7,q,SEP]`（18 tokens；vocab 0..8）。每个样本随机生成 v[0..7]∈0..7；q∈0..7。
- 标签：
  - `speak = v[q]`（1-hop；8 类）。
  - `think = v[v[v[v[q]]]]`（4-hop；8 类）——需要连续 4 次查表，是深度敏感任务。
  - `act = digitize(v[0], [2,5,7])`（4 类：wait/route1/route2/route3）——不同 attention 定位；选择 v[0] 是为了让它可学（pilot 用 sum mod 8 时 act 只有 27–33%，接近 chance，已弃）。
- 架构：
  - **trunk = 4 层共享**；之后分叉，**分支深度 R∈{4,5,6,7,8}**（总深度 8..12）。
  - `adapter`：**一份共享**分支层（R 个 Block）+ 每分支每层一个**bottleneck 残差 adapter**（`x + Up(GELU(Down(LN(x))))`，rank r=16；主实验）。三任务各自 head。
  - `full`：**三份独立副本**的分支层（各 R 个 Block）+ 各自 head（上界参数量）。
  - `shared`：共享分支层，无 adapter，仅三个 head（下界；1 seed 对照）。
  - 训练：三任务 CE 等权；1000 步，bs=256，lr 1.5e-3 cosine，warmup 100，AdamW wd=.01；3 seeds。评估：test 3k 的 per-task acc、macro、selective risk/coverage；参数与解析 FLOPs（3 分支都跑）。
- 为什么三个任务：speak/think 是同一表上的不同 hop 数；act 是固定槽位的粗分类；它们需要不同 attention 与计算，给分支 specialization 留出空间。

## 2. 主结果（3 seeds 均值±sd；speak/act 均为 1.000，故 macro 差异全部来自 think）

| R（总深度） | variant | params | 参数比 vs full | think acc | macro acc | FLOPs 估计 |
|---:|---|---:|---:|---:|---:|---:|
| 4 (8) | adapter r16 | 1,118,548 | 52.7% | **.925±.011** | .9751±.0069 | 77.3M |
| 4 (8) | full | 2,122,388 | 100% | **.984±.011** | .9946±.0036 | 75.5M |
| 5 (9) | adapter | 1,264,260 | 50.2% | **.883±.012** | .9611±.0052 | 91.9M |
| 5 (9) | full | 2,519,060 | 100% | **.981±.014** | .9936±.0045 | 89.7M |
| 6 (10) | adapter | 1,409,972 | 48.4% | **.923±.028** | .9744±.0099 | 106.5M |
| 6 (10) | full | 2,915,732 | 100% | **.995±.004** | .9984±.0012 | 103.8M |
| 7 (11) | adapter | 1,555,684 | 47.0% | **.933±.027** | .9778±.0178 | 121.1M |
| 7 (11) | full | 3,312,404 | 100% | **.995±.003** | .9983±.0006 | 118.0M |
| 8 (12) | adapter | 1,701,396 | 45.9% | **.898±.033** | .9661±.0111 | 135.7M |
| 8 (12) | full | 3,709,076 | 100% | **.994±.004** | .9979±.0025 | 132.1M |

- **gap（adapter−full）**：think **−5.8 / −9.8 / −7.2 / −6.1 / −9.5 pp**（R4→R8）；macro **−2.0 / −3.3 / −2.4 / −2.1 / −3.2 pp**。适配层并未随 R 增加而缩小差距；**full 从 R4→R6 提升后饱和**（think .984→.995），adapter 在 .883–.933 波动。
- **参数**：adapter 省 47–54% 参数；**FLOPs 并不省**（甚至略高 2–3%，因为 3 个分支状态不同、共享层要分别跑 3 次 + adapter 计算；full 是 3 份副本同样跑 3 次）。若把共享层只跑一次（shared 下界）才省 FLOPs（R6 47M vs full 104M），但质量掉到 think .911（见 §3）。
- **easy 任务到顶**：speak/act 在两个 variant 都是 1.000；说明共享 trunk 足够保留简单下游信息；差距集中在 **4-hop think**——需要分支专门化计算的部分。

### rank 扩展（2 seeds；R=6,8；均为 adapter）

| rank | R=6 params / think / macro | R=8 params / think / macro |
|---|---:|---:|
| 16（主） | 1.410M / .923 / .9744 | 1.701M / .898 / .9661 |
| 64 | 1.632M / **.898** / .9661 | 1.997M / **.914** / .9713 |
| 128 | 1.928M / **.957** (.983/.931) / .9857 | 2.392M / **.964** (.930/.998) / .9879 |

- rank64 没改善（甚至略低）；**rank128 明显改善**（R6 think +3.4pp、R8 +6.6pp vs r16），macros 到 .986–.988；相对 full 仍低 think ~3–4pp、macro ~1–1.3pp；参数为 full 的 ~65%。但 2 seeds 方差大（R8 rank128: .930 / .998），不能宣称“接近完整副本”。
- 说明：**共享瓶颈不只是 rank 太小**（rank64 失败）；rank128 才够——可能与 adapter 需修改的表示维度有关；需更多 seeds/其他 adapter 形式（LoRA on QKV/MLP、per-branch LayerNorm）验证。

### shared 下界（无 adapter，1 seed）

| R | params | think | macro | FLOPs |
|---|---:|---:|---:|---:|
| 6 | 1.329M | .911 | .9702 | 47.2M |
| 8 | 1.593M | .894 | .9646 | 56.6M |

- 无 adapter 已到 think .89–.91；rank16 adapter 只加 ~0.4–1.2pp；**提升主要来自共享分支层本身**；要到 .994 需要分支专属权重（full）或 rank128 大 adapter（~.96，2 seeds）。
- shared 是唯一真正省 FLOPs 的方案（共享层只跑一次）；但质量最低。adapter 方案（r16）参数省 ~50%，FLOPs 不省。

## 3. “行动出口更保守”检验：**未测到**

- 本轮 act 任务（v[0]→4 类）在 train/test 都 100% 饱和（top1 置信 ≥.9 的覆盖 100%、错误 0）；speak 也 100%。因此 **selective risk–coverage 曲线无差异**，无法验证“行动比说话保守”。
- 要测这个必须让 act 有错误/弃权/非对称代价（例如：act 标签含 uncertain/abstain、错误行动代价 5×、或按置信度阈值做风险–覆盖率曲线）；这是 #4b 待补（非本轮通过项）。

## 4. 判据与结论

- 用户判据：“**适配层方案质量接近完整副本**”。  
  - **rank16 主实验：不通过**——think 低 6–10pp、macro 低 2–3.3pp（虽然参数省 ~50%，easy 任务持平）。  
  - **rank128 探索：部分缩小（macro ~1pp），但不稳、2 seeds、think 仍低 3–4pp、参数 ~65% full → 不能宣称通过**。  
  - **full 副本**质量最高；R≥6 后饱和（R6–8 think .994–.995）→ 若用 full，分支深度 **6** 已够（更深无收益、参数继续涨）。  
  - **shared无adapter**质量最低但最省 FLOPs；说明 fork 分支的专属计算对 4-hop think 有真实贡献。
- 三问：
  1. **旋钮**：分支深度 R（4–8）与分支参数共享方式（shared / shared+adapter r16/r64/r128 / full copy）；trunk 固定 4 层。
  2. **真省算力？** adapter **省参数（~46–53%）不省 FLOPs**（多分支共享层按分支各跑一遍 + adapter 计算）；shared 才省 FLOPs（约 1/2），但质量低；full 参数最贵、质量最高。没有“免费”的适配层；若要多分支一次前向并行，需进一步做分支 batching/共享计算的工程优化。
  3. **下游信息**：简单任务（speak 1-hop、act 粗分类）在所有方案里都 100% 保住；**难任务（think 4-hop）信息在共享 adapter 下损失 6–10pp**，rank128 缩小到 ~3–4pp 但仍未完全保住；需要分支专属容量或更宽适配。
- **限制**：合成查表任务，不是语言生成/多模态；trunk 固定 4；act 饱和致“保守性”未测；rank 扩展仅 2 seeds、只 R6/R8；adapter 只有 bottleneck 一种形式（未试 LoRA on QKV/MLP、per-branch norm、MoE 分支）；未测异步/并行 wall-clock；test 3k，3 seeds，1000 步（full R8 可能仍未完全收敛，但已 .994）；未测与 #5 早退出/#3 隐反馈组合。

## 5. 下一步

- **#4b（可选/回访）**：(a) 行动保守性：设计含 abstain/非对称代价的 act 任务，画 risk–coverage；(b) 更有效适配：LoRA on attention/MLP、per-branch LayerNorm、rank128×3 seeds、or 分支共享+**每层路由**；看能否在 ~65% 参数下追平 full 的 think。
- 若不再投入 #4：记录“full copy 才可靠；rank16 adapter 不够；shared 只保 easy 任务”作为当前结论，推进 **#5 早退出**（用同款 Transformer，测各层出口头与 KV 复制/投影）。
- 更新活计划状态/ Round 7。

## 6. 文件

- 脚本：`arch_test/fork_exits.py`（任务/架构/训练/评估）
- 主结果：`arch_test/fork_exits_runs.json`、`arch_test/fork_exits_summary.json`、`arch_test/fork_exits.log`
- rank 扩展：`arch_test/fork_rank64_runs.json/_summary.json/_log`、`fork_rank128_*`
- shared 下界：`arch_test/fork_shared_runs.json/_summary.json/_log`
- pilot（任务调试过程）：`fork_pilot*`（pilot1 无学习；pilot2 太易；pilot3 act 失败；pilot4 act=v0 可学，采用）
- 计划：`arch_test/VALIDATION_PLAN.md`

---

## 7. Round 24 补测（#4d/#4c）——异步/并行与 wall-clock 已实测

> 详见 [`fork_async.md`](fork_async.md) 与 [`fork_exits_act.md`](fork_exits_act.md) §7。旧“未测异步/并行 wall-clock”一条已被本轮替代。

- **CUDA streams 异步/并行分支（单卡）无收益**：总延迟 0.96–1.12×串行、TFO 0.96–1.14×、TTA 0.93–1.05×；预注册的 ≤0.90× 总延迟 / ≤0.70× TFO 均未通过。
- **同步 batch-3 向量化 LoRA 分支**（`lora_batched`）在 B=1/32/128 比原串行 LoRA 快约 2×、比当前串行 full 快 10–23%；B=512 时 full 更快（batched 慢 ~1.39–1.40×）。质量同档（重训 LoRA R6 macro .9995、R8 .9983；full R6 .9916、R8 .9967），logit 差 ≤1.2×10⁻⁵。**修正旧“只省参数、没实测 wall-clock”的边界**：本实现/toy/单卡/小中 batch 确有 wall-clock 改善，但不是异步 stream 的功劳、FLOPs 仍高于 full，且 full 未做 grouped/batched 优化；不能外推真实 LLM 或大 batch。
- **行动出口**：温度校准/ECE/期望代价与冻结 backbone 弃权门控见 `fork_exits_act.md` §7；未做全参非对称 action 微调。

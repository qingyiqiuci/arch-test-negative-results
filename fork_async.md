# #4d 异步/并行分叉执行实测 + #4c 行动校准/弃权门控

> 2026-12-22（Round 24）。补上 #4/#4b 两个明确未做项：
> ① **异步/并行分支执行的 wall-clock / TFO / TTA**（`fork_async.py`，4-01）；
> ② **温度校准、ECE、风险–覆盖与可学习弃权门控**（`fork_action_cost.py`，4-02）。
> 同时重训了 full/LoRA（R=6,8，3 seeds）作为 #4-03 的 full 基线复测。
> 性质：合成 8 项查表 toy、单张 RTX 5080、单机进程内计时；不是真实 LLM、不是多卡/分布式 serving，不宣称 AGI。

## 0. 一句话

- **CUDA-stream 异步/并行：没有加速，也没有更早的首输出。** 相对串行 LoRA，stream 的总延迟 0.96–1.12×、TFO 0.96–1.14×、TTA 0.93–1.05×；预注册的“≤0.90× 总延迟”和“≤0.70× TFO”均未达到。全模型 full 的 stream 同样在 0.92–1.15×（噪声内），无稳定收益。
- **但“同步 batch-3 向量化 LoRA 分支” (`lora_batched`) 真的更快**：与串行 LoRA 比，B=1–128 总延迟约 **0.46–0.50×（约 2× 加速）**，B=512 为 0.84–0.86×；与**当前串行 full 基线**比，B=1/32/128 为 **0.77–0.905×（快 10–23%）**，但 **B=512 反过来 full 更快（batched/full ≈1.39–1.40×）**。输出与串行 LoRA 一致（最大 logit 差 ≤1.2×10⁻⁵），质量相同或略高。
- 因此要修正此前结论的边界：**“LoRA 只省参数、不省时间”不再对**——在**本 PyTorch 实现、本 toy、单卡、B≤128** 下，把三分支合成一次 batch-3 前向能降低端到端 wall-clock；但这不是 FLOPs 变少、不是 CUDA-stream 异步的功劳，也不是大 batch / 真实 LLM 的普遍结论。**full 基线只做了原串行实现，未做 grouped/batched 优化；不能据此说 LoRA 架构上优于 full。**
- full 基线复测：full R6 think/macro 均值 **.9906/.9916**（旧 #4b .985/.9864），LoRA R6 **.9989/.9995**；full R8 **.9979/.9967**，LoRA R8 **.9963/.9983**。LoRA 仍为同档/略高，但 full R8 已接近，**不能宣称 LoRA 严格更优**。
- 行动校准：温度缩放把 act ECE 从 full **.0070→.0041**、LoRA **.0010→.0003**（full 的 NLL 均值也略降 .0497→.0472；LoRA 的 NLL 在极低错误率下不再单调，个别 seed 变差，见 JSON）。在正确=0、错行动=5、弃权=1 的期望代价下：full 的 Bayes 置信阈值（p≥.8）与校准阈值期望代价 **.0657/.0637**；学习到的弃权门控 **.0794**（覆盖 100%，几乎总选择行动），**没有超过简单校准置信阈值**（负结果；门控仅训练于冻结 backbone 的隐状态，非全参非对称微调）。LoRA 错误率极低（~.03–.1%），所有策略期望代价都近 0、无区分度。

## 1. 预注册与设置

- 预注册（跑前写入 `fork_async.py` docstring）：
  - “async/parallel 改善端到端” iff 最优 stream/batched 总延迟 ≤0.90× 同质量串行，且输出 max abs logit diff <1e-3；
  - “async streaming 改善首个可用输出” iff TFO ≤0.70× 串行 TFO（次指标；三项都需才算端到端决策）；
  - 否则负结果；不因结果改阈值。
- 训练：复用 #4b 配方（trunk=4, d=128, 4 heads, d_ff=256, R=6/8, LoRA r16 on qkv/o/fc1/fc2，或 full；24k train/3k test，bs256，1000 步，AdamW lr1.5e-3 cosine，warmup100，wd.01；act_mode=think 即对 5-hop 值粗分类；3 seeds）。新增保存 checkpoint（`fork_async_ckpt_{variant}_R{R}_s{seed}.pt`）。
- 计时：RTX 5080；同一 checkpoint、同一缓存输入；**interleaved** 轮次（顺序正反交替），每次计时前后 `cuda.synchronize()`；报告 5 轮中位数再对 3 seeds 取均值±sd。B=1 每轮 32 seqs（每 seq 一次前向），B=32/128 每轮 1024 seqs，B=512 每轮 2048 seqs。单位 ms/seq。
- 方法：
  - `lora_serial` / `full_serial`：原 `ForkModel.forward`，Python 对 3 分支逐个前向；
  - `lora_stream` / `full_stream`：trunk 只跑一次；3 个分支分别放入 3 个预建 `torch.cuda.Stream`，每流 `wait_stream(default)` 后计算各自 head，default 流 `wait_stream` 汇合（`StreamRunner`）；
  - `lora_batched`：同一 LoRA 模型的共享 base 线性与 attention 对 batch=3B 一次算完，LoRA 增量用 batch-3 bmm，最后按分支取各自 head（`forward_lora_batched`）。
- TFO/TTA：CUDA events；在 trunk 之后记录 start event，在每分支完成时记录 done event。`TFO=min(done)`、`TTA=max(done)`（从 fork 点起算，不含 trunk 和输入准备）。每 B 每方法 5 轮、每轮 1 个 batch；副指标，见 §4 的噪声说明。

## 2. 质量（3 seeds 均值；同一批重训 checkpoint）

| variant | R | params | speak | think | act | macro |
|---|---:|---:|---:|---:|---:|---:|
| lora r16 | 6 | 1,771,412 (60.8% full) | 1.0000 | .9989 | .9997 | **.9995** |
| full | 6 | 2,915,732 | 1.0000 | .9906 | .9841 | .9916 |
| lora r16 | 8 | 2,183,316 (58.9% full) | 1.0000 | .9963 | .9987 | **.9983** |
| full | 8 | 3,709,076 | 1.0000 | .9979 | .9921 | .9967 |

- 逐 seed macro：LoRA R6 [.9999,.9992,.9994]；full R6 [.9914,.9984,.9848]；LoRA R8 [.9997,.9997,.9957]；full R8 [.9963,.9963,.9973]。
- 与 #4b 的差异：full R6 从旧 .9864 回到 .9916（本轮回测 seed 噪声/训练随机性），full R8 从 .987→.9967；LoRA 仍略高/同档。**结论写“同档”，不写严格优于 full**。

## 3. 端到端 wall-clock（ms/seq；3 seeds 均值±sd）

### R=6

| 方法 | B=1 | B=32 | B=128 | B=512 |
|---|---:|---:|---:|---:|
| full_serial | 7.75±0.69 | .271±.031 | .0618±.0085 | **.0139±.0006** |
| full_stream | 7.80±0.61 | .260±.030 | .0656±.0100 | .0160±.0015 |
| lora_serial | 14.82±2.30 | .439±.019 | .0951±.0008 | .0225±.0006 |
| lora_stream | 14.17±1.26 | .449±.007 | .0958±.0036 | .0235±.0013 |
| **lora_batched** | **6.84±.55** | **.219±.020** | **.0474±.0016** | .0194±.0001 |

### R=8

| 方法 | B=1 | B=32 | B=128 | B=512 |
|---|---:|---:|---:|---:|
| full_serial | 10.22±0.88 | .342±.025 | .0769±.0144 | **.0191±.0037** |
| full_stream | 10.29±0.94 | .316±.015 | .0795±.0168 | .0189±.0016 |
| lora_serial | 18.35±.06 | .546±.006 | .1405±.0207 | .0317±.0048 |
| lora_stream | 19.23±.68 | .545±.016 | .1495±.0270 | .0357±.0052 |
| **lora_batched** | **8.98±.68** | **.268±.026** | **.0696±.0109** | .0265±.0014 |

### 比值（3-seed 均值之比）

| R | B | batched / lora_serial | stream / lora_serial | batched / full_serial | full_stream / full_serial |
|---:|---:|---:|---:|---:|---:|
| 6 | 1 | **0.461** | 0.957 | **0.882** | 1.006 |
| 6 | 32 | **0.498** | 1.022 | **0.807** | 0.958 |
| 6 | 128 | **0.499** | 1.007 | **0.768** | 1.061 |
| 6 | 512 | **0.864** | 1.048 | 1.397 | 1.150 |
| 8 | 1 | **0.489** | 1.048 | **0.879** | 1.007 |
| 8 | 32 | **0.492** | 0.997 | **0.784** | 0.922 |
| 8 | 128 | **0.496** | 1.064 | **0.905** | 1.034 |
| 8 | 512 | **0.837** | 1.124 | 1.388 | 0.991 |

- **stream 无加速**：比值在 0.92–1.15 间，方向不稳；没有一致 ≤0.90×。
- **batched 达标**：相对串行 LoRA 全部 ≤0.90×（B≤128 约 2×；B512 仅 1.16–1.20×）。相对 full：B≤128 更快 10–23%，**B512 更慢 ~39–40%**。
- 质量同档且输出等价：batched/stream 对串行 ref 的 max abs logit diff：stream 全部 0.0；batched 各 seed ≤1.2×10⁻⁵（预注册阈值 <1e-3，通过）。

## 4. TFO / TTA（fork 点之后，CUDA event，ms；5 轮×1 batch；次指标，有噪声）

| R / 方法 | B=1 TFO | B=1 TTA | B=128 TFO | B=128 TTA |
|---|---:|---:|---:|---:|
| lora R6 serial | 3.64 | 10.47 | 3.67 | 10.39 |
| lora R6 stream | 3.53 | 10.99 | 3.52 | 10.31 |
| lora R8 serial | 4.87 | 15.25 | 5.46 | 16.00 |
| lora R8 stream | 4.85 | 14.22 | 5.39 | 16.40 |
| full R6 serial | 1.77 | 5.59 | 2.13 | 6.24 |
| full R6 stream | 1.99 | 5.75 | 2.09 | 5.60 |
| full R8 serial | 3.93 | 11.61 | 3.18 | 9.18 |
| full R8 stream | 3.47 | 10.04 | 2.99 | 9.29 |

- lora stream/serial TFO 比值 0.96–1.14（B=1 0.97/0.996；B=128 0.96/0.987）；TTA 0.93–1.05。**没有 ≤0.70×，stream 不改善首输出**。
- full 的 TFO 在 B=1 R8 有一次 3.93→3.47 的波动（全表 0.88–1.13），A/B 交替且每点仅 5 轮，不足以称为稳定收益；TTA 比值 0.865–1.029。**结论：没有可复现的异步流式收益**。
- 解释：单卡上分支 kernel 很小，stream 并发没有可观的 SM 重叠，而 Python/驱动发射开销仍在；TFO 主要受各分支自身延迟与发射开销支配。故如果把“异步”理解为 CUDA-stream 并发执行，本实现是**负结果**。

## 5. 为什么 batched 更快（不改变“FLOPs 没少”）

- 原串行 LoRA 对每个分支各跑一次 R 层（3 份 Python 调度、3 组小 kernel）；B=1 时每次前向约 13–18ms，主要是发射/调度开销而不是 GPU 算力。`lora_batched` 把共享层的 GEMM 和 SDPA 合并为 batch=3B 的一次调用，LoRA 增量用 batch-3 bmm；总 FLOPs 不减少（仍高于 full，按 #4b 解析估算 +15–16%），但 **kernel 数与 Python 循环从 3× 降到 1×**，小/中 batch 下明显省时；B=512 时 GPU 已饱和，full 的 dense/SDPA 路径更快。
- 边界：full 仍用原串行实现；对 full 做 grouped/batched 或融合也可能获益（未测）。`lora_batched` 是本轮新增的工程实现，非 #4b 原有结论；它不构成“异步 stream 有收益”的证据，也不能外推到真实 LLM/多卡/其他 batch。

## 6. 行动校准 / 非对称代价 / 弃权门控（#4c，`fork_action_cost.py`）

- 数据：同一 act 目标（4 类粗分类），val 2k、test 3k；温度 T 在 val 上按 NLL 网格拟合，test 只评估一次；ECE 15 bins。
- **温度/ECE**（3 seeds 均值）：

| variant | T_act（mean±sd） | act ECE raw | act ECE calibrated | act NLL raw→cal（说明） |
|---|---:|---:|---:|---|
| lora R6 | 0.35±.09 | .00095 | **.00028** | 极低错误率下 ECE 本来小；温度 <1 更尖锐；NLL 不单调 |
| full R6 | 1.22±.15 | .00702 | **.00405** | 温度缩放降低 ECE ~42%；NLL 均值 .0497→.0472 |

- **期望代价**（正确行动=0，错行动=5，弃权=1；Bayes 阈值 p≥0.8；3 seeds 均值）：

| variant | 原始 Bayes 阈值 | 校准后 Bayes 阈值 | val 选阈值（cal） | 学习弃权门控 |
|---|---:|---:|---:|---:|
| lora R6 | .0010 | .0012 | .0016 | .0017（覆盖 1.00，err .03%） |
| full R6 | .0657 | **.0637** | .0660 | **.0794**（覆盖 1.00，err 1.59%） |

- **门控设计**：冻结 backbone，输入 act 分支最后隐状态 h + 置信/熵/top2 gap 等 6 个特征 → 2 层 MLP → P(act)；在 train 上用 `E[cost] = g·5·(1−p_true) + (1−g)·1` 训练 500 步，val 早停，test 只评一次（每 seed 8,705 参数）。
- **结果**：门控几乎总选择行动（覆盖 1.00），没有超过简单的校准置信阈值；full 上甚至更差（.079 vs .064）。原因是模型高置信且错误少，5:1 代价下最优几乎总是行动，门控没学到可用的“该弃权”信号；lora 错误率 ~0.03–0.1%，所有策略期望代价都近 0，无区分度。
- **端到端 gate 微调（`fork_gate_ft.py`，补 4-02 的“全参非对称”尝试）**：从 #4d 权重解冻全部参数 + gate，300 步，`loss = CE_speak + CE_think + CE_act + 1.0·E[cost]`（5:1），val 每 50 步选最优 checkpoint、test 只评一次。结果仍为负/中性：lora gate 期望代价 .0011 vs 原始 Bayes .0008（覆盖 1.00，macro .9997）；full gate .0772 vs 原始 Bayes .0616（覆盖 1.00，err 1.54%，macro .9923）。full 的 gate 仍几乎总行动，未学会优于阈值的弃权；微调还略损 full 质量。**故“非对称 action loss 训练出更保守策略”在本 toy 5:1 代价下未成立**；温度/ECE 与阈值仍是最有效工具。
- **局限**：只测 5:1 一种代价；act 是粗分类 toy 非真实动作；gate 是轻量 2 层 MLP + 期望代价目标，不是把 5 类 abstain 写进 action softmax 的端到端分类 loss；未测非对称代价矩阵/真实动作成本。故“行动更保守”仍是**操作性 proxy**，本轮补上了 ECE/温度校准/期望代价/端到端 gate 尝试，但**没有**证明训练出的保守行动策略优于简单阈值。

## 7. 限制

- toy 合成查表；单 RTX 5080；3 seeds×R6/R8×1000 步；不测真实 LLM、长序列、多卡、异步服务队列/调度/合并开销。
- 计时为同步稳态前向（B=1 每轮 32 seqs；其余 1024/2048 seqs；5 轮），不含数据加载/分词/训练；B=1 方差最大。
- 仅比较当前 `full` 串行基线与新增 batched LoRA；未对 full 做 grouped GEMM/compile/融合。
- TFO/TTA 为 fork 点后、5 轮×1 batch 的探索性事件计时，噪声较大；结论只用其方向与预注册阈值（未达 ≤0.70×）。
- 未测多 GPU/分布式、跨请求异步批处理、CUDA graph；CUDA streams 只是一个单卡并发实现。
- 非对称代价/弃权头只做了冻结 backbone 的轻量训练；真实动作代价与完整非对称策略训练未做。

## 8. 文件

- 训练与异步/并行基准：`fork_async.py`、`fork_async_train.json`、`fork_async_train.log`、`fork_async_ckpt_{lora,full}_R{6,8}_s{0,1,2}.pt`（12 个，本地，`.gitignore` 忽略）、`fork_async_bench.json`、`fork_async_bench_summary.json`、`fork_async_bench.log`、`fork_async_bench_full.log`
- 校准/门控：`fork_action_cost.py`、`fork_action_cost.json`、`fork_action_cost.log`
- 端到端弃权门控微调：`fork_gate_ft.py`、`fork_gate_ft.json`、`fork_gate_ft.log`
- 前序：#4/#4b `fork_exits.md`、`fork_exits_act.md`

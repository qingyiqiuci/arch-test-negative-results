# #4 分叉出口剩余项（F1–F4）——Round 25 `fork_more.md`

> 2026-12-23。负责人：fork-runner。目录 `E:\file\ai\survive\arch_test`；只新增 `fork_more_*` 文件，未改任何已有脚本/报告（总报告由 lead 统一整合）。
> 预注册：`fork_more_prereg.md`（跑数前写入）。原始数据：`fork_more_f1.json`、`fork_more_f2*.json`、`fork_more_f3*.json`、`fork_more_f4*.json`、`fork_more_gateft10.json` 及对应 `.log`；自动表格 `fork_more_tables.md`（`fork_more_report.py`）。
> 性质：合成 8 项查表 toy（`fork_exits.gen_data`）、单张 RTX 5080 16GB、单机；不是真实 LLM/动作/多卡；所有结论限定在本 toy、本实现、单卡。计时实验在 lead 协调的独占窗口内进行（开跑前 `nvidia-smi` 0% / ~0.9GB、无其它 Python 进程）。

## 0. 结论先行（随数据落盘滚动更新）

1. **F1（full 公平对照）：结论反转——给 full 同等的 batch-3 grouped/batched 与 `torch.compile` 优化后，LoRA 的 wall-clock 优势消失，full 反而明显更快。**
   - 最优 full（多数点 `full_batched_compiled`，B512 为 `full_compiled`）相对最优 LoRA 的加速（B=128 用复测替换 outlier 后的 clean 值，见 1.5）：R6 **1.25–1.72×**、R8 **1.27–1.70×**（B=1/32/128/512 全部反转；预注册“反转”判据 3/3 满足）。
   - 同工程层级也成立：`full_batched` 比 `lora_batched` 快 **1.23–1.37×**；`full_batched_compiled` 比 `lora_batched_compiled` 快 **1.25–1.70×**。
   - 细节例外（须区分层级，不能概括成“任何 full 实现都比 LoRA 快”）：仅编译串行 full（`full_compiled`）对比 `lora_batched_compiled` 时，**B≤128 是 `lora_batched_compiled` 快 1.11–1.30×**（B=128: R6 0.0193 vs 0.0168、R8 0.0238 vs 0.0214），**B=512 反过来 `full_compiled` 快 1.50×**。准确表述是：**#4d 的“LoRA 工程优化后比 full 串行快 10–23%”是拿已优化 LoRA 对比未优化 full 串行得到的；同层级优化（都 batched 或都 batched+compile）后 full 在全部 B 都快于 LoRA，且最优 full 比最优 LoRA 快 1.25–1.72×。**
   - 另外：本次独占运行中 `full_serial` 绝对值比 #4d 记录低 30–40%（如 R6 B1 5.38 vs 7.75 ms/seq），`lora_batched` 也更快（4.75 vs 6.84）；#4d 测绝对值的负载条件未验证，跨轮绝对值不可直接比。本报告只用同一进程内 interleaved 的同轮对照。即便对 `full_serial`，LoRA batched 的“快 10–23%”本次只在 B=1/32 复现（0.88–0.90×），B=128 不再成立（R6 1.12× 慢、R8 0.98×）。
   - 质量不变（同 checkpoint）：LoRA R6 macro .9995 vs full R6 .9916；LoRA R8 .9983 vs full R8 .9967。故修正后的 #4 结论：**LoRA 省参数（59–61% of full）且质量同档/略高，但并不省 wall-clock（也不省 FLOPs，估算 +15–16%）；在本 toy/单卡下，同工程优化后 full 更快。**
2. **F2（非对称 5 类 action loss）：负结果——把 abstain 写进 5 类 softmax 用期望代价端到端训练，未能优于阈值/校准；纯代价损失从零训练会坍缩到弃权。**
   - 预注册主损失 `L_act5 = 1 − p_true − (1−1/r)·p_abstain`（r=5、10；总损失与 speak/think CE 等权）：**坍缩**——full 6/6 runs 永远弃权（coverage 0、cost 1.0、act4≈.28）；lora 4/6 全弃权、2/6 部分弃权（cost .84/.92 均值）。与最佳基线（full r5 cal 阈值 .0637、r10 .0902；lora .0010/.0013）差 1–3 个数量级。
   - 跑后加的 **exploratory CE 锚定** `(CE_speak+CE_think+CE_act4)/3 + L_act5`（12/12 runs 完成）避免坍缩，但学成**几乎从不弃权**的高置信分类器（lora coverage 1.000/.998；full .989–.997）：full cost r5 **.0869**（vs 最佳阈值 .0637，+36.5%；也差于 raw .0657、valopt .0660、端到端 gate .0772、冻结 gate .0794）、r10 **.1044**（vs cal .0902，+15.8%）；lora r5 .0097（9.7×）、r10 .0256（~20×）。macro4 不降（full .9909/.9921 vs .9916）但代价更差；ECE 无改善。
   - 另补 **10:1 端到端 gate**（`fork_gate_ft.py --c_wrong 10`，3 seeds）：full gate cost .1500±.1401（cov 1.000、err .0150；vs cal 阈值 .0902 差 66%，差于 raw .0944/valopt .0919，仅好于 always-act .1589 与冻结 gate .1531）；lora .0022 vs cal .0013 → **10:1 门控微调同样未超阈值**，结论不变。
   - 解释：训练集可被高置信记住 ⇒ abstain 类在训练中几乎从非最优，测试错误多为高置信错分；5 类头学不到“该弃权”的信号。与 #4c/#4d 一致：阈值/温度校准仍是本 toy 最有效的保守工具；`#4c` 未测的“5 类端到端分类损失”已补测为负。
3. **F3（适配消融 / 补 seed）：全部完成（新变体 33/33 + rank128 seed2 + shared s1/s2 补 seed）。已得：LoRA rank 8–32 同档不敏感；adapter+LoRA 无增益；per-branch（进 block 前）LayerNorm 明显有害；深度曲线 R4 欠拟合、R5 起近饱和、R6≈R7；rank128 3 seeds 仍不稳且低于 full；shared 3 seeds 显著低于 full。**
   - `lora_r8`：R6 macro .9991±.0007、R8 .9990±.0008（3 seeds）；`lora_r32`：R6 .9984±.0010、R8 **.9993±.0004**（3 seeds）→ 相对 LoRA r16 锚点（.9995/.9983）|Δmacro| ≤0.11pp、|Δthink| ≤0.26pp；r8 参数为 r16 的 86–87%，r32 为 125–127% 却无质量增益（R8 与 r16 同档略高，R6 略低）。
   - `adapter_lora`：R6 macro .9989±.0004、think .9974（−0.06pp / −0.15pp）；R8 macro .9969±.0040、think .9940（−0.14pp / −0.23pp）→ 两深度均无增益、参数 +4.6–4.9%。
   - **`lora_ln`（R6 与 R8）：负**——R6 macro **.9842±.0090**、think .9698±.0172（vs r16 R6 −1.53pp / −2.92pp）；R8 macro **.9811±.0103**、think .9638±.0200（vs r16 R8 −1.72pp / −3.25pp）；每分支在进 block 前加 LayerNorm 反而削弱残差流（该定义下有害）。
   - **深度曲线（LoRA r16，R4–R7 全部 3 seeds）**：R4 macro .9894±.0082、think .9800±.0163（vs R6 −1.01pp / −0.89pp，逐 seed macro .9801/.9928/.9953 方差大）→ **R4 欠拟合**；R5 macro .9978±.0022、think .9956±.0044（vs R6 −0.17pp / −0.33pp）→ **R5 基本追平 R6**；R6 .9995/.9989；**R7 .9994±.0003 / .9986±.0008（vs R6 −0.06pp / −0.03pp，无增益）**。→ R4→R5 明显恢复，**R5 起接近饱和、R6–R7 平台**；R6 是合理选择，R7 多一层无质量收益。
   - **rank128（旧配方 3 seeds，补 seed2 后）**：R6 think .9493±.0295 / macro .9831±.0098；R8 think .9676±.0347 / macro .9892±.0116（逐 seed 方差大，如 R6 think .9833/.9307/.9340）。相对 adapter r16 提升（R6 +2.6pp think/+0.9pp macro；R8 +6.9pp/+2.3pp），但仍低于 full（R6 −4.6pp/−1.5pp；R8 −2.6pp/−0.9pp）→ **“rank128 缩小差距但不稳”3 seeds 成立，不能称追平 full**。
   - **shared（旧配方 3 seeds）**：R6 think .9050±.0060 / macro .9683±.0020；R8 think .8889±.0216 / macro .9630±.0072 → 显著低于 full（think −9.0/−10.5pp、macro −3.0/−3.5pp），也略低于 adapter r16（macro −0.6/−0.3pp）→ **仅共享分支不足**在 3 seeds 下成立。
4. **F4（异构深度 / 异步流）：TTFB 早输出收益成立（0.35–0.48× lora_batched），但总延迟没有净收益、stream 异步本身无增益、质量略降。**
   - 模型 speak 2 / act 4 / think 8（共享 trunk 4 + 共享 R8 分支栈 + 每分支 LoRA r16；1.94M 参数）；3 seeds 质量 speak 1.0、think .9936、act .9878、macro .9938 → **达预注册质量门槛**，但低于同质 R6/R8（.9995/.9983；macro −0.57/−0.45pp）。
   - **H4a 通过**：het 最优 TTFB（het_serial）B=1 4.099ms vs lora_batched R8 9.059 / R6 9.026 → **0.452× / 0.454×**；B=128 2.515 vs 7.083 / 5.735 → **0.355× / 0.439×**（对同质串行 R6/R8 也为 0.42–0.55×）。
   - **H4b 未通过**：最优 het（het_batched）总 wall vs lora_batched R8：B=1 6.400 vs 5.949（**1.076× 慢 7.6%**）、B32 0.995×、B128 0.972× → B≤128 仅持平，只有 B512 0.640× 更快；vs R6 在 B≤128 慢 1.21–1.36×。
   - **H4c 未通过**：het_stream/het_serial 总 wall 1.01–1.15×、TTFB 1.00–1.03×（无增益）；stream 比 het_batched TTFB 早 4–9%（B≤128）但总 wall 慢 20–35% → 收益来自浅 speak 深度与分段 batch，不是 CUDA stream 并发。

## 1. F1：full 公平对照（`fork_more_f1.py`，独占窗口，2026-12-23 06:59–07:03）

### 1.1 设置与实现

- checkpoint：`fork_async_ckpt_{lora,full}_R{6,8}_s{0,1,2}.pt`（#4d 同批权重，不重训）。
- 方法：
  - `full_serial`：原 `ForkModel.forward`（full，三独立分支串行，baseline）；
  - `full_batched`（新）：三分支权重按 branch 堆叠（`(3, out, in)`），每层用 1 次 `bmm((3,BT,D),(3,D,out))` 做分组线性、1 次 batch=3B 的 SDPA（其余 o/fc1/fc2 同法）；每层 4 次分组 GEMM + 1 次 SDPA（对比串行 12 次线性 + 3 次 SDPA、Python 循环 3×）；数学与 full_serial 相同；
  - `full_compiled`：`torch.compile(full_serial, dynamic=True)`；
  - `full_batched_compiled`：`torch.compile(full_batched, dynamic=True)`；
  - `lora_serial` / `lora_batched`：既有实现（`ForkModel.forward` / `fork_async.forward_lora_batched`）；
  - `lora_compiled` / `lora_batched_compiled`：对 LoRA 同样做 `torch.compile(dynamic=True)`，用数值等价的函数式前向（把 LoRA 的 `scale` 预先折进 B 权重副本；原因见 1.4）。
- 正确性：固定 128 seqs 对 serial 参考 max abs logit diff：`full_batched` **1.53e-5**、`full_compiled` **1.10e-5**、`full_batched_compiled` **1.81e-5**、`lora_batched` **1.14e-5**、`lora_compiled` **1.14e-5**、`lora_batched_compiled` **8.58e-6**，全部 <1e-3（预注册门槛）；三任务 test acc 与 #4d 完全一致（见 `fork_more_tables.md`）。
- 计时：RTX 5080 独占；每 B 8 方法，5 轮 interleaved（正反交替），每轮前后 `cuda.synchronize()`；B=1 每轮 32 seqs（逐 seq 调用），B=32/128 每轮 2048 seqs，B=512 每轮 2048 seqs；每 seed 取中位数，3 seeds 均值±sd（ddof=1）；单位 ms/seq。`compile` 稳态前的一次性编译耗时不计入 ms/seq（见 1.4）。

### 1.2 主表（ms/seq；3 seeds 均值±sd；完整表见 `fork_more_tables.md` / `fork_more_f1.json`）

**R=6**

| 方法 | B=1 | B=32 | B=128 | B=512 |
|---|---:|---:|---:|---:|
| full_serial | 5.378±.009 | .1678±.0048 | .0400±.0002 | .0123±.0008 |
| full_batched | 3.644±.007 | .1166±.0059 | .0277±.0001 | .0143±.0000 |
| full_compiled | 2.779±.026 | .0787±.0005 | .0194±.0001 | **.0090±.0000** |
| **full_batched_compiled** | **1.454±.005** | **.0436±.0000** | **.0134±.0000** | .0106±.0000 |
| lora_serial | 9.343±.147 | .2915±.0058 | .0932±.0440 | .0238±.0105 |
| lora_batched | 4.753±.134 | .1431±.0022 | .0446±.0165 | .0178±.0004 |
| lora_compiled | 5.358±.435 | .1501±.0004 | .0486±.0257 | .0142±.0019 |
| lora_batched_compiled | 2.136±.014 | .0634±.0002 | .0231±.0110 | .0135±.0000 |

**R=8**

| 方法 | B=1 | B=32 | B=128 | B=512 |
|---|---:|---:|---:|---:|
| full_serial | 6.776±.065 | .2088±.0007 | .0503±.0001 | .0192±.0057 |
| full_batched | 4.464±.041 | .1380±.0003 | .0341±.0000 | .0184±.0002 |
| full_compiled | 3.508±.020 | .0990±.0005 | .0241±.0003 | **.0116±.0001** |
| **full_batched_compiled** | **1.719±.016** | **.0519±.0002** | **.0168±.0000** | .0137±.0001 |
| lora_serial | 15.02±2.59 | .3769±.0007 | .1014±.0221 | .0303±.0077 |
| lora_batched | 6.016±.118 | .1888±.0186 | .0494±.0097 | .0227±.0000 |
| lora_compiled | 8.162±.873 | .2138±.0008 | .0547±.0108 | .0169±.0001 |
| lora_batched_compiled | 2.926±.515 | .0783±.0002 | .0231±.0031 | .0174±.0000 |

（1.2 两张主表是首轮实测记录：B=128 的 LoRA 行含 R6 s2 的瞬时 outlier。替换复测后的 **clean B=128 值**见 1.5：R6 `lora_serial .0680 / lora_batched .0351 / lora_compiled .0337 / lora_batched_compiled .0168`；R8 `.0879 / .0439 / .0485 / .0214`；full 各行不变。1.4 与 1.5 表用 clean 值。）

### 1.3 预注册判读（best full vs best LoRA；比值 = full / lora，>1 表示 full 更快）

| R | B | best full（方法） | best full ms | best LoRA（方法） | best LoRA ms | best full / best LoRA | 判读 |
|---:|---:|---|---:|---|---:|---:|---|
| 6 | 1 | full_batched_compiled | 1.4536 | lora_batched_compiled | 2.1360 | **1.47×** | reversal_full_faster |
| 6 | 32 | full_batched_compiled | 0.0436 | lora_batched_compiled | 0.0634 | **1.45×** | reversal_full_faster |
| 6 | 128 | full_batched_compiled | 0.0134 | lora_batched_compiled | 0.0168 | **1.25×**（clean，见 1.5） | reversal_full_faster |
| 6 | 512 | full_compiled | 0.0090 | lora_batched_compiled | 0.0135 | **1.50×** | reversal_full_faster |
| 8 | 1 | full_batched_compiled | 1.7186 | lora_batched_compiled | 2.9257 | **1.70×** | reversal_full_faster |
| 8 | 32 | full_batched_compiled | 0.0519 | lora_batched_compiled | 0.0783 | **1.51×** | reversal_full_faster |
| 8 | 128 | full_batched_compiled | 0.0168 | lora_batched_compiled | 0.0214 | **1.27×**（clean，见 1.5） | reversal_full_faster |
| 8 | 512 | full_compiled | 0.0116 | lora_batched_compiled | 0.0174 | **1.50×** | reversal_full_faster |

- 预注册判据：`best_full ≤ 0.90×lora_batched` → 反转；`lora_batched ≤ 0.90×best_full` → LoRA 仍有优势。结果：R6、R8 的 B=1/32/128 全部为反转（`n_reversal=3, n_LoRA_advantage=0`），B=512 也反转。总判读 `reversal_full_faster`。B=128 两行用复测 clean 值（1.5）；首轮值因 R6 s2 的 lora 瞬时 outlier 为 1.72×（R6）/1.38×（R8），修正后 1.25×/1.27×，仍反转。
- 注：表中对 best LoRA 用了 `lora_batched_compiled`（同层级最公平；若只允许既有 `lora_batched` 则比值更大：full 快 1.7–3.6×，见 1.4 表）。B=128 的 LoRA 值已用复测 clean 值替换（1.5 节）；原首轮值中 R6 s2 的 lora 为瞬时 outlier。

### 1.4 分项对照（回应 lead 要求的 (a)–(d)；比值 = full / lora，>1 表示 full 更快）

| R | B | (a) full_batched / lora_batched | (b) full_batched_compiled / lora_batched_compiled | (c) best full / best LoRA | (d) full_compiled / lora_batched_compiled |
|---:|---:|---:|---:|---:|---:|
| 6 | 1 | 3.644 / 4.753 = **0.77×**（full 快 1.30×） | 1.454 / 2.136 = **0.68×**（full 快 1.47×） | **1.47×** | 2.779 / 2.136 = **1.30×**（full 快） |
| 6 | 32 | .1166 / .1431 = **0.82×**（full 快 1.23×） | .0436 / .0634 = **0.69×**（full 快 1.45×） | **1.45×** | .0787 / .0634 = **1.24×**（full 快） |
| 6 | 128 | .0277 / .0351 = **0.79×**（full 快 1.27×） | .0134 / .0168 = **0.80×**（full 快 1.25×） | **1.25×** | .0193 / .0168 = **1.15×**（LoRA batched+compile 快 1.15×；用复测 clean 值） |
| 6 | 512 | .0143 / .0178 = **0.80×**（full 快 1.24×） | .0106 / .0135 = **0.79×**（full 快 1.27×） | **1.50×** | .0090 / .0135 = **0.67×**（full 快 1.50×） |
| 8 | 1 | 4.464 / 6.016 = **0.74×**（full 快 1.35×） | 1.719 / 2.926 = **0.59×**（full 快 1.70×） | **1.70×** | 3.508 / 2.926 = **1.20×**（full 快） |
| 8 | 32 | .1380 / .1888 = **0.73×**（full 快 1.37×） | .0519 / .0783 = **0.66×**（full 快 1.51×） | **1.51×** | .0990 / .0783 = **1.26×**（full 快） |
| 8 | 128 | .0340 / .0439 = **0.78×**（full 快 1.29×） | .0168 / .0214 = **0.78×**（full 快 1.27×） | **1.27×** | .0238 / .0214 = **1.12×**（LoRA batched+compile 快 1.12×；用复测 clean 值） |
| 8 | 512 | .0184 / .0227 = **0.81×**（full 快 1.23×） | .0137 / .0174 = **0.79×**（full 快 1.27×） | **1.50×** | .0116 / .0174 = **0.67×**（full 快 1.50×） |

- (a) 即使都不 compile：`full_batched` 在全部 8 个 (R,B) 点都快于 `lora_batched`（clean 值 1.23–1.37×）。原因与 FLOPs 估算一致：LoRA 每层除共享 base 线性外还要多做 8 个低秩 bmm，FLOPs 估算比 full 高 15–16%；full 的 batch-3 分组线性只需 4 个 base GEMM/层。
- (b) 双方都 batched+compile 时 full 仍全部更快（clean 值 1.25–1.70×）。compile 对 LoRA 自身也有 ~2× 收益（B≤128），并非只对 full 有利。
- (d) 说明不要过度概括：只编译串行 full 时，**B≤128 是 `lora_batched_compiled` 快 1.11–1.30×**（B=1: R6 1.30×/R8 1.20×；B=32: 1.24×/1.26×；B=128: 1.15×/1.12×），**B=512 是 `full_compiled` 快 1.50×**；即“full_compiled 一定快于 lora_batched_compiled”不成立。`full_compiled` 相对 `full_serial` 的加速为 1.37–2.13×。
- 加速比（相对各自串行）：`full_batched/full_serial` 1.44–1.52×（B≤128），B=512 时 R6 0.86×（更慢）/R8 1.04×；`full_batched_compiled/full_serial` 2.99–4.02×（B≤128），B=512 1.16–1.40×；`lora_batched_compiled/lora_batched` 1.93–2.41×（B≤128），B=512 1.30–1.32×。

### 1.5 异常值、B=128 复测与稳健性

**短独占 slot 复测（07:07，seeds 1,2，仅 B=128，7 轮，`fork_more_f1_recheck.json/.log`）**：确认首轮 R6 s2 的 lora 高值（lora_batched 0.0636 / lora_batched_compiled 0.0358）是瞬时干扰——复测 s1/s2：R6 `lora_batched` 0.0352/0.0349、`lora_batched_compiled` 0.0169/0.0167；R8 `lora_batched` 0.0440/0.0440、`lora_batched_compiled` 0.0214/0.0214；full 各值不变（R6 `full_batched_compiled` 0.0134/0.0134；R8 0.0168/0.0168）。

**clean B=128 均值（full 用原值；LoRA s1/s2 用复测、s0 用原值）**：

| R | full_batched | lora_batched | (a) full/lora | full_batched_compiled | lora_batched_compiled | (b) | full_compiled | lora_batched_compiled | (d) | best full | best LoRA | (c) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | .0277 | .0351 | **0.79×**（full 1.27×） | .0134 | .0168 | **0.80×**（full 1.25×） | .0193 | .0168 | **1.15×**（LoRA 快） | .0134 | .0168 | **0.80×**（full 1.25×） |
| 8 | .0340 | .0439 | **0.78×**（full 1.29×） | .0168 | .0214 | **0.78×**（full 1.27×） | .0238 | .0214 | **1.12×**（LoRA 快） | .0168 | .0214 | **0.78×**（full 1.27×） |

→ 用复测替换 outlier 后，B=128 的三项同层级/最优对照仍是 full 更快（1.25–1.29×），且 (d) 变为一致的“B≤128 LoRA batched+compile 更快、B=512 full_compiled 更快”。

- 逐 seed 值（`fork_more_tables.md` 逐 seed 表 / `fork_more_f1.json`）：`full_batched_compiled`、`full_compiled`、`full_batched` 的逐 seed 抖动 ≤1%（如 R6 B1 `full_batched_compiled` 1.4503/1.4507/1.4596；B128 0.0134/0.0133/0.0134）。
- LoRA 的串行/batched 路径在 B=1/32 的逐 seed 抖动较大：R8 `lora_serial` B1 12.04/16.69/16.34 ms（±2.59），`lora_compiled` B1 7.18/8.86/8.45；R6 `lora_batched` B128 首轮 0.0351/0.0350/**0.0636**、`lora_batched_compiled` 0.0168/0.0167/**0.0358**（s2 约 2× 异常；复测 s1/s2 为 0.0352/0.0349 与 0.0169/0.0167，见上）。这些是 B=1 的 Python 发射路径（受主机 CPU 调度影响）与个别 B=128 采样窗口受扰动的表现（同窗口内 full 路径不受影响；未观察到其它进程占 GPU，可能是主机 CPU 短暂竞争）。
- 稳健性：即使对每个 (R,B) 取最慢 seed 的 LoRA 值与最快 seed 的 full 值比较，R6 B128: full 0.0134 vs lora_batched_compiled 0.0358 → full 仍快 2.67×；其余点更悬殊。**反转结论不依赖 outlier 处理。**
- 与 #4d 绝对值差异：本次 `full_serial` R6 B1 5.38 vs #4d 7.75；B32 .1678 vs .271；B128 .0400 vs .0618；`lora_batched` 4.75/0.143/0.0446 vs 6.84/0.219/0.0474。#4d 未记录独占/空闲状态，且其 `full_serial` 在 B=1/32 这样的 CPU 发射受限点更慢，符合“当时有其它负载”的解释；无法回查验证，故本报告不把 #4d 绝对值与本轮混比。跨轮稳定的只有本次独占窗口内的同轮 interleaved 对比。

### 1.6 编译细节（诚实披露）

- `torch.compile` 在本机（torch 2.9.1+cu128, RTX 5080, triton 3.9）需要先把 `TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR` 指到 ASCII 路径：torchinductor 默认 cache 路径含非 ASCII Windows 用户名，Triton 读取环境变量时以 UTF-8 解码失败（`UnicodeDecodeError`）；脚本在 import torch 前设置（`%TEMP%\triton_cache_fork`、`%TEMP%\torchinductor_fork`）。
- LoRA 的原始 `nn.Module` 前向在该环境直接 compile 时，Inductor 因 `lora.scale`（Python float 属性）进入图而走到 CPU C++ codegen，报 `Compiler: cl is not found`；把 `scale` 预折进 B 权重副本的**数值等价函数式前向**后可编译（correctness 对拍 ≤1.14e-5，见 1.1）。因此 `lora_compiled`/`lora_batched_compiled` 编译的是等价函数而非原 `ForkModel.forward`；`full_*` 编译的是原实现。这是工程实现细节，不影响“同层级优化后对比”的结论，但如实披露。
- 稳态前一次性编译耗时（冷启动，含当时其它负载；预热日志 `fork_more_f1_prewarm.log`）：`full_compiled` R6 9.8s / R8 21.3s；`full_batched_compiled` R6 1.6s / R8 16.9s；`lora_compiled` R6 36.7s / R8 32.3s；`lora_batched_compiled` R6 26.6s / R8 20.8s。同形状后续 seed 命中 FX 缓存（~0.0s 记录 + 进程内加载 ~1–2s）。故 compile 的稳态收益需以足够多 forward 摊销；单次 B=1 冷启动不划算。

---

## 2. F2：非对称 5 类 action loss（`fork_more_f2.py`）

### 2.1 设计（预注册主损失 + 一处跑后 exploratory 修订）

- 5 类头：4 个动作类 + abstain（类 4）；代价：正确动作 0、错行动 `r`、弃权 1；r∈{5,10}（5:1、10:1）。Bayes 最优决策：`p_max ≥ 1−1/r` 才行动（5:1→.8；10:1→.9），否则弃权。
- **主损失（预注册）**：期望代价归一化 `L_act5 = E[cost]/r = 1 − p_true − (1−1/r)·p_abstain`；总损失 `=(CE_speak + CE_think + L_act5)/3`；从头训练 1000 步（#4d 配方：24k train seed101、bs256、lr1.5e-3 cosine、warmup100、wd.01；3 seeds）；lora R6 与 full R6 × r∈{5,10} = 12 runs。
- **决策**：5 类 argmax（类 4 → 弃权）。同时报“前 4 logits argmax”的 act4 准确率（动作表征质量）与 5 类决策准确率（弃权计错）。
- **exploratory 修订（跑后加入，明确不替代预注册主结果）**：主损失从零训练出现坍缩（见 2.2），故加一个 **CE 锚定**变体：`loss = (CE_speak + CE_think + CE_act4)/3 + L_act5`（λ=1；CE_act4 为前 4 logits 的普通 CE；其余配方相同，12 runs）。目的：分离“损失形式导致动作学不会”与“5 类头/代价信号本身能否学出弃权”。
- 基线（同一 3k test，3 seeds；4 类 #4d 模型 lora R6/full R6）：`raw Bayes`（p_max≥1−1/r）、`calibrated Bayes`（温度在 val 2k seed303 上按 NLL 拟合后同阈值）、`val 选阈值`（在 val 校准置信上最小化期望代价选阈）、`冻结 gate`（`fork_action_cost.train_gate`，r 分别取 5/10，500 步、val 早停）、`端到端 gate`（`fork_gate_ft.py`：5:1 用既有 `fork_gate_ft.json`；10:1 新跑 `--c_wrong 10` → `fork_more_gateft10.json`）。评估由 `fork_more_f2.py --mode eval` 完成：先以 CPU 版（`--device cpu`）跑出并与 #4c 的 GPU 结果对齐（full r5 cal .0637、raw .0657、valopt .0660、frozen gate .0794、e2e .0772 与 #4c 完全一致）；GPU 恢复后（11:38–11:39）用 `--mode eval`（CUDA）重跑并覆盖为最终 `fork_more_f2.json` / `fork_more_f2_anchored.json`（补入 10:1 e2e gate；仅 full r10 冻结 gate 因 CUDA 随机性从 CPU 的 .1494 变为 **.1531**，其余数值一致；**结论不变**）。

### 2.2 主结果（预注册 L_act5 纯期望代价，3 seeds 均值±sd）：**坍缩/失败（负结果）**

| variant | r | expected_cost | coverage | selective_err | act4_acc | decision_acc | macro4 | abstain_rate | ECE(4类) | ECE(5类) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lora R6 | 5 | **0.8378±.1602** | 0.180±.170 | 0.0153 | 0.5359±.1420 | 0.1764 | 0.8424 | 0.820 | 0.3386 | 0.8231 |
| lora R6 | 10 | **0.9244±.1309** | 0.080±.139 | 0.0019 | 0.4462±.1322 | 0.0796 | 0.8109 | 0.920 | 0.3368 | 0.9201 |
| full R6 | 5 | **1.0000±0** | 0.000 | 0.0000 | 0.2859±.0399 | 0.0000 | 0.7611 | 1.000 | 0.2001 | 1.0000 |
| full R6 | 10 | **1.0000±0** | 0.000 | 0.0000 | 0.2771±.0302 | 0.0000 | 0.7574 | 1.000 | 0.2457 | 1.0000 |

- full 6/6 runs 全部学到“**永远弃权**”（coverage 0、decision_acc 0，cost=1.0）；lora 4/6 runs 永远弃权，另 2 runs 部分弃权（coverage .337 / .240、act4 .60 / .59）。
- act4 准确率：full 约 .28（≈4 类随机 .25；甚至低于常数多数类），lora .45–.54；而 speak/think 仍学得好（speak 1.0、think ≈.999）。ECE 退化（5 类 ECE .82–1.0；4 类 .20–.45）——模型对所有样本都“自信地弃权”（conf≈1、correct=0）。
- **机制**：r=5/10 时弃权相对代价仅 1/r（.2/.1）；训练早期动作分类尚未学会时，把样本路由到弃权即可把 act 项损失立刻降到 1−1/r（纯弃权 loss=.2 / .1，远低于随机分类的 ~.8 / ~.9），而 speak/think 的 CE 照常收敛。故除 speak/think 外的动作头停在“弃权/弱分类”的局部最优。这不是测试泛化问题：训练 2k 上 lora s0 act4 也只有 .591（val .614），train act5 loss=.133。**带弃权代价的期望代价损失从零训练，在本 toy 会坍缩到弃权。**

### 2.3 Exploratory：CE 锚定 + expected-cost（lora r5/r10 与 full r5/r10 各 3 seeds；全部完成）

| variant | r | n | expected_cost | coverage | selective_err | act4_acc | decision_acc | macro4 | speak / think | abstain_rate | mean p_abstain | ECE(4类) | ECE(5类) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| lora R6 | 5 | 3 | **0.0097±.0009** | 1.000±.000 | 0.0019 | 0.9980±.0003 | 0.9979 | 0.9973 | 1.000 / .9938 | 0.000 | 0.0003 | 0.0017 | 0.0017 |
| lora R6 | 10 | 3 | **0.0256±.0243** | 0.998±.003 | 0.0023 | 0.9969±.0029 | 0.9954 | 0.9966 | 1.000 / .9930 | 0.002 | 0.0030 | 0.0022 | 0.0030 |
| full R6 | 5 | 3 | **0.0869±.0290** | 0.997±.001 | 0.0168 | 0.9817±.0055 | 0.9802 | 0.9909 | 1.000 / .9909 | 0.003 | 0.0041 | 0.0107 | 0.0101 |
| full R6 | 10 | 3 | **0.1044±.0524** | 0.989±.003 | 0.0094 | 0.9878±.0050 | 0.9796 | 0.9921 | 1.000 / .9884 | 0.011 | 0.0117 | 0.0071 | 0.0116 |

*lora r10 锚定逐 seed cost：.0283 / .0000 / .0483（s1 act4 1.0000、s2 .9943）；3 seeds 均值 .0256±.0243。全部 12 runs 已训完（`fork_more_f2b_ckpt_*_r{5,10}_s{0,1,2}.pt`）。

- CE 锚定避免了坍缩：动作表征恢复到同档（lora act4 .9980/.9969 vs 4 类 .9997；full .9817/.9878 vs 4 类 .9841），speak 1.0。但**它学成的是“几乎从不弃权”的高置信分类器**：lora coverage 1.000（r5；mean p_abstain 0.0003）/ 0.998（r10；p_abstain .003）；full coverage .989–.997（mean p_abstain .004–.012）。期望代价几乎就是 r×错误率：
  - full r5：.0869（且逐 seed .0707/.0697/.1203 方差大）= 5×1.68% 错误 + 0.3% 弃权；r10：.1044 = 10×0.94% + 1.1%×1（s2 特别差 .1643）。
  - lora r5：.0097 ≈ 5×0.19%；r10：.0256 ≈ 10×0.23% + 0.2%×1（逐 seed .0283 / .0000 / .0483）；baseline 4 类错误仅 0.03%。
- **没有学到“在该弃权的样本上弃权”**：训练集可被高置信记住，abstain 项在训练中几乎从不是最优 → abstain logit 被压到很低；测试错误主要来自泛化/高置信错分，5 类头无法识别，故弃权信号近乎为零。ECE(4类) 也没有改善（full 锚定 .0107/.0071 vs 4 类 raw .0070 / cal .0041；lora 锚定 .0017/.0031 vs 4 类 .0010/.0003）——温度校准仍然是更有效的校准工具。

### 2.4 基线对照与预注册判读

**4 类 #4d 模型基线（3 seeds 均值；expected_cost / coverage / selective_err）**

| variant | r | always act | raw Bayes 阈值 | calibrated Bayes 阈值 | val 选阈值(cal) | 冻结 gate | 端到端 gate 微调 |
|---|---:|---|---|---|---|---|---|
| lora R6 | 5 | .0017 / 1.0 / .0003 | **.0010** / 1.0 / .0001 | .0012 / 1.0 / .0002 | .0016 / 1.0 / .0002 | .0017 / 1.0 / .0003 | .0011 / 1.0 / .0002 |
| lora R6 | 10 | .0033 / 1.0 / .0003 | .0016 / .998 / .0000 | **.0013** / 1.0 / .0001 | .0027 / 1.0 / .0002 | .0033 / 1.0 / .0003 | .0022 / 1.0 / .0002 |
| full R6 | 5 | .0794 / 1.0 / .0159 | .0657 / .979 / .0093 | **.0637** / .971 / .0072 | .0660 / .973 / .0082 | .0794 / 1.0 / .0159 | .0772 / 1.0 / .0154 |
| full R6 | 10 | .1589 / 1.0 / .0159 | .0944 / .966 / .0063 | **.0902** / .952 / .0046 | .0919 / .954 / .0049 | .1531 / .999 / .0152 | .1500 / 1.0 / .0150 |

（4 类模型质量：lora macro4 .9995 / act4 .9997 / ECE raw→cal .0010→.0003；full macro4 .9916 / act4 .9841 / ECE raw→cal .0070→.0041；与 #4c 一致。10:1 两列为 GPU eval 最终值；full r10 冻结 gate .1531 与 CPU eval 的 .1494 因 CUDA 随机性略异。）

**预注册判据**（act5 的 expected_cost 比最佳基线低 ≥10% 相对且 >0.0005 绝对，且 macro4/speak/think 不降 >0.5pp）：

| variant | r | 最佳基线（方法） | act5 主结果 cost | 判读 | act5 锚定 cost | 判读（exploratory） |
|---|---:|---|---:|---|---:|---|
| lora R6 | 5 | .0010（raw Bayes） | .8378（37× 更差） | negative | .0097（9.7× 更差） | negative |
| lora R6 | 10 | .0013（cal Bayes） | .9244（~700×） | negative | .0256（~20×） | negative |
| full R6 | 5 | .0637（cal Bayes） | 1.0000 | negative | .0869（+36.5%） | negative |
| full R6 | 10 | .0902（cal Bayes） | 1.0000 | negative | .1044（+15.8%） | negative |

- **主结果（预注册）：4/4 组合 negative，且是灾难性坍缩。** 与 #4c/#4d 的基线相比，纯 5 类期望代价训练的期望代价高 1–3 个数量级。
- **CE 锚定（exploratory）：4/4 组合 non-positive（按判据均为 negative）。** full：r5 .0869 比最佳阈值 .0637 差 36.5%，也差于 raw .0657 / valopt .0660 / 端到端 gate .0772 / 冻结 gate .0794；r10 .1044 比 cal .0902 差 15.8%（好于 always-act .1589、冻结 gate .1531 与端到端 gate .1500，但这些不是最佳基线）。lora：r5 .0097 vs .0010（9.7×；e2e gate .0011）、r10 .0256 vs .0013（~20×；e2e gate .0022）。macro4 条件满足（full .9909/.9921 vs .9916；lora .9973/.9966 vs .9995，降 ≤0.34pp 但代价反而更差）。ECE 亦无改善。
- **结论**：**把 abstain 写进 5 类 softmax、用期望代价端到端训练，在本 toy 没有产生优于置信阈值/校准的保守行动策略。** 纯代价损失会坍缩到弃权（动作学不会）；加 CE 锚后不再坍缩，但学成的是高置信分类器、几乎不弃权，期望代价高于简单的 raw/calibrated 置信阈值（full 5:1 高 36%，10:1 高 16%；lora 高约 10–20×）。这与 #4c（冻结/端到端 gate 未超阈值、温度校准最有效）一致；并且解释了为什么：在这个可记忆 toy 上训练集几乎总可高置信答对，abstain 类在训练中得不到“该弃权”的信号，而测试错误往往是高置信错分，5 类头无从识别。**#4c 留下的“5 类端到端分类损失未测”现已补测：负结果。** 真实动作/非对称代价仍未测。

**10:1 端到端 gate 补充（`fork_more_gateft10.json`，3 seeds；`fork_gate_ft.py --c_wrong 10`，其余同 5:1：300 步全参微调 + Gate）**：full gate cost **.1500±.1401**、coverage 1.000、selective_err .0150、test_macro .9925、test_act .9850（逐 seed gate cost .1067/.0367/.3067；同脚本 raw Bayes .0959）；lora gate cost **.0022±.0038**、coverage 1.000、err .0002、test_macro .9997（逐 seed 0/0/.0067）。→ **10:1 下端到端 gate 微调同样未超阈值**：full .1500 差于 cal 阈值 .0902（+66%）、raw .0944、valopt .0919，只比 always-act .1589 略好；lora .0022 差于 cal .0013（约 1.7×）。这与 5:1 的 #4c/#4d 结论一致，且 5 类主结果/锚定均未改变这一格局。

## 3. F3：适配消融 / 补 seed

> **状态（11:39）：F3 全部完成。** 新变体 33/33 runs（lora_r8 R6/R8 各 3、lora_r32 R6/R8 各 3、lora_ln R6/R8 各 3、adapter_lora R6/R8 各 3、lora_R4/R5/R7 各 3）＋补 seed：rank128 seed2（R6/R8，2 runs）、shared seeds 1/2（R6/R8，4 runs）；gateft10、最终 GPU eval 也已完成（见 2.4）。

### 3.1 变体定义（#4d 同配方：24k train、act=think、bs256、1000 步、lr1.5e-3 cosine、warmup100、wd.01、seeds 0/1/2、test 3k）

- `lora_r8` / `lora_r32`：LoRA rank 8 / 32（α 固定 16 → scale=α/r=2.0 / 0.5），其余同 LoRA r16；
- `lora_ln`：LoRA r16 + **per-branch LayerNorm**：每分支每层在进入共享 block 前加一个独立 `LayerNorm(d)`（affine，初始恒等）；`z ← block_lora(blk, LN_b(z), lora[b][i])`；
- `adapter_lora`：LoRA r16 后接既有 bottleneck `Adapter(d, r=16)`（每分支每层，`z ← block_lora(...); z ← adapter[b][i](z)`）；
- `lora` R4/R5/R7：同 LoRA r16 仅改深度。

### 3.2 已得结果（3k test，均值±sd）

| 变体 | R | n | params | speak | think | act | macro | vs LoRA r16 锚点（macro / think） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LoRA r8 | 6 | 3 | 1,550,228 | 1.0000±0 | .9982±.0016 | .9991±.0005 | **.9991±.0007** | −0.04pp / −0.07pp |
| LoRA r8 | 8 | 3 | 1,888,404 | 1.0000±0 | .9978±.0019 | .9993±.0006 | **.9990±.0008** | +0.07pp / +0.15pp |
| LoRA r32 | 6 | 3 | 2,213,780 | 1.0000±0 | .9963±.0027 | .9988±.0007 | **.9984±.0010** | −0.11pp / −0.26pp |
| LoRA r32 | 8 | 3 | 2,773,140 | 1.0000±0 | .9979±.0011 | 1.0000±0 | **.9993±.0004** | +0.10pp / +0.16pp |
| adapter+LoRA | 6 | 3 | 1,852,340 | 1.0000±0 | .9974±.0010 | .9991±.0005 | **.9989±.0004** | −0.06pp / −0.15pp |
| adapter+LoRA | 8 | 3 | 2,291,220 | 1.0000±0 | .9940±.0077 | .9967±.0044 | **.9969±.0040** | −0.14pp / −0.23pp |
| **LoRA r16 + per-branch LN（进 block 前 LN）** | 6 | 3 | 1,776,020 | 1.0000±0 | **.9698±.0172** | .9829±.0096 | **.9842±.0090** | **−1.53pp / −2.92pp** |
| **LoRA r16 + per-branch LN（进 block 前 LN）** | 8 | 3 | 2,189,460 | 1.0000±0 | **.9638±.0200** | .9797±.0112 | **.9811±.0103** | **−1.72pp / −3.25pp** |
| LoRA r16 | 4 | 3 | 1,359,508 | 1.0000±0 | .9800±.0163 | .9882±.0082 | **.9894±.0082** | −1.01pp / −0.89pp（vs r16 R6） |
| LoRA r16 | 5 | 3 | 1,565,460 | 1.0000±0 | .9956±.0044 | .9978±.0024 | **.9978±.0022** | −0.17pp / −0.33pp（vs r16 R6） |
| LoRA r16 | 7 | 3 | 1,977,364 | 1.0000±0 | .9986±.0008 | .9996±.0002 | **.9994±.0003** | −0.06pp / −0.03pp（vs r16 R6） |
| LoRA r16（#4d 锚点） | 6 | 3 | 1,771,412 | 1.0000±0 | .9989±.0008 | .9997±.0003 | .9995±.0003 | — |
| LoRA r16（#4d 锚点） | 8 | 3 | 2,183,316 | 1.0000±0 | .9963±.0052 | .9987±.0017 | .9983±.0023 | — |
| full（#4d 锚点） | 6 | 3 | 2,915,732 | 1.0000±0 | .9906±.0065 | .9841±.0149 | .9916±.0068 | — |
| full（#4d 锚点） | 8 | 3 | 3,709,076 | 1.0000±0 | .9979±.0020 | .9921±.0013 | .9967±.0006 | — |

*以上全部 n=3（F3 33/33）。逐 seed 值见 `fork_more_f3.json`、`fork_more_f3_partB.json` 与 `fork_more_tables.md`；`lora_ln` 逐 seed macro：R6 .9742/.9869/.9916、R8 .9918/.9806/.9711（think R8 .9850/.9610/.9453）；`adapter_lora R8` 逐 seed macro .9923/.9983/1.0000；`LoRA R4` 逐 seed macro .9801/.9928/.9953、think .9613/.9873/.9913；`LoRA R5` 逐 seed macro .9987/.9952/.9994、think .9970/.9907/.9990；`LoRA R7` 逐 seed macro .9990/.9996/.9996、think .9977/.9990/.9990。

**参数 / 解析 FLOPs 估算**（`fork_exits.analytic_flops` 同口径；full 为 103.8M(R6)/132.1M(R8)）：`lora_r8` 1.55M/1.89M 参数（r16 的 87%/86%）、FLOPs 111.8M/142.7M = **full 的 1.08×**；`lora_r16` 1.77M/2.18M、119.7M/153.4M = 1.15–1.16×；`lora_r32` 2.21M/2.77M、135.7M/174.6M = 1.31–1.32×；`adapter_lora R6` 1.85M、122.4M = 1.18×；`lora_ln R6/R8` 1.78M/2.19M（各 +4,608/+6,144 个 LN 参数）、矩阵 FLOPs 与 r16 同（~119.7M/153.4M；LN elementwise 未计）。→ **rank8 把 LoRA 相对 full 的 FLOPs 开销从 +15–16% 降到 +8%，参数更省、质量同档**（但仍高于 full 的 FLOPs 约 8%，并不省算力）。

### 3.3 预注册判读（仅就已得项）

- **rank 扫描（r8 / r16 / r32）**：全部落在 macro .9983–.9995、think .9963–.9989 的窄带内；R6 上 r8 −0.04pp、r32 −0.11pp（macro，vs r16）；R8 上 r8 +0.07pp、r32 +0.10pp。全部 |Δmacro| ≤0.11pp、|Δthink| ≤0.26pp，均 <0.5pp 判据 → **rank 8–32 同档，LoRA 的达标不依赖 rank 调参**。参数：r8 为 r16 的 87%（R6）/86%（R8）；r32 为 125%/127% 但**没有质量增益**（R6 反而略低）；r16 是合理的性价比点。
- **per-branch LayerNorm（定义：每分支每层在进入共享 block 前加独立 `LayerNorm(d)`，初始恒等）：负结果（R6、R8 一致）。** R6：macro **.9842±.0090**、think **.9698±.0172**、act .9829±.0096（vs LoRA r16 .9995/.9989/.9997 → macro −1.53pp、think −2.92pp、act −1.68pp；逐 seed macro .9742/.9869/.9916）。R8：macro **.9811±.0103**、think **.9638±.0200**、act .9797±.0112（vs r16 .9983/.9963/.9987 → macro −1.72pp、think −3.25pp、act −1.90pp；逐 seed macro .9918/.9806/.9711）。该形式显著有害——可能因为每层都在进入 block 前把残差流重新归一化，削弱了残差恒等路径/尺度信息；注意这不是“把 block 内部 ln1/ln2 换成 per-branch affine”的定义（后者未测）。
- **adapter+LoRA（R6 与 R8 均完成）**：R6 think −0.15pp、macro −0.06pp（params 1,852,340，+80,928/+4.6%）；R8 think −0.23pp、macro −0.14pp（params 2,291,220，+107,904/+4.9%；逐 seed macro .9923/.9983/1.0000 方差较大）→ 两深度均 **无增益**（均值略低，均在 0.5pp 判据内），参数更多。
- **R4/R5/R7（LoRA r16 深度曲线，R4–R7 全部 3 seeds）**：**R4 欠拟合**：macro .9894±.0082、think .9800±.0163、act .9882±.0082（vs R6 −1.01pp / −0.89pp；逐 seed macro .9801/.9928/.9953 方差大）。**R5 基本追平 R6**：macro .9978±.0022、think .9956±.0044、act .9978±.0024（vs R6 −0.17pp / −0.33pp）。**R6** macro .9995 / think .9989。**R7 与 R6 持平、无增益**：macro .9994±.0003、think .9986±.0008、act .9996±.0002（vs R6 −0.06pp / −0.03pp；逐 seed macro .9990/.9996/.9996）。→ 深度曲线 R4→R5 明显恢复、**R5 起接近饱和，R6–R7 平台（R5→R6 +0.17pp，R6→R7 −0.06pp）**；R4 不完全够；**R6 是合理选择**，R7 多一层深度无质量收益（参数 1.98M vs 1.77M）。
- **旧配方补 seed（rank128 seed2、shared seeds 1,2；与旧 runs 合并为 3 seeds；`fork_more_rank128_runs.json`、`fork_more_shared_runs.json`，旧配方 act=v0、20k train、1000 步，与 #4d act=think 不可横比，只能与同为旧配方的 `fork_exits_summary.json` 锚点比）**：

| 模型 | R | n | params | think | act | macro | 逐 seed think / macro |
|---|---:|---:|---:|---:|---:|---:|---|
| adapter rank128 | 6 | 3 | 1,928,084 | **.9493±.0295** | 1.0000 | **.9831±.0098** | think .9833/.9307/.9340；macro .9944/.9769/.9780 |
| adapter rank128 | 8 | 3 | 2,392,212 | **.9676±.0347** | 1.0000 | **.9892±.0116** | think .9297/.9977/.9750；macro .9766/.9992/.9918 |
| shared | 6 | 3 | 1,329,044 | **.9050±.0060** | 1.0000 | **.9683±.0020** | think .9107/.8987/.9057；macro .9702/.9662/.9686 |
| shared | 8 | 3 | 1,593,492 | **.8889±.0216** | 1.0000 | **.9630±.0072** | — |
| 旧配方锚点 full | 6 | 3 | 2,915,732 | .9953 | 1.0000 | .9984 | `fork_exits_summary.json` |
| 旧配方锚点 full | 8 | 3 | 3,709,076 | .9938 | 1.0000 | .9979 | 同上 |
| 旧配方锚点 adapter r16 | 6 | 3 | 1,409,972 | .9232 | 1.0000 | .9744 | 同上 |
| 旧配方锚点 adapter r16 | 8 | 3 | 1,701,396 | .8984 | 1.0000 | .9661 | 同上 |

  - **rank128（3 seeds）：旧 2-seed 读法“缩小差距但不稳”在 3 seeds 下成立，但不能称追平 full。** 相对 adapter r16：R6 think +2.6pp / macro +0.9pp、R8 think +6.9pp / macro +2.3pp；但相对 full 仍低 R6 think −4.6pp / macro −1.5pp、R8 think −2.6pp / macro −0.9pp；且 seed 方差很大（R6 think .9307–.9833、macro .9769–.9944；R8 think .9297–.9977、macro .9766–.9992；sd macro ≈.010–.012）——有的 seed 接近 full（R8 s1 .9977/.9992），有的远低（R6 s1 .9307/.9769）。补入 seed2 后均值较旧 2-seed 略降（R6 think .957→.949、macro .9857→.9831；R8 think .9637→.9676、macro .988→.9892）。
  - **shared（仅共享分支+heads，无每分支适配；3 seeds）：显著低于 full，也略低于 adapter r16。** think .9050(R6)/.8889(R8)、macro .9683/.9630 vs full .9953/.9938、.9984/.9979（think −9.0/−10.5pp、macro −3.0/−3.5pp）；vs adapter r16：think −1.8pp(R6)/−1.0pp(R8)、macro −0.6pp/−0.3pp。旧 1-seed 的 R6 think .9107 略偏乐观（3-seed .9050）；**“只共享分支不足、需要分支专属适配/容量”在 3 seeds 下成立**（但 adapter/LoRA 也只部分补回，见上）。
- 说明：33 个新变体 runs 与 #4d 锚点同配方同 seeds，可直接横比；旧配方补 seed 行只与 `fork_exits_summary.json` 的旧配方锚点横比。

## 4. F4：异构深度 / 真异步流（`fork_more_het.py`，独占窗口 07:03–07:04 + 07:51–07:52）

### 4.1 模型、训练与质量

- 主配置（按 lead 指定的唯一干净配置）：共享 trunk 4 层 + 共享分支 block 栈 R=8 + 每分支每层 LoRA r16；**分支深度异构：speak 2 / act 4 / think 8**（总深度 6/8/12；各分支 LoRA 只加在其用到的层上：2+4+8=14 个 LoRA 层）。参数量 **1,937,556**（LoRA R8 同质 2,183,316；LoRA R6 1,771,412；full R8 3,709,076）。
- 训练：#4d 同配方（24k train seed101、act=think、bs256、1000 步、AdamW lr1.5e-3 cosine、warmup100、wd.01、3 seeds 0/1/2；test 3k seed202）。
- 逐 seed：s0 macro .9946（speak 1.0 / think .9927 / act .9910）；s1 .9961（1.0 / .9940 / .9943）；s2 .9907（1.0 / .9940 / .9780）。
- **3 seeds 均值±sd**：speak **1.0000±0**、think **.9936±.0008**、act **.9878±.0086**、macro **.9938±.0028**。
- 预注册质量门槛（speak≥.995, act≥.980, think≥.985, macro≥.990）**全部通过**；但低于同质 LoRA R6（macro .9995±.0003，think .9989，act .9997）与 R8（.9983±.0023，think .9963，act .9987）：macro −0.57pp / −0.45pp，act −1.2pp / −1.1pp，think −0.53pp / −0.27pp。→ **达门槛但非同档最优质量**（异构浅 act 4 层与浅 speak 训练下质量略降）。

### 4.2 执行方式与正确性

- `het_serial`：trunk 后 speak(2 层)→act(4 层)→think(8 层) 串行；`het_stream`：trunk 后三分支各占一个 CUDA stream 并发；`het_batched`：分层分段 batch 向量化（层 0–1 用 3B → speak head；层 2–3 用 2B（act,think）→ act head；层 4–7 用 B（think）→ think head）。
- 同进程同轮 interleaved 对照：同质 `lora_serial`/`lora_batched` R6、R8（#4d checkpoint）。
- 正确性（相对 serial 参考，128 seqs）：`het_serial` 0.0、`het_stream` 0.0、`het_batched` **9.06e-6**、`lora_batched_R6` 1.14e-5、`lora_batched_R8` 9.54e-6（全部 <1e-3）。
- 计时：独占窗口；wall：B∈{1,32,128,512}，5 轮 interleaved 中位数/seed，3 seeds 均值±sd（ms/seq）。事件：每 B 5 轮×1 batch，CUDA events；**TTFB = 请求开始（含 trunk）→ speak 就绪；TTA = 请求开始 → 全部输出就绪；TFO(fork) = fork 点 → speak 就绪**。`lora_batched` 是同步整批前向，无中间输出，故其 TTFB=TTA=前向总时长（这是其定义，不是为其辩护的估计）。

### 4.3 wall-clock（ms/seq，3 seeds 均值±sd）

| 方法 | B=1 | B=32 | B=128 | B=512 |
|---|---:|---:|---:|---:|
| het_serial | 7.529±.033 | .2302±.0007 | .0549±.0001 | .0172±.0021 |
| het_stream | 8.636±1.607 | .2361±.0010 | .0564±.0001 | .0174±.0024 |
| **het_batched** | **6.400±1.285** | **.1767±.0010** | **.0427±.0002** | **.0145±.0006** |
| lora_serial_R6 | 10.359±1.789 | .2869±.0015 | .0683±.0002 | .0213±.0026 |
| lora_batched_R6 | 4.723±.106 | .1428±.0009 | .0351±.0001 | .0175±.0001 |
| lora_serial_R8 | 12.067±.087 | .3955±.0414 | .0881±.0003 | .0281±.0025 |
| lora_batched_R8 | 5.949±.098 | .1776±.0005 | .0439±.0001 | .0226±.0001 |

### 4.4 TTFB / TTA（CUDA events，ms，3 seeds 均值±sd；TTFB 含 trunk）

| 方法 | B=1 TTFB | B=1 TTA | B=128 TTFB | B=128 TTA | B=512 TTFB | B=512 TTA |
|---|---:|---:|---:|---:|---:|---:|
| het_serial | **4.099±1.581** | 15.275±5.684 | **2.515±.564** | 9.307±2.174 | **2.662±.442** | 9.671±1.717 |
| het_stream | 4.124±1.516 | 15.344±5.570 | 2.585±.564 | 9.423±2.238 | 2.672±.428 | 9.915±1.666 |
| het_batched | 4.518±1.811 | **11.337±4.595** | 2.786±.529 | **6.952±1.342** | 3.867±.174 | **7.908±.671** |
| lora_serial_R6 | 7.779±2.931 | 18.946±7.065 | 4.747±1.054 | 11.508±2.704 | 5.005±.906 | 12.122±2.089 |
| lora_batched_R6 | 9.026±2.940 | 9.026±2.940 | 5.735±1.087 | 5.735±1.087 | 9.220±.211 | 9.220±.211 |
| lora_serial_R8 | 7.510±.035 | 19.115±.078 | 5.924±1.315 | 14.876±3.355 | 6.102±1.046 | 15.552±2.714 |
| lora_batched_R8 | 9.059±.036 | 9.059±.036 | 7.083±1.391 | 7.083±1.391 | 11.762±.168 | 11.762±.168 |

- 注：事件计时是单 batch、每点 5 轮，绝对值含 ~1–2ms 的 event/sync 固定开销且跨 seed 方差大（如 het_serial B1 TTFB 4.10±1.58）；B=1/32 的串行类事件值尤其受主机 CPU 影响；判读只用同轮比值与预注册阈值。B=32 完整表见 `fork_more_tables.md`（TTFB：het_serial 3.747 vs lora_batched R8 9.860 / R6 7.990）。

### 4.5 预注册判读

- **H4a（首输出 / TTFB 收益）：通过。**
  - het 最优 TTFB 方法为 `het_serial`：B=1 4.099 ms vs lora_batched R8 9.059 / R6 9.026 → **0.452× / 0.454×**；B=128 2.515 vs 7.083 / 5.735 → **0.355× / 0.439×**；B=32 0.380× / 0.469×；B=512 0.226× / 0.289×（预注册要求 B=1 与 B=128 均 ≤0.60×R8 且 ≤0.70×R6，满足）。
  - 即使与“本身按 speak 先算、可早输出”的同质串行比：B=1 het_serial 4.099 vs lora_serial R6 7.779 / R8 7.510 → 0.53× / 0.55×；B=128 2.515 vs 4.747 / 5.924 → 0.53× / 0.42×。故早输出是真实的，**来源是异构深度（speak 只算 2 层）且不必等 act/think**，不是 stream 的功劳。
- **H4b（总延迟收益）：未通过。**
  - 最优 het 方法 `het_batched` 对 lora_batched **R8**：B=1 6.400 vs 5.949 = **1.076×（慢 7.6%）**；B=32 0.1767 vs 0.1776 = **0.995×（持平）**；B=128 0.0427 vs 0.0439 = **0.972×（持平）**；B=512 0.0145 vs 0.0226 = **0.640×（快 36%）**。预注册要求 B=1/32/128 至少 2 个 ≤0.90×R8 → 仅 B512 达到，**不通过**。
  - 对更浅的同质 **R6**：het_batched 在 B≤128 为 1.355× / 1.237× / 1.214×（**更慢 21–36%**），仅 B=512 为 0.827×。`het_serial`/`het_stream` 总 wall 更慢（对 R8：1.27–1.45×；对 R6：1.47–1.83×，见上表）。
  - 即：**“只早了首输出，总延迟没有更优”**——相对同深度 R8 同质 batched 是持平（B32/128；B1 反而更慢），相对更浅 R6 是更慢；只有 B=512 有总延迟收益。`het_serial`/`het_stream` 连总延迟都不如 R8 batched。
- **H4c（CUDA stream 异步本身）：未通过。**
  - `het_stream` vs `het_serial`：总 wall 1.147× / 1.025× / 1.027× / 1.011×（B1 因 stream 启动开销反而慢 14.7%，无任何 B ≤0.90）；TTFB 1.006× / 1.008× / 1.028× / 1.004×（无收益）。
  - 与 `het_batched` 对比：`het_stream` TTFB 更早 4–9%（B≤128；B512 早 31%）——因为分段 batched 的 stage-1 要先把三支的前两层一起算完才出 speak，而 stream 的 speak 流只算自己 2 层；但 `het_stream` 总 wall 比 `het_batched` 慢 20–35%（1.205–1.349×）。`het_batched` 比 `het_serial` 总 wall 快 15–23%（0.767–0.850×；B1 0.850×）→ **总延迟收益来自分段 batch 向量化，不是流并发**。
  - 与 #4d 一致：CUDA-stream 异步并发在本 toy/单卡无正收益。
- **综合（如实）**：在异构深度 (2/4/8) 下，**“异步输出”确有真实的 TTFB 收益（0.35–0.48× lora_batched；相对同质串行 0.42–0.55×）**，但（i）它来自浅 speak 分支+异构深度，不是异步流；（ii）总延迟只在 B512 更快，B≤128 与 R8 batched 持平、比 R6 慢 1.21–1.36×；（iii）质量 macro .9938 达预注册门槛但低于同质 R6/R8（−0.45~−0.57pp）。因此**“早输出”成立，“更快完成全部输出”不成立，“异步流带来收益”不成立**；不是免费午餐。

## 5. 限制

- 合成 8 项查表 toy；单张 RTX 5080；toy 训练/计时与其它 agent 任务共享 GPU（计时仅在 lead 协调的独占/空闲窗口）；不测真实 LLM、真实动作/代价、多卡、服务排队/跨请求调度。
- F1：full 的“同等优化”= batch-3 分组前向 + torch.compile（dynamic=True）；未试 FlashAttention/自定义融合 kernel、CUDA graph、`max-autotune`；编译只对 3/8 形状做了预热缓存，compile 冷启动耗时只作参考（含当时负载）。LoRA 的 compiled 变体用数值等价函数式前向（scale 折进 B 权重副本），原因是该环境对 nn.Module float 属性走入 CPU codegen（`cl not found`）——已在 1.6 披露；未把该 workaround 用于 full（full 直接编译原实现成功）。B=1/32 串行路径受主机 CPU 影响有 10–40% 逐 seed 抖动；B=128 首轮 R6 s2 的 LoRA outlier 已用复测替换（1.5）。
- F2：act 是 4-hop 值的粗 4 类分类代理，不是真实动作；代价只测 5:1 与 10:1（正确 0、错行动 r、弃权 1）；expected-cost 主损失只做一种归一化 `(1−p_true−(1−1/r)p_abstain)` 与等权任务混合；CE 锚定变体（exploratory）只在 `(CE_speak+CE_think+CE_act4)/3 + L_act` 一种 λ=1 下测；`ece_5way` 把弃权计为错误（对“弃权”不是校准的好定义，仅作诊断）；3 seeds、1000 步、24k train；未做真实动作成本/多动作/序列决策。
- F3：新变体均为 1000 步、seeds 0/1/2（**33/33 完成**；补 seed rank128 seed2、shared s1/s2 亦已完成 → 各 3 seeds）；`lora_ln` 定义为“每分支每层在进入共享 block 前一个独立 LayerNorm（affine，初始恒等）”（不是替换 block 内 ln1/ln2）；`adapter_lora` 为 LoRA r16 后接既有 bottleneck Adapter r16；rank8/32 固定 α=16（scale=16/r）；没有额外调 lr；rank128/shared 补 seed 沿用旧 `fork_exits.py` 配方（act=v0、n_train 20000），与 #4d（act=think、24k）不可横比、只与 `fork_exits_summary.json` 旧配方锚点比；`lora_R4` 仅 1 个 seed 达 .9953、另 2 个 .9801/.9928（方差大）；rank128 同样方差大（think .9307–.9977）。
- F4：只测 lead 指定的单一配置（speak 2 / act 4 / think 8；共享 block 栈 R8），未测 (2/4/6)、(1/3/6) 或 full 变体；TTFB/TTA 事件为单 batch × 5 轮（噪声大、含 event 固定开销），B=1/32 的绝对事件值受主机 CPU 影响；`lora_batched` 的 TTFB 按“同步整批无中间输出=完成时间”定义；未实现真正的流式解码/部分结果消费协议、未测多请求/流水（F5 可选未做）。
- 未做 F5 多请求/流水；未改任何已有脚本/报告/权重。
- 执行纪律备注：F3*、F2b 续训/补 seed/gateft10 原计划在 08:10 后以 3 个 toy 并行恢复，但与其它 agent 的 latent/tiny_more/lm_qwen_midloop 等叠加使 total used 达 13.8GB（超 12GB 上限），被 lead 紧急叫停（当次新起的 run 未落盘）；此后改为**单进程串行**脚本 `fork_more_resume.ps1`，在 lead 放行的间隙续跑（启动前 `nvidia-smi` used≤10–11GB、超过 11.5/13.5GB 阈值即暂停）：08:37（被清场）、09:44–09:56、10:06–10:16、10:13–10:22、10:22–10:24、10:31–10:48、10:50–11:00、11:13–11:39；期间多次因其它 agent/RL 的 job 把 total 推到 12.4–15.9GB（10:48 的 15.93GB 由 RL mine1074+A6 触发；11:33 一度 14.19GB）而中断。**11:13–11:39 最后一次单进程运行全部收尾**：F3 剩余（lora_R7 ×3、rank128 ×2、shared ×4）→ gateft10（6 runs）→ F2/F2b GPU eval → 重建 `fork_more_tables.md` → 结束（11:39:32 ALL DONE）；最终 F3 33/33、F2 12/12、anchored 12/12、rank128 2/2、shared 4/4。

## 6. 文件清单

- 预注册：`fork_more_prereg.md`
- 脚本：`fork_more_model.py`（F2/F3/F4 共享模型与训练）、`fork_more_f1.py`、`fork_more_f2.py`、`fork_more_f3.py`、`fork_more_het.py`、`fork_more_report.py`
- 续跑：`fork_more_resume.ps1`（单进程串行：anchored-lora 剩余 → F3 剩余 → rank128/shared 补 seed → gateft10 → F2/F2b GPU eval → 重建表格）
- F1：`fork_more_f1.json` / `fork_more_f1.log`、`fork_more_f1_recheck.json` / `fork_more_f1_recheck.log`（B=128 复测）、`fork_more_f1_prewarm.log`（冷编译耗时）
- F2：`fork_more_f2.json` / `fork_more_f2_eval.log`、`fork_more_f2_cpu.json` / `fork_more_f2_cpu.log`（CPU eval，当前主数据）、`fork_more_f2_train.json` / `fork_more_f2_train.log`；anchored exploratory：`fork_more_f2_anchored.json`、`fork_more_f2_anchored_cpu.json` / `fork_more_f2b_cpu.log`、`fork_more_f2b_train.json`、`fork_more_f2b_train_full.json`、`fork_more_f2b_train_merged.json` / `fork_more_f2b_train*.log`、`fork_more_f2b_ckpt_*.pt`（本地，已 gitignore）；10:1 端到端 gate：`fork_more_gateft10.json` / `.log`
- F3：`fork_more_f3.json`、`fork_more_f3_partB.json`、`fork_more_f3_train*.log`、`fork_more_f3_ckpt_*.pt`（本地）、`fork_more_rank128_runs.json` / `_summary.json` / `.log`、`fork_more_shared_runs.json` / `_summary.json` / `.log`
- F4：`fork_more_f4.json` / `fork_more_f4_train.json`、`fork_more_f4_train.log`、`fork_more_f4_bench_s0.log` / `_s12.log`、`fork_more_f4_ckpt_het_R8_s{0,1,2}.pt`（本地）
- 表格：`fork_more_tables.md`（`fork_more_report.py` 自动生成）；`fork_more_report.out`（生成日志）
- 说明：`fork_more_*.pt` checkpoint 为本地中间产物（大小 ~7–11MB/个，共 ~30 个），不推送；`fork_more_report.py` 可仅凭上述 JSON 重新生成 `fork_more_tables.md`。

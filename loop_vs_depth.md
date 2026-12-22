# 外评优先实验：同等 FLOPs 下“小模型 + 中间层 loop” vs “更深的普通模型”

> 2026-12-22。响应 Claude/用户建议的缺失对照：**在相同实际 FLOPs 下，比较 looped 小模型 vs 普通更深模型，报告准确率与实际耗时**。  
> 这是 toy proxy（8 状态 pointer-chasing，d128，top-1 MoE block，3 seeds）；不是 Qwen 级结论；不宣称 AGI。

## 0. 一句话

- 在 **D=6 固定深度 pointer-chasing**（随机 8 状态置换表 + 查表 f⁶(x0)）上，三种结构**执行完全相同的 6 次 block application**，FlopCounterMode 实测均为 **71.89 MFLOPs/seq**：
  - **deep**：6 个独立 block；**1.988M 参数**；acc **1.000±0.000**；训练 41.8s；推理 **0.0324 ms/seq**；训练步 B128 **25.6 ms**。
  - **loop_mid**（pre 1 + 共享 mid 块×4 + post 1；3 个不同 block + step embedding）：**0.997M 参数（50.1%）**；acc **1.000±0.000**；训练 42.0s；推理 **0.0350 ms/seq（+8%）**；训练步 27.2 ms（+6%）。
  - **loop_all**（1 个 block×6 + step embedding）：**0.336M 参数（16.9%）**；acc **1.000±0.000**；训练 43.5s；推理 **0.0357 ms/seq（+10%）**；训练步 28.3 ms（+11%）。
- → **同等 FLOPs 下，loop 方案质量没有更好（任务到顶）；参数大幅减少（50%/17%），但 wall-clock 没有更快，反而略慢 6–11%**（顺序 loop/step emb 的 Python 调度开销）。**目前没有“Loop Transformer 更省推理时间”的证据；它的收益只是省参数/显存。**  
- **重要限制：任务饱和**——D=6 时三者都 100%，无法区分能力上限。更难的可变深度版本（f^K，K=3..10，按 K 次 block 读取）在 3000 步内没有学会（mean .34–.40），暂不能作结论。**要判断 Loop 是否值得做，需要一个“非饱和、且 deep 与 loop 有准确率差距”的任务重测**；本实验只证明了“在这个已饱和任务上，loop 不更快”。

## 1. 设置

- 任务：随机 8 状态置换表（cycle type (4,3,1)，order 12；无特殊 K），prompt `[0,f0,...,7,f7,x0,SEP]`（18 tokens）；目标 `f⁶(x0)`（固定 D=6）；40k train / 2k test；3 seeds；3000/2000 步。
- 模型（同 d=128，4 heads，d_ff=256，top-1 MoE 4 experts）：
  - `deep`：6 个独立 `Block`；每个 block 都有 attention + MoE；head 在最后。
  - `loop_mid`：`pre` 1 个 block → 共享 `mid` block **应用 4 次**（每次加 learned step embedding r=1..4）→ `post` 1 个 block；共 3 个不同 block；总应用数 6。
  - `loop_all`：共享 `mid` block **应用 6 次**（step emb r=1..6）；共 1 个 block；总应用数 6。
  - 三者每 token 都恰好 6 次 block 应用（attention+MLP/MoE），故 FLOPs 相同；区别是参数是否共享/是否为重复层。
- 训练：2000 步，bs128，lr1.5e-3 cosine，warmup100，wd=.01，aux_w=.02；测试 2k（每 seed）。主结果 `lvd_main`（3 seeds）。
- 计时：独立 clean 脚本 `lvd_bench.py`（随机初始化后 warmup 10 批；infer B=128、1024 序列、5 次重复取中位 ms/seq；train step B=128、10 次重复取中位 ms，含 forward+CE+backward+AdamW；GPU sync）。另有训练进程内计时（`loop_vs_depth_runs.json`）。
- FLOPs：`torch.utils.flop_counter.FlopCounterMode` 对 32 序列 forward；三者均为 **71.89 MFLOPs/seq**（K=6）。

## 2. 结果（3 seeds；acc 100% 的 ceiling 任务）

| 结构 | 参数量（vs deep） | 实测 FLOPs/seq | test acc | 训练 2000 步 | 推理 ms/seq（干净计时） | 训练 step ms（B128） |
|---|---:|---:|---:|---:|---:|---:|
| **deep**（6 独立 block） | 1,987,616 (100%) | 71.89M | **1.000±0.000** | 41.8s | **0.0324** | **25.6** |
| **loop_mid**（pre+mid×4+post） | **996,756 (50.1%)** | 71.89M | **1.000±0.000** | 42.0s | 0.0350（+8%） | 27.2（+6%） |
| **loop_all**（1 block×6） | **336,012 (16.9%)** | 71.89M | **1.000±0.000** | 43.5s | 0.0357（+10%） | 28.3（+11%） |

- 训练进程内计时（`loop_vs_depth_runs.json`）的 infer 值为 .032–.084 波动（GPU 状态/时钟；s0 较快、s1/s2 较慢），所以用上面的**独立 clean 计时**为准：deep 最快，loop_mid 约 +8%，loop_all 约 +10%。
- 收敛速度（1800 步 pilot 的训练 loss）：step600 **deep .226 < loop_mid .323 < loop_all .557**；到 1200+ 三者都 ≈.02，最终都 100% → **同 step/同 FLOPs 下 deep 早期学得更快**（deep 参数更多）；loop 需要更多步才追平。
- 参数/FLOPs 对照：三者 FLOPs **完全相同**（每 token 6 次 block）；loop_mid 把参数量砍半，loop_all 砍到 17%；但 **wall-clock 没有变快**（+6~+11% 慢），因为 Python 顺序循环/step emb 抵消了参数少的优势；在本 toy 大小下 GPU 算子启动/调度的 overhead 也明显。

## 3. 更难的 variable-depth 版本（失败 pilot，未用于结论）

- `loop_vs_depth_k.py`：K∈{3..10}，按 K 次 block 读取（deep 用前 K 个 block + 第 K 个 head；loop_mid 用 pre+mid×(K-2)+post；loop_all 用 mid×K）；期望有深度/长度差异的任务。
- 1000 步/3000 步 pilot 均**没有学起来**：mean acc ~.34–.40（8 类 chance .125，远未收敛；loss 1.1+）；每步只采一个 K，1 seed 3000 步下每 K 仅 ~375 步；无 K 输入；需更长训练/混合 K batch/课程或 K token。
- 结论：这个 non-ceiling 设计当前不可用，不能拿它来比较 loop vs deep；记录为**待重做**（要“非饱和且有准确率差距”的对照需要更好的任务/训练设置）。

## 4. 判据与回答

- **同等 FLOPs 下 loop 是否比 deep 好？** 本任务上**准确率相同（都到顶）**；deep 早期收敛更快；loop_mid/loop_all 参数减半/到 17%，但 **wall-clock 不更快，反而慢 6–11%**。→ **没有证据支持“小模型 + loop 更省推理时间”；它当前只证明能省参数/显存。**
- **Loop Transformer 值不值得做？** 现有证据不足：需要（1）一个非饱和任务上 deep 与 loop 有 accuracy gap；（2）真实的 GPU 实现（融合/编译）而不是 Python 顺序循环；（3）与 Qwen 等实际规模/memory-bound 场景对照。在拿到这些之前，**不能把 loop 当作“更便宜推理”的方案**；若目标是参数/显存受限，loop_mid 在本 toy 可匹配 deep（参数 50%）——这是目前唯一正面信号。
- **实际耗时**：已测。infer（B=128, 1024 seqs, 5 reps 中位）：deep .0324、loop_mid .0350、loop_all .0357 ms/seq；训练步（B=128, 10 reps 中位）：25.6/27.2/28.3 ms。

## 5. 非饱和训练曲线（Round 16 补做）：deep 在等 FLOPs 下收敛更快

为了消除 D=6 最终饱和的问题，重跑 3 seeds×2000 步，在多个 step 上测 test acc（`lvd_curve`，每步 FLOPs 仍完全相同 71.89M/seq，训练 step 时间仍 deep 25.6ms / loop_mid 27.2ms / loop_all 28.3ms）。

| step | deep acc（mean±sd） | loop_mid | loop_all |
|---:|---:|---:|---:|
| 150 | .505±.000 | .505±.000 | .505±.000 |
| 300 | .491±.012 | .494±.017 | .499±.012 |
| **450** | **.752±.172** | .576±.058 | .643±.116 |
| **600** | **.952±.048** | .825±.120 | .862±.140 |
| **800** | **.991±.005** | .973±.014 | .963±.043 |
| 1000 | .995±.005 | .994±.005 | .991±.012 |
| 1200 | .999±.000 | .997±.002 | .998±.002 |
| 1500 / 1800 / 2000 | 1.000 | 1.000 | 1.000 |

- **非饱和区（step 450–800）**：deep 明显领先；step600 deep .952 vs loop_mid .825（**−12.7pp**）vs loop_all .862（−9.0pp）；step450 deep .752 vs loop_mid .576（−17.6pp）。任务最终仍到顶，但**收敛速度不同**：达到 ≥95% 的 per-seed step：deep 800/600/600（mean **667**），loop_mid 800/800/800（mean **800**），loop_all 800/800/1000（mean **867**）。
- 用实测训练 step 时间折算到 95% 的训练时间：deep 667×25.6ms≈**17.1s**；loop_mid 800×27.2≈**21.8s（+27%）**；loop_all 867×28.3≈**24.5s（+43%）**。→ **等 FLOPs 下，deep 收敛更快；loop 要达到同一准确率需要更多 step，实际训练也更慢**。
- **训练峰值显存（torch.cuda.max_memory_allocated）**：deep **279.4MB**、loop_mid **282.0MB**、loop_all **271.4MB**——**参数少 50%/83%，峰值显存并没有省**（本 toy 下激活占主导；loop_mid 甚至略高）。因此“loop 省参数=省显存/省成本”在本实验也不成立；省参数只在保存权重/优化器状态时有意义。
- 结论加强：**在等 FLOPs、D=6 的非饱和收敛区，普通更深模型比 loop 更快、更省训练时间；loop 没有准确率、wall-clock 或峰值显存优势；仅静态参数量更少。** 仍然只是 toy p=8/d128；需要更大任务与 `torch.compile`/专用 kernel 才能对真实 Loop Transformer 下最终结论。

## 5b. 第二组：p=8、D=8（cycle type (5,3)，order 15；更深的 8 跳）3 seeds

为检查 D=6 的“deep 收敛更快”是否只是那个深度/任务的偶然，又跑了 D=8：每 token **8 次 block 应用**，FlopCounterMode 三者均 **95.85 MFLOPs/seq**；seeds 0,1,2；1500 步；eval at 200/300/450/600/900/1200/1500。

| step | deep（8 独立 block） | loop_mid（pre+mid×6+post） | loop_all（1 block×8） |
|---:|---:|---:|---:|
| 200 | .299±.012 | .308±.016 | .281±.072 |
| 300 | **.717±.037** | .593±.126 | .483±.032 |
| 450 | .974±.006 | **.978±.010** | .901±.026 |
| 600 | .986±.002 | .989±.007 | .978±.002 |
| 900 | .998±.003 | .999±.001 | .997±.003 |
| 1200 / 1500 | 1.000 | 1.000 | 1.000 |

| 结构 | 参数（vs deep） | FLOPs/seq | 训练 1500 步 | 推理 ms/seq（interleaved） | 训练峰值显存 |
|---|---:|---:|---:|---:|---:|
| deep | 2,648,616 (100%) | 95.85M | 41.6s | **0.04245** | 342.9MB |
| loop_mid | 997,012 (**37.6%**) | 95.85M | 42.7s | 0.04703（**+10.8%**） | 316.4MB（−7.7%） |
| loop_all | 336,268 (**12.7%**) | 95.85M | 43.1s | 0.04745（**+11.8%**） | 308.3MB（−10.1%） |

- **D=8 上 deep 仍在早期领先**（step300 .717 vs loop_mid .593 vs loop_all .483），但 **loop_mid 到 step450 追平（.978 vs .974），loop_all 到 step600 追平（.978 vs .986）** → D=6 的 loop_mid 滞后到 800 步的现象在 D=8 没复现；说明差距是**任务/深度相关的收敛速度差**，不是 loop 永远差。
- 参数节省更多（loop_mid 37.6%、loop_all 12.7%），**训练峰值显存出现约 −8%~−10% 的小幅节省**（D=6 时没有）；但**推理 wall-clock 仍慢 ~11–12%**，完整训练时间 42.7/43.1s vs 41.6s（+2.6%/+3.6%）。
- 计时修正：D=8 首次顺序计时 loop_mid 0.078 / loop_all 0.116 ms/seq 明显受 GPU 顺序/热状态影响；改用 **interleaved 交替测量**（`lvd_bench2.py`，5 轮交替，median）后为 0.04245/0.04703/0.04745；D=6 interleaved 同样为 0.03209/0.03492/0.03626（+8.8%/+13.0%）。**以 interleaved 为准；顺序计时的高 loop 值不可用。**

**跨 D=6/D=8 总结**：等 FLOPs 下，**loop 没有准确率优势（最终都饱和；早期 deep 领先，D=8 时 loop_mid 后来追平）**；参数省 50–62%（mid）/83–87%（all）；峰值显存省 0–10%（D=8 有小幅，D=6 无）；**推理 wall-clock 始终慢 9–13%**；训练时间 +0.5~4%。→ Loop 目前只体现“静态参数少（+D8 时略省峰值显存）”，**没有速度/准确率优势**；是否有真实规模价值仍待更大模型与融合/kernel。

## 6. 限制

- 合成 8 状态 pointer-chasing、D=6 与 D=8（cycle (4,3,1)/(5,3)）；最终都饱和，只在 200–800 步非饱和；d128 小模型，B=128；RTX 5080；训练峰值显存已测（无推理显存）；loop 用 learned step emb；无 torch.compile/融合；3 seeds；无 Qwen/真实语言任务；variable-depth 未收敛；训练步计时受 GPU 状态影响大，以完整训练耗时为准；D=8 首次顺序计时被高估，已用 interleaved 重测。
- 下一步：先构造非饱和深度任务（例如表更大 p=16/D=8、或更难的组合推理，先确认 600–1000 步时 deep 与 loop 都 <100%），再跑同 FLOPs 3 seeds；同时测显存/峰值与 `torch.compile`；真实 Qwen loop 对照需单独训练（当前没有新训练资产，不用旧 R1–R46 checkpoint 混淆）。

## 7. 文件

- 脚本：`arch_test/loop_vs_depth.py`（D=6 equal-FLOPs）、`arch_test/loop_vs_depth_hard.py`（D=8/p=12 等变体；最终用 p=8,D=8,cycle=53）、`arch_test/lvd_bench.py`（顺序计时）、`arch_test/lvd_bench2.py`（interleaved 计时，以此为准）、`arch_test/loop_vs_depth_k.py`（variable-depth pilot）
- 结果：`loop_vs_depth_runs.json/_summary.json/.log`、`loop_vs_depth_curve_runs.json/_summary.json/.log`（D=6 曲线+显存）、`loop_vs_depth_hard2_runs.json/_summary.json/.log`（D=8 3 seeds 曲线+显存）、`loop_vs_depth_hard2_pilot_*`、`loop_vs_depth_hard_pilot_*`（p=12 未学会）、`lvd_timing_interleaved_d6.json/.log`、`lvd_timing_interleaved_d8.json/.log`、`lvd_timing.json/.log`、`loop_vs_depth_pilot_*`、`loop_vs_depth_k_*`（variable-depth 未收敛）
- 相关：#1 `loop_periodicity.md`、#1b `loop_chase.md`
- 计划：`arch_test/VALIDATION_PLAN.md`

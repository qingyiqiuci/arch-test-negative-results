# 实验 #1b（重设计）：无代数混淆的 pointer-chasing 迭代 —— **fixed-K 确实 phase-lock；random-K 无振荡、K≥6 饱和**

> 2026-12-22。修复 #1b 的混淆（p=13 仿射 `a^6=±1` 使 K=6 目标退化；p=11 `f^10=x0`）。新任务用**随机置换表 pointer chasing**，无任何 K∈1..10 是全局恒等。  
> 任务：8 个状态的随机置换 f，循环类型 (4,3,1) → 阶 12；`f^K` 对 K=1..10 **不是恒等**（只有 K=12 才恒等）；3/4-循环只造成局部重复。prompt 含表：`[0,f0,1,f1,…,7,f7, x0, SEP]`（18 tokens）；K（1..10）用单独 K embedding 加在 SEP 位置；目标 `f^K(x0)`，7 类。  
> 模型：1 个共享 looped MoE block（top-1，4 experts，d=160，4 heads，d_ff=256），在 cycle K 读 logit-lens。训练 3000 步、bs128、40k train / 2k test（每 K 200 题）、3 seeds。toy proxy；不宣称 AGI。

## 0. 一句话

- **fixed-K=6（只见过 K=6 的目标）**：test 准确率按 K = `.124 .168 .515 .454 .171 **.590** .130 .381 .384 .343`（3 seeds 均值；sd .003–.062）→ **3/3 seeds 的峰值都在 K=6**（.590±.042；其它 K 多数 .12–.52）→ **在没有代数特殊的任务上复现了 phase-locking**：固定 K 训练会把“读第 K 圈”锁在训练 K。
- **random-K（K 均匀 1..10）**：按 K = `.343 .586 .790 .918 .993 **1.000** 1.000 .996 .961 .998` → **没有 phase-locking/振荡**；K≥6 饱和到 ~1.000（6–10 全高），K=5 .993；但 **短 K（1–3）欠拟合**（.343/.586/.790）→ 质量随 K 单调上升到 6 后平台。best-K per seed [4,5,6]（K≥5 均 1.0，主要 argmax 早）。
- 结论：**#1 的“单调上升后平台、无周期”在无代数混淆的 K 依赖任务上被复现**；**fixed-K 的 phase-locking 是真实的训练分布效应**（不是 p=13 K=6 目标简单造成）。random-K 不能把短 K 也拉满，但消除了 phase-lock；K≥6 后额外圈无收益。
- 修复了 #1b 此前“有混淆、不作定论”的状态；详见 `loop_chase.md`。

## 1. 任务与设计

- **为什么不用仿射**：F_p* 的阶让某些 K 成为 identity/对合（p=13→K=6, p=11→K=10），污染“目标难度 vs phase-lock”。
- **新任务**：
  - 每样本随机生成置换 f: {0..7}→{0..7}，循环长度排序必须为 **[1,3,4]**（order lcm(1,3,4)=12；约 1/… 概率，拒绝采样）。
  - prompt 显式给出表：`[0,f(0),1,f(1),...,7,f(7), x0, SEP]`（18 tokens，vocab 0..8，SEP=8）。
  - 额外 K∈{1..10} 不占 token：用 `k_emb` 加在 SEP 位置的 hidden 上；循环块仍固定跑 Kmax=10 圈，读第 K 圈的 SEP logits。
  - 目标 `y=f^K(x0)`（7 类）。
  - 数据：每行 random table + random x0 + random K（或 fixed K=6）；train 40k / test 2k（200/K），两端随机表不重叠；test 表/ x0 均未见。
- 模型：`ChaseModel`（`loop_chase.py`）1 个 looped MoE block（top-1，4 experts；d=160，4 heads，d_ff=256），emb/pos/k_emb/ln_f/head；无 step embedding（step_mode=none）。训练：3000 步，bs128，lr 1.5e-3 cosine，warmup100，aux_w=.02。
- 训练/评估：与 #1 相同，loss 取抽样 K 对应的 cycle K 的 logits；评估对每个 K 的 test 题，取 cycle K 的 logits，算 accuracy。 
- seeds = 0,1,2；tag `chase_main`；另有 1200 步 pilot（`chase_pilot`、`chase_v2`）显示欠训练时 random-K 曲线更乱（见 §4）。

## 2. 主结果（3 seeds 均值±sd；test 200/ K，共 2000）

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **rand** mean | .343 | .586 | .790 | .918 | .993 | **1.000** | **1.000** | .996 | .961 | .998 |
| rand sd | .010 | .080 | .217 | .072 | .013 | .000 | .000 | .006 | .067 | .003 |
| **fixed** mean | .124 | .168 | .515 | .454 | .171 | **.590** | .130 | .381 | .384 | .343 |
| fixed sd | .005 | .005 | .016 | .008 | .018 | .042 | .003 | .062 | .015 | .038 |

- **fixed-K=6**：best K per seed = **[6, 6, 6]**；K=6 .590±.042，明显高于相邻 K5 .171、K7 .130，也高于 K1/2/9/10；次要高点 K3 .515、K4 .454、K8 .381 来自 (4,3,1) 循环的局部重复（K=3 固定 3-循环、K=4/8 固定 4-循环），但**峰值仍在训练 K=6** → phase-locking 明确。
- **random-K**：质量随 K 单调上升：.343→.586→.790→.918→.993→1.000，K=6..10 平台（.99–1.00）；**无周期/无峰**；best K per seed [4,5,6] 主要因为 K≥5 都是 1.0 的并列。
- **短 K 欠拟合**：K1 .343、K2 .586、K3 .790（sd 大），即使随机 K 训练也未见 1.0；K4 .918，K≥5 ~.99–1.0。说明 random-K 训练**不等于每个 K 等好**：早圈容量/优化偏置仍在。 
- **效率**：K≥6 后 accuracy 已平台 → 在该任务上多算 K>6 的循环无收益；K=1–5 的准确率未满可能与“层数/训练不足”有关，不是周期。

## 3. 三问

1. **旋钮**：训练 K 分布（random 1..10 vs fixed=6）；K 作为输入 embedding；循环块共享权重；读哪个 cycle 的 logit-lens（固定 Kmax=10 圈，按 K 读）。本轮未加 learned step embedding（在 `step_mode=learned` 可扩展）。
2. **真省算力？** 未做 FLOPs/加速测量；这是训练分布对**泛化/锁相**的效应。**random-K 不省训练预算**（要覆盖所有 K，且短 K 还欠拟合）；K≥6 后额外圈无准确率收益 → 推理可以早停在 K~6（前提是有 halt 机制），但本实验未实现自适应停步；fixed-K 模型在其他 K 上并不 work（phase-locked），所以“固定少圈省算力”会牺牲其他 K。
3. **下游信息**：random-K 保住 K≥5–10 的输出（.99–1.00）；K1–3 信息/能力不足；fixed-K=6 只在 K=6 有部分正确（.59），其它 K 信息差（且 K_emb 为 OOD 输入）；phase-locking 意味着“训练只跑固定圈”的多步能力无法外推。

## 4. 失败/迭代记录

- 初版 pilot（1200 步、d128、20k 数据）：rand 曲线 `.321 .411 .476 .610 .750 .921 .990 .625 .648 .726`（best K=7），fixed `.179 .105 .369 .460 .146 .371 .127 .286 .241 .231`（best K=4）；**两者都欠训练/未收敛**，不能下结论。加长到 3000 步、d160、40k 后 rand 到 1.0（K≥6），fixed 峰到 K=6 → 才得到 §2 的干净结果。
- 说明：如果把训练步数/容量压低，random-K 会呈现**不规则波动**（可能被误读为振荡）；必须确认模型已收敛（rand 高 K 到 1.0）再谈 phase-locking。
- 早期 p=13/p=11 仿射实验因 K=6/K=10 代数退化作废（见 `loop_length_gen.md`）；本轮不再使用仿射。

## 5. 限制与下一步

- 合成 pointer-chasing（8 状态、表在 prompt、K=1..10、1 个 looped block d160）；仅 fixed K=6 一个固定点；未测 fixed K=3/9 等是否锁到各自 K（预期是）；未测 learned step embedding/自适应 halt/curriculum；未测 K>10 长度外推；3 seeds；test 200/K；无 FLOPs/wall-clock；未在真实 loop 模型/语言任务上复现。
- 下一步建议：
  - **#1c**（可选）：fixed-K∈{3,6,9} 扫描 phase-lock 峰值；random-K + learned step embedding / 课程学习，看能否把 K=1–3 拉到 >95%；K=11..12 外推；自适应 halt 的准确率-圈数曲线。
  - 主线优先 **#3b Qwen 端**（目前唯一大的未解）；#4c/#5d/#6c/#7c 可选。

## 6. 文件

- 脚本：`arch_test/loop_chase.py`
- 结果：`arch_test/loop_chase_runs.json`、`loop_chase_summary.json`、`loop_chase.log`（主，tag `chase_main`）
- 中间/pilot：`loop_chase_pilot_runs.json/.log`、`loop_chase_v2_runs.json/.log`、`loop_chase_v2_summary.json`（欠训练对照）
- 前序：#1 `loop_periodicity.md`；#1b 旧探索 `loop_length_gen.md`
- 计划：`arch_test/VALIDATION_PLAN.md`

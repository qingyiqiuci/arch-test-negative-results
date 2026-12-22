# 实验 #1b（探索性）：K 依赖目标下的长度泛化 / phase-locking —— **有混淆，不作定论**

> 2026-12-21。小 toy：1 个共享 block（top-1 MoE），d=192；p=13 仿射迭代。3 seeds（step-emb 对照 2 seeds）。  
> **结论先行**：这是一个**失败/被混淆的探索**——random-K 与 fixed-K=6 都在 **K=6** 达到最高（约 40–41%），但 p=13 的仿射群阶为 12，`K=6` 时 `a^6=±1`（f^6 是 identity/对合，目标本身更简单），因此不能把 K=6 峰解释为 phase-locking；此外总体准确率仅 15–41%，模型明显欠拟合。**该实验不能作为用户“Loop 周期性”现象的证据**，只记录为 #1b 的失败尝试与待重设计项。

## 1. 动机与设计

- **#1 的局限**：目标固定为 n=6，K∈{6..10}，多圈后状态收敛 → 质量单调→平台，无周期；这无法检验“目标依赖 K 时，固定 K 训练是否 phase-lock”。
- **#1b 设计**：让目标依赖 K：prompt `[x0,a,b,K,SEP]` → 目标 `f^K(x0)`，`f(x)=(a x+b) mod p`，K∈1..10；K 在 prompt 里。  
  - `rand`：训练每样本随机 K∈1..10（所有 K 都见过）。  
  - `fixed`：只用 K=6 的行训练（只见过 loop count 6）。  
  - 评估：对每个 K，用该 K 的 test prompt 跑模型，取 **第 K 圈的 logit-lens 输出**（即强制 K 圈）与 `f^K(x0)` 比较；看 accuracy vs K 是否单调/平稳，fixed 是否在 K=6 尖峰。
- 数据：p=13，a∈2..12, b∈1..12, x0∈0..12, K∈1..10 → 17160 行；test 1710（≈171/K），train 15450（fixed 仅 K=6 子集约 1545 行）。  
- 模型/训练：`LoopModel` 同 #1（1 共享 block，4 experts top-1，d=192，d_ff=256，Kmax=10，无 step embedding 主实验）；2000 步，bs=128，lr 1.5e-3 cosine，3 seeds。另做 `step_mode=learned`（2 seeds）对照。
- 初始 pilot 用 p=11 时发现 `f^10(x0)=x0`（F_11* 阶 10）使 K=10 目标退化为拷贝（K=10 acc 100%），已弃用并改 p=13；但 p=13 仍有 K=6 的 `a^6=±1` 特殊结构（见 §3）。

## 2. 结果（test 1710；acc by K；3 seeds 均值，learned step-emb 2 seeds）

**无 step embedding：**

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| rand mean | .072 | .175 | .228 | .335 | .071 | **.405** | .086 | .284 | .242 | .150 |
| rand sd | .048 | .024 | .007 | .003 | .022 | .003 | .015 | .003 | .022 | .010 |
| fixed mean | .065 | .145 | .171 | .173 | .048 | **.415** | .096 | .176 | .216 | .171 |
| fixed sd | .031 | .019 | .032 | .027 | .010 | .071 | .018 | .011 | .044 | .035 |

- 两个条件 **best K 都=6**（3/3 seeds）；曲线非单调：K=4 约 .33/.17，K=5 掉到 .05–.07，K=6 到 .40–.42，K=7 又掉到 .09，K=8 回升 .18–.28，…… 
- fixed-K=6 在 K=6 峰 .415，rand 也 .405；**fixed 没有更尖的 K=6 峰**（rand 的 K=4/8/9 也高）。fixed 在 K=6 相对 rand 并无明显 phase-lock 优势。
- **learned step embedding（2 seeds）**：rand mean [.089,.171,.235,.331,.088,.398,.092,.313,.243,.171]；fixed mean [.073,.162,.241,.177,.065,.374,.087,.168,.222,.179]；同样 best K=6，无改善。

## 3. 为什么不能下结论（混淆）

1. **p=13 的 K=6 代数特殊**：F_13^* 阶 12，`a^6=±1`，所以 `f^6` 是 identity 或对合（reflection），目标比一般 K 简单；K=4（a^4 的阶整除3）等也有子群结构。→ K=6 峰可能主要来自**目标简单**，不是训练 loop phase-locking。  
2. **欠拟合**：最好也只有 ~40%，loss≈2.15（13 类 chance≈2.56）；`K∈1..10` 的 K 依赖任务对 1-block、无 loop-index 的模型太难；random-K 学不到条件迭代。learned step embedding 在同样预算下也没救。  
3. **fixed 模型只见过 K=6 的 prompt 位置**，在 K≠6 的 OOD 输入上评估；这本身是 phase-locking 的一种操作化，但与“目标难度”混淆。  
4. p=11 pilot 的 K=10 退化说明仿射迭代天然有代数周期；需要选非代数/随机置换/非线性 map 的任务，或把 f 的 table 放进 prompt。

**能说的**：当目标依赖 K 时，**random-K 采样本身并不自动带来“质量随 K 平稳”**；若模型没有 loop index/步数机制、容量/训练不足，质量仍会随 K 不规则波动（本实验 K=5/7 低谷）。固定 K=6 在 K=6 最高，但无法与目标简单性分离。  
**不能说的**：不能据此声称复现或定位了用户模型的振荡；不能声称 fixed-K 的 phase-locking 已被证实；不能用于 #2/#3 的结论。

## 4. 下一步（重设计 #1b）

- 换非代数任务：固定随机置换 f（周期不是 1..10 的简单结构）或非线性 `f(x)=x^2+c mod p`（p=17/23），随机 K 目标；或把 f 的查找表放进 prompt（pointer chasing）。
- 给模型显式 loop index / 学习 step embedding 并训练足够久；或改两次前向/自适应停步；先让 rand 模型在 K=1..10 上达到 >90%，再谈 phase-locking。
- 更直接：在真实 loop 模型（Qwen+LoRA 的 midloop/loop）上测量不同重复次数，配合 learned step-emb 对照；而不是继续用过度简化的 toy。
- 在 #1 主结果已明确的前提下，#1b 可降级为“未决缺陷”，先推进 #4–#7；等有更合适任务再回来。

## 5. 文件

- 脚本：`arch_test/loop_length_gen.py`；输出：`arch_test/loop_length_gen.md`（本文件）
- 无 step-emb：`arch_test/loop_length_gen_runs.json`（含旧 p=11 失败 pilot 的 `lengthgen` 标签与 p=13 的 `lengthgen_p13`）、`arch_test/loop_length_gen_summary.json`、`.log`
- learned step-emb：`arch_test/loop_length_gen_step_runs.json`、`arch_test/loop_length_gen_step_summary.json`、`.log`
- 计划：`arch_test/VALIDATION_PLAN.md`

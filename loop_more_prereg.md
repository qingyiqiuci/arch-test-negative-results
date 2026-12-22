# 补充实验 #1c / #2：fixed-K 扫描、learned step-embedding、routing 推理期干预

> 2026-12-22，`arch_test`。3 seeds（0/1/2）、单卡 RTX 5080、toy proxy；**不是**真实 LLM/AGI 证据，不能外推。
> **预注册写定时间：2026-12-22 22:12（Asia/Shanghai）**，先于本文件下方任何正式 GPU 训练；§3–§5 的结果在 GPU 放行后追加，**§1–§2 的判据、指标、对比方向不回改**（若有执行偏差只在 §6 记录）。
> 对应 GAP_AUDIT：`1-02`、`1-03`、`1-04`（未做）、`2-01`。
> 数据来源：全部新数字来自本轮新 JSON（`loop_more_chase_summary.json`、`loop_routing_more_summary.json` 及逐 run JSON）；基线数字来自既有 `loop_chase_summary.json`、`loop_routing_sum.json`。表中数字由 `loop_more.py` / `loop_routing_more.py` 从这些 JSON 生成/核对，可逐项追溯（见 §7）。

---

## 1. 预注册：公共口径

- **种子**：所有训练均 seeds = 0,1,2；均值 ± sd（ddof=1，n=3；sd 为 0 时写 0）。不做显著性检验（n=3，仅报效应量与逐 seed 方向/一致性）。随机路由另做 R=10 次固定 RNG 采样，报告采样均值/sd。
- **GPU/环境**：RTX 5080 16GB；Python 3.12.9、torch 2.9.1+cu128、numpy 2.5.2。正式运行前先用 CPU 小 smoke 验证脚本可跑（smoke 数值不入结论）。
- **不改已有文件**：不修改 `loop_chase.py`、`loop_routing.py`、既有 JSON/`.md`。新脚本 `loop_routing_more.py` 训练 #2 并保存 checkpoint；`loop_more.py` 只读本轮+既有 JSON 做汇总与判据检查；#1c 的两个 fixed-K 与 learned 直接调用既有 `loop_chase.py` CLI/`train_one`（不改训练代码）。
- **保留负结果**：任何判据不成立、方向不一致、或与既有结论相反，均按原样报告，不回改判据。

## 2. 预注册：#1c（`loop_chase.py` 既有代码）

任务与模型完全沿用 #1b 重设计 `chase_main`（`loop_chase.md` §1）：p=8、循环类型 (4,3,1)；prompt `[0,f0,...,7,f7,x0,SEP]`；K∈1..10 用 `k_emb` 加在 SEP；目标 `f^K(x0)`；1 个 looped top-1 MoE block（4 experts，d=160，4 heads，d_ff=256）；3000 步、bs=128、lr 1.5e-3 cosine（warmup 100、lr_min 1e-4）、wd=0.01、aux_w=0.02；train 40k / test 2k（**每 K 200 题**，test 表与 x0 均未见）；data_seed=0。基线 `fixed-K=6` 与 `random-K (step_mode=none)` 直接取既有 `loop_chase_summary.json`（tag `chase_main`，同数据/同配方），不重跑。

### 2.1 1c-A：fixed-K=3 / fixed-K=9 扫描（3 seeds、3000 步，与 #1b 原 fixed-K=6 设置一致）

- **新配置**：`loop_chase.py --modes fixed --fixed_k 3` 与 `--fixed_k 9`，其余同 chase_main；输出独立文件 `loop_chase_fixed3_runs.json` / `loop_chase_fixed9_runs.json`（+ `_summary.json`、`.log`），不覆盖 `loop_chase_runs.json`。
- **主指标**：test accuracy 按读出圈 K=1..10（与 #1b 相同）；**次指标**：NLL 按 K、per-seed best-K。
- **主判据 P1（phase-lock 峰值随训练 K 移动）**：对 fixed-K=3 与 fixed-K=9 各自：
  1. seed 均值曲线的 `argmax_K acc_mean(K)` == 训练 K；
  2. 至少 2/3 seeds 的 per-seed `argmax_K acc(K)` == 训练 K。
  两条对两个点都成立 → **支持“峰值随训练 K 移动”**；否则报 **未支持/部分支持**，并报实际峰值位置与完整曲线。
- **次判据 P2（对角线检查，描述性）**：把 fixed-K∈{3,6,9} 的均值曲线排成 3×10 矩阵；检查在 K=3、6、9 三列上，对应训练 K 的模型是否是该列三者中最高（`diag(K)=acc_{fixedK}(K) − max_{t≠K} acc_{fixed t}(K)`）。P2 为支持性证据，不作为主判据；若不成立照实报告。
- **描述量**：`acc(trainK)`、`acc(trainK) − mean(其余 9 个 K)`、相邻 K 差、峰值 sd；并对照 fixed-6 的既有结果（.590±.042，best-K [6,6,6]）。已知 (4,3,1) 循环会在 K=3,4,6,8 等产生局部次峰，报告时区分“全局峰位置”与“循环结构次峰”。
- **解释边界（预先声明）**：fixed-K 训练使非训练 K 的 `k_emb` 行从未被训练（OOD 输入）；因此本扫描证明的是“fixed-K 训练分布效应/峰值随训练 K 移动”，**不能**单独区分 loop 动力学 phase-lock 与 K-embedding OOD。该控制本轮不做，列入限制。

### 2.2 1c-B：random-K + learned step embedding（3 seeds、3000 步）

- **新配置**：`loop_chase.py --modes rand --step_mode learned`（`step_emb` 为 Kmax+1=11 行、d=160，std=0.02 初始化；每圈把 `step_emb(k)` 加到 block 输入），其余同 chase_main；输出独立文件 `loop_chase_learned_runs.json`（+ `_summary.json`、`.log`）。基线 = 既有 random-K `step_mode=none`（`loop_chase_summary.json`）。
- **主指标**：test accuracy 按 K=1..10，重点 **K=1、2、3**（原欠拟合区）；次指标：NLL 按 K、K≥6 是否保持饱和。
- **主判据 L1（短 K 欠拟合改善）**：`Δ_mean(K=1..3) = mean_{K=1..3}(learned acc_mean) − mean_{K=1..3}(none acc_mean)`，要求 **Δ_mean(K=1..3) ≥ +0.08** 且 **Δ(K=1) ≥ +0.05**（绝对准确率，seed 均值）。成立 → “支持 learned step-embedding 改善短 K 欠拟合”；否则 → “未观察到实质改善（负结果）”。
- **次判据 L2（不伤高 K / 是否拉满）**：K≥6 各 seed 均值全部 ≥ 0.95 且相对基线单点下降 ≤ 0.03；描述 K=1..3 是否达到 >0.95。报告逐 K Δ、per-seed Δ（同 seed/同数据，配对但 n=3）。learned 仅多 1,760 参数（约 +0.4%）。

## 3. 预注册：#2 路由推理期干预（`loop_routing_more.py` 新脚本；基线配方重训 + 保存 checkpoint）

任务/模型/训练完全沿用 `loop_routing.py`（`loop_routing.md` §1）：`[x0,a,b,n,SEP]→f^n(x0) mod 11`（n=6、Kmax=10）；1 个共享 looped block，top-2 MoE（4 experts），d=192、4 heads、d_ff=256；K∼U{6..10}；1500 步、bs=128、lr 1.5e-3 cosine（warmup 100、lr_min 1e-4）、wd=0.01、aux_w=0.02、kmin_mode=n、n_test=400、data_seed=0；seeds 0/1/2。**原脚本不保存权重，故本轮必须按原配方重训**；训练循环逐行复制 `loop_routing.train_one`，仅额外保存 `state_dict` 并跑干预评估。
- **评估集**：**train 590 题（主，与既有 #2 主表同口径；K 相关指标在 train 上非饱和/可分辨）**；test 400 题（次，OOD；预期 ~chance，仅作附录）。
- **复现闸门 G0**：重训后的 `natural` 与 `forced_loop1` 的 train acc-by-K 必须逐 seed、逐 K 与既有 `loop_routing_sum.json` 一致（容差 1e-9；acc 为 590 题均值，若完全复现应逐位相等）。G0 不通过 → 不解读新干预，先查复现。
- **条件**（全部推理期；同一 checkpoint；权重约定与既有 `TopKMoE(forced=...)` 一致：选定 2 个专家后用**当前 router 概率**在这 2 个上归一化加权；不改变 hidden 演化/attention/输出头）：
  1. `natural`：每圈按当前 hidden 正常 top-2 路由（既有基线）。
  2. `forced_loop1`：K=1 正常；K≥2 的所有 token 每圈沿用第 1 圈选出的同一 top-2 专家（既有 `force_mode="loop1"`；复现基线）。
  3. `freeze2_only`：**只冻结第 2 圈**——第 2 圈的所有 token 沿用第 1 圈 top-2；第 3..K 圈自然路由（K=1 不变）。
  4. `freeze2_k2_readout`：**只改 K=2 读出**——K=2 时第 2 圈用 loop1 路由（即 `freeze2_only` 的 K=2）；K≥3 用 `natural`（完全不受干预影响）；K=1 同 natural。直接回答“K=2 单点冻结损失多少”。
  5. `random_all`：每一圈、每个 token 独立均匀随机选 2 个不同专家（4 选 2 共 6 对）；权重用当前 router 概率在这 2 个上归一化；每 seed 做 R=10 次独立采样。
  6. `random_from2`：第 1 圈自然；第 2..K 圈同 `random_all` 随机 top-2；R=10 次采样。
  7. `fixed_01`：每一圈、所有 token 固定用专家 {0,1}（当前 router 概率在 {0,1} 上归一化）。
  8. `fixed_loop1_group`：每一圈、所有 token 固定用**同一个全局专家对** = 该 seed 在 train 上 loop-1 全部 token 的专家选择计数最高的 2 个专家（并列取小下标）；每 seed 报告所选 pair 及计数。
- **随机采样 RNG**：`torch.Generator(device=DEV).manual_seed(20261222 + 1000*seed + draw)`，draw=0..9；每个 (seed, split, condition) 独立重放同一组 draw seed（各条件/各 split 的 draw 0..9 一一对应）。报告：逐 seed 的 10 次 draw 均值/跨 draw sd、3 个 seed 的 draw 均值再取 mean±sd（主口径）；另报 30 个 draw 的 pooled sd。
- **主指标**：train accuracy 按 K=1..10（mean±sd over 3 seeds；random 用每 seed 10 次 draw 的均值再跨 seed 汇总）；**次指标**：NLL、test accuracy（附录）。
- **预注册对比与解释规则**（K=5..10 均值记 `A_{5..10}`；差值单位 = 绝对准确率，1.0 = 100pp；方向一致性 = 逐 seed 同号数）：
  - **C0（部分是恒等式/复现）**：`freeze2_k2_readout` 的 K=2 列 == `freeze2_only` 的 K=2 列 == `forced_loop1` 的 K=2 列；`freeze2_only` 的 K=1 列 == `natural`。
  - **C1（只冻 loop-2 之后，loops≥3 自然重路由能否恢复；对比 `freeze2_only` vs `forced_loop1` vs `natural`）**：
    - 令 `d = A_{5..10}(freeze2_only) − A_{5..10}(forced_loop1)`。
    - 若 `d ≥ +0.02` 且 3/3 seeds 的 `A_{5..10}` 同向为正 → **“后面圈自然重路由能恢复 loop-2 冻结的至少 2pp；loop≥3 的连续重路由对最后 ~5pp 是必要的”**。
    - 若 `d ≤ +0.005` → **“只冻 loop-2 的持续损失已接近全冻结；loop≥3 自然重路由几乎无法恢复”**。
    - 中间 → 部分恢复，报数不定性。
    - 另报 `A_{5..10}(natural) − A_{5..10}(freeze2_only)`（残余损失）：≤0.02 记“基本恢复 natural”，否则“有残余损失”。
  - **C2（路由内容是否有信息；对比 `random_from2` / `random_all` / `forced_loop1` / `natural`）**：
    - `r = A_{5..10}(random_from2)`，`f = A_{5..10}(forced_loop1)`，`n = A_{5..10}(natural)`。
    - 若 `r ≥ n − 0.02` → **“任意重路由即可，路由内容不重要”**；
    - 否则若 `r < f − 0.02` → **“随机重路由比冻结更差；loop-1 选出的专家优于随机专家”**；
    - 否则若 `r ≤ f + 0.02` → **“随机改路由不比冻结好（差距在 ±2pp 内）；收益不来自‘换’本身”**；
    - 否则（`f + 0.02 < r < n − 0.02`）→ 中间，报数。
    - 补充：`random_all` vs `random_from2` 的差 = loop-1 也被随机化的代价（描述性）。
  - **C3（静态全局专家对；描述性）**：比较 `fixed_01`、`fixed_loop1_group`、`forced_loop1`、`natural` 的 `A_{5..10}` 与逐 K 曲线；若 `fixed_loop1_group` 与 `forced_loop1` 差 ≤0.02 且高于 `fixed_01` ≥0.03 → “一个全局好专家对即可保住大部分质量，逐 token 复用 loop-1 不是关键”；若两者都接近 `forced_loop1` → “token 无关的固定专家对就能达到冻结 loop-1 的水平”；若两者都远低于 `forced_loop1` → “逐 token/逐圈的专家选择内容重要”。
- **边界（预先声明）**：toy 是记忆型任务（train 590；held-out test ≈chance）；top-2/4 experts/1 block；R=10 次随机采样只覆盖采样噪声，不增加 seed 数；随机路由只测 router 加权版本（未测 uniform 权重/其他 top-k）；结果不能推出“路由抖动导致振荡”。

### 3.1 本轮明确不做（可选低优先项）

- `1-04 自适应 halt`：需要新的停步机制/置信校准与“真实省算力”口径；按 GAP_AUDIT X-01，属新机制前置门禁之外，本轮不做。
- `K>10 外推`：`ChaseModel` 的 `k_emb`/`Kmax` 与训练 K 范围绑定，K=11/12 需要新代码与 OOD K-embedding 处理；本轮不硬凑，列为后续。
- `1c-A` 的 K-embedding 对照（非训练 K 也训练 `k_emb`）与新任务容量扩展：本轮不做，仅在限制中说明。

---

---

> 本文件是 loop_more.md 预注册部分（§1–§3）在正式 GPU 运行前的快照；正式运行开始后不再改动。

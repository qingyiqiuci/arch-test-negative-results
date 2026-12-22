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

## 4. 运行记录与执行偏差（正式运行后追加）

> 编号说明：开头预注册（§1–§3，22:12 写定；快照 `loop_more_prereg.md`，sha256 `f3857d33cfc095dda8f9b0e18aacfdb1f8ee698063d6704b91bc0301600d2dae`）**逐字保留未改**；其中“§3–§5 的结果 / §6 记录”是占位时编号，本文件实际结构为：§4 运行记录与偏差、§5 #1c-A、§6 #1c-B、§7 #2、§8 未做/限制、§9 文件与追溯。结果追加后已核对：预注册前缀（`## 1.` 至 `## 4.` 之前）sha256 `268823dc0dcbfea3b6c9a5312584aa8e3eb1e1d58dede1fc98049048e8f79a17`，与运行前一致。

- **预注册**：22:12 写定；22:17 保存快照 `loop_more_prereg.md`（sha256 见上）。
- **CPU smoke / 自检**（正式运行前；均不入结论；产物在 `loop_more_smoke/`）：`loop_more_selftest.py` **24/24 PASS**（`loop_more_smoke/loop_more_selftest.log`）；`run_loop_more.ps1 -Smoke` 全链路（1 seed、steps=2、d=24、CPU）~15s 通过；`loop_routing_more.py` 另做 1 次极小 CUDA smoke（3.6s）验证 CUDA generator/ckpt 路径；CPU 多 seed 干跑（p=11、3 seeds、steps=1、R=10、d=32）5.4s 通过。未在放行前跑任何正式 GPU 训练。
- **正式运行**：放行后 **2026-12-22 22:21:06** 启动 `pwsh -NoProfile -File run_loop_more.ps1`，**23:10:09** 结束（**49min 03s**；exit code 0，全部子项完成）。估计空闲 GPU 上 22–26min；实际与 jepa-runner 共享 GPU，训练明显变慢（见下）。**本报告不作任何墙钟/效率结论**。
- **训练耗时（共享 GPU；仅从 run JSON 摘录，非受控计时）**：chase fixed-3 `train_seconds` = 118.1 / 171.5 / 312.1s；fixed-9 = 251.0 / 283.7 / 357.6s；learned = 431.5 / 278.4 / 298.8s；routing = 183.0 / 152.1 / 81.0s（既有基线日志约 64–67s/seed；本轮共享下 81–432s/seed，约 2–6×）。
- **CPU 事后核验**：`python loop_more_verify.py` → `loop_more_verify.json` / `.log`：**26/27 checks PASS**；唯一未过项是预注册 G0 的 1e-9 严格浮点容差（见 §7.1），其余 26 项全过。
- **执行偏差（如实记录；预注册判据未改）**：
  1. **#2 G0：`reproduction.all_match=False` 的正确解释 = 非 bitwise 相同、但数值等价（不是复现失败）**。预注册要求重训的 natural / forced_loop1 与既有 `loop_routing_sum.json` 的 acc-by-K 差 ≤1e-9；实测最大差 **3.495e-8**（各值 8.1e-9–3.5e-8），未达 bitwise 级严格容差。原因已定位为数值口径：基准 acc 用 numpy **float64** 均值、重训 acc 用 torch **float32** 均值（例如 115/590：基准 0.19491525423728814，重训 0.19491524994373322 = float32(115/590)）。**整数正确数 60/60 完全相同、final train loss 3/3 seeds 逐位相同、n_params 相同** → **数值等价、模型复现成立**并继续解读。`loop_routing_more_summary.json → reproduction.all_match=false` 保留（仅表示未过 1e-9 严格容差），并已追加 `reproduction.all_match_meaning`、`numerically_equivalent=true`、`bitwise_identical=false`、`max_abs_acc_diff=3.495e-8` 与 `reproduction_count_level`（`loop_more_verify.py` 事后诊断，未改预注册）。
  2. #1c-A / 1c-B 无配置或判据偏差：`loop_more_chase_summary.json → config_checks.ok=true`；所有配置 seeds=0/1/2，无缺失。
  3. 正式运行比估计慢（共享 GPU），只影响墙钟，不影响准确率。
  4. 原列的 `K>10` 外推、自适应 halt（1-04）、`k_emb` OOD 对照未做，见 §8。

---

## 5. 结果：#1c-A fixed-K=3/9 扫描

**一句话**：fixed-K=3 的 test acc-by-K 峰值在 **K=3**（.633±.017），fixed-K=9 的峰值在 **K=9**（.892±.165），与既有 fixed-K=6 的峰值 K=6（.590±.042）一致地随训练 K 移动；两项预注册判据 **P1、P2 均 PASS**。

### 5.1 test acc by K（3 seeds 均值；每 K n=200；与 #1b 同口径）

| trainK | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 | best-K per seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **fixed-3**（新） | .137 | .244 | **.633** | .293 | .259 | .197 | .282 | .267 | .202 | .135 | **[3, 3, 3]** |
| fixed-6（既有基线） | .124 | .168 | .515 | .454 | .171 | **.590** | .130 | .381 | .384 | .343 | [6, 6, 6] |
| **fixed-9**（新） | .139 | .153 | .451 | .354 | .592 | .428 | .185 | .204 | **.892** | .186 | **[9, 9, 9]** |

sd（3 seeds，ddof=1）：

| trainK | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-3 | .018 | .008 | .017 | .042 | .040 | .043 | .100 | .107 | .053 | .019 |
| fixed-6（既有） | .005 | .005 | .016 | .008 | .018 | .042 | .003 | .062 | .015 | .038 |
| fixed-9 | .017 | .000 | .074 | .116 | .069 | .075 | .081 | .098 | .165 | .075 |

- 来源：`loop_more_chase_summary.json → fixed_sweep.rows[train_k=3|6|9].acc_mean / acc_sd / acc_per_seed`（fixed-3/9 原始 `loop_chase_fixed3_summary.json` / `loop_chase_fixed9_summary.json → aggregate.fixed.*`；fixed-6 原始 `loop_chase_summary.json → aggregate.fixed.*`）。`loop_more_chase_tables.md` 为同表自动生成版。
- 配置核对：`loop_more_chase_summary.json → config_checks`（`fixed3_vs_baseline=[]`、`fixed9_vs_baseline=[]`、`ok=true`；seeds 全为 [0,1,2]；n_params 全 440876；n_train 3805 / 3894 / 3789）。
- 逐 seed 关键值：fixed-3 在 K=3 为 .614/.646/.640；fixed-6 在 K=6 为 .637/.556/.578；fixed-9 在 K=9 为 **1.000/.702/.975**（完整 3×10 逐 seed 曲线在 `... → fixed_sweep.rows[*].acc_per_seed`）。

### 5.2 预注册判据

**P1（主判据：峰值随训练 K 移动）— PASS**
- fixed-3：seed 均值峰值 K=**3**；per-seed 峰值 [3, 3, 3]（3/3）；K=3 准确率 .633±.017，比其余 9 个 K 的均值高 **+.409**；相邻 K2 .244 / K4 .293。
- fixed-9：seed 均值峰值 K=**9**；per-seed 峰值 [9, 9, 9]（3/3）；K=9 准确率 .892±.165，比其余 9 个 K 的均值高 **+.593**；相邻 K8 .204 / K10 .186。
- 既有 fixed-6：峰值 K=6、[6,6,6]、K=6 .590±.042、gap +.294。
- → `loop_more_chase_summary.json → fixed_sweep.P1.all_pass=true`。

**P2（次判据：3×10 矩阵对角线主导）— PASS**

| 读出列 K | fixed-3 | fixed-6 | fixed-9 | 该列最高 | 对角 margin |
|---|---:|---:|---:|---|---:|
| K=3 | **.633** | .515 | .451 | fixed-3 | **+.118** |
| K=6 | .197 | **.590** | .428 | fixed-6 | **+.163** |
| K=9 | .202 | .384 | **.892** | fixed-9 | **+.508** |

→ `fixed_sweep.P2.all_pass=true`。P2 控制“各 K 目标本身难度不同”：在同一列（同一批 test 题、同一个目标函数）上，训练 K 与该列一致的模型最高。

**NLL（次指标，支持性）**：在各自训练 K 上 NLL 最低（fixed-3 K=3 **2.63**；fixed-6 K=6 **3.41**；fixed-9 K=9 **0.71**）；非训练 K 的 NLL 可达 14.15 / 14.76 / 14.30 → 模型在非训练 K 上不仅错，而且过度自信。来源：`fixed_sweep.rows[*].nll_mean`。

### 5.3 解释与边界

- 在无代数特殊 K 的 (4,3,1) pointer-chasing 任务上，**固定 K 训练会让 test acc-by-K 的全局峰落在训练 K，并且峰位随训练 K 移动（3→3、6→6、9→9；各 3/3 seeds）**；P2 对角线（+.118/+.163/+.508）进一步排除“该 K 目标更简单”的解释。这与 #1b“fixed-K=6 峰值在 6”一起，把 phase-lock 的训练分布效应从单点扩展到 3 点。
- **不要比较三个峰的高度**（.633 / .590 / .892）：不同 K 的目标函数难度不同（如 f^9 在 3-循环与不动点上等于恒等映射、在 4-循环上等于 f；f^3 在 4-循环上是 f^{-1}），峰高不是“锁相强度”；跨模型可比的量是峰位与 P2 对角线 margin。
- **局部次峰仍在**：fixed-3 在 K=4/5/7/8 约 .259–.293；fixed-9 在 K=3/5/6 约 .428–.592（K=5 次峰 .592）；fixed-6 在 K=3/4/8/9 约 .381–.515。与 (4,3,1) 循环的部分重复一致（描述性；本轮未按 x0 所在循环长度拆分误差，因为 `loop_chase.py` 不保存权重）。
- **K-embedding 混淆（预先声明的边界）**：fixed-K 训练时，只有训练 K 的 `k_emb` 行被训练；其它 K 的 `k_emb` 为未训练/OOD。因此本扫描严格说明的是“**fixed-K 训练分布效应/峰值随训练 K 移动**”，**不能单独证明峰位来自“读第 K 圈”的 loop 动力学而非 K-embedding 过拟合**。要把两者分开需要额外训练“全 K 都训练 `k_emb`”或“不给 K 输入”的对照——本轮未做（§8）。
- toy 边界：p=8、40k train / 2k test、d=160、1 block、3 seeds；test 表未见。不是真实 LLM。

---

## 6. 结果：#1c-B random-K + learned step embedding

**一句话（负结果）**：random-K + `step_mode=learned` **没有**改善短 K 欠拟合：K=1/2/3 为 .298/.545/.744，反而略低于既有 random-K（`step_mode=none`）的 .343/.586/.790（Δ 均值 **−.044**）；主判据 **L1 FAIL**，高 K 护栏 L2 PASS（K≥6 仍 ≥.998）。K=1–3 仍远未到 95%。

### 6.1 test acc by K（3 seeds 均值；每 K n=200）

| step_mode | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none（既有 `chase_main` baseline） | .343 | .586 | .790 | .918 | .993 | 1.000 | 1.000 | .996 | .961 | .998 |
| learned（新，+1,760 参数） | .298 | .545 | .744 | .913 | 1.000 | .999 | 1.000 | 1.000 | .998 | 1.000 |
| **Δ（learned − none）** | **−.045** | **−.041** | **−.046** | −.005 | +.007 | −.001 | .000 | +.004 | +.037 | +.002 |
| none sd | .010 | .080 | .217 | .072 | .013 | .000 | .000 | .006 | .067 | .003 |
| learned sd | .115 | .000 | .219 | .142 | .000 | .003 | .000 | .000 | .003 | .000 |

- 来源：`loop_more_chase_summary.json → learned.delta_mean / learned.none.acc_mean / learned.learned.acc_mean`（`learned.none` 原始 `loop_chase_summary.json → aggregate.rand.*`；`learned.learned` 原始 `loop_chase_learned_summary.json → aggregate.rand.*`；表 `loop_more_chase_tables.md`）。
- 配置核对：`config_checks.learned_vs_baseline=[]`；`n_params` 440876 → **442636**（+11×160=1760，+0.4%）；`learned.aligned_seeds=[0,1,2]`、`seed_sets_equal=true`。

### 6.2 预注册判据、逐 seed、NLL

- **L1（主判据：短 K 改善）— FAIL**：阈值要求 Δ均值(K=1..3) ≥ +0.08 且 Δ(K=1) ≥ +0.05；实测 **−.0439**（none .5729 → learned .5290）与 **−.0447**（.3429 → .2982）。→ `learned.L1.pass=false`。
- **逐 seed 方向（配对）**：K=1 Δ = [−.120, +.096, −.110]；K=2 = [.000, +.010, −.134]；K=3 = [−.005, −.217, +.085] → **K=1/2/3 各只有 1/3 seeds 正向**，不存在稳定的短 K 收益（完整 3×10 在 `learned.delta_per_seed`）。逐 seed 曲线：learned K1 .220/.431/.244、K3 .995/.587/.651；none K1 .340/.335/.354、K3 1.000/.804/.566。
- **L2（护栏：不伤高 K）— PASS**：learned 的 K=6..10 = .9985/1.000/1.000/.9983/1.000（全部 ≥.95）；相对基线单点最大下降 −.0015（≤.03）。K=5 也由 .993→1.000、K=9 由 .961→.998（种子 2 的 K=9 由 .884→.995）。→ `learned.L2.pass=true`。
- **NLL（次指标）**：K=1–3 none 1.528/1.314/.366 → learned 1.673/1.483/.425（略差）；K≥5 相当或略好（如 K=5 .033→.012、K=9 .098→.023）。与准确率方向一致。来源：`learned.none.nll_mean` / `learned.learned.nll_mean`。
- **无 phase-lock**：learned 的 best-K per seed = [4, 5, 5]，K≥5 接近 1.0，形状与 random-K none 相同；没有出现固定 K 峰。

**结论**：learned step embedding（每圈一个可学习 step 向量）这一低成本改动**不足以**改善 random-K 的 K=1–3 欠拟合；短 K 仍欠拟合（.298/.545/.744，均低于 .95），整体反而略降。该实验否定“仅加 step embedding 就能把短 K 拉满”的期望；但不能区分欠拟合来自容量、优化/数据分配（每 K 仅 ~1/10 batch）还是接口本身。保留为负结果；不把 K≥5 的饱和说成改善。

---

## 7. 结果：#2 路由推理期干预（3 seeds 重训 + 8 条件；train 590 题为主）

**一句话**：复现闸门在**题级正确数**上完全通过（0/60 不一致）；干预结果清晰区分了三点：**(i)** 只冻结 loop-2 的损失是短暂的（K=3 −2.0pp、K=4 −0.7pp，K≥5 基本恢复；A_{5..10} .9989 vs natural 1.000），**forced_loop1 持续的 ~5.2pp 损失来自 loops≥3 仍被冻结**（C1）；**(ii)** 但“任意重路由”不够：随机 top-2（loops≥2）A_{5..10}=.9177，−8.2pp vs natural、−3.0pp vs forced_loop1（3/3 seeds 更差），随机化 loop-1 更崩到 .6966（C2）；**(iii)** 每圈固定一个全局专家对只剩 .489（{0,1}）/ .565（loop1 全局 top-2 对），远低于 forced_loop1 的 .948（−.382 / −.459）→ **逐 token 的专家分配本身承载大量路由内容**（C3）。所有对比基于 3 seeds、单一 toy；无因果 mediation、无墙钟结论。

### 7.1 复现闸门 G0（重训是否复现既有 #2 权重/曲线）

- 重训：`loop_routing_more.py` 以 `loop_routing.train_one` 的逐行同配方（1500 步、bs128、d=192、seeds 0/1/2；train 590 / test 400；n_params=**549,967**）重训并保存 `loop_routing_more_ckpt_s{0,1,2}.pt`。
- **严格浮点判据（预注册 1e-9）**：`reproduction.all_match=false`。最大 |Δacc| = **3.495e-8**（各 seed×条件 8.1e-9–3.5e-8）。**这不是复现失败**：`all_match=false` 仅表示未达 bitwise 级 1e-9 严格容差；重训与基线**非 bitwise 相同、但数值等价**（见下）。
- **原因与补充诊断（事后，`loop_more_verify.py`）**：基准 `loop_routing_sum.json` 的 acc 是 numpy float64 均值；本轮 `logits_to_stats` 用 torch float32 均值。例：seed0 natural K=1，基准 0.19491525423728814 = 115/590（float64），重训 0.19491524994373322 = float32(115/590)。
- **整数正确数检查**：3 seeds × {natural, forced_loop1} × 10 K = **60/60 完全一致（0 个不一致）**；例如 seed0 natural = [115,370,558,590,590,590,590,590,590,590]，forced_loop1 = [115,364,524,556,560,560,556,553,553,551]，seed1/2 同样全同（`loop_routing_more_summary.json → reproduction_count_level.per_seed`；`loop_more_verify.json`）。
- **final train loss 逐位相同**：seed0 0.0200835283100605；seed1 0.020068688429892064；seed2 0.020065871477127076（`reproduction.per_seed[*].final_loss_recent`）。n_params 相同。
- **判定**：`all_match=False` = **非 bitwise 相同**（max_abs_diff ~1e-8，仅 float32/float64 均值舍入），**但数值等价**：正确数 60/60 全同、final loss 逐位相同、n_params 相同 → **复现成立，不是失败**；继续解读下列干预。`reproduction.all_match_meaning` / `numerically_equivalent=true` / `bitwise_identical=false` 与 `reproduction_count_level` 为事后补充说明（`loop_more_verify.py` 追加），不修改预注册的严格 1e-9 判定。
- 复现后的自然/强制曲线与既有报告一致（下表 natural/forced_loop1 行即本轮重训值）。

### 7.2 主表：train acc by K（3 seeds 均值；random 为每 seed 10 个 RNG draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | .175 | .606 | .941 | .999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| forced_loop1（既有对照） | .175 | .589 | .889 | .947 | .951 | .952 | .950 | .946 | .945 | .942 |
| **freeze2_only**（只冻 loop-2；loops≥3 自然） | .175 | .589 | .921 | .992 | .997 | .999 | .999 | .999 | .999 | .999 |
| **freeze2_k2_readout**（仅 K=2 单点冻结） | .175 | .589 | .941 | .999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **fixed_01**（所有圈/token 固定 {0,1}） | .149 | .334 | .442 | .480 | .492 | .495 | .495 | .486 | .485 | .481 |
| **fixed_loop1_group**（所有圈/token 固定一个全局 loop1-top2 对） | .162 | .377 | .518 | .556 | .569 | .570 | .567 | .568 | .562 | .556 |
| **random_all**（每圈/token 随机 top-2） | .156 | .366 | .540 | .629 | .673 | .693 | .701 | .705 | .705 | .702 |
| **random_from2**（loop1 自然；loops≥2 随机 top-2） | .175 | .523 | .775 | .873 | .908 | .918 | .922 | .923 | .919 | .916 |

sd（3 seeds；random 条件的 sd 跨 seed = 每 seed 10-draw 均值的 sd）：

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | .018 | .032 | .022 | .001 | .000 | .000 | .000 | .000 | .000 | .000 |
| forced_loop1 | .018 | .039 | .015 | .012 | .009 | .008 | .008 | .009 | .009 | .008 |
| freeze2_only | .018 | .039 | .019 | .006 | .005 | .002 | .002 | .001 | .001 | .001 |
| freeze2_k2_readout | .018 | .039 | .022 | .001 | .000 | .000 | .000 | .000 | .000 | .000 |
| fixed_01 | .030 | .056 | .054 | .037 | .032 | .027 | .024 | .029 | .026 | .027 |
| fixed_loop1_group | .010 | .045 | .079 | .080 | .075 | .066 | .063 | .063 | .069 | .070 |
| random_all | .006 | .016 | .034 | .044 | .045 | .047 | .045 | .047 | .047 | .047 |
| random_from2 | .018 | .025 | .032 | .028 | .021 | .018 | .017 | .014 | .014 | .014 |

- 来源：`loop_routing_more_summary.json → aggregate.train[condition].acc_mean / acc_sd / acc_per_seed`；`loop_routing_more_tables.md` 为同表自动生成版。`freeze2_only` = 第 2 圈所有 token 沿用 loop1 top-2、第 3..K 圈自然；`freeze2_k2_readout` = 只有 K=2 读出用 frozen-loop2 前向，K≥3 完全用 natural（= 需求里的“K=2 用 loop1 路由、K≥3 natural”）；`random_*` 权重 = 当前 router 概率在随机选中的 2 个专家上归一化（与既有 forced 约定一致）；`fixed_loop1_group` 的 pair 由各 seed 在 **train** 上 loop-1 全 token 选择计数最高的 2 个专家决定（见 §7.4）。
- **test（400，OOD）**：A_{5..10} = natural .1374、forced .1318、freeze2_only .1362、freeze2_k2_readout .1374、random_from2 .1264、random_all .1103、fixed_01 .0951、fixed_loop1_group .0917（chance≈.091）；仍接近 chance，与既有 #2 的 OOD 边界一致（`aggregate.test`）。
- **随机采样噪声（R=10）**：A_{5..10} 的 draw 内 sd：random_from2 各 seed .0074/.0088/.0068；random_all .0160/.0071/.0147；逐 K 的 draw 内 sd 均值最大 random_from2 .0139、random_all .0155；30 个 draw 的 pooled sd 最大 .0296 / .0417。RNG seed = 20261222 + 1000·model_seed + draw（`config.random_base_seed`、`runs[*].train[cond].draws[*].rng_seed`）。跨 seed 差异大于 draw 噪声（如 random_from2 A_{5..10} per-seed .9023/.9160/.9348）。

### 7.3 预注册对比（`K=5..10` 均值记 A_{5..10}；来源 `loop_routing_more_summary.json → contrasts_train`）

**A_{5..10} 汇总**

| condition | mean | per-seed |
|---|---:|---|
| natural | 1.0000 | [1.0000, 1.0000, 1.0000] |
| forced_loop1 | .9477 | [.9415, .9452, .9565] |
| freeze2_only | .9989 | [1.0000, 1.0000, .9966] |
| freeze2_k2_readout | 1.0000 | [1.0000, 1.0000, 1.0000] |
| fixed_01 | .4891 | [.5017, .4585, .5071] |
| fixed_loop1_group | .5654 | [.5102, .6407, .5455] |
| random_all | .6966 | [.6608, .7490, .6801] |
| random_from2 | .9177 | [.9023, .9160, .9348] |

**C0（恒等式/一致性）— PASS**：`forced_loop1`、`freeze2_only`、`freeze2_k2_readout` 在 K=2 的 acc 完全相等；`freeze2_only` 在 K=1 与 natural 相等；readout 版 K≥3 与 natural 全等（`C0_sanity.pass=true`，三个 max diff 均为 0）。

**C1（只冻 loop-2 后 loops≥3 自然重路由能否恢复）— 判定 `loops_ge3_natural_rerouting_recovers_ge_2pp`**
- `d = A(freeze2_only) − A(forced_loop1)` = **+.0511**（≥+.02）；逐 seed d = [+.0585, +.0548, +.0401]（**3/3 为正**）。
- `natural − freeze2_only` 残余 = **+.0011**（逐 seed [0, 0, +.0034]）→ `essentially_restored_natural`。
- 逐 K 看：freeze2_only 相对 natural 的损失在 K=2 为 −.017（=循环被冻）、K=3 **−.020**、K=4 **−.007**、K=5 −.003、K≥6 −.001；而 forced_loop1 相对 natural 的损失在 K=3..10 持续约 **−.048…−.058**。
- `freeze2_k2_readout` 只在 K=2 低于 natural（.589 vs .606，−.017），K≥3 与 natural 完全一致 → **K=2 单点冻结只损失 1.7pp**。
- → forced_loop1 的持续 ~5pp 损失**不是** loop-2 单点造成，而是 loops≥3 一直被冻结、无法自然重路由；把 loops≥3 放开即可恢复到 .9989（natural 1.0）。

**C2（路由内容是否有信息）— 判定 `random_worse_than_frozen`**
- `random_from2` A_{5..10}=.9177；vs natural **−.0823**；vs forced_loop1 **−.0300**；逐 seed 的 (random_from2 − forced_loop1) = [−.0393, −.0292, −.0217]（**3/3 为负**）。
- `random_all` A_{5..10}=.6966：vs natural **−.3034**；vs random_from2 **−.2211**（逐 seed [−.2414, −.1670, −.2547]）。
- → 不符合“任意重路由即可”（−8.2pp 而非 ≥−2pp）；随机重路由比冻结 loop-1 专家还差 3.0pp（3/3 seeds）→ **不是“换”本身有用，而是有方向/学到的路由内容有用**；把 loop-1 也随机化会再崩 22.1pp → **loop-1 路由内容尤其关键**。

**C3（静态全局专家对；描述性）— 判定 `static_pairs_far_below_frozen`**
- `fixed_01` A_{5..10}=.4891（vs forced −.4587）；`fixed_loop1_group`=.5654（vs forced −.3823）；两组都比 forced_loop1 低 38–46pp，落在 `.48–.57` 的平台，而 forced_loop1 是 `.94–.95`、natural 1.0。
- 两个静态对之差 `fixed_loop1_group − fixed_01` = **+.0764**：loop-1 全局 top-2 对确实比 {0,1} 好，但远不足以接近 forced_loop1。
- 各 seed 选出的全局 pair（train loop-1 全 token 计数，每 seed 2950 tokens）：seed0 **[1,3]**，counts [1431, 1548, 1386, 1535]；seed1 **[2,3]**，counts [1457, 1442, 1488, 1513]；seed2 **[2,3]**，counts [1453, 1439, 1523, 1485]（`loop1_group_per_seed`）。loop-1 的 usage 接近均匀（每个 expert 约 47–53%），因此“全局 top-2”只覆盖约一半 token 的首选，固定成一个全局对会丢掉逐 token 的分配信息。
- → **逐 token 的 loop-1 专家分配本身承载大量有用路由内容**；仅把专家“集合”固定为全局一对会崩，而逐 token 复用 loop-1 对只损失 ~5pp（且该损失主要来自后续圈不可重路由，见 C1）。这也解释了为什么 `fixed_01`/`fixed_loop1_group` 远差于 `forced_loop1`。

### 7.4 机制解读、与既有 #2 报告的关系、边界

- **对既有 #2 结论的细化**：原文“强制 K≥2 沿用 loop1 掉 ~5pp、说明连续重路由必要”方向正确，但本轮表明 **5pp 几乎全部来自 loops≥3 的重路由被禁**，不是“第 2 圈若不换专家就完了”：只冻 loop-2 的持续损失仅 −0.11pp（A_{5..10}），K=2 单点只 −1.7pp；而放开 loops≥3 后，即便 loop-2 仍被冻结，也能恢复到 .9989。原文“不是第二圈单点、而是 loop2→3 及以后连续重路由”得到直接干预支持。
- **新增的限定**：连续重路由必须是**学到的/有方向的自适应**，不是任意改变：随机 top-2（loops≥2）比冻结 loop1 还差 3.0pp；随机化 loop1 直接 −30.3pp vs natural。因此“路由变化与质量提升相关”不能读成“更多随机变化更好”；关键在**逐 token 的专家内容**。静态全局专家对（不论 {0,1} 还是 loop1 全局 top-2）只剩 ~.49–.57，说明 top-2 MoE 的收益很大一部分来自 loop-1 已经形成的 token-specific 专家分配；全局只保留一个 pair 会丢掉这部分。
- **边界（预先声明）**：toy 记忆型任务（train 590；held-out test≈chance）；1 block、top-2、4 experts、d=192、1500 步、3 seeds；R=10 只覆盖随机采样噪声，不是更多 seeds；随机只测 router 加权重归一化（未测 uniform 权重/其他 top-k/专家数；2-02 低优先）；`fixed_*` 的权重为当前 router 概率在所选 pair 上归一化（与 forced 约定一致）；无逐层（只有一层）、无 FLOPs/墙钟；无正式因果 mediation。不能推出“路由抖动导致振荡”。
- **建议写入主报告的措辞**（如采用）：①“fixed-K=3/9 的 test 峰值分别落在 3/9（3/3 seeds），支持 phase-lock 随训练 K 移动（P1/P2 通过）；但 K-emb 在非训练 K 为 OOD，不能单独归因于 loop 动力学”；②“learned step embedding 未改善 random-K 的短 K 欠拟合（K=1–3 均值 −4.4pp；负结果）”；③“route 干预：仅冻 loop-2 的持续损失可忽略（A_{5..10} .9989 vs 1.0），forced-loop1 的 5pp 损失来自 loops≥3 不可重路由；但随机重路由比冻结更差 3pp、静态全局专家对只剩 .49–.57 → 路由内容（逐 token 的 loop-1 分配）和后续圈的学习式重路由都重要”。

---

## 8. 未做 / 后续项与限制

- **1-04 自适应 halt：未做。** 需要新的停步/置信校准机制与真实省算力口径（GAP_AUDIT X-01 前置门禁）；本轮不硬凑，也不宣称任何省算力。
- **K>10 外推：未做。** `ChaseModel` 的 `Kmax` 固定为 10、`k_emb` 只到 10；K=11/12 需新代码并处理 OOD K-embedding（或改任务不给 K 输入）。留作后续。
- **#1c-A 的 K-embedding 对照：未做。** fixed-K 训练下非训练 K 的 `k_emb` 行未训练；本轮未做“全 K 训练 k_emb”“冻结/共享 k_emb”或“读循环 × k_emb 输入”的 2×2 分离，因此峰位移动只能归因到“训练分布”，不能单独归因 loop 动力学。详见 §5.3。
- **#1c-B 的容量/优化/数据分配对照：未做。** 只测了 `step_mode=learned` 相对 none；未测 curriculum、按 K 重加权、更多步/更大模型、按 K 分桶 loss 等，因此“为什么短 K 仍欠拟合”没有定论。
- **#2 的补充控制：未做。** uniform 权重的随机路由、随机 top-k 其它 k、专家数/aux 权重/层数敏感性（2-02 低优先）、每层不同固定对（本模型只有 1 个 MoE 层）、正式因果 mediation（2-03）、FLOPs/墙钟（2-04）。随机权重只测了 router 概率归一化版本。
- **统计与规模边界**：所有结论是 3 seeds（0/1/2）的均值±sd 与逐 seed 方向；无显著性检验；routing 为单一记忆型 toy、test 400 仅作附录（OOD≈chance）；chase 为 p=8 合成 pointer-chasing、test 200/K、未见表；单卡 RTX 5080；训练耗时受共享 GPU 影响，不能作效率证据。没有真实 LLM/AGI 外推。
- **原 `loop_chase.py` / `loop_routing.py` 及既有 JSON、`FINAL_VERDICT.md`、`VALIDATION_PLAN.md`、`NEGATIVE_RESULT_RECORD.md` 均未修改。**

---

## 9. 文件清单与数字追溯

### 9.1 本轮新建文件（均在 `E:\file\ai\survive\arch_test\`）

| 类型 | 文件 | 说明 |
|---|---|---|
| 报告/预注册 | `loop_more.md`（本文件）、`loop_more_prereg.md` | 预注册快照 sha256 `f3857d33…d2dae`；正文前缀 sha256 `268823dc…9a17`（运行前后一致） |
| 脚本 | `loop_routing_more.py` | #2 重训 3 seeds + ckpt + 8 条件干预 + 汇总/对比（新，未改既有） |
| 脚本 | `loop_more.py` | #1c 汇总/判据检查（只读 JSON） |
| 脚本 | `run_loop_more.ps1` | 一键运行；`-Smoke` 为 CPU 冒烟（~15s） |
| 脚本 | `loop_more_selftest.py` | CPU 自检 24/24；`loop_more_smoke/loop_more_selftest.log` |
| 脚本 | `loop_more_verify.py` | CPU 事后核验；`loop_more_verify.json` / `.log`（26/27；唯一未过为严格 G0 浮点容差） |
| #1c-A 新结果 | `loop_chase_fixed3_runs.json` / `_summary.json` / `.log`；`loop_chase_fixed9_runs.json` / `_summary.json` / `.log` | 3 seeds × 3000 步；独立于原 `loop_chase_runs.json` |
| #1c-B 新结果 | `loop_chase_learned_runs.json` / `_summary.json` / `.log` | `--modes rand --step_mode learned`，3 seeds × 3000 步；独立 |
| #1c 汇总 | `loop_more_chase_summary.json`、`loop_more_chase_tables.md`、`loop_more_chase.log` | 组合 fixed-3/6/9 + learned vs none；P1/P2/L1/L2 |
| #2 结果 | `loop_routing_more_runs.json`、`loop_routing_more_summary.json`、`loop_routing_more_tables.md`、`loop_routing_more.log`、`loop_routing_more_ckpt_s0/1/2.pt` | 8 条件、R=10、per-seed、固定对、复现、C0–C3 |
| 冒烟（不入结论） | `loop_more_smoke/` | CPU smoke、CUDA tiny smoke、selftest、dry-run 的 JSON/log；不得引用为结果 |

### 9.2 数字 → JSON 路径（全部可由脚本重算）

| 报告数字 | 来源 JSON / 键 |
|---|---|
| fixed-3/6/9 主表、sd、best-K、gap、nll | `loop_more_chase_summary.json → fixed_sweep.rows[train_k=3\|6\|9].{acc_mean,acc_sd,acc_per_seed,best_k_per_seed,gap_train_k_minus_other_mean,nll_mean}`（原始：`loop_chase_fixed3_summary.json`、`loop_chase_fixed9_summary.json`、`loop_chase_summary.json` 的 `aggregate.fixed.*`） |
| P1、P2 | `loop_more_chase_summary.json → fixed_sweep.P1`、`fixed_sweep.P2`；`criteria.P1_phase_lock_moves=true`、`criteria.P2_diagonal_dominance=true` |
| learned/none 表、Δ、逐 seed、L1、L2、参数 | `loop_more_chase_summary.json → learned.{none,learned,delta_mean,delta_per_seed,L1,L2,n_params_none,n_params_learned}`；`criteria.L1_shortK_improves=false`、`criteria.L2_highK_guardrail=true` |
| #2 复现严格判定 | `loop_routing_more_summary.json → reproduction`（`all_match=false` 仅指未过 1e-9 严格容差；`all_match_meaning`、`numerically_equivalent=true`、`bitwise_identical=false`、`max_abs_acc_diff=3.495e-8`） |
| #2 复现题级/损失/参数 | `loop_routing_more_summary.json → reproduction_count_level`（`count_mismatches=0`, `max_abs_acc_diff=3.495e-8`, `final_loss_bit_identical=true`, `n_params_match=true`）；`loop_more_verify.json` |
| #2 主表、sd、A_{5..10}、逐 seed | `loop_routing_more_summary.json → aggregate.train[condition].{acc_mean,acc_sd,acc_per_seed,a_5_10_mean,a_5_10_per_seed}`；random 采样 sd：`acc_sd_over_draws_within_seed_mean`、`acc_draw_pooled_sd`；逐 draw：`loop_routing_more_runs.json → [seed].train[condition].draws[*]` |
| #2 test（OOD） | `loop_routing_more_summary.json → aggregate.test[condition].a_5_10_mean` / `acc_mean` |
| fixed_loop1_group pair/counts | `loop_routing_more_summary.json → loop1_group_per_seed[s]`（及 `runs[*].loop1_group`） |
| C0–C3 判定与数值 | `loop_routing_more_summary.json → contrasts_train.{C0_sanity,C1_second_loop,C2_random_routing,C3_static_pairs}`（`loop_more_verify.py` 重新计算并核对通过） |
| 训练秒数/共享 GPU 附注 | `loop_chase_fixed3_runs.json`、`fixed9`、`learned` 的 `train_seconds`；`loop_routing_more_runs.json → [seed].meta.train_seconds`（原基线 `loop_routing_runs.json → runs[*].train_seconds`） |
| 核验汇总 | `loop_more_verify.json → checks[]`（26/27 PASS；`expected_precision_artifact_failures=[G0 strict float tolerance]`） |

### 9.3 复现命令

```powershell
cd E:\file\ai\survive\arch_test
# 正式全流程（约 49min，含共享 GPU；空闲估计 22–26min）：fixed-3 → fixed-9 → learned → #1c 汇总 → #2 重训+干预
pwsh -NoProfile -File run_loop_more.ps1
# CPU 事后核验 + 判据/复现检查（只读 JSON）
python loop_more_verify.py
# 可选：CPU 自检 / 冒烟（不占 GPU，写 loop_more_smoke/）
python loop_more_selftest.py
pwsh -NoProfile -File run_loop_more.ps1 -Smoke
```
（`run_loop_more.ps1` 内部：`loop_chase.py --modes fixed --fixed_k 3|9 --seeds 0,1,2 --steps 3000 --d 160`；`loop_chase.py --modes rand --step_mode learned ...`；`loop_more.py`；`loop_routing_more.py --seeds 0,1,2 --steps 1500`。routing 若中断重跑会载入 `*_ckpt_s*.pt` 不重训；chase 按 tag/mode/seed 跳过已完成。）

---

## 10. 最终摘要（供主报告引用）

- **#1c-A（正结果）**：fixed-K=3/9 的 test acc-by-K 峰值分别落在 **K=3**（.633±.017，best-K [3,3,3]）与 **K=9**（.892±.165，best-K [9,9,9]）；既有 fixed-K=6 峰值 K=6（.590±.042，[6,6,6]）。**P1（峰位随训练 K 移动）与 P2（对角线主导：K=3/6/9 列对应模型最高，margin +.118/+.163/+.508）均 PASS**。边界：非训练 K 的 `k_emb` 为 OOD，不能单独归因 loop 动力学。
- **#1c-B（负结果）**：random-K + learned step embedding 未改善短 K：K=1/2/3 = .298/.545/.744 vs none .343/.586/.790；Δ均值(K1–3)=**−.0439**、Δ(K1)=**−.0447**（阈值 +.08/+.05）→ **L1 FAIL**；K≥6 仍饱和（≥.9985）→ L2 PASS。仅加 step embedding 不足以拉高低 K。
- **#2（机制对照）**：复现 `all_match=False` 仅指**非 bitwise**（max|Δacc|=3.5e-8，float32/float64 均值舍入），**数值等价**（正确数 60/60 全同、loss 逐位相同、n_params 相同）→ 复现成立。A_{5..10}：natural **1.0000**、forced_loop1 **.9477**、freeze2_only **.9989**、freeze2_k2_readout **1.0000**、fixed_01 .4891、fixed_loop1_group .5654、random_all .6966、random_from2 .9177。→ 只冻 loop-2 的持续损失可忽略（K=3 −2.0pp、K=4 −0.7pp，K≥5 恢复；K=2 单点 −1.7pp）；forced_loop1 的 ~5.2pp 损失来自 **loops≥3 不可自然重路由**；但随机重路由比冻结还差 **3.0pp**（3/3 seeds）、随机化 loop-1 −30.3pp、静态全局专家对只剩 .49–.57 → **路由内容（逐 token 的 loop-1 分配）与后续圈的学习式重路由都重要**。
- **未做**：1-04 自适应 halt、K>10 外推、`k_emb` OOD 对照、uniform 权重随机路由等（§8）。
- **核验**：`loop_more_verify.py` **26/27 PASS**（唯一未过为严格 1e-9 G0 容差；`all_except_expected_precision_artifact_pass=true`）；`loop_more_selftest.py` 24/24 PASS；预注册前缀 sha256 运行前后一致。3 seeds、toy；无墙钟/效率结论（共享 GPU）。

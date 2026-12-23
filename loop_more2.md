# Round 25 补充实验（#8 / #1 / #2）：D10 三 seeds、p=12/D8 再试、adaptive halt、K>10 外推、routing 敏感性

> 2026-12-23，`arch_test`。承接 `ROUND25_PLAN.md` §D（D1–D6）。**预注册写定：2026-12-23 06:45（Asia/Shanghai）**，先于本文件下方任何正式新训练（D1 按 ROUND25_PLAN 已于 06:32 启动，D2 pilot 于 06:36 启动；D3/D4/D5 在本预注册写定后才启动）。若执行有偏差只在 §8 记录，不回改判据。  
> 承接：`loop_vs_depth.md`（D6/D8 等 FLOPs 对照）、`loop_vs_depth_more.md`（compile/显存/variable-depth/D10 pilot）、`loop_more.md`（#1c fixed-K 3/6/9、learned step-emb、#2 routing 干预）。
> 全部为 toy proxy（合成 pointer-chasing / 记忆型 affine task）；3 seeds；训练时间受共享 GPU 影响，**不作墙钟/效率结论**（D3 的 halt 计时是同进程内相对比较，单独标注）。不宣称 AGI/真实 LLM。

## 0. 预注册（运行前写定）

### D1（#8；按 ROUND25_PLAN）：D10/p=8 3 seeds × 3 variants 完整

- 设置：p=8、cycle type (5,3)（order 15）、**D=10**（每 token 10 次 block 应用）、d=128、4 heads、d_ff=256、top-1 MoE 4 experts、learned step emb、bs=128、lr 1.5e-3 cosine（warmup 100、lr_min 1e-4）、wd=.01、aux_w=.02、**1800 步**、data_seed=0、40k train / 2k test、seeds 0,1,2；variants deep / loop_mid / loop_all。复用 Round 24 pilot 的 deep s0、loop_mid s0（同一 `loop_vs_depth_hard.py` 配方、同 tag `lvd_d10`、同输出文件续跑）；新补 7 个 run 使 9/9 完整。
- 记录：acc 曲线（step 200/300/450/600/900/1200/1500/1800；2k test）、final acc、params、FlopCounterMode FLOPs/seq（预期 119.81M 等 FLOPs）、训练峰值 CUDA 显存、train_seconds（共享 GPU，仅附注）。
- 读法（描述性，无二值门）：等 FLOPs 下比较 deep / loop_mid / loop_all 的**非饱和区（step 200–450）收敛曲线**与 final；若 loop 任一 variant 在非饱和区 ≥ deep 或 final 更高，如实报；否则支持“等 FLOPs 下 deep 不慢于 loop（甚至更早）”。**约 1800 步三者均可能饱和**；饱和只说明任务上限，不作优势结论。

### D2：p=12/D=8 再试（更长 / 更大 d / curriculum）

- 旧 pilot（`loop_vs_depth_hard_pilot.log`，800 步、d=128、p=12 单 12-cycle、D=8）三者均 ~chance（.10–.14，loss~2.3）。本轮用同一 `loop_vs_depth_hard.py`（p=12、cycle_mode=single、D=8）做 pilot：先 deep only、更长（3000 步，d=128）；若仍 ~chance，再试更大 d（192/256，3000–6000 步）或等价 curriculum（先易后难，具体写进结果），判定“可学性”。
- **可学判据**：pilot 的 deep 最终 test acc（≥.80，即 12 类 chance .083 之上显著）→ 视为可学；随后在**最小可学设置**跑 3 seeds × {deep, loop_mid, loop_all} 等 FLOPs 完整对照（同配方、同 steps），报 curves/final/params/显存。若所有 pilot 均不收敛（acc < .30 且 loss 无明显下降）→ 记录为当前容量/步数下不可学边界，**不引 loop 结论**（不拿失败 pilot 说 loop 不行）。
- 额外：若长时间 pilot 显示“loss 已开始下降但 acc 仍低”，记录 learning 进度并给判断；不强行宣布不可学。

### D3：adaptive halt（#1b random-K 模型；3 seeds）

**问题**：在 #1b pointer-chasing random-K 模型上，能否用置信 / 状态稳定 / 学习 halt head 在**保持准确率**的前提少跑循环？报 acc–实际圈数–wall-clock。

- **任务/架构**：与 `loop_chase.py` chase_main 相同（p=8 cycle (4,3,1)、d=160、4 heads、d_ff=256、top-1 MoE 4 experts、step_mode=none、3000 步、bs=128、lr 1.5e-3 cosine、warmup 100、lr_min 1e-4、aux_w=.02、data_seed=0、40k train / 2k test、seeds 0,1,2）。K∈1..10 random。
- **两个模型**（各 3 seeds；同一数据/同 seed）：
  - `standard`：原 #1b 训练（loss 只在 cycle K，+ aux_w·aux_last）。作为“原模型能否早停”的对照。
  - `anytime`：**所有圈 t=1..10 都监督同一目标** `y=f^K(x0)`（`k_emb(K)` 仍在 SEP；loss = mean_{t=1..10} CE(logits_t, y) + aux_w·mean_t aux_t）。每个 cycle 都有可用的答案与置信度，halt 才有意义。
- **数据/校准**：main train/test 用 `build_data(seed=0)`（38k/2k，test 200/K）；halt head 训练集 A = `build_data(seed=1, n_rows=3000, n_test=3000)` 的 test 段（3000 题，同分布、新表）；阈值选择集 B = `build_data(seed=2, n_rows=1500, n_test=1500)` 的 test 段（1500 题）。**只在 B 上选阈值，test 只评一次**。
- **halt 判据**（对每例从 t=1 起顺序检查；到 t=10 未触发则输出 t=10；读 logits_t 的 argmax）：
  1. `conf`：p_max(t)=max softmax(logits_t) ≥ τ；τ 网格 {0.5,0.6,0.7,0.8,0.9,0.95,0.98,0.99,0.995,0.999}。
  2. `stab`：t≥2 且 cos(h_{t-1}, h_t) ≥ ρ（h_t = SEP hidden state）；ρ 网格 {0.5,0.7,0.8,0.9,0.95,0.98,0.99,0.995,0.999}；t=1 不停。
  3. `head`：小型 MLP（输入 [h_t(160), p_max, entropy, top1−top2 logit margin, cos(h_{t-1},h_t)(t=1 记 −1), t/10]；标准化；165→64→1，ReLU）预测“当前 argmax 正确”二分类，训练集 A（t=1..10 全部点；BCE，Adam 1e-3、batch 512、20 epochs、weight decay 1e-4；每个 model seed 一个 head）；halt 当 P_correct ≥ τ_h，τ_h 网格 {0.5,0.6,0.7,0.8,0.9,0.95,0.98,0.99}。
- **基线**：`always_full`（总跑 10 圈，读 t=10；mean loops=10）；`always_K`（已知 K，跑 K 圈读 t=K；mean loops=5.5 —— 已知 K 时的公平算力基线）；oracle：`oracle_first_correct`（首次 argmax==y 即停，否则 10；上界）、`oracle_sustained`（最早 t 使 t..10 全对；否则 10；与 always_full 同准确率的最小圈数上界）。
- **阈值选择规则（每个 model seed、每个判据）**：在 B 上算 `bar = max(acc_full10_B, acc_alwaysK_B) − 0.005`；在网格中取满足 acc_B ≥ bar 的**最小 mean loops** 的阈值（并列取 acc 高者）；若无阈值满足，取 acc_B 最大者并记 `no_valid_threshold`。test 只评所选阈值（同时报告完整阈值–曲线作描述，不用于选点）。
- **主指标**：test acc、mean actual loops、halt cycle 分布；以及实测 wall-clock：对 2000 题整批用 **active-set 动态循环**（每圈只对未 halt 的样本跑 block）计时，CUDA events，warmup 5 + 20 次中位数；同函数测 `always_full`、`always_K`、各判据所选阈值。报告 ms 与相对 always_K/full10。
- **有效性判据（主）**：test 上至少一个判据在 val 选点下同时满足：(a) acc ≥ always_K − 0.005 且 ≥ always_full − 0.005；(b) mean loops ≤ 5.0（比 always_K 的 5.5 少 ≥0.5 圈）；(c) wall-clock ≤ 0.95 × always_K。满足 → “自适应 halt 有效（相对已知 K 基线省圈/省时且质量不降 >0.5pp）”；否则记未达判据（负/中性），并报完整曲线。
- **次读法**：与 always_full 比（acc≥full−0.005 且 loops<9 且 wall-clock≤0.9×full）也报告；standard 模型若是任何阈值下都不能保住 acc@K（或早停 ACC 崩），记为“原 #1b 标准训练不支持早停（负向对照）”。不夸大；toy / 单 GPU / 小 batch 计时偏差均在限制中说明。

### D4：K>10 外推 + k_emb OOD 对照（phase-lock 归因边界）

- **任务/配方**：同 chase_main（p=8 cycle (4,3,1)、d=160、4 heads、d_ff=256、top-1 MoE 4 experts、step_mode=none、3000 步、bs=128、lr 1.5e-3 cosine、warmup 100、lr_min 1e-4、aux_w=.02、data_seed=0）；**Kmax=12**（模型固定跑 12 圈）。train 行 K∈1..10（38k），main test K∈1..10（200/K，与 #1b 同 test 2000）；额外 `extrap` test：K=11、12 各 200 题（`build_data(Ks=(11,12), seed=101, n_rows=2000, n_test=400)` 的 test 段；新表，同分布生成规则）。
- **模型/配置**（各 3 seeds；全部保存 ckpt）：
  - `fixed3 / fixed6 / fixed9`：fixed-K 训练（loss 在 cycle trainK；Kmax=12；k_emb 为 learned，表大小 13，仅 trainK 行被训练）。用于 **k_emb OOD 对照**。
  - `random_learned`：random-K∈1..10 训练，k_emb learned，Kmax=12（K=11/12 的 k_emb 行未训练）。
  - `random_sin`：random-K∈1..10 训练，**正弦 K 编码**：k_feat(K)=[sin(K/10000^{2i/d}), cos(...)]_{i<d/2}（d=160；K=1..12 均定义），再过 `nn.Linear(d, d)`（std 0.02 初始化）得到加在 SEP 的 k_emb 向量（**K 编码在 11/12 非 OOD**）；其余同 random_learned。
  - 可选参考 `random_allk`：random-K∈1..12 训练（K=11/12 in-distribution 上界）。
- **评估**：
  - random 模型：对 t=1..12，取 test/extrap 中 K=t 的 200 题，注入 k_emb(t)（learned 或 sin），读 cycle t logits，算 acc/NLL。
  - fixed 模型：对 t=1..12，取 K=t 的 200 题，注入两种 K 输入：**(i) k_emb(t)**（标准；t≠trainK 为 OOD `k_emb` 行）；**(ii) k_emb(trainK)**（分布内 K 输入；loop 读圈仍为 t）。读 cycle t logits，算 acc。另记录 t=trainK 时与 Round 22 `loop_more` 结果的一致性（复现检查）。
- **读法**：
  - **K>10 外推**：`random_learned` / `random_sin` 在 K=11,12 的 mean acc；若 ≥.90 且 ≥ mean(K=6..10)−.03 → “可外推”；否则“未外推”。比较 learned vs sin：若 sin 明显更高（≥.90）而 learned 低 → 外推瓶颈是 `k_emb` OOD；若两者都低 → 额外圈/读圈的 OOD 是瓶颈（或需更多训练）。
  - **phase-lock 归因**：对 fixed3/6/9 比较 (i) 与 (ii) 的 acc-by-t 峰值位置与峰值：若 (ii)（K 输入分布内）峰值仍落在 trainK 且 acc(trainK) 与 (i) 接近 → 峰位不是 `k_emb` OOD 造出来的（支持 loop 读数锁相）；若 (ii) 峰值离开 trainK 或其它 t 大幅上升 → 早先 fixed-K 峰位主要由 OOD `k_emb` 驱动（修正先前解释）。
  - 描述性报告 K=11/12 在 fixed 模型下的两种条件；不夸大，toy/3 seeds。

### D5：路由敏感性（#2；2–3 seeds）

- **基线**：既有 `loop_routing_sum.json`（E=4、topk=2、aux_w=.02、3 seeds、1500 步；`loop_routing.py` 配方：p=11、n=6、Kmax=10、d=192、4 heads、d_ff=256、K∼U{6..10}、bs=128、lr 1.5e-3 cosine、warmup 100、wd=.01、kmin_mode=n、n_test=400、data_seed=0）。
- **新配置**（同配方、同 1500 步、seeds 0,1,2；重训并保存 ckpt；输出独立 `loop_routing_sens_*.json`）：
  1. `top1_e4`：E=4、topk=1、aux_w=.02；
  2. `e2_top1`：E=2、topk=1、aux_w=.02（2 experts、稀疏）；
  3. `e2_top2`：E=2、topk=2、aux_w=.02（2 experts 全选 = dense 2-expert 对照，无路由选择）；
  4. `e8_top2`：E=8、topk=2、aux_w=.02；
  5. `aux0_e4`：E=4、topk=2、aux_w=0；
  6. `aux10_e4`：E=4、topk=2、aux_w=.10。
- **指标**（train 590 为主，test 400 为 OOD 附录）：natural train acc by K（A_{5..10} 与逐 K）、forced_loop1 train acc by K、gap = A(natural) − A(forced_loop1)；routing：SEP adjacent Jaccard（1→2 及均值）、loop1→k Jaccard、expert usage（max/min、usage entropy）、route entropy；params；test acc。评测用既有 `loop_routing.evaluate`（natural 与 force_mode="loop1"）。
- **读法（描述性，无显著性检验）**：报告各配置 3 seeds 均值±sd 与逐 seed 方向。关注：(a) natural > forced_loop1 的方向是否在 top-1/top-2、E=2/4/8、aux 0/.02/.10 下保持（gap≥+.02 且 3/3 seeds 为正 → 方向稳健）；(b) top-1 vs top-2 的 gap/路由 Jaccard 差异；(c) E=2 dense（e2_top2）是否接近/差于 top-2；(d) aux=0 是否路由塌缩（usage max↑/entropy↓）及 gap 变化；(e) E=8 的 usage 是否更散、Jaccard 是否更低。若某配置方向反转/塌缩，如实报告边界；不把 toy 趋势外推为架构结论。
- 说明：仅测 natural 与 forced_loop1 两个推理条件（不做 freeze2/random 等全部干预；2-02 是敏感性，不是新机制）；top-1 时 forced_loop1 = 复用 loop-1 的单个专家。

### D6（可选）：D10 / vardepth 的 compile / 显存

- 仅在**确认无其它 GPU 进程 / lead 放行**的独占窗口做；复用 `loop_vs_depth_ext_bench.py` / `lvd_memory.py` 思路，对 D=10 模型（p=8, cycle 53, seq_len 18）与/或 vardepth 做 torch.compile 推理墙钟与峰值显存；如窗口不可得，如实记为未做。**不做训练/新模型质量结论**。

### 公共统计口径

- 3 seeds（0,1,2），均值 ± sd（ddof=1）；无显著性检验；逐 seed 方向计数。toy 边界。GPU：RTX 5080 16GB；小 toy 与 RL 共享 GPU（显存 < 12GB 规则）；train_seconds 仅附注。所有新结果落盘 JSON/log；数字可追溯（§9）。

---

## 1. D1 结果：#8 D10/p8 3 seeds × 3 variants（完成）

**一句话**：1800 步内三者 final 均 1.000（任务到顶）；**非饱和区（step 200–600）deep 一致领先**：step300 deep .851 vs loop_mid .737 / loop_all .746；step450 .989 vs .856 / .957；step600 .995 vs .959 / .989。loop_all 在 300–600 步追近 deep 快于 loop_mid，但两者在非饱和区都没有超过 deep。等 FLOPs **119.81M/seq**；参数 loop_mid 30.1%、loop_all 10.2%；训练峰值显存 loop_mid **−8.8%**、loop_all **−11.2%**（vs deep；与 D6 的 0% 不同）；无准确率/收敛速度上的 loop 优势。

### 1.1 设置与完成度

- 配方：p=8、cycle type (5,3)（order 15）、**D=10**、d=128、4 heads、d_ff=256、top-1 MoE 4 experts、learned step embedding、bs=128、lr 1.5e-3 cosine（warmup 100、lr_min 1e-4）、wd=.01、aux_w=.02、**1800 步**、data_seed=0、40k train / 2k test（固定 D=10，test 共 2000 题）、seeds 0,1,2；variants deep / loop_mid / loop_all。
- 脚本 `loop_vs_depth_hard.py --p 8 --D 10 --cycle_mode 53 --steps 1800 --eval_at 200,300,450,600,900,1200,1500,1800 --out loop_vs_depth_d10_runs.json --tag lvd_d10`；复用 Round 24 pilot 的 deep s0、loop_mid s0（同 tag/同输出文件续跑），新补 7 个 run → **9/9 完整**。输出：`loop_vs_depth_d10_runs.json`、`loop_vs_depth_d10_summary.json`、日志 `loop_vs_depth_d10_3seed.log`。
- 每 seed `train_seconds`（**共享 GPU，非受控，仅附注**）：deep 183.9 / 115.1 / 486.1s；loop_mid 205.1 / 170.0 / 145.3s；loop_all 181.6 / 245.1 / 138.0s。GPU 与 RL 并发，方差大；**不据此作墙钟结论**。

### 1.2 学习曲线（test acc；2k test；3 seeds 均值±sd）

| step | 200 | 300 | 450 | 600 | 900 | 1200 | 1500 | 1800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **deep**（10 独立 block） | **.621±.036** | **.851±.086** | **.989±.004** | **.995±.001** | .996±.002 | 1.000 | 1.000 | 1.000 |
| loop_mid（pre+mid×8+post） | .584±.030 | .737±.151 | .856±.162 | .959±.049 | .995±.004 | .999±.002 | 1.000 | 1.000 |
| loop_all（1 block×10） | .602±.020 | .746±.114 | .957±.028 | .989±.002 | **.999±.001** | 1.000 | .999±.001 | 1.000 |

- 来源：`loop_vs_depth_d10_summary.json → aggregate[variant].{acc_curve_mean,acc_curve_sd,steps}`（逐 run：`loop_vs_depth_d10_runs.json → [variant/seed].acc_curve`）。
- 读法：step 200–600 三个时点 deep 都最高；loop_all 的 300/450/600 = .746/.957/.989，明显高于 loop_mid 的 .737/.856/.959（loop_mid 早期方差也大，sd 最高 .162）→ 在本 D10 任务上 **loop_all 比 loop_mid 更接近 deep 的收敛速度**，但都没超过 deep。step 900 起三者都 ≥.995（loop_all 900 = .999 仅 +.003，属饱和区噪声）；final 均 1.000。
- 与 D6/D8 一致：等 FLOPs 下 **deep 仍是最快/不慢的**；D10 没有出现“loop 更快/更高”的反例。

### 1.3 final / params / FLOPs / 训练峰值显存 / 时间

| variant | params（vs deep） | FLOPs/seq | final acc | 训练峰值 CUDA 显存（vs deep） | train_seconds（3 seeds；共享 GPU） |
|---|---:|---:|---:|---:|---|
| deep | 3,309,616 (100%) | 119.81M | 1.0000±.0000 | 421.5 MB | 183.9 / 115.1 / 486.1（均值 261.7） |
| loop_mid | 997,268 (**30.1%**) | 119.81M | 1.0000±.0000 | 384.5 MB（**−8.8%**） | 205.1 / 170.0 / 145.3（173.5） |
| loop_all | 336,524 (**10.2%**) | 119.81M | 1.0000±.0000 | 374.2 MB（**−11.2%**） | 181.6 / 245.1 / 138.0（188.2） |

- 来源：`loop_vs_depth_d10_summary.json → aggregate[variant].{params,flops_per_seq,acc_final_mean,acc_final_sd,peak_cuda_mb_mean,train_seconds_mean}` 及 `loop_vs_depth_d10_runs.json → [*].{n_params,flops_per_seq,peak_cuda_mb,train_seconds}`。FLOPs 用 FlopCounterMode 对 32 序列 forward 实测；三者完全相等（119,810,048 FLOPs/seq）。
- 训练峰值显存 loop_mid/loop_all 比 deep 低 8.8%/11.2%（D=10 下出现小幅节省，方向与 D=8 类似；D=6 时无）；参数省 69.9%/89.8%。**但这只是静态参数/显存，仍无准确率或收敛速度优势**。
- 限制：toy、p=8、d=128、单卡、3 seeds；非饱和区只有 200–600 步；1800 步后饱和；train_seconds 受共享 GPU 干扰不作结论；未做 compile/计时（D6 另议）。

---

## 2. D3 结果：adaptive halt（random-K 模型；3 seeds；完成 6/6 runs）

**一句话**：原 #1b **standard** 模型**不能早停**（三种判据在校准集 B 上全部不达标，test acc 仅 .50–.69 vs always_K .857）；改用 **anytime 训练**（10 圈都监督同一目标）后，conf / stab / head 三种判据都能以 **3.95–4.98 圈** 保持 full10 的准确率（.950–.951 vs full10 .953；差 ≤0.33pp），并**远高于 always_K 的 .798**（+15pp；anytime 的 always_K 读 K=1–4 早圈时未算完）。按预注册主判据（acc≥always_K−.5pp 且 ≥full10−.5pp、loops≤5.0、wall≤.95×always_K）：**`verdict.effective=true`，但只有 `stab` 满足**（且逐 seed 只有 s0 三条全过）；**conf/head 的 acc 与 loops 都满足，只差 wall-clock**（0.995× / 1.009× always_K）。相对 **full10**（原 #1b 的“总跑 10 圈”），三判据都省 **28–37% wall-clock**（acc 差 ≤0.33pp）。→ 主要结论：**anytime + halt 相对“总跑 10 圈”确实省圈省时；但“省圈 ≠ 省时”**——conf/head 仍有 ~8–18% stragglers 跑到 t=10，active-set 推理的每圈固定开销使 wall 只与 always_K 持平；只有 stab 在部分 seed 把所有样本压到 ≤8 圈，才拿到 <0.95× always_K 的真实省时。

### 2.1 设置与执行（按预注册 §0 D3）

- 任务/架构：#1b chase（p=8、cycle (4,3,1)、d=160、4 heads、d_ff=256、top-1 MoE 4 experts、step_mode=none、3000 步、bs=128、lr 1.5e-3 cosine、warmup 100、lr_min 1e-4、aux_w=.02、data_seed=0、seeds 0,1,2）。main test 2000（K 随机分配，每 K 约 190–210 题；`always_K` 的 mean loops=5.52 而非 5.5 即因 K 计数不完全均匀）。
- `standard`：原 #1b 训练（loss 只在 cycle K）。**复现检查**：seed0/1/2 的 K@K 均值 = `.88843 / .85639 / .83091`，与 `loop_chase_summary.json → aggregate.rand.acc_per_seed` 的均值 `.88843 / .85639 / .83090` 逐 seed 一致（差 ≤6e-9）→ standard 完全复现 #1b random-K 基线。
- `anytime`：所有圈 t=1..10 都监督同一目标 `y=f^K(x0)`：loss = mean_{t=1..10} CE(logits_t, y) + aux_w·mean_t aux_t；K embedding 仍在 SEP；其余同配方（3000 步、3 seeds）。所有圈都有可用答案与置信度，halt 才有意义。
- 校准数据：halt-head 训练集 A = `build_data(seed=101, n_rows=3000, n_test=3000)` 的 test（3000 题，同分布新表）；阈值选择集 B = `build_data(seed=102, n_rows=1500, n_test=1500)` 的 test（1500 题）；主 test = `build_data(seed=0)` 的 2000 题。**阈值只在 B 上选；test 仅评一次**。
- 判据：`conf`（p_max≥τ；τ 网格见 §0）；`stab`（t≥2 且 cos(h_{t-1},h_t)≥ρ）；`head`（MLP [h_t(160), p_max, entropy, margin, cos_prev, t/10] → 预测“当前 argmax 正确”；训练集 A；阈值 τ_h）。基线：`full10`（10 圈读 t=10）、`always_K`（K 圈读 t=K；mean loops≈5.5）、`oracle_first_correct`、`oracle_sustained`。**阈值选择规则**：`bar = max(acc_full10_B, acc_alwaysK_B) − 0.005`，在网格中取 acc_B≥bar 的最小 mean loops；无阈值满足则取 acc_B 最大者并记 `valid=False`。
- **执行时间线**：D3 于 07:09 启动；`standard` s0/s1/s2 + `anytime` s0/s1 完成；`anytime s2` 在 07:51 被 lead 的短独占槽打断（~step2100，无 ckpt）；08:15 恢复（载入 5 个 ckpt 重算 + 补 anytime s2，train_s 306.8s），08:21 完成 **6/6**。文件：`loop_halt_runs.json`、`loop_halt_summary.json`、`loop_halt_tables.md`、`loop_halt.log`、`loop_halt_resume.log`、`loop_halt_ckpt/halt_ckpt_{standard,anytime}_s{0,1,2}.pt`。
- **计时**：发现旧 active-set 计时把 0-based `halt_idx` 与 1-based cycle 比较（off-by-one；使 conf/head 偏大）→ 已修 `inference_dynamic` 并改为 **round-robin interleaved**（每轮依次测 full10 / always_K / conf / stab / head；3 次 warmup + 20 轮中位数；CUDA events；同一函数/同一批 2000 题）；**旧 sequential 计时数字作废、不引用**。wall-clock 在共享 GPU 上测得（RL/latent 同跑），仅作同进程相对比较；逐轮 min/max 在 `runs[*].timing[*]`。

### 2.2 3 seeds 汇总（test 2000；mean±sd；threshold 为各 seed 在 B 上选出的值）

| condition | test acc | mean loops | median wall ms | vs always_K | vs full10 |
|---|---:|---:|---:|---:|---:|
| full10 | .9530±.0304 | 10.00 | 59.75±2.15 | 1.399 | 1.000 |
| always_K | .7980±.0097 | 5.52 | 42.71±2.26 | 1.000 | 0.715 |
| oracle_first_correct | .9838±.0089 | 2.12 | – | – | – |
| oracle_sustained | .9530±.0304 | 2.81 | – | – | – |
| **conf** | **.9513±.0301** | **4.19** | 42.52±2.60 | 0.995 | **0.712** |
| **stab** | **.9497±.0340** | **4.98** | **37.39±5.29** | **0.875** | **0.626** |
| **head** | **.9507±.0353** | **3.95** | 43.11±1.77 | 1.009 | **0.722** |

- 来源：`loop_halt_summary.json → aggregate.anytime.{test,timing}`；逐 seed：`loop_halt_runs.json`。阈值/valid：`anytime` 的 conf/stab/head 在 3 个 seed 的 B 上均 `valid=True`（阈值：conf .90/.90/.90；stab .95/.99/.95；head .95/.90/.90）。
- **standard 对照（负向）**：full10 .5798±.0641；always_K .8568±.0271；oracle_first .9215±.0324（3.29 圈）；oracle_sustained .5798（6.49 圈）；conf .5008±.0940（3.96 圈；39.34ms；0.898× always_K）；stab .6432±.0901（4.06 圈；40.50ms；0.921×）；head .6892±.0238（6.22 圈；45.91ms；1.050×）。三种判据在 B 上**全部 `valid=False`**（bar 约 .84–.89，早停 acc 达不到）→ **原 #1b 只监督 cycle K 的训练不支持早停**：早圈 logits 未被监督、过度自信/未校准。来源：`aggregate.standard`。
- **预注册主判据（anytime；3-seed 均值）**：`bar_test = max(always_K, full10) − .005 = .9480`。
  - conf：acc .9513 ✓（≥.9480、≥always_K .798）；loops 4.19 ✓（≤5）；wall 0.995× always_K ✗（>0.95）→ **未达**。
  - stab：acc .9497 ✓（≥.9480，+0.17pp）；loops 4.98 ✓（≤5.0，+0.02 圈余量）；wall 0.875× ✓ → **达**。
  - head：acc .9507 ✓；loops 3.95 ✓；wall 1.009× ✗ → **未达**。
  - → `loop_halt_summary.json → verdict.effective=true`，`effective_criteria=["stab"]`。
  - **逐 seed 稳健性（诚实标注）**：stab 仅 **s0** 同时满足三条（acc .959≥bar .957、loops 4.52≤5、wall .706×）；s1 的 acc .912 < .919−.005=.914 且 loops 5.30>5；s2 的 loops 5.13>5（acc .978=full10）。conf 的 3/3 seed acc/loops 满足、**全部只差 wall**（1.018/0.963/1.006×）；head 的 s0/s2 也只差 wall（1.011/1.054×；s1 acc .9115 还差 .0025）。→ **严格判据只在 `stab` 上过线，且主要靠 s0；conf/head 是“几乎满足（只差 wall-clock）”；不要把它写成稳健的早停收益。**
- **次判据（相对 full10，3-seed 均值）**：conf/stab/head 全部满足：acc ≥ full10−.005（差 −.17pp/−.33pp/−.23pp）、loops <9（4.19/4.98/3.95）、wall ≤.90× full10（0.712/0.626/0.722）→ 相对“原 #1b 总跑 10 圈”，三种判据都省 ~28–37% wall-clock。`verdict.secondary_vs_full10` 三项 `acc_ok/loops_ok/wall_ok` 全 true。

### 2.3 逐 seed 明细（anytime；thr → acc / loops / ms / vs always_K）

| seed | full10 | always_K | conf | stab | head |
|---:|---:|---:|---|---|---|
| 0 | .962 | .809 | .90 → .960 / 4.00 / 45.45 / 1.018 | .95 → .959 / 4.52 / 31.52 / **0.706** | .95 → .961 / 3.89 / 45.13 / 1.011 |
| 1 | .919 | .790 | .90 → .918 / 4.25 / 41.65 / 0.963 | .99 → .912 / 5.30 / 41.77 / 0.966 | .90 → .9115 / 3.91 / 41.79 / 0.966 |
| 2 | .978 | .794 | .90 → .9765 / 4.31 / 40.47 / 1.006 | .95 → .978 / 5.13 / 38.89 / 0.967 | .90 → .980 / 4.07 / 42.42 / 1.054 |

- always_K 的 acc 只有 .790–.809：anytime 的 acc at cycle K（按 K 分组读 K 圈）在 K=1..4 仅 .25–.71（3-seed 均值：K1 .247、K2 .515、K3 .654、K4 .649），K≥5 才 ≈1.0（K=9 .924）。halt 不按 K 硬停，而是按置信/正确概率停，因而在 K 小的样本上多跑几圈补足计算。
- halt_hist（s0 conf）：`[46,384,514,630,188,39,7,6,3,183]` → 多数在 t=2–4 停，183/2000（9.2%）到 t=10；s1 conf 366/2000（18.3%）到 t=10；head 类似（s0 170、s1 291、s2 96）。stab 的 stragglers 少（s0 无 t=10、s1 11 个 t=8、s2 3 个 t=8）→ 最大圈数 = 6/8/8，故 wall 能降到 0.70–0.97× always_K。完整 hist 在 `runs[*].test.criteria[*].halt_hist`。
- oracle 上界：`oracle_first_correct` .984（2.12 圈）、`oracle_sustained` .953（2.81 圈）→ 自适应 halt（~4 圈）离上界仍有 1.3–2.1 圈空间。

### 2.4 acc by cycle（test 2000，所有 K 合并；t=1..10）

| mode / seed | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| standard s0 | .373 | .483 | .445 | .477 | .537 | .577 | .607 | .592 | .549 | .512 |
| standard s1 | .372 | .512 | .509 | .609 | .703 | .728 | .712 | .684 | .665 | .640 |
| standard s2 | .368 | .578 | .546 | .572 | .654 | .663 | .683 | .658 | .618 | .587 |
| **anytime s0** | .384 | .642 | .812 | .922 | .960 | .961 | .961 | .964 | .963 | .962 |
| **anytime s1** | .377 | .638 | .874 | .903 | .910 | .913 | .913 | .914 | .916 | .919 |
| **anytime s2** | .351 | .592 | .701 | .924 | .980 | .979 | .978 | .978 | .977 | .978 |

（anytime 3-seed 均值：`.371 .624 .796 .916 .950 .951 .951 .952 .952 .953`；standard 3-seed 均值：`.371 .524 .500 .553 .631 .656 .667 .645 .611 .580`。来源：`loop_halt_runs.json → [mode,seed].test.acc_by_cycle_allK`；`loop_halt_summary.json → aggregate.[mode].train.acc_by_cycle_allK_mean`。）
- standard 的 acc-by-cycle 只 .37–.73（t=10 也仅 .51–.64）；anytime 从 t=5 起 ≈.91–.96 并保持平稳 → anytime 使“任意圈可答”成立，t≈4–5 已接近最终质量。
- `always_K` 低（.79–.81）的原因：anytime 的 acc at cycle K 在 K=1–4 只有 .25–.71（见 §2.3）；halt 按置信/正确概率停，弥补了 K 小时的算力不足。

### 2.5 结读与限制

- **正向**：anytime + halt 相对原 #1b “总跑 10 圈” 在 toy 上省 28–37% wall-clock，准确率只降 ≤0.33pp；相对“已知 K 只跑 K 圈”（always_K，.798）则高约 15pp（同时 loops 4.0–5.0 ≤ 5.5；wall 0.875–1.009×）。`stab` 是唯一同时过预注册三条件（3-seed 均值）的判据，但逐 seed 仅 s0 三条全过 → 结论应写“**初步/有条件**”；conf/head 只差 wall-clock。不能宣称稳健的普遍早停收益。
- **“省圈 ≠ 省时”**：active-set 推理在 B=2000、d=160、10 圈的 toy 上受每圈 Python/kernel 固定开销影响；conf/head 的 mean loops 少 24–28%，但因 8–18% 样本跑到 t=10，wall 与 always_K 持平。理论上换成“按 batch 最大圈数动态分组/编译/融合 kernel”可能改变 wall 数字；本轮未做（D6 另议）。**oracle 上界**（2.1–2.8 圈）说明若 halt 更准/更早（尤其把 stragglers 降下来）仍有空间。
- 限制：toy、3 seeds、单卡（与 RL 共享 GPU；wall 为同进程内 round-robin 相对比较，受共享负载波动影响；报中位数与逐轮 min/max）；`always_K` 依赖 K 输入（本任务是 K-embedding 任务），不是通用早停基线；`head` 在每个 seed 以固定种子重训、特征含 cos_prev；standard 的早停失败是“仅监督 cycle K”这一训练方式的性质，不代表所有 loop 模型的 halt 能力。不宣称真实 LLM 早停收益。

### 2.6 halt 曲线（anytime；test 2000；3 seeds 均值；网格描点，非选点用）

| 阈值 | conf acc / loops | stab acc / loops | head acc / loops |
|---:|---|---|---|
| .50 | .6868 / 1.74 | .7007 / 2.38 | .7267 / 2.07 |
| .60 | .7680 / 2.37 | – | .8185 / 2.68 |
| .70 | .8730 / 3.33 | .7403 / 2.74 | .8905 / 3.35 |
| .80 | .9320 / 3.84 | .8253 / 3.40 | .9345 / 3.67 |
| .90 | .9513 / 4.19 | .9343 / 4.25 | .9487 / 3.91 |
| .95 | .9528 / 4.45 | .9470 / 4.66 | .9517 / 4.05 |
| .98 | .9530 / 4.81 | .9487 / 5.19 | .9530 / 4.23 |
| .99 | .9530 / 5.14 | .9500 / 5.71 | .9532 / 4.40 |
| .995 | .9530 / 5.49 | .9497 / 6.47 | – |
| .999 | .9530 / 6.39 | .9528 / 9.06 | – |

- 来源：`loop_halt_runs.json → [anytime seed].test.criteria[crit].grid_{thresholds,acc,mean_loops}`（按阈值对齐后 3-seed 均值）；Q 为 conf/stab/head 的阈值网格。曲线读法：conf 在 .9 时已 .9513/4.19 圈（接近 full10 .9530）；head 在 .95 时 .9517/4.05 圈；stab 要到 .98+ 才 .949–.953（loops 5.2–9.1），说明“隐藏态余弦稳定”信号比置信/学习 head 弱；三者在高阈值端都收敛到 full10 的 .9530（更多圈→更接近 always full）。**以上为描述性，选点仍以 B 上规则为准**（§2.2 已报）。

---

---

## 3. D5 结果：路由敏感性（完成 18/18 runs）

**一句话**：在 1500 步、3 seeds、train 590 的 toy 路由任务上，**natural 路由全部 100% 正确（各 config natural A510=1.0000）**；**forced_loop1（冻结 loop-1 路由）的掉分方向在 5/7 配置稳健**（gap≥+.02 且 3/3 seeds 为正）：base（E=4/top2）**+.0523**、`top1_e4` **+.0525**（同幅；路由变化更大 Jaccard 1→2 .583 vs .748、usage 更均匀 .261 vs .510）、`e8_top2` **+.0791**（E↑ 损失↑）、`aux0_e4` **+.0436**（关 aux：路由更静态、usage 更不均衡、损失略小）、`aux10_e4` **+.0491±.0246**（方差大，≈base）；**`e2_top1` 仅 +.0121（3/3 正但 < +.02 门限 → 不稳健）**；**`e2_top2` = E=2/top2 = dense 2 专家恒等控制，gap 0.0000、usage_max 1.000（collapsed）**。→ **topk 本身不改变冻结损失**（E=4：top1 +.0525 ≈ top2 +.0523）；**E 少（2）时路由几乎不变、损失小，E 多（8）时损失大**；aux 权重 0→.02→.10 的方向不单调（aux0 略小、aux10 ≈base 且 3 seeds 方差大）。这些配置同时改变参数量/FLOPs，**不能纯归因于路由机制**；toy、3 seeds、无显著性检验。`verdict`：`robust_direction` = base/top1_e4/e8_top2/aux0_e4/aux10_e4: true，e2_top1/e2_top2: false；`collapsed=["e2_top2"]`；`all_new_robust=false`。**落盘**：`loop_routing_sens_runs.json`（18 runs）、`loop_routing_sens_summary.json`、`loop_routing_sens_tables.md`、`loop_routing_sens_ckpt/`（18 ckpt）、`loop_routing_sens*.log`。

### 3.1 全表（train 590 为主；A510 = 读圈 K=5..10 均值；3 seeds 均值±sd）

| config | E | topk | aux | natural A510 | forced A510 | gap（per seed） | Jaccard 1→2 | usage max | params |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| base_e4_top2（既有 3 seeds） | 4 | 2 | .02 | 1.0000 | .9477±.0078 | +.0523±.0078（+.0585/+.0548/+.0435） | .748 | .510 | 549,967 |
| **top1_e4** | 4 | 1 | .02 | 1.0000 | .9475±.0073 | **+.0525±.0073**（+.0525/+.0599/+.0452；3/3 正） | **.582** | .261 | 549,967 |
| **e2_top1** | 2 | 1 | .02 | 1.0000 | .9879±.0084 | **+.0121±.0084**（+.0045/+.0212/+.0107；3/3 正） | **.880** | .505 | 352,077 |
| **e2_top2**（dense 控制） | 2 | 2 | .02 | 1.0000 | 1.0000 | **0.0000**（0/0/0；0/3 正） | **1.000** | 1.000 | 352,077 |
| **e8_top2** | 8 | 2 | .02 | 1.0000 | .9209±.0054 | **+.0791±.0054**（+.0729/+.0819/+.0825；3/3 正） | **.613** | .262 | 945,747 |
| **aux0_e4**（无 aux） | 4 | 2 | 0 | 1.0000 | .9564±.0049 | **+.0436±.0049**（+.0415/+.0401/+.0492；3/3 正） | **.756** | **.626** | 549,967 |
| **aux10_e4** | 4 | 2 | .10 | 1.0000 | .9509±.0246 | **+.0491±.0246**（+.0520/+.0232/+.0720；3/3 正） | **.740** | .517 | 549,967 |

- 来源：`loop_routing_sens_summary.json → aggregate` / `verdict`；逐 seed 在 `loop_routing_sens_runs.json → [config,seed].train.summary.*`；base 由 `loop_routing_sum.json`。**所有 config 的 natural A510 均为 1.0000**（自然路由下 100% 正确），差异只在 **forced_loop1 的掉分**。test（400 OOD）：全部 config 的 natural/forced A510 ≈ **.12–.15**（chance .091），与 #2 既有结论一致 → **无 OOD 迁移结论**。
- natural 逐 K（K=1..10，3 seeds 均值）：base `.175 .606 .941 .999 1 1 1 1 1 1`；top1_e4 `.172 .523 .884 .997 1 1 1 1 1 1`；e2_top1 `.171 .536 .906 .997 1 1 1 1 1 1`；e2_top2 `.189 .560 .913 .999 1 1 1 1 1 1`；e8_top2 `.212 .710 .974 1 1 1 1 1 1 1`；aux0_e4 `.178 .599 .943 1 1 1 1 1 1 1`；aux10_e4 `.186 .631 .952 .999 1 1 1 1 1 1`。
- forced 逐 K（3 seeds 均值）：top1_e4 `.172 .502 .809 .931 .954 .957 .953 .948 .942 .932`；e2_top1 `.171 .536 .880 .979 .988 .990 .990 .989 .986 .984`；e2_top2 = natural；e8_top2 `.212 .664 .877 .917 .928 .931 .925 .922 .914 .907`；aux0_e4 `.178 .585 .901 .959 .960 .962 .958 .956 .952 .950`；aux10_e4 `.186 .603 .892 .954 .959 .956 .954 .951 .946 .940`。

### 3.2 读法（按预注册 (a)–(e)）

- **(a) 方向是否保持**：`gap≥+.02 且 3/3 seeds 正` 的配置：base、top1_e4、e8_top2、aux0_e4、aux10_e4 → **5/7**；`e2_top1` 3/3 正但均值 +.0121 未过门限（2 seeds 显著/1 seed 不显著：p .25/.00098/.125）；`e2_top2` gap 0（恒等控制，`collapsed`：usage_max 1.000 = 两专家全用）。→ **“forced loop1 掉 ~5pp”不是所有配置都成立**；它在 E=4/E=8、top-1/top-2、aux 0/.02/.10 下成立，但在 E=2 稀疏与 E=2 dense 下大幅变小/消失。
- **(b) top-1 vs top-2（E=4）**：gap **+.0525 vs +.0523**（几乎相同）；Jaccard 1→2 **.582 vs .748**（top-1 路由变化更大）；usage_max **.261 vs .510**（top-1 更均匀）。→ top-1 下路由更频繁变化，但冻结代价不更大；**topk 本身不改变冻结损失**（且 §5：topk 不改变 FLOPs/params）。
- **(c) e2_top2（dense 2 专家）**：gap 0、Jaccard 1.000、usage_max 1.000；natural 逐 K 与 base 接近（K2 .560 vs .606，K3 .913 vs .941）→ 2 专家全选时无路由选择，冻结自然无影响；作为恒等控制，不构成机制证据。
- **(d) aux=0**：usage_max **.626**（vs base .510）→ usage 更集中（部分塌缩但不极端；usage entropy 见 JSON）；Jaccard 1→2 .756（略高于 base → 更静态）；gap **+.0436**（略小于 base +.0523）；aux=.10：usage_max .517、Jaccard .740、gap +.0491±.0246（3 seeds 方差大：+.0520/+.0232/+.0720）→ **aux 权重 0→.10 无单调趋势**；去掉 load-balance 项使路由更静态且冻结损失略降，但幅度小于 E 变化。
- **(e) E=8**：usage_max .262（≈2/8，均匀）、Jaccard 1→2 **.613**（比 base .748 低，但高于 top1_e4 .582）、gap **+.0791**（E=2/top1 +.012 → E=4 +.052 → E=8 +.079）；natural K2/K3 已达 .710/.974（比 base .606/.941 更快到 1.0）；forced 损失在 K≥3 即出现（.877 vs natural .974）。→ E↑ 时冻结损失↑（但 E 同时改变 params 549,967→945,747、FLOPs 54.19M→93.58M）。
- **粗粒度趋势**：gap 与 Jaccard 1→2 呈负相关（路由变化越大→冻结损失越大：base .748/+.052，top1 .582/+.052 例外、e8 .613/+.079、e2_top1 .880/+.012、e2_top2 1.0/0）；即“路由变化量”与“冻结代价”方向一致但**非严格单调**（top1_e4 是明显反例）→ 不能只看 Jaccard 预测冻结代价。
- 限制：toy（p=11、n=6 单值、Kmax=10、train 590）、1500 步、3 seeds、1 个 MoE 层、无显著性检验；2–3 seeds 里 aux10 方差大；只测 natural/forced_loop1 两条件；不把 toy 趋势外推为架构结论。

---

## 3b. D4 结果：K>10 外推 + k_emb OOD 对照（完成 18/18；3 seeds）

**一句话**：**K=11,12 外推失败**——random_learned / random_sin 在 K=11,12 的 mean acc 仅 **.3355±.0876** / **.1850±.0133**（各自 K=6..10 平台 .9912 / .9944；预注册门槛 .90）→ 两者 `extrap_ok=False`。**去掉 learned `k_emb` 的 OOD 行（正弦连续 K 编码）并没有救回外推（反而更低）**→ 瓶颈不是（仅）`k_emb` 表 OOD，而是**未见读圈 t=11,12 本身**（或训练覆盖不足）；同架构随机-K 训练**包含 K=1..12** 的 `random_allk` 在 t=11,12 达 **1.000**（3/3 seeds）→ t=11/12 **可学**，失败是训练覆盖边界、不是架构不能。**phase-lock 归因**：fixed3/6/9 峰值精确落在 t=trainK（3/3 seeds），把 K 输入换成分布内 `k_emb(trainK)` 后峰值位置与峰值**不变**（.633/.590/.892；`peak_moves_under_kembctrl=False` ×3），其它 t 仅小幅、方向混合的变化（最多 +.046）→ **固定 K 峰位不是 `k_emb` OOD 造出来的**，支持读数锁相（绑定被训练的读圈位置）。**复现**：fixed3/6/9 @trainK 与 random_learned K=1..10 对 Round-22 逐 seed **max|Δ|=0.0**（精确复现）。

### 3b.1 设置与完成度

- **任务/配方（同 §0 D4 预注册）**：#1b pointer-chasing（p=8、cycle (4,3,1)、d=160、4 heads、d_ff=256、top-1 MoE 4 experts、step_mode=none、3000 步、bs=128、lr 1.5e-3 cosine、warmup 100、lr_min 1e-4、wd=.01、aux_w=.02、data_seed=0、40k 行→38k train + 2k test）；**Kmax=12**（固定跑 12 圈）。train K∈1..10（38k）；main test K∈1..10（2000 行，各 K 183–223 行）；**额外外推 test**：`build_data(Ks=(11,12), seed=101, n_rows=2000, n_test=400)` 的 test 段 → K=11 有 190 行、K=12 有 210 行（新表，同生成规则）。
- **6 配置 × 3 seeds = 18/18 runs**（全部 ckpt 在 `loop_extrap_ckpt/`，18 个）：`fixed3/6/9`（fixed-K 训练：仅用 K=trainK 的行、n_train≈3.8k、loss 只 supervised 该 K 的读圈；learned `k_emb` 表 13 行，仅 trainK 行被训练；用于 k_emb OOD 对照）；`random_learned`（random K∈1..10，38,000 行，learned k_emb，K=11/12 行未训练）；`random_sin`（random K∈1..10，38,000 行，正弦 K 特征经 `Linear(160,160)` 注入 SEP，K=11/12 非 OOD）；`random_allk`（random K∈1..12，含 K=11/12 训练行、n_train=45,600；分布内上界参考）。
- **完成度**：18/18（`loop_extrap_runs.json` 合并、`loop_extrap_summary.json`、`loop_extrap_tables.md`、`loop_extrap.log`；最终 `--eval_only` 重评，均 `device=cuda`）。参数：fixed3/6/9、random_learned、random_allk 均 441,196；random_sin 464,876（+25,760，`k_proj`）。
- **注意（偏差）**：`random_allk` 除在 K=11/12 上训练外，还多了 7,600 条 K=11/12 训练行（`extra_train_n=7600`；train 共 45,600 行 vs 其余 38,000）→ 是“覆盖 K=11/12 的分布内上界”，**不是等数据量对照**；`random_sin` 同时改变了参数/初始化（`k_proj`，多 25,760 参数），learned vs sin 的差不是 k_emb OOD 的纯单因子效应。

### 3b.2 全表：acc by readout cycle t（3 seeds 均值；`loop_extrap_tables.md` 同表）

| model | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed3 (std) | 0.137 | 0.244 | 0.633 | 0.293 | 0.259 | 0.197 | 0.282 | 0.267 | 0.202 | 0.135 | 0.233 | 0.192 |
| fixed3 (kemb=trainK) | 0.148 | 0.262 | 0.633 | 0.293 | 0.291 | 0.221 | 0.328 | 0.286 | 0.217 | 0.138 | 0.256 | 0.203 |
| fixed6 (std) | 0.124 | 0.168 | 0.515 | 0.454 | 0.171 | 0.590 | 0.130 | 0.381 | 0.384 | 0.343 | 0.189 | 0.435 |
| fixed6 (kemb=trainK) | 0.121 | 0.177 | 0.522 | 0.443 | 0.164 | 0.590 | 0.139 | 0.365 | 0.399 | 0.360 | 0.195 | 0.440 |
| fixed9 (std) | 0.139 | 0.153 | 0.451 | 0.354 | 0.592 | 0.428 | 0.185 | 0.204 | 0.892 | 0.186 | 0.137 | 0.476 |
| fixed9 (kemb=trainK) | 0.129 | 0.153 | 0.503 | 0.326 | 0.570 | 0.441 | 0.167 | 0.205 | 0.892 | 0.180 | 0.137 | 0.489 |
| random_learned (std) | 0.343 | 0.586 | 0.790 | 0.918 | 0.993 | 1.000 | 1.000 | 0.996 | 0.961 | 0.998 | 0.312 | 0.359 |
| random_sin (std) | 0.359 | 0.627 | 0.728 | 0.773 | 0.949 | 0.999 | 1.000 | 1.000 | 0.976 | 0.997 | 0.186 | 0.184 |
| random_allk (std) | 0.276 | 0.517 | 0.603 | 0.841 | 0.995 | 0.970 | 1.000 | 0.979 | 0.981 | 0.997 | 1.000 | 1.000 |

读法：random 模型在已训练读圈 t≤10 都到 ~1.0 平台（learned t=6..10 均值 .9912、sin .9944、allk .9855；learned 的 t=9 有 .961 小凹、sin 的 t=5 .949）；**到 t=11,12 时 learned/sin 骤降、allk 保持 1.000**。fixed 模型 std 与 kembctrl 两行几乎重合（细读见 3b.4）。

### 3b.3 K>10 外推（预注册判据：mean K=11,12 ≥.90 且 ≥ mean(K=6..10)−.03）

| model | params | mean K=6..10 | mean K=11,12 | 逐 seed (K=11,12) | t=11 / t=12 | 预注册判读 |
|---|---:|---:|---:|---|---|---|
| random_learned | 441,196 | .9912±.0152 | **.3355±.0876** | .2353 / .3731 / .3981 | .312 / .359 | **未外推**（`extrap_ok=False`；差 −.656，仅为平台 33.8%） |
| random_sin | 464,876 | .9944±.0072 | **.1850±.0133** | .1697 / .1929 / .1926 | .186 / .184 | **未外推**（`extrap_ok=False`；差 −.809，近 chance .125） |
| random_allk（参考：训练含 K=11/12） | 441,196 | .9855±.0129 | **1.0000±.0000** | 1.0000 / 1.0000 / 1.0000 | 1.000 / 1.000 | 外推成立（`extrap_ok=True`；分布内上界） |

（mean 为 3 seeds；mean K=11,12 的 sd 为逐 seed 均值的 sd；learned 逐 seed t=11 [.2421/.2842/.4105]、t=12 [.2286/.4619/.3857]；sin 逐 seed t=11 [.1632/.2000/.1947]、t=12 [.1762/.1857/.1905]。）

- **按预注册读法**：learned 与 sin 都低（均 < .90 且 < mean6_10−.03）→ **“额外圈/读圈的 OOD 是瓶颈（或需更多训练）”**；不是“仅 k_emb 表 OOD”。
- **learned vs sin**：sin 的 K 编码在 K=11/12 非 OOD（连续函数，无需训练行），但 mean11_12 **.1850 反而低于 learned .3355**（差 −.1505，3/3 seeds 均更低）→ **消除 learned `k_emb` 的 OOD 行并不能恢复外推**；learned 的 .3355 也可能是 OOD `k_emb` 行带来的一点粗泛化（仍远低于平台，无实用外推）。两者都说明 **未见读圈 t=11,12（读出头/状态在该 t 从未被监督）是主瓶颈**。
- **上界参照**：`random_allk` 在 t=11,12 精确 1.000（3/3 seeds）→ 该架构/训练配方**能**学会 t=11/12；但它是覆盖 K=11/12 的重新训练（且多 7,600 行数据），**不是同预算外推**。→ 结论边界：“**无 K=11/12 覆盖时外推失败；覆盖后可学**”，不能反过来说“loop 模型天然能外推 K>训练上限”。
- **注意**：random_learned 是 random-K 模型（K∈1..10 均匀），它在 t=11/12 的输入是 OOD 的 learned `k_emb(11/12)` 行 + 未训练读圈；两个因素在该模型里不可分。random_sin 去掉前者后仍失败（且更差）→ 后者（读圈覆盖）足以致命。

### 3b.4 fixed-K 的 k_emb OOD 对照（phase-lock 归因）

| model | 条件 | 峰值 t | 峰值 acc（均值±sd；逐 seed） | best_t per seed | t=1..12 均值 |
|---|---|---:|---|---|---:|
| fixed3 | std | **t=3** | **.6332±.0170**（.6138/.6455/.6402） | [3,3,3] | .2562 |
| fixed3 | kemb=trainK(3) | **t=3** | **.6332±.0170**（同 std；t=trainK 处定义相同） | [3,3,3] | .2732 |
| fixed6 | std | **t=6** | **.5904±.0417**（.6368/.5561/.5785） | [6,6,6] | .3238 |
| fixed6 | kemb=trainK(6) | **t=6** | **.5904±.0417** | [6,6,6] | .3262 |
| fixed9 | std | **t=9** | **.8923±.1652**（1.0000/.7020/.9747） | [9,9,9] | .3498 |
| fixed9 | kemb=trainK(9) | **t=9** | **.8923±.1652** | [9,9,9] | .3494 |

- **峰值不移动**：3 个 fixed 模型在 (ii) `k_emb(trainK)`（分布内 K 输入）下 `peak_t_kembctrl_mean == trainK`、`peak_moves_under_kembctrl=False`；峰值 acc 与 (i) 完全相同（t=trainK 时 `k_emb(t)=k_emb(trainK)`，定义上一致）。
- **非峰 t 的变化小且方向混合**：kembctrl−std 逐 t 差：fixed3 `[+.011,+.018,0,0,+.033,+.024,+.046,+.019,+.015,+.003,+.023,+.011]`（最大 +.046 @t=7；非峰最高 std .293 @t=4 → kctrl .328 @t=7，仍不到峰值 .633 的一半）；fixed6 `[−.003,+.008,+.007,−.011,−.007,0,+.008,−.016,+.015,+.017,+.005,+.005]`（最大 +.017 @t=10、−.016 @t=8；非峰最高 std .515 @t=3 → kctrl .522）；fixed9 `[−.010,0,+.051,−.028,−.022,+.014,−.018,+.002,0,−.006,0,+.013]`（最大 +.051 @t=3、−.028 @t=4；非峰最高 std .592 @t=5 → kctrl .570）。
- **判读（按预注册）**：换用分布内 `k_emb(trainK)` 后峰值仍落 trainK 且 acc(trainK) 不变、其它 t 无大幅上升 → **fixed-K 的 phase-lock 峰位不是 `k_emb` OOD 造出来的**；峰位锁定在被训练的读圈位置 t=trainK。
- **归因 caveat（如实）**：fixed-K 训练时 loss 只取 `logits[trainK−1]`（仅 trainK 读圈被监督），其余 t 的读出头/状态从未训练——所以该对照证明的是“峰位随被监督的读圈位置锁定、ID k_emb 输入不能解锁其它读圈”，**不等于**“loop 动态本身被证明学成了 K 的相位映射”；off-peak t 仍普遍低且 seed 方差大（如 fixed9 峰值逐 seed 1.0/.702/.975；fixed9 t=5 .592 也偏高）。
- **fixed 模型在 K=11/12 的描述性数值**（不解读为趋势）：std t=11/t=12：fixed3 .233±.136 / .192±.115；fixed6 .189±.009 / .435±.036；fixed9 .137±.000 / .476±.021；kembctrl 对应 .256/.203、.195/.440、.137/.489。均为 desk-check，不进判据。

### 3b.5 复现（reproduction）与偏差/限制

- **精确保复现**（`loop_extrap_summary.json → reproduction_at_trainK`）：fixed3/6/9 在 t=trainK：old==new 逐 seed `[0.6137565970420837, 0.6455026268959045, 0.6402116417884827]` / `[0.6367713212966919, 0.5560538172721863, 0.5784753561019897]` / `[1.0, 0.7020202279090881, 0.9747474789619446]`，**max|Δ|=0.0**（`match_1e-6=True`）；random_learned K=1..10 逐 seed 30 个值 old==new，**max|Δ|=0.0**。→ 把 Kmax 从 10 扩到 12（父类 Kmax=10 初始化→追加行 11/12；`aux` 取 loop-10；batch generator 同 `seed*1000+19`）**没有扰动已见 K 的行为**。
- **偏差/来源**：D4 训练/评测由 loop-runner 完成；12:26 落盘 18/18 后 loop-runner 因 runtime 失败中断，**本节、`loop_extrap_verify.py` 与 `loop_more2_verify` 的 D4 核验由 fork-runner 据落盘 JSON/日志补写**（未重训、未改 `loop_extrap.py`/结果 JSON；`loop_extrap_summary.json` 为原样）。
- **deviation**：`loop_extrap.log` 的最终 18 行是 `--eval_only` 重评（ckpt 已存在）；训练分多段（共享 GPU 被 pause/kill 后从 ckpt 续训/重训），`train_seconds`（fixed3 481–637s、fixed6 311–464s、fixed9 208–268s、random_learned 465–622s、random_sin 308–388s、random_allk 211–212s）受共享负载影响，**仅附注，不作效率结论**。
- **限制**：toy（p=8、d=160、单 MoE 层、Kmax=12、3000 步、3 seeds）；K=11/12 仅 190/210 行新表（`data_seed` 外的 `seed=101` 数据）；random_learned vs sin 非纯单因子（+25,760 参数）；`random_allk` 数据更多（+7,600 行）且覆盖 K=11/12；`fixed` 的 off-peak 读圈本就未被监督；无显著性检验；不宣称真实 LLM/架构结论。

---

## 4. D2 结果：p=12/D8 再试（**可学；6000 步 3 seeds × 3 variants 等 FLOPs 完成 9/9**）

**一句话**：p=12、single 12-cycle、D=8 是**慢学习区但可学**。3000 步 d=128 deep s0 只到 .238（未达 .80 门槛）——但那是 **3000 步的 cosine 日程**；把日程拉到 **6000 步**后 deep s0 达 **.8210**（≥.80 预注册可学门槛；loss 2.39→0.08；曲线 3000 .507 → 3600 .630 → 4200 .733 → 4800 .763 → 5400 .807 → 6000 .821）。按预注册在最小可学设置（p=12/D8/single/d=128/6000 步）完成 **3 seeds × {deep, loop_mid, loop_all}（9/9 runs，FLOPs 全部 139.30M/seq 相等）**：**deep .8582±.0370**（逐 seed .8210/.8950/.8585；始终未达 .95）< **loop_mid .9980±.0010**（.9980/.9990/.9970）< **loop_all 1.0000±.0000**（3/3 = 1.0000）；参数 2.65M / 999k（37.7%）/ 338k（12.8%），训练峰值显存 462.4 / 435.9 / 426.0MB（−5.7% / −7.9%）。→ **在这道困难任务、固定 6000 步预算下，等 FLOPs 时循环（尤其 loop_all）明显优于同深度 full deep**：更快（loop_all 1800 步均值已 .962、loop_mid 2400 步 .870，deep 4800 步才 .804）、final 更高、参数/显存更少。**边界**：固定 6000 步、此 p=12/D8 任务、3 seeds；D10/p8（D1）全饱和后无差别、旧 D6/D8 等 FLOPs 结果 deep 不差；不能外推为“loop 架构普遍更优”。**post-hoc exploratory（deep 12000 步 3 seeds：deep 是否只是更慢）见 §4.4**。

### 4.1 pilots（deep only；可学性判定）

| 设置 | steps | d | params | FLOPs/seq | acc 曲线 | final acc | train_s（共享 GPU，仅附注） |
|---|---:|---:|---:|---:|---|---:|---:|
| Round-24 pilot deep | 800 | 128 | 2,650,668 | 139.30M | 300:.096 / 600:.102 / 800:.115 | .115 | 22.7 |
| Round-24 pilot loop_mid / loop_all | 800 | 128 | 999,064 / 338,320 | 139.30M | final .1435 / .1030 | – | 24.3 / 22.7 |
| **本轮 deep d=128** | 3000 | 128 | 2,650,668 | 139.30M | 300:.097 / 600:.107 / 900:.113 / 1200:.120 / 1800:.164 / 2400:.208 / 3000:**.238** | **.238** | 438.5 |
| **本轮 deep d=192** | 3000 | 192 | 4,365,100 | 229.40M | 300:.089 / 600:.091 / 900:.104 / 1200:.116 / 1800:.125 / 2400:.122 / 3000:**.133** | **.133** | 149.8 |
| **本轮 deep d=128 · 6000 步日程（s0，可学性 pilot）** | **6000** | 128 | 2,650,668 | 139.30M | 300:.084 / 600:.096 / 900:.114 / 1200:.118 / 1800:.203 / 2400:.342 / 3000:**.507** / 3600:.630 / 4200:.733 / 4800:.763 / 5400:.807 / 6000:**.821** | **.8210** | 183.8 |

- 来源：`loop_vs_depth_p12_pilot_runs.json/_summary.json`（3000 步 d=128）、`loop_vs_depth_p12_d192_runs.json/_summary.json`（3000 步 d=192）、`loop_vs_depth_p12_6000_runs.json/_summary.json`（6000 步，deep s0 即 §4.2 的 deep s0；首轮 12:27 被中断的日志存为 `loop_vs_depth_p12_6000_interrupted.log`，无 ckpt/无结果）；旧 pilot 见 `loop_vs_depth_hard_pilot_*` / `loop_vs_depth_more.md` §4。train_s 受共享 GPU 负载影响，**不可横向比较**（3000 步 pilot 跑时 RL 负载重；6000 步 s0 在此轮轻载下跑）。
- 训练 loss（近 50 步均值）：3000 步 d=128：2.39（600）→ 2.21（1200）→ 1.90（1800）→ 1.53（2400）→ 1.30（3000）；d=192：2.44 → 2.35 → 2.25 → 2.10 → 1.93；6000 步 d=128：2.39（600）→ 2.25（1200）→ 2.00（1800）→ 1.45（2400）→ 0.98（3000）→ 0.63（3600）→ 0.38（4200）→ 0.21（4800）→ 0.12（5400）→ 0.08（6000）。→ 6000 步日程下 loss 持续下降、acc 在 1800 步后加速（.203→.342→.507→.630→.733→.763→.807→.821），**超过 .80 门槛**。
- **6000 与 3000 pilot 不是同一轨迹的前后半**：两者在 300–1200 步曲线接近（.084/.096/.114/.118 vs .097/.107/.113/.120），但 3000 步日程的 cosine 到 3000 已衰减到 lr_min（1e-4）→ 停在 .238；6000 步日程在 step 3000 时 LR 仍约 0.76e-3（cosine 后半才衰减）→ 同期 acc 已 .507，之后继续到 .821。**3000 步 pilot 的“未收敛”只说明 3000 步日程不够；6000 步日程下可学**。因此 4.1 之前“3000 步未学会”的表述按此修正，不据此宣称不可学。
- d=192/3000 步 .133 反而低于 d=128 .238 → 在 3000 步日程下单纯加大 d 未帮助（未做更长 d=192）；本轮不再走更大 d，因最小设置（d=128/6000 步）已可学。
- **Curriculum 未做**：`loop_vs_depth_p12_curriculum.py` 由 loop-runner 写好但未运行（无结果文件）；预注册把它列为“若仍 ~chance 再试”的可选路径，而 d=128/6000 步已达 .821≥.80，故直接按预注册转 3-seed 等 FLOPs 对照；不报 curriculum 数字。
- 读法：p=12 单 12-cycle 的 f^8（等价 f^{-4}；无短循环捷径）比 p=8 (5,3) 的 D=8 难得多，需要更长优化日程；**可学但慢**。

### 4.2 6000 步 3 seeds × 3 variants（等 FLOPs 完整对照，主结果）

- **设置**（与预注册一致）：`loop_vs_depth_hard.py --variants deep,loop_mid,loop_all --seeds 0,1,2 --steps 6000 --p 12 --D 8 --cycle_mode single --d 128 --bs 128 --lr 1.5e-3 --lr_min 1e-4 --warmup 100 --n_rows 40000 --n_test 2000 --data_seed 0 --eval_at 300,600,900,1200,1800,2400,3000,3600,4200,4800,5400,6000 --tag p12_6000`；deep s0 复用 4.1 的 pilot run；其余 8 runs 于 12:36–12:54 训完（1–2 个 toy 进程并行、lead 批准；每个 ~0.5GB）；9/9 runs 落盘 `loop_vs_depth_p12_6000_runs.json`、`loop_vs_depth_p12_6000_summary.json`（由 `loop_vs_depth_hard.py` 对合并后 runs 聚合，3 variants × 3 seeds）。

| variant | params（占 deep） | FLOPs/seq | 训练峰值 CUDA MB（均值） | final test acc（mean±sd） | 逐 seed final | train_s 均值（共享 GPU，仅附注） |
|---|---:|---:|---:|---:|---|---:|
| deep | 2,650,668（100%） | 139.30M | 462.4 | **.8582±.0370** | .8210 / .8950 / .8585 | 203.7（183.8/199.2/228.0） |
| loop_mid | 999,064（37.7%） | 139.30M | 435.9（−5.7%） | **.9980±.0010** | .9980 / .9990 / .9970 | 212.1（257.6/214.9/163.7） |
| loop_all | 338,320（12.8%） | 139.30M | 426.0（−7.9%） | **1.0000±.0000** | 1.0000 / 1.0000 / 1.0000 | 262.0（238.8/275.6/271.6） |

**acc 曲线（mean over 3 seeds）**：

| variant | 300 | 600 | 900 | 1200 | 1800 | 2400 | 3000 | 3600 | 4200 | 4800 | 5400 | 6000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deep | .089 | .099 | .110 | .122 | .163 | .282 | .464 | .626 | .748 | .804 | .843 | .858 |
| loop_mid | .087 | .107 | .172 | .298 | .580 | .870 | .949 | .975 | .990 | .996 | .996 | .998 |
| loop_all | .090 | .091 | .113 | .199 | .962 | .993 | .996 | .998 | 1.000 | 1.000 | 1.000 | 1.000 |

（sd：deep 在 3000 .037、4800 .045、6000 .037；loop_mid 在 1800 .097、2400 .032、3000 .018、6000 .001；loop_all 在 1800 .035、2400 .010、3000 .003、6000 .000；完整逐 seed/逐点见 runs JSON。曲线与 final 见 `loop_extrap_verify.py` 核验。）

- **判读（等 FLOPs 下 deep vs loop）**：在同为 139.30M FLOPs/seq、同为 6000 步（→ 相同训练 FLOPs 预算）下，**loop_mid 与 loop_all 显著优于 deep**：final 分别高 **+13.98pp / +14.18pp**，且逐 seed 全部高于 deep 任一 seed（loop_mid 最低 .9970 > deep 最高 .8950；3/3 vs 3/3 分离）。deep 到 6000 步仍 **.858**、未达 .95，也未饱和到 1.0。
- **学习速度**：loop_all 在 1800 步均值已 **.962**、2400 步 .993、4200 步 1.000；loop_mid 2400 步 .870、3000 步 .949、4200 步 .990；deep 到 4800 步才 .804、6000 步 .858。以“达到均值 ≥.80”的步数：**deep 4800、loop_mid 2400、loop_all 1800**（loop_all 仅 deep 的 37.5% 步数；等效训练 FLOPs 也 ~37.5%）。≥.90/.95：deep 未达；loop_mid 3000 / 3600；loop_all 1800 / 1800（按均值首次达到）。
- **早期阶段（≤1200 步）**：三者都还在 .08–.30 的低位（deep .089→.122、loop_mid .087→.298、loop_all .090→.199）；loop_mid 在 900–1200 步已开始领先（.172/.298 vs deep .110/.122），loop_all 在 1800 步跃升（.962）。**没有“deep 早期领先、loop 后追”的阶段**（对比 D1 D10/p8 非饱和区 deep 领先）；deep 在本任务 6000 步内从未达到饱和区。
- **参数/显存**：等 FLOPs 下 loop_mid 用 37.7% 参数、loop_all 用 12.8% 参数；训练峰值显存 435.9 / 426.0MB（比 deep −5.7% / −7.9%）。→ 与 D1 的“等 FLOPs 省参数省显存但无质量优势”不同：**本任务上循环变体在等 FLOPs 下同时省参数/显存且质量明显更高**。
- **train_s 仅附注**：共享 GPU、1–2 进程并行、负载波动大（同 variant 逐 seed 164–276s）；循环变体均值墙钟略高（+4% / +29%），可能来自顺序循环开销/并发；**不作墙钟效率结论**（FLOPs/步相等由 FlopCounterMode 实测）。
- **重要边界**：固定 **6000 步预算**、p=12/D8/single 12-cycle/d=128 这一困难任务、3 seeds、单配方、无显著性检验；D10/p8（D1）1800 步已全饱和（三者 1.0）无法区分；旧 D6/D8 等 FLOPs 结果 deep 不差/更好。→ **不能外推为“loop 架构普遍更优”**；准确表述：**在需要更多优化步数的困难任务上，循环共享参数变体的优化/样本效率明显更高**（是否仅“收敛更快”、deep 更长训练能否追平 → 见 §4.4 post-hoc exploratory）。

### 4.3 D2 完成度、执行偏差与限制

- **完成度**：pilot 3 个（800 步 Round-24 旧、3000 步 d=128、3000 步 d=192）+ 新 6000 步 d=128 pilot（deep s0）；预注册 3 seeds × 3 variants × 6000 步 = **9/9 runs**（deep s0 复用 pilot；余 8 runs 12:36–12:54 完成）。**无缺失**。
- **执行偏差**：(i) loop-runner 在 12:26 完成 D4 后 runtime 失败；D2 6000 步 s0 于 12:27 起过、仅到 step 600 后中断（无 ckpt、无结果），**fork-runner 12:33 重跑**（183.8s，.8210）并在 lead 批准下扩 3 seeds × 3 variants；(ii) 为赶时盒用 2 个 toy 进程并行：worker A 训 deep s1/s2 + loop_mid s0–s2（写主 `_runs.json`），worker B 训 loop_all s0–s2（先写 `loop_vs_depth_p12_6000_loopall_runs.json`），完成后把 loop_all 3 runs 并入主 runs 并重算 summary（`loop_extrap_verify.py` 核验 9 runs 与 summary 一致）；(iii) 全部 run 用同一 `loop_vs_depth_hard.py` 配方与 `--tag p12_6000`；不计入任何失败/中断的尝试为结果。
- **限制**：固定 6000 步；只做 d=128（d=192 仅 3000 步 pilot）；只做 p=12 single cycle、该数据生成器；3 seeds；train_seconds 受共享负载影响不可作效率结论；无显著性检验；不加 curriculum；不宣称真实 LLM/架构优越。

### 4.4 Post-hoc exploratory：deep 12000 步 3 seeds（lead 在 6000 步主结果后追加；不改预注册主判定）

- **动机**：6000 步等 FLOPs 下 deep .8582 明显低于 loop_mid .9980 / loop_all 1.0000 → 问 deep 是“只是更慢”（给更长训练能追平）还是“上限更低”？lead 在 6000 步主结果落盘后指示做 exploratory：同配方只把 deep 的 steps/cosine 日程拉到 12000，3 seeds（12:55–13:08；2 进程并行；GPU used ≤3GB、仅本任务）。
- **设置**：`loop_vs_depth_hard.py --variants deep --seeds 0,1,2 --steps 12000 --p 12 --D 8 --cycle_mode single --d 128 --bs 128 --lr 1.5e-3 --lr_min 1e-4 --warmup 100 --n_rows 40000 --n_test 2000 --data_seed 0 --eval_at 300,600,...,6000,7200,8400,9600,10800,12000 --tag p12_12000`；参数/FLOPs/峰值与 6000 步 deep 同（2,650,668；139.30M/seq；462.4MB）；**唯一变化是步数/日程**（12000 步 cosine）。3/3 完成，`loop_vs_depth_p12_12000_runs.json` / `_summary.json` / `.log`。

| variant | steps | n | final acc（mean±sd） | 逐 seed final | train_s 均值（共享 GPU，仅附注） |
|---|---:|---:|---:|---|---:|
| deep（主结果） | 6000 | 3 | .8582±.0370 | .8210/.8950/.8585 | 203.7 |
| **deep（exploratory）** | **12000** | 3 | **.9967±.0041** | **.9920 / .9985 / .9995** | 350.2（363.8/319.6/367.2） |
| loop_mid（主结果） | 6000 | 3 | **.9980±.0010** | .9980/.9990/.9970 | 212.1 |
| loop_all（主结果） | 6000 | 3 | **1.0000±.0000** | 1.0000/1.0000/1.0000 | 262.0 |

**acc 曲线（deep；3 seeds 均值；12000 run 的 eval 点为 300…6000,7200…12000）**：

| deep run | 300 | 1200 | 1800 | 2400 | 3000 | 3600 | 4200 | 4800 | 5400 | 6000 | 7200 | 8400 | 9600 | 10800 | 12000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6000 步日程 | .089 | .122 | .163 | .282 | .464 | .626 | .748 | .804 | .843 | .858 | – | – | – | – | – |
| **12000 步日程** | .092 | .119 | .149 | .297 | .489 | .648 | .761 | .846 | .894 | **.938** | .969 | .982 | .994 | .996 | **.997** |

（12000 步逐 seed final：s0 .9920 / s1 .9985 / s2 .9995 → mean **.9967±.0041**；sd：2400 .028、3000 .078、3600 .079、4200 .071、4800 .067、5400 .047、6000 .029、7200 .016、8400 .009、9600 .004、10800 .003、12000 .004；**表内曲线为 3 位小数，12000 点 .997 即 .9967**；完整逐 seed 曲线见 `loop_vs_depth_p12_12000_runs.json`。）

- **结果/判读**：
  1. **deep 在 12000 步日程下到 .9967±.0041** —— 与 **loop_mid@6000（.9980±.0010）基本持平**（均值 −0.13pp；逐 seed 区间重叠：deep .9920/.9985/.9995 vs loop_mid .9980/.9990/.9970），**略低于 loop_all@6000（1.0000±.0000；−0.33pp；3/3 seeds 均 <1.0）**。→ **deep 并非上限更低**：给约 2× 步数的更长日程后能到同档 → 6000 步等 FLOPs 下的大差距主要是**优化/训练效率（收敛速度）差距**，在该任务/该日程上不是表达能力差距。
  2. **等预算（6000 步 = 139.30M×6000 FLOPs）下主判定不变**：loop_mid / loop_all 在 6000 步内达 .998 / 1.000、参数为 deep 的 37.7% / 12.8%；deep 需约 **2× 训练 FLOPs**（12000 步）才到 .9967±.0041（仍略低 0.13–0.33pp）→ **loop 的优势 = 固定预算下的步数/训练效率（样本/优化效率）+ 参数/显存效率**；**不是**“等 FLOPs 下 deep 更优”。
  3. **日程混杂（必须注明）**：12000 步 run 在 step 6000 的均值已是 **.938**（逐 seed .908/.942/.965），高于 6000 步 run 的 final .858（.821/.895/.8585）——因为 12000 日程的 cosine 在 step 6000 时 LR 仍约 0.76e-3（未衰减完），而 6000 日程在 6000 已降到 lr_min。故 deep 的提升同时包含“更多步数”与“更长日程（前期 LR 更高）”两个因素，**不能把 +13.85pp 全归于多 6000 步**；6000 步主对照是“同配方、同 6000 步 cosine 日程、等 FLOPs”的公平比较，12000 行只是 exploratory 的“给足更长日程后能否到同档”检验。
  4. train_s：3 个 12000 步 run 在 2 进程并行下 319.6–367.2s（均值 350.2s；共享 GPU，仅附注；相对 6000 步 deep 均值 203.7s ≈1.72×）；FLOPs/seq 仍 139.30M（每步同）→ 12000 步 ≈2× 总训练 FLOPs。
- **标签**：**post-hoc exploratory（非预注册；lead 在 6000 步主结果后追加）**；不改变 §4.2 的 6000 步等 FLOPs 主判定与预注册“可学”判据结论。

---

## 5. 补充小分析（2-04 路由 FLOPs；2-03 结构 mediation 分解）（完成；18 ckpt）

### 5.1 2-04 路由 FLOPs / 成本（CPU；`loop_routing_flops.py/.json/.log`）

- **方法**：载入已保存 ckpt（s0，base 用 `loop_routing_more_ckpt_s0.pt`），CPU 上 `FlopCounterMode`（batch 32、seq_len 5、Kmax 10，FLOPs/seq）；params；CPU wall（batch 128，7 次中位，仅相对）。全部 7 配置 / 18 ckpt 已含。
- **结果**：

| config | E | topk | params | FLOPs/seq | 专家 FFN 解析占比 | CPU wall B128 |
|---|---:|---:|---:|---:|---:|---:|
| base_e4_top2 | 4 | 2 | 549,967 | **54.19M** | 73% | 26 ms |
| top1_e4 | 4 | 1 | 549,967 | **54.19M** | 73% | 21 ms |
| e2_top1 | 2 | 1 | 352,077 | **34.49M** | 57% | 16 ms |
| e2_top2 | 2 | 2 | 352,077 | **34.49M** | 57% | 17 ms |
| e8_top2 | 8 | 2 | 945,747 | **93.58M** | 84% | 53 ms |
| aux0_e4 | 4 | 2 | 549,967 | 54.19M | 73% | 34 ms |
| aux10_e4 | 4 | 2 | 549,967 | 54.19M | 73% | 33 ms |

- **结论**：此实现 `TopKMoE.forward` 先 `ys = torch.stack([e(xf) for e in experts])` 算**全部 E 个专家**再按 topk 加权/掩码 → **topk 不改变 FLOPs（也不改 params）**；**top-2 相对 top-1 不省算力**（均 54.19M）。成本只随 E 变：E=2 为 base 的 63.6% FLOPs / 64.0% params；E=8 为 base 的 **1.73× FLOPs / 1.72× params**（93.58M / 945,747）。专家 FFN 解析：每 token 每专家 `2*d*d_ff + d_ff + 2*d_ff*d + d` = 197,056 FLOPs（d=192, d_ff=256）→ E=2：19.71M（57%）、E=4：39.41M（73%）、E=8：78.82M（84%）；与实测差 <0.1M 为 attention/router/norm/head。aux0/aux10 只改训练损失权重，前向 FLOPs/params 与 base 相同（54.19M / 549,967）；CPU wall 波动大（不同运行 16–62ms，仅相对、不排序、不作结论）。
- 注：CPU wall 受其他 CPU 任务干扰、噪声大，只作相对量级；未做 GPU wall（显存窗口限制）；FLOPs 为实测（FlopCounterMode）而非纯解析。

### 5.2 2-03 结构 mediation 分解（CPU；`loop_routing_mediation.py/.json/.log`）

- **问题**：natural vs forced-loop1 的 A510 gap 是否由“路由变化”介导？**方法**：在 train 590 上跑 natural 与 forced_loop1，逐样本 A510 分数（读圈 5..10 均值）差 `gain_i`；`M=1` 若 natural 路由在 loops 2..10 任一 token 偏离 loop-1 的 top-k 集合（`M_all`），`M_sep` 只看 SEP token；M=0 时 natural 与 forced 计算完全一致（确定性）→ gain 必为 0。按 M 分组分解 gap；M=1 内 churn 量（1−jaccard 均值）与 gain 的 Spearman；t=6 成对正确性（natural-only vs forced-only；二项双侧 p）。
- **结果**（3 seeds 均值±sd；per-seed 见 JSON）：

| config | A510 gap | M_all | M_sep | gain on M1 | gain on M0 | mediated share | Spearman(churn,gain) | t=6 nat-only / forced-only（逐 seed） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| base_e4_top2 | +.0523±.0078 | .999 | .876 | +.0586/+.0548/+.0435 | 0（M=0 样本） | **1.000** | .079±.028 | 30/32/23 vs **0/0/0**（p 1.9e-9 / 4.7e-10 / 2.4e-7） |
| top1_e4 | +.0525±.0073 | 1.000 | .917 | +.0525/+.0599/+.0452 | 0 | **1.000** | .109±.028 | 27/28/21 vs **0/0/0**（p 1.5e-8 / 7.4e-9 / 9.5e-7） |
| e2_top1 | +.0121±.0084 | .999 | .694 | +.0045/+.0212/+.0107 | 0 | **1.000** | .070±.015 | 3/11/4 vs **0/0/0**（p .25 / .00098 / .125） |
| e2_top2 | 0.0000 | .000 | .000 | – | 0 | – | – | 0/0/0 vs 0/0/0（恒等控制） |
| e8_top2 | +.0791±.0054 | 1.000 | .947±.004 | +.0729/+.0819/+.0825 | 0 | **1.000** | .077±.025 | 39/44/40 vs **0/0/0**（p 3.6e-12 / 1.1e-13 / 1.8e-12） |
| aux0_e4 | +.0436±.0049 | .997 | .856±.044 | +.0416/+.0404/+.0492 | 0 | **1.000** | .102±.067 | 23/17/27 vs **0/0/0**（p 2.4e-7 / 1.5e-5 / 1.5e-8） |
| aux10_e4 | +.0491±.0246 | 1.000 | .884±.036 | +.0520/+.0232/+.0720 | 0 | **1.000** | .053±.049 | 30/10/37 vs **0/0/0**（p 1.9e-9 / .00195 / 1.5e-11） |

- **读法**：① **结构上 100% 的 gap 落在 M=1 样本**：M=0（natural 路由从未变）的 gain 精确为 0（base 3 seeds M_all .998–1.000；M_sep .863–.890；top1 M_sep .912–.944）；② 但 **churn 量对 gain 的逐样本预测很弱**（Spearman .05–.13）→ 路由变化是 gap 的“结构必要条件”，但“变化多少”不是 gain 的充分/线性预测；③ t=6 成对：**forced-only-correct 在所有配置/seed 都是 0**（forced 从不把 natural 错的救回，只会把 natural 对的弄错）：base/top1 每 seed 21–32 个 natural-only-correct，e2_top1 只有 3–11 个；④ e2_top2（2 专家 top2 = dense）M=0、gap=0 → 恒等控制；⑤ e8_top2（3 seeds）同向：gap +.0791、M_sep .947、t6 natural-only 39/44/40 vs forced-only 0/0/0；aux0_e4 同向（gap +.0436、M_sep .856、t6 23/17/27 vs 0）；aux10_e4 同向（gap +.0491、M_sep .884、t6 30/10/37 vs 0）；churn 量相关性同样弱（各 config rho 均值 .05–.10）；⑥ 这是结构分解/介导，**不是随机化 mediation 实验**：M 在 natural 下测得、不能排除“路由变化是早圈正确/错误的结果”；措辞仍为“相关/结构介导”，不写逐样本因果。
- **限制**：routing 任务只有 K=6 一个值（ns=(6,)）；train 590；3 seeds；同模型同数据的 in-sample 分解（非 held-out）；aux10 gap 方差大（+.0232–+.0720）。

---

## 7. 偏差、未做与文件 / 追溯

### 7.1 执行偏差与事故（如实）

- **接管与收尾**：loop-runner 于 12:26 完成 D4（18/18 落盘）后 runtime 失败，未及写 D4 报告、跑 D2 6000 步与最终摘要/核验。**fork-runner 接手**：§3b（D4 报告）、§4（D2 6000 步 + 3 seeds 等 FLOPs + 12000 步 exploratory）、§7/§8 由 fork-runner 据落盘 JSON/日志补写/运行；**D4 结果文件未改、未重训**；`loop_more2_verify.py` 在 D4 落盘后重跑（57/57 PASS）；新增 `loop_extrap_verify.py`（105/105 PASS）。
- **共享 GPU 显存（贯穿全程）**：本子任务与 lead 的 RL/latent 及其他 agent 的 toy 共用 16GB GPU。**D5 多次因全机 used 峰值被 pause/kill**（约 08:35、09:46、10:12、10:23、10:48；每次只跑 1 个 ~0.6GB 进程；10:12 是 3 个 D4 + D5 并行时被清），每次从已落盘 ckpt 续跑，最终 18/18。**D4** 训练在共享 GPU 上分段完成（10:12 被清后重训、之后 2 进程跑并有短槽暂停；`loop_extrap_fixed3/6/9.log` 为 10:12 首轮尝试留存），最终 18/18 于 12:26 以 `--eval_only` 重评落盘。**D3** anytime s2 在 07:51 被短槽打断（~step2100）后重训；其余 5 run 从 ckpt 重评。**所有被中断未完成的 run 均未进入结果**；重训 run 以最终落盘为准。
- **D3 计时修复**：旧 `inference_dynamic` 用 0-based `halt_idx` 与 1-based `t` 比较（off-by-one；使 conf/head 的 wall 被高估）→ 修为 `halt_idx == t-1`，并改为 **round-robin interleaved**（3 warmup + 20 轮中位；CUDA events；每轮依次 full10/always_K/conf/stab/head）。旧 sequential 计时全部作废、不引用。`loop_halt_selftest.py`（CPU）**8/8 PASS**：对 random/always_K/full/conf/first_cycle/last_cycle halt 索引，`inference_dynamic` 与 `logits[halt_idx]` 的 argmax 一致（max|Δ|<2e-6）；`halt_from_score` 边界逻辑通过。
- **D4 初值/训练等价（reproduction）**：`ExtrapChaseModel` 先以 `Kmax=10`（#1b 架构）调父类初始化，再把 `k_emb` 表扩到 13 行（行 11/12 为 OOD 新行，训练 K≤10 时不用）；训练 loss 的 `aux` 取 **loop-10**（与 `loop_chase` Kmax=10 相同）；batch 采样 generator seed 同 `loop_chase`（`seed*1000+19`）。→ 与 Round-22 fixed/random 逐 seed 同初值、同 batch 顺序、同 loss；**`reproduction_at_trainK` 校验**：fixed3/6/9 的 acc@trainK 与 Round-22 `fixed_sweep` 逐 seed 一致（**max|Δ|=0.0**），random_learned 的 K=1..10 逐 seed 曲线与 `learned.none.acc_per_seed` 一致（**max|Δ|=0.0**）。这同时验证了 `ExtrapChaseModel` 的扩展没有扰动已见 K 的行为。`random_sin` 另加 `k_proj`（+25,760 参数），非纯单因子。
- **D2**：3000 步 d=128 pilot 与 d=192、D5 并跑，`train_seconds`（438.5s vs 149.8s）受共享负载影响、不可比。**6000 步 d=128**：loop-runner 12:27 起过（`loop_vs_depth_p12_6000_interrupted.log` 仅到 step 600，无 ckpt/无结果），12:33 由 fork-runner 重跑（183.8s 轻载，deep s0 .8210）；按预注册 3 seeds × {deep,loop_mid,loop_all} 6000 步于 12:36–12:54 完成（**2 个 toy 进程并行**：worker A=deep s1/s2 + loop_mid s0–2 写主 runs；worker B=loop_all s0–2 写 `_loopall` 中间文件；合并后重算 summary；9/9 落盘）。**6000 步 pilot 与 3000 步日程不是同一轨迹**：6000 步日程 LR 衰减更慢，step 3000 时 acc .507（3000 步日程 final .238）——详见 §4.1。**post-hoc exploratory deep 12000 步 3 seeds**（§4.4）：lead 在 6000 步主结果后追加（非预注册），12:55–13:08 以 2 进程完成（s0/s1 一进程、s2 一进程，合并后重算 summary）；因 cosine 日程不同（12000 步在 step 6000 时 LR 仍 ~0.76e-3），与 6000 步主结果的比较标注日程混杂；不改主判定。
- **D1**：复用 Round-24 pilot 的 `deep` s0 与 `loop_mid` s0 两个已完成 run（同 1800 步/同协议/同 tag 续跑），新训 7 个（`loop_all` s0–s2、`deep` s1–s2、`loop_mid` s1–s2）；9 runs 聚合。D1 的 train_seconds 受共享负载影响，不作结论。
- **2-04**：FLOPs 是实测 `FlopCounterMode`（CPU, batch 32）；CPU wall 仅相对且噪声大（同配置不同次 19–62ms，**不排序、不作结论**）；**未测 GPU wall/显存**。
- **单位**：GPU 显存用 nvidia-smi 的 MiB（文本 GB 为 10^9 近似）；`train_seconds` 受共享负载干扰，仅附注；`loop_vs_depth_hard.py` 在 Windows 控制台打印 `±` 为 GBK 编码（日志尾部乱码不影响 JSON 数值，报告一律以 JSON 为准）。

### 7.2 未做 / 边界

- **D6（compile/显存）**：**未做**——全程无独占编译窗口；`lvd_compile_mem.json`/`lvd_infer_memory.json` 为 Round-24 既有结果，本轮未新增 compile/显存数字。
- **D4**：无减量（18/18 完整：6 配置 × 3 seeds）；但 `random_allk` 多 7,600 条 K=11/12 训练行（数据量不等）、`random_sin` 多 25,760 参数（非纯单因子）；fixed-K 非峰读圈本未被监督；K=11/12 仅 190/210 行新表（seed=101）。
- **D2**：6000 步 d=128 可学（deep s0 .8210；3 seeds 均值 .8582）；**3 seeds × 3 variants 等 FLOPs 完成 9/9**（§4.2）；**curriculum 未做**（`loop_vs_depth_p12_curriculum.py` 存在但未运行；最小设置已可学，预注册无需）；d=192/256 的 6000 步未做（仅 3000 步 d=192 pilot .133）；**deep 更长日程**：仅做 post-hoc exploratory 12000 步 3 seeds（.9967±.0041；§4.4），更长（如 24000 步）未测；12000 与 6000 的日程不同，不能把差异纯归因于步数。
- **2-02**（uniform 权重、其他 top-k、每层不同 fixed pair 等）未做（低优先）；**2-03** 只做结构分解/介导（非随机化 mediation；不写逐样本因果）；**2-04** 只做 CPU FLOPs/参数 + 解析 + 噪声 CPU wall，未测 GPU wall/显存。
- **不宣称**：AGI/真实 LLM/架构优越；toy 任务（p=8/11/12 小表、d≤192、≤12000 步、单卡）上的现象不外推；D3 的 wall-clock 是共享 GPU 同进程相对比较；D2 的“loop 在该困难任务 6000 步预算下更优”不外推为“loop 普遍更优”（D10/p8 全饱和、旧 D6/D8 deep 不差）。

### 7.3 文件清单（Round-25 新增/更新；均在 `arch_test/`）

- **代码**：`loop_vs_depth_hard.py`（D1/D2，既有）、`loop_vs_depth_p12_curriculum.py`（D2 curriculum，新但未运行）、`loop_halt.py`（D3，新）、`loop_halt_selftest.py`（新）、`loop_extrap.py`（D4，新）、`loop_routing_sens.py`（D5，新）、`loop_routing_flops.py`（2-04，新）、`loop_routing_mediation.py`（2-03，新）、`loop_more2_verify.py`（核验，既有，D4 落盘后重跑）、**`loop_extrap_verify.py`**（D4+D2 报告数字交叉核验，新）。复用/未改：`loop_chase.py`、`loop_periodicity.py`、`loop_vs_depth.py`、`loop_routing.py`、`loop_routing_more.py`。
- **D1 结果**：`loop_vs_depth_d10_runs.json`、`loop_vs_depth_d10_summary.json`、`loop_vs_depth_d10_3seed.log`。
- **D3 结果**：`loop_halt_runs.json`、`loop_halt_summary.json`、`loop_halt_tables.md`、`loop_halt_ckpt/halt_ckpt_{standard,anytime}_s{0,1,2}.pt`、`loop_halt.log`、`loop_halt_resume.log`、`loop_more_smoke/loop_halt_selftest.log`。
- **D4 结果**：`loop_extrap_runs.json`（18 runs 合并）、`loop_extrap_summary.json`、`loop_extrap_tables.md`、`loop_extrap_ckpt/extrap_ckpt_{fixed3,fixed6,fixed9,random_learned,random_sin,random_allk}_s{0,1,2}.pt`（18 个）、`loop_extrap.log`（最终 eval_only 合并日志）、`loop_extrap_fixed.log`、`loop_extrap_random.log`、`loop_extrap_fixed_rest.log`、`loop_extrap_random_rest.log`（两并行 job 日志；`loop_extrap_fixed3/6/9.log` 是 10:12 被清的首轮尝试，仅留存）。
- **D5 结果**：`loop_routing_sens_runs.json`（18 runs）、`loop_routing_sens_summary.json`、`loop_routing_sens_tables.md`、`loop_routing_sens_ckpt/routing_sens_ckpt_*_s*.pt`（18 ckpt）、`loop_routing_sens.log`、`loop_routing_sens_resume*.log`。
- **2-04 / 2-03**：`loop_routing_flops.py/.json/.log`、`loop_routing_mediation.py/.json/.log`。
- **D2 结果**：`loop_vs_depth_p12_pilot_runs.json`/`_summary.json`/`.log`（d=128 3000 步）、`loop_vs_depth_p12_d192_runs.json`/`_summary.json`/`.log`（d=192 3000 步）、`loop_vs_depth_p12_6000_runs.json`/`_summary.json`/`.log`（6000 步 deep s0 pilot + 3 seeds × 3 variants 9 runs）、`loop_vs_depth_p12_6000_interrupted.log`（12:27 中断首轮）、`loop_vs_depth_p12_6000_loopall_runs.json`/`_summary.json`/`_loopall.log`（worker B 的 loop_all 中间结果，已并入主文件）、`loop_vs_depth_p12_12000_runs.json`/`_summary.json`/`.log`（exploratory deep 12000 步 3 seeds）、`loop_vs_depth_p12_12000_s2_runs.json`/`_s2.log`（worker D 中间结果，已并入）。
- **核验/报告**：`loop_more2_verify.py`、`loop_more2_verify.json`、`loop_more2_verify.log`（57/57 PASS）、`loop_extrap_verify.py`、`loop_extrap_verify.json`、`loop_extrap_verify.log`（105/105 PASS）、`loop_more2.md`（本文件）、`loop_more2_tail_tmp.md`（loop-runner 草稿；本 §7/§8 据其整理）；`loop_more_smoke/*`（CPU smoke，不引用为结果）；Round-24 参考：`loop_vs_depth_more.md`、`loop_more.md`、`loop_more_chase_summary.json`、`loop_routing_sum.json`、`loop_chase_summary.json`。

### 7.4 核验

- `python loop_more2_verify.py`（CPU-only；读落盘 JSON/重算均值与预注册判据）→ **57/57 PASS，all_checks_pass=True**（较 D4 落盘前的 42/42 新增 D4 15 项：18 runs/acc_std 与 acc_kembctrl 均值、峰值位置/kembctrl 不搬峰、fixed3/6/9 @trainK 与 random_learned K1..10 复现；D2 摘要列出 3000 步 d128/d192 与 6000 步 summary 的 final/params）。
- `python loop_extrap_verify.py`（CPU-only；新）→ **105/105 PASS，all_checks_pass=True**：D4 独立重算 18 runs 的 acc/sd/峰值/kembctrl/复现/`extrap_ok` 判据与参数，并解析 `loop_extrap_tables.md` 与 `loop_more2.md §3b` 的 D4 表（9 行 × 12 列逐项 == JSON 四舍五入 3dp）及关键数字（.3355±.0876、.1850±.0133、1.0000±.0000、.9912±.0152、.9944±.0072、.9855±.0129、峰值 .6332±.0170/.5904±.0417/.8923±.1652、best_t、repro、`extrap_ok=False`）确认与 JSON 一致；D2 独立重算 6000 步 9 runs 的逐点均值/sd/final/params/FLOPs，核对 `loop_more2.md §4` 的 final/逐 seed/曲线数字与 JSON 一致、等 FLOPs（139.30M）、9 runs/3 variants/3 seeds；exploratory 12000 步 3 runs 同样重算并核对报告数字（含 `.9967±.0041`、逐 seed `.9920/.9985/.9995`、曲线 .938→.969→.982→.994→.996→.997）。
- 核验只读落盘 JSON/报告文本、不重训；全部检查明细见 `loop_extrap_verify.json`/`.log` 与 `loop_more2_verify.json`/`.log`。

---

## 8. 最终摘要（Round-25 §D）

**完成度**：D1 ✅ 9/9；D3 ✅ 6/6；D5 ✅ 18/18；**D4 ✅ 18/18**；**D2 ✅ 可学（6000 步 pilot + 3 seeds × 3 variants 9/9 + post-hoc exploratory deep 12000 步 3/3）**；D6 ❌ 未做。2-03 / 2-04 小补充 ✅（CPU）。核验 **`loop_more2_verify.py` 57/57 PASS + `loop_extrap_verify.py` 105/105 PASS**。

- **D1（#8 D10/p8，3 seeds × 3 variants，等 FLOPs 119.81M/seq）**：final 全 1.000；非饱和区 200–600 步 deep 领先（如 300 步 .851 vs loop_mid .737 / loop_all .746；450 步 .989 vs .856/.957），loop_all 追赶快于 loop_mid 但均未超过 deep；900–1200 步后三者饱和。参数：deep 3,309,616；loop_mid 997,268（30.1%）；loop_all 336,524（10.2%）；训练峰值显存 deep 421.5MB、loop_mid 384.5MB（−8.8%）、loop_all 374.2MB（−11.2%）。→ **等 FLOPs 下循环省参数与显存，但无质量优势**（仅 8 步任务、3 seeds）。
- **D3（adaptive halt，3 seeds）**：原 standard 模型不能早停（3 判据 calB 全 valid=False；test acc .50–.69 vs always_K .857）；anytime 训练后 conf/stab/head 的 test acc = .9513/.9497/.9507（full10 .9530，差 ≤0.33pp）而 mean loops 4.19/4.98/3.95（full10=10；always_K 5.52，其 acc 仅 .798；oracle_first .984 @2.12 圈；oracle_sustained .953 @2.81）。Wall-clock（interleaved 20 轮中位）：conf 0.995× always_K、stab 0.875×、head 1.009×（均 0.63–0.72× full10）。预注册主判据 `effective=true` 仅由 stab 满足（且逐 seed 仅 s0 三条全过）；conf/head 只差 wall-clock；次判据（相对 full10）三判据全过（省 28–37% wall）。→ **anytime+halt 相对“总跑 10 圈”省时省圈、准确率不降；但“省圈≠省时”**：conf/head 的 stragglers 仍跑到 t=10，active-set 每圈固定开销使 wall 只与 always_K 持平。
- **D5（路由敏感性，18 runs，3 seeds）**：natural 全部 1.0000；forced_loop1 gap：base +.0523±.0078、top1_e4 +.0525±.0073、e8_top2 +.0791±.0054、aux0_e4 +.0436±.0049、aux10_e4 +.0491±.0246、e2_top1 +.0121±.0084、e2_top2 0（dense 恒等控制）。`robust_direction`（gap≥+.02 & 3/3 正）= 5/7 配置通过（e2_top1 未过门限、e2_top2 平凡）；`collapsed=["e2_top2"]`。→ **topk 本身不改变冻结损失/FLOPs**；E=2 稀疏→路由几乎不变、损失小；E=8→损失大；aux0→路由更静态、usage 更不均衡（.626）、损失略小；aux=.10≈base（方差大）。toy、无显著性检验；不纯归因路由机制。
- **D4（K>10 外推 + k_emb OOD，18 runs，3 seeds）**：**K=11,12 外推失败**——random_learned mean11_12 **.3355±.0876**（逐 seed .2353/.3731/.3981）、random_sin **.1850±.0133**（.1697/.1929/.1926），远低于各自 K=6..10 平台 .9912±.0152 / .9944±.0072 与预注册门槛 .90（`extrap_ok=False` ×2）；**去掉 learned k_emb 的 OOD 行（sin 连续编码，K=11/12 非 OOD）并未救回、反而更低** → 不是仅 k_emb 表 OOD，未见读圈 t=11,12 是瓶颈（或需训练覆盖）；**random_allk（训练含 K=11/12，+7,600 行）t=11,12 = 1.000±0（3/3）** → 可学、是覆盖边界而非架构不能。**fixed3/6/9 峰位精确锁在 t=trainK**（.6332±.0170 / .5904±.0417 / .8923±.1652；逐 seed best_t [3,3,3]/[6,6,6]/[9,9,9]）；**kemb=trainK 控制下峰值位置/峰值完全不变**（`peak_moves_under_kembctrl=False` ×3；非峰变化 ≤+.052 且方向混合，无 t 接近峰值）→ **峰位不是 k_emb OOD 造出来的**（锁在被训练的读圈；caveat：fixed-K 非峰读圈本就未被监督）。**复现**：fixed3/6/9 @trainK 与 random_learned K1..10 对 Round-22 **max|Δ|=0.0**。限制：toy/3 seeds/random_sin 多 25,760 参数、allk 多数据。
- **D2（p=12/D8）**：**慢学习但可学**。3000 步日程 d=128 deep s0 仅 .238（未达 .80；d=192 3000 步 .133）——**把 cosine 日程拉到 6000 步后 deep s0 达 .8210**（≥.80 预注册可学门槛；曲线 3000 .507→4200 .733→5400 .807→6000 .821；与 3000 步不是同一轨迹：LR 日程更长）。按预注册在最小可学设置（6000 步、d=128）完成 **3 seeds × {deep,loop_mid,loop_all} 等 FLOPs（139.30M/seq）9/9**：**deep .8582±.0370**（.8210/.8950/.8585；始终未达 .95）、**loop_mid .9980±.0010**（.9980/.9990/.9970）、**loop_all 1.0000±.0000**（3/3=1.0）；参数 2,650,668 / 999,064（37.7%）/ 338,320（12.8%）；训练峰值显存 462.4 / 435.9（−5.7%）/ 426.0MB（−7.9%）。学习速度：mean≥.80 的步数 deep 4800 / loop_mid 2400 / loop_all 1800（loop_all 1800 步均值已 .962）；≤1200 步三者都低且 deep 无领先阶段。→ **在该困难任务、固定 6000 步/等 FLOPs 预算下 loop_mid/loop_all 明显优于 deep（final +13.98/+14.18pp；逐 seed 全高于 deep 任一 seed），同时参数/显存更少**。**post-hoc exploratory（非预注册；lead 追加）deep 12000 步 3 seeds**：final **.9967±.0041**（.9920/.9985/.9995；曲线 6000 .938→7200 .969→8400 .982→9600 .994→10800 .996→12000 .9967）→ **基本追平 loop_mid@6000（.9980±.0010）、略低于 loop_all@6000（1.0000±0；−0.33pp）** → **deep 不是上限更低，而是更慢**；**loop 的优势 = 固定预算（步数/FLOPs）下的训练/样本效率 + 参数/显存效率**（等质量需 deep 约 2× 步数/训练 FLOPs，且仍略低）；注意 12000 日程在 step 6000 已 .938（vs 6000 日程 .858），含日程混杂、非纯步数因果。**边界**：固定 6000 步主判定、p=12/D8/single/d128、3 seeds、单配方；D1 的 D10/p8 全饱和、旧 D6/D8 等 FLOPs deep 不差 → **不外推为“loop 普遍更优”**；D2 的 loop 优势仅在“需要更多优化步数的困难任务”上成立。
- **2-04**：FLOPs 实测：E=4 top1/top2 均 **54.19M**（TopKMoE 先算全部 E 专家再 topk 加权 → **top-2 不省算力**），E=2 34.49M（63.6%），E=8 93.58M（1.73×）；params 549,967/352,077/945,747；专家 FFN 占 73%/57%/84%；aux 权重不改前向 FLOPs/params。
- **2-03**：结构 mediation 分解（train 590；18 ckpt；CPU）：**100% 的 gap 落在 natural 路由有变化的样本**（M=0 样本 gain 精确 0；M_all .997–1.000）；但 churn 量与 gain 逐样本仅弱相关（Spearman .05–.10）；t=6 成对：natural-only-correct 每 seed 10–44 个 vs **forced-only-correct 全 0**（p 1e-13…1e-3）→ forced 只可能弄错自然对的，不会救回；是结构分解非随机化 mediation，不写逐样本因果。

**一句话总括**：本轮 5 个方向中，**D1/D5 是边界确认**（循环等 FLOPs 省参省显存但无质量优势；冻结 loop1 损失在多数配置复现，但 E=2 稀疏与 dense 边界明显，topk 不省算力），**D3 是条件性正结果**（anytime 训练让 adaptive halt 相对“总跑 10 圈”省 28–37% wall、准确率不降；但严格预注册判据仅 stab 过线、逐 seed 不稳，且“省圈≠省时”），**D4 是外推失败边界**（K=11/12 未见 K 掉到 .19–.34，sin 也掉 → 不是仅 k_emb 表 OOD；训练含 K=11/12 的 random_allk 达 1.0 → 可学；fixed 峰值锁在 trainK 且 k_emb(trainK) 控制不搬峰），**D2 是“慢任务上循环更高效”的条件性正结果**（6000 步此困难任务：deep .858 vs loop_mid .998 / loop_all 1.0，等 FLOPs、参数更少；exploratory deep 12000 步 .9967 基本追平 → deep 只是更慢、loop 优势=固定预算步数/参数效率；D10 饱和与旧 D6/D8 不外推），2-03/2-04 为轻量补充。全部为 toy 证据。

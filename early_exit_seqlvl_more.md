# 实验 5-06 补充：序列级早退的鲁棒性/边界（难度分层、OOD seed、序列长度、更难任务 pilot）

> **预注册写定时间：2026-12-23 08:03 (+08:00)**，在本补充任何 GPU 运行之前。负责人：exit-runner（Lead 指示：5-06 后续鲁棒性/边界；`early_exit_seqlvl.md` 的 5-06 主结果与预注册不变，本文件只做诊断/边界，不覆盖主结果）。
> 环境：RTX 5080 16GB；**共享 GPU**（其他 runner 约 6.3GB / 80%；我方小模型峰值预计 <2GB；总 used ≤12GB 原则；若显存逼近 12GB 则等待/拆分）。本补充**不作墙钟主结论**：耗时/计时仅在 GPU 清空时测，或标 `shared` 仅作参考；确定性质量/ECE/FLOPs/分层分析不受共享负载影响。
> 模型/数据：现有 `exit_scaled_s0/1/2.pt`（7.94M，T=64，L=10，d=256，8 heads，d_ff=1024）用于 (1)(2)(3)(5)；**(4) 另行训练 1 个新 checkpoint** `exit_seqlvl_hard_s0.pt`（同架构/同配方，更难合成任务；不覆盖任何已有 ckpt）。val=`gen_lm(2000,T=64,seed=303)`，in-dist test=`seed=202`；**OOD test seeds 预注册为 999 与 777**（均 n=2000，不用于选阈值）。评估位置 `P={8..T-2}`（T=64 → 55 个：28 easy + 27 hard；规则 hard=奇数 i）。阈值一律只在 val 选（除非说明固定阈值迁移对照）；test/OOD 不参与阈值/温度选择。ECE：raw + val 拟合单温度（5-06 的 per-seed T；新任务/T 重拟合 val）后 test。token 对照 = `forward_active_v2@0.5`；full = 最后一层 head / `forward_full_fast`。
> 脚本：`early_exit_seqlvl_more.py`；输出 `early_exit_seqlvl_more.json/.log`;本文件运行后追加结果。

## 1. 项目 (1)：难度分层与“等最慢 token”机制（现有 s0/s1/s2，test seed202；必要时并入 val）

### 1.1 结构事实（写定前已知）
- `gen_lm` 的规则按**位置奇偶**决定 easy/hard：T=64 时每个序列的 55 个评估位置固定为 **28 easy + 27 hard（hard 占比 49.09%）**，**逐序列 hard token 数/占比是常数**，不存在“top 25%/50% hard 占比”或“≥k hard tokens”的序列间差异（所有序列都有 27 个 hard）。
- 因此预注册把“hard-heavy 子集”操作化为**模型难度分层**（而非规则计数分层）：
  - `k0_hard` = 该序列 27 个规则 hard 位置中，**layer0 exit head argmax 错误**的个数（由 full forward 的 layer0 logits 计算）；`e0_all` = 全 55 个位置 layer0 错误数。
  - **hard-heavy top 25% / top 50%** = 按 `k0_hard` 降序的 top 25%（500 条）/top 50%（1000 条）序列；并列按 layer0 mean_conf 更低优先、再按序列下标。另报 `e0_all` top 25%/50% 作为灵敏度。
  - 另按 `layer0 是否全对（55 个位置全对）`、以及**实际退出层**分组，报各组的 hard/难度构成，检验“谁在 layer0 退出、谁被推到深层”。
  - 每层 easy/hard/all 准确率（full forward）先报，作为难度与层级可靠性基线。
- 分层指标：n、平均 `k0_hard`、layer0 easy/hard/all acc、full test acc、序列级 test acc/easy/hard/质量损失pp、avgL、退出层分布、token active_v2@0.5 avgL（eval/all）与 per-seq 最大 token 退出层。

### 1.2 “序列级必须等最慢 token”机制（预注册定义）
- 每 token 的**最早正确层** `e_i = min{l : argmax(exit_head_l(h_l)_i) == gold_i}`（若都不对取 L-1；用 full forward 各层 logits）。
- `token_oracle_avgL = mean_{b,i∈P} e_i`（逐 token 完美选择层）；`slowest_oracle_layer[b] = max_{i∈P} e_i`；`seq_oracle_avgL = mean_b slowest_oracle_layer[b]`。
- 与 5-06 实际序列级退出层 `L*_b`（per-seed val τ*）比较；并算 token-level `forward_active_v2@0.5` 的逐 token 退出层 `T_exit[b,i]`：每序列平均 token 层 `mean_i T_exit`、**最慢 token 层** `max_i T_exit`；定义：
  - **token-level 均价** = mean token exit layer（active_v2@.5，eval 位置）；
  - **序列级等待开销** = 序列级 avgL − token-level 均价；同时报 `slowest_oracle_layer` 与 `max token exit layer` 的均值，检验“序列级必须等最慢 token（无法让 easy token 单独先退）”。
- 另报每序列 layer0 是否含 ≥1 个错误/hard 错误的比例、layer0 各类型 token 置信度分位数、layer0 全对概率；对照 s0（layer0 hard 弱） vs s1/s2（layer0 hard 已强）。

### 1.3 hard token 比例更高时的 avgL 上/下界（分层重加权估计；预注册）
- 现有任务 hard 占比固定 `ρ0=27/55=.4909`。目标：估计若 hard 比例升到 `ρ ∈ {0, .2, .35, .49, .60, .75, .90, 1.0}`（其余为 easy；仍 55 个评估位置）时，现有 ckpt 的序列级策略 avgL/质量如何变化。
- **分层重采样估计**（token 级置信/正确性分布按类型不变、token 间独立；近似，不能替代重训）：
  - 从 val 的经验池按 (位置类型 easy/hard × 层 0/1) 取 `(conf_l, correct_l)` 样本（`conf_l = max softmax(exit head l)`，`correct_l = argmax==gold`）；层 1 在所有现有 ckpt 上 easy/hard 均 ~1.0（实测后报），故模拟只需 layer0/1（若某 seed layer1 非全对，按实测池抽样；更深层实际未用到）。
  - 对每个 ρ：模拟 val 20,000 序列、test 20,000 序列；每序列抽 `H~Binomial(55,ρ)` 个 hard 位置、其余 easy；每 token 从对应类型池抽 layer0 `(conf0, correct0)` 及 layer1 `correct1`；序列统计量 `mean_conf = mean_{55} conf0`；在模拟 val 上按同一规则选 `τ_ρ*`（最小 avgL s.t. val acc ≥ full_sim − 0.5pp；full_sim=layer1 正确率；并列规则同 5-06），在模拟 test 上算 avgL、acc、损失 pp、layer0 退出比例。随机种子固定（`RNG=12345`）。
  - **下界（oracle slowest-token）**：`E[max_i e_i]` 由同批重采样 token 的 `e_i` 计算；任何不偷看未来的质量保持序列策略（在层 l 只能整序列退/不退）平均层数不能低于该 oracle 下界（对本任务 `e_i∈{0,1}`：`=1+P(样本中至少一个 token layer0 错)`）。报告 avgL_est 相对该下界的超出。
  - **上界**：(i) 通用可行上界 = 满深度 **L=10**；(ii) 对现有 ckpt 的**实用上界**：由于 layer1 easy/hard 实测均 ~1.0 且阈值 τ 下序列最晚在 layer1 可满足质量，`avgL(ρ) ≤ 2.0`（s0，ρ>0）；s1/s2 layer0 hard 已 ≥.9996，实测 avgL≈1.0–1.02（ρ→1 时 oracle 保守上界 `1+1-(a0)^55≈1.02`）。即：**在现有 ckpt 上仅把 hard 比例加到 100% 最多把 avgL 推到 ~2 层**（因 layer1 已解 hard 规则）；avgL 能否 >2 取决于“hard 规则在更深层才可靠”，由 §4 harder pilot 检验。
- 同时报告确定性“全对才退”保守上界：`avgL_allcorrect(ρ) = 1 + Σ_{l=0}^{8} [1 - Π_types (a_{l,t})^{n_t}]`（`n_hard=55ρ`，`n_easy=55(1-ρ)`，用实测逐层 easy/hard acc，独立近似；无置信度阈值），与置信度重采样 `avgL_est` 对比。

## 2. 项目 (2)：OOD / 换 test seed（预注册）
- 新 test seeds：**999、777**（各 n=2000，T=64，in-dist 生成器）；**阈值固定为 5-06 val(seed303) 选出的 per-seed τ***（s0 .6817204、s1 .9755310、s2 .9929944，不重选）；token 对照 `active_v2@0.5`；ECE 报 raw 与 5-06 val-fitted T（T_s0=.6665, T_s1=.1888, T_s2=.05）后；不重新拟合 OOD。
- 报告每 seed × OOD seed：full acc/easy/hard & ECE raw；序列级 acc/easy/hard、质量损失 pp（相对同 OOD split 的 full）、avgL、退出层分布、ECE raw/val-T；token active_v2@.5 acc/hard/avgL 作对照。检验 s1/s2 是否仍全部在 layer0 退出、s0 是否仍 22+1978 型（layer0/layer1）；若 OOD full 自身下降，报告损失相对同 split full。
- 在线校验：OOD 上 `forward_seqlvl` 与 offline full-layer 模拟 exit-layer 一致率/acc 差（沿用 5-06 校验；`eval_bs=100` 与 `full_bs=100`）。

## 3. 项目 (3)：更长序列/T 改变（预注册）
- 生成器 `gen_lm` 对任意 T 可生成；但现有 ckpt `pos` embedding 长度 = `T_train+2 = 66`（输入长度 = T-1 ≤ 66 → T≤67 可前向）。
- **可跑零样本 T 网格**：`T ∈ {32, 48, 64, 65, 66, 67}`（T=64 为训练长度基准；32/48 为更短；65–67 仅多出 1–3 个位置，其中位置 63–65 的 pos embedding 从未在训练中用到（随机未训练），需单独报告）。**T=80**：尝试前向并记录异常（预期 `pos` 索引越界，not runnable）；不改权重/不扩展 embedding（不硬造）。
- 每个 T：val seed303 & test seed202 各 n=2000；**阈值在各自 T 的 val 上按 5-06 同一规则重选**（`mean_conf`，per-seed）；测试报 full acc/easy/hard、序列级 acc/easy/hard/损失pp、avgL、退出层分布、ECE raw & val-T；并报**固定 T=64 τ*** 迁移（不重选）作次级对照。T≥65 另把评估位置分 `trained（i≤62）` 与 `unseen（i≥63）` 报 full/seq 准确率，定位退化是否只在未训练位置。T=64 结果应与 5-06 一致（校验）。

## 4. 项目 (4)：更难任务 pilot（预注册；若成本/不收敛则如实记录）

### 4.1 更难分布（写定；新生成器 `gen_hard_lm`，不改 `early_exit.py`）
- 同 vocab=10、T=64、n_train=30000、prefix x[0..7] 随机；对 `i=7..T-2`：
  - `i % 4 == 0`：**easy** `x[i+1] = (x[i] + 1) % 10`（与原 easy 相同）；
  - 否则：**hard** `x[i+1] = (x[i-1] + x[i-3] + x[i-5] + x[i-7]) % 10`（4 项、滞后 1/3/5/7）。
- 评估位置仍 `P={8..T-2}=8..62`（55 个）：`i%4==0` 的 **14 个 easy**（8,12,…,60），其余 **41 个 hard（74.55%）**；原任务 27 hard（49.09%）、2 项滞后 5/7。hard 更多且 hard 规则是 4 项组合 → 预期 layer0 不足、需要更深层。
- val = `gen_hard_lm(2000,T=64,seed=303)`；test = `gen_hard_lm(2000,T=64,seed=202)`；训练数据 `gen_hard_lm(30000,T=64,seed=101)`。

### 4.2 训练（1 个模型，7.94M，seed 0，1600 步，不改配方/不调参）
- 架构同 `EarlyExitLM(vocab=10,d=256,L=10,n_heads=8,d_ff=1024,max_len=66)`（7,938,? 参数；与 #5d 相同）；训练配方同 #5d：AdamW lr=1.5e-3 → cosine 到 1e-4，warmup=100，wd=.01，bs=128，1600 步，loss=`ce_final + 0.5*mean_exit_ce`（全部 63 个 target 位置，同 #5d），grad clip 1.0，train seed/data seed 101/模型 seed 0。保存新 ckpt `exit_seqlvl_hard_s0.pt`（不覆盖已有）。
- **收敛判据（预注册）**：full test acc ≥ **0.95** 且 hard-rule acc ≥ **0.90** → `converged`；否则 `not_converged`。若 not_converged：**不调参、不延长步数**，如实记录；仍报告逐层 easy/hard/all 准确率与 exploratory 结果，但不作“更难任务上 5-06 成立/不成立”的判定（只回答“同配方 1600 步能否学会该更难任务”）。
- 训练在共享 GPU 进行（非计时）；记录耗时仅参考（共享负载下无墙钟含义）。

### 4.3 评估（若 converged）
- 与 5-06 完全同一条 per-seed val τ* 流程：val（hard-gen seed303）上用 `mean_conf`（55 个评估位置）选 τ*（val acc ≥ full_val−0.5pp 内最小 avgL），test（hard-gen seed202）评估：full、序列级、token `active_v2@0.5` 的 acc/easy/hard、质量损失、avgL/退出分布、ECE raw & val-T；FLOPs（FlopCounterMode，B=64）full/seq/token；逐层 easy/hard/all acc 与“layer0 是否不足”判定（预注册：**layer0 hard acc < 0.95** 记为 layer0 不足）。
- 不测墙钟（共享 GPU，无主计时；如 GPU 清空可补 shared 标注的粗略参考，不作结论）。
- **判定**：
  - 若 converged 且序列级 test 质量损失 ≤0.5pp、avgL <10 且相对 full 有可见降低（报告值；预期若 layer0 不足则 >1、且可看是否明显 <10）、FLOPs ratio <1 → **5-06 机制在 layer0 不足的更难任务上仍成立（本 pilot/单 seed）**，报 avgL/FLOPs 收益幅度。
  - 若 converged 但序列级在 ≤0.5pp 质量约束下 avgL≈10（几乎无早退）或质量损失 >0.5pp → **5-06 收益局限于 layer0 足够/饱和的易任务；更难任务上不成立/收益消失**。
  - 若 not_converged → **pilot 不确定**；记录同配方未学会，不外推。

## 5. 项目 (5)（可选）：`hard_mean_conf` 只对困难位置平均（离线诊断）
- 统计量 `s^hard_{b,l} = mean_{i∈P_hard(奇数)} conf_{l,b,i}`（27 个规则 hard 位置；真实部署需规则类型标签，故仅诊断）；同 val τ 选择规则（最小 avgL s.t. val acc≥full−0.5pp）；test 报 acc/easy/hard、损失、avgL、退出层分布、ECE raw；与主准则 `mean_conf` 对比（是否移动退出层）。离线 full-layer 模拟（5-06 已验证在线一致性）。不用于主结论/计时。

## 6. 限制（写于运行前）
- 合成玩具任务、7.94M/T=64、3 个现有 ckpt + 1 个 harder pilot（单 seed）；OOD 只是换数据 seed（同分布，不是真正分布偏移）；T 变化是零样本长度外推，训练长度固定 64，>64 的位置 embedding 未训练；难度分层中规则 hard 数恒定，只能按模型错误/置信分层；重采样估计假设 token 独立、类型条件分布不变，忽略 context 依赖与重训后的行为变化；harder pilot 只 1600 步、可能不收敛（预注册不调参）；共享 GPU → 无墙钟主结论；ECE 在近饱和准确率上仅诊断。
- 不修改 5-06 主报告/预注册/已有 ckpt；不重开 token-level 止损；不声称真实 LLM 外推。

## 7. 结果（运行后追加）

> **运行状态（2026-12-23 08:25 完成）**：(1)(2)(3)(5) 分析在共享 GPU 完成（08:09:15–08:09:5x；~35s）。(4) harder pilot 训练完成（08:10:25–08:11:36；68.5s shared；`exit_seqlvl_hard_s0.pt`）；按 Lead 指示于 12.3GB 时暂停；**08:24:51 获 Lead 放行共享跑 `hard_eval`（~10s，08:25:0x 完成；非计时；峰值 +<1GB）**；**未再起新 GPU，无我方 GPU 进程**（GPU 回到 8.5GB/83%，其余为 latent/RL/loop 等）。全部结果已落盘 `early_exit_seqlvl_more.json/.log`；**最终判定见 §7.6**。`hard_pilot.eval` 已写入；**pilot not_converged（预注册如实记录，不外推）**。
> 修复记录：首跑 `analyze` 在 T=80 的 CUDA 越界 pos-gather 触发 device-side assert 污染进程（存档 `early_exit_seqlvl_more_analyze_run1_cuda_assert.log`）；改为 CPU 子进程 probe 记录异常（主进程不再碰越界 CUDA）；第二跑在 T=65 positional split 误用 `et[L-1][:,mask]`（et 是 per-seq 2D）崩溃（存档 `..._run2_t65_crash.log`）；修复后成功。T=64 结果与 5-06 逐位一致（sanity）；online check 全部 match 1.0、logit diff ≤7.6e-6。

### 7.1 项目 (1)：难度分层与“等最慢 token”机制（test seed202；`early_exit_seqlvl_more.json: stratification`）

**结构事实（确认预注册 §1.1）**：T=64 每序列固定 **27 hard / 28 easy（49.09%）**；逐序列 hard 计数/占比**无方差**（`k0_hard_hist` 显示的是模型错误数差异，不是规则 hard 数）。逐层 easy/hard 准确率（test）：

| seed | layer0 easy / hard / all | layer1..9 easy/hard/all | k0_hard mean（27 个规则 hard 中 layer0 错数） | k0_hard 范围[P25,P50,P75] | layer0 全对序列占比 |
|---|---|---|---:|---|---:|
| s0 | 1.0000 / **0.2833** / 0.6482 | 1.0 / 1.0 / 1.0 | **19.35** | [10, 19, 21, 26] | **0.0%** |
| s1 | 0.99996 / 0.99961 / 0.99979 | 1.0 / 1.0 / 1.0 | 0.0105 | [0, 0, 0, 1] | 98.85% |
| s2 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.0 | 0 | 100% |

**模型难度分层（按 `k0_hard` 降序；预注册）**：

| 子集 | seed | n | k0_hard | layer0 hard | full acc | seq acc | loss | seq avgL | 退出计数（L0/L1/…） | token active avgL eval |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 全部 | s0 | 2000 | 19.35 | .283 | 1.0 | .99653 | +.347pp | 1.989 | 22/1978/0… | 1.462 |
| **hardest top25%** | s0 | 500 | 22.20 | .178 | 1.0 | **1.00000** | **0.000pp** | **2.000** | 0/500/0… | 1.474 |
| **hardest top50%** | s0 | 1000 | 21.24 | .213 | 1.0 | .99815 | +.185pp | 1.995 | 5/995/0… | 1.468 |
| easiest top25% | s0 | 500 | 16.28 | .397 | 1.0 | .99189 | +.811pp | 1.972 | 14/486/0… | 1.449 |
| **exit_layer0** | s0 | 22 | **17.36** | .357 | 1.0 | **.6843** | **+31.57pp** | 1.000 | 22/0/… | 1.391 |
| **exit_layer1** | s0 | 1978 | 19.37 | .282 | 1.0 | **1.00000** | **0.000pp** | 2.000 | 0/1978/… | 1.462 |
| 全部 | s1 | 2000 | 0.01 | 1.0 | 1.0 | .99979 | +.021pp | 1.000 | 2000/0/… | 1.000 |
| hardest top25% | s1 | 500 | 0.04 | .998 | 1.0 | .99916 | +.084pp | 1.000 | 500/0/… | 1.000 |
| layer0_has_error | s1 | 23 | 0.91 | .966 | 1.0 | .98182 | +1.818pp | 1.000 | 23/0/… | 1.004 |
| 全部/hardest | s2 | 2000/500 | 0 | 1.0 | 1.0 | 1.00000 | 0 | 1.001/1.004 | 1998/2 / 498/2 | 1.000 |

- **分层结论**：s0 的**质量损失集中在 22 条 layer0 退出序列**（仅 1.1%；它们 layer0 平均仍错 17.4/27 个 hard，但 mean_conf 竟达阈值；acc .6843）；这些序列在 `k0_hard` 上反而略低（17.4 vs 19.4），是“**较易/较自信但 layer0 仍错**”的子集。**hard-heavy 序列（top25%）没有质量损失**：阈值把它们送到 layer1（layer1 全对），acc 1.0、avgL 2.0。故在本任务中，困难序列靠“更深一层”保住质量；质量损失在容易但自信错的少数序列（s1 同理：23 条 layer0 错但全部 layer0 退出，该子集 loss 1.82pp，整体仅 .021pp）。**并非 hard-heavy 子集拖累质量**。

**“序列级必须等最慢 token”机制（s0 定量）**：
- token 最早正确层：`token_oracle_avgL = 1.352`；token-level active_v2@0.5 实际 `avgL_eval = 1.462`（acc .99964；per-seq 最慢 token 层均值 2.000）。
- 序列 slowest-token oracle：`seq_oracle_avgL = 2.000`（因 **100% 序列至少 1 个 token 在 layer0 错**；0% 序列 layer0 全对 → 每序列都必须等最慢 token 到 ≥layer1）；5-06 实际序列级 avgL **1.989**。
- **等待开销**：序列级 avgL − token active avgL = **+0.527 层**；序列级 − token oracle = **+0.637 层**；slowest oracle − token oracle = **+0.648 层**。即：s0 约 28/55 的 easy token 本可在 layer0 退出（token oracle 1.35），但序列级要等 27 个 hard token 中的最慢者，几乎全部序列付到 layer1（2.0 层）；不过因 layer1 全对、且稠密子批无 per-token 开销，5-06 的墙钟/FLOPs 仍大幅收益（§5-06 主报告）。s1：token oracle 1.0002、active 1.0001、slowest oracle 1.0115（仅 1.15% 序列有 token 需 layer1）、实际 seq 1.000（全 layer0，阈值允许少量错误）；等待开销 ≈0。s2 全 1.0。→ 机制成立：**s0 是“等最慢 token”的代价（+0.53 层）换掉 per-token 物化开销；s1/s2 因 layer0 hard 已几乎全对而无等待代价**。

**hard 比例 ρ 提高的分层重采样估计（token 池按 easy/hard 类型独立重采样；R=20,000；已有 ckpt；非重训）**

| ρ (hard 占比) | s0 test avgL | s0 acc / loss | s0 exit0 比例 | s0 slowest oracle / token oracle | s0 全对保守 avgL | s1 avgL / loss | s2 avgL / loss |
|---:|---:|---:|---:|---|---:|---|---|
| 0.00 | 1.000 | 1.0000 / 0.000pp | 1.000 | 1.000 / 1.000 | 1.000 | 1.001 / +.003pp | 1.000 / 0 |
| 0.20 | 1.930 | .99503 / **+.497pp** | .070 | 2.000 / 1.143 | 2.000 | 1.000 / +.011pp | 1.000 / 0 |
| 0.35 | 1.965 | .99472 / **+.528pp** | .035 | 2.000 / 1.251 | 2.000 | 1.000 / +.017pp | 1.000 / 0 |
| **0.4909（原）** | 1.978 | .99496 / +.504pp | .022 | 2.000 / 1.351 | 2.000 | 1.000 / +.018pp | 1.000 / 0 |
| 0.60 | 1.985 | .99533 / +.467pp | .015 | 2.000 / 1.431 | 2.000 | 1.000 / +.024pp | 1.000 / 0 |
| 0.75 | 1.988 | .99495 / +.505pp | .012 | 2.000 / 1.537 | 2.000 | 1.000 / +.029pp | 1.000 / 0 |
| 0.90 | 1.991 | .99514 / +.486pp | .009 | 2.000 / 1.646 | 2.000 | 1.000 / +.037pp | 1.000 / 0 |
| **1.00** | **1.990** | .99377 / **+.623pp** | .010 | 2.000 / 1.717 | 2.000 | 1.000 / +.040pp | 1.000 / 0 |

- **上/下界**：(i) **下界**：任何不偷看未来的序列级策略 avgL ≥ slowest-token oracle；s0 对 ρ>0 恒为 **2.000**（每序列必有 token 不能 layer0 正确），s1 从 1.002→1.022（ρ→1），s2=1.000；token oracle 下界 s0 1.0→1.717。(ii) **上界**：通用满深度 **L=10**；对现有 ckpt 的**实用上界 = 2.0（s0，因 layer1 easy/hard 已 100%）**；s1/s2 ≈1.00–1.02（layer0 hard .9996/1.0）。“全对才退”保守上界 s0 恒 2.000、s1 1.002→1.021、s2 1.000，与重采样一致。**→ 仅把 hard 占比加到 100%，现有 ckpt 的 avgL 仍 ≤~2（s0 1.93–1.99，s1/s2 1.00）；不能把 avgL 推过 2，因为 layer1 已解 hard 规则；avgL 能否更高取决于“hard 规则需多层才可靠”，由 §7.4 harder pilot 检验。**
- 重采样注意：s0 在 ρ≥.20 的估计 loss 约 .47–.62pp（在 .5pp 边界上下，ρ=.35 与 1.0 略超），比实际 ρ=.49 的 +.347pp 略悲观（独立 token 假设忽略序列难度异质性/重训适应）；这是**近似估计**：说明 hard 比例升高时 s0 的质量余量不宽（~0.5pp 附近），且 layer0 自信错误仍造成损失；s1 损失单调升到 .040pp（仍远 ≤.5）；s2 0。未重训，不能替代 §7.4。

### 7.2 项目 (2)：OOD test seeds 999 / 777（val seed303 的 per-seed τ* 固定，不重选；`ood`）

| seed | test seed | full acc | seq acc | quality loss | seq avgL | 退出计数（L0/L1/…） | seq ECE raw / val-T | full ECE raw | token active acc / avgL | online match（diff） |
|---|---|---:|---:|---:|---:|---|---:|---:|---|---|
| s0 | 999 | 1.00000 | .99598 | **+.402pp** | 1.987 | 26/1974/0… | .00103 / .00041 | .00006 | .99954 / 1.462 | 1.0（0.0） |
| s0 | 777 | 1.00000 | .99589 | **+.411pp** | 1.987 | 26/1974/0… | .00106 / .00048 | .00006 | .99963 / 1.463 | 1.0（0.0） |
| s1 | 999 | 1.00000 | .99987 | +.013pp | **1.000** | **2000/0/0…** | .00573 / .00009 | .00005 | .99987 / 1.000 | 1.0（0.0） |
| s1 | 777 | 1.00000 | .99975 | +.025pp | **1.000** | **2000/0/0…** | .00570 / .00008 | .00005 | .99976 / 1.000 | 1.0（0.0） |
| s2 | 999 | 1.00000 | 1.00000 | 0 | 1.001 | 1998/2/0… | .00206 / .00000 | .00005 | 1.00000 / 1.000 | 1.0（4.8e-6） |
| s2 | 777 | 1.00000 | 1.00000 | 0 | 1.000 | 2000/0/0… | .00204 / .00000 | .00005 | 1.00000 / 1.000 | 1.0（0.0） |

- **结论**：换两个未见 test seed（阈值完全固定）后：3/3 seeds **质量保持**（s0 loss +.402/+.411pp ≤.5pp；s1 +.013/+.025pp；s2 0）；avgL 几乎不变（s0 1.987、s1 1.000、s2 1.000–1.001）；**s1/s2 仍全部/几乎全部在 layer0 退出**（seed999 s2 2 条 layer1；其余全 2000 条 layer0）；s0 仍为 ~1.3% layer0 + 98.7% layer1（26/1974）。ECE raw 与 val-T 与 5-06 同量级；OOD 只是换种子、同分布，非真正分布偏移。s0 的 loss 仍来自少数 layer0 自信错；OOD 下它略增（.35→.40–.41pp）但余量仅 ~0.1pp。

### 7.3 项目 (3)：T 改变零样本（`length`；T=80 不可跑）

- **T=80 不可跑（预注册预期）**：`pos` embedding 表长 66，输入长度 79 > 66；CPU 子进程 probe 报 `IndexError: index out of range in self`（`torch.embedding`）；直接 CUDA 尝试曾触发 device-side assert（已记录、不再在主进程执行）。不改权重/不扩表则不能零样本 T=80。
- **可跑 T 网格**（T=64 与 5-06 完全一致，sanity 通过；online match 均 1.0，logit diff ≤7.6e-6；fixed τ64 列为把 5-06 阈值直接迁移的次级对照）：

| T | seed | τ_T* | full acc (easy/hard) | seq acc | loss | seq avgL | 退出计数 L0/L1/… | seq ECE raw / val-T | fixed τ64 迁移 acc / avgL | 位置拆分（trained i≤62 / unseen i≥63）full；seq |
|---:|---|---:|---|---:|---:|---:|---|---:|---|---|
| 32 | s0 | .65454 | 1.00000 (1/1) | .99539 | +.461pp | 1.988 | 25/1975/0… | .00139 / .00071 | .99911 / 1.998 | — |
| 32 | s1 | .94397 | 1.00000 | .99952 | +.048pp | 1.000 | 2000/0/… | .01035 / .00014 | .99980 / 1.022 | — |
| 32 | s2 | .98452 | 1.00000 | 1.00000 | 0 | 1.000 | 2000/0/… | .00257 / .00000 | 1.00000 / 1.012 | — |
| 48 | s0 | .67023 | 1.00000 | .99672 | +.328pp | 1.991 | 18/1982/0… | .00119 / .00058 | .99868 / 1.996 | — |
| 48 | s1 | .96625 | 1.00000 | .99971 | +.029pp | 1.000 | 2000/0/… | .00729 / .00009 | .99971 / 1.000 | — |
| 48 | s2 | .99054 | 1.00000 | 1.00000 | 0 | 1.000 | 2000/0/… | .00227 / .00000 | 1.00000 / 1.000 | — |
| **64** | s0 | .68172 | 1.00000 | .99653 | +.347pp | 1.989 | 22/1978/0… | .00097 / .00041 | 同 5-06 | — |
| 64 | s1 | .97553 | 1.00000 | .99979 | +.021pp | 1.000 | 2000/0/… | .00573 / .00005 | 同 5-06 | — |
| 64 | s2 | .99299 | 1.00000 | 1.00000 | 0 | 1.001 | 1998/2/… | .00206 / .00000 | 同 5-06 | — |
| **65** | s0 | .68661 | .98396 (1.0 / .9679) | .98037 | +.358pp | 1.988 | 23/1977/0… | .01522 / .01595 | .97722 / 1.978 | full 1.0000 / .1015；seq .9963 / .1020 |
| 65 | s1 | .97520 | .98396 (1.0 / .9679) | .98375 | +.021pp | **1.000** | 2000/0/… | .01415 / .01604 | .98375 / 1.000 | full 1.0000 / .1015；seq .9998 / .1015 |
| 65 | s2 | .98486 | .98403 (1.0 / .9681) | .98399 | +.004pp | **1.000** | 2000/0/… | .01232 / .01475 | .98404 / 1.185 | full 1.0000 / .1055；seq 1.0000 / .1035 |
| **66** | s0 | .69199 | .98424 (1.0 / .9679) | .98072 | +.352pp | 1.988 | 23/1977/0… | .01495 / .01803 | .97175 / 1.959 | full 1.0000 / .5507；seq .9963 / .5510 |
| 66 | s1 | .96841 | .97142 (.9748 / .9679) | .97076 | +.066pp | 1.000 | 2000/0/… | .01831 / .02838 | .97076 / 1.002 | full 1.0000 / .1855；seq .9998 / .1725 |
| 66 | s2 | .98289 | .98431 (1.0 / .9681) | .98426 | +.004pp | 1.002 | 1997/3/… | .01209 / .01830 | .98432 / 1.175 | full 1.0000 / .5527；seq 1.0000 / .5515 |
| **67** | s0 | .69138 | .96908 (1.0 / .9382) | .96536 | +.372pp | 1.988 | 24/1976/0… | .02786 / .01925 | .95781 / 1.963 | full 1.0000 / .4022；seq .9962 / .3995 |
| 67 | s1 | .96896 | .95612 (.9748 / .9374) | .95547 | +.065pp | 1.000 | 2000/0/… | .03379 / .02344 | .95547 / 1.002 | full 1.0000 / .1517；seq .9998 / .1430 |
| 67 | s2 | .97222 | .96878 (1.0 / .9376) | .96877 | +.002pp | 1.001 | 1998/2/… | .02723 / .00684 | .96880 / 1.195 | full 1.0000 / .3965；seq 1.0000 / .3962 |

- **T<64（32/48）**：质量保持（s0 loss .461/.328pp ≤.5pp；s1 .048/.029pp；s2 0），avgL 与 T=64 基本一致（s0 ~1.99；s1/s2 1.0）；T=32 s0 loss .461pp 已接近 .5pp 上限（T=32 的 layer0 退出 25 条）。ECE raw 略高于 T=64（s1 T32 .01035），val-T 后 ≤.0007。
- **T>64（65–67）**：**新增位置 i=63.. 的 pos embedding 从未训练**；误差完全集中在 unseen 位置（full ≈.10–.55，取决于位置/seed；trained 位置 i≤62 full=1.0000、seq ≥.9962）；整体 full 降到 .956–.984、seq 质量损失仍 ≤.372pp（s0 .358/.352/.372、s1 .021–.066、s2 .002–.004pp），s1/s2 仍 layer0 全退、s0 仍 23–24 条 layer0 + 其余 layer1；**ECE 显著恶化**（raw .012–.034；val-T 后 .0068–.0284，未回到 ≤.001 级；未训练位置的过置信/分布偏移）；fixed τ64 迁移大多类似，但 s2 在 T=65/66/67 固定旧阈值 avgL 升到 1.18–1.20（新位置低置信拉低均值 → 部分序列多等一层；val 重选 τ 后仍 1.00–1.002）。→ **本 ckpt 不能做真正的长序列外推**；T>64 的零样本结果只说明“已训练位置仍基本保持、退化局限在未训练位置、ECE 变差”；T=80 不可跑如实记录。

### 7.4 项目 (4)：harder pilot（训练完成；**eval 完成：not_converged**，探索性结果）

**训练（共享 GPU；非计时）**：`gen_hard_lm` 4 项 hard `(i-1,i-3,i-5,i-7)`、hard 位置 `i%4!=0`（55 个评估位置中 41 hard / 14 easy = **74.55% hard**）；7,937,892 params；seed 0；1600 步 bs128；loss `ce_final + 0.5*mean_exit_ce`；lr 1.5e-3→1e-4 cosine，warmup 100，wd .01。训练日志：step1 loss 3.6446 → step100 2.6629 → step300 1.7521 → step600 1.5098 → step1000 1.1108 → step1600 **1.0122**（末 50 步均值；loss 含 7 个随机前缀 target 的不可约 CE 与 9 层 exit CE，非直接准确率）；共享耗时 68.5s；`max_memory_allocated` 1918MiB；checkpoint `exit_seqlvl_hard_s0.pt`。**训练完成即按 Lead 指示暂停**；08:24:51 获放行共享跑 `hard_eval`（~10s，非计时；不算墙钟/不称转正）。

**收敛判定（预注册：full≥.95 且 hard≥.90）→ `not_converged`**
- **test full acc = .79446**（easy **1.0000** / hard **.7243**）< .95/.90 → **not_converged**；**未调参、未延长步数**（依预注册）。val full 未记录在 eval JSON（val 选 τ 时 val acc .79055/avgL 5.0575）；test full 逐层（all / easy / hard）：
  - L0 .6764 / 1.0 / **.5660**；L1 .7090 / 1.0 / .6096；L2 .7631 / 1.0 / .6822；L3 .7844 / 1.0 / .7107；L4 .7854 / .7121；L5 .7908 / .7194；L6 .7945 / .7243；L7 .7947 / .7246；L8 .7951 / .7251；L9 .7945 / .7243。
  - → **layer0 不足成立**（`layer0_hard=.5660 < .95`）；深层逐步改善（.566→.724）但 L6 后饱和，模型没有学会 4 项 hard 规则；不是“layer0 已足够”的任务，但也不是“可解且需更多层”的收敛模型。

**探索性序列级/ token 级 / FLOPs（不用于 5-06 外推判定；仅记录）**
- val 选 τ* = **.786784**（val acc .79055、avgL 5.0575；候选 17728、eligible 9534），test：**seq acc .79006**（easy 1.0 / hard .71838）、相对该 full 的 loss **+.440pp**（探索性 ≤.5pp）、**avgL = 5.0325**（full=10）；退出分布：L0 0、L1 0、L2 6（0.3%）、L3 867（43.35%）、L4 328（16.4%）、L5 659（32.95%）、L6 135（6.75%）、L7 5（0.25%）、L8/L9 0。→ 当 layer0–2 不足时，序列级把退出层推到 **L3–L6**（平均 5.03 层，而 5-06 是 avgL≈1.33；s0 1.99）。
- **token active_v2@0.5**：acc **.71562**（easy 1.0 / hard **.61851**；相对 full **−7.88pp**、hard −10.58pp）、avgL_eval **3.622**（all 4.432）。→ 在更难的、layer0–2 不可靠的模型上，token-level 按 per-token 置信早早退出导致质量崩（7.9pp）；序列级等最慢 token 保住质量（+.44pp）但 avgL 升到 5.03。
- **FLOPs（B=64，FlopCounterMode）**：full 1031.87 MFLOPs/seq；seqlvl **497.98（.4826，−51.7%）**；token active **551.35（.5343，−46.6%）**。→ 相对 5-06（seqlvl −86.6%、avgL 1.33），当所需层变深，序列级 FLOPs 节省从 −87% 缩到 −52%（仍优于 token 的 −47% 且质量远好）。
- **ECE（test，所选退出层）**：raw ECE **.01153**、MCE .1183、mean conf .7927 / acc .7901（N=110,000）；val 拟合 T=**.7946** → ECE **.01028**、MCE .0990、test NLL .4413→.4401（温度几乎不改善；分布偏差大）。→ 未收敛模型上校准差（比 5-06 的 .001–.006 高一个量级）。
- **在线校验**：exit-layer match **1.0**（0 mismatch）；logits max|Δ| **2.57e-5**（**超过预注册 1e-5 容差**，因 online 活跃子批 vs offline 整批 FP 差；exit 决策完全一致、online acc 差 2.6e-7，记录为容差未过但不影响退出/精度；比 5-06 的 0–3.8e-6 大）。
- **探索性解释（明示 not_converged，不外推）**：本 pilot 不能回答“5-06 在已收敛的更难任务上是否成立”（full 未达 .95），但显示机制方向：当 layer0 不足、需更深层时，序列级“等最慢 token”的 avgL 从 1.33→**5.03**、FLOPs 节省从 −87%→**−52%**，而质量相对 full 仍基本保持（+.44pp，探索性）；同条件下 token-level 质量崩（−7.88pp）。即：**若任务需要约 5 层才可靠，序列级仍能保质量且省 ~一半 FLOPs，但 5-06 的“~1–2 层、−87%”幅度不再；若需要接近满深度，收益会继续降**。未在收敛更难任务上验证：这是本补充未回答的关键限制（同配方 1600 步未学会 4 项/74.5%-hard；不调参）。

### 7.5 项目 (5)：`hard_mean_conf` 诊断（只平均 27 个 hard 位置；离线）

| seed | 主准则 `mean_conf` τ* / loss / avgL / 退出 L0,L1 | `hard_mean_conf` τ* / loss / avgL / 退出 L0,L1 | ECE raw / val-T（hardmc） |
|---|---|---|---|
| s0 | .68172 / +.347pp / 1.989 / 22,1978 | **.3523** / +.347pp / 1.989 / **22,1978** | .00097 / .00041 |
| s1 | .97553 / +.021pp / 1.000 / 2000,0 | .9715 / +.020pp / 1.000 / 1999,1 | .00573 / .00005 |
| s2 | .99299 / 0 / 1.001 / 1998,2 | .9875 / 0 / 1.002 / 1996,4 | .00205 / 0 |

→ 只对 hard 位置平均（排除 easy 位置）**没有移动退出层**（s0 完全相同的 22/1978；s1/s2 仅 ±1–2 条 L1），τ 数值改变（s0 从 .682→.352，因 hard 位置置信低、easy 稀释消失）但排序/退出结构几乎不变；质量/ECE 等价。原因：s0 的 layer0 置信由 hard/局部模式主导，easy 位置置信 ~.999 已接近饱和，排除它们不改变“整序列是否可信”的判断。→ 该可选变体**无额外收益**，仅诊断。

### 7.6 最终结论（2026-12-23 08:26；对应 Lead 的 5 项）

**总判定**：5-06 主结果（3 seeds，B=1/32/128 全快于 best full；avgL 1.33；loss +.123pp mean）在**换 test seed（999/777）与更短 T（32/48）**下稳健；在**已有 ckpt** 上，提高 hard 比例的分层重采样与 `hard_mean_conf` 都不能把 avgL 推过 ~2（因 layer1 已解 hard 规则），但 s0 的 0.5pp 质量余量在 OOD/更高 hard 比例/短 T 下变薄（+.40~.46pp；重采样高 ρ 时 ~.47–.62pp）；**T=80 不可跑**，T=65–67 只说明未训练新位置退化（不能当长上下文证据）；**harder pilot 同配方 1600 步未收敛**，因此“5-06 是否只在 layer0/1 已解的易任务上成立”**仍未有收敛模型上的答案**——pilot 只提供探索性机制证据（avgL 升到 5.03、FLOPs 节省缩到 −51.7%、质量仍 +.44pp 而 token active −7.88pp）。不宣称外推成立，也不宣称外推失败；pilot 的不收敛（4 项/74.5%-hard，1600 步）如实记录、未调参。

1. **难度分层/机制（item 1）**：规则 hard 数恒 27/55（49.1%），无 hard-count 分层；按 layer0 hard 错误数分层：s0 k0_hard 均值 19.35/27、s1 .0105、s2 0。s0 **hardest top25%** seq acc 1.0、avgL 2.00、loss 0（阈值推到 layer1，layer1 全对）；**质量损失全部集中在 22 条 layer0 退出序列**（1.1%，acc .6843，k0_hard 17.4——较易但自信错）。s1 23 条 layer0 错序列全部 layer0 退出（该子集 loss 1.82pp，整体 .021pp）。**“等最慢 token”**：s0 token oracle 1.352、token active 1.462、slowest oracle 2.000、实际 seq 1.989 → 等待开销 +0.527 层（vs token active）/ +0.648（slowest oracle−token oracle）；s1 token oracle 1.0002、slowest oracle 1.0115、实际 1.000；s2 全 1.0。**hard 比例 ρ 重采样**（R=20k，token 池独立，近似）：s0 ρ=.20→.49→.75→1.0 的 avgL 1.93→1.98→1.99→1.99（实用上界 **2.0**；全对保守 2.0；slowest oracle 2.0）；s1 恒 1.00（slowest oracle 1.002→1.022）；s2 恒 1.0；loss：s0 .497→.504→.505→.623pp（高 ρ 在 .5pp 附近/略超；近似可能偏悲观），s1 .011→.040pp，s2 0。→ 现有 ckpt 仅靠 hard 比例不能测试深层需求；**更难必须来自“hard 规则更深才可解”**。
2. **OOD seed（item 2）**：seed999/777、固定 val τ*：s0 loss **+.402/+.411pp**（≤.5）、avgL 1.987（26/1974）、ECE raw .00103/.00106→valT .00041/.00048；s1 **+.013/+.025pp**、avgL 1.000（2000/0 全 layer0）、ECE .00573/.00570→.00009/.00008；s2 0/0、avgL 1.001/1.000（seed999 1998/2；seed777 全 layer0）、ECE .00206/.00204→0。online match 1.0。→ **稳健；s1/s2 仍全/几乎全 layer0；s0 余量仅 ~.09–.10pp**。OOD 只是换数据种子（同分布），非真正分布偏移。
3. **T 改变（item 3）**：T=32/48 零样本质量保持、avgL 不变（s0 loss .461/.328pp、avgL 1.988/1.991；s1 .048/.029、1.000；s2 0、1.000）；**T=32 s0 .461pp 接近 .5pp 上限**。T=64 与 5-06 完全一致。**T=80 不可跑**（pos_emb 66<79；CPU probe IndexError；CUDA 曾 device assert）。T=65/66/67 仅新增未训练位置 i=63..：trained(i≤62) full 1.0 / seq ≥.9962，unseen full ~.10–.55（随机/未训练；逐位置/seed 波动）；整体 full .956–.984、seq loss ≤.372pp、avgL s0 1.988 / s1 1.000 / s2 1.000–1.002（s1/s2 仍 layer0，s0 23–24 条 L0）；**ECE 恶化到 raw .012–.034、val-T .007–.028**（未训练位置过自信/分布偏移）；fixed τ64 迁移大体类似（s2 T65–67 avgL 1.18–1.20，重选 τ 后 1.00–1.002）。→ **不支持长上下文外推**；T>64 结果仅说明已训练位置保持、退化局限在未训练位置、ECE 变差。
4. **harder pilot（item 4）**：**not_converged**：full **.79446**（easy 1.0 / hard **.7243**）、门槛 .95/.90；layer0 hard .5660（**layer0 不足成立**）→ L1 .6096 → L2 .6822 → L3 .7107 → … → L6 .7243 → L9 .7243（深层略升但 1600 步未学会 4 项规则；未调参/未延步）。**探索性**：seq τ*=.78678；test seq acc .79006（hard .7184）、loss **+.440pp**、**avgL 5.0325**、退出 [0,0,6,867,328,659,135,5,0,0]（0.3% L2、43.4% L3、16.4% L4、33.0% L5、6.8% L6、0.25% L7）；token active@.5 acc .71562（**−7.88pp**；hard −10.58pp）、avgL 3.622；FLOPs：full 1031.87、seq 497.98（**.4826，−51.7%**）、token 551.35（.5343，−46.6%）；ECE raw .01153→valT .01028（T=.7946，MCE .118→.099）；online match 1.0、logit diff 2.57e-5（超 1e-5 容差，0 mismatch）。→ **不能作 5-06 外推判定**；仅示：当所需深度到 ~5 层时，序列级等待使 avgL 1.33→5.03、FLOPs 节省 −87%→−52%，但仍保质量（+.44pp 探索性）而 token-level 崩（−7.88pp）。**关键未决问题**（已收敛、需 2–4 层的更难任务上 5-06 是否成立）留待更强模型/更长训练/更易收敛的更难规则（本补充未做、未调参）。
5. **`hard_mean_conf`（item 5）**：s0 τ .3523、loss .347pp、avgL 1.989、退出 22/1978（与主准则完全相同）；s1 τ .9715、loss .020pp、avgL 1.000、退出 1999/1；s2 τ .9875、loss 0、avgL 1.002、退出 1996/4；ECE 等价。→ 只平均 hard 位置**不移动退出层**，无额外收益；不替换主准则。

**限制（与预注册一致并补充）**：合成 toy（7.94M/T=64）、3 个现有 ckpt + 1 个未收敛 harder pilot（单 seed 0）；OOD 仅换 seed；T>64 的 pos embedding 未训练；hard 数按规则恒定；重采样假设 token 独立、类型条件分布不变、仅层 0/1（现有 ckpt layer1 已全对）且非重训；harder pilot 同配方 1600 步未收敛，未调参；共享 GPU → 本补充无墙钟/转正计时结论（仅 5-06 主报告已有独占计时；harder pilot 仅 FLOPs）；ECE 在近饱和/未收敛上仅诊断；不外推 LLM，不重开 token-level 止损。

**文件**：`early_exit_seqlvl_more.md`（本文件；预注册 §1–§6 未改，结果 §7）；脚本 `early_exit_seqlvl_more.py`；结果 `early_exit_seqlvl_more.json`（含 `stratification`/`ood`/`length`/`hard_pilot`[train+eval+verdict]）；日志 `early_exit_seqlvl_more.log`（追加；含 analyze 两段 + train + eval）；异常存档 `early_exit_seqlvl_more_analyze_run1_cuda_assert.log`、`..._run2_t65_crash.log`；CPU 小烟测 `early_exit_seqlvl_more_smoke.json/.log`（12 条小样本，仅代码验证）；新 ckpt `exit_seqlvl_hard_s0.pt`（新文件，不覆盖已有）；未改 5-06 主报告/已有 ckpt/其他既有报告。

**后续（08:30–10:08，新实验文件）**：按 Lead 指示做了 harder 长训（同任务/模型/超参，fresh cosine 12000 步，检查点 8000/10000/12000）以补“已收敛 harder 任务”关键未决；结果 **12000 步仍 `not_converged`**（full .79707 / hard .72778；8000→12000 平台；各层同质 ~.728 hard，layer0 hard .7265≈full .7278），按预注册停止、不调参。详见 `early_exit_seqlvl_hard_long_prereg.md`、`early_exit_seqlvl_hard_long.md`、`early_exit_seqlvl_hard_long.json/.log`（key question 仍未回答；探索性 seq avgL 1.0/FLOPs −90% 是未解平台产物，不算外推成立）。

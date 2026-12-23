# 5-06 harder2 pilot 预注册：寻找“可收敛 + layer0 有深度梯度”的 mid-hard 新任务（7.94M seed0）

> **运行后状态（2026-12-23 12:10 更新，含短独占墙钟 bench）**：已完成运行；**预注册正文以下未改**。结果/判定见 `early_exit_seqlvl_harder2.md`、`early_exit_seqlvl_harder2.json/.log`、`early_exit_seqlvl_harder2_bench.json/.log`。摘要：C2 `hard2_60` 收敛但 layer0≈full（无梯度，gap 0.008pp）；C1 `hard3_50` **success**（s0 full .98886/hard .97731/layer0 hard .93446/gap 4.285pp），C3 按规则未跑；Lead 指示补 seeds1、2 确认后 **3/3 收敛且有梯度**（s1 full .97505/hard .94919/l0 .79198/gap 15.72pp；s2 full .97299/hard .94498/l0 .89917/gap 4.58pp）；seq loss **s0 +.495pp、s1 +.419pp、s2 +.577pp（超线）**，avgL 6.27/2.02/2.53，FLOPs −35%/−80%/−74%，OOD 2/3、high-hard top25 2/3、rest75 1/3、token 对照 1/3 → **质量判定：部分成立/边界（2/3 seeds ≤.5pp；s0 为边界 pilot、seeds1/2 为确认性；s2 失败）**。**短独占墙钟 bench（12:08:14–12:09:34，~80s；跑前/后 used 380MiB、python=0；全部 compiled 过正确性门）**：仅 **s1** 逐 B 快于 best full（B1 1.183× / B32 1.150× / B128 1.863×）；**s0** 三 B 全慢（0.517×/0.294×/0.669×，avgL 6.27、FLOPs −35% 不敌逐层开销）；**s2** 混合（1.044×/0.658×/1.329×，质量已超线）；3-seed 均值 .915×/.701×/1.287×，all>1=False → **“质量保持+墙钟转正”仅 s1 同时满足；墙钟外推不成立为 3-seed 性质**。

> **预注册写定时间：2026-12-23 10:58 (+08:00)**，在任何 harder2 训练运行之前。负责人：exit-runner（Lead 指示：4 项/74.5%-hard 12000 步仍不收敛→不能回答“已收敛且需更深”；换**新任务**找 mid-hard，非调旧参）。
> 背景：原任务（2 项 hard lags 5/7，odd 位置 49.1% hard）seed0 的层0 hard 弱（.283）但 full 1.0，是 5-06 主结果的正样本；harder 4 项/74.5% 在 1600 步 full .794/hard .724，长训 12000 仍 full .797/hard .728、且各层同质化（layer0≈full≈.728）→ 不可用。**本次目标：在现有 pattern 生成器风格上构造 2–3 个 mid-hard 新任务候选，各训练 1 个 7.94M seed0（1600 步，同 5-06 配方），找到同时满足“收敛 + layer0 hard < full−1pp”的任务；找到即做主评估 + 1 个高 hard 分层；若都不行则记录并停，不无限调参。**
> 环境/时间盒：共享 GPU（当前 ~9GB；**启动前 used≤11GB**；训练进程峰值 ~1.9GB，1 进程顺序跑；随时可停）；**总 GPU 预算 ≤30min**（目标 3 候选×1600 步 ≈5–10min + eval ~1min）；**总时间盒 ~40min（~11:38 前收口）**。训练耗时仅参考、非计时结论。

## 1. 固定项（与 5-06 原任务/配方相同，只改任务 pattern）
- 生成器：prefix x[0..7] 随机（uniform 0..9）；T=64，vocab=10；n_train=30000（data seed=101）；val seed=303 n=2000；test seed=202 n=2000；评估位置 P={8..62}（55 个 target positions；i 为目标位置，规则产生 x[i+1]）；hard/easy 类型由各候选位置规则定义；训练 loss 覆盖全部 63 个 target 位置（同 5-06）。
- 模型：`EarlyExitLM(vocab=10,d=256,L=10,n_heads=8,d_ff=1024,max_len=66)`，7,937,892 params，**seed0**。
- 训练配方（完全同 5-06 scaled/harder pilot）：AdamW lr 1.5e-3→1e-4 cosine，warmup 100，wd .01，bs 128，grad clip 1.0，**1600 步**，loss=`ce_final + 0.5*mean_exit_ce`，batch 采样 generator seed=7。不调 lr/aux/wd/模型；每个候选仅 1 个 seed0、固定 1600 步（不提前停、不延长）。

## 2. 候选任务（3 个；预注册；按此顺序顺序训练，找到成功即停）
所有候选 easy 位置规则均同 5-06：`x[i+1] = (x[i]+1) % 10`。hard 位置规则/位置模式如下：

| 候选 | 任务名 | hard 位置（i=7..T-2，目标 x[i+1]） | hard 规则 | 评估位置 hard 数/占比（P=8..62） |
|---|---|---|---|---|
| **C2（先跑）** | `hard2_60` | `i % 5 in {0,1,2}`；其余（`i%5 in {3,4}`）easy | 2 项原 hard：`(x[i-5]+x[i-7]) % 10` | 33/55 = **60.0%** |
| **C1（次跑）** | `hard3_50` | `i % 2 == 1`（奇数）；其余（偶数）easy | 3 项：`(x[i-3]+x[i-5]+x[i-7]) % 10` | 27/55 = **49.09%** |
| **C3（最后）** | `hard3_60` | `i % 5 in {0,1,2}`；其余 easy | 3 项：`(x[i-3]+x[i-5]+x[i-7]) % 10` | 33/55 = **60.0%** |

- 合法性：i≥7 时 i-7≥0，i-5/i-3≥0；C2 在 i=7（7%5=2）hard 用 x[2]+x[0]；i=8,9 easy；i=10（0）hard 用 x[5]+x[3]；均良定义。easy 规则同原任务。评估位置 hard 计数：`i%5` 在 8..62（55 个=11 完整周期）中 residues 3,4,0,1,2 各 11 次 → hard(residues 0,1,2)=33，easy=22；`hard3_50` 奇数出现 27 次（9..61），偶数 28 次。
- 顺序理由：**C2** 只提升 hard 比例（60% vs 49.1%）、保留 2 项原规则 → 最可能收敛；**C1** 加第 3 项但保持 49.1% hard；**C3** 同时 3 项+60% hard（若 C2/C1 已成功则不跑 C3）。
- 候选成功/停止规则（预注册）：
  1. 每个候选 1600 步训练完，在 hard-val(seed303)/hard-test(seed202) 上算 full/逐层 easy/hard/all acc。
  2. **收敛** := test `full_acc ≥ 0.95` **且** `hard_acc ≥ 0.90`（同 5-06 harder 门槛）。
  3. **有深度梯度** := test `layer0_hard_acc < full_hard_acc − 1.0pp`（Lead 指定；同时报 layer0 all vs full all、逐层 hard 曲线，≥1pp 才算有梯度；不满足则记录“converged but layer0≈full/no depth gradient”）。
  4. **成功** := 收敛 且 有深度梯度。**第一个成功候选即停止后续候选**并进入 §4 主评估。
  5. 若候选“不收敛”或“收敛但无深度梯度”：记录该候选结果，继续下一个；**不调参/不改步数/不重跑同候选**。
  6. 三个都不成功 → 停止；记录 not_converged/no-gradient（不无限调参）；关键未决仍保留。
  7. 时间盒保护：若已用 GPU 时间接近 ~25min 或 wall 至 ~11:25 仍未成功，停止剩余候选，如实记录未跑项。

## 3. 训练/落盘
- 每个候选保存 checkpoint `exit_seqlvl_harder2_s0_{task}.pt`（新文件；不覆盖旧 ckpt）；训练日志每 100 步 loss；记录 train_seconds_shared（仅参考）、peak_alloc、最终 loss 均值末 50 步、逐层准确率。
- 脚本 `early_exit_seqlvl_harder2.py`；结果 `early_exit_seqlvl_harder2.json`（`candidates[task]`）+ `.log`；报告 `early_exit_seqlvl_harder2.md`。

## 4. 若成功候选存在：主评估（5-06 同协议；单 seed0 pilot）
数据：该任务 hard val seed303、test seed202（n=2000, T=64）；阈值只在 val 选；test 不参与阈值/温度。
1. **full/逐层**：test acc/easy/hard、逐层 easy/hard/all acc（验证深度梯度）、full ECE raw。
2. **序列级 `mean_conf`（主准则）**：val 选 τ*（候选=val 全部统计值；`val_acc ≥ full_val_acc − 0.5pp` 内 `avgL` 最小；并列更高 val acc、再更大 τ）；test 报 acc/easy/hard、质量损失 pp、avgL、退出层计数/比例；online `forward_seqlvl` vs offline 校验（exit match/acc 差/logit diff）。
3. **token 对照**：`forward_active_v2@0.5` test acc/easy/hard、loss、avgL_eval/all。
4. **ECE**：test 所选退出层 raw ECE/MCE/mean conf/mean acc（10 箱）；val 拟合单温度→test ECE/NLL；full ECE raw 参考。
5. **FLOPs**：`FlopCounterMode(display=False)` B=64 hard test 前 64 条：full（`forward_full_fast`）/token active_v2@.5/seqlvl@τ*；报 MFLOPs/seq、ratio、avgL_batch、exit 分布。
6. **1 个高 hard 分层（预注册）**：由于规则 hard 位置数每序列恒定（同 more.md），定义 `k0_hard` = 该序列 hard 位置的 layer0 错误数；**高 hard 分层 = `k0_hard` top25% 序列**（并列按 layer0 mean_conf 低、再按序列下标）；报该子集 n、平均 k0_hard、layer0 hard/all acc、seq test acc/loss/avgL/退出分布，以及其余 75% 对照；另报 top50% 作灵敏度。验证高 hard 子集是否仍保持质量/是否被推到更深层。
7. **OOD（次级，可选快速）**：test seeds 999/777 固定 τ* val-T：acc/loss/avgL/ECE。
8. **墙钟**：本次**不测**（共享 GPU；且 Lead 本轮只要求主评估+分层）；FLOPs 仅报，不宣称墙钟/转正；若后续要墙钟再等独占 slot。
9. 3 seeds：本轮只 seed0 pilot，不补 seeds1/2（时间盒；如 Lead 后续要求再做）。

## 5. 判定（预注册）
- **若某候选成功（收敛+有梯度）**：
  - “5-06 在已收敛的 mid-hard 新任务上仍成立” := seq test 质量损失 **≤0.5pp** 且 avgL **<10**（有可见早退）且 FLOPs ratio **<1**；报具体 avgL/FLOPs/loss 与相对 5-06（avgL 1.33、FLOPs −86.6%）的幅度。
  - “受限/不成立” := 质量损失 >0.5pp，或 avgL≈10（几乎无早退），或 FLOPs 无降低；如实报。
  - 高 hard 分层：报质量/avgL；若高 hard 子集质量显著差或 avgL≈10 而全局尚可，须指出分层风险。
  - 注意：本轮仅 **1 个 seed0**（不是 3 seeds）；结论为单 seed pilot 证据。
- **若 3 候选均不成功**：记录各 full/hard/层0 hard/是否收敛/是否有梯度；停止；**关键未决仍保留**（不宣称 5-06 外推成立或失败；不外推 4 项任务结论）。

## 6. 限制（写于运行前）
- 合成 toy/7.94M/T=64；仅 3 个预注册候选、单 seed0、各 1600 步；候选是手工 pattern（非架构/训练改动）；可能 C1/C2/C3 全不收敛或无梯度（则本轮无法回答关键未决）；不调步数/超参；评估 55 个位置、单 seed；共享 GPU→无墙钟；不重开 token-level 止损；不修改 5-06 主报告/既有 ckpt。

## 7. 结果（运行后追加）

_待运行（先写脚本并 CPU 小验证；GPU used≤11 时 1 进程顺序跑 C2→C1→C3）。_

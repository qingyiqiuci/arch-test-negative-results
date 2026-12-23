# 实验 5-06：序列级早退（sequence-level early exit）— 预注册 + 结果

> **预注册写定时间：2026-12-23 07:14 (+08:00)**，在本实验任何 GPU 运行之前。负责人：exit-runner（Lead 分配；`ROUND25_PLAN.md` 之外的 5-06 新项）。
> 性质：与 #5d/#5e 的 **token-level** 早退不同粒度：整条序列在某一层 exit head 的**序列级置信度**达到阈值即整序列输出该层 logits、跳过后续层。用现有 `exit_scaled_s{0,1,2}.pt`（7.94M，T=64，L=10，d=256，d_ff=1024，8 heads，每层 exit head），**不重训/不改权重**；阈值只在 val 选，test 只评估。输出 `early_exit_seqlvl.py/.json/.log` 与本文件；不改已有 #5d/#5e 文件。
> 背景：token-level active_v2 实测 FLOPs −64~−67%，但 wall-clock 慢 3–4×（per-token gather/scatter/小 batch 索引开销）；`GAP_AUDIT` 曾把“sequence-level/batch-level 早退”列为替代方向（当时未做，且备注本任务每序列含 easy+hard，序列级收益可能有限）。本实验检验：**在序列级粒度、整序列稠密批处理下，质量保持的同时能否真正省 FLOPs 与 wall-clock**。

## 1. 定义（预注册，写于运行前）

### 1.1 模型/数据
- 3 个现有 checkpoint `exit_scaled_s{0,1,2}.pt`（seed 0,1,2；#5d 训练，1600 步）。**3 seeds**。
- val = `gen_lm(2000, T=64, seed=303)`（held-out，E4 同一 val）；test = `gen_lm(2000, T=64, seed=202)`（与 #5d/#5e 相同 test）。train seed 101 不参与。
- 评估位置 `P={8,…,62}`（55 个 target positions；easy/hard 按 `early_exit.py` 的 i%2 规则：28 easy / 27 hard）。
- **序列级统计只用评估位置 P**：前缀位置 0..6 的 target `x[1..7]` 是随机初始 token、不可预测且不参与评估；把它们算进“整序列置信”会使任何层都无法早退（token-level 已见 7/63 位置必留到最后一层），不是部署者关心的评估目标。故“整序列置信”定义为“该层 exit head 对**被评估的所有 target positions** 的置信度统计”。（这是预注册的设计选择；**另报 `last_conf` = 最后一个评估位置 i=62 的置信度**，以及 `min_conf`、`margin_mean` 作为灵敏度，见下。）

### 1.2 序列级置信度准则（预注册）
设层 `l` 的 exit head 在位置 i 的 logits 为 `z_{l,b,i}`（`exit_heads[l](ln_f(h_l))`，与 `forward_full` 的 logits[l] 完全相同）；`conf_{l,b,i}=max_v softmax(z_{l,b,i})_v`，`margin_{l,b,i}=p_(1)-p_(2)`，`pe=P`。
- **主准则 `mean_conf`**：`s_{b,l} = mean_{i∈P} conf_{l,b,i}`（序列在评估位置上的平均置信度）。
- **预注册灵敏度准则（同阈值选择规则，仅作敏感性报告，不用来替换主准则结论）**：
  - `min_conf`：`s_{b,l} = min_{i∈P} conf_{l,b,i}`（所有评估位置都自信才退，最保守）；
  - `margin_mean`：`s_{b,l} = mean_{i∈P} margin_{l,b,i}`（top1−top2 margin 均值，与置信度同量纲 [0,1]）；
  - `last_conf`：`s_{b,l} = conf_{l,b,62}`（最后 token/位置 i=62 的置信度；Lead 提议选项之一）。
- **退出规则**：在层 `l=0..L-2`，若序列仍活跃且 `s_{b,l} ≥ τ` 则在该层退出：`logits_out[b,:,:]=z_{l,b,:,:}`、`exit_layer[b]=l`（1-based 层数 `L*=l+1`）；否则进入下一层；到 `l=L-1` 必退（输出 final head logits，完整深度，不丢质量）。→ 整序列只跑到 `l*` 层，后续层完全跳过；同一 batch 里活跃序列构成稠密子批，每层只对活跃序列做 dense attention/MLP（只按 sequence 维 gather rows，**无 per-token 索引/掩码**）。
- 离线等价：由 full forward 的每层 `logits[l]` 可精确算出任意 τ 下每个序列的 exit layer 与输出；在线实现 `forward_seqlvl` 必须与之一致（见 1.5）。

### 1.3 阈值选择（只用 val；预注册）
- 候选 τ：对每个准则，取 val 上所有 `s_{b,l}`（`l=0..L-2`, 所有序列）的**唯一值**作为候选（`≥` 规则下最优只需在这些断点取），再加一个大于 max 的值（所有序列走满 L 层）。
- **每 seed**：在 val 上，满足 `val_acc(τ) ≥ val_full_acc − 0.5pp` 的 τ 中，选 **val avgL(τ) 最小**者（avgL = mean over sequences of `exit_layer+1`）；并列时取 val acc 更高者，再并列取**更大 τ**（更保守）。记 `τ*_seed`。
- **pooled（3 seeds 共用规则）**：统计量先用三个 seed 各自的 val 统计；对候选 τ 取 3-seed 均值 `val_acc(τ)` 与 `avgL(τ)`；满足 `mean val acc ≥ mean val full acc − 0.5pp` 中取 `mean avgL` 最小（并列：更高 mean acc，再更大 τ）→ `τ*_pooled`。报告 pooled 的 test 指标，作为单一部署阈值的参考。
- `avgL` 用所有序列的层数平均（所有位置同层退出，无 eval/all 之分）；同时报 exit-layer 分布（各层退出序列数/比例）。

### 1.4 质量、ECE、成本口径
- **质量**：test 上 eval positions 的 acc / easy / hard（由 exit layer 的 logits 对全部 55 个位置 argmax）；对照 full（同模型最后一层 head）与 token-level `forward_active_v2@0.5`（质量已知：s0 .99964、s1 .99984、s2 1.000；E4/`early_exit_d_compile.json`）。
- **质量保持判据**：`test_acc ≥ full_test_acc − 0.5pp`（逐 seed 与 3-seed 均值均报；`quality_loss_pp = (full − seqlvl)*100`）。
- **ECE**：在 test eval positions 上，confidence = 所选 exit layer logits 的 `max softmax`；correct = argmax==gold；10 个等宽 [0,1] 箱、空箱跳过；`ECE=Σ(n_m/N)|acc_m−conf_m|`，另报 MCE、mean conf、mean acc、分箱表。主准则另做：val 上拟合单一温度 T（NLL 最小；≤20k 均匀子样本搜索 + golden、全量 NLL），应用到 test 报 ECE/NLL；其余准则只报 raw ECE。full 的 ECE 作参考（E4：~5e-5）。
- **FLOPs**：`FlopCounterMode(display=False)`（只计 matmul/SDPA；不计 elementwise/norm/softmax/exit 统计），对 test 前 64 条（B=64）：full=`forward_full_fast`（只 final head，公平 full 基线）；token=`forward_active_v2@0.5`；seqlvl=主准则在每 seed `τ*` 下的 `forward_seqlvl`；报 MFLOPs/seq、ratio、avgL、exit 分布。可另报 `min_conf` 的 FLOPs 作灵敏度（若时间）。
- **wall-clock**：B=1（128 seqs×1 rep）、B=32/128（1024 seqs×5 reps、交错、median、warmup 2；`time.perf_counter`+sync；同 `early_exit_more_common.bench_variants`）比较：`eager_full`、`eager_active_v2@0.5`（token 对照）、`seqlvl(mean_conf, τ*_seed)`；若可行与合法再包括 default `torch.compile(dynamic=True)` 的 `compiled_full`、`compiled_active_v2`、`compiled_seqlvl`（正确性门：logits max|Δ|≤1e-3、argmax≥.999、exit-layer 一致率≥.99、eval acc 差≤0.001；不过门/异常则记录并排除，不用于 best）。报每 seed 与 3-seed 均值、peak allocated memory。**计时需独占 GPU**（确认无其它 GPU 进程；Lead 短 slot）；共享 GPU 下的计时只标 `shared` 作参考、不作为“转正”依据。
- **在线实现校验**：`forward_seqlvl` 与离线 full-layer 模拟在 val/test（2000 条）上逐序列比较 exit_layer（要求 100% 一致）和 logits（max|Δ|≤1e-5；层内计算完全相同）；并验证 `τ>max` 时退化为 full。所有不匹配记录为 bug/失败，不进入结论。

## 2. 假设与判定（预注册）
- **H_seq**：在 3 个现有 7.94M checkpoint 上，存在 val-selected `τ*`（主准则 `mean_conf`）使 test acc 保持在 full −0.5pp 内、同时 avgL 明显 <10（s1/s2 预计可接近 1 层；s0 预计 1–2 层，因 layer0 硬规则仅 .283、layer1+ 约 1.0），从而 FLOPs 与 wall-clock（B=1/32/128）都低于 full；与 token-level active_v2（FLOPs 降但墙钟慢 3–4×）形成对照。
- **H0**：没有质量保持的 `τ*` 能降低 avgL/成本，或 wall-clock 仍不优于 best full。
- **判定规则**：
  - “质量保持” = 每 seed test acc ≥ full −0.5pp（并报均值/差值）；
  - “省算力” = FlopCounterMode 的 seqlvl/full ratio <1 且 avgL <10（逐 seed）；
  - **“墙钟转正/省时” = 在独占计时下，主准则 `mean_conf` 的 best seqlvl（eager/compiled 中合法且正确性过门）在某个 B∈{1,32,128} 上对 3/3 seeds 都严格快于 best full（eager_full/compiled_full 中合法者的最小 ms/seq，speedup>1.0）**，且该配置质量保持。若仅 1–2 seeds 快或 speedup 在 0.95–1.05 噪声区：记“部分/不稳定”，不宣称稳赢；若 <1：记负结果。计时共享/被污染时只作参考，不作转正依据。
  - 与 token 对照：同时报 `best_seqlvl` vs `eager_active_v2` 与 `best full` 的比值；若 seqlvl 快于 full 而 token active 仍慢于 full → 记录“**粒度效应**（序列级稠密批处理去掉 per-token 开销）在本 toy 成立，但仅限本实现/本任务/本规模”，不推翻 token-level 止损，不外推真实 LLM（真实任务里序列级要等最慢 token，收益可能消失）。
- **诚实负结果**：若 s0 因 layer0 硬规则不准而只能退到 layer1/更深、或 `min_conf` 等更保守准则 avgL 不降，如实报；若 compiled/计时失败如实记录；不调阈值以外参数、不 cherry-pick 准则（主准则固定 `mean_conf`）。

## 3. 限制（写于运行前）
- 合成 toy pattern 任务、T=64、7.94M、1600 步 checkpoint；仅 55 个评估位置；序列级统计排除 7 个随机前缀位置（见 1.1）；val/test 同分布（seed 303/202）；3 seeds；ECE 在近饱和准确率上仅诊断；墙钟依赖实现与硬件（RTX 5080 + torch 2.9.1+cu128；计时独占）；compiled seqlvl 可能因 data-dependent active batch 形状 graph-break/失败，失败则如实报、以 eager 为主；不声称真实 LLM 或 token-level 结论改变。
- 显存：模型 ~30MB，分析/计时峰值 ≪1GB；运行前检查 `nvidia-smi used ≤10–12GB`；不与 E2 大训练叠加；计时等 Lead 短 slot。

## 4. 结果（运行后追加）

### 4.1 分析结果（val 阈值选择 + test 质量/ECE + 在线校验；**共享 GPU**，不含墙钟）— 2026-12-23 07:15–07:19

> 运行：`early_exit_seqlvl.py --stage analyze --device cuda --eval_bs 100 --out early_exit_seqlvl.json`；3 seeds 全跑完。共享 GPU（RL/latent 等同时运行，~10.4–10.8GB / 84%），但本阶段只有确定性质量/ECE 与 numpy 阈值扫描，**不受共享负载影响**；墙钟计时见 §4.2（等独占短 slot）。输出 `early_exit_seqlvl.json` / `early_exit_seqlvl.log`；CPU 小验证 `early_exit_seqlvl_smoke.json/.log`（s0、24 seqs，mean_conf val/test acc 1.0、avgL 2.0/2.17）。

**在线实现校验（`forward_seqlvl` dense active sub-batch vs offline full-layer 模拟）**
- exit-layer 一致率 **1.000（3 seeds 均 0 mismatch）**；logits max|Δ| = **0.0 / 0.0 / 3.81e-6**（≤预注册 1e-5）；eval acc 差 ≤6e-8；在线/离线 avgL 差 ≤4e-8。→ 实现在线路径与数学定义一致。
- 实现备注（诚实记录）：首次用 `eval_bs=256` 时 s0 有 **7/2000** 序列在阈值边界翻转（在线 54 个位置 vs 离线 55 个位置的 bug：`forward_seqlvl` 里 `pe` 误写为 `arange(8,T-1)`，T=63 时漏掉最后评估位置 i=62；已修为 `arange(8,T)` 即 8..62）。修复后在线与离线完全一致；`eval_bs=100` 与离线 `full_bs=100` 同批时 logits 逐位相等（s2 在 layer1 有 2 条活跃子批差异 → 3.8e-6）。旧日志存档 `early_exit_seqlvl_analyze_run1.log` / `_run2_bug.log` / `_run3_evalbs256.log`。

**主准则 `mean_conf`（mean over 55 eval positions of max softmax at exit head）逐 seed 结果**

| seed | τ* (val) | val acc / avgL | test acc | 质量损失 | test easy / hard | test avgL | 退出层分布（layer0..9） | test ECE raw | val-T 后 ECE | val 拟合 T | test NLL raw→val-T | 在线校验 |
|:--:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---|---|
| 0 | 0.681720 | .99503 / 1.984 | **.99653** | **+0.347pp** | 1.0000 / .9929 | **1.989** | 22 / 1978 / 0…（1.1% 在 L0，98.9% 在 L1） | 0.00097 | 0.00041 | 0.6665 | 0.00815 → 0.00750 | exit 1.0；Δlogit 0.0 |
| 1 | 0.975531 | .99979 / 1.000 | **.99979** | **+0.021pp** | 1.0000 / .9996 | **1.000** | 2000 / 0 / 0…（全部 L0） | 0.00573 | 0.000053 | 0.1888 | 0.00638 → 0.00051 | exit 1.0；Δlogit 0.0 |
| 2 | 0.992994 | 1.00000 / 1.000 | **1.00000** | **0.000pp** | 1.0000 / 1.0000 | **1.001** | 1998 / 2 / 0…（99.9% L0） | 0.00206 | 0.0 | 0.050* | 0.00207 → 0.0 | exit 1.0；Δlogit 3.8e-6 |
| **均值** | — | .99827 / 1.328 | **.99877** | **+0.123pp** | 1.0000 / .9975 | **1.330** | — | **0.00292** | **0.000154** | — | — | — |

（`*` s2 温度命中搜索下界 0.05；full 参考：3 seeds test acc 1.000，full ECE 约 5.4e-5（E4），full avgL=10。均值 ECE 为 3 seeds 均值。）

**pooled（3 seeds 共用 τ*，均值口径）**：`mean_conf` τ*_pooled = **0.669243**；val acc .99504 / avgL 1.318；test acc **.99522**（质量损失 **+0.478pp** ≤0.5pp，仅均值口径）/ avgL **1.319**；ECE raw .00302 → val-T .00027。**逐 seed 看 pooled τ 对 s0 不达标**：s0 val .98534 / test acc .98585（**−1.414pp**，>0.5pp），s1 +.021pp、s2 0；故 pooled 均值过线靠 s1/s2，部署应按 per-seed τ*（或更保守阈值）。完整 `per_seed` 见 JSON `pooled.per_criterion.mean_conf.per_seed`。

**预注册灵敏度准则（同一 val 规则；仅敏感性，不替换主准则结论）**

| 准则 | s0: τ* / test loss / test avgL | s1: loss / avgL | s2: loss / avgL | pooled: τ* / mean loss / mean avgL | 质量保持（≤0.5pp）？ |
|---|---|---|---|---|---|
| **mean_conf（主）** | .681720 / +.347pp / 1.989 | +.021pp / 1.000 | 0 / 1.001 | .669243 / +.478pp / 1.319 | s0/s1/s2 均过；pooled 均值过（s0 单独 −1.41pp） |
| min_conf | .218462 / +.325pp / 1.991 | +.021pp / 1.000 | 0 / 1.000 | .216752 / +.389pp / 1.323 | 均过（pooled s0 需查 JSON；均值过） |
| margin_mean | .592185 / +.317pp / 1.990 | +.021pp / 1.000 | 0 / 1.000 | .575503 / +.479pp / 1.319 | s0/s1/s2 均过 |
| last_conf | .999955 / **+.605pp** / 2.510 | +.021pp / 1.000 | 0 / 1.000 | .999951 / **+.577pp** / 1.833 | **s0 与 pooled 不达标**（最后 token 是 easy 位置，无法代表 hard 规则难度）；avgL 也更深 |

**分析阶段结论（质量/ECE 部分）**
- **主准则 `mean_conf` 质量保持**：per-seed τ* 下 3 seeds test 质量损失 +0.347 / +0.021 / 0.000pp（均值 +0.123pp，均 ≤0.5pp）；avgL 从 10 层降到 **1.989 / 1.000 / 1.001**（均值 **1.330**，即平均只跑 ~1.3 层）。3 seeds 全过质量判据。
- 机制符合预期：s1/s2 的 layer0 exit head 已足够准（全序列/几乎全序列在 **layer0** 退出）；s0 的 layer0 硬规则仅 .283（layer0 全序列准确率 .648），val 阈值自动把 98.9% 序列推到 **layer1**（layer1+ 已 100%），只有 22 条（1.1%）在 layer0 退出 → s0 平均 1.989 层，质量损失仅 .347pp。
- **ECE**：test raw ECE = .00097/.00573/.00206（均值 .00292）；val 单温度后 .00041/.000053/0 → 均值 .000154。s1 的 layer0 退出置信度略 under-confident（raw ECE .0057），s0 在 layer0/1 退出后 raw ECE 仅 .001。full 的 ECE ~5e-5；序列级 ECE 仍很小但大于 full（因部分序列在 layer0/1 退出）。在近饱和任务上仅诊断。
- **`last_conf` 负结果**：用最后一个评估位置（i=62，easy 规则）的置信度做序列准则，s0 会放出错误 hard 预测且 avgL 更深（2.51），test loss +.605pp 超 0.5pp；pooled +.577pp 也超。→ “last token 置信” 不适合本任务；预注册主准则 `mean_conf` 及 `min_conf`/`margin_mean` 均可保持质量。
- **FLOPs / wall-clock 在本节（§4.1）写定时尚未测**：随后已在 Lead 独占短 slot 完成 `--stage bench --resume`，结果见 §4.2–§4.3（FLOPs −79.9%/−90.0%/−90.0%；wall-clock 3/3 seeds 在 B=1/32/128 全快于 best full，均值 1.632×/1.841×/3.601×；转正/判定见 §4.3）。

### 4.2 独占短 slot 结果（FLOPs + wall-clock B=1/32/128 + compiled；2026-12-23 07:52:53–07:53:1x；**本文件最终判定依据**）

> 环境：RTX 5080 16GB，**独占**（跑前 `nvidia-smi` 891 MiB / 0–1% / 无 python 进程；Lead 放行短 slot）；脚本 `early_exit_seqlvl.py --stage bench --resume --device cuda --eval_bs 100`，输出写回 `early_exit_seqlvl.json` / `early_exit_seqlvl.log`（bench 约 20 s；随后同一 slot 跑 C4 E1 复测约 70 s，总计 2min10s）。

**1) FLOPs（`FlopCounterMode`，B=64，T=63 input；只计 matmul/SDPA；thr=0.5 token / per-seed τ* seqlvl）**

| 变体 | s0 MFLOPs/seq | s1 | s2 | 均值 / 相对 full |
|---|---:|---:|---:|---:|
| full（`forward_full_fast`，只 final head） | 1031.87 | 1031.87 | 1031.87 | 1031.87 / 1.000 |
| token-level `active_v2@0.5` | 375.50 | 339.08 | 339.08 | 351.22 / **0.340**（−66.0%） |
| **sequence-level `seqlvl(mean_conf, τ*)`** | **206.95** | **103.48** | **103.48** | **137.97 / 0.134（−86.6%）** |
| seqlvl / full | .201 | .100 | .100 | **.134** |
| seqlvl 省 FLOPs | −79.9% | −90.0% | −90.0% | **−86.6%** |
| avgL（B=64 batch 实际） | 2.00 | 1.00 | 1.00 | 1.33 |

（token active_v2 的 FLOPs 与 #5d 记录一致：375.5/339.1；seqlvl 的 B=64 batch 分布：s0 64/64 条均在 layer1 退出（22+1978 on test 的 1.1%/98.9% 结构在 64 条上正好全在 layer1），s1/s2 全在 layer0。）

**2) 墙钟（独占；ms/seq；每格 = 3 seeds 值 / 3-seed 均值；1024 seqs×5 reps for B32/128，128 seqs×1 rep for B1；median of reps，交错）**

| 变体 | B=1（s0/s1/s2；均值） | B=32（s0/s1/s2；均值） | B=128（s0/s1/s2；均值） |
|---|---|---|---|
| eager_full | 3.8118 / 3.5292 / 2.9369；**3.426** | .1050 / .0840 / .0799；.0897 | .0485 / .0487 / .0487；.0486 |
| compiled_full（default dynamic=True） | 1.7200 / 1.7281 / 1.7559；**1.735** | .0603 / .0606 / .0606；**0.0605** | .0412 / .0413 / .0413；**0.0413** |
| eager_active_v2（token@.5） | 10.331 / 10.804 / 10.344；10.493 | .4655 / .3594 / .3604；.3951 | .1581 / .1400 / .1526；.1502 |
| compiled_active_v2（token） | 11.665 / 12.193 / 11.680；11.846 | .5028 / .5013 / .5009；.5017 | .1584 / .1403 / .1531；.1506 |
| eager seqlvl（τ*_seed） | **1.4325 / 0.9294 / 0.9565；1.106** | .0567 / .0278 / .0292；.0379 | .0167 / .0094 / .0114；.0125 |
| compiled_seqlvl（default dynamic=True，τ*_seed） | 1.7792 / 1.0213 / 1.0469；1.283 | .0475 / .0387 / .0572；.0478 | **.0159 / .0091 / .0112；.0121** |

**3) best seqlvl vs best full（best = 该 seed 该 B 所有合法变体最小中位数；best full 均为 compiled_full；best seqlvl 逐 seed/B：B1 均 eager seqlvl；B32 s0 compiled_seqlvl、s1/s2 eager seqlvl；B128 均 compiled_seqlvl）**

| B | s0 speedup | s1 | s2 | 均值 [min–max] | 3/3 seeds >1？ | token active（eager/compiled 最优）vs best full：s0/s1/s2（均值） |
|---|---:|---:|---:|---:|---|---|
| **B=1** | **1.201×** | **1.859×** | **1.836×** | **1.632× [1.201–1.859]** | **是** | 0.166 / 0.160 / 0.170（**0.165×**，慢 ~6×） |
| **B=32** | **1.269×** | **2.181×** | **2.074×** | **1.841× [1.269–2.181]** | **是** | 0.130 / 0.169 / 0.168（**0.155×**，慢 ~6.4×） |
| **B=128** | **2.594×** | **4.534×** | **3.675×** | **3.601× [2.594–4.534]** | **是** | 0.261 / 0.295 / 0.270（**0.275×**，慢 ~3.6×） |

- **eager full / best seqlvl（保守看，忽略 compiled full 更快）**：B1 2.66/3.80/3.07×、B32 1.85/3.02/2.74×、B128 2.91/5.17/4.25×（同样全部 >1）。
- **compiled 正确性门**：`compiled_full` / `compiled_active_v2` / `compiled_seqlvl` 全部编译成功且 **valid**。compiled_full 对 eager_full max|Δ| = 2.17e-5/1.63e-5/5.48e-6，argmax 一致率 1.0、acc 一致；compiled_active_v2 对 eager max|Δ| = 4.39e-5/3.05e-5/1.24e-5、exit-layer 1.0、acc 一致；compiled_seqlvl 对 eager seqlvl max|Δ| = 6.44e-5/2.19e-5/1.55e-5、exit-layer 1.0、acc 一致。首次 seed 编译耗时：compiled_full 4.15 s、compiled_active_v2 1.11 s、compiled_seqlvl 3.79 s；s1/s2 均命中缓存（≤0.04 s）。→ 序列级早退**compiled 也可用**（default `torch.compile(dynamic=True)`），不是只靠 eager。
- **峰值显存（`max_memory_allocated`，MiB，每 rep reset 后 max）**：B1：eager_full 44.2 / seqlvl 44.2 / compiled_seqlvl 44.0 / token active_v2 56.3；B32：eager_full 63.5 / seqlvl 63.6 / compiled_seqlvl 57.4–57.5 / token active_v2 443.6；B128：eager_full 122.3 / seqlvl 122.9 / compiled_seqlvl 99.5–99.8 / token active_v2 **1642.6**（seqlvl 峰值 ≈ full，token active 为 full 的 ~13×）。序列级只按 sequence-row gather 稠密子批，不物化 per-token K/V/索引大缓冲。

### 4.3 判定（预注册规则）

- **质量保持（3/3 seeds）**：test acc .99653/.99979/1.00000，损失 **+0.347pp / +0.021pp / 0.000pp**（均 ≤0.5pp；均值 +0.123pp）；avgL **1.989 / 1.000 / 1.001**（full=10 层）。**通过**。
- **省 FLOPs（3/3 seeds）**：seqlvl/full = **0.201 / 0.100 / 0.100**（−79.9%/−90.0%），比 token-level（0.364/0.329/0.329，−63.6%/−67.1%）省得更多（因整层跳过、无 per-token 动画；s1/s2 全在 layer0 退出 = 只算 embed+layer0+exit head）。**通过**。
- **省墙钟 / 转正（独占）**：主准则 `mean_conf` 的 best seqlvl 在 **B=1、B=32、B=128 三个 B 上 3/3 seeds 全部严格快于 best full**（含 compiled_full 作为 best full）：speedup 均值 **1.632× / 1.841× / 3.601×**（min 1.201/1.269/2.594）；**通过**（H_seq 成立，H0 拒绝）。
- 与 token-level active_v2 对照：同样 3 seeds，token active 在 B1/32/128 仅 **0.155–0.275×** best full（慢 3.6–6.4×），且峰值显存 13× full、FLOPs 只 −64~−67%；seq-level 则 **1.63–3.60× 快于 full**、峰值显存 ≈ full、FLOPs −80~−90%。→ **粒度效应明确**：在本 toy/本实现下，序列级整层跳过 + 稠密活跃子批把“FLOPs 真降”兑现成了 wall-clock 与显存收益；token-level 的 per-token 索引/物化开销被避开。**token-level 的止损结论不变（它仍是慢的）**；本条只支持序列级路线在本 toy 上成立。
- **适用边界（必须同时报告，不能外推 LLM）**：
  1. 质量收益集中在 **layer0→layer1 悬崖**：s1/s2 的 layer0 exit head 已 ≥.9998/1.0，整序列 100%/99.9% 在 layer0 退出（avgL≈1.0）；s0 的 layer0 hard 仅 .283，被 val 阈值推到 layer1（98.9%），avgL 1.99。也就是说本任务上“序列级早退”实质是“**layer0 足够可信就 1 层，否则 2 层**”，后面 8 层几乎从不使用（无序列在 layer≥2 退出）；它**没有**检验“深层逐步退出”的收益，也不代表真实 LLM 的中间层已能答对整条序列——真实任务中每序列常含多个难 token，序列级要等最慢 token，早退触发率与收益会显著下降。
  2. 合成 pattern 任务、T=64、7.94M、3 个现有 1600 步 checkpoint；评估位置 P=8..62（55 个；序列统计排除了 7 个随机前缀 target，见 §1.1）；val/test 同分布；3 seeds。
  3. **pooled τ*=0.66924** 时均值 loss +.478pp ≤0.5pp，但 **s0 单独 −1.414pp 不达标**（s1 +.021、s2 0）→ 应使用 per-seed τ*（0.68172/0.97553/0.99299）；未做逐任务自适应阈值之外的选择。
  4. `last_conf` 准则在本任务**失败**（s0 +.605pp > .5pp、avgL 2.51；pooled +.577pp）；`min_conf`（s0 +.325pp/1.991）与 `margin_mean`（s0 +.317pp/1.990）通过且与主准则同量级——主准则不是唯一可行，但 `last_conf` 不能用（最后位置是 easy）。
  5. 计时为独占 RTX 5080 + torch 2.9.1/cu128；compiled 为 default dynamic=True（没用 reduce-overhead；E1/C4 已示 reduce-overhead 对 token active 无益）；无 CUDA graph for seqlvl。B=1/32/128；B1 用 128 seqs×1 rep（方差较大：B1 speedup s0 仅 1.20×，s1/s2 1.84–1.86×）；B32/128 用 1024×5 reps。未测更大 batch/更长生成/真实 LLM。
  6. ECE 在近饱和任务上仅诊断（raw .00097–.00573、val 温度后 ≤.00041；full ~5e-5）。

### 4.4 文件

- 预注册+报告：`early_exit_seqlvl.md`；脚本：`early_exit_seqlvl.py`；结果：`early_exit_seqlvl.json`（analysis + bench + summary）、`early_exit_seqlvl.log`（analysis 与 bench 追加）；CPU 小验证：`early_exit_seqlvl_smoke.json/.log`；分析阶段存档：`early_exit_seqlvl_analyze_run1.log`（eval_bs=256 边界翻转版本）、`_run2_bug.log`、`_run3_evalbs256.log`。
- 相关但不属于本实验：C4 reduce-overhead 绕过/E1 R25 见 `early_exit_more.md` §5 C4 补充与 `early_exit_more_graph_r25.json/.log`。
- 未修改任何已有 checkpoint/报告/脚本（只新增 `early_exit_seqlvl*`；`early_exit_more_graph.py` 增加可选 patch env，默认行为不变）。

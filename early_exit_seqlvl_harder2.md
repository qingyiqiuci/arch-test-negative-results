# 5-06 harder2：可收敛的 mid-hard 新任务 `hard3_50` — 3-seed 确认性结果

> **状态（2026-12-23 12:10 完成，含墙钟）**：预注册 [early_exit_seqlvl_harder2_prereg.md](early_exit_seqlvl_harder2_prereg.md)（10:58，先于运行）；11:04 启动 C2 `hard2_60` → 收敛但无梯度 → 自动继续 C1 `hard3_50` → **success（收敛+layer0 梯度）**、按预注册**停止候选搜索**（C3 `hard3_60` 未跑），11:07 完成 s0 eval；按 Lead 指示 **11:08–11:11 只对 `hard3_50` 补 seeds1、2**（同配方/1600 步/同 OOD+分层 eval，未改协议）。**3/3 seeds 收敛且有深度梯度；质量判定：部分成立/边界（2/3 seeds seq loss ≤0.5pp；s2 +.577pp 超线；OOD 2/3；high-hard top25 2/3；token 1/3）。** 另于 Lead 的 quiet slot **12:08:14–12:09:34（~80s，独占）**完成 3-seed 短墙钟 bench（`early_exit_seqlvl_harder2_bench.json/.log`；跑前/跑后 used 380MiB、python=0）：**墙钟只在 s1（avgL 2.02、loss +.419pp）逐 B 快于 best full（B1 1.18× / B32 1.15× / B128 1.86×）；s0（avgL 6.27、loss +.495）三个 B 全慢（0.52×/0.29×/0.67×）；s2（avgL 2.53、loss +.577 超线）混合（1.04×/0.66×/1.33×）；3-seed 均值 0.92×/0.70×/1.29×，all>1=False。** 详见 §4B。无我方 GPU 进程（12:09:56 used 380MiB、python=0）。
> 文件：本报告；脚本 `early_exit_seqlvl_harder2.py`；JSON `early_exit_seqlvl_harder2.json`（`candidates_by_seed`/`evals`/`summary_3seed`）；日志 `early_exit_seqlvl_harder2.log`；checkpoint `exit_seqlvl_harder2_s{0,1,2}_hard3_50.pt`、`exit_seqlvl_harder2_s0_hard2_60.pt`；CPU 烟测 `early_exit_seqlvl_harder2_smoke.*`（仅代码验证）。
> **总耗时/资源**：GPU 约 11:04–11:11（~7min）：「C2 86.6s + C1 s0 68.9s + s0 eval ~10s + s1 69.6s + eval + s2 69.9s + eval」，总 GPU 训练 ≈ 295s ≈5min（远低于 30min 预算）；共享负载；墙钟 bench 于 12:08–12:09 独占补测（见 §4B）；显存启动时短暂 ~14.6GiB（weak s1 等仍在，<15.5GiB 安全），随后 12.5→10.0GB，无 OOM。

## 1. 预注册问题与设计（详见 prereg；未改）
- **关键未决**：5-06 的序列级早退在“layer0 不足、需更深、且**已收敛**”的更难任务上是否成立？此前 4 项/74.5%-hard 1600 与 12000 步均 not_converged（full .797/hard .728，各层同质）→ 不能回答。本次在现有 pattern 生成器上找 **可收敛 mid-hard 新任务**（非调旧参），成功条件：
  - **收敛**：test `full_acc ≥ .95` 且 `hard_acc ≥ .90`；
  - **有深度梯度**：`layer0_hard < full_hard − 1.0pp`；
  - 成功 = 收敛 ∧ 梯度；第一个成功即停候选；每候选 7.94M seed0、1600 步（与 5-06 同训练配方）；**不调参/不延步**。
- **候选**（easy 一律 `(x[i]+1)%10`；T=64；train seed101 n=30000；val seed303/test seed202 n=2000；评估 P=8..62）：
  - **C2 `hard2_60`**：hard 位置 `i%5∈{0,1,2}`（33/55=**60.0%** hard）；2 项规则 `(x[i-5]+x[i-7])%10`；
  - **C1 `hard3_50`**：hard 位置奇数（27/55=**49.09%** hard）；**3 项规则** `(x[i-3]+x[i-5]+x[i-7])%10`；
  - **C3 `hard3_60`**：hard 位置 `i%5∈{0,1,2}`（60.0%）；3 项规则（C1 成功后未跑）。
- 成功后的主评估：5-06 同协议（val 选 `mean_conf` τ*：min avgL s.t. val acc≥full−0.5pp；test seed202）；seq acc/easy/hard/loss/avgL/退出分布；token `active_v2@0.5`；ECE raw+val-T；FLOPs B=64；**高 hard 分层 = layer0 hard 错误数 `k0_hard` top25%/top50%**（规则 hard 数每序列恒定，沿用 more.md 的模型难度分层）；OOD test seeds 999/777（固定 τ*、val-T）；**无墙钟**（共享，本轮未要求；FLOPs 仅报）。

## 2. 候选筛选（seed0，1600 步各；`candidates_by_seed.s0`）

| 候选 | 任务 | hard 位置/占比 | 训练(s) | 末50 loss | full acc | easy | hard | layer0 hard | layer0→full hard 差 | 逐层 hard（L0→L9） | 收敛? | 梯度? | 结果 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| C2 | `hard2_60` | i%5∈{0,1,2} / 60.0% | 86.6 | .3844 | **1.00000** | 1.0 | 1.0000 | .99992 | **0.008pp** | .9999,1.0,… | 是 | **否** | 无深度梯度，继续 C1 |
| **C1** | **`hard3_50`** | **奇数 / 49.09%** | **68.9** | **.4687** | **.98886** | 1.0 | **.97731** | **.93446** | **4.285pp** | .934→.950→.951→.952→.955→.959→.966→.971→.975→.977 | **是** | **是** | **SUCCESS** |
| C3 | `hard3_60` | i%5∈{0,1,2} / 60.0% | — | — | — | — | — | — | — | — | — | — | **未跑**（C1 成功后按预注册停止） |

- **C2 对照**：把 2 项原 hard 规则的比例提到 60% 仍可轻松收敛（full/hard 1.0），但 **layer0 hard .99992 ≈ full**（差 .008pp）→ 无深度梯度；说明“只增加 hard 比例”不能让 layer0 不足。
- **C1 成功**：3 项组合（lags 3,5,7）在相同 49.09% hard 位置下仍可学（full .989/hard .977），但 **layer0 hard .9345 比 full 低 4.29pp**，逐层 hard 单调升到 .977 → 既有收敛又有真实深度梯度。**C3 未跑**。

## 3. 3-seed 训练/深度梯度（`hard3_50`；seeds 0,1,2 同配方/1600 步，新鲜训练）

| seed | 训练(s，共享) | 末50 loss | full acc | easy | hard | layer0 hard | layer0 all | **layer0→full hard gap** | 收敛? | 梯度? |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **s0（pilot）** | 68.9 | .4687 | **.98886** | 1.0 | **.97731** | .93446 | .96783 | **+4.285pp** | 是 | 是 |
| **s1（confirm）** | 69.6 | .5046 | **.97505** | 1.0 | **.94919** | .79198 | .89788 | **+15.720pp** | 是 | 是 |
| **s2（confirm）** | 69.9 | .5235 | **.97299** | 1.0 | **.94498** | .89917 | .95045 | **+4.581pp** | 是 | 是 |
| **均值** | — | — | **.97897** | 1.0 | **.95716** | **.87520** | .93872 | **+8.196pp** | **3/3** | **3/3** |

- 逐层 hard 曲线：
  - s0: [.934, .950, .951, .952, .955, .959, .966, .971, .975, **.977**] —— 层1 已 .950，但距 full .977 仍 2.7pp，故序列级要等很深（avgL 6.27）。
  - s1: [**.792**, .940, .942, .944, .944, .944, .945, .947, .948, **.949**] —— 层1 一步跳到 .940，距 full 仅 0.9pp → 序列级可多在层1 退出（avgL 2.02）。
  - s2: [**.899**, .926, .936, .939, .940, .940, .940, .942, .943, **.945**] —— 层1 距 full 1.9pp；层2 仍 .936 → avgL 2.53，但质量损失超线（见 §4）。
- → **3/3 种子都收敛且 layer0 有 4.3–15.7pp 深度梯度**；但层1+ 逼近 full 的速度差异大（s1 最快、s0 最慢），这直接决定序列级 avgL/FLOPs 与质量余量。

## 4. 主评估（3-seed；val seed303 选 τ*；test seed202 n=2000；**质量/FLOPs 在下；独占墙钟 bench 见 §4B**）

| seed | τ* | seq acc | easy | hard | **seq loss** | ≤0.5pp? | **avgL** | 退出分布 L0/L1/L2/L3/L4/L5/L6/L7/L8/L9 | **FLOPs seq/full** |
|---:|---:|---:|---:|---:|---:|---|---:|---|---:|
| s0 | .97907 | .98392 | 1.0 | .96724 | **+.495pp** | 是（**边界**） | **6.269** | 0/272/150/92/170/161/383/389/264/119 | **.6456**（−35.4%） |
| s1 | .94908 | .97086 | 1.0 | .94067 | **+.419pp** | 是 | **2.018** | 0/1965/33/2/0/0/0/0/0/0 | **.2006**（−79.9%） |
| s2 | .94992 | .96722 | 1.0 | .93322 | **+.577pp** | **否（超线）** | **2.530** | 23/1019/845/101/11/1/0/0/0/0 | **.2585**（−74.1%） |
| **均值** | — | **.97400** | 1.0 | **.94704** | **+.497pp** | **2/3 过** | **3.606** | — | **.3682（−63.2%）** |
| 范围 | — | .967–.984 | — | .933–.967 | +.419~+.577 | — | 2.018–6.269 | — | .201–.646 |

- **质量**：**2/3 seeds ≤0.5pp**（s0 +.495 在边界；s1 +.419 过）；**s2 +.577pp 超线**；均值 +.497pp 恰在门槛。→ **不是稳定的 3/3 保持，而是“部分成立/边界”**。
- **avgL/FLOPs 收益**：avgL 2.02–6.27（均值 3.61，vs 5-06 原任务 1.33）；FLOPs 节省 −35.4%~−79.9%（均值 −63.2%，vs 原 −86.6%）。收益**仍有**（所有 seed avgL<10、FLOPs ratio<1），但幅度显著小于原任务且 seed 方差大；s0 需等 6.27 层才把 loss 控制在 .495pp。
- **token 对照 `active_v2@0.5`**：acc .97495/.97125/.96514；hard .94896/.94144/.92906；**loss +1.392 / +0.380 / +0.785pp**（仅 s1 过 .5；2/3 失败；均值 +.852pp）；avgL 1.224/1.414/1.375；FLOPs .358/.371/.368（均值 .366，−63.4%）。→ token 级早退在此更难任务上**质量普遍失守**（除 s1 边界），序列级等待换质量的方向成立；但序列级在 s2 也未守住 .5pp。
- **ECE（所选退出层，test）**：raw → val-T：s0 .00371→.00276（T=.808）、s1 .01122→.00624（T=.588）、s2 .01443→.00870（T=.546）；均值 raw .00979 → valT .00590；MCE raw .136/.342/.326 → valT .099/.225/.209；NLL s0 .03987→.03885、s1 .07218→.06597、s2 .08625→.07820。full raw ECE：s0 .00142、s1 .00152、s2 .00089。→ 序列级 ECE 比原任务差（s1/s2 raw .011–.014），温度缩放可降约 40–45%，但不能消除；s1/s2 退出层置信度校准差（mean conf .963/.957 vs mean acc .971/.967，欠置信），s0 raw 最好（.0037）。
- **online 校验**：exit-layer match **1.0**（3/3 seeds，0 mismatch）；logits max|Δ| s0 1.43e-5、s1 3.81e-6、s2 1.34e-5（>1e-5 容差但 0 mismatch、acc 差 0，记录为数值容差；来自活跃子批 vs 全批 FP 差）。

## 4B. 短独占墙钟 bench（3 seeds；`early_exit_seqlvl_harder2_bench.json/.log`）

**运行**：Lead 的 quiet slot（12:06:46 起）；runner 门禁 12:08:14 实测 **used 380MiB / python_count 0** → 运行 12:08:14–12:09:34（**~80s**）；跑后 12:09:34 **used 380MiB / python=0**；exit 0。顺序 **s1 → s0 → s2**（优先 s1/s0）。每 seed 用其 val-选 τ*；B=1：n=128×3 reps；B=32/128：n=1024×5 reps；**warmup=2**；交错 median（`bench_variants`）；变体：`eager_full`、`compiled_full`、`eager_active_v2@.5`、`compiled_active_v2`、`eager_seqlvl`、`compiled_seqlvl`（default `torch.compile(dynamic=True)`）；**正确性门同 5-06**：logits max|Δ|≤1e-3、argmax≥.999、exit-layer match≥.99（active/seqlvl）、acc 差≤.001；不过门剔除并记录。
- **全部编译成功且过门（0 剔除）**：s1 首次编译 full 4.517s / active 1.140s / seqlvl 1.432s；s0/s2 命缓存 ≤0.044s。compiled vs eager max|Δ|：full 1.55e-5 / 1.43e-5 / 3.19e-5（s1/s0/s2）；active 1.26e-5 / 1.48e-5 / 7.24e-5；seqlvl 1.24e-5 / 1.29e-5 / 2.03e-5；argmax 一致率 1.0；active/seqlvl exit-match **1.0**；acc 差 0。

| seed（avgL / seq loss / FLOPs ratio） | B | best full（compiled_full, ms） | best seqlvl（name, ms） | **seqlvl speedup vs best full** | eager_full/seqlvl | token active speedup | 峰值 alloc（seqlvl / full，MiB） |
|---|---:|---:|---|---:|---:|---:|---|
| **s1** (2.018 / +.419pp / .201) | 1 | 1.7101 | eager_seqlvl 1.4458 | **1.183×** | 2.002× | 0.164× | 42.0 / 42.0 |
| | 32 | .0603 | eager_seqlvl .0524 | **1.150×** | 1.522× | 0.166× | 61.2 / 61.1 |
| | 128 | .0412 | eager_seqlvl .0221 | **1.863×** | 2.185× | 0.248× | 121.7 / 121.1 |
| **s0** (6.269 / +.495pp / .646) | 1 | 1.7272 | compiled_seqlvl 3.3393 | **0.517×（慢）** | 1.005× | 0.167× | 42.0 / 42.0 |
| | 32 | .0603 | eager_seqlvl .2054 | **0.294×（慢）** | 0.388× | 0.161× | 61.2 / 61.1 |
| | 128 | .0412 | compiled_seqlvl .0616 | **0.669×（慢）** | 0.682× | 0.246× | 121.7 / 121.1 |
| **s2** (2.530 / +.577pp 超线 / .259) | 1 | 1.7422 | eager_seqlvl 1.6686 | **1.044×**（边际） | 2.819× | 0.158× | 42.0 / 42.0 |
| | 32 | .0604 | eager_seqlvl .0918 | **0.658×（慢）** | 0.873× | 0.165× | 61.2 / 61.1 |
| | 128 | .0412 | compiled_seqlvl .0310 | **1.329×** | 1.507× | 0.253× | 121.7 / 121.1 |
| **3-seed 均值 [min–max]** | 1 | 1.7265 | — | **0.915× [.517–1.183]** | — | 0.163× | — |
| | 32 | .0603 | — | **0.701× [.294–1.150]** | — | 0.164× | — |
| | 128 | .0412 | — | **1.287× [.669–1.863]** | — | 0.249× | — |

- **all_seeds_seqlvl_faster_than_best_full = False（B1/B32/B128 均 False）**。变体均值（ms/seq；B1/B32/B128）：eager_full 3.684/.0799/.0484；compiled_full **1.727/.0603/.0412**（最快 full，3 seeds 均）；eager_seqlvl 2.183/.1165/.0418；compiled_seqlvl 2.171/.1257/.0388；eager_active_v2 10.602/.3680/.1655；compiled_active_v2 11.829/.4300/.1685。
- 峰值显存：B128 eager_full 121.1 / seqlvl 121.7 / **compiled_seqlvl 97.6** / token active_v2 **1640.7 MiB**（同 5-06：序列级≈full，token 级 ~13×）。
- **解读（如实）**：
  - **墙钟收益只在 s1 复现**（唯一质量过线且 avgL 小=2.02 的 seed）：B1 1.183×、B32 1.150×、B128 1.863×，且 eager 下更快（B128 2.185× vs eager_full）；说明当“等最慢 token”的代价 ~2 层时，序列级早退仍能把 FLOPs −80% 兑现为墙钟。
  - **s0（avgL 6.27、FLOPs −35%）三个 B 全部慢于 best full**（0.294–0.669×；即使 vs eager_full B32 0.388×、B128 0.682×）：**当序列要等 ~6 层时，逐层 Python/launch/dense 子批开销超过 −35% FLOPs 收益**；FLOPs 小降 ≠ 墙钟收益。s0 虽质量在 .495pp 边界“过线”，但**时间维度不成立**。
  - **s2（avgL 2.53、FLOPs −26%、质量 +.577pp 已超线）**：B1 1.044×（边际）、B32 0.658×、B128 1.329×（compiled_seqlvl）；质量本就不合格，时间也混合。
  - **token active_v2 仍 0.16–0.25×**（慢 4–6×）——5-06 的“token 级慢”结论在 harder 任务继续成立。
  - **总**：在 harder2 `hard3_50` 上，**“质量保持 + 墙钟转正”仅 s1 同时满足（loss .419pp；1.15–1.86×）**；s0 质量边界过线但墙钟反向（0.29–0.67×）；s2 质量失败且墙钟混合。**3-seed 层面墙钟不成立**（all>1=False；均值 B1 .915×、B32 .701×、B128 1.287× 由 s1/s2 拉动、s0 拖累）。这与原任务 5-06（avgL 1.33、−87% FLOPs → 1.63–3.60×）相比，说明**序列级墙钟收益高度依赖“需要等多少层”**：avgL≈2 可转正，avgL≈6 转负；不是普适外推。
  - 计时条件：独占（跑前后 380MiB/0 python）；RTX 5080；single slot；B1 128 seqs×3 reps、B32/128 1024×5；compiled default dynamic=True（未用 reduce-overhead）；toy 7.94M/T=64；不外推 LLM/更大模型/更长序列。

## 5. OOD（test seeds 999 / 777；固定 τ*、val-T；`evals.s*.ood`）

| seed | OOD seed | full acc / hard | seq acc | **loss** | ≤0.5pp? | seq avgL | 退出前几层（L0..） | seq ECE raw / val-T |
|---:|---:|---|---:|---:|---|---:|---|---|
| s0 | 999 | .98908 / .9778 | .98435 | **+.474pp** | 是（边界） | 6.236 | 0/279/179/96/126/171/… | .00351 / .00246 |
| s0 | 777 | .98869 / .9770 | .98381 | **+.488pp** | 是（边界） | 6.288 | 0/273/136/108/144/178/… | .00311 / .00214 |
| s1 | 999 | .97533 / .9497 | .97092 | **+.441pp** | 是 | 2.017 | 0/1967/31/2/0… | .01149 / .00640 |
| s1 | 777 | .97517 / .9494 | .97028 | **+.489pp** | 是（边界） | 2.014 | 0/1971/29/0… | .01173 / .00681 |
| s2 | 999 | .97244 / .9439 | .96699 | **+.545pp** | **否** | 2.529 | 16/1021/860/96/6/1 | .01470 / .00886 |
| s2 | 777 | .97273 / .9444 | .96761 | **+.512pp** | **否**（略超） | 2.527 | 11/1030/858/96/5/0 | .01415 / .00841 |

- OOD 999：2/3 pass（s0 .474、s1 .441；s2 .545 fail）；OOD 777：2/3 pass（s0 .488、s1 .489 边界；s2 .512 fail）；均值 .487/.496pp 均在门槛附近。行为与 test 一致：s0 深等、s1 层1 退、s2 层1–2 退但超线。

## 6. 高 hard 分层（预注册：`k0_hard` = hard 位置 layer0 错误数；top25%/top50%；`high_hard_strata`）

| seed | 分层 | n | k0_hard 均值 | layer0 hard | full acc | seq acc | **seq loss** | ≤0.5pp? | **seq avgL** |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| s0 | high_hard_top25 | 500 | 2.61 | .9032 | .98629 | .98280 | **+.349pp** | 是 | **7.538** |
| s0 | rest_75 | 1500 | 1.49 | .9449 | .98972 | .98429 | **+.543pp** | **否** | 5.845 |
| s1 | high_hard_top25 | 500 | 6.8 | .7470 | .97400 | .97044 | **+.356pp** | 是 | **2.036** |
| s1 | rest_75 | 1500 | 5.2 | .8070 | .97541 | .97101 | **+.440pp** | 是 | 2.013 |
| s2 | high_hard_top25 | 500 | 4.1 | .8470 | .97273 | .96469 | **+.804pp** | **否** | **3.004** |
| s2 | rest_75 | 1500 | 2.3 | .9170 | .97308 | .96806 | **+.502pp** | **否**（略超） | 2.373 |

- **high_hard top25%**：2/3 pass（s0 +.349、s1 +.356；s2 +.804 fail）；top50 同样 2/3；**rest_75 仅 s1 过**（s0 +.543、s2 +.502 超线）→ 质量保持**在分层上也不稳健**。
- 高 hard 子集被推到**更深**（s0 avgL 7.54 > rest 5.85；s1 2.04≈2.01；s2 3.00 > rest 2.37）——机制一致：“等最慢 token”使困难序列等更久；但 s0 高 hard 子集 loss 反而最低（+.349pp vs rest +.543pp），s2 高 hard 子集 loss 最高（+.804pp）。→ 分层结果依赖 seed 的层间误差/置信校准。

## 7. 最终判定（预注册 §5 + Lead 确认要求）

1. **找到可收敛+有深度梯度的 mid-hard 新任务**：**`hard3_50`**（3 项 hard 规则 lags 3,5,7；49.09% hard 奇数位置）——**3/3 seeds 收敛（full .973–.989、hard .945–.977）且 layer0 hard 比 full 低 4.29–15.72pp**；C2 `hard2_60` 收敛但 layer0≈full（无梯度）；C3 未跑。
2. **5-06 序列级早退在该已收敛、需更深的更难任务上：部分成立 / 边界（不是稳健 3/3）**
   - **质量保持（loss≤0.5pp）**：**2/3 seeds**（s0 +.495 边界、s1 +.419 过；**s2 +.577 超线**；均值 +.497 在门槛）。OOD 999/777 也各 **2/3 pass**（s2 失败；s0/s1 多为 .44–.49 边界）。高 hard top25 **2/3 pass**（s2 +.804 失败）；rest75 仅 1/3。
   - **avgL/FLOPs**：3/3 seeds 都有节省（avgL 2.02–6.27，均值 3.61；FLOPs −35.4%~−79.9%，均值 −63.2%）——但远小于 5-06 原任务（avgL 1.33、−86.6%），且 seed 方差极大（取决于层1 多快逼近 full：s1 0.9pp→avgL 2.02/−80%；s0 2.7pp→avgL 6.27/−35%）。
   - **结论定性**：**5-06 的机制（整序列等最慢 token、置信阈值退出、稠密子批）在“已收敛且 layer0 需更深”的更难任务上可以保持 ≤0.5pp 质量并省 ~35–80% FLOPs，但并非所有 seed 都守住 0.5pp（1/3 失败、另 1 个 pilot 在 .495 边界）；质量余量极薄，收益幅度与 seed 强相关。** 不是“完全外推成功”，也不是“外推失败”；是 **partial / borderline（2/3 pass）**。
   - **s0 身份说明**：s0 是首个 success 的 **pilot**（当时单 seed 的 `SUCCESS` 标签基于 loss +.495≤.5）；补充 seeds1/2 为**确认性**：s1 复现通过，**s2 失败（+.577pp）** → 因此汇总判定改为 **部分成立/边界**，不能只说“成立”；s0 的 rest_75 也 +.543pp 超线，已如实保留。
3. **token-level 对照**：`active_v2@0.5` 在此任务上质量普遍更差（loss +1.39/+0.38/+0.79pp；仅 1/3 pass；均值 +.85pp）且 avgL 仅 1.22–1.41；→ token 级早退在需更深的任务上不可靠；序列级等待（avgL 2–6）换来了（2/3 的）质量保持，但代价是 FLOPs 节省大幅缩水（vs token −63%）且 s2 仍失守。
4. **墙钟（12:08:14–12:09:34 独占 quiet slot 已测，见 §4B）**：**3-seed 层面不成立（all>1=False）**。仅 **s1** 逐 B 快于 best full（B1 1.183×、B32 1.150×、B128 1.863×）；**s0 三个 B 全慢**（0.517×/0.294×/0.669×：avgL 6.27、FLOPs −35% 时逐层开销 > FLOPs 收益）；**s2 混合**（1.044×/0.658×/1.329×，且质量超线）。→ **“质量保持 + 墙钟转正”仅 s1 同时满足**；5-06 墙钟正结果**不能稳健外推**到需更深的任务——当 avgL≈2 时可转正、avgL≈6 时转负。token active 仍 0.16–0.25×（慢）。未做 reduce-overhead / 其他 batch 外推；toy/单 slot。
5. **资源/时间盒**：GPU 约 7min（C2 86.6s + C1 s0 68.9s + eval + s1 69.6s + eval + s2 69.9s + eval；训练 ≈295s），远低于 30min/40min 盒；起跑时 used 14.6GiB（weak s1 等仍在，<15.5 安全），随后 12.5→10.0GB；无 OOM；无我方 GPU 进程残留。

## 8. 限制
- **单任务 `hard3_50`、3 seeds**；C2 只是 seed0 控制；C3 未跑（C1 已成功按预注册停止）；每 seed 仅 1 个模型（1600 步同配方、未调参、未选更长的收敛训练）；架构/数据为合成 toy 7.94M/T=64；hard 位置按规则恒定（每序列 27/55），高 hard 分层只能用模型错误 k0_hard；单 seed 内 test=2000 序列、55 位置；OOD 仅换 seed；墙钟见 §4B（12:08 独占补测；仅 s1 逐 B 快、s0 全慢）；token 对照仅 @.5（未做 token val-阈值扫描）；ECE 在近饱和/边界模型上仅诊断；层1+ 质量/校准的 seed 差异使结论为边界。
- 不修改 5-06 主报告/既有 ckpt/预注册正文（仅在 prereg 顶部加运行后状态行）。

## 9. 文件
- 预注册：`early_exit_seqlvl_harder2_prereg.md`（10:58；顶部加运行后状态，正文未改）
- 本报告：`early_exit_seqlvl_harder2.md`（§4B = 短独占墙钟 bench）
- 墙钟 bench：`early_exit_seqlvl_harder2_bench.py`、`run_harder2_bench.ps1`、结果 `early_exit_seqlvl_harder2_bench.json`、日志 `early_exit_seqlvl_harder2_bench.log`（12:08:14–12:09:34 独占；跑前/跑后 380MiB/0 python）；CPU 烟测 `early_exit_seqlvl_harder2_bench_smoke.json/.log`（小样本无意义）
- 脚本：`early_exit_seqlvl_harder2.py`；结果：`early_exit_seqlvl_harder2.json`（`candidates_by_seed`、`evals`、`summary_3seed`、`selected_by_seed`、`verdict_by_seed`）；日志：`early_exit_seqlvl_harder2.log`
- Checkpoints：`exit_seqlvl_harder2_s0_hard3_50.pt`、`s1_hard3_50.pt`、`s2_hard3_50.pt`、`s0_hard2_60.pt`（新文件；未覆盖旧 ckpt）
- CPU 烟测：`early_exit_seqlvl_harder2_smoke.json/.log`
- 关联：`early_exit_seqlvl_hard_long.md`（4 项 12000 步 not_converged）、`early_exit_seqlvl_more.md` §7.4、`early_exit_seqlvl.md`（5-06 主结果）

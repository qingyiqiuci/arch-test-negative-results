# 5-06 关键未决：harder 任务长训（seed0，7.94M，fresh cosine 12000；检查点 8000/10000/12000）

> **状态（2026-12-23 10:07 完成）**：**训练+eval 全部落盘；结论 `not_converged`（8000/10000/12000 均未达 full≥.95 & hard≥.90）→ 按预注册停止，不调参、不延步、不补 3 seeds、不计墙钟（未收敛）。关键未决仍未回答。**
> 预注册（运行前 08:30 写定、未改）：[early_exit_seqlvl_hard_long_prereg.md](early_exit_seqlvl_hard_long_prereg.md)。运行：08:37 曾被 Lead 为清空 replica 窗口终止一次（step 1，无 checkpoint；日志 `early_exit_seqlvl_hard_long_attempt1_killed.log`）；09:38 放行、等 RL 稳定后 **09:55:07 启动正式训练**（used 9.98GB≤10.5）；**10:05:06 训练完成（shared 596.8s≈10min）**；随后共享 GPU 跑 eval（~10s，非计时；10:06 完成）。现无我方 GPU 进程。
> 文件：脚本 `early_exit_seqlvl_hard_long.py`；runner `run_hard_long.ps1`；JSON `early_exit_seqlvl_hard_long.json`；日志 `early_exit_seqlvl_hard_long.log`；checkpoint：`exit_seqlvl_hard_long_s0_step8000.pt` / `step10000.pt` / `step12000.pt`（step12000 为 selected；resume 临时文件已清理）；CPU 小烟测 `early_exit_seqlvl_hard_long_smoke*.json/.log`（含 resume 与 bench 路径验证；小样本无意义）；未改已有 5-06 报告/ckpt/预注册。
> **先给结论**：**同配方把 1600 步延长到 12000 步仍不收敛**（full .79446→**.79707**、hard .7243→**.7278**，8000→12000 完全平台）；且长训后**所有层收敛到同一未解平台**（layer0 hard .7265 ≈ full .7278；各层 .727–.729），不再有“layer0 不足、深层更好”的结构。因此本模型**不能**用来验证 5-06 外推——既不能宣称成立，也不能宣称失败；**探索性**的 avgL 1.000 / FLOPs −90% 是“所有层都停在未解平台、layer0≈full”的产物，**不算** 5-06 在更难任务上成立。

## 1. 背景（预注册 §1）
- 1600 步 harder pilot（`early_exit_seqlvl_more.md` §7.4）：**not_converged**；full .79446（easy 1.0 / hard .7243）；layer0 hard .5660，L1 .6096 → L2 .6822 → L3 .7107 → L6 .7243 饱和（有深度梯度但未学会 4 项规则）。探索性 seq：τ*=.78678、avgL 5.0325、loss +.440pp、FLOPs .4826；token active −7.88pp。
- 本次只把步数/日程延长（同任务/模型/超参），检验 12000 步能否收敛；若收敛再按 5-06 协议评估。

## 2. 预注册方案摘要（未改；详见 prereg）
- 固定：`gen_hard_lm`（4 项 hard `(i-1,i-3,i-5,i-7)`；`i%4!=0` 为 hard → 14 easy/41 hard=74.55%）；T=64、n_train 30000 seed101；val seed303/test seed202 n=2000；7,937,892 params seed0；loss `ce_final+0.5*mean_exit_ce`；AdamW lr 1.5e-3→1e-4，warmup100，wd .01，bs128，clip1.0。
- 唯一改动：**fresh cosine 总日程 12000 步**（从零；不续 1600 ckpt；脚本支持中途抢占 resume，仅恢复同一 12000 日程）。检查点 **8000/10000/12000**；**首次 full≥.95 & hard≥.90 即停**；到 12000 仍不满足 → not_converged 停止，不调参/不延步。
- 若收敛：hard val seed303 选 `mean_conf` τ*（5-06 同规则）→ test 质量/avgL/ECE/FLOPs、token active_v2@.5、OOD 999/777 次级；墙钟仅独占 slot；如时间允许 3 seeds。**未收敛 → 按预注册只记录 not_converged，eval 仅探索性；不跑 bench/不补 seeds。**

## 3. 训练结果（`hard_long.train.s0`；共享 GPU）

| 检查点 | loss（末 50 步均值） | full test acc | easy | hard | converged?（full≥.95 & hard≥.90） | 备注 |
|---:|---:|---:|---:|---:|---|---|
| （pilot 1600 步对照） | 1.0122 | .79446 | 1.0000 | .72428 | False | `early_exit_seqlvl_more.md` §7.4 |
| **8000** | .95827 | **.79668** | 1.0000 | **.72726** | **False** | 继续 |
| **10000** | .95245 | **.79625** | 1.0000 | **.72668** | **False** | 继续 |
| **12000（selected）** | **.94053** | **.79707** | 1.0000 | **.72778** | **False** | 预注册 final；停止 |

- 运行时间线：09:55:07 启动（GPU used 9.98GB）；step1 09:55:08；step 500 27.6s；step 2000 107.1s；step 8000 398.3s（10:01:47，CHECK → 继续）；step 10000 492.9s（10:03:22，CHECK → 继续）；step 12000 596.5s（10:05:06，CHECK → 停止）；**train_seconds_shared = 596.8s**；`max_memory_allocated` 1919MiB（训练进程）；loss 均值末50步 0.9405。
- 学习曲线：loss 1.5904(500)→1.2899(1000)→1.1004(1500)→1.0148(2000)→0.9986(2500)→0.9924(3000)→0.9815(3500)→0.9601(6500)→0.9595(7000)→0.9583(8000)→0.9525(10000)→0.9433(11500)→0.9405(12000)。**loss 缓慢下降，但 test full/hard 在 8000→12000 几乎不动**（full +.039pp、hard +.052pp）；相对 1600 pilot 7.5× 步数仅 +.26pp full / +.35pp hard。→ 同配方/模型/任务在 7.94M 下陷于准确率平台，远未达 full .95 / hard .90。
- 显存（如实）：启动时 9.98GB（≤10.5）；**09:56:02 因 `qwen_rl_eval_c --stage main` 同时启动，总 used 短暂 13.25GB（>12.5，约 <1min）**；09:57:12 降至 11.85GB，之后 10.7GB→10.1→8.1→5.4GB，全程无 OOM，训练未中断；eval 在 ~5.4GB 共享进行。

## 4. 12000 步 selected checkpoint 评估（`hard_long.eval.s0`；**not_converged → 探索性，不作外推结论**）

**4.1 full 与逐层（test seed202 n=2000；easy 14/hard 41）**
- full：**acc .79707**（easy 1.0000 / hard **.72778**）；full ECE raw **.02312**（MCE .6102；mean conf .8202 / mean acc .7971）。
- **逐层几乎完全相同（长训把 layer0 拉到与 full 相同的未解平台）**：

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9(full) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | .7961 | .7965 | .7969 | .7977 | .7973 | .7979 | .7970 | .7970 | .7972 | .7971 |
| easy | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| hard | .7265 | .7270 | .7275 | .7286 | .7281 | .7288 | .7277 | .7276 | .7279 | .7278 |

- layer0 hard .72652 vs full .72778（差 **−0.126pp**）；layer0 all .79614 vs full .79707（−0.094pp）；各层 hard 范围 .7265–.7288（跨度 .23pp）、all .7961–.7979（.17pp）。→ 这是**平台内的同质层**，不是“layer0 不足、深层更好”。（`layer0_hard < .95` 的绝对标记为 True，但相对 full 已无不足；pilot 1600 时的层0 .566→层9 .724 梯度在长训后消失：layer0 升到 .7265 与所有层汇合，而 full 停在 .7278。）

**4.2 序列级（主准则 `mean_conf`，val 选 τ*）**
- val τ* = **.798898**（val acc .79685、avgL 1.0；候选 17258、eligible 17258）。
- test：**seq acc .79614**（easy 1.0 / hard .72652）、相对 full loss **+.09364pp**；**avgL = 1.000**；退出计数 **[2000, 0, 0, …, 0]**（全部 2000 条在 layer0 退出）。
- ECE（所选退出层）：raw **.01741**、MCE .3435、mean conf .8118 / mean acc .7961（N=110,000）；val 拟合 T=**1.1103** → test ECE **.01622**、MCE .3483、mean conf .8094、NLL .42052→.42008（温度几乎不改善；**校准差**，MCE 大）。
- FLOPs（B=64，FlopCounterMode）：full 1031.87 / **seqlvl 103.48（ratio .1003，−89.97%）** / token active 523.40（.5072）；seqlvl avgL_batch=1.0。
- online 校验：exit-layer match **1.0**（0 mismatch）、logits max|Δ| **0.0**、acc online/offline 差 1.2e-7。→ 实现无误。
- token active_v2@0.5：acc **.79655**（easy 1.0 / hard .72707；相对 full loss **+.0527pp**）、avgL_eval **3.266**（all 4.118；65.5% token 在 last 前退出）、FLOPs .5072（−49.3%）。→ 与 seq 一样接近 full，因为**所有层同样弱**（token 早退/晚退都在同一平台）；seq 因所有层等价而全在 layer0 退出，省最多 FLOPs；这不代表 5-06 在已解更难任务上成立。

**4.3 OOD（次级；固定 τ*、val-T）**

| test seed | full acc / hard | full ECE raw | seq acc（easy/hard） | loss | seq avgL | 退出 L0/L1 | seq ECE raw / val-T | exit match |
|---:|---|---:|---|---:|---:|---|---|---:|
| 999 | .79643 / .7269 | .02341 | .79710（1.0 / .7278） | −.067pp | 1.000 | 2000/0 | .01639 / .01517 | 1.0 |
| 777 | .79844 / .7296 | .02174 | .79691（1.0 / .7276） | +.153pp | 1.0005 | 1999/1 | .01670 / .01553 | 1.0 |

- 同分布换 seed 行为一致：全在/几乎全在 layer0 退出（因为 layer0≈full）、loss 在 ±0.15pp 内、ECE 仍差（.015–.017）。不改变“未解平台”判断。

**4.4 墙钟 / 3 seeds / trial 判定**
- **未跑墙钟 bench**：预注册墙钟仅在 converged 后、独占 slot 测；本模型 not_converged → 无“省时/转正”墙钟结论（5-06 主报告的墙钟正结果仍仅适用于原任务/原 ckpt）。
- **未补 seeds 1/2**：预注册仅当 seed0 收敛且时间允许；未收敛 → 不补。
- 自动 verdict：`not_converged (full<.95 or hard<.90 at selected/final checkpoint; per prereg stop, no tuning; seq numbers exploratory only)`。

## 5. 判定与解释（预注册 §5）

1. **主判定**：**12000 步同配方仍未收敛（full .79707 < .95；hard .72778 < .90）**；按预注册停止，不调参、不再长训、不换任务/模型。**这回答了“更长训练（8000–12000）能否让该 harder 任务收敛”**：本配方/模型下**不能**；8000→12000 已平台。
2. **关键未决（5-06 是否在“已收敛、layer0 不足、需更深”的更难任务成立）仍未回答**：本模型不是收敛的更难任务模型，且长训后不是“layer0 不足、深层更好”，而是**所有层同样停在未解平台**。既不能宣称 5-06 外推成立，也不能宣称外推失败；不能拿本模型做该判定。
3. **探索性现象（仅记录、不作外推）**：
   - 长训 1600→12000 使 **layer0 从 hard .566 升到 .7265**（追平其它层），但 full 只从 .724 到 .728 → 深度梯度消失、整体停在 ~.728 hard；模型在约 27% 的 hard 位置（同一批不可解/难样本）所有层都错。这不是“更深层可解但 layer0 不行”，而是模型容量/优化/配方无法学会 4 项组合（7.94M、1600→12000 步、相同 lr/aux/任务；未调参）。
   - 在“所有层等价”的未解模型上，`mean_conf` 阈值让全部序列在 layer0 退出（avgL 1.0、loss +.094pp、FLOPs −90%），token active 因 token 级置信异质 avgL 3.27 但仍与 full 同平台；**这不是 5-06 的收益证据**，而是未解平台的退化情形；校准显著变差（ECE .017、MCE .34；full ECE .023）。**不能把 −90% FLOPs / avgL 1.0 当成 5-06 在更难任务上成立。**
4. **对 5-06 主结果的影响**：无——主结果仍限原任务/原 3 ckpts（layer0/1 已解；avgL 1.33；FLOPs −86.6%；独占墙钟 1.63–3.60×）。本补充只说明：同配方更难（4 项/74.5%-hard）任务在 7.94M 下即使 12000 步也不收敛；要用“已收敛更难任务”检验外推，需要先找到**可学会的更难任务/更强训练配方**（例如 3 项/2/3 hard 仍可收敛但 layer0 不足、更大模型/更长日程/课程学习/调 aux 权重——均未做、需新预注册；本次严格不调参停止）。
5. **资源**：训练 596.8s shared；峰值进程 1919MiB；总 used 启动后短暂 13.25GB（<1min，因另一 eval main 同时启动）后 11.9→10.7→8.1→5.4GB；无 OOM；eval 共享 ~10s；现无我方 GPU 进程。

## 6. 限制（与预注册一致）
- 单 seed（seed0）；4 项 hard/74.5%-hard 这一种 harder 任务；7.94M、T=64；共享 GPU（训练耗时仅参考，无墙钟）；只在 8000/10000/12000 三个检查点提前停止；未调 lr/aux/wd/模型/任务（预注册禁止）；“not_converged”是此预算/配方下的结论，不宣称任务本身不可学或容量上限；不修改 5-06 主报告/既有 ckpt。
- 后续若要回答关键未决：需构造/验证一个 **full≥.95 & hard≥.90 且 layer0 hard<.95** 的模型（可能需更易收敛的更难任务，如 3 项和/更高 hard 比例但模型/训练可解，或更大模型/更长日程/课程），再用同一 5-06 协议评质量/FLOPs/（独占）墙钟；这超出本次“只延长步数”的范围，未做。

## 7. 文件清单
- 预注册：`early_exit_seqlvl_hard_long_prereg.md`（08:30 写定，未改）
- 本报告：`early_exit_seqlvl_hard_long.md`
- 脚本/runner：`early_exit_seqlvl_hard_long.py`、`run_hard_long.ps1`
- 结果：`early_exit_seqlvl_hard_long.json`（`hard_long.train.s0` / `hard_long.eval.s0`）、`early_exit_seqlvl_hard_long.log`（含 step 日志 + CHECK + eval）；`early_exit_seqlvl_hard_long_attempt1_killed.log`（08:37 被终止的 step1 记录）
- Checkpoint：`exit_seqlvl_hard_long_s0_step8000.pt`、`step10000.pt`、`step12000.pt`（selected）；resume 临时文件已删
- CPU 烟测：`early_exit_seqlvl_hard_long_smoke.json/.log`、`_smoke2.json/.log`（train/checkpoint/eval/OOD/resume/bench 路径验证；小样本数字无意义）
- 关联：`early_exit_seqlvl_more.md` §7.4（1600 步 pilot）、`early_exit_seqlvl.md`（5-06 主结果）

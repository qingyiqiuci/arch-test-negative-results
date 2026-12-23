# legacy_loop_replica.md — L0 原配置 replica（低显存等效梯度累积 ga2）结果：逐轮 readout / hidden lag / period-2/3

**日期**：2026-12-23（08:37–09:40 独占窗口）　**角色**：legacy-runner　**关联**：[`legacy_loop_audit.md`](legacy_loop_audit.md)（原权重缺失 + 原日志回查）、[`legacy_loop_replica_prereg.md`](legacy_loop_replica_prereg.md)（预注册；本报告记录执行中的**协议变体**与结果）
**性质**：**replica（副本）**，不是原模型权重；原 L 系列权重仍缺失（见 audit）。所有新产物在 `arch_test/legacy_loop_replica_ga2/`；旧代码/数据/日志未改。

---

## 0. 结论先行

1. **exact bs32 复刻不可行（显存）**：按原 L0 配方（bs32）启动 R1，nvidia-smi 迅速到 **15.68 / 16.30 GB（99%）**（08:39 被 lead 紧急停于 step~1000）。原 `lpl` 的 `peak_mem_gb` 只是 PyTorch `max_memory_allocated`（R1 7.24GB），**实际 reserved/WDDM 约 15GB**；不能和 RL 共享。
2. **低显存等效梯度累积（`--bs 16 --grad-accum 2`，有效 batch 32）验证通过**：R1 3000 步 final val **1.55656** vs 原 seed0 **1.55652**（**Δ+0.00004**）；6 个周期 eval 偏差 −0.0043…+0.0021；`max_memory_allocated` 6.995GB / `max_reserved` 8.204GB / nvidia-smi **9.6GB**；wall 308.6s（原 234.9s 的 1.31×）。→ 之后全部 R 用此变体；**R1–R8 与 R10 全部跑完（9 个 R；R9 因窗口时钟未跑）**。
3. **R1–R8、R10 的 final val loss（seed0）**：R1 **1.55656** / R2 **1.52744** / R3 **1.51629** / R4 **1.51276** / R5 **1.51129** / R6 **1.51455** / R7 **1.51367** / R8 **1.51169** / **R10 1.51092**。**R1→R4 单调改善（−0.044），R4–R10 平台（1.5109–1.5146，极差 0.0036）；名义最优 R10（仅比 R5 好 0.0004、比 R8 好 0.0008、比 R4 好 0.0018）**。**R=2/3 不是峰（分别比 R4–R10 差 +0.0129…+0.0165 / +0.0017…+0.0054），R>3 无退化**。
4. **R6 原 seed0 离群未复现**：replica R6 = **1.51455**，原 seed0 = 1.58006（Δ−0.0655）；replica R6 落在原 R6 的 s1/s2（1.5040/1.5181）正常范围，周期曲线也贴合 s1/s2（如 step999：replica 1.8412 vs 原 s1/s2 1.8504/1.8716；step2999：1.5191 vs 1.5152/1.5075）。其余 R 的 replica−原 seed0 偏差：R1 +0.00004、R2 −0.00120、R3 −0.00385、R4 +0.00069、R8 −0.00400（均 ≤0.004）→ **ga2 轨迹与 exact 高度一致；R6 的离群本来就是 seed0 轨迹噪声，换一条数值轨迹（微批 bf16 舍入）就回到正常**。
5. **逐轮 readout（logit lens，h_r → norm_f → head）没有“2–3 轮峰”，也没有“R>3 退化”**：每个模型（R=1..8,10）的 readout CE 都随 r **单调下降**、acc 单调上升，**best round by CE = best round by acc = R（模型训练的总轮数）**；R≥4 的 6 个模型无一个 peak 在 r=2/3（`n_ce_peak23_clear=0/6`、`n_acc_peak23_clear=0/6`）。反而**固定轮 r=2 时，训练 R 越大 readout CE 越高**（R2 2.370 → R3 2.570 → R4 2.829 → R5 3.153 → R6 3.637 → R7 3.936 → R8 4.760 → R10 5.357）：大 R 模型把有效计算推到更后面，不是“2–3 轮最好”。
6. **hidden 无 period-2/3、无振荡**：R=4..10 的 centered lag1..5 cos 均**随 lag 单调平滑衰减**（如 R8：.9875→.9617→.9259→.8815→.8272；R10：.9912→.9723→.9466→.9156→.8788；lag1 随训练 R 增大 .960→.991，越训越“相邻轮相似”）；delta（增量）cos 也单调衰减（R8：.948→.907→.839→.767→.677；R10：.966→.934→.890→.843→.787）；**period-2/3 的 level/delta excess 全部为负**（period2 level −.019…−.064；period2 delta −.031…−.062；period3 level −.026…−.068；period3 delta −.044…−.095）→ 远未达预注册 positive 门槛（≥.05）。范数诊断：‖h_r‖/‖h_1‖ 随 r 增长（R8：1→2.46；R10：1→2.67），而 ‖Δ_r‖/‖h_1‖ 随 r 减小（R8：.344→.257；R10：.296→.223）→ **平滑累积/收敛，不是周期振荡**。
7. **路由：N/A**——L0 是 dense FFN（SwiGLU），无 MoE/router；所有 metrics 记 `"routing": "N/A (L0 dense FFN; no MoE router)"`。
8. **预注册判定（§5）**：E1 fidelity：R1–R4/R8 全部通过（≤0.010 nats）；R6 的 seed0 轨迹不通过（因原 seed0 本身是离群；replica R6 更接近原 s1/s2）。E2 final：best_R=10（1.51092），`H_peak_final=False`、`H_degrade_Rgt3_final=False`。E3 readout：`H_readout_peak23=False`（0/6）。E4 hidden：`H_period2=False`、`H_period3=False`（0/5）。**总体 `overall_H_supported=False` → 未触发“补 seeds 1,2 / 9000 步”的升级条件**（按预注册不自动扩；R10 仍为 seed0 的尾部点）。
9. **判定**：在 L0 原配置的 ga2 replica（seed0）上，**“loop 迭代 2–3 轮最好”不成立**，**“R>3 退化/周期性”也不成立**；质量是 **R1→R4 提升、R≥4 平台（R10 1.51092 为名义最优）**，逐轮 hidden 是**平滑收敛**、无 period-2/3。与 [legacy_loop_audit.md](legacy_loop_audit.md) 的原日志回查一致；R6 的原 seed0 离群在这里进一步被证明是**轨迹/种子噪声**而非 R=6 内禀问题。边界：replica 非原权重；仅 seed0；R9 未跑；hidden 只在 eval 的 20 个 val batch 上统计（final 与每 500 步均有记录，主表用 final）；不能外推到用户原始私有模型（若另有其物）。

---

## 1. 协议：低显存等效梯度累积 `lowmem-ga2`（相对预注册的协议变体）

原预注册为 exact bs32；执行中因显存被 lead 停 R1 后，改为（lead 批准）：

| 项 | 原 exact | 本报告 `lowmem-ga2` |
|---|---|---|
| 单次前向 batch | bs 32 | **micro-bs 16** |
| 每 optimizer step | 1 次 forward/backward | **2 个 micro-batch 各 forward/backward 后 1 次 clip+step** |
| 有效 batch | 32 | **32**（bs16×2） |
| 数据采样 | `get_batch('train', 32, 512, rng)` 抽 32 条 | **同一次 `get_batch('train', 32, ...)` 抽满 32 条**，按顺序切两半 `[0:16]`,`[16:32]` → 与 exact 的样本集合/顺序/RNG 流完全一致 |
| 损失 | mean CE over 32×512 tokens | 每 micro `loss_m`×`(16·512)/(32·512)=0.5` 后 backward；`train_loss=Σ loss_m·w`；**数学上 = 全 batch mean CE** |
| 梯度 | 一次全 batch backward | 两 micro 梯度累加；**dropout=0 → 数学等价**；bf16 归约顺序/矩阵分块不同 → 数值略异（见 §3） |
| clip/optimizer | 每次 step 1 次 clip_grad_norm(1.0)、1 次 AdamW | 同（累加完再 clip、再 step 一次） |
| 评估 | 20 val batch × bs32 | **eff_bs=32 ×20 val batch**（同 RNG 消耗；val_loss 口径同 `lm_train.evaluate`） |
| eval_rng | 每 500 步 + final，各 20×32 | 同 |
| 其他超参/结构 | d384/6head/pre1+shared×R+post1/seq512/lr3e-3/wd.1/warmup200/3000步/seed0 | **完全相同**（`lm_loop.LoopLM` 原代码、原 `TokenData`、原 `cosine_lr`、原 `configure_optimizers`） |

- `eff_bs` 在 train 与 eval 均=32；RNG 抽样次数与 exact 相同（每 step 1 次 `rng.integers(size=32)`、每次 eval 20 次 `size=32`），所以与原 exact 的 batch 序列一致（R1 逐点对齐验证见 §3）。
- 仅 `grad_accum=1` 时走原单 batch 路径；`--grad-accum 2 --bs 16` 才启用本变体。**输出目录/字段明确标 `variant=lowmem-ga2_micro16`**，ckpt 内含 `micro_bs/grad_accum/eff_bs`；不冒充 exact。
- 路由不涉及；**未改任何旧代码/旧数据/旧日志**。

---

## 2. 显存实测（exact 失败 → ga2 成功）

| 运行 | R | `max_memory_allocated` | `max_memory_reserved` | nvidia-smi 观测 | 备注 |
|---|---|---|---|---|---|
| exact bs32（08:38–08:39） | 1 | 未落盘（被停） | 未落盘 | **15.68 / 16.30 GB（99%）** | step~1000 被 lead 紧急停止；原日志 `peak_mem_gb=7.24` 只是 allocated，实际 reserved/WDDM ~15GB |
| ga2 | 1 | 6.995 GB | 8.204 GB | 9.62 GB | 9.615GB 记录于结束前（含 ~0.6GB 基线）；R1 单独跑通 |
| ga2 | 2 | 7.345 GB | 8.573 GB | 9.97 GB | |
| ga2 | 3 | 7.697 GB | 8.944 GB | 9.48 GB | |
| ga2 | 4 | 8.046 GB | 9.313 GB | 9.83 GB | |
| ga2 | 5 | 8.395 GB | 9.685 GB | 10.19 GB | |
| ga2 | 6 | 8.744 GB | 10.054 GB | 10.54 GB | |
| ga2 | 7 | 9.093 GB | 10.423 GB | 10.89 GB | |
| ga2 | 8 | 9.441 GB | 11.205 GB | 11.64 GB | |
| ga2 | 10 | 10.138 GB | 11.530 GB | 11.95 GB | wall 443.7s；09:31:03–09:38:28；`nvidia_smi_after` 11.945GB |

- 观测峰值口径：nvidia-smi 轮询（~20–60s 间隔，含 Windows 桌面 ~0.6GB 基线）；`nvidia_smi_after` 记录于每 R 结束、释放前（会略低于峰值）。**ga2 全程 nvidia-smi ≤约 12GB（R1–R8 最大 11.64GB；R10 观测 11.95GB 于 step500，结束后记录 11.945GB）**，满足 lead ≤12GB 目标；远低于 exact 的 15.7GB。
- **门禁教训**：同一进程连续跑多 R 时，上一 R 的 cached/reserved 会让 `nvidia-smi used` 在下一 R 启动前短暂显示 4.6–5.0GB，导致把自身残留误当外部占用而拒绝 R2→R3、R5 等；最终改为**每个 R 单独进程串行**（进程退出自然释放；R1–R4 同进程、R6/R8/R5/R7/R10 各单独进程）。R1–R5 的指标文件均完整，不受影响。
- 机器同时仅有 ~0.6GB 桌面基线；窗口前 15.0GB 为 exact R1 自身。

---

## 3. 保真度：ga2 vs 原 seed0（原 `lpl_L0_*.json` / `logs/lm_loop_L0_R*.jsonl`）

| R | 原 seed0 final | replica final | Δ (rep−orig) | 原 3-seed mean（参考） | replica wall_s | 原 wall_s | 倍率 |
|---|---|---|---|---|---|---|---|
| 1 | 1.55652 | **1.55656** | **+0.00004** | —（单 seed） | 308.6 | 234.9 | 1.31× |
| 2 | 1.52864 | **1.52744** | −0.00120 | —（单 seed） | 303.1 | 251.1 | 1.21× |
| 3 | 1.52014 | **1.51629** | −0.00385 | —（单 seed） | 295.8 | 267.5 | 1.11× |
| 4 | 1.51207 | **1.51276** | +0.00069 | 1.51368 ± .0068 | 316.6 | 283.9 | 1.12× |
| 5 | —（原未跑） | **1.51129** | — | — | 336.2 | ~300.3（外推） | 1.12× |
| 6 | 1.58006 | **1.51455** | **−0.06551** | 1.53405 ± .0405；s1/s2 1.5040/1.5181 | 357.3 | 317.0 | 1.13× |
| 7 | —（原未跑） | **1.51367** | — | — | 380.7 | ~332.9（外推） | 1.14× |
| 8 | 1.51569 | **1.51169** | −0.00400 | 1.51539 ± .0061 | 400.9 | 349.6 | 1.15× |
| 10 | —（原未跑） | **1.51092** | — | — | 443.7 | ~381.9（外推） | 1.16× |

- **R1 逐点周期对齐**（step 499…2999）：replica 2.16211 / 1.90894 / 1.75904 / 1.66812 / 1.58399 / 1.51907 vs 原 2.16244 / 1.90922 / 1.76336 / 1.66882 / 1.58191 / 1.51971；差 −0.00033 / −0.00028 / −0.00432 / −0.00070 / +0.00208 / +0.00078。**R1 几乎逐点复现**。
- 其他 R 的周期偏差范围：R2 −.0032…+.0045；R3 −.0054…+.0006；R4 −.0158（step499 早期点）…+.0022；R8 −.0052…−.0010；**R6 −.126…−.013**（原 R6 seed0 从 step999 起就是离群；replica R6 反而贴合原 s1/s2：step999 replica 1.8412 vs 原 s1/s2 1.8504/1.8716；step2999 replica 1.5191 vs 1.5152/1.5075）。
- 结论：**ga2 是高度忠实、统计等效的 replica 轨迹**（除原 R6 seed0 这一条离群轨迹本身不被复现——这恰是原 seed0 离群的独立证据）。R1 的 1.31× 慢主要是启动/首次分配；R2–R8 稳定在 1.11–1.15× 原 wall。

---

## 4. 最终质量 vs R（预注册 E2）

| R | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| final val loss | 1.55656 | 1.52744 | 1.51629 | 1.51276 | 1.51129 | 1.51455 | 1.51367 | 1.51169 | **1.51092** |
| final acc | .6110 | .6165 | .6188 | .6199 | .6203 | .6191 | .6192 | .6201 | .6200 |
| Δ vs R10 | +.04564 | +.01652 | +.00537 | +.00184 | +.00037 | +.00363 | +.00275 | +.00077 | 0 |

- **峰值**：R1→R4 单调下降（−0.0438）；R4–R10 全部在 **1.5109–1.5146**（极差 **0.0036**，约等于原 R4 种子 sd 0.0068 的一半）；名义最优 **R10=1.51092**，仅比 R5 好 **0.00037**、比 R8 好 0.00077、比 R4 好 0.00184 → 统计上不可分（单 seed）。R10 相对 R4 的改善仅 0.0018 nats，属于平台内噪声级；**平台从 R4 开始，而不是 R2–3**。
- **“2–3 最好”**：R2 比 R4–R10 差 **+0.0129…+0.0165**；R3 比 R4–R10 差 **+0.0017…+0.0054**（R3 仅与 R6 接近，仍高于 R4/R5/R7/R8/R10；>0.010 的“实质差”阈值对 R2 成立，R3 也全面劣于 R4–R10 但差 <0.01）。**不支持**：`best_R=10`，`H_peak_final=False`。
- **“R>3 退化”**：R4–R10 无一致上升（R10/R5/R8 最好，R6/R7/R4 居中，全部差 ≤0.0036）；R6 1.51455 也仅比 R10 高 0.0036，远低于原 seed0 的 1.58006。**不支持**：`H_degrade_Rgt3_final=False`。
- 说明：R1–R3/R5/R7/R10 原无 seed0 对照值（原只跑 1,2,3,4,6,8）；R1–R3 在 replica 中明显差于 R4–R10，与质量随有效深度增加而提升一致。

---

## 5. 逐轮 readout（logit lens；最终 eval；预注册 E3）

**定义**：模型训练目标不变（只对 final output 计 loss）；对每个 ckpt 的 final eval（20 val batch = 327,680 tokens），取每轮 shared block 后的状态 h_r，经 `norm_f → head` 得 next-token CE / top-1 acc（r=1..R）；`final` 为 post+norm_f 后的输出（= final val loss/acc，见 §4）。

**CE（nats/token；越低越好）**

| 模型 R | r=1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | best CE round |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | 2.667 | | | | | | | | | | 1 |
| R2 | 2.964 | 2.370 | | | | | | | | | 2 |
| R3 | 3.606 | 2.570 | 2.313 | | | | | | | | 3 |
| R4 | 4.082 | 2.829 | 2.367 | **2.209** | | | | | | | 4 |
| R5 | 4.490 | 3.153 | 2.542 | 2.287 | **2.178** | | | | | | 5 |
| R6 | 5.142 | 3.637 | 2.823 | 2.438 | 2.251 | **2.156** | | | | | 6 |
| R7 | 5.546 | 3.936 | 3.013 | 2.555 | 2.327 | 2.207 | **2.141** | | | | 7 |
| R8 | 6.284 | 4.760 | 3.702 | 3.041 | 2.655 | 2.429 | 2.294 | **2.212** | | | 8 |
| R10 | 6.873 | 5.357 | 4.265 | 3.543 | 3.073 | 2.764 | 2.557 | 2.416 | 2.319 | **2.251** | 10 |

**Acc（next-token top-1；越高越好）**

| 模型 R | r=1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | best acc round | final acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | .439 | | | | | | | | | | 1 | .6110 |
| R2 | .413 | .472 | | | | | | | | | 2 | .6165 |
| R3 | .381 | .461 | .485 | | | | | | | | 3 | .6188 |
| R4 | .352 | .442 | .485 | .502 | | | | | | | 4 | .6199 |
| R5 | .338 | .430 | .477 | .501 | .511 | | | | | | 5 | .6203 |
| R6 | .323 | .411 | .463 | .495 | .510 | .518 | | | | | 6 | .6191 |
| R7 | .306 | .390 | .444 | .478 | .499 | .510 | .516 | | | | 7 | .6192 |
| R8 | .271 | .366 | .426 | .463 | .487 | .503 | .513 | .519 | | | 8 | .6201 |
| R10 | .268 | .334 | .399 | .444 | .473 | .493 | .507 | .516 | .522 | .526 | 10 | .6200 |

**读法 / 预注册 E3 判定**
- **每个模型内**：CE 随 r 严格单调下降、acc 随 r 严格单调上升；best round = R；**没有任何模型在 r=2/3 出现“先升后降”的内部峰**。`n_ce_peak23_clear = 0 / 6`（R≥4 模型：R4,5,6,7,8,10）、`n_acc_peak23_clear = 0 / 6` → `H_readout_peak23 = False`。
- **跨模型看固定轮**：r=2 的 CE 随训练 R 增大而变差（2.370→2.570→2.829→3.153→3.637→3.936→4.760→**5.357**）；r=3 同样（2.313→2.367→2.542→2.823→3.013→3.702→**4.265**）。r=4 也随 R 增大变差（R4 2.209→R10 3.543）。也就是说，**大 R 模型不是把前 2–3 轮学得更好，而是把计算放到后面轮**；这与“2–3 轮最好”相反。
- **final 输出（post 之后）**：acc .611→.620、CE 1.5566→1.5109，收益在 R1→R4 后饱和（§4）。
- 注意：readout 是事后探针（h_r 未经专门训练当输出）；它显示的是“第 r 轮状态经共享 head 的可读质量”；不改变最终质量结论，但与“无 2–3 内部峰/无 R>3 退化”一致。

---

## 6. Hidden 轨迹：lag1..5、delta、period-2/3（最终 eval，20 val batch，327,680 tokens；预注册 E4）

**centered lag-l cos（每个 val batch 内去 token 均值后，mean cos(h_k, h_{k−l})，k=l+1..R）**

| 模型 R | lag1 | lag2 | lag3 | lag4 | lag5 |
|---|---|---|---|---|---|
| R2 | .9418 | — | — | — | — |
| R3 | .9599 | .8717 | — | — | — |
| R4 | .9691 | .9050 | .8076 | — | — |
| R5 | .9773 | .9307 | .8626 | .7708 | — |
| R6 | .9817 | .9436 | .8897 | .8193 | .7296 |
| R7 | .9855 | .9552 | .9130 | .8594 | .7921 |
| R8 | .9875 | .9617 | .9259 | .8815 | .8272 |
| R10 | .9912 | .9723 | .9466 | .9156 | .8788 |

**delta lag-l cos（Δ_k=h_k−h_{k−1}；mean cos(Δ_k, Δ_{k−l})，k=l+2..R）**

| 模型 R | lag1 | lag2 | lag3 | lag4 | lag5 |
|---|---|---|---|---|---|
| R2 | — | — | — | — | — |
| R3 | .8726 | — | — | — | — |
| R4 | .8939 | .7947 | — | — | — |
| R5 | .9065 | .8443 | .7262 | — | — |
| R6 | .9293 | .8748 | .7796 | .6726 | — |
| R7 | .9399 | .8952 | .8181 | .7335 | .6286 |
| R8 | .9477 | .9069 | .8394 | .7667 | .6772 |
| R10 | .9658 | .9345 | .8905 | .8429 | .7870 |

**period-2/3 excess（预注册：level excess = c_p−max(c_{p−1},c_{p+1})；delta excess = d_p−max(d_{p−1},d_{p+1})；positive 需 level excess≥.05 且 c_p>.30 且 delta excess≥.05 且 d_p>.20）**

| 模型 R | period2 level excess / c2 | period2 delta excess / d2 | period3 level excess / c3 | period3 delta excess / d3 | positive? |
|---|---|---|---|---|---|
| R4 | −.0641 / .9050 | —（缺 d3） | —（缺 c4） | — | 无 |
| R5 | −.0466 / .9307 | −.0622 / .8443 | −.0681 / .8626 | —（缺 d4） | 无 |
| R6 | −.0381 / .9436 | −.0545 / .8748 | −.0539 / .8897 | −.0952 / .7796 | 无 |
| R7 | −.0303 / .9552 | −.0447 / .8952 | −.0423 / .9130 | −.0771 / .8181 | 无 |
| R8 | −.0258 / .9617 | −.0409 / .9069 | −.0358 / .9259 | −.0675 / .8394 | 无 |
| R10 | −.0189 / .9723 | −.0313 / .9345 | −.0256 / .9466 | −.0440 / .8905 | 无 |

- **全部 excess 为负**：因为 lag1 > lag2 > lag3 > lag4 > lag5（level 与 delta 都随 lag 单调下降），不存在“lag p 比相邻 lag 更高”的周期峰；`n_positive_period2=0/5`、`n_positive_period3=0/5`（R≥5 模型 R5,R6,R7,R8,R10；R=5 的 period3 delta 不可判）→ `H_period2=False`、`H_period3=False`。
- **收敛而非振荡**：‖h_r‖/‖h_1‖ 随 r 增长（R8：1.00→1.19→1.39→1.61→1.83→2.04→2.26→2.46；R10：1.00→1.15→1.33→1.52→1.71→1.90→2.10→2.29→2.48→2.67），而每轮增量相对第一步的幅度 ‖Δ_r‖/‖h_1‖ 随 r 减小（R8：r2 .344→ r8 .257；R10：r2 .296→r10 .223；R6：.392→.314；R7：.361→.282）；相邻轮 centered cos 随训练 R 增大（R3 lag1 .960 → R8 .9875 → R10 .9912）→ 越多轮，后面每轮改动越小、越像小幅收敛步，不是周期翻转。无符号交替/无 lag-p 峰。
- raw lag cos 亦在 `metrics` 中（与 centered 同向、更高）；此处主表用预注册主判据 centered + delta。

---

## 7. 预注册判定汇总（`legacy_summary_L0.json`，R1–R8+R10；09:43:02（首次 09:38:50；09:43:02 校正 variant 标签） 重生成）

| 假设/判据 | 结果 | 说明 |
|---|---|---|
| E1 fidelity（R1,2,3,4,6,8；seed0；|Δfinal|≤0.010） | R1 +.00004 ✓；R2 −.00120 ✓；R3 −.00385 ✓；R4 +.00069 ✓；R6 **−.06551 ✗**；R8 −.00400 ✓ | R6 不通过因原 seed0 是离群（replica R6 在 s1/s2 正常范围）；其余全部远优于 0.010 |
| E2 `H_peak_final`（best_R∈{2,3} 且优于 R>3 ≥.010） | **False** | best_R=10（1.51092）；R4–R10 平台（极差 .0036） |
| E2 `H_degrade_Rgt3_final`（min R≤3 优于 R>3 ≥.010） | **False** | R≤3 更差（R1/R2/R3 均高于 R4–R8），不是 R>3 退化 |
| E3 `H_readout_peak23`（≥半数 R≥4 模型 CE+acc 同步在 r=2/3 峰） | **False**（0/6 CE、0/6 acc；模型 R4,5,6,7,8,10） | 每个模型 best round = R，CE 单调降、acc 单调升 |
| E4 `H_period2`（≥半数 R≥5 模型 positive） | **False**（0/5；模型 R5,6,7,8,10） | period2 excess 全负 |
| E4 `H_period3`（≥半数 R≥5 模型 positive） | **False**（0/5；实际可判 R6,7,8,10 均负） | period3 excess 全负（R≥6 可判） |
| E5 routing | N/A | L0 dense FFN，无 router |
| **overall_H_supported** | **False** | 2–3 峰 / R>3 退化 / period-2/3 均未获支持 |
| escalation_triggered_seed0 | **False** | 按预注册不自动补 seeds 1,2 / 9000 步 LONG（若 lead 要求可另批） |

> 注：`legacy_summary_L0.json` 最终版由 `--summarize-only --R-list 1,2,3,4,5,6,7,8,10` 在 R10 完成后 **09:43:02（首次 09:38:50；09:43:02 校正 variant 标签）** 重生成（覆盖 R1–R8+R10 共 9 行；`rows` 长度=9）。

---

## 8. 综合判定与边界

**判定（replica 范围）**
- **“2–3 轮最好”不成立**：最终 val loss 名义最优在 R10（1.51092），R4–R10 为统计不可分平台（极差 .0036），R2/R3 更差（比平台差 +0.0129…+0.0165 / +0.0017…+0.0054）；逐轮 readout 在每个模型内单调改善至 r=R，无 r=2/3 内部峰；固定 r=2/3 时反而是小 R 模型更好（大 R 模型把计算后置）。
- **“R>3 退化”不成立**：R4–R10 平台（极差 .0036），R6 原 seed0 离群在 replica 中消失（1.51455）；无一致 R>3 上升。
- **“hidden 周期性/振荡”不成立（L0 ga2 replica）**：centered level 与 delta lag 均随 lag 单调下降；period2/3 excess 全负；范数增、步长相对减小 → 平滑收敛；无 period-2/3 相似度峰。
- **原 R6 seed0 离群**：原日志/原 probe（audit §6.3：其 x_t/x_prev 探针并不低、drift 最大）已指向轨迹问题；本 replica 中同一 R=6 配置在 ga2 轨迹下得到 1.51455（正常）；与“R=6 内禀退化/周期”不符，支持**训练轨迹/种子噪声**解释。
- 与 audit 原日志结论一致：原模型（L 系列）质量随 R 先升后饱和，最佳值取决于任务串行深度/训练预算，而非固有 2–3 轮周期。

**边界**
- 这是 **replica（ga2 变体，非原权重）**；原模型权重仍缺失；不能写成“原模型实测 hidden 周期”。
- **仅 seed0**；未补 seeds 1,2（预注册未触发）；9000 步 LONG 未跑。R10 为单点尾部（见 §10）；**R9 未跑**（窗口时钟）。
- hidden 轨迹只在 eval 的 20 个 val batch（327,680 tokens）上统计；未做每个 token 的逐轮 lag 分布/逐层探针；`norm_f(h_r)` readout 不等同于中间轮专门训练；但作为 logit lens 是标准诊断。
- L0 无 MoE、无 step-emb；若用户原始“2–3 轮最好”来自带 MoE 路由/step-emb/不同模型，本 replica 不覆盖。
- ga2 与 exact 的差异只在 bf16 微批归约/矩阵分块；R1 几乎逐点复现（Δfinal 4e-5），R2–R8 除 R6 离群轨迹外 Δfinal ≤0.004 → 作为 replica 可信；但**不宣称 exact-bs32 已跑通**（exact 因 15.7GB 被停）。

---

## 9. 产物 / 复现

**目录** `E:\file\ai\survive\arch_test\legacy_loop_replica_ga2\`（全部新 `legacy_` 前缀）：
- `legacy_L0_R{1,2,3,4,5,6,7,8,10}_s0.metrics.json`：每 R 的 args/cfg/variant/train（wall、alloc/res、nvidia、原对照、周期偏差）、每 eval 点（step 499..2999 + final）的 rounds CE/acc、hidden lag/delta/period、routing=N/A。
- `legacy_L0_R{...}_s0.pt`：ckpt（`cfg/state/loop/tag/val_loss/seed/replica/variant/micro_bs/grad_accum/eff_bs`；与旧 `probe_loop.py` 兼容 key）。
- `legacy_L0_R{...}_s0.train.jsonl`：每 50 步 train loss/lr/tok_s/wall。
- `legacy_summary_L0.json`：跨 R 表 + E1–E5 判定 + escalation flag（最终版在 R10 后重生成）。
- `legacy_run.log`（各进程 log 追加）与 `../legacy_loop_replica_ga2_console.log`（完整 console）。
- 预注册/ smoke：`legacy_loop_replica_prereg.md`、`legacy_loop_replica_smoke/`（CPU：trace/eval/RNG 等价；smoke 数字无科学含义）。
- exact 目录 `legacy_loop_replica/` 为空（未成功跑完 exact R1；exact R1 的 15.68GB/停于 step~1000 见 §2）。

**复现（低显存）**
```powershell
# 每个 R 单独进程（避免上一 R retained cache 被门禁 double-count）；示例 R=8
D:\python1123\python.exe E:\file\ai\survive\arch_test\legacy_loop_replica.py --R-list 8 --seeds 0 --steps 3000 --bs 16 --grad-accum 2 --out-dir E:\file\ai\survive\arch_test\legacy_loop_replica_ga2 --mem-cap-gb 12.4 --mem-margin-gb 0.65
# 汇总全部已完成 R
D:\python1123\python.exe E:\file\ai\survive\arch_test\legacy_loop_replica.py --summarize-only --R-list 1,2,3,4,5,6,7,8,10 --out-dir E:\file\ai\survive\arch_test\legacy_loop_replica_ga2
```
- 注意：`--summarize-only` 的 `--R-list` 需列全已有 R（脚本不自动扫描）；`--seeds 0`。
- 预注册的 `--mem-cap-gb 12.4 --mem-margin-gb 0.65` 是 lead 窗口内放宽（默认 12.0/0.75）；**exact bs32 即使独占也 15.7GB → 不要再用 `--bs 32` 跑**。

---

## 10. R10 尾部结果（09:31:03–09:38:28，已完成）

- **final val 1.51092**（final acc .6200；`.620`），**9 个已完成 R 中名义最优**（比 R5 1.51129 好 0.00037、比 R8 1.51169 好 0.00077、比 R4 1.51276 好 0.00184、比 R6 1.51455 好 0.00363；差异均在平台噪声量级）。
- wall **443.7 s**（原无 R10；按 R4/R6/R8 线性外推 ~381.9s，约 1.16×）；peak alloc **10.138GB** / reserved **11.530GB** / nvidia-smi 观测峰值 **11.95GB**（`nvidia_smi_after` 11.945GB）——**全程最高 11.95GB，仍 ≤12GB**；结束后 GPU 623MiB / 0%，无残留进程（由 lead 放行给其他人）。
- 逐轮 readout CE=[6.873, 5.357, 4.265, 3.543, 3.073, 2.764, 2.557, 2.416, 2.319, 2.251]；acc=[.268, .334, .399, .444, .473, .493, .507, .516, .522, .526]；**best round = 10（CE/acc 均是）**；单调下降/上升，无 2–3 内部峰。
- hidden centered lag1..5=[.9912, .9723, .9466, .9156, .8788]；delta lag1..5=[.9658, .9345, .8905, .8429, .7870]；均随 lag 单调下降。period2 excess level −.0189 / delta −.0313；period3 level −.0256 / delta −.0440；**全负**，无 period-2/3。范数 ‖h_r‖/‖h_1‖ 1→2.67；增量 ‖Δ_r‖/‖h_1‖ r2 .296→r10 .223（逐渐变小）→ 收敛。
- 结论：R10 进一步确认 **R4–R10 平台**：没有 2–3 峰、没有 R>3 退化、没有 period-2/3；R10 名义最优但仅好 0.0004–0.0036，属平台噪声。`legacy_summary_L0.json` 已在 09:43:02（首次 09:38:50；09:43:02 校正 variant 标签） 重生成（E2 best_R=10；E3 0/6；E4 0/5；overall False；escalation False）。

**窗口结束状态**：09:38:28 最后一个 R 完成；无 python 进程由我保留（我的后台 job 已结束）；GPU 观测 623–977MiB / 0%（仅桌面/系统基线）；未启动 R9（记录为未跑）；未启动 seeds 1/2 或 9000 步（预注册未触发）。

---

*只读声明：旧 `survive/lm_loop.py`、`lm_data.py`、`lm_train.py`、`lm_model.py`、旧数据/旧日志/旧权重未改；本报告与 ga2 输出均为新增 `legacy_*`，不修改总报告。*



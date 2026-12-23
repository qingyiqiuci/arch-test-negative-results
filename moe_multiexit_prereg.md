# MoE 宽度 × 共享主干多出口（speak/act/think）× 自适应 think：预注册（Round-25 追加，新实验）

> **写定时间：2026-12-23 19:27（Asia/Shanghai），先于任何 pilot/正式训练。** 作者：fork-runner（受 lead 指派）。
> 新文件前缀 `moe_multiexit*` / ckpt `moe_me_ckpt_*`；**不改任何旧文件/旧 ckpt**。
> Pilot 结果与 H 选择追加在 §P（不改本节判据/假设）；最终结果见 `moe_multiexit.md`、`moe_multiexit_runs.json`、`moe_multiexit_summary.json`。toy proxy，不宣称 LLM/AGI。

## 0. 问题与设计动机

现有 `fork` 8-key 表 + 18-token 查询任务上：5-hop（`think=v^5(q)`）对 LoRA R8 已近饱和（`fork_more` LoRA R16 think≈.996–.999；F4 dense 异构 think .9936）。本实验问三件事：

- **H1（MoE 宽度）**：把共享主干（trunk 4 + 共享 branch 栈 8 = 12 个 block）的 FFN 换成 **稀疏 top-1/top-2 MoE（E=4, expert d_ff=256）**，在**总参数 ≈ densewide（d_ff=1024）**、**active FFN 更小**的情况下，能否达到与 densewide 相当（或优于其与 dense narrow 之间）的质量？还是稀疏路由在这个 toy 上反而更差/不稳？
- **H2（多出口质量/成本）**：分支深度异构 `[speak=2, think=8, act=4]`（多出口）vs 同深度 `[8,8,8]`（全深度、无早退），早退出口是否损失质量？省多少 FLOPs？
- **H3（自适应 think）**：在 think 分支深度 4 加辅助早答头 `think@4`（同目标 `v^H(q)`）；门控“think@4 置信度 ≥τ → 停并采用早答，否则继续到 depth 8 用 think@8”——能否在几乎不降 think 准确率的前提下减少 think 分支的深度/FLOPs？若 think@4 本身接近 chance/无法区分对错，则如实报“无早期可退”。

## 1. 数据（新函数 `gen_data_hops`）

- 沿用 `fork_exits.gen_data` 的 8-key 表任务：`vals∈{0..7}^8`；输入 `[0,v0,1,v1,...,7,v7,q,SEP]`（18 tokens；SEP=8）；`speak = v[q]`（8 类）。
- **think = v^H(q)**：从 `q` 出发在值表上迭代 H 次（`u←v[u]`，H 次；`u_1=v[q]`）。`act = digitize(v^H(q), [2,5,7])`（4 类，与 5-hop 旧 `act_mode="think"` 同一定义）。
- `gen_data_hops(n, seed, hops, act_mode="think", device=DEV)` → `(X, speak, think, act)`（与旧 `gen_data` 同顺序）。**固定数据 seed**：train `seed=101, n=24000`；test `seed=202, n=3000`；val（仅 H3 gate 选 τ）`seed=303, n=2000`。**所有变体/seed 用同一数据**。
- H 候选 **6/7/8**（按 §P pilot 规则选定后冻结）。目标：dense 基线 think 有 headroom（约 .65–.92），避免 5-hop 饱和；H 过大（think→chance）则 H3 无意义。

## 2. 模型（新 `MoEMultiExitModel`，`moe_multiexit.py`）

- **共享主干**：trunk **L=4** 个 block + 共享 branch 栈 **R=8** 个 block → **全部 12 个共享 block 可选 dense 或 MoE**。
  - dense block：`fork_exits.Block`（RMSNorm + CausalAttn + FFN；d_ff=256 或 1024）。
  - MoE block：`ln1 → CausalAttn → ln2 → MoEFFN`；**MoEFFN = E=4 个专家（每个 d_ff=256）+ router `Linear(d,4)`**；**稀疏实现**：只对路由到的 token 调对应专家的 fc1/silu/fc2（`index_select`/`index_add_`，**不**像旧 `TopKMoE` 那样全专家都算）；top-1 每 token 1 个专家（gate=router softmax 选中概率），top-2 每 token 2 个专家（gate=top-2 概率归一化后加权）。**路由统计**：expert usage（fraction of assignments）、usage_max、usage_entropy、mean router entropy、mean kept-gate mass。
  - **aux**：Switch 式 load-balance `aux = E · Σ_e f_e · p_e`（f_e=assignments 占比，p_e=mean router prob），对一个 forward 内**所有被执行 MoE block 调用取平均**；训练 loss 加 `0.02·aux`（dense 变体 aux=0）。
- **branch 适配**：每个分支 b 仍共享 base block + **每 branch LoRA r16**（`fork_exits.LoRABranch`，α=16）：
  - `model.loras[b][i]`，b=0 speak / 1 think / 2 act；i=0..branch_depths[b]−1。分支 b 使用 `branch[0..depth_b−1]` 与自己的 `loras[b][i]`。
  - dense block：`block_lora(base, z, lora)`（与 F4/旧 LoRA 相同：LoRA 加在 qkv/o/fc1/fc2）。
  - **MoE block**：attention 用 `block_lora` 的 LoRA（qkv/o）；**FFN 的 LoRA** 在稀疏 MoE 输出之外作为**分支专属低秩 FFN 残差**施加：`moe_out + scale·fc2_B(fc2_A(silu(fc1_B(fc1_A(h)))))`（所有 token；r16，d_ff=256 与 expert 同宽）。即 LoRA 的 fc1/fc2 未被丢弃；top-2 时低秩残差只加一次。此定义为预注册选择；MoE 变体的 LoRA FC 参数与 dense_het 同尺寸（d_ff=256）。
  - 说明：densewide（d_ff=1024）的 LoRA FC 形状随 base d_ff=1024（LoRABranch 的 fc1_B/fc2_A 为 1024 宽）→ 参数/active FLOPs 如实计入；MoE 的 LoRA FC 为 256 宽（与 active expert 同宽）。这是“LoRA 适配 base”的自然结果，报告参数差异时列出。
- **多出口 head 顺序 [speak, think, act]**：
  - `heads[0]`：speak head（8 类），读 **speak 分支 depth 2**；
  - `heads[1]`：think head（8 类），读 **think 分支 depth 8**；
  - `heads[2]`：act head（4 类），读 **act 分支 depth 4**；
  - **`think4_head`**（8 类）：读 **think 分支 depth 4** 的中间状态（`think@4`；与 think@8 同目标 `v^H(q)`）；训练加 `0.5·CE(think@4)`。
  - `branch_depths` 按 [speak, think, act]：**het = [2, 8, 4]**；**hom = [8, 8, 8]**（hom 的 think4 仍为 think 分支 depth 4 中间头/aux；主出口全在 depth 8）。
- **变体（6 个；5 必需 + 1 可选）**：

| variant | 12 个共享 block FFN | active FFN/block/token（前向） | depths [speak,think,act] | 预期参数（实现后以实测为准） |
|---|---|---|---|---:|
| `dense_het` | dense d_ff=256 | 1×256 | [2,8,4] | ~1.94M |
| `densewide_het` | dense d_ff=1024 | 4×256 | [2,8,4] | ~4.6M |
| `moe1_het` ★核心 | sparse top-1 MoE E=4, expert d_ff=256 | 1×256（+router） | [2,8,4] | ~4.3M |
| `moe2_het` | sparse top-2 MoE E=4, expert d_ff=256 | 2×256（+router） | [2,8,4] | ~4.3M |
| `moe1_hom` | 同 moe1 | 1×256 | [8,8,8] | ~4.55M |
| `dense_hom`（可选，时间允许） | 同 dense_het | 1×256 | [8,8,8] | ~2.17M |

- **MoE 与 densewide 参数匹配是近似的**（router + experts 对 LoRA FC 宽度差；报告逐项 params/FLOPs，不强行调宽）。

## 3. 训练 recipe（同 #4d；lead 指定 loss）

- 24k train（seed101）/3k test（seed202）；bs=256；**1000 步**；AdamW lr=1.5e-3，cosine→1e-4，warmup=100，wd=0.01；grad clip 1.0；trunk=4、R=8、LoRA r16、d=128、4 heads；seeds 0,1,2；batch 采样 generator `seed*701+3`（与 fork 系一致）；`set_seed(seed)`。
- **loss = CE_speak@2 + CE_act@4 + CE_think@8 + 0.5·CE_think@4 + 0.02·aux**（MoE；dense 无 aux 项）。**注意**：与 #4d 的 `/3` 平均不同，这里按 lead 指定取**不除 3 的和**（+0.5 aux head + aux 项）；全部变体同式，确保可比。记录最后 50 步均值及分项（speak/act/think/think4/aux）。
- `think@4` 目标：最终 `think = v^H(q)`（**不是** v^4(q)）；gate 停在 4 时采用 think@4 的 argmax 作为答案。

## 4. Pilot 规则（seed0；先跑，结果记 §P）

- **候选**：H∈{7,8}；`dense_het` 与 `moe1_het` 各跑 seed0，1000 步（4 runs）；另加 **`dense_het` H=5 seed0 sanity**（对照 F4 `fork_more_f4_ckpt_het_R8_s0.pt` 的 5-hop dense 参照：s0 test think .9927 / act .9910 / macro .9946；注意本实验 loss 与 F4 有差（+0.5 CE think4、不除 3），只作 sanity 近似，不要求逐位复现）。
- **H 选择规则（仅看 `dense_het` seed0 think）**：
  1. 先在 H=7,8 中找 **dense think ∈ [.65, .92]** 的 H；若有多个 → **取较大的 H**（更大 headroom）。
  2. 若 7,8 **都 > .92** → 追加 `dense_het` H=9（必要时 H=10），直到进入 [.65,.92]（或在某 H 掉到 <.65 时停止，取上一 H）；选其中的最大 H 使 dense think∈[.65,.92]。
  3. 若 7,8 **都 < .60** → 追加 `dense_het` H=6；若 H=6 ∈ [.65,.92] 选 6；若 H=6 > .92（罕见）→ 在 {7,8} 中选 dense think 较高者；若 H=6 仍 <.60 → 选使 dense think 最接近 [.65,.92] 的 H（并明确标注 out-of-range，不擅改假设）。
  4. 若只有一个 H 在区间 → 选它。**不按 MoE 结果挑 H**（H 由 dense 基线 headroom 定）；H 冻结后全部变体/seed 同 H。
- pilot 完成后：**立刻回报 lead**（H 选择、pilot 表：dense_het/moe1_het 的 speak/think/act/think@4/macro/aux/usage、训练耗时、ETA）。若时间允许且 lead 不反对，按本预注册自动继续最终矩阵（不挑 seed、不因 MoE 差而停）。
- **若 pilot 显示 `think@4` 接近 chance**：保留 think@4 头并照常训练，报告“H3 无早期可退”（gate 的 stop 比例/收益如实报）；**不临时改 depth**（仅可加 `think@6` exploratory 中间头，若成本低；默认不加，除非 lead 要求/时间允许，且明确标 exploratory）。
- 若 MoE 明显差/不稳：如实报，仍跑完 3 seeds 最终矩阵，不挑 seed、不删变体。

## 5. 评估与指标（final）

- test acc（3000）：**speak**（depth2）、**think**（depth8）、**act**（depth4）、**think@4**（think 分支 depth4）、**macro** = mean(speak, think, act)（4 类 macro4 口径）；另报 val（seed303, 2000）acc 对照。
- **act/think 置信度与 selective（descriptive）**：mean max-prob（act、think、think@4）；act 阈值 τ=0.9 时 coverage 与 error（acted 中的错误率）；不作为主要判据。
- **H3 自适应 think gate（仅 het；hom 的 think4 为 aux 头，仍记录其 acc 但标 early_exit_available=False）**：
  - τ 网格 {.5,.6,.7,.8,.9,.95,.98,.99,.995,.999}；在 **val（seed303, 2k）** 选 τ：约束 `val gated think acc ≥ val think@8 acc − 0.005`，在此约束下**最大化 val stop 比例**（并列取较高 τ）；无可行 τ（连 τ=.999 都掉 >0.5pp）→ τ=1.0（永不早停）。
  - 在 **test（3k）** 报告：stop_frac、gated think acc、think@8 acc（Δ）、think@4 acc、平均 think 分支深度 = 4·stop + 8·(1−stop)、think-only FLOPs 相对 always-think8 = stop·F(think4_only)/F(think8_only) + (1−stop)、full-forward FLOPs 相对 always-full（用实测 FLOPs 替换 think 路径）；另报固定 τ=0.9 的 stop_frac/gated acc（次要 descriptive）。若 val 下 think@4 与 think@8 均接近 chance → 写“无早期可退（H3 不成立）”。
- **FLOPs（`torch.utils.flop_counter.FlopCounterMode`，eval、batch=32、per-seq，另 `moe_multiexit_flops.json`）**：对每个 variant 测：`full`（一次 `model(X)` 全 4 头：trunk 1 次 + 三分支 2+8+4=14 层 → 18 block 应用）、`speak_only`（trunk+speak2）、`act_only`（trunk+act4）、`think8_only`（trunk+think8）、`think4_only`（trunk+think4）、`speak_act`（trunk+speak2+act4）；报 `full` 与 `hetero exits` 相对 FLOPs（相对 dense_het full / densewide full / hom full）、以及 MoE active 相对 densewide 的节省。FLOPs 与数据无关（top-k 固定 active 专家数）；同一 variant 各 seed 共用。
- **路由负载（MoE）**：eval 时统计 aggregate usage [4]、usage_max、usage_entropy、router entropy、kept-gate mass、aux；逐 seed 报告（跨 block/call 按 token 数加权）。dense 无。
- **3-seed 汇总**：mean±sd（ddof=1）；逐 seed 列出；不做显著性检验；方向计数（3/3）。
- **交付**：`moe_multiexit_runs.json`（每 run：variant, seed, H, branch_depths, params, flops, acc, conf/route/gate, train_seconds, final loss 分项…）、`moe_multiexit_summary.json`（变体×指标 mean±sd）、`moe_multiexit.md`（方法/预注册/§P pilot/结果/判读/偏差/边界/接口）、`moe_multiexit_flops.json`、`moe_me_ckpt_{variant}_s{seed}.pt`（本地，.pt 不入库）、`moe_multiexit.log`；pilot 原始 `moe_multiexit_pilot_*.json`。
- **给 async-runner 接口**：`moe_multiexit.py` 提供 `gen_data_hops`、`MoEMultiExitModel`、`load_ckpt(path)`（别名 `load_moe_ckpt`）、`trunk_forward`、`branch_layer_forward`、`branch_forward`、`exit_logits`、`forward_single_exit`、`build_stage_plan`/`run_stage`；ckpt 内含 `config`（variant/H/depths/…) 与 state_dict；**不做异步计时**（由 async-runner 用 ckpt 另做）。

## 6. 判读预设（描述性，无显著性检验；任何方向均如实报）

- **H1**：比较 `dense_het`（params ~1.94M, active FFN 1×256）、`moe1_het`（~4.3M, active 1×256）、`moe2_het`（~4.3M, active 2×256）、`densewide_het`（~4.6M, active 4×256）的 think/act/macro 与 FLOPs：
  - 若 `moe1_het ≈ densewide_het`（|Δmacro|≤0.5pp 且 think 差 ≤0.5pp）且 moe1 的 active FLOPs 明显低于 densewide → “**稀疏 MoE 以约 1/4 active FFN 达到 densewide 同档质量（参数匹配）**”（H1 支持）；
  - 若 `moe1_het` 明显低于 densewide（>0.5pp）且/或 moe2 才接近 → “MoE 需要 top-2/更多 active 容量才能匹配 densewide；top-1 在等参数下质量不足”（如实报，仍支持/部分支持/不支持按数据）；
  - 若 MoE 两变体都显著低于 densewide（或路由塌缩、不稳）→ “此 toy/1000 步下稀疏 MoE 宽度未兑现参数收益”（负结果）；报告 usage/entropy 以说明是否路由塌缩。
  - 与 dense_het 比：若 MoE/densewide 的 macro 提升 ≤0.5pp → “加宽/ MoE 无质量收益（已近饱和/受 H 限制）”。
- **H2**：het vs hom（同 FFN 类型）：macro4/speak/act 差 ≤0.5pp 且 full-forward FLOPs 明显更低（约 18/28≈0.64×）→ “多出口早退不损质量且省 FLOPs”；若 speak/act 明显下降 → “早退有质量代价”；think 相同 depth8 应≈同档（差异仅来自训练/参数）。
- **H3**：若存在 τ 使 stop 比例有实质（≥5%）且 val/test gated acc 与 think@8 差 ≤0.5pp → “自适应早停有正收益（省 think 深度/FLOPs）”；若 stop≈0 或 acc 掉 >0.5pp → “无安全早退：think@4 太弱/置信度不可分”；若 think@4 接近 chance → “该 H 下 depth4 无法早答，H3 不成立”。如实报 stop_frac/acc/FLOPs。
- **边界**：单一 toy 任务（8-key 表、H-hop 查询、18 tokens）、单一 H（pilot 选定）、d=128、1000 步、3 seeds、无显著性检验、无真实 LLM/动作/多卡；MoE 仅 1 种 aux 权重(.02)/E=4/无 dropless 调参；densewide 与 MoE 参数仅近似匹配；LoRA FC 宽度随 base d_ff（densewide 1024 vs MoE 256，已披露）；`act` 只是 think 值的 4 类粗化；不宣称架构优越/AGI。

## P. Pilot 结果与 H 选择（运行后追加；不改 §0–§6 判据）

**Pilot 运行：2026-12-23 19:29–19:34（2 个 toy 进程并行；GPU 4–6GB used）。** seed0、1000 步、同 §3 配方；`dense_het` H=5/7/8/9/10、`moe1_het` H=7/8（共 7 runs；原始 `moe_multiexit_pilot_a_runs.json` / `_b_runs.json`、`moe_multiexit_pilot_a.log` / `_b.log`；ckpt `moe_me_ckpt_pilot_{variant}_H{H}_s0.pt`）。

| variant | H | seed | speak | think | think@4 | act | macro | train_s（共享 GPU，仅附注） | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dense_het | 5 | 0 | 1.0000 | .9970 | .9970 | .9987 | .9986 | 41.8 | F4 s0 对照：think .9927/act .9910/macro .9946（sanity 接近；loss 口径略异，见 §3） |
| **dense_het** | **7** | 0 | 1.0000 | **.9303** | .9123 | .9370 | .9558 | 42.2 | ← **选中 H=7**（最接近 [.65,.92] 上界、headroom 最大） |
| dense_het | 8 | 0 | 1.0000 | .9313 | .9190 | .9383 | .9566 | 40.7 | 与 H=7 基本同档（>.92） |
| dense_het | 9 | 0 | 1.0000 | .9517 | .9457 | .9580 | .9699 | 46.6 | 按 §4 规则追加；**反而更高**（非单调） |
| dense_het | 10 | 0 | 1.0000 | .9483 | .9423 | .9587 | .9690 | 47.7 | 追加；仍 >.92 |
| moe1_het | 7 | 0 | 1.0000 | .9320 | .9300 | .9437 | .9586 | 136.6 | usage [.241,.247,.266,.247]、aux 1.0054；usage_max .294 |
| moe1_het | 8 | 0 | 1.0000 | .9297 | .9190 | .9400 | .9566 | 128.2 | usage [.252,.253,.263,.233]、aux 1.0067；usage_max .298 |

- **H 选择（仅看 dense_het seed0 think；不按 MoE 结果挑）**：H=7/8 的 dense think = .9303/.9313，**都超过 [.65,.92] 目标区间上界**（也都没到 lead 所说 >.95 的再加档线）→ 按 §4 规则 2 追加 H=9、10：.9517/.9483，**仍未落入 [.65,.92]，且非单调（H=9 反而高于 H=7/8）**。→ **pilot 未进入目标区间 [.65,.92]**；7–10 在 1000 步/p=8 下处于 ~.93–.95 平台，不再盲试 H=11/12（无下降趋势；时间盒优先）。**采用明确 fallback（预注册 [.65,.92] 区间规则之外的 fallback）：按 dense think 最低 / headroom 最大选 H=7**（.9303，距 1.0 约 7.0pp；H=8 .9313，差 0.1pp≈3/3000 题；H=9/10 更高、headroom 更小）。**不按 MoE 结果挑**：MoE1 H7 .9320 恰略高、H8 .9297 略低，两者近 tie（macro H7 .9586 vs .9558、H8 .9566 vs .9566），H 的选择只依据 dense_het 的 headroom。**Headroom 如实**：dense_het think 未达到理想 .65–.92（比上界高 1.0pp），按 fallback 选 H=7，不擅改主假设。
- **Pilot 读法（仅 seed0，探索性，n=1）**：`moe1_het` ≈ `dense_het`：H=7 think .9320 vs .9303、macro .9586 vs .9558；H=8 think .9297 vs .9313、macro .9566 vs .9566 → **top-1 MoE（4.32M 参数，2.23× dense_het）在 1000 步/该 H 上没有显示参数收益，但也未变差**；与 `densewide_het`（4.65M、4× active FFN）的对照留待 final。路由负载 H=7：usage [.241,.247,.266,.247]（近均匀 0.25）、usage_max .294、router entropy ~1.27（max ln4=1.386）→ 无塌缩。
- **`think@4`（H=7）**：dense .9123 vs think@8 .9303（−1.80pp）；moe1 .9300 vs .9320（−0.20pp）→ 远高于 chance（.125），**有早退空间**（非“无早期可退”）。Pilot gate（val 选 τ，规则见 §5）：dense τ=.80 → stop .877、gated .9300（vs .9303）；moe1 τ=.70 → stop .941、gated .9340（vs .9320）→ **H3 初显正信号**（仅 seed0；final 3 seeds 定）。
- **耗时**：dense_het ~41–48s/run；moe1_het ~128–137s/run（**H7 136.6s vs dense 42.2s ≈3.24×**，同两块 GPU 并行；含稀疏 Python 专家循环开销 + 2.23× 参数；仅附注、不作效率结论）。
- **结论**：H=7 冻结；final 矩阵 3 seeds × 6 variants（核心先做 `moe1_het`/`dense_het`/`moe1_hom`，再 `moe2_het`/`densewide_het`/`dense_hom`）。

# MoE 宽度 × 共享主干多出口（speak/act/think）× 自适应 think —— Round-25 追加实验（H=7）

> **2026-12-23；fork-runner（lead 指派；新文件前缀 `moe_multiexit*` / ckpt `moe_me_ckpt_*`，未改任何旧文件/旧 ckpt）。**
> 预注册：`moe_multiexit_prereg.md`（**2026-12-23 19:27 写定，先于任何 pilot 训练**；pilot 结果与 H 选择追加在 §P，不改判据）。代码：`moe_multiexit.py`。原始：`moe_multiexit_runs.json`（18 runs）、`moe_multiexit_summary.json`、`moe_multiexit_flops.json`、`moe_multiexit_pilot_{a,b}_runs.json`、`moe_multiexit_final_{a,b}_runs.json`、`moe_multiexit_*.log`、`moe_multiexit_verify.{py,json,log}`。ckpt：`moe_me_ckpt_{variant}_s{seed}.pt`（18 个，H=7，本地 `.pt` 不入库）。
> **范围**：toy proxy（8-key 表 + 18-token 查询、H-hop think、固定 1000 步、3 seeds）；**不做异步/wall-clock 计时**（由 async-runner 用同一 ckpt/接口另做 `moe_multiexit_bench.py`）。不宣称真实 LLM/动作/多卡/AGI。

---

## 0. 结论先行（TL;DR；3 seeds、H=7、1000 步）

| variant（3 seeds mean±sd） | params | active full FLOPs/seq | **think@8** | **think@4** | **act@4** | speak@2 | **macro4** | train_s（附注） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_het`（dense 256；[2,8,4]） | 1,938,588 | 100.3M | .9253±.0111 | .9108±.0049 | .9364±.0032 | 1.0000 | **.9539±.0047** | 50.5 |
| `densewide_het`（dense 1024；[2,8,4]） | 4,651,164 | 240.1M | .9233±.0018 | .9049±.0059 | .9316±.0059 | 1.0000 | **.9516±.0022** | 52.0 |
| **`moe1_het`**（top-1 E=4×256；[2,8,4]）★ | 4,317,900 | **100.6M** | **.9352±.0032** | .9228±.0077 | .9413±.0046 | 1.0000 | **.9589±.0009** | 161.4 |
| `moe2_het`（top-2 E=4×256；[2,8,4]） | 4,317,900 | 143.1M | **.9349±.0059** | .9241±.0089 | .9460±.0038 | 1.0000 | **.9603±.0032** | 104.9 |
| `dense_hom`（dense 256；[8,8,8]） | 2,184,348 | 158.0M | **.9376±.0071** | .9061±.0078 | .9559±.0053 | 1.0000 | **.9645±.0041** | 77.5 |
| `moe1_hom`（top-1 E=4×256；[8,8,8]） | 4,563,660 | 158.5M | **.9363±.0127** | .9064±.0149 | .9563±.0079 | 1.0000 | **.9642±.0068** | 157.5 |

（FLOPs = `FlopCounterMode` 实测 per-seq、batch 32、eval、全 4 头 `full` 前向；macro4 = mean(speak, think@8, act@4)。逐 seed 值见 §3.1；pilot 表见 §1/§P。）

**H1（MoE 宽度）—— 条件性正结果（不是“MoE 普适胜”）**：MoE1 het 优于 dense_het（同 active FLOPs，+0.50pp macro，3/3 方向）且优于 densewide（+0.73pp macro、42% active FLOPs）；**但 dense_hom 参数更低（2.18M）且 macro 更高（.9645 > .9589）；同深度 MoE 无增益（moe1_hom .9642 ≈ dense_hom .9645）；top-2 相对 top-1 无实质增益（+0.14pp macro，+42% active FLOPs）** → 不是 MoE 普遍更优。**墙钟（重要）**：naive 稀疏 Python 实现 **训练 wall 161s/run vs dense 50s/run（≈3.2×）**；async-runner 推理 bench 初步显示 **MoE 比 dense 慢约 2.3×**（以其终稿 `moe_multiexit_bench*` 为准）→ **MoE 的收益只在 FLOPs/参数/质量口径，不是墙钟优势（本实现下反而更慢）**。
- **top-1 MoE 以 ≈densewide 的参数、42% 的 active FLOPs，质量超过 densewide**：`moe1_het` vs `densewide_het`：macro **+0.73pp**（.9589 vs .9516；3/3 seeds 全部高于 densewide 任一 seed：.9586/.9599/.9581 vs max .9541）、think@8 **+1.19pp**、act **+0.97pp**、think@4 **+1.79pp**；参数 4.318M vs 4.651M（−7.2%）、**active full FLOPs 100.65M vs 240.1M = 0.419×（−58.1%）**、think8-only 65.9M vs 157.7M（0.418×）。
- **dense 加宽本身无效**：`densewide_het`（4.65M、240.1M）vs `dense_het`（1.94M、100.3M）：macro −0.23pp、think −0.20pp、act −0.48pp → 2.4× 参数/2.4× active FLOPs **没有质量收益（略低，噪声内）**。
- **top-1 MoE 在同一 active 预算下优于 dense narrow**：`moe1_het` vs `dense_het`：macro **+0.50pp**、think **+0.99pp**、act +0.49pp、think@4 +1.20pp；参数 2.23×，**active full FLOPs 100.65M vs 100.31M（+0.3%，实质相同）**（router 仅 +0.34M；每 token 每 block 仍 1 个 256 宽 expert）。
- **top-2 相对 top-1 只有小增益、代价 +42% active**：`moe2_het` vs `moe1_het`：macro **+0.14pp**（.9603 vs .9589；逐 seed 混合：.9640/.9584/.9584 vs .9586/.9599/.9581）、think −0.03pp（.9349 vs .9352）、act +0.47pp（.9460 vs .9413）、think@4 +0.13pp（.9241 vs .9228）；同参数 4.318M，active full 143.1M = 1.42× moe1_het（仍为 densewide 的 0.596×）→ **top-2 质量略高但不显著、算力性价比低于 top-1**；若只看 het 内“接近全深度质量”：moe2_het macro .9603 vs hom .9642–.9645（−0.39∼−0.42pp），active 143.1M vs 158.0–158.5M（−9.4∼−9.7%）。
- **同深度（hom）时 MoE 无额外收益**：`moe1_hom`（4.56M）vs `dense_hom`（2.18M）：macro .9642 vs .9645（**−0.03pp，打平**）、think −0.13pp、act +0.04pp、think@4 +0.03pp；active 158.5M vs 158.0M（≈同）、参数 2.09×。→ 完整深度下 dense narrow 已到 ~.964 平台，MoE 宽度/参数没有增益。**MoE 的收益只在多出口异构（het）设置下出现**（moe1_het vs dense_het +0.50pp；moe1_hom vs dense_hom ≈0）。
- 路由健康（无塌缩）：`moe1_het` usage **[.242,.230,.268,.259]**（≈均匀 .25）、usage_max .299±.008、usage_entropy 1.371（max ln4=1.386）、router_entropy 1.275、kept_gate .397、aux 1.0069；`moe2_het` usage [.253,.244,.246,.256]、usage_max .284±.004、usage_entropy 1.378、router_entropy 1.129（top-2 更尖）、kept_gate .752、aux 1.0079；`moe1_hom` usage [.241,.249,.262,.249]、usage_max .292±.008、usage_entropy 1.374、router_entropy 1.277、kept_gate .400、aux 1.0055。

**H2（多出口质量/成本）—— 不是免费午餐；有条件的 trade-off**：
- **het vs hom（同 FFN 类型）**：`dense_het` vs `dense_hom`：macro **−1.06pp**（.9539 vs .9645）、think@8 **−1.22pp**、act@4 **−1.94pp**（speak 均 1.0）；`moe1_het` vs `moe1_hom`：macro **−0.53pp**（.9589 vs .9642）、think@8 −0.11pp、act@4 −1.50pp。→ **MoE 下早退的代价更小（−0.53pp vs −1.06pp macro）**。
- **换来的成本节省**：full-forward FLOPs `het/hom` = 100.3/158.0 = **0.635×**（moe1：100.65/158.5 = 0.635×；−36.5%）。exit-level：speak_only **31.1M**（0.20× hom full）、act_only **42.6M**（0.27×）、think8_only **65.7M**（0.42×）、full het 100.3M（0.635×）。即“只跑 speak”可省 80%；“speak+act” 42.6+31.1≈73.7M（0.47× hom full）；think 最贵。
- 判读：**多出口把全前向 FLOPs 降 36.5%，代价是 macro −0.5∼−1.1pp（act 早退损失最大 −1.5∼−1.9pp；think 在 MoE 下几乎无损 −0.11pp、dense 下 −1.22pp）**。不是“无损早退”；是否值得取决于目标（若只需 act/speak 或可接受 ~1pp macro 代价，则省 36.5%+）。**MoE1 + 多出口是更好的组合（.9589 比 dense_het +0.50pp；比 densewide +0.73pp 且 active 仅 42%）**。

**H3（自适应 think gate：think@4 置信度 ≥τ 停，否则继续到 8）—— 条件性正结果**：
- think@4（depth 4 早答头，与 think@8 同目标 `v^7(q)`）在 H=7 下 **.905–.924**（远高于 chance .125；比 think@8 低 0.2–3.2pp）→ **有 early-exit 空间**（非“无早期可退”）。
- 在 val(2k) 上按预注册选 τ（max stop s.t. val gated think acc ≥ val think8 − 0.5pp）；test(3k) 结果（3 seeds 均值）：

| variant | τ（均值） | test stop 比例 | test gated think | test think8 | Δ（gated−think8） | mean think 深度 | think-only FLOPs | gated full FLOPs | 固定 τ=.9（stop / gated） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dense_het` | .70 | .909±.034 | **.9233±.0076** | .9253 | **−0.20pp** | 4.36 | 0.681× | 0.791×（79.3M） | .837 / .9257（+0.04pp） |
| `densewide_het` | .70 | .893±.006 | **.9194±.0034** | .9233 | **−0.39pp** | 4.43 | 0.689× | 0.796×（191.1M） | .816 / .9232（−0.01pp） |
| `moe1_het` | .70 | **.929±.032** | **.9313±.0033** | .9352 | **−0.39pp** | 4.28 | **0.674×** | **0.786×**（79.1M） | .864 / .9343（−0.09pp） |
| `moe2_het` | .633 | **.947±.019** | **.9317±.0084** | .9349 | **−0.32pp** | 4.21 | 0.673× | 0.784×（112.3M） | .865 / .9349（0.00pp） |
| `dense_hom`（aux 头；非真早退） | .833 | .842±.032 | .9342±.0059 | .9376 | −0.33pp | 4.63 | 0.704× | 0.877×（138.6M） | .810 / .9362（−0.14pp） |
| `moe1_hom`（aux 头；非真早退） | .833 | .851±.046 | .9332±.0141 | .9363 | −0.31pp | 4.60 | 0.701× | 0.876×（138.8M） | .819 / .9350（−0.13pp） |

（mean think 深度 = 4·stop+8·(1−stop)（分支深度，不含 trunk 4 层）；think-only FLOPs 相对 always-think8 = stop·F(think4_only)/F(think8_only)+(1−stop)；gated full = full − think8_only + gated think-only。hom 变体的 think@4 只是 depth-4 aux 头、主出口在 depth 8：其 stop/gated 数字仅诊断——若要真早停需在 depth 4 截断 think 分支（不在本实现）；het 变体是实际可早退。）
- 判读：**在 H=7（think@4 足够强且置信度有区分度）上，自适应 gate 可在 test think 准确率代价 −0.20∼−0.39pp（均 ≤0.4pp）下，让 89–95% 的样本停在 think depth 4**（mean think 分支深度 4.2–4.4 vs 8）→ **think-only FLOPs 0.67–0.69×（−31∼−33%）**、**gated full-forward FLOPs 0.784–0.796×（−20∼−22%）**。固定 τ=.9 同样稳健（stop .82–.87、gated 与 think8 差 −0.14∼+0.04pp）。
- 逐 seed：`moe1_het` Δ（test gated−think8）＝ −0.77 / −0.60 / +0.20pp（2/3 负，幅度 ≤0.8pp）；`moe2_het` −0.03/−0.40/−0.53pp；`dense_het` −0.03/+0.23/−0.80pp。**val 选择只约束 val（由构造 ≤0.5pp），test 有波动（最大 −0.80pp）；不是“无损”**。
- 机制：gate 把“think@4 高置信”的样本停在 depth 4（这些样本 think@4 准确率更高），低置信的 ~7–11% 继续到 depth 8 修正 → gated 接近 think@8（差 −0.2∼−0.4pp）而不是 think@4（差 −1.0∼−1.5pp）。省的比例受 trunk 固定成本限制（trunk 4 层在所有路径都要跑）：think-only −33%、full −21%。**若 H 更大导致 think@4 接近 chance，则无早期可退**——本实验 H=7 不属此情形（7–10 hop 的 think@4 仍 .90–.95，见 §P）；如实保留该边界。

**质量排序（macro4）**：`dense_hom` .9645 ≳ `moe1_hom` .9642 ≳ `moe2_het` .9603 > `moe1_het` .9589 > `dense_het` .9539 > `densewide_het` .9516。**多出口 het 中：质量最高 `moe2_het`（.9603/143.1M/4.32M），性价比最高 `moe1_het`（.9589/100.6M/4.32M；比 moe2 仅低 0.14pp、active FLOPs −30%）**；**整体最强但最重：`dense_hom`（.9645/158.0M/2.18M，参数最低！）与 `moe1_hom`（.9642/158.5M/4.56M）**。→ 不宣称“MoE 普遍更优”：**dense narrow 全深度是强基线（参数仅 2.18M、.9645）**；MoE 的价值是“用 2.2× 参数但 active FLOPs 与 dense narrow 持平，在早退异构下补回约一半早退损失并反超 dense narrow +0.50pp；且达到 densewide 质量只需 42% active FLOPs”。**MoE 宽度 + 共享主干多出口 + 自适应 think 三者组合：`moe1_het`（性价比）/ `moe2_het`（het 质量）+ think@4 gate 是质量/算力折中**（moe1_het .9589→gated .9313 think 代价 −0.39pp 换 full −21%；moe2_het .9603→gated .9317、full −21.6%）。

---

## 1. 预注册、Pilot 与 H 选择（摘要；全文见 `moe_multiexit_prereg.md` §P）

- **预注册写定 19:27**（先于 pilot）；假设 H1 MoE 宽度、H2 多出口质量/成本、H3 自适应 think、边界均已写定。Pilot 19:29–19:34（2 toy 进程；seed0；1000 步）；final 19:35–19:57（2 进程；18/18 runs，**未超 20:00 硬时间盒**）。
- **Pilot 表（seed0；test 3k）**：

| variant | H | speak | think@8 | think@4 | act | macro | train_s（附注） |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense_het | 5（sanity） | 1.0000 | .9970 | .9970 | .9987 | .9986 | 41.8 |
| dense_het | 7 ← | 1.0000 | **.9303** | .9123 | .9370 | .9558 | 42.2 |
| dense_het | 8 | 1.0000 | .9313 | .9190 | .9383 | .9566 | 40.7 |
| dense_het | 9 | 1.0000 | .9517 | .9457 | .9580 | .9699 | 46.6 |
| dense_het | 10 | 1.0000 | .9483 | .9423 | .9587 | .9690 | 47.7 |
| moe1_het | 7 | 1.0000 | .9320 | .9300 | .9437 | .9586 | 136.6 |
| moe1_het | 8 | 1.0000 | .9297 | .9190 | .9400 | .9566 | 128.2 |

  - **H=5 sanity**：dense_het s0 think .9970 / act .9987 / macro .9986 vs F4 dense-het s0（`fork_more_f4_ckpt_het_R8_s0.pt`，5-hop）think .9927 / act .9910 / macro .9946 → 接近且略高；**loss 口径不同**（本实验 `CE_s+CE_a+CE_t+0.5·CE_t4` 不除 3；F4 为三者平均）→ 仅 sanity 近似，不要求逐位复现。
  - **H 选择**：dense_het H=7/8/9/10 think = .9303/.9313/.9517/.9483 → **均未落入 [.65,.92] 目标区间**（非单调；H=9/10 反而更高）。按预注册区间规则之外的**明确 fallback：按 dense think 最低 / headroom 最大选 H=7**（.9303，距 1.0 约 7.0pp；H=8 .9313 仅差 0.1pp≈3/3000 题；H=9/10 headroom 更小）。**不按 MoE 结果挑**（MoE1 H7 .9320 略高、H8 .9297 略低，近 tie；H7 macro .9586 vs .9558、H8 .9566 vs .9566）。→ **H=7 冻结**，final 全部 H=7。**Headroom 如实**：dense think .9303 未达理想 .65–.92（比上界高 1.0pp），是预注册 fallback（pilot 未入区间）；不擅改主假设。
  - Pilot 读数（n=1，仅探索）：moe1_het ≈ dense_het（H=7：think .9320 vs .9303；macro .9586 vs .9558），参数 2.23×/训练墙钟 ~3.24×（稀疏 Python 专家循环 + 参数；见 §4）→ 参数收益留 final 对照 densewide 判。
- **执行偏差摘要**：H 未入 [.65,.92]（fallback H=7）；loss 按 lead 指定为**和（不除 3）**+0.5·CE(think@4)+0.02·aux（与 #4d `/3` 不同）；分两 worker 并行写 `final_a`/`final_b` 后 merge；pilot 的 H=5/8/9/10 ckpt 保留为 `moe_me_ckpt_pilot_*`（不用于 final）。详见 §4。

---

## 2. 方法

### 2.1 数据（`gen_data_hops`，H=7 冻结）

8-key 表 + 18-token 查询：`vals∈{0..7}^8`；输入 `[0,v0,...,7,v7,q,SEP=8]`；`speak=v[q]`（8 类）；**`think=v^H(q)`**（自 q 迭代值表 H 次）；`act=digitize(think,[2,5,7])`（4 类）。固定：train `seed=101,n=24000`；test `seed=202,n=3000`；val `seed=303,n=2000`（仅 H3 选 τ）。`gen_data_hops(H=5)` 与旧 `fork_exits.gen_data(act_mode="think")` 逐位一致（smoke 校验；旧 5-hop 即 `u5`）。H=7 下 dense think 基线 .925–.938（有 ~6–7pp headroom；5-hop 时 .997 已饱和）。

### 2.2 模型（`MoEMultiExitModel`，`moe_multiexit.py`）

- **共享主干**：trunk **L=4** + 共享 branch 栈 **R=8**（共 12 个共享 block）。dense 变体：`fork_exits.Block`（d_ff=256 或 1024）；MoE 变体：`MoEBlock`（`ln1→CausalAttn→ln2→MoEFFN`）。
- **稀疏 MoE（`MoEFFN`）**：`E=4` 专家（每个 `Linear(d,256)→SiLU→Linear(256,d)`，d=128）+ router `Linear(128,4)`；**只对路由到的 token 跑专家**（`topi==e → nonzero → index_select → expert → index_add_`）；**不是旧 `TopKMoE` 的全专家都算**。top-1：每 token 1 个专家、gate=softmax 选中概率；top-2：每 token 2 个专家、gate=top-2 概率归一化加权。aux（Switch 式）：`aux = E·Σ_e f_e·p_e`（f_e=assignments 占比、p_e=mean router prob），对一个 forward 内所有被执行 MoE block 调用取平均；训练 `+0.02·aux`。**所有 12 个共享 block 都换 MoE**（trunk 4 + branch 8）。
- **branch 适配**：`model.loras[b][i]`（`fork_exits.LoRABranch`，r=16，α=16；b=0 speak/1 think/2 act；i<branch_depths[b]）。dense block：`block_lora`（LoRA 加在 qkv/o/fc1/fc2，与 F4 相同）。**MoE block**：attention 用 LoRA(qkv/o)；FFN 的 LoRA 作为**分支专属低秩 FFN 残差**加在稀疏 MoE 输出上：`moe_out + scale·fc2_B(fc2_A(silu(fc1_B(fc1_A(h2)))))`（r16，d_ff=256，所有 token；top-2 时只加一次）——LoRA 的 fc1/fc2 未被丢弃，且 MoE 与 dense 的 LoRA FFN 结构同构；**披露**：densewide 的 LoRA FC 宽度随 base d_ff=1024（多于 MoE 的 256 宽），参数差见 §3.1（densewide 4.651M vs moe1_het 4.318M）。
- **多出口**（`branch_depths`，顺序 [speak, think, act]）：**het=[2,8,4]**；**hom=[8,8,8]**。`heads[0]` speak(8 类)@speak 分支 depth2；`heads[1]` think(8 类)@think 分支 depth8；`heads[2]` act(4 类)@act 分支 depth4。**`think4_head`**（8 类）：think 分支 depth4 的早答头（同目标 `v^H(q)`）；训练 `+0.5·CE(think@4)`。**hom 的 think@4 仍为 depth4 的 aux 头**（主出口全在 depth8；只作诊断，不构成早退）。
- **参数**（实测）：dense_het 1,938,588 / densewide_het 4,651,164 / dense_hom 2,184,348 / moe1_het 4,317,900 / moe2_het 4,317,900 / moe1_hom 4,563,660。（dense_hom/moe1_hom 多 10 个 LoRA 模块=+245,760/…；moe1_hom=4,317,900+245,760。）
- **接口（给 async-runner；已同步）**：`load_ckpt(path)`→`(model, ck)`（别名 `load_moe_ckpt`）；`gen_data_hops`；`trunk_forward`、`branch_layer_forward`、`branch_forward`、`exit_logits`、`forward_single_exit`；**真融合 staged**：`fused_branch_init`、`fused_stage_forward(model,z,stage)`（活跃 branch hidden 拼 batch 共享 attention+稀疏 MoE；LoRA batched einsum）、`fused_full_forward`、`build_stage_plan`；`run_stage` 为逐 branch 顺序版（非融合）。**smoke 校验**：`fused_full_forward` vs `model(X)` max|Δ| ≤ 9.5e-7（6 变体）；`forward_single_exit`/`exit_logits` 与主前向 max|Δ|=0；ckpt roundtrip 同。`model(X, exits=...)` 返回 dict logits；`think4` 为 depth4 早答头 logits。**异步/wall-clock 计时由 async-runner 另做，本报告不含。**

### 2.3 训练（同 #4d 配方；lead 指定 loss）

24k train / 3k test；bs=256；**1000 步**；AdamW lr=1.5e-3 cosine→1e-4、warmup=100、wd=0.01；grad clip 1.0；`set_seed(seed)`；batch generator `seed*701+3`；seeds 0,1,2；数据 seed 固定（101/202/303）。
**loss = CE_speak@2 + CE_act@4 + CE_think@8 + 0.5·CE_think@4 + 0.02·aux**（dense aux=0）。**按 lead 指定取和、不除 3**（与 #4d 的 `/3` 不同；全部变体同式，内部可比）；think@4 与 think@8 同目标 `v^7(q)`。

### 2.4 评估 / FLOPs / H3

- test(3k) 与 val(2k) acc：speak、think@8、act@4、think@4、macro4=mean(speak,think,act)；逐 seed。
- **FLOPs**：`torch.utils.flop_counter.FlopCounterMode(display=False)`（eval、no_grad、batch 32、随机 18-token；top-k 固定 → active 专家数与数据无关；per-seq）；测：`full`（`model(X)` 全 4 头：trunk 一次 + 三分支 2+8+4=14 分支层 → 18 block 应用）、`speak_only`（trunk+speak2）、`act_only`（trunk+act4）、`think8_only`（trunk+think8）、`think4_only`（trunk+think4）、`speak_act`（trunk+speak2+act4）。缓存 `moe_multiexit_flops.json`。**解析校验**：trunk 4 层在每路径重复计；het full ≈ trunk+3 分支；`speak_act ≈ speak_only+act_only−trunk`（73.7 vs 31.1+42.6−? trunk 部分 15.7M→ 31.1+42.6−15.7=58? Hmm: speak_act measured 73.7M; speak_only 31.1 + act_only 42.6 = 73.7 → 表明各 exit 单独启动重复了 trunk（speak_only 含 trunk），而模型 full 中 trunk 只算一次；`speak_act` 是“两个 exit 分别独立跑”的 FLOPs 之和（各含 trunk）→ 73.7M。**注意**：`full`（一次模型调用共享 trunk）100.3M 而 `speak_only+act_only+think8_only`=31.1+42.6+65.7=139.4M（多算 3 次 trunk 与共享部分）→ 报告 full 用共享 trunk 口径；exit-level 为单 exit 独立运行口径（各含 trunk）。**相对成本**：full het = 100.3M；trunk 的重复成本：speak_only 31.1M 中 trunk≈? 可解析：trunk 4 层 per seq ≈ 4/18 of…? 不必；以实测为准。）
- **H3 gate**：val 选 τ∈{.5,.6,.7,.8,.9,.95,.98,.99,.995,.999}：stop if `conf(think@4) ≥ τ`；gated pred = think@4 if stop else think@8；约束 `val gated acc ≥ val think@8 acc − 0.005`；最大化 val stop（并列取大 τ）；无可行 → τ=1.0（stop 0）。test 报告：stop、gated acc、Δ vs think@8、mean think depth=4·stop+8·(1−stop)、think-only FLOPs 相对 always-think8、gated full FLOPs；另固定 τ=.9 次要。
- **路由统计**（eval test 3000 一次 forward，collect_stats）：expert usage（assignments 占比）、usage_max、usage_entropy（usage 分布的熵）、router_entropy（每 token softmax 熵均值）、kept_gate（选中 gate 概率和均值）、aux；跨 3 seed 均值。
- **置信/selective（descriptive）**：act/think/think4 的 mean max-prob；act 在 τ=0.9 的 coverage 与 error（acted 中错误率）。

---

## 3. 结果（H=7；18/18 runs；3 seeds mean±sd）

### 3.1 主表（test 3k；逐 seed 见括号；train_s 为共享 GPU 2 进程并行，仅附注）

| variant | params | active full FLOPs | think@8（逐 seed） | think@4 | act@4 | macro4（逐 seed） | train_s mean（逐 seed） |
|---|---:|---:|---|---:|---:|---|---:|
| dense_het | 1,938,588 | 100.3M | **.9253±.0111**（.9303/.9127/.9330） | .9108±.0049 | .9364±.0032 | **.9539±.0047**（.9558/.9486/.9574） | 50.5（54.4/48.3/48.7） |
| densewide_het | 4,651,164 | 240.1M | **.9233±.0018**（.9240/.9247/.9213） | .9049±.0059 | .9316±.0059 | **.9516±.0022**（.9541/.9507/.9501） | 52.0（52.0/52.7/51.4） |
| moe1_het | 4,317,900 | 100.6M | **.9352±.0032**（.9320/.9353/.9383） | .9228±.0077 | .9413±.0046 | **.9589±.0009**（.9586/.9599/.9581） | 161.4（158.6/176.2/149.6） |
| moe2_het | 4,317,900 | 143.1M | **.9349±.0059**（.9417/.9317/.9313） | .9241±.0089 | .9460±.0038 | **.9603±.0032**（.9640/.9584/.9584） | 104.9（106.8/105.5/103.0） |
| dense_hom | 2,184,348 | 158.0M | **.9376±.0071**（.9413/.9293/.9420） | .9061±.0078 | .9559±.0053 | **.9645±.0041**（.9659/.9599/.9677） | 77.5（77.3/77.1/78.2） |
| moe1_hom | 4,563,660 | 158.5M | **.9363±.0127**（.9437/.9437/.9217） | .9064±.0149 | .9563±.0079 | **.9642±.0068**（.9678/.9686/.9563） | 157.5（169.9/152.2/150.3） |

（speak 全部 1.0000±0；think@4 逐 seed：dense_het .9123/.9053/.9147；densewide .9117/.9007/.9023；moe1_het .9300/.9237/.9147；moe2_het .9343/.9193/.9187；dense_hom .9123/.9087/.8973；moe1_hom .9227/.9033/.8933。act 逐 seed：dense_het .9370/.9330/.9393；densewide .9383/.9273/.9290；moe1_het .9437/.9443/.9360；moe2_het .9503/.9437/.9440；dense_hom .9563/.9503/.9610；moe1_hom .9597/.9620/.9473。）
**关键 baseline 事实**：dense_het s0（.9303/.9558）与 pilot 完全一致（同 seed/同配方 → 可复现）；H=7 的 dense 基线 think ~.925–.938，**有 ~6–7pp headroom**（本实验要的“未饱和”成立；虽比 .65–.92 上界高 1pp）。

### 3.2 FLOPs 分解与相对成本（`FlopCounterMode` 实测 per-seq；batch 32；M = 1e6）

| variant | full | speak_only | act_only | think8_only | think4_only | speak_act | full / dense_het_full | full / densewide_full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense_het | 100.3 | 31.1 | 42.6 | 65.7 | 42.6 | 73.7 | 1.000 | 0.418 |
| densewide_het | 240.1 | 75.3 | 102.8 | 157.7 | 102.8 | 178.1 | 2.394 | 1.000 |
| moe1_het | 100.6 | 31.2 | 42.8 | 65.9 | 42.8 | 74.0 | 1.003 | 0.419 |
| moe2_het | 143.1 | 45.3 | 61.6 | 94.2 | 61.6 | 107.0 | 1.427 | 0.596 |
| dense_hom | 158.0 | 65.7 | 65.7 | 65.7 | 42.6 | 131.4 | 1.575 | 0.658 |
| moe1_hom | 158.5 | 65.9 | 65.9 | 65.9 | 42.8 | 131.8 | 1.580 | 0.660 |

- 读法：`full` = 一次 `model(X)` 全 4 头（trunk 共享一次 + 三分支 2+8+4 层）；`*_only` = 独立只跑该 exit（含 trunk）；`speak_act` = speak_only+act_only（各自含 trunk，故 73.7=31.1+42.6）。hom 的 speak/act/think 都需 depth8 → 各 65.7M。
- **MoE active 成本**：top-1 = 100.6M ≈ dense_het 100.3M（+0.3%，router）；top-2 = 143.1M（1.42× top-1；每 token 2 专家）；densewide = 240.1M（4× expert 宽）。**moe1_het full = densewide 的 41.9%**，moe2_het = 59.6%。
- **多出口 vs 全深度**：het full / hom full = 100.3/158.0 = **0.635**（moe1：100.65/158.5 = 0.635）。exit 级：speak_only 31.1M = 0.20× hom full；act_only 42.6M = 0.27×；think8_only 65.7M = 0.42×。→ 多出口省 36.5% full FLOPs；若只要 speak 或 act 单出口更省（0.20×/0.27×）。

### 3.3 H1：MoE 宽度（对比表；3-seed mean）

| 对比 | Δthink@8 | Δact@4 | Δthink@4 | Δmacro4 | params 比 | active full FLOPs 比 | 3/3 seeds 方向 |
|---|---:|---:|---:|---:|---:|---:|---|
| **moe1_het − densewide_het** | **+1.19pp** | +0.97pp | +1.79pp | **+0.73pp** | 4.318/4.651 = 0.928× | **0.419×** | macro: moe1 3/3 > densewide 任一（min .9581 > max .9541）；think 3/3 >（min .9320 > max .9247） |
| **moe1_het − dense_het** | **+0.99pp** | +0.49pp | +1.20pp | **+0.50pp** | 2.227× | **1.003×**（≈同） | macro 3/3 >（min .9581 > max .9574）；think 2/3 >（.9320/.9353/.9383 vs .9303/.9127/.9330；s0 低于 dense s2 .9330） |
| moe2_het − moe1_het | −0.03pp | +0.47pp | +0.13pp | **+0.14pp** | 1.000× | **1.422×** | macro 2/3 高（.9640/.9584/.9584 vs .9586/.9599/.9581）；think 混合 |
| moe2_het − densewide_het | +1.16pp | +1.44pp | +1.92pp | **+0.87pp** | 0.928× | **0.596×** | macro 3/3 >（min .9584 > max .9541）；think 3/3 >（min .9313 > max .9247） |
| densewide_het − dense_het | −0.20pp | −0.48pp | −0.59pp | **−0.23pp** | 2.399× | 2.394× | macro 2/3 低（.9541<.9558? .9541<.9558; .9507<.9486? no .9507>.9486; .9501<.9574）→ 无增益（略低） |
| moe1_hom − dense_hom | −0.13pp | +0.04pp | +0.03pp | **−0.03pp** | 2.089× | 1.003× | 打平（macro 3 seeds: .9678/.9686/.9563 vs .9659/.9599/.9677；2/3 高? s0,s1 high, s2 low）→ 无增益 |

- **H1 判定（预注册读法）**：`moe1_het ≈ densewide_het` 甚至 **超过**（macro +0.73pp、think +1.19pp），且 active FLOPs 仅 **41.9%**、参数 −7.2% → **支持“稀疏 top-1 MoE 以约 1/4 active FFN 达到并略超 densewide 同档质量（参数匹配）”；同时比 dense narrow 高 +0.50pp macro / +0.99pp think（active 持平、参数 2.23×）**。`moe2_het` 相对 top-1 只有 +0.14pp macro、代价 +42% active → **top-2 不是性价比点（小增益、不显著）**；但 top-2 的 act/think@4 略高（+0.47/+0.13pp）。**dense 加宽无效**（−0.23pp）。**hom 下 MoE ≈ dense（−0.03pp）→ MoE 的收益只在早退异构下**。
- **路由无塌缩**：usage 近均匀、entropy 接近 ln4（1.371 vs 1.386）、usage_max ≤.299；aux ≈1.006（理想平衡~1.0）。未见“部分专家饿死”或“路由全堆一个专家”。top-2 router_entropy 1.129 < top-1 1.275（top-2 分布更尖，符合预期）；kept_gate .752（top-2 概率和）。
- **边界**：densewide 与 MoE 参数匹配是近似的（densewide 4.65M vs moe1 4.32M；LoRA FC 宽度随 base d_ff 1024 vs 256 已披露）；单 H=7、1000 步、3 seeds、无显著性检验；MoE 仅 1 种 aux=.02、E=4、无容量因子/负载损失调参；top-1/top-2 gate 实现为本实现定义（top-1 取选中专家 softmax 概率；top-2 取 top-2 归一化）。**不外推“MoE 普遍优于 dense”。**

### 3.4 H2：多出口质量/成本（het vs hom；3-seed mean）

| 对比 | Δthink@8 | Δact@4 | Δthink@4 | Δmacro4 | full FLOPs het/hom | 3 seeds 方向（macro） |
|---|---:|---:|---:|---:|---:|---|
| **dense_het − dense_hom** | −1.23pp | −1.94pp | +0.47pp | **−1.06pp** | 100.3/158.0 = **0.635×** | het 3/3 低（.9558/.9486/.9574 vs .9659/.9599/.9677） |
| **moe1_het − moe1_hom** | −0.11pp | −1.50pp | +1.64pp | **−0.53pp** | 100.65/158.5 = **0.635×** | het 3/3 低（.9586/.9599/.9581 vs .9678/.9686/.9563） |

（think@4 在 het 高于 hom：因为 het 的 think@4 是真实的 depth4 早答头并参与 gate 统计；hom 的 think@4 只是 aux 头，hom 的 think 主出口 depth8。act@4 vs hom 的 act@8：−1.94pp（dense）/−1.50pp（moe1）；think@8：dense −1.23pp、moe1 −0.11pp → MoE 下 think 深度不受早退影响（同样 depth8），但共享主干被 speak/act 浅分支共训对 dense 的 think 有 −1.2pp 影响。）
- **H2 判读**：多出口早退**不是无损**：换来 full-forward FLOPs **−36.5%**（0.635×）与 exit 级大幅省（speak_only 0.20× hom full、act_only 0.27×），代价 macro −0.53pp（MoE）/ −1.06pp（dense），主要来自 act@4（−1.5∼−1.9pp），speak 无损（1.0）；think 在 MoE 下几乎无损（−0.11pp）。**MoE 下早退代价约减半**（−0.53 vs −1.06pp macro）→ “MoE 宽度 + 多出口”组合优于任一单独（moe1_het .9589：比 dense_het +0.50pp，比 densewide +0.73pp 且 active 42%，比 moe1_hom 只低 0.53pp 但 full −36.5%）。**若任务只关心 speak/act 或能接受 ~1pp macro 损失，多出口划算；若最重 think/macro 且预算允许，hom（尤其 dense_hom）质量更高**。不外推“多出口无损”。

### 3.5 H3：自适应 think gate（val 选 τ；test 3k；3-seed mean±sd）

（见 §0 表；要点重列）
- think@4 vs think@8 差（3-seed mean）：dense_het −1.45pp、densewide −1.84pp、moe1_het −1.24pp、moe2_het −1.08pp、dense_hom −3.15pp、moe1_hom −2.99pp → **het 下 think@4 与 think@8 只差 1.1–1.8pp**（hom 的 think@4 是 aux 头，差 ~3pp）。
- **het 结果**：stop **.89–.95**（moe2 .947 / moe1 .929 / dense .909 / densewide .893）；test gated think = **.9194–.9317**，Δ vs think@8 = **−0.39pp(moe1) / −0.32pp(moe2) / −0.20pp(dense) / −0.39pp(densewide)**；mean think 分支深度 4.21–4.43（vs 8）；think-only FLOPs **0.673–0.689×**（−31∼−33%）；gated full FLOPs **0.784–0.796×**（−20∼−22%；绝对 79.1M dense/moe1、112.3M moe2、191.1M densewide）。
- 逐 seed Δ：moe1_het [−0.77,−0.60,+0.20]pp；moe2_het [−0.03,−0.40,−0.53]pp；dense_het [−0.03,+0.23,−0.80]pp；densewide [−0.10,−0.57,−0.50]pp → 多数为负但 ≤0.8pp；**val 约束只保证 val ≤0.5pp，test 有波动**。
- **固定 τ=.9（不依赖 val 选）**：stop .816–.865（het），gated 与 think@8 差 −0.14∼+0.04pp → 稳健；可作为部署简单规则（τ=0.9：moe1_het stop .864、gated .9343；moe2_het .865/.9349；dense_het .837/.9257）。
- **判读**：**正结果（条件性）**：H=7 的 think@4 足够强（.905–.924）且置信度有区分度 → gate 以 **~0.2–0.4pp think 代价**省 **~1/3 think 路径 FLOPs（full −21%）**；若要求 think 准确率严格不降（≤0.1pp）则不行；若 H 更大使 think@4→chance 则“无早期可退”（本实验 7–10 hop 的 think@4 仍 .90–.95，未触发；如实保留边界）。**hom 的 think@4 只作 aux**：数字仅诊断（若将来在 hom 实现 depth4 截断，think-only 可 ~0.70×、full ~0.876×；省得比 het 少，因为 hom full 更大且 act/speak 不早退）。

### 3.6 置信度 / selective（descriptive；3-seed mean）

| variant | act conf | act cov@.9 | act err@.9 | think conf | think@4 conf |
|---|---:|---:|---:|---:|---:|
| dense_het | .964 | .895 | .0215 | .960 | .940 |
| densewide_het | .955 | .866 | .0160 | .954 | .931 |
| moe1_het | .969 | .911 | .0217 | .967 | .951 |
| moe2_het | .969 | .905 | .0200 | .967 | .952 |
| dense_hom | .977 | .929 | .0154 | .965 | .929 |
| moe1_hom | .977 | .931 | .0186 | .965 | .934 |

（act conf=mean max-prob；cov@.9=conf≥.9 的比例；err@.9=其中错误率。仅描述；未做正式 selective 风险/abstain 判据。）

---

## 4. 偏差、限制与边界

- **H=7 来自 fallback**：pilot 候选 H=7/8/9/10 的 dense think = .9303/.9313/.9517/.9483，**均未进入 [.65,.92] 目标区间**（且非单调，H=9 更高）；按预注册规则的明确 fallback（**dense think 最低/headroom 最大**）选 **H=7**（.9303；距上界 +1.0pp、headroom ~7pp）；**不按 MoE 结果挑**。未再试 H=11/12（7–10 已 .93–.95 平台、无下降趋势；时间盒 20:00）。→ 结论限于 H=7 / 该 7-hop 难度；**不外推到 H∈[.65,.92] 的理想区间**（未命中）。
- **loss 口径**：`CE_speak@2 + CE_act@4 + CE_think@8 + 0.5·CE_think@4 + 0.02·aux`（**不除 3**；lead 指定），与 #4d 的 `/3` 不同；因此 H=5 sanity 与 F4 仅近似（.9970 vs .9927）；所有 6 变体同式、内部可比。`aux` = 一个 forward 全部被执行 MoE block 调用的平均（非逐层求和）；`aux_w=0.02` 固定、未调。
- **参数匹配近似 & LoRA FC 宽度**：densewide 4.651M vs moe1/moe2 4.318M（−7.2%）；densewide 的 LoRA FC 为 1024 宽（base d_ff），MoE 的 LoRA FC 为 256 宽（与 expert 同宽）→ 参数/active FLOPs 差已逐项列出；未强行调宽到完全等参。
- **MoE 实现**：top-1 每 token 1 专家、gate=softmax 概率（Switch 风格，不重归一）；top-2 gate 归一化 top-2；aux 为 `E·Σf_e p_e`；无 dropless/capacity factor/专家丢弃；E=4、expert d_ff=256 固定。**稀疏实现**：只对路由 token 调专家（`index_select/index_add_`，无旧 `TopKMoE` 全专家计算）；FLOPs 实测 active 含 router（+0.34M/seq）。top-1/top-2 为不同 active 预算（100.6 vs 143.1M）。
- **多出口语义**：het 的 think@4 是 think 分支 depth4 早答头（同目标 `v^7(q)`）；hom 的 think@4 仍是 depth4 的 aux 头、主出口 depth8（**hom 的 gate 数字仅诊断，非真早退**）。act@4 = digitize(think,[2,5,7]) 的 4 类粗化（依赖 think 值）；act 早退（depth4）损失最大（−1.5∼−1.9pp）；未做 act 的 selective/abstain 判据（仅 conf/cov/err 描述）。
- **训练/计时**：1000 步、3 seeds、d=128、bs256、单任务/单 H；无显著性检验（3 seeds 只报 mean±sd 与逐 seed 方向）。`train_seconds` 受共享 GPU（2 toy 进程并行、偶有外部任务）影响，**仅附注、不作效率结论**；但如实报：**moe1_het ~161s/run（150–176s）vs dense_het ~50s/run ≈3.2×**（稀疏 Python 专家循环 × 18 次 block 调用 + 4.32M 参数 + 2 进程并行；densewide 52s、moe2_het 105s、moe1_hom 157s、dense_hom 78s）→ **本实现 MoE 的训练墙钟更慢**；FLOPs 低不等于墙钟低（Python 专家循环开销）。**推理墙钟**：async-runner 的 `moe_multiexit_bench.py` 已完成最终干净重跑（§6；`moe_multiexit_bench.md` 20:10:03 运行、20:13–20:14 重算）：`het_fused_batch` 16.99 vs `dense_het_fused_batch` 7.98 ms/seq（≈2.1×）、`het_serial` 25.41 vs `dense_het_serial` 8.09（≈3.1×）→ naive sparse MoE 的实际推理墙钟比 dense 慢 ~2.1–3.1×→ **MoE 的 active FLOPs 优势未转化为墙钟优势；在任何部署判断中以实测墙钟为准**。
- **只做 H=7 最终矩阵**：未做 H=8/9/10 的 3-seed 对照（pilot n=1）；未做 `think@6` exploratory 中间头（lead 说可选；因 H=7 下 think@4 已够用且时间盒，未加）；未做更深/更宽 scaling、其他 aux 权重、其他 E/topk、其他任务；**不宣称 AGI/真实 LLM/架构优越**。
- **异步**：异步/墙钟由 async-runner 的 `moe_multiexit_bench.py` 用同一 ckpt/数据（H=7）另测；**最终结果摘要并入 §6（详见 `moe_multiexit_bench.md`；另 `moe_multiexit_bench_extra.md` 为 densewide/dense_hom/moe2 的缩减协议）**。

---

## 5. 文件、ckpt 与给 async-runner 的接口

- **新文件（均在 `arch_test/`）**：`moe_multiexit_prereg.md`（19:27 写定 + §P pilot/H 选择）、`moe_multiexit.py`（模型/数据/训练/评估/gate/FLOPs/融合 staged/CLI）、`moe_multiexit.md`（本报告）、`moe_multiexit_runs.json`（18 runs 合并：variant, seed, H, branch_depths, params, params_breakdown, flops, test_acc{speak,think,act,think4,macro}, val_acc, conf, gate, route, aux_test, train_seconds, final_loss_components, ckpt, config）、`moe_multiexit_summary.json`（6 变体 × 3 seeds mean±sd + gate/route/conf 汇总）、`moe_multiexit_flops.json`（按 variant×H 缓存实测 FLOPs）、`moe_multiexit_pilot_{a,b}_runs.json`、`moe_multiexit_final_{a,b}_runs.json`（worker 原始；已 merge）、`moe_multiexit_pilot_{a,b}.log`、`moe_multiexit_final_{a,b}.log`、`moe_multiexit_verify.py/.json/.log`、`moe_me_smoke.py`（smoke）、`moe_me_ckpt_pilot_*`（pilot ckpt，不用于 final）、`moe_me_ckpt_{variant}_s{seed}.pt`（**18 个最终 ckpt**，H=7）。
- **ckpt 内容**：`{"state_dict", "config": {variant,H,trunk_layers=4,R=8,d=128,n_heads=4,lora_r=16,lora_alpha=16,d_ff,n_experts,topk,ffn_type,act_classes=4,branch_depths,think4_depth=4,train_cfg}, "variant","seed","H","n_params","test_acc","script"}`。加载：
  ```python
  from moe_multiexit import load_ckpt, gen_data_hops, fused_branch_init, fused_stage_forward, build_stage_plan
  model, ck = load_ckpt("moe_me_ckpt_moe1_het_s0.pt")        # eval mode, H=7
  X, speak, think, act = gen_data_hops(3000, seed=202, hops=7)  # test；val: seed=303, n=2000
  outs = model(X, exits=("speak","think","act","think4"))       # dict logits
  z = fused_branch_init(model, X)                                # trunk once
  for stage in build_stage_plan(model):
      r = fused_stage_forward(model, z, stage)                   # 真融合 batch；r["logits"], r["think4"]
  # 单 exit 串行：forward_single_exit(model, X, "think"/"think4"/"speak"/"act")
  ```
  `build_stage_plan`：het `[(branches [0,2,1], layers [0,1], head 0), ([2,1],[2,3], head 2), ([1],[4,5,6,7], head 1)]`（stage0 完→speak；stage1 完→act+think4；stage2 完→think）；hom `[([0,1,2],[0..7], head 0), ([1,2],[], head 1), ([2],[], head 2)]`。`fused_full_forward(model,X)` 返回 `{speak,think,act,think4}`，smoke 中与 `model(X)` max|Δ|≤9.5e-7。`run_stage` 是**逐 branch 顺序**版（非融合）——请勿称 fused。
- **核验**：`python moe_multiexit_verify.py`（CPU-only）→ 见 `moe_multiexit_verify.log`：18 runs/6 变体×3 seeds、H=7、params、FLOPs 与缓存一致、summary 重算一致、逐 seed 与均值、H1/H2/H3 关键比较与 gate FLOPs 推导、报告数字 token 核对。`moe_me_smoke.py`：数据 H=5 与旧任务逐位一致、fused/serial 一致、ckpt roundtrip、FLOPs 可测。
- **执行时间线**：19:27 prereg；19:29–19:34 pilot（7 runs）；19:35–19:57 final（18 runs；worker A= dense_het→densewide_het→dense_hom；worker B= moe1_het→moe1_hom→moe2_het；各 3 seeds；19:57:20 完成，早于 20:00 硬时间盒）；**async-runner 在 19:57:30 收到“GPU 空闲”后开始正式 bench：首次 19:57–20:05 因脚本误判 shared_gpu/n_by_b 作废；最终干净重跑 20:10:03 完成（`shared_gpu=False | other_work=none`；3 seeds），20:13–20:14 仅重算派生比较（无 GPU），结果摘要见 §6、完整见 `moe_multiexit_bench.md`；本报告此后只 CPU 修改**。

---

## 6. 异步 / 墙钟（async-runner；`moe_multiexit_bench.py`，最终干净重跑 20:10:03 / 重算 20:13–20:14；摘要；完整见 `moe_multiexit_bench.md`）

> 数据源：`moe_multiexit_bench.md/.json/.log`（主实验 trio：`moe1_het`、`moe1_hom`、`dense_het`；3 seeds × 5 rounds interleaved；test n=3000；B=1/32/128（每轮请求数 32/1024/2048）；单卡 RTX 5080 进程内单请求计时；**不是 serving 系统吞吐、不是真实 LLM/多卡结论**）。**最终版**：20:10:03 干净重跑（`shared_gpu=False | other_work=none`），20:13:27/20:14:47 仅用 `--recompute` 从原始 runs 重算派生比较/判定（无 GPU）；**首次 19:57–20:05 的运行因脚本误判 shared_gpu/n_by_b 已作废**，其 prelim 数字（如 18.41/30.02 等）不再使用。本节只引用 `moe_multiexit_bench.md` 最终数字，不改其文件/数字；另 `moe_multiexit_bench_extra.{md,json,log}` 是 async 对 `densewide_het/dense_hom/moe2_het` 的缩减协议另测（未并入本节，见其文件）。下面 wall 为 §5 的 3-seed mean（ms/seq，<1× 更快）；event 为 §6 累计就绪时间。

**① 真 CUDA stream 并发：无稳定收益 → 不宣称异步加速。** `het_stream`（trunk 后 3 条 CUDA stream 并发 speak/act/think）vs 同 ckpt `het_serial`：B=1 T_speak 1.00×、T_act 1.00×、T_all 1.00×、wall 1.00×（25.3749 vs 25.4082 ms/seq）；B=32 0.99×/1.00×/0.99×/1.01×；B=128 0.98×/1.01×/1.01×/0.99×；`dense_het_stream` 同样无增益（T_speak 1.02–1.10×、wall 0.98–1.02×）。**预注册 R5 判据（stream/serial 任一指标 ≤0.90×）在 moe1_het 与 dense_het 的 B=1/32/128 全部为 N；没有 variant 满足“≥2 个 B 任一指标 ≤0.90× 或 T_all/wall ≤0.90×” → 稳定判定：无稳定 stream 增益**。`moe_multiexit_bench.md` 注明：早期一次 B=1 moe1_het `T_speak` 0.85× 为**孤立事件噪声**（B=32/128 不复现，T_act/T_all/wall 均未达标；干净重跑未复现）→ **不可当异步/流加速证据**。

**② 同步 `het_fused_batch`（活跃 branch 拼 batch 融合，即 §2.2 的 `fused_*`）相对 `het_serial`（moe1_het，3 seeds mean）**：

| B | T_speak（ms，fused/serial） | T_speak 比 | T_act（ms，fused/serial） | T_act 比 | T_all（ms，fused/serial） | T_all 比 | wall（ms/seq，fused/serial） | wall 比 |
|---|---|---:|---|---:|---|---:|---|---:|
| 1 | 9.01 / 8.99 | **1.00×**（无提前） | 12.37 / 15.42 | **0.80×**（−3.05 ms） | 19.25 / 28.46 | **0.68×** | 16.9930 / 25.4082 | **0.67×** |
| 32 | 9.34 / 9.52 | 0.98× | 12.92 / 16.14 | **0.80×** | 19.95 / 29.92 | **0.67×** | 0.5540 / 0.8267 | **0.67×** |
| 128 | 8.40 / 8.40 | **1.00×**（无提前） | 11.73 / 14.39 | **0.81×**（−2.66 ms） | 17.97 / 26.66 | **0.67×** | 0.1425 / 0.2136 | **0.67×** |

- 相对 serial：**融合 batch 的收益在 T_act（0.80–0.81×）与 T_all/wall（0.67–0.68×，−32∼−33%）**；**T_speak 对 serial 无提前（0.98–1.00×）**，因为 serial 本身先做 speak(2)（B1 8.99 ms 已最早），而 fused 的 stage0 要三支一起算完才出 speak（9.01 ms）。
- **正确的“早输出/行动”比较对象是全深度同质对照 `hom_batched`（moe1_hom 同步整批）**：`het_fused_batch / hom_batched` 均值比：B=1 **T_speak 0.47×**、**T_act 0.64×**、T_all **1.00×**、wall **0.98×**；B=32 T_speak **0.48×**、T_act **0.66×**、T_all 1.02×、wall **0.95×**；B=128 T_speak **0.49×**、T_act **0.68×**、T_all 1.04×、wall **1.03×**（B32 的 wall 0.95× 受 hom_batched seed2 的 0.661 ms/seq 离群值影响，逐 seed 见 bench 附录 A）。绝对 wall：B1 16.99 vs 17.28 ms/seq、B32 0.554 vs 0.585、B128 0.1425 vs 0.1377；T_all：19.25 vs 19.24、19.95 vs 19.61、17.97 vs 17.33 → **相对全深度 hom：仅首输出/行动提前（T_speak ~0.47–0.49×、T_act ~0.64–0.68×），T_all 与总 wall 基本持平（0.95–1.03×）→ 收益是“早输出/行动窗口”，不是总吞吐优势**。
- `het_staged_seq`（逐 branch 顺序 stage、**非融合**）：T_speak 1.00×、T_act **1.20–1.22×（更慢）**、T_all 1.00×、wall 0.99–1.01× → 无收益；结合 ① → **收益来自同步跨支融合，不是分段调度、不是异步**。
- `moe1_hom`：`hom_batched` vs `hom_serial`：T_all **0.43/0.42/0.41×**、wall **0.43/0.45/0.42×**（2.2–2.4× 加速；39.98→17.28 ms/seq B1 等）→ 同深度下 3 支 ×8 层拼 batch 的同步融合收益很大（batch 融合，非异步）。
- `dense_het`：`dense_het_fused_batch` vs `dense_het_serial`：**T_speak 1.26–1.37×（更晚！）**、T_act 0.99–1.07×、T_all 0.90–0.93×、wall 0.92–0.99×（B1 7.978 vs 8.095；B32 0.2435 vs 0.2591；B128 0.0567 vs 0.0615）；`dense_het_stream` 无增益 → dense 下融合只有小幅总吞吐收益（≤8%），**无早输出、T_speak 反而更晚**。相对 `hom_batched`，dense_het_serial 的 T_all 0.45–0.48× / wall 0.44–0.47×（dense 的 het 明显更快但质量低 1.06pp，§3.4）。

**③ naive 稀疏 MoE 的墙钟比 dense 慢（FLOPs ≠ 墙钟）**：B=1 `het_serial` **25.41** vs `dense_het_serial` **8.09 ms/seq → 3.14×**；`het_fused_batch` **16.99** vs `dense_het_fused_batch` **7.98 → 2.13×**；B=32/128 方向相同（fused：0.554 vs 0.2435 ms/seq ≈2.3×；0.1425 vs 0.0567 ≈2.5×）。**MoE 的 active FLOPs 与 dense narrow 持平（100.6 vs 100.3M，§3.2），但 naive 稀疏 Python 实现（每 block 4 次 index_select/专家/index_add × 18 次 block 调用）使推理墙钟慢 ~2.1–3.1×；训练墙钟 161s vs 50s（≈3.2×，§4）** → **“MoE 宽度”的收益只在质量/参数/active-FLOPs 口径，不是墙钟/吞吐优势**；`moe_multiexit_bench.md` 亦总结：“MoE 多出口的收益主要相对 `het_serial`，不是相对 dense”。若以实际延迟为准，naive sparse MoE 不划算（需专家并行/融合 kernel 等工程优化才可能兑现 FLOPs 优势；本实验未做）。

**④ 虚拟动作工具延迟（仅解析模拟，非真实工具）**：`moe_multiexit_bench.md` §8 用 L∈{0,5,20} ms 的**虚拟**工具延迟与 T_act 就绪后的窗口做解析重叠估算；例 B=1、L=5ms：het_serial overlap 28.46 vs no-overlap 48.88 ms（省 41.8%）、het_fused_batch 19.25 vs 36.62（47.4%）、het_stream 28.42 vs 48.83（41.8%）、hom_serial 44.72 vs 81.42（45.1%）、dense_het_serial 9.67 vs 18.84（48.7%）。**仅为“若工具延迟可与后续计算重叠”的解析上界（不含真实工具/网络/调度开销），不可当作真实异步或工具加速证据**；真正异步的增量只认 `*_stream` 的 event 差值，而它为 0（①）。

**对本工作结论的影响（与 §0–§5 的关系）**：
- §0–§5 的 H1/H2/H3 是**质量 / 参数 / active FLOPs / 门控**口径的结论，仍然成立；**不要读成“MoE 更快”**：实际墙钟 naive sparse MoE 反而慢 ~2.1–3.1×，CUDA stream 也无稳定加速。
- 多出口的“早输出/早行动窗口”来自**异构深度 + 同步融合 batch**：相对 `hom_batched`，het_fused 的 T_speak ~0.47–0.49×、T_act ~0.64–0.68×（早约 10 ms / 5–7 ms 量级，B1），但 T_all 与总 wall 基本持平（0.95–1.03×）；相对 `het_serial` 则 T_act 0.80×、T_all 0.68×、wall 0.67×（无 T_speak 提前）。**早窗口是 het 用 −0.53pp（moe1_het vs moe1_hom）/−1.06pp（dense_het vs dense_hom）macro 换来的固有权衡（§3.4），不是异步带来的**。
- 综合建议（toy/本实现口径）：**最早首输出/行动且可接受 ~0.5–1pp macro** → het + 同步融合 batch（无需 CUDA stream）+ think@4 gate；**最高质量** → `dense_hom` / `moe1_hom`（全深度；`hom_batched` 把墙钟压到 serial 的 0.42–0.45×；但首输出较晚：T_speak 19.2–19.6 ms B1）；**最低墙钟** → `dense_het`（B1 8.09 ms/seq；比 MoE 快 ~2.1–3.1×）；**active FLOPs/参数效率** → `moe1_het`（100.6M、4.32M、macro .9589）是 Pareto 点，但 naive 墙钟代价高。
- 边界：单卡 RTX 5080、进程内 batch 计时、toy 任务、小模型/kernel；未测多卡、真实 serving 并发、真实工具延迟、持续多请求流水；ckpt 由本报告提供（H=7、18 个），bench 不改 ckpt；完整协议/逐 seed/时间线/判定见 `moe_multiexit_bench.md` §1–§11 与 `moe_multiexit_bench.json`；`densewide_het/dense_hom/moe2_het` 的缩减协议另见 `moe_multiexit_bench_extra.md`。

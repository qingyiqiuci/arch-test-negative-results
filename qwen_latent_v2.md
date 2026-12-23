# 实验 #3d（Qwen 纯 latent 便宜新接口）：P 集成 / 输出 EMA / 递推投影 P_rev

> **预注册时间**：2026-12-22 22:31（+08:00），写于任何本轮 GPU 评估之前；随后只做编码、CPU 语法检查与极小 CPU smoke，等 lead 放行 GPU 后才跑 T30/T120。  
> **最终状态（2026-12-22 23:07）**：M0 GPU parity（30 行×3 seeds 逐 token 完全一致）通过；**M1 集成 16/30（未过）；M2 EMA β=.25 seed0 12/30（−5；其余配置按 lead 指示提前停止）；M3 P_rev concat 3 seeds = 10/10/11，mean 10.33/30（<15.0 → 不跑 T120）**；M4a residp 未跑（lead 指示不再启动其它变体）。→ **三个便宜纯 latent 接口均未超过 17/30；未跑任何 T120；结论 = 负结果（当前方法/预算下）**。所有结果均产生于 22:31 预注册之后；负结果/提前停止均保留。
> **性质**：Qwen2.5-0.5B-Instruct + MAWPS full LoRA 上的**纯 latent 反馈**（推理不喂 token embedding / 不用 argmax 锚点）小规模 pilot；toy/small-scale，不宣称 AGI。  
> **不改** `FINAL_VERDICT.md` / `VALIDATION_PLAN.md` / `NEGATIVE_RESULT_RECORD.md`；本文件先预注册、出结果后在同文件回填（失败/负结果保留）。  
> **审计项**：GAP_AUDIT 3-01（纯 latent 新接口）+ 3-02（P 初值/EMA/残差/尺度等便宜变体）。

## 0. 一句话（预注册；结果见 §6）

在 pure latent（不喂任何 token embedding / argmax anchor）前提下，按成本从低到高试三个新接口/读出（**结果：M1 集成 16/30；M2 EMA β=.25 seed0 12/30（其余提前停止）；M3 P_rev 10/10/11 = mean 10.33/30；均未过 >17/30，未跑 T120；详见 §6**）：
1. **P 集成**：`e = mean(P_s0(h), P_s1(h), P_s2(h))`，零训练，直接用已有 3 个 seed 的投影权重；
2. **P 输出 EMA 平滑**：`e_t = (1−β)·P(h_t) + β·e_{t−1}`，`e_{−1}` 主设置为 0（次设置 mean token embedding），扫 `β∈{0.25,0.5}`，3 seeds（每个 P_s 单独 rollout）；
3. **递推投影 P_rev**：`e_j = P_rev(h_j, prev_j)`，训练时 `prev` 为老师前一个 token 的 embedding（`j=0` 用 prompt 最后 token 的 embedding），目标是 `embed(next token)`；推理时 `prev` 首步为 prompt 最后 token 的 embedding，之后为上一步实际喂入的 P_rev 输出。3 seeds（同 seed 划分）。

此前最佳（同模型/同数据/同 greedy 设置）：token 反馈 **25/30**、120 题 **85/120**；一步纯 P 三个 seed **17/16/13**（mean **15.33**）、120 题 **67/67/67**；DAgger、短段 BPTT、full-chain BPTT 均未超过 17（full-chain 15/30）；hybrid 23–24/30（120 题 82–85/120）需要正确 token 锚点、**不是纯 latent**。本轮要回答：**纯 latent 下有没有便宜的新接口能把 30 题均值抬过 17/30，并在 120 题上超过 67/120（接近/达到 85/120）**。

## 1. “纯 latent / no token anchor” 的精确定义

推理时每一步允许送入 Qwen 的只有：
- 初始 prompt 的 token ids（`input_ids`，一次性 prefill）；
- 由 hidden state 与**之前已经喂入的连续向量**（或 prompt 的最后一个 token embedding，仅 P_rev 首步 / 可选 EMA 初始化）经投影模块产生的连续向量，作为 `inputs_embeds`（bf16）。

**禁止**（本实验全部方法均不涉及）：
- `W[argmax(logits)]`、任何生成 token 的 embedding lookup 回灌；
- `softmax(logits/T) @ W`（soft embedding）、top-k soft embedding；
- 把 gold token / 生成 token 的 id 或 embedding 作为反馈输入；
- 用 logits 的 argmax 之外的方式把词表分布注入反馈。

允许且仅用于**记录/停止/训练目标**：
- logits → argmax 只用于 (i) `run_proj` 同款逐步记录（top1/entropy/argmax/余弦等），(ii) EOS 停止；
- `W` 仅用于：P/P_rev 的**训练目标**（gold next-token embedding）、P_rev 训练/推理首步的 `prev`（prompt 最后 token 的 embedding；训练时 j≥1 的 gold 前一 token embedding）、EMA 的可选 `vocabmean` 初始化（全词表 embedding 均值向量，非生成 token）、以及指标统计（taget norm 等）。  
→ 推理反馈路径上没有任何“由当前 argmax 查表得到的 embedding”。`P_rev` 的 `prev` 首步是 prompt 的最后一个 token embedding（不是生成 token 锚点；与要求一致），之后是自己上一步的输出。  
→ 该定义会写进每个结果 JSON 的 `config.no_token_anchor` 字段；并可在 rollout 代码中审计：反馈向量只经 `P_s` / `P_rev` / EMA 组合得到。

## 2. 固定数据、模型与对照（不随结果改动）

- 模型/适配器：`models/Qwen2.5-0.5B-Instruct` + `ckpt_QM8_MAWPS_full_s0/adapter.pt`（LoRA r=32, α=64；与 `qwen_latent_proj*.py` 完全一致）；`m.eval()`，bf16 主干、fp32 投影/指标；greedy；`max_new=56`；EOS=`lm_qwen_loop.EOS` 停；prompt `"Question: {question}\nAnswer:"`；正确性用 `lm_qwen_loop.is_correct(text, gold)`。
- **T30**：`LF.select_rows(tok, "data/real/calc_mawps.json", "reports/QM8_MAWPS_full_s0.json", n=30, length_min=10, length_max=40, seed=0)`；索引 `[41,63,75,97,101,103,142,143,150,209,223,256,265,266,288,310,317,323,338,362,366,394,414,430,444,453,483,488,497,516]`（与 `qwen_latent_proj_seeds.json` 的 per-row 索引逐一相同；CPU smoke 会断言）。
- **T120**：`LF.select_rows(..., n=120, length_min=0, length_max=999, eval_seed=0)`；与 `qwen_latent_proj_seeds_120.json` per-row 索引逐一相同（已核）。**T30 ⊄ T120**（两者只重叠 14 行），所以 T120 是另一个固定样本上的独立复核，不是 T30 的超集；两者都不能外推为 MAWPS 总体。
- 固定基线参考（已有，不重训）：
  - T30：token 25/30；P_s0/s1/s2 = 17/16/13（mean 15.33）；hybrid 23–24/30（需 token 锚点，非纯 latent）。
  - T120：token 85/120；P_s0/s1/s2 = 67/67/67；hybrid blend α=.25/.5 = 82/83，resid β=.25 = 85（均需 token 锚点）。
- 本轮 pipeline 的 **rollout 必须复用 `run_proj` 的循环语义**：prompt prefill → `out.hidden_states[-1][0,-1]` 得 `h_post` → logits fp32 softmax 取 argmax/记录 → 若未 EOS 则算反馈向量 `e`（fp32）→ cast bf16 作为 `inputs_embeds`，`use_cache=True`、`DynamicCache()` 追加 1 token → 新 `h_post/logits`；终止/记录键名与 `Runner._summarize_row` 完全一致。  
  **M0 parity（先跑）**：用本脚本的通用 rollout 以 single P 模式对 T30 的前 8 行 × 3 seeds 复跑，`gen_ids` 必须与 `qwen_latent_proj_seeds.json` 中同 seed/同行的记录**逐 token 完全一致**；不一致则停止、修代码，之后的结果才有效。仅 `gen_ids` 一致（`ok` 由 `_summarize_row` 同源重算）。

## 3. 预注册判据（primary / secondary / 通过定义）

**T30（筛选，主判据）**：指标 = 3-seed 平均正确数（每 seed 的 `correct/30` 取均值；零训练确定性方法为单个预测器的 `correct/30`；ensembling 的 3 个 seed 是其组成成分，不再重复计 seed 方差）。
- **超越此前最佳** ⇔ 30 题均值 **> 17.0**（严格大于；单模型即 ≥18/30；3 seeds 即 3 seed 之和 ≥52/90）。
- **追平 token（30 题）** ⇔ 30 题均值 **≥ 25.0**。
- 18–24 仅记为“超过旧最佳、未追平 token”；不作架构结论。

**T120（复核，只在通过 T30 门槛时跑；P_rev 例外见 §5）**：指标 = 3-seed 平均正确数（单模型为 `correct/120`）。
- **超过旧纯 P** ⇔ 120 题均值 **> 67.0**（严格；单模型 ≥68/120）。
- **明显超过旧纯 P** ⇔ 120 题均值 **≥ 77.0**（相对 67/120≈55.83%，单侧二项尾概率 ≈0.040；仅作描述性锚点，非正式显著性检验）。
- **追平 token（120 题）** ⇔ 120 题均值 **≥ 85.0**。
- 68–76 = 改善但未“明显”；77–84 = 明显改善但未追平 token；≥85 = 追平 token。

**综合结论（预注册）**：
- 方法“**确认超过此前最佳**” ⇔ T30 均值 >17.0 **且** T120 均值 >67.0。
- 方法“**架构级追平 token**” ⇔ T30 均值 ≥25.0 **且** T120 均值 ≥85.0。
- 若 T30 过门槛但 T120 ≤67.0 → 记为“T30 上过线但 T120 未确认（可能为 30 题选择/噪声）”，不称超越。
- 任何方法若 T30 未过门槛且在 T120 也未过 → 负结果，保留在报告与 JSON。

**多重配置**：同一方法族内所有预注册配置都报告 T30 原始结果；若多个配置同时过 T30 门槛，只把 **T30 均值最高**的一个送入 T120（并列则更简单者优先：zero init > mean init；β 小者优先），其余仅报告 T30。T120 用于确认 T30 选出的配置；选择偏差在报告中明确写出，不做 FWER 校正、不宣称总体显著。P_rev 的 120 为独立 3-seed 复核（见 §5）。

## 4. 方法（按成本从低到高；固定超参，不铺网格）

记号：`h` = `h_post = out.hidden_states[-1][0,-1]`（bf16，fp32 参与投影）；`Wf` = 词表 embedding 的 fp32；`P_s` = 已有 `arch_test/qwen_latent_proj_s{s}.pt`（`Proj`: LayerNorm→Linear(896,512)→GELU→Linear(512,896)，strict load；3 个 SHA256 不同，CPU smoke 记录）；`e` 为 fp32 反馈向量，`.to(bfloat16)` 后作为 `inputs_embeds` 送入。

### M1 P 集成（零训练，30 题 1 次前向；若过门槛再 120 题）
- `e = (P_0(h) + P_1(h) + P_2(h)) / 3`（fp32 逐元素均值，再 cast bf16）。
- 预测器是确定性的 3-seed 集成；同时已知成分 seed 的 30 题分为 17/16/13。
- **T120 门槛**：T30 正确数 **> 17** → 跑 T120（同一集成，1 次前向）。=17 或更低 → 不跑 120，记负结果。

### M2 P 输出 EMA 平滑（零训练；3 seeds；只扫 2 个 β）
- 单步：`p_t = P_s(h_t)`（fp32）；`e_t = (1−β)·p_t + β·e_{t−1}`（fp32）；喂入 `bf16(e_t)`；**状态更新为实际喂入向量**：`e_t^{state} = float(bf16(e_t))`（与“上一输入向量”一致；对 β=0 退化为原 P，M0 可验）。
- 初始化 `e_{−1}`：
  - **主设置 `init=zero`**：`e_{−1}=0`（无偏、与 prompt 无关；代价是第 0 步反馈被缩放 `(1−β)`）。
  - **次设置 `init=vocabmean`**（只在主设置某 β 过 T30 门槛后作为鲁棒性检查，30 题；若 T30 胜过 zero-init 才可进 120）：`e_{−1} = mean_{v=0..V−1} Wf[v]`（整个词表 embedding 的均值向量，本模型 L2≈0.1793；不是生成 token、不是 prompt 均值；在报告中明确）。
- 扫描：`β∈{0.25, 0.5}` × `P_s (s=0,1,2)` × `init=zero` → 6 个 30 题 rollout（同一进程内顺序跑、逐配置落盘）；每个 β 报 3-seed 均值与各 seed 正确数。
- **T120 门槛**：某 β 的 3-seed T30 均值 **> 17.0** → 该 β（`init=zero`）的 T120 3 seeds；若 β=.25 与 .5 都过，只送 T30 均值更高的 β。次设置 `vocabmean` 仅在一个 β 已过 T30 后跑 T30（3 seeds），不直接上 120；若它在 T30 上高于 zero-init 的胜者，才替换该胜者进 T120（并在报告标注）。
- **附加探索 `ema_ens`**：基座换成 M1 集成均值 `P̄`（零训练确定性），`init=zero`，β∈{.25,.5}，T30 各 1 次；若 >17 且高于 M2 单-seed 胜者的 T30 均值，则送 T120（1 次）。

### M3 递推投影 P_rev（3 seeds；新接口主候选）
- **训练对**（`build_train_rows` 的 1074 条 train rows，19430 对，与 `extract_pairs` 同源同顺序）：
  - 对每行，`j=0..L_t−2`：`h_j` = teacher-forced 输入 `p_ids + t_ids[:-1]` 在位置 `L_p−1+j` 的 post-norm hidden（即 `extract_pairs` 的 `H` 行）；目标 `T_j = Wf[t_ids[j]]`（`extract_pairs` 的 `T` 行）。
  - `prev_j = Wf[p_ids[−1]]`（j=0）；`prev_j = Wf[t_ids[j−1]]`（j≥1）。即“该位置实际输入的 token embedding”。（`build_prev` 按行长度从 `train_rows` 构造；行内/总对数为 `Σ(L_t−1)`，冒号前 1 个 prompt 末 token。）
  - 数据划分：与 `qwen_latent_proj_seeds.py` 相同，`np.random.default_rng(seed).permutation(1074)` 取前 10% 行为 val（按 seed=0/1/2），其余 train；按行 mask 拆 H/T/PREV。
- **模型 `ProjRev(concat)`**（主）：`LayerNorm(h) ⊕ LayerNorm(prev) → Linear(2·896, 512) → GELU → Linear(512, 896)`（~1.38M 参数，仅此模块可训练；Qwen/LoRA 冻结）。AdamW wd=1e-4，lr=1e-3 cosine（与 P 相同：`0.1+0.9·0.5(1+cos π·step/steps)`），`steps=2500`，`bs=1024`，MSE 目标，seed=0/1/2 分别初始化与取 batch（`torch.Generator(seed+7)`）。
- **推理**：每行首步 `prev_0 = Wf[p_ids[−1]]`；`e_j = P_rev(h_j, prev_j)`（fp32）→ 喂 `bf16(e_j)`；下一步 `prev_{j+1} = float(bf16(e_j))`（即上一步实际喂入向量）；直到 EOS/`max_new=56`。无任何 token anchor。
- **T30**：3 seeds 各 rollout，报均值/各 seed；训练后现场记录 teacher-val MSE/cos/norm ratio（训练质量诊断，不作选择依据）。
- **T120 门槛（“接近”例外）**：因 P_rev 是结构不同的新接口，且 T30/T120 仅有 14 行重叠，预注册：若 T30 3-seed 均值 **≥15.0**（即距 17 不超过 2 题；含 >17 与接近情形）→ T120 3 seeds（从已保存的 T30 checkpoints 载入，不重训）；若 <15.0 → 跳过 T120。  
  （零训练读出仍按“T30 不过 → 不跑 120”的默认止损。）

### M4 可选便宜变体（item 4，仅当时间/GPU 预算允许，且 lead 同意；探索性、单独报告，不改变 M1–M3 的通过/失败判定）
- **(4a) P_rev 残差初始化 `residp`**：`e = P_s(h) + δ(h, prev)`，其中 `P_s` 为该 seed 的已训 P（冻结），`δ` 为同 `ProjRev` 结构、末层零初始化（因此 step 0 等价于 P_s，30 题从 17/16/13 起步）；只训练 `δ`，其余同 M3（2500 步/seed 划分/推理 prev 规则/T30 3 seeds；T120 门槛同 M3 的 ≥15.0）。仅在 M3 的 concat 未过 17（但 ≥15）或时间允许时跑。
- **(4b) EMA `init=vocabmean`**：见 M2（只在 zero-init 某 β 过 T30 后作为鲁棒性检查）。
- **(4c) 输出范数/尺度约束**：**不默认跑**。理由：已有 `qwen_latent_proj_seeds.json` 中 P 反馈向量 L2 均值 .511（range .35–.70）已与 gold next-token 范数（均值 .520，range .42–.60）接近；不对此铺网格。仅当 M1–M4a 出现可解释信号且 lead 认为需要时，考虑单一“范数投影”配置，另记预注册补充。
- **不做**：更多 β、更多 seed、scheduled sampling、BPTT、LoRA 微调、RL、hybrid/token 锚点、改测试集。

## 5. 执行顺序、GPU 预算与止损（等 lead 放行）

| 阶段 | 命令（计划） | 预计 GPU 时间（含 ~8s 模型加载；T30≈25s/模型，T120≈110s/模型） |
|---|---|---:|
| S0 CPU | `python arch_test/qwen_latent_v2.py --method smoke --device cpu`（无 GPU） | 0 |
| S1 | `--method parity --n 30`（8 行 × 3 seeds） | ~0.4 min |
| S2 | `--method ensemble --n 30` | ~0.6 min |
| S3 | `--method ema --n 30 --betas 0.25,0.5 --inits zero`（6 个 rollout） | ~3 min |
| S3b | `--method ema_ens --n 30 --betas 0.25,0.5 --inits zero`（2 个 rollout） | ~1 min |
| S4 | 条件：T30 过门槛的零训练配置 → `--method ensemble/ema/ema_ens --n 120 ...` | 每个单模型 ~2 min；每个 3-seed 设置 ~6 min |
| S5 | `--method prev --n 30 --archs concat`（抽取 ~45s + 3×训练 ~15s + 3×25s 评估） | ~2.5 min |
| S6 | 条件：P_rev T30 均值 ≥15 → `--method prev --n 120 --archs concat --skip_train` | ~6 min |
| S7 | 可选 4a：`--method prev --n 30 --archs residp`（仅当时间/证据需要） | ~2.5 min |

- 止损：S2/S3 均未过 T30 门槛 → 跳过 S4 直接 S5；S5 未达 15.0 → 跳过 S6；不跑无依据的 120 与 item 4。  
- 失败/负结果（JSON/log）全部保留，不回删；报告里明确“未超过 17/30”或“T30 过但 T120 未确认”。  
- 任何结果只记“这套模型/数据/预算下”，不写“纯 latent 不可行”，不写 AGI。

**实际执行偏差记录（23:07，预注册后）**：S0 CPU smoke、S1 GPU parity（扩为全 30 行×3 seeds）完成；S2 ensemble=16/30 未过 → 按预注册跳过其 T120；S3 EMA 仅完成 β=.25 seed0=12/30，其余配置因共享 GPU 拥挤/OOM 按 lead 指示提前停止（保留部分结果），未触发 init=vocabmean/ema_ens；S5 P_rev 首次尝试（22:52）在抽取阶段按 lead “不要启动 GPU 任务”指示中止（无结果）；lead 于 ~22:57 单独放行后，22:57:44–23:06:30 完成 `prev --n 30 --archs concat` 3 seeds（10/10/11，mean 10.33，总 526.3s）；因 mean 10.33 < 15.0，按预注册跳过 S6（T120）；M4a residp 按 lead“不要再启动其它变体”未跑。以上偏差只涉及“少跑/提前停”，未更改判据。

## 6. 结果（最终；2026-12-22 23:07）

### 6.1 环境 / 审计
- 设备：单张 NVIDIA GeForce RTX 5080 16GB，**共享**（运行期间多任务并行，显存一度 15.5–15.7GB/16.3GB、利用率 81–95%；lead 报告发生了并行任务 OOM）。软件：torch `2.9.1+cu128`、transformers `5.27.1`、numpy `2.5.2`、Python 3.12.9。
- **S0 CPU smoke**：`python arch_test/qwen_latent_v2.py --method smoke --device cpu` → **47/47 检查通过**，`qwen_latent_v2_smoke_cpu.json/.log`。覆盖：(S1) 3 个真实 P checkpoint 严格加载/有限前向/ensemble=均值且与单 seed 不同；(S2) T30/T120 选择索引与旧 JSON 逐一相同、`build_prev` 19430 行对齐（prev_0=Wf[p_ids[-1]]、prev_j=Wf[t_ids[j-1]]）；(S3) 小尺寸 `ProjRev` concat/residp 训练、seed 可复现、state_dict roundtrip、residp step0=base 且 base 冻结/δ 学到；(S4) 假 LM 上 single/ensemble/EMA(β=0/.25/.5, zero/vocabmean)/prev 每一步实际喂入向量与解析递推**逐位一致**（max_abs_diff=0）、β=0 退化为 single、EOS 停/首步 EOS/max_new 截断；(S5) 阈值与 T120 gate 逻辑。**未加载 Qwen、未启动任何 CUDA kernel。**
- **M0 GPU parity（正式，`qwen_latent_v2_parity.json/.log`）**：`--method parity --n 30 --parity_rows 30 --device cuda`，用本脚本通用 rollout 的 single-P 模式跑 **T30 全部 30 行 × 3 seeds**，与 `qwen_latent_proj_seeds.json` 比较内容 `gen_ids`、`text`、`ok`：**90/90 行完全一致**（seed0 `17/30`、seed1 `16/30`、seed2 `13/30`，mismatch=0）。→ 本轮 rollout/记录/正确性判定与旧 `run_proj` 位级等价，之后的结果有效。
- **跨设备诊断（不作判据）**：同样的完整 30 行 × 3 seeds 在 **CPU** 上跑时，有 8–10 行 greedy 生成与 GPU 旧记录不同（首次分歧多在靠后的 token，如 row12@token21、row18@token22；一行从 token13 起漂移），CPU 正确数为 17/15/13 vs GPU 17/16/13 → CPU bf16 数值与 GPU bf16 非位级等价，**所有正式结果只用 cuda**；CPU 记录保留在 `qwen_latent_v2_parity_cpu30.json/.log`（仅作跨设备数值敏感性记录）。第一行与 GPU 一致（19 tokens）。
- P checkpoint：`qwen_latent_proj_s0/s1/s2.pt` 均 3,686,053 bytes，SHA256 分别为 `cf9ea610…f9beefc10`、`f65ae6c8…31fb5a9589`、`b8e70e14…5702804b824`（完整值在 smoke JSON）→ 3 个不同权重；均可在 CPU 严格加载、有限前向。
- 旧文档笔误记录：`qwen_latent_proj.md` 正文写“19340 对”，但 `qwen_latent_proj_seeds.log` 的抽取结果与本次实际 `Σ(L_t−1)` 均为 **19430 对**（`extract_pairs` 输出 `(19430, 896)`）；本轮 JSON 记 19430。

### 6.2 零训练读出（T30；3-seed 或确定性单预测器）

| 方法 | 配置 | 正确/30 | 结论 / 备注 |
|---|---|---:|---|
| 已有 P（参考） | s0 / s1 / s2 | 17 / 16 / 13 | mean 15.33；M0 现场复跑逐 token 一致 |
| **M1 ensemble** | mean(P0,P1,P2), fp32→bf16 | **16** | 未过 T30 门槛（16 ≤ 17）→ **不跑 T120**。16 个正确行是 seed0 正确集合的子集（seed0 17 行中仅丢 test idx 75 一行；相对 seed0 **没有新增任何正确行**）；与 seed1 交集 15、seed0 交集 16。118.2s（共享 GPU 慢；空闲时约 25s）。`qwen_latent_v2_ensemble_30.json/.log` |
| **M2 EMA β=.25, init=0, seed0** | `e_t=.75·P_s0(h_t)+.25·e_{t−1}` | **12** | 从 seed0 的 17 掉到 12：正确集合是 seed0 的**真子集**（丢 test idx 75,97,266,310,444 五行；无新增正确行）。191.5s。未达 T30 门槛。`qwen_latent_v2_ema_30.json/.log` |
| M2 EMA 其余配置 | β=.25 seeds 1,2；β=.5 seeds 0,1,2 | 未跑 | **提前停止**：β=.25 seed0=12/30 已明显低于 17，且共享 GPU 拥挤/lead 报告 OOM；按 lead 指示中止尚未开始的配置，保留已跑结果（JSON 的 `early_stop` 字段 + log 注明） |
| M2 EMA 次设置 | init=vocabmean | 未跑 | 预注册为“仅当某 β 以 init=zero 过 T30 门槛才做鲁棒性检查”；未触发 |
| M2 ema_ens（探索） | β=.25/.50, init=0, 集成基座 | 未跑 | 两个成分（ensemble 16、EMA 12）均未提升；为省共享 GPU 未跑，记负/未测 |
| token（参考） | — | 25 | 非纯 latent；`qwen_latent_hybrid.md` |

- 小结（零训练读出）：**P 集成与 EMA 平滑都没有把 30 题抬过 17/30，且都只丢失/子集化 seed0 的正确行、没有产生新的正确行**；EMA β=.25 在 seed0 上直接 −5 题。按预注册止损，二者均不进入 T120。

### 6.3 P_rev（T30；3 seeds）

| 变体 | s0 | s1 | s2 | mean | teacher-val MSE / cos / norm_ratio | T120 门槛（≥15） |
|---|---:|---:|---:|---:|---|---|
| **M3 concat** | **10/30** | **10/30** | **11/30** | **10.33/30 (0.344)** | s0 4.48e−6 / .9917 / .9913；s1 2.70e−6 / .9951 / .9969；s2 3.38e−6 / .9938 / .9947 | **10.33 < 15 → 不跑 T120** |
| M4a residp（可选） | — | — | — | — | — | 未跑（lead：不要再启动其它变体） |

- **运行**：`python arch_test/qwen_latent_v2.py --method prev --n 30 --archs concat --device cuda`（22:57:44–23:06:30，总 526.3s：H/T 抽取 160.6s、PREV 1.0s、3×训练 3.8/3.5/3.2s、3×T30 评估 114.7/128.3/109.2s；共享 GPU 负载下；抽取到 `(19430, 896)` 与旧一致，PREV `(19430, 896)`）。`qwen_latent_v2_prev_30.json/.log`；权重 `qwen_latent_v2_prev_s0/s1/s2.pt`（SHA256 前缀 `3d9dae64…`、`6b811b7d…`、`25691cca…`；均落盘）。
- **训练质量（一步重建）**：3 seeds teacher-val MSE 2.70–4.48e−6、cos **.9917–.9951**、norm ratio **.9913–.9969**，**不差于甚至略好于旧 P**（旧 P val MSE 6.58e−6、cos .9888；seeds val cos .9888/.9925/.9911）→ **不是一步重建容量/拟合不足**。
- **递归 rollout 明显更差且退化**：3 seeds 正确 **10/10/11**（mean 10.33/30，vs 旧 P 17/16/13、mean 15.33；vs token 25）。输出统计（P_rev s0/s1/s2 vs 旧 P s0）：平均 content tokens **34.1/33.9/29.2** vs 21.1；立即重复率 **.203/.245/.217** vs .042；最长同 token run **34/51/47** vs 5；正常 EOS 结束 **17/17/21 行** vs 30/30；行平均 top1 **.854/.789/.874** vs .963；行平均熵 **.62/.93/.49** vs .11 nats。`=` 行 30/30 但很多退化为重复 `= = =` / `=3 =3`（如 idx 63：`295 / 3 = =8 = = = … =3 =3 …`，56 tokens 截断；idx 75：`22 * 16 = 38\n#### ` 未答出）。parseable arith 行 24/25/22（旧 P s0 22）。
- **逐题**：P_rev 3-seed 正确并集 12 行，**全部落在旧 P 3-seed 正确并集（18 行）内，没有新增任何旧 P 未做对的题**；相对 P_s0（17 行）丢 7 行（test idx 75,97,266,288,310,430,444），只保留 10 行（seed0 正确 idx `[41,103,142,143,150,209,323,362,366,394]`；seed1 `[41,142,143,150,209,362,366,394,430,444]`；seed2 `[41,103,142,143,150,209,362,366,394,430,444]`）。
- **解释（假说，未单独消融）**：teacher-forced 训练时 `prev` 是 **gold 前一 token embedding**（干净锚点），模型可依赖它；推理时 `prev` 变成自己上一步的输出，偏差经 `prev` 通道递归放大为重复/漂移（退化统计一致）。→ “把上一个输入 embedding 喂回”的递推接口在**未做 on-policy prev 噪声训练**时反而比旧 P 更糟；这也说明“一步嵌入 cos 更高”不等于递归下游更好（与 DAgger 的观察一致）。
- **22:52 的 aborted attempt** 仅作运行记录：`qwen_latent_v2_prev_30_aborted_2252.log`（抽取阶段按 lead 指示中止，无 checkpoint/JSON；正式结果来自 22:57 放行后的完整运行）。

### 6.4 T120 复核（仅通过 T30 门槛/预注册例外者）

| 方法 | 配置 | 正确/120（各 seed） | mean | >67? / ≥77? / ≥85? | 备注 |
|---|---|---|---:|---|---|
| 已有 P（参考） | s0 / s1 / s2 | 67 / 67 / 67 | 67.0 | — | `qwen_latent_proj_seeds_120.json` |
| token（参考） | — | 85 | 85.0 | 追平 token | 非纯 latent |

- **本轮未跑任何 T120**：M1 ensemble=16/30（不满足 >17）；M2 EMA β=.25 seed0=12/30（且其余配置提前停止）；M3 P_rev mean 10.33 < 15.0 的预注册“接近”门槛。三者均未触发 120 复核；本轮没有新的 120 数字，既有 120 证据仍只有旧 P 67/67/67 与 token 85/120。

### 6.5 预注册判据对照结论
- **M1 P 集成**：T30=16/30（≤17，未追平 token 25）；未进 T120。**未超过此前最佳；负结果**。
- **M2 EMA**：β=.25 seed0=12/30（−5）；其余配置提前停止、未进 T120。**未超过；部分负结果（提前停止）**。
- **M3 P_rev（concat，主候选）**：T30 3-seed **10/10/11，mean 10.33/30**；无新增正确行、退化重复；<15.0 不进 T120。**未超过；显著负结果**。
- **综合**：本轮三个预注册的纯 latent 便宜新接口（P 集成 / 输出 EMA / 递推 P_rev）**均未超过旧 P 的 17/30（及 3-seed mean 15.33）**；没有任何方法达到“T30 >17”门槛 → 无 T120 复核、无“架构级追平 token”（25/30、85/120）证据。**结论：在这套 Qwen2.5-0.5B + MAWPS LoRA 配置与预算下，这三个便宜变体是负结果；纯 latent 仍停在旧 P 17/30（seed0）/ 15.33（3-seed）。** 限定：**不能写成“纯 latent 不可行”**——更强的接口/训练法（on-policy prev / scheduled sampling、门控双流、更大 LoRA/全参、RL 等）未测；M2 只跑了 1 个配置（其余提前停止）、M4a 未跑、本轮无 T120 复核。当前最好仍是旧 P（纯 latent 17/30；3-seed mean 15.33；120 题 67/120）。

## 7. 三问、限制与文件（结果后回填）

- **三问**：① 旋钮 = 读出/接口：P 输出集成、EMA 平滑（β=.25，init=0）、P_rev 的 `prev` 输入（gold 前一 token）；② 是否省算力：**否/未证明**——P 集成与 EMA 每步仍跑完整 Qwen 主干（集成每步 3 个 0.92M 投影，EMA 额外一次逐元素凸组合），仍逐 token 解码并算 lm_head 取 argmax 用于记录/EOS，**未测/未证明省算力或省 token**；P_rev 输入 2d→hidden→d（~1.38M 参数，略大于 P 的 0.92M），成本同量级；③ 下游信息：三个变体都没有产生旧 P 未做对的新题（正确集合均为旧 P 正确并集的子集，或更小）；P_rev 的 teacher-val 嵌入重建更好（cos↑）却在递归中退化更重（重复率↑、run↑、EOS↓）→ **一步嵌入重建质量 ≠ 递归下游正确率**；集成/EMA/P_rev 都未触达 token 25/30 与 85/120。
- **提前停止/OOM 记录**：共享 GPU 上其他任务占用 15.5–15.7GB/16.3GB 时 lead 报告 OOM；EMA 进程被停止（已完成 β=.25 seed0=12/30 已落盘）；P_rev 首次尝试在抽取阶段被主动中止（无结果）。T30 评估在共享负载下耗时 118–192s/模型（空闲时旧实验约 22–25s/模型），所以本报告时间数字不可当性能对照。
- 限制：T30=30 行小样本；M1/P_rev 为 GPU-only 单次运行（无跨设备复核；CPU 与 GPU greedy 非位级一致）；M2 仅完成 β=.25 seed0（其余提前停止，不能给出 3-seed mean）；M4a residp 未跑；M4c 范数约束未跑；P_rev 只 1 种结构/1 组超参（concat，hidden 512，2500 步，lr 1e-3，bs 1024；未做 on-policy prev 训练、scheduled sampling、prev 置零/打乱消融）；单数据集 MAWPS、单 checkpoint base+LoRA 冻结、greedy/`max_new=56`；无正式多重比较校正；30/120 门槛是预注册的工程判据，不是总体显著性的强证明；不把“本轮未超 17/30”写成“纯 latent 不可行”。
- 文件（全部已落盘）：
  - 脚本：`arch_test/qwen_latent_v2.py`；本报告：`arch_test/qwen_latent_v2.md`；
  - `qwen_latent_v2_smoke_cpu.json/.log`（CPU smoke 47/47）；`qwen_latent_v2_parity.json/.log`（GPU 30 行×3 seeds 全一致）；`qwen_latent_v2_parity_cpu30.json/.log`（跨设备诊断，不作判据）；
  - `qwen_latent_v2_ensemble_30.json/.log`（16/30）；`qwen_latent_v2_ema_30.json/.log`（β=.25 seed0 12/30，含 `early_stop`）；`qwen_latent_v2_prev_30.json/.log`（10/10/11，mean 10.33；`verdict_t30.t120_gate=false`）；`qwen_latent_v2_prev_s0/s1/s2.pt`（P_rev concat 权重）；
  - `qwen_latent_v2_prev_30_aborted_2252.log`（22:52 中止记录，无结果）；
  - 未生成（按预注册/lead 止损）：`*_120`、`ema_ens_30`、`prev_residp_*`；
  - 前置：`qwen_latent_proj*.py/.json/.md`、`qwen_latent_dagger.md`、`qwen_latent_bptt.md`、`qwen_latent_hybrid.md`、`FINAL_VERDICT.md` §#3、`GAP_AUDIT.md` 3-01/3-02。

## 8. Round 25 续篇（B1–B5）→ [`qwen_latent_v3.md`](qwen_latent_v3.md)

2026-12-23（Round 25 §B，新 Goal）：在 `qwen_latent_v3.md` 预注册并执行五件后续：
- **B4 T120 纯复核**（不看 T30 门槛）：**ensemble T120 = 69/120（57.5%）**，比旧 P 各 seed 67 多 2 题（vs P_s0: both 66 / only ens 3 / only P 1；McNemar 双侧 p=0.625，不显著），正确集仍 ⊆ 旧 P 3-seed 正确并集（73 行）、无新题，vs token 85/120 差 16 题；T30=16/30<17 → 按预注册**不算确认超越**。结果 `qwen_latent_v2_ensemble_120.json/.log`（`do_ensemble` 原先对 120 行误套 T30 阈值，已修脚本并更正 JSON verdict）。**P_rev T120** 只跑到 seed0 中途即按 lead 指示中止（无新落盘/结果；T30 10.33 远低，可最后补或跳过）。
- **B1** full-chain BPTT + P + LoRA（固定 1 组超参，3 seeds；T30>17 才 T120）；**B2** scheduled-sampling P（SS-ft / SS-scratch，3 seeds，纯 latent 推理）；**B3** DAgger 3 seeds + 短段 BPTT 3 seeds；**B5** 同缓存循环 token vs pure P 的 wall-clock/FLOPs（含 lm_head 观测/EOS）。脚本 `qwen_latent_v3_*.py`、预注册/结果/偏差见 `qwen_latent_v3.md`。

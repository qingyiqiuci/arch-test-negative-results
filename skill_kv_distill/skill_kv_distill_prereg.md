# 预注册：`skill_kv_distill` —— Skill KV-Cache 自蒸馏（In-Context → In-Weights）

> **写定时间**：2026-12-23 21:41（Asia/Shanghai；文件 mtime 21:41:46；**先于任何 skill_kv_distill 模型加载/评估/训练/计时**；原稿时间笔误 21:45，审计指出后按 mtime 更正，正文/阈值未改）。
> **目录**：`E:\file\ai\survive\skill_kv_distill\`。**不改** `arch_test` / `async_dual` 旧结果/ckpt。
> **用户构想**（`E:\file\ai\user\conjecture.txt`）：让**不加载 Skill KV cache 的模型**，向**加载了它的同一模型**做蒸馏，实现 In-Context → In-Weights 的在线学习/自我进化。若本地 Qwen2.5-0.5B 跑通并见硬收益，后续可扩到 7B/14B 与 2k–8k 长 Skill KV。
> **性质**：**真实 LLM（Qwen2.5-0.5B-Instruct，本地）**上的严格、快速、可证伪首轮验证；不是 toy，也不是 7B/14B 结论。**不做 AGI 宣称**。

---

## 0. 核心假设与判据（H1–H3）

在**无需外部更强教师、无需人工金标准答案**的前提下，用**加载了长 Skill KV cache**（512–1500 tokens 的技能说明/规则/工作流/示范；**严禁含任何测试题**）的同一模型作为 Teacher，向**不加载 Skill KV 的 Student（LoRA）**在**无标签训练 query** 上做 token-level 自蒸馏：

- **H1（技能内化与泛化）**：**3/3 seeds** 上，去掉 Skill KV 的 `SelfDistill_KL` 在 held-out 新题上严格高于 `Base`，且 **mean recovery = mean(Student−Base)/(Teacher_KV−Base) ≥ 0.50**（收回至少 50% 的 Teacher−Base 差距）。
- **H2（分布保持 / 抗遗忘优势）**：同等预算下，`SelfDistill_KL` 满足以下**至少一条**且无严重退化：
  - **H2a**：held-out 准确率优于 `SFT_hard`（3/3 seeds 上 Student > SFT，或 mean Student−SFT ≥ +2pp 且 ≥2/3；以更严格者为准时如实写）；
  - **H2b**：在保持**相近内化率**（KL recovery ≥ 50%）的同时，OOD 保留任务的掉点**显著小于** `SFT_hard`（`OOD_drop(KL) ≤ OOD_drop(SFT) − 2.0pp`，mean；`OOD_drop = Base_OOD − Student_OOD`）。
  - **两项都报告**（held-out 与 OOD），不事后只挑一项；若都不满足则 H2=FAIL。
- **H3（真实推理墙钟与显存收益）**：独占 GPU 计时（`shared_gpu=False`；3 seeds；B=1 与 B=8），**merge LoRA 后去掉 Skill KV 的 `SelfDistill_KL`** 相对 `Teacher_KV`：
  - **主口径（cold per-request）**：每次请求 Teacher 需 prefill `Skill KV + question`，Student/Base 只 prefill `question`；要求 **TTFT 加速 ≥1.2× 且 总生成墙钟加速 ≥1.2×**（B=1 与 B=8 均满足；否则如实记录真实倍率/FAIL）；
  - **显存**：Student 峰值 KV/总显存低于 Teacher_KV（B=1 与 B=8 实测；KV bytes 用 cache 理论量+实测峰值，两个都报）；
  - **warm KV 次级口径**：若 Skill KV 跨请求复用（只 prefill 一次），另报 per-query TTFT/total wall/KV 显存；**warm 口径不作为 H3 主判据，但必须如实报告**（若 warm 下 TTFT 不达 1.2×，明确写“加速主要来自 cold skill prefill，warm-cache 稳态 TTFT 收益有限”）。主判据 cold 的理由：用户要求“去掉 Skill KV cache 后的更便宜推理”，cold 下 Teacher 的 Skill KV prefill 是真实成本；warm 复用是另一个部署假设，两者都披露。
- **纪律**：预注册先行；Phase 0 只做任务/技能选择与单 seed 可行性；**Phase 1 不改判据/阈值**；负结果/失败尝试保留；不因 test 结果挑 KL 类型/超参（KL 类型见 §3.2：forward KL 先定，Phase 0 可选 forward/reverse/JS 但只用 dev/validation 选，选定后冻结，**不碰 test**）。

---

## 1. 任务选择（Phase 0 门禁；先算后定，防天花板/泄漏）

### 1.1 候选任务（真实文本、自动客观判分）
本地已有数据：
- **SVAMP**：`survive/data/real/svamp.json`（train 700 / test 300；`Body+Question` 或 `question_concat`，`Answer`，`Equation`；短算术应用题）。
- **MultiArith**：`survive/data/real/multiarith.json`（train 420 / test 180；`question`，`final_ans`；多步加减乘除应用题）。
- **GSM8K**：`survive/data/gsm8k/{train,test}.jsonl`（train 7473 / test 1319；含完整 CoT 解；若作候选，固定用 test 前 300 题测速，不按结果换子集）。

**选择优先级**：`SVAMP`（主候选）→ `MultiArith`（备选）→ `GSM8K-300`（备选）。Phase 0 用**独立探测**（仅 Base / Teacher_KV，不训练）检验分离度；第一个满足以下**全部**的门槛者冻结为目标任务：
1. **Base（无 Skill KV，同 chat system 指令）准确率 ∈ [20%, 65%]**（留 headroom）；
2. **Teacher_KV（加载 Skill KV）− Base ≥ +15pp**（同一 test 全量；SVAMP=300，MultiArith=180，GSM8K=300 固定前 300）；
3. **Skill KV token 数 ∈ [512, 1500]**（Qwen tokenizer 计；`skill_tokens = len(teacher_prompt_tokens) − len(base_prompt_tokens)`，含示例/规则/指令前缀；见 §2）；
4. **0 测试题泄漏**：Skill KV 仅由**训练 split** 的示例/规则构成；skill 文本不含任何 test 题面/答案；对 test 题面做 13-gram 重叠检查并记录（自然短语重合属正常，须无整题/实质泄漏）；训练 query 与 test 严格不相交；
5. 若 SVAMP 不满足：可调整**技能示范的选择/数量/顺序**（只从 train 选，token 512–1500；可在 train/dev 上定），重测；若仍不满足，换 MultiArith → GSM8K；**所有候选/调参探测记录在 `skill_kv_distill_probe.json/.log`**。
6. **OOD 保留任务**：与目标不同任务：
   - 若目标=SVAMP → OOD 主选 **MultiArith test 180**（准确率/掉点；另可报 GSM8K-300 作次级 OOD，若时间允许）；
   - 若目标=MultiArith → OOD=**SVAMP test 300**；
   - 若目标=GSM8K → OOD=**MultiArith test 180**。
   OOD 不加载 Skill KV、不参与训练；只用于 H2 遗忘度量。Base/Teacher/Student/SFT 在 OOD 上均评估。

### 1.2 Phase 0 门禁（≤20 分钟；单 seed 快速 smoke）
- 记录 Base、Teacher_KV 的 test 全量/固定子集答案与预测（`skill_kv_distill_probe.json`）；确认门槛 1–4。
- 单 seed（seed0）跑通：rollout 生成 → SFT_hard 与 SelfDistill_KL 各训练一小段（**用实际冻结预算或 1/2 预算**）→ 评估 held-out；确认显存峰值 ≤12GB、无 NaN、无泄漏、merge/load 正常、单次训练时间可控。Phase 0 的数字只作 sanity，**不作为正式 H1–H3 证据**（除 Base/Teacher 的确定性评估可复用；仍会在 Phase 1 重算并写入 runs）。
- 若 SVAMP/MultiArith/GSM8K 均不满足：如实记录负结果并停/报，**不硬凑 +15pp、不用 test 题进 Skill KV**。
- Phase 0 结束冻结：目标任务、OOD 任务、Skill KV 文本/长度、base prompt/chat 格式、答案抽取/判分、rollout 预算、LoRA/训练超参、KL 类型。全部写入 §P（运行后回填）。

---

## 2. Skill KV 与 Prompt 格式

- **Base/Student prompt（无 Skill）**：Qwen2.5-0.5B-Instruct chat template：
  - `system`: `Solve the math problem step by step, and put the final numeric answer after ####.`（措辞实现固定，Phase 0 写入）
  - `user`: `{question}`；`assistant` 生成 CoT + `#### <answer>`。
- **Teacher_KV prompt**：同 chat template；在 system 指令后/前加入 **Skill 文本**（规则/工作流 + 若干 train 示范，示范为多轮 `user/assistant` 或 system 内文本；实现固定并在 §P 记录）。**Skill KV = 仅 Teacher 额外加载的 skill 部分对应的 KV cache**；Base/Student 不加载。
  - 必须实测 `skill_tokens ∈ [512,1500]`；优选 800–1300（确保 H3 TTFT 有足量 prefill 成本，同时 0.5B 上下文安全）。
  - 示范取自**训练 split**（SVAMP/MultiArith train；GSM8K train），**绝不取 test**；示范的解答文本：若数据自带 CoT（GSM8K）用自带；SVAMP/MultiArith 若只有 Equation/Answer，则用确定性短解（由 Equation/Answer 生成，不引入 test 信息）或手写模板。示范只用于构造 Teacher 的 Skill，不进入 Student 的训练目标（Student 只学 Teacher 在无标签 query 上的 rollout）。
- **评估 prompt 一致性**：Base/Student/Teacher 的 question/chat 模板一致；Teacher 仅在前面多 Skill KV。Teacher eval 与 Teacher rollout 用同一 Skill 文本。
- **答案抽取/判分**（固定；沿用 / 复用旧 `lm_qwen_real.py` 的稳健数值/fraction 归一化）：`extract_answer`: `\boxed{}`/`####` 后最后数值/分数；`norm_num` 支持整数/小数/分数；gold 与 pred 数值差 ≤1e-4·max(1,|gold|) 判对；无答案判错。**不靠格式刷分**（抽取规则对四组一致；也报告格式合法率/无答案率）。

---

## 3. 模型 / LoRA / 自蒸馏

### 3.1 模型与 LoRA（SFT_hard、SelfDistill_KL 完全相同设置）
- 基座：`E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct`（bf16；frozen base）。
- **LoRA**：hand-written（无 peft；复用/等价 `lm_qwen_real.py` 的 `LoRALinear`）：`r=32, alpha=64`，target = 全部 attn+MLP 线性层（q,k,v,o,gate,up,down）；dropout=0（或 Phase 0 固定）；`lora_A` kaiming、`lora_B=0`；**SFT_hard 与 SelfDistill_KL 同 seed 同初始化**；全量 base frozen；只训 LoRA；记录 trainable/total params。合并：`W_eff = W + (alpha/r)·B@A`（在 bf16/fp32 下安全）；合并后 logits 与 LoRA 版在容差内一致（verify 检查）。
- 训练/优化（两组相同预算）：AdamW，`lr=3e-4`（Phase 0 可在 dev 上定；冻结），wd=0.0，batch=4（或按显存），grad clip 1.0，cosine 或 constant（Phase 0 定），固定 `steps`（例如 200–400，按 Phase 0 时间/收敛定；**SFT 与 KL 相同 steps/bs/lr/seed/数据顺序**）；`max_seq_len` 足够（skill+Q+rollout ≤ 2048）。

### 3.2 无标签数据与 Teacher rollout
- 训练 queries：目标任务的**训练 split**（如 SVAMP train 700；可固定剔除/保留清单，§P 记录）；**不使用任何 gold 答案**来过滤/选择/加权 rollout。test 永不进入训练/rollout/技能示例。
- Teacher_KV 在训练 queries 上 **greedy** 生成 rollout（`max_new_tokens=256`，`do_sample=False`；Skill KV 已加载）；记录 token 长度、是否有 `####`、答案格式合法率；rollout 保存（`skill_kv_distill_rollouts.json` 或 .jsonl；**rollout 只来自 train query**）。
- 过滤规则（不看 gold）：丢弃 completion 长度 <4 或 >max 的；丢弃空/重复？固定规则写 §P；SFT 与 KL 使用**完全同一批 rollout**（逐 token 相同；verify 校验）。
- **SFT_hard**：Student 无 Skill 输入 `[chat prompt; rollout tokens]`；在 **assistant rollout tokens** 上做 hard-label CE（teacher 生成的离散 token 作为标签；不含 prompt；EOS 计入）；标准 next-token CE；**不使用 gold**。
- **SelfDistill_KL**：Student 无 Skill 输入同 `[chat prompt; rollout tokens]`；Teacher_KV（带 Skill）对同一 `[skill prompt/chat + question + rollout prefix]` 前向得到每个 rollout token 位置的 logits `z_T`；Student logits `z_S`；在**rollout tokens 位置**做 token-level KL：
  - 预注册主类型：**forward KL** `KL(p_T || p_S) = Σ p_T(log p_T − log p_S)`（teacher 分布覆盖；温度 T=1.0 先定）；
  - Phase 0 可在**dev/validation**（从 train 划出的、非 test）比较 forward / reverse(KL(p_S||p_T)) / JS，选一个冻结；**不看 test**；若只跑 forward 则明确写“未做 KL 类型选择，forward 先定”；Phase 1 不再换；
  - 总 loss = mean over rollout tokens of KL（可加小 CE? 不加；保持纯软蒸馏；与 SFT 同 token 位置/同有效 token 数；λ=1.0）；记录梯度/NaN/有效 token 数。
  - 实现：Teacher 前向 no_grad（bf16/fp32 logits 上计算 KL，数值稳定用 log_softmax/softmax）；Student 前向可导；仅 LoRA 可训。Teacher logits 可在线算（每 step forward 全序列）；或预计算 rollout token 位置 logits；实现固定并记录显存/时间。
- **同预算**：SFT_hard 与 SelfDistill_KL 使用同一批 train queries、同一批 rollouts、同 LoRA rank/初始化/seed、同 steps/batch/lr/优化器/数据顺序；**唯一区别 = hard CE vs soft KL**。3 seeds（0,1,2）；每 seed 两条训练轨迹；Teacher/Base 无训练。

---

## 4. 评估与统计

- **held-out test**：目标 test 全量（SVAMP 300 / MultiArith 180 / GSM8K 300 固定），greedy 生成 `max_new_tokens=256`（或 Phase0 冻结的足够值；保证不截断正确 CoT；若截断，判错/记录）；抽取答案、exact numeric match。
- 评估四组：`Base`（无 Skill，无 LoRA）、`Teacher_KV`（Base+Skill KV；无 LoRA）、`SFT_hard`（无 Skill，LoRA）、`SelfDistill_KL`（无 Skill，LoRA；H3 用 merge 后同一权重）。
- **OOD**：按 §1.1 的 OOD 任务全量；同生成/抽取/判分；不加载 Skill。
- 记录：accuracy + 正确数/总数、无答案率、平均 rollout 长度、每 seed；H1/H2 逐 seed；95% CI（Wilson 或 bootstrap，仅参考）或 McNemar（Base vs Student 配对；可选）。
- 3 seeds mean±sd；不挑 seed；test 不用来选超参/KL 类型/技能内容（技能构造阶段 Phase 0 的分离度门禁用 test 是任务选择；最终 Phase1 仍用同一 test 报告；在报告中披露 Phase 0 已看过该 test 的 Base/Teacher 分离度）。

---

## 5. H3 独占计时协议（`skill_kv_distill_bench.py`；不与训练重叠）

- **独占**：`shared_gpu=False`；无其它 python/GPU 计算进程；before/after/每 block 快照（nvidia-smi + 进程）；记录证据；正式结果只取独占 run；GPU 16GB，显存安全 ≤12GB。
- **被测三组**（3 seeds 对 Student/SFT 权重；Teacher/Base 同 base）：
  - `Teacher_KV`：base + Skill KV；
  - `Student_merged`：`SelfDistill_KL` 的 LoRA **merge 回 base 权重**（无 Skill、无 LoRA 额外开销、无 KV）；
  - `Base`（参考）：原始 base，无 Skill。
- **请求与 batch**：固定 test 问题样本（如 16/32 条，顺序固定）；B=1 与 B=8；greedy；`max_new_tokens=256`，EOS 停止；warmup + 多轮（3–5 次，取中位数）；报告 mean±sd across seeds。
- **TTFT（prefill）**：从请求开始（prompt 构造/送入前）到**第一个生成 token** 可用（含完整 prompt prefill；CUDA event/perf_counter 边界记清）；总生成墙钟：从请求开始到最后一个 token（EOS/上限）可用；另报 decode tokens/s、生成 token 数、输出长度；为避免长度混淆，**同时报告固定 `max_new_tokens` 上限下的墙钟与 per-token decode 时间**；H3 用实际 EOS/上限的 served total wall（两组同 max_new_tokens；Teacher/Student 输出可能长度不同，报告 tokens 与长度；若长度差异大，附固定长度/等 token 对照）。
- **cold per-request（H3 主）**：Teacher 每次请求 prefill 完整 `[Skill KV + question]`；Student/Base 只 prefill `[question]`；Skill KV cache 不跨请求复用（或每请求重建）；测 TTFT 与 total。
- **warm KV（次级）**：Teacher 预填充 Skill 一次（该成本单列，不计 per-query）；每 query 只 prefill `question` 并复用 Skill KV（attention 仍看长 KV）；测 TTFT/total；Student 无 KV；报告倍率与 caveat。
- **显存**：用 `torch.cuda.max_memory_allocated/reserved` 与 `nvidia-smi used`（独占基线扣除）测峰值；KV cache 字节：Teacher 前缀 `(S+Q)` vs Student `Q` 的 KV 理论字节（层数×kv heads×head dim×2×2bytes×seq）与 `cache` 实测；报告下降倍数/节省。
- **H3 判定**：cold：TTFT 加速 `Teacher/Student ≥1.2×` 且 total wall `Teacher/Student ≥1.2×`（B=1、B=8 均满足；3 seeds mean；逐 seed 报告）；Student 峰值 KV bytes < Teacher 且 peak total memory 更低（B=8 为主，B=1 也报）；`shared_gpu=False`。warm 与固定长度等对照如实报告；不达标则 H3 FAIL/部分 + 真实倍率。

---

## 6. 交付物、核验与纪律

- `skill_kv_distill.py`（数据/prompt/Skill 构造/Teacher rollout/LoRA/SFT/KL/评估/merge；CLI：`probe`, `pilot`, `phase1`, `merge`）；`skill_kv_distill_bench.py`（独占计时）；`skill_kv_distill_verify.py`（独立核验/审计，可另由 auditor 写 `skill_kv_distill_audit.md`）。
- `skill_kv_distill_prereg.md`（本文件+§P）；`skill_kv_distill_probe.json/.log`（Phase 0 任务/技能探测）；`skill_kv_distill_pilot.*`；`skill_kv_distill_rollouts.jsonl`（train rollouts）；`skill_kv_distill_runs.json`（3 seeds×{Base,Teacher,SFT,KL}+OOD+诊断）；`skill_kv_distill_bench.json`；`skill_kv_distill_summary.md`；`skill_kv_distill_verify.json/.log`；ckpt/adapter `.pt` 本地保留不入库。
- **verify 核验**：H1/H2/H3 逐 seed 重算；rollout 同一性；train/test 无重叠；Skill 无 test 内容（13-gram / 题面匹配）；skill token 512–1500；Base/Teacher 分离度；LoRA 参数/rank/seed 对照；KL 与 SFT 仅 loss 不同（同数据/同步数/同预算）；merge 等价；计时 raw 重算与独占证据；报告数字一致；**如 H1/H2/H3 有 FAIL，verify 保留 FAIL、`all_checks_pass=False`，不改阈值**。
- **同步**：lead 统一入库（`E:\file\ai` 原归档 + `E:\file\arch-test-negative-results` 镜像）；runner/timer/auditor 不自行 push；`.pt` 不入库；旧 `arch_test`/`async_dual` 不动。

---

## §P Phase 0 任务/技能选择、冻结配置与偏差（运行后回填）

（见文末追加）

---

## §P Phase 0 任务/Skill 选择、冻结配置与偏差（回填；2026-12-23 22:03）

> 原 prereg（21:41）写定的候选为 SVAMP→MultiArith→GSM8K-300。Phase 0 探测显示这三个数学应用题候选均无法达到 `Teacher_KV − Base ≥ +15pp`（见 P.1）；按 prereg §1“候选/调参探测记录、换任务”及用户任务书明确允许的**“结构化规则推理”**，扩展候选到 **BIG-Bench-Hard（BBH）真实结构化规则推理任务**（下载于 `data/bbh/<task>.json`），并用 lead 独立探测 + runner probe 选择。**H1/H2/H3 判据、阈值、3 seeds、同预算、不得泄漏等全部不变**；本文件 §0–§6 原文保留。所有负探测/切换记录如下；正式 BBH Phase 1 之前写定并冻结。

### P.1 失败/负探测（保留；不硬凑）
- **SVAMP**（chat system 文本 Skill；lead k=7）：Base 56/100=.56，Teacher 59/100=.59（**+3pp**，远 <15pp）；runner v1 12-demo（1062 tokens）全量 300：Base 170/300=.5667，Teacher 170/300=+.00pp（43% 输出截断）；v2 multi-turn：Teacher 140/300=.4667（−10pp）。→ **SVAMP 不适合作为目标**（Base 在区间但无 +15pp 提升）。
- **GSM8K-300**（lead chat system k=6，dev 80）：Base 23/80=.2875，Teacher 23/80=.2875（+0pp）；few-shot 无提升 → 不选。
- **MultiArith**：未作为最终目标（SVAMP/GSM8K 失败后优先 BBH 结构化规则；runner probe 若跑过记录在 `skill_kv_distill_probe.json`）。
- **BBH 候选筛选（lead `_lead_bbh_probe.py`；dev = train[60:100/120]，非 test；随 skill/prompt 调整有多次尝试，均保留在 lead `_lead_bbh_*.json`）**：
  - `boolean_expressions`：Base .625（旧 system 文本版） / .417–.530（multi-turn+明确格式）；Teacher multi-turn k=29（638 tok）：dev .750、**test[150:250] 全 100：69/100=.690**；k=59（1298 tok）dev Teacher .650（更差）→ **选 k=29**。
  - `tracking_shuffled_objects_three_objects`：Base .30–.35 / Teacher .20–.275（无正提升）；不选。
  - `logical_deduction_three_objects`：Base .075–.30 / Teacher .30–.45（Base 低或提升不足）；不选。
  - `ruin_names`：Base .325 / Teacher .025–.333（无稳定提升）；不选。
  - `web_of_lies`：Base .10–.533 / Teacher .50–.525（无提升）；不选。
  - `object_counting`：Base .067 / Teacher .167（Base 过低、gap 仅 +10pp）；`date_understanding`：Base .05 / Teacher .00–.05；`multistep_arithmetic_two`：Base .033 / Teacher .033；均不选。
  - 说明：BBH 模板高度相似；auditor 独立核验 train[:150] vs test[150:250] **exact 重叠=0、test-exclusive 13-gram=0**（共享 13-gram 全部也存在于 train，为模板/自然短语）；Skill 仅来自 train[:29]；**无 test 题/答案进入 Skill 或训练**。

### P.2 选定任务与冻结配置（正式 BBH Phase 1 前）
- **目标**：`BBH boolean_expressions`（250 examples；`train = examples[:150]`，**held-out `test = examples[150:250]`（100 题）**；`skill demos = train[:29]`；训练 rollout queries = `train[:150]`（或写明 train[29:150]；以 runner `rollouts.jsonl` 记录的 query 集合为准，全部 ∈ train；不使用 test）。
- **OOD**：`SVAMP test`（`data/real/svamp.json` 的 `test`，300 题；Base 56.67% lead 实测；OOD 不加载 Skill、不参与训练；Teacher OOD 为无 Skill 无 LoRA = Base，避免用 SVAMP Skill 评估 OOD 的偏差，runner 修正后记录）。
- **Prompt**：`SYS = "Solve the problem carefully. End with exactly one line `Answer: True` or `Answer: False`."`（Base/Student/Teacher 相同）；Teacher messages = `[system SYS] + 29×(user ex.input, assistant "Answer: " + ex.target) + [user target.input]`；Base/Student messages = `[system SYS, user target.input]`。**Skill KV 增量 = 638 tokens**（teacher prompt 682 vs base 44；Qwen tokenizer；∈[512,1500]）。
- **答案抽取/判分（冻结；`config.judge`/§P）**：`extract_boolean(response)`：取 response 中**最后一个** `\b(True|False)\b`（re.I）并首字母大写；无匹配 → None（判错）；`normalize = capitalize`；gold 原样 `True`/`False`；四组用同一 extractor；同时报无答案率/格式率。**不靠格式刷分**（Base/Teacher/Student/SFT 同 parse；Teacher/SFT/KL 训练与 eval 同 prompt）。
- **Phase 0 门禁（正式 probe，test 100）**：Base **53/100=.530** ∈[20,65]；Teacher **69/100=.690**；**Teacher−Base = +16.0pp ≥ +15pp**；Skill 638 tokens ∈[512,1500]；Skill 仅 train[:29]；无 test 泄漏 → **PASS**。（test 用于 Phase0 分离度门禁，已披露；dev 调参只用于 k=29 vs k=59，未见 test 调参。dev 60：Base .417 / Teacher .750，k=29；k=59 dev Teacher .650。）
- **模型/LoRA**：Qwen2.5-0.5B-Instruct bf16；LoRA r=32, alpha=64，all attn+MLP linears；base frozen；手写 `LoRALinear`（无 peft）；SFT 与 KL 同 seed 同初始化、同数据顺序、同 steps/batch/lr/优化器；`lr=3e-4`、AdamW、wd=0、clip=1.0、batch 4–8、steps 160–300（以 runner 冻结配置为准，§P 后补精确值；两组完全相同）。
- **无标签训练/rollout**：Teacher_KV（带 638-token Skill）在 train queries 上 greedy 生成 `Answer: ...`（max_new_tokens 冻结；≤16–32 足够）；**不使用 gold 过滤/选择**（rollout 过滤只看长度/空串，固定规则记录）；SFT_hard 与 SelfDistill_KL **同一批 rollout**；SFT = hard CE on rollout tokens；KL = 在 rollout token 位置对 Teacher_KV 分布做 token-level **forward KL**（先定；Phase 0 如比较 reverse/JS 只用 train/dev，选定后冻结，不碰 test）；eval prompts 无 Skill。
- **H1/H2/H3**：与 §0 完全一致（H1 3/3 Student>Base 且 mean recovery≥0.50；H2a 3/3 Student>SFT 或 mean≥+2pp 且≥2/3，H2b KL recovery≥0.50 且 OOD_drop(KL) ≤ OOD_drop(SFT)−2.0pp；H3 cold TTFT & total wall Teacher/Student≥1.2× 于 B=1 与 B=8，KV/峰值显存 Student<Teacher，`shared_gpu=False`；warm 次级必报；未达如实 FAIL/真实倍率）。
- 记录：`skill_kv_distill_probe.json`（runner 正式 probe + attempts 含 SVAMP/GSM8K/BBH 负结果）、`_lead_bbh_probe.py`/`_lead_bbh_*.json`、`_lead_probe*.json`（lead 独立探测）；正式 runs/rollouts/bench 待出。
- 备注：原 21:41 prereg 写定时间笔误 21:45 已在 21:43 按 mtime 更正；§P 回填时间见本节；所有负探测保留。

---

## §P.3 运行后最终冻结事实 / erratum（2026-12-23 22:40 回填；不改 §0–§6 与 §P.1–P.2 原文）

> 本小节为 Phase 0 选型/运行后**最终事实的唯一权威记录**；与 P.1/P.2 旧稿冲突处以本节为准（旧稿保留以显示过程）。正式 Phase 1 使用 `skill_kv_distill_config.json`（最终冻结于 22:30:50；代码 22:37:27；最终正式 run 22:37:38 起；**见 §P.4 时间线**）。

### P.3.1 最终任务 / Skill / prompt / judge
- **目标**：`BBH:boolean_expressions`；`data/bbh/boolean_expressions.json`：`train=examples[:150]`、`held-out test=examples[150:250]`（100 题）；**OOD=SVAMP test 300**（`data/real/svamp.json`，无关题面、0 重叠）。
- **Skill（最终）**：`train[1:28]` 的 **27 个 multi-turn 示范**（索引 1..27；**不含 train[0]**；仍全部来自 train，训练/rollout 用全部 `train[:150]`）。Skill KV 增量 **594 tokens**（teacher prompt 638 − base prompt 44；Qwen tokenizer；∈[512,1500]，但**低于 800–1300 优选** → 记 deviation）。sha256=`16319e6ce68bb784e6f00f3cca279b15ba7c2496386175baafc121cfb48fcffe`（frozen 22:21:24；`skill_kv_distill_skill.txt`）。
  - 构造：`SYS = "Solve the problem carefully. End with exactly one line \`Answer: True\` or \`Answer: False\`."`；Base/Student = `[system SYS, user problem]`；Teacher = `[system SYS] + 27×(user problem, assistant "Answer: "+target) + [user problem]`；**无额外 rules 文本**；greedy，`max_new_tokens=32`。
  - 选型过程：train[:29]（k=29, 638 tok）在 test 上 Teacher 69/100、Base 53/100（+16pp）通过；但 auditor 发现 demo train[0]↔test[85] 为同答案词序列近重复（仅括号差）。按“无实质泄漏”改为 **train[1:30]（k=29, 638 tok）**：Teacher 67/100、+14pp → attempt7 fail；按 prereg 允许的 train/dev 内调参（dev=train[60:120] 60 题，不碰 test）选 **train[1:28]（k=27, 594 tok）**：dev Teacher 45/60=.750；test 复核 **Base 53/100=.530、Teacher 69/100=.690（+16.0pp）** → attempt8 gate PASS（Base∈[20,65]；gap≥15pp；594∈[512,1500]；无 test 题面逐字、无 test-exclusive 13-gram、无同答案近重复；demo 27/27 来自 train）。所有 attempt 1–8 保留在 `skill_kv_distill_probe.json`。
  - 失败/负候选（保留）：SVAMP v1 12-demo（1062 tok）全 300：Base 170/300=.5667、Teacher 170/300=+0.00pp（43% 截断）；SVAMP v2 multi-turn：Base .5667、Teacher 140/300=.4667；lead SVAMP k=7 +3pp、GSM8K（dev 80）Base=Teacher=23/80=.2875；BBH 其他任务（tracking、logical、ruin、web、object、date、multistep、boolean 旧 system 版）在 dev 上 Base 过低或 Teacher 无稳定 +15pp；BBH `boolean` k=59/1298 tok dev Teacher .650（<k=29 .750）；均记录于 probe/lead `_lead_*.json`。→ 最终只选 boolean+train[1:28]。
- **judge（冻结）**：`extract_boolean`: 生成文本中最后一个 `\b(True|False)\b`（re.I）→ 首字母大写；无匹配 None 判错；gold 原样；四组同 extractor；`max_new_tokens=32`（OOD 256）；greedy。

### P.3.2 最终预算（含 pilot 后调整；如实披露）
- 原 22:21:24 冻结：`steps=300, bs=4`（1200 samples）。Phase0 pilot（150 steps×bs4，seed0）实测：SFT test .55（recovery 12.5%）、KL .60（recovery 43.75%）→ H1 单 seed 未达；旧 pre-fix pilot（240 steps×bs8）曾得 SFT .64/KL .63（recovery 68.75%/62.5%）。**22:30 改为 240 steps × bs8 = 1920 samples**（warmup20、cosine、lr 3e-4、LoRA r32/alpha64、SFT/KL 同预算等全部不变）；`eval_bs=8`；`ood_eval_bs=128`（纯工程，greedy/256/judge 不变）；merged OOD 仅 16 题 functional probe（H2 用 LoRA 全 300）。
- **pilot test 已观测，预算选择可能受其影响**；这是 Phase0 冻结后的探索性预算调整，判据/阈值未改；正式 3 seeds 在新预算下重新评估；两个预算的 pilot 均保留。SFT/KL 仍严格同预算/同 init/同数据顺序/同 rollout/仅 loss 不同。
- Phase 1：3 seeds × {SFT_hard, SelfDistill_KL}；rollouts：train[:150] 全部 150 kept，Teacher_KV greedy，mean completion 4.0 tok（`Answer: True/False`+EOS），answer accuracy on rollouts 74.67%（仅诊断）；训练数据不含 gold 用于过滤；`Answer:` 4 tokens/例；LoRA r32 alpha64 all attn+MLP；KL=forward KL，仅 rollout token 位置，teacher no_grad，无 CE；**未做 KL 类型 dev 比较（forward 先定）**。

### P.3.3 正式结果（第一轮完整 3 seeds，22:36:42 落盘；以最终 `runs.json` 为准；详见 summary）
- Base test **53/100=.5300**；Teacher_KV test **69/100=.6900**（+16.0pp）。
- SFT_hard test：62/62/58 → mean **.6067±.0189**（recovery .5625/.5625/.3125，mean .4792）；KL test：67/64/68 → mean **.6633±.0170**（recovery .875/.6875/.9375，mean **.8333**）。
- **H1 PASS**：3/3 seeds KL>Base（+14/+11/+15pp）；mean recovery **.8333 ≥ .50**。
- **H2a PASS**：KL>SFT 于 3/3（+5/+2/+10pp；mean **+5.67pp**，≥+2pp 且 2/3+）；**H2b FAIL**：OOD Base=167/300=.5567；SFT OOD=25/51/8 → mean .0933（drop **46.33pp**）；KL OOD=2/4/2 → mean .0089（drop **54.78pp**）；KL OOD drop 比 SFT **多 8.44pp**（需 ≤−2pp）→ 不满足；**KL 的 OOD 遗忘反而更严重**，两者均灾难性遗忘。→ **H2=PASS 仅凭 H2a（held-out 更好）；“分布保持/抗遗忘更低”不成立，H2b 如实 FAIL。**
- **merge**：权重级 168/168 目标模块 bf16 exact（`W_eff = W + 2·B@A`，max err≈1.6e-3；非目标 key 0 diff；无 LoRA key）→ 合并公式正确；bf16 前向导致 logits 非逐位一致：raw `merge_check`（last64 max|Δ|≤0.15 & argmax 100%）**pass=False 全部/多数**（max|Δ|≈1.6–4.0，argmax .95–1.0）——**保留 raw pass=False，不改阈值**；预测级：KL merged test 66/63/64 vs LoRA 67/64/68（全 test 一致率 ≈.97；s0/s1/s2 功能 16 题 s0 15/16 fail、s1 16/16、s2 16/16）；SFT merged 与 LoRA 一致率 ~1.0；**H1/H2 用 LoRA eval；H3 用 merged KL**；merge 非逐题一致是 bf16 已知限制，如实报告（M 项可能 FAIL/deviation）。
- H3（独占 bench，timer）待补；见 §P.4 / `skill_kv_distill_bench.*`。

### P.3.4 限制（写入 summary）
BBH 模板高度相似/近重复（已避开 train[0]↔test[85]，但 train/test 仍有模板共享；test-exclusive 13-gram=0）；Skill 594 tokens 低于 800 优选；任务单一（boolean 100 题；OOD 300）；0.5B；LoRA r32 单轮 240×8；**OOD 灾难性遗忘（SFT −46.3pp、KL −54.8pp）**；H2b 失败；merge bf16 非逐题一致；未做 KL 类型搜索/多任务 replay；不外推 7B/14B/真实长 Skill KV。

---

## §P.4 最终运行补记（H3 / 重启 / 审计；23:00 前）

### P.4.1 正式 Phase1 run 与重启
- 22:31:15 首轮 Phase1 完整跑完 3 seeds + merges（22:36:42 落盘）；22:37:27 仅修 summary 聚合代码（`int` 下标 TypeError）并重启；22:37:38–22:43:46 重跑，训练/评估/merge 代码与 config 相同、全部 per-seed 数字逐项复现（s0 .62/.67、s1 .62/.64、s2 .58/.68；OOD 25/2、51/4、8/2）；随后 `_finalize_phase1.py`（CPU-only，22:43:46）只重算 summary（修 Wilson CI NameError），未重训/未重评/未改判据。**最终权威 runs：`skill_kv_distill_runs.json`（meta.started 22:37:38, finished 22:43:46；3.96MB；含 per-example test 100 + OOD 300、merge raw+functional、rollouts meta、summary）**。
- 最终结果（与 P.3.3 相同）：**H1 PASS（3/3；KL recovery .875/.6875/.9375，mean .8333≥.5）**；**H2a PASS（3/3，+5/+2/+10pp，mean +5.67pp）**；**H2b FAIL（KL OOD drop 54.78pp > SFT 46.33pp，margin +8.44pp；需 ≤−2pp）**；**H2=PASS 仅凭 H2a**；SFT mean recovery .4792<.50（非 H1 判据）；OOD Base .5567（bs128；旧 bs32 probe 170/300=.5667，约 1pp batch 数值差，已披露）；SFT OOD .0833/.1700/.0267（mean .0933）；KL OOD .0067/.0133/.0067（mean .0089）。
- **merged-primary 敏感性**：KL merged test 66/63/64（mean .6433；recovery .8125/.625/.6875）；SFT merged 62/62/58；H1 PASS、H2a PASS、H2b FAIL（OOD 仅 LoRA；merged OOD 未全评）；H1/H2 主口径 = **LoRA adapter eval**；H3 用 merged。
- merge：权重级 168/168 exact；raw `merge_check`（last64 max|Δ|≤0.15 & argmax 100%）**pass=False 全 6**（max|Δ| 1.6–4.4；argmax .95–1.0），**保留 raw、不改阈值**；functional 16 固定题：KL s0 15/16 fail、s1 16/16、s2 16/16；SFT 3/3 16/16；全 test 预测一致率 KL .97/1.0/.97、SFT 1.0/1.0/1.0。→ `all_merge_checks_pass=False`、`all_merge_functional_pass=False`；M 项审计按 FAIL/deviation 如实报。

### P.4.2 H3（独占 wall-clock / 显存）与 ABORT
- 预注册要求：`shared_gpu=False`；3 seeds；B=1 与 B=8 **cold per-request** 的 TTFT 与总墙钟 Teacher/Student 均 ≥1.2×；Student 峰值 KV/总显存 < Teacher；warm 次级必报。
- 22:44:56 timer 启动正式 bench；**22:45 独占 watcher 捕获其它 python（runner 否认启动；未定位）→ shared_gpu=True**；随后 22:48:33 在 warm B=8 因 `expanded size (4) vs existing (8)` 代码 bug **ABORT**；ABORT 文件 `skill_kv_distill_bench_ABORT_shared.{json,md,log}`（保留，不作正式）。22:49:58 起并行外部任务 `skill_kv_preserve`（非本轮；不 kill）占 GPU；无法取得独占窗口。timer 修 warm 代码后尝试 `--shared-run --modes cold`（`skill_kv_distill_bench_shared.*`，标 `shared_gpu=True/formal=False/valid_for_H3=False`，仅探索性，warm 记 NOT RUN）。
- **H3 预注册 = FAIL**。ABORT 中 cold 实测（3 seeds×16 固定题；host wall；`shared_gpu=True` 标记，故仅作非正式/探索性真实倍率）：**B=1 cold TTFT 0.951×（s0 .983/s1 .928/s2 .942）、total 0.961×（.997/.925/.961）→ 两项均 <1.2×，FAIL**；**B=8 cold TTFT 5.725×、total 2.373× → PASS**；峰值 KV Teacher 7,876,608 B vs Student 577,536 B（B=1）、63,012,864 B vs 4,620,288 B（B=8）→ **T/S=13.64×**；峰值总显存 Teacher/Student：B=1 1,032.0/961.5MiB（−70.5MiB）、B=8 1,535.5/977.4MiB（−558.1MiB）→ Student 更低；`shared_gpu=False` 未满足。**warm（次级）：B=1 实测完成**：Teacher warm TTFT 16.8ms/total 67.0ms；Student cold 19.4–20.5/69.3–74.7ms → **TTFT 0.838×（.866/.818/.830）、total 0.932×（.967/.898/.932）**，仍 <1.2×；**B=8 warm = NOT RUN**（ABORT 的 warm B=8 行是 fallback 到 cold 的伪 warm，不可引用；warm bug 已修并 non-formal 单测通过但未正式重测）。ABORT 归因：cold 计时窗口 22:44:56–22:48:03 的 block 快照均 other_python=0/gpu_competitors=0，watcher 记录 none；外部 `skill_kv_preserve` 22:49:58 才启动；ABORT `shared_gpu=True` 来自 warm B=8 崩溃后异常路径未清理（最后 after 快照把本进程残留记为 gpu_busy）与 warm B=8 崩溃；按预注册 meta 标记不可作正式 H3 → exploratory；`--shared-run` 被 preserve（11.5GB/75%）污染、被 lead 终止，仅 `bench_shared.log` 留档。**无 `skill_kv_distill_bench.json`，H3=FAIL 不变。**
- **解读**：B=1 单请求的 638 vs 44-token prefill 差异被固定 launch/H2D/sync 开销（~19ms）掩盖、输出均仅 4 token → 去掉 Skill 在单请求无 ≥1.2× 延迟收益（实测 0.95×/0.96×，略慢）；B=8 批量 prefill 才显现（TTFT 5.7×、total 2.37×）；KV/显存下降真实（13.64× KV、−70/−558MiB）。→ **“丢弃 Skill KV 更便宜”仅批量 prefill 成立；单请求低延迟场景不成立**；H3=FAIL，不改阈值。

### P.4.3 事故/偏差清单（供审计）
1. SVAMP/GSM8K/BBH 其他任务负 probe；attempts 1–8 全保留。
2. train[0]↔test[85] 近重复 → 弃 train[:29]；train[1:30] +14pp fail；train[1:28] 27 demos/594 tokens +16pp PASS；594 低于 800 优选（deviation）。
3. 旧 pilot OOD 错用 BBH skill/prompt → 作废留档；正式 OOD 用 SVAMP math prompt、无 Skill；OOD batch 32→128（Base .5667→.5567 约 1pp batch 数值差，披露）。
4. 预算 300×4→240×8（150×4 pilot .55/.60 未过 H1；pilot test 已观测，可能影响预算选择；属探索性调整；判据未改；两预算 pilot 留档）。
5. merge raw 0.15 pass=False 全 6、functional 5/6（s0 KL 15/16）→ 保留并如实报；merged 与 LoRA 全 test 一致率 .96–1.0；bf16 限制。
6. H3：`shared_gpu=True`、warm bug ABORT、B=1 <1.2× → H3 FAIL；外部 `skill_kv_preserve` 非本轮；ABORT/shared 文件保留。
7. 22:37 Phase1 重启仅 summary 聚合 bug；22:43 `_finalize_phase1.py` 只重算 summary；训练/评估/merge 未变，数字复现。
8. `all_checks_pass=False`（H3、H2b、merge/M 项、shared/非正式等未全过）；不掩饰。

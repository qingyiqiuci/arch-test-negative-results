# fork_more 预注册（#4 分叉出口剩余项 F1–F4；Round 25，2026-12-23 06:35 写于跑数之前）

> 负责人：fork-runner。目录：`E:\file\ai\survive\arch_test`。只新增 `fork_more_*` 文件，不改已有脚本/报告。
> 硬件：单张 RTX 5080 16GB；GPU 安全：同时 ≤2 个 Qwen 进程、total used ≤12GB；**计时类实验只在 lead 放行独占窗口后跑**，训练/正确性先做。
> 性质：合成 8 项查表 toy（`fork_exits.gen_data`），非真实 LLM/动作/多卡；所有结论限定在本 toy、本实现、单卡、B≤512。

## F1 full 公平对照（`fork_more_f1.py`）

**问题**：#4d 中 `lora_batched` 比“full 串行”快 10–23%（B≤128），但 full 只跑了原串行实现。给 full 同等工程优化后，LoRA 的 wall-clock 优势是否还在/反转？

**方法**（同一批 #4d checkpoint：`fork_async_ckpt_{lora,full}_R{6,8}_s{0,1,2}.pt`；测试输入 `gen_data(..., seed=999, act_mode=think)`；无训练）：
- `full_serial`：原 `ForkModel.forward`（full，三分支串行，baseline）；
- `full_batched`（新）：三分支权重按 branch 堆叠，`bmm((3,BT,D),(3,D,out))` 分组线性 + 一次 batch=3B 的 SDPA；与 `lora_batched` 同粒度（每层一次分组 GEMM/SDPA，Python 循环 1× 而非 3×）；数学与 `full_serial` 相同；
- `full_compiled`（新）：`torch.compile` 包装 `full_serial`（inductor 默认模式；若 `reduce-overhead` 可用则另报）；
- `full_batched_compiled`（新，若 compile 可用）：`torch.compile` 包装 `full_batched`；
- `lora_serial` / `lora_batched` / `lora_batched_compiled`：既有/同法 compile 的 LoRA 对照（同 checkpoint）。
- 计时：独占 GPU；B∈{1,32,128,512}；每 B 每种方法 5 轮，轮内方法顺序正反交替（interleaved），每轮前后 `cuda.synchronize()`；B=1 每轮 32 seqs（逐 seq 调用），B=32/128/512 每轮 1024/1024/2048 seqs；取每 seed 中位数，再报 3 seeds 均值±sd（ddof=1）。单位 ms/seq。
- 正确性：固定 128 seqs，比较各方法相对 `full_serial`/`lora_serial` 的 max abs logit diff；**必须 <1e-3** 才计入结论；否则标 invalid。

**预注册判据**（按 B 分别判定；用 3-seed 均值比）：
- **LoRA 仍有优势（该 B）**：`lora_batched ≤ 0.90 × best_full`（best_full = `full_batched`/`full_compiled`/`full_batched_compiled`/`full_serial` 中该 B 均值最快者），即至少快 10%；
- **反转（full 更快，该 B）**：`best_full ≤ 0.90 × lora_batched`；
- 否则记为“同档/无实质差异（±10% 内）”。
- 总判定：若 B∈{1,32,128} 中 ≥2 个 B 判为“LoRA 仍有优势”→ “公平优化后 LoRA 仍保有 wall-clock 优势”；若 ≥2 个判为“反转”→ “反转”；否则“优势消失/同档”。
- 附：`full_batched/full_serial`、`full_compiled/full_serial` 的加速比；若 full 的某项优化本身无效（如 compile 失败），如实报并只以可运行方法为 best_full。

**已知质量**（#4d 同 checkpoint，不再训练）：lora R6 macro .9995、full R6 .9916；lora R8 .9983、full R8 .9967（3 seeds 均值）→ 质量同档/略高，F1 只判时间。

## F2 非对称 5 类 action loss（`fork_more_f2.py`；参考 `fork_gate_ft.py`）

**问题**：把 abstain 写进 action softmax（5 类 = 4 动作 + abstain），用 cost-sensitive/expected-cost 损失端到端训练，能否优于阈值法/冻结 gate/端到端 gate（#4c/#4d 的 5:1 结果均为负/中性）？

**设置**：act 目标同 #4b/#4d（`act_mode=think`：4-hop 值 v⁴(q) 的粗 4 类）。代价矩阵：正确动作 0、错动作 `c_wrong=r`、弃权 `c_abstain=1`；比例 r∈{5,10}。期望代价损失（归一化到 [0,1]）：
`L_act5 = E[cost]/r = 1 − p_true + p_abstain/r`；总损失 `=(CE_speak + CE_think + L_act5)/3`。5 类头：前 4 维沿用 4 类动作 logits，第 5 维 abstain；决策 = 5 类 argmax（类 4 → 弃权）。Bayes 最优阈值 = 1−1/r（5:1→.8；10:1→.9），5 类期望代价损失的 argmax 决策与之一致。

**训练**：从头训练 1000 步（与 #4d 配方相同：24k train seed101，bs256，AdamW lr1.5e-3 cosine→1e-4，warmup100，wd.01，3 seeds 0/1/2；lora R6 与 full R6 各 3 seeds × r∈{5,10}）。训练期间只存 train loss；val 不参与（test 只评一次）。checkpoint 存 `fork_more_f2_ckpt_{variant}_R6_r{r}_s{seed}.pt`（本地，.gitignore 忽略）。

**基线（同一 3k test，seed 202；每个 r 分别算）**：
- 4 类 #4d 模型（lora R6/full R6，3 seeds）的 raw Bayes 阈值（p_max≥1−1/r）、温度校准后 Bayes 阈值（温度在 val 2000 seed303 上拟合）、val 选阈值；
- 冻结 backbone 的学习 gate：`fork_action_cost.train_gate(..., c_wrong=r, c_abstain=1)` 在 4 类 #4d 隐状态上训练（每 seed；r=5 已有 #4c 结果，重算以保证同脚本口径；r=10 新增）；
- 端到端 gate 微调：r=5 用既有 `fork_gate_ft.json`；r=10 用既有 `fork_gate_ft.py --c_wrong 10 --out fork_more_gateft10.json`（不改脚本，仅新输出）。

**指标**（3k test，3 seeds 均值±sd）：coverage（行动比例）、selective_err（行动中错误率）、expected_cost（每样本：行动错 r、弃权 1、行动对 0）、act4_acc（前 4 logits argmax 对真标签；衡量动作表征）、decision_acc（5 类 argmax==真标签；弃权计错）、speak/think acc、macro4=mean(speak,think,act4_acc)（与 #4d macro 同口径）、act ECE：`ece_act4`（前 4 logits softmax，15 bins）+ `ece_decision`（5 类 max prob 为置信、5 类 argmax 正确为准确）；另报 act5 模型的“阈值重决策”（在前 4 类重归一化概率上用最优阈值）作次指标。

**预注册判据**（每个 (variant, r, 方法) 均值）：
- **正结果**：act5 期望代价训练得到的 test `expected_cost` 比以下基线中最好者低 **≥10% 相对**（且绝对差 >0.0005），同时 `macro4` 不比 4 类基线低 >0.5pp、speak/think 不低 >0.5pp；
- 若期望代价更低但 <10% 或 macro 损失 >0.5pp → **中性/权衡**；若更高 → **负结果**；
- 无论结果，均报告 coverage/selective_err 的取舍（act5 是否学会在低置信时弃权）与 ECE。
- 预期（写在前）：full 的 4 类错误率 ~1.5–2%，5:1 代价下弃权可降代价；LoRA 错误率仅 ~0.03–0.1%，代价接近 0、分辨率极低，可能看不出差异；若负结果如实记录。

## F3 适配消融 / 补 seed（`fork_more_f3.py` + 既有 `fork_exits.py` 新输出）

**A. 新训练变体（#4d 同配方：24k train seed101、act=think、bs256、1000 步、lr1.5e-3 cosine、warmup100、wd.01、3 seeds 0/1/2；test 3k seed202）**，由 `fork_more_model.py` 定义：
- `lora_r8` / `lora_r32`：LoRA rank 8/32（α 固定 16 → scale=α/r；R6、R8）；
- `lora_ln`：LoRA r16 + **per-branch LayerNorm**：每层每分支一个独立 `LayerNorm(d)`（可学习 affine，初始恒等），作用于该分支进入共享 block 前的隐状态 `z ← block_lora(blk, LN_b(z), lora[b][i])`（R6、R8）；
- `adapter_lora`：LoRA r16 + 每分支每层 bottleneck adapter（`Adapter(d, r=16)`，同 `fork_exits.py`，`z ← block_lora(blk,z,lora[b][i]); z ← adapter[b][i](z)`）（R6、R8）；
- `lora` R4/R5/R7（LoRA r16；R6/R8 用 #4d 已有 3 seeds 作锚点）。
所有新变体 3 seeds；report params、speak/think/act/macro、train_seconds。

**B. 补 seed（沿用旧配方：`fork_exits.py`，act=v0、n_train 20000、1000 步；与旧 rank128/shared 2/1 seeds 合并为 3 seeds；与 #4d act=think 不可直接横比，单独标注）**：
- adapter rank128（`adapter_r=128`，R6/R8，补 seed 2 → 3 seeds）；
- `shared`（R6/R8，补 seeds 1,2 → 3 seeds）。
命令写到新输出：`fork_more_rank128_runs.json`、`fork_more_shared_runs.json`（不改旧文件）。

**预注册判据/读法**（描述性为主；不改变 #4d 主结论）：
- rank：若 rank8/32 的 R6/R8 macro/think 与 r16 差 ≤0.5pp → 记“rank 不敏感（8–32 同档）”；若差 >1pp → 记“rank 敏感”；报告排序与 params。
- per-branch LN / adapter+LoRA：相对 LoRA r16 均值 macro 或 think 提升 >0.5pp 记“有增益”，否则“无显著增益”。
- R4/R5/R7：给出 LoRA 的深度曲线（think/macro vs R），检查 R6 是否拐点/是否 R4 已足。
- rank128 seed2：合并 3 seeds 报 mean±sd，检查旧“rank128 缩小差距但不稳”的 2-seed 读法在 3 seeds 下是否成立。
- shared：3 seeds 报 mean±sd，检查“仅共享分支（无每分支适配）明显低于 LoRA/full”是否成立。

## F4 异构深度 / 真异步流（`fork_more_het.py`）

**模型**（主配置，唯一）：共享 trunk 4 层 + 共享分支 block 栈 R=8 层 + 每分支每层 LoRA r16（同 #4d `LoRABranch`）；**分支深度异构**：`speak` 只用前 **2** 层、`act` 用前 **4** 层、`think` 用全部 **8** 层（总深度 6/8/12）。即各分支 LoRA 只加在其所用层上（参数：trunk + 8 共享 block + LoRA(2+4+8)=14 个 LoRA 层 + 3 heads；参数量报表）。训练同 #4d 配方（24k、1000 步、bs256、3 seeds 0/1/2、act=think）；test 3k seed202。

**执行方式（同一 checkpoint）**：
- `het_serial`：trunk 后按 speak→act→think 串行算各自层数；
- `het_stream`：trunk 后三个分支各占一个 CUDA stream 并发；
- `het_batched`：分层分段 batch 向量化：层 0–1 全 3B，speak head；层 2–3 用 2B（act,think），act head；层 4–7 用 B（think），think head；
- 基线（同 bench 进程内重测，同 B）：同质 `lora_serial`/`lora_batched` R6 与 R8（#4d checkpoint，所有分支满深度）。
- 计时：独占 GPU；B∈{1,32,128,512} wall（ms/seq，5 轮 interleaved）；TFO/TTA/TTFB 用 CUDA events（每 B 5 轮×1 batch，取中位数）：`ttfb_ms` = 请求进入（含 trunk）→ 首个输出（speak）就绪；`tta_ms` = 请求进入 → 全部输出就绪；另记 fork 后 `tfo_ms`。`lora_batched` 是同步整批前向，无中间输出：`ttfb = tta = 总 wall`。正确性：`het_stream`/`het_batched` 对 `het_serial` max abs diff <1e-3；同质 LoRA 对 `lora_serial` 同前。

**预注册判据**（用 3-seed 均值）：
- **质量门槛（先决）**：het 模型 speak ≥.995、act ≥.980、think ≥.985、macro ≥.990（与同质 LoRA 同档才谈收益）；若未达，只报延迟并标“质量未同档”，不作收益结论。另报相对同质 R8/R6 的 acc 差。
- **H4a 首输出/TTFB 收益**：`ttfb(het 最优执行) ≤ 0.60 × ttfb(lora_batched R8)` 且 `≤ 0.70 × ttfb(lora_batched R6)`（B=1 与 B=128 均满足）→ “真实早输出/TTFB 收益”。（原因可以是深度异构+分段/流；不归功于异步本身。）
- **H4b 总延迟收益**：`tta(het 最优) ≤ 0.90 × tta(lora_batched R8)`（B=1/32/128 至少 2 个）→ “总延迟也更低”；若 >1.0× 则记“总延迟更慢/无收益”，即使 TTFB 更早也如实并列。
- **H4c 异步流本身是否有增益**：`het_stream` vs `het_serial`：总 wall 或 TTFB 比 ≤0.90 → “流并发有增益”；否则“流并发本身无显著增益（与 #4d 一致），收益来自深度异构/分段执行”。
- 允许“早输出但总更慢”同时成立；分别报告。

## 通用纪律

- 所有计时前先看 `nvidia-smi`，仅独占窗口；每个 GPU 任务总显存 ≤12GB；toy 训练最多 1 个进程，同时确认其余 agent 的显存。
- 输出：`fork_more_f1.json`、`fork_more_f2.json`、`fork_more_gateft10.json`、`fork_more_f3_*.json`、`fork_more_rank128_runs.json`、`fork_more_shared_runs.json`、`fork_more_f4.json` + 对应 `.log`；报告 `fork_more.md`；表格生成脚本 `fork_more_report.py`。
- 任何负结果/失败保留；test 只评一次；3 seeds 或明确标注。

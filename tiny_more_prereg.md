# tiny_more 预注册（GAP 3-12 / 3-13 / 3-14 的 tiny 剩余项）

> 写于 **2026-12-23 08:05（Asia/Shanghai）之前**，早于任何本轮 GPU 训练/评测运行。
> 负责人：tiny-runner。只新增 `tiny_more_*` 文件；不改 `arch_test` 已有脚本/报告/JSON。
> GPU 安全：单进程 tiny（d=128, 2 层）预计 ≤2GB；启动前查 `nvidia-smi`，used>10GB 等；任何时刻总 used≤12GB 由 lead 统一约束。本轮在共享 GPU 上运行（既有 Qwen ~6.4GB/80% util），**不占用独占计时窗口**；latency 用同进程内交替测量并标注共享负载。

## 0. 公共设置与判据口径

- 训练配方沿用原脚本：AdamW，bs=256，lr=1.5e-3 cosine→1e-4，warmup 100（乘法用 200，本轮只做变量追踪），wd=0.01，clip 1.0，2500 步，3 seeds = 0,1,2；数据 seed 固定（train 123 / test 999；n=120k / 3000）。**除被操纵的变量外不调参**。
- 指标：答案 exact（tracking 即最后一 token；mul 即末 4 位全对）、中间状态/链 token 准确率（latent 用每步 logit-lens 的 argmax 对 gold；token 用 greedy 生成链）、答案 NLL；FLOPs 为解析值（KV-cache 推理，公式在 `tiny_more_lib.py`），并注明是解析非实测；墙钟为同进程交替实测（CUDA event）。
- 3 seeds 全保留；均值±样本标准差（ddof=1）与 per-seed 均落 JSON。负结果/失败/NaN 保留，不删 run。
- 判据里“保持/追平”= 均值差 ≤2.0pp 且 per-seed 方向不反转超过 2pp；“失效”= 差距 >5pp 或绝对 acc <0.90（长链任务）；“部分”为中间地带。所有阈值写在跑之前。

## 1. 3-12 任务范围：更长链变量追踪（T=8，7 步赋值；加 train-in/out 记忆基线）

**选择**：现有 `gen_tracking` 改造成本最低 → 取 `m=7, n_ops=7`（prompt = 2 + 3*7 + 1 = 25 tokens，chain T=8 = `[v1..v7,answer]`；`max_len=48`）。变量追踪比 3×1 乘法更依赖逐步蒸馏（T=5 时 final-only 21%），长链更能检验 latent 是否仍追平、是否会随链长漂移。3×1 乘法的 train-in/out 部分记忆基线单列为可选补充（`tiny_more_mul.py`，时间允许）。

**条件**（3 seeds × 3 条件，同一数据/主干/预算；参数匹配）：
1. `token`：greedy 生成 8 tokens，链 100% 监督。
2. `latent_final`：只对最后答案（step 8）CE；前 7 步无监督。
3. `latent_distill`：前 7 步 gold 中间值 + 末步 gold 答案逐步 CE（权重 1.0）。

**评估**：test 3000（新程序）；**train-in** = 训练池前 3000 个程序（同一批被训练过的程序）上的同口径准确率。`train_test_gap = train_in_acc − test_acc`。

**预注册假设/判据**：
- **H12a（latent 优势是否仍成立）**：`latent_distill` 追平 `token` 且两者都高：若 token≥0.95 且 `latent_distill`≥0.95 且 `token − latent_distill` ≤2.0pp → **latent 在 T=8 仍追平（优势=无显著劣势，同样 100% 级）**；若 `latent_distill`<0.90 或差距>5pp → **长链下 latent 失效/退化**；否则“部分保持”。若 token 本身<0.90（任务过难/预算不足）→ 记为“不可判定（token 未学会）”，不归因于 latent。
- **H12b（final-only 随链长）**：预期 `latent_final` 仍远低于 distill（T=5 时 21.2% vs 100%）；若 final-only 仍 <50% 且比 T=5 不升 → “final-only 失败在更长链上持续/加剧”；若 ≥80% → final-only 在长链下反而可学（反转）。
- **H12c（记忆基线）**：若 `|train_test_gap|` ≤2pp（各条件）→ 准确率不能由“记住训练程序”解释；若某条件 train-in 明显高于 test（>5pp）→ 该条件部分依赖记忆，必须注明。120k 随机程序空间大，预期 gap≈0。
- **FLOPs 解析**：报告 T=8/Lp=25 下 tiny token vs latent（旧式反馈）比值，与 T=5 的 +5.2% 对比；Qwen2.5-0.5B 规模解析（Lp=25）同报。预期：tiny 下 latent 仍略贵（+3~4%），Qwen 规模 latent 仍显著省（链更长 → 跳过更多 lm_head）。

## 2. 3-13 噪声 / 自生成链蒸馏（变量追踪 T=5）

**任务**：原始变量追踪（m=7, n_ops=4, T=5, 120k/3000, 2500 步, 3 seeds）。**对照 = gold-CoT latent distill**（与 `latent_vs_cot.md` 同配方，本脚本内重跑，保证同代码路径）。

**条件**（每 condition 3 seeds；均为 latent 学生，同一主干/预算；最终步 CE 始终用该条件的 chain target）：
1. `gold`：全部 5 步 gold 目标。
2. `noise10`：gold CoT 的**中间步骤** v1..v4 各自独立以 p=0.10 被替换为**随机错误值**（{0..6} 中不等于 gold 的均匀随机）；**最终答案目标保持 gold**。蒸馏这些含错中间目标 + gold 最终答案。
3. `noise25`：同上 p=0.25。
4. `selfgen_full`：token CoT 教师（2500 步，同 seed 训练）在全部 120k 训练 prompt 上 greedy 生成 5-token 链，作为 latent 学生的**全部 5 步目标**（含其生成的最终答案）；学生不与 gold 接触（除评测）。
5. `selfgen_weak`：弱 token CoT 教师（同 seed 只训练 **300 步**，约 12 epochs）生成训练链，作为全部 5 步目标。*弱教师预算校准*：先跑 100/300/600 步 token 教师 pilot，若 300 步在 3000 个训练 prompt 上的链错误率落在 [10%,70%] 则固定 300；否则取 100 或 600 中错误率更接近 30–50% 的一个。实际步数记录进 JSON/报告。
（教师本身在训练 prompt 上的链准确率 / 答案准确率、在 test 上的准确率均记录；`selfgen_*` 同时记录“生成链被当目标”的质量。）

**诊断**：答案 acc、答案 NLL、每步 logit-lens 对 gold 的准确率（noise 条件下可看中间状态是否仍对 gold 正确/被噪声拉偏）、训练 loss。

**预注册假设/判据**：
- **H13a（中间步标签噪声）**：`noise10` 答案 acc 相对 gold 的下降 ≤2pp 且 ≥0.95 → 对 10% 中间步噪声鲁棒；`noise25` 下降 ≤5pp 且 ≥0.90 → 鲁棒。若任一下降>5pp 或 <0.90 → 敏感/退化。预期：由于最终答案仍是 gold，模型内部仍能算对，答案 acc 基本保持；但中间 logit-lens 对 gold 的准确率会随 p 下降（模型被要求输出噪声标签）——这属于“可读性对齐下降”而非“答案能力下降”，两者分开报告。
- **H13b（自生成链质量敏感性）**：`selfgen_full`（教师≈100% 正确）与 gold 差 ≤1pp → 自生成链可替代 gold 链；`selfgen_weak` 的答案 acc 相对 gold 下降 >5pp 或 <0.90 → 蒸馏来源质量敏感；并检查学生答案 acc 与教师链/答案错误率的关系（预期强相关，学生≈教师水平）。若弱教师错误率过低/过高导致不可判定，如实记录（校准规则见上）。
- **H13c（重尾/崩溃）**：记录是否出现 NaN、答案 acc 塌缩到 chance（≈14.3%）或低于 final-only；出现即保留为失败。

## 3. 3-14 v1 直读版（prompt 末隐状态直接读 v1，少一个反馈步）

**实现**（新类 `TinyLMDirect`，不改旧文件）：prompt 前向得 `h_0`；**直接用 `head(h_0)` 读出 v1（t=1）**；然后仅做 T−1 个反馈步：`x_i = proj(h_{i-1}) + pos(Lp+i-1) + step_emb[i-1]`（i=1..T−1），得到 `h_i` 读 v_{i+1}。参数量与旧版完全相同（`step_emb` 仍为 T 个，最后一个不用）；仍为纯 latent 回灌（x 不经词表/embedding）。训练：与旧版一致的逐步蒸馏 + 最终答案 CE。

**条件**（tracking T=5，3 seeds；同数据/预算/配方）：
1. `token`（对照）；
2. `latent_old`（旧版 T 个反馈步，gold 蒸馏）；
3. `latent_direct`（直读版 T−1 个反馈步，gold 蒸馏）。

**指标**：答案 acc、每步中间状态 acc、答案 NLL、训练墙钟、**解析 KV-cache FLOPs**（tiny 实际 + Qwen2.5-0.5B 规模 Lp=16/50）、**实测 FLOPs**（`torch.utils.flop_counter.FlopCounterMode` 统计当前实现实际执行的主要算子）、**实测推理墙钟**（CUDA event；B=1 / 32 / 128 与全 test 3000；模型间逐轮交替、取中位数；共享 GPU，注明负载）。墙钟同时测“训练墙钟”与“推理延迟”。

**预注册假设/判据**：
- **H14a（质量保持）**：`latent_direct` 答案 acc ≥0.95 且与 `latent_old` 差 ≤1pp；每步中间状态 acc ≥0.98 → 质量保持；若 <0.90 或比旧版低 >2pp → 直读版损失质量/优化不稳。
- **H14b（tiny 成本）**：解析 KV-cache FLOPs：`latent_direct` < `latent_old`（预计省约 (backbone+proj)−(T−1)*head ≈ 0.55M/步 ≈ 3%），但仍 ≥ token？公式上直读版在**任意规模**都恰好等于 token CoT 的解析 FLOPs：`Lp*BB + T*head + (T−1)*(BB+proj)` = token 的 `Lp*BB + head + (T−1)*(BB+proj+head)`。→ 预注册预测：**直读版在 Qwen 规模解析下与 token CoT 相同（saving 0%），不再保留旧版 54–77% 的省幅**；它相对旧版的收益是少一个串行反馈步（训练/延迟），而不是算力优势。若实测/其它口径与此不符，如实报告。
- **H14c（墙钟）**：训练墙钟与推理延迟：`latent_direct` < `latent_old`（预计 −12~−22%：少 1/T 反馈 pass；实现无 KV cache 时省整段前缀前向）；与 token 比：训练仍更慢（串行 BPTT），推理预计仍慢于 token 或接近（取决于 kernel 开销）。若共享 GPU 噪声大（MAD>15%）只报方向并标注。
- **H14d（实测 FLOPs 与解析的关系）**：实测 `FlopCounterMode` 反映当前无 KV-cache 参考实现（每步全前缀重算）：直读版少一整次前缀前向 → 实测 FLOPs 比旧版降约 1/T（~15–20%）；与解析 KV-cache 的 ~3% 不同，两者分列，不混用。

## 4. 可选（时间允许）

- `tiny_more_mul.py`：3×1 乘法 **train-in/out 部分记忆基线**（token / latent_final / latent_distill / latent_direct_distill，3 seeds；train-in=6200 训练组合内抽样/全部，test=1000 留出组合），回答“99.7–100% 是否只是记住了 6200 个组合”；并给 3×1 下直读版质量/延迟。若时间不足，在报告中标“未做”。
- 长度外推：若做，仅作为探索性（例如 T=8 训练→T=10 测试），不列入主判据；时间不足则写明未做。

## 5. 落盘清单

- `tiny_more_prereg.md`（本文件）、`tiny_more_lib.py`（共享模型/数据/训练/指标/FLOPs）
- `tiny_more_312.py` → `tiny_more_312.json` + `tiny_more_312.log`
- `tiny_more_313.py` → `tiny_more_313.json` + `tiny_more_313.log`
- `tiny_more_314.py` → `tiny_more_314.json` + `tiny_more_314.log`
- 可选 `tiny_more_mul.py` → `tiny_more_mul.json` + `.log`
- 汇总报告 `tiny_more.md`（不改总报告；由 lead 决定是否整合）。

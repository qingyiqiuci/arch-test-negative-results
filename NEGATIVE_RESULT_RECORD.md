# 负结果记录：Loop / 早退出 / 分叉出口 / 隐反馈 / JEPA 压缩 / RL 的受控验证

**日期**：2026-12-22（Round 23，收尾）  
**范围**：用户提出的架构构想（JEPA 压缩前端、MoE 宽度 + 循环深度、连续隐状态、分叉出口、精确旁路；预测预训练→符号数据→可读 CoT + 可验证 RL→隐反馈蒸馏→分叉/异步）下的 7 项验证 + 外评等 FLOPs 对照。  
**性质**：toy/受控 proxy 与 Qwen2.5-0.5B 小规模 pilot 的**负结果/边界记录**，不是用户完整架构的训练结果，也不是 AGI 证据。  
**仓库**：`E:/file/ai`（`arch_test/` 下的代码、原始 JSON、日志、中文报告已入库；`.pt` checkpoints 448MB 不入库，SHA256 记录在审计 JSON，脚本可复现）。  
**相关总文档**：`FINAL_VERDICT.md`（验收表）、`VALIDATION_PLAN.md`（逐轮日志）、`SEED_AUDIT.md`（seed 抽查）、`ANOMALY_67_AUDIT.md`（67/67/67 审计）。

---

## 0. 一句话总结

**在本次所有受控实验里，没有哪条路线实测做到“更便宜”（同质量下更低的端到端实际耗时）。**  
唯一实测到 **FLOPs 真降** 的是早退出（#5），但在这套 PyTorch 实现与 7.94M 规模下，active-only 的 wall-clock 反而比 full 慢 3–4×；放大模型 + active-v2 + `torch.compile` 后仍如此 → **止损线触发，停止早退出线**。  
其余路线：loop 在等 FLOPs 下没有准确率/速度优势，只省参数；分叉出口 LoRA 只省参数、不省 FLOPs；JEPA 的简化代理未超多训（不等于否定 JEPA）；Qwen 纯隐反馈在**当前训练方法下**未超过 17/30（不等于路线不可行）；RL 是标准 LoRA GRPO 的独立正结果，但不是新架构证据。  
**结论：目前不应声称“推理更便宜”；若继续，先提出并验证新的省算力机制（见 §6），而不是继续在旧路线上加实验。**

---

## 0.1 Round 24 更新（2026-12-22 晚；冲突处以本节为准）

> 用户要求“把没做的都做完”后按 `GAP_AUDIT.md` 补测；完整报告见 `fork_async.md`、`loop_vs_depth_more.md`、`loop_more.md`、`jepa_v2.md`、`qwen_rl_c.md`、`qwen_latent_v2.md`、`early_exit_more.md`；台账 `GAP_CLOSURE_PLAN.md`。以下修正/补充 §0–§1 的历史结论。

1. **#4d 异步 vs 向量化**：CUDA-stream 异步/并行分支**无收益**（总延迟 0.96–1.12× 串行、TFO 0.96–1.14×；预注册阈值未达）。但**同步 batch-3 向量化 LoRA 分支** `lora_batched` 相对串行 LoRA 0.46–0.50×（B≤128；B512 0.84–0.86×），相对当前串行 full 基线 **0.77–0.905×（B=1/32/128，快 10–23%）**，**B=512 反转（慢 1.39–1.40×）**；质量同档（LoRA R6 macro .9995/R8 .9983；full R6 .9916/R8 .9967），logit 差 ≤1.2×10⁻⁵。→ **“LoRA 只省参数、不省时间”须改为**：本实现/toy/单卡/小中 batch 存在真实 wall-clock 改善；不是 FLOPs 更少、不是异步 stream 的功劳；full 未做 grouped 优化、大 batch 下 full 更快；不能外推真实 LLM。§6 的“先证明新机制”仍适用于真实规模。
2. **#4c 行动**：温度缩放降低 act ECE（full .0070→.0041；LoRA .0010→.0003）；5:1 代价下 full 的 Bayes 阈值/校准阈值/学习门控期望代价 .0657/.0637/.0794；端到端 gate 微调 .0772 vs .0616 → **未证明训练出的保守行动优于阈值**。真实动作/非对称代价未测；仍为操作化 proxy。
3. **#6c 压缩/JEPA**：perceiver2 2-hop c6 **1.0000**、c9 **.9994±.0010**（原 perceiver c9 .477、learned c9 .8803）→ 原 perceiver 失败主要是架构/优化问题。JEPA-v2 在 c6 ceiling 无最终增量（jepa_ft .9989≈sup_matched .9973/sup_long 1.000；frozen .823）；同总 FLOPs 无净收益，仅早期微调 +5pp 弱正信号。**端到端 FLOPs 真降**（learned c6 0.233× none；perceiver2 c6 0.417×，前端占 50.9%），但 tiny eager **wall-clock 未普遍加速**（learned c6 B1 0.952×、B32/128 1.02–1.04×；perceiver2 慢 1.5–1.8×）。3-hop：none/learned c6 1.000；perceiver2 c6 **.9203±.0824**（−8pp，仍在升）。§1.5 的“未实测前端成本”已补。
4. **#8**：compile 对所有 variant 加速 1.44–2.30× 但 loop 无一致优势（±4%）。**推理峰值显存**（隔离单模型 B128）：D6 deep 32.13→loop_mid 29.34/loop_all 26.70（−8.7%/−16.9%）；D8 34.77→29.34/26.70（−15.6%/−23.2%）→ 局部正结果（只省参数/显存，不省时间）。**variable-depth 旧不收敛是 bug**（K 未输入 + batch K/标签错配）；修复后 3 seeds：deep .9957、loop_mid .9633、loop_all .8582；step600 deep .709 vs loop .429/.400 → 等 FLOPs 下 deep 更快/更高。D=10/p=8 1-seed pilot deep/loop_mid 均 1.000、非饱和，loop_mid 与 deep 曲线重合（1 seed 不定论；loop_all OOM 中止）。
5. **#1c/#2**：fixed-K=3/6/9 峰值在 K=3/6/9（.633/.590/.892，均 3/3 seeds）→ phase-lock 随训练 K 移动（K-embedding OOD 边界）；learned step-embedding 短 K 反降（Δmean K1–3 −.0439，负结果）；路由：freeze2_only .9989 vs forced .9477（3/3 seeds 正），random_from2 .9177 / random_all .6966 / 静态专家对 .49–.57 → 路由内容 + 学习式重路由都重要。
6. **#7c T2/T3**：T2 全 520 batched：base 421/520=80.96% → RL g0/g1/g2 **436/437/446=84.55% 均值（+3.59pp）**，3/3 正、Holm 显著；120 顺序主结果仍 85→91/94/95（batched 120 为 85/91/93/94，g1/g2 各 1 题 bf16 批处理差异 idx226/idx37，按旧顺序为准）；120 pass@8 .792→.858/.875/.883。T9 符号代理：strict CoT support 不升（73.08→72.7–72.9%），first-eq +2.9–5.0pp → **无证据表明过程更忠实**；无泄漏/格式刷分。**T3 压缩版**（mine300 仅 mixed=8；20 步；KL .05/clip .2；3 seeds；仅 30/120）：30 26/26/25、120 **93/91/89（mean 91.0，+5.0pp）**、pass@8 .883/.875/.850（mean .8694）；相对 #7b/T2 无进一步增益（120 mean 91 vs 92.67/93.33），预注册严格判据仅 1/3 raw p<.05 → 弱/未确认；KL≈0、clip 命中率均值 .13%（mean .0009）、reward 第 3–5 步饱和、mixed 组 70–75% 步为 0。迁移/全520 T3 未做。
7. **#3d 纯 latent**：P 集成 16/30、EMA β=.25 seed0 12/30（提前停）、P_rev 10/10/11（mean 10.33）→ 均未过 17 门槛、未跑 T120；仍停在旧 P 17/30（s0）/15.33（3-seed）/120 题 67/120。不能写“不可行”。
8. **#5e**：reduce-overhead 在本机编译失败（`OverflowError`，未生成 graph）；手写 CUDA graph 仅 full 可用（.0455 vs compiled_full .0414ms，B128）；active 最优 .142–.159ms，best speedup **0.26–0.29×**，无收益；E4 val 校准/ECE 完成（τ*=.4/.1/.1，pooled .3；ECE raw .004–.006 → val-T ≤.001，但 avgL 1.00–1.46、无时间收益）；E2 31.6M full_acc .7282 未收敛（不作转正结论）；E3 Triton kernel 因 shared-memory `OutOfResources` 失败（未验证）。止损结论维持；仍需可行 fused/sparse kernel。

**仍未做/边界**：T3 迁移 SVAMP/multiarith、T3 全 520、对抗 probe、KL/clip 消融未做；T120 纯 latent 按预注册未跑；EMA 仅 1/6 配置；E2 bench/E3 重试未做；完整 fused/sparse 图未实现；真实 LLM/多模态/AGI、Qwen 全参/真规模 loop、更强新训练法、full grouped 优化仍是范围外。OOM 事件：并发过多曾将显存顶到 15.7GB，已停掉非关键任务并改为串行；本文件所有新结果均来自已落盘 JSON/log。

---

## 0.2 Round 25 更新（2026-12-23；冲突处以本节为准）

> 用户要求“没有下一步之前不要停”后的第二轮收口（06:30 起）；总报告 [`ROUND25_REPORT.md`](ROUND25_REPORT.md)；独立核验 `round25_verify.py/json` **73/73 PASS**。以下**推翻/修正** §0、§0.1 与历史各节中的若干表述；未列出的历史负结果仍成立。

1. **修正 R24 的“batch-3 LoRA 快 10–23%”**：给 full 同样的 batch-3 grouped/batched + `torch.compile` 后，**best full 在 B=1/32/128/512 全部快于 best LoRA（1.25–1.72×）**；同层级 full_batched 快 1.23–1.37×、full_batched_compiled 快 1.25–1.70×；R6/R8 均同向；正确性 max diff ≤1.8e-5。`full_compiled` vs `lora_batched_compiled` 在 B≤128 时 LoRA 仍快 1.11–1.30×、B512 full 快 1.50×（必须写层级）。→ **“LoRA 是更快路线”不成立；那是 full 串行基线未优化；LoRA 只省参数（R6 1.77M vs 2.92M；R8 2.18M vs 3.71M）**。F4 异构深度：TTFB 0.35–0.48× 但总 wall ≈ LoRA-batched R8、比 R6 慢 ~1.2×、质量 .9938<.9995；F2 五类 action 纯 expected-cost 坍缩为永远弃权，CE 锚定后仍差于阈值（full +15.8~36.5%、lora 差 10–20×）→ 负；F3 消融：r8/r32/adapter 同档、**per-branch LN 负**（R6 .9842 vs .9995）、R4 欠拟合；F3 全 33/33 + 旧配方 6/6：rank128 3 seeds R6 .9831/R8 .9892（未追平 full）、shared 3 seeds R6 .9683/R8 .9630（显著低）；gateft10 full .1500±.1401 差于阈值 .0902、lora .0022 > .0013 → 负。详见 `fork_more.md`。
2. **修正“早退出止损=不可行”的叙事边界**：token-level active 仍慢 3–6×（真 CUDA graph 跑通、full=最快 full；active 无收益；best active/best full B64 .257×、B128 .272×），Triton 融合成功但 B128 +15.5% 慢，31.6M 4800 步仍未收敛（.679），**这些负结果全部保留**。但 **sequence-level early exit（整序列在早层输出、后续整层跳过）是新的受控正结果**：7.94M/T64/10L/3 seeds，loss **+0.123pp**、avgL **1.33**、FLOPs **−80~−90%**、wall-clock vs best compiled full **B1 1.63×/B32 1.84×/B128 3.60×**（3/3 seeds）；机制是“等最慢 token 到同一层再整批算”（不是 token-level active）。**限制**：layer0→layer1 悬崖（s1/s2 全层0退出）；harder 4 项 12000 步仍未收敛（.797/.728，layer0≈full）；**新造 `hard3_50`（3 项/49.1%）3/3 收敛且 3/3 有 layer0 梯度**；seq loss **+.495/+.419/+.577pp**（**2/3 ≤.5；mean +.497pp 边界**；s2 失败）、avgL 6.27/2.02/2.53、FLOPs .646/.201/.259 → **质量在收敛更难任务上部分成立/边界（2/3 seeds），收益远小于原任务、强依赖 seed、高 hard 分层/rest75/OOD 不全过、token 1/3 过**；**独占墙钟：仅 s1（avgL 2.02）逐 B 全快 1.183/1.150/1.863×；s0（avgL 6.27）全慢 0.517/0.294/0.669×；s2 混合；mean B1 .915×/B32 .701×/B128 1.287×，all>1=False → wall 外推不成立为 3-seed 性质**；不宣称稳健/LLM 外推。详见 `early_exit_seqlvl*.md`、`early_exit_more.md §5`。
3. **#7 RL 的基线纠错与新正结果**：500 步 full SFT s0 **过训/seed 不利**（s0 421/520=80.96%；同配方 100 步短训 3 seeds **477/487/416，mean 88.46%，sd 7.39pp**，s2 仅 80%）。T2/T3 RL 在 500 步 base 上的 +3.65/+2.82pp 是**相对过训 s0**；T3 未超 T2（−0.83pp），均低于短训均值 88.46%。**增益几乎全在 gold 含 `/` 的 165 道分数题**（T2 +11.31pp、T3 +9.70pp；non-fraction flat/略降）→ 在 500 步 base 上是精确分数答案形式，不是过程忠实。**但 RL on WEAK100 3 seeds**：base 477/487/416 → RL **495/493/478（mean 488.67/520=93.97%）**；Δ **+3.46/+1.15/+11.92pp（mean +5.51pp，3/3 改善）**；sd **7.39→1.79pp**；s0 p=.000121、s2 p=3.26e-11、s1 p=.070（Holm3 s0/s2 显著）；**fraction 3 seeds 全 164/165（99.4%）**、non-fraction +7/+2/−10（mean flat）→ **RL 把 s2 从 80% 拉到 91.9%、全 seed 修好分数/除法瓶颈并降方差；但仍是分数答案形式为主、strict 74–82%/first-eq 94–96%（过程仍不忠实）；s1 出现格式退化（56/520 无 `####`；55 条 5-token `a/b = a/b` 全对；base 已对 54；`####` 99.42→89.23%，净 +6 中 7 新/1 丢）→ s1 增益小且伴随格式/可读性退化，不能全盘称稳**。A2 迁移无显著正向（SVAMP T3 mean +0.93pp 3/3 正但 p>.05；MA T3 −1.11pp，标签“退化”不显著）；A4 对抗 hint 17→19、fake 12→14–16，但假答案复制率仍 30–43%（T2 略升/T3 略降）→ 脆弱性未解；A5 full mining/T3b 与 A6 收尾见 `qwen_rl_c.md`/`ROUND25_REPORT.md`。**不再写“RL 只对 500 步 base 有效”或“RL 提升过程忠实”。**
4. **#3 纯 latent**：B2 SS-ft T30 18/17/16（mean 17.0；严格 >17 未过）；T120 exploratory **73/73/69=70.33/120**（旧 P 67；token 85；并集 76⊃73、逐 seed≥旧 P、无退化；未 ≥77/85）→ **临界/exploratory 正信号，不称确认超越**；SS-scratch 15.67、B1 full-chain P+LoRA 3 seeds final [17,16,15] mean 16.0（best 16.33）、未 >17；short BPTT [17,17,13]=15.667（负/中性）；ensemble T120 69/120、P_rev 10.33 均负/未过；B3 DAgger 3 seeds 负（s0 17→17→16、s1 16→16→15、s2 13→14→15；final mean 15.33=旧 P，best 16.0；MSE/cos 改善但 T30 不升）；**B5 成本（quiet，B=1/30 行）**：token 25/30、1027.68 MFLOP/decode、37.15ms/step；P_obs 17/30、**1029.53 MFLOP/decode（+0.18%，不省）**、36.53ms/step；P_nolm 757.26 MFLOP/decode（−26.45%，差额=lm_head 272.269M）、总 wall 仅 −0.36%、不能单独出答案；P_obs 总 wall −6.06% 仅因 663 vs 694 步 → **纯 latent 不省算力/不显著省时**；B1 s1/s2 见最终报告。仍不写“不可行”。`qwen_latent_v3.md`。
5. **#6 JEPA/压缩**：perceiver3 c6/c9 均 1.000（300 步即 1.0、+21% 参数；只更快不更强）；c6 上 values4/pred1/pre1500 最终无正贡献（|diff|≤.02），但 pred1 早期 +5.87pp/−11.3% FLOPs、pre1500 +1.65pp/−31.6% FLOPs（仍无净效率）；**JEPA c9 无效**（jepa_ft .9938、frozen .5812 fail）；**3-hop 原 perceiver .5278、perceiver2 .9203、4800 延长 .9139（−0.64pp，未追平；只有 learned c6 1.0）**；旧 700–1700MB 训练峰值为 eval 图未 `no_grad` 污染（纯训练 50–105MB）；FLOPs break-even K*≈1.7 但无 acc 优势 → 摊销不成立。`jepa_v3.md`。
6. **#8/#1 原模型与 replica**：原日志 3 seeds 最终最佳 **R4**（非 2–3）；R6 短训凹陷是 seed0 离群；9000 步 R6≈R4。**低显存等效 replica（seed0，R1–R8,R10；R9 未跑）**：final 1.55656/1.52744/1.51629/1.51276/**1.51129**/1.51455/1.51367/1.51169/**1.51092** → **R4–R10 平台（极差 .0036），无 2–3 峰、无 R>3 退化**；原 R6 s0 1.5801 未复现（1.51455）；readout 最好轮=R、固定 r=2 大 R 更差；hidden lag 平滑、period2/3 excess 全负（无周期）。lowmem-ga2（micro16×accum2，dropout=0，等效）R1 Δ4e-5、R2–R8 Δ≤.004（除原 R6 离群）；仅 seed0/仅 20 val batches；不覆盖若另有 MoE/step-emb 模型。**“2–3 轮最好/R>3 退化/隐状态周期”在原模型日志与 replica 均未获支持**；原权重仍缺失、replica≠原权重。`legacy_loop_replica.md`、`legacy_loop_audit.md`。**但 D2 p12/D8 6000 步 3 seeds 出现 loop 正结果：deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000±0（同 FLOPs 139.30M；params 2.65M/999k/338k；loop_all 1.0 仅 12.7% 参数）→ 该难任务/固定预算下 loop 明显优于 deep；post-hoc deep 12000 3 seeds=.9967±.0041（~2× 步数追平）→ 是训练步数/参数效率而非最终上限；任务特定，不外推。**
7. **#8 其余/#2**：D10/p8 3 seeds 全 1.000（非饱和 deep 领先；loop 只省参数/小幅显存）；D3 adaptive halt：anytime conf/head 保质量但 wall≈always_K（.995/1.009×）、仅 stab 均值 .875× 且逐 seed 只 s0 全过；standard 不能早停 → “省圈≠省时”；**D5 18/18**：E=4 top1 gap +.0525 ≈ top2 +.0523（top-k 不改变冻结损失；top-1 路由变化更大/更均衡）、E=2 +.0121、E=8 +.0791、aux0 +.0436、aux10 +.0491；**TopKMoE 算全部 E 专家 → top-2 不省 FLOPs**（base=top1 54.19M；e2 34.49M；e8 93.58M）；2-03 结构 mediation：100% gap 在路由变化样本、但 churn 与 gain 仅弱相关（非随机化因果）；D4（K>10/OOD）、D2 进行中。`loop_more2.md`。
8. **tiny 3-12/3-13/3-14**：长链 T=8 3 seeds token **.9213±.1360**（1.000/0.9997/0.7643；s2 2500 步欠拟合、重跑一致）、latent_distill **.9987±.0015**、latent_final .1404≈chance（train−test≤.72pp）→ 固定步数下 distill 可追平/更稳（s2 反超 token），final-only 失败；**不是算力效率结论**（latent 训练 140–379s vs token 21–38s）；Qwen 规模解析 token 3.144G vs latent 1.269G（−59.6%）。3-13（3 seeds）：i.i.d. 噪声 10%/25%/`noise25_chain` 答案 100%/100%/**98.52±2.53%**、state 100%/99.20%/**99.26%** → 基本去噪（NLL 升、argmax 几乎不掉）；**弱/中/强教师（24.5%/36.3%/99.97%）→ 学生 24.4%/36.8%/99.97%，9 对 corr .9997、slope 1.0009** → 学生几乎精确复制教师质量；敏感源是系统性错误链，不是随机噪声。3-14：latent_direct .9999≈old .9996；**安静复测 B1 token 3.564/old 4.012/direct 3.331ms（direct/old .830；B128 .836；full3000 .785）；trainbench direct/old .872（6/6 轮省 12.8%）**；共享 .905 仅对照；FLOPs direct/old .810、direct/token .996；**Qwen 规模 direct=token（0% 省；old 省 35–54%）** → 训练/延迟优化，不是 Qwen 规模算力优势。`tiny_more.md`。

**R25 最终边界/未做**：真实 LLM/多模态/AGI、Qwen 全参/真规模 loop/早退、独立复现；**A6 KL/clip 消融未完成**（三次被显存停、无 eval）；**WEAK50 RL / WEAK100 150/200 多 seed 未做**（仅 seed0 曲线；WEAK25 RL 1 seed）；**replica R9 未跑**（9/10 R）；**tiny mul 未做**；**D2 deep 更长步是否追平未测**（post-hoc 另报/未做）；#6 生成下游/6-04 更真 JEPA 目标、2-03 随机化因果、#5 新 kernel/更大模型 wall、#3 更强新训练法、D6 compile 等为新研究/范围外。**已完成**：hard3_50 wall（仅 s1 转正、s0 全慢、s2 混合）、B5、B1 s1/s2/short BPTT、DAgger 3 seeds、6-02 adaptive triage、D4 18/18、D2 6000 3×3、D5 18/18、D10、F3 全量+gateft10+rank128+shared、tiny 3-12/13/14、WEAK100 3-seed RL/WEAK25 1-seed/曲线。详见 `ROUND25_REPORT.md` §8 与 `ROUND25_GAP_CLOSURE.md`。

---

## 1. 路线逐项（数字、判定、边界）

### 1.1 早退出（#5 / #5b / #5c / #5d）——FLOPs 降了，时间没降

| 设置 | full 质量 | 早退出质量（proj@.5） | FLOPs/seq | Wall-clock | 判定 |
|---|---:|---:|---|---|---|
| 原模型 T=20, L=6, d=96 (#5b/#5c) | 97.61%（hard 94.75） | 96.6%（hard 92.5），avg 3.05/6 层 | 17.9 → 12.1/11.0 M（**−32~−39%**） | B=1 2.6→9.0–12.5 ms（**慢 3.4–4.8×**）；batched B128 full .015 vs active .06 ms/seq（**慢 3–5×**） | FLOPs 省；时间不省（2 seeds 计时） |
| **#5d scaled** T=64, L=10, d=256, d_ff=1024, 7.94M params, 3 seeds | **1.000** | **.9996/.9998/1.000**（eval 平均 1.46/1.00/1.00 层 of 10；88.9% tokens 早于最后一层退出） | 1031.87 → 375.5/339.1 M（**−64~−67%**） | B1 3.034→**10.903**（.28×）、B32 .119→.434（.27×）、B64 .075→.234（.32×）、B128 .053→.169（.32×）；**best optimized speedup 0.26–0.34×（慢 3–4×）** | **FLOPs 省；时间不省；止损线触发** |

**#5d kernel 优化**：active-v2（维护 active/exited 列表、预分配 K/V、去掉 `.any()` sync、exit head 只算 active）≈无提升；安装 `triton-windows 3.9.0.post30` + 设 `TRITON_CACHE_DIR` 后 `torch.compile` 可用：compiled_full B128 **.042–.043**（比 eager .050–.053 快），但 compiled_active **.156–.162** ≈ eager active、无加速。boost 来自 full 的 dense/fused 路径；active-only 的 nonzero/gather/scatter/einsum/10 层 Python 调度/同步开销 > 省下的 65% 计算。

**止损线（跑前写定）**：在更大模型上，用优化 active-only + compile，若最优早退出延迟仍不低于 full（speedup ≤1.0）且质量在 full ±0.5pp 内 → 停止该线。实际质量 −0.00~−0.04pp、speedup 0.26–0.34× → **触发，停止投入**。

**必须同时说明的边界（措辞收窄）**：
- 结论**仅限“这套 PyTorch 实现 + 7.94M/T=64 规模下没有省时间”**。
- full 准确率 1.000；s1/s2 的 evaluated 位置全部第一层退出、s0 平均 1.46 层；**任务太简单、模型太小**。**不能外推到真实 LLM**。
- 止损是**合理停止投入**，**不等于早退出在真实 LLM + 专用 fused/sparse kernel 下不可行**（本实验未写 Triton/CUDA 专用 kernel、未做 CUDA graph）。

**三问**：调阈值/层数/KV 规则/模型大小/active 实现/compile；FLOPs 真降但端到端时间不降；下游质量在 0.5pp 内（easy 100%、hard ≥.9994；仅合成 pattern 任务）。

---

### 1.2 Loop vs 普通更深模型（#8，外评优先）+ 周期性/路由（#1/#1b/#2）

**#8 等 FLOPs 对照**：随机 8 状态置换表 pointer-chasing；每 token 相同 block 应用数，FlopCounterMode 验证 FLOPs 完全相同（D6 71.89 MFLOPs/seq；D8 95.85 MFLOPs/seq）；3 seeds；RTX 5080；interleaved 计时。

| 深度/任务 | 结构 | 参数 | 最终 acc | 非饱和区 / 收敛 | 推理 ms/seq | 峰值显存 |
|---|---|---:|---:|---|---:|---:|
| D6, cycle(4,3,1), 2000 步 | deep 6 独立 block | 1.988M | 1.000 | step600 **.952±.048** vs loop_mid .825 / loop_all .862；达 ≥95% 步数 667/800/867 | **.03209** | 279.4MB |
| | loop_mid (pre+mid×4+post) | 0.997M（50.1%） | 1.000 | 同上 | .03492（+8.8%） | 282.0MB |
| | loop_all (1 block×6) | 0.336M（16.9%） | 1.000 | 同上 | .03626（+13.0%） | 271.4MB |
| D8, cycle(5,3), 1500 步 | deep 8 独立 block | 2.649M | 1.000 | step300 **.717±.037** vs loop_mid .593 / loop_all .483；loop_mid 450 步追平（.978 vs .974） | **.04245** | 342.9MB |
| | loop_mid (pre+mid×6+post) | 0.997M（37.6%） | 1.000 | 同上 | .04703（+10.8%） | 316.4MB（−7.7%） |
| | loop_all (1 block×8) | 0.336M（12.7%） | 1.000 | 同上 | .04745（+11.8%） | 308.3MB（−10.1%） |

- **等 FLOPs 下 loop 无准确率/速度优势**：最终都饱和（1.000）；非饱和区 deep 早期更快（D8 loop_mid 到 450 步追平）；loop**只省静态参数**（D8 峰值显存也仅 −8~−10%，D6 不省）；推理 wall-clock 慢 **9–13%**；训练时间 +0.5~4%。
- **天花板**：D6 最终全 1.000 说明任务太容易；不能据此说 loop 与 deep 能力等价；变量深度 K=3..10 与 p=12/D=8 未收敛，不作结论。
- **#1/#1b**：原 #1 无周期（K1→4 .189→.664→.963→.9994，K5–10 1.0）；#1b 无代数混淆 pointer-chasing 上 **fixed-K=6 3/3 seeds 峰值在 K=6（.590）**，**random-K 无振荡、K≥6 饱和、K1–3 欠拟合**（`.343 .586 .790 .918 .993 1.000 1.000 .996 .961 .998`）→ 原模型“2–3 轮最好”的周期性在 toy 未复现；phase-lock 是训练分布效应。
- **#2**：top-2 MoE 路由 natural K≥4 ≈.999–1.0；强制 K≥2 沿用 loop-1 专家后 K≥4 .947→.942（−4.8~−5.8pp）；循环级 overlap vs Δacc Pearson −.913/−.934/−.917；样本级 churn vs gain≈0；top-2 更贵、不省算力。
- **三问**：调循环数/共享方式/路由；不省实际算力；下游信息在 toy 可保住但参数/显存收益有限。

---

### 1.3 分叉出口（#4/#4b）——LoRA 质量达标，但不省 FLOPs

- 主扫描：adapter r16 think .883–.933 vs full .981–.995（gap −6~−10pp）；rank64 无改善；rank128（2 seeds）think .957/.964；shared .894–.911。
- **#4b LoRA-on-qkv/o/fc1/fc2 r16**：R6 think **.9961**、macro **.9982**、params 1.771M（60.8% full）vs full .9853/.9864/2.916M；R8 .9917/.9959、params 2.183M（58.9%）vs full .9870/.9901/3.709M → **质量追平/略超**；bottleneck r16 仍差 2.6/3.6pp think。
- **行动保守**：speak 覆盖~100%/err 0；act 在 target 0.5/1/2% 下 adapter R6 覆盖 90.3/94.2/97.6%（err .64/1.09/1.87%）；full R6 89.9/94.7/97.4%；LoRA R6 act err .14% → 覆盖 100%。仅 val 校准的 post-hoc 门控，act 是 4-hop 粗分类非真实动作。
- **不省 FLOPs**：LoRA 估算反高 15–16%；未实测 wall-clock；只省参数（约 40%）。→ **质量/参数正结果，不是“更便宜推理”证据**。

---

### 1.4 隐状态回灌 vs token CoT（#3 / #3b / #3c）——tiny 可行，Qwen 当前方法未超 17/30

**tiny（3 seeds）**：
- 变量追踪：token 100%；latent final-only 21.17±1.35%；latent+蒸馏 **99.96±.05%**（state 100%）。
- 3位×1位长乘：token 100%；latent final-only **99.73±.06%**（state only 17.5%，非人类进位链）；latent+蒸馏 **99.97±.06%**（state 99.99%）；tiny FLOPs latent +7.0%；Qwen 规模解析省 76.7%@Lp5 / 53.8%@Lp50（解析估计，不是端到端 wall-clock）。
- → tiny 上**蒸馏是关键**；不能直接迁移 Qwen。

**Qwen2.5-0.5B + MAWPS LoRA（30 test 为主）**：
- raw 隐反馈 0/30；token/soft **25/30**；
- 一步投影 P（h→next token embed，teacher-forced MSE）：**17/30**；3-seed 补测（30 test）：**17/16/13（mean 15.33；val cos .9888/.9925/.9911）**；120 test 3 seeds 总数巧合均为 **67/120 = 55.83%**（token 85/120 = 70.83%）；67/67/67 经 **`ANOMALY_67_AUDIT.md`** 核对：三 P 权重 SHA256 不同、6/6 参数 key 不同（max diff .238–.263）、120 题两两生成 58–61/120 不同、对错 8 题不同、正确集合 pairwise 交集 63/三重 61 → **真实总数巧合，不是同一 checkpoint/缓存**；67<68（17/30 等比例）。
- DAgger P：17→17→16；短段 BPTT ≤17（有 8/16/17）；P+LoRA 短段 17→16→14；full-chain BPTT（prompt 起 24 步、CE 穿 Qwen、P-only、60 步）17→**15/30**。
- **hybrid（推理时混合 P(h) 与 argmax token embedding）**：30 题 token 25、soft 25、proj 17、blend α=.25/.5/.75 = 23/24/24、resid β=.25=24；120 题 token 85、proj 67、blend .25 82、blend .5 83、resid .25=85。**对照**：wrong-token α=.25=10/α=.5=0；zeroP α=.25=0/α=.5=20/**α=.75=25**；noiseP α=.25=0/α=.5=4；noise_only 0 → 低锚点区 P 不可替代，但单靠 token 嵌入也能到 25，**不能称“P 保留大部分信息”**；hybrid 仍需 token 解码、**不省算力**，已按外评收掉。
- **边界措辞**：**“当前训练方法（teacher-forced MSE / DAgger / 短段与 full-chain BPTT）下，Qwen 纯 latent 未超过 17/30”** —— **不能写成“纯隐反馈不可行”**；可能需改接口（可学习门控/双流/更强 latent）、用 hybrid 目标训练 P、更大 LoRA/全参或 RL 等新训练方法。
- **三问**：当前只证明 tiny 蒸馏可行；Qwen 端没有省算力证据（hybrid 仍出 token）；纯 latent 下游信息不足（17/30 vs 25/30）。

---

### 1.5 压缩比曲线 / JEPA 式预训练（#6/#6b）

- 合成 2-hop 查表（18 tokens→`v[v[q]]`）：avgpool 拐点 2×（c2 1.000→c3 .561）；**learned block c6 (18→3 tokens) .9993±.0006、c9 .6046** → 拐点 6×–9×；perceiver c6 .466（1800 步）。
- **#6b**：perceiver c6 1800→3600 步 **.487→.861±.194**（欠训练是主因之一；seeds .638/.996/.949）；c9 .407→.477（仍低于 learned .605）。**JEPA 式 masked latent prediction**：随机嵌入 target c6 .445/c9 .399（frozen .357/.354）→ 负；**EMA target** c6 **.619±.098**（> sup_short .487，但 **< sup_long .861**）、c9 .407（=short）；frozen .381/.373 差。
- **边界**：这只说明该**简化 JEPA 代理**未超“同算力多训有监督”，**不能否定 JEPA 想法**；learned block 6× 仍是压缩比最佳；**未实测前端 FLOPs/wall-clock**，仅主干 token 19→4@c6 的解析/结构变化。
- **三问**：调压缩器/训练步数/预测目标；未证明端到端省算力；c6 长训/EMA 保住更多 2-hop 信息但不如 learned；c9 不足。

---

### 1.6 小规模 RL（#7/#7b）——独立正结果，但不是新架构证据

- 首轮：SFT greedy 25/30；global baseline RL 仍 25/30（未超）；发现 HF `generate` 在该 LoRA 模型上 greedy 16/30 的 bug，改用自定义 cached loop=25/30。
- **#7b**：混合方差 prompt 挖掘（train 最长 80 行采 G4；保留 0<correct<4：5/8/6 个 mixed prompts）+ **组相对 GRPO**（20 步，bs4×G6，lr1e-5，length_norm；exact-match reward；无 KL/PPO clip/value model）：
  - 30 test：SFT 25/30 → **3/3 seeds 26/30**；pass@8 均值 .889→**.944**；pass@1 .725→.810。
  - **120 test 子集（配对）**：SFT 85/120（70.83%）→ **91/94/95（+5.0/+7.5/+8.3pp；3-seed 均值 +6.94pp；McNemar p=.03125/.00391/.00635）**；base-only 0/0/1 vs RL-only 6/9/11。
  - 无泄漏：train 1074 与 test30/test120 question 交集均 0；RL 训练池仅来自 train；30/30 与 120/120 输出含 `####`，无格式刷分；剩余错误仍以除法为主。
- **边界**：**标准 LoRA GRPO + prompt mining，不是新架构证据**；小池 5–8 prompts、20 步 reward 数步饱和、单 base/单数据集、120 子集非全 520、未测过程忠实度；可作独立 RL 正结果保留。

---

## 2. Seed / 证据完整性（自查修正）

详见 `SEED_AUDIT.md`：

- **7 项主实验多数 3 seeds**；但**不能再说“每项都 ≥3 seeds”**：
  - #1/#1b/#2/#4 主/#4b/#6/#6b/#8：3 seeds；
  - #5 首轮 3 seeds；#5b/#5c **2 seeds**；#5d 3 seeds；
  - #4 rank64/128 2 seeds、shared 1 seed（探索）；
  - #7 首轮 1 seed；**#7b 3 seeds**；
  - #3 tiny 3 seeds；**Qwen #3 的 P/DAgger/BPTT/hybrid 原为 seed0 单 checkpoint**；补 **纯 P 3 seeds**（30 题 17/16/13；120 题 67/67/67，已审计）。
- 30 题上 23/24/25 的 hybrid 差异无统计意义；120 题也是同一 P 的更大 test，不是多种子。
- **RL 泄漏核查**：train∩test30=0、train∩test120=0；test 只用于评估。
- **67/67/67 审计**：权重哈希不同、逐题预测不同、正确集合不同、seed0 与更早 proj 运行 120/120 一致 → 真实巧合；引用 55.83% 时必须同时说明正确集合不同、67<68、远低于 token 85/120。详见 `ANOMALY_67_AUDIT.md`。
- **toy 标签**：所有 toy 结论按“机制可行（toy）”标注，不写真实架构通过；不做 AGI 宣称。

---

## 3. 外评修正（已采纳）

- **#3b 归因**：不再称“P 保留大部分信息”；zeroP α=.75 单独 25/30、wrong-token 崩；低锚点区 P 必要，但 hybrid 不是纯 latent、不省算力。
- **#8 天花板**：D6 最终全 1.000 只说明任务太容易；如实保留非饱和区结果，不再用“准确率相同”暗示等价。
- **hybrid 收掉**；#3c 若做，判据=**纯 latent 在更大测试集 >17/30**（不是 hybrid）。
- **#5d 止损**：先写止损线、触发就停；结论限本 PyTorch 实现 + 7.94M 规模，不外推真实 LLM。
- **措辞收窄**：纯 latent 写“当前训练方法下没超过 17/30”，不写“不可行”；早退出写“本实现/本规模没省时间”，不写“早退出不可行”。

---

## 4. 哪些是“正结果”（避免全盘否定）

- **tiny 2 任务的 latent+蒸馏**：99.96–99.97% 追平 token；**蒸馏是关键**（final-only 很低）。
- **LoRA 分支适配层**：约 60% 参数下质量追平/略超 full；行动选择性门控条件成立（val 校准）。
- **learned 压缩前端**：6× 压缩比仍 .9993（2-hop 合成任务）。
- **RL（#7b）**：标准 LoRA GRPO 3/3 seeds 提升 120 题 +5.0~+8.3pp，无泄漏/无明显 hack。
- **机制可行性（toy）**：loop 的 phase-lock/随机 K 平滑、MoE 路由与收益相关、分叉出口、早退出质量保持、压缩前端。

---

## 5. 本记录**不**主张什么

- 不主张“Loop Transformer 在真实规模无用”——只测了 toy（p=8、d128、D6/D8、最终饱和）；只证明**等 FLOPs 下没有优势、推理慢 9–13%、只省参数**。
- 不主张“早退出不可行”——只证明**本 PyTorch 实现 + 7.94M/T64 规模下没有省时间**；full=1.000、任务太简单，不能外推到真实 LLM；专用 kernel 未写。
- 不主张“纯隐反馈不可行”——只证明**当前训练方法下 Qwen 纯 latent 未超过 17/30**。
- 不主张“JEPA 无效”——只证明该简化随机/EMA target 代理未超多训。
- 不主张“RL 是新架构证据”——它是标准 LoRA GRPO 的独立正结果。
- 不主张任何 AGI 能力；不继续旧 R1–R46 modular 线；未改 `E:\file\ai\agi`。

---

## 6. 若要继续：先回答“新的省算力机制是什么”

本轮结论是**没有路线实测更便宜**。继续加实验前，应先明确一个**新的、可测的省算力机制**，并满足以下门槛：

1. **端到端实际耗时**（wall-clock，含所有调度/索引/解码）在同质量下 **< full**；不能只报 FLOPs 或 token-layer 比例。
2. **非饱和任务**：full 不是 1.000、evaluated 层数不是第一层就全退；有足够 headroom 和难度。
3. **质量判据**：相对 full 退化 ≤0.5pp（或任务定义的护栏）；easy/hard 分层报告。
4. **同 FLOPs/同硬件对照**；3 seeds；报告参数量、峰值显存、训练/推理时间；大模型或真实 LLM 上复测。
5. 若依赖专用 kernel：给出 kernel 源码/编译方式，测量 kernel 前后；若仍不达标，按止损线停止。
6. 可能方向（仅假设，不是已证实）：硬件感知的稀疏/条件计算 kernel（真正跳过计算而非 mask）、CUDA graph/融合的 per-token 早退、参数/显存受限场景的 loop（非速度）、真实 teacher 的 JEPA 预测目标、改变接口的纯 latent（当前训练方法失败不等于路线不可行）、RL 更大池的独立验证。**在这些机制被实测前，不宣称“更便宜”。**

---

## 7. 复现 / 文件

- **代码**：`arch_test/*.py`（36 个脚本）；核心：`early_exit*.py`、`loop_vs_depth*.py`、`loop_chase.py`、`fork_exits.py`、`compression.py`、`jepa_compress.py`、`jepa_ema.py`、`latent_vs_cot*.py`、`qwen_latent_*.py`、`qwen_rl*.py`、`audit_p_seeds_anomaly.py`。
- **原始 JSON**：`arch_test/*.json`（136 个；主结果、逐题 per_row、controls、seed 审计、67 审计）。
- **报告/日志**：`arch_test/*.md`、`*.log`；checkpoints `*.pt`（448MB，不入库；P SHA256 见 `ANOMALY_67_AUDIT.json`）。
- **关键报告**：`FINAL_VERDICT.md`、`VALIDATION_PLAN.md`、`SEED_AUDIT.md`、`ANOMALY_67_AUDIT.md`、`early_exit_d.md`、`loop_vs_depth.md`、`qwen_latent_hybrid.md`、`jepa_compress.md`、`qwen_rl_b.md`、`fork_exits_act.md`、`loop_chase.md`、`SEED_AUDIT.md`。
- **复现示例**（从 `E:\file\ai\survive` 运行，Python `D:\python1123\python.exe`）：
  - `python arch_test\audit_p_seeds_anomaly.py`（67 审计，几秒；需 P checkpoints）
  - `python arch_test\early_exit_scaled_train.py --seeds 0,1,2` → `early_exit_d.py`（#5d）
  - `python arch_test\loop_vs_depth.py --depths 6 --variants deep,loop_mid,loop_all --seeds 0,1,2 --tag lvd_main`（#8）
  - 其余见 `VALIDATION_PLAN.md §4 文件地图`。
- **仓库**：`E:/file/ai` 的 `survive/arch_test/`；commit `db154fd`（`arch_test: negative results on cheaper inference ...`；`arch_test/.gitignore` 忽略 `*.pt`/`__pycache__/`；299 files：代码+原始 JSON+报告+日志入库，0 个 `.pt`）。

---

**收尾建议**：以这篇负结果记录 + `FINAL_VERDICT.md` + `SEED_AUDIT.md` + `ANOMALY_67_AUDIT.md` 作为本轮最终交付；不再追加实验，除非先明确并验证新的省算力机制。

---

## R25 追加（2026-12-23 19:07–20:20）：MoE 宽度 × 共享主干多出口 × 异步（修正“MoE+多出口没测/异步收益没测”）

> 用户后续明确要求验证该组合。新预注册 `moe_multiexit_prereg.md`；详见 `MOE_MULTIEXIT_SUMMARY.md`、`moe_multiexit.md`、`moe_multiexit_bench.md`。toy 8-key 表 H=7；3 seeds×6 变体。

- **条件性正（MoE 宽度）**：`moe1_het`（稀疏 top-1 E4；4.32M）macro .9589/think .9352 vs 同 active `dense_het` .9539/.9253（+0.50/+0.99pp，3/3 方向，100.6 vs 100.3M）；vs 参数匹配 `densewide_het` .9516/.9233（+0.73/+1.19pp，active 41.9%）。**但不是 MoE 普适胜**：`dense_hom`（2.18M）macro .9645 > .9589；同深度 moe1_hom .9642≈dense_hom .9645（无增益）；top2 +0.14pp/active +42%；dense 加宽 −0.23pp；MoE 训练 wall 3.2×、naive 推理 wall 2.1× dense；3 seeds 无显著性。
- **多出口与继续思考：非无损**。het vs hom：FLOPs 0.635×（−36.5%），act −1.50pp、macro −0.53pp、think −0.11pp（moe1）；dense 代价更大。继续思考 gate（moe1）：stop 92.9%、gated .9313 vs .9352（−0.39pp 均值，逐 seed 最大 −0.77pp）、full FLOPs 0.786×；固定 τ=.9 −0.09pp；**不是无损**。
- **异步：只有首输出/行动提前，无总吞吐收益**。真 CUDA stream R5 B1/32/128 全 no gain（stream≈serial）；同步 het_fused_batch vs hom_batched：T_speak .47–.49×、T_act .64–.68×、T_all ~1.00×、wall .95–1.03×；行动窗口 B1 ~6.9ms；工具重叠仅模拟。**FLOPs 更便宜≠墙钟更便宜**：naive sparse MoE fused 16.99ms vs dense 7.98ms（2.13× 慢，FLOPs 同）→ 需 fused kernel；不外推 LLM/AGI。

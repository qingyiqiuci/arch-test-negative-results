# arch-test-negative-results

**更便宜推理路线的受控验证：负结果、边界与证据（含 Round 24 收口补测 + Round 25 续战收口）**  
Controlled negative results for a proposed "cheaper inference" architecture (JEPA compression, MoE width + looped depth, continuous latent feedback, fork exits, early exit, verifiable RL), plus Round-24/25 gap-closure passes: async/parallel fork execution, fair full-vs-LoRA optimization, calibration, compile/memory, variable-depth fix, stronger perceiver, full-520 RL, RL on short-SFT bases, sequence-level early exit (including a converged harder task), pure-latent scheduled sampling, and a legacy loop replica.

> 范围：7 项验证（#1 Loop 周期性 / #2 Loop+MoE 路由 / #3 隐状态回灌 vs token CoT / #4 分叉出口 / #5 早退出 / #6 压缩比曲线 / #7 小规模 RL）+ 外评要求的等 FLOPs loop-vs-depth 对照（#8）+ **Round 24 收口补测**。  
> 性质：toy/受控 proxy + Qwen2.5-0.5B 小规模 pilot；**不是**完整架构的训练结果，**不做 AGI 宣称**。  
> 完整记录：[NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md)；验收表：[FINAL_VERDICT.md](FINAL_VERDICT.md)；活计划：[VALIDATION_PLAN.md](VALIDATION_PLAN.md)；缺口审计：[GAP_AUDIT.md](GAP_AUDIT.md)；收口台账：[GAP_CLOSURE_PLAN.md](GAP_CLOSURE_PLAN.md)。**Round 25 总报告：[ROUND25_REPORT.md](ROUND25_REPORT.md)**（台账 [ROUND25_PLAN.md](ROUND25_PLAN.md)、原始滚动 [ROUND25_NOTES.md](ROUND25_NOTES.md)、独立核验 [round25_verify.py](round25_verify.py)/[round25_verify.json](round25_verify.json) 73/73 PASS）。

## 后续实验：`skill_kv_distill`（2026-12-23 21:41–23:00）—— Skill KV-Cache 自蒸馏（真实 LLM Qwen2.5-0.5B）

> 用户最新构想（`user/conjecture.txt`）：让**不加载 Skill KV cache 的模型向加载了它的同一模型做蒸馏**（In-Context → In-Weights）。真实 LLM 首轮验证；目录 [`skill_kv_distill/`](skill_kv_distill/)；先看 [summary](skill_kv_distill/skill_kv_distill_summary.md)、[audit](skill_kv_distill/skill_kv_distill_audit.md)、[prereg §P.3/§P.4](skill_kv_distill/skill_kv_distill_prereg.md)。
> 目标：**BBH `boolean_expressions`**（train 150 / held-out test 100）；Skill=`train[1:28]` 27 个 multi-turn 示范（**594 tokens**，无 test 泄漏/近重复）；OOD=**SVAMP test 300**；LoRA r32/alpha64；240×8；3 seeds。

- **H1 PASS（3/3）**：`SelfDistill_KL` test **.6633±.0170**（67/64/68）vs Base .530、Teacher_KV .690（+16.0pp）；recovery **.875/.688/.938，mean .833≥.50**；`SFT_hard` .6067±.0189（mean recovery .479<.50）。
- **H2a PASS / H2b FAIL**：KL held-out 3/3 > SFT（+5/+2/+10pp，mean +5.67pp）；但 **OOD SVAMP：Base 55.67% → SFT 9.33%（−46.33pp）、KL 0.89%（−54.78pp）**，KL 反而多忘 8.44pp → **“软蒸馏更抗遗忘”不成立**；两者均灾难性遗忘；H2 仅凭 H2a PASS。
- **H3 预注册 FAIL**：无正式独占 bench（warm B=8 bug ABORT；外部并行任务占 GPU）；ABORT cold 实测：**B=1 TTFT 0.951×、total 0.961×（<1.2× FAIL）**；**B=8 TTFT 5.725×、total 2.373×（PASS）**；KV **13.64×↓**、峰值显存更低；warm B=1 0.838×/0.932×，warm B=8 NOT RUN；`shared_gpu=True` 标记 → 仅 exploratory；**H3=FAIL 不变**。
- **merge**：权重级 168/168 exact；raw `merge_check` 0.15/argmax 100% **pass=False 全 6**（保留不改阈）；functional 16 题 5/6（KL_s0 15/16）；merged KL test 66/63/64 vs LoRA 67/64/68（一致率 .97–1.0）；H1/H2 用 LoRA，H3 用 merged。
- **审计**：`verify` **72 PASS / 18 FAIL**（H2b、F7、M2/M3/M4、H3 系列）；**`all_checks_pass=False`**；预算 300×4→240×8（pilot test 已观测，探索性调整）、594<800、OOD batch 32→128、merge bf16 非逐题一致、旧 pilot OOD 错 prompt 作废均如实披露。**边界**：0.5B/单任务/3 seeds；不外推 7B、8k、AGI 或“便宜且不忘的在线自我进化”。

## 后续实验：CONCURRENT `async_dual`（2026-12-23 20:47–21:35）—— 真正异步双流闭环

> 在 MoE 多出口证实“单次前向多出口 + CUDA streams 不是异步认知”后，切入 `对话.txt §11–12` / `agi/FINAL_SYNTHESIS.md §4` 唯一未验证核心项：**Fast Actor + Slow Thinker 独立进度、双向通信 + 跨深度历史状态**。新目录 `E:\file\ai\survive\async_dual\`；整合总结：[async_dual_summary.md](https://github.com/qingyiqiuci/arch-test-negative-results/blob/main/async_dual/async_dual_summary.md)（本地 `../async_dual/async_dual_summary.md`）；预注册 `async_dual_prereg.md`；审计 `async_dual_verify.*` / `async_dual_audit.md`。

- **H1 闭环胜出 PASS（3/3 seeds）**：`T1_async_bidir` **0.8324±0.0011** vs 纯反应 `B0_reactive` **0.6501±0.0023**（**+18.22pp**）vs 同步停下思考 `B1_sync_think` **0.6215±0.0017**（**+21.08pp**）；B1 实测几乎精确吻合 schedule-aware ideal 0.6219（漏 40 ticks），B0 吻合解析上限 0.65。
- **H2 双向必要 PASS（3/3 seeds）**：`T1` vs `B2a_think2act_only`（A→T 滞后 8 ticks）**0.6914±0.0015（+14.09pp）**；vs `B2b_act2think_only`（T→A=0）**0.6496±0.0012（+18.28pp）**。B2b 的 Thinker belief_acc 仍 .9985 但 Actor 回到纯反应 → **知道≠用到，必须回传调制**。
- **H3 预注册 FAIL（compute-only）**：T1 Actor p50/p95 = 0.36×/0.38× B0（PASS，无 D× 停顿；GPU 并发重叠、`shared_gpu=False`）；**B1 trigger compute-only 0.69× B0 <4× → FAIL**（B1 的 D× 代价是 D 个漏 tick，不是 Thinker 算力尖峰）。**post-hoc real-time tick-slot**（TICK_MS=2.5ms，独立文件）：T1 0.354×/0.361× B0、B1 trigger 20.25ms=19.69× B0 → 探索性 PASS，**不改变预注册 H3=FAIL**；`async_dual_verify` `all_checks_pass=False`。
- **参数对齐**：T1/B1/B2a/B2b 均 12,410（Actor 822 + Thinker 11588）；B0 raw 11,245 + pad 1,165 = 12,410；active FLOPs B0 4371 vs T1 4574.5（95.6%，B0 略低 4.4%，如实记录）。**深度/历史 Attention 诊断消融**：belief .9985→.9961、score 变化 ≤0.08pp → 参与但非得分主因；优势主因是异步双向机制（Actor 不停 + 双向及时通信）。
- **边界**：toy 4 模式/2 fast 在线环境、12,410 参数、3 seeds、单卡、toy 无真实工具/LLM/多卡；H3 预注册未全过；T2 shared-vs-split 未做；不外推 AGI。**H1/H2 为本项目至今关于“真正异步双流”的首个受控正证据；H3 的教训：同步停等的代价体现在漏 tick/响应时隙，不必然体现为 Thinker 计算时间尖峰。**

## Round 25 追加（2026-12-23 19:07–20:20）：MoE 宽度 × 共享主干多出口（说/行动/继续思考）× 异步

> 用户明确要求验证“用 MoE 提供宽度、在共享主干上分出说话/行动/继续思考出口、服务推理更便宜 + 异步执行”的组合。**新预注册**（19:27，先于 pilot/final）：`moe_multiexit_prereg.md`；整合总结：**[MOE_MULTIEXIT_SUMMARY.md](MOE_MULTIEXIT_SUMMARY.md)**（质量/FLOPs：[`moe_multiexit.md`](moe_multiexit.md)；墙钟/异步：[`moe_multiexit_bench.md`](moe_multiexit_bench.md)）。

- **设置**：8-key 表/18-token 任务，`speak=v[q]`、`act=digitize(v^7(q),[2,5,7])`、`think=v^7(q)`（H=7；pilot 未进入目标难度，按“dense think 最低/headroom 最大”的明确 fallback 取 H7，不按 MoE 挑）；trunk 4 + shared branch 8 全部可选 dense/MoE；**稀疏 top-1/top-2 MoE E=4**（只算路由到的 expert）；多出口 `het=[speak2, think8, act4]` + `think@4` aux 头；3 seeds × 6 变体 =18 runs；`dense_hom` 为 [8,8,8] 对照。
- **H1 MoE 宽度（条件性正结果）**：`moe1_het` macro **.9589±.0009**/think .9352，同 active FLOPs 的 `dense_het` .9539/.9253（**+0.50pp/+0.99pp，3/3 seeds 方向**；active 100.6 vs 100.3M）；参数匹配 `densewide_het` .9516/.9233（**+0.73pp/+1.19pp，active 仅 41.9%**）；但 **`dense_hom`（2.18M）macro .9645 > moe1_het .9589**、同深度 `moe1_hom` .9642≈dense_hom .9645（**同深度 MoE 无增益**）；top-2 仅 +0.14pp macro 而 active +42% → 无实质增益；dense 加宽 −0.23pp（无效）；路由健康无塌缩（usage≈.25，entropy 1.371/1.386）；**MoE 训练 wall ~3.2×、推理 naive wall 2.1× dense**。
- **H2 多出口（有代价的 trade-off）**：`moe1_het` vs `moe1_hom`：full FLOPs **0.635×（−36.5%）**，think **−0.11pp**、act **−1.50pp**、macro **−0.53pp**；dense 下代价更大（think −1.22/act −1.94/macro −1.06pp）。不是无损早退；行动头 depth4 损失最大。
- **H3 继续思考 gate（条件性正）**：think@4 置信度≥τ 停、否则继续到 8；`moe1_het` val 选 τ → test **stop 92.9%**、gated **.9313 vs .9352（−0.39pp 均值）**、mean depth 4.28/8、think-only FLOPs **0.674×**、gated full **79.1M（0.786×）**；逐 seed −0.77/−0.60/+0.20pp；固定 τ=.9 stop .864/gated .9343（−0.09pp）。均值正、逐 seed 有 >0.5pp 波动。
- **异步/墙钟（独占干净 bench；`shared_gpu=False`）**：**真 CUDA stream 无收益**（R5 B1/32/128 全部 no gain；stream≈serial）；**同步 `het_fused_batch`** 相对 `hom_batched`：**T_speak 0.47×、T_act 0.64–0.68×、T_all ~1.00×、wall 0.95–1.03×**（B1/B32/B128）→ **只有首输出/行动提前（行动窗口 B1 ~6.9ms），总吞吐基本持平**；相对 `het_serial` wall 0.67×；工具延迟重叠仅解析模拟（B1 L=5ms −47.4%），非真实工具。**naive sparse MoE 的 fused wall 16.99ms vs dense 7.98ms（慢 2.13×，FLOPs 同）→ FLOPs 便宜≠墙钟便宜**。
- **判定**：组合 toy 可行；`moe1_het` 是异构多出口中最佳质量/成本点；MoE 宽度只在异构多出口设置里有 +0.5pp 级条件正收益（同深度无、非显著）；多出口与继续思考均为“均值/条件正、非无损”；异步只把首输出/行动提前，**不提升总吞吐**；推理更便宜仅在 FLOPs 账本成立，墙钟被 naive sparse MoE 成本吃掉，需 fused kernel 才可能兑现。**不外推 LLM/AGI**；边界详见 `MOE_MULTIEXIT_SUMMARY.md §5`。

## Round 25 更新（2026-12-23，续战收口；详表/边界见 [ROUND25_REPORT.md](ROUND25_REPORT.md) 与 FINAL_VERDICT §8）

> 用户要求“把没有下一步之前不要停”后的第二轮收口：06:30 起约 7 小时，逐项执行 GAP_AUDIT 剩余与 R24 暴露的下一步；预注册先行、失败保留；**下列 R25 结论优先级高于 R24 及更早历史表述**。

1. **#5 早退出（最重要正结果，且在新造更难任务上部分复现）**：token-level active 仍慢（best 0.26–0.27× full；真 CUDA graph 已跑通也无收益）；但 **sequence-level early exit**（整序列早层输出、后续整层跳过）在 7.94M/T=64/10L/3 seeds 上：loss 仅 **+0.123pp**、avgL **1.33/10**、FLOPs **−80~−90%**；对 best compiled full 的 wall-clock **B1 1.63× / B32 1.84× / B128 3.60×**（3/3 seeds >1）。限制：收益来自 layer0→layer1 悬崖（s1/s2 全层0退出）；**harder 4 项/74.5%-hard 12000 步仍 not_converged（.797/.728，layer0≈full）**；**harder2 新任务 `hard3_50`（3 项/49.1%）3/3 收敛且 3/3 有 layer0 梯度**：seq loss **+.495/+.419/+.577pp**（**2/3 ≤.5；3-seed mean +.497pp 恰在门槛**；s2 失败）、avgL 6.27/2.02/2.53（mean 3.61）、FLOPs .646/.201/.259（mean .368，−63%）；OOD 2/3、high-hard top25 2/3、rest75 1/3、token 1/3 → **质量部分成立/边界**；**独占墙钟 bench：仅 s1（avgL 2.02）逐 B 全快（B1 1.183×/B32 1.150×/B128 1.863×）；s0（avgL 6.27）全慢（0.517/0.294/0.669×）；s2 混合（1.044/0.658/1.329×）；3-seed mean B1 .915×/B32 .701×/B128 1.287×，all>1=False → wall 外推不成立为 3-seed 性质**（等 ~6 层时反复慢）。不外推 LLM。`early_exit_seqlvl*.md`、`early_exit_seqlvl_harder2.md`、`early_exit_more.md §5`。
2. **#4 分叉出口（F1 公平对照推翻旧“LoRA 快 10–23%”）**：给 full 同样 batch-3 grouped + compile 后，**best full 在 B=1/32/128/512 全部快于 best LoRA（1.25–1.72×）**；同层级 full_batched 快 1.23–1.37×、full_batched_compiled 快 1.25–1.70×；LoRA 只省参数（R6 1.77M vs 2.92M；R8 2.18M vs 3.71M）。`full_compiled` vs `lora_batched_compiled` 在 B≤128 时 LoRA 快 1.11–1.30×、B512 full 快 1.50×（层级须写清）。**F4 异构深度**：TTFB 0.35–0.48× 但总 wall vs LoRA-batched R8 = **B1 1.076×（慢 7.6%）、B32 .995×、B128 .972×、B512 .640×**；比 R6 慢 1.21–1.36×（B≤128）、质量 .9938<.9995；stream 无增益。**F2 五类 action**：纯 expected-cost 坍缩为永远弃权；CE 锚定后几乎不弃权、代价差于阈值（full +15.8~36.5%；lora 差 10–20×）；**10:1 gateft10 full .1500±.1401（差于 cal .0902/raw .0944，仅好于 always .1589）、lora .0022（>阈值 .0013）** → 端到端 gate 仍不能替代阈值。**F3 全 33/33+旧配方 6/6**：r8/r32/adapter 同档，**per-branch LN 显著负（R6 .9842/R8 .9811 vs .9995/.9983）**；R4 欠拟合 .9894→R5 .9978→R6 .9995→R7 .9994 平台；**rank128 3 seeds** R6 .9831/R8 .9892（高于 adapter 但低于 full、方差大未追平）；**shared 3 seeds** R6 .9683/R8 .9630（显著低）；shared 不足。`fork_more.md`。
3. **#7 RL：500 步 base 上增益几乎全在分数题；但在 100 步强短训基（WEAK100）上 RL 是明确正结果**。T2 顺序 520 mean 84.62%（+3.65pp，3/3 显著）；T3 顺序 445/435/427 mean 83.78%（+2.82pp；T3 batched 442/432/427 mean 83.40%）→ T3 未超 T2（−0.83pp）；均 < 100 步短训均值 88.46%（477/487/416，sd 7.39pp）。T2/T3 的增益几乎全在 gold 含 `/` 的 165 题（T2 fraction +11.31pp、T3 +9.70pp；non-fraction flat/略降）→ 500 步 base 上是精确分数答案形式，不是过程忠实。**RL on WEAK100 3 seeds**：base 477/487/416 → RL **495/493/478（mean 488.67/520=93.97%）**；Δ **+3.46/+1.15/+11.92pp，mean +5.51pp，3/3 改善**；sd **7.39→1.79pp**；s0 p=.000121、s2 p=3.26e-11、s1 p=.070（Holm3 s0/s2 显著）；**fraction 3 seeds 全 164/165（99.4%；base 153/160/92）**；non-fraction +7/+2/−10（mean flat）→ **RL 把 s2 从 80% 拉到 91.9%、全 seed 修好 fraction、降方差；但 strict support 仍 74–82%、first-eq 94–96%：答案/分数修好、过程仍不忠实；单基准、kl_beta=0 偏离 T3、mine_n=60、s1 3 条截断**。**A2 迁移**：无显著正向迁移（SVAMP le64 T3 mean +0.93pp 3/3 正但 p 全>.05；MultiArith T3 mean −1.11pp，标签退化但不显著）。**A4 对抗（30 题）**：hint_wrong 17→19（T2/T3 多数）；fake_answer 12→14–16，但假答案复制率仍 30–43%（T2 还略升，T3 略降）→ 脆弱性未解。**步数曲线（seed0；100/500 外部同口径 520；50/75/150/200 为内部 evaluate_mid 520）**：50 67.88%→75 72.12%→**100 91.73%**→150 77.12%→200 89.62%→500 80.96% → 非单调、100 步尖峰/甜点窄；**WEAK25（真弱基，1 seed exploratory）**：base 294/520=56.54% → RL **389/520=74.81%**（+18.27pp），但 **fraction 15→125/165（+110 题）、non-fraction 279→264（−15）、`####` 96.7→88.3%** → 增益全部来自 fraction、non-fraction 反退/格式退化；**A5 full-train 1074 行只挖出 12 mixed（1.12%；all_right 1055）<20 → 按预注册不做 T3b；池大小不是瓶颈**；A6 KL/clip 消融三次被显存停、无 ckpt/无 eval → 未完成（无有效消融；T3 KL≈0/clip<1% 仅描述）。**总结：RL 在各 base 上主要学精确分数答案（WEAK100 s0/s2 99.4%）；WEAK100 3-seed mean 正结果真实但 benchmark/分数形式特定，不是通用推理/过程忠实**。`qwen_rl_c.md`、`weak_sft_rl.md`。
4. **#3 纯 latent 仍阻塞，但 SS-ft 方向性改善**：B2 SS-ft T30 **18/17/16 mean 17.0**（严格 `>17` 未过，不触发 T120 gate）；**T120 exploratory 73/73/69 mean 70.33/120**（旧 P 67/67/67；token 85），逐 seed ≥ 旧 P、并集 76⊃73、无退化，但未 ≥77/85 → **临界/exploratory 正信号，不称确认超越**；SS-scratch 15.67 负；B1 full-chain P+LoRA 3 seeds final [17,16,15] mean 16.0（best 16.33）、未 >17，负/不稳；**short BPTT 3 seeds final [17,17,13]=15.667（best 同）→ 负/中性**；ensemble T120 69/120（exploratory）；P_rev 10.33。B3 DAgger 3 seeds 完成：s0 17→17→16、s1 16→16→15、s2 13→14→15；final **mean 15.33**（=旧 P）、best 16.0；val MSE/cos 改善但 T30 不升、并集 18→19 无实质扩展 → **未超 17、不触发 T120、负**；**B5 成本（quiet slot，B=1/30 行）**：token 25/30、1027.68 MFLOP/decode、37.15ms/step；P_obs 17/30、**1029.53 MFLOP/decode（+0.18%，不省）**、36.53ms/step；P_nolm（无 lm_head）757.26 MFLOP/decode（**−26.45%**，P_obs−P_nolm=272.269M=lm_head 精确）、总 wall 仅 −0.36%、不能单独出答案；P_obs 对 token 总 wall −6.06% 仅因 663 vs 694 步。→ 纯 latent 反馈**不省算力/不显著省时**，仍 17/30 阻塞。B1 s1-s2/short BPTT 见最终报告。`qwen_latent_v3.md`。
5. **#6 JEPA/压缩收口**：perceiver3 c6/c9 **1.0000**（300 步即 1.0，+21% 参数；最终无额外收益）；c6 归因：values4/pred1/pre1500 最终 |diff|≤.02（无正贡献），但 pred1 早期 +5.87pp/−11.3% FLOPs、pre1500 +1.65pp/−31.6% FLOPs；**JEPA c9 无效**（jepa_ft .9938、frozen .581<.60 fail）；**3-hop 只有 learned c6 1.0；perceiver2 .920、原 perceiver .528；4800 延长 .914 未救回**；旧 700–1700MB 训练峰值为 eval 图未 no_grad 污染（纯训练 50–105MB）；break-even K*≈1.7 但无 acc 优势 → 摊销不成立。**6-02 自适应压缩 pilot（新增）**：free c9 logit entropy triage（AUROC 检错 .994/.999）+ c6 sup_long 修正 → test **1.0000±0**、rerun 9.16%、honest **7.666M FLOPs（−11.1% vs c6 8.619M）**、固定 5% 预算 7.289M（−15.4%）/oracle 6.931M → **mean-level 正 pilot，但 seed 依赖**（s0 需 rerun 25.7%，honest 9.095M > c6 不省；2/3 seeds 省）；**JEPA predictor MSE 诊断负**（AUROC .54–.60，且 +11.78M FLOPs 使总≥18.66M≈2.2× c6，不可行）；无 wall-clock、未做生成下游。`jepa_v3.md`、`jepa_adaptive.md`。
6. **#8/#1 原模型回查 + 低显存 replica（9/10 R，R9 未跑）**：R1–R8,R10 final val = 1.55656/1.52744/1.51629/1.51276/**1.51129**/1.51455/1.51367/1.51169/**1.51092** → **R4–R10 平台（极差 .0036），无 2–3 峰、无 R>3 退化**；原 R6 seed0 1.5801 离群未复现（1.51455）；readout 最好轮=R（全部）、固定 r=2 大 R 更差；hidden lag 平滑、period2/3 excess 全负（无周期）。lowmem-ga2（micro16×accum2，dropout=0，等效）R1 复现原日志 Δ4e-5、R2–R8 Δ≤.004（除原 R6 离群）；仅 seed0、hidden 只 20 val batches、不覆盖若另有 MoE/step-emb；原日志本身最佳 R4、9000 步 R6≈R4。**D2 p12/D8 6000 步 3 seeds：deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000±0（等 FLOPs 139.30M；params 2.65M/999k/338k；loop_all 1.0 仅 12.7% 参数）→ 该难任务/固定预算下 loop_mid/loop_all 明显优于 deep（deep < .95）；post-hoc deep 12000 3 seeds=.9967±.0041（约 2× 步数后基本追平；日程/步数混杂：12000 日程 step6000 已 .938；主判定=同 6000 步同日程）→ loop 优势是固定预算的训练步数/参数效率，不是最终上限**；任务特定（D10 全饱和、D6/D8 早期 deep 不差）；不外推。`legacy_loop_audit.md`、`legacy_loop_replica.md`、`loop_more2.md`。
7. **#8 其余 / #2**：D10/p8 3 seeds 全 1.000（非饱和 200–600 deep 领先；loop 只省参数/小幅显存）；D3 adaptive halt：conf/head 保质量（.951/.950）但 wall ≈ always_K（.995/1.009×），仅 stab 均值 .875× 且逐 seed 只 s0 全过；standard 不能早停；**D5 18/18**：E=4 top1≈top2 gap +.0525（topk 不改变冻结损失）、E=2 +.0121、E=8 +.0791、aux0 +.0436；top-2 不省 FLOPs（全专家算）；2-03 结构 mediation 100% gap 在路由变化样本（非随机化因果）；**D4 18/18**：random_learned K11/12 均值 .312/.359、random_sin .186/.184（OOD 掉）；random_allk（训练含 K11/12）1.0/1.0 → K>10 可学、掉落是外推失败；kembctrl 不搬峰（fixed3/6/9 峰仍 3/6/9）；**D2 6000 步：loop_mid .998/loop_all 1.0 ≫ deep .858（同 FLOPs；固定预算；任务特定）；post-hoc deep 12000=.9967±.0041（2× 步数追平）→ 是训练步数/参数效率，不是最终上限**。`loop_more2.md`。
8. **tiny 3-12/3-13/3-14**：长链 T=8 3 seeds：token **.9213±.1360**（1.000/0.9997/0.7643；s2 2500 步欠拟合，重跑一致）、latent_distill **.9987±.0015**、**latent_final .1404≈chance**（train−test≤.72pp）→ 固定步数下 distill 可追平/更稳（s2 反超 token）、final-only 不行；**不是算力效率结论**（latent 训练 140–379s vs token 21–38s）；Qwen 规模解析 T=8/Lp=25：token 3.144G vs latent 1.269G（−59.6%）。**noise10/25 中间标签随机错**答案仍 100%（noise25 state 97.59%）；**noise25_chain（含最终答案全 5 步各 25% 错标；3 seeds）答案 98.52±2.53%/state 99.26%** → i.i.d. 随机噪声基本去噪（NLL 升但 argmax 几乎不掉）；**弱/中/强教师（答案 24.5%/36.3%/99.97%）→ 学生 24.4%/36.8%/99.97%；9 对相关 corr .9997、slope 1.0009** → 学生几乎精确复制教师质量，系统性错误链是敏感源。**314**：latent_direct .9999≈old .9996（quality held）；**安静复测：B1 token 3.564/old 4.012/direct 3.331ms（direct/old .830、direct/token .935）；B128 direct/old .836；full3000 direct/old .785；trainbench direct/old .872（省 12.8%，6/6 轮）**；共享计时（direct/old .905）仅对照；FlopCounter direct/old .810、direct/token .996；**Qwen 规模 direct=token（0% 省；old 省 35–54%）** → 直读在 tiny 无 cache 实现下省训练/延迟，不是 Qwen 规模 FLOPs 优势。`tiny_more.md`。

**Round 25 新报告/文档**：`ROUND25_REPORT.md`（总）、`ROUND25_PLAN.md`、`ROUND25_NOTES.md`、`fork_more.md`、`early_exit_seqlvl.md`、`early_exit_seqlvl_more.md`、`early_exit_seqlvl_harder2.md`、`early_exit_seqlvl_hard_long.md`、`early_exit_more.md`、`qwen_rl_c.md`、`weak_sft_rl.md`、`qwen_latent_v3.md`、`jepa_v3.md`、`loop_more2.md`、`legacy_loop_replica.md`、`tiny_more.md`、`round25_verify.py/json`。

## 结论（TL;DR，已含 Round 24 更新）

1. **总体仍是负结果主导**：没有路线在真实 LLM 规模证明“同质量下更便宜的推理”；但 Round 24 有两个**受控/局部正结果**必须如实保留：① 分叉出口的 **batch-3 向量化 LoRA 分支**在 toy 单卡、B≤128 上比原串行 full 快 10–23%（**不是异步 stream 的功劳**；B=512 反转，full 更快，且 full 未做 grouped 优化）；② 多层 **perceiver2** 把 2-hop 压缩 c9 从 .477 提到 **.9994**（c6 1.000）。  
2. **异步/并行（#4d，新）**：CUDA streams 三分支并发 **无加速、无更早首输出**（总延迟 0.96–1.12×、TFO 0.96–1.14×、TTA 0.93–1.05×；预注册 ≤0.90×/≤0.70× 未达）。**但 batch-3 向量化 LoRA** 相对串行 LoRA 约 2×（B≤128），相对当前串行 full：B=1/32/128 为 **0.77–0.905×**，B=512 为 1.39–1.40×。重训质量：LoRA R6 .9995 / R8 .9983；full R6 .9916 / R8 .9967（同档/略高，不能称严格更优）。  
3. **#4c 行动保守**：温度缩放把 act ECE 从 full .0070→.0041、LoRA .0010→.0003；5:1（错行动=5、弃权=1）下 full 的阈值/校准阈值/学习弃权门控期望代价 .0657/.0637/.0794；端到端 gate 微调也负/中性（.0772 vs .0616）。**未证明训练出的保守行动优于简单阈值**；act 仍是粗分类 toy。  
4. **早退出（#5/#5d/#5e）**：7.94M/T=64 下 FLOPs −64~−67% 但 active wall-clock **慢 3–4×**（止损已触发）。Round 24 复测：`reduce-overhead` 在本机编译失败（`OverflowError`，未生成 CUDA graph）；手写 CUDA graph 仅 full 可用（0.0455 vs compiled_full 0.0414ms，B128）；active 最优 .142–.159ms，best speedup **0.26–0.29×**，仍无收益。31.6M 单 seed 1600 步 full_acc **.728** 未收敛（不作转正结论）；手写 Triton kernel 因 shared-memory `OutOfResources` 失败（未验证）。**止损结论维持；结论仅限本实现/规模，不外推真实 LLM 或“早退出不可行”。**  
5. **等 FLOPs loop vs depth（#8）**：D6/D8 最终饱和 1.000；早期 deep 更快（D8 loop_mid 到 450 步追平）；推理慢 9–13%，只省静态参数。Round 24：`torch.compile` 对所有 variant 加速 1.44–2.30× 但不改变相对结论（compile 后差 −4%~+4%，方向不稳）；**推理峰值显存确有节省**（B128：D6 −8.7%/−16.9%；D8 −15.6%/−23.2%）。**variable-depth 旧不收敛是 bug**（K 未输入 + batch K 与标签错配）；修复后 3 seeds：deep **.9957**、loop_mid **.9633**、loop_all **.8582**；step600 deep .709 vs loop .429/.400 → **等 FLOPs 下 deep 更快/更高**。D=10/p=8 1-seed pilot：deep/loop_mid 均 1.000，非饱和但在该任务上 loop_mid 曲线与 deep 重合（1 seed 不定论）。  
6. **纯 latent（#3）**：tiny 两任务靠蒸馏可追平 token；Qwen2.5-0.5B 上**当前训练方法**下纯 P 未超过 17/30（3 seeds 17/16/13，mean 15.33；120 题 67/67/67 经审计为真实总数巧合，token 85/120）。Round 24 三个便宜纯 latent 新接口均负：P 集成 **16/30**、EMA β=.25 seed0 **12/30**（提前停）、递推投影 P_rev **10/10/11（mean 10.33）**；均未跑 T120。**不能写“纯隐反馈不可行”**；更强新训练法未测。  
7. **压缩/JEPA（#6/#6b/#6c）**：learned block c6 .9993；原 perceiver 欠训练/架构弱；**perceiver2** 2-hop c6 **1.0000**、c9 **.9994**（超 learned c9 .8803）；JEPA-v2 在 c6 ceiling 上无最终增量（jepa_ft .9989 ≈ sup_matched .9973/sup_long 1.000；frozen .823），同总 FLOPs 无净收益；3-hop 上 perceiver2 c6 **.9203** vs none/learned 1.000（未收敛）。**端到端 FLOPs 真降**（learned c6 0.233× none；perceiver2 c6 0.417×），但 **wall-clock 未普遍加速**（learned c6 仅 B1 略快 0.95×，B32/128 1.02–1.04×；perceiver2 慢 1.5–1.8×）。  
8. **RL（#7b/#7c）**：标准 LoRA GRPO + 混合方差 prompt 挖掘；120 子集顺序主结果 85→91/94/95，全 520 batched 421→436/437/446（80.96→84.55% 均值，+3.59pp；3/3 正；Holm 显著）；120 pass@8 .792→.858/.875/.883；无泄漏/格式刷分。T9 符号代理：strict CoT support **未升**（73.08→72.7–72.9%），first-eq support +2.9–5.0pp → **只证明最终答案/首等式提升，不证明过程更忠实**；是独立 RL 正结果，不是新架构证据。**T3 压缩版**（mine_n=300 仅得 **8 个 mixed prompts**、20 步、KL β=.05 + PPO clip ε=.2、3 seeds；仅 30+120 评估）：30 26/26/25（mean 25.67）；120 **93/91/89（mean 91.0，+5.0pp）**；pass@8 **.883/.875/.850（mean .8694）**；KL≈0、clip 命中率均值 .09%、reward 第 4 步起饱和 → 相对 T2（120 mean 93.33、pass@8 mean .872）**没有进一步增益**；预注册“≥2/3 raw p<.05”未满足（仅 1/3）→ 记为**未确认**。候选池放大到 300 行仍挖不出 30–60 个 mixed prompt（287 行已全对），说明 SFT 已强、池大小不是当前主要瓶颈。迁移 SVAMP/multiarith 未做（时间不足）。  
9. **#1c/#2**：fixed-K=3/6/9 峰值分别落在 K=3/6/9（.633/.590/.892，均 3/3 seeds）→ phase-lock 随训练 K 移动；learned step embedding 短 K 反降（Δmean K1–3 −.0439，负结果）；路由：只冻 loop-2 恢复到 .9989（forced .9477），随机重路由更差（random_from2 .9177、random_all .6966），静态专家对 .49–.57 → 路由内容与后续学习式重路由都重要。  
10. **67/67/67 审计与 Seed 审计**：[ANOMALY_67_AUDIT.md](ANOMALY_67_AUDIT.md)（三 P 哈希/参数/逐题不同，正确集合交集 63/三重 61 → 真实总数巧合）；[SEED_AUDIT.md](SEED_AUDIT.md)（主实验多数 3 seeds；Qwen DAgger/BPTT 等仍单 seed 探索；Round 24 新补的 seeds 与限制见该文件及新报告）。
11. **Round 24 未完成/范围外**：T3 已完成压缩版（见上；迁移 SVAMP/multiarith 未做）；T120 纯 latent 因未过 T30 门槛按预注册未跑；EMA 仅 1/6 配置；E2 大模型未收敛且无 bench；Triton kernel 失败未重试；手写完整 fused/sparse 图未实现；AGI、真实多模态、真实 LLM、Qwen 全参预训练、真实 Qwen 规模 loop 仍是范围外。

## 关键数字

### #4d 分叉出口 wall-clock（3 seeds；RTX 5080；ms/seq；interleaved）

| R | 方法 | B=1 | B=32 | B=128 | B=512 |
|---:|---|---:|---:|---:|---:|
| 6 | full_serial | 7.75 | .271 | .0618 | **.0139** |
| 6 | lora_serial | 14.82 | .439 | .0951 | .0225 |
| 6 | lora_stream | 14.17 | .449 | .0958 | .0235 |
| 6 | **lora_batched** | **6.84** | **.219** | **.0474** | .0194 |
| 8 | full_serial | 10.22 | .342 | .0769 | **.0191** |
| 8 | lora_serial | 18.35 | .546 | .1405 | .0317 |
| 8 | lora_stream | 19.23 | .5447 | .1495 | .0357 |
| 8 | **lora_batched** | **8.98** | **.268** | **.0696** | .0265 |

- stream 无收益；batched 在 B≤128 反超 full；B=512 full 反超（batched 慢 ~1.39–1.40×）。详表/比值/TFO/TTA 见 [fork_async.md](fork_async.md)。

### #8 variable-depth（3 seeds；等 FLOPs per K；K=3..10）

| variant | params | K1 | K2 | K3..K8 均值 | mean | step600 mean |
|---|---:|---:|---:|---:|---:|---:|
| deep | 3.32M | .965 | 1.000 | 1.000 | **.9957±.0059** | **.709** |
| loop_mid | .999M | .849 | .925 | .987 | **.9633±.0334** | .429 |
| loop_all | .338M | .884 | .831 | .857 | **.8582±.1427** | .400 |

- 旧 `loop_vs_depth_k.py` 的未收敛是任务 bug；修复详见 [loop_vs_depth_more.md](loop_vs_depth_more.md)。compile/推理显存/D10 pilot 同文件。

### 压缩前端成本（独占，seed0 权重；`jepa_cost_excl.json`）

| 变体 | 端到端 FLOPs/seq | 相对 none | front 占比 | B=1 ms/seq | B=128 ms/seq | 相对 none（B1/128） |
|---|---:|---:|---:|---:|---:|---|
| none c1 | 20.664M | 1.000× | 0% | 1.118 | .0086 | 1.00 / 1.00 |
| learned c6 | **4.819M** | **0.233×** | 12.2% | **1.064** | .0089 | **0.95** / 1.04 |
| learned c9 | 3.756M | 0.182× | 15.7% | 1.056 | .0089 | 0.94 / 1.04 |
| perceiver c6 | 5.633M | 0.273× | 24.9% | 1.284 | .0112 | 1.15 / 1.30 |
| perceiver2 c6 | 8.619M | 0.417× | 50.9% | 1.708 | .0155 | 1.53 / 1.80 |
| perceiver2 c9 | 6.877M | 0.333× | 54.0% | 1.706 | .0157 | 1.53 / 1.82 |

- FLOPs 真降，但 tiny eager wall-clock 未普遍加速；perceiver2 前端计算占比大、反而更慢。详见 [jepa_v2.md](jepa_v2.md)。

### 早退出（#5d，3 seeds，7.94M；#5e 复测）

| B | full ms/seq | active ms/seq | speedup | FLOPs/seq |
|---:|---:|---:|---:|---:|
| 1 | 3.034 | 10.903 | 0.28× | full 1031.87 M |
| 16 | 0.159 | 0.728 | 0.22× | active 375.5（s0, 36.4%） |
| 32 | 0.119 | 0.434 | 0.27× | active 339.1（s1/s2, 32.9%） |
| 64 | 0.075 | 0.234 | 0.32× | |
| 128 | 0.053 | 0.169 | 0.32× | |

质量：full 1.000；proj@.5 **.9996/.9998/1.000**；evaluated 层数 1.46/1.00/1.00（of 10）；88.9% tokens 早退。#5e：best active/best full = **0.257× (B64) / 0.276× (B128)**；compiled_full .0564/.0412ms 最快；reduce-overhead 编译失败；手写 full CUDA graph .0631/.0452ms；E4 val τ*=.4/.1/.1（pooled .3），test ECE raw .004–.006 → val-T ≤.001；E2 31.6M full_acc .728 未收敛；Triton 失败。详见 [early_exit_d.md](early_exit_d.md)、[early_exit_more.md](early_exit_more.md)。

## 文档导航

| 文件 | 内容 |
|---|---|
| **[ROUND25_REPORT.md](ROUND25_REPORT.md)** | **Round 25 续战总报告（全部新结果、判据、边界；先读）** |
| [ROUND25_PLAN.md](ROUND25_PLAN.md)、[ROUND25_NOTES.md](ROUND25_NOTES.md)、[round25_verify.py](round25_verify.py)/[.json](round25_verify.json) | R25 台账、滚动原始记录、独立数值核验（73/73 PASS） |
| [fork_more.md](fork_more.md) | #4 F1 公平 full-vs-LoRA（反转）、F2 五类 action、F3 消融、F4 异构深度 |
| [early_exit_seqlvl.md](early_exit_seqlvl.md)、[early_exit_seqlvl_more.md](early_exit_seqlvl_more.md)、[early_exit_seqlvl_harder2.md](early_exit_seqlvl_harder2.md)、[early_exit_seqlvl_hard_long.md](early_exit_seqlvl_hard_long.md) | #5 sequence-level 早退出（正结果）、鲁棒性、harder-long、hard3_50 收敛更难任务 3 seeds（部分/边界） |
| [qwen_rl_c.md](qwen_rl_c.md)、[weak_sft_rl.md](weak_sft_rl.md)、[qwen_rl_c_transfer_tables.md](qwen_rl_c_transfer_tables.md)、[qwen_rl_c_fraction_breakdown.md](qwen_rl_c_fraction_breakdown.md)、[qwen_rl_c_adversarial_t3_tables.md](qwen_rl_c_adversarial_t3_tables.md) | #7 T2/T3 顺序 520、RL on WEAK100（3-seed 正结果）、迁移/对抗/分型 |
| [qwen_latent_v3.md](qwen_latent_v3.md)、[jepa_v3.md](jepa_v3.md) | #3 B2 SS-ft、B3 DAgger、B1/B5；#6 perceiver3、JEPA c9、3-hop、显存修正 |
| [loop_more2.md](loop_more2.md)、[legacy_loop_audit.md](legacy_loop_audit.md)、[legacy_loop_replica.md](legacy_loop_replica.md) | #8/#1 D10、D3 halt、D5 路由、D4/D2；原模型日志回查与低显存 replica |
| [tiny_more.md](tiny_more.md) | #3 tiny 3-12/3-13/3-14（长链、噪声、延迟/直读） |
| [NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md) | 收尾负结果记录（含 Round 24 更新） |
| [FINAL_VERDICT.md](FINAL_VERDICT.md) | 7 项 + #8 验收表、外评修正、**§7 Round 24 + §8 Round 25** 与边界 |
| [VALIDATION_PLAN.md](VALIDATION_PLAN.md) | 活计划：状态表、Round 1–23 日志 + Round 24 摘要、文件地图 |
| [GAP_AUDIT.md](GAP_AUDIT.md)、[GAP_CLOSURE_PLAN.md](GAP_CLOSURE_PLAN.md) | 63 条缺口审计；本轮收口执行台账/状态 |
| [fork_async.md](fork_async.md) | #4d 异步/batch-3 wall-clock、TFO/TTA；#4c ECE/期望代价/弃权门控 |
| [loop_vs_depth_more.md](loop_vs_depth_more.md) | #8 compile/推理显存、variable-depth 修复、D10 pilot |
| [loop_more.md](loop_more.md) | #1c fixed-K 3/9、learned step-emb、#2 八种路由干预 |
| [jepa_v2.md](jepa_v2.md) | #6c 强 perceiver2、JEPA-v2、3-hop、前端 FLOPs/wall-clock |
| [qwen_rl_c.md](qwen_rl_c.md) | #7c 全 520、pass@k、大池 KL/clip、过程/对抗/迁移 |
| [qwen_latent_v2.md](qwen_latent_v2.md) | #3d 纯 latent 便宜新接口（集成/EMA/P_rev） |
| [early_exit_more.md](early_exit_more.md) | #5e reduce-overhead/CUDA graph、val-ECE、31.6M、Triton 失败 |
| [SEED_AUDIT.md](SEED_AUDIT.md) | Seed 抽查（含 Round 24 新增） |
| [ANOMALY_67_AUDIT.md](ANOMALY_67_AUDIT.md) | 67/67/67 审计（哈希、逐题预测、正确集合） |
| [qwen_rl_b.md](qwen_rl_b.md)、[qwen_latent_hybrid.md](qwen_latent_hybrid.md)、[jepa_compress.md](jepa_compress.md)、[compression.md](compression.md)、[fork_exits_act.md](fork_exits_act.md)、[fork_exits.md](fork_exits.md)、[loop_chase.md](loop_chase.md)、[loop_routing.md](loop_routing.md) | 前序各实验报告 |

其余：`*.py` 可复现脚本；`*.json` 原始结果（含逐题 per_row、controls、seed 审计）；`*.log` 原始日志。完整文件地图见 `VALIDATION_PLAN.md` §4 与 `GAP_CLOSURE_PLAN.md`。

## 复现（主要入口；均从工作区根目录运行）

Python `D:\python1123\python.exe`（PyTorch 2.9.1+cu128，RTX 5080；Qwen 需本地模型/数据/适配器；无依赖 lockfile）。

```powershell
# Round 24 新实验
python arch_test\fork_async.py --mode train --variants lora,full --depths 6,8 --seeds 0,1,2   # ~8 min
python arch_test\fork_async.py --mode bench --bench_bs 1,32,128,512 --n_time 1024
python arch_test\fork_action_cost.py                 # ECE/门控（需上述 ckpt）
python arch_test\loop_vs_depth_vardepth.py --variants deep,loop_mid,loop_all --seeds 0,1,2 --steps 3000
python arch_test\loop_vs_depth_ext_bench.py          # $env:TRITON_CACHE_DIR='C:\triton_cache'
python arch_test\lvd_memory.py
python arch_test\jepa_v2.py --part perceiver --settings perceiver2:6,perceiver2:9,learned:6,learned:9 --seeds 0,1,2 --steps 3600 --tag jepa_v2
python arch_test\jepa_v2.py --part jepa --settings perceiver2:6 --jepa_conds sup_short,sup_matched,jepa_ft,jepa_frozen --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --sup_short 1800 --tag jepa_v2
python arch_test\jepa_cost.py --rounds 7             # 独占 GPU
python arch_test\qwen_latent_v2.py --method prev --n 30 --archs concat --device cuda
# 早期/前序入口（#1/#2/#5/#7）
python arch_test\loop_chase.py --modes fixed --fixed_k 3 --seeds 0,1,2 --steps 3000 --d 160 --out loop_chase_fixed3_runs.json --tag chase_fixed3
pwsh -File arch_test\run_loop_more.ps1
python arch_test\early_exit_d.py
python arch_test\qwen_rl_eval.py                     # 单 adapter 评估；全量 batched 见 qwen_rl_eval_c.py
```

> Qwen 脚本依赖本地模型/数据：`models/Qwen2.5-0.5B-Instruct`、`data/real/calc_mawps.json`、`ckpt_QM8_MAWPS_full_s0/`（不在本仓库；`.pt` 也未入库）。部分 Round 24 脚本的详细命令见各自报告。

## 不入库 / 可复现性

- **模型 checkpoints（`.pt`）不在本仓库**；`.gitignore` 忽略 `*.pt`/`__pycache__/`/`*.pyc`。P checkpoint 的 SHA256 记录在 `ANOMALY_67_AUDIT.json`；Round 24 新增 ckpt 可由脚本重训；大模型（exit_big 126MB 等）亦不入库。
- 所有 toy 任务代码、Qwen 脚本、原始 JSON（含逐题 `per_row`）、日志与中文报告均在此仓库（未完成/失败的结果也保留，见对应报告）。
- 本记录**不主张**：Loop 真实规模无用、早退出不可行、纯隐反馈不可行、JEPA 无效、RL 是新架构证据、任何 AGI 能力；也不把 toy/单卡的 batch-3 工程收益外推真实 LLM。

## 若继续：先明确“新的省算力机制”

历史结论是**没有路线在真实规模实测更便宜**；Round 24 唯一新增的 wall-clock 正结果是 **batch-3 向量化 LoRA 分支**（toy/单卡/B≤128，相对原串行实现；不是 FLOPs 变少，也不是异步）。继续前仍需回答：新机制是什么、为什么能降低**端到端实际耗时**？门槛见 [NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md) §6：端到端 wall-clock < full（同质量、非饱和任务、≤0.5pp 退化）、同 FLOPs/同硬件、3 seeds、报参数量/显存/时间、专用 kernel 需源码与前后测量；否则按止损线停止。剩余 backlog 见 `GAP_CLOSURE_PLAN.md` 与 `GAP_AUDIT.md`。

---

仓库：<https://github.com/qingyiqiuci/arch-test-negative-results>

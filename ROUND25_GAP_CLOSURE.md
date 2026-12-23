# ROUND25_GAP_CLOSURE.md — Round 25 最终缺口审计（GAP_AUDIT 63 条逐项收口）

> **Lead 收口补记（2026-12-23 20:20 追加）**：**新实验“MoE 宽度 × 共享主干多出口 × 异步”已完成**（19:07–20:20；新预注册 `moe_multiexit_prereg.md`；整合 `MOE_MULTIEXIT_SUMMARY.md`；质量 `moe_multiexit.md`；墙钟/异步 `moe_multiexit_bench.md`；18 runs/6 变体×3 seeds；verify 47/47（+ bench_verify 30/30）；干净独占 bench `shared_gpu=False`）。核心：`moe1_het` macro .9589/think .9352（vs dense_het +0.50/+0.99pp，同 active FLOPs；vs densewide +0.73/+1.19pp，active 42%），但 dense_hom .9645 更高/同深度 MoE 无增益；多出口 FLOPs −36.5% 但 act −1.50pp/macro −0.53pp；继续思考 stop 92.9%、gated −0.39pp 均值/逐 seed 最大 −0.77pp、full FLOPs −21%；真 stream 无增益，het_fused 相对 hom_batched 仅 T_speak .47×/T_act .64–.68×、T_all ~1×/wall ~1×；naive sparse MoE 比 dense 慢 2.13× → FLOPs 便宜≠墙钟便宜。**旧 63 条 GAP 不变（此为新研究项）；原 7 项文本冲突已修；本文件 12:58 审计正文保留，最终状态以补记 + `ROUND25_REPORT.md §8/§9` + `MOE_MULTIEXIT_SUMMARY.md` 为准。**

> **Lead 收口补记（2026-12-23 13:12）**：① **D2 deep 12000 post-hoc exploratory 已完成**（3 seeds：.9920/.9985/.9995 → **.9967±.0041**；约 2× 步数后基本追平 loop_mid/loop_all@6000 的 .998/1.0；12000 日程 step6000 已 .938，日程/步数混杂；**主判定仍是同 6000 步预算下 loop_mid/loop_all 明显优于 deep .8582**；loop 优势=固定预算步数/参数效率，非最终上限）；② 审计列出的 7 项残留文本冲突已修（FINAL §8.4 引用、NEG rank128/shared/gateft10、SEED_AUDIT §6 刷新、README A6/曲线口径、ROUND25_REPORT #3 B1 3-seed、early_exit_seqlvl_harder2 墙钟、qwen_rl_c 外部计数）；③ `round25_verify.py/json` 已扩到 **73/73 PASS**（新增 D2/D4/bench/B5/B1/short BPTT 断言）；`loop_extrap_verify` **105/105**、`loop_more2_verify` **57/57**（D4 后重跑）；④ 严格可执行仍缺只剩 **3-11** 与 **5-04**（低优先，不再开 GPU）；A6/WEAK50 RL/R9/tiny mul 等按未做/边界记录。以下 12:58 审计正文保留原样，最终状态以本补记 + `ROUND25_REPORT.md §8` 为准。

**审计时间**：2026-12-23 11:45 起；**最终更新 2026-12-23 约 12:58（Asia/Shanghai；状态截止以文末“最终状态”与文件 mtime 为准）**。**性质**：CPU/只读审计；只新增/更新本文件，未运行 GPU、未改实验数据/脚本/其他报告。  
**依据（最终版）**：`ROUND25_REPORT.md`（12:26 版）、`ROUND25_NOTES.md`、`ROUND25_PLAN.md`、`GAP_AUDIT.md`、`GAP_CLOSURE_PLAN.md`、`SEED_AUDIT.md`（12:03 版，尾部仍待更新）、`FINAL_VERDICT.md §8`（12:19 版）、`NEGATIVE_RESULT_RECORD.md`（12:19 版）、`README.md`（12:19 版），R25 分报告（含 12:10 的 `early_exit_seqlvl_harder2.md`、12:20 的 `qwen_latent_v3.md`、12:22 的 `qwen_rl_c.md`/`jepa_v3.md`、12:14 的 `tiny_more.md`、12:08 的 `weak_sft_rl.md`），以及最终 JSON/log：`early_exit_seqlvl_harder2_bench.json`、`qwen_latent_v3_cost.json`、`qwen_latent_v3_fullbptt_lora_s12_30.json`、`qwen_latent_v3_dagger_30.json`、`qwen_latent_v3_shortbptt_30.*`、`weak_rl25_eval_s0.json`、`weak_sft_eval_50_s0.json`、`loop_extrap_summary.json`、`loop_vs_depth_p12_6000_summary.json`、`tiny_more_312/313/314.json`。  
**重要边界**：截至 12:58，**所有本轮在途实验均已落盘**：B3b short BPTT 3 seeds 12:51（final [17,17,13]、mean 15.67，负）；**D2 p12/6000 3 seeds 12:53 完成**（deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000；deep 仍欠拟合/未饱和）；无我方 GPU 进程。以下均为最终落盘结果；不外推 toy/pilot。

> **简称**：R25R=`ROUND25_REPORT.md`；R25N=`ROUND25_NOTES.md`；GCP=`GAP_CLOSURE_PLAN.md`；SEED=`SEED_AUDIT.md`；FINAL=`FINAL_VERDICT.md`；README=`README.md`；FM=`fork_more.md`；EES=`early_exit_seqlvl.md`；EESM=`early_exit_seqlvl_more.md`；EESH=`early_exit_seqlvl_hard_long.md`；EES2=`early_exit_seqlvl_harder2.md`；RL=`qwen_rl_c.md`；WK=`weak_sft_rl.md`；LAT=`qwen_latent_v3.md`；JEPA=`jepa_v3.md`；LOOP=`loop_more2.md`；LEG=`legacy_loop_replica.md`；LEGA=`legacy_loop_audit.md`；TINY=`tiny_more.md`。

---

## 0. 一页结论（先给 lead 决策用）

1. **最终状态（12:58）**：63 条中 **28 条已解决/关闭、21 条部分解决、2 条明确可执行仍缺（3-11、5-04）、12 条边界或已关闭**。之前列的 3 条“❌可执行仍缺”是 3-08、3-11、5-04；**3-08 已由 B5 关闭**，严格 ❌ 只剩 **3-11（raw h/无词表部署）** 与 **5-04（可学习 KV/GQA/逐层阈值）**，均低优先/止损项，不建议再开。**B3b short BPTT 3 seeds 12:51 落盘**（s0/s1/s2 final 17/17/13，mean 15.67，未超17、负）→ 3-04/3-09 更新：3-09 ✅（Qwen 子实验均 3 seeds/closed）；3-04 仍 ◐（error-prefix/课程/更长 chunk 未做）。D2 6000 已完成（见下）。
2. **本日新增的关键收口结果**：  
   - **5-06 harder2 墙钟已测 → 3-seed 不成立**：仅 s1（avgL 2.02）逐 B 快 **1.183/1.150/1.863×**；s0（avgL 6.27）全慢 **0.517/0.294/0.669×**；s2 混合 **1.044/0.658/1.329×**（且质量超线）；3-seed mean **B1 .915× / B32 .701× / B128 1.287×**，`all_seeds_seqlvl_faster_than_best_full=False`（三个 B 均 False）。→ **5-06 主任务（avgL 1.33）的 1.63–3.60× 不能外推到 harder2**；“质量保持+墙钟转正”仅 s1，wall 只在 avgL≈2 时出现；avgL≈6 时 FLOPs−35% 但逐层开销使墙钟反转。  
   - **B5（3-08）关闭**：B=1/T30/30 行，token **25/30、1027.682 MFLOP/decode、37.15ms/step**；P_obs **17/30、1029.525M（+0.18%，不省）、36.53ms/step**；P_nolm **757.256M（−26.45%）**、36.40ms/step、总 wall 仅 **−0.36%**；P_obs 总 wall −6.06% 只因 **663 vs 694** 步。→ 纯 latent 既不够准也不省算力/不显著省时；P_nolm 无 EOS、不能单独出答案；B=1 only。  
   - **3-12/3-13/3-14 全部 3-seed 完成**：3-12 token **92.13%±13.60**（s2 76.43% 欠拟合）、distill **99.87%±.15**、final 14.04%；3-13 `noise25_chain` **98.52%/99.26%**（非全 100%）；3-14 安静复测 B1 direct/old **.830**、B32 .833、B128 .836、full3000 **.785**、trainbench **.872（6/6 轮）**；Qwen 规模 direct=token（0% 省）为解析，Qwen 实测未做。  
   - **D4（1-02）18/18 完成，外推为负**：fixed3/6/9 峰分别锁在 K=3/6/9（.633/.590/.892），k_emb 分布内对照同峰同值（`peak_moves_under_kembctrl=false`，支持 loop 读数锁相）；random_learned/random_sin 在 K=11/12 仅 .312/.359 与 .186/.184（均未外推）；random_allk（K=1–12 in-dist 上界）1.0。  
   - **DAgger 3 seeds 负**（s0 17→17→16、s1 16→16→15、s2 13→14→15；final mean 15.33=旧 P）；**B1 full-chain 3 seeds 负**（final 17/16/15 mean **16.0**，best 17/17/15 mean 16.33；s0 17→16→17→17、s1 best17@20/final16、s2 13→15→15→15）；**B3b short BPTT 3 seeds 负**（final [17,17,13] mean **15.67**、best 同；未超17，不触发 T120）。  
   - **WEAK25 RL 1 seed**：294→**389/520=74.81%**（+18.27pp；30 13→23、120 58→86），但 fraction 15→125/165、non-fraction −15、`####` 96.7→88.3%、strict 59.6→50.2% → 分数题/answer-only 主导；**WEAK50 外部 354/520=68.08%**，未做 RL；步数曲线 50/75/100/150/200/500 = 67.88/72.12/91.73/77.12/89.62/80.96%（内部 seed0；100/500 外部同口径），非单调、100 尖峰、150 回落；300、多 seed、pass@8 未做。  
   - **A6 仍无有效消融**：三次尝试均被显存门禁停；none s0 仅前 5 步（无 ckpt/无 520 eval），kl s0 0 步；T3 KL≈.001–.002、clip .09–.10% 仅作描述。**D2 6000 完成（12:53；3 seeds）**：**deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000**（p=12/6000，FLOPs 139.30M 同）；loop_all 3/3 1.0、loop_mid 3/3 ≥.997；deep 仍欠拟合（.858）→ **p=12/6000 下 loop 变体显著优于 deep，但 deep 未收敛，不能作等收敛优劣结论**（与 p=8 的 D10 deep 1.0/loop_mid .963/loop_all .858 相反，是任务/深度依赖）。  
3. **是否还补实验**：按现有证据，**没有值得再开的“最后 1–2 项”**；所有在途已落盘，剩余时间只做文本对账即可。若一定要补一个便宜/干净的：**1-01 的 R9 replica**（约 5–7min，使 9/10→10/10；不补原权重缺失，价值有限）；其余“仍可执行未做”清单见 §5，均为低价值/高成本/新研究，不建议再开 GPU。  
4. **仍存在的报告冲突（12:52–12:56 最后一批已大量修复）**：已修——FINAL §8.2/8.3、NEG:50、README:20（D4/D2）、R25R §8、`qwen_latent_v3` B1/short BPTT 摘要、`loop_more2` D4 §3b、6-02、F1/F4/F3/tiny/WEAK 表。**剩余只需文本小修**：① **FINAL** :153/:154 仍引用不存在的 **§8.4**；② **NEG** :41 仍写“rank128/shared/gateft10 待补”（:50 已修）；③ **SEED_AUDIT** :100–:113 仍是 12:03 前快照（DAgger s2“?”、B1 仅 seed0、D4 进行中、tiny 3-13 seed0、F3 待补）——**这是最需要重生成的表**；④ **README** :16 仍写 A6“最小 1 seed 待定”（实际无有效结果）、:16 曲线标“外部520”但 50/75/150/200 为内部（:20 D4/D2 已修）；⑤ **ROUND25_REPORT** :11 的 #3 摘要仍只写 B1 seed0（:87/§8 已 3 seeds）；⑥ **early_exit_seqlvl_harder2.md** :5/:44/:130 仍写“无墙钟/未跑 bench”，与 §4B 实测矛盾；⑦ **qwen_rl_c** :7 顶行仍用内部 477/485/418（表与事实为外部 477/487/416）。详见 §3。

---

## 1. GAP 63 条 R25 收口总表

状态：✅已解决/已关闭；◐部分解决（含剩余边界或未落盘）；❌仍缺（可执行但未做）；⛔边界/已明确关闭/范围外。“R25 证据”优先引用 R25 分报告；R24 已做的写 R24。

| ID | GAP 摘要 | R25 状态 | R25 证据 / 关键结果 | 仍缺 / 下一步 |
|---|---|---|---|---|
| 1-01 | 原模型“2–3 轮最好”周期未复核 | ◐ | LEG:8-18；LEGA:12-20：原 L 权重 0 个；原日志最佳 R4；replica seed0 R1–R8,R10（R9 未跑）R4–R10 平台、无 2–3 峰/周期；R6 seed0 离群未复现 | 原权重不可得→原 hidden/路由仍无法复核；R9 可补（低优先）；seed1/2 未跑（预注册未触发）；边界为主 |
| 1-02 | fixed-K 只测 K=6；未测 3/9、K>10 | ✅ | **D4 18/18 完成（12:26；`loop_extrap_summary.json`）**：fixed3/6/9 峰 K=3/6/9（.633/.590/.892，3 seeds）；k_emb(trainK) ctrl 同峰同值（`peak_moves_under_kembctrl=false`）→ 支持 loop 读数锁相；random_learned K11/12 .312/.359、random_sin .186/.184（均外推失败）；random_allk（K1–12 in-dist 上界）1.0；训练K复现 maxdiff=0 | 已收口为负外推；K>10 只对 all-K 训练成立；不再补；报告需补 D4 结果（R25R/FINAL/README/SEED 仍写进行中） |
| 1-03 | random-K 短 K 欠拟合；未测 learned step-emb/课程 | ✅ | GCP:15：learned step-emb 3 seeds 负（K1–3 Δmean −.0439；K≥6 饱和）；R24 已收口 | 无（课程学习未做，但已明确低优先；不再列主欠账） |
| 1-04 | 自适应 halt 未实现、未测省时 | ✅ | LOOP:116-183；R25R:51：standard 不能早停；anytime conf/.9513、head/.9507、stab/.9497；仅 stab mean .875× always_K 且逐 seed 只 s0 全过；conf/head wall≈always_K；相对 full10 省 28–37% | 无核心实验缺口；D6 compile/更优 halt 属新研究/边界；结论“省圈≠省时” |
| 1-05 | #1b 无 FLOPs/墙钟/真实模型 | ⛔ | 仍未在真实 loop/语言任务复现；D3 仅相对 wall；无真实规模 | 边界，不做；不得外推 |
| 1-06 | 原 #1 记忆型/无 KV 增长等；旧仿射作废 | ⛔ | 原边界未变；旧 p=13/p=11 永久作废 | 边界，不重做旧仿射 |
| 2-01 | 路由只有“全 K≥2 冻结 loop1”一个干预 | ✅ | GCP:17：R24 已补 8 条件（freeze2_only .9989、freeze2_k2_readout 1.0000、random_from2 .9177、random_all .6966、fixed 等） | 无 |
| 2-02 | top-k/专家数/aux 敏感性未测 | ✅ | LOOP:206-234；R25R:52：D5 18/18；E4 top1 gap +.0525≈top2 .0523；E2 +.0121；E8 +.0791；aux0 +.0436、aux10 +.0491；方向 5/7 稳健 | 无；E2/aux 不稳健/非单调已披露，toy 不得外推 |
| 2-03 | 正式因果 mediation 未做（仅 9 transition 相关） | ◐ | LOOP:279-295：**结构 mediation 已做**：100% gap 落在 M=1（M=0 gain=0）；churn–gain Spearman 仅 .05–.13；forced-only-correct=0；明确“非随机化因果” | 仍无**随机化/干预式因果 mediation**（新研究/新预注册；不是收口必需）；不要写“逐样本因果” |
| 2-04 | 路由 FLOPs/墙钟/显存未实测；top-2≈2× top-1 | ✅ | LOOP:259-277：CPU FlopCounter 实测**top1=top2=54.19M**（该实现先算全部 E 个专家）；E2 34.49M、E8 93.58M；params 同；无 GPU 墙钟/显存 | GPU wall/mem 未测但低价值；“top-2 是 2× top-1”解析假设被实现实测纠正（详见 §3.1）；不称便宜 |
| 2-05 | 记忆型 toy/OOD/无下游/不能解释真实振荡 | ⛔ | LOOP:222 test OOD ≈.12–.15；toy | 边界，不补 |
| 3-01 | Qwen 纯 latent 未过 >17/30；需新接口/训练法 | ◐ | LAT:121-166；R25R:11；FINAL:154：SS-ft T30 18/17/16=17.0（严格 `>17.0` 未过）；T120 exploratory 73/73/69=70.33（>67 但<77/85）；SS-scratch 15.67；full-chain P+LoRA 17→16→17→17；ensemble 69/120；P_rev 10.33 | 仍**没有方法严格过 17 或追平 token 25/30/85/120**；更强纯 latent 新方法（门控/双流/更大 LoRA/RL）未做=new research；不写不可行 |
| 3-02 | 暴露偏差：未测 scheduled sampling/EMA/初值等 | ◐ | LAT:121-134；R25R:11：SS-ft 每 seed 高于 P（18/17/16）、T120 70.33；SS-scratch 负；full-chain P+LoRA负；R24 EMA/P_rev/ensemble负 | SS-ft 是最接近正信号但未过严格门槛；P 初值/identity residual/尺度/双流门控等未系统做；不称确认超越 |
| 3-03 | DAgger 仅 2 轮/单 seed/30 test | ✅ | **DAgger 3 seeds 完成（12:04）**：s0 17→17→16、s1 16→16→15、s2 13→14→15；final **15.33**（=旧 P 15.33）、best per-seed mean 16.0；未超17、不触发 T120；teacher-val MSE/cos 单调改善但 T30 不升 → 负 | 已收口（负）；“embedding 拟合变好≠下游正确率”；不再扩超参 |
| 3-04 | 短段 BPTT 超参范围窄；未试错误前缀/更长/P+LoRA | ◐ | B1 full-chain P+LoRA 3 seeds 已完成；**B3b short BPTT 3 seeds 完成（12:51；`qwen_latent_v3_shortbptt_30.json`）**：final [17,17,13] mean **15.67**、best 同，未超17；error-prefix/课程/更长 chunk/val 早停未做 | 本轮子实验已做完；仅剩 error-prefix/课程等低优先/新实验；不建议再扩 |
| 3-05 | full-chain 仅 1 组超参 P-only；P+LoRA 未试 | ✅ | **B1 full-chain P+LoRA 3 seeds 完成（12:34；`fullbptt_lora_s12_30.json`）**：s0 17→16→17→17（final 17/best 17）；s1 best 17@20/final 16；s2 13→15→15→15（best/final 15）；3-seed final **17/16/15 mean 16.0**、best 17/17/15 mean 16.33 → **未超 17，负**；无 T120 | 已收口（负）；不再扫参/不再补 seed |
| 3-06 | hybrid 仅推理/controls 不全/未用 hybrid 目标训 P | ⛔ | FINAL:101；SEED:41：外评明确收掉、不做新 hybrid；R25 未重开 | 已关闭；保留诊断/折中记录，不补 |
| 3-07 | #3c 判据应为纯 latent >17，不重开 hybrid | ✅ | SEED:41；FINAL:101；R25 SS-ft T30 17.0 不>17、T120 70.33 exploratory；无新 hybrid | 保持判据/关闭；后续只走 3-01 新方法 |
| 3-08 | Qwen 端 FLOPs/墙钟/生成成本未实测 | ✅ | **B5 完成（12:13–12:19 独占；`qwen_latent_v3_cost.json`）**：token 25/30、694 步、**1027.682 MFLOP/decode、37.15ms/step、总 25781.5ms**；P_obs 17/30、663 步、**1029.525M（+0.18%，不省）、36.53ms/step、总 24219.0ms（−6.06% 仅因步数少）**；P_nolm 663 步、**757.256M（−26.45%）**、36.40ms/step、总 wall **−0.36%**、无 EOS/不能单独出答案；peak 3.22/3.24/3.24GB；B=1 only | 关闭；纯 latent 不省 FLOPs/不显著省时且质量 17<25；B>1/其他模型为边界 |
| 3-09 | Qwen 子实验 seed：DAgger/BPTT/full-chain/hybrid 单 seed | ✅ | **全部 3 seeds/关闭**：DAgger 3（mean 15.33）、SS-ft/scratch 3、B1 full-chain 3（mean 16.0）、**short BPTT 3（mean 15.67）**、tiny 3-12/13/14 3；hybrid 单 P 已关闭 | 已收口；均为负/临界，无 >17；不再补 |
| 3-10 | 单 Qwen/MAWPS/30–120 子集；无 GSM8K/大模型/全参 | ⛔ | R25 A2 增 SVAMP/MultiArith 零样本评测，但无显著正向迁移；仍无大模型/全参/GSM8K | 边界；不扩为通用推理宣称 |
| 3-11 | raw h 变体/真正无词表部署未测 | ❌低 | 未做；B5 也没测；P/hybrid 仍用 lm_head 观测/解码 | 可执行低优先（h 变体/部署）；不影响主结论；不建议最后补 |
| 3-12 | tiny 仅追踪/3×1；无更长链/2×2/多任务/记忆基线 | ◐ | **3 seeds 已完成（11:52 落盘，`tiny_more_312.json` 31.4KB）**：T=8 长链 token 答案 **92.13%±13.60**（1.0/.9997/**.7643**）、latent_distill **99.87%±.15**（1.0/.9970/.9990，state 99.96%）、latent_final **14.04%±.93**≈chance；train-in≈test（token gap +.22pp、distill +.03pp）→ 非记忆；**distill 均值高于 token 因 s2 token 欠拟合（76.4%）**；Qwen 解析 T=8 省 59.6% | 3-seed/长链/记忆基线已补；**不能写 token 100%/distill 100% 的 3-seed**；2×2/多任务/长度外推未做（新实验，低优先）；3×1 memory baseline 脚本未跑（可选）；结论需改“distill 追平/高于不稳定 token，非二者 100%” |
| 3-13 | 未测噪声/错误 CoT、self-generated、RL | ◐ | TINY:64-105 + `tiny_more_313.json`（3 seeds 完成）：gold 99.96%、noise10 100%、noise25 100% 答案/state 99.20%；`noise25_chain` 3-seed答案 **98.52%**、state 99.26%（s2 95.6%）；weak teacher 学生 24.4%（s0 18.9/s1 19.5/s2 34.8）；selfgen_mid 36.8% | 噪声/自生成已 3-seed；**未做 RL 蒸馏**；弱教师质量不稳定、缺稳定中等质量点；正文仍写“100%”与 3-seed 98.52% 冲突（§3.1）；训练成本/模型小边界 |
| 3-14 | tiny 多一个反馈步未优化；无实测 tiny 墙钟 | ✅ | **3 seeds + 安静短槽复测完成（12:10–12:12）**：quality direct .9999≈old .9996；**安静 B1 direct/old .830（3.331/4.012ms）、B32 .833、B128 .836、full3000 .785**；**trainbench .872（6/6 轮 direct<old，省12.8%）**；共享 .905 仅对照；FLOPs .810；**Qwen 解析 direct=token（0%省）**、Qwen 实测未做；mul 基线未做 | 关闭（tiny）；Qwen 规模 direct 实测/无 cache 假设属边界；mul 为可选未做 |
| 3-15 | 文件清单不一致/缺 BPTT 权重 | ✅ | GCP:25：R24 已修 qwen_latent_bptt/hybrid/VALIDATION_PLAN 的 `.pt` 声明；仍无权重但已注明 | 文档对账完成；权重缺失是保留边界（不重跑全部负实验） |
| 4-01 | 异步/并行墙钟未测；FLOPs 仅解析 | ✅ | R24 fork_async 完成；R25 FM:9-18,76-125：F1 给 full 同 batch-3+compile 后**best full 在 B1/32/128/512 全快于 best LoRA（1.25–1.72×）**；stream 无收益；R24 “LoRA 快 10–23%”被推翻；F4 异构只 TTFB 0.35–0.48×、总 wall 不如 R6 | 核心已解决；**结论反转**须覆盖旧稿（§3.1）；无 async 再补；F5 多请求/排队未做=新研究/边界 |
| 4-02 | 行动仅 post-hoc 阈值；无非对称 loss/ECE/效用 | ✅ | R24 ECE/gate；R25 FM:15-18,136-199：F2 纯 expected-cost 坍缩永远弃权；CE 锚定后 almost never abstain，full r5 cost .0869 vs 阈值 .0637（+36.5%）、r10 .1044 vs .0902（+15.8%）；lora r5 .0097 vs .0010、r10 .0256（~20×）；gateft10 6/6：lora mean cost ~.0022 vs cal .0013、full mean .150 vs .0902 → 负 | 机制已补测为**负**；“真实动作/真实非对称代价/序列决策”仍为代理边界，不硬做；不称“训练出更保守行动” |
| 4-03 | full 3-seed 基线复测 | ✅ | FM:14,229-230；R25R:9：full R6 macro .9916/think .9906、R8 .9967/.9979；LoRA .9995/.9983；同档/略高，不能称严格更优 | 无 |
| 4-04 | 只 R6/R8/rank16；未测 R4/5/7、per-branch LN、rank8/32、adapter+LoRA、位置消融、每层路由 | ◐ | FM:19-24,201-243：33/33 完成：r8 .9991/.9990、r32 .9984/.9993 同档；adapter+LoRA 无增益；**per-branch LN 负**（R6 macro .9842 vs .9995）；R4 .9894 欠拟合、R5 .9978、R7 .9994；R6 合理 | 仍未做 **LoRA 位置消融、每层路由**（可选）；F5 多请求/F4更多异构配置为边界；gateft10 已做（4-02） |
| 4-05 | rank64/128 2 seeds、shared 1 seed | ✅ | FM:19,225-243：rank128 补至 **3 seeds**：R6 think .9493±.0295/macro .9831±.0098；R8 .9676±.0347/.9892±.0116；仍低于 full；shared 3 seeds：R6 think .9050±.0060/macro .9683±.0020；R8 .8889±.0216/.9630±.0072；旧配方 act=v0 不可与 #4d 横比 | 补 seed 完成；结论“rank128 缩小差距但不稳/不能追平；shared 显著低”成立；文档更新滞后（§3.1） |
| 4-06 | 合成 toy/粗 act/单卡/未与 #3/#5 组合 | ⛔ | FM:303-311；F4 仅单配置；无真实模型/长序列；单 GPU 非分布式 | 边界；不补 |
| 5-01 | 未写专用 fused/sparse kernel + CUDA graph；止损 | ◐ | R25R:36-40；R24 C1–C4：Triton 融合 MLP 修复 8/8 正确，但 B128 +15.5% 慢；31.6M 4800 步 full .679 未收敛；reduce-overhead+CUDA graph 绕过成功，full RO 最快，**active RO 无收益**（best active/best full .257×/.272×）；手写 full graph .0631/.0452 慢于 RO；full RO 最快 | 完整 fused/sparse Triton/CUDA kernel 仍未写，按止损线不再投入；31.6M 未收敛、E3/Triton 负结果保持；属更大工程/边界 |
| 5-02 | 真实 LLM/长生成/KV-cache 未测 | ⛔ | EESH/EES 只 toy 7.94M/T64；31.6M 也 toy；teacher-forced 全位置 | 边界；不硬做；不外推 LLM |
| 5-03 | 阈值未校准/ECE | ✅ | R24 E4 val-T ECE≤.001；R25 EES:67-70/ECE raw .00292→.000154；harder2 ECE 已报；不改变质量结论 | 无；阈值只在 val；harder2 `val-τ` 已用 |
| 5-04 | 可学习 KV/GQA/MQA/逐层阈值未测 | ❌低 | R25 未做（focus seq-level）；止损后不建议；仍只有零参数 proj+全局阈值 | 可执行但**不建议**（token-level 止损；若重启需新机制/独占） |
| 5-05 | 旧 #5b/c 2 seeds；compile/生成口径 | ✅ | SEED:89-90：5-06 3 seeds；C4 3 seeds；#5d 3 seeds；旧 #5b/c 2 seed 仍保留披露；C4 full RO 3 seeds；未回填旧 2 seed | 无需回填；compile 只测推理前向/B64/128；不外推 |
| 5-06 | 序列级/批级早退未试；未与 #4/#3 组合 | ✅ | **主任务 3 seeds 正**：loss +.123pp、avgL 1.33、FLOPs −80–90%、wall B1 1.63×/B32 1.84×/B128 3.60×（3/3）；EESM 鲁棒性保持；**harder2 质量 2/3 过**（avgL 3.61、FLOPs −63%；s2 +.577 超线）；**墙钟已测（12:08–12:09 独占；`early_exit_seqlvl_harder2_bench.json`）**：仅 s1 1.183/1.150/1.863×，s0 0.517/0.294/0.669×，s2 1.044/0.658/1.329×；mean B1 .915/B32 .701/B128 1.287，all>1=False | 已收口为**边界**：主任务正、harder2 质量2/3且墙钟仅1/3；不宣称 3-seed 外推；未与#4/#3组合、真实LLM/生成=边界；不再补 wall |
| 5-07 | FLOPs 只计 matmul；full_fast 不算 exit heads | ⛔ | EES:138-145；R24 口径未变；seqlvl FLOPs 不计 elementwise/norm/softmax/exit 统计；full_fast 公平基线 | 只披露口径；不补实验 |
| 6-01 | 压缩端到端 FLOPs/墙钟未测；总计算未对齐 | ✅ | GCP:19；README:66-77；R25 JEPA:269-287/318：learned c6 .233× none、perceiver2 c6 .417×；wall learned c6 B1 .95×、B32/128 1.02–1.04×，perceiver2 1.5–1.8× 慢；JEPA 总 FLOPs pre+ft 16.21T vs sup_long 11.94T，K*≈1.7 但 acc 无优势；E2 纯训练峰值修正 | 无核心欠账；结论负/边界（FLOPs 降≠wall 降；JEPA 无净收益） |
| 6-02 | 自适应压缩/生成下游未做 | ◐ | **R25 新完成**：`jepa_adaptive_prereg.md` 11:34、`jepa_adaptive.md` 11:49：entropy triage；entropy+c6_sup_long：test **1.0000±0**、rerun 9.16%、honest **7.666M**（−11.1% vs c6 8.619M）→ **P1 PASS（mean-level）**；c6_jepa_ft：.9996、rerun 8.73%、7.630M，P2 PASS；固定 5% 预算 3 seeds 均 1.0000、7.289M（−15.4%，descriptive）；seed0 val-τ rerun 25.7%、honest **9.095M>8.619**（2/3 seeds省）；predictor-MSE 诊断负（AUROC .538/.598；额外 11.78M、总≥18.66M）；**无 wall、无生成下游** | **自适应分类 triage 已做（mean-level 正 pilot，per-seed seed0 不省）；无 wall/生成下游**；新 pilot/边界；不称稳健通用 |
| 6-03 | 更强压缩器（多层/残差/VQ）未做；c9 弱 | ◐ | JEPA:123-168/312-319；R25R:13：perceiver3 c6/c9 1.000（+21% params；只更快不更强）；values4/pred1/pre1500 最终无正贡献；JEPA c9 .9938 vs sup_long .9994；frozen .581；3-hop perceiver2 .920（learned 1.0）；4800 .914 未救回 | 多层 perceiver 已补；VQ/residual/query init/温度/ema decay/pretrain sweep 仍未做（低优先）；c9/3-hop 仍弱；非收口必需 |
| 6-04 | 真 JEPA（teacher/多块 mask/完整 schedule）未做 | ◐ | JEPA:78-80,310-330；R25R:13：JEPA-v2/EMA/values4/pred1/pre1500/c9/3-hop 已多代理；最终无净收益；仍称“简化代理”，未用真实 teacher/I-JEPA 多块 mask；未做更接近 I-JEPA target/predictor 变体 | 真 JEPA 目标=新研究/新预注册（可在 2-hop 做 teacher-student+多块 mask，但非收口必需）；不得据现有负结果否定 JEPA，也不得称支持 |
| 6-05 | 真实语言/图像/多模态前端未测 | ⛔ | JEPA:320-326；仍 toy 2-hop/3-hop；3-hop 只是合成；真实多模态未做 | 边界/范围外；不硬做 |
| 6-06 | sup_long 3600；c6 seed0 .638 未收敛；算力未对齐 | ◐ | JEPA:53,80：sup_long 3 seeds .638/.996/.949；c6 高方差；R25 perceiver3 3 seeds c6/c9 1.0（略缓解容量担忧）；pre+sup=3300 vs sup_long 3600 未严格对齐；learned c6 .9993 仍优 | 原 perceiver c6 第4/5 seed / 更长 sup_long 未做（低优先）；perceiver3 已证明更强架构 3 seeds 1.0；不阻塞 |
| 7-01 | 训练池 5–8、reward 饱和、20步；未试 300–520 大池/30–60 mixed | ✅ | R25 T3：mine_n=300 只 mixed=8；**A5 全 train mine_n=1074 只 mixed=12**（all_right 1055、all_wrong 7；11:40 JSON/log），<20 → 未启 T3b；`qwen_rl_c.md:7,562` 已写入；`qwen_rl_c_t3b_decision.json` t3b_run=false | “30–60 mixed”在现有 SFT/G4/采样下不可达（上限 12）；T3b 未跑（不满足门槛）；扩池不是主要瓶颈（SFT 强/饱和）；A5 全扫 3259s，mixed=1.12% |
| 7-02 | 全 520/120 pass@k/p 校正未做 | ✅ | RL:169-265,283-328；R25R:10/57-59；README:16：A1 精确顺序全 520（T2 421→435/438/447；T3 445/435/427）；A3 T3 batched 442/432/427；120 pass@8 .792→.858/.875/.883（T2）；Holm/McNemar/CI 已算 | 全 520/pass@k 已补；T3 未超 T2；WEAK100 的 120 pass@8 未跑（新 RL 基线，可做但不改主结论）；500 base 增益主要分数题 |
| 7-03 | 无 KL/PPO clip/value；未调；漂移 | ◐ | T3 KL β=.05+clip .2：KL≈0/clip .09–.10%/reward 3–5步饱和，T3 低于 T2；**A6 三次被显存门禁停、不再重跑**：none s0 仅前5步（无 .pt/无520 eval）、kl s0 0步；无消融数字；WEAK100 RL kl0 | A6 未完成（显存边界，非模型失败）；先验低；不建议再补；仅能描述 T3 动态 KL3≈.001–.002、clip .09–.10% |
| 7-04 | 过程忠实度/可读性未评估 | ◐ | RL:354-383/450-472；WK:196-205/265-271：T9 strict 520 T2 73.08→72.88–73.08（不升）；T3 74.04/72.88/72.31；first-eq 升；A7 分型增益几乎全在分数/除法；WEAK100 s1 strict 82.12% 被 55 条极简 `a/b` 无 #### 抬高；无人工/LLM 过程评估 | 只补了**符号代理**，结论“不忠实”；正式过程/人工评估未做（新评测工作，可做但非收口必需）；不得把 first-eq/strict 当忠实推理 |
| 7-05 | 对抗性 hacking 未测 | ◐ | RL:474-488；R25R:60：A4 30 行：clean base 25/T2 26/T3 25.67；hint_wrong 17→19/19/18.67；fake_answer 12→14.33/15.67；copy fake base 36.7%→T2 42.2%/T3 32.2%；全部 n=30 不显著；**WEAK100 RL s1 56/520 缺 ####、55 条 5-token 极简分数（correct）** | 仅 30 行 pilot，不够鲁棒性基准；脆弱性仍在；s1 格式退化是 exact-match/无格式奖励真实风险；更大对抗/格式修复=新实验；**可补一个 s1 格式回归小评估**，但非收口核心 |
| 7-06 | 仅 MAWPS；未迁移 SVAMP/MultiArith；无多 base | ✅ | RL:328-353；R25R:59：A2 7 adapters，SVAMP le64 T2 +0.46pp（2/3 正）、T3 +0.93pp（3/3正）均 p>.05；MultiArith T2 −0.74pp、T3 −1.11pp（0/3 正，标签退化但不显著）；24 组 raw p≥.125、Holm=1；无显著正向迁移 | 已做零样本迁移评测；迁移训练/多 base 未做，属新实验/边界；不得称泛化 |
| 7-07 | 更弱 SFT/direct answer 留 headroom 未试；MAWPS 近天花板 | ◐ | WEAK100：base 477/487/416 → RL 495/493/478（93.97%，+5.51pp，3/3，sd 1.79）；fraction 全 164/165、s1 格式退化；**WEAK25 RL 1 seed 294→389/520=74.81%（+18.27pp；30 13→23、120 58→86）**，但 fraction 15→125、non-fraction −15、`####` 96.7→88.3%、strict −9.4pp；**WEAK50 外部 354/520=68.08%**，未做 RL；曲线 25/50/75/100/150/200/500 = 56.2/67.9/72.1/91.7/77.1/89.6/80.8%（内部 seed0；非单调，100尖峰/150回落），300未跑 | 仍 ◐：WEAK50 RL 未做；WEAK25/曲线仅1 seed；200多seed/300/pass@8 未做；`weak_sft_rl.md` 已无占位符；WEAK25/低绝对分数、answer-only 主导；不再补新 RL |
| 7-08 | seed2 0/8 错题待查 | ✅ | R25 A7（RL:471）：旧 30 行子集 idx4=`713/29`、idx11=`552/7`（均为 division，g0/g1/g2 全错）；520 test idx4=`12*37`、idx11=`162+77`（不同题，勿混） | 已核清；不需再做 |
| 7-09 | 首轮 RL 1 seed；无多 SFT seed | ⛔ | SEED:30/45/47；首轮仅探索；#7b/WEAK100 3 seeds 真实；多 SFT seed 仅 md 旧记录 | 已关闭；不回填首轮；多 base 为边界 |
| 8-01 | 非饱和更大/更难任务；variable-depth/p12 未收敛 | ◐ | R24 variable-depth / R25 D10 3 seeds 全 1.0（非饱和 deep 领先）；D2 p12/6000 **3 seeds 完成（12:53）**：**deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000**；与 p=8 D10（deep 1.0、loop_mid .963、loop_all .858）相反；deep 仍欠拟合 | 结果已落盘：p=12/6000 下 loop_all/loop_mid 显著优于 deep，但 deep 未收敛，不能作等收敛优劣结论；p12 非饱和/任务依赖边界；不再补（6000+更长/其他 p 属新任务） |
| 8-02 | toy compile/融合未测；真实 Qwen loop 未训 | ✅ | GCP:22；README:31/56-64：R24 `lvd_compile_mem` 完成，所有 variant 1.44–2.30×；compile 后 loop 相对 deep −4%~+4% 无一致优势；D10 compile/D6 未做；真实 Qwen loop 未训（新资产） | toy compile 已解决；D10/vardepth compile 未做（可选边界）；真实 Qwen loop 不做 |
| 8-03 | 推理峰值显存未测 | ✅ | GCP:23；README:31：B128 D6 deep 32.13→loop_mid 29.34/loop_all 26.70MB；D8 34.77→29.34/26.70MB（−8.7%/−16.9%、−15.6%/−23.2%）；仅形状级随机模型 | 已测；只需用 seed/训练权重复核（低优先可选）；不改变“只省参数/小幅显存” |
| 8-04 | 无真实 Qwen/语言；d128/单 GPU；旧 ckpt 不可混用 | ⛔ | LOOP:5,80-115 仍 p=8 toy；R25 D10；无 Qwen loop | 边界；不硬做 |
| 8-05 | D8 顺序计时偏差；训练步计时受 GPU 影响 | ✅ | R24/FINAL:46；LOOP:128：D3 旧 sequential active-set 有 off-by-one 已修、改 round-robin interleaved；旧 D3 顺序计时作废；训练耗时以完整训练为准 | 口径已修；**引用旧 D3 sequential 数字=错**；其他不变 |
| X-01 | 无路线真实规模更便宜；新机制门禁 | ◐ | R25R:6-15；FINAL:143-175：seq-level 是 toy 首个 wall 正结果；但真实 LLM/多模态/规模未证；F1 反转；RL/压缩不改经济性；`GAP_CLOSURE_PLAN` 称 “已补”，但 X-01 的“新机制/真实规模”仍未成立 | R25 是证据加固，不是新机制；继续任何高成本实验前仍需 X-01 预注册门禁；真规模=边界 |
| X-02 | 报告/目录/文件清单/对账 | ◐ | 上午 C1–C8 多数已修（F1/F4/tiny/F3/WEAK 表/6-02/loop_more2 D4/qwen_latent B1 表）；**仍有残留**：FINAL §8.2/8.3+悬空§8.4、NEG:41/:50、SEED:100–:113、README:20(D4/D2)/:16(A6/曲线口径)、R25R:11/:97–:98、harder2 :5/:44/:130“无墙钟”、qwen_rl_c:7内部数、qwen_latent:145/:150/:182 | 见 §3；收口前做纯文本对账（无需 GPU），尤其 FINAL/NEG/SEED/README/harder2/qwen_rl_c/qwen_latent/R25R |
| X-03 | 子实验 seed 总数/不能称每项≥3 | ◐ | 新完成：D4 3 seeds、D2 6000 3 seeds、DAgger 3、B1 fullchain 3、short BPTT 3、tiny 3-12/13/14 3、WEAK100 3+RL 3；仍单 seed/未做：WEAK25 RL/曲线、WEAK50 RL、replica R9 缺、A6 无、6-02 seed0 不省、3-11/5-04 未做 | 不能用“全 3 seeds”概括；见 §4；收尾无需再等 |
| X-04 | AGI/真实多模态/全参/独立复现边界 | ⛔ | FINAL:141/172-175；R25R:87-89；R25R 首行；原范围未变 | 不硬做；口径统一 |

---

## 2. 重点项细审（lead 点名的 3-12/13/14、4-02/04/05、5-06、6-02/04/05、7-07、8-01..05、2-03/2-04、1-04 等）

### 2.1 #1：1-01（原模型）、1-02（K>10）、1-04（halt）

- **1-01（部分）**：LEGA:12-20 说明原 L 系列权重 **0 个**（57 tags 存在、磁盘 ckpt_L0* = 0）；原日志 3 seeds 最终最佳是 **R4=1.5137**，R6 的 1.5341±.0405 是 seed0 离群（1.5801 vs s1/s2 1.5040/1.5181）；9000 步 R6≈R4。R25 replica（LEG:8-18）用 lowmem-ga2（micro16×accum2、dropout=0，R1 复现 Δ4e-5）跑出 **R1–R8、R10（9/10；R9 缺）**：1.55656/1.52744/1.51629/1.51276/1.51129/1.51455/1.51367/1.51169/1.51092；**R4–R10 平台（极差 .0036），名义最优 R10，无 2–3 峰，无 R>3 退化**；readout 最好轮=R（R≥4 的 6 个模型均无 r=2/3 峰），hidden lag 平滑、period2/3 excess 全负。**仍缺**：原权重（无法验证原 hidden/路由，L0 本身 dense 无路由）；only seed0；R9 未跑；不是原模型而是 replica。**R9 可补（约 5–7min，低优先）；补 seed1/2 属新预算，预注册未触发；原权重缺失为边界**。不能写“已复核原模型权重”。
- **1-02（已解决：D4 18/18 完成，外推为负）**：fixed-K=3/6/9 的 3-seed 主结果 R24 已完成；R25 D4（`loop_extrap_summary.json` 12:26；18/18 runs）补齐 K=11/12。**fixed3/6/9 峰值分别锁在训练 K=3/6/9**（.633/.590/.892，3 seeds；训练 K 处与 R24 复现 maxdiff=0）；用 k_emb(trainK) 替代 K 输入后峰位/峰值为同值（`peak_moves_under_kembctrl=false`）→ **支持 loop 读数锁相，不是 k_emb OOD 制造的峰**。**random_learned（K1–10 训练）在 K11/12 = .312/.359**；**random_sin 同样定义在 11/12 但 = .186/.184**；两者均远低于 K6–10 的 .96–1.0 → **未外推**（`extrap_ok=false`）；**random_allk（K1–12 in-dist 上界）=1.0** 只说明“见过更多 K”可以，而不是外推能力。→ 结论：K>10 外推失败，主要瓶颈是额外 readout cycle/K 分布，而非仅 k_emb；此前的 phase-lock 解释成立。**不再补**（更长 K/新任务属边界/新预注册）。
- **1-04（已解决/边界）**：D3（LOOP:116-183）完成 6/6：原 `standard` 不能早停（B 上全 valid=False；test acc .50–.69）；`anytime` 三种判据 acc≈.950–.951（full10 .953）、mean loops 3.95–4.98；相对 always_K(.798) 高 ~15pp，但预注册主判据只有 `stab` 达标（mean wall .875× always_K，且逐 seed 只有 s0 三条全过；conf .995×/head 1.009× 只差墙钟）；相对 full10 三判据 wall .626–.722×（省 28–37%）。**结论“省圈≠省时；anytime+stab 弱正、standard 不支持”**；D6 compile/优化 wall 是新研究/边界；无进一步收口必要。

### 2.2 #2：2-03 结构 mediation、2-04 FLOPs

- **2-03（部分）**：LOOP:279-295 在 18 ckpt 上做**结构 mediation 分解**：M=1（natural 路由在 loops 2..10 曾偏离 loop1）样本贡献 **100% gap**（M=0 gain=0）；forced-only-correct 每配置/seed 均 0，natural-only-correct 3–44；但 churn–gain Spearman 仅 .05–.13，且 M 是 natural 下测得，**不是随机化因果**。这比旧“9 transitions 相关”强，回答了“路由变化是否结构必要”；**仍缺真正的随机化/干预式因果 mediation**（例如随机强制某圈路由、或工具变量）；这是新研究/需新预注册，**不建议当最后 1–2 项**。写法保持“结构介导/相关”，不写逐样本因果。
- **2-04（已解决，并纠正旧口径）**：LOOP:259-277 CPU FlopCounter 实测 18 ckpt：**base_e4_top2 = top1_e4 = 54.19M FLOPs/seq，params 同 549,967**——因为 `TopKMoE.forward` 先算全部 E 个专家再 topk 加权；**top-2 相对 top-1 不省 FLOPs**。E=2 为 34.49M/352,077 params（base 的 63.6%）；E=8 为 93.58M/945,747（1.73×/1.72×）；aux0/aux10 与 base 同 FLOPs/params；CPU wall 噪声大不作结论；未测 GPU wall/mem。**这是对 GAP 2-04 的实测闭合，也是冲突源**：旧“top-2 约 2× top-1 FFN”是解析假设，在本实现被推翻（见 §3.1）。结论仍“不省算力”；GPU wall 低优先无需补。

### 2.3 #3：3-12/13/14 及 3-01/02/08

- **3-12（3 seeds 已完成；结论需改写，2×2/多任务仍未做）**：`tiny_more_312.json` 11:52 已含 3 seeds（s2 重跑完成）。T=8/7 步跟踪：token 答案 **92.13%±13.60**（per-seed 1.0/.9997/**.7643**）、latent_distill **99.87%±.15**（1.0/.9970/.9990；state **99.96%**、full-chain 99.66%）、latent_final **14.04%±.93**≈chance；train-in−test：token +.22pp、distill +.03pp、final +.72pp → 非记忆；Qwen 规模解析 T=8/Lp25：token 3.144G vs latent_old 1.269G（−59.6%）；tiny old/token 1.032×。**解读必须改**：不能再说“token 100%、distill 100% 追平”；s2 的 token 仅 76.43%、distill 99.90%，**distill 均值反而高于 token 是因 token 在 s2 欠拟合（方差 13.6pp）**，不能写成“latent 更优/蒸馏稳定 100%”。**仍缺**：2×2/多任务/长度外推（T=10/12 OOD）未做；3×1 memory baseline 脚本 `tiny_more_mul.py` 未跑（可选）；s2 欠拟合原因未查；结论仍限“T=8 该任务”。**更新 R25R:87、README:21、NEG:48、tiny_more 头部，撤掉无 seed 限定的 100%。**
- **3-13（部分；3-seed 已落盘，正文数字需改）**：TINY:64-105 + `tiny_more_313.json`（3 seeds 全部完成；JSON mtime 11:41）= gold 答案 99.96%/state 100%；noise10 答案 100%/state 100%；noise25 答案 100%/**state 99.20%**（s0 97.59，s1/s2 100）；post-hoc `noise25_chain` 3-seed答案 **98.52%**、state 99.26%、full-chain 96.96%（s0 100%/s1 99.97%/s2 95.60%）——**不是“所有 100%”**；弱教师 600 步学生 3-seed答案 **24.40%**（18.87/19.53/34.80）、state 65.70%；post-hoc 800 步 mid 学生 3-seed 36.81%（23.83/30.00/56.60）——教师质量在相变区不稳，所谓 mid 实际 17.2%链/24.8%答案（seed0），并非稳定中点。结论仍是：**i.i.d. 随机标签噪声可强去噪（非完全无损），系统性错误链会显著拖垮学生；强教师自生成可 99.97% 替代 gold**。**仍未做**：RL 蒸馏、最终答案目标噪声/课程、稳定中等质量教师；无专门机制消融；这些属新实验/边界。**正文 R25R:15、README:21、NEG:48 仍写“100%”，必须以 3-seed JSON 修正（§3.1）。**
- **3-14（已解决：3-seed + 安静复测完成）**：TINY:109-176/JSON `tiny_more_314.json` `timing_rerun`/`train_bench_rerun`（12:10–12:12，仅 1 进程，起 595/640MiB/0% util）：质量 direct .99989≈old .99956、state 全 1.0、NLL .00064 最低；**安静 B1 token 3.564 / old 4.012 / direct 3.331ms（direct/old .830，3/3 seeds direct<old）；B32 .833、B128 .836、full3000 .785**；**trainbench（6 轮×80 步交替）token 5.555 / old 21.253 / direct 18.542 ms/step → direct/old .872，6/6 轮 direct<old（省 12.8%）**；共享 .905/.914 仅对照。FlopCounter direct/old .810、direct/token .996；解析 KV-cache tiny direct=token、**Qwen direct=token（0% 省；old 省 35–54%）** → 直读是延迟/训练优化，不是 Qwen 规模算力优势。**未做**：mul 3×1 记忆基线（脚本仅 smoke）；Qwen 实测 direct 未做（属边界；B5 测的是 P_obs，不是 direct）。**关闭；不再补。**
- **3-01/02/03/04/05/08 速览（最终）**：SS-ft 仍是唯一临界正信号（T30 18/17/16=17.0 不>17；T120 70.33<77/85）；**DAgger 3 seeds 负**（final mean 15.33，best 16.0；MSE/cos 改善、T30 不升）；**B1 full-chain P+LoRA 3 seeds 负**（s0 17→16→17→17、s1 best17@20/final16、s2 13→15→15→15；3-seed final mean 16.0、best mean 16.33；未超17）；**B3b short BPTT 3 seeds 负**（12:51 完成；s0 17、s1 17、s2 13；final/best mean **15.67**；未超17、不触发 T120）；**B5 完成并关闭**（token 25/30、1027.68M、37.15ms；P_obs 17/30、1029.53M +0.18%、36.53ms；P_nolm 757.26M −26.45% 但总 wall −0.36%、无 EOS；P_obs 总 wall −6.06% 仅差在 663 vs 694 步）。**纯 latent 仍阻塞；更强新训练法/真实规模未做，不写不可行。**

### 2.4 #4：4-02/04/05，及 4-01 反转

- **4-01（已解决，但 R25 把 R24 结论推翻，必须重写）**：R24 `fork_async`/GCP:10 称 batch-3 向量化 LoRA 在 B≤128 比**串行 full** 快 10–23%；R25 FM:9-18/76-125 给 full 同 batch-3 grouped+compile 后：**best full 在 R6/R8 × B1/32/128/512 8/8 点全快于 best LoRA（R6 1.25–1.50×、R8 1.27–1.70×；总范围 1.25–1.72×）**；同层级 full_batched 比 lora_batched 快 1.23–1.37×；full_batched_compiled 比 lora_batched_compiled 快 1.25–1.70×；只有 `full_compiled`（未 batched）vs `lora_batched_compiled` 在 B≤128 LoRA 快 1.11–1.30×、B512 full 快 1.50×。→ **LoRA 只省参数（1.77M vs 2.92M；2.18M vs 3.71M），不省 wall/FLOPs**；F4 异构只 TTFB 0.35–0.48×，总 wall 不如 R6、B1 比 R8 慢 7.6%；stream 无益。**R25 结论优先于 R24/GCP/README 旧“LoRA 更快”。**
- **4-02（已解决为负；真实动作边界）**：R24 已做温度/ECE/阈值/冻结 gate/端到端 gate；R25 FM:15-18,136-199：F2 五类（4 动作+abstain）纯 expected-cost 主损失 **坍缩为永远弃权**（full 6/6 coverage 0；lora 4/6）；CE 锚定 exploratory 避免坍缩但几乎不弃权：full r5 cost .0869（vs 阈值 .0637，+36.5%；vs raw .0657/val .0660/gate .0794）、r10 .1044（vs .0902，+15.8%）；lora r5 .0097（9.7×）、r10 .0256（~20×）；macro4 不降但无收益；ECE 无改善。**gateft10（11:36 完成 6/6）**：lora mean cost≈.0022 vs 阈值 .0013（1.7×）；full mean .150 vs .0902（1.66×），仍负。→ “非对称 5 类 action loss/abstain/ECE/期望代价”这一可执行缺口已补成**负结果**；**真实动作/真实成本/序列决策仍为 proxy 边界**。不称“训练出了更保守行动”。
- **4-04（部分）**：FM:19-24,201-243 完成 **33/33**：LoRA r8 macro .9991/.9990、r32 .9984/.9993（同档，|Δ|≤.11pp）；adapter+LoRA 无增益（−.06/−.14pp，+4.6–4.9% params）；**per-branch 进 block 前 LayerNorm 显著负**（R6 macro .9842 vs .9995，−1.53pp；R8 .9811 vs .9983，−1.72pp）；深度 R4 .9894 欠拟合、R5 .9978、R6 .9995、R7 .9994（平台）；R6 合理。**仍缺**：LoRA **位置**消融、**每层路由**、其他 per-branch LN 定义（block 内 ln1/ln2 affine）；F5 多请求/更多异构配置。这些是低优先可选，不影响主判据（LoRA 达标/只省参数）。
- **4-05（已解决，补 seed 完成）**：FM:19/225-243（11:42 更新）：**rank128 补到 3 seeds**——R6 think .9493±.0295/macro .9831±.0098（逐 seed think .9833/.9307/.9340，方差大）；R8 think .9676±.0347/macro .9892±.0116；相对 adapter r16 有提升但仍低于 full（R6 think −4.6pp、R8 −2.6pp）→ “缩小差距但不稳、不能称追平”。**shared 补到 3 seeds**——R6 think .9050±.0060/macro .9683±.0020；R8 .8889±.0216/.9630±.0072；显著低于 full（think −9.0/−10.5pp）。注意：**沿用旧配方（act=v0、20k），不能与 #4d（act=think、24k）横比**。`fork_more.md:203` 旧“待补”、R25R:46、README:15、SEED:84 已过时（§3.1）；R25 主质量结论不依赖 rank128/shared。

### 2.5 #5：5-06（主任务正；harder2 质量 2/3、墙钟仅 1/3、3-seed 不成立）

- **主任务（已解决，正）**：EES:132-145：现有 `exit_scaled_s0/1/2.pt`、3 seeds、val 选 τ*（mean_conf）；test acc .99653/.99979/1.00000、loss +.347/+.021/0pp（mean +.123pp）；avgL **1.989/1.000/1.001（mean 1.330/10）**；FLOPs .201/.100/.100（−79.9%/−90.0%）；独占 wall vs best compiled full：B1 1.201/1.859/1.836×（mean 1.632）、B32 1.269/2.181/2.074×（1.841）、B128 2.594/4.534/3.675×（3.601），**3/3 seeds >1**；token active 仍 .155–.275× best full（慢 3.6–6.4×）。在线 exit-layer 一致率 1.0、logit diff≤3.8e-6。
- **鲁棒性（部分/边界）**：EESM:197-211：OOD test seed 999/777 保持（s0 loss +.402/.411pp）；T=32/48 保持；T=65–67 仅未见位置退化（ECE .012–.034→.007–.028）；T=80 pos_emb 不支持；hard 比例 ρ 重采样 avgL 上界≈2.0；hard_mean_conf 不移动退出层；s0 损失集中 22 条 layer0 退出序列（1.1%，acc .6843）。
- **更难任务（部分/边界，关键）**：harder 4 项/74.5%-hard 1600 与 12000 步仍 not_converged（full .79707/hard .72778；layer0≈full .7265/.7278，深度梯度消失）；EESH:68-79：仍不能回答“收敛+需更深”的外推。**harder2 `hard3_50`**（3 项/49.1%，1600 步，3 seeds）3/3 收敛且 3/3 layer0 有梯度（full .98886/.97505/.97299；hard .97731/.94919/.94498；layer0 hard .93446/.79198/.89917；gap 4.29/15.72/4.58pp）；seq loss **.495/.419/.577pp（2/3≤.5；mean .497 恰在门槛；s2 超线失败）**、avgL 6.269/2.018/2.530（mean 3.606）、FLOPs .646/.201/.259（mean .368，−63.2%）；OOD 2/3、high-hard top25 2/3、rest75 1/3、token active 仅 1/3 过（mean loss +.852pp）→ **部分成立/边界；强 seed 依赖、余量极薄、收益远小于原任务**。
- **harder2 墙钟（已测，结论为负/边界）**：`early_exit_seqlvl_harder2_bench.json/.log`（12:08:14–12:09:34 独占，~80s；跑前/后 380MiB/0 python；顺序 s1→s0→s2）已落盘，§4B：**仅 s1 逐 B 快**（B1 1.183×、B32 1.150×、B128 1.863×）；**s0 全慢**（0.517/0.294/0.669×；avgL 6.27、FLOPs −35% 时逐层开销 > FLOPs 收益）；**s2 混合**（1.044/0.658/1.329×，且质量 +.577pp 已超线）；**3-seed mean B1 .915× / B32 .701× / B128 1.287×；`all_seeds_seqlvl_faster_than_best_full=False`（三个 B 均 False）**。→ “质量保持+墙钟转正”仅 s1 同时满足；wall 只能在 avgL≈2 兑现，avgL≈6 反转；**原任务 1.63–3.60×不能外推到 harder2**；token active 仍 0.16–0.25×（慢）。注：`early_exit_seqlvl_harder2.md` :5/:44/:130 仍写“无墙钟/未跑 bench”，与 §4B 矛盾，需修。
- **其他未做/边界**：未与 #4/#3 组合；token 对照只 @.5、未做 token val 阈值；harder2 仅单任务/每 seed 1 模型；T>64 未训练位置；真实 LLM/生成/长序列外推不做；5-04 可学习 KV 属旧 token-level 止损，不建议。

### 2.6 #6：6-02/04/05

- **6-02（自适应分类 triage 已完成：mean-level 正 pilot；wall/生成下游未做）**：`jepa_adaptive_prereg.md`（11:34）→ `jepa_adaptive.md`（11:49 完成）；c9-only（perceiver2 c9 JEPA ft）先跑，free 的 c9 logit entropy 触发 rerun c6，val 选 τ。**主结果（test 3000，3 seeds）**：entropy+c6_sup_long：test **1.0000±0**、逐 seed 1/1/1，rerun **9.16%**（25.73/1.57/0.17%），honest two-pass **7.666M**（−11.1% vs c6 8.619M）、delta 7.037M → **P1 PASS（mean-level）**；entropy+c6_jepa_ft：test **.9996±.0008**（1.0/.9987/1.0）、rerun 8.73%、honest 7.630M → **P2 PASS**（未达 .9999；c6 jepa_ft 自身 .9989 不可达 .9999）；maxprob/margin 同量级；固定 5% rerun 预算（val 分位，descriptive）3 seeds 全 1.0000、平均 **7.289M（−15.4%）**，优于 val-追平规则；oracle 6.931M。**种子异质**：seed0（c9 .9853、44/3000 错、entropy AUROC .994 但 precision 5.7%）val-τ 需 rerun 25.7% → honest **9.095M > 8.619**（该 seed 不省）；seed1 7.012M/seed2 6.892M → **2/3 seeds honest 省**；固定 5% 预算下 seed0 也 1.0/7.29M。**predictor-MSE 诊断负**：AUROC val/test .538/.598；额外 5.890M/pattern（K=2→11.78M），总≥18.66M≈2.2×c6；仅弱信号+成本不可行，不进入主方案。**边界**：small 2-hop 分类、3 seeds、无 wall（tiny eager FLOPs 未必转墙钟）、无生成下游；固定 5% 是 descriptive 非主选 τ。**不能写“所有 seed 都省/6-02 已通用解决”。**
- **6-04（部分，仍为简化代理）**：JEPA:78-80/322-324 自认“非完整 I-JEPA/真实 teacher”；R25 只扩了 values4 mask、predictor depth1、pre1500、JEPA c9、3-hop 4800——**仍无真实 teacher network、无多块 mask、无完整 EMA schedule、无更接近 I-JEPA 的 target/predictor 变体**；c6 最终无正收益（|diff|≤.02；均 ceiling）；c9 JEPA 无优势、frozen .581 fail；3-hop 只有 learned c6=1.0；4800 未救回；break-even K*≈1.7 但无 acc 优势。**6-04 真目标未做=新研究/新预注册，不建议最后 rush；不否定 JEPA。**
- **6-05（边界，未解决也不应解决）**：仍 toy 2-hop/3-hop 合成查表、18 tokens、8-pair、d128、3 seeds；无真实语言/图像/视频/音频、无多模态前端、无真实 I-JEPA；`FINAL:168` 仍写“6-02/6-04 未做”（其中 6-02 已完成分类 pilot，是残留冲突），6-05 范围外。**不得声称验证多模态/JEPA。**
- **6-03/6-06 补记**：perceiver3（3 seeds c6/c9 1.0）只更快不更强（+21.3% params）；values4/pred1/pre1500最终无正贡献（pred1 早期 +5.87pp/−11.3% FLOPs、pre1500 +1.65pp/−31.6% FLOPs，仍无净效率）；**VQ/残差/多 query 初始化/温度/ema 衰减/预训练步数扫描未做**（低优先）；sup_long 仍 3 seeds/3600，seed0 .638 未复跑（perceiver3 3 seeds 1.0 已弱化其重要性）；pre+sup 3300 vs sup_long 3600 仍未严格对齐。

### 2.7 #7：7-07、7-01/03/05

- **7-07（部分；WEAK100 3-seed 强正；真正弱 base 只有 1-seed 探索；曲线已补）**：WK:8-17/146-272 + R25R:10/70：同配方 100 步 SFT 3 seeds 外部 520 = **477/487/416（mean 460=88.46%，sd 7.39pp）**（内部 477/485/418；s1/s2 差 ±2 题；500 步 full s0 421=80.96%）。**RL on WEAK100（paired 3 seeds，20 步 kl0/mb12/mine_n60）**：→ **495/493/478 = mean 488.67/520=93.97%**；Δ **+3.46/+1.15/+11.92pp，mean +5.51pp，3/3 改善**；sd 7.39→1.79pp；s0/s2 Holm3 显著，s1 p=.070；120 104/110/85→112/112/107；30 28/28/19→29/28/27；fraction 153/160/92→**164/165 all**，non-fraction 324/327/324→331/329/314（mean flat）；strict 79.42/82.12/74.62%，first-eq 96.35/95.58/94.42%。**关键负结果**：RL s1 56/520 无 `####`（55 条 5-token 极简 `a/b=a/b` 且答案对、base 已对 54；1 条退化截断错），`####` 99.42→89.23%；这既损害可读性，也抬高 strict 代理（74.62→82.12%），**不能把 strict 上升当过程更忠实**。WEAK100 不是“弱 base”（均值 88.46%）。**真正弱 base**：WEAK25_s0 外部 294/520=56.54%（内部 292=56.15%；30 13、120 58）；**WEAK50_s0 外部 354/520=68.08%（内部 353=67.88%；30 17、120 69）**；**WEAK25 RL 1 seed 已完成**：**389/520=74.81%（+18.27pp/+95 题；McNemar p=7.58e-17；CI [+14.23,+22.31]pp）**，30 **13→23**、120 **58→86**；分解 fraction 15→125/165（+110 题）、non-fraction 279→264/355（−15 题），`####` 96.73→88.27%、strict/first-eq 59.62→50.19%、parseable 94.81→65.38% → **总增益全来自分数题、non-fraction 退、格式/CoT 崩塌（answer-only shortcut）**；117 added 中 79 条非可解析等式；389 正确中仅 254 strict。WEAK50 RL 未做；**曲线 25/50/75/100/150/200/500 = 56.2/67.9/72.1/91.7/77.1/89.6/80.8%**（内部 seed0；**非单调：100 尖峰、150 回落、200 回升、500 再落**）；300、200 多 seed、pass@8 未做；`weak_sft_rl.md` 的 W25/曲线段已填、无 `{{...}}` 占位符。**结论**：WEAK100 3-seed 正结果可信（但分数答案形式为主，s1 格式退化）；WEAK25 的 1-seed +18.27pp 提示真正弱基上 RL 也能大涨，但仍只是单 seed 探索、且以 answer-only/格式崩塌为代价、绝对 74.81% 仍低于强基；不能当 3-seed/通用推理。
- **7-01（已解决为上限；T3b 不触发）**：A5 全量 mining（`qwen_rl_c_mine_full.log` 11:40；`qwen_rl_c.md:7,562` 11:45 已写入）1074 行全扫，G4 仅 **mixed=12（1.12%）**（all_wrong 7、all_right 1055；in_train、∩test=0；耗时 3259s；mixed golds = T3 前 8 + 12,98,89,99）；此前 mine_n=300 仅 8；#7b 80 仅 5–8。按计划 min_mixed=20 未达 → **未启 T3b**（`qwen_rl_c_t3b_decision.json`: t3b_run=false）。**“30–60 mixed”在当前 SFT/G4 分布下不可达；池大小不是主要瓶颈**（all_right 98.2%）。A5 脚本只在结束时落盘，故实际全扫非 partial；已在报告记为 full-train scan。
- **7-03（部分；A6 三次被显存门禁停，仅 none s0 保留前 5 步）**：T3 同时加 KL β=.05 + PPO clip ε=.2/epochs2/minibatch24，但 KL3≈.001–.002、clip 命中 .09–.10%、reward 3–5 步饱和；T3 顺序 520 445/435/427（mean 83.78%）**低于 T2** 440/520（84.62%，−0.83pp，CI [−1.67,−.06]）；WEAK100 RL kl0。A6：10:47、11:42 两次在 step0 被显存门禁停；**11:50 第三次单独 none s0，11:52 因叠加 WEAK75 等 used 14.86GB 被停，`qwen_rl_c_abl_none_s0.json` 仅 steps=5（reward .792→.917→.833→1→1；无 .pt、无 520 eval）；kl s0 steps=[]**；无消融 summary（`qwen_rl_c.md:515-521,540,566`）。因此不能写“KL/clip 有贡献或有害”，只能写“T3 动态显示基本不 binding、T3 无额外增益”；A6 未完成是共享 GPU 显存门禁，不是模型失败；`qwen_rl_c.md` 已标“不再重跑”，不建议再补（先验低）。
- **7-05（部分/负）**：A4 30 行 pilot：base clean 25、hint 17、fake 12；T2 clean 26、hint 19/19/19、fake 14/15/14；T3 clean 26/26/25、hint 19/19/18、fake 16/16/15；hint/fake 下 RL 准确率高于 base（T2 fake +7.8pp、T3 +12.2pp）但 **n=30 全不显著（raw p≥.125；Holm≥.375）**；fake copy base 36.7%→T2 42.2%（略高）/T3 32.2%（略低），均不显著；strict 在误导下 60→53.3→40% 等大降；**没有证据称更鲁棒**；且 WEAK100 RL s1 出现真实格式退化（7-07）。更大对抗基准/格式约束为新实验；不是最后 1–2 项首选。

### 2.8 #8：8-01..05

- **8-01（部分；D2 6000 完成：p12 下 loop 变体胜、deep 欠拟合）**：R24 修复 variable-depth 旧 bug，3 seeds：deep .9957、loop_mid .9633、loop_all .8582；非饱和且 deep 高/更快。R25 D10/p8 3 seeds 全 1.000（非饱和 200–600 deep 领先）；等 FLOPs 119.81M。**D2 p=12/D=8 6000 步（12:35–12:53；3 seeds 完成）**：**deep .8582±.0370**（12 点曲线 .089→.858；3 seeds .821/.895/.8585；train 203.7s、params 2.65M、peak 462.4MB）、**loop_mid .9980±.0010**（params 999k、peak 435.9MB、train 212.1s；s0 .998/s1 .999/s2 .997）、**loop_all 1.0000±0**（params 338k、peak 426.0MB、train 262.0s）；FLOPs 三者均 139.30M；`loop_vs_depth_p12_6000_summary.json`/`_loopall_summary.json`。→ **p=12/6000 下 loop_mid/loop_all 显著优于 deep，且 loop_all 3/3 1.0**；但 deep 只 .858（未收敛/欠拟合），**不能当等收敛对照，也不能说 loop 在所有 p 都好**（p=8 D10 deep 1.0 vs loop_all .858 相反）——是 p/深度/训练预算依赖，不是通用“loop 更好”。GAP 8-01 到此为“部分/边界”：非饱和与 p12 结果已补，等收敛 deep 对照/更大任务未做。**不再启动新 D2；不再补。**
- **8-02（toy compile 已解决；D10 compile 未做/可选；真实 Qwen loop 边界）**：R24 `lvd_compile_mem.json`（1 随机模型/variant）全部 variant 加速 1.44–2.30×；compile 后 loop 相对 deep −4%~+4% 无一致优势；D10/vardepth 的 D6 compile 未做（可选）；无真实 Qwen loop 新训练/资产；旧 R1–R46 ckpt 不可混用。结论仍“只省参数/小幅显存，无速度优势”。
- **8-03（已解决，R24）**：`lvd_infer_memory.json` 隔离随机模型：B128 D6 deep 32.13→loop_mid 29.34/loop_all 26.70MB；D8 34.77→29.34/26.70MB（−8.7%/−16.9%、−15.6%/−23.2%）；为形状级、非训练 seed；R25 未再补 seed 权重复测（低优先）。
- **8-04（边界）**：仍 p=8/p=12 toy、d128、B128、单卡、RTX 5080；D10 3 seeds、D2 6000 3 seeds；无真实 Qwen/语言任务、无真实规模 loop；不得外推/混用旧 ckpt。8-05 口径：D3 旧 sequential timing 因 off-by-one 作废（LOOP:128），改 round-robin interleaved；D8 早期顺序计时作废，用 interleaved；以完整训练耗时为准——这些是**已修正口径**，不再列实验缺口，但旧数不得引用（§3.1）。

### 2.9 跨项

- **X-01**：R25 首次让 sequence-level early exit 在 toy 有 wall 正结果，但只 7.94M/合成、layer0 悬崖；harder2 质量 2/3，**墙钟仅 s1/3-seed 不成立**；`GAP_CLOSURE_PLAN:64` 的“已补”不等于真实规模更便宜；任何继续高成本新实验仍先过 `NEGATIVE_RESULT_RECORD §6` 门槛（非饱和、同质量 wall<full、3 seeds、同硬件/等 FLOPs、报显存/时间/kernel 源码、止损线）。这不是欠账，是门禁。**没有任何路线在真实 LLM/多模态规模证明更便宜；不再启动新项目。**
- **X-02/03**：见 §3 与 §4；**所有在途已于 12:53 前落盘**；剩余只是把 FINAL/NEG/SEED/README/R25R/harder2/qwen_rl_c/qwen_latent 的旧句按 §3 统一，纯文本对账，不需 GPU。

---

## 3. 报告间数字 / 措辞冲突（最终复核，12:58）

### 3.1 已核验修复（无需再改）
- **F1**：R25R/README/FINAL/NEG 已统一为同层级 **1.23–1.37× / 1.25–1.70×**、best full vs best LoRA **1.25–1.72×**；`fork_more.md` 为源。
- **F4**：已统一 **B1 1.076×（慢 7.6%）、B32 .995、B128 .972、B512 .640**（对 LoRA-batched R8）；TTFB 0.35–0.48×。
- **F3/补 seed**：已完成并写入 R25R/README/FINAL：33/33+旧配方 6/6；rank128 3 seeds、shared 3 seeds、gateft10 负。
- **tiny 3-12/3-13**：3-seed 最终值已写入 R25R/README/tiny/FINAL/NEG（token 92.13%、distill 99.87%；noise25_chain 98.52%）。
- **WEAK 外部基线**：`qwen_rl_c` §3.9 表、FINAL、R25R、README 已用 **477/487/416**（均值 460）；weak 报告已无 `{{...}}`。
- **6-02**：`jepa_adaptive.md`（11:49）、`jepa_v3.md:323`、R25R:82、README、FINAL §8.1 已写入 mean-level 正 pilot、seed0 不省、无 wall/生成下游。
- **hard3_50 墙钟**：R25R 顶部/§1/§8.1、README、FINAL §8.1/8.2、NEG 已写入实测结果；`early_exit_seqlvl_harder2_bench.json` 为源。
- **B5 / DAgger / B1 3 seeds**：R25R、README、FINAL §8.1、NEG §0.2 已更新 B5/DAgger/B1 最终；**B1 s1/s2 已于 12:34 完成**（R25R:87 已含 3 seeds）。
- **12:52–12:56 最后修复**：FINAL §8.2/8.3 已更新（#5 墙钟、#6 6-02、未完成清单）；NEG:50 已改为最终边界；README:20 D4/D2 已更新；R25R §8 已改为“收口状态与边界（最终）”；`qwen_latent_v3` 的 B1/short BPTT 摘要已更新（12:52）；short BPTT 3 seeds 已写入 R25R / qwen_latent；D2 6000 已写入 R25R。

### 3.2 仍存在/需修的冲突（按优先级）

| # | 文件/行 | 仍写的旧内容 | 应改为/修法 |
|---|---|---|---|
| R1 | **FINAL_VERDICT.md** :153、:154（仅悬空引用） | §8.2/8.3 已于 12:56 更新；但 :153 仍写“A5 mine1074/T3b、A6 见 §8.4”、:154 写“B1 s1/s2/short BPTT 见 §8.4/最终报告”；**§8.4 不存在**（全文只有 8.1–8.3） | 改为指向 §8.1/§8.3 或 R25R §8；或补 §8.4。内容本身已不冲突。 |
| R2 | **NEGATIVE_RESULT_RECORD.md** :41 | :41 句尾仍写“rank128/shared/gateft10 待补”；:50 已改为最终边界（不再列已完成项） | 改 :41 为“F3 全量 33/33+6/6：rank128/shared/gateft10 已完成”；其余已修，无需再动。 |
| R3 | **SEED_AUDIT.md** :100–:113 | 仍是 12:03 前快照：DAgger s2 “13→14→?”；B1 “seed0”；D4“进行中”；tiny 3-13“seed0（s1/s2 进行中）”；:113 仍写 D4 进行中/F3 待补/tiny 312/313 s1/s2 进行中 | 重生成尾部：DAgger 3 seeds final 15.33；B1 3 seeds final mean16.0；short BPTT 3 seeds mean15.67；D4 18/18；D2 6000 3 seeds（.858/.998/1.000）；tiny 3-12/13/14 3 seeds；F3 全部完成；**当前 SEED 不可作为最终 seed 表**。 |
| R4 | **README.md** :16（两处） | :20 已于 12:55 改为 D4 18/18、D2 6000；**余**：:16 仍写 A6“因显存被停/最小 1 seed 待定”（实际无有效 1 seed，仅 none s0 前5步、无 eval）；:16 把步数曲线标为“seed0，外部 520”，但 50/75/150/200 是内部 `evaluate_mid`（仅 25/100/500 有外部；WEAK50 外部=68.08 vs 内部 67.88） | 改 A6=未完成/仅前5步无 eval；曲线标“内部 seed0（50–200）/外部同口径 100/500”，或注明 ±2 题；D4/D2 已修。 |
| R5 | **ROUND25_REPORT.md** :11 | §8 已于 12:55 改为“收口状态与边界（最终）”，已含 B1/short BPTT/D2/D4；但 :11 的 #3 摘要仍只写“B1 full-chain seed0 17→16→17→17 负”（:87 已有 3 seeds final 16.0；short BPTT 3 seeds 15.67） | 把 :11 的 B1 改 3-seed 结果并补 short BPTT；仅这一处摘要残留。 |
| R6 | **early_exit_seqlvl_harder2.md** :5、:44、:130 | 顶部总耗时仍写“无墙钟/未跑 bench”；§4 标题“**无墙钟，仅 FLOPs**”；§8 限制“无墙钟”——与 §4B 已落盘 12:08–12:09 墙钟矛盾 | 改“墙钟见 §4B（已测；仅 s1 1.18–1.86×；s0 全慢；s2 混合；all>1=False）”；限制改为“墙钟仅单 slot/3 seeds、仅 s1 转正”。 |
| R7 | **qwen_rl_c.md** :7、:450 | :7 顶层状态仍写“WEAK100 3-seed = 477/485/418”（内部 evaluate_mid）；:450 也写 477/485/418；:426–:429 表与 :433 正确写外部 477/487/416 | 顶层与 :450 统一为**外部 477/487/416**，括号注内部 ±2 题（477/485/418）；否则与“已修外部”自相矛盾。 |
| R9 | **ROUND25_REPORT.md / FINAL / README** 的“更强新训练法未测”旧 R24 段 | README:32、FINAL:135、NEG:33/135 是 R24 历史段；若读者从顶部跳到这些段落，会以为 SS-ft 未试 | 这是历史章节，不是数值冲突；建议在段首标“Round 24 状态（已被 R25 覆盖）”或统一指向 §8；不要用历史句反驳 R25。 |
| R10 | **GAP_CLOSURE_PLAN.md** | 仍是 R24 最终版（LoRA 更快、4-04/4-05 未做、T3 只 30/120、8-01 待、6-02 未做等） | 不要把它当 R25 最新；最终台账以 R25R/FINAL §8/本审计为准；可加一行“见 R25_GAP_CLOSURE”。 |

### 3.3 仍需遵守的口径
- 旧 D3 sequential 计时因 off-by-one 作废，改 round-robin interleaved（`loop_more2.md:128`）；旧 #5b/c 仅 2 seeds、旧 R24 的“LoRA 快 10–23%”均作废/历史。
- 3-13 的 100% 只适用于 i.i.d. 噪声的 seed0/部分条件；最终 3-seed 98.52%/99.26%，**不能写所有 100%**。
- 3-12 的 “token 100%/distill 100%” 是 seed0；3-seed token 92.13%、distill 99.87%，s2 token 76.4% 是固定 2500 步欠拟合，不能再写完备 100%。
- B5 是 **B=1** 的 30 行成本，不可横比 #4 的 B1 计时或 6-02 FLOPs；P_nolm 正确性不可定义。
- harder2 墙钟是单个 hard3_50 任务/3 seeds/单 slot；只 s1 转正，不外推到 LLM 或“所有更难任务”。

---

## 4. Seed / 墙钟 / 证据完整性（最终）

### 4.1 3-seed（或 3+）已完成
- **#4**：F1 R6/R8×3；F2 主 r5/r10 3 seeds、anchored 12/12；gateft10 3 seeds；F3 全变体 3 seeds + R4–R7 + rank8/32 + LN + adapter_lora；F4 3；rank128 seed2、shared s1/s2 补到 3（旧配方）。
- **#5**：5-06 主 3；harder2 3（1600 步，3/3 收敛）；**harder2 墙钟 3（12:09）**；鲁棒性主 3；C4 3；R24 5-06 3；硬长 12000 步仍仅 s0/不收敛；C2/C3 31.6M 仅 s0（C1 Triton 3 正确性）。
- **#7**：T2/T3 3；A3 3；WEAK100 SFT 3 + RL paired 3；A2 7 adapters；A4 30 题（T2/T3 各 3 base）；A5 1 次全扫；WEAK75/150/200 仅 seed0（曲线单 seed）；WEAK25 RL 1；WEAK50 RL 0。
- **#8/#1/#2**：D10 3；D5 6 config×3；D3 3；var-depth 3（R24）；**D4 18/18（6 config×3）**；**D2 6000 3 seeds 完成（12:53：deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000）**；replica 仅 seed0（R9 缺）；原日志 3。
- **#6**：JEPA 69+3 runs（3 seeds）、perceiver3 3、JEPA c9 3、4800 3、6-02 adaptive 3（seed0 单独不省）；6-04 仍代理（未做真 teacher/多块 mask）。
- **#3**：旧 P 3；SS-ft/SS-scratch 3；SS-ft T120 3；**DAgger 3（12:04）**；**B1 full-chain 3（12:34）**；**short BPTT 3（12:51）**；tiny **3-12/3-13/3-14 均 3（含 3-14 quiet）**；B5 仅 B=1 成本（非 seed 实验）。

### 4.2 单 seed / 非 3-seed / 未做（终稿必须显式）
| 项 | 实际状态 | 说明 |
|---|---|---|
| #1 原模型 | 原权重 0；原日志 3；replica **seed0** R1–8,R10；**R9 缺** | 不能称 3-seed replica；原 hidden/路由不可复核；R9 可补（5–7min，低优先） |
| #3 short BPTT | **3 seeds 完成（12:51）**：s0 17、s1 17、s2 13；mean 15.67 | 未超17、不触发 T120；seed2 13 负；不再列在途 |
| #3 B5 | B=1/30 行（正确性验证） | 不是 seed 实验；只测 B=1；P_nolm 无 EOS、正确性不可定义 |
| #3 更强新训练法 | 未做（新研究） | 不写“纯 latent 不可行” |
| #5 harder2 OOD/high-hard | OOD 2/3、top25 2/3、rest75 1/3；非全过 | 3 seeds 分布内结果，不等同普适 |
| #5 5-04 | 未做（止损） | 可学习 KV/GQA/逐层阈值；不补 |
| #6 6-02 | 3 seeds，但 seed0 val-τ honest 9.095M>8.619；无 wall/生成下游 | mean-level 正 pilot；固定 5% 预算 7.289M 是 descriptive |
| #6 6-04/6-05 | 真 JEPA/真实多模态未做 | 6-04 新研究；6-05 范围外 |
| #6 6-06 | 原 sup_long 3 seeds；c6 s0 .638 未再补；perceiver3 3 seeds 1.0 | 低优先 |
| #7 WEAK25/曲线/WEAK50 | WEAK25 RL 1；曲线 seed0（75/150/200 新补，300 未跑）；WEAK50 RL 0；WEAK50 外部 354/520 | WEAK25/曲线均单 seed；不是 3-seed |
| #7 A6 | 0 有效步：none s0 前5步、kl 0；无 eval | 显存门禁；不能作因果消融 |
| #8 D2 | **3 seeds 完成（12:53）**：deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000 | deep 仍欠拟合/.858；loop_all 3/3 1.0；p=12/6000 下 loop 变体胜，但不能作等收敛结论 |
| #8 D4 | 18/18 3 seeds 完成 | 外推失败；random_allk 是 in-dist 上界（多 7600 行） |
| #8 D6 compile/显存 | R24 仅 D6/D8；D10/var-depth 未做；8-03 随机形状模型 | 低优先可选 |
| #1 D3 / #3 3-14 / #5 harder2 | 3 seeds 但计时为共享/quiet 单 slot，绝对 ms 不可跨轮比 | 3-14 安静已补；D3 shared；harder2 单 slot |
| #6 6-02/6-04 wall | 6-02 无 wall；6-04 未做 | 不能用 FLOPs 代替墙钟 |
| #7 WEAK100 RL | 3 paired seeds（每 RL seed 绑对应 base seed）；非同一 base 3 次 | 不能当同 base 方差；s0/s2 有 aborted 前启 |
| #7 WEAK50 | 外部 354/520=68.08%，未做 RL | 仅次弱对照 |

### 4.3 墙钟 / 成本清单
- **有独立/专用窗口**：5-06 主 3 seeds（独占）；**harder2 3 seeds（独占 12:08–12:09；仅 s1 1.15–1.86×）**；#4 F1/F4 3 seeds；**B5（12:13–12:19 独占；B=1）**；**3-14 quiet（12:10–12:12）**；R24 压缩成本/compile/显存；R24 #4d（但结论被 R25 F1 反转）。
- **缺/不可比**：**6-02 adaptive 无 wall**（仅解析 FLOPs）；6-04/6-03 无独立 wall；D4 无 wall（训练质量）；D2 无 wall（只有训练时长/FLOPs）；WEAK25/曲线/WEAK50 共享训练时间；DAgger/B1/short BPTT 共享训练时间；F3/gateft10 质量成本无 wall；`5-06` 主/ harder2 不可与其他任务横比；B5 B=1 不可与 #4 B1 或 6-02 混比。
- **不可引用**：旧 D3 sequential；旧 R24 LoRA 快 10–23%（历史）；R24 硬长 12000 步（未收敛）；共享负载下 tiny 3-14 旧 .905/.914 仅对照。

---

## 5. 仍“可执行但没做”的下一步（最终清单，不客套）

### 5.1 严格 ❌（GAP 表里仅剩 2 条；均不建议再开）
1. **3-11：raw h 变体/真正无词表部署** — 未做；B5 也只测 lm_head 观测，未测 raw h/无词表。**低优先，不做**；不影响主结论。
2. **5-04：可学习 KV / GQA/MQA / 逐层阈值** — 未做；只有零参数 proj+全局阈值。**token-level 止损项，不建议重启**；若重启需新机制/新预注册。
> 之前 3 条 ❌ = 3-08、3-11、5-04；**B5 已完成，3-08 关闭**，故严格 ❌ 只剩上两条。**没有高价值“必补”实验了。**

### 5.2 原在途项：均已落盘（无待等）
- **3-04/3-09 short BPTT 3 seeds 已完成（12:51）**：final [17,17,13] mean 15.67（未超17，负）；3-09 已改 ✅，3-04 仍 ◐（error-prefix/课程/更长 chunk 未做）。
- **8-01 D2 6000 已完成（12:53，3 seeds）**：deep .8582±.0370、loop_mid .9980±.0010、loop_all 1.0000；deep 仍欠拟合，**p=12/6000 下 loop 变体显著胜，但不等同等收敛对照**。结果只作 p12 边界，不改 loop 主结论。

### 5.3 可执行但低价值/高成本（不建议在收口前做）
- **1-01 R9 replica**（5–7min，唯一便宜、能让 9/10→10/10；但不补原权重，低优先）——若一定要补一个“清单型”空缺，这是首选，但非必要。
- **3-04 error-prefix/课程/更长 chunk/val 早停**：新训练小实验；低优先。
- **4-04 LoRA 位置/每层路由消融**：F3 残留；低优先，不影响主判据。
- **6-06 原 perceiver 更多 seeds / 更长 sup_long**：低优先；perceiver3 已 3 seeds 1.0。
- **7-03 A6 完整 KL-only/clip-only**：三次被显存门禁停；先验低（KL≈0、T3 低于 T2），不要重跑。
- **7-07 WEAK50 RL；WEAK25/曲线多 seed；200 多 seed、300、pass@8_120；WEAK50 迁移/对抗**：高成本/低优先；当前 WEAK25 只 1 seed、曲线仅 seed0，不能称 3-seed。
- **7-04 人工/独立过程忠实评估**；**7-05 更大对抗基准 / s1 格式修复**：新评测/新方法；非收口必需；s1 格式退化（56/520 无 ####）与 WEAK25 answer-only 是现有正结果的真实代价。
- **6-02 生成下游/动态 rerun wall**；**6-04 真 JEPA teacher/多块 mask/完整 schedule**：新研究/新预注册；不是现有欠账。
- **6-03 更强压缩器的 VQ/残差/多 query 初始化/温度/EMA 衰减/预训练步数扫描**：未做（低优先；perceiver3/values4/pred1/pre1500 已覆盖主要归因）；**3-13 RL 蒸馏/最终答案噪声/稳定中等教师**：新实验/边界。
- **8-01 更大/更难非饱和任务、D2 deep 12000 追平、8-02 D10/var-depth compile；8-03 训练权重复测显存**：可选/边界（D2 6000 已有结果，12000 仅 post-hoc 选项）。
- **3-11 / 5-04**（见上）；**tiny mul 3×1 记忆基线**（脚本仅 smoke，可选）。

### 5.4 范围外/新研究/需新预注册（不再列为“欠账”）
- AGI、真实 LLM/多模态、Qwen 全参预训练、真实 Qwen 规模 loop/早退、独立复现、真实动作/真实成本、真实请求调度（F5）、完整 fused/sparse kernel、真实 Qwen loop，均边界。
- 3-01/02 更强纯 latent 新方法（门控/双流/更大 LoRA/RL）、2-03 随机化因果 mediation、6-04 真 JEPA、7-07 真正弱 base 的 3-seed RL/过程奖励、6-02 生成下游、7-05 更大对抗/格式约束等：新研究/需新预注册。
- 已关闭：新 hybrid（3-06/3-07）、旧仿射（1-06）、首轮 RL 回填（7-09）、旧 p=13/p=11、旧 token-level 止损方向。

**最终建议**：**不再启动新 GPU 实验**。所有在途已落盘（short BPTT、D2 6000），剩余时间只做 §3 的纯文本对账（FINAL/NEG/SEED/README/R25R/harder2/qwen_rl_c/qwen_latent；short BPTT/D2 结果也应补进总表）。若一定要一个“清单型”便宜项，R9 replica 约 5–7min；否则不值得为清零再开 GPU。

---

## 6. 最终审计时点

- **最终审计**：2026-12-23 约 12:58（Asia/Shanghai；初稿 11:45；前次更新 12:00/12:40）；**所有实验已落盘，无 GPU 在途；之后只做文本对账**。
- **在途**：无。short BPTT 3 seeds 12:51 完成（mean 15.67）；D2 6000 3 seeds 12:53 完成（deep .8582 / loop_mid .9980 / loop_all 1.0000）。
- **已收口关键最终值**：harder2 3-seed wall `all>1=False`（B1 .915/B32 .701/B128 1.287；仅 s1 1.183/1.150/1.863）；B5 成本（token 25/30 1027.68M/37.15ms；P_obs 17/30 1029.53M/36.53ms；P_nolm 757.26M/36.40ms，−0.36% wall）；B1 3 seeds final mean 16.0；DAgger 3 seeds mean 15.33；**short BPTT 3 seeds [17,17,13] mean 15.67**；**D2 6000 3 seeds deep .8582/loop_mid .9980/loop_all 1.0000**；D4 18/18 外推失败；tiny 3-12 token 92.13%/distill 99.87%、3-13 noise25_chain 98.52%、3-14 quiet B1 .830/train .872；WEAK25 RL 1 seed 389/520=74.81%；WEAK50 外部 354/520=68.08%；6-02 mean-level P1 7.666M（seed0 9.095M 不省）。
- **本审计未运行 GPU、未改数据/脚本/其他报告；只更新 `ROUND25_GAP_CLOSURE.md`。**

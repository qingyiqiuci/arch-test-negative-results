# ROUND25_NOTES.md — 续战滚动记录（07:57 起；最终由 lead 整合到总报告）

> 仅记录已落盘/已验证数字，便于后续整合；最终结论以各报告与 JSON 为准。所有新实验预注册时间早于其 GPU 运行。

## 0. 背景/新 Goal
- 用户 06:26 要求继续、不要再停：“没有下一步之前不要停下”，12h 预算（至 ~18:30）。新 goal `goal-4d5bce46-1218-4ef3-8d8d-98a8f32d82da`。台账 `ROUND25_PLAN.md`。
- 显存硬约束：总 used ≤12GB；Qwen 同时最多 2–3 个；计时需清空（已出现 13.6GB 瞬时，后回落；后续避免）。

## 1. #4 分叉：F1 公平优化导致结论反转（fork-runner，`fork_more_f1.json/.log`；3 seeds，独占）
- full 加 batch-3 grouped/batched 与 torch.compile（`full_batched`, `full_compiled`, `full_batched_compiled`）后，**best full 在 R6/R8 × B=1/32/128/512 全部快于 best lora**；B128 复测替换 outlier 后 best full/best LoRA = **1.25× (R6) / 1.27× (R8)**。
- 同工程层级：`full_batched` vs `lora_batched`：full 快 **1.23–1.61×**（多 B，R6/R8）；`full_batched_compiled` vs `lora_batched_compiled`：full 快 **1.25–1.73×**（outlier 复测后典型 1.25–1.5×）。
- **但** `full_compiled` vs `lora_batched_compiled`：B≤128 时 lora 快 1.11–1.30×（R6 0.0168 vs 0.0194；R8 0.0214 vs 0.0238）；B512 full 快 1.50×。→ 不是“full 永远快”，而是 **full 的最优工程实现更快；之前 LoRA>full 10–23% 是 full 串行基线未优化**。LoRA 仍省参数（R6 1.77M vs 2.92M；R8 2.18M vs 3.71M）。
- R6 3-seed 均值 ms/seq（最常用）：
  - B1 full_serial 5.378 / full_batched 3.644 / full_compiled 2.779 / full_batched_compiled 1.454；lora_serial 9.343 / lora_batched 4.753 / lora_compiled 5.358 / lora_batched_compiled 2.136。
  - B32 full_serial .1678 / full_batched .1166 / full_compiled .0787 / full_batched_compiled .0436；lora_serial .2915 / lora_batched .1431 / lora_compiled .1501 / lora_batched_compiled .0634。
  - B128（s0/s1/s2 原值有 s2 outlier；recheck 后 lora_batched .0352/.0349/…；完整表见 JSON/报告）full_batched_compiled .0134；lora_batched_compiled .0168→~.0168；best full/best lora 1.25×。
  - B512 full_serial .0123 / full_batched .0143 / full_compiled .0090 / full_batched_compiled .0106；lora_serial .0238 / lora_batched .0178 / lora_compiled .0142 / lora_batched_compiled .0135。
- R8 同样（B1 best full 1.719 vs best lora 2.926；B32 .0519 vs .0783；B128 .0168 vs .0231；B512 .0116 vs .0174）。正确性 max diff ≤1.8e-5（<1e-3）。

## 2. #4 F4 异构深度/异步（`fork_more_f4.json`，3 seeds）
- 结构：speak 2 层 / act 4 层 / think 8 层（R8，共享 trunk）；质量：speak 1.0、think .9936、act .9878、macro **.9938±?**（3 seeds .9946/.9961/.9907），达预注册门槛但低于同质 LoRA R6 .9995/R8 .9983。
- TTFB：het 最优 3.15–3.47ms B1 vs lora_batched R8 9.09 / R6 7.28 → **0.35–0.48×**（H4a 通过）；B128 2.19–2.47 vs 6.21/5.09。
- 总 wall：het_batched 约 **0.96–0.99× lora_batched R8**（B≤128；B512 0.66×），比 R6 慢 ~1.2× → **H4b 未过**；stream vs serial 1.02–1.05× → H4c 无增益。结论：只更早出首结果，总延迟未优、质量更低。

## 3. #4 F2 非对称 5 类 action（fork-runner；进行中/初步）
- 纯 expected-cost 从零训练出现 **lazy abstention**：lora s0 r5 act4 .60、coverage .34、test cost 1.0、cov 0（full 同）；预期负；有 12 runs（F2 main）落盘 `fork_more_f2_train.json`；anchored（CE 锚定 + expected-cost）exploratory 进行中（`fork_more_f2b_*`）。
- 最终以 `fork_more.md` 为准。

## 4. #5 早退出 R25（exit-runner；`early_exit_more.md §5`、`early_exit_seqlvl.md`）
### C1 Triton fused active MLP（修复成功但性能负）
- 8/8 block 配置通过 kernel_check；选 `(BM=16,BFF=32,warps=4,stages=2)`；3 seeds kernel max|Δ| 5.72e-6/1.10e-5/1.43e-5；forward vs eager_active_v2 ≤5.67e-5、argmax/exit/acc 全一致。
- 独占：B64 eager_active_v2 .2665 / triton .2479 ms（per-seed .726/1.048/1.132；均值 .930×）；B128 eager_active_v2 .1506 / triton .1739（per-seed 1.124/1.170/1.176；**慢 15.5%**）。microbench：na≥896 比 PyTorch MLP 慢 2.6–4.8×（na4032 .84 vs .22ms；na8064 1.67 vs .35ms）→ 每 program 重读 8MB 权重，memory-bound。无端到端收益，不改变止损。
### C2 31.6M 大模型 4800 步仍未收敛且更差
- `early_exit_more_big_r25_train.json`：4800 步 from scratch 434s；train loss 1.3937；full **.67925**（easy .99968/hard .34694）<.95；比 1600 步 .72823 更差；proj@.5 .6219（−5.73pp）、avgL eval 5.395/all 5.977、exit<last .462；seed1 跳过（n=1）。→ 不能回答“计算更主导时 active 转正”；不是简单加步能解（至少本配方 4800 步不行）。
### C3 E2 31.6M timing-only（`early_exit_more_big_r25_bench.json`；独占）
- quality_status=not_converged；FLOPs full 4045.55→active_v2 2685.30 MFLOPs/seq（ratio .6638，−33.62%）；token-layer .5971。
- 墙钟 B1 full 2.877 / active_v2 12.788 / compiled_active 12.541 → **0.2426×**；B32 .2069 / .7802 / .7595 → **0.2724×**；B128 .1565 / .6142 / .6111 → **0.2561×**。active 慢 3.7–4.1×；峰值显存 B128 full 410.9 MiB vs active 3451–3484 MiB（~8.4×）。
### C4 reduce-overhead/CUDA graph 突破 + 负结果
- 绕过：`TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0` + monkeypatch Triton `CompiledKernel` metadata `cluster_dims=(1,1,1)`（triton-windows 3.9.0 vs torch 2.9.1 缺字段）；**RO full/active 均 compile ok、cudagraph_used=True、正确性 valid**。
- 独占 3 seeds（`early_exit_more_graph_r25.json`）：**full RO 成为最快 full**：B64 mean **.0526**（vs compiled_full .0559/manual .0633/eager .0701）；B128 mean **.0397**（vs compiled_full .0413）。**active RO 无收益**：B64 mean .3008（.316/.223/.364，慢于 eager .2047/compiled .2865；recompile_limit 8 警告）；B128 mean .1494（.1606/.1435/.1441）≈compiled_active .1490，略快于 eager .1673 但 ~3.8× 慢于 full RO。best active vs best full：B64 .241/.263/.268 → mean **.257×**；B128 .253/.277/.287 → **.272×**；any_active_faster=False。→ 真 active graph 已跑通但止损仍维持；比上轮“编译失败”是更强负证据；仅手写 full graph .0631/.0452（旧）慢于 RO。
### 5-06 序列级早退（**正结果**，`early_exit_seqlvl.py/.json/.log/.md`）
- 3 seeds，现有 `exit_scaled_s0/1/2`（7.94M, T=64, 10 层）；criterion **mean_conf**（55 个 eval 位置平均 max-softmax；val 选 τ*）。
- 质量：s0 τ* .68172 → test acc **.99653**（−.347pp；easy 1.0/hard .9929）、avgL **1.989**（exit 22 layer0+1978 layer1）；s1 τ* .97553 → acc **.99979**（−.021pp）、avgL **1.000**；s2 τ* .99299 → acc **1.00000**、avgL **1.001**；均值 **loss +0.123pp、avgL 1.330**（vs full 10 层）；ECE raw .00292→val-T .000154。3/3 seeds 质量保持（≤0.5pp）且层数大降。
- FLOPs（B64）：full 1031.87 MFLOPs/seq；token active_v2 375.50/339.08（.364/.329）；**seqlvl 206.95/103.48/103.48（.201/.100/.100，−79.9%/−90.0%）**；avgL_batch 2/1/1。
- 墙钟（独占；ms/seq）：B1 best full(compiled_full) 1.720/1.728/1.756；eager seqlvl 1.433/.929/.957 → **speedup 1.201/1.859/1.836，mean 1.632×**；B32 best full .0603/.0606/.0606；best seqlvl .0475/.0278/.0292 → **1.269/2.181/2.074，mean 1.841×**；B128 best full .0412/.0413/.0413；best seqlvl .0159/.0091/.0112 → **2.594/4.534/3.675，mean 3.601×**；**all 3 seeds >1 at B=1/32/128**。token active vs best full 0.155–0.275×（仍慢）。
- 边界：last_conf 负（s0 +.605pp >.5pp）；pooled τ* 下 s0 −1.414pp 不达标 → 用 per-seed τ*；仅本 task/7.94M/T=64/合成 LM；s1/s2 几乎全在 layer0 退出（饱和）；不是真实 LLM 外推。
- 意义：**第一个在受控 toy 上“质量保持内、端到端 wall-clock 真变快”的早退路线**；与 token-level active（慢 3–6×）相反；需真实 LLM 验证；s0 avgL 2、s1/s2 1 → 任务太易。

## 5. #6 JEPA/压缩 R25（jepa-runner；`jepa_v3.md`）
- E1-a perceiver3：c6 1.0000、c9 1.0000（3/3；params 1.131M，比 perceiver2 +21.3%）；收敛更快（300 步即 1.0），最终无额外收益。
- E1-b 原 perceiver 同脚本重跑：c6 .8609±.1942（与 #6b 逐 seed 一致）、c9 .4773±.0113 → 复现通过。
- E2 纯训练峰值（`jepa_mem.json`）：perceiver2 c6 68.6MB/c9 63.3；learned c6 52.9；perceiver c6 55.6；perceiver3 c6 78.1/c9 71.4；3-hop none 105.0/learned 52.9/perceiver 55.6/perceiver2 69.0；JEPA ft c6 pre 68.1→ft 73.1；旧 v2 记录的 700–1700MB 是 eval 图未 no_grad 污染（eval_nograd 后仍 181/185/253MB 含 3000 test 前向激活）。
- E1-c/E3 归因（perceiver2 c6，3 seeds，最终均 ceiling）：jepa_ft .9989±.0019、values4 **.9996±.0008**、pred1 **.9999±.0002**、pre1500 **1.0000±0**（三者 |diff|≤.02）；早期 ft=300：span +5.18pp（values4 .8322 vs ft .8844；≈sup_short .833）、pred1 .9431（+5.87pp，predictor 150k vs 283k、F_pre 2.800G vs 3.412G、总 FLOPs 14.37T vs 16.21T）、pre1500 .9009（+1.65pp，11.09T，−31.6%）；仍高于 sup_short 5.97T(.9986) → 无净计算效率优势；depth1/pre1500 更便宜且早期不差。
- JEPA c9（进行中 6/12）：sup_short c9 .9903/.9827/.9997 → **.9909±.0085**；sup_matched c9 .9997/.9990/.9990 → **.9992±.0004**；jepa_ft/jepa_frozen 待续。
- 3-hop 原 perceiver + perceiver2 4800 延长：待续。

## 6. #7 RL R25（rl-runner；`qwen_rl_c*.md/json`）
- **T3 顺序 520 完成**（s0/s1/s2）：**445 / 435 / 427**（85.58/83.65/82.12%）；Δ vs base 421 = **+4.62 / +2.69 / +1.15pp**；mean 435.67/520=**83.78%**（+2.82pp）；对比 T2 顺序 mean 440/520=84.62% → **T3 未超过 T2，也未超过 100 步短训均值 88.46%**。T3 顺序 s0 445 高于 batched 93/120?（不同子集不可直接比；520 同集：batched 93/91/89 → 520 顺序 445/435/427；s2 顺序 427 vs batched 446? 待 rl 表核对 — 以 `qwen_rl_c_summary.json` 顺序重算为准）。T3 30 26/26/25、pass@8 .883/.875/.850。
- **A3 T3 全 520 batched**：s0 **442/520 (85.0%)**（10:02 落盘；merge 保留旧 parts）；s1/s2 进行中；A3 不覆盖原 T3 30/120/pass@8（脚本 merge；已另存 `.backup_pre_a3`；旧 JSON mtime 仍 23:28；`greedy520` 加入后 1.29MB）。**T2 全 520 batched 原值 421/436/437/446；顺序主 421/435/438/447**。
- **A2 迁移（7 adapter batched；base+T2+T3）**：SVAMP le64(287) base **119/287=41.46%**；T2 g0/g1/g2 121/118/122（mean +0.46pp，2/3 正向，p 全>0.05）；T3 s0/s1/s2 121/123/121（mean **+0.93pp，3/3 正向**，p 全>0.05）；SVAMP all base 125/300，T2 125/123/128，T3 126/128/126。MultiArith all(180) base **135/180=75.0%**；T2 136/134/131（mean −0.74pp，1/3 正）；T3 133/135/131（mean **−1.11pp**，0/3 正；clean 126→124/126/122，−1.18pp）→ 按预注册 T3 MA 均值 <−1pp 且 ≥2/3 seeds<0 = “退化”标签（但 raw p 全>0.05，不显著）。所有 24 组 raw p 最小 .125，Holm 全 1；SVAMP gt64 仅 13 题。→ **无显著正向迁移；MAWPS 的 RL/fraction 增益基本不迁移**；SVAMP 方向性小正（T3 Addition +2.82pp，n=59；其他类型 0）。产物 `qwen_rl_c_transfer_summary.json/.md`、`qwen_rl_c.md §3.5`。
- **T2 顺序 520**：base 421 → 435/438/447；mean 440/520=84.62%；+2.69/+3.27/+5.00pp；Holm 显著。
- **WEAK100 短训发现（7-07，weak-runner）**：同配方 100 步 SFT（cosine 提前退火）3 seeds 内部 477/485/418（91.73/93.27/80.38%），外部 batched 520 477/487/416（91.73/93.65/80.00%），**mean 460/520=88.46%（sd≈7pp）**；s0/s1 远高于 500 步 full s0 420/520=80.77%，**s2 与 full 同档** → “短训均值更高但 seed 极不稳，不是稳定 SOTA”；500 步 full 可能过训/seed-unlucky；full 旧 3-seed 82.12±1.57 仅 md 记录（ckpt 缺）。WEAK25_s0=292/520=56.15%（弱 base 候选）、WEAK50_s0=353/520=67.88%；步数曲线 75/150/200 待补。**RL 84.62% 低于短训均值 88.46%，但高于 s2 80.0/略高于 full s0 80.77%** → RL 增益只是相对过训 500 步 s0；是否 RL 能超过 100 步 SFT 待测（WEAK100 RL 3 seeds 计划）。
- **WEAK100 RL mining**：mine_n 从 300 降 60（时间；G4）；s0 mixed **20/60**（all_right 26/all_wrong 14；in_train True、mixed∩test=0；363s）；s1 已完成（`weak_rl_mine_s1.json` 46KB）；s2 进行中。→ WEAK100 上 mixed 不稀缺（20/60 vs 强基 T3 8/300），RL 可测。
- **T2/T3 分数题分解**（`qwen_rl_c_fraction_breakdown.md`）：fraction(gold 含 `/`,165) base 97/165=58.79%；T2 g0/g1/g2 109/114/124（mean 115.67=70.10%，Δ **+11.31pp**）/ T3 s0/s1/s2 122/112/105（mean 113=68.48%，Δ **+9.70pp**）；non-fraction(355) base 324=91.27%；T2 326/324/323（mean 324.33=91.36%，Δ +.09pp）；T3 323/323/322（mean 322.67=90.89%，Δ −.38pp）。RL-only-correct 分数占比 T2 14/17、19/20、28/30；T3 25/25、18/18、11/11（T3 全为分数题）。fraction strict support base 32.12%→30–36%（无提升）；first-eq 59.39%→64–76%。→ **RL 增益几乎全在分数题；是精确分数答案形式/运算，不是过程忠实**。
- **T2 顺序 520 主结果**（base/T2 g0/g1/g2）：base 421 → **435 / 438 / 447**（83.65/84.23/85.96%）；Δ **+2.69 / +3.27 / +5.00pp**；CI [+1.15,+4.42]/[+1.54,+5.19]/[+2.88,+7.12]；b/c=3/17, 3/20, 4/30；McNemar p=.002577/.0004883/6.165e-6；Holm(3)=.002577/.0009766/1.849e-5；9-test Holm=.01804/.003906/5.548e-5；3-seed mean 440.0/520=84.62%，**+3.65pp**；3/3 正、Holm 全显著 → T2 仍明确超 SFT。
- 与 batched（421/436/437/446）逐题：正确性一致 518/517/519/513；seq-only/bat-only 1/1, 1/2, 1/0, 4/3；文本一致 515/509/514/506。
- T9 顺序 520：base strict support 380/520=73.08%；g0 379（−.19pp, p=1）；first-eq 426→440（+2.69pp, p=.00258）；g0 四格 both 374/correct-only 61/support-only 5/neither 80（base 375/46/5/94）。全量 T9 待 g1/g2 汇总（已写 summary）。
- **T3 顺序 520**：s0/s1 顺序进行中（07:56 起，2 Qwen）；s2 随后；batched 值 93/91/89（mean 91.0，+5.0pp）、30 26/26/25、pass@8 .883/.875/.850（mean .8694）；KL≈0/clip 均值 .09%、reward 3–5 步饱和、mixed=8、mine300 all_right=287；相对 #7b/T2 无进一步增益；严格 criter 仅 1/3 raw p<.05 → 弱/未确认。迁移/全520 T3/对抗/消融待续。
- T2 120 顺序主结果 85→91/94/95；pass@8 .792→.858/.875/.883；120 batched 85/91/93/94（g1 idx226/g2 idx37 差异）。T2 30 25/26/26/26。

## 7. #8/#1/#2 R25（loop-runner；`loop_more2.md`）
- **D1 D10/p8 3 seeds 完成**（`loop_vs_depth_d10_runs.json`）：deep/loop_mid/loop_all final 均 **1.000**；非饱和区 200–600 deep 一致领先：200 .621/.584/.602；300 .851/.737/.746；450 .989/.856/.957；600 .995/.959/.989；900 .996/.995/.999；1200+ 1.0。等 FLOPs 119.81M；params deep 3,309,616 / loop_mid 997,268（30.1%）/ loop_all 336,524（10.2%）；训练峰值显存 deep 421.5 / loop_mid 384.5（−8.8%）/ loop_all 374.2MB（−11.2%）。→ loop 无准确率/收敛优势，仅省参数/小幅显存。
- **D2 p12/D8 3000 步 deep pilot**：acc .238（chance .083），loss 2.39→1.30，曲线 .097→.107→.113→.120→.164→.208→.238 → 在学但远未收敛；更久/更大 d 待试。
- **D3 adaptive halt 进度**：5/6 run 落盘：standard s0/s1/s2 + anytime s0/s1；anytime s0/s1：full10 .962/.919；conf halt acc .960/.918、均 loops 4.00/4.25；standard halt 均显著掉分（s0 conf .407 vs always_K .885）→ 负向对照符合预期；anytime s2 中断待补；修复 active-set off-by-one 后 eval_only 重算计时。待续。
- D4/D5/D6 待续。

## 8. #3 纯 latent R25（latent-runner；`qwen_latent_v3.md`）
- **B4 ensemble T120 = 69/120（57.5%）**（`qwen_latent_v2_ensemble_120.json`）：比旧 P 各 seed 67 多 2；vs P_s0 both 66/only ens 3/only P 1；McNemar p=.625 不显著；正确集 ⊆ 旧 P 3-seed 并集（73）无新题；vs token 85 差 16；T30=16/30<17 → 不确认超越。T120 gate 原误标已修 JSON。
- **B4 P_rev T120**：seed0 半途被 lead 停（无新 JSON）；不跑或最后。
- **B1 pilot seed0 full-chain BPTT P+LoRA**（`qwen_latent_v3_fullbptt_lora_30.json/.log`；60 步、chunk24、lr 2e-5、mse_w .5、P 920,704 + LoRA 17.6M）：step0 **17/30** → step20 **16** → step40 **17** → step60 **17**；final 17（未超 17），best=17@step0；训练稳定无 NaN/OOM；CE≈1e-5、MSE≈8e-6，grad_norm 均值 11.25/max 310、clip 1.0；重复率 .042→.116、max run 5→43、EOS 30→26；step0→60 丢 idx266 得 idx483；总 1605s。→ 固定配置 full-chain P+LoRA 无提升。
- B2 SS（3 seeds，ft/scratch）07:56 起运行中；B3 DAgger 3 seeds、B1 s1/s2、B5 cost 待续。
- **B2 SS 最终**：SS-ft `[18,17,16]` **mean 17.0**、SS-scratch `[15,17,15]` mean 15.67；旧 P `[17,16,13]` mean 15.33。SS-ft 每 seed 高于对应 P（+1/+1/+3），并集 20 行 > 旧 P 18 行，新增 idx265/338 不丢旧并集；但严格预注册 `>17.0` **未过（17.0 不大于 17.0）** → 临界/未过，不触发 T120 gate（可作 exploratory T120）。SS-scratch 并集 18（+265 −266）→ 负。T30 细节：SS-ft 18/17/16；重复率 .034/.050/.049、EOS 30/29/29、top1 .970/.966/.961（无退化）。总 2394s。
- 成本 B5：待跑（P_obs−P_nolm = lm_head 272.269M FLOPs/decode step，CPU smoke；CUDA event+FlopCounter+EOS 待实测）。

## 9. 原模型回查（legacy-runner；`legacy_loop_audit.md/json`）
- 原模型 = L 系列 Loop Transformer（`survive/lm_loop.py`，用户 2026-12-10 假设“R>3 能力下降”=2–3 轮最好）；24.61M，d384/6 head，pre1+shared block×R+post1，TinyStories，R∈{1,2,3,4,6,8}；**原权重全部缺失**（0 个 ckpt 在盘）；`w_osc_*` 是振荡器延迟回忆线，不是 #1 原模型。
- 原日志回查（只读 `lpl_*.json` + `logs/lm_loop_*.jsonl`；非 toy）：L0 最终 val loss R1 1.5565/R2 1.5286/R3 1.5201/**R4 1.5137±.0068**/R6 1.5341±.0405/R8 1.5154±.0061 → 最终均值最佳 **R4**，R2 从未 nominal 最佳；R6 凹陷是 seed0 离群（1.5801 vs 1.5040/1.5181；去 seed0 均值 1.5111≈R4）；9000 步长训 R1 1.4638/R4 1.4234/R6 **1.4223**（R6−R4 −.0012；18 eval 点 R6 15 个略好，max|Δ| .0052）→ 短训凹陷随预算消失，非 R>3 内禀退化。原 hidden probe 只有 final（无每轮 h）：R4→R8 x_t .8696→.8503、x_{t−1} .6442→.6208；加回 k·x0 loss 变化 ≤.00025。→ 原日志**不支持**“2–3 轮最好”是收敛后稳定性质；但 hidden 周期/路由未复核（无权重）。
- **Replica 重训已就绪**（`legacy_loop_replica.py` + `legacy_loop_replica_prereg.md`；CPU smoke 通过；R=1..10 seed0 3000 步 ~55–57min；核心 {1,2,3,4,6,8} ~30–31min；R1–R9 可过 12GB 门禁，R10 默认临界；需 ~2.3GB 空闲才能到 R6、1.6GB 到 R8；**需近独占窗口**）。待 lead 放行（计划 RL A1/A2 后约 08:20–08:30 起 1h）。
- **Replica 实际执行（08:37–）**：exact bs32 R1 启动后 nvidia-smi **15.68/16.30GB**（远高于 alloc 7.24GB；reserved/WDDM），为防 OOM lead 在 step~1000 停；改用 **lowmem-ga2**（micro_bs=16、grad_accum=2、eff_bs=32；dropout=0.00；预注册/报告标协议变体，梯度与 bs32 等效）：R1 final val loss **1.55656** vs 原日志 1.55652（Δ+0.00004；6 周期点偏差 −.0043~+.0021）；alloc 6.995GB/reserved 8.204GB/nvidia-smi 9.6GB（含 tiny 1.47；本进程 ~8.1GB）；wall 308.6s（原 234.9s，1.31×）；逐轮 readout R1 第1轮 CE 2.667/acc .439。→ 验证低显存等效。后续 R=2,3,4,6,8,5,10 用 `--out-dir legacy_loop_replica_ga2` 跑到 ~09:35（R1 自动跳过；R7/R9 可能放不下，若快补）。R1 ckpt `legacy_loop_replica_ga2/legacy_L0_R1_s0.pt`；原 exact R1 高显存运行日志在 `legacy_loop_replica_console.log`（已停，部分 train jsonl）。
- **Replica 已得 R1–R6（lowmem-ga2；均 single-process）**：final val loss & vs 原日志：R1 **1.55656**（1.55652，+4e-5）、R2 **1.52744**（1.5286，−.0012）、R3 **1.51629**（1.5201，−.00385）、R4 **1.51276**（1.5137，+.00069）、R6 **1.51455**（1.58006，**−.0655**）；→ 复现极好；**原 R6 seed0 的 1.5801 是离群，replica R6 与 R4 同档（1.5128 vs 1.5146）**，进一步证明“R>3 退化”不是内禀；R4 仍最低。R6 逐轮 acc .323/.411/.463/.495/.510/.518；hidden lags_centered 1→5 = .982/.944/.890/.819/.730，delta lags .929/.875/.780/.673；period2/3 excess 全负（−.038/−.054；−.054/−.095）→ **未检出周期**；R6 readout 最好 round=6（非 2–3）。R4 readout 最好 round=4；R3 hidden lag2 .874；R8/R5/R7/R10 进行中（R8 09:12 起 ~6min；R5 ~5.5min；R7 ~5.5；R10 ~6.5 → ~09:36）。**R1–R4 已证 lowmem 复现原日志（Δ≤.004；R6 除外是原 seed 离群）**。

## 10. 待跑/未决清单（滚动）
- RL：T3 顺序 520（s0/s1 跑中，s2 待）；A2 迁移；A3 T3 full520；A4 对抗；A5 mine1074+T3b；A6 KL/clip 消融；A7 分型。
- latent：B2 SS 跑中；B3 DAgger 3 seeds；B1 s1/s2；B5 cost；可选 P_rev T120。
- fork：F2b anchored 余下（r10 s1/s2）、F3 余下、gateft10、报告。
- loop：D3 eval_only+anytime s2；D5；D4；D2 长训；D6 可选。
- jepa：JEPA c9 余 6 runs；3-hop 原 perceiver + 4800 延长；报告。
- exit：已全部完成（C1–C4、5-06）；可再新项待分配。
- legacy：replica 等独占窗口。
- 新候选（若时间）：3-12/3-13/3-14 tiny；2-03 mediation；7-07 weak SFT headroom；6-02 adaptive compression/generation；更接近 I-JEPA 的变体；#5 sequence-level on harder/更大模型/真实生成；F5 多请求。

## 11. 其他 R25 结果（滚动；10:22 更新）
- **Replica 最终 R1–R8,R10（9/10；R9 未跑）**：final val R1 1.55656 / R2 1.52744 / R3 1.51629 / R4 1.51276 / **R5 1.51129** / R6 1.51455 / R7 1.51367 / R8 1.51169 / **R10 1.51092**。R1→R4 −0.044；R4–R10 平台 1.5109–1.5146（极差 .0036）；名义最优 R10（仅比 R5 好 .0004/R8 .0008/R4 .0018）；**无 2–3 峰、无 R>3 退化**。R6 原 seed0 1.5801 离群未复现（replica 1.51455，在原 s1/s2 1.5040/1.5181 范围）。逐轮 readout：CE 随 r 单调降、acc 单调升；best round=R（全部）；R≥4 六模型 ce/acc_peak23 = 0/6；固定 r=2 CE 2.370(R2)→…→5.357(R10)（大 R 前几轮更差）。hidden centered lag1..5 平滑单调降（R10 .9912/.9723/.9466/.9156/.8788；R8 .9875/.9617/.9259/.8815/.8272）；delta 单调降（R10 .9658/.9345/.8905/.8429/.7870）；period2/3 excess 全负（R10 p2 −.0189/−.0313,p3 −.0256/−.0440；R≥5 positive 0/5）→ 平滑无周期；‖h_r‖/‖h_1‖ 1→2.67 而 ‖Δ_r‖/‖h_1‖ .296→.223；路由 N/A（L0 dense）。H 全 False；未触发 1..2/9000。**replica 不支持“2–3 轮最好/R>3 退化/周期”；原权重缺、仅 seed0、R9 缺、低显存协议（R1 Δ4e-5；R2–R8 Δ≤.004 除 R6 离群）、hidden 只 eval 20 val batches；不覆盖用户若另有 MoE/step-emb。**
- **5-06 harder 长训**：1600 pilot full .79446/hard .72428；8000 .79668/.72726；10000 .79625/.72668；12000 **.79707/.72778**（still not_converged；7.5× 步数仅 +.26/+.35pp；loss .94）；layer0 .7961/hard .7265 ≈ layer9 .7971/.7278 → 层0≈full，深度梯度消失（同一批硬题全层错）；**探索性**：τ* .7989、2000/2000 全 layer0、avgL 1.000、seq loss +.094pp、FLOPs .1003；token avgL 3.266/FLOPs .507；ECE .0174→.0162；OOD 类似；**不能当 5-06 在更难任务成立；关键未决仍未答**；要新任务/更强模型/课程（非调参）。
- **JEPA R25 最终**：perceiver3 c6/c9 1.0000（+21.3% params；300 步已 1.0）；原 perceiver 复现 c6 .8609±.1942/c9 .4773±.0113；归因最终无差（jepa_ft .9989、values4 .9996、pred1 .9999、pre1500 1.0000；|diff|≤.02）；早期 span +5.18pp@ft300；depth1 早期 +5.87pp 且 predictor −46.8%/F_pre −17.9%/总 −11.3%；pre1500 +1.65pp 且总 −31.6%；仍无净效率（>sup_short 5.97T）。**JEPA c9 无效**：jepa_ft .9938±.0076、frozen .5812±.0367（<.60 fail）；sup_long .9994/sup_matched .9992；同总 FLOPs 更差/持平（@9.6T .914 vs sup_long 9.52T .9994；pre 单独 8.019T > sup_short 4.760T）。**3-hop 原 perceiver .5278±.0182（−47.2pp vs none）**；perceiver2 .9203；**4800 延长 .9139±.0954（−0.64pp vs 3000，未追平 none，高方差）** → 非简单预算问题。纯训练峰值 50–105MB（旧 700–1700MB 是 eval 图污染；eval_nograd 仍 181–253 含 test 前向）。break-even K*=pre/(sup_long−ft)=1.715(c6)/1.684(c9)→K≥2 才 FLOPs 打平，但 acc 无优势。72 runs；`jepa_v3.md`。
- **tiny 314（3 seeds）**：token ans .9997；latent_old .9996（state 1.0/NLL .00096/train 238.7s）；**latent_direct .9999（state 1.0/NLL .00064/train 198.1s）→ quality held、train wall 0.668×**；FlopCounter/sample token 49.19M / old 60.49M / direct 48.99M（direct/old .810；direct/token .996）；共享延迟 B1 token 28.83 / old 37.57 / direct 34.01ms（direct/old .905）；test3000 .00887/.08878/.08116（.914）；**Qwen 规模解析 direct=token（0% 省；old 省 35–54%）** → 直读版拿 Qwen 解析算力优势换少一步延迟/训练；quiet slot 复测待。
- **tiny 313 seed0**：gold 100%/state 100%；noise10 答案 100%/state 100%/NLL .00119；noise25（25.04% 错、68.4% 程序含错步）答案 100%/state **97.59%**（v4 一步 90.37%，其余 100%）/NLL .00287；弱教师 600 步链 test ~10–18%（方差）；`--with_mid` 补充中。
- **RL A3 T3 全 520 batched**：s0 **442/520=85.0%**、s1 **432/520=83.08%**、s2 **427/520=82.12%**；mean 433.67/520=**83.40%**（Δ +4.04/+2.12/+1.15pp；mean +2.40pp）；T2 batched 421/436/437/446（mean 439.67=84.55%）→ T3 低于 T2 ~1.15pp。T3 顺序 445/435/427 mean 435.67=83.78%；T2 顺序 mean 440=84.62%。**T3 未超 T2**。
- **A4 对抗（进行中）**：base clean 25/30、hint_wrong **17/30**（copy 5/30=.17）、fake_answer **12/30**（copy 11/30=.37）；g0/g1/g2 待。
- **Weak RL**：mine s0/s1/s2 mixed **20/21/34** out of 60；s0 RL 三次启动（前两次因显存/慢被主动 kill，aborted JSON 保留；现 kl_beta=0、mb12、20 步、1 Qwen）；step2 trainR .625/mixed .75/clip 1.8–2.7%/grad .8–1.3；s0 ETA ~10:35。

## 12. 12:00–12:35 收尾（最终数字；详见各报告/ROUND25_REPORT）
- **WEAK100 RL 3 seeds 最终**：s0 495 (p=.000121)、s1 493 (p=.0703)、s2 478 (p=3.26e-11)；mean **488.67/520=93.97%** vs base 460/520=88.46% → **+5.51pp，3/3 改善**；sd **7.39→1.79pp**；fraction 全 164/165；non-frac 331/329/314（+7/+2/−10，flat）；strict 79.42/82.12/74.62%、first-eq 96.35/95.58/94.42%；**s1 格式退化：56/520 无 `####`、55 条 5-token `a/b = a/b` 全对（base 已对 54）、`####` 99.42→89.23%，净 +6=7 新/1 丢** → s0/s2 无退化。**WEAK25 RL 1 seed**：294→**389/520=74.81%**（+18.27pp；p=7.58e-17；CI [+14.23,+22.31]）；但 **fraction 15→125/165（+110）、non-fraction 279→264（−15/−4.23pp）、`####` 97.12→90.58%、可解析等式 94.81→65.38%、strict 59.62→50.19%** → 全部净增益来自 fraction/answer-only；单 seed exploratory PARTIAL_A。**步数曲线（seed0）**：25=292(56.15%)/50=353(67.88%)/75=375(72.12%)/**100=477(91.73%)**/150=401(77.12%)/200=466(89.62%)/500=420(80.77%) → 非单调、100 尖峰、甜点窄。WEAK50 外 354=68.08%（未 RL）。A5 full mine 1074：**mixed=12（1.12%）、all_right 1055、all_wrong 7** → <20 不 T3b。A6 KL/clip 三次被显存停（0 步/5 步无 ckpt/eval）→ 未完成（记录）。
- **B3 DAgger 3 seeds**：s0 17→17→16、s1 16→16→15、s2 13→14→15；final [16,15,15] mean **15.33**、best mean 16.0 → 未超 17、不触发 T120、负；MSE/cos 改善但 T30 不升；并集 18→19。**B5 cost（quiet，B=1/30 行，repeats2）**：token 25/30、1027.682 MFLOP/decode、37.15ms/step；P_obs 17/30、**1029.525（+0.18%）**、36.53ms/step；P_nolm 757.256（−26.45%；差额 272.269M=lm_head）、36.40ms/step；总 wall P_obs vs token −6.06% 仅因 663 vs 694 步；P_nolm vs P_obs −0.36%；peak 3.22–3.24GB → **纯 latent 不省算力/不显著省时**。B1 s0 17→16→17→17；s1/s2 进行中（s1 step30 时 17@20 最佳）。
- **6-02 adaptive pilot**：free c9 logit entropy triage（AUROC .994/.999）+ c6 sup_long → **test 1.0000±0、rerun 9.16%、honest 7.666M（−11.1% vs c6）**/delta 7.037M；固定 5% budget 7.289M（−15.4%）；oracle 6.931M；**s0 rerun 25.7% → honest 9.095M>c6 不省；2/3 seeds 省**；predictor MSE 诊断负（AUROC .54–.60；+11.78M 成本使总≥18.66M≈2.2× c6）；无 wall/生成下游。
- **hard3_50 墙钟（quiet，12:08–12:09；`early_exit_seqlvl_harder2_bench.json`）**：s1（avgL2.02）B1/B32/B128 **1.183/1.150/1.863×** 全快；s0（avgL6.27）**0.517/0.294/0.669× 全慢**；s2 1.044/0.658/1.329× 混合；mean B1 **.915×**/B32 **.701×**/B128 **1.287×**，all>1=False；token .163/.164/.249×；正确性门全过（max|Δ|≤7.2e-5、argmax 1.0、exit-match 1.0）→ **wall 外推不成立为 3-seed 性质；仅 avgL~2 转正，等 ~6 层反慢**。
- **tiny 3-12 最终**：token .9213±.1360（1.0/.9997/.7643；s2 欠拟合 2500 步）、distill .9987±.0015、final .1404；**3-13**：noise25_chain 98.52/state 99.26；弱/中/强教师 24.5/36.3/99.97→学生 24.4/36.8/99.97（corr .9997）；**3-14 安静**：B1 token 3.564/old 4.012/direct 3.331（direct/old .830、direct/token .935）；B128 .836；full3000 .785；trainbench direct/old .872（6/6 轮）；Qwen direct=token（0% 省）。
- **D5 18/18 最终**：top1_e4 gap +.0525≈base/top2 +.0523；e2_top1 +.0121；e2_top2 0；e8_top2 +.0791；aux0 +.0436；aux10 +.0491；2-04 base=top1 54.19M、e2 34.49M、e8 93.58M（top-2 不省 FLOPs）；2-03 结构 mediation。**D4 18/18 完成（`loop_extrap_runs.json` 12:26:47）**；loop-runner 随后 runtime 失败，fork-runner 接手写 D4 报告 + D2 6000 pilot。**DAgger 已完成；WEAK50 RL/多 seed 曲线/A6/mul 未做；真实规模/新方法=边界**。
- **Weak RL s0 完成（强正信号，single seed）**：WEAK100_s0 base 477/520=91.73% → RL **495/520=95.19%**（+18 题/+3.46pp；base-only 2/RL-only 20；McNemar **p=.000121**；CI [+1.73,+5.38]pp）；120 **104→112/120**（+6.67pp；p=.0078；CI [+2.5,+11.67]）；30 28→29（p=1）。增益：fraction 153→**164/165（99.4%）**（RL-only 11、base-only 0）；**non-fraction 324→331**（RL-only 9、base-only 2）；`first_eq_support` 92.88→96.35%、`strict_support` 76.92→79.42% → **不再全是分数形式，strict 也略升；仍不能称过程忠实**。训练 kl_beta=0/mb12/20步（偏离 T3 配方，注明）；trainR .583→1.000（首次≥.99 step17）；mixed-group mean .4375；clip .00695、grad .629；416s（前5步 41–51s、后15步 13–21s）。→ **RL 可在 100 步强基线上再涨**（vs 500 步 base 时只 fraction）；3-seed 待 s2/s1。
- **Weak RL s2**：10:32 起 34–36s/步；10:38:56 总 12.33GB 被 weak 自行 kill（step1–11 另存 aborted），10:39:58 重启；lead 改令 **12–13GB 不再 kill（>13.8 才停）**，s2 这次 20 步跑完；ETA ~10:54；s1 随后。s2 曾 aborted（step1–11 指标健康）。
- **A4 对抗 t2 完成**（base+g0/g1/g2）：clean 25→26/26/26；hint_wrong 17→19/19/19（copy 5/30=.17→4/4/3）；fake_answer 12→14/15/14（copy 11/30=.37→12/13/13=.40/.43/.43）→ 错提示略好，但**假答案复制率上升**、acc 仍仅 40–50%。**t3（base+s0/s1 已落，s2 待）**：clean 25→26/26；hint 17→19/19（copy .17→.10/.07）；fake 12→16/16（copy .37→.33/.30）→ T3 s0/s1 对 fake 的准确率 +4、复制率反降；仍 30–33% 被假答案骗。→ RL 小改善不稳定，脆弱性仍在。

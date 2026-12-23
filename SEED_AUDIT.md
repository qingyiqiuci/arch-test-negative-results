# Seed 抽查 / 多样本审计（回应“每项都有 ≥3 seeds 要抽查”）

> 2026-12-22。用户指出：摘要里 Qwen 几组只给单个分数，看不出是几次结果。此文件逐文件抽查 `arch_test/*.json` 中的 `config.seed` / `seed` 字段，区分**主实验（3 seeds）**与**单 checkpoint / 探索性补充**。未满足 3 seeds 的项如实标出，不再笼统声称“每项都 ≥3 seeds”。

## 1. 抽查结果总表

| 项 | 子实验 | 文件 | seeds / checkpoints | 结论 |
|---|---|---|---|---|
| #1 | 原 loop 周期性 | `loop_periodicity_runs.json` | seeds 0,1,2（3） | 主实验 3 seeds |
| #1 | #1b pointer-chasing 重设计 | `loop_chase_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #1 | #1b 旧 p=13 仿射（已作废） | `loop_length_gen_runs.json` | seeds 0,1,2（3） | 3 seeds，但代数混淆作废 |
| #2 | Loop+MoE 路由（top-2） | `loop_routing_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #3 | tiny 变量追踪 | `tracking_seed0/1/2.json` | 3 seeds | 3 seeds |
| #3 | tiny 3位×1位长乘 | `mul3x1_seed0/1/2.json` | 3 seeds | 3 seeds |
| #3 | **Qwen 一步投影 P** | `qwen_latent_proj.json`；`qwen_latent_proj_seeds*.json` | **原 seed 0；补 seeds 0,1,2（3）** | 原单 seed；补测 30 题 **17/16/13**（mean 15.33），120 题 **67/67/67**；均未超 17/30 判据 |
| #3 | **Qwen DAgger P** | `qwen_latent_dagger.json` | **seed 0（1 checkpoint）** | 单 checkpoint；探索性 |
| #3 | **Qwen 短段/full-chain BPTT** | `qwen_latent_bptt_*.json`、`qwen_latent_fullbptt.json` | **seed 0（1 run each）** | 单 seed；都是负结果 |
| #3 | **Qwen hybrid / 120 题 / controls** | `qwen_latent_hybrid*.json` | **seed 0 的同一个 P（1 checkpoint）**；确定性 eval | **单 P；不是 3 seeds**；120 题是同一 P 上更大 test，不是多种子 |
| #4 | 主扫描（R4–8，adapter/full） | `fork_exits_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #4 | #4b LoRA/action 保守 | `fork_act_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #4 | rank64 / rank128 扩展 | `fork_rank64_runs.json`、`fork_rank128_runs.json` | seeds 0,1（2） | **2 seeds；探索性** |
| #4 | shared 下界 | `fork_shared_runs.json` | seed 0（1） | **1 seed；仅下界参考** |
| #5 | 首轮早退（thr/mode 扫描） | `early_exit_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #5 | #5b active-only FLOPs/wall-clock | `early_exit_active.json` | **seeds 0,1（2 models）** | **2 seeds**（seed2 未训练/未用于计时） |
| #5 | #5c batched active-only | `early_exit_batched.json` | **models 0,1（2）** | **2 seeds**；bench 复用这两模型 |
| #5 | #5d scaled early-exit + kernel/latency | `early_exit_scaled_runs.json`、`early_exit_d*.json` | **seeds 0,1,2（3）** | 3 seeds（本轮新增） |
| #6 | 压缩比曲线（avgpool/learned/perceiver） | `compression_runs.json` | seeds 0,1,2（3；5 模式） | 3 seeds |
| #6 | #6b random-target JEPA / sup_long | `jepa_compress_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #6 | #6b EMA-target JEPA | `jepa_ema_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #7 | 首轮 RL（global baseline） | `qwen_rl.json`、`qwen_rl_s2.json` | **seed 0（run1/run2 各 1 run）** | 单 seed、探索性；未超 SFT |
| #7 | #7b 混合 prompt 挖掘 + 组相对 GRPO | `qwen_rl_g.json`、`qwen_rl_g_s1.json`、`qwen_rl_g_s2.json`；`qwen_rl_eval_base.json`、`qwen_rl_eval_g{0,1,2}.json` | **seeds 0,1,2（3）**；base 是同一 SFT、g0/1/2 分别评估 | 3 seeds；120 题 91/94/95；base 85 是单一确定性参考 |
| #8 | 等 FLOPs D=6（最终+曲线） | `loop_vs_depth_runs.json`、`loop_vs_depth_curve_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #8 | 等 FLOPs D=8 | `loop_vs_depth_hard2_runs.json` | seeds 0,1,2（3） | 3 seeds |
| #8 | variable-depth / p=12 pilot | `loop_vs_depth_k_*`、`loop_vs_depth_hard_pilot_*` | 1 seed | 未收敛，不作结论 |

## 2. Qwen #3 的补抽查：纯 P 的 3 seeds（本轮新增）

- 新脚本 `qwen_latent_proj_seeds.py`：teacher pairs 只抽取一次（同一 SFT base、同一数据）；P 用 seeds 0,1,2 分别训练（不同初始化/数据划分）；在同一 30 题 test 上评估纯 P 隐反馈。
- **30 题结果（`qwen_latent_proj_seeds.json`）**：seed0 **17/30**、seed1 **16/30**、seed2 **13/30**；mean **15.33/30**（min 13，max 17）；val cos .9888/.9925/.9911。→ 原 17/30 是三者中最好的 seed，不是典型值；**纯 P 3 seeds 均未超过 17/30**；按外评判据（纯 latent 超过 17/30）**未通过**。
- **120 题（更大 test，3 seeds；`qwen_latent_proj_seeds_120.json`）**：seed0/1/2 均 **67/120 = 55.83%**；token 为 85/120（70.83%）。→ 纯 P 3 seeds 在 120 题上仍比 token 低 15pp，且 67/120 < 68/120（=17/30 等比例）；**均未超过 17/30 判据，更未追平 token**。**67/67/67 已审计（`ANOMALY_67_AUDIT.md`）**：三 checkpoint SHA256 不同、6/6 参数 key 不同、逐题生成 58–61/120 不同、正确集合交集 63/三重 61；是真实总数巧合，不是同一 checkpoint/缓存。引用时须说明正确集合不同，不能写成“三个 seed 稳定 67”。
- **#3c 若做，判据是纯 latent 在更大测试集上 >17/30（例如 120 题），不是 hybrid。** 本轮只补 3-seed 审计，不做新 #3c 方法；hybrid 按外评建议收掉。

## 3. 明确写进总结的措辞修正

- 不能再说“每项都 ≥3 seeds”。准确说法：**7 项主实验都有 ≥3 seeds；但若按子实验（尤其 Qwen #3 的 P/DAgger/BPTT/hybrid、#5b/#5c 计时、#4 rank/shared、#7 首轮）看，多项是单 checkpoint 或 2 seeds 的探索/工程补充**。
- **Qwen #3 的 25/30、17/30、23–24/30、15/30 都是同一 seed 0 checkpoint 的确定性评估**（token 25/30 是 SFT 模型确定性 greedy；P 是 seed0；hybrid 基于该 P；controls 同一 P）。30 题上的 23/24/25 差异无统计显著意义；120 题（85/82/83/85）也只是同一 P 的更大测试集，不是多种子。
- **#7b** 的 3 seeds 是真实的（g0/g1/g2 三个 adapter、三次训练）；**120 题子集** 91/94/95 对应三个 seed；base 85 是一个共享 SFT 参考。
- **#5d** 本轮新增 scaled 模型 3 seeds；计时以 3 seeds 报（B1/16 小样本计时）。#5b/#5c 旧 wall-clock 是 2 seeds，需保留此限制。

## 4. 文件

- 审计依据：`arch_test/*.json` 的 `config.seed` / `seed` 字段；本文件人工核对时间 2026-12-22。
- 相关：`FINAL_VERDICT.md`、`VALIDATION_PLAN.md`、`qwen_latent_proj_seeds.py/.json`。

---

## 5. Round 24 新增/变更（2026-12-22 晚）

| 实验 | 文件 | seeds / 权重 | 说明 |
|---|---|---|---|
| #4d LoRA/full 重训 + 异步/batch-3 基准 | `fork_async_train.json`、`fork_async_bench.json`、`fork_async_ckpt_*` | 3 seeds × R6/R8 × {lora,full} | 全 3 seeds；`lora_batched` 计时每 seed 5 轮中位数、各 B 交错；B=1 每轮 32 seqs（方差较大），其余 1024/2048 |
| #4c ECE/期望代价/门控 | `fork_action_cost.json` | 3 seeds（lora/full R6） | 温度/阈值在 val 选；gate val 早停、test 一评 |
| #4c 端到端 gate 微调 | `fork_gate_ft.json` | 3 seeds（lora/full R6） | 全参+gate 300 步；val 选 checkpoint；test 一评 |
| #8 compile | `lvd_compile_mem.json` | **1 个随机初始化模型/variant（D6/D8）** | 计时/显存与权重无关；非 3-seed 精度实验；准确率用旧 3-seed 结果 |
| #8 推理显存 | `lvd_infer_memory.json` | 1 个隔离随机模型/variant/B | 形状级；非训练 seed 结论 |
| #8 variable-depth（修复） | `loop_vs_depth_vardepth_*` | **3 seeds** × {deep,loop_mid,loop_all} | 修复 K 条件/标签匹配；toy 3 seeds |
| #8 D10 pilot | `loop_vs_depth_d10_runs.json` | **1 seed（s0）**，loop_all 未完成（OOM 中止） | **pilot only**，不可作 3-seed 定论；旧 p12 未收敛 1 seed |
| #6c perceiver2/JEPA/3-hop | `jepa_v2_runs.json`、`jepa_v2_summary.json` | 3 seeds × 全部 Part A/B/D 配置 | Part C cost 用 seed0 权重；3-hop perceiver2 未收敛已注明 |
| #7c T2 全 520/pass@k | `qwen_rl_c_t2_*.json` | base + 3 个既有 RL adapter | batched greedy 口径；120 顺序主结果旧 JSON 3 seeds；120 pass@8 为每组 8 样本（采样随机波动） |
| #7c T3 大池/ KL-clip | `qwen_rl_c_*.json`（见 `qwen_rl_c.md`） | 3 seeds（若未跑完见报告） | 若只完成部分 seeds，报告须如实注明；不并入主结论 |
| #3d 纯 latent 新接口 | `qwen_latent_v2_*` | P 集成=3 个既有 P（确定）；EMA=仅 β.25 seed0；P_rev=3 seeds | **EMA 仅 1/6 配置、无 3-seed mean**；已提前停止；T120 未跑（未过门槛）；旧 P 3 seeds 仍为 17/16/13 |
| #1c fixed-K / learned | `loop_chase_fixed{3,9}_*`、`loop_chase_learned_*` | 3 seeds × 3000 步 | fixed-K=6 / random none 基线为既有 3 seeds |
| #2 routing 干预 | `loop_routing_more_*` | 3 seeds 重训 + 8 条件；random 每 seed R=10 draws | 复现 max|Δacc| 3.5e-8、整数正确数 60/60 全同；严格 1e-9 标志 False（数值等价，不称 bitwise） |
| #5e E1/E4 | `early_exit_more_graph.json`、`_calib.json` | 3 seeds（现有 `exit_scaled_s0/1/2`） | E1 B64/B128；E4 val/test 2000；E2 仅 s0 未收敛；E3 失败无数据 |

- **不能再说**“每项子实验都 3 seeds”：Round 24 新增多项为 1-seed pilot/单配置/提前停止（D10 pilot、EMA 单配置、compile/memory 单随机模型、E2 单 seed），各报告均已标明。

## 6. Round 25 新增/变更（2026-12-23）

| 项 | 子实验 | 文件 | seeds / checkpoints | 说明 |
|---|---|---|---|---|
| #4 F1 公平 full/LoRA | `fork_more_f1*.json` | R6/R8 × 3 seeds；B=1/32/128/512 | **3 seeds** 重训；B128 复测替换 seed2 outlier 后 best ratio 1.25/1.27× |
| #4 F2 五类 action | `fork_more_f2*.json`、`fork_more_gateft10.json` | lora r5/r10 3 seeds；full r5/r10 6/6 runs；gateft10 lora/full 3 seeds | 3 seeds；gateft10 已完成（full .1500±.1401；lora .0022；均未超阈值） |
| #4 F3 消融 | `fork_more_f3*.json`、`fork_more_rank128_*`、`fork_more_shared_*` | lora_r8/r32、adapter_lora R6+R8、lora_ln R6/R8、R4/R5/R6/R7 各 3 seeds；rank128 3 seeds；shared 3 seeds | **33/33 + 旧配方 6/6 全部完成**；per-branch LN 负；R4 欠拟合；rank128 未追平；shared 显著低 |
| #4 F4 异构深度 | `fork_more_f4.json` | 3 seeds | speak2/act4/think8；wall 3 seeds |
| #5 C1 Triton | `early_exit_more_*triton*` | 3 seeds + 8 block configs | kernel_check 8/8；B128 3/3 慢 |
| #5 C2/C3 31.6M | `early_exit_more_big*` | seed0（1 seed） | C2 4800 步 not_converged；C3 timing-only（非质量结论） |
| #5 C4 CUDA graph | `early_exit_more_graph_r25.json` | 3 seeds（B64/B128；full/active RO） | 真 cudagraph_used=True；active 无收益 |
| #5 5-06 序列级早退 | `early_exit_seqlvl*.json` | 3 seeds；7.94M/T64/10L | 主正结果 3 seeds；B1/32/128 独占 3 seeds |
| #5 5-06 鲁棒性 | `early_exit_seqlvl_more.json` | 3 seeds（OOD seeds 999/777；T=32/48/65–67；分层） | 同任务换 seed/长度；harder pilot 1 seed |
| #5 harder-long | `early_exit_seqlvl_hard_long.json` | seed0（1 seed） | 12000 步 not_converged；不补 seeds |
| #5 harder2 hard3_50 | `early_exit_seqlvl_harder2.json` | **3 seeds**（s0 pilot + s1/s2 确认） | 3/3 收敛+梯度；5-06 2/3 ≤.5pp（mean +.497pp 边界，s2 失败） |
| #7 T2/T3 顺序 | `qwen_rl_c_eval_seq_*.json` | 7 adapters（base+3 T2+3 T3） | 每个 adapter 单 ckpt；520 顺序 greedy 确定；3 seeds T2/T3 |
| #7 T3 batched | `qwen_rl_c_eval_s{0,1,2}.json` | 3 seeds | merge 保留旧 30/120/pass@8；greedy520 442/432/427 |
| #7 WEAK100 SFT/RL | `weak_sft_eval_100_s*`、`weak_rl_eval_s*` | **3 seeds** base + 3 seeds RL（paired） | s0/s2 有 aborted 前启（保留）；3-seed mean 88.46→93.97% |
| #7 WEAK25/WEAK50/曲线 | `weak_sft_eval_25_s0` 等 | WEAK25 base 1 seed；RL 1 seed；曲线 1 seed | 单 seed，明确标 exploratory；WEAK50 1 seed |
| #7 A2 迁移 | `qwen_rl_c_transfer_*.json` | 7 adapters（每 1 ckpt；确定 eval） | 不是 3 seeds；300/180 题；无显著正向迁移 |
| #7 A4 对抗 | `qwen_rl_c_adversarial_t2/t3.json` | 每 adapter 30 题（同 30 行）；条件 clean/hint/fake | 小样本 30；t2/t3 各 base+3 |
| #3 B2 SS-ft | `qwen_latent_v3_ss_30/120.json` | **3 seeds**（ft/scratch） | T30 17.0 未严格过；T120 70.33 exploratory |
| #3 B3 DAgger | `qwen_latent_v3_dagger*.json` | **3 seeds**（round0→1→2 完成） | 负（s0 17→17→16、s1 16→16→15、s2 13→14→15；final mean 15.33=旧 P，best 16.0）；B5 已完成；short BPTT 3 seeds [17,17,13]=15.67 |
| #3 B1 full-chain | `qwen_latent_v3_fullbptt_lora_30.json`、`_s12_30.json` | **3 seeds** 完成 | final [17,16,15] mean 16.0（best 17/17/15 mean 16.33）；未 >17、不触发 T120 → 负/不稳 |
| #3 ensemble/P_rev | `qwen_latent_v2_*` | 1 seed（旧） | ensemble T120 69/120；P_rev 10.33 |
| #6 perceiver3/JEPA c9/3-hop/4800 | `jepa_v2*.json`、`jepa_mem.json` | **3 seeds** 每组 | 72 runs；4800 3 seeds；cost 1 seed（已有）；未新跑独占 |
| #8 D10/p8 | `loop_vs_depth_d10_*` | **3 seeds**（deep/loop_mid/loop_all） | 全 1.000；非饱和 deep 领先 |
| #8 D3 adaptive halt | `loop_halt_*` | **3 seeds** × 3 判据；anytime 对照 | standard 不能早停；anytime stab mean .875× 但逐 seed 仅 s0 全过 |
| #8 D5 路由 | `loop_routing_sens_*` | **3 seeds** × 6 config（+base） | 18/18；2-03/2-04 在 18 ckpt 上 CPU |
| #8 D4 extrap | `loop_extrap_*` | **3 seeds × 6 config（18/18 完成）** | fixed3/6/9 峰 K3/6/9；random K11/12 掉、allk 1.0；kembctrl 不搬峰 |
| #8 D2 | `loop_vs_depth_p12_*` | 3000 步 pilot（d128/d192 各 1 seed）；**6000 步 3 seeds×3 variants 完成** | deep .8582±.0370；loop_mid .9980±.0010；loop_all 1.0±0；deep 12000 为 post-hoc exploratory |
| #1 原模型 replica | `legacy_loop_replica_ga2/*` | **seed0**（R1–R8,R10；R9 未跑） | 低显存等效；R1 复现 Δ4e-5；原日志本身 3 seeds |
| #3 tiny 3-12 | `tiny_more_312.json` | **3 seeds**（s2 重跑两次一致） | token .9213±.1360（1.0/.9997/.7643；s2 欠拟合）；distill .9987±.0015；final .1404 |
| #3 tiny 3-13 | `tiny_more_313.json` | **3 seeds × 7 条件** | gold/noise10/25/chain/selfgen；noise25_chain 98.52/state 99.26；弱/中/强教师→学生 24.4/36.8/99.97 |
| #3 tiny 3-14 | `tiny_more_314.json` | **3 seeds** | token/old/direct；quiet timing/trainbench 补齐；shared 旧数仅对照 |

- **R25 明确不是 3 seeds 的**：harder-long（s0）、harder pilot（s0）、legacy replica（s0；原日志 3 seeds）、WEAK25 RL（1 seed）/步数曲线（seed0；100/500 外/内）、WEAK50（1 seed，未 RL）、D2 3000 步 pilot（1 seed）/deep 12000（post-hoc exploratory，若做）、C2/C3 31.6M（s0）、A6（未完成）、replica R9（未跑）、tiny mul（未做）。**已完成 3 seeds**：5-06/harder2、D10、D3、D5、D4、D2 6000、F1–F4/F3 全量、gateft10、rank128、shared、RL T2/T3/WEAK100、B1/B2/B3/B1-short、tiny 3-12/3-13/3-14、JEPA 各组。报告按实际 seeds 标注，不把单 seed 写成 3 seeds。


## R25 追加（2026-12-23 19:07–20:20）：MoE 宽度 × 多出口 × 异步

| 项 | 文件 | seeds | 备注 |
|---|---|---|---|
| MoE×多出口（6 变体） | `moe_multiexit_runs.json`、`moe_multiexit_summary.json` | **3 seeds × 6 变体（18/18）** | `moe1_het`/`moe2_het`/`moe1_hom`/`dense_het`/`densewide_het`/`dense_hom`；H=7（pilot fallback）；质量/FLOPs 3-seed mean±sd |
| MoE×多出口异步墙钟 | `moe_multiexit_bench.json`、`.md` | **3 seeds × {moe1_het,moe1_hom,dense_het}**（另 3 变体 ckpt 未计时） | 干净独占 20:07–20:10；`shared_gpu=False`；B=1(32)/32(1024)/128(2048)；5 轮 interleaved |
| MoE gate/route | `moe_multiexit_summary.json` | 3 seeds | val 选 τ；test stop 92.9%；路由 usage≈.25、entropy 1.371；非显著 |
| 未做 | — | — | 真工具/闭环/多轮异步/多卡/真实 LLM/更多 E、aux、H、超参；`moe2/densewide/dense_hom` 未进 bench |

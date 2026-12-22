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

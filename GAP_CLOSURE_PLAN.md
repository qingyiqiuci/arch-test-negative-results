# GAP_CLOSURE_PLAN.md — 按用户“把没做的都做完”的收口执行台账（Round 24 最终版）

> **Round 25 更新（2026-12-23）**：本文件保留 Round 24 状态；R25 对 GAP_AUDIT 63 条的逐项最终审计/状态/剩余边界见 **[`ROUND25_GAP_CLOSURE.md`](ROUND25_GAP_CLOSURE.md)**，R25 结果总报告见 **[`ROUND25_REPORT.md`](ROUND25_REPORT.md)**，验收增补见 `FINAL_VERDICT.md §8` / `NEGATIVE_RESULT_RECORD.md §0.2`。R25 主要关闭：5-06 序列级+harder2（质量 2/3；墙钟仅 s1）、F1 公平 full/LoRA 反转、F2/F3/F4、RL on WEAK100 3 seeds + WEAK25 1 seed + 曲线、纯 latent SS-ft 临界/B3 负/B5 成本、JEPA c9/3-hop/4800/6-02、legacy replica、tiny 3-12/13/14。仍有 A6/WEAK50 RL/3-11/5-04/6-04/新方法/真实规模等边界（详见 ROUND25_GAP_CLOSURE）。

**建立**：2026-12-22 22:20；**最后更新**：2026-12-22 23:41（Asia/Shanghai）。**依据**：`GAP_AUDIT.md`（63 条编号缺口 + Top 10）。
**原则**：文档中凡“可验证实验/补测/补 seed/明确可选项”的缺口，逐项给出可核验结果（正或负）；纯范围声明（AGI、真实多模态、真实 LLM、Qwen 全参预训练等）不硬做，只保留边界。实验先写判据，失败保留；所有新数字落 JSON/log + 报告。

## 1. 状态总表

| 审计项 | 内容 | 本轮动作与关键结果 | 状态 / 文件 |
|---|---|---|---|
| 4-01 / T1 | 异步/并行分支 wall-clock、TFO/TTA | `fork_async.py`：重训 LoRA/full R6/R8×3 seeds；serial/stream/batched；B=1/32/128/512 | **完成**。CUDA streams 无收益（总 0.96–1.12×、TFO 0.96–1.14×）；同步 batch-3 向量化 LoRA 相对串行 LoRA 0.46–0.50×（B≤128），相对当前串行 full 0.77–0.905×（B≤128），B512 1.39–1.40× 慢。`fork_async.md`、`fork_async_bench*.json/log` |
| 4-02 / T5 | 行动 ECE/温度/非对称弃权 | `fork_action_cost.py`：温度/ECE；5:1 期望代价；冻结 backbone gate；`fork_gate_ft.py` 全参+gate 微调 | **完成（部分边界）**。ECE full .0070→.0041、LoRA .0010→.0003；期望代价 full 阈值/校准/gate .0657/.0637/.0794；端到端 FT gate .0772 vs .0616 → 未超阈值；真实动作/完整 5 类非对称分类未做。`fork_async.md §6`、`fork_action_cost.json`、`fork_gate_ft.json` |
| 4-03 | full 3-seed 复测 | 同 #4d 重训 full R6/R8 | **完成**。full R6 .9916、R8 .9967；LoRA .9995/.9983；同档/略高，不能称严格更优 |
| 4-04/4-05 | rank/位置消融、rank128 第 3 seed、shared 等 | 按审计“低优先可选”；未做 | **未做（已标 exploratory/可选）**；不并入主结论 |
| 1-02 | fixed-K=3/9 phase-lock | loop-runner：3 seeds×3000 步 | **完成（正）**：fixed3 K3 .633（[3,3,3]）；fixed9 K9 .892（[9,9,9]）；fixed6 K6 .590（[6,6,6]）；P1/P2 PASS；K-emb OOD 边界。`loop_more.md`、`loop_chase_fixed{3,9}_*` |
| 1-03 | random-K + learned step-emb | 3 seeds×3000 步 | **完成（负）**：短 K K1/2/3 .298/.545/.744 vs none .343/.586/.790；Δmean −.0439（阈 +.08）→ L1 FAIL；K≥6 仍饱和。`loop_chase_learned_*` |
| 1-04 | 自适应 halt / K>10 外推 / k_emb OOD | 未做（明确列在 `loop_more.md` §8） | **未做（低优先，已声明）** |
| 2-01 | 路由 8 条件干预 | `loop_routing_more.py`：3 seeds 重训 + 8 条件 | **完成**。natural A5–10 1.0000、forced .9477、freeze2_only .9989、freeze2_k2_readout 1.0000、random_from2 .9177、random_all .6966、fixed_01 .4891、fixed_loop1_group .5654；3/3 seeds 方向一致；复现整数正确 60/60、loss 逐位同（严格 1e-9 标志 False，数值等价）。`loop_more.md`、`loop_routing_more_*` |
| 5-03/5-01 | reduce-overhead/CUDA graph；31.6M；Triton kernel；val-ECE | exit-runner：E1/E2/E3/E4 | **完成（多为负/失败）**：E1 reduce-overhead 编译 `OverflowError` 未生成 graph；手写 full CUDA graph .0631/.0452ms（慢于 compiled_full .0564/.0412）；active 最优 .142–.159ms；speedup .257×/.276×，any_active_faster=False。E4 τ*=.4/.1/.1（pooled .3），ECE raw .004–.006→val-T ≤.001，无时间收益。E2 31.6M full .7282 未收敛（n=1，未 bench）。E3 Triton shared-memory `OutOfResources` 失败（未验证）。`early_exit_more.md`、`early_exit_more_*` |
| 6-01/6-03/6-04 | 前端 FLOPs/墙钟；多层 perceiver；JEPA/多块 mask/长训；3-hop | jepa-runner：`jepa_v2.py`、`jepa_cost.py`（33 runs + 独占成本） | **完成**。perceiver2 c6 1.0000、c9 .9994±.0010；JEPA-v2 .9989≈sup_matched .9973/sup_long 1.000、frozen .8231、同 FLOPs 无净收益；3-hop percept2 .9203 vs none/learned 1.000（未收敛）。FLOPs learned c6 .233× none、perceiver2 c6 .417×；wall-clock 仅 learned c6 B1 .95×、B32/128 1.02–1.04×；perceiver2 1.5–1.8× 慢。`jepa_v2.md`、`jepa_cost_excl.json` |
| 7-01/7-02/7-03/7-04/7-05/7-06/7-08 | 大池 RL、全 520、pass@k、KL/clip、过程/对抗、迁移、seed2 错题 | rl-runner：T2、T3 压缩版均完成 | **T2**：全 520 batched 421→436/437/446（+3.59pp 3-seed 均值，3/3 正、Holm 显著）；120 顺序主结果 85→91/94/95；120 pass@8 .792→.858/.875/.883；strict CoT support 不升、first-eq 升；无 hack/泄漏。**T3**（mine300→mixed=8 + KL .05 + PPO clip .2，20 步，3 seeds，仅 30/120）：30 26/26/25、120 93/91/89（mean 91.0，+5.0pp）、pass@8 mean .8694；相对 #7b/T2 无进一步增益；严格判据仅 1/3 raw p<.05 → 弱/未确认；KL≈0、clip ~.09%、reward 3–5 步饱和。**未做**：T3 全 520、迁移 SVAMP/multiarith、对抗 probe、KL/clip 消融。7-08 seed2 0/8 错题已核为 idx4/11。`qwen_rl_c.md`、`qwen_rl_c_summary.json`、`qwen_rl_c_eval_*.json` |
| 8-01 | 更难/非饱和等 FLOPs 任务；variable-depth | ① 修复 K-conditioned variable-depth 3 seeds；② D10/p8 1-seed pilot；③ 旧 p12 未收敛 | **完成/部分**：vardepth deep .9957、loop_mid .9633、loop_all .8582；step600 .709/.429/.400；D10 pilot deep/loop_mid 均 1.000（非饱和，loop_mid 不劣于 deep；loop_all 因 OOM 中止，1 seed 不定论）；旧 p12 未收敛。`loop_vs_depth_more.md`、`loop_vs_depth_vardepth_*`、`loop_vs_depth_d10_runs.json` |
| 8-02 | toy torch.compile | `loop_vs_depth_ext_bench.py` | **完成**：所有 variant 1.44–2.30×；compile 后 loop 相对 deep −4%~+4%、无一致优势。`lvd_compile_mem.json` |
| 8-03 | 推理峰值显存 | `lvd_memory.py` 隔离单模型 | **完成**：B128 D6 deep 32.13→loop_mid 29.34/loop_all 26.70MB；D8 34.77→29.34/26.70MB（−8.7%/−16.9%、−15.6%/−23.2%）。`lvd_infer_memory.json` |
| 3-01/3-02 / T6 | 纯 latent 新接口/便宜变体 | latent-runner：P 集成、EMA、P_rev（预注册） | **完成（负）**：GPU parity 90/90；ensemble 16/30；EMA β=.25 seed0 12/30（提前停，1/6 配置）；P_rev 10/10/11 mean 10.33 → 均未过 T30，未跑 T120。纯 latent 仍停在 17/30(s0)/15.33(3-seed)/67/120。`qwen_latent_v2.md`、`qwen_latent_v2_*` |
| 3-15 / X-02 | 文件清单/缺 BPTT 权重/计数/seed2 错题 | 对账 | **完成**：修正 `qwen_latent_bptt.md`/`qwen_latent_hybrid.md`/`VALIDATION_PLAN.md` 中不存在的 `.pt` 声明；`qwen_rl_b.md` seed2 0/8 错题补为 idx4/11（`qwen_rl_g_s2.json` 核对）；最终计数见 README/README 末尾 |
| X-01/X-04 | 新机制门禁、范围边界 | 只写边界；不做 AGI/真实多模态/Qwen 全参/真规模 | **边界声明**（见 README/NEGATIVE_RESULT_RECORD §6） |

## 2. 关键修正（已写入总报告）

1. **“没有任何路线更便宜”需加限定**：batch-3 向量化 LoRA 在 toy/单卡/B≤128 比当前串行 full 快 10–23%（B512 反转）；不是异步 stream、不是 FLOPs 更少，full 未做 grouped 优化。整体“无真实规模更便宜证据”不变。
2. **variable-depth 旧不收敛是 bug**（K 未输入 + batch K 与标签错配），不是 loop 失败；修复后 deep > loop_mid > loop_all。
3. **JEPA/压缩**：多层 perceiver2 在 2-hop c9 近乎无损（.9994），原 perceiver 失败主要是架构/优化；但 JEPA-v2 无最终增量/净计算收益，3-hop c6 有 ~8pp 差距；FLOPs 降 ≠ wall-clock 降。
4. **RL**：全 520 batched +3.59pp 均值（3/3 正、Holm 显著）；120 顺序主结果 +5.00/+7.50/+8.33pp；pass@8 提升；strict CoT 自洽未提升 → 只称“最终答案/首等式提升”。
5. **#4c**：温度缩放降低 ECE；学习 gate（冻结或端到端）未超简单校准阈值；不称“训练出更保守行动”。
6. **#5e**：止损维持；reduce-overhead 在本机失败、Triton 失败均不等于“CUDA graph/kernel 已验证无效”，只记环境/实现失败。

## 3. 未做/边界（明确保留）

- T3 大池 KL/clip：进行中（预算 ≤25min；seeds/评估阶段见 `qwen_rl_c.md`；若未完成如实标）；迁移 SVAMP/multiarith 未做（时间不足）。
- #3 纯 latent：T120 未跑（未过 T30 门槛，按预注册）；EMA 仅 1/6 配置；更强训练法（on-policy prev/scheduled sampling、门控双流、更大 LoRA/全参、RL）未测。
- #5：E2 31.6M 仅 1 seed 且未收敛、无 bench；E3 Triton 失败未重试；无可行 fused/sparse 图。
- #8：D10 只 1-seed pilot 且 loop_all 未完成；旧 p12 仍不收敛。
- #1/#2：自适应 halt、K>10 外推、k_emb OOD 对照、更多路由/专家配置未做。
- #4：full grouped/batched 优化、LoRA rank/位置消融、rank128 第 3 seed 等低优先可选项未做。
- 范围外：AGI、真实多模态、真实 LLM、Qwen 全参预训练、真实 Qwen-scale loop/早退、独立外部复现。

## 4. 事故记录：显存 OOM（2026-12-22 22:52）

- 并行运行多组 GPU 任务（#5e 大模型/calibration、#6c、#7c 双 Qwen、#8、latent EMA 等）使显存达到 **15,699 / 16,303 MiB**；RL T2 base/g0 两个 520 评估进程及 exit calibration 被挤掉（无落盘/部分落盘）。
- 处置：立即停掉 exit 校准、latent EMA、RL validation 等非关键进程；显存降至 ~4.3GB；随后仅保留 2 个轻量 toy，之后所有 Qwen/计时任务**串行或最多 2 个 Qwen 进程**并检查 `nvidia-smi`。
- 影响：RL T2 改用 batched greedy 重评（120 行校验：base 118/120 文本、g0 120/120 正确性、g1/g2 各 1 题差异已披露）；exit E4 重跑全 3 seeds；latent EMA 只跑 1/6 配置提前停止；后续无再 OOM。所有最终数字来自事后落盘 JSON/log；无结果被伪造或补写为成功。

## 5. 收尾清单

- [x] #4d/#4c、#8、#6c、#1c/#2、#3d、#5e、T2 落盘与报告
- [x] 只读对账（7-08、缺失 .pt、计数）
- [x] T3 大池 KL/clip 压缩版收尾并写入 `qwen_rl_c.md`（23:34；3 seeds；仅 30/120）
- [x] 同步 `E:\file\arch-test-negative-results`：结果提交 **`0b6f432`** + 文档定稿提交已推送 GitHub；raw README/`fork_async.md`/`jepa_cost_excl.json` 可读；仓库 tracked 476 文件（207 JSON、153 log、63 py、47 md、3 txt、2 ps1、1 gitignore），**0 个 `.pt`**；约 28MB。当前远端 head 以 `git ls-remote origin refs/heads/main` 为准（后续仅文档提交不改结果）。
- [x] 原工作仓库 `E:/file/ai` 的 `survive/arch_test` 同步提交 **`fcaea60`**（仅该目录），工作区 clean；无关文件未动。
- [x] Goal 完成前核查：GPU 空闲（0%，851MiB）；无 Python 进程；所有 subagent 已结束；无残留 job；数字可追 JSON/log。

## 6. 最终结论（给用户）

- **已补**：#4d 异步/并行 + batch-3 wall-clock；#4c ECE/期望代价/弃权门控+端到端 FT；#6c 强 perceiver2/JEPA-v2/3-hop/前端成本；#7c 全 520/pass@k/大池+KL+clip（压缩版）；#8 compile/推理显存/variable-depth 修复/D10 pilot；#1c fixed-K 3/9/learned step-emb；#2 八种路由干预；#3d 纯 latent 集成/EMA/P_rev；#5e reduce-overhead/CUDA graph/val-ECE/31.6M/Triton 尝试；只读对账（seed2 错题、缺失 `.pt`）。
- **仍明确未做/边界**：T3 迁移/全 520；T120 纯 latent（按预注册未过门槛）；EMA 仅 1/6 配置；E2 大模型未收敛无 bench；Triton 失败未重试/无可行 fused kernel；D10 仅 1-seed pilot；自适应 halt/K>10 外推；#4 full grouped 优化/低优先消融；真实 LLM/多模态/AGI/Qwen 全参/真规模 loop 均范围外。**“把能做的可验证缺口都做了；不能做的/范围边界已写清，不用伪造结果填满。”**

# arch-test-negative-results

**更便宜推理路线的受控验证：负结果、边界与证据（含 Round 24 收口补测）**  
Controlled negative results for a proposed "cheaper inference" architecture (JEPA compression, MoE width + looped depth, continuous latent feedback, fork exits, early exit, verifiable RL), plus a Round-24 gap-closure pass: async/parallel fork execution, calibration, compile/memory, variable-depth fix, stronger perceiver, full-520 RL, and cheap pure-latent interfaces.

> 范围：7 项验证（#1 Loop 周期性 / #2 Loop+MoE 路由 / #3 隐状态回灌 vs token CoT / #4 分叉出口 / #5 早退出 / #6 压缩比曲线 / #7 小规模 RL）+ 外评要求的等 FLOPs loop-vs-depth 对照（#8）+ **Round 24 收口补测**。  
> 性质：toy/受控 proxy + Qwen2.5-0.5B 小规模 pilot；**不是**完整架构的训练结果，**不做 AGI 宣称**。  
> 完整记录：[NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md)；验收表：[FINAL_VERDICT.md](FINAL_VERDICT.md)；活计划：[VALIDATION_PLAN.md](VALIDATION_PLAN.md)；缺口审计：[GAP_AUDIT.md](GAP_AUDIT.md)；收口台账：[GAP_CLOSURE_PLAN.md](GAP_CLOSURE_PLAN.md)。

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
| [NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md) | 收尾负结果记录（含 Round 24 更新） |
| [FINAL_VERDICT.md](FINAL_VERDICT.md) | 7 项 + #8 验收表、外评修正、**§7 Round 24 补测**与边界 |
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

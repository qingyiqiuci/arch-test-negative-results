# 最终验收 / 结论汇总（7 项验证 + 外评等 FLOPs 对照）

**日期**：2026-12-22（Round 20 收束）  
**范围**：用户 7 项验证计划 + 外评优先的等 FLOPs loop-vs-depth 对照（#8）。旧 R1–R46 modular 线未继续；未改 `E:\file\ai\agi`；**不做 AGI 宣称**。  
**总文档**：[`VALIDATION_PLAN.md`](VALIDATION_PLAN.md)（状态表、Round 1–23 日志、逐项判据、文件地图）；**原始证据**：`arch_test/*.json`、脚本 `arch_test/*.py`、中文报告 `arch_test/*.md`。**收尾负结果记录：[`NEGATIVE_RESULT_RECORD.md`](NEGATIVE_RESULT_RECORD.md)；67/67/67 审计：[`ANOMALY_67_AUDIT.md`](ANOMALY_67_AUDIT.md)。**

---

## 0. 总体判断（先给结论）

1. **“推理更便宜”目前没有被证明。** 唯一实测到 FLOPs 真降的是 #5 早退出：原模型 FLOPs −32~−39%、B=1/batched wall-clock 慢 3–5 倍；**#5d 放大到 T=64/L=10/d256/7.94M 参数后 FLOPs −64~−67%，但 active-v2 + torch.compile 后 wall-clock 仍慢 3–4×（speedup 0.26–0.34×）→ 止损线触发，停止该线**。该结论仅限**这套 PyTorch 实现和 7.94M 规模**：full 准确率 1.000、evaluated 位置平均仅 1.00–1.46 层（s1/s2 全部第一层退出）、任务太简单，**不能外推到真实 LLM**；停止投入不等于早退出在真实 LLM + 专用 kernel 下不可行。#4b LoRA 只省参数（FLOPs 反高 15–16%）；loop（#8）在等 FLOPs 下**没有准确率或速度优势**；#3 hybrid 仍需每步解码 token、不省算力；#6 压缩前端只测了主干 token 减少，前端成本/端到端 FLOPs 未测。
2. **“参数/状态更省”有局部正结果**：#4b LoRA 适配层在 61%/59% full 参数下 think/macro 达到或略超 full；#8 loop_mid/loop_all 在等 FLOPs 下参数省 50–87%（但 wall-clock 慢 9–13%，D8 峰值显存仅省 8–10%）。#6 learned 6× 压缩比高但前端参数增加。
3. **机制可行（toy，不是真实架构能力）**：#1/#1b 循环迭代与 phase-lock、#2 top-2 MoE 路由、#4 分叉出口 + 行动保守门控、#5 早退出质量保持、#6 可学习压缩瓶颈、#7 小规模 RL 超 SFT。
4. **#3 Qwen 级纯隐反馈：当前训练方法下未超过 17/30（不能写成“这条路不可行”）**：tiny 模型（变量追踪/长乘）靠蒸馏可追平 token；Qwen2.5-0.5B 上 raw 0/30、token 25/30、一步投影 P 17/30；DAgger、短段 BPTT、full-chain BPTT 均未超 17（full-chain 15）；纯 P 3 seeds 30 题 17/16/13（mean 15.33），120 题总数巧合地都为 67/120（正确集合不同；经 `ANOMALY_67_AUDIT.md` 核对）；hybrid 23–24/30（120 题上 ≈token 85/120）需要正确 token 锚点，**对照证明低锚点区 P 不可替代，但不能推出“P 是主要信息载体”，且 hybrid 不是纯 latent、不省算力**。
5. **#6 JEPA 只测了简化代理**：随机 target 负、EMA target c6 .619（>sup_short .487 但 <sup_long .861）、c9 无帮助；learned block c6 .9993 仍最佳。**不能据此否定 JEPA 想法**，只说明该简化预训练目标未超多训。
6. **#7 RL 是独立扎实结果，但不是新架构证据**：标准 LoRA GRPO + 混合方差 prompt 挖掘，3/3 seeds 120 题 +5.0~+8.3pp；已验证 train/test 0 重叠；训练池仅 5–8 prompts、20 步。
7. **#1 原始模型的“2–3 轮最好”周期性未在 toy 复现**：#1 无振荡；#1b 无代数混淆任务上 **fixed-K=6 3/3 seeds 峰值在 K=6**（phase-lock），**random-K 无振荡、K≥6 饱和、K1–3 欠拟合**。原始模型的周期/最优轮数需回原模型查。

**验收判定**：7 项均已有**可核验结论或明确阻塞** + baseline/对照/多种子/判据/缺陷/三问；外评优先对照已完成。**按用户“直到 7 项均有可核验结论或明确阻塞”的完成条件，本 Goal 可标记完成**（但研究上仍有明确下一步，见 §5）。

---

## 1. 七项验收表

| # | 通过判据（摘要） | 实际结果 | 判定 | 三问简答 |
|---|---|---|---|---|
| 1 Loop 周期性/随机圈数 | random-K 应无稳定周期；fixed-K 可能 phase-lock；多 seed | 原 #1：K1→4 acc .189→.664→.963→.9994，K5–10 1.0；exact p2/p3=0，cos lag1..5 +.85,+.53,+.11,−.39,−.85；fixed-K=6 最佳 K=4（未锁）。**#1b 重设计**（8 状态随机置换表，cycle(4,3,1)，order 12，无代数特殊 K）：**fixed-K=6** acc by K `.124 .168 .515 .454 .171 **.590** .130 .381 .384 .343`，best K=[6,6,6]；**random-K** `.343 .586 .790 .918 .993 1.000 1.000 .996 .961 .998` | **部分支持**：无“振荡”；fixed-K phase-lock 真实复现；random-K 无 phase-lock/K≥6 饱和；短 K1–3 仍欠拟合 | 旋钮=训练 K 分布/步数/容量；等 FLOPs 下 loop 无速度优势；random-K 保住 K≥5–10 信息，K1–3 不足 |
| 2 Loop+MoE 路由 | 强制路由不变，质量应下降若路由有因果作用；多种子 | natural K≥4 .999–1.0；强制 K≥2 沿用 loop-1 专家后 K≥4 仅 .947→.942（−4.8~−5.8pp，3/3 seeds）；相邻圈 top-2 Jaccard .748→.90+；循环级 overlap vs Δacc Pearson −.913/−.934/−.917；样本级 churn vs gain≈+.02~+.03；路由抖动与输出解耦 | **proxy 通过（toy）**：循环间路由重合度与收益强相关，但样本级 churn 不解释收益 | 旋钮=路由冻结/专家复用；top-2 比 top-1 更贵，不省算力；路由信息影响下游 |
| 3 隐状态 vs token CoT | tiny：latent+蒸馏追平 token；Qwen：纯 latent 追平 token | tiny 变量追踪：token 100%、latent final-only 21.17±1.35%、latent+蒸馏 99.96±.05%（state 100%）；长乘：token 100%、final-only 99.73±.06%（state 17.5%）、蒸馏 99.97±.06%（state 99.99%）；tiny FLOPs latent +7%，Qwen 解析省 76.7%@Lp5/53.8%@Lp50。**Qwen**：raw 0/30；token/soft 25/30；P 17/30（**3 seeds 17/16/13, mean 15.33；120 题 3 seeds 均 67/120 = 55.8% vs token 85/120**）；DAgger 17→17→16；短 BPTT ≤17；P+LoRA 短段 17→16→14；full-chain BPTT **17→15/30**；hybrid 30：23/24/24、resid .25 24；120：token 85、proj 67、blend .25 82、.5 83、resid .25 85；controls：wrong-token .25=10/.5=0、zeroP .25=0/.5=20/**.75=25**、noiseP .25=0/.5=4 | **tiny 支持；当前训练方法下 Qwen 纯 latent 未超过 17/30（不能写成“不可行”）**；hybrid≈token 但需 token 锚点、不省算力 | 旋钮=隐反馈接口/训练目标/readout；未证明便宜；P 低锚点必要，但 token 锚点本身贡献大；纯 latent 下游信息不足 |
| 4 分叉出口 | adapter/LoRA 达 full 质量；行动保守门控降低风险；多种子 | 主扫描 adapter r16 think .883–.933 vs full .981–.995；rank64 无改善；rank128 .957/.964；shared .894–.911。**#4b LoRA r16**：R6 think **.9961**、macro **.9982**、params 1.771M（60.8% full）vs full .9853/.9864/2.916M；R8 .9917/.9959/2.183M（58.9%）vs .9870/.9901/3.709M；bottleneck r16 差 2.6/3.6pp。行动：speak 覆盖~100%/err 0；adapter R6 act 覆盖 90.3/94.2/97.6%（target .5/1/2%，err .64/1.09/1.87%）；full R6 89.9/94.7/97.4%；LoRA R6 act err .14%→100%；LoRA 估算 FLOPs **+15–16%** | **质量通过（LoRA）**；行动保守条件成立；**不省 FLOPs**；未实测 wall-clock | 旋钮=分支适配器 rank/位置、选择性门控阈值；不省 FLOPs；只省参数；act=粗分类非真实动作 |
| 5 早退出 | 质量保持 + FLOPs 真降 + wall-clock 降 | 原模型（T20/L6/d96）：full total 97.61%（hard 94.75%）；proj@.5 total 96.6/hard 92.5；active FLOPs 17.9→12.1/11.0 MFLOPs（−32~−39%）；wall-clock B=1 慢 3.4–4.8×、batched 慢 3–5×。**#5d scaled（3 seeds，T64/L10/d256/d_ff1024，7.94M）**：full **1.000**；proj@.5 **.9996/.9998/1.000**；eval 平均 **1.46/1.00/1.00 层（of 10）**；**FLOPs 1031.87→375.5/339.1 MFLOPs/seq（−64~−67%）**；wall-clock 3-seed 均值：B1 3.034→**10.903**（.28×）、B32 .119→.434（.27×）、B64 .075→.234（.32×）、B128 .053→.169（.32×）；active-v2≈无提升；`triton-windows`+torch.compile 可用但 compiled_active **.156–.162** ≈ eager、compiled_full .042–.043 更快；最优早退/最优 full **speedup 0.26–0.34×（慢 3–4×）** | **FLOPs 通过；wall-clock 未通过；#5d 止损线触发 → 停止早退出线（结论限本 PyTorch 实现 + 7.94M 规模；full 1.000、任务太简单，不能外推真实 LLM）** | 旋钮=阈值/层数/KV/模型大小/active 实现/compile；FLOPs −65% 但实际慢 3–4×；质量保住（−0.00~−0.04pp）；需专用 fused/sparse kernel 才可能兑现；止损是合理停投，不等于真实 LLM 不可行 |
| 6 压缩比曲线/JEPA | 找拐点；JEPA 预训练应改善前端 | avgpool c2 1.0→c3 .561→c6 .395；**learned c2/c3 1.0、c6 .9993±.0006、c9 .6046、c18 .3984**（拐点 6–9×）；perceiver 1800 步 c6 .466；#6b c6 1800→3600 步 **.487→.861±.194**、c9 .407→.477；JEPA random target c6 .445/c9 .399（frozen .357/.354）负；**EMA target c6 .619±.098**（>short .487，<long .861）、c9 .407（=short）；EMA frozen .381/.373；**未实测前端 FLOPs/wall-clock** | **learned 压缩比支持（toy）**；perceiver 欠训练修正；**简化 JEPA 预训练弱/负**；不否定 JEPA | 旋钮=压缩器/训练步数/预测目标；仅 token 减少未端到端测 FLOPs；c6 长训/EMA 保住更多 2-hop 信息但不如 learned；c9 不足 |
| 7 小规模 RL | RL 稳定超 SFT；多种子；无 hack/泄漏 | 首轮 RL 25/30 未超 SFT；#7b 混合方差 prompt 挖掘（5/8/6 个）+组相对 GRPO（20 步，bs4×G6，lr1e-5）：**3/3 seeds 30 题 greedy 25→26/30**；pass@8 .900→.933/.867→.967/.900→.933（均值 .889→.944）；pass@1 .725→.810；**120 子集** 85/120 (70.83%) → **91/94/95（+5.0/+7.5/+8.3pp；均值 77.78%，+6.94pp；McNemar p=.031/.0039/.00635）**；base-only 0/0/1 vs RL-only 6/9/11；**train∩test=0**；30/30 与 120/120 输出均含 `####`；剩余错误仍以除法为主 | **支持（标准 LoRA GRPO，非新架构）** | 旋钮=prompt 挖掘/组相对 advantage/长度归一；小池/20 步、无 KL/PPO；下游 120 题 +5–8pp；未测过程忠实度 |
| 8 外评对照：等 FLOPs loop vs deep | 同等 FLOPs 下比 accuracy 与实际耗时 | 见 §2；D6/D8 均：loop 无准确率优势；早期 deep 更快（D8 loop_mid 450 步追平）；推理慢 9–13%；参数省 50–87%；峰值显存 D6 不省、D8 −8~−10% | **等 FLOPs 下 loop 无速度/准确率优势；仅省静态参数** | 旋钮=共享/深度；不省 wall-clock；D8 loop_mid 在饱和任务可匹配信息，但无更快 |

---

## 2. 外评优先对照 #8：等 FLOPs loop vs deep（关键补充）

- 任务：随机 8 状态置换表 pointer-chasing（prompt 含表）；d=128、4 heads、d_ff=256、top-1 4-expert MoE；3 seeds；三种结构每 token 执行**相同次数 block 应用**（FlopCounterMode 验证相等）：
  - `deep`：D 个独立 block；
  - `loop_mid`：pre + 共享 mid ×(D−2) + post（3 个不同 block + step emb）；
  - `loop_all`：1 个共享 block ×D（+ step emb）。
- **D=6**（`f^6`，cycle(4,3,1)，71.89 MFLOPs/seq；2000 步）：最终 acc 都 1.000（饱和）；非饱和曲线 step600 deep **.952±.048** vs loop_mid .825±.120 vs loop_all .862±.140；达 ≥95% 步数 667/800/867（≈17.1/21.8(+27%)/24.5(+43%)s）；峰值显存 279.4/282.0/271.4MB（参数 50.1%/16.9%，峰值不省）；interleaved infer **.03209/.03492(+8.8%)/.03626(+13.0%) ms/seq**。
- **D=8**（`f^8`，cycle(5,3) order15，95.85 MFLOPs/seq；1500 步）：step300 deep **.717±.037** vs loop_mid .593±.126 / loop_all .483±.032；step450 .974/.978（loop_mid 追平）/.901；最终都 1.000；params 2.649M / 0.997M（37.6%）/ 0.336M（12.7%）；峰值显存 342.9/316.4(−7.7%)/308.3(−10.1%)MB；训练 41.6/42.7/43.1s；interleaved infer **.04245/.04703(+10.8%)/.04745(+11.8%) ms/seq**。
- 计时注意：D8 首次顺序计时 loop_mid .078/loop_all .116 受 GPU 顺序/热状态影响，已弃用；以 `lvd_bench2.py` **interleaved** 为准（D6 也重测）。
- 结论：**等 FLOPs 下 loop 没有准确率或速度优势**；只有静态参数少（D8 峰值显存略省 8–10%）。变量深度 K=3..10 与 p=12/D=8 未收敛，不作结论；更大/更难任务 + `torch.compile`/专用 kernel + 真实 Qwen 规模仍未测。

---

## 3. 外评修正记录（都已在报告/计划中更新）

1. **hybrid 归因**：不称“P(h) 保留大部分信息”；120 题 + wrong/zero/noise 对照见 §1 #3 与 [`qwen_latent_hybrid.md`](qwen_latent_hybrid.md) §6。低锚点区 P 必要且正确 token 关键，但 zeroP .75 单独也能到 25/30；hybrid 仍需 token 解码、不省算力。30 题不够分辨 23/24/25，已加 120 题。
2. **RL 泄漏**：train 1074 与 test30/test120 question 交集均 **0**；RL 训练池只来自 train 最长 80 行 mixed_groups mining；test 仅评估。RL 是标准 LoRA GRPO，**不是新架构证据**。
3. **toy 标签**：所有 toy 结论统一标为 **“机制可行（toy）”**，不写真实架构通过。
4. **JEPA**：简化随机/EMA target 代理的负/弱结果**不能否定 JEPA**；只说明该代理未超多训。
5. **周期性**：toy 未复现振荡；fixed-K phase-lock 是训练分布效应；原始模型“2–3 轮最好”需回原模型查。
6. **等 FLOPs 对照**：已完成 D6 饱和 + D6 非饱和曲线 + D8；见 §2。

---

## 4. 复现入口（脚本/原始 JSON/报告）

| 项 | 报告 | 关键脚本 | 关键原始数据 |
|---|---|---|---|
| #1 | `loop_periodicity.md`、`loop_chase.md` | `loop_periodicity.py`、`loop_chase.py` | `loop_periodicity_runs.json`、`loop_chase_runs.json/_summary.json` |
| #2 | `loop_routing.md` | `loop_routing.py` | `loop_routing_runs.json`、`loop_routing_sum.json` |
| #3 | `latent_vs_cot.md`、`latent_vs_cot_mul.md`、`qwen_latent_proj.md`、`qwen_latent_dagger.md`、`qwen_latent_bptt.md`、`qwen_latent_hybrid.md` | `latent_vs_cot.py`、`latent_vs_cot_mul.py`、`qwen_latent_*.py` | 各 `*.json`、`qwen_latent_proj.pt` 等 |
| #4 | `fork_exits.md`、`fork_exits_act.md` | `fork_exits.py`（主扫描 + #4b LoRA/行动保守用其参数配置） | `fork_exits_runs.json`、`fork_act_runs.json`、`fork_rank64/128_runs.json`、`fork_shared_runs.json` |
| #5 | `early_exit.md`、`early_exit_active.md`、`early_exit_batched.md` | `early_exit*.py` | `early_exit*.json` |
| #6 | `compression.md`、`jepa_compress.md` | `compression.py`、`jepa_compress.py`、`jepa_ema.py` | `compression_runs.json`、`jepa_compress_runs.json`、`jepa_ema_runs.json` |
| #7 | `qwen_rl.md`、`qwen_rl_b.md` | `qwen_rl.py`、`qwen_rl_eval.py` | `qwen_rl_eval_base.json`、`qwen_rl_eval_g{0,1,2}.json`、`qwen_rl_g*.json` |
| #8 | `loop_vs_depth.md` | `loop_vs_depth.py`、`loop_vs_depth_hard.py`、`lvd_bench2.py` | `loop_vs_depth*_runs.json`、`lvd_timing_interleaved_d{6,8}.json` |

所有脚本从 `E:\file\ai\survive` 运行（`D:\python1123\python.exe arch_test\<script>.py`）；完整清单见 `VALIDATION_PLAN.md §4 文件地图`。

---

## 5. 当前限制 / 未通过项与建议下一步（若继续研究）

**未通过/未决（不等于路线不可行）**
- **#3 Qwen 级纯隐反馈**：当前训练方法（teacher-forced MSE / DAgger / 短段与 full-chain BPTT）都未超 17/30；3-seed 纯 P 30 题 17/16/13（mean 15.33），120 题总数巧合 67/120（经审计）；hybrid 需 token 锚点（≈token、且不省算力）。**不能写成“纯 latent 不可行”**；可能需改接口（可学习门控/双流/更强 latent）、用 hybrid 目标训练 P、更大 LoRA/全参或 RL 等新训练方法。
- **#5 wall-clock 加速**：FLOPs 已降但实现开销主导；需 batched 融合 kernel / `torch.compile` / 更大 T·L·d 才可能兑现。
- **#6 真 JEPA**：未做 teacher/EMA 表示预测、复杂多块 mask、真实多模态前端；当前只是简化代理。
- **#8 真实规模 loop**：仅 p=8 toy、d128；未 `torch.compile`/融合、未测推理峰值显存、未训 Qwen 级 loop；toy 中最终饱和、早期 deep 更快。
- **#1 原始模型周期**：toy 未复现；需在原模型/原设置查“2–3 轮最好”的来源。

**建议（按价值）**
1. 若目标是“推理更便宜”：优先 **#5 的 compile/融合 kernel 或更大模型**（唯一 FLOPs 真降的组件）；同时对 #8 做 `torch.compile`/真实规模，确认 loop 是否有 memory-bound 优势。
2. 若目标是“隐状态回灌”：做 **#3c hybrid 目标训练 P / 可学习双流门控**，并在 120 题+多 seed 验证；否则接受 Qwen 纯 latent 阻塞。
3. 若目标是 JEPA 架构：先做 **真 JEPA 目标（EMA/teacher latents、多块 mask）** 且在 2-hop 以外任务验证；目前不能否定也不能支持。
4. RL：扩到更大 mined pool、KL/PPO clip、全 520 test、SVAMP/multiarith 迁移与过程忠实度；当前 3 seeds/120 子集结果作为标准 LoRA GRPO 正结果保留。
5. 任何“通过”都应继续按 toy 机制可行标注；真正架构判断需要真实规模、实际耗时与显存、以及独立复现。

---

## 6. 外评后更新（Round 22）：#5d 止损 + seed 审计 + 纯 P 3 seeds

- **#5d（用户指定唯一优先，见 `early_exit_d.md`）**：把早退出模型放大到 **T=64、L=10、d=256、d_ff=1024、7.94M 参数**（原 #5 0.45M 的 17.6×），3 seeds×1600 步训练；full **1.000**；proj@.5 **.9996/.9998/1.000**；evaluated 平均 **1.46/1.00/1.00 层（of 10）**；**FLOPs 1031.87→375.5/339.1 MFLOPs/seq（−64~−67%）**；wall-clock（3 seeds 均值）B1 3.034→**10.903**（0.28×）、B16 .159→.728、B32 .119→.434、B64 .075→.234、B128 .053→.169（0.32×）；active-v2（列表维护/预分配/去 sync）≈无提升；安装 `triton-windows 3.9.0.post30` + 设 `TRITON_CACHE_DIR` 后 `torch.compile` 可用：compiled_full B128 **.042–.043**（比 eager .050–.053 快），但 compiled_active **.156–.162** ≈ eager active、无加速；最优早退 vs 最优 full **speedup 0.26–0.34×（慢 3–4×）**。→ **跑前写定的止损线触发：停止早退出线**。**结论限定：这套 PyTorch 实现 + 7.94M 规模下没有省时间；full 1.000、evaluated 平均只 1.00–1.46 层（s1/s2 全部第一层退出）、88.9% tokens 早退，任务太简单，不能外推到真实 LLM；停止投入不等于真实 LLM + 专用 kernel 不可行。**
- **#8 天花板**：用户外评确认 D=6 最终全 1.000 只能说明任务太容易；已如实保留“非饱和区 deep 更快、最终饱和、D8 loop_mid 450 步追平、loop 只省参数、推理慢 9–13%”；不再用“准确率相同”暗示 loop 与 deep 等价。
- **hybrid 收掉**：用户外评同意 zeroP/α=.75 单独也能 25/30 → 看不出 P 额外贡献；#3c 若做，判据=**纯 latent 在更大测试集上 >17/30**；补 3-seed 纯 P（30 题：**17/16/13，mean 15.33**；val cos .9888/.9925/.9911）→ 原 17 是最好 seed，**3 seeds 均未超过 17/30**；**120 题 3-seed 均 67/120 = 55.83%**（token 85/120=70.83%；67<68=17/30 等比例）→ 更大 test 也未过判据。**不做新 hybrid。** **67/67/67 已审计**（`ANOMALY_67_AUDIT.md`）：三个 P 权重 SHA256 不同（6/6 key 均不同，max diff .238–.263），120 题两两生成 58–61 题不同、对错 8 题不同、正确集合交集 63/三重 61——是真实巧合，不是同一 checkpoint/缓存；与更早 hybrid_120 的 proj 运行 120/120 一致。**措辞限定：当前训练方法下纯 latent 没超过 17/30，不能写成“这条路不可行”。**
- **Seed 审计（`SEED_AUDIT.md`）**：不能再说“每项都 ≥3 seeds”。准确：**7 项主实验多数 3 seeds**；但 **Qwen #3 的 P/DAgger/BPTT/hybrid 是 seed0 单 checkpoint**（25/30、17/30、23–24/30、15/30 都是同一 seed0 的确定性结果；30 题 23/24/25 无统计意义；120 题也是同一 P 更大 test 而非多种子）；**#5b/#5c 2 seeds**；#4 rank64/128 2 seeds、shared 1 seed；#7 首轮 1 seed；**#5d 3 seeds；#7b 3 seeds；#1/#1b/#2/#4 主/#6/#8 3 seeds**。
- **#7b** 3 seeds 真实（g0/g1/g2 三次训练）；120 子集 91/94/95；base 85 是共享 SFT 参考；train∩test=0；是标准 LoRA GRPO，不是新架构证据。
- **67/67/67 审计（Round 23，`ANOMALY_67_AUDIT.md` / `audit_p_seeds_anomaly.py` / `ANOMALY_67_AUDIT.json`）**：三个 P checkpoint SHA256 不同（`cf9e…`/`f65a…`/`b8e7…`），6/6 key 不同（max abs diff .238–.263）；120 题两两生成 58–61/120 不同、答案 43–45 不同、对错各 8 题不同；正确集合 pairwise 交集 63、三重 61；seed0 与更早 hybrid_120 proj 运行 120/120 一致 → **真实总数巧合，不是同一 checkpoint/缓存/输出不受 P 影响**。55.83% 可引用但须说明正确集合不同、67<68、远低于 token 85/120。**措辞收窄**：#5d 仅限本 PyTorch 实现 + 7.94M 规模（full 1.000、任务太简单，不能外推真实 LLM；止损合理≠真实 LLM 不可行）；纯 latent 写“当前训练方法下没超过 17/30”，不写“不可行”。

---

## 7. Round 24 收口补测（2026-12-22 晚）——对 §0 与各项判定的增补

> 用户要求“把没做的都做完”后，按 `GAP_AUDIT.md` 执行；详细报告见 [`fork_async.md`](fork_async.md)、[`loop_vs_depth_more.md`](loop_vs_depth_more.md)、[`loop_more.md`](loop_more.md)、[`jepa_v2.md`](jepa_v2.md)、[`qwen_rl_c.md`](qwen_rl_c.md)、[`qwen_latent_v2.md`](qwen_latent_v2.md)、[`early_exit_more.md`](early_exit_more.md)，台账 [`GAP_CLOSURE_PLAN.md`](GAP_CLOSURE_PLAN.md)。**下列新结果优先级高于上文历史表述，冲突处以本节为准。**

1. **#4d 异步/并行与 wall-clock（修正“LoRA 只省参数、没实测时间”）**：重训 LoRA r16/full（R6/R8×3 seeds；LoRA R6 macro .9995、R8 .9983；full R6 .9916、R8 .9967，同档/略高）。
   - **CUDA-stream 异步/并行无收益**：总延迟 0.96–1.12× 串行、TFO 0.96–1.14×、TTA 0.93–1.05×；预注册 ≤0.90×/≤0.70× 未达。
   - **同步 batch-3 向量化 LoRA (`lora_batched`) 有真实 wall-clock 改善**：相对串行 LoRA 0.46–0.50×（B≤128；B512 0.84–0.86×）；相对当前串行 full 为 **0.77–0.905×（B=1/32/128，快 10–23%）**，**B=512 反转（慢 1.39–1.40×）**；logit max diff ≤1.2×10⁻⁵。**这是本实现/toy/单卡的小中 batch 正结果；不是 FLOPs 更少、不是异步流功劳；full 未做 grouped/batched 优化，不能外推真实 LLM/大 batch。** §0“没有任何路线更便宜”须按此限定。
   - **#4c 行动校准/期望代价**：温度缩放降低 act ECE（full .0070→.0041，LoRA .0010→.0003）；5:1 代价下 full 的 Bayes 阈值/校准阈值/学习弃权门控期望代价 .0657/.0637/.0794（门控未超阈值；lora 错误率极低）；端到端 gate 微调也负/中性（.0772 vs .0616）。**未证明训练出的保守行动优于阈值**；真实动作/代价未测。
2. **#6c 压缩/JEPA（`jepa_v2.md`）**：
   - **perceiver2（多层 cross-attn+self-attn+FFN+residual/LN）**：2-hop c6 **1.0000±.0000**（3/3）、c9 **.9994±.0010**（超 learned c9 .8803±.0660；比原 perceiver c9 .477 高 52pp）→ 原 perceiver 失败主要是架构/优化问题。
   - **JEPA-v2**：c6 已饱和；sup_short .9986、sup_long 1.0000、sup_matched(16.205T) .9973、jepa_ft(16.205T) .9989（持平），jepa_frozen .8231；同 ft 步数早期 +5pp 但同总 FLOPs 无净收益（11.94T: .950 vs sup_long 1.000）。
   - **成本/时延（独占 `jepa_cost_excl.json`）**：端到端 FLOPs none 20.664M→learned c6 **4.819M（0.233×）**、perceiver2 c6 8.619M（0.417×，前端占 50.9%）；但 wall-clock 仅 learned c6 B=1 略快（1.064 vs 1.118ms，0.952×），B=32/128 1.02/1.04×；perceiver2 慢 1.5–1.8×。**压缩省 FLOPs 但未转化为 tiny eager 的端到端 wall-clock 加速。**
   - **3-hop**：none 1.000、learned c6 1.000、perceiver2 c6 **.9203±.0824**（−8pp，仍在升，未收敛）；c6 结论在 3-hop 上仅 learned 成立。
3. **#8 补充（`loop_vs_depth_more.md`）**：
   - `torch.compile` 对所有 variant 加速 1.44–2.30×；D6/D8 B128/B512 下 loop 相对 deep −4%~+4%、方向不稳定；compile 后 loop 无一致速度优势。
   - **推理峰值显存（隔离单模型）确有节省**：B128 D6 deep 32.13→loop_mid 29.34（−8.7%）/loop_all 26.70MB（−16.9%）；D8 34.77→29.34/26.70MB（−15.6%/−23.2%）。这是局部正结果（仅省参数/显存，不省时间）。
   - **variable-depth 旧不收敛是 bug**：旧 `loop_vs_depth_k.py` 未输入 K 且 batch K 与标签错配。修复后 3 seeds：mean deep **.9957**、loop_mid **.9633**、loop_all **.8582**；step600 deep .709 vs loop .429/.400；**等 FLOPs 下 deep 更快/更高，loop 无优势**。
   - D=10/p=8（1-seed pilot）：deep/loop_mid 均 1.000，step200–450 非饱和；loop_mid 与 deep 曲线重合（无 deep 早期优势，但 1 seed 不能定论）；loop_all 未完成。
4. **#7c RL 加固（T2/T3 均已完成）**：
   - **全 520 greedy**（batched，四 adapter 同口径）：SFT base 421/520=80.96%；RL g0/g1/g2 **436/437/446=83.85/84.04/85.77%**；Δ +2.88/+3.08/+4.81pp；3-seed mean 84.55%（+3.59pp）；all 3 seeds 正、McNemar/Holm 显著。**120 子集顺序主结果**仍为 85→91/94/95（+5.00/+7.50/+8.33pp）；batched 120 为 85/91/93/94（g1/g2 各 1 题 bf16 批处理差异：idx226、idx37），按旧顺序为主。全 520 的 batched 近似已给敏感性（结论不变），未跑顺序 520。
   - **120 pass@8**：base .792 → g0 .858 / g1 .875 / g2 .883（+6.7~+9.2pp；any-correct 95→103/105/106）。
   - T9 符号代理：strict CoT support 不升（73.08→72.69/72.88/72.88%），first-eq support +2.88/+3.08/+5.00pp；**不能称过程更忠实**；无泄漏/格式刷分/重复 hack；`####` 100%。
   - **T3 压缩版（mine_n=300、20 步、KL β=.05 + PPO clip ε=.2、3 seeds；只评 30/120+pass@8）**：300 行长候选只挖出 **8 个 mixed prompts**（5 all-wrong、287 all-right）；30 题 **26/26/25（mean 25.67）**、120 题 **93/91/89（mean 91.0，+5.0pp）**、pass@8 **.883/.875/.850（mean .8694）**；reward 第 4 步起饱和、mixed 组 70% 步为 0、KL≈0、clip 命中率均值 .09% → **相对 T2（120 mean 93.33、pass@8 mean .872）无进一步增益**；预注册严格判据（≥2/3 raw p<.05）未满足（仅 s0 p=.0078）→ **未确认**。大池未能扩大 mixed 池（SFT 已强，287/300 全对）；迁移 SVAMP/multiarith 未做（时间不足），全 520 T3 未跑。
5. **#1c/#2（`loop_more.md`）**：fixed-K=3 峰值 K3 .633（[3,3,3]）、fixed-K=9 峰值 K9 .892（[9,9,9]）、fixed-K=6 峰值 K6 .590（[6,6,6]）→ phase-lock 峰值随训练 K 移动；learned step-embedding 短 K 反降（Δmean K1–3 −.0439，负结果）；#2 只冻 loop-2 恢复（freeze2_only A5–10 .9989 vs forced_loop1 .9477，3/3 seeds 正），随机重路由 worse（from2 .9177；all .6966），静态全局专家对 .49–.57 → 路由内容与后续学习式重路由都重要。
6. **#3d 纯 latent 便宜新接口（`qwen_latent_v2.md`）**：P 集成 **16/30**（未过 17）、EMA β=.25 seed0 12/30（提前停）、递推投影 P_rev **10/10/11（mean 10.33）**；均未过 T30 门槛、未跑 T120；纯 latent 仍停在旧 P 17/30（s0）/15.33（3-seed）/120 题 67/120。**仍有新训练法（on-policy/门控双流/更大 LoRA/全参/RL）未测，不能写不可行。**
7. **#5e 止损后复测（`early_exit_more.md`）**：E1 reduce-overhead 编译在环境上报 `OverflowError`（active/full 均失败），手写 CUDA graph 仅 full 成功（0.0455ms B128，慢于 compiled_full 0.0414）；active 最优 .142–.159ms，best speedup **0.26–0.29×**，无 active更快 → **止损结论不变**。E4 val 校准/ECE 完成（τ*：s0 .4 / s1/s2 .1；test ECE @τ* 约 .0054/.0057/.0021，val 温度后近乎 0；但 avgL 1.00–1.46，无时间收益）。E2 31.6M 单 seed 1600 步 full_acc **.7282**（hard .446）未收敛，按预注册不作质量/转正结论；E3 手写 Triton kernel 因 shared memory `OutOfResources(102400,101376)` 全 seeds 失败（未验证）。**仍缺真正 fused/sparse kernel 的可行实现。**

**仍未做/边界（如实保留）**：真实 LLM/多模态/AGI、Qwen 真规模 loop/早退、Qwen 全参预训练、#3 更强新训练法、#5 可行的专用 kernel、#4 full grouped/batched 优化、全部可选超参网格；T3 迁移/全 520 未做；T120 纯 latent 按预注册未跑；D10 仅 1-seed pilot；E2/E3 未成功。详见 `qwen_rl_c.md`、`qwen_latent_v2.md`、`early_exit_more.md`。

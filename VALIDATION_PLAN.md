# 架构构想验证计划（Live Plan / Ledger）

**建立**：2026-12-21，用户要求“写成文档挨个做，持续的任务，无期限研究解决其暴露出的缺陷”。  
**范围**：只执行用户提出的架构验证计划 #1–#7；**不继续旧 R1–R46 modular 线**，不把 toy proxy 当作完整架构或 AGI 证据。  
**活文档规则**：每轮开始前读本文件；每轮结束后更新状态表、Round Log、对应实验报告与原始 JSON。数字必须能追到脚本/JSON；失败与负结果必须保留；未满足判据就写未满足。  
**最终验收**：见 [`FINAL_VERDICT.md`](FINAL_VERDICT.md)（7 项验收表、外评修正、#8 等 FLOPs 对照、阻塞与下一步；Round 20 收束）。

> **Round 24 更新（2026-12-22 晚）**：用户要求“把没做的都做完”后，按 [`GAP_AUDIT.md`](GAP_AUDIT.md) 完成收口补测；**最新结论以 [`FINAL_VERDICT.md`](FINAL_VERDICT.md) §7 与 [`NEGATIVE_RESULT_RECORD.md`](NEGATIVE_RESULT_RECORD.md) §0.1 为准**（本文件 §1 状态表与 Round 1–23 日志保留历史快照；Round 24 日志见文末）。新增报告：`fork_async.md`、`loop_vs_depth_more.md`、`loop_more.md`、`jepa_v2.md`、`qwen_rl_c.md`、`qwen_latent_v2.md`、`early_exit_more.md`；台账 `GAP_CLOSURE_PLAN.md`。

**当前 Goal**：`goal-7551b97e-683e-40cf-923c-2e269d5bda24`（连续任务，100 rounds 上限；可编辑）。  
**目录**：`E:\file\ai\survive\arch_test\`（所有新脚本、JSON、报告）。旧资产只读引用（`reports/QM8_*`, `ckpt_QM8_*`, `lm_qwen_loop.py` 等）。

---

## 0. 用户构想与原则（冻结）

- **目标**：模型能力已够强；要解决 **太贵、同步阻塞、状态不连续**。计算跟着信息量走，不跟 token 数走。
- **架构**：① JEPA 式压缩多模态前端（丢不可预测细节）；② 主干宽度用 MoE 买知识、深度用循环买推理，循环数由难度决定；③ 高层隐状态跨回合继承，不压成一个 token；④ 分叉出口（共享主干到某深度，之后说话/行动/继续想三分支并行，行动更保守）；⑤ 数字/代码/引用走 token 或外部检索精确旁路。
- **训练**：预测式预训练 → 混符号数据 → 可读 CoT + 可验证奖励 RL → 把 CoT 蒸馏成隐状态回灌（保留出声监督）→ 分叉出口与异步。
- **三问**（每个实验必答）：① 调的是哪个旋钮（算多少/看什么/学什么）？② 有没有真的少算，而不只是挪位置/省延迟？③ 保住了下游需要的信息吗？
- **证据规则**：每个实验必须有 baseline、对照、多种子（≥3 除非明确写 exploratory）、通过/不通过判据、失败记录、可复现脚本与原始 JSON；toy 必须声明泛化/规模局限。

---

## 1. 状态表（每轮更新）

| # | 实验 | 状态 | 当前结论（证据） | 暴露的缺陷 / 下一步 |
|---|---|---|---|---|
| 1 | **修复 Loop 周期性** | **proxy 通过；#1b 重设计完成（无代数混淆：fixed-K 真 phase-lock；random-K 无振荡、K≥6 饱和）** | 原 #1：随机 K∈{6..10} 固定目标 n=6 模 11：acc K1→4 18.9→66.4→96.3→99.94%，K5–10 100%，最佳 K=5（5/4/4）；无符号/状态周期（exact p2/p3=0；cos lag1..5 +.85,+.53,+.11,−.39,−.85）；fixed-K=6 也平稳（最佳 K=4）。**#1b 重设计**（`loop_chase.py`，无代数特殊 K）：随机置换表（8 状态，cycle type 4,3,1，阶 12；f^K 对 K≤10 非恒等）pointer chasing；1 looped MoE block d160；K embedding；3 seeds×3000 步。**fixed-K=6**：acc by K = `.124 .168 .515 .454 .171 **.590** .130 .381 .384 .343`，**3/3 seeds 峰值 K=6** → phase-locking 复现（次要峰 K3/K4/K8 来自 3/4-循环局部重复）。**random-K**：`.343 .586 .790 .918 .993 1.000 1.000 .996 .961 .998` → **无周期/无 phase-lock；K≥6 饱和 1.0，短 K1–3 欠拟合**；best-K per seed [4,5,6]（K≥5 多并列 1.0）。见 `loop_chase.md`。 | 原 #1 的 toy 记忆化/只 n=6 仍在；#1b 旧 p=13 仿射混淆已弃用。新 #1b：合成 8 状态 pointer chasing、仅 1 block d160、仅 fixed K=6、未测 learned step-emb/自适应 halt/K>10；random-K 短 K（1–3）仍不够好；K≥6 后额外圈无收益（未实现 halt 省算力）；未在真实 loop 模型复现。**#1c 可选**：fixed-K 3/6/9 扫描、learned step-emb 修短 K、K>10 外推、halt 曲线。 |
| 2 | **Loop + MoE 路由** | **proxy 通过（完成首轮）** | top-2 MoE（4 experts，3 seeds）：natural 路由 acc K=4 99.9%、K=5–10 100%；**强制 K≥2 沿用 loop-1 专家**后 K≥4 仅 94.7→94.2%（低 4.8–5.8pp，3/3 seeds）；相邻圈 top-2 Jaccard .748→~.90–.92；循环级 overlap vs Δacc Pearson **−.913/−.934/−.917**（低重合早期=大增益）；样本级 churn vs gain ≈0（+.02~+.03）。见 `loop_routing.md`, `loop_routing_sum.json`。 | 仅 toy/top-2/3 seeds；只测“全 K≥2 冻结 loop1”一个干预；未测只第二圈 freeze/随机路由/不同 top-k；FLOPs 未实测（解析上 top-2 比 top-1 更贵，不省算力）；真实模型与 #1 振荡根因仍未测。 |
| 3 | **隐状态回灌 vs token CoT** | **tiny 两任务追平；当前训练方法下 Qwen 纯 latent 未超过 17/30（单 P 17/30；3-seed 纯 P 30 题 17/16/13，mean 15.33；120 题 67/67/67 已审计为真实巧合、正确集合不同）；hybrid 按外评收掉；full-chain BPTT 15/30** | ① 变量追踪：token 100%；latent final-only 21.17±1.35%；latent+蒸馏 99.96±0.05%，state 100%。② 3位×1位长乘：token 100%；latent final-only **99.73±0.06%**（state only 17.5%）；latent+蒸馏 **99.97±0.06%**；tiny FLOPs +7.0%；Qwen 解析省 76.7%@Lp5 / 53.8%@Lp50。③ Qwen（**除 P 3-seed 补测外均 seed0 单 checkpoint**）：raw 0/30；token/soft **25/30**；一步 P **17/30**；**P 3 seeds：17/16/13，mean 15.33**（val cos .9888/.9925/.9911）→ 17 是最好 seed、均未超 17；DAgger 17→17→16；短段 BPTT ≤17；P+LoRA 短段 17→16→14。**#3b/#3c**：30 test：token 25、soft 25、proj 17、blend α=.25/.5/.75 = **23/24/24**、resid β=.25 **24**；**120 test**：token **85/120**、proj 67、blend .25 82、blend .5 83、**resid .25 =85=token**；**对照（30）**：blend_wrong α=.25 10、α=.5 0；resid_wrong 0；zeroP α=.25 0、α=.5 20、**α=.75 25**；noiseP α=.25 0、α=.5 4；noise_only 0。→ 低锚点区 P 不可替代且正确 token 关键，但单靠放大 token embedding（zeroP .75）也能到 25 → **不能推出“P 是主要信息载体”**；hybrid 仍需 token 解码，不省算力；**full-chain BPTT 17→15/30**。见 `qwen_latent_hybrid.md`、`SEED_AUDIT.md` 等。 | **当前训练方法下 Qwen 纯 latent 未超过 17/30（不能写成“这条路不可行”）**：MSE/DAgger/短段 BPTT/full-chain BPTT 均未超 17；**纯 P 3 seeds mean 15.33（13–17），未过“>17/30”判据**；hybrid 23–24（120 ≈ token）需 25–50% token 锚点且未超 token，不是纯 latent、不省 token/算力；**hybrid 按外评收掉**；**Qwen 子实验多为单 seed/单 P（见 SEED_AUDIT.md）**；120 题 3-seed P：**67/67/67/120 = 55.83%**（token 85/120=70.83%）。tiny 100% 不能迁移。 |
| 4 | **分叉出口** | **主扫描 + #4b 完成：LoRA 适配层达标（≈full）；行动保守门控条件成立；bottleneck 仍不足** | 主扫描（act=v[0]，3 seeds，R4–8）：speak/act 100%；**adapter r16** think .883–.933 vs **full .981–.995**（gap −6~−10pp）；rank64 无改善；rank128（2 seeds,~65% params）think .957/.964；shared（无 adapter）think .894–.911。**#4b**（act=4-hop 粗分类，R6/R8，3 seeds）：**LoRA-on-qkv/o/fc1/fc2 r16**（params **61%/59% full**）think **.996/.992** vs full **.985/.987**、macro .998/.996 vs .986/.990 → **适配层达标（≈/略超 full）**；bottleneck r16 仍差 think 2.6/3.6pp。**行动保守**：val 校准 selective risk 门控，speak 覆盖 ~100%/err 0；act 在目标 0.5%/1%/2% 下：adapter R6 覆盖 90.3/94.2/97.6%（err .64/1.09/1.87%）、full R6 89.9/94.7/97.4%；LoRA R6 本身 act err .14% → 覆盖 100%。**只省参数（~40%），不省 FLOPs（LoRA 估算反高 15–16%）**；未实测 wall-clock；val→test 校准有偏差。见 `fork_exits.md`、`fork_exits_act.md`。 | 合成查表；act=4-hop 粗分类非真实动作/非对称代价；门控是 post-hoc 阈值（无 abstain 类/非对称 loss）；full 本轮偏低（.985 vs 主扫描 .995）需再核；只 R6/R8、LoRA rank16；FLOPs 高、未实测 wall-clock；异步未测。**#4c 可选**：LoRA rank/位置消融、非对称 action loss、温度校准；否则记录并转其他回访项。 |
| 5 | **早退出** | **首轮 + #5b + #5c + #5d 完成：FLOPs 真降；#5d 放大模型+active-v2+torch.compile 后 wall-clock 仍慢 3–4× → 止损线触发，停止该线。结论仅限本 PyTorch 实现 + 7.94M 规模（full=1.000、evaluated 平均仅 1.00–1.46 层、任务太简单，不能外推真实 LLM）** | 原模型（T=20，L=6，d96）：full 97.61%（hard 94.75）；proj@.5 total 96.6/hard 92.5/avg 3.05 层；copy/zero 失败；active FLOPs 17.9→12.1/11.0 MFLOPs（**−32~−39%**）；B=1 慢 3.4–4.8×；batched B128 full .015 vs active .06 ms/seq（**慢 3–5×**；#5b/#5c 仅 2 seeds，见 `SEED_AUDIT.md`）。**#5d scaled（3 seeds）**：T=64、L=10、d=256、d_ff=1024、7.94M 参数；full **1.000**；proj@.5 **.9996/.9998/1.000**（质量在 0.5pp 内）；evaluated 平均 1.46/1.00/1.00 层（of 10），88.9% tokens 早退；**FLOPs full 1031.87 → active 375.5（s0, 36.4%）/339.1（s1/2, 32.9%）** → **−64~−67%**；但 wall-clock（3 seeds 均值）：B1 full 3.034 → active **10.903**（0.28×）；B32 .119→.434（0.27×）；B64 .075→.234（0.32×）；B128 .053→.169（0.32×）。active-v2（少 sync/预分配/exit head 只算 active）≈ 无提升；装 `triton-windows` 后 **torch.compile 可用**：compiled_full B128 **.042–.043** vs eager .050–.053，但 compiled_active **.156–.162** ≈ eager，无加速；最优早退出 vs 最优 full **speedup 0.26–0.34×（慢 3–4×）**。见 `early_exit.md`、`early_exit_active.md`、`early_exit_batched.md`、`early_exit_d.md`。 | **止损线（跑前写定）触发 → 停止早退出线**：更大模型/T + active-v2 + torch.compile 下，质量满足（−0.00~−0.04pp）且 FLOPs −64~−67%，但 end-to-end wall-clock 仍慢 3–4×（speedup 0.26–0.34×）；无双测/专用 fused/sparse kernel 就无收益。原因：active-only 的 nonzero/gather/scatter/einsum/10 层 Python 调度/同步开销 > 省下的 65% 计算；full 的 dense+SDPA+compile 更快。**不再投入 #5d**；若要重启需从零写 fused/sparse Triton/CUDA kernel + CUDA graph（未做）。仅合成 LM、teacher-forced 全位置前向，非自回归 KV-cache 生成。 |
| 6 | **压缩比曲线** | **首轮 + #6b 完成（perceiver c6 欠训练已证实；随机/EMA target JEPA 预训练弱/负；learned 6× 仍最佳）** | 首轮：avgpool c2 1.000→c3 .561；learned c6 **.9993**、c9 .6046 → 拐点 6×–9×；perceiver c6 .4656、c9 .4050（1800 步）。**#6b**（3 seeds）：perceiver c6 **1800→3600 步：.487±.079 → .861±.194**（seeds .638/.996/.949；欠训练是主因之一，但 seed 方差大）；c9 .407→.477（仍低于 learned .605）。**JEPA 式预训练**：随机嵌入 target masked latent prediction **负**（c6 .445、c9 .399；frozen .357/.354）；**EMA target latent prediction** c6 **.619±.098**（seeds .711/.517/.630，> sup_short .487 但 **< sup_long .861**）、c9 .407（=sup_short，<sup_long .477）；frozen .381/.373 差。→ JEPA 预训练未超过“同算力多训有监督”；c6 仍需长训/高方差，c9 perceiver 架构瓶颈仍在；learned 高压缩最佳。见 `compression.md`、`jepa_compress.md`。 | 随机 target 是弱代理；EMA 只测 1 种 predictor/decay/1500 步；perceiver 仅 1 层 cross-attn/单组 queries；仅合成 2-hop；3 seeds；未严格对齐总 FLOPs；**未实测 FLOPs/wall-clock**；未测真实 LM/图像/生成；未做逐 token 自适应压缩。**#6c 可选**（多层 perceiver/更强 EMA target/实测 FLOPs）；主要未决仍是 #3 Qwen 端。 |
| 7 | **小规模推理 RL** | **首轮未超 SFT → #7b 修复：3/3 seeds 超 SFT（120 题 +5.0~+8.3pp）** | Qwen2.5-0.5B + MAWPS SFT LoRA；HF generate 有 bug（greedy 16/30），自定义 cached loop=25/30。首轮：hard pool 12 / global baseline，greedy 25/30 不变（`qwen_rl.md`）。**#7b**：**混合方差 prompt 挖掘**（train 最长 80 行采 G4 → 0<correct<4：seed0/1/2 = 5/8/6 个）+ **组相对 GRPO**（20 步，bs4×G6，lr1e-5，length_norm；exact-match reward）。**30 题**：SFT greedy 25/30 → **3/3 seeds 26/30**；pass@8 均值 **.889→.944**；pass@1 .725→.810。**120 题随机 test 子集（配对）**：SFT **85/120=70.83%** → RL **91/120 (+5.0pp, p=.031)** / **94/120 (+7.5pp, p=.0039)** / **95/120 (+8.3pp, p=.0064)**；3 seeds 均值 **77.78% (+6.94pp)**；配对 base-only 0/0/1 vs RL-only 6/9/11（几乎全是净修对）。训练 reward 0.50–0.79→1.00（3–15 步饱和，5–8 题小池）；30/30 与 120/120 输出含 ####，无 reward hacking 迹象；剩余错误仍以除法为主（RL 错 25–29/120 中 13–18 题含 `/`）。见 `qwen_rl_b.md`。 | 训练池极小（5–8 prompts）、reward 数步饱和、20 步、单 base/单数据集；无 KL/PPO clip/value model；120 子集非全 520、未在 120 上 pass@k；3 seeds p 未校正；未测过程 CoT 忠实度/对抗性 hacking。**#7c 可选**：更大 mixed 池（mine 300–520）、KL/clip、全 520+pass@k、SVAMP/multiarith 迁移、过程评估。 |

| 8（外评对照） | **Loop vs Depth 等 FLOPs** | **完成两组（D=6、D=8）：等 FLOPs 下 loop 无准确率优势；早期 deep 更快（D=8 loop_mid 到 450 步追平）；loop 省静态参数 50–87%、D8 略省峰值显存 8–10%，但推理 wall-clock 慢 9–13%** | **D=6**（p=8，cycle(4,3,1)，6 次 block 应用，**71.89 MFLOPs/seq 相同**，3 seeds×2000 步）：最终都 1.000；非饱和 curve step450 deep .752±.172 vs loop_mid .576±.058 / loop_all .643±.116；step600 **deep .952±.048** vs loop_mid .825±.120 / loop_all .862±.140；达 ≥95% 步数 667/800/867（≈17.1/21.8(+27%)/24.5(+43%)s 训练）；峰值显存 279.4/282.0/271.4MB（参数 50.1%/16.9% 但峰值不省）；interleaved infer **.03209/.03492(+8.8%)/.03626(+13.0%) ms/seq**。**D=8**（p=8，cycle(5,3，order15)，8 次应用，**95.85 MFLOPs/seq 相同**，3 seeds×1500 步）：最终都 1.000；step300 deep **.717±.037** vs loop_mid .593±.126 / loop_all .483±.032；step450 .974/.978/.901（loop_mid 追平）；step600 .986/.989/.978；params deep 2.649M / loop_mid 0.997M（**37.6%**）/ loop_all 0.336M（**12.7%**）；峰值显存 342.9/316.4(−7.7%)/308.3(−10.1%)MB；训练 41.6/42.7/43.1s；interleaved infer **.04245/.04703(+10.8%)/.04745(+11.8%) ms/seq**。**→ 等 FLOPs 下 loop 没有准确率优势（最终饱和；早期 deep 领先，D8 loop_mid 450 步追平）；只省静态参数、D8 略省峰值显存；推理 wall-clock 始终慢 9–13%；训练时间 +0.5~4%。** 变量深度 K=3..10 与 p=12/D=8 未学会/欠拟合，不作结论。见 `loop_vs_depth.md`。 | 仅 p=8 toy（D6/D8 最终都饱和，非饱和区只在 200–800 步）；d128/B=128；无 torch.compile/专用 kernel；未测推理峰值显存；无真实 Qwen loop 新训练；D8 首次顺序计时因 GPU 顺序偏差被高估，已用 interleaved 重测（以此为准）；variable-depth/p=12 未收敛。下一步：更大/更难非饱和任务 + compile/推理显存 + 真实规模，才决定真实 Loop 价值；当前记录为“等 FLOPs 下无速度/准确率优势，仅省静态参数”。 |

**依赖/顺序**： #1（proxy 已做，补强 1b）→ #2 路由 → #3 隐反馈（最关键，前置已做）→ #4 分叉 → #5 早退出 → #6 压缩 → #7 RL。**截至 Round 22（外评后）：#1/#2 toy 机制可行；#1b 重设计 fixed-K phase-lock / random-K 无振荡 K≥6 饱和；#3 tiny 支持、Qwen 纯 latent 阻塞（**P 3 seeds 17/16/13，mean 15.33，未超 17/30**；hybrid 23–24/30 已收掉、不省算力；单 checkpoint 事已记入 `SEED_AUDIT.md`）；#4b LoRA≈full（省参数不省 FLOPs）+ 行动门控；**#5d 止损线触发：scaled T64/L10/d256 7.94M、FLOPs −64~−67%，active-v2+torch.compile 后 wall-clock 仍慢 3–4× → 停止早退出线**；#6b perceiver 长训 .861 / JEPA 简化代理未超多训（不否定 JEPA）；#7b 3 seeds RL 超 SFT（120 题 +5.0~+8.3pp；train/test 0 重叠；标准 LoRA GRPO）；#8 等 FLOPs loop vs depth（D6/D8）：无准确率/速度优势、仅省静态参数、推理慢 9–13%**。**Seed 审计：Qwen #3 P/DAgger/BPTT/hybrid 单 checkpoint；#5b/#5c 2 seeds；#4 rank64/128 2 seeds、shared 1；#7 首轮 1；其余主实验 3 seeds**。**下一阶段：收尾（见 `NEGATIVE_RESULT_RECORD.md`）；#5 已止损（仅限本 PyTorch 实现/7.94M 规模，不能外推真实 LLM）；#3 是“当前训练方法下纯 latent 未超过 17/30”，不写成不可行；#8 loop 在 toy 无速度优势。若重启，须先明确新的省算力机制。**
**用户原话**：第 1 步结果决定第 2、3 步值不值得做。当前 proxy 通过，但局限明确，所以**值得做 #2/#3 的受控 pilot，同时补强 #1b**。

---

## 2. 实验卡片（设计/判据/三问；随进展更新）

### #1 Loop 周期性（已完成首轮 proxy；补强见 #1b）
- **旋钮**：循环次数 K 的训练分布（random vs fixed）；循环块共享权重；每圈 state。
- **看什么**：逐圈 logit lens（acc/NLL/entropy/top1p）；`‖h_{k+1}−h_k‖`（绝对/相对）；state/delta lag 相似度与 centered cosine；top-1 符号周期；MoE route（若适用）。
- **通过**：K 增加后质量单调或平稳、无周期（符号与状态）；最佳圈与 plateau 明确。
- **三问**：① 旋钮=K 分布/每圈状态；② 是否真省算力？K=5 后无收益→额外圈是浪费；random-K 不省，只换稳定性；③ 下游信息？目前只测 toy 输出，K≥5 稳定；held-out泛化未保住。
- **首轮证据**：`loop_periodicity.md`；`loop_periodicity_runs.json`；`loop_periodicity.json`；`detector_sanity.json`；`stepemb_n6_summary.json`；`neg5_runs.json`。
- **#1b 补强待办**： harder/non-memorized 任务（例如更大 p、多难度、非交换/多步程序）；或非收敛的 fixed-K 以检验 phase-lock；实际用户 loop 组件（learned step emb/gating/KV growth）对照；held-out 准确率>chance 才算“学会”。

### #2 Loop + MoE 路由（下一项）
- **旋钮**：MoE 路由（top-k expert assignment）是否随圈数变化；路由是否参与“深度收益”。
- **看什么**：逐圈 top-k 专家集合重合率（相邻圈 Jaccard / overlap；loop1 vs loop k）；route entropy；强制复用对照（第 2 圈及以后沿用第 1 圈专家集合）；质量 vs K；路由指标与质量提升（Δacc_k）的相关；跨 seed。
- **通过**：路由变化与质量提升显著相关；且强制沿用第一圈专家会降低质量（或如不降低，说明路由变化不是收益来源——负结果也要报告）。
- **三问**：①② 路由计算是否带来真实算力收益 vs 只是噪声；③ 下游信息/质量是否随路由变化改善。
- **设计草案**：基于 #1 的 toy（n=6 模 11 仿射），把 MoE 改为 top-2（4 experts）；训练 random-K（K∈6..10）3 seeds；评估：natural top-2 vs 强制 loop≥2 沿用 loop-1 top-2 专家集合（推理时固定）；也可比较“每圈固定同一组专家”/随机路由。输出 `loop_routing.py/json/md`。

### #3 隐状态回灌 vs token CoT
- **旋钮**：反馈路径（token 查表 vs 训练过的 h→embedding 投影/循环隐状态）；是否用可读 CoT 监督。
- **看什么**：同参数量/同训练预算下，任务准确率、NLL、序列长度/FLOPs、稳定性（长链是否退化）、可读性（保留出声对照）；串行任务（长乘法、变量追踪）。
- **通过**：隐反馈在串行任务上不输 token CoT，且更省推理算力（或至少不更贵）；若失败，定位是投影/状态漂移/优化/信息瓶颈。
- **三问**：① 旋钮=反馈路径与投影；② 真省算力？绕过词表可省 lm_head ≈27.6%/token（见 `ARCH_TEST_REPORT.md`），但训练成本/投影开销要计入；③ 下游信息？长链/串行变量状态是否保住。
- **前置证据**：零训练 raw h 0/30、norm 匹配 0/30、soft embed=25/30（`latent_feedback.md`）。**下一版必须训练** h→e 投影（或 Qwen 的 input adapter + LoRA），并以 token CoT、soft embed 为对照。
- **候选实现**：小 looped Transformer + 训练好的线性投影 `P: R^d→R^d` 把 h 映射回 input embedding；可加残差/归一化；目标=在长乘法/变量追踪上匹配 token CoT。先 CPU/GPU toy，再 Qwen LoRA 复现。

### #4 分叉出口
- **旋钮**：分支深度（倒数 4–8 层）、共享 trunk+小适配层 vs 完整分支副本、出口门控/损失权重（行动保守）。
- **看什么**：各出口（说话/行动/继续想）质量、任务间一致性、FLOPs/参数量、门控对错误行动的拒答率。
- **通过**：共享层+适配层质量接近完整副本，且省参数/算力；行动出口更保守（高置信才行动/错误率低）。
- **注意**：共享主干后适配层需单独训练；对齐中间层隐状态；行动 vs 说话 loss 权重/阈值。

### #5 早退出
- **旋钮**：出口头位置/训练方式（各层独立头）；KV 复制/投影规则；早退阈值/置信度。
- **看什么**：平均退出深度/FLOPs vs 质量；简单/困难 token 分组；KV 一致性；校准（ECE）。
- **通过**：简单 token 提前退出，整体质量损失可控；KV 规则与训练一致；相对 full 有实际 FLOPs 节省。

### #6 压缩比曲线
- **旋钮**：输入压缩比（JEPA 式编码/token 池化/下采样/重建瓶颈），固定主干。
- **看什么**：压缩比 vs 下游损失/准确率/FLOPs；重建/预测目标；拐点。
- **通过**：找到可压拐点（质量损失可接受且总成本下降）；报告“压了什么信息/丢是否可预测细节”。

### #7 小规模推理 RL
- **旋钮**：可验证奖励（数学/代码）、RL 算法（GRPO/PPO/REINFORCE）、训练预算、压缩主干/隐反馈。
- **看什么**：reward/准确率曲线是否可学习并超过 SFT/蒸馏；留出集泛化；reward hacking（格式作弊/答案泄露）。
- **通过**：出现可学习、可复现的奖励曲线且留出集提升；不算力刷分/不泄漏标签。

---

## 3. 轮次日志（Round Log）

### Round 1 — 2026-12-21（建立 Goal + 计划；#1 首轮已在前一轮完成）
- 建立新 Goal（旧 R1–R46 不继续）。
- 写本 plan；归档 #1/#2 前置（`loop_periodicity.md`、`ARCH_TEST_REPORT.md`、`latent_feedback.md`）。
- 关键判断： #1 proxy 通过但 memorized/convergent；**未复现振荡** → 不能宣称“已定位用户模型振荡原因”；#2 要测 top-2 overlap + 强制复用；#3 零训练直接回灌失败（需训练）。
- 下一步：#2 实现/运行（本轮或下一轮）；#1b 与 #3 训练版并行做小 pilot。

### Round 2 — 2026-12-21（#2 Loop+MoE 路由完成首轮）
- 新增 `loop_routing.py`：top-2 MoE（4 experts）；random-K（K∈{6..10}）；natural vs **forced-loop1**（K≥2 所有 token 沿用第 1 圈专家集合）对照；3 seeds × 1500 步。
- 结果：natural acc K=4 99.9%、K=5–10 100%；forced 仅 94.7→94.2%（K≥4）；natural−forced K≥3 全正（+4.8~+5.8pp）。相邻圈 Jaccard .748→.904；loop1-vs-k .748→.443；expert usage 均衡 ~.50；top-2 权重熵 .403→.586。循环级 overlap vs Δacc 相关 −.91/−.93/−.92（3 seeds）；样本级 churn vs gain ≈0。
- 判据判定：**通过（proxy）**——路由变化与质量提升在循环级/干预级相关；冻结路由稳定掉 ~5pp；但非逐样本预测器；top-2 专家计算约 2× top-1 FFN，不构成省算力。
- 输出：`loop_routing.md`, `loop_routing_runs.json`, `loop_routing_sum.json`, `loop_routing.log`；计划状态表已更新。
- 下一步（Round 3 起）：**#3 主实验**（训练过的 latent feedback 投影 vs token CoT，串行任务）；并行/随后 **#1b**（非记忆化/非收敛任务补强），再 #4 分叉出口。

### Round 3 — 2026-12-21（#3 首轮 pilot：变量追踪，trained latent feedback vs token CoT）
- 新脚本 `latent_vs_cot.py` + `analyze_latent_serial.py`：2 寄存器 mod 7、4 步加常数、T=5；prompt 16 tokens；2 层 d128 主干；**token CoT / latent final-only / latent+CoT distill** 三条件；params 全部 288,007。3 seeds × 2500 步、120k train / 3000 test。
- 结果：token CoT **100%**（chain 100%）；latent final-only **21.17±1.35%**（state_step 14.48%≈chance）；latent+distill **99.96±0.05%**（per-seed 100/99.97/99.90；state_step 100%）。**蒸馏是关键**；训练 14.9s vs 56.2s（3.8×）。
- 算力：tiny 实际 latent +5.2%（不省）；Qwen 0.5B 规模解析：T=5、Lp=16/50 时省 53.8%/35.5%（因跳过 4/5 次 lm_head）；不是实测，长链/训练成本计入待评估。
- 判定：**精度上“训练过的隐反馈追平 token CoT”在本 toy 成立；算力仅“有条件（规模依赖）潜力”**；不是长乘法、不是 Qwen 训练版。
- 输出：`latent_vs_cot.md`, `latent_vs_cot_tracking_summary.json`, `tracking_summary.txt`, `tracking_seed{0,1,2}.json/.log`, `tracking_pilot2.json`；计划状态表已更新。
- 下一步（Round 4）：**长乘法**（进位链）做 #3 第二任务；**Qwen 训练版投影**（截断 BPTT / gold CoT）复现零训练失败项；**#1b** 补强（非记忆/非收敛/learned step-emb 固定 K）以确认用户振荡是否能复现；之后 #4–#7。

### Round 4 — 2026-12-21（#3 续：3位×1位长乘法 + Qwen 一步投影蒸馏）
- 新脚本 `latent_vs_cot_mul.py` / `analyze_latent_mul.py`：3 位×1 位长乘法（进位链 10 tokens，6200 train/1000 未见 test 组合，T=10，params 289,162，3 seeds × 2500 步）。
  - token CoT 100% exact；latent final-only **99.73±0.06%** exact 但中间状态仅 17.47±1.93%（非人类进位链）；latent+蒸馏 **99.97±0.06%**、state 99.99%。tiny FLOPs latent +7.0%；Qwen 规模解析省 76.7%@Lp5 / 69.5%@Lp16 / 53.8%@Lp50；训练 15.7s vs 104.8/122.3s。→ 与追踪对照：**蒸馏必要性任务依赖**；精度上 tiny 两任务均追平。
- 新脚本 `qwen_latent_proj.py`：Qwen+MAWPS adapter 冻结；从 1074 train 金标 CoT 提 19340 个 (h→next token embed) 对训练 `P`（LayerNorm+MLP 512，~0.92M）；val MSE 6.58e-6、cos .9888、norm .998。递归隐反馈 30 test：**17/30=56.7%**（raw 0/30，token/soft 25/30）；30/30 `####`、22/30 parseable、top1p .963、entropy .115、非ASCII 0；丢 9/25 token 正确题，1 修回。→ 训练投影把胡话救回连贯 CoT，但一步蒸馏未弥合 exposure bias；下一步 scheduled sampling/短段 BPTT。
- 输出：`latent_vs_cot_mul.md`, `latent_vs_cot_mul_summary.json`, `mul_summary.txt`, `mul3x1_seed{0,1,2}.json/.log`, `mul3x1_pilot.*`；`qwen_latent_proj.md`, `qwen_latent_proj.json`, `.log`, `.pt`；计划状态表/文件地图已更新。
- 下一步（Round 5）：**Qwen 递归/scheduled-sampling 微调 P**（或 P+LoRA 短段 BPTT）尝试追平 25/30；#1b 补强（非记忆/非收敛/learned step-emb 固定 K 以复现/排除用户振荡）；然后 #4 分叉出口。

### Round 5 — 2026-12-21（Qwen DAgger 负结果；#1b 探索失败/有混淆）
- **Qwen DAgger**：`qwen_latent_dagger.py`：对一步投影 P 做 on-policy 隐状态 MSE 回归（400 train rows/轮→6945 对；与 teacher pairs 50/50；800 步只训 P；no Qwen BPTT）。round0 17/30 → round1 **17/30**（val cos .99595）→ round2 **16/30**（val cos .99715）。嵌入回归更好但答案不升反降 → 瓶颈不是 P 的嵌入重建，而是 token 级决策/CE；下一步要 **token-level 截断 BPTT** 或 LoRA 适配。报告 `qwen_latent_dagger.md`。
- **#1b 探索**：`loop_length_gen.py`：K 依赖目标（prompt 含 K，target=f^K(x0)，p=13，K=1..10；rand vs fixed-K=6；3 seeds）→ rand 曲线 [.072,.175,.228,.335,.071,.405,.086,.284,.242,.150]，fixed [.065,.145,.171,.173,.048,.415,.096,.176,.216,.171]；都 best K=6；learned step-emb（2 seeds）同样 best K=6，无改善。**但 p=13 的 `a^6=±1` 使 K=6 目标退化；且总体欠拟合（15–41%）→ 有混淆，不能用于 phase-locking 结论**；记录为失败探索（`loop_length_gen.md`）。p=11 初版 K=10 也因 F_11* 阶 10 退化，已弃。
- 下一步（Round 6）：（优先）**Qwen token-level 截断 BPTT** 微调 P（CE 穿过 Qwen；可并行短段）看能否 17→≥20/25；若仍不行，第 7 轮转 #4 分叉出口。另：#1b 重设计（非代数/随机置换）可延后；#4–#7 尚未开始，需进入。

### Round 6 — 2026-12-21（Qwen token-level BPTT 负结果；#3 暂告一段落，转 #4）
- 新脚本 `qwen_latent_bptt.py`：gold prompt/prefix + 4–8 步 P 隐反馈，next-token CE 穿过冻结 Qwen 反传（P-only 与 P+LoRA），加 MSE 正则；每 10–20 步评 30 test。
- 结果：smoke1（lr2e-4, chunk4, 12 步）17→**8/30**；smoke2（lr2e-5, mse1.0, chunk4, 20 步）17→16→16；smoke3（lr1e-5, chunk8, s0_prob.5, 24 步）17→17→17；P+LoRA（lr2e-5/5e-5, chunk6, 40 步）17→16→14。全部未超过初始 17/30；小/粗 BPTT 甚至退化。报告 `qwen_latent_bptt.md`。
- 判定：**Qwen 端隐反馈是已知未解缺陷**（一步 P=17/30；DAgger→17/17/16；短段 BPTT→≤17）。可能需更长/全量 BPTT、错误前缀采样、全参/大 LoRA、接口改动；tiny 100% 不直接迁移。按计划**转 #4**；#3 保留待回访。
- 下一步（Round 7）：**#4 分叉出口**——合成多任务（说话/行动/继续想）共享 trunk；分叉深度扫描（剩余 4–8 层）；共享层+适配层 vs 完整副本；3 seeds；判据=适配层质量接近完整副本、行动出口更保守；写 `fork_exits.*`。

### Round 7 — 2026-12-21（#4 分叉出口首轮：适配层未达 full；行动保守性未测）
- 新脚本 `fork_exits.py`：8 项 key→value 表 + 查询 q（18 tokens）；speak=v[q] 1-hop；think=v⁴(q) 4-hop；act=v[0] 4 档。trunk=4 层；分支深度 R=4..8（总深度 8..12）；adapter r16（1 份共享分支层 + 每分支每层 bottleneck adapter）vs full（3 份副本）；3 seeds×1000 步。
- 结果（speak/act 全 1.000，macro 差异全来自 think）：adapter r16 think .883–.933 / macro .961–.978；full think .981–.995 / macro .994–.998；**gap think −6~−10pp、macro −2~−3.3pp**；full R6 起饱和（R6–8 think .994–.995），adapter 无深度趋势。参数量 adapter 仅 full 46–53%，但 FLOPs 反而略高 2–3%（3 分支各跑共享层+adapter）；shared 无 adapter 才省 FLOPs（47/57M vs full 104/132M）但 think .894–.911。
- rank 扩展（2 seeds）：r64 无改善（R6 .898/R8 .914）；r128（~65% params）R6 .957/R8 .964，gap think −3~−4pp、macro −1pp，但 seed 方差大（.930/.998）；**不足称“接近”**。pilot 失败记录：sum-mod-8 act 只有 27–33%→改成 v[0] 可学；pilot2 任务太易 100%→改 4-hop/冲突。
- 判据：“适配层质量接近完整副本” **不通过（r16）/未定（r128 探索）**；**行动出口更保守未测**（act 饱和 100%，selective risk 无差异）→ #4b 待补。
- 输出：`fork_exits.md`、`fork_exits_runs.json`、`fork_exits_summary.json`、`fork_exits.log`、`fork_rank64_*`、`fork_rank128_*`、`fork_shared_*`、`fork_pilot*`；计划状态表/文件地图已更新。
- 下一步（Round 8）：**#5 早退出**——小 Transformer 各层出口头单独训练；简单 token/样本提前退出、质量损失可控；KV 复制/投影处理（token-level 或在序列级 proxy 中说明）；先设计合成 next-token/LM 或分类任务；写 `early_exit.*`。若时间：#4b 行动保守性 / LoRA adapter 回访。

### Round 8 — 2026-12-21（#5 早退出：proj KV 规则有效；实测 FLOPs 未做）
- 新脚本 `early_exit.py`：合成 LM（T=20，6 层 d96；easy=local +1，hard=长程 x[i-5]+x[i-7]）；每层独立 exit head 用 CE 训练（final CE + 0.5×exit CE）；3 seeds×1600 步。
- Full：easy 100%、hard 94.75%（第1层 64.4→2 90.6→3 94.4→6 94.75）；total 97.61%（seed0 欠拟合 92.84，seed1/2 100）。
- 早退：**proj**（深层 k_proj/v_proj 投影 exit hidden 生成 K/V）@thr.5 total 96.6/easy 100/hard 92.5/avg 3.05/6 全位置（eval 1.34/6）/easy1.0/hard1.74 层；@thr.99 total 97.47/avg 3.47/6；**copy@.9 .814/.591、zero@.9 .825/.615 → raw copy/zero 失败**；proj 规则是必要。
- 判据：proj 下“简单 token 提前退出、质量损失可控”首轮成立（easy 100%，total −1.0~−0.14pp，avg 层 −42~−49% 全位置）；但 **未真正跳过已退出 token 的 QKV/attention**（只 masked hidden 更新）→ 平均层数只是理论 proxy；FLOPs/wall-clock 未测；阈值未校准；seed0 欠拟合。
- 输出：`early_exit.md`、`early_exit_runs.json`、`early_exit_summary.json`、`early_exit.log`、`early_exit_pilot*`；计划状态表/文件地图已更新。
- 下一步（Round 9）：**#6 压缩比曲线**——固定小 Transformer 主干，变输入压缩比（JEPA 式池化/下采样/重建瓶颈），画压缩比 vs 下游损失，找拐点；写 `compression.*`。之后 **#7 小规模 RL**；回访 #4b/#5b/#3。

### Round 9 — 2026-12-21（#6 压缩比曲线：learned 6× 拐点）
- 新脚本 `compression.py`：合成 2-hop 查表（18 tokens：8 个 key→value 对 + q + SEP；目标 v[v[q]]，8 类）；固定 4 层 d128 主干（+CLS）；3 seeds×1800 步；30k train / 3k test；压缩前端对比 avgpool / learned block / perceiver。
- 结果（acc；CE）：**avgpool** c1 1.000、c2 1.000、c3 .561、c6 .395、c9 .379、c18 .355（拐点 2×）；**learned** c2/c3 1.000、**c6 .9993±.0006（18→3 tokens）**、c9 .6046、c18 .3984（**拐点 6×–9×**）；**perceiver** c2 .9998、c3 1.000、c6 .4656、c9 .4050（本预算拐点 3×–6×，可能欠训练）。主干 tokens 19→4@c6；压缩前端参数 learned +18%、perceiver +12%。未实测 FLOPs/wall-clock；非 JEPA 预测目标。
- 解释：能否压取决于前端是否保住键值绑定；固定 avgpool 3× 就崩，学习式线性块可撑 6×；9× 时 2-hop 信息明显丢失（掉 ~40pp）。
- 输出：`compression.md`、`compression_runs.json`、`compression_summary.json`、`compression.log`、`compression_pilot*`；计划状态表/文件地图已更新。
- 下一步（Round 10）：**#7 小规模推理 RL**——Qwen2.5-0.5B + MAWPS SFT LoRA；GRPO/REINFORCE 组基线；reward=exact match；对比 SFT baseline；pass@k/奖励曲线；查 reward hacking；写 `qwen_rl.*`。若时间：回访 #6b（JEPA 预测损失/perceiver 调优）与 #4b/#5b/#3。

### Round 10 — 2026-12-21（#7 小规模 RL 首轮：管线跑通、未超 SFT；发现 HF generate bug）
- **HF generate bug**：`diag_rl.py` 发现同模型同 prompt：HF `m.generate` greedy=16/30，而自定义 cached loop（喂 embed_tokens[next]）=25/30；RL 全部改用自定义 loop（与 SFT/token baseline 一致）。
- `qwen_rl.py`：Qwen2.5-0.5B+MAWPS SFT LoRA；exact-match 可验证奖励；hard-prompt pool 12 行（train 最长 100 中 SFT 错 4 行 + 8 随机对）；global baseline + length norm；run1 20 步 G6 lr1e-5，run2 40 步 G8 lr1.5e-5。
- SFT baseline：greedy **25/30**；pass@1 .738 / pass@8 **.867**。RL run1：greedy 25/30（@10/@20），pass@8 **.900**（pass@4 .891）；run2：greedy 25/30（@20/@40），pass@8 **.900**（pass@4 .880）。训练池 reward .50→.92–1.00（12 行过拟合）；组相对 GRPO 因组内全对/全错 → advantage≈0 不学习；改 global baseline 才有梯度。**未超 SFT（greedy 不变）；pass@k 小幅↑在 30 题噪声内**；无 reward hacking 迹象（30/30 ####，CoT 形式，无格式奖励）。错误仍集中 3 道除法题（0/8：`295/3`、`713/29`、`552/7`）。
- 输出：`qwen_rl.md`、`qwen_rl.json/.log/.pt`（run1）、`qwen_rl_s2.json/.log/.pt`（run2）、`diag_rl.py/.log`；计划状态表/文件地图/依赖已更新。
- **7 项首轮全部完成**（#1/#2 proxy 通过；#3/#4/#5/#6/#7 部分通过或未过）。下一步（Round 11）：回访最薄弱处——优先 **#4b 行动保守性 + 更强 adapter（LoRA on QKV/MLP）** 与 **#5b active-only 实测 FLOPs**；然后 **#7b 组内有异 prompt GRPO + 多 seed**、**#6b JEPA 预测目标/perceiver 长训练**、**#1b 非代数任务**、**#3b Qwen 新方法**。Goal 保持 active，不标记 complete。

### Round 11 — 2026-12-21（#5b active-only 实测：FLOPs 真降 32–39%，naive wall-clock 更慢）
- 新脚本 `early_exit_active.py`：实现真正跳过已退出 token 投影/attention 行/MLP 的 active-only 层循环；与 dense 仿真逐项核对质量/退出层数（seed0: .8991/.9099/.9132 完全一致；seed1: .9990/.9999/.9999；avgL 一致）。
- 用 `FlopCounterMode` 实测 matmul FLOPs（20 seqs，B=1）：full 17.9 MFLOPs/seq；active proj@.5 seed0 12.1 (.675)、seed1 11.0 (.613)；@.9 12.2/11.4 → **省 32–39%**。比 token-layer 比例（.569/.485）少，因为 attention 仍 attend T key、已退出 token 仍 K/V 投影、exit head 仍算全位置。
- Wall-clock（B=1 naive，100 seqs）：full 2.6 ms/seq；dense 仿真 7.5–8.0 ms；active 9.0–12.5 ms（**慢 3.4–4.8×**；Python/索引/bool-mask SDPA 开销主导）。**没有实测加速**；full 还可 batch 更快。→ #5 的“真省算力”结论：**算法 FLOPs 真降，工程 wall-clock 未省（新缺陷 #5c：batched active/compile/更大规模）**。
- 输出：`early_exit_active.md`、`early_exit_active.json`、`early_exit_active.log`、`exit_active_s{0,1}.pt`；计划 #5 状态/文件地图已更新。
- 下一步（Round 12）：**#4b**——行动保守性（abstain/非对称代价的 act 任务 + selective risk–coverage）；并试 **LoRA-on-QKV/MLP 或 per-branch norm** 看能否缩小 adapter vs full 的 think gap；随后 #7b/#6b/#1b/#3b。

### Round 12 — 2026-12-21（#4b：LoRA 适配层达标；行动保守门控成立）
- 修改 `fork_exits.py`：新增 `lora` 变体（共享分支层 + 每分支 LoRA rank16 on qkv/o/fc1/fc2）、`act_mode=think`（act=4-hop 粗分类，有错误）、`selective_gates`（val 校准阈值→test coverage/error）。
- 运行：R=6,8；variants=adapter r16 / lora r16 / full；3 seeds×1000 步；20k train / 2k val / 3k test；tag `fork_act`。
- **质量**：**lora r16**（params 61%/59% full）think **.996/.992** vs full **.985/.987**、macro .998/.996 vs .986/.990 → **适配层接近/略超完整副本，判据（质量）本轮通过**；adapter r16 仍差 think 2.6/3.6pp、macro .94/1.7pp；full 本轮偏低（.985 vs 主扫描 .995）需再核。LoRA 只省参数（~40%），FLOPs 估算反高 15–16%；未实测 wall-clock。
- **行动保守**：speak 覆盖 ~100%、err 0；act 用 val 校准 selective risk：adapter R6 覆盖 90.3/94.2/97.6% @ target 0.5/1/2%（test err .64/1.09/1.87%）；full R6 89.9/94.7/97.4%；LoRA R6 本身 err .14% → 覆盖 100%。**行动出口按风险条件性弃权、比说话更保守**；但为 post-hoc 阈值（非 abstain 类/非对称 action loss），val→test 有校准偏差；act=4-hop 粗分类非真实动作。
- 输出：`fork_exits_act.md`、`fork_act_runs.json`、`fork_act_summary.json`、`fork_act.log`、`fork_lora_smoke_*`；计划 #4 状态/文件地图已更新。
- 下一步（Round 13）：**#7b**（组内有对有错 prompt 的 GRPO + 多 seed/KL，或换 headroom 更大的任务）或 **#6b**（真 JEPA 预测目标 + perceiver 长训练）；#5c（batched active/compile）、#1b（非代数任务）、#3b（Qwen 新方法）依次回访。

### Round 13 — 2026-12-21（#7b：混合方差 prompt + 组相对 GRPO → 3/3 seeds 超 SFT）
- 修改 `qwen_rl.py`：新增 `train_mode=mixed_groups`（train 最长 80 行、每行采 G4；保留 0<correct<4 的 mixed prompt）、`mine_group`、`eval_seed`（固定 test 选择）；新增 `qwen_rl_eval.py`（120 题随机 test 子集 greedy 配对评估）。
- Mining：seed0/1/2 = **5/8/6 mixed prompts**（另有 4/3/3 all-wrong、71/69/71 all-right /80）；只用 mixed prompt 做 **组相对 GRPO**（20 步，bs4×G6，lr1e-5，length_norm；exact-match reward；无 KL/PPO clip）。
- **30 题 test**：SFT greedy **25/30** → **3/3 seeds 26/30**（@10 与 @20）；pass@8 base→RL：.900→.933 / .867→.967 / .900→.933（均值 .889→**.944**）；pass@1 均值 .725→**.810**；pass@4 均值 .861→**.918**。训练 reward：.583→1.0（seed0, step3）、.500→1.0（seed1, step15）、.792→1.0（seed2, step5）；5–8 题小池迅速饱和。
- **120 题 test 子集（配对）**：SFT **85/120 (70.83%)** → seed0 **91/120 (+5.0pp, McNemar p=.03125)**、seed1 **94/120 (+7.5pp, p=.00391)**、seed2 **95/120 (+8.3pp, p=.00635)**；3-seed 均值 **93.33/120 = 77.78% (+6.94pp)**；配对 base-only 0/0/1 vs RL-only 6/9/11（几乎全是净修对，无退化）。错误仍以除法为主（base 错 35 中 23 含 `/`；RL 错 25–29 中 13–18 含 `/`）。
- Reward hacking：exact-match、无格式奖励；30/30 与 120/120 输出含 `####`，保持 CoT，无格式刷分；增益来自答对。小池/20 步/单 base/单数据集/120 子集未做 pass@k 是限制；无 KL/PPO clip/value model。**#7 的“未超 SFT”缺陷已修复**；#7c 可放大/加固。
- 输出：`qwen_rl_b.md`、`qwen_rl_g.json/.log/.pt`、`qwen_rl_g_s1.*`、`qwen_rl_g_s2.*`、`qwen_rl_eval_base.json/.log`、`qwen_rl_eval_g{0,1,2}.json/.log`；计划 #7 状态/文件地图已更新。
- 下一步（Round 14）：优先 **#6b**（真 JEPA 预测目标 + perceiver 长训练/调优）或 **#5c**（batched active + torch.compile 实测 wall-clock）；然后 **#1b**（非代数任务重设计）、**#3b**（Qwen 端新方法）；#7c/#4c 可选。

### Round 14 — 2026-12-21（#5c batched active-only：质量一致，但 wall-clock 仍慢于 full 3–5×）
- 新脚本 `early_exit_batched.py`：batched active-only（展平 batch 内 active token；einsum 批量 attention；仅 active 做投影/O/MLP；退出 token 仅 proj K/V）；加载 `exit_active_s0/s1.pt`（#5b 模型）；test 2000；proj、thr .5/.7/.9；B=32/64/128 计时。
- **正确性**：batched active 与 dense 仿真逐项一致（seed0 .8991/.9099/.9132；seed1 .9990/.9999/.9999；avgL 一致）。
- **wall-clock**：B=128 时 full **0.015**、dense 0.05、active **0.06 ms/seq**；B=64 full 0.032 vs active 0.11–0.16；B=32 full 0.06–0.08 vs active 0.23–0.42 → **active 比 full 慢 3–5×**。full 的 batch+融合 SDPA 在 tiny 模型上极快；active 的索引/展平/einsum/多层 Python 调度开销盖过 32–39% FLOPs 节省。
- 结论：#5 最终为 **FLOPs 真降 32–39%（#5b），但 B=1 与 batched B32–128 的 wall-clock 均未省、反而更慢**；不能宣称加速。要真实提速需更大模型/T 或专用 kernel/compile；tiny toy 下记录为明确负结果。
- 输出：`early_exit_batched.md`、`early_exit_batched.json`、`early_exit_batched.log`；计划 #5 状态/文件地图已更新。
- 下一步（Round 15）：**#6b**（真 JEPA 预测目标 + perceiver 长训练/调优）优先；然后 **#1b**（非代数任务重设计）、**#3b**（Qwen 端新方法）；#7c/#4c/#5d 可选。

### Round 15 — 2026-12-21（#6b：perceiver 欠训练 + JEPA 式预测预训练：随机 target 负，EMA target 弱正但不如多训）
- 新脚本 `jepa_compress.py`（random-target masked latent prediction + sup_long）；`jepa_ema.py`（EMA-target latent prediction）。任务同 #6（2-hop 查表，18 tokens，固定 4 层 d128 主干；perceiver c6=3 latents / c9=2 latents；3 seeds；30k/3k）。
- **perceiver c6 欠训练**：sup_short(1800) **.487±.079** → sup_long(3600) **.861±.194**（seeds .638/.996/.949；seed0 仍低）；c9 .407→.477（learned c9 .605 → M=2 perceiver 架构仍不够）。
- **随机目标 JEPA**（mask 4/8 values；预测冻结随机 target embedding）：c6 .445±.022（<sup_short）、c9 .399±.006；frozen c6 .357/.354 → 负。
- **EMA 目标 JEPA**（在线看 masked，EMA 压缩器看 full；预测 latents）：c6 **.619±.098**（seeds .711/.517/.630）> sup_short .487，但 **< sup_long .861**；c9 .407±.008（=sup_short，< .477）；frozen .381/.373 差。→ JEPA 预训练未超过“同算力多训有监督”；EMA 是唯一正帮助的预测目标但不够。
- 输出：`jepa_compress.md`、`jepa_compress_runs.json/_summary.json/.log`、`jepa_ema_runs.json/_summary.json/.log`、`jepa_smoke_*`、`jepa_ema_smoke_*`；计划 #6 状态/文件地图已更新。
- 下一步（Round 16）：**#1b** 非代数任务重设计（随机置换/非线性 map/pointer chasing，修正 p=13 的 K=6 混淆）或 **#3b** Qwen 端新方法；#6c/#7c/#4c/#5d 可选。

### Round 16 — 2026-12-22（#1b 重设计：无代数混淆 pointer chasing；fixed-K 真 phase-lock；random-K 无振荡/K≥6 饱和）
- 新脚本 `loop_chase.py`：8 状态随机置换表（cycle type 4,3,1，order 12；f^K 对 K≤10 非恒等）pointer chasing；prompt 含表 `[0,f0,...,7,f7,x0,SEP]`；K=1..10 用 K embedding 加在 SEP；1 looped MoE block d160 top-1 4 experts；3 seeds×3000 步，40k train / 2k test。
- **fixed-K=6**：acc by K = `.124 .168 .515 .454 .171 **.590** .130 .381 .384 .343`（sd .003–.062），**best K=[6,6,6]**；K5 .171、K7 .130 → phase-locking 复现（无代数特殊 K）。次要峰 K3 .515/K4 .454/K8 .381 来自 (4,3,1) 循环局部重复。
- **random-K**：`.343 .586 .790 .918 .993 1.000 1.000 .996 .961 .998` → 无周期/无 phase-lock；K≥6 饱和 1.000，K5 .993；短 K1–3 欠拟合（.343/.586/.790）；best K per seed [4,5,6]（K≥5 并列 1.0）。→ #1 的“单调上升→平台、无周期”在非代数 K 依赖任务复现；fixed-K phase-lock 是真实训练分布效应。
- 失败记录：1200 步 d128 pilot 两者欠训练（rand best K7 .99 但其他 .3–.7；fixed best K4 .46）→ 不能下结论；3000 步 d160 后 rand 高 K 到 1.0 才干净。旧 p=13/p=11 仿射实验作废（见 `loop_length_gen.md`）。
- 输出：`loop_chase.md`、`loop_chase_runs.json/_summary.json/.log`、pilot/v2 文件；计划 #1 状态/文件地图已更新。
- 下一步（Round 17）：**#3b Qwen 端新方法**（唯一大的未决；可试错误前缀采样+token CE / 全量 BPTT / 更强 latent 接口 / 或明确记为 Qwen 级阻塞）；#1c/#6c/#7c/#4c/#5d 可选。

### Round 17 — 2026-12-22（#3b：hybrid 读出 23–24/30 定位“锚点”瓶颈；full-chain BPTT 反而 15/30）
- 新脚本 `qwen_latent_hybrid.py`（推理时混合 `P(h)` 与 `argmax` token embedding）；30 test 同前；P=`qwen_latent_proj.pt`。
- 结果：token 25/30、soft 25/30、纯 proj **17/30**；**blend α=.25/.5/.75 = 23/24/24**；resid β=.25/.5/1.0 = 24/22/20。→ **只加 25% token 锚点就 +6；50% 锚点 24/30**；P(h) 含所需信息，纯 latent 的瓶颈主要是读出/锚点对齐；但未超过纯 token 25，且是 hybrid 非纯 latent。
- **full-chain BPTT**（`qwen_latent_bptt.py --chunk 24 --s0_prob 1.0`，从 prompt 起 24 步隐反馈，CE 穿 Qwen，P-only，60 步 lr2e-5，mse_w.5）：START 17/30 → step20/40/60 均 **15/30** → **负结果**（比一步 P 更差）。
- 结论：**Qwen 级纯隐反馈明确未解/阻塞**（MSE/DAgger/短段 BPTT/full-chain BPTT 均未超 17；full-chain 15）；hybrid 23–24/30 是折中（~25–50% token 锚点）；tiny 100% 不能迁移。后续可试 hybrid 目标训练 P/可学习门控，否则记为 Qwen 级阻塞。
- 输出：`qwen_latent_hybrid.md`、`qwen_latent_hybrid.json/.log`、`qwen_latent_fullbptt.json/.log/.pt`、`qwen_latent_fullbptt_smoke.*`；计划 #3 状态/文件地图已更新。
- 下一步：可选 **#3c**（hybrid 目标训练 P / 可学习双流门控，最好 120 子集）；**#1c/#4c/#6c/#7c/#5d** 回访；或若接受 7 项结论 + 明确 #3 Qwen 阻塞，则整理最终总报告与验收表。

### Round 18 — 2026-12-22（外评修正：hybrid 120 + 对照；RL 无泄漏核查；等 FLOPs loop-vs-depth 优先对照）
- **外评修正（#3c）**：`qwen_latent_hybrid.py` 扩展到 120 test + controls：120 题 token **85/120**、proj 67、blend .25 82、blend .5 83、**resid .25=85=token**；30 题 controls：blend_wrong .25=10、.5=0、resid_wrong=0；zeroP .25=0、.5=20、**.75=25**；noiseP .25=0、.5=4；noise_only=0。→ 修正初版归因：**低锚点区 P 不可替代且正确 token 关键，但单靠放大 token embedding（zeroP .75=25）也可到 token 水平，不能称“P 是主要信息载体”**；hybrid 仍是 token+latent、需 token 解码、不省算力；纯 latent 17/30 仍阻塞。
- **RL 泄漏核查**：train 1074 与 test30/test120 的 question 交集均为 **0**；RL 训练池只来自 train 最长 80 行（mixed_groups mining）；test 仅评估。→ 无 train/test 泄漏；RL 结果（70.8→75.8–79.2%）是**标准 LoRA GRPO**，不是新架构证据。
- **外评优先对照 #8：等 FLOPs loop vs depth**（`loop_vs_depth.py`，固定 D=6 pointer-chasing，3 seeds；`lvd_bench.py` clean timing）：每 token 均 6 次 block 应用，FlopCounterMode 均 **71.89 MFLOPs/seq**；acc 三者都 **1.000±0**（任务饱和）；params deep 1.988M / loop_mid 0.997M（50.1%）/ loop_all 0.336M（16.9%）；训练 41.8/42.0/43.5s；clean 推理 **0.0324/0.0350/0.0357 ms/seq**（loop 慢 8%/10%）；训练步 **25.6/27.2/28.3ms**（loop 慢 6%/11%）；pilot loss@600：deep .226 < loop_mid .323 < loop_all .557。→ **等 FLOPs 下 loop 准确率无优势（饱和）；只省参数 50%/83%，wall-clock 反慢；无“更省推理时间”证据**。变量深度 K=3..10 版本未学会（mean .34–.40），不能用于结论；需要非饱和任务重测。
- **外评其他采纳**：toy 结论统一标为 **“机制可行（toy）”**，不再写成真实架构通过；JEPA 简化代理负结果**不否定 JEPA 想法**；#1 周期性未复现，fixed-K phase-lock 是训练分布效应；原始模型的周期/最优轮数需在原模型上查。
- 输出：`qwen_latent_hybrid.md`（§6 更新）、`qwen_latent_hybrid_120.json/.log`、`qwen_latent_hybrid_controls.json/.log`、`loop_vs_depth.md`、`loop_vs_depth_runs.json/_summary.json/.log`、`lvd_timing.json/.log`、`loop_vs_depth_pilot_*`、`loop_vs_depth_k_*`（失败 pilot）、`lvd_bench.py`；计划 #3、#8、依赖行、文件地图已更新。
- 下一步（外评优先）：**非饱和等 FLOPs loop-vs-depth**（p=16/D=8 或更难组合；先确认 600–1000 步 deep/loop 都 <100%；加 torch.compile/显存）；#3 Qwen 纯 latent 记为明确阻塞（可试 hybrid 目标训练 P/门控）；其余可选回访。

### Round 19 — 2026-12-22（等 FLOPs loop-vs-depth 非饱和曲线：deep 收敛更快；loop 只省静态参数，不省 wall-clock/峰值显存）
- 改 `loop_vs_depth.py`：加 `--eval_at` 中间 test 准确率、`peak_cuda_mb`；跑 3 seeds×2000 步 D=6，每步 FLOPs 仍完全相同 71.89M/seq（`lvd_curve`）。
- **非饱和区**：step450 deep **.752±.172** vs loop_mid .576±.058 / loop_all .643±.116；step600 deep **.952±.048** vs loop_mid .825±.120 / loop_all .862±.140；step800 .991/.973/.963；1500 后均 1.000。达 ≥95% 的 per-seed step 均值：deep **667**（600/600/800）→ loop_mid **800** → loop_all **867**；按 clean step 时间 25.6/27.2/28.3ms 折算训练时间 ≈17.1s / 21.8s(+27%) / 24.5s(+43%)。
- **峰值 CUDA 显存**：deep 279.4MB / loop_mid 282.0MB / loop_all 271.4MB——参数 50%/17% 但训练峰值不降（激活主导；loop_mid 略高）。
- 结论：**在等 FLOPs、非饱和收敛区，普通更深模型学得更快、到目标精度训练更省时；loop 没有准确率/wall-clock/峰值显存优势，仅静态参数少**。与 Round 18 的最终饱和 100% 一致；仅 p=8/D=6 d128 toy，未 compile/更大规模；variable-depth K 版本未收敛（不作结论）。
- 输出：`loop_vs_depth_curve_runs.json/_summary.json/.log`；`loop_vs_depth.md` §5 已更新；计划 #8/依赖行/文件地图已更新。
- 下一步：优先 **p=16 / D=8 或更难组合任务的非饱和等 FLOPs 对照** + `torch.compile`/推理显存；或接受 loop 在 toy 上无优势的结论；#3 Qwen 纯 latent 仍阻塞（hybrid 需 token 锚点、不省算力）。

### Round 20 — 2026-12-22（D=8 更难对照 + interleaved 计时：loop 无准确率/速度优势；D=8 loop_mid 450 步追平）
- `loop_vs_depth_hard.py` 支持 p/D/cycle；p=12/D=8 的 12 状态单循环在 800 步仅 ~chance（.10–.14，loss 2.3）→ 不作结论；改用 **p=8, D=8, cycle type (5,3) order 15**（8 次 block 应用，**95.85 MFLOPs/seq 相同**），3 seeds×1500 步，eval at 200/300/450/600/900/1200/1500。
- **D=8 曲线（mean）**：step200 deep .299 / loop_mid .308 / loop_all .281；**step300 deep .717±.037 vs loop_mid .593±.126 / loop_all .483±.032**；step450 .974/.978/.901（loop_mid 追平）；step600 .986/.989/.978；step900 .998/.999/.997；1200 均 1.0。→ deep 早期仍领先，但 D=8 时 loop_mid 到 450 步就追平（D=6 要 800）→ 差距是任务/深度相关的收敛速度差。
- **成本**：deep 2.649M params / loop_mid 0.997M（**37.6%**）/ loop_all 0.336M（**12.7%**）；训练 41.6/42.7/43.1s（+2.6%/+3.6%）；**interleaved 推理** .04245/.04703(+10.8%)/.04745(+11.8%) ms/seq；训练峰值显存 342.9/316.4(−7.7%)/308.3(−10.1%)MB（D8 有小幅节省，D6 无）。**D8 首次顺序计时 loop_mid .078 / loop_all .116 是 GPU 顺序/热偏差，已弃用；以 `lvd_bench2.py` interleaved 为准（D6 也重测：.03209/.03492(+8.8%)/.03626(+13.0%)）。**
- 结论：跨 D6/D8，**等 FLOPs 下 loop 无准确率优势、推理 wall-clock 慢 9–13%；仅省静态参数（+D8 峰值显存 8–10%）**。不再有“loop 更快/更强”的证据；真实规模/compile 仍待测。
- 输出：`loop_vs_depth.md`（§5b/§6/§7 更新）、`loop_vs_depth_hard2_runs.json/_summary.json/.log`、`loop_vs_depth_hard2_pilot_*`、`loop_vs_depth_hard_pilot_*`、`lvd_timing_interleaved_d6/d8.json/.log`、`lvd_bench2.py`；计划 #8/依赖行/文件地图已更新。
- 下一步：可做 `torch.compile`/推理峰值显存/更大 p 的非饱和任务；或收束为最终验收报告（7 项结论 + #3 Qwen 纯 latent 明确阻塞 + #8 loop 无速度优势）并考虑 Goal 完成。

### Round 21 — 2026-12-22（最终验收汇总：7 项结论/阻塞 + 外评对照 + 复现入口）
- 写 `FINAL_VERDICT.md`：总体判断（“推理更便宜”未证明；参数省有局部正结果；机制可行均为 toy；#3 Qwen 纯 latent 明确阻塞；JEPA 仅简化代理；RL 是标准 LoRA GRPO 非架构证据）；7 项验收表（判据/结果/判定/三问）；#8 D6+D8 等 FLOPs 对照；外评修正 6 条；复现入口表；明确阻塞与下一步。
- 当前 7 项状态：全部有可核验结论或明确阻塞；#8 外评对照完成；用户“直到 7 项均有结论或明确阻塞”的完成条件满足；Goal 标记 complete（研究仍可继续，见 FINAL_VERDICT §5）。
- 输出：`FINAL_VERDICT.md`；计划头/文件地图已提；`ARCH_TEST_REPORT.md` 链接已加。

### Round 22 — 2026-12-22（外评后：seed 审计；#5d 放大模型+active-v2+torch.compile → wall-clock 仍慢 3–4×，止损线触发，停止早退线；纯 P 3 seeds 未超 17/30）
- **Seed 审计**（`SEED_AUDIT.md`）：逐文件核对 seeds；主实验多数 3 seeds，但 **Qwen #3 的 P/DAgger/BPTT/hybrid 是 seed0 单 checkpoint**、#5b/#5c 2 seeds、#4 rank64/128 2 seeds、shared 1 seed、#7 首轮 1 seed。修正“每项都 ≥3 seeds”说法。**补 Qwen 纯 P 3 seeds**（30 test）：**17/16/13，mean 15.33**（val cos .9888/.9925/.9911）→ 原 17 是最好 seed；**3 seeds 均未超过 17/30**，按外评判据纯 latent 未通过；**120 题 3-seed 均 67/120 = 55.83%**（token 85/120=70.83%）。
- **#5d（用户指定唯一优先）**：训练 scaled early-exit LM（T=64，L=10，d=256，d_ff=1024，8 heads，**7.94M 参数**；3 seeds×1600 步）：full **1.000**；proj@.5 **.9996/.9998/1.000**；evaluated 平均 **1.46/1.00/1.00 层**（of 10），88.9% tokens 早退；**FLOPs 1031.87→375.5/339.1 MFLOPs/seq（−64~−67%）**。Wall-clock（3 seeds 均值）：B1 3.034→**10.903**（.28×）；B32 .119→.434（.27×）；B64 .075→.234（.32×）；B128 .053→.169（.32×）。active-v2（列表维护/预分配/少 sync）≈无提升；`triton-windows 3.9.0.post30` + `TRITON_CACHE_DIR` 后 `torch.compile` 可用：compiled_full B128 **.042–.043** vs eager .050–.053，但 compiled_active **.156–.162** ≈ eager，无加速；最优早退 vs 最优 full **speedup 0.26–0.34×（慢 3–4×）**。→ **止损线（跑前写定）触发：停止 #5 早退出线**（不再投入 kernel 工程；除非从头写 fused/sparse Triton/CUDA kernel）。
- 结论更新：**判决书 `FINAL_VERDICT.md` 需同步 #5d 止损结果与 seed 审计修正**；#3 纯 latent 更明确阻塞（3 seeds 13–17/30）；#7b 3 seeds 真实，Qwen #3 hybrid 为单 P（已收掉）。
- 输出：`early_exit_d.md`、`early_exit_scaled_train.py`、`early_exit_scaled_runs.json`、`exit_scaled_s{0,1,2}.pt`、`early_exit_d.py/.json/.log`、`early_exit_d_compile.py/.json/.log`、`SEED_AUDIT.md`、`qwen_latent_proj_seeds.py/.json`、`qwen_latent_proj_seeds_120.py/.json`。
- 下一步：无新增主线（#5 止损；#3 纯 latent 阻塞；#8 loop 无速度优势）；若继续，只剩外部可选：真 JEPA 目标、#3 改接口/更大测试集、#8 真实规模+专用 kernel、RL 更大池。

### Round 23 — 2026-12-22（67/67/67 审计、措辞收窄、负结果记录与入库）
- **67 异常审计**（`audit_p_seeds_anomaly.py`、`ANOMALY_67_AUDIT.md`、`ANOMALY_67_AUDIT.json`）：三 P checkpoint SHA256 不同（cf9e…/f65a…/b8e7…），6/6 参数 key 全不同（max diff .238–.263）；30 题 17/16/13；120 题 67/67/67 但两两生成 58–61/120 不同、对错 8 题/对不同、答案 43–45 不同；正确集合 pairwise 交集 63、三重 61；seed0 120 与更早 `qwen_latent_hybrid_120` proj 结果 120/120 一致。→ **真实总数巧合，不是同一 checkpoint/缓存/输出不受 P 影响**；55.83% 可引用但须说明正确集合不同、67<68（17/30 等比例）、远低于 token 85/120。
- **措辞收窄**：#5d 结论改为“这套 PyTorch 实现 + 7.94M 规模下没有省时间；full 1.000、evaluated 平均 1.00–1.46 层、任务太简单，不能外推真实 LLM；止损合理，不等于真实 LLM+专用 kernel 不可行”。#3 改为“当前训练方法下纯 latent 未超过 17/30”，不写成不可行。
- **负结果记录**：新建 `NEGATIVE_RESULT_RECORD.md`（收束：没有任何路线实测做到更便宜；FLOPs 降但 wall-clock 未省；参数省/机制 toy 可行；新机制门槛）。
- **入库**：`arch_test/.gitignore` 忽略 `*.pt`/`__pycache__`；把 `arch_test/*.py`、`*.json`、`*.md`、`*.log` 加入 git repo `E:/file/ai` 并 commit（checkpoint 448MB 不入库，SHA256 已记录；代码可复现）。
- 下一步：**收尾**；不再加实验；若重启，须先明确新的省算力机制（见 `NEGATIVE_RESULT_RECORD.md`）。

---

## 4. 文件地图

- 总报告：`ARCH_TEST_REPORT.md`；**最终验收汇总：`FINAL_VERDICT.md`**；**Seed 审计：`SEED_AUDIT.md`**；**负结果记录：`NEGATIVE_RESULT_RECORD.md`**；**67 异常审计：`ANOMALY_67_AUDIT.md`/`ANOMALY_67_AUDIT.json`/`audit_p_seeds_anomaly.py`**
- #1：`loop_periodicity.py`、`loop_periodicity_runs.json`、`loop_periodicity.json`、`loop_periodicity.md`、`analyze_loop.py`、`loop_periodicity_final.log`、`detector_sanity.py/.json`、`stepemb_n6_*`、`neg5_runs.json`；**#1b 旧探索（作废）**：`loop_length_gen.py`、`loop_length_gen.md`、`loop_length_gen_*`、`loop_length_gen_step_*`（p=13 代数混淆）；**#1b 重设计**：`loop_chase.py`、`loop_chase.md`、`loop_chase_runs.json/_summary.json/.log`、`loop_chase_pilot_*`、`loop_chase_v2_*`
- #2：`loop_routing.py`、`loop_routing_runs.json`、`loop_routing_sum.json`、`loop_routing.md`、`loop_routing.log`、`pilot_top2_*`
- #3：`latent_vs_cot.py`、`analyze_latent_serial.py`、`latent_vs_cot.md`、`latent_vs_cot_tracking_summary.json`、`tracking_summary.txt`、`tracking_seed{0,1,2}.json/.log`、`tracking_pilot2.*`（tracking）；`latent_vs_cot_mul.py`、`analyze_latent_mul.py`、`latent_vs_cot_mul.md`、`latent_vs_cot_mul_summary.json`、`mul_summary.txt`、`mul3x1_seed{0,1,2}.json/.log`、`mul3x1_pilot.*`（长乘法）；`latent_feedback.py/.json/.md`（零训练 Qwen 前置）；`qwen_latent_proj.py/.json/.md/.log/.pt`（一步投影）；`qwen_latent_dagger.py/.json/.md/.log/.pt`（DAgger）；`qwen_latent_bptt.py/.md` + `qwen_latent_bptt_{smoke,smoke2,smoke3,lora}.json/.log`（短段 BPTT，负结果）；**#3b/#3c**：`qwen_latent_hybrid.py/.md/.json/.log`（hybrid 读出 30）、`qwen_latent_hybrid_120.json/.log`（120 题）、`qwen_latent_hybrid_controls.json/.log`（wrong/zero/noise 对照）、`qwen_latent_fullbptt.json/.log/.pt`、`qwen_latent_fullbptt_smoke.*`（full-chain BPTT，负）；**seed 审计补测**：`qwen_latent_proj_seeds.py/.json/.log`（3 seeds 30 题）、`qwen_latent_proj_eval120.py`、`qwen_latent_proj_seeds_120.json/.log`（3 seeds 120 题）
- #4：`fork_exits.py`、`fork_exits.md`、`fork_exits_runs.json`、`fork_exits_summary.json`、`fork_exits.log`；rank 扩展 `fork_rank64_*`、`fork_rank128_*`；shared 下界 `fork_shared_*`；pilot `fork_pilot*`；**#4b**：`fork_exits_act.md`、`fork_act_runs.json`、`fork_act_summary.json`、`fork_act.log`、`fork_lora_smoke_*`
- #5：`early_exit.py`、`early_exit.md`、`early_exit_runs.json`、`early_exit_summary.json`、`early_exit.log`、`early_exit_pilot*`；**#5b**：`early_exit_active.py`、`early_exit_active.md`、`early_exit_active.json`、`early_exit_active.log`、`exit_active_s{0,1}.pt`（2 seeds）；**#5c**：`early_exit_batched.py`、`early_exit_batched.md`、`early_exit_batched.json`、`early_exit_batched.log`（2 models）；**#5d**：`early_exit_d.md`、`early_exit_scaled_train.py`、`early_exit_scaled_runs.json/_summary.json`、`early_exit_scaled_train*.log`、`exit_scaled_s{0,1,2}.pt`（3 seeds，7.94M）、`early_exit_d.py/.json/.log`、`early_exit_d_compile.py/.json/.log`、`early_exit_d_compile_s0/s12.json/.log`（active-v2+torch.compile）
- #6：`compression.py`、`compression.md`、`compression_runs.json`、`compression_summary.json`、`compression.log`、`compression_pilot*`；**#6b**：`jepa_compress.py`、`jepa_ema.py`、`jepa_compress.md`、`jepa_compress_runs.json/_summary.json/.log`、`jepa_ema_runs.json/_summary.json/.log`、`jepa_smoke_*`、`jepa_ema_smoke_*`。**#6c 可选**（多层 perceiver/更强 EMA target/实测 FLOPs）
- #7：`qwen_rl.py`、`qwen_rl.md`、`qwen_rl.json/.log/.pt`（run1）、`qwen_rl_s2.json/.log/.pt`（run2）、`diag_rl.py/.log`（HF generate vs 自定义 loop 诊断）、`qwen_rl_smoke.*`（旧，作废）；**#7b**：`qwen_rl_b.md`、`qwen_rl_g.json/.log/.pt`（seed0）、`qwen_rl_g_s1.*`、`qwen_rl_g_s2.*`、`qwen_rl_eval.py`、`qwen_rl_eval_base.json/.log`、`qwen_rl_eval_g{0,1,2}.json/.log`
- #8（外评对照）：`loop_vs_depth.py`、`loop_vs_depth_hard.py`、`loop_vs_depth.md`、`loop_vs_depth_runs.json/_summary.json/.log`、`loop_vs_depth_curve_runs.json/_summary.json/.log`（D6 非饱和曲线+峰值显存）、`loop_vs_depth_hard2_runs.json/_summary.json/.log`（D8 3 seeds）、`loop_vs_depth_hard2_pilot_*`、`loop_vs_depth_hard_pilot_*`（p12 未学会）、`lvd_bench.py`、`lvd_bench2.py`（interleaved）、`lvd_timing.json/.log`、`lvd_timing_interleaved_d6/d8.json/.log`、`loop_vs_depth_pilot_*`、`loop_vs_depth_k_*`（变量深度，未收敛）
- 旧资产：`reports/QM8_MAWPS_full_s0.json`、`ckpt_QM8_MAWPS_full_s0/`、`lm_qwen_loop.py` 等（只读）
- 用户提案全文：本文件 §0 / 对话 2026-12-21。

---

## 5. 每轮协议（写给自己/子 agent）

1. 读本文件 + 当前 Goal；选**一个**明确问题（#2 或 #1b 或 #3 等），不要同时铺 7 个。
2. 预注册：脚本/指标/判据先写（可写进 plan 或报告），再跑；保留失败。
3. 小规模 smoke → 正式（多种子）；记录墙钟/显存/FLOPs；不跑无意义长训。
4. 更新：实验报告 md + JSON + 本文件状态/round log；把失败/缺陷写成下一轮的 TODO。
5. 如果结果要求改计划（例如 #1 未复现振荡、#2 无路由效应），**更新计划**而不是硬拗通过。

---

## 6. Round 24 日志（2026-12-22 晚，收口补测；历史状态表/旧文件地图见上文）

> 预注册/判据在各自新报告与 `GAP_AUDIT.md`；所有正式数字来自新 JSON/log；共享 GPU 下训练耗时（OOM 前）不作墙钟结论；显存 OOM 事件与串行整改见 `GAP_CLOSURE_PLAN.md`。

- **#4d/#4c（`fork_async.md`、`fork_action_cost.py`、`fork_gate_ft.py`）**：重训 LoRA/full R6/R8×3 seeds；CUDA streams 无加速/无早输出（总 0.96–1.12×、TFO 0.96–1.14×、TTA 0.93–1.05×）；同步 batch-3 向量化 LoRA 相对串行 LoRA 0.46–0.50×（B≤128）、相对串行 full 0.77–0.905×（B=1/32/128）、B512 反转 1.39–1.40×；质量同档。ECE：full act .0070→.0041、LoRA .0010→.0003；5:1 期望代价 full 阈值/校准/门控 .0657/.0637/.0794，端到端 gate FT .0772 vs .0616 → 未超阈值。
- **#8（`loop_vs_depth_more.md`、`loop_vs_depth_ext_bench.py`、`lvd_memory.py`、`loop_vs_depth_vardepth.py`）**：compile 对所有 variant 1.44–2.30×、loop 无一致优势；隔离推理显存 B128：D6 deep 32.13→29.34/26.70MB；D8 34.77→29.34/26.70MB；variable-depth bug 修复（K 条件 + 标签匹配）后 3 seeds：deep .9957、loop_mid .9633、loop_all .8582；step600 .709 vs .429/.400；D10/p8 1-seed pilot deep/loop_mid 均 1.000（非饱和；无 deep 早期优势；loop_all 中止）。旧 `loop_vs_depth_k_*` 保留为 bug 失败记录。
- **#6c（`jepa_v2.md`、`jepa_cost.py`）**：perceiver2 2-hop c6 1.0000、c9 .9994±.0010（learned c9 .8803）；c6 JEPA-v2 与 sup_long/sup_matched 持平（.9989/.9973/1.0000；frozen .8231；同 FLOPs 无净收益）；3-hop perceiver2 c6 .9203 vs none/learned 1.000。FLOPs learned c6 .233× none；wall-clock 仅 B1 .95×、B32/128 1.02–1.04×；perceiver2 1.5–1.8× 慢；前端 B1 .0406/.0572/.1907/.6560ms。
- **#7c（`qwen_rl_c.md`、`qwen_rl_c_summary.json`）**：T2 全 520 batched 421→436/437/446（+3.59pp 3-seed均值；Holm 显著）；120 顺序主结果 85→91/94/95；120 pass@8 .792→.858/.875/.883（+6.7~+9.2pp）。T9 strict CoT support 不升；first-eq 提升；无 hack/泄漏。**T3 压缩版**（mine300→mixed 仅 8；20 步；KL .05/clip .2；3 seeds；仅 30/120）：30 26/26/25、120 93/91/89（mean 91.0，+5.0pp）、pass@8 mean .8694；相对 #7b/T2 未进一步提升；严格预注册仅 1/3 raw p<.05 → 弱/未确认；KL≈0、clip 命中率 ~.09%、reward 3–5 步饱和。迁移/全520 T3 未做。
- **#1c/#2（`loop_more.md`）**：fixed-K=3/6/9 峰值 .633/.590/.892（均 3/3 seeds 在训练 K）；learned step-emb 短 K Δmean −.0439（负）；路由干预：natural 1.0000、forced .9477、freeze2_only .9989、freeze2_k2_readout 1.0000、random_from2 .9177、random_all .6966、fixed_01 .4891、fixed_loop1_group .5654（train A5–10）。复现严格 1e-9 容差未过（max|Δacc| 3.5e-8），但整数正确数 60/60、loss 3/3 逐位相同 → 数值等价（未改预注册标志）。
- **#3d（`qwen_latent_v2.md`）**：GPU parity 90/90 一致；P 集成 16/30、EMA β=.25 seed0 12/30（提前停）、P_rev 10/10/11（mean 10.33）→ 均未过 T30，按预注册不跑 T120；纯 latent 仍停在 17/30(s0)/15.33(3-seed)/67/120。
- **#5e（`early_exit_more.md`）**：E1 reduce-overhead 编译失败（OverflowError；未生成 graph）；手写 full CUDA graph .0631/.0452ms（B64/B128）慢于 compiled_full .0564/.0412；active 最优 .142–.159ms，speedup .257×（B64）/.276×（B128），any_active_faster=False → 止损维持。E4 val τ*=.4/.1/.1、pooled .3；ECE raw .004–.006→val-T ≤.001；无时间收益。E2 31.6M full .7282 未收敛（n=1，未 bench）；E3 Triton shared-memory OutOfResources 失败（未验证）。
- **资产与 OOM**：新增脚本/JSON/log/报告；新增 `.pt` 本地保存、不入库；OOM 事件（并发任务把显存顶到 15.7GB）后已停掉 exit 校准/latent EMA/RL 校验并串行重跑；RL T2 base/g0 首次结果丢失、后以 batch greedy 重评（118/120 文本、120/120 正确性校验；g1/g2 各 1 题差异已披露）。最终文件计数与同步见 `README.md`/`GAP_CLOSURE_PLAN.md`。

## 7. Round 25 日志（2026-12-23，06:30 起；第二轮收口；最新结论以 `FINAL_VERDICT.md §8` / `NEGATIVE_RESULT_RECORD.md §0.2` / `ROUND25_REPORT.md` 为准）

- **#5 早退出**：`early_exit_more.md §5`（C1 Triton 修复但 B128 +15.5% 慢；C2 31.6M 4800 步 .67925 未收敛；C3 timing-only FLOPs −33.6% 但 wall 0.24–0.27×；C4 绕过 reduce-overhead → 真 CUDA graph；full RO 最快、active RO 无收益 .257/.272×）；**`early_exit_seqlvl*.md`**：sequence-level 主正结果（3 seeds loss +.123pp、avgL 1.33、FLOPs −80~−90%、wall B1 1.63×/B32 1.84×/B128 3.60×；token active 仍慢）；鲁棒性（OOD/T32–48 保持；T65–67 未见位置退化；T80 不可跑；s0 损失集中 1.1% 自信错序列）；harder 4 项 1600/12000 步均不收敛（.794/.797；层0≈full）→ 不能回答；**harder2 `hard3_50` 3 seeds 收敛+有 layer0 梯度**（full .989/.975/.973；gap 4.29/15.72/4.58pp），seq loss +.495/+.419/+.577（2/3 ≤.5；mean +.497pp 边界）、avgL 6.27/2.02/2.53（mean 3.61）、FLOPs .646/.201/.259（mean .368）；OOD 2/3、high25 2/3、rest75 1/3、token 1/3 → **部分成立/边界**；未测墙钟（除非短独占）。
- **#4 分叉**：`fork_more.md`：F1 公平对照反转（full 同工程 best 全 B 快于 best LoRA 1.25–1.72×；LoRA 只省参数）；F4 异构 TTFB 0.35–0.48× 但总 wall≈R8、比 R6 慢 1.2×、质量 .9938；F2 五类 action 纯 expected-cost 坍缩、CE 锚定后仍负；F3 r8/r32/adapter 同档、per-branch LN 负（R6 .9842）、R4 欠拟合、R5 .9978；余量见 §8。
- **#7 RL**：`qwen_rl_c.md`：T2/T3 顺序 520（84.62%/83.78%）、T3 batched 83.40%、T9/fraction 分型、A2 迁移（无显著正向）、A4 对抗（hint 17→19；fake 12→14–16 但复制率 30–43%）；`weak_sft_rl.md`：WEAK100 短训 3 seeds 88.46%（sd 7.39pp）；**RL on WEAK100 3 seeds 495/493/478=93.97%（+5.51pp，3/3 改善，sd 1.79pp；fraction 全 164/165；non-fraction flat；s1 格式退化 56/520 无 `####`；strict 74–82%）**；WEAK25 外部 base 294/520=56.54%；WEAK25 RL / 步数曲线 / A5 / A6 状态见 `ROUND25_REPORT.md`。
- **#3**：`qwen_latent_v3.md`：SS-ft T30 18/17/16（17.0，未 >17）/T120 73/73/69（70.33；>67<77/85）→ 临界/exploratory；SS-scratch 15.67；ensemble T120 69/120；P_rev 10.33；B1 full-chain s0 17→16→17→17；B3 DAgger 3 seeds 方向负（round2 mean≤16）；B5/B1 s1-s2/short BPTT 状态见报告。
- **#6**：`jepa_v3.md`：perceiver3 只更快不更强；c6 归因 pred1/pre1500 更省且早期不差、最终无正贡献；c9 JEPA 无效（.9938/.581）；3-hop 仅 learned c6 1.0（perceiver2 .920、原 .528、4800 .914 未救回）；纯训练峰值 50–105MB；break-even K*≈1.7。
- **#8/#1/#2**：`loop_more2.md`：D10 3 seeds 全 1.0；D3 halt（conf/head wall≈always_K；stab .875× 仅均值/逐 seed 不稳）；D5 18/18（E4 top1≈top2 gap +.0525；E2 +.0121；E8 +.0791；aux0 +.0436；aux10 +.0491；top-2 不省 FLOPs）；2-03/2-04；D4/D2 状态见报告。`legacy_loop_replica.md`：低显存等效 replica R1–R8,R10（1.55656/1.52744/1.51629/1.51276/1.51129/1.51455/1.51367/1.51169/1.51092；R4–R10 平台；无 2–3 峰/R>3 退化/周期；原 R6 离群未复现；R9 未跑）。
- **tiny**：`tiny_more.md`：3-12 长链（token 100/latent_distill 100/latent_final 14.57%≈chance）；3-13 随机噪声 10/25/chain 全 100%（答案/state） vs 系统性弱教师链拖到 18.9–23.8%；3-14 direct .9999≈old .9996、train 0.668×、共享延迟 .905×、FLOPs direct/old .810、Qwen direct=token 0% 省。
- **资产/核验**：`ROUND25_REPORT.md`、`ROUND25_PLAN.md`、`ROUND25_NOTES.md`、`round25_verify.py/json`（73/73 PASS）；新增 `.pt` 本地不入库；显存多次逼近/超过 12GB（峰值 15.93GB 于 10:48），lead 多次暂停 toy/扩展、优先保弱基 RL/关键评测，无 OOM；所有 aborted/killed 试次保留并标注。

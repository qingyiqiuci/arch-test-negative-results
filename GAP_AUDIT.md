# GAP_AUDIT.md：负结果报告的缺口审计与可执行收口清单

**审计日期**：2026-12-22（Asia/Shanghai；报告文本审计截止约 22:02，在途状态跟踪至约 22:07）  
**审计对象**：`E:\file\ai\survive\arch_test`（以该目录当前快照为准；仓库副本仅作参照）。只读审计：通读全部 28 份既有 `.md`（含 `FINAL_VERDICT.md`、`NEGATIVE_RESULT_RECORD.md`、`VALIDATION_PLAN.md` 状态表/实验卡片/23 轮日志、`SEED_AUDIT.md`、`ANOMALY_67_AUDIT.md`、`ARCH_TEST_REPORT.md` 和每份子实验报告），并核对脚本、JSON、日志与 `.pt` 盘点；**未运行 GPU 训练，只新增本文件**。  
**审计快照**：审计开始时目录有 28 个 `.md`、38 个 `.py`、137 个 `.json`、93 个 `.log`、15 个 `.pt`（448.27 MB）；报告里写的“36 脚本 / 136 JSON”略旧。审计期间另出现**在途**的 `fork_async.py`（#4d，21:56 创建）及 `fork_async_train*.log/json`、`fork_async_ckpt_*.pt`；截至 22:07，LoRA/full × R6/R8 × 3 seeds 的训练与 `fork_async_train.json` 已落盘，但 `fork_async_bench.json`、bench 日志与总结报告仍未出现，故本文仍将其列为“在途、未完成”，不计入既有结论。

> **一句话结论**：按用户“7 项均有可核验结论或明确阻塞”的验收口径，现有报告已足；不必为把每条“未做”都做完而无限扩项。真正值得追加的是少量**低成本、直接改变证据强度**的补测（在途 #4d、RL 全 520 + pass@k、压缩端到端成本等），以及若继续研究时的少数高风险方向（#3 新纯 latent 接口、#8 非饱和任务）。AGI、真实多模态、Qwen 全参预训练、真实 LLM 专用 kernel、新 hybrid 等属于边界或已关闭项，不应硬做。

## 0. 读法与统计口径

- **“缺口”不只是实验缺失**：包括（a）需要新实验才能回答的核心未决；（b）报告明确标为 `#1c/#4c/#6c/#7c` 等的可选项；（c）应披露但不必补的限制边界；（d）只属于更大规模/新项目、当前收口不应启动的事项。  
- **类型**：`核心未决`＝影响某项主判据或“更便宜/更强”主结论；`可选项`＝明确写成可选/回访/低优先 TODO；`限制边界`＝范围或方法局限，宜写进限制而非硬做；`只属于更大规模不可行项`＝AGI、真实多模态、真实 LLM、Qwen 全参、专用 kernel 等更大项目或不可行宣称，不应作为本轮欠账。  
- **预计成本**：低＝只读 JSON/日志、已有权重上补评或分钟级；中＝小 toy 重训 3 seeds、Qwen LoRA 短训/较大评估，约十分钟到数小时；高＝新 Qwen 训练、新接口/新任务/新 kernel 或多日工程。  
- **建议**：`强烈建议/建议`＝收口或继续研究值得做；`可选`＝有余力再做；`低优先`＝明确列过但ROI低；`不建议`＝已止损/已关闭/边界，只披露；`在途`＝已有他人任务在跑，不重复；`条件性`＝仅当原模型权重/资源可用。  
- **编号**：`1-01`…`8-05` 对应父项 #1–#8；`X-01…X-04` 为跨项收口/治理。共 **63 条**（#1 6、#2 5、#3 15、#4 6、#5 7、#6 6、#7 9、#8 5、跨项 4）。  
- 出处写到“文件:行号”；同一事项多处出现时列主证据，后文详细清单再补原文要点。行号以当前文件为准。

## 1. 总览表

| 编号 | 父项 | 缺口描述（简） | 出处（文件:行号） | 类型 | 最小可验证实验 | 成本 | 建议 |
|---|---|---|---|---|---|---|---|
| 1-01 | #1 | 原模型/原设置的“2–3 轮最好”周期未复核；toy 无振荡，fixed-K phase-lock 只是训练分布效应 | `FINAL_VERDICT.md:17,57,86`；`loop_periodicity.md:82-88`；`loop_chase.md:55` | 核心未决 | 若有原 loop 权重/配置：K=1..10 质量+hidden lag，learned step-emb fixed-vs-random 对照 | 中–高（取决于原模型） | 条件性：有原模型才做；否则保留“未复核” |
| 1-02 | #1 | #1b 只测 fixed-K=6；未测 fixed-K=3/9 是否锁到各自 K；未测 K>10 外推 | `loop_chase.md:55-57`；`VALIDATION_PLAN.md:27` | 可选项 | 补 fixed-K∈{3,9}（及 K=11/12）3 seeds，看峰值是否落在训练 K | 中 | 可选；强化 phase-lock，不改主结论 |
| 1-03 | #1 | random-K 短 K=1–3 仍欠拟合；未测 learned step-embedding/课程/层数能否拉高 | `loop_chase.md:38-39,55-57` | 可选项 | random-K + learned step embedding/curriculum，3 seeds，K=1–5 细分 | 中 | 可选；低于 #3/#8 |
| 1-04 | #1 | 未实现自适应 halt；K≥6 额外圈无收益但未测真实省算力；halt 曲线缺 | `loop_chase.md:39,44,55-57` | 可选项 | 在已训 loop 上加置信/收敛 halt，报 acc–实际圈数/延迟曲线 | 中 | 可选；仅在“新省算力机制”立项后做 |
| 1-05 | #1 | #1b 无 FLOPs/墙钟；仅 8 状态、1 block d160、test 200/K；未在真实 loop/语言任务复现 | `loop_chase.md:55`；`VALIDATION_PLAN.md:27` | 限制边界 | 不另做；用 #8 等 FLOPs 对照并披露边界 | 高 | 不建议硬做；禁止外推 |
| 1-06 | #1 | 原 #1 是记忆型 toy（held-out≈chance）、只 n=6/K∈6..10、无 KV 增长/停步/门控/下游；旧 p=13/p=11 仿射作废 | `loop_periodicity.md:84-88`；`loop_length_gen.md:4,32-47`；`ARCH_TEST_REPORT.md:123-129` | 限制边界 | 不补；保留作废声明，旧仿射不得再引用为证据 | 高 | 不建议；已由 #1b 重设计替代 |
| 2-01 | #2 | 只测“全 K≥2 冻结 loop1”一个干预；未测只冻第 2 圈/随机路由/每圈固定同一专家 | `loop_routing.md:82`；`VALIDATION_PLAN.md:28` | 可选项 | 复用 3 seeds 权重做推理期对照：仅 K=2 冻结、随机路由、每圈固定专家 | 低–中 | 可选；低成本机制对照 |
| 2-02 | #2 | 未测不同 top-k/专家数/load-balance 权重敏感性 | `loop_routing.md:82`；`VALIDATION_PLAN.md:28` | 可选项 | top-1/top-4、2/8 experts、aux_w 扫描，2–3 seeds | 中 | 低优先；仅 toy 敏感性 |
| 2-03 | #2 | 循环级相关只有 9 个 transition；未做正式因果 mediation；样本 churn 不预测 gain | `loop_routing.md:83`；`VALIDATION_PLAN.md:28` | 可选项 | 更多 seeds/深度或 mediation 回归；明示“相关≠逐样本因果” | 低 | 低优先；不必强推因果 |
| 2-04 | #2 | 未实测 FLOPs/墙钟/显存，只专家层解析估算；top-2 约 2× top-1，不省算力 | `loop_routing.md:75,84` | 限制边界 | 不单独补；成本表用解析估算并标注非实测 | 低 | 不建议；“不省算力”已成立 |
| 2-05 | #2 | 记忆型 toy（held-out OOD）；4 experts/1 block d192；未测可读性/其他下游；不能解释用户振荡 | `loop_routing.md:76,80-85`；`VALIDATION_PLAN.md:28` | 限制边界 | 不补；保持“机制可行(toy)”表述 | 高 | 不建议外推 |
| 3-01 | #3 | Qwen 纯 latent 仍未过 >17/30：3 seeds 17/16/13、120 题 67/120；DAgger/BPTT/full-chain 全未超；需新接口/训练法 | `FINAL_VERDICT.md:82,101`；`NEGATIVE_RESULT_RECORD.md:84`；`SEED_AUDIT.md:39-41`；`qwen_latent_hybrid.md:63-67` | 核心未决 | 预注册一种纯 latent 新接口/新目标（门控/双流/更强 P/更大 LoRA 或 RL），3 seeds、120 题判据 >17/30；先与 hybrid 区分 | 高 | 值得继续时的第一研究项；否则接受明确阻塞 |
| 3-02 | #3 | 一步 P 为 teacher-forced MSE；暴露偏差未训练；未测 scheduled sampling/EMA/teacher-hidden 混合/mean-embed 初始化/尺度约束 | `qwen_latent_proj.md:60,65-72`；`qwen_latent_dagger.md:13` | 核心未决 | P 初值 mean-embed/identity-residual 或 scheduled sampling/EMA 正则，3 seeds，30+120 题 | 中 | 建议；与 3-01 同一路线，先做便宜变体 |
| 3-03 | #3 | DAgger 仅 2 轮、400 行/轮、单 seed、30 test、只训 P；lr/混合比/正则未扫；rollout 只走 gold 长度无 early stop | `qwen_latent_dagger.md:46-49` | 可选项 | 3-seed 复跑最佳配置/更多轮或 early-stop；否则仅作探索证据 | 中 | 低优先；负结果方向已清楚 |
| 3-04 | #3 | 短段 BPTT 只试 12–40 步、lr 1e-5–2e-4、chunk 4–8；未测更长/全链 P+LoRA、错误前缀采样、更大 LoRA/全参、验证集早停；不能证明更长 BPTT 必败 | `qwen_latent_bptt.md:39,43-47,57-58` | 可选项 | 错误前缀+token CE，P+LoRA，chunk 12–24/更长训练，3 seeds、验证集早停 | 高 | 可选；仅当继续 #3 时做一个强组合，不铺参 |
| 3-05 | #3 | full-chain BPTT 仅 1 组超参、P-only；未试 P+LoRA full-chain、更大 batch/更长步、错误前缀课程 | `qwen_latent_hybrid.md:52-53,63`；`FINAL_VERDICT.md:82` | 可选项 | P+LoRA full-chain 或 error-prefix curriculum，固定判据 | 高 | 低优先；单组已负，不宜扫参充主结论 |
| 3-06 | #3 | hybrid 仅推理期混合、未用 hybrid 目标训 P；controls 只 30 题、α 只 .25/.5/.75、wrong token 只 top-2/prev；未测其他 P/seed/norm/温度 | `qwen_latent_hybrid.md:46,63,102` | 可选项 | 不推荐；若做则是 hybrid 目标训 P + 120 题全 controls | 中 | 不建议：外评已明确收掉，不做新 hybrid |
| 3-07 | #3 | #3c 判据已收窄为“纯 latent 在更大测试集 >17/30”，不是 hybrid；120 题 3 seeds 仍失败；不再投新 hybrid | `SEED_AUDIT.md:41`；`FINAL_VERDICT.md:101`；`NEGATIVE_RESULT_RECORD.md:130` | 可选项 | 已执行；余下只走 3-01 的纯 latent 新方法 | 低 | 已关闭/不重开；保持判据 |
| 3-08 | #3 | Qwen 端未实测 FLOPs/墙钟/生成延迟；P 只省 lm_head 的解析收益，推理仍每步跑完整 0.5B；观测仍调 lm_head 取 argmax/EOS；hybrid 需 token 解码 | `qwen_latent_proj.md:24,60,72`；`qwen_latent_hybrid.md:58,101`；`qwen_latent_bptt.md:52`；`FINAL_VERDICT.md:11` | 限制边界 | 待纯 latent 质量追平后，在同缓存循环下 token vs P 端到端墙钟/FLOPs（含是否可省 lm_head） | 中 | 暂缓；质量未达标前不测成本、不宣称便宜 |
| 3-09 | #3 | Qwen #3 子实验 seed：P 已补 3 seeds；DAgger/短 BPTT/full-chain/hybrid 仍 seed0 单 checkpoint；hybrid/controls 同 P，30 题 23/24/25 无统计意义 | `SEED_AUDIT.md:15-18,45-46`；`FINAL_VERDICT.md:102` | 可选项 | 若要作为强负证据：DAgger 或 full-chain 补 3 seeds；否则维持“探索性”标注 | 中 | 低优先；正文已限定，论文硬化时再补 |
| 3-10 | #3 | 仅 Qwen2.5-0.5B + MAWPS + 一个 SFT adapter + 30/120 子集；P/hybrid 未跑全 520；无 GSM8K/其他模型/adapter；raw 只 zero-shot | `latent_feedback.md:234-235`；`qwen_latent_proj.md:70`；`SEED_AUDIT.md:46` | 限制边界 | 不本轮做；报告明确单模型单数据集/子集边界 | 高 | 不建议；更大规模另立项 |
| 3-11 | #3 | raw hidden 变体只测 post/pre h + L2 匹配；未测中间层/去噪/白化/均值协方差匹配/学习投影/残差注入；无词表投影部署未验证 | `latent_feedback.md:232-237`；`ARCH_TEST_REPORT.md:191-193` | 可选项 | 可选 h 定义/流形消融；P 已覆盖“学习投影”，低价值 | 中 | 低优先；仅披露边界 |
| 3-12 | #3 | tiny 仅变量追踪 + 3×1 长乘；无更长链/2×2/多任务/长度外推；3×1 组合空间小不能排除部分记忆；无 train-in/out 差异基线 | `latent_vs_cot.md:72-78`；`latent_vs_cot_mul.md:71-76` | 可选项 | 2×2 长乘或更长进位链，3 seeds；或加 train-in/out 记忆基线 | 中 | 低优先；Qwen 是瓶颈 |
| 3-13 | #3 | 蒸馏只用 gold teacher-forced CoT；未测噪声/错误/self-generated CoT、RL；追踪 final-only 失败可能是预算/课程/辅助损失 | `latent_vs_cot.md:74-75`；`latent_vs_cot_mul.md:74` | 可选项 | 噪声/错误 CoT 或 self-generated distillation 对照，3 seeds | 中 | 可选；对应用更相关，非收口必需 |
| 3-14 | #3 | tiny latent 多一个反馈步，可让 prompt 末隐状态直接读 v1 以省一步（未实现）；FLOPs 为 matmul 解析值，训练串行慢 3.8–7.8×；无 Qwen 实测 | `latent_vs_cot.md:39,59-60,76`；`latent_vs_cot_mul.md:38,66,75` | 可选项 | 实现 v1 直读版并实测 tiny FLOPs/墙钟；成本低 | 低 | 低优先；学术细节，不足以证明端到端 |
| 3-15 | #3 | 报告列出的 `qwen_latent_bptt*.pt`、`qwen_latent_fullbptt.pt` 实际不存在；JSON/log 在，权重缺失，无法从负结果权重续跑 | `qwen_latent_bptt.md:64-65`；`qwen_latent_hybrid.md:107`；目录实测 | 可选项 | 修文件清单/注明未保存；如需要，仅重跑目标 run 保存权重 | 低 | 建议顺手修；不为文件重跑全部 |
| 4-01 | #4 | #4 异步/并行分支的 wall-clock 完全未实测（仅解析 FLOPs +15–16%）；`fork_async.py`（#4d）在途，预注册 serial/full/lora、CUDA-stream、batch-3、TFO/TTA 对照，尚无 bench/报告 | `fork_exits.md:77,79`；`fork_exits_act.md:37,69`；`fork_async.py:1-30`；`fork_async_train.log` | 核心未决 | **不重复在途任务**；待 #4d 完成 3 seeds R6/8 × B1/32/128/512，输出 bench JSON 与报告；核对 logits diff 与预注册阈值 | 中 | 在途—最高优先收口；失败也按负结果入报告 |
| 4-02 | #4 | 行动保守只做 val 后验阈值；未训非对称 action loss/abstain 类；无 ECE/温度校准/期望效用；val→test 有偏；act 是粗分类非真实动作 | `fork_exits.md:63-66`；`fork_exits_act.md:57,68` | 核心未决 | 加 abstain/asymmetric loss 或温度校准，报 ECE、risk–coverage、expected utility，3 seeds | 中 | 建议；否则“行动更保守”仅降为 proxy 口径 |
| 4-03 | #4 | #4b full 偏低（R6 think .985 vs 主扫描 .995）；“LoRA 略超 full”可能是基线噪声，需更长步/多 seeds/不同 act 权重复测 | `fork_exits_act.md:36,67` | 可选项 | 3 seeds full 与 LoRA R6 act=think 同预算/更长训练，确认同档而非严格更优 | 中 | 建议中优先；影响质量结论措辞 |
| 4-04 | #4 | 只 R6/R8、LoRA rank16；未测 R4/R5/R7、per-branch LayerNorm、每层路由、LoRA rank8/32、adapter+LoRA、rank/位置消融 | `fork_exits_act.md:67-70`；`fork_exits.md:83` | 可选项 | LoRA rank/位置消融，2–3 seeds；其余原 #4c 列表 | 中 | 可选/低；非收口必需 |
| 4-05 | #4 | rank64/128 仅 2 seeds、shared 1 seed；rank128×3 seeds 未补（#4 主/LoRA 3 seeds） | `fork_exits.md:50,83`；`SEED_AUDIT.md:21-22` | 可选项 | 如保留 rank 结论则补 rank128 第 3 seed；LoRA r16 已达标，可不补 | 中 | 低优先；主质量结论不依赖它 |
| 4-06 | #4 | 合成查表/粗 act/任务高度相关；3 seeds/1000 步；full R8 或未全收敛；无真实模型/长序列、无 #3/#5 组合；仅单 GPU，非分布式/多卡服务 | `fork_exits.md:79`；`fork_exits_act.md:67,69`；`fork_async.py:29-30` | 限制边界 | 不补；披露 toy/单卡边界，真实动作/异步服务另立项 | 高 | 不建议；避免把 toy 外推真实架构 |
| 5-01 | #5 | 止损线已触发；未写自定义 fused/sparse Triton/CUDA kernel、未做 CUDA graph；重启唯一合理路径是专用 kernel + 更大模型/生成验证 | `early_exit_d.md:21,75,86`；`NEGATIVE_RESULT_RECORD.md:36,166`；`FINAL_VERDICT.md:83` | 只属于更大规模不可行项 | 若另立 kernel 项目：写 fused/sparse kernel + CUDA graph，最优 active vs compiled full 同质量下重测 | 高 | 不建议本轮；止损有效，勿用调参重开 |
| 5-02 | #5 | 只 7.94M/T64 合成 LM、teacher-forced 全位置前向；full=1.000、eval 平均 1.00–1.46 层、任务太简单；无真实 LLM/自回归 KV-cache 长生成 | `early_exit_d.md:22,81,91`；`FINAL_VERDICT.md:99` | 只属于更大规模不可行项 | 不在当前规模硬做；仅真实 LLM + 专用 kernel 新项目 | 高 | 不建议；结论严格限本实现/本规模 |
| 5-03 | #5 | 阈值未做 val 校准/ECE；#5d 主延迟只报 thr .5，.7/.9 只有质量；未测逐层阈值/连续两层一致 | `early_exit_d.md:37,81`；`early_exit.md:69` | 可选项 | 用现有 exit_scaled 权重做 val 校准/ECE（无需重训），报质量–延迟点 | 低 | 低优先；止损线已定，不建议重开 |
| 5-04 | #5 | KV 只用零参数 proj；未测可学习 cross-layer KV 投影/GQA/MQA；未测逐层阈值、per-layer KV 规则 | `early_exit.md:69-70`；`early_exit_d.md:91` | 可选项 | toy 消融可学习 KV/逐层阈值，固定硬件比墙钟；否则不重启 | 中 | 不建议；止损线已触发 |
| 5-05 | #5 | #5b/#5c 仅 2 seeds（#5b seed0 欠拟合）、未计训练/显存；#5d 3 seeds 已覆盖主结论；B1/16 计时只 128 序列，torch.compile 只测 B64/B128 前向，未 compile 整个 generation/训练 | `SEED_AUDIT.md:24-25,48`；`early_exit_active.md:74`；`early_exit_d.md:91` | 可选项 | 不补旧 #5b/c；保留“旧计时 2 seeds”限制；#5d 3 seeds 作主证据 | 低 | 不建议补；仅披露 |
| 5-06 | #5 | 只测 per-token 早退；序列级/batch 级早退（每序列内 easy+hard 都有，收益或有限）未试；未与 #4/#3 组合 | `early_exit_d.md:86`；`early_exit.md:71` | 可选项 | 新退出策略的同 FLOPs/同墙钟对照；属新机制，不是补旧实验 | 中 | 不建议；若重启需先立新机制 |
| 5-07 | #5 | FLOPs 只计 matmul，未计 softmax/LayerNorm/索引；full_fast 不算中间 exit heads；数字是特定实现/口径 | `early_exit_active.md:74`；`early_exit_d.md:91`；`NEGATIVE_RESULT_RECORD.md:38` | 限制边界 | 不补；成本表同时报 FLOPs 口径与墙钟，避免混用 | 低 | 只做口径披露，不需实验 |
| 6-01 | #6 | 未实测端到端 FLOPs/墙钟：只知主干 token 19→4；前端参数 +18%（learned c6）/+12%（perceiver），JEPA 预训练另加 1500 步；未做总计算严格对齐 | `compression.md:48,53-55`；`jepa_compress.md:73`；`FINAL_VERDICT.md:11`；`NEGATIVE_RESULT_RECORD.md:93` | 核心未决 | FlopCounterMode + CUDA event 测 c1/c2/c3/c6 learned/perceiver 的完整前向（含前端）；JEPA 报预训练摊销；同硬件 | 中 | 建议：便宜且直接闭合“降本”表述 |
| 6-02 | #6 | 未做变长/逐 token 自适应压缩；未测压缩对生成（CoT）而非 2-hop 分类的影响 | `compression.md:55` | 可选项 | 自适应压缩门控或压缩前端+生成任务；先做小 pilot | 高 | 可选/高；非收口必需 |
| 6-03 | #6 | 未测更强压缩器（多层/残差/vector-quantized）与预测辅助损失；learned c9 崩、perceiver c9 仍弱；未扫 query 初始化/温度/ema 衰减/预训练步数 | `compression.md:54`；`jepa_compress.md:78-82` | 可选项 | 多层/残差/VQ perceiver 在 c9，3 seeds；或 EMA target 超参小扫描 | 中 | 低优先；#6c 可选 |
| 6-04 | #6 | 真 JEPA 未做：无真实 teacher network/I-JEPA 多块 mask/更完整 EMA schedule；random target 是弱代理，EMA 只 1 种 predictor/decay .99/1500 步 | `jepa_compress.md:5,78-80`；`FINAL_VERDICT.md:84`；`NEGATIVE_RESULT_RECORD.md:151` | 可选项 | 在 2-hop 上实现 teacher-student latent prediction + 多块 mask，严格等 FLOPs、3 seeds；先不做真实多模态 | 中 | 可选；若继续 JEPA，先补此再谈否定/支持 |
| 6-05 | #6 | 未测真实语言/图像/长序列；仅合成 2-hop、单比、30k/3k、3 seeds、单主干；真实多模态前端未做 | `FINAL_VERDICT.md:84`；`jepa_compress.md:78`；`compression.md:53` | 只属于更大规模不可行项 | 不在本轮；若要真实多模态须另立数据/算力/评测项目 | 高 | 不建议/范围外；不得声称已验证多模态 |
| 6-06 | #6 | sup_long 只 3600 步；perceiver c6 seed0 .638 仍未收敛、方差大；需更长/更多 seeds；pre+sup=3300 vs sup_long=3600，计算预算未严格对齐 | `jepa_compress.md:53,80` | 可选项 | 5 seeds 或更长 sup_long；严格等总 steps/FLOPs 重比；否则只作感知器诊断 | 中 | 低优先；learned 6× 已更优 |
| 7-01 | #7 | 训练池极小（5–8 prompts）、reward 3–15 步饱和、仅 20 步；未做更大 mixed 池（mine_n 300–520/分层 30–60） | `qwen_rl_b.md:13,19,44,70,73`；`FINAL_VERDICT.md:92` | 核心未决 | 扩大 mining 到 300–520 或分层得 30–60 mixed；同配方 3 seeds；预注册 120/全 520 评测 | 中 | 建议：最直接的 RL 加固 |
| 7-02 | #7 | 只 120 子集、未跑全 520 greedy、未在 120 上做 pass@k；30 题太小；多 seed p 未校正；base 120=70.83% 低于全 520=80.77%（子集偏差） | `qwen_rl_b.md:58,60,71,73`；`FINAL_VERDICT.md:92` | 核心未决 | 用现有 base+3 个 RL adapter 跑全 520 greedy 与 120 pass@k；Holm/多重比较校正；只 eval、不重训 | 低 | **强烈建议**：现有权重即可、证据ROI最高 |
| 7-03 | #7 | 无 KL-to-SFT、无 PPO clip、无 value model；lr/KL/PPO 未调；仅组相对 GRPO（首轮 global baseline）；无漂移防护；单一 SFT base | `qwen_rl_b.md:28,65,70,73`；`qwen_rl.md:67-70` | 可选项 | 在 #7b 配方上只加 KL-to-SFT 或 PPO clip 一项，3 seeds；同池/同评测看增益与漂移 | 中 | 建议（次优先）；先于更大池若担心 drift |
| 7-04 | #7 | 未做过程 CoT 忠实度/可读性评估；只验最终答案与 `####`；未按题型系统分析/过程奖励；不能证明推理更忠实 | `qwen_rl_b.md:66,73`；`FINAL_VERDICT.md:33,92`；`NEGATIVE_RESULT_RECORD.md:105` | 可选项 | 在 30/120 子集做分步正确性/人工或规则 rubric、按题型（除法/多步）拆错；必要时做简短 CoT faithfulness 探针 | 中 | 建议；否则 RL 只证明 final-answer 提升 |
| 7-05 | #7 | 未做对抗性 reward hacking/攻击测试；只 exact-match+格式检查；小样本不能证明抗攻击 | `qwen_rl_b.md:72`；`qwen_rl.md:56` | 可选项 | 对 3 个 adapter 做对抗 prompt、格式/长度/重复/答案抽取绕过探针；预注册判定 | 低 | 建议低优先；可和 7-04 一并做 |
| 7-06 | #7 | 仅 MAWPS、单 base、单数据集；未做 SVAMP/multiarith 迁移；无多 SFT seed；无跨数据集/按题型泛化 | `qwen_rl_b.md:70,73`；`qwen_rl.md:67` | 可选项 | 先用现有 adapter 做 SVAMP/multiarith 零样本/少样本评测（数据已在 `data/real/`）；有信号再迁移训练 | 低–中 | 建议候补：先零样本 eval，成本低 |
| 7-07 | #7 | 未试中间奖励/子目标 RL、direct-answer/更弱 SFT 以留 headroom；MAWPS SFT 25/30 近天花板，增益空间小 | `qwen_rl.md:68-73` | 可选项 | 更弱 SFT 或 answer-only baseline 上复现 #7b 配方及子目标奖励，2–3 seeds | 中–高 | 可选；新研究方向，非收口必需 |
| 7-08 | #7 | `qwen_rl_b.md` 写 seed2 零样本 0/8 错题“待查（预计 2 道）”，未给出确切列表 | `qwen_rl_b.md:45` | 可选项 | 只读 `qwen_rl_eval_g_s2.json`/日志，报出 0/8 题号和是否包含 4/11；<5 分钟 | 低 | 建议顺手补；零 GPU |
| 7-09 | #7 | 首轮 RL 仅 1 seed（已被 #7b 3 seeds 取代）；无需回填；但“无多 SFT seed/base 方差”仍是限制 | `SEED_AUDIT.md:30,45,47`；`FINAL_VERDICT.md:102` | 可选项 | 不回填首轮；在报告保留“首轮探索性”；主结果用 #7b | 低 | 不建议补；仅披露 |
| 8-01 | #8 | 只 p=8 toy、D6/D8 最终都饱和 1.000、非饱和区仅 200–800 步；未在更大/更难任务（如 p=16/D8 或组合推理）确认 deep/loop 均 <100%；variable-depth K 与 p=12/D8 未收敛、不作结论 | `loop_vs_depth.md:13,39-43,48,69,98-99`；`FINAL_VERDICT.md:47,85`；`NEGATIVE_RESULT_RECORD.md:56` | 核心未决 | 先 pilot p=16/D8 或更难组合，确认 600–1000 步 deep 与 loop 均 <100%；再同 FLOPs/3 seeds/真实计时；否则只报 toy 边界 | 中–高 | 若继续 loop 研究则首补；收口可接受“toy 无优势” |
| 8-02 | #8 | loop 未测 `torch.compile`/融合/专用 kernel；仅 PyTorch 顺序循环；真实 Qwen loop 未训练、无新资产（不得用旧 R1–R46 混淆） | `loop_vs_depth.md:98-99`；`FINAL_VERDICT.md:85` | 可选项 | 先对已训/重训 D6/D8 加 compile（或 torch.compile 推理）测墙钟；真实 Qwen loop 另立项目 | 中–高 | compile 可选；真实 Qwen 不建议本轮 |
| 8-03 | #8 | 只测训练峰值显存；未测推理峰值显存；D8 训练仅省 8–10%、D6 不省，是否“省显存”不能只凭参数 | `loop_vs_depth.md:68,84-94,98`；`FINAL_VERDICT.md:85` | 可选项 | 对现有 3 seeds D6/D8 测 B1/32/128 推理峰值显存（torch.cuda.max_memory_allocated）；无需重训 | 低 | 建议：便宜且直接回答“显存正结果”边界 |
| 8-04 | #8 | 无真实 Qwen/语言任务、d128/B128、单 GPU、只 p=8/D6,D8；真实规模价值未定；旧 R1–R46 checkpoint 不可混用 | `loop_vs_depth.md:98-99`；`FINAL_VERDICT.md:85` | 限制边界 | 不当前做；真实 Qwen loop 需单独训练并声明新资产 | 高 | 不建议外推；只报“toy 无优势、仅省参数” |
| 8-05 | #8 | D8 首次顺序计时受 GPU 顺序/热状态影响被高估（.078/.116），必须用 interleaved；训练步计时也受 GPU 状态影响，以完整训练耗时为准 | `loop_vs_depth.md:35,92,98`；`FINAL_VERDICT.md:46` | 限制边界 | 不补实验；报告/引用统一用 interleaved 与完整训练耗时，弃用旧数 | 低 | 口径注意；不需做 |
| X-01 | 跨项 | 至今无路线在同质量下端到端 wall-clock < full；“推理更便宜”未被证明；继续前必须先说明“新的省算力机制”并满足门槛 | `NEGATIVE_RESULT_RECORD.md:13-16,157-166`；`FINAL_VERDICT.md:11`；`VALIDATION_PLAN.md:258` | 核心未决 | 先写 1 页机制+预注册：同质量墙钟<full、非饱和任务、质量护栏、同 FLOPs/硬件、3 seeds、报参数/峰值显存/时间、kernel 源码与止损线；过不了就不跑 | 低 | **前置门禁**：先写再决定是否做任何新 GPU 实验 |
| X-02 | 跨项 | 报告与目录不一致：报告 36 脚本/136 JSON vs 实测 38 py/137 JSON；BPTT 权重缺失；在途 `fork_async` 未进任何报告；`fork_async_train.log` 在审计时仅训练中 | `NEGATIVE_RESULT_RECORD.md:172-174,181`；`qwen_latent_bptt.md:64-65`；`qwen_latent_hybrid.md:107`；目录实测 | 可选项 | 盘点后统一文件地图与“已保存/未保存”表；把 #4d 的结果/限制写入 #4 与总表；更新脚本/JSON 计数 | 低 | 建议：零 GPU 收口，必须做 |
| X-03 | 跨项 | 子实验 seed 不足：Qwen DAgger/BPTT/fullchain/hybrid 单 seed；#4 rank64/128 2、shared 1；#5b/c 2；#7 首轮 1；#1 旧 step-emb 2；#8 variable-depth 1（未收敛）。主实验多数 3 seeds，但不能写“每项每子实验≥3” | `SEED_AUDIT.md:9-34,45-48`；`FINAL_VERDICT.md:102` | 可选项 | 不全面回填；只在把某子实验升为主证据时补 3 seeds；其余保持 exploratory 标注 | 中 | 低优先；“准确披露”优先于补跑 |
| X-04 | 跨项 | 不做 AGI 宣称、不继续旧 R1–R46 modular 线、不修改 `agi`；不主张纯 latent/早退出/JEPA 不可行；真实多模态、Qwen 全参预训练、真实 LLM 独立复现均未做 | `FINAL_VERDICT.md:4,93`；`NEGATIVE_RESULT_RECORD.md:146-153`；`VALIDATION_PLAN.md:4,19` | 只属于更大规模不可行项 | 只做边界声明与措辞收窄；不立 AGI/全参/真实多模态项目 | 高 | 不应硬做；明确范围，避免无限扩大 |

---

## 2. 按父项详细清单（原文要点与收口判断）

### #1 Loop 周期性 / 随机圈数（6 条）

**1-01 原模型周期未复核**（核心未决｜中–高｜条件性）。原文：`FINAL_VERDICT.md:17,86`“原始模型的周期/最优轮数需回原模型查”；`loop_periodicity.md:84`“记忆型 toy…不能外推到真实 LLM”；`loop_chase.md:55`“未在真实 loop 模型/语言任务上复现”。当前 toy 只证明 random-K 无振荡、fixed-K=6 锁在 K=6；不能替代原模型诊断。收口：若原 loop 权重/配置可用，做 K 扫描 + hidden lag + learned step-emb 对照；若不可用，在报告中标为“原模型未复核”，禁止暗示已定位原模型原因。

**1-02 fixed-K 只测一个点**（可选项｜中｜可选）。`loop_chase.md:55`：“仅 fixed K=6 一个固定点；未测 fixed K=3/9 等是否锁到各自 K（预期是）”；`:57` 列 #1c 扫描 fixed-K∈{3,6,9}。收口：补 3/9 两个训练分布点即可，期望峰值随训练 K 移动；不改变“random-K 无 phase-lock、短 K 欠拟合”的主结论。

**1-03 random-K 短 K 欠拟合**（可选项｜中｜可选）。`loop_chase.md:38-39`：“K1 .343、K2 .586、K3 .790…random-K 训练不等于每个 K 等好：早圈容量/优化偏置仍在”；`:57` 提 learned step embedding/课程学习拉到 >95%。收口：一个 random-K + learned step-emb 或课程学习 3-seed 对照；若仍拉不满，明确为容量/训练现象而非周期。

**1-04 自适应 halt 未实现**（可选项｜中｜可选）。`loop_chase.md:44`：“推理可以早停在 K~6（前提是有 halt 机制），但本实验未实现自适应停步”；`:39` K≥6 额外圈无收益。收口：在已训模型上加 halt（置信/状态稳定阈值），报准确率–实际圈数/延迟；没有 halt 就不能称“省算力”，且在 X-01 新机制门禁前不启动。

**1-05 #1b 成本与规模边界**（限制边界｜高｜不建议）。`loop_chase.md:55`：“3 seeds；test 200/K；无 FLOPs/wall-clock；未在真实 loop 模型/语言任务上复现”；`VALIDATION_PLAN.md:27` 只 1 block d160、8 状态。收口：不再做；在限制中声明不能外推真实 LLM，不用 toy 结果替代 #8 等 FLOPs 对照。

**1-06 原 #1 记忆型与作废资产**（限制边界｜高｜不建议）。`loop_periodicity.md:84-88`：held-out≈chance，“不是学会了模 11 算法”，只 n=6/K≥6，无 per-loop KV 增长/停步/门控，未测下游信息；`loop_length_gen.md:4,32-40` p=13 的 K=6 代数退化+欠拟合，作废；`:47` 称旧 #1b 为“未决缺陷”，但后续已被 `loop_chase.py` 替换。收口：旧仿射永久作废，不重做、不引用；DISCLOSE 原 #1 仅动力学 toy。

### #2 Loop + MoE 路由（5 条）

**2-01 只测一个干预**（可选项｜低–中｜可选）。`loop_routing.md:82`：“只测了‘全 K≥2 冻结 loop1’一个干预；未测‘只第二圈 freeze’、随机路由、每圈固定同一组专家…”。收口：在已训 3-seed 模型上做推理期对照即可区分“第二圈单点必要”还是“连续重路由必要”；这是便宜且能加强机制解释的补测。

**2-02 top-k/专家数/负载均衡敏感性**（可选项｜中｜低优先）。`loop_routing.md:82` 同一句列“不同 top-k/专家数、load-balance 权重敏感性”未测。收口：只在有审稿要求时做 2/8 experts 或 top-1 对照；不把 toy 超参当架构结论。

**2-03 因果统计不足**（可选项｜低｜低优先）。`loop_routing.md:83`：“循环级相关只有 9 个 transition；但 3 seeds 方向一致；未做因果 mediation 的正式统计检验。” 收口：现有证据只写循环级/干预级相关，不写逐样本因果；更 seeds 或 mediation 是可选加固。

**2-04 FLOPs/墙钟未实测**（限制边界｜低｜不建议）。`loop_routing.md:75`“top-2 每 token 每圈做 2 个专家 FFN（约 2× top-1）…不是 cheaper”；`:84`“未测 FLOPs/墙钟/显存；上面只是专家层解析估算”。收口：无需补测；报告只作“不省算力”的成本说明并标注解析口径。

**2-05 toy/外部效度**（限制边界｜高｜不建议）。`loop_routing.md:80` held-out OOD；`:81` top-2/4 experts/1 block d192/1500 步；`:76`“可读性/其他下游任务未测”；`:85` 不能推出路由抖动导致振荡。收口：不补；保留“机制可行(toy)”。

### #3 隐状态回灌 vs token CoT（15 条）

**3-01 Qwen 纯 latent 当前方法失败、路线未否定**（核心未决｜高｜若继续优先，否则接受阻塞）。`FINAL_VERDICT.md:82`：“当前训练方法…都未超 17/30；3-seed 30 题 17/16/13，120 题 67/120…可能需改接口（可学习门控/双流/更强 latent）、用 hybrid 目标训练 P、更大 LoRA/全参或 RL 等新训练方法”；`NEGATIVE_RESULT_RECORD.md:84` 强调不能写“不可行”。收口：若要继续，预注册一个**纯 latent**新接口/目标，3 seeds、120 题 >17/30（并追平 token 才算架构通过）；否则接受明确阻塞并保留措辞。

**3-02 一步投影暴露偏差**（核心未决｜中｜建议，与 3-01 同路线）。`qwen_latent_proj.md:65-69`：teacher h 是 on-manifold、推理 P(h) off-manifold；列 scheduled sampling/短段 BPTT、EMA/归一化/teacher hidden 混合、mean/soft embedding 初始化、多 seed。其中短段 BPTT 与 full-chain BPTT 已试且失败，但**初始化/EMA/teacher 混合/尺度约束**未试；`:70-72` 只 1 个 P 结构、LoRA 冻结、无 full-FT、无墙钟/FLOPs。收口：先做便宜的 P 初值/EMA/尺度变体（3 seeds），再决定是否上更强接口；记录负结果。

**3-03 DAgger 负结果覆盖不足**（可选项｜中｜低优先）。`qwen_latent_dagger.md:46-49`：只 2 轮、400 行/轮、单 seed、30 test、只 P、lr/混合比/正则未扫、gold 长度无 early stop；未测同时训 LoRA/更多参数、其他 P 结构/初始化、RL。收口：仅当把 DAgger 负结果作为强证据才补 3 seeds；更大 DAgger 扫描无必要。

**3-04 短段 BPTT 只扫小范围**（可选项｜高｜低优先/仅继续时）。`qwen_latent_bptt.md:39`：“只探索了很小超参范围…不能证明更长/更大规模 BPTT 必然失败”；`:43-47` 列截断视野短、teacher-prefix CE 近 0、P 流形约束、错误前缀/更强 LoRA/接口等；`:57` 列更长/全量 BPTT（chunk 12–20）、错误前缀采样、更大 LoRA/全参、重设计接口、验证集早停。收口：若继续，#3 只做**一个最强组合**（错误前缀 + CE + P+LoRA + 验证早停），3 seeds；不做无穷 lr/chunk 网格。

**3-05 full-chain BPTT 只 1 组超参**（可选项｜高｜低优先）。`qwen_latent_hybrid.md:63`：“full-chain BPTT 只试 1 组超参（lr 2e-5、60 步、chunk24、mse_w .5）；未试 P+LoRA 的 full-chain、更大 batch/更长步、错误前缀课程”；`:52-53` 15/30、CE≈0/MSE≈8e-6。收口：不扫参；若要试，P+LoRA full-chain 或错误前缀课程任选一项，固定预算/止损。

**3-06 hybrid 读出分析与外评关闭**（可选项｜中｜不建议）。`qwen_latent_hybrid.md:46` 未测 120 题/不同 P/其他 seed/用 hybrid 目标训 P/norm/温度；`:63` 未训练 P；`:102` 120 题只做了 token/proj/blend .25/.5/resid .25，全部 controls 只在 30 题，α 只 .25/.5/.75，wrong token 只 top-2/prev。后续 120 与 controls 已补（`:69-102`），归因已修正；`FINAL_VERDICT.md:101`、`SEED_AUDIT.md:41` 明确“不做新 hybrid”。收口：保留为诊断/折中，不再追 hybrid 目标或全 controls；禁止把 hybrid 当纯 latent 或省算力。

**3-07 #3c 判据与关闭状态**（可选项｜低｜已关闭）。`SEED_AUDIT.md:41`：“#3c 若做，判据是纯 latent 在更大测试集上 >17/30…不是 hybrid。本轮只补 3-seed 审计，不做新 #3c 方法；hybrid…收掉”；`FINAL_VERDICT.md:101` 3 seeds 120 题均 67/120（55.83%），未过；`ANOMALY_67_AUDIT.md:65-67` 要求引用 67 时必须说明正确集合不同、67<68、远低 token 85/120。收口：不再为 hybrid 补 120 controls；只按 3-01 的纯 latent 判据。

**3-08 Qwen 成本未实测**（限制边界｜中｜暂缓）。`qwen_latent_proj.md:60`“约省 27%+…但本轮未实测 Qwen FLOPs”；`:72`“计算/性能未做墙钟对照表…只省 lm_head；Qwen 级 FLOPs 未实测”；`qwen_latent_hybrid.md:58`“未测加速；hybrid 仍每步喂 896 维连续向量…不省算力”；`:101` 仍需 argmax token 解码；`FINAL_VERDICT.md:11` “#3 hybrid 仍需每步解码 token、不省算力”。收口：质量未追平时不单测“成本”；任何成本表必须含 lm_head 观测/EOS 与是否真的无词表生成，不能只报解析跳过值。

**3-09 Qwen #3 子实验 seed 缺**（可选项｜中｜低优先）。`SEED_AUDIT.md:15-18`：P 原 seed0，后补 3 seeds；DAgger/短段 BPTT/hybrid 原 seed0 单 checkpoint；`:45-46` 纠正“每项≥3 seeds”并说明 hybrid/controls 同 P。`FINAL_VERDICT.md:102` 已写清。收口：主结论已限定“当前训练方法下”，P 是 3 seeds；DAgger/短 BPTT/full-chain 若升为强证据再补 3 seeds，否则保持探索性。

**3-10 Qwen 模型/数据范围**（限制边界｜高｜不建议）。`latent_feedback.md:234-235` 单一 Qwen2.5-0.5B、MAWPS、一个 adapter、30 行、单 seed；`qwen_latent_proj.md:70` 30 题小样本/单数据集；`:71` 未 full-FT；`SEED_AUDIT.md:46` 25/30 等为同一 seed0 checkpoint 的确定性评估；120 题未跑全 520。收口：不扩到 GSM8K/大模型/全参；报告保持“小规模 pilot”限定。

**3-11 raw hidden 变体/无词表部署**（可选项｜中｜低优先）。`latent_feedback.md:232-237` 反馈路径未训练、只 CoT 阶段、单模型/30 行、h 只 post/pre norm 与 L2 匹配、未测方向白化/均值协方差/学习投影/残差注入；`:193`“观测时仍调用了 lm_head；真正省掉词表投影的部署需另行验证”；`ARCH_TEST_REPORT.md:191-193` 同。后续 P 已覆盖学习投影，但“真正不调用 lm_head 的部署”未验证。收口：不与 3-01 重复；仅在有部署需求时做词表-free 推理对照。

**3-12 tiny 任务范围**（可选项｜中｜低优先）。`latent_vs_cot.md:72-78` 变量追踪单任务、T=5、无长度外推/多任务/噪声，参数量匹配但非共享权重，FLOPs 近似；`latent_vs_cot_mul.md:71-76` 只 3×1、7200 组合不能排除部分记忆、无 train-in/out 基线、无 2×2/更长链。收口：加 2×2 或更长链即可，3 seeds；不把 tiny 100% 迁移 Qwen 的旧错误再犯。

**3-13 蒸馏只用 gold CoT**（可选项｜中｜可选）。`latent_vs_cot.md:74-75`：“不是 self-generated CoT，不是 RL；若 CoT 有错/不完整，蒸馏质量未测”；“final-only 失败是在这个预算/配置下…更多步数/课程/辅助损失未测”；`latent_vs_cot_mul.md:74` 同。收口：噪声/错误/自生成链蒸馏是有趣但非收口必需；若做先 1 个 3-seed 对照。

**3-14 tiny 额外一步与解析 FLOPs**（可选项｜低｜低优先）。`latent_vs_cot.md:59-60`：训练成本转移、Qwen 解析估计非实测；“latent 当前多走一个反馈步；若让 prompt 的最后隐状态直接读出 v1…未实现，留作优化”；`latent_vs_cot_mul.md:38,66` 串行训练 6.7–7.8×，tiny FLOPs +7.0%。收口：可做小优化并实测，但仅改 tiny 效率叙事，不证明 Qwen 端到端便宜。

**3-15 缺 BPTT 权重/清单不一致**（可选项｜低｜建议顺手修）。`qwen_latent_bptt.md:64-65` 列 `qwen_latent_bptt_smoke*.pt`、`qwen_latent_bptt_lora.pt`；`qwen_latent_hybrid.md:107` 列 `qwen_latent_fullbptt.pt`；实际 `.pt` 只有 15 个，无任何 `*bptt*.pt`。收口：在文件地图注明“负结果权重未保存/仅 JSON+log”；不要为补文件重跑全部负实验，除非需要从该点续训。

### #4 分叉出口（6 条）

**4-01 异步/并行墙钟 + #4d 在途**（核心未决｜中｜在途，最高优先收口）。`fork_exits.md:77` “若要多分支一次前向并行，需进一步做分支 batching/共享计算的工程优化”；`:79` “未测异步/并行 wall-clock”；`fork_exits_act.md:37,69` “未实测 wall-clock”“未测异步/并行推理”。`fork_async.py:1-30` 预注册：重训 LoRA r16/full、R=6/8、3 seeds；benchmark full_serial/lora_serial/lora_stream/lora_batched；B∈{1,32,128,512}，3 seeds；测端到端墙钟、TFO/TTA、logits diff；判定“总延迟≤0.90× serial 且 max diff<1e-3”或“TFO≤0.70× serial”；scope 仅单 GPU。审计截点仅有 `fork_async_train.log`（训练中）与训练中间文件，无 bench JSON/报告。收口：**不要重复启动**；等 #4d 完成后核 3 seeds/正确性/预注册阈值，写入 `fork_exits*.md`、`FINAL_VERDICT`、`NEGATIVE_RESULT_RECORD`；即使负也要记录，这是 #4 “异步”唯一直接证据。

**4-02 行动保守只做 post-hoc 阈值**（核心未决｜中｜建议）。`fork_exits_act.md:57`：“不是训练出更保守的 action loss，也没测非对称行动代价（错行动 −5 vs 正确 +1）；这是下一轮 #4c 的事”；`:68` “未训练非对称 action loss / abstain 类别；门控是 post-hoc 阈值；val→test 有校准偏差；未测 ECE/温度缩放；未测多动作代价下的 expected utility”；`fork_exits.md:66` 同样指出需 abstain/非对称代价。收口：至少补温度校准/ECE 与把阈值门控写成风险–覆盖曲线；若要架构强度，则训一个带 abstain/非对称 loss 的版本，3 seeds；否则把“行动更保守”限定为操作化 proxy。

**4-03 full 基线复测**（可选项｜中｜建议中）。`fork_exits_act.md:36`：“full 本轮偏低…可能 act=think 更难/任务冲突或 seed 方差；因此‘LoRA 略超 full’应谨慎”；`:67` “full 本轮偏低需复测（更长步/多 seeds/不同 act 权重）”；`:34` LoRA R6 .996 vs full .985、R8 .992 vs .987。收口：同预算 3-seed 重训 full R6/R8，若 full 回到 .995，则改为“同档”；不改变“LoRA 省参数、约 60% full”的正结果。

**4-04 适配器消融范围**（可选项｜中｜低优先）。`fork_exits_act.md:67,69-70`：只 R6/R8、1000 步、LoRA rank16；未测 R4/R5/R7、per-branch LayerNorm、每层路由、LoRA rank8/32、adapter+LoRA、异步/并行（异步在 #4d）；`fork_exits.md:83` 曾列 rank/位置消融等 #4c。收口：只在需要更省参数/更强适配时做 rank/位置消融；主判据已由 LoRA r16 质量满足。

**4-05 rank/shared seed 不足**（可选项｜中｜低优先）。`fork_exits.md:50,83`：rank128 仅 2 seeds、R8 .930/.998 方差大；建议 rank128×3 seeds；`SEED_AUDIT.md:21-22` rank64/128 2 seeds、shared 1 seed。收口：LoRA r16 已替代 bottleneck 成为达标路径，rank128 第 3 seed 对主结论非必需；若保留“rank128 部分接近 full”表述则补一个 seed 即可。

**4-06 任务/硬件边界**（限制边界｜高｜不建议）。`fork_exits_act.md:67`：合成 8 项查表、act 是 4-hop 粗分类非真实动作/非对称代价、speak/think/act 高度相关、3 seeds、只 R6/R8、1000 步；`:69` 未测真实模型/长序列；`fork_exits.md:79` 未测与 #5/#3 组合；`fork_async.py:29-30` 单 GPU 并发，不是分布式/多设备服务。收口：不硬扩；报告保留“toy、单卡并发、动作分类 proxy”限定。

### #5 早退出（7 条）

**5-01 专用 kernel/CUDA graph 未写、止损**（只属于更大规模不可行项｜高｜不建议）。`early_exit_d.md:21` “要兑现需专用 fused/sparse kernel（Triton/CUDA，逐 token 退出且无 Python 层调度），本实验未实现，按止损线停止投入”；`:75` 同；`:86` “后续若要重启，唯一合理路径是从头写 fused/sparse Triton/CUDA kernel + CUDA graph（或换到 sequence-level/batch-level 早退…）”；`NEGATIVE_RESULT_RECORD.md:36` 未写 Triton/CUDA、未做 CUDA graph；`:166` 列可能方向但未实测。收口：本轮不做；若重启先立新机制/预算，不从旧阈值扫描开始。

**5-02 真实 LLM/自回归生成边界**（只属于更大规模不可行项｜高｜不建议）。`early_exit_d.md:22,91`：任务太简单/full 1.000/evaluated 1.00–1.46 层，不能外推真实 LLM；teacher-forced 全位置前向，不是自回归 KV-cache 生成；无真实 LM/更长久生成；`FINAL_VERDICT.md:99` 同。收口：仅披露；不在 7.94M toy 上再加阈值/种子假装能外推；真实 LLM 需大项目。

**5-03 阈值校准/ECE 未做**（可选项｜低｜低优先，不重开）。`early_exit_d.md:81`：“仅合成 pattern 任务；阈值未做 val 校准”；`:37` thr .7/.9 只有质量更高/相同，主延迟用 .5；`early_exit.md:69` 未做校准/ECE/逐层阈值/连续两层一致。收口：如要引用“质量在 0.5pp 内”的部署含义，可在现有 `exit_scaled_s{0,1,2}.pt` 上做 val 校准/ECE，不必重训；但不应借此重启已止损线。

**5-04 KV/逐层门控未探索**（可选项｜中｜不建议）。`early_exit.md:69-70`：未做阈值校准/逐层阈值/连续两层一致/多 token 同时退出影响；`proj` 未与可学习 cross-layer KV 投影比较，未测 GQA/MQA；`early_exit_d.md:91` 未写自定义 kernel。收口：止损后不做；属重启项目，不是本轮欠账。

**5-05 旧补强 seed/compile 口径**（可选项｜低｜不建议补）。`SEED_AUDIT.md:24-25,48` #5b/#5c 只有 2 seeds、seed0 欠拟合、旧墙钟 2 seeds；`early_exit_d.md:91` compile 只测 B64/B128 前向（未 compile 整个 generation/训练）、B1/16 仅 128 seqs、full_fast 不算中间 exit heads；`early_exit_d.md:100` #5d 3 seeds。收口：披露旧补强 2 seeds，以 #5d 3 seeds 为最终线；无需回填 #5b/c。

**5-06 其他退出粒度/组合未试**（可选项｜中｜不建议）。`early_exit_d.md:86` 提 sequence-level/batch-level 早退（每序列含 easy+hard，序列级收益有限）；`early_exit.md:71` 未测生成/束搜索/长序列、未与 #4/#3 组合。收口：属新机制/新组合，须过 X-01；当前不做。

**5-07 计量口径边界**（限制边界｜低｜只披露）。`early_exit_active.md:74` FLOPs 只计 matmul，不含 softmax/LayerNorm/索引；`early_exit_d.md:91` full_fast 不算中间 exit heads，B1/16 样本小；`NEGATIVE_RESULT_RECORD.md:38` 说明三问口径。收口：所有成本表同时写清 FLOPs 计数器口径、墙钟包含项与 full 基线是否含 exit heads；不能把 FLOPs 比例当加速。

### #6 压缩比 / JEPA（6 条）

**6-01 端到端 FLOPs/墙钟缺**（核心未决｜中｜建议）。`compression.md:48`：“理论 backbone 计算显著下降…但本实验没有实测 FLOPs/wall-clock；perceiver 的交叉注意成本也需计入”；`:53-55` 未测真实/长序列/生成；`jepa_compress.md:73` “未实测 wall-clock/FLOPs…JEPA 预训练本身增加训练算力…目前不是省算力的净收益”；`FINAL_VERDICT.md:11` “#6 压缩前端只测了主干 token 减少，前端成本/端到端 FLOPs 未测”；`NEGATIVE_RESULT_RECORD.md:93` 同。收口：用现有脚本增加 FlopCounterMode/CUDA event：完整前向 c1（none）、c2/c3/c6 learned、perceiver；同时报前端参数/FLOPs 与端到端；JEPA 另报预训练摊销与总 FLOPs。这是“压缩”能否叫省成本的关键。

**6-02 自适应压缩/生成下游**（可选项｜高｜可选）。`compression.md:55`：“未做变长/逐 token 自适应压缩（与 #5 早退结合）；未测压缩对下游生成（CoT）而非分类的影响。” 收口：新任务/新机制，ROI未知；若做先小 pilot，不把 2-hop 分类结果外推生成。

**6-03 更强压缩器/预测辅助**（可选项｜中｜低优先）。`compression.md:54`：perceiver c6 崩可能欠训练/初始化/单层 cross-attn；learned c9 崩说明容量/2 tokens 不够；“需要测试更强压缩器（多层、residual、vector-quantized）与预测辅助损失”；`jepa_compress.md:78-82` 未做更多层/多头交叉注意/query 初始化/温度/ema 衰减/预训练步数扫描；#6c 可选。收口：可选；先用现有 2-hop，不扩真实多模态。

**6-04 真 JEPA 目标仍属简化代理**（可选项｜中｜可选/若继续 JEPA 首补）。`FINAL_VERDICT.md:84`：“#6 真 JEPA：未做 teacher/EMA 表示预测、复杂多块 mask、真实多模态前端；当前只是简化代理”；`jepa_compress.md:5` 不是完整 I-JEPA/teacher network；`:78-80` 未用真实 teacher/I-JEPA 多块 mask；random target 弱/不公平；EMA 只 1 种 predictor/EMA .99/1500 步；`NEGATIVE_RESULT_RECORD.md:151` 不能否定 JEPA。收口：若要为 JEPA 辩护，先在 toy 做 teacher-student latent prediction + 多块 mask + 等 FLOPs 3 seeds；真实多模态不在此列。不得据现有负结果说 JEPA 无效，也不得说已支持 JEPA。

**6-05 真实多模态/语言前端边界**（只属于更大规模不可行项｜高｜不建议）。`FINAL_VERDICT.md:84` 真实多模态前端未做；`jepa_compress.md:78` 未在真实语言/图像前端测；`compression.md:53` 未测真实语言/图像/长序列。收口：范围外，除非另立多模态项目；当前只称“合成 2-hop 压缩 proxy”。

**6-06 perceiver 长训/等算力对齐**（可选项｜中｜低优先）。`jepa_compress.md:53` sup_long 3 seeds .638/.996/.949，seed0 仍低/高方差；`:80` “sup_long 只 3600 步；c6 的 seed0（.638）仍未收敛，需更长/更多 seeds；计算预算比较需按总 steps/FLOPs 严格对齐（本实验 pre+sup=3300 vs sup_long 3600）”。收口：若保留 perceiver 曲线结论，补 5 seeds 或更长训练并等总计算；learned 6× .9993 已更优，故低优先。

### #7 小规模 RL（9 条）

**7-01 训练池/步数太小**（核心未决｜中｜建议）。`qwen_rl_b.md:13` 训练池 5–8 prompts、3–15 步饱和；`:19` “训练池仅 5–8 题、reward 很快饱和、绝对增益仍小…不能过度外推”；`:70` 池小/20 步/无 KL 等限制；`:73` 首条 #7c 即扩大 mixed 池（mine_n 300–520 或分层采样得 30–60）。收口：固定配方只改 mining 规模，3 seeds，预注册 120（并最好全 520）；若增益消失/饱和仍早，如实记负；收益可能增，值得试。

**7-02 全 520/pass@k/统计校正缺**（核心未决｜低｜强烈建议）。`qwen_rl_b.md:58` “3 seeds 都显著（未做多重比较校正；作为 pilot 证据）”；`:60` base 120 子集 70.83% 低于全 520 80.77%，只有配对 Δ 可比；`:71` “30 题太小；120 子集仍是 520 的一部分，未跑全 520 greedy / 未在 120 上做 pass@k；多种子 p 值未校正”；`:73` 列全 520+pass@k。收口：**无需重训**：加载 `qwen_rl_g*.pt` 与共享 SFT base，用现有自定义 cached loop 评全 520 greedy；用现有抽样协议评 120 pass@k；McNemar p 做 Holm 校正并报 CI。成本低、直接强化 #7 唯一扎实正结果。

**7-03 无 KL/PPO clip、无漂移防护**（可选项｜中｜建议）。`qwen_rl_b.md:28` 明写无 KL 参考/无 PPO clip/无 value model；`:65,70` 无 KL 可能漂移（本实验未见退化）；`:73` 加 KL-to-SFT/PPO clip。`qwen_rl.md:67-70` 首轮也列相同方向。收口：在 #7b 配方上做一个单变量（KL-to-SFT 或 PPO clip）3-seed 对照，固定池/评测；若增益不降且减少 off-policy 漂移，即更可信；不要一次加一堆。

**7-04 过程忠实度/可读性未评估**（可选项｜中｜建议）。`qwen_rl_b.md:66`：“没证明过程 CoT 更忠实/更可读（未做过程评估）”；`:73` 列过程 CoT 忠实度评估；`FINAL_VERDICT.md:33,92` #7 未测过程忠实度；`NEGATIVE_RESULT_RECORD.md:105` 同。收口：先人工/规则 rubric 评估一小批（30–120）分步算术与最终答案一致性、读得懂/长度；再按题型（除法/多步）拆错。不要仅凭最终答案提升宣称“推理更好”。

**7-05 对抗性 hacking 未测**（可选项｜低｜建议低优先）。`qwen_rl_b.md:72`：“仅 exact match + 格式检查；没有对抗性提示/攻击测试；但无格式奖励减少了可被刷的表面”；`qwen_rl.md:56` 小样本不能证明抗攻击，稀疏 reward 也意味着没有足够信号 hack。收口：构造对抗 prompt/格式/长输出/重复/答案抽取边界测试，在 3 个 adapter 上跑；与 7-04 合并成一个小评估包；不重训。

**7-06 跨数据集迁移与多 base**（可选项｜中｜建议候补）。`qwen_rl_b.md:70` 仅单 base/单数据集 MAWPS；`:73` 列 SVAMP/multiarith 迁移；`qwen_rl.md:67-73` 也提多数据集/更大 test。当前目录 `E:\file\ai\survive\data\real\` 已有 `svamp.json`、`multiarith.json`，可先零样本/少样本评测现有 adapter；若无迁移信号再决定是否重训。多 SFT seed/base 方差需重训多份 SFT（成本高），可仅披露。

**7-07 中间奖励/更弱 SFT 以留 headroom**（可选项｜中–高｜可选）。`qwen_rl.md:68-73`：更大 hard pool、KL/PPO、多 seed、更长训练；验证过的中间奖励需谨慎防 hacking；可先做 RL from direct answer/weaker SFT 留 headroom，MAWPS SFT 25/30 近天花板；更大 test（≥200）/多数据集。收口：属新研究方向，不是 #7b 收口必须；若要做先选更弱 SFT 或 answer-only baseline，固定配方看是否有更大提升。

**7-08 seed2 零样本 0/8 错题待查**（可选项｜低｜建议顺手补）。`qwen_rl_b.md:45`：“RL seed0 降到 2 道（4,11；修好 1）；seed1 降到 1 道（11）；seed2 待查（预计 2 道）”。收口：读 `qwen_rl_eval_g_s2.json` 逐题统计 0/8 题号，补进 `qwen_rl_b.md` 表；零 GPU、几分钟。属于文档完整性，非核心。

**7-09 首轮 RL 单 seed 已被替代**（可选项｜低｜不建议）。`SEED_AUDIT.md:30,47` 首轮 RL seed0（run1/run2 各 1）；`:45` 明说 #7b 3 seeds 真实；`FINAL_VERDICT.md:102` 记首轮 1 seed。收口：不回填首轮；只保留“首轮探索性”，主证据用 #7b。多 SFT base 的方差作为限制披露即可。

### #8 Loop vs Depth 等 FLOPs（5 条）

**8-01 非饱和任务/更大难点未补**（核心未决｜中–高｜若继续则首补）。`loop_vs_depth.md:13`：D6 三者全 1.000，必须“非饱和、且 deep 与 loop 有准确率差距”的任务重测；`:39-43` variable-depth K（.34–.40，chance .125）与 p=12/D8（~chance/loss 2.3）未学会，“记录为待重做”；`:69` 需要更大任务+compile/专用 kernel；`:99` 下一步 p=16/D=8 或更难组合，先确认 600–1000 步都 <100%；`FINAL_VERDICT.md:47,85` 变量深度与 p=12 未收敛、不作结论。收口：先 pilot 找非饱和任务；成功才值得 3-seed 等 FLOPs 对照；若找不到，就保留 toy 边界，不遐想真实规模。

**8-02 compile/专用 kernel 与真实 Qwen loop**（可选项｜中–高｜compile 可选，Qwen 不建议）。`loop_vs_depth.md:98-99`：无 torch.compile/融合；“真实 Qwen loop 对照需单独训练（当前没有新训练资产，不用旧 R1–R46 checkpoint 混淆）”；`FINAL_VERDICT.md:85` 未 `torch.compile`/融合、未训 Qwen 级 loop。收口：toy compile/推理优化可选，需与相同 full 对照并报真实计时；真实 Qwen loop 是另立项目，不能在当前报告声称已验证。旧 R1–R46 checkpoint 不可混用。

**8-03 推理峰值显存未测**（可选项｜低｜建议）。`loop_vs_depth.md:98`：“训练峰值显存已测（无推理显存）”；`:68` D6 训练峰值不省；`:84-94` D8 仅 −8~−10% 训练；`FINAL_VERDICT.md:85` 未测推理峰值显存。收口：用现有（或重训的）3-seed D6/D8 权重在 B1/32/128 测 `torch.cuda.max_memory_allocated`/`max_memory_reserved`；明确“只省静态参数、显存收益小且依赖深度”是否也适用于推理。无重训，成本低。

**8-04 真实规模/硬件边界**（限制边界｜高｜不建议）。`loop_vs_depth.md:98-99`：p=8、D6/D8、d128/B128、RTX 5080、无真实 Qwen/语言任务；`NEGATIVE_RESULT_RECORD.md:148` 不主张真实规模 loop 无用，只证明 toy 等 FLOPs 无优势、慢 9–13%、只省参数。收口：不硬扩；不得把 toy 当作真实规模定论。

**8-05 计时口径修正**（限制边界｜低｜只披露）。`loop_vs_depth.md:92`：D8 首次顺序计时 loop_mid .078/loop_all .116 受 GPU 顺序/热状态影响，改 interleaved 后 .04245/.04703/.04745；D6 interleaved .03209/.03492/.03626；`:98` 训练步计时受 GPU 状态影响大，以完整训练耗时为准；`FINAL_VERDICT.md:46` 同。收口：不补实验；所有文档统一引用 interleaved 和完整训练耗时，删除/弃用旧顺序计时数。

### 跨项收口（4 条）

**X-01 新省算力机制前置门禁**（核心未决｜低｜强烈建议先做）。`NEGATIVE_RESULT_RECORD.md:13-16`：“本次所有受控实验里，没有哪条路线实测做到更便宜（同质量下更低端到端实际耗时）”；`:157-166` 继续前先回答“新的省算力机制是什么”，并列 6 条门槛：端到端实际耗时<full、非饱和任务、质量退化≤0.5pp、同 FLOPs/同硬件/3 seeds/报参数显存时间、若依赖 kernel 给源码/前后测量/止损线；`:185` “不再追加实验，除非先明确并验证新的省算力机制”；`FINAL_VERDICT.md:11` 同。收口：在跑任何新 GPU 实验前写 1 页“机制/基线/预注册指标/止损线”，过不了就不立项；本清单的 Top 10 中大多数是证据加固，不等于新机制成立。

**X-02 报告/目录/在途资产对账**（可选项｜低｜建议，零 GPU）。`NEGATIVE_RESULT_RECORD.md:172-174` 写 36 脚本、136 JSON；目录实测 38 `.py`、137 `.json`；`:181` 入库 299 文件/0 `.pt` 与当前 15 `.pt` 的“不入库、本地保留”关系需说明；BPTT 权重缺失（见 3-15）；审计时 `fork_async.py` + 训练日志/中间 checkpoint 已出现但所有既有报告未提。收口：统一文件地图、资产清单和“未保存/在途”标注；#4d 结束后补报告/总表；不要把在途当已完成。

**X-03 子实验 seed 总账**（可选项｜中｜低优先）。`SEED_AUDIT.md:45-48`：不能再说“每项都≥3 seeds”；主实验多数 3 seeds，但 Qwen #3 的 DAgger/BPTT/hybrid 为 seed0；#5b/c 2 seeds；#4 rank64/128 2、shared 1；#7 首轮 1；`:34` #8 variable-depth/p12 1 seed（未收敛）；`FINAL_VERDICT.md:102` 同。收口：不全面回填；在每份报告醒目处保留 seed 数/探索性标注；仅当某个子实验升格成主证据时补 3 seeds。 

**X-04 范围边界/不得外推**（只属于更大规模不可行项｜高｜不应硬做）。`FINAL_VERDICT.md:4` 不做 AGI 宣称、不改 `agi`、未继续旧 R1–R46 modular 线；`:93` 真正架构判断需真实规模、实际耗时/显存、独立复现；`NEGATIVE_RESULT_RECORD.md:146-153` 明确不主张 loop 在真实规模无用、不主张早退出不可行、不主张纯隐反馈不可行、不主张 JEPA 无效、不主张 RL 是新架构；`VALIDATION_PLAN.md:4,19` 范围与证据规则。收口：这些是**范围声明**而非欠账；不要为了“全做完”立 AGI/真实多模态/Qwen 全参预训练/真实 LLM 专用 kernel 项目。若未来有资源，另立项并重新预注册。

---

## 3. 真正应该补的实验：Top 10（含前置门禁与止损）

> 排序原则：① 已有在途任务不重复；② 先做**零/低成本、能直接改变结论可信度**的补测；③ 再考虑若继续研究的高风险方向；④ 所有“更便宜/更强/新架构”结论必须过 X-01 门禁。若本轮只收口、不再研究，实际只需做 T1、T2、T9 的对抗/过程小评估可选、T10 条件项和零 GPU 对账（见 §5 建议顺序）；其余是“若继续”。

| 排名 | 建议实验（条目） | 为什么值得 | 最小验收 / 止损 | 成本 | 现在做？ |
|---|---|---|---|---|---|
| T1 | **收口 #4d 异步/并行实测（4-01）**，不重复在途训练；结果写入 #4/总报告 | #4 唯一完全没测的架构维度（异步/并行）；预注册充分，可能给出正/负清晰答案；在途已投入 | 完成 3 seeds R6/8 × B1/32/128/512，serial/full/lora-stream/batched；logits diff<1e-3；按 `fork_async.py:23-30` 的 ≤0.90× 总延迟 / ≤0.70× TFO 判定；负也记录，不改阈值 | 中 | **在途，等结果**；不要重复启动 |
| T2 | **RL 全 520 greedy + 120 pass@k + Holm/CI（7-02）** | 现有 3 adapter + base，无需重训；直接回答“是否只是 120 子集/抽样偶然”；成本最低、ROI最高 | 同一自定义 cached loop；base 与 3 seeds 全 520 greedy；120 上 pass@k；报逐 seed Δ、McNemar 校正 p 与 CI；若增益不显著，收窄 #7 结论 | 低（只 eval） | **立刻做** |
| T3 | **RL 更大 mixed 池 30–60 prompts（7-01）**；可先单独试，KL/clip 另做（7-03） | 5–8 prompts、3–15 步饱和是最明显限制；更大池可检验增益能否放大/是否持续；不改变 RL 是标准 LoRA GRPO 的定性 | mine_n 300–520 或分层 30–60；同配方 3 seeds；先固定评测集；若池更大后增益消失/饱和更早，记负结果 | 中 | 建议；先 T2 后做 |
| T4 | **压缩端到端 FLOPs/墙钟（6-01）** | 唯一“压缩前端正结果”未量成本；前端参数 +12–18%、perceiver 交叉注意、JEPA 预训练都未计入；便宜可闭“更便宜”疑问 | c1/c2/c3/c6 learned/perceiver 完整前向，FlopCounterMode + CUDA event；含前端；JEPA 报 1500 步摊销/总 FLOPs；同硬件、同批大小 | 中 | 建议 |
| T5 | **行动保守补强（4-02）+ full 3-seed 复测（4-03）** | #4 的第二个判据（行动更保守）目前只是 post-hoc 阈值、无 ECE/非对称损失；full 本轮偏低使“LoRA 略超”存疑；两者都可用现有 #4 配置中等成本补 | 温度校准/ECE/risk–coverage；训一个 abstain/非对称 loss 变体 3 seeds；full/LoRA R6 act=think 同预算复测；验收=质量同档、风险–覆盖/期望效用可复现 | 中 | 建议；若要保留架构结论则必做（至少校准+复测） |
| T6 | **Qwen 纯 latent 新接口/训练法（3-01 + 3-02）** | 7 项中唯一大阻塞；现有 DAgger/短 BPTT/full-chain/hybrid 均未过；需新接口或新目标而非继续调参；研究价值最高但成本高 | 预注册**纯 latent**（不用 token anchor）新方法：可学习门控/双流、更强 P、P 初值/EMA/尺度或更大 LoRA/RL；30+120 题、3 seeds；判据 >17/30（并追平 token 才能称架构成功）；失败则接受阻塞 | 高 | 若继续研究；否则接受阻塞，不硬做 |
| T7 | **#8 推理峰值显存 + toy compile（8-03 + 8-02 的 toy 部分）** | 现有报告只有训练峰值显存；推理显存/编译是“loop 只省参数”论断的直接空白；无需新任务，便宜 | 3-seed 现有/重训 D6/D8，B1/32/128 测推理 peak/reserved；toy compile 与 eager interleaved 同批测；报实际 wall-clock 与显存；不得引用旧顺序计时 | 低–中 | 建议（先显存，compile 可选） |
| T8 | **#8 更大/更难非饱和任务（8-01）** | D6/D8 最终都 1.000，非饱和区只到 800 步；是否“loop 只省参数”在真正有 headroom 的任务上仍可争；先用 p=16/D8 或组合推理 pilot | 先 pilot 确认 600–1000 步 deep 与 loop 均 <100%；再 3 seeds/等 FLOPs/同硬件/真实计时/训练+推理显存；若仍饱和或 loop 更慢，保留 toy 边界 | 中–高 | 若继续 loop 研究；否则接受现有 toy 结论 |
| T9 | **RL 过程忠实度/可读性 + 对抗 hacking 探针（7-04 + 7-05）** | #7 只证明最终答案 +5–8pp；未证明 CoT 更忠实/无 hack；审稿必问；不需重训 | 30/120 子集分步正确性/可读性/长度评估；按题型拆错；对抗 prompt/格式/长重复/抽取绕过；预注册判定；若发现 hack/过程不忠实，收窄“RL 改善推理”表述 | 中（7-05 低） | 建议；至少做 hack 探针 |
| T10 | **原 loop 模型上的周期性/最优轮数回查（1-01，条件项）** | toy 未复现用户原始“2–3 轮最好”；不在原模型上查，就无法正面回答 #1 的原始问题；但可能无权重/不属当前 toy 范围 | 若原权重/原配置可用：K=1..10 质量/状态 lag、原训练圈数附近峰、learned step-emb/per-loop gate 对照；不改动旧线，只读评估；验收=能说明是收敛/训练分布还是任务周期 | 中–高 | **仅当原模型权重/配置可得**；否则保留“未复核”边界，不硬做 |

**候补（未入 Top 10，但不是遗漏）**：  
- **7-06 跨数据集零样本迁移**：`data/real` 已有 SVAMP/multiarith，先用现有 adapter 做零样本 eval，便宜；若显著差，则说明 #7b 只适用于 MAWPS，应写入限制。  
- **6-04 更真 JEPA 目标**：若继续/JEPA 评审要求，先在 2-hop 做 teacher-student + 多块 mask + 等 FLOPs；这是有意义的“小真 JEPA”，不是真实多模态。  
- **3-04 错误前缀 + P+LoRA 的单次强组合**：若继续 #3 且不做 3-01 新接口，可作为最后一项调参修正；不建议铺网格。  
- **7-03 KL-to-SFT/PPO clip**：若担心 RL 漂移，可先于 T3；但当前无退化迹象，列为候补。  
- **6-03/8-02/4-04** 等消融：有余力再做，不改主结论。

**不建议硬做的“未做”（范围边界/已关闭）**：  
1. AGI、真实多模态前端、真实 LLM/真实 Qwen 规模 loop 或早退、Qwen 全参预训练、独立外部复现：当前无资产/算力，且报告明确不外推（`FINAL_VERDICT.md:4,11,93,99`；`NEGATIVE_RESULT_RECORD.md:146-153`）。  
2. #5 自定义 fused/sparse Triton/CUDA kernel + CUDA graph：止损线已触发，重启须从零写 kernel；不是“补个 seed/调阈值”可解决（`early_exit_d.md:21,75,86`；`NEGATIVE_RESULT_RECORD.md:36`）。  
3. 新 hybrid 目标训练 P / 更多 hybrid controls：`FINAL_VERDICT.md:101`、`SEED_AUDIT.md:41` 已收掉；不再做新 hybrid，纯 latent 才按 #3c 判据。  
4. 继续铺 DAgger/短 BPTT/全链 BPTT 超参网格：已有负结果与“只 1 组/小范围”限制，应作为探索性边界；除非先立新接口/新目标，不做大扫参。  
5. 重做 p=13/p=11 仿射 #1b、继续旧 R1–R46 modular 线、混用旧 checkpoint：已作废/范围外（`loop_length_gen.md:4,32-47`；`loop_vs_depth.md:99`；`FINAL_VERDICT.md:4`）。  
6. 把所有单 seed/2-seed 子实验一律补到 3 seeds：`SEED_AUDIT.md:45-48` 已准确披露；只在某子实验升为主证据时补，避免为“形式 3 seeds”烧 GPU。  
7. 在现有 7.94M toy 上继续调早退阈值/更多 seeds/更大 kernel-free 变体，或把 toy 结果包装成“真实 LLM 早退出可行/不可行”：止损线 + 外推限制优先；不要用更多 toy 数字制造确定感。  
8. 用 30 题 23/24/25 的差异或 67/67/67 的总数声称“稳定/主要信息载体”：`ANOMALY_67_AUDIT.md:65-67` 已审计为总数巧合；保持正确集合不同、67<68、token 85/120 的限定。  
9. 把 RL/压缩/路由等 toy 或标准 LoRA GRPO 结果说成“新架构证据”或“更便宜推理”：`NEGATIVE_RESULT_RECORD.md:146-153`；报告只能写“标准 LoRA GRPO 正结果/机制可行(toy)”。  
10. 为了证明“JEPA 不行/纯 latent 不行/早退出不行”而继续加对抗性实验：这些均为负结果边界，不是“路线不可行”证明（`FINAL_VERDICT.md:82-86,99`；`NEGATIVE_RESULT_RECORD.md:149-152`）。

---

## 4. 现有资产盘点：哪些可复用，哪些只需补测/补 seed/新实验

### 4.1 Checkpoints（审计初始快照 15 个；不含在途 #4d 新增文件）

| 资产 | 大小 | 对应实验/用途 | 可复用性 |
|---|---:|---|---|
| `exit_active_s0.pt`、`exit_active_s1.pt` | 1.77 MB ×2 | #5b/#5c 旧 0.45M 模型（2 seeds） | 可复核旧 B1/batched 计时、旧阈值；主结论用 #5d |
| `exit_scaled_s0/1/2.pt` | 30.34 MB ×3 | #5d 7.94M/T64，3 seeds | 可补 val 阈值/ECE/推理显存；不需重训；早退线已止损 |
| `qwen_latent_proj.pt` | 3.52 MB | #3 最初一步 P（与 s0 训练同配方但文件哈希不同：`CC26…` vs s0 `CF9E…`；早期 hybrid/proj 120 用前者） | 可复核 30 题、hybrid 30/120；**不要与 s0 混为同一权重** |
| `qwen_latent_proj_s0/1/2.pt` | 3.52 MB ×3 | 纯 P 3-seed 补测（SHA `CF9E…/F65A…/B8E7…`，已审计不同） | 可复核 30/120、补 hybrid/controls（但 hybrid 已关闭）；不必重训 |
| `qwen_latent_dagger.pt` | 3.52 MB | DAgger round1 P（val cos .99595） | 可复核/继续 DAgger；单 seed 限制仍在 |
| `qwen_rl_g.pt`、`qwen_rl_g_s1.pt`、`qwen_rl_g_s2.pt` | 67.23 MB ×3 | #7b 三个 RL adapter（3 次真实训练） | **可直接评全 520 greedy、120 pass@k、SVAMP/multiarith、对抗探针**；无需重训 |
| `qwen_rl.pt`、`qwen_rl_s2.pt` | 67.23 MB ×2 | #7 首轮 run1/run2（单 seed 探索，未超 SFT） | 历史对照；无需再评为主证据 |

**资产缺口/注意**：  
- 在途 #4d 已于 22:07 落盘 `fork_async_ckpt_{lora,full}_R{6,8}_s{0,1,2}.pt` 共 12 个（另 `fork_async_train.json`）；bench 尚未出，完成后才算可复用；原 #4 没有可复用 `.pt`。  
- **未发现任何 `*bptt*.pt`**，包括报告列出的 `qwen_latent_bptt_smoke*.pt`、`qwen_latent_bptt_lora.pt`、`qwen_latent_fullbptt.pt`；对应的 JSON/log 在，可复核指标，但无法从权重续跑这些负结果。  
- 无 `loop_*`、`fork_exits`（原始）、`compression`、`jepa_*`、`loop_vs_depth*` 的 `.pt`；这些 toy 需要从脚本重训（多数几十秒–数分钟/seed，成本低–中），或改写脚本只补推理评测。  
- 外部只读资产可用：`E:\file\ai\survive\ckpt_QM8_MAWPS_full_s0\adapter.pt`（67.23 MB，共享 SFT LoRA base）、`models/Qwen2.5-0.5B-Instruct`、`data/real/{calc_mawps,svamp,multiarith}.json`。它们不属于 `arch_test` 的 15 个 `.pt`，是 Qwen 端所有补测/RL 复现的前提；不要改动/覆盖。

### 4.2 可复用脚本与实验入口

| 父项 | 可复用脚本/入口 | 复用方式 |
|---|---|---|
| #1 | `loop_periodicity.py`、`analyze_loop.py`、`detector_sanity.py`、`loop_chase.py` | 复核状态几何/周期；重训 fixed-K 3/9、learned step-emb、halt；原模型回查需另找权重 |
| #2 | `loop_routing.py` | 重训/评估 natural vs forced；在已训权重上加只冻第 2 圈/随机路由推理对照 |
| #3 | `latent_vs_cot.py`、`latent_vs_cot_mul.py`、`latent_feedback.py`、`qwen_latent_proj.py`、`qwen_latent_dagger.py`、`qwen_latent_bptt.py`、`qwen_latent_hybrid.py`、`qwen_latent_proj_seeds.py`、`qwen_latent_proj_eval120.py` | P/DAgger 权重可直接 eval；hybrid/120 可复现；新纯 latent 方法建议新建脚本，不要改坏旧入口；BPTT 权重缺，只能重训负结果 |
| #4 | `fork_exits.py`、`fork_exits_act.py` 的配置/评估函数；`fork_async.py`（在途） | 原 #4 需重训；#4d 可直接续跑/等结果；full 复测、行动 loss 可复用训练代码 |
| #5 | `early_exit.py`、`early_exit_active.py`、`early_exit_batched.py`、`early_exit_scaled_train.py`、`early_exit_d.py`、`early_exit_d_compile.py` | 现有 5 个 checkpoint 可做校准/显存；新 kernel 需新脚本 |
| #6 | `compression.py`、`jepa_compress.py`、`jepa_ema.py` | 重训 toy 便宜；加 FLOPs/time benchmark 需改/新脚本 |
| #7 | `qwen_rl.py`、`qwen_rl_eval.py`、`diag_rl.py`；外部 base/adapter 与数据 | 全 520/120 pass@k/跨数据集/对抗只 eval；更大池/KL 用 `qwen_rl.py` 新 tag 重训 |
| #8 | `loop_vs_depth.py`、`loop_vs_depth_hard.py`、`loop_vs_depth_k.py`、`lvd_bench.py`、`lvd_bench2.py` | 重训 toy 便宜；推理显存/compile 加 benchmark 即可；真实 Qwen loop 需新资产 |
| 审计/复核 | `audit_p_seeds_anomaly.py`、`qwen_latent_proj_eval120.py`、`qwen_rl_eval.py`、`summarize_latent_table.py` 等 | 纯 CPU/轻量加载 JSON 可查 67 审计、RL 结果、seed2 待查；不占 GPU 训练 |

### 4.3 哪些缺口只需“补测”/“补 seed”/“必须新实验”

- **只需补测/评估（不改训练，优先）**：7-02 全 520 + 120 pass@k；7-08 seed2 0/8 错题清单；7-05 对抗 hacking；7-06 现有 adapter 的 SVAMP/multiarith 零样本；8-03 推理峰值显存；8-02 toy compile/benchmark；5-03 现有 scaled 权重阈值校准/ECE；3-08 待质量达标后的成本测量；3-15 文件清单核对；X-02 对账。  
- **只需补 seed（或小重训）**：1-02/1-03（toy 重训）；4-03 full 复测；4-05 rank128 第 3 seed（低优先）；3-03/3-09（Qwen 负结果补 3 seeds，低优先）；6-06 sup_long 更多 seeds（低优先）；#5b/c 回填不建议。  
- **只需小改/小工程**：4-02 温度校准/ECE（先评估）→ 若要训 abstain loss 属新训练；6-01 端到端计时（加 benchmark，不重训）；8-02 compile（推理脚本）；#4d 收尾（已由他人在跑）；X-01 预注册文档。  
- **必须新实验/新方法**：3-01/3-02 纯 latent 新接口/训练；4-02 非对称 action loss 变体；6-04 更真 JEPA 目标（仍可限定 2-hop）；7-01 更大 mixed 池；7-03 KL/clip；7-07 更弱 SFT/子目标 RL；8-01 更大非饱和任务；8-02 真实 Qwen loop；5-01 专用 kernel。  
- **只披露边界/不应硬做**：X-04、5-01、5-02、6-05、8-04、3-10、4-06 等；它们不是“补个实验就能收口”的事项。

---

## 5. 收口建议与最小行动清单

### 5.1 若本轮马上收口（不新增研究）

**必须做（零 GPU，<半天）**：  
1. 把在途 **#4d** 的最终结果（无论正负）写入 #4 报告；在它结束前不要把“异步未测”改成“已测”，也不要重复启动。  
2. **T2**：用现有 base + 3 个 RL adapter 评全 520 greedy、120 pass@k，报告 Holm 校正；把 120 子集偏差写清。  
3. 修 **X-02**：统一 38 脚本/137 JSON 计数、补“未保存权重/在途 #4d”，并把 7-08（seed2 0/8 待查）查清。  
4. 保留所有限定：`#3` 当前方法未超 17/30；`#5d` 本 PyTorch/7.94M 未省时间且止损；`#8` toy 无速度/准确率优势；`#7` 标准 LoRA GRPO 非新架构；`#6` JEPA 仅简化代理；67/67/67 正确集合不同。  
5. 若只允许一个额外 GPU 实验，做 T2 不需要 GPU 训练；若必须训练，优先 T3 或 T1 的收尾（若 lead 已启动）。

**可暂不做**：其余 Top 3–T8 作为“若继续研究”的 backlog；把本清单的条目编号保留在 `VALIDATION_PLAN` 的后续 TODO 或新 backlog 文件里即可，不必现在全部执行。

### 5.2 若继续研究（按顺序）

1. **X-01 先写机制与预注册**（低/半天）→ 2. T1 在途 #4d 收尾 → 3. T2 全 520/pass@k → 4. T3 大池 RL → 5. T4 压缩端到端成本 → 6. T5 #4 行动保守/full 复测 → 7. T6 #3 新纯 latent 新接口 → 8. T7/T8 #8 推理显存/compile/非饱和任务 → 9. T9 RL 过程/对抗 → 10. T10 原模型回查（若可得）。  
每项都预注册：单变量、3 seeds、固定测试、是否只看已有权重、失败/止损条件；不把一个负结果再拆十个超参扫描。

### 5.3 已关闭/已被回访覆盖（不再作为“未做”重复列账）

- raw hidden 零训练 0/30 → 已由 #3 训练 P（17/30）、DAgger、短/全链 BPTT 回访；3-11 只留未测 h 变体。  
- #5 首轮“平均层数 proxy、未测 FLOPs”→ 已由 #5b/#5c/#5d 回访并止损；5-01/5-02 是止损后边界，不是欠账。  
- #4b 行动保守 → 已做 val 阈值 risk–coverage；4-02 是“post-hoc/no asymmetric loss”的下一层缺口。  
- #1b 旧 p=13 仿射混淆 → 已作废并由 `loop_chase.py` 替换；1-06 只作废记录。  
- #3 P 多 seed/67 异常 → 已补 3 seeds/已审计；3-09/§3 只列剩余子实验 seed，不再重做 67 审计。  
- #6 perceiver 欠训练/随机 target → #6b 已做 sup_long 与 EMA；6-04/6-06 是“更真 JEPA/更严谨长训”，不是重复旧问题。  
- #7 首轮未超 SFT → #7b 已用 mixed mining+group GRPO 3/3 seeds 超 SFT；7-01/7-02/7-03 是放大与加固。  
- #8 D6 饱和 → 已补 D6 非饱和曲线与 D8；8-01 是“更大/更难非饱和”，不是要求重做 D6。  
- #3 hybrid 120/controls → 已补，并按外评收掉；3-06/3-07 只记关闭状态。  
- #4d 异步 → `fork_async.py` 在途，属于待完成而非历史欠账；若最终没跑完，恢复为 4-01 核心未决。

**审计者建议**：本清单可直接作为 `VALIDATION_PLAN.md` 的后续 backlog 索引；除 4-01（在途）和 T2/T9 类低成本评估外，不建议在收尾阶段再启动高成本 GPU 新实验。真正的下一步若是研究而非收口，应先过 X-01 的“新省算力机制”门槛，再按 T3–T8 的优先级投入。

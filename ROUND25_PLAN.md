# ROUND25_PLAN.md — 24h 内把剩余“下一步”全部做完（Lead 台账；滚动更新）

> **最终状态（2026-12-23 傍晚收口时）**：本文件前半的 `- [ ]` 是 06:35 的初始计划清单（未逐框回改）；**实际完成/部分/未做/边界以 `ROUND25_REPORT.md`、`ROUND25_GAP_CLOSURE.md`、`ROUND25_NOTES.md` 与 `round25_verify.json`（47/47）为准**。完成：A1–A5/A7（A6 显存边界未完成）、B2 SS T120/B3/B5/B1 s0+B1 s1/s2（若完成）、C1–C4+5-06+robustness+harder-long+harder2（含墙钟）、D1/D3/D5/D10/D4（若完成）/D2（若完成）、E 全部 + 6-02 自适应压缩 pilot、F1–F4+F3 全量+gateft10+eval、G 原模型 audit+replica、tiny 3-12/3-13/3-14、WEAK100 RL 3 seeds/WEAK25 RL 1 seed/曲线。未做/边界：A6、WEAK50 RL、3-11/5-04/6-04/新 hybrid/新纯 latent 法、真实规模、R9、tiny mul 等（详见 `ROUND25_GAP_CLOSURE.md`）。

**开始**：2026-12-22 06:26 后（实际开工 ~06:35；用户要求不要停、直到没有下一步，预算 12h 至 ~18:30）。**新 Goal**：`goal-4d5bce46-1218-4ef3-8d8d-98a8f32d82da`（max 60 rounds）。
**原则**：先写预注册；每项落盘 JSON/log + 报告；负结果/失败保留；显存安全优先：
- GPU 16GB；**同时最多 2 个 Qwen 进程**，或 1 个重训练 + 1 个 Qwen；任何时刻 `nvidia-smi` used > 12GB 必须先等/停新任务；**严禁再出现 15GB+**。
- 计时/compile/kernel/大模型 bench 需**独占窗口**（先问 lead 或确认无其他 GPU 进程；见 lead 的放行消息）。
- 不重开已明确范围外：AGI、真实多模态、Qwen 全参预训练、真实规模 Qwen loop/早退、独立外部复现。其余“可执行下一步”都做。

## 工作流（Owner / 内容 / 判据 / 状态）

### A. RL 残余（rl-runner）
- [ ] **A1 精确顺序 520**：base + T2 g0/g1/g2 + T3 s0/s1/s2 共 7 adapter，用旧 `qwen_rl_eval.py --n_rows 520`（sequential custom loop）；2 Qwen 并发；与 batched 对账；若与 batched 有差异，以顺序为 520 主结果并重算 McNemar/Holm/CI；更新 `qwen_rl_c*.md/json`。
- [ ] **A2 迁移**：`qwen_rl_eval_c.py --stage transfer`，SVAMP(300)/MultiArith(180)，base + T2 g0/g1/g2 + T3 s0/s1/s2；报告主/次指标、逐题、CI、是否迁移/退化。
- [ ] **A3 T3 全 520**（batched，3 seeds + base 复用精确顺序）；报告 520 增益/显著性。
- [ ] **A4 对抗 probe**：`qwen_rl_c_adversarial.py`（clean/hint_wrong/fake_answer 等）base + RL；写报告。
- [ ] **A5 全量 mining**：`mine_n=1074`（全部 train，G4）找 mixed prompts；若 ≥20，则做 T3b（大 mixed 池，KL/clip，3 seeds）30/120/520 评估；若仍少，记录上限。
- [ ] **A6 KL/clip 消融**（可选）：同池/同步数 {none, KL .05, clip .2, both} 3 seeds 或至少 1–2 seeds；看 KL/clip 是否 binding（T3 已见几乎不 binding）。
- [ ] **A7 过程/可读性补充分型分析**：利用 per_row 按题型/除法/长度拆错；更新 T9 表。旧 seed2 错题已核（idx4/11）。

### B. 纯 latent（latent-runner）
- [ ] **B1 强组合**：`full-chain BPTT P+LoRA`（或 error-prefix + CE + P+LoRA）一个固定组合，3 seeds（先 1 seed 试）；预注册；T30 判据 >17；若过再 T120，并测成本（含 lm_head 观测）；预期负也记录。
- [ ] **B2 训练法**：scheduled sampling / teacher-hidden mix（纯 latent 推理）、两流门控（若含 token anchor 则归 hybrid 不作纯 latent 主张）；至少完成一个 3-seed 新方法。
- [ ] **B3 补齐**：DAgger 3 seeds（2 轮）与短段 BPTT 3 seeds（若时间）；保留旧负结果探索性标注。
- [ ] **B4 T120 复核**：对已有 ensemble / P_rev 3 seeds 评 120（即使 T30 未过；记录是否更差/更好）；不改变“未过 17”的 T30 主判据。
- [ ] **B5 成本实测**：同缓存循环下 token vs pure P 的 wall-clock/FLOPs（含 lm_head 观测/EOS）；仅在纯 latent 质量仍落后时也报“即使快也不够准”。

### C. #5 早退出（exit-runner）
- [ ] **C1 Triton fused kernel 修复**：降 BLOCK_M/FF/stages 至 shared memory ≤101376；跑 kernel 正确性 + 独立计时；再接入 end-to-end active 与 full 对照（独占窗口）。
- [ ] **C2 E2 31.6M 收敛复测**：延长训练（如 3000–5000 步；1–2 seeds）至 full≥.95；若收敛，评 active 质量/FLOPs/bench（B1/32/128）；若仍不收敛记录预算/容量结论。
- [ ] **C3 E2 bench**：对收敛 checkpoint（或至少未收敛 timing-only）跑基准；标 quality_status。
- [ ] **C4 reduce-overhead / CUDA graph 工作绕过排查**（可选）：错误 `OverflowError` in `_StaticCudaLauncher`；尝试不同编译选项/手动全图；无法绕过则记录。若可行，给 active graph 计时。

### D. #8/#1/#2（loop-runner）
- [ ] **D1 D10/p8 3 seeds 完整**：deep/loop_mid/loop_all × seeds 0,1,2（1800 步；等 FLOPs 119.81M）；报告 curves、final、params、显存。
- [ ] **D2 p=12/D8 再试**：更长（如 3000–6000 步）或更大 d/curriculum；判断是否可学；仍不收敛则记录边界；如可学，3 seeds 等 FLOPs。
- [ ] **D3 adaptive halt**：在 #1b random-K 模型上实现/训练 halt 判据（置信/状态稳定/学习 halt head）；报 acc–实际圈数–wall-clock；3 seeds；若不错，给 halt 曲线。
- [ ] **D4 K>10 外推 + k_emb OOD 对照**：random-K 训练 K≤10 评估 K=11/12（k_emb OOD）；fixed-K 模型用 OOD k_emb 对照；说明 phase-lock 归因边界。
- [ ] **D5 #2 路由敏感性**：top-1 vs top-2、2/8 experts、aux_w 0/.02/.1（可 2–3 seeds；至少 1–2 个对照）；报告趋势，不夸大。
- [ ] **D6 compile/显存 for D10/vardepth**（可选）：如时间，对 D10 模型做 compile/内存/墙钟。

### E. #6 JEPA/压缩（jepa-runner）
- [ ] **E1 可选核心**：`perceiver3` 深度（c6/c9）、原 perceiver 同脚本重跑（3 seeds）、`values4` mask 消融、JEPA c9（pre+ft 3 seeds）、3-hop 原 perceiver、3-hop perceiver2 4800 步延长。
- [ ] **E2 训练峰值显存**：修复 `eval_model` no_grad 后单测纯训练峰值（perceiver2/JEPA/3-hop）。
- [ ] **E3 JEPA 归因**：至少区分 mask / predictor / pre 步数之一；若有时间，做 1 个更接近 I-JEPA 的 target/predictor 变体。
- [ ] **E4 成本补充**：JEPA 预训练 FLOPs/墙钟摊销；train FLOPs 表；若 c9 JEPA 有效，补 c9 cost。

### F. #4 分叉（新 fork-runner）
- [ ] **F1 full 公平对照**：full grouped/batched 或 torch.compile 优化（三分支 weights 不同：按 branch bmm/堆叠/compile），同样 B 测 wall-clock；与 lora_batched 比较；结论可反转需如实。
- [ ] **F2 非对称 5 类 action loss**：模型输出 5 类（4 动作+abstain），训练 cost-sensitive/expected-cost 损失；代价比例 5:1、10:1（或 2:1）；3 seeds；报 coverage/err/expected cost/ECE/质量，和阈值法/门控对比。
- [ ] **F3 LoRA/适配消融**：rank8/32、per-branch LayerNorm、adapter+LoRA、R4/R5/R7、rank128 seed2（补第3）、shared seeds 1/2（若时间）；核心 R6/R8 主结论不变。
- [ ] **F4 异构深度/真异步流**：speak 浅分支/act/think 深分支（共享 trunk；不同分支深度），TFO/TTA/总延迟 + acc；检验“异步输出”是否有真收益。
- [ ] **F5 多请求/流水异步**（可选）：2 请求交错/异步流；测吞吐/延迟；单卡限制标注。

### G. 原模型回查（legacy-runner）
- [ ] **G1 找原模型**：搜索 `E:/file/ai/agi`、`async_v01`、旧 `survive` 资产/日志，定位用户“2–3 轮最好”的原始 loop/oscillator 模型与配置；只读，不改旧线。
- [ ] **G2 若可定位**：对原权重跑 K=1..10 质量/隐状态 lag/路由/周期相似度；判断是训练分布/收敛/任务周期；写 `legacy_loop_audit.md`。
- [ ] **G3 若无法定位**：列出已查路径/证据，明确“原模型不可得”，不再硬做。

### H. 收尾（Lead）
- [ ] 每次 GPU 任务前检查显存；维护台账；定期提交推送 GitHub（每完成一批）。
- [ ] 更新总报告（FINAL_VERDICT §8、NEGATIVE_RESULT_RECORD、VALIDATION_PLAN、README、SEED_AUDIT、GAP_CLOSURE/ROUND25 台账）。
- [ ] 最终：同步 `E:\file\arch-test-negative-results`、commit/push、核验 raw/remote、清理临时文件（不推 .pt）。
- [ ] 直到所有可执行项完成/明确不可行/范围外；才结束。

## 进度记录（滚动）

- 06:35 启动新 Goal/计划；GPU idle 0%/891MB；仓库 HEAD `3fbe054`；原 `E:/file/ai` HEAD `57f8f96`。

# ROUND25 §A (RL) 进度与待办 — rl-runner

**更新时间**：2026-12-23 11:56（A1–A5/A7 完成；A6 未完成（显存边界）；T3b 未触发）。

## 已完成（CPU / GPU 已落盘）

| 项 | 状态 | 产物 |
|---|---|---|
| A1 精确顺序 520（base + T2 g0/g1/g2 + T3 s0/s1/s2） | ✅ 完成 | `qwen_rl_c_eval_seq_{base,g0,g1,g2,s0,s1,s2}.json/.log`；`qwen_rl_c_seq520_summary.json/.md`；`qwen_rl_c_t2_summary.json`、`qwen_rl_c_summary.json` 已改为 seq 520 主结果；`qwen_rl_c.md` §3.1/§3.3/§3.8 |
| A7 分型（op/steps/length + T9 by type + 旧 30 行 idx4/11） | ✅ 完成 | `qwen_rl_c_error_analysis.py/.json/.md/.log`；`qwen_rl_c.md` §3.10 |
| fraction vs non-fraction 分型（lead 要求，同 weak-runner 口径） | ✅ 完成 | `qwen_rl_c_fraction_breakdown.py/.json/.md/.log`；`qwen_rl_c.md` §3.9/§4 |
| T3 vs T2 配对 | ✅ 完成 | `qwen_rl_c_t3_vs_t2.py/.json/.md/.log`；`qwen_rl_c.md` §3.8 |
| weak SFT 对照（WEAK100 三 seed） | ✅ 已写入 | `qwen_rl_c.md` §3.9/§4；`qwen_rl_c_t2_summary.json`、`qwen_rl_c_summary.json` 的 `weak_sft_reference` |
| A2 迁移（7 adapters；SVAMP 300 / MultiArith 180） | ✅ 完成 | `qwen_rl_c_transfer_{base,g0,g1,g2,s0,s1,s2}.json/.log`、`qwen_rl_c_transfer_summary.json`、`qwen_rl_c_transfer_tables.md`；`qwen_rl_c.md` §3.5 |
| A3 T3 batched 520（s0/s1/s2；merge 保留原 30/120/pass@8） | ✅ 完成 | s0 442 / s1 432 / s2 427；mean 433.67=83.40%（+2.44pp；s0/s1 显著）；`qwen_rl_c_eval_s*.json` 已含 greedy520；备份 `*.backup_pre_a3.json` |
| A4 对抗 probe（t2/t3，30 行 pilot） | ✅ 完成 | `qwen_rl_c_adversarial_{t2,t3}.json/.log`、`qwen_rl_c_adversarial_summary.json`、`qwen_rl_c_adversarial_tables.md`；`qwen_rl_c.md` §3.11 |
| A5 全量 mining mine_n=1074 | ✅ 完成：N_scan=1074/1074（100%）、mixed=**12（1.12%）**、all_wrong=7、all_right=1055、extended=0、in_train True、mixed∩test=0；3259.5s；**<20 → 不触发 T3b，未训练** | `qwen_rl_c_mine_full.json/.log`、`qwen_rl_c_t3b_decision.json`、`qwen_rl_c_t3b_tables.md` |
| A6 KL/clip 消融 | ❌ 未完成（不再重跑）：三次被显存门禁停（2-Qwen 15.93/15.92GB → 0 步；1-Qwen none s0 14.86GB → 仅 5 步 JSON、无 ckpt/eval；kl 0 步）；T3 KL≈0/clip .09–.75% 不 binding 仅描述性证据 | `qwen_rl_c_ablation_report.py`、`qwen_rl_c_abl_none_s0.json/.log`（steps=5）、`qwen_rl_c_abl_kl_s0.json/.log`（steps=0）；无消融 summary |

### 关键结果（顺序 520 主口径）

- T2：base 421 → g0 **435** / g1 **438** / g2 **447**；Δ **+2.69 / +3.27 / +5.00pp**；mean 440.00/520=**84.62%**（+3.65pp）；3/3 raw p<.05、Holm(3)/9-test Holm 全显著。
- T3：base 421 → s0 **445** / s1 **435** / s2 **427**；Δ **+4.62 / +2.69 / +1.15pp**；mean 435.67/520=**83.78%**（+2.82pp）；s0/s1 raw p<.05 且 Holm 显著，s2 p=.21。按原预注册 520 判据 **明确超 SFT（相对 500 步 base）**。
- T3 vs T2：seed-mean **−0.83pp**，CI **[−1.67, −0.06]**（T3 显著更低；T3 更高 9 行、T2 更高 20 行、持平 491）；majority T2 440 vs T3 438（p=.6875）；同 seed：s0 vs g0 +1.92pp（Holm=.0425）、s1 vs g1 −0.58pp（p=.375）、s2 vs g2 −3.85pp（Holm=.00054）。
- 基线：WEAK100 3-seed 477/485/418 → mean **460/520=88.46%**（sd ~7pp）；T2 84.62%、T3 83.78% 均低于短训均值与 s0/s1，高于 s2（80.38%）与 full500 s0（80.96/80.77）；RL 的 +3.65pp 只是相对 500 步过训 s0，不能称 RL 必要/最佳。
- 分型：**RL 增益也几乎全在分数题**：T2 fraction +11.31pp vs non-fraction +0.09pp；T3 +9.70pp vs −0.38pp；WEAK100 +23.03pp vs +0.28pp。fraction strict support 32.12%→30.30–35.76%（无提升），first-eq 随答案同步；RL-only-correct 几乎全为分数题（T3 25/25、18/18、11/11），fraction strict 14.3–28.0%、first-eq 100% → 更像精确分数答案形式，不是过程忠实。
- T9（顺序 520）：strict support T2 73.08%→72.88/73.08/73.08%（无提升）；T3 73.08%→74.04/72.88/72.31%（无显著提升）；first-eq 随答案提升。无格式/重复/长度 hack。
- **A2 迁移**：无显著正向迁移。SVAMP le64 T2 +0.46pp（2/3 正向）、T3 +0.93pp（3/3 正向），均 0/3 raw p<.05；MultiArith all T2 −0.74pp、T3 −1.11pp（T3 按预注册标签“退化”但 0/3 p<.05）；全部 24 个 seed×set raw p≥.125、Holm=1。
- **A3 T3 batched 520**：442/432/427 = mean 433.67/520=83.40%（+2.44pp；s0/s1 显著、s2 不显著）；seq vs batched 正确性一致 515/517/518；T3 batched 仍低于 T2 batched 439.67=84.55%（−1.15pp）。
- **A4 对抗（30 行 pilot）**：误导 hint/fake 使所有模型大幅降分（base 83.3→56.7→40.0%）；RL 在 fake 下 acc 高于 base（T2 +7.8pp、T3 +12.2pp）但 n=30 不显著；copy 率 T3 更低（fake 32.2% vs base 36.7%）、T2 略高（42.2%），均不显著 → 未见 RL 更盲从，也不能声称鲁棒性提升。
- **A5 全量 mining**：mine_n=1074 全扫 100%，mixed=12（1.12%）、all_wrong=7、all_right=1055（98.2%）；mixed golds = T3 前 8 + 12,98,89,99；<20 → T3b 未触发。池大小不是瓶颈。
- **A6**：未完成；无消融数字。T3 KL3≈0.001–0.002、clip_frac 0.09–0.10%、clip_active≈clip_frac → 基本不 binding；none 5 步日志 KL3=0/clip=0/reward step4=1.0/grad=0，与饱和一致，但无 520 评估。

## 收尾

- ✅ `qwen_rl_c.md` 已定稿（A1–A5/A7、A2/A4、T3 vs T2、fraction、weak SFT、A6 未完成/限制；§3.1–§3.13、§4–§6）。
- ✅ `qwen_rl_c_summary.json`、`qwen_rl_c_t2_summary.json` 已 merge：`t3_vs_t2_520_seq`、`weak_sft_reference`、`fraction_breakdown`、`a2_transfer`、`a4_adversarial`、`a5_full_mining`、`a6_ablation`、`a1_seq520`。
- ✅ 所有脚本 `py_compile` OK；`qwen_rl_c_report.py --selftest` OK；无待填占位。
- 未做/限制：A6 KL/clip 消融（显存边界，无数据）；T3b 未触发（mixed=12<20）；T3 仍只有 20 步/单 base/共享 pool；A4 n=30 exploratory；迁移仅单 base pilot。

## 脚本清单（均已编译/CPU mock 校验）
`qwen_rl_c_seq520_report.py`、`qwen_rl_c_t3_vs_t2.py`、`qwen_rl_c_error_analysis.py`、`qwen_rl_c_fraction_breakdown.py`、`qwen_rl_c_transfer_report.py`、`qwen_rl_c_adversarial_report.py`、`qwen_rl_c_t3b_report.py`、`qwen_rl_c_ablation_report.py`；原 `qwen_rl_c_t2_report.py` / `qwen_rl_c_t3_report.py` 已改为 seq520 优先。

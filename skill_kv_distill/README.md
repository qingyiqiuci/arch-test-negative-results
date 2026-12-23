# skill_kv_distill — Skill KV-Cache 自蒸馏（In-Context → In-Weights）真实 LLM 首轮验证

**真实 LLM：Qwen2.5-0.5B-Instruct（本地）**；新预注册 `skill_kv_distill_prereg.md`（21:41 写定；§P/§P.3 回填）；2026-12-23 21:41–23:00。

- 整合总结（先看）：[skill_kv_distill_summary.md](skill_kv_distill_summary.md)
- 独立审计/核验：`skill_kv_distill_audit.md`、`skill_kv_distill_verify.log`、`skill_kv_distill_bench_verify.log`
- 数据/复现：`skill_kv_distill.py`、`skill_kv_common.py`、`skill_kv_distill_config.json`、`skill_kv_distill_skill.txt`、`data/bbh/boolean_expressions.json`
- runs/rollouts：`skill_kv_distill_runs.json`（含 per-example test 100 + OOD 300）、`skill_kv_distill_rollouts.jsonl`、`skill_kv_distill_probe.json`（attempts 1–8 + 全部负 probe）
- 计时：`skill_kv_distill_bench.json/.md/.log`（3 seeds；B=1/B=8；cold/warm；`shared_gpu=False`）

## 30 秒结论

- **目标/技能**：BBH `boolean_expressions`（train 150 / held-out test 100）；Skill = `train[1:28]` 27 个 multi-turn 示范（**594 tokens**，无 test 泄漏）；Base 53/100→Teacher 69/100（+16.0pp）。OOD=SVAMP test 300（Base 55.67%）。
- **H1 PASS（3/3 seeds）**：SelfDistill_KL test **.6633±.0170**（67/64/68）vs Base .530；recovery .875/.688/.938 → **mean .833≥.50**。SFT_hard .6067±.0189（recovery mean .479<.50）。
- **H2a PASS / H2b FAIL**：KL held-out 3/3 > SFT（+5/+2/+10pp，mean +5.67pp）；但 **OOD drop：KL −54.78pp vs SFT −46.33pp（KL 更差 +8.44pp）** → **“更抗遗忘”不成立**；两者均灾难性遗忘（SVAMP 55.67%→9.3%/0.9%）。H2 仅凭 H2a PASS。
- **H3**：见 summary §5 — 预注册按 B=1/B=8 cold 均需 ≥1.2×；实际 B=8 大倍率、**B=1 不达**（固定 launch/sync 开销主导）；显存/KV 显著下降；**H3 预注册 FAIL**（真实倍率如实报）。
- **merge**：权重级 168/168 exact；bf16 前向使 raw `merge_check`（0.15/argmax 100%）pass=False（保留）；merged KL test 66/63/64（LoRA 67/64/68；一致率 .97–1.0）；H1/H2 用 LoRA，H3 用 merged。
- **边界**：单任务/100 test/0.5B/594 tok（<800 优选）/3 seeds；pilot 后预算 300×4→240×8（pilot test 已观测，属探索性调整，判据未改）；未做 replay/KL 类型搜索/多任务/7B/8k；**不外推 AGI 或“便宜且不忘的在线进化”**。

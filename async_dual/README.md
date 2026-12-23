# async_dual — CONCURRENT 真正异步双流闭环（Fast Actor + Slow Thinker）

**新预注册实验**（2026-12-23 20:47 起；`E:\file\ai\survive\async_dual\`；不改 `arch_test` 旧结果）。

- **整合总结（先看这个）**：[async_dual_summary.md](async_dual_summary.md)
- 预注册（含 §P Phase 0 / 偏差 / H3 口径）：[async_dual_prereg.md](async_dual_prereg.md)
- 模型/训练/评估：`async_dual.py`；runs：`async_dual_runs.json`；FLOPs：`async_dual_flops.json`
- 计时：**预注册** `async_dual_bench.*`（compute-only；H3=**FAIL**）；**post-hoc** `async_dual_bench_realtime.*`（real-time tick-slot；探索性 PASS，不改变预注册 H3）
- 独立核验：[async_dual_verify.py](async_dual_verify.py) / `async_dual_verify.log`（见 summary §0/§5；`all_checks_pass=False`，因 H3 预注册 FAIL）；审计：`async_dual_audit.md`（若已生成）

## 30 秒结论

- **H1 PASS（3/3 seeds）**：`T1_async_bidir` score **0.8324±0.0011** vs 纯反应 `B0_reactive` **0.6501±0.0023**（+18.22pp）、同步停下思考 `B1_sync_think` **0.6215±0.0017**（+21.08pp）。
- **H2 PASS（3/3 seeds）**：去掉 A→T 及时反馈（`B2a`，滞后 8 ticks）→ 0.6914（−14.09pp）；去掉 T→A 调制（`B2b`）→ 0.6496（−18.28pp）；**即使 Thinker belief≈.9985，不回传也无法帮助 Actor**。
- **H3 预注册（compute-only）FAIL**：T1 Actor 低延迟 0.36×/0.38× B0、无 D× 停顿（PASS）；但 B1 trigger compute-only 0.69× B0 <4×（FAIL）。**B1 的 D× 代价是漏 40 ticks（暂停时隙），不是 Thinker 算力尖峰**；post-hoc real-time tick-slot（TICK_MS=2.5ms）下 T1 0.354×/0.361× B0、B1 trigger 20.25ms=19.69× B0（PASS，仅探索）。
- **边界**：toy 4 模式/2 fast 在线环境、12,410 参数、3 seeds、单卡；非真实 LLM/工具/AGI；Depth/History Attention 诊断消融仅 ≤0.08pp（参与但非得分主因）；T2 shared-vs-split 未做。

复现：`python async_dual.py phase1 --device cuda`（约 3min；需 CUDA generator 复现）；计时见 `async_dual_bench*.md`。

# arch-test-negative-results

**更便宜推理路线的受控验证：负结果、边界与证据**  
Controlled negative results for a proposed "cheaper inference" architecture (JEPA compression, MoE width + looped depth, continuous latent feedback, fork exits, early exit, verifiable RL).

> 范围：7 项验证（#1 Loop 周期性 / #2 Loop+MoE 路由 / #3 隐状态回灌 vs token CoT / #4 分叉出口 / #5 早退出 / #6 压缩比曲线 / #7 小规模 RL）+ 外评要求的等 FLOPs loop-vs-depth 对照（#8）。  
> 性质：toy/受控 proxy + Qwen2.5-0.5B 小规模 pilot；**不是**完整架构的训练结果，**不做 AGI 宣称**。  
> 完整记录：[NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md)；验收表：[FINAL_VERDICT.md](FINAL_VERDICT.md)；活计划：[VALIDATION_PLAN.md](VALIDATION_PLAN.md)。

## 结论（TL;DR）

1. **目前没有哪条路线实测做到“更便宜”**（同质量下更低的端到端 wall-clock）。
2. **唯一实测 FLOPs 真降的是早退出（#5）**：原模型 −32~−39%；放大到 7.94M/T=64 后 **−64~−67%**，但 active-only 的 wall-clock 仍比 full **慢 3–4×**（active-v2 + `torch.compile` 后仍如此）→ **跑前写定的止损线触发，停止早退出线**。  
   **边界**：结论仅限本 PyTorch 实现 + 7.94M 规模（full=1.000、evaluated 平均只 1.00–1.46 层、任务太简单），**不能外推真实 LLM**；止损合理，不等于真实 LLM + 专用 kernel 不可行。
3. **等 FLOPs loop vs depth（#8）**：D=6/D=8 两组、3 seeds、FLOPs 完全相同；最终都饱和 1.000；**早期 deep 更快**（D8 时 loop_mid 到 450 步追平）；loop **只省静态参数**（50–87%；D8 峰值显存仅 −8~−10%，D6 不省），**推理 wall-clock 慢 9–13%**，训练时间 +0.5~4%。
4. **纯 latent（#3）**：tiny 两任务靠蒸馏可追平 token；Qwen2.5-0.5B 上**当前训练方法**（teacher-forced MSE / DAgger / 短段与 full-chain BPTT）下纯 P **未超过 17/30**（30 题 3 seeds 17/16/13，mean 15.33；120 题 67/67/67 经审计为真实总数巧合，token 85/120）。**不能写成“纯隐反馈不可行”**；hybrid 23–24/30 但需正确 token 锚点、不省算力，已收掉。
5. **分叉出口（#4b）**：LoRA 适配层 ~60% 参数下质量追平/略超 full，行动选择性门控条件成立；但**不省 FLOPs**（反高 15–16%）、未实测 wall-clock；只省参数。
6. **JEPA 压缩（#6/#6b）**：learned block 6× 压缩比 .9993；perceiver c6 长训 .487→.861（欠训练）；随机/EMA target 的简化 JEPA 预训练弱/负（未超多训），**不否定 JEPA 想法**；未测前端端到端 FLOPs/wall-clock。
7. **RL（#7b）**：标准 LoRA GRPO + 混合方差 prompt 挖掘，3/3 seeds 120 题 +5.0~+8.3pp（91/94/95 vs 85/120），train∩test=0；是独立正结果，**不是新架构证据**。
8. **67/67/67 审计**：[ANOMALY_67_AUDIT.md](ANOMALY_67_AUDIT.md) —— 三 P 权重 SHA256 不同、6/6 key 不同、逐题生成/答案/对错均不同、正确集合 pairwise 交集 63/三重 61 → **真实总数巧合**，非同一 checkpoint/缓存。引用 55.83% 须说明正确集合不同、67<68、远低 token 85/120。
9. **Seed 审计**：[SEED_AUDIT.md](SEED_AUDIT.md) —— 7 项主实验多数 3 seeds；但 Qwen #3 的 P/DAgger/BPTT/hybrid 原为 seed0 单 checkpoint（已补纯 P 3 seeds）；#5b/#5c 2 seeds；#4 rank64/128 2 seeds、shared 1；#7 首轮 1；#7b/#5d/#8/#1/#1b/#2/#4 主/#6 3 seeds。

## 关键数字

### 早退出（#5d，3 seeds，T=64，L=10，d=256，d_ff=1024，7.94M params）

| B | full ms/seq | active ms/seq | speedup | FLOPs/seq |
|---:|---:|---:|---:|---:|
| 1 | 3.034 | 10.903 | 0.28× | full 1031.87 M |
| 16 | 0.159 | 0.728 | 0.22× | active 375.5（s0, 36.4%） |
| 32 | 0.119 | 0.434 | 0.27× | active 339.1（s1/s2, 32.9%） |
| 64 | 0.075 | 0.234 | 0.32× | |
| 128 | 0.053 | 0.169 | 0.32× | |

质量：full 1.000；proj@.5 **.9996/.9998/1.000**；evaluated 层数 1.46/1.00/1.00（of 10）；88.9% tokens 早退。`torch.compile` 可用（需 `triton-windows` + `TRITON_CACHE_DIR`）：compiled_full B128 .042–.043，compiled_active .156–.162 ≈ eager active、无加速。

### 等 FLOPs loop vs depth（#8，3 seeds）

- D=6（71.89 MFLOPs/seq）：step600 deep **.952±.048** vs loop_mid .825 / loop_all .862；≥95% 步数 667/800/867；推理 .03209/.03492(+8.8%)/.03626(+13.0%) ms/seq；参数 1.988M / 0.997M（50.1%）/ 0.336M（16.9%）；最终都 1.000。
- D=8（95.85 MFLOPs/seq）：step300 deep **.717±.037** vs loop_mid .593 / loop_all .483；450 步 loop_mid 追平 .978 vs .974；推理 .04245/.04703(+10.8%)/.04745(+11.8%) ms/seq；参数 2.649M / 0.997M（37.6%）/ 0.336M（12.7%）；峰值显存 342.9/316.4(−7.7%)/308.3(−10.1%)MB；最终都 1.000。

## 文档导航

| 文件 | 内容 |
|---|---|
| [NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md) | **收尾负结果记录**：逐路线结论、边界、不主张什么、继续前的新机制门槛 |
| [FINAL_VERDICT.md](FINAL_VERDICT.md) | 7 项 + #8 验收表、外评修正、复现入口、限制与下一步 |
| [VALIDATION_PLAN.md](VALIDATION_PLAN.md) | 活计划：状态表、Round 1–23 日志、逐项判据、文件地图 |
| [SEED_AUDIT.md](SEED_AUDIT.md) | Seed 抽查（哪些 3 seeds、哪些单 checkpoint/2 seeds） |
| [ANOMALY_67_AUDIT.md](ANOMALY_67_AUDIT.md) | 67/67/67 审计（哈希、逐题预测、正确集合、交叉核对） |
| [early_exit_d.md](early_exit_d.md) | #5d：7.94M 早退出 + active-v2 + torch.compile + 止损 |
| [loop_vs_depth.md](loop_vs_depth.md) | #8 等 FLOPs loop vs deep（D6/D8、非饱和曲线、显存、计时） |
| [qwen_latent_hybrid.md](qwen_latent_hybrid.md) | Qwen 隐反馈：一步 P、DAgger、BPTT、hybrid 与 controls |
| [jepa_compress.md](jepa_compress.md)、[compression.md](compression.md) | #6 压缩比 + #6b JEPA 预训练 |
| [qwen_rl_b.md](qwen_rl_b.md) | #7b 小规模 RL（3 seeds） |
| [fork_exits_act.md](fork_exits_act.md)、[fork_exits.md](fork_exits.md) | #4/#4b 分叉出口、LoRA、行动门控 |
| [loop_chase.md](loop_chase.md)、[loop_routing.md](loop_routing.md) | #1b 无代数混淆 pointer-chasing、#2 路由 |

其余：`*.py` 可复现脚本；`*.json` 原始结果（含逐题 per_row、controls、seed 审计）；`*.log` 原始日志。

## 复现

从本仓库根目录（或原 `E:\file\ai\survive` 工作区）运行，Python `D:\python1123\python.exe`（PyTorch 2.9.1+cu128，RTX 5080；无依赖 lockfile，脚本为纯 PyTorch/transformers/numpy）：

```powershell
python audit_p_seeds_anomaly.py                      # 67/67/67 审计（几秒；需 P checkpoints）
python early_exit_scaled_train.py --seeds 0,1,2      # #5d 训练 3 seeds（~43s/seed）
python early_exit_d.py                               # #5d 延迟（eager, 3 seeds）
# 可选 compile：pip install triton-windows; $env:TRITON_CACHE_DIR='C:\triton_cache'; python early_exit_d_compile.py
python loop_vs_depth.py --depths 6 --variants deep,loop_mid,loop_all --seeds 0,1,2 --tag lvd_main   # #8 D6
python loop_vs_depth_hard.py --p 8 --D 8 --cycle_mode 53 --variants deep,loop_mid,loop_all --seeds 0,1,2 --tag lvd_hard2  # #8 D8
python qwen_latent_proj_seeds.py                     # Qwen P 3 seeds（需 Qwen 模型 + SFT adapter）
```

> 部分 Qwen 脚本依赖本地模型/数据：`models/Qwen2.5-0.5B-Instruct`、`data/real/calc_mawps.json`、`ckpt_QM8_MAWPS_full_s0/`（不在本仓库；checkpoints 也未入库）。

## 不入库 / 可复现性

- **模型 checkpoints（`.pt`，448MB）不在本仓库**；`.gitignore` 已忽略 `*.pt`/`__pycache__/`。P checkpoint 的 SHA256 记录在 `ANOMALY_67_AUDIT.json`；训练脚本可复现。
- 所有 toy 任务代码、Qwen 脚本、原始 JSON（含逐题 `per_row`）、日志与中文报告均在此仓库。
- 本记录**不主张**：Loop 真实规模无用、早退出不可行、纯隐反馈不可行、JEPA 无效、RL 是新架构证据、任何 AGI 能力。

## 若继续：先明确“新的省算力机制”

本轮结论是**没有路线实测更便宜**。继续加实验前需先回答：新机制是什么、为什么能降低**端到端实际耗时**？门槛见 [NEGATIVE_RESULT_RECORD.md](NEGATIVE_RESULT_RECORD.md) §6：端到端 wall-clock < full（同质量、非饱和任务、≤0.5pp 退化）、同 FLOPs/同硬件、3 seeds、报参数量/显存/时间、专用 kernel 需源码与前后测量；否则按止损线停止。

---

仓库：<https://github.com/qingyiqiuci/arch-test-negative-results>

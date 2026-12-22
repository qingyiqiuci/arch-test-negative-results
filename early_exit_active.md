# 实验 #5b（早退出补强）：active-only 实测 —— FLOPs 真降 ~32–39%，但 naive 实现 wall-clock 更慢

> 2026-12-21。对 #5 的缺陷修复：`early_exit.py` 的 `forward_early` 只仿真质量/KV 规则，**没有跳过已退出 token 的计算**。本实验实现真正的 **active-only** 层循环：每层只对未退出 token 做 Q/K/V 投影、attention 行、MLP、exit head；已退出 token 只靠 `proj` 规则在深层用该层 k_proj/v_proj 投影其 exit hidden 生成 K/V。  
> 任务/模型同 #5（合成 LM T=20、6 层 d96、每层 exit head）；3 seeds 主结果在 `early_exit.md`；本补强跑 2 seeds（seed0 较难 full 92.84%，seed1 full 100%）；B=1 逐序列计时；FLOPs 用 `torch.utils.flop_counter.FlopCounterMode` 计 matmul FLOPs（20 序列）。

## 0. 一句话

- **正确性**：active-only 的 test 质量/退出层数与 dense 仿真**逐项一致**（seed0: .8991/.8991, .9099/.9099, .9132/.9132；seed1: .9990/.9990, .9999/.9999, .9999/.9999；avgL 1.89/3.41 等完全一致）。
- **FLOPs 真降**（FlopCounterMode 实测）：full **17.9 MFLOPs/seq**；active 在 proj@0.5 为 **12.1**（seed0，**67.5%**）/ **11.0**（seed1，**61.3%**）→ 省 **32–39%**；proj@0.9 为 12.2/11.4（68.2%/63.9%）。比 token-layer 比例（seed0 56.9%、seed1 48.5%）降得少：因为 attention 仍要 attend 全部 T 个 key、已退出 token 仍要算 K/V 投影、exit head 仍对全位置算（可再优化）。
- **Wall-clock 未省**：B=1 naive PyTorch 循环下，full **2.6 ms/seq**；dense 仿真 7.5–8.0 ms；active **9.0–12.5 ms**（比 full 慢 **3.4–4.8×**）。小模型/T=20 下 Python/掩码 SDPA 开销主导；**没有实测加速**，需要 batched active kernel / `torch.compile` / 自定义稀疏算子，且 full 也可 batch 得更快。
- 结论：#5 的“是否真省算力”答案为：**算法上 FLOPs 真降 32–39%（active-only 已验证）；工程上 naive 实现 wall-clock 没省，反而慢**。不是“已实现端到端加速”。

## 1. 实现

- `early_exit_active.py::forward_active`：B=1 逐序列；每层 `active = ~exited`；`h[active]` 做 ln1/QKV、attention（`attn_mask = pos[None,:] <= active_pos[:,None]`，key 为全 T 的混合 K/V）、O/MLP；`h[active] = h_new`；exit head 置信 ≥ thr 的活跃位置在本层退出，保存其 K/V 与 exit hidden；已退出位置在后续层只参与 `proj` K/V 生成。
- 验证：同一模型、同一 test（2000 序列），比较 `forward_active` 与 `EarlyExitLM.forward_early`（dense 仿真）的 acc/easy/hard/avgL；结果逐项相等。
- FLOPs：`FlopCounterMode(display=False)` 包住 20 条序列的 B=1 forward；分别测 full 与 active；报 MFLOPs/seq 与比例。
- 计时：`time.perf_counter`，先 warmup 3 条；full / dense 仿真 / active 各跑 100 条 B=1 序列（GPU sync 后计时）；另报 token-layer 执行数比例（`sum(active)/T*L`）与 `exit_kv_projects`。
- 模型训练：同 #5 配置（1600 步、30k train/2k test、3 seeds 主；本补强 train seed0/seed1 重新训练并保存 `exit_active_s{seed}.pt`）。

## 2. 结果

### 2.1 质量一致性（test 2000，proj 规则，2 seeds）

| seed | full acc | thr | active acc | dense 仿真 acc | active avgL（全位置） | dense avgL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .9284 | 0.5 | **.8991** | .8991 | 3.41 | 3.41 |
| 0 | .9284 | 0.7 | .9099 | .9099 | 3.44 | 3.44 |
| 0 | .9284 | 0.9 | .9132 | .9132 | 3.50 | 3.50 |
| 1 | 1.0000 | 0.5 | **.9990** | .9990 | 2.91 | 2.91 |
| 1 | 1.0000 | 0.7 | .9999 | .9999 | 2.96 | 2.96 |
| 1 | 1.0000 | 0.9 | .9999 | .9999 | 3.12 | 3.12 |

→ active-only 实现与 dense 仿真在质量、退出层数上**完全一致**；说明前面的 #5 质量结论可以直接用于真正省算的版本。

### 2.2 实测 FLOPs（FlopCounterMode，20 序列均值）

| seed | full MFLOPs/seq | thr | active MFLOPs/seq | active/full | token-layer 比例 |
|---:|---:|---:|---:|---:|---:|
| 0 | 17.9 | 0.5 | **12.1** | **.675** | .569 |
| 0 | 17.9 | 0.7 | 12.1 | .678 | .574 |
| 0 | 17.9 | 0.9 | 12.2 | .682 | .582 |
| 1 | 17.9 | 0.5 | **11.0** | **.613** | .485 |
| 1 | 17.9 | 0.7 | 11.1 | .620 | .494 |
| 1 | 17.9 | 0.9 | 11.4 | .639 | .519 |

- 实测 matmul FLOPs 省 **32–39%**（thr0.5：seed0 32.5%、seed1 38.7%）。  
- 为什么没有按 token-layer 比例（少 42–51% 层）等比例下降：① attention 的每个 active query 仍 attend 全部 T 个 key（O(active·T) 而非 O(active²)）；② `proj` 规则下已退出 token 在每层仍做 K/V 投影（`exit_kv_projects`）；③ 当前实现 exit head 仍对全 T 位置算（可改成只算 active）。  
- 后续可继续省的：只对 active 算 exit head；缓存/合并 K/V 投影；更长序列/T 更大时 attention 的 T 依赖更重；更多层时 MLP 省得更多。

### 2.3 Wall-clock（B=1，100 序列，ms/seq；naive PyTorch 逐序列循环）

| seed | thr | full | dense 仿真 | active-only | active/full 慢多少 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 2.63 | 7.53 | 9.06 | **3.4× 慢** |
| 0 | 0.7 | 2.64 | 8.01 | 12.51 | 4.7× 慢 |
| 0 | 0.9 | 2.64 | 7.76 | 11.28 | 4.3× 慢 |
| 1 | 0.5 | 2.61 | 7.56 | 8.97 | 3.4× 慢 |
| 1 | 0.7 | 2.62 | 7.62 | 9.85 | 3.8× 慢 |
| 1 | 0.9 | 2.72 | 7.59 | 11.22 | 4.1× 慢 |

- **naive active-only 比 full 慢 3.4–4.8×**，也比 dense 仿真慢（手工 bool mask SDPA + Python 每层 gather/索引开销）。  
- 小模型（~0.45M 参数）、T=20、B=1 时计算量太小，Python/内核启动开销主导；full forward 还可以用 batch 进一步加速（本表 full 也是 B=1，对 full 不利；batch full 会更快，active 更追不上）。  
- **因此不能说“已实测省算力/加速”**：FLOPs 降了，但当前实现 wall-clock 没降；需要 batched active-only kernel / `torch.compile` / 自定义 attention（或在小模型外的大模型/T 上再测）。这是 #5b 暴露的新缺陷。

## 3. 三问（更新）

1. **旋钮**：早退置信阈值 + KV `proj` 规则 + **active-only 实现**；active token-layer 预算。
2. **真省算力？** **FLOPs：是，实测 −32~−39%**（FlopCounterMode；thr0.5）；**wall-clock：未省，naive 实现反而慢 3.4–4.8×**；端到端加速尚未实现/测量。  
3. **下游信息**：active-only 与 dense 完全一致；seed0 在 thr0.5 下 acc 92.84→89.91（−2.9pp）/hard 损失；seed1 几乎无损（1.0→.9990）；与 #5 的 3-seed 结论一致：质量可控但取决于阈值/难度分布。

## 4. 限制

- 仅 2 seeds（补强）、合成 LM、T=20、6 层；thr 只测 .5/.7/.9；FLOPs 只计 matmul（不含 softmax/layernorm/索引等），wall-clock 是 B=1 naive；未测 batch active、未测更大模型/T、未测 `torch.compile`；未测可学习 KV 投影或跨层 cache；exit head 仍对全位置计算；seed0 的 full 本身欠拟合。
- active-only 质量与 dense 一致是好的正确性验证；但工程加速仍需下一轮 #5c（batched/compile）或有意义的更大规模测试。

## 5. 文件

- 脚本：`arch_test/early_exit_active.py`
- 结果：`arch_test/early_exit_active.json`（含 active/dense quality、bench、flops）、`early_exit_active.log`
- 模型：`arch_test/exit_active_s0.pt`、`arch_test/exit_active_s1.pt`
- 前序：`early_exit.md`、`early_exit_runs.json`、`early_exit_summary.json`
- 计划：`arch_test/VALIDATION_PLAN.md`

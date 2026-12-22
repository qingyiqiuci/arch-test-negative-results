# 实验 #5c（早退出补强）：batched active-only —— FLOPs 仍降，但 wall-clock 仍慢于 full（~3–4×）

> 2026-12-21。对 #5b 的后续工程验证：B=1 naive active-only 比 full 慢 3.4–4.8×；本轮把 active-only 改成 **batched**（把 batch 内所有活跃 token 展平；`einsum` 批量 attention；仅 active 做 Q/K/V/O/MLP；退出 token 只走 `proj` KV）。在已训练的 seed0/seed1 模型上验证质量，并在 B=32/64/128 下测 wall-clock。  
> 任务/模型同 #5（T=20、6 层 d96、每层 exit head）；`fork` 无关；toy proxy。

## 0. 一句话

- **正确性**：batched active-only 与 dense 仿真逐项一致（seed0: .8991/.9099/.9132；seed1: .9990/.9999/.9999；avgL 一致）。
- **FLOPs**：沿用 #5b 的 FlopCounterMode 结论（active proj@.5 为 full 的 61–68%，**−32~−39%**）；本实现 active token-layer 数不变。
- **Wall-clock（batched，1024 序列，ms/seq）**：**full 明显更快**：
  - B128：full **0.015**；dense 仿真 0.05；active **0.06** → active 比 full **慢 ~4×**；
  - B64：full 0.032；active 0.11–0.16 → 慢 ~3–4×；
  - B32：full 0.06–0.08；active 0.23–0.42 → 慢 ~3–5×。
  - **batched active-only 没有加速**；full 的 batch 化 + 融合 SDPA 在 tiny 模型上极快（0.015 ms/seq），active 的索引/展平/einsum/多层 Python 开销完全盖过 32–39% 的 FLOPs 节省。
- 结论：#5 的“是否真省算力”最终答案——**FLOPs 确实降 32–39%（理论/实测计数）；但在本 toy、本实现（B=1 与 B=32/64/128 两种 active-only）下 wall-clock 都没有省，反而更慢。** 要真提速，需要更大模型/T、专用 sparse/block kernel 或把 active-only 融进 CUDA graph/compiled kernel；本实验不能宣称已实现加速。这本身是重要负结果/工程缺陷，已记录。

## 1. 方法

- `early_exit_batched.py::forward_active_batched`：
  - 每层 `active=~exited`；`idx_flat=active.nonzero()` 得 (row,col)；`ha=h[rows,cols]` → ln1/q/k/v（只 active）；
  - 构造本层 `k_full,v_full` [B,T,H,hd]：active 填算出的 K/V；已退出填 `copy` / `proj`（把 exit hidden 用本层 k_proj/v_proj 投影）/ `zero`；
  - attention：`q` [na,H,hd] 与 `k_full[rows]` [na,T,H,hd] 做 `einsum('nhd,nthd->nht')`，按 `pos<=col` mask，softmax，`einsum('nht,nthd->nhd')`，O/MLP 只对 active；
  - `h[rows,cols]=h_new`；exit head 置信 ≥thr 的 active 退出、保存 K/V 与 exit hidden；最后一层强制退出。
  - 输入一个 batch（B 条序列）并行；折展 active 后 attention 对所有 T 个 key 计算。
- 验证：trained models `exit_active_s0.pt`、`exit_active_s1.pt`（来自 #5b）；test 2000；proj 规则；thr .5/.7/.9；与 `forward_early` dense 仿真比较 acc/easy/hard/avgL。
- 计时：`bench(model, X, n=1024, B=32/64/128, proj, thr, reps=3)`；full = `forward_full`，dense = `forward_early`，active = `forward_active_batched`；warmup 2B；CUDA sync；报 ms/seq 与 speedup。

## 2. 质量验证（test 2000，proj）

| seed | full acc | thr | batched active acc | dense 仿真 acc | active avgL | dense avgL |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | .9284 | 0.5 | .8991 | .8991 | 3.41 | 3.41 |
| 0 | .9284 | 0.7 | .9099 | .9099 | 3.44 | 3.44 |
| 0 | .9284 | 0.9 | .9132 | .9132 | 3.50 | 3.50 |
| 1 | 1.0000 | 0.5 | .9990 | .9990 | 2.91 | 2.91 |
| 1 | 1.0000 | 0.7 | .9999 | .9999 | 2.96 | 2.96 |
| 1 | 1.0000 | 0.9 | .9999 | .9999 | 3.12 | 3.12 |

→ batched active 与 dense 仿真完全一致；#5 的质量结论可直接迁移到 batched 实现。

## 3. Wall-clock（ms/seq；1024 序列，reps=3；proj 规则）

| seed | thr | B | full | dense 仿真 | **active** | active/full（慢多少） |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.5 | 32 | 0.072 | 0.206 | **0.247** | 3.4× |
| 0 | 0.5 | 64 | 0.032 | 0.102 | **0.124** | 3.9× |
| 0 | 0.5 | 128 | 0.015 | 0.051 | **0.062** | 4.1× |
| 1 | 0.5 | 32 | 0.064 | 0.196 | **0.227** | 3.5× |
| 1 | 0.5 | 64 | 0.033 | 0.101 | **0.113** | 3.4× |
| 1 | 0.5 | 128 | 0.015 | 0.049 | **0.073** | 4.9× |
| 1 | 0.9 | 64 | 0.032 | 0.103 | **0.122** | 3.8× |
| 1 | 0.9 | 128 | 0.015 | 0.050 | **0.061** | 4.1× |

（完整 2 seeds × 3 thr × 3 B 见 `early_exit_batched.json`；B32 部分点有计时噪声，但 B64/B128 趋势一致：active 慢 3–5×。）

- full 用 batch + 融合 SDPA，速度随 B 提升（0.064→0.015 ms/seq）；active 只对 active 做投影/attention，但 gather/scatter、`einsum` 的 `[na,T,H,hd]` 物化、多层 Python 调度拖累更大；在 tiny 模型（0.45M）上算子启动/内存带宽主导。
- dense 仿真也慢于 full（0.05 vs 0.015 at B128）——说明手写 mask+层循环本身就比融合 SDPA 慢；active 在 dense 基础上又加索引/分组开销。
- **没有实测加速**；不能把 FLOPs −32~−39% 说成“已省算力/已加速”。在没有更大规模或专用 kernel 前，早退出在这个 toy 上只有算法意义，工程上不划算。

## 4. 三问（#5 最终结论）

1. **旋钮**：早退阈值 + KV `proj` 规则 + active-only 实现（B=1 / batched B=32–128）。
2. **真省算力？** **FLOPs：是（−32~−39%，FlopCounterMode）；wall-clock：否（B=1 naive 慢 3.4–4.8×；batched B32–128 慢 3–5×）**。当前 tiny 模型 + PyTorch 实现下 full 反而最快。要真实提速需更大模型/更长 T（让计算主导）或专用稀疏 kernel；尚未验证。
3. **下游信息**：proj 规则下 easy 100% 保住；seed0 acc 92.84→89.91（thr.5）/−2.9pp，seed1 1.0→.999（几乎无损）；raw copy/zero 失败（hard 掉 35pp）；质量可控但阈值/难度依赖。batched active 与 dense 质量一致。

## 5. 限制与下一步

- 只 2 seeds、合成 LM、T=20、6 层 d96、0.45M 参数；只测 proj 模式（copy/zero 的 batched 版可同法实现但已知质量差）；B=32/64/128、1024 序列；未用 `torch.compile`/CUDA graph/自定义 Triton kernel；未在更大模型/T/真实 LM 上测；未计训练/显存；没有可学习 KV 投影/校准。
- 后续若要继续 #5d：优先 `torch.compile`/融合 active kernel，或把 T 拉到 256/层数 24、模型 d=512 以上再看；否则记录为“toy 上 FLOPs 降但 wall-clock 不省”的明确结论，不再投入。

## 6. 文件

- 脚本：`arch_test/early_exit_batched.py`
- 结果：`arch_test/early_exit_batched.json`、`early_exit_batched.log`
- 模型：`arch_test/exit_active_s0.pt`、`exit_active_s1.pt`
- 前序：`early_exit.md`（#5 首轮）、`early_exit_active.md`（#5b）、`early_exit_active.json`
- 计划：`arch_test/VALIDATION_PLAN.md`

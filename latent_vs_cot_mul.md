# 实验 #3（任务 2）：训练过的隐状态回灌 vs token CoT —— 多位数长乘法（进位链）

> 2026-12-21。RTX 5080 16GB。3 seeds × 2500 步；6200 训练组合 / 1000 留出组合；3 位 × 1 位长乘法。  
> 性质：小模型合成任务；不是 2 位×2 位/长链外推；不是 Qwen 训练版（Qwen 投影另见 `qwen_latent_proj.md`）；不宣称 AGI。

## 0. 一句话

3 位 × 1 位长乘法（`a∈100..999, b∈2..9`），CoT 链 `[d0,c0,d1,c1,d2,c2, c2,d2,d1,d0]`（10 tokens），**同参数量 289,162**、同主干、同数据/预算、3 seeds：
- **Token CoT**：答案（末 4 位）**100.00%**、整条 10-token 链 100%。  
- **Latent feedback 仅最终答案**：答案 **99.73±0.06%**（per-seed 99.8/99.7/99.7），但中间状态 logit-lens 仅 **17.47±1.93%** —— 它能算对，但**没沿着人类进位链**组织中间隐状态。  
- **Latent + CoT 逐步蒸馏**：答案 **99.97±0.06%**（100/99.9/100），中间状态 **99.99%**（10 步基本全对）——**精度追平 token CoT，且隐状态与可读 CoT 对齐**。  
→ 与变量追踪（#3 首轮）一起看：**“必须蒸馏才能学会”是任务依赖的**（追踪 final-only 失败；长乘法 final-only 自己学会了）。但“隐反馈可训练、可以追平 token CoT”在两任务上成立；蒸馏决定中间状态是否可读/按 CoT 对齐。

## 1. 任务与模型

- 任务：`a=100..999`, `b=2..9`；prompt `[a2,a1,a0,b,SEP]`（5 tokens）；  
  `s_j = a_j*b + carry_{j-1}`, `d_j=s_j%10`, `c_j=s_j//10` (j=0,1,2)；  
  CoT 链（10 tokens）：`[d0,c0,d1,c1,d2,c2, c2,d2,d1,d0]`；答案 = 末 4 位 `[c2,d2,d1,d0]`。  
  数据：从 7200 个 (a,b) 组合中随机留出 1000 个作 test（固定 seed 0），train=6200 组合；测试全为**未见过组合**。
- 模型：与变量追踪完全同一 `TinyLM`：2 层 causal Transformer，d=128，4 heads，d_ff=256，vocab=11（数字 0..9 + SEP），输出头 10 类；T=10；prompt 5，链长 10；max_len=32。
- Token CoT：输入 prompt+chain[:-1]（14 tokens），CE 监督全部 10 个链 token；greedy 生成 10 tokens，答案=末 4 位。
- Latent feedback：prompt → `h_0`；t=1..10：`x_t = proj(h_{t-1}) + pos(Lp+t-1) + step_emb[t]` 作为**向量**输入（不经过词表/token 查表）；推理只最后用输出头。  
  - `latent_final`：只对末 4 个答案位做 CE（前 6 步无监督）。  
  - `latent_distill`：前 6 步（d0,c0,d1,c1,d2,c2）也做 CE（CoT 蒸馏） + 末 4 位 CE，权重 1.0。
- 参数匹配：token 的 chain adapter+step_emb 与 latent 的 proj+step_emb 同形 → 均为 **289,162**（`params_match=True`）。
- 训练：2500 步，bs=256，lr 1.5e-3 cosine，warmup 200，AdamW wd=.01；3 seeds（0,1,2）。

## 2. 结果（test 1000 留出组合，3 seeds）

| 条件 | 答案 exact | 答案 digit | 中间状态准确率（前 6 步 logit-lens） | 整链 exact | 答案 NLL | 训练时间/seed |
|---|---:|---:|---:|---:|---:|---:|
| **Token CoT** | **100.00% ± 0** | 100.00% | 100.00% | 100.00% | — | 15.7 s |
| **Latent final-only** | **99.73% ± 0.06** | 99.93% | **17.47% ± 1.93** | — | 0.0036 | 122.3 s |
| **Latent + CoT distill** | **99.97% ± 0.06** | 99.99% | **99.99%** | — | 0.0001 | 104.8 s |

- final-only per-seed 答案：99.8 / 99.7 / 99.7%；distill：100 / 99.9 / 100%；token：100/100/100。
- distill 每步准确率：3 seeds 中几乎每步 1.000（仅 seed1 第 8 步 .999，seed2 第 5 步 .999）。
- 训练墙钟：token 15.7s；latent final 122.3s（~7.8×）；latent distill 104.8s（~6.7×）——T=10 串行反传比追踪的 T=5 更贵。
- **关键差异**：在长乘法上，仅最终答案训练的 latent 也有 99.73% 准确率——它学出了**不同于人类进位链**的内部算法（中间 logit-lens 只有 17.5%）；加蒸馏后隐状态才沿人类链对齐（99.99%）。  
- 对照变量追踪（`latent_vs_cot.md`）：final-only 只有 21.17%（chance 14.3%），必须蒸馏；说明**蒸馏的必要性取决于任务结构**（2 寄存器随机追踪 vs 固定乘法表/进位结构）。

## 3. 算力：tiny 实际 vs Qwen 规模解析

**tiny 实际（公式见 `latent_vs_cot.py::flops_report`，KV-cache 推理）**

| | token CoT | latent feedback | 比 |
|---|---:|---:|---:|
| FLOPs / 样本 | 7.66 M | 8.19 M | **1.070×（latent +7.0%）** |

- 同前：tiny 词表只有 10 类，输出头每步 ~2.6k FLOPs，而 proj 每步 ~32.8k；latent 还多一个反馈步（T=10 vs token T-1=9 步）→ **toy 里 latent 不省算力**。它只证明“精度可追平”。

**Qwen2.5-0.5B 规模解析**（24 层, d=896, V=151936; per-token layer 29.81888 MFLOPs, lm_head 272.269312 MFLOPs, proj 1.605632 MFLOPs；T=10；非实测）

| prompt 长度 | token CoT GFLOPs | latent GFLOPs | latent/token | 省 |
|---|---:|---:|---:|---:|
| **5（本题实际）** | 3.155 | 0.736 | 0.233 | **76.7%** |
| 16 | 3.483 | 1.064 | 0.305 | **69.5%** |
| 50 | 4.496 | 2.077 | 0.462 | **53.8%** |

- 节省来源：token CoT 生成 10 个链 token → **10 次 lm_head**（272M/次）；latent 仅最终头 1 次（+ 每步 proj 1.6M），且 prompt 仅 5 tokens，摊薄少。  
- **是解析估计**，不是训练过的 Qwen 实测；Qwen 训练版本轮另做了**一步投影蒸馏**（见 `qwen_latent_proj.md`），尚未做端到端隐反馈 BPTT 或实测 FLOPs。

## 4. 三问

1. **旋钮**：反馈路径（token vs 隐向量）+ 是否用中途 CoT 蒸馏；参数/主干/数据/预算匹配。
2. **真省算力？** 精度上追平（99.97 vs 100%）；tiny 实际 **不省**（+7.0%）；Qwen 规模解析省 **53.8–76.7%**（长链+大词表下跳过多次 lm_head），但 **训练更贵**（6.7–7.8× 墙钟，串行 BPTT）；所以是“推理潜在省算力、训练成本转移”。
3. **下游信息**：distill 版每步 logit-lens 99.99% → 中间进位/数字都可从隐状态读出；答案 99.97%；但只测了 3 位×1 位、单任务、留出组合，不做长链/2位×2位外推。

## 5. 限制

- 只 3 位×1 位；7200 个组合，train 6200 / test 1000；模型 289k 参数，**不能排除部分记忆**（test 是未见过组合，但组合空间小；没有控制“训练集内 vs 外”的差异基线）。  
- 只 T=10 固定链；无更长/更短、无 2 位×2 位、无多位数乘法。
- final-only 学出非人类链，不能从中间 logit-lens 判断其内部算法；只有蒸馏版与人类 CoT 对齐。  
- 只 gold CoT 蒸馏；未测噪声/错误 CoT；未测 self-generated CoT。  
- Qwen 规模算力为解析估计；Qwen 训练版是**一步投影**（`qwen_latent_proj.md`），不是端到端 BPTT；tiny 成功不等于 Qwen 端到端成功。
- 任务答案窄、单一分布；无长度外推；3 seeds；不宣称 AGI。

## 6. 文件

- 脚本：`arch_test/latent_vs_cot_mul.py`，聚合 `arch_test/analyze_latent_mul.py`
- 原始：`arch_test/mul3x1_seed{0,1,2}.json`、`mul3x1_seed*.log`；pilot `mul3x1_pilot.json/.log`
- 聚合：`arch_test/latent_vs_cot_mul_summary.json`、`arch_test/mul_summary.txt`
- 前一任务：`arch_test/latent_vs_cot.md`；Qwen 投影：`arch_test/qwen_latent_proj.md`；计划：`arch_test/VALIDATION_PLAN.md`

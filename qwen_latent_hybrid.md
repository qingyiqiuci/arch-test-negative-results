# 实验 #3b（Qwen 隐反馈补强）：latent–token 混合读出 + full-chain BPTT

> 2026-12-22。对 #3 Qwen 端“纯隐反馈 17/30 追不平 token 25/30”的进一步定位。  
> 前置：raw 隐反馈 0/30；token/soft 25/30；一步 P（teacher hidden→embedding）17/30；DAgger P 17→17→16；短段 BPTT（chunk4–8）≤17；P+LoRA 短段 BPTT ≤17。  
> 本轮两个实验：(A) **推理时**把 `P(h)` 与下一 token 的离散 embedding `W[argmax]` 做混合/残差；(B) **full-chain BPTT**：从 prompt 起整条 CoT 隐反馈，CE 穿过 Qwen 反传到 P。  
> toy/small pilot；不宣称 AGI。

## 0. 一句话

- **混合读出（推理时，30 test）**：
  - token（纯离散）**25/30**；soft **25/30**；纯 proj `P(h)` **17/30**。
  - `blend`: `α·W[argmax] + (1-α)·P(h)`：α=.25 → **23/30**；α=.5 → **24/30**；α=.75 → **24/30**。
  - `resid`: `W[argmax] + β·P(h)`：β=.25 → **24/30**；β=.5 → 22/30；β=1.0 → 20/30。
  - **只加 25% 离散 token 锚点，就把 17 提到 23；50% 锚点 24；仍未超过纯 token 25。**
  - **初版说法“P(h) 保留了大部分信息”过头了**：需要对照（见 §6）才能归因。加入 wrong-token / zero-P / noise-P 对照后：在 α=.25 的**低 token 锚点**区，P 确实不可替代（zero/noise/wrong token 都崩）；但单独放大 token embedding（zeroP α=.75=25/30）也能达到 token 水平 → **不能由 23–24 推出“P 是主要信息载体”**。更准确：**正确 token 锚点是必要条件；P 在低锚点下携带任务相关信息；hybrid 不是纯 latent、也没有省 token 解码/算力**。纯 latent 仍未追平 token。
- **full-chain BPTT（P-only，从 prompt 起 24 步隐反馈，CE 穿 Qwen，60 步，lr2e-5）**：17 → **15/30**（step20/40/60 均 15/30）→ **更差**；全长 BPTT 也没救回纯 P。  
- 结论：#3 的 Qwen 端**纯隐反馈仍是未解缺陷**；目前最好的“隐状态信息”证据是 **hybrid 23–24/30**（≈ token 25），但纯 P 17/30。可把 Qwen 级纯 latent 记为**明确阻塞/需换接口或架构**，同时保留 hybrid 作为“少 token 锚点 + 连续 latent”的可行折中。

## 1. 方法 A：latent–token hybrid（`qwen_latent_hybrid.py`）

- 复用 Qwen2.5-0.5B + MAWPS full LoRA（SFT checkpoint）、自定义 KV-cache 循环（与 token 25/30、P 17/30 一致）；30 test（seed 0，长度 10–40）。
- 每一步：
  - 当前 logits → `nxt = argmax`；预算 `P(h_post)`（float d=896）与 `Wf[nxt]`（float 目标 token embedding）；
  - 构造下一输入向量 `e`，cast bf16，作为 `inputs_embeds` 送入 Qwen（1 token cache）：
    - `token`: `e = W[nxt]`；`proj`: `e = P(h)`；`soft`: `e = softmax(logits) @ W`；
    - `blend(α)`: `e = α·W[nxt] + (1−α)·P(h)`；
    - `resid(β)`: `e = W[nxt] + β·P(h)`。
  - 直到 EOS 或 max_new=56；`is_correct` 与 #3 相同。
- P 用 `qwen_latent_proj.pt`（teacher-forced MSE 训练，val cos .9888）；注意 **没有用 hybrid 目标重新训练 P**（纯推理读出分析）。

### 结果（30 test；括号为较纯 P 17/30 的变化）

| 方案 | 正确 | acc |
|---|---:|---:|
| token（纯离散） | **25/30** | .833 |
| soft（零训练 soft token） | **25/30** | .833 |
| proj（纯 P(h)） | **17/30** | .567 |
| blend α=.25（25% token + 75% P） | **23/30** | .767（+6） |
| blend α=.5 | **24/30** | .800（+7） |
| blend α=.75 | **24/30** | .800（+7） |
| resid β=.25（token + .25 P） | **24/30** | .800（+7） |
| resid β=.5 | 22/30 | .733（+5） |
| resid β=1.0 | 20/30 | .667（+3） |

- **单调趋势**：token 权重越高，准确率越接近 25；但即使 25% token +75% P 也有 23，说明 P 不是“没有信息”，而是**纯 P 的读出/对齐不够**。
- 未测：hybrid 在 120 题子集、不同 P（DAgger/其他 seed）、用 hybrid 目标训练 P、在 hybrid 中加 norm/尺度/温度；因此 23–24 是单 30 题 pilot，不能当 Qwen 端最终精度。

## 2. 方法 B：full-chain BPTT（`qwen_latent_bptt.py` 新设置）

- 从 **prompt** 起，不喂任何 gold CoT token：`h_0`（prompt 末尾）→ `P(h_0)` → Qwen（cache）→ `h_1` → …，最多 24 步（`--chunk 24 --s0_prob 1.0`）；每步 CE 监督下一 gold token，MSE(P(h_j), embed(gold_j)) 正则（mse_w=.5）；反向穿过全部步到 P；Qwen/LoRA 冻结，只训 P。
- 60 步，每步 2 chunks（bs 2），lr=2e-5 cosine，clip 1.0；每 20 步评 30 test；用 `qwen_latent_bptt.py`（逐步累加 cache 图；smoke 验证无 OOM）。
- 结果：START 17/30 → step20 **15/30** → step40 **15/30** → step60 **15/30**（CE 已≈0，MSE≈8e-6，P 几乎没大变）。→ **full-chain BPTT 也把 17 拉低到 15；没有改善。**
- 可能原因：gold prompt 下 CE 已≈0 → 梯度信号弱；P 误差/读出对齐问题不是 BPTT 能解决的；或 lr/步数/目标设计仍不合适（只试了 1 组超参）。

## 3. 三问

1. **旋钮**：推理时 latent 与离散 token embedding 的混合比例 α/β（读出/输入锚点）；以及 full-chain BPTT 的训练视野（短段→全长）。
2. **真省算力？** 未测加速；hybrid 仍每步喂 896 维连续向量，与纯 latent 推理成本相同（不省算力）。full-chain BPTT 训练成本更高（60 步约 5 分钟，固定 2 chunks/步）。
3. **下游信息**：hybrid 表明 P(h) 携带足够信息（23–24/30，仅 25–50% token 锚点）；纯 P 的 17/30 是**读出对齐/累积误差**问题；full-chain BPTT 没提升下游信息（15/30）。剩余错误仍需按题分析（除法等）。

## 4. 限制与下一步

- 仅 30 test、单 P/单 seed/单 checkpoint；hybrid 只在推理时改读出、未训练 P；full-chain BPTT 只试 1 组超参（lr 2e-5、60 步、chunk24、mse_w .5）；未试 P+LoRA 的 full-chain、更大 batch/更长步、错误前缀课程。
- **建议的下一步**：
  1. 用 hybrid 目标/读出训练 P（或把 `W[argmax]` 作为残差 anchor 参与训练），在 120 子集验证；看能否在 **少 token 锚点**下达到/超过 25。
  2. 若要纯 latent：试“双流/门控”接口（P(h) 与 token anchor 的可学习混合）、不同 P 结构、对 P 输出做 norm/尺度约束；或接受 **Qwen 级纯 latent 阻塞**（tiny 成功不能迁移）。
  3. 把 Qwen 级结论写进计划为“明确未解（hybrid 折中 23–24/30）”，不再无限投入纯 BPTT。

## 6. 补充（19:10 更新）：120 题 test + 关键对照 —— 修正“P 保留大部分信息”的归因

### 6.1 120 题随机 test 子集（同一 SFT base 的 120 行；与 #7b 同子集）

| 方案 | 正确/120 | acc |
|---|---:|---:|
| token（纯离散） | **85/120** | 70.83% |
| proj（纯 P(h)） | 67/120 | 55.83% |
| blend α=.25 | 82/120 | 68.33% |
| blend α=.5 | 83/120 | 69.17% |
| residual β=.25（token + .25 P） | **85/120** | 70.83% |

- 120 题上同样：proj 远低于 token（−15pp）；hybrid 恢复到接近 token（−2.5~0pp）。**resid β=.25 与 token 打平（85/120）**；但仍是“token 锚点 + 一点 P”，不是纯 latent，也未超过 token。

### 6.2 关键对照（30 test；α 为 token 权重）

| 方案 | 正确 | 说明 |
|---|---:|---|
| blend α=.25（真 token + P） | **23/30** | 基准 hybrid |
| **blend_wrong α=.25**（用 top-2 错 token 代替 argmax） | **10/30** | 正确 token 锚点重要 |
| **blend_wrong α=.5** | **0/30** | 错 token 权重越大越崩 |
| resid_wrong β=.25（top-2 token + .25P） | 0/30 | — |
| **zeroP α=.25**（无 P；e=.25·W[tok]） | **0/30** | α=.25 时无 P → 崩；P 在该区不可替代 |
| zeroP α=.5（e=.5·W[tok]） | **20/30** | 单靠放大 token embedding 就能到 20 |
| **zeroP α=.75**（e=.75·W[tok]） | **25/30** | 只靠 token embedding（无 P）也能到 token 水平 |
| noiseP α=.25（e=.25·tok + .75·噪声，匹配 norm） | 0/30 | 不是“norm 匹配”就够 |
| noiseP α=.5 | 4/30 | — |
| noise_only（纯噪声） | 0/30 | — |

- **结论修正**：
  1. 在 α=.25 低锚点区，**P(h) 携带任务相关信息、不可被 zero/noise 替代**（0/30 vs 23/30）；正确 token 锚点也不可缺（wrong tok 10/30）。所以“涨分全是 token 带来的”不成立。
  2. 但 **zeroP α=.75=25/30** 表明：把正确 token embedding 单独放大到 0.75 也能达到 token 水平；hybrid 23–24 并不证明“P 是主要信息载体”，也不能说明 hybrid 优于 token。
  3. **hybrid 每步仍需 argmax token 解码** → 没有省 token/没有“推理更便宜”；它只是诊断/折中，不是纯隐反馈的胜利。
- 未做：120 题上的全部 controls（只做了 30 题）；α 只扫 .25/.5/.75；wrong token 只用 top-2/prev；未训 hybrid 目标 P；未测不同 P/seed。

## 5. 文件

- 脚本：`arch_test/qwen_latent_hybrid.py`、`arch_test/qwen_latent_bptt.py`（新 full-chain 设置）
- 结果：`arch_test/qwen_latent_hybrid.json/.log`；`qwen_latent_hybrid_120.json/.log`（120 题）；`qwen_latent_hybrid_controls.json/.log`（对照）；`qwen_latent_fullbptt.json/.log`；smoke：`qwen_latent_fullbptt_smoke.*`。**`qwen_latent_fullbptt.pt` 未保存在归档中**（目录实测无 `*bptt*.pt`；只保留 JSON/log 指标）。
- 前序：`qwen_latent_proj.md`、`qwen_latent_dagger.md`、`qwen_latent_bptt.md`
- 计划：`arch_test/VALIDATION_PLAN.md`

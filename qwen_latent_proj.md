# 实验 #3（Qwen 训练版首步）：训练投影 `P(h)→input embedding` 的隐反馈

> 2026-12-21。Qwen2.5-0.5B-Instruct + MAWPS full LoRA（`ckpt_QM8_MAWPS_full_s0`）；30 道 test 题与零训练实验 `latent_feedback.md` 完全相同（seed 0 选行）。  
> 性质：**一步投影蒸馏**（不穿过 Qwen 的 BPTT）；不是端到端递归微调；不宣称 AGI。

## 0. 一句话

零训练直接回灌 raw h：**0/30、尾部单 token 复读**（`latent_feedback.md`）。本轮只训练一个轻量投影 `P: h_post → input embedding`（LayerNorm + MLP，~0.9M 参数；Qwen 主干与 MAWPS LoRA 冻结），从 1074 条 MAWPS **train** 的金标 CoT 隐状态蒸馏（19340 个 teacher-forcing 对），然后在同样的 30 道 test 上做**递归隐反馈**：
- **17/30 正确（56.7%）**；raw h 0/30；token/soft 对照 25/30（83.3%）。
- 输出恢复为**完整、可读的 CoT**：30/30 有 `####`，22/30 有可解析算术行，top1p .963，entropy .115 nats，立即重复率 4.98%，最长同 token run 5，非 ASCII 0%（raw h 是 60.3%、run 42）。
- 但 25 道 token 做对的题里**仍丢 9 道**（只修回 1 道 token 错的 266；4 道两者都错：63,101,256,488）。错误多为除法/乘法中的算术漂移（如 `69/4 = 64.5`、`196/31 = 1`、`253/26 = 2/1`），即 **一步重建近乎完美（val cos .9888、MSE 6.6e-6、norm ratio .998）但递归 rollout 有 exposure bias/漂移**。
- → 训练后的隐反馈**能把“胡话”修回“连贯 CoT + 56.7% 正确”**，证明不是“隐反馈必然不可用”；但只做一步投影蒸馏还**追不平 token CoT**。下一步要加**递归/ scheduled sampling / 截断 BPTT** 微调（或训练中把 P 的输入换成自己的隐状态）。

## 1. 设置

- 模型/适配器：同 `latent_feedback.md`：bf16 Qwen2.5-0.5B + full LoRA r32/α64；`L.load_model(...)` 336 张量全部匹配；`m.eval()`，冻结。
- 数据：`data/real/calc_mawps.json` train 1074 条（经 `len(p)≤64, len(t)≤64` 过滤；全部 1074 保留）；test 30 条用 `select_rows` 同 seed 0 选出的那 30 条（索引 [41,63,...516]）。
- 蒸馏对（teacher forcing，**无 Qwen BPTT**）：
  - 输入 `prompt + gold_chain[:-1]`；取 `out.hidden_states[-1]`（post final RMSNorm）在预测每个 gold CoT token 的位置。
  - 对 j=0..L_t-2：`H_j` = 预测 token `t_j` 的 hidden；目标 `T_j = embed(t_j)`。
  - 共 **19340 对**（1074 行）；按行 90/10 划分（17438 train pairs / 1992 val pairs）。
  - 直觉：若 `P(h_j) ≈ embed(t_j)`，则在递归推理时把 `P(h_j)` 作为下一步输入，模仿“喂入当前预测 token 的 embedding”；但推理时不经过词表，只把 `P(h)` 作为 `inputs_embeds`。
- 投影 `P`：`LayerNorm(896) → Linear(896,512) → GELU → Linear(512,896)`（~0.92M 参数；仅此模块可训练）。训练 2500 步，bs=1024，lr 1e-3 cosine，AdamW wd=1e-4，3.4s 训练（GPU）；特征提取 56.3s；推理 30 题 32.0s。
- 推理：prompt 前向 → `h_post` → logits 取 argmax（只为观测/解码）→ 若未 EOS，则 `e = P(h_post)` 作为下一步 `inputs_embeds`（bf16）→ 更新 KV cache → 新 `h_post` → …；max_new=56，EOS 停止。**推理期不把任何 token embedding 喂回**。
- 评测：与 `latent_feedback.py` 相同（`Runner._summarize_row`/`parse_lines`）；比较对象 `token_feedback` 25/30、`soft_embed_full` 25/30、`raw_postnorm_h` 0/30。

## 2. 结果

### 2.1 一步重建（teacher-forced hidden → target embedding）

| 集合 | MSE | cosine | pred norm mean | target norm mean | norm ratio | 对数 |
|---|---:|---:|---:|---:|---:|---:|
| train | 4.85e-6 | .9917 | .5296 | .5295 | 1.0003 | 17438 |
| **val** | **6.58e-6** | **.9888** | .5268 | .5278 | **.9980** | 1992 |

→ P 在 teacher 隐状态上几乎完美重建目标 token embedding（cos .989、范数 1.00×）；问题不在投影容量，而在**递归输入分布漂移**。

### 2.2 递归隐反馈（30 test 题）

| 条件 | 正确 | top1p | 熵(nats) | 立即重复率 | 最长同 token run | 含`=`行 | 含`####`行 | 可解析行 | 非ASCII |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| token feedback（基线） | **25/30** | .979 | .061 | 2.4% | 4 | 30 | 30 | 20 | 0% |
| raw post-norm h（零训练） | **0/30** | .244 | 4.387 | 85.7% | 42 | 6 | 0 | 0 | 60.3% |
| soft embed full（基线） | **25/30** | .974 | .073 | 2.5% | 4 | 30 | 30 | 20 | 0% |
| **learned proj（本轮）** | **17/30** | **.963** | **.115** | **4.98%** | **5** | **30** | **30** | **22** | **0%** |

- 逐题对照 token：both correct **16**；token 对/proj 错 **9**（223,265,317,338,414,453,483,497,516）；proj 对/token 错 **1**（266）；both bad **4**（63,101,256,488）；30 题中 **14 题文本与 token 完全相同**。
- 输出不是“胡话”：绝大多数行为是完整 CoT，但在**算术/除法**上比 token 更易错。例子：
  - `69 / 4 = 64.5\n#### 64.5`（proj 错；token: `69/4=around 16.75` 对）
  - `196 / 31 = 1\n/####...`（proj 错；token 对）
  - `253 / 26 = 2\n1#### 8`（proj 错；token 对）
  - `133 / 2 = 66./#### 665`（proj 错；token 对）
  - 266（proj 对，token 错）：`76 / 14 = 5\n/7 = around 1..285299\n#### 38/7`（gold 38/7，ok=True）。
- 有一个题 `answered` 为 29/30（但 30/30 有 ####/=）；`parseable 22` 高于 token 20（部分分数题被 proj 写成可解析的数值），但 correctness 仍低。
- 结论：**投影蒸馏把零训练的 0/30 救到 17/30，且输出连贯；但 loss 9/25 token 正确题，原因是 exposure bias**：P 在 teacher hidden 上 cos .989，但自己的 `P(h)` 逐步偏离 embedding 流形，误差累积，尤其在多步除法/分数题上。

## 3. 三问

1. **旋钮**：训练一个 `h→input embedding` 投影（~0.92M 参数）+ 用 gold CoT 隐状态做一步蒸馏；Qwen 主干/LoRA 冻结；推理不经过词表。对照 token feedback/soft embed/raw h。
2. **省算力？** 推理时仍每步跑完整 0.5B 主干（和 token feedback 一样），但每步**跳过 lm_head（~272M FLOPs）**，用 0.92M 的 P 前向（~1.8M FLOPs）替代；按 #3 分析约省 27%+（取决于链长/prompt），但本轮**未实测 Qwen FLOPs**；训练 P 本身很便宜（特征提取 56s + 3.4s 训练），但若要递归微调会更贵。当前 17/30 < 25/30，**精度未达标**。
3. **下游信息**：P 的 teacher 重建 cos .989、范数 1.0×，信息在 hidden 中存在且可映射；递归后能生成完整 CoT（30/30 `####`），但 9 道原正确题丢失 → 递归稳定性是当前瓶颈；没有测不同随机种子/投影结构/训练规模。

## 4. 限制与下一步

- **一步投影 ≠ 递归训练**：训练时 h 来自 gold token 前缀（on-manifold），推理时 h 来自自己的 `P(h)`（off-manifold）；暴露偏差未训练。下一步：
  a. **scheduled sampling / 短段截断 BPTT**：在 Qwen 上 unroll 4–8 步隐反馈，用 gold/自身混合输入预测 gold token，微调 P（可只反传到 P，冻结 Qwen）；  
  b. 或在 P 输入加 **EMA/归一化/teacher hidden 混合**，缓解漂移；  
  c. 试 **mean/soft embedding 初始化 P**（P 初值设成 identity 或 mean embed），让初始隐反馈接近 on-manifold；  
  d. 测多 seed、多种子选择（30 题只一个固定 seed；本轮只 1 个 P seed）。
- 只 1 个投影结构（LayerNorm+MLP 512）；未扫 hidden 大小/linear/dropout；30 题小样本；单数据集 MAWPS；max_new 56；greedy；无 RL。
- Qwen 训练/推理框架仍是 LoRA + 冻结 base；未做 full-FT。
- 计算/性能未做墙钟对照表（token vs proj 的生成时间相近，因为都逐步 forward 0.5B；只省 lm_head）；Qwen 级 FLOPs 未实测。
- 与 tiny 实验（`latent_vs_cot.md`, `latent_vs_cot_mul.md`）的对照：tiny 中 100% 追平且 Qwen 规模解析省 35–77%；Qwen 上实际 17/30 vs 25/30 → **从 toy 到真实模型仍有递归训练差距**；不要把小模型结果直接当 Qwen 结果。

## 5. 文件

- 脚本：`arch_test/qwen_latent_proj.py`
- 训练+评测 JSON：`arch_test/qwen_latent_proj.json`；投影权重：`arch_test/qwen_latent_proj.pt`（3.7 MB；诊断用，勿当 checkpoint 结论）
- 日志：`arch_test/qwen_latent_proj.log`（完整）、`arch_test/qwen_latent_proj_eval.log`（skip_train 复核）
- 零训练前置：`arch_test/latent_feedback.md` / `latent_feedback.json`
- 计划：`arch_test/VALIDATION_PLAN.md`；同任务 tiny 报告：`latent_vs_cot.md`, `latent_vs_cot_mul.md`

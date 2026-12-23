# 实验 #6c：压缩前端收口（强 perceiver / JEPA-v2 / 实测 FLOPs 与 wall-clock / 3-hop 泛化）

> 状态：**完成（2026-12-22 23:11）**：Part A/B/D 正式训练（33 runs，3 seeds）+ Part C 独占 GPU 正式计时已完成；结果见 §4，结论见 §5。预注册写入 22:16（早于任何正式运行）；smoke 22:18；正式训练 22:21–23:09；独占计时 23:11。  
> 任务：合成查表（8 项 key→value 表 + query + SEP = 18 tokens）；固定 4 层 causal Transformer 主干（d=128，4 heads，d_ff=256，+CLS）；压缩比 c=6（M=3）与 c=9（M=2）；3 seeds。  
> 性质：toy proxy；JEPA-v2 是**受控代理**（EMA target + 多块 mask + 更深 predictor），不是完整 I-JEPA / 真实 teacher / 多模态前端；不宣称 AGI。  
> 本轮只新建文件：`jepa_v2.py`、`jepa_cost.py`、`jepa_v2.md` 及 `jepa_v2_*` / `jepa_cost*` 产物；未修改任何已有文件。
>
> **Round-25 扩展（2026-12-23）见 [`jepa_v3.md`](jepa_v3.md)**：perceiver3 深度、原 perceiver 同脚本复现、values4/predictor/pre 步数归因、JEPA c9、3-hop 原 perceiver 与 4800 步延长、纯训练峰值显存修正（`jepa_mem.py`）、成本摊销。本文件 §4–§5 的 33-run 核心结论不变。

---

## 0. 预注册（正式运行前写入；判据先于结果）

### 0.1 要回答的 4 个问题（对应 #6/#6b 的明确未做项）

1. **更强 perceiver**：把 perceiver 从 1 层 cross-attn、无 FFN/self-attn 扩成多层（cross-attn + self-attn + FFN、pre-LN residual、4 heads），在**与 #6b sup_long 严格相同的 3600 步预算**下，c6 能否追平 learned 6×？c9 能否提升？
2. **更接近 JEPA 的预训练**：EMA target（stop-grad）+ **多块 span mask** + 更深 predictor，预训练 **1500→3000 步**，再微调 1800 步（并测 frozen）；与 **同 step 的 sup_long**、**同 ft 步数的 sup_short**、**同总训练 FLOPs 的 sup_matched** 对比。明确说明 pre+ft 与 sup_long 的预算是否对齐。
3. **实测成本**：用 `FlopCounterMode` 测 c1 none / learned c6 / perceiver c6,c9（及 perceiver2 c6,c9）的端到端与仅前端每 seq FLOPs；用 interleaved CUDA events + `time.perf_counter` 测 B=1/32/128 的端到端与仅前端 ms/seq；报参数量、峰值显存。
4. **更难任务**：3-hop `v[v[v[q]]]`（同 18-token 格式、8 类、chance 12.5%）上，c6 的结论是否仍成立。

### 0.2 固定协议（所有条件一致）

- 数据：8 对 key→value，`x=[0,v0,1,v1,…,7,v7,q,SEP]`；2-hop 目标 `v[v[q]]`；30k train（seed 101）/ 3k test（seed 202）。3-hop 目标 `v[v[v[q]]]`（同表、同 q）。
- 主干：`CompressionModel` 的 4 层 pre-LN causal Transformer（d=128，4 heads，d_ff=256，RMSNorm，+CLS，pos_comp）；除压缩前端外所有条件共用同一主干与 head（约 0.53M 参数）。`vocab=10`（0..7 键/值，8=SEP，9=MASK，与 #6b 一致）。
- 训练：bs=128，AdamW lr=1.2e-3 → cosine → 1e-4，warmup=100，wd=0.01，grad clip=1.0；seeds 0/1/2；3000/3600 步均指**有监督步数**，除非明确标为 pre/frozen。
- 指标：test accuracy（主）、test CE loss；trainable/total params；训练时间；峰值显存；固定步数（300,600,…,）的 test acc 轨迹（`eval_history`）。
- 数据、模型初始化、batch 顺序均由 seed 决定；不根据 test 调参；所有预注册条件无论正负都报告。

### 0.3 条件与预算

**Part A — 强 perceiver（2-hop；3600 步有监督；3 seeds）**

| 条件 | 说明 | 预算 |
|---|---|---|
| `perceiver`（原版） | 1 层 cross-attn，无 self-attn/FFN；即 #6b sup_long 的同一实现 | 3600 步 |
| `perceiver2`（本轮新） | 2 层；每层 cross-attn（M latents ← 18 tokens）+ self-attn（latents 之间）+ FFN（d→256→d），全部 pre-LN residual，4 heads；queries 可学；final LayerNorm | 3600 步 |
| `perceiver3`（可选，深度消融） | 同 perceiver2 但 3 层 | 3600 步 |
| `learned` | 每块 c 个 token 拼接 → Linear(c·d→d)，#6 的强基线 | 3600 步 |

> 原 perceiver 3600 步基线已有 #6b `sup_long`（同代码、同数据、同 seeds、同超参、同 3600 步）：c6 **.861±.194**（seeds .638/.996/.949），c9 **.477±.011**（seeds .468/.490/.474）。本轮**优先复用**它作为原 perceiver 基线；若时间允许，用本脚本重跑原 perceiver 作同脚本复现核对（记为 exploratory，不改变判据）。

**Part B — JEPA-v2（perceiver2；2-hop；3 seeds）**

- 预训练（label-free，只用 train 输入 X）：3000 步；EMA target compressor 看**完整输入**得 `z_t`（stop-grad，decay 0.99，每步更新）；online compressor 看**masked 输入**得 `z_m`；`DeepPredictor(z_m)` 预测 `z_t`（M 个位置全预测）；loss=MSE；AdamW pre_lr=1.2e-3 cosine，warmup=100，wd=0.01，clip=1.0。
- Mask：`span`——每样本 2 个互不重叠的连续块，每块长度 ∈{2,3,4}，只从 16 个 table token（key/value 槽）中选；query 与 SEP 永不 mask；512 个 pattern 的 bank 均匀采样。实测平均 mask **5.91/16** tokens（#6b 是固定 4 个 value token，单块）。
- Predictor：`DeepPredictor`——M 个可学 mask token + M 个 context latents 拼接（2M tokens）过 2 层 pre-LN Transformer block（self-attn + FFN，d_ff=256，4 heads），取 mask token 输出经 LN+Linear 预测 `z_t`；参数量 282,880（#6b predictor 是 1 层 cross-attn + MLP）。
- 下游：`jepa_ft` = 预训练后 **全部参数** 有监督微调 1800 步；`jepa_frozen` = 冻结压缩器（emb、pos_orig、queries、cross/self/FFN、final_ln），只训主干+head 1800 步。
- 对照：
  - `sup_short`：从零有监督 1800 步（与 ft 步数相同）。
  - `sup_long`：从零有监督 3600 步（= Part A 的 perceiver2 3600；同 step 对照）。
  - `sup_matched`：从零有监督，步数由**实测总训练 FLOPs**匹配 `jepa_ft`：`steps = round((3000·F_pre + 1800·F_sup)/F_sup)`，其中 `F_sup`/`F_pre` 为 `FlopCounterMode` 实测的 B=128 单步 forward+backward matmul+SDPA FLOPs（见 §2.3/§4.3）。c6 预计 **4887 步**，c9 预计 **4832 步**。
  - `jepa_values4_ft`（可选消融）：把 mask 换回 #6b 的 `values4`（固定 4 个 value 槽、共 70 patterns），其余同 JEPA-v2（3000 pre + 1800 ft，perceiver2），用于分离“多块 span mask”的贡献。

**Part D — 3-hop（更难任务；3 seeds）**

- 目标 `v[v[v[q]]]`；同 18-token 格式；chance 12.5%；3000 步有监督（见 §0.7 的预算说明）。
- 条件：`none`（c=1，M=18）、`learned`（c=6）、`perceiver2`（c=6）；可选 `perceiver`（c=6）。

**Part C — 成本（1 个 seed 的权重；与 3-seed 准确率无关）**

- 变体：`none` c1、`learned` c6/c9、`perceiver` c6/c9、`perceiver2` c6/c9。
- FLOPs：`FlopCounterMode`，eval + 无 backward，B=16 计数后除以 16 得每 seq；分别测 **front-end only**（到 M latents 为止）、**backbone+head**、**端到端**；同时测直接 `model(x)` 以核对。计数范围 = matmul/addmm/bmm + SDPA forward；**不含** elementwise、LayerNorm、softmax、embedding lookup、CE。
- 时延：B=1/32/128；每变体 warmup 后，以 **7 轮**交错（每轮按固定种子洗牌变体顺序）测端到端与仅前端；CUDA events 计时 + `perf_counter` wall 计时；报每轮中位数与全部轮次。权重：若存在本轮 seed0 checkpoint 则加载，否则固定 seed0 随机初始化（注明）。
- 显存：B=128 推理 `torch.cuda.max_memory_allocated`；参数量分 front-end / backbone+head。

### 0.4 判据（先写定；主判据用 3-seed 均值）

**A. 强 perceiver**

- **A1（c6 追平 learned）**：`mean(acc_perceiver2_c6_3600) ≥ mean(acc_learned_c6_3600) − 0.01` **且** `≥ 0.98` → 判定“多层 perceiver 在 c6 追平 learned 6×”。否则“未追平”。
- **A2（c9 提升）**：`mean(acc_perceiver2_c9_3600) − mean(acc_perceiver_c9_3600) ≥ +0.05`（绝对百分点；原 perceiver 基线取 #6b sup_long 的 .477±.011，或本轮重跑值）→ 判定“多层/self-attn/FFN 明显提升 c9”。另报 `mean(acc_perceiver2_c9) ≥ mean(acc_learned_c9) − 0.05` 是否“c9 接近 learned”。
- **A3（深度，exploratory）**：`perceiver3 c9 − perceiver2 c9 ≥ +0.03` → “更深有额外收益”；否则“未观察到单调深度收益（2 层已够/更深无益）”。不作 go/no-go。

**B. JEPA-v2（c6 为主判据；c9 为 secondary，若运行）**

- **B1（vs 同 step 有监督）**：`mean(jepa_ft) − mean(sup_long_3600) ≥ +0.02` → “JEPA 超过同 step 有监督”；`|diff| ≤ 0.02` → “持平”；`≤ −0.02` → “未超过”。
- **B2（vs 同计算预算有监督）**：`mean(jepa_ft) − mean(sup_matched) ≥ +0.02` → “JEPA 超过同总训练 FLOPs 的 supervised”；`|diff| ≤ 0.02` → “持平”；`≤ −0.02` → “未超过”。
- **B3（vs 同 ft 步数）**：`mean(jepa_ft) − mean(sup_short_1800) ≥ +0.02` → “预训练对微调有正帮助”；`|diff| ≤ 0.02` → “持平”；`≤ −0.02` → “预训练有负作用/无帮助”。
- **B4（frozen）**：`mean(jepa_frozen c6) ≥ 0.80` → “预训练 latent 保留了可被新主干利用的任务信息”；`0.60–0.80` → “弱保留”；`<0.60` → “冻结压缩器不可用”（#6b frozen 为 .357/.381）。
- **B5（c9，secondary）**：同 B1–B4 的差值方向/幅度，描述性报告；不单独作为 go/no-go。
- **B6（mask 消融，secondary）**：`mean(jepa_ft span) − mean(jepa_values4_ft) ≥ +0.02` → “多块 span mask 有正贡献”；`|diff| ≤ 0.02` → “未观察到贡献”；`≤ −0.02` → “span 更差”。
- **饱和规则（预先约定）**：若 `mean(sup_short c6) ≥ 0.99` 或 `mean(sup_long c6) ≥ 0.99`，则 c6 的最终准确率比较受 ceiling 限制。此时主证据转为 **eval_history 的样本效率**：
  - 对 `jepa_ft` 在 ft 步 t 的总训练 FLOPs = `3000·F_pre + t·F_sup`；在 `sup_short` / `sup_long` / `sup_matched` 的 eval_history 中按总 FLOPs 线性插值取同预算准确率；比较 `jepa_ft` 与同总 FLOPs 的 supervised。
  - 报告达到 acc ≥ .95 / ≥ .99 所需的总训练 FLOPs（或“未达到”）。
  - 若曲线也无分离：结论写“**在 c6 饱和 + 本预算下未观察到 JEPA 预训练的额外收益**”，不写成“JEPA 无效/被否定”。

**D. 3-hop**

- **D1（c6 是否仍成立）**：`mean(acc_perceiver2_c6_3hop) ≥ mean(acc_none_c1_3hop) − 0.05` **且** `mean(acc_learned_c6_3hop) ≥ mean(acc_none_c1_3hop) − 0.05` → “c6 的结论泛化到 3-hop”；只有一个成立 → “仅某前端成立”；都不成立 → “c6 结论不泛化到 3-hop（边界）”。同时报告 `none` 是否学会（acc ≥ .95）以确认任务可解；若 none 未学会，判为“任务/预算不足以评估 c6”，不写成 c6 失败。

**C. 成本**

- **C1（FLOPs）**：报告各变体每 seq 端到端/仅前端 FLOPs 及相对 none 比值；“FLOPs 明显节省”定义为端到端 FLOPs < 0.5× none。
- **C2（wall-clock）**：以中位数 wall ms/seq 为准；“真实加速”定义为 B=32 或 B=128（或 B=1）的 `variant/none < 0.90`。若 FLOPs <0.5× 但各 B 的 wall 比值均 ≥0.90，则结论为“**FLOPs 节省未转化为该 tiny eager PyTorch 模型上的 wall-clock 加速**”（与 #5/#8 的现象对照），不写成“压缩不省算力”。
- **C3**：参数量、front-end 参数占比、B=128 推理峰值显存，描述性报告。

### 0.5 统计与报告规则

- 3 seeds；报 mean ± **sample sd（ddof=1）** + 逐 seed 值；n=3 不做显著性检验，判据基于均值 + 预设边际；不因结果调整边际。
- 所有预注册条件都报告；任何未运行的条件明确写“未做/预算不足”，不默认省略、不事后挑选。
- 复现：同一命令 + seeds 可重跑；`--out` 内已存在同 (part,task,mode,c,cond,seed) 运行会自动跳过（续跑）；不同配置请换 `--tag`/`--out`。
- 若某运行 OOM/异常：报告并重试一次；仍失败则标注。
- 计算预算对齐：`total_train_flops = steps × 实测单步 FLOPs`（forward+backward，B=128，FlopCounterMode）。`sup_matched` 步数按此对齐 `jepa_ft`（误差 <0.1%）；同时报告 step 数（jepa_ft 4800 = 3000+1800 vs sup_long 3600 vs sup_matched ~4887）。**明确**：pre 是 label-free，但总训练 FLOPs 对齐；这不是 label-efficiency 主张。FLOPs 不含 elementwise/norm，wall-clock 未对齐。

### 0.6 与 #6/#6b 的对应（缺口 → 本轮）

| #6/#6b 缺口 | 本轮处理 |
|---|---|
| perceiver 仅 1 层 cross-attn、无 self-attn/FFN；c9 差 | `perceiver2`（2 层，+self-attn+FFN+residual/LN，4 heads）；3600 步同预算；c6/c9；可选 `perceiver3` 深度消融 |
| JEPA 仅 mask 4 个 value 单块、predictor 浅、pre 1500 步、未与同计算 supervised 对比 | JEPA-v2：2 块 span mask（2–4 tokens/块）+ 2 层 Transformer predictor + pre 3000 + ft 1800；`sup_short`/`sup_long`/`sup_matched`（实测 FLOPs 对齐）；frozen；`values4` 消融 |
| 未实测前端 FLOPs / wall-clock / 峰值显存 | `jepa_cost.py`：FlopCounterMode（front/backbone/e2e）+ 7 轮交错 CUDA events/perf_counter（B=1/32/128）+ 参数量 + B=128 峰值显存 |
| 仅 2-hop，未测更难任务 | 3-hop（同格式，3000 步，3 seeds）；`none`/`learned c6`/`perceiver2 c6` |

### 0.7 预算与边界（预注册）

- 预计核心运行 ~30–35 分钟（见 §3）；可选扩展（原 perceiver 重跑、c9 JEPA、perceiver3、values4、3-hop 原 perceiver）另计 ~25–30 分钟。若 lead 只放行短窗口，按 **成本 → Part A → Part D → Part B c6** 的顺序先跑核心；任何未跑项在报告中明确标注。
- 3-hop 预算：3000 步（预注册）。若实际预算被迫降到 2400 步，报告中记为 deviation 并说明；3-hop 只测 3 seeds 的 3 个前端，不外推到更大表/更多 hop。
- 本轮所有结论仅限：合成 2-hop/3-hop 查表、18 tokens、固定 4 层 d128 主干、c=6/9、3 seeds、单 GPU（RTX 5080）tiny eager PyTorch；**不**外推到真实 LLM/图像/长序列；**不**把简化 JEPA 代理的负结果当成对 JEPA 的否定。
- 已知风险：(i) c6 可能饱和 → 按 §0.4 饱和规则处理；(ii) `perceiver2` c9 的 self-attn 在 M=2 时可能收益有限；(iii) 共享 GPU 的 wall-clock 噪声 → 交错 + 中位数 + 报全部轮次；(iv) 3-hop c6 可能仍欠训练 → 用 eval_history 判断趋势并标边界。

---

## 1. 实现摘要

### 1.1 强 perceiver（`jepa_v2.StrongPerceiver` / `PerceiverBlock`）

- 复用 `CompressionModel` 的 emb/pos_orig/pos_comp/CLS/4 层主干/head；只替换前端。
- 每个 `PerceiverBlock`：`z += CrossAttn(LN(z), e, e)` → `z += SelfAttn(LN(z))` → `z += FFN(LN(z))`（GELU，d→256→d）；`e = emb(idx)+pos_orig` 只算一次；末尾 `LayerNorm`。
- 4 heads；`perceiver2` = 2 层（front 401,792 参数；总 932,488 @c6）；`perceiver3` = 3 层（front 600,576；总 1,131,272 @c6）；`perceiver2ns` = 2 层但无 self-attn（预留消融）。
- 与旧实现的等价性：`encode_latents`+`apply_backbone` 对 none/avgpool/learned/perceiver 与 `CompressionModel.forward` 逐位/`allclose` 一致（见 §2.1）。

### 1.2 JEPA-v2（`make_mask_bank` / `DeepPredictor` / `train_jepa_pre`）

- `span` bank：512 个 bool pattern，[B,16]；2 个不重叠块、块长 2–4；只 mask table 位置；`apply_mask_bank` 把选中位置替换为 MASK=9，q/SEP 保持。
- EMA target：`tmodel=deepcopy(model)`，全部 `requires_grad=False`；每步 `pt = ema·pt + (1−ema)·pm`（仅压缩器参数，decay .99）；`zt=encode_latents(tmodel,x)`（no_grad）。
- `DeepPredictor`：`ctx=z+pos[:M]`，`mask=mask_tokens+pos[M:]`，concat 后过 2 层 `PredBlock`（self-attn+FFN，pre-LN residual），取 mask 位置输出 → LN → Linear(d,d)。M=3 时 282,880 参数。
- 预训练 loss=MSE(pred, zt.detach())；之后接主干做 1800 步有监督 ft（或冻结压缩器）。

### 1.3 3-hop 任务（`gen_data_hop`）

- `vals = rng.integers(0,8,(n,8))`；`x` 同 2-hop；`s=q; for _ in range(hops): s=vals[ar,s]`；`hops=2` 与 `compression.gen_data` **逐元素相同**（selftest PASS）；`hops=3` 为 `v[v[v[q]]]`。同 8 类、同 18 tokens、同 vocab；chance 12.5%。

### 1.4 成本（`jepa_cost.py`）

- `count_flops`：front（`encode_latents`）/ backbone（`apply_backbone`）/ e2e（front+backbone）/ direct（`model(x)`）；FlopCounterMode 需 grad-enabled（`nn.MultiheadAttention` 的 ModuleTracker 在 no_grad 下会 assert；forward 计数不取 backward）。
- 计时：`_time_call` 用 CUDA events 包住 n_rep 次 forward；另用 `perf_counter` 包同一循环 + 末尾 synchronize 得 wall；7 轮交错、每轮固定种子洗牌；`n_rep` 按 B=1/32/128 = 100/30/10。
- 峰值显存：B=128 推理，`reset_peak_memory_stats` 后 `max_memory_allocated`。
- 训练步 FLOPs：`measure_train_flops(kind="sup"|"pre")`，`FlopCounterMode` 包 forward+backward（B=128）；`pre` 含 EMA target forward（no_grad）+ online forward + predictor forward + MSE backward。

### 1.5 计算预算对齐（实测）

| 量（perceiver2，B=128） | c6 | c9 |
|---|---:|---:|
| `F_sup`：监督单步 fwd+bwd | 3.3159 GFLOPs | 2.6446 GFLOPs |
| `F_pre`：JEPA-v2 预训练单步 fwd+bwd | 3.4121 GFLOPs | 2.6728 GFLOPs |
| jepa_ft 总 FLOPs = 3000·F_pre + 1800·F_sup | **16.2051 TFLOPs** | **12.7788 TFLOPs** |
| `sup_matched` 步数 = round(总/F_sup) | **4887** | **4832** |
| `sup_matched` 总 FLOPs | 16.2049 TFLOPs | 12.7789 TFLOPs |
| `sup_long` 3600 步总 FLOPs | 11.9373 TFLOPs | 9.5207 TFLOPs |
| `sup_short` 1800 步总 FLOPs | 5.9687 TFLOPs | 4.7604 TFLOPs |

→ **step 未对齐**：jepa_ft 4800 步（3000 pre + 1800 ft）vs sup_long 3600 步（1.333× 步数；总 FLOPs 1.358×）。**FLOPs 对齐**由 `sup_matched`（4887/4832 步）实现（相对 jepa_ft 误差 <0.001%）。`sup_short` 1800 步只对齐 ft 步数（总 FLOPs 0.368× jepa_ft）。正式运行会用实测值复核并在 §4 报告。

---

## 2. Smoke / 自检（正式运行前；非正式结果）

### 2.1 selftest（`jepa_v2.py --smoke` 开头自动执行；全部 PASS）

```
[selftest] PASS hop2_data_equal
[selftest] PASS hop3_data_differs hop3_acc_vs_hop2=0.293
[selftest] PASS hop3_not_trivial agree_with_hop2=0.293 majority=0.148
[selftest] PASS hop3_semantics
[selftest] PASS equiv_none_c1 maxdiff=0.00e+00
[selftest] PASS equiv_avgpool_c6 maxdiff=0.00e+00
[selftest] PASS equiv_avgpool_c9 maxdiff=0.00e+00
[selftest] PASS equiv_learned_c6 maxdiff=0.00e+00
[selftest] PASS equiv_learned_c9 maxdiff=0.00e+00
[selftest] PASS equiv_perceiver_c6 maxdiff=5.96e-07
[selftest] PASS equiv_perceiver_c9 maxdiff=7.15e-07
[selftest] PASS perceiver2_c6_shapes z=(8, 3, 128) out=(8, 8)
[selftest] PASS perceiver2_c6_compressor_subset front_params=401792 total=932488
[selftest] PASS perceiver2_c9_shapes z=(8, 2, 128) out=(8, 8)
[selftest] PASS perceiver2_c9_compressor_subset front_params=401664 total=932232
[selftest] PASS perceiver3_c6_shapes z=(8, 3, 128) out=(8, 8)
[selftest] PASS perceiver3_c6_compressor_subset front_params=600576 total=1131272
[selftest] PASS perceiver3_c9_shapes z=(8, 2, 128) out=(8, 8)
[selftest] PASS perceiver3_c9_compressor_subset front_params=600448 total=1131016
[selftest] PASS mask_span_table_only
[selftest] PASS mask_span_count K=512 counts 4-8 mean 5.91
[selftest] PASS mask_values4_table_only
[selftest] PASS mask_values4_count K=70 counts [4]
[selftest] PASS mask_values4_value_slots
[selftest] PASS mask_q_sep_untouched
[selftest] PASS mask_values_replaced
[selftest] PASS predictor_shape
[selftest] overall PASS
```

（`hop3_acc_vs_hop2=0.293` 表示 3-hop 目标与 2-hop 仅 29.3% 一致；majority=14.8%，不是平凡常数任务。）

### 2.2 4-step smoke（`python arch_test/jepa_v2.py --smoke --part all`；11 groups / 11 runs，~4 s）

- Part A：`perceiver c6`、`perceiver2 c6`、`perceiver2 c9`、`learned c6` 各 4 步；test acc 0.16–0.27（随机水平，符合预期）。
- Part B：`perceiver2 c6` 的 `sup_short`(4)、`sup_matched`(auto→8 步)、`jepa_ft`(4 pre + 4 ft)、`jepa_frozen`(4 pre + 4 ft)；pre MSE 1.3468→1.2822，EMA/参数更新、checkpoint、eval_history 均跑通。
- Part D：3-hop `none c1`、`learned c6`、`perceiver2 c6` 各 4 步；acc 0.15–0.21（随机）。
- 产物：`jepa_v2_smoke_runs.json`、`jepa_v2_smoke_summary.json`、`jepa_v2_smoke.log`、`jepa_v2_smoke_console.log`、`jepa_v2_smoke_ckpt/`。
- 说明：smoke 的 accuracy 无意义，只验证 shape/数据/掩码/EMA/predictor/FLOP 匹配/eval_history/checkpoint/续跑逻辑。

### 2.3 FLOPs smoke（`jepa_cost.py --smoke`；FLOPs 计数与轮数无关，是精确值；时延 smoke 仅 2 轮，不作结论）

| 变体 | 参数量 | front-end 参数 | 仅前端 FLOPs/seq | backbone+head FLOPs/seq | 端到端 FLOPs/seq | 相对 none |
|---|---:|---:|---:|---:|---:|---:|
| none c1 (M=18) | 536,200 | 3,584 | 0.000 M | 20.664 M | **20.664 M** | 1.000× |
| learned c6 (M=3) | 632,712 | 102,016 | 0.590 M | 4.229 M | **4.819 M** | 0.233× |
| learned c9 (M=2) | 681,736 | 151,168 | 0.590 M | 3.166 M | **3.756 M** | 0.182× |
| perceiver c6 (M=3) | 600,968 | 70,272 | 1.404 M | 4.229 M | **5.633 M** | 0.273× |
| perceiver c9 (M=2) | 600,712 | 70,144 | 1.329 M | 3.166 M | **4.495 M** | 0.218× |
| perceiver2 c6 (M=3) | 932,488 | 401,792 | 4.390 M | 4.229 M | **8.619 M** | 0.417× |
| perceiver2 c9 (M=2) | 932,232 | 401,664 | 3.711 M | 3.166 M | **6.877 M** | 0.333× |

- `direct`（直接 `model(x)`）与 `front+backbone` 在上述 7 个变体上完全一致（误差 0）；原 perceiver 的 `need_weights=False` SDPA 路径与 `forward` 的 `need_weights=True` 数值等价（maxdiff ~6e-7）。
- 训练步 FLOPs（fwd+bwd，B=128）：none 7.982G；learned c6 1.853G；perceiver c6 2.165G / c9 1.727G；perceiver2 c6 3.316G / c9 2.645G；JEPA pre（perceiver2）c6 3.412G / c9 2.673G。
- smoke 时延（2 轮、reps=3；仅示意，不作结论）：B=128 端到端 none 0.0169、learned c6 0.0168、perceiver2 c6 0.0260 ms/seq；B=32 none 0.0672、learned c6 0.0836、perceiver2 c6 0.1258；B=1 none 1.775、learned c6 2.577、perceiver2 c6 2.747。正式 7 轮结果见 §4.3。
- 峰值显存 smoke（B=128 推理）：none 37.8 MB；learned c6 31.2 MB；learned c9 30.7 MB；perceiver c6/c9 34.1 MB；perceiver2 c6 34.5 MB / c9 34.3 MB。

### 2.4 600-step pilot（正式放行前做的可学习性检查；**不作为正式结论**，不进入判据）

| pilot（600 步 cosine） | 结果 |
|---|---|
| 3-hop `none c1` | train loss 1.52→0.001；test **1.0000**（600 步内学会；任务可解） |
| 3-hop `perceiver2 c6` | test **0.7190**（loss 0.729；600 步仍欠训练，需更长） |
| 2-hop `perceiver2 c6` | test **0.9707**（loss 0.0775） |
| 2-hop `perceiver2 c9` | test **0.8700**（loss 0.3466） |
| 2-hop `perceiver2 c6` JEPA pilot（600 pre + 600 ft） | pre MSE→0.2898；ft 600 步 test **0.9690**；与 from-scratch 600 步（.9707）相近 |

→ 说明：(i) perceiver2 可学，c6 在 600 步已 .97；c9 在 600 步 .87（远高于原 perceiver 3600 的 .477）；(ii) 3-hop 任务可解但 c6 更难，正式给 3000 步；(iii) 600 步 pilot 下 JEPA 预训练未见明显样本效率优势（仅提示，正式 3000+1800 再判）。

---

## 3. 正式运行命令与预计时间（已执行核心；实际执行记录见 §4 开头）

> 工作目录 `E:\file\ai\survive`；`$env:PYTHONIOENCODING="utf-8"`。全部新文件在 `arch_test/`。  
> 预计时间按实测每步 ms（当前共享 GPU，RTX 5080）：sup 3600 步 ≈ 34–62 s/run；JEPA 3000 pre ≈ 48–50 s；sup_matched ≈ 80–84 s/run。共享 GPU 下可能 ±30%。

**核心（~32 min，必须）**

```powershell
cd E:\file\ai\survive
$env:PYTHONIOENCODING="utf-8"

# A. 强 perceiver + learned（12 runs；约 10 min）——原 perceiver 3600 基线用 #6b sup_long
python arch_test\jepa_v2.py --part perceiver --settings perceiver2:6,perceiver2:9,learned:6,learned:9 --seeds 0,1,2 --steps 3600 --tag jepa_v2

# C. 成本（约 2 min；此时 learned/perceiver2 的 seed0 checkpoint 已存在，会加载）
python arch_test\jepa_cost.py --rounds 7

# D. 3-hop（9 runs；约 6 min）
python arch_test\jepa_v2.py --part hard --settings none:1,learned:6,perceiver2:6 --seeds 0,1,2 --steps 3000 --tag jepa_v2

# B. JEPA-v2 c6（12 runs；约 13 min；sup_long 来自 A）
python arch_test\jepa_v2.py --part jepa --settings perceiver2:6 --jepa_conds sup_short,sup_matched,jepa_ft,jepa_frozen --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --sup_short 1800 --tag jepa_v2
```

**可选扩展（+25–30 min；按优先级）**

```powershell
# 1) 原 perceiver 同脚本重跑（6 runs；+4.6 min）——同时给 cost 提供 perceiver 的 seed0 checkpoint
python arch_test\jepa_v2.py --part perceiver --settings perceiver:6,perceiver:9 --seeds 0,1,2 --steps 3600 --tag jepa_v2
# 2) JEPA-v2 c9（12 runs；+13 min）
python arch_test\jepa_v2.py --part jepa --settings perceiver2:9 --jepa_conds sup_short,sup_matched,jepa_ft,jepa_frozen --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --sup_short 1800 --tag jepa_v2
# 3) mask 消融 values4（6 runs；+4 min）
python arch_test\jepa_v2.py --part jepa --settings perceiver2:6 --jepa_conds jepa_values4_ft --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --tag jepa_v2
# 4) 深度消融 perceiver3（6 runs；+8 min）
python arch_test\jepa_v2.py --part perceiver --settings perceiver3:6,perceiver3:9 --seeds 0,1,2 --steps 3600 --tag jepa_v2
# 5) 3-hop 原 perceiver c6（3 runs；+2.5 min）
python arch_test\jepa_v2.py --part hard --settings perceiver:6 --seeds 0,1,2 --steps 3000 --tag jepa_v2
```

> 续跑：同 `--out` 中已有的 (part,task,mode,c,cond,seed) 会被跳过；修改配置请换 `--tag`/`--out`。  
> 若只放行短窗口：按 核心顺序 执行，未完成项在 §4 标“未做”。

---

## 4. 正式结果

> 执行记录：Part A 22:21:15–22:35:01（12 runs，13.8 min）；Part B 22:35:21–23:00:50（12 runs，25.5 min；22:40–22:56 有重度 GPU 争用，单 run 变慢 2–5×）；Part D 23:01:03–23:09:15（9 runs，8.2 min）；Part C 23:11:15–23:11:30（独占 GPU：启动前 `nvidia-smi` 0%、858MB、无其他 python GPU 进程；7 轮计时，15 s）。共 33 个正式训练 run（3 seeds）。  
> 未做（lead 指示时间不够，保持现有 3 seeds 结果）：原 perceiver 同脚本重跑、JEPA c9、`jepa_values4_ft` 消融、`perceiver3` 深度消融、3-hop 原 perceiver、3-hop 4800 步延长。  
> 数据/汇总：`jepa_v2_runs.json`、`jepa_v2_summary.json`、`jepa_v2.log`、`jepa_cost.json`、`jepa_cost.log`。下文的 mean±sd 均为 3 seeds 的 sample sd（ddof=1）。

### 4.1 Part A — 强 perceiver（2-hop，3600 步，3 seeds）

| 条件 | 参数 | test acc（mean±sd） | 逐 seed | CE loss | 训练秒/seed |
|---|---:|---:|---|---:|---|
| 原 `perceiver` c6（#6b sup_long，同协议） | 600,968 | .8609 ± .1942 | .6383/.9957/.9487 | .379 | 30.1–32.4 |
| 原 `perceiver` c9（#6b sup_long，同协议） | 600,712 | .4773 ± .0113 | .4683/.4900/.4737 | 1.317 | 26.3–30.8 |
| **`perceiver2` c6（本轮新）** | 932,488 | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 | .0002 | 50.9/50.4/64.1 |
| **`perceiver2` c9（本轮新）** | 932,232 | **.9994 ± .0010** | 1.0000/.9983/1.0000 | .0015 | 69.5/70.8/129.7 |
| `learned` c6 | 632,712 | .9999 ± .0002 | .9997/1.0000/1.0000 | .0003 | 80.0/72.7/58.0 |
| `learned` c9 | 681,736 | .8803 ± .0660 | .8147/.9467/.8797 | .3421 | 59.1/59.2/59.3 |

- **A1（c6 追平 learned）PASS**：`perceiver2 c6 = 1.0000 ≥ learned c6 .9999 − .01` 且 `≥ .98`。
- **A2（c9 提升）PASS（大幅）**：`perceiver2 c9 − 原 perceiver c9 = .9994 − .4773 = +.5221`（阈值 +.05）；且 `perceiver2 c9 .9994 > learned c9 .8803`（+11.9pp），也远超 `learned c9` 在 #6 的 1800 步值 .6046。
- **A3（perceiver3 深度消融）未做**（时间不够）→ 无法回答“3 层是否比 2 层更好”。
- 动态：`perceiver2 c6` 在 600 步均值 .9255、900 步 .9697、1200 步 .9892、1800 步 .9996；`perceiver2 c9` 在 600 步 .8501、1200 步 .9595、1800 步 .9958；`learned c9` 则缓慢爬升（300 步 .387→1800 步 .646→3600 步 .880，seed0 仅 .815）。
- 说明：原 `perceiver` 3600 基线取自 #6b `sup_long`（同 `CompressionModel` 代码、同数据 seed、同 seeds、同超参、同 3600 步）；本轮未重跑（可选命令见 §3，未执行）。
- 峰值显存（训练 run 记录，见 §4.3 的 caveat）：`perceiver2 c6` 706.5 MB、`c9` 566.5 MB、`learned c6` 405.3 MB、`learned c9` 318.4 MB（该字段含最终 test 图，偏高）。

### 4.2 Part B — JEPA-v2（2-hop，perceiver2 c6，3 seeds）

**主表（最终 test；步数/FLOPs 对齐见下）**

| 条件 | 训练步数 | 总训练 FLOPs | test acc（mean±sd） | 逐 seed | CE loss | pre MSE | 训练秒/seed |
|---|---:|---:|---:|---|---:|---:|---|
| `sup_short` | 1800 | 5.969 T | .9986 ± .0014 | .9990/.9997/.9970 | .0051 | — | 50.3/51.7/50.8 |
| `sup_long`（Part A） | 3600 | 11.937 T | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 | .0002 | — | 50.9/50.4/64.1 |
| `sup_matched`（FLOPs 对齐） | **4887** | **16.205 T** | .9973 ± .0046 | 1.0000/1.0000/.9920 | .0089 | — | 158.2/186.3/179.6 |
| **`jepa_ft`**（3000 pre + 1800 ft） | 4800 | **16.205 T** | **.9989 ± .0019** | 1.0000/.9967/1.0000 | .0049 | .3101/.3232/.3081（.3138±.0082） | 315.8/82.8/111.5 |
| **`jepa_frozen`**（3000 pre + 1800 冻结 ft） | 4800 | ≤16.205 T（上界；冻结前端反向更少，未单测） | **.8231 ± .0871** | .9223/.7590/.7880 | .5142 | 同 seed 的 pre MSE | 103.4/112.9/122.2 |

- 参数：model 932,488；`jepa_ft`/`jepa_frozen` 另有 predictor 282,880（推理时丢弃）；`jepa_frozen` 下游 trainable params **530,696**（56.9%），其余冻结。
- **B1（vs 同 step sup_long）**：`.9989 − 1.0000 = −.0011`，`|diff| ≤ .02` → **持平（ceiling）**。
- **B2（vs 同计算预算 sup_matched）**：`.9989 − .9973 = +.0016`，`|diff| ≤ .02` → **持平（ceiling）**。
- **B3（vs 同 ft 步数 sup_short）**：`.9989 − .9986 = +.0003`，`|diff| ≤ .02` → **持平（ceiling）**。
- **B4（frozen）**：`.8231 ≥ .80` → **达到“预训练 latent 保留了可被新主干利用的任务信息”阈值**（弱–中；sd .087；seeds .922/.759/.788；远高于 #6b frozen 的 .357/.381，但低于全量 ft 的 .999）。
- **B5（c9 JEPA）未做**；**B6（values4 mask 消融）未做** → 无法分离“多块 span mask / 深 predictor / 更长 pre”各自贡献；本轮 JEPA-v2 是三者打包。
- **饱和规则触发**：`sup_short c6 = .9986 ≥ .99`（`sup_long = 1.0000`）→ 最终 acc 比较受 ceiling 限制。按预注册，主证据转为 `eval_history` 的样本效率：

**（a）同 fine-tune 步数：`jepa_ft` vs `sup_short`（从零）**

| ft 步数 | jepa_ft 均值 | sup_short 均值 | 差 |
|---:|---:|---:|---:|
| 300 | .8844 | .8327 | **+5.18pp** |
| 600 | .9768 | .9230 | **+5.38pp** |
| 900 | .9917 | .9722 | +1.94pp |
| 1200 | .9983 | .9853 | +1.30pp |
| 1500 | .9987 | .9937 | +0.50pp |
| 1800 | .9989 | .9986 | +0.03pp |

→ 预训练让**微调早期更快**（ft=300/600 时 +5pp 左右），但 1800 步时收敛到同一 ceiling。

**（b）同总训练 FLOPs：`jepa_ft` vs 有监督对照（eval_history 插值）**

| 总训练 FLOPs | `jepa_ft`（对应 ft 步） | 同 FLOPs 有监督 | 说明 |
|---:|---|---|---|
| 10.236 T | ~chance（ft=0，主干随机；pre 刚结束） | `sup_short` 全程仅 5.969 T → .9986；`sup_long` 3600 步 11.937 T → 1.0000 | **pre 单独就比 sup_short 全程贵 1.7×** |
| 11.231 T | .8844（ft=300） | `sup_matched` @~3387 步 ≈ .996；`sup_long` @3600（11.937T）= 1.0000 | 有监督明显更好 |
| 11.937 T | ≈.950（ft≈513，插值） | `sup_long` @3600 = **1.0000**；`sup_matched` @3600 ≈ .9957 | 有监督明显更好 |
| 12.226 T | .9768（ft=600） | `sup_matched` @~3688 步 ≈ .996 | 有监督更好 |
| 13.221 T | .9917（ft=900） | `sup_matched` @~3987 步 ≈ .996 | 有监督更好 |
| 16.205 T | .9989（ft=1800） | `sup_matched` @4887 = .9973；`sup_long` @3600（更便宜）= 1.0000 | 持平；但 sup_long 更省 |

→ **同总 FLOPs 下 JEPA-v2 没有净计算效率收益**：预训练 3000 步（10.236 T）的成本高于把 `sup_short` 全程（5.969 T）或 `sup_long` 3600 步（11.937 T）直接训完；`sup_long` 用更少的 FLOPs 达到 1.0000。`sup_matched` 的 s2 偏低（.992）使均值 .9973，但 3000–4887 步一直在 .996–.997 量级。

- 小结：**强 perceiver2 下 c6 已被有监督解决；JEPA-v2 最终 acc 无增量（B1–B3 持平），净计算效率不如多训有监督；仅“frozen 可用性 .823”与“同 ft 步数早期 +5pp”是弱正信号**。按预注册，不写成“JEPA 无效/被否定”。

### 4.3 Part C — 成本（独占 GPU，7 轮交错，seed0 权重）

**权重来源**：`learned c6/c9`、`perceiver2 c6/c9` 加载本轮 seed0 训练 checkpoint；`none c1`、`perceiver c6/c9` 无本轮 checkpoint（原 perceiver 可选重跑未做），用固定 seed0 随机初始化（FLOPs 与权重无关；eval 稠密前向时延与权重无关）。计时：eval + `no_grad`，每轮按固定种子洗牌变体顺序，B=1/32/128 分别 n_rep=100/30/10，7 轮取中位数；CUDA events 与 `perf_counter` 两者中位数几乎一致（见 `jepa_cost.json` 的 `timing`，含全部轮次）。

**（1）FLOPs（FlopCounterMode，forward matmul+SDPA；不含 elementwise/norm/softmax/embedding/CE）**

| 变体 | c | M | front 参数 / 总参数 | 仅前端 FLOPs/seq | backbone+head FLOPs/seq | 端到端 FLOPs/seq | 相对 none | 前端占比 | B=128 推理峰值显存 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `none` | 1 | 18 | 3,584 / 536,200 | 0.000 M | 20.664 M | **20.664 M** | 1.000× | 0% | 37.8 MB |
| `learned` | 6 | 3 | 102,016 / 632,712 | 0.590 M | 4.229 M | **4.819 M** | **0.233×** | 12.2% | 31.2 MB |
| `learned` | 9 | 2 | 151,168 / 681,736 | 0.590 M | 3.166 M | **3.756 M** | 0.182× | 15.7% | 30.7 MB |
| `perceiver` | 6 | 3 | 70,272 / 600,968 | 1.404 M | 4.229 M | **5.633 M** | 0.273× | 24.9% | 34.1 MB |
| `perceiver` | 9 | 2 | 70,144 / 600,712 | 1.329 M | 3.166 M | **4.495 M** | 0.218× | 29.6% | 34.1 MB |
| `perceiver2` | 6 | 3 | 401,792 / 932,488 | 4.390 M | 4.229 M | **8.619 M** | **0.417×** | **50.9%** | 34.5 MB |
| `perceiver2` | 9 | 2 | 401,664 / 932,232 | 3.711 M | 3.166 M | **6.877 M** | 0.333× | 54.0% | 34.3 MB |

- `direct`（直接 `model(x)`）与 `front+backbone` 在 7 个变体上完全一致（0 误差）。
- 参数量：learned c6 +18.0%、c9 +27.1%；perceiver c6 +12.1% / c9 +12.0%；**perceiver2 c6/c9 +73.9%**（932k vs 536k）。
- 推理峰值显存（B=128，`no_grad`）：learned c6 31.2 MB（−17.5% vs none）、learned c9 30.7 MB（−18.8%）、perceiver 34.1 MB（−9.8%）、perceiver2 c6 34.5 MB（−8.7%）/ c9 34.3 MB（−9.3%）。**省显存有限**（模型很小；主要来自主干 token 19→4 的激活减少）。
- 训练步 FLOPs（fwd+bwd，B=128，`jepa_cost.json`）：none 7.982G；learned c6 1.853G；perceiver c6 2.165G / c9 1.727G；perceiver2 c6 3.316G / c9 2.645G；JEPA pre（perceiver2）c6 3.412G / c9 2.673G。与 §1.5 的 `sup_matched`（4887/4832 步）一致。

**（2）时延（端到端 wall ms/seq，括号为 CUDA-event ms/seq；每项 7 轮中位数）**

| 变体 | B=1 e2e（wall / cuda） | B=32 e2e（wall / cuda） | B=128 e2e（wall / cuda） | B=1 仅前端 | B=32 仅前端 | B=128 仅前端 | wall 比值 vs none（B=1/32/128） |
|---|---:|---:|---:|---:|---:|---:|---|
| `none` | 1.1556 / 1.1553 | 0.0361 / 0.0360 | 0.0088 / 0.0088 | 0.0406 | 0.0013 | 0.0003 | 1.000 / 1.000 / 1.000 |
| `learned` c6 | **1.0841 / 1.0713** | 0.0372 / 0.0372 | 0.0092 / 0.0091 | 0.0572 | 0.0020 | 0.0005 | **0.938** / 1.033 / 1.035 |
| `learned` c9 | 1.0983 / 1.0979 | 0.0365 / 0.0365 | 0.0092 / 0.0092 | 0.0584 | 0.0020 | 0.0005 | 0.950 / 1.012 / 1.038 |
| `perceiver` c6 | 1.3033 / 1.3030 | 0.0462 / 0.0461 | 0.0114 / 0.0114 | 0.1907 | 0.0080 | 0.0020 | 1.128 / 1.280 / 1.291 |
| `perceiver` c9 | 1.3041 / 1.3039 | 0.0457 / 0.0457 | 0.0116 / 0.0115 | 0.1903 | 0.0080 | 0.0020 | 1.129 / 1.268 / 1.307 |
| `perceiver2` c6 | 1.7526 / 1.7524 | 0.0641 / 0.0641 | 0.0159 / 0.0159 | 0.6560 | 0.0274 | 0.0068 | 1.517 / 1.778 / 1.798 |
| `perceiver2` c9 | 1.7208 / 1.7206 | 0.0643 / 0.0642 | 0.0161 / 0.0161 | 0.6494 | 0.0276 | 0.0069 | 1.489 / 1.782 / 1.820 |

- **C1（FLOPs）**：`learned c6` 端到端 **0.233×**（4.3× 省）、`perceiver c6` 0.273×、`perceiver2 c6` 0.417×（2.4× 省）、c9 更低（0.182–0.333×）→ **FLOPs 节省是真实的**（均 <0.5× none）。
- **C2（wall-clock）**：预注册“真实加速”要求 `variant/none < 0.90`（B=1/32/128 任一）。**没有任何变体达到**：最好的是 B=1 的 `learned c6` **0.938×（约 6% 快，但未过 0.90 阈值）**；B=32/128 的 `learned c6` 为 1.033×/1.035×（略慢）；`perceiver2` 在所有 B 都慢 **1.49–1.82×**（其前端占端到端 FLOPs 的 51–54%，且前端是 18-token cross-attn 的小 kernel）。→ **“FLOPs 节省未转化为该 tiny eager PyTorch 模型上的 wall-clock 加速”**（与 #5/#8 现象一致）；不能写“压缩省推理时间”。
- **C3**：参数量/显存如上；`perceiver2` 参数量 +74%、显存仅 −9%，是“以参数换质量”的方案。
- 计时说明：独占窗口 23:11:15–23:11:30，`nvidia-smi` 启动前 0% util、858 MB、无其他 GPU 进程；本轮训练期（22:21–23:09）有 loop-runner 等争用，只影响训练秒数，不影响 accuracy；Part C 是独占测得，训练秒数不用于成本结论。
- **caveat（训练峰值显存）**：`jepa_v2_runs.json` 的 `peak_mem_mb` 是训练结束后 `torch.cuda.max_memory_allocated()`，包含 `compression.eval_model` 在 3000 条 test 上**未用 no_grad** 的整图，因此偏高（如 perceiver2 c6 706 MB、jepa_ft 712 MB、3-hop none 1685 MB、jepa_frozen 386 MB），**不是纯训练峰值**；纯推理峰值以上表 B=128 的 30.7–37.8 MB 为准。若需纯训练峰值，可另测（未做）。

### 4.4 Part D — 3-hop（`v[v[v[q]]]`，3000 步，3 seeds）

| 条件 | 参数 | test acc（mean±sd） | 逐 seed | CE loss | 训练秒/seed | 总训练 FLOPs |
|---|---:|---:|---|---:|---|---:|
| `none` c1 | 536,200 | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 | .00007 | 42.6/43.0/48.3 | 23.95 T |
| `learned` c6 | 632,712 | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 | .00055 | 48.4/49.5/48.1 | 5.56 T |
| **`perceiver2` c6** | 932,488 | **.9203 ± .0824** | **.9480/.8277/.9853** | .2517 | 75.0/67.4/67.4 | 9.95 T |
| `perceiver` c6 | — | 未做（可选） | — | — | — | — |

**训练轨迹（3-seed 均值 acc）**

| 步数 | 300 | 600 | 900 | 1200 | 1500 | 1800 | 2400 | 3000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` c1 | .9776 | .9988 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `learned` c6 | .4359 | .4658 | .5215 | .6917 | .9507 | .9979 | 1.0000 | 1.0000 |
| `perceiver2` c6 | .5701 | .6443 | .7121 | .7742 | .8156 | .8491 | .9031 | .9203 |

- 任务可解：`none` 在 900 步内 1.000；不是“3-hop 学不会”。`learned c6` 约 2100 步追平 none；`perceiver2 c6` 到 3000 步**仍在上升**（s0 .948、s1 .828、s2 .985，均未收敛）。
- **D1 判定**：`learned c6 = 1.0000 ≥ none − .05 (.95)` → 成立；`perceiver2 c6 = .9203 < .95` → 不成立。按预注册“只有一个成立” → **“c6 结论在 3-hop 上仅对 learned 成立；强 perceiver2 的 c6 有 −7.97pp 差距 + 高方差”**。
- 边界：8-pair 表、3-hop、3000 步、3 seeds、18 tokens；`perceiver2 c6` 的差距**至少部分是训练预算/收敛速度**（轨迹仍上升、s1 明显欠拟合），不能据此判“c6 在 3-hop 上信息不足”；但也**不能**说 c6 对强 perceiver 已泛化。`perceiver2` 参数量更大（932k vs 633k）而 3-hop 收敛更慢，这是新的边界/负结果。

### 4.5 判据对照表（预注册 §0.4 → 结果）

| 判据 | 预注册阈值 | 实测 | 判定 |
|---|---|---|---|
| A1 c6 追平 learned | `perceiver2 c6 ≥ learned c6 − .01` 且 `≥ .98` | 1.0000 vs .9999 | **PASS** |
| A2 c9 提升 | `perceiver2 c9 − 原 perceiver c9 ≥ +.05` | .9994 − .4773 = **+.5221** | **PASS（大幅）** |
| A2b c9 接近/超过 learned | `≥ learned c9 − .05` | .9994 vs .8803（+.1191） | **超过** |
| A3 深度 | `perceiver3 c9 − perceiver2 c9 ≥ +.03` | 未跑 | **未做** |
| B1 vs 同 step | `jepa_ft − sup_long ≥ +.02` 超；`|diff|≤.02` 持平 | .9989 − 1.0000 = −.0011 | **持平（ceiling）** |
| B2 vs 同 FLOPs | `jepa_ft − sup_matched ≥ +.02` 超；`|diff|≤.02` 持平 | .9989 − .9973 = +.0016 | **持平（ceiling）** |
| B3 vs 同 ft 步数 | `jepa_ft − sup_short ≥ +.02` 超；`|diff|≤.02` 持平 | .9989 − .9986 = +.0003 | **持平（ceiling）** |
| B4 frozen | `≥ .80` 保留；`.60–.80` 弱；`<.60` 不可用 | .8231 ± .0871 | **保留（弱–中）** |
| B5 c9 JEPA | 描述性 | 未跑 | **未做** |
| B6 values4 消融 | `span − values4 ≥ +.02` | 未跑 | **未做** |
| 饱和规则 | 若 sup_short/sup_long c6 ≥ .99，转 eval_history | sup_short .9986、sup_long 1.0000 | **触发**；同 ft 步数早期 +5pp，同总 FLOPs 无净收益 |
| D1 c6 泛化到 3-hop | perceiver2 与 learned 均 `≥ none − .05` | learned 1.0000 ✓；perceiver2 .9203 ✗ | **仅 learned 成立；perceiver2 不成立（−7.97pp，仍在上升）** |
| C1 FLOPs 节省 | e2e FLOPs < 0.5× none | learned c6 .233×、perceiver c6 .273×、perceiver2 c6 .417× | **PASS（均 <0.5×）** |
| C2 真实加速 | B=1/32/128 任一 wall 比值 < .90 | 最小 .938（learned c6 B=1）；B≥32 全 ≥1.01× | **未达；FLOPs 节省未转化为 wall-clock 加速** |
| C3 参数/显存 | 报告 | 见 §4.3 | **已报告** |

---

## 5. 结论与边界

### 5.1 主要结论（有数据支持）

1. **强 perceiver 收口成功（本轮最强正结果）**：`perceiver2`（2 层 cross-attn + self-attn + FFN + pre-LN residual，4 heads）在**严格同 3600 步**下：
   - c6 **1.0000±.0000**（3/3 全对；learned c6 .9999±.0002）→ **A1 追平**；
   - c9 **.9994±.0010**（原 perceiver c9 .4773，#6b sup_long）→ **+52.2pp**，并**超过 learned c9 的 .8803±.0660**；
   - 结论：**#6/#6b 的“perceiver 高压缩失败、c9 是架构瓶颈”主要不是 JEPA/预测目标的缺失，而是前端架构（单层 cross-attn、无 self-attn/FFN）与优化问题**。在 M=2（c9）下，2 层 perceiver2 仍能保留几乎全部 2-hop 信息；此前“c9 信息不足”的解读被推翻（限定本 toy、本预算）。
2. **JEPA-v2 在 c6 饱和下没有最终准确率增量，也没有净计算效率收益**：
   - 最终 acc：`jepa_ft` .9989 ≈ `sup_short` .9986 ≈ `sup_long` 1.0000 ≈ `sup_matched` .9973（B1–B3 均“持平 ceiling”）；`jepa_frozen` .8231（B4 保留，但远低于全量 ft）。
   - 同 ft 步数：预训练让微调早期更快（ft=300 +5.2pp、ft=600 +5.4pp），但 1800 步收敛到同一 ceiling。
   - 同总训练 FLOPs：`jepa_ft`（16.205 T）在 11.94 T 时 ≈.950，而 `sup_long` 3600 步（11.94 T）= 1.0000；`jepa_ft` 的 pre 单独 10.236 T > `sup_short` 全程 5.969 T → **不如直接把有监督多训**。
   - 结论：**在强 perceiver2 下，c6 已被有监督架构解决；JEPA-v2 的额外收益只在 frozen 可用性（.823）和早期微调速度（+5pp）上，不能声称 JEPA 预训练在最终 acc 或总计算效率上优于有监督**；这是“本代理 + c6 饱和”的受控负/弱结果，**不否定 JEPA 本身**（更强的 mask/predictor/更长 pre/c9/更难任务/真实规模仍未测）。
3. **FLOPs 确实省，但 wall-clock 不省**：
   - e2e FLOPs：learned c6 **0.233×**、perceiver c6 0.273×、perceiver2 c6 **0.417×**（c9 0.182–0.333×）→ 真实节省 2.4–5.5×；
   - 但 7 轮交错计时下，**没有任何变体 wall 比值 <0.90**：learned c6 在 B=1 为 0.938×（约 6% 快，未达阈值）、B=32/128 为 1.03×；perceiver2 在所有 B 慢 1.49–1.82×（前端占 51–54% FLOPs）；
   - 参数量：learned c6 +18%、perceiver2 c6 +74%；推理峰值显存 31–35 MB vs none 37.8 MB（省 9–19%）。
   - 结论：**本 tiny eager PyTorch 实现里，压缩的 FLOPs 节省未转化为 wall-clock 加速**（与 #5/#8 一致）；若要“真省时间”需专用 kernel/更大模型/更高 batch 摊薄前端开销，未做。
4. **3-hop 泛化边界**：`none` 1.000、`learned c6` 1.000、`perceiver2 c6` **.9203±.0824**（−7.97pp，仍在上升）。→ **c6 结论只对 learned 泛化；强 perceiver2 在 3-hop 上有 ~8pp 差距 + 高方差**；至少部分是 3000 步预算/收敛速度，不能判为信息瓶颈定论。这是本轮新暴露的负/边界结果：**更复杂的前端（perceiver2）在更难任务上并不自动优于简单 learned block；learned 6× 仍是 3-hop 上最稳的高压缩前端**。

### 5.2 局限与未做

- Toy 合成 2-hop/3-hop 查表；18 tokens；固定 4 层 d128 主干；c6/c9；3 seeds；单 GPU（RTX 5080）；不外推到真实 LLM/图像/长序列/生成。
- JEPA-v2 是简化受控代理：EMA 自蒸馏 target（非真实 teacher/I-JEPA）、span mask、2 层 predictor、MSE；未做多模态/长程/多 epoch；未做 c9 JEPA、`values4` mask 消融、`perceiver3` 深度消融、原 perceiver 同脚本重跑、3-hop 原 perceiver、3-hop 4800 步延长；因此**不能**分离 mask/predictor/pre 步数各自贡献，也不能说“多层比 2 层更好”或“c9 JEPA 无效”。
- 计算预算：FLOPs 对齐基于 matmul+SDPA（不含 elementwise/norm），`sup_matched` 步数 4887 是 fwd+bwd 估算；wall-clock 未做等时对比；`jepa_frozen` 的 16.205 T 是上界（冻结前端反向更少，未单测）。
- 训练峰值显存记录含 `eval_model` 无 `no_grad` 的 test 图（偏高），仅作上限参考；纯推理峰值以 `jepa_cost.json` 为准。
- 3-hop 的 `perceiver2 c6` 只测 3000 步且高方差（.828–.985），不能断言“perceiver2 在 3-hop 上一定差”；但 3000 步预算是预注册的，结论按此写。
- 共享 GPU 使训练秒数（尤其 Part B s0 的 316s）不可用于效率比较；成本结论仅用独占的 Part C 计时。

### 5.3 下一步（若继续）

- 3-hop `perceiver2 c6` 延长到 4800/6000 步（或更大 8-pair 表/4-hop）确认是收敛速度还是容量边界；加 `perceiver` 原版 c6 做参照。
- c9 JEPA / `values4` 消融 / `perceiver3`：补 JEPA 归因与深度趋势。
- 若要让 JEPA 预训练“值回票价”：在 c6 饱和之外的设置（更难任务、更少 ft 步、更大模型/真实数据）测；并做 pre 步数 1500/3000 对照。
- 成本：在更大模型/更高 batch 或专用 kernel 下重测 wall-clock；本 toy 结论不外推。

---

## 6. 文件清单

- 脚本：`arch_test/jepa_v2.py`（A/B/D + selftest + eval_history + FLOP 匹配）、`arch_test/jepa_cost.py`（C）
- 报告：`arch_test/jepa_v2.md`（本文件）
- 结果（正式）：`arch_test/jepa_v2_runs.json`（33 runs：Part A 12 + Part B 12 + Part D 9）、`jepa_v2_summary.json`、`jepa_v2.log`、`jepa_cost.json`、`jepa_cost.log`、`jepa_cost_console.log`；checkpoint：`jepa_v2_ckpt_perceiver_hop2_{perceiver2,learned}_c{6,9}_sup_long_s{0,1,2}.pt`、`jepa_v2_ckpt_jepa_hop2_perceiver2_c6_{sup_short,sup_matched,jepa_ft,jepa_frozen}_s{0,1,2}.pt`、`jepa_v2_ckpt_hard_hop3_{none_c1,learned_c6,perceiver2_c6}_sup_long_s{0,1,2}.pt`
- smoke：`arch_test/jepa_v2_smoke_runs.json`、`jepa_v2_smoke_summary.json`、`jepa_v2_smoke.log`、`jepa_v2_smoke_console.log`、`jepa_v2_smoke_ckpt/`、`jepa_cost_smoke.json`、`jepa_cost_smoke.log`
- 未做（可选扩展，未生成文件）：原 perceiver 同脚本重跑、JEPA c9、`jepa_values4_ft`、`perceiver3`、3-hop 原 perceiver、3-hop 4800 步延长。
- 前序：`compression.py` / `compression.md`（#6）、`jepa_compress.py` / `jepa_ema.py` / `jepa_compress.md`（#6b）

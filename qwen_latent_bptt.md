# 实验 #3（Qwen 训练版第三步）：token-level 截断 BPTT（未改善）

> 2026-12-21。Qwen2.5-0.5B + MAWPS full LoRA；30 test 题同前。  
> 前置：一步投影 P 17/30（`qwen_latent_proj.md`）；只调 P 的 DAgger 17→17→16（`qwen_latent_dagger.md`）。  
> 性质：**短段截断 BPTT**（gold prompt/prefix 后 unroll 4–8 步隐反馈，next-token CE 穿过 Qwen）；P-only 与 P+LoRA 两种；不宣称 AGI。

## 0. 一句话

为了修复“embedding-MSE 回归不等于 token 正确”的问题，把 next-token CE 穿过冻结 Qwen 做短段截断 BPTT（gold prefix → 4–8 步 P 反馈，CE 监督后续 token，反向到 P；另试 P+LoRA）。结果：
- **P-only**：
  - smoke1（lr 2e-4, mse_w .1, chunk 4, 12 步）：17 → **8/30**（不稳定/崩）。
  - smoke2（lr 2e-5, mse_w 1.0, chunk 4, 20 步）：17 → **16 → 16**。
  - smoke3（lr 1e-5, mse_w .5, chunk 8, s0_prob .5, 24 步）：17 → **17 → 17**。
- **P + LoRA**（smoke，lr 2e-5 / lr_lora 5e-5, chunk 6, s0_prob .5, 40 步）：17 → **16（step20）→ 14（step40）**。
- **结论：本轮 BPTT 变体没有把 Qwen 隐反馈从 17/30 推向 token CoT 的 25/30；小的/粗的 BPTT 甚至会退化。** 说明“仅靠 P / 短段 CE 微调”不足以修复；#3 的 Qwen 端仍是未解决缺陷（必要时需更长/全量 BPTT、全参/LoRA 更大训练、更好的接口或 RL，或接受 Qwen 级 latent feedback 暂不可用）。tiny 上的 100% 不能直接搬到 Qwen。

## 1. 方法（为何之前不够）

- 一步投影 P 用 teacher 隐状态做 MSE：val cos .9888，但递归 rollout 时自己的 `P(h)` 把状态带出 teacher 分布；答案 17/30（丢 9 个 token 正确题）。
- DAgger（只改 P 的训练分布，仍 MSE）把 embedding cos 提到 .997，但答案 17→17→16。
- 本轮：把 **next-token CE 穿过 Qwen**，希望梯度直接优化“在这个隐输入下预测对下一 token”：
  - 取一条 train row（prompt+gold CoT）；随机 chunk start `s`（`s0_prob` 概率取 s=0 从 prompt 开始），前缀 `prompt+gold[:s]` 用 no_grad 前向建 KV cache，得 `h_s`（预测 token s）。
  - 对 k=0..S-1：`x_k = P(h)` → 作为 `inputs_embeds` 喂给 Qwen（1 token，cache），得新 h 与 logits；`CE(logits, gold[s+1+k])`；另加 `mse_w·MSE(x_k, embed(gold[s+k]))` 正则（希望别离开 embedding 流形）；反向穿过这 S 步到 P（LoRA 版同时到 LoRA）。
  - 只优化 P（~0.92M）或 P+LoRA（17.6M）；其余冻结；bs=chunks_per_step=2–4 个 chunk；梯度累积；clip 1.0；AdamW wd=1e-4。
- 评测：沿用 `run_proj` 的完整 30 题递归 rollout（max_new=56, greedy, EOS 停）；每 10–20 步评一次。测试集**不参与**训练/选择；`best` 仅记录初始 17（因为后续都更低）。

## 2. 运行与结果

| run | 训练 | 超参 | 初始 | 中途 | 最终/最佳 |
|---|---|---|---:|---:|---:|
| bptt_smoke1 | P-only，12 步 | lr 2e-4, mse_w .1, chunk 4, s0_prob 0, 4 chunks/步 | 17/30 | — | **8/30**（崩） |
| bptt_smoke2 | P-only，20 步 | lr 2e-5, mse_w 1.0, chunk 4, s0_prob 0, 4 chunks/步 | 17/30 | 16/30 @10 | **16/30** |
| bptt_smoke3 | P-only，24 步 | lr 1e-5, mse_w .5, chunk 8, s0_prob .5, 2 chunks/步 | 17/30 | 17/30 @12 | **17/30** |
| bptt_lora | P+LoRA，40 步 | lr 2e-5 / lr_lora 5e-5, mse_w .5, chunk 6, s0_prob .5, 2 chunks/步 | 17/30 | 16/30 @20 | **14/30**（best 17@0） |

- 训练 CE 很小：gold prefix 下的 chunk 预测本来已接近 gold（step1 ce≈0.001），梯度信号很小；但小 lr 下仍会把测试准确率从 17 拉低。  
- smoke1 在 lr 2e-4 下 12 步即崩到 8/30（即使 mse_w=.1），说明 **CE-through-Qwen 的梯度方向/尺度很敏感**，不是“多训几轮就上去”。  
- P+LoRA 40 步后 14/30（比起点更差）；仅在 step20 也 16/30，没有出现追平 token 的迹象。  
- 这些运行只探索了很小超参范围（步数 12–40、lr 1e-5–2e-4、chunk 4–8、P 或 P+LoRA）；**不能证明更长/更大规模 BPTT 必然失败**，但当前证据是负面的。

## 3. 为什么仍失败（假设，待继续验证）

1. **截断视野太短**：chunk 4–8 步之外的 drift 没有进入梯度；而错误多出现在长 rollout 后半（除法/多步算术）。  
2. **CE 在 teacher-prefix 状态已近 0**：大部分 chunk 的监督没有信息量（模型已会），真正需要纠正的是偏离后的状态，那些状态很少被采样到。  
3. **P 的容量/流形约束**：P 输出 896 维连续向量，不在 token embedding 流形上；MSE 正则 + 小 lr 可能让 P 不敢离开 teacher 分布；大 lr 又会崩。  
4. **只适配 P/LoRA 的短程**：可能需全参或更大 LoRA 规模、更长训练、更多样 chunk（包括错误前缀），或改变接口（如 norm/残差/双流）。  
5. 30 test 小、MAWPS 单数据集；17/30 与 25/30 的差距约 8 题，1 题=3.3pp；统计噪声不小，但方向一致（多次 16–17，未超过 17）。

## 4. 三问

1. **旋钮**：把 P 的 MSE 训练 → token-level CE 穿过 Qwen 的短段 BPTT（P-only / P+LoRA）；数据是 gold prefix + 4–8 步 latent rollout。
2. **省算力？** 推理仍是完整 0.5B 每步，只省 lm_head；训练 BPTT 因要穿过 Qwen 反传，成本比只训 P 的 DAgger/一步 MSE 高（本实验每步约 1.3–3s，且 40 步仍 <1 分钟；但没省到推理）。没有证据表明当前 latent 版本达到“省算力且不输 token”。
3. **下游信息？** token 级 CE 没提升答案；P-only/ LoRA 的 CE 下降不代表任务正确率上升；下游算术信息仍未完全保住。需要继续或暂且承认 Qwen 端未解决。

## 5. 下一步

- 若继续 #3 Qwen：试 **更长/全量 BPTT（chunk 12–20）**、**从错误前缀采样**（DAgger 的 on-policy prefix + token CE）、**更大 LoRA 规模/全参**、**重新设计 latent 接口**（如 h→embedding 用残差/双流/多头）、或在 MAWPS 上先做 **验证集早停**以避免 test 过拟合式判断。
- 但不无限投入：先把 #3 标为“**tiny 成功；Qwen 端一步投影 17/30，DAgger/BPTT 未改善的已知缺陷**”，转入 **#4 分叉出口**、#5、#6、#7；之后有余力再回来。
- 更新活计划状态与 Round 6 日志。

## 6. 文件

- 脚本：`arch_test/qwen_latent_bptt.py`
- smoke：`qwen_latent_bptt_smoke{,2,3}.json/.log`；**对应 `_smoke*.pt` 未保存在归档中**（只保留 JSON/log；脚本仅在 eval 刷新 best 时保存，实际归档盘点为 0 个 `*bptt*.pt`）
- LoRA pilot：`qwen_latent_bptt_lora.json/.log`；`qwen_latent_bptt_lora.pt` 未保存（归档中不存在 `.pt/.lora`；如需续跑只能重训，JSON/log 可复核指标）
- 前序：`qwen_latent_proj.md`、`qwen_latent_dagger.md`、`latent_feedback.md`；计划：`VALIDATION_PLAN.md`

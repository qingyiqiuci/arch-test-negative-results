# 实验 #3e（Round 25 / B1–B5）：纯 latent 的强组合、新训练法、3-seed 补齐、T120 复核与成本实测

> **预注册时间**：2026-12-23 06:36（+08:00），写于本轮任何 B1–B5 GPU 运行之前；随后才写脚本/做 CPU 语法检查与 smoke。  
> **最终状态（2026-12-23 12:55）**：B1–B5 全部完成（P_rev T120 未补、M4a residp 未跑）。**B1 full-chain P+LoRA 16.00（负/中性）；B2 SS-ft 17.00（临界未过；T120 exploratory 70.33）、SS-scratch 15.67（负）；B3 DAgger 15.33（负）、short BPTT 15.67（负/中性）；B4 ensemble T120 69/120、P_rev T120 未完成；B5：P_obs 相对 token 不省 FLOPs（+0.18%）/不省 wall、去 lm_head 仅省 26.45% FLOPs/0.36% wall 且无 EOS、仍 17 vs 25。** → **没有方法严格超过 T30 3-seed mean 17.0；SS-ft 是唯一临界/exploratory 正信号；纯 latent 仍落后 token。** 详见 §8.7。
> **依据**：`ROUND25_PLAN.md` §B（B1–B5）；前置 `qwen_latent_v2.md`（#3d：P 集成 16/30、EMA β=.25 seed0 12/30、P_rev concat 10/10/11；旧 P 17/16/13、120 题 67/67/67；token 25/30、85/120）、`qwen_latent_proj.md`、`qwen_latent_dagger.md`、`qwen_latent_bptt.md`、`qwen_latent_hybrid.md`。  
> **性质**：Qwen2.5-0.5B-Instruct + MAWPS full LoRA 上的纯 latent 小规模 pilot；toy/small-scale，不宣称 AGI。  
> **不改** `FINAL_VERDICT.md` / `VALIDATION_PLAN.md` / `NEGATIVE_RESULT_RECORD.md`；负结果/失败/提前停止全部保留。  
> **GPU 纪律**：启动前看 `nvidia-smi`；used >9GB 先等；重训练（B1 full-chain）尽量等 used <7GB；任何时刻我最多 1 个 Qwen 进程；总 used ≤12GB；计时/bench（B5）尽量独占窗口（先与 lead 确认）。

## 0. 一句话（预注册；结果见 §6）

Round 25 §B 五件事，全部在**纯 latent 推理**（不喂 token embedding / 不用 argmax 锚点）下做：
- **B1 强组合**：**full-chain BPTT + P + LoRA**（从 prompt 起 24 步隐反馈、CE 穿过 Qwen 反传到 P 与全部 LoRA；固定 1 组超参，先 seed0 pilot，再 3 seeds；T30 3-seed mean >17 才 T120）。
- **B2 新训练法**：**scheduled-sampling P（SS-P）**——训练时用“gold 前一 token embedding 与 P 自己输出”的随机混合 `x=(1−α)·W_gold+α·P(h)` 喂入（α∈{0,.25,.5,.75,1}），得到混合前缀的 hidden 状态再回归 next-token embedding；推理仍是纯 `P(h)`。做 `SS-ft`（从 P_s 微调，50/50 teacher+SS，对齐 DAgger 配方）与 `SS-scratch`（从零在 teacher+SS 并集上训练）两个变体，各 3 seeds。
- **B3 3-seed 补齐**：**DAgger 3 seeds**（2 轮，400 行/轮，50/50 teacher+on-policy，800 步，lr 5e-4；与旧 seed0 配方一致）与 **短段 BPTT 3 seeds**（旧 smoke3 配方：chunk=8, s0_prob=.5, 24 步, lr 1e-5, P-only）。
- **B4 T120 复核（纯评估，不看 T30 门槛）**：已有 **P 集成**（1 个确定性预测器）与 **P_rev concat 3 seeds** 在 T120（n=120, 0–999, eval_seed=0）上评估；与旧 P 67/120、token 85/120 对照；不改变 T30 主判据。
- **B5 成本实测**：同一 KV-cache 循环（batch=1, T30, max_new=56, greedy）下 **token vs pure P** 的 wall-clock / FLOPs / 显存（含 lm_head 观测/EOS）：`token`（argmax→W[argmax]）、`P_obs`（纯 P + 每步 lm_head 观测/EOS，即当前 `run_proj`）、`P_nolm`（跳过 lm_head 的乐观下界，无 EOS 观测；按相同步数对齐）；同时报正确性（token 25/30、P 17/30）与“即使快也不够准”的边界。

此前最佳（纯 latent）：旧 P 30 题 **17/16/13**（mean 15.33；seed0 17）；120 题 **67/67/67**。token 参考：**25/30**、**85/120**。DAgger（seed0）17→17→16；短段 BPTT（seed0，P-only，smoke3）17→17→17；短段 P+LoRA（seed0）17→16→14；full-chain P-only（seed0）17→15。本轮要回答：**更强组合 / 新训练法能否把纯 latent 的 30 题均值抬过 17，或至少补齐 3-seed 证据；已有 120 题复核如何；纯 P 相对 token 到底省多少。**

**结果速览（12:55 最终；详见 §8）**：B1 full-chain BPTT+P+LoRA **17/16/15 = 16.00**（best 16.33）；B2 **SS-ft 18/17/16 = 17.00（严格未过 >17；T120 exploratory 71/71/69 = 70.33）**、SS-scratch 15/17/15 = 15.67；B3 DAgger **15.33**（round means 15.33/15.67/15.33）、short BPTT **15.67**；B4 ensemble T120 **69/120**、P_rev T120 未完成；B5 token 25/30 vs P_obs 17/30，P_obs decode FLOPs +0.18% vs token、ms/step −1.3% 噪声内，去 lm_head 仅 −26.45% FLOPs/−0.36% wall 且无 EOS。→ **无方法严格超过 17.0；SS-ft 是唯一临界/exploratory 正信号（T30 15.33→17.0、T120 67→70.33），但未确认超越、未追平 token（25/30、85/120）。**

## 1. 判据（沿用 #3d 预注册，不因结果修改）

- **T30**（`LF.select_rows(tok, data, report, n=30, length_min=10, length_max=40, eval_seed=0)`；索引同前 `[41,63,…,516]`）：指标 = **3-seed 平均正确数**。
  - **超越此前最佳** ⇔ 均值 **> 17.0**；**追平 token** ⇔ 均值 **≥ 25.0**。
- **T120**（`n=120, length_min=0, length_max=999, eval_seed=0`；与 T30 只重叠 14 行，非超集）：**> 67.0** = 超过旧 P；**≥ 77.0** = 明显超过（单侧二项 p≈0.04，描述性）；**≥ 85.0** = 追平 token。
- **T120 触发**：B1/B2/B3 方法若 **T30 3-seed 均值（主指标：最终 step / 最终 round）> 17.0** → 对其最终 checkpoints 跑 T120 3 seeds；≤17.0 → 不跑 T120，记负结果。B4 是明确要求的 T120 纯复核，**不设门槛**。
- **B1/B2/B3 主指标**：B1 = final step（60）的 T30 3-seed mean（另报各 eval step 的 best）；B2 = 训练后 P 的 T30 3-seed mean（SS-ft 与 SS-scratch 分别报；若两者任一 >17，则 T30 更高者进 T120）；B3 DAgger = round 2（final）的 T30 3-seed mean（另报 round0/1）；B3 短 BPTT = step 24 的 T30 3-seed mean（另报 step 0/12）。
- **多重比较**：本轮 B1/B2/B3 共约 5 个方法变体（B1 fullbptt+lora；SS-ft；SS-scratch；DAgger；shortbptt），均报告原始 T30；T120 只对过 T30 门槛者做确认；无 FWER 校正、不宣称总体显著；30 题 1 题 = 3.3pp，噪声大。
- **纯 latent 定义**（同 #3d，见 `qwen_latent_v2.md` §1）：推理反馈路径只喂投影连续向量 `P(h)`（或集成/EMA/P_rev），无 `W[argmax]`、无 `softmax@W`、无 gold/generated token embedding。B1 的 BPTT 训练用 gold token 作 CE 监督（不改变推理）；B2 的 α 混合只在**训练数据收集**时使用 gold token embedding，**推理不用**；B3 的 DAgger/BPTT 同理。`W` 仅用于训练目标、prompt 末 token 初始化（不用于本轮 B1–B3 推理）与指标。
- **正确性判定/评测**：一律 `qwen_latent_proj.run_proj`（或 `latent_feedback.Runner._summarize_row` 同源），`L.is_correct`，greedy，`max_new=56`，EOS 停；T30 选择 `eval_seed=0` 固定（不随训练 seed 变）。3 seeds = 训练随机性/初始化（P_s{seed}、batch 顺序、数据划分）的 seed 0/1/2；seed0 与旧单 seed 结果可对照（旧 `qwen_latent_proj.pt` 数值上等于 `qwen_latent_proj_s0.pt`，已核）。

## 2. B1：full-chain BPTT + P + LoRA（固定 1 组超参）

- **初始化**：P = `qwen_latent_proj_s{seed}.pt`；Qwen+adapter = `ckpt_QM8_MAWPS_full_s0/adapter.pt`（r=32, α=64）。**可训练**：P（~0.92M）+ 全部 336 个 LoRA 张量（~17.6M）；其余冻结。
- **训练目标（full-chain from prompt）**：对每条 train row（1074 条，`build_train_rows`，max_len=64）：`prefix = prompt`（不喂任何 gold CoT token），`h_0` = prompt 末 hidden（预测 `t_0`）；对 `k=0..S−1`：`x_k = P(h_k)`（bf16）→ Qwen（cache 追加 1 token）→ `h_{k+1}, logits`；`CE(logits, t_{k+1})`；MSE 正则 `mse_w·MSE(x_k, W[t_k])`；`S = min(24, L_t−1)`（**chunk=24**；93.6% 行 `L_t−1 ≤ 24` 全覆盖，>24 的行只训前 24 步；EOS 作为最后一个 target 进入 CE）。
- **超参（固定，不扫）**：`steps=60`，`chunks_per_step=2`（每步 2 条随机 train row，梯度累积后 1 次 step），`s0_prob=1.0`（始终从 prompt 起），`lr(P)=2e-5`，`lr_lora=2e-5`，`mse_w=0.5`，AdamW wd=1e-4，cosine 到 0.1×，梯度裁剪（P+LoRA 全局 norm）1.0，`bs` 概念=2 rows/step。训练 RNG：`np.random.default_rng(seed+77)` 选 row。  
  - 选 `lr_lora=2e-5` 的理由：旧短段 P+LoRA（lr_lora 5e-5、40 步、chunk6）17→16→14 偏激进；full-chain 60 步 × 2 chunks 的更新更多，故取与 P 相同的保守 lr；**不扫网格**。旧 full-chain P-only 用 lr 2e-5、60 步、chunk24、2 chunks/步、mse_w .5，是直接对照。
- **评测**：T30，step 0/20/40/60 各评一次；主指标 = step 60（final）的 3-seed mean；记录各 step 的 correct、per-row、teacher-val 无关。保存每个 seed 的 best（按 T30 correct）与 final 的 P state + LoRA state（`qwen_latent_v3_fullbptt_lora_s{seed}_{best,final}.pt/.lora`）。
- **先 pilot**：先 `--seeds 0` 跑 seed0；若进程/显存稳定、无 NaN，则按预注册跑 seeds 1,2（无论 seed0 好坏，只要时间/GPU 允许）；若 seed0 出现崩溃/NaN，先修稳定性问题（不改超参）再跑。
- **T120**：仅当 final 3-seed mean >17.0 → 用 final checkpoints 评 T120 3 seeds（`--eval_only` 模式或单独小脚本）。若通过，再按 B5 口径测成本。
- **预期/风险**：旧 full-chain P-only 已 17→15；CE 很小（gold 前缀下近 0）、梯度弱；LoRA 可能过拟合/漂移。预期负风险高，但这是“最强组合”的必做检验。若负，结论限定为“该固定组合/预算下负”，不写“full-chain BPTT 不可行”。

## 3. B2：scheduled-sampling P（SS-P；纯 latent 推理的新训练法）

- **数据收集（每个 seed 用该 seed 的 P_s{seed} 作为行为策略）**：rollout rows = DAgger 同款 400 条（`cand = [r for r in train_rows if 10 <= len(r["t_ids"]) <= 28]`；`random.Random(seed+5).shuffle(cand)`；取前 400）。对每行：prompt 前向（no_grad）得 `h_0`；对 `j=0..L_t−2`：记录 `(h_j, W[t_j])`；若 `j < L_t−2`，抽 `α_{j+1} ~ Uniform{0, 0.25, 0.5, 0.75, 1.0}`（iid，`random.Random(seed+9001)`），令  
  `x_{j+1} = (1−α)·W[t_j] + α·P_s(h_j)`（fp32，再 cast bf16 作为 `inputs_embeds`），喂 Qwen（cache）得 `h_{j+1}`。  
  α=0 → 纯 teacher 输入；α=1 → 纯 P_s on-policy 输入；中间 = 混合前缀。→ 约 6945 个 SS 对/seed（与 DAgger 同量）。
- **训练变体（各 3 seeds；seed0/1/2 用各自的 SS 数据）**：
  - **`SS-ft`（主）**：init P_s{seed}；每步 batch 1024 = 512 个 teacher 对（`extract_pairs` 全 1074 行、按 seed 90/10 行划分后的 train 对）+ 512 个 SS 对；`steps=800`，`lr=5e-4` cosine，wd 1e-4，`bs=1024`，AdamW；与旧 DAgger `train_mixed` 完全同配方，**唯一差别**：on-policy 对 → 混合-α 对。评测 T30；保存 `qwen_latent_v3_ss_ft_s{seed}.pt`；teacher-val MSE/cos（held-out 行）。
  - **`SS-scratch`（次/探索）**：P 从零初始化；训练数据 = teacher 对（19430）∪ SS 对（~6945）；按行 90/10（seed）划分 train/val；`steps=2500`，`bs=1024`，`lr=1e-3` cosine，wd 1e-4；评测 T30；保存 `qwen_latent_v3_ss_scratch_s{seed}.pt`。
- **推理**：纯 `P(h)`（`run_proj`），**无 α、无 gold、无 token anchor**；α 只存在于训练数据收集。
- **判据**：T30 3-seed mean >17.0 才算超越；两变体任一 >17 → 更高者进 T120 3 seeds（用其保存的 checkpoints）；否则负结果。
- **风险**：DAgger 已显示 on-policy 数据只改 MSE 不改答案；SS 的混合状态是“更软”的 on-policy，可能同样无效；若 SS-ft ≈ DAgger（17→17→16 附近）则说明不是数据分布问题。收集 400 行/seed 预计 3–6 分钟（共享 GPU 更久）。

## 4. B3：3-seed 补齐

### B3a DAgger 3 seeds（2 轮）
- 初始化 P_s{seed}；teacher 对 `extract_pairs`（19430；一次抽取、各 seed 按行 90/10 划分）；rollout rows 400 条（`10≤len(t_ids)≤28`，`random.Random(seed+5)` shuffle）；每轮：用当前 P 做 on-policy rollout（no_grad，`P(h)` 反馈，~6945 对）→ `train_mixed`：每步 512 teacher + 512 on-policy，`steps=800`，`lr=5e-4` cosine，wd 1e-4，`bs=1024`，`seed=seed+rd`；每轮后评 T30（round0 也评）并记 teacher-val MSE/cos；round0/1/2 都记录；保存每 seed 的 best P（按 T30）到 `qwen_latent_v3_dagger_s{seed}.pt`。
- **主指标**：round 2（final）T30 3-seed mean；T120 仅当 final mean >17.0（用 final 轮 checkpoint；不因 round1 偶然 >17 而挑 round1；round1 数字仍报告）。
- **seed0 对照**：旧 `qwen_latent_dagger.json`（17→17→16，val cos .99595/.99715）；旧 `qwen_latent_proj.pt` ≡ `qwen_latent_proj_s0.pt`（已核逐位相等），同配方/同 RNG 下应可复现；若因 CUDA 非确定性有 1 题差异，如实记录。

### B3b 短段 BPTT 3 seeds（P-only，旧 smoke3 配方）
- 初始化 P_s{seed}；`chunk=8`，`s0_prob=0.5`（一半从 prompt 起、一半随机 chunk start），`steps=24`，`chunks_per_step=2`，`lr=1e-5`，`mse_w=0.5`，P-only（LoRA 冻结），AdamW wd 1e-4，cosine 到 0.1×，clip 1.0；每 12 步评 T30（step 0/12/24）；保存 final P 到 `qwen_latent_v3_shortbptt_s{seed}.pt`。
- **主指标**：step 24 T30 3-seed mean；T120 仅当 >17.0。seed0 对照旧 smoke3（17→17→17）。
- 旧 `qwen_latent_bptt_smoke3.json` 是 P-only、`proj_in=qwen_latent_proj.pt`（=P_s0）；新脚本 seed0 同配方同 RNG 应复现。

## 5. B4：T120 复核（纯评估；不看 T30 门槛）

- 用已有 `qwen_latent_v2.py`（不改代码）：  
  `python arch_test/qwen_latent_v2.py --method ensemble --n 120 --device cuda` → `qwen_latent_v2_ensemble_120.json/.log`（确定性 1 个预测器：`mean(P_s0,P_s1,P_s2)`）；  
  `python arch_test/qwen_latent_v2.py --method prev --n 120 --archs concat --device cuda --skip_train` → `qwen_latent_v2_prev_120.json/.log`（3 seeds，载入 `qwen_latent_v2_prev_s{0,1,2}.pt`）。
- 报告：correct/120、per-seed、per-row；与旧 P 67/67/67、token 85/120 对照；是否 >67 / ≥77 / ≥85；同时保留 T30 结果（ensemble 16/30、P_rev 10/10/11）与“未过 T30 主判据”的结论；T120 若更好/更差都如实写。不改变 T30 主判据、不据此称超越。
- 预计：ensemble 1×~100s + P_rev 3×~100s ≈ 7 分钟（空闲 GPU）；共享 GPU 可能 15–30 分钟。

## 6. B5：同缓存循环成本实测（token vs pure P）

- **实现**：`qwen_latent_v3_cost.py`；同一 Qwen+adapter、同一 `DynamicCache` 单 token 循环、batch=1、T30（30 行）、`max_new=56`、greedy、bf16 `inputs_embeds`；三个模式：
  1. `token`：每步 `nxt = argmax(logits)`，`e = Wf[nxt]`（bf16）→ 下一步；EOS 停（token 反馈基线；应复现 25/30）；
  2. `P_obs`：每步 `nxt = argmax(logits)`（**仅用于 EOS 停止/观测**），`e = P_s0(h_post)`（bf16）→ 下一步；EOS 停（= `run_proj` 的真实纯 P 成本；应复现 17/30）；
  3. `P_nolm`（乐观下界）：**跳过 lm_head**（临时把 `m.lm_head` 换为 `Identity`，只用 backbone hidden；或等价的 `m.model` 前向），`e = P_s0(h_post)`；**无 EOS 观测** → 每行按 `P_obs` 同一步数运行（等 token 预算）；同时另报“固定 max_new=56 不停”的总成本（无 EOS 的真实部署代价，若可行）。
- **指标**：每模式 wall-clock（CUDA events，逐行计时；先 warmup 2 行；行间交错/重复以减轻共享 GPU 噪声）、总/每行/每生成 token 的 ms、步数、生成 content tokens；**FLOPs**：用 `torch.utils.flop_counter.FlopCounterMode` 实测（至少对代表性子集/整段循环），并给解析对照（Qwen2.5-0.5B 主体 + lm_head 151936×896）；`torch.cuda.max_memory_allocated`；lm_head 调用次数/步数；EOS 次数。
- **计时窗口**：尽量在无其他 GPU 进程时做（先问 lead / 看 nvidia-smi）；若只能共享，明确标注“共享 GPU，仅相对比较，不作性能承诺”；交错运行 2 轮取中位数/均值并报波动。
- **正确性校验**：`token` 复现 25/30（与 `qwen_latent_hybrid.json` token 逐题一致）；`P_obs` 复现 P_s0 17/30（与 `qwen_latent_proj_seeds.json` seed0 逐题一致）；`P_nolm` 与 `P_obs` 的前 N 步反馈向量/hidden 一致（`Identity` 不改变 backbone）。
- **预期**：`token` 与 `P_obs` 都每步跑完整主干+lm_head → 差距应很小（仅 token embedding lookup vs P 前向）；`P_nolm` 省掉 lm_head（~0.27 GFLOP/步，约占每步 FLOPs 的 ~20% 量级，待实测），但失去 EOS 观测；即使快，纯 P 17/30 vs token 25/30，**准确率仍落后**。结论按实测写，不夸大。

## 7. 执行顺序、GPU 预算与止损

| 顺序 | 项 | 命令（计划） | 预计（空闲 GPU） |
|---|---|---|---|
| 1 | B4 T120 复核 | `qwen_latent_v2.py --method ensemble/prev --n 120 ...` | ~7 min |
| 2 | B1 pilot seed0 | `qwen_latent_v3_bptt.py --tag fullbptt_lora --seeds 0 --train_lora ...` | ~8–12 min |
| 3 | B1 seeds 1,2 | 同上 `--seeds 1,2`（或一次性 0,1,2） | ~16–24 min |
| 4 | B2 SS-P 3 seeds | `qwen_latent_v3_ss.py --seeds 0,1,2 --variants ft,scratch` | ~15–30 min |
| 5 | B3a DAgger 3 seeds | `qwen_latent_v3_dagger.py --seeds 0,1,2` | ~30–45 min |
| 6 | B3b short BPTT 3 seeds | `qwen_latent_v3_bptt.py --tag shortbptt --seeds 0,1,2 ...` | ~6–10 min |
| 7 | B5 cost bench | `qwen_latent_v3_cost.py`（尽量独占窗口） | ~5–15 min |
| 8 | T120（若有方法 T30>17） | 对应 eval-only 命令 | ~6–10 min/方法 |

- **止损**：B1 若 pilot seed0 出现不可恢复的 NaN/OOM → 修稳定性后重试一次；若仍失败，记录失败（不无限调参）。B1/B2/B3 若 T30 mean ≤17 → 不跑 T120，记负结果。B2 若 SS-ft 与 SS-scratch 都 ≤17 → 负结果；不追加更多 α/init 网格（除非 lead 明确要求）。B3 两项按旧配方完成 3 seeds；不扩网格。B5 只做 3 个模式；不扩到更多模型/序列长度。
- **风险**：共享 GPU 噪声/被抢显存/超时；B1 full-chain + LoRA 显存与时间；B2 SS 数据收集较慢（400 行×~17 步/seed）；B3 DAgger 每轮 ~5 min/seed；计时受并行任务影响；所有结论仅限本模型/数据/预算，不写“纯 latent 不可行”。

## 8. 结果（最终；2026-12-23 12:55）

### 8.1 环境 / 审计
- **预注册 06:36**；脚本 `qwen_latent_v3_lib.py`、`qwen_latent_v3_bptt.py`、`qwen_latent_v3_dagger.py`、`qwen_latent_v3_ss.py`、`qwen_latent_v3_cost.py` 06:37–06:40 写完；`py_compile` 5/5 OK；`import` OK。
- **CPU smoke 12/12 通过**（`qwen_latent_v3_smoke_cpu.py` → `qwen_latent_v3_smoke_cpu.json/.log`；CPU 上加载 Qwen+adapter，无 CUDA kernel）：S1 `eval_on` row0 与旧 seed0 一致；S2 `collect_ss(α=0)` 与 teacher-forced `extract_pairs` 对齐（T 逐位相等；H cos_min .99982、mean_abs .0775、max 1.5；hidden norm ~226 的 prefill-vs-incremental bf16 舍入差）；S3 `collect_ss(α=1)` == `collect_dagger` on-policy 对逐位相等；S4 混合 α shapes/counts 正确（2 行 33 对、31 次转移）；S5 `train_mixed`/`train_scratch` tiny CPU 运行 finite；S6 cost 循环：`P_nolm` hidden 与 `P_obs` maxdiff=0（20 步），`P_obs` row0 复现旧 seed0，`token` row0 复现旧 token；S7 `FlopCounterMode`：每 decode step `P_obs−P_nolm` = **272.269M = lm_head 解析值 2×896×151936**（CPU 20 步：decode_obs 19474.055M、decode_nolm 14300.938M，总差 5173.12M=19×lm_head）；S8 T30/T120 选择索引与旧 JSON 一致。
- **GPU 状态**：06:30–06:40 共享 GPU used 5.1→**11.2GB**/16.3GB、利用率 82–96%（RL 2×顺序 520 + exit 31.6M + jepa perceiver + D10 + fork pilot 等）；按 lead 指示 used>9GB 不启动，**等待 used<7GB 且进程少**再跑 B4/B1…；截至 06:40 尚无本轮 GPU 结果。
- **B1 BPTT 梯度路径 CPU 复核**（06:53，`chunk_loss` 在 CPU 上对真实 Qwen+LoRA 反传）：chunk=3 → ce 1e−6、mse 1.06e−6、P grad_norm 5.5e−5、LoRA grad_norm 5.9e−5（336 个 LoRA 张量均有 grad、全部 finite）；chunk=10 → ce 1.37e−4、mse 3.9e−6、P grad_norm 8.99e−3、LoRA grad_norm 9.16e−3，finite。→ full-chain P+LoRA 反传图在 CPU 上已跑通；一般 chunk 的 CE/梯度很小（与旧 full-chain 日志一致），但 pilot 实际训练出现偶发 hard-chunk 尖峰（见 §8.2）。
- **实际时间线（+08:00）**：06:36 预注册；06:37–06:40 脚本；06:40 CPU smoke 12/12；06:42–06:48 B4 ensemble T120（69/120）；06:48–06:57 P_rev T120 seed0（lead 按计划停掉，无结果）；07:10–07:37 B1 seed0 pilot；07:56–08:37 B2 SS 3 seeds；08:37–09:38 legacy replica 独占窗口（我只做 CPU）；09:39–10:06 SS-ft T120 exploratory（71/71/69）；10:06–12:03 B3 DAgger 3 seeds；12:13–12:19 B5 cost（独占 quiet slot）；12:19–12:34 B1 seeds 1,2；12:34 首跑 short BPTT 崩溃；12:38–12:50 short BPTT 3 seeds 重跑成功。全程我最多 1 个 Qwen 进程；共享 GPU used 多在 5–12GB（10:11–10:13 曾因其他 job 达 15.7GB，随后回落；未 OOM）。
- **本轮修过的 bug（均只影响新脚本/我自己的 v2 脚本，不涉旧结果）**：① `qwen_latent_v3_{bptt,dagger,ss,cost}.py` 与 `add_base_args` 的 `--out` 重复定义 → 删除重复（06:37–07:10）；② `qwen_latent_v2.do_ensemble` 对 n=120 仍套 T30 阈值 → 已修（n=120 用 `classify_t120`），`qwen_latent_v2_ensemble_120.json` verdict 已更正、log 注明；③ `qwen_latent_v3_lib.sha_or_none(None)` → 返回 None（short BPTT 首跑崩溃原因，见 §8.4；crashed log 保留）；④ 其余无。

### 8.2 B1 full-chain BPTT + P + LoRA（T30）
| seed | step0 | step20 | step40 | step60 (final) | best | 备注 |
|---|---:|---:|---:|---:|---:|---|
| **0（pilot）** | **17** | **16** | **17** | **17** | 17@step0 | 总 1605.1s（step0 eval 160.1s；train 1442.9s ≈ 16s/step；eval 20/40/60 = 162.6/150.6/158.2s；共享 GPU）。CE 多数 ~1e−5、MSE last-50≈2e−5、grad_norm 均值 11.25/最大 310（偶发尖峰，裁剪 1.0）、无 NaN；`qwen_latent_v3_fullbptt_lora_s0_{best,final}.pt/.lora` 已存；`qwen_latent_v3_fullbptt_lora_30.json/.log`（06:37 时 `--out` 重复参数 bug 已修；正式运行 07:10:41 启动） |
| 1 | 16 | **17** | 16 | **16** | 17@20 | 总 ~12min（train 465.9s ≈ 8s/step；eval 60.5/56.2/27.2/20.3s）；grad_norm 均值 34.8/最大 934.6；CE last-50 .621；无 NaN；`..._s1_{best,final}.pt/.lora` |
| 2 | 13 | **15** | 15 | **15** | 15@20 | 总 ~7min（train 324.0s；eval 21.0/23.1/31.4/35.7s）；grad_norm 均值 86.8/最大 4308.3（尖峰，裁剪 1.0）；CE last-50 .240；无 NaN；`..._s2_{best,final}.pt/.lora` |
| **mean** | **15.33** | **16.00** | **16.00** | **16.00** | **16.33** | final mean 16.0 / best-per-seed mean 16.33，**均不 >17.0 → 不触发 T120** |

- **pilot 结论（seed0）**：17 → 16 → 17 → 17，**final 17/30，没有超过 17**；best=17@step0（训练没有带来高于起点的 T30）。训练稳定（无 NaN、无 OOM），但 CE 多数近 0、少数 hard chunk 偶发大 CE/梯度尖峰（见下）；对 T30 是“先 −1 再回 17”的噪声级变化。按预注册继续 seeds 1,2 以给 3-seed mean（不因 pilot 中性而提前停；若 GPU 持续 >12GB 风险则等窗口）。
- **pilot 细看**：step0→step60 正确集合：丢 idx 266、得 idx 483（both 16；总数仍 17）；生成质量变差：立即重复率 .042→**.116**、最长同 token run 5→**43**、正常 EOS 30→**26** 行、平均 tokens 21.1→**26.8**、top1 .963→.936、熵 .11→.27；即 P+LoRA 训练后**答案数不变但输出稳定性下降**（与 P_rev 退化方向一致，幅度较轻）。训练统计：60 步/120 chunks，CE 多数 ~1e−5（last-50 均值 .509，因少数 hard chunk CE 很大），MSE last-50 ≈ 2.0e−5；**grad_norm 均值 11.25、最大 310**（多数步 ~1e−3，偶发尖峰；裁剪到 1.0）；无 NaN。
- **3-seed 最终（12:34 合并；`qwen_latent_v3_fullbptt_lora_30.json/.log`，seeds1,2 来自独立 `..._s12_30.json`，已由 `qwen_latent_v3_merge_b1.py` 合并）**：**final [17,16,15] → mean 16.00；best-per-seed [17,17,15] → mean 16.33**（旧 P 3-seed mean 15.33 → +0.67/+1.00）；**未 >17.0 → 不触发 T120，判读：负/中性（未超过）**。
- **逐 seed 细看**：s0 final 17（both 16；丢 idx266、得 idx483；输出退化：repeat .042→.116、maxrun 5→43、EOS 30→26、mean_tok 21.1→26.8、top1 .963→.936）；s1 final 16（both 14；得 idx75,265、丢 idx430,483；输出反而更稳：repeat .063→.029、maxrun 36→3、EOS 30、mean_tok 23.6→20.8、top1 .949→.961；step20 曾 17）；s2 final 15（both 13；得 idx75,310、无丢；step0 13→step20 15 并保持；输出退化：repeat .032→.088、maxrun 4→33、EOS 30→26、mean_tok 21.8→26.4）。→ 3-seed 正确并集 18 = 旧 P 并集 18（新增 265、丢 266；交集 17）。**B1 对 seed2 有 +2 的改善，但 s0/s1 未升；总体均值 16.0 未过 17。** 输出稳定性 mixed（s0/s2 退化、s1 改善）。
- **T120**：final mean 16.0 不 >17，**不触发**。

### 8.3 B2 SS-P（T30）
| 变体 | s0 | s1 | s2 | mean | teacher-val MSE/cos | T120 |
|---|---:|---:|---:|---:|---|---|
| **SS-ft** | **18** | **17** | **16** | **17.00** | 2.34e−6 / .99604；1.67e−6 / .99722；1.85e−6 / .99699 | mean=17.0 **不 >17.0** → 按预注册**未触发**；**exploratory T120 = 71/71/69 → mean 70.33**（>67 是；≥77 否；≥85 否；见下） |
| **SS-scratch** | 15 | 17 | 15 | 15.67 | 7.03e−6 / .98802；4.79e−6 / .99193；5.90e−6 / .99049 | 未触发 |

- **运行**：`python arch_test/qwen_latent_v3_ss.py --seeds 0,1,2 --variants ft,scratch --device cuda`，07:56:06–08:37:21（总 2394.1s；共享 GPU：2 RL T3 + 我，toys 暂缓 ~20min 后回归）。teacher 抽取 74.2s；SS 收集 s0/s1/s2 = **423.3 / 701.9 / 799.6s**，SS 对 6945 / 6967 / 6974；α 计数近似均匀（s0: 0:.1308/.25:1214/.5:1318/.75:1328/1:1377；s1: 1359/1315/1288/1323/1282；s2: 1273/1330/1330/1345/1296）；SS-ft 训练 ~1.5–1.8s、eval 43.5/88.7/63.4s；SS-scratch 训练 ~2.4–3.4s、eval 46.0/108.2/42.6s。`qwen_latent_v3_ss_30.json/.log`；checkpoints `qwen_latent_v3_ss_{ft,scratch}_s{0,1,2}.pt`。
- **SS-ft（主）逐 seed vs 对应 P_s**：17→**18**（+1）、16→**17**（+1）、13→**16**（+3）→ **3-seed mean 15.33 → 17.00（+1.67）**；**每个 seed 都高于其初始 P_s**。正确集合：s0 both 17 + only SS [483]；s1 both 15 + only SS [75,265] − only P [430]；s2 both 13 + only SS [75,310,338]。**3-seed 正确并集 20 行 > 旧 P 并集 18 行**：新增 [265, 338]、不丢旧并集任何一行（旧 P 并集 18 全在 SS-ft 并集内）——与 ensemble/P_rev “只丢不增”不同。
- **SS-ft 输出统计（s0/s1/s2 vs P_s）**：立即重复率 .034/.050/.049 vs .042/.063/.032；正常 EOS 30/29/29 vs 30/28/30；top1 .970/.966/.961 vs .963/.949/.960；平均 tokens 21.1/22.4/22.4 vs 21.1/23.6/21.8；**没有 P_rev/B1 那种退化**。teacher-val cos **.9960/.9972/.9970**（优于 P 的 .9888/.9925/.9911；与 DAgger round1 的 .99595 相当），MSE 1.67–2.34e−6。
- **SS-scratch（次）**：15/17/15 → mean 15.67（+0.33）；并集 18 = 旧 P 并集 18（新增 265、丢 266）；val cos .988–.992；未提升 → 负结果（从零在 teacher+SS 上训练不如 P 配方 + SS 微调）。
- **判据对照（严格）**：预注册“超越此前最佳”要求 T30 3-seed mean **>17.0**；SS-ft **恰为 17.0（与旧最佳 seed0 打平，未严格超过）** → 按预注册**未过门槛、不触发 T120**，不能称“确认超越”。**但**这是本轮唯一正信号：3-seed mean 从 15.33 升到 17.0、每 seed 均提升、并集 20>18 且新增 2 题、val 嵌入更好、输出未退化。**拟在 lead 的 replica 窗口结束后做 SS-ft T120 3 seeds 作为“预注册外探索性复核”**（不改变 T30 未严格过线的判定；报告将明确写“T30=17.0 未 >17.0；T120 为探索性”）。SS-scratch 不进 T120。
- **新增/丢失题的性质**（SS-ft vs P_s）：新增都是算术/分数题——s0：idx483（`84/20 = 42/10`，gold 21/5，等价分数）；s1：idx75（`22*16=352`，P_s1 原错）、idx265（`53/11` 分数）、丢 idx430（`128+91=219`→SS 写成 319，简单加法滑落）；s2：idx75、idx310（`29*2=58`）、idx338（`26/8`，gold 13/4）。→ SS-ft 主要修回分数/乘法题，代价是 s1 丢 1 道加法题。
- **T120 exploratory 计划（窗口后运行；先记录）**：`qwen_latent_v3_ss.py --eval_only --variant ft --n 120 --seeds 0,1,2 --device cuda` → `qwen_latent_v3_ss_120.json/.log`。T120 = n=120, 0–999, eval_seed=0（与旧 P 67/67/67、token 85/120 同集合）；报告各 seed correct/120、mean、per-row；>67 = 方向性超过旧 P，≥77/≥85 仅作描述性锚点。**性质：预注册外 exploratory**——T30 严格判据未过（17.0 不 >17.0），故不称“确认超越/架构追平 token”；仅作为“临界正向信号在 120 题上是否延续”的补充证据。SS-scratch 不跑 T120。
- **T120 exploratory 结果（09:39:10–10:06:17；3 seeds 顺序，1 个 Qwen；总 ~27min，共享 GPU）**：`qwen_latent_v3_ss_120.json/.log`。**SS-ft：71 / 71 / 69 → mean 70.33/120（58.6%）**；旧 P 67/67/67（55.8%）→ **+4/+4/+2，mean +3.33 行（+2.8pp）**；token 85/120（−14.7 行，−12.2pp）。判据：**>67 是（exceeds_old_p=true）；≥77 否（clearly=false）；≥85 否（matches_token=false）**。逐 seed vs 旧 P_s：s0 both 67 / only SS **4** / only P 0（严格超集）；s1 both 66 / only SS 5 / only P 1；s2 both 66 / only SS 3 / only P 1。**并集：SS-ft 76 行 ⊃ 旧 P 并集 73 行**（新增 [158,265,460]，不丢旧并集任何一行）；vs token 并集 85：both 70 / SS-only 6 / token-only 15。输出未退化（EOS 117/112/117 of 120；hash4 120/117/120；top1 .972/.968/.970；repeat .055/.080/.051；mean tokens 21.1/22.7/21.6）。→ **探索性方向：SS-ft 在 120 题上比旧 P 好（+2.8pp）、但未达“明显超过”（≥77）更未追平 token（85）；且 T30 严格 gate 未过（17.0 不 >17.0），所以仍只作 exploratory 正信号，不称“确认超越”。**

### 8.4 B3 3-seed 补齐（T30）
| 方法 | seed | round0/step0 | round1/step12 | round2/step24 (final) | best |
|---|---|---:|---:|---:|---:|
| **DAgger** | 0 | 17 | 17 | **16** | 17@1 |
| **DAgger** | 1 | 16 | 16 | **15** | 16@1 |
| **DAgger** | 2 | 13 | 14 | **15** | 15@2 |
| **DAgger** | **3-seed mean** | **15.33** | **15.67** | **15.33** | **16.00** |
| **short BPTT** | 0 | 17 | 17 | **17** | 17@0 |
| **short BPTT** | 1 | 16 | 16 | **17** | 17@24 |
| **short BPTT** | 2 | 13 | 13 | **13** | 13@0 |
| **short BPTT** | **3-seed mean** | **15.33** | **15.33** | **15.67** | **15.67** |

- **DAgger 运行**（10:06:29–12:04，总 7028.3s ≈ 117min，1 个 Qwen，共享 GPU）：teacher 抽取 272.1s；每 seed 400 rollout rows（len 分位 [16,18,20]/[16,19,20]/[16,18,20]）、~6945–6974 on-policy 对/轮；收集耗时（s0 r1/r2、s1 r1/r2、s2 r1/r2）= 829.4/630.9、920.8/1112.7、1426.3/848.5；训练 1.4–2.2s/轮；eval 42.9–164.2s。`qwen_latent_v3_dagger_30.json/.log`；checkpoints `qwen_latent_v3_dagger_s{0,1,2}_{best,final}.pt`。
- **seed0 完整复现旧单 seed 记录**：17→17→16；val MSE 6.583e−6→2.397e−6→1.690e−6，cos .98882→.99595→.99715（旧 JSON：17→17→16；2.40e−6/.99595；1.69e−6/.99715）→ parity 通过。seed1：16→16→15（val cos .99249→.99721→.99778）；seed2：13→14→15（val cos .99105→.99648→.99764）。
- **判读**：3-seed mean 15.33→15.67→15.33（final = 旧 P 的 3-seed mean 15.33；best-per-seed mean 16.00）；**未超 17.0 → 不触发 T120，负结果**。每 seed 的 teacher-val MSE 单调下降、cos 单调升到 .997–.998，但 T30 不升（s0 17→16、s1 16→15、s2 13→14→15）→ 3 seeds 确认旧结论：**embedding 回归变好 ≠ 递归下游正确率变好**；DAgger 只是把 P 拟合得更准，没有修复 token 级算术决策/暴露偏差。正确并集 round0 18、round1 19、round2 19（无实质扩展）。
- **short BPTT 3 seeds（完成）**：`--tag shortbptt --chunk 8 --s0_prob 0.5 --steps 24 --chunks_per_step 2 --lr 1e-5 --mse_w 0.5 --eval_every 12`（P-only，旧 smoke3 配方）。**seed0 17→17→17 完整复现旧 smoke3**；seed1 16→16→**17**（step24 +1，新增 idx265、无丢）；seed2 13→13→13。**final/best [17,17,13] → mean 15.67**（P 3-seed mean 15.33 → +0.33）；**未 >17 → 不触发 T120，负/中性**。正确并集 19 > 旧 P 并集 18（新增 [265]、不丢旧并集）；输出稳定（repeat .035/.068/.025；EOS 29/28/30；mean_tok 22.2/23.6/21.6；top1 .957/.953/.965；hash4 30/30/30），**无 P_rev/B1 式退化**。训练：CE last-50 3.1e−4/.0108/4.7e−5；MSE ~3–5e−6；grad_norm 均值 .033/4.61/.0046、最大 .268/109.4/.025；无 NaN。`qwen_latent_v3_shortbptt_30.json/.log`；`qwen_latent_v3_shortbptt_s{0,1,2}_{best,final}.pt`。
- **首轮 short BPTT 崩溃/修复记录**：12:34:41 首跑在 seed0 完成 24 步（17→17→17）后、写最终 checkpoint 元数据时崩溃：`sha_or_none(best_lora=None)`（P-only 无 LoRA → `Path(None)` TypeError）；**当时未写完整 JSON**。已修 `qwen_latent_v3_lib.sha_or_none`（None/'' → None）；首跑日志保留为 `qwen_latent_v3_shortbptt_30_crashed_save.log`；12:38:55 重跑 3 seeds（总 668.8s，12:50 完成）成功并落盘。seed0 重跑仍 17→17→17，与崩溃前一致；无结果丢失（首跑未产生可用最终 JSON）。

### 8.5 B4 T120 复核
| 方法 | 正确/120（各 seed） | mean | >67? | ≥77? | ≥85? | 备注 |
|---|---|---|---:|---|---|---|
| 旧 P（参考） | 67/67/67 | 67.0 | — | — | — | `qwen_latent_proj_seeds_120.json` |
| token（参考） | 85 | 85.0 | — | — | 追平 token | 非纯 latent |
| **ensemble** | **69**（确定性 1 个预测器） | **69.0** | **是（+2）** | 否 | 否 | T30=16/30<17 → 仅复核、**不算确认超越**；69/120 vs 旧 P 67、token 85；比各单 seed（67）+2；正确集仍 ⊆ 旧 P 3-seed 正确并集（73 行），**无新题**；vs P_s0: both 66 / only ens 3 / only P 1。耗时 333.0s（共享 GPU）。`qwen_latent_v2_ensemble_120.json/.log`（注：do_ensemble 原先对 120 行也套 T30 阈值，已修脚本并更正 JSON verdict；T120 阈值：>67 是、≥77 否、≥85 否） |
| **P_rev concat** | **未完成（中止）** | — | — | — | — | T30=10/10/11 远低；`--skip_train` 只跑到 seed0 中途（06:48:27–06:57，>8min 未完成）即被 lead 按计划停掉以让出独占窗口；**无新落盘/无 T120 结果**。B4 P_rev T120 放最后或跳过（T30 10.33 远低；lead：可最后补 seed1/2 或不跑）。|

- **ensemble T120 细节**：69/120（57.5%），比旧 P 各 seed 67 多 2 题（vs P_s0: both 66 / only ensemble 3 / only P_s0 1；McNemar 精确双侧 p=0.625，不显著）；正确集仍是旧 P 3-seed 正确并集（73 行）的**子集**（无新题；old-union-only 4）；vs token 85/120 仍差 16 题（−13.3pp）。T30=16/30<17 → 按预注册**不算确认超越**，仅作“120 复核比单 seed 略好但未追平 token”的记录。
- **GPU 时间线**：06:42–06:48 ensemble T120（333.0s）；06:48–06:57 P_rev T120 seed0（中止，无结果）；06:57 起 lead 宣布**独占窗口**（toy 计时/kernel/bench），我只做 CPU/报告，等窗口结束通知后按 B1→B2→B3→B5 开跑（最多 1 个 Qwen）。

### 8.6 B5 成本实测
**运行**：`python arch_test/qwen_latent_v3_cost.py --device cuda --repeats 2 --warmup_rows 2 --flops_rows 4`，**12:13:21–12:19:05（+08:00）lead 协调的独占 quiet slot**：启动前 GPU **366 MiB / 0% / 0 个 python**；运行期间仅本进程 1 个 GPU 进程（1 个 python）；结束后 **366 MiB / 0% / 0 python**。`qwen_latent_v3_cost.json/.log`（JSON 的 `window.gpu_before` 是模型加载后的 2759 MiB；wrapper/log 记录的真实 before=366 MiB）。B=1、T30 30 行、max_new=56、greedy、bf16 `inputs_embeds`、同一 `DynamicCache` 单 token 循环；轻量循环（仅 argmax/EOS 记账，不含 run_proj 的 softmax/熵/余弦等指标）；CUDA events 逐行、行间交错、2 repeats 取每行中位数；`FlopCounterMode` 4 行（整段 + prefill 单测 → 每 decode token FLOPs）。

| 模式 | 正确 | 步数 | content tokens | 总 ms（30 行） | 每行均值 ms | ms/step | 每 decode token FLOPs | lm_head? | EOS 可观测? | peak alloc GB |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `token`（argmax→W[nxt]） | **25/30** | 694 | 664（mean 22.13） | 25781.5 | 859.4 | **37.15** | **1027.682M** | 是 | 是（30/30 EOS） | 3.221 |
| `P_obs`（P(h)+lm_head 观测/EOS） | **17/30** | 663 | 633（mean 21.10） | 24219.0 | 807.3 | **36.53** | **1029.525M**（**+0.18% vs token**） | 是 | 是（30/30 EOS） | 3.244 |
| `P_nolm`（跳过 lm_head；无 EOS；与 P_obs 同步数） | 不可定义 | 663 | n/a | 24131.3 | 804.4 | **36.40** | **757.256M**（**−26.45% vs P_obs**） | 否 | 否 | 3.243 |

- **parity / 正确性**：`token` 25/30、`P_obs` 17/30，内容 `gen_ids` 与旧 `latent_feedback.json` token_feedback / `qwen_latent_proj_seeds.json` seed0 **逐题一致（mismatches=0）**；`P_nolm` 与 `P_obs` 的 hidden 序列（row0 全部步）**max abs diff = 0.0**（跳 lm_head 不改变 backbone）→ 循环/记录实现正确。`P_nolm` 无 lm_head→无 argmax/EOS，正确性不可定义（按 P_obs 同步数对齐）。
- **FLOPs（FlopCounterMode，4 行；prefill 单测后相减）**：每 decode token：token **1027.682M**、P_obs **1029.525M**、P_nolm **757.256M**。**P_obs 比 token 多 1.843M FLOPs（+0.18%，= P 的 0.92M 参数前向 ×2）；即 P_obs 相对 token 不省 FLOPs。** `P_obs − P_nolm = 272.269M/decode step = 2×896×151936`（lm_head 精确值；decode 总差 94.716G−69.668G = 25.049G = 92×272.269M）；**lm_head 占 P_obs decode FLOPs 的 26.45%**。prefill：token/P_obs 117.238G（4 行）、P_nolm 116.149G（4 行，少 4 个末位 lm_head）。
- **wall-clock（独占窗口，CUDA events；repeats=2，每行中位数；repeat 间相对波动 mean ~10%，所以 <~2–3% 差异在噪声内）**：总/每行：token 25781.5/859.4ms、P_obs 24219.0/807.3ms、P_nolm 24131.3/804.4ms。**逐行配对 per-step**：token 37.19 vs P_obs 36.71ms（P_obs **−1.31%**，仅 12/30 行更快，噪声内）；P_obs vs P_nolm 36.71 vs 36.47ms（**−0.66%**，12/30 行更快，噪声内）。**总时间 P_obs 比 token −6.06%（−1562ms）主要来自步数更少（663 vs 694，−4.5%；平均 content tokens 21.10 vs 22.13，输出短 ~1 token），不是每步更快**；归一化到每步后无实质差异。**P_nolm 总 wall 仅比 P_obs −0.36%（−87.6ms/30 行）**：省 26.45% FLOPs 几乎不转化为 wall 收益（lm_head 为 [1,1,896]×[896,151936] 的内存受限小矩阵乘，且每步 36–37ms 由主干/框架开销主导）。若 `P_nolm` 无 EOS 只能固定 56 步：粗估 30 行 ×55 feedback 步 × 36.4ms ≈ **62.9s（≈ P_obs 24.2s 的 2.6×）** → 去 lm_head 但丢 EOS 反而总 wall 更差。
- **显存（per-process peak）**：peak allocated token 3.221 / P_obs 3.244 / P_nolm 3.243 GB；reserved 3.276 / 3.299 / 3.297 GB（base ~2.655GB）→ 跳 lm_head **不省显存**。
- **B5 结论**：**`P_obs` 相对 `token` 不省 FLOPs（+0.18%）、不省 wall（每步 −1.3% 噪声内；总 −6.1% 仅因输出短）；去 lm_head 只省 26.45% decode FLOPs / ~0.4–0.7% wall（噪声内）、不省显存，且失去 EOS 观测（固定 56 步总 wall 2.6×）；而准确率仍 17/30 vs token 25/30。** → 在当前 Qwen2.5-0.5B + batch=1 + PyTorch/transformers 缓存循环下，纯 P 相对 token **既没有可测的 wall-clock/FLOPs 优势，也仍然不够准**；“省 lm_head”只在 FLOPs 账面上成立，wall 不成立。
- **边界/限制**：只测 **B=1**（单请求延迟口径；B=32/128 的 batched 缓存循环未实现/未预注册，不测；lm_head 占比在 batch>1 下会不同）；单卡 RTX 5080；无 compile/自定义 kernel；`FlopCounterMode` 计 matmul/linear（短序列 attention FLOPs 极小/可能未计入，相对比较稳健）；`P_nolm` 无 EOS、与 P_obs 同步数对齐；fixed56 为粗估；T30 30 行；单次 quiet slot 内 repeats=2。

### 8.7 综合结论
**（最终；2026-12-23 12:55；B1–B5 全部完成；P_rev T120 未完成；M4a residp 未跑）**

- **B1 full-chain BPTT + P + LoRA（完成，3 seeds）**：final **17/16/15 → mean 16.00**；best-per-seed 17/17/15 → mean 16.33（旧 P 3-seed mean 15.33 → +0.67/+1.00）；**未 >17 → 不触发 T120，负/中性**。seed2 有 +2（13→15），seed1 中途 17@step20，seed0 原地；输出稳定性 mixed（s0/s2 退化、s1 改善）；grad 偶发尖峰（max 310/934.6/4308.3，裁剪 1.0）、无 NaN。总 2479.6s（s0 1605.1 + s1/s2 874.5）。
- **B2 SS-P（完成）**：**SS-ft 18/17/16 = mean 17.00**（严格判据未过：17.0 不 >17.0 → **临界/未过**；但每 seed 高于对应 P_s、3-seed mean 15.33→17.00、正确并集 20>18 且新增 [265,338]、val cos .996–.997、输出未退化）；**T120 exploratory 71/71/69 = mean 70.33**（>67 是；≥77 否；≥85 否；旧 P 67/67/67；token 85；并集 76⊃73、新增 [158,265,460]）。**SS-scratch 15/17/15 = 15.67 → 负**。→ **SS-ft 是本轮唯一在 T30 与 T120 都方向性优于旧 P 的纯 latent 方法，但按预注册（T30 需 >17.0 且 T120 >67）不构成“确认超过”，只作 exploratory/临界正信号**。
- **B3 DAgger 3 seeds（完成）**：seed0 17→17→16（完整复现旧记录）、seed1 16→16→15、seed2 13→14→15；round means **15.33→15.67→15.33**（best-per-seed mean 16.00）→ **未超 17，负结果**；val MSE 单调降、cos 升到 .997–.998 但 T30 不升 → 3 seeds 确认“embedding 拟合变好 ≠ 下游正确率”。
- **B3 short BPTT 3 seeds（完成）**：seed0 17→17→17（复现旧 smoke3）、seed1 16→16→17、seed2 13→13→13；final/best **15.67**（+0.33 vs P mean）→ **未超 17，负/中性**；并集 19>18（新增 [265]、不丢）；输出稳定；无 NaN。
- **B4 T120 复核（完成一半）**：**ensemble 69/120**（+2 vs 旧 P 67；McNemar p=0.625 不显著；<token 85；并集仍 ⊆ 旧 P 并集；T30 16<17 → 不算超越）；**P_rev T120 未完成**（seed0 中途按 lead 指示停掉、无落盘；T30 10.33 远低；未补）。
- **B5 成本（完成；独占 quiet slot 12:13:21–12:19:05）**：token 25/30 vs P_obs 17/30（逐题 parity 一致）；**每 decode token FLOPs：token 1027.682M / P_obs 1029.525M（+0.18%，不省）/ P_nolm 757.256M（−26.45%）**，`P_obs−P_nolm=272.269M` = lm_head 精确校验（占 P_obs decode FLOPs 26.45%）；**ms/step：37.15 / 36.53 / 36.40**（每步配对差 −1.31% / −0.66%，均在 repeats ~10% 噪声内；P_obs 总 −6.1% 仅因输出短 ~1 token、步数 663 vs 694）；**去 lm_head 总 wall 仅 −0.36%**、显存不变（3.22–3.24GB）、且失去 EOS（固定 56 步粗估 62.9s ≈ 2.6×）；**P_obs 相对 token 不省 FLOPs、不省 wall、不省显存，仍 17 vs 25**。

**最终总体表述（可直接引用）**：
1. 本轮（Round 25 §B）**没有任何方法严格超过 T30 3-seed mean 17.0**。各法 T30 3-seed mean：SS-ft **17.00**（临界，未 >17）> B1 full-chain P+LoRA **16.00**（best 16.33）> SS-scratch **15.67** = short BPTT **15.67** > DAgger **15.33** = 旧 P **15.33**；旧 P seed0 17/30 仍是单 seed 最高，SS-ft seed0 **18/30** 是单 seed 新高（+1）。
2. **SS-ft 是唯一正信号**：T30 18/17/16 = 17.0（vs 旧 P 15.33；每 seed +1/+1/+3；并集 20>18；val cos .996–.997；输出未退化）＋ exploratory T120 71/71/69 = **70.33/120**（vs 旧 P 67；+4/+4/+2；并集 76⊃73；但 <77 “明显”阈值、<85 token）。按预注册“确认超过”需 T30 mean >17.0 且 T120 >67.0 → **未满足 T30 条件，故只能写“临界/exploratory 正信号、未确认超越”，不能写“已超过”**。
3. **纯 latent 相对 token 仍落后**：T30 最好（SS-ft mean 17.0；单 seed 18）vs token 25；T120 最好（SS-ft exploratory 70.33）vs token 85。B5 进一步表明：**当前实现下纯 P 相对 token 并不省算力/墙钟**（P_obs FLOPs +0.18%、每步 wall −1.3% 噪声内；总 −6.1% 仅因输出更短；去 lm_head 只省 26.45% FLOPs / 0.4–0.7% wall、不省显存、丢 EOS）；**“纯 latent 更省”在本实现/口径下不成立，且准确率仍不够**。
4. **机制结论**：teacher-forced 一步 P 的瓶颈不是嵌入重建（DAgger 3 seeds 把 val MSE 降到 1.4–1.7e−6、cos 到 .997–.998 仍 15.33）；full-chain BPTT+P+LoRA 只到 16.0 且输出退化风险；**scheduled-sampling 的混合前缀微调（SS-ft）是唯一带来可复现正信号的方法**（+1.67 mean、并集扩大、T120 方向一致），提示“训练输入分布向推理时 P 反馈靠拢”比“纯 on-policy DAgger / 纯 teacher-forced / BPTT”更有效；但幅度小、未过严格门槛。
5. **边界/未做**：P_rev T120 未完成；M4a residp、EMA 其余 seeds、B1 T120（未触发）、B=32/128 batched 成本、compile/kernel、多数据集/更大模型均未做；T30=30 行小样本、T120 与 T30 只重叠 14 行、单 base+LoRA、greedy max_new=56、无 FWER 校正；T120 SS-ft 为预注册外 exploratory。**不能写“纯 latent 不可行”**（更强的 on-policy SS / 门控双流 / 更大 LoRA / 全参 / RL 未测）；也**不能写“纯 latent 已追平 token”**。

## 9. 文件（实际）

- 预注册+报告：`arch_test/qwen_latent_v3.md`；
- 脚本（新）：`qwen_latent_v3_lib.py`、`qwen_latent_v3_bptt.py`、`qwen_latent_v3_ss.py`、`qwen_latent_v3_dagger.py`、`qwen_latent_v3_cost.py`、`qwen_latent_v3_smoke_cpu.py`、`qwen_latent_v3_merge_b1.py`；（小改）：`qwen_latent_v2.py`（只修 `do_ensemble` 对 n=120 的 verdict 分支，已记 `qwen_latent_v2.md` §8）。
- 结果（新）：`qwen_latent_v3_smoke_cpu.json/.log`；`qwen_latent_v3_fullbptt_lora_30.json/.log`（3 seeds 合并）+ `..._s12_30.json/.log`（seeds1,2 独立运行原始）；`qwen_latent_v3_ss_30.json/.log`；`qwen_latent_v3_ss_120.json/.log`（exploratory）；`qwen_latent_v3_dagger_30.json/.log`；`qwen_latent_v3_shortbptt_30.json/.log` + `qwen_latent_v3_shortbptt_30_crashed_save.log`（首跑崩溃记录）；`qwen_latent_v3_cost.json/.log`；B4：`qwen_latent_v2_ensemble_120.json/.log`；`qwen_latent_v2_prev_120.log`（仅中止记录，无 JSON）；`qwen_latent_v2.md` §8 续篇指针。
- checkpoints（新）：`qwen_latent_v3_fullbptt_lora_s{0,1,2}_{best,final}.pt/.lora`；`qwen_latent_v3_ss_{ft,scratch}_s{0,1,2}.pt`；`qwen_latent_v3_dagger_s{0,1,2}_{best,final}.pt`；`qwen_latent_v3_shortbptt_s{0,1,2}_{best,final}.pt`。
- 前置/引用：`qwen_latent_v2.md`（#3d）、`qwen_latent_proj*.md`、`qwen_latent_dagger.md`、`qwen_latent_bptt.md`、`qwen_latent_hybrid.md`、`ROUND25_PLAN.md`、`FINAL_VERDICT.md` §#3、`GAP_AUDIT.md` 3-01/3-02。

# 实验 #6c Round-25 扩展（E1–E4）：深度 / 复现 / 归因 / c9 JEPA / 3-hop 边界 / 纯训练峰值显存

> 状态：**预注册已写（2026-12-23 06:36，早于任何 Round-25 运行）**；本文件记录 ROUND25_PLAN §E 的扩展；主报告见 `jepa_v2.md`（§4 已有 33 runs：Part A/B/C/D 核心）。  
> 执行进度（滚动）：E1-b 复现 ✓（06:47）；E2 纯训练显存 ✓（06:40）；E1-a perceiver3 ✓（06:58）；E1-c/E3 归因 ✓（07:36）；E1-d JEPA c9 ✓（10:02）；E1-e 3-hop 原 perceiver ✓（10:07）；E1-f 3-hop perceiver2 4800 延长 ✓（10:17）。**§E 全部完成**（72 runs 落盘：tag jepa_v2 69 + tag jepa_v2_hard4800 3）。  
> 本轮仍为 toy 合成查表（2-hop / 3-hop，18 tokens，8-pair 表，固定 4 层 d128 主干，c=6/9，3 seeds）；JEPA 是受控代理，不是完整 I-JEPA；不宣称 AGI。  
> 只新建/修改本轮归我所有的文件：`jepa_v2.py`（向后兼容地加 `eval_nograd`、归因 cond、训练峰值字段）、`jepa_v3.md`、`jepa_mem.py`、`jepa_v2_runs.json`（追加新 runs）、`jepa_v3_summary.json`、`jepa_v2.log` 等；不修改已有他人文件。

---

## 0. 预注册（Round-25；先于运行）

### 0.1 本轮要补的项（对应 ROUND25_PLAN §E1–E4）

| 编号 | 项 | 条件/预算 | 目的 |
|---|---|---|---|
| E1-a | `perceiver3` 深度 | c6/c9；3600 步；3 seeds | 3 层是否比 2 层好（A3 深度消融） |
| E1-b | 原 `perceiver` 同脚本重跑 | c6/c9；3600 步；3 seeds | 复现 #6b sup_long；给成本提供 trained seed0 ckpt |
| E1-c | `values4` mask 消融 | `jepa_values4_ft`：3000 pre + 1800 ft；c6；3 seeds | 归因：多块 span mask vs #6b 4-value mask |
| E1-d | JEPA c9 | `perceiver2 c9`：`sup_short`(1800)、`sup_matched`(4832)、`jepa_ft`、`jepa_frozen`；3 seeds | c9 是否非饱和、JEPA 在高压缩是否有效 |
| E1-e | 3-hop 原 `perceiver` c6 | 3000 步；3 seeds | 3-hop 差距是否 perceiver 系列普遍 |
| E1-f | 3-hop `perceiver2` c6 延长 | 4800 步；3 seeds（tag `jepa_v2_hard4800`） | 3000 步的 −7.97pp 是否收敛预算问题 |
| E2 | 纯训练峰值显存 | `eval_model`→`eval_nograd`；`jepa_mem.py` 单测 | 修正 v2 中 `peak_mem_mb` 含 test 图的问题 |
| E3 | JEPA 归因 | 在 E1-c 之外：`jepa_pred1_ft`（predictor 深度 1）、`jepa_pre1500_ft`（pre 1500）；c6；3 seeds | 至少区分 mask / predictor / pre 步数 |
| E4 | 成本补充 | 用已有 `jepa_cost.json` + runs 的 FLOPs/秒；c9 JEPA 若有效引用已有 c9 cost | 摊销/训练 FLOPs 表；**不做新的独占计时** |

**不做**（避免无关网格）：新的独占 wall-clock/compile 计时；c9 的 `perceiver3`/`values4`/`pred1`/`pre1500` 归因；更多 seed；4-hop/更大表；其它任务。

### 0.2 固定协议（同 `jepa_v2.md` §0.2）

- 2-hop：30k train（seed 101）/3k test（seed 202）；3-hop 同表、`v[v[v[q]]]`；bs=128；AdamW lr 1.2e-3 cosine→1e-4、warmup 100、wd .01、clip 1.0；seeds 0/1/2；3600/3000/4800 步均指有监督步数。
- 前端/主干/head 与 `jepa_v2.py` 完全一致；`perceiver3` = 3 层 `PerceiverBlock`（cross-attn + self-attn + FFN + pre-LN residual，4 heads）；`perceiver` = #6b 的 1 层 cross-attn 原版。
- JEPA-v2：EMA target（decay .99，stop-grad）、span mask（2 块×2–4 tokens，512 pattern，平均 5.91/16）、`DeepPredictor`（depth 2，context+mask 2M tokens）、MSE；pre 3000 + ft 1800（除 `jepa_pre1500_ft` = pre 1500 + ft 1800）。
- 归因 cond：
  - `jepa_values4_ft`：mask 换 `values4`（固定 4 个 value 槽，70 patterns）；其余同 `jepa_ft`（span、depth2、pre3000、ft1800）。
  - `jepa_pred1_ft`：predictor 深度 1（`DeepPredictor(depth=1)`）；其余同 `jepa_ft`（span、pre3000、ft1800）。
  - `jepa_pre1500_ft`：pre 1500（cosine over 1500）；其余同 `jepa_ft`（span、depth2、ft1800）。
- 所有新 runs 追加到 `jepa_v2_runs.json`；tag=`jepa_v2`（与核心同 tag，便于统一聚合），唯一例外：3-hop 4800 用 tag=`jepa_v2_hard4800`、单独 summary/log/ckpt 目录（不覆盖 3000 步 ckpt）。
- 统计：3 seeds；mean±sample sd（ddof=1）+ 逐 seed；所有预注册条件无论正负都报告；未跑项标“未做”。判据边际不再改。

### 0.3 判据（先写定）

**A3 — perceiver3 深度（c9 为主，c6 为 ceiling 参考）**

- `mean(perceiver3 c9) − mean(perceiver2 c9) ≥ +0.03` → “3 层比 2 层更好（深度有额外收益）”。
- `|diff| ≤ 0.02` → “未观察到单调深度收益（2 层足够/3 层持平）”。
- `diff ≤ −0.02` → “3 层更差（更深有优化代价）”。
- c6：若 `perceiver3 c6 ≥ .98` 记为 ceiling 保持；若 `< .98` 记为“3 层在 c6 反而更差”；报告但不单独作 go/no-go。

**E1-b — 原 perceiver 复现**

- `|mean(本轮原 perceiver c6) − .8609| ≤ .02` 且 `|mean(c9) − .4773| ≤ .02` → “复现 #6b sup_long（同代码/同 seed/同 3600 步）”；若任一差 >.02 → 标记“未复现”，报告并排查（不掩盖）。

**E3 — 归因（c6；最终 acc + pre MSE + 早期 ft eval_history）**

- **mask（E1-c）**：`mean(jepa_ft span) − mean(jepa_values4_ft) ≥ +.02` → span mask 有正贡献；`|diff| ≤ .02` → 最终 acc 无证据；`≤ −.02` → span 更差。因 c6 饱和，辅以 (i) pre 最终 MSE（注意 span 平均 mask 5.91 tokens vs values4 4 tokens，预任务难度不同，不能直接当质量）；(ii) ft=300/600 的 eval_history 均值差（≥2pp 视为“早期有差”）。
- **predictor（E1-c 之外）**：`mean(jepa_ft depth2) − mean(jepa_pred1_ft) ≥ +.02` → 更深 predictor 有正贡献；`|diff| ≤ .02` → 无证据；`≤ −.02` → 更深更差。辅以 pre MSE、ft=300/600、pre FLOPs（depth1 的 `F_pre` 更低：c6 2.800G vs 3.412G）。
- **pre 步数**：`mean(jepa_ft pre3000) − mean(jepa_pre1500_ft) ≥ +.02` → 更长 pre 有正贡献；`|diff| ≤ .02` → 无证据；`≤ −.02` → 更长 pre 更差。辅以 pre MSE、ft=300/600；并报 `jepa_pre1500_ft` 总 FLOPs（11.087T）vs `sup_long`（11.937T）/`sup_matched`（16.205T）。
- 归因的总体判定：若三项最终 acc 均 `|diff|≤.02` 且早期 ft 也无 ≥2pp 差 → 写“**c6 饱和下未观察到 mask/predictor/pre 步数的可测贡献**”；若某项早期/最终有 ≥2pp 差 → 如实报告方向，不夸大（n=3）。

**E1-d — JEPA c9（perceiver2 c9；3 seeds）**

- **B1c9**：`jepa_ft c9 − sup_long c9 (.9994±.0010，Part A) ≥ +.02` → 超同 step；`|diff| ≤ .02` → 持平；`≤ −.02` → 未超。
- **B2c9**：`jepa_ft c9 − sup_matched c9 ≥ +.02` → 超同 FLOPs；`|diff| ≤ .02` → 持平；`≤ −.02` → 未超。
- **B3c9**：`jepa_ft c9 − sup_short c9 ≥ +.02` → 预训练对微调有正帮助。
- **B4c9**：`jepa_frozen c9 ≥ .80` 保留；`.60–.80` 弱；`<.60` 不可用（#6b frozen c9 .373）。
- **饱和规则**：若 `sup_short c9 ≥ .99` → 最终 acc 受 ceiling；转 eval_history 同 ft 步数 / 同总 FLOPs 样本效率（同 `jepa_v2.md` §0.4）。
- **c9 cost 条件**：若 c9 JEPA 有效（`jepa_ft c9` 比 `sup_matched` 或 `sup_long` 高 ≥ +.02，或 `jepa_frozen c9 ≥ .80` 且 sup_short 未饱和）→ 在报告中补 c9 cost：直接引用 `jepa_cost.json` 的 `perceiver2 c9`（e2e 6.877M FLOPs、front 3.711M、0.333× none、B=1/32/128 wall 1.7208/0.0643/0.0161 ms/seq、B=128 峰值 34.3MB）与 c9 训练 FLOPs（pre 8.019T + ft 4.760T = 12.779T；sup_matched 4832 步 = 12.779T）；**不新跑独占计时**。若 c9 JEPA 无效 → 不补 c9 cost，只报“无效”。

**E1-e — 3-hop 原 perceiver c6（3000 步）**

- `mean(perceiver c6 3hop) ≥ mean(none c1 3hop) − .05` → 原 perceiver c6 在 3-hop 上泛化；否则不泛化。报告与 learned c6（1.0000）、perceiver2 c6（.9203）的对比；描述性说明“3-hop 差距是否 perceiver 系列普遍”。

**E1-f — 3-hop perceiver2 c6 延长到 4800 步（exploratory）**

- `mean(perceiver2 c6 @4800) ≥ .95`（= none − .05）→ “3000 步的差距是收敛预算问题，4800 步追平”。
- `.9203 < mean < .95` → “有提升但未追平（仍欠训练/容量边界）”；若提升 < +.03 记为“小幅提升”。
  （预注册笔误更正，运行前：原文中段写作 `.9203+.03 ≤ mean < .95`，与 `.95` 追平阈值重叠为空集；现更正为 `.9203 < mean < .95`，其余不变。）
- `mean < .9203` → “4800 步无改善/更差（不是简单收敛预算）”。
- 主判据 D1 仍以 3000 步为准；4800 只作边界补充，明确标注 exploratory。同时报 3000→4800 的 eval_history 曲线与逐 seed。

**E2 — 纯训练峰值显存**

- 修复：`run_sup`/`run_jepa` 最终 eval 改用 `eval_nograd`；在 final eval **之前**记录 `train_peak_mem_mb`，eval 后记录 `peak_mem_mb`（两者应接近）。
- `jepa_mem.py` 独立单测（同一模型/优化器/数据/B=128/20 步；JEPA 含 predictor+tmodel）：报纯训练峰值、`eval_model`（旧，无 no_grad）峰值、`eval_nograd` 峰值。
- 判据：纯训练峰值应显著低于 v2 记录的含 test 图峰值（如 perceiver2 c6 706MB、jepa_ft 712MB、3-hop none 1685MB）；若 `eval_model` 旧峰值复现 ~700MB 量级而 `eval_nograd` 明显更低 → 修复有效。报告纯训练峰值表（perceiver2/JEPA/3-hop 等）。

**E4 — 成本补充**

- 报 `jepa_ft` 的 pre/ft/total FLOPs（c6：10.236/5.969/16.205T；c9：8.019/4.760/12.779T）与训练 wall-clock（共享 GPU，仅参考；pre_secs/ft_secs 均值）。
- 摊销：若 pre 成本可在 K 个下游任务间复用，per-task = pre/K + ft；与 sup_long 比较，break-even `K* = pre / (sup_long − ft)`（FLOPs）。c6：`10.236/(11.937−5.969)=1.715` → K≥2 才在 FLOPs 上打平；但 c6 准确率无优势 → 不构成收益。c9 同理（`8.019/(9.521−4.760)=1.685`），是否有效看 E1-d。
- 训练 FLOPs 表引用 `jepa_cost.json`（已有）；不新跑计时。

### 0.4 运行环境与风险

- GPU 与 RL 等共享（ROUND25 允许）；JEPA toy 小；训练秒数受争用影响，**不用于成本结论**；若显存 >12GB 则等待。
- c6 大概率 ceiling → 归因主要看早期 ft 与 pre MSE；n=3，差 <2pp 不解读。
- 3-hop 4800 步为 exploratory；若仍不追平，不能区分“容量” vs “更长步数”；只写“4800 步内未追平”。
- 本轮**不做**新的独占计时；c9 cost 若引用为 23:11 独占窗口的 `jepa_cost.json`。
- 复现性：同命令 + 同 seeds；`jepa_v2_runs.json` 续跑跳过已存在 (tag,part,task,mode,c,cond,seed)。

---

## 1. 代码改动（向后兼容）

- `jepa_v2.py`：新增 `eval_nograd`；`run_sup`/`run_jepa` 记录 `train_peak_mem_mb`（final eval 前）与 `peak_mem_mb`（`eval_nograd` 后）；新增 cond `jepa_pred1_ft`（predictor depth=1）、`jepa_pre1500_ft`（pre=1500，`--pre_short`）；`pre_step_flops`/`measure_train_flops` 支持 pred_depth/mask_mode 覆盖并计入缓存 key；`jepa_values4_ft` 已在 v2 支持。
- 旧 33 runs 不受影响（已有 JSON 保留；旧 `peak_mem_mb` 含 test 图，见 `jepa_mem.py` 修正表）。

## 2. 运行清单（命令）

```powershell
cd E:\file\ai\survive; $env:PYTHONIOENCODING="utf-8"

# E1-b 原 perceiver 同脚本重跑（6 runs）
python arch_test\jepa_v2.py --part perceiver --settings perceiver:6,perceiver:9 --seeds 0,1,2 --steps 3600 --tag jepa_v2
# E1-a perceiver3 深度（6 runs）
python arch_test\jepa_v2.py --part perceiver --settings perceiver3:6,perceiver3:9 --seeds 0,1,2 --steps 3600 --tag jepa_v2
# E1-c values4 mask 消融（3 runs）
python arch_test\jepa_v2.py --part jepa --settings perceiver2:6 --jepa_conds jepa_values4_ft --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --tag jepa_v2
# E3 归因：predictor depth1 + pre1500（6 runs）
python arch_test\jepa_v2.py --part jepa --settings perceiver2:6 --jepa_conds jepa_pred1_ft,jepa_pre1500_ft --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --tag jepa_v2
# E1-d JEPA c9（12 runs）
python arch_test\jepa_v2.py --part jepa --settings perceiver2:9 --jepa_conds sup_short,sup_matched,jepa_ft,jepa_frozen --seeds 0,1,2 --pre_steps 3000 --ft_steps 1800 --sup_short 1800 --tag jepa_v2
# E1-e 3-hop 原 perceiver c6（3 runs）
python arch_test\jepa_v2.py --part hard --settings perceiver:6 --seeds 0,1,2 --steps 3000 --tag jepa_v2
# E1-f 3-hop perceiver2 c6 4800 步延长（3 runs；单独 tag/summary/log/ckpt）
python arch_test\jepa_v2.py --part hard --settings perceiver2:6 --seeds 0,1,2 --steps 4800 --tag jepa_v2_hard4800 --summary_out arch_test\jepa_v2_hard4800_summary.json --log arch_test\jepa_v2_hard4800.log --ckpt_dir arch_test\jepa_v2_ckpt_hard4800
# E2 纯训练峰值显存（jepa_mem.py）
python arch_test\jepa_mem.py
```

## 3. 结果

> 运行记录：06:34 起 E1-b；06:38 E2（`jepa_mem.py`，memory-only）；06:47 E1-a；其余按 §2 顺序。共享 GPU 负载高（多 agent 同跑），训练秒数仅参考、不用于成本结论。所有新 runs 追加到 `jepa_v2_runs.json`（tag=`jepa_v2`；4800 延长用 tag=`jepa_v2_hard4800`）。

### 3.1 E1-b — 原 perceiver 同脚本重跑（复现；3600 步，3 seeds）

| 条件 | 本轮 acc（mean±sd） | 逐 seed | CE loss | #6b sup_long（对照） |
|---|---:|---|---:|---|
| 原 `perceiver` c6 | **.8609 ± .1942** | .6383/.9957/.9487 | .3786 | .8609±.1942（.6383/.9957/.9487） |
| 原 `perceiver` c9 | **.4773 ± .0113** | .4683/.4900/.4737 | 1.3171 | .4773±.0113（.4683/.4900/.4737） |

- **逐 seed 完全一致**（acc、loss 均与 #6b sup_long 相同；同代码、同数据 seed、同 seeds、同超参、同 3600 步）→ **复现通过**（判据 `|diff|≤.02` 远满足，实际 diff=0）。
- 训练秒（共享 GPU，仅记录）：c6 268.3/222.0/82.1 s，c9 64.7/63.4/63.7 s（比昨夜 30–32s 慢，因与 RL/loop 同跑；不影响 accuracy）。
- 附带产出：`jepa_v2_ckpt_perceiver_hop2_perceiver_c{6,9}_sup_long_s{0,1,2}.pt`（trained seed0 ckpt 可用于成本复核；本轮未新跑独占计时）。

### 3.2 E1-a — `perceiver3` 深度（3600 步，3 seeds；已完成 06:58）

| 条件 | 参数 | test acc（mean±sd） | 逐 seed | CE loss | 训练秒/seed |
|---|---:|---:|---|---:|---|
| `perceiver2` c6（对照，v2） | 932,488 | 1.0000 ± .0000 | 1/1/1 | .0002 | 50.9/50.4/64.1 |
| `perceiver2` c9（对照，v2） | 932,232 | .9994 ± .0010 | 1.0000/.9983/1.0000 | .0015 | 69.5/70.8/129.7 |
| **`perceiver3` c6** | 1,131,272 | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 | .00003 | 118.8/154.0/182.7 |
| **`perceiver3` c9** | 1,131,016 | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 | .00003 | 105.7/59.0/51.9 |

- **A3（c9 深度）**：`perceiver3 c9 − perceiver2 c9 = 1.0000 − .9994 = +.0006` → `|diff| ≤ .02` → **“未观察到单调深度收益：2 层已足够，3 层持平”**（c9 从 .9994→1.0000，+0.06pp，ceiling；c6 也是 1.0000）。
- **参数代价**：perceiver3 1.131M vs perceiver2 0.932M（**+21.3%** 总参数；front 600,576 vs 401,792，+49.5%），**没有换来最终准确率提升**（两者均 ceiling）。若只看最终 acc，**2 层是更划算的选择**。
- **收敛速度（附带观察）**：perceiver3 在 **300 步即 1.0000**（c6/c9 全部 seeds；eval_history 300→3600 全 1.0），而 perceiver2 在 300 步 c6 均值 .8032、c9 .6447（到 1200–1800 步才到 ceiling）→ **3 层明显更快收敛**（2-hop 上约 4–6× 步数），但 3600 步最终 acc 无差。该观察为事后描述（非预注册主判据），n=3。

| 训练步数（3-seed 均值 acc） | 300 | 600 | 900 | 1200 | 1500 | 1800 | 2400 | 3600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| perceiver2 c6 | .8032 | .9254 | .9697 | .9892 | .9978 | .9996 | 1.0000 | 1.0000 |
| perceiver3 c6 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| perceiver2 c9 | .6447 | .8501 | .9248 | .9594 | .9867 | .9958 | .9991 | .9994 |
| perceiver3 c9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
- **独立核验（CPU，无 GPU）**：加载 `perceiver3 c6/c9 s0` checkpoint，在 test seed202 前 1000 条与**全新表 seed999**（训练未见）上均 1.0000；perceiver2 同样 1.0000 → 不是测试集泄漏/评估 bug；perceiver3 确实学会了 2-hop。
- 峰值显存（E2）：perceiver3 纯训练 78.1 MB（c6）/71.4 MB（c9），仅略高于 perceiver2（68.6/63.3）。

### 3.3 E1-c / E3 — 归因：values4 mask / predictor depth / pre 步数（perceiver2 c6；已完成 07:36）

四个变体均 3 seeds；除被改的因子外其余同 `jepa_ft`（span mask、DeepPredictor depth2、pre 3000、ft 1800、EMA .99、MSE）。

| 变体 | 改动 | pre 步数 | predictor 参数 | pre FLOPs/步 | 总训练 FLOPs | pre MSE（mean±sd） | 最终 acc（mean±sd） | 逐 seed |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `jepa_ft`（基线） | span / depth2 / pre3000 | 3000 | 282,880 | 3.412 G | 16.205 T | .3138 ± .0082 | .9989 ± .0019 | 1.0000/.9967/1.0000 |
| **`jepa_values4_ft`** | mask→values4（4 个 value 槽） | 3000 | 282,880 | 3.412 G | 16.205 T | .4009 ± .0438 | **.9996 ± .0008** | .9987/1.0000/1.0000 |
| **`jepa_pred1_ft`** | predictor depth→1 | 3000 | **150,400** | **2.800 G** | **14.368 T** | .3059 ± .0011 | **.9999 ± .0002** | 1.0000/1.0000/.9997 |
| **`jepa_pre1500_ft`** | pre 3000→1500 | **1500** | 282,880 | 3.412 G | **11.087 T** | .2955 ± .0390 | **1.0000 ± .0000** | 1.0000/1.0000/1.0000 |

**早期 ft 轨迹（3-seed 均值 acc）**

| ft 步数 | `jepa_ft`（span/depth2/pre3000） | `jepa_values4_ft` | `jepa_pred1_ft` | `jepa_pre1500_ft` |
|---:|---:|---:|---:|---:|
| 300 | .8844 | .8322（−5.18pp） | **.9431（+5.87pp）** | .9009（+1.65pp） |
| 600 | .9768 | .9701（−0.67pp） | **.9837（+0.69pp）** | **.9873（+1.05pp）** |
| 900 | .9917 | .9904 | **.9980** | **.9991** |
| 1200 | .9983 | .9974 | .9997 | **1.0000** |
| 1500 | .9987 | .9990 | .9999 | 1.0000 |
| 1800 | .9989 | .9996 | .9999 | 1.0000 |

**逐项判据（预注册 §0.3）**

- **mask（span vs values4）**：最终 `jepa_ft − values4 = .9989 − .9996 = −.0007`，`|diff| ≤ .02` → **最终 acc 无证据**（数值上 values4 略高，ceiling）。早期：ft=300 span **+5.18pp**（≥2pp），ft=600 +0.67pp → **span mask 对早期微调有正贡献**（ft=300 时 .884 vs .832；且 values4 的 ft=300 .832 与 `sup_short` 从零的 .833 几乎相同 → 早期加速主要来自 span mask）。pre MSE：values4 .4009 高于 span .3138（注意两者 mask 数不同：4.00 vs 5.91 tokens，预任务难度不同，不能直接当质量；报告为描述）。
- **predictor（depth2 vs depth1）**：最终 `jepa_ft − pred1 = .9989 − .9999 = −.0010`，`|diff| ≤ .02` → **更深 predictor 无正贡献**。早期：pred1 在 ft=300 **+5.87pp**、ft=600 +0.69pp、ft=900 +0.63pp 均更快；pre MSE .3059 略低于 depth2 .3138。且 pred1 **更省**：predictor 参数 150,400 vs 282,880（**−46.8%**）、pre FLOPs 2.800G vs 3.412G（**−17.9%**）、总 FLOPs 14.368T vs 16.205T（**−11.3%**）。→ **“更深 predictor”不是必要增强；depth1 持平/早期更快且更便宜**（不写成“更深更差”，最终差在 ceiling 内）。
- **pre 步数（3000 vs 1500）**：最终 `jepa_ft − pre1500 = .9989 − 1.0000 = −.0011`，`|diff| ≤ .02` → **更长 pre（3000）无正贡献**。早期：pre1500 在 ft=300 **+1.65pp**、ft=600 **+1.05pp**、ft=900 +0.74pp 更快；pre MSE .2955 略低；总 FLOPs **11.087T vs 16.205T（−31.6%）**。→ **pre 1500 足够；pre 3000 是浪费**。补充：`jepa_pre1500_ft` 总 FLOPs 11.087T（略低于 `sup_long` 11.937T）最终 1.0000 vs 1.0000 → 与 sup_long 持平；但仍远高于 `sup_short` 5.969T（.9986）→ **仍无净计算效率优势**。
- **总体**：c6 饱和下，**最终 acc 上未观察到 mask / predictor / pre 步数的正贡献**（三项 |diff| 均 ≤ .02）；早期 ft 上 **span mask 有正贡献（+5.2pp @ft300）**，而 **depth1、pre1500 反而更快且更省** → JEPA-v2 的“更深 predictor + 3000 pre”增强可去掉；这削弱了“更接近 JEPA 的重型配置带来收益”的说法，但不否定 JEPA 本身（c6 已被强 perceiver 饱和）。

### 3.4 E1-d — JEPA c9（perceiver2 c9；3 seeds；已完成 10:02）

| 条件（perceiver2 c9） | 步数 | 总训练 FLOPs | test acc（mean±sd） | 逐 seed | CE loss | pre MSE | 训练秒/seed（共享 GPU） |
|---|---:|---:|---:|---|---:|---:|---|
| `sup_short` | 1800 | 4.760 T | **.9909 ± .0085** | .9903/.9827/.9997 | .0259 | — | 76.9/89.6/106.1 |
| `sup_long`（Part A） | 3600 | 9.521 T | **.9994 ± .0010** | 1.0000/.9983/1.0000 | .0015 | — | 69.5/70.8/129.7 |
| `sup_matched` | 4832 | 12.779 T | **.9992 ± .0004** | .9997/.9990/.9990 | .0038 | — | 284.6/258.1/64.0 |
| **`jepa_ft`** | 3000 pre + 1800 ft | 12.779 T | **.9938 ± .0076** | .9853/.9960/1.0000 | .0189 | .3413±.0027 | pre 95.2/129.3/98.2；ft 79.6/76.7/67.4；total 174.8/206.0/165.6 |
| **`jepa_frozen`** | 3000 pre + 1800 冻结 ft | ≤12.779 T | **.5812 ± .0367** | .6183/.5450/.5803 | 1.1484 | .3413±.0027 | 174.6/234.5/223.4（trainable 530,568） |

- **B1c9（vs sup_long）**：`.9938 − .9994 = −.0056`，`|diff| ≤ .02` → **持平（ceiling；数值上低于 sup_long）**。
- **B2c9（vs sup_matched，同 12.779T）**：`.9938 − .9992 = −.0054` → **持平（ceiling；数值上低于 sup_matched）**。
- **B3c9（vs sup_short）**：`.9938 − .9909 = +.0029` → **持平（ceiling）**。
- **B4c9（frozen）**：`.5812 < .60` → **“冻结压缩器不可用”**（fail；c6 frozen .823 是保留，c9 frozen 掉到 .581；M=2 时预训练 latent 对全新主干不够用）。
- **c9 也触发饱和规则**（sup_short c9 均值 .9909 ≥ .99；但比 c6 .9986 低 0.8pp，seed1 .9827 偏低）。eval_history：
  - **同 ft 步数**（jepa_ft vs sup_short）：ft=300 **.7317 vs .6484（+8.33pp）**；ft=600 **.9139 vs .8712（+4.27pp）**；ft=900 .9607 vs .9546（+0.61pp）；ft=1200 .9804 vs .9773（+0.31pp）；ft=1500 .9866 vs .9883（−0.17pp）；ft=1800 .9938 vs .9909（+0.29pp）→ **早期微调更快（ft300/600 +8.3/+4.3pp）**，随后收敛，最终仅 +0.29pp（<2pp，tie）。
  - **同总 FLOPs**：jepa_ft @ft=300（总 8.812T）=.7317 vs `sup_long` 3600（9.521T）=.9994；@ft=600（9.606T）=.9139 vs .9994；@ft=1800（12.779T）=.9938 vs `sup_matched` .9992 / `sup_long` .9994（更便宜）→ **同总 FLOPs 下 JEPA 更差或持平**；pre 单独 8.019T > `sup_short` 全程 4.760T（1.68×）→ **无净计算效率收益**。
- **c9 JEPA 是否“有效”？否**（B1/B2/B3 均 tie、B4 frozen <.60）→ 按预注册不补 c9 cost；已有 c9 cost 仍列出作参考（`jepa_cost.json`，23:11 独占窗口，不新跑）：perceiver2 c9 端到端 **6.877M FLOPs/seq**（0.333× none）、仅前端 3.711M（54.0%）、params 932,232（front 401,664）、B=1/32/128 wall **1.7208/0.0643/0.0161 ms/seq**、B=128 推理峰值 **34.3 MB**；c9 训练 FLOPs：pre 8.0185T + ft 4.7604T = 12.7788T；sup_matched 4832 步 = 12.7789T；sup_long 3600 步 = 9.5207T。
- 结论：**c9 上 JEPA-v2 同样没有最终准确率优势（略低于 sup_long/sup_matched，差 ~0.5pp，落在 tie 带内）；早期 ft 更快但总 FLOPs 不划算；frozen c9 .581 不可用**。c9 的“高压缩”没有让 JEPA 预训练翻盘；`perceiver2 + 有监督` 仍是最佳（.9994）。不否定 JEPA 本身。

### 3.5 E1-e / E1-f — 3-hop 原 perceiver / perceiver2 4800 步延长

**E1-e 原 perceiver c6（3-hop，3000 步，3 seeds；已完成 10:07）**

| 条件（3-hop，3000 步） | 参数 | test acc（mean±sd） | 逐 seed | CE loss | 训练秒/seed | 总训练 FLOPs |
|---|---:|---:|---|---:|---|---:|
| `none` c1 | 536,200 | 1.0000 ± .0000 | 1/1/1 | .00007 | 42.6/43.0/48.3 | 23.95 T |
| `learned` c6 | 632,712 | 1.0000 ± .0000 | 1/1/1 | .00055 | 48.4/49.5/48.1 | 5.56 T |
| `perceiver2` c6 | 932,488 | .9203 ± .0824 | .9480/.8277/.9853 | .2517 | 75.0/67.4/67.4 | 9.95 T |
| **`perceiver` c6（原版）** | 600,968 | **.5278 ± .0182** | .5073/.5420/.5340 | 1.1985 | 136.4/74.9/72.3 | 6.50 T |

- **E1-e 判定**：`perceiver c6 = .5278 < none − .05 (.95)` → **原 perceiver c6 在 3-hop 上不泛化（−47.2pp vs none）**。结合 Part D：**3-hop 上 c6 结论只对 learned 成立（1.0000）；perceiver2 .9203（−7.97pp）、原 perceiver .5278（−47.2pp）均不成立** → perceiver 系列（latent bottleneck）在更难 3-hop 上明显吃亏，而 learned 块（c6）保持 1.0000；**learned 6× 仍是 3-hop 上最稳的高压缩前端**。perceiver2 比原 perceiver 好 +39.3pp（多层/self-attn/FFN 在 3-hop 上有帮助，但仍未追平）。

**E1-f perceiver2 c6 延长到 4800 步（exploratory；已完成 10:17）**

| 条件（3-hop，perceiver2 c6） | 3000 步（Part D） | **4800 步（本轮延长）** |
|---|---:|---:|
| test acc（mean±sd） | .9203 ± .0824 | **.9139 ± .0954** |
| 逐 seed | .9480/.8277/.9853 | **.9517/.8053/.9847** |
| CE loss | .2517 | .3388 |
| 总训练 FLOPs | 9.948 T | 15.916 T |
| 训练秒/seed（共享 GPU） | 75.0/67.4/67.4 | 267.6/171.2/177.6 |

- 逐 seed 变化（3000→4800）：s0 .9480→**.9517（+0.37pp）**；s1 .8277→**.8053（−2.24pp）**；s2 .9853→**.9847（−0.06pp）** → **均值 −0.64pp（.9203→.9139），无改善**。
- 4800 步轨迹（3-seed 均值 acc）：3000 .8933 → 3600 .9083 → 4200 .9133 → 4800 .9139（**平台**；s0 在 3000 后 ~.95 平台，s1 .7697→.8053 仍缓升，s2 ~.985 平台）。注：4800 步 run 的 cosine 更长，3000 步中间点 acc（.8933）低于 3000 步独立 run 的最终 .9203，属 schedule 差异，比较以各自最终值为准。
- **E1-f 判定**：`mean .9139 ≤ .9203` → **“无改善/更差”**（预注册 §0.3）→ **3000 步的 −7.97pp 差距不是简单的“3000 步预算不够”：延长到 4800 步（+60% FLOPs）未追平（仍 −8.6pp vs none），且高方差持续（s1 .805 vs s2 .985）**。更可能是优化/架构/容量边界（seed 依赖大；4800 内未见收敛到 ceiling）。仍不能断言“更长一定不行”（仅测到 4800 步、3 seeds）。

### 3.6 E2 — 纯训练峰值显存（已完成；`jepa_mem.py`，20 步/B=128，memory-only）

**问题**：v2 的 `run_sup`/`run_jepa` 在训练后调用 `compression.eval_model`（无 `torch.no_grad()`，对 3000 条 test 建 autograd 图），随后才读 `max_memory_allocated`，所以 v2 的 `peak_mem_mb`（perceiver2 c6 706MB、jepa_ft 712MB、3-hop none 1685MB）**不是训练峰值**。

**修复**：`jepa_v2.py` 增加 `eval_nograd`，最终 eval 改用 no-grad；在 final eval **之前**记录 `train_peak_mem_mb`，eval 后记录 `peak_mem_mb`。`jepa_mem.py` 独立单测：20 步真实训练（model+optimizer+batch+activations，B=128），然后分别用旧 `eval_model` / 新 `eval_nograd` 评估 3000 test；`eval_identical` 全 True（loss/acc 完全一致）。

| 条件（20 步，B=128） | 纯训练峰值 train_peak | 旧 `eval_model` 峰值（含 test 图） | 新 `eval_nograd` 峰值（含 3000 test 前向激活） | 旧/纯训练倍数 |
|---|---:|---:|---:|---:|
| perceiver2 c6 | **68.6 MB** | 714.6 MB | 181.3 MB | 10.4× |
| perceiver2 c9 | **63.3 MB** | 574.6 MB | 177.3 MB | 9.1× |
| learned c6 / c9 | **52.9 / 50.1 MB** | 409.5 / 325.0 MB | 100.7 / 90.8 MB | 7.7× / 6.5× |
| perceiver c6 / c9 | **55.6 / 52.0 MB** | 508.3 / 416.8 MB | 167.8 / 166.3 MB | 9.1× / 8.0× |
| perceiver3 c6 / c9 | **78.1 / 71.4 MB** | 878.5 / 712.7 MB | 184.7 / 180.8 MB | 11.2× / 10.0× |
| 3-hop none c1 | **105.0 MB** | 1688.7 MB | 253.0 MB | 16.1× |
| 3-hop learned c6 | **52.9 MB** | 409.5 MB | 100.7 MB | 7.7× |
| 3-hop perceiver c6 | **55.6 MB** | 508.3 MB | 167.8 MB | 9.1× |
| 3-hop perceiver2 c6 | **69.0 MB** | 714.6 MB | 181.7 MB | 10.4× |
| JEPA ft c6（pre→ft） | pre **68.1** → ft **73.1** MB | 718.8 MB | 185.8 MB | 9.8× |
| JEPA ft c9（pre→ft） | pre **62.5** → ft **67.3** MB | 578.6 MB | 181.2 MB | 8.6× |
| JEPA frozen c6（pre→ft） | pre **68.1** → ft **57.8** MB | 387.6 MB | 182.7 MB | 5.7× |
| JEPA frozen c9（pre→ft） | pre **62.5** → ft **54.3** MB | 301.8 MB | 178.7 MB | 4.8× |

- **判据通过**：旧 `eval_model` 峰值复现 v2 记录（perceiver2 c6 714.6 vs 706.5；perceiver3 c6 878.5；3-hop none 1688.7 vs 1684.8；jepa_ft c6 718.8 vs 711.6），而纯训练峰值仅 **50–105 MB**（JEPA 含 predictor+EMA target 为 62–73 MB）→ **v2 的 700–1700MB 是 eval 图污染**；修复后 `eval_nograd` 与旧 eval 结果完全一致。
- 说明：新 runs 的 `train_peak_mem_mb` 是 final eval 之前读的 `max_memory_allocated`，但训练循环里的 `eval_history` 每 300 步在 3000 条 test 上做 **no-grad** 前向（无图，但 B=3000 前向激活仍在），所以 run 记录的 `train_peak_mem_mb` ≈ 167MB（原 perceiver c6 复现）而不是 55.6MB；**纯 B=128 训练峰值以上表 `jepa_mem.py` 的 train_peak 为准**。

### 3.7 E4 — 成本补充（不新跑独占计时）

**JEPA-v2 训练 FLOPs 与 wall-clock 摊销**（c6 = perceiver2 c6；c9 = perceiver2 c9；FLOPs 为实测 matmul+SDPA fwd+bwd；秒数为共享 GPU 下的训练记录，仅参考）：

| 量 | c6 | c9 |
|---|---:|---:|
| pre FLOPs（3000 步） | 10.2364 T | 8.0185 T |
| ft FLOPs（1800 步） | 5.9687 T | 4.7604 T |
| jepa_ft 总 FLOPs | **16.2051 T** | **12.7788 T** |
| sup_long（3600 步）FLOPs | 11.9373 T | 9.5207 T |
| sup_matched（4887/4832 步）FLOPs | 16.2049 T | 12.7789 T |
| break-even 任务数 `K* = pre/(sup_long − ft)` | **1.715 → K≥2** | **1.684 → K≥2** |
| jepa_ft 训练秒（pre / ft / total；共享 GPU） | pre 83.8 / ft 86.3 / total 170.0（s0 316s 受争用） | pre 107.6 / ft 74.6 / total 182.1 |
| jepa_frozen 训练秒（pre / ft / total；共享 GPU） | pre 77.8 / ft 35.1 / total 112.8 | pre 148.2 / ft 62.7 / total 210.8 |
| sup_long 训练秒（共享 GPU） | 55.1 | 90.0（69.5/70.8/129.7） |
| sup_matched 训练秒（共享 GPU） | 174.7 | 202.2（284.6/258.1/64.0，噪声大） |
| sup_short 训练秒（共享 GPU） | 50.9 | 90.9（76.9/89.6/106.1） |

- 解读：c6 下 JEPA pre 的 10.236T 是 sup_short 全程（5.969T）的 1.72×；即使把 pre 摊销到 K 个下游任务，也要 **K≥2** 才能在 FLOPs 上打平 sup_long（且 c6 准确率并无优势 → 不构成收益）。c9 的 break-even 同样是 K≥2（准确率是否有优势看 §3.4）。**未新跑独占计时**；c9 cost 若 c9 JEPA 有效则引用 `jepa_cost.json` 已有 perceiver2 c9 数字（见 §3.4）。

### 3.8 判据对照表（Round-25）

| 判据 | 预注册阈值 | 实测 | 判定 |
|---|---|---|---|
| A3 perceiver3 c9 深度 | `p3 c9 − p2 c9 ≥ +.03` 更深更好；`|diff|≤.02` 无单调收益 | 1.0000 − .9994 = **+.0006** | **未观察到单调深度收益（2 层已足够；3 层持平，仅 +21% 参数）**；c6 也 ceiling |
| E1-b 原 perceiver 复现 | `|diff|≤.02`（c6/c9） | c6 .8609 vs .8609；c9 .4773 vs .4773（**diff=0**） | **复现通过（逐 seed 一致）** |
| mask（span vs values4） | `span − values4 ≥ +.02` | 最终 −.0007（.9989 vs .9996） | **最终 acc 无证据**；早期 ft300 **+5.18pp**（span 更快）→ 早期正贡献 |
| predictor（depth2 vs depth1） | `depth2 − depth1 ≥ +.02` | 最终 −.0010（.9989 vs .9999） | **更深 predictor 无正贡献**；depth1 早期 +5.87pp@ft300、参数 −46.8%、总 FLOPs −11.3% |
| pre 步数（3000 vs 1500） | `pre3000 − pre1500 ≥ +.02` | 最终 −.0011（.9989 vs 1.0000） | **更长 pre 无正贡献**；pre1500 早期 +1.65pp@ft300、总 FLOPs −31.6% |
| E2 纯训练峰值显存 | 修复后应显著低于 v2 含 test 图值；eval 结果不变 | 纯训练 50–105MB vs v2 记录 318–1685MB；eval_identical 全 True | **修复有效**；v2 的 700–1700MB 为 eval 图污染 |
| E4 摊销 | 报 pre/ft/total FLOPs 与 break-even K | c6 pre 10.236T/ft 5.969T/total 16.205T；c9 8.019/4.760/12.779T；K*=1.715/1.684 → K≥2 | c6 准确率无优势 → **不构成收益**；c9 待 E1-d |
| E1-d JEPA c9 | B1c9/B2c9/B3c9/B4c9 | jepa_ft .9938 vs sup_long .9994（−.56pp）/sup_matched .9992（−.54pp）/sup_short .9909（+.29pp）；frozen .5812 | **B1/B2/B3 均持平（ceiling）；B4 frozen <.60 不可用；c9 JEPA 无效**；早期 ft300 +8.3pp、ft600 +4.3pp；同总 FLOPs 无收益 |
| E1-e 3-hop 原 perceiver c6 | `≥ none − .05` | .5278±.0182（−47.2pp vs none） | **不泛化**；3-hop c6 仅 learned 成立（perceiver2 .9203、perceiver .5278） |
| E1-f 3-hop perceiver2 4800 | `≥ .95` 追平；`.9203 < mean < .95` 提升未追平；`≤ .9203` 无改善 | .9139±.0954（.9517/.8053/.9847）；vs 3000 步 .9203 | **无改善/更差（−0.64pp）；4800 未追平；不是简单预算问题；高方差持续** |

### 3.9 执行状态

**§E 全部完成（2026-12-23 10:17）**；无剩余待跑。所有 run 已落盘：`jepa_v2_runs.json`（72 runs：tag `jepa_v2` 69 + tag `jepa_v2_hard4800` 3）、`jepa_v2_summary.json`（tag jepa_v2）、`jepa_v2_hard4800_summary.json`、`jepa_v2_hard4800.log`、`jepa_v2.log`、`jepa_mem.json/.log`、`jepa_cost.json/.log`（23:11 独占，未重跑）。未做：6-02 小 pilot（lead 说先别）；新的独占计时（未放行）；c9 的额外归因/更深变体。

---

## 4. 结论与边界（Round-25）

1. **深度（E1-a）**：`perceiver3` c6/c9 均 **1.0000±.0000**（3/3）→ 与 perceiver2（c6 1.0000、c9 .9994）最终持平（c9 +.0006）；**2 层已足够，3 层无最终 acc 收益、参数 +21.3%**。3 层在 2-hop 上收敛更快（300 步即 1.0 vs perceiver2 300 步 .803/.645），但 3600 步最终相同 → 若只看最终 acc，perceiver2 更划算。
2. **复现（E1-b）**：原 perceiver 3600 步逐 seed 精确复现 #6b sup_long（c6 .8609±.1942、c9 .4773±.0113，diff=0）→ 主报告/harness 可复现。
3. **JEPA-v2 归因（E1-c/E3）**：c6 饱和下，最终 acc 上 **mask（span vs values4）、predictor 深度（2 vs 1）、pre 步数（3000 vs 1500）三项均无正贡献**（|diff|≤.02，数值上 values4/pred1/pre1500 还略高）。早期 ft 有信息：**span mask 早期 +5.18pp@ft300**（.884 vs .832；values4 ≈ sup_short 从零 .833 → 早期加速主要来自 span mask）；**depth1 早期 +5.87pp 且更省**（predictor 参数 −46.8%、pre FLOPs −17.9%、总 FLOPs −11.3%）；**pre1500 早期 +1.65pp 且总 FLOPs −31.6%**（11.09T vs 16.21T）。→ **JEPA-v2 的“更深 predictor + 3000 pre”增强不是必要的；更轻的 depth1 / pre1500 持平或早期更快**。`pre1500+ft`（11.09T，1.0000）≈ `sup_long`（11.94T，1.0000），但仍高于 `sup_short`（5.97T，.9986）→ **仍无净计算效率优势**。
4. **JEPA c9（E1-d）**：`jepa_ft` c9 **.9938±.0076** ≈ `sup_short` .9909 / `sup_long` .9994 / `sup_matched` .9992（B1/B2/B3 均 |diff|≤.02 → **持平 ceiling**；数值上低于 sup_long/sup_matched ~0.5pp）；`jepa_frozen` c9 **.5812±.0367 < .60 → 冻结压缩器不可用**。早期 ft 更快（ft300 +8.33pp、ft600 +4.27pp），但同总 FLOPs 下更差或持平（jepa_ft @9.6T .914 vs sup_long 9.52T .9994）。→ **c9 JEPA 无效**（无 ≥+.02 优势、frozen fail）；c9 仍由 `perceiver2 + 有监督` 最佳（.9994）。按预注册不补 c9 cost；已有 c9 cost 仅作参考列出。
5. **3-hop 边界（E1-e/E1-f）**：`none` 1.0000、`learned` c6 **1.0000**、`perceiver2` c6 **.9203±.0824**、原 `perceiver` c6 **.5278±.0182**。→ **3-hop 上 c6 结论只对 learned 成立**；perceiver 系列均不泛化（perceiver2 −7.97pp，原 perceiver −47.2pp）；perceiver2 比原 perceiver 好 +39.3pp（多层/self-attn/FFN 有帮助）但仍未追平；**learned 6× 仍是 3-hop 最稳的高压缩前端**。4800 步延长：**.9139±.0954**（.9517/.8053/.9847）vs 3000 步 .9203 → **无改善（−0.64pp）、未追平、高方差持续** → 差距**不是简单 3000 步预算问题**，更像优化/架构/容量边界（4800 内未见收敛到 ceiling；s1 .805 仍缓升、s0/s2 平台）。
6. **纯训练峰值显存（E2）**：v2 的 `peak_mem_mb`（318–1685MB）是 `eval_model` 无 `no_grad` 的 test 图污染；修复后纯训练（20 步/B=128）**50–105MB**（JEPA 含 predictor+EMA target 62–73MB；3-hop none 105MB 最高）；旧 eval 峰值复现（perceiver2 c6 714.6、perceiver3 c6 878.5、3-hop none 1688.7、jepa_ft c6 718.8）；`eval_nograd` 后 181–253MB；**旧/新 eval 结果逐位一致**（eval_identical 全 True）。新 runs 的 `train_peak_mem_mb` 为 166–188MB（含 eval_history 的 3000-row no-grad 前向），纯 B=128 训练峰值以 `jepa_mem.py` 为准。
7. **成本摊销（E4）**：JEPA-v2 pre FLOPs c6 **10.236T** / c9 **8.019T**；jepa_ft 总 FLOPs c6 **16.205T** / c9 **12.779T**；sup_long c6 11.937T / c9 9.521T；break-even `K* = pre/(sup_long − ft)` = **1.715（c6）/1.684（c9）→ K≥2** 才在 FLOPs 上打平——但 c6/c9 最终 acc 均无优势，故**摊销不构成收益**。训练墙钟（共享 GPU，仅参考）：c6 jepa_ft 170.0s vs sup_long 55.1s vs sup_matched 174.7s；c9 182.1s vs 90.0s vs 202.2s（噪声大）。**未新跑任何独占计时**。

### 4.1 局限

- toy（8-pair、18 tokens、2-hop/3-hop、固定 4 层 d128、c6/c9、3 seeds）；JEPA 是简化代理（EMA 自蒸馏 + span mask + predictor + MSE），非完整 I-JEPA/真实 teacher；不外推真实 LM/图像/长序列。
- 归因只在 c6（饱和）做；c9 只做 JEPA-v2 vs supervised，未做 c9 归因；未做“更接近 I-JEPA 的 target/predictor 变体”（仅做了 mask/predictor/pre 三项归因，满足“至少一个”）。**6-02 自适应压缩 pilot 已于 11:32–11:49 后补**：见 `jepa_adaptive_prereg.md` / `jepa_adaptive.md`（free c9 entropy triage → c6：test 1.0000、rerun 9.16%、honest 7.666M/−11.1% vs c6；seed0 不省、2/3 seeds 省；JEPA predictor MSE 诊断负；无 wall/生成下游）。
- 4800 延长仅 3 seeds、单任务；高方差（s1 .805）使“容量 vs 优化”无法区分；只测到 4800 步。
- 训练秒数受共享 GPU 争用影响，不可用于效率结论；成本结论仅用 23:11 独占的 `jepa_cost.json`；本轮无新独占计时。
- 3-hop 原 perceiver 的 .5278 与 perceiver2 .9203 都是 3000 步；原 perceiver 未做更长；perceiver3 未上 3-hop。

### 4.2 一句话

**Round-25 把 #6c 的“下一步”全部收口：perceiver3 只更快不更强（2 层足够）；JEPA-v2 的 mask/predictor/pre 增强在 c6 饱和下无最终收益，span mask 仅早期 +5pp，depth1/pre1500 更省；JEPA c9 无优势且 frozen 失败；3-hop 上只有 learned c6 泛化（perceiver2 .920、原 perceiver .528），4800 步未救回；v2 的 700–1700MB 显存是 eval 图污染，纯训练仅 50–105MB。强 perceiver2 + 有监督仍是 2-hop c6/c9 最佳；JEPA 代理在本 toy 中未证明有净收益（不否定 JEPA）。**

---

## 5. 文件清单（Round-25 新增）

- 报告：`arch_test/jepa_v3.md`（本文件；预注册 §0 + 结果 §3 + 结论 §4）；`jepa_v2.md` 顶部已加指向本文件的 Round-25 链接。
- 代码：`jepa_v2.py`（向后兼容新增 `eval_nograd`、`train_peak_mem_mb`、`jepa_pred1_ft`/`jepa_pre1500_ft`、`--pre_short`、FLOP 缓存 key 加 pred_depth/mask_mode）；`jepa_mem.py`（E2）。
- 数据：`jepa_v2_runs.json`（72 runs）、`jepa_v2_summary.json`（tag jepa_v2，69 runs）、`jepa_v2_hard4800_summary.json`、`jepa_v2.log`、`jepa_v2_hard4800.log`、`jepa_mem.json`、`jepa_mem.log`、`jepa_cost.json/.log`（已有）。
- checkpoint：新增 `jepa_v2_ckpt_perceiver_hop2_perceiver3_c{6,9}_sup_long_s{0,1,2}.pt`、`..._perceiver_c{6,9}_...`（复现）、`jepa_v2_ckpt_jepa_hop2_perceiver2_c6_{jepa_values4_ft,jepa_pred1_ft,jepa_pre1500_ft}_s*.pt`、`jepa_v2_ckpt_jepa_hop2_perceiver2_c9_{sup_short,sup_matched,jepa_ft,jepa_frozen}_s*.pt`、`jepa_v2_ckpt_hard_hop3_perceiver_c6_sup_long_s*.pt`、`jepa_v2_ckpt_hard4800/*.pt`。
- 未修改任何已有他人文件；未修改 FINAL_VERDICT.md / VALIDATION_PLAN.md / NEGATIVE_RESULT_RECORD.md（lead 统一整合）。

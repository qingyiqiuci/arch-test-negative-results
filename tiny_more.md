# tiny_more.md — GAP 3-12 / 3-13 / 3-14 的 tiny 剩余项（最终版；mul 未做已标注）

> 2026-12-23，tiny-runner。只新增 `tiny_more_*` 文件；未改 `arch_test` 已有脚本/报告/JSON。预注册见 [`tiny_more_prereg.md`](tiny_more_prereg.md)（08:05 落盘，早于任何本轮 GPU 训练；post-hoc 追加项已在正文/JSON 标 exploratory）。本文件由 lead 决定是否整合进总报告。
> 范围：小模型合成任务（d=128, 2 层 TinyLM，~29 万参数），**不代表 Qwen/真实 LLM**；不宣称 AGI。
> **状态（12:14）**：**全部三项完成 + 安静短槽复测完成**。**3-12 完成 3 seeds**（11:54 落盘）；**3-13 完成 3 seeds × 7 条件**（11:42 落盘）；**3-14 完成 3 seeds + 安静短槽 `timing_rerun`/`train_bench_rerun`**（12:10–12:12，单进程、起 595/640MiB、0% util 起；结果见 §3.3）。**可选 `tiny_more_mul.py`（3×1 乘法 train-in/out + 直读版）未做（时间）**。当前我 0 GPU 进程。校验：`tiny_more_verify.py` 通过（两脚本的复测写入未改变 seeds 断言）。

## 0. 一句话（截至当前）

- **3-12（长链 T=8，7 步赋值，prompt 25；3 seeds 完成）**：**token 0.9213±0.1360（1.000 / 0.9997 / 0.7643）**；**latent_distill 0.9987±0.0015（1.000 / 0.9970 / 0.9990；state 0.9996）**；**latent_final 0.1404±0.0093 ≈ chance**（state 0.1435；连 train-in 仅 14.77%）。→ 按预注册 `latent_parity_holds_T8`；**实际构成：token 收敛的 seed0/1 上两者持平（≤0.3pp）；seed2 是 token 在 2500 步欠拟合（76.43%，train-in 77.07%，两次重跑一致），同 seed latent_distill 99.90% → 固定步数预算下 distill 更稳，不是算力效率（墙钟 latent ~8×）**。train-in≈test（gap ≤0.72pp）→ 不是记忆。解析：tiny old/token=1.032×；Qwen 规模 Lp=25 省 **59.6%**（解析非实测）。
- **3-13（3 seeds 完成）**：**i.i.d. 随机错标被去噪**：noise10（中间步 10% 错标）答 100%/state 100%；noise25 答 100%/state 99.20%；**noise25_chain（全 5 步含最终答案各 25% 错标，final 错标率 24.9%）→ 答案 98.52±2.53%（100/99.97/95.60）、state 99.26%、NLL 0.318**（只有 NLL 大升）。**自生成链：学生≈教师质量**——弱 600 步教师答案 24.5%（per-seed 20.4/19.1/34.0）→ 学生 24.4%（18.9/19.5/34.8）；800 步“中”教师 36.3%（24.8/28.4/55.8；**seed2 为真中等 55.8%**）→ 学生 36.8%（23.8/30.0/56.6）；强教师 99.97% → 学生 99.97%。9 对（教师答案,学生答案）：**corr 0.9997、slope 1.0009、平均|差|0.71pp、max 1.6pp**；state vs 教师中间 token：corr 0.9988、slope 1.0129、平均|差|0.50pp。→ **来源质量敏感：弱/中教师把 latent 学生从 ~100% 拖到 ~19–57%，几乎 1:1 复制；只有正确链（gold 或强教师）才 100%。敏感源是“系统性一致的错误链”，不是随机标签噪声。**
- **3-14（3 seeds + 安静复测完成）**：token 0.9997±0.0006；latent_old 0.9996±0.0005（state 100%，NLL 0.00096）；**latent_direct 0.9999±0.0002（state 100%，NLL 0.00064）→ 质量保持（H14a quality_held）**。实测 FlopCounter/sample：token 49.19M / old 60.49M / **direct 48.99M**（direct/old=0.810，与无缓存公式 0.8108 吻合）。**安静短槽（12:10–12:12，仅我 1 进程，起 595MiB/0%）**：B=1 ms/sample token 3.564 / old 4.012 / **direct 3.331（0.830× old）**；B=32 0.1304/0.1456/0.1212（0.833×）；B=128 0.03234/0.03562/0.02977（0.836×）；全 test3000 0.00488/0.01757/0.01379（0.785×）；**交替训练每步用时 token 5.56 / old 21.25 / direct 18.54 ms → direct/old 0.872（−12.8%/步，6/6 轮 direct<old）**。共享负载时 direct/old 0.905–0.948、绝对值 7–9× 偏高（仅对照）。解析：tiny direct=token（比 old −4.92%）；**Qwen 规模 direct=token，省幅 0%（旧版 −53.8%/−35.5%）** → 直读版拿“Qwen 规模解析算力优势”换“少一步串行延迟/训练时间”；tiny 下它省 4.9% 解析 FLOPs、19% 执行 FLOPs、17–21.5% 安静延迟、12.8% 训练步时。

---

## 1. 3-12：更长链变量追踪（T=8 / n_ops=7 / m=7）+ train-in/out 记忆基线

### 1.1 设置（与预注册一致）

- 任务：`gen_tracking(m=7, n_ops=7)`：prompt = `[a0,b0,SEP,(d,s,k)×7,q]` = **25 tokens**；chain = `[v1..v7,answer]` = **8 tokens**（T=8；原 T=5）。
- 模型/配方同原 `latent_vs_cot.py`：TinyLM d=128、2 层、4 头、d_ff=256、`max_len=48`；token 与 latent 参数均 **290,439**（`params_match`；比原 288,007 多 `max_len` 32→48 的 pos embedding 2,048）。
- 2500 步，bs=256，lr 1.5e-3 cosine→1e-4，warmup 100，wd=0.01，clip 1.0；train 120,000 随机程序（seed 123），test 3,000 新程序（seed 999）；**train-in** = 训练池前 3,000 个程序（同一批被训练过的程序）。3 seeds = 0,1,2（**全部落盘**；seed0 08:24、seed1 11:29、seed2 11:54；期间两次被 lead 暂停，seed1 第一次丢失后重跑，seed2 两次结果一致）。
- 说明：新脚本在每个条件构造模型前显式 `torch.manual_seed(seed)`（原脚本模型初始化未显式绑定 seed；本脚本更严格，不改变配方/预算）。
- 环境：GPU（RTX 5080 16GB），共享负载（并行 Qwen/其他 tiny 任务；token seed0 21s、latent 140–209s 为共享下墙钟，仅参考）。

### 1.2 结果（3 seeds；test 3000；均值±样本 sd；括号 per-seed）

| 条件 | 答案 acc | 中间状态 acc（logit-lens v1..v7） | 整链 exact | 答案 NLL | train-in acc | train-in − test | 训练墙钟（共享，仅参考） | 参数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| token CoT（greedy 8 tokens） | **0.9213±0.1360**（1.000 / 0.9997 / **0.7643**） | 链 token 0.9983；整链 0.9209 | 0.9209±0.1367 | — | 0.9236±0.1324（1.0 / 1.0 / 0.7707） | +0.22pp（0 / +0.03 / +0.63pp） | 30.3±8.7 s | 290,439 |
| latent final-only | **0.1404±0.0093**（0.1457 / 0.1460 / 0.1297） | 0.1435±0.0010（≈chance 0.1429） | 0.0000 | 1.9472±0.0010 | 0.1477±0.0058（0.1420 / 0.1473 / 0.1537） | +0.72pp（−0.37 / +0.13 / +2.40pp） | 265.1±56.4 s | 290,439 |
| **latent + gold CoT 逐步蒸馏** | **0.9987±0.0015**（1.000 / 0.9970 / 0.9990） | **0.9996±0.0004**（1.0 / 0.9991 / 0.9997） | 0.9966±0.0041 | 0.0083±0.0104 | 0.9990±0.0017（1.0 / 0.997 / 1.0） | +0.03pp（0 / 0 / +0.10pp） | 247.4±121.3 s | 290,439 |

- **H12a → `latent_parity_holds_T8`（按预注册规则；但需按 per-seed 解读）**：token 均值 0.9213（≥0.90，故不触发“token 未学会→不可判定”的均值规则）；`latent_distill` 0.9987（≥0.95），token−distill = **−7.73pp**（≤2pp）→ 规则判“追平”。**真实构成**：
  - seed0：token 1.0000 vs distill 1.0000（gap 0）；seed1：token 0.9997 vs distill 0.9970（token +0.27pp）→ **token 收敛时两者在 ±0.3pp 内持平**。
  - **seed2：token 仅 0.7643（train-in 0.7707、teacher-forced token acc 0.9694），而 distill 0.9990（state 0.9997、train-in 1.000）**。seed2 token 在 2500 步预算下**欠拟合**（重跑两次均 0.7643/0.7707，确定性）；latent+distill 在同一预算/数据下学满。→ 3-seed 均值差（+7.73pp）全部来自 seed2 的 token 欠拟合。**不是“latent 算力效率更高”**：latent 每步更贵，token 训练墙钟 30s vs latent 247s；等墙钟 token 可跑多得多步。准确说法：**固定 2500 步 budget 下，latent+逐步蒸馏在 T=8 上对 seed 更稳；token 收敛的 seed 上两者追平**。此 seed2 欠拟合也触发预注册“若 token 本身 <0.90 → 不可判定”的逐-seed 版本（均值未触发；作为限制/注记保留）。
- **H12b → `final_only_still_fails`**：latent final-only 14.04%±0.93（chance 14.29%；0.1457/0.1460/0.1297），state 14.35%，train-in 14.77% → 比 T=5 的 21.17% 更低，**长链下 final-only 完全学不到**（连训练集也≈chance）。
- **H12c → `no_memorization_explanation`**：train-in−test：token +0.22pp、final-only +0.72pp、distill +0.03pp（per-seed 最大 +2.40pp 为 final-only seed2，但该条件 train-in 仅 15.4%）；全部 |gap|≤2pp → 准确率不能由记住训练程序解释；token seed2 的 train-in 77.1%≈test 76.4% 也说明是欠拟合而非过拟合/记忆。
- 训练墙钟（共享 GPU，仅参考，波动大）：token 30.3±8.7s；latent final 265.1±56.4s（~8.8×）；latent distill 247.4±121.3s（~8.2×；s1 单次 379s 因重负载）。T=8 的 latent 串行反传比 T=5 更贵；墙钟不用于效率结论。

### 1.3 FLOPs 解析（KV-cache 推理；解析值非实测）

**tiny 实际**（d=128, 2 层, d_ff=256, head_vocab=7, Lp=25, T=8；`tiny_more_lib.analytic_flops`）：

| | token CoT | latent 旧式反馈 | 直读版（参考） | 比 |
|---|---:|---:|---:|---:|
| FLOPs / 样本 | 17.021 M | 17.565 M | 17.021 M | old/token = **1.032×**（tiny 下 latent 仍略贵 +3.2%） |
| 相对 token | 1.000 | 1.032 | 1.000 | 直读版省 old 的 3.1%（见 §3） |

- 原 T=5 时 tiny old/token=1.052×；T=8 时 +3.2%——链更长时 prompt 前向摊薄，而每步 proj 相对 head 仍大，tiny 下 latent 仍**不省**。
- **Qwen2.5-0.5B 规模解析**（24 层, d=896, d_ff=4864, V=151936; per-token layer 29.81888 MFLOPs, lm_head 272.269312 MFLOPs, proj 1.605632 MFLOPs；**非实测**）：

| prompt 长度 | token GFLOPs | latent old GFLOPs | old/token | 省 | (直读版=token) |
|---|---:|---:|---:|---:|---:|
| Lp=25（本题） | 3.144 | 1.269 | 0.404 | **59.6%** | 3.144（省 0%） |
| Lp=16（对照） | 2.875 | 1.001 | 0.348 | 65.2% | 2.875 |
| Lp=50（对照） | 3.889 | 2.015 | 0.518 | 48.2% | 3.889 |

- 结论：链更长（T=5→8）时 Qwen 规模下 latent 旧式反馈的解析省幅**更大**（59.6–65.2% @Lp=25/16；T=5 时 53.8–69.5% @Lp=16/50）；来源仍是跳过 T−1 次 lm_head，代价是 1 个额外 backbone+proj 反馈步 + 串行训练更贵。**解析、非实测**。

### 1.4 结论（3 seeds 完成）

- **长链 T=8（7 步赋值）上，“必须逐步蒸馏才能学会”再次成立且更强**：final-only 3 seeds 14.04% ≈ chance（连 train-in 14.8% 也≈chance）；加 gold 逐步蒸馏后 99.87%（state 99.96%）。
- **latent 是否仍追平 token**：在 token 收敛的两个 seed 上**持平**（100 vs 100；99.97 vs 99.70，差 ≤0.3pp）；第三个 seed token 自身在 2500 步欠拟合（76.43%，train-in 77.07%，两次重跑一致），而 latent_distill 同 seed 99.90% → 按预注册均值规则判 `latent_parity_holds_T8`，但更准确的说法是 **“token 收敛时追平；固定步数预算下 latent+蒸馏对 seed 更稳，seed2 反而超过 token”**；**不能**据此说 latent 更省算力（墙钟 ~8×，等墙钟 token 可多跑很多步）。→ 继 T=5 后，**latent 的“优势”仍只是“不劣于 token（在蒸馏+足够优化下）”**，并未显示准确率上的普遍优势；T=8 暴露了 token CoT 在固定 2500 步预算下的优化脆弱性（seed2），这本身是新发现/限制。
- **记忆基线**：三条件 train-in≈test（|gap|≤0.72pp 均值；最大 2.4pp 是 final-only 的 chance 级波动）→ 不是记忆；120k 随机程序空间大。
- **算力解析**：tiny 下 latent old/token = 1.032×（+3.2%，不省）；Qwen2.5-0.5B 规模解析 Lp=25 时省 **59.6%**（Lp=16 65.2%、Lp=50 48.2%），比 T=5 的省幅更大（链更长→跳过更多 lm_head）；训练墙钟 ~8–9× token（共享负载，仅参考）。**解析非实测**；直读版对照见 §3（会把 Qwen 规模省幅归零）。
- **未做**：2×2/多位数乘法、T=10+ 长度外推、T=8 上 token 的更长训练/课程（以救 seed2 欠拟合）、3×1 乘法的 train-in/out 部分记忆基线（`tiny_more_mul.py` 未跑）。

---

## 2. 3-13：噪声 / 自生成链蒸馏（3 seeds × 7 条件完成）

### 2.1 设置（与预注册 §2 一致）

- 任务 = 原变量追踪 T=5（m=7, n_ops=4, prompt 16, chain 5；120k train / 3k test；2500 步，bs 256，lr 1.5e-3，warmup 100）。latent + 全 5 步逐步蒸馏（distill_w=1.0）；评测对 gold。
- 条件：`gold`；`noise10` / `noise25`（gold 链的**中间步 v1..v4** 各以 p=0.10/0.25 替换为随机**错误**值 0..6；**最终答案目标永远保持 gold**）；`selfgen_full`（同 seed 的 2500 步 token 教师 greedy 生成 120k 训练链，5 步全用生成链作目标）；`selfgen_weak`（弱 token 教师；预算校准见下）。
- **post-hoc 探索条件（非预注册，随 313 续跑）**：`noise25_chain` = gold 链的**全部 5 个目标（含最终答案）**各自独立以 p=0.25 替换为随机错误值（即“结果/步骤”都被污染；设计时预期学生最多拟合带噪标签 → 答案 acc ≈0.75 上限）；用于与“只坏中间步、最终答案保持 gold → 100%”直接对照。**实测推翻该预期：学生答案 98.52%（见 2.3）**——随机错标被去噪。另 `selfgen_mid`（800 步教师）；两者在 JSON/报告中标 exploratory。
- **弱教师预算校准**（pilot 在第一轮完整 run 开头重跑，seed0 token-only，5000 训练 prompt 的 in-sample 链 exact）：100 步 **0.0024**；300 步 **0.0636**；600 步 **0.1840**。预注册规则（300 步链错误率落 [10%,70]% 才固定 300，否则取 100/600 中错误率更接近 30–50%）→ 300 步链错误率 93.6% 不在范围 → 选 **600 步**；`--append` 续跑复用该 pilot。**注意**：600/800 步处于学习相变陡峭区，教师质量 **seed 间/run 间波动很大**：600 步 in-sample 先后见到 0.0978 / 0.1840；3 seeds 的实际弱教师 test 链 exact 为 **0.0990 / 0.0987 / 0.2953**、答案 **0.2040 / 0.1907 / 0.3403**；800 步“中”教师 test 链 **0.1723 / 0.2170 / 0.5580**、答案 **0.2483 / 0.2840 / 0.5580**。这反而使 9 个（seed×预算）教师覆盖了 19%→100% 的答案质量谱，成为本实验的“来源质量”梯度（见 §2.2/2.3）。
- 环境：GPU（`device=cuda`）。seed0 的 gold/noise10/noise25 在 legacy replica 共享窗口内训练（171–191s/条件）；其余条件在 release 后共享负载下训练（159–275s/条件）；期间 313 曾被 lead 暂停/续跑两次（`--append` 只续未完成条件；seed0 的 gold/noise10/noise25 为第一轮权重，其余为续跑权重；各条件独立，不影响条件间比较）。**全部 3 seeds × 7 条件于 11:42:25 完成**（`tiny_more_313.json`，complete=True，无 NaN）。

### 2.2 教师质量（3 seeds；test 3000；`tiny_more_313.json` 的 `teachers`）

| 教师 | 步数 | train-in 链 exact | test 链 exact（per-seed） | test 答案 acc（per-seed） | test 中间 token acc |
|---|---:|---:|---|---|---:|
| 强 token 教师 | 2500 | 0.9999 | **0.9996**（1.000 / 0.9987 / 1.000） | **0.9997**（1.000 / 0.9990 / 1.000） | 1.0000 |
| 弱 token 教师 | 600 | 0.1724 | **0.1643**（0.0990 / 0.0987 / 0.2953） | **0.2450**（0.2040 / 0.1907 / 0.3403） | 0.6616 |
| “中”教师（post-hoc 探索） | 800 | 0.3210 | **0.3158**（0.1723 / 0.2170 / 0.5580） | **0.3634**（0.2483 / 0.2840 / 0.5580） | 0.8380 |

→ **教师质量跨 seed 差异很大**：600 步弱教师在 seed0/1 只有 ~10% 链（答案 20.4%/19.1%），seed2 却到 29.5% 链（答案 34.0%）；800 步“中”教师 seed0/1 为 17.2%/21.7% 链（答案 24.8%/28.4%），**seed2 达到 55.8% 链 = 55.8% 答案（真正的中等质量点；中间 token 99.98%）**。→ 9 个（seed×预算）教师覆盖 **19%→100% 答案质量**，正好构成“蒸馏来源质量”的灵敏度梯度；也说明 short-budget token 教师处于相变陡峭区、其质量不能只由步数决定（限制）。

### 2.3 学生结果（3 seeds；test 3000；均值±样本 sd；括号 per-seed）

| 条件 | 答案 acc | 中间状态 acc（logit-lens vs gold；v1..v4） | 每步 acc 均值（v1..v5，对 gold） | 答案 NLL | 末 50 步 loss |
|---|---:|---:|---|---:|---:|
| gold | **0.99956±0.00051**（1.0 / 0.9997 / 0.999） | **1.0000**（1/1/1） | [1, 1, 1, 1, 0.9996] | 0.00096 | 0.0009 |
| noise10（实际 9.97% 中间标签错；34.4% 程序含错步） | **1.0000±0**（1/1/1） | **1.0000**（1/1/1） | [1, 1, 1, 1, 1] | 0.00209 | 0.507 |
| noise25（实际 25.04% 中间标签错；68.4% 程序含错步） | **1.0000±0**（1/1/1） | **0.99197**（0.9759 / 1.0 / 1.0） | [1, 1, 1, 0.9679, 1] | 0.00223 | 1.021 |
| `noise25_chain`（post-hoc；全部 5 步含最终答案各 25% 错标） | **0.98522±0.02531**（1.0 / 0.9997 / **0.9560**） | **0.99258**（1.0 / 0.9999 / 0.9778） | [1, 1, 1, 0.9703, 0.9852] | 0.31844 | 2.049 |
| selfgen_full（强教师链；5 步全用生成链） | **0.99967±0.00058**（1.0 / 1.0 / 0.999） | **1.0000**（1/1/1） | [1, 1, 1, 1, 0.9997] | 0.00120 | 0.0012 |
| selfgen_weak（弱教师链） | **0.2440±0.0901**（0.1887 / 0.1953 / 0.3480） | **0.65697**（0.5384 / 0.5452 / 0.8873） | [1, 0.7036, 0.5759, 0.3484, 0.2440] | 3.14159 | 0.936 |
| selfgen_mid（post-hoc；800 步教师链） | **0.36811±0.17413**（0.2383 / 0.3000 / 0.5660） | **0.84661**（0.7248 / 0.8151 / 0.9999） | [1, 0.999, 0.7916, 0.5959, 0.3681] | 2.84347 | 0.642 |

- 噪声统计（seed0 例；3 seeds 同分布）：`noise10` = 47,873/480,000 中间标签错（9.97%）、34.36% 程序含错步；`noise25` = 120,209/480,000（25.04%）、68.42% 程序含错步；`noise25_chain` = 149,763/600,000 标签错（24.96%）、**76.24% 程序含 ≥1 错标、最终答案目标 29,885/120,000 被改错（24.90%）**（seed1/2 类似：final 错标 24.9%/25.2%）。
- **H13a → 两类噪声都 `robust`（按预注册答案判据）**：noise10 答案 100%（drop 0pp，≥.95）、state 100%；noise25 答案 100%（drop 0pp，≥.90）、state 99.20%（仅 seed0 的 v4 一步 90.37%）；**`noise25_chain` 答案 98.52%（drop 1.43pp，≥.90；seed2 最低 95.6%）、state 99.26%**。NLL 随噪声单调上升（0.0010 → 0.0021 → 0.0022 → 0.318），说明模型在输出分布上“看到了”标签噪声，但 argmax 仍学会真实函数。
- **H13b → `selfgen_full` = `matches_gold`；`selfgen_weak` = `sensitive_to_weak_source`**：selfgen_full 0.99967 vs gold 0.99956（差 +0.011pp）→ **强教师自生成链可完全替代 gold 链**；selfgen_weak 24.40% vs gold 99.96%（−75.6pp）→ **极敏感**。
- **来源质量定量关系（3 seeds × 3 教师质量 = 9 对）**：教师答案 → 学生答案：弱 20.4/19.1/34.0% → 18.9/19.5/34.8%；“中” 24.8/28.4/55.8% → 23.8/30.0/56.6%；强 100/99.9/100% → 100/100/99.9%。**9 对相关 corr=0.9997、回归斜率 1.0009、截距 0.0007、平均|差| 0.71pp、最大 1.6pp**；教师中间 token acc → 学生 state acc：**corr=0.9988、斜率 1.0129、平均|差| 0.50pp、最大 2.5pp**。→ **学生几乎逐点复制教师质量：没有放大、也没有“部分保留/去噪”**（学生均值：弱 24.4% vs 教师 24.5%；中 36.8% vs 36.3%；强 99.97% vs 99.97%）。每步曲线也复制教师错误结构（如 weak s0 学生每步 [1.00, .55, .36, .24, .19]；v1 仍 100% 因 prompt 唯一决定 v1、可从 prompt 自行算对，教师 v1 错标被当噪声）。
- **关键区分（最硬结论）**：**i.i.d. 随机错标被去噪**（即使 25% 标签错、含最终答案：答案 98.52%、state 99.26%，只有 NLL 0.318 升高）；**自生成弱/中教师的结构化、与 prompt 一致的错误链被复制**（学生 ≈ 教师，最低 18.9%）。→ “蒸馏来源质量”敏感的不是“标签里有随机错”，而是“**错误是否系统性一致（教师真的按错误算法/错误链生成）**”。可操作含义：用 self-generated CoT 蒸馏时，**teacher 的链正确率/答案正确率是学生质量的上限预测器（≈1:1）**；随机标注噪声反而可容忍（但 NLL 升高、极端 seed 会掉几个点）。
- **H13c**：无任何条件塌缩到 chance（1/7=14.29%）或以下；无 NaN/非有限 loss；3 seeds 全部落盘。



---

## 3. 3-14：v1 直读版（3 seeds 完成；含安静短槽复测）

### 3.1 设计（预注册 §3）

- `TinyLMDirect`：prompt 前向得 `h_0`；**`head(h_0)` 直接读 v1**；之后仅 T−1=4 个反馈步（`x_i = proj(h_{i-1}) + pos + step_emb[i-1]`，读 v2..v5）；纯 latent 回灌，参数与旧版完全相同（`step_emb` 仍 T 个，最后一个不用）。
- 条件（tracking T=5，3 seeds）：token / latent_old（T 个反馈步，gold 蒸馏）/ latent_direct（T−1 步，gold 蒸馏）。
- 指标：答案 acc、每步 state acc、NLL、训练墙钟；**解析 KV-cache FLOPs**（tiny + Qwen Lp=16/50）；**实测 FlopCounterMode FLOPs**（当前无 KV-cache 参考实现）；**CUDA-event 推理延迟**（B=1/32/128 + 全 test 3000；模型间逐轮交替；`tiny_more_314_timing.py` 可在安静窗口从 ckpt 复测）。

### 3.2 解析 FLOPs（`tiny_more_lib.analytic_flops`；KV-cache 推理）

**tiny（T=5, Lp=16）**：token = **10.6258 M**；latent_old = **11.1757 M**（old/token = 1.0517×，+5.2%）；latent_direct = **10.6258 M**（= token，恰好相等；direct/old = 0.9508×，比旧版省 **4.92%**）。

**Qwen2.5-0.5B 规模解析（T=5）**：

| prompt 长度 | token GFLOPs | latent_old GFLOPs | old/token（省） | latent_direct GFLOPs | direct/token |
|---|---:|---:|---:|---:|---:|
| Lp=16 | 1.9643 | 0.9065 | 0.4615（**−53.8%**） | 1.9643 | **1.000（省 0%）** |
| Lp=50 | 2.9780 | 1.9200 | 0.6447（**−35.5%**） | 2.9780 | **1.000（省 0%）** |

→ **直读版在任意规模下解析 FLOPs 与 token CoT 完全相等**（都是 prompt 1 次 + (T−1) 次 `proj+backbone+head`）。旧版 latent 的 Qwen 规模省幅（53.8%/35.5%）全部来自“链步只用 1 次 lm_head”；它多走的那个 `backbone+proj` 步（~31.4 MFLOPs）比 T−1 个 lm_head（~1089 MFLOPs）便宜得多。**故直读版是用“放弃 Qwen 规模解析算力优势”换取“少一个串行反馈步（训练/延迟）”。** 314 实测已确认该收益幅度：安静下推理 −17~−21.5%、训练每步 −12.8%（§3.3）。

### 3.3 实测结果（3 seeds；`tiny_more_314.json`；质量/FLOPs 与负载无关；延迟 = 共享 + 安静短槽复测）

**质量（test 3000；均值±样本 sd；括号为 per-seed）**

| 条件 | 答案 acc | 中间状态 acc（v1..v4） | 答案 NLL | 整链 exact | 训练墙钟（共享，仅参考） | 参数 |
|---|---:|---:|---:|---:|---:|---:|
| token CoT | 0.99967±0.00058（1.0 / 0.9990 / 1.0） | 链 0.99956 | — | 0.99956 | 42.9±6.7 s | 288,007 |
| latent_old（T 个反馈步） | 0.99956±0.00051（1.0 / 0.99967 / 0.9990） | **1.0000** | 0.00096±0.00128 | 0.99956 | 238.7±33.0 s | 288,007 |
| **latent_direct（v1 直读，T−1 步）** | **0.99989±0.00019**（1.0 / 0.99967 / 1.0） | **1.0000** | **0.00064±0.00095** | 0.99989 | 198.1±58.6 s | 288,007 |

- **H14a → `quality_held`**：direct 0.99989 ≥0.95；old−direct = −0.033pp（≤1pp，方向还略好）；state 100%（≥0.98）→ **v1 直读保持质量**（3 seeds：s0 100%、s1 与 old 同为 2999/3000、s2 100%）。参数量三者均 288,007（`params_match`）。
- **训练墙钟（共享满训练，不可作准）**：direct/old 均值 = 0.830×（per-seed：s0 149.6/223.9=0.668、s1 263.3/215.8=**1.220**、s2 181.4/276.5=0.656）。s1 反转是共享负载漂移 → 用安静短槽的交替每步 benchmark 替代（下）。token 训练 42.9s 仍最快（并行 teacher forcing）。
- **实测执行 FLOPs**（`FlopCounterMode`，batch=16，当前无 KV-cache 参考实现）：token **49.192 M**、old **60.489 M**、direct **48.995 M** /sample → direct/old = **0.8100**（理论无缓存公式 90/111 = 0.8108，吻合）、direct/token = 0.9960。→ 当前实现里直读版少一整次前缀前向，省 ~19% 执行 FLOPs；与解析 KV-cache 的 −4.9% 不同口径，分列。

#### 推理延迟：共享（10:09，`latency`）vs 安静短槽复测（12:10–12:12，`timing_rerun`）

**安静短槽复测**（仅我 1 个进程；起 595MiB/0%、trainbench 起 640MiB/0%；`tiny_more_314_timing.py`，reps=1.5×；3 seeds 均值±sd；CUDA-event median；ms/sample）：

| batch | token | latent_old | latent_direct | direct/old | direct/token |
|---|---:|---:|---:|---:|---:|
| **B=1** | 3.564±0.025 | 4.012±0.035 | **3.331±0.019** | **0.830** | 0.935 |
| **B=32** | 0.13039±0.02444 | 0.14557±0.02875 | **0.12123±0.02250** | **0.833** | 0.930 |
| **B=128** | 0.03234±0.00719 | 0.03562±0.00741 | **0.02977±0.00641** | **0.836** | 0.921 |
| 全 test 3000 | 0.00488±0.00009 | 0.01757±0.00377 | **0.01379±0.00169** | **0.785** | 2.825 |

- B=1 per-seed（token / old / direct）：3.5922/4.0506/3.3533、3.5562/3.9999/3.3222、3.5432/3.9846/3.3177 → **3/3 seeds direct < old，极稳定**；安静下 **direct 比 old 快 17.0%（B=1）、16.7%（B=32）、16.4%（B=128）、21.5%（全 test3000）**。direct 甚至略快于 token（0.92–0.94×，B≤128；因 token 链步需 embed 查表+adapter，direct 直接 proj(h)，实现计算略不同；差距小，不作强结论）。全 test3000 的 token 仍因 batch 1500 vs latent 256 分块而偏快，不作算法结论。
- **共享时（10:09）对照**：B=1 token 28.83 / old 37.57 / direct 34.01（direct/old 0.905）；B=32 0.894/1.154/1.050（0.910）；B=128 0.1785/0.2263/0.2144（0.948）；全 test3000 0.00887/0.08878/0.08116（0.914）。→ 共享负载把绝对延迟放大 7–9×（B=1 28–38ms vs 安静 3.3–4.0ms），并把 direct/old 比值从 0.83 拉高到 0.90–0.95（竞争噪声）；**安静数字为报告主用，shared 仅作对照**。

**训练每步用时：安静短槽交替 benchmark**（`tiny_more_314_trainbench.py`：同进程、同数据流、同优化器；6 轮 × 80 步，轮内三模型交替；warmup 20 步；ms/step 中位数；起 640MiB/0%）：

| 模型 | 6 轮 ms/step | 中位数 | 相对 token |
|---|---|---:|---:|
| token | 6.19 / 5.83 / 5.38 / 4.80 / 5.73 / 4.20 | **5.555** | 1.00× |
| latent_old | 25.75 / 23.92 / 20.53 / 21.97 / 19.37 / 18.05 | **21.253** | 3.83× |
| **latent_direct** | 18.74 / 20.70 / 18.34 / 19.40 / 16.03 / 15.35 | **18.542** | 3.34× |

→ **direct/old = 0.872（每步训练省 12.8%；6/6 轮 direct<old）**；direct/token = 3.34×、old/token = 3.83×。与共享满训练均值 0.830× 方向一致（安静每步 −12.8% 更可信；满训练还含初始化/eval/负载波动；理论“少 1/5 反馈步+共同前缀”≈−13–17%，吻合）。

- **H14c → `direct_faster_than_old`（安静确认）**：推理 B=1/32/128 0.830–0.836×、全 test 0.785×；训练每步 0.872×；3/3 seeds 与 6/6 轮方向一致。
- **H14d**：实测 direct/old = 0.810 ≈ 无缓存公式 90/111 = 0.8108 ✓（token 与 direct 都只需 90 个“前缀前向单位”，old 需 111；旧版第 1 个反馈步在 prompt 上重算一次全前缀，此后每步都比 token 多一个位置）。→ “旧版多一个反馈步”在**未缓存参考实现**下贵 ~23%（old/direct=1.235；训练每步 1/0.872=1.147），而在 KV-cache 解析下只贵 4.9%（tiny）/ 2.0–2.2×（Qwen 规模，old/direct = 2.17 / 1.55；那里是 head 主导）。
- **H14b** 见 §3.2：tiny direct=token；Qwen 规模 direct=token（省 0%），旧版 −53.8%/−35.5%。

**小结（3-14）**：v1 直读版**质量保持**（0.9999 vs 0.9996，NLL 0.00064 vs 0.00096；3 seeds 一致）；安静短槽下相对旧版：**推理延迟 −17%（B=1）~ −21.5%（全 test3000）、训练每步 −12.8%、无缓存执行 FLOPs −19%、解析 tiny FLOPs −4.9%**；**代价是 Qwen 规模解析优势归零（direct=token；旧版省 53.8%/35.5%）**。→ “少一个反馈步”是**延迟/训练成本优化**，不是算力优势；若目标是省推理 FLOPs，应保留旧版（多一步但只 1 次 lm_head）或只在 latency-bound 场景用直读版。

---

## 4. 可选补充（时间允许）

- `tiny_more_mul.py`：3×1 乘法 train-in/out 部分记忆基线（train 6200 组合 / test 1000 留出）+ 直读版（token / latent_final / latent_distill / latent_direct_distill，3 seeds）。脚本已就绪、小步 smoke 通过（实际在 GPU 上）；**未跑（时间不足：312/313/314 与共享 GPU 排队占满预算；仅保留脚本，无结果、不引用）**。因此 3×1 乘法“部分记忆基线”问题（原报告 §5 提到 7200 组合不能排除部分记忆）本轮**未补**；T=8 tracking 的 train-in/out 基线与 314 的 train-in/out 不直接回答乘法。如实标注为未做。

---

## 5. 限制与诚实注记

- **小模型合成任务**：d=128、2 层、~29 万参数、2500 步；结论只到“该任务/该预算的 tiny 模型”，不能外推 Qwen/真实 LLM；FLOPs 除 314 的 FlopCounter 外均为解析值。
- **3-12**：seed2 的 token CoT 在 2500 步预算下**欠拟合**（test 76.43%、train-in 77.07%；重跑两次均 76.43%，是 seed 特定而非随机噪声）；因此 3-seed 均值里 token 不是“100% 天花板”，H12a 的“diff≤2pp”判据对 seed2 的含义不同（需看 per-seed；见 §1.2 最终表与注记）。train-in 是训练池前 3000 个程序（in-sample 诊断，不是独立留出）；“T=8”只比原 T=5 长 3 步，未做长度外推（如 T=10/12 OOD）或 2×2 乘法；未加更多步数/课程去救 token 的 seed2 欠拟合。
- **3-13**：
  - `noise10/25` 只污染**中间步目标**、最终答案目标仍是 gold → 测的是“过程标签噪声 + 真实答案锚定”。为补“最终答案也被污染”，post-hoc 加了 `noise25_chain`（全部 5 步含最终答案各 25% 随机错标；**非预注册，exploratory**）。设计时预期答案 ≤~0.75，**实测 98.52%（seed2 最低 95.60%）**：i.i.d. 随机错标（含最终答案）被大幅去噪，但 NLL 从 0.001 升到 0.318、seed2 掉 4.4pp → “argmax 鲁棒、概率校准/尾部有代价”，不是免费。`selfgen_*` 则是“教师生成的最终答案”被当作目标（含教师末步错误）。
  - 教师质量对 600/800 步极敏感且 seed 间差异大（弱/中/强教师 test 答案：seed0 20.4/24.8/100、seed1 19.1/28.4/99.9、seed2 34.0/55.8/100）；本轮据此把教师质量当作跨 9 个（seed×预算）点的连续变量来分析（corr 0.9997、slope 1.0009）。**限制**：只有 3 seeds × 3 个教师预算；教师质量与 seed 相关（seed2 全部更强），但同一 seed 内 weak→mid→full 的单调梯度清晰（如 s2：34.0%→55.8%→100% 教师对应 34.8%→56.6%→99.9% 学生），说明“学生≈教师”不是纯 seed 混杂。
  - 第一次短暂运行的 GPU partial（`tiny_more_313_gpu_partial.json`）不用于主报告；主报告用 `tiny_more_313.json`（3 seeds 全部 7 条件）。其中 seed0 的 gold/noise10/noise25 是第一轮权重，其余为续跑权重；各条件独立训练，条件间比较不受影响。seed0 教师值在续跑时被重训覆盖（最终 full 100%、weak 9.90%、mid 17.23%），`selfgen_full/weak/mid` 目标链来自这组重训教师；`selfgen_full` 的强教师 3-seed 均值为 99.96% 链（非 100%），所以它本身含 ~0.04–0.13% 错误链，仍与 gold 持平。
  - “随机错标被去噪 vs 系统错误链被复制”的机制解释是事后解释，未做专门消融（如固定教师链错误率、只改变错误是否与 prompt 一致）。
  - `selfgen_mid`（800 步）与 `noise25_chain` 均为 post-hoc 探索（预注册只含 gold/noise10/noise25/selfgen_full/selfgen_weak）；主判据 H13a/H13b 仍按预注册 5 条件判定（结论与加入探索条件一致）。
- **3-14**：实测 FlopCounter/延迟针对当前**无 KV-cache 的参考实现**（每步重算全前缀），因此绝对 FLOPs 与解析值不同；解析值才是“优化实现”的算法对比。10:09 的共享负载延迟（80–90% util、5–6 并发进程，B=1 28–38ms）只作对照；**安静短槽复测（12:10–12:12，仅我 1 进程，起 595/640MiB、0% util）写入 `timing_rerun` / `train_bench_rerun`，为报告主用**。共享下满训练墙钟 per-seed 反转（s1 direct 263s > old 216s）不可用；trainbench（6 轮×80 步，轮内交替）给每步中位数 direct/old=0.872。全 test3000 的 token vs latent 比值混入 batch/launch 差异（token batch 1500 vs latent batch 256），不作算法结论；B=1/32/128（同 batch）与 trainbench 才用于 direct vs old。
- **设备注记**：Windows 下 `CUDA_VISIBLE_DEVICES=''` 不生效（空值等于未设置），所谓“CPU pilot”实际仍在 GPU 上跑（脚本 `tiny_more_313_pilot.py`、`tiny_more_314_cpupilot.json` 均如此）；JSON 中 `device=cuda` 为准。**真正 CPU 需 `CUDA_VISIBLE_DEVICES=-1`（已验证 `torch.cuda.is_available()=False`）**，但正式 run 未用 CPU；10:25–10:55 weak RL 窗口期间仅做报告/校验，未起 GPU 或 CPU 训练。
- 未改任何既有文件；未改总报告。

---

## 6. 文件清单

- 预注册：`tiny_more_prereg.md`
- 共享库：`tiny_more_lib.py`
- 3-12：`tiny_more_312.py` → `tiny_more_312.json` / `.log`（3 seeds 完整；`--append` 续跑）；`tiny_more_312_smoke.json`（测试）
- 3-13：`tiny_more_313.py` → `tiny_more_313.json` / `.log`（3 seeds × 7 条件完整；`--append --with_mid --with_chain_noise` 续跑）；`tiny_more_313_gpu_partial.json/.log`（第一次短暂运行，留档不用）；`tiny_more_313_pilot.py` → `tiny_more_313_pilot_cpu.json`（名不副实：实际 GPU pilot，含 100/300/600/800/1000/1200 步）；`tiny_more_313_smoke.json`（测试，含 mid/chain_noise/append）
- 3-14：`tiny_more_314.py` → `tiny_more_314.json` / `.log`、`tiny_more_314_ckpt_*_s{0,1,2}.pt`；`tiny_more_314_timing.py` → 安静复测写入 JSON `timing_rerun`，日志 `tiny_more_314_timing_rerun.log`；`tiny_more_314_trainbench.py` → JSON `train_bench_rerun`，日志 `tiny_more_314_trainbench.log`；`tiny_more_314_smoke.json`、`tiny_more_314_cpupilot.json`（实为 GPU 小跑，仅 sanity）；`tiny_more_314_smoke_timing.json`（CPU 验证脚本用，仅测试）
- 可选：`tiny_more_mul.py` → **未跑（无 `tiny_more_mul.json` 结果）**；`tiny_more_mul_smoke.json`（测试）
- 校验：`tiny_more_verify.py`（只读汇总/断言）

---

## 7. 可直接整合的要点（给总报告 / lead）

1. **3-12（长链 T=8，tracking 7 步，3 seeds）**：final-only 14.04%≈chance（state 14.35%，train-in 14.77%）→ **长链下 final-only 仍完全失败**；gold 逐步蒸馏 99.87%（state 99.96%）→ **必须逐步蒸馏、蒸馏后可追平/超过 token**。token 0.9213±0.1360 被 seed2 欠拟合（76.43%，train-in 77.07%，两次重跑一致）拖低；token 收敛的 seed0/1 上 token vs distill = 100/100、99.97/99.70（≤0.3pp 持平）；seed2 上 distill 99.90% 而 token 76.43% → **固定 2500 步下 latent+蒸馏更稳（不是算力效率，墙钟 ~8×）**。train-in≈test（≤0.72pp）→ 非记忆。FLOPs：tiny old/token 1.032×；Qwen 规模解析 Lp=25 省 59.6%。边界：未做 2×2、T=10+ 外推、token 加步救 seed2、mul 记忆基线。
2. **3-13（噪声/自生成链，T=5，3 seeds × 7 条件）**：**随机标签噪声被去噪**——中间步 10%/25% 错标 → 答案 100%/100%（state 100%/99.20%）；**全部 5 步含最终答案各 25% 随机错标 → 答案 98.52±2.53%、state 99.26%，仅 NLL 0.318（vs 0.001）**。**自生成链学生≈教师**——弱 600 步教师（答案 24.5%）→ 学生 24.4%；800 步教师（36.3%，seed2 达 55.8%）→ 学生 36.8%；强教师（99.97%）→ 学生 99.97%；9 对 corr 0.9997、slope 1.0009、平均|差|0.71pp（state corr 0.9988、slope 1.0129、平均|差|0.50pp）。→ **来源质量敏感 ≈1:1；敏感源是“系统性一致的错误链”，不是随机错标**；teacher 链/答案正确率是 student 质量的上限预测器；随机错标只抬 NLL、极端 seed 掉几个点（seed2 95.6%）。post-hoc：`selfgen_mid` 与 `noise25_chain` 非预注册。
3. **3-14（v1 直读版，T=5，3 seeds）**：direct 0.99989 vs old 0.99956 vs token 0.99967（state 全 100%，NLL direct 0.00064 < old 0.00096）→ **质量保持/略好**。解析 KV-cache：direct ≡ token（任意规模**省 0%**）；tiny 下 direct 比 old 省 4.9%，**Qwen 规模 old 省 53.8%/35.5%（Lp=16/50），direct 归零**。实测无缓存执行 FLOPs：direct 48.99M vs old 60.49M（0.810×，理论 0.8108）。**安静短槽**：推理 direct/old = 0.830（B=1）、0.833（B=32）、0.836（B=128）、0.785（全 test3000）→ **快 17.0–21.5%**；训练每步 18.54 vs 21.25 ms → **0.872×（−12.8%，6/6 轮 direct<old）**；共享负载时 0.905–0.948、绝对值 7–9× 偏高仅对照。→ **“少一个反馈步”是延迟/训练优化，不是算力优势；要省推理 FLOPs 应保留旧版（多一步但只 1 次 lm_head）。**
4. **未做/边界**：mul 记忆基线+直读（脚本仅 smoke，无结果）；长度外推；T=8 救 token seed2 的更多步数；都不得外推到 Qwen/真实 LLM。安静复测已于 12:10–12:12 完成（timing 595→696MiB、trainbench 640→1223MiB，仅我 1 进程）。

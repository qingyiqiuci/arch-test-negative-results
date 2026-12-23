# legacy_loop_audit.md — 原模型“loop / 迭代 2–3 轮最好”回查（GAP_AUDIT `1-01` / T10）

**日期**：2026-12-23（Asia/Shanghai）　**角色**：legacy-runner（只读回查）
**范围**：只读检查 `E:\file\ai` 旧线资产（`agi`、`async_v01`、`_scratch`、`weights`、`survive`、旧文档）；**未改任何旧代码/旧权重/旧日志**，只在 `E:\file\ai\survive\arch_test\` 新增 `legacy_*` 文件。**未改总报告**。
**产物**：`legacy_loop_audit.py`、`legacy_loop_audit.json`、`legacy_loop_audit.log`、本文件。
**GPU**：未使用（只用 CPU；`torch` 仅用于加载 1 个 574 KB 的 `w_osc` 小 checkpoint 查看 key）。运行前后 `nvidia-smi` 显示别人占 6.5–11.7 GB / 16.3 GB、util 82–95%，本脚本未申请 GPU。

> **2026-12-23 09:38 更新 — R25 replica 结果指针（本审计的“原权重缺失/原模型未复核”边界不变）**：原 L 系列权重仍不可得；作为条件性补测，已按原 L0 配置用**低显存等效梯度累积**（`--bs 16 --grad-accum 2`，有效 bs32；R1 final 1.55656 vs 原 1.55652，Δ+0.00004）训练 **replica seed0**，完成 **R=1,2,3,4,5,6,7,8,10**（3000 步；R9 因窗口未跑）。结果：final val R1 1.55656 / R2 1.52744 / R3 1.51629 / R4 1.51276 / R5 1.51129 / R6 1.51455 / R7 1.51367 / R8 1.51169 / **R10 1.51092** → **R1→R4 改善后 R4–R10 平台（极差 0.0036；名义最优 R10），无 2–3 峰、无 R>3 退化**；逐轮 readout 在每个模型内单调改善至 r=R（R≥4 的 6 个模型无一在 r=2/3 峰；固定 r=2 反而大 R 模型更差）；hidden centered lag1..5 与 delta（增量）lag 均随 lag 单调平滑下降（R10 lag1..5 .991/.972/.947/.916/.879；delta .966/.935/.890/.843/.787），**period-2/3 excess 全负**（R10：p2 −.019/−.031、p3 −.026/−.044；全部 R≥5 均无 positive）；无路由（L0 dense，N/A）。**R6 原 seed0 离群 1.58006 未复现（replica 1.51455，落在原 s1/s2 1.504/1.518 正常范围）** → 进一步支持其为轨迹/种子噪声而非 R=6 内禀退化。全部细节、协议/保真/显存/每 R 表见 **[`legacy_loop_replica.md`](legacy_loop_replica.md)**、`legacy_loop_replica_ga2/legacy_summary_L0.json`、`legacy_loop_replica_prereg.md`。**replica ≠ 原模型；原模型 hidden 周期仍为未复核。**

---

## 0. 结论先行（TL;DR）

1. **仓库内能对应“用户原始‘2–3 轮最好’/‘R>3 退化’”的原模型是 L 系列 Loop Transformer**（`survive/lm_loop.py`，24.61M，d384/6 head，`pre 1 + 共享 block ×R + post 1`，TinyStories LM，R∈{1,2,3,4,6,8}）。其代码头注释明确写：“**L 系列：Loop Transformer 锚点实验（用户 2026-12-10 假设）。假设：Loop Transformer 在循环次数 R>3 时能力下降……**”（`lm_loop.py:1-4`）；`LOOP_RESULTS.md`、`EXPERIMENT_PLAN.md`、`LM_RESULTS.md`、`RESEARCH_SUMMARY.md` 均围绕“验证用户 `R>3 退化` 假设”展开。这是仓库里与用户原始说法最贴近、且带明确“用户假设”署名的唯一原模型线。
2. **原模型权重不可得，T10 的“只读加载 → K=1..10 质量 / hidden lag / 周期相似度 / 路由”无法执行**。`lm_loop.py:448-455` 将权重存为 `survive/ckpt_<tag>.pt`；现存 `lpl_*.json` 57 个（其中 `args.save=1` 的 54 个；`LOOP_RESULTS.md:10` 称“ckpt_*.pt（48 个）”）。**磁盘上 L 系列 checkpoint = 0**：`ckpt_L0* / ckpt_LONG* / ckpt_L1*…` 0 命中；`survive` 旧线（排除 `arch_test`/`scratchpad-cot`/`publish_*`）仅 11 个 `.pt`（属 QM8 等其它线，无 L 系列）；`weights` 65 个 `.pt` 均为 `w_osc_*`；12-10..12-12 训练窗口内 `survive` 下 `.pt` = 0；负结果仓库 `.pt` = 0；手工全盘搜 `E:\file\**\ckpt_L0_R*.pt` = 0。**如实标为“原模型权重不可得/未复核”，不伪造、不用 toy 冒充。**
3. **`w_osc_*` 不是 #1 原模型，也不是 `async_v01` 的模型**。65 个 `w_osc_*.pt`（69.12 MB，2026-10-30..31）是**振荡器延迟回忆**线（`E:\file\ai\longrecall.py` 的 `OscPhase`、`_scratch/_lyapunov.py` 默认 `--ckpt weights/w_osc_t10_L64_G16_s0.pt`；文档 ch72–73）：checkpoint keys = `raw_theta, raw_tau, inp.*, lat.*, cemb.*, head.*`，代表模型 142,320 参数，**无 step/loop embedding、无 K/R 轮数参数、无路由**；它的“周期”是振荡器相位/时间常数，不是“循环迭代轮数”。`async_v01/` 内 `.pt`=0、`w_osc` 引用=0；其 R1–R7 是研究轮次，振荡器是计时/相位锁相（PLV .686），并非 loop-depth 模型。
4. **原始日志回查（部分回答，非权重复核）**：L0 最终 val loss（原 `lpl_*.json`）为 **R1 1.5565 / R2 1.5286 / R3 1.5201 / R4 1.5137±0.0068（3 seeds）/ R6 1.5341±0.0405 / R8 1.5154±0.0061**。**最终均值最佳是 R=4（seed0 也是 R=4）**，不是 2–3。R=2 在全部 6 个原始 eval 检查点从未是 nominal 最佳；R=3（单 seed0）只在 step 999/2499 两个中间检查点以 **0.0014 / 0.0035 nats** 的极小优势成为“3-seed 均值名义最佳”，但这两个点 **R4 的 seed0 单独就比 R3 好**（1.8484<1.8576；1.5376<1.5452）→ 属种子噪声，不是 2–3 峰。`R=6` 在 3000 步的“凹陷”是 **seed0 离群轨迹**（R6 seed0 1.5801 vs s1/s2 1.5040/1.5181；R8 均值 1.5154 正常）；**长训 9000 步后 R6=1.4223 ≈ R4=1.4234**（Δ−0.0012），且 9000 步拉伸 schedule 在第 2999 步并无 R6 凹陷（R4 1.6305 vs R6 1.6298），R6 在 18 个 eval 点中 15 个略好于 R4、最大差 0.0052。**原 L 系列日志不支持“2–3 轮最好”是收敛后的稳定性质**；形状是 R1→R4 单调改善、R≥4 平台化，R>3 的“退化”只在特定预算/种子轨迹/任务难度下出现。
5. **不能声称的部分**：原模型 hidden-state lag / 周期相似度 / 路由（L 系列为 dense，无 MoE 路由；“路由”仅对别的 MoE loop 模型适用）；原模型 K=1..10 单模型曲线；用户原始振荡的根因定位。原 L 系列每个 R 是单独训练的 checkpoint（无 learned step-emb 主模型；仅 L4 的 `x0+idx` 对照有可学习 `idx_emb`），本身也不像“带 K 条件/step emb 的单一模型”。以上均保留 **“原模型未复核（权重不可得）”** 边界。

> 一句话：**找到了“原模型”是哪一条线（L 系列 Loop Transformer），但它的权重不在磁盘；用原训练日志能做的回查显示原 L 系列并没有 2–3 轮峰值，2–3 轮最好更像是训练预算/种子轨迹/任务饱和下的表象；hidden-state 周期性与路由仍无法验证。**

---

## 1. 判据与回答边界（T10 / 1-01）

| T10 要求 | 本次状态 | 证据 |
|---|---|---|
| 定位用户“2–3 轮最好”的原始 loop/oscillator 模型与配置 | **完成（到候选级）**：L 系列 Loop Transformer（`lm_loop.py`） | `lm_loop.py:1-4`；`LOOP_RESULTS.md:1-10`；`EXPERIMENT_PLAN.md:122,233`；`LM_RESULTS.md:177-179` |
| 若原权重+代码+任务可复现：只读加载跑 K=1..10 质量 | **阻塞**：权重 0 个；代码+数据+配置在 | 本文件 §3；`legacy_loop_audit.json → l_series_assets` |
| hidden-state lag / 周期相似度 / 路由 | **阻塞**：无权重无法取 hidden；L 系列无路由（dense） | 同上 |
| 验证“2–3 轮最好”峰值/是否训练分布/收敛/任务周期 | **仅部分（原日志回查）**：原 L0/LONG 日志不支持 2–3 峰；更细归因需权重或重新训练 | 本文件 §4–§6 |
| 原模型若很大，先报告资产清单/可行性 | **已报**：24.61M 不大；原权重缺失；重训可行但属“副本”且需 GPU 训练 | 本文件 §3、§8 |
| 若找不到可复现原模型：明确“原模型不可得”，不用 toy 冒充 | **遵守**：未运行/未训练任何替代 toy；未把 `w_osc` 或 arch_test toy 当原模型 | 全文 |

**可复现性判定**：原 L 系列是“**代码+任务数据+配置+日志/JSON 在；原权重不在**”。因此按任务书属“原模型（权重）不可得 → 保留未复核”，而不是“完全找不到线索”。本报告只把**原训练日志/原 JSON**作为证据，不把后来 arch_test 的 toy（`loop_periodicity.py` / `loop_chase.py`）当原模型。

---

## 2. 候选清单（路径 / 参数 / 任务 / 权重 / 对应文档 / 判定）

| ID | 候选 | 路径/参数/任务 | 权重可得性 | 对应文档 | 判定 |
|---|---|---|---|---|---|
| **C1** | **L 系列 Loop Transformer（原模型）** | `survive/lm_loop.py`、`lm_loop_task.py`；24.61M，d384/6 head，pre1+共享 block×R+post1，R∈{1,2,3,4,6,8}；TinyStories LM + 合成 task（markov/copy/induction/MQAR/pointer） | **0**（期望 `survive/ckpt_<tag>.pt`；57 tags / 54 save=1 / 文档称 48；磁盘 0） | `lm_loop.py:1-4`（用户 2026-12-10 R>3 退化假设）；`LOOP_RESULTS.md`；`EXPERIMENT_PLAN.md`；`LM_RESULTS.md:177-179`；`RESEARCH_SUMMARY.md:19,60` | **最贴近原模型**；权重缺失 → 仅日志回查 |
| C2 | 后续 COT 内部循环（scratchpad-cot 线） | `survive/COT_RESULTS.md`；k-hop pointer chasing，R=1..16，小模型 0.59M 等 | 后续模型，非原始；未作为原模型 | `COT_RESULTS.md:1-6,24-32,123-132,519,745` | 佐证：K=8 硬任务需 R≥K：R2 .631<R4 .772<R8 1.000；明确否证“R>3 必然降” |
| C3 | 振荡器记忆 `w_osc_*` | `weights/w_osc_*.pt`（65 个，69.12 MB）；`OscPhase`（raw_theta/raw_tau 振子 + readout）；142k–4.6M；延迟回忆 L=64/128/256 | 权重在（65 个） | `longrecall.py`（`OscPhase`）；`_scratch/_lyapunov.py:77,467`；文档 ch72–73 | **排除**：无 loop 轮数 K / step emb / 路由；周期=振荡器相位/时间，不是迭代轮数；日期 10-30/31 |
| C4 | `async_v01` | `async_v01/asyncnet`、`report/REPORT.md`、`prereg_r*.md`；事件驱动脉冲/异步；振荡器 PLV .686、slope .98 | **无 `.pt`（0）** | `async_v01/report/REPORT.md`；`handoff/core-net.md`；`_sec86.md` | **排除**：R1–R7 为研究轮次；振荡器是计时/锁相；0 `w_osc` 引用 |
| C5 | `agi` 旧线 | `agi/{rounds,runs,src}`：46 rounds、132 run JSON、53 src；模块化组合/FORGE-DSL/sentinel | 部分实验权重在 `survive/ckpt_*`，非 loop 原模型 | `agi/rounds/round_*.md`；`agi/PROPOSAL.md` | **排除**：round=研究轮次；关键字命中 0 |
| C6 | `_scratch/_v2_iterate` | 随机 16-置换迭代 p^k(x0)，k=1..12 测、k∈{1,2,3} 训；FF/GRU/APPLY/FF+CoT；3 seeds | 无权重文件（仅 JSON） | `_scratch/_v2_iterate.py/.json/.log` | **排除**：非 looped transformer；FF 仅 k=1 行（.940），k≥2 机会；APPLY 全 k=1.000；FF+CoT 随 k 单调降（.940→.647）；无 2–3 峰 |
| C7 | Qwen loop / midloop（后线） | `lm_qwen_loop.py`、`lm_qwen_midloop.py`；Qwen2.5-0.5B+LoRA，MAWPS/GSM/HotpotQA；最后 2 层循环 r 次 / 中段切片 loop k 次 | `ckpt_QW_LOOP_*` 5 目录存在但 **0 `.pt`**；`ckpt_QM*` 有旧 adapter | `reports/loopreal.md`；`reports/midloop*.md`；`COT_RESULTS.md` | **排除为新原模型**：12-16..19 后线；loop 负/弱；`loopreal` r=2 峰值 5.19% 是整体崩塌下的最大值，不是“2–3 轮最好”正证据 |

> “候选清单”中无任何一项同时满足“是用户原始模型 + 有原权重 + 可只读加载”。C1 是唯一带“用户 2026-12-10 假设”且明确针对 R>3 退化的原模型线，故选 C1 深入做日志回查。

---

## 3. 重点候选 C1：L 系列 Loop Transformer

### 3.1 为什么它是“原模型”

- `survive/lm_loop.py:1-4` 原文：  
  > “L 系列：Loop Transformer 锚点实验（用户 2026-12-10 假设）。假设：Loop Transformer 在循环次数 R>3 时能力下降，是因为每轮迭代只接收上一轮 hidden，丢失了‘当前词 / 上一个词’的输入锚点（机制 A）……”  
  “R>3 能力下降”即 **2–3 轮最好、超过 3 轮变差** 的原始说法。
- `EXPERIMENT_PLAN.md:122`：`L0 | 复现“R>3 退化” | TinyStories LM，共享块循环 R=1,2,3,4,6,8…`；`:233` 记录同为“Loop Transformer 的 R>3 退化，可能是每轮迭代丢失…输入锚点”。
- `LM_RESULTS.md:177-179`：“验证用户 2026-12-10 假设‘Loop Transformer R>3 退化 = 每轮丢失当前/上一个词的输入锚点’”；`RESEARCH_SUMMARY.md:19,60` 同述。
- 这份原始材料只把“R>3 退化”写成用户假设，没有给出用户原始权重/原始实验的其它副本；`LOOP_RESULTS.md:14-16,23-26` 的结论是“R>3 必然退化在本设置未复现；3000 步 R=6 凹陷是训练预算/轨迹；9000 步消失；R≥4 饱和；同算力不如普通更深”。

### 3.2 配置与任务（原代码/JSON 字段）

| 项 | 值（来自 `lpl_L0_R4.json` args/cfg、`lm_loop.py`） |
|---|---|
| 结构 | `emb → pre(1 独立 block) → 共享 block ×R → post(1 独立 block) → norm → head`；`eff_depth = 1+R+1`；`n_layer=6` 是 cfg 内占位，实际 3 个独立 block |
| 参数 | 24,609,792（R 无关；R=1 与普通 L3 同构，R=1 时 24.61M） |
| 维度 | d_model 384；n_head 6；d_ff 0（SwiGLU 默认）；seq 512；bs 32；vocab 50257 |
| 训练 | TinyStories GPT-2 BPE；train_head 31.8M tokens、val 2M；3000 步（L0）；lr 3e-3、wd .1、warmup 200、cosine；dropout 0；seed 0（R1/R2/R3 仅 seed0；R4/R6/R8 另有 s1/s2） |
| 长训 | `LONG_R1/R4/R6`：9000 步、其余同（cosine 拉伸到 9000；`save=0`） |
| 注入对照 | `none`（主）、`x0`、`prev`、`kv0`、`x0+prev`、`x0+idx`、`depth`；主 L0 全为 `none` |
| step-emb / 路由 | **无 learned step embedding**（仅 L4 `x0+idx` 有 `idx_emb` shape (R,d)）；**dense FFN，无 MoE/router** → “路由”不适用 |
| 任务数据 | `survive/data/tinystories_train_head.txt`（125.6 MB）、`ts_train.npy`（63.6 MB）、`ts_val.npy`（4.0 MB）均在 |

### 3.3 权重缺失证据（为什么不能加载）

| 检查 | 结果 |
|---|---|
| 代码保存路径 | `lm_loop.py:448-455`：`ck = os.path.join(WD, "ckpt_%s.pt" % args.tag)`；`WD = os.path.dirname(os.path.abspath(__file__))` = `E:\file\ai\survive`；`torch.save({"cfg","state","loop","tag","val_loss"}, ck)` |
| 结果 JSON | `lpl_*.json` 共 **57**；`args.save==1` 的 **54**；`LOOP_RESULTS.md:10` 记 **48 个 ckpt** |
| 逐 tag 检查 `survive/ckpt_<tag>.pt` | **0 / 57 存在**（0 / 54 save=1 存在） |
| `survive` 递归搜 `ckpt_(L0|L1|L2|L3|L4|L5|LONG|REF|CINT|DISC|D1)*.pt` | **0** |
| `survive` 旧线全部 `.pt`（排除 `arch_test`/`scratchpad-cot`/`publish_*`） | 11 个（QM8 等其它线；无 L 系列） |
| `survive` 下 `.pt` mtime 落在 2026-12-10..12-12 | **0** |
| `weights/` 全部 `.pt` | 65（均为 `w_osc_*`；无 L 系列） |
| `E:\file\arch-test-negative-results` 递归 `.pt` | **0** |
| 手工全盘 `E:\file\**\ckpt_L0_R*.pt` | **0** |
| `lpl_LONG_*`（save=0）的 checkpoint | 按代码不保存；无 |

→ **结论：原模型权重确实不在工作区**（大概率在 12-11 之后清理/未同步；`LOOP_RESULTS` 所写 48 个 ckpt 已不存在；负结果仓库也不含权重）。因此 **无法加载权重做 hidden-state / 周期相似度 / 路由评估**，也无法对原 checkpoint 做 K=1..10 外推推理。

### 3.4 重训可行性（仅评估，未执行）

- 代码、数据、配置齐：`lm_loop.py`、`lm_loop_task.py`、`lm_data.py`、`lm_model.py`、`lm_train.py`、`data/ts_train.npy`、`ts_val.npy`。
- 原 L0 每 R 的 wall_s（3000 步）：R1 234.9 / R2 251.1 / R3 267.5 / R4 283.9 / R6 317.0 / R8 349.6 s（均值 284 s）；9000 步 LONG_R1/R4/R6 = 705.6/853.8/953.0 s。
- 若要重训副本：R=1..10 × 3 seeds × 3000 步 ≈ 1.5–3 h GPU（仅训练，不含 eval/探针）；9000 步每 run 约 14–16 min。**这是完整训练，不是轻量推理**，且产出的是**新副本**，不是原权重；hidden lag 也只能对副本测。本轮按指令未做（GPU 被其它任务占用 6.5–11.7GB/95%，且任务书只允许轻量推理）。

---

## 4. 原日志回查：L0（R=1,2,3,4,6,8；3000 步）

数据源：`survive/lpl_L0_*.json`（最终 post-training eval）与 `survive/logs/lm_loop_L0_R*.jsonl`（每 500 步的 val：step 499,999,…,2999；每 50 步 train loss）。**R1/R2/R3 只有 seed0**；R4/R6/R8 有 seed0/1/2。以下全部为原日志数字，未重算/未新训。

### 4.1 最终 val loss（`lpl_*.json`；越低越好）

| R | n seeds | 各 seed val loss | mean | sd | Δ vs R4 mean |
|---|---|---|---|---|---|
| 1 | 1 | 1.55652 | 1.55652 | — | **+0.04285** |
| 2 | 1 | 1.52864 | 1.52864 | — | **+0.01497** |
| 3 | 1 | 1.52014 | 1.52014 | — | **+0.00647** |
| **4** | 3 | 1.51207 / 1.50779 / 1.52116 | **1.51368** | 0.00683 | 0 |
| 6 | 3 | 1.58006 / 1.50398 / 1.51812 | 1.53405 | 0.04047 | +0.02038 |
| 8 | 3 | 1.51569 / 1.50914 / 1.52132 | 1.51539 | 0.00610 | +0.00171 |

- **最终均值最佳 R=4**；**seed0 最佳也是 R=4**（R4_s0 1.51207 vs R3 1.52014、R2 1.52864、R1 1.55652、R6_s0 1.58006、R8_s0 1.51569）。
- R4/R6/R8 的种子分布：R4 范围 [1.50779, 1.52116]；**R3（1.52014）落在 R4 种子范围内**；R2（1.52864）高出 R4 范围上界 0.0075；R6 的 s1/s2（1.50398/1.51812）也在 R4 范围内，只有 R6 seed0=1.58006 离群（较 R6 另两 seed 均值高 +0.06901，较 R4 均值高 +0.06638）。R8 三 seed 均正常。
- R6 去掉 seed0 后的均值 = **1.51105**，反而略低于 R4 均值 1.51368（−0.00263）→ “R6 变差”完全由 seed0 一条轨迹拉动。
- 所以：**R2/R3 并不比 R4 好**；R6 的均值劣势是 seed0 离群；R8 正常。没有 2–3 轮峰。

### 4.2 原始每 500 步 val（`logs/lm_loop_L0_R*.jsonl`；mean across available seeds）

R1/R2/R3 为单 seed0；R4/R6/R8 为 3-seed 均值。

| eval step | R1 | R2 | R3 | R4 | R6 | R8 | 均值最佳 R | seed0 最佳 R |
|---|---|---|---|---|---|---|---|---|
| 499 | 2.16244 | 2.12414 | 2.09790 | 2.10423 | **2.09220** | 2.09304 | 6（仅胜 R8 0.00084） | 8 |
| 999 | 1.90922 | 1.86897 | **1.85764** | 1.85916 | 1.89648 | 1.85906 | 3（胜 R8 0.00142；R4 seed0 1.84837 更好） | 4 |
| 1499 | 1.76336 | 1.72674 | 1.71846 | **1.71801** | 1.74103 | 1.71884 | 4 | 4 |
| 1999 | 1.66882 | 1.64034 | 1.62961 | **1.62197** | 1.65095 | 1.62363 | 4 | 4 |
| 2499 | 1.58191 | 1.55449 | **1.54522** | 1.54874 | 1.57159 | 1.54975 | 3（胜 R4 0.00352；R4 seed0 1.53756 更好） | 4 |
| 2999 | 1.56427 | 1.53715 | 1.52723 | **1.51484** | 1.53655 | 1.51614 | 4 | 4 |

- **R=2 从未是 nominal 最佳**（mean 或 seed0 都没有）。
- **R=3 仅在 step 999 / 2499 以 3-seed 均值名义最佳**，优势分别只有 **0.00142 / 0.00352 nats**；而这两个点 **R4 的 seed0（1.84837 / 1.53756）单独就优于 R3 seed0（1.85764 / 1.54522）**。R4 的 3-seed 均值被 s1/s2 两个同档种子略微拉高（R4 s0/s1/s2 在 999 步：1.8484/1.8512/1.8779；在 2499 步：1.5376/1.5563/1.5523）。这是**单 seed 的 R3 与 3-seed 均值错位比较**造成的名义翻转，不是 R3 的真实峰。
- seed0 单独比较：step 499 最佳 R8（2.09172，R6 2.09305 次之）；999–2999 全部最佳 **R4**。整体形状：**R1→R4 单调改善，R≥4 平台**；step 499 时 R6/R8 与 R3/R4 的差都在 .01 nats 内（早期训练尚未拉开），之后 R4 稳定领先；R6 seed0 从 999 步开始掉队（1.96745），R4/R8 正常。

### 4.3 注入对照（最终 val loss 均值；`lpl_L1..L4_*`）

| inject | R1 | R2 | R3 | R4 | R6 | R8 | best R |
|---|---|---|---|---|---|---|---|
| `x0`（输入锚点重注入） | 1.55040 | 1.52908 | 1.52303 | 1.51183 (n2) | 1.51135 (n3) | **1.50893** (n2) | 8 |
| `prev`（上一词重注入） | 1.55461 | — | 1.51535 | 1.51816 | **1.51315** | 1.99071（发散） | 6 |
| `kv0`（冻结第 0 轮 KV） | 1.55568 | 1.53765 | 1.52631 | 1.52886 | 1.52369 | **1.52220** | 8 |
| `x0+idx`（learned idx emb） | — | — | 1.52010 | — | **1.51110** | — | 6（仅测3/6） |
| `x0+prev` | — | — | 1.52237 | — | **1.51992** | — | 6（仅测3/6） |

→ 各注入方式下都**没有 2–3 轮峰**；x0/kv0 最好在 R8，prev/x0+idx/x0+prev 最好在 R6；x0 从 R1→R8 单调改善；kv0 的 R1→R8 也基本单调改善（R4 小回撤）。与 `LOOP_RESULTS.md:80-162` 的“注入无系统收益/大 R 可发散”一致。`depth` 注入在 R6/R8 发散（`lpl_D1_*`：R6 2.1679、R8 1.8931；修复版 D1b R6 1.5092/R8 1.5498），不改变“2–3 无峰”的结论；不展开。

---

## 5. 原日志回查：9000 步长训（`LONG`）——R>3 退化是否随预算消失

`LONG_R1/R4/R6`：9000 步、cosine 拉伸到 9000（`lpl_LONG_*.json`、`logs/lm_loop_LONG_R*.jsonl`）。注意：**9000 步 run 的 step 2999 val 与 3000 步短训 run 不可直接比**（后者 cosine 已退到 3e-4，前者仍在较高 lr）；应比较同一 schedule 下 R4 vs R6，及最终 9000 步。

| 最终（`lpl_LONG_*.json`） | R1 | R4 | R6 |
|---|---|---|---|
| val loss | 1.46381 | 1.42343 | **1.42225** |
| best val loss（训练中） | 1.44605 | 1.40415 | 1.40229 |
| wall_s（9000 步） | 705.6 | 853.8 | 953.0 |

- 最终：**R6 − R4 = −0.00118**（R6 略好，实质持平）；R4 − R1 = −0.04038；R6 − R1 = −0.04156。→ **R≥4 平台，无 R6 退化**；R1 明显差。
- 9000-step schedule 第 2999 步：R4 1.63050 vs R6 1.62978（**R6 − R4 = −0.00072**；**无短训 run 的 R6 凹陷**）。
- 全程 18 个 eval 点（499..8999）：R6 比 R4 好的点 **15/18**；R6−R4 ∈ [−0.00524, +0.00203]，max|Δ| = 0.00524。→ 长训下 R4/R6 几乎重合，R6 甚至略占优。
- 短训 3000 步的 R6 离群（seed0）对比：短训 final R6 1.58006；长训 R6 final 1.42225（−0.1578）；短训 R6 seed0 在 step 2999 为 1.58695，而长训 R6 同 step 1.62978（因 lr schedule 不同，不能横比绝对值）；长训同 schedule 下 R6 在 2999 步略好于 R4，说明 **3000 步的 R6 凹陷不是“R=6 本身”的必然退化，而是短训 cosine + seed0 轨迹**。
- 普通深度参照（原 `lm_REF_L*.json` 3000 步；`lm_LONG_P*.json` 9000 步；PLAIN）：

| plain（9000 步） | P3 (24.61M) | P6 (29.92M) | P8 (33.46M) |
|---|---|---|---|
| val loss | 1.45765 | **1.40040** | **1.37889** |

  - 同有效深度 6：loop R4（24.61M）1.42343 vs plain P6（29.92M）1.40040 → loop **+0.02303** 更差；
  - 同有效深度 8：loop R6（24.61M）1.42225 vs plain P8（33.46M）1.37889 → loop **+0.04336** 更差；
  - 同参数量 24.61M：loop R4 1.42343 vs plain P3 1.45765 → loop **−0.03422** 更好（但 plain P3 只有 3 层；loop R4 有效深度 6）。
  → 与 `LOOP_RESULTS.md:23-29,201-217` 一致：loop 只买到“省参数的深度”，R≥4 后饱和；同算力不如普通更深。对“2–3 轮最好”的含义：原模型并不是在 R=2/3 达峰后下降，而是 R1→R4 改善、之后饱和；R6/R8 不退化（除短训 seed0 离群）。

---

## 6. 合成任务与后续证据：任务难度/串行深度决定 R，不是 2–3 固有峰

### 6.1 L 系列合成任务（`ltp_*.json`，inject=none，单 seed；acc）

| task | R1 | R2 | R3 | R4 | R6 | R8 | 说明 |
|---|---|---|---|---|---|---|---|
| markov1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 天花板 |
| markov2 | .99605 | — | .99606 | — | .99605 | — | 天花板 |
| copy | 1.000 | — | 1.000 | — | 1.000 | — | 天花板 |
| copy_long | 1.000 | — | — | 1.000 | 1.000 | — | 天花板 |
| induction | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 天花板 |
| mqar8（chance .125） | .16211 | .16113 | .17236 | .15771 | .16064 | .16943 | **未学会**（≈chance；R3 的 .172 高 0.01 无意义） |
| mqar16（chance .0625） | .11719 | — | — | .12012 | — | .10352 | **未学会**（近 chance） |
| pointer16（后续 PT2） | .83984 | .77734 | — | .42383 | **.90625** | .18164 | 不稳；最好 R6，非 2–3 |
| pointer（后续 PT） | .20312 | .09180 | — | .06445 | .07227 | .06055 | 未学会/不稳 |

→ 简单任务全在 1.000 天花板（R 无区分度，不能证明“2–3 好”）；MQAR 没学会（不能当 R 的证据）；pointer16 最好 R6、R8 崩塌 → 不是干净的 2–3 轮峰，而是大 R 的训练稳定性问题。原 `LOOP_RESULTS.md:164-178` 与 `COT_RESULTS.md:123-177` 同样指出“记忆型/近距离依赖任务与 R 无关；要有 R 效果必须跳数 > 可用深度”。

### 6.2 后续 COT 线（不是原模型，只作旁证；`COT_RESULTS.md`）

- `COT_RESULTS.md:1-6` 记录用户问题：“把理解层/输出层掐头去尾、让中间层像 CoT 一样循环，能力反而下降/饱和”。
- k=4 / 16 节点；内部循环只监督最终答案：R=1 .418、R=2 .388、R=4 .424（发散）、R=6 .731、R=8 .182（发散）→ 不是 2–3 好。
- 更硬的 K=8（跳数 > 深度）`COT_RESULTS.md:123-132`：**R=2 0.631 → R=4 0.772 → R=8 1.000**；后续 K=8/R8 到 1.000；`COT_RESULTS.md:519,745` 明确：“‘Loop R>3 能力下降’：限制不是循环次数本身，而是训练预算 + 过程监督；K=8 的 8 轮 80k 到 1.000”。→ **任务需要的串行步数 K 决定所需 R（R≥K）；不是 R=2–3 固有最好**。
- `midloop*.md` 后线（Qwen 真实 LLM）：中段 loop k=2.. 相对 straight 无可靠增益，最好 loop 均值 62.8% 仍低于 full 82.1%（`midloop.md` 摘要）；`loopreal.md` r=2 最高 5.19% 也是整体崩塌下的残值。它们属于 12-16..19 后线，不是原始“2–3 轮最好”的来源。

### 6.3 原 hidden probe（保留的原始 hidden-state 证据，但不是 lag/周期）

`survive/probe_loop_holdout.json` 是原 L 系列在 held-out 位置（7:3 切分；线性探针）对 **final hidden（post 之后、norm_f 之前；`probe_loop.py` 用 norm_f 输入的 hook 抓取）** 做的探针（汇总见 `LOOP_RESULTS.md:180-199`），不依赖重新加载权重即可引用。**已补全全部 8 个 ckpt（含 R6 s1/s2、L1 s1/s2）**：

| ckpt | R / inject | val | x_t top1 | x_{t-1} top1 | k=0 → k=1 加回 k·x0 的 loss | cos(h,x0) | rel_drift |
|---|---|---|---|---|---|---|---|
| L0_R4 | 4 / none | 1.5121 | **.8696** | **.6442** | 1.50875 → 1.50900 | .0539 | 215.1 |
| L0_R6 (seed0 离群) | 6 / none | 1.5801 | .8534 | .6342 | 1.56954 → 1.56959 | .0377 | **409.4** |
| L0_R6_s1 | 6 / none | 1.5040 | .8446 | .6287 | 1.54905 → 1.54906 | .0459 | 279.2 |
| L0_R6_s2 | 6 / none | 1.5181 | .8555 | .6346 | 1.44961 → 1.44969 | .0491 | 273.5 |
| L0_R8 | 8 / none | 1.5157 | **.8503** | **.6208** | 1.53661 → 1.53662 | .0454 | 339.9 |
| L1_R6 (x0) | 6 / x0 | 1.5127 | .8398 | .6056 | 1.47280 → 1.47303 | .0708 | 278.0 |
| L1_R6_s1 | 6 / x0 | 1.5029 | .8579 | .6247 | 1.54373 → 1.54348 | .0726 | 267.9 |
| L1_R6_s2 | 6 / x0 | 1.5185 | .8431 | .6139 | 1.51851 → 1.51864 | .0721 | 256.0 |

- **旧 `probe_loop.json` 不可用**：其为 in-sample 探针（x_t top1 ≈1.000、x_{t-1}≈.9986，训练=测试），`LOOP_RESULTS.md:182-184` 已作废；有效的是 `probe_loop_holdout.json`（全表用 holdout）。
- R=4→8：x_t 可线性解码性 .8696→.8503（−1.93pp）、x_{t-1} .6442→.6208（−2.34pp）→ **只是轻微稀释，不是“锚点丢失”**；L1 x0 重注入也未提高可解码性（3-seed mean x_t .8470/x_prev .6147，低于 L0_R6 的 .8512/.6325；.8398/.6056 为 L1_R6 seed0）。
- **R6 seed0 的 LM 离群（val 1.5801）不能由“hidden 锚点信息更少”解释**：其 seed0 x_t .8534 / x_{t-1} .6342，高于 R6_s1（.8446/.6287），与 R6_s2（.8555/.6346）同档；R6 三 seed 均值 x_t .8512 / x_{t-1} .6325，与 R8（.8503/.6208）几乎相同，只有 R4 略高（.8696/.6442）。R6 seed0 只是 drift 最大（rel_drift 409.4、cos .0377 最低）——但 R8 drift 339.9 而 val 1.5157 正常，drift 大小不单独决定 loss；更支持 seed0 优化轨迹问题，而非“每轮丢输入锚点”。
- 零样本把 k·x0 加回输出（k=0→1）loss 变化全部 ≤0.00025（≈0）；cos(h,x0) 仅 .037–.073、rel_drift 215–409 → 方向近正交、尺度漂移大，但 token 身份仍可线性解码；支持 `LOOP_RESULTS.md:196-199`“漂移在尺度/方向，不在信息量”。
- **已有 probe 的边界**：每个 ckpt 只有 **一个 final hidden 向量/token**；`probe_loop.py` 只 hook `norm_f` 输入一次，`probe_loop_holdout.json` 每 ckpt 一行。**没有任何原每轮 hidden 轨迹/ lag / period 数据**；现有 probe 不能替代 lag1..5 或 period-2/3 检验（这正是 replica 要补的），也不能把“最终 hidden 可解码”当作“每轮 hidden 不振荡”。

### 6.4 综合归因（仅在原 L 系列 LM 范围内）

- **质量 vs R**：R1→R4 改善（学习/有效深度仍有用），R≥4 饱和；R6 在 3000 步的均值回撤是 **seed0 离群轨迹**（去掉 seed0 后 R6 1.5111≈R4 1.5137）；R8 正常；9000 步 R6≈R4。→ 原日志中找不到“R=2–3 为收敛峰值、R>3 系统性退化”的证据。
- **机制**：原 hidden probe 显示 R4→R8 仅轻微稀释当前/上一词信息、x0 零样本加回无益；`R>3 退化 = 缺输入锚点` 的机制在本设置不被支持（与 `LOOP_RESULTS.md:221-230` 一致）。
- **任务**：简单合成任务天花板/无关；MQAR 未学会；pointer16 不稳（最好 R6，R8 崩）；后续 K=8 硬任务单调需要 R≥K（.631/.772/1.000）。→ R 的最优值取决于**任务需要的串行步数 K 与训练预算**，不是固有 2–3。
- **仍不能回答**：用户原始若指另一个未入库模型，其权重/配置缺失；原 L 系列 hidden 的每轮轨迹、lag/周期相似度、路由（dense 无路由）未测。

---

## 7. 对“是否训练分布/收敛/任务周期”的判断（严格限定在原 L 系列日志）

| 假设 | 原日志能支持什么 | 不能支持什么 |
|---|---|---|
| “2–3 轮最好”是原模型收敛后的稳定性质 | **不支持**：L0 最终最佳 R4（mean 1.5137）；R3 1.5201、R2 1.5286 更差；R1→R4 改善、R≥4 平台；R3 仅在 2/6 中间 eval 以 ≤0.0035 nats 名义最佳（且 R4 seed0 更好） | 不能证明用户原始模型（若另有私有实验）不存在 2–3 峰；不能测 hidden-state 周期性 |
| R>3 退化是“循环次数本身”导致（任务周期/内禀周期） | **不支持**：R8 3000 步 1.5154 正常（在 R4 种子范围内）；R6 长训 1.4223≈R4 1.4234；同 schedule 第 2999 步无 R6 凹陷；后续 K=8 硬任务 R8 1.000 | 不能断言其它模型/其它任务不会出现 R>3 退化；不能检验 hidden 是否振荡 |
| R>3 表象来自训练预算/种子轨迹/任务饱和 | **支持（与原日志一致）**：3000 步 R6 凹陷由 seed0 一条轨迹拉高（1.5801 vs 1.5040/1.5181），去掉 seed0 R6 均值 1.5111≈R4 1.5137；9000 步凹陷消失；R8 正常；LM 在 24.6M 下 R≥4 饱和；简单合成任务天花板；硬 K=8 任务需 R≥K | 不能排除用户原始观察来自其特定训练分布/模型设置；不能定位其“周期性”到具体机制 |
| “周期性/振荡” | **未测**：无权重，无法取每轮 hidden / 检查 lag 相似度、周期 2/3 能量、路由 | 不作“无周期性”结论；只报“原权重缺失，未复核” |

**结论边界**：原 L 系列日志给出的是**质量 vs R 的曲线**，不是 hidden-state 轨迹；它能否定“在原 L 系列 3000/9000 步 LM 设置下，R=2–3 是稳定峰值/ R>3 必然退化”，但**不能替代**原模型 hidden-state 周期性/路由诊断。与 `LOOP_RESULTS.md:221-230`、`COT_RESULTS.md:519,745` 的原始结论一致：原“R>3 退化”更符合预算/轨迹/任务依赖，而非内禀周期；本次日志复核把“2–3 轮最好”也同样落到“不成立/至少不稳健”。

---

## 8. 各排除候选的核验证据

### 8.1 `w_osc_*`（不是原模型，也不是 async_v01）

- 文件：`E:\file\ai\weights\w_osc_*.pt`，共 **65 个**，合计 **69.12 MB**，mtime **2026-10-30..2026-10-31**；例：`w_osc_t10_L64_G16_s0.pt`（574 KB）、`w_osc_comp_L64_s0.pt`、`w_osc_t13_L64_G16_s0.pt` 等。
- 来源：`E:\file\ai\longrecall.py` 定义 `class OscPhase`（:68）及其 `step`（:215）/`readout`（:227）；`_scratch/_lyapunov.py` `make_osc`/`load(model_name="osc_t10", L=64, G=16, C=8, ckpt=...)`（:77），默认 `--ckpt weights/w_osc_t10_L64_G16_s0.pt`（:467）。属文档 ch72–73“相位寻址振荡器延迟回忆”，任务为延迟回忆（L=64/128/256、OOD delay/gap）。
- 代表 checkpoint `w_osc_t10_L64_G16_s0.pt`（CPU 只读加载，weights_only）：keys = `raw_theta, raw_tau, inp.weight, inp.bias, lat.weight, lat.bias, cemb.0/2.*, head.weight, head.bias`；`raw_theta/raw_tau` 形状 (1,8,16,16)，n_params 142,320；**无 step/loop/round embedding、无 layer/block 堆叠 key、无 router**。
- 它没有“循环 K 轮”的推理超参（`OscPhase` 是对输入序列逐步 `step` 的振荡器状态空间/记忆读出；“周期”是振荡器相位/τ）。所以 **不是“loop 迭代 2–3 轮最好”的原模型**；`w_osc_*` 的 OOD 扫描是延迟/记忆时域（如 `longrecall_TAU.json` 的 `osc_t1` in 1.0 / ood .7047），不是 R 轮数。
- `async_v01`：全目录 `.pt`=0、`w_osc` 引用=0；其 `asyncnet/oscillators.py` 是异步网络的相位计时（`EV_OSC`，`phase_at`），`_sec86.md`/`handoff/core-net.md` 记 PLV .686、slope .98；“R1–R7”是预注册研究轮次（`prereg_r3.md..prereg_r7.md`）。**因此“w_osc 是 async_v01 的模型”不成立**；二者不是同一条线，且都不是 loop-depth 原模型。

### 8.2 `agi`（旧 R1–R46 modular 线）

- `agi/rounds/` 46 个 md、`agi/runs/` 132 个 json、`agi/src/` 53 py；主题为 modular composition / FORGE-DSL / sentinel / consolidation（`agi/PROPOSAL.md`、`round_*.md`）。
- 对 46 个 round 文件做关键字（`振荡|周期|oscillat|R>3|2–3轮|两三轮|轮最好|迭代次数|loop...轮/次数`）→ **0 命中**。round=研究轮次，不是模型推理迭代。排除。

### 8.3 `_scratch/_v2_iterate`（11-10 旧迭代实验）

- `_scratch/_v2_iterate.py/.json/.log`：随机 16 元置换 p（每样本），给 x0 与迭代次数 k，输出 p^k(x0)；**训练 k∈{1,2,3}，测 k=1..12**；3 seeds；FF（无环无算子）/ FF+CoT（外部迭代）/ GRU / APPLY（矩阵乘算子给定）/ ORACLE。
- 结果（3-seed 均值）：FF 仅 k=1 .9397，k≥2 ≈chance .12–.20；GRU k=1 .2975，其余 ≈chance；**APPLY 全部 k=1.000**；FF+CoT 随 k 单调降（k1 .9397→k2 .8782→k3 .8438→k4 .8012→k6 .7332→k12 .6470）。
- → 不是 looped transformer；不显示 2–3 轮最好（FF 无算子 k≥2 直接失败；APPLY 全 k 满；FF+CoT 单调降）。`_v2_iterate.log`/json 原文；排除。

### 8.4 Qwen `loopreal` / `midloop`（12-16..19 后线）

- `QW_LOOP_MAWPS_ncl2r*.json`（r=2,3,4,6,12；`ncl=2`；Qwen2.5-0.5B-Instruct + LoRA r=32，MAWPS n=520，500 步，seed0）：正确数/520：r2 27（5.19%）、r3 8（1.54%）、r4 7（1.35%）、r6 7（1.35%）、r12 5（0.96%）；报告 `reports/loopreal.md` 另给 r=1（mixed2）1.15%；plain 65.77%、full 84.04%。r=2 是该崩塌扫描的最大值，但全臂 <6%，不能当“2–3 轮最好”的正证据。
- `ckpt_QW_LOOP_*` 5 个目录存在但 **0 个 `.pt`**（JSON 中的 `adapter_path` 所指 `adapter.pt` 已不在）；`ckpt_QM*` 等 midloop 线另有旧 adapter/报告 41 个 `QM_*.json`。
- `midloop*.md`：中段 loop 相对同 C straight 无可靠增益；“最好 loop 均值 62.8% vs full 82.1%”等。属后线研究，非用户原始观察的原模型。排除为原模型；仅作“真实 LLM loop 也未见 2–3 峰”的背景，不混入原模型结论。

---

## 9. 已查路径与关键词（可复核）

**路径**：`E:\file\ai` 顶层 699 文件（含 `对话.txt`、`交接文档.md`、`神经网络架构实验技术文档.md`、`backup\doc-*.md`）；`E:\file\ai\agi\{rounds,runs,src}`；`E:\file\ai\async_v01\{asyncnet,configs,report,handoff,runs,analysis_out,tests}`；`E:\file\ai\_scratch`；`E:\file\ai\weights`；`E:\file\ai\survive`（顶层代码/文档、`logs`、`reports`、`lpl_*.json`、`ltp_*.json`、所有 `ckpt_*` 目录、`models`、`data`）；`E:\file\ai\survive\arch_test`（现轮报告/脚本）；`E:\file\arch-test-negative-results`；`E:\file\_archives`；另查 `E:\file\{docs,logs,audit,misc}` 无相关旧记录。

**关键词**：`loop`、`Loop Transformer`、`R>3`、`R≥4`、`2–3 轮 / 2-3 轮 / 2~3 轮 / 两三轮`、`轮最好 / 轮最佳 / 最优轮数`、`振荡 / 周期 / 周期性 / oscillat / phase-lock`、`stepemb / step embedding / k_emb / idx_emb`、`w_osc / osc_t*`、`round / 轮次`、`迭代次数 / iterate`、`route / MoE 路由`、`ckpt_L*`、`ckpt_*.pt`。

**关键搜索结果**：
- 旧文档中**没有**“2–3 轮最好”的原话；该短语只出现在当前 `arch_test` 的 `FINAL_VERDICT.md:17,57,86`、`GAP_AUDIT.md:22,92,251`、`NEGATIVE_RESULT_RECORD.md:74`、`ROUND25_PLAN.md:55` 与其负结果仓库副本。旧线中与之等价的直接记录是 `lm_loop.py:1-4` 的“用户 2026-12-10 假设：R>3 能力下降”及 `LOOP_RESULTS.md`/`EXPERIMENT_PLAN.md`/`LM_RESULTS.md` 的复述。
- `agi/rounds` 相关关键词命中 **0**；`async_v01` 中 `w_osc` 引用 **0**、`.pt` **0**；`w_osc` 仅出现在 `_scratch/_lyapunov.py`、`longrecall.py` 等振荡器回忆代码/旧备份文档。
- L 系列 `ckpt_*.pt`：**0**（算法/清单见 §3.3）。

---

## 10. 复现与产物

```powershell
# 只需 CPU（torch 仅用于读 w_osc 一个 574KB checkpoint 的 key；不占 GPU）
D:\python1123\python.exe E:\file\ai\survive\arch_test\legacy_loop_audit.py
```

- 脚本：`E:\file\ai\survive\arch_test\legacy_loop_audit.py`（**只读**旧文件；仅写 `legacy_loop_audit.json/.log`；本 md 手写汇总）。
- 结果明细：`legacy_loop_audit.json`（57+ lpl 元数据、L0/LONG 每 eval 点原始表、注入对照、合成任务、排除项证据、provenance SHA256、GPU 状态快照）。
- 运行日志：`legacy_loop_audit.log`。
- 运行前 GPU 状态（仅记录，不用 GPU；本次 06:41:56 运行前）：`NVIDIA GeForce RTX 5080, 6496 / 16303 MiB, util 82%`；此前多次 nvidia-smi 显示 6.5–11.7 GB / 82–95%（其它任务占用），本脚本全程 CPU，未改变 GPU 占用。
- 关键原文件 SHA256 前缀（完整值见 JSON provenance）：`lm_loop.py` `94a4affa52c791a2…`；`LOOP_RESULTS.md` `4f68ff0e12580fd7…`；`lpl_L0_R4.json` `f679a071f83bec99…`；`lpl_L0_R6.json` `c37943c4fb6f6fd1…`；`lpl_LONG_R4.json` `0b41ad822f3bc34c…`；`logs/lm_loop_L0_R4.jsonl` `4916ab2685b054aa…`；`logs/lm_loop_L0_R6.jsonl` `656562a3993d7b95…`；`logs/lm_loop_LONG_R4.jsonl` `4cc2e001303a0678…`；`weights/w_osc_t10_L64_G16_s0.pt` `adfa12644ae53dba…`。

---

## 11. 后续若要真正闭合 T10（需要用户/lead 决定）

1. **找回原权重**：`survive/ckpt_<tag>.pt` 的 48–54 个文件（12-11 训练；可能在其它机器/备份/回收站/未同步盘）。只要拿到 `ckpt_L0_R1..R8*.pt`、`LONG_R*.pt`，即可只读加载做：各 R 的 hidden-state 每轮轨迹、lag 相似度、周期 2/3 能量、K=1..10 外推质量（若按 R 条件重跑；L 系列无 step emb，需明确是跨 R checkpoint 比较）；但 L 系列是 dense，**路由仍不适用**（只有另找 MoE loop 模型才有路由）。
2. **若原模型另有其物**（不在此仓库）：请提供所有权重/代码路径；本次未在 `E:\file\ai` 找到除 L 系列外带“用户 R>3/2–3 轮”署名的 loop 模型。
3. **若接受副本重训**：`lm_loop.py` 代码+数据在，R=1..10 × 3 seeds×3000 步约 1.5–3 h GPU（9000 步每 run 14–16 min），可做 replica 的 K 外推/hidden-lag/周期相似度；但必须标“replica，不是原模型”，且需 GPU 训练窗口（非轻量推理）。本轮未执行。

---

## 12. 附：一句话给总报告的口径建议

> **1-01 / T10 回查**：仓库内对应“用户 2026-12-10 R>3 退化（2–3 轮最好）”的原模型为 L 系列 Loop Transformer（`lm_loop.py`，24.61M；R=1,2,3,4,6,8）；其原 checkpoint（`survive/ckpt_<tag>.pt`，57/54 保存标记、文档称 48）**不在磁盘**，故 hidden lag/周期相似度/路由与原模型 K 扫描**不可执行**、保留“未复核（权重不可得）”。`w_osc_*`（65 个，Oct 30–31）是振荡器延迟回忆 `OscPhase`（无 K/step-emb/路由），**不是** #1 原模型，也不属于 `async_v01`（后者 0 `.pt`、0 `w_osc` 引用）。原 L 系列日志回查：L0 最终 mean 最佳 R=4（1.5137；R2 1.5286/R3 1.5201）；R2 从未 nominal 最佳，R3 仅在 2/6 中间 eval 以 ≤0.0035 nats 名义最佳且 R4 seed0 更好；R6 3000 步凹陷为 seed0 离群（1.5801 vs 1.5040/1.5181），9000 步 R6 1.4223≈R4 1.4234 且第 2999 步无凹陷（1.6298 vs 1.6305）。→ 原 L 系列日志**不支持“2–3 轮最好”是收敛后稳定性质**，更符合训练预算/种子轨迹/任务饱和；原模型 hidden-state 周期性仍未验证（无权重）。

---

*只读声明：本回查未修改任何 `agi`、`async_v01`、`_scratch`、`weights`、`survive` 旧文件，未改 `FINAL_VERDICT.md` 等总报告；仅新增 `arch_test/legacy_loop_audit.{py,json,log,md}`。*

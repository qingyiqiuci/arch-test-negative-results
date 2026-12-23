# legacy_loop_replica_prereg.md — L0 原配置 replica 重训 + hidden 周期性预注册

**日期**：2026-12-23 06:55（Asia/Shanghai）　**角色**：legacy-runner　**状态**：预注册（06:55）；**执行完成（09:38）**：exact bs32 R1 因 15.7GB 被 lead 停止，经批准改用**协议变体 lowmem-ga2**（`--bs 16 --grad-accum 2`，有效 bs32；见 [`legacy_loop_replica.md`](legacy_loop_replica.md) §1），完成 **R=1,2,3,4,5,6,7,8,10**（seed0，3000 步；R9 窗口未跑）；结果与判定以 `legacy_loop_replica.md` / `legacy_loop_replica_ga2/legacy_summary_L0.json` 为准。
**关联**：[`legacy_loop_audit.md`](legacy_loop_audit.md)（原权重缺失 + 原日志回查）；`GAP_AUDIT 1-01` / `T10` 的 hidden 周期性补测。
**范围**：只在 `arch_test/` 新增 `legacy_*` 文件；**不改** `survive/lm_loop.py`、`lm_data.py`、`lm_train.py`、`lm_model.py`、旧数据/旧日志。replica 产出全部在 `arch_test/legacy_loop_replica/`（新目录）。

---

## 0. 一句话

原 L 系列权重缺失，hidden 周期性无法在原模型上测；本计划用**原 `lm_loop.py` 代码 + 原 L0 配置 + 原 TinyStories 数据**训练**副本（replica，不是原模型）**，R={1,2,3,4,5,6,8,10}（seed0，3000 步；可选扩到 1..10），保存 checkpoint，并在原 eval 点记录：最终/逐轮 readout CE+acc、每轮 hidden 的 lag1..5 cos、period-2/3 相似度、范数/步长。路由：**L0 是 dense FFN，无 MoE router → N/A**。先 seed0；只有 seed0 触发预注册的非单调/2–3 峰/R>3 退化条件才补 seeds 1,2（9000 步 LONG 另议预算）。

---

## 1. 为什么做 replica、它不能回答什么

- **能回答（replica 上）**：在这套原 L0 配方与 TinyStories 任务上，**训练出的副本**里每轮 readout 质量是否在 r=2–3 达峰后变差；每轮 hidden 相似度/增量是否有 period-2/3 特征；最终质量是否 R=2–3 最好；与原 seed0 轨迹是否可复现（fidelity 检查）。
- **不能回答**：用户原始（可能是别的/未入库的）模型的 hidden 周期性；不能把 replica 的数字写成“原模型实测”；不能把 toy 或 replica 当原模型。原模型 K=1..10 hidden/hidden-lag 仍为“未复核（原权重缺失）”。
- 原审计（[`legacy_loop_audit.md`](legacy_loop_audit.md)）：原日志 R4 最终最佳（1.5137±0.0068）；R6 3000 步凹陷是 seed0 离群（1.5801 vs 1.5040/1.5181），9000 步 R6 1.4223≈R4 1.4234；原 hidden probe 只测线性可解码性（R4→R8 x_t .870→.850，仅轻微稀释），**未测每轮 lag/周期**。本 replica 补的就是这一块。

---

## 2. 模型 / 数据 / 训练配方（原 L0，只读复用）

| 项 | 值（`lm_loop.LoopLM` + `lpl_L0_R4.json` args/cfg） |
|---|---|
| 结构 | `emb → pre(1 独立 LBlock) → 共享 LBlock ×R（每轮共享同一组权重）→ post(1 独立 LBlock) → RMSNorm → head`；`eff_depth=R+2` |
| 参数 | 24,609,792；d_model 384；n_head 6；d_ff 0（SwiGLU 默认 int(8d/3)=1024）；seq 512；vocab 50257；tie_emb True |
| 注入/提交 | `inject="none"`；`discrete=0`；`aux_each=0`；`commit_int=0`；`depth=None`；`anchor="emb"`；**无 step embedding**（L0 主扫描无 `idx_emb`） |
| 数据 | `survive/data/tinystories_train_head.txt` → `ts_train.npy`（63,591,504 B）；`tinystories_valid.txt` → `ts_val.npy`（4,000,128 B）；`TokenData` mmap 只读 |
| 训练 | 3000 步；bs 32；seq 512；lr 3e-3；wd .1；warmup 200；cosine min_ratio 0.1；AdamW(0.9,0.95) 来自 `model.configure_optimizers`；clip_grad_norm 1.0；bf16 autocast；dropout 0；`torch.manual_seed(seed)`+`np.random.seed(seed)`+`rng=np.random.default_rng(seed)` |
| 评估 | 原 eval 点：step 499,999,…,2999（`eval_every=500`）+ 训练后 final；每次从 rng 抽 20 个 val batch（bs32 seq512），与 `lm_train.evaluate` 完全同 RNG 消耗；val_loss = token 加权 CE（与 `lm_train.evaluate` 同式，已 smoke 对齐） |
| 代码导入 | `sys.path.insert(0, survive)` 后 `import lm_loop, lm_train; from lm_data import TokenData; from lm_model import Cfg`；**只读**，不改任何旧文件 |

**`legacy_loop_replica.py` 的关键等价性**（CPU smoke 已验证，真实 GPU 首步也会再 assert）：
- `trace_hidden(model,x)` 镜像 `LoopLM.hidden()` 的 L0 分支（`inject=none`，不含 discrete/commit/aux/depth），在每轮 shared block 后记录 `h_r`（`hist[r-1]`=第 r 轮后、post 前）；final = post + norm_f。
- 训练首步（step0）比较 `model(x,y)` 的 loss 与 `_logits_ce(trace final_h)`：smoke `|Δ|=0.000e+00`；GPU 要求 `<1e-3`（bf16 容差）。
- `eval_with_rounds()` 与 `lm_train.evaluate()` 在**同一 RNG 副本**上：val_loss 差 smoke `2.5e-6`，评估后 RNG 位状态完全相同（保证训练 batch 序列与原 run 一致）。
- 预期与原 seed0 数值可对上：R1/R2/R3/R4/R6/R8 final val_loss 1.55652/1.52864/1.52014/1.51207/1.58006/1.51569（原 `lpl_L0_*.json`）；smoke 只验证机制，不验证 24.6M 数值。

---

## 3. 预注册：阶段 / 数据量 / 预算

| 阶段 | 内容 | 触发 |
|---|---|---|
| **P0 smoke（已完成 CPU，不占 GPU）** | tiny dims（d64/2head/seq32/bs4/8步/R=1..6）、trace/eval/RNG 等价 + metrics/ckpt/resume 全链路；产物 `legacy_loop_replica_smoke/` | 已完成 06:51 |
| **P1 主量（seed0, 3000 步）** | **R = {1,2,3,4,5,6,8,10}**（原扫描 {1,2,3,4,6,8} 全含；补 5、10；若时间充裕且显存/窗口允许，可加 7,9 成 1..10） | lead 放行后 |
| **P1-tt（可选扩）** | `--R-list 1,2,3,4,5,6,7,8,9,10` | 仅当 P1 顺利且时间允许 |
| **P2 稳健性（仅条件触发）** | seeds 1,2，同 R 列表 + 3000 步 | **仅当 seed0 的预注册判据（§5）显示：最终/逐轮峰值在 R≤3，或 R>3 退化（≥0.010 nats）**；否则不自动补 |
| **P3 长训（另议预算）** | LONG R∈{1,4,6}、9000 步、3 seeds（原 LONG 仅 seed0） | 仅当 P2 仍显示 R>3 退化/峰在 2–3；9000 步单 seed 原 wall 705.6+853.8+953.0=42 min，3 seeds≈2 h，已超本次 1–2 h 预算，**必须 lead 另行批准** |

**预计时长（seed0, 3000 步）**：原 wall R1 234.9 / R2 251.1 / R3 267.5 / R4 283.9 / R6 317.0 / R8 349.6 s；R5≈300 s、R10≈385 s。  
- **P1 {1,2,3,4,5,6,8,10}**：训练 ≈ 2390 s（≈40 min）+ 逐轮 readout/hidden 评估开销（估 3–8 min）≈ **45–50 min**（独占/近独占；若共享变慢则按比例增加）。  
- **完整 1..10**：≈ 3090 s（≈52 min）+开销 ≈ **55–65 min**。  
- 均在 lead 的 1–2 h 预算内；脚本**逐 R 顺序**、每个 R 结束落盘 metrics+ckpt；若中途被停，已完成的 R 保留，未完成 R 可重跑（`--resume` 默认开；已有 metrics 的 R 跳过；只有 ckpt 无 metrics 则从 ckpt 只补 final eval）。

---

## 4. ⚠ 显存现实与门禁（重要：与原“与 RL 共享 ≤12GB”假设有冲突）

原 `lpl_L0_*.json` 的 `peak_mem_gb`（`torch.cuda.max_memory_allocated`，仅本进程分配，hb 不含 reserved/上下文）：

| R | 1 | 2 | 3 | 4 | 6 | 8 | 5（外推） | 10（外推） |
|---|---|---|---|---|---|---|---|---|
| 原 peak alloc (GB) | 7.24 | 7.59 | 7.94 | 8.29 | 8.98 | 9.68 | 8.63 | 10.38 |

- **replica 本身就要 ~7.2–9.7 GB（R1–R8），R10 投影 ~10.4 GB**（+ reserved/上下文≈0.5–1GB）。  
- 当前（06:51）`nvidia-smi` 别人占 **8.7–9.3 GB / 16.3 GB（82–95% util）**；`--mem-check-only` 投影：R1 16.7 GB、R4 17.7 GB、R8 19.1 GB、R10 19.8 GB → **全部超过 12GB 上限**。若 RL 仍占 7.6GB，**replica 绝不能并行**（8.3+7.6≈15.9GB → 16GB 卡 OOM/挤掉 RL 风险）。
- **脚本硬门禁**（每个 R 启动前、后台每 R 重查）：`used_before_gb + est_peak_alloc_gb + margin_gb <= --mem-cap-gb(默认12.0)`，默认 `margin=0.75GB`；不满足则**拒绝启动该 R 并停**（exit 代码由异常体现；已完成 R 保留）。`--mem-check-only` 可随时预检。**没有 `--no-mem-gate` 的常规使用**（仅调试保留；不要用于共享窗口）。
- **要跑 exact replica 的条件**（估算）：R≤4 需别人 ≤~3.0GB；R6 需 ≤~2.3GB；R8 需 ≤~1.5GB；R10 需 ≤~0.8GB（即 R8/R10 基本要求独占/仅桌面基线）。建议：**lead 的独占窗口内 run，或等 RL/其它任务释放到 ≤2–3GB**；不要 RL 2×520 还在 7.6GB 时放行。
- 备选（**需 lead 明确批准、属协议偏离，本脚本当前未实现**）：同配置但做小显存变体（如微批 bs16 梯度累积 2 步 / 分块 checkpointed logits）→ 峰值可降，但不再是严格原配方，必须另写修订预注册并标 `variant`。**默认不做**，先按 exact replica 等待窗口。

---

## 5. 指标定义与预注册判据

### 5.1 质量
1. **最终质量 `final_val_loss`**（主终点）：训练后 final eval，20 个 val batch 的 token 加权 CE（与 `lm_train.evaluate` 同口径）；同时报 `final_acc`（next-token top-1）。
2. **逐 eval 点质量**：step 499..2999 的 val_loss（与原 `logs/lm_loop_L0_R*.jsonl` 对照）。
3. **逐轮 readout（logit lens）**：对每个 checkpoint，取 h_r（第 r 轮 shared block 后、post 前），经 `norm_f → head` 得 logits，算 next-token CE/acc（`r=1..R`）；`final` 为 post+norm_f 后的输出。**模型训练目标完全不变（仅 final output loss）；逐轮 readout 是事后诊断，不是额外监督。** 逐 eval 点与 final 均记录全部 r；主分析用 final eval 的逐轮曲线（每 R 模型一条 r=1..R）。

### 5.2 Hidden 轨迹（每 eval 点 20 个 val batch 上逐 batch 统计后按 token 加权平均）
记第 r 轮状态 h_r（flatten token 维，r=1..R），`Δ_k = h_k − h_{k−1}`（k=2..R）。
- **raw lag-l**：`mean cos(h_k, h_{k−l})`，k=l+1..R，l=1..5（R 不足则该 lag 无定义）。
- **centered lag-l**（**主判据**）：每个 val batch 内先减去该 batch 的 token 均值向量（feature-wise mean across B*T），再算同样 cos。目的：去掉 hidden 共同均值方向，避免 raw cos 恒高（smoke tiny 模型已见 raw 近 1）。
- **delta lag-l（增量/方向）**：`mean cos(Δ_k, Δ_{k−l})`，k=l+2..R（l=1..5；R 不足则无定义）。
- **范数/步长**：`mean‖h_r‖`、`mean‖h_r‖/mean‖h_1‖`、`mean‖Δ_r‖/mean‖h_1‖`、raw/centered `cos(h_r,h_1)`；描述性。
- **period-p 信号（p=2,3）**：
  - level：`c_p = centered lag-p cos`；`excess_p = c_p − max(c_{p−1}, c_{p+1})`（p=2 看 lag1/3；p=3 看 lag2/4）。
  - delta：`d_p = delta lag-p cos`；`excessΔ_p = d_p − max(d_{p−1}, d_{p+1})`。
  - **positive(period-p) := `excess_p ≥ 0.05` 且 `c_p > 0.30` 且 `excessΔ_p ≥ 0.05` 且 `d_p > 0.20`**（level 与增量同时满足；阈值先写定，避免事后挪门）。
  - 可用性：period-2 level 需 R≥4、delta 需 R≥5；period-3 level 需 R≥5、delta 需 R≥6。E4 主分析在 **R≥5 模型**（R=5 只有 period-2 可判；period-3 由 R≥6 模型判）。
  - 同时报告 raw lag cos 与完整 lag1..5 曲线，供描述（raw 不用于 positive 判定）。

### 5.3 路由
L0 `inject=none` 是 dense FFN（SwiGLU），**没有 MoE router** → `routing: N/A`（所有 metrics 明确落 `"routing": "N/A (L0 dense FFN; no MoE router)"`）。若用户原始模型另含 MoE，则不在本 replica 范围。

### 5.4 判据 / 假设（预注册）
- **E1 replica fidelity**（seed0，R∈{1,2,3,4,6,8}）：`|replica final_val_loss − 原 seed0| ≤ 0.010` nats 且 6 个周期 eval 点偏差“基本一致”（报每点；若 >0.010 但 <0.02 标 minor drift；>0.02 标 fail）。**fail 时不得把 E2–E4 当作原轨迹证据**，只作 replica 自身结论并先排查（GPU/bf16/版本差异）。
- **E2 最终质量（跨 R）**：`best_R = argmin final_val_loss(R)`。  
  - **H_peak_final（“2–3 轮最好”）**：`best_R ∈ {2,3}` 且 `best_val_loss + 0.010 < min_{R>3} final_val_loss(R)` → 支持；否则不支持。  
  - **H_degrade_final（“R>3 退化”）**：`min_{R≤3} final_val_loss + 0.010 < min_{R>3} final_val_loss` → 支持；否则不支持。  
  - 同时报 `best_R` 与 R1..R10 曲线；0.010 nats 是预注册“实质差”阈值（原 R4 vs R3 seed 差 ~0.006–0.007 已属种子噪声量级）。
- **E3 逐轮 readout（模型内 r=1..R）**：对每个 R≥4 模型：`r*_ce=argmin CE(r)`、`r*_acc=argmax acc(r)`；  
  - `ce_peak23_clear := r*_ce∈{2,3} 且 CE(r*_ce)+0.010 < min_{r>3} CE(r)`；  
  - `acc_peak23_clear := r*_acc∈{2,3} 且 acc(r*_acc) > max_{r>3} acc(r)+0.005`；  
  - **H_readout_peak23**：`ce_peak23_clear` 与 `acc_peak23_clear` 均在 **≥半数** R≥4 模型成立 → 支持；否则不支持。  
  - 另报告 R≥6 子集（能检“超过 3 轮后是否变差”的模型）的逐轮 CE/acc 曲线与 r*（次要，不单独改判）。  
  - 解释注意：逐轮 readout 是事后探针，不是训练监督；若 CE 随 r 单调降/平台到 R，说明“更多轮不降质”，不支持 2–3 峰。
- **E4 Hidden 周期性**：对每个 R≥5 模型计算 period-2/3 positive（§5.2）；  
  - **H_period-p**：≥半数 R≥5 模型 positive(period-p) → 支持该周期；否则不支持。  
  - 同时报告每个模型 lag1..5 centered/raw/delta 曲线与 excess；若 period-2/3 不满足但某 lag 突出，只作描述、不改判。  
  - 可能的其它结果：centered cos 随 lag 单调下降（收敛/无周期）；lag1 很高、lag2/3 也高但只是平滑衰减 → 不算 period（因为无“lag p 高于邻居”的 excess）。  
- **E5 路由**：N/A（见 §5.3）。
- **总体结论**：`overall_H_supported = H_peak_final ∨ H_degrade_final ∨ H_readout_peak23 ∨ H_period2 ∨ H_period3`。若全 False：报告“replica 上未见 2–3 轮峰/R>3 退化，也未见 period-2/3 hidden 特征”；若 E4 单独 True 而 E2/E3 False：报告“hidden 有周期相似度但质量未在 2–3 峰”，分开说，不混为一谈。
- **升级规则**：仅当 seed0 的 `H_peak_final ∨ H_degrade_final ∨ H_readout_peak23` 为 True → 补 seeds 1,2（P2，同 R 列表）；E4 单独 True 时建议 lead 决定是否补 seeds 做 hidden 稳健性（非自动）。P2 后仍支持才议 P3（LONG 9000 步，另批预算）。**若 seed0 全 False，不自动补 seeds**（省预算）。

---

## 6. 产物清单（真实 run 后）

```
arch_test/legacy_loop_replica/
  legacy_L0_R{R}_s{seed}.pt                 # {"cfg","state","loop","tag","val_loss","seed","replica":true,...}（旧 probe_loop.py 同 key 格式）
  legacy_L0_R{R}_s{seed}.metrics.json       # 每个 R：args/cfg、train（wall/tok/s/peak_mem/nvidia_after/orig 对照）、evals（每 500 步，含 rounds CE/acc、hidden lags/period）、final_eval、routing N/A
  legacy_L0_R{R}_s{seed}.train.jsonl        # 每 50 步 train loss/lr/tok_s/wall（与原日志同式）
  legacy_summary_L0.json                    # 跨 R 表 + E1–E5 判定 + escalation flag
  legacy_run.log                            # 全部 console 记录（含每次 mem gate 的 used/est_peak/projected）
```
真实 run 后另写 `legacy_loop_replica_results.md`（新 `legacy_` 文件；当前尚未生成）。不写/不改任何旧报告；不 push 任何 `.pt`。

---

## 7. 命令（**先等 lead 消息**；GPU 被占/窗口期间不要跑）

```powershell
cd E:\file\ai\survive\arch_test
# 0) 随时预检显存门禁（不建 CUDA 张量、不训练）
D:\python1123\python.exe legacy_loop_replica.py --mem-check-only --R-list 1,2,3,4,5,6,8,10
# 1) 主量 seed0（建议先跑；45–50 min；脚本每 R 前重查门禁，不满足即停）
D:\python1123\python.exe legacy_loop_replica.py --R-list 1,2,3,4,5,6,8,10 --seeds 0 --steps 3000
# 2) 若时间允许扩到 1..10（只补 7,9；已有 metrics 的 R 自动跳过）
D:\python1123\python.exe legacy_loop_replica.py --R-list 1,2,3,4,5,6,7,8,9,10 --seeds 0 --steps 3000
# 3) 查看/汇总（不训练）
D:\python1123\python.exe legacy_loop_replica.py --summarize-only --R-list 1,2,3,4,5,6,8,10 --seeds 0
# 4) 仅条件触发：P2 补 seeds（lead 同意后）
D:\python1123\python.exe legacy_loop_replica.py --R-list 1,2,3,4,5,6,8,10 --seeds 1,2 --steps 3000
# 5) 仅条件触发 + 另批预算：P3 LONG（9000 步）
D:\python1123\python.exe legacy_loop_replica.py --run-label LONG --R-list 1,4,6 --seeds 0,1,2 --steps 9000
```
- 所有命令默认 `--mem-cap-gb 12.0 --mem-margin-gb 0.75`；门禁失败会 `REFUSING to start R=...` 并停，不会硬上。  
- 若跑一半被窗口/他人打断：重新执行同一命令即可（已有 metrics 的 R 跳过；ckpt 已存但 metrics 缺的 R 只补 final eval；未落盘 R 重训）。  
- 断点续跑不保证 mid-R 的 ckpt（只在每个 R 结束保存）；中断时当前 R 重跑，前面 R 保留。

---

## 8. CPU smoke 结果（2026-12-23 06:51，已完成；非真实训练）

- `legacy_loop_replica_smoke/`：R=1..6，d64/2head/seq32/bs4/8 步，CPU；`legacy_summary_smoke.json`、各 `metrics.json`、`train.jsonl`。
- **trace 等价**：`|model.forward − trace_hidden| = 0.000e+00`（首次 + 每个 R step0 均 0）。
- **eval 等价**：`lm_train.evaluate=10.814342` vs `eval_with_rounds=10.814340`（Δ2.5e-6）；**RNG state 完全相同**（`rng_a.bit_generator.state == rng_b.state`）。
- **链路**：6 个 R 都完成 → metrics 写入、ckpt 写入、`--summarize-only` 风格汇总、E3/E4 指标计算（tiny 模型：centered lag1 .988→lag4 .859，delta lag1 .9996→.9974；period2 excess 负；如预期无周期）→ 二次运行全部 `SKIP (metrics exists)`（resume 生效）。
- smoke 数字是未训练 tiny 模型（loss≈10，chance=ln 50257≈10.82），**不作任何科学结论**；只证明脚本等价性/落盘/汇总/门禁（`--mem-check-only` 06:51 显示 8.68GB used → R1..10 全拒）工作。
- smoke `.pt`（6×13MB）仅调试用，**已删除**；smoke 目录只留 metrics/train.jsonl/summary/run.log 作自检证据。真实输出均 `legacy_loop_replica/`。
- 建议真实 run 时把 console 重定向留档（脚本内 `legacy_run.log` 只在正常结束时写全；若被中断，console 文件仍有部分日志）：
  `D:\python1123\python.exe legacy_loop_replica.py --R-list ... *> legacy_loop_replica_console.log`

---

## 8b. 预计时长与放行后的执行顺序（等待期补算，2026-12-23 07:10）

原 `lpl_L0_*.json` 的 measured wall_s（3000 步 + 6 次周期 eval + final eval，seed0；3 seeds 的 s1/s2 同值 ±1.5 s）：

| R | 原 wall_s（seed0 measure） | 原 min | replica 额外开销估（逐轮 readout+hidden） | replica 预计 |
|---|---|---|---|---|
| 1 | 234.9 s | 3.92 | ~8–12 s | ~245 s（4.1 min） |
| 2 | 251.1 s | 4.19 | ~10–14 s | ~262 s（4.4 min） |
| 3 | 267.5 s | 4.46 | ~12–16 s | ~281 s（4.7 min） |
| 4 | 283.9 s | 4.73 | ~14–18 s | ~300 s（5.0 min） |
| 6 | 317.0 s | 5.28 | ~18–24 s | ~338 s（5.6 min） |
| 8 | 349.6 s | 5.83 | ~22–28 s | ~375 s（6.3 min） |
| **核心 {1,2,3,4,6,8}** | **1704.0 s** | **28.40 min** | **~2–3 min** | **~30–31 min** |
| 5（外推） | ~300.3 s | 5.01 | ~16–20 s | ~318 s（5.3 min） |
| 10（外推） | ~381.9 s | 6.37 | ~28–35 s | ~414 s（6.9 min） |
| +5,10 | +~682 s | +11.37 min | +~1.5 min | +~12.2 min → **合计 ~42–44 min** |
| 7,9（外推，可选） | 332.9 / 365.6 s | 5.55 / 6.09 | ~20–30 s each | +~12.5 min → 全 1..10 **~55–57 min** |

- 线性拟合自原测量：`wall_s ≈ 218.6 + 16.33*R`（R1–R4、R6、R8 吻合到 ±0.5 s）；R5/7/9/10 为外推。原 run 间方差 <1%（R4 s1/s2 285.1/285.3；R6 318.3/318.5；R8 351.3/351.4），故原 wall_s 可信。replica 额外开销：eval 仍是同一 20 val batches（不增训练数据），主要是每轮 `norm_f+head` readout（R=10 约 4.8× 一次 eval forward）+ hidden 统计；按原 eval 占 wall ~2–3% 估，额外 ≤10%（表中估计）。**实际以 replica metrics 的 `wall_s` 为准。**
- **放行后执行顺序（推荐）**：先 `--R-list 1,2,3,4,6,8,5,10`，按此顺序逐 R；核心 6 个约 30–31 min 必在窗口内；若窗口宽裕自动继续 5、10（+12 min → 总 ~42–44 min）。若 lead 窗口只到 ~40 min，到 R5/R10 前可能需停：已完成 R 落盘、可续跑（命令重发即可跳过已完成）。若窗口延长，再单独 `--R-list 7,9`（只补 7、9；+12.5 min）即可成 1..10 全扫描。
- **R10 显存边界**：idle baseline ~0.88GB 时 `0.88 + 10.38 + 0.75 = 12.01GB`，恰超 cap 12.0 → 门禁会拒绝 R10；即 R1–R9（含5,7）可过、R10 需要 baseline 更低或 lead 明确同意把 margin 降到 ≤0.65GB/放宽 cap。默认按 12.0 硬门禁，R10 被拒就停在那并报告（不影响核心+R5）。  
- **放行后命令**（我会先 `--mem-check-only` 确认当刻 used，再启动）：
  ```powershell
  D:\python1123\python.exe E:\file\ai\survive\arch_test\legacy_loop_replica.py --mem-check-only --R-list 1,2,3,4,6,8,5,10
  D:\python1123\python.exe E:\file\ai\survive\arch_test\legacy_loop_replica.py --R-list 1,2,3,4,6,8,5,10 --seeds 0 --steps 3000 *> E:\file\ai\survive\arch_test\legacy_loop_replica_console.log
  ```
  完成后 `--summarize-only --R-list 1,2,3,4,6,8,5,10` 汇总并写 `legacy_loop_replica_results.md`。

---

## 9. 立即要 lead 确认的两件事

1. **窗口**：等 lead 明确“GPU 可用/独占窗口开始”消息后我才启动；当前 06:51–06:55 `nvidia-smi` 仍 8.7–9.3GB / 82–95%，未启动任何 GPU 任务。
2. **共享 vs 独占**：exact replica 峰值 7.24–9.68GB（R1–R8）/ R10 投影 10.4GB；**若 RL 仍占 7.6GB，与 replica 相加 ≈15.9–18GB，会超 12GB 且可能 OOM**。请按 “R≤4 时 others≤3GB、R6≤2.3GB、R8≤1.5GB、R10≤0.8GB” 安排；若窗口后 RL 仍高占用，建议等到其释放/暂停，或明确批准一个低显存协议变体（需另写修订预注册，优先级低于 exact 窗口）。

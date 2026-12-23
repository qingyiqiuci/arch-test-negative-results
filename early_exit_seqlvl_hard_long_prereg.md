# 5-06 关键未决：harder 任务长训（seed0，1600→8000–12000 步）— 预注册

> **预注册写定时间：2026-12-23 08:30 (+08:00)**，在本次长训任何 GPU 运行之前。负责人：exit-runner（Lead 指示：补上 5-06 唯一关键未决——在“layer0 不足、需更深”且**已收敛**的更难任务上是否成立）。
> 前置：`early_exit_seqlvl_more.md` §7.4 的 harder pilot（4 项 hard / 74.5%-hard，7.94M seed0，1600 步）**not_converged**：full test .79446（easy 1.0 / hard .7243）；layer0 hard .5660；层 6 后饱和 .724。pilot 的探索性 seq avgL 5.03 / FLOPs −51.7% / loss +.44pp，token active −7.88pp。**本补充只解决“更长训练能否让该 harder 任务收敛，以及若收敛 5-06 是否成立”。**
> 环境：RTX 5080 16GB；共享 GPU（当前 ~10.9GB；**等 Lead 放行 / used≤8GB 再启动**）；训练进程峰值 ~1.9GB；本补充的**质量/ECE/FLOPs 为确定性**，可在共享 GPU；**墙钟仅在独占 slot 测量**（若未获独占则不报墙钟结论，只报 FLOPs）。

## 1. 固定不变项（不改任务/模型/超参）
- **任务**：`gen_hard_lm`（同 `early_exit_seqlvl_more.py`）：prefix x[0..7] 随机；`i%4==0` easy `(x[i]+1)%10`，否则 hard `(x[i-1]+x[i-3]+x[i-5]+x[i-7])%10`；T=64，vocab=10，n_train=30000（data seed=101）；val seed=303 n=2000、test seed=202 n=2000；评估位置 P=8..62（55 个：14 easy / 41 hard = **74.545% hard**）。
- **模型**：`EarlyExitLM(vocab=10,d=256,L=10,n_heads=8,d_ff=1024,max_len=66)`，**7,937,892 params**，初始化 seed=0（同前）。
- **损失/优化器**：`loss = ce_final + 0.5*mean_exit_ce`（全部 63 个 target 位置，同前）；AdamW lr_max=1.5e-3 → lr_min=1e-4，warmup=100，wd=0.01，bs=128，grad clip 1.0；batch 采样 generator seed=0*313+7=7（同前）。**以上全部不变。**

## 2. 唯一改动：训练步数与 cosine 日程（预注册）
- **从零训练 seed0，总 cosine horizon = 12000 步**（lr 1.5e-3→1e-4，warmup 100，cosine 周期 12000；即 5-06 harder pilot 配方的“同配延长”，不改任何其它超参）。
- 选择从零 12000 而非从 1600 ckpt 续：原 1600 步 cosine 已把 lr 退火到 1e-4；直接续需要新 schedule/优化器状态，属额外改动；Lead 允许“若脚本不可 resume 则同配 cosine 8000–12000”，本脚本对 1600 ckpt 的 resume 不作为主协议（仅提供中断恢复：同一次 12000 步训练中途被抢占时从最近 resume 状态继续，schedule 仍按总 12000 步，不改变协议）。
- **中途检查点/提前停止规则（预注册）**：在 step **8000、10000、12000** 保存 checkpoint 并做一次 full test 评估（hard test seed202, n=2000）；**在第一个满足收敛判据（见 §3）的检查点停止**（若 8000 达标即停，不再训到 10000/12000；若 8000 不达标则继续，10000 达标即停；否则到 12000 后停止）。若 12000 仍不达标 → **not_converged，停止，不再加步数/不调参/不换模型/不换任务**。
- 训练日志每 500 步打印 loss（末 50 步均值）；每 2000 步保存可恢复状态（模型+优化器+step）到 `exit_seqlvl_hard_long_s0_resume.pt`（仅用于抢占恢复）。各检查点模型 `exit_seqlvl_hard_long_s0_step{8000,10000,12000}.pt`；训练完成写 `hard_long.train`。
- 训练耗时仅作共享/窗口参考，不作墙钟结果。预计 1600 步 68.5s（shared 84% 占用）→ 8000 步 ~5.7min、12000 步 ~8.6min（共享最坏估计；独占/空载更快）；训练与其它 runner 共享时总 used 保持 ≤12GB。

## 3. 收敛判据（与 5-06 harder pilot 预注册一致）
- `converged = (test full acc ≥ 0.95) AND (hard-rule acc ≥ 0.90)`（easy/hard 为 14/41 个评估位置；同前）。
- 若 not_converged：如实记录，**不得**用该模型回答“5-06 在已收敛更难任务上是否成立”；其 seq/token 数字仅作探索性附注（不调参、不再长训）。
- 若 converged：记录收敛步数（8000/10000/12000）与逐层 easy/hard/all acc；定义 `layer0_insufficient = layer0_hard_acc < 0.95`（预期成立；若 layer0 hard 已 ≥.95，则说明长训后 layer0 已足，需如实报告）。

## 4. 若收敛：评估协议（与 5-06 同协议）
数据：hard 任务 val seed303、test seed202（各 n=2000, T=64）；**全部阈值只在 val 选**；test 不参与阈值/温度选择。
1. **full**：test acc/easy/hard（最后一层）、逐层 easy/hard/all acc、full ECE（raw；val-T 拟合可选）。
2. **序列级 `mean_conf`（主准则）**：统计量 = 每层 exit head 在 55 个评估位置上的平均 max-softmax；val 上按 5-06 规则选 τ*（候选=所有 val 统计值；在 `val_acc ≥ full_val_acc − 0.5pp` 内选 `avgL` 最小；并列取更高 val acc，再取更大 τ）；test 上报 acc/easy/hard、质量损失 pp（full−seq）、avgL、退出层计数/比例；在线 `forward_seqlvl` 与 offline 全层模拟校验 exit-layer 一致率/acc 差/logit diff（沿用 5-06；记录实际值，含容差）。
3. **token-level 对照**：`forward_active_v2@0.5` 的 test acc/easy/hard、loss pp、avgL_eval/avgL_all；可选 val 校准 token 阈值作次级对照（主对照仍 @.5，同 5-06/E1–E4）。
4. **ECE**：test 所选退出层序列置信度（max softmax）raw ECE/MCE/mean conf/mean acc（10 箱）；val 拟合单温度 T→test ECE/NLL；full ECE raw 作参考。
5. **FLOPs**：`FlopCounterMode(display=False)`，B=64，hard test 前 64 条：full（`forward_full_fast`）/token active_v2@.5/seqlvl@τ*；报 MFLOPs/seq、ratio、avgL_batch、exit 分布。
6. **墙钟（仅独占 slot；若未获独占或未清空 → 不报墙钟，只报 FLOPs）**：B=1（128 seqs×1 rep）/32/128（1024 seqs×5 reps，交错、median、warmup 2）：`eager_full`、`eager_active_v2@0.5`、`eager seqlvl`；可选 default `torch.compile(dynamic=True)` 的 `compiled_full`/`compiled_active_v2`/`compiled_seqlvl`（正确性门同 5-06：logits max|Δ|≤1e-3、argmax≥.999、exit match≥.99、acc 差≤.001；不通过则剔除并记录）。报每 B best full / best seqlvl / best token、speedup、峰值显存；独占条件：跑前 GPU ~0% 且无其它 python GPU 进程/Lead 放行。
7. **OOD（次级，若 converged 且时间允许）**：test seeds 999/777（n=2000），固定 τ* 与 val-T，报 acc/loss/avgL/ECE；可选。
8. **3 seeds（次级，仅当 seed0 收敛且时间/Lead 允许）**：seeds 1、2 用完全相同的任务/模型/12000-step 日程/8000,10000,12000 检查点与收敛判据；报告 3-seed 表；若时间不足则明确只报 seed0。

## 5. 判定规则（预注册）
- **若 8000/10000/12000 某检查点 converged**（full≥.95 且 hard≥.90）：
  - **“5-06 在已收敛更难任务上成立”**：seq test 质量损失 **≤0.5pp** 且 avgL **<10**（有可见早退；报告具体值）且 FLOPs ratio **<1**；并报相对 5-06（avgL 1.33、FLOPs −86.6%）的幅度变化。
  - **“不成立/受限”**：converged 但 val-selected τ* 下 seq 质量损失 >0.5pp，或 avgL≈10（几乎无早退/收益消失），或 FLOPs 无降低；如实报。
  - 若 layer0 hard 在长训后 ≥.95（layer0 已足够）：说明延长训练使 layer0 学会了 4 项规则 → 本任务不再是“layer0 不足”；如实报告为“更难任务被长训变易”，不当作“层0不足上 5-06 成立”。
  - 墙钟：仅独占测得的 best seqlvl vs best full 作“省时/转正”结论；共享/未测只报 FLOPs/质量，不宣称墙钟。
- **若 12000 仍 not_converged**：记录“同配 cosine 12000 步仍 <0.95/.90；未调参停止”；探索性报层曲线/seq/token/FLOPs；**关键未决仍保留**，不宣称外推失败或成立。

## 6. 限制（写于运行前）
- 单 seed 主结果（seed0）；3 seeds 仅时间允许；合成 toy（7.94M/T=64、4 项 hard 规则）；甚至长训收敛也只代表这一更难分布；训练在共享 GPU（无墙钟结论除非独占）；提前停止检查点 8000/10000/12000 是预注册离散检查；λ/温度等不调；不修改已有 5-06 报告/ckpt。

## 7. 结果（运行后追加）

_待运行（等 Lead 放行 / GPU used≤8GB；先写脚本并 CPU 小验证，不启动 GPU）。_

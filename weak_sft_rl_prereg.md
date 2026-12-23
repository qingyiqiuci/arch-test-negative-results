# GAP 7-07 预注册：弱 SFT 留 headroom + 弱基 GRPO/RL 对照（`weak_*` 新文件）

> 写定时间：**2026-12-23 08:06 (Asia/Shanghai)**，早于任何弱 SFT 训练/评估与 RL 结果。负责人：weak-runner（新工作流）。本文件是 `weak_sft_rl.md` 的预注册；后续偏差只在报告 §偏差 记录，不改本文件。
> 范围：GAP_AUDIT 7-07「更弱 SFT 留 headroom」。**不改任何已有文件**（尤其 `qwen_rl*`、`ROUND25_PLAN.md`、总报告）；所有新产物 `weak_*` 或 `ckpt_WEAK*/reports/weak_*`；不触碰 GPU 上他人的进程。

## 0. 固定背景对照（已有结果，运行前抄录；不重跑）

强 base（full SFT `ckpt_QM8_MAWPS_full_s0/adapter.pt`，500 步，MAWPS，S=64 Lmax=64）与 #7b（小池 mixed GRPO，20 步，无 KL/clip）/#7c T3（大池+KL/clip，20 步）已有结果（来源 `qwen_rl_c.md`、`qwen_rl_c_t2_summary.json`）：

| 对照 | 30 greedy | 120 greedy | 520 greedy | 120 pass@8 |
|---|---:|---:|---:|---:|
| 强 SFT base | 25/30 (83.33%) | 85/120 (70.83%, 旧顺序) | **421/520 (80.96%, 精确顺序; batched 421)** | .792 |
| 强基 RL #7b g0/g1/g2（T2） | 26/26/26 | 91/94/95（旧顺序；batched 91/93/94） | 435/438/447（顺序 = 83.65%/84.23%/85.96%） | .858/.875/.883 |
| 强基 RL #7b 3-seed mean | 26/30 (86.67%) | 93.33/120 (77.78%, 旧顺序; batched 92.67, 77.22%) | **440.00/520 (84.62%, 顺序) / 439.67 (84.55%, batched)** | **.872** |
| 强基 RL #7c T3 3-seed mean（20 步，无 520/迁移） | 25.67/30 | 91.00/120 (75.83%, batched) | 未跑 | .869 |

- 强 base 520 主结果（T2，精确顺序）：**421/520 = 80.96%**；3-seed RL 顺序 435/438/447 = 83.65%/84.23%/85.96%，均值 **84.62%**，**Δ 均值 = +3.65pp**（g0 +2.69、g1 +3.27、g2 +5.00pp；3/3 raw p<.05、3/3 Holm(3) p<.05）。
- 同 batched-greedy 协议下强基：g0 436、g1 437、g2 446，均值 439.67/520 = **84.55%**，**Δ 均值 = +3.59pp**（+2.88/+3.08/+4.81pp）。
- 本实验以 **+3.65pp（lead 指定的强基 3-seed mean 增益；顺序 520 主口径）** 为“更大增益”阈值；同时报告同协议 batched 强基 +3.59pp 作为敏感性。绝对值对照：强 base 80.96%、强基 RL 均值 84.62%（顺序）/84.55%（batched）。
- 强基 T3 的 120 均值 +5.00pp（仅 s0 显著，“弱/混合”）；弱基结果不与 T3 混用阈值，仅作旁证。

## 1. 弱 SFT 基线（留 headroom）

**配方**：现有 `lm_qwen_midloop.py` 的 full straight 配方（与 `QM8_MAWPS_full_s0` 同配方，仅缩短步数）：
`--op train --dataset mawps --mode cot_midloop --a 0 --b 0 --k 1 --chain_pre 0 --bs 8 --lr 3e-4 --warmup 30 --min_lr_ratio 0.1 --lora_r 32 --lora_alpha 64.0 --S 64 --Lmax 64 --final_n 520 --save_adapter 1`；数据/模型/随机性同现有脚本。

- **训练 runs（预注册 6 个）**：`steps ∈ {100, 200}` × `seed ∈ {0,1,2}`。
  - tag：`WEAK100_s0/1/2`、`WEAK200_s0/1/2`；adapter：`ckpt_WEAK{steps}_s{seed}/adapter.pt`；report：`reports/weak_sft_WEAK{steps}_s{seed}.json`。
  - 预期每 run 100 步约 25–50s（安静 GPU；共享 GPU 可能 2 倍），200 步约 2 倍；日志 `arch_test/weak_sft_WEAK{steps}_s{seed}.log`。
- **评估（全部 6 个 run）**：`arch_test/qwen_rl_eval_c.py --stage main --parts greedy520`（batched greedy，`--greedy_batch 8`，max_new 56；30/120 由 520 结果按 test index 派生，与 T2/T3 同口径）；输出 `arch_test/weak_sft_eval_{steps}_s{seed}.json`。为核验弱基 30/120/520 三档，全部落盘。
- **pass@8_120**：仅对最终选中的弱 base（以及 RL 3 seeds）跑 `--parts pass8_120`（temp 1.0, top_p .95, max_new 56，group 8），输出到同一 eval JSON；其余弱 SFT 不跑 pass@8（节省 GPU）。
- **选 base 规则（先定后看）**：候选 = 6 个预注册 run 中 **520 greedy batched acc ∈ [0.35, 0.65]** 者；取 **acc 最接近 0.50** 的一个（并列取步数更小、再 seed 更小）。若 520 未测完，不以 30/120 代替最终选择（30/120 只作训练中预检/报告）。
- **fallback**：若 6 个 run 无一在 [0.35,0.65]，按 `steps=50`（若 100 太高）或 `steps=150`（若 100 太低而 200 仍低）补 1 组 3 seeds，重施同规则；仍无则取离 0.50 最近者并明确标注“未达 35–65% 目标”。**不选 ~0% 或 ~80% 的 base**。
- 选中弱 base 标记为 `WEAK`；其 `reports/weak_sft_WEAK*.json` 与 `ckpt_WEAK*/adapter.pt` 供 RL 复用；base 评估输出 `arch_test/weak_sft_eval_selected_base.json`（复制/重命名选中 run 的 eval；不改内容）。
- **弱 SFT 判据**：只描述（非成功/失败实验）；要求选中 base 在 35–65%、且 30/120/520 三档落盘；若 6 run 全部偏离则如实报“未找到合适弱 SFT”并按 fallback/边界处理。

## 2. 弱基 RL（#7c mining + GRPO/PPO+KL 标准配方）

**基座**：§1 选中的弱 SFT adapter（`ckpt_WEAK*/adapter.pt`）；其他一切同 `qwen_rl_c.py`（reward=exact match；token CoT；自定义 cached loop）。

- **Mining（1 次，3 seeds 共享）**：`python arch_test/qwen_rl_c.py --mine_only --mine_seed 0 --mine_n 300 --mine_group 4 --min_mixed 12 --adapter_path ckpt_WEAK*/adapter.pt --device cuda --mine_json arch_test/weak_rl_mine.json`。
  - 候选 = train 最长 300 行（只用 train）；每行 G4（temp 1.0, top_p .95, max_new 56）；保留 `0<correct<4` 为 mixed；若 <12 按长度继续 extended。输出 `weak_rl_mine.json`；报告 mixed/all_wrong/all_right/mined/extended、耗时、泄漏检查（mixed∩test30/120/520=0、全部∈train）。
  - 预检/描述：**弱 base 的 mixed 数应显著多于强基 T3 的 8**（预计 ~150–280/300）；若意外 ≤8 或 mining 失败，保留日志并如实报，不重试挑 seed（可改 mine_n/per-seed 重试须记录为偏差）。
- **训练（3 seeds）**：`python arch_test/qwen_rl_c.py --seed {0,1,2} --mine_from_json arch_test/weak_rl_mine.json --adapter_path ckpt_WEAK*/adapter.pt --steps 30 --bs_prompts 4 --group 6 --temp 1.0 --top_p 0.95 --max_new 56 --lr 1e-5 --wd 0 --grad_clip 1.0 --kl_beta 0.05 --clip_eps 0.2 --ppo_epochs 2 --ppo_minibatch 12 --length_norm --adv_mode group --save_steps 30 --device cuda --out_json arch_test/weak_rl_s{0,1,2}.json --out_pt arch_test/weak_rl_s{0,1,2}.pt`
  - 即标准 GRPO/PPO：bs4×G6、lr 1e-5、**30 步**、KL-to-weak-SFT β=.05、PPO clip ε=.2、epochs 2、minibatch 12（每步 4 updates，共 120 updates）、组相对 advantage、length_norm。**弱基 reference = 弱 SFT adapter 本身**。
  - 主 checkpoint = 固定 **step 30**（不按 test 选）；`weak_rl_s{0,1,2}.pt`。若 30 步内 reward 已饱和/震荡，如实报告；**不因 test 结果改步数/续训**（若 reward 仍在明显上升且预算允许，可选做明确标注的探索性续训，不改主结果）。
  - 日志 `arch_test/weak_rl_s{0,1,2}.log`；训练 JSON 保留每步 reward/混合组/零 advantage/KL/clip/grad/耗时。
- **评估（3 seeds；与弱 base 同协议）**：`python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520,pass8_120 --tag weak_rl_s{s} --adapter_path arch_test/weak_rl_s{s}.pt --device cuda --greedy_batch 8 --report reports/weak_sft_WEAK*.json --out arch_test/weak_rl_eval_s{s}.json`。
  - 主终点：**520 greedy batched**；次终点：120/30 greedy（由 520 派生）、120 pass@8（k=1/2/4/8）。
  - 弱 base 自己：同脚本 `--adapter_path ckpt_WEAK*/adapter.pt --out arch_test/weak_rl_eval_base.json`，`greedy520,pass8_120`（base 的 30/120/520 与 pass@8）。
  - 时间不足时优先顺序：base+3 RL 的 greedy520 → pass@8_120；若 pass@8 未完成明确标注未做。
  - GPU 预算：RL 阶段（mining+训练+RL 评估）≤60min；总时长 ≤2h（08:02 起，~10:00 收口）。**每次启动前查 nvidia-smi：仅当 used≤9GB 才启动；本人同时最多 1 个 Qwen 进程；总 used 若 >12GB 立即停手等待；若不确定等 1min 复查。** 独占计时不作主张。
- **statistics**：逐题配对；McNemar 精确双侧 p；配对 bootstrap 95% CI（5000 次，seed 12345）；3 seeds 内 Holm-Bonferroni（并给 30/120/520 9 检验保守 Holm，若三档都跑）；3-seed 均值/逐 seed Δ；错误按除法/题型拆分（复用 per_row cot/题型字段或按 gold 含 `/`）；pass@8 any-correct 配对检验。
- **弱 RL 判据（预注册）**：
  - 设 Δ_s = acc_520(batched, weak RL s) − acc_520(batched, weak base)。主比较 = mean_s Δ_s vs **+3.65pp**（强基顺序 3-seed mean；敏感性 +3.59pp batched）。
  - **更大增益**：mean Δ_weak > +3.65pp。**绝对数**：weak RL 3-seed mean 520 acc 对照强 base 80.96%（421/520）与强基 RL 均值 84.62%（顺序）/84.55%（batched）。
  - 显著性/稳健性：3-seed mean Δ>0；≥2/3 seeds Δ>0；≥2/3 raw McNemar p<.05 且 ≥1 seed Holm(3) p<.05 = 统计“明确”。不满足但 mean Δ>0 = “弱/混合”。mean Δ≤0 = “未超/负”。
  - **结论分类（如实、可同时成立）**：
    1. **是（增益更大且绝对更高）**：mean Δ_weak > +3.65pp 且 weak RL mean > 84.55%（batched 强 RL 均值；顺序 84.62% 同报）。
    2. **部分 A（增益更大、绝对仍低）**：mean Δ_weak > +3.65pp 但 weak RL mean ≤ 强 RL 均值（可另报是否超过强 base 80.96%）。
    3. **部分 B（绝对更高、增益不大）**：weak RL mean > 强 RL 均值 但 mean Δ_weak ≤ +3.65pp（若发生，需解释弱 base 选取/方差）。
    4. **否（增益不大于且绝对不更高）**：mean Δ_weak ≤ +3.65pp 且 weak RL mean ≤ 80.96%（或未超过强 RL）。
    5. **边界/负结果**：训练不稳/无学习/reward 低/无法评估 → 记录负结果与原因（如 reward 低、无 mixed、KL 过强、组全同质），不强行判“是/否”。
  - 同时给“headroom 利用”描述：weak RL − weak base、weak RL 相对强基 RL 的差距、以及是否缩小了与强 SFT/强 RL 的绝对差距；**不以相对增益单独声称追赶**。
  - 若弱基 RL 出现退化（mean Δ<0 或某 seed 显著负），如实保留并给可能原因（弱基 reward 噪声、KL 拉回、过拟合小池等）。
  - 评估口径声明：弱基 520 用 **batched greedy**（与 T2 的 120 对账/520 batched 交叉核对同实现；T2 的 520 主结果为精确顺序 +3.65pp，batched 同协议 +3.59pp）。若时间允许补顺序 520 复核（标注）；不因口径差异改判据，但并列报告两种强基阈值。30 题 n=30 不单独作显著证据；120 为次终点。
- **对照**：弱 base 无 RL（同数据/同评估/同 mined pool 来源之外）；强 base 用已有 T2/T3（不重跑）；同数据 MAWPS、同 test 520/120/30、同 max_new 56、同 reward/解码。
- **产物**：`weak_sft_rl_prereg.md`（本文件）、`weak_sft_rl_prereg.json`、`weak_rl_mine.json`、`weak_rl_s{0,1,2}.json/.pt/.log`、`weak_rl_eval_{base,s0,s1,s2}.json/.log`、`weak_sft_eval_*.json`、`weak_sft_rl_summary.json`、`weak_sft_rl.md`、可选 `weak_sft_rl_report.py`（CPU 汇总）。失败/中止日志保留，不删。

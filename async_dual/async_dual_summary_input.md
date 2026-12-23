# async_dual 结果输入（供 lead 整合；数字来自 async_dual_runs.json；H3 由 bench 判定）
- 生成时间：2026-12-23T21:14:52+08:00；设备：{'device': 'cuda', 'torch': '2.9.1+cu128', 'python': '3.12.9', 'gpu': 'NVIDIA GeForce RTX 5080', 'gpu_mem_total_mib': 16275}
- 训练配置（所有变体/seed 相同）：optimizer=AdamW，steps=400，batch_size=128，lr=0.0015，weight_decay=0.01，warmup=20，schedule=cosine，min_lr_ratio=0.05，grad_clip=1.0，lambda_belief=0.5。
- 训练数据：每 step 现场采样 batch_size episodes；generator seed = 20261223 + seed*10000 + step（各 seed 独立固定范围；同 seed 下各变体看到完全相同的数据序列）。
- 测试：1000 独立 episodes，generator seed = 700000+batch_idx（batch_size=250），与训练/验证种子不相交；固定不变，不做事后挑选。
- 模型：T=128,K=24,D=8；Actor H_a=48（10→48→6）；Thinker H_t=64,H_s=32（enc 48→64→32, q/k/v/o 32, LayerNorm, W_s 64→32, W_b 32→4；状态序列最多 16 个/回合 B1 为 5）；B0 top-1 MoE E=5,H0=172+param_pad=1165。
- 指标口径：score=mean_t(0.30·1[a_fast=f]+0.70·1[a_slow=g])；fast/slow/both_acc 分母=全部 tick（missed 记错）；missed_ticks=每 episode 无动作 tick 均值（B1=40，其余 0）；stale_ticks=active 且 guidance 非当前（=noguide_ticks+outdated_ticks）：noguide=无可用 guidance（T1 block0=8；B2a block0,1=16；B2b 全部=128；B1 block0,1,2=24；B0=0），outdated=来源窗口所属模式≠当前 g（T1=40；B2a=72；B1=0；B2b=0）。

## 1. Per-run（test 1000 episodes）

| variant | seed | score | fast_acc | slow_acc | both_acc | missed | stale | noguide | outdated | belief_acc | params | FLOPs/tick | train_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | 0.6516 | 1.0000 | 0.5023 | 0.5023 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0000 | 12410 | 4371.0 | 2.0 |
| B0_reactive | 1 | 0.6475 | 1.0000 | 0.4965 | 0.4965 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0000 | 12410 | 4371.0 | 2.5 |
| B0_reactive | 2 | 0.6513 | 1.0000 | 0.5018 | 0.5018 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0000 | 12410 | 4371.0 | 1.7 |
| B1_sync_think | 0 | 0.6235 | 0.6875 | 0.5960 | 0.5960 | 40.0 | 24.0 | 24.0 | 0.0 | 0.9980 | 12410 | 1998.3 | 8.0 |
| B1_sync_think | 1 | 0.6209 | 0.6875 | 0.5924 | 0.5924 | 40.0 | 24.0 | 24.0 | 0.0 | 0.9974 | 12410 | 1998.3 | 6.0 |
| B1_sync_think | 2 | 0.6202 | 0.6875 | 0.5914 | 0.5914 | 40.0 | 24.0 | 24.0 | 0.0 | 0.9976 | 12410 | 1998.3 | 6.7 |
| B2a_think2act_only | 0 | 0.6909 | 1.0000 | 0.5585 | 0.5585 | 0.0 | 88.0 | 16.0 | 72.0 | 0.9985 | 12410 | 4574.5 | 16.3 |
| B2a_think2act_only | 1 | 0.6902 | 1.0000 | 0.5575 | 0.5575 | 0.0 | 88.0 | 16.0 | 72.0 | 0.9987 | 12410 | 4574.5 | 16.7 |
| B2a_think2act_only | 2 | 0.6932 | 1.0000 | 0.5616 | 0.5616 | 0.0 | 88.0 | 16.0 | 72.0 | 0.9987 | 12410 | 4574.5 | 16.1 |
| B2b_act2think_only | 0 | 0.6510 | 1.0000 | 0.5015 | 0.5015 | 0.0 | 128.0 | 128.0 | 0.0 | 0.9985 | 12410 | 4574.5 | 16.4 |
| B2b_act2think_only | 1 | 0.6490 | 1.0000 | 0.4986 | 0.4986 | 0.0 | 128.0 | 128.0 | 0.0 | 0.9986 | 12410 | 4574.5 | 16.2 |
| B2b_act2think_only | 2 | 0.6488 | 1.0000 | 0.4983 | 0.4983 | 0.0 | 128.0 | 128.0 | 0.0 | 0.9983 | 12410 | 4574.5 | 16.2 |
| T1_async_bidir | 0 | 0.8334 | 1.0000 | 0.7621 | 0.7621 | 0.0 | 48.0 | 8.0 | 40.0 | 0.9985 | 12410 | 4574.5 | 15.8 |
| T1_async_bidir | 1 | 0.8324 | 1.0000 | 0.7606 | 0.7606 | 0.0 | 48.0 | 8.0 | 40.0 | 0.9984 | 12410 | 4574.5 | 16.6 |
| T1_async_bidir | 2 | 0.8313 | 1.0000 | 0.7590 | 0.7590 | 0.0 | 48.0 | 8.0 | 40.0 | 0.9986 | 12410 | 4574.5 | 17.5 |

## 2. Mean±sd（3 seeds）

| variant | score mean±sd | fast mean±sd | slow mean±sd | both mean±sd | missed | stale | belief_acc | params | FLOPs/tick |
|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0.6501±0.0023 | 1.0000±0.0000 | 0.5002±0.0033 | 0.5002±0.0033 | 0.0 | 0.0 | 0.0000±0.0000 | 12410 | 4371.0 |
| B1_sync_think | 0.6215±0.0017 | 0.6875±0.0000 | 0.5933±0.0024 | 0.5933±0.0024 | 40.0 | 24.0 | 0.9977±0.0003 | 12410 | 1998.3 |
| B2a_think2act_only | 0.6914±0.0015 | 1.0000±0.0000 | 0.5592±0.0022 | 0.5592±0.0022 | 0.0 | 88.0 | 0.9986±0.0001 | 12410 | 4574.5 |
| B2b_act2think_only | 0.6496±0.0012 | 1.0000±0.0000 | 0.4994±0.0018 | 0.4994±0.0018 | 0.0 | 128.0 | 0.9985±0.0001 | 12410 | 4574.5 |
| T1_async_bidir | 0.8324±0.0011 | 1.0000±0.0000 | 0.7605±0.0016 | 0.7605±0.0016 | 0.0 | 48.0 | 0.9985±0.0001 | 12410 | 4574.5 |

## 3. 解析基线 / 理想上界

- Oracle（测试集实测，已知 g,f）：score=1.0000（fast=1.0000, slow=1.0000）；解析 1.0。
- B0 Bayes-reactive（测试集实测，slow=y）：score=0.6501（slow=0.5001）；解析上限 0.65；256 个 y→g 确定性映射子集最优=0.5171。
- 理想上界（Bayes-optimal Actor，非达标线）：T1=0.8688，B2a=0.7594，B2b=0.65，B1=0.6219（prereg 上界 16/24=0.6667），B0=0.65。

## 4. H1/H2 初步判读（H3 见 bench，未在本文判定）

- **H1 闭环胜出：PASS** — 判据：3/3 seeds T1>B0 and T1>B1 strictly; mean(T1-B0)>=5pp and mean(T1-B1)>=5pp。
  - 逐 seed：`{"0": {"T1": 0.833449, "B0": 0.651641, "B1": 0.623466, "T1-B0": 0.181808, "T1-B1": 0.209983, "T1>B0": true, "T1>B1": true}, "1": {"T1": 0.832388, "B0": 0.647517, "B1": 0.620918, "T1-B0": 0.184871, "T1-B1": 0.21147, "T1>B0": true, "T1>B1": true}, "2": {"T1": 0.831278, "B0": 0.651269, "B1": 0.620218, "T1-B0": 0.180009, "T1-B1": 0.21106, "T1>B0": true, "T1>B1": true}}`
  - mean(T1−B0)=+18.22pp (sd 0.25pp)；mean(T1−B1)=+21.08pp (sd 0.08pp)。
- **H2 双向必要：PASS** — 判据：3/3 seeds T1>B2a and T1>B2b (closed-loop score)。
  - 逐 seed：`{"0": {"T1": 0.833449, "B2a": 0.690944, "B2b": 0.651034, "T1-B2a": 0.142505, "T1-B2b": 0.182415, "T1>B2a": true, "T1>B2b": true}, "1": {"T1": 0.832388, "B2a": 0.690239, "B2b": 0.649021, "T1-B2a": 0.142149, "T1-B2b": 0.183367, "T1>B2a": true, "T1>B2b": true}, "2": {"T1": 0.831278, "B2a": 0.693154, "B2b": 0.648775, "T1-B2a": 0.138124, "T1-B2b": 0.182503, "T1>B2a": true, "T1>B2b": true}}`
  - mean(T1−B2a)=+14.09pp (sd 0.24pp)；mean(T1−B2b)=+18.28pp (sd 0.05pp)。

## 5. 自检与复现（dual-runner 独立复核；详见 `async_dual_runner_check.json`）

- **CUDA 重载 15 ckpt 重跑 test（1000 episodes, seed_base=700000, batch=250）**：15/15 与 `async_dual_runs.json` 及 ckpt 内 `reported_test` 一致，9 项指标 max |Δ| = **5.0e-7**（浮点级）；params 均 12410（B0 trainable 11245）；per-episode 均值与 score 一致（<1e-6）；B0 `moe.param_pad` 为 1165 个 0 且 5 experts×4 张量；Thinker ckpt 仅含 actor+thinker 无 moe；train/test/dev generator seeds 不相交（train 范围 [20261223..20261622]/[20271223..20271622]/[20281223..20281622]；test 700000..700003；dev 800000）。
- **复现必须用 `--device cuda`**：`torch.Generator(device='cpu')`（MT19937）与 `cuda`（Philox）采样流不同，同 seed 也得到不同 episode（实测 seed 700000：CPU g[0,:8]=[3,…] vs CUDA [2,…]）。CPU `eval-ckpt` 会得到不同 test episodes（分数会变，属 RNG 流差异，非模型/ckpt 差异）；`train` 数据亦由 CUDA generator 采样。`eval-ckpt --device cuda` 可逐位复现 `reported_test`。
- 复现命令：`python async_dual.py eval-ckpt --ckpt async_dual_ckpt_<variant>_s<seed>.pt --episodes 1000 --seed-base 700000 --batch-size 250 --device cuda [--out x.json --per-episode]`；`baselines`；`specs`；`pilot`（seed0 5 变体）；`phase1`（15 runs）。Phase 1 完整重跑耗时 178.7s（RTX 5080，含 dev/diag/test）。
- **确定性**：post-fix pilot（seed0，5 变体）与 Phase 1 seed0 的 5 个 score **逐位相同**（max |Δ|=0.0）；pre-detach 旧 pilot 仅 `B1_vs_T1` 符号 gate 失败，其余 7 项 PASS，留档 `async_dual_pilot_pre_detach.*`，不用于结论。
- 训练/评估全程 finite；B1 missed=40、其余 0；stale 结构逐 seed 恰为 T1=48(noguide 8+outdated 40)、B2a=88(16+72)、B2b=128(128+0)、B1=24(24+0)、B0=0。

## 6. 诊断：状态序列 / Depth-History Attention / B1 暂停（`runs[*].diag`）

- 状态序列确实增长：T1/B2a/B2b 每回合 16 轮（历史 keys=0+1+…+15=120）；B1 每回合 5 轮（keys=0+…+4=10）；B0 无状态（0）。每轮 `history.detach()`/`state_k.detach()`，无跨轮 BPTT；`s_k` 仍递推并 append。
- 梯度（probe 64 eps，train 模式，total loss 反向）：T1 三 seed 的 attention 投影梯度范数 wq≈{1.0,0.6,1.5}e-4、wk≈{1.0,0.6,0.8}e-4、wv≈{3.8,7.2,5.1}e-3、wo≈{2.3,5.4,4.0}e-3；B1 wq≈{1.2,0.3,0.2}e-4、wk≈{1.3,0.3,0.2}e-4、wv≈{14.4,23.3,22.2}e-3、wo≈{11.8,15.6,14.0}e-3；B2a/B2b 亦均非零（wq/wk≈2e-4–6.5e-4、wv/wo≈1.8e-3–5.4e-3）。→ Depth/History Attention 参数参与且梯度非零，但 q/k 梯度很小（attention 接近均匀/弱选择）。
- **历史消融**（dev 探针 128 eps，seed 800900；`history=None,state_k=None` 每轮，即无 attention context、无递推）：T1 belief_acc with/without history = s0 .9985/.9961、s1 .9985/.9961、s2 .9995/.9971（+0.2~0.3pp）；T1 score 变化 s0 .8314→.8308、s1 .8305→.8296、s2 .8346→.8353（≤0.08pp，s2 甚至略升）；B2a belief .9990/.9979、.9990/.9974、.9990/.9969，score .6939→.6955、.6899→.6964、.6916→.6965（无历史略升 0.2–0.5pp，噪声级）；B2b belief .9985/.9980、.9990/.9971、.9976/.9956，score 不变（guidance=0）；B1 belief 与 score 完全不变（B1 wq/wk 梯度极小，窗口已足）。
- **诚实判读**：历史/Depth Attention 被实际使用（状态序列增长、梯度流通、history 略提升 belief），但**不是得分主因**：D=8 的 y 窗口已足以唯一确定 g（belief≈.998）。T1 的优势来自异步双向机制（Actor 不停 + belief 只滞后 1 个 block 48/128 ticks，且 stale 时 Actor 学会用当前 y/一致性先验回退，slow=.7605 介于“全错 stale” 与 Bayes 上界 .8125 之间）；B2a 退化来自信息滞后（窗口滞后 8 ticks → belief 总是旧一段，stale 88 ticks），非状态容量；B2b 说明 T→A 缺失时即使 Thinker belief≈.997 也无法帮助 Actor（score≈B0）。
- B1 pause：blocks {3,6,9,12,15}=ticks {24–31,48–55,72–79,96–103,120–127}，pause 期消息 `[onehot(y),0,0]`（无动作/无反馈）；blocks 0,1,2 无 guidance（noguide 24）；blocks 4,5,7,8,10,11,13,14 用 pause 后 belief（当前 g，outdated 0）。

## 7. 实现细节 / 偏差 / 边界（供 summary 参考）

- **逻辑异步 vs wall-clock 并发**：`async_dual.py` 实现并验证的是**逻辑异步**（独立 D-tick 轮次时钟 + 邮箱；Actor 每 tick 用最新 guidance、从不等 Thinker；B1 同步停等）；真实 CUDA stream/线程并发、单 tick 延迟与 H3 由 dual-timer 的 `async_dual_bench.py` 独立测（本报告不判 H3）。训练为监督式离线闭环数据（标签=f,g；Actor 输入无 g、无未来信息），非在线 RL。
- **反馈口径**：`r_slow/surprise` 由 Actor 实际预测计算（非 teacher forcing）并 detach；Thinker belief 监督其窗口所属 g；B1 pause 期无动作故反馈位=0；B2a 消息延迟 8 ticks 且 belief 监督旧窗口 g；B2b 消息/监督正常但 guidance 恒 0；B0 无消息/无 Thinker。
- **B1 三口径**：prereg 周期公式 (K−D)/K=16/24=.6667；绝对 fast cap 88/128=.6875（T=128 仅 5 次 trigger→40 paused ticks，t=0 不暂停按 §2.1）；schedule-aware ideal .6219（前 24 ticks 无 guidance→slow 先验 .5、pause 40 ticks 0）；实测 **.6215±.0017**（逐 seed .6235/.6209/.6202），与 ideal 吻合，gate 用更严的 ≤.6667。
- **B0 公平性**：按 lead 要求从初版 E=8,H0=118（B0 active FLOPs 比 T1 低 ~30%）改为 **E=5,H0=172 + param_pad=1165**：raw 11245+pad 1165=**12410 == T1 精确**；active FLOPs 4371 vs T1 4574.5 = **95.6%（−4.4%，±10% 内）**。top-1 硬路由（forward 仅 gate+1 expert），gate 用 straight-through 训练；param_pad 为未使用零向量（requires_grad=False，不计 FLOPs）。B0 严格 reactive（只吃当前 [f,y]），实测 .6501≈解析 .65（slow .5002，fast 1.0），未越界。
- **FLOPs 口径**：Linear 2·in·out+out；attention 每 key q·k 2·H_S + attn·V 2·H_S = 128 FLOPs/sample/key；elementwise/softmax/LN 不计；FlopCounterMode 对 Actor（T1 1536、B0 4188）与零历史 Thinker（16640）与解析完全一致（见 `async_dual_flops.json.flop_counter_crosscheck`）；attention-over-history 的 FlopCounter 总和不作口径。B1 avg 1998.3/tick（40 ticks 暂停无 Actor 计算，仅 5 轮 Thinker）；B2a/B2b 与 T1 同 compute（4574.5/tick）。
- **BPTT 修复与 hash**：初版未 detach（auditor finding #1，违反 §2.1）→ 已修（`hist=history.detach()`, `prev_in=state_k.detach()`）；同时修 gate 符号（finding #4）与 flops 旧注释（finding #2）；pilot 重跑 PASS。代码 SHA256：正式 pilot 时 `D08D8595…`，当前最终 `FB2EC244D6C2C66D6683FFAB11969DA03C3D54D0DEF38DAC36AFB01D51B917A8`；delta 仅 `_h1_h2` partial 容错、summary 文本、`flop_counter_crosscheck`（仅写 flops.json）——模型/前向/训练/eval 函数未改；post-fix pilot 与 Phase 1（最终 hash）seed0 分数逐位一致（max |Δ|=0.0）证确定性。pre-detach pilot 留档不用于结论。
- **未做/不宣称**：可选 T2_shared_vs_split（时间未做，不宣称）；无 sparse kernel/多出口/CUDA streams 吞吐修补；不宣称真实 LLM/AGI；H3 由 bench 判定（bench 已显示 H3 的 B1-trigger 比值不达标风险，最终以 bench/verify/summary 为准；本文件不修改其结论）。
- 未改 `async_dual_summary.md`、`async_dual_verify.py`、`async_dual_bench*`、`async_dual_prereg.md`（§P 由 lead 回填）；未动 `arch_test`；未 push git。

## 8. 产物清单（dual-runner）

- `async_dual.py`（最终 hash `FB2EC244…`；env/模型/训练/eval/CLI/诊断/ckpt）
- `async_dual_pilot.json` / `.md` / `.log`（post-fix 正式 Phase 0，gate 8/8 PASS）；`async_dual_pilot_ckpt_*_s0.pt`（post-fix）
- `async_dual_pilot_pre_detach.json` / `.md` / `.log` + `async_dual_pilot_pre_detach_ckpt_*_s0.pt`（旧 BPTT 版留档，仅符号 gate FAIL）
- `async_dual_runs.json`（15 runs；meta.partial=false；含 per-episode 8×1000 + diag）；`async_dual_flops.json`（含 FlopCounter 交叉核对）；`async_dual_final.log`；`async_dual_summary_input.md`（本文件）
- `async_dual_ckpt_{B0_reactive,B1_sync_think,B2a_think2act_only,B2b_act2think_only,T1_async_bidir}_s{0,1,2}.pt`（15 个；含 `reported_test`）
- `async_dual_runner_check.json`（dual-runner 自检：CUDA 15/15 重评 max|Δ|=5e-7、结构检查、pilot/Phase1 一致性、诊断汇总、artifact hashes）；`async_dual.log`（= `async_dual_final.log` 别名，便于 prereg §5 文件名）

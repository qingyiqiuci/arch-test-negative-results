# 实验 #4b（分叉出口补强）：LoRA 适配层追平完整副本 + 行动出口的保守门控

> 2026-12-21。对 #4 两个缺陷的修复：(1) 原 `act=v[0]` 太易，100% 饱和、无法测“行动更保守”；(2) bottleneck adapter r16 在 4-hop think 上比 full 低 6–10pp。  
> 本轮：**act = 4-hop 结果的粗分类**（4 类，有真实错误）；新增 **LoRA 适配层**（共享分支层的 qkv/o/fc1/fc2 加每分支低秩增量，rank16）；在 **验证集**上校准 action 置信阈值，看 selective risk–coverage。  
> 设置：trunk=4 层；分支深度 R=6,8（总深度 10,12）；variants=adapter r16 / **lora r16** / full；3 seeds × 1000 步；20k train / 2k val / 3k test；act_mode=think；speak=v[q] 1-hop（8 类）；think=v⁴(q) 4-hop（8 类）；act=digitize(v⁴(q),[2,5,7])（4 类）。toy proxy；不宣称 AGI。

## 0. 一句话

- **LoRA 适配层（rank16）质量追平/略超完整副本**：R6 think **.996 vs full .985**、macro **.998 vs .986**；R8 think **.992 vs .987**、macro **.996 vs .990**；参数只占 full 的 **61% (R6) / 59% (R8)**。→ **#4 的“适配层接近完整副本”判据在本轮被 LoRA 满足**（bottleneck r16 仍差 ~2.6pp think / ~0.9pp macro）。
- **但 FLOPs 不省**：LoRA 方案需 3 个分支各跑共享层 + LoRA 增量，估算 FLOPs 119.7/153.4M vs full 103.8/132.1M（**高 ~15–16%**）；只省参数，不省计算。full 本轮 think 低于上一轮主扫描（.985 vs .995），故“LoRA 略超 full”不能过度解读为严格更优。
- **行动更保守**：在 val 上校准阈值使 selective error ≤ 目标（0.5%/1%/2%）。speak 始终 ~100% 覆盖、0 错误；**action 门控在风险超目标时弃权**：adapter R6 覆盖 **90.3%**@0.5%（err .64%）、**94.2%**@1%（1.09%）、**97.6%**@2%（1.87%）；full R6 覆盖 89.9%/94.7%/97.4%；LoRA R6 因本身 act 错误已仅 0.14%，覆盖 100%（无需弃权）。即**行动出口按风险阈值条件性弃权、高于说话出口的保守性**（操作化定义；非端到端非对称代价训练）。
- 问题仍在：合成查表任务、act 只是 4-hop 粗分类（非真实动作/代价）、只 3 seeds、只 R6/R8、val→test 校准有偏差（如 adapter R6 目标 1% 实测 1.09%）；LoRA FLOPs 更高、未实测 wall-clock；full 本轮表现偏低需再核。

## 1. 变化与对照

- **act_mode**：
  - `v0`（#4 主）：`act=digitize(v[0],[2,5,7])` → 100% 饱和，无法测保守性。
  - `think`（本轮）：`act=digitize(v⁴(q),[2,5,7])` → 4 类；需 4-hop 信息，错误真实存在；act 与 think 相关但输出粒度更粗。
- **LoRA 适配层**：共享分支 Block 权重（qkv/o/fc1/fc2）共享；每分支每层加低秩增量 `B(A(x))·(α/r)`（r=16, α=16；B 初始 0，A Kaiming）；每层每分支 24,576 参数；不改变前向 FLOPs 的量级（但仍有增量矩阵乘法）。
- **action conservative gate**：在 2k val 上用各 task 的 max-softmax 置信阈值扫描，选“val selective error ≤ target 且覆盖率最大”的阈值；在 3k test 上报告 coverage / selective error / threshold；speak 也做同样校准作为对照。targets = 0.5%, 1%, 2%。**未用 test 选阈值**；test 仅评估（val→test 有分布差）。
- 训练：同 #4；三任务 CE 等权；3 seeds；20k train；1000 步。

## 2. 主结果（3 seeds 均值；speak 均 1.000，不列出）

| variant | R | params（vs full） | think | act | macro | FLOPs est (M) | think gap vs full | macro gap |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| adapter r16 | 6 | 1,409,972 (48.4%) | .959 | .972 | .9770 | 106.5 | −2.6pp | −0.94pp |
| **lora r16** | 6 | **1,771,412 (60.8%)** | **.996** | **.999** | **.9982** | 119.7 | **+1.1pp** | **+1.2pp** |
| full | 6 | 2,915,732 (100%) | .985 | .974 | .9864 | 103.8 | — | — |
| adapter r16 | 8 | 1,701,396 (45.9%) | .951 | .968 | .9729 | 135.7 | −3.6pp | −1.7pp |
| **lora r16** | 8 | **2,183,316 (58.9%)** | **.992** | **.996** | **.9959** | 153.4 | **+0.5pp** | **+0.6pp** |
| full | 8 | 3,709,076 (100%) | .987 | .983 | .9901 | 132.1 | — | — |

- **LoRA 达标**：R6/R8 的 think、act、macro 都达到或略超 full；参数节省 **39–41%**。R6 think 均值 .996（每 seed .998/.998/.992）vs full .985（.986/.996/.974）；R8 .992 vs .987。LoRA 的 seed 方差也小（macro ±.0017 @R6）。
- **bottleneck adapter r16 仍不足**：think 差 full 2.6pp（R6）/3.6pp（R8），macro 差 ~0.9/1.7pp；比 #4 主扫描的 6–10pp 小（本轮 act=think 辅助更难、可能有正则/多任务收益），但仍未“接近”。
- **full 本轮偏低**：full R6 think .985 / R8 .987，低于 #4 主扫描（.995/.994，act=v0）；可能 act=think 更难/任务冲突或 seed 方差；因此“LoRA 略超 full”应谨慎——能说的是 **LoRA 达到与 full 同档**，不能说严格更好。
- **FLOPs**：LoRA 与 adapter 一样，3 分支各自跑共享层+增量，估算 119.7/153.4M > full 103.8/132.1M（+15–16%）；**只省参数不省 FLOPs**（与 #4 主结论一致）；未实测 wall-clock。

## 3. 行动保守性（selective risk–coverage；3 seeds 均值，3k test）

| variant R | full act acc | target 0.5%: act cov / err | target 1%: act cov / err | target 2%: act cov / err | speak cov / err（所有 target） |
|---|---:|---|---|---|---|
| adapter R6 | .9717 | .903 / **.0064** | .942 / **.0109** | .976 / **.0187** | .999 / .000 |
| adapter R8 | .9680 | .854 / **.0033** | .907 / **.0072** | .960 / **.0184** | .999 / .000 |
| **lora R6** | .9986 | 1.000 / **.0014** | 1.000 / .0014 | 1.000 / .0014 | .999 / .000 |
| lora R8 | .9959 | .993 / **.0024** | .997 / .0034 | .999 / .0038 | .999 / .000 |
| full R6 | .9740 | .899 / **.0051** | .947 / **.0108** | .974 / **.0168** | .999 / .000 |
| full R8 | .9834 | .940 / **.0048** | .973 / .0086 | .990 / .0124 | 1.000 / .000 |

- **speak**：1-hop 太易，几乎 100% 覆盖且 0 错误；验证阈值≈.995–.998。
- **action**：当 full act error 高于风险目标时，门控 abstain，把错误从 2.6–3.2% 压到 0.5–1.9%，代价是覆盖 85–98%；即**行动出口更保守（宁可不行动）**。  
  - adapter R6：full err 2.83% → target 0.5% 覆盖 90.3% err 0.64%；1% → 94.2% / 1.09%；2% → 97.6% / 1.87%。  
  - full R6：full err 2.60% → 89.9% / 0.51%；94.7% / 1.08%；97.4% / 1.68%。  
  - **LoRA R6**：act 本身错误只有 0.14%（< 0.5% 目标）→ 覆盖 100% 也无需弃权（阈值 .507）；说明保守门控是“风险触发”，若模型已足够可靠就不牺牲覆盖。  
  - lora R8：target 0.5% 覆盖 99.3% err 0.24%（略低于目标）；1% 99.7% / 0.34%；2% 99.9% / 0.38%。  
- **校准偏差**：用 val 选的阈值在 test 上 selective error 有时略超目标（adapter R6 1%→1.09%、2%→1.87%；full R6 2%→1.68%）——val/test 分布差 + 阈值选择乐观；需校准温度/用更大队列。 
- **操作化说明**：“行动更保守”在本轮 = **在验证集风险约束下允许 action 弃权**；speak 没有弃权需求（100% 覆盖、0 错）。不是训练出 \“更保守的 action loss\”，也没测非对称行动代价（错行动 −5 vs 正确 +1）；这是下一轮 #4c 的事。act 是 4-hop 值的粗分类，不是真实动作策略。

## 4. 三问

1. **旋钮**：分支适配形式（bottleneck r16 / **LoRA-on-qkv-o-fc1-fc2 r16** / full copy）、分支深度 R=6/8、action 置信阈值（val 风险校准）。
2. **真省算力？** **只省参数（LoRA ~59–61% full），不省 FLOPs（估算反高 ~15–16%）**；LoRA 需每分支跑共享层 + 增量，full 是 3 份副本；shared-only 才省计算但 quality 低。未实测 wall-clock。→ 适配层是“**省参数/可能省显存**”而非“省 FLOPs”。
3. **下游信息**：LoRA 把 4-hop think 信息基本完全保住（.992–.996 vs full .985–.987）；easy speak 100%；action 粗分类 .996–.999。bottleneck r16 丢 2.6–3.6pp think；行动门控以覆盖换 selective error，属保守性权衡。

## 5. 限制与下一步（#4c 可回访）

- 合成 8 项查表；act=4-hop 粗分类，非真实动作/非对称代价；speak/think/act 高度相关；3 seeds、只 R6/R8、1000 步；未测 R4/R5/R7；LoRA 只 rank16；full 本轮偏低需复测（更长步/多 seeds/不同 act 权重）。
- **未训练非对称 action loss / abstain 类别**；门控是 post-hoc 阈值；val→test 有校准偏差；未测 ECE/温度缩放；未测多动作代价下的 expected utility。
- FLOPs 为解析估算；未实测 wall-clock；未测 LoRA 在真实模型/长序列；未测 per-branch LayerNorm、LoRA rank8/32、adapter+LoRA 组合；未测异步/并行推理。
- 下一步优先级：**#7b**（组内有异 prompt GRPO/多 seed）或 **#6b**（真 JEPA 预测目标/perceiver 长训练）或 **#5c**（batched active/compile wall-clock）；#4c 可选：LoRA rank/位置消融 + 非对称 action loss + 校准温度。

## 6. 文件

- 脚本：`arch_test/fork_exits.py`（新增 `lora` 变体、`act_mode=think`、`selective_gates`）
- 原始：`arch_test/fork_act_runs.json`、`arch_test/fork_act.log`
- 聚合：`arch_test/fork_act_summary.json`
- smoke：`fork_lora_smoke_runs.json` / `_summary.json` / `.log`
- 前序：`fork_exits.md`（#4 主）、`fork_exits_runs.json`、`fork_exits_summary.json`
- 计划：`arch_test/VALIDATION_PLAN.md`

---

## 7. Round 24 补测（#4d/#4c，2026-12-22）——此前两个“未测”已有数据

> 详细见 [`fork_async.md`](fork_async.md)、`fork_async_bench*.json/log`、`fork_action_cost.json/log`。以下只摘要并修正旧结论边界。

- **异步/并行 wall-clock 已测（#4d）**：重训 LoRA r16/full（R=6/8×3 seeds，同 #4b 配方；full R6 macro .9916、LoRA R6 .9995；full R8 .9967、LoRA R8 .9983）。单卡 RTX 5080、B=1/32/128/512，interleaved 5 轮。
  - **CUDA streams 异步/并行分支无加速、无更早首输出**：相对串行 LoRA，总延迟 0.96–1.12×、TFO 0.96–1.14×、TTA 0.93–1.05×；预注册 ≤0.90×/≤0.70× 均未达到。
  - **同步 batch-3 向量化 LoRA 分支（`lora_batched`）更快**：相对串行 LoRA 0.46–0.50×（B≤128，约 2×）与 0.84–0.86×（B=512）；相对**当前串行 full 基线**，B=1/32/128 为 0.77–0.905×（快 10–23%），**B=512 反过来慢 ~1.39–1.40×**。输出与串行 LoRA max diff ≤1.2×10⁻⁵，质量同档。
  - **修正**：不能再写“LoRA 只省参数、不省时间”。准确说法：**本实现/本 toy/单卡/B≤128 下，批量向量化三分支可带来真实 wall-clock 改善；但不是 FLOPs 变少、不是异步 streams 的功劳；full 只跑了原串行实现（未做 grouped/batched 优化），大 batch 下 full 更快；不能外推到真实 LLM。**
- **行动校准/ECE/期望代价（#4c）**：温度缩放把 act ECE 从 full .0070→.0041、LoRA .0010→.0003。在正确=0、错行动=5、弃权=1 下，full 的 Bayes 阈值/校准阈值/学习弃权门控期望代价为 .0657/.0637/.0794（门控覆盖 100%，未超简单阈值；LoRA 错误率极低、期望代价均近 0）。门控仅在冻结 backbone 上训练；**未做 backbone 全参/LoRA 的非对称 action loss 微调**，真实动作/非对称代价未测。旧“仅 post-hoc 阈值”的限定仍部分成立（已补温度/ECE/期望代价与轻量弃权头）。

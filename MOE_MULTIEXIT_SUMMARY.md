# MoE 宽度 × 共享主干多出口（说/行动/继续思考）× 异步 —— 验证总结（Lead 整合）

> 2026-12-23 19:07–20:20（Asia/Shanghai）。用户要求验证的设想：**MoE 提供宽度，共享主干分出说话/行动/继续思考出口，服务“推理更便宜 + 异步执行”**。
> 本实验是新预注册（`moe_multiexit_prereg.md` 19:27，先于 pilot/final），toy proxy，不宣称真实 LLM/AGI。原始报告：`moe_multiexit.md`（质量/FLOPs/H1–H3）、`moe_multiexit_bench.md`（墙钟/异步）；核验：`moe_multiexit_verify.*`、`moe_multiexit_bench.*`。

## 0. 一句话结论

**组合能跑通，而且有可复现的正面信号，但不是“MoE 全面更优 + 多出口无损 + 异步加速”**：

1. **MoE 宽度：条件性正结果**。`moe1_het`（E=4 稀疏 top-1，全部 12 个共享 block；4.32M 参数）相对同 active FLOPs 的 `dense_het`（1.94M，100.3M）：**think@8 +0.99pp、macro +0.50pp（3/3 seeds 方向）**；相对参数匹配的 `densewide_het`（4.65M、240.1M）：**macro +0.73pp、think +1.19pp，而 active FLOPs 仅 41.9%**。但 **`dense_hom`（2.18M、158M）macro .9645 仍高于 `moe1_het` .9589**；**同深度 `moe1_hom` .9642 ≈ `dense_hom` .9645（MoE 无增益）**；top-2 只 +0.14pp macro 却 +42% active FLOPs。→ **MoE 的收益只在“异构多出口”设置里出现，且幅度小、不显著（3 seeds 描述性）**。
2. **多出口：有代价的 trade-off**。`het` 相对 `hom`：full-forward FLOPs **0.635×（−36.5%）**，speak 2 层/act 4 层/think 8 层；代价是 **act@4 −1.50pp（MoE）/ −1.94pp（dense）、macro −0.53pp / −1.06pp**；think 在 MoE 下几乎无损（−0.11pp）。**不是“无损早退”**。
3. **继续思考（自适应 think）：条件性正结果**。think@4 置信度 ≥τ 就停在 depth4，否则继续到 depth8；val 选 τ 后 test **stop 92.9%**、gated think **.9313 vs think@8 .9352（−0.39pp 均值）**；per-seed −0.77/−0.60/+0.20pp（最大 −0.77pp）；think-only FLOPs **0.674×**、gated full **79.1M（0.786×）**。固定 τ=.9 更稳：stop .864、gated .9343（−0.09pp）。**均值层面成立、逐 seed 有波动；不是严格无损**。
4. **异步：真正的 CUDA stream 并发没有收益；收益是“首输出/行动更早”，不是总吞吐**。干净独占 bench：stream R5 **B=1/32/128 全部无增益**；`het_fused_batch`（同步跨 branch 融合 batch）相对 `hom_batched`：**T_speak 0.47×、T_act 0.64–0.68×、T_all ~1.00×、wall 0.98–1.02×**（B=1/32/128）；即“边想边说/行动”可以让 speak/action 提前约一半时间就绪，但**总完成时间/吞吐与同深度同步整批基本持平**。工具延迟重叠只是**解析模拟**（非真实工具）。
5. **“推理更便宜”**：**FLOPs 账本上成立**（moe1_het 100.6M vs dense_hom 158M / densewide 240M）；**墙钟上不成立**：naive 稀疏 MoE（Python 逐 expert）`het_fused_batch` B1 16.99ms vs dense_het 7.98ms → **慢 2.13×**（FLOPs 相同），训练也慢 ~3.2×（161s vs 50s）。**没有 fused sparse kernel 之前，MoE 不省墙钟**。

## 1. 实验设计（H=7 冻结）

- **任务**：8-key 表 + 18-token 查询；`speak=v[q]`（8 类）；`think=v^7(q)`（7-hop，8 类）；`act=digitize(think,[2,5,7])`（4 类）。train 24k seed101 / test 3k seed202 / val 2k seed303；**H=7**（pilot 见 §2）。
- **模型**：trunk 4 + shared branch 栈 8 = 12 个共享 block；branch 共享 base + 每 branch LoRA r16；多出口：
  - `speak` @ branch depth **2**；`act` @ depth **4**；`think` @ depth **8**；另 `think@4` 中间头（aux CE 0.5）用于继续思考 gate。
  - `het=[2,8,4]`（按 [speak,think,act]），`hom=[8,8,8]`。
  - MoE：**稀疏 top-1/top-2，E=4，每 expert d_ff=256**；只对路由 token 跑 expert（非旧 TopKMoE 全专家）；router aux 0.02；densewide：所有 block d_ff=1024。
- **训练**：1000 步，bs256，AdamW lr1.5e-3 cosine→1e-4，warmup100，wd.01；loss = CE_speak@2 + CE_act@4 + CE_think@8 + 0.5 CE_think@4 + 0.02 aux（MoE）。3 seeds；6 变体 ×3 =18 runs。
- **Pilot/H 选择**：dense_het H7/8/9/10 think = .9303/.9313/.9517/.9483（H5 sanity .9970，对照 F4 .9927）；均未进入预设 [.65,.92]，且非单调（H9/10 更高）。按明确 fallback（dense think 最低/headroom 最大）取 **H=7**；**不按 MoE 结果挑 H**（MoE1 H7 .9320 略高、H8 .9297 略低，近 tie）。→ 这是预注册规则外的 fallback，已披露。

## 2. 质量 / 参数 / FLOPs（3 seeds mean±sd）

| variant | params | active full FLOPs/seq | think@8 | think@4 | act@4 | speak@2 | macro4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_het` | 1.94M | 100.3M | .9253±.0111 | .9108±.0049 | .9364±.0032 | 1.0000 | .9539±.0047 |
| `densewide_het` | 4.65M | 240.1M | .9233±.0018 | .9049±.0059 | .9316±.0059 | 1.0000 | .9516±.0022 |
| **`moe1_het` ★** | 4.32M | **100.6M** | **.9352±.0032** | .9228±.0077 | .9413±.0046 | 1.0000 | **.9589±.0009** |
| `moe2_het` | 4.32M | 143.1M | .9349±.0059 | .9241±.0089 | .9460±.0038 | 1.0000 | .9603±.0032 |
| `dense_hom` | 2.18M | 158.0M |**.9376±.0071** | .9061±.0078 | .9559±.0053 | 1.0000 | **.9645±.0041** |
| `moe1_hom` | 4.56M | 158.5M | .9363±.0127 | .9064±.0149 | .9563±.0079 | 1.0000 | .9642±.0068 |

（逐 seed、FLOPs 分解、gate/route 细节见 `moe_multiexit.md` §3；`moe1` usage [.242,.230,.268,.259]，usage_max .299，entropy 1.371≈max 1.386 → **路由健康、无塌缩**。）

### H1 MoE 宽度 —— 条件性正结果
- **同 active FLOPs（100.6 vs 100.3M）**：`moe1_het` vs `dense_het`：think **+0.99pp**、macro **+0.50pp**、act +0.49pp、think4 +1.20pp；**3/3 seeds** think 与 macro 均高于 dense（macro +.28/+1.13/+.07pp；s2 仅 +.07pp）。参数 2.23×。
- **参数匹配（4.32M vs 4.65M）**：`moe1_het` vs `densewide_het`：think **+1.19pp**、macro **+0.73pp**、act +0.97pp；**active FLOPs 仅 41.9%**；3/3 seeds 全部高于 densewide 任一 seed。
- **dense 加宽本身无效**：`densewide_het` 比 `dense_het` 多 2.4× 参数/FLOPs，think −0.20pp、macro −0.23pp（噪声内）→ 不是“宽度一定更好”，是 **稀疏 MoE 在这个异构多出口设置里兑现了宽度**。
- **同深度 MoE 无增益**：`moe1_hom` vs `dense_hom`：macro −0.03pp / think −0.13pp（打平），参数 2.09×、FLOPs 同。→ **MoE 的好处不是普遍能力，而是与异构多出口/aux think@4 训练的组合效应**，可能是 seed 噪声（无显著性检验）。
- **top-2 不值得**：`moe2_het` vs `moe1_het`：macro +0.14pp（2/3 seeds 正向）、think −0.03pp，active +42%；无实质增益。
- **训练墙钟**：moe1 150–176s/run vs dense 42–50s（~3.2×）——稀疏 Python 开销 + 2.23× 参数；仅附注。

### H2 多出口（het vs hom）—— 有代价的 cost/quality trade-off
- `moe1_het` vs `moe1_hom`：think **−0.11pp**（几乎无损）、act **−1.50pp**、macro **−0.53pp**；full FLOPs **0.635×（100.6 vs 158.5M）**；speak_only 31.1M（0.20× hom full）、act_only 42.6M（0.27×）、think8_only 65.9M（0.42×）。
- `dense_het` vs `dense_hom`：think −1.22pp、act −1.94pp、macro −1.06pp，FLOPs 0.635×。→ **MoE 下多出口质量代价更小（−0.53 vs −1.06pp macro）**，但**不是无损**；行动头（depth4）损失最大。

### H3 自适应“继续思考”gate —— 条件性正结果
- 规则：think@4 置信度 ≥τ → 停 depth4；否则继续 depth8；val 选 τ 满足 val gated ≥ val think8 −0.5pp、最大化 stop。
- `moe1_het`：**test stop .929±.032**；gated think **.9313±.0033** vs think8 .9352 → **−0.39pp（均值）**；逐 seed −0.77/−0.60/+0.20pp；mean think 深度 4.28/8；think-only FLOPs **0.674×**；gated full **79.1M（0.786×，−21.4%）**。
- `moe2_het`：stop .947、gated .9317（−0.32pp）、full .784×；`dense_het`：stop .909、gated .9233（−0.20pp）、full .791×；`densewide_het`：stop .893、gated .9194（−0.39pp）、full .796×。
- 固定 τ=.9：`moe1_het` stop .864、gated .9343（−0.09pp）；`moe2` stop .865、gated .9349（0.00pp）；`dense_het` stop .837、gated .9257（+0.04pp）→ 固定阈值更稳。
- 边界：hom 的 think@4 只是 aux 头，**不是真早退**（数字仅诊断）；val 只约束 val，test per-seed 最大 −0.80pp；**不是“无损”**；若 H 更大使 think@4 接近 chance 则无早期可退（本实验 H=7 不属此情形）。

## 3. 墙钟 / 异步（干净独占 bench；3 seeds；`moe_multiexit_bench.md`）

> 重跑 20:07–20:10；`shared_gpu=False`、`other_work=none`、无其他 python；B=1 每轮 32 seqs、B=32 1024、B=128 2048；5 轮 interleaved 中位数。正确性：staged/fused/stream 对 serial max|Δ|≤7.6e-6、argmax 1.0（全部 PASS）。

### 3.1 真异步 / 并发
- **CUDA stream 三支并行：无收益**。`het_stream` 对 `het_serial` 比值：B1 wall 1.00×/T_all 1.00×；B32 1.01×/1.04×；B128 .99×/1.01×；R5（任一项≤0.90×）**B1/B32/B128 全部 no gain**。`dense_het_stream` 同样全无（R5 全 no gain）。→ **单卡小 kernel 上“真异步并发”没有可测总加速**（与 F4 旧结论一致）。

### 3.2 异构多出口 + 同步融合（`het_fused_batch`；同步、非异步）
| B | moe1_het het_fused vs hom_batched（ms/seq） | wall | T_speak | T_act | T_all |
|---:|---|---:|---:|---:|---:|
| 1 | 16.99 vs 17.28 | **0.98×** | **0.47×**（9.01 vs 19.22ms） | **0.64×**（12.37 vs 19.23ms） | 1.00× |
| 32 | 0.554 vs 0.585 | 1.06× | 0.48× | 0.66× | ~1.0× |
| 128 | 0.1425 vs 0.1377 | 0.97× | 0.49× | 0.68× | ~1.0× |

- **相对同 ckpt `het_serial`**：`het_fused_batch` wall **0.67×**（B1 16.99 vs 25.41；B32 .67×；B128 .67×），T_all 0.68×，T_act 0.80×；T_speak ≈1.00×（serial 本来就先做 speak）。
- **相对 `hom_batched`（全深度同步整批）**：**T_speak 0.47–0.49×、T_act 0.64–0.68×、T_all ~1.00×、wall 0.95–1.03×** → **首输出/行动确实提前，但总吞吐基本持平**。原因是多出口一侧有 stage 内 batch 变小/固定开销，抵消了 FLOPs 节省。
- 行动窗口（B1 `het_fused`）：T_think − T_act ≈ **6.9ms**（12.37→19.25ms）；B32 ≈ 7.0ms；B128 ≈ 6.2ms → **行动可在 think 完成前就绪**（但真实工具未执行）。
- 工具延迟模拟（**仅解析，非真实工具**，B1 L=5ms）：`het_fused` overlap 19.25 vs no-overlap 36.62ms（−47.4%）；L=20ms 时 overlap 32.37 vs 56.62ms（−42.8%）。只说明“若工具耗时 L，行动提前可与之重叠”的潜在收益，**不是实测工具**。
- `staged_seq`（逐 branch 顺序，无融合）无早输出/吞吐收益：B1 T_speak 1.00×、T_act 1.20×、wall .99×；与 F4 一致。

### 3.3 MoE 的墙钟代价
- 干净 B1 `het_fused_batch`：**moe1_het 16.99ms vs dense_het 7.98ms → MoE 慢 2.13×**（FLOPs 100.6 vs 100.3M，相同；dense_het macro .9539 vs moe1 .9589，MoE +0.5pp 换 2.13× 墙钟）。
- B32：.554 vs .244ms → 2.27×；B128：.1425 vs .0567ms → 2.51×。
- 结论：**naive 稀疏 MoE 的 wall-clock 明显慢于 dense；FLOPs 账本优势在当前 Python 实现下不能兑现为墙钟优势**。需要 fused/grouped expert kernel 才能谈“推理更便宜”。

## 4. 对用户三个目标的判定

| 目标 | 判定 | 依据 |
|---|---|---|
| **MoE 提供宽度** | **条件性成立（弱正）** | moe1_het 比 dense_het +0.50pp macro/+0.99pp think（同 active FLOPs，3/3 方向）；比 densewide +0.73pp/+1.19pp（active 41.9%）；但 dense_hom 参数更低且更好，同深度 MoE 无增益；无显著性；+2.23× 参数；naive wall 2.1× 慢。 |
| **共享主干多出口（说/行动/继续思考）** | **成立但非无损** | 3 出口 + 自适应 think：full FLOPs −36.5%（100.6 vs 158.5M）；act −1.50pp、macro −0.53pp；think −0.11pp；继续思考 gate 均值 −0.39pp、stop 92.9%、full FLOPs −21.4%；逐 seed −0.77pp。 |
| **异步执行** | **部分成立：只提前首输出/行动，不是总吞吐** | 真 stream 并发全无增益；同步 fused 相对 hom：T_speak 0.47×、T_act 0.64–0.68×，但 T_all ~1.00×、wall 0.95–1.03×；行动窗口 ~6.9ms；工具重叠仅模拟。 |
| **推理更便宜** | **FLOPs 是，墙钟否** | FLOPs 100.6M vs dense_hom 158M / densewide 240M；但 naive sparse MoE wall 比 dense 慢 2.13×；训练慢 3.2×。 |

**一句话**：**组合架构本身在受控 toy 上可行，并且 `moe1_het` 是“异构多出口”里最好的质量/成本点；自适应继续思考有均值级正收益；首输出/行动可提前约一半时间。但“MoE 全面更优”不成立（同深度无增益、dense_hom 更强、top2 无实质增益、参数/训练/墙钟代价真实）；“多出口无损”不成立（act −1.5pp、macro −0.53pp）；“异步加速总吞吐”不成立（真 stream 无收益、总 wall ≈ hom_batched）；“推理更便宜”目前只在 FLOPs 账本上成立，墙钟上被 naive sparse MoE 的成本吃掉——需要 fused sparse kernel 才可能兑现。**

## 5. 边界 / 未验证

- 单一 toy 任务（8-key 表、H=7、18 tokens）、单一 H（pilot fallback；H7/8 仅差 0.1pp、H9/10 反而更容易）、d=128、1000 步、3 seeds、无显著性检验；非真实 LLM/多模态/AGI。
- 单卡 RTX 5080、进程内同批计时；不是 serving/多请求流水/多卡；`stream` 的负结果只针对本实现/本规模。
- 工具延迟重叠是**解析模拟**，没有真实 tool call/副作用/状态改变；`act` 只是 think 值的 4 类粗化，不是真实动作；action 错误率/AUC 未做门控校准（旧 #4 gateft10 负结果仍适用，不能直接搬来）。
- 没有真实 KV-cache 自回归长生成；没有真实 MoE kernel/compile/量级扩展；只测 E=4/top1-2、aux .02、一轮超参。
- 没有测试“行动结果反馈回 trunk 再想”的闭环；没有测试多轮异步调度/取消/抢占；没有测试 action 与 think 共享/独立 KV cache。

## 6. 文件

- 预注册：`moe_multiexit_prereg.md`（19:27；§P pilot+H=7 fallback）
- 质量/FLOPs：`moe_multiexit.md`、`moe_multiexit_runs.json`（18）、`moe_multiexit_summary.json`、`moe_multiexit_flops.json`、`moe_multiexit.py`、`moe_multiexit_verify.py/.json/.log`（47/47）；`moe_multiexit_bench_verify.py/.json`（30/30）
- 墙钟/异步：`moe_multiexit_bench.py`、`moe_multiexit_bench.json`、`moe_multiexit_bench.md`、`moe_multiexit_bench.log`（独占重跑 20:07–20:10；`shared_gpu=False`）
- ckpt：`moe_me_ckpt_{variant}_s{0,1,2}.pt`（6 变体×3 seeds；`.pt` 不入库）
- 旧相关：`fork_exits.md`、`fork_async.md`、`loop_routing.md`、`loop_more2.md`

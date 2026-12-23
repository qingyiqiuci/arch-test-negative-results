# `skill_kv_distill_bench` — 独占 GPU 推理墙钟 / 显存 / KV-cache 基准（H3）

> 生成：2026-12-23T22:48:33.064+08:00；脚本：`skill_kv_distill_bench.py`；formal=True；**shared_gpu=True**；formal_result=False；H3=**FAIL**。
>
> **ERROR / ABORT**：`RuntimeError: The expanded size of the tensor (4) must match the existing size (8) at non-singleton dimension 0.  Target sizes: [4, -1, -1, -1].  Tensor sizes: [8, 2, 621, 64]`
>
> 本文件是中止记录（`*_ABORT_shared.*` 或错误日志），**不是正式结果**。

## 0. 结论（H3，预注册口径）

- **H3 = `FAIL`**（formal=True，shared_gpu=True，error=RuntimeError: The expanded size of the tensor (4) must match the existing size (8) at non-singleton dimension 0.  Target sizes: [4, -1, -1, -1].  Tensor sizes: [8, 2, 621, 64]）。
- 判据（prereg §0/§5，未改阈值）：cold per-request 下 Teacher/Student 的 **TTFT 加速 ≥1.2× 且总生成墙钟加速 ≥1.2×**（B=1 与 B=8 均满足；3 seeds mean，逐 seed 报）；Student 峰值 KV bytes 与峰值总显存 < Teacher；`shared_gpu=False`。warm KV 与 Base 只报告、不参与 H3。
- 未满足的判据：`B1_cold_ttft_ratio_ge_1.2`, `B1_cold_total_ratio_ge_1.2`, `shared_gpu_false`, `no_error`

| 口径 | 指标 | 阈值 | 实测 | 逐 seed / 证据 | 判定 |
|---|---|---|---|---|---|
| B=1 | cold TTFT | ≥1.2× | 0.951× | s0=0.983×, s1=0.928×, s2=0.942× | **FAIL** |
| B=1 | cold 总墙钟 total wall | ≥1.2× | 0.961× | s0=0.997×, s1=0.925×, s2=0.961× | **FAIL** |
| B=1 | Student 峰值 KV bytes < Teacher | strict < | T=7,876,608 B, S mean=577,536 B | ratio T/S=13.638× | PASS |
| B=1 | Student 峰值总显存 < Teacher | strict < | T=1,032.0 MiB, S mean=961.5 MiB | Δ=70.5 MiB | PASS |
| B=8 | cold TTFT | ≥1.2× | 5.725× | s0=5.681×, s1=5.744×, s2=5.751× | PASS |
| B=8 | cold 总墙钟 total wall | ≥1.2× | 2.373× | s0=2.361×, s1=2.364×, s2=2.393× | PASS |
| B=8 | Student 峰值 KV bytes < Teacher | strict < | T=63,012,864 B, S mean=4,620,288 B | ratio T/S=13.638× | PASS |
| B=8 | Student 峰值总显存 < Teacher | strict < | T=1,535.5 MiB, S mean=977.4 MiB | Δ=558.1 MiB | PASS |
| — | 独占 GPU（`shared_gpu=False`） | required | shared_gpu=True | other python=none; gpu competitors=[None] | **FAIL** |

- 如实记录：H3=FAIL（真实倍率见上表与 §2–§4）；未修改预注册阈值，不因结果挑选 seed/口径。

- **解读（真实倍率）**：cold B=1: TTFT Teacher/Student=0.951×, total=0.961×；B=8: TTFT Teacher/Student=5.725×, total=2.373×。warm（次级，非判据）：B=1: TTFT=0.838×, total=0.932×；B=8: TTFT=5.725×, total=2.373×。
- **为什么 B=1 与 B=8 差异大**：B=1 时单请求 prefill 被固定的 launch/H2D/sync/Python 开销主导（本实现 ~19 ms；44-token 与 682-token prefill 的 TTFT 都落在此开销附近），且 Student_merged 与 Teacher 输出 token 数相同（`Answer: X` + EOS，见 §3/§6）→ B=1 的 TTFT 与 total 几乎没有差异；B=8 时 682-token×8 的 prefill 计算量（~130–150 ms）不再被固定开销掩盖，TTFT 倍率 ~5–7×，total 倍率 ~2–3×（受 4-token decode 常数项压缩）。显存/KV 收益则在 B=1 与 B=8 都成立（Teacher 的 Skill KV 使 KV bytes ~14.6×、峰值 allocated 更高）。这是本实现/本模型/本样本下的真实测量结果；不改变预注册阈值，也不把 B=8 达标当作 B=1 达标。

## 1. 口径与边界定义

- **请求**：B=1 时 1 条 query = 1 个请求；B=8 时 1 批 ≤8 条 query = 1 个请求（batch 内所有行都到 EOS 或上限才结束；先结束的行继续喂 pad 并被忽略）。
- **计时边界**：`t0 = perf_counter()` 在 **prompt 构造 / tokenize 之前**；`t_first = perf_counter()` 在首 token 已可用（prefill forward + argmax + `torch.cuda.synchronize()`）之后；`t_end` 在末 token（EOS 含在内，或 `max_new_tokens`）可用之后。`ttft_ms=(t_first-t0)*1000`，`total_ms=(t_end-t0)*1000`。主机墙钟含 prompt 构造/tokenize、H2D、CUDA launch、同步；CUDA event 另给 GPU-only 对照（`gpu_prefill_first_ms` / `gpu_decode_ms` / `gpu_total_ms`）。
- **greedy**（`argmax`，`do_sample=False`），`max_new_tokens=32`，`EOS=151645 (<|im_end|>)`，`PAD=151643 (<|endoftext|>)`，left padding；与 runner `evaluate_model` 的 `sk.EOS/sk.PAD` 与 `add_special_tokens=False` 一致。`n_generated_tokens` 含 EOS；`n_output_tokens` 不含 EOS；`n_generated_tokens=max_new_tokens`（=32）表示截断（`finish_reason=max_new_tokens`）。
- **cold per-request（H3 主口径）**：Teacher 每个请求重新 prefill 完整 `[Skill prefix + question]`（不跨请求复用 Skill KV，每次新建 DynamicCache）；Student/Base 只 prefill 自己的 `[system 指令 + question]`。
- **warm KV（次级，必报，不参与 H3）**：Teacher 的 Skill prefix 预填充一次（单列成本 `warm_skill_prefill`，不计入 per-query）；每个请求只 prefill question suffix 并复用 Skill KV（对缓存的 Skill KV 做 clone/expand 后追加 suffix；clone 时间计入 TTFT 并在 `warm_kv_prepare_ms` 单列）。Student/Base 无 Skill KV，warm 路径与 cold 完全相同，故 warm 比值复用其 cold 实测（同模型/同样本/同轮次）。
- **聚合口径**：每轮（round）先对轮内请求取 mean；primary = 各 measured round mean 的 **中位数**（`*_median_rounds`）；同时给 mean±sd across rounds、全部请求合并中位数。H3 比值 = Teacher 中位数 / Student 中位数，逐 seed 后取 3 seed 算术平均（`mean_of_per_seed_ratios`；另报 `ratio_of_means` 对照）。
- **显存口径**：`torch_peak_allocated_measured`/`reserved` = measured rounds 期间 `torch.cuda.max_memory_allocated/reserved`（每 group 只驻留本组模型，测前 reset，测后读取；含权重+KV+激活+logits）。`nvidia_smi_peak_used` = warmup/memory pass（覆盖前 `warmup_queries`=0 条 query：B=1 逐条、B=8 按 8 条一批；正式为 16 条）期间以 ~0.08–0.1 s 周期采样的 `nvidia-smi memory.used` 峰值；`delta = peak − idle baseline`（本进程任何 CUDA 之前的桌面占用）。`torch_peak_alloc_delta_vs_after_load` = 峰值 − 加载后 allocated（≈ 额外 KV+激活）。
- **KV 口径**：DynamicCache 实测 = Σ_layers (K.nbytes + V.nbytes)；理论 = `2(K,V) × layers × kv_heads × head_dim × itemsize(2B) × seq_tokens × batch`；无填充理论按真实 token 数，padded-batch 理论按 cache 张量实际长度。逐 token 理论 = **12288 bytes**（layers=24, kv_heads=2, head_dim=64, bf16）。
- **样本**：固定样本 = first 16 rows of load_test_questions() (fixed order)（16 条，ids: `bbh-boolean_expressions-150, bbh-boolean_expressions-151, bbh-boolean_expressions-152, bbh-boolean_expressions-153, bbh-boolean_expressions-154, bbh-boolean_expressions-155, bbh-boolean_expressions-156, bbh-boolean_expressions-157, bbh-boolean_expressions-158, bbh-boolean_expressions-159, bbh-boolean_expressions-160, bbh-boolean_expressions-161, bbh-boolean_expressions-162, bbh-boolean_expressions-163, bbh-boolean_expressions-164, bbh-boolean_expressions-165`；B=1 用前 16 条；B=8 用前 16 条，同一固定顺序、同一批题；不按结果换样本）；warmup 不进入统计。全部组同 prompt 构造/同 greedy/同判分（BBH: sk.bbh_extract(name,text) -> sk.bbh_norm == sk.bbh_norm(gold); has_answer = extractable; no #### required）。
- **不打印 token**：日志只输出长度/时延/哈希；生成文本与 token id 仅存于 JSON 的 `runs`（每配置最后一轮）供正确性核对。

## 2. 配置与环境

- task=`BBH:boolean_expressions`；model=`E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct`（bf16, CUDA）；Skill `skill_version=v2`，`skill_tokens(config)=594.0`，本 bench 实测 `skill_tokens = len(teacher_ids)-len(base_ids) = [594]`（min=594, max=594）；Skill 前缀 **S=621 tokens**（system 指令 + Skill 多轮示范 + 模板，截至最后一个 assistant demo turn 的 `<|im_end|>\n`，所有 query 相同=True）；Teacher prompt = S+Q（Q=question suffix），Base/Student prompt=system 指令+question+模板。
- judge=BBH: sk.bbh_extract(name,text) -> sk.bbh_norm == sk.bbh_norm(gold); has_answer = extractable; no #### required；样例题面/答案在 JSON `data.rows`（此处不重复）。
- seeds=[0, 1, 2]；batch_sizes=[1, 8]；modes=['cold', 'warm']；cold rounds=25；warm rounds=25；warmup：B=1 前 4 条 query、B=8 首批 8 条；max_new_tokens=32。
- 运行顺序（每 (mode,B) 独立块，块间释放模型并 `empty_cache`，只驻留本组模型）：cold 组序 `['Base', 'Teacher_KV', 'Student_merged_s0', 'Student_merged_s1', 'Student_merged_s2']`；warm 组序 `['Teacher_KV']`。
- 环境：torch `2.9.1+cu128`，CUDA `12.8`，transformers `5.27.1`，GPU `NVIDIA GeForce RTX 5080`（16275.8 MiB），driver `621.01`，Python `D:\python1123\python.exe`；started=2026-12-23T22:44:52.487+08:00，finished=2026-12-23T22:48:33.064+08:00，wall=220.6s。
- Student 权重：s0 ← E:\file\ai\survive\skill_kv_distill\skill_kv_distill_merged\KL_s0.pt; s1 ← E:\file\ai\survive\skill_kv_distill\skill_kv_distill_merged\KL_s1.pt; s2 ← E:\file\ai\survive\skill_kv_distill\skill_kv_distill_merged\KL_s2.pt。
- 复现命令：`D:\python1123\python.exe skill_kv_distill_bench.py --formal`（输出正式文件）；smoke：`... --smoke`。

## 3. cold per-request 结果（H3 主口径）

### B=1（16 条 query/round；16 个 request/round；每个 request = 1 条 query（16 个单条请求/轮））

| group | TTFT 中位 (ms) | 总墙钟中位 (ms) | 总墙钟 mean±sd across rounds | decode tok/s (served) | decode ms/step (GPU) | 生成 tokens/query | 输出 tokens/query | prompt tokens/query | EOS/上限/请求 | TTFT 各轮范围 (ms) | 全部请求 total 中位 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 19.1 | 69.1 | 68.9 ± 2.1 | 58.2 | 16.57 | 4.0 | 3.0 | 638 | 16/0/16 | 18.4–20.5 | 67.3 |
| Base | 22.1 | 54.0 | 52.5 ± 4.8 | 49.2 | 19.16 | 2.6 | 1.6 | 44 | 16/0/16 | 18.7–25.6 | 45.7 |
| Student_merged_s0 | 19.4 | 69.3 | 69.3 ± 1.9 | 57.9 | 16.51 | 4.0 | 3.0 | 44 | 16/0/16 | 18.6–20.7 | 68.0 |
| Student_merged_s1 | 20.5 | 74.7 | 74.8 ± 5.6 | 53.9 | 17.85 | 4.0 | 3.0 | 44 | 16/0/16 | 18.4–26.0 | 71.9 |
| Student_merged_s2 | 20.2 | 71.9 | 73.8 ± 5.3 | 55.8 | 17.16 | 4.0 | 3.0 | 44 | 16/0/16 | 19.3–24.3 | 71.0 |

### B=8（16 条 query/round；2 个 request/round；每个 request = 一批 ≤8 条 query（2 批/轮））

| group | TTFT 中位 (ms) | 总墙钟中位 (ms) | 总墙钟 mean±sd across rounds | decode tok/s (served) | decode ms/step (GPU) | 生成 tokens/query | 输出 tokens/query | prompt tokens/query | EOS/上限/请求 | TTFT 各轮范围 (ms) | 全部请求 total 中位 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 120.0 | 172.1 | 173.5 ± 5.4 | 185.9 | 17.12 | 4.0 | 3.0 | 638 | 16/0/2 | 116.9–128.1 | 171.4 |
| Base | 21.6 | 74.3 | 75.3 ± 4.3 | 269.6 | 17.62 | 2.5 | 1.5 | 44 | 16/0/2 | 20.1–26.4 | 73.6 |
| Student_merged_s0 | 21.1 | 72.9 | 73.5 ± 2.4 | 439.5 | 17.08 | 4.0 | 3.0 | 44 | 16/0/2 | 20.5–23.3 | 72.3 |
| Student_merged_s1 | 20.9 | 72.8 | 74.3 ± 4.4 | 439.4 | 17.11 | 4.0 | 3.0 | 44 | 16/0/2 | 20.3–26.4 | 72.3 |
| Student_merged_s2 | 20.9 | 71.9 | 73.6 ± 4.1 | 444.9 | 16.85 | 4.0 | 3.0 | 44 | 16/0/2 | 20.2–24.6 | 71.6 |

### 3.1 cold 比值（逐 seed 与 3-seed mean）

| B | 比值 | mean of per-seed ratios | sd | 逐 seed (Teacher/Student) | ratio of means | Teacher 中位 (ms) | Student s0 中位 (ms) |
|---|---|---|---|---|---|---|---|
| B=1 | TTFT | 0.951× | ±0.028 | s0=0.983×, s1=0.928×, s2=0.942× | 0.950× | 19.1 | 19.4 |
| B=1 | total wall | 0.961× | ±0.036 | s0=0.997×, s1=0.925×, s2=0.961× | 0.960× | 69.1 | 69.3 |
| B=1 | Teacher/Base (参考) | 0.864× TTFT |  |  | 1.280× total |  |  |
| B=1 | Student/Base (参考) | 0.909× TTFT |  |  | 1.333× total |  |  |
| B=8 | TTFT | 5.725× | ±0.039 | s0=5.681×, s1=5.744×, s2=5.751× | 5.725× | 120.0 | 21.1 |
| B=8 | total wall | 2.373× | ±0.018 | s0=2.361×, s1=2.364×, s2=2.393× | 2.373× | 172.1 | 72.9 |
| B=8 | Teacher/Base (参考) | 5.552× TTFT |  |  | 2.316× total |  |  |
| B=8 | Student/Base (参考) | 0.970× TTFT |  |  | 0.976× total |  |  |

> 逐 seed 明细（含各 seed 的 Student 中位值）见 JSON `verdict.cold_ratios`；原始逐请求样本见 `runs`（`mode=cold, warmup=false`）。

## 4. warm KV（次级口径；不参与 H3）

warm 设定：Teacher 的 Skill prefix（S tokens）预填充一次（成本单列，不计入 per-query）；每请求只 prefill suffix（user 轮 + assistant header）并复用 Skill KV。Student/Base 无 Skill KV → 与 cold 同路径（复用 cold 实测）。

### 4.1 Teacher warm 单列成本（Skill 预填充，不计 per-query）

| B | S tokens | single(batch1) wall ms | single gpu ms | batch=B wall ms | batch=B gpu ms | amortized gpu ms/request (batch/B) | skill KV MiB (batch=B) | skill KV bytes | nvidia used after skill prefill (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| B=1 | 621 | 25.0 | 24.5 | 26.4 | 26.4 | 26.41 | 7.28 | 7,630,848 | 3,100 |

### 4.2 warm 结果与倍率（Teacher warm vs Student cold[复用]）

| B | group | TTFT 中位 (ms) | 总墙钟中位 (ms) | decode tok/s | 生成 tokens/query | prompt tokens/query |
|---|---|---|---|---|---|---|
| B=1 | Teacher_KV (warm) | 16.8 | 67.0 | 59.8 | 4.0 | 638 |
| B=1 | Student_merged_s0 (cold; warm 同路径) | 19.4 | 69.3 | 57.9 | 4.0 | 44 |
| B=1 | Student_merged_s1 (cold; warm 同路径) | 20.5 | 74.7 | 53.9 | 4.0 | 44 |
| B=1 | Student_merged_s2 (cold; warm 同路径) | 20.2 | 71.9 | 55.8 | 4.0 | 44 |
| B=1 | Base (cold; warm 同路径) | 22.1 | 54.0 | 49.2 | 2.6 | 44 |

| B | 比值 | mean of per-seed | 逐 seed | H3 |
|---|---|---|---|---|
| B=1 | Teacher_warm / Student_cold — TTFT | 0.838× | s0=0.866×, s1=0.818×, s2=0.830× | —（warm 非 H3 判据） |
| B=1 | Teacher_warm / Student_cold — total wall | 0.932× | s0=0.967×, s1=0.898×, s2=0.932× | —（warm 非 H3 判据） |
| B=8 | Teacher_warm / Student_cold — TTFT | 5.725× | s0=5.681×, s1=5.744×, s2=5.751× | —（warm 非 H3 判据） |
| B=8 | Teacher_warm / Student_cold — total wall | 2.373× | s0=2.361×, s1=2.364×, s2=2.393× | —（warm 非 H3 判据） |

- 观察：warm TTFT 倍率 B=1 **0.838×**、B=8 **5.725×**；warm total 倍率 B=1 **0.932×**、B=8 **2.373×**。warm 下 TTFT 不达 1.2× → **加速主要来自 cold skill prefill，warm-cache 稳态 TTFT 收益有限**。
- 限制：(1) 需独占/可控的 prefix-cache 实现与固定 Skill 前缀；(2) 本实现每请求对 Skill KV 做 clone/expand（计入 TTFT 的 `warm_kv_prepare_ms`），显存中每个 batch 行各持一份 Skill KV；(3) warm 不含第一次 Skill prefill 成本（已单列；摊销需除以请求数）；(4) Student/Base 的 warm 路径 = cold，复用 cold 实测。

## 5. 显存与 KV cache

- idle baseline（本进程任何 CUDA 前，nvidia-smi memory.used）≈ **1,559.0 MiB**；独占时无其它 GPU 计算进程。
- Student/Base 无 LoRA 模块（`n_lora_modules=0`，见 §6/§7）；每组计时块只驻留本组模型（块间 `del model; gc; empty_cache`）。

### 5.1 B=1 显存

| group | torch peak allocated (MiB) | torch peak reserved (MiB) | torch peak alloc warmup (MiB) | after-load alloc (MiB) | peak − after-load (MiB) | nvidia-smi peak used (MiB) | nvidia-smi Δ vs idle (MiB) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 1,032.0 | 1,066.0 | 1,032.0 | 959.5 | 72.6 | 2,706 | 1,147 |
| Student_merged_s0 | 961.5 | 1,014.0 | 961.5 | 959.5 | 2.1 | 2,679 | 1,120 |
| Student_merged_s1 | 961.5 | 1,014.0 | 961.5 | 959.5 | 2.1 | 2,721 | 1,162 |
| Student_merged_s2 | 961.5 | 1,014.0 | 961.5 | 959.5 | 2.1 | 2,887 | 1,328 |
| Base | 961.5 | 1,014.0 | 961.5 | 959.5 | 2.1 | 2,654 | 1,095 |

| 指标 | Teacher | Student mean | 下降 (MiB) | T/S | 全部 seed < Teacher |
|---|---|---|---|---|---|
| torch_peak_allocated_measured_mib | 1,032.0 | 961.5 | 70.5 | 1.073× | True |
| torch_peak_reserved_measured_mib | 1,066.0 | 1,014.0 | 52.0 | 1.051× | True |
| nvidia_smi_peak_used_mib | 2,706.0 | 2,762.3 | -56.3 | 0.980× | False |
| nvidia_smi_peak_delta_vs_idle_mib | 1,147.0 | 1,203.3 | -56.3 | 0.953× | False |

### 5.2 B=8 显存

| group | torch peak allocated (MiB) | torch peak reserved (MiB) | torch peak alloc warmup (MiB) | after-load alloc (MiB) | peak − after-load (MiB) | nvidia-smi peak used (MiB) | nvidia-smi Δ vs idle (MiB) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 1,535.5 | 1,674.0 | 1,242.9 | 959.5 | 576.1 | 3,379 | 1,820 |
| Student_merged_s0 | 977.4 | 1,022.0 | 967.8 | 959.5 | 17.9 | 3,092 | 1,533 |
| Student_merged_s1 | 977.4 | 1,022.0 | 967.8 | 959.5 | 17.9 | 3,069 | 1,510 |
| Student_merged_s2 | 977.4 | 1,022.0 | 967.8 | 959.5 | 17.9 | 3,064 | 1,505 |
| Base | 977.4 | 1,022.0 | 967.8 | 959.5 | 17.9 | 3,392 | 1,833 |

| 指标 | Teacher | Student mean | 下降 (MiB) | T/S | 全部 seed < Teacher |
|---|---|---|---|---|---|
| torch_peak_allocated_measured_mib | 1,535.5 | 977.4 | 558.1 | 1.571× | True |
| torch_peak_reserved_measured_mib | 1,674.0 | 1,022.0 | 652.0 | 1.638× | True |
| nvidia_smi_peak_used_mib | 3,379.0 | 3,075.0 | 304.0 | 1.099× | True |
| nvidia_smi_peak_delta_vs_idle_mib | 1,820.0 | 1,516.0 | 304.0 | 1.200× | True |

### 5.3 KV cache：理论 vs 实测（cold；warm Teacher 含 S）

每 token 理论 = **12288 bytes**；Teacher cold 前缀 = `S + Q`（S=Skill 前缀 621 tokens，Q=question suffix），Student/Base = 自身 base prompt tokens。

**B=1**

| group (cold) | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 7,839,744 | 7,839,744 | 7,839,744 | 7,876,608 | 7,876,608 | 7,876,608 | 7.51 | True/True |
| Student_merged_s0 | 540,672 | 540,672 | 540,672 | 577,536 | 577,536 | 577,536 | 0.55 | True/True |
| Student_merged_s1 | 540,672 | 540,672 | 540,672 | 577,536 | 577,536 | 577,536 | 0.55 | True/True |
| Student_merged_s2 | 540,672 | 540,672 | 540,672 | 577,536 | 577,536 | 577,536 | 0.55 | True/True |
| Base | 540,672 | 540,672 | 540,672 | 577,536 | 577,536 | 560,640 | 0.55 | True/True |

warm Teacher（Skill KV 复用后仍持有 S 前缀）：

| group | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV (warm; S cached + Q + gen) | 7,839,744 | 7,839,744 | 7,839,744 | 7,876,608 | 7,876,608 | 7,876,608 | 7.51 | True/True |

**B=8**

| group (cold) | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 62,717,952 | 62,717,952 | 62,717,952 | 63,012,864 | 63,012,864 | 63,012,864 | 60.09 | True/True |
| Student_merged_s0 | 4,325,376 | 4,325,376 | 4,325,376 | 4,620,288 | 4,620,288 | 4,620,288 | 4.41 | True/True |
| Student_merged_s1 | 4,325,376 | 4,325,376 | 4,325,376 | 4,620,288 | 4,620,288 | 4,620,288 | 4.41 | True/True |
| Student_merged_s2 | 4,325,376 | 4,325,376 | 4,325,376 | 4,620,288 | 4,620,288 | 4,620,288 | 4.41 | True/True |
| Base | 4,325,376 | 4,325,376 | 4,325,376 | 4,620,288 | 4,620,288 | 4,620,288 | 4.41 | True/True |

KV 对比（Student 峰值 KV bytes vs Teacher，cold，B=8 为主、B=1 也报）：

| B | KV 指标 | Teacher (B) | Student mean (B) | 节省 | T/S | 全部 seed < Teacher |
|---|---|---|---|---|---|---|
| B=1 | 生成结束 kv_bytes_end max | 7,876,608 | 577,536 | 7,299,072 B (6.96 MiB) | 13.638× | True |
| B=1 | prefill kv_bytes_prefill max | 7,839,744 | 540,672 | 7,299,072 B (6.96 MiB) | 14.500× | True |
| B=8 | 生成结束 kv_bytes_end max | 63,012,864 | 4,620,288 | 58,392,576 B (55.69 MiB) | 13.638× | True |
| B=8 | prefill kv_bytes_prefill max | 62,717,952 | 4,325,376 | 58,392,576 B (55.69 MiB) | 14.500× | True |

> 说明：KV 理论按真实 token 计（no-pad）；实测 DynamicCache 为 padded batch 张量（left padding + 早停行继续喂 pad；EOS token 本身不回灌 cache），故实测 = `per_token × B × (S_or_0 + L + steps − 1)`（`measured==padded theory` 两列均为 True 表示逐字节吻合；`theory end nopad = per_token × (Σ prompt_tokens + B×(steps−1))`）。warm Teacher 的 cache 仍含 S 前缀；Student/Base 无 Skill KV。

## 6. 输出长度与等 token 对照（固定 K 的 GPU 墙钟）

Teacher 与 Student/Base 的 EOS 输出长度可能不同（served total 受此影响）；下表用 CUDA event 给出生成到第 K 个 token（K=1/2/4/8/16/32，取 `min(K, served steps)`）的 GPU 墙钟（ms，中位 across measured rounds of round-mean），并给各组的生成 token 数。

**B=1**

| group | K=1 ms | K=2 ms | K=4 ms | K=8 ms | K=16 ms | K=32 ms | mean steps (max gen tokens) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 18.9 | 35.3 | 68.7 | 68.7 | 68.7 | 68.7 | 4.0 |
| Student_merged_s0 | 19.2 | 35.9 | 69.0 | 69.0 | 69.0 | 69.0 | 4.0 |
| Student_merged_s1 | 20.4 | 38.4 | 74.3 | 74.3 | 74.3 | 74.3 | 4.0 |
| Student_merged_s2 | 20.1 | 37.3 | 71.5 | 71.5 | 71.5 | 71.5 | 4.0 |
| Base | 21.9 | 41.1 | 53.6 | 53.6 | 53.6 | 53.6 | 2.6 |

**B=8**

| group | K=1 ms | K=2 ms | K=4 ms | K=8 ms | K=16 ms | K=32 ms | mean steps (max gen tokens) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 119.6 | 137.2 | 171.4 | 171.4 | 171.4 | 171.4 | 4.0 |
| Student_merged_s0 | 20.9 | 38.7 | 72.4 | 72.4 | 72.4 | 72.4 | 4.0 |
| Student_merged_s1 | 20.7 | 37.8 | 72.1 | 72.1 | 72.1 | 72.1 | 4.0 |
| Student_merged_s2 | 20.6 | 37.5 | 71.5 | 71.5 | 71.5 | 71.5 | 4.0 |
| Base | 21.4 | 38.8 | 74.0 | 74.0 | 74.0 | 74.0 | 4.0 |

> 读法：若某组在 K 前已全部 EOS，则该项 = 其 served GPU 墙钟（不会再增长）。等 K 墙钟只含 GPU 流时间（不含 tokenize/H2D/sync），用于剥离长度差异；H3 判定仍用 served total（预注册口径）。

## 7. 独占 GPU 证据（`shared_gpu`）

- **shared_gpu = `True`**；other_python_seen=`none`；gpu_competitors_seen=`[None]`；error=`RuntimeError: The expanded size of the tensor (4) must match the existing size (8) at non-singleton dimension 0.  Target sizes: [4, -1, -1, -1].  Tensor sizes: [8, 2, 621, 64]`。
- 规则：shared_gpu=False required: no other python* process (Win32_Process; snapshots + 1.5s watcher), no other GPU compute app (nvidia-smi --query-compute-apps), and nvidia-smi aggregate not busy: before CUDA mem<4200MiB & util<50%; after CUDA exists mem<6200MiB & util<85%. Snapshots: before, after every (mode,batch_size,group) block, after. Formal outputs written only when shared_gpu==False.
- idle baseline：`1,559.0 MiB / util 1.0%`（before 快照，本进程尚未初始化 CUDA）。watcher（1.5 s）：119 次采样，other_python_seen=none，GPU used 采样峰值=4,734 MiB / util 峰值=97.0%（含本 bench 自身）；note: 采样含本 bench 自身 GPU 占用，仅作背景，不作竞争判据。

| snapshot | time | mem MiB | util % | #other python | #gpu competitors | nvidia-smi csv (idx,name,drv,mem,used,total,util,clk,pwr,temp) |
|---|---|---|---|---|---|---|
| before | 22:44:55.733 | 1,559 | 1.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 1559, 16303, 1, 2685, 59 |
| after cold B=1 Base (order 1) | 22:45:29.987 | 1,674 | 22.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 1674, 16303, 22, 3165, 9 |
| after cold B=1 Teacher_KV (order 2) | 22:45:58.752 | 1,693 | 34.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 1693, 16303, 34, 3150, 1 |
| after cold B=1 Student_merged_s0 (order 3) | 22:46:28.613 | 1,713 | 22.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 1713, 16303, 22, 3165, 9 |
| after cold B=1 Student_merged_s1 (order 4) | 22:47:00.747 | 1,803 | 17.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 1803, 16303, 17, 3165, 9 |
| after cold B=1 Student_merged_s2 (order 5) | 22:47:32.524 | 2,378 | 17.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2378, 16303, 17, 3165, 9 |
| after cold B=8 Base (order 6) | 22:47:37.173 | 2,071 | 37.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2071, 16303, 37, 3157, 1 |
| after cold B=8 Teacher_KV (order 7) | 22:47:46.811 | 2,143 | 82.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2143, 16303, 82, 3127, 2 |
| after cold B=8 Student_merged_s0 (order 8) | 22:47:52.401 | 2,073 | 36.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2073, 16303, 36, 3157, 1 |
| after cold B=8 Student_merged_s1 (order 9) | 22:47:58.040 | 2,064 | 20.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2064, 16303, 20, 3157, 1 |
| after cold B=8 Student_merged_s2 (order 10) | 22:48:03.668 | 2,056 | 32.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2056, 16303, 32, 3157, 1 |
| after warm B=1 Teacher_KV (order 11) | 22:48:31.839 | 2,068 | 29.0 | 0 | 0 | 0, NVIDIA GeForce RTX 5080, 621.01, 2068, 16303, 29, 3165, 9 |
| after | 22:48:32.766 | 3,614 | 95.0 | 0 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 3614, 16303, 95, 2242, 8 |

- 完整快照（含全部 python 进程 cmdline、compute apps、torch allocated/reserved）见 JSON `meta.snapshots`。

## 8. 正确性 sanity

- **Prompt/判分一致性**：Skill 前缀 S=621 tokens（所有 query 相同=True）；`skill_tokens = len(teacher_ids)-len(base_ids)` = [594, 594, 594, 594, 594, 594, 594, 594, 594, 594, 594, 594, 594, 594, 594, 594]（config skill_tokens=594.0）；base prompt tokens=[44, 44, 44, 44, 44, 44, 44, 44]，teacher prompt tokens=[638, 638, 638, 638, 638, 638, 638, 638]。所有组同 greedy/同 max_new_tokens/同 task-aware judge（BBH: sk.bbh_extract(name,text) -> sk.bbh_norm == sk.bbh_norm(gold); has_answer = extractable; no #### required）。
- **Teacher prompt 确实带 Skill KV / Student 无 Skill**：Teacher 组用 `build_teacher_prompt`（S+Q）；Student/Base 用 `build_base_prompt`（仅 Q）；Teacher cold 每次请求重算完整 S+Q（cold 缓存大小 = (S+Q)×per_token）；warm 仅 Teacher 有 Skill cache。
- **Merge 等价性（Student_merged）**：独立重算 `W_eff = W_base(fp32) + (alpha/r)·B@A` 对比 merged state_dict（bf16 存储，误差仅 bf16 舍入）；非目标张量与 base 逐字节相同；merged 模型 vs base+LoRA(unmerged) 前向 logits 与 greedy token 对照：

| seed | status | targets | recompute max|Δ| | exact bf16 match | non-target diff keys | ‖ΔW‖₂ (all targets) | logits max|Δ| (prefill) | top1 match | greedy ids match (≤64 tok) |
|---|---|---|---|---|---|---|---|---|---|
| s0 | ok | 168 | 0.00149626 | 168/168 | 0 | 5.4629 | 0.375000 | 8/8 | 4/4 |
| s1 | ok | 168 | 0.00122893 | 168/168 | 0 | 5.3270 | 0.296875 | 8/8 | 4/4 |
| s2 | ok | 168 | 0.00188226 | 168/168 | 0 | 5.3781 | 0.243164 | 8/8 | 4/4 |

- seed 0 固定样本（n=16）merged vs LoRA-unmerged 完整 greedy：token ids 完全一致 15/16；抽取答案相等 15/16；判对一致 15/16（merged 对 12，LoRA 对 13）；不一致题：bbh-boolean_expressions-159 gold=True merged=False lora=True token_ids_exact=False。
- seed 1 固定样本（n=16）merged vs LoRA-unmerged 完整 greedy：token ids 完全一致 16/16；抽取答案相等 16/16；判对一致 16/16（merged 对 11，LoRA 对 11）；无不一致。
- seed 2 固定样本（n=16）merged vs LoRA-unmerged 完整 greedy：token ids 完全一致 16/16；抽取答案相等 16/16；判对一致 16/16（merged 对 12，LoRA 对 12）；无不一致。

- **Student_merged 无 LoRA 额外开销**：merged 模型由 `sk.load_merged_model` 加载为纯 `Qwen2ForCausalLM` 普通 `nn.Linear`（s0: merged LoRALinear=0, unmerged LoRA model LoRALinear=168, nn.Linear=169, params=494032768 (base 494032768), s1: merged LoRALinear=0, unmerged LoRA model LoRALinear=168, nn.Linear=169, params=494032768 (base 494032768), s2: merged LoRALinear=0, unmerged LoRA model LoRALinear=168, nn.Linear=169, params=494032768 (base 494032768)）；无 `LoRALinear` 包装，参数/权重/额外前向开销均与 base 相同（`n_params` 与 base 相等，见 JSON `sanity.lora_absence`）。
- **warm KV 路径正确性**：Teacher cold（完整重 prefill）vs warm（缓存 Skill 前缀 + 仅 suffix）greedy token ids：B=1: 15/16 完全一致 (all_match=False)。
- **各组输出 / 答案（最后一轮 cold；同题同判分）**：

**B=1**（答案正确率仅 sanity：样本小，H1/H2 以 runner 全量评估为准）

| group | correct | acc | EOS stops | mean gen tokens | has answer | format_ok |
|---|---|---|---|---|---|---|
| Base | 10/16 | 62.5% | 16/16 | 2.6 | 16/16 | 16/16 |
| Teacher_KV | 11/16 | 68.8% | 16/16 | 4.0 | 16/16 | 16/16 |
| Student_merged_s0 | 12/16 | 75.0% | 16/16 | 4.0 | 16/16 | 16/16 |
| Student_merged_s1 | 11/16 | 68.8% | 16/16 | 4.0 | 16/16 | 16/16 |
| Student_merged_s2 | 12/16 | 75.0% | 16/16 | 4.0 | 16/16 | 16/16 |

**B=8**（答案正确率仅 sanity：样本小，H1/H2 以 runner 全量评估为准）

| group | correct | acc | EOS stops | mean gen tokens | has answer | format_ok |
|---|---|---|---|---|---|---|
| Base | 12/16 | 75.0% | 16/16 | 2.5 | 16/16 | 16/16 |
| Teacher_KV | 12/16 | 75.0% | 16/16 | 4.0 | 16/16 | 16/16 |
| Student_merged_s0 | 12/16 | 75.0% | 16/16 | 4.0 | 16/16 | 16/16 |
| Student_merged_s1 | 11/16 | 68.8% | 16/16 | 4.0 | 16/16 | 16/16 |
| Student_merged_s2 | 12/16 | 75.0% | 16/16 | 4.0 | 16/16 | 16/16 |

> 逐题 pred/gold 见 JSON `sanity.outputs_last_round_cold.<B>.<group>.answers`（含每题生成 token 数、finish_reason）；生成文本/token ids 见 `runs[...].generated_texts/.generated_token_ids`（仅最后一轮）。
> 注：B=1 与 B=8 对同一题 greedy 输出可能因 batch 内 bf16 归约顺序不同而有极少数边界翻转（sanity 输出允许）；H3 的 B=1/B=8 两类请求各自独立测量。

## 9. 边界、限制与披露

- **单卡单进程、HF transformers 逐 token eager loop（sdpa）**：非 vLLM/TensorRT-LLM/连续批处理；绝对 tok/s 不代表生产引擎；H3 关心同一实现下 Teacher 与 Student 的**相对**差异（Teacher 的 cold Skill prefill 与长 KV 是真实成本）。
- **0.5B 小模型 + 0.5B 级别 KV**：decode 在 5080 级 GPU 上 launch-bound（实测 ~35–60 tok/s/stream，随并发/驱动状态波动）；因此 served total 倍率取决于生成长度与 prefill 的占比：输出越短（如 BBH 的 `Answer: True/False`，约 2–5 tokens），prefill 占比越高、total 倍率越接近 TTFT 倍率；输出越长，固定的逐 token decode 成本越会稀释 prefill 差异（详见 §2/§6 与 verdict）。这是真实测量结论，不调阈值。
- **B=8 的“请求”是 2 批之一**（16 条 query → 每轮 2 个 batch request）；B=1 每请求 1 条（16 条 query → 每轮 16 个 request）。B=1 样本为固定样本前 16 条（B=8 为前 16 条）；样本量小，H3 只作该固定子集的证据，不外推。
- **served total 受 EOS 长度影响**：Teacher（带 Skill）输出明显更短/更长均可能；已同时报生成 token 数、输出长度、等 K GPU 墙钟（§6）与 decode tok/s；未做“强制等长”生成（会改变 served 语义）。
- **warm 复用假设**：Skill 前缀完全固定且可缓存；clone/expand 计入 TTFT；不摊销 Skill 预填充（单列）；Student/Base 无 KV 可复用，warm 路径 = cold。
- **显存采样**：torch peak 精确（reset→read，组内仅本模型驻留）；nvidia-smi 为 ~0.08–0.1 s 采样峰值（warmup/memory pass 覆盖正式 16 条 query），WDDM 下可能略低/抖动，仅作交叉印证；`shared_gpu` 的 GPU 阈值按本 bench 自身占用（≤~4.5 GiB 含桌面）留 headroom。
- **测试题泄漏/H1/H2**：由 runner/auditor 的 probe/eval/verify 负责；本 bench 只读固定 test 前 16 条用于计时与输出 sanity，不训练、不改模型、不写 runs/rollout。
- **本次运行异常/中止**：`RuntimeError: The expanded size of the tensor (4) must match the existing size (8) at non-singleton dimension 0.  Target sizes: [4, -1, -1, -1].  Tensor sizes: [8, 2, 621, 64]`；正式结果仅在 formal 且 shared_gpu=False 且无错误时写入正式文件名。

## 10. 产物与复算

- `skill_kv_distill_bench.py`（本脚本）；`skill_kv_distill_bench.json`（raw：`runs` 逐请求 TTFT/total/GPU events/token 数/长度/KV bytes、`blocks` 显存与快照、`aggregate`、`memory`、`kv`、`sanity`、`verdict`、`meta`）；`skill_kv_distill_bench.md`；`skill_kv_distill_bench.log`。
- 复算：由 `runs`（`warmup=false`）按 (mode,batch_size,group,seed) 分组 → 每轮 mean → 各轮中位数 → 比值得 §3/§4；由 `runs[...].kv_bytes_*` 与 `arch.kv_per_token_bytes` 得 §5；由 `meta.snapshots`+`exclusive` 得 §7。独立 verify：`skill_kv_distill_bench_verify.py`（auditor 版为准）。
- smoke / 非正式运行写到 `skill_kv_distill_bench_smoke*`；正式运行被占/出错时写 `skill_kv_distill_bench_ABORT_shared*`，绝不覆盖正式文件。

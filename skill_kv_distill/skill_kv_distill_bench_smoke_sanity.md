# `skill_kv_distill_bench` — 独占 GPU 推理墙钟 / 显存 / KV-cache 基准（H3）

> 生成：2026-12-23T22:12:39.918+08:00；脚本：`skill_kv_distill_bench.py`；formal=False；**shared_gpu=True**；formal_result=False；H3=**FAIL**。
>
> **NON-FORMAL SMOKE / 非正式**：本文件仅用于验证计时代码路径，不构成 H1–H3 证据。

## 0. 结论（H3，预注册口径）

- **H3 = `FAIL`**（formal=False，shared_gpu=True，error=None）。
- 判据（prereg §0/§5，未改阈值）：cold per-request 下 Teacher/Student 的 **TTFT 加速 ≥1.2× 且总生成墙钟加速 ≥1.2×**（B=1 与 B=8 均满足；3 seeds mean，逐 seed 报）；Student 峰值 KV bytes 与峰值总显存 < Teacher；`shared_gpu=False`。warm KV 与 Base 只报告、不参与 H3。
- 未满足的判据：`B1_cold_ttft_ratio_ge_1.2`, `B1_cold_total_ratio_ge_1.2`, `B8_cold_total_ratio_ge_1.2`, `shared_gpu_false`, `formal`

| 口径 | 指标 | 阈值 | 实测 | 逐 seed / 证据 | 判定 |
|---|---|---|---|---|---|
| B=1 | cold TTFT | ≥1.2× | 1.127× | s0=1.127× | **FAIL** |
| B=1 | cold 总墙钟 total wall | ≥1.2× | 0.554× | s0=0.554× | **FAIL** |
| B=1 | Student 峰值 KV bytes < Teacher | strict < | T=8,417,280 B, S mean=626,688 B | ratio T/S=13.431× | PASS |
| B=1 | Student 峰值总显存 < Teacher | strict < | T=1,040.4 MiB, S mean=961.5 MiB | Δ=78.9 MiB | PASS |
| B=8 | cold TTFT | ≥1.2× | 5.245× | s0=5.245× | PASS |
| B=8 | cold 总墙钟 total wall | ≥1.2× | 1.002× | s0=1.002× | **FAIL** |
| B=8 | Student 峰值 KV bytes < Teacher | strict < | T=67,338,240 B, S mean=5,013,504 B | ratio T/S=13.431× | PASS |
| B=8 | Student 峰值总显存 < Teacher | strict < | T=1,600.0 MiB, S mean=977.4 MiB | Δ=622.6 MiB | PASS |
| — | 独占 GPU（`shared_gpu=False`） | required | shared_gpu=True | other python=[24540]; gpu competitors=none | **FAIL** |

- 如实记录：H3=FAIL（真实倍率见上表与 §2–§4）；未修改预注册阈值，不因结果挑选 seed/口径。

## 1. 口径与边界定义

- **请求**：B=1 时 1 条 query = 1 个请求；B=8 时 1 批 ≤8 条 query = 1 个请求（batch 内所有行都到 EOS 或上限才结束；先结束的行继续喂 pad 并被忽略）。
- **计时边界**：`t0 = perf_counter()` 在 **prompt 构造 / tokenize 之前**；`t_first = perf_counter()` 在首 token 已可用（prefill forward + argmax + `torch.cuda.synchronize()`）之后；`t_end` 在末 token（EOS 含在内，或 `max_new_tokens`）可用之后。`ttft_ms=(t_first-t0)*1000`，`total_ms=(t_end-t0)*1000`。主机墙钟含 prompt 构造/tokenize、H2D、CUDA launch、同步；CUDA event 另给 GPU-only 对照（`gpu_prefill_first_ms` / `gpu_decode_ms` / `gpu_total_ms`）。
- **greedy**（`argmax`，`do_sample=False`），`max_new_tokens=8`，`EOS=151645 (<|im_end|>)`，`PAD=151643 (<|endoftext|>)`，left padding；与 runner `evaluate_model` 的 `sk.EOS/sk.PAD` 与 `add_special_tokens=False` 一致。`n_generated_tokens` 含 EOS；`n_output_tokens` 不含 EOS；`n_generated_tokens=256` 表示截断（`finish_reason=max_new_tokens`）。
- **cold per-request（H3 主口径）**：Teacher 每个请求重新 prefill 完整 `[Skill prefix + question]`（不跨请求复用 Skill KV，每次新建 DynamicCache）；Student/Base 只 prefill 自己的 `[system 指令 + question]`。
- **warm KV（次级，必报，不参与 H3）**：Teacher 的 Skill prefix 预填充一次（单列成本 `warm_skill_prefill`，不计入 per-query）；每个请求只 prefill question suffix 并复用 Skill KV（对缓存的 Skill KV 做 clone/expand 后追加 suffix；clone 时间计入 TTFT 并在 `warm_kv_prepare_ms` 单列）。Student/Base 无 Skill KV，warm 路径与 cold 完全相同，故 warm 比值复用其 cold 实测（同模型/同样本/同轮次）。
- **聚合口径**：每轮（round）先对轮内请求取 mean；primary = 各 measured round mean 的 **中位数**（`*_median_rounds`）；同时给 mean±sd across rounds、全部请求合并中位数。H3 比值 = Teacher 中位数 / Student 中位数，逐 seed 后取 3 seed 算术平均（`mean_of_per_seed_ratios`；另报 `ratio_of_means` 对照）。
- **显存口径**：`torch_peak_allocated_measured`/`reserved` = measured rounds 期间 `torch.cuda.max_memory_allocated/reserved`（每 group 只驻留本组模型，测前 reset，测后读取；含权重+KV+激活+logits）。`nvidia_smi_peak_used` = warmup（memory pass；B=1 前 4 条 query / B=8 首 8 条 1 批）期间 ~0.08 s 采样的 `nvidia-smi memory.used` 峰值；`delta = peak − idle baseline`（本进程任何 CUDA 之前的桌面占用）。`torch_peak_alloc_delta_vs_after_load` = 峰值 − 加载后 allocated（≈ 额外 KV+激活）。
- **KV 口径**：DynamicCache 实测 = Σ_layers (K.nbytes + V.nbytes)；理论 = `2(K,V) × layers × kv_heads × head_dim × itemsize(2B) × seq_tokens × batch`；无填充理论按真实 token 数，padded-batch 理论按 cache 张量实际长度。逐 token 理论 = **12288 bytes**（layers=24, kv_heads=2, head_dim=64, bf16）。
- **样本**：固定样本 = first 8 rows of load_test_questions() (fixed order)（8 条，ids: `bbh-boolean_expressions-150, bbh-boolean_expressions-151, bbh-boolean_expressions-152, bbh-boolean_expressions-153, bbh-boolean_expressions-154, bbh-boolean_expressions-155, bbh-boolean_expressions-156, bbh-boolean_expressions-157`；B=1 用前 2 条；B=8 用前 8 条，同一固定顺序、同一批题；不按结果换样本）；warmup 不进入统计。全部组同 prompt 构造/同 greedy/同判分（BBH: sk.bbh_extract(name,text) -> sk.bbh_norm == sk.bbh_norm(gold); has_answer = extractable; no #### required）。
- **不打印 token**：日志只输出长度/时延/哈希；生成文本与 token id 仅存于 JSON 的 `runs`（每配置最后一轮）供正确性核对。

## 2. 配置与环境

- task=`BBH:boolean_expressions`；model=`E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct`（bf16, CUDA）；Skill `skill_version=v2`，`skill_tokens(config)=638.0`，本 bench 实测 `skill_tokens = len(teacher_ids)-len(base_ids) = [638, 638, 638, 638, 638, 638, 638, 638]`（min=638, max=638）；Skill 前缀 **S=665 tokens**（system 指令+Skill+模板，截至 `<|im_end|>\n`，所有 query 相同=True）。
- task=`BBH:boolean_expressions`；judge=BBH: sk.bbh_extract(name,text) -> sk.bbh_norm == sk.bbh_norm(gold); has_answer = extractable; no #### required；样本 ids：`bbh-boolean_expressions-150, bbh-boolean_expressions-151, bbh-boolean_expressions-152, bbh-boolean_expressions-153, bbh-boolean_expressions-154, bbh-boolean_expressions-155, bbh-boolean_expressions-156, bbh-boolean_expressions-157`；样例题面/答案在 JSON `data.rows`（此处不重复）。
- seeds=[0]；batch_sizes=[1, 8]；modes=['cold', 'warm']；cold rounds=1；warm rounds=1；warmup：B=1 前 1 条 query、B=8 首批 8 条；max_new_tokens=8。
- 运行顺序（每 (mode,B) 独立块，块间释放模型并 `empty_cache`，只驻留本组模型）：cold 组序 `['Base', 'Teacher_KV', 'Student_merged_s0']`；warm 组序 `['Teacher_KV']`。
- 环境：torch `2.9.1+cu128`，CUDA `12.8`，transformers `5.27.1`，GPU `NVIDIA GeForce RTX 5080`（16275.8 MiB），driver `621.01`，Python `D:\python1123\python.exe`；started=2026-12-23T22:12:15.476+08:00，finished=2026-12-23T22:12:39.918+08:00，wall=24.4s。
- Student 权重：s0 ← C:\Users\ROG\AppData\Local\Temp\skill_timer_fake_merged\KL_s0.pt。
- 复现命令：`D:\python1123\python.exe skill_kv_distill_bench.py --formal`（输出正式文件）；smoke：`... --smoke`。

## 3. cold per-request 结果（H3 主口径）

### B=1（2 条 query/round；B=1 每请求 1 条，B=8 每请求 ≤8 条 → 1 批/轮）

| group | TTFT 中位 (ms) | 总墙钟中位 (ms) | 总墙钟 mean±sd across rounds | decode tok/s (served) | 生成 tokens/query | 输出 tokens/query | prompt tokens/query | EOS/上限/请求 | TTFT 各轮范围 (ms) | 全部请求 total 中位 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 33.2 | 112.1 | 112.1 ± 0.0 | 35.7 | 4.0 | 3.0 | 682 | 2/0/2 | 33.2–33.2 | 112.1 |
| Base | 30.3 | 57.1 | 57.1 ± 0.0 | 35.0 | 2.0 | 1.0 | 44 | 2/0/2 | 30.3–30.3 | 57.1 |
| Student_merged_s0 | 29.4 | 202.2 | 202.2 ± 0.0 | 39.6 | 8.0 | 8.0 | 44 | 0/2/2 | 29.4–29.4 | 202.2 |

### B=8（8 条 query/round；B=1 每请求 1 条，B=8 每请求 ≤8 条 → 1 批/轮）

| group | TTFT 中位 (ms) | 总墙钟中位 (ms) | 总墙钟 mean±sd across rounds | decode tok/s (served) | 生成 tokens/query | 输出 tokens/query | prompt tokens/query | EOS/上限/请求 | TTFT 各轮范围 (ms) | 全部请求 total 中位 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 155.4 | 232.9 | 232.9 ± 0.0 | 137.4 | 4.0 | 3.0 | 682 | 8/0/1 | 155.4–155.4 | 232.9 |
| Base | 31.7 | 106.5 | 106.5 ± 0.0 | 187.9 | 2.5 | 1.5 | 44 | 8/0/1 | 31.7–31.7 | 106.5 |
| Student_merged_s0 | 29.6 | 232.5 | 232.5 ± 0.0 | 258.1 | 7.5 | 7.4 | 44 | 1/7/1 | 29.6–29.6 | 232.5 |

### 3.1 cold 比值（逐 seed 与 3-seed mean）

| B | 比值 | mean of per-seed ratios | sd | 逐 seed (Teacher/Student) | ratio of means | Teacher 中位 (ms) | Student s0 中位 (ms) |
|---|---|---|---|---|---|---|---|
| B=1 | TTFT | 1.127× | ±n/a | s0=1.127× | 1.127× | 33.2 | 29.4 |
| B=1 | total wall | 0.554× | ±n/a | s0=0.554× | 0.554× | 112.1 | 202.2 |
| B=1 | Teacher/Base (参考) | 1.093× TTFT |  |  | 1.962× total |  |  |
| B=1 | Student/Base (参考) | 0.970× TTFT |  |  | 3.541× total |  |  |
| B=8 | TTFT | 5.245× | ±n/a | s0=5.245× | 5.245× | 155.4 | 29.6 |
| B=8 | total wall | 1.002× | ±n/a | s0=1.002× | 1.002× | 232.9 | 232.5 |
| B=8 | Teacher/Base (参考) | 4.901× TTFT |  |  | 2.188× total |  |  |
| B=8 | Student/Base (参考) | 0.934× TTFT |  |  | 2.184× total |  |  |

> 逐 seed 明细（含各 seed 的 Student 中位值）见 JSON `verdict.cold_ratios`；原始逐请求样本见 `runs`（`mode=cold, warmup=false`）。

## 4. warm KV（次级口径；不参与 H3）

warm 设定：Teacher 的 Skill prefix（S tokens）预填充一次（成本单列，不计入 per-query）；每请求只 prefill suffix（user 轮 + assistant header）并复用 Skill KV。Student/Base 无 Skill KV → 与 cold 同路径（复用 cold 实测）。

### 4.1 Teacher warm 单列成本（Skill 预填充，不计 per-query）

| B | S tokens | single(batch1) wall ms | single gpu ms | batch=B wall ms | batch=B gpu ms | amortized gpu ms/request (batch/B) | skill KV MiB (batch=B) | skill KV bytes | nvidia used after skill prefill (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| B=1 | 665 | 29.8 | 29.2 | 28.9 | 28.7 | 28.74 | 7.79 | 8,171,520 | 3,553 |
| B=8 | 665 | 32.1 | 31.5 | 149.9 | 149.7 | 18.72 | 62.34 | 65,372,160 | 4,084 |

### 4.2 warm 结果与倍率（Teacher warm vs Student cold[复用]）

| B | group | TTFT 中位 (ms) | 总墙钟中位 (ms) | decode tok/s | 生成 tokens/query | prompt tokens/query |
|---|---|---|---|---|---|---|
| B=1 | Teacher_KV (warm) | 26.3 | 102.6 | 39.0 | 4.0 | 682 |
| B=1 | Student_merged_s0 (cold; warm 同路径) | 29.4 | 202.2 | 39.6 | 8.0 | 44 |
| B=1 | Base (cold; warm 同路径) | 30.3 | 57.1 | 35.0 | 2.0 | 44 |
| B=8 | Teacher_KV (warm) | 26.7 | 100.9 | 317.3 | 4.0 | 682 |
| B=8 | Student_merged_s0 (cold; warm 同路径) | 29.6 | 232.5 | 258.1 | 7.5 | 44 |
| B=8 | Base (cold; warm 同路径) | 31.7 | 106.5 | 187.9 | 2.5 | 44 |

| B | 比值 | mean of per-seed | 逐 seed | H3 |
|---|---|---|---|---|
| B=1 | Teacher_warm / Student_cold — TTFT | 0.895× | s0=0.895× | —（warm 非 H3 判据） |
| B=1 | Teacher_warm / Student_cold — total wall | 0.507× | s0=0.507× | —（warm 非 H3 判据） |
| B=8 | Teacher_warm / Student_cold — TTFT | 0.901× | s0=0.901× | —（warm 非 H3 判据） |
| B=8 | Teacher_warm / Student_cold — total wall | 0.434× | s0=0.434× | —（warm 非 H3 判据） |

- 观察：warm TTFT 倍率 B=1 **0.895×**、B=8 **0.901×**；warm total 倍率 B=1 **0.507×**、B=8 **0.434×**。warm 下 TTFT 不达 1.2× → **加速主要来自 cold skill prefill，warm-cache 稳态 TTFT 收益有限**。
- 限制：(1) 需独占/可控的 prefix-cache 实现与固定 Skill 前缀；(2) 本实现每请求对 Skill KV 做 clone/expand（计入 TTFT 的 `warm_kv_prepare_ms`），显存中每个 batch 行各持一份 Skill KV；(3) warm 不含第一次 Skill prefill 成本（已单列；摊销需除以请求数）；(4) Student/Base 的 warm 路径 = cold，复用 cold 实测。

## 5. 显存与 KV cache

- idle baseline（本进程任何 CUDA 前，nvidia-smi memory.used）≈ **2,402.0 MiB**；独占时无其它 GPU 计算进程。
- Student/Base 无 LoRA 模块（`n_lora_modules=0`，见 §6/§7）；每组计时块只驻留本组模型（块间 `del model; gc; empty_cache`）。

### 5.1 B=1 显存

| group | torch peak allocated (MiB) | torch peak reserved (MiB) | torch peak alloc warmup (MiB) | after-load alloc (MiB) | peak − after-load (MiB) | nvidia-smi peak used (MiB) | nvidia-smi Δ vs idle (MiB) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 1,040.4 | 1,076.0 | 1,040.4 | 959.5 | 80.9 | 3,556 | 1,154 |
| Student_merged_s0 | 961.5 | 1,014.0 | 961.5 | 959.5 | 2.1 | 3,494 | 1,092 |
| Base | 961.5 | 1,014.0 | 961.5 | 959.5 | 2.1 | 3,494 | 1,092 |

| 指标 | Teacher | Student mean | 下降 (MiB) | T/S | 全部 seed < Teacher |
|---|---|---|---|---|---|
| torch_peak_allocated_measured_mib | 1,040.4 | 961.5 | 78.9 | 1.082× | True |
| torch_peak_reserved_measured_mib | 1,076.0 | 1,014.0 | 62.0 | 1.061× | True |
| nvidia_smi_peak_used_mib | 3,556.0 | 3,494.0 | 62.0 | 1.018× | True |
| nvidia_smi_peak_delta_vs_idle_mib | 1,154.0 | 1,092.0 | 62.0 | 1.057× | True |

### 5.2 B=8 显存

| group | torch peak allocated (MiB) | torch peak reserved (MiB) | torch peak alloc warmup (MiB) | after-load alloc (MiB) | peak − after-load (MiB) | nvidia-smi peak used (MiB) | nvidia-smi Δ vs idle (MiB) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 1,600.0 | 1,626.0 | 1,600.0 | 959.5 | 640.5 | 4,114 | 1,712 |
| Student_merged_s0 | 977.4 | 1,022.0 | 977.4 | 959.5 | 17.9 | 3,505 | 1,103 |
| Base | 977.4 | 1,022.0 | 977.4 | 959.5 | 17.9 | 3,502 | 1,100 |

| 指标 | Teacher | Student mean | 下降 (MiB) | T/S | 全部 seed < Teacher |
|---|---|---|---|---|---|
| torch_peak_allocated_measured_mib | 1,600.0 | 977.4 | 622.6 | 1.637× | True |
| torch_peak_reserved_measured_mib | 1,626.0 | 1,022.0 | 604.0 | 1.591× | True |
| nvidia_smi_peak_used_mib | 4,114.0 | 3,505.0 | 609.0 | 1.174× | True |
| nvidia_smi_peak_delta_vs_idle_mib | 1,712.0 | 1,103.0 | 609.0 | 1.552× | True |

### 5.3 KV cache：理论 vs 实测（cold；warm Teacher 含 S）

每 token 理论 = **12288 bytes**；Teacher cold 前缀 = `S + Q`（S=Skill 前缀 665 tokens，Q=question suffix），Student/Base = 自身 base prompt tokens。

**B=1**

| group (cold) | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 8,380,416 | 8,380,416 | 8,380,416 | 8,417,280 | 8,417,280 | 8,417,280 | 8.03 | True/True |
| Student_merged_s0 | 540,672 | 540,672 | 540,672 | 626,688 | 626,688 | 626,688 | 0.60 | True/True |
| Base | 540,672 | 540,672 | 540,672 | 552,960 | 552,960 | 552,960 | 0.53 | True/True |

warm Teacher（Skill KV 复用后仍持有 S 前缀）：

| group | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV (warm; S cached + Q + gen) | 8,380,416 | 8,380,416 | 8,380,416 | 8,417,280 | 8,417,280 | 8,417,280 | 8.03 | True/True |

**B=8**

| group (cold) | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV | 67,043,328 | 67,043,328 | 67,043,328 | 67,338,240 | 67,338,240 | 67,338,240 | 64.22 | True/True |
| Student_merged_s0 | 4,325,376 | 4,325,376 | 4,325,376 | 5,013,504 | 5,013,504 | 5,013,504 | 4.78 | True/True |
| Base | 4,325,376 | 4,325,376 | 4,325,376 | 4,620,288 | 4,620,288 | 4,620,288 | 4.41 | True/True |

warm Teacher（Skill KV 复用后仍持有 S 前缀）：

| group | theory prefill max (B) | measured prefill max (B) | measured prefill mean (B) | theory end max (B) | measured end max (B) | measured end mean (B) | end max (MiB) | measured==padded theory (pre/end) |
|---|---|---|---|---|---|---|---|---|
| Teacher_KV (warm; S cached + Q + gen) | 67,043,328 | 67,043,328 | 67,043,328 | 67,338,240 | 67,338,240 | 67,338,240 | 64.22 | True/True |

KV 对比（Student 峰值 KV bytes vs Teacher，cold，B=8 为主、B=1 也报）：

| B | KV 指标 | Teacher (B) | Student mean (B) | 节省 | T/S | 全部 seed < Teacher |
|---|---|---|---|---|---|---|
| B=1 | 生成结束 kv_bytes_end max | 8,417,280 | 626,688 | 7,790,592 B (7.43 MiB) | 13.431× | True |
| B=1 | prefill kv_bytes_prefill max | 8,380,416 | 540,672 | 7,839,744 B (7.48 MiB) | 15.500× | True |
| B=8 | 生成结束 kv_bytes_end max | 67,338,240 | 5,013,504 | 62,324,736 B (59.44 MiB) | 13.431× | True |
| B=8 | prefill kv_bytes_prefill max | 67,043,328 | 4,325,376 | 62,717,952 B (59.81 MiB) | 15.500× | True |

> 说明：KV 理论按真实 token 计（no-pad）；实测 DynamicCache 为 padded batch 张量（left padding + 早停行继续喂 pad），故实测 = `per_token × B × (S+L+steps)`（`measured==padded theory` 两列均为 True 表示逐字节吻合）。warm Teacher 的 cache 仍含 S 前缀；Student/Base 无 Skill KV。

## 6. 输出长度与等 token 对照（固定 K 的 GPU 墙钟）

Teacher 与 Student/Base 的 EOS 输出长度可能不同（served total 受此影响）；下表用 CUDA event 给出生成到第 K 个 token（K=1/2/4/8/16/32，取 `min(K, served steps)`）的 GPU 墙钟（ms，中位 across measured rounds of round-mean），并给各组的生成 token 数。

**B=1**

| group | K=1 ms | K=2 ms | K=4 ms | K=8 ms | K=16 ms | K=32 ms | mean steps (max gen tokens) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 32.3 | 58.8 | 110.7 | 110.7 | 110.7 | 110.7 | 4.0 |
| Student_merged_s0 | 28.8 | 52.8 | 101.3 | 201.4 | 201.4 | 201.4 | 8.0 |
| Base | 29.5 | 55.7 | 55.7 | 55.7 | 55.7 | 55.7 | 2.0 |

**B=8**

| group | K=1 ms | K=2 ms | K=4 ms | K=8 ms | K=16 ms | K=32 ms | mean steps (max gen tokens) |
|---|---|---|---|---|---|---|---|
| Teacher_KV | 154.3 | 179.9 | 230.0 | 230.0 | 230.0 | 230.0 | 4.0 |
| Student_merged_s0 | 28.8 | 54.2 | 120.9 | 231.4 | 231.4 | 231.4 | 8.0 |
| Base | 31.0 | 56.2 | 105.0 | 105.0 | 105.0 | 105.0 | 4.0 |

> 读法：若某组在 K 前已全部 EOS，则该项 = 其 served GPU 墙钟（不会再增长）。等 K 墙钟只含 GPU 流时间（不含 tokenize/H2D/sync），用于剥离长度差异；H3 判定仍用 served total（预注册口径）。

## 7. 独占 GPU 证据（`shared_gpu`）

- **shared_gpu = `True`**；other_python_seen=`[24540]`；gpu_competitors_seen=`none`；error=`None`。
- 规则：shared_gpu=False required: no other python* process (Win32_Process; snapshots + 1.5s watcher), no other GPU compute app (nvidia-smi --query-compute-apps), and nvidia-smi aggregate not busy: before CUDA mem<4200MiB & util<50%; after CUDA exists mem<6200MiB & util<85%. Snapshots: before, after every (mode,batch_size,group) block, after. Formal outputs written only when shared_gpu==False.
- idle baseline：`2,402.0 MiB / util 30.0%`（before 快照，本进程尚未初始化 CUDA）。watcher（1.5 s）：12 次采样，other_python_seen=[24540, 24540, 24540, 24540, 24540, 24540, 24540, 24540, 24540, 24540, 24540, 24540]，GPU used 采样峰值=5,572 MiB / util 峰值=80.0%（含本 bench 自身）；note: 采样含本 bench 自身 GPU 占用，仅作背景，不作竞争判据。

| snapshot | time | mem MiB | util % | #other python | #gpu competitors | nvidia-smi csv (idx,name,drv,mem,used,total,util,clk,pwr,temp) |
|---|---|---|---|---|---|---|
| before | 22:12:17.221 | 2,402 | 30.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2402, 16303, 30, 3165, 9 |
| after cold B=1 Base (order 1) | 22:12:26.132 | 2,502 | 49.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2502, 16303, 49, 3165, 9 |
| after cold B=1 Teacher_KV (order 2) | 22:12:27.563 | 2,506 | 80.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2506, 16303, 80, 3157, 9 |
| after cold B=1 Student_merged_s0 (order 3) | 22:12:30.463 | 2,502 | 76.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2502, 16303, 76, 3165, 9 |
| after cold B=8 Base (order 4) | 22:12:31.839 | 2,502 | 60.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2502, 16303, 60, 3157, 9 |
| after cold B=8 Teacher_KV (order 5) | 22:12:33.370 | 2,510 | 85.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2510, 16303, 85, 3135, 1 |
| after cold B=8 Student_merged_s0 (order 6) | 22:12:36.203 | 2,505 | 77.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2505, 16303, 77, 3165, 9 |
| after warm B=1 Teacher_KV (order 7) | 22:12:37.748 | 2,517 | 77.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2517, 16303, 77, 3165, 1 |
| after warm B=8 Teacher_KV (order 8) | 22:12:39.205 | 2,862 | 80.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2862, 16303, 80, 3150, 1 |
| after | 22:12:39.561 | 2,862 | 31.0 | 1 | 1 | 0, NVIDIA GeForce RTX 5080, 621.01, 2862, 16303, 31, 3157, 1 |

- 完整快照（含全部 python 进程 cmdline、compute apps、torch allocated/reserved）见 JSON `meta.snapshots`。

## 8. 正确性 sanity

- **Prompt/判分一致性**：Skill 前缀 S=665 tokens（所有 query 相同=True）；`skill_tokens = len(teacher_ids)-len(base_ids)` = [638, 638, 638, 638, 638, 638, 638, 638]（config skill_tokens=638.0）；base prompt tokens=[44, 44, 44, 44, 44, 44, 44, 44]，teacher prompt tokens=[682, 682, 682, 682, 682, 682, 682, 682]。所有组同 greedy/同 max_new_tokens/同 `sk.extract_answer`/`sk.is_correct`。
- **Teacher prompt 确实带 Skill KV / Student 无 Skill**：Teacher 组用 `build_teacher_prompt`（S+Q）；Student/Base 用 `build_base_prompt`（仅 Q）；Teacher cold 每次请求重算完整 S+Q（cold 缓存大小 = (S+Q)×per_token）；warm 仅 Teacher 有 Skill cache。
- **Merge 等价性（Student_merged）**：独立重算 `W_eff = W_base(fp32) + (alpha/r)·B@A` 对比 merged state_dict（bf16 存储，误差仅 bf16 舍入）；非目标张量与 base 逐字节相同；merged 模型 vs base+LoRA(unmerged) 前向 logits 与 greedy token 对照：

| seed | status | targets | recompute max|Δ| | exact bf16 match | non-target diff keys | ‖ΔW‖₂ (all targets) | logits max|Δ| (prefill) | top1 match | greedy ids match (≤64 tok) |
|---|---|---|---|---|---|---|---|---|---|
| s0 | ok | 168 | 0.00389028 | 168/168 | 0 | 85.6663 | 2.324219 | 4/8 | 1/4 |

- **Student_merged 无 LoRA 额外开销**：merged 模型 `named_modules` 中无任何含 `lora` 的模块（s0: lora_modules=None (lora-unmerged has None)）；模型类 `Qwen2ForCausalLM`，仅普通 `nn.Linear`；参数量与 base 相同（见 JSON `sanity.lora_absence`）。
- **warm KV 路径正确性**：Teacher cold（完整重 prefill）vs warm（缓存 Skill 前缀 + 仅 suffix）greedy token ids：B=1: 2/2 完全一致 (all_match=True); B=8: 8/8 完全一致 (all_match=True)。
- **各组输出 / 答案（最后一轮 cold；同题同判分）**：

**B=1**（答案正确率仅 sanity：样本小，H1/H2 以 runner 全量评估为准）

| group | correct | acc | EOS stops | mean gen tokens | has answer | format_ok |
|---|---|---|---|---|---|---|
| Base | 2/2 | 100.0% | 2/2 | 2.0 | 2/2 | 2/2 |
| Teacher_KV | 2/2 | 100.0% | 2/2 | 4.0 | 2/2 | 2/2 |
| Student_merged_s0 | 0/2 | 0.0% | 0/2 | 8.0 | 0/2 | 0/2 |

**B=8**（答案正确率仅 sanity：样本小，H1/H2 以 runner 全量评估为准）

| group | correct | acc | EOS stops | mean gen tokens | has answer | format_ok |
|---|---|---|---|---|---|---|
| Base | 6/8 | 75.0% | 8/8 | 2.5 | 8/8 | 8/8 |
| Teacher_KV | 7/8 | 87.5% | 8/8 | 4.0 | 8/8 | 8/8 |
| Student_merged_s0 | 1/8 | 12.5% | 1/8 | 7.5 | 2/8 | 2/8 |

> 逐题 pred/gold 见 JSON `sanity.outputs_last_round_cold.<B>.<group>.answers`（含每题生成 token 数、finish_reason）；生成文本/token ids 见 `runs[...].generated_texts/.generated_token_ids`（仅最后一轮）。

## 9. 边界、限制与披露

- **单卡单进程、HF transformers 逐 token eager loop（sdpa）**：非 vLLM/TensorRT-LLM/连续批处理；绝对 tok/s 不代表生产引擎；H3 关心同一实现下 Teacher 与 Student 的**相对**差异（Teacher 的 cold Skill prefill 与长 KV 是真实成本）。
- **0.5B 小模型 + 0.5B 级别 KV**：decode 在 5080 级 GPU 上 launch-bound（实测 ~35–60 tok/s/stream，随并发/驱动状态波动）；因此 served total 倍率取决于生成长度与 prefill 的占比：输出越短（如 BBH 的 `Answer: True/False`，约 2–5 tokens），prefill 占比越高、total 倍率越接近 TTFT 倍率；输出越长，固定的逐 token decode 成本越会稀释 prefill 差异（详见 §2/§6 与 verdict）。这是真实测量结论，不调阈值。
- **B=8 的“请求”是 2 批之一**（8 条 query → 每轮 1 个 batch request）；B=1 每请求 1 条（2 条 query → 每轮 2 个 request）。B=1 样本为固定样本前 2 条（B=8 为前 8 条）；样本量小，H3 只作该固定子集的证据，不外推。
- **served total 受 EOS 长度影响**：Teacher（带 Skill）输出明显更短/更长均可能；已同时报生成 token 数、输出长度、等 K GPU 墙钟（§6）与 decode tok/s；未做“强制等长”生成（会改变 served 语义）。
- **warm 复用假设**：Skill 前缀完全固定且可缓存；clone/expand 计入 TTFT；不摊销 Skill 预填充（单列）；Student/Base 无 KV 可复用，warm 路径 = cold。
- **显存采样**：torch peak 精确（reset→read，组内仅本模型驻留）；nvidia-smi 为 0.08 s 采样峰值（warmup/memory pass），WDDM 下可能略低/抖动，仅作交叉印证；`shared_gpu` 的 GPU 阈值按本 bench 自身占用（≤~4.5 GiB 含桌面）留 headroom。
- **测试题泄漏/H1/H2**：由 runner/auditor 的 probe/eval/verify 负责；本 bench 只读固定 test 前 8 条用于计时与输出 sanity，不训练、不改模型、不写 runs/rollout。

## 10. 产物与复算

- `skill_kv_distill_bench.py`（本脚本）；`skill_kv_distill_bench.json`（raw：`runs` 逐请求 TTFT/total/GPU events/token 数/长度/KV bytes、`blocks` 显存与快照、`aggregate`、`memory`、`kv`、`sanity`、`verdict`、`meta`）；`skill_kv_distill_bench.md`；`skill_kv_distill_bench.log`。
- 复算：由 `runs`（`warmup=false`）按 (mode,batch_size,group,seed) 分组 → 每轮 mean → 各轮中位数 → 比值得 §3/§4；由 `runs[...].kv_bytes_*` 与 `arch.kv_per_token_bytes` 得 §5；由 `meta.snapshots`+`exclusive` 得 §7。独立 verify：`skill_kv_distill_bench_verify.py`（auditor 版为准）。
- smoke / 非正式运行写到 `skill_kv_distill_bench_smoke*`；正式运行被占/出错时写 `skill_kv_distill_bench_ABORT_shared*`，绝不覆盖正式文件。

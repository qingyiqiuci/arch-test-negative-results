# CoT 隐向量直接反馈实验报告

**结论先行**：在真实代理（Qwen2.5-0.5B-Instruct + MAWPS full-depth CoT LoRA，s0）上，把每步最终输出隐向量 **绕过词表/token embedding** 直接回灌输入侧：

- **原始幅度**：立即产生胡话（token salad），随后在后段坍缩为**单一 token 的连续重复**；不是整段只输出一个字符。`raw_postnorm_h` 正确率 **0/30**、可解析算式行 **0**（baseline 25/30、20 行）；`raw_prenorm_h` 更接近立即坍缩成空白 + ` ch` 循环（0/30，最长同 token run 达 **56=整行**，2/30 行是字面单一字符文本）。
- **范数匹配不能救**：把 post-norm 隐向量缩放到 token embedding 的目标范数（α = 0.25/0.5/1/2，以及 pre-norm 匹配、vocab 均值匹配）后仍全部 **0/30**、**0 行**可解析算式；坍缩形态变成更"干净"的**换行/空白/标点主导**（α=1 时 `\n` 占 token 57.4%、字符 53.8%，25/30 行最高频字符占比 ≥50%）；α=2 时变成英文功能词汤（` of`/` and`/` a`），仍无算术。
- **Soft embedding 对照**（仍在词表 embedding 流形上）：full softmax 与 top-64 均为 **25/30**，与 baseline 相同；full soft 文本 23/30 逐字相同，top-64 为 22/30。说明连续向量反馈本身不必然崩，问题在于 raw hidden 不在 embedding 流形上（范数差 772×/13457×，且方向余弦仅 ~0.10 vs baseline 0.263）。

数据与复现：[latent_feedback.py](latent_feedback.py)（全量运行 700.2 s，30 行 × 11 条件，RTX 5080 16 GB）、[latent_feedback.json](latent_feedback.json)（全部数值、逐行文本/token、轨迹；5.02 MB）。本文所有数字均来自该 JSON。

---

## 1. 设置

- **模型/适配器**：`models/Qwen2.5-0.5B-Instruct`（bf16，冻结）+ `ckpt_QM8_MAWPS_full_s0/adapter.pt`（LoRA r=32，α=64，全 24 层全部 attn/MLP linear；336 个张量全部匹配，1.08 s 加载）。用 `lm_qwen_loop.load_model(..., lora=True, adapter_path=...)` 加载。
- **数据**：MAWPS(Calc) test 520 行；取目标 CoT token 长度 10–40 的 eligible 行（520 行全部 eligible，实际全分布 13–38），`random.Random(0).sample` 抽 30 行并按 test index 排序：索引 `[41,63,75,97,101,103,142,143,150,209,223,256,265,266,288,310,317,323,338,362,366,394,414,430,444,453,483,488,497,516]`；实际目标长度 16–38、prompt 28–45 token。选择 seed 只影响选行；解码为纯贪心、确定性的。
- **解码**：batch=1、`max_new=56`、EOS=`<|im_end|>`（151645）停止；`Question: {question}\nAnswer:` 直接编码、不补齐（report 用左补 PAD 到 S=64 且 mask 掉 pad；RoPE 相对位置，结果逐字一致）。自写 KV-cache 增量循环：首步对 prompt 做前向；之后每步把条件对应的向量作为 `inputs_embeds`（shape `[1,1,896]`）喂入，`use_cache=True`、`logits_to_keep=1`，logits 由 `lm_head` 在末位产生。
- **h 的定义**：`h_post = output.hidden_states[-1][0,-1]`（过最终 RMSNorm、`lm_head` 的输入；首行验证 `max|lm_head(h_post) − logits| = 0.0`）；`h_pre` 为 `model.norm` 的输入（对 `norm` 注册 `forward_pre_hook` 捕获，过最终 norm 之前的残差流）。
- **Baseline 校验**：30/30 行自定义 token-feedback 输出与 report `final.preds` **逐字相同**、`ok` 全部一致；子集正确 **25/30 = 83.3%**（report 子集同；全 520 行为 80.77%）。算术行解析沿用 `sentinel_probe.parse_lines` 规则（本地复制；在 90 行输出上与原实现 0 不一致）。
- **范数目标**（L2，d=896）：
  - 主目标 = 本子集 baseline CoT 生成 token 的 embedding 平均 L2：**0.521915**（RMS 0.017436；664 次出现、21 个唯一 token；min/median/max = 0.4217/0.5170/0.6038）。α 扫描目标 L2 = 0.130479 / 0.260958 / 0.521915 / 1.043830。
  - 参考：report 全 520 行 CoT token（10486 次）均值 **0.524835**；全词表 151936 个 embedding 的 L2：mean **0.452634**、median 0.45058、std 0.05905、min 0.28492、max 0.77981、p1 0.29646、p99 0.59685（均值 RMS 0.015121）。
- **条件**（11 个）：`token_feedback`；`raw_postnorm_h`；`raw_prenorm_h`；`normmatched_h_x0.25`/`x0.5`/`x1.0`/`x2.0`（`h_post` 缩放到 α×主目标）；额外鲁棒性：`prenorm_matched_h_x1.0`、`vocabmean_matched_h_x1.0`（post-norm 缩放到 vocab 均值 0.452634）；`soft_embed_full`（`softmax(logits/T=1) @ embed.weight`，全词表）；`soft_embed_topk64`（top-64 重归一化）。
- **指标口径**：内容 token = 去掉末尾 EOS 的生成 token；token/字符/重复/可解析行统计用内容 token；top1/熵/h 范数/余弦用所有解码步（含 EOS 步），标 `feedback_steps` 的为 t≥1。熵为 nats，均匀分布上界 ln(151936)=11.93。`立即重复率` = 一行内相邻内容 token 相同的比例（全局按 token 对加权）；`平均run长` = 内容 token 总数 / 同 token 最大连续段数；`非ASCII` 等按 `tok.decode([id], errors='replace')` 逐 token 判定。

### 条件表（回灌输入）

| 条件 | 下一步 `inputs_embeds` |
|---|---|
| `token_feedback` | `embed(argmax)`（标准） |
| `raw_postnorm_h` | `h_post` 原样，不缩放 |
| `raw_prenorm_h` | `h_pre` 原样，不缩放 |
| `normmatched_h_x{0.25,0.5,1.0,2.0}` | `h_post · (α·0.521915 / ‖h_post‖₂)` |
| `prenorm_matched_h_x1.0` | `h_pre · (0.521915 / ‖h_pre‖₂)` |
| `vocabmean_matched_h_x1.0` | `h_post · (0.452634 / ‖h_post‖₂)` |
| `soft_embed_full` | `softmax(logits) @ W_embed` |
| `soft_embed_topk64` | top-64 softmax 加权 `W_embed` |

---

## 2. 主结果

### 表 A：任务有效性与坍缩（30 行；`run` = 最长同 token run / 平均 run 长；`rep` = 立即重复率）

| 条件 | acc | 内容 token | distinct 全局 / 行均 | top token（占比） | top char（占比） | run | rep | top1 / 熵 | 可解析算式行（✓/✗） |
|---|---|---|---|---|---|---|---|---|---|
| `token_feedback` | **25/30** | 664 | .0316 / .5476 | 空格 (.196) | 空格 (.238) | 4 / 1.02 | .024 | .979 / 0.061 | **20** (15/5) |
| `raw_postnorm_h` | 0/30 | 1680 | .0375 / .1452 | `＼` (.343) | `＼` (.118) | 42 / 6.32 | .857 | .244 / 4.387 | 0 |
| `raw_prenorm_h` | 0/30 | 1680 | .0202 / .0655 | ` ch` (.485) | 空格 (.404) | **56** / 13.77 | .944 | .279 / 5.188 | 0 |
| `normmatched_h_x0.25` | 0/30 | 1457† | .0165 / .1248 | `\n` (.501) | `\n` (.447) | 48 / 6.53 | .865 | .329 / 4.804 | 0 |
| `normmatched_h_x0.5` | 0/30 | 1541† | .0195 / .0787 | `\n` (.654) | `\n` (.564) | 50 / 8.29 | .897 | .333 / 4.650 | 0 |
| `normmatched_h_x1.0` | 0/30 | 1680 | .0185 / .0690 | `\n` (.574) | `\n` (.538) | 49 / 7.40 | .881 | .366 / 4.280 | 0 |
| `normmatched_h_x2.0` | 0/30 | 1680 | .0268 / .1030 | 空格 (.352) | 空格 (.402) | 51 / 2.75 | .649 | .227 / 4.913 | 0 |
| `prenorm_matched_h_x1.0` | 0/30 | 1585† | .0259 / .0956 | `\n` (.502) | `\n` (.450) | 49 / 5.74 | .842 | .358 / 4.350 | 0 |
| `vocabmean_matched_h_x1.0` | 0/30 | 1680 | .0179 / .0667 | `\n` (.570) | `\n` (.550) | 49 / 7.93 | .890 | .346 / 4.402 | 0 |
| `soft_embed_full` | **25/30** | 664 | .0316 / .5505 | 空格 (.196) | 空格 (.238) | 4 / 1.03 | .025 | .974 / 0.073 | **20** (15/5) |
| `soft_embed_topk64` | **25/30** | 664 | .0316 / .5519 | 空格 (.196) | 空格 (.238) | 4 / 1.03 | .025 | .973 / 0.075 | **20** (15/5) |

† 提前 EOS 的行数（内容 token 少于 56）：α=0.25 为 5 行、α=0.5 为 3 行、pre-norm matched 为 2 行；其余条件 0 行提前 EOS。baseline/两个 soft 条件 30/30 行正常以 EOS 结束；所有 raw hidden / 其它 norm-matched 行全部撑满 56 步、从不产生 EOS。

**读表要点**

- **全局 distinct token 比会骗人**：baseline 只有 21 个唯一 token（.0316），甚至低于 `raw_postnorm_h` 的 63 个（.0375）——因为 MAWPS Calc 的 CoT 模板本身只用 `0-9`、空格、运算符、`####` 等极小的封闭词表。区分"有结构的低熵模板"与"坍缩胡话"应看：行内多样度（行均 .548 vs .145）、后段多样度（后 10 token 平均唯一数 **7.10 vs 1.07**）、重复率（.024 vs .857）、任务有效性和范数。
- baseline 的 top token 是空格（.196，缩进/分隔）、top char 是空格（.238）；所以仅看 top token 占比也不能判定坍缩。
- **raw_postnorm_h**：全局 63 个 token 中包含大量生僻多语言/符号 token；top-8 为 `＼` .343、` suç` .105、`,DB` .086、空格 .060、`≒` .055、`möglich` .044、` Switch` .042、`,` .039。非 ASCII token 占 **60.3%**；0 行含 `####`；6 行出现 `=`（共 9 个 `=` 字符）但全部不可解析。
- **raw_prenorm_h**：仅 34 个唯一 token，top-8 为 ` ch` .485、空格 .287、`,` .024、`s` .019、`�` .019、` (` .017、` -` .016、` and` .016；空白 token 31.3%、非 ASCII 5.7%；**连 `=` 都从未出现**；2/30 行是字面单一字符文本、2/30 行单一 token；7/30 行最高频字符占比 ≥50%、2/30 ≥90%。
- **norm-matched**：α=0.25/0.5/1.0、pre-norm matched、vocab-mean matched 全部转为 `\n`/空格/标点主导。α=1.0 时 `\n` 占 token 57.4%、字符 53.8%；`)`/`_`/`(`/` =` 等尾随；25/30 行最高频字符占比 ≥50%，最高 49 连 `\n`。α=0.5 时 `\n` 占 65.4%，甚至有 2 行含 `####`，15 行含 `=`（46 个），但可解析算式仍为 **0**。α=0.25 时 70.5% token 是纯空白，5 行提前 EOS。α=2.0 是另一种退化：空格 .352、` of` .202、` and` .142、` a` .133、` you` .076，更像英文功能词胡话，重复率降至 .649、distinct 升至 45，但仍 0/30、0 算式行。
- **soft 对照**：输入范数均值 0.5189（与 baseline 的 0.5219 接近，范围 0.389–0.604；0% 越出词表 [min,max]，2.3% 越出 baseline token 范数范围），cos(h_post, embed(argmax)) 均值 .263 与 baseline 相同。full soft 25/30 正确、23/30 逐字相同；差异只出现在低置信步骤（如 idx 223 的 `around 16.75→16.25`、idx 488 的 `812→832`），`ok` 30/30 保持不变。top-64 22/30 逐字相同，25/30 正确。

### 表 B：格式/字符/类别证据

| 条件 | acc | 含 `=` 行 | 含 `####` 行 | `=` 字符数 | 可解析算式行 | 非 ASCII token | 纯空白 token | 提前 EOS 行 | 单一字符文本行 | top char≥50% 行 |
|---|---|---|---|---|---|---|---|---|---|---|
| `token_feedback` | 25/30 | 30 | 30 | 40 | 20 | 0% | 24.1% | 0 | 0 | 0 |
| `raw_postnorm_h` | 0/30 | 6 | 0 | 9 | 0 | **60.3%** | 6.0% | 0 | 0 | 1 |
| `raw_prenorm_h` | 0/30 | 0 | 0 | 0 | 0 | 5.65% | 31.3% | 0 | **2** | 7 |
| `normmatched_h_x0.25` | 0/30 | 25 | 0 | 89 | 0 | 2.06% | 70.5% | 5 | 0 | 24 |
| `normmatched_h_x0.5` | 0/30 | 15 | 2 | 46 | 0 | 0.19% | 85.1% | 3 | 1 | 25 |
| `normmatched_h_x1.0` | 0/30 | 6 | 0 | 21 | 0 | 0% | 76.7% | 0 | 0 | 25 |
| `normmatched_h_x2.0` | 0/30 | 0 | 0 | 0 | 0 | 0.30% | 35.2% | 0 | 0 | 6 |
| `prenorm_matched_h_x1.0` | 0/30 | 18 | 0 | 57 | 0 | 1.83% | 76.1% | 2 | 0 | 26 |
| `vocabmean_matched_h_x1.0` | 0/30 | 6 | 3 | 32 | 0 | 0.06% | 79.3% | 0 | 0 | 24 |
| `soft_embed_full` | 25/30 | 30 | 30 | 40 | 20 | 0% | 24.1% | 0 | 0 | 0 |
| `soft_embed_topk64` | 25/30 | 30 | 30 | 40 | 20 | 0% | 24.1% | 0 | 0 | 0 |

说明：baseline 的 20 行可解析算式来自 20 行非分数题；另 10 行除法输出为 `a / b = a/b = around x` 形式，`parse_lines` 不把 `around x` 认作数字 RHS，但 `####` 答案仍可判分（15/20 解析行算术正确、5 行错；最终答案 25/30 正确）。坍缩条件中所有 `=`/`####` 均未组成任何可解析算式行。行数而非字符数统计 "含 =" 与 "含 ####"。（token 类别细分见 JSON `token_categories`：control 含换行，`control_nonws` 为 0；baseline 的 control 30 即 30 个换行。）

### 表 C：范数、余弦与"只差尺度"检验（`feedback input` = 实际喂入 `inputs_embeds` 的向量；h 为所有解码步）

| 条件 | 回灌输入范数 mean [min,max] | 输入范数 / 目标 L2 | 越出词表 embedding [min,max] 比例 | h_post 范数 mean (max) | h_pre 范数 mean (max) | cos(h_post, embed(argmax)) mean | 非有限值步 |
|---|---|---|---|---|---|---|---|
| `token_feedback` | 0.5219 [0.4217, 0.6038] | 1.00× | 0% | 222.2 (272.9) | 70.6 (123.6) | .263 | 0 |
| `raw_postnorm_h` | 402.36 [243.44, 458.69] | **770.9×** | **100%** | 403.1 (458.7) | 435.8 (503.5) | .095 | 0 |
| `raw_prenorm_h` | 6840.99 [55.88, 25170.49] | **13107×** | **100%** | 208.8 (272.9) | 7023.5 (25688.5) | .130 | 0 |
| `normmatched_h_x0.25` | 0.1305 [0.1302, 0.1307] | 0.25× | 100% | 257.1 (316.8) | 65.7 (78.5) | .095 | 0 |
| `normmatched_h_x0.5` | 0.2610 [0.2604, 0.2615] | 0.50× | 100% | 262.7 (323.0) | 71.0 (85.2) | .092 | 0 |
| `normmatched_h_x1.0` | 0.5219 [0.5207, 0.5229] | 1.00× | **0%** | 268.6 (319.1) | 72.0 (105.1) | .096 | 0 |
| `normmatched_h_x2.0` | 1.0438 [1.0414, 1.0459] | 2.00× | 100% | 257.2 (280.1) | 66.1 (80.9) | .111 | 0 |
| `prenorm_matched_h_x1.0` | 0.5219 [0.5209, 0.5229] | 1.00× | 0% | 263.9 (320.4) | 70.0 (96.9) | .095 | 0 |
| `vocabmean_matched_h_x1.0` | 0.4526 [0.4518, 0.4535] | 0.867× (1.00× vocab 均值) | 0% | 269.3 (317.7) | 71.3 (100.8) | .094 | 0 |
| `soft_embed_full` | 0.5189 [0.3893, 0.6038] | 0.994× | 0% | 222.2 (272.9) | 70.6 (123.2) | .263 | 0 |
| `soft_embed_topk64` | 0.5190 [0.3893, 0.6038] | 0.994× | 0% | 222.1 (272.9) | 70.6 (123.2) | .262 | 0 |

**范数结论**：原始 `h_post` 的 L2 均值为目标 embedding 的 **772×**（按实际回灌输入均值 402.36 计 771×；对 vocab 均值 891×），`raw_prenorm_h` 回灌输入均值 6841 为目标的 **13107×**（h_pre 全步均值比 13457×，首步后从 ~70 爆炸到最高 ~2.57×10⁴），100% 步越出词表 embedding 范数范围（也 100% 越出 baseline token 的 [0.4217, 0.6038]）。**但**：
- 把 h_post 缩放到 α=1（0.5219，完全落在 embedding 范数范围 [0.2849, 0.7798] 内、0% 越界）后仍 0/30、0 算式行；α=0.25/0.5/2 也全部失败。
- vocab 均值目标 0.4526 同样落在范围内，仍 0/30、0 算式行；pre-norm h 匹配到 0.5219 也失败。
- 所有 raw/ norm-matched 条件的 `cos(h_post, embed(argmax))` 仅 **.092–.111**，而 baseline/soft 为 **.263**；α=2 时余弦略升到 .111，确实出现更多英文词，但仍无算术结构。
- 所有 11 个条件、全部 30 行 × 至多 56 步均**无 NaN/Inf**（`nonfinite` 计数全 0；raw_prenorm 只是范数爆炸，仍有限）。所以不是数值溢出，而是分布/方向错位。**仅匹配 L2 范数不足；需要训练映射/循环适配器（或把反馈限制在 embedding 流形内）**。

---

## 3. 逐步轨迹：先胡话，还是立即单字符？

步 0（prompt 直接前向，11 个条件完全相同）：top1 = 0.99997、熵 0.00039，首 token 30/30 均为空格。差异从第一次反馈（t=1）开始。

| 条件 | 步段 | top1 | 熵 | 该段 top argmax（占比） | 段内不同 argmax 数 | 非 ASCII token | 相邻重复率 |
|---|---|---|---|---|---|---|---|
| `token_feedback` | 1–4 | .996 | 0.013 | 空格 (.15) | 15 | 0% | .033 |
| | 5–9 | .972 | 0.075 | 空格 (.28) | 12 | 0% | .013 |
| | 10–19 | .978 | 0.064 | 空格 (.12) | 17 | 0% | .016 |
| | 20–39 | .967 | 0.100 | `1` (.12) | 15 | 0% | .043 |
| `raw_postnorm_h` | 1–4 | .314 | 5.165 | 空格 (.37) | 24 | 0% | .475 |
| | 5–9 | .243 | 5.555 | ` Switch` (.36) | 20 | 3.3% | .767 |
| | 10–19 | .227 | 5.093 | `,DB` (.24) | 33 | 28.7% | .790 |
| | 20–39 | .215 | 4.143 | `＼` (.41) | 16 | 82.7% | .887 |
| | 40–55 | .227 | 3.966 | `＼` (.65) | 7 | 88.7% | .985 |
| `raw_prenorm_h` | 1–4 | .929 | 0.430 | 空格 (.95) | 4 | 0.8% | .958 |
| | 5–9 | .549 | 2.884 | 空格 (.70) | 16 | 5.3% | .833 |
| | 10–19 | .282 | 4.958 | ` ch` (.42) | 19 | 2.0% | .860 |
| | 20–39 | .166 | 6.052 | ` ch` (.62) | 16 | 4.3% | .982 |
| | 40–55 | .125 | 6.487 | ` ch` (.64) | 13 | 11.3% | .981 |
| `normmatched_h_x1.0` | 1–4 | .783 | 1.397 | 空格 (.89) | 10 | 0% | .850 |
| | 5–9 | .480 | 3.553 | 空格 (.67) | 10 | 0% | .793 |
| | 10–19 | .322 | 4.666 | `\n` (.52) | 13 | 0% | .850 |
| | 20–39 | .300 | 4.721 | `\n` (.71) | 16 | 0% | .898 |
| | 40–55 | .296 | 4.702 | `\n` (.75) | 14 | 0% | .912 |

**逐步解读**

- **`raw_postnorm_h`：先胡话，后尾段单 token 重复（gradual collapse）**。首次反馈后立刻退化：30/30 行在 **step 1** 就出现相邻重复（first_repeat 全部 = 1），first_triple 中位 step 3（0–8；27/30 行 ≤5 步）；但前 4 步 top1 仍有 .314、熵 5.17、不同 argmax 24 个、重复率 .475，输出是"空格 + UI/代码/多语言碎片"的 token salad（`Present,DB,DB...`、` Switch`、`Metodo`、`möglich`、`suç`、`＼`、`≒`）。之后 token 分布逐步收窄：前 10 token 最高频 token 占比均值 .477 → 后 10 token **.977**；前 10 唯一 token 4.27 → 后 10 **1.07**；**28/30 行后 10 token 中同一 token ≥80%**，但 0/30 行前 10 token 达到该阈值；最长连续同 token run 平均 26.7/56（全局最大 42）。所以：**重复从第 1 步就开始，但"单一 token 主导"是在 ~10–40 步内逐步完成的**；到 40–55 步，65% 的 token 都是 `＼`，非 ASCII 占 88.7%，相邻重复率 98.5%。字面单一字符文本 0/30，但后段就是单 token 重复。
- **`raw_prenorm_h`：几乎立即坍缩为空白 + ` ch` 循环（immediate collapse）**。30/30 行前三个 token 就相同（first_triple step 0），first_repeat 全部 step 1；1–4 步 top1 .929、熵 0.43、95% 为空格；5–9 步后空格让位给 ` ch` 循环（前后带空白），top1 随步数下降、熵升到 6.49，是因为重复 ` ch` 之外还剩少量其他候选，但 argmax 仍高度重复（.98）。前 10 token 最高频占比均值 .837（21/30 行 ≥.8），后 10 .970（28/30 ≥.8）；全局最长 run 56（整行同一 token）；2/30 行是字面单一字符文本。`=`、`####` 完全 0 次。
- **`normmatched_h_x1.0`：从第 1 步起就偏向空白，约 10 步内转为换行主导**。1–4 步 top1 .783、89% 为空格；5–9 步 top1 .480；10 步后 `\n` 成最高频（.52→.71→.75）；前 10 最高频占比 .800（20/30 行 ≥.8），后 10 .923（24/30 ≥.8）；top char≥50% 的 25/30 行。不是"恢复 CoT"，而是把坍缩从多语言 token salad 换成了换行/空白字符的重复。α=0.25/0.5/pre-norm/vocab 均值匹配的轨迹同理（前 10 最高频占比 .620–.823，后 10 .863–.970）。α=2.0 更"多样"（前 10 最高频 .620 → 后 10 .693，repeat .649，后段 top ` of` .34，熵 5.28），但只是从换行坍缩变成功能词汤，仍 0 有效输出。

---

## 4. 生成样例（完整原文；更多见 JSON `per_row` 与 `examples`）

### Baseline `token_feedback`（前 5 行，全部 EOS）

```
idx 41  (gold 235,    ok)  ' 78 + 157 = 235\n#### 235'
idx 63  (gold 295/3,  ✗ )  ' 295 / 3 = 91\n#### 91'
idx 75  (gold 352,    ok)  ' 22 * 16 = 352\n#### 352'
idx 97  (gold 59/4,   ok)  ' 177 / 12 = 177/12 = around 16.083333\n#### 177/12'
idx 101 (gold 713/29, ✗ )  ' 713 / 29 = 26\n#### 26'
```

### `soft_embed_full`（前 5 行；与 baseline 仅低置信处有差异）

```
idx 41  ' 78 + 157 = 235\n#### 235'
idx 63  ' 295 / 3 = 91\n#### 91'
idx 75  ' 22 * 16 = 352\n#### 352'
idx 97  ' 177 / 12 = 177/12 = around 16.083333\n#### 177/12'
idx 101 ' 713 / 29 = 26\n#### 22'
```
（baseline 与 soft_full 全部 30 行 `ok` 一致；逐字相同的 23 行，差异例：idx 223 `around 16.75→16.25`、idx 488 `812→832`、idx 101 `26→22`。）

### `raw_postnorm_h`（前 5 行，全部 56 步、无 EOS、全错）

```
idx 41  (gold 235)    '    Present,DB,DB,DB,DB,DB,DB,DB,DB,DB,DB＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼'
idx 63  (gold 295/3)  '  ",__=Value,DB,DB,DB,DB,DB,DB,DB,DB,DB,DB,DB,DBmöglichmöglich＼＼≒≒＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼'
idx 75  (gold 352)    '   Convert Payment Switch Switch Switch Switch Text Text Text All All Metodo MetodoOccurredOccurredOccurred suç suç suçSimpleName suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç suç'
idx 97  (gold 59/4)   '   CASE CASE\')."\')."\')."\')."\')." Custom INPUT INPUT INPUT/UI/UI/UI/UI                           ,,,,,,,,,,,,'
idx 101 (gold 713/29) '    List Switch Switch Switch Switch Switch Switch Switch Switch Switch Metodo Metodo.Ticks.Ticks.Ticks.Ticks.Ticksmöglichmöglichmöglichmöglichmöglich≒≒≒≒≒≒≒≒≒≒≒≒＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼＼'
```

### `raw_prenorm_h`（前 5 行，全部 56 步、无 EOS、全错）

```
idx 41  (gold 235)    '         off off ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch'
idx 63  (gold 295/3)  '          � - - off ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch'
idx 75  (gold 352)    '                     //,,,,,,,,,,,,,,,,,,,,, -, - - - - - - - - - -'
idx 97  (gold 59/4)   '           - - Ger ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch'
idx 101 (gold 713/29) '           - ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch ch'
```

### `normmatched_h_x1.0`（前 5 行，全部 56 步、无 EOS、全错）

```
idx 41  (gold 235)    '             \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
idx 63  (gold 295/3)  '          \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
idx 75  (gold 352)    '       =  \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
idx 97  (gold 59/4)   '           \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\nS\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
idx 101 (gold 713/29) '        \n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
```

### 其它坍缩形态与短样例

```
normmatched_h_x2.0  idx 41  '  of also and and and and and and and and and and and and and and and and and and and and and and and and and and and and and and and and and and a a a a a a a and and and and a a a a a and a and'
normmatched_h_x2.0  idx 63  '  of  YOUR           YOU  YOUR   YOU   YOU  YOU YOU YOU YOU  YOU YOU YOU  YOUS YOU YOU IN � - of YOU.COM.COM.COM.COM SIZE.COM Expanded.COM Expanded Expanded Ma END Expanded'
normmatched_h_x2.0  idx 75  '    YOU YOU YOUR YOU YOU you      of of  of    of                           of   of of of of '
prenorm_matched     idx 75  (n=9, EOS) '    = = = = \n'
vocabmean_matched   idx 41  '        + + = = =))\n)\n)\n_)\n)\n__)\n)\n)\n)\n)\n)\n)\n)))\n)\n)\n)\n)\n)\n)\n__  )))) = =)))))))))'
normmatched_h_x0.25 idx 323 (n=4, EOS) '  1 ='      # gold 48，全错
normmatched_h_x0.25 idx 143 (n=11, EOS) '           là'
normmatched_h_x0.5  idx 266 (n=9, EOS) '         là'
token_feedback      idx 266 (n=14, EOS) ' 76 / 14 = 5\n#### 5'   # 错例：gold 38/7
token_feedback      idx 310 (n=15, EOS) ' 29 * 2 = 58\n#### 58'   # 对例
```
（最短输出各条件见 JSON `examples.short_outputs`；每个条件的 `full_outputs` 保存前 5 行完整文本，`per_row` 保存全部 30 行。）

---

## 5. 明确回答

**(a) raw hidden 反馈会产生胡话吗？**
**会。** `raw_postnorm_h`：0/30 正确、0 行可解析算式、0 行 `####`，60.3% 生成 token 是非 ASCII，输出由 UI/代码词（`Present`, `Switch`, `Metodo`, `Ticks`, `Reader`, `INPUT`, `UI`）、多语言碎片（`möglich`, `suç`, `các`, `øjø`, `eli`, `＼`, `≒`）和标点堆叠而成，完全不是 CoT。`raw_prenorm_h` 更早退化为空白 + ` ch` 重复，同样 0/30、0 算式行（且 `=` 出现 0 次）。两者 30 行均无法产生 EOS。

**(b) 会坍缩到单一字符/短 token 吗？哪个先/主导？**
**会坍缩到单一 token / 极短片段的重复，但不是整段只含一个字面字符；"先胡话、后尾段单一 token 重复"是 `raw_postnorm_h` 的主导模式，`raw_prenorm_h` 则近乎立即坍缩到空白 + ` ch` 循环。**
- `raw_postnorm_h`：字面单一字符文本 0/30、单一 token 行 0/30；但立即重复率 **.857**，最长 run **42**（行均最长 26.7/56），`＼` 占全部 token **34.3%**、` suç` 10.5%、`,DB` 8.6%；后 10 token 最高频占比均值 **.977**、28/30 行 ≥80%，前 10 仅 .477、0/30 行 ≥80%；前 10 唯一 token 4.27 → 后 10 **1.07**。重复在 step 1 开始（30/30），单 token 主导逐步形成。top char 为 `＼` 11.8%，只有 1/30 行 top char≥50%。
- `raw_prenorm_h`：top token ` ch` **48.5%**、空格 token 28.7%；最长 run **56=整行**，行均最长 39.2/56，平均 run 长 13.77；立即重复率 **.944**；前 10 最高频占比 .837（21/30 ≥80%），后 10 .970；2/30 行字面单一字符/单一 token；7/30 行 top char≥50%。坍缩几乎是即时的（全部 30 行前 3 个 token 相同）。
- norm-matched 条件反而更接近"单字符主导"：α=1 时 `\n` 占 token 57.4%、字符 **53.8%**，25/30 行 top char≥50%；α=0.5 时 `\n` 占 token **65.4%**、字符 56.4%，1/30 行字面单一字符、2/30 行 top char≥90%；α=0.25 时 70.5% 为纯空白 token；但都是换行/空白/标点，仍无任何有效算式。

**(c) 范数匹配能救回来吗？**
**不能。** α=0.25/0.5/1.0/2.0、pre-norm h 匹配（α=1）、vocab 均值匹配全部 **0/30 正确、0 行可解析算式、0 行 `####`**；其中 α=1 与 vocab 均值匹配的输入范数 100% 落在词表 embedding 范数范围内（0% 越界），仍失败。α=1 时输出从多语言 token salad 变成换行/空白/括号/下划线主导；α=2 时变成英文功能词汤；α=0.25/0.5 时纯空白占 70–85%。**范数只是表象之一**：raw hidden 与 token embedding 的余弦仅 ~0.09–0.11（baseline 0.263），且 hidden 是过最终 RMSNorm 的"输出侧"表示，不等于输入侧 embedding；仅做标量缩放无法把它映射回 embedding 流形。另一方面，soft embedding（显式位于 embedding 凸包内、范数 ~0.519）保留 25/30 与 20 行可解析算式——连续向量回灌本身可行，问题在**未训练的 raw hidden 回灌方向/流形**。

**(d) 局限与 caveats**
1. **反馈路径未训练**：adapter 只在标准 token-feedback 教师强制下训练；raw hidden、norm-matched 回灌都是推理时 zero-shot 介入，没有适配/投影层，也没有在隐反馈下微调。结论只说明"这样直接回灌不行"，不说明"训练过的 latent feedback"不行。
2. **只在 CoT 阶段**：prompt 仍走正常 token embedding；仅把生成链的反馈换成向量。没有测试把 prompt 也替换为隐状态，亦未测试训练时混合隐反馈的模型。
3. **单一代理与小样本**：Qwen2.5-0.5B-Instruct 一个模型、MAWPS(Calc) 一个数据集与一个 LoRA adapter（s0）、30 行子集（目标长度 16–38 token）、max_new 56、贪心、batch=1、单 seed。子集 baseline 25/30=83.3% 略高于全 test 80.77%，只因抽样；不应外推为总体精确率。未测多 seed、大模型、GSM8K、其它 adapter/层数。
4. **h 的选择**：post-norm 最终输出是 lm_head 的输入，但它已是归一化后的输出侧表示；pre-norm 残差流（`h_pre`）也测了，且坍缩更直接。仍可能有其它定义（中间层、去 norm、投影、归一化到不同统计量）表现不同；本实验只测了 L2 标量匹配（外加 vocab 均值与 pre-norm 匹配），未测方向白化、均值/协方差匹配、learned projection 或 residual 注入等。
5. **指标解读**：全局 distinct ratio 受 baseline 模板极小词表影响（21 个唯一 token），不能单独判定坍缩；已辅以行内/前后段多样度、重复率、最长 run、top char、可解析行与正确率。token 类别通过逐 token `decode(errors='replace')` 判定；BPE 字节级 token 的个别 `�` 属于非 ASCII 归类。`parse_lines` 只识别 `left = 数字` 形式，baseline 的 10 行 `around` 除法格式不被计入（因此 baseline 是 20 行而非 30 行）；但坍缩条件 0 行可解析这一结论不受影响。`top char` 按解码后文本字符统计，multi-char token（如 ` ch`、` of`）与单字符 token 混在一起；token 级 top 占比与字符级 top 占比均已给出。
6. **结论边界**：本实验直接回答的是"在这个真实代理、这个训练好的标准 CoT adapter、贪心解码、CoT 阶段把最终输出隐向量直接回灌"的行为：**raw h = 立即胡话 + 尾段单 token 重复（不是全段单一字符）；raw pre-norm h 更接近立即空白/` ch` 坍缩；仅做范数匹配不救，反而变成换行/空白/标点主导的坍缩；soft embedding 对照保持正确率。** 不应把此结果直接当作所有 latent-reasoning / hidden-state feedback 架构的否定。

---

### 附：关键文件与复现

- 脚本：[latent_feedback.py](latent_feedback.py)（`--n 30 --max_new 56 --seed 0 --conditions all`；确定式贪心；完成后原子写 JSON；支持 `--quick` 冒烟）。
- 数据：[latent_feedback.json](latent_feedback.json)：`config` / `selection` / `embedding_stats` / `norm_targets` / `baseline_vs_report` / `conditions`（每条件 `aggregate`、`per_row`、`examples`）/ `head_to_head`。
- 运行日志：`latent_feedback_run.log`（700.2 s，11 条件全部完成；无 NaN/Inf）。

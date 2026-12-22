# 67/67/67 异常审计：**真实巧合，不是同一 checkpoint / 缓存 / 输出不受 P 影响**

> 2026-12-22。用户指出：纯 P 在 120 题上三个 seed 都恰好 67，而 30 题上是 17/16/13；像评测问题（同一 checkpoint、缓存、输出不受 P 影响），建议逐题对比三份预测并核对权重哈希，查清前不要引用 55.83%。  
> 审计脚本：`arch_test/audit_p_seeds_anomaly.py`；原始结果：`arch_test/ANOMALY_67_AUDIT.json`。

## 1. 结论（先给）

**67/67/67 是三个不同 P、不同预测下的总数巧合；不是加载了同一个 checkpoint，不是缓存，也不是输出不受 P 影响。**  
但 120 题上“三 seed 都 67”只是总数相同；**正确题集合不同**：两两各有 8 题对错互换；三重交集 61/120（pairwise 交集 63）。因此 **55.83%（67/120）这个总数在核对后可以引用，但必须同时说明：3 seeds 的 correct sets 不同、67<68（=17/30 等比例）、仍远低于 token 85/120；它不是“三个 seed 各自稳定 67”的强结论。** 30 题上三 seed 是 17/16/13，与 120 题一致的结论是：**当前训练方法下纯 P 未超过 17/30，且明显低于 token**。

## 2. 权重哈希与差异（核对“是否同一 checkpoint”）

| P checkpoint | 字节数 | SHA256（前 16） | 完整哈希见 JSON |
|---|---:|---|---|
| `qwen_latent_proj_s0.pt` | 3,686,053 | `cf9ea610bc3a97e6` | `ANOMALY_67_AUDIT.json` |
| `qwen_latent_proj_s1.pt` | 3,686,053 | `f65ae6c83a7ec4bb` | 同 |
| `qwen_latent_proj_s2.pt` | 3,686,053 | `b8e70e1468c8f880` | 同 |

- 三个文件的 SHA256 完全不同；6 个参数 key（ln/fc1/fc2 的 weight/bias）**全部不同**。
- s0 vs s1 max abs diff **0.2601**；s0 vs s2 **0.2380**；s1 vs s2 **0.2629**。
- 训练时 3 seeds 使用不同初始化 + 不同 90/10 train/val 数据划分；val cos .9888/.9925/.9911，也说明不是同一模型。
- 文件存在/大小/权重都是真实不同 → **排除“加载了同一个 checkpoint”**。

## 3. 逐题预测对比（30 题 + 120 题）

审计加载 `qwen_latent_proj_seeds.json`（30 题）与 `qwen_latent_proj_seeds_120.json`（120 题）里的**每 seed 每题的 `gen_ids`、`answer`、`ok`**，不只看总数。

### 120 题（三 seed 都 67/120）

| 对比 | 对错模式不同题数 | 生成 token 序列不同题数 | 抽取答案不同题数 |
|---|---:|---:|---:|
| seed0 vs seed1 | **8** | **58 / 120** | 43 / 120 |
| seed0 vs seed2 | **8** | **61 / 120** | 45 / 120 |
| seed1 vs seed2 | **8** | **59 / 120** | 45 / 120 |

- 三 seed **生成完全相同的题只有 58/120**（48.3% 就不同）；两两答案不同 43–45 题；对错不同 8 题/对。
- 正确题集合：|s0|=|s1|=|s2|=67；pairwise 交集 **63**；三重交集 **61**；两两对错不同 8 题（即各有一半 4 题只在一边对）。
- 例子（更易看出的错/对互换）：
  - `mawps__H9Yh5q42psEgBoBY`：s0 错、s1/s2 对（答案不同）。
  - `mawps__9NybOPuMyKhM7niU`：s0 对、s1/s2 错。
  - `mawps__eNcBnyDKTzHeduId`：s0 错、s1/s2 对。
  - `mawps__yCGxfRLGUbocEjAQ`：s0 对、s2 错（s1 对/错见 JSON）。
  - 完整 8 题 discordant 列表与 3 题示例见 `ANOMALY_67_AUDIT.json` 的 `120_test.pairs.*.discordant` / `examples_diff_rows`。
- **为什么总数恰好相同**：每个 seed 在 120 题上各有 ~4 题相对另外两个“独有正确”；对错互换 8 题后净总数相同（都是 67）。120 题、每题二值对错、seed 间高度相关（同一 base/Qwen、仅 P 不同）时，总数相同的概率并不离谱；**这是可以发生的巧合，不是数据复用**。

### 30 题（17/16/13）

| 对比 | 对错模式不同题数 | 生成序列不同题数 | 答案不同题数 |
|---|---:|---:|---:|
| seed0 vs seed1 | 3 | 16 / 30 | 10 |
| seed0 vs seed2 | 4 | 17 / 30 | 12 |
| seed1 vs seed2 | 3 | 16 / 30 | 14 |

- 三 seed 生成相同仅 13/30；正确集合大小 17/16/13；pairwise 交集 15/13/13（s0/s1、s0/s2、s1/s2）；三重交集 13。
- 例如 `mawps__9NybOPuMyKhM7niU`、`mawps__twXIw90VsRcYdJC6` 在 s0 对、s1 错；`mawps__Q3nlHSCuvwrUf2ab` 在 s0 错、s1 对；`mawps__yCGxfRLGUbocEjAQ`、`mawps__3hfhsFryIncLdth1` s1 对、s2 错。→ 30 题总数差异确由不同预测造成。

## 4. 缓存/一致性核对

- `qwen_latent_proj_eval120.py` 对每个 seed 重新 `load_state_dict(P_s{seed})`、重新调用 `run_proj`（fresh KV cache，无生成缓存）；`qwen_latent_proj_seeds_120.json` 是逐 seed 评估后写入的（脚本每 seed 写盘）。
- **交叉核对**：`qwen_latent_proj_seeds_120.json` 的 seed0（P_s0）+ 120 selection，与更早 `qwen_latent_hybrid_120.json` 中 `proj`（同一 `qwen_latent_proj.pt`）的 120 题结果：**ids 顺序相同、ok 匹配 120/120、生成文本匹配 120/120**（两次独立运行/不同脚本）。→ 评测可复现，不是随机/缓存错误。
- 三 seed 之间预测不同（上表），且权重哈希不同 → **不是缓存，也不是“输出不受 P 影响”**。若输出与 P 无关，三 seed 的 gen_ids 应 120/120 相同，但实际只有 58/120 相同。

## 5. 对引用/结论的修订

- **现在可以引用 55.83%（67/120）**，但写法必须是：**“纯 P 3 seeds 在 120 题上总数巧合地都为 67/120（55.83%），但正确集合不同（pairwise 交集 63、三 seed 交集 61），这是 3 个不同 checkpoint 的真实巧合；67/120 仍低于 token 85/120（70.83%），也低于 17/30 等比例的 68/120。”**
- 不再用 120 题单一数字夸大 seed 稳定性；30 题 17/16/13 显示 seed 方差明显；**纯 latent 判据（>17/30）仍不通过**（30 题 mean 15.33；120 题 67/120）。
- 措辞收窄：**“当前训练方法（teacher-forced MSE / DAgger / 短段与 full-chain BPTT）下，Qwen 纯 latent 未超过 17/30”**，不能写成“纯隐反馈不可行”。

## 6. 文件

- `audit_p_seeds_anomaly.py`、`ANOMALY_67_AUDIT.json`（全部哈希/权重差/逐题 discordant/交集/crosscheck）
- `qwen_latent_proj_seeds.py/.json/.log`（30 题 3 seeds）、`qwen_latent_proj_eval120.py`、`qwen_latent_proj_seeds_120.json/.log`（120 题 3 seeds）
- `qwen_latent_proj_s{0,1,2}.pt`（checkpoint，本地；SHA256 记录在 JSON）
- 相关：`SEED_AUDIT.md`、`FINAL_VERDICT.md`、`NEGATIVE_RESULT_RECORD.md`

# async_dual Phase 0 pilot（单 seed=0 smoke；预注册门槛核对）
- 生成时间：2026-12-23T21:09:44+08:00
- 设备：{'device': 'cuda', 'torch': '2.9.1+cu128', 'python': '3.12.9', 'gpu': 'NVIDIA GeForce RTX 5080', 'gpu_mem_total_mib': 16275}
- 训练配置：{"optimizer": "AdamW", "steps": 400, "batch_size": 128, "lr": 0.0015, "weight_decay": 0.01, "grad_clip": 1.0, "warmup": 20, "schedule": "cosine", "min_lr_ratio": 0.05, "lambda_belief": 0.5, "loss": "CE_fast + CE_slow + lambda*CE_belief (mean over ticks / rounds; lambda=0.5)", "data_seed_base": 20261223, "data_seed_stride": 10000}
- 解析基线（测试集 1000 episodes 实测 + 解析式）：Oracle score=1.0000（解析 1.0）；B0 Bayes-reactive score=0.6501（解析 0.65）；B1 上界 16/24=0.6667。
- 理想上界（Bayes-optimal Actor，含 stale 时用 y；仅作参考，不是达标线）：T1=0.8688、B2a=0.7594、B2b=0.65、B1=0.6219、B0=0.65。

## Pilot 结果（test 1000 episodes, seeds 700000..700003; 训练/评估闭环逐 tick）

| variant | seed | score | fast_acc | slow_acc | both_acc | missed | stale | noguide | outdated | belief_acc | params | FLOPs/tick | train_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B0_reactive | 0 | 0.6516 | 1.0000 | 0.5023 | 0.5023 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0000 | 12410 | 4371.0 | 2.0 |
| B1_sync_think | 0 | 0.6235 | 0.6875 | 0.5960 | 0.5960 | 40.0 | 24.0 | 24.0 | 0.0 | 0.9980 | 12410 | 1998.3 | 8.0 |
| B2a_think2act_only | 0 | 0.6909 | 1.0000 | 0.5585 | 0.5585 | 0.0 | 88.0 | 16.0 | 72.0 | 0.9985 | 12410 | 4574.5 | 15.9 |
| B2b_act2think_only | 0 | 0.6510 | 1.0000 | 0.5015 | 0.5015 | 0.0 | 128.0 | 128.0 | 0.0 | 0.9985 | 12410 | 4574.5 | 15.8 |
| T1_async_bidir | 0 | 0.8334 | 1.0000 | 0.7621 | 0.7621 | 0.0 | 48.0 | 8.0 | 40.0 | 0.9985 | 12410 | 4574.5 | 16.8 |

## Phase 0 门槛核对

- [PASS] `B0_score_lt_0.70`: B0 score=0.6516
- [PASS] `Oracle_gt_0.95`: oracle=1.0000 (analytic 1.0)
- [PASS] `B1_score_le_0.70`: B1 score=0.6235 (prereg upper 0.6667)
- [PASS] `B1_missed_structure`: B1 missed_ticks=40.0 (expected 40)
- [PASS] `T1_missed_zero`: T1 missed_ticks=0.0
- [PASS] `T1_gt_B0`: T1=0.8334 vs B0=0.6516
- [PASS] `T1_minus_B1_ge_0.03`: T1-B1=+0.2100 (B1<=T1-3pp)
- [PASS] `no_nan`: all finite

**Phase 0 gate: PASS**

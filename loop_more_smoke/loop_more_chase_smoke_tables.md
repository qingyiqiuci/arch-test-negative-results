### #1c-A fixed-K 扫描（test acc by K；3 seeds 均值，每 K n=200）

| trainK | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 | best-K per seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fixed-3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | [5] |
| fixed-6 | 0.124 | 0.168 | 0.515 | 0.454 | 0.171 | 0.590 | 0.130 | 0.381 | 0.384 | 0.343 | [6, 6, 6] |
| fixed-9 | 0.200 | 0.000 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | [1] |

sd（3 seeds）：

| trainK | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed-3 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| fixed-6 | 0.005 | 0.005 | 0.016 | 0.008 | 0.018 | 0.042 | 0.003 | 0.062 | 0.015 | 0.038 |
| fixed-9 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

P1（峰值随训练 K 移动）：{"fixed3": {"train_k": 3, "mean_peak_k": 5, "per_seed_peak_k": [5], "n_seeds_peak_at_train_k": 0, "n_seeds": 1, "mean_peak_is_train_k": false, "pass": false}, "fixed9": {"train_k": 9, "mean_peak_k": 1, "per_seed_peak_k": [1], "n_seeds_peak_at_train_k": 0, "n_seeds": 1, "mean_peak_is_train_k": false, "pass": false}, "all_pass": false}

P2（对角线主导，次判据）：{"columns": {"3": {"values": {"fixed3": 0.0, "fixed6": 0.5149911741415659, "fixed9": 0.0}, "diag_model": "fixed3", "diag_value": 0.0, "diag_margin_vs_best_other": -0.5149911741415659, "diag_highest": false}, "6": {"values": {"fixed3": 0.0, "fixed6": 0.5904334982236227, "fixed9": 0.0}, "diag_model": "fixed6", "diag_value": 0.5904334982236227, "diag_margin_vs_best_other": 0.5904334982236227, "diag_highest": true}, "9": {"values": {"fixed3": 0.0, "fixed6": 0.38383837540944415, "fixed9": 0.0}, "diag_model": "fixed9", "diag_value": 0.0, "diag_margin_vs_best_other": -0.38383837540944415, "diag_highest": false}}, "all_pass": false}

### #1c-B random-K：step_mode learned vs none（test acc by K）

| step_mode | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none（既有 chase_main baseline） | 0.340 | 0.545 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| learned（新） | 0.200 | 0.000 | 0.000 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Δ（learned − none） | -0.140 | -0.545 | -1.000 | -1.000 | -0.833 | -1.000 | -1.000 | -1.000 | -1.000 | -1.000 |
| none sd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| learned sd | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

L1（主判据）：{"delta_mean_k1_3": -0.5614224423964819, "delta_mean_k1": -0.13971291482448578, "threshold_k1_3": 0.08, "threshold_k1": 0.05, "pass": false}

L2（护栏）：{"k_ge_6_learned_mean": [0.0, 0.0, 0.0, 0.0, 0.0], "k_ge_6_delta": [-1.0, -1.0, -1.0, -1.0, -1.0], "all_learned_k_ge_6_ge_0.95": false, "no_k_ge_6_drop_gt_0.03": false, "pass": false}

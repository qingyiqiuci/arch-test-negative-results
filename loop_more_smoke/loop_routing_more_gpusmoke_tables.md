### routing 干预：train (590, 主) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.120 | 0.120 | 0.110 | 0.120 | 0.120 | 0.110 | 0.110 | 0.110 | 0.150 | 0.190 |
| forced_loop1 | 0.120 | 0.120 | 0.110 | 0.120 | 0.110 | 0.110 | 0.120 | 0.160 | 0.150 | 0.200 |
| freeze2_only | 0.120 | 0.120 | 0.110 | 0.120 | 0.120 | 0.110 | 0.110 | 0.110 | 0.150 | 0.200 |
| freeze2_k2_readout | 0.120 | 0.120 | 0.110 | 0.120 | 0.120 | 0.110 | 0.110 | 0.110 | 0.150 | 0.190 |
| fixed_01 | 0.120 | 0.120 | 0.120 | 0.120 | 0.110 | 0.110 | 0.090 | 0.110 | 0.150 | 0.200 |
| fixed_loop1_group | 0.120 | 0.120 | 0.110 | 0.120 | 0.120 | 0.120 | 0.130 | 0.140 | 0.130 | 0.190 |
| random_all | 0.120 | 0.120 | 0.100 | 0.105 | 0.110 | 0.120 | 0.145 | 0.150 | 0.185 | 0.210 |
| random_from2 | 0.120 | 0.120 | 0.110 | 0.100 | 0.100 | 0.125 | 0.120 | 0.150 | 0.190 | 0.210 |

随机条件：draw 内 sd（跨 3 seeds 平均）：

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_all | 0.000 | 0.000 | 0.014 | 0.007 | 0.014 | 0.014 | 0.007 | 0.014 | 0.007 | 0.000 |
| random_from2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.014 | 0.007 | 0.014 | 0.014 | 0.014 | 0.000 |

A_{5..10}（K=5..10 均值，主对比窗口）：

| condition | mean | per-seed |
|---|---:|---|
| natural | 0.1317 | [0.1317] |
| forced_loop1 | 0.1417 | [0.1417] |
| freeze2_only | 0.1333 | [0.1333] |
| freeze2_k2_readout | 0.1317 | [0.1317] |
| fixed_01 | 0.1283 | [0.1283] |
| fixed_loop1_group | 0.1383 | [0.1383] |
| random_all | 0.1533 | [0.1533] |
| random_from2 | 0.1492 | [0.1492] |

### routing 干预：test (400, 次; OOD≈chance) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.200 | 0.200 | 0.200 | 0.100 | 0.100 | 0.050 | 0.050 | 0.100 | 0.100 | 0.150 |
| forced_loop1 | 0.200 | 0.200 | 0.200 | 0.100 | 0.100 | 0.050 | 0.050 | 0.100 | 0.100 | 0.150 |
| freeze2_only | 0.200 | 0.200 | 0.200 | 0.100 | 0.100 | 0.050 | 0.050 | 0.100 | 0.100 | 0.150 |
| freeze2_k2_readout | 0.200 | 0.200 | 0.200 | 0.100 | 0.100 | 0.050 | 0.050 | 0.100 | 0.100 | 0.150 |
| fixed_01 | 0.200 | 0.200 | 0.200 | 0.200 | 0.200 | 0.150 | 0.100 | 0.100 | 0.050 | 0.100 |
| fixed_loop1_group | 0.200 | 0.200 | 0.200 | 0.100 | 0.100 | 0.050 | 0.050 | 0.150 | 0.150 | 0.150 |
| random_all | 0.200 | 0.200 | 0.200 | 0.150 | 0.100 | 0.075 | 0.125 | 0.100 | 0.100 | 0.100 |
| random_from2 | 0.200 | 0.200 | 0.200 | 0.125 | 0.100 | 0.100 | 0.100 | 0.075 | 0.100 | 0.100 |

预注册对比：

```json
{
 "C0_sanity": {
  "max_abs_diff_forced_vs_freeze2_at_K2": 0.0,
  "max_abs_diff_forced_vs_freeze2k2readout_at_K2": 0.0,
  "max_abs_diff_natural_vs_freeze2_at_K1": 0.0,
  "pass": true
 },
 "C1_second_loop": {
  "a_5_10": {
   "natural": 0.1316666640341282,
   "forced_loop1": 0.14166666194796562,
   "freeze2_only": 0.13333332911133766
  },
  "freeze2_minus_forced": -0.00833333283662796,
  "freeze2_minus_forced_per_seed": [
   -0.00833333283662796
  ],
  "n_seeds_positive": 0,
  "natural_minus_freeze2_residual": -0.0016666650772094727,
  "natural_minus_freeze2_residual_per_seed": [
   -0.0016666650772094727
  ],
  "natural_minus_forced": -0.009999997913837433,
  "decision": "loop2_freeze_alone_mostly_persists",
  "residual_decision": "essentially_restored_natural",
  "rule": "d=freeze2_only-forced_loop1 on mean_{K=5..10}; d>=+.02 & 3/3 positive => loops>=3 rerouting recovers >=2pp; d<=+.005 => loop-2 freeze alone persists; else partial."
 },
 "C2_random_routing": {
  "a_5_10": {
   "natural": 0.1316666640341282,
   "forced_loop1": 0.14166666194796562,
   "random_from2": 0.14916666224598885,
   "random_all": 0.15333332928518453
  },
  "random_from2_minus_natural": 0.017499998211860657,
  "random_from2_minus_forced": 0.007500000298023224,
  "random_all_minus_natural": 0.021666665251056344,
  "random_all_minus_random_from2": 0.004166667039195687,
  "random_from2_minus_forced_per_seed": [
   0.007500000298023224
  ],
  "random_all_minus_random_from2_per_seed": [
   0.004166667039195687
  ],
  "decision": "any_rerouting_suffices",
  "rule": "r=random_from2, n=natural, f=forced_loop1 on mean_{K=5..10}; r>=n-.02 => any rerouting; elif r<f-.02 => random worse than frozen; elif r<=f+.02 => random not better than frozen; else between."
 },
 "C3_static_pairs": {
  "a_5_10": {
   "natural": 0.1316666640341282,
   "forced_loop1": 0.14166666194796562,
   "fixed_loop1_group": 0.13833333055178323,
   "fixed_01": 0.1283333289126555
  },
  "fixed_loop1_group_minus_forced": -0.0033333313961823874,
  "fixed_01_minus_forced": -0.013333333035310119,
  "fixed_loop1_group_minus_fixed_01": 0.010000001639127731,
  "decision": "both_static_pairs_reach_frozen_level",
  "rule": "descriptive: g=fixed_loop1_group, z=fixed_01, f=forced_loop1 on mean_{K=5..10}."
 }
}
```

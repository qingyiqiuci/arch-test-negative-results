### routing 干预：train (590, 主) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.175 | 0.606 | 0.941 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| forced_loop1 | 0.175 | 0.589 | 0.889 | 0.947 | 0.951 | 0.952 | 0.950 | 0.946 | 0.945 | 0.942 |
| freeze2_only | 0.175 | 0.589 | 0.921 | 0.992 | 0.997 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 |
| freeze2_k2_readout | 0.175 | 0.589 | 0.941 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| fixed_01 | 0.149 | 0.334 | 0.442 | 0.480 | 0.492 | 0.495 | 0.495 | 0.486 | 0.485 | 0.481 |
| fixed_loop1_group | 0.162 | 0.377 | 0.518 | 0.556 | 0.569 | 0.570 | 0.567 | 0.568 | 0.562 | 0.556 |
| random_all | 0.156 | 0.366 | 0.540 | 0.629 | 0.673 | 0.693 | 0.701 | 0.705 | 0.705 | 0.702 |
| random_from2 | 0.175 | 0.523 | 0.775 | 0.873 | 0.908 | 0.918 | 0.922 | 0.923 | 0.919 | 0.916 |

随机条件：draw 内 sd（跨 3 seeds 平均）：

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_all | 0.008 | 0.015 | 0.013 | 0.012 | 0.012 | 0.012 | 0.016 | 0.014 | 0.014 | 0.015 |
| random_from2 | 0.000 | 0.014 | 0.013 | 0.009 | 0.009 | 0.009 | 0.009 | 0.010 | 0.009 | 0.007 |

A_{5..10}（K=5..10 均值，主对比窗口）：

| condition | mean | per-seed |
|---|---:|---|
| natural | 1.0000 | [1.0, 1.0, 1.0] |
| forced_loop1 | 0.9477 | [0.9415, 0.9452, 0.9565] |
| freeze2_only | 0.9989 | [1.0, 1.0, 0.9966] |
| freeze2_k2_readout | 1.0000 | [1.0, 1.0, 1.0] |
| fixed_01 | 0.4891 | [0.5017, 0.4585, 0.5071] |
| fixed_loop1_group | 0.5654 | [0.5102, 0.6407, 0.5455] |
| random_all | 0.6966 | [0.6608, 0.749, 0.6801] |
| random_from2 | 0.9177 | [0.9023, 0.916, 0.9348] |

### routing 干预：test (400, 次; OOD≈chance) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.053 | 0.104 | 0.127 | 0.130 | 0.132 | 0.134 | 0.137 | 0.138 | 0.141 | 0.141 |
| forced_loop1 | 0.053 | 0.104 | 0.124 | 0.128 | 0.131 | 0.132 | 0.132 | 0.132 | 0.132 | 0.132 |
| freeze2_only | 0.053 | 0.104 | 0.125 | 0.129 | 0.133 | 0.134 | 0.136 | 0.137 | 0.138 | 0.139 |
| freeze2_k2_readout | 0.053 | 0.104 | 0.127 | 0.130 | 0.132 | 0.134 | 0.137 | 0.138 | 0.141 | 0.141 |
| fixed_01 | 0.057 | 0.077 | 0.082 | 0.089 | 0.093 | 0.093 | 0.096 | 0.097 | 0.095 | 0.097 |
| fixed_loop1_group | 0.055 | 0.073 | 0.085 | 0.091 | 0.095 | 0.091 | 0.091 | 0.091 | 0.090 | 0.092 |
| random_all | 0.058 | 0.079 | 0.095 | 0.102 | 0.107 | 0.109 | 0.111 | 0.111 | 0.112 | 0.113 |
| random_from2 | 0.053 | 0.093 | 0.114 | 0.120 | 0.122 | 0.123 | 0.126 | 0.128 | 0.129 | 0.130 |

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
   "natural": 1.0,
   "forced_loop1": 0.9477400978406268,
   "freeze2_only": 0.998870054880778
  },
  "freeze2_minus_forced": 0.05112995704015111,
  "freeze2_minus_forced_per_seed": [
   0.058474600315093994,
   0.05480227867762244,
   0.040112992127736447
  ],
  "n_seeds_positive": 3,
  "natural_minus_freeze2_residual": 0.0011299451192220422,
  "natural_minus_freeze2_residual_per_seed": [
   0.0,
   0.0,
   0.0033898353576660156
  ],
  "natural_minus_forced": 0.05225990215937315,
  "decision": "loops_ge3_natural_rerouting_recovers_ge_2pp",
  "residual_decision": "essentially_restored_natural",
  "rule": "d=freeze2_only-forced_loop1 on mean_{K=5..10}; d>=+.02 & 3/3 positive => loops>=3 rerouting recovers >=2pp; d<=+.005 => loop-2 freeze alone persists; else partial."
 },
 "C2_random_routing": {
  "a_5_10": {
   "natural": 1.0,
   "forced_loop1": 0.9477400978406268,
   "random_from2": 0.9177024371094173,
   "random_all": 0.6966384149259991
  },
  "random_from2_minus_natural": -0.08229756289058265,
  "random_from2_minus_forced": -0.030037660731209503,
  "random_all_minus_natural": -0.3033615850740009,
  "random_all_minus_random_from2": -0.22106402218341825,
  "random_from2_minus_forced_per_seed": [
   -0.03926552434762309,
   -0.02918077806631736,
   -0.02166667977968839
  ],
  "random_all_minus_random_from2_per_seed": [
   -0.24144067068894715,
   -0.1670056492090225,
   -0.25474574665228544
  ],
  "decision": "random_worse_than_frozen",
  "rule": "r=random_from2, n=natural, f=forced_loop1 on mean_{K=5..10}; r>=n-.02 => any rerouting; elif r<f-.02 => random worse than frozen; elif r<=f+.02 => random not better than frozen; else between."
 },
 "C3_static_pairs": {
  "a_5_10": {
   "natural": 1.0,
   "forced_loop1": 0.9477400978406268,
   "fixed_loop1_group": 0.5654425654146407,
   "fixed_01": 0.4890772120820152
  },
  "fixed_loop1_group_minus_forced": -0.3822975324259862,
  "fixed_01_minus_forced": -0.45866288575861164,
  "fixed_loop1_group_minus_fixed_01": 0.07636535333262545,
  "decision": "static_pairs_far_below_frozen",
  "rule": "descriptive: g=fixed_loop1_group, z=fixed_01, f=forced_loop1 on mean_{K=5..10}."
 }
}
```

### routing 干预：train (590, 主) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.087 | 0.085 | 0.088 | 0.088 | 0.088 | 0.090 | 0.090 | 0.088 | 0.086 | 0.090 |
| forced_loop1 | 0.087 | 0.085 | 0.088 | 0.088 | 0.087 | 0.089 | 0.092 | 0.089 | 0.089 | 0.088 |
| freeze2_only | 0.087 | 0.085 | 0.089 | 0.087 | 0.086 | 0.089 | 0.090 | 0.088 | 0.086 | 0.089 |
| freeze2_k2_readout | 0.087 | 0.085 | 0.088 | 0.088 | 0.088 | 0.090 | 0.090 | 0.088 | 0.086 | 0.090 |
| fixed_01 | 0.090 | 0.090 | 0.091 | 0.092 | 0.092 | 0.097 | 0.094 | 0.094 | 0.094 | 0.096 |
| fixed_loop1_group | 0.090 | 0.090 | 0.091 | 0.092 | 0.092 | 0.094 | 0.090 | 0.094 | 0.094 | 0.096 |
| random_all | 0.089 | 0.088 | 0.089 | 0.090 | 0.090 | 0.091 | 0.093 | 0.092 | 0.090 | 0.091 |
| random_from2 | 0.087 | 0.088 | 0.088 | 0.089 | 0.089 | 0.089 | 0.092 | 0.091 | 0.089 | 0.091 |

随机条件：draw 内 sd（跨 3 seeds 平均）：

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_all | 0.004 | 0.003 | 0.004 | 0.004 | 0.005 | 0.005 | 0.006 | 0.004 | 0.005 | 0.005 |
| random_from2 | 0.000 | 0.003 | 0.004 | 0.005 | 0.004 | 0.004 | 0.004 | 0.004 | 0.003 | 0.004 |

A_{5..10}（K=5..10 均值，主对比窗口）：

| condition | mean | per-seed |
|---|---:|---|
| natural | 0.0886 | [0.0906, 0.088, 0.0873] |
| forced_loop1 | 0.0890 | [0.0933, 0.0878, 0.086] |
| freeze2_only | 0.0879 | [0.0895, 0.0876, 0.0865] |
| freeze2_k2_readout | 0.0886 | [0.0906, 0.088, 0.0873] |
| fixed_01 | 0.0943 | [0.094, 0.0938, 0.0949] |
| fixed_loop1_group | 0.0934 | [0.0916, 0.0938, 0.0949] |
| random_all | 0.0910 | [0.0943, 0.0905, 0.0882] |
| random_from2 | 0.0900 | [0.0931, 0.0891, 0.0877] |

### routing 干预：test (400, 次; OOD≈chance) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.093 | 0.093 | 0.100 | 0.103 | 0.117 | 0.110 | 0.107 | 0.117 | 0.110 | 0.110 |
| forced_loop1 | 0.093 | 0.090 | 0.097 | 0.107 | 0.110 | 0.127 | 0.117 | 0.120 | 0.107 | 0.110 |
| freeze2_only | 0.093 | 0.090 | 0.107 | 0.103 | 0.117 | 0.113 | 0.113 | 0.117 | 0.110 | 0.110 |
| freeze2_k2_readout | 0.093 | 0.090 | 0.100 | 0.103 | 0.117 | 0.110 | 0.107 | 0.117 | 0.110 | 0.110 |
| fixed_01 | 0.097 | 0.093 | 0.077 | 0.083 | 0.090 | 0.100 | 0.113 | 0.100 | 0.100 | 0.100 |
| fixed_loop1_group | 0.097 | 0.093 | 0.077 | 0.083 | 0.090 | 0.110 | 0.110 | 0.107 | 0.097 | 0.100 |
| random_all | 0.099 | 0.103 | 0.106 | 0.112 | 0.114 | 0.120 | 0.113 | 0.114 | 0.116 | 0.115 |
| random_from2 | 0.093 | 0.096 | 0.103 | 0.109 | 0.116 | 0.119 | 0.118 | 0.116 | 0.116 | 0.117 |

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
   "natural": 0.0886392013894187,
   "forced_loop1": 0.08901373296976091,
   "freeze2_only": 0.0878901378148132
  },
  "freeze2_minus_forced": -0.0011235951549477124,
  "freeze2_minus_forced_per_seed": [
   -0.0037453174591064453,
   -0.00018726537624995376,
   0.0005617973705132756
  ],
  "n_seeds_positive": 1,
  "natural_minus_freeze2_residual": 0.0007490635746055102,
  "natural_minus_freeze2_residual_per_seed": [
   0.0011235959827899933,
   0.0003745307524999075,
   0.0007490639885266714
  ],
  "natural_minus_forced": -0.00037453158034220224,
  "decision": "loop2_freeze_alone_mostly_persists",
  "residual_decision": "essentially_restored_natural",
  "rule": "d=freeze2_only-forced_loop1 on mean_{K=5..10}; d>=+.02 & 3/3 positive => loops>=3 rerouting recovers >=2pp; d<=+.005 => loop-2 freeze alone persists; else partial."
 },
 "C2_random_routing": {
  "a_5_10": {
   "natural": 0.0886392013894187,
   "forced_loop1": 0.08901373296976091,
   "random_from2": 0.08999375738203524,
   "random_all": 0.09099875162873004
  },
  "random_from2_minus_natural": 0.001354555992616538,
  "random_from2_minus_forced": 0.0009800244122743357,
  "random_all_minus_natural": 0.0023595502393113366,
  "random_all_minus_random_from2": 0.0010049942466947986,
  "random_from2_minus_forced_per_seed": [
   -0.00011235835651557391,
   0.001292133579651522,
   0.0017602980136871421
  ],
  "random_all_minus_random_from2_per_seed": [
   0.0011985020091136445,
   0.0013670417169729943,
   0.0004494390139977017
  ],
  "decision": "any_rerouting_suffices",
  "rule": "r=random_from2, n=natural, f=forced_loop1 on mean_{K=5..10}; r>=n-.02 => any rerouting; elif r<f-.02 => random worse than frozen; elif r<=f+.02 => random not better than frozen; else between."
 },
 "C3_static_pairs": {
  "a_5_10": {
   "natural": 0.0886392013894187,
   "forced_loop1": 0.08901373296976091,
   "fixed_loop1_group": 0.09344569221138954,
   "fixed_01": 0.09425717799199951
  },
  "fixed_loop1_group_minus_forced": 0.004431959241628633,
  "fixed_01_minus_forced": 0.005243445022238599,
  "fixed_loop1_group_minus_fixed_01": -0.0008114857806099662,
  "decision": "both_static_pairs_reach_frozen_level",
  "rule": "descriptive: g=fixed_loop1_group, z=fixed_01, f=forced_loop1 on mean_{K=5..10}."
 }
}
```

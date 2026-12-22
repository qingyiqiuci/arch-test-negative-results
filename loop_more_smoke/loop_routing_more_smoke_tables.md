### routing 干预：train (590, 主) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.120 | 0.120 | 0.110 | 0.110 | 0.120 | 0.140 | 0.170 | 0.190 | 0.200 | 0.210 |
| forced_loop1 | 0.120 | 0.120 | 0.110 | 0.110 | 0.120 | 0.140 | 0.160 | 0.170 | 0.220 | 0.190 |
| freeze2_only | 0.120 | 0.120 | 0.110 | 0.110 | 0.120 | 0.140 | 0.160 | 0.200 | 0.210 | 0.210 |
| freeze2_k2_readout | 0.120 | 0.120 | 0.110 | 0.110 | 0.120 | 0.140 | 0.170 | 0.190 | 0.200 | 0.210 |
| fixed_01 | 0.120 | 0.120 | 0.120 | 0.110 | 0.110 | 0.100 | 0.100 | 0.110 | 0.200 | 0.210 |
| fixed_loop1_group | 0.120 | 0.120 | 0.110 | 0.120 | 0.140 | 0.150 | 0.160 | 0.150 | 0.210 | 0.230 |
| random_all | 0.120 | 0.120 | 0.110 | 0.125 | 0.145 | 0.125 | 0.135 | 0.205 | 0.205 | 0.210 |
| random_from2 | 0.120 | 0.120 | 0.115 | 0.125 | 0.130 | 0.155 | 0.160 | 0.200 | 0.210 | 0.210 |

随机条件：draw 内 sd（跨 3 seeds 平均）：

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random_all | 0.000 | 0.000 | 0.000 | 0.021 | 0.007 | 0.007 | 0.021 | 0.007 | 0.007 | 0.000 |
| random_from2 | 0.000 | 0.000 | 0.007 | 0.007 | 0.000 | 0.021 | 0.028 | 0.014 | 0.000 | 0.000 |

A_{5..10}（K=5..10 均值，主对比窗口）：

| condition | mean | per-seed |
|---|---:|---|
| natural | 0.1717 | [0.1717] |
| forced_loop1 | 0.1667 | [0.1667] |
| freeze2_only | 0.1733 | [0.1733] |
| freeze2_k2_readout | 0.1717 | [0.1717] |
| fixed_01 | 0.1383 | [0.1383] |
| fixed_loop1_group | 0.1733 | [0.1733] |
| random_all | 0.1708 | [0.1708] |
| random_from2 | 0.1775 | [0.1775] |

### routing 干预：test (400, 次; OOD≈chance) acc by K（3 seeds；random 为每 seed 10 draws 的均值）

| condition | K=1 | K=2 | K=3 | K=4 | K=5 | K=6 | K=7 | K=8 | K=9 | K=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | 0.200 | 0.200 | 0.100 | 0.050 | 0.100 | 0.100 | 0.150 | 0.150 | 0.200 | 0.200 |
| forced_loop1 | 0.200 | 0.200 | 0.100 | 0.050 | 0.100 | 0.100 | 0.150 | 0.150 | 0.200 | 0.150 |
| freeze2_only | 0.200 | 0.200 | 0.100 | 0.050 | 0.100 | 0.100 | 0.150 | 0.150 | 0.200 | 0.200 |
| freeze2_k2_readout | 0.200 | 0.200 | 0.100 | 0.050 | 0.100 | 0.100 | 0.150 | 0.150 | 0.200 | 0.200 |
| fixed_01 | 0.200 | 0.200 | 0.200 | 0.200 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| fixed_loop1_group | 0.200 | 0.200 | 0.100 | 0.050 | 0.150 | 0.150 | 0.150 | 0.150 | 0.200 | 0.200 |
| random_all | 0.200 | 0.200 | 0.175 | 0.100 | 0.075 | 0.075 | 0.175 | 0.175 | 0.100 | 0.100 |
| random_from2 | 0.200 | 0.200 | 0.150 | 0.050 | 0.050 | 0.125 | 0.175 | 0.150 | 0.125 | 0.100 |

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
   "natural": 0.17166666562358537,
   "forced_loop1": 0.16666666542490324,
   "freeze2_only": 0.17333333070079485
  },
  "freeze2_minus_forced": 0.006666665275891603,
  "freeze2_minus_forced_per_seed": [
   0.006666665275891603
  ],
  "n_seeds_positive": 1,
  "natural_minus_freeze2_residual": -0.0016666650772094727,
  "natural_minus_freeze2_residual_per_seed": [
   -0.0016666650772094727
  ],
  "natural_minus_forced": 0.005000000198682131,
  "decision": "partial_or_mixed",
  "residual_decision": "essentially_restored_natural",
  "rule": "d=freeze2_only-forced_loop1 on mean_{K=5..10}; d>=+.02 & 3/3 positive => loops>=3 rerouting recovers >=2pp; d<=+.005 => loop-2 freeze alone persists; else partial."
 },
 "C2_random_routing": {
  "a_5_10": {
   "natural": 0.17166666562358537,
   "forced_loop1": 0.16666666542490324,
   "random_from2": 0.17749999711910883,
   "random_all": 0.17083333184321722
  },
  "random_from2_minus_natural": 0.005833331495523453,
  "random_from2_minus_forced": 0.010833331694205584,
  "random_all_minus_natural": -0.0008333337803681506,
  "random_all_minus_random_from2": -0.006666665275891603,
  "random_from2_minus_forced_per_seed": [
   0.010833331694205584
  ],
  "random_all_minus_random_from2_per_seed": [
   -0.006666665275891603
  ],
  "decision": "any_rerouting_suffices",
  "rule": "r=random_from2, n=natural, f=forced_loop1 on mean_{K=5..10}; r>=n-.02 => any rerouting; elif r<f-.02 => random worse than frozen; elif r<=f+.02 => random not better than frozen; else between."
 },
 "C3_static_pairs": {
  "a_5_10": {
   "natural": 0.17166666562358537,
   "forced_loop1": 0.16666666542490324,
   "fixed_loop1_group": 0.17333333442608514,
   "fixed_01": 0.13833333303531012
  },
  "fixed_loop1_group_minus_forced": 0.006666669001181902,
  "fixed_01_minus_forced": -0.028333332389593124,
  "fixed_loop1_group_minus_fixed_01": 0.035000001390775026,
  "decision": "loop1_global_pair_matches_frozen_and_beats_01",
  "rule": "descriptive: g=fixed_loop1_group, z=fixed_01, f=forced_loop1 on mean_{K=5..10}."
 }
}
```

### D3 adaptive halt（test 2000；3 seeds 均值）

**standard**

| condition | test acc | mean loops | median wall ms | vs always_K |
|---|---:|---:|---:|---:|
| full10 | 0.5798±0.0641 | 10.00 | 60.80 | 1.390 |
| always_K | 0.8568±0.0271 | 5.52 | 43.75 | 1.000 |
| oracle_first_correct | 0.9215±0.0324 | 3.29 | - |  |
| oracle_sustained | 0.5798±0.0641 | 6.49 | - |  |
| conf | 0.5008±0.0940 | 3.96 | 39.34 | 0.898 |
| stab | 0.6432±0.0901 | 4.06 | 40.50 | 0.921 |
| head | 0.6892±0.0238 | 6.22 | 45.91 | 1.050 |

acc by cycle (all K): 0.371 0.524 0.500 0.553 0.631 0.656 0.667 0.645 0.611 0.580

acc at cycle K: 0.343 0.586 0.790 0.918 0.993 1.000 1.000 0.996 0.961 0.998

**anytime**

| condition | test acc | mean loops | median wall ms | vs always_K |
|---|---:|---:|---:|---:|
| full10 | 0.9530±0.0304 | 10.00 | 59.75 | 1.399 |
| always_K | 0.7980±0.0097 | 5.52 | 42.71 | 1.000 |
| oracle_first_correct | 0.9838±0.0089 | 2.12 | - |  |
| oracle_sustained | 0.9530±0.0304 | 2.81 | - |  |
| conf | 0.9513±0.0301 | 4.19 | 42.52 | 0.995 |
| stab | 0.9497±0.0340 | 4.98 | 37.39 | 0.879 |
| head | 0.9507±0.0353 | 3.95 | 43.11 | 1.010 |

acc by cycle (all K): 0.371 0.624 0.796 0.916 0.950 0.951 0.951 0.952 0.952 0.953

acc at cycle K: 0.247 0.515 0.654 0.649 1.000 1.000 0.995 1.000 0.924 0.998

verdict: {"primary_mode": "anytime", "criteria": {"conf": {"acc": 0.9513333241144816, "mean_loops": 4.186833222707112, "median_ms": 42.52061335245768, "vs_always_K_acc_margin": 0.1533333261807759, "vs_full10_acc_margin": -0.0016666849454244348, "loops_saved_vs_always_K": 1.3131667772928877, "wall_ratio_vs_always_K": 0.9954902877870142, "effective": false}, "stab": {"acc": 0.9496666590372721, "mean_loops": 4.984499931335449, "median_ms": 37.39393615722656, "vs_always_K_acc_margin": 0.1516666611035664, "vs_full10_acc_margin": -0.0033333500226339075, "loops_saved_vs_always_K": 0.5155000686645508, "wall_ratio_vs_always_K": 0.8754648000507992, "effective": true}, "head": {"acc": 0.9506666660308838, "mean_loops": 3.9533333778381348, "median_ms": 43.11372311909994, "vs_always_K_acc_margin": 0.1526666680971781, "vs_full10_acc_margin": -0.002333343029022217, "loops_saved_vs_always_K": 1.5466666221618652, "wall_ratio_vs_always_K": 1.009376141393824, "effective": false}}, "effective": true, "effective_criteria": ["stab"], "secondary_vs_full10": {"conf": {"acc_ok": true, "loops_ok": true, "wall_ok": true}, "stab": {"acc_ok": true, "loops_ok": true, "wall_ok": true}, "head": {"acc_ok": true, "loops_ok": true, "wall_ok": true}}}
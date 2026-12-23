### D3 adaptive halt（test 2000；3 seeds 均值）

**standard**

| condition | test acc | mean loops | median wall ms | vs always_K |
|---|---:|---:|---:|---:|
| full10 | 0.0750±0.0000 | 10.00 | 18.23 | 0.733 |
| always_K | 0.0500±0.0000 | 4.60 | 24.86 | 1.000 |
| oracle_first_correct | 0.1500±0.0000 | 8.85 | - |  |
| oracle_sustained | 0.0750±0.0000 | 9.52 | - |  |
| conf | 0.0750±0.0000 | 10.00 | 75.22 | 3.026 |
| stab | 0.0250±0.0000 | 2.00 | 2.53 | 0.102 |
| head | 0.0750±0.0000 | 9.50 | 31.56 | 1.270 |

acc by cycle (all K): 0.100 0.025 0.025 0.050 0.050 0.075 0.075 0.075 0.075 0.075

acc at cycle K: 0.200 0.000 0.000 0.000 0.167 0.000 0.000 0.000 0.000 0.000

**anytime**

| condition | test acc | mean loops | median wall ms | vs always_K |
|---|---:|---:|---:|---:|
| full10 | 0.0750±0.0000 | 10.00 | 42.31 | 2.658 |
| always_K | 0.0500±0.0000 | 4.60 | 15.92 | 1.000 |
| oracle_first_correct | 0.1500±0.0000 | 8.85 | - |  |
| oracle_sustained | 0.0750±0.0000 | 9.52 | - |  |
| conf | 0.0750±0.0000 | 10.00 | 137.41 | 8.631 |
| stab | 0.0500±0.0000 | 2.00 | 2.38 | 0.149 |
| head | 0.0750±0.0000 | 9.50 | 17.52 | 1.101 |

acc by cycle (all K): 0.100 0.050 0.025 0.050 0.050 0.075 0.075 0.075 0.075 0.075

acc at cycle K: 0.200 0.000 0.000 0.000 0.167 0.000 0.000 0.000 0.000 0.000

verdict: {"primary_mode": "anytime", "criteria": {"conf": {"acc": 0.07500000298023224, "mean_loops": 10.0, "median_ms": 137.41194999965956, "vs_always_K_acc_margin": 0.02500000223517418, "vs_full10_acc_margin": 0.0, "loops_saved_vs_always_K": -4.5, "wall_ratio_vs_always_K": 8.630943071030652, "effective": false}, "stab": {"acc": 0.05000000074505806, "mean_loops": 2.0, "median_ms": 2.3780999981681816, "vs_always_K_acc_margin": 0.0, "vs_full10_acc_margin": -0.02500000223517418, "loops_saved_vs_always_K": 3.5, "wall_ratio_vs_always_K": 0.14937016541471484, "effective": false}, "head": {"acc": 0.07500000298023224, "mean_loops": 9.5, "median_ms": 17.522900001495145, "vs_always_K_acc_margin": 0.02500000223517418, "vs_full10_acc_margin": 0.0, "loops_saved_vs_always_K": -4.0, "wall_ratio_vs_always_K": 1.1006259088284696, "effective": false}}, "effective": false, "effective_criteria": [], "secondary_vs_full10": {"conf": {"acc_ok": true, "loops_ok": false, "wall_ok": false}, "stab": {"acc_ok": false, "loops_ok": true, "wall_ok": true}, "head": {"acc_ok": true, "loops_ok": false, "wall_ok": true}}}
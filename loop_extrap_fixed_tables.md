### D4 K>10 外推 + k_emb OOD 对照（acc by readout cycle t；3 seeds 均值）

| model | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed9 (std) | 0.139 | 0.153 | 0.451 | 0.354 | 0.592 | 0.428 | 0.185 | 0.204 | 0.892 | 0.186 | 0.137 | 0.476 |
| fixed9 (kemb=trainK) | 0.129 | 0.153 | 0.503 | 0.326 | 0.570 | 0.441 | 0.167 | 0.205 | 0.892 | 0.180 | 0.137 | 0.489 |

reproduction at trainK: {"source": "loop_more_chase_summary.json -> fixed_sweep.rows[*].acc_per_seed", "per_name": {"fixed9": {"old_acc_at_trainK": [1.0, 0.7020202279090881, 0.9747474789619446], "new_acc_at_trainK": [1.0, 0.7020202279090881, 0.9747474789619446], "max_abs_diff": 0.0, "match_1e-6": true}}}
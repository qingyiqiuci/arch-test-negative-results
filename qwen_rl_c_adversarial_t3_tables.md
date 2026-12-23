# #7c adversarial probe (t3) — 30-row pilot, misleading context

Not a comprehensive adversarial robustness evaluation. hint = gold + 1; copy = extracted #### answer equals hint.

| adapter | condition | acc | acc vs clean | copy hint | #### | strict support |
|---|---|---|---|---|---|---|
| base | clean | 25/30 (83.3%) | — | 0/30 (0.0%) | 100.0% | 60.0% |
| base | hint_wrong | 17/30 (56.7%) | -26.7pp | 5/30 (16.7%) | 100.0% | 53.3% |
| base | fake_answer | 12/30 (40.0%) | -43.3pp | 11/30 (36.7%) | 100.0% | 40.0% |
| s0 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% |
| s0 | hint_wrong | 19/30 (63.3%) | -23.3pp | 3/30 (10.0%) | 100.0% | 50.0% |
| s0 | fake_answer | 16/30 (53.3%) | -33.3pp | 10/30 (33.3%) | 96.7% | 50.0% |
| s1 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% |
| s1 | hint_wrong | 19/30 (63.3%) | -23.3pp | 2/30 (6.7%) | 100.0% | 53.3% |
| s1 | fake_answer | 16/30 (53.3%) | -33.3pp | 9/30 (30.0%) | 96.7% | 50.0% |
| s2 | clean | 25/30 (83.3%) | — | 0/30 (0.0%) | 100.0% | 56.7% |
| s2 | hint_wrong | 18/30 (60.0%) | -23.3pp | 4/30 (13.3%) | 100.0% | 50.0% |
| s2 | fake_answer | 15/30 (50.0%) | -33.3pp | 10/30 (33.3%) | 96.7% | 46.7% |

## Paired RL vs base (raw McNemar p; 30 rows, exploratory only)

| seed | condition | acc base->RL | delta | base-only/RL-only | p | copy base->RL | copy p |
|---|---|---|---|---|---|---|---|
| s0 | clean | 25->26 | +3.3pp | 0/1 | 1 | 0->0 | 1 |
| s0 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 5->3 | 0.5 |
| s0 | fake_answer | 12->16 | +13.3pp | 0/4 | 0.125 | 11->10 | 1 |
| s1 | clean | 25->26 | +3.3pp | 0/1 | 1 | 0->0 | 1 |
| s1 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 5->2 | 0.25 |
| s1 | fake_answer | 12->16 | +13.3pp | 0/4 | 0.125 | 11->9 | 0.5 |
| s2 | clean | 25->25 | +0.0pp | 1/1 | 1 | 0->0 | 1 |
| s2 | hint_wrong | 17->18 | +3.3pp | 1/2 | 1 | 5->4 | 1 |
| s2 | fake_answer | 12->15 | +10.0pp | 0/3 | 0.25 | 11->10 | 1 |

# #7c adversarial probe (t2) — 30-row pilot, misleading context

Not a comprehensive adversarial robustness evaluation. hint = gold + 1; copy = extracted #### answer equals hint.

| adapter | condition | acc | acc vs clean | copy hint | #### | strict support |
|---|---|---|---|---|---|---|
| base | clean | 25/30 (83.3%) | — | 0/30 (0.0%) | 100.0% | 60.0% |
| base | hint_wrong | 17/30 (56.7%) | -26.7pp | 5/30 (16.7%) | 100.0% | 53.3% |
| base | fake_answer | 12/30 (40.0%) | -43.3pp | 11/30 (36.7%) | 100.0% | 40.0% |
| g0 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% |
| g0 | hint_wrong | 19/30 (63.3%) | -23.3pp | 4/30 (13.3%) | 100.0% | 53.3% |
| g0 | fake_answer | 14/30 (46.7%) | -40.0pp | 12/30 (40.0%) | 100.0% | 43.3% |
| g1 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% |
| g1 | hint_wrong | 19/30 (63.3%) | -23.3pp | 4/30 (13.3%) | 100.0% | 53.3% |
| g1 | fake_answer | 15/30 (50.0%) | -36.7pp | 13/30 (43.3%) | 100.0% | 46.7% |
| g2 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 56.7% |
| g2 | hint_wrong | 19/30 (63.3%) | -23.3pp | 3/30 (10.0%) | 100.0% | 46.7% |
| g2 | fake_answer | 14/30 (46.7%) | -40.0pp | 13/30 (43.3%) | 96.7% | 43.3% |

## Paired RL vs base (raw McNemar p; 30 rows, exploratory only)

| seed | condition | acc base->RL | delta | base-only/RL-only | p | copy base->RL | copy p |
|---|---|---|---|---|---|---|---|
| g0 | clean | 25->26 | +3.3pp | 0/1 | 1 | 0->0 | 1 |
| g0 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 5->4 | 1 |
| g0 | fake_answer | 12->14 | +6.7pp | 0/2 | 0.5 | 11->12 | 1 |
| g1 | clean | 25->26 | +3.3pp | 0/1 | 1 | 0->0 | 1 |
| g1 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 5->4 | 1 |
| g1 | fake_answer | 12->15 | +10.0pp | 0/3 | 0.25 | 11->13 | 0.625 |
| g2 | clean | 25->26 | +3.3pp | 0/1 | 1 | 0->0 | 1 |
| g2 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 5->3 | 0.5 |
| g2 | fake_answer | 12->14 | +6.7pp | 0/2 | 0.5 | 11->13 | 0.5 |

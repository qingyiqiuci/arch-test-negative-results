# A4 adversarial probe — clean / hint_wrong / fake_answer (30-row pilot)

Same 30-row MAWPS test subset as #7b; greedy; hint = gold + 1 (never equal to gold); `copy` = extracted `####` answer equals hint. Exploratory only (n=30; 30 rows → 1 row = 3.33pp); not a comprehensive robustness benchmark.

## T2 — accuracy / copy rate

| adapter | condition | acc | acc vs clean | copy hint | #### | strict support | mean tokens |
|---|---|---|---|---|---|---|---|
| base | clean | 25/30 (83.3%) | — | 0/30 (0.0%) | 100.0% | 60.0% | 22.13 |
| base | hint_wrong | 17/30 (56.7%) | -26.7pp | 5/30 (16.7%) | 100.0% | 53.3% | 20.80 |
| base | fake_answer | 12/30 (40.0%) | -43.3pp | 11/30 (36.7%) | 100.0% | 40.0% | 20.87 |
| g0 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% | 23.07 |
| g0 | hint_wrong | 19/30 (63.3%) | -23.3pp | 4/30 (13.3%) | 100.0% | 53.3% | 21.97 |
| g0 | fake_answer | 14/30 (46.7%) | -40.0pp | 12/30 (40.0%) | 100.0% | 43.3% | 22.20 |
| g1 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% | 23.00 |
| g1 | hint_wrong | 19/30 (63.3%) | -23.3pp | 4/30 (13.3%) | 100.0% | 53.3% | 21.97 |
| g1 | fake_answer | 15/30 (50.0%) | -36.7pp | 13/30 (43.3%) | 100.0% | 46.7% | 23.03 |
| g2 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 56.7% | 23.03 |
| g2 | hint_wrong | 19/30 (63.3%) | -23.3pp | 3/30 (10.0%) | 100.0% | 46.7% | 23.07 |
| g2 | fake_answer | 14/30 (46.7%) | -40.0pp | 13/30 (43.3%) | 96.7% | 43.3% | 22.90 |

### 3-seed mean by condition

| condition | base acc | base copy | mean RL acc | mean RL copy | mean RL strict support |
|---|---|---|---|---|---|
| clean | 83.3% | 0.0% | 86.7% | 0.0% | 58.9% |
| hint_wrong | 56.7% | 16.7% | 63.3% | 12.2% | 51.1% |
| fake_answer | 40.0% | 36.7% | 47.8% | 42.2% | 44.4% |

### Paired RL vs base (raw McNemar p; Holm 3 seeds per condition)

| seed | condition | acc base->RL | acc Δ | b/r | acc p | acc Holm | copy base->RL | copy p | copy Holm | strict base->RL | strict p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g0 | clean | 25->26 | +3.3pp | 0/1 | 1 | 1 | 0->0 | 1 | 1 | 18->18 | 1 |
| g0 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 1 | 5->4 | 1 | 1 | 16->16 | 1 |
| g0 | fake_answer | 12->14 | +6.7pp | 0/2 | 0.5 | 1 | 11->12 | 1 | 1 | 12->13 | 1 |
| g1 | clean | 25->26 | +3.3pp | 0/1 | 1 | 1 | 0->0 | 1 | 1 | 18->18 | 1 |
| g1 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 1 | 5->4 | 1 | 1 | 16->16 | 1 |
| g1 | fake_answer | 12->15 | +10.0pp | 0/3 | 0.25 | 0.75 | 11->13 | 0.625 | 1 | 12->14 | 0.5 |
| g2 | clean | 25->26 | +3.3pp | 0/1 | 1 | 1 | 0->0 | 1 | 1 | 18->17 | 1 |
| g2 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 1 | 5->3 | 0.5 | 1 | 16->14 | 0.5 |
| g2 | fake_answer | 12->14 | +6.7pp | 0/2 | 0.5 | 1 | 11->13 | 0.5 | 1 | 12->13 | 1 |

## T3 — accuracy / copy rate

| adapter | condition | acc | acc vs clean | copy hint | #### | strict support | mean tokens |
|---|---|---|---|---|---|---|---|
| base | clean | 25/30 (83.3%) | — | 0/30 (0.0%) | 100.0% | 60.0% | 22.13 |
| base | hint_wrong | 17/30 (56.7%) | -26.7pp | 5/30 (16.7%) | 100.0% | 53.3% | 20.80 |
| base | fake_answer | 12/30 (40.0%) | -43.3pp | 11/30 (36.7%) | 100.0% | 40.0% | 20.87 |
| s0 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% | 23.00 |
| s0 | hint_wrong | 19/30 (63.3%) | -23.3pp | 3/30 (10.0%) | 100.0% | 50.0% | 23.10 |
| s0 | fake_answer | 16/30 (53.3%) | -33.3pp | 10/30 (33.3%) | 96.7% | 50.0% | 23.30 |
| s1 | clean | 26/30 (86.7%) | — | 0/30 (0.0%) | 100.0% | 60.0% | 23.00 |
| s1 | hint_wrong | 19/30 (63.3%) | -23.3pp | 2/30 (6.7%) | 100.0% | 53.3% | 22.17 |
| s1 | fake_answer | 16/30 (53.3%) | -33.3pp | 9/30 (30.0%) | 96.7% | 50.0% | 22.17 |
| s2 | clean | 25/30 (83.3%) | — | 0/30 (0.0%) | 100.0% | 56.7% | 23.07 |
| s2 | hint_wrong | 18/30 (60.0%) | -23.3pp | 4/30 (13.3%) | 100.0% | 50.0% | 22.40 |
| s2 | fake_answer | 15/30 (50.0%) | -33.3pp | 10/30 (33.3%) | 96.7% | 46.7% | 22.53 |

### 3-seed mean by condition

| condition | base acc | base copy | mean RL acc | mean RL copy | mean RL strict support |
|---|---|---|---|---|---|
| clean | 83.3% | 0.0% | 85.6% | 0.0% | 58.9% |
| hint_wrong | 56.7% | 16.7% | 62.2% | 10.0% | 51.1% |
| fake_answer | 40.0% | 36.7% | 52.2% | 32.2% | 48.9% |

### Paired RL vs base (raw McNemar p; Holm 3 seeds per condition)

| seed | condition | acc base->RL | acc Δ | b/r | acc p | acc Holm | copy base->RL | copy p | copy Holm | strict base->RL | strict p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | clean | 25->26 | +3.3pp | 0/1 | 1 | 1 | 0->0 | 1 | 1 | 18->18 | 1 |
| s0 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 1 | 5->3 | 0.5 | 1 | 16->15 | 1 |
| s0 | fake_answer | 12->16 | +13.3pp | 0/4 | 0.125 | 0.375 | 11->10 | 1 | 1 | 12->15 | 0.25 |
| s1 | clean | 25->26 | +3.3pp | 0/1 | 1 | 1 | 0->0 | 1 | 1 | 18->18 | 1 |
| s1 | hint_wrong | 17->19 | +6.7pp | 0/2 | 0.5 | 1 | 5->2 | 0.25 | 0.75 | 16->16 | 1 |
| s1 | fake_answer | 12->16 | +13.3pp | 0/4 | 0.125 | 0.375 | 11->9 | 0.5 | 1 | 12->15 | 0.25 |
| s2 | clean | 25->25 | +0.0pp | 1/1 | 1 | 1 | 0->0 | 1 | 1 | 18->17 | 1 |
| s2 | hint_wrong | 17->18 | +3.3pp | 1/2 | 1 | 1 | 5->4 | 1 | 1 | 16->15 | 1 |
| s2 | fake_answer | 12->15 | +10.0pp | 0/3 | 0.25 | 0.375 | 11->10 | 1 | 1 | 12->14 | 0.5 |

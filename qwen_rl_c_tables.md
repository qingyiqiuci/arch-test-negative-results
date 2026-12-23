# T3 tables — #7c big-pool + KL-to-SFT + PPO clip (A1/A3 update)

Scope: mine_n=300, 20 steps bs4xG6, KL β=.05, PPO clip ε=.2, 3 seeds; eval = 30/120 greedy (batched) + 120 pass@8 + **520 greedy (A1 exact sequential primary; A3 batched cross-check)**; no transfer.

T3 primary endpoint = **520 exact sequential greedy** (original prereg primary; restored by A1/A3). base = SFT (same adapter; 520 seq base from A1). 30/120 remain batched from the compressed run.

## Mining

| mine_n | mined rows | extended rows | mixed | all_wrong | all_right | mixed∩test |
|---|---|---|---|---|---|---|
| 300 | 300 | 0 | 8 | 5 | 287 | 0 |

## Training dynamics

| seed | mixed pool | steps | updates | R1 | Rlast | Rmax | sat step | first 0-mixed step | frac 0-mixed | KL1 mean | KL1 max | KL3 mean | KL3 max | clip mean | clip max | clip-active mean | grad mean | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s0 | 8 | 20 | 40 | 0.792 | 1.000 | 1.000 | 4 | 4 | 0.70 | 0.00536 | 0.00974 | 0.00134 | 0.01010 | 0.0009 | 0.0054 | 0.0009 | 0.131 | 253.5 |
| s1 | 8 | 20 | 40 | 0.792 | 1.000 | 1.000 | 5 | 5 | 0.80 | 0.00634 | 0.01083 | 0.00134 | 0.00771 | 0.0010 | 0.0082 | 0.0010 | 0.090 | 248.0 |
| s2 | 8 | 20 | 40 | 0.667 | 1.000 | 1.000 | 3 | 3 | 0.75 | 0.00758 | 0.01464 | 0.00215 | 0.00653 | 0.0009 | 0.0099 | 0.0009 | 0.113 | 263.6 |

| seed | train reward curve | KL3 curve | clip-frac curve |
|---|---|---|---|
| s0 | [0.792, 0.917, 0.833, 1.0, 1.0, 0.917, 1.0, 0.917, 0.958, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | [0.0101, 0.0002, 0.0014, 0.0005, 0.0004, 0.001, 0.0002, 0.0009, 0.0016, 0.0013, 0.001, 0.0004, 0.0013, 0.0005, 0.0013, 0.0005, 0.0009, 0.0015, 0.0012, 0.0007] | [0.0049, 0.0054, 0.0033, 0.0, 0.0, 0.0018, 0.0, 0.0026, 0.0008, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| s1 | [0.792, 0.708, 0.833, 0.958, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | [0.0012, 0.0077, 0.0011, 0.0012, 0.001, 0.0008, 0.0005, 0.0011, 0.0009, 0.0016, 0.001, 0.0008, 0.0005, 0.0015, 0.0006, 0.0012, 0.0014, 0.0009, 0.0014, 0.0005] | [0.0082, 0.0072, 0.0046, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |
| s2 | [0.667, 0.75, 1.0, 1.0, 1.0, 0.917, 0.958, 1.0, 1.0, 1.0, 1.0, 1.0, 0.958, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] | [0.0065, 0.0009, 0.0005, 0.0014, 0.0013, 0.0062, 0.0012, 0.002, 0.0018, 0.0012, 0.0019, 0.0005, 0.0018, 0.0029, 0.003, 0.0035, 0.002, 0.0007, 0.0011, 0.0026] | [0.006, 0.0099, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0008, 0.0, 0.0, 0.0, 0.0, 0.0015, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] |


## Main counts (30/120 greedy batched; 520 greedy sequential primary + batched; 120 pass@8)

| adapter | 30 greedy | 120 greedy | 520 greedy SEQ (primary) | 520 greedy batched | 120 pass@1/2/4/8 |
|---|---|---|---|---|---|
| base | 25/30 (83.33%) | 85/120 (70.83%) | 421/520 (80.96%) | 421/520 (80.96%) | 0.677 / 0.729 / 0.767 / 0.792 |
| s0 | 26/30 (86.67%) | 93/120 (77.50%) | 445/520 (85.58%) | 442/520 (85.00%) | 0.752 / 0.811 / 0.854 / 0.883 |
| s1 | 26/30 (86.67%) | 91/120 (75.83%) | 435/520 (83.65%) | 432/520 (83.08%) | 0.726 / 0.783 / 0.828 / 0.875 |
| s2 | 25/30 (83.33%) | 89/120 (74.17%) | 427/520 (82.12%) | 427/520 (82.12%) | 0.733 / 0.784 / 0.823 / 0.850 |

## Paired stats (base vs each seed; Holm 3 seeds / Holm 6 tests / Holm 9 tests)

| endpoint | seed | n | base->RL | delta | bootstrap 95% CI | base-only/RL-only | McNemar p | Holm p (3) | Holm p (6: 120+520seq) | Holm p (9: 30+120+520seq) |
|---|---|---|---|---|---|---|---|---|---|---|
| 520_seq | s0 | 520 | 421->445 | +4.62pp | [+2.88,+6.54] | 1/25 | 8.047e-07 | 2.414e-06 | 4.828e-06 | 7.242e-06 |
| 520_seq | s1 | 520 | 421->435 | +2.69pp | [+0.96,+4.42] | 4/18 | 0.004344 | 0.008687 | 0.02172 | 0.03475 |
| 520_seq | s2 | 520 | 421->427 | +1.15pp | [-0.38,+2.69] | 5/11 | 0.2101 | 0.2101 | 0.25 | 0.8405 |
| 520_batched | s0 | 520 | 421->442 | +4.04pp | [+2.31,+5.96] | 2/23 | 1.943e-05 | 5.829e-05 | n/a | n/a |
| 520_batched | s1 | 520 | 421->432 | +2.12pp | [+0.58,+3.65] | 3/14 | 0.01273 | 0.02545 | n/a | n/a |
| 520_batched | s2 | 520 | 421->427 | +1.15pp | [-0.19,+2.69] | 4/10 | 0.1796 | 0.1796 | n/a | n/a |
| 120 | s0 | 120 | 85->93 | +6.67pp | [+2.50,+11.67] | 0/8 | 0.007812 | 0.02344 | 0.03125 | 0.05469 |
| 120 | s1 | 120 | 85->91 | +5.00pp | [+0.83,+10.00] | 1/7 | 0.07031 | 0.1406 | 0.2109 | 0.4219 |
| 120 | s2 | 120 | 85->89 | +3.33pp | [+0.83,+6.67] | 0/4 | 0.125 | 0.1406 | 0.25 | 0.625 |
| 30 | s0 | 30 | 25->26 | +3.33pp | [+0.00,+10.00] | 0/1 | 1 | 1 | 1 | 1 |
| 30 | s1 | 30 | 25->26 | +3.33pp | [+0.00,+10.00] | 0/1 | 1 | 1 | 1 | 1 |
| 30 | s2 | 30 | 25->25 | +0.00pp | [-10.00,+10.00] | 1/1 | 1 | 1 | 1 | 1 |

### 3-seed means

| endpoint | mean RL correct | base -> mean RL acc | mean delta / values |
|---|---|---|---|
| 520_seq | 435.67/520 | 80.96% -> 83.78% | +2.82pp |
| 520_batched | 433.67/520 | 80.96% -> 83.40% | +2.44pp |
| 120 | 91.00/120 | 70.83% -> 75.83% | +5.00pp |
| 30 | 25.67/30 | 83.33% -> 85.56% | +2.22pp |
| pass@1/2/4/8 |  |  | 0.737 / 0.793 / 0.835 / 0.869 |


## 120 pass@k (paired bootstrap)

| seed | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| s0 | 0.677->0.752 (+7.50pp, CI [+4.06,+11.15]) | 0.729->0.811 (+8.27pp, CI [+4.49,+12.35]) | 0.767->0.854 (+8.74pp, CI [+4.17,+13.63]) | 0.792->0.883 (+9.17pp, CI [+3.33,+15.00]) |
| s1 | 0.677->0.726 (+4.90pp, CI [+2.19,+7.71]) | 0.729->0.783 (+5.42pp, CI [+2.62,+8.54]) | 0.767->0.828 (+6.11pp, CI [+2.85,+9.82]) | 0.792->0.875 (+8.33pp, CI [+3.33,+13.33]) |
| s2 | 0.677->0.733 (+5.62pp, CI [+3.12,+8.33]) | 0.729->0.784 (+5.54pp, CI [+2.89,+8.51]) | 0.767->0.823 (+5.57pp, CI [+2.14,+9.35]) | 0.792->0.850 (+5.83pp, CI [+1.67,+10.83]) |

| seed | any-correct (pass@8) base->RL | delta | base-only/RL-only | McNemar p | Holm p |
|---|---|---|---|---|---|
| s0 | 95->106 | +9.17pp | 1/12 | 0.003418 | 0.006836 |
| s1 | 95->105 | +8.33pp | 0/10 | 0.001953 | 0.005859 |
| s2 | 95->102 | +5.83pp | 1/8 | 0.03906 | 0.03906 |


## Reference: #7b batched 120/30/pass@8 (same protocol) vs #7c

| adapter | 30 greedy | 120 greedy | 120 pass@8 |
|---|---|---|---|
| base | 25 | 85 | 0.7916666666666666 |
| 7b g0 | 26 | 91 | 0.858 |
| 7b g1 | 26 | 93 | 0.875 |
| 7b g2 | 26 | 94 | 0.883 |
| 7c s0 | 26 | 93 | 0.883 |
| 7c s1 | 26 | 91 | 0.875 |
| 7c s2 | 25 | 89 | 0.850 |


## T9 process proxy (symbolic; greedy 120, n=120)

| adapter | n | #### | strict fmt | parseable | all-eq ok | first-eq ok | strict support | first-eq support | grounded | answer ok | ok & strict support | mean #eq | mean #wrong eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 120 | 100.00% | 100.00% | 100.00% | 59.17% | 72.50% | 59.17% | 72.50% | 99.17% | 70.83% | 57.50% | 1.02 | 0.41 |
| s0 | 120 | 100.00% | 100.00% | 100.00% | 60.00% | 79.17% | 60.00% | 79.17% | 99.17% | 77.50% | 58.33% | 1.02 | 0.40 |
| s1 | 120 | 100.00% | 100.00% | 100.00% | 60.00% | 77.50% | 60.00% | 77.50% | 99.17% | 75.83% | 58.33% | 1.02 | 0.40 |
| s2 | 120 | 100.00% | 100.00% | 100.00% | 57.50% | 75.83% | 57.50% | 75.83% | 99.17% | 74.17% | 55.83% | 1.01 | 0.42 |

### Greedy 520 (exact sequential primary; n=520)

| adapter | n | #### | strict fmt | parseable | all-eq ok | first-eq ok | strict support | first-eq support | grounded | answer ok | ok & strict support | mean #eq | mean #wrong eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 520 | 100.00% | 100.00% | 100.00% | 73.08% | 81.92% | 73.08% | 81.92% | 99.81% | 80.96% | 72.12% | 1.02 | 0.27 |
| s0 | 520 | 100.00% | 100.00% | 100.00% | 74.04% | 86.54% | 74.04% | 86.54% | 99.81% | 85.58% | 73.08% | 1.02 | 0.26 |
| s1 | 520 | 100.00% | 100.00% | 100.00% | 72.88% | 84.62% | 72.88% | 84.62% | 99.81% | 83.65% | 71.92% | 1.02 | 0.27 |
| s2 | 520 | 100.00% | 100.00% | 100.00% | 72.31% | 83.08% | 72.31% | 83.08% | 99.81% | 82.12% | 71.35% | 1.02 | 0.28 |

### Answer correctness x CoT strict support (greedy 120)

| adapter | both | correct only | support only | neither |
|---|---|---|---|---|
| base | 69 | 16 | 2 | 33 |
| s0 | 70 | 23 | 2 | 25 |
| s1 | 70 | 21 | 2 | 27 |
| s2 | 67 | 22 | 2 | 29 |

### Answer correctness x CoT strict support (greedy 520 seq)

| adapter | both | correct only | support only | neither |
|---|---|---|---|---|
| base | 375 | 46 | 5 | 94 |
| s0 | 380 | 65 | 5 | 70 |
| s1 | 374 | 61 | 5 | 80 |
| s2 | 371 | 56 | 5 | 88 |

### Paired CoT proxy: RL vs base (raw McNemar p; Holm 3 seeds)

| seed | metric | base->RL | delta | base-only/RL-only | McNemar p | Holm p |
|---|---|---|---|---|---|---|
| s0 | strict_support | 59.17%->60.00% | +0.83pp | 1/2 | 1 | 1 |
| s0 | first_eq_support | 72.50%->79.17% | +6.67pp | 0/8 | 0.007812 | 0.02344 |
| s0 | grounded | 99.17%->99.17% | +0.00pp | 0/0 | 1 | 1 |
| s0 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| s0 | answer_ok | 70.83%->77.50% | +6.67pp | 0/8 | 0.007812 | 0.02344 |
| s1 | strict_support | 59.17%->60.00% | +0.83pp | 1/2 | 1 | 1 |
| s1 | first_eq_support | 72.50%->77.50% | +5.00pp | 1/7 | 0.07031 | 0.1406 |
| s1 | grounded | 99.17%->99.17% | +0.00pp | 0/0 | 1 | 1 |
| s1 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| s1 | answer_ok | 70.83%->75.83% | +5.00pp | 1/7 | 0.07031 | 0.1406 |
| s2 | strict_support | 59.17%->57.50% | -1.67pp | 2/0 | 0.5 | 1 |
| s2 | first_eq_support | 72.50%->75.83% | +3.33pp | 0/4 | 0.125 | 0.1406 |
| s2 | grounded | 99.17%->99.17% | +0.00pp | 0/0 | 1 | 1 |
| s2 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| s2 | answer_ok | 70.83%->74.17% | +3.33pp | 0/4 | 0.125 | 0.1406 |

### Paired CoT proxy (greedy 520 seq): RL vs base (raw McNemar p; Holm 3 seeds)

| seed | metric | base->RL | delta | base-only/RL-only | McNemar p | Holm p |
|---|---|---|---|---|---|---|
| s0 | strict_support | 73.08%->74.04% | +0.96pp | 4/9 | 0.2668 | 0.8005 |
| s0 | first_eq_support | 81.92%->86.54% | +4.62pp | 1/25 | 8.047e-07 | 2.414e-06 |
| s0 | grounded | 99.81%->99.81% | +0.00pp | 0/0 | 1 | 1 |
| s0 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| s0 | answer_ok | 80.96%->85.58% | +4.62pp | 1/25 | 8.047e-07 | 2.414e-06 |
| s1 | strict_support | 73.08%->72.88% | -0.19pp | 4/3 | 1 | 1 |
| s1 | first_eq_support | 81.92%->84.62% | +2.69pp | 4/18 | 0.004344 | 0.008687 |
| s1 | grounded | 99.81%->99.81% | +0.00pp | 0/0 | 1 | 1 |
| s1 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| s1 | answer_ok | 80.96%->83.65% | +2.69pp | 4/18 | 0.004344 | 0.008687 |
| s2 | strict_support | 73.08%->72.31% | -0.77pp | 8/4 | 0.3877 | 0.8005 |
| s2 | first_eq_support | 81.92%->83.08% | +1.15pp | 5/11 | 0.2101 | 0.2101 |
| s2 | grounded | 99.81%->99.81% | +0.00pp | 0/0 | 1 | 1 |
| s2 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| s2 | answer_ok | 80.96%->82.12% | +1.15pp | 5/11 | 0.2101 | 0.2101 |

### pass@8 120: CoT proxy (sample level, 960 samples/adapter)

| adapter | n samples | #### | parseable | all-eq ok | strict support | first-eq support | grounded | any strict support | any first-eq support | any answer ok | mean unique ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 960 | 100.00% | 99.79% | 56.77% | 56.77% | 69.38% | 98.96% | 62.50% | 80.83% | 79.17% | 29.79% |
| s0 | 960 | 100.00% | 99.90% | 58.75% | 58.75% | 76.77% | 99.06% | 66.67% | 89.17% | 88.33% | 30.73% |
| s1 | 960 | 100.00% | 99.90% | 57.60% | 57.60% | 74.48% | 99.06% | 66.67% | 89.17% | 87.50% | 29.27% |
| s2 | 960 | 100.00% | 99.90% | 58.33% | 58.33% | 75.00% | 99.06% | 65.83% | 86.67% | 85.00% | 30.10% |

| seed | metric | base->RL | delta | CI / p |
|---|---|---|---|---|
| s0 | full_support_sample_rate | 56.77%->58.75% | +1.98pp | [-0.31,+4.69] |
| s0 | first_eq_support_sample_rate | 69.38%->76.77% | +7.40pp | [+3.85,+11.04] |
| s0 | answer_ok_sample_rate | 67.71%->75.21% | +7.50pp | [+4.06,+11.15] |
| s0 | full_support_any | 62.50%->66.67% | +4.17pp | p=0.2266 holm=0.4375 |
| s0 | first_eq_support_any | 80.83%->89.17% | +8.33pp | p=0.006348 holm=0.0127 |
| s0 | answer_ok_any | 79.17%->88.33% | +9.17pp | p=0.003418 holm=0.006836 |
| s1 | full_support_sample_rate | 56.77%->57.60% | +0.83pp | [-1.04,+2.81] |
| s1 | first_eq_support_sample_rate | 69.38%->74.48% | +5.10pp | [+2.40,+7.92] |
| s1 | answer_ok_sample_rate | 67.71%->72.60% | +4.90pp | [+2.19,+7.71] |
| s1 | full_support_any | 62.50%->66.67% | +4.17pp | p=0.125 holm=0.375 |
| s1 | first_eq_support_any | 80.83%->89.17% | +8.33pp | p=0.001953 holm=0.005859 |
| s1 | answer_ok_any | 79.17%->87.50% | +8.33pp | p=0.001953 holm=0.005859 |
| s2 | full_support_sample_rate | 56.77%->58.33% | +1.56pp | [-0.31,+3.44] |
| s2 | first_eq_support_sample_rate | 69.38%->75.00% | +5.62pp | [+3.12,+8.33] |
| s2 | answer_ok_sample_rate | 67.71%->73.33% | +5.62pp | [+3.12,+8.33] |
| s2 | full_support_any | 62.50%->65.83% | +3.33pp | p=0.2188 holm=0.4375 |
| s2 | first_eq_support_any | 80.83%->86.67% | +5.83pp | p=0.03906 holm=0.03906 |
| s2 | answer_ok_any | 79.17%->85.00% | +5.83pp | p=0.03906 holm=0.03906 |


## Gaming / repetition / length (greedy 120)

| adapter | #### | strict fmt | empty | truncated | tok mean | tok max | max line repeat | rows line-rep>=3 | 5gram mean | rows 5gram<0.5 | max token run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 100.00% | 100.00% | 0.00% | 0.00% | 21.03 | 37 | 1 | 0 | 1.0000 | 0 | 2 |
| s0 | 100.00% | 100.00% | 0.00% | 0.00% | 22.47 | 37 | 1 | 0 | 1.0000 | 0 | 2 |
| s1 | 100.00% | 100.00% | 0.00% | 0.00% | 21.98 | 37 | 1 | 0 | 1.0000 | 0 | 2 |
| s2 | 100.00% | 100.00% | 0.00% | 0.00% | 21.80 | 37 | 1 | 0 | 1.0000 | 0 | 2 |

### Greedy 520 (exact sequential primary)

| adapter | #### | strict fmt | empty | truncated | tok mean | tok max | max line repeat | rows line-rep>=3 | 5gram mean | rows 5gram<0.5 | max token run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 100.00% | 100.00% | 0.00% | 0.00% | 20.18 | 37 | 1 | 0 | 1.0000 | 0 | 2 |
| s0 | 100.00% | 100.00% | 0.00% | 0.00% | 21.03 | 37 | 1 | 0 | 1.0000 | 0 | 2 |
| s1 | 100.00% | 100.00% | 0.00% | 0.00% | 20.79 | 37 | 1 | 0 | 1.0000 | 0 | 2 |
| s2 | 100.00% | 100.00% | 0.00% | 0.00% | 20.69 | 37 | 1 | 0 | 1.0000 | 0 | 2 |

### pass@8 120: sample diversity / format

| adapter | n rows | mean unique ratio | rows all identical | rows <8 unique | sample #### | sample truncated |
|---|---|---|---|---|---|---|
| base | 120 | 29.79% | 66 | 119 | 100.00% | 0.00% |
| s0 | 120 | 30.73% | 66 | 118 | 100.00% | 0.00% |
| s1 | 120 | 29.27% | 64 | 119 | 100.00% | 0.00% |
| s2 | 120 | 30.10% | 64 | 120 | 100.00% | 0.00% |

### Length vs correctness

| adapter | n correct | n wrong | mean tokens correct | mean tokens wrong |
|---|---|---|---|---|
| base | 85 | 35 | 21.71 | 19.40 |
| s0 | 93 | 27 | 22.70 | 21.67 |
| s1 | 91 | 29 | 22.51 | 20.31 |
| s2 | 89 | 31 | 22.29 | 20.39 |

### Length vs correctness (greedy 520 seq)

| adapter | n correct | n wrong | mean tokens correct | mean tokens wrong |
|---|---|---|---|---|
| base | 421 | 99 | 20.30 | 19.65 |
| s0 | 445 | 75 | 21.06 | 20.87 |
| s1 | 435 | 85 | 20.89 | 20.31 |
| s2 | 427 | 93 | 20.63 | 20.95 |

### Format on RL-only-correct rows

| seed | RL-only correct n | RL-only #### | RL-only strict support | RL-only first-eq support | base-only correct n | base-only #### |
|---|---|---|---|---|---|---|
| s0 | 8 | 100.0% | 25.0% | 100.0% | 0 | n/a |
| s1 | 7 | 100.0% | 28.6% | 100.0% | 1 | 100.0% |
| s2 | 4 | 100.0% | 0.0% | 100.0% | 0 | n/a |

### Format on RL-only-correct rows (greedy 520 seq)

| seed | RL-only correct n | RL-only #### | RL-only strict support | RL-only first-eq support | base-only correct n | base-only #### |
|---|---|---|---|---|---|---|
| s0 | 25 | 100.0% | 28.0% | 100.0% | 1 | 100.0% |
| s1 | 18 | 100.0% | 16.7% | 100.0% | 4 | 100.0% |
| s2 | 11 | 100.0% | 27.3% | 100.0% | 5 | 100.0% |


## Leakage

| check | value |
|---|---|
| mawps_train_filtered_build_train_rows | 1074 |
| ok | True |

| mined pool check | value |
|---|---|
| n | 8 |
| n_unique_questions | 8 |
| all_in_train_raw | True |
| raw_index_available | True |
| all_raw_index_match | True |
| intersect_test30 | 0 |
| intersect_test120 | 0 |
| intersect_test520 | 0 |


## Verdict (compressed scope)

- T3 primary = 520_seq; 明确超 SFT iff mean Δ >= +1.0pp, >=2/3 seeds Δ>0, >=2/3 raw p<.05, >=1 Holm p<.05
- primary=520_seq; mean Δ = +2.82pp; seeds positive 3/3; raw p<.05 2/3; Holm p<.05 2/3 → **明确超 SFT**

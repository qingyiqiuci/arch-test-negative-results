# T2 tables — #7b base + 3 RL adapters: full 520 greedy + 120 pass@k

Protocol: **120 primary = old sequential** (`qwen_rl_eval_*.json`); **520 = T2 batched** (all four adapters, no sequential 520); 30 counts from old #7b (T2 batched agrees); 120 pass@8 = T2 new eval. See `qwen_rl_c_t2_summary.json` for full detail.

## Main counts

| adapter | 30 greedy | 120 greedy SEQ (primary) | 120 greedy batched | 520 greedy batched | 120 pass@1/2/4/8 |
|---|---|---|---|---|---|
| base | 25/30 (bat 25/30) | 85/120 (70.83%) | 85/120 (70.83%) | 421/520 (80.96%) | 0.677 / 0.729 / 0.767 / 0.792 |
| g0 | 26/30 (bat 26/30) | 91/120 (75.83%) | 91/120 (75.83%) | 436/520 (83.85%) | 0.746 / 0.798 / 0.834 / 0.858 |
| g1 | 26/30 (bat 26/30) | 94/120 (78.33%) | 93/120 (77.50%) | 437/520 (84.04%) | 0.764 / 0.815 / 0.851 / 0.875 |
| g2 | 26/30 (bat 26/30) | 95/120 (79.17%) | 94/120 (78.33%) | 446/520 (85.77%) | 0.764 / 0.817 / 0.855 / 0.883 |


## Paired stats (base vs each seed)

| endpoint | seed | n | base->RL | delta | bootstrap 95% CI | base-only/RL-only | McNemar p | Holm p (3 seeds) | Holm p (9 tests: 3 seeds x 30/120seq/520) |
|---|---|---|---|---|---|---|---|---|---|
| 120_seq | g0 | 120 | 85->91 | +5.00pp | [+1.67,+9.17] | 0/6 | 0.03125 | 0.03125 | 0.125 |
| 120_seq | g1 | 120 | 85->94 | +7.50pp | [+3.33,+12.50] | 0/9 | 0.003906 | 0.01172 | 0.02344 |
| 120_seq | g2 | 120 | 85->95 | +8.33pp | [+3.33,+14.17] | 1/11 | 0.006348 | 0.0127 | 0.03174 |
| 520_batched | g0 | 520 | 421->436 | +2.88pp | [+1.35,+4.62] | 2/17 | 0.0007286 | 0.0008049 | 0.0051 |
| 520_batched | g1 | 520 | 421->437 | +3.08pp | [+1.54,+4.81] | 2/18 | 0.0004025 | 0.0008049 | 0.00322 |
| 520_batched | g2 | 520 | 421->446 | +4.81pp | [+2.88,+6.92] | 3/28 | 4.649e-06 | 1.395e-05 | 4.184e-05 |
| 120_batched | g0 | 120 | 85->91 | +5.00pp | [+1.67,+9.17] | 0/6 | 0.03125 | 0.04492 | n/a |
| 120_batched | g1 | 120 | 85->93 | +6.67pp | [+2.50,+10.83] | 0/8 | 0.007812 | 0.02344 | n/a |
| 120_batched | g2 | 120 | 85->94 | +7.50pp | [+1.67,+13.33] | 2/11 | 0.02246 | 0.04492 | n/a |
| 30_batched | g0 | 30 | 25->26 | +3.33pp | [+0.00,+10.00] | 0/1 | 1 | 1 | 1 |
| 30_batched | g1 | 30 | 25->26 | +3.33pp | [+0.00,+10.00] | 0/1 | 1 | 1 | 1 |
| 30_batched | g2 | 30 | 25->26 | +3.33pp | [+0.00,+10.00] | 0/1 | 1 | 1 | 1 |

### 3-seed means

| endpoint | mean RL correct | base -> mean RL acc | mean delta | pass@1/2/4/8 |
|---|---|---|---|---|
| 30_batched | 26.00/30 | 83.33% -> 86.67% | +3.33pp |  |
| 120_seq | 93.33/120 | 70.83% -> 77.78% | +6.94pp |  |
| 120_batched | 92.67/120 | 70.83% -> 77.22% | +6.39pp |  |
| 520_batched | 439.67/520 | 80.96% -> 84.55% | +3.59pp |  |
| pass8_120 |  |  | 0.758 / 0.810 / 0.847 / 0.872 |  |


## 120 pass@k (T2 new eval)

| seed | pass@1 | pass@2 | pass@4 | pass@8 |
|---|---|---|---|---|
| g0 | 0.677->0.746 (+6.88pp, CI [+4.06,+9.90]) | 0.729->0.798 (+6.96pp, CI [+3.99,+10.21]) | 0.767->0.834 (+6.71pp, CI [+3.23,+10.63]) | 0.792->0.858 (+6.67pp, CI [+2.50,+11.67]) |
| g1 | 0.677->0.764 (+8.65pp, CI [+5.42,+12.08]) | 0.729->0.815 (+8.66pp, CI [+5.15,+12.35]) | 0.767->0.851 (+8.43pp, CI [+4.45,+12.73]) | 0.792->0.875 (+8.33pp, CI [+3.33,+13.33]) |
| g2 | 0.677->0.764 (+8.65pp, CI [+4.79,+12.50]) | 0.729->0.817 (+8.81pp, CI [+5.00,+12.74]) | 0.767->0.855 (+8.76pp, CI [+4.67,+13.20]) | 0.792->0.883 (+9.17pp, CI [+4.17,+14.17]) |

| seed | any-correct (pass@8) base->RL | delta | base-only/RL-only | McNemar p | Holm p |
|---|---|---|---|---|---|
| g0 | 95->103 | +6.67pp | 0/8 | 0.007812 | 0.007812 |
| g1 | 95->105 | +8.33pp | 0/10 | 0.001953 | 0.003906 |
| g2 | 95->106 | +9.17pp | 0/11 | 0.0009766 | 0.00293 |


## Consistency: batched vs sequential on 120 (and 30)

| adapter | exact text matches /120 | correctness matches /120 | seq-only correct | batched-only correct | McNemar p | Cohen kappa | Kendall tau-b (binary correctness) |
|---|---|---|---|---|---|---|---|
| base | 119 | 120 | 0 | 0 | 1 | 1.0000 | 1.0000 |
| g0 | 119 | 120 | 0 | 0 | 1 | 1.0000 | 1.0000 |
| g1 | 119 | 119 | 1 | 0 | 1 | 0.9758 | 0.9761 |
| g2 | 118 | 119 | 1 | 0 | 1 | 0.9751 | 0.9754 |

### 120 text mismatches

| adapter | index | gold | seq_ok | bat_ok | sequential text | batched text |
|---|---|---|---|---|---|---|
| base | 128 | 47/4 | False | False |  329 / 28 = 101/14 = around 7.357923\n#### 101/14 |  329 / 28 = 10\n#### 10 |
| g0 | 128 | 47/4 | False | False |  329 / 28 = 101/14 = around 7.357923\n#### 101/14 |  329 / 28 = 101/14 = around 7.357857\n#### 101/14 |
| g1 | 226 | 98 | True | False |  114 - 16 = 98\n#### 98 |  114 - 16 = 108\n#### 108 |
| g2 | 37 | 700 | True | False |  25 * 28 = 700\n#### 700 |  28 * 25 = 70\n#### 70 |
| g2 | 111 | 3 | False | False |  42 / 14 = 9/7 = around 1.285714\n#### 9/7 |  42 / 14 = 9/7 = around 1.214286\n#### 9/7 |

### 30 greedy: old sequential vs T2 batched

| adapter | exact text matches /30 | correctness matches /30 | old correct | batched correct |
|---|---|---|---|---|
| g0 | 30 | 30 | 26 | 26 |
| g1 | 30 | 30 | 26 | 26 |
| g2 | 30 | 30 | 26 | 26 |
| base | n/a (old texts not stored) | counts only | 25 | 25 |

### Ranking Kendall tau-b across evaluation sets

| set pair | Kendall tau-b (4 adapter accuracies) |
|---|---|
| 30_old vs 30_batched | 1.0000 |
| 30_old vs 120_seq | 0.7071 |
| 30_old vs 120_batched | 0.7071 |
| 30_old vs 520_batched | 0.7071 |
| 30_old vs pass8_120 | 0.7071 |
| 30_batched vs 120_seq | 0.7071 |
| 30_batched vs 120_batched | 0.7071 |
| 30_batched vs 520_batched | 0.7071 |
| 30_batched vs pass8_120 | 0.7071 |
| 120_seq vs 120_batched | 1.0000 |
| 120_seq vs 520_batched | 1.0000 |
| 120_seq vs pass8_120 | 1.0000 |
| 120_batched vs 520_batched | 1.0000 |
| 120_batched vs pass8_120 | 1.0000 |
| 520_batched vs pass8_120 | 1.0000 |

### Adapter ranking (best -> worst by accuracy)

| set | ranking |
|---|---|
| 30_old | g0 > g1 > g2 > base |
| 30_batched | g0 > g1 > g2 > base |
| 120_seq | g2 > g1 > g0 > base |
| 120_batched | g2 > g1 > g0 > base |
| 520_batched | g2 > g1 > g0 > base |
| pass8_120 | g2 > g1 > g0 > base |


> all rankings put base last: **True**; 120_seq / 120_batched / 520_batched / pass@8_120 rankings are identical (g2 > g1 > g0 > base): **True**; 30 has ties g0=g1=g2=26/30.


## Sensitivity of 520 batched numbers

| adapter | batched 520 correct | d(seq-batched) on 120 | expected delta rows on 520 | same-rate corrected 520 |
|---|---|---|---|---|
| base | 421 | 0 | +0.00 | 421.00 |
| g0 | 436 | 0 | +0.00 | 436.00 |
| g1 | 437 | 1 | +4.33 | 441.33 |
| g2 | 446 | 1 | +4.33 | 450.33 |

### pessimistic_base_gain_rl_no_gain

| seed | delta vs base | RL vs base correct |
|---|---|---|
| g0 | +2.88pp | 436.00 vs base 421.00 |
| g1 | +3.08pp | 437.00 vs base 421.00 |
| g2 | +4.81pp | 446.00 vs base 421.00 |

### pessimistic_base_gain_rl_loss

| seed | delta vs base | RL vs base correct |
|---|---|---|
| g0 | +2.88pp | 436.00 vs base 421.00 |
| g1 | +2.24pp | 432.67 vs base 421.00 |
| g2 | +3.97pp | 441.67 vs base 421.00 |


> Heuristic sensitivity only: on the 120 subset batched differs from sequential for base 0, g0 0, g1 1, g2 1 correctness rows (all in the direction sequential-correct/batched-wrong). Expected correction scales this rate to 520; exact sequential 520 re-eval was not run. Under same-rate correction and both pessimistic scenarios the 3/3-seed > base conclusion is unchanged.


## T9 process proxy (symbolic, NOT human faithfulness)

### Greedy 520 (T2 batched per_row cot)

| adapter | n | #### | strict fmt | parseable | all-eq ok | first-eq ok | strict support | first-eq support | grounded | answer ok | ok & strict support | mean #eq | mean #wrong eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 520 | 100.00% | 100.00% | 100.00% | 73.08% | 81.92% | 73.08% | 81.92% | 99.81% | 80.96% | 72.12% | 1.02 | 0.27 |
| g0 | 520 | 100.00% | 100.00% | 100.00% | 72.69% | 84.81% | 72.69% | 84.81% | 99.81% | 83.85% | 71.73% | 1.02 | 0.27 |
| g1 | 520 | 100.00% | 100.00% | 100.00% | 72.88% | 85.00% | 72.88% | 85.00% | 99.81% | 84.04% | 71.92% | 1.02 | 0.27 |
| g2 | 520 | 100.00% | 100.00% | 100.00% | 72.88% | 86.92% | 72.88% | 86.92% | 99.81% | 85.77% | 71.73% | 1.02 | 0.27 |

### Greedy 120 (old sequential texts, re-scored on CPU)

| adapter | n | #### | strict fmt | parseable | all-eq ok | first-eq ok | strict support | first-eq support | grounded | answer ok | ok & strict support | mean #eq | mean #wrong eq |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 120 | 100.00% | 100.00% | 100.00% | 59.17% | 72.50% | 59.17% | 72.50% | 99.17% | 70.83% | 57.50% | 1.02 | 0.41 |
| g0 | 120 | 100.00% | 100.00% | 100.00% | 60.00% | 77.50% | 60.00% | 77.50% | 99.17% | 75.83% | 58.33% | 1.02 | 0.40 |
| g1 | 120 | 100.00% | 100.00% | 100.00% | 60.83% | 80.00% | 60.83% | 80.00% | 99.17% | 78.33% | 59.17% | 1.02 | 0.39 |
| g2 | 120 | 100.00% | 100.00% | 100.00% | 58.33% | 80.83% | 58.33% | 80.83% | 99.17% | 79.17% | 56.67% | 1.02 | 0.42 |

### Answer correctness x CoT strict support

| set | adapter | n | both (correct & strict support) | correct only | support only | neither |
|---|---|---|---|---|---|---|
| 520_batched | base | 520 | 375 | 46 | 5 | 94 |
| 520_batched | g0 | 520 | 373 | 63 | 5 | 79 |
| 520_batched | g1 | 520 | 374 | 63 | 5 | 78 |
| 520_batched | g2 | 520 | 373 | 73 | 6 | 68 |
| 120_seq | base | 120 | 69 | 16 | 2 | 33 |
| 120_seq | g0 | 120 | 70 | 21 | 2 | 27 |
| 120_seq | g1 | 120 | 71 | 23 | 2 | 24 |
| 120_seq | g2 | 120 | 68 | 27 | 2 | 23 |

### Paired CoT proxy: RL vs base (raw McNemar p, Holm across 3 seeds)

| set | seed | metric | base->RL | delta | base-only/RL-only | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|
| 520_batched | g0 | strict_support | 73.08%->72.69% | -0.38pp | 5/3 | 0.7266 | 1 |
| 520_batched | g0 | first_eq_support | 81.92%->84.81% | +2.88pp | 2/17 | 0.0007286 | 0.0008049 |
| 520_batched | g0 | grounded | 99.81%->99.81% | +0.00pp | 0/0 | 1 | 1 |
| 520_batched | g0 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| 520_batched | g0 | answer_ok | 80.96%->83.85% | +2.88pp | 2/17 | 0.0007286 | 0.0008049 |
| 520_batched | g1 | strict_support | 73.08%->72.88% | -0.19pp | 4/3 | 1 | 1 |
| 520_batched | g1 | first_eq_support | 81.92%->85.00% | +3.08pp | 2/18 | 0.0004025 | 0.0008049 |
| 520_batched | g1 | grounded | 99.81%->99.81% | +0.00pp | 0/0 | 1 | 1 |
| 520_batched | g1 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| 520_batched | g1 | answer_ok | 80.96%->84.04% | +3.08pp | 2/18 | 0.0004025 | 0.0008049 |
| 520_batched | g2 | strict_support | 73.08%->72.88% | -0.19pp | 8/7 | 1 | 1 |
| 520_batched | g2 | first_eq_support | 81.92%->86.92% | +5.00pp | 2/28 | 8.68e-07 | 2.604e-06 |
| 520_batched | g2 | grounded | 99.81%->99.81% | +0.00pp | 0/0 | 1 | 1 |
| 520_batched | g2 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| 520_batched | g2 | answer_ok | 80.96%->85.77% | +4.81pp | 3/28 | 4.649e-06 | 1.395e-05 |
| 120_seq | g0 | strict_support | 59.17%->60.00% | +0.83pp | 1/2 | 1 | 1 |
| 120_seq | g0 | first_eq_support | 72.50%->77.50% | +5.00pp | 0/6 | 0.03125 | 0.03125 |
| 120_seq | g0 | grounded | 99.17%->99.17% | +0.00pp | 0/0 | 1 | 1 |
| 120_seq | g0 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| 120_seq | g0 | answer_ok | 70.83%->75.83% | +5.00pp | 0/6 | 0.03125 | 0.03125 |
| 120_seq | g1 | strict_support | 59.17%->60.83% | +1.67pp | 1/3 | 0.625 | 1 |
| 120_seq | g1 | first_eq_support | 72.50%->80.00% | +7.50pp | 0/9 | 0.003906 | 0.01172 |
| 120_seq | g1 | grounded | 99.17%->99.17% | +0.00pp | 0/0 | 1 | 1 |
| 120_seq | g1 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| 120_seq | g1 | answer_ok | 70.83%->78.33% | +7.50pp | 0/9 | 0.003906 | 0.01172 |
| 120_seq | g2 | strict_support | 59.17%->58.33% | -0.83pp | 4/3 | 1 | 1 |
| 120_seq | g2 | first_eq_support | 72.50%->80.83% | +8.33pp | 1/11 | 0.006348 | 0.0127 |
| 120_seq | g2 | grounded | 99.17%->99.17% | +0.00pp | 0/0 | 1 | 1 |
| 120_seq | g2 | hash4 | 100.00%->100.00% | +0.00pp | 0/0 | 1 | 1 |
| 120_seq | g2 | answer_ok | 70.83%->79.17% | +8.33pp | 1/11 | 0.006348 | 0.0127 |

### pass@8 120: CoT proxy (sample level, 960 samples per adapter)

| adapter | n samples | #### | parseable | all-eq ok | strict support | first-eq support | grounded | any strict support | any first-eq support | any answer ok | mean unique ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 960 | 100.00% | 99.79% | 56.77% | 56.77% | 69.38% | 98.96% | 62.50% | 80.83% | 79.17% | 29.79% |
| g0 | 960 | 100.00% | 99.90% | 58.44% | 58.44% | 76.25% | 99.06% | 65.83% | 87.50% | 85.83% | 29.90% |
| g1 | 960 | 100.00% | 99.79% | 58.54% | 58.54% | 78.02% | 98.96% | 70.00% | 89.17% | 87.50% | 30.73% |
| g2 | 960 | 100.00% | 99.90% | 58.13% | 58.13% | 78.12% | 99.06% | 70.00% | 90.00% | 88.33% | 32.08% |

| seed | metric | base->RL | delta | CI / p |
|---|---|---|---|---|
| g0 | full_support_sample_rate | 56.77%->58.44% | +1.67pp | [-0.31,+3.85] |
| g0 | first_eq_support_sample_rate | 69.38%->76.25% | +6.88pp | [+4.06,+9.90] |
| g0 | answer_ok_sample_rate | 67.71%->74.58% | +6.88pp | [+4.06,+9.90] |
| g0 | full_support_any | 62.50%->65.83% | +3.33pp | p=0.2188 holm=0.2188 |
| g0 | first_eq_support_any | 80.83%->87.50% | +6.67pp | p=0.007812 holm=0.007812 |
| g0 | answer_ok_any | 79.17%->85.83% | +6.67pp | p=0.007812 holm=0.007812 |
| g1 | full_support_sample_rate | 56.77%->58.54% | +1.77pp | [-0.31,+3.85] |
| g1 | first_eq_support_sample_rate | 69.38%->78.02% | +8.65pp | [+5.42,+12.08] |
| g1 | answer_ok_sample_rate | 67.71%->76.35% | +8.65pp | [+5.42,+12.08] |
| g1 | full_support_any | 62.50%->70.00% | +7.50pp | p=0.003906 holm=0.01172 |
| g1 | first_eq_support_any | 80.83%->89.17% | +8.33pp | p=0.001953 holm=0.003906 |
| g1 | answer_ok_any | 79.17%->87.50% | +8.33pp | p=0.001953 holm=0.003906 |
| g2 | full_support_sample_rate | 56.77%->58.13% | +1.35pp | [-1.25,+3.85] |
| g2 | first_eq_support_sample_rate | 69.38%->78.12% | +8.75pp | [+4.90,+12.60] |
| g2 | answer_ok_sample_rate | 67.71%->76.35% | +8.65pp | [+4.79,+12.50] |
| g2 | full_support_any | 62.50%->70.00% | +7.50pp | p=0.01172 holm=0.02344 |
| g2 | first_eq_support_any | 80.83%->90.00% | +9.17pp | p=0.0009766 holm=0.00293 |
| g2 | answer_ok_any | 79.17%->88.33% | +9.17pp | p=0.0009766 holm=0.00293 |


## Gaming / repetition / length checks

### Greedy 520 (batched)

| adapter | #### | strict fmt | empty | truncated | tok mean | tok p95 | tok max | repeated-line rate | max line repeat | rows line-rep>=3 | 5gram diversity mean | 5gram min | rows 5gram<0.5 | max token run |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 100.00% | 100.00% | 0.00% | 0.00% | 20.18 | 33 | 37 | 0.0 | 1 | 0 | 1.0000 | 1.0 | 0 | 2 |
| g0 | 100.00% | 100.00% | 0.00% | 0.00% | 20.72 | 34 | 37 | 0.0 | 1 | 0 | 1.0000 | 1.0 | 0 | 2 |
| g1 | 100.00% | 100.00% | 0.00% | 0.00% | 20.76 | 34 | 37 | 0.0 | 1 | 0 | 1.0000 | 1.0 | 0 | 2 |
| g2 | 100.00% | 100.00% | 0.00% | 0.00% | 21.06 | 34 | 37 | 0.0 | 1 | 0 | 1.0000 | 1.0 | 0 | 2 |

### Greedy 120 (old sequential)

| adapter | #### | strict fmt | truncated | tok mean | tok max | rows line-rep>=3 | rows 5gram<0.5 |
|---|---|---|---|---|---|---|---|
| base | 100.00% | 100.00% | 0.00% | 21.19 | 37 | 0 | 0 |
| g0 | 100.00% | 100.00% | 0.00% | 21.89 | 37 | 0 | 0 |
| g1 | 100.00% | 100.00% | 0.00% | 21.98 | 37 | 0 | 0 |
| g2 | 100.00% | 100.00% | 0.00% | 22.59 | 37 | 0 | 0 |

### pass@8 120: sample diversity / format

| adapter | n rows | mean unique ratio | rows all identical | rows <8 unique | sample #### | sample truncated | sample mean tokens |
|---|---|---|---|---|---|---|---|
| base | 120 | 29.79% | 66 | 119 | 100.00% | 0.00% | 20.93 |
| g0 | 120 | 29.90% | 61 | 119 | 100.00% | 0.00% | 21.94 |
| g1 | 120 | 30.73% | 66 | 120 | 100.00% | 0.00% | 21.96 |
| g2 | 120 | 32.08% | 60 | 117 | 100.00% | 0.00% | 22.37 |

### Length vs correctness

| set:adapter | n correct | n wrong | mean tokens correct | mean tokens wrong |
|---|---|---|---|---|
| greedy520:base | 421 | 99 | 20.31 | 19.63 |
| greedy120_seq:base | 85 | 35 | 21.71 | 19.94 |
| greedy520:g0 | 436 | 84 | 20.84 | 20.08 |
| greedy120_seq:g0 | 91 | 29 | 22.34 | 20.48 |
| greedy520:g1 | 437 | 83 | 20.91 | 19.95 |
| greedy120_seq:g1 | 94 | 26 | 22.65 | 19.54 |
| greedy520:g2 | 446 | 74 | 21.20 | 20.19 |
| greedy120_seq:g2 | 95 | 25 | 23.05 | 20.84 |

### Format on RL-only-correct rows (checks format-only gains)

| set:seed | RL-only correct n | RL-only #### | RL-only strict support | RL-only first-eq support | base-only correct n | base-only #### |
|---|---|---|---|---|---|---|
| 520_batched:g0 | 17 | 100.0% | 17.6% | 100.0% | 2 | 100.0% |
| 120_seq:g0 | 6 | 100.0% | 33.3% | 100.0% | 0 | n/a |
| 520_batched:g1 | 18 | 100.0% | 16.7% | 100.0% | 2 | 100.0% |
| 120_seq:g1 | 9 | 100.0% | 33.3% | 100.0% | 0 | n/a |
| 520_batched:g2 | 28 | 100.0% | 21.4% | 100.0% | 3 | 100.0% |
| 120_seq:g2 | 11 | 100.0% | 27.3% | 100.0% | 1 | 100.0% |


## Leakage

| check | value |
|---|---|
| mawps_train_raw | 1089 |
| mawps_test | 520 |
| train_intersect_test30 | 0 |
| train_intersect_test120 | 0 |
| train_intersect_test520 | 0 |
| old120_indices_equal_t2_batched120 | True |


> T2 adapters were trained in #7b on train only; no new mining. train/test overlap = 0.

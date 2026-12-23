# A2 transfer — SVAMP (300) / MultiArith (180), base + T2 (#7b) + T3 (#7c)

Zero-shot greedy exact-match (`lm_qwen_loop.is_correct`), batched greedy, max_new=56. Primary: SVAMP le64 (287, prompt<=64) and MultiArith all (180); secondary: SVAMP all/gt64, MultiArith clean170/overlap10. Single SFT base pilot; MultiArith has 6 MAWPS-train + 4 MAWPS-test overlaps (clean170 is the clean control); SVAMP overlap 0/0.

## Counts

| adapter | SVAMP le64 (primary) | SVAMP all | SVAMP gt64 | MultiArith all (primary) | MultiArith clean170 | MultiArith overlap10 |
|---|---|---|---|---|---|---|
| base | 119/287 (41.46%) | 125/300 (41.67%) | 6/13 | 135/180 (75.00%) | 126/170 (74.12%) | 9/10 |
| g0 | 121/287 (42.16%) | 125/300 (41.67%) | 4/13 | 136/180 (75.56%) | 127/170 (74.71%) | 9/10 |
| g1 | 118/287 (41.11%) | 123/300 (41.00%) | 5/13 | 134/180 (74.44%) | 125/170 (73.53%) | 9/10 |
| g2 | 122/287 (42.51%) | 128/300 (42.67%) | 6/13 | 131/180 (72.78%) | 122/170 (71.76%) | 9/10 |
| s0 | 121/287 (42.16%) | 126/300 (42.00%) | 5/13 | 133/180 (73.89%) | 124/170 (72.94%) | 9/10 |
| s1 | 123/287 (42.86%) | 128/300 (42.67%) | 5/13 | 135/180 (75.00%) | 126/170 (74.12%) | 9/10 |
| s2 | 121/287 (42.16%) | 126/300 (42.00%) | 5/13 | 131/180 (72.78%) | 122/170 (71.76%) | 9/10 |

## Paired vs base (bootstrap 95% CI; McNemar exact; Holm 3 seeds / Holm 18 tests 3 seeds x 6 sets)

| group | seed | set | n | base->RL | delta | CI | base-only/RL-only | McNemar p | Holm p (3) | Holm p (18) |
|---|---|---|---|---|---|---|---|---|---|---|
| T2 | g0 | svamp_le64 | 287 | 119->121 | +0.70pp | [-1.05,+2.44] | 2/4 | 0.6875 | 1 | 1 |
| T2 | g0 | svamp_all | 300 | 125->125 | +0.00pp | [-2.00,+1.67] | 4/4 | 1 | 1 | 1 |
| T2 | g0 | multiarith_all | 180 | 135->136 | +0.56pp | [-1.11,+2.22] | 1/2 | 1 | 1 | 1 |
| T2 | g0 | multiarith_clean | 170 | 126->127 | +0.59pp | [-1.18,+2.94] | 1/2 | 1 | 1 | 1 |
| T2 | g1 | svamp_le64 | 287 | 119->118 | -0.35pp | [-2.44,+1.74] | 5/4 | 1 | 1 | 1 |
| T2 | g1 | svamp_all | 300 | 125->123 | -0.67pp | [-2.67,+1.33] | 6/4 | 0.7539 | 1 | 1 |
| T2 | g1 | multiarith_all | 180 | 135->134 | -0.56pp | [-2.78,+1.11] | 2/1 | 1 | 1 | 1 |
| T2 | g1 | multiarith_clean | 170 | 126->125 | -0.59pp | [-2.94,+1.18] | 2/1 | 1 | 1 | 1 |
| T2 | g2 | svamp_le64 | 287 | 119->122 | +1.05pp | [-0.70,+3.14] | 2/5 | 0.4531 | 1 | 1 |
| T2 | g2 | svamp_all | 300 | 125->128 | +1.00pp | [-0.67,+2.67] | 2/5 | 0.4531 | 1 | 1 |
| T2 | g2 | multiarith_all | 180 | 135->131 | -2.22pp | [-4.44,-0.56] | 4/0 | 0.125 | 0.375 | 1 |
| T2 | g2 | multiarith_clean | 170 | 126->122 | -2.35pp | [-4.71,-0.59] | 4/0 | 0.125 | 0.375 | 1 |
| T3 | s0 | svamp_le64 | 287 | 119->121 | +0.70pp | [-1.05,+2.44] | 2/4 | 0.6875 | 1 | 1 |
| T3 | s0 | svamp_all | 300 | 125->126 | +0.33pp | [-1.33,+2.00] | 3/4 | 1 | 1 | 1 |
| T3 | s0 | multiarith_all | 180 | 135->133 | -1.11pp | [-3.89,+1.67] | 5/3 | 0.7266 | 1 | 1 |
| T3 | s0 | multiarith_clean | 170 | 126->124 | -1.18pp | [-4.71,+1.76] | 5/3 | 0.7266 | 1 | 1 |
| T3 | s1 | svamp_le64 | 287 | 119->123 | +1.39pp | [-0.35,+3.48] | 2/6 | 0.2891 | 0.8672 | 1 |
| T3 | s1 | svamp_all | 300 | 125->128 | +1.00pp | [-1.00,+3.00] | 3/6 | 0.5078 | 1 | 1 |
| T3 | s1 | multiarith_all | 180 | 135->135 | +0.00pp | [-2.78,+2.78] | 3/3 | 1 | 1 | 1 |
| T3 | s1 | multiarith_clean | 170 | 126->126 | +0.00pp | [-2.94,+2.94] | 3/3 | 1 | 1 | 1 |
| T3 | s2 | svamp_le64 | 287 | 119->121 | +0.70pp | [-1.39,+2.79] | 3/5 | 0.7266 | 1 | 1 |
| T3 | s2 | svamp_all | 300 | 125->126 | +0.33pp | [-1.67,+2.33] | 4/5 | 1 | 1 | 1 |
| T3 | s2 | multiarith_all | 180 | 135->131 | -2.22pp | [-5.00,+0.00] | 5/1 | 0.2188 | 0.6562 | 1 |
| T3 | s2 | multiarith_clean | 170 | 126->122 | -2.35pp | [-5.29,+0.00] | 5/1 | 0.2188 | 0.6562 | 1 |

## 3-seed means / verdicts

| group | set | n | base acc | mean RL acc | mean delta | seeds Δ>0 | raw p<.05 | Holm p<.05 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| T2 | svamp_le64 | 287 | 41.46% | 41.93% | +0.46pp | 2/3 | 0/3 | 0/3 | 迁移(正向) |
| T2 | svamp_all | 300 | 41.67% | 41.78% | +0.11pp | 1/3 | 0/3 | 0/3 | 无显著迁移/退化 |
| T2 | svamp_gt64 | 13 | 46.15% | 38.46% | -7.69pp | 0/3 | 0/3 | 0/3 | 退化 |
| T2 | multiarith_all | 180 | 75.00% | 74.26% | -0.74pp | 1/3 | 0/3 | 0/3 | 无显著迁移/退化 |
| T2 | multiarith_clean | 170 | 74.12% | 73.33% | -0.78pp | 1/3 | 0/3 | 0/3 | 无显著迁移/退化 |
| T2 | multiarith_overlap | 10 | 90.00% | 90.00% | +0.00pp | 0/3 | 0/3 | 0/3 | 无显著迁移/退化 |
| T3 | svamp_le64 | 287 | 41.46% | 42.39% | +0.93pp | 3/3 | 0/3 | 0/3 | 迁移(正向) |
| T3 | svamp_all | 300 | 41.67% | 42.22% | +0.56pp | 3/3 | 0/3 | 0/3 | 迁移(正向) |
| T3 | svamp_gt64 | 13 | 46.15% | 38.46% | -7.69pp | 0/3 | 0/3 | 0/3 | 退化 |
| T3 | multiarith_all | 180 | 75.00% | 73.89% | -1.11pp | 0/3 | 0/3 | 0/3 | 退化 |
| T3 | multiarith_clean | 170 | 74.12% | 72.94% | -1.18pp | 0/3 | 0/3 | 0/3 | 退化 |
| T3 | multiarith_overlap | 10 | 90.00% | 90.00% | +0.00pp | 0/3 | 0/3 | 0/3 | 无显著迁移/退化 |

## SVAMP by type (all rows; 3-seed mean)

| group | type | n | base acc | mean RL acc | mean delta |
|---|---|---|---|---|---|
| T2 | Addition | 59 | 42.37% | 42.94% | +0.56pp |
| T2 | Common-Division | 48 | 56.25% | 56.94% | +0.69pp |
| T2 | Multiplication | 33 | 24.24% | 24.24% | +0.00pp |
| T2 | Subtraction | 160 | 40.62% | 40.42% | -0.21pp |
| T3 | Addition | 59 | 42.37% | 45.20% | +2.82pp |
| T3 | Common-Division | 48 | 56.25% | 56.25% | +0.00pp |
| T3 | Multiplication | 33 | 24.24% | 24.24% | +0.00pp |
| T3 | Subtraction | 160 | 40.62% | 40.62% | +0.00pp |

### SVAMP by type (le64 rows)

| group | type | n | base acc | mean RL acc | mean delta |
|---|---|---|---|---|---|
| T2 | Addition | 56 | 41.07% | 41.67% | +0.60pp |
| T2 | Common-Division | 48 | 56.25% | 56.94% | +0.69pp |
| T2 | Multiplication | 31 | 25.81% | 25.81% | +0.00pp |
| T2 | Subtraction | 152 | 40.13% | 40.57% | +0.44pp |
| T3 | Addition | 56 | 41.07% | 44.05% | +2.98pp |
| T3 | Common-Division | 48 | 56.25% | 56.25% | +0.00pp |
| T3 | Multiplication | 31 | 25.81% | 25.81% | +0.00pp |
| T3 | Subtraction | 152 | 40.13% | 40.79% | +0.66pp |

## Format / CoT proxy on transfer greedy

| adapter | dataset | n | #### | parseable | strict support | first-eq support | answer ok | mean tokens |
|---|---|---|---|---|---|---|---|---|
| base | svamp | 300 | 100.00% | 100.00% | 78.00% | 79.67% | 41.67% | 19.50 |
| base | multiarith | 180 | 100.00% | 100.00% | 95.00% | 95.00% | 75.00% | 23.04 |
| g0 | svamp | 300 | 100.00% | 100.00% | 78.33% | 80.00% | 41.67% | 19.58 |
| g0 | multiarith | 180 | 100.00% | 100.00% | 95.56% | 95.56% | 75.56% | 23.28 |
| g1 | svamp | 300 | 100.00% | 100.00% | 77.67% | 79.33% | 41.00% | 19.77 |
| g1 | multiarith | 180 | 100.00% | 100.00% | 94.44% | 94.44% | 74.44% | 23.36 |
| g2 | svamp | 300 | 100.00% | 100.00% | 79.67% | 81.33% | 42.67% | 19.58 |
| g2 | multiarith | 180 | 100.00% | 100.00% | 95.00% | 95.00% | 72.78% | 22.83 |
| s0 | svamp | 300 | 100.00% | 100.00% | 79.67% | 81.33% | 42.00% | 19.48 |
| s0 | multiarith | 180 | 100.00% | 100.00% | 93.89% | 93.89% | 73.89% | 23.29 |
| s1 | svamp | 300 | 100.00% | 100.00% | 79.33% | 80.67% | 42.67% | 19.51 |
| s1 | multiarith | 180 | 100.00% | 100.00% | 93.33% | 93.33% | 75.00% | 23.32 |
| s2 | svamp | 300 | 100.00% | 100.00% | 79.00% | 80.33% | 42.00% | 19.67 |
| s2 | multiarith | 180 | 100.00% | 100.00% | 93.89% | 93.89% | 72.78% | 23.43 |

## Leakage

| check | value |
|---|---|
| svamp∩mawps_train | 0 |
| svamp∩mawps_test | 0 |
| multiarith∩mawps_train | 6 |
| multiarith∩mawps_test | 4 |

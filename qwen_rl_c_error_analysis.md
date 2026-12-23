# A7 — error-type / process-proxy breakdown (exact sequential 520)

Classification from MAWPS calculator chain: op = division / multiplication / subtraction / addition / add+sub; steps = #calculator gadgets; gold_fraction = '/' in gold; prompt/target token length bins. T9 = symbolic proxy, not human faithfulness.

## Category counts (n=520)

| category | counts |
|---|---|
| op | division:181 / multiplication:76 / subtraction:156 / addition:103 / add+sub:4 |
| step_bin | 1:510 / 2:10 |
| gold_fraction | True:165 / False:355 |
| prompt_bin | <=32:223 / 33-40:236 / 41-48:56 / >48:5 |
| target_bin | <=16:71 / 17-24:278 / 25-32:80 / >32:91 |

## Accuracy by operation type

| adapter | div n | division | multiplication | subtraction | addition | add+sub |
|---|---|---|---|---|---|---|
| base | 181 | 112/181 (61.9%) | 59/76 (77.6%) | 152/156 (97.4%) | 95/103 (92.2%) | 3/4 (75.0%) |
| g0 | 181 | 124/181 (68.5%) | 59/76 (77.6%) | 153/156 (98.1%) | 96/103 (93.2%) | 3/4 (75.0%) |
| g1 | 181 | 129/181 (71.3%) | 58/76 (76.3%) | 153/156 (98.1%) | 95/103 (92.2%) | 3/4 (75.0%) |
| g2 | 181 | 139/181 (76.8%) | 59/76 (77.6%) | 153/156 (98.1%) | 93/103 (90.3%) | 3/4 (75.0%) |
| s0 | 181 | 137/181 (75.7%) | 58/76 (76.3%) | 152/156 (97.4%) | 95/103 (92.2%) | 3/4 (75.0%) |
| s1 | 181 | 127/181 (70.2%) | 58/76 (76.3%) | 152/156 (97.4%) | 95/103 (92.2%) | 3/4 (75.0%) |
| s2 | 181 | 120/181 (66.3%) | 58/76 (76.3%) | 152/156 (97.4%) | 94/103 (91.3%) | 3/4 (75.0%) |

## Accuracy by step count / gold fraction / prompt length

| adapter | steps1 | steps2 | gold frac | gold int | p<=32 | p33-40 | p41-48 | p>48 |
|---|---|---|---|---|---|---|---|---|
| base | 414/510 | 7/10 | 97/165 | 324/355 | 180/223 | 203/236 | 34/56 | 4/5 |
| g0 | 428/510 | 7/10 | 109/165 | 326/355 | 186/223 | 205/236 | 39/56 | 5/5 |
| g1 | 431/510 | 7/10 | 114/165 | 324/355 | 184/223 | 207/236 | 42/56 | 5/5 |
| g2 | 440/510 | 7/10 | 124/165 | 323/355 | 187/223 | 213/236 | 42/56 | 5/5 |
| s0 | 438/510 | 7/10 | 122/165 | 323/355 | 187/223 | 210/236 | 43/56 | 5/5 |
| s1 | 428/510 | 7/10 | 112/165 | 323/355 | 185/223 | 205/236 | 40/56 | 5/5 |
| s2 | 420/510 | 7/10 | 105/165 | 322/355 | 181/223 | 204/236 | 38/56 | 4/5 |

## Paired RL vs base by operation (McNemar; raw p)

| seed | op | n | base->RL | delta | base-only/RL-only | McNemar p |
|---|---|---|---|---|---|---|
| g0 | division | 181 | 112->124 | +6.63pp | 2/14 | 0.004181 |
| g0 | multiplication | 76 | 59->59 | +0.00pp | 1/1 | 1 |
| g0 | subtraction | 156 | 152->153 | +0.64pp | 0/1 | 1 |
| g0 | addition | 103 | 95->96 | +0.97pp | 0/1 | 1 |
| g0 | add+sub | 4 | 3->3 | +0.00pp | 0/0 | 1 |
| g1 | division | 181 | 112->129 | +9.39pp | 2/19 | 0.0002213 |
| g1 | multiplication | 76 | 59->58 | -1.32pp | 1/0 | 1 |
| g1 | subtraction | 156 | 152->153 | +0.64pp | 0/1 | 1 |
| g1 | addition | 103 | 95->95 | +0.00pp | 0/0 | 1 |
| g1 | add+sub | 4 | 3->3 | +0.00pp | 0/0 | 1 |
| g2 | division | 181 | 112->139 | +14.92pp | 1/28 | 1.118e-07 |
| g2 | multiplication | 76 | 59->59 | +0.00pp | 1/1 | 1 |
| g2 | subtraction | 156 | 152->153 | +0.64pp | 0/1 | 1 |
| g2 | addition | 103 | 95->93 | -1.94pp | 2/0 | 0.5 |
| g2 | add+sub | 4 | 3->3 | +0.00pp | 0/0 | 1 |
| s0 | division | 181 | 112->137 | +13.81pp | 0/25 | 5.96e-08 |
| s0 | multiplication | 76 | 59->58 | -1.32pp | 1/0 | 1 |
| s0 | subtraction | 156 | 152->152 | +0.00pp | 0/0 | 1 |
| s0 | addition | 103 | 95->95 | +0.00pp | 0/0 | 1 |
| s0 | add+sub | 4 | 3->3 | +0.00pp | 0/0 | 1 |
| s1 | division | 181 | 112->127 | +8.29pp | 3/18 | 0.00149 |
| s1 | multiplication | 76 | 59->58 | -1.32pp | 1/0 | 1 |
| s1 | subtraction | 156 | 152->152 | +0.00pp | 0/0 | 1 |
| s1 | addition | 103 | 95->95 | +0.00pp | 0/0 | 1 |
| s1 | add+sub | 4 | 3->3 | +0.00pp | 0/0 | 1 |
| s2 | division | 181 | 112->120 | +4.42pp | 3/11 | 0.05737 |
| s2 | multiplication | 76 | 59->58 | -1.32pp | 1/0 | 1 |
| s2 | subtraction | 156 | 152->152 | +0.00pp | 0/0 | 1 |
| s2 | addition | 103 | 95->94 | -0.97pp | 1/0 | 1 |
| s2 | add+sub | 4 | 3->3 | +0.00pp | 0/0 | 1 |

## Fixed / broken rows by op and steps

| seed | fixed n | broken n | fixed by op | broken by op | fixed by step | broken by step |
|---|---|---|---|---|---|---|
| g0 | 17 | 3 | {'division': 14, 'addition': 1, 'subtraction': 1, 'multiplication': 1} | {'division': 2, 'multiplication': 1} | {'1': 17} | {'1': 3} |
| g1 | 20 | 3 | {'division': 19, 'subtraction': 1} | {'division': 2, 'multiplication': 1} | {'1': 20} | {'1': 3} |
| g2 | 30 | 4 | {'division': 28, 'subtraction': 1, 'multiplication': 1} | {'addition': 2, 'multiplication': 1, 'division': 1} | {'1': 30} | {'1': 4} |
| s0 | 25 | 1 | {'division': 25} | {'multiplication': 1} | {'1': 25} | {'1': 1} |
| s1 | 18 | 4 | {'division': 18} | {'division': 3, 'multiplication': 1} | {'1': 18} | {'1': 4} |
| s2 | 11 | 5 | {'division': 11} | {'division': 3, 'addition': 1, 'multiplication': 1} | {'1': 11} | {'1': 5} |

## T9 process proxy by operation type

| adapter | cat | value | n | answer ok | strict support | first-eq support | both | correct-only | #### | mean tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| base | op | division | 181 | 61.9% | 37.0% | 62.4% | 36.5% | 25.4% | 100.0% | 24.99 |
| base | op | multiplication | 76 | 77.6% | 80.3% | 80.3% | 77.6% | 0.0% | 100.0% | 17.51 |
| base | op | subtraction | 156 | 97.4% | 98.1% | 98.1% | 97.4% | 0.0% | 100.0% | 17.23 |
| base | op | addition | 103 | 92.2% | 92.2% | 92.2% | 92.2% | 0.0% | 100.0% | 18.02 |
| base | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |
| g0 | op | division | 181 | 68.5% | 35.4% | 69.1% | 34.8% | 33.7% | 100.0% | 26.57 |
| g0 | op | multiplication | 76 | 77.6% | 80.3% | 80.3% | 77.6% | 0.0% | 100.0% | 17.54 |
| g0 | op | subtraction | 156 | 98.1% | 98.7% | 98.7% | 98.1% | 0.0% | 100.0% | 17.22 |
| g0 | op | addition | 103 | 93.2% | 93.2% | 93.2% | 93.2% | 0.0% | 100.0% | 18.02 |
| g0 | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |
| g1 | op | division | 181 | 71.3% | 37.0% | 71.8% | 36.5% | 34.8% | 100.0% | 26.57 |
| g1 | op | multiplication | 76 | 76.3% | 78.9% | 78.9% | 76.3% | 0.0% | 100.0% | 17.54 |
| g1 | op | subtraction | 156 | 98.1% | 98.7% | 98.7% | 98.1% | 0.0% | 100.0% | 17.22 |
| g1 | op | addition | 103 | 92.2% | 92.2% | 92.2% | 92.2% | 0.0% | 100.0% | 18.02 |
| g1 | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |
| g2 | op | division | 181 | 76.8% | 37.6% | 77.3% | 37.0% | 39.8% | 100.0% | 27.75 |
| g2 | op | multiplication | 76 | 77.6% | 80.3% | 80.3% | 77.6% | 0.0% | 100.0% | 17.54 |
| g2 | op | subtraction | 156 | 98.1% | 98.7% | 98.7% | 98.1% | 0.0% | 100.0% | 17.22 |
| g2 | op | addition | 103 | 90.3% | 90.3% | 90.3% | 90.3% | 0.0% | 100.0% | 18.02 |
| g2 | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |
| s0 | op | division | 181 | 75.7% | 40.3% | 76.2% | 39.8% | 35.9% | 100.0% | 27.43 |
| s0 | op | multiplication | 76 | 76.3% | 78.9% | 78.9% | 76.3% | 0.0% | 100.0% | 17.54 |
| s0 | op | subtraction | 156 | 97.4% | 98.1% | 98.1% | 97.4% | 0.0% | 100.0% | 17.23 |
| s0 | op | addition | 103 | 92.2% | 92.2% | 92.2% | 92.2% | 0.0% | 100.0% | 18.02 |
| s0 | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |
| s1 | op | division | 181 | 70.2% | 37.0% | 70.7% | 36.5% | 33.7% | 100.0% | 26.75 |
| s1 | op | multiplication | 76 | 76.3% | 78.9% | 78.9% | 76.3% | 0.0% | 100.0% | 17.54 |
| s1 | op | subtraction | 156 | 97.4% | 98.1% | 98.1% | 97.4% | 0.0% | 100.0% | 17.23 |
| s1 | op | addition | 103 | 92.2% | 92.2% | 92.2% | 92.2% | 0.0% | 100.0% | 18.02 |
| s1 | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |
| s2 | op | division | 181 | 66.3% | 35.9% | 66.9% | 35.4% | 30.9% | 100.0% | 26.49 |
| s2 | op | multiplication | 76 | 76.3% | 78.9% | 78.9% | 76.3% | 0.0% | 100.0% | 17.45 |
| s2 | op | subtraction | 156 | 97.4% | 98.1% | 98.1% | 97.4% | 0.0% | 100.0% | 17.23 |
| s2 | op | addition | 103 | 91.3% | 91.3% | 91.3% | 91.3% | 0.0% | 100.0% | 18.02 |
| s2 | op | add+sub | 4 | 75.0% | 100.0% | 100.0% | 75.0% | 0.0% | 100.0% | 23.25 |

| adapter | cat | value | n | answer ok | strict support | first-eq support | both | correct-only | #### | mean tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| base | step_bin | 1 | 510 | 81.2% | 72.5% | 81.6% | 72.2% | 9.0% | 100.0% | 20.13 |
| base | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 22.50 |
| g0 | step_bin | 1 | 510 | 83.9% | 72.4% | 84.3% | 72.0% | 12.0% | 100.0% | 20.69 |
| g0 | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 22.50 |
| g1 | step_bin | 1 | 510 | 84.5% | 72.5% | 84.9% | 72.2% | 12.4% | 100.0% | 20.69 |
| g1 | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 22.50 |
| g2 | step_bin | 1 | 510 | 86.3% | 72.5% | 86.7% | 72.2% | 14.1% | 100.0% | 21.11 |
| g2 | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 22.50 |
| s0 | step_bin | 1 | 510 | 85.9% | 73.5% | 86.3% | 73.1% | 12.7% | 100.0% | 21.00 |
| s0 | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 22.50 |
| s1 | step_bin | 1 | 510 | 83.9% | 72.4% | 84.3% | 72.0% | 12.0% | 100.0% | 20.76 |
| s1 | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 22.50 |
| s2 | step_bin | 1 | 510 | 82.4% | 71.8% | 82.7% | 71.4% | 11.0% | 100.0% | 20.66 |
| s2 | step_bin | 2 | 10 | 70.0% | 100.0% | 100.0% | 70.0% | 0.0% | 100.0% | 21.80 |

## Remaining errors (counts; examples in JSON)

| adapter | n wrong | by op | by step | by gold type |
|---|---|---|---|---|
| base | 99 | {'multiplication': 17, 'division': 69, 'addition': 8, 'subtraction': 4, 'add+sub': 1} | {'1': 96, '2': 3} | {'integer': 31, 'fraction': 68} |
| g0 | 85 | {'multiplication': 17, 'division': 57, 'addition': 7, 'subtraction': 3, 'add+sub': 1} | {'1': 82, '2': 3} | {'integer': 29, 'fraction': 56} |
| g1 | 82 | {'multiplication': 18, 'division': 52, 'addition': 8, 'subtraction': 3, 'add+sub': 1} | {'1': 79, '2': 3} | {'integer': 31, 'fraction': 51} |
| g2 | 73 | {'multiplication': 17, 'division': 42, 'addition': 10, 'subtraction': 3, 'add+sub': 1} | {'1': 70, '2': 3} | {'integer': 32, 'fraction': 41} |
| s0 | 75 | {'multiplication': 18, 'division': 44, 'addition': 8, 'subtraction': 4, 'add+sub': 1} | {'1': 72, '2': 3} | {'integer': 32, 'fraction': 43} |
| s1 | 85 | {'multiplication': 18, 'division': 54, 'addition': 8, 'subtraction': 4, 'add+sub': 1} | {'1': 82, '2': 3} | {'integer': 32, 'fraction': 53} |
| s2 | 93 | {'multiplication': 18, 'division': 61, 'addition': 9, 'subtraction': 4, 'add+sub': 1} | {'1': 90, '2': 3} | {'integer': 33, 'fraction': 60} |

## Old #7b seed2 idx 4 / 11 check

| index | adapter | ok | gold | op | steps | text |
|---|---|---|---|---|---|---|
| 4 | base | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 4 | g0 | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 4 | g1 | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 4 | g2 | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 4 | s0 | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 4 | s1 | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 4 | s2 | False | 444 | multiplication | 1 |  12 * 37 = 420\n#### 420 |
| 11 | base | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |
| 11 | g0 | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |
| 11 | g1 | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |
| 11 | g2 | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |
| 11 | s0 | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |
| 11 | s1 | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |
| 11 | s2 | True | 239 | addition | 1 |  162 + 77 = 239\n#### 239 |

> 上表是 **520 test index** 4 / 11：idx4（12*37，gold 444）7/7 adapter 全错；idx11（162+77，gold 239）7/7 全对。它们与旧 #7b **30 行子集位置** 4 / 11 不同。

## Old #7b 30-row subset positions 4 / 11 (0-based; not test indices)

| adapter | position in 30-row subset | ok | gold | text |
|---|---|---|---|---|
| g0 | 4 | False | 713/29 |  713 / 29 = 22\n#### 22 |
| g0 | 11 | False | 552/7 |  552 / 7 = 78\n#### 78 |
| g1 | 4 | False | 713/29 |  713 / 29 = 22\n#### 22 |
| g1 | 11 | False | 552/7 |  552 / 7 = 78\n#### 78 |
| g2 | 4 | False | 713/29 |  713 / 29 = 22\n#### 22 |
| g2 | 11 | False | 552/7 |  552 / 7 = 78\n#### 78 |

> 旧 #7b 30 行子集里位置 1/4/11/27（0-based）是 3 个 seed 共同的 4 个错题；其中位置 4 = 713/29（gold 24.586）、位置 11 = 552/7（gold 78.857），均为 division、单步，三个 seed 都把除法结果算错（91 / 78 等）。这是 ROUND25 所指的“旧 seed2 错题 idx4/11”；不是 520 test index。

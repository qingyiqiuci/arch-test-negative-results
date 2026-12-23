# Fraction vs non-fraction breakdown (exact sequential 520; RL + WEAK100)

gold 含 `/` = fraction（520 中 165 题；base 97/165=58.79%）；non-fraction 355 题（base 324/355=91.27%）。T9 为符号代理，不是人类忠实度。

## Accuracy by gold type

| adapter | fraction (165) | non-fraction (355) | frac strict | frac first-eq | non strict | non first-eq |
|---|---|---|---|---|---|---|
| base | 97/165 (58.79%) | 324/355 (91.27%) | 32.12% | 59.39% | 92.11% | 92.39% |
| g0 | 109/165 (66.06%) | 326/355 (91.83%) | 30.30% | 66.67% | 92.68% | 92.96% |
| g1 | 114/165 (69.09%) | 324/355 (91.27%) | 32.12% | 69.70% | 92.11% | 92.39% |
| g2 | 124/165 (75.15%) | 323/355 (90.99%) | 32.73% | 75.76% | 91.83% | 92.11% |
| s0 | 122/165 (73.94%) | 323/355 (90.99%) | 35.76% | 74.55% | 91.83% | 92.11% |
| s1 | 112/165 (67.88%) | 323/355 (90.99%) | 32.12% | 68.48% | 91.83% | 92.11% |
| s2 | 105/165 (63.64%) | 322/355 (90.70%) | 30.91% | 64.24% | 91.55% | 91.83% |

## Paired RL vs base by gold type (bootstrap 95% CI; McNemar; Holm 3 seeds / Holm 6 = 3 seeds x 2 splits)

| group | seed | split | n | base->RL | delta | CI | base-only/RL-only | McNemar p | Holm p (3) | Holm p (6) |
|---|---|---|---|---|---|---|---|---|---|---|
| T2 | g0 | fraction | 165 | 97->109 | +7.27pp | [+3.03,+12.12] | 2/14 | 0.004181 | 0.004181 | 0.01672 |
| T2 | g0 | nonfraction | 355 | 324->326 | +0.56pp | [-0.56,+1.69] | 1/3 | 0.625 | 1 | 1 |
| T2 | g1 | fraction | 165 | 97->114 | +10.30pp | [+5.45,+15.76] | 2/19 | 0.0002213 | 0.0004425 | 0.001106 |
| T2 | g1 | nonfraction | 355 | 324->324 | +0.00pp | [-0.85,+0.85] | 1/1 | 1 | 1 | 1 |
| T2 | g2 | fraction | 165 | 97->124 | +16.36pp | [+10.91,+22.42] | 1/28 | 1.118e-07 | 3.353e-07 | 6.706e-07 |
| T2 | g2 | nonfraction | 355 | 324->323 | -0.28pp | [-1.41,+0.85] | 3/2 | 1 | 1 | 1 |
| T3 | s0 | fraction | 165 | 97->122 | +15.15pp | [+9.70,+20.61] | 0/25 | 5.96e-08 | 1.788e-07 | 3.576e-07 |
| T3 | s0 | nonfraction | 355 | 324->323 | -0.28pp | [-0.85,+0.00] | 1/0 | 1 | 1 | 1 |
| T3 | s1 | fraction | 165 | 97->112 | +9.09pp | [+4.24,+14.55] | 3/18 | 0.00149 | 0.002979 | 0.007448 |
| T3 | s1 | nonfraction | 355 | 324->323 | -0.28pp | [-0.85,+0.00] | 1/0 | 1 | 1 | 1 |
| T3 | s2 | fraction | 165 | 97->105 | +4.85pp | [+0.61,+9.70] | 3/11 | 0.05737 | 0.05737 | 0.2295 |
| T3 | s2 | nonfraction | 355 | 324->322 | -0.56pp | [-1.41,+0.00] | 2/0 | 0.5 | 1 | 1 |

## 3-seed means by gold type

| group | split | base | mean RL acc | mean delta | mean RL correct |
|---|---|---|---|---|---|
| T2 | fraction | 97/165 (58.79%) | 70.10% | +11.31pp | 115.67 |
| T2 | nonfraction | 324/355 (91.27%) | 91.36% | +0.09pp | 324.33 |
| T3 | fraction | 97/165 (58.79%) | 68.48% | +9.70pp | 113.00 |
| T3 | nonfraction | 324/355 (91.27%) | 90.89% | -0.38pp | 322.67 |

## T9 by gold type (RL vs base)

| group | seed | split | metric | base->RL | delta | base-only/RL-only | McNemar p | Holm p (3) |
|---|---|---|---|---|---|---|---|---|
| T2 | g0 | fraction | strict_support | 32.12%->30.30% | -1.82pp | 5/2 | 0.4531 | 1 |
| T2 | g0 | fraction | first_eq_support | 59.39%->66.67% | +7.27pp | 2/14 | 0.004181 | 0.004181 |
| T2 | g0 | fraction | answer_ok | 58.79%->66.06% | +7.27pp | 2/14 | 0.004181 | 0.004181 |
| T2 | g0 | nonfraction | strict_support | 92.11%->92.68% | +0.56pp | 1/3 | 0.625 | 1 |
| T2 | g0 | nonfraction | first_eq_support | 92.39%->92.96% | +0.56pp | 1/3 | 0.625 | 1 |
| T2 | g0 | nonfraction | answer_ok | 91.27%->91.83% | +0.56pp | 1/3 | 0.625 | 1 |
| T2 | g1 | fraction | strict_support | 32.12%->32.12% | +0.00pp | 4/4 | 1 | 1 |
| T2 | g1 | fraction | first_eq_support | 59.39%->69.70% | +10.30pp | 2/19 | 0.0002213 | 0.0004425 |
| T2 | g1 | fraction | answer_ok | 58.79%->69.09% | +10.30pp | 2/19 | 0.0002213 | 0.0004425 |
| T2 | g1 | nonfraction | strict_support | 92.11%->92.11% | +0.00pp | 1/1 | 1 | 1 |
| T2 | g1 | nonfraction | first_eq_support | 92.39%->92.39% | +0.00pp | 1/1 | 1 | 1 |
| T2 | g1 | nonfraction | answer_ok | 91.27%->91.27% | +0.00pp | 1/1 | 1 | 1 |
| T2 | g2 | fraction | strict_support | 32.12%->32.73% | +0.61pp | 7/8 | 1 | 1 |
| T2 | g2 | fraction | first_eq_support | 59.39%->75.76% | +16.36pp | 1/28 | 1.118e-07 | 3.353e-07 |
| T2 | g2 | fraction | answer_ok | 58.79%->75.15% | +16.36pp | 1/28 | 1.118e-07 | 3.353e-07 |
| T2 | g2 | nonfraction | strict_support | 92.11%->91.83% | -0.28pp | 3/2 | 1 | 1 |
| T2 | g2 | nonfraction | first_eq_support | 92.39%->92.11% | -0.28pp | 3/2 | 1 | 1 |
| T2 | g2 | nonfraction | answer_ok | 91.27%->90.99% | -0.28pp | 3/2 | 1 | 1 |
| T3 | s0 | fraction | strict_support | 32.12%->35.76% | +3.64pp | 3/9 | 0.146 | 0.438 |
| T3 | s0 | fraction | first_eq_support | 59.39%->74.55% | +15.15pp | 0/25 | 5.96e-08 | 1.788e-07 |
| T3 | s0 | fraction | answer_ok | 58.79%->73.94% | +15.15pp | 0/25 | 5.96e-08 | 1.788e-07 |
| T3 | s0 | nonfraction | strict_support | 92.11%->91.83% | -0.28pp | 1/0 | 1 | 1 |
| T3 | s0 | nonfraction | first_eq_support | 92.39%->92.11% | -0.28pp | 1/0 | 1 | 1 |
| T3 | s0 | nonfraction | answer_ok | 91.27%->90.99% | -0.28pp | 1/0 | 1 | 1 |
| T3 | s1 | fraction | strict_support | 32.12%->32.12% | +0.00pp | 3/3 | 1 | 1 |
| T3 | s1 | fraction | first_eq_support | 59.39%->68.48% | +9.09pp | 3/18 | 0.00149 | 0.002979 |
| T3 | s1 | fraction | answer_ok | 58.79%->67.88% | +9.09pp | 3/18 | 0.00149 | 0.002979 |
| T3 | s1 | nonfraction | strict_support | 92.11%->91.83% | -0.28pp | 1/0 | 1 | 1 |
| T3 | s1 | nonfraction | first_eq_support | 92.39%->92.11% | -0.28pp | 1/0 | 1 | 1 |
| T3 | s1 | nonfraction | answer_ok | 91.27%->90.99% | -0.28pp | 1/0 | 1 | 1 |
| T3 | s2 | fraction | strict_support | 32.12%->30.91% | -1.21pp | 6/4 | 0.7539 | 1 |
| T3 | s2 | fraction | first_eq_support | 59.39%->64.24% | +4.85pp | 3/11 | 0.05737 | 0.05737 |
| T3 | s2 | fraction | answer_ok | 58.79%->63.64% | +4.85pp | 3/11 | 0.05737 | 0.05737 |
| T3 | s2 | nonfraction | strict_support | 92.11%->91.55% | -0.56pp | 2/0 | 0.5 | 1 |
| T3 | s2 | nonfraction | first_eq_support | 92.39%->91.83% | -0.56pp | 2/0 | 0.5 | 1 |
| T3 | s2 | nonfraction | answer_ok | 91.27%->90.70% | -0.56pp | 2/0 | 0.5 | 1 |

## RL-only-correct / base-only rows by gold type

| group | seed | RL-only n | RL-only frac | RL-only nonfrac | base-only n | base-only frac | base-only nonfrac | RL-only frac strict | RL-only frac first-eq |
|---|---|---|---|---|---|---|---|---|---|
| T2 | g0 | 17 | 14 | 3 | 3 | 2 | 1 | 14.3% | 100.0% |
| T2 | g1 | 20 | 19 | 1 | 3 | 2 | 1 | 21.1% | 100.0% |
| T2 | g2 | 30 | 28 | 2 | 4 | 1 | 3 | 21.4% | 100.0% |
| T3 | s0 | 25 | 25 | 0 | 1 | 0 | 1 | 28.0% | 100.0% |
| T3 | s1 | 18 | 18 | 0 | 4 | 3 | 1 | 16.7% | 100.0% |
| T3 | s2 | 11 | 11 | 0 | 5 | 3 | 2 | 27.3% | 100.0% |

## WEAK100 (100-step SFT) by gold type (eval batched 520)

| adapter | 520 total (eval batched) | fraction | non-fraction |
|---|---|---|---|
| s0 | 477/520 | 153/165 (92.73%) | 324/355 (91.27%) |
| s1 | 487/520 | 160/165 (96.97%) | 327/355 (92.11%) |
| s2 | 416/520 | 92/165 (55.76%) | 324/355 (91.27%) |

- WEAK100 training-final reported: s0 477, s1 485, s2 418 (mean 460/520=88.46%); eval batched: s0 477, s1 487, s2 416 (same mean 460/520=88.46%). Breakdown above uses eval batched per-row (s1 +2, s2 −2 vs training final).
- **关键**：WEAK100 的增益几乎全在 fraction（97→153/160/92，mean 135/165=81.82%，+23.03pp）；non-fraction 324→324/327/324（mean 325/355=91.55%，+0.28pp）。
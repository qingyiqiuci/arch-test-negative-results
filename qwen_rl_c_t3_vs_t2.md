# T3 (#7c) vs T2 (#7b) — exact sequential 520

Seed-mean difference = mean over 3 seeds of per-row correctness (T3 - T2), paired bootstrap over the 520 rows (5000 resamples, seed 12345). Majority = >=2/3 seeds correct; same-seed = s_i vs g_i. Both groups are RL on the same 500-step SFT base; lower is worse.

| group | s0/g0 | s1/g1 | s2/g2 | 3-seed mean | mean acc |
|---|---:|---:|---:|---:|---:|
| T2 (#7b, small pool) | 435/520 | 438/520 | 447/520 | 440.00/520 | 84.62% |
| T3 (#7c, big pool + KL/clip) | 445/520 | 435/520 | 427/520 | 435.67/520 | 83.78% |

- **Seed-mean T3 - T2 = -0.83pp**, paired bootstrap 95% CI [-1.67, -0.06] → T3 显著更低。逐行 seed-mean：T3 更高 9 行、T2 更高 20 行、持平 491 行。
- Majority (>=2/3): T2 440/520 vs T3 438/520；T2-only 4、T3-only 2，McNemar p=0.6875。
- All-3-correct: T2 429/520 vs T3 424/520；T2-only 10、T3-only 5，McNemar p=0.3018。

## Same-seed pairing (s_i vs g_i, 520 rows)

| pair | g_i | s_i | g_i->s_i | delta | CI | g-only/s-only | McNemar p | Holm p (3) |
|---|---|---|---|---|---|---|---|---|
| s0 | g0 | 435->445 | +1.92pp | [+0.38,+3.46] | 3/13 | 0.02127 | 0.04254 |
| s1 | g1 | 438->435 | -0.58pp | [-1.54,+0.19] | 4/1 | 0.375 | 0.375 |
| s2 | g2 | 447->427 | -3.85pp | [-5.77,-1.92] | 24/4 | 0.00018 | 0.00054 |

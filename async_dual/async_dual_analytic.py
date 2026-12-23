"""Lead analytic + Bayesian reference for async_dual (CPU-only; no training).
Computes exact reactive/Oracle/sync bounds and a Bayesian ideal-observer simulation.
Not a substitute for trained closed-loop runs; used for Phase-0 sanity and audit.
"""
import json, random, statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
T, K, D = 128, 24, 8
WF, WS = 0.30, 0.70

def single_tick_posterior(y):
    # y=(g+n)%4, n in {0,1} uniform; prior uniform -> g in {y, y-1} each 1/2
    p = [0.0] * 4
    for g in ((y, (y - 1) % 4)):
        p[g] = 0.5
    return p

def infer_window(ys):
    post = []
    for g in range(4):
        p = 1.0
        for y in ys:
            p *= 0.5 if (y == g or y == (g + 1) % 4) else 0.0
        post.append(p)
    s = sum(post)
    return [p / s for p in post] if s > 0 else [0.25] * 4

def argmax(p):
    return max(range(4), key=lambda i: p[i])

def simulate(strategy, episodes, seed):
    rng = random.Random(seed)
    scores, slows, fasts, boths, missed = [], [], [], [], []
    for _ in range(episodes):
        g = rng.randrange(4)
        gs, paused = [], set()
        for t in range(T):
            if t > 0 and t % K == 0:
                g = rng.choice([x for x in range(4) if x != g])
                if strategy == "B1_sync_think":
                    paused.update(range(t, min(T, t + D)))
            gs.append(g)
        ys = [(gs[t] + rng.randrange(2)) % 4 for t in range(T)]
        s = sl = fa = bo = ms = 0
        belief = [0.25] * 4
        for t in range(T):
            if strategy == "B1_sync_think" and t in paused:
                ms += 1
                continue
            if strategy == "B0_reactive":
                bel = single_tick_posterior(ys[t])
            else:
                if strategy == "T1_async_bidir" and t % D == 0 and t > 0:
                    belief = infer_window(ys[t - D:t])
                if strategy == "B1_sync_think" and t % K == D and t > 0:
                    belief = infer_window(ys[t - D:t])
                bel = belief
            slow_ok = int(argmax(bel) == gs[t])
            fast_ok = 1  # fast cue f_t is observed and deterministic
            s += WF * fast_ok + WS * slow_ok
            sl += slow_ok; fa += fast_ok; bo += fast_ok * slow_ok
        scores.append(s / T); slows.append(sl / T); fasts.append(fa / T); boths.append(bo / T); missed.append(ms / T)
    m = lambda x: st.mean(x)
    return {"score": m(scores), "fast_acc": m(fasts), "slow_acc": m(slows), "both_acc": m(boths), "missed_frac": m(missed)}

out = {
    "protocol": {"T": T, "K": K, "D": D, "weights": {"fast": WF, "slow": WS}, "episodes_per_strategy": 5000, "seed": 20261223},
    "analytic": {
        "B0_reactive_upper_bound": WF * 1.0 + WS * 0.5,
        "Oracle": 1.0,
        "B1_sync_think_upper_bound_if_post_think_perfect": (K - D) / K * 1.0,
        "T1_perfect_thinker_upper_bound": (K - D) / K * 1.0 + D / K * WF,
        "note": "single-tick y leaves g in {y,y-1}; any reactive f(o_t) has slow<=.5; B1 pauses D ticks every K and scores 0 on paused ticks; T1 keeps fast=1 during transition, slow stale for <=D ticks.",
    },
    "bayes_ideal_observer": {},
}
# posterior accuracy on a fresh D-window
rng = random.Random(7)
acc = []
for _ in range(20000):
    g = rng.randrange(4)
    ys = [(g + rng.randrange(2)) % 4 for _ in range(D)]
    p = infer_window(ys)
    acc.append(argmax(p) == g)
out["bayes_ideal_observer"]["fresh_window_D8_post_acc"] = st.mean(acc)
for strat in ["B0_reactive", "T1_async_bidir", "B1_sync_think"]:
    out["bayes_ideal_observer"][strat] = simulate(strat, 5000, 20261223)

p = HERE / "async_dual_analytic.json"
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False, indent=2))
print("saved", p)

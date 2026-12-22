"""Positive-control sanity check for the periodicity detector used in analyze_loop.py.
Generates synthetic trajectories with known periods and reports centered-state lag
similarities, top-1 symbol period fractions and FFT dominant period/share.
CPU-only, fast.
"""
import json, sys
import numpy as np

sys.path.insert(0, "arch_test")
from loop_periodicity import acf_curve, fft_period, periodicity_of_symbols

rng = np.random.default_rng(0)
N, K, D = 300, 10, 128
t = rng.normal(size=(N, 1, D))
v = rng.normal(size=(N, 1, D))
w = rng.normal(size=(N, 1, D))
ks = np.arange(K)[None, :, None]


def sims(x):
    xc = x - x.mean(1, keepdims=True)
    xc = xc / (np.linalg.norm(xc, axis=-1, keepdims=True) + 1e-12)
    return {str(tau): float((xc[:, :-tau] * xc[:, tau:]).sum(-1).mean()) for tau in (1, 2, 3, 4, 5)}


cases = {}
# 1. convergence to a fixed point (no oscillation): geometric decay + tiny noise
x = t + (v * (0.55 ** ks)) + 0.01 * rng.normal(size=(N, K, D))
cases["convergent"] = x
# 2. period-2 symbolic/state oscillation
x = t + ((-1.0) ** ks) * v + 0.01 * rng.normal(size=(N, K, D))
cases["period2"] = x
# 3. period-3 oscillation
phase = 2 * np.pi * ks / 3.0
x = t + np.cos(phase) * v + np.sin(phase) * w + 0.01 * rng.normal(size=(N, K, D))
cases["period3"] = x
# 4. drift / linear ramp with no fixed point
x = t + ks * v + 0.01 * rng.normal(size=(N, K, D))
cases["drift"] = x

res = {}
for name, x in cases.items():
    xc = x - x.mean(1, keepdims=True)
    # synthetic top-1 symbol: quantize projection onto first PC into 21 bins; period patterns show up
    proj = (xc * v).sum(-1)
    top1 = np.digitize(proj, np.quantile(proj, np.linspace(0, 1, 22)[1:-1]))
    sym = periodicity_of_symbols(top1)
    # scalar curve: norm of centered state, autocorr/fft
    curve = np.linalg.norm(xc, axis=-1).mean(0)
    res[name] = {
        "centered_sim": sims(x),
        "symbols": {k: v for k, v in sym.items() if k.startswith("exact_period") or k == "last4_alternating_frac"},
        "norm_curve_acf": acf_curve(curve, 5),
        "norm_curve_fft": fft_period(curve),
    }
print(json.dumps(res, indent=1))
json.dump(res, open("arch_test/detector_sanity.json", "w"), indent=1)

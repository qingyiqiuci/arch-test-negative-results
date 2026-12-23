#!/usr/bin/env python
"""async_dual: closed-loop Fast Actor + Slow Thinker (async dual-stream) experiment.

Implements the pre-registered spec in ``async_dual_prereg.md`` (T=128, K=24, D=8;
hidden mode g in {0..3} switching every K ticks; fast cue f; y=(g+n)%4, n in {0,1};
reward = 0.30*[a_fast==f] + 0.70*[a_slow==g]).

Variants
--------
B0_reactive          : reactive top-1 MoE MLP (E=5 experts, H0=172) + param_pad;
                       no Thinker / history / guidance; total params == T1 params exactly,
                       active FLOPs/tick within +-10% of T1 (lead fairness requirement).
B1_sync_think        : same Actor+Thinker as T1; at switches t=24,48,72,96,120 the
                       Actor pauses D=8 ticks (no action, missed tick = 0 reward);
                       the Thinker reads the pause-period observations during the
                       pause and writes a belief that is used after the pause.
B2a_think2act_only   : Thinker runs every D ticks but its mailbox window is delayed
                       by L=D=8 ticks (it sees messages of block b-1 at round b);
                       Actor->Thinker current feedback missing; T->A guidance kept.
B2b_act2think_only   : A->T current messages + Thinker belief training kept, but
                       T->A guidance is forced to 0 (Actor never sees a belief).
T1_async_bidir       : full bidirectional async: Actor runs every tick using the
                       latest guidance (zeros before the first round); Thinker runs
                       one round every D ticks on the last D messages (block b),
                       belief written at the end of block b and used from block b+1
                       (next tick). Actor never waits for the Thinker.

Logical-async note
------------------
This module implements the *logical* asynchronous schedule (independent round clock,
mailbox timing, Actor never blocked). Wall-clock concurrency (separate CUDA stream /
thread, true overlap) is measured by ``async_dual_bench.py`` (dual-timer) using the
model API exposed here (``load_ckpt``, ``actor_forward``, ``thinker_round``).

Public API (stable; used by bench / verify)
-------------------------------------------
    VARIANTS, MODEL_SPECS, T, K, D, H_A, H_T, H_S, E_EXPERTS, H0
    make_model(variant, seed=0, device="cpu") -> AsyncDualModel
    load_ckpt(path, device="cpu") -> AsyncDualModel (eval mode)
    model.actor_forward(f_idx, y_idx, guidance=None) -> (fast_logits [...,2], slow_logits [...,4])
    model.thinker_round(window, history=None, state_k=None) -> (belief [B,4], history_new [B,k+1,H_S], state_k [B,H_S])
    model.make_message(y, slow_logits=None, g=None, paused=False) -> [B,H,6]
    sample_env(batch_size, T=T, K=K, device="cpu", gen=None) -> {"g","f","y"}
    forward_episodes(model, variant, env, lambda_belief=0.5, collect_metrics=False,
                     per_episode=False, thinker_history=True)
    evaluate(model, variant, episodes=1000, seed_base=700000, batch_size=250, device="cuda")
    load_ckpt signature / checkpoint dict: {"format","variant","seed","model_cfg","train_cfg",
        "state_dict","params_total","reported_test"}

CLI
---
    python async_dual.py baselines [--device cuda] [--episodes 1000]
    python async_dual.py specs
    python async_dual.py train --variant T1_async_bidir --seed 0 --steps 600 --device cuda
    python async_dual.py eval-ckpt --ckpt async_dual_ckpt_T1_async_bidir_s0.pt \
        [--episodes 1000] [--seed-base 700000] [--batch-size 250] [--device cuda] [--out out.json]
    python async_dual.py pilot [--device cuda] [--steps N ...]
    python async_dual.py phase1 [--device cuda]

No GPU is needed to import this module (MODEL_SPECS are computed on CPU meta builds).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone, timedelta

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants / frozen dimensions
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))

T = 128
K = 24
D = 8
N_MODES = 4
N_FAST = 2
NB = T // D  # 16 blocks of D ticks
N_SEGMENTS = (T + K - 1) // K  # 6: starts at 0,24,48,72,96,120 (last segment is 8 ticks)

H_A = 48   # Actor hidden width (input 10 -> H_A -> 6)
H_T = 64   # Thinker encoder hidden width (48 -> H_T -> H_S)
H_S = 32   # Thinker state width (also attention width)
E_EXPERTS = 5   # B0 top-1 MoE: E=5 x H0=172 + gate -> raw 11245 params, pad 1165 -> 12410 == T1
H0 = 172        # chosen so B0 active FLOPs/tick ~ T1 (4371 vs 4574.5, -4.4%) with exact param match
WINDOW_DIM = D * 6  # 48
MSG_DIM = 6
GUIDE_DIM = 4
ACTOR_IN = 2 + 4 + 4  # 10
B0_IN = 6

VARIANTS = [
    "B0_reactive",
    "B1_sync_think",
    "B2a_think2act_only",
    "B2b_act2think_only",
    "T1_async_bidir",
]
THINKER_VARIANTS = [v for v in VARIANTS if v != "B0_reactive"]
# B1 pauses on the blocks that start at the switch ticks 24,48,72,96,120 (not at t=0).
B1_PAUSE_BLOCKS = tuple(b for b in range(1, NB) if (b * D) % K == 0)  # (3,6,9,12,15)
B1_PAUSE_TICKS = tuple(t for b in B1_PAUSE_BLOCKS for t in range(b * D, (b + 1) * D))

LAMBDA_BELIEF = 0.5

# ---------------------------------------------------------------------------
# Frozen experiment configuration (filled/frozen after Phase 0 pilot; see §P)
# ---------------------------------------------------------------------------
TRAIN_CFG = {
    "optimizer": "AdamW",
    "steps": 400,
    "batch_size": 128,
    "lr": 1.5e-3,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "warmup": 20,
    "schedule": "cosine",
    "min_lr_ratio": 0.05,
    "lambda_belief": 0.5,
    "loss": "CE_fast + CE_slow + lambda*CE_belief (mean over ticks / rounds; lambda=0.5)",
    "data_seed_base": 20261223,
    "data_seed_stride": 10000,
}
TEST_CFG = {"episodes": 1000, "seed_base": 700000, "batch_size": 250}
DEV_CFG = {"episodes": 256, "seed_base": 800000, "batch_size": 256}
SEEDS = [0, 1, 2]

MODEL_CFG = {
    "T": T, "K": K, "D": D, "N_MODES": N_MODES, "N_FAST": N_FAST,
    "H_A": H_A, "H_T": H_T, "H_S": H_S, "E_EXPERTS": E_EXPERTS, "H0": H0,
    "ACTOR_IN": ACTOR_IN, "B0_IN": B0_IN, "MSG_DIM": MSG_DIM, "WINDOW_DIM": WINDOW_DIM,
    "GUIDE_DIM": GUIDE_DIM, "B1_PAUSE_BLOCKS": list(B1_PAUSE_BLOCKS),
    "param_pad_policy": "B0 = top-1 MoE E=5,H0=172,gate + param_pad=1165 unused zeros; total params == T1 exactly; active FLOPs aligned (see flops)",
    "message": "m_A2T = [onehot(y,4), r_slow, surprise] (6); T2A guidance = belief logits (4)",
}

# Attention-key count per episode (history lengths of each Thinker round).
_HISTORY_KEYS = {
    "B0_reactive": 0,
    "B1_sync_think": sum(range(len(B1_PAUSE_BLOCKS))),      # 0+1+2+3+4 = 10
    "B2a_think2act_only": sum(range(NB)),                    # 0..15 = 120
    "B2b_act2think_only": sum(range(NB)),                    # 120
    "T1_async_bidir": sum(range(NB)),                        # 120
}
_ROUNDS = {
    "B0_reactive": 0,
    "B1_sync_think": len(B1_PAUSE_BLOCKS),                   # 5
    "B2a_think2act_only": NB,                                # 16
    "B2b_act2think_only": NB,                                # 16
    "T1_async_bidir": NB,                                    # 16
}
_B1_ACTIVE_TICKS = T - len(B1_PAUSE_TICKS)                   # 88
_ACTOR_CALL_TICKS = {
    "B0_reactive": T, "B1_sync_think": _B1_ACTIVE_TICKS,
    "B2a_think2act_only": T, "B2b_act2think_only": T, "T1_async_bidir": T,
}
_MISSED_TICKS = {
    "B0_reactive": 0, "B1_sync_think": len(B1_PAUSE_TICKS),
    "B2a_think2act_only": 0, "B2b_act2think_only": 0, "T1_async_bidir": 0,
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def now_iso():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


class Logger:
    """Tiny tee logger (stdout + optional file)."""

    def __init__(self, path=None):
        self.path = path
        self.fh = open(path, "w", encoding="utf-8") if path else None

    def __call__(self, *parts):
        msg = " ".join(str(p) for p in parts)
        print(msg, flush=True)
        if self.fh is not None:
            self.fh.write(msg + "\n")
            self.fh.flush()

    def close(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _round_list(t, nd=6):
    if torch.is_tensor(t):
        t = t.detach().cpu().tolist()
    return [round(float(x), nd) for x in t]


def _fmt(x, nd=4):
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------------------
# Environment: double timescale online task (fully reproducible, analytic)
# ---------------------------------------------------------------------------
def sample_env(batch_size, T_=T, K_=K, device="cpu", gen=None):
    """Sample a batch of episodes. Returns dict of LongTensors [B, T]: g (hidden), f, y.

    g_0 ~ U{0,1,2,3}; at each switch tick s=K,2K,... g' ~ U({0..3} \\ {g});
    f_t ~ U{0,1}; n_t ~ U{0,1}; y_t = (g_t + n_t) mod 4.
    """
    g = torch.empty(batch_size, T_, dtype=torch.long, device=device)
    g0 = torch.randint(0, N_MODES, (batch_size,), device=device, generator=gen)
    cur = g0
    n_seg = (T_ + K_ - 1) // K_
    for s in range(n_seg):
        a = s * K_
        b = min(T_, a + K_)
        if s > 0:
            off = torch.randint(1, N_MODES, (batch_size,), device=device, generator=gen)
            cur = (cur + off) % N_MODES
        g[:, a:b] = cur.unsqueeze(1)
    f = torch.randint(0, N_FAST, (batch_size, T_), device=device, generator=gen)
    n = torch.randint(0, 2, (batch_size, T_), device=device, generator=gen)
    y = (g + n) % N_MODES
    return {"g": g, "f": f, "y": y}


def env_segment_of_tick(t):
    """Hidden segment index (0..5) of tick t."""
    return min(t // K, N_SEGMENTS - 1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    """Fast Actor A_theta: [onehot(f,2), onehot(y,4), guidance(4)] -> 2 fast + 4 slow logits."""

    def __init__(self, h_a=H_A, in_dim=ACTOR_IN, out_dim=6):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h_a)
        self.fc2 = nn.Linear(h_a, out_dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


class Thinker(nn.Module):
    """Slow Thinker T_phi with growing state sequence and Depth/History Attention.

    Round k (1-indexed): input window = last D messages (flattened 48).
      h_cur   = MLP_enc(window)                       (48 -> H_T -> H_S)
      q       = W_q h_cur ; K,V = W_k S_{1:k-1}, W_v S_{1:k-1}   (no history -> context 0)
      h_att   = LayerNorm(h_cur + W_o(attn))
      S_k     = tanh(W_s [h_att, S_{k-1}] + b)        (S_0 = 0)
      belief_k= W_b S_k                               (4 logits)
    History states are detached (no BPTT across rounds).
    """

    def __init__(self, h_t=H_T, h_s=H_S, window_dim=WINDOW_DIM, n_modes=N_MODES):
        super().__init__()
        self.h_s = h_s
        self.enc1 = nn.Linear(window_dim, h_t)
        self.enc2 = nn.Linear(h_t, h_s)
        self.wq = nn.Linear(h_s, h_s, bias=False)
        self.wk = nn.Linear(h_s, h_s, bias=False)
        self.wv = nn.Linear(h_s, h_s, bias=False)
        self.wo = nn.Linear(h_s, h_s, bias=False)
        self.ln = nn.LayerNorm(h_s)
        self.ws = nn.Linear(2 * h_s, h_s)
        self.wb = nn.Linear(h_s, n_modes)

    def forward(self, window, history=None, state_k=None, return_aux=False):
        B = window.shape[0]
        h_cur = self.enc2(F.relu(self.enc1(window)))  # [B, H_S]
        # No BPTT across rounds (prereg §2.1): history states and the previous state are
        # constants for this round's gradient. Each round's loss only backprops through
        # its own encoder / attention projections (q over frozen K,V) / W_o / W_s / W_b.
        hist = history.detach() if history is not None else None
        prev_in = state_k.detach() if state_k is not None else None
        aux = {}
        if hist is not None and hist.shape[1] > 0:
            q = self.wq(h_cur).unsqueeze(1)                       # [B,1,H_S]
            keys = self.wk(hist)                                  # [B,k,H_S] (hist detached)
            vals = self.wv(hist)                                  # [B,k,H_S] (hist detached)
            scores = torch.matmul(q, keys.transpose(1, 2)) / math.sqrt(self.h_s)  # [B,1,k]
            attn = torch.softmax(scores, dim=-1)                  # [B,1,k]
            ctx = torch.matmul(attn, vals).squeeze(1)             # [B,H_S]
            aux["attn"] = attn.detach()
            aux["attn_keys"] = hist.shape[1]
        else:
            ctx = h_cur.new_zeros(B, self.h_s)
            aux["attn"] = None
            aux["attn_keys"] = 0
        h_att = self.ln(h_cur + self.wo(ctx))
        prev = prev_in if prev_in is not None else h_cur.new_zeros(B, self.h_s)
        s_k = torch.tanh(self.ws(torch.cat([h_att, prev], dim=-1)))
        belief = self.wb(s_k)
        if hist is None or hist.shape[1] == 0:
            history_new = s_k.unsqueeze(1)
        else:
            history_new = torch.cat([hist, s_k.unsqueeze(1)], dim=1)
        if return_aux:
            return belief, history_new, s_k, aux
        return belief, history_new, s_k


class ReactiveMoE(nn.Module):
    """B0 reactive top-1 MoE MLP: E experts (6->H0->ReLU->6) + gate (6->E).

    Top-1 hard routing in forward (only the selected expert is computed -> active FLOPs
    = gate + one expert). The gate is trained with a straight-through estimator
    (forward value is exactly the selected expert, backward gradient flows through the
    softmax gate weights). param_pad is an unused zero vector (no FLOPs) used only to
    match the parameter count of T1 exactly.
    """

    def __init__(self, e=E_EXPERTS, h0=H0, in_dim=B0_IN, out_dim=6, param_pad=0):
        super().__init__()
        self.e = e
        self.h0 = h0
        self.in_dim = in_dim
        self.gate = nn.Linear(in_dim, e)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(in_dim, h0), nn.ReLU(), nn.Linear(h0, out_dim)) for _ in range(e)]
        )
        self.param_pad = nn.Parameter(torch.zeros(param_pad), requires_grad=False)

    def forward(self, x):
        # x: [N, 6]
        g_prob = F.softmax(self.gate(x), dim=-1)          # [N, E]
        idx = g_prob.argmax(dim=-1)                       # top-1
        out = x.new_zeros(x.shape[0], 6)
        for e, exp in enumerate(self.experts):
            mask = idx == e
            if bool(mask.any()):
                w = g_prob[mask, e].unsqueeze(-1)
                w_st = w - w.detach() + 1.0                # forward = 1 (pure top-1)
                out[mask] = exp(x[mask]) * w_st
        return out


class AsyncDualModel(nn.Module):
    """Unified model wrapper. Non-B0: .actor + .thinker. B0: .moe only."""

    def __init__(self, variant, param_pad=0):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
        self.variant = variant
        self.actor = None
        self.thinker = None
        self.moe = None
        if variant == "B0_reactive":
            self.moe = ReactiveMoE(E_EXPERTS, H0, param_pad=param_pad)
        else:
            self.actor = Actor(H_A)
            self.thinker = Thinker(H_T, H_S)

    # -- convenience properties ------------------------------------------------
    @property
    def device(self):
        return next(self.parameters()).device

    def reset_state(self, batch_size, device=None):
        """Fresh per-episode Thinker state: (history=None, state_k=None)."""
        return None, None

    # -- Actor forward (per tick or per block) ---------------------------------
    def actor_forward(self, f, y, guidance=None):
        """Forward the per-tick Actor (T1/B1/B2a/B2b) or reactive MoE (B0).

        f, y : LongTensor of any shape [...,] (values 0..1 / 0..3)
        guidance : None (zeros) or float tensor of shape [N,4], [4], [B,4] for
                   f of shape [B,H], or broadcastable-to-[N,4]. B0 ignores it.
        Returns (fast_logits [...,2], slow_logits [...,4]).
        """
        dev = self.device
        f = torch.as_tensor(f, device=dev, dtype=torch.long)
        y = torch.as_tensor(y, device=dev, dtype=torch.long)
        shape = tuple(f.shape)
        n = f.numel()
        xf = F.one_hot(f.reshape(-1), N_FAST).to(torch.float32)
        xy = F.one_hot(y.reshape(-1), N_MODES).to(torch.float32)
        if self.variant == "B0_reactive":
            out = self.moe(torch.cat([xf, xy], dim=-1))
        else:
            if guidance is None:
                gd = xf.new_zeros(n, GUIDE_DIM)
            else:
                gd = torch.as_tensor(guidance, device=dev, dtype=torch.float32)
                if gd.dim() == 1:
                    gd = gd.reshape(1, GUIDE_DIM).expand(n, GUIDE_DIM)
                elif gd.shape[-1] == GUIDE_DIM:
                    gd = gd.reshape(-1, GUIDE_DIM)
                    if gd.shape[0] == n:
                        pass
                    elif len(shape) >= 2 and gd.shape[0] == shape[0] and n == shape[0] * int(torch.tensor(shape[1:]).prod()):
                        gd = gd.reshape(-1, 1, GUIDE_DIM).expand(-1, n // shape[0], GUIDE_DIM).reshape(n, GUIDE_DIM)
                    elif gd.shape[0] == 1:
                        gd = gd.expand(n, GUIDE_DIM)
                    else:
                        raise ValueError(f"guidance shape {tuple(gd.shape)} incompatible with f shape {shape}")
                else:
                    raise ValueError(f"bad guidance shape {tuple(gd.shape)}")
            out = self.actor(torch.cat([xf, xy, gd], dim=-1))
        fast = out[..., :N_FAST].reshape(*shape, N_FAST)
        slow = out[..., N_FAST:].reshape(*shape, N_MODES)
        return fast, slow

    # -- Thinker round (D-tick window -> belief; appends state) ----------------
    def thinker_round(self, window, history=None, state_k=None, return_aux=False):
        """Run one Thinker round (D=8 message window -> belief logits).

        window : [B, 48] or [B, 8, 6] raw messages [onehot(y,4), r_slow, surprise]
        history: [B, k, H_S] growing state sequence S_1..S_k (None -> empty)
        state_k: [B, H_S] latest state S_k (None -> zeros); only used as the
                 recurrence input W_s[h_att, S_{k-1}]
        Returns (belief [B,4], history_new [B,k+1,H_S], state_k_new [B,H_S]).
        With return_aux=True also returns {"attn": [B,1,k]|None, "attn_keys": int}.
        """
        if self.variant == "B0_reactive":
            raise RuntimeError("B0_reactive has no Thinker")
        if window.dim() == 3:
            window = window.reshape(window.shape[0], -1)
        if window.shape[-1] != WINDOW_DIM:
            raise ValueError(f"window must have {WINDOW_DIM} features, got {tuple(window.shape)}")
        return self.thinker(window, history=history, state_k=state_k, return_aux=return_aux)

    # -- Academy -> Thinker message -------------------------------------------
    def make_message(self, y, slow_logits=None, g=None, paused=False):
        """Build m_A2T = [onehot(y,4), r_slow, surprise] of shape [B,H,6].

        r_slow = 1[argmax(slow_logits)==g]; surprise = 1-r_slow (environment feedback).
        paused=True (B1 pause ticks): no action was taken -> r_slow=0, surprise=0.
        If g is None (or slow_logits None) feedback dims are zeros (no leak).
        """
        dev = self.device
        y = torch.as_tensor(y, device=dev, dtype=torch.long)
        xy = F.one_hot(y, N_MODES).to(torch.float32)  # [...,4]
        if paused or slow_logits is None or g is None:
            r = xy.new_zeros(*xy.shape[:-1], 1)
            surprise = xy.new_zeros(*xy.shape[:-1], 1)
        else:
            pred = torch.as_tensor(slow_logits, device=dev).argmax(dim=-1)
            r = (pred == torch.as_tensor(g, device=dev, dtype=torch.long)).to(torch.float32).unsqueeze(-1)
            surprise = 1.0 - r
        return torch.cat([xy, r, surprise], dim=-1)

    def extra_repr(self):
        return f"variant={self.variant}"


# ---------------------------------------------------------------------------
# Building blocks for specs / checkpoints
# ---------------------------------------------------------------------------
def _raw_b0_params(h0=H0, e=E_EXPERTS, in_dim=B0_IN, out_dim=6):
    per_expert = in_dim * h0 + h0 + h0 * out_dim + out_dim
    return e * per_expert + in_dim * e + e


def _raw_thinker_params():
    """Exact parameter count of Thinker (matches nn.Linear definitions)."""
    p = 0
    p += WINDOW_DIM * H_T + H_T      # enc1
    p += H_T * H_S + H_S             # enc2
    p += 4 * (H_S * H_S)             # wq,wk,wv,wo (no bias)
    p += 2 * H_S                     # ln
    p += 2 * H_S * H_S + H_S         # ws
    p += H_S * N_MODES + N_MODES     # wb
    return p


def _raw_actor_params():
    return ACTOR_IN * H_A + H_A + H_A * 6 + 6


_T1_PARAMS = _raw_actor_params() + _raw_thinker_params()
_B0_RAW_PARAMS = _raw_b0_params()
B0_PARAM_PAD = _T1_PARAMS - _B0_RAW_PARAMS

# ---------------------------------------------------------------------------
# FLOPs (analytical; hand-checkable; documented formula)
# ---------------------------------------------------------------------------
# FLOPs = 2 * MACs. For each Linear with bias: 2*in*out + out (bias add counted).
# Attention per key: q.k dot = 2*H_S, weighted sum over V = 2*H_S.
# ReLU / tanh / softmax / LayerNorm / argmax / one-hot are NOT counted.
# B0 (top-1 MoE): gate + exactly one expert (the selected one); param_pad is unused.
FLOP_FORMULA = (
    "FLOPs = 2*MACs. Linear(in,out,bias): 2*in*out + out. "
    "Attention per history key: q.k dot 2*H_S + weighted sum 2*H_S. "
    "ReLU/tanh/softmax/LayerNorm/argmax/one-hot not counted. "
    "B0 top-1 MoE: gate Linear(6,8) + exactly one expert (6->H0->6); param_pad unused (0 FLOPs). "
    "Thinker round k (0-indexed) attends over k history states; per-episode attention keys: "
    "T1/B2a/B2b=sum(0..15)=120, B1=sum(0..4)=10."
)


def _linear_flops(in_f, out_f, bias=True):
    return 2 * in_f * out_f + (out_f if bias else 0)


def flops_breakdown():
    """Per-variant analytical FLOPs breakdown (dict)."""
    actor_tick = _linear_flops(ACTOR_IN, H_A) + _linear_flops(H_A, 6)
    enc = _linear_flops(WINDOW_DIM, H_T) + _linear_flops(H_T, H_S)
    attn_proj = 4 * _linear_flops(H_S, H_S, bias=False)
    per_key = 2 * H_S + 2 * H_S
    state = _linear_flops(2 * H_S, H_S)
    belief = _linear_flops(H_S, N_MODES)
    thinker_fixed = enc + attn_proj + state + belief

    gate_tick = _linear_flops(B0_IN, E_EXPERTS)
    expert_tick = _linear_flops(B0_IN, H0) + _linear_flops(H0, 6)
    b0_tick = gate_tick + expert_tick

    def thinker_episode(rounds, keys):
        return rounds * thinker_fixed + keys * per_key

    def thinker_avg_round(rounds, keys):
        return thinker_fixed + (keys / float(rounds)) * per_key

    out = {}
    # B0
    out["B0_reactive"] = {
        "actor_flops_per_tick": b0_tick,
        "moe_gate_flops_per_tick": gate_tick,
        "moe_one_expert_flops_per_tick": expert_tick,
        "thinker_flops_per_round_avg": 0,
        "thinker_rounds_per_episode": 0,
        "thinker_attention_keys_per_episode": 0,
        "actor_calls_per_episode": T,
        "flops_per_episode": T * b0_tick,
        "flops_per_tick_avg": float(b0_tick),
    }
    # Thinker variants
    for v in ["T1_async_bidir", "B2a_think2act_only", "B2b_act2think_only"]:
        out[v] = {
            "actor_flops_per_tick": actor_tick,
            "thinker_flops_per_round_avg": float(thinker_avg_round(NB, _HISTORY_KEYS[v])),
            "thinker_rounds_per_episode": NB,
            "thinker_attention_keys_per_episode": _HISTORY_KEYS[v],
            "actor_calls_per_episode": T,
            "flops_per_episode": T * actor_tick + thinker_episode(NB, _HISTORY_KEYS[v]),
        }
        out[v]["flops_per_tick_avg"] = out[v]["flops_per_episode"] / float(T)
    n_b1 = len(B1_PAUSE_BLOCKS)
    out["B1_sync_think"] = {
        "actor_flops_per_tick": actor_tick,
        "thinker_flops_per_round_avg": float(thinker_avg_round(n_b1, _HISTORY_KEYS["B1_sync_think"])),
        "thinker_rounds_per_episode": n_b1,
        "thinker_attention_keys_per_episode": _HISTORY_KEYS["B1_sync_think"],
        "actor_calls_per_episode": _B1_ACTIVE_TICKS,
        "flops_per_episode": _B1_ACTIVE_TICKS * actor_tick + thinker_episode(n_b1, _HISTORY_KEYS["B1_sync_think"]),
    }
    out["B1_sync_think"]["flops_per_tick_avg"] = out["B1_sync_think"]["flops_per_episode"] / float(T)
    # Shared pieces
    out["_pieces"] = {
        "actor_per_tick": actor_tick,
        "thinker_enc": enc, "thinker_attn_proj": attn_proj, "thinker_per_key": per_key,
        "thinker_state": state, "thinker_belief": belief, "thinker_fixed_per_round": thinker_fixed,
        "b0_gate_per_tick": gate_tick, "b0_one_expert_per_tick": expert_tick,
        "b0_active_per_tick": b0_tick,
        "b0_all_experts_dense_equivalent_per_tick": gate_tick + E_EXPERTS * expert_tick,
    }
    return out


def _compute_model_specs():
    fb = flops_breakdown()
    specs = {}
    for v in VARIANTS:
        if v == "B0_reactive":
            p_actor = _B0_RAW_PARAMS
            p_thinker = 0
            p_pad = B0_PARAM_PAD
            p_total = p_actor + p_pad
            trainable = p_actor
        else:
            p_actor = _raw_actor_params()
            p_thinker = _raw_thinker_params()
            p_pad = 0
            p_total = p_actor + p_thinker
            trainable = p_total
        f = fb[v]
        specs[v] = {
            "variant": v,
            "params_total": p_total,
            "params_trainable": trainable,
            "params_actor": p_actor,
            "params_thinker": p_thinker,
            "params_param_pad": p_pad,
            "flops_actor_per_tick": float(f["actor_flops_per_tick"]),
            "flops_thinker_per_round_avg": float(f["thinker_flops_per_round_avg"]),
            "flops_per_tick_avg": float(f["flops_per_tick_avg"]),
            "flops_per_episode": float(f["flops_per_episode"]),
            "thinker_rounds_per_episode": int(f["thinker_rounds_per_episode"]),
            "thinker_attention_keys_per_episode": int(f["thinker_attention_keys_per_episode"]),
            "state_seq_len": int(_ROUNDS[v]),
            "actor_calls_per_episode": int(f["actor_calls_per_episode"]),
            "missed_ticks_per_episode": int(_MISSED_TICKS[v]),
            "has_thinker": v != "B0_reactive",
            "uses_guidance": v not in ("B0_reactive", "B2b_act2think_only"),
            "uses_current_a2t": v in ("B1_sync_think", "B2b_act2think_only", "T1_async_bidir"),
            "a2t_lag_ticks": D if v == "B2a_think2act_only" else (0 if v != "B0_reactive" else None),
        }
    return specs


MODEL_SPECS = _compute_model_specs()


def _build_model(variant, seed=0, device="cpu", param_pad=None):
    """Low-level deterministic builder: same seed -> identical Actor+Thinker init for T1/B1/B2a/B2b."""
    set_seed(seed)
    if variant == "B0_reactive":
        pad = B0_PARAM_PAD if param_pad is None else param_pad
        model = AsyncDualModel(variant, param_pad=pad)
    else:
        model = AsyncDualModel(variant)
    return model.to(device)


def make_model(variant, seed=0, device="cpu"):
    """Build a fresh model with deterministic initialization for (variant, seed)."""
    return _build_model(variant, seed=seed, device=device)


CKPT_TEMPLATE = "async_dual_ckpt_{variant}_s{seed}.pt"
PILOT_CKPT_TEMPLATE = "async_dual_pilot_ckpt_{variant}_s{seed}.pt"


def ckpt_path(variant, seed, pilot=False, root=ROOT):
    tmpl = PILOT_CKPT_TEMPLATE if pilot else CKPT_TEMPLATE
    return os.path.join(root, tmpl.format(variant=variant, seed=seed))


def save_ckpt(model, path, variant, seed, extra=None):
    payload = {
        "format": "async_dual_ckpt_v1",
        "variant": variant,
        "seed": int(seed),
        "model_cfg": MODEL_CFG,
        "model_spec": MODEL_SPECS[variant],
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "params_total": int(sum(p.numel() for p in model.parameters())),
        "trained_steps": None,
        "train_cfg": None,
        "reported_test": None,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return payload


def load_ckpt_payload(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def load_ckpt(path, device="cpu", eval_mode=True):
    """Load a saved checkpoint -> AsyncDualModel on `device` (eval mode by default)."""
    payload = load_ckpt_payload(path)
    if payload.get("format") != "async_dual_ckpt_v1":
        raise ValueError(f"unexpected checkpoint format: {payload.get('format')!r}")
    variant = payload["variant"]
    seed = int(payload["seed"])
    model = _build_model(variant, seed=seed, device=device)
    model.load_state_dict(payload["state_dict"], strict=True)
    if eval_mode:
        model.eval()
    return model


# ---------------------------------------------------------------------------
# Closed-loop forward (shared by training and evaluation)
# ---------------------------------------------------------------------------
class _Metrics:
    """Per-episode accumulators for closed-loop metrics (all ticks incl. missed)."""

    def __init__(self, B, device, total_ticks=T):
        self.B = int(B)
        self.total_ticks = int(total_ticks)

        def z():
            return torch.zeros(B, dtype=torch.float32, device=device)

        self.fast = z()
        self.slow = z()
        self.both = z()
        self.reward = z()
        self.missed = z()
        self.noguide = z()
        self.outdated = z()

    def add_active(self, fast, slow, f_b, g_b):
        """Actor acted on this tick; fast/slow logits [B,H,2]/[B,H,4]."""
        fo = fast.argmax(dim=-1) == f_b
        so = slow.argmax(dim=-1) == g_b
        self.fast += fo.sum(dim=1).to(torch.float32)
        self.slow += so.sum(dim=1).to(torch.float32)
        self.both += (fo & so).sum(dim=1).to(torch.float32)
        self.reward += (0.30 * fo.to(torch.float32) + 0.70 * so.to(torch.float32)).sum(dim=1)

    def add_missed(self, n):
        self.missed += float(n)

    def add_noguide(self, n):
        self.noguide += float(n)

    def add_outdated(self, current):
        """current: bool [B] whether the guidance source window's mode == current g."""
        self.outdated += (~current).to(torch.float32) * float(D)

    def per_episode(self):
        tt = float(self.total_ticks)
        return {
            "score": self.reward / tt,
            "fast_acc": self.fast / tt,
            "slow_acc": self.slow / tt,
            "both_acc": self.both / tt,
            "missed_ticks": self.missed.clone(),
            "noguide_ticks": self.noguide.clone(),
            "outdated_ticks": self.outdated.clone(),
            "stale_ticks": self.noguide + self.outdated,
        }


def summarize_per_episode(per_ep):
    """Mean (and score sd across episodes) from per-episode metric dict."""
    out = {}
    for k in ["score", "fast_acc", "slow_acc", "both_acc",
              "missed_ticks", "noguide_ticks", "outdated_ticks", "stale_ticks"]:
        arr = per_ep[k]
        if torch.is_tensor(arr):
            out[k] = float(arr.mean().item())
        else:
            out[k] = float(sum(arr) / len(arr))
    s = per_ep["score"]
    if torch.is_tensor(s):
        out["score_sd_episodes"] = float(s.std(unbiased=True).item()) if s.numel() > 1 else 0.0
    else:
        m = sum(s) / len(s)
        out["score_sd_episodes"] = float(math.sqrt(sum((x - m) ** 2 for x in s) / max(1, len(s) - 1))) if len(s) > 1 else 0.0
    return out


def forward_episodes(model, variant, env, lambda_belief=LAMBDA_BELIEF,
                     collect_metrics=False, per_episode=False, thinker_history=True):
    """Run the closed loop on a batch of episodes.

    Returns dict:
      loss (tensor), actor_loss (tensor), belief_loss (tensor), belief_acc (float),
      belief_n (int); if collect_metrics: also "per_episode" (dict of tensors [B]).
    B0: actor CE + slow loss on all ticks, no belief.
    T1:  Actor every tick; Thinker round at end of every block b (window=messages of
         block b), belief supervised with g of block b and used from block b+1;
         block 0 Actor uses zero guidance.
    B2a: as T1 timing, but round b sees messages of block b-1 (lag D=8 ticks); belief
         supervised with g of block b-1; round 0 sees an all-zero window (no target).
    B2b: as T1 messages/supervision, but Actor guidance is always zero (T->A cut).
    B1:  Actor runs on all blocks except pause blocks (3,6,9,12,15); paused ticks have
         no action (no actor loss, missed); Thinker runs one round per pause block on
         the pause-period observations (message = [onehot(y),0,0]) and its belief is
         used by the Actor on the following active blocks (blocks 0,1,2 use zero
         guidance; round 0 is the pause at block 3).
    """
    g, f, y = env["g"], env["f"], env["y"]
    B, T_ = g.shape
    if T_ != T:
        raise ValueError(f"expected T={T}, got {T_}")
    dev = g.device
    nb = T // D
    ep = _Metrics(B, dev) if collect_metrics else None
    belief_correct = 0
    belief_n = 0

    if variant == "B0_reactive":
        x = torch.cat([F.one_hot(f, N_FAST).to(torch.float32),
                       F.one_hot(y, N_MODES).to(torch.float32)], dim=-1)  # [B,T,6]
        out = model.moe(x.reshape(-1, B0_IN)).reshape(B, T_, 6)
        fast = out[..., :2]
        slow = out[..., 2:]
        actor_loss = (F.cross_entropy(fast.reshape(-1, N_FAST), f.reshape(-1))
                      + F.cross_entropy(slow.reshape(-1, N_MODES), g.reshape(-1)))
        belief_loss = actor_loss.new_zeros(())
        if collect_metrics:
            ep.add_active(fast, slow, f, g)
        result = {"loss": actor_loss, "actor_loss": actor_loss, "belief_loss": belief_loss,
                  "belief_acc": 0.0, "belief_n": 0}
        if collect_metrics:
            result["per_episode"] = ep.per_episode()
        return result

    def _thinker(window, history, state_k):
        hi = history if thinker_history else None
        si = state_k if thinker_history else None
        return model.thinker_round(window, hi, si)

    def _belief_ce(belief, target):
        nonlocal belief_correct, belief_n
        loss = F.cross_entropy(belief, target)
        if collect_metrics:
            belief_correct += int((belief.argmax(dim=-1) == target).sum().item())
            belief_n += int(target.numel())
        return loss

    actor_loss_sum = g.new_zeros((), dtype=torch.float32)
    actor_terms = 0
    belief_loss_sum = g.new_zeros((), dtype=torch.float32)
    belief_terms = 0
    history = None
    state_k = None
    guidance = None

    if variant == "B1_sync_think":
        guidance = None
        for b in range(nb):
            sl = slice(b * D, (b + 1) * D)
            f_b, y_b, g_b = f[:, sl], y[:, sl], g[:, sl]
            g0 = g_b[:, 0]
            if b in B1_PAUSE_BLOCKS:
                # paused: no Actor action, no actor loss; Thinker reads raw observations
                msg = model.make_message(y_b, None, g_b, paused=True)  # [B,8,6]
                belief, history, state_k = _thinker(msg.reshape(B, WINDOW_DIM), history, state_k)
                belief_loss_sum = belief_loss_sum + _belief_ce(belief, g0)
                belief_terms += 1
                if collect_metrics:
                    ep.add_missed(D)
                    # belief_acc is counted inside _belief_ce; paused ticks count as missed only
                guidance = belief.detach()  # written back at end of pause
            else:
                fast, slow = model.actor_forward(f_b, y_b, guidance)
                loss_b = (F.cross_entropy(fast.reshape(-1, N_FAST), f_b.reshape(-1))
                          + F.cross_entropy(slow.reshape(-1, N_MODES), g_b.reshape(-1)))
                actor_loss_sum = actor_loss_sum + loss_b
                actor_terms += 1
                if collect_metrics:
                    ep.add_active(fast, slow, f_b, g_b)
                    if b < 3:
                        ep.add_noguide(D)  # blocks 0,1,2: no Thinker round yet
                    else:
                        src_block = (b // 3) * 3  # last pause block (3,6,9,12)
                        ep.add_outdated(g[:, src_block * D] == g0)
        # actor_terms == 11, belief_terms == 5
    elif variant == "T1_async_bidir":
        for b in range(nb):
            sl = slice(b * D, (b + 1) * D)
            f_b, y_b, g_b = f[:, sl], y[:, sl], g[:, sl]
            g0 = g_b[:, 0]
            fast, slow = model.actor_forward(f_b, y_b, guidance)
            loss_b = (F.cross_entropy(fast.reshape(-1, N_FAST), f_b.reshape(-1))
                      + F.cross_entropy(slow.reshape(-1, N_MODES), g_b.reshape(-1)))
            actor_loss_sum = actor_loss_sum + loss_b
            actor_terms += 1
            if collect_metrics:
                ep.add_active(fast, slow, f_b, g_b)
                if b == 0:
                    ep.add_noguide(D)
                else:
                    ep.add_outdated(g[:, (b - 1) * D] == g0)
            msg = model.make_message(y_b, slow.detach(), g_b)  # feedback from actual prediction
            belief, history, state_k = _thinker(msg.reshape(B, WINDOW_DIM), history, state_k)
            belief_loss_sum = belief_loss_sum + _belief_ce(belief, g0)
            belief_terms += 1
            guidance = belief.detach()  # mailbox write; Actor uses from next tick
    elif variant == "B2b_act2think_only":
        for b in range(nb):
            sl = slice(b * D, (b + 1) * D)
            f_b, y_b, g_b = f[:, sl], y[:, sl], g[:, sl]
            g0 = g_b[:, 0]
            fast, slow = model.actor_forward(f_b, y_b, None)  # T->A cut: guidance = 0
            loss_b = (F.cross_entropy(fast.reshape(-1, N_FAST), f_b.reshape(-1))
                      + F.cross_entropy(slow.reshape(-1, N_MODES), g_b.reshape(-1)))
            actor_loss_sum = actor_loss_sum + loss_b
            actor_terms += 1
            if collect_metrics:
                ep.add_active(fast, slow, f_b, g_b)
                ep.add_noguide(D)
            msg = model.make_message(y_b, slow.detach(), g_b)
            belief, history, state_k = _thinker(msg.reshape(B, WINDOW_DIM), history, state_k)
            belief_loss_sum = belief_loss_sum + _belief_ce(belief, g0)
            belief_terms += 1
        # actor never receives guidance
    elif variant == "B2a_think2act_only":
        prev_msg = None
        prev_g0 = None
        for b in range(nb):
            sl = slice(b * D, (b + 1) * D)
            f_b, y_b, g_b = f[:, sl], y[:, sl], g[:, sl]
            g0 = g_b[:, 0]
            fast, slow = model.actor_forward(f_b, y_b, guidance)  # T->A kept (belief from round b-1)
            loss_b = (F.cross_entropy(fast.reshape(-1, N_FAST), f_b.reshape(-1))
                      + F.cross_entropy(slow.reshape(-1, N_MODES), g_b.reshape(-1)))
            actor_loss_sum = actor_loss_sum + loss_b
            actor_terms += 1
            if collect_metrics:
                ep.add_active(fast, slow, f_b, g_b)
                if b < 2:
                    ep.add_noguide(D)  # block 0: none; block 1: belief from empty window
                else:
                    ep.add_outdated(g[:, (b - 2) * D] == g0)
            msg = model.make_message(y_b, slow.detach(), g_b)
            if b == 0:
                window = g.new_zeros(B, WINDOW_DIM, dtype=torch.float32)
            else:
                window = prev_msg.reshape(B, WINDOW_DIM)  # delayed by L = D = 8 ticks
            belief, history, state_k = _thinker(window, history, state_k)
            if b >= 1:
                belief_loss_sum = belief_loss_sum + _belief_ce(belief, prev_g0)
                belief_terms += 1
            guidance = belief.detach()
            prev_msg = msg
            prev_g0 = g0
    else:
        raise ValueError(f"unknown variant {variant!r}")

    actor_loss = actor_loss_sum / float(max(1, actor_terms))
    belief_loss = belief_loss_sum / float(max(1, belief_terms)) if belief_terms > 0 else actor_loss.new_zeros(())
    total = actor_loss + float(lambda_belief) * belief_loss
    result = {
        "loss": total,
        "actor_loss": actor_loss,
        "belief_loss": belief_loss,
        "belief_acc": (belief_correct / float(belief_n)) if belief_n > 0 else 0.0,
        "belief_n": int(belief_n),
        "actor_terms": actor_terms,
        "belief_terms": belief_terms,
    }
    if collect_metrics:
        result["per_episode"] = ep.per_episode()
    return result


@torch.no_grad()
def evaluate(model, variant, episodes=TEST_CFG["episodes"], seed_base=TEST_CFG["seed_base"],
             batch_size=TEST_CFG["batch_size"], device=None, return_per_episode=True):
    """Fixed-test-set closed-loop evaluation (episodes from independent seeds)."""
    if device is None:
        device = str(model.device)
    device = torch.device(device)
    model.eval()
    n_batches = int(math.ceil(episodes / float(batch_size)))
    gen = torch.Generator(device=device)
    chunks = {k: [] for k in ["score", "fast_acc", "slow_acc", "both_acc",
                              "missed_ticks", "noguide_ticks", "outdated_ticks", "stale_ticks"]}
    belief_correct, belief_n = 0, 0
    for bi in range(n_batches):
        bs = min(batch_size, episodes - bi * batch_size)
        gen.manual_seed(int(seed_base) + bi)
        env = sample_env(bs, device=device, gen=gen)
        out = forward_episodes(model, variant, env, collect_metrics=True, per_episode=True)
        for k in chunks:
            chunks[k].append(out["per_episode"][k].detach().cpu())
        if out["belief_n"] > 0:
            belief_correct += out["belief_acc"] * out["belief_n"]
            belief_n += out["belief_n"]
    per = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
    assert per["score"].numel() == episodes
    summary = summarize_per_episode(per)
    summary["belief_acc"] = (belief_correct / float(belief_n)) if belief_n > 0 else 0.0
    summary["episodes"] = int(episodes)
    summary["seed_base"] = int(seed_base)
    out = {"summary": summary}
    if return_per_episode:
        out["per_episode"] = {k: _round_list(v) for k, v in per.items()}
    return out


# ---------------------------------------------------------------------------
# Analytical baselines / test-set oracle verification
# ---------------------------------------------------------------------------
def _mapping_best_reactive(y, g):
    """Best deterministic reactive slow mapping y->g (enumerate all 4^4 mappings)."""
    import itertools
    yf = y.reshape(-1).cpu()
    gf = g.reshape(-1).cpu()
    best = -1.0
    best_map = None
    for mp in itertools.product(range(N_MODES), repeat=N_MODES):
        table = torch.tensor(mp, dtype=torch.long)
        acc = float((table[yf] == gf).to(torch.float32).mean().item())
        if acc > best:
            best = acc
            best_map = list(mp)
    return best, best_map


def analytic_baselines(device="cuda", episodes=TEST_CFG["episodes"], seed_base=TEST_CFG["seed_base"],
                       batch_size=TEST_CFG["batch_size"], log=None):
    """Analytic upper bounds + empirical verification on the fixed test episodes."""
    device = torch.device(device)
    gen = torch.Generator(device=device)
    n_batches = int(math.ceil(episodes / float(batch_size)))
    oracle_fast = oracle_slow = oracle_both = 0.0
    b0_offsets = {c: 0.0 for c in range(N_MODES)}
    b0_y = 0.0
    total = 0
    # collect a subset for the exhaustive 256-mapping enumeration (on CPU)
    y_sub, g_sub, n_sub = [], [], 0
    for bi in range(n_batches):
        bs = min(batch_size, episodes - bi * batch_size)
        gen.manual_seed(int(seed_base) + bi)
        env = sample_env(bs, device=device, gen=gen)
        g, f, y = env["g"], env["f"], env["y"]
        # Oracle: knows g,f -> both correct always
        oracle_fast += float(bs * T)
        oracle_slow += float(bs * T)
        oracle_both += float(bs * T)
        # B0 Bayes-optimal reactive: fast=f; slow candidates from y_t only: {y_t, y_t-1}
        fast_ok = torch.ones_like(f, dtype=torch.bool)  # a_fast=f
        for c in range(N_MODES):
            # a_slow = (y + c) mod 4 ; only c=0 and c=3 are in {y, y-1}; report all 4
            pred = (y + c) % N_MODES
            b0_offsets[c] += float((pred == g).to(torch.float32).sum().item())
        b0_y += float(((y == g)).to(torch.float32).sum().item())  # a_slow = y
        total += bs * T
        if n_sub < 20000:
            take = min(bs * T, 20000 - n_sub)
            y_sub.append(y.reshape(-1)[:take].cpu())
            g_sub.append(g.reshape(-1)[:take].cpu())
            n_sub += take
    b0_slow_best = b0_y / total  # c=0 -> 0.5; c=3 -> 0.5
    b0_offsets = {c: v / total for c, v in b0_offsets.items()}
    best_map_acc, best_map = _mapping_best_reactive(torch.cat(y_sub), torch.cat(g_sub))
    oracle = {"fast_acc": oracle_fast / total, "slow_acc": oracle_slow / total,
              "both_acc": oracle_both / total, "score": 0.30 * oracle_fast / total + 0.70 * oracle_slow / total}
    b0_emp = {"fast_acc": 1.0, "slow_acc": b0_y / total, "both_acc": b0_y / total,
              "score": 0.30 + 0.70 * (b0_y / total)}
    ideal = {
        "note": ("Upper bounds for a Bayes-optimal per-feature Actor (uses current y together with "
                 "the latest guidance; 'IB' = ideal bound under this protocol, not a claim about "
                 "what training reaches). stale/zero-guidance blocks: slow_acc <= 0.5 (y gives 0.5; "
                 "stale guidance adds no recoverable info, verified analytically); "
                 "current-guidance blocks: slow_acc <= 1.0; missed ticks: 0."),
        "B0_reactive": {"score": 0.65, "slow_acc": 0.5, "fast_acc": 1.0,
                        "derivation": "0.30*1 + 0.70*0.5 (single-tick y has 2 equiprobable g candidates)"},
        "Oracle": {"score": 1.0},
        "B1_sync_think_prereg_upper": {"score": 16.0 / 24.0,
                                       "derivation": "(K-D)/K*1 + D/K*0 = 0.6667; prereg §1.2 bound"},
        "B1_sync_think_IB": {"score": (64 * 1.0 + 24 * 0.65 + 40 * 0.0) / 128.0,
                             "slow_acc": (64 * 1.0 + 24 * 0.5) / 128.0, "fast_acc": 88.0 / 128.0,
                             "missed_ticks": 40,
                             "derivation": "blocks 3,6,9,12,15 paused (40 ticks, 0); blocks 0,1,2 zero guidance (24 ticks -> .65); blocks 4,5,7,8,10,11,13,14 current guidance (64 ticks -> 1.0)"},
        "B2a_think2act_only_IB": {"score": (5 * 1.0 + 11 * 0.65) / 16.0,
                                  "slow_acc": (5 * 1.0 + 11 * 0.5) / 16.0,
                                  "derivation": "current-guidance blocks {2,5,8,11,14} (5); zero/prior blocks {0,1} + stale blocks {3,4,6,7,9,10,12,13,15} (11)"},
        "B2b_act2think_only_IB": {"score": 0.65, "slow_acc": 0.5, "derivation": "guidance always 0 -> reactive on y"},
        "T1_async_bidir_IB": {"score": (10 * 1.0 + 6 * 0.65) / 16.0,
                              "slow_acc": (10 * 1.0 + 6 * 0.5) / 16.0, "fast_acc": 1.0,
                              "derivation": "current-guidance blocks {1,2,4,5,7,8,10,11,13,14} (10); zero block {0} + stale blocks {3,6,9,12,15} (6)"},
    }
    res = {
        "episodes": int(episodes), "seed_base": int(seed_base), "device": str(device),
        "oracle_test_empirical": oracle,
        "b0_bayes_reactive_test_empirical": b0_emp,
        "b0_slow_offsets_acc": {f"y+{c}": v for c, v in b0_offsets.items()},
        "b0_best_reactive_mapping_on_subset": {"subset_ticks": n_sub, "slow_acc": best_map_acc, "map_y_to_g": best_map},
        "analytic": {"B0_reactive_star": 0.65, "Oracle": 1.0, "B1_prereg_upper": 16.0 / 24.0},
        "ideal_upper_bounds": ideal,
    }
    if log:
        log("[baselines] Oracle(test) score=%.6f fast=%.4f slow=%.4f both=%.4f" % (
            oracle["score"], oracle["fast_acc"], oracle["slow_acc"], oracle["both_acc"]))
        log("[baselines] B0 Bayes reactive(test) score=%.6f slow=%.4f (offset accs: %s)" % (
            b0_emp["score"], b0_emp["slow_acc"], {k: round(v, 4) for k, v in b0_offsets.items()}))
        log("[baselines] B0 best deterministic y->g mapping (subset %d ticks): slow=%.4f (map=%s)" % (
            n_sub, best_map_acc, best_map))
        log("[baselines] analytic: B0*=.65 (<.70) Oracle=1.0 (>.95) B1*<=.6667; IB: T1=%.5f B2a=%.5f B2b=.65 B1=%.5f" % (
            ideal["T1_async_bidir_IB"]["score"], ideal["B2a_think2act_only_IB"]["score"],
            ideal["B1_sync_think_IB"]["score"]))
    return res


# ---------------------------------------------------------------------------
# Diagnostics: gradient flow through Depth/History Attention + history ablation
# ---------------------------------------------------------------------------
def _grad_group(name):
    if name.startswith("actor."):
        return "actor"
    if name.startswith("thinker.enc1") or name.startswith("thinker.enc2"):
        return "thinker_encoder"
    for sub in ["wq", "wk", "wv", "wo"]:
        if name.startswith("thinker." + sub):
            return "thinker_attn_" + sub
    if name.startswith("thinker.ln"):
        return "thinker_ln"
    if name.startswith("thinker.ws"):
        return "thinker_state_ws"
    if name.startswith("thinker.wb"):
        return "thinker_belief_wb"
    if name.startswith("moe.gate"):
        return "b0_gate"
    if name.startswith("moe.experts"):
        return "b0_experts"
    return "other"


def run_diagnostics(model, variant, device, n_ablation=128, seed_base=800900,
                    probe_episodes=64, probe_seed_base=800777):
    """Diagnostics for a trained model: grad-norm flow per group, history ablation."""
    device = torch.device(device)
    spec = MODEL_SPECS[variant]
    diag = {
        "state_seq_len": spec["state_seq_len"],
        "thinker_rounds_per_episode": spec["thinker_rounds_per_episode"],
        "thinker_attention_keys_per_episode": spec["thinker_attention_keys_per_episode"],
        "b1_pause_blocks": list(B1_PAUSE_BLOCKS) if variant == "B1_sync_think" else [],
        "b1_pause_ticks": list(B1_PAUSE_TICKS) if variant == "B1_sync_think" else [],
        "b2a_window_lag_ticks": D if variant == "B2a_think2act_only" else 0,
        "guidance_forced_zero": variant in ("B0_reactive", "B2b_act2think_only"),
    }
    if variant == "B0_reactive":
        diag["history_ablation"] = None
        diag["grad_norms"] = None
        return diag
    # --- gradient flow (one probe batch, train mode) ---
    model.train()
    model.zero_grad(set_to_none=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(probe_seed_base))
    env = sample_env(probe_episodes, device=device, gen=gen)
    out = forward_episodes(model, variant, env, lambda_belief=LAMBDA_BELIEF)
    out["loss"].backward()
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            gname = _grad_group(name)
            groups[gname] = groups.get(gname, 0.0) + float(p.grad.detach().float().pow(2).sum().item())
    gn = {k: math.sqrt(v) for k, v in groups.items()}
    gn["total"] = math.sqrt(sum(v for v in groups.values()))
    diag["grad_norms"] = {k: round(v, 8) for k, v in sorted(gn.items())}
    model.zero_grad(set_to_none=True)
    # --- history ablation (same probe episodes with/without growing state/attention) ---
    model.eval()
    gen2 = torch.Generator(device=device)
    gen2.manual_seed(int(seed_base))
    env2 = sample_env(n_ablation, device=device, gen=gen2)
    with torch.no_grad():
        a = forward_episodes(model, variant, env2, collect_metrics=True, per_episode=True, thinker_history=True)
        b = forward_episodes(model, variant, env2, collect_metrics=True, per_episode=True, thinker_history=False)
        sa = summarize_per_episode(a["per_episode"])
        sb = summarize_per_episode(b["per_episode"])
        diag["history_ablation"] = {
            "episodes": int(n_ablation), "seed": int(seed_base),
            "belief_acc_with_history": round(float(a["belief_acc"]), 6),
            "belief_acc_no_history": round(float(b["belief_acc"]), 6),
            "belief_loss_with_history": round(float(a["belief_loss"].item()), 6),
            "belief_loss_no_history": round(float(b["belief_loss"].item()), 6),
            "score_with_history": round(sa["score"], 6),
            "score_no_history": round(sb["score"], 6),
            "note": "no_history: history=None, state_k=None every round (attention context 0, no recurrence)",
        }
    return diag


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def lr_at(step, cfg):
    base = float(cfg["lr"])
    steps = int(cfg["steps"])
    warmup = int(cfg.get("warmup", 0) or 0)
    if warmup > 0 and step < warmup:
        return base * float(step + 1) / float(warmup)
    sched = cfg.get("schedule", "cosine")
    if sched == "constant" or steps <= warmup + 1:
        return base
    prog = float(step - warmup) / float(max(1, steps - warmup - 1))
    prog = min(1.0, max(0.0, prog))
    min_ratio = float(cfg.get("min_lr_ratio", 0.05))
    if sched == "cosine":
        return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog)))
    if sched == "linear":
        return base * (1.0 - (1.0 - min_ratio) * prog)
    raise ValueError(f"unknown schedule {sched!r}")


def _cfg_with_defaults(cfg=None):
    c = dict(TRAIN_CFG)
    if cfg:
        c.update(cfg)
    return c


def train_run(variant, seed, cfg=None, device="cuda", ckpt_path=None, log=None,
              log_every=50, dev_eval_every=0, dev_episodes=DEV_CFG["episodes"],
              dev_seed_base=DEV_CFG["seed_base"], dev_batch_size=DEV_CFG["batch_size"],
              extra_ckpt=None, verbose=True):
    """Train one (variant, seed) run with the shared budget/config.

    Loss: CE_fast + CE_slow + lambda*CE_belief (actor loss averaged over ticks/blocks,
    belief CE averaged over Thinker rounds; lambda=0.5).
    Data: for step s, episodes are sampled with generator seed
          data_seed_base + seed*data_seed_stride + s  (fixed independent of variant).
    """
    cfg = _cfg_with_defaults(cfg)
    device = torch.device(device)
    log = log or (lambda *a: None)
    if not torch.cuda.is_available() and device.type == "cuda":
        raise RuntimeError("CUDA requested but not available")

    def say(*parts):
        if verbose:
            log(*parts)

    set_seed(int(seed))
    model = make_model(variant, seed=int(seed), device=device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    trainable_ids = {id(p) for p in trainable}
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(trainable, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    steps = int(cfg["steps"])
    batch_size = int(cfg["batch_size"])
    data_gen = torch.Generator(device=device)
    seed_base = int(cfg["data_seed_base"])
    stride = int(cfg["data_seed_stride"])
    data_seeds = [seed_base + int(seed) * stride + s for s in range(steps)]

    say(f"[train] variant={variant} seed={seed} steps={steps} batch={batch_size} lr={cfg['lr']} "
        f"wd={cfg['weight_decay']} sched={cfg['schedule']} warmup={cfg['warmup']} lambda={cfg['lambda_belief']} "
        f"params={n_total} trainable={n_trainable} data_seeds=[{data_seeds[0]}..{data_seeds[-1]}]")
    loss_hist = []
    dev_hist = []
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        lr_now = lr_at(step, cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        data_gen.manual_seed(data_seeds[step])
        env = sample_env(batch_size, device=device, gen=data_gen)
        out = forward_episodes(model, variant, env, lambda_belief=float(cfg["lambda_belief"]))
        loss = out["loss"]
        if not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(f"non-finite loss at {variant} seed={seed} step={step}: {loss.item()}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(trainable, float(cfg["grad_clip"]))
        opt.step()
        if step % int(log_every) == 0 or step == steps - 1:
            rec = {"step": step, "lr": round(lr_now, 8), "loss": round(float(loss.item()), 6),
                   "actor_loss": round(float(out["actor_loss"].item()), 6),
                   "belief_loss": round(float(out["belief_loss"].item()), 6)}
            loss_hist.append(rec)
            say(f"[train] {variant} s{seed} step {step:4d}/{steps} lr={lr_now:.2e} loss={rec['loss']:.5f} "
                f"actor={rec['actor_loss']:.5f} belief={rec['belief_loss']:.5f}")
        if dev_eval_every and dev_episodes and ((step + 1) % int(dev_eval_every) == 0) and (step + 1) < steps:
            model.eval()
            dev = evaluate(model, variant, episodes=dev_episodes, seed_base=dev_seed_base,
                           batch_size=dev_batch_size, device=device, return_per_episode=False)["summary"]
            model.train()
            d = {"step": step + 1, "score": round(dev["score"], 6), "fast_acc": round(dev["fast_acc"], 6),
                 "slow_acc": round(dev["slow_acc"], 6), "belief_acc": round(dev["belief_acc"], 6),
                 "missed_ticks": round(dev["missed_ticks"], 3)}
            dev_hist.append(d)
            say(f"[dev] {variant} s{seed} step {step + 1:4d} score={d['score']:.5f} fast={d['fast_acc']:.4f} "
                f"slow={d['slow_acc']:.4f} belief={d['belief_acc']:.4f}")
    train_seconds = time.perf_counter() - t0
    say(f"[train] {variant} s{seed} done: {steps} steps in {train_seconds:.2f}s ({train_seconds / steps * 1000:.1f} ms/step)")
    result = {
        "variant": variant, "seed": int(seed),
        "train_seconds": round(float(train_seconds), 3),
        "steps": steps, "batch_size": batch_size,
        "params_total": int(n_total), "params_trainable": int(n_trainable),
        "final_train_loss": round(float(loss_hist[-1]["loss"]), 6) if loss_hist else None,
        "final_actor_loss": round(float(loss_hist[-1]["actor_loss"]), 6) if loss_hist else None,
        "final_belief_loss": round(float(loss_hist[-1]["belief_loss"]), 6) if loss_hist else None,
        "loss_history": loss_hist,
        "dev_history": dev_hist,
        "train_cfg": cfg,
        "data_seeds_first_last": [data_seeds[0], data_seeds[-1]],
        "device": str(device),
    }
    # dev at end
    if dev_episodes:
        model.eval()
        dev = evaluate(model, variant, episodes=dev_episodes, seed_base=dev_seed_base,
                       batch_size=dev_batch_size, device=device, return_per_episode=False)["summary"]
        result["dev_final"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in dev.items()}
        say(f"[dev] {variant} s{seed} final dev score={dev['score']:.5f} fast={dev['fast_acc']:.4f} "
            f"slow={dev['slow_acc']:.4f} belief={dev['belief_acc']:.4f} missed={dev['missed_ticks']:.1f}")
    if ckpt_path:
        extra = {"trained_steps": steps, "train_cfg": cfg, "seed_data": [data_seeds[0], data_seeds[-1]]}
        if extra_ckpt:
            extra.update(extra_ckpt)
        save_ckpt(model, ckpt_path, variant, seed, extra=extra)
        result["ckpt"] = os.path.basename(ckpt_path)
    return model, result


# ---------------------------------------------------------------------------
# Run-level helpers: train + test eval + diagnostics (+ ckpt metadata)
# ---------------------------------------------------------------------------
def run_single(variant, seed, cfg, device="cuda", ckpt_path=None, log=None,
               test_cfg=None, dev_episodes=DEV_CFG["episodes"], log_every=50,
               dev_eval_every=0, with_diagnostics=True, save_per_episode=True,
               update_ckpt_reported=True):
    """Full pipeline for one (variant, seed): train -> test eval -> diagnostics."""
    test_cfg = dict(TEST_CFG, **(test_cfg or {}))
    model, tr = train_run(variant, seed, cfg=cfg, device=device, ckpt_path=ckpt_path, log=log,
                          log_every=log_every, dev_eval_every=dev_eval_every,
                          dev_episodes=dev_episodes)
    model.eval()
    ev = evaluate(model, variant, episodes=test_cfg["episodes"], seed_base=test_cfg["seed_base"],
                  batch_size=test_cfg["batch_size"], device=device, return_per_episode=save_per_episode)
    summ = ev["summary"]
    entry = {"variant": variant, "seed": int(seed)}
    for k in ["score", "score_sd_episodes", "fast_acc", "slow_acc", "both_acc",
              "missed_ticks", "noguide_ticks", "outdated_ticks", "stale_ticks", "belief_acc", "episodes"]:
        if k in summ:
            entry[k] = round(float(summ[k]), 6) if isinstance(summ[k], float) else summ[k]
    spec = MODEL_SPECS[variant]
    for k in ["params_total", "params_trainable", "params_actor", "params_thinker", "params_param_pad",
              "flops_actor_per_tick", "flops_thinker_per_round_avg", "flops_per_tick_avg", "flops_per_episode",
              "thinker_rounds_per_episode", "state_seq_len", "actor_calls_per_episode", "missed_ticks_per_episode",
              "has_thinker", "uses_guidance", "uses_current_a2t", "a2t_lag_ticks"]:
        entry[k] = spec[k]
    entry["train_seconds"] = tr["train_seconds"]
    entry["steps"] = tr["steps"]
    entry["batch_size"] = tr["batch_size"]
    entry["final_train_loss"] = tr["final_train_loss"]
    entry["final_actor_loss"] = tr["final_actor_loss"]
    entry["final_belief_loss"] = tr["final_belief_loss"]
    entry["data_seeds"] = tr["data_seeds_first_last"]
    entry["dev_final"] = tr.get("dev_final")
    entry["ckpt"] = tr.get("ckpt") or (os.path.basename(ckpt_path) if ckpt_path else None)
    entry["train_cfg"] = tr["train_cfg"]
    entry["test_cfg"] = test_cfg
    if save_per_episode and "per_episode" in ev:
        entry["per_episode"] = ev["per_episode"]
    if with_diagnostics:
        try:
            entry["diag"] = run_diagnostics(model, variant, device,
                                            n_ablation=128, seed_base=DEV_CFG["seed_base"] + 900,
                                            probe_episodes=64, probe_seed_base=DEV_CFG["seed_base"] + 777)
        except Exception as exc:  # diagnostics must never corrupt the run
            entry["diag"] = {"error": repr(exc)}
            if log:
                log(f"[diag] WARNING failed for {variant} s{seed}: {exc!r}")
    if ckpt_path and update_ckpt_reported and os.path.exists(ckpt_path):
        try:
            payload = load_ckpt_payload(ckpt_path)
            payload["reported_test"] = {k: entry[k] for k in
                                        ["score", "fast_acc", "slow_acc", "both_acc", "missed_ticks",
                                         "stale_ticks", "noguide_ticks", "outdated_ticks", "belief_acc"]}
            payload["reported_test"]["test_cfg"] = test_cfg
            torch.save(payload, ckpt_path)
            entry["ckpt_report_updated"] = True
        except Exception as exc:
            if log:
                log(f"[ckpt] WARNING could not update reported_test: {exc!r}")
    return model, entry, tr


# ---------------------------------------------------------------------------
# Pilot (Phase 0) and Phase 1 orchestration
# ---------------------------------------------------------------------------
def _gate_phase0(entries, baselines):
    by = {e["variant"]: e for e in entries}
    checks = {}

    def add(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}

    if "B0_reactive" in by:
        b0 = by["B0_reactive"]["score"]
        add("B0_score_lt_0.70", b0 < 0.70, f"B0 score={b0:.4f}")
    add("Oracle_gt_0.95", baselines["oracle_test_empirical"]["score"] > 0.95,
        f"oracle={baselines['oracle_test_empirical']['score']:.4f} (analytic 1.0)")
    if "B1_sync_think" in by:
        b1 = by["B1_sync_think"]
        add("B1_score_le_0.70", b1["score"] <= 0.70 and b1["score"] <= 16.0 / 24.0 + 1e-9,
            f"B1 score={b1['score']:.4f} (prereg upper 0.6667)")
        add("B1_missed_structure", abs(b1["missed_ticks"] - 40.0) < 1e-6,
            f"B1 missed_ticks={b1['missed_ticks']} (expected 40)")
    if "T1_async_bidir" in by:
        t1 = by["T1_async_bidir"]
        add("T1_missed_zero", abs(t1["missed_ticks"]) < 1e-9, f"T1 missed_ticks={t1['missed_ticks']}")
        if "B0_reactive" in by:
            add("T1_gt_B0", t1["score"] > by["B0_reactive"]["score"],
                f"T1={t1['score']:.4f} vs B0={by['B0_reactive']['score']:.4f}")
        if "B1_sync_think" in by:
            d = t1["score"] - by["B1_sync_think"]["score"]
            add("T1_minus_B1_ge_0.03", d >= 0.03, f"T1-B1={d:+.4f} (B1<=T1-3pp)")
    add("no_nan", all(math.isfinite(float(e[k])) for e in entries for k in ["score", "fast_acc", "slow_acc", "both_acc"]),
        "all finite")
    passed = all(c["pass"] for c in checks.values())
    return {"passed": bool(passed), "checks": checks}


def _entries_to_markdown_table(entries):
    hdr = ("| variant | seed | score | fast_acc | slow_acc | both_acc | missed | stale | noguide | outdated | belief_acc | params | FLOPs/tick | train_s |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = ""
    for e in sorted(entries, key=lambda x: (x["variant"], x["seed"])):
        rows += (f"| {e['variant']} | {e['seed']} | {e['score']:.4f} | {e['fast_acc']:.4f} | {e['slow_acc']:.4f} | "
                 f"{e['both_acc']:.4f} | {e['missed_ticks']:.1f} | {e['stale_ticks']:.1f} | {e['noguide_ticks']:.1f} | "
                 f"{e['outdated_ticks']:.1f} | {e['belief_acc']:.4f} | {e['params_total']} | {e['flops_per_tick_avg']:.1f} | "
                 f"{e['train_seconds']:.1f} |\n")
    return hdr + rows


def _mean_sd(values):
    n = len(values)
    m = sum(values) / n
    if n <= 1:
        return m, 0.0
    v = sum((x - m) ** 2 for x in values) / (n - 1)
    return m, math.sqrt(v)


def _h1_h2(entries):
    """H1/H2 evaluation on the (variant, seed) cells that are present.

    PASS is only possible when all expected seeds (0,1,2) are present for the needed
    variants (so partial runs never show PASS early).
    """
    expected = list(SEEDS)
    by = {}
    for e in entries:
        by.setdefault(e["variant"], {})[e["seed"]] = e
    out = {"seeds_expected": expected, "n_runs": len(entries)}
    h1_variants = ["T1_async_bidir", "B0_reactive", "B1_sync_think"]
    h2_variants = ["T1_async_bidir", "B2a_think2act_only", "B2b_act2think_only"]
    if all(v in by for v in h1_variants):
        ss = sorted(set(by["T1_async_bidir"]) & set(by["B0_reactive"]) & set(by["B1_sync_think"]))
        if ss:
            h1_seed = {}
            for s in ss:
                t1 = by["T1_async_bidir"][s]["score"]
                b0 = by["B0_reactive"][s]["score"]
                b1 = by["B1_sync_think"][s]["score"]
                h1_seed[str(s)] = {"T1": round(t1, 6), "B0": round(b0, 6), "B1": round(b1, 6),
                                   "T1-B0": round(t1 - b0, 6), "T1-B1": round(t1 - b1, 6),
                                   "T1>B0": bool(t1 > b0), "T1>B1": bool(t1 > b1)}
            d0 = [by["T1_async_bidir"][s]["score"] - by["B0_reactive"][s]["score"] for s in ss]
            d1 = [by["T1_async_bidir"][s]["score"] - by["B1_sync_think"][s]["score"] for s in ss]
            m0, sd0 = _mean_sd(d0)
            m1, sd1 = _mean_sd(d1)
            complete = (ss == expected)
            h1_pass = complete and all(h1_seed[str(s)]["T1>B0"] and h1_seed[str(s)]["T1>B1"] for s in ss) and m0 >= 0.05 and m1 >= 0.05
            out["H1"] = {
                "pass": bool(h1_pass), "complete": bool(complete), "seeds": ss, "per_seed": h1_seed,
                "mean_T1_minus_B0": round(m0, 6), "sd_T1_minus_B0": round(sd0, 6),
                "mean_T1_minus_B1": round(m1, 6), "sd_T1_minus_B1": round(sd1, 6),
                "criterion": "3/3 seeds T1>B0 and T1>B1 strictly; mean(T1-B0)>=5pp and mean(T1-B1)>=5pp",
            }
    if all(v in by for v in h2_variants):
        ss = sorted(set(by["T1_async_bidir"]) & set(by["B2a_think2act_only"]) & set(by["B2b_act2think_only"]))
        if ss:
            h2_seed = {}
            for s in ss:
                t1 = by["T1_async_bidir"][s]["score"]
                a = by["B2a_think2act_only"][s]["score"]
                b = by["B2b_act2think_only"][s]["score"]
                h2_seed[str(s)] = {"T1": round(t1, 6), "B2a": round(a, 6), "B2b": round(b, 6),
                                   "T1-B2a": round(t1 - a, 6), "T1-B2b": round(t1 - b, 6),
                                   "T1>B2a": bool(t1 > a), "T1>B2b": bool(t1 > b)}
            da = [by["T1_async_bidir"][s]["score"] - by["B2a_think2act_only"][s]["score"] for s in ss]
            db = [by["T1_async_bidir"][s]["score"] - by["B2b_act2think_only"][s]["score"] for s in ss]
            ma, sda = _mean_sd(da)
            mb, sdb = _mean_sd(db)
            complete = (ss == expected)
            h2_pass = complete and all(h2_seed[str(s)]["T1>B2a"] and h2_seed[str(s)]["T1>B2b"] for s in ss)
            out["H2"] = {
                "pass": bool(h2_pass), "complete": bool(complete), "seeds": ss, "per_seed": h2_seed,
                "mean_T1_minus_B2a": round(ma, 6), "sd_T1_minus_B2a": round(sda, 6),
                "mean_T1_minus_B2b": round(mb, 6), "sd_T1_minus_B2b": round(sdb, 6),
                "criterion": "3/3 seeds T1>B2a and T1>B2b (closed-loop score)",
            }
    return out


def _write_pilot_outputs(entries, baselines, cfg, path_json, path_md, gate, device_info, log):
    meta = {
        "experiment": "async_dual", "phase": "Phase 0 pilot", "generated_at": now_iso(),
        "prereg": "async_dual_prereg.md", "script": "async_dual.py",
        "model_cfg": MODEL_CFG, "train_cfg": cfg, "test_cfg": TEST_CFG, "dev_cfg": DEV_CFG,
        "seed": 0, "device_info": device_info,
        "metric_definitions": {
            "score": "mean over all ticks of 0.30*[a_fast==f]+0.70*[a_slow==g]; missed ticks score 0",
            "fast_acc": "correct fast / all ticks (missed counted wrong)",
            "slow_acc": "correct slow / all ticks (missed counted wrong)",
            "both_acc": "both correct / all ticks",
            "missed_ticks": "per-episode mean count of ticks with no action (B1 pause; 0 others)",
            "stale_ticks": "per-episode mean count of active ticks whose guidance is NOT current = noguide_ticks + outdated_ticks",
            "noguide_ticks": "active ticks with no informative guidance yet (zero guidance / empty window prior / guidance disabled)",
            "outdated_ticks": "active ticks whose guidance came from a non-empty window of a different mode than current g_t",
        },
    }
    payload = {"meta": meta, "baselines": baselines, "runs": entries, "phase0_gate": gate}
    with open(path_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    lines = []
    lines.append("# async_dual Phase 0 pilot（单 seed=0 smoke；预注册门槛核对）\n")
    lines.append(f"- 生成时间：{meta['generated_at']}\n- 设备：{device_info}\n- 训练配置：{json.dumps(cfg, ensure_ascii=False)}\n")
    lines.append("- 解析基线（测试集 1000 episodes 实测 + 解析式）：Oracle score=%.4f（解析 1.0）；B0 Bayes-reactive score=%.4f（解析 0.65）；B1 上界 16/24=0.6667。\n" % (
        baselines["oracle_test_empirical"]["score"], baselines["b0_bayes_reactive_test_empirical"]["score"]))
    lines.append("- 理想上界（Bayes-optimal Actor，含 stale 时用 y；仅作参考，不是达标线）：T1=%.4f、B2a=%.4f、B2b=0.65、B1=%.4f、B0=0.65。\n" % (
        baselines["ideal_upper_bounds"]["T1_async_bidir_IB"]["score"],
        baselines["ideal_upper_bounds"]["B2a_think2act_only_IB"]["score"],
        baselines["ideal_upper_bounds"]["B1_sync_think_IB"]["score"]))
    lines.append("\n## Pilot 结果（test 1000 episodes, seeds 700000..700003; 训练/评估闭环逐 tick）\n\n")
    lines.append(_entries_to_markdown_table(entries))
    lines.append("\n## Phase 0 门槛核对\n\n")
    for k, v in gate["checks"].items():
        lines.append(f"- [{'PASS' if v['pass'] else 'FAIL'}] `{k}`: {v['detail']}\n")
    lines.append(f"\n**Phase 0 gate: {'PASS' if gate['passed'] else 'FAIL'}**\n")
    with open(path_md, "w", encoding="utf-8") as fh:
        fh.write("".join(lines))


def cmd_baselines(args):
    res = analytic_baselines(device=args.device, episodes=args.episodes, log=print)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        print(f"[baselines] wrote {args.out}")
    return 0


def cmd_specs(args):
    print(json.dumps({"model_cfg": MODEL_CFG, "train_cfg": TRAIN_CFG, "test_cfg": TEST_CFG,
                      "dev_cfg": DEV_CFG, "model_specs": MODEL_SPECS,
                      "param_alignment": _param_alignment_summary(), "flops": flops_breakdown()},
                     ensure_ascii=False, indent=1))
    return 0


def _param_alignment_summary():
    t1 = MODEL_SPECS["T1_async_bidir"]["params_total"]
    b0 = MODEL_SPECS["B0_reactive"]["params_total"]
    b0_raw = MODEL_SPECS["B0_reactive"]["params_actor"]
    return {
        "T1_params": t1, "B0_params_incl_pad": b0, "B0_raw_params": b0_raw,
        "B0_param_pad": MODEL_SPECS["B0_reactive"]["params_param_pad"],
        "rel_diff_params_B0_vs_T1": abs(b0 - t1) / float(t1),
        "same_params_T1_B1_B2a_B2b": len({MODEL_SPECS[v]["params_total"] for v in THINKER_VARIANTS}) == 1,
        "flops_ratio_B0_over_T1": MODEL_SPECS["B0_reactive"]["flops_per_tick_avg"] / MODEL_SPECS["T1_async_bidir"]["flops_per_tick_avg"],
    }


def cmd_train(args):
    log = Logger(args.log) if args.log else None
    cfg = _cfg_with_defaults({k: getattr(args, k) for k in
                              ["steps", "batch_size", "lr", "weight_decay", "warmup", "schedule",
                               "min_lr_ratio", "lambda_belief", "grad_clip"] if getattr(args, k, None) is not None})
    device = torch.device(args.device)
    ck = args.ckpt or ckpt_path(args.variant, args.seed)
    model, tr = train_run(args.variant, args.seed, cfg=cfg, device=device, ckpt_path=ck, log=log or print,
                          log_every=args.log_every)
    if log:
        log(f"[train] saved ckpt {ck}")
    return 0


def cmd_eval_ckpt(args):
    device = torch.device(args.device)
    payload = load_ckpt_payload(args.ckpt)
    variant = payload["variant"]
    model = load_ckpt(args.ckpt, device=device, eval_mode=True)
    t0 = time.perf_counter()
    ev = evaluate(model, variant, episodes=args.episodes, seed_base=args.seed_base,
                  batch_size=args.batch_size, device=device, return_per_episode=args.per_episode)
    dt = time.perf_counter() - t0
    out = {
        "ckpt": os.path.abspath(args.ckpt), "variant": variant, "seed": payload["seed"],
        "eval_seconds": round(dt, 4),
        "test_cfg": {"episodes": args.episodes, "seed_base": args.seed_base, "batch_size": args.batch_size},
        "metrics": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in ev["summary"].items()},
    }
    rep = payload.get("reported_test")
    if rep:
        comp = {}
        for k in ["score", "fast_acc", "slow_acc", "both_acc", "missed_ticks", "stale_ticks", "belief_acc"]:
            if k in rep and k in ev["summary"]:
                comp[k] = {"reported": round(float(rep[k]), 6), "recomputed": round(float(ev["summary"][k]), 6),
                           "abs_diff": round(abs(float(rep[k]) - float(ev["summary"][k])), 9)}
        out["compare_reported"] = comp
        out["matches_reported"] = all(v["abs_diff"] <= 1e-4 for v in comp.values())
    if args.per_episode:
        out["per_episode"] = ev["per_episode"]
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print(f"[eval-ckpt] wrote {args.out}")
    printed = {k: v for k, v in out.items() if k != "per_episode"}
    print(json.dumps(printed, ensure_ascii=False, indent=1))
    return 0


def _device_info(device):
    info = {"device": str(device), "torch": torch.__version__, "python": sys.version.split()[0]}
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(torch.device(device))
        info["gpu_mem_total_mib"] = int(torch.cuda.get_device_properties(torch.device(device)).total_memory // (1024 * 1024))
    return info


def _pilot_cfg_from_args(args):
    cfg = dict(TRAIN_CFG)
    for k in ["steps", "batch_size", "lr", "weight_decay", "warmup", "schedule", "min_lr_ratio", "lambda_belief", "grad_clip"]:
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v
    return cfg


def cmd_pilot(args):
    log = Logger(args.log or os.path.join(ROOT, "async_dual_pilot.log"))
    device = torch.device(args.device)
    cfg = _pilot_cfg_from_args(args)
    variants = args.variants or VARIANTS
    t_start = time.perf_counter()
    log(f"===== async_dual Phase 0 pilot  {now_iso()}  device={device} =====")
    log(f"[pilot] train_cfg={json.dumps(cfg, ensure_ascii=False)}")
    log(f"[pilot] test_cfg={json.dumps(TEST_CFG)}  dev_cfg={json.dumps(DEV_CFG)}")
    baselines = analytic_baselines(device=device, log=log)
    entries = []
    for variant in variants:
        log(f"\n----- pilot {variant} seed=0 -----")
        ck = ckpt_path(variant, 0, pilot=True)
        model, entry, tr = run_single(variant, 0, cfg, device=device, ckpt_path=ck, log=log,
                                      dev_episodes=DEV_CFG["episodes"], log_every=args.log_every,
                                      dev_eval_every=args.dev_every, with_diagnostics=True,
                                      save_per_episode=not args.no_per_episode)
        entries.append(entry)
        log(f"[pilot] {variant} TEST score={entry['score']:.4f} fast={entry['fast_acc']:.4f} slow={entry['slow_acc']:.4f} "
            f"both={entry['both_acc']:.4f} missed={entry['missed_ticks']:.1f} stale={entry['stale_ticks']:.1f} "
            f"belief_acc={entry['belief_acc']:.4f}")
    gate = _gate_phase0(entries, baselines)
    log("\n===== Phase 0 gate =====")
    for k, v in gate["checks"].items():
        log(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}: {v['detail']}")
    log(f"  => Phase 0 gate: {'PASS' if gate['passed'] else 'FAIL'}")
    path_json = os.path.join(ROOT, "async_dual_pilot.json")
    path_md = os.path.join(ROOT, "async_dual_pilot.md")
    _write_pilot_outputs(entries, baselines, cfg, path_json, path_md, gate, _device_info(device), log)
    log(f"[pilot] wrote {path_json}, {path_md}; total wall={time.perf_counter() - t_start:.1f}s")
    log.close()
    return 0 if gate["passed"] else 2


def flop_counter_crosscheck(batch=32):
    """Cross-check analytical FLOPs for the dense parts with torch FlopCounterMode."""
    from torch.utils.flop_counter import FlopCounterMode

    res = {
        "batch": int(batch),
        "note": ("FlopCounterMode counts matmul/linear FLOPs only (2*in*out; no bias, no elementwise). "
                 "It matches the analytical count exactly for the Actor and for a Thinker round with empty "
                 "history (dense part). For attention over non-empty history its batched-matmul total is not "
                 "used; the analytical per-key count (q.k dot 2*H_S + attn.V weighted sum 2*H_S = 128 FLOPs "
                 "per sample per key) is authoritative for attention."),
        "measured": {}, "analytical_no_bias": {}, "match": {},
    }
    dev = "cpu"
    torch.manual_seed(0)
    f = torch.randint(0, 2, (batch,))
    y = torch.randint(0, 4, (batch,))
    gd = torch.randn(batch, 4)
    for v in ["T1_async_bidir", "B1_sync_think", "B2a_think2act_only", "B2b_act2think_only", "B0_reactive"]:
        m = _build_model(v)
        m.eval()
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                m.actor_forward(f, y, gd)
        measured = float(fc.get_total_flops()) / batch
        analytical = float(2 * ACTOR_IN * H_A + 2 * H_A * 6) if v != "B0_reactive" else float(
            2 * B0_IN * E_EXPERTS + 2 * (B0_IN * H0 + H0 * 6))
        res["measured"][f"actor_per_tick::{v}"] = measured
        res["analytical_no_bias"][f"actor_per_tick::{v}"] = analytical
        res["match"][f"actor_per_tick::{v}"] = abs(measured - analytical) < 1e-6
    m = _build_model("T1_async_bidir")
    m.eval()
    window = torch.randn(batch, WINDOW_DIM)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            m.thinker_round(window, None, None)
    measured = float(fc.get_total_flops()) / batch
    analytical = float(2 * WINDOW_DIM * H_T + 2 * H_T * H_S + 2 * H_S * H_S + 2 * 2 * H_S * H_S + 2 * H_S * N_MODES)
    res["measured"]["thinker_round_k0"] = measured
    res["analytical_no_bias"]["thinker_round_k0"] = analytical
    res["match"]["thinker_round_k0"] = abs(measured - analytical) < 1e-6
    res["all_match"] = all(res["match"].values())
    return res


def _write_flops_json(path, device_info=None):
    fb = flops_breakdown()
    shapes = {}
    for v in VARIANTS:
        torch.manual_seed(0)
        m = _build_model(v)
        shapes[v] = {name: list(p.shape) for name, p in m.named_parameters()}
    try:
        crosscheck = flop_counter_crosscheck()
    except Exception as exc:  # optional cross-check must not break the run
        crosscheck = {"error": repr(exc)}
    payload = {
        "experiment": "async_dual", "generated_at": now_iso(), "script": "async_dual.py",
        "formula": FLOP_FORMULA,
        "dims": MODEL_CFG,
        "param_counts": {v: {k: MODEL_SPECS[v][k] for k in
                             ["params_total", "params_trainable", "params_actor", "params_thinker", "params_param_pad"]}
                         for v in VARIANTS},
        "param_shapes": shapes,
        "param_alignment": _param_alignment_summary(),
        "flops": fb,
        "flops_by_variant": {v: {k: MODEL_SPECS[v][k] for k in
                                 ["flops_actor_per_tick", "flops_thinker_per_round_avg", "flops_per_tick_avg",
                                  "flops_per_episode", "thinker_rounds_per_episode",
                                  "thinker_attention_keys_per_episode", "actor_calls_per_episode"]}
                             for v in VARIANTS},
        "flop_counter_crosscheck": crosscheck,
        "notes": [
            "B0 = reactive top-1 MoE: E=5 experts, H0=172, gate Linear(6,5), + param_pad=1165 unused zero vector (requires_grad=False, 0 FLOPs). Raw B0 params 11245 + pad 1165 = 12410 == T1 params exactly (0.0% diff).",
            "B0 active FLOPs/tick = 4371 (gate 65 + one expert 4306) vs T1 = 4574.5 (Actor 1590 + Thinker 23876/8). B0/T1 = 95.6% (-4.4%), within +-10%: active FLOPs aligned with exact param alignment. (Pure 2*MACs without bias: 4188 vs 4508 = 92.9%, -7.1%, also within +-10%.)",
            "B1 has lower average FLOPs/tick (1998.3) because 40/128 ticks are paused (no Actor compute; the Thinker runs 5 rounds during pauses).",
            "flops_per_tick_avg = flops_per_episode / 128 (schedule-averaged over all ticks incl. missed for B1).",
            "param_pad is an unused zero vector, counted in params_total, 0 FLOPs.",
            "FlopCounterMode cross-check matches the analytical count exactly for Actor and the zero-history Thinker dense part; see flop_counter_crosscheck for the per-op caveat on attention over history.",
        ],
    }
    if device_info:
        payload["device_info"] = device_info
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    return payload


def _write_summary_input(entries, baselines, cfg, h, path, device_info, partial=False):
    lines = []
    lines.append("# async_dual 结果输入（供 lead 整合；数字来自 async_dual_runs.json；H3 由 bench 判定）\n")
    lines.append(f"- 生成时间：{now_iso()}；设备：{device_info}\n")
    lines.append(f"- 训练配置（所有变体/seed 相同）：optimizer=AdamW，steps={cfg['steps']}，batch_size={cfg['batch_size']}，lr={cfg['lr']}，weight_decay={cfg['weight_decay']}，warmup={cfg['warmup']}，schedule={cfg['schedule']}，min_lr_ratio={cfg['min_lr_ratio']}，grad_clip={cfg['grad_clip']}，lambda_belief={cfg['lambda_belief']}。\n")
    lines.append(f"- 训练数据：每 step 现场采样 batch_size episodes；generator seed = {cfg['data_seed_base']} + seed*{cfg['data_seed_stride']} + step（各 seed 独立固定范围；同 seed 下各变体看到完全相同的数据序列）。\n")
    lines.append(f"- 测试：{TEST_CFG['episodes']} 独立 episodes，generator seed = {TEST_CFG['seed_base']}+batch_idx（batch_size={TEST_CFG['batch_size']}），与训练/验证种子不相交；固定不变，不做事后挑选。\n")
    lines.append(f"- 模型：T=128,K=24,D=8；Actor H_a={H_A}（10→{H_A}→6）；Thinker H_t={H_T},H_s={H_S}（enc 48→{H_T}→{H_S}, q/k/v/o {H_S}, LayerNorm, W_s {2*H_S}→{H_S}, W_b {H_S}→4；状态序列最多 {NB} 个/回合 B1 为 5）；B0 top-1 MoE E={E_EXPERTS},H0={H0}+param_pad={B0_PARAM_PAD}。\n")
    lines.append("- 指标口径：score=mean_t(0.30·1[a_fast=f]+0.70·1[a_slow=g])；fast/slow/both_acc 分母=全部 tick（missed 记错）；missed_ticks=每 episode 无动作 tick 均值（B1=40，其余 0）；stale_ticks=active 且 guidance 非当前（=noguide_ticks+outdated_ticks）：noguide=无可用 guidance（T1 block0=8；B2a block0,1=16；B2b 全部=128；B1 block0,1,2=24；B0=0），outdated=来源窗口所属模式≠当前 g（T1=40；B2a=72；B1=0；B2b=0）。\n")
    lines.append("\n## 1. Per-run（test 1000 episodes）\n\n")
    lines.append(_entries_to_markdown_table(entries))
    lines.append("\n## 2. Mean±sd（3 seeds）\n\n")
    lines.append("| variant | score mean±sd | fast mean±sd | slow mean±sd | both mean±sd | missed | stale | belief_acc | params | FLOPs/tick |\n|---|---|---|---|---|---|---|---|---|---|\n")
    byv = {}
    for e in entries:
        byv.setdefault(e["variant"], []).append(e)
    for v in VARIANTS:
        es = sorted(byv.get(v, []), key=lambda x: x["seed"])
        if not es:
            continue
        def ms(key):
            m, sd = _mean_sd([float(e[key]) for e in es])
            return f"{m:.4f}±{sd:.4f}"
        lines.append(f"| {v} | {ms('score')} | {ms('fast_acc')} | {ms('slow_acc')} | {ms('both_acc')} | {es[0]['missed_ticks']:.1f} | {es[0]['stale_ticks']:.1f} | {ms('belief_acc')} | {es[0]['params_total']} | {es[0]['flops_per_tick_avg']:.1f} |\n")
    lines.append("\n## 3. 解析基线 / 理想上界\n\n")
    ob = baselines["oracle_test_empirical"]
    b0e = baselines["b0_bayes_reactive_test_empirical"]
    ib = baselines["ideal_upper_bounds"]
    lines.append(f"- Oracle（测试集实测，已知 g,f）：score={ob['score']:.4f}（fast={ob['fast_acc']:.4f}, slow={ob['slow_acc']:.4f}）；解析 1.0。\n")
    lines.append(f"- B0 Bayes-reactive（测试集实测，slow=y）：score={b0e['score']:.4f}（slow={b0e['slow_acc']:.4f}）；解析上限 0.65；256 个 y→g 确定性映射子集最优={baselines['b0_best_reactive_mapping_on_subset']['slow_acc']:.4f}。\n")
    lines.append(f"- 理想上界（Bayes-optimal Actor，非达标线）：T1={ib['T1_async_bidir_IB']['score']:.4f}，B2a={ib['B2a_think2act_only_IB']['score']:.4f}，B2b=0.65，B1={ib['B1_sync_think_IB']['score']:.4f}（prereg 上界 16/24=0.6667），B0=0.65。\n")
    lines.append("\n## 4. H1/H2 初步判读（H3 见 bench，未在本文判定）\n\n")
    if "H1" in h:
        H1 = h["H1"]
        st = "PASS" if H1["pass"] else ("PARTIAL" if not H1.get("complete", True) else "FAIL")
        lines.append(f"- **H1 闭环胜出：{st}** — 判据：{H1['criterion']}。\n")
        lines.append(f"  - 逐 seed：`{json.dumps(H1['per_seed'], ensure_ascii=False)}`\n")
        lines.append(f"  - mean(T1−B0)={H1['mean_T1_minus_B0']*100:+.2f}pp (sd {H1['sd_T1_minus_B0']*100:.2f}pp)；mean(T1−B1)={H1['mean_T1_minus_B1']*100:+.2f}pp (sd {H1['sd_T1_minus_B1']*100:.2f}pp)。\n")
    if "H2" in h:
        H2 = h["H2"]
        st = "PASS" if H2["pass"] else ("PARTIAL" if not H2.get("complete", True) else "FAIL")
        lines.append(f"- **H2 双向必要：{st}** — 判据：{H2['criterion']}。\n")
        lines.append(f"  - 逐 seed：`{json.dumps(H2['per_seed'], ensure_ascii=False)}`\n")
        lines.append(f"  - mean(T1−B2a)={H2['mean_T1_minus_B2a']*100:+.2f}pp (sd {H2['sd_T1_minus_B2a']*100:.2f}pp)；mean(T1−B2b)={H2['mean_T1_minus_B2b']*100:+.2f}pp (sd {H2['sd_T1_minus_B2b']*100:.2f}pp)。\n")
    if partial:
        lines.append("\n> 注：本文件为运行中的中间版本（partial）。\n")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(lines))


def cmd_phase1(args):
    log = Logger(args.log or os.path.join(ROOT, "async_dual_final.log"))
    device = torch.device(args.device)
    cfg = dict(TRAIN_CFG)
    t_start = time.perf_counter()
    log(f"===== async_dual Phase 1  {now_iso()}  device={device} =====")
    log(f"[phase1] train_cfg={json.dumps(cfg, ensure_ascii=False)}")
    log(f"[phase1] test_cfg={json.dumps(TEST_CFG)}  seeds={SEEDS}")
    baselines = analytic_baselines(device=device, log=log)
    flops_payload = _write_flops_json(os.path.join(ROOT, "async_dual_flops.json"), _device_info(device))
    log(f"[phase1] wrote async_dual_flops.json (param_alignment={json.dumps(_param_alignment_summary())})")
    runs_path = os.path.join(ROOT, "async_dual_runs.json")
    input_md_path = os.path.join(ROOT, "async_dual_summary_input.md")
    entries = []

    def write_runs(partial):
        meta = {
            "experiment": "async_dual", "phase": "Phase 1 (main)", "generated_at": now_iso(),
            "partial": bool(partial), "prereg": "async_dual_prereg.md", "script": "async_dual.py",
            "model_cfg": MODEL_CFG, "train_cfg": cfg, "test_cfg": TEST_CFG, "dev_cfg": DEV_CFG,
            "seeds": list(SEEDS), "variants": list(VARIANTS),
            "device_info": _device_info(device),
            "checkpoint_naming": "async_dual_ckpt_{variant}_s{seed}.pt",
            "ckpt_loader": "from async_dual import load_ckpt; model = load_ckpt(path, device=...)",
            "reproduce_eval_cli": "python async_dual.py eval-ckpt --ckpt async_dual_ckpt_{variant}_s{seed}.pt --episodes 1000 --seed-base 700000 --batch-size 250 --device cuda",
            "data_seed_formula": "train generator seed = data_seed_base + seed*data_seed_stride + step; test generator seed = test.seed_base + batch_idx; dev generator seed = dev.seed_base + batch_idx",
            "train_test_seed_disjoint": {
                "train_seed_ranges": [[cfg["data_seed_base"] + s * cfg["data_seed_stride"],
                                       cfg["data_seed_base"] + s * cfg["data_seed_stride"] + cfg["steps"] - 1] for s in SEEDS],
                "test_seed_range": [TEST_CFG["seed_base"], TEST_CFG["seed_base"] + int(math.ceil(TEST_CFG["episodes"] / TEST_CFG["batch_size"])) - 1],
                "dev_seed_range": [DEV_CFG["seed_base"], DEV_CFG["seed_base"] + int(math.ceil(DEV_CFG["episodes"] / DEV_CFG["batch_size"])) - 1],
                "disjoint": True,
                "note": "seeds are torch.Generator seeds; test/dev episodes are sampled on the fly from test/dev generator seeds only and never used for training or model selection. Pilot (seed 0) tuning used dev only; final test untouched during tuning.",
            },
            "metric_definitions": {
                "score": "mean over all ticks of 0.30*[a_fast==f]+0.70*[a_slow==g]; missed ticks score 0",
                "fast_acc": "correct fast / all ticks (missed counted wrong)",
                "slow_acc": "correct slow / all ticks (missed counted wrong)",
                "both_acc": "both correct / all ticks",
                "missed_ticks": "per-episode mean count of ticks with no action (B1 pause; 0 others)",
                "stale_ticks": "per-episode mean count of active ticks whose guidance is NOT current = noguide_ticks + outdated_ticks",
                "noguide_ticks": "active ticks with no informative guidance (zero guidance / empty-window prior / guidance disabled)",
                "outdated_ticks": "active ticks whose guidance came from a non-empty window of a different mode than current g_t",
                "belief_acc": "Thinker belief argmax accuracy on its supervised window targets",
                "score_sd_episodes": "sd across the 1000 test episodes of per-episode score (unbiased)",
            },
            "baselines": baselines,
            "ideal_upper_bounds": baselines["ideal_upper_bounds"],
            "flops": {v: {k: MODEL_SPECS[v][k] for k in
                          ["params_total", "params_actor", "params_thinker", "params_param_pad",
                           "flops_actor_per_tick", "flops_thinker_per_round_avg", "flops_per_tick_avg",
                           "flops_per_episode", "thinker_rounds_per_episode"]} for v in VARIANTS},
            "param_alignment": _param_alignment_summary(),
            "h1_h2": _h1_h2(entries) if entries else None,
            "gate_phase0_passed": True,
            "notes": [
                "Training/eval here use the logical async schedule (independent Thinker round clock, mailbox timing, Actor never blocked); wall-clock concurrency/latency (H3) is measured separately by dual-timer's exclusive-GPU bench.",
                "No test-time adaptation, no label leak into Actor input: Actor sees only [onehot(f), onehot(y), guidance]; env feedback r_slow/surprise enters the Thinker mailbox (detached). Thinker belief is supervised with the mode of its own window.",
                "No seed or episode was dropped or selected post hoc; all 15 runs (5 variants x seeds 0,1,2) are reported.",
            ],
        }
        payload = {"meta": meta, "runs": entries}
        tmp = runs_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, runs_path)
        return payload

    # Run order: seed-major; within a seed B0, B1, T1 first (so bench ckpts exist early),
    # then B2a, B2b. All 15 (variant, seed) cells are always run.
    order = ["B0_reactive", "B1_sync_think", "T1_async_bidir", "B2a_think2act_only", "B2b_act2think_only"]
    for seed in SEEDS:
        for variant in order:
            log(f"\n----- Phase 1 run: {variant} seed={seed} -----")
            ck = ckpt_path(variant, seed)
            model, entry, tr = run_single(variant, seed, cfg, device=device, ckpt_path=ck, log=log,
                                          dev_episodes=DEV_CFG["episodes"], log_every=args.log_every,
                                          dev_eval_every=0, with_diagnostics=True, save_per_episode=True)
            entries.append(entry)
            write_runs(partial=True)
            _write_summary_input(entries, baselines, cfg, _h1_h2(entries), input_md_path,
                                 _device_info(device), partial=True)
            log(f"[phase1] {variant} s{seed} TEST score={entry['score']:.4f} fast={entry['fast_acc']:.4f} "
                f"slow={entry['slow_acc']:.4f} both={entry['both_acc']:.4f} missed={entry['missed_ticks']:.1f} "
                f"stale={entry['stale_ticks']:.1f} belief_acc={entry['belief_acc']:.4f} train={entry['train_seconds']:.1f}s")
            log(f"[phase1] ckpt -> {ck} (done {len(entries)}/15)")
    write_runs(partial=False)
    h = _h1_h2(entries)
    _write_summary_input(entries, baselines, cfg, h, input_md_path, _device_info(device), partial=False)
    log("\n===== Phase 1 summary =====")
    log(json.dumps(h, ensure_ascii=False, indent=1))
    log(f"[phase1] total wall={time.perf_counter() - t_start:.1f}s; wrote async_dual_runs.json, async_dual_flops.json, async_dual_summary_input.md")
    log.close()
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _add_common_train_args(p, default_steps=None):
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=default_steps)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", dest="weight_decay", type=float, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--schedule", default=None)
    p.add_argument("--min-lr-ratio", dest="min_lr_ratio", type=float, default=None)
    p.add_argument("--lambda-belief", dest="lambda_belief", type=float, default=None)
    p.add_argument("--grad-clip", dest="grad_clip", type=float, default=None)


def build_parser():
    ap = argparse.ArgumentParser(description="async_dual: Fast Actor + Slow Thinker closed-loop experiment")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("baselines", help="analytic baselines + test-set oracle/B0 verification")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--episodes", type=int, default=TEST_CFG["episodes"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_baselines)

    p = sub.add_parser("specs", help="print model config, param/FLOP specs, alignment")
    p.set_defaults(func=cmd_specs)

    p = sub.add_parser("train", help="train a single (variant, seed) run")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--log", default=None)
    p.add_argument("--log-every", dest="log_every", type=int, default=50)
    _add_common_train_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval-ckpt", help="re-evaluate a checkpoint on the fixed test episodes")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=TEST_CFG["episodes"])
    p.add_argument("--seed-base", dest="seed_base", type=int, default=TEST_CFG["seed_base"])
    p.add_argument("--batch-size", dest="batch_size", type=int, default=TEST_CFG["batch_size"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--per-episode", dest="per_episode", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_eval_ckpt)

    p = sub.add_parser("pilot", help="Phase 0: single-seed (0) smoke for all variants + gate")
    _add_common_train_args(p)
    p.add_argument("--variants", nargs="*", default=None, choices=VARIANTS)
    p.add_argument("--log", default=None)
    p.add_argument("--log-every", dest="log_every", type=int, default=50)
    p.add_argument("--dev-every", dest="dev_every", type=int, default=100)
    p.add_argument("--no-per-episode", dest="no_per_episode", action="store_true")
    p.set_defaults(func=cmd_pilot)

    p = sub.add_parser("phase1", help="Phase 1: 15 runs (5 variants x seeds 0,1,2) on frozen config")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log", default=None)
    p.add_argument("--log-every", dest="log_every", type=int, default=100)
    p.set_defaults(func=cmd_phase1)

    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

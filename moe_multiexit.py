"""MoE width + shared-trunk multi-exit (speak/act/think) + adaptive think (Round-25 add-on).

NEW files only (prefix moe_multiexit* / ckpt moe_me_ckpt_*); no old file/ckpt modified.
Prereg: moe_multiexit_prereg.md (written before any pilot training).

Task: fork 8-key table + 18-token query.
  speak = v[q] (8 classes); think = v^H(q) (H-hop; H in 6/7/8, chosen by pilot);
  act = digitize(think, [2,5,7]) (4 classes).
Model: shared trunk L=4 + shared branch stack R=8; ALL 12 shared blocks are dense or sparse MoE.
  MoE = E=4 experts (expert d_ff=256) + router Linear(d,4); top-1 or top-2; SPARSE (only routed tokens
  run experts via index_select/index_add_). aux = E * sum_e f_e * p_e (Switch style; mean over MoE block
  calls in a forward).  Branch adaptation: per-branch LoRA r16 (LoRABranch).  For dense blocks: block_lora
  as before.  For MoE blocks: attention LoRA (qkv,o) + branch-specific low-rank FFN residual added on top
  of the sparse MoE output (fc1/fc2 LoRA kept; fc dims = expert d_ff=256).
Exits (branch_depths in head order [speak, think, act]):
  het: [2, 8, 4]  -> speak@2, think@8, act@4, think@4 (intermediate head inside think branch at depth 4)
  hom: [8, 8, 8]  -> all main exits at depth 8; think@4 is an aux head at depth 4 inside the think branch.
Training (#4d recipe): 24k train seed101, 3k test seed202, val 2k seed303; bs256; 1000 steps; AdamW
  lr1.5e-3 cosine->1e-4 warmup100 wd.01; grad clip 1.0;
  loss = CE_speak@2 + CE_act@4 + CE_think@8 + 0.5*CE_think@4 + 0.02*aux   (MoE; dense aux=0).
  NOTE: sum, not /3 (lead-specified); all variants identical.
Evaluation: test (3k) / val (2k) acc speak/think/act/think@4/macro; act & think confidences; H3 gated think
  (tau chosen on val: maximize stop fraction s.t. val gated think acc >= val think@8 acc - 0.5pp); route
  stats (expert usage, usage entropy, router entropy, kept gate, aux); FLOPs via FlopCounterMode (batch 32,
  per-seq) for full / single exits / partial paths.
Interface for async-runner: gen_data_hops, MoEMultiExitModel, load_ckpt (alias load_moe_ckpt),
  trunk_forward, branch_layer_forward, branch_forward, exit_logits, forward_single_exit,
  build_stage_plan, run_stage.  ckpt = moe_me_ckpt_{variant}_s{seed}.pt (pilot: moe_me_ckpt_pilot_*).
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fork_exits import Block, LoRABranch, block_lora, model_params
from latent_vs_cot import DEV, RMSNorm, CausalAttn

TASKS = ("speak", "think", "act")
SPEAK, THINK, ACT = 0, 1, 2
THINK4_DEPTH = 4
ALL_EXITS = ("speak", "think", "act", "think4")
TAU_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)

# variant -> block type / FFN width / experts / topk / branch depths (order [speak, think, act])
VARIANTS = {
    "dense_het":     dict(ffn="dense", d_ff=256,  E=0, topk=0, depths=[2, 8, 4]),
    "densewide_het": dict(ffn="dense", d_ff=1024, E=0, topk=0, depths=[2, 8, 4]),
    "dense_hom":     dict(ffn="dense", d_ff=256,  E=0, topk=0, depths=[8, 8, 8]),
    "moe1_het":      dict(ffn="moe",   d_ff=256,  E=4, topk=1, depths=[2, 8, 4]),
    "moe2_het":      dict(ffn="moe",   d_ff=256,  E=4, topk=2, depths=[2, 8, 4]),
    "moe1_hom":      dict(ffn="moe",   d_ff=256,  E=4, topk=1, depths=[8, 8, 8]),
}
FINAL_VARIANTS = ["dense_het", "densewide_het", "moe1_het", "moe2_het", "moe1_hom"]  # + dense_hom optional


# --------------------------------------------------------------------------- data
def gen_data_hops(n, seed=101, hops=8, act_mode="think", device=DEV):
    """8-key table + query task with H-hop think target.
    Returns (X, speak, think, act) with X [n,18], speak=v[q], think=v^H(q), act=digitize(think,[2,5,7]).
    Fixed data seeds: train seed=101 n=24000; test seed=202 n=3000; val seed=303 n=2000.
    """
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, 8, size=(n, 8))
    x = np.empty((n, 18), dtype=np.int64)
    for k in range(8):
        x[:, 2 * k] = k
        x[:, 2 * k + 1] = vals[:, k]
    q = rng.integers(0, 8, size=n)
    x[:, 16] = q
    x[:, 17] = 8
    ar = np.arange(n)
    s = vals[ar, q]
    u = s.copy()
    for _ in range(int(hops) - 1):
        u = vals[ar, u]                       # u_1 = v[q]; after hops-1 lookups -> v^H(q)
    think = u.astype(np.int64)
    if act_mode == "think":
        act = np.digitize(think, [2, 5, 7])
    else:
        act = np.digitize(vals[:, 0], [2, 5, 7])
    return (torch.tensor(x, dtype=torch.long, device=device),
            torch.tensor(s.astype(np.int64), dtype=torch.long, device=device),
            torch.tensor(think, dtype=torch.long, device=device),
            torch.tensor(act.astype(np.int64), dtype=torch.long, device=device))


# --------------------------------------------------------------------------- MoE
class MoEFFN(nn.Module):
    """Sparse top-k MoE FFN: only tokens routed to an expert run that expert."""

    def __init__(self, d, d_ff, n_experts=4, topk=1):
        super().__init__()
        self.d, self.d_ff, self.E, self.topk = d, d_ff, n_experts, topk
        self.router = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, d_ff), nn.SiLU(), nn.Linear(d_ff, d))
            for _ in range(n_experts)])

    def forward(self, h, collect_stats=False):
        shape = h.shape
        D = shape[-1]
        hf = h.reshape(-1, D)                                    # [N,D] (supports [B,T,D] or [N,D])
        N = hf.shape[0]
        logits = self.router(hf)                                 # [N,E]
        probs = F.softmax(logits.float(), dim=-1)                # [N,E]
        topv, topi = torch.topk(probs, self.topk, dim=-1)        # [N,k]
        if self.topk > 1:
            gates = topv / topv.sum(-1, keepdim=True).clamp_min(1e-9)
        else:
            gates = topv
        out = torch.zeros_like(hf)
        for e in range(self.E):
            sel = (topi == e)                                    # [N,k] bool
            tok_idx, slot_idx = sel.nonzero(as_tuple=True)
            if tok_idx.numel() == 0:
                continue
            ye = self.experts[e](hf.index_select(0, tok_idx))    # only routed tokens
            out.index_add_(0, tok_idx, ye * gates[tok_idx, slot_idx].to(h.dtype).unsqueeze(-1))
        # Switch-style load-balance aux (differentiable through p)
        counts = torch.bincount(topi.reshape(-1), minlength=self.E).float()
        f = counts / counts.sum().clamp_min(1.0)
        p = probs.mean(0)
        aux = self.E * (f * p).sum()
        stats = None
        if collect_stats:
            usage = f.detach()
            usage_ent = -(usage * usage.clamp_min(1e-12).log()).sum()
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean()
            stats = {"usage": usage.cpu().tolist(), "usage_max": float(usage.max()),
                     "usage_entropy": float(usage_ent.detach()),
                     "router_entropy": float(ent.detach()),
                     "kept_gate": float(topv.sum(-1).mean().detach()),
                     "aux": float(aux.detach())}
        return out.reshape(shape), aux, stats


class MoEBlock(nn.Module):
    """Shared block with sparse-MoE FFN (trunk or branch)."""

    def __init__(self, d, n_heads, d_ff, n_experts=4, topk=1):
        super().__init__()
        self.ln1 = RMSNorm(d)
        self.attn = CausalAttn(d, n_heads)
        self.ln2 = RMSNorm(d)
        self.moe = MoEFFN(d, d_ff, n_experts, topk)

    def forward(self, x, collect_stats=False):
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        out, aux, st = self.moe(h, collect_stats=collect_stats)
        return x + out, aux, st


def _attn_lora(blk, x, lora, n_heads, hd):
    """Attention sublayer with per-branch LoRA on qkv/o (same math as fork_exits.block_lora)."""
    B, L, D = x.shape
    h = blk.ln1(x)
    qkv = blk.attn.qkv(h) + lora.scale * lora.qkv_B(lora.qkv_A(h))
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(B, L, n_heads, hd).transpose(1, 2)
    k = k.view(B, L, n_heads, hd).transpose(1, 2)
    v = v.view(B, L, n_heads, hd).transpose(1, 2)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).contiguous().view(B, L, D)
    o = blk.attn.o(a) + lora.scale * lora.o_B(lora.o_A(a))
    return x + o


def moe_block_lora(blk, x, lora, n_heads, hd, collect_stats=False):
    """MoE branch layer: attention LoRA + sparse shared MoE FFN + branch-specific low-rank FFN residual.
    Returns (x_out, aux, stats).  The LoRA fc1/fc2 pair forms a separate low-rank FFN path (r16) added on
    top of the sparse MoE FFN output (shared experts); applied once (even for top-2)."""
    x = _attn_lora(blk, x, lora, n_heads, hd)
    h2 = blk.ln2(x)
    moe_out, aux, st = blk.moe(h2, collect_stats=collect_stats)
    lora_ffn = lora.scale * lora.fc2_B(lora.fc2_A(F.silu(lora.fc1_B(lora.fc1_A(h2)))))
    return x + moe_out + lora_ffn, aux, st


class MoEMultiExitModel(nn.Module):
    def __init__(self, H=8, variant="moe1_het", trunk_layers=4, R=8, d=128, n_heads=4, lora_r=16,
                 lora_alpha=16.0, act_classes=4, vocab=9, max_len=24, branch_depths=None, spec=None):
        super().__init__()
        if spec is None:
            spec = VARIANTS[variant]
            if branch_depths is not None:
                spec = dict(spec, depths=list(branch_depths))
        self.variant, self.H = variant, int(H)
        self.ffn_type = spec["ffn"]
        self.d_ff = int(spec["d_ff"])
        self.n_experts = int(spec["E"])
        self.topk = int(spec["topk"])
        self.trunk_layers, self.R = trunk_layers, R
        self.d, self.n_heads, self.hd = d, n_heads, d // n_heads
        self.lora_r, self.lora_alpha, self.act_classes = lora_r, lora_alpha, act_classes
        self.branch_depths = [int(x) for x in (branch_depths if branch_depths is not None else spec["depths"])]
        assert len(self.branch_depths) == 3 and max(self.branch_depths) <= R
        self.lora_ff = self.d_ff                     # dense: base d_ff; MoE: expert d_ff=256
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)

        def make_block():
            if self.ffn_type == "dense":
                return Block(d, n_heads, self.d_ff)
            return MoEBlock(d, n_heads, self.d_ff, self.n_experts, self.topk)

        self.trunk = nn.ModuleList([make_block() for _ in range(trunk_layers)])
        self.branch = nn.ModuleList([make_block() for _ in range(R)])
        self.loras = nn.ModuleList([
            nn.ModuleList([LoRABranch(d, self.lora_ff, lora_r, lora_alpha)
                           for _ in range(self.branch_depths[b])]) for b in range(3)])
        self.heads = nn.ModuleList([nn.Linear(d, 8), nn.Linear(d, 8), nn.Linear(d, act_classes)])
        self.think4_head = nn.Linear(d, 8)

    # ---- single branch layer (used by training forward and low-level hooks)
    def _branch_layer(self, b, i, z, collect_stats=False):
        blk, lora = self.branch[i], self.loras[b][i]
        if self.ffn_type == "dense":
            return block_lora(blk, z, lora, self.n_heads, self.hd), None, None
        return moe_block_lora(blk, z, lora, self.n_heads, self.hd, collect_stats=collect_stats)

    def forward(self, idx, exits=None, return_aux=False, collect_stats=False):
        """Returns dict of logits for requested exits (default: all 4).  With return_aux=True returns
        (outs, aux_total, route_stats); route_stats is None for dense / collect_stats=False."""
        if exits is None:
            exits = ALL_EXITS
        exits = tuple(exits)
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        auxes, stats_acc = [], []
        for blk in self.trunk:
            if self.ffn_type == "dense":
                x = blk(x)
            else:
                x, aux, st = blk(x, collect_stats=collect_stats)
                auxes.append(aux)
                if collect_stats and st is not None:
                    stats_acc.append(st)
        outs = {}
        need_think = ("think" in exits) or ("think4" in exits)
        for b, name in ((SPEAK, "speak"), (THINK, "think"), (ACT, "act")):
            if name == "think":
                if not need_think:
                    continue
            elif name not in exits:
                continue
            z = x
            max_i = self.branch_depths[b]
            if b == THINK and "think" not in exits and "think4" in exits:
                max_i = min(max_i, THINK4_DEPTH)
            for i in range(max_i):
                z, aux, st = self._branch_layer(b, i, z, collect_stats=collect_stats)
                if aux is not None:
                    auxes.append(aux)
                    if collect_stats and st is not None:
                        stats_acc.append(st)
                if b == THINK and (i + 1) == THINK4_DEPTH and "think4" in exits:
                    outs["think4"] = self.think4_head(z[:, -1])
            if name in exits:
                outs[name] = self.heads[b](z[:, -1])
        stats = _agg_route_stats(stats_acc) if (collect_stats and self.ffn_type != "dense") else None
        if return_aux:
            aux_total = torch.stack(auxes).mean() if auxes else torch.zeros((), device=idx.device)
            return outs, aux_total, stats
        return outs


def _agg_route_stats(stats_list):
    if not stats_list:
        return None
    E = len(stats_list[0]["usage"])
    usage = np.mean([s["usage"] for s in stats_list], axis=0)
    return {"expert_usage": [float(x) for x in usage],
            "usage_max": float(np.mean([s["usage_max"] for s in stats_list])),
            "usage_entropy": float(np.mean([s["usage_entropy"] for s in stats_list])),
            "router_entropy": float(np.mean([s["router_entropy"] for s in stats_list])),
            "kept_gate": float(np.mean([s["kept_gate"] for s in stats_list])),
            "aux": float(np.mean([s["aux"] for s in stats_list])),
            "n_moe_calls": len(stats_list)}


# --------------------------------------------------------------------------- low-level hooks (async-runner)
def trunk_forward(model, idx, collect_stats=False, return_aux=False):
    """idx [B,T] -> trunk hidden x [B,T,D] (optionally (x, auxes, stats))."""
    B, T = idx.shape
    x = model.emb(idx) + model.pos(torch.arange(T, device=idx.device))[None]
    auxes, stats = [], []
    for blk in model.trunk:
        if model.ffn_type == "dense":
            x = blk(x)
        else:
            x, aux, st = blk(x, collect_stats=collect_stats)
            auxes.append(aux)
            if collect_stats and st is not None:
                stats.append(st)
    if return_aux:
        return x, auxes, stats
    return x


def branch_layer_forward(model, z, b, i, collect_stats=False):
    """One layer (branch b, layer index i) on hidden z [B,T,D] -> z_next [B,T,D]."""
    out = model._branch_layer(int(b), int(i), z, collect_stats=collect_stats)
    return out[0] if isinstance(out, tuple) else out


def branch_forward(model, x, b, depth=None, collect_stats=False):
    """Run branch b from trunk hidden x and return its head logits.
    depth=None -> model.branch_depths[b] (constraints: depth<=branch_depths[b]).
    For b==THINK and depth==4 returns think@4 logits (think4_head) instead of think head."""
    b = int(b)
    d = model.branch_depths[b] if depth is None else int(depth)
    assert d <= model.branch_depths[b]
    z = x
    for i in range(d):
        z = branch_layer_forward(model, z, b, i, collect_stats=collect_stats)
    if b == THINK and depth is not None and int(depth) == THINK4_DEPTH:
        return model.think4_head(z[:, -1])
    return model.heads[b](z[:, -1])


def exit_logits(model, x, name):
    """Logits from trunk hidden x for exit name in {speak, act, think, think4}."""
    if name == "speak":
        return branch_forward(model, x, SPEAK)
    if name == "act":
        return branch_forward(model, x, ACT)
    if name == "think":
        return branch_forward(model, x, THINK)
    if name == "think4":
        return branch_forward(model, x, THINK, depth=THINK4_DEPTH)
    raise ValueError(name)


def forward_single_exit(model, idx, name):
    """Trunk + only the branch needed for exit `name` (speak/act/think/think4)."""
    x = trunk_forward(model, idx)
    return exit_logits(model, x, name)


def build_stage_plan(model):
    """Ascending-depth stage plan: list of {branches, layers, head_branch, depth_end}."""
    depths = model.branch_depths
    order = sorted(range(3), key=lambda b: depths[b])
    plan, prev = [], 0
    for k in range(3):
        br = order[k:]
        d_end = depths[order[k]]
        plan.append({"branches": list(br), "layers": list(range(prev, d_end)),
                     "head_branch": order[k], "depth_end": d_end})
        prev = d_end
    return plan


def run_stage(model, z_by_branch, stage, collect_stats=False):
    """Run one stage of build_stage_plan on z_by_branch (dict b -> [B,T,D]).
    Updates z_by_branch in place (same dict); returns {"logits": {b: head logits for head_branch},
    "think4": think@4 logits if computed in this stage else None}."""
    logits, think4 = {}, None
    for b in stage["branches"]:
        z = z_by_branch[b]
        for i in stage["layers"]:
            z = branch_layer_forward(model, z, b, i, collect_stats=collect_stats)
            if b == THINK and (i + 1) == THINK4_DEPTH:
                think4 = model.think4_head(z[:, -1])
        z_by_branch[b] = z
        if b == stage["head_branch"]:
            logits[b] = model.heads[b](z[:, -1])
    return {"logits": logits, "think4": think4}


# --------------------------------------------------------------------------- fused staged forward (async-runner bench)
# True fused batch across the active branches of a stage: the hidden states of the active branches are
# concatenated along the batch dimension; the shared base attention / sparse-MoE experts run ONCE over the
# joint token batch; per-branch LoRA deltas are computed with batched einsums (grouped by branch). Math is
# identical to the per-branch serial path (verified in smoke tests: max|diff| < 1e-4).
HEAD_NAMES = ("speak", "think", "act")   # index b -> name (head order)


def _lora_tmp(h, A):
    # h [nb,B,T,Din], A [nb,r,Din] -> [nb,B,T,r]  (h @ A^T)
    return torch.einsum("nbtd,nrd->nbtr", h, A)


def _lora_apply(tmp, B):
    # tmp [nb,B,T,r], B [nb,Dout,r] -> [nb,B,T,Dout]  (tmp @ B^T)
    return torch.einsum("nbtr,nor->nbto", tmp, B)


def _fused_layer(model, i, h, branches):
    """One shared branch layer applied to stacked hidden h [nb,B,T,D] for branches list."""
    nb, B, T, D = h.shape
    blk = model.branch[i]
    H, hd = model.n_heads, model.hd

    def stack(name):
        return torch.stack([getattr(model.loras[b][i], name).weight for b in branches], 0)

    scales = torch.tensor([float(model.loras[b][i].scale) for b in branches],
                          device=h.device, dtype=h.dtype).view(nb, 1, 1, 1)
    A_qkv, B_qkv = stack("qkv_A"), stack("qkv_B")
    A_o, B_o = stack("o_A"), stack("o_B")
    A_f1, B_f1 = stack("fc1_A"), stack("fc1_B")
    A_f2, B_f2 = stack("fc2_A"), stack("fc2_B")
    hn = blk.ln1(h)                                      # [nb,B,T,D]
    qkv = blk.attn.qkv(hn) + scales * _lora_apply(_lora_tmp(hn, A_qkv), B_qkv)   # [nb,B,T,3D]
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.reshape(nb * B, T, H, hd).transpose(1, 2)
    k = k.reshape(nb * B, T, H, hd).transpose(1, 2)
    v = v.reshape(nb * B, T, H, hd).transpose(1, 2)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    a = a.transpose(1, 2).reshape(nb, B, T, D)
    o = blk.attn.o(a) + scales * _lora_apply(_lora_tmp(a, A_o), B_o)
    x = h + o
    h2 = blk.ln2(x)
    if model.ffn_type == "dense":
        f = blk.fc1(h2) + scales * _lora_apply(_lora_tmp(h2, A_f1), B_f1)
        f = F.silu(f)
        out = blk.fc2(f) + scales * _lora_apply(_lora_tmp(f, A_f2), B_f2)
        return x + out
    # MoE: route the joint token batch (all active branches) through the shared sparse router/experts
    moe = blk.moe
    hf = h2.reshape(nb * B * T, D)
    probs = F.softmax(moe.router(hf).float(), dim=-1)
    topv, topi = torch.topk(probs, moe.topk, dim=-1)
    gates = topv / topv.sum(-1, keepdim=True).clamp_min(1e-9) if moe.topk > 1 else topv
    out = torch.zeros_like(hf)
    for e in range(moe.E):
        tok_idx, slot_idx = (topi == e).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        ye = moe.experts[e](hf.index_select(0, tok_idx))
        out.index_add_(0, tok_idx, ye * gates[tok_idx, slot_idx].to(hf.dtype).unsqueeze(-1))
    out = out.reshape(nb, B, T, D)
    # per-branch low-rank FFN residual (same as moe_block_lora): silu(h2 A^T B^T) then A2^T B2^T
    l1 = F.silu(_lora_apply(_lora_tmp(h2, A_f1), B_f1))
    l2 = _lora_apply(_lora_tmp(l1, A_f2), B_f2)
    return x + out + scales * l2


def fused_branch_init(model, idx):
    """Trunk forward once -> hidden dict {0:x, 1:x, 2:x} (start states for the 3 branches)."""
    x = trunk_forward(model, idx)
    return {0: x, 1: x, 2: x}


def fused_stage_forward(model, z_by_branch, stage):
    """True fused staged forward for one stage from build_stage_plan.
    z_by_branch: dict {b: hidden [B,T,D]} (updated in place).  Returns {"logits": {head_branch: logits},
    "think4": think@4 logits if the think branch passes depth 4 in this stage else None}.
    Active branches are stacked along batch; shared attn/MoE run once on the joint batch."""
    branches = stage["branches"]
    nb = len(branches)
    B, T, D = z_by_branch[branches[0]].shape
    h = torch.stack([z_by_branch[b] for b in branches], 0)     # [nb,B,T,D]
    think4 = None
    think_k = branches.index(THINK) if THINK in branches else None
    for i in stage["layers"]:
        h = _fused_layer(model, i, h, branches)
        if think_k is not None and (i + 1) == THINK4_DEPTH:
            think4 = model.think4_head(h[think_k][:, -1])
    for k, b in enumerate(branches):
        z_by_branch[b] = h[k]
    hb = stage["head_branch"]
    k = branches.index(hb)
    return {"logits": {hb: model.heads[hb](h[k][:, -1])}, "think4": think4}


def fused_full_forward(model, idx):
    """Full fused staged forward (all exits) -> dict {speak, think, act, think4}."""
    z = fused_branch_init(model, idx)
    outs, think4 = {}, None
    for stage in build_stage_plan(model):
        r = fused_stage_forward(model, z, stage)
        for b, lg in r["logits"].items():
            outs[HEAD_NAMES[b]] = lg
        if r["think4"] is not None:
            think4 = r["think4"]
    if think4 is not None:
        outs["think4"] = think4
    return outs


# --------------------------------------------------------------------------- ckpt / build
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(variant, H, **kw):
    return MoEMultiExitModel(H=H, variant=variant, **kw)


def save_ckpt(model, path, seed, H, n_params, test_acc, train_cfg=None):
    cfg = {"variant": model.variant, "H": int(H), "trunk_layers": model.trunk_layers, "R": model.R,
           "d": model.d, "n_heads": model.n_heads, "lora_r": model.lora_r, "lora_alpha": model.lora_alpha,
           "d_ff": model.d_ff, "n_experts": model.n_experts, "topk": model.topk, "ffn_type": model.ffn_type,
           "act_classes": model.act_classes, "branch_depths": model.branch_depths,
           "think4_depth": THINK4_DEPTH, "train_cfg": train_cfg or {}}
    torch.save({"state_dict": model.state_dict(), "config": cfg, "variant": model.variant,
                "seed": int(seed), "H": int(H), "n_params": int(n_params), "test_acc": test_acc,
                "script": "moe_multiexit.py"}, path)


def load_ckpt(path, map_location=DEV):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    c = ck["config"]
    model = MoEMultiExitModel(H=c["H"], variant=c["variant"], trunk_layers=c["trunk_layers"], R=c["R"],
                              d=c["d"], n_heads=c["n_heads"], lora_r=c["lora_r"],
                              lora_alpha=c.get("lora_alpha", 16.0), act_classes=c.get("act_classes", 4),
                              branch_depths=c.get("branch_depths")).to(map_location)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


load_moe_ckpt = load_ckpt


# --------------------------------------------------------------------------- FLOPs
FLOPS_PATH = HERE / "moe_multiexit_flops.json"


def _flops_cache():
    if FLOPS_PATH.exists():
        try:
            return json.load(open(FLOPS_PATH, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def measure_flops(variant, H, batch=32, force=False):
    """FlopCounterMode (eval) per-seq FLOPs for full forward and per-exit/partial paths.
    Data-independent for top-k fixed MoE; batch=32 random tokens.  Cached in moe_multiexit_flops.json."""
    cache = _flops_cache()
    key = f"{variant}_H{int(H)}"
    if key in cache and not force:
        return cache[key]
    model = build_model(variant, H).to(DEV).eval()
    X = torch.randint(0, 9, (batch, 18), device=DEV)
    paths = {
        "full": lambda: model(X, exits=ALL_EXITS),
        "speak_only": lambda: forward_single_exit(model, X, "speak"),
        "act_only": lambda: forward_single_exit(model, X, "act"),
        "think8_only": lambda: forward_single_exit(model, X, "think"),
        "think4_only": lambda: forward_single_exit(model, X, "think4"),
        "speak_act": lambda: (forward_single_exit(model, X, "speak"), forward_single_exit(model, X, "act")),
    }
    res = {"variant": variant, "H": int(H), "batch": batch, "method": "FlopCounterMode(display=False), eval, no_grad, per-seq",
           "params": int(model_params(model)), "flops_per_seq": {}}
    with torch.no_grad():
        for name, fn in paths.items():
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as fc:
                fn()
            res["flops_per_seq"][name] = float(fc.get_total_flops()) / float(batch)
    cache[key] = res
    json.dump(cache, open(FLOPS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return res


# --------------------------------------------------------------------------- metrics
def _acc(logits, y):
    return float((logits.argmax(-1) == y).float().mean().item())


def _conf_stats(logits, y, name):
    p = F.softmax(logits.float(), -1)
    conf = p.max(-1).values
    ok = (logits.argmax(-1) == y).float()
    out = {"acc": float(ok.mean()), "conf_mean": float(conf.mean()),
           "conf_p50": float(conf.median())}
    for thr in (0.9,):
        m = conf >= thr
        out[f"cov@{thr}"] = float(m.float().mean())
        out[f"err@{thr}"] = float((1 - ok[m]).mean()) if bool(m.any()) else None
    return out


def _gate_eval(val_logits, val_y, te_logits, te_y):
    """H3 adaptive think gate: stop at think@4 if confidence>=tau else use think@8.
    tau chosen on val: maximize stop fraction s.t. val gated acc >= val think@8 acc - 0.005."""
    p4v = F.softmax(val_logits["think4"].float(), -1)
    c4v = p4v.max(-1).values
    pred4v = val_logits["think4"].argmax(-1)
    pred8v = val_logits["think"].argmax(-1)
    ok8v = (pred8v == val_y).float()
    acc8v = float(ok8v.mean())
    ok4v = (pred4v == val_y).float()
    acc4v = float(ok4v.mean())
    best = {"tau": 1.0, "stop": 0.0, "val_gated_acc": acc8v, "val_gated_gain": 0.0}
    cands = []
    for tau in TAU_GRID:
        stop = c4v >= tau
        gated = torch.where(stop, pred4v, pred8v)
        ga = float((gated == val_y).float().mean())
        sf = float(stop.float().mean())
        cands.append({"tau": tau, "val_stop": sf, "val_gated_acc": ga})
        if ga >= acc8v - 0.005 - 1e-12:
            if (sf > best["stop"] + 1e-12) or (abs(sf - best["stop"]) <= 1e-12 and tau > best["tau"]):
                best = {"tau": tau, "stop": sf, "val_gated_acc": ga,
                        "val_gated_gain": ga - acc8v}
    tau = float(best["tau"])
    # test side
    p4t = F.softmax(te_logits["think4"].float(), -1)
    c4t = p4t.max(-1).values
    pred4t = te_logits["think4"].argmax(-1)
    pred8t = te_logits["think"].argmax(-1)
    acc8t = float((pred8t == te_y).float().mean())
    acc4t = float((pred4t == te_y).float().mean())
    stop_t = c4t >= tau
    gated_t = torch.where(stop_t, pred4t, pred8t)
    gate_acc = float((gated_t == te_y).float().mean())
    stop_f = float(stop_t.float().mean())
    out = {"method": "tau on val(seed303,2k): max stop s.t. val gated think acc >= val think8 - 0.005",
           "tau": tau, "val_think8_acc": acc8v, "val_think4_acc": acc4v,
           "val_stop": float(best["stop"]), "val_gated_acc": float(best["val_gated_acc"]),
           "val_think4_conf_mean": float(c4v.mean()),
           "test_think8_acc": acc8t, "test_think4_acc": acc4t,
           "test_stop": stop_f, "test_gated_acc": gate_acc,
           "test_gated_delta_vs_think8": gate_acc - acc8t,
           "mean_think_depth": 4.0 * stop_f + 8.0 * (1.0 - stop_f),
           "test_conf_think4_mean": float(c4t.mean()),
           "fixed_tau09": {"stop": float((c4t >= 0.9).float().mean()),
                           "gated_acc": float((torch.where(c4t >= 0.9, pred4t, pred8t) == te_y).float().mean())},
           "val_candidates": cands}
    return out


# --------------------------------------------------------------------------- train / eval
def _collect_logits(model, X, bs=512):
    model.eval()
    out = {k: [] for k in ALL_EXITS}
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            o = model(X[i:i + bs], exits=ALL_EXITS)
            for k in ALL_EXITS:
                out[k].append(o[k].float().cpu())
    return {k: torch.cat(v, 0) for k, v in out.items()}


def train_run(variant, H, seed, steps=1000, n_train=24000, n_test=3000, n_val=2000, bs=256, lr=1.5e-3,
              lr_min=1e-4, warmup=100, wd=0.01, aux_w=0.02, trunk_layers=4, R=8, d=128, n_heads=4,
              lora_r=16, lora_alpha=16.0, ckpt_name=None, ckpt_dir=None, quiet=False, tag="", lr_schedule="cosine"):
    """Train one MoEMultiExitModel with the prereg recipe; saves ckpt; returns record."""
    t_start = time.time()
    set_seed(seed)
    Xtr, Str, Thr, Atr = gen_data_hops(n_train, seed=101, hops=H)
    Xte, Ste, The, Ate = gen_data_hops(n_test, seed=202, hops=H)
    Xva, Sva, Thva, Ava = gen_data_hops(n_val, seed=303, hops=H)
    model = build_model(variant, H, trunk_layers=trunk_layers, R=R, d=d, n_heads=n_heads, lora_r=lora_r,
                        lora_alpha=lora_alpha).to(DEV)
    n_params = int(model_params(model))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    N = Xtr.shape[0]
    g = torch.Generator(device=DEV)
    g.manual_seed(seed * 701 + 3)
    t0 = time.time()
    loss_hist = []
    comp_hist = {"ce_speak": [], "ce_act": [], "ce_think": [], "ce_think4": [], "aux": []}
    for step in range(1, steps + 1):
        if step <= warmup:
            l = lr * step / max(1, warmup)
        else:
            p = (step - warmup) / max(1, steps - warmup)
            l = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = l
        bi = torch.randint(0, N, (bs,), generator=g, device=DEV)
        outs, aux_total, _ = model(Xtr[bi], exits=ALL_EXITS, return_aux=True, collect_stats=False)
        ce_s = F.cross_entropy(outs["speak"], Str[bi])
        ce_a = F.cross_entropy(outs["act"], Atr[bi])
        ce_t = F.cross_entropy(outs["think"], Thr[bi])
        ce_t4 = F.cross_entropy(outs["think4"], Thr[bi])
        loss = ce_s + ce_a + ce_t + 0.5 * ce_t4 + (aux_w * aux_total if model.ffn_type == "moe" else 0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_hist.append(float(loss.detach().cpu()))
        comp_hist["ce_speak"].append(float(ce_s.detach().cpu()))
        comp_hist["ce_act"].append(float(ce_a.detach().cpu()))
        comp_hist["ce_think"].append(float(ce_t.detach().cpu()))
        comp_hist["ce_think4"].append(float(ce_t4.detach().cpu()))
        comp_hist["aux"].append(float(aux_total.detach().cpu()))
        if (not quiet) and (step % 200 == 0 or step == 1):
            print(f"[{variant} H{H} s{seed}] step {step}/{steps} loss {np.mean(loss_hist[-50:]):.4f} "
                  f"(s {np.mean(comp_hist['ce_speak'][-50:]):.3f} a {np.mean(comp_hist['ce_act'][-50:]):.3f} "
                  f"t {np.mean(comp_hist['ce_think'][-50:]):.3f} t4 {np.mean(comp_hist['ce_think4'][-50:]):.3f} "
                  f"aux {np.mean(comp_hist['aux'][-50:]):.4f}) elapsed {time.time()-t0:.1f}s", flush=True)
    # ---------------- eval
    model.eval()
    with torch.no_grad():
        outs_te, aux_te, stats_te = model(Xte, exits=ALL_EXITS, return_aux=True, collect_stats=True)
        te_logits = {k: outs_te[k].float().cpu() for k in ALL_EXITS}
        outs_va, _, _ = model(Xva, exits=ALL_EXITS, return_aux=True, collect_stats=False)
        va_logits = {k: outs_va[k].float().cpu() for k in ALL_EXITS}
    te = {"speak": _acc(te_logits["speak"], Ste.cpu()), "think": _acc(te_logits["think"], The.cpu()),
          "act": _acc(te_logits["act"], Ate.cpu()), "think4": _acc(te_logits["think4"], The.cpu())}
    te["macro"] = float(np.mean([te["speak"], te["think"], te["act"]]))
    va = {"speak": _acc(va_logits["speak"], Sva.cpu()), "think": _acc(va_logits["think"], Thva.cpu()),
          "act": _acc(va_logits["act"], Ava.cpu()), "think4": _acc(va_logits["think4"], Thva.cpu())}
    va["macro"] = float(np.mean([va["speak"], va["think"], va["act"]]))
    conf = {"act": _conf_stats(te_logits["act"], Ate.cpu(), "act"),
            "think": _conf_stats(te_logits["think"], The.cpu(), "think"),
            "think4": _conf_stats(te_logits["think4"], The.cpu(), "think4")}
    gate = _gate_eval(va_logits, Thva.cpu(), te_logits, The.cpu())
    het = bool(model.branch_depths[0] < 8 or model.branch_depths[2] < 8)
    gate["early_exit_available"] = het
    if not het:
        gate["note"] = "hom variant: all main exits at depth 8; think4 is an aux head at depth 4; gate numbers are diagnostic only (no early exit)"
    fl = measure_flops(variant, H)
    train_seconds = time.time() - t0
    ckpt_cfg = {"trunk_layers": trunk_layers, "R": R, "d": d, "n_heads": n_heads, "lora_r": lora_r,
                "lora_alpha": lora_alpha, "steps": steps, "bs": bs, "lr": lr, "lr_min": lr_min,
                "warmup": warmup, "wd": wd, "aux_w": aux_w, "n_train": n_train, "n_test": n_test,
                "n_val": n_val, "data_seed_train": 101, "data_seed_test": 202, "data_seed_val": 303,
                "H": H, "variant": variant, "loss": "ce_speak+ce_act+ce_think+0.5*ce_think4+0.02*aux"}
    ckpt_dir = Path(ckpt_dir) if ckpt_dir else HERE
    ckpt_name = ckpt_name or f"moe_me_ckpt_{variant}_s{seed}.pt"
    ckpt_path = ckpt_dir / ckpt_name
    save_ckpt(model, ckpt_path, seed, H, n_params, te, ckpt_cfg)
    rec = {
        "variant": variant, "seed": int(seed), "H": int(H), "tag": tag,
        "ffn_type": model.ffn_type, "d_ff": model.d_ff, "n_experts": model.n_experts, "topk": model.topk,
        "branch_depths": model.branch_depths, "think4_depth": THINK4_DEPTH,
        "n_params": n_params, "params_breakdown": _param_breakdown(model),
        "flops": fl["flops_per_seq"], "flops_method": fl["method"],
        "test_acc": te, "val_acc": va,
        "conf": conf, "gate": gate,
        "route": stats_te if stats_te is not None else None,
        "aux_test": float(aux_te.detach().cpu()) if model.ffn_type == "moe" else None,
        "train_seconds": train_seconds,
        "final_train_loss": float(np.mean(loss_hist[-50:])),
        "final_loss_components": {k: float(np.mean(v[-50:])) for k, v in comp_hist.items()},
        "loss_history_tail": loss_hist[-100:],
        "ckpt": ckpt_name,
        "config": {"steps": steps, "bs": bs, "lr": lr, "lr_min": lr_min, "warmup": warmup, "wd": wd,
                   "aux_w": aux_w, "n_train": n_train, "n_test": n_test, "n_val": n_val,
                   "data_seed_train": 101, "data_seed_test": 202, "data_seed_val": 303,
                   "trunk_layers": trunk_layers, "R": R, "d": d, "n_heads": n_heads,
                   "lora_r": lora_r, "lora_alpha": lora_alpha},
    }
    if not quiet:
        print(f"[{variant} H{H} s{seed}] test speak {te['speak']:.4f} think {te['think']:.4f} "
              f"think4 {te['think4']:.4f} act {te['act']:.4f} macro {te['macro']:.4f} | params {n_params} "
              f"train {train_seconds:.1f}s ckpt {ckpt_name}", flush=True)
    return rec


def _param_breakdown(model):
    d = {}
    d["trunk"] = int(sum(p.numel() for p in model.trunk.parameters()))
    d["branch_base"] = int(sum(p.numel() for p in model.branch.parameters()))
    d["loras"] = int(sum(p.numel() for p in model.loras.parameters()))
    d["heads"] = int(sum(p.numel() for p in model.heads.parameters()) + sum(p.numel() for p in model.think4_head.parameters()))
    d["emb_pos"] = int(sum(p.numel() for p in model.emb.parameters()) + sum(p.numel() for p in model.pos.parameters()))
    d["total"] = int(model_params(model))
    return d


# --------------------------------------------------------------------------- aggregation / CLI
def _mean_sd(vals):
    vals = [float(v) for v in vals]
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": vals}


def build_summary(runs, H=None):
    """Aggregate runs by variant (optionally filter H)."""
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "H": None, "aggregate": {}, "n_runs": 0}
    hs = sorted(set(int(r["H"]) for r in runs))
    if H is not None:
        runs = [r for r in runs if int(r["H"]) == int(H)]
        out["H"] = int(H)
    elif len(hs) == 1:
        out["H"] = hs[0]
    out["n_runs"] = len(runs)
    out["H_present"] = hs
    variants = []
    for r in runs:
        if r["variant"] not in variants:
            variants.append(r["variant"])
    for v in variants:
        rs = sorted([r for r in runs if r["variant"] == v], key=lambda r: r["seed"])
        if not rs:
            continue
        a = {"variant": v, "n_seeds": len(rs), "seeds": [r["seed"] for r in rs],
             "H": rs[0]["H"], "branch_depths": rs[0]["branch_depths"],
             "ffn_type": rs[0]["ffn_type"], "d_ff": rs[0]["d_ff"], "n_experts": rs[0]["n_experts"],
             "topk": rs[0]["topk"], "params": rs[0]["n_params"],
             "params_breakdown": rs[0]["params_breakdown"],
             "flops": rs[0]["flops"], "flops_method": rs[0]["flops_method"]}
        for k in ("speak", "think", "act", "think4", "macro"):
            a["test_" + k] = _mean_sd([r["test_acc"][k] for r in rs])
            a["val_" + k] = _mean_sd([r["val_acc"][k] for r in rs])
        a["train_seconds"] = _mean_sd([r["train_seconds"] for r in rs])
        a["final_train_loss"] = _mean_sd([r["final_train_loss"] for r in rs])
        # route stats (MoE)
        if rs[0]["route"] is not None:
            a["route"] = {
                "expert_usage": [float(np.mean([r["route"]["expert_usage"][e] for r in rs])) for e in range(rs[0]["route"]["expert_usage"].__len__())],
                "usage_max": _mean_sd([r["route"]["usage_max"] for r in rs]),
                "usage_entropy": _mean_sd([r["route"]["usage_entropy"] for r in rs]),
                "router_entropy": _mean_sd([r["route"]["router_entropy"] for r in rs]),
                "kept_gate": _mean_sd([r["route"]["kept_gate"] for r in rs]),
                "aux": _mean_sd([r["route"]["aux"] for r in rs]),
            }
        # gate summary
        def gm(key):
            return _mean_sd([r["gate"][key] for r in rs])
        a["gate"] = {
            "early_exit_available": rs[0]["gate"].get("early_exit_available", True),
            "tau": _mean_sd([r["gate"]["tau"] for r in rs]),
            "val_stop": gm("val_stop"), "val_gated_acc": gm("val_gated_acc"),
            "test_stop": gm("test_stop"), "test_gated_acc": gm("test_gated_acc"),
            "test_think8_acc": gm("test_think8_acc"), "test_think4_acc": gm("test_think4_acc"),
            "test_gated_delta_vs_think8": gm("test_gated_delta_vs_think8"),
            "mean_think_depth": gm("mean_think_depth"),
            "fixed_tau09_stop": _mean_sd([r["gate"]["fixed_tau09"]["stop"] for r in rs]),
            "fixed_tau09_gated_acc": _mean_sd([r["gate"]["fixed_tau09"]["gated_acc"] for r in rs]),
        }
        # confidence
        a["conf"] = {
            "act_conf_mean": _mean_sd([r["conf"]["act"]["conf_mean"] for r in rs]),
            "act_cov@0.9": _mean_sd([r["conf"]["act"]["cov@0.9"] for r in rs]),
            "act_err@0.9": _mean_sd([r["conf"]["act"]["err@0.9"] for r in rs if r["conf"]["act"]["err@0.9"] is not None]),
            "think_conf_mean": _mean_sd([r["conf"]["think"]["conf_mean"] for r in rs]),
            "think4_conf_mean": _mean_sd([r["conf"]["think4"]["conf_mean"] for r in rs]),
        }
        out["aggregate"][v] = a
    return out


def _merge_runs(inputs, out_path):
    merged = {}
    for f in inputs:
        rs = json.load(open(f, encoding="utf-8"))
        for r in rs:
            key = (r["variant"], int(r["H"]), int(r["seed"]))
            merged[key] = r
    runs = [merged[k] for k in sorted(merged, key=lambda k: (k[1], k[0], k[2]))]
    json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"merged {len(runs)} runs -> {out_path}")
    return runs


def _append_run(out_path, rec):
    runs = []
    if Path(out_path).exists():
        try:
            runs = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            runs = []
    runs = [r for r in runs if not (r["variant"] == rec["variant"] and int(r["H"]) == int(rec["H"]) and int(r["seed"]) == int(rec["seed"]))]
    runs.append(rec)
    runs.sort(key=lambda r: (int(r["H"]), r["variant"], int(r["seed"])))
    json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot", choices=["pilot", "final", "summary", "merge", "flops"])
    ap.add_argument("--variants", default="")
    ap.add_argument("--H", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--n_train", type=int, default=24000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--out", default="")
    ap.add_argument("--inputs", default="")
    ap.add_argument("--ckpt_prefix", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.stage == "pilot":
        out = args.out or str(HERE / "moe_multiexit_pilot_runs.json")
        variants = [v for v in (args.variants or "dense_het,moe1_het").split(",") if v]
        Hs = [int(x) for x in (args.H or "7,8").split(",")]
        seeds = [int(x) for x in (args.seeds or "0").split(",")]
        prefix = args.ckpt_prefix or "moe_me_ckpt_pilot"
    elif args.stage == "final":
        out = args.out or str(HERE / "moe_multiexit_runs.json")
        variants = [v for v in (args.variants or ",".join(FINAL_VARIANTS)).split(",") if v]
        Hs = [int(x) for x in (args.H or "8").split(",")]
        seeds = [int(x) for x in (args.seeds or "0,1,2").split(",")]
        prefix = args.ckpt_prefix or "moe_me_ckpt"
    elif args.stage == "flops":
        variants = [v for v in (args.variants or ",".join(FINAL_VARIANTS)).split(",") if v]
        Hs = [int(x) for x in (args.H or "8").split(",")]
        for v in variants:
            for H in Hs:
                r = measure_flops(v, H)
                print(f"[flops] {v} H{H}: " + " ".join(f"{k}={x/1e6:.1f}M" for k, x in r["flops_per_seq"].items()) + f" params={r['params']}")
        return
    elif args.stage == "merge":
        inputs = [x for x in args.inputs.split(",") if x]
        out = args.out or str(HERE / "moe_multiexit_runs.json")
        _merge_runs(inputs, out)
        return
    else:  # summary
        runs_path = args.out or str(HERE / "moe_multiexit_runs.json")
        runs = json.load(open(runs_path, encoding="utf-8"))
        H = int(args.H) if args.H else None
        summ = build_summary(runs, H=H)
        out2 = str(HERE / "moe_multiexit_summary.json")
        json.dump(summ, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"summary ({summ['n_runs']} runs, H={summ['H']}) -> {out2}")
        for v, a in summ["aggregate"].items():
            print(f"{v}: n={a['n_seeds']} params={a['params']} think {a['test_think']['mean']:.4f}±{a['test_think']['sd']:.4f} "
                  f"think4 {a['test_think4']['mean']:.4f} act {a['test_act']['mean']:.4f} speak {a['test_speak']['mean']:.4f} "
                  f"macro {a['test_macro']['mean']:.4f}±{a['test_macro']['sd']:.4f} gate_stop {a['gate']['test_stop']['mean']:.3f}")
        return

    # ---------------- training stages: pilot/final
    existing = []
    if Path(out).exists():
        try:
            existing = json.load(open(out, encoding="utf-8"))
        except Exception:
            existing = []
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v}")
        for H in Hs:
            for seed in seeds:
                done = [r for r in existing if r["variant"] == v and int(r["H"]) == H and int(r["seed"]) == seed]
                if done and not args.force:
                    print(f"[{v} H{H} s{seed}] skip existing ({len(done)})", flush=True)
                    continue
                ckpt_name = f"{prefix}_{v}_H{H}_s{seed}.pt" if args.stage == "pilot" else f"{prefix}_{v}_s{seed}.pt"
                print(f"=== {args.stage} {v} H={H} seed={seed} ===", flush=True)
                rec = train_run(v, H, seed, steps=args.steps, n_train=args.n_train, n_test=args.n_test,
                                n_val=args.n_val, bs=args.bs, lr=args.lr, lr_min=args.lr_min, warmup=args.warmup,
                                wd=args.wd, aux_w=args.aux_w, ckpt_name=ckpt_name,
                                quiet=args.quiet, tag=args.stage)
                existing = _append_run(out, rec)
    runs = existing
    if args.stage == "final":
        summ = build_summary(runs, H=(Hs[0] if len(Hs) == 1 else None))
        out2 = str(HERE / "moe_multiexit_summary.json")
        json.dump(summ, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"saved summary {out2} ({summ['n_runs']} runs)")
    print(f"done; runs file {out} ({len(runs)} records)")


if __name__ == "__main__":
    main()

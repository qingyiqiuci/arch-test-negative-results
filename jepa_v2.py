"""Experiment #6c: closing the explicit gaps of #6/#6b.

Three parts (run separately with --part, or all together):
  A. perceiver strength: a multi-layer perceiver-style compressor
     (multi-layer cross-attention + residual/LayerNorm + multi-head self-attn
     + FFN) trained supervised for exactly the same 3600-step budget as the
     original perceiver / learned block; c=6 and c=9; seeds 0,1,2.
  B. JEPA-style predictive pretraining v2:
       EMA target compressor (stop-grad) + multi-block span masking
       (2 non-overlapping blocks of 2-4 tokens among the 16 table tokens;
       query and SEP stay visible) + a deeper predictor (transformer over
       context latents + mask tokens). Pretrain 3000 steps (label-free),
       then supervised fine-tune 1800 steps (jepa_ft) or freeze the
       compressor and train only backbone/head (jepa_frozen).
     Controls: sup_short (1800), sup_long (3600, from part A), and
       sup_matched = supervised from scratch with the same measured total
       training matmul FLOPs as jepa_ft (FlopCounterMode, forward+backward).
  D. harder task: 3-hop table retrieval (v[v[v[q]]], same 18-token format,
     same 8 classes, chance 12.5%), testing whether the c=6 conclusion
     generalises beyond the 2-hop task.

The pre-registered hypotheses / criteria live at the top of jepa_v2.md and
were written before any formal (non-smoke) run. This file only implements
and smoke-tests the experiments; no AGI claims. Toy synthetic proxy.
"""
import argparse, copy, gc, json, math, os, random, sys, time
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from compression import CompressionModel, gen_data, eval_model, DEV

MASK = 9
VALUE_POS = [1, 3, 5, 7, 9, 11, 13, 15]
N_PAIRS = 8
TABLE = 2 * N_PAIRS          # 16 table tokens (key,value pairs)
L = TABLE + 2                # + query + SEP = 18
SEP = N_PAIRS                # 8
VOCAB = 10                   # 0..7 values/keys, 8 SEP, 9 MASK


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
class Tee:
    """print() to stdout and append the same text to a log file."""

    def __init__(self, path=None):
        self.f = open(path, "a", encoding="utf-8") if path else None

    def __call__(self, *args):
        s = " ".join(str(a) for a in args)
        print(s, flush=True)
        if self.f:
            self.f.write(s + "\n")
            self.f.flush()

    def close(self):
        if self.f:
            self.f.close()
            self.f = None


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_at(step, total, lr, lr_min, warmup=100):
    if step <= warmup:
        return lr * step / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------
def gen_data_hop(n, seed, hops=2, n_pairs=N_PAIRS, device=DEV):
    """k-hop table retrieval. hops=2 reproduces compression.gen_data exactly.

    x = [0,v0,1,v1,...,7,v7,q,SEP]; target = v[v[...v[q]]] (hops applications).
    """
    assert n_pairs == N_PAIRS, "only the 8-pair format is wired to vocab=10"
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, N_PAIRS, size=(n, N_PAIRS))
    x = np.empty((n, L), dtype=np.int64)
    for k in range(N_PAIRS):
        x[:, 2 * k] = k
        x[:, 2 * k + 1] = vals[:, k]
    q = rng.integers(0, N_PAIRS, size=n)
    x[:, TABLE] = q
    x[:, TABLE + 1] = SEP
    ar = np.arange(n)
    s = q.copy()
    for _ in range(hops):
        s = vals[ar, s]
    return (torch.tensor(x, dtype=torch.long, device=device),
            torch.tensor(s, dtype=torch.long, device=device))


def get_data(cfg, split="train", task="hop2"):
    n = cfg["n_train"] if split == "train" else cfg["n_test"]
    seed = 101 if split == "train" else 202
    if task == "hop2":
        return gen_data(n, seed=seed)
    if task == "hop3":
        return gen_data_hop(n, seed=seed, hops=3)
    raise ValueError(task)


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
class PerceiverBlock(nn.Module):
    """One Perceiver-style layer: cross-attn (latents -> tokens) + optional
    self-attn among latents + FFN, all pre-LN residual."""

    def __init__(self, d, n_heads, d_ff, self_attn=True, ffn=True):
        super().__init__()
        self.ln_cross = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.self_attn = self_attn
        if self_attn:
            self.ln_self = nn.LayerNorm(d)
            self.sa = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ffn = ffn
        if ffn:
            self.ln_ff = nn.LayerNorm(d)
            self.ff1 = nn.Linear(d, d_ff)
            self.ff2 = nn.Linear(d_ff, d)

    def forward(self, z, e):
        z = z + self.cross(self.ln_cross(z), e, e, need_weights=False)[0]
        if self.self_attn:
            h = self.ln_self(z)
            z = z + self.sa(h, h, h, need_weights=False)[0]
        if self.ffn:
            z = z + self.ff2(F.gelu(self.ff1(self.ln_ff(z))))
        return z


class StrongPerceiver(CompressionModel):
    """Multi-layer perceiver-style front-end.

    Same interface as CompressionModel: emb + pos_orig -> encode -> latents
    [B, M, d] -> pos_comp + CLS -> fixed 4-layer causal backbone -> head.
    """

    def __init__(self, vocab=VOCAB, d=128, n_layers=4, n_heads=4, d_ff=256,
                 c=6, L=L, mode="perceiver2", n_cross=2, d_ff_p=256,
                 self_attn=True, ffn=True, max_len=64):
        super().__init__(vocab=vocab, d=d, n_layers=n_layers, n_heads=n_heads,
                         d_ff=d_ff, c=c, mode="none", L=L, max_len=max_len)
        self.mode = mode
        self.n_cross = n_cross
        self.queries = nn.Parameter(torch.randn(self.M, d) * 0.02)
        self.layers = nn.ModuleList([
            PerceiverBlock(d, n_heads, d_ff_p, self_attn=self_attn, ffn=ffn)
            for _ in range(n_cross)])
        self.final_ln = nn.LayerNorm(d)

    def encode(self, idx):
        B, L_ = idx.shape
        e = self.emb(idx) + self.pos_orig(torch.arange(L_, device=idx.device))[None]
        z = self.queries.unsqueeze(0).expand(B, -1, -1)
        for blk in self.layers:
            z = blk(z, e)
        return self.final_ln(z)

    def forward(self, idx):
        return apply_backbone(self, self.encode(idx))


STRONG_MODES = {
    "perceiver2": dict(n_cross=2, self_attn=True, ffn=True),
    "perceiver2ns": dict(n_cross=2, self_attn=False, ffn=True),
    "perceiver3": dict(n_cross=3, self_attn=True, ffn=True),
}


def make_model(mode, c, cfg):
    kw = dict(vocab=VOCAB, d=cfg["d"], n_layers=cfg["n_layers"],
              n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], c=c)
    if mode in STRONG_MODES:
        return StrongPerceiver(mode=mode, d_ff_p=cfg.get("d_ff_p", 256),
                               **kw, **STRONG_MODES[mode]).to(DEV)
    return CompressionModel(mode=mode, **kw).to(DEV)


def apply_backbone(model, z):
    """z [B, M, d] -> logits [B, 8] (pos_comp + CLS + causal blocks + head)."""
    B = z.shape[0]
    z = z + model.pos_comp(torch.arange(model.M, device=z.device))[None]
    z = torch.cat([z, model.cls.expand(B, -1, -1)], dim=1)
    for blk in model.blocks:
        z = blk(z)
    return model.head(model.ln_f(z[:, -1]))


def encode_latents(model, idx):
    """Compressor only: idx [B, L] -> z [B, M, d] (before pos_comp/CLS)."""
    B, L_ = idx.shape
    if isinstance(model, StrongPerceiver):
        return model.encode(idx)
    e = model.emb(idx) + model.pos_orig(torch.arange(L_, device=idx.device))[None]
    if model.mode == "none":
        return e
    if model.mode == "avgpool":
        return e.reshape(B, model.M, model.c, model.d).mean(2)
    if model.mode == "learned":
        return model.fc(e.reshape(B, model.M, model.c * model.d))
    if model.mode == "perceiver":
        q = model.queries.unsqueeze(0).expand(B, -1, -1)
        z, _ = model.cross(q, e, e, need_weights=False)
        return model.cross_ln(z + q)
    raise ValueError(model.mode)


def _collect(objs):
    out = []
    for o in objs:
        if isinstance(o, nn.Parameter):
            out.append(o)
        else:
            out.extend(list(o.parameters()))
    return out


def compressor_parameters(model):
    """Parameters of the front-end only (everything upstream of pos_comp)."""
    if isinstance(model, StrongPerceiver):
        return _collect([model.emb, model.pos_orig, model.queries,
                         model.layers, model.final_ln])
    if model.mode == "perceiver":
        return _collect([model.emb, model.pos_orig, model.queries,
                         model.cross, model.cross_ln])
    if model.mode == "learned":
        return _collect([model.emb, model.pos_orig, model.fc])
    return _collect([model.emb, model.pos_orig])


# ---------------------------------------------------------------------------
# JEPA-v2 pieces
# ---------------------------------------------------------------------------
class PredBlock(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class DeepPredictor(nn.Module):
    """I-JEPA-style predictor: context latents + M learnable mask tokens go
    through a small transformer; the M mask-token outputs predict the EMA
    teacher latents at the same M positions. Deeper than #6b's 1-layer
    cross-attn + MLP predictor."""

    def __init__(self, d=128, M=3, n_heads=4, depth=2, d_ff=256):
        super().__init__()
        self.M = M
        self.mask_tokens = nn.Parameter(torch.randn(M, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(2 * M, d) * 0.02)
        self.blocks = nn.ModuleList([PredBlock(d, n_heads, d_ff) for _ in range(depth)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, d)

    def forward(self, z):
        B, M, D = z.shape
        ctx = z + self.pos[:M]
        mask = self.mask_tokens.unsqueeze(0).expand(B, -1, -1) + self.pos[M:]
        h = torch.cat([ctx, mask], dim=1)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln(h[:, M:]))


def make_mask_bank(mask_mode="span", n_blocks=2, block_min=2, block_max=4,
                   bank_size=512, seed=0):
    """Boolean [K, 16] bank of masks over the 16 table tokens (key/value slots).
    'span'   : n_blocks non-overlapping blocks of length in [block_min, block_max].
    'values4': original #6b-style: exactly 4 of the 8 value slots (all 70 combos).
    The query and SEP tokens (positions 16,17) are never masked."""
    rng = np.random.default_rng(seed + 777)
    if mask_mode == "values4":
        pats = []
        for comb in combinations(range(N_PAIRS), 4):
            p = np.zeros(TABLE, dtype=bool)
            for k in comb:
                p[VALUE_POS[k]] = True
            pats.append(p)
        return torch.tensor(np.stack(pats), dtype=torch.bool)
    if mask_mode != "span":
        raise ValueError(mask_mode)
    pats = []
    for _ in range(bank_size):
        p = np.zeros(TABLE, dtype=bool)
        chosen = []
        tries = 0
        while len(chosen) < n_blocks and tries < 500:
            tries += 1
            bl = int(rng.integers(block_min, block_max + 1))
            st = int(rng.integers(0, TABLE - bl + 1))
            if any(not (st + bl <= a or st >= b) for a, b in chosen):
                continue
            chosen.append((st, st + bl))
        assert len(chosen) == n_blocks, "could not place non-overlapping blocks"
        for a, b in chosen:
            p[a:b] = True
        pats.append(p)
    return torch.tensor(np.stack(pats), dtype=torch.bool)


def apply_mask_bank(x, bank_dev, g):
    """x [B,18]; bank_dev [K,16] bool on device. Returns masked x and pattern."""
    B = x.shape[0]
    idx = torch.randint(0, bank_dev.shape[0], (B,), generator=g, device=x.device)
    pat = bank_dev[idx]
    xm = x.clone()
    xm[:, :TABLE] = torch.where(pat, torch.full_like(xm[:, :TABLE], MASK), xm[:, :TABLE])
    return xm, pat


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_supervised_v2(cfg, model, steps, seed, Xtr, Ytr, freeze_compressor=False,
                        log=print, log_every=600, tag="", Xte=None, Yte=None,
                        eval_steps=None):
    if freeze_compressor:
        for p in compressor_parameters(model):
            p.requires_grad_(False)
    else:
        for p in model.parameters():
            p.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["wd"])
    N = Xtr.shape[0]
    g = torch.Generator(device=DEV)
    g.manual_seed(seed * 417 + 11)
    t0 = time.time()
    losses = []
    history = []
    eval_set = set(eval_steps or [])
    for step in range(1, steps + 1):
        lr = lr_at(step, steps, cfg["lr"], cfg["lr_min"], warmup=100)
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        logits = model(Xtr[bi])
        loss = F.cross_entropy(logits, Ytr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if Xte is not None and (step in eval_set or step == steps):
            model.eval()
            with torch.no_grad():
                logits = model(Xte).float().cpu()
                y = Yte.cpu()
                ev_loss = F.cross_entropy(logits, y).item()
                ev_acc = (logits.argmax(-1) == y).float().mean().item()
            model.train()
            history.append({"step": step, "acc": ev_acc, "loss": ev_loss})
        if step % log_every == 0 or step == 1 or step == steps:
            log(f"  [sup {tag}] step {step}/{steps} loss {np.mean(losses[-50:]):.4f} "
                f"elapsed {time.time() - t0:.1f}s")
    return {"final_train_loss": float(np.mean(losses[-50:])),
            "train_secs": time.time() - t0, "steps": steps,
            "trainable_params": sum(p.numel() for p in trainable),
            "eval_history": history}


def train_jepa_pre(cfg, model, predictor, tmodel, bank_dev, seed,
                   log=print, log_every=300, tag="", pre_steps=None):
    pre_steps = cfg["pre_steps"] if pre_steps is None else int(pre_steps)
    online = list(model.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(online, lr=cfg["pre_lr"], weight_decay=0.01)
    X, _ = get_data(cfg, "train", "hop2")
    N = X.shape[0]
    g = torch.Generator(device=DEV)
    g.manual_seed(seed * 911 + 5)
    t_ps = compressor_parameters(tmodel)
    m_ps = compressor_parameters(model)
    t0 = time.time()
    losses = []
    masked_fracs = []
    for step in range(1, pre_steps + 1):
        lr = lr_at(step, pre_steps, cfg["pre_lr"], cfg["lr_min"], warmup=100)
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        x = X[bi]
        xm, pat = apply_mask_bank(x, bank_dev, g)
        with torch.no_grad():
            zt = encode_latents(tmodel, x)
        zm = encode_latents(model, xm)
        pred = predictor(zm)
        loss = F.mse_loss(pred, zt.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online, 1.0)
        opt.step()
        with torch.no_grad():
            for pt, pm in zip(t_ps, m_ps):
                pt.data.mul_(cfg["ema"]).add_(pm.data, alpha=1.0 - cfg["ema"])
        losses.append(float(loss.detach().cpu()))
        masked_fracs.append(float(pat.float().mean().cpu()))
        if step % log_every == 0 or step == 1 or step == pre_steps:
            log(f"  [pre {tag}] step {step}/{pre_steps} mse {np.mean(losses[-50:]):.4f} "
                f"masked_tok {np.mean(masked_fracs[-50:]) * TABLE:.2f}/16 "
                f"elapsed {time.time() - t0:.1f}s")
    return {"pre_final_mse": float(np.mean(losses[-50:])),
            "pre_secs": time.time() - t0, "pre_steps": pre_steps,
            "pre_masked_tokens_mean": float(np.mean(masked_fracs) * TABLE)}


# ---------------------------------------------------------------------------
# FLOP measurement for training steps (used to build the FLOP-matched control)
# ---------------------------------------------------------------------------
def _flops_of(fn):
    fn()  # warmup outside the counter
    with FlopCounterMode(display=False) as fc:
        fn()
    return int(fc.get_total_flops())


def measure_train_flops(cfg, mode, c, kind, task="hop2", pred_depth=None,
                        mask_mode=None):
    """Measured training matmul FLOPs for one step at cfg['bs'].
    kind='sup': forward + backward of the full model + CE.
    kind='pre': EMA-target forward (no grad) + online forward + predictor
                forward + MSE backward (online compressor + predictor only).
    FlopCounterMode counts matmul/addmm/bmm and SDPA fwd/bwd; it does NOT count
    elementwise ops, LayerNorm, softmax, embedding lookups or CE."""
    set_seed(0)
    model = make_model(mode, c, cfg)
    Xtr, Ytr = get_data(cfg, "train", task)
    bi = torch.randperm(Xtr.shape[0], device=DEV)[:cfg["bs"]]
    x, y = Xtr[bi], Ytr[bi]
    if kind == "sup":
        model.train()

        def run():
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            model.zero_grad(set_to_none=True)
            loss.backward()

        return _flops_of(run)
    if kind == "pre":
        model.train()
        pd = cfg["pred_depth"] if pred_depth is None else int(pred_depth)
        mm = cfg["mask_mode"] if mask_mode is None else mask_mode
        predictor = DeepPredictor(d=cfg["d"], M=L // c, n_heads=cfg["n_heads"],
                                  depth=pd, d_ff=cfg["pred_dff"]).to(DEV)
        tmodel = copy.deepcopy(model)
        for p in tmodel.parameters():
            p.requires_grad_(False)
        tmodel.eval()
        bank_dev = make_mask_bank(mm, cfg["n_blocks"], cfg["block_min"],
                                  cfg["block_max"], cfg["bank_size"],
                                  cfg["mask_seed"]).to(DEV)
        g = torch.Generator(device=DEV)
        g.manual_seed(0)

        def run():
            xm, _ = apply_mask_bank(x, bank_dev, g)
            with torch.no_grad():
                zt = encode_latents(tmodel, x)
            zm = encode_latents(model, xm)
            pred = predictor(zm)
            loss = F.mse_loss(pred, zt.detach())
            model.zero_grad(set_to_none=True)
            predictor.zero_grad(set_to_none=True)
            loss.backward()

        return _flops_of(run)
    raise ValueError(kind)


_FLOP_CACHE = {}


def sup_step_flops(cfg, mode, c, task="hop2"):
    key = ("sup", mode, c, task)
    if key not in _FLOP_CACHE:
        _FLOP_CACHE[key] = measure_train_flops(cfg, mode, c, "sup", task=task)
    return _FLOP_CACHE[key]


def pre_step_flops(cfg, mode, c, pred_depth=None, mask_mode=None):
    key = ("pre", mode, c, pred_depth, mask_mode)
    if key not in _FLOP_CACHE:
        _FLOP_CACHE[key] = measure_train_flops(cfg, mode, c, "pre",
                                               pred_depth=pred_depth,
                                               mask_mode=mask_mode)
    return _FLOP_CACHE[key]


def compute_matched(cfg, mode, c, pred_depth=None, mask_mode=None):
    """sup_matched: supervised-from-scratch steps whose total training FLOPs
    equal pre_steps*F_pre + ft_steps*F_sup (the total of jepa_ft)."""
    fs = sup_step_flops(cfg, mode, c)
    fp = pre_step_flops(cfg, mode, c, pred_depth=pred_depth, mask_mode=mask_mode)
    total = cfg["pre_steps"] * fp + cfg["ft_steps"] * fs
    matched = int(round(total / fs))
    return {"sup_step_flops": fs, "pre_step_flops": fp,
            "jepa_ft_total_flops": total,
            "sup_matched_steps": matched,
            "sup_matched_total_flops": matched * fs}


# ---------------------------------------------------------------------------
# run wrappers
# ---------------------------------------------------------------------------
def ckpt_path(cfg, part, task, mode, c, cond, seed):
    d = cfg.get("ckpt_dir") or cfg["out_dir"]
    return os.path.join(d, f"jepa_v2_ckpt_{part}_{task}_{mode}_c{c}_{cond}_s{seed}.pt")


def save_ckpt(cfg, part, task, mode, c, cond, seed, model, n_params):
    if not cfg.get("save_ckpt", 1):
        return None
    p = ckpt_path(cfg, part, task, mode, c, cond, seed)
    torch.save({"state_dict": model.state_dict(), "part": part, "task": task,
                "mode": mode, "c": c, "cond": cond, "seed": seed,
                "n_params": n_params}, p)
    return p


@torch.no_grad()
def eval_nograd(model, X, Y):
    """No-grad evaluation (fixes compression.eval_model building a graph over
    the whole test set; that inflated the recorded peak memory)."""
    model.eval()
    logits = model(X).float().cpu()
    y = Y.cpu()
    return F.cross_entropy(logits, y).item(), (logits.argmax(-1) == y).float().mean().item()


def run_sup(cfg, part, task, mode, c, seed, steps, cond, log, log_every):
    set_seed(seed)
    Xtr, Ytr = get_data(cfg, "train", task)
    Xte, Yte = get_data(cfg, "test", task)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = make_model(mode, c, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    rs = train_supervised_v2(cfg, model, steps, seed, Xtr, Ytr,
                             freeze_compressor=False, log=log,
                             log_every=log_every,
                             tag=f"{mode} c{c} {cond} s{seed}",
                             Xte=Xte, Yte=Yte, eval_steps=cfg.get("eval_steps_list"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        train_peak = torch.cuda.max_memory_allocated() / 2 ** 20
    else:
        train_peak = 0.0
    loss, acc = eval_nograd(model, Xte, Yte)
    peak_after_eval = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0
    fs = sup_step_flops(cfg, mode, c, task=task)
    ck = save_ckpt(cfg, part, task, mode, c, cond, seed, model, n_params)
    log(f"[{part} {task} {mode} c{c} {cond} s{seed}] acc {acc:.4f} loss {loss:.4f} "
        f"params {n_params} secs {rs['train_secs']:.1f}")
    return {"part": part, "task": task, "mode": mode, "c": c, "M": L // c,
            "cond": cond, "seed": seed, "steps": steps, "n_params": n_params,
            "sup_step_flops": fs, "total_train_flops": steps * fs,
            "test_loss": loss, "test_acc": acc,
            "train_peak_mem_mb": train_peak, "peak_mem_mb": peak_after_eval,
            "ckpt": ck, **rs}


def run_jepa(cfg, mode, c, seed, cond, log, log_every):
    task = "hop2"
    set_seed(seed)
    Xtr, Ytr = get_data(cfg, "train", task)
    Xte, Yte = get_data(cfg, "test", task)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = make_model(mode, c, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    # per-condition overrides for the Round-25 attribution ablations
    mask_mode = "values4" if cond == "jepa_values4_ft" else cfg["mask_mode"]
    pred_depth = 1 if cond == "jepa_pred1_ft" else cfg["pred_depth"]
    pre_steps = cfg.get("pre_short", 1500) if cond == "jepa_pre1500_ft" else cfg["pre_steps"]
    predictor = DeepPredictor(d=cfg["d"], M=L // c, n_heads=cfg["n_heads"],
                              depth=pred_depth, d_ff=cfg["pred_dff"]).to(DEV)
    pred_params = sum(p.numel() for p in predictor.parameters())
    tmodel = copy.deepcopy(model)
    for p in tmodel.parameters():
        p.requires_grad_(False)
    bank_dev = make_mask_bank(mask_mode, cfg["n_blocks"], cfg["block_min"],
                              cfg["block_max"], cfg["bank_size"],
                              cfg["mask_seed"]).to(DEV)
    pre = train_jepa_pre(cfg, model, predictor, tmodel, bank_dev, seed, log=log,
                         log_every=log_every, tag=f"{mode} c{c} {cond} s{seed}",
                         pre_steps=pre_steps)
    pre_peak = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0
    freeze = cond == "jepa_frozen"
    ft = train_supervised_v2(cfg, model, cfg["ft_steps"], seed, Xtr, Ytr,
                             freeze_compressor=freeze, log=log,
                             log_every=log_every,
                             tag=f"{mode} c{c} {cond} s{seed}",
                             Xte=Xte, Yte=Yte, eval_steps=cfg.get("eval_steps_list"))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        train_peak = torch.cuda.max_memory_allocated() / 2 ** 20
    else:
        train_peak = 0.0
    loss, acc = eval_nograd(model, Xte, Yte)
    peak_after_eval = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0
    fs = sup_step_flops(cfg, mode, c)
    fp = pre_step_flops(cfg, mode, c, pred_depth=pred_depth, mask_mode=mask_mode)
    total_flops = pre_steps * fp + cfg["ft_steps"] * fs
    ck = save_ckpt(cfg, "jepa", task, mode, c, cond, seed, model, n_params)
    log(f"[jepa {mode} c{c} {cond} s{seed}] acc {acc:.4f} loss {loss:.4f} "
        f"pre_mse {pre['pre_final_mse']:.4f} params {n_params}+{pred_params} "
        f"secs {pre['pre_secs'] + ft['train_secs']:.1f}")
    return {"part": "jepa", "task": task, "mode": mode, "c": c, "M": L // c,
            "cond": cond, "seed": seed,
            "pre_steps": pre_steps, "ft_steps": cfg["ft_steps"],
            "total_steps": pre_steps + cfg["ft_steps"],
            "mask_mode": mask_mode, "n_blocks": cfg["n_blocks"],
            "block_min": cfg["block_min"], "block_max": cfg["block_max"],
            "pred_depth": pred_depth, "pred_dff": cfg["pred_dff"],
            "ema": cfg["ema"], "n_params": n_params,
            "predictor_params": pred_params,
            "trainable_params": ft["trainable_params"],
            "sup_step_flops": fs, "pre_step_flops": fp,
            "total_train_flops": total_flops,
            "pre_final_mse": pre["pre_final_mse"],
            "pre_secs": pre["pre_secs"], "ft_secs": ft["train_secs"],
            "train_secs": pre["pre_secs"] + ft["train_secs"],
            "pre_masked_tokens_mean": pre["pre_masked_tokens_mean"],
            "ft_final_train_loss": ft["final_train_loss"],
            "ft_eval_history": ft["eval_history"],
            "test_loss": loss, "test_acc": acc,
            "pre_peak_mem_mb": pre_peak, "train_peak_mem_mb": train_peak,
            "peak_mem_mb": peak_after_eval,
            "ckpt": ck}


# ---------------------------------------------------------------------------
# self-test (cheap; run in --smoke)
# ---------------------------------------------------------------------------
def selftest(cfg, log=print):
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        log(f"[selftest] {'PASS' if cond else 'FAIL'} {name} {detail}")

    # 1) data: hop2 generator == compression.gen_data; hop3 differs
    X2, Y2 = gen_data_hop(256, 101, hops=2)
    Xr, Yr = gen_data(256, 101)
    check("hop2_data_equal", torch.equal(X2, Xr) and torch.equal(Y2, Yr))
    X3, Y3 = gen_data_hop(256, 101, hops=3)
    check("hop3_data_differs", torch.equal(X3, Xr) and not torch.equal(Y3, Yr),
          f"hop3_acc_vs_hop2={(Y3 == Y2).float().mean().item():.3f}")
    # hop3 is a different function of the same table: agreement with hop2 is
    # only ~0.29, and no single constant class solves it (majority < 35%).
    y3 = Y3.cpu().numpy()
    maj = float(np.bincount(y3, minlength=8).max() / len(y3))
    check("hop3_not_trivial", (Y3 == Y2).float().mean().item() < 0.40 and maj < 0.35,
          f"agree_with_hop2={(Y3 == Y2).float().mean().item():.3f} majority={maj:.3f}")
    # manual check of hop3 semantics on one row
    x = X3[0].cpu().numpy()
    vals = x[1:16:2]
    q = x[16]
    s = q
    for _ in range(3):
        s = vals[s]
    check("hop3_semantics", int(s) == int(Y3[0].item()))

    # 2) old modes: our encode_latents + apply_backbone == CompressionModel.forward
    for mode in ("none", "avgpool", "learned", "perceiver"):
        for c in (6, 9) if mode in ("avgpool", "learned", "perceiver") else (1,):
            torch.manual_seed(7)
            m = CompressionModel(vocab=VOCAB, d=cfg["d"], n_layers=cfg["n_layers"],
                                 n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], c=c, mode=mode).to(DEV)
            m.eval()
            with torch.no_grad():
                a = m(X2[:16])
                b = apply_backbone(m, encode_latents(m, X2[:16]))
            check(f"equiv_{mode}_c{c}", torch.allclose(a, b, atol=1e-5),
                  f"maxdiff={(a - b).abs().max().item():.2e}")
            del m
    # 3) strong perceiver forward shapes / param groups
    for mode in ("perceiver2", "perceiver3"):
        for c in (6, 9):
            torch.manual_seed(7)
            m = make_model(mode, c, cfg)
            m.eval()
            with torch.no_grad():
                z = encode_latents(m, X2[:8])
                out = m(X2[:8])
            check(f"{mode}_c{c}_shapes", tuple(z.shape) == (8, L // c, cfg["d"]) and
                  tuple(out.shape) == (8, 8), f"z={tuple(z.shape)} out={tuple(out.shape)}")
            cp = sum(p.numel() for p in compressor_parameters(m))
            tp = sum(p.numel() for p in m.parameters())
            check(f"{mode}_c{c}_compressor_subset", cp < tp and cp > 0,
                  f"front_params={cp} total={tp}")
            del m
    # 4) mask banks
    for mm in ("span", "values4"):
        bank = make_mask_bank(mm, cfg["n_blocks"], cfg["block_min"], cfg["block_max"],
                              cfg["bank_size"], cfg["mask_seed"])
        counts = bank.sum(1)
        check(f"mask_{mm}_table_only", bool((bank[:, TABLE:] == 0).all()))
        if mm == "values4":
            check("mask_values4_count", bool((counts == 4).all()) and bank.shape[0] == 70,
                  f"K={bank.shape[0]} counts {counts.unique().tolist()}")
            check("mask_values4_value_slots",
                  bool((bank[:, [0, 2, 4, 6, 8, 10, 12, 14]] == 0).all()))
        else:
            check("mask_span_count", bool((counts >= 2 * cfg["block_min"]).all() and
                                          (counts <= 2 * cfg["block_max"]).all()),
                  f"K={bank.shape[0]} counts {int(counts.min())}-{int(counts.max())} mean {counts.float().mean():.2f}")
    # 5) masking leaves q & SEP untouched and changes exactly pat positions
    bank_dev = make_mask_bank("span", 2, 2, 4, 64, 0).to(DEV)
    g = torch.Generator(device=DEV)
    g.manual_seed(1)
    xm, pat = apply_mask_bank(X2[:32], bank_dev, g)
    check("mask_q_sep_untouched", torch.equal(xm[:, TABLE:], X2[:32, TABLE:]))
    check("mask_values_replaced", bool((xm[:, :TABLE][pat] == MASK).all()) and
          bool((xm[:, :TABLE][~pat] == X2[:32, :TABLE][~pat]).all()))
    # 6) predictor shape
    p = DeepPredictor(d=cfg["d"], M=3, n_heads=cfg["n_heads"],
                      depth=cfg["pred_depth"], d_ff=cfg["pred_dff"]).to(DEV)
    with torch.no_grad():
        y = p(torch.randn(4, 3, cfg["d"], device=DEV))
    check("predictor_shape", tuple(y.shape) == (4, 3, cfg["d"]))
    log(f"[selftest] overall {'PASS' if ok else 'FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def _stats(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return None, None
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, sd


def aggregate(runs, tag):
    groups = {}
    for r in runs:
        if r.get("tag") != tag:
            continue
        key = f"{r['part']}|{r['task']}|{r['mode']}|c{r['c']}|{r['cond']}"
        groups.setdefault(key, []).append(r)
    agg = {}
    for key, rs in sorted(groups.items()):
        r0 = rs[0]
        a = {"part": r0["part"], "task": r0["task"], "mode": r0["mode"],
             "c": r0["c"], "M": r0["M"], "cond": r0["cond"],
             "n_seeds": len(rs), "seeds": [x["seed"] for x in rs],
             "params": r0["n_params"]}
        for f in ("test_acc", "test_loss", "train_secs", "peak_mem_mb",
                  "train_peak_mem_mb", "pre_peak_mem_mb",
                  "pre_final_mse", "total_train_flops", "steps", "total_steps",
                  "pre_steps", "ft_steps", "sup_matched_steps", "pre_masked_tokens_mean"):
            vals = [x[f] for x in rs if f in x]
            if vals:
                m, sd = _stats(vals)
                a[f + "_mean"] = m
                a[f + "_sd"] = sd
        a["acc_per_seed"] = [round(float(x["test_acc"]), 4) for x in rs]
        agg[key] = a
    return agg


def write_summary(cfg, tag, log):
    runs = load_runs(cfg["out"])
    agg = aggregate(runs, tag)
    out = {"tag": tag, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {k: v for k, v in cfg.items() if k not in ("log",)},
           "n_runs": sum(1 for r in runs if r.get("tag") == tag), "aggregate": agg}
    _dump_json(cfg["summary_out"], out, indent=1)
    log(f"saved {cfg['summary_out']} ({len(agg)} groups, {out['n_runs']} runs)")
    for k, a in agg.items():
        log(f"{k}: n={a['n_seeds']} acc {a['test_acc_mean']:.4f}±{a['test_acc_sd']:.4f} "
            f"loss {a['test_loss_mean']:.4f} params {a['params']}")
    return out


def load_runs(path):
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _dump_json(path, obj, indent=None):
    """Write JSON atomically (tmp + os.replace) so a crash cannot truncate results."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["perceiver", "jepa", "hard", "all"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--settings", default="")
    ap.add_argument("--steps", type=int, default=3600)
    ap.add_argument("--pre_steps", type=int, default=3000)
    ap.add_argument("--pre_short", type=int, default=1500)
    ap.add_argument("--ft_steps", type=int, default=1800)
    ap.add_argument("--sup_short", type=int, default=1800)
    ap.add_argument("--jepa_conds", default="sup_short,sup_matched,jepa_ft,jepa_frozen")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--pre_lr", type=float, default=1.2e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--d_ff_p", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=30000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--mask_mode", default="span")
    ap.add_argument("--n_blocks", type=int, default=2)
    ap.add_argument("--block_min", type=int, default=2)
    ap.add_argument("--block_max", type=int, default=4)
    ap.add_argument("--bank_size", type=int, default=512)
    ap.add_argument("--mask_seed", type=int, default=0)
    ap.add_argument("--pred_depth", type=int, default=2)
    ap.add_argument("--pred_dff", type=int, default=256)
    ap.add_argument("--log_every", type=int, default=600)
    ap.add_argument("--eval_steps", default="300,600,900,1200,1500,1800,2100,2400,2700,3000,3600,4200,4800,5400")
    ap.add_argument("--out", default=os.path.join(HERE, "jepa_v2_runs.json"))
    ap.add_argument("--summary_out", default=os.path.join(HERE, "jepa_v2_summary.json"))
    ap.add_argument("--log", default="")
    ap.add_argument("--tag", default="jepa_v2")
    ap.add_argument("--save_ckpt", type=int, default=1)
    ap.add_argument("--ckpt_dir", default="")
    ap.add_argument("--no_selftest", action="store_true")
    args = ap.parse_args()
    cfg = vars(args).copy()
    cfg["out_dir"] = HERE
    cfg["eval_steps_list"] = [int(x) for x in cfg["eval_steps"].split(",") if x]
    DEFAULT_SETTINGS = {
        "perceiver": "perceiver:6,perceiver:9,perceiver2:6,perceiver2:9,learned:6,learned:9",
        "jepa": "perceiver2:6,perceiver2:9",
        "hard": "none:1,learned:6,perceiver2:6",
    }
    SMOKE_SETTINGS = {
        "perceiver": "perceiver:6,perceiver2:6,perceiver2:9,learned:6",
        "jepa": "perceiver2:6",
        "hard": "none:1,learned:6,perceiver2:6",
    }
    if args.smoke:
        cfg.update(seeds="0", steps=4, pre_steps=4, ft_steps=4, sup_short=4,
                   n_train=1024, n_test=128, log_every=1, tag="jepa_v2_smoke",
                   out=os.path.join(HERE, "jepa_v2_smoke_runs.json"),
                   summary_out=os.path.join(HERE, "jepa_v2_smoke_summary.json"),
                   log=os.path.join(HERE, "jepa_v2_smoke.log"),
                   ckpt_dir=os.path.join(HERE, "jepa_v2_smoke_ckpt"))
        if not args.settings:
            cfg["settings"] = SMOKE_SETTINGS.get(args.part, "")
    if not cfg["log"]:
        cfg["log"] = os.path.join(HERE, "jepa_v2.log")
    os.makedirs(cfg.get("ckpt_dir") or cfg["out_dir"], exist_ok=True)
    log = Tee(cfg["log"])
    log(f"\n===== jepa_v2.py start {time.strftime('%Y-%m-%d %H:%M:%S')} part={args.part} "
        f"smoke={args.smoke} torch={torch.__version__} dev={DEV} =====")
    if args.part != "all":
        cfg["settings"] = cfg["settings"] or DEFAULT_SETTINGS[args.part]
    seeds = [int(s) for s in cfg["seeds"].split(",")]
    parts = ["perceiver", "jepa", "hard"] if args.part == "all" else [args.part]

    if not args.no_selftest:
        ok = selftest(cfg, log)
        if not ok:
            log("SELFTEST FAILED; aborting")
            log.close()
            sys.exit(2)

    runs = load_runs(cfg["out"])

    def already(part, task, mode, c, cond, seed):
        return any(x.get("tag") == cfg["tag"] and x.get("part") == part and
                   x.get("task") == task and x.get("mode") == mode and x.get("c") == c and
                   x.get("cond") == cond and x.get("seed") == seed for x in runs)

    def save(rec):
        nonlocal runs
        runs = [x for x in runs if not (x.get("tag") == cfg["tag"] and
                                        x.get("part") == rec["part"] and
                                        x.get("task") == rec["task"] and
                                        x.get("mode") == rec["mode"] and
                                        x.get("c") == rec["c"] and
                                        x.get("cond") == rec["cond"] and
                                        x.get("seed") == rec["seed"])]
        runs.append(rec)
        _dump_json(cfg["out"], runs)

    for part in parts:
        part_settings = cfg["settings"]
        if args.part == "all" and not args.settings:
            part_settings = SMOKE_SETTINGS[part] if args.smoke else DEFAULT_SETTINGS[part]
        if part == "perceiver":
            settings = [(s.split(":")[0], int(s.split(":")[1])) for s in part_settings.split(",")]
            for mode, c in settings:
                for seed in seeds:
                    if already("perceiver", "hop2", mode, c, "sup_long", seed):
                        log(f"skip existing perceiver {mode} c{c} s{seed}")
                        continue
                    rec = run_sup(cfg, "perceiver", "hop2", mode, c, seed,
                                  cfg["steps"], "sup_long", log, cfg["log_every"])
                    rec["tag"] = cfg["tag"]
                    save(rec)
                    write_summary(cfg, cfg["tag"], log)
        elif part == "jepa":
            settings = [(s.split(":")[0], int(s.split(":")[1])) for s in part_settings.split(",")]
            conds = [s for s in cfg["jepa_conds"].split(",") if s]
            for mode, c in settings:
                for cond in conds:
                    if cond == "sup_long":
                        log("note: sup_long for this mode/c comes from --part perceiver (same 3600-step run)")
                        continue
                    for seed in seeds:
                        if already("jepa", "hop2", mode, c, cond, seed):
                            log(f"skip existing jepa {mode} c{c} {cond} s{seed}")
                            continue
                        if cond == "sup_matched":
                            fl = compute_matched(cfg, mode, c)
                            rec = run_sup(cfg, "jepa", "hop2", mode, c, seed,
                                          fl["sup_matched_steps"], "sup_matched",
                                          log, cfg["log_every"])
                            rec.update(fl)
                        elif cond == "sup_short":
                            rec = run_sup(cfg, "jepa", "hop2", mode, c, seed,
                                          cfg["sup_short"], "sup_short",
                                          log, cfg["log_every"])
                        elif cond in ("jepa_ft", "jepa_frozen"):
                            fl = compute_matched(cfg, mode, c)
                            rec = run_jepa(cfg, mode, c, seed, cond, log, cfg["log_every"])
                            rec.update(fl)
                        elif cond in ("jepa_values4_ft", "jepa_pred1_ft", "jepa_pre1500_ft"):
                            # Round-25 attribution ablations: mask / predictor depth / pre steps.
                            # run_jepa records their own (different) total_train_flops.
                            rec = run_jepa(cfg, mode, c, seed, cond, log, cfg["log_every"])
                        else:
                            raise ValueError(cond)
                        rec["tag"] = cfg["tag"]
                        save(rec)
                        write_summary(cfg, cfg["tag"], log)
        elif part == "hard":
            settings = [(s.split(":")[0], int(s.split(":")[1])) for s in part_settings.split(",")]
            for mode, c in settings:
                for seed in seeds:
                    if already("hard", "hop3", mode, c, "sup_long", seed):
                        log(f"skip existing hard {mode} c{c} s{seed}")
                        continue
                    rec = run_sup(cfg, "hard", "hop3", mode, c, seed,
                                  cfg["steps"], "sup_long", log, cfg["log_every"])
                    rec["tag"] = cfg["tag"]
                    save(rec)
                    write_summary(cfg, cfg["tag"], log)

    out = write_summary(cfg, cfg["tag"], log)
    log(f"===== jepa_v2.py done {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    log.close()


if __name__ == "__main__":
    main()

"""Shared library for tiny_more_* (GAP 3-12 / 3-13 / 3-14 tiny follow-ups).

Only additive: imports existing TinyLM / gen_tracking / lr_at from latent_vs_cot
and replaces nothing in the existing scripts. Adds:
  - TinyLMDirect: v1 read directly from the prompt's last hidden state (T-1
    feedback steps instead of T); pure latent feedback otherwise.
  - generic train/eval loops (train-in + test, multiple targets),
  - analytic KV-cache FLOPs for token / latent-old / latent-direct at tiny and
    Qwen2.5-0.5B reference scale,
  - measured ops FLOPs (torch FlopCounterMode) and CUDA-event timing helpers.
"""
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import DEV, TinyLM, gen_tracking, lr_at  # noqa: E402


# ------------------------------------------------------------------------- direct-read model
class TinyLMDirect(TinyLM):
    """v1 is read from the prompt's last hidden state; T-1 feedback steps."""

    def latent_forward(self, prompt):
        B, Lp = prompt.shape
        arp = torch.arange(Lp, device=prompt.device)
        prompt_e = self.embed(prompt) + self.pos(arp)[None]
        hp = self._run(prompt_e)
        h = hp[:, -1]
        logits_all, h_all = [self.head(h)], [h]
        seq = [prompt_e]
        for i in range(self.T - 1):
            pos_i = torch.tensor([Lp + i], device=prompt.device)
            step_i = torch.tensor([i], device=prompt.device)
            x_i = self.proj(h) + self.pos(pos_i)[0] + self.step_emb(step_i)[0]
            seq.append(x_i[:, None, :])
            e = torch.cat(seq, dim=1)
            ht = self._run(e)[:, -1]
            logits_all.append(self.head(ht))
            h_all.append(ht)
            h = ht
        return torch.stack(logits_all, 1), torch.stack(h_all, 1)


def make_model(args, latent, direct=False, device=DEV):
    cls = TinyLMDirect if direct else TinyLM
    m = cls(args.vocab, args.out_vocab, args.d, args.n_layers, args.n_heads, args.d_ff,
            max_len=args.max_len, T=args.T, latent=latent)
    return m.to(device)


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


# ------------------------------------------------------------------------- stats / misc
def stat(vals):
    vals = [float(v) for v in vals]
    n = len(vals)
    mean = sum(vals) / n if n else None
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else 0.0
    return {"mean": mean, "sd": sd, "per_seed": vals, "n": n}


def cuda_mem():
    if torch.cuda.is_available():
        return {"allocated_mb": round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                "reserved_mb": round(torch.cuda.memory_reserved() / 2 ** 20, 1),
                "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)}
    return {}


# ------------------------------------------------------------------------- token model train / eval
def train_token_model(model, P, C, args, seed, log_prefix="token", log_every=500):
    set_seed(seed)
    N = P.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.steps, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), device=DEV)
        p = P[bi]; c = C[bi]
        idx = torch.cat([p, c[:, :-1]], dim=1)
        h = model.token_forward(idx, p.shape[1])
        logits = model.head(h[:, p.shape[1] - 1:])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % log_every == 0 or step == 1:
            print(f"[{log_prefix} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    return {"train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:]))}


@torch.no_grad()
def generate_token_chunked(model, P, T, Lp, bs=1500):
    model.eval()
    outs = []
    for i in range(0, P.shape[0], bs):
        outs.append(model.token_generate(P[i:i + bs], T, Lp))
    return torch.cat(outs, 0)


def token_pred_metrics(pred, gold, al):
    """pred/gold [B,T] on CPU or GPU. answer exact = last al tokens all match."""
    pred = pred.cpu(); gold = gold.cpu()
    T = pred.shape[1]
    ans_exact = (pred[:, -al:] == gold[:, -al:]).all(1).float().mean().item()
    ans_digit = (pred[:, -al:] == gold[:, -al:]).float().mean().item()
    inter = (pred[:, :-al] == gold[:, :-al]).float().mean().item() if T - al > 0 else None
    full = (pred == gold).all(1).float().mean().item()
    tok = (pred == gold).float().mean().item()
    return {"answer_acc": ans_exact, "answer_exact_acc": ans_exact, "answer_digit_acc": ans_digit,
            "intermediate_token_acc": inter, "full_chain_exact_acc": full, "token_acc": tok}


@torch.no_grad()
def eval_token_model(model, P, C, al, bs=1500):
    model.eval()
    T = C.shape[1]
    t0 = time.time()
    pred = generate_token_chunked(model, P, T, P.shape[1], bs=bs)
    sec = time.time() - t0
    res = token_pred_metrics(pred, C, al)
    res["eval_seconds"] = sec
    res["generated_examples"] = pred[:5].tolist()
    res["gold_examples"] = C[:5].cpu().tolist()
    # teacher-forced diagnostic
    with torch.no_grad():
        h = model.token_forward(torch.cat([P, C[:, :-1]], 1), P.shape[1])
        tf = model.head(h[:, P.shape[1] - 1:])
        res["teacher_forced_token_acc"] = (tf.argmax(-1) == C).float().mean().item()
    return res


# ------------------------------------------------------------------------- latent model train / eval
def train_latent_model(model, P, Ctarget, args, seed, al, distill_w, log_prefix="latent", log_every=500):
    set_seed(seed)
    N = P.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.steps, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), device=DEV)
        p = P[bi]; c = Ctarget[bi]
        logits, _ = model.latent_forward(p)
        ce_final = F.cross_entropy(logits[:, -al:].reshape(-1, logits.shape[-1]), c[:, -al:].reshape(-1))
        loss = ce_final
        if distill_w > 0 and al < logits.shape[1]:
            ce_steps = F.cross_entropy(logits[:, :-al].reshape(-1, logits.shape[-1]), c[:, :-al].reshape(-1))
            loss = loss + distill_w * ce_steps
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % log_every == 0 or step == 1:
            print(f"[{log_prefix} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    return {"train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:]))}


@torch.no_grad()
def eval_latent_model(model, P, C, al, bs=256):
    """logit-lens predictions at every step vs gold C (for noise/selfgen C = gold eval chain)."""
    model.eval()
    T = C.shape[1]
    t0 = time.time()
    preds, hits, nlls = [], [], []
    for i in range(0, P.shape[0], bs):
        p = P[i:i + bs]; c = C[i:i + bs]
        logits, _ = model.latent_forward(p)
        preds.append(logits.argmax(-1).cpu())
        hits.append((logits.argmax(-1) == c).float().cpu())
        nlls.append(F.cross_entropy(logits[:, -al:].reshape(-1, logits.shape[-1]), c[:, -al:].reshape(-1), reduction="none").cpu())
    pred = torch.cat(preds, 0); gold = C.cpu(); hit = torch.cat(hits, 0)
    res = token_pred_metrics(pred, gold, al)
    res["answer_nll"] = float(torch.cat(nlls).mean())
    res["per_step_acc_vs_gold"] = hit.mean(0).tolist()
    res["state_step_acc_mean"] = float(hit[:, :-al].mean().item()) if T - al > 0 else 0.0
    res["eval_seconds"] = time.time() - t0
    return res


# ------------------------------------------------------------------------- analytic FLOPs
QWEN = {"tok": 29.81888e6, "head": 272.269312e6, "proj": 2 * 896 * 896}


def analytic_flops(d, n_layers, d_ff, head_vocab, Lp, T):
    """KV-cache inference FLOPs (analytic). token / latent-old / latent-direct."""
    per_layer = 2 * (4 * d * d + 2 * d * d_ff)
    bb = per_layer * n_layers
    head = 2 * d * head_vocab
    proj = 2 * d * d
    token = Lp * bb + head + (T - 1) * (bb + proj + head)
    old = Lp * bb + T * (bb + proj) + head
    direct = Lp * bb + T * head + (T - 1) * (bb + proj)
    tiny = {"token_cot": float(token), "latent_old": float(old), "latent_direct": float(direct),
            "old_over_token": old / token, "direct_over_token": direct / token,
            "old_saving_pct": 100 * (1 - old / token), "direct_saving_pct": 100 * (1 - direct / token),
            "direct_over_old": direct / old, "direct_saving_vs_old_pct": 100 * (1 - direct / old),
            "head_share_token": (1 + T) * head / token, "prompt_tokens": int(Lp), "chain_tokens": int(T),
            "per_layer_MFLOPs": per_layer / 1e6, "head_MFLOPs": head / 1e6, "proj_MFLOPs": proj / 1e6}
    qref = {}
    for qlp in sorted(set([16, 50, int(Lp)])):
        t_ = qlp * QWEN["tok"] + QWEN["head"] + (T - 1) * (QWEN["tok"] + QWEN["proj"] + QWEN["head"])
        o_ = qlp * QWEN["tok"] + T * (QWEN["tok"] + QWEN["proj"]) + QWEN["head"]
        d_ = qlp * QWEN["tok"] + T * QWEN["head"] + (T - 1) * (QWEN["tok"] + QWEN["proj"])
        qref[f"Lp={qlp}"] = {"token_GFLOPs": t_ / 1e9, "latent_old_GFLOPs": o_ / 1e9, "latent_direct_GFLOPs": d_ / 1e9,
                             "old_over_token": o_ / t_, "direct_over_token": d_ / t_,
                             "old_saving_pct": 100 * (1 - o_ / t_), "direct_saving_pct": 100 * (1 - d_ / t_),
                             "direct_over_old": d_ / o_}
    return {"tiny_actual": tiny, "qwen_ref": qref}


# ------------------------------------------------------------------------- measured FLOPs / timing
@torch.no_grad()
def measure_ops_flops(kind, model, P):
    """FlopCounterMode over the reference (uncached, full-prefix recompute) forward."""
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    T = model.T
    Lp = P.shape[1]
    with FlopCounterMode(display=False) as fc:
        if kind == "token":
            model.token_generate(P, T, Lp)
        else:
            model.latent_forward(P)
    return int(fc.get_total_flops())


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_time_once(fn):
    if not torch.cuda.is_available():
        t0 = time.perf_counter(); fn(); return (time.perf_counter() - t0) * 1000.0
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record(); fn(); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)


def aggregate_condition(per_seed_flat, keys):
    """per_seed_flat: list of flat dicts (one per seed); returns {key: stat}."""
    out = {}
    for k in keys:
        vals = [d[k] for d in per_seed_flat if d.get(k) is not None]
        if vals:
            out[k] = stat(vals)
    return out


def fmt_stat(s, nd=4):
    if s is None:
        return "n/a"
    return f"{s['mean']:.{nd}f}±{s['sd']:.{nd}f}"


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

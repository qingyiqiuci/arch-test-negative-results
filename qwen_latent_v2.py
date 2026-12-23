"""Experiment #3d: cheap PURE-LATENT new interfaces for Qwen2.5-0.5B + MAWPS CoT.

Preregistered in arch_test/qwen_latent_v2.md (written before any GPU run of this round).
Inference-time feedback contains NO token embedding / argmax anchor: the only vectors fed as
inputs_embeds are produced by the latent projector(s) from hidden states and previously fed
continuous vectors.  W (token embeddings) is used only for training targets, P_rev's
prompt-last-token `prev` initialisation, the optional EMA `vocabmean` initial state, and metrics.

Methods (all reuse run_proj's rollout semantics; verified by --method parity against the saved
single-P generations):
  parity   : single P_s0/s1/s2 on the first K rows of T30/T120 must reproduce saved gen_ids.
  ensemble : e = mean(P_s0(h), P_s1(h), P_s2(h))                         (zero training)
  ema      : e_t = (1-beta) P_s(h_t) + beta e_{t-1}; init in {zero, vocabmean}
             (3 seeds: each P_s rolled out separately; beta in {0.25, 0.5})
  ema_ens  : same EMA readout with P = mean(P_s0, P_s1, P_s2)          (exploratory)
  prev     : P_rev(h_j, prev_j) -> next input embedding; prev_0 = embedding of last prompt
             token, prev_{j+1} = the actually-fed bf16(e_j) (fp32). 3 seeds; arch concat
             (primary) and optional residp (P_s + zero-init delta, exploratory).
  smoke    : CPU-only tests (no Qwen model, no CUDA kernels): real projector checkpoint load,
             selection/prev alignment, tiny P_rev training, fake-LM rollout recurrence checks,
             threshold/gate checks.

Outputs: arch_test/qwen_latent_v2_<...>.json + .log (always both).
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import Proj, build_train_rows, extract_pairs

# --------------------------------------------------------------------------- preregistered thresholds
OLD_BEST_T30 = 17.0       # previous best pure-latent single P (seed 0), 30-row T30
TOKEN_T30 = 25.0          # token feedback on T30
OLD_T120 = 67.0           # previous pure-P, all 3 seeds, 120-row T120
CLEAR_T120 = 77.0         # "clearly > 67/120": one-sided binomial p ~= 0.0395 vs 67/120
TOKEN_T120 = 85.0         # token feedback on T120
PREV_T120_GATE_T30 = 15.0  # P_rev exception: T30 mean >= 15.0 (within 2/30 of 17) -> T120

NO_TOKEN_ANCHOR = {
    "pure_latent": True,
    "token_or_argmax_embedding_fed": False,
    "softmax_embedding_fed": False,
    "gold_token_feedback": False,
    "allowed_W_uses": [
        "training targets: gold next-token embedding",
        "P_rev prev: embedding of last prompt token at j=0; gold previous-token embedding in training",
        "EMA optional vocabmean initial state: mean of the full vocabulary embedding matrix",
        "metrics/diagnostics (argmax embedding norm, cosines, target norms)",
    ],
    "argmax_use": "logging/top1/entropy/cosine and EOS stopping only (same as qwen_latent_proj.run_proj)",
    "description": ("At every feedback step the only vector fed to Qwen is a continuous vector produced by the "
                    "latent projector(s) from hidden states and previously fed projected vectors (or the fixed "
                    "prompt-last-token embedding as P_rev's first prev). No W[argmax], no softmax(logits)@W, "
                    "no generated/gold token embedding is ever fed back."),
}


# --------------------------------------------------------------------------- logging / io helpers
class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def write(self, s):
        self.stdout.write(s)
        self.f.write(s)
        self.stdout.flush()
        self.f.flush()

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError("not JSON serialisable: %r" % (type(o),))


def base_config(args, lo, hi, device=None):
    return {
        "script": "qwen_latent_v2.py",
        "prereg": "arch_test/qwen_latent_v2.md",
        "method": args.method,
        "n": args.n, "length_min": lo, "length_max": hi, "eval_seed": args.eval_seed,
        "max_new": args.max_new, "greedy": True, "eos_token_id": int(L.EOS),
        "model_dir": str(args.model_dir), "adapter_path": str(args.adapter_path),
        "data": str(args.data), "report": str(args.report),
        "proj_prefix": str(args.proj_prefix),
        "device": device,
        "torch": torch.__version__, "numpy": np.__version__,
        "no_token_anchor": NO_TOKEN_ANCHOR,
    }


def classify_t30(mean_correct):
    return {"exceeds_prev_best": bool(mean_correct > OLD_BEST_T30),
            "matches_token": bool(mean_correct >= TOKEN_T30),
            "near_token_descriptive": bool(22.0 <= mean_correct < TOKEN_T30)}


def classify_t120(mean_correct):
    return {"exceeds_old_p": bool(mean_correct > OLD_T120),
            "clearly_exceeds_old_p": bool(mean_correct >= CLEAR_T120),
            "matches_token": bool(mean_correct >= TOKEN_T120)}


def gate_t120(family, mean_correct):
    """family: 'zero' for zero-training readouts (ensemble/ema/ema_ens); 'prev' for P_rev."""
    if family == "prev":
        return bool(mean_correct >= PREV_T120_GATE_T30)
    return bool(mean_correct > OLD_BEST_T30)


# --------------------------------------------------------------------------- P_rev model
class ProjRev(nn.Module):
    """Recurrent projector: (h_j, prev_j) -> next input embedding.

    arch == 'concat': LayerNorm(h) + LayerNorm(prev) -> Linear(2d, hidden) -> GELU -> Linear(hidden, d)
        (the preregistered primary P_rev).
    arch == 'residp': P_s(h) + delta(h, prev), where P_s is the frozen seed-s projector and delta has
        the same concat-MLP structure with zero-initialised output layer (step 0 == P_s).
    """

    def __init__(self, d, hidden=512, arch="concat"):
        super().__init__()
        self.d, self.hidden, self.arch = int(d), int(hidden), arch
        if arch == "residp":
            self.base = Proj(d, hidden)
            self.ln_h = nn.LayerNorm(d)
            self.ln_p = nn.LayerNorm(d)
            self.fc1 = nn.Linear(2 * d, hidden)
            self.fc2 = nn.Linear(hidden, d)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        elif arch == "concat":
            self.ln_h = nn.LayerNorm(d)
            self.ln_p = nn.LayerNorm(d)
            self.fc1 = nn.Linear(2 * d, hidden)
            self.fc2 = nn.Linear(hidden, d)
        else:
            raise ValueError("unknown arch %r" % (arch,))

    def forward(self, h, prev):
        z = torch.cat([self.ln_h(h), self.ln_p(prev)], dim=-1)
        out = self.fc2(F.gelu(self.fc1(z)))
        if self.arch == "residp":
            out = self.base(h) + out
        return out


def build_prev(train_rows, Wf):
    """prev_j = Wf[p_ids[-1]] for j=0 else Wf[t_ids[j-1]], for j=0..len(t_ids)-2.

    Returned rows concatenate in the same row order as extract_pairs' H/T.
    Wf: [V, d] tensor on any device; result is float32 on CPU.
    """
    chunks = []
    for r in train_rows:
        p, t = r["p_ids"], r["t_ids"]
        idx = [p[-1]] + t[:-2]
        if len(t) < 2 or len(idx) != len(t) - 1:
            raise ValueError("bad row: len(p_ids)=%d len(t_ids)=%d" % (len(p), len(t)))
        it = torch.tensor(idx, dtype=torch.long, device=Wf.device)
        chunks.append(Wf[it].float().cpu())
    return torch.cat(chunks, dim=0)


def train_proj_rev(H_tr, Prev_tr, T_tr, H_va, Prev_va, T_va, d, hidden=512, steps=2500, bs=1024,
                   lr=1e-3, seed=0, out_path="", arch="concat", base_sd=None, device="cpu", log=print):
    """Train P_rev on (h, prev) -> next-token embedding; mirrors qwen_latent_proj.train_proj."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    P = ProjRev(d, hidden, arch=arch).to(device)
    if arch == "residp":
        if base_sd is None:
            raise ValueError("residp requires base_sd (state dict of the seed's P)")
        P.base.load_state_dict({k: v.to(device) for k, v in base_sd.items()}, strict=True)
        for p in P.base.parameters():
            p.requires_grad_(False)
    params = [p for p in P.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    N = int(H_tr.shape[0])
    g = torch.Generator(device=device)
    g.manual_seed(seed + 7)
    t0 = time.time()
    losses = []
    for step in range(1, steps + 1):
        prog = step / steps
        lr_now = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
        for grp in opt.param_groups:
            grp["lr"] = lr_now
        bi = torch.randint(0, N, (bs,), generator=g, device=device)
        h = H_tr[bi]
        p = Prev_tr[bi]
        t = T_tr[bi]
        pred = P(h, p)
        loss = F.mse_loss(pred, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 400 == 0 or step == 1:
            log("[projrev:%s seed %d] step %d/%d mse %.6f elapsed %.1fs" %
                (arch, seed, step, steps, float(np.mean(losses[-50:])), time.time() - t0))

    @torch.no_grad()
    def stats(Hv, Pv, Tv):
        pred = P(Hv.to(device), Pv.to(device)).float()
        tgt = Tv.to(device).float()
        mse = F.mse_loss(pred, tgt).item()
        cos = F.cosine_similarity(pred, tgt, dim=-1).mean().item()
        pn = pred.norm(dim=-1)
        tn = tgt.norm(dim=-1)
        return {"mse": mse, "cos": cos, "pred_norm_mean": pn.mean().item(), "target_norm_mean": tn.mean().item(),
                "norm_ratio": (pn.mean() / tn.mean()).item(), "n_pairs": int(Hv.shape[0])}

    st = {"train": stats(H_tr, Prev_tr, T_tr), "val": stats(H_va, Prev_va, T_va),
          "train_seconds": time.time() - t0, "final_mse": float(np.mean(losses[-50:])),
          "steps": steps, "bs": bs, "lr": lr, "hidden": hidden, "arch": arch, "seed": seed}
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = str(out_path) + ".tmp"
        torch.save({k: v.detach().cpu() for k, v in P.state_dict().items()}, tmp)
        os.replace(tmp, str(out_path))
    P.eval()
    return P, st


# --------------------------------------------------------------------------- generalized rollout
@torch.no_grad()
def run_v2(runner, spec, selected_rows, max_new):
    """Pure-latent rollout mirroring qwen_latent_proj.run_proj.

    spec['kind'] in {'single','ensemble','ema','prev'}:
      single   : e = P_0(h)                                (ps=[P])
      ensemble : e = mean_i P_i(h)                          (ps=[P0,P1,P2])
      ema      : e_t = (1-beta)*mean_i P_i(h_t) + beta*e_{t-1}; e_{-1} in {0, Wf.mean(0)}
      prev     : e_j = P_rev(h_j, prev_j); prev_0 = Wf[p_ids[-1]]; prev_{j+1} = fed bf16(e_j) as fp32
    State update uses the vector actually fed (bf16 cast back to fp32).
    """
    m, Wf = runner.m, runner.Wf
    device = runner.device
    kind = spec["kind"]
    ps = spec.get("ps", [])
    beta = float(spec.get("beta", 0.0))
    init_name = spec.get("init", "zero")
    rev = spec.get("rev", None)
    d = int(Wf.shape[1])
    if kind not in ("single", "ensemble", "ema", "prev"):
        raise ValueError("unknown kind %r" % (kind,))
    if kind in ("single", "ensemble", "ema") and not ps:
        raise ValueError("kind %s requires ps" % kind)
    if kind == "prev" and rev is None:
        raise ValueError("kind prev requires rev")
    if kind == "ema":
        if init_name == "zero":
            ema_init = torch.zeros(d, dtype=torch.float32, device=device)
        elif init_name == "vocabmean":
            ema_init = Wf.mean(dim=0).float()
        else:
            raise ValueError("unknown EMA init %r" % (init_name,))
    per_row = []
    for row in selected_rows:
        p_ids = row["p_ids"]
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        cache = DynamicCache()
        out = m(input_ids=inp, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
        h_post = out.hidden_states[-1][0, -1]
        h_pre = runner.cap["pre"][0, -1]
        logits = out.logits[0, -1].float()
        gen_ids = []
        steps = []
        ema_state = ema_init.clone() if kind == "ema" else None
        prev_vec = Wf[p_ids[-1]].reshape(-1).float().clone() if kind == "prev" else None
        for t in range(max_new):
            l = logits.reshape(-1).float()
            n_nonfinite = int((~torch.isfinite(l)).sum().item())
            l_safe = torch.nan_to_num(l, nan=-1e30, posinf=1e30, neginf=-1e30)
            probs = torch.softmax(l_safe, dim=-1)
            top1_t, arg_t = torch.max(probs, dim=-1)
            top1 = float(top1_t.item())
            nxt = int(arg_t.item())
            ent = float(-(probs * probs.clamp_min(1e-30).log()).sum().item())
            hnorm = float(h_post.float().norm().item())
            prenorm = float(h_pre.float().norm().item())
            w_am = Wf[nxt].reshape(1, -1)
            cos_post = float(F.cosine_similarity(h_post.float().reshape(1, -1), w_am).item())
            cos_pre = float(F.cosine_similarity(h_pre.float().reshape(1, -1), w_am).item())
            rec = {"t": t, "argmax": nxt, "is_eos": nxt == L.EOS, "top1": top1, "entropy": ent,
                   "h_norm": hnorm, "prenorm_norm": prenorm, "argmax_embed_norm": float(Wf[nxt].norm().item()),
                   "cos_postnorm_h_vs_argmax_embed": cos_post, "cos_prenorm_h_vs_argmax_embed": cos_pre,
                   "nonfinite_logits": n_nonfinite,
                   "nonfinite_h": int((not math.isfinite(hnorm)) or (not math.isfinite(prenorm))),
                   "input_norm": None}
            gen_ids.append(nxt)
            steps.append(rec)
            if nxt == L.EOS or t == max_new - 1:
                break
            hf = h_post.float().reshape(1, -1)
            if kind == "single":
                e = ps[0](hf).reshape(-1)
            elif kind == "ensemble":
                e = torch.stack([P(hf).reshape(-1) for P in ps], dim=0).mean(dim=0)
            elif kind == "ema":
                pvec = torch.stack([P(hf).reshape(-1) for P in ps], dim=0).mean(dim=0)
                e = (1.0 - beta) * pvec + beta * ema_state
            else:  # prev
                e = rev(hf, prev_vec.reshape(1, -1)).reshape(-1)
            e_bf = e.view(1, 1, -1).to(torch.bfloat16)
            steps[-1]["input_norm"] = float(e_bf.float().norm().item())
            if kind == "ema":
                ema_state = e_bf.reshape(-1).float().clone()
            elif kind == "prev":
                prev_vec = e_bf.reshape(-1).float().clone()
            out = m(inputs_embeds=e_bf, use_cache=True, cache=cache, output_hidden_states=True, logits_to_keep=1)
            h_post = out.hidden_states[-1][0, -1]
            h_pre = runner.cap["pre"][0, -1]
            logits = out.logits[0, -1].float()
        per_row.append(runner._summarize_row(row, {"mode": spec.get("label", kind)}, gen_ids, steps, None))
    return per_row


# --------------------------------------------------------------------------- model / projector loading
def root_path(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


def proj_ckpt(seed, proj_prefix):
    return Path(str(root_path(proj_prefix)) + "%d.pt" % int(seed))


def prev_ckpt(arch, seed):
    if arch == "concat":
        return HERE / ("qwen_latent_v2_prev_s%d.pt" % int(seed))
    return HERE / ("qwen_latent_v2_prev_%s_s%d.pt" % (arch, int(seed)))


def load_proj(seed, proj_prefix, device):
    p = proj_ckpt(seed, proj_prefix)
    if not p.exists():
        raise FileNotFoundError("missing projector checkpoint: %s" % p)
    sd = torch.load(str(p), map_location="cpu", weights_only=True)
    P = Proj(int(sd["ln.weight"].shape[0]), int(sd["fc1.weight"].shape[0])).to(device)
    P.load_state_dict(sd, strict=True)
    P.eval()
    return P


def resolve_device(name):
    if name == "cpu":
        return "cpu"
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda"):
        return name
    raise ValueError("unknown device %r" % (name,))


def load_qwen_env(args, device, log):
    t0 = time.time()
    m = L.load_model(types.SimpleNamespace(model_dir=str(args.model_dir), lora_r=32, lora_alpha=64.0),
                     device, lora=True, adapter_path=str(args.adapter_path))
    m.eval()
    m.config.use_cache = True
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    W = m.model.embed_tokens.weight.detach()
    Wf = W.float()
    emb_norms = torch.linalg.vector_norm(Wf, dim=-1)
    runner = LF.Runner(m, tok, W, emb_norms, device)
    log("[load] model+adapter+tokenizer loaded in %.1fs on %s" % (time.time() - t0, device))
    return m, tok, W, Wf, runner


def select_test(args, tok, log):
    lo, hi = args.length_min, args.length_max
    if lo < 0:
        lo = 10 if args.n == 30 else 0
    if hi < 0:
        hi = 40 if args.n == 30 else 999
    _, selected, sel_meta = LF.select_rows(tok, str(args.data), str(args.report), args.n, lo, hi, args.eval_seed)
    log("[select] n=%d length=[%d,%d] eval_seed=%d -> %d rows; indices=%s" %
        (args.n, lo, hi, args.eval_seed, len(selected), [r["index"] for r in selected]))
    return selected, sel_meta, lo, hi


def eval_summary(per_row, seconds=None):
    n = len(per_row)
    correct = int(sum(1 for r in per_row if r["ok"]))
    d = {"correct": correct, "n": n, "acc": (correct / n if n else None)}
    if seconds is not None:
        d["eval_seconds"] = float(seconds)
    d["answered"] = int(sum(1 for r in per_row if r["answered"]))
    d["mean_top1_prob"] = float(np.mean([r["row_mean_top1"] for r in per_row if r["row_mean_top1"] is not None])) if any(r["row_mean_top1"] is not None for r in per_row) else None
    d["mean_entropy_nats"] = float(np.mean([r["row_mean_entropy"] for r in per_row if r["row_mean_entropy"] is not None])) if any(r["row_mean_entropy"] is not None for r in per_row) else None
    d["rows_with_equals"] = int(sum(1 for r in per_row if r["has_equals"]))
    d["rows_with_hash4"] = int(sum(1 for r in per_row if r["has_hash4"]))
    d["rows_single_unique_char_text"] = int(sum(1 for r in per_row if r["single_unique_char_text"]))
    return d


# --------------------------------------------------------------------------- methods
def do_parity(args, tok, selected, sel_meta, runner, cfg, log):
    ref_name = "qwen_latent_proj_seeds_120.json" if args.n == 120 else "qwen_latent_proj_seeds.json"
    ref_path = HERE / ref_name
    old = json.load(open(ref_path, encoding="utf-8"))
    old_idx = [int(r["index"]) for r in old["seeds"]["0"]["per_row"]]
    cur_idx = [int(r["index"]) for r in selected]
    selection_match = (old_idx == cur_idx)
    k = min(int(args.parity_rows), len(selected))
    out = {"config": cfg, "selection": sel_meta, "reference": str(ref_path),
           "selection_matches_old": bool(selection_match), "rows_checked": k,
           "rows": [{"index": int(r["index"]), "gold": r["gold"]} for r in selected[:k]],
           "seeds": {}, "all_match": False}
    all_match = bool(selection_match)
    log("[parity] reference=%s selection_match=%s rows_checked=%d" % (ref_path.name, selection_match, k))
    for s in [int(x) for x in args.seeds.split(",")]:
        P = load_proj(s, args.proj_prefix, runner.device)
        per_row = run_v2(runner, {"kind": "single", "ps": [P], "label": "single"}, selected[:k], args.max_new)
        mism = []
        for j in range(k):
            old_r = old["seeds"][str(s)]["per_row"][j]
            new_r = per_row[j]
            og = [int(x) for x in old_r["gen_ids"]]
            ng = [int(x) for x in new_r["gen_ids"]]
            fields_ok = (og == ng) and (old_r["ok"] == bool(new_r["ok"])) and (old_r["text"] == new_r["text"])
            if not fields_ok:
                mism.append({"row": j, "index": int(selected[j]["index"]), "old_gen_ids": og, "new_gen_ids": ng,
                             "old_ok": bool(old_r["ok"]), "new_ok": bool(new_r["ok"]),
                             "text_equal": old_r["text"] == new_r["text"]})
        ok = len(mism) == 0
        all_match = all_match and ok
        out["seeds"][str(s)] = {"rows": k, "gen_ids_ok": ok, "n_mismatch": len(mism), "mismatches": mism,
                                "correct_on_checked_rows": int(sum(1 for r in per_row if r["ok"])),
                                "old_correct_on_checked_rows": int(sum(1 for r in old["seeds"][str(s)]["per_row"][:k] if r["ok"]))}
        log("[parity] seed %d: rows=%d match=%s mismatches=%d (correct on checked rows %d; old %d)" %
            (s, k, ok, len(mism), out["seeds"][str(s)]["correct_on_checked_rows"],
             out["seeds"][str(s)]["old_correct_on_checked_rows"]))
    out["all_match"] = bool(all_match)
    out["note"] = ("Compares run_v2(single) content gen_ids/text/ok against the saved qwen_latent_proj_seeds JSON for "
                   "the first K rows of the current selection. all_match must be true for this round's results to count.")
    return out


def do_ensemble(args, tok, selected, sel_meta, runner, cfg, log):
    seeds = [0, 1, 2]
    ps = [load_proj(s, args.proj_prefix, runner.device) for s in seeds]
    t0 = time.time()
    per_row = run_v2(runner, {"kind": "ensemble", "ps": ps, "label": "ensemble"}, selected, args.max_new)
    secs = time.time() - t0
    ev = eval_summary(per_row, secs)
    single_ref = {str(s): 17 if s == 0 else (16 if s == 1 else 13) for s in seeds}
    verdict = ({"t30": classify_t30(ev["correct"]), "mean_correct": float(ev["correct"]),
                "t120_gate": gate_t120("zero", float(ev["correct"]))} if args.n == 30 else
               {"t120": classify_t120(ev["correct"]), "mean_correct": float(ev["correct"]),
                "exceeds_old_p": bool(ev["correct"] > OLD_T120)})
    out = {"config": cfg, "selection": sel_meta,
           "components": [{"seed": s, "path": str(proj_ckpt(s, args.proj_prefix)),
                           "sha256": sha256_file(proj_ckpt(s, args.proj_prefix))} for s in seeds],
           "components_known_T30_correct": single_ref,
           "aggregation": "e = mean(P_s0(h), P_s1(h), P_s2(h)) in fp32, cast bf16 once",
           "eval": {"correct": ev["correct"], "n": ev["n"], "acc": ev["acc"], "per_row": per_row, **{k: v for k, v in ev.items() if k not in ("correct", "n", "acc")}},
           "verdict": verdict,
           "run_seconds": secs}
    log("[ensemble] T%d: %d/%d = %.3f in %.1fs; verdict=%s" % (args.n, ev["correct"], ev["n"], ev["acc"], secs, out["verdict"]))
    return out


def do_ema(args, tok, selected, sel_meta, runner, cfg, log, ensemble=False):
    betas = [float(x) for x in args.betas.split(",") if x.strip()]
    inits = [x.strip() for x in args.inits.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    method = "ema_ens" if ensemble else "ema"
    out = {"config": cfg, "selection": sel_meta, "method": method,
           "definition": ("e_t = (1-beta)*Pbase(h_t) + beta*e_{t-1}, fp32 recurrence; fed = bf16(e_t); "
                          "state_{t} = float(bf16(e_t)); e_{-1}=0 (zero) or mean_v Wf[v] (vocabmean)"),
           "settings": {}, "agg": {}}
    ps_all = None
    if ensemble:
        ps_all = [load_proj(s, args.proj_prefix, runner.device) for s in (0, 1, 2)]
    for init in inits:
        for beta in betas:
            key = "beta=%g,init=%s" % (beta, init)
            rec = {"beta": beta, "init": init, "per_seed": {}, "correct_list": [], "mean_correct": None}
            if ensemble:
                t0 = time.time()
                per_row = run_v2(runner, {"kind": "ema", "ps": ps_all, "beta": beta, "init": init,
                                          "label": "ema_ens_b%g_%s" % (beta, init)}, selected, args.max_new)
                secs = time.time() - t0
                ev = eval_summary(per_row, secs)
                rec["eval"] = {"correct": ev["correct"], "n": ev["n"], "acc": ev["acc"], "per_row": per_row,
                               **{k: v for k, v in ev.items() if k not in ("correct", "n", "acc")}}
                rec["correct_list"] = [ev["correct"]]
                rec["mean_correct"] = float(ev["correct"])
                log("[%s] %s: %d/%d = %.3f in %.1fs" % (method, key, ev["correct"], ev["n"], ev["acc"], secs))
            else:
                for s in seeds:
                    ps = [load_proj(s, args.proj_prefix, runner.device)]
                    t0 = time.time()
                    per_row = run_v2(runner, {"kind": "ema", "ps": ps, "beta": beta, "init": init,
                                              "label": "ema_s%d_b%g_%s" % (s, beta, init)}, selected, args.max_new)
                    secs = time.time() - t0
                    ev = eval_summary(per_row, secs)
                    rec["per_seed"][str(s)] = {"correct": ev["correct"], "n": ev["n"], "acc": ev["acc"],
                                               "per_row": per_row, "eval_seconds": secs,
                                               **{k: v for k, v in ev.items() if k not in ("correct", "n", "acc", "eval_seconds")}}
                    rec["correct_list"].append(ev["correct"])
                    log("[%s] %s seed %d: %d/%d = %.3f in %.1fs" % (method, key, s, ev["correct"], ev["n"], ev["acc"], secs))
                    out["settings"][key] = rec
                    save_json(out, cfg["_out_path"])
                rec["mean_correct"] = float(np.mean(rec["correct_list"]))
                log("[%s] %s: 3-seed correct=%s mean=%.3f" % (method, key, rec["correct_list"], rec["mean_correct"]))
            rec["t30_or_t120"] = {("t30" if args.n == 30 else "t120"):
                                  (classify_t30(rec["mean_correct"]) if args.n == 30 else classify_t120(rec["mean_correct"]))}
            if args.n == 30:
                rec["verdict_t30"] = {"t30": classify_t30(rec["mean_correct"]), "mean_correct": rec["mean_correct"],
                                      "t120_gate": gate_t120("zero", rec["mean_correct"])}
            else:
                rec["verdict_t120"] = {"t120": classify_t120(rec["mean_correct"]), "mean_correct": rec["mean_correct"],
                                       "exceeds_old_p": bool(rec["mean_correct"] > OLD_T120)}
            out["settings"][key] = rec
            save_json(out, cfg["_out_path"])
    # aggregate summary
    out["agg"] = {k: {"correct_list": v["correct_list"], "mean_correct": v["mean_correct"],
                      "beta": v["beta"], "init": v["init"]} for k, v in out["settings"].items()}
    return out


def do_prev(args, tok, selected, sel_meta, runner, cfg, log):
    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    device = runner.device
    d = int(runner.Wf.shape[1])
    out = {"config": cfg, "selection": sel_meta, "method": "prev",
           "definition": ("P_rev(h_j, prev_j) -> next input embedding. prev_0 = Wf[p_ids[-1]]; "
                          "prev_{j+1} = float(bf16(e_j)) (the actually fed vector). Target = Wf[t_ids[j]]. "
                          "Training: teacher-forced H/T from prompt+gold[:-1]; prev_j = Wf[t_ids[j-1]] for j>=1."),
           "arches": {}}
    H = T = Prev = row_ids = None
    if not args.skip_train:
        train_rows = build_train_rows(tok, str(args.data), max_len=args.max_len)
        log("[prev] train_rows=%d; extracting teacher H/T ..." % len(train_rows))
        t0 = time.time()
        H, T, row_ids = extract_pairs(runner.m, runner.W, train_rows, device)
        log("[prev] extracted H %s T %s in %.1fs" % (tuple(H.shape), tuple(T.shape), time.time() - t0))
        t1 = time.time()
        Prev = build_prev(train_rows, runner.Wf)
        log("[prev] built PREV %s in %.1fs" % (tuple(Prev.shape), time.time() - t1))
        if int(Prev.shape[0]) != int(H.shape[0]) or int(Prev.shape[1]) != int(H.shape[1]):
            raise RuntimeError("PREV shape %s != H shape %s" % (tuple(Prev.shape), tuple(H.shape)))
        if int(T.shape[0]) != int(H.shape[0]) or int(T.shape[1]) != int(H.shape[1]):
            raise RuntimeError("T shape %s != H shape %s" % (tuple(T.shape), tuple(H.shape)))
        out["pairs"] = {"n_train_rows": len(train_rows), "n_pairs": int(H.shape[0]),
                        "pairs_per_row_total": int(sum(len(r["t_ids"]) - 1 for r in train_rows)),
                        "h_shape": list(H.shape), "prev_shape": list(Prev.shape), "t_shape": list(T.shape),
                        "split": "np.random.default_rng(seed).permutation(n_rows); first max(1,int(0.1*n_rows)) rows = val"}
    for arch in archs:
        arec = {"arch": arch, "seeds": {}, "correct_list": [], "mean_correct": None}
        out["arches"][arch] = arec
        for s in seeds:
            ckpt = prev_ckpt(arch, s)
            if args.skip_train:
                if not ckpt.exists():
                    raise FileNotFoundError("--skip_train but missing checkpoint %s" % ckpt)
                P = ProjRev(d, args.hidden, arch=arch).to(device)
                P.load_state_dict(torch.load(str(ckpt), map_location="cpu", weights_only=True), strict=True)
                P.eval()
                st = None
                log("[prev:%s seed %d] loaded %s" % (arch, s, ckpt.name))
            else:
                n_rows = len(train_rows)
                rng = np.random.default_rng(s)
                perm = rng.permutation(n_rows)
                n_val = max(1, int(0.1 * n_rows))
                val_rows = set(perm[:n_val].tolist())
                mask_val = torch.tensor([int(r) in val_rows for r in row_ids.tolist()], dtype=torch.bool)
                Htr, Ptr, Ttr = H[~mask_val].to(device), Prev[~mask_val].to(device), T[~mask_val].to(device)
                Hva, Pva, Tva = H[mask_val].to(device), Prev[mask_val].to(device), T[mask_val].to(device)
                base_sd = None
                if arch == "residp":
                    base_sd = torch.load(str(proj_ckpt(s, args.proj_prefix)), map_location="cpu", weights_only=True)
                P, st = train_proj_rev(Htr, Ptr, Ttr, Hva, Pva, Tva, d, args.hidden, args.steps, args.bs, args.lr,
                                       s, str(ckpt), arch=arch, base_sd=base_sd, device=device, log=log)
                P.eval()
                log("[prev:%s seed %d] train stats: val mse %.3e cos %.4f norm_ratio %.4f (%.1fs); saved %s" %
                    (arch, s, st["val"]["mse"], st["val"]["cos"], st["val"]["norm_ratio"], st["train_seconds"], ckpt.name))
                del Htr, Ptr, Ttr, Hva, Pva, Tva
                if device != "cpu":
                    torch.cuda.empty_cache()
            t1 = time.time()
            per_row = run_v2(runner, {"kind": "prev", "rev": P, "label": "prev_%s_s%d" % (arch, s)},
                             selected, args.max_new)
            secs = time.time() - t1
            ev = eval_summary(per_row, secs)
            arec["seeds"][str(s)] = {"correct": ev["correct"], "n": ev["n"], "acc": ev["acc"], "train": st,
                                     "ckpt": str(ckpt), "ckpt_sha256": sha256_file(ckpt),
                                     "eval_seconds": secs, "per_row": per_row,
                                     **{k: v for k, v in ev.items() if k not in ("correct", "n", "acc", "eval_seconds")}}
            arec["correct_list"].append(ev["correct"])
            log("[prev:%s seed %d] T%d: %d/%d = %.3f in %.1fs" % (arch, s, args.n, ev["correct"], ev["n"], ev["acc"], secs))
            out["arches"][arch] = arec
            save_json(out, cfg["_out_path"])
        arec["mean_correct"] = float(np.mean(arec["correct_list"]))
        if args.n == 30:
            arec["verdict_t30"] = {"t30": classify_t30(arec["mean_correct"]), "mean_correct": arec["mean_correct"],
                                   "t120_gate": gate_t120("prev", arec["mean_correct"]),
                                   "gate_rule": "P_rev: T30 mean >= 15.0 (within 2/30 of 17) -> T120"}
        else:
            arec["verdict_t120"] = {"t120": classify_t120(arec["mean_correct"]), "mean_correct": arec["mean_correct"],
                                    "exceeds_old_p": bool(arec["mean_correct"] > OLD_T120)}
        log("[prev:%s] T%d 3-seed correct=%s mean=%.3f verdict=%s" %
            (arch, args.n, arec["correct_list"], arec["mean_correct"],
             arec.get("verdict_t30", arec.get("verdict_t120"))))
        out["arches"][arch] = arec
        save_json(out, cfg["_out_path"])
    return out


# --------------------------------------------------------------------------- CPU smoke
class _FakeLM(nn.Module):
    """Tiny deterministic LM replacing Qwen in the CPU smoke of run_v2 (vocab large enough for real EOS id)."""

    def __init__(self, V, d, eos_after=2, base_token=10, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        W = (torch.randn(V, d, generator=g) * 0.5).to(torch.bfloat16)
        self.W = nn.Parameter(W, requires_grad=False)
        self.V, self.d, self.eos_after, self.base_token = int(V), int(d), int(eos_after), int(base_token)
        self.step = 0
        self.cap = {}
        self.fed = []
        self.h_hist = []
        self.prompt_ids = []

    def forward(self, input_ids=None, inputs_embeds=None, use_cache=True, cache=None,
                output_hidden_states=True, logits_to_keep=1):
        if input_ids is not None:
            self.step = 0
            self.prompt_ids.append(input_ids.detach().clone())
            x = self.W[input_ids].float()
            h = x.mean(dim=1)
        else:
            x = inputs_embeds.float().reshape(1, -1, self.d)
            self.fed.append(inputs_embeds.detach().float().reshape(-1).clone())
            self.step += 1
            h = 0.1 * x.mean(dim=1) + 0.03 * self.step
        self.h_hist.append(h.detach().reshape(-1).clone())
        self.cap["pre"] = (h * 1.5).to(torch.bfloat16).reshape(1, 1, self.d)
        nxt = L.EOS if self.step >= self.eos_after else (self.base_token + self.step) % self.V
        logits = torch.full((1, 1, self.V), -10.0, dtype=torch.float32)
        logits[0, 0, nxt] = 10.0
        hh = h.to(torch.bfloat16).reshape(1, 1, self.d)
        return SimpleNamespace(hidden_states=[hh, hh], logits=logits)


class _FakeRunner:
    def __init__(self, model, device="cpu"):
        self.m = model
        self.W = model.W
        self.Wf = model.W.float()
        self.emb_norms = torch.linalg.vector_norm(self.Wf, dim=-1)
        self.device = device
        self.cap = model.cap

    def _summarize_row(self, row, spec, gen_ids, steps, sanity_lmhead):
        return {"ok": True, "gen_ids": [int(x) for x in gen_ids], "n_steps": len(steps),
                "spec": spec, "index": row.get("index"),
                "input_norms": [s["input_norm"] for s in steps],
                "row_input_norm": [float(s["input_norm"]) for s in steps if s["input_norm"] is not None]}


def run_smoke(args, log):
    checks = []

    def check(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        log("[smoke] %-52s %s  %s" % (name, "PASS" if cond else "FAIL", detail))

    # ---- S1: real projector checkpoints on CPU (strict load, 3 distinct SHA256, forward finite) ----
    d_real = 896
    torch.manual_seed(0)
    hs = torch.randn(6, d_real)
    outs, shas, ckpt_info = [], {}, []
    for s in (0, 1, 2):
        p = proj_ckpt(s, args.proj_prefix)
        sd = torch.load(str(p), map_location="cpu", weights_only=True)
        P = Proj(d_real, 512)
        P.load_state_dict(sd, strict=True)
        P.eval()
        with torch.no_grad():
            y = P(hs)
        outs.append(y)
        shas[s] = sha256_file(p)
        ckpt_info.append({"seed": s, "path": str(p), "bytes": p.stat().st_size, "sha256": shas[s],
                          "keys": list(sd.keys()), "finite": bool(all(torch.isfinite(v).all() for v in sd.values()))})
        check("S1.real_proj_s%d_load_strict" % s, True, p.name)
        check("S1.real_proj_s%d_forward" % s, tuple(y.shape) == (6, d_real) and bool(torch.isfinite(y).all()),
              "shape=%s mean_norm=%.4f" % (tuple(y.shape), float(y.norm(dim=-1).mean())))
        check("S1.real_proj_s%d_ckpt_finite" % s, ckpt_info[-1]["finite"])
    check("S1.three_projector_shas_distinct", len(set(shas.values())) == 3, {k: v[:16] for k, v in shas.items()})
    ens = (outs[0] + outs[1] + outs[2]) / 3.0
    check("S1.ensemble_is_mean", bool(torch.equal(ens, torch.stack(outs, 0).mean(0))),
          "max_abs_diff_vs_stack_mean=%g" % float((ens - torch.stack(outs, 0).mean(0)).abs().max()))
    check("S1.ensemble_differs_from_single", not bool(torch.allclose(ens, outs[0])),
          "max_abs_diff_vs_s0=%.4f" % float((ens - outs[0]).abs().max()))

    # ---- S2: selection indices vs saved JSON + build_prev alignment on real train rows ----
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    sel_cases = [(30, 10, 40, "qwen_latent_proj_seeds.json"), (120, 0, 999, "qwen_latent_proj_seeds_120.json")]
    sel_info = {}
    for n_, lo_, hi_, ref in sel_cases:
        _, sel_, meta_ = LF.select_rows(tok, str(args.data), str(args.report), n_, lo_, hi_, 0)
        old_ = json.load(open(str(HERE / ref), encoding="utf-8"))
        old_idx_ = [int(r["index"]) for r in old_["seeds"]["0"]["per_row"]]
        cur_idx_ = [int(r["index"]) for r in sel_]
        sel_info[str(n_)] = {"ref": ref, "match": old_idx_ == cur_idx_, "indices": cur_idx_}
        check("S2.selection_T%d_matches_saved" % n_, old_idx_ == cur_idx_, "%s" % (cur_idx_,))
    train_rows = build_train_rows(tok, str(args.data), max_len=64)
    exp_n = int(sum(len(r["t_ids"]) - 1 for r in train_rows))
    V_toy, d_toy = 152000, 4
    Wf_toy = (torch.arange(V_toy * d_toy, dtype=torch.float32).reshape(V_toy, d_toy) + 1.0) / 1000.0
    Prev_toy = build_prev(train_rows, Wf_toy)
    check("S2.build_prev_shape", tuple(Prev_toy.shape) == (exp_n, d_toy),
          "train_rows=%d pairs=%d shape=%s" % (len(train_rows), exp_n, tuple(Prev_toy.shape)))
    check("S2.train_pairs_count_19430", exp_n == 19430,
          "pairs=%d (note: qwen_latent_proj.md prose says 19340, but seeds log/actual extract H is 19430)" % exp_n)
    off = 0
    spot_ok, n_spot = True, 0
    for ri, r in enumerate(train_rows):
        nrow = len(r["t_ids"]) - 1
        if ri % 100 == 0 or ri == len(train_rows) - 1:
            exp = torch.cat([Wf_toy[[r["p_ids"][-1]]], Wf_toy[r["t_ids"][:-2]]], dim=0)
            spot_ok = spot_ok and bool(torch.equal(Prev_toy[off:off + nrow], exp))
            n_spot += 1
        off += nrow
    check("S2.build_prev_alignment_spotcheck", spot_ok and off == exp_n,
          "rows_checked=%d prev_0=Wf[p_ids[-1]], prev_j=Wf[t_ids[j-1]] (j>=1)" % n_spot)

    # ---- S3: tiny ProjRev training (concat + residp) on CPU, roundtrip, init reproducibility ----
    d_s, hid_s, N_s = 32, 48, 256
    torch.manual_seed(123)
    Htr = torch.randn(N_s, d_s)
    Ptr = torch.randn(N_s, d_s)
    Ttr = 0.3 * Htr + 0.2 * Ptr + 0.01 * torch.randn(N_s, d_s)
    Hva, Pva, Tva = Htr[:64].clone(), Ptr[:64].clone(), Ttr[:64].clone()
    Pc, stc = train_proj_rev(Htr, Ptr, Ttr, Hva, Pva, Tva, d_s, hidden=hid_s, steps=400, bs=64, lr=1e-3,
                             seed=0, out_path="", arch="concat", device="cpu", log=lambda *a, **k: None)
    with torch.no_grad():
        predc = Pc(Htr, Ptr)
    check("S3.concat_train_finite", bool(torch.isfinite(predc).all()) and bool(np.isfinite(stc["val"]["mse"])),
          "val_mse=%.4f val_cos=%.4f final_mse=%.4f" % (stc["val"]["mse"], stc["val"]["cos"], stc["final_mse"]))
    check("S3.concat_learns", stc["val"]["mse"] < 0.05 and stc["val"]["cos"] > 0.85,
          "target_var~%.3f val_mse=%.4f val_cos=%.4f" % (float(Ttr.var()), stc["val"]["mse"], stc["val"]["cos"]))
    torch.manual_seed(7)
    A = ProjRev(d_s, hid_s, arch="concat")
    torch.manual_seed(7)
    B = ProjRev(d_s, hid_s, arch="concat")
    check("S3.init_reproducible_by_seed", all(bool(torch.equal(A.state_dict()[k], B.state_dict()[k])) for k in A.state_dict()))
    Pc2 = ProjRev(d_s, hid_s, arch="concat")
    Pc2.load_state_dict(Pc.state_dict(), strict=True)
    Pc2.eval()
    with torch.no_grad():
        predc2 = Pc2(Htr[:8], Ptr[:8])
    check("S3.concat_state_roundtrip", bool(torch.allclose(predc2, predc[:8], atol=1e-6)),
          "max_abs_diff=%g" % float((predc2 - predc[:8]).abs().max()))
    # residp: step0 == base; then delta learns
    base = Proj(d_s, hid_s)
    with torch.no_grad():
        for p_ in base.parameters():
            p_.add_(0.02 * torch.randn_like(p_))
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    Pr = ProjRev(d_s, hid_s, arch="residp")
    Pr.base.load_state_dict(base_sd, strict=True)
    Pr.eval()
    with torch.no_grad():
        y0 = Pr(Htr[:8], Ptr[:8])
        yb = base(Htr[:8])
    check("S3.residp_step0_equals_base", bool(torch.allclose(y0, yb, atol=1e-6)),
          "max_abs_diff=%g" % float((y0 - yb).abs().max()))
    Pr2, str_ = train_proj_rev(Htr, Ptr, Ttr, Hva, Pva, Tva, d_s, hidden=hid_s, steps=250, bs=64, lr=1e-3,
                               seed=0, out_path="", arch="residp", base_sd=base_sd, device="cpu",
                               log=lambda *a, **k: None)
    with torch.no_grad():
        y1 = Pr2(Htr[:8], Ptr[:8])
        yb1 = Pr2.base(Htr[:8])
    check("S3.residp_frozen_base_and_delta_moved",
          bool(torch.equal(Pr2.base.fc2.weight.cpu(), base_sd["fc2.weight"])) and not bool(torch.allclose(y1, yb1, atol=1e-5))
          and bool(torch.isfinite(y1).all()),
          "base_frozen=True delta_max=%.4f val_mse=%.4f" % (float((y1 - yb1).abs().max()), str_["val"]["mse"]))

    # ---- S4: fake-LM rollout recurrence checks for every feedback mode ----
    V_f, d_f, hid_f = int(L.EOS) + 5, 8, 16
    rows_f = [{"p_ids": [3, 4, 5], "gold": "1", "index": 0}, {"p_ids": [6, 7, 8, 9], "gold": "2", "index": 1}]

    def make_pjs(seed=0):
        torch.manual_seed(seed)
        return [Proj(d_f, hid_f) for _ in range(3)]

    def rollout_case(kind, ps=None, rev=None, beta=0.0, init="zero", eos_after=2, base_token=10, max_new=10):
        torch.manual_seed(99)
        lm = _FakeLM(V_f, d_f, eos_after=eos_after, base_token=base_token, seed=5)
        rr = _FakeRunner(lm, device="cpu")
        if kind == "prev":
            torch.manual_seed(77)
            rev = ProjRev(d_f, hid_f, arch="concat")
        spec = {"kind": kind, "ps": ps or [], "beta": beta, "init": init, "rev": rev, "label": kind}
        per_row = run_v2(rr, spec, rows_f, max_new)
        return lm, per_row

    def expected_vectors(kind, ps, rev, beta, init, lm):
        Wf = lm.W.float()
        mean_vec = Wf.mean(0)
        exps = []
        with torch.no_grad():
            for ri, row in enumerate(rows_f):
                # run_v2 sees h_post as bf16 (out.hidden_states[-1]); use the bf16-rounded h here too
                hs_row = [h.to(torch.bfloat16).float() for h in lm.h_hist[ri * 3: ri * 3 + 2]]
                e_prev = torch.zeros(d_f) if init == "zero" else mean_vec.clone()
                prev_vec = Wf[row["p_ids"][-1]].reshape(-1).float().clone()
                for k in range(2):
                    hf = hs_row[k].reshape(1, -1)
                    if kind == "single":
                        e = ps[0](hf).reshape(-1)
                    elif kind == "ensemble":
                        e = torch.stack([P(hf).reshape(-1) for P in ps], 0).mean(0)
                    elif kind == "ema":
                        pvec = torch.stack([P(hf).reshape(-1) for P in ps], 0).mean(0)
                        e = (1.0 - beta) * pvec + beta * e_prev
                    else:
                        e = rev(hf, prev_vec.reshape(1, -1)).reshape(-1)
                    ebf = e.view(1, 1, -1).to(torch.bfloat16)
                    exps.append(ebf.float().reshape(-1).clone())
                    e_prev = ebf.float().reshape(-1).clone()
                    prev_vec = e_prev
        return exps

    def check_fed(name, lm, exps):
        got = [v.detach().reshape(-1) for v in lm.fed]
        same_len = len(got) == len(exps)
        maxd = max([float((g - e).abs().max()) for g, e in zip(got, exps)] or [0.0]) if same_len else float("nan")
        check(name, same_len and maxd <= 1e-7, "n_fed=%d n_exp=%d max_abs_diff=%.3g" % (len(got), len(exps), maxd))

    ps3 = make_pjs(0)
    lm, pr = rollout_case("single", ps=[ps3[0]])
    check("S4.single_gen_ids_eos", [r["gen_ids"] for r in pr] == [[10, 11, L.EOS], [10, 11, L.EOS]],
          str([r["gen_ids"] for r in pr]))
    check("S4.single_n_fed_and_input_norm_logged", len(lm.fed) == 4 and pr[0]["input_norms"] == [pr[0]["input_norms"][0], pr[0]["input_norms"][1], None],
          "N_fed=%d row0 input_norms=%s" % (len(lm.fed), pr[0]["input_norms"]))
    check_fed("S4.single_feedback_vectors", lm, expected_vectors("single", [ps3[0]], None, 0.0, "zero", lm))

    lm, pr = rollout_case("ensemble", ps=ps3)
    check_fed("S4.ensemble_feedback_vectors", lm, expected_vectors("ensemble", ps3, None, 0.0, "zero", lm))

    lm, pr = rollout_case("single", ps=[ps3[0]])
    lm0, pr0 = rollout_case("ema", ps=[ps3[0]], beta=0.0, init="zero")
    got_s = [v for v in lm.fed]
    got_e0 = [v for v in lm0.fed]
    check("S4.ema_beta0_equals_single", len(got_s) == len(got_e0) and all(bool(torch.equal(a, b)) for a, b in zip(got_s, got_e0)),
          "N=%d vs %d" % (len(got_s), len(got_e0)))

    for beta, init, init_tag in ((0.25, "zero", "z"), (0.5, "zero", "z"), (0.25, "vocabmean", "m"), (0.5, "vocabmean", "m")):
        lm, pr = rollout_case("ema", ps=[ps3[0]], beta=beta, init=init)
        check_fed("S4.ema_b%.2f_%s_feedback_vectors" % (beta, init_tag), lm, expected_vectors("ema", [ps3[0]], None, beta, init, lm))

    # prev: recreate with an explicit rev so expected_vectors uses the very same module
    torch.manual_seed(77)
    rev_obj = ProjRev(d_f, hid_f, arch="concat")
    torch.manual_seed(99)
    lm_prev = _FakeLM(V_f, d_f, eos_after=2, base_token=10, seed=5)
    rr_prev = _FakeRunner(lm_prev, device="cpu")
    pr_prev = run_v2(rr_prev, {"kind": "prev", "ps": [], "rev": rev_obj, "label": "prev"}, rows_f, 10)
    check("S4.prev_gen_ids_eos", [r["gen_ids"] for r in pr_prev] == [[10, 11, L.EOS], [10, 11, L.EOS]], str([r["gen_ids"] for r in pr_prev]))
    check_fed("S4.prev_feedback_vectors", lm_prev, expected_vectors("prev", [], rev_obj, 0.0, "zero", lm_prev))

    # truncation without EOS (max_new=2) and immediate EOS (eos_after=0)
    lm_t, pr_t = rollout_case("single", ps=[ps3[0]], eos_after=10, max_new=2)
    check("S4.max_new_truncation", [len(r["gen_ids"]) for r in pr_t] == [2, 2] and len(lm_t.fed) == 2 and all(r["gen_ids"][-1] != L.EOS for r in pr_t),
          "gen_ids=%s N_fed=%d" % ([r["gen_ids"] for r in pr_t], len(lm_t.fed)))
    lm_e, pr_e = rollout_case("single", ps=[ps3[0]], eos_after=0, max_new=10)
    check("S4.immediate_eos_no_feedback", [r["gen_ids"] for r in pr_e] == [[L.EOS], [L.EOS]] and len(lm_e.fed) == 0,
          "gen_ids=%s N_fed=%d" % ([r["gen_ids"] for r in pr_e], len(lm_e.fed)))

    # ---- S5: threshold / gate logic ----
    c30 = classify_t30
    c120 = classify_t120
    check("S5.t30_17_not_exceed", c30(17.0)["exceeds_prev_best"] is False and c30(17.0)["matches_token"] is False)
    check("S5.t30_18_exceeds_not_token", c30(18.0)["exceeds_prev_best"] is True and c30(18.0)["matches_token"] is False)
    check("S5.t30_25_matches_token", c30(25.0)["exceeds_prev_best"] is True and c30(25.0)["matches_token"] is True)
    check("S5.t30_24_not_token", c30(24.0)["matches_token"] is False)
    check("S5.t120_67_not_exceed", c120(67.0)["exceeds_old_p"] is False)
    check("S5.t120_68_exceed_not_clear", c120(68.0)["exceeds_old_p"] is True and c120(68.0)["clearly_exceeds_old_p"] is False)
    check("S5.t120_76_not_clear", c120(76.0)["clearly_exceeds_old_p"] is False)
    check("S5.t120_77_clear_not_token", c120(77.0)["clearly_exceeds_old_p"] is True and c120(77.0)["matches_token"] is False)
    check("S5.t120_85_token", c120(85.0)["matches_token"] is True)
    check("S5.gate_zero", gate_t120("zero", 17.0) is False and gate_t120("zero", 18.0) is True)
    check("S5.gate_prev", gate_t120("prev", 14.99) is False and gate_t120("prev", 15.0) is True and gate_t120("prev", 25.0) is True)

    out = {"config": dict(vars(args)), "smoke_device": "cpu",
           "note": "CPU-only: no Qwen model loaded, no CUDA kernels launched; fake LM exercises run_v2 loops; real P checkpoints loaded on CPU.",
           "checks": checks, "all_passed": bool(all(c["ok"] for c in checks)),
           "checkpoint_info": ckpt_info, "selection_info": sel_info,
           "train_rows": len(train_rows), "train_pairs_expected": exp_n}
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Experiment #3d: pure-latent P ensemble / EMA / recurrent P_rev (Qwen MAWPS)")
    ap.add_argument("--method", required=True, choices=["smoke", "parity", "ensemble", "ema", "ema_ens", "prev"])
    ap.add_argument("--n", type=int, default=30, help="test rows: 30 (T30, length 10-40) or 120 (T120, length 0-999)")
    ap.add_argument("--length_min", type=int, default=-1, help="-1: auto (10 for n=30 else 0)")
    ap.add_argument("--length_max", type=int, default=-1, help="-1: auto (40 for n=30 else 999)")
    ap.add_argument("--eval_seed", type=int, default=0)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--betas", default="0.25,0.5")
    ap.add_argument("--inits", default="zero")
    ap.add_argument("--archs", default="concat")
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--proj_prefix", default="arch_test/qwen_latent_proj_s")
    ap.add_argument("--out", default="")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--parity_rows", type=int, default=8)
    ap.add_argument("--skip_train", action="store_true", help="prev: load saved qwen_latent_v2_prev*_s{seed}.pt instead of training")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "cuda:0"])
    args = ap.parse_args()

    # normalise input paths against ROOT (E:/file/ai/survive), so the script can be run from any cwd
    args.model_dir = str(root_path(args.model_dir))
    args.adapter_path = str(root_path(args.adapter_path))
    args.data = str(root_path(args.data))
    args.report = str(root_path(args.report))
    # --out resolves against ROOT unless absolute; defaults live in arch_test/
    default_out = {
        "smoke": "qwen_latent_v2_smoke_cpu.json",
        "parity": "qwen_latent_v2_parity.json",
        "ensemble": "qwen_latent_v2_ensemble_%d.json" % args.n,
        "ema": "qwen_latent_v2_ema_%d.json" % args.n,
        "ema_ens": "qwen_latent_v2_ema_ens_%d.json" % args.n,
        "prev": "qwen_latent_v2_prev_%d.json" % args.n,
    }[args.method]
    out_path = root_path(args.out) if args.out else (HERE / default_out)
    log_path = out_path.with_suffix(".log")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tee = Tee(str(log_path))
    sys.stdout = tee
    sys.stderr = tee
    log = lambda msg: print(msg, flush=True)
    t_start = time.time()

    if args.method == "smoke":
        log("=== smoke (CPU only) ===")
        res = run_smoke(args, log)
        res["total_seconds"] = time.time() - t_start
        save_json(res, out_path)
        log("[smoke] all_passed=%s checks=%d failed=%s -> %s" %
            (res["all_passed"], len(res["checks"]), [c["name"] for c in res["checks"] if not c["ok"]], out_path))
        raise SystemExit(0 if res["all_passed"] else 2)

    device = resolve_device(args.device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    log("=== qwen_latent_v2 | method=%s | n=%d | device=%s | %s ===" %
        (args.method, args.n, device, time.strftime("%Y-%m-%d %H:%M:%S")))
    if device.startswith("cuda"):
        try:
            log("[gpu] %s | mem_allocated=%.2fGB mem_reserved=%.2fGB" %
                (torch.cuda.get_device_name(0), torch.cuda.memory_allocated() / 1e9, torch.cuda.memory_reserved() / 1e9))
        except Exception as e:  # noqa: BLE001
            log("[gpu] name query failed: %r" % (e,))

    m, tok, W, Wf, runner = load_qwen_env(args, device, log)
    selected, sel_meta, lo, hi = select_test(args, tok, log)
    cfg = base_config(args, lo, hi, device=device)
    cfg["_out_path"] = str(out_path)
    log("[prereg] T30: >17.0 = exceeds prev best, >=25.0 = token parity; T120: >67.0 = exceeds old P, >=77.0 = clearly, >=85.0 = token parity")
    log("[prereg] T120 gates: ensemble/EMA/ema_ens require T30 mean > 17.0; P_rev requires T30 mean >= 15.0")

    if args.method == "parity":
        res = do_parity(args, tok, selected, sel_meta, runner, cfg, log)
        res["config"].pop("_out_path", None)
        save_json(res, out_path)
        log("[parity] all_match=%s -> %s" % (res["all_match"], out_path))
        if not res["all_match"]:
            raise SystemExit(3)
        return
    if args.method == "ensemble":
        res = do_ensemble(args, tok, selected, sel_meta, runner, cfg, log)
    elif args.method in ("ema", "ema_ens"):
        res = do_ema(args, tok, selected, sel_meta, runner, cfg, log, ensemble=(args.method == "ema_ens"))
    elif args.method == "prev":
        res = do_prev(args, tok, selected, sel_meta, runner, cfg, log)
    else:
        raise SystemExit("unknown method")
    res["config"].pop("_out_path", None)
    res["total_seconds"] = time.time() - t_start
    res["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_json(res, out_path)
    log("[done] method=%s n=%d total=%.1fs -> %s (log %s)" % (args.method, args.n, res["total_seconds"], out_path, log_path))


if __name__ == "__main__":
    main()

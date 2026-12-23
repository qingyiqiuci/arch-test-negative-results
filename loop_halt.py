"""D3 (ROUND25_PLAN): adaptive halt on the #1b random-K pointer-chasing model.

Two training modes on the exact chase task/architecture (p=8, cycle (4,3,1), d=160,
top-1 MoE 4 experts, 3000 steps, 3 seeds):
  standard : loss at cycle K only (same as loop_chase.py chase_main)
  anytime  : loss at ALL cycles t=1..10 against the same target y=f^K(x0)
             (so every cycle has a usable answer / confidence for halting)

Halt criteria (per example, checked from t=1; if never triggered -> output t=10):
  conf : first t with max softmax prob >= tau
  stab : first t>=2 with cos(SEP hidden h_{t-1}, h_t) >= rho
  head : small MLP trained on calibration split A to predict "argmax at t is correct";
         first t with P_correct >= tau_h

Thresholds are selected on calibration split B only; the 2000-example test split is
evaluated once. Baselines: always_full (10 loops), always_K (K loops, read at K),
oracle_first_correct, oracle_sustained. Wall-clock: active-set dynamic loop with
CUDA events (median of 20 after 5 warmup); same function for all conditions.

Preregistration: loop_more2.md section D3. Outputs: loop_halt_runs.json,
loop_halt_summary.json, loop_halt_tables.md, loop_halt_ckpt_{mode}_s{seed}.pt.
No existing files are modified.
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

import loop_periodicity as LP
import loop_chase as LC

K_LIST = list(range(1, 11))
CONF_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
STAB_GRID = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
HEAD_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
CRITERIA = ["conf", "stab", "head"]
MODES = ["standard", "anytime"]


# --------------------------------------------------------------------------- model
class HaltChaseModel(LC.ChaseModel):
    """ChaseModel + forward_all returning per-cycle logits and SEP hidden states."""

    def forward_all(self, idx, K):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        x[:, -1] = x[:, -1] + self.k_emb(K)
        logits, states, auxes = [], [], []
        for k in range(1, self.Kmax + 1):
            sv = self.step_emb(torch.tensor([k], device=idx.device)) if self.step_emb is not None else None
            x, aux, route, pr = self.block(x, sv)
            hsep = x[:, -1]
            logits.append(self.head(self.ln_f(hsep)))
            states.append(hsep)
            auxes.append(aux)
        return torch.stack(logits, 0), torch.stack(states, 0), torch.stack(auxes, 0)


def make_model(args, device):
    return HaltChaseModel(p=args.p, seq_len=2 * args.p + 2, Kmax=args.kmax, d=args.d, n_heads=args.n_heads,
                          d_ff=args.d_ff, n_experts=args.experts, step_mode="none").to(device)


# --------------------------------------------------------------------------- training
def train_model(args, mode, seed, device, ckpt_path):
    """Exact loop_chase training recipe; 'standard' uses the inherited ChaseModel.forward,
    'anytime' uses forward_all and mean-over-cycles CE."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    (Xtr, Ktr, Ytr), _ = LC.build_data(p=args.p, seed=args.data_seed, n_rows=args.n_rows, n_test=args.n_test)
    Xtr, Ktr, Ytr = Xtr.to(device), Ktr.to(device), Ytr.to(device)
    model = make_model(args, device)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    N = Xtr.shape[0]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1000 + 19)
    ar = torch.arange(args.bs, device=device)
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            lr = args.lr * step / max(1, args.warmup)
        else:
            prog = (step - args.warmup) / max(1, args.steps - args.warmup)
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), generator=gen, device=device)
        xb, yb, Kb = Xtr[bi], Ytr[bi], Ktr[bi]
        if mode == "standard":
            out = model(xb, Kb)                       # inherited loop_chase.ChaseModel.forward
            loss = F.cross_entropy(out["logits"][Kb - 1, ar], yb) + args.aux_w * out["aux"]
        elif mode == "anytime":
            logits, _, auxes = model.forward_all(xb, Kb)
            ce = sum(F.cross_entropy(logits[t], yb) for t in range(logits.shape[0])) / float(logits.shape[0])
            loss = ce + args.aux_w * auxes.mean()
        else:
            raise ValueError(mode)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[halt {mode} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} "
                  f"elapsed {time.time() - t0:.1f}s", flush=True)
    meta = {"mode": mode, "seed": seed, "n_params": n_params, "n_train": int(N),
            "steps": args.steps, "train_seconds": time.time() - t0,
            "final_train_loss": float(np.mean(losses[-50:])), "device": str(device)}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_kwargs": {"p": args.p, "kmax": args.kmax, "d": args.d, "n_heads": args.n_heads,
                                 "d_ff": args.d_ff, "experts": args.experts},
                "meta": meta, "script": "loop_halt.py"}, ckpt_path)
    return model, meta


def load_model(args, device, ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mk = ck["model_kwargs"]
    model = HaltChaseModel(p=mk["p"], seq_len=2 * mk["p"] + 2, Kmax=mk["kmax"], d=mk["d"], n_heads=mk["n_heads"],
                           d_ff=mk["d_ff"], n_experts=mk["experts"], step_mode="none").to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["meta"]


# --------------------------------------------------------------------------- eval helpers
@torch.no_grad()
def forward_data(model, X, K, device, batch=512):
    """Run forward_all in chunks; return logits [T,B,p], states [T,B,d], preds [T,B]."""
    model.eval()
    out_logits, out_states = [], []
    for i in range(0, X.shape[0], batch):
        xb = X[i:i + batch].to(device)
        kb = K[i:i + batch].to(device)
        lg, st, _ = model.forward_all(xb, kb)
        out_logits.append(lg.float().cpu())
        out_states.append(st.float().cpu())
    logits = torch.cat(out_logits, 1)
    states = torch.cat(out_states, 1)
    return logits, states


def logit_feats(logits):
    """logits [T,B,p] -> p_max, entropy, top1-top2 margin, pred [T,B]."""
    probs = F.softmax(logits, -1)
    logp = F.log_softmax(logits, -1)
    pmax = probs.max(-1).values
    ent = -(probs * logp).sum(-1)
    top2 = logits.topk(2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    pred = logits.argmax(-1)
    return pmax, ent, margin, pred


def hidden_cos(states):
    """states [T,B,d] -> cos_prev [T,B] (cos[0] = -1: stability cannot halt at t=1)."""
    T = states.shape[0]
    cos = torch.full((T, states.shape[1]), -1.0, dtype=states.dtype)
    a = states[1:]
    b = states[:-1]
    cos[1:] = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-9)
    return cos


def halt_from_score(score, thr):
    """score [T,B]; halt at first t with score[t]>=thr; else T-1 (last cycle)."""
    T, B = score.shape
    hit = score >= thr
    any_ = hit.any(0)
    first = hit.long().argmax(0)
    return torch.where(any_, first, torch.full_like(first, T - 1))


def halt_stats(logits, y, halt_idx):
    """Accuracy of the selected cycle's argmax, mean loops, halt histogram."""
    T, B, _ = logits.shape
    ar = torch.arange(B, device=logits.device)
    sel = logits[halt_idx.long(), ar]
    pred = sel.argmax(-1)
    acc = float((pred == y).float().mean().item())
    loops = halt_idx.float() + 1.0
    hist = torch.bincount(halt_idx.long(), minlength=T).tolist()
    return {"acc": acc, "mean_loops": float(loops.mean().item()), "halt_hist": hist,
            "n_exact": int((pred == y).sum().item()), "n": int(B)}


def acc_by_cycle(logits, y):
    pred = logits.argmax(-1)
    return [float((pred[t] == y).float().mean().item()) for t in range(logits.shape[0])]


def acc_by_cycle_per_K(logits, y, K):
    out = []
    for t in range(logits.shape[0]):
        accs = []
        for k in K_LIST:
            m = K == k
            if m.any():
                accs.append(float((logits[t][m].argmax(-1) == y[m]).float().mean().item()))
        out.append(accs)
    return out


# --------------------------------------------------------------------------- learned halt head
class HaltHead(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def head_features(states, logits):
    """[T,B,d] + logits -> [T,B,F] with h_t, p_max, entropy, margin, cos_prev, t/10."""
    T, B, _ = states.shape
    pmax, ent, margin, _ = logit_feats(logits)
    cos = hidden_cos(states)
    tt = (torch.arange(1, T + 1, dtype=states.dtype).view(T, 1) / 10.0).expand(T, B)
    feats = torch.cat([states,
                       pmax[..., None], ent[..., None], margin[..., None],
                       cos[..., None], tt[..., None]], dim=-1)
    return feats


def train_halt_head(feats, labels, seed, epochs=20, hidden=64, lr=1e-3, wd=1e-4, bs=512):
    """feats [T,B,F], labels [T,B] bool ("argmax correct at cycle t")."""
    Fdim = feats.shape[-1]
    X = feats.reshape(-1, Fdim).float()
    Y = labels.reshape(-1).float()
    mean = X.mean(0)
    std = X.std(0).clamp_min(1e-6)
    Xn = (X - mean) / std
    device = X.device
    torch.manual_seed(seed * 1000 + 7)
    head = HaltHead(Fdim, hidden).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 1000 + 7)
    N = X.shape[0]
    with torch.enable_grad():          # caller may be inside torch.no_grad()
        for ep in range(epochs):
            perm = torch.randperm(N, generator=gen, device=device)
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                out = head(Xn[idx])
                loss = F.binary_cross_entropy_with_logits(out, Y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    head.eval()
    return {"head": head, "mean": mean, "std": std}


def head_predict(hobj, feats):
    head, mean, std = hobj["head"], hobj["mean"], hobj["std"]
    T, B, Fdim = feats.shape
    with torch.no_grad():
        x = ((feats.reshape(-1, Fdim).float() - mean) / std)
        p = torch.sigmoid(head(x)).view(T, B)
    return p


# --------------------------------------------------------------------------- dynamic inference / timing
@torch.no_grad()
def inference_dynamic(model, X, K, halt_idx):
    """Active-set dynamic loop: at each cycle only process examples not yet halted.
    Returns logits of the selected cycle for every example [B,p]."""
    device = X.device
    B, T = X.shape
    x = model.emb(X) + model.pos(torch.arange(T, device=device))[None]
    x[:, -1] = x[:, -1] + model.k_emb(K)
    out = torch.empty(B, model.p, device=device)
    active = torch.arange(B, device=device)
    for t in range(1, model.Kmax + 1):
        xa, aux, route, pr = model.block(x[active])
        x[active] = xa
        logits_t = model.head(model.ln_f(xa[:, -1]))
        stop = halt_idx[active] == (t - 1)          # halt_idx is 0-based cycle index
        out[active[stop]] = logits_t[stop]
        active = active[~stop]
        if active.numel() == 0:
            break
    return out


def bench_dynamic(model, X, K, halt_idx, repeats=20, warmup=5):
    model.eval()
    for _ in range(warmup):
        inference_dynamic(model, X, K, halt_idx)
    if X.is_cuda:
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            inference_dynamic(model, X, K, halt_idx)
            e1.record()
            torch.cuda.synchronize()
            times.append(float(e0.elapsed_time(e1)))
        return float(np.median(times)), float(np.mean(times))
    else:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            inference_dynamic(model, X, K, halt_idx)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times)), float(np.mean(times))


def bench_interleaved(model, X, K, halt_map, rounds=20, warmup=3):
    """Round-robin timing of all conditions (one call per condition per round) to reduce
    drift bias when the GPU is shared. Returns per-condition median/mean/min/max ms."""
    model.eval()
    names = list(halt_map.keys())
    for _ in range(warmup):
        for n in names:
            inference_dynamic(model, X, K, halt_map[n])
    res = {n: [] for n in names}
    if X.is_cuda:
        torch.cuda.synchronize()
        for _r in range(rounds):
            for n in names:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                inference_dynamic(model, X, K, halt_map[n])
                e1.record()
                torch.cuda.synchronize()
                res[n].append(float(e0.elapsed_time(e1)))
    else:
        for _r in range(rounds):
            for n in names:
                t0 = time.perf_counter()
                inference_dynamic(model, X, K, halt_map[n])
                res[n].append((time.perf_counter() - t0) * 1000.0)
    out = {}
    for n in names:
        a = np.asarray(res[n], dtype=np.float64)
        out[n] = {"median_ms": float(np.median(a)), "mean_ms": float(a.mean()),
                  "min_ms": float(a.min()), "max_ms": float(a.max()),
                  "rounds": int(rounds), "values_ms": [float(v) for v in a]}
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--modes", default="standard,anytime")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--calA_n", type=int, default=3000)
    ap.add_argument("--calB_n", type=int, default=1500)
    ap.add_argument("--head_epochs", type=int, default=20)
    ap.add_argument("--timing_repeats", type=int, default=20)
    ap.add_argument("--timing_rounds", type=int, default=20)
    ap.add_argument("--timing_warmup", type=int, default=3)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default="loop_halt_runs.json")
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--force_train", action="store_true")
    args = ap.parse_args()

    if args.device == "cpu":
        LP.DEV = LC.DEV = "cpu"
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cuda not available")
        LP.DEV = LC.DEV = "cuda"
    else:
        LP.DEV = LC.DEV = ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(LC.DEV)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (HERE / "loop_halt_ckpt")
    if not ckpt_dir.is_absolute():
        ckpt_dir = HERE / ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sum_path = str(out_path).replace("_runs.json", "_summary.json")
    tables_path = str(out_path).replace("_runs.json", "_tables.md")
    seeds = [int(s) for s in args.seeds.split(",")]
    modes = [m for m in args.modes.split(",") if m]

    # ---------------- data: main test, calibration A (head train), calibration B (threshold select)
    print(f"device={device} modes={modes} seeds={seeds}", flush=True)
    _, (Xte, Kte, Yte) = LC.build_data(p=args.p, seed=args.data_seed, n_rows=args.n_rows, n_test=args.n_test)
    _, (XcA, KcA, YcA) = LC.build_data(p=args.p, seed=101, n_rows=args.calA_n, n_test=args.calA_n)
    _, (XcB, KcB, YcB) = LC.build_data(p=args.p, seed=102, n_rows=args.calB_n, n_test=args.calB_n)
    print(f"main test {Xte.shape[0]}; calA(head) {XcA.shape[0]}; calB(threshold) {XcB.shape[0]}", flush=True)

    runs = []
    if out_path.exists():
        try:
            runs = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            runs = []

    for mode in modes:
        for seed in seeds:
            run_key = (mode, seed)
            if any(r["mode"] == mode and r["seed"] == seed for r in runs):
                runs = [r for r in runs if not (r["mode"] == mode and r["seed"] == seed)]
            ckpt_path = ckpt_dir / f"halt_ckpt_{mode}_s{seed}.pt"
            print(f"=== halt {mode} seed {seed} ===", flush=True)
            if ckpt_path.exists() and not args.force_train:
                model, meta = load_model(args, device, ckpt_path)
                print(f"[{mode} s{seed}] loaded {ckpt_path.name}", flush=True)
            else:
                if args.eval_only:
                    raise FileNotFoundError(f"no checkpoint {ckpt_path}")
                model, meta = train_model(args, mode, seed, device, ckpt_path)
                print(f"[{mode} s{seed}] saved {ckpt_path.name}; train_s={meta['train_seconds']:.1f} "
                      f"loss={meta['final_train_loss']:.4f} params={meta['n_params']}", flush=True)
            model.eval()

            # ---------------- forward on test / calA / calB
            with torch.no_grad():
                lg_te, st_te = forward_data(model, Xte, Kte, device)
                lg_A, st_A = forward_data(model, XcA, KcA, device)
                lg_B, st_B = forward_data(model, XcB, KcB, device)
                y_te = Yte.cpu().long(); y_A = YcA.cpu().long(); y_B = YcB.cpu().long()
                K_te = Kte.cpu().long(); K_A = KcA.cpu().long(); K_B = KcB.cpu().long()
                T = lg_te.shape[0]

                # basic curves
                acc_cyc_te = acc_by_cycle(lg_te, y_te)
                acc_cyc_perK_te = acc_by_cycle_per_K(lg_te, y_te, K_te)
                acc_at_K = [acc_cyc_perK_te[k - 1][k - 1] for k in K_LIST]      # read cycle K on rows with K
                preds_te = lg_te.argmax(-1)

                # features & halt scores
                pmax_te, ent_te, margin_te, _ = logit_feats(lg_te)
                cos_te = hidden_cos(st_te)
                pmax_B, ent_B, margin_B, _ = logit_feats(lg_B)
                cos_B = hidden_cos(st_B)

                # learn head on A, evaluate on B / test
                feats_A = head_features(st_A, lg_A)
                labels_A = (lg_A.argmax(-1) == y_A[None]).float()
                hobj = train_halt_head(feats_A, labels_A, seed, epochs=args.head_epochs)
                p_head_B = head_predict(hobj, head_features(st_B, lg_B))
                p_head_te = head_predict(hobj, head_features(st_te, lg_te))

                # ---------------- calibration B: evaluate grids + select thresholds
                base_B = {
                    "full10": halt_stats(lg_B, y_B, torch.full_like(y_B, T - 1)),
                    "always_K": halt_stats(lg_B, y_B, (K_B - 1).long()),
                }
                # oracles on B (for reporting)
                correct_B = (lg_B.argmax(-1) == y_B[None])
                has_B = correct_B.any(0)
                first_B = correct_B.long().argmax(0)
                orc_first_B = torch.where(has_B, first_B, torch.full_like(first_B, T - 1))
                suffix_B = correct_B.flip(0).long().cumprod(0).flip(0).bool()
                has2_B = suffix_B.any(0)
                first2_B = suffix_B.long().argmax(0)
                orc_sust_B = torch.where(has2_B, first2_B, torch.full_like(first2_B, T - 1))
                base_B["oracle_first_correct"] = halt_stats(lg_B, y_B, orc_first_B)
                base_B["oracle_sustained"] = halt_stats(lg_B, y_B, orc_sust_B)
                bar = max(base_B["full10"]["acc"], base_B["always_K"]["acc"]) - 0.005

                scores_B = {"conf": pmax_B, "stab": cos_B, "head": p_head_B}
                scores_te = {"conf": pmax_te, "stab": cos_te, "head": p_head_te}
                grids = {"conf": CONF_GRID, "stab": STAB_GRID, "head": HEAD_GRID}
                calB = {"full10": base_B["full10"], "always_K": base_B["always_K"],
                        "oracle_first_correct": base_B["oracle_first_correct"],
                        "oracle_sustained": base_B["oracle_sustained"],
                        "bar": float(bar), "criteria": {}}
                selected = {}
                for crit in CRITERIA:
                    g = grids[crit]
                    accs, loops = [], []
                    for thr in g:
                        hi = halt_from_score(scores_B[crit], thr)
                        st = halt_stats(lg_B, y_B, hi)
                        accs.append(st["acc"]); loops.append(st["mean_loops"])
                    valid = [i for i in range(len(g)) if accs[i] >= bar - 1e-9]
                    if valid:
                        best_i = min(valid, key=lambda i: (round(loops[i], 9), -accs[i]))
                        valid_flag = True
                    else:
                        best_i = int(np.argmax(accs))
                        valid_flag = False
                    selected[crit] = {"threshold": float(g[best_i]), "grid_index": int(best_i),
                                      "valid": bool(valid_flag),
                                      "val_acc": float(accs[best_i]), "val_mean_loops": float(loops[best_i])}
                    calB["criteria"][crit] = {"grid": g, "acc": accs, "mean_loops": loops,
                                              "selected": selected[crit]}

                # ---------------- test: evaluate (once) at selected thresholds + full grids
                correct_te = (lg_te.argmax(-1) == y_te[None])
                has_te = correct_te.any(0)
                first_te = correct_te.long().argmax(0)
                orc_first_te = torch.where(has_te, first_te, torch.full_like(first_te, T - 1))
                suffix_te = correct_te.flip(0).long().cumprod(0).flip(0).bool()
                has2_te = suffix_te.any(0)
                first2_te = suffix_te.long().argmax(0)
                orc_sust_te = torch.where(has2_te, first2_te, torch.full_like(first2_te, T - 1))
                test = {
                    "full10": halt_stats(lg_te, y_te, torch.full_like(y_te, T - 1)),
                    "always_K": halt_stats(lg_te, y_te, (K_te - 1).long()),
                    "oracle_first_correct": halt_stats(lg_te, y_te, orc_first_te),
                    "oracle_sustained": halt_stats(lg_te, y_te, orc_sust_te),
                    "acc_by_cycle_allK": acc_cyc_te,
                    "acc_by_cycle_perK": acc_cyc_perK_te,
                    "acc_at_cycleK": acc_at_K,
                    "criteria": {},
                }
                selected_hi = {}
                for crit in CRITERIA:
                    thr = selected[crit]["threshold"]
                    hi = halt_from_score(scores_te[crit], thr)
                    selected_hi[crit] = hi
                    st = halt_stats(lg_te, y_te, hi)
                    # full grid on test (descriptive only)
                    g = grids[crit]
                    gacc, gloops = [], []
                    for t2 in g:
                        hi2 = halt_from_score(scores_te[crit], t2)
                        s2 = halt_stats(lg_te, y_te, hi2)
                        gacc.append(s2["acc"]); gloops.append(s2["mean_loops"])
                    test["criteria"][crit] = {
                        "selected_threshold": float(thr), "valid_threshold": selected[crit]["valid"],
                        "acc": st["acc"], "mean_loops": st["mean_loops"], "halt_hist": st["halt_hist"],
                        "n_exact": st["n_exact"], "n": st["n"],
                        "grid_thresholds": g, "grid_acc": gacc, "grid_mean_loops": gloops,
                    }

                # ---------------- wall-clock: round-robin interleaved across conditions
                Xte_d, Kte_d = Xte.to(device), Kte.to(device)
                halt_map = {"full10": torch.full_like(K_te, T - 1).to(device),
                            "always_K": (K_te - 1).long().to(device)}
                for crit in CRITERIA:
                    halt_map[crit] = selected_hi[crit].to(device)
                raw_t = bench_interleaved(model, Xte_d, Kte_d, halt_map,
                                          rounds=args.timing_rounds, warmup=args.timing_warmup)
                loops_map = {"full10": 10.0, "always_K": float(test["always_K"]["mean_loops"])}
                for crit in CRITERIA:
                    loops_map[crit] = float(test["criteria"][crit]["mean_loops"])
                timing = {}
                for k in halt_map:
                    timing[k] = {"median_ms": raw_t[k]["median_ms"], "mean_ms": raw_t[k]["mean_ms"],
                                 "min_ms": raw_t[k]["min_ms"], "max_ms": raw_t[k]["max_ms"],
                                 "mean_loops": loops_map[k], "rounds": raw_t[k]["rounds"],
                                 "values_ms": raw_t[k]["values_ms"]}
                for crit in CRITERIA:
                    timing[crit]["threshold"] = test["criteria"][crit]["selected_threshold"]
                    timing[crit]["vs_always_K"] = float(timing[crit]["median_ms"] / timing["always_K"]["median_ms"])
                    timing[crit]["vs_full10"] = float(timing[crit]["median_ms"] / timing["full10"]["median_ms"])
                timing["always_K"]["vs_full10"] = float(timing["always_K"]["median_ms"] / timing["full10"]["median_ms"])

            run = {"mode": mode, "seed": seed, "meta": meta, "selected": selected,
                   "calB": calB, "test": test, "timing": timing}
            runs = [r for r in runs if not (r["mode"] == mode and r["seed"] == seed)]
            runs.append(run)
            json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"[{mode} s{seed}] test full10 %.3f K@K %.3f alwaysK %.3f | " % (
                test["full10"]["acc"], float(np.mean(acc_at_K)), test["always_K"]["acc"]) +
                  " | ".join(f"{c}: thr={selected[c]['threshold']:.4g} acc={test['criteria'][c]['acc']:.3f} "
                             f"loops={test['criteria'][c]['mean_loops']:.2f}" for c in CRITERIA) +
                  f" | ms full={timing['full10']['median_ms']:.2f} K={timing['always_K']['median_ms']:.2f}", flush=True)

    # ---------------- aggregate
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "prereg": "loop_more2.md section D3 (written 2026-12-23 06:45, before runs)",
               "config": vars(args), "modes": modes, "seeds": seeds,
               "aggregate": {}}
    for mode in modes:
        rs = [r for r in runs if r["mode"] == mode]
        if not rs:
            continue
        out = {"n_seeds": len(rs), "train": {}, "test": {}, "calB": {}, "timing": {}, "selected": {}}
        out["train"] = {
            "acc_at_cycleK_mean": np.mean([r["test"]["acc_at_cycleK"] for r in rs], 0).tolist(),
            "acc_at_cycleK_sd": (np.std([r["test"]["acc_at_cycleK"] for r in rs], 0, ddof=1).tolist() if len(rs) > 1 else [0.0] * 10),
            "acc_by_cycle_allK_mean": np.mean([r["test"]["acc_by_cycle_allK"] for r in rs], 0).tolist(),
            "acc_by_cycle_allK_sd": (np.std([r["test"]["acc_by_cycle_allK"] for r in rs], 0, ddof=1).tolist() if len(rs) > 1 else [0.0] * 10),
            "train_seconds": [r["meta"]["train_seconds"] for r in rs],
            "final_train_loss": [r["meta"]["final_train_loss"] for r in rs],
            "n_params": rs[0]["meta"]["n_params"],
        }
        # test baselines
        for b in ["full10", "always_K", "oracle_first_correct", "oracle_sustained"]:
            out["test"][b] = {
                "acc_mean": float(np.mean([r["test"][b]["acc"] for r in rs])),
                "acc_sd": float(np.std([r["test"][b]["acc"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                "mean_loops_mean": float(np.mean([r["test"][b]["mean_loops"] for r in rs])),
                "per_seed_acc": [r["test"][b]["acc"] for r in rs],
                "per_seed_loops": [r["test"][b]["mean_loops"] for r in rs],
            }
        for b in ["full10", "always_K", "oracle_first_correct", "oracle_sustained"]:
            out["calB"][b] = {"acc_mean": float(np.mean([r["calB"][b]["acc"] for r in rs])),
                              "mean_loops_mean": float(np.mean([r["calB"][b]["mean_loops"] for r in rs]))}
        for crit in CRITERIA:
            out["test"][crit] = {
                "threshold_per_seed": [r["selected"][crit]["threshold"] for r in rs],
                "valid_per_seed": [r["selected"][crit]["valid"] for r in rs],
                "acc_mean": float(np.mean([r["test"]["criteria"][crit]["acc"] for r in rs])),
                "acc_sd": float(np.std([r["test"]["criteria"][crit]["acc"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                "mean_loops_mean": float(np.mean([r["test"]["criteria"][crit]["mean_loops"] for r in rs])),
                "per_seed_acc": [r["test"]["criteria"][crit]["acc"] for r in rs],
                "per_seed_loops": [r["test"]["criteria"][crit]["mean_loops"] for r in rs],
                "halt_hist_mean": np.mean([r["test"]["criteria"][crit]["halt_hist"] for r in rs], 0).tolist(),
            }
            out["timing"][crit] = {
                "median_ms_mean": float(np.mean([r["timing"][crit]["median_ms"] for r in rs])),
                "median_ms_sd": float(np.std([r["timing"][crit]["median_ms"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                "vs_always_K_mean": float(np.mean([r["timing"][crit]["vs_always_K"] for r in rs])),
                "vs_full10_mean": float(np.mean([r["timing"][crit]["vs_full10"] for r in rs])),
            }
        for b in ["full10", "always_K"]:
            out["timing"][b] = {
                "median_ms_mean": float(np.mean([r["timing"][b]["median_ms"] for r in rs])),
                "median_ms_sd": float(np.std([r["timing"][b]["median_ms"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
            }
        out["timing"]["always_K"]["vs_full10_mean"] = float(np.mean([r["timing"]["always_K"]["vs_full10"] for r in rs]))
        summary["aggregate"][mode] = out

    # ---------------- prereg effectiveness verdict (anytime model is the primary)
    verdict = {"primary_mode": "anytime", "criteria": {}}
    if "anytime" in summary["aggregate"]:
        a = summary["aggregate"]["anytime"]
        ak = a["test"]["always_K"]["acc_mean"]
        f10 = a["test"]["full10"]["acc_mean"]
        ak_ms = a["timing"]["always_K"]["median_ms_mean"]
        for crit in CRITERIA:
            acc = a["test"][crit]["acc_mean"]
            loops = a["test"][crit]["mean_loops_mean"]
            ms = a["timing"][crit]["median_ms_mean"]
            cond = bool(acc >= ak - 0.005 - 1e-12 and acc >= f10 - 0.005 - 1e-12 and
                        loops <= 5.0 + 1e-12 and ms <= 0.95 * ak_ms + 1e-9)
            verdict["criteria"][crit] = {
                "acc": acc, "mean_loops": loops, "median_ms": ms,
                "vs_always_K_acc_margin": float(acc - ak), "vs_full10_acc_margin": float(acc - f10),
                "loops_saved_vs_always_K": float(5.5 - loops),
                "wall_ratio_vs_always_K": float(ms / ak_ms),
                "effective": cond,
            }
        verdict["effective"] = bool(any(v["effective"] for v in verdict["criteria"].values()))
        verdict["effective_criteria"] = [c for c, v in verdict["criteria"].items() if v["effective"]]
        # secondary vs full10
        verdict["secondary_vs_full10"] = {
            c: {"acc_ok": bool(a["test"][c]["acc_mean"] >= f10 - 0.005 - 1e-12),
                "loops_ok": bool(a["test"][c]["mean_loops_mean"] < 9.0),
                "wall_ok": bool(a["timing"][c]["median_ms_mean"] <= 0.90 * a["timing"]["full10"]["median_ms_mean"] + 1e-9)}
            for c in CRITERIA
        }
    summary["verdict"] = verdict

    json.dump(summary, open(sum_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # markdown tables
    L = ["### D3 adaptive halt（test 2000；3 seeds 均值）\n"]
    for mode in modes:
        if mode not in summary["aggregate"]:
            continue
        a = summary["aggregate"][mode]
        L.append(f"**{mode}**\n")
        L.append("| condition | test acc | mean loops | median wall ms | vs always_K |")
        L.append("|---|---:|---:|---:|---:|")
        for b in ["full10", "always_K", "oracle_first_correct", "oracle_sustained"]:
            ms = a["timing"].get(b, {}).get("median_ms_mean")
            ms_s = f"{ms:.2f}" if ms is not None else "-"
            ratio = "" if b in ("oracle_first_correct", "oracle_sustained") else f"{a['timing'][b]['median_ms_mean'] / a['timing']['always_K']['median_ms_mean']:.3f}"
            L.append(f"| {b} | {a['test'][b]['acc_mean']:.4f}±{a['test'][b]['acc_sd']:.4f} | {a['test'][b]['mean_loops_mean']:.2f} | {ms_s} | {ratio} |")
        for c in CRITERIA:
            t = a["test"][c]; tm = a["timing"][c]
            L.append(f"| {c} | {t['acc_mean']:.4f}±{t['acc_sd']:.4f} | {t['mean_loops_mean']:.2f} | {tm['median_ms_mean']:.2f} | {tm['vs_always_K_mean']:.3f} |")
        L.append("")
        L.append("acc by cycle (all K): " + " ".join(f"{v:.3f}" for v in a["train"]["acc_by_cycle_allK_mean"]))
        L.append("")
        L.append("acc at cycle K: " + " ".join(f"{v:.3f}" for v in a["train"]["acc_at_cycleK_mean"]))
        L.append("")
    L.append("verdict: " + json.dumps(summary["verdict"], ensure_ascii=False))
    open(tables_path, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("saved", out_path, sum_path, tables_path, flush=True)
    print("VERDICT:", json.dumps(summary["verdict"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

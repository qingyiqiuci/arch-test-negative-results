"""D4 (ROUND25_PLAN): K>10 extrapolation + k_emb OOD control for the #1b chase task.

Setup: #1b pointer-chasing (p=8, cycle (4,3,1), d=160, top-1 MoE 4 experts, 3000 steps,
3 seeds) but the model always runs Kmax=12 loops.
  - train K in 1..10 (random or fixed-K), test K=1..10 (existing 200/K test rows) plus
    extra K=11,12 test rows (200/K, fresh tables).
  - fixed-K=3/6/9 models (learned k_emb, table size 13; only the trainK row is trained)
    are evaluated by readout cycle t=1..12 under
       (i)  k_emb(t)        : standard; t != trainK is an OOD k_emb row
       (ii) k_emb(trainK)   : in-distribution K input, readout loop still t
    -> tests whether the fixed-K phase-lock peak is caused by k_emb OOD.
  - random-K models (train K=1..10) are evaluated at cycles t=1..11..12:
       learned k_emb : K=11/12 are OOD k_emb rows + unseen readout cycles
       sin k_emb     : deterministic sinusoidal K features -> Linear(d,d) (K=11/12 are
                       NOT OOD in the K-encoding); isolates embedding OOD from loop extrapolation
  - optional reference random_allk: random-K trained on K=1..12 (in-distribution ceiling).

Preregistration: loop_more2.md section D4. Outputs: loop_extrap_runs.json,
loop_extrap_summary.json, loop_extrap_ckpt_{name}_s{seed}.pt. No existing files modified.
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
from loop_chase import build_data

CFG_SPECS = [
    # name, mode, fixed_k, kemb, train_kmin, train_kmax
    ("fixed3", "fixed", 3, "learned", 1, 10),
    ("fixed6", "fixed", 6, "learned", 1, 10),
    ("fixed9", "fixed", 9, "learned", 1, 10),
    ("random_learned", "random", None, "learned", 1, 10),
    ("random_sin", "random", None, "sin", 1, 10),
    ("random_allk", "random", None, "learned", 1, 12),
]
ALL_CFGS = [c[0] for c in CFG_SPECS]
CFG_BY_NAME = {c[0]: c for c in CFG_SPECS}
T_LIST = list(range(1, 13))


class ExtrapChaseModel(LC.ChaseModel):
    """ChaseModel with Kmax=12 and either learned k_emb or sinusoidal K features -> Linear.

    Initialisation trick: call super().__init__ with Kmax=10 (the #1b architecture) so that
    all shared parameters (emb/pos/block/ln_f/head) get exactly the same RNG stream / init as
    the Round-22 fixed-K / random-K models; then extend the learned k_emb table by appending
    rows 11,12 (OOD rows, never used in training).  Hence fixed3/6/9 and random_learned should
    REPRODUCE the Round-22 per-seed accuracies at their trained/seen cycles (checked in summary).
    For the sin variant k_emb is replaced by sinusoidal features -> Linear(d,d) (created after
    the shared params, so shared init stays identical to the learned variants).
    """

    def __init__(self, p=8, seq_len=18, Kmax=12, d=160, n_heads=4, d_ff=256, n_experts=4,
                 kemb_mode="learned"):
        super().__init__(p=p, seq_len=seq_len, Kmax=10, d=d, n_heads=n_heads, d_ff=d_ff,
                         n_experts=n_experts, step_mode="none")
        self.kemb_mode = kemb_mode
        self.Kmax = Kmax
        old_w = self.k_emb.weight.detach().clone()                 # [11, d]
        if kemb_mode == "learned":
            extra = torch.empty(Kmax + 1 - old_w.shape[0], d).normal_(0.0, 0.02)   # rows 11,12
            new_w = torch.cat([old_w, extra], 0)
            self.k_emb = nn.Embedding(Kmax + 1, d, _weight=new_w)
        elif kemb_mode == "sin":
            self.k_emb = None
            self.k_proj = nn.Linear(d, d)
            nn.init.normal_(self.k_proj.weight, std=0.02)
            nn.init.zeros_(self.k_proj.bias)
            # fixed sinusoidal frequencies for K (not learnable); 1..Kmax+4 all defined
            i = torch.arange(0, d, 2).float()
            self.register_buffer("_k_freq", torch.exp(i * (-math.log(10000.0) / d)))
        else:
            raise ValueError(kemb_mode)

    def kvec(self, K):
        """K: long tensor [B] -> [B,d] vector injected at SEP."""
        if self.kemb_mode == "learned":
            return self.k_emb(K)
        ang = K.float()[:, None] * self._k_freq[None, :]      # [B, d/2]
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)   # [B, d]
        return self.k_proj(feat)

    def forward_with_kvec(self, idx, kvec):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        x[:, -1] = x[:, -1] + kvec
        logits, auxes = [], []
        for k in range(1, self.Kmax + 1):
            sv = self.step_emb(torch.tensor([k], device=idx.device)) if self.step_emb is not None else None
            x, aux, route, pr = self.block(x, sv)
            logits.append(self.head(self.ln_f(x[:, -1])))
            auxes.append(aux)
        return torch.stack(logits, 0), torch.stack(auxes, 0)

    def forward(self, idx, K):
        logits, auxes = self.forward_with_kvec(idx, self.kvec(K))
        # match the Round-22 recipe: chase_main (Kmax=10) used the load-balance aux of loop 10.
        aux = auxes[9] if auxes.shape[0] >= 10 else auxes[-1]
        return {"logits": logits, "aux": aux}


def make_model(args, kemb_mode, device):
    return ExtrapChaseModel(p=args.p, seq_len=2 * args.p + 2, Kmax=args.kmax, d=args.d,
                            n_heads=args.n_heads, d_ff=args.d_ff, n_experts=args.experts,
                            kemb_mode=kemb_mode).to(device)


def get_data(args):
    """Returns dict: train_main, test_by_t (t=1..12), extra train rows for K=11/12."""
    (Xtr, Ktr, Ytr), (Xte, Kte, Yte) = build_data(p=args.p, seed=args.data_seed, n_rows=args.n_rows,
                                                  n_test=args.n_test)
    # extra rows for K=11,12: test = extrap_n (200 per K with extrap_n=400); extra train for allk
    n_total_extra = args.extrap_n + args.extra_train_n
    (Xex, Kex, Yex), (Xev, Kev, Yev) = build_data(Ks=(11, 12), p=args.p, seed=101, n_rows=n_total_extra,
                                                  n_test=args.extrap_n)
    by_t = {}
    for t in T_LIST:
        if t <= 10:
            m = Kte == t
            by_t[t] = (Xte[m], Yte[m])
        else:
            m = Kev == t
            by_t[t] = (Xev[m], Yev[m])
    return {"train": (Xtr, Ktr, Ytr), "extra_train": (Xex, Kex, Yex), "test_by_t": by_t}


def train_model(args, name, seed, device, ckpt_path, data):
    spec = CFG_BY_NAME[name]
    _, mode, fixed_k, kemb, kmin, kmax = spec
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    Xtr, Ktr, Ytr = data["train"]
    if mode == "random" and kmax == 12:
        Xe, Ke, Ye = data["extra_train"]
        Xtr = torch.cat([Xtr, Xe], 0); Ktr = torch.cat([Ktr, Ke], 0); Ytr = torch.cat([Ytr, Ye], 0)
    keep = (Ktr >= kmin) & (Ktr <= kmax)
    if mode == "fixed":
        keep = Ktr == fixed_k
    Xtr, Ktr, Ytr = Xtr[keep].to(device), Ktr[keep].to(device), Ytr[keep].to(device)
    N = Xtr.shape[0]
    model = make_model(args, kemb, device)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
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
        out = model(xb, Kb)
        loss = F.cross_entropy(out["logits"][Kb - 1, ar], yb) + args.aux_w * out["aux"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[extrap {name} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} "
                  f"elapsed {time.time() - t0:.1f}s", flush=True)
    meta = {"name": name, "mode": mode, "fixed_k": fixed_k, "kemb_mode": kemb, "seed": seed,
            "n_params": n_params, "n_train": int(N), "steps": args.steps,
            "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
            "device": str(device)}
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_kwargs": {"p": args.p, "kmax": args.kmax, "d": args.d, "n_heads": args.n_heads,
                                 "d_ff": args.d_ff, "experts": args.experts, "kemb_mode": kemb},
                "meta": meta, "script": "loop_extrap.py"}, ckpt_path)
    return model, meta


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mk = ck["model_kwargs"]
    model = ExtrapChaseModel(p=mk["p"], seq_len=2 * mk["p"] + 2, Kmax=mk["kmax"], d=mk["d"],
                             n_heads=mk["n_heads"], d_ff=mk["d_ff"], n_experts=mk["experts"],
                             kemb_mode=mk["kemb_mode"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["meta"]


@torch.no_grad()
def eval_acc_curve(model, data, device, mode, kemb_mode, fixed_k=None):
    """Evaluate accuracy by readout cycle t=1..12.
    Standard condition: rows with target K=t, inject kvec(t), read logits[t-1].
    For fixed models also kemb_ctrl: rows with target K=t, inject kvec(fixed_k), read logits[t-1].
    """
    model.eval()
    by_t = data["test_by_t"]
    out = {"acc_std": [], "nll_std": []}
    if mode == "fixed":
        out["acc_kembctrl"] = []
        out["nll_kembctrl"] = []
    for t in T_LIST:
        X, Y = by_t[t]
        Xd, Yd = X.to(device), Y.to(device)
        B = Xd.shape[0]
        kt = torch.full((B,), t, device=device, dtype=torch.long)
        lg, _ = model.forward_with_kvec(Xd, model.kvec(kt))
        sel = lg[t - 1].float()
        out["acc_std"].append(float((sel.argmax(-1) == Yd).float().mean().item()))
        out["nll_std"].append(float(F.cross_entropy(sel, Yd).item()))
        if mode == "fixed":
            kc = torch.full((B,), fixed_k, device=device, dtype=torch.long)
            lg2, _ = model.forward_with_kvec(Xd, model.kvec(kc))
            sel2 = lg2[t - 1].float()
            out["acc_kembctrl"].append(float((sel2.argmax(-1) == Yd).float().mean().item()))
            out["nll_kembctrl"].append(float(F.cross_entropy(sel2, Yd).item()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(ALL_CFGS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--p", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--n_rows", type=int, default=40000)
    ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--extrap_n", type=int, default=400, help="extra test rows for K=11,12 (200/K)")
    ap.add_argument("--extra_train_n", type=int, default=7600, help="extra train rows for K=11,12 (random_allk only)")
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=160)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--experts", type=int, default=4)
    ap.add_argument("--aux_w", type=float, default=0.02)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--out", default="loop_extrap_runs.json")
    ap.add_argument("--ckpt_dir", default="loop_extrap_ckpt")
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
    ckpt_dir = Path(args.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = HERE / ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sum_path = str(out_path).replace("_runs.json", "_summary.json")
    tables_path = str(out_path).replace("_runs.json", "_tables.md")
    configs = [c for c in args.configs.split(",") if c]
    seeds = [int(s) for s in args.seeds.split(",")]
    print(f"device={device} configs={configs} seeds={seeds}", flush=True)

    data = get_data(args)
    print("test rows per K:", {t: int(data["test_by_t"][t][0].shape[0]) for t in T_LIST}, flush=True)

    runs = []
    if out_path.exists():
        try:
            runs = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            runs = []

    for name in configs:
        spec = CFG_BY_NAME[name]
        _, mode, fixed_k, kemb, kmin, kmax = spec
        for seed in seeds:
            ckpt_path = ckpt_dir / f"extrap_ckpt_{name}_s{seed}.pt"
            print(f"=== extrap {name} seed {seed} ===", flush=True)
            if ckpt_path.exists() and not args.force_train:
                model, meta = load_model(ckpt_path, device)
                print(f"[{name} s{seed}] loaded {ckpt_path.name}", flush=True)
            else:
                if args.eval_only:
                    raise FileNotFoundError(str(ckpt_path))
                model, meta = train_model(args, name, seed, device, ckpt_path, data)
                print(f"[{name} s{seed}] saved; train_s={meta['train_seconds']:.1f} "
                      f"loss={meta['final_train_loss']:.4f} params={meta['n_params']}", flush=True)
            ev = eval_acc_curve(model, data, device, mode, kemb, fixed_k=fixed_k)
            run = {"name": name, "mode": mode, "fixed_k": fixed_k, "kemb_mode": kemb,
                   "seed": seed, "meta": meta, "eval": ev}
            runs = [r for r in runs if not (r["name"] == name and r["seed"] == seed)]
            runs.append(run)
            json.dump(runs, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            msg = f"[{name} s{seed}] acc_std " + " ".join(f"{v:.3f}" for v in ev["acc_std"])
            if mode == "fixed":
                msg += " | kembctrl " + " ".join(f"{v:.3f}" for v in ev["acc_kembctrl"])
            print(msg, flush=True)

    # ---------------- aggregate
    agg = {}
    for name in configs:
        rs = [r for r in runs if r["name"] == name]
        if not rs:
            continue
        _, mode, fixed_k, kemb, kmin, kmax = CFG_BY_NAME[name]
        A = np.array([r["eval"]["acc_std"] for r in rs], dtype=np.float64)
        out = {"n_seeds": len(rs), "seeds": [r["seed"] for r in rs], "mode": mode, "fixed_k": fixed_k,
               "kemb_mode": kemb, "n_params": rs[0]["meta"]["n_params"],
               "acc_std_mean": A.mean(0).tolist(),
               "acc_std_sd": (A.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * 12),
               "acc_std_per_seed": A.tolist(),
               "best_t_per_seed": (A.argmax(1) + 1).tolist(),
               "peak_t_mean": int(A.mean(0).argmax() + 1),
               "peak_acc_mean": float(A.mean(0).max()),
               "train_seconds": [r["meta"]["train_seconds"] for r in rs]}
        if mode == "fixed":
            C = np.array([r["eval"]["acc_kembctrl"] for r in rs], dtype=np.float64)
            out["acc_kembctrl_mean"] = C.mean(0).tolist()
            out["acc_kembctrl_sd"] = (C.std(0, ddof=1).tolist() if len(rs) > 1 else [0.0] * 12)
            out["acc_kembctrl_per_seed"] = C.tolist()
            out["best_t_kembctrl_per_seed"] = (C.argmax(1) + 1).tolist()
            out["peak_t_kembctrl_mean"] = int(C.mean(0).argmax() + 1)
            out["peak_acc_kembctrl_mean"] = float(C.mean(0).max())
            out["peak_moves_under_kembctrl"] = bool(out["peak_t_kembctrl_mean"] != fixed_k)
        elif mode == "random":
            out["mean_acc_6_10"] = float(A[:, 5:10].mean())
            out["mean_acc_11_12"] = float(A[:, 10:12].mean())
            out["mean_acc_11_12_per_seed"] = A[:, 10:12].mean(1).tolist()
            out["extrap_ok"] = bool(out["mean_acc_11_12"] >= 0.90 - 1e-12 and
                                    out["mean_acc_11_12"] >= out["mean_acc_6_10"] - 0.03 - 1e-12)
        agg[name] = out

    # ---------------- reproduction check for fixed-K at t=trainK (vs Round-22 loop_more)
    repro = {"source": "loop_more_chase_summary.json -> fixed_sweep.rows[*].acc_per_seed", "per_name": {}}
    r22_path = HERE / "loop_more_chase_summary.json"
    if r22_path.exists():
        r22 = json.load(open(r22_path, encoding="utf-8"))
        r22rows = {int(r["train_k"]): r for r in r22["fixed_sweep"]["rows"]}
        for tk in (3, 6, 9):
            name = f"fixed{tk}"
            if name not in agg:
                continue
            rr = [r for r in runs if r["name"] == name]
            rr = sorted(rr, key=lambda r: r["seed"])
            old = np.array(r22rows[tk]["acc_per_seed"], dtype=np.float64)[:, tk - 1]
            new = np.array([r["eval"]["acc_std"][tk - 1] for r in rr], dtype=np.float64)
            diff = float(np.max(np.abs(old - new))) if len(old) == len(new) else None
            repro["per_name"][name] = {"old_acc_at_trainK": old.tolist(), "new_acc_at_trainK": new.tolist(),
                                       "max_abs_diff": diff,
                                       "match_1e-6": bool(diff is not None and diff <= 1e-6)}
        # random_learned at seen cycles K=1..10 should reproduce the Round-22 random-K per-seed curve
        rr = sorted([r for r in runs if r["name"] == "random_learned"], key=lambda r: r["seed"])
        if rr:
            old_rand = np.array(r22["learned"]["none"]["acc_per_seed"], dtype=np.float64)
            new_rand = np.array([r["eval"]["acc_std"][:10] for r in rr], dtype=np.float64)
            diff = float(np.max(np.abs(old_rand - new_rand))) if old_rand.shape == new_rand.shape else None
            repro["random_learned_at_K1_10"] = {
                "old_acc_per_seed": old_rand.tolist(), "new_acc_per_seed": new_rand.tolist(),
                "max_abs_diff": diff, "match_1e-6": bool(diff is not None and diff <= 1e-6)}
    summary = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "prereg": "loop_more2.md section D4 (written 2026-12-23 06:45, before runs)",
               "config": vars(args), "aggregate": agg, "reproduction_at_trainK": repro}
    json.dump(summary, open(sum_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---------------- markdown
    L = ["### D4 K>10 外推 + k_emb OOD 对照（acc by readout cycle t；3 seeds 均值）\n"]
    L.append("| model | " + " | ".join(f"t={t}" for t in T_LIST) + " |")
    L.append("|---|" + "---:|" * 12)
    for name in configs:
        if name in agg:
            L.append(f"| {name} (std) | " + " | ".join(f"{v:.3f}" for v in agg[name]["acc_std_mean"]) + " |")
            if agg[name]["mode"] == "fixed":
                L.append(f"| {name} (kemb=trainK) | " + " | ".join(f"{v:.3f}" for v in agg[name]["acc_kembctrl_mean"]) + " |")
    L.append("")
    L.append("reproduction at trainK: " + json.dumps(repro, ensure_ascii=False))
    open(tables_path, "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))
    print("saved", out_path, sum_path, tables_path, flush=True)


if __name__ == "__main__":
    main()

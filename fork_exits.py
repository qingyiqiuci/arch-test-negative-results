"""Experiment #4: fork exits (shared trunk + branches) on a synthetic multi-task proxy.

Tasks from the same table+query input (8 key/value pairs, query, SEP):
  table: keys 0..7 with random values v[0..7] (each in 0..7);
  input = [0,v0,1,v1,...,7,v7, q, SEP] (18 tokens);
  speak: s = v[q]           (1-hop retrieval, 8 classes)
  think: u = v^4(q)          (4-hop retrieval, 8 classes)
  act  : mode v0 (default): coarse category of v[0] (easy);
         mode think: coarse category of the 4-hop value v^4(q) (hard; errors exist
         so a conservative action gate/selective risk can be measured)
This is a multi-hop associative-recall + fixed-slot action proxy; tasks need
different attention queries from the same table, so branches can specialize.
Architecture:
  trunk = fixed `trunk_layers` (default 4) shared layers;
  branch depth R in {4,5,6,7,8}; total depth = trunk_layers + R;
  variants:
    adapter: one shared copy of R branch layers + per-branch bottleneck adapters
    lora   : one shared copy of R branch layers + per-branch LoRA deltas on
             qkv/o/fc1/fc2 (more expressive low-rank adapter, #4b)
    full   : 3 independent copies of R branch layers (upper-bound params)
    shared : one shared copy of R branch layers, heads only (lower-bound params)
  same three task heads at the exits; joint CE (equal weights).
Metrics: per-task test acc; macro acc; parameters; selective risk/coverage;
analytic FLOPs per forward (all 3 branches). 3 seeds for main depths.
Toy proxy; not a language model; no AGI claims.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import DEV, RMSNorm, CausalAttn


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.ln1 = RMSNorm(d); self.attn = CausalAttn(d, n_heads)
        self.ln2 = RMSNorm(d); self.fc1 = nn.Linear(d, d_ff); self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.silu(self.fc1(self.ln2(x))))
        return x


class Adapter(nn.Module):
    def __init__(self, d, r=16):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.down = nn.Linear(d, r)
        self.up = nn.Linear(r, d)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(self.ln(x))))


class LoRABranch(nn.Module):
    """Per-branch low-rank deltas applied to the shared branch Block's linear maps."""
    def __init__(self, d, d_ff, r=16, alpha=16.0):
        super().__init__()
        self.r = r; self.scale = alpha / r
        self.qkv_A = nn.Linear(d, r, bias=False); self.qkv_B = nn.Linear(r, 3 * d, bias=False)
        self.o_A = nn.Linear(d, r, bias=False); self.o_B = nn.Linear(r, d, bias=False)
        self.fc1_A = nn.Linear(d, r, bias=False); self.fc1_B = nn.Linear(r, d_ff, bias=False)
        self.fc2_A = nn.Linear(d_ff, r, bias=False); self.fc2_B = nn.Linear(r, d, bias=False)
        for m in (self.qkv_B, self.o_B, self.fc1_B, self.fc2_B):
            nn.init.zeros_(m.weight)
        for m in (self.qkv_A, self.o_A, self.fc1_A, self.fc2_A):
            nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))


def block_lora(blk, x, lora, n_heads, hd):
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
    x = x + o
    h2 = blk.ln2(x)
    f = blk.fc1(h2) + lora.scale * lora.fc1_B(lora.fc1_A(h2))
    f = F.silu(f)
    f = blk.fc2(f) + lora.scale * lora.fc2_B(lora.fc2_A(f))
    return x + f


class ForkModel(nn.Module):
    def __init__(self, trunk_layers=4, R=4, variant="adapter", vocab=9, d=128, n_heads=4, d_ff=256,
                 adapter_r=16, lora_r=16, max_len=24):
        super().__init__()
        self.trunk_layers, self.R, self.variant = trunk_layers, R, variant
        self.fd = trunk_layers
        self.n_heads, self.hd = n_heads, d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.trunk = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(self.fd)])
        if variant == "full":
            self.branches = nn.ModuleList([
                nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(R)]) for _ in range(3)])
        else:
            self.branch = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(R)])
            if variant == "adapter":
                self.adapters = nn.ModuleList([
                    nn.ModuleList([Adapter(d, adapter_r) for _ in range(R)]) for _ in range(3)])
            elif variant == "lora":
                self.loras = nn.ModuleList([
                    nn.ModuleList([LoRABranch(d, d_ff, lora_r) for _ in range(R)]) for _ in range(3)])
        self.heads = nn.ModuleList([nn.Linear(d, 8), nn.Linear(d, 8), nn.Linear(d, 4)])

    def forward(self, idx):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for blk in self.trunk:
            x = blk(x)
        outs = []
        if self.variant == "full":
            for b in range(3):
                z = x
                for blk in self.branches[b]:
                    z = blk(z)
                outs.append(self.heads[b](z[:, -1]))
        elif self.variant == "shared":
            z = x
            for blk in self.branch:
                z = blk(z)
            h = z[:, -1]
            for b in range(3):
                outs.append(self.heads[b](h))
        elif self.variant == "lora":
            for b in range(3):
                z = x
                for i, blk in enumerate(self.branch):
                    z = block_lora(blk, z, self.loras[b][i], self.n_heads, self.hd)
                outs.append(self.heads[b](z[:, -1]))
        else:  # adapter
            for b in range(3):
                z = x
                for i, blk in enumerate(self.branch):
                    z = blk(z)
                    z = self.adapters[b][i](z)
                outs.append(self.heads[b](z[:, -1]))
        return outs


def gen_data(n, seed, device=DEV, act_mode="v0"):
    rng = np.random.default_rng(seed)
    vals = rng.integers(0, 8, size=(n, 8))          # v[0..7]
    x = np.empty((n, 18), dtype=np.int64)
    for k in range(8):
        x[:, 2 * k] = k
        x[:, 2 * k + 1] = vals[:, k]
    q = rng.integers(0, 8, size=n)
    x[:, 16] = q; x[:, 17] = 8                      # SEP=8
    ar = np.arange(n)
    s = vals[ar, q]
    u2 = vals[ar, s]
    u3 = vals[ar, u2]
    u4 = vals[ar, u3]
    u5 = vals[ar, u4]
    if act_mode == "think":
        act = np.digitize(u5, [2, 5, 7])             # 0..3, coarse category of 4-hop value
    else:
        act = np.digitize(vals[:, 0], [2, 5, 7])     # 0..3, category of v[0]
    return (torch.tensor(x, dtype=torch.long, device=device),
            torch.tensor(s, dtype=torch.long, device=device),
            torch.tensor(u5, dtype=torch.long, device=device),
            torch.tensor(act, dtype=torch.long, device=device))


def eval_model(model, X, Ys, device=DEV, bs=512):
    model.eval()
    n = X.shape[0]
    logits_all = [[], [], []]
    with torch.no_grad():
        for i in range(0, n, bs):
            outs = model(X[i:i + bs])
            for b in range(3):
                logits_all[b].append(outs[b].float().cpu())
    logits = [torch.cat(v, 0) for v in logits_all]
    accs = {}
    sel = {}
    names = ["speak", "think", "act"]
    for b, name in enumerate(names):
        y = Ys[b].cpu()
        pr = F.softmax(logits[b], dim=-1)
        pred = logits[b].argmax(-1)
        ok = (pred == y).float()
        accs[name] = float(ok.mean())
        conf = pr.max(-1).values
        order = torch.argsort(conf, descending=True)
        sel[name] = {}
        for cov in (1.0, 0.9, 0.8, 0.5):
            k = max(1, int(round(cov * n)))
            sel[name][str(cov)] = float(ok[order[:k]].mean())
        # threshold 0.9: coverage/error among acted
        mask = conf >= 0.9
        sel[name]["cov@thr.9"] = float(mask.float().mean())
        sel[name]["err@thr.9"] = float((1 - ok[mask]).mean()) if mask.any() else None
    accs["macro"] = float(np.mean([accs[k] for k in names]))
    return accs, sel, logits


def selective_gates(model, Xva, Ys_va, Xte, Ys_te, task_idxs=(0, 2), targets=(0.005, 0.01, 0.02)):
    """Calibrate confidence thresholds on validation so selective error <= target while
    maximizing coverage; report test coverage / selective error / full acc."""
    accv, _, logits_v = eval_model(model, Xva, Ys_va)
    acct, _, logits_t = eval_model(model, Xte, Ys_te)
    out = []
    names = ["speak", "think", "act"]
    for task_idx in task_idxs:
        yv = Ys_va[task_idx].cpu(); yt = Ys_te[task_idx].cpu()
        lv = logits_v[task_idx]; lt = logits_t[task_idx]
        pv = F.softmax(lv, dim=-1); pt = F.softmax(lt, dim=-1)
        conf_v = pv.max(-1).values; ok_v = (lv.argmax(-1) == yv).float()
        conf_t = pt.max(-1).values; ok_t = (lt.argmax(-1) == yt).float()
        cand = torch.unique(conf_v).flip(0).tolist() + [2.0]
        for target_err in targets:
            best = None
            for thr in cand:
                m = conf_v >= thr
                cov = float(m.float().mean())
                err = float((1 - ok_v[m]).mean()) if m.any() else 0.0
                if err <= target_err:
                    if best is None or cov > best[0]:
                        best = (cov, err, thr)
            if best is None:
                best = (0.0, 0.0, 2.0)
            cov_v, err_v, thr = best
            mt = conf_t >= thr
            cov_t = float(mt.float().mean())
            err_t = float((1 - ok_t[mt]).mean()) if mt.any() else 0.0
            out.append({"task": names[task_idx], "target_err": target_err,
                        "threshold": float(thr), "val_coverage": cov_v, "val_selective_err": err_v,
                        "test_coverage": cov_t, "test_selective_err": err_t,
                        "test_full_acc": float(ok_t.mean())})
    return out


def model_params(model):
    return sum(p.numel() for p in model.parameters())


def analytic_flops(cfg, R, variant, n_tokens=18, vocab=9, d=128, d_ff=256):
    # per token per layer matmul FLOPs (2 per weight): attn 4d^2 + MLP 2*d*d_ff
    per_layer = 2 * (4 * d * d + 2 * d * d_ff)
    fd = cfg["trunk_layers"]
    trunk = fd * per_layer * n_tokens
    branch = R * per_layer * n_tokens
    if variant == "full":
        branches = 3 * branch
    elif variant == "adapter":
        # shared branch run per branch (states differ) + adapters
        adapter_per = 2 * (d * cfg["adapter_r"] + cfg["adapter_r"] * d) * n_tokens
        branches = 3 * (branch + R * adapter_per)
    elif variant == "lora":
        r = cfg.get("lora_r", 16)
        lora_per = 2 * r * (8 * d + 2 * d_ff) * n_tokens
        branches = 3 * (branch + R * lora_per)
    else:
        branches = branch
    heads = sum(2 * d * o for o in (8, 8, 4))  # small; last-token only (approx)
    return float(trunk + branches + heads)


def train_one(cfg, variant, R, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    act_mode = cfg.get("act_mode", "v0")
    Xtr, Str, Thr, Atr = gen_data(cfg["n_train"], seed=101, act_mode=act_mode)
    Xte, Ste, The, Ate = gen_data(cfg["n_test"], seed=202, act_mode=act_mode)
    Xva, Sva, Thva, Ava = gen_data(cfg.get("n_val", 2000), seed=303, act_mode=act_mode)
    model = ForkModel(trunk_layers=cfg["trunk_layers"], R=R, variant=variant, d=cfg["d"], n_heads=cfg["n_heads"],
                      d_ff=cfg["d_ff"], adapter_r=cfg["adapter_r"], lora_r=cfg.get("lora_r", 16)).to(DEV)
    n_params = model_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 701 + 3)
    t0 = time.time(); losses = []
    for step in range(1, cfg["steps"] + 1):
        if step <= cfg["warmup"]:
            lr = cfg["lr"] * step / max(1, cfg["warmup"])
        else:
            p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
            lr = cfg["lr_min"] + 0.5 * (cfg["lr"] - cfg["lr_min"]) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, N, (cfg["bs"],), generator=g, device=DEV)
        outs = model(Xtr[bi])
        loss = (F.cross_entropy(outs[0], Str[bi]) + F.cross_entropy(outs[1], Thr[bi]) +
                F.cross_entropy(outs[2], Atr[bi])) / 3.0
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[fork {variant} R{R} s{seed}] step {step}/{cfg['steps']} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    accs, sel, logits = eval_model(model, Xte, (Ste, The, Ate))
    # train-distribution eval for sanity (subset)
    accs_tr, sel_tr, _ = eval_model(model, Xtr[:2000], (Str[:2000], Thr[:2000], Atr[:2000]))
    gate = selective_gates(model, Xva, (Sva, Thva, Ava), Xte, (Ste, The, Ate))
    out = {"variant": variant, "R": R, "fd": cfg["trunk_layers"], "seed": seed,
           "n_params": n_params, "train_seconds": time.time() - t0,
           "final_train_loss": float(np.mean(losses[-50:])),
           "test_acc": accs, "test_selective": sel, "train_acc": accs_tr,
           "gate": gate, "act_mode": act_mode,
           "flops_est": analytic_flops(cfg, R, variant)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="adapter,full")
    ap.add_argument("--depths", default="4,5,6,7,8")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--trunk_layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--adapter_r", type=int, default=16)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--act_mode", default="v0", choices=["v0", "think"])
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_train", type=int, default=24000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--out", default="arch_test/fork_exits_runs.json")
    ap.add_argument("--tag", default="fork_pilot")
    args = ap.parse_args()
    cfg = vars(args)
    variants = args.variants.split(","); depths = [int(x) for x in args.depths.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    runs = []
    if os.path.exists(args.out):
        try:
            runs = json.load(open(args.out, encoding="utf-8"))
        except Exception:
            runs = []
    for variant in variants:
        for R in depths:
            for seed in seeds:
                r = train_one(cfg, variant, R, seed); r["tag"] = args.tag
                runs = [x for x in runs if not (x.get("tag") == args.tag and x["variant"] == variant and x["R"] == R and x["seed"] == seed)]
                runs.append(r)
                json.dump(runs, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
                print(f"[{variant} R{R} s{seed}] test {r['test_acc']} params {r['n_params']}", flush=True)
    tag_runs = [x for x in runs if x.get("tag") == args.tag]
    agg = {}
    for variant in variants:
        for R in depths:
            rs = [x for x in tag_runs if x["variant"] == variant and x["R"] == R]
            if not rs:
                continue
            key = f"{variant}_R{R}"
            agg[key] = {
                "variant": variant, "R": R, "n_seeds": len(rs),
                "params": rs[0]["n_params"], "flops_est": rs[0]["flops_est"],
                "acc_macro": {"mean": float(np.mean([x["test_acc"]["macro"] for x in rs])),
                              "sd": float(np.std([x["test_acc"]["macro"] for x in rs], ddof=1)) if len(rs) > 1 else 0.0},
                "acc_speak": float(np.mean([x["test_acc"]["speak"] for x in rs])),
                "acc_think": float(np.mean([x["test_acc"]["think"] for x in rs])),
                "acc_act": float(np.mean([x["test_acc"]["act"] for x in rs])),
                "sel_speak_0.8": float(np.mean([x["test_selective"]["speak"]["0.8"] for x in rs])),
                "sel_act_0.8": float(np.mean([x["test_selective"]["act"]["0.8"] for x in rs])),
                "sel_speak_0.5": float(np.mean([x["test_selective"]["speak"]["0.5"] for x in rs])),
                "sel_act_0.5": float(np.mean([x["test_selective"]["act"]["0.5"] for x in rs])),
                "act_cov_thr9": float(np.mean([x["test_selective"]["act"]["cov@thr.9"] for x in rs])),
                "act_err_thr9": float(np.mean([x["test_selective"]["act"]["err@thr.9"] for x in rs if x["test_selective"]["act"]["err@thr.9"] is not None])) if any(x["test_selective"]["act"]["err@thr.9"] is not None for x in rs) else None,
            }
    out2 = args.out.replace("_runs.json", "_summary.json")
    json.dump({"tag": args.tag, "config": cfg, "aggregate": agg}, open(out2, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", out2)
    for k, a in agg.items():
        print(f"{k}: params {a['params']}, macro {a['acc_macro']['mean']:.4f}±{a['acc_macro']['sd']:.4f}, "
              f"speak {a['acc_speak']:.3f}, think {a['acc_think']:.3f}, act {a['acc_act']:.3f}")


if __name__ == "__main__":
    main()

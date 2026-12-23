"""#4 Round-25 shared model/training helpers for the new fork experiments (F2/F3/F4).

Only NEW files: this module defines
  * ForkMoreModel : mirrors fork_exits.ForkModel for lora/full/adapter/shared, and adds
                    - configurable LoRA rank (lora_r; alpha fixed 16 -> scale=16/r),
                    - lora_ln      : LoRA r16 + per-branch per-layer LayerNorm on the
                                     branch input before each shared block,
                    - adapter_lora : LoRA r16 + per-branch per-layer bottleneck Adapter
                                     (same Adapter as fork_exits) after each shared block,
                    - act_classes  : 4 (default, exact #4d target) or 5 (4 actions+abstain, F2),
                    - branch_depths: heterogeneous per-branch depths (F4: [2,4,8]).
  * train_more        : #4d recipe CE training (24k train seed101, act_mode=think, bs256,
                        1000 steps, AdamW lr1.5e-3 cosine->1e-4, warmup100, wd.01).
  * load_more_ckpt    : reconstruct ForkMoreModel from a saved checkpoint.
Does not modify any existing file.
"""
import json, math, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fork_exits import Block, Adapter, LoRABranch, block_lora, gen_data, model_params
from latent_vs_cot import DEV

TASKS = ("speak", "think", "act")


def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ForkMoreModel(nn.Module):
    def __init__(self, trunk_layers=4, R=4, variant="lora", vocab=9, d=128, n_heads=4, d_ff=256,
                 adapter_r=16, lora_r=16, lora_alpha=16.0, act_classes=4, branch_depths=None, max_len=24):
        super().__init__()
        self.trunk_layers, self.R, self.variant = trunk_layers, R, variant
        self.fd = trunk_layers
        self.d, self.n_heads, self.hd = d, n_heads, d // n_heads
        self.d_ff, self.adapter_r, self.lora_r, self.lora_alpha = d_ff, adapter_r, lora_r, lora_alpha
        self.act_classes = act_classes
        self.branch_depths = [int(x) for x in (branch_depths if branch_depths is not None else [R, R, R])]
        assert len(self.branch_depths) == 3 and max(self.branch_depths) <= R
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.trunk = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(self.fd)])
        if variant == "full":
            self.branches = nn.ModuleList([
                nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(self.branch_depths[b])]) for b in range(3)])
        else:
            self.branch = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(R)])
            if variant in ("adapter", "adapter_lora"):
                self.adapters = nn.ModuleList([
                    nn.ModuleList([Adapter(d, adapter_r) for _ in range(self.branch_depths[b])]) for b in range(3)])
            if variant in ("lora", "lora_ln", "adapter_lora"):
                self.loras = nn.ModuleList([
                    nn.ModuleList([LoRABranch(d, d_ff, lora_r, lora_alpha) for _ in range(self.branch_depths[b])])
                    for b in range(3)])
            if variant == "lora_ln":
                self.branch_lns = nn.ModuleList([
                    nn.ModuleList([nn.LayerNorm(d) for _ in range(self.branch_depths[b])]) for b in range(3)])
        self.heads = nn.ModuleList([nn.Linear(d, 8), nn.Linear(d, 8), nn.Linear(d, act_classes)])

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
        elif self.variant in ("lora", "lora_ln", "adapter_lora"):
            for b in range(3):
                z = x
                for i in range(self.branch_depths[b]):
                    zin = self.branch_lns[b][i](z) if self.variant == "lora_ln" else z
                    z = block_lora(self.branch[i], zin, self.loras[b][i], self.n_heads, self.hd)
                    if self.variant == "adapter_lora":
                        z = self.adapters[b][i](z)
                outs.append(self.heads[b](z[:, -1]))
        else:  # adapter
            for b in range(3):
                z = x
                for i in range(self.branch_depths[b]):
                    z = self.branch[i](z)
                    z = self.adapters[b][i](z)
                outs.append(self.heads[b](z[:, -1]))
        return outs


def _depth_arg(variant, R, branch_depths):
    return branch_depths


def train_more(cfg, variant, R, seed, out_dir, ckpt_prefix="fork_more_f3_ckpt", branch_depths=None,
               act_classes=4, steps=1000, act_mode="think", n_train=24000, n_test=3000, bs=256,
               lr=1.5e-3, lr_min=1e-4, warmup=100, wd=0.01, trunk_layers=4, d=128, n_heads=4, d_ff=256,
               adapter_r=16, lora_r=16, lora_alpha=16.0, quiet=False, ckpt_tag=None):
    """Train one ForkMoreModel with the #4d CE recipe; returns record and saves checkpoint."""
    set_seed(seed)
    Xtr, Str, Thr, Atr = gen_data(n_train, seed=101, act_mode=act_mode)
    Xte, Ste, The, Ate = gen_data(n_test, seed=202, act_mode=act_mode)
    model = ForkMoreModel(trunk_layers=trunk_layers, R=R, variant=variant, d=d, n_heads=n_heads, d_ff=d_ff,
                          adapter_r=adapter_r, lora_r=lora_r, lora_alpha=lora_alpha, act_classes=act_classes,
                          branch_depths=branch_depths).to(DEV)
    n_params = model_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    N = Xtr.shape[0]; g = torch.Generator(device=DEV); g.manual_seed(seed * 701 + 3)
    t0 = time.time(); losses = []
    for step in range(1, steps + 1):
        if step <= warmup:
            l = lr * step / max(1, warmup)
        else:
            p = (step - warmup) / max(1, steps - warmup)
            l = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))
        for grp in opt.param_groups:
            grp["lr"] = l
        bi = torch.randint(0, N, (bs,), generator=g, device=DEV)
        outs = model(Xtr[bi])
        loss = (F.cross_entropy(outs[0], Str[bi]) + F.cross_entropy(outs[1], Thr[bi]) +
                F.cross_entropy(outs[2], Atr[bi])) / 3.0
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if (not quiet) and (step % 300 == 0 or step == 1):
            print(f"[train {variant} R{R} s{seed}] step {step}/{steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    model.eval()
    accs, _, _ = _eval(model, Xte, (Ste, The, Ate))
    cfg_out = {"trunk_layers": trunk_layers, "R": R, "variant": variant, "d": d, "n_heads": n_heads,
               "d_ff": d_ff, "adapter_r": adapter_r, "lora_r": lora_r, "lora_alpha": lora_alpha,
               "act_classes": act_classes, "branch_depths": model.branch_depths, "act_mode": act_mode,
               "n_train": n_train, "n_test": n_test, "bs": bs, "lr": lr, "lr_min": lr_min, "warmup": warmup,
               "wd": wd, "steps": steps}
    name = f"{ckpt_prefix}_{ckpt_tag}_s{seed}.pt" if ckpt_tag else f"{ckpt_prefix}_{variant}_R{R}_s{seed}.pt"
    path = Path(out_dir) / name
    torch.save({"state_dict": model.state_dict(), "config": cfg_out, "variant": variant, "R": R,
                "seed": seed, "n_params": n_params, "test_acc": accs}, path)
    rec = {"variant": variant, "R": R, "seed": seed, "n_params": n_params,
           "branch_depths": model.branch_depths, "lora_r": lora_r, "act_classes": act_classes,
           "train_seconds": time.time() - t0, "final_train_loss": float(np.mean(losses[-50:])),
           "test_acc": accs, "ckpt": path.name}
    if not quiet:
        print(f"[train {variant} R{R} s{seed}] acc {accs} params {n_params} saved {path.name}", flush=True)
    return rec


@torch.no_grad()
def _eval(model, X, Ys, bs=512):
    model.eval()
    n = X.shape[0]
    logits_all = [[], [], []]
    for i in range(0, n, bs):
        outs = model(X[i:i + bs])
        for b in range(3):
            logits_all[b].append(outs[b].float().cpu())
    logits = [torch.cat(v, 0) for v in logits_all]
    accs = {}
    for b, name in enumerate(TASKS):
        y = Ys[b].cpu()
        accs[name] = float((logits[b].argmax(-1) == y).float().mean())
    accs["macro"] = float(np.mean([accs[k] for k in TASKS]))
    return accs, logits, None


def load_more_ckpt(path, map_location=DEV):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ck["config"]
    model = ForkMoreModel(trunk_layers=cfg["trunk_layers"], R=ck["R"], variant=ck["variant"], d=cfg["d"],
                          n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], adapter_r=cfg["adapter_r"],
                          lora_r=cfg["lora_r"], lora_alpha=cfg.get("lora_alpha", 16.0),
                          act_classes=cfg.get("act_classes", 4), branch_depths=cfg.get("branch_depths")).to(map_location)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, ck


def aggregate_records(recs, keys=("speak", "think", "act", "macro")):
    out = {}
    for k in keys:
        vals = [r["test_acc"][k] for r in recs]
        out[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                  "per_seed": vals}
    return out

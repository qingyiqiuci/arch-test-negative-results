"""E2 (Round 25): pure training peak memory + eval_model no_grad fix validation.

Background: `compression.eval_model` runs `model(X)` on the full 3000-row test
set WITHOUT torch.no_grad(), building an autograd graph. In jepa_v2.py the
recorded `peak_mem_mb` was taken after that call, so it included the test graph
(e.g. perceiver2 c6 ~706 MB, 3-hop none ~1685 MB) and was NOT a pure training
peak. jepa_v2.py now uses `eval_nograd` and records `train_peak_mem_mb` before
the final eval.

This script measures, for each condition, in one short process (20 steps):
  * train_peak_mem_mb : max_memory_allocated after 20 real training steps
                        (model + optimizer states + batch + activations);
  * old_eval_peak_mem_mb : reset peak, then compression.eval_model (no no_grad);
  * new_eval_peak_mem_mb : reset peak, then jepa_v2.eval_nograd;
  * JEPA: pre_peak (model + predictor + EMA target + optimizer) and ft_peak.
Also checks old/new eval return identical (loss, acc).

This is a memory-only measurement (no timing claims); it can share the GPU with
RL. Run: python arch_test/jepa_mem.py
"""
import argparse, copy, gc, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from compression import DEV, eval_model
from jepa_v2 import (L, Tee, make_model, encode_latents, compressor_parameters,
                     set_seed, get_data, DeepPredictor, make_mask_bank,
                     apply_mask_bank, eval_nograd, lr_at)


def base_cfg():
    return dict(d=128, n_layers=4, n_heads=4, d_ff=256, d_ff_p=256, n_train=30000,
                n_test=3000, bs=128, lr=1.2e-3, pre_lr=1.2e-3, lr_min=1e-4,
                wd=0.01, ema=0.99, mask_mode="span", n_blocks=2, block_min=2,
                block_max=4, bank_size=512, mask_seed=0, pred_depth=2, pred_dff=256)


def mem_now():
    return torch.cuda.max_memory_allocated() / 2 ** 20


def reset():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def measure_sup(cfg, mode, c, task="hop2", steps=20):
    set_seed(0)
    Xtr, Ytr = get_data(cfg, "train", task)
    Xte, Yte = get_data(cfg, "test", task)
    reset()
    model = make_model(mode, c, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    g = torch.Generator(device=DEV)
    g.manual_seed(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = lr_at(step, steps, cfg["lr"], cfg["lr_min"], warmup=100)
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, Xtr.shape[0], (cfg["bs"],), generator=g, device=DEV)
        loss = F.cross_entropy(model(Xtr[bi]), Ytr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    train_peak = mem_now()
    alloc_after = torch.cuda.memory_allocated() / 2 ** 20
    secs = time.time() - t0
    # old eval (builds graph over 3000 test rows)
    torch.cuda.reset_peak_memory_stats()
    loss_old, acc_old = eval_model(model, Xte, Yte)
    torch.cuda.synchronize()
    old_peak = mem_now()
    # new eval (no_grad)
    torch.cuda.reset_peak_memory_stats()
    loss_new, acc_new = eval_nograd(model, Xte, Yte)
    torch.cuda.synchronize()
    new_peak = mem_now()
    rec = {"kind": "sup", "task": task, "mode": mode, "c": c, "n_params": n_params,
           "steps": steps, "secs": secs,
           "train_peak_mem_mb": train_peak, "alloc_after_train_mb": alloc_after,
           "old_eval_peak_mem_mb": old_peak, "new_eval_peak_mem_mb": new_peak,
           "old_eval_loss": loss_old, "old_eval_acc": acc_old,
           "new_eval_loss": loss_new, "new_eval_acc": acc_new,
           "eval_identical": bool(abs(loss_old - loss_new) < 1e-6 and abs(acc_old - acc_new) < 1e-9)}
    del model, opt, Xtr, Ytr, Xte, Yte
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def measure_jepa(cfg, mode, c, cond="jepa_ft", steps=20):
    task = "hop2"
    set_seed(0)
    Xtr, Ytr = get_data(cfg, "train", task)
    Xte, Yte = get_data(cfg, "test", task)
    reset()
    model = make_model(mode, c, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    predictor = DeepPredictor(d=cfg["d"], M=L // c, n_heads=cfg["n_heads"],
                              depth=cfg["pred_depth"], d_ff=cfg["pred_dff"]).to(DEV)
    pred_params = sum(p.numel() for p in predictor.parameters())
    tmodel = copy.deepcopy(model)
    for p in tmodel.parameters():
        p.requires_grad_(False)
    tmodel.eval()
    bank_dev = make_mask_bank(cfg["mask_mode"], cfg["n_blocks"], cfg["block_min"],
                              cfg["block_max"], cfg["bank_size"],
                              cfg["mask_seed"]).to(DEV)
    online = list(model.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(online, lr=cfg["pre_lr"], weight_decay=0.01)
    g = torch.Generator(device=DEV)
    g.manual_seed(0)
    t_ps = compressor_parameters(tmodel)
    m_ps = compressor_parameters(model)
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = lr_at(step, steps, cfg["pre_lr"], cfg["lr_min"], warmup=100)
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, Xtr.shape[0], (cfg["bs"],), generator=g, device=DEV)
        x = Xtr[bi]
        xm, _ = apply_mask_bank(x, bank_dev, g)
        with torch.no_grad():
            zt = encode_latents(tmodel, x)
        pred = predictor(encode_latents(model, xm))
        loss = F.mse_loss(pred, zt.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(online, 1.0)
        opt.step()
        with torch.no_grad():
            for pt, pm in zip(t_ps, m_ps):
                pt.data.mul_(cfg["ema"]).add_(pm.data, alpha=1.0 - cfg["ema"])
    torch.cuda.synchronize()
    pre_peak = mem_now()
    # drop pre-training optimizer/target/predictor before downstream ft, as in
    # the real run (train_jepa_pre returns, locals are released).
    del opt, tmodel, predictor
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    if cond == "jepa_frozen":
        for p in compressor_parameters(model):
            p.requires_grad_(False)
    else:
        for p in model.parameters():
            p.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["wd"])
    g2 = torch.Generator(device=DEV)
    g2.manual_seed(11)
    for step in range(1, steps + 1):
        lr = lr_at(step, steps, cfg["lr"], cfg["lr_min"], warmup=100)
        for grp in opt.param_groups:
            grp["lr"] = lr
        bi = torch.randint(0, Xtr.shape[0], (cfg["bs"],), generator=g2, device=DEV)
        loss = F.cross_entropy(model(Xtr[bi]), Ytr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
    torch.cuda.synchronize()
    ft_peak = mem_now()
    train_peak = max(pre_peak, ft_peak)
    secs = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    loss_old, acc_old = eval_model(model, Xte, Yte)
    torch.cuda.synchronize()
    old_peak = mem_now()
    torch.cuda.reset_peak_memory_stats()
    loss_new, acc_new = eval_nograd(model, Xte, Yte)
    torch.cuda.synchronize()
    new_peak = mem_now()
    rec = {"kind": "jepa", "task": task, "mode": mode, "c": c, "cond": cond,
           "n_params": n_params, "predictor_params": pred_params,
           "steps": steps, "secs": secs, "pre_peak_mem_mb": pre_peak,
           "ft_peak_mem_mb": ft_peak, "train_peak_mem_mb": train_peak,
           "old_eval_peak_mem_mb": old_peak, "new_eval_peak_mem_mb": new_peak,
           "old_eval_loss": loss_old, "old_eval_acc": acc_old,
           "new_eval_loss": loss_new, "new_eval_acc": acc_new,
           "eval_identical": bool(abs(loss_old - loss_new) < 1e-6 and abs(acc_old - acc_new) < 1e-9)}
    del model, opt, Xtr, Ytr, Xte, Yte
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(HERE, "jepa_mem.json"))
    ap.add_argument("--log", default=os.path.join(HERE, "jepa_mem.log"))
    args = ap.parse_args()
    log = Tee(args.log)
    cfg = base_cfg()
    log(f"\n===== jepa_mem.py start {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"torch={torch.__version__} dev={DEV} steps={args.steps} =====")
    log("gpu: " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))
    out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": args.steps,
           "note": ("memory-only measurement (no timing claims); peak = "
                    "torch.cuda.max_memory_allocated / 2**20; old_eval = "
                    "compression.eval_model (no no_grad, builds test graph); "
                    "new_eval = jepa_v2.eval_nograd; train_peak = after real "
                    "training steps before any eval."),
           "sup": {}, "jepa": {}}
    sup_conds = [
        ("perceiver2", 6, "hop2"), ("perceiver2", 9, "hop2"),
        ("learned", 6, "hop2"), ("learned", 9, "hop2"),
        ("perceiver", 6, "hop2"), ("perceiver", 9, "hop2"),
        ("perceiver3", 6, "hop2"), ("perceiver3", 9, "hop2"),
        ("none", 1, "hop3"), ("learned", 6, "hop3"),
        ("perceiver", 6, "hop3"), ("perceiver2", 6, "hop3"),
    ]
    for mode, c, task in sup_conds:
        key = f"{mode}_c{c}_{task}"
        rec = measure_sup(cfg, mode, c, task, steps=args.steps)
        out["sup"][key] = rec
        log(f"[sup {key}] train_peak {rec['train_peak_mem_mb']:.1f} MB | "
            f"old_eval_peak {rec['old_eval_peak_mem_mb']:.1f} | new_eval_peak "
            f"{rec['new_eval_peak_mem_mb']:.1f} | alloc_after_train "
            f"{rec['alloc_after_train_mb']:.1f} | eval_identical {rec['eval_identical']}")
    for cond in ("jepa_ft", "jepa_frozen"):
        for c in (6, 9):
            key = f"{cond}_c{c}"
            rec = measure_jepa(cfg, "perceiver2", c, cond, steps=args.steps)
            out["jepa"][key] = rec
            log(f"[jepa {key}] pre_peak {rec['pre_peak_mem_mb']:.1f} MB | ft_peak "
                f"{rec['ft_peak_mem_mb']:.1f} | train_peak {rec['train_peak_mem_mb']:.1f} | "
                f"old_eval_peak {rec['old_eval_peak_mem_mb']:.1f} | new_eval_peak "
                f"{rec['new_eval_peak_mem_mb']:.1f} | eval_identical {rec['eval_identical']}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"saved {args.out}")
    log(f"===== jepa_mem.py done {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    log.close()


if __name__ == "__main__":
    main()

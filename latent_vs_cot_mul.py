"""Experiment #3, task 2: multi-digit x 1-digit long multiplication (carry chain).

Task:
  a = 3-digit integer (100..999), b in 2..9; input = [a2,a1,a0,b,SEP].
  For j=0,1,2: s = a_j*b + carry_prev; d_j = s % 10; c_j = s // 10.
  CoT chain (10 tokens): [d0,c0,d1,c1,d2,c2, c2,d2,d1,d0]
  final answer = last 4 tokens [c2,d2,d1,d0].
  train: 6200 of the 7200 (a,b) combos; test: 1000 held-out combos.

Models: same TinyLM backbone/classes as latent_vs_cot.py; params matched
(proj+step_emb on latent vs chain adapter+step_emb on token CoT).
  token_cot: CE on all 10 chain tokens.
  latent_final: CE on last 4 answer tokens only.
  latent_distill: + CE on first 6 intermediate carry/digit tokens.
3 seeds; T=10, prompt 5.
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from latent_vs_cot import DEV, TinyLM, lr_at, flops_report


def build_mul_data(n_test=1000, seed=0, device=DEV):
    combos = [(a, b) for a in range(100, 1000) for b in range(2, 10)]
    rng = random.Random(seed)
    rng.shuffle(combos)
    test_sel = set(combos[:n_test])
    train = [c for c in combos if c not in test_sel]
    test = combos[:n_test]

    def pack(cs):
        P, C = [], []
        for a, b in cs:
            a2, a1, a0 = a // 100, (a // 10) % 10, a % 10
            carry = 0; ds = []; cs_ = []
            for d in (a0, a1, a2):
                s = d * b + carry
                ds.append(s % 10); cs_.append(s // 10); carry = s // 10
            chain = [ds[0], cs_[0], ds[1], cs_[1], ds[2], cs_[2],
                     cs_[2], ds[2], ds[1], ds[0]]
            P.append([a2, a1, a0, b, 10])
            C.append(chain)
        return torch.tensor(P, dtype=torch.long, device=device), torch.tensor(C, dtype=torch.long, device=device)
    return pack(train), pack(test)


def train_token(model, train, test, args, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    Ptr, Ctr = train; Pte, Cte = test; N = Ptr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.steps, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), device=DEV)
        p = Ptr[bi]; c = Ctr[bi]
        idx = torch.cat([p, c[:, :-1]], dim=1)
        h = model.token_forward(idx, p.shape[1])
        logits = model.head(h[:, p.shape[1] - 1:])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 500 == 0 or step == 1:
            print(f"[token s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    t1 = time.time()
    gen = model.token_generate(Pte, args.T, Pte.shape[1])
    res = eval_metrics(gen, Cte, args.answer_len)
    # teacher-forced
    with torch.no_grad():
        h = model.token_forward(torch.cat([Pte, Cte[:, :-1]], 1), Pte.shape[1])
        tf = model.head(h[:, Pte.shape[1] - 1:])
        tf_acc = (tf.argmax(-1) == Cte).float().mean().item()
    res.update({"seed": seed, "train_seconds": time.time() - t0, "eval_seconds": time.time() - t1,
                "final_train_loss": float(np.mean(losses[-50:])),
                "teacher_forced_token_acc": tf_acc, "n_train": int(N), "n_test": int(Pte.shape[0]),
                "generated_examples": gen[:5].tolist(), "gold_examples": Cte[:5].tolist()})
    return res


def eval_metrics(pred, gold, answer_len):
    """pred/gold [B,T]; answer exact = all last answer_len tokens match."""
    token_acc = (pred == gold).float().mean().item()
    inter = (pred[:, :-answer_len] == gold[:, :-answer_len]).float().mean().item()
    ans_tok = (pred[:, -answer_len:] == gold[:, -answer_len:]).float().mean().item()
    ans_exact = (pred[:, -answer_len:] == gold[:, -answer_len:]).all(1).float().mean().item()
    full = (pred == gold).all(1).float().mean().item()
    return {"token_acc": token_acc, "intermediate_token_acc": inter,
            "answer_digit_acc": ans_tok, "answer_exact_acc": ans_exact, "full_chain_exact_acc": full}


def train_latent(model, train, test, args, seed, distill_w):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    Ptr, Ctr = train; Pte, Cte = test; N = Ptr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    t0 = time.time(); losses = []
    al = args.answer_len
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.steps, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), device=DEV)
        p = Ptr[bi]; c = Ctr[bi]
        logits, _ = model.latent_forward(p)              # [B,T,10]
        ce_final = F.cross_entropy(logits[:, -al:].reshape(-1, logits.shape[-1]), c[:, -al:].reshape(-1))
        loss = ce_final
        if distill_w > 0:
            ce_steps = F.cross_entropy(logits[:, :-al].reshape(-1, logits.shape[-1]), c[:, :-al].reshape(-1))
            loss = loss + distill_w * ce_steps
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 500 == 0 or step == 1:
            print(f"[latent dw={distill_w} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    t1 = time.time()
    preds, golds, final_nlls = [], [], []
    per_step_hits = []
    for i in range(0, Pte.shape[0], 128):
        p = Pte[i:i + 128]; c = Cte[i:i + 128]
        with torch.no_grad():
            logits, _ = model.latent_forward(p)
        preds.append(logits.argmax(-1).cpu()); golds.append(c.cpu())
        final_nlls.append(F.cross_entropy(logits[:, -al:].reshape(-1, logits.shape[-1]), c[:, -al:].reshape(-1), reduction="none").cpu())
        per_step_hits.append((logits.argmax(-1) == c).float().cpu())
    pred = torch.cat(preds, 0); gold = torch.cat(golds, 0)
    res = eval_metrics(pred, gold, al)
    # per-step acc
    psh = torch.cat(per_step_hits, 0)  # [B,T]
    res.update({"seed": seed, "distill_w": distill_w, "train_seconds": time.time() - t0,
                "eval_seconds": time.time() - t1, "final_train_loss": float(np.mean(losses[-50:])),
                "n_train": int(N), "n_test": int(Pte.shape[0]),
                "answer_nll": float(torch.cat(final_nlls).mean()),
                "per_step_acc": psh.mean(0).tolist()})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["token", "latent_final", "latent_distill", "all"])
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--answer_len", type=int, default=4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--distill_w", type=float, default=1.0)
    ap.add_argument("--out", default="arch_test/latent_vs_cot_mul.json")
    ap.add_argument("--tag", default="mul3x1_pilot")
    args = ap.parse_args()
    out = {"tag": args.tag, "config": vars(args)}
    (Ptr, Ctr), (Pte, Cte) = build_mul_data(args.n_test, seed=0, device=DEV)
    Lp = Ptr.shape[1]
    vocab = 11  # digits 0..9 + SEP 10
    print(f"mul3x1: prompt_len={Lp} chain_len={args.T} answer_len={args.answer_len} "
          f"train={Ptr.shape[0]} test={Pte.shape[0]}", flush=True)
    if args.mode in ("token", "all"):
        tok = TinyLM(vocab, 10, args.d, args.n_layers, args.n_heads, args.d_ff,
                     max_len=32, T=args.T, latent=False).to(DEV)
        out["token_params"] = sum(p.numel() for p in tok.parameters())
        print("token params", out["token_params"], flush=True)
        out["token"] = train_token(tok, (Ptr, Ctr), (Pte, Cte), args, args.seed)
        print("TOKEN", {k: round(out["token"][k], 4) for k in ("answer_exact_acc", "answer_digit_acc", "intermediate_token_acc", "full_chain_exact_acc", "teacher_forced_token_acc")}, flush=True)
    lat = TinyLM(vocab, 10, args.d, args.n_layers, args.n_heads, args.d_ff,
                 max_len=32, T=args.T, latent=True).to(DEV)
    out["latent_params"] = sum(p.numel() for p in lat.parameters())
    print("latent params", out["latent_params"], flush=True)
    if args.mode in ("latent_final", "all"):
        lf = TinyLM(vocab, 10, args.d, args.n_layers, args.n_heads, args.d_ff,
                    max_len=32, T=args.T, latent=True).to(DEV)
        out["latent_final"] = train_latent(lf, (Ptr, Ctr), (Pte, Cte), args, args.seed, 0.0)
        print("LATENT_FINAL", {k: round(out["latent_final"][k], 4) for k in ("answer_exact_acc", "answer_digit_acc", "intermediate_token_acc", "answer_nll")}, flush=True)
    if args.mode in ("latent_distill", "all"):
        ld = TinyLM(vocab, 10, args.d, args.n_layers, args.n_heads, args.d_ff,
                    max_len=32, T=args.T, latent=True).to(DEV)
        out["latent_distill"] = train_latent(ld, (Ptr, Ctr), (Pte, Cte), args, args.seed, args.distill_w)
        print("LATENT_DISTILL", {k: round(out["latent_distill"][k], 4) for k in ("answer_exact_acc", "answer_digit_acc", "intermediate_token_acc", "answer_nll")}, flush=True)
    out["flops"] = flops_report(args.d, args.n_layers, args.d_ff, 10, Lp, args.T)
    out["params_match"] = out.get("token_params") == out.get("latent_params")
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out, "params_match", out["params_match"])
    print("FLOPs", json.dumps(out["flops"], indent=1))


if __name__ == "__main__":
    main()

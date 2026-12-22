"""Experiment #3 (first pilot): trained latent feedback vs token CoT on a serial
variable-tracking task.

Task ("register tracking mod m"):
  prompt = [a0, b0, SEP, d1, s1, k1, ..., d4, s4, k4, q]
  registers = [a0, b0]; for each op t: regs[d_t] = (regs[s_t] + k_t) mod m
  answer = regs[q]
  readable CoT = [v1, v2, v3, v4, answer]  (v_t = updated dst value after op t)

Models (same backbone, matched params):
  - token_cot: causal Transformer LM trained with CE on the 5 CoT/answer tokens
    (teacher forcing); greedy decoding at test. Has a d*d chain adapter +
    step embedding on chain positions, matching the latent model's projection.
  - latent: prompt encoder -> T=5 latent steps. At step t, input vector =
    proj(h_{t-1}) + pos + step_emb[t] (NO vocabulary / token embedding lookup
    for the thought vector). Distillation loss on intermediate steps is
    optional (`--distill_w`); final answer head always supervised.
  - latent_final: same latent model, only final answer CE (distill_w=0).

Metrics: answer acc; token CoT chain accuracy; latent intermediate logit-lens
state accuracy; analytic FLOPs (tiny config + Qwen-vocab scenario); wall time;
parameter count.
"""
import argparse, json, math, os, random, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class CausalAttn(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.d, self.n_heads = d, n_heads
        self.hd = d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o(out)


class Block(nn.Module):
    def __init__(self, d, n_heads, d_ff):
        super().__init__()
        self.ln1 = RMSNorm(d)
        self.attn = CausalAttn(d, n_heads)
        self.ln2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.fc2(F.silu(self.fc1(self.ln2(x))))
        return x


class TinyLM(nn.Module):
    def __init__(self, vocab, out_vocab, d=128, n_layers=2, n_heads=4, d_ff=256,
                 max_len=32, T=5, latent=False):
        super().__init__()
        self.vocab, self.out_vocab, self.d, self.T = vocab, out_vocab, d, T
        self.max_len = max_len
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d)
        self.head = nn.Linear(d, out_vocab)
        self.latent = latent
        # Both token and latent models get these same-shaped modules:
        # token: adapter(embed)+step_emb on chain positions; latent: proj(h)+step_emb on thought steps.
        self.proj = nn.Linear(d, d)
        self.step_emb = nn.Embedding(T, d)

    def _run(self, x):
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x)

    def token_forward(self, idx, chain_start):
        B, L = idx.shape
        ar = torch.arange(L, device=idx.device)
        e = self.embed(idx) + self.pos(ar)[None]
        if chain_start < L:
            # chain adapter + per-step embedding (same params as latent proj+step_emb)
            ce = self.embed(idx[:, chain_start:])
            step_ids = torch.arange(L - chain_start, device=idx.device)
            c = e[:, chain_start:] + self.proj(ce) + self.step_emb(step_ids)[None]
            e = torch.cat([e[:, :chain_start], c], dim=1)
        h = self._run(e)
        return h

    @torch.no_grad()
    def token_generate(self, prompt, T, chain_start):
        """Greedy decode T tokens; prompt [B,Lp]."""
        B, Lp = prompt.shape
        seq = prompt
        gen = []
        for t in range(T):
            h = self.token_forward(seq, chain_start)
            logits = self.head(h[:, -1])
            nxt = logits.argmax(-1)
            gen.append(nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
        return torch.stack(gen, dim=1)  # [B,T]

    def latent_forward(self, prompt):
        """Return logits per latent step [B,T,m] and hidden states [B,T,d]."""
        B, Lp = prompt.shape
        arp = torch.arange(Lp, device=prompt.device)
        prompt_e = self.embed(prompt) + self.pos(arp)[None]     # [B,Lp,d]
        with torch.no_grad():
            pass
        # first prompt pass (no grad needed? keep grad for proj training fine)
        hp = self._run(prompt_e)
        h = hp[:, -1]                                           # [B,d]
        seq = [prompt_e]
        logits_all, h_all = [], []
        for t in range(self.T):
            x_t = self.proj(h) + self.pos(torch.tensor([Lp + t], device=prompt.device))[0] + self.step_emb(torch.tensor([t], device=prompt.device))[0]
            seq.append(x_t[:, None, :])
            e = torch.cat(seq, dim=1)
            ht = self._run(e)[:, -1]
            logits_all.append(self.head(ht))
            h_all.append(ht)
            h = ht
        return torch.stack(logits_all, 1), torch.stack(h_all, 1)


# ----------------------------------------------------------------------------- data
def gen_tracking(n, m=7, n_ops=4, seed=0, device=DEV):
    rng = np.random.default_rng(seed)
    A, B, SEP = m, m + 1, m + 2
    a = rng.integers(0, m, size=n); b = rng.integers(0, m, size=n)
    regs = np.stack([a, b], axis=1)
    prompt = [a, b, np.full(n, SEP)]
    chain = []
    for t in range(n_ops):
        dst = rng.integers(0, 2, size=n)
        src = rng.integers(0, 2, size=n)
        k = rng.integers(0, m, size=n)
        newv = (regs[np.arange(n), src] + k) % m
        regs[np.arange(n), dst] = newv
        prompt.extend([dst + A, src + A, k])
        chain.append(newv)
    q = rng.integers(0, 2, size=n)
    prompt.append(q + A)
    y = regs[np.arange(n), q]
    chain.append(y)
    prompt = np.stack(prompt, axis=1)           # [n,16]
    chain = np.stack(chain, axis=1)             # [n,5]
    return torch.tensor(prompt, device=device), torch.tensor(chain, device=device)


# ----------------------------------------------------------------------------- analytic FLOPs
def flops_report(d, n_layers, d_ff, head_vocab, Lp, T):
    """Analytic inference FLOPs.

    tiny_actual uses this script's tiny model. qwen_ref uses Qwen2.5-0.5B
    per-token layer FLOPs from reports/QM8_MAJOR (29.81888 MFLOPs) and
    lm_head 272.269312 MFLOPs, d=896; it is an architecture-scale estimate,
    not a measurement of a trained Qwen latent-feedback model.
    """
    per_layer = 2 * (4 * d * d + 2 * d * d_ff)
    backbone = per_layer * n_layers
    head_f = 2 * d * head_vocab
    proj_f = 2 * d * d
    # Token CoT inference with KV cache: prompt forward gives v1 (one head),
    # then feed v1..v_{T-1} (T-1 steps, each adapter+backbone+head) for v2..answer.
    token_f = Lp * backbone + head_f + (T - 1) * (backbone + proj_f + head_f)
    # Latent: prompt forward, then T latent steps (projection+backbone each),
    # only the final step needs the vocabulary head.
    latent_f = Lp * backbone + T * (backbone + proj_f) + head_f
    out = {"tiny_actual": {
        "token_cot": float(token_f), "latent_feedback": float(latent_f),
        "latent_over_token": float(latent_f / token_f),
        "saving_pct": float(100 * (1 - latent_f / token_f)),
        "head_share_token": float((1 + T) * head_f / token_f),
        "prompt_tokens": int(Lp), "chain_tokens": int(T),
    }}
    # Qwen2.5-0.5B reference (24 layers, d=896, d_ff=4864, V=151936)
    q_tok, q_head, q_proj = 29.81888e6, 272.269312e6, 2 * 896 * 896
    qref = {}
    for qlp in (16, 50):
        t = qlp * q_tok + q_head + (T - 1) * (q_tok + q_proj + q_head)
        l = qlp * q_tok + T * (q_tok + q_proj) + q_head
        qref[f"Lp={qlp}"] = {
            "token_cot_GFLOPs": t / 1e9, "latent_feedback_GFLOPs": l / 1e9,
            "latent_over_token": l / t, "saving_pct": 100 * (1 - l / t),
        }
    out["qwen_ref"] = qref
    return out


# ----------------------------------------------------------------------------- training
def lr_at(step, steps, lr, lr_min, warmup):
    if step <= warmup:
        return lr * step / max(1, warmup)
    p = (step - warmup) / max(1, steps - warmup)
    return lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))


def train_token(model, train, test, args, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rng = np.random.default_rng(seed + 999)
    Ptr, Ctr = train; Pte, Cte = test
    N = Ptr.shape[0]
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
        logits = model.head(h[:, p.shape[1] - 1:])       # [B,T,m]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), c.reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[token s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    # greedy eval
    t1 = time.time()
    gen = model.token_generate(Pte, args.T, Pte.shape[1])
    steps_ok = (gen[:, :-1] == Cte[:, :-1]).float().mean().item()
    all_ok = (gen == Cte).float().mean().item()
    ans_acc = (gen[:, -1] == Cte[:, -1]).float().mean().item()
    exact_chain = (gen == Cte).all(1).float().mean().item()
    # also teacher-forced chain accuracy (diagnostic)
    h = model.token_forward(torch.cat([Pte, Cte[:, :-1]], 1), Pte.shape[1])
    tf_logits = model.head(h[:, Pte.shape[1] - 1:])
    tf_acc = (tf_logits.argmax(-1) == Cte).float().mean().item()
    return {
        "seed": seed, "train_seconds": time.time() - t0, "eval_seconds": time.time() - t1,
        "final_train_loss": float(np.mean(losses[-50:])),
        "answer_acc": ans_acc, "chain_step_acc": steps_ok, "exact_chain_acc": exact_chain,
        "teacher_forced_token_acc": tf_acc,
        "n_train": int(N), "n_test": int(Pte.shape[0]),
        "generated_examples": gen[:5].tolist(), "gold_examples": Cte[:5].tolist(),
    }


def train_latent(model, train, test, args, seed, distill_w):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    Ptr, Ctr = train; Pte, Cte = test
    N = Ptr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    t0 = time.time(); losses = []
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.steps, args.lr, args.lr_min, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        bi = torch.randint(0, N, (args.bs,), device=DEV)
        p = Ptr[bi]; c = Ctr[bi]
        logits, _ = model.latent_forward(p)               # [B,T,m]
        ce_final = F.cross_entropy(logits[:, -1], c[:, -1])
        loss = ce_final
        if distill_w > 0:
            ce_steps = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), c[:, :-1].reshape(-1))
            loss = loss + distill_w * ce_steps
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 300 == 0 or step == 1:
            print(f"[latent dw={distill_w} s{seed}] step {step}/{args.steps} loss {np.mean(losses[-50:]):.4f} elapsed {time.time()-t0:.1f}s", flush=True)
    t1 = time.time()
    # eval in batches to save memory
    accs = []; step_accs = []; nll = []
    step_correct = []; step_total = []
    all_logits = []
    for i in range(0, Pte.shape[0], 256):
        p = Pte[i:i + 256]; c = Cte[i:i + 256]
        logits, _ = model.latent_forward(p)
        accs.append((logits[:, -1].argmax(-1) == c[:, -1]).float().cpu())
        step_accs.append((logits[:, :-1].argmax(-1) == c[:, :-1]).float().cpu())
        nll.append(F.cross_entropy(logits[:, -1], c[:, -1], reduction="none").cpu())
        if i == 0:
            all_logits = logits[:5].detach().cpu()
    acc = torch.cat(accs).mean().item()
    step_acc = torch.cat(step_accs, dim=0).mean().item()
    nll_mean = torch.cat(nll).mean().item()
    # per-step state acc
    per_step = []
    for t in range(args.T):
        vals = []
        for i in range(0, Pte.shape[0], 256):
            p = Pte[i:i + 256]; c = Cte[i:i + 256]
            logits, _ = model.latent_forward(p)
            vals.append((logits[:, t].argmax(-1) == c[:, t]).float().cpu())
        per_step.append(torch.cat(vals).mean().item())
    return {
        "seed": seed, "distill_w": distill_w, "train_seconds": time.time() - t0,
        "eval_seconds": time.time() - t1, "final_train_loss": float(np.mean(losses[-50:])),
        "answer_acc": acc, "state_step_acc_mean": step_acc, "state_step_acc_per_t": per_step,
        "answer_nll": float(nll_mean), "n_train": int(N), "n_test": int(Pte.shape[0]),
        "step_logits_examples": all_logits.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["token", "latent_final", "latent_distill", "all"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m", type=int, default=7)
    ap.add_argument("--n_ops", type=int, default=4)
    ap.add_argument("--T", type=int, default=5)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n_layers", type=int, default=2)
    ap.add_argument("--n_heads", type=int, default=4)
    ap.add_argument("--d_ff", type=int, default=256)
    ap.add_argument("--n_train", type=int, default=120000)
    ap.add_argument("--n_test", type=int, default=3000)
    ap.add_argument("--distill_w", type=float, default=1.0)
    ap.add_argument("--out", default="arch_test/latent_vs_cot_tracking.json")
    ap.add_argument("--tag", default="tracking_pilot")
    args = ap.parse_args()
    out = {"tag": args.tag, "config": vars(args)}
    Ptr, Ctr = gen_tracking(args.n_train, args.m, args.n_ops, seed=123, device=DEV)
    Pte, Cte = gen_tracking(args.n_test, args.m, args.n_ops, seed=999, device=DEV)
    Lp = Ptr.shape[1]
    vocab = args.m + 3
    print(f"task tracking m={args.m} n_ops={args.n_ops}: prompt_len={Lp} chain_len={args.T} vocab={vocab} "
          f"train={args.n_train} test={args.n_test}", flush=True)
    models = {}
    if args.mode in ("token", "all"):
        tok = TinyLM(vocab, args.m, args.d, args.n_layers, args.n_heads, args.d_ff,
                     max_len=32, T=args.T, latent=False).to(DEV)
        out["token_params"] = sum(p.numel() for p in tok.parameters())
        print("token params", out["token_params"], flush=True)
        out["token"] = train_token(tok, (Ptr, Ctr), (Pte, Cte), args, args.seed)
        print("TOKEN", {k: out["token"][k] for k in ("answer_acc", "chain_step_acc", "exact_chain_acc", "teacher_forced_token_acc")}, flush=True)
    lat = TinyLM(vocab, args.m, args.d, args.n_layers, args.n_heads, args.d_ff,
                 max_len=32, T=args.T, latent=True).to(DEV)
    out["latent_params"] = sum(p.numel() for p in lat.parameters())
    print("latent params", out["latent_params"], flush=True)
    if args.mode in ("latent_final", "all"):
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        lf = TinyLM(vocab, args.m, args.d, args.n_layers, args.n_heads, args.d_ff,
                    max_len=32, T=args.T, latent=True).to(DEV)
        out["latent_final"] = train_latent(lf, (Ptr, Ctr), (Pte, Cte), args, args.seed, 0.0)
        print("LATENT_FINAL", {k: out["latent_final"][k] for k in ("answer_acc", "state_step_acc_mean", "answer_nll")}, flush=True)
    if args.mode in ("latent_distill", "all"):
        ld = TinyLM(vocab, args.m, args.d, args.n_layers, args.n_heads, args.d_ff,
                    max_len=32, T=args.T, latent=True).to(DEV)
        out["latent_distill"] = train_latent(ld, (Ptr, Ctr), (Pte, Cte), args, args.seed, args.distill_w)
        print("LATENT_DISTILL", {k: out["latent_distill"][k] for k in ("answer_acc", "state_step_acc_mean", "answer_nll")}, flush=True)
    # analytic FLOPs (tiny config) + illustrative Qwen-vocab scenario
    out["flops"] = flops_report(args.d, args.n_layers, args.d_ff, args.m, Lp, args.T)
    out["params_match"] = (out.get("token_params") == out.get("latent_params"))
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out, "params_match", out["params_match"])
    print("FLOPs", json.dumps(out["flops"], indent=1))


if __name__ == "__main__":
    main()

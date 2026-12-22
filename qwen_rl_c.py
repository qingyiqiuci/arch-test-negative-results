"""#7c: larger mined pool + KL-to-SFT + PPO clip for small-scale RL on MAWPS.

Policy: Qwen2.5-0.5B-Instruct + MAWPS full LoRA (SFT checkpoint; token CoT).
Reward: exact-match answer (verifiable, no learned RM, no format reward).

What is new vs #7b (qwen_rl.py):
  * mining candidate pool is much larger (default: longest 520 train rows; #7b: 80)
    and the mixed-variance pool (0 < correct < mine_group) is shared across the
    3 training seeds via a saved mine JSON (mine_seed=0);
  * if fewer than --min_mixed mixed prompts are found, mining is extended in
    length order over the remaining train rows until --min_mixed or exhaustion;
  * training uses PPO-style clipped surrogate (--clip_eps 0.2) over
    --ppo_epochs 2 epochs of the sampled batch, and a KL-to-SFT penalty
    (--kl_beta 0.05; k1 estimator in the loss, k3 reported) against a frozen
    copy of the SFT adapter;
  * per-step metrics: train reward, mixed-group fraction, KL(k1/k3), PPO
    approx-KL, ratio clip fraction, clip-active fraction, grad norm.
  * 30 steps, bs 4 prompts x G 6 (60 PPO updates with ppo_epochs=2, full-batch
    minibatch=24); 3 seeds (0,1,2).

Still a small pilot: one SFT base, MAWPS only, no value model, no length/format
reward, no AGI claim.  Mining/eval never use test rows.

Run examples (from E:\\file\\ai\\survive):
  # 1) mine once (shared pool) -- GPU
  python arch_test/qwen_rl_c.py --mine_only --mine_seed 0 --mine_n 520 --mine_group 4 ^
      --mine_json arch_test/qwen_rl_c_mine.json
  # 2) train 3 seeds reusing the mined pool -- GPU
  for s in 0 1 2: python arch_test/qwen_rl_c.py --seed %s --mine_from_json arch_test/qwen_rl_c_mine.json ...
  # 3) CPU tiny smoke (no formal GPU use)
  python arch_test/qwen_rl_c.py --smoke
"""
import argparse
import json
import math
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import lm_qwen_loop as L          # noqa: E402
import latent_feedback as LF      # noqa: E402
import qwen_rl as QR              # noqa: E402
from qwen_latent_proj import build_train_rows  # noqa: E402


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p)


def normq(s):
    return " ".join(str(s).lower().split())


def logprob_tokens(m, prompt, comp, device):
    """Teacher-forced per-token log-probs of completion tokens (incl. EOS)."""
    seq = list(prompt) + list(comp)
    ids = torch.tensor([seq], dtype=torch.long, device=device)
    logits = m(input_ids=ids).logits[0].float()
    start = len(prompt) - 1
    lp = F.log_softmax(logits[start:start + len(comp), :], dim=-1)
    tgt = torch.tensor(comp, dtype=torch.long, device=device)
    return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mine_seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--bs_prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=6)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--kl_beta", type=float, default=0.05)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--ppo_minibatch", type=int, default=12)
    ap.add_argument("--length_norm", dest="length_norm", action="store_true", default=True)
    ap.add_argument("--no_length_norm", dest="length_norm", action="store_false")
    ap.add_argument("--adv_mode", default="group", choices=["group", "global"])
    ap.add_argument("--mine_n", type=int, default=520)
    ap.add_argument("--mine_group", type=int, default=4)
    ap.add_argument("--min_mixed", type=int, default=12,
                    help="extend mining beyond mine_n until at least this many mixed prompts (or train exhausted)")
    ap.add_argument("--mine_only", action="store_true")
    ap.add_argument("--mine_from_json", default="")
    ap.add_argument("--mine_json", default="arch_test/qwen_rl_c_mine.json")
    ap.add_argument("--out_json", default="")
    ap.add_argument("--out_pt", default="")
    ap.add_argument("--save_steps", default="30")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def apply_smoke(args):
    """Tiny CPU smoke: 24 candidates x G2, 1 PPO step, lr 1e-3 (to exercise KL/clipping).

    Uses global-baseline advantages so that a pool of one easy (all-right) + one hard
    (all-wrong) train row still gives nonzero advantages; formal runs use group adv.
    """
    args.device = "cpu"
    args.mine_n = 24
    args.mine_group = 2
    args.min_mixed = 0            # no extension in smoke
    args.steps = 1
    args.bs_prompts = 2
    args.group = 2
    args.max_new = 24
    args.ppo_epochs = 2
    args.ppo_minibatch = 2
    args.lr = 1e-5
    args.kl_beta = 0.05
    args.clip_eps = 0.2
    args.adv_mode = "group"
    args.seed = 0
    args.mine_seed = 0
    args.save_steps = "1"
    args.mine_json = "arch_test/qwen_rl_c_smoke_mine.json"
    args.out_json = "arch_test/qwen_rl_c_smoke.json"
    args.out_pt = "arch_test/qwen_rl_c_smoke.pt"
    return args


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def mine_pool(m, tok, train_rows, args, device, train_q, test_q):
    """Mine mixed-variance prompts from train rows only (length-descending order)."""
    t0 = time.time()
    order = sorted(range(len(train_rows)), key=lambda i: (-len(train_rows[i]["t_ids"]), i))
    mined = set()
    stats = {}
    mixed = []
    G = args.mine_group

    def record(i, comps):
        r = train_rows[i]
        texts, oks = [], []
        for c in comps:
            _, text, ok = QR.reward_of(tok, c, r["gold"])
            texts.append(text)
            oks.append(bool(ok))
        c = int(sum(oks))
        stats[i] = {
            "train_index": i, "raw_index": r.get("index"), "gold": r["gold"], "n_correct": c, "n": G,
            "p_len": len(r["p_ids"]), "t_len": len(r["t_ids"]), "question": r["question"],
        }
        mined.add(i)
        if 0 < c < G:
            mixed.append({
                "train_index": i, "raw_index": r.get("index"), "gold": r["gold"], "question": r["question"],
                "p_ids": list(r["p_ids"]), "t_ids": list(r["t_ids"]),
                "n_correct": c, "mine_texts": texts,
            })
        return c

    def run_rows(idxs, tag, stop_at=None):
        for k, i in enumerate(idxs):
            r = train_rows[i]
            comps = QR._sample_one_group(m, tok, r["p_ids"], group=G, temp=args.temp, top_p=args.top_p,
                                         max_new=args.max_new, do_sample=True)
            record(i, comps)
            if (k + 1) % 25 == 0 or (k + 1) == len(idxs):
                print(f"[mine:{tag}] {len(mined)}/{len(order)} rows, mixed={len(mixed)}, elapsed {time.time()-t0:.1f}s", flush=True)
            if stop_at is not None and len(mixed) >= stop_at:
                break

    initial = order[:min(args.mine_n, len(order))]
    run_rows(initial, "initial")
    extended = 0
    if len(mixed) < args.min_mixed and len(initial) < len(order):
        rest = order[len(initial):]
        before = len(mined)
        run_rows(rest, "extend", stop_at=args.min_mixed)
        extended = len(mined) - before
    counts = {
        "mixed": len(mixed),
        "all_wrong": sum(1 for s in stats.values() if s["n_correct"] == 0),
        "all_right": sum(1 for s in stats.values() if s["n_correct"] == s["n"]),
        "mined": len(mined),
        "candidates_initial": len(initial),
        "extended": extended,
    }
    # leakage guard: every mixed prompt must be a train question and not a test question
    mixed_q = set(normq(x["question"]) for x in mixed)
    in_train = all(normq(x["question"]) in train_q for x in mixed)
    in_train_idx = all(0 <= x["train_index"] < len(train_rows) and normq(train_rows[x["train_index"]]["question"]) == normq(x["question"]) for x in mixed)
    overlap_test = len(mixed_q & test_q)
    print(f"mine done: {counts}; in_train={in_train and in_train_idx}, mixed∩test={overlap_test}, {time.time()-t0:.1f}s", flush=True)
    if overlap_test:
        raise SystemExit("FATAL: mined pool overlaps test questions")
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "candidate_order": "len(t_ids) desc (stable), train rows only",
        "mine_n": args.mine_n, "mine_group": G, "mine_seed": args.mine_seed,
        "temp": args.temp, "top_p": args.top_p, "max_new": args.max_new,
        "min_mixed": args.min_mixed,
        "train_rows": len(train_rows), "train_raw": None, "test_raw": None,
        "mined_rows": len(mined), "extended_rows": extended,
        "counts": counts, "mixed_pool": mixed,
        "per_row": [stats[i] for i in order if i in stats],
        "leakage": {
            "mixed_in_train": bool(in_train and in_train_idx),
            "mixed_intersect_test_all": int(overlap_test),
            "note": "test30/test120 are subsets of the 520 test rows; see qwen_rl_c_report.py for full checks",
        },
        "mine_seconds": time.time() - t0,
    }


def load_mined_pool(path, tok, train_rows, train_q, test_q):
    d = json.load(open(path, encoding="utf-8"))
    pool = []
    for x in d["mixed_pool"]:
        q = x["question"]
        prompt = "Question: %s\nAnswer:" % q.strip()
        p_ids = list(x.get("p_ids") or tok.encode(prompt, add_special_tokens=False))
        # verify cached ids / question
        if normq(q) not in train_q:
            raise SystemExit(f"FATAL: mined row not in train: {q[:80]}")
        if normq(q) in test_q:
            raise SystemExit(f"FATAL: mined row in test: {q[:80]}")
        if p_ids != tok.encode(prompt, add_special_tokens=False):
            p_ids = tok.encode(prompt, add_special_tokens=False)
        pool.append({"train_index": x["train_index"], "raw_index": x.get("raw_index"), "gold": x["gold"], "question": q,
                     "p_ids": p_ids, "t_ids": list(x.get("t_ids") or []),
                     "n_correct": x.get("n_correct")})
    return d, pool


def main():
    args = parse_args()
    if args.smoke:
        args = apply_smoke(args)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("WARN: cuda requested but not available; using cpu", flush=True)
        device = "cpu"
    QR.DEV = device

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    data_path = resolve(args.data)
    report_path = resolve(args.report)
    model_dir = resolve(args.model_dir)
    adapter_path = resolve(args.adapter_path)

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    train_rows = build_train_rows(tok, str(data_path), max_len=64)
    raw = json.load(open(data_path, encoding="utf-8"))
    test_q = set(normq(r["question"]) for r in raw["test"] if str(r.get("result", "")).strip())
    train_q = set(normq(r["question"]) for r in train_rows)
    raw_train_q = set(normq(r["question"]) for r in raw["train"] if str(r.get("result", "")).strip() and "####" not in r["question"])
    print(f"train rows {len(train_rows)}; train_raw {len(raw['train'])}; test {len(raw['test'])}", flush=True)
    print(f"leakage guard: train_q {len(train_q)} test_q {len(test_q)} overlap {len(train_q & test_q)}; raw_train∩test {len(raw_train_q & test_q)}", flush=True)
    if train_q & test_q or raw_train_q & test_q:
        raise SystemExit("FATAL: train/test question overlap")

    t_all = time.time()
    m = L.load_model(types.SimpleNamespace(model_dir=str(model_dir), lora_r=32, lora_alpha=64.0), device,
                     lora=True, adapter_path=str(adapter_path))
    lora_params = [(n, p) for n, p in m.named_parameters() if "lora_A" in n or "lora_B" in n]
    print(f"LoRA tensors {len(lora_params)}, params {sum(p.numel() for _, p in lora_params)}; device={device}", flush=True)

    mine_path = resolve(args.mine_json)
    if args.mine_from_json:
        mine, train_pool = load_mined_pool(str(resolve(args.mine_from_json)), tok, train_rows, train_q, test_q)
        print(f"loaded mined pool from {args.mine_from_json}: mixed {len(train_pool)}", flush=True)
        mine["loaded_from"] = args.mine_from_json
    else:
        mine = mine_pool(m, tok, train_rows, args, device, train_q, test_q)
        mine["train_raw"] = len(raw["train"])
        mine["test_raw"] = len(raw["test"])
        save_json(mine_path, mine)
        train_pool = mine["mixed_pool"]
        print(f"saved mined pool -> {mine_path}", flush=True)

    if args.mine_only:
        print(f"mine_only done; mixed {len(train_pool)}; total {time.time()-t_all:.1f}s", flush=True)
        return

    if len(train_pool) == 0:
        if args.smoke:
            # one easy (short target) + one hard (longest target) train row -> global adv != 0
            pick = [0, len(train_rows) - 1]
            train_pool = [{"train_index": i, "gold": train_rows[i]["gold"], "question": train_rows[i]["question"],
                           "raw_index": train_rows[i].get("index"),
                           "p_ids": list(train_rows[i]["p_ids"]), "t_ids": list(train_rows[i]["t_ids"]), "n_correct": None}
                          for i in pick]
            args.adv_mode = "global"
            print(f"SMOKE fallback: no mixed prompt found; using train rows {pick} (easy+hard) as pool, adv_mode=global", flush=True)
        else:
            raise SystemExit("FATAL: mined pool is empty; cannot train")

    bs_eff = min(args.bs_prompts, len(train_pool))
    if bs_eff != args.bs_prompts:
        print(f"WARN: pool {len(train_pool)} < bs_prompts {args.bs_prompts}; bs_eff={bs_eff}", flush=True)

    out_json = resolve(args.out_json) if args.out_json else (HERE / f"qwen_rl_c_s{args.seed}.json")
    out_pt = resolve(args.out_pt) if args.out_pt else (HERE / f"qwen_rl_c_s{args.seed}.pt")
    save_steps = sorted(set(int(x) for x in str(args.save_steps).split(",") if str(x).strip()))

    mine_summary = {
        "mine_json": str(mine_path), "mine_n": args.mine_n, "mine_group": args.mine_group,
        "mine_seed": args.mine_seed, "mined_rows": mine.get("mined_rows"),
        "extended_rows": mine.get("extended_rows"), "counts": mine.get("counts"),
        "mixed_pool_size": len(train_pool),
        "mixed_pool": [{"train_index": r.get("train_index"), "gold": r["gold"], "question": r["question"],
                        "raw_index": r.get("raw_index"),
                        "n_correct": r.get("n_correct"), "p_len": len(r["p_ids"]), "t_len": len(r.get("t_ids") or [])}
                       for r in train_pool],
    }
    out = {
        "config": vars(args), "device": device, "train_rows": len(train_rows),
        "train_raw": len(raw["train"]), "test_raw": len(raw["test"]),
        "leakage": {"train_q_intersect_test": len(train_q & test_q), "raw_train_intersect_test": len(raw_train_q & test_q),
                    "mixed_in_train": bool(mine.get("leakage", {}).get("mixed_in_train", True)),
                    "mixed_intersect_test": int(mine.get("leakage", {}).get("mixed_intersect_test_all", 0))},
        "mine": mine_summary, "steps": [], "saved_adapters": [],
    }
    save_json(out_json, out)
    print(f"train_pool={len(train_pool)} mixed prompts; bs_eff={bs_eff}; steps={args.steps}; "
          f"kl_beta={args.kl_beta}; clip_eps={args.clip_eps}; ppo_epochs={args.ppo_epochs}; "
          f"ppo_minibatch={args.ppo_minibatch}; lr={args.lr}", flush=True)

    m_ref = None
    if args.kl_beta > 0:
        m_ref = L.load_model(types.SimpleNamespace(model_dir=str(model_dir), lora_r=32, lora_alpha=64.0), device,
                             lora=True, adapter_path=str(adapter_path))
        m_ref.eval()
        for p in m_ref.parameters():
            p.requires_grad_(False)
        print("frozen SFT reference model loaded for KL", flush=True)

    opt = torch.optim.AdamW([p for _, p in lora_params], lr=args.lr, weight_decay=args.wd)
    rng = random.Random(args.seed + 99)
    t_start = time.time()

    for step in range(1, args.steps + 1):
        ts = time.time()
        batch = rng.sample(train_pool, bs_eff)
        prompts = [r["p_ids"] for r in batch]
        comps_rows = QR.sample_generations(m, tok, batch, group=args.group, temp=args.temp, top_p=args.top_p,
                                           max_new=args.max_new, batch=bs_eff, pad_id=pad_id, do_sample=True)
        rewards, texts = [], []
        for r, comps in zip(batch, comps_rows):
            rr = []
            for c in comps:
                _, text, ok = QR.reward_of(tok, c, r["gold"])
                rr.append(1.0 if ok else 0.0)
                texts.append(text)
            rewards.append(rr)

        if args.adv_mode == "group":
            advs_flat = []
            for rr in rewards:
                mean = float(np.mean(rr))
                std = float(np.std(rr))
                advs_flat.extend([(x - mean) / (std + 1e-6) for x in rr])
        else:
            flat = [x for rr in rewards for x in rr]
            mean = float(np.mean(flat))
            std = float(np.std(flat))
            advs_flat = [(x - mean) / (std + 1e-6) for x in flat]

        flat_prompts, flat_comps, flat_adv = [], [], []
        for i, (r, comps) in enumerate(zip(batch, comps_rows)):
            for j, c in enumerate(comps):
                flat_prompts.append(r["p_ids"])
                flat_comps.append(c)
                flat_adv.append(advs_flat[i * args.group + j])
        N = len(flat_comps)

        # behavior-policy log-probs (detached) for PPO ratio
        m.eval()
        old_lps = []
        with torch.no_grad():
            for p, c in zip(flat_prompts, flat_comps):
                old_lps.append(logprob_tokens(m, p, c, device).detach())
        ref_lps = None
        if m_ref is not None:
            ref_lps = []
            with torch.no_grad():
                for p, c in zip(flat_prompts, flat_comps):
                    ref_lps.append(logprob_tokens(m_ref, p, c, device).detach())

        m.train()
        ep_stats = []
        for epoch in range(max(1, args.ppo_epochs)):
            order_idx = list(range(N))
            random.Random(args.seed * 100000 + step * 100 + epoch).shuffle(order_idx)
            mb_size = max(1, min(args.ppo_minibatch, N))
            for mb_start in range(0, N, mb_size):
                mb = order_idx[mb_start:mb_start + mb_size]
                opt.zero_grad(set_to_none=True)
                pol_terms, kl1_terms, kl3_terms, ppo_kl_terms = [], [], [], []
                clip_tok = clip_active_tok = tok_total = 0
                ratio_sum = 0.0
                for idx in mb:
                    p, c, A = flat_prompts[idx], flat_comps[idx], flat_adv[idx]
                    new_lp = logprob_tokens(m, p, c, device)
                    old = old_lps[idx]
                    ratio = torch.exp(new_lp - old)
                    if args.clip_eps > 0:
                        r_clamped = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps)
                        surr1 = ratio * A
                        surr2 = r_clamped * A
                        surr = torch.minimum(surr1, surr2)
                        clip_active_tok += int((surr2 < surr1).sum().item())
                        clip_tok += int(((ratio < 1.0 - args.clip_eps) | (ratio > 1.0 + args.clip_eps)).sum().item())
                    else:
                        surr = ratio * A
                    n = len(c)
                    tok_total += n
                    ratio_sum += float(ratio.sum().item())
                    pol_terms.append(-(surr.mean() if args.length_norm else surr.sum()))
                    if ref_lps is not None:
                        nl = new_lp.detach()
                        rf = ref_lps[idx]
                        d = rf - nl
                        kl1_terms.append((nl - rf).mean())
                        kl3_terms.append((torch.exp(d) - 1.0 - d).mean())
                        ppo_kl_terms.append(((ratio.detach() - 1.0) - torch.log(ratio.detach())).mean())
                pol_loss = torch.stack(pol_terms).mean()
                if kl1_terms:
                    kl1 = torch.stack(kl1_terms).mean()
                    kl3 = torch.stack(kl3_terms).mean()
                    ppo_kl = torch.stack(ppo_kl_terms).mean()
                else:
                    kl1 = torch.zeros((), device=device)
                    kl3 = torch.zeros((), device=device)
                    ppo_kl = torch.zeros((), device=device)
                loss = pol_loss + args.kl_beta * kl1
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_([p for _, p in lora_params], args.grad_clip)
                opt.step()
                ep_stats.append({
                    "epoch": epoch, "mb": mb_start // mb_size, "n_seq": len(mb),
                    "loss": float(loss.detach().cpu()), "policy_loss": float(pol_loss.detach().cpu()),
                    "kl_k1": float(kl1.detach().cpu()), "kl_k3": float(kl3.detach().cpu()),
                    "ppo_kl": float(ppo_kl.detach().cpu()),
                    "clip_frac": clip_tok / max(1, tok_total), "clip_active_frac": clip_active_tok / max(1, tok_total),
                    "mean_ratio": ratio_sum / max(1, tok_total), "grad_norm": float(gn),
                })

        mean_r = float(np.mean([np.mean(rr) for rr in rewards]))
        frac_mixed = float(np.mean([len(set(rr)) > 1 for rr in rewards]))
        frac_zero_adv_groups = float(np.mean([
            all(abs(a) < 1e-12 for a in advs_flat[i * args.group:(i + 1) * args.group])
            for i in range(len(batch))
        ]))
        rec = {
            "step": step, "mean_train_reward": mean_r, "frac_mixed_groups": frac_mixed,
            "frac_zero_adv_groups": frac_zero_adv_groups,
            "mean_adv_abs": float(np.mean(np.abs(advs_flat))),
            "mean_comp_tokens": float(np.mean([len(c) for c in flat_comps])),
            "n_seq": N, "updates": len(ep_stats),
            "loss": float(np.mean([e["loss"] for e in ep_stats])),
            "policy_loss": float(np.mean([e["policy_loss"] for e in ep_stats])),
            "kl_k1": float(np.mean([e["kl_k1"] for e in ep_stats])),
            "kl_k3": float(np.mean([e["kl_k3"] for e in ep_stats])),
            "ppo_kl": float(np.mean([e["ppo_kl"] for e in ep_stats])),
            "clip_frac": float(np.mean([e["clip_frac"] for e in ep_stats])),
            "clip_active_frac": float(np.mean([e["clip_active_frac"] for e in ep_stats])),
            "mean_ratio": float(np.mean([e["mean_ratio"] for e in ep_stats])),
            "grad_norm": float(np.mean([e["grad_norm"] for e in ep_stats])),
            "epochs": ep_stats,
            "sample_texts": texts[:4],
            "step_seconds": time.time() - ts,
            "elapsed": time.time() - t_start,
        }
        out["steps"].append(rec)
        print(f"[rl] step {step}/{args.steps} trainR {mean_r:.3f} mixed {frac_mixed:.2f} loss {rec['loss']:.4f} "
              f"kl1 {rec['kl_k1']:.5f} kl3 {rec['kl_k3']:.5f} clip {rec['clip_frac']:.4f}/{rec['clip_active_frac']:.4f} "
              f"grad {rec['grad_norm']:.3f} {rec['step_seconds']:.1f}s", flush=True)

        if step in save_steps or step == args.steps:
            if step == args.steps:
                pt_path = str(out_pt)
            else:
                pt_path = str(out_pt.with_name(out_pt.stem + f"_step{step}" + out_pt.suffix))
            L.save_adapter(m, pt_path)
            out["saved_adapters"].append({"step": step, "path": pt_path})
            print(f"  saved adapter step {step}: {pt_path}", flush=True)
        save_json(out_json, out)

    out["train_seconds"] = time.time() - t_start
    out["total_seconds"] = time.time() - t_all
    out["final"] = {
        "last_step": out["steps"][-1]["step"],
        "mean_train_reward_last": out["steps"][-1]["mean_train_reward"],
        "mean_train_reward_first": out["steps"][0]["mean_train_reward"],
        "kl_k1_last": out["steps"][-1]["kl_k1"],
        "kl_k3_last": out["steps"][-1]["kl_k3"],
        "clip_frac_last": out["steps"][-1]["clip_frac"],
        "clip_active_frac_last": out["steps"][-1]["clip_active_frac"],
    }
    save_json(out_json, out)
    print(f"saved {out_json}; train {out['train_seconds']:.1f}s; total {out['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

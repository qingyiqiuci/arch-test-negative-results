"""Experiment #7: small-scale reasoning RL with verifiable reward (Qwen2.5-0.5B + MAWPS LoRA).

Policy: Qwen2.5-0.5B-Instruct + MAWPS full LoRA (SFT checkpoint; token CoT).
RL: group-relative policy optimization (GRPO/REINFORCE with group baseline) on
train QA rows; reward = exact-match answer (verifiable, no learned reward model).
At each step: sample G completions per train prompt (temperature/top-p), compute
reward r in {0,1}, group-normalize advantage (r - mean)/(std + eps), maximize
advantage-weighted sum of completion log-probs (on-policy; one update per batch;
no PPO clipping; optional small KL to the initial SFT policy is NOT used in this
pilot). Evaluate greedy test accuracy and pass@k sampling on the same 30 test
rows. Monitor format/answer-parse/correctness to detect reward hacking.
Toy/small pilot; not a claim of general RL capability; no AGI claims.
"""
import argparse, json, math, os, random, sys, time, types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers import DynamicCache

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import build_train_rows

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def left_pad(prompts, pad_id, device=DEV):
    m = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), m), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((len(prompts), m), dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        ids[i, m - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        attn[i, m - len(p):] = 1
    return ids, attn, m


@torch.no_grad()
def _sample_one_group(m, tok, p_ids, group, temp=0.9, top_p=0.95, max_new=64, do_sample=True):
    """Sample `group` completions for ONE prompt with the same cached loop used by the
    token-CoT baseline (25/30). NOTE: HF `m.generate` on this LoRA-wrapped model gave a
    different (16/30) greedy baseline in diagnosis, so we do NOT use it for RL/eval."""
    m.eval()
    dev = DEV
    inp = torch.tensor([p_ids] * group, dtype=torch.long, device=dev)
    cache = DynamicCache()
    out = m(input_ids=inp, use_cache=True, cache=cache, logits_to_keep=1)
    logits = out.logits[:, -1, :].float()
    gens = [[] for _ in range(group)]
    done = [False] * group
    for t in range(max_new):
        if do_sample:
            l = logits / max(temp, 1e-6)
            if top_p < 1.0:
                sl = torch.sort(l, descending=True)
                probs = torch.softmax(sl.values, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                keep = cum - probs < top_p
                keep[:, 0] = True
                newl = torch.full_like(l, float("-inf"))
                newl.scatter_(1, sl.indices, torch.where(keep, sl.values, torch.tensor(float("-inf"), device=dev)))
                l = newl
            nxt = torch.multinomial(torch.softmax(l, dim=-1), 1).squeeze(-1).tolist()
        else:
            nxt = logits.argmax(-1).tolist()
        for g in range(group):
            if done[g]:
                continue
            tid = int(nxt[g]); gens[g].append(tid)
            if tid == L.EOS:
                done[g] = True
        if all(done):
            break
        if t == max_new - 1:
            break
        # feed embeddings of the chosen tokens (like the token CoT loop)
        nt = torch.tensor(nxt, dtype=torch.long, device=dev)
        e = m.model.embed_tokens.weight[nt].view(group, 1, -1).to(torch.bfloat16)
        out = m(inputs_embeds=e, use_cache=True, cache=cache, logits_to_keep=1)
        logits = out.logits[:, -1, :].float()
    return gens


@torch.no_grad()
def sample_generations(m, tok, rows, group=1, temp=0.9, top_p=0.95, max_new=64, batch=8,
                       pad_id=0, do_sample=True):
    """Return list of per-row lists of completion token-id lists (prompt excluded)."""
    out_rows = []
    for r in rows:
        out_rows.append(_sample_one_group(m, tok, r["p_ids"], group, temp=temp, top_p=top_p,
                                          max_new=max_new, do_sample=do_sample))
    return out_rows


def reward_of(tok, comp_tokens, gold):
    text = tok.decode([t for t in comp_tokens if t not in (L.EOS,)], skip_special_tokens=True)
    ok = bool(L.is_correct(text, gold))
    return (1.0 if ok else 0.0), text, ok


def logprob_sums(m, tok, prompts, comps, pad_id=0):
    """Teacher-forced log-prob sum of completion tokens (incl. EOS), per sequence with NO
    padding (avoids left-pad/position issues; 24-36 short sequences per step is cheap)."""
    lps, nts = [], []
    for p, c in zip(prompts, comps):
        seq = list(p) + list(c)
        ids = torch.tensor([seq], dtype=torch.long, device=DEV)
        logits = m(input_ids=ids).logits[0].float()
        start = len(p) - 1
        lp = F.log_softmax(logits[start:start + len(c), :], dim=-1)
        tgt = torch.tensor(c, dtype=torch.long, device=DEV)
        lps.append(lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum())
        nts.append(len(c))
    return torch.stack(lps), torch.tensor(nts, device=DEV)


@torch.no_grad()
def eval_accuracy(m, tok, rows, group=1, temp=0.9, top_p=0.95, max_new=56, batch=8,
                  pad_id=0, do_sample=True, pass_k=8):
    m.eval()
    comps = sample_generations(m, tok, rows, group=group, temp=temp, top_p=top_p,
                               max_new=max_new, batch=batch, pad_id=pad_id, do_sample=do_sample)
    n = len(rows); per_row = []
    for r, comps_r in zip(rows, comps):
        texts, oks = [], []
        for c in comps_r:
            _, text, ok = reward_of(tok, c, r["gold"])
            texts.append(text); oks.append(ok)
        per_row.append({"gold": r["gold"], "texts": texts, "oks": oks})
    # pass@k unbiased estimator (if group >= k); for k=1 = mean correct
    def pass_at(c, n, k):
        kk = min(k, n)
        if n - c < kk:
            return 1.0
        return 1.0 - math.comb(n - c, kk) / math.comb(n, kk)
    ks = [k for k in (1, 2, 4, 8) if k <= group]
    res = {"n": n, "samples_per_row": group, "pass@k": {}}
    for k in ks:
        res["pass@k"][str(k)] = float(np.mean([pass_at(sum(p["oks"]), len(p["oks"]), k) for p in per_row]))
    res["mean_reward"] = float(np.mean([np.mean(p["oks"]) for p in per_row]))
    res["per_row"] = per_row
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter_path", default="ckpt_QM8_MAWPS_full_s0/adapter.pt")
    ap.add_argument("--data", default="data/real/calc_mawps.json")
    ap.add_argument("--report", default="reports/QM8_MAWPS_full_s0.json")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max_new", type=int, default=56)
    ap.add_argument("--eval_max_new", type=int, default=56)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--bs_prompts", type=int, default=4)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--passk", type=int, default=8)
    ap.add_argument("--train_mode", default="all", choices=["all", "hard", "mixed", "mixed_groups"])
    ap.add_argument("--mine_n", type=int, default=120)
    ap.add_argument("--mine_group", type=int, default=4)
    ap.add_argument("--adv_mode", default="group", choices=["group", "global"])
    ap.add_argument("--length_norm", action="store_true")
    ap.add_argument("--out_json", default="arch_test/qwen_rl.json")
    ap.add_argument("--out_pt", default="arch_test/qwen_rl.pt")
    args = ap.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    rows_all, selected, sel_meta = LF.select_rows(tok, args.data, args.report, args.n, 10, 40, args.eval_seed)
    train_rows = build_train_rows(tok, args.data, max_len=64)
    print(f"train rows {len(train_rows)}; test {len(selected)}", flush=True)
    m = L.load_model(types.SimpleNamespace(model_dir=args.model_dir, lora_r=32, lora_alpha=64.0), DEV,
                     lora=True, adapter_path=args.adapter_path)
    lora_params = [(n, p) for n, p in m.named_parameters() if "lora_A" in n or "lora_B" in n]
    print(f"LoRA tensors {len(lora_params)}, params {sum(p.numel() for _, p in lora_params)}", flush=True)
    out = {"config": vars(args), "selection": sel_meta, "train_rows": len(train_rows),
           "baseline": {}, "steps": []}
    train_pool = train_rows
    if args.train_mode == "mixed_groups":
        cand = sorted(train_rows, key=lambda r: len(r["t_ids"]), reverse=True)[:args.mine_n]
        ev_m = eval_accuracy(m, tok, cand, group=args.mine_group, do_sample=True, temp=args.temp,
                             top_p=args.top_p, max_new=args.max_new, batch=8, pad_id=pad_id)
        mixed = []; n_wrong = 0; n_right = 0
        for r, pr in zip(cand, ev_m["per_row"]):
            c = sum(pr["oks"])
            if c == 0: n_wrong += 1
            elif c == len(pr["oks"]): n_right += 1
            else: mixed.append(r)
        print(f"mixed_groups mine: {len(mixed)} mixed / {n_wrong} all-wrong / {n_right} all-right among {len(cand)} longest train rows (group={args.mine_group})", flush=True)
        out["mine"] = {"cand": len(cand), "mixed": len(mixed), "n_wrong": n_wrong, "n_right": n_right,
                       "mixed_golds": [r["gold"] for r in mixed[:20]]}
        if len(mixed) >= 4:
            train_pool = mixed
            print(f"train_pool = {len(train_pool)} mixed prompts; adv_mode=group", flush=True)
        else:
            wrong = [r for r, pr in zip(cand, ev_m["per_row"]) if sum(pr["oks"]) == 0]
            others = [r for r in train_rows if r not in wrong]
            rng0 = random.Random(args.seed + 3)
            train_pool = wrong[:16] + rng0.sample(others, 16)
            args.adv_mode = "global"
            print(f"train_pool fallback {len(train_pool)}; adv_mode=global", flush=True)
    elif args.train_mode in ("hard", "mixed"):
        cand = sorted(train_rows, key=lambda r: len(r["t_ids"]), reverse=True)[:args.mine_n]
        ev_m = eval_accuracy(m, tok, cand, group=1, do_sample=False, max_new=args.max_new,
                             batch=8, pad_id=pad_id)
        wrong = [r for r, pr in zip(cand, ev_m["per_row"]) if not pr["oks"][0]]
        print(f"hard mine: {len(wrong)}/{len(cand)} wrong among longest {len(cand)} train rows", flush=True)
        out["mine"] = {"cand": len(cand), "wrong": len(wrong),
                       "wrong_golds": [r["gold"] for r in wrong[:20]]}
        if args.train_mode == "hard":
            train_pool = wrong if len(wrong) >= 8 else train_rows
        else:
            n_each = max(8, min(len(wrong), 40))
            others = [r for r in train_rows if r not in wrong]
            rng0 = random.Random(args.seed + 3)
            train_pool = wrong[:n_each] + rng0.sample(others, min(n_each, len(others)))
        print(f"train_pool size {len(train_pool)} (mode {args.train_mode})", flush=True)
    # baseline eval
    t0 = time.time()
    base_greedy = eval_accuracy(m, tok, selected, group=1, do_sample=False, max_new=args.eval_max_new,
                                batch=8, pad_id=pad_id)
    print(f"BASELINE greedy: pass@1 {base_greedy['pass@k']['1']:.4f} ({time.time()-t0:.1f}s)", flush=True)
    out["baseline"]["greedy"] = {k: v for k, v in base_greedy.items() if k != "per_row"}
    out["baseline"]["greedy"]["correct"] = int(round(base_greedy["pass@k"]["1"] * len(selected)))
    t1 = time.time()
    base_pass = eval_accuracy(m, tok, selected, group=args.passk, do_sample=True, temp=args.temp,
                              top_p=args.top_p, max_new=args.eval_max_new, batch=8, pad_id=pad_id,
                              pass_k=args.passk)
    print(f"BASELINE pass@{args.passk}: {[(k, round(v,3)) for k,v in base_pass['pass@k'].items()]} ({time.time()-t1:.1f}s)", flush=True)
    out["baseline"]["passk"] = {k: v for k, v in base_pass.items() if k != "per_row"}
    # optimizer over LoRA params (and lm_head? LoRA only; model head frozen)
    opt = torch.optim.AdamW([p for _, p in lora_params], lr=args.lr, weight_decay=args.wd)
    rng = random.Random(args.seed + 99)
    tstart = time.time()
    for step in range(1, args.steps + 1):
        batch = rng.sample(train_pool, args.bs_prompts)
        prompts = [r["p_ids"] for r in batch]
        comps_rows = sample_generations(m, tok, batch, group=args.group, temp=args.temp, top_p=args.top_p,
                                        max_new=args.max_new, batch=args.bs_prompts, pad_id=pad_id, do_sample=True)
        rewards = []; texts = []; all_comps = []
        for r, comps in zip(batch, comps_rows):
            rr = []
            for c in comps:
                rw, text, ok = reward_of(tok, c, r["gold"])
                rr.append(rw); texts.append(text); all_comps.append(c)
            rewards.append(rr)
        advs = []
        if args.adv_mode == "group":
            for rr in rewards:
                mean = float(np.mean(rr)); std = float(np.std(rr))
                advs.extend([(x - mean) / (std + 1e-6) for x in rr])
        else:
            flat = [x for rr in rewards for x in rr]
            mean = float(np.mean(flat)); std = float(np.std(flat))
            advs = [(x - mean) / (std + 1e-6) for x in flat]
        adv = torch.tensor(advs, dtype=torch.float32, device=DEV)
        # log-prob of the sampled completions under current policy (on-policy)
        m.train()
        lp_sum, n_tok = logprob_sums(m, tok, [p for p in prompts for _ in range(args.group)], all_comps, pad_id=pad_id)
        # normalize per-token? use sum; optional length normalization
        lp_used = lp_sum / n_tok.clamp(min=1) if args.length_norm else lp_sum
        loss = -(adv * lp_used).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in lora_params], args.grad_clip)
        opt.step()
        mean_r = float(np.mean([np.mean(rr) for rr in rewards]))
        frac_mixed = float(np.mean([len(set(rr)) > 1 for rr in rewards]))
        out["steps"].append({"step": step, "mean_train_reward": mean_r, "frac_mixed_groups": frac_mixed,
                             "loss": float(loss.detach().cpu()), "mean_adv_abs": float(adv.abs().mean().item()),
                             "mean_comp_tokens": float(n_tok.float().mean().item()),
                             "sample_texts": texts[:2]})
        if step % 5 == 0 or step == 1:
            print(f"[rl] step {step}/{args.steps} trainR {mean_r:.3f} mixed {frac_mixed:.2f} loss {float(loss.detach().cpu()):.4f} elapsed {time.time()-tstart:.1f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_accuracy(m, tok, selected, group=1, do_sample=False, max_new=args.eval_max_new,
                               batch=8, pad_id=pad_id)
            correct = int(round(ev["pass@k"]["1"] * len(selected)))
            print(f"  EVAL step {step} greedy {correct}/{len(selected)} ({ev['pass@k']['1']:.4f})", flush=True)
            out["steps"][-1]["eval_greedy"] = {"correct": correct, "n": len(selected), "pass@1": ev["pass@k"]["1"]}
            out["steps"][-1]["eval_per_row"] = ev["per_row"]
            if step == args.steps:
                out["final"] = {"greedy": {k: v for k, v in ev.items() if k != "per_row"},
                                "per_row": ev["per_row"]}
            json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # final pass@k on test
    t2 = time.time()
    evk = eval_accuracy(m, tok, selected, group=args.passk, do_sample=True, temp=args.temp,
                        top_p=args.top_p, max_new=args.eval_max_new, batch=8, pad_id=pad_id,
                        pass_k=args.passk)
    print(f"FINAL pass@{args.passk}: {[(k, round(v,3)) for k,v in evk['pass@k'].items()]} ({time.time()-t2:.1f}s)", flush=True)
    out["final"]["passk"] = {k: v for k, v in evk.items() if k != "per_row"}
    out["final"]["passk_per_row"] = evk["per_row"]
    out["train_seconds"] = time.time() - tstart
    try:
        L.save_adapter(m, str(ROOT / args.out_pt))
        out["saved_adapter"] = args.out_pt
    except Exception as e:
        out["save_adapter_error"] = repr(e)
    json.dump(out, open(ROOT / args.out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", args.out_json, "total", time.time() - tstart, flush=True)


if __name__ == "__main__":
    main()

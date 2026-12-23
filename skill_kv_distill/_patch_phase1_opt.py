import json
c = json.load(open('skill_kv_distill_config.json', encoding='utf-8'))
c['steps'] = 240
c['bs'] = 8
c['pilot_steps'] = 240
c['warmup_steps'] = 20
c['eval_bs'] = 8
c['ood_eval_bs'] = 128
c['budget_note'] = ('Phase-0 budget frozen: 240 steps x bs 8 = 1920 samples (12.8 epochs over 150 rollouts), warmup 20, cosine to 0.1x, '
                    'lr 3e-4, AdamW betas (0.9,0.95), wd 0, clip 1.0, LoRA r32 alpha64, all attn+MLP linears, bf16 base, fp32 LoRA masters. '
                    'Earlier pilot with 150 steps x bs4 (600 samples) gave SFT .55 / KL .60 and was NOT used; 240x8 is the frozen Phase-1 budget '
                    '(same recipe as pre-fix train[:29] pilot which gave .64/.63). Test was not used to pick budget; budget picked from pilot convergence/dev only.')
c['ood_eval_bs_note'] = ('OOD SVAMP 300 eval batch = 128 (engineering only; greedy/extract/judge/max_new=256 unchanged; Base OOD checked ~0.5667). '
                          'Test-100 eval batch = 8 (same as probe). Merged models evaluated on test only; no full merged OOD (H2b uses LoRA SFT/KL OOD).')
json.dump(c, open('skill_kv_distill_config.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('config:', {k: c[k] for k in ('steps', 'bs', 'pilot_steps', 'warmup_steps', 'eval_bs', 'ood_eval_bs', 'lr', 'kl_type')})

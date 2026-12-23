import json, os, sys, time
sys.path.insert(0, r'E:\file\ai\survive\skill_kv_distill')
import skill_kv_common as C
import skill_kv_distill as M
import torch

cfg = M.load_frozen_config()
tok = M.get_tokenizer()
skill = M._skill_for_selected(cfg)
test_rows = C.load_task(cfg['task'])['test']
ood_rows = C.load_task(cfg['ood_task'])['test']
print('cfg task', cfg['task'], 'skill sha', cfg['skill_sha256'][:8], 'n_ex sk', skill['n_examples'])

# merge pilot KL adapter & check
ap = os.path.join(M.OUT, 'skill_kv_distill_pilot_ckpt_KL_s0.pt')
mp = os.path.join(M.MERGED_DIR, 'PILOT_KL_s0.pt')
os.makedirs(M.MERGED_DIR, exist_ok=True)
C.save_merged_state(ap, mp, seed=0, r=cfg['lora_r'], alpha=cfg['lora_alpha'])
chk = M.merge_check_for(ap, mp, 0, cfg, tok)
print('merge check:', {k: chk[k] for k in ('logit_max_abs_diff', 'logit_mean_abs_diff', 'argmax_agreement', 'pass')}, flush=True)

# eval merged on test
mm = C.load_merged_model(mp)
mev = C.evaluate_model(mm, tok, test_rows, teacher=False, task=cfg['task'], skill=skill, max_new_tokens=cfg['max_new_tokens'])
del mm; torch.cuda.empty_cache()
print('merged KL test acc=%.4f (%d/%d)' % (mev['acc'], mev['n_correct'], mev['n_total']), flush=True)

# OOD evals: Base, SFT, KL, merged KL
bm = C.load_base_model('cuda')
t0 = time.time()
bo = C.evaluate_model(bm, tok, ood_rows, teacher=False, task=cfg['ood_task'], skill=skill, max_new_tokens=cfg['ood_max_new_tokens'])
print('Base OOD acc=%.4f (%d/%d) noans=%.3f fmt=%.3f mean_tok=%.1f sec=%.1f' % (bo['acc'], bo['n_correct'], bo['n_total'], bo['no_answer_rate'], bo['format_rate'], bo['mean_gen_tokens'], bo['eval_seconds']), flush=True)
del bm; torch.cuda.empty_cache()

def ood_of(adapter):
    m = C.load_lora_model(adapter, seed=0, r=cfg['lora_r'], alpha=cfg['lora_alpha'])
    ev = C.evaluate_model(m, tok, ood_rows, teacher=False, task=cfg['ood_task'], skill=skill, max_new_tokens=cfg['ood_max_new_tokens'])
    del m; torch.cuda.empty_cache()
    return ev

out = {'merge_check': chk, 'merged_test_acc': mev['acc'], 'merged_test_examples': mev['examples'],
       'base_ood': bo, 'ood': {}, 'test': {}}
for g in ('SFT', 'KL'):
    apg = os.path.join(M.OUT, 'skill_kv_distill_pilot_ckpt_%s_s0.pt' % g)
    m = C.load_lora_model(apg, seed=0, r=cfg['lora_r'], alpha=cfg['lora_alpha'])
    te = C.evaluate_model(m, tok, test_rows, teacher=False, task=cfg['task'], skill=skill, max_new_tokens=cfg['max_new_tokens'])
    del m; torch.cuda.empty_cache()
    out['test'][g] = {'acc': te['acc'], 'examples': te['examples']}
    print(g, 'test acc', te['acc'], '| pred agree w merged:', sum(int(a['pred'] == b['pred'] and a['correct'] == b['correct']) for a, b in zip(mev['examples'], te['examples'])) / len(te['examples']), flush=True)
    oe = ood_of(apg)
    out['ood'][g] = oe
    print('%s OOD acc=%.4f (%d/%d) noans=%.3f fmt=%.3f mean_tok=%.1f sec=%.1f' % (g, oe['acc'], oe['n_correct'], oe['n_total'], oe['no_answer_rate'], oe['format_rate'], oe['mean_gen_tokens'], oe['eval_seconds']), flush=True)
# merged KL OOD
mm = C.load_merged_model(mp)
moe = C.evaluate_model(mm, tok, ood_rows, teacher=False, task=cfg['ood_task'], skill=skill, max_new_tokens=cfg['ood_max_new_tokens'])
del mm; torch.cuda.empty_cache()
out['ood']['KL_merged'] = moe
print('KL_merged OOD acc=%.4f (%d/%d) agree_w_lora=%.4f' % (moe['acc'], moe['n_correct'], moe['n_total'], sum(int(a['pred'] == b['pred'] and a['correct'] == b['correct']) for a, b in zip(moe['examples'], out['ood']['KL']['examples'])) / len(moe['examples'])), flush=True)
json.dump(out, open('_pilot_finish.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('SAVED _pilot_finish.json')

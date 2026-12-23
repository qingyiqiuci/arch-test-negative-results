import json, os, sys, time
sys.path.insert(0, r'E:\file\ai\survive\skill_kv_distill')
import skill_kv_common as C
import skill_kv_distill as M
import torch
import torch.nn.functional as F

cfg = M.load_frozen_config()
tok = M.get_tokenizer()
skill = M._skill_for_selected(cfg)
q = C.load_task(cfg['task'])['test'][0]['question']
prompt = C.build_base_prompt(tok, q, skill)
ids = torch.tensor([tok(prompt, add_special_tokens=False)['input_ids']], device='cuda')
ap = os.path.join(M.OUT, 'skill_kv_distill_pilot_ckpt_KL_s0.pt')
sd = torch.load(ap, map_location='cpu', weights_only=True)
print('adapter keys', len(sd), 'sample', list(sd.keys())[:2])

# stats of delta
for name in ['model.layers.0.self_attn.q_proj', 'model.layers.10.mlp.down_proj', 'model.layers.23.self_attn.o_proj']:
    A = sd[name + '.lora_A'].float(); B = sd[name + '.lora_B'].float()
    d = 2.0 * (B @ A)
    print(name, 'A norm %.4f B norm %.4f delta norm %.4f delta max %.4f' % (A.norm(), B.norm(), d.norm(), d.abs().max()))

# 1) lora logits (autocast bf16, as evaluate_model does)
m_lora = C.load_lora_model(ap, seed=0, r=cfg['lora_r'], alpha=cfg['lora_alpha'])
with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.bfloat16):
    z_lora = m_lora(input_ids=ids, use_cache=False).logits[0, -8:, :].float().cpu()
del m_lora; torch.cuda.empty_cache()

# 2) merged bf16 logits
mp = os.path.join(M.MERGED_DIR, 'PILOT_KL_s0.pt')
m_merged = C.load_merged_model(mp)
with torch.no_grad():
    z_merged = m_merged(input_ids=ids, use_cache=False).logits[0, -8:, :].float().cpu()
del m_merged; torch.cuda.empty_cache()

# 3) exact fp32 reference: base fp32 weights + fp32 delta (W + 2*B@A), no rounding
m_fp32 = C.AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, local_files_only=True, torch_dtype=torch.float32).to('cuda').eval()
with torch.no_grad():
    for layer in m_fp32.model.layers:
        for mod, names in ((layer.self_attn, C.ATTN_N), (layer.mlp, C.MLP_N)):
            for name in names:
                lin = getattr(mod, name)
                key = '%s.%s' % (('model.layers.%d.self_attn' % m_fp32.model.layers.index(layer)) if mod is layer.self_attn else ('model.layers.%d.mlp' % m_fp32.model.layers.index(layer)), name)
                A = sd[key + '.lora_A'].float().to('cuda'); B = sd[key + '.lora_B'].float().to('cuda')
                lin.weight.copy_(lin.weight + 2.0 * (B @ A))
    r = m_fp32(input_ids=ids, use_cache=False)
    z_fp32 = r.logits[0, -8:, :].float().cpu()
del m_fp32; torch.cuda.empty_cache()

# 4) fp32-weights merged model run with autocast (what a bf16-stored merged model 'should' approximate)
def cmp(a, b, tag):
    d = (a - b).abs()
    print('%-22s max_abs=%.6f mean_abs=%.6f top1_agree=%d/%d' % (tag, d.max(), d.mean(), int((a.argmax(-1) == b.argmax(-1)).sum()), a.shape[0]))
cmp(z_lora, z_fp32, 'lora_bf16 vs fp32')
cmp(z_merged, z_fp32, 'merged_bf16 vs fp32')
cmp(z_lora, z_merged, 'lora_bf16 vs merged_bf16')
print('logits magnitude: mean abs fp32 %.4f max %.2f' % (z_fp32.abs().mean(), z_fp32.abs().max()))
print('argmax fp32:', z_fp32.argmax(-1).tolist())
print('argmax lora:', z_lora.argmax(-1).tolist())
print('argmax merged:', z_merged.argmax(-1).tolist())
# 5) what if merged delta computed from bf16-rounded A,B and W_eff stored fp32? check rounding effect of delta
m_fp32b = C.AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, local_files_only=True, torch_dtype=torch.float32).to('cuda').eval()
with torch.no_grad():
    for li, layer in enumerate(m_fp32b.model.layers):
        for mod, names, pre in ((layer.self_attn, C.ATTN_N, 'self_attn'), (layer.mlp, C.MLP_N, 'mlp')):
            for name in names:
                lin = getattr(mod, name)
                key = 'model.layers.%d.%s.%s' % (li, pre, name)
                W = lin.weight
                A = sd[key + '.lora_A'].float().to('cuda'); B = sd[key + '.lora_B'].float().to('cuda')
                # emulate LoRA forward: A,B cast to bf16 then delta = bf16(B) @ bf16(A) fp32 acc
                Ab = A.to(torch.bfloat16).float(); Bb = B.to(torch.bfloat16).float()
                W_eff = W + 2.0 * (Bb @ Ab)
                lin.weight.copy_(W_eff.to(torch.bfloat16).float())
    z_sim = m_fp32b(input_ids=ids, use_cache=False).logits[0, -8:, :].float().cpu()
del m_fp32b; torch.cuda.empty_cache()
cmp(z_sim, z_merged, 'sim_bf16delta vs merged')
cmp(z_sim, z_lora, 'sim_bf16delta vs lora')

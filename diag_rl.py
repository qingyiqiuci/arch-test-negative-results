import sys, types, json
from pathlib import Path
import torch
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import lm_qwen_loop as L
import latent_feedback as LF
from qwen_latent_proj import build_train_rows
from qwen_rl import left_pad, reward_of
DEV = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("models/Qwen2.5-0.5B-Instruct", local_files_only=True)
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
rows_all, selected, meta = LF.select_rows(tok, "data/real/calc_mawps.json", "reports/QM8_MAWPS_full_s0.json", 30, 10, 40, 0)
m = L.load_model(types.SimpleNamespace(model_dir="models/Qwen2.5-0.5B-Instruct", lora_r=32, lora_alpha=64.0), DEV, lora=True, adapter_path="ckpt_QM8_MAWPS_full_s0/adapter.pt")
m.eval()
@torch.no_grad()
def custom(row, max_new=56):
    inp = torch.tensor([row["p_ids"]], dtype=torch.long, device=DEV)
    from transformers import DynamicCache
    cache = DynamicCache()
    out = m(input_ids=inp, use_cache=True, cache=cache, logits_to_keep=1)
    gen = []
    nxt = int(out.logits[0, -1].float().argmax().item())
    for t in range(max_new):
        gen.append(nxt)
        if nxt == L.EOS: break
        e = m.model.embed_tokens.weight[nxt].view(1,1,-1).to(torch.bfloat16)
        out = m(inputs_embeds=e, use_cache=True, cache=cache, logits_to_keep=1)
        nxt = int(out.logits[0, -1].float().argmax().item())
    return gen
@torch.no_grad()
def gen_nopad(row, max_new=56):
    ids = torch.tensor([row["p_ids"]], dtype=torch.long, device=DEV)
    out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False, pad_token_id=int(tok.pad_token_id), eos_token_id=L.EOS)
    return out[0, ids.shape[1]:].tolist()
@torch.no_grad()
def gen_leftpad(rows, max_new=56):
    ids, attn, mlen = left_pad([r["p_ids"] for r in rows], int(tok.pad_token_id))
    out = m.generate(input_ids=ids, attention_mask=attn, max_new_tokens=max_new, do_sample=False, pad_token_id=int(tok.pad_token_id), eos_token_id=L.EOS)
    return out[:, mlen:].tolist()
def trim(g):
    if L.EOS in g: g = g[:g.index(L.EOS)+1]
    return g
def txt(g):
    return tok.decode([t for t in g if t != L.EOS], skip_special_tokens=True)
# compare first 8 rows
a=b=c=0
for i, r in enumerate(selected):
    g1 = trim(custom(r)); g2 = trim(gen_nopad(r))
    if i < 4:
        print("ROW", i, "gold", r["gold"])
        print(" custom:", repr(txt(g1)), "len", len(g1), L.is_correct(txt(g1), r["gold"]))
        print(" nopad :", repr(txt(g2)), "len", len(g2), L.is_correct(txt(g2), r["gold"]))
    a += int(L.is_correct(txt(g1), r["gold"])); b += int(L.is_correct(txt(g2), r["gold"]))
print("custom", a, "/30; nopad", b, "/30")
# left-padded batch for all 30
gs = gen_leftpad(selected)
cc = sum(int(L.is_correct(txt(trim(g)), r["gold"])) for g, r in zip(gs, selected))
print("leftpad", cc, "/30")
for i in range(6):
    print("LP", i, repr(txt(trim(gs[i])))[:200], L.is_correct(txt(trim(gs[i])), selected[i]["gold"]))

"""Lead dev-only probe for boolean demos start/k/rule choices (no test)."""
import json,re,time,sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parent; MODEL=r"E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct"
EX=json.load(open(ROOT/"data"/"bbh"/"boolean_expressions.json",encoding="utf-8"))["examples"]; TRAIN=EX[:150]; DEV=EX[60:120]
SYS="Solve the problem carefully. End with exactly one line `Answer: True` or `Answer: False`."
RULE="Apply these rules exactly: evaluate parentheses first; NOT binds tighter than AND, and AND binds tighter than OR; 'not not X' equals X; 'and' is True only if both operands are True; 'or' is False only if both operands are False."
tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); tok.padding_side="left"
model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16).to("cuda").eval()
def extract(t):
    m=re.findall(r"\b(True|False)\b",t,re.I); return m[-1].capitalize() if m else None
def chat(demos,q,rule=False):
    msgs=[{"role":"system","content":SYS+("\n\n"+RULE if rule else "")}]
    for ex in demos: msgs += [{"role":"user","content":ex["input"]},{"role":"assistant","content":"Answer: "+ex["target"]}]
    msgs += [{"role":"user","content":q}]
    return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
def evaluate(demos,rule=False):
    prompts=[chat(demos,x["input"],rule) for x in DEV]; preds=[]
    for b0 in range(0,len(prompts),8):
        enc=tok(prompts[b0:b0+8],return_tensors="pt",padding=True,truncation=True,max_length=2048).to("cuda")
        with torch.no_grad(): gen=model.generate(**enc,max_new_tokens=32,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        for i in range(gen.shape[0]): preds.append(tok.decode(gen[i,enc["input_ids"].shape[1]:],skip_special_tokens=True))
    ok=sum(extract(p)==x["target"] for p,x in zip(preds,DEV)); return ok/len(DEV),ok
base_acc,base_ok=evaluate([],False); print("Base",round(base_acc,4),base_ok,"/",len(DEV),flush=True)
for rule in [False,True]:
    for start in [1,2,3,4,0]:
        for k in [26,28,29,30,31,32,34]:
            demos=TRAIN[start:start+k]; st=len(tok.encode(chat(demos,DEV[0]["input"],rule),add_special_tokens=False))-len(tok.encode(chat([],DEV[0]["input"],False),add_special_tokens=False))
            if st<512 or st>1500: continue
            acc,ok=evaluate(demos,rule); print(f"rule={int(rule)} start={start} k={k} tok={st} dev={acc:.4f} ({ok}/{len(DEV)})",flush=True)

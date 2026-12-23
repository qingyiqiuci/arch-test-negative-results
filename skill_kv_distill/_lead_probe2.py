"""Lead quick probe of KV prompt styles: multi_turn (chat few-shot) / plain few-shot."""
import json, re, time, sys, argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parent
MODEL=r"E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct"; DATA=Path(r"E:\file\ai\survive\data\real")
NUM_RE=re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")
def extract_answer(text):
    t=re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",r"\1/\2",text)
    if "\\boxed" in t:
        idx=t.rfind("\\boxed"); s=t[idx+6:].lstrip()
        if s.startswith("{"):
            depth=0; end=None
            for j,ch in enumerate(s):
                if ch=="{": depth+=1
                elif ch=="}":
                    depth-=1
                    if depth==0: end=j; break
            cand=s[1:end] if end is not None else s[1:]
        else: cand=s
        ms=NUM_RE.findall(cand) or NUM_RE.findall(text)
        if ms: return ms[-1].replace(" ","").rstrip(".")
    if "####" in t: t=t.split("####")[-1]
    ms=NUM_RE.findall(t)
    return ms[-1].replace(" ","").rstrip(".") if ms else None
def norm_num(s):
    s=str(s).strip().replace(",","").replace("_","").replace("$","").rstrip(".")
    m=re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)",s)
    if m:
        a,b=float(m.group(1)),float(m.group(2)); return a/b if b!=0 else None
    try: return float(s)
    except Exception: return None
def is_correct(pred_text,gold):
    p=extract_answer(pred_text)
    if p is None: return False
    a,b=norm_num(p),norm_num(gold)
    if a is not None and b is not None: return abs(a-b)<=1e-4*max(1.0,abs(b))
    return p==str(gold).strip()
def clean_eq(e):
    s=e.strip(); s=re.sub(r"(\d+)\.0\b",r"\1",s); s=s.replace("( ","(").replace(" )",")"); return s
def svamp_rows():
    d=json.load(open(DATA/"svamp.json",encoding="utf-8")); tr=d["train"]
    rows=[]
    for x in tr:
        q=x["Body"].strip()+" "+x["Question"].strip(); eq=clean_eq(x["Equation"]); ans=x["Answer"]
        sol=f"Identify the quantities and the operation. The equation is {eq}. Evaluating it gives {eq} = {ans}. The final answer is {ans}. #### {ans}"
        rows.append({"q":q,"sol":sol,"ans":ans})
    te=json.load(open(DATA/"svamp.json",encoding="utf-8"))["test"]
    return rows,[{"q":x["Body"].strip()+" "+x["Question"].strip(),"ans":x["Answer"]} for x in te]
def gsm_rows():
    def load(split):
        rows=[]
        for line in open(rf"E:\file\ai\survive\data\gsm8k\{split}.jsonl",encoding="utf-8"):
            x=json.loads(line); a=x["answer"]; ans=a.split("####")[-1].strip(); sol=a.split("####")[0].strip()
            rows.append({"q":x["question"].strip(),"sol":sol+f" #### {ans}","ans":ans})
        return rows
    return load("train"),load("test")
SYS="Solve the math problem step by step, and put the final numeric answer after ####."
def build_prompts(tok,style,skill_examples,target_qs):
    out=[]
    if style=="multi_turn":
        for q in target_qs:
            msgs=[{"role":"system","content":SYS}]
            for ex in skill_examples:
                msgs += [{"role":"user","content":ex["q"]},{"role":"assistant","content":ex["sol"]}]
            msgs += [{"role":"user","content":q}]
            out.append(tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True))
    elif style=="plain":
        # instruction + worked examples + target, plain completion
        head="Solve each math word problem carefully. Show your reasoning and put the final numeric answer after ####.\n\n"
        exs="\n\n".join(f"Question: {ex['q']}\nAnswer: {ex['sol']}" for ex in skill_examples)
        for q in target_qs:
            out.append(head + (exs+"\n\n" if exs else "") + f"Question: {q}\nAnswer:")
    elif style=="plain_short":
        # SVAMP simple format: Question / Answer with short sol
        head=""
        exs="\n\n".join(f"Question: {ex['q']}\nAnswer: {ex['sol']}" for ex in skill_examples)
        for q in target_qs:
            out.append((exs+"\n\n" if exs else "") + f"Question: {q}\nAnswer:")
    else: raise ValueError(style)
    return out
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default="svamp"); ap.add_argument("--style",default="multi_turn"); ap.add_argument("--k",type=int,default=5); ap.add_argument("--n",type=int,default=80); ap.add_argument("--bs",type=int,default=8); ap.add_argument("--max_new",type=int,default=192); args=ap.parse_args()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16).to("cuda").eval()
    tr,te=(svamp_rows() if args.data=="svamp" else gsm_rows()); te=te[:args.n]
    # choose first k examples; for svamp sorted by len to keep KV moderate? use first k (as in candidate)
    exs=tr[:args.k]
    base_p=build_prompts(tok,args.style,[], [x["q"] for x in te])
    teach_p=build_prompts(tok,args.style,exs,[x["q"] for x in te])
    # skill token delta: average teacher len - base len through tokenizer
    bt=sum(len(tok.encode(p,add_special_tokens=False)) for p in base_p)/len(base_p)
    tt=sum(len(tok.encode(p,add_special_tokens=False)) for p in teach_p)/len(teach_p)
    out={"_meta":{"style":args.style,"k":args.k,"n":args.n,"base_prompt_tokens":round(bt,1),"teacher_prompt_tokens":round(tt,1),"skill_delta_tokens":round(tt-bt,1),"max_new":args.max_new}}
    for name,prompts in [("Base",base_p),("Teacher_KV",teach_p)]:
        preds=[]; t0=time.time()
        for b0 in range(0,len(prompts),args.bs):
            chunk=prompts[b0:b0+args.bs]
            enc=tok(chunk,return_tensors="pt",padding=True,truncation=True,max_length=1536).to("cuda")
            with torch.no_grad(): gen=model.generate(**enc,max_new_tokens=args.max_new,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for i in range(gen.shape[0]): preds.append(tok.decode(gen[i,enc["input_ids"].shape[1]:],skip_special_tokens=True))
        ok=sum(is_correct(p,x["ans"]) for p,x in zip(preds,te)); noans=sum(extract_answer(p) is None for p in preds)
        out[name]={"correct":ok,"n":len(te),"acc":ok/len(te),"seconds":round(time.time()-t0,1),"no_answer":noans,"sample":preds[:2],"preds":preds}
        print(args.data,args.style,'k',args.k,'|',name,ok,'/',len(te),'=',round(ok/len(te),4),'sec',round(time.time()-t0,1),'noans',noans,'prompt_tok',round(tt if name=='Teacher_KV' else bt,1),flush=True)
    (ROOT/f"_lead_probe2_{args.data}_{args.style}_k{args.k}.json").write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding="utf-8")
if __name__=="__main__": main()

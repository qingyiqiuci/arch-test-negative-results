"""Lead probe: Roman numeral conversion (structured symbol-rule task) Base vs Teacher_KV."""
import json, re, random, time, argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parent; MODEL=r"E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct"
V=[(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),(50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
def to_roman(n):
    out=""
    for v,s in V:
        while n>=v: out+=s; n-=v
    return out
def from_roman(s):
    mp={c:v for v,c in [("I",1),("V",5),("X",10),("L",50),("C",100),("D",500),("M",1000)]}
    total=0
    for i,c in enumerate(s):
        v=mp[c]; nxt=mp[s[i+1]] if i+1<len(s) else 0
        total += -v if v<nxt else v
    return total
def gen_items(seed, n_int, n_rom):
    rng=random.Random(seed); items=[]
    used=set()
    while len(items)<n_int:
        n=rng.randint(1,3999)
        if n in used: continue
        used.add(n); items.append({"q":f"Convert the number {n} to Roman numerals.","ans":to_roman(n),"kind":"int2rom"})
    used=set()
    while len(items)<n_int+n_rom:
        n=rng.randint(1,3999)
        if n in used: continue
        used.add(n); items.append({"q":f"Convert the Roman numeral {to_roman(n)} to an integer.","ans":str(n),"kind":"rom2int"})
    rng.shuffle(items); return items
RULE="""SKILL: Roman numeral conversion (1 to 3999).
Symbols and values: I=1, V=5, X=10, L=50, C=100, D=500, M=1000.
Rules for writing an integer as Roman numerals:
1. Write the thousands, then hundreds, then tens, then ones, using these subtractive forms:
   1000=M, 900=CM, 500=D, 400=CD, 100=C, 90=XC, 50=L, 40=XL, 10=X, 9=IX, 5=V, 4=IV, 1=I.
2. Repeat a symbol as needed for 2,3,6,7,8 etc. (e.g., 300=CCC, 30=XXX, 3=III). Never use a symbol four times in a row (use the subtractive form).
3. A smaller symbol before a larger symbol means subtraction (IV=4, IX=9, XL=40, XC=90, CD=400, CM=900).
Rules for reading Roman numerals:
- Read left to right. If a symbol is smaller than the next symbol, subtract it; otherwise add it. Example: MCMXCIV = 1000 + (1000-100) + (100-10) + (5-1) = 1994.
Worked examples:"""
def build_skill(examples):
    lines=[RULE]
    for i,e in enumerate(examples,1):
        lines.append(f"Example {i}: {e['q']} The answer is {e['ans']}.\nAnswer: {e['ans']}")
    return "\n\n".join(lines)
def extract_ans(task,text):
    # last line Answer: ... else last token
    m=re.findall(r"Answer\s*[:：]\s*([^\n]+)",text)
    cand=m[-1].strip() if m else text.strip().splitlines()[-1].strip()
    if task=="roman":
        # roman or integer depending on question; generic: last roman token or last int
        mr=re.findall(r"\b([IVXLCDM]+)\b",cand); mi=re.findall(r"-?\d+",cand)
        return (mr[-1] if mr else None, mi[-1] if mi else None)
    return cand
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=80); ap.add_argument("--k",type=int,default=8); ap.add_argument("--bs",type=int,default=8); ap.add_argument("--max_new",type=int,default=64); ap.add_argument("--target_tokens",type=int,default=950); args=ap.parse_args()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16).to("cuda").eval()
    test=gen_items(20261223,args.n//2,args.n-args.n//2)
    train=gen_items(101,40,40)
    # choose k for target skill tokens
    k=args.k; skill=build_skill(train[:k]); stok=len(tok.encode(skill,add_special_tokens=False))
    print("k",k,"skill_tok",stok,"n",len(test),flush=True)
    SYS="Answer the question. Think briefly if needed. Put the final answer on a line of the form: Answer: <value>."
    def chat(system,user): return tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":user}],tokenize=False,add_generation_prompt=True)
    out={"_meta":{"k":k,"skill_tokens":stok,"n":len(test),"test":test,"skill":skill,"train":train[:k]}}
    for name,system in [("Base",SYS),("Teacher_KV",SYS+"\n\n"+skill)]:
        prompts=[chat(system,x["q"]) for x in test]; preds=[]; t0=time.time()
        for b0 in range(0,len(prompts),args.bs):
            chunk=prompts[b0:b0+args.bs]; enc=tok(chunk,return_tensors="pt",padding=True,truncation=True,max_length=2048).to("cuda")
            with torch.no_grad(): gen=model.generate(**enc,max_new_tokens=args.max_new,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for i in range(gen.shape[0]): preds.append(tok.decode(gen[i,enc["input_ids"].shape[1]:],skip_special_tokens=True))
        ok=0; bad=[]; noans=0
        for x,p in zip(test,preds):
            cand=extract_ans("roman",p)
            if x["kind"]=="int2rom":
                # expect roman in answer; take last roman token from answer line or whole
                mr=re.findall(r"\b([IVXLCDM]+)\b",p.split("Answer:")[-1] if "Answer:" in p else p)
                pred=mr[-1] if mr else None
                good=(pred==x["ans"])
            else:
                mi=re.findall(r"-?\d+",p.split("Answer:")[-1] if "Answer:" in p else p)
                pred=mi[-1] if mi else None
                good=(pred==x["ans"])
            ok+=good; noans+= (pred is None)
            if len(bad)<4 and not good: bad.append((x["q"],x["ans"],p[-160:].replace("\n"," | ")))
        out[name]={"correct":ok,"n":len(test),"acc":ok/len(test),"seconds":round(time.time()-t0,1),"noans":noans,"bad":bad,"preds":preds}
        print(name,ok,"/",len(test),"=",round(ok/len(test),4),"sec",round(time.time()-t0,1),"noans",noans,flush=True)
    (ROOT/f"_lead_roman_k{k}.json").write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding="utf-8")
if __name__=="__main__": main()

"""Lead BBH screening probe: Base vs Teacher_KV on dev subset (train split), no test peeking.
Splits: train = examples[:150], test = examples[150:250]; dev = examples[60:100] for screening.
Skill = rule + worked examples from train[:k] (only train). Test untouched.
"""
import json, re, time, argparse, os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parent; BBH=ROOT/"data"/"bbh"; MODEL=r"E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct"
TASKS=["boolean_expressions","multistep_arithmetic_two","tracking_shuffled_objects_three_objects","date_understanding","logical_deduction_three_objects","web_of_lies","object_counting","ruin_names"]
RULES={
"boolean_expressions":("Evaluate the boolean expression exactly, respecting parentheses and precedence: NOT first, then AND, then OR. True/False are case-sensitive values; 'not' flips the value; 'and' is true only if both sides are true; 'or' is true if at least one side is true. Work inside the innermost parentheses first.", "Answer: True or False"),
"multistep_arithmetic_two":("Evaluate the integer arithmetic expression exactly. Work inside parentheses first, then multiplication and division left to right, then addition and subtraction left to right. Be very careful with negative numbers and with subtracting a negative number.", "Answer: <integer>"),
"tracking_shuffled_objects_three_objects":("Track the three objects with a table. Start from the initial owner of each object. Process each exchange in order: swap the objects between the two named people. Ignore all other descriptive details. At the end, read the table to answer who has which object.", "Answer: (A), (B), or (C)"),
"date_understanding":("Compute the date carefully. Recall month lengths and leap years. When a date format or a relative expression is ambiguous, follow the stated convention. Move forward or backward by the requested number of days/weeks/months, then select the matching option.", "Answer: (A)-(F)"),
"logical_deduction_three_objects":("List the three positions (1, 2, 3) and the three objects, then apply each clue as a constraint. Eliminate impossible placements and find the unique ordering consistent with all clues.", "Answer: (A)-(C)"),
"web_of_lies":("Track truth values through the chain. Each person either always tells the truth or always lies. A statement 'X says Y tells the truth' is true iff Y is truthful; 'X says Y lies' is true iff Y is a liar. The statement's truth value must match whether X is truthful or a liar. Work backward/forward consistently.", "Answer: Yes or No"),
"object_counting":("Count only the requested category of objects. Read every item and its quantity (a/an = 1, two = 2, three = 3, four = 4, ...). Ignore items that are not in the requested category. Sum the quantities and answer with the total number.", "Answer: <integer>"),
"ruin_names":("Choose the option that is a humorous edit of the given artist or movie name: it should be a minimal, pun-like alteration (often changing one letter or a small part) that sounds like a funny phrase. Compare all options and select the best one.", "Answer: (A)-(D)"),
}
def skill_for(task, demo_rows):
    rule, fmt=RULES[task]
    out=[f"SKILL: {task.replace('_',' ')}", rule, f"Output format: {fmt}."]
    for i,x in enumerate(demo_rows,1):
        out.append(f"Example {i}:\nProblem: {x['input']}\nSolution: Follow the procedure above. The answer is {x['target']}.\nAnswer: {x['target']}")
    return "\n\n".join(out)
def extract(task, text):
    t=text.strip()
    if task=="boolean_expressions":
        ms=re.findall(r"\b(True|False)\b",t,re.I)
        return ms[-1].capitalize() if ms else None
    if task=="web_of_lies":
        ms=re.findall(r"\b(Yes|No)\b",t,re.I)
        if ms: return ms[-1].capitalize()
        return None
    if task=="multistep_arithmetic_two" or task=="object_counting":
        ms=re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?",t)
        return ms[-1].replace(",","") if ms else None
    if task in ("tracking_shuffled_objects_three_objects","date_understanding","logical_deduction_three_objects","ruin_names"):
        ms=re.findall(r"\(([A-F])\)",t)
        if ms: return f"({ms[-1]})"
        m=re.findall(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-F])\)?\b",t,re.I)
        if m: return f"({m[-1]})"
        m=re.findall(r"\b([A-F])\b",t)
        if m: return f"({m[-1]})"
        return None
    return None
def norm(task, s):
    if s is None: return None
    if task in ("boolean_expressions","web_of_lies"): return s.capitalize()
    if task in ("multistep_arithmetic_two","object_counting"):
        try: return str(int(float(s)))
        except Exception: return s
    if task in ("tracking_shuffled_objects_three_objects","date_understanding","logical_deduction_three_objects","ruin_names"): return s.upper()
    return s
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--tasks",default=",".join(TASKS)); ap.add_argument("--n_dev",type=int,default=40); ap.add_argument("--bs",type=int,default=8); ap.add_argument("--max_new",type=int,default=96); ap.add_argument("--kcap",type=int,default=16); ap.add_argument("--target_tokens",type=int,default=850); ap.add_argument("--style",default="system"); ap.add_argument("--eval_split",default="dev"); args=ap.parse_args()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.bfloat16).to("cuda").eval()
    res={}
    for task in args.tasks.split(","):
        d=json.load(open(BBH/f"{task}.json",encoding="utf-8"))["examples"]
        train=d[:150]; test=d[150:250]; dev=(test[:args.n_dev] if args.eval_split=="test" else d[60:60+args.n_dev])
        # choose k so skill text tokens near target (min 512 target 850), <=1500
        best=None
        for k in range(3,min(args.kcap,40)+1):
            st=skill_for(task,train[:k]); n=len(tok.encode(st,add_special_tokens=False))
            if n<=1500 and (best is None or abs(n-args.target_tokens)<abs(best[1]-args.target_tokens)): best=(k,n)
            if n>1500: break
        rule,fmt=RULES[task]
        FMT_SYS={"boolean_expressions":"End with exactly one line `Answer: True` or `Answer: False`.","web_of_lies":"End with exactly one line `Answer: Yes` or `Answer: No`.","multistep_arithmetic_two":"End with exactly one line `Answer: <integer>`.","object_counting":"End with exactly one line `Answer: <integer>`."}.get(task,"End with exactly one line `Answer: (X)` where X is the single correct option letter, e.g. `Answer: (B)`.")
        SYS="Solve the problem carefully. " + FMT_SYS
        def chat(system,user): return tok.apply_chat_template([{"role":"system","content":system},{"role":"user","content":user}],tokenize=False,add_generation_prompt=True)
        def chat_multi(demo_rows,q):
            msgs=[{"role":"system","content":SYS}]
            for ex in demo_rows:
                msgs += [{"role":"user","content":ex["input"]},{"role":"assistant","content":f"Answer: {ex['target']}"}]
            msgs += [{"role":"user","content":q}]
            return tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        if args.style=="multi_turn":
            base_prompt=chat_multi([],dev[0]["input"]); k=None
            for kk in range(2,72):
                d=len(tok.encode(chat_multi(train[:kk],dev[0]["input"]),add_special_tokens=False))-len(tok.encode(base_prompt,add_special_tokens=False))
                if d>1500: break
                if d>=512 and (k is None or abs(d-args.target_tokens)<abs(stok-args.target_tokens)): k,stok=kk,d
            if k is None: k,stok=best
            get_base=lambda q: chat_multi([],q); get_teach=lambda q: chat_multi(train[:k],q)
            out={"_meta":{"task":task,"k":k,"skill_text_tokens":stok,"dev_n":len(dev),"split":"train[:150]/test[150:250]; dev=train[60:100]","rule":rule,"fmt":fmt,"style":"multi_turn"}}
        else:
            k,stok=best; skill=skill_for(task,train[:k])
            out={"_meta":{"task":task,"k":k,"skill_text_tokens":stok,"dev_n":len(dev),"split":"train[:150]/test[150:250]; dev=train[60:100]","rule":rule,"fmt":fmt,"style":"system"}}
            get_base=lambda q: chat(SYS,q); get_teach=lambda q: chat(SYS+"\n\n"+skill,q)
        for name,getp in [("Base",get_base),("Teacher_KV",get_teach)]:
            prompts=[getp(x["input"]) for x in dev]; preds=[]; t0=time.time()
            for b0 in range(0,len(prompts),args.bs):
                chunk=prompts[b0:b0+args.bs]; enc=tok(chunk,return_tensors="pt",padding=True,truncation=True,max_length=2048).to("cuda")
                with torch.no_grad(): gen=model.generate(**enc,max_new_tokens=args.max_new,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
                for i in range(gen.shape[0]): preds.append(tok.decode(gen[i,enc["input_ids"].shape[1]:],skip_special_tokens=True))
            ok=0; noans=0
            for x,p in zip(dev,preds):
                ex=extract(task,p); g=norm(task,x["target"]); e=norm(task,ex)
                ok+= (e is not None and e==g); noans+= (ex is None)
            out[name]={"correct":ok,"n":len(dev),"acc":ok/len(dev),"seconds":round(time.time()-t0,1),"no_answer":noans,"prompt_tokens":round(sum(len(tok.encode(p,add_special_tokens=False)) for p in prompts)/len(prompts)),"samples":[p[:220].replace("\n"," | ") for p in preds[:2]]}
            print(f"{task:48s} {name:10s} {ok}/{len(dev)} = {ok/len(dev):.3f} sec={out[name]['seconds']:.0f} noans={noans} skilltok={stok} k={k} prompttok={out[name]['prompt_tokens']}",flush=True)
        res[task]=out
    (ROOT/f"_lead_bbh_{args.eval_split}.json").write_text(json.dumps(res,ensure_ascii=False,indent=1),encoding="utf-8")
if __name__=="__main__": main()

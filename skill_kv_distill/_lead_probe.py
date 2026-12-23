"""Lead quick Phase-0 probe: Base vs Teacher_KV separation on SVAMP (first N test). CPU tokenizer; GPU generation.
Not part of final runs; independent check / task selection aid.
"""
import json, re, time, sys, argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = r"E:\file\ai\survive\models\Qwen2.5-0.5B-Instruct"
DATA = Path(r"E:\file\ai\survive\data\real")

NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?")

def extract_answer(text):
    t = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", text)
    if "\\boxed" in t:
        idx = t.rfind("\\boxed"); s = t[idx + 6:].lstrip()
        if s.startswith("{"):
            depth = 0; end = None
            for j, ch in enumerate(s):
                if ch == "{": depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0: end = j; break
            cand = s[1:end] if end is not None else s[1:]
        else:
            cand = s
        ms = NUM_RE.findall(cand) or NUM_RE.findall(text)
        if ms: return ms[-1].replace(" ", "").rstrip(".")
    if "####" in t:
        t = t.split("####")[-1]
    ms = NUM_RE.findall(t)
    if not ms: return None
    return ms[-1].replace(" ", "").rstrip(".")

def norm_num(s):
    s = str(s).strip().replace(",", "").replace("_", "").replace("$", "").rstrip(".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", s)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        return a / b if b != 0 else None
    try: return float(s)
    except Exception: return None

def is_correct(pred_text, gold):
    p = extract_answer(pred_text)
    if p is None: return False
    a, b = norm_num(p), norm_num(gold)
    if a is not None and b is not None: return abs(a - b) <= 1e-4 * max(1.0, abs(b))
    return p == str(gold).strip()

def clean_eq(e):
    s = e.strip(); s = re.sub(r"(\d+)\.0\b", r"\1", s); s = s.replace("( ", "(").replace(" )", ")"); return s

def worked(x, i):
    q = x["Body"].strip() + " " + x["Question"].strip(); eq = clean_eq(x["Equation"]); ans = x["Answer"]
    return f"Example {i}:\nQuestion: {q}\nSolution: Identify the quantities and the operation. The equation is {eq}. Evaluating it gives {eq} = {ans}. The final answer is {ans}.\nAnswer: {ans}"

SKILL_INTRO = """SKILL: Solving arithmetic word problems (SVAMP-style).
Follow this procedure on every problem:
1. Read the problem carefully and identify the quantities, what each number refers to, and what is being asked.
2. Decide the single arithmetic operation (or short sequence of operations) that relates the quantities. Ignore numbers that are not needed.
3. Write the equation explicitly, evaluate it, and check that the result answers the question asked (units, "how many more/left/each").
4. Give a short explanation, then put the final numeric answer after ####.
Worked examples:"""
SYS = "Solve the math problem step by step, and put the final numeric answer after ####."

def build_skill(train, k):
    return SKILL_INTRO + "\n\n" + "\n\n".join(worked(train[i], i + 1) for i in range(k))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--k", type=int, default=7); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--max_new", type=int, default=192); ap.add_argument("--data", default="svamp")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    if args.data == "svamp":
        d = json.load(open(DATA / "svamp.json", encoding="utf-8")); tr, te = d["train"], d["test"][:args.n]
        qs = [x["Body"].strip() + " " + x["Question"].strip() for x in te]; gold = [x["Answer"] for x in te]
        skill = build_skill(tr, args.k)
    elif args.data == "multiarith":
        d = json.load(open(DATA / "multiarith.json", encoding="utf-8")); tr, te = d["train"], d["test"][:args.n]
        qs = [x["question"].strip() for x in te]; gold = [x["final_ans"] for x in te]
        # use first k train as demonstrations with simple solution
        def worked2(x, i):
            return f"Example {i}:\nQuestion: {x['question'].strip()}\nSolution: Read the quantities carefully and perform the needed arithmetic. The final answer is {x['final_ans']}.\nAnswer: {x['final_ans']}"
        skill = SKILL_INTRO + "\n\n" + "\n\n".join(worked2(tr[i], i + 1) for i in range(args.k))
    elif args.data == "gsm8k":
        def load_gsm(split):
            rows=[]
            for line in open(rf"E:\file\ai\survive\data\gsm8k\{split}.jsonl", encoding="utf-8"):
                x=json.loads(line); a=x["answer"]; ans=a.split("####")[-1].strip(); sol=a.split("####")[0].strip()
                rows.append({"question":x["question"].strip(),"solution":sol,"answer":ans})
            return rows
        tr_all=load_gsm("train"); te_all=load_gsm("test")
        te=te_all[:args.n]; qs=[x["question"] for x in te]; gold=[x["answer"] for x in te]
        def worked3(x,i):
            return f"Example {i}:\nQuestion: {x['question']}\nSolution: {x['solution']}\n#### {x['answer']}"
        skill = "SKILL: Solving grade-school math word problems step by step.\nFollow this procedure on every problem:\n1. Read carefully and list the given quantities.\n2. Break the problem into small steps; show each calculation.\n3. Check the reasoning and compute the final number.\n4. Put the final numeric answer after ####.\nWorked examples:\n\n" + "\n\n".join(worked3(tr_all[i], i+1) for i in range(args.k))
    elif args.data == "multiarith":
        d = json.load(open(DATA / "multiarith.json", encoding="utf-8")); tr, te = d["train"], d["test"][:args.n]
        qs = [x["question"].strip() for x in te]; gold = [x["final_ans"] for x in te]
        def worked2(x, i):
            return f"Example {i}:\nQuestion: {x['question'].strip()}\nSolution: Read the quantities carefully and perform the needed arithmetic. The final answer is {x['final_ans']}.\nAnswer: {x['final_ans']}"
        skill = SKILL_INTRO + "\n\n" + "\n\n".join(worked2(tr[i], i + 1) for i in range(args.k))
    else:
        raise SystemExit("data?")
    def chat(system, user):
        return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    out = {}
    for name, system in [("Base", SYS), ("Teacher_KV", SYS + "\n\n" + skill)]:
        prompts = [chat(system, q) for q in qs]
        t0 = time.time(); preds = []
        for b0 in range(0, len(prompts), args.bs):
            chunk = prompts[b0:b0 + args.bs]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            for i in range(gen.shape[0]):
                preds.append(tok.decode(gen[i, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        ok = sum(is_correct(p, g) for p, g in zip(preds, gold))
        out[name] = {"correct": ok, "n": len(gold), "acc": ok / len(gold), "seconds": round(time.time() - t0, 1),
                     "skill_tokens": len(tok.encode(skill, add_special_tokens=False)),
                     "no_answer": sum(extract_answer(p) is None for p in preds),
                     "sample_pred": preds[:2]}
        print(name, out[name]["correct"], "/", out[name]["n"], "=", round(out[name]["acc"], 4), "sec", out[name]["seconds"], "skill_tok", out[name]["skill_tokens"], "noans", out[name]["no_answer"], flush=True)
    out["_meta"] = {"data": args.data, "n": args.n, "k": args.k, "skill_text": skill, "gold": gold, "preds": {k: out[k].pop("sample_pred") for k in ["Base", "Teacher_KV"]}}
    (ROOT / f"_lead_probe_{args.data}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()

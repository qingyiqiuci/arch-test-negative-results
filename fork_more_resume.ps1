# fork_more_resume.ps1 — single-GPU-process-at-a-time resume for the remaining #4 F2b/F3/rank128/shared/gateft10/eval runs.
# Owner: fork-runner. Only launched after lead releases the GPU; all steps are sequential (never >1 python GPU process from this script).
$ErrorActionPreference = 'Continue'
Set-Location 'E:\file\ai\survive\arch_test'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'D:\python1123\python.exe'
function Stamp($msg) { Write-Output ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $msg) }

# 1) anchored LoRA r10 s1/s2 (skips existing r5 s0-2, r10 s0)
Stamp 'F2b anchored-lora resume'
& $py fork_more_f2.py --mode train --loss_mode anchored --ckpt_prefix fork_more_f2b_ckpt --train_out fork_more_f2b_train.json --out fork_more_f2b_train.json --variants lora --ratios 5,10 --seeds 0,1,2 *>> fork_more_f2b_train_lora.log
Stamp "F2b anchored-lora exit=$LASTEXITCODE"

# 2) F3 worker A: lora_r32 R8 s2 + lora_ln 6 (skips saved)
Stamp 'F3 worker A'
& $py fork_more_f3.py --mode train --seeds 0,1,2 --only lora_r32,lora_ln --out fork_more_f3.json *>> fork_more_f3_train.log
Stamp "F3 worker A exit=$LASTEXITCODE"

# 3) F3 worker B: adapter_lora R8 3 + lora_R4/R5/R7 9 (skips adapter R6 3)
Stamp 'F3 worker B'
& $py fork_more_f3.py --mode train --seeds 0,1,2 --only adapter_lora,lora_R4,lora_R5,lora_R7 --out fork_more_f3_partB.json *>> fork_more_f3_train_partB.log
Stamp "F3 worker B exit=$LASTEXITCODE"

# 4) legacy-recipe seed completion: adapter rank128 seed2; shared seeds1,2
Stamp 'rank128 seed2'
& $py fork_exits.py --variants adapter --depths 6,8 --seeds 2 --steps 1000 --n_train 20000 --n_test 3000 --n_val 2000 --adapter_r 128 --tag fork_more_rank128 --out fork_more_rank128_runs.json *> fork_more_rank128.log
Stamp "rank128 exit=$LASTEXITCODE"
Stamp 'shared seeds1,2'
& $py fork_exits.py --variants shared --depths 6,8 --seeds 1,2 --steps 1000 --n_train 20000 --n_test 3000 --n_val 2000 --tag fork_more_shared --out fork_more_shared_runs.json *> fork_more_shared.log
Stamp "shared exit=$LASTEXITCODE"

# 5) end-to-end gate at 10:1 (existing fork_gate_ft.py, new output file)
Stamp 'gateft10'
& $py fork_gate_ft.py --c_wrong 10 --c_abstain 1 --out fork_more_gateft10.json *> fork_more_gateft10.log
Stamp "gateft10 exit=$LASTEXITCODE"

# 6) final GPU eval: primary F2 + anchored (merge anchored train recs first)
$env:PYTHONIOENCODING = 'utf-8'
& $py -c "import json; a=json.load(open('fork_more_f2b_train.json',encoding='utf-8')); b=json.load(open('fork_more_f2b_train_full.json',encoding='utf-8')); m={(r['variant'],r['ratio'],r['seed']):r for r in a+b}; json.dump(list(m.values()), open('fork_more_f2b_train_merged.json','w',encoding='utf-8'), ensure_ascii=False, indent=1); print('merged', len(m))" *> fork_more_f2b_merge.log
Stamp 'F2 primary GPU eval'
& $py fork_more_f2.py --mode eval --variants lora,full --ratios 5,10 --seeds 0,1,2 --ckpt_prefix fork_more_f2_ckpt --train_out fork_more_f2_train.json --e2e_5 fork_gate_ft.json --e2e_10 fork_more_gateft10.json --out fork_more_f2.json *> fork_more_f2_eval.log
Stamp "F2 primary eval exit=$LASTEXITCODE"
Stamp 'F2 anchored GPU eval'
& $py fork_more_f2.py --mode eval --loss_mode anchored --variants lora,full --ratios 5,10 --seeds 0,1,2 --ckpt_prefix fork_more_f2b_ckpt --train_out fork_more_f2b_train_merged.json --e2e_5 fork_gate_ft.json --e2e_10 fork_more_gateft10.json --out fork_more_f2_anchored.json *> fork_more_f2b_eval.log
Stamp "F2 anchored eval exit=$LASTEXITCODE"

# 7) rebuild tables
& $py fork_more_report.py *> fork_more_report.out
Stamp 'report regenerated'
Stamp 'ALL DONE'

# GAP 7-07 weak-runner: exploratory RL on the TRUE weak base WEAK25_s0 (56.15% internal greedy520).
# Stages: (0) external greedy520 eval of WEAK25_s0 base; (1) mine 60 longest train rows G4 min_mixed=0;
#         (2) GRPO+PPO clip, kl_beta=0, mb12, 20 steps, seed0; (3) external greedy520 eval of RL adapter.
param(
  [int]$MaxUsed = 10500,
  [int]$MaxWaitTries = 60,
  [int]$MineN = 60,
  [int]$Steps = 20
)
$ErrorActionPreference = 'Continue'
Set-Location 'E:\file\ai\survive'
function Wait-Gpu {
  for($i=0; $i -lt $MaxWaitTries; $i++){
    $u = [int]((nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim())
    if($u -le $MaxUsed){ return $u }
    Write-Output "WAIT gpu used=$u > $MaxUsed $(Get-Date -Format HH:mm:ss)"
    Start-Sleep -Seconds 15
  }
  return -1
}
# 0) base external greedy520
if(-not (Test-Path 'arch_test/weak_sft_eval_25_s0.json')){
  $u = Wait-Gpu; if($u -lt 0){ Write-Output 'ABORT: GPU busy at base eval'; exit 3 }
  Write-Output "=== BASE EVAL WEAK25_s0 used=$u $(Get-Date -Format HH:mm:ss) ==="
  python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520 --tag weak25_s0 --adapter_path ckpt_WEAK25_s0/adapter.pt --device cuda --greedy_batch 8 --report reports/weak_sft_WEAK25_s0.json --out arch_test/weak_sft_eval_25_s0.json 2>&1 | Tee-Object -FilePath 'arch_test\weak_sft_eval_25_s0.log' | Select-Object -Last 5
  Write-Output "BASE EVAL exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
}
# 1) mine
if(-not (Test-Path 'arch_test/weak_rl25_mine.json')){
  $u = Wait-Gpu; if($u -lt 0){ Write-Output 'ABORT: GPU busy at mine'; exit 3 }
  Write-Output "=== MINE WEAK25_s0 used=$u $(Get-Date -Format HH:mm:ss) ==="
  python arch_test/qwen_rl_c.py --mine_only --mine_seed 0 --mine_n $MineN --mine_group 4 --min_mixed 0 --adapter_path ckpt_WEAK25_s0/adapter.pt --device cuda --mine_json arch_test/weak_rl25_mine.json 2>&1 | Tee-Object -FilePath 'arch_test\weak_rl25_mine.log' | Select-Object -Last 4
  Write-Output "MINE exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
}
if(-not (Test-Path 'arch_test/weak_rl25_mine.json')){ Write-Output 'SKIP: no mine json'; exit 3 }
# 2) train
if(-not (Test-Path 'arch_test/weak_rl25_s0.pt')){
  $u = Wait-Gpu; if($u -lt 0){ Write-Output 'ABORT: GPU busy at train'; exit 3 }
  Write-Output "=== TRAIN WEAK25_s0 used=$u $(Get-Date -Format HH:mm:ss) ==="
  python arch_test/qwen_rl_c.py --seed 0 --mine_from_json arch_test/weak_rl25_mine.json --adapter_path ckpt_WEAK25_s0/adapter.pt --steps $Steps --bs_prompts 4 --group 6 --temp 1.0 --top_p 0.95 --max_new 56 --lr 1e-5 --wd 0 --grad_clip 1.0 --kl_beta 0 --clip_eps 0.2 --ppo_epochs 2 --ppo_minibatch 12 --length_norm --adv_mode group --save_steps $Steps --device cuda --out_json arch_test/weak_rl25_s0.json --out_pt arch_test/weak_rl25_s0.pt 2>&1 | Tee-Object -FilePath 'arch_test\weak_rl25_s0.log' | Select-Object -Last 6
  Write-Output "TRAIN exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
}
if(-not (Test-Path 'arch_test/weak_rl25_s0.pt')){ Write-Output 'SKIP: no adapter'; exit 3 }
# 3) eval RL
if(-not (Test-Path 'arch_test/weak_rl25_eval_s0.json')){
  $u = Wait-Gpu; if($u -lt 0){ Write-Output 'ABORT: GPU busy at eval'; exit 3 }
  Write-Output "=== EVAL WEAK25 RL used=$u $(Get-Date -Format HH:mm:ss) ==="
  python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520 --tag weak_rl25_s0 --adapter_path arch_test/weak_rl25_s0.pt --device cuda --greedy_batch 8 --report reports/weak_sft_WEAK25_s0.json --out arch_test/weak_rl25_eval_s0.json 2>&1 | Tee-Object -FilePath 'arch_test\weak_rl25_eval_s0.log' | Select-Object -Last 5
  Write-Output "EVAL exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
}
Write-Output "WEAK25 RL BATCH DONE $(Get-Date -Format HH:mm:ss)"

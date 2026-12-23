# GAP 7-07 weak-runner: RL on WEAK100 bases (matched seed design).
# RL seed s starts from WEAK100_s, mines its own mixed pool (train only), trains 20 steps, evals greedy520.
# Sequential, one Qwen process at a time, GPU guard before every stage.
param(
  [int[]]$Seeds = @(0,1,2),
  [int]$MaxUsed = 9000,
  [int]$MineN = 300,
  [int]$MinMixed = 0,
  [int]$Steps = 20,
  [int]$PpoMinibatch = 12,
  [double]$KlBeta = 0.05,
  [int]$MaxWaitTries = 40,
  [switch]$SkipMine,
  [switch]$SkipExisting
)
$ErrorActionPreference = 'Continue'
Set-Location 'E:\file\ai\survive'
function Wait-Gpu {
  for($i=0; $i -lt $MaxWaitTries; $i++){
    $raw = (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits).Trim()
    $u = [int]$raw
    if($u -le $MaxUsed){ return $u }
    Write-Output "WAIT gpu used=$u > $MaxUsed $(Get-Date -Format HH:mm:ss)"
    Start-Sleep -Seconds 15
  }
  return -1
}
foreach($s in $Seeds){
  $base = "ckpt_WEAK100_s$s/adapter.pt"
  $mineJson = "arch_test/weak_rl_mine_s$s.json"
  $outJson = "arch_test/weak_rl_s$s.json"
  $outPt = "arch_test/weak_rl_s$s.pt"
  $evalJson = "arch_test/weak_rl_eval_s$s.json"
  if(-not (Test-Path $base)){ Write-Output "SKIP s${s}: missing base $base"; continue }
  # 1) mining (unless pre-mined)
  if(-not $SkipMine){
    $u = Wait-Gpu
    if($u -lt 0){ Write-Output "ABORT s${s}: GPU busy at mining"; break }
    Write-Output "=== MINE s$s used=$u $(Get-Date -Format HH:mm:ss) ==="
    python arch_test/qwen_rl_c.py --mine_only --mine_seed 0 --mine_n $MineN --mine_group 4 --min_mixed $MinMixed --adapter_path $base --device cuda --mine_json $mineJson 2>&1 | Tee-Object -FilePath "arch_test\weak_rl_mine_s$s.log" | Select-Object -Last 5
    Write-Output "MINE s$s exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
  }
  if(-not (Test-Path $mineJson)){ Write-Output "SKIP s${s}: no mine json"; continue }
  if($SkipExisting -and (Test-Path $outPt) -and (Test-Path $evalJson)){ Write-Output "SKIP s${s}: existing pt+eval"; continue }
  # 2) training
  if(-not ($SkipExisting -and (Test-Path $outPt))){
    $u = Wait-Gpu
    if($u -lt 0){ Write-Output "ABORT s${s}: GPU busy at training"; break }
    Write-Output "=== TRAIN s$s used=$u $(Get-Date -Format HH:mm:ss) ==="
    python arch_test/qwen_rl_c.py --seed $s --mine_from_json $mineJson --adapter_path $base --steps $Steps --bs_prompts 4 --group 6 --temp 1.0 --top_p 0.95 --max_new 56 --lr 1e-5 --wd 0 --grad_clip 1.0 --kl_beta $KlBeta --clip_eps 0.2 --ppo_epochs 2 --ppo_minibatch $PpoMinibatch --length_norm --adv_mode group --save_steps $Steps --device cuda --out_json $outJson --out_pt $outPt 2>&1 | Tee-Object -FilePath "arch_test\weak_rl_s$s.log" | Select-Object -Last 8
    Write-Output "TRAIN s$s exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
  }
  if(-not (Test-Path $outPt)){ Write-Output "SKIP s${s}: no adapter"; continue }
  if($SkipExisting -and (Test-Path $evalJson)){ Write-Output "SKIP s${s}: existing eval"; continue }
  $u = Wait-Gpu
  if($u -lt 0){ Write-Output "ABORT s${s}: GPU busy at eval"; break }
  Write-Output "=== EVAL s$s used=$u $(Get-Date -Format HH:mm:ss) ==="
  python arch_test/qwen_rl_eval_c.py --stage main --parts greedy520 --tag "weak_rl_s$s" --adapter_path $outPt --device cuda --greedy_batch 8 --report "reports/weak_sft_WEAK100_s$s.json" --out $evalJson 2>&1 | Tee-Object -FilePath "arch_test\weak_rl_eval_s$s.log" | Select-Object -Last 6
  Write-Output "EVAL s$s exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
}
Write-Output "BATCH DONE $(Get-Date -Format HH:mm:ss)"




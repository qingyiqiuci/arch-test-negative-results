# GAP 7-07 weak-runner: remaining seed-0 step-curve runs (internal evaluate_mid final 520).
# Sequential, one Qwen process, GPU guard before every run.
param(
  [int[]]$StepsList = @(75,150,200,300),
  [int]$MaxUsed = 9000,
  [int]$MaxWaitTries = 40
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
foreach($st in $StepsList){
  $tag = "WEAK${st}_s0"
  $u = Wait-Gpu
  if($u -lt 0){ Write-Output "ABORT $tag GPU busy"; break }
  Write-Output "=== $tag steps=$st pre-used=$u $(Get-Date -Format HH:mm:ss) ==="
  python lm_qwen_midloop.py --op train --dataset mawps --mode cot_midloop --a 0 --b 0 --k 1 --chain_pre 0 --steps $st --bs 8 --lr 3e-4 --warmup 30 --min_lr_ratio 0.1 --lora_r 32 --lora_alpha 64.0 --S 64 --Lmax 64 --seed 0 --final_n 520 --save_adapter 1 --tag $tag --out "reports/weak_sft_$tag.json" 2>&1 | Tee-Object -FilePath "arch_test\weak_sft_$tag.log" | Select-Object -Last 6
  Write-Output "$tag exit=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
}
Write-Output "CURVE DONE $(Get-Date -Format HH:mm:ss)"

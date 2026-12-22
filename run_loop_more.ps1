# Runner for supplementary experiments #1c (#1 fixed-K scan + learned step-embedding) and #2 (routing interventions).
#
# Formal run (after GPU is released; trains on CUDA, ~22-26 min):
#   cd E:\file\ai\survive\arch_test
#   pwsh -File run_loop_more.ps1
#
# CPU-only end-to-end smoke (~15 s, no GPU; writes only loop_more_smoke/*):
#   pwsh -File run_loop_more.ps1 -Smoke
#
# Each step's stdout+stderr is teed to its own .log in this directory. The runner stops at the
# first failing step. Existing loop_chase.py outputs are never overwritten: the three new #1c
# configurations write to loop_chase_fixed3_runs.json / loop_chase_fixed9_runs.json /
# loop_chase_learned_runs.json (+ _summary.json). Routing checkpoints allow resume without
# retraining (loop_routing_more.py loads *_ckpt_s*.pt if present).
param([switch]$Smoke)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'

function Invoke-Py {
    param([string]$Name, [string[]]$Argv, [string]$LogPath)
    Write-Host "`n=== $Name ==="
    & python @Argv 2>&1 | Tee-Object -FilePath $LogPath
    if ($LASTEXITCODE -ne 0) { throw "step '$Name' failed with exit code $LASTEXITCODE" }
}

if ($Smoke) {
    $env:CUDA_VISIBLE_DEVICES = ''
    $dir = Join-Path $PSScriptRoot 'loop_more_smoke'
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $common = @('--seeds', '0', '--steps', '2', '--d', '24', '--bs', '32', '--warmup', '1', '--n_rows', '300', '--n_test', '40')

    Invoke-Py 'smoke: loop_chase fixed-3' (@('loop_chase.py', '--modes', 'fixed', '--fixed_k', '3') + $common + @('--out', (Join-Path $dir 'loop_chase_fixed3_smoke_runs.json'), '--tag', 'chase_fixed3_smoke')) (Join-Path $dir 'loop_chase_fixed3_smoke.log')
    Invoke-Py 'smoke: loop_chase fixed-9' (@('loop_chase.py', '--modes', 'fixed', '--fixed_k', '9') + $common + @('--out', (Join-Path $dir 'loop_chase_fixed9_smoke_runs.json'), '--tag', 'chase_fixed9_smoke')) (Join-Path $dir 'loop_chase_fixed9_smoke.log')
    Invoke-Py 'smoke: loop_chase random-K learned' (@('loop_chase.py', '--modes', 'rand', '--step_mode', 'learned') + $common + @('--out', (Join-Path $dir 'loop_chase_learned_smoke_runs.json'), '--tag', 'chase_learned_smoke')) (Join-Path $dir 'loop_chase_learned_smoke.log')
    Invoke-Py 'smoke: routing_more interventions' @('loop_routing_more.py', '--device', 'cpu', '--seeds', '0', '--steps', '2', '--warmup', '1', '--p', '6', '--d', '24', '--d_ff', '32', '--n_test', '20', '--random_draws', '2', '--out', (Join-Path $dir 'loop_routing_more_smoke_runs.json')) (Join-Path $dir 'loop_routing_more_smoke.log')
    Invoke-Py 'smoke: #1c analysis' @('loop_more.py', '--dir', $dir, '--baseline', '../loop_chase_summary.json', '--baseline_runs', '../loop_chase_runs.json', '--fixed3', 'loop_chase_fixed3_smoke_summary.json', '--fixed3_runs', 'loop_chase_fixed3_smoke_runs.json', '--fixed9', 'loop_chase_fixed9_smoke_summary.json', '--fixed9_runs', 'loop_chase_fixed9_smoke_runs.json', '--learned', 'loop_chase_learned_smoke_summary.json', '--learned_runs', 'loop_chase_learned_smoke_runs.json', '--allow-config-mismatch', '--out', 'loop_more_chase_smoke_summary.json', '--markdown_out', 'loop_more_chase_smoke_tables.md') (Join-Path $dir 'loop_more_chase_smoke.log')
    Write-Host "`nSMOKE OK. Artifacts in $dir (not for conclusions)."
    exit 0
}

# ------------------------------- formal run (GPU) -------------------------------
$common = @('--seeds', '0,1,2', '--steps', '3000', '--d', '160')

# #1c-A: fixed-K=3 and fixed-K=9 (same recipe as chase_main fixed-K=6); independent outputs.
Invoke-Py 'chase fixed-K=3 (3 seeds, 3000 steps)' (@('loop_chase.py', '--modes', 'fixed', '--fixed_k', '3') + $common + @('--out', 'loop_chase_fixed3_runs.json', '--tag', 'chase_fixed3')) (Join-Path $PSScriptRoot 'loop_chase_fixed3.log')
Invoke-Py 'chase fixed-K=9 (3 seeds, 3000 steps)' (@('loop_chase.py', '--modes', 'fixed', '--fixed_k', '9') + $common + @('--out', 'loop_chase_fixed9_runs.json', '--tag', 'chase_fixed9')) (Join-Path $PSScriptRoot 'loop_chase_fixed9.log')

# #1c-B: random-K + learned step embedding (same recipe as chase_main rand, step_mode=learned).
Invoke-Py 'chase random-K learned step embedding (3 seeds, 3000 steps)' @('loop_chase.py', '--modes', 'rand', '--step_mode', 'learned', '--seeds', '0,1,2', '--steps', '3000', '--d', '160', '--out', 'loop_chase_learned_runs.json', '--tag', 'chase_learned') (Join-Path $PSScriptRoot 'loop_chase_learned.log')

# #1c analysis + prereg criteria checks (CPU only; reads JSON).
Invoke-Py '#1c analysis (fixed-K sweep + learned vs none)' @('loop_more.py') (Join-Path $PSScriptRoot 'loop_more_chase.log')

# #2: retrain baseline seeds with the exact loop_routing.py recipe, save checkpoints, run interventions.
Invoke-Py 'routing_more: retrain 3 seeds + inference-time interventions' @('loop_routing_more.py', '--seeds', '0,1,2', '--steps', '1500') (Join-Path $PSScriptRoot 'loop_routing_more.log')

Write-Host "`nALL DONE. Outputs: loop_chase_fixed3/9_*.json, loop_chase_learned_*.json, loop_routing_more_*.json, loop_more_chase_summary.json (+ logs)."

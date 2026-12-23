# 5-06 key open question: longer training of harder task (4-term/74.5%-hard, 7.94M seed0).
# Pre-registered in early_exit_seqlvl_hard_long_prereg.md (2026-12-23 08:30).
# ONLY run when Lead has released the GPU (exclusive/shared as allowed). Training peak ~1.9GB.
# Usage:
#   pwsh -File run_hard_long.ps1 -Train -Seed 0          # fresh cosine 12000; checkpoints 8000/10000/12000; auto-stop at first converged
#   pwsh -File run_hard_long.ps1 -Eval  -Seed 0          # shared quality/ECE/FLOPs/OOD (deterministic; ~10s)
#   pwsh -File run_hard_long.ps1 -Bench -Seed 0          # ONLY in an exclusive GPU slot; wall-clock B=1/32/128 + optional compiled
#   pwsh -File run_hard_long.ps1 -Train -Seed 1 -Eval    # optional extra seeds only if seed0 converged and time/Lead allows
param([switch]$Train, [switch]$Eval, [switch]$Bench, [switch]$NoCompile, [int]$Seed = 0)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = 'D:\python1123\python.exe'
$env:TRITON_CACHE_DIR = 'C:\triton_cache'
$env:TORCHINDUCTOR_CACHE_DIR = 'C:\triton_cache\inductor'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$log = Join-Path $PSScriptRoot 'early_exit_seqlvl_hard_long.log'
$out = Join-Path $PSScriptRoot 'early_exit_seqlvl_hard_long.json'
function Run-Step {
    param([string]$Name, [string[]]$Argv)
    Write-Host "`n=== $Name ($(Get-Date -Format 'HH:mm:ss')) ==="
    & $py @Argv 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Write-Host "STEP FAILED: $Name exit $LASTEXITCODE"; exit $LASTEXITCODE }
}
if ($Train) {
    Run-Step "train seed ${Seed}: fresh cosine 12000, checkpoints 8000/10000/12000 (early stop at first converged)" @(
        'early_exit_seqlvl_hard_long.py', '--stage', 'train', '--seed', "$Seed",
        '--steps_total', '12000', '--check_steps', '8000,10000,12000', '--device', 'cuda', '--out', $out)
}
if ($Eval) {
    Run-Step "eval seed ${Seed}: quality/ECE/FLOPs/OOD on selected checkpoint (shared, non-timing)" @(
        'early_exit_seqlvl_hard_long.py', '--stage', 'eval', '--seed', "$Seed", '--device', 'cuda', '--out', $out)
}
if ($Bench) {
    if ($NoCompile) {
        Run-Step "bench seed ${Seed}: EXCLUSIVE wall-clock B=1/32/128 eager only (no compile)" @(
            'early_exit_seqlvl_hard_long.py', '--stage', 'bench', '--seed', "$Seed", '--device', 'cuda',
            '--exclusive_slot', '--no-compile', '--out', $out)
    } else {
        Run-Step "bench seed ${Seed}: EXCLUSIVE wall-clock B=1/32/128 + optional compiled (correctness-gated)" @(
            'early_exit_seqlvl_hard_long.py', '--stage', 'bench', '--seed', "$Seed", '--device', 'cuda',
            '--exclusive_slot', '--out', $out)
    }
}

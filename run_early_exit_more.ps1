# #5e runner: E1 reduce-overhead/CUDA graph -> E2 31.6M scale study (train + bench) -> E4 val calibration.
#
# Formal run (ONLY after Lead releases the GPU exclusively; ~10-18 min total):
#   cd E:\file\ai\survive\arch_test
#   pwsh -File run_early_exit_more.ps1
#
# Each step tees stdout+stderr to its own .log in this directory; a failed step does NOT stop
# later independent steps (failure names are summarized at the end, exit code 1).
# Existing files/checkpoints are never modified; all arms write early_exit_more_* / exit_big_*.
# E3 (optional hand-written Triton kernel) is NOT in this runner; only attempted separately if
# time permits and then recorded in early_exit_more.md (otherwise "not done").
param(
    [switch]$SkipGraph,
    [switch]$SkipTrain,
    [switch]$SkipBench,
    [switch]$SkipCalib
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = 'D:\python1123\python.exe'
$env:TRITON_CACHE_DIR = 'C:\triton_cache'
# Windows username is non-ASCII (清漪秋辞); without an ASCII Inductor cache dir, Inductor's
# generated .py files for the graph-broken active path land under %TEMP%\torchinductor_<user>
# and fail to import (UnicodeDecodeError). ASCII cache dir fixes compiled_active (#5d hit this too).
$env:TORCHINDUCTOR_CACHE_DIR = 'C:\triton_cache\inductor'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$script:failed = @()
$script:timings = @()

function Invoke-Step {
    param([string]$Name, [string[]]$Argv, [string]$LogPath)
    Write-Host "`n=== $Name ==="
    $t0 = Get-Date
    & $py @Argv 2>&1 | Tee-Object -FilePath $LogPath
    $code = $LASTEXITCODE
    $dt = ((Get-Date) - $t0).TotalSeconds
    $script:timings += [pscustomobject]@{ step = $Name; seconds = [math]::Round($dt, 1); exit = $code }
    if ($code -ne 0) {
        Write-Host "STEP FAILED (exit $code, $([math]::Round($dt, 1))s): $Name"
        $script:failed += $Name
    } else {
        Write-Host "STEP OK ($([math]::Round($dt, 1))s): $Name"
    }
}

$runnerError = $null
try {
    if (-not $SkipGraph) {
        Invoke-Step 'E1 reduce-overhead / CUDA graph / manual full graph (3 seeds, B64/128)' `
            @('early_exit_more_graph.py', '--resume') `
            (Join-Path $PSScriptRoot 'early_exit_more_graph.log')
    }
    if (-not $SkipTrain) {
        Invoke-Step 'E2 train 31.6M early-exit LM (smoke gate 10 steps; seed 0, optional seed 1)' `
            @('early_exit_more_big.py', '--stage', 'train', '--resume') `
            (Join-Path $PSScriptRoot 'early_exit_more_big_train.log')
    }
    if (-not $SkipBench) {
        Invoke-Step 'E2 bench 31.6M (quality, FLOPs, eager/compiled wall-clock B=1/32/128)' `
            @('early_exit_more_big.py', '--stage', 'bench', '--weights', 'auto') `
            (Join-Path $PSScriptRoot 'early_exit_more_big_bench.log')
    }
    if (-not $SkipCalib) {
        Invoke-Step 'E4 val-calibrated threshold + ECE on 3 scaled checkpoints' `
            @('early_exit_more_calib.py') `
            (Join-Path $PSScriptRoot 'early_exit_more_calib.log')
    }
} catch {
    $runnerError = $_
    $script:failed += 'runner-exception'
    Write-Host "`nRUNNER EXCEPTION: $runnerError"
} finally {
    Write-Host "`n=== #5e step summary ==="
    $script:timings | Format-Table -AutoSize | Out-String | Write-Host
}

if (-not $SkipTrain) {
    $trainJson = Join-Path $PSScriptRoot 'early_exit_more_big_train.json'
    if (Test-Path -LiteralPath $trainJson) {
        try {
            $tj = Get-Content -LiteralPath $trainJson -Raw -Encoding UTF8 | ConvertFrom-Json
            $statuses = @($tj.runs | ForEach-Object { "seed$($_.seed)=$($_.status)/$($_.quality_status)" }) -join ', '
            Write-Host "E2 train status: $statuses (note: aborted/not_converged is an expected recorded outcome, not a runner failure)"
        } catch { Write-Host "could not parse $trainJson for status: $_" }
    }
}

if ($runnerError -or $script:failed.Count -gt 0) {
    Write-Host "DONE WITH FAILURES: $($script:failed -join '; ')"
    exit 1
}
Write-Host "ALL REQUESTED #5e STEPS COMPLETED (check E2 train status note above for gate aborts/non-convergence)"
exit 0

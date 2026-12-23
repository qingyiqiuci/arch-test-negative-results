# Round-25 exclusive-window runner for #5 (exit-runner): C1 clean timing -> C3 E2 bench -> C4 probe (+E1 rerun if bypass works).
# Use ONLY when Lead confirms exclusive GPU (no RL/Qwen or other GPU processes).
#   cd E:\file\ai\survive\arch_test
#   pwsh -File run_r25_exclusive.ps1
# Steps are sequential; each step tees stdout+stderr to its own .log. A failed step does not stop later
# independent steps; failed-step names are summarized and exit code is 1. Existing files are not overwritten
# except our own R25 outputs: early_exit_more_triton_r25.json (shared version already archived),
# early_exit_more_big_r25_bench.json, early_exit_more_c4_probe.json, early_exit_more_graph_r25.json.
param(
    [switch]$SkipC1,
    [switch]$SkipC3,
    [switch]$SkipC4,
    [switch]$SkipE1Rerun
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = 'D:\python1123\python.exe'
$env:TRITON_CACHE_DIR = 'C:\triton_cache'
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

$fatal = $null
try {
    Write-Host "GPU before R25 exclusive window:"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
    if (-not $SkipC1) {
        Invoke-Step 'C1 clean exclusive: fixed Triton kernel correctness + B64/128 timing (3 seeds)' `
            @('early_exit_more_triton.py', '--stage', 'all', '--seeds', '0,1,2', '--bs', '64,128',
              '--n_test', '2000', '--n_time', '1024', '--threshold', '0.5', '--reps', '5',
              '--out', 'early_exit_more_triton_r25.json') `
            (Join-Path $PSScriptRoot 'early_exit_more_triton_r25.log')
    }
    if (-not $SkipC3) {
        Invoke-Step 'C3 E2 31.6M bench (r25 ckpts; quality + FLOPs + eager/compiled B=1/32/128)' `
            @('early_exit_more_big.py', '--stage', 'bench', '--ckpt_tag', 'r25', '--weights', 'auto',
              '--seeds', '0,1', '--bench_batches', '1,32,128', '--n_test', '2000',
              '--n_time', '1024', '--n_time_small', '128', '--reps', '5', '--reps_small', '1',
              '--thresholds', '0.5,0.7,0.9', '--compile',
              '--bench_out', 'early_exit_more_big_r25_bench.json') `
            (Join-Path $PSScriptRoot 'early_exit_more_big_r25_bench.log')
    }
    if (-not $SkipC4) {
        # Workaround attempt: disable Inductor's static CUDA launcher (root of OverflowError).
        $env:TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER = '0'
        Invoke-Step 'C4 probe: reduce-overhead with TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0 (s0, B128)' `
            @('early_exit_more_c4_probe.py', '--mode', 'static-off', '--B', '128',
              '--out', 'early_exit_more_c4_probe.json') `
            (Join-Path $PSScriptRoot 'early_exit_more_c4_probe.log')
        $probeOk = $false
        try {
            $pj = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'early_exit_more_c4_probe.json') -Raw -Encoding UTF8 | ConvertFrom-Json
            # Rerun E1 if EITHER full or active reduce-overhead variant compiled+validated; the other
            # may still fail (recorded) and E1 will re-attempt both + default/manual variants.
            $probeOk = (($pj.variants.full.status -eq 'valid') -or ($pj.variants.active.status -eq 'valid'))
            Write-Host "C4 probe status=$($pj.status) (full=$($pj.variants.full.status), active=$($pj.variants.active.status)) any_valid=$probeOk"
        } catch { Write-Host "could not parse C4 probe JSON: $_" }
        if (-not $probeOk) {
            Invoke-Step 'C4 fallback probe: trees-off (static launcher off + cudagraph_trees=False)' `
                @('early_exit_more_c4_probe.py', '--mode', 'trees-off', '--B', '128',
                  '--out', 'early_exit_more_c4_probe_trees_off.json') `
                (Join-Path $PSScriptRoot 'early_exit_more_c4_probe_trees_off.log')
            try {
                $pj2 = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'early_exit_more_c4_probe_trees_off.json') -Raw -Encoding UTF8 | ConvertFrom-Json
                $probeOk = (($pj2.variants.full.status -eq 'valid') -or ($pj2.variants.active.status -eq 'valid'))
                Write-Host "C4 trees-off probe status=$($pj2.status) any_valid=$probeOk"
            } catch { Write-Host "could not parse C4 trees-off probe JSON: $_" }
        }
        if ($probeOk -and -not $SkipE1Rerun) {
            Invoke-Step 'C4/C1 rerun E1: reduce-overhead+default compile+manual graph, 3 seeds x B64/128 (static launcher off)' `
                @('early_exit_more_graph.py', '--out', 'early_exit_more_graph_r25.json') `
                (Join-Path $PSScriptRoot 'early_exit_more_graph_r25.log')
        } elseif (-not $probeOk) {
            Write-Host "C4: workaround probe not valid -> skipping E1 rerun; record failure only."
        }
        Remove-Item Env:TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER -ErrorAction SilentlyContinue
    }
} catch {
    $fatal = $_
    $script:failed += 'runner-exception'
    Write-Host "`nRUNNER EXCEPTION: $fatal"
} finally {
    Write-Host "`n=== R25 exclusive-window step summary ==="
    $script:timings | Format-Table -AutoSize | Out-String | Write-Host
    Write-Host "GPU after steps:"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
}

if ($fatal -or $script:failed.Count -gt 0) {
    Write-Host "DONE WITH FAILURES: $($script:failed -join '; ')"
    exit 1
}
Write-Host "ALL REQUESTED R25 EXCLUSIVE-WINDOW STEPS COMPLETED"
exit 0

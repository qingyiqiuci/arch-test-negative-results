# Round-25 short exclusive slot runner (used 2026-12-23 07:52:53-07:55:17): 5-06 bench + C4 patched E1 rerun.
# ONLY for a confirmed exclusive GPU window (Lead release; nvidia-smi ~0%, no other python GPU processes).
#   cd E:\file\ai\survive\arch_test
#   pwsh -File run_r25_shortslot.ps1
# Step 1: 5-06 sequence-level bench (reuses analysis in early_exit_seqlvl.json; FLOPs + wall-clock B=1/32/128 + compiled).
# Step 2: C4 reduce-overhead bypass: static launcher off + runtime cluster_dims=(1,1,1) patch on Triton CompiledKernel
#         metadata (env R25_PATCH_CLUSTER_DIMS=1); 3 seeds x B64/128 -> early_exit_more_graph_r25.json.
param([switch]$SkipBench, [switch]$SkipC4)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = 'D:\python1123\python.exe'
$env:TRITON_CACHE_DIR = 'C:\triton_cache'
$env:TORCHINDUCTOR_CACHE_DIR = 'C:\triton_cache\inductor'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
function Invoke-Step {
    param([string]$Name, [string[]]$Argv, [string]$LogPath, [switch]$Append)
    Write-Host "`n=== $Name ==="
    $t0 = Get-Date
    if ($Append) { & $py @Argv 2>&1 | Tee-Object -FilePath $LogPath -Append }
    else { & $py @Argv 2>&1 | Tee-Object -FilePath $LogPath }
    $code = $LASTEXITCODE
    Write-Host ("STEP {0} ({1}s, exit {2}): {3}" -f $(if ($code -eq 0) { 'OK' } else { 'FAILED' }), [math]::Round(((Get-Date) - $t0).TotalSeconds, 1), $code, $Name)
    if ($code -ne 0) { throw "step failed: $Name" }
}
if (-not $SkipBench) {
    Invoke-Step '5-06 sequence-level bench: FLOPs + wall-clock B=1/32/128 (compile; exclusive)' `
        @('early_exit_seqlvl.py', '--stage', 'bench', '--resume', '--device', 'cuda', '--eval_bs', '100') `
        (Join-Path $PSScriptRoot 'early_exit_seqlvl.log') -Append
}
if (-not $SkipC4) {
    $env:TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER = '0'
    $env:R25_PATCH_CLUSTER_DIMS = '1'
    Invoke-Step 'C4 bypassed reduce-overhead / CUDA graph: 3 seeds x B64/128 (static launcher off + cluster_dims patch; exclusive)' `
        @('early_exit_more_graph.py', '--out', 'early_exit_more_graph_r25.json') `
        (Join-Path $PSScriptRoot 'early_exit_more_graph_r25.log')
    Remove-Item Env:TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER -ErrorAction SilentlyContinue
    Remove-Item Env:R25_PATCH_CLUSTER_DIMS -ErrorAction SilentlyContinue
}
Write-Host "`nSHORT-SLOT RUNNER DONE"

# Short EXCLUSIVE wall-clock bench for harder2 task hard3_50 (s0,s1,s2) vs best full / token.
# Prepared for Lead's exclusive short window. Gate: GPU used <= 1500 MiB AND 0 python processes
# (or pass -Force only after Lead explicitly says the window is clear).
# Outputs: early_exit_seqlvl_harder2_bench.json / early_exit_seqlvl_harder2_bench.log
# Usage: pwsh -File run_harder2_bench.ps1            # will abort if gate not met
#        pwsh -File run_harder2_bench.ps1 -NoCompile # eager-only fallback (~shorter)
param([switch]$Force, [switch]$NoCompile, [string]$Seeds = "0,1,2")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = 'D:\python1123\python.exe'
$env:TRITON_CACHE_DIR = 'C:\triton_cache'
$env:TORCHINDUCTOR_CACHE_DIR = 'C:\triton_cache\inductor'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$log = Join-Path $PSScriptRoot 'early_exit_seqlvl_harder2_bench.log'
$out = Join-Path $PSScriptRoot 'early_exit_seqlvl_harder2_bench.json'
function Get-Used {
    $v = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
    return [int](($v | Select-Object -First 1).ToString().Trim())
}
function Get-Py {
    $p = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue)
    return $p
}
$used = Get-Used
$pys = Get-Py
$stamp = Get-Date -Format 'HH:mm:ss'
$head = "=== harder2 bench gate ${stamp}: used=${used}MiB python_count=$($pys.Count) ==="
Write-Host $head
Add-Content -LiteralPath $log -Value "`n$head"
foreach ($p in $pys) { $line = "  pid=$($p.ProcessId) $($p.CommandLine.Substring(0, [Math]::Min(95, $p.CommandLine.Length)))"; Write-Host $line; Add-Content -LiteralPath $log -Value $line }
if (-not $Force -and ($used -gt 1500 -or $pys.Count -gt 0)) {
    $msg = "GATE NOT MET: need used<=1500MiB and 0 python (have used=$used python=$($pys.Count)). Not running; pass -Force only after Lead releases an exclusive slot."
    Write-Host $msg; Add-Content -LiteralPath $log -Value $msg
    exit 2
}
$argv = @('early_exit_seqlvl_harder2_bench.py', '--seeds', $Seeds, '--device', 'cuda',
          '--exclusive_slot', '--out', $out)
if ($NoCompile) { $argv += '--no-compile' }
$argv += '--n_time', '1024', '--n_time_small', '128', '--reps', '5', '--reps_small', '3', '--warmup', '2'
Write-Host "running: $py $($argv -join ' ')"
& $py @argv 2>&1 | Tee-Object -FilePath $log -Append
$code = $LASTEXITCODE
$used2 = Get-Used
$pys2 = Get-Py
$tail = "=== harder2 bench post $((Get-Date).ToString('HH:mm:ss')): exit=$code used=${used2}MiB python_count=$($pys2.Count) ==="
Write-Host $tail; Add-Content -LiteralPath $log -Value $tail
exit $code

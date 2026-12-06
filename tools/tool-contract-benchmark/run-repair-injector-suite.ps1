$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$exe = Join-Path $root 'target\phase2-fault-injection\release\rustingstrata.exe'
$model = 'G:\lmstudio-models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf'
$port = 18087
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the isolated feature binary first; see the README instructions.' }
if (!(Test-Path -LiteralPath $model)) { throw "Qwen3 4B model not found: $model" }
if (Get-Process -Name rustingstrata -ErrorAction SilentlyContinue) { throw 'A RustingStrata process is already running; refusing to overlap it' }
if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { throw "Port $port is occupied" }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$run = Join-Path $root "target\phase2-fault-injection\repair-suite-$stamp"
New-Item -ItemType Directory -Force -Path $run | Out-Null
$faults = (@('wrong_type') * 10) + (@('enum') * 10) + (@('missing_required') * 10)
$oldPlan = $env:STRATA_PHASE2_FAULT_PLAN
$oldInjector = $env:STRATA_PHASE2_FAULT_INJECT
$oldDiagnostics = $env:STRATA_COMPACT_DIAGNOSTICS
$env:STRATA_PHASE2_FAULT_PLAN = $faults -join ','
$env:STRATA_PHASE2_FAULT_INJECT = $null
$env:STRATA_COMPACT_DIAGNOSTICS = '1'
$server = $null
try {
    $serverArgs = @('serve','--model',$model,'--gpu','--addr',"127.0.0.1:$port",'--parallel','1','--ctx','4096',
        '--max-tokens','192','--vram-margin','4096','--cache-ram','0','--no-webui','--usage-log',('"' + (Join-Path $run 'usage.jsonl') + '"'))
    $server = Start-Process -FilePath $exe -ArgumentList $serverArgs -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $run 'server.out.log') -RedirectStandardError (Join-Path $run 'server.err.log')
    $ready = $false
    for ($i = 0; $i -lt 180; $i++) {
        $server.Refresh()
        if ($server.HasExited) { throw "Validation server exited (code $($server.ExitCode)); inspect server.err.log" }
        try { $h = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -TimeoutSec 3; if (($h.Content | ConvertFrom-Json).status -eq 'ok') { $ready = $true; break } } catch { }
        Start-Sleep -Seconds 1
    }
    if (!$ready) { throw "Validation server did not become ready on port $port" }
    $harness = Join-Path $PSScriptRoot 'repair_injector_suite.py'
    & py -3 $harness --url "http://127.0.0.1:$port/v1/chat/completions" --output (Join-Path $run 'results') *> (Join-Path $run 'harness.log')
    $harnessExit = $LASTEXITCODE
    Get-Content (Join-Path $run 'harness.log')
    $applied = @(Get-Content (Join-Path $run 'server.err.log') | Where-Object { $_ -match 'validation injector: variation=\d+ kind=\w+ field=.* applied=' })
    $skipped = @(Get-Content (Join-Path $run 'server.err.log') | Where-Object { $_ -match 'validation injector: variation=\d+ kind=\w+ skipped' })
    Write-Output "INJECTED=$($applied.Count) SKIPPED=$($skipped.Count)"
    if ($applied.Count -ne 30) { throw "Expected 30 applied injections; observed $($applied.Count) applied, $($skipped.Count) skipped. Results are preserved at $run" }
    if ($harnessExit -ne 0) { throw "Harness exited with code $harnessExit. Results are preserved at $run" }
    Write-Output "RESULTS_DIR=$run"
}
finally {
    if ($server) {
        $server.Refresh()
        if (!$server.HasExited) { Stop-Process -Id $server.Id -Force; Start-Sleep -Seconds 2 }
        $server.Refresh()
        if (!$server.HasExited) { throw "Validation server PID $($server.Id) did not stop" }
    }
    $env:STRATA_PHASE2_FAULT_PLAN = $oldPlan
    $env:STRATA_PHASE2_FAULT_INJECT = $oldInjector
    $env:STRATA_COMPACT_DIAGNOSTICS = $oldDiagnostics
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { throw "Listener remains on port $port" }
    Write-Output "Validation server stopped; port $port is clear"
}

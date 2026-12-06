param(
    [Parameter(Mandatory = $true)]
    [switch]$AllowLiveInference,
    [Parameter(Mandatory = $true)]
    [switch]$AllowHighGpuUtilization,
    [ValidateRange(1, 15)]
    [int]$MaxRunMinutes = 10,
    [ValidateRange(1, 100)]
    [int]$VramLimitPercent = 95,
    [ValidatePattern('^127\.0\.0\.1$')]
    [string]$BindAddress = '127.0.0.1'
)

$ErrorActionPreference = 'Stop'
if (!$AllowLiveInference) { throw 'Pass -AllowLiveInference only after live inference has been separately approved.' }
if (!$AllowHighGpuUtilization) { throw 'Pass -AllowHighGpuUtilization only when high GPU utilization is explicitly authorized.' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$exe = Join-Path $root 'target\stage4-fault-injection\release\rustingstrata.exe'
$port = 18087
$model = $env:STRATA_STAGE4_MODEL_PATH
$modelPathDefault = 'G:\lmstudio-models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf'
if ([string]::IsNullOrWhiteSpace($model)) { $model = $modelPathDefault }
if (!(Test-Path -LiteralPath $model)) { throw 'Qwen3 4B Instruct 2507 Q5_K_M model file is unavailable; set STRATA_STAGE4_MODEL_PATH to its local path.' }
if (!(Test-Path -LiteralPath $exe)) { throw 'Build the isolated feature binary first: cargo build --offline --release --target-dir target\stage4-fault-injection --features phase2-fault-injection --bin rustingstrata' }
if (Get-Process -Name rustingstrata -ErrorAction SilentlyContinue) { throw 'A RustingStrata process is already running; refusing to overlap it.' }
if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { throw "Port $port is occupied." }

function Get-GpuSnapshot {
    $lines = @(& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null)
    if (!$lines) { throw 'Could not read GPU load with nvidia-smi.' }
    $snapshots = @()
    foreach ($line in $lines) {
        $parts = $line -split ',' | ForEach-Object { [double]$_.Trim() }
        if ($parts.Count -lt 3) { throw 'Unexpected nvidia-smi output.' }
        $memoryPct = if ($parts[2] -gt 0) { 100.0 * $parts[1] / $parts[2] } else { 100.0 }
        $snapshots += [pscustomobject]@{ Utilization = $parts[0]; MemoryPct = $memoryPct }
    }
    return $snapshots
}

$preflight = @(Get-GpuSnapshot)
if (@($preflight | Where-Object { $_.MemoryPct -ge $VramLimitPercent }).Count) {
    throw "GPU memory is already high ($([math]::Round($preflight[0].MemoryPct,1))%); skipping live inference."
}

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$run = Join-Path $root "target\stage4-fault-injection\live-multiturn-$stamp"
New-Item -ItemType Directory -Force -Path $run | Out-Null
$oldPlan = $env:STRATA_PHASE2_FAULT_PLAN
$oldInjector = $env:STRATA_PHASE2_FAULT_INJECT
$oldDiagnostics = $env:STRATA_COMPACT_DIAGNOSTICS
$oldApiKey = $env:STRATA_API_KEY
$server = $null
$client = $null
$peakGpuUtilization = $preflight | Measure-Object -Property Utilization -Maximum | Select-Object -ExpandProperty Maximum
$peakGpuMemoryPct = $preflight | Measure-Object -Property MemoryPct -Maximum | Select-Object -ExpandProperty Maximum
$gitHead = (& git -C $root rev-parse HEAD 2>$null | Select-Object -First 1)
$gitBranch = (& git -C $root branch --show-current 2>$null | Select-Object -First 1)
$metadata = [ordered]@{
    created_at_utc = [DateTime]::UtcNow.ToString('o')
    branch = $gitBranch
    git_head = $gitHead
    worktree_dirty_at_start = (@(& git -C $root status --short 2>$null).Count -gt 0)
    model_label = [IO.Path]::GetFileName($model)
    model_sha256 = (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant()
    binary_sha256 = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
    model_api_name = 'local-agent'
    endpoint = "http://${BindAddress}:$port/v1"
    scenarios = @('read_inspect_summarize','repair_then_continue','ambiguous_request')
    configured_fault_plan = 'none,wrong_type,none,none,none'
    repair_fault_index = 2
    max_parallel = 1
    gpu_preflight = $preflight
    utilization_limit = 'disabled by explicit user approval; peak is recorded'
    bind_address = $BindAddress
    preflight_skip_vram_pct = $VramLimitPercent
    runtime_stop_utilization_pct = 'disabled by explicit user approval; peak is recorded'
    runtime_stop_vram_pct = $VramLimitPercent
    wall_clock_limit_minutes = $MaxRunMinutes
    real_tool_execution = 0
}
$cleanupVerified = $false
try {
    $keyBytes = [byte[]]::new(32)
    [Security.Cryptography.RandomNumberGenerator]::Fill($keyBytes)
    $env:STRATA_API_KEY = [Convert]::ToBase64String($keyBytes).TrimEnd('=').Replace('+','-').Replace('/','_')
    [Array]::Clear($keyBytes, 0, $keyBytes.Length)
    # Five requests: two normal, two repair workflow, one ambiguous rejection.
    # Inject only on repair_then_continue's first search call.
    $env:STRATA_PHASE2_FAULT_PLAN = (@('none') + @('wrong_type') + (@('none') * 3)) -join ','
    $env:STRATA_PHASE2_FAULT_INJECT = $null
    $env:STRATA_COMPACT_DIAGNOSTICS = '1'
    $runStarted = Get-Date
    $serverArgs = @('serve','--model',$model,'--gpu','--addr',"${BindAddress}:$port",'--alias','local-agent','--parallel','1','--ctx','4096',
        '--max-tokens','192','--vram-margin','4096','--cache-ram','0','--no-webui','--usage-log',('"' + (Join-Path $run 'usage.jsonl') + '"'))
    $server = Start-Process -FilePath $exe -ArgumentList $serverArgs -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $run 'server.out.log') -RedirectStandardError (Join-Path $run 'server.err.log')
    $ready = $false
    for ($i = 0; $i -lt 180; $i++) {
        $server.Refresh()
        if ($server.HasExited) { throw "Isolated server exited (code $($server.ExitCode)); inspect the local run logs." }
        $startupGpu = @(Get-GpuSnapshot)
        $peakGpuUtilization = [math]::Max($peakGpuUtilization, ($startupGpu | Measure-Object -Property Utilization -Maximum).Maximum)
        $peakGpuMemoryPct = [math]::Max($peakGpuMemoryPct, ($startupGpu | Measure-Object -Property MemoryPct -Maximum).Maximum)
        if (@($startupGpu | Where-Object { $_.MemoryPct -ge $VramLimitPercent }).Count) {
            throw "GPU memory crossed the live stop threshold during startup ($([math]::Round($startupGpu[0].MemoryPct,1))%)."
        }
        if (((Get-Date) - $runStarted).TotalMinutes -ge $MaxRunMinutes) { throw "Isolated server startup exceeded the $MaxRunMinutes-minute wall-clock limit." }
        try {
            $tcp = [System.Net.Sockets.TcpClient]::new()
            $connect = $tcp.BeginConnect($BindAddress, $port, $null, $null)
            if ($connect.AsyncWaitHandle.WaitOne(1000) -and $tcp.Connected) {
                $tcp.EndConnect($connect)
                $tcp.ReceiveTimeout = 2000
                $tcp.SendTimeout = 2000
                $stream = $tcp.GetStream()
                $request = [Text.Encoding]::ASCII.GetBytes("GET /health HTTP/1.1`r`nHost: ${BindAddress}:$port`r`nConnection: close`r`n`r`n")
                $stream.Write($request, 0, $request.Length)
                $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
                $response = $reader.ReadToEnd()
                $reader.Dispose()
                if ($response -match 'HTTP/1\.1 200 OK' -and $response -match '"status"\s*:\s*"ok"') { $ready = $true }
            }
        } catch { } finally { if ($tcp) { $tcp.Dispose() } }
        if ($ready) { break }
        Start-Sleep -Seconds 1
    }
    if (!$ready) { throw "Isolated server did not become healthy on port $port." }
    $probe = Join-Path $PSScriptRoot 'live_multiturn_probe.py'
    $py = (Get-Command py -ErrorAction Stop).Source
    $probeArgs = @('-3',('"' + $probe + '"'),'--allow-live-inference','--base-url',"http://${BindAddress}:$port/v1",'--model','local-agent',
        '--scenario','read_inspect_summarize','--scenario','repair_then_continue','--scenario','ambiguous_request',
        '--out',('"' + (Join-Path $run 'results.json') + '"'))
    $client = Start-Process -FilePath $py -ArgumentList $probeArgs -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $run 'probe.log') -RedirectStandardError (Join-Path $run 'probe.err.log')
    while ($true) {
        $server.Refresh()
        $client.Refresh()
        if ($server.HasExited) { throw "Isolated server exited during the probe (code $($server.ExitCode))." }
        if ($client.HasExited) { break }
        $currentGpu = @(Get-GpuSnapshot)
        $peakGpuUtilization = [math]::Max($peakGpuUtilization, ($currentGpu | Measure-Object -Property Utilization -Maximum).Maximum)
        $peakGpuMemoryPct = [math]::Max($peakGpuMemoryPct, ($currentGpu | Measure-Object -Property MemoryPct -Maximum).Maximum)
        if (@($currentGpu | Where-Object { $_.MemoryPct -ge $VramLimitPercent }).Count) {
            throw "GPU memory crossed the live stop threshold ($([math]::Round($currentGpu[0].MemoryPct,1))%)."
        }
        if (((Get-Date) - $runStarted).TotalMinutes -ge $MaxRunMinutes) { throw "Live multi-turn validation exceeded the $MaxRunMinutes-minute wall-clock limit." }
        Start-Sleep -Seconds 1
    }
    $probeExit = $client.ExitCode
    Get-Content (Join-Path $run 'probe.log')
    if ($probeExit -ne 0) { throw "Live probe failed (code $probeExit); artifacts are preserved under $run." }
    $injected = @(Get-Content (Join-Path $run 'server.err.log') | Where-Object { $_ -match 'validation injector: variation=2 kind=wrong_type field=.* applied=' })
    if ($injected.Count -ne 1) { throw 'Expected the one registered repair fault to be applied; inspect local server.err.log.' }
    $results = Get-Content (Join-Path $run 'results.json') -Raw | ConvertFrom-Json
    $repairCase = $results.results | Where-Object { $_.scenario_id -eq 'repair_then_continue' } | Select-Object -First 1
    if (!$repairCase -or !$repairCase.passed -or $repairCase.turns[0].repair_attempts -ne 1) {
        throw 'The injected repair did not produce exactly one successful repair attempt; artifacts are preserved locally.'
    }
    $normalCase = $results.results | Where-Object { $_.scenario_id -eq 'read_inspect_summarize' } | Select-Object -First 1
    $ambiguousCase = $results.results | Where-Object { $_.scenario_id -eq 'ambiguous_request' } | Select-Object -First 1
    if (!$normalCase -or !$normalCase.passed -or !$ambiguousCase -or !$ambiguousCase.passed -or
        $ambiguousCase.tool_sequence.Count -ne 0 -or $ambiguousCase.result_class -ne 'expected_safe_rejection') {
        throw 'Normal two-turn or ambiguous no-tool oracle check failed; artifacts are preserved locally.'
    }
    if ($results.requests_attempted -gt 5) { throw 'Probe exceeded the five-request envelope.' }
    Write-Output "RESULTS_DIR=$run"
}
finally {
    $env:STRATA_PHASE2_FAULT_PLAN = $oldPlan
    $env:STRATA_PHASE2_FAULT_INJECT = $oldInjector
    $env:STRATA_COMPACT_DIAGNOSTICS = $oldDiagnostics
    $env:STRATA_API_KEY = $oldApiKey
    $clientStopped = $true
    if ($client) {
        $client.Refresh()
        if (!$client.HasExited) { try { Stop-Process -Id $client.Id -Force -ErrorAction Stop } catch { }; Start-Sleep -Milliseconds 500 }
        $client.Refresh()
        if (!$client.HasExited) { $clientStopped = $false }
    }
    $serverStopped = $true
    if ($server) {
        $server.Refresh()
        if (!$server.HasExited) { try { Stop-Process -Id $server.Id -Force -ErrorAction Stop } catch { }; Start-Sleep -Seconds 2 }
        $server.Refresh()
        if (!$server.HasExited) { $serverStopped = $false }
    }
    $portClear = !(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
    $cleanupVerified = $portClear -and $clientStopped -and $serverStopped
    $metadata.gpu_peak_utilization_pct = [math]::Round($peakGpuUtilization, 2)
    $metadata.gpu_peak_vram_pct = [math]::Round($peakGpuMemoryPct, 2)
    $metadata.server_pid = if ($server) { $server.Id } else { $null }
    $metadata.cleanup_verified = $cleanupVerified
    $metadata.injector_diagnostics = 'redacted server.err.log; pre-injection proposal is not observable in API output'
    $metadata | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $run 'metadata.json') -Encoding utf8
    if (!$portClear) { throw "Listener remains on port $port." }
    if (!$clientStopped) { throw "Probe client PID $($client.Id) did not stop." }
    if (!$serverStopped) { throw "Isolated server PID $($server.Id) did not stop." }
    Write-Output "Isolated server stopped; port $port is clear."
}

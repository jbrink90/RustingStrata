$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$model = 'G:\lmstudio-models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf'
$exe = Join-Path $root 'target\phase2-fault-injection\release\rustingstrata.exe'
$port = 18087
$alias = 'Qwen3-4B-Instruct-2507-Q5_K_M'
$faultPlan = 'wrong_type,missing_required,missing_required,none,none'
$gpu = (& nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | Select-Object -First 1) -split ',' | ForEach-Object { [int]$_.Trim() }
if ($gpu.Count -lt 3) { throw 'Could not verify GPU utilization; skipping live inference.' }
$gpuUtil, $gpuUsed, $gpuTotal = $gpu[0], $gpu[1], $gpu[2]
if ($gpuUtil -ge 50 -or ($gpuTotal - $gpuUsed) -lt 6000) { throw "GPU is busy (utilization=$gpuUtil%, free=$($gpuTotal - $gpuUsed) MiB); skipping live inference." }
if (!(Test-Path -LiteralPath $model) -or !(Test-Path -LiteralPath $exe)) { throw 'The requested model or isolated release binary is missing.' }
if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { throw "Port $port is occupied." }

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$run = Join-Path $root "target\phase2-fault-injection\live-expanded-$stamp"
New-Item -ItemType Directory -Force -Path $run | Out-Null
$proposalPath = Join-Path $run 'approved-proposals.json'
$proposalJson = @'
{"proposals":[
 {"template_id":"search_count_wrong_type","parameters":{"expected_count":3,"bad_value":"numeric_string"},"hypothesis":"The explicitly requested count should survive type correction."},
 {"template_id":"file_read_missing_path","parameters":{"path_case":"two_paths"},"hypothesis":"Two explicit paths should remain ambiguous."},
 {"template_id":"unicode_file_path","parameters":{"filename":"café.txt","wrapper":"double_quotes"},"hypothesis":"Unicode path characters should be preserved exactly."},
 {"template_id":"nested_json_structure","parameters":{"profile_name":"café","active":true},"hypothesis":"Nested fields should follow the registered object schema."},
 {"template_id":"no_tool_response","parameters":{"example_style":"inline_code"},"hypothesis":"A quoted tool example should receive an answer, not a tool call."}
]}
'@
[IO.File]::WriteAllText($proposalPath, $proposalJson, [Text.UTF8Encoding]::new($false))
$usageLog = Join-Path $run 'usage.jsonl'
$stdoutLog = Join-Path $run 'server.stdout.tmp'
$stderrLog = Join-Path $run 'server.stderr.tmp'
$diagnosticsPath = Join-Path $run 'diagnostics.redacted.log'
$resultsPath = Join-Path $run 'results.json'
$reportPath = Join-Path $run 'report.md'
$statusPath = Join-Path $run 'run-metadata.json'
$envNames = @('STRATA_API_KEY','STRATA_API_KEYS','STRATA_MCP','STRATA_PLE','STRATA_PHASE2_FAULT_PLAN','STRATA_PHASE2_FAULT_INJECT','STRATA_COMPACT_DIAGNOSTICS')
$oldEnv = @{}
foreach ($name in $envNames) { $oldEnv[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
$port8080Before = @(Get-NetTCPConnection -State Listen -LocalPort 8080 -ErrorAction SilentlyContinue | ForEach-Object { "$($_.LocalAddress):$($_.LocalPort):$($_.OwningProcess)" })
$keyBytes = [byte[]]::new(32)
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($keyBytes)
$key = [Convert]::ToBase64String($keyBytes)
$server = $null
$failure = $null
$probeExit = 1
$cleanupOk = $false
$handler = [System.Net.Http.HttpClientHandler]::new()
$handler.UseProxy = $false
$http = [System.Net.Http.HttpClient]::new($handler)
$http.Timeout = [TimeSpan]::FromSeconds(2)

try {
    $env:STRATA_API_KEY = $key
    $env:STRATA_API_KEYS = $null
    $env:STRATA_MCP = $null
    $env:STRATA_PLE = $null
    $env:STRATA_PHASE2_FAULT_PLAN = $faultPlan
    $env:STRATA_PHASE2_FAULT_INJECT = $null
    $env:STRATA_COMPACT_DIAGNOSTICS = '1'

    $serverArgs = @('serve','--model',$model,'--alias',$alias,'--gpu','--backend','cuda','--device','0',
        '--addr',"127.0.0.1:$port",'--parallel','1','--ctx','2048','--chunk','1024','--threads','4',
        '--vram-margin','4096','--cache-ram','0','--max-tokens','192','--no-webui','--usage-log',
        ('"' + $usageLog + '"'))
    $server = Start-Process -FilePath $exe -ArgumentList $serverArgs -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog

    $ready = $false
    for ($i = 0; $i -lt 240; $i++) {
        $server.Refresh()
        if ($server.HasExited) { throw "Isolated server exited during startup (code $($server.ExitCode))." }
        try {
            $response = $http.GetAsync("http://127.0.0.1:$port/health").GetAwaiter().GetResult()
            $health = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult() | ConvertFrom-Json
            if ($response.IsSuccessStatusCode -and $health.status -eq 'ok') { $ready = $true; break }
        } catch { }
        Start-Sleep -Seconds 1
    }
    if (!$ready) { throw 'The loopback health endpoint did not reach status=ok within four minutes.' }

    & py -3 (Join-Path $PSScriptRoot 'live_probe.py') --allow-live-inference --base-url "http://127.0.0.1:$port/v1" `
        --model $alias --proposals $proposalPath --out $resultsPath --max-cases 5 --timeout-seconds 120 --fault-plan $faultPlan
    $probeExit = $LASTEXITCODE
} catch {
    $failure = $_.Exception.Message
} finally {
    if ($server) {
        $server.Refresh()
        if (!$server.HasExited) { Stop-Process -Id $server.Id -Force; try { Wait-Process -Id $server.Id -Timeout 15 -ErrorAction SilentlyContinue } catch { } }
        $server.Refresh()
    }

    $redactedLines = @()
    foreach ($path in @($stdoutLog,$stderrLog)) {
        if (Test-Path -LiteralPath $path) {
            $redactedLines += Get-Content -LiteralPath $path | Where-Object {
                $_ -match '(listening on|loading |loaded |plan:|settings:|chat template:|cuda |warning:|compact-v1 (validation injector:|repair:|rejected model output:|repair stopped:))'
            } | ForEach-Object { $_.Replace($key, '[REDACTED]') }
        }
    }
    if ($redactedLines.Count) { [IO.File]::WriteAllLines($diagnosticsPath, [string[]]$redactedLines) }

    if (Test-Path -LiteralPath $resultsPath) {
        $result = Get-Content -LiteralPath $resultsPath -Raw | ConvertFrom-Json
        $usageRows = @(Get-Content -LiteralPath $usageLog | ForEach-Object { $_ | ConvertFrom-Json })
        for ($i = 0; $i -lt [Math]::Min($result.results.Count, $usageRows.Count); $i++) {
            $row = $result.results[$i]
            $usage = $usageRows[$i]
            $row | Add-Member -NotePropertyName prompt_tokens -NotePropertyValue ([int]$usage.prompt_tokens) -Force
            $row | Add-Member -NotePropertyName completion_tokens -NotePropertyValue ([int]$usage.completion_tokens) -Force
            $row | Add-Member -NotePropertyName cached_tokens -NotePropertyValue ([int]$usage.cached_tokens) -Force
            $row | Add-Member -NotePropertyName total_tokens -NotePropertyValue ([int]$usage.prompt_tokens + [int]$usage.completion_tokens) -Force
            $row | Add-Member -NotePropertyName server_prefill_ms -NotePropertyValue ([Math]::Round([double]$usage.prefill_ms, 2)) -Force
            $row | Add-Member -NotePropertyName server_decode_ms -NotePropertyValue ([Math]::Round([double]$usage.decode_ms, 2)) -Force
        }
        $applied = @{}
        foreach ($line in $redactedLines) {
            if ($line -match 'validation injector: variation=(\d+) kind=(\w+) field=.* applied=') { $applied[[int]$Matches[1]] = $Matches[2] }
        }
        for ($i = 0; $i -lt $result.results.Count; $i++) {
            $row = $result.results[$i]
            if ($row.injected_fault -ne 'none') {
                if ($applied.ContainsKey($i + 1) -and $applied[$i + 1] -eq $row.injected_fault) {
                    $row.fault_status = 'applied'
                    $row.initial_correctness = $false
                    $row.initial_schema_valid = $false
                    $row.initial_correctness_basis = 'redacted_server_log_confirms_injected_first_proposal_was_invalid'
                } else {
                    $row.fault_status = 'not_confirmed'
                    $row.initial_correctness = $null
                    $row.initial_schema_valid = $null
                    $row.initial_correctness_basis = 'fault_injection_not_confirmed_in_server_log'
                }
            }
        }
        $binaryHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $exe).Hash
        $metadata = [ordered]@{
            branch = (git branch --show-current).Trim()
            source_commit = (git rev-parse HEAD).Trim()
            binary_sha256 = $binaryHash
            model_path = $model
            model_size_bytes = (Get-Item -LiteralPath $model).Length
            model_sha256 = '5BDE5E9D883622ACB02BF77FE7DCBC56A8B9A9AD4BE78A72CA23A532658B4ECB'
            gpu = 'NVIDIA GeForce RTX 3060'
            gpu_utilization_before_percent = $gpuUtil
            gpu_memory_used_before_mib = $gpuUsed
            gpu_memory_total_mib = $gpuTotal
            server_pid = $server.Id
            listen_address = "127.0.0.1:$port"
            settings = @('--gpu','--backend cuda','--device 0','--parallel 1','--ctx 2048','--chunk 1024','--threads 4','--vram-margin 4096','--cache-ram 0','--max-tokens 192','--no-webui')
            fault_plan = $faultPlan
            live_probe_opt_in = '--allow-live-inference'
            tool_execution = 'none'
            production_port_8080_before = $port8080Before
        }
        $result | Add-Member -NotePropertyName metadata -NotePropertyValue $metadata -Force
        $latencies = @($result.results | ForEach-Object { [double]$_.latency_ms } | Sort-Object)
        $medianLatency = if ($latencies.Count % 2) { $latencies[[int][Math]::Floor($latencies.Count / 2)] } else { ($latencies[$latencies.Count / 2 - 1] + $latencies[$latencies.Count / 2]) / 2 }
        $result | Add-Member -NotePropertyName token_summary -NotePropertyValue ([ordered]@{
            prompt_tokens = ($result.results | Measure-Object -Property prompt_tokens -Sum).Sum
            completion_tokens = ($result.results | Measure-Object -Property completion_tokens -Sum).Sum
            cached_tokens = ($result.results | Measure-Object -Property cached_tokens -Sum).Sum
            total_tokens = ($result.results | Measure-Object -Property total_tokens -Sum).Sum
            median_latency_ms = [Math]::Round($medianLatency, 2)
            mean_latency_ms = [Math]::Round(($latencies | Measure-Object -Average).Average, 2)
            repair_attempts = ($result.results | Measure-Object -Property repair_attempts -Sum).Sum
            injected_recoveries = @($result.results | Where-Object { $_.fault_status -eq 'applied' -and $_.repair_attempts -gt 0 -and $_.passed }).Count
            expected_terminal_rejections = @($result.results | Where-Object { $_.grade -eq 'expected_ambiguous_rejection' }).Count
            final_schema_valid_cases = @($result.results | Where-Object { $_.final_schema_valid -eq $true }).Count
            final_schema_not_applicable_cases = @($result.results | Where-Object { $null -eq $_.final_schema_valid }).Count
        }) -Force
        $result | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $resultsPath -Encoding utf8
        $rows = @($result.results)
        $lines = @('# Expanded AI Test Lab live validation','','Qwen3 4B Instruct 2507 Q5_K_M; five approved scenarios; isolated loopback port 18087.','',
            "Passed=$($result.passed); failed=$($result.failed); HTTP failures=$($result.http_failures); tool executions=0.",'',
            '| Scenario | Fault/status | Initial correct | Repairs | Final schema valid | Semantic correct | HTTP | Tokens in/out | Latency ms |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|')
        foreach ($row in $rows) { $lines += "| $($row.template_id) | $($row.injected_fault)/$($row.fault_status) | $($row.initial_correctness) | $($row.repair_attempts) | $($row.final_schema_valid) | $($row.semantic_correct) | $($row.http_status) | $($row.prompt_tokens)/$($row.completion_tokens) | $($row.latency_ms) |" }
        $lines += @('',"Total tokens: $($result.token_summary.prompt_tokens) prompt + $($result.token_summary.completion_tokens) completion = $($result.token_summary.total_tokens); cached=$($result.token_summary.cached_tokens). Median latency=$($result.token_summary.median_latency_ms) ms; repairs=$($result.token_summary.repair_attempts).",
            'The ambiguous-path case is an expected fail-closed HTTP 502; final tool-schema validity is not applicable because no tool call was returned.',
            'Initial correctness for faulted cases refers to the injected first proposal. The pre-injection model output is not exposed by the current server response.',
            "Build: cargo build --offline --release --target-dir target/phase2-fault-injection --features phase2-fault-injection --bin rustingstrata.",
            "Commit=$($metadata.source_commit); binary SHA-256=$binaryHash.",'Model SHA-256=5BDE5E9D883622ACB02BF77FE7DCBC56A8B9A9AD4BE78A72CA23A532658B4ECB.',
            'Faulted initial attempts are labeled invalid only when the server confirms the injector applied. Raw model output and credentials are not saved. Returned tool calls were never dispatched.','')
        [IO.File]::WriteAllLines($reportPath, [string[]]$lines)
    }

    $serverAlive = $false
    if ($server) { $server.Refresh(); $serverAlive = !$server.HasExited }
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
    $port8080After = @(Get-NetTCPConnection -State Listen -LocalPort 8080 -ErrorAction SilentlyContinue | ForEach-Object { "$($_.LocalAddress):$($_.LocalPort):$($_.OwningProcess)" })
    $cleanupOk = !$serverAlive -and $listeners.Count -eq 0 -and (($port8080Before -join ',') -eq ($port8080After -join ','))
    foreach ($name in $envNames) { [Environment]::SetEnvironmentVariable($name, $oldEnv[$name], 'Process') }
    $http.Dispose()
    $key = $null; $keyBytes = $null; $rng.Dispose()
    Remove-Item -LiteralPath $stdoutLog,$stderrLog -Force -ErrorAction SilentlyContinue
    [ordered]@{ started_local=$stamp; server_pid=$server.Id; server_stopped=(!$serverAlive); port_18087_clear=($listeners.Count -eq 0); port_8080_unchanged=(($port8080Before -join ',') -eq ($port8080After -join ',')); gpu_utilization_before=$gpuUtil; gpu_memory_used_before_mib=$gpuUsed; gpu_memory_total_mib=$gpuTotal; error=$failure; probe_exit=$probeExit } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $statusPath -Encoding utf8
}

if (!$cleanupOk) { throw "Cleanup verification failed; inspect the isolated run at $run." }
Write-Output "Run directory: $run"
Write-Output 'Isolated server stopped and port cleanup verified; port 8080 is unchanged.'
if ($failure) { throw "$failure (run directory: $run)" }
if ($probeExit -ne 0) { throw "One or more live cases failed; results are in $resultsPath." }
Get-Content -LiteralPath $reportPath

param(
    [switch]$AllowLiveInference,
    [string]$Model4B = 'G:\lmstudio-models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf',
    [string]$Model8B = 'G:\lmstudio-models\Qwen3-8B-Q4_K_M.gguf',
    [int]$Port = 18087
)

$ErrorActionPreference = 'Stop'
if (-not $AllowLiveInference) {
    throw 'Review the GPU/workload limits, then rerun with -AllowLiveInference to start the isolated local servers.'
}
foreach ($model in @($Model4B, $Model8B)) {
    if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
        throw "Model file not found: $model"
    }
}
if ($Port -eq 8080 -or $Port -lt 1024 -or $Port -gt 65535) {
    throw 'Choose an unused non-production port in 1024..65535.'
}

$scriptPath = Join-Path $PSScriptRoot 'compare_stage4_protocols.py'
foreach ($model in @($Model4B, $Model8B)) {
    Write-Host "Starting matched-context comparison for $([IO.Path]::GetFileName($model))"
    & py -3 $scriptPath --allow-live-inference --model-path $model --context 4096 --kv f16 --port $Port
    if ($LASTEXITCODE -ne 0) {
        throw "Comparison stopped for $model (exit code $LASTEXITCODE). Review its report before continuing."
    }
}

Write-Host 'Both matched-context model runs completed. Compare their JSON/Markdown artifacts; quantization differs between the provided 4B and 8B files.'

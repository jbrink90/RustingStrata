param([ValidateSet('smoke','standard','full')][string]$Preset='smoke', [string]$Model='local-agent')
$ErrorActionPreference = 'Stop'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDir
try { py -3 .\benchmark.py --preset $Preset --model $Model @args }
finally { Pop-Location }

<#
.SYNOPSIS
  Starts the Muse-Glimmer 1.5 30B llama-server on the ROCm HIP path (stock llama.cpp build + ROCm 7.x runtime).
.EXAMPLE
  .\rocm\run.ps1 -ModelsDir D:\models\Muse-Glimmer-1.5-30B-GGUF -RocmBin C:\rocm\bin -Device ROCm0 -Ctx 131072 -KV q8_0 -Vision -Draft -DraftNMax 11
#>
param(
    [string]$AtomicModel = '',
    [ValidateRange(0,1)][double]$DraftPMin = 0,
    [string]$ModelsDir = '',
    [string]$Exe = '',
    [string]$RocmBin = '',
    [string]$Device = 'ROCm0',
    [int]$Port = 8080,
    [int]$Ctx = 131072,
    [ValidateSet('q8_0', 'q4_0')][string]$KV = 'q8_0',
    [switch]$Vision,
    [switch]$Draft,
    [int]$DraftNMax = 11,
    [int]$Ubatch = 0,
    [switch]$DryRun,
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $root 'models' }
if (-not $Exe) { $Exe = Join-Path $root 'bin-rocm\llama-server.exe' }
if ($RocmBin) { $env:PATH = $RocmBin + ';' + $env:PATH }
$main = Join-Path $ModelsDir 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
if ($AtomicModel) {
    $main = $AtomicModel
    if (-not $PSBoundParameters.ContainsKey('DraftNMax')) { $DraftNMax = 4 }
}
if (-not (Test-Path $main)) { throw "Model not found: $main (pass -ModelsDir)" }
$llamaArgs = @(
    '-m', $main, '--alias', 'muse-glimmer-30b', '--host', '127.0.0.1', '--port', "$Port", '-dev', $Device, '-ngl', '99', '-fa', 'on',
    '--jinja', '-np', '1', '-c', "$Ctx", '-ctk', $KV, '-ctv', $KV, '-fit', 'off'
)
if ($Vision) { $llamaArgs += @('--mmproj', (Join-Path $ModelsDir 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf')) }
if ($Draft) {
    $llamaArgs += @('-md', (Join-Path $ModelsDir 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'),
        '--spec-type', 'draft-dflash', '--spec-draft-n-max', "$DraftNMax", '--n-gpu-layers-draft', '99')
    if ($Device -notmatch ',') { $llamaArgs += @('--spec-draft-device', $Device) }
}
if ($Draft -and $DraftPMin -gt 0) {
    $llamaArgs += @('--spec-draft-p-min', $DraftPMin.ToString([Globalization.CultureInfo]::InvariantCulture))
}
if ($Vision -and $Device -notmatch ',') { $llamaArgs += @('--mmproj-device', $Device) }
if ($Ubatch -gt 0) { $llamaArgs += @('-ub', "$Ubatch") }
if ($ExtraArgs.Count -gt 0) { $llamaArgs += $ExtraArgs }
if ($DryRun) { Write-Host ($Exe + ' ' + ($llamaArgs -join ' ')); return }
Write-Host "Launching $Exe"
& $Exe @llamaArgs

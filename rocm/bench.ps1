<#
.SYNOPSIS
  Runs llama-bench (prefill + decode) on the ROCm HIP path.
.EXAMPLE
  .\rocm\bench.ps1 -ModelsDir D:\models\Muse-Glimmer-1.5-30B-GGUF -RocmBin C:\rocm\bin -Device ROCm0
#>
param(
    [string]$ModelsDir = '',
    [string]$Exe = '',
    [string]$RocmBin = '',
    [string]$Device = 'ROCm0',
    [int]$Ubatch = 1024,
    [string]$PP = '512,2048',
    [int]$N = 128,
    [int]$R = 2,
    [string]$Output = '',
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $root 'models' }
if (-not $Exe) { $Exe = Join-Path $root 'bin-rocm\llama-bench.exe' }
if ($RocmBin) { $env:PATH = $RocmBin + ';' + $env:PATH }
$main = Join-Path $ModelsDir 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
if (-not (Test-Path $main)) { throw "Model not found: $main (pass -ModelsDir)" }
$llamaArgs = @('-m', $main, '-dev', $Device, '-ngl', '99', '-fa', 'on', '-p', $PP, '-n', "$N", '-r', "$R", '-ub', "$Ubatch")
if ($Output) { $llamaArgs += @('-o', $Output) }
if ($ExtraArgs.Count -gt 0) { $llamaArgs += $ExtraArgs }
& $Exe @llamaArgs

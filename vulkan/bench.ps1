<#
.SYNOPSIS
  Runs llama-bench (prefill + decode) on the tuned Vulkan build.
.EXAMPLE
  .\vulkan\bench.ps1 -ModelsDir D:\models\Muse-Glimmer-1.5-30B-GGUF -PP 512,2048 -N 128 -R 2 -Ubatch 512
#>
param(
    [string]$ModelsDir = '',
    [string]$Exe = '',
    [string]$Device = 'Vulkan1',
    [int]$Ubatch = 512,
    [string]$PP = '512,2048',
    [int]$N = 128,
    [int]$R = 2,
    [switch]$EnableCodegen,
    [string]$Output = '',
    [string[]]$ExtraArgs = @()
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $ModelsDir) { $ModelsDir = Join-Path $root 'models' }
if (-not $Exe) { $Exe = Join-Path $root 'bin\llama-bench.exe' }
if (-not $EnableCodegen) { $env:GGML_VK_DISABLE_CODEGEN = '1' }
$main = Join-Path $ModelsDir 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'
if (-not (Test-Path $main)) { throw "Model not found: $main (pass -ModelsDir)" }
$llamaArgs = @('-m', $main, '-dev', $Device, '-ngl', '99', '-fa', 'on', '-p', $PP, '-n', "$N", '-r', "$R", '-ub', "$Ubatch")
if ($Output) { $llamaArgs += @('-o', $Output) }
if ($ExtraArgs.Count -gt 0) { $llamaArgs += $ExtraArgs }
& $Exe @llamaArgs

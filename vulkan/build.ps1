<#
.SYNOPSIS
  Builds patched llama.cpp (Vulkan) for Windows x64 with MSVC + Ninja.

.DESCRIPTION
  Clones ggml-org/llama.cpp at the pinned base commit, applies the two patches in .\patches,
  prepares Vulkan headers + vulkan-1.lib (generated from the system vulkan-1.dll unless -VulkanSdk
  is given), configures with CMake + Ninja, builds llama-server / llama-bench / test-backend-ops
  and copies the runtime files to -OutDir.

  Requirements: Visual Studio 2022 or 2026 Build Tools (C++ workload, vswhere installed),
  CMake, Ninja, Git.
#>
param(
    [string]$SrcDir = '',
    [string]$BuildDir = '',
    [string]$OutDir = '',
    [string]$VulkanSdk = '',
    [string]$BaseCommit = 'f35cbcac1201cf73000ad5ad808ee16d8b1e87ed',
    [string]$LlamaRepo = 'https://github.com/ggml-org/llama.cpp.git',
    [string]$VulkanHeadersRepo = 'https://github.com/KhronosGroup/Vulkan-Headers.git'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $SrcDir)   { $SrcDir   = Join-Path $root 'build\llama.cpp' }
if (-not $BuildDir) { $BuildDir = Join-Path $root 'build\vk' }
if (-not $OutDir)   { $OutDir   = Join-Path $root 'bin' }
$srcFull = [System.IO.Path]::GetFullPath($SrcDir)
$buildFull = [System.IO.Path]::GetFullPath($BuildDir)
$outFull = [System.IO.Path]::GetFullPath($OutDir)
$nl = [Environment]::NewLine

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Exe @Arguments
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    if ($code -ne 0) { throw "$Exe failed with exit code $code" }
}
function Test-Native {
    param([string]$Exe, [string[]]$Arguments)
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & $Exe @Arguments *> $null
    $code = $LASTEXITCODE
    $ErrorActionPreference = $old
    return $code
}

# --- 1. Visual Studio Build Tools (vcvars64.bat) ---
$vsPath = $null
$pf86 = [Environment]::GetFolderPath('ProgramFilesX86')
$vswhere = Join-Path $pf86 'Microsoft Visual Studio\Installer\vswhere.exe'
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
}
if (-not $vsPath) {
    $cands = @(
        (Join-Path $pf86 'Microsoft Visual Studio\2022\BuildTools'),
        (Join-Path $pf86 'Microsoft Visual Studio\2022\Community'),
        (Join-Path $pf86 'Microsoft Visual Studio\18\BuildTools'),
        (Join-Path $env:ProgramFiles 'Microsoft Visual Studio\2022\Community')
    )
    foreach ($c in $cands) { if (Test-Path (Join-Path $c 'VC\Auxiliary\Build\vcvars64.bat')) { $vsPath = $c; break } }
}
$vcvars = $null
if ($vsPath) { $vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat' }
if (-not $vcvars -or -not (Test-Path $vcvars)) {
    throw 'vcvars64.bat not found. Install Visual Studio 2022/2026 Build Tools with the C++ workload.'
}
Write-Host "vcvars: $vcvars"

# --- 2. llama.cpp source at the pinned commit + patches ---
New-Item -ItemType Directory -Force -Path $srcFull | Out-Null
if (-not (Test-Path (Join-Path $srcFull '.git'))) {
    Write-Host "Cloning $LlamaRepo at $BaseCommit ..."
    Invoke-Native 'git' @('init', '-q', $srcFull)
    Invoke-Native 'git' @('-C', $srcFull, 'remote', 'add', 'origin', $LlamaRepo)
    Invoke-Native 'git' @('-C', $srcFull, 'fetch', '--depth', '1', 'origin', $BaseCommit)
    Invoke-Native 'git' @('-C', $srcFull, 'checkout', '-q', 'FETCH_HEAD')
} else {
    Write-Host "Using existing source tree: $srcFull"
}
$patches = Get-ChildItem -Path (Join-Path $PSScriptRoot 'patches') -Filter '*.patch' | Sort-Object Name
foreach ($p in $patches) {
    $chk = Test-Native 'git' @('-C', $srcFull, 'apply', '--reverse', '--check', $p.FullName)
    if ($chk -eq 0) { Write-Host "Already applied: $($p.Name)"; continue }
    Write-Host "Applying $($p.Name) ..."
    Invoke-Native 'git' @('-C', $srcFull, 'apply', $p.FullName)
}

# --- 3. Vulkan headers + import library ---
$sdkRoot = Join-Path (Split-Path -Parent $buildFull) 'sdk'
$vulkanInc = $null
$vulkanLib = $null
if ($VulkanSdk) {
    if (Test-Path (Join-Path $VulkanSdk 'Include\vulkan\vulkan.h')) { $vulkanInc = Join-Path $VulkanSdk 'Include' }
    elseif (Test-Path (Join-Path $VulkanSdk 'include\vulkan\vulkan.h')) { $vulkanInc = Join-Path $VulkanSdk 'include' }
    if (Test-Path (Join-Path $VulkanSdk 'Lib\vulkan-1.lib')) { $vulkanLib = Join-Path $VulkanSdk 'Lib\vulkan-1.lib' }
    elseif (Test-Path (Join-Path $VulkanSdk 'lib\vulkan-1.lib')) { $vulkanLib = Join-Path $VulkanSdk 'lib\vulkan-1.lib' }
}
if (-not $vulkanInc -or -not $vulkanLib) {
    $vh = Join-Path $sdkRoot 'Vulkan-Headers'
    if (-not (Test-Path (Join-Path $vh 'include\vulkan\vulkan.h'))) {
        New-Item -ItemType Directory -Force -Path $sdkRoot | Out-Null
        Invoke-Native 'git' @('clone', '--depth', '1', $VulkanHeadersRepo, $vh)
    }
    $vulkanInc = Join-Path $vh 'include'
    $libDir = Join-Path $sdkRoot 'lib'
    New-Item -ItemType Directory -Force -Path $libDir | Out-Null
    $vulkanLib = Join-Path $libDir 'vulkan-1.lib'
    if (-not (Test-Path $vulkanLib)) {
        $sysDll = Join-Path $env:SystemRoot 'System32\vulkan-1.dll'
        if (-not (Test-Path $sysDll)) { throw "No Vulkan SDK given and $sysDll not found. Install a Vulkan driver or pass -VulkanSdk." }
        $exp = Join-Path $sdkRoot 'vulkan-1.exports.txt'
        $def = Join-Path $sdkRoot 'vulkan-1.def'
        $b1 = Join-Path $sdkRoot 'dump_exports.bat'
        $l1 = @('@echo off', ('call "' + $vcvars + '" >nul'), ('dumpbin /exports "' + $sysDll + '" > "' + $exp + '"'))
        [System.IO.File]::WriteAllText($b1, ($l1 -join $nl) + $nl)
        & cmd.exe /c ('"' + $b1 + '"')
        if (-not (Test-Path $exp)) { throw 'dumpbin did not produce an exports list' }
        $names = New-Object System.Collections.Generic.List[string]
        foreach ($ln in [System.IO.File]::ReadAllLines($exp)) {
            if ($ln -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(vk\w+)\s*$') { $names.Add($Matches[1]) }
        }
        if ($names.Count -lt 10) { throw "Failed to parse exports from $sysDll" }
        $sb = New-Object System.Text.StringBuilder
        [void]$sb.AppendLine('LIBRARY vulkan-1.dll')
        [void]$sb.AppendLine('EXPORTS')
        foreach ($n in $names) { [void]$sb.AppendLine('  ' + $n) }
        [System.IO.File]::WriteAllText($def, $sb.ToString())
        $b2 = Join-Path $sdkRoot 'make_import_lib.bat'
        $l2 = @('@echo off', ('call "' + $vcvars + '" >nul'), ('lib /nologo /def:"' + $def + '" /machine:x64 /out:"' + $vulkanLib + '"'))
        [System.IO.File]::WriteAllText($b2, ($l2 -join $nl) + $nl)
        & cmd.exe /c ('"' + $b2 + '"')
        if (-not (Test-Path $vulkanLib)) { throw 'lib.exe did not produce vulkan-1.lib' }
    }
}

# --- 4. Configure + build ---
New-Item -ItemType Directory -Force -Path $buildFull | Out-Null
$cfgBat = Join-Path $sdkRoot 'configure_vulkan.bat'
$cfgCmd = 'cmake -S "' + $srcFull + '" -B "' + $buildFull + '" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DVulkan_INCLUDE_DIR="' + $vulkanInc + '" -DVulkan_LIBRARY="' + $vulkanLib + '" -DCMAKE_CXX_FLAGS=/utf-8'
[System.IO.File]::WriteAllText($cfgBat, (@('@echo off', ('call "' + $vcvars + '" >nul'), $cfgCmd) -join $nl) + $nl)
Write-Host 'Configuring CMake (Ninja, Release, Vulkan)...'
& cmd.exe /c ('"' + $cfgBat + '"')
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }
$bldBat = Join-Path $sdkRoot 'build_vulkan.bat'
$bldCmd = 'cmake --build "' + $buildFull + '" --config Release --target llama-server llama-bench test-backend-ops'
[System.IO.File]::WriteAllText($bldBat, (@('@echo off', ('call "' + $vcvars + '" >nul'), $bldCmd) -join $nl) + $nl)
Write-Host 'Building llama-server, llama-bench, test-backend-ops ...'
& cmd.exe /c ('"' + $bldBat + '"')
if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }

# --- 5. Copy runtime files ---
$files = @('llama-server.exe', 'llama-bench.exe', 'test-backend-ops.exe', 'ggml-base.dll', 'ggml-cpu.dll',
           'ggml-vulkan.dll', 'ggml.dll', 'llama-bench-impl.dll', 'llama-common.dll', 'llama-server-impl.dll',
           'llama.dll', 'mtmd.dll')
$binSrc = Join-Path $buildFull 'bin'
New-Item -ItemType Directory -Force -Path $outFull | Out-Null
$copied = 0
foreach ($f in $files) {
    $p = Join-Path $binSrc $f
    if (Test-Path $p) { Copy-Item -LiteralPath $p -Destination (Join-Path $outFull $f) -Force; $copied++ }
    else { Write-Warning "missing build output: $f" }
}
Write-Host "Copied $copied files to $outFull"
Write-Host 'Done. Run: .\vulkan\bench.ps1 -ModelsDir <dir>   or   .\vulkan\run.ps1 -ModelsDir <dir>'

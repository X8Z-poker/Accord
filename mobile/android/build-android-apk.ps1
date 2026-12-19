<#
.SYNOPSIS
    Stages arm64-v8a native binaries and builds the Accord Worker Android APK.

.EXAMPLE
    .\build-android-apk.ps1 `
        -AccordBin ..\..\dist\android-arm64\accord `
        -EngineBin ..\..\dist\android-arm64\accord-engine-llamacpp `
        -EngineName accord-engine-llamacpp `
        -BuildType debug `
        -OutputApk .\dist\accord-debug.apk
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$AccordBin,

    [Parameter(Mandatory = $true)]
    [string]$EngineBin,

    [string]$EngineName = "accord-engine-llamacpp",
    [string]$AppId = "com.pokanymous.accord",

    [ValidateSet("debug", "release")]
    [string]$BuildType = "debug",

    [string]$OutputApk = "",
    [string]$GradleCmd = "",
    [string]$AndroidSdkRoot = "",
    [string]$ExtraLibsDir = "",
    [string[]]$ExcludeExtraLibs = @()
)

$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path -LiteralPath $AccordBin -PathType Leaf)) {
    throw "Accord binary not found: $AccordBin"
}
if (-not (Test-Path -LiteralPath $EngineBin -PathType Leaf)) {
    throw "Engine binary not found: $EngineBin"
}
$forbiddenPluginSuffixes = @(".so", ".dll", ".dylib", ".pdb", ".d")
$engineNameLower = $EngineName.ToLowerInvariant()
$hasForbiddenSuffix = $false
foreach ($suffix in $forbiddenPluginSuffixes) {
    if ($engineNameLower.EndsWith($suffix)) {
        $hasForbiddenSuffix = $true
        break
    }
}
if (($EngineName -notmatch '^accord-engine-[A-Za-z0-9._-]+$') -or $hasForbiddenSuffix) {
    throw "Invalid EngineName '$EngineName': must match ^accord-engine-[A-Za-z0-9._-]+$ and not end with .so, .dll, .dylib, .pdb, or .d"
}

if ($AndroidSdkRoot) {
    $resolvedSdk = (Resolve-Path -LiteralPath $AndroidSdkRoot).Path
    $env:ANDROID_HOME = $resolvedSdk
    $env:ANDROID_SDK_ROOT = $resolvedSdk
}

if ($ExtraLibsDir -and -not (Test-Path -LiteralPath $ExtraLibsDir -PathType Container)) {
    throw "ExtraLibsDir directory not found: $ExtraLibsDir"
}

$jniDir = Join-Path $scriptDir "app\src\main\jniLibs\arm64-v8a"
New-Item -ItemType Directory -Force -Path $jniDir | Out-Null

# Remove stale .so files before staging so switching between static and dynamic builds never leaks libraries.
Get-ChildItem -LiteralPath $jniDir -Filter "*.so" -File -ErrorAction SilentlyContinue |
    Remove-Item -Force

$stagedAccord = Join-Path $jniDir "libaccord.so"
$stagedEngine = Join-Path $jniDir "libaccord_engine.so"

Copy-Item -LiteralPath $AccordBin -Destination $stagedAccord -Force
Copy-Item -LiteralPath $EngineBin -Destination $stagedEngine -Force

Write-Host "[stage] $stagedAccord ($((Get-Item -LiteralPath $stagedAccord).Length) bytes)"
Write-Host "[stage] $stagedEngine ($((Get-Item -LiteralPath $stagedEngine).Length) bytes)"

if ($ExtraLibsDir) {
    $excludedSet = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    [void]$excludedSet.Add("libaccord.so")
    [void]$excludedSet.Add("libaccord_engine.so")
    foreach ($entry in $ExcludeExtraLibs) {
        if ($entry) {
            $trimmed = $entry.Trim()
            if ($trimmed) {
                [void]$excludedSet.Add([System.IO.Path]::GetFileName($trimmed))
            }
        }
    }

    $extraSoFiles = Get-ChildItem -LiteralPath $ExtraLibsDir -Filter "*.so" -File |
        Sort-Object Name
    foreach ($so in $extraSoFiles) {
        if ($excludedSet.Contains($so.Name)) {
            continue
        }
        $dst = Join-Path $jniDir $so.Name
        Copy-Item -LiteralPath $so.FullName -Destination $dst -Force
        Write-Host "[stage] $dst ($((Get-Item -LiteralPath $dst).Length) bytes)"
    }
}

if (-not $GradleCmd) {
    $gradlew = Join-Path $scriptDir "gradlew.bat"
    if (Test-Path -LiteralPath $gradlew -PathType Leaf) {
        $GradleCmd = $gradlew
    } else {
        $found = Get-Command gradle -ErrorAction SilentlyContinue
        if ($found) {
            $GradleCmd = $found.Source
        } else {
            throw "Gradle not found. Install Gradle 8.11+ or pass -GradleCmd <path>."
        }
    }
}

$gradleTask = if ($BuildType -eq "release") { ":app:assembleRelease" } else { ":app:assembleDebug" }
$gradleArgs = @(
    $gradleTask,
    "-PaccordEngineName=$EngineName",
    "-PaccordAppId=$AppId",
    "--no-daemon"
)

# Remove prior APK output for this buildType so AGP zipflinger does not retain
# dead padding when swapping to a smaller native engine binary.
$apkDir = Join-Path $scriptDir "app\build\outputs\apk\$BuildType"
if (Test-Path -LiteralPath $apkDir) {
    Remove-Item -LiteralPath $apkDir -Recurse -Force
}

Push-Location $scriptDir
try {
    Write-Host "[gradle] $GradleCmd $($gradleArgs -join ' ')"
    & $GradleCmd @gradleArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Gradle build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$apkDir = Join-Path $scriptDir "app\build\outputs\apk\$BuildType"
$builtApk = Get-ChildItem -LiteralPath $apkDir -Filter "*.apk" -File |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if (-not $builtApk) {
    throw "No APK found under $apkDir"
}

if ($OutputApk) {
    $outFull = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputApk)
    $outParent = Split-Path -Parent $outFull
    if ($outParent) {
        New-Item -ItemType Directory -Force -Path $outParent | Out-Null
    }
    Copy-Item -LiteralPath $builtApk.FullName -Destination $outFull -Force
    Write-Host "[ok] APK copied to $outFull ($((Get-Item -LiteralPath $outFull).Length) bytes)"
} else {
    Write-Host "[ok] APK built at $($builtApk.FullName) ($($builtApk.Length) bytes)"
}

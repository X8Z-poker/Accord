<#
.SYNOPSIS
    One-command build & optional plugin bootstrap for Accord (Windows).
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$PluginChoice = ''
$PluginRepo = if ($env:ACCORD_PLUGIN_REPO) { $env:ACCORD_PLUGIN_REPO } else { '' }
$PluginRef = if ($env:ACCORD_PLUGIN_REF) { $env:ACCORD_PLUGIN_REF } else { '' }
$PluginDir = ''
$OutDir = ''
$AccordOnly = $false
$InstallRust = $false
$CleanToolchain = $false
$Yes = $false
$ShowHelp = $false

function Show-Usage {
    Write-Host @"
Usage: ./scripts/bootstrap.ps1 [options]

By default, builds only Accord (accord.exe, MIT license) into .\dist\.
Pass --plugin <name>, --plugin-repo <url>, or --plugin-dir <path> to fetch or
build an external ACRD engine plugin as well.

Options:
  --plugin <name>        Explicit MIT plugin preset: llamacpp | strata
                           llamacpp -> https://github.com/X8Z-poker/accord-engine-llamacpp.git
                           strata   -> https://github.com/X8Z-poker/accord-engine-strata.git
  --plugin-repo <url>    External plugin Git URL (or env ACCORD_PLUGIN_REPO)
  --plugin-ref <ref>     Optional branch/tag/commit for the plugin repo
  --plugin-dir <path>    Use an existing local plugin checkout (offline)
  --out-dir <path>       Output directory (default: .\dist)
  --accord-only          Build only Accord (accord.exe), skip external plugin (default)
  --install-rust         Download isolated Rust into .\.accord-toolchain without prompting
  --clean-toolchain      Remove .\.accord-toolchain after build finishes
  --yes                  Accept prompts non-interactively
  -h, --help             Show this help
"@
}

$i = 0
while ($i -lt $args.Count) {
    $raw = [string]$args[$i]
    if (-not $raw.StartsWith('-')) {
        throw "Unknown argument: $raw (use --help for usage)"
    }
    $norm = $raw.TrimStart('-').ToLowerInvariant().Replace('_', '-')
    switch ($norm) {
        'plugin'      { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin' }; $PluginChoice = ([string]$args[$i]).Trim().ToLowerInvariant() }
        'plugin-repo' { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin-repo' }; $PluginRepo = [string]$args[$i] }
        'pluginrepo'  { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin-repo' }; $PluginRepo = [string]$args[$i] }
        'plugin-ref'  { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin-ref' }; $PluginRef = [string]$args[$i] }
        'pluginref'   { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin-ref' }; $PluginRef = [string]$args[$i] }
        'plugin-dir'  { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin-dir' }; $PluginDir = [string]$args[$i] }
        'plugindir'   { $i++; if ($i -ge $args.Count) { throw 'Missing value for --plugin-dir' }; $PluginDir = [string]$args[$i] }
        'out-dir'     { $i++; if ($i -ge $args.Count) { throw 'Missing value for --out-dir' }; $OutDir = [string]$args[$i] }
        'outdir'      { $i++; if ($i -ge $args.Count) { throw 'Missing value for --out-dir' }; $OutDir = [string]$args[$i] }
        'accord-only' { $AccordOnly = $true }
        'accordonly'  { $AccordOnly = $true }
        'install-rust' { $InstallRust = $true }
        'installrust'  { $InstallRust = $true }
        'clean-toolchain' { $CleanToolchain = $true }
        'cleantoolchain'  { $CleanToolchain = $true }
        'yes' { $Yes = $true }
        'accept-plugin-license' { $Yes = $true }
        'h'    { $ShowHelp = $true }
        'help' { $ShowHelp = $true }
        default { throw "Unknown option: $raw (use --help for usage)" }
    }
    $i++
}

if ($ShowHelp) {
    Show-Usage
    exit 0
}

if ($PluginChoice) {
    switch ($PluginChoice) {
        'llamacpp' {
            $PluginRepo = 'https://github.com/X8Z-poker/accord-engine-llamacpp.git'
            $PluginName = 'accord-engine-llamacpp'
        }
        'strata' {
            $PluginRepo = 'https://github.com/X8Z-poker/accord-engine-strata.git'
            $PluginName = 'accord-engine-strata'
        }
        default { throw "Unknown --plugin preset '$PluginChoice' (expected: llamacpp, strata)" }
    }
} else {
    $PluginName = ''
}

$BuildPlugin = (-not $AccordOnly) -and (($PluginRepo -ne '') -or ($PluginDir -ne ''))

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot 'dist'
} elseif (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $OutDir))
}
$ToolchainDir = Join-Path $RepoRoot '.accord-toolchain'

function Confirm-Action([string]$Prompt) {
    if ($Yes) { return $true }
    $ans = Read-Host "$Prompt [y/N]"
    return ($ans -match '^(?i)y(es)?$')
}

function Ensure-Cargo {
    if (Get-Command cargo -ErrorAction SilentlyContinue) {
        return
    }
    $localCargoBin = Join-Path $ToolchainDir 'cargo\bin'
    if (Test-Path (Join-Path $localCargoBin 'cargo.exe')) {
        $env:RUSTUP_HOME = Join-Path $ToolchainDir 'rustup'
        $env:CARGO_HOME = Join-Path $ToolchainDir 'cargo'
        $env:PATH = "$localCargoBin;$env:PATH"
        return
    }
    $userCargoBin = Join-Path $env:USERPROFILE '.cargo\bin'
    if (Test-Path (Join-Path $userCargoBin 'cargo.exe')) {
        $env:PATH = "$userCargoBin;$env:PATH"
        return
    }

    Write-Host ''
    Write-Host 'Rust (cargo) was not found on PATH.' -ForegroundColor Yellow
    Write-Host "An isolated temporary toolchain can be installed into: $ToolchainDir"
    Write-Host 'It will NOT modify your Windows PATH or registry, and you can delete the folder anytime.'
    if (-not $InstallRust) {
        if (-not (Confirm-Action 'Download isolated Rust toolchain via official rustup-init.exe?')) {
            throw 'Rust toolchain is required to build from source (https://rustup.rs/).'
        }
    }

    New-Item -ItemType Directory -Force -Path $ToolchainDir | Out-Null
    $rustupInit = Join-Path $ToolchainDir 'rustup-init.exe'
    $rustupUrl = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'https://win.rustup.rs/aarch64' } else { 'https://win.rustup.rs/x86_64' }
    Write-Host "Downloading official rustup-init.exe ($rustupUrl)..."
    Invoke-WebRequest -Uri $rustupUrl -OutFile $rustupInit -UseBasicParsing

    $env:RUSTUP_HOME = Join-Path $ToolchainDir 'rustup'
    $env:CARGO_HOME = Join-Path $ToolchainDir 'cargo'
    & $rustupInit -y --no-modify-path --profile minimal --default-toolchain stable
    if ($LASTEXITCODE -ne 0) {
        throw "rustup-init.exe failed with exit code $LASTEXITCODE"
    }
    $env:PATH = "$localCargoBin;$env:PATH"
}

Ensure-Cargo
Write-Host ("Using cargo: " + (& cargo --version)) -ForegroundColor Cyan

# Avoid inherited sccache wrappers breaking local builds
$env:RUSTC_WRAPPER = ''

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Resolve-CargoTargetDir([string]$WorkDir) {
    $raw = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { '' }
    if (-not $raw) {
        return (Join-Path $WorkDir 'target')
    }
    if ([System.IO.Path]::IsPathRooted($raw)) {
        return $raw
    }
    return [System.IO.Path]::GetFullPath((Join-Path $WorkDir $raw))
}

$TotalSteps = if ($BuildPlugin) { 2 } else { 1 }
Write-Host ''
Write-Host "==> [1/$TotalSteps] Building Accord (accord.exe, MIT)..." -ForegroundColor Green
Push-Location $RepoRoot
try {
    & cargo build --release --locked --bin accord
    if ($LASTEXITCODE -ne 0) { throw "Accord build failed (exit $LASTEXITCODE)" }
    $targetDir = Resolve-CargoTargetDir $RepoRoot
    Copy-Item -Force (Join-Path $targetDir 'release\accord.exe') (Join-Path $OutDir 'accord.exe')
} finally {
    Pop-Location
}

if ($BuildPlugin) {
    $sourceLabel = if ($PluginDir) { (Resolve-Path $PluginDir).Path } else { $PluginRepo }
    if (-not $PluginName) {
        $leaf = ($sourceLabel.TrimEnd('/', '\') -split '[/\\]')[-1]
        if ($leaf.EndsWith('.git')) { $leaf = $leaf.Substring(0, $leaf.Length - 4) }
        $PluginName = $leaf
    }
    if (-not $PluginName -or $PluginName -notmatch '^[A-Za-z0-9._-]+$') {
        throw "Could not derive a safe plugin name from '$sourceLabel'."
    }
    $PluginSrcDir = Join-Path $RepoRoot "plugins_src\$PluginName"

    Write-Host ''
    Write-Host "==> [2/2] External Engine Plugin ($PluginName)" -ForegroundColor Green
    Write-Host "  Source  : $sourceLabel"
    Write-Host '  License : Separate repository (review its LICENSE before distributing)'

    if (Confirm-Action "Fetch/prepare this external plugin into $PluginSrcDir?") {
        $buildDir = ''
        if ($PluginDir) {
            $buildDir = (Resolve-Path $PluginDir).Path
        } else {
            if ($PluginRepo -match '/OWNER/') {
                throw 'Plugin repo URL is still a placeholder. Pass --plugin <llamacpp|strata> or --plugin-repo <git-url>.'
            }
            if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
                throw 'git was not found on PATH. Install Git (https://git-scm.com/) or pass --plugin-dir <local-path>.'
            }
            if (Test-Path (Join-Path $PluginSrcDir '.git')) {
                Write-Host "Updating existing checkout in $PluginSrcDir..."
                if ($PluginRef) {
                    & git -C $PluginSrcDir fetch --depth 1 origin $PluginRef
                    if ($LASTEXITCODE -ne 0) {
                        & git -C $PluginSrcDir fetch origin
                    }
                    if ($LASTEXITCODE -ne 0) { throw "git fetch failed (exit $LASTEXITCODE)" }
                    & git -C $PluginSrcDir checkout --detach $PluginRef
                } else {
                    & git -C $PluginSrcDir fetch --depth 1 origin
                    if ($LASTEXITCODE -ne 0) { throw "git fetch failed (exit $LASTEXITCODE)" }
                    & git -C $PluginSrcDir pull --ff-only
                }
            } else {
                New-Item -ItemType Directory -Force -Path (Split-Path $PluginSrcDir -Parent) | Out-Null
                if ($PluginRef) {
                    & git clone --depth 1 --branch $PluginRef $PluginRepo $PluginSrcDir
                    if ($LASTEXITCODE -ne 0) {
                        if (Test-Path $PluginSrcDir) { Remove-Item -Recurse -Force $PluginSrcDir }
                        & git clone $PluginRepo $PluginSrcDir
                        if ($LASTEXITCODE -ne 0) { throw "git clone failed (exit $LASTEXITCODE)" }
                        & git -C $PluginSrcDir checkout --detach $PluginRef
                    }
                } else {
                    & git clone --depth 1 $PluginRepo $PluginSrcDir
                }
            }
            if ($LASTEXITCODE -ne 0) { throw "git operation failed (exit $LASTEXITCODE)" }
            $buildDir = $PluginSrcDir
        }

        if (Test-Path (Join-Path $buildDir 'Cargo.toml')) {
            # Run cargo from inside the plugin repo so its `.cargo/config.toml` applies.
            Push-Location $buildDir
            try {
                & cargo build --release --locked --bin $PluginName
                if ($LASTEXITCODE -ne 0) { throw "Plugin build failed (exit $LASTEXITCODE)" }

                $targetDir = Resolve-CargoTargetDir $buildDir
                Copy-Item -Force (Join-Path $targetDir "release\$PluginName.exe") (Join-Path $OutDir "$PluginName.exe")
                foreach ($doc in @('LICENSE', 'LICENSE.md', 'NOTICE', 'ACCORD_PLUGIN_README.md', 'ACCORD_PLUGIN_README.ja.md')) {
                    $src = Join-Path $buildDir $doc
                    if (Test-Path $src) {
                        Copy-Item -Force $src (Join-Path $OutDir "${PluginName}_$doc")
                    }
                }
            } finally {
                Pop-Location
            }
        } else {
            Write-Host "Plugin repository is ready at: $buildDir" -ForegroundColor Cyan
            Write-Host 'This plugin does not use Cargo. Follow its build instructions (e.g. ACCORD_PLUGIN_README.md or README.md) and register the built binary with:'
            Write-Host "  $(Join-Path $OutDir 'accord.exe') plugin add <path-to-$PluginName.exe>"
        }
    } else {
        Write-Host 'Skipped external plugin step.' -ForegroundColor Yellow
    }
}

if ($CleanToolchain -and (Test-Path $ToolchainDir)) {
    Write-Host "Removing temporary toolchain $ToolchainDir..."
    Remove-Item -Recurse -Force $ToolchainDir
}

Write-Host ''
Write-Host '==> Verification' -ForegroundColor Cyan
$accordBin = Join-Path $OutDir 'accord.exe'
& $accordBin --version
try {
    & $accordBin doctor
    if ($LASTEXITCODE -ne 0) {
        Write-Host "(accord doctor exited with code $LASTEXITCODE; continuing)" -ForegroundColor Yellow
        $global:LASTEXITCODE = 0
    }
} catch {
    Write-Host "(accord doctor failed: $($_.Exception.Message); continuing)" -ForegroundColor Yellow
    $global:LASTEXITCODE = 0
}

Write-Host ''
Write-Host "Ready! Accord binary is in: $OutDir" -ForegroundColor Green
if (-not $BuildPlugin) {
    Write-Host 'To add an MIT-licensed inference engine plugin, install a release or pass --plugin:'
    Write-Host '  - accord-engine-llamacpp : https://github.com/X8Z-poker/accord-engine-llamacpp'
    Write-Host '  - accord-engine-strata   : https://github.com/X8Z-poker/accord-engine-strata'
    Write-Host "Then register it with: $accordBin plugin add <path-to-plugin>"
}
Write-Host "Next steps: $accordBin setup   # GPU Host: $accordBin link open | CPU worker: $accordBin link into <HOST_IP>:30551 <PAIRCODE>"

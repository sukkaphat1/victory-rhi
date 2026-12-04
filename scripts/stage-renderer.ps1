# Build an isolated candidate from an exact committed revision.
# Never launches the title, modifies an existing launcher, or copies game files.
param(
    [string]$Cargo = 'cargo',
    [string]$BuildRoot = (Join-Path $env:LOCALAPPDATA 'victory-candidate-builds'),
    [string]$Revision = 'HEAD'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path -LiteralPath $csc -PathType Leaf)) { throw 'Windows x64 C# compiler not found' }
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue' # Cargo writes normal progress to stderr.
    try {
        & $Program @Arguments
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $oldPreference }
    if ($code -ne 0) { throw "Command failed: $Program (exit $code)" }
}
Push-Location $repo
try {
    $commit = (& git rev-parse --verify "$Revision^{commit}").Trim()
    if ($LASTEXITCODE -ne 0 -or $commit -notmatch '^[0-9a-f]{40}$') { throw 'Invalid revision' }
    # A fresh source tree outside this checkout prevents untracked user
    # files, local configs and in-progress source from entering the package.
    $root = [IO.Path]::GetFullPath($BuildRoot)
    $repoFull = [IO.Path]::GetFullPath($repo).TrimEnd('\')
    if ($root -eq $repoFull -or $root.StartsWith("$repoFull\", [StringComparison]::OrdinalIgnoreCase)) {
        throw 'BuildRoot must be outside the source checkout'
    }
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    # Refuse a build root below another git checkout: the archive must be
    # checked by the non-git asset-policy walk, not the parent index.
    Push-Location $root
    try {
        $oldPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & git rev-parse --is-inside-work-tree 2>$null | Out-Null
            $inside = $LASTEXITCODE -eq 0
        } finally { $ErrorActionPreference = $oldPreference }
        if ($inside) { throw 'BuildRoot is inside a git checkout' }
    } finally { Pop-Location }
    $stage = Join-Path $root ("candidate-" + $commit)
    if (Test-Path -LiteralPath $stage) { throw "Candidate already exists: $stage" }
    New-Item -ItemType Directory -Path $stage | Out-Null
    $sourceZip = Join-Path $stage 'source.zip'
    Invoke-Checked git @('archive','--format=zip',"--output=$sourceZip",$commit)
    $source = Join-Path $stage 'source'
    Expand-Archive -LiteralPath $sourceZip -DestinationPath $source
    $target = Join-Path $stage 'build'
    $package = Join-Path $stage 'package'
    New-Item -ItemType Directory -Path $package | Out-Null
    $oldFlags = $env:CARGO_ENCODED_RUSTFLAGS
    $oldPlain = $env:RUSTFLAGS
    $oldTarget = $env:CARGO_TARGET_DIR
    Push-Location $source
    try {
        $env:CARGO_TARGET_DIR = $target
        # Encode individual arguments so source paths containing spaces
        # remain a single rustc argument.
        $env:CARGO_ENCODED_RUSTFLAGS = @("--remap-path-prefix=$source=.", "--remap-path-prefix=$env:USERPROFILE=~") -join [char]31
        Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
        Invoke-Checked $Cargo @('run','--offline','--locked','-p','xtask','--','policy')
        Invoke-Checked $Cargo @('build','--offline','--locked','--release','-p','victory','--target','x86_64-pc-windows-msvc')
        Invoke-Checked $Cargo @('build','--offline','--locked','--profile','diag','-p','victory','--features','diagnostics','--target','x86_64-pc-windows-msvc')
        Invoke-Checked $csc @('-nologo','-target:winexe','-platform:x64','-optimize+',"-out:$package\Foxhound.exe",'-r:System.dll','-r:System.Drawing.dll','-r:System.Windows.Forms.dll',(Join-Path $source 'launcher\Launcher.cs'))
        Copy-Item -LiteralPath (Join-Path $target 'x86_64-pc-windows-msvc\release\victory.exe') -Destination (Join-Path $package 'victory.exe')
        Copy-Item -LiteralPath (Join-Path $target 'x86_64-pc-windows-msvc\diag\victory.exe') -Destination (Join-Path $package 'victory-diag.exe')
        Copy-Item -LiteralPath (Join-Path $source 'launcher\README.txt'),(Join-Path $source 'LICENSE'),(Join-Path $source 'scripts\virtual_texture_benchmark.py'),(Join-Path $source 'scripts\verify-renderer-package.ps1'),$sourceZip -Destination $package
        $cargoVersion = (& $Cargo --version).Trim()
        if ($LASTEXITCODE -ne 0) { throw 'Could not identify Cargo version' }
        $manifest = [ordered]@{
            schema = 1
            revision = $commit
            target = 'x86_64-pc-windows-msvc'
            cargo = $cargoVersion
            toolchain = (Get-Content -LiteralPath (Join-Path $source 'rust-toolchain.toml') -Raw).Trim()
            lock_sha256 = (Get-FileHash -LiteralPath (Join-Path $source 'Cargo.lock') -Algorithm SHA256).Hash
            status = 'cpu-build-candidate-not-native-validated'
            files = @(Get-ChildItem -LiteralPath $package -File | Sort-Object Name | ForEach-Object {
                [ordered]@{ name = $_.Name; bytes = $_.Length; sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash }
            })
        }
        $manifest | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $package 'manifest.json') -Encoding UTF8
        Invoke-Checked powershell.exe @('-NoProfile','-ExecutionPolicy','Bypass','-File',(Join-Path $package 'verify-renderer-package.ps1'),'-Package',$package)
        Compress-Archive -Path (Join-Path $package '*') -DestinationPath (Join-Path $stage 'candidate.zip')
        "Staged verified candidate: $package"
    } finally {
        Pop-Location
        $env:CARGO_ENCODED_RUSTFLAGS = $oldFlags
        $env:RUSTFLAGS = $oldPlain
        $env:CARGO_TARGET_DIR = $oldTarget
    }
} finally { Pop-Location }

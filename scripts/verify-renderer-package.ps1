# Offline package integrity verification only. No executable is launched.
param([string]$Package = $PSScriptRoot)
$ErrorActionPreference = 'Stop'
$manifestPath = Join-Path $Package 'manifest.json'
$m = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($m.schema -ne 1 -or $m.revision -notmatch '^[0-9a-f]{40}$' -or
    $m.target -ne 'x86_64-pc-windows-msvc' -or $m.lock_sha256 -notmatch '^[0-9a-fA-F]{64}$' -or
    $m.status -ne 'cpu-build-candidate-not-native-validated') { throw 'Invalid candidate manifest' }
$expected = @('Foxhound.exe','victory.exe','victory-diag.exe','README.txt','LICENSE','source.zip','virtual_texture_benchmark.py','verify-renderer-package.ps1')
$names = @($m.files | ForEach-Object { $_.name })
if ($names.Count -ne $expected.Count -or @($names | Sort-Object -Unique).Count -ne $expected.Count -or
    @($expected | Where-Object { $_ -notin $names }).Count -ne 0) { throw 'Unexpected or missing manifest entries' }
$actual = @(Get-ChildItem -LiteralPath $Package -Force)
if ($actual.Count -ne ($expected.Count + 1) -or @($actual | Where-Object {
    $_.PSIsContainer -or ($_.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
    $_.Name -notin ($expected + 'manifest.json')
}).Count -ne 0) { throw 'Unexpected package contents' }
foreach ($f in $m.files) {
    if ($f.sha256 -notmatch '^[0-9a-fA-F]{64}$' -or $f.bytes -le 0) { throw "Invalid hash or size: $($f.name)" }
    $path = Join-Path $Package $f.name
    $item = Get-Item -LiteralPath $path
    if ($item.Length -ne $f.bytes -or (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $f.sha256) {
        throw "Integrity failure: $($f.name)"
    }
}
# Verify the archived lockfile corresponds to the manifest, without
# unpacking an arbitrary archive into a directory.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead((Join-Path $Package 'source.zip'))
try {
    $locks = @($zip.Entries | Where-Object { $_.FullName -ceq 'Cargo.lock' })
    if ($locks.Count -ne 1) { throw 'Missing or duplicate archived Cargo.lock' }
    $stream = $locks[0].Open()
    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $hash = [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','')
        if ($hash -ne $m.lock_sha256) { throw 'Archived lockfile mismatch' }
    } finally { $sha.Dispose(); $stream.Dispose() }
} finally { $zip.Dispose() }
"Verified candidate revision $($m.revision). Integrity only; native GPU validation is still required."

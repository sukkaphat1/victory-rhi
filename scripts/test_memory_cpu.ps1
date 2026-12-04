param(
    [string]$Cargo = 'cargo',
    [string]$Python = 'python'
)

# Explicit CPU-only regression allowlist. Never run the entire GPU crate
# test harness, including with a substring filter. Compilation alone does
# not execute tests. Re-audit each test before adding it to this manifest.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'memory_cpu_allowlist.json') -Raw | ConvertFrom-Json
$oldLazy = $env:VICTORY_LAZY_TEXTURES
$oldPython = $env:PYTHONDONTWRITEBYTECODE
Push-Location -LiteralPath $repo
try {
    $env:VICTORY_LAZY_TEXTURES = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & $Cargo check --offline --locked -p victory
    if ($LASTEXITCODE -ne 0) { throw 'Normal compilation failed' }
    & $Cargo check --offline --locked -p victory --features diagnostics
    if ($LASTEXITCODE -ne 0) { throw 'Diagnostics compilation failed' }

    $total = 0
    foreach ($group in $manifest) {
        $names = @($group.tests)
        if ($names.Count -eq 0 -or @($names | Sort-Object -Unique).Count -ne $names.Count) {
            throw "Empty or duplicate allowlist for $($group.package)"
        }
        # Reject filter flags and malformed entries, even in a local
        # manifest edited by mistake. Only fully qualified names allowed.
        if (@($names | Where-Object { $_ -notmatch '^[A-Za-z0-9_]+(::[A-Za-z0-9_]+)+$' }).Count) {
            throw "Invalid allowlist name for $($group.package)"
        }
        $args = @('test', '--offline', '--locked', '-p', $group.package, '--lib', '--no-run', '--message-format=json')
        if (@($group.features).Count -gt 0) {
            $args += @('--features', ($group.features -join ','))
        }
        $messages = & $Cargo @args
        if ($LASTEXITCODE -ne 0) { throw "Test compilation failed for $($group.package)" }
        $executables = @($messages | ForEach-Object { $_ | ConvertFrom-Json } |
            Where-Object { $_.reason -eq 'compiler-artifact' -and $_.profile.test -eq $true -and
                $_.target.name -eq $group.target -and $_.executable } |
            ForEach-Object { $_.executable } | Sort-Object -Unique)
        if ($executables.Count -ne 1) { throw "Expected one test executable for $($group.package)" }
        $exe = $executables[0]
        $listed = @(& $exe --list --format terse | ForEach-Object { if ($_ -match '^(.+): test$') { $Matches[1] } })
        if ($LASTEXITCODE -ne 0 -or @($names | Where-Object { $_ -notin $listed }).Count) {
            throw "Exact CPU test manifest does not match $($group.package)"
        }
        # Run in small exact-name groups to stay below Windows' command
        # line length limit, including if future CPU tests have long names.
        for ($at = 0; $at -lt $names.Count; $at += 32) {
            $end = [Math]::Min($at + 31, $names.Count - 1)
            $selected = @($names[$at..$end])
            $output = @(& $exe --exact --test-threads=1 @selected)
            $code = $LASTEXITCODE
            $passed = @($output | ForEach-Object { if ($_ -match '^test (.+) \.\.\. ok$') { $Matches[1] } })
            $output | Write-Output
            if ($code -ne 0 -or $passed.Count -ne $selected.Count -or
                @($selected | Where-Object { $_ -notin $passed }).Count) {
                throw "CPU regression failure or incomplete selection in $($group.package)"
            }
            $total += $passed.Count
        }
    }
    & $Python -m unittest discover -s scripts -p test_virtual_texture_benchmark.py -v
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark parser regression failed' }
    Write-Output "Validated $total explicitly selected Rust CPU tests and benchmark parser tests."
} finally {
    $env:VICTORY_LAZY_TEXTURES = $oldLazy
    $env:PYTHONDONTWRITEBYTECODE = $oldPython
    Pop-Location
}

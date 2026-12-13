# Bumps yojin's version (Cargo.toml workspace version, the tags in README.md) and refreshes Cargo.lock.
#   .\bump.ps1 -Version 0.1.2
# Needs a cargo on PATH or $env:CARGO. Every edit is checked before any file is written. Commit, tag v<Version>,
# push main and the tag; then bump the apps' pins.
param([Parameter(Mandatory)][string]$Version)
$ErrorActionPreference = "Stop"
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "not a version (X.Y.Z): $Version" }

# file -> new text; each edit must match exactly $count times.
$texts = [ordered]@{}
function Edit([string]$file, [string]$pattern, [string]$value, [int]$count = 1) {
    if (-not $texts.Contains($file)) { $texts[$file] = [IO.File]::ReadAllText((Join-Path $PSScriptRoot $file)) }
    $found = ([regex]::Matches($texts[$file], $pattern)).Count
    if ($found -ne $count) { throw "${file}: expected $count match(es) of $pattern, found $found; nothing written" }
    $texts[$file] = [regex]::Replace($texts[$file], $pattern, $value)
}

Edit "Cargo.toml" '(?m)(?<=^\[workspace\.package\]\r?\nversion = ")[^"]+' $Version
Edit "README.md" '(?m)(?<=^yojin(-build)? = \{ git = "https://github.com/FuouM/yojin", tag = "v)[^"]+' $Version 2
$utf8 = New-Object Text.UTF8Encoding $false
foreach ($file in $texts.Keys) {
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot $file), $texts[$file], $utf8)
    "updated $file"
}

$cargo = if ($env:CARGO) { $env:CARGO } else { "cargo" }
Push-Location $PSScriptRoot
try {
    & $cargo update --workspace
    if ($LASTEXITCODE -ne 0) { throw "cargo update failed" }
} finally { Pop-Location }

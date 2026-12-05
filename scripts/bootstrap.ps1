# ==============================================================================
# FILE: bootstrap.ps1
# PURPOSE: One-time setup of the project on a new machine (no archives/copies).
# PROJECT: fractal AI - words on the p-adic Berkovich tree.
# ==============================================================================
# Usage (from anywhere):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1 -Python 3.12
#
# Layout (important):
#   the virtualenv lives OUTSIDE Dropbox:  %LOCALAPPDATA%\fractal-ai-venv
#   the project keeps a junction  .venv  ->  that folder.
#   Dropbox does not follow junctions, so the 300+ MB venv is never synced,
#   while ".venv" stays a normal relative path for VS Code / scripts.
#
# Steps: venv -> deps -> git state -> data check -> pytest.
param(
    [string]$Python = '3.12'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venvLink = Join-Path $root '.venv'
$venvHome = Join-Path $env:LOCALAPPDATA 'fractal-ai-venv'

Write-Host '=== [1/5] environment ==='
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv not found. Install it: https://docs.astral.sh/uv/getting-started/installation/'
}
Write-Host ('uv        : ' + (Get-Command uv).Source)

$link = Get-Item -LiteralPath $venvLink -Force -ErrorAction SilentlyContinue
if ($link -and -not [bool]($link.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) {
    Write-Host ('.venv is a real directory (legacy layout) - using it: ' + $venvLink)
    $venvHome = $venvLink
}
Write-Host ('venv home : ' + $venvHome)

if (-not (Test-Path (Join-Path $venvHome 'Scripts\python.exe'))) {
    Write-Host ('creating venv with python ' + $Python + ' ...')
    & uv venv $venvHome --python $Python
}

if (-not (Test-Path -LiteralPath $venvLink)) {
    Write-Host 'creating junction .venv -> venv home ...'
    & cmd /c "mklink /J `"$venvLink`" `"$venvHome`""
}

$py = Join-Path $venvLink 'Scripts\python.exe'
Write-Host ('python    : ' + (& $py --version 2>&1))

Write-Host '=== [2/5] dependencies ==='
& uv pip install --python $py -r requirements.txt
& uv pip install --python $py -e .

Write-Host '=== [3/5] git ==='
& git --no-pager log --oneline -1
& git status -sb

Write-Host '=== [4/5] data ==='
$dataChecks = @(
    @{ path = 'data\wordnet\data.noun';      what = 'WordNet (EN)' },
    @{ path = 'data\ruwordnet\ruwordnet.db'; what = 'RuWordNet (RU)' },
    @{ path = 'data\omw-1.4.zip';            what = 'OMW-1.4' },
    @{ path = 'data\omw-ru.tab';             what = 'RU-OMW (wikt)' }
)
$missing = @()
foreach ($c in $dataChecks) {
    if (Test-Path $c.path) {
        Write-Host ('  OK      ' + $c.what)
    } else {
        Write-Host ('  MISSING ' + $c.what + '  -> ' + $c.path)
        $missing += $c.what
    }
}
if ($missing.Count -gt 0) {
    Write-Host ''
    Write-Host 'Some data files are missing. Wait for Dropbox to finish syncing, or:'
    Write-Host '  python scripts\fetch_data.py;      python scripts\fetch_ruwordnet.py'
    Write-Host '  python scripts\fetch_omw.py;       python scripts\fetch_ru_omw.py'
}

Write-Host '=== [5/5] tests ==='
& $py -m pytest -q
$rc = $LASTEXITCODE
Write-Host ''
Write-Host ('bootstrap finished, pytest exit=' + $rc)
exit $rc

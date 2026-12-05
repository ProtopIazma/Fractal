# ==============================================================================
# FILE: bootstrap.ps1
# PURPOSE: One-time setup of the project on a new machine (no archives/copies).
# PROJECT: fractal AI - words on the p-adic Berkovich tree.
# ==============================================================================
# Usage (from anywhere):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1 -Python 3.12
#
# What it does:
#   1. checks uv / python and creates .venv (if missing);
#   2. installs dependencies (requirements.txt + editable package);
#   3. reports git state (must be up to date with origin);
#   4. checks that data/ exists (WordNet / RuWordNet / OMW);
#   5. runs the test suite.
#
# NOTE: .venv is NOT synced on purpose: it contains absolute paths and breaks
# when copied between machines. Recreating it takes ~1-2 minutes.
param(
    [string]$Python = '3.12'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root '.venv\Scripts\python.exe'

Write-Host '=== [1/5] environment ==='
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv not found. Install it: https://docs.astral.sh/uv/getting-started/installation/'
}
Write-Host ('uv   : ' + (Get-Command uv).Source)
if (-not (Test-Path $py)) {
    Write-Host ('creating .venv with python ' + $Python + ' ...')
    & uv venv .venv --python $Python
} else {
    Write-Host '.venv : already exists'
}
Write-Host ('python: ' + (& $py --version))

Write-Host '=== [2/5] dependencies ==='
& uv pip install --python $py -r requirements.txt
& uv pip install --python $py -e .

Write-Host '=== [3/5] git ==='
& git --no-pager log --oneline -1
& git status -sb

Write-Host '=== [4/5] data ==='
$dataChecks = @(
    @{ path = 'data\wordnet\data.noun';        what = 'WordNet (EN)' },
    @{ path = 'data\ruwordnet\ruwordnet.db';   what = 'RuWordNet (RU)' },
    @{ path = 'data\omw-1.4.zip';              what = 'OMW-1.4' },
    @{ path = 'data\omw-ru.tab';               what = 'RU-OMW (wikt)' }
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
    Write-Host 'Some data files are missing. Either wait for Dropbox to finish syncing'
    Write-Host 'or download them (internet required):'
    Write-Host '  python scripts\fetch_data.py'
    Write-Host '  python scripts\fetch_ruwordnet.py'
    Write-Host '  python scripts\fetch_omw.py'
    Write-Host '  python scripts\fetch_ru_omw.py'
}

Write-Host '=== [5/5] tests ==='
& $py -m pytest -q
$rc = $LASTEXITCODE
Write-Host ''
Write-Host ('bootstrap finished, pytest exit=' + $rc)
exit $rc

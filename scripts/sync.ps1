# ==============================================================================
# FILE: sync.ps1
# PURPOSE: One-command sync of the project (git + venv + data check [+ tests]).
# PROJECT: fractal AI - words on the p-adic Berkovich tree.
# ==============================================================================
# What it does (safe by default, no commits unless -Push):
#   1. checks the repo state (branch, local changes);
#   2. git fetch --prune, fast-forward pull (never merges/forces);
#   3. makes sure the venv exists (junction .venv -> %LOCALAPPDATA%\fractal-ai-venv)
#      and dependencies are installed;
#   4. checks that data/ files are present (Dropbox may still be syncing);
#   5. checks the model artifacts;
#   6. with -Push: stages, commits, pushes, then re-syncs the remote ref.
#   Finally runs the test suite (unless -SkipTests).
#
# Examples:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync.ps1 -SkipTests
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync.ps1 -Push -Message "notes: ..."
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\sync.ps1 -PullOnly
param(
    [switch]$Push,
    [switch]$SkipTests,
    [switch]$PullOnly,
    [string]$Message = ''
)

# Native tools (git/uv) write progress to stderr: with 'Stop' PowerShell turns that
# into a terminating error, so we keep 'Continue' and check exit codes explicitly.
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$problems = New-Object System.Collections.Generic.List[string]

function Step($text) { Write-Host ''; Write-Host ('=== ' + $text + ' ===') }
function Ok($text)   { Write-Host ('  OK      ' + $text) }
function Warn($text) { Write-Host ('  WARN    ' + $text); $problems.Add($text) | Out-Null }
function Fail($text) { Write-Host ('  FAIL    ' + $text); $problems.Add($text) | Out-Null }

Step '[1/6] git state'
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'git not found in PATH' }
$branch = (& git rev-parse --abbrev-ref HEAD 2>&1).Trim()
$dirty = @(& git status --porcelain 2>&1)
Write-Host ('  branch : ' + $branch)
Write-Host ('  changes: ' + $dirty.Count)
if ($dirty.Count -gt 0) {
    $dirty | Select-Object -First 20 | ForEach-Object { Write-Host ('    ' + $_) }
}

Step '[2/6] git fetch + pull (fast-forward only)'
& git fetch --prune 2>&1 | ForEach-Object { Write-Host ('  ' + $_) }
$behind = 0
try { $behind = [int]((& git rev-list --count 'HEAD..@{u}' 2>&1).Trim()) } catch { $behind = 0 }
Write-Host ('  behind : ' + $behind)
if ($behind -gt 0) {
    if ($dirty.Count -gt 0) {
        Fail 'local changes + new commits on remote: commit or stash first, then re-run'
    } else {
        & git pull --ff-only 2>&1 | ForEach-Object { Write-Host ('  ' + $_) }
        if ($LASTEXITCODE -eq 0) { Ok ('pulled ' + $behind + ' commit(s)') } else { Fail 'git pull failed' }
    }
} else {
    Ok 'already up to date'
}
Write-Host ('  HEAD   : ' + (& git --no-pager log --oneline -1 2>&1))

if ($PullOnly) {
    Write-Host ''
    Write-Host ('pull-only mode finished; problems: ' + $problems.Count)
    exit 0
}

Step '[3/6] python environment'
$venvHome = Join-Path $env:LOCALAPPDATA 'fractal-ai-venv'
$venvLink = Join-Path $root '.venv'
$link = Get-Item -LiteralPath $venvLink -Force -ErrorAction SilentlyContinue
if ($link -and -not [bool]($link.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) {
    Write-Host '  .venv is a real directory (legacy layout) - using it'
    $venvHome = $venvLink
}
$py = Join-Path $venvLink 'Scripts\python.exe'
if (-not (Test-Path $py)) {
    Warn 'venv missing -> run: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1'
} else {
    Ok ('python ' + (& $py --version 2>&1))
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Warn 'uv not found: dependency refresh skipped'
    } else {
        & uv pip install --python $py -q -r requirements.txt 2>&1 | Select-Object -Last 2 | ForEach-Object { Write-Host ('  ' + $_) }
        & uv pip install --python $py -q -e . 2>&1 | Select-Object -Last 2 | ForEach-Object { Write-Host ('  ' + $_) }
        Ok 'dependencies up to date'
    }
}

Step '[4/6] data (Dropbox)'
$dataChecks = @(
    @{ path = 'data\wordnet\data.noun';      what = 'WordNet (EN)' },
    @{ path = 'data\ruwordnet\ruwordnet.db'; what = 'RuWordNet (RU)' },
    @{ path = 'data\omw-1.4.zip';            what = 'OMW-1.4' },
    @{ path = 'data\omw-ru.tab';             what = 'RU-OMW (wikt)' }
)
foreach ($c in $dataChecks) {
    if (Test-Path $c.path) { Ok $c.what } else { Warn ($c.what + ' missing: wait for Dropbox or run scripts\fetch_*.py') }
}

Step '[5/6] models'
foreach ($m in @('models\model_en', 'models\model_en_v2', 'models\model_ru', 'models\model_unilan')) {
    if (Test-Path (Join-Path $m 'model.json')) { Ok $m } else { Warn ($m + ' missing (git checkout?)') }
}


Step '[6/6] push (optional)'
if ($Push) {
    $msg = $Message
    if (-not $msg) { $msg = 'sync ' + (Get-Date -Format 'yyyy-MM-dd HH:mm') }
    & git add -A 2>&1 | Out-Null
    $staged = @(& git diff --cached --name-only 2>&1)
    if ($staged.Count -eq 0) {
        Ok 'nothing to commit'
    } else {
        $msgFile = Join-Path $env:TEMP ('commit_msg_' + [guid]::NewGuid().ToString('N') + '.txt')
        # no BOM: otherwise it becomes part of the commit message
        [System.IO.File]::WriteAllText($msgFile, $msg + "`r`n",
            (New-Object System.Text.UTF8Encoding($false)))
        & git commit -F $msgFile 2>&1 | ForEach-Object { Write-Host ('  ' + $_) }
        $commitCode = $LASTEXITCODE
        Remove-Item -LiteralPath $msgFile -Force -ErrorAction SilentlyContinue
        if ($commitCode -ne 0) { Fail 'git commit failed' }
    }
    $env:GIT_TERMINAL_PROMPT = '0'
    & git push 2>&1 | ForEach-Object { Write-Host ('  ' + $_) }
    $pushCode = $LASTEXITCODE
    # Dropbox/antivirus may lock the refs -> refresh them and compare hashes instead
    & git fetch origin 2>&1 | Out-Null
    $local = (& git rev-parse HEAD 2>&1).Trim()
    $remote = (& git rev-parse ('origin/' + $branch) 2>&1).Trim()
    if ($local -eq $remote) {
        Ok ('pushed, remote = ' + $local.Substring(0, 7))
    } else {
        Fail ('push not confirmed (local ' + $local.Substring(0, 7) + ', remote ' + $remote.Substring(0, 7) + ', push exit ' + $pushCode + ')')
    }
} else {
    Write-Host '  skipped (use -Push to commit and push)'
}

Step 'tests'
if ($SkipTests -or -not (Test-Path $py)) {
    Write-Host '  skipped'
} else {
    & $py -m pytest -q 2>&1 | Select-Object -Last 4 | ForEach-Object { Write-Host ('  ' + $_) }
    if ($LASTEXITCODE -eq 0) { Ok 'tests passed' } else { Fail 'tests failed' }
}

Write-Host ''
Write-Host ('=== summary: problems = ' + $problems.Count + ' ===')
foreach ($p in $problems) { Write-Host ('  - ' + $p) }
& git status -sb 2>&1 | ForEach-Object { Write-Host ('  ' + $_) }
if ($problems.Count -gt 0) { exit 1 } else { exit 0 }


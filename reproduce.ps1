$ErrorActionPreference = "Stop"

function Fail($message) {
    Write-Host $message -ForegroundColor Red
    exit 1
}

$RepoDir = $PSScriptRoot
$DataDir = Join-Path $RepoDir "data"

if (-not (Test-Path (Join-Path $DataDir "UrbanSound8K.csv"))) {
    $message = "UrbanSound8K.csv not found in $DataDir"
    if (Test-Path (Join-Path $DataDir "metadata\UrbanSound8K.csv")) {
        $message += "`nIt is in metadata\. Move it up one level (see data\README.md)."
    }
    Fail $message
}

for ($fold = 1; $fold -le 10; $fold++) {
    if (-not (Test-Path (Join-Path $DataDir "fold$fold"))) {
        $message = "fold$fold not found in $DataDir"
        if (Test-Path (Join-Path $DataDir "audio\fold$fold")) {
            $message += "`nThe audio folders are in audio\. Move each one up a level (see data\README.md)."
        }
        Fail $message
    }
}

Set-Location $RepoDir

if ($env:PYTHON) {
    $pyCmd = $env:PYTHON
    $pyArgs = @()
} else {
    $pyCmd = "py"
    $pyArgs = @("-3.12")
}

$version = ""
try {
    $version = (& $pyCmd @pyArgs -c "import sys; print('%d.%d' % sys.version_info[:2])").Trim()
} catch {
    $version = ""
}
if ($version -ne "3.12") {
    Fail "Python 3.12 not found. Install Python 3.12 from python.org, or set PYTHON to the path of a Python 3.12 python.exe."
}

& $pyCmd @pyArgs -m venv .venv
if ($LASTEXITCODE -ne 0) { Fail "Could not create .venv." }

$venvPython = Join-Path $RepoDir ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail "Could not upgrade pip." }
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "Could not install requirements.txt." }

& $venvPython main.py
exit $LASTEXITCODE

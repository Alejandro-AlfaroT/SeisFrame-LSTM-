# Pass Main.py options through unchanged, including --plan-only and --help.
$ErrorActionPreference = "Stop"

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
if (-not $env:RC_SHOW_PLOTS) {
    $env:RC_SHOW_PLOTS = "0"
}

$python = if ($env:CONDA_DEFAULT_ENV -eq 'OpPy' -and $env:CONDA_PREFIX) {
    Join-Path $env:CONDA_PREFIX 'python.exe'
} else {
    Join-Path $env:USERPROFILE 'anaconda3\envs\OpPy\python.exe'
}
$main = Join-Path $PSScriptRoot 'RC Structure\Main.py'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "OpPy Python not found at $python. Activate the OpPy environment and try again."
}

if (-not (Test-Path -LiteralPath $main -PathType Leaf)) {
    throw "RC Structure Main.py not found at $main"
}

& $python -X utf8 -B $main @args
exit $LASTEXITCODE

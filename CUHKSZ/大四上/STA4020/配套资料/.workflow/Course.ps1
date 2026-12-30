$ErrorActionPreference = "Stop"
$python = "D:/DevEnv/x2ob-docparse-venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Document Python with PyMuPDF required." }
& $python -B -X utf8 (Join-Path $PSScriptRoot "launch.py") @args
exit $LASTEXITCODE
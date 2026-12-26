# One command on Windows: creates a private Python environment on first run, installs Qareed, starts it.
#   .\run.ps1            interactive session
#   .\run.ps1 serve      web interface
#   .\run.ps1 serve -p gemini      web interface with Google Gemini; downloads no model
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$py = $null
foreach ($c in @("py -3", "python", "python3")) {
  try {
    $parts = $c.Split(" ")
    & $parts[0] $parts[1..9] -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
    if ($LASTEXITCODE -eq 0) { $py = $parts; break }
  } catch {}
}
if (-not $py) { Write-Host "Qareed needs Python 3.10 or newer: https://www.python.org/downloads/"; exit 1 }
$stamp = ".venv\.qareed-installed"
if (-not (Test-Path $stamp) -or ((Get-Item pyproject.toml).LastWriteTime -gt (Get-Item $stamp).LastWriteTime)) {
  Write-Host "Setting up Qareed (first run only, about a minute)..."
  & $py[0] $py[1..9] -m venv .venv
  & .venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check --upgrade pip
  & .venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check -e ".[test]"
  New-Item -ItemType File -Force $stamp | Out-Null
}
& .venv\Scripts\qareed.exe @args
exit $LASTEXITCODE

# Train Qareed's own model on this machine's NVIDIA GPU. Run it from the Qareed folder:
#   .\train.ps1 pilot      a quick test (about half an hour): does training help?
#   .\train.ps1            the real run: data, training, export and evaluation, each step only if not done yet
#   .\train.ps1 eval --compare gemini     any other `qareed train` command
# Stopping is safe (Ctrl+C or closing the window): run the same command again and it continues from the last save.
# Everything it makes goes in the training folder: data, checkpoints, the GGUF model, evaluation reports.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  Write-Host "Training needs an NVIDIA GPU and its driver (nvidia-smi was not found)."; exit 1
}
$venv = ".venv-train"
$py = Join-Path $venv "Scripts\python.exe"
$stamp = Join-Path $venv ".installed"
if (-not (Test-Path $stamp) -or ((Get-Item pyproject.toml).LastWriteTime -gt (Get-Item $stamp).LastWriteTime)) {
  Write-Host "Setting up the training environment (first run only; PyTorch with CUDA is about 3 GB)..."
  $uv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
  if (-not (Test-Path $py)) {
    if ($uv) { uv venv $venv --python 3.12 } else { python -3 -m venv $venv }
    if ($LASTEXITCODE) { Write-Host "Could not create $venv."; exit 1 }
  }
  $ok = $false
  foreach ($cuda in @("cu128", "cu130", "cu126")) {
    Write-Host "Installing PyTorch ($cuda)..."
    if ($uv) { uv pip install --python $py torch --index-url "https://download.pytorch.org/whl/$cuda" }
    else { & $py -m pip install --disable-pip-version-check torch --index-url "https://download.pytorch.org/whl/$cuda" }
    if ($LASTEXITCODE -eq 0) { $ok = $true; break }
  }
  if (-not $ok) { Write-Host "PyTorch with CUDA could not be installed."; exit 1 }
  if ($uv) { uv pip install --python $py -e ".[train]" } else { & $py -m pip install --disable-pip-version-check -e ".[train]" }
  if ($LASTEXITCODE) { Write-Host "The training libraries could not be installed."; exit 1 }
  & $py -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'none found by PyTorch'); sys.exit(0 if ok else 1)"
  if ($LASTEXITCODE) { Write-Host "PyTorch can't see the GPU. Update the NVIDIA driver, delete the $venv folder and run this again."; exit 1 }
  New-Item -ItemType File -Force $stamp | Out-Null
}
if ($args.Count -eq 0) { & $py -m qareed train all } else { & $py -m qareed train @args }
exit $LASTEXITCODE

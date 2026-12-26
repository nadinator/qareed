#!/usr/bin/env bash
# Train Qareed's own model on this machine's NVIDIA GPU (Linux). See train.ps1 for the commands:
#   ./train.sh pilot    a quick test (about half an hour)
#   ./train.sh          the real run; run it again after a stop and it continues
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
command -v nvidia-smi >/dev/null || { echo "Training needs an NVIDIA GPU and its driver (nvidia-smi was not found)."; exit 1; }
venv=.venv-train
py=$venv/bin/python
if [ ! -f $venv/.installed ] || [ pyproject.toml -nt $venv/.installed ]; then
  echo "Setting up the training environment (first run only; PyTorch with CUDA is about 3 GB)..."
  if command -v uv >/dev/null; then
    [ -x $py ] || uv venv $venv --python 3.12
    for cuda in cu128 cu130 cu126; do uv pip install --python $py torch --index-url https://download.pytorch.org/whl/$cuda && break; done
    uv pip install --python $py -e ".[train]"
  else
    [ -x $py ] || python3 -m venv $venv
    for cuda in cu128 cu130 cu126; do $py -m pip install torch --index-url https://download.pytorch.org/whl/$cuda && break; done
    $py -m pip install -e ".[train]"
  fi
  $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "PyTorch can't see the GPU."; exit 1; }
  touch $venv/.installed
fi
if [ $# -eq 0 ]; then exec $py -m qareed train all; else exec $py -m qareed train "$@"; fi

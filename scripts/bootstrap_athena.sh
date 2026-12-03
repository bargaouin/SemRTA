#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[speech,llm]'
mkdir -p logs
python -m pip freeze > requirements-athena-resolved.txt
python -c 'import torch,ctranslate2; print("Torch CUDA:",torch.cuda.is_available()); print("CT2 CUDA devices:",ctranslate2.get_cuda_device_count())'

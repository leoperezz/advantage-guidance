#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null; then
    python3 -m venv .uv-bootstrap
    .uv-bootstrap/bin/python -m pip install uv
    export PATH="$PWD/.uv-bootstrap/bin:$PATH"
fi
uv sync --project policies --python 3.12 --locked
policies/.venv/bin/python -c 'import torch, lerobot, ocbench, ogbench; print("PyTorch", torch.__version__, "CUDA", torch.cuda.is_available())'

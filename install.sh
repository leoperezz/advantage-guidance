#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-research}" in
    research) project=. ;;
    paper) project=original ;;
    *) echo "Usage: ./install.sh [research|paper]" >&2; exit 2 ;;
esac

if ! command -v uv >/dev/null; then
    python3 -m venv .uv-bootstrap
    .uv-bootstrap/bin/python -m pip install uv
    export PATH="$PWD/.uv-bootstrap/bin:$PATH"
fi

# Always target the selected environment, even from an activated shell.
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
uv sync --project "$project" --python 3.12 --locked
if [[ "$project" == original ]]; then
    original/.venv/bin/python -c 'import jax, flax, optax, ocbench, ogbench; print("JAX", jax.__version__)'
    echo "Paper (JAX): source original/.venv/bin/activate"
else
    .venv/bin/python -c 'import torch, lerobot, ocbench, ogbench, modal; print("PyTorch", torch.__version__, "CUDA", torch.cuda.is_available())'
    .venv/bin/modal --version
    .venv/bin/python -m policies.launch_modal configs/act.yaml --dry-run
    echo "Research (PyTorch + Modal): source .venv/bin/activate"
    echo "First time using Modal? Run .venv/bin/modal setup"
fi

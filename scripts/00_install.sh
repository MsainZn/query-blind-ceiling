#!/usr/bin/env bash
# Create the uv environment (.venv) from pyproject.toml / uv.lock and print the environment.
# Optional extras: QBC_EXTRAS="xrv dicom kaggle" bash scripts/00_install.sh
source "$(dirname "$0")/common.sh"
EXTRA_ARGS=()
for e in ${QBC_EXTRAS:-xrv}; do EXTRA_ARGS+=(--extra "$e"); done
if [[ -f uv.lock ]]; then uv sync --frozen "${EXTRA_ARGS[@]}"; else uv sync "${EXTRA_ARGS[@]}"; fi
qbc env | head -n 40
uv run python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
      "| bf16:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
PY

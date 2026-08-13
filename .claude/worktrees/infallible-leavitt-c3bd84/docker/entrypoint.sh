#!/bin/sh
set -eu

mkdir -p "${HF_HOME:-/app/.cache/huggingface}" "${TORCH_HOME:-/app/.cache/torch}"

python - <<'PY'
from pathlib import Path
import os

required = {
    "DEPTH_ANYTHING_ROOT": os.getenv("DEPTH_ANYTHING_ROOT", "/app/app/Depth-Anything"),
    "DEFAULT_MODEL_CHECKPOINT": os.getenv("DEFAULT_MODEL_CHECKPOINT", "/app/app/models/detector_ep0.pth"),
}

optional = {
    "SUNRGB_ROOT_DIR": os.getenv("SUNRGB_ROOT_DIR"),
    "SUNRGB_JSON_PATH": os.getenv("SUNRGB_JSON_PATH"),
    "CUSTOM_DATASET_ROOT_DIR": os.getenv("CUSTOM_DATASET_ROOT_DIR"),
    "CUSTOM_DATASET_JSON_PATH": os.getenv("CUSTOM_DATASET_JSON_PATH"),
    "CUSTOM_DATASET_DEPTH_NPY_DIR": os.getenv("CUSTOM_DATASET_DEPTH_NPY_DIR"),
}

for name, path_str in required.items():
    if not path_str:
        raise SystemExit(f"[startup] {name} is not set")
    if not Path(path_str).exists():
        raise SystemExit(f"[startup] required path missing: {name} -> {path_str}")

for name, path_str in optional.items():
    if path_str and not Path(path_str).exists():
        print(f"[startup] warning: optional path not found: {name} -> {path_str}")
PY

exec streamlit run app.py \
    --server.address="${STREAMLIT_SERVER_ADDRESS:-0.0.0.0}" \
    --server.port="${STREAMLIT_SERVER_PORT:-8501}" \
    --server.headless=true

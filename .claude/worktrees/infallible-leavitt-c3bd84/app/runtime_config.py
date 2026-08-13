"""
Shared runtime configuration for local runs and Docker deployments.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from dotenv import load_dotenv


APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
_ENV_PATH = REPO_ROOT / ".env"

if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=False)


def resolve_path(value: str | os.PathLike[str] | None, default: str | os.PathLike[str] | None = None) -> str | None:
    """Resolve an env or config path against the repository root when relative."""
    candidate = value if value not in (None, "") else default
    if candidate in (None, ""):
        return None

    path = Path(os.path.expandvars(os.path.expanduser(str(candidate))))
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve(strict=False))


def get_pipeline_device() -> str:
    """Return the configured inference device."""
    configured = os.getenv("PIPELINE_DEVICE", "auto").strip()
    if configured.lower() == "auto" or not configured:
        return "cuda" if torch.cuda.is_available() else "cpu"
    return configured


def load_class_mapping(checkpoint_path: str) -> dict[int, str]:
    """Load class mapping from JSON if available, else infer it from the checkpoint."""
    mapping_path = os.path.join(os.path.dirname(checkpoint_path), "class_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, encoding="utf-8") as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for key, value in state.items():
        if key.endswith("box_predictor.cls_score.bias"):
            num_classes = value.shape[0]
            mapping = {0: "background"}
            for idx in range(1, num_classes):
                mapping[idx] = f"class_{idx}"
            return mapping

    raise RuntimeError(f"Cannot infer class mapping from checkpoint: {checkpoint_path}")


def dataset_is_configured(dataset_name: str) -> bool:
    """Return True when the dataset JSON and root directory are available."""
    dataset = DATASETS[dataset_name]
    json_path = dataset.get("json_path")
    root_dir = dataset.get("root_dir")
    return bool(json_path and root_dir and os.path.isfile(json_path) and os.path.isdir(root_dir))


def dataset_issues(
    dataset_name: str,
    require_depth_npy: bool = False,
    include_checkpoint: bool = True,
) -> list[str]:
    """Return user-friendly path issues for the given dataset."""
    dataset = DATASETS[dataset_name]
    checks: list[tuple[str, str | None, str]] = [
        ("annotation JSON", dataset.get("json_path"), "file"),
        ("dataset root", dataset.get("root_dir"), "dir"),
    ]

    if include_checkpoint:
        checks.append(("model checkpoint", dataset.get("model_checkpoint"), "file"))

    if require_depth_npy and dataset.get("depth_npy_dir"):
        checks.append(("metric depth directory", dataset.get("depth_npy_dir"), "dir"))

    problems: list[str] = []
    for label, path_value, expected in checks:
        if not path_value:
            problems.append(f"{label} is not configured")
            continue

        path = Path(path_value)
        exists = path.is_file() if expected == "file" else path.is_dir()
        if not exists:
            problems.append(f"{label} not found at {path}")

    return problems


DEPTH_ANYTHING_ROOT = resolve_path(
    os.getenv("DEPTH_ANYTHING_ROOT"),
    APP_ROOT / "Depth-Anything",
)
DEFAULT_DETECTOR_CHECKPOINT = resolve_path(
    os.getenv("DEFAULT_MODEL_CHECKPOINT"),
    APP_ROOT / "models" / "detector_ep0.pth",
)
NEW_DETECTOR_CHECKPOINT = resolve_path(
    os.getenv("NEW_MODEL_CHECKPOINT"),
    APP_ROOT / "models" / "detector_new_best.pth",
)
SUNRGB_MODEL_CHECKPOINT = resolve_path(
    os.getenv("SUNRGB_MODEL_CHECKPOINT"),
    DEFAULT_DETECTOR_CHECKPOINT,
)
CUSTOM_DATASET_MODEL_CHECKPOINT = resolve_path(
    os.getenv("CUSTOM_DATASET_MODEL_CHECKPOINT"),
    APP_ROOT / "models" / "detector_ep8.pth",
)
HF_HOME = resolve_path(os.getenv("HF_HOME"), REPO_ROOT / ".cache" / "huggingface")
TORCH_HOME = resolve_path(os.getenv("TORCH_HOME"), REPO_ROOT / ".cache" / "torch")

if HF_HOME:
    os.environ.setdefault("HF_HOME", HF_HOME)
if TORCH_HOME:
    os.environ.setdefault("TORCH_HOME", TORCH_HOME)


DATASETS: dict[str, dict[str, Any]] = {
    "SUNRGB": {
        "json_path": resolve_path(os.getenv("SUNRGB_JSON_PATH"), Path("/datasets/sunrgb/info.json")),
        "root_dir": resolve_path(os.getenv("SUNRGB_ROOT_DIR"), Path("/datasets/sunrgb")),
        "description": "SUNRGB Public Dataset - Indoor scenes with depth and object annotations",
        "model_checkpoint": SUNRGB_MODEL_CHECKPOINT,
        "depth_source": "depth_anything",
    },
    "Custom Dataset": {
        "json_path": resolve_path(
            os.getenv("CUSTOM_DATASET_JSON_PATH"),
            Path("/datasets/custom/metadata.json"),
        ),
        "root_dir": resolve_path(os.getenv("CUSTOM_DATASET_ROOT_DIR"), Path("/datasets/custom")),
        "description": "Custom SUNRGB Dataset - Traffic cone annotations with metric sensor depth",
        "model_checkpoint": CUSTOM_DATASET_MODEL_CHECKPOINT,
        "depth_source": "sensor_mm",
        "depth_npy_dir": resolve_path(
            os.getenv("CUSTOM_DATASET_DEPTH_NPY_DIR"),
            Path("/datasets/custom/depth_bfx"),
        ),
    },
}

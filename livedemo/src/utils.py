"""
Utility functions for the Depth-Detection Pipeline.

Contains:
- Image loading and preprocessing
- Visualization utilities
- Result formatting
"""

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import Dict, List, Tuple, Optional, Any
import io
from PIL import Image


def load_image(image_path: str) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Load and preprocess an image for inference.

    Args:
        image_path: Path to the image file

    Returns:
        Tuple of:
            - img_np: NumPy array [H, W, 3] in RGB format, uint8
            - img_tensor: PyTorch tensor [3, H, W] normalized to [0, 1]

    Raises:
        ValueError: If image cannot be loaded
    """
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Convert to RGB
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif len(img.shape) == 3:
        c = img.shape[2]
        if c == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        elif c == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif c == 1:
            img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unexpected image shape: {img.shape}")

    img_np = img.astype(np.uint8)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

    return img_np, img_tensor


def load_image_from_bytes(image_bytes: bytes) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Load and preprocess an image from bytes (for Streamlit uploads).

    Args:
        image_bytes: Raw image bytes

    Returns:
        Tuple of (img_np, img_tensor)
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise ValueError("Could not decode image from bytes")

    # Convert to RGB
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif len(img.shape) == 3:
        c = img.shape[2]
        if c == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        elif c == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)

    img_np = img.astype(np.uint8)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

    return img_np, img_tensor


def visualize_results(
    img_np: np.ndarray,
    depth_map: np.ndarray,
    detections: List[Dict],
    id_to_class: Dict[int, str],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 6),
) -> plt.Figure:
    """
    Create a visualization of detection and depth results.

    Args:
        img_np: RGB image array [H, W, 3]
        depth_map: Depth map array [H, W] normalized to [0, 1]
        detections: List of detection dictionaries with keys:
            - box: [x1, y1, x2, y2]
            - label: class label (int)
            - score: confidence score
            - mean_depth: mean depth in the box region
        id_to_class: Mapping from class ID to class name
        save_path: Optional path to save the figure
        figsize: Figure size tuple

    Returns:
        Matplotlib figure object
    """
    fig, axs = plt.subplots(1, 2, figsize=figsize)

    # Panel 1: RGB with detections
    axs[0].imshow(img_np)
    axs[0].set_title("Object Detections", fontsize=14, fontweight="bold")
    axs[0].axis("off")

    colors = plt.cm.Set3(np.linspace(0, 1, len(id_to_class)))

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        score = det["score"]
        mean_depth = det.get("mean_depth", 0)

        color = colors[label % len(colors)]
        rect = Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, color=color, linewidth=2
        )
        axs[0].add_patch(rect)

        class_name = id_to_class.get(label, str(label))
        txt = f"{class_name}: {score:.2f}\nDepth: {mean_depth:.3f}"
        axs[0].text(
            x1, y1 - 5, txt,
            color="white", fontsize=8,
            bbox=dict(facecolor=color, alpha=0.8, pad=2),
            verticalalignment="bottom"
        )

    # Panel 2: Depth map
    im = axs[1].imshow(depth_map, cmap="magma")
    axs[1].set_title("Depth Estimation (DepthAnything)", fontsize=14, fontweight="bold")
    axs[1].axis("off")
    fig.colorbar(im, ax=axs[1], fraction=0.046, pad=0.04, label="Relative Depth")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def visualize_comparison(
    img_np: np.ndarray,
    depth_pred: np.ndarray,
    depth_gt: np.ndarray,
    detections: List[Dict],
    id_to_class: Dict[int, str],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (18, 6),
) -> plt.Figure:
    """
    Create a 3-panel visualization comparing predicted and ground truth depth.

    Args:
        img_np: RGB image array [H, W, 3]
        depth_pred: Predicted depth map [H, W]
        depth_gt: Ground truth depth map [H, W]
        detections: List of detection dictionaries
        id_to_class: Mapping from class ID to class name
        save_path: Optional path to save the figure
        figsize: Figure size tuple

    Returns:
        Matplotlib figure object
    """
    fig, axs = plt.subplots(1, 3, figsize=figsize)

    # Panel 1: RGB with detections
    axs[0].imshow(img_np)
    axs[0].set_title("RGB + Detections", fontsize=12, fontweight="bold")
    axs[0].axis("off")

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        rect = Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, color="lime", linewidth=2
        )
        axs[0].add_patch(rect)

        class_name = id_to_class.get(det["label"], str(det["label"]))
        axs[0].text(
            x1, y1 - 2, f"{class_name}: {det['score']:.2f}",
            color="yellow", fontsize=8,
            bbox=dict(facecolor="black", alpha=0.6, pad=1)
        )

    # Panel 2: Predicted depth
    im1 = axs[1].imshow(depth_pred, cmap="magma")
    axs[1].set_title("Predicted Depth (DepthAnything)", fontsize=12, fontweight="bold")
    axs[1].axis("off")
    fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

    # Panel 3: Ground truth depth
    im2 = axs[2].imshow(depth_gt, cmap="magma")
    axs[2].set_title("Ground Truth Depth", fontsize=12, fontweight="bold")
    axs[2].axis("off")
    fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def figure_to_image(fig: plt.Figure) -> Image.Image:
    """
    Convert a matplotlib figure to a PIL Image (for Streamlit).

    Args:
        fig: Matplotlib figure

    Returns:
        PIL Image object
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    return Image.open(buf)


def format_detections_table(
    detections: List[Dict],
    id_to_class: Dict[int, str]
) -> List[Dict[str, Any]]:
    """
    Format detections as a list of dictionaries for display in tables.

    Args:
        detections: List of detection dictionaries
        id_to_class: Mapping from class ID to class name

    Returns:
        List of formatted dictionaries suitable for pandas DataFrame
    """
    rows = []
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["box"]
        rows.append({
            "ID": i + 1,
            "Class": id_to_class.get(det["label"], str(det["label"])),
            "Confidence": f"{det['score']:.3f}",
            "Box (x1, y1, x2, y2)": f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})",
            "Mean Depth": f"{det.get('mean_depth', 0):.4f}",
        })
    return rows

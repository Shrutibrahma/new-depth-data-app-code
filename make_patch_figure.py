"""
Patch-grid visualization figure for HazDepth paper.

Layout (2 rows × 3 cols):
  Col 0: Input RGB
  Col 1: Depth-Anything patch heatmap (warm = near, cool = far)
  Col 2: Detection patch heatmap (patches inside predicted boxes highlighted by class)

Usage:
  python make_patch_figure.py --img1 path/to/hazard1.jpg --img2 path/to/hazard2.jpg
  python make_patch_figure.py   # uses built-in demo images
"""

import argparse
import sys
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from pathlib import Path

# ── project imports ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "app" / "Depth-Anything"))

import torch
import cv2
from PIL import Image

from src.pipeline import DepthDetectionPipeline, PipelineConfig

# ── constants ──────────────────────────────────────────────────────────────────
PATCH = 14          # DINOv2 patch size
INPUT_SZ = 518      # Depth-Anything input resolution (518 / 14 = 37 patches)
N_PATCHES = INPUT_SZ // PATCH   # 37

OVERLAY_ALPHA = 0.55            # how transparent the patch overlay is
GRID_ALPHA    = 0.30            # grid line opacity
BG_TINT       = (0.42, 0.25, 0.55)   # purple background tint (RGB 0-1)

DEPTH_CMAP  = plt.cm.plasma     # warm = near, dark = far
DETECT_CMAP = plt.cm.YlOrRd     # yellow→red for confidence

ROW_LABELS  = ["Hand Saw", "Chemical\nContainer"]
COL_LABELS  = ["Input", "Depth Patches", "Detection Patches"]


# ── helpers ────────────────────────────────────────────────────────────────────

def load_rgb(path: str, size: int = 448) -> np.ndarray:
    """Load image as RGB uint8, square-cropped and resized."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(h, w)
    img = img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def depth_to_patch_grid(depth_map: np.ndarray, n: int = N_PATCHES) -> np.ndarray:
    """
    Bin a H×W depth map into an n×n patch grid.
    Returns n×n array of mean depth values (normalised 0-1, inverted so near=1).
    """
    h, w = depth_map.shape
    ph, pw = h // n, w // n
    grid = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            patch = depth_map[i*ph:(i+1)*ph, j*pw:(j+1)*pw]
            grid[i, j] = patch.mean()
    # normalise and invert (near = bright)
    g = (grid - grid.min()) / (grid.max() - grid.min() + 1e-6)
    return 1.0 - g   # invert: small depth value = far in relative maps


def boxes_to_patch_grid(boxes, scores, img_h: int, img_w: int,
                         n: int = N_PATCHES) -> np.ndarray:
    """
    Map detected bounding boxes onto an n×n patch grid.
    Each patch cell gets the max detection score of any box overlapping it.
    """
    grid = np.zeros((n, n), dtype=np.float32)
    ph = img_h / n
    pw = img_w / n
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        ci_min = int(y1 / ph)
        ci_max = int(np.ceil(y2 / ph))
        cj_min = int(x1 / pw)
        cj_max = int(np.ceil(x2 / pw))
        ci_min = max(0, ci_min); ci_max = min(n, ci_max)
        cj_min = max(0, cj_min); cj_max = min(n, cj_max)
        grid[ci_min:ci_max, cj_min:cj_max] = np.maximum(
            grid[ci_min:ci_max, cj_min:cj_max], score)
    # normalise
    if grid.max() > 0:
        grid /= grid.max()
    return grid


def render_patch_overlay(rgb: np.ndarray, patch_grid: np.ndarray,
                          cmap, threshold: float = 0.1) -> np.ndarray:
    """
    Overlay a coloured patch grid on an RGB image.
      - background patches get a purple tint
      - active patches (> threshold) get the cmap colour
    Returns H×W×3 uint8.
    """
    n = patch_grid.shape[0]
    h, w = rgb.shape[:2]
    ph, pw = h // n, w // n

    out = rgb.astype(np.float32) / 255.0

    # purple tint on whole image first
    tint = np.array(BG_TINT, dtype=np.float32)
    out = out * (1 - OVERLAY_ALPHA) + tint * OVERLAY_ALPHA

    # colour active patches on top
    for i in range(n):
        for j in range(n):
            v = patch_grid[i, j]
            if v > threshold:
                colour = np.array(cmap(v)[:3], dtype=np.float32)
                y0, y1 = i * ph, (i + 1) * ph
                x0, x1 = j * pw, (j + 1) * pw
                # blend: more opaque the stronger the activation
                alpha = OVERLAY_ALPHA + 0.25 * v
                alpha = min(alpha, 0.85)
                out[y0:y1, x0:x1] = (
                    rgb[y0:y1, x0:x1].astype(np.float32) / 255.0 * (1 - alpha)
                    + colour * alpha
                )

    # draw grid lines
    grid_colour = np.array([1.0, 1.0, 1.0])
    for i in range(1, n):
        out[i * ph - 1: i * ph + 1, :] = (
            out[i * ph - 1: i * ph + 1, :] * (1 - GRID_ALPHA)
            + grid_colour * GRID_ALPHA
        )
        out[:, i * pw - 1: i * pw + 1] = (
            out[:, i * pw - 1: i * pw + 1] * (1 - GRID_ALPHA)
            + grid_colour * GRID_ALPHA
        )

    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def run_pipeline(pipeline, img_path: str, display_size: int = 448):
    """Run the full pipeline on one image, return (rgb, depth_vis, detect_vis)."""
    # Load for display (square-cropped)
    rgb = load_rgb(img_path, size=display_size)

    # Load original for pipeline (pipeline wants RGB np array + tensor)
    orig_bgr = cv2.imread(img_path)
    oh, ow = orig_bgr.shape[:2]
    img_np = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)

    # Build normalised tensor [3, H, W]
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(pipeline.device).squeeze(0)

    result = pipeline.process_image(img_np, img_tensor)

    # ── depth ──────────────────────────────────────────────────────────────────
    depth = result["depth_raw"]          # H×W float, relative units
    d_grid = depth_to_patch_grid(depth, N_PATCHES)

    # ── detections ─────────────────────────────────────────────────────────────
    boxes  = [d["box"]   for d in result["detections"]]   # [x1,y1,x2,y2]
    scores = [d["score"] for d in result["detections"]]

    # scale boxes from original image size to display_size
    sx = display_size / ow
    sy = display_size / oh
    scaled_boxes = [[b[0]*sx, b[1]*sy, b[2]*sx, b[3]*sy] for b in boxes]

    b_grid = boxes_to_patch_grid(scaled_boxes, scores,
                                  display_size, display_size, N_PATCHES)

    depth_vis  = render_patch_overlay(rgb, d_grid, DEPTH_CMAP,  threshold=0.05)
    detect_vis = render_patch_overlay(rgb, b_grid, DETECT_CMAP, threshold=0.01)

    return rgb, depth_vis, detect_vis


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img1", default=None, help="Path to first hazard image")
    parser.add_argument("--img2", default=None, help="Path to second hazard image")
    parser.add_argument("--out", default="patch_figure.png")
    parser.add_argument("--label1", default="Hand Saw")
    parser.add_argument("--label2", default="Chemical Container")
    args = parser.parse_args()

    # fall back to gallery images if none given
    gallery = ROOT / "app" / "Depth-Anything" / "assets" / "gallery"
    img1 = args.img1 or str(gallery / "diner_scene.jpg")
    img2 = args.img2 or str(gallery / "reconstruction.jpg")

    print("Loading pipeline...")
    cfg = PipelineConfig()
    pipeline = DepthDetectionPipeline(cfg)

    print(f"Processing: {img1}")
    row1 = run_pipeline(pipeline, img1)

    print(f"Processing: {img2}")
    row2 = run_pipeline(pipeline, img2)

    # ── layout ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(13, 9),
                             gridspec_kw={"hspace": 0.06, "wspace": 0.04})
    fig.patch.set_facecolor("white")

    rows = [row1, row2]
    row_labels = [args.label1, args.label2]

    for r, (imgs, lbl) in enumerate(zip(rows, row_labels)):
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        # row label on the left
        axes[r, 0].set_ylabel(lbl, fontsize=15, fontweight="bold",
                               rotation=90, labelpad=10, va="center")

    # column headers
    for c, lbl in enumerate(COL_LABELS):
        axes[0, c].set_title(lbl, fontsize=14, fontweight="bold", pad=8)

    out_path = ROOT / args.out
    fig.savefig(str(out_path), dpi=180, bbox_inches="tight",
                facecolor="white")
    print(f"\nSaved → {out_path}")
    plt.show()


if __name__ == "__main__":
    main()

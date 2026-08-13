"""
Depth-Detection Pipeline: Joint Monocular Depth Estimation and Object Detection

This module provides the main pipeline class that combines:
1. Depth-Anything for monocular depth estimation
2. Faster R-CNN for object detection
3. Linear alignment for depth calibration against ground truth

The pipeline enables 3D scene understanding from single RGB images.
"""

import os
import sys
import cv2
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field


_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PipelineConfig:
    """Configuration for the Depth-Detection Pipeline."""

    depth_anything_root: str = str(_PROJECT_ROOT / "Depth-Anything")
    detector_checkpoint: str = str(_PROJECT_ROOT / "models" / "detector_ep0.pth")
    encoder: str = "vits"  # Options: 'vits', 'vitb', 'vitl'
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    score_threshold: float = 0.5


@dataclass
class LatencyMetrics:
    """Latency timing metrics for pipeline operations (in milliseconds)."""

    total_ms: float = 0.0               # Total pipeline latency
    depth_estimation_ms: float = 0.0    # Depth model inference time
    detection_ms: float = 0.0           # Object detection time
    preprocessing_ms: float = 0.0       # Image preprocessing time
    postprocessing_ms: float = 0.0      # Post-processing (alignment, normalization, per-box)

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "total_ms": round(self.total_ms, 2),
            "depth_estimation_ms": round(self.depth_estimation_ms, 2),
            "detection_ms": round(self.detection_ms, 2),
            "preprocessing_ms": round(self.preprocessing_ms, 2),
            "postprocessing_ms": round(self.postprocessing_ms, 2),
        }

    def __str__(self) -> str:
        return (
            f"Total: {self.total_ms:.1f}ms | "
            f"Depth: {self.depth_estimation_ms:.1f}ms | "
            f"Detection: {self.detection_ms:.1f}ms | "
            f"Preprocess: {self.preprocessing_ms:.1f}ms | "
            f"Postprocess: {self.postprocessing_ms:.1f}ms"
        )


class DepthDetectionPipeline:
    """
    Joint Depth Estimation and Object Detection Pipeline.

    This pipeline combines Depth-Anything for monocular depth estimation
    with a Faster R-CNN detector fine-tuned on indoor scenes. The depth
    predictions are optionally aligned to ground truth using linear regression.

    Attributes:
        config: Pipeline configuration
        detector: Faster R-CNN detection model
        depth_model: Depth-Anything model
        depth_transform: Preprocessing transform for depth model
        id_to_class: Mapping from class IDs to class names
        device: Computation device (cuda/cpu)

    Example:
        >>> config = PipelineConfig()
        >>> pipeline = DepthDetectionPipeline(config)
        >>> results = pipeline.process_image("image.jpg")
        >>> print(results["detections"])
    """

    def __init__(self, config: PipelineConfig, class_mapping: Optional[Dict[int, str]] = None):
        """
        Initialize the pipeline.

        Args:
            config: Pipeline configuration object
            class_mapping: Optional mapping from class IDs to names.
                          If None, will use default from dataset.
        """
        self.config = config
        self.device = torch.device(config.device)

        # Add Depth-Anything to path
        if config.depth_anything_root not in sys.path:
            sys.path.insert(0, config.depth_anything_root)

        self._load_depth_model()
        self._load_detector(class_mapping)

        print(f"Pipeline initialized on {self.device}")

    def _load_depth_model(self):
        """Load the Depth-Anything model."""
        from depth_anything.dpt import DepthAnything
        from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
        from torchvision.transforms import Compose

        self.depth_model = DepthAnything.from_pretrained(
            f'LiheYoung/depth_anything_{self.config.encoder}14'
        ).to(self.device).eval()

        self.depth_transform = Compose([
            Resize(
                width=518,
                height=518,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method='lower_bound',
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            PrepareForNet(),
        ])

        print(f"Loaded Depth-Anything ({self.config.encoder})")

    def _load_detector(self, class_mapping: Optional[Dict[int, str]]):
        """Load the object detection model."""
        from .models import DetectionModel

        # Default class mapping for MYSUN dataset
        if class_mapping is None:
            # These are example classes - adjust based on your dataset
            self.id_to_class = {
                0: "background",
                1: "bed", 2: "books", 3: "ceiling", 4: "chair",
                5: "floor", 6: "furniture", 7: "objects", 8: "picture",
                9: "sofa", 10: "table", 11: "tv", 12: "wall",
                13: "window", 14: "night_stand", 15: "ottoman"
            }
        else:
            self.id_to_class = class_mapping

        # Load state dict first so we can infer num_classes directly from the
        # checkpoint, avoiding mismatches when class_mapping has more entries
        # than the model was actually trained with.
        state_dict = None
        if os.path.exists(self.config.detector_checkpoint):
            state_dict = torch.load(
                self.config.detector_checkpoint,
                map_location=self.device
            )
            # Infer num_classes from the checkpoint weights
            num_classes = state_dict[
                "detector.roi_heads.box_predictor.cls_score.bias"
            ].shape[0]
            print(f"Checkpoint has {num_classes} classes")
        else:
            num_classes = len(self.id_to_class)

        self.detector = DetectionModel(num_classes)

        if state_dict is not None:
            self.detector.load_state_dict(state_dict)
            print(f"Loaded detector from {self.config.detector_checkpoint}")
        else:
            print(f"Warning: Checkpoint not found at {self.config.detector_checkpoint}")
            print("Using randomly initialized detector weights")

        self.detector.to(self.device)
        self.detector.eval()

    def estimate_depth(
        self,
        img_np: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Estimate depth from an RGB image.

        Args:
            img_np: RGB image array [H, W, 3] in range [0, 255]
            target_size: Optional (H, W) to resize output depth map

        Returns:
            Depth map array [H, W] with relative depth values
        """
        H, W = img_np.shape[:2]
        target_size = target_size or (H, W)

        # Preprocess
        img_float = img_np.astype(np.float32) / 255.0
        img_transformed = self.depth_transform({"image": img_float})["image"]
        img_tensor = torch.from_numpy(img_transformed).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            depth_pred = self.depth_model(img_tensor)

        # Handle output dimensions
        if depth_pred.ndim == 3:
            depth_pred = depth_pred.unsqueeze(1)

        # Resize to target size
        depth_pred = F.interpolate(
            depth_pred,
            size=target_size,
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        return depth_pred

    def detect_objects(
        self,
        img_tensor: torch.Tensor,
        score_threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect objects in an image.

        Args:
            img_tensor: Image tensor [3, H, W] normalized to [0, 1]
            score_threshold: Minimum confidence score for detections

        Returns:
            Tuple of:
                - boxes: [N, 4] array of bounding boxes [x1, y1, x2, y2]
                - scores: [N] array of confidence scores
                - labels: [N] array of class labels
        """
        score_threshold = score_threshold or self.config.score_threshold

        with torch.no_grad():
            outputs = self.detector([img_tensor.to(self.device)])

        out = outputs[0]
        boxes = out["boxes"].cpu().numpy()
        scores = out["scores"].cpu().numpy()
        labels = out["labels"].cpu().numpy()

        # Filter by score
        keep = scores >= score_threshold
        return boxes[keep], scores[keep], labels[keep]

    def align_depth(
        self,
        depth_pred: np.ndarray,
        depth_gt: np.ndarray,
        min_valid_pixels: int = 100
    ) -> Tuple[np.ndarray, float, float]:
        """
        Align predicted depth to ground truth using linear regression.

        Finds scale (a) and shift (b) such that: aligned = a * pred + b

        Args:
            depth_pred: Predicted depth map [H, W]
            depth_gt: Ground truth depth map [H, W]
            min_valid_pixels: Minimum valid GT pixels for alignment

        Returns:
            Tuple of:
                - aligned depth map [H, W]
                - scale factor (a)
                - shift factor (b)
        """
        mask = depth_gt > 0

        if mask.sum() < min_valid_pixels:
            return depth_pred.copy(), 1.0, 0.0

        # Least squares: [pred, 1] @ [a, b].T = gt
        A = np.vstack([
            depth_pred[mask].ravel(),
            np.ones(mask.sum(), dtype=np.float32)
        ]).T
        y = depth_gt[mask].ravel()

        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)

        aligned = a * depth_pred + b
        return aligned, float(a), float(b)

    def normalize_depth(self, depth: np.ndarray) -> np.ndarray:
        """
        Normalize depth map to [0, 1] range.

        Args:
            depth: Depth map array [H, W]

        Returns:
            Normalized depth map [H, W] in range [0, 1]
        """
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            return (depth - d_min) / (d_max - d_min)
        return np.zeros_like(depth)

    def process_image(
        self,
        img_np: np.ndarray,
        img_tensor: torch.Tensor,
        depth_gt: Optional[np.ndarray] = None,
        score_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run the full pipeline on an image with latency tracking.

        Args:
            img_np: RGB image array [H, W, 3]
            img_tensor: Image tensor [3, H, W] normalized to [0, 1]
            depth_gt: Optional ground truth depth for alignment
            score_threshold: Detection confidence threshold

        Returns:
            Dictionary containing:
                - depth_raw: Raw depth prediction [H, W]
                - depth_aligned: Aligned depth (if GT provided)
                - depth_normalized: Normalized depth for visualization [H, W]
                - detections: List of detection dicts with depth info
                - alignment_params: (scale, shift) if alignment was done
                - latency: LatencyMetrics object with timing information
        """
        total_start = time.perf_counter()
        latency = LatencyMetrics()

        H, W = img_np.shape[:2]

        # 1. Depth estimation (with timing)
        t0 = time.perf_counter()
        depth_raw = self.estimate_depth(img_np, target_size=(H, W))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency.depth_estimation_ms = (time.perf_counter() - t0) * 1000

        # 2. Object detection (with timing)
        t0 = time.perf_counter()
        boxes, scores, labels = self.detect_objects(img_tensor, score_threshold)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency.detection_ms = (time.perf_counter() - t0) * 1000

        # 3. Post-processing (alignment, normalization, per-box depth)
        t0 = time.perf_counter()

        # Alignment (if GT provided)
        if depth_gt is not None:
            depth_aligned, scale, shift = self.align_depth(depth_raw, depth_gt)
            alignment_params = (scale, shift)
        else:
            depth_aligned = depth_raw
            alignment_params = None

        # Normalize for visualization
        depth_normalized = self.normalize_depth(depth_aligned)

        # Compute per-box depth (both raw and normalized)
        detections = []
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.astype(int)
            x1, x2 = np.clip([x1, x2], 0, W - 1)
            y1, y2 = np.clip([y1, y2], 0, H - 1)

            if x2 > x1 and y2 > y1:
                # Normalized depth (0-1 range for visualization)
                crop_norm = depth_normalized[y1:y2, x1:x2]
                mean_depth_norm = float(crop_norm.mean()) if crop_norm.size > 0 else 0.0

                # Raw/aligned depth (actual scale from model or aligned to GT)
                crop_raw = depth_aligned[y1:y2, x1:x2]
                mean_depth_raw = float(crop_raw.mean()) if crop_raw.size > 0 else 0.0

                detections.append({
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                    "score": float(score),
                    "label": int(label),
                    "class_name": self.id_to_class.get(int(label), str(label)),
                    "mean_depth": mean_depth_norm,      # Normalized 0-1
                    "mean_depth_raw": mean_depth_raw,   # Raw/aligned scale
                })

        latency.postprocessing_ms = (time.perf_counter() - t0) * 1000
        latency.total_ms = (time.perf_counter() - total_start) * 1000

        # Compute depth statistics for the raw depth map
        depth_stats = {
            "min": float(depth_raw.min()),
            "max": float(depth_raw.max()),
            "mean": float(depth_raw.mean()),
            "std": float(depth_raw.std()),
        }

        return {
            "depth_raw": depth_raw,
            "depth_aligned": depth_aligned,
            "depth_normalized": depth_normalized,
            "depth_stats": depth_stats,
            "detections": detections,
            "alignment_params": alignment_params,
            "image_size": (H, W),
            "latency": latency,
        }

    def process_image_simple(
        self,
        img_np: np.ndarray,
        score_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Simplified interface for processing a single image without GT.

        Args:
            img_np: RGB image array [H, W, 3] in range [0, 255]
            score_threshold: Detection confidence threshold

        Returns:
            Results dictionary from process_image (includes latency metrics)
        """
        # Track preprocessing time
        t0 = time.perf_counter()
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
        preprocess_ms = (time.perf_counter() - t0) * 1000

        results = self.process_image(img_np, img_tensor, score_threshold=score_threshold)

        # Add preprocessing time to latency
        results["latency"].preprocessing_ms = preprocess_ms
        results["latency"].total_ms += preprocess_ms

        return results

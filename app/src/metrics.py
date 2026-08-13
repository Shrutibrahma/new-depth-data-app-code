"""
Metrics calculation for Depth-Detection Pipeline evaluation.

This module provides comprehensive metrics for evaluating:
1. Depth estimation quality (MAE, RMSE, AbsRel, etc.)
2. Object detection accuracy (mAP, per-class metrics)
3. Joint depth-detection metrics
"""

import math
import json
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class DepthMetrics:
    """Depth estimation metrics."""
    mae: float = 0.0              # Mean Absolute Error
    rmse: float = 0.0             # Root Mean Square Error
    abs_rel: float = 0.0          # Absolute Relative Error
    sq_rel: float = 0.0           # Square Relative Error
    delta_1: float = 0.0          # % of pixels with max(d/d*, d*/d) < 1.25
    delta_2: float = 0.0          # % with threshold 1.25^2
    delta_3: float = 0.0          # % with threshold 1.25^3
    log_mae: float = 0.0          # MAE on log-transformed depth
    num_samples: int = 0          # Number of samples evaluated


@dataclass
class DetectionMetrics:
    """Object detection metrics."""
    mean_ap: float = 0.0          # Mean Average Precision
    num_detections: int = 0       # Total detections
    num_true_positives: int = 0   # Correct detections
    num_false_positives: int = 0  # Incorrect detections
    precision: float = 0.0        # TP / (TP + FP)
    recall: float = 0.0           # TP / (TP + FN)
    per_class_ap: Dict[str, float] = field(default_factory=dict)


@dataclass
class JointMetrics:
    """Combined metrics for the full pipeline."""
    depth_metrics: DepthMetrics = field(default_factory=DepthMetrics)
    detection_metrics: DetectionMetrics = field(default_factory=DetectionMetrics)
    per_box_depth_mae: float = 0.0        # MAE of mean depth per detected box
    per_box_depth_rmse: float = 0.0       # RMSE of mean depth per detected box
    per_class_depth_mae: Dict[str, float] = field(default_factory=dict)
    num_images: int = 0
    num_valid_boxes: int = 0


class MetricsCalculator:
    """
    Calculate evaluation metrics for depth estimation and object detection.

    This class provides methods to compute standard depth metrics
    (MAE, RMSE, AbsRel, δ thresholds) and detection metrics,
    as well as joint metrics for depth-aware object detection.

    Example:
        >>> calc = MetricsCalculator()
        >>> for pred, gt in dataset:
        ...     calc.add_depth_sample(pred, gt)
        ...     calc.add_detection_sample(boxes_pred, boxes_gt, labels)
        >>> metrics = calc.compute_metrics()
        >>> print(metrics.depth_metrics.mae)
    """

    def __init__(self, id_to_class: Optional[Dict[int, str]] = None):
        """
        Initialize the metrics calculator.

        Args:
            id_to_class: Optional mapping from class IDs to names
        """
        self.id_to_class = id_to_class or {}
        self.reset()

    def reset(self):
        """Reset all accumulated metrics."""
        self._depth_errors: List[Dict[str, float]] = []
        self._per_box_errors: List[Tuple[int, float, float]] = []  # (class_id, pred, gt)
        self._detection_results: List[Dict] = []

    def add_depth_sample(
        self,
        depth_pred: np.ndarray,
        depth_gt: np.ndarray,
        valid_mask: Optional[np.ndarray] = None
    ):
        """
        Add a depth prediction sample for evaluation.

        Args:
            depth_pred: Predicted depth map [H, W]
            depth_gt: Ground truth depth map [H, W]
            valid_mask: Optional mask of valid GT pixels (default: gt > 0)
        """
        if valid_mask is None:
            valid_mask = depth_gt > 0

        if valid_mask.sum() < 10:
            return

        pred = depth_pred[valid_mask].ravel()
        gt = depth_gt[valid_mask].ravel()

        # Avoid division by zero
        gt_safe = np.maximum(gt, 1e-8)
        pred_safe = np.maximum(pred, 1e-8)

        # Compute metrics for this sample
        errors = {
            "mae": float(np.mean(np.abs(pred - gt))),
            "mse": float(np.mean((pred - gt) ** 2)),
            "abs_rel": float(np.mean(np.abs(pred - gt) / gt_safe)),
            "sq_rel": float(np.mean(((pred - gt) ** 2) / gt_safe)),
            "n_pixels": int(valid_mask.sum()),
        }

        # Log metrics (avoiding log of non-positive values)
        log_pred = np.log(pred_safe)
        log_gt = np.log(gt_safe)
        errors["log_mae"] = float(np.mean(np.abs(log_pred - log_gt)))

        # Threshold metrics
        ratio = np.maximum(pred_safe / gt_safe, gt_safe / pred_safe)
        errors["delta_1"] = float(np.mean(ratio < 1.25))
        errors["delta_2"] = float(np.mean(ratio < 1.25 ** 2))
        errors["delta_3"] = float(np.mean(ratio < 1.25 ** 3))

        self._depth_errors.append(errors)

    def add_box_depth_sample(
        self,
        class_id: int,
        mean_depth_pred: float,
        mean_depth_gt: float
    ):
        """
        Add a per-box depth comparison sample.

        Args:
            class_id: Class label of the detected object
            mean_depth_pred: Mean predicted depth in the box region
            mean_depth_gt: Mean ground truth depth in the box region
        """
        self._per_box_errors.append((class_id, mean_depth_pred, mean_depth_gt))

    def add_detection_sample(
        self,
        pred_boxes: np.ndarray,
        pred_scores: np.ndarray,
        pred_labels: np.ndarray,
        gt_boxes: np.ndarray,
        gt_labels: np.ndarray,
        iou_threshold: float = 0.5
    ):
        """
        Add detection results for a single image.

        Args:
            pred_boxes: Predicted boxes [N, 4]
            pred_scores: Confidence scores [N]
            pred_labels: Predicted class labels [N]
            gt_boxes: Ground truth boxes [M, 4]
            gt_labels: Ground truth labels [M]
            iou_threshold: IoU threshold for matching
        """
        result = {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "pred_labels": pred_labels,
            "gt_boxes": gt_boxes,
            "gt_labels": gt_labels,
            "iou_threshold": iou_threshold,
        }
        self._detection_results.append(result)

    def compute_metrics(self) -> JointMetrics:
        """
        Compute all accumulated metrics.

        Returns:
            JointMetrics object containing depth, detection, and joint metrics
        """
        metrics = JointMetrics()

        # Depth metrics
        if self._depth_errors:
            metrics.depth_metrics = self._compute_depth_metrics()

        # Per-box depth metrics
        if self._per_box_errors:
            metrics.per_box_depth_mae, metrics.per_box_depth_rmse = \
                self._compute_per_box_metrics()
            metrics.per_class_depth_mae = self._compute_per_class_metrics()
            metrics.num_valid_boxes = len(self._per_box_errors)

        # Detection metrics
        if self._detection_results:
            metrics.detection_metrics = self._compute_detection_metrics()

        metrics.num_images = max(len(self._depth_errors), len(self._detection_results))

        return metrics

    def _compute_depth_metrics(self) -> DepthMetrics:
        """Compute aggregated depth metrics."""
        n = len(self._depth_errors)
        if n == 0:
            return DepthMetrics()

        # Weighted average by number of pixels
        total_pixels = sum(e["n_pixels"] for e in self._depth_errors)

        def weighted_avg(key):
            return sum(e[key] * e["n_pixels"] for e in self._depth_errors) / total_pixels

        return DepthMetrics(
            mae=weighted_avg("mae"),
            rmse=math.sqrt(weighted_avg("mse")),
            abs_rel=weighted_avg("abs_rel"),
            sq_rel=weighted_avg("sq_rel"),
            delta_1=weighted_avg("delta_1"),
            delta_2=weighted_avg("delta_2"),
            delta_3=weighted_avg("delta_3"),
            log_mae=weighted_avg("log_mae"),
            num_samples=n,
        )

    def _compute_per_box_metrics(self) -> Tuple[float, float]:
        """Compute per-box depth error metrics."""
        errors = [abs(pred - gt) for _, pred, gt in self._per_box_errors]
        mae = float(np.mean(errors))
        rmse = float(math.sqrt(np.mean(np.array(errors) ** 2)))
        return mae, rmse

    def _compute_per_class_metrics(self) -> Dict[str, float]:
        """Compute per-class depth MAE."""
        class_errors: Dict[int, List[float]] = {}

        for class_id, pred, gt in self._per_box_errors:
            if class_id not in class_errors:
                class_errors[class_id] = []
            class_errors[class_id].append(abs(pred - gt))

        result = {}
        for class_id, errors in class_errors.items():
            class_name = self.id_to_class.get(class_id, str(class_id))
            result[class_name] = float(np.mean(errors))

        return dict(sorted(result.items(), key=lambda x: x[1]))

    def _compute_detection_metrics(self) -> DetectionMetrics:
        """Compute detection metrics."""
        total_tp = 0
        total_fp = 0
        total_gt = 0

        for result in self._detection_results:
            pred_boxes = result["pred_boxes"]
            gt_boxes = result["gt_boxes"]
            iou_thresh = result["iou_threshold"]

            if len(gt_boxes) == 0:
                total_fp += len(pred_boxes)
                continue

            if len(pred_boxes) == 0:
                total_gt += len(gt_boxes)
                continue

            # Simple IoU matching
            matched_gt = set()
            for pred_box in pred_boxes:
                best_iou = 0
                best_idx = -1
                for j, gt_box in enumerate(gt_boxes):
                    if j in matched_gt:
                        continue
                    iou = self._compute_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = j

                if best_iou >= iou_thresh and best_idx >= 0:
                    total_tp += 1
                    matched_gt.add(best_idx)
                else:
                    total_fp += 1

            total_gt += len(gt_boxes)

        precision = total_tp / max(total_tp + total_fp, 1)
        recall = total_tp / max(total_gt, 1)

        return DetectionMetrics(
            num_detections=total_tp + total_fp,
            num_true_positives=total_tp,
            num_false_positives=total_fp,
            precision=precision,
            recall=recall,
        )

    @staticmethod
    def _compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter_area = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = area1 + area2 - inter_area

        return inter_area / max(union_area, 1e-8)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to a dictionary."""
        metrics = self.compute_metrics()
        return {
            "depth_metrics": asdict(metrics.depth_metrics),
            "detection_metrics": asdict(metrics.detection_metrics),
            "per_box_depth_mae": metrics.per_box_depth_mae,
            "per_box_depth_rmse": metrics.per_box_depth_rmse,
            "per_class_depth_mae": metrics.per_class_depth_mae,
            "num_images": metrics.num_images,
            "num_valid_boxes": metrics.num_valid_boxes,
        }

    def save_metrics(self, filepath: str):
        """Save metrics to a JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Metrics saved to {filepath}")

    def print_summary(self):
        """Print a formatted summary of all metrics."""
        metrics = self.compute_metrics()

        print("\n" + "=" * 60)
        print("EVALUATION METRICS SUMMARY")
        print("=" * 60)

        print("\n--- Depth Estimation Metrics ---")
        d = metrics.depth_metrics
        print(f"  Samples evaluated:  {d.num_samples}")
        print(f"  MAE:                {d.mae:.4f}")
        print(f"  RMSE:               {d.rmse:.4f}")
        print(f"  Abs Rel:            {d.abs_rel:.4f}")
        print(f"  Sq Rel:             {d.sq_rel:.4f}")
        print(f"  Log MAE:            {d.log_mae:.4f}")
        print(f"  δ < 1.25:           {d.delta_1:.4f} ({d.delta_1*100:.1f}%)")
        print(f"  δ < 1.25²:          {d.delta_2:.4f} ({d.delta_2*100:.1f}%)")
        print(f"  δ < 1.25³:          {d.delta_3:.4f} ({d.delta_3*100:.1f}%)")

        print("\n--- Per-Box Depth Metrics ---")
        print(f"  Valid boxes:        {metrics.num_valid_boxes}")
        print(f"  Per-box MAE:        {metrics.per_box_depth_mae:.4f}")
        print(f"  Per-box RMSE:       {metrics.per_box_depth_rmse:.4f}")

        if metrics.per_class_depth_mae:
            print("\n  Per-class MAE (sorted by error):")
            for cls_name, mae in metrics.per_class_depth_mae.items():
                print(f"    {cls_name:20s}: {mae:.4f}")

        print("\n--- Detection Metrics ---")
        det = metrics.detection_metrics
        print(f"  Total detections:   {det.num_detections}")
        print(f"  True positives:     {det.num_true_positives}")
        print(f"  False positives:    {det.num_false_positives}")
        print(f"  Precision:          {det.precision:.4f}")
        print(f"  Recall:             {det.recall:.4f}")

        print("\n" + "=" * 60)

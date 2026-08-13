"""
Depth-Detection Pipeline - Joint Depth Estimation and Object Detection

This package provides a unified pipeline combining:
- Depth-Anything for monocular depth estimation
- Faster R-CNN for object detection
- Linear alignment for depth calibration

Author: Research Project
"""

__version__ = "1.0.0"
__author__ = "Research Project"

from .pipeline import DepthDetectionPipeline, PipelineConfig, LatencyMetrics
from .models import DetectionModel
from .metrics import MetricsCalculator
from .utils import load_image, visualize_results

__all__ = [
    "DepthDetectionPipeline",
    "PipelineConfig",
    "LatencyMetrics",
    "DetectionModel",
    "MetricsCalculator",
    "load_image",
    "visualize_results",
]

"""
Dataset classes for the Depth-Detection Pipeline.

Provides:
- JointDataset: Dataset for training/evaluation with depth + detection annotations
- DatasetInfo: Information about the dataset structure
"""

import os
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Tuple, Optional, Any


class JointDataset(Dataset):
    """
    Dataset for joint depth estimation and object detection.

    Loads images with corresponding depth maps and bounding box annotations
    from a JSON annotation file.

    Attributes:
        data: List of sample dictionaries from JSON
        root: Root directory for image/depth paths
        class_to_id: Mapping from class names to IDs
        id_to_class: Reverse mapping from IDs to class names
        depth_npy_dir: Optional directory containing NPY depth files (metric depth in mm)
        depth_scale_mm: Scale factor for depth (1000.0 for mm to meters)

    Example:
        >>> ds = JointDataset("info.json", "/path/to/data")
        >>> img, target = ds[0]
        >>> print(target["boxes"].shape)  # [N, 4]
        >>> print(target["depth"].shape)  # [1, H, W]
    """

    def __init__(self, json_path: str, root_dir: str, depth_npy_dir: str = None, depth_scale_mm: float = None):
        """
        Initialize the dataset.

        Args:
            json_path: Path to the JSON annotation file
            root_dir: Root directory containing images and depth maps
            depth_npy_dir: Optional directory containing NPY depth files with metric depth (mm)
            depth_scale_mm: Scale factor for converting depth to meters (e.g., 1000.0 for mm)
        """
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.root = root_dir
        self.depth_npy_dir = depth_npy_dir
        self.depth_scale_mm = depth_scale_mm  # If set, depth values are divided by this to get meters

        # Build class mapping
        classes = set()
        for item in self.data:
            for ann in item['annotations']:
                classes.add(ann['classname'])

        self.class_to_id = {name: i + 1 for i, name in enumerate(sorted(classes))}
        self.class_to_id['background'] = 0
        self.id_to_class = {v: k for k, v in self.class_to_id.items()}

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Get a sample by index.

        Args:
            idx: Sample index

        Returns:
            Tuple of:
                - img_tensor: Image tensor [3, H, W] normalized to [0, 1]
                - target: Dictionary with keys:
                    - boxes: [N, 4] tensor of bounding boxes
                    - labels: [N] tensor of class labels
                    - image_id: tensor([idx])
                    - depth: [1, H, W] depth map tensor
        """
        item = self.data[idx]
        img_path = os.path.join(self.root, item['image'])

        # Load image with error handling
        img = self._load_image(img_path)
        h, w = img.shape[:2]

        # Load depth map
        depth_key = 'depth_bfx' if 'depth_bfx' in item else 'depth'
        depth_path = os.path.join(self.root, item[depth_key])
        depth = self._load_depth(depth_path, h, w, image_name=item['image'])

        # Parse annotations
        boxes, labels = self._parse_annotations(item['annotations'], h, w)

        # Convert to tensors
        img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        depth_t = torch.from_numpy(depth).unsqueeze(0).float()

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "depth": depth_t,
            "image_path": item['image'],
            "depth_path": item[depth_key],
        }

        return img_t, target

    def _load_image(self, img_path: str) -> np.ndarray:
        """Load and convert image to RGB."""
        try:
            img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        except Exception as e:
            print(f"[ERROR] OpenCV exception reading {img_path}: {e}")
            img = None

        if img is None:
            print(f"[WARN] Could not load image: {img_path}. Using dummy.")
            return np.zeros((512, 512, 3), dtype=np.uint8)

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
            print(f"[WARN] Unexpected shape {img.shape}, using dummy.")
            return np.zeros((512, 512, 3), dtype=np.uint8)

        return img

    def _load_depth(self, depth_path: str, h: int, w: int, image_name: str = None) -> np.ndarray:
        """
        Load depth map from PNG or NPY file.

        Args:
            depth_path: Path to the PNG depth file
            h: Target height
            w: Target width
            image_name: Image filename (used to find corresponding NPY file)

        Returns:
            Depth map as float32 array. If depth_scale_mm is set, values are in meters.
            Otherwise, values are normalized to 0-1 range.
        """
        # If metadata already points at an NPY file, load it directly.
        if depth_path.lower().endswith(".npy") and os.path.exists(depth_path):
            depth = np.load(depth_path).astype(np.float32)

            if self.depth_scale_mm:
                # 65535 (uint16 max) typically means no measurement / saturated.
                invalid_mask = (depth <= 0) | (depth >= 65535)
                depth = depth / self.depth_scale_mm
                depth[invalid_mask] = 0.0
                depth = np.clip(depth, 0.0, 20.0)
            else:
                if depth.max() > 0:
                    depth = depth / depth.max()

            return np.nan_to_num(depth)

        # Try loading from NPY file if depth_npy_dir is configured
        if self.depth_npy_dir and image_name:
            # Extract timestamp from image name (e.g., "00000.jpg" -> "00000")
            base_name = os.path.splitext(os.path.basename(image_name))[0]
            npy_candidates = [
                os.path.join(self.depth_npy_dir, f"{base_name}_depth.npy"),
                os.path.join(self.depth_npy_dir, f"{base_name}.npy"),
            ]

            for npy_path in npy_candidates:
                if os.path.exists(npy_path):
                    depth = np.load(npy_path).astype(np.float32)

                    if self.depth_scale_mm:
                        # Convert to meters and filter invalid values
                        # 65535 (uint16 max) typically means no measurement / saturated
                        invalid_mask = (depth <= 0) | (depth >= 65535)
                        depth = depth / self.depth_scale_mm
                        depth[invalid_mask] = 0.0
                        # Clamp to reasonable range (0.0m to 20m)
                        depth = np.clip(depth, 0.0, 20.0)
                    else:
                        # Normalize to 0-1 if no scale specified
                        if depth.max() > 0:
                            depth = depth / depth.max()

                    return np.nan_to_num(depth)

        # Fallback to PNG loading
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        if depth is None:
            return np.zeros((h, w), dtype=np.float32)

        depth = depth.astype(np.float32)

        if self.depth_scale_mm:
            # If depth_scale_mm is set but loading from PNG, try to preserve scale
            # Note: 8-bit PNGs have already lost precision, this is approximate
            invalid_mask = (depth <= 0) | (depth >= 255)
            depth = depth / self.depth_scale_mm
            depth[invalid_mask] = 0.0
        else:
            # Normalize to 0-1 (original behavior)
            if depth.max() > 0:
                depth = depth / depth.max()

        depth = np.nan_to_num(depth)
        return depth

    def _parse_annotations(
        self,
        annotations: List[Dict],
        h: int,
        w: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parse bounding box annotations."""
        boxes, labels = [], []

        for ann in annotations:
            x, y, bw, bh = ann['bbox']
            x1 = np.clip(x, 0, w - 1)
            y1 = np.clip(y, 0, h - 1)
            x2 = np.clip(x + bw, 0, w - 1)
            y2 = np.clip(y + bh, 0, h - 1)

            if (x2 - x1) > 1 and (y2 - y1) > 1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.class_to_id[ann['classname']])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        return boxes, labels

    def get_class_mapping(self) -> Dict[int, str]:
        """Get the mapping from class IDs to names."""
        return self.id_to_class.copy()

    def get_num_classes(self) -> int:
        """Get the total number of classes including background."""
        return len(self.class_to_id)

    def get_sample_info(self, idx: int) -> Dict[str, Any]:
        """Get metadata about a sample without loading images."""
        item = self.data[idx]
        return {
            "index": idx,
            "image_path": item['image'],
            "depth_path": item.get('depth_bfx', item['depth']),
            "num_annotations": len(item['annotations']),
            "classes": [ann['classname'] for ann in item['annotations']],
        }


class DatasetInfo:
    """
    Utility class for dataset statistics and information.

    Example:
        >>> info = DatasetInfo(dataset)
        >>> info.print_summary()
    """

    def __init__(self, dataset: JointDataset):
        """Initialize with a dataset instance."""
        self.dataset = dataset
        self._compute_stats()

    def _compute_stats(self):
        """Compute dataset statistics."""
        self.num_samples = len(self.dataset)
        self.num_classes = self.dataset.get_num_classes()
        self.class_mapping = self.dataset.get_class_mapping()

        # Count annotations per class
        self.class_counts = {name: 0 for name in self.dataset.class_to_id}
        total_boxes = 0

        for item in self.dataset.data:
            for ann in item['annotations']:
                self.class_counts[ann['classname']] += 1
                total_boxes += 1

        self.total_annotations = total_boxes
        self.avg_annotations_per_image = total_boxes / max(self.num_samples, 1)

    def print_summary(self):
        """Print a formatted summary of dataset statistics."""
        print("\n" + "=" * 50)
        print("DATASET SUMMARY")
        print("=" * 50)
        print(f"Total samples:            {self.num_samples}")
        print(f"Number of classes:        {self.num_classes}")
        print(f"Total annotations:        {self.total_annotations}")
        print(f"Avg annotations/image:    {self.avg_annotations_per_image:.2f}")

        print("\nClass distribution:")
        sorted_counts = sorted(
            self.class_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        for name, count in sorted_counts:
            if count > 0:
                pct = 100 * count / max(self.total_annotations, 1)
                print(f"  {name:20s}: {count:6d} ({pct:5.1f}%)")

        print("=" * 50)

    def to_dict(self) -> Dict[str, Any]:
        """Convert stats to dictionary."""
        return {
            "num_samples": self.num_samples,
            "num_classes": self.num_classes,
            "total_annotations": self.total_annotations,
            "avg_annotations_per_image": self.avg_annotations_per_image,
            "class_counts": self.class_counts,
            "class_mapping": {str(k): v for k, v in self.class_mapping.items()},
        }

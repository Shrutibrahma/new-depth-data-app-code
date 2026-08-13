# Depth-Detection Pipeline

**Joint Monocular Depth Estimation and Object Detection for 3D Scene Understanding**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-FF4B4B.svg)](https://streamlit.io/)

---

## Overview

This project combines state-of-the-art monocular depth estimation with object detection to enable comprehensive 3D scene understanding from single RGB images. The pipeline integrates:

- **[Depth-Anything](https://github.com/LiheYoung/Depth-Anything)** (CVPR 2024) for relative depth estimation
- **Faster R-CNN** with ResNet50-FPN backbone, fine-tuned for indoor scene object detection
- **Linear depth alignment** to calibrate predictions against ground truth

### Key Features

- Single RGB image input -> depth map + object detections with per-object depth
- Interactive Streamlit web interface for easy experimentation
- **Real-time latency tracking** for performance monitoring
- Comprehensive evaluation metrics for depth and detection quality
- Support for multiple depth model sizes (ViT-S/B/L)
- Modular, extensible Python codebase

---

## Architecture

```
                         Input RGB Image
                              |
              +---------------+---------------+
              v                               v
+-------------------------+     +-----------------------------+
|     Depth-Anything      |     |   Faster R-CNN Detector     |
|    (ViT-S/B/L + DPT)    |     |   (ResNet50-FPN backbone)   |
+------------+------------+     +--------------+--------------+
             |                                 |
             v                                 v
+-------------------------+     +-----------------------------+
|   Raw Depth Map [H,W]   |     |  Boxes, Labels, Scores      |
+------------+------------+     +--------------+--------------+
             |                                 |
             +---------------+-----------------+
                             v
               +-----------------------------+
               |   Per-Box Depth Analysis    |
               |   + Latency Metrics         |
               +-------------+---------------+
                             |
                             v
               +-----------------------------+
               |     Final Results:          |
               |  - Depth map (aligned)      |
               |  - Detections with depth    |
               |  - Latency breakdown        |
               +-----------------------------+
```

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ GPU memory for ViT-B, 16GB+ for ViT-L

### Setup

1. **Clone/navigate to the project:**
   ```bash
   cd /home/purview/Documents/depth/showcase
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify Depth-Anything is available:**
   ```bash
   # The Depth-Anything repo should be at:
   # /home/purview/Documents/depth/showcase/Depth-Anything
   ```

4. **Verify model checkpoints:**
   ```bash
   # Detector checkpoint should be at:
   # /home/purview/Documents/depth/showcase/models/detector_ep0.pth
   ```

---

## Quick Start

### 1. Streamlit Web Interface

Launch the interactive web application:

```bash
cd /home/purview/Documents/depth/showcase
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

**Features:**
- Upload any image for analysis
- Adjust detection confidence threshold
- Choose depth model encoder size
- **View real-time latency metrics**
- Download depth maps, annotated images, and JSON results

### 2. Python API

```python
from src.pipeline import DepthDetectionPipeline, PipelineConfig
from src.utils import load_image, visualize_results

# Initialize pipeline
config = PipelineConfig(encoder="vits")
pipeline = DepthDetectionPipeline(config)

# Process an image
img_np, img_tensor = load_image("your_image.jpg")
results = pipeline.process_image_simple(img_np)

# Access results
depth_map = results["depth_normalized"]  # [H, W] array
detections = results["detections"]        # List of detection dicts
latency = results["latency"]              # LatencyMetrics object

# Print latency breakdown
print(f"Total: {latency.total_ms:.1f}ms")
print(f"  Depth estimation: {latency.depth_estimation_ms:.1f}ms")
print(f"  Object detection: {latency.detection_ms:.1f}ms")
print(f"  Preprocessing: {latency.preprocessing_ms:.1f}ms")
print(f"  Post-processing: {latency.postprocessing_ms:.1f}ms")

for det in detections:
    print(f"{det['class_name']}: {det['score']:.2f}, depth: {det['mean_depth']:.3f}")
```

### 3. Run Evaluation

Evaluate on the MYSUN dataset:

```bash
python evaluate.py --num_images 100 --score_threshold 0.5 --save_visualizations
```

Results will be saved to `results/`:
- `metrics.json` - Full evaluation metrics
- `*.png` - Visualization plots
- `dataset_info.json` - Dataset statistics

---

## Project Structure

```
showcase/
├── app.py                 # Streamlit web application
├── evaluate.py            # Evaluation script
├── requirements.txt       # Python dependencies
├── README.md              # This file
│
├── src/                   # Source code
│   ├── __init__.py
│   ├── pipeline.py        # Main pipeline class + LatencyMetrics
│   ├── models.py          # Detection model definitions
│   ├── dataset.py         # Dataset loading utilities
│   ├── metrics.py         # Evaluation metrics
│   └── utils.py           # Visualization & utilities
│
├── documents/             # Documentation
│   ├── methodology.md     # Technical methodology
│   ├── api_reference.md   # API documentation
│   └── evaluation.md      # Evaluation details
│
├── results/               # Evaluation outputs
│   └── (generated files)
│
└── assets/                # Static assets
    └── (example images)
```

---

## Latency Metrics

The pipeline tracks detailed latency for each processing stage:

| Stage | Description |
|-------|-------------|
| `preprocessing_ms` | Image loading and tensor conversion |
| `depth_estimation_ms` | Depth-Anything inference time |
| `detection_ms` | Faster R-CNN inference time |
| `postprocessing_ms` | Alignment, normalization, per-box depth |
| `total_ms` | End-to-end pipeline latency |

### Typical Latency (RTX 3080, 640x480 image)

| Encoder | Depth | Detection | Total |
|---------|-------|-----------|-------|
| ViT-S   | ~25ms | ~35ms     | ~65ms |
| ViT-B   | ~45ms | ~35ms     | ~85ms |
| ViT-L   | ~90ms | ~35ms     | ~130ms |

---

## Evaluation Metrics

### Depth Estimation

| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Square Error |
| AbsRel | Absolute Relative Error: mean(\|pred - gt\| / gt) |
| SqRel | Square Relative Error |
| delta < 1.25 | % pixels where max(pred/gt, gt/pred) < 1.25 |
| delta < 1.25^2 | % pixels with threshold 1.5625 |
| delta < 1.25^3 | % pixels with threshold 1.953 |

### Object Detection

| Metric | Description |
|--------|-------------|
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| Per-box Depth MAE | Mean error in per-object depth |

---

## Model Details

### Depth-Anything

- **Paper:** "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data" (CVPR 2024)
- **Training:** 62M+ unlabeled images with pseudo-labels
- **Encoders:** ViT-S (24.8M), ViT-B (97.5M), ViT-L (335.3M)
- **Output:** Relative (scale-invariant) depth

### Faster R-CNN Detector

- **Backbone:** ResNet50 with Feature Pyramid Network (FPN)
- **Training:** Fine-tuned on MYSUN indoor scene dataset
- **Classes:** ~15 indoor object categories (bed, chair, table, etc.)
- **Checkpoint:** `detector_ep0.pth`

---

## Configuration

### PipelineConfig Options

```python
@dataclass
class PipelineConfig:
    depth_anything_root: str   # Path to Depth-Anything repo
    detector_checkpoint: str   # Path to detector .pth file
    encoder: str = "vits"      # "vits", "vitb", or "vitl"
    device: str = "cuda"       # "cuda" or "cpu"
    score_threshold: float = 0.5  # Detection confidence threshold
```

### Encoder Comparison

| Encoder | Parameters | Speed | Quality |
|---------|------------|-------|---------|
| ViT-S   | 24.8M      | Fast  | Good    |
| ViT-B   | 97.5M      | Medium| Better  |
| ViT-L   | 335.3M     | Slow  | Best    |

---

## Dataset: MYSUN

The model is trained and evaluated on the MYSUN indoor scene dataset:

- **Images:** 10,335 RGB images
- **Depth:** Ground truth depth maps (raw + bilateral filtered)
- **Annotations:** Bounding boxes with class labels
- **Classes:** bed, chair, table, sofa, tv, window, etc.

---

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@inproceedings{depthanything2024,
    title={Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data},
    author={Yang, Lihe and others},
    booktitle={CVPR},
    year={2024}
}

@inproceedings{fasterrcnn2015,
    title={Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks},
    author={Ren, Shaoqing and He, Kaiming and Girshick, Ross and Sun, Jian},
    booktitle={NeurIPS},
    year={2015}
}
```

---

## License

This project is for research purposes. Please check the licenses of the underlying models:
- Depth-Anything: Apache 2.0
- torchvision (Faster R-CNN): BSD-3-Clause

---

## Acknowledgments

- [Depth-Anything](https://github.com/LiheYoung/Depth-Anything) team for the depth estimation model
- [torchvision](https://pytorch.org/vision/) for the Faster R-CNN implementation
- MYSUN dataset creators

# Evaluation Guide

This document explains how to run evaluation and interpret the results.

## Quick Start

Run evaluation with default settings:

```bash
cd /home/purview/Documents/depth/showcase
python evaluate.py
```

## Command Line Options

```bash
python evaluate.py [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--num_images` | 100 | Number of images to evaluate |
| `--score_threshold` | 0.5 | Detection confidence threshold |
| `--encoder` | vits | Depth model encoder (vits/vitb/vitl) |
| `--output_dir` | results | Directory for output files |
| `--seed` | 42 | Random seed for reproducibility |
| `--save_visualizations` | False | Save sample visualizations |
| `--device` | auto | Device (cuda/cpu) |

### Examples

```bash
# Quick evaluation (50 images, fast encoder)
python evaluate.py --num_images 50 --encoder vits

# Full evaluation with visualizations
python evaluate.py --num_images 500 --save_visualizations --encoder vitb

# CPU-only evaluation
python evaluate.py --device cpu --num_images 25
```

## Output Files

After evaluation, the `results/` directory contains:

```
results/
├── metrics.json              # Complete metrics in JSON format
├── dataset_info.json         # Dataset statistics
├── depth_metrics_summary.png # Depth metrics bar chart
├── per_class_depth_mae.png   # Per-class depth MAE chart
├── detection_metrics.png     # Detection precision/recall
└── sample_*.png              # Sample visualizations (if --save_visualizations)
```

## Understanding the Metrics

### Depth Estimation Metrics

#### MAE (Mean Absolute Error)
- **What:** Average absolute difference between predicted and GT depth
- **Good values:** Lower is better, typically < 0.1 for normalized depth
- **Use case:** General accuracy measure

#### RMSE (Root Mean Square Error)
- **What:** Square root of average squared error
- **Good values:** Lower is better
- **Use case:** Penalizes large errors more than MAE

#### AbsRel (Absolute Relative Error)
- **What:** MAE normalized by ground truth: mean(|pred - gt| / gt)
- **Good values:** < 0.15 is good, < 0.10 is excellent
- **Use case:** Scale-invariant accuracy

#### SqRel (Square Relative Error)
- **What:** Squared error normalized by ground truth
- **Good values:** < 0.05 is good
- **Use case:** Penalizes large relative errors

#### Delta Thresholds (delta_1, delta_2, delta_3)
- **What:** Percentage of pixels within threshold
  - delta_1: max(pred/gt, gt/pred) < 1.25
  - delta_2: < 1.25^2 (1.5625)
  - delta_3: < 1.25^3 (1.953)
- **Good values:** Higher is better (0-1 range, often reported as %)
  - delta_1 > 0.85 is good
  - delta_2 > 0.95 is good
  - delta_3 > 0.98 is good
- **Use case:** Measures prediction accuracy within tolerances

### Per-Box Depth Metrics

#### Per-box MAE
- **What:** MAE of mean depth values within detected bounding boxes
- **Good values:** < 0.1 for normalized depth
- **Use case:** How well depth estimates correspond to objects

#### Per-class MAE
- **What:** MAE broken down by object class
- **Use case:** Identify which object types have better/worse depth

### Detection Metrics

#### Precision
- **What:** TP / (TP + FP) - fraction of detections that are correct
- **Good values:** > 0.7 is good, > 0.9 is excellent
- **Use case:** Measures detection quality

#### Recall
- **What:** TP / (TP + FN) - fraction of GT objects detected
- **Good values:** > 0.6 is good, > 0.8 is excellent
- **Use case:** Measures detection completeness

## Interpreting Results

### Sample Output

```
============================================================
EVALUATION METRICS SUMMARY
============================================================

--- Depth Estimation Metrics ---
  Samples evaluated:  100
  MAE:                0.0823
  RMSE:               0.1245
  Abs Rel:            0.1156
  Sq Rel:             0.0342
  Log MAE:            0.0912
  delta < 1.25:       0.8734 (87.3%)
  delta < 1.25^2:     0.9521 (95.2%)
  delta < 1.25^3:     0.9812 (98.1%)

--- Per-Box Depth Metrics ---
  Valid boxes:        847
  Per-box MAE:        0.0654
  Per-box RMSE:       0.0923

  Per-class MAE (sorted by error):
    table               : 0.0412
    chair               : 0.0523
    bed                 : 0.0589
    sofa                : 0.0634
    ...

--- Detection Metrics ---
  Total detections:   892
  True positives:     721
  False positives:    171
  Precision:          0.8083
  Recall:             0.7234
```

### What This Tells Us

1. **Depth accuracy:** delta_1 = 87.3% means 87% of pixels have predictions within 25% of ground truth
2. **Per-box accuracy:** Objects have mean depth error of 0.065 on average
3. **Best classes:** Tables have lowest depth error (0.041)
4. **Detection:** 80% precision, 72% recall - good but room for improvement

## Benchmarking Latency

The pipeline includes latency metrics. To benchmark:

```python
from src.pipeline import DepthDetectionPipeline, PipelineConfig
from src.utils import load_image
import numpy as np

config = PipelineConfig(encoder="vits")
pipeline = DepthDetectionPipeline(config)

img_np, _ = load_image("test.jpg")

# Warmup
for _ in range(5):
    _ = pipeline.process_image_simple(img_np)

# Benchmark
latencies = []
for _ in range(50):
    results = pipeline.process_image_simple(img_np)
    latencies.append(results["latency"].total_ms)

print(f"Mean latency: {np.mean(latencies):.1f}ms")
print(f"Std latency: {np.std(latencies):.1f}ms")
print(f"Min/Max: {np.min(latencies):.1f}ms / {np.max(latencies):.1f}ms")
```

### Expected Latency (RTX 3080, 640x480)

| Encoder | Depth | Detection | Total |
|---------|-------|-----------|-------|
| ViT-S   | ~25ms | ~35ms     | ~65ms |
| ViT-B   | ~45ms | ~35ms     | ~85ms |
| ViT-L   | ~90ms | ~35ms     | ~130ms |

## Troubleshooting

### Low Depth Accuracy

1. **Check alignment:** Ensure ground truth depth is valid
2. **Image quality:** Blurry or low-light images reduce accuracy
3. **Domain shift:** Model trained on different data

### Low Detection Performance

1. **Threshold:** Try lowering score_threshold
2. **Class mismatch:** Check if classes match training data
3. **Image size:** Very small objects may be missed

### Slow Performance

1. **Use smaller encoder:** vits instead of vitl
2. **Check GPU usage:** Ensure CUDA is being used
3. **Image size:** Larger images take longer

## Comparing Models

To compare different encoder sizes:

```bash
# Run evaluation for each encoder
python evaluate.py --encoder vits --output_dir results_vits
python evaluate.py --encoder vitb --output_dir results_vitb
python evaluate.py --encoder vitl --output_dir results_vitl

# Compare metrics.json files
```

## Custom Evaluation

For custom datasets, create a JSON file with format:

```json
[
  {
    "image": "images/0001.jpg",
    "depth": "depth/0001.png",
    "annotations": [
      {"classname": "chair", "bbox": [100, 150, 80, 120]}
    ]
  }
]
```

Then modify the dataset paths in evaluate.py.

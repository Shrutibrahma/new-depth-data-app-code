# API Reference

Complete API documentation for the Depth-Detection Pipeline.

---

## Core Classes

### `PipelineConfig`

Configuration dataclass for the pipeline.

```python
from src.pipeline import PipelineConfig

config = PipelineConfig(
    depth_anything_root="/path/to/Depth-Anything",
    detector_checkpoint="/path/to/detector.pth",
    encoder="vits",           # "vits", "vitb", or "vitl"
    device="cuda",            # "cuda" or "cpu"
    score_threshold=0.5       # Detection confidence threshold
)
```

**Attributes:**

| Attribute | Type | Default | Description |
|-----------|------|---------|-------------|
| `depth_anything_root` | str | Required | Path to Depth-Anything repository |
| `detector_checkpoint` | str | Required | Path to detector checkpoint (.pth) |
| `encoder` | str | "vits" | Depth model encoder size |
| `device` | str | auto | Computation device |
| `score_threshold` | float | 0.5 | Detection confidence threshold |

---

### `LatencyMetrics`

Dataclass for tracking pipeline latency.

```python
from src.pipeline import LatencyMetrics

# Typically accessed from results, not created directly
results = pipeline.process_image_simple(img)
latency = results["latency"]

print(latency.total_ms)           # Total time in ms
print(latency.depth_estimation_ms)
print(latency.detection_ms)
print(latency.preprocessing_ms)
print(latency.postprocessing_ms)

# Convert to dict
latency_dict = latency.to_dict()

# String representation
print(str(latency))
```

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `total_ms` | float | Total pipeline latency (ms) |
| `depth_estimation_ms` | float | Depth model inference time (ms) |
| `detection_ms` | float | Object detection time (ms) |
| `preprocessing_ms` | float | Image preprocessing time (ms) |
| `postprocessing_ms` | float | Post-processing time (ms) |

**Methods:**

| Method | Returns | Description |
|--------|---------|-------------|
| `to_dict()` | Dict[str, float] | Convert to dictionary |
| `__str__()` | str | Human-readable string |

---

### `DepthDetectionPipeline`

Main pipeline class combining depth estimation and object detection.

```python
from src.pipeline import DepthDetectionPipeline, PipelineConfig

config = PipelineConfig(...)
pipeline = DepthDetectionPipeline(config, class_mapping=None)
```

**Constructor Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config` | PipelineConfig | Required | Pipeline configuration |
| `class_mapping` | Dict[int, str] | None | Class ID to name mapping |

**Attributes:**

| Attribute | Type | Description |
|-----------|------|-------------|
| `config` | PipelineConfig | Configuration object |
| `device` | torch.device | Computation device |
| `detector` | DetectionModel | Object detection model |
| `depth_model` | DepthAnything | Depth estimation model |
| `id_to_class` | Dict[int, str] | Class ID to name mapping |

---

#### `process_image_simple()`

Simplified interface for processing a single image.

```python
results = pipeline.process_image_simple(
    img_np,                    # RGB image array [H, W, 3]
    score_threshold=0.5        # Detection confidence threshold
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `img_np` | np.ndarray | Required | RGB image [H, W, 3], uint8 (0-255) |
| `score_threshold` | float | 0.5 | Minimum detection confidence |

**Returns:** `Dict[str, Any]` with keys:

| Key | Type | Description |
|-----|------|-------------|
| `depth_raw` | np.ndarray | Raw depth prediction [H, W] |
| `depth_aligned` | np.ndarray | Aligned depth [H, W] |
| `depth_normalized` | np.ndarray | Normalized depth [H, W], range [0, 1] |
| `detections` | List[Dict] | List of detection dictionaries |
| `alignment_params` | Tuple | (scale, shift) or None |
| `image_size` | Tuple[int, int] | (height, width) |
| `latency` | LatencyMetrics | Timing information |

**Detection dictionary format:**

```python
{
    "box": [x1, y1, x2, y2],   # Bounding box coordinates
    "score": 0.95,             # Confidence score
    "label": 4,                # Class ID
    "class_name": "chair",     # Class name
    "mean_depth": 0.45,        # Mean depth in box region
}
```

---

#### `process_image()`

Full interface with optional ground truth for alignment.

```python
results = pipeline.process_image(
    img_np,                    # RGB image [H, W, 3]
    img_tensor,                # Image tensor [3, H, W]
    depth_gt=None,             # Optional ground truth depth
    score_threshold=None       # Uses config default if None
)
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `img_np` | np.ndarray | Required | RGB image [H, W, 3] |
| `img_tensor` | torch.Tensor | Required | Normalized tensor [3, H, W] |
| `depth_gt` | np.ndarray | None | Ground truth depth for alignment |
| `score_threshold` | float | None | Detection threshold |

---

#### `estimate_depth()`

Estimate depth from an RGB image.

```python
depth_map = pipeline.estimate_depth(
    img_np,                    # RGB image [H, W, 3]
    target_size=(480, 640)     # Optional output size (H, W)
)
```

**Returns:** `np.ndarray` - Depth map [H, W]

---

#### `detect_objects()`

Detect objects in an image.

```python
boxes, scores, labels = pipeline.detect_objects(
    img_tensor,                # Image tensor [3, H, W]
    score_threshold=0.5        # Confidence threshold
)
```

**Returns:**
- `boxes`: np.ndarray [N, 4] - Bounding boxes
- `scores`: np.ndarray [N] - Confidence scores
- `labels`: np.ndarray [N] - Class labels

---

#### `align_depth()`

Align predicted depth to ground truth.

```python
aligned, scale, shift = pipeline.align_depth(
    depth_pred,                # Predicted depth [H, W]
    depth_gt,                  # Ground truth depth [H, W]
    min_valid_pixels=100       # Minimum GT pixels for alignment
)
```

**Returns:**
- `aligned`: np.ndarray - Aligned depth map
- `scale`: float - Scale factor (a)
- `shift`: float - Shift factor (b)

---

### `DetectionModel`

Faster R-CNN based object detector.

```python
from src.models import DetectionModel

model = DetectionModel(num_classes=16)
model.load_state_dict(torch.load("checkpoint.pth"))
model.eval()

outputs = model([img_tensor])
```

---

### `MetricsCalculator`

Calculate evaluation metrics.

```python
from src.metrics import MetricsCalculator

calc = MetricsCalculator(id_to_class={0: "bg", 1: "chair"})

# Add samples
calc.add_depth_sample(depth_pred, depth_gt)
calc.add_box_depth_sample(class_id=1, mean_pred=0.5, mean_gt=0.48)

# Compute and display
calc.print_summary()
calc.save_metrics("metrics.json")
```

**Methods:**

| Method | Description |
|--------|-------------|
| `add_depth_sample(pred, gt)` | Add depth evaluation sample |
| `add_box_depth_sample(cls, pred, gt)` | Add per-box depth sample |
| `add_detection_sample(...)` | Add detection evaluation sample |
| `compute_metrics()` | Compute all metrics |
| `print_summary()` | Print formatted summary |
| `save_metrics(path)` | Save to JSON file |
| `to_dict()` | Convert to dictionary |

---

### `JointDataset`

Dataset for loading images with depth and detection annotations.

```python
from src.dataset import JointDataset

dataset = JointDataset(
    json_path="/path/to/info.json",
    root_dir="/path/to/data/"
)

img_tensor, target = dataset[0]

# Target contains:
# - boxes: [N, 4] tensor
# - labels: [N] tensor
# - depth: [1, H, W] tensor
# - image_id: tensor([idx])
```

---

## Utility Functions

### `load_image()`

Load and preprocess an image file.

```python
from src.utils import load_image

img_np, img_tensor = load_image("/path/to/image.jpg")
```

**Returns:**
- `img_np`: np.ndarray [H, W, 3] - RGB uint8
- `img_tensor`: torch.Tensor [3, H, W] - Normalized float

---

### `load_image_from_bytes()`

Load image from bytes (for Streamlit uploads).

```python
from src.utils import load_image_from_bytes

img_np, img_tensor = load_image_from_bytes(uploaded_file.read())
```

---

### `visualize_results()`

Create visualization of results.

```python
from src.utils import visualize_results

fig = visualize_results(
    img_np,                    # RGB image
    depth_map,                 # Depth map
    detections,                # Detection list
    id_to_class,               # Class mapping
    save_path="result.png",    # Optional save path
    figsize=(16, 6)            # Figure size
)
```

---

### `visualize_comparison()`

Create 3-panel comparison visualization.

```python
from src.utils import visualize_comparison

fig = visualize_comparison(
    img_np,
    depth_pred,
    depth_gt,
    detections,
    id_to_class,
    save_path="comparison.png"
)
```

---

## Example Usage

### Basic Inference

```python
from src.pipeline import DepthDetectionPipeline, PipelineConfig
from src.utils import load_image

# Setup
config = PipelineConfig(
    depth_anything_root="/home/purview/Documents/depth/showcase/Depth-Anything",
    detector_checkpoint="/home/purview/Documents/depth/showcase/models/detector_ep0.pth",
    encoder="vits"
)
pipeline = DepthDetectionPipeline(config)

# Load and process
img_np, _ = load_image("test_image.jpg")
results = pipeline.process_image_simple(img_np, score_threshold=0.5)

# Access results
print(f"Found {len(results['detections'])} objects")
print(f"Processing took {results['latency'].total_ms:.1f}ms")

for det in results["detections"]:
    print(f"  {det['class_name']}: conf={det['score']:.2f}, depth={det['mean_depth']:.3f}")
```

### Batch Evaluation

```python
from src.dataset import JointDataset
from src.metrics import MetricsCalculator

dataset = JointDataset("info.json", "data/")
calc = MetricsCalculator(dataset.get_class_mapping())

for i in range(100):
    img_t, target = dataset[i]
    img_np = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    depth_gt = target["depth"].squeeze().numpy()

    results = pipeline.process_image(img_np, img_t, depth_gt)

    calc.add_depth_sample(results["depth_normalized"], depth_gt)
    for det in results["detections"]:
        calc.add_box_depth_sample(det["label"], det["mean_depth"], ...)

calc.print_summary()
calc.save_metrics("evaluation_results.json")
```

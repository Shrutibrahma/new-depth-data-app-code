# Technical Methodology

This document describes the technical approach and methodology used in the Depth-Detection Pipeline.

## 1. Problem Statement

The goal is to enable comprehensive 3D scene understanding from single RGB images by combining:
1. **Monocular depth estimation** - Predict relative depth for every pixel
2. **Object detection** - Identify and localize objects in the scene
3. **Joint analysis** - Associate depth information with detected objects

## 2. Pipeline Architecture

### 2.1 Overview

The pipeline processes images through two parallel branches:

```
Input Image (RGB)
       |
       +---> Depth-Anything ---> Depth Map
       |
       +---> Faster R-CNN ---> Detections (boxes, labels, scores)
       |
       +---> Merge ---> Per-object depth + Full results
```

### 2.2 Depth Estimation Branch

**Model:** Depth-Anything (CVPR 2024)

**Architecture:**
- Encoder: Vision Transformer (ViT) with DINOv2 initialization
- Decoder: Dense Prediction Transformer (DPT) head
- Available sizes: ViT-S (24.8M), ViT-B (97.5M), ViT-L (335.3M)

**Processing steps:**
1. Resize input to 518x518 (maintaining aspect ratio, multiple of 14)
2. Normalize with ImageNet statistics
3. Forward pass through encoder-decoder
4. Bilinear interpolation to original resolution

**Output:** Relative (scale-invariant) depth map

### 2.3 Object Detection Branch

**Model:** Faster R-CNN with ResNet50-FPN backbone

**Architecture:**
- Backbone: ResNet50 with Feature Pyramid Network
- Region Proposal Network (RPN) for candidate box generation
- RoI pooling + classification/regression heads

**Training:**
- Fine-tuned on MYSUN indoor scene dataset
- ~15 object classes (furniture, electronics, etc.)
- Standard Faster R-CNN training with SGD

**Output:** Bounding boxes, class labels, confidence scores

### 2.4 Depth-Detection Fusion

For each detected object:
1. Extract the depth map region within the bounding box
2. Compute the mean depth value for that region
3. Associate with the detection metadata

This provides per-object depth estimates useful for:
- Depth-ordered rendering
- Occlusion reasoning
- Distance-based filtering

## 3. Depth Alignment

### 3.1 Problem

Depth-Anything produces **relative** depth (scale-invariant). To compare with ground truth or metric depth, we need alignment.

### 3.2 Linear Alignment Method

We use least-squares linear regression to find scale (a) and shift (b):

```
aligned_depth = a * predicted_depth + b
```

**Algorithm:**
1. Select valid ground truth pixels (depth_gt > 0)
2. Build system: A @ [a, b].T = y where:
   - A = [predicted_depth, 1] for each valid pixel
   - y = ground_truth_depth
3. Solve via least squares: `np.linalg.lstsq(A, y)`

This minimizes MSE between aligned prediction and ground truth.

### 3.3 Why Linear Alignment?

- Simple and fast (closed-form solution)
- Handles scale ambiguity inherent in monocular depth
- Preserves relative depth ordering
- Robust with sufficient valid pixels

## 4. Evaluation Metrics

### 4.1 Depth Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| MAE | mean(\|pred - gt\|) | Average absolute error |
| RMSE | sqrt(mean((pred - gt)^2)) | Root mean square error |
| AbsRel | mean(\|pred - gt\| / gt) | Scale-normalized error |
| SqRel | mean((pred - gt)^2 / gt) | Squared relative error |
| delta_1 | % max(pred/gt, gt/pred) < 1.25 | Accuracy at 25% threshold |
| delta_2 | % max(pred/gt, gt/pred) < 1.5625 | Accuracy at ~56% threshold |
| delta_3 | % max(pred/gt, gt/pred) < 1.953 | Accuracy at ~95% threshold |

### 4.2 Detection Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| Precision | TP / (TP + FP) | Fraction of correct detections |
| Recall | TP / (TP + FN) | Fraction of GT objects found |
| IoU | Intersection / Union | Box overlap measure |

### 4.3 Joint Metrics

- **Per-box Depth MAE:** Mean absolute error of per-object mean depth
- **Per-class Depth MAE:** Breakdown by object class

## 5. Latency Profiling

### 5.1 Measurement Method

We use `time.perf_counter()` for high-resolution timing:

```python
t0 = time.perf_counter()
# ... operation ...
if device.type == "cuda":
    torch.cuda.synchronize()  # Wait for GPU operations
elapsed_ms = (time.perf_counter() - t0) * 1000
```

### 5.2 Tracked Stages

| Stage | Operations |
|-------|------------|
| Preprocessing | Image loading, normalization, tensor conversion |
| Depth Estimation | ViT encoder + DPT decoder forward pass |
| Object Detection | Faster R-CNN inference |
| Post-processing | Alignment, normalization, per-box depth computation |

### 5.3 CUDA Synchronization

GPU operations are asynchronous. We call `torch.cuda.synchronize()` after GPU operations to ensure accurate timing of actual compute time, not just kernel launch time.

## 6. Implementation Details

### 6.1 Memory Management

- Models are loaded once and cached
- Inference uses `torch.no_grad()` context
- Intermediate tensors are moved to CPU after use

### 6.2 Error Handling

- Graceful fallback for corrupt/missing images
- Default dummy images for failed loads
- Validation of bounding box coordinates

### 6.3 Batch Processing

Currently single-image processing. Future work could add batching for evaluation speedup.

## 7. Limitations

1. **Scale ambiguity:** Relative depth only, not metric
2. **Indoor focus:** Detector trained on indoor scenes
3. **Single GPU:** No multi-GPU support
4. **Fixed resolution:** Depth model uses fixed 518x518 internal resolution

## 8. References

1. Yang et al. "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data" CVPR 2024
2. Ren et al. "Faster R-CNN: Towards Real-Time Object Detection" NeurIPS 2015
3. Ranftl et al. "Vision Transformers for Dense Prediction" ICCV 2021 (DPT)
4. Oquab et al. "DINOv2: Learning Robust Visual Features without Supervision" 2023

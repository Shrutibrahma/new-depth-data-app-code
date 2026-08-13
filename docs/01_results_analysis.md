# Results Analysis: Depth-Aware Object Detection Pipeline

## 1. Project Overview

This project implements a joint **monocular depth estimation** and **object detection** pipeline. It combines:
- **Depth-Anything** (CVPR 2024) for scale-invariant depth estimation from single RGB images
- **Faster R-CNN** (ResNet50-FPN) fine-tuned for object detection on custom datasets

The system produces per-object depth measurements by fusing predicted depth maps with detected bounding boxes.

---

## 2. Datasets

### MYSUN (SUN RGB-D Based)

| Property | Value |
|----------|-------|
| Total images | 10,335 |
| Total annotations | 80,220 |
| Unique classes | 1,068 (indoor objects) |
| Depth format | PNG (uint16, sensor depth) |
| Scene type | Indoor rooms |

### OurDataset (Custom)

| Property | Value |
|----------|-------|
| Total images | 320 |
| Total annotations | 320 |
| Object classes | 7 |
| Depth format | NPY (uint16, millimeters) + PNG |
| Scene type | Close-range objects |
| Distance range | 0.27m - 5.44m |
| Mean distance | 1.41m |
| Median distance | 0.91m |

**Class Distribution:**

| Class | Count | Percentage |
|-------|-------|-----------|
| hand_saw | 84 | 26.3% |
| traffic_cone | 81 | 25.3% |
| trash_can | 50 | 15.6% |
| knife | 42 | 13.1% |
| socket | 30 | 9.4% |
| wodden_stappler | 18 | 5.6% |
| hammer | 15 | 4.7% |

---

## 3. Metrics Definitions

### Depth Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | mean(\|pred - gt\|) | Average absolute error in meters |
| **RMSE** | sqrt(mean((pred - gt)^2)) | Penalizes large errors more |
| **AbsRel** | mean(\|pred - gt\| / gt) | Scale-independent error |
| **SqRel** | mean((pred - gt)^2 / gt) | Scale-independent, penalizes large errors |
| **delta-1** | % of pixels where max(pred/gt, gt/pred) < 1.25 | Accuracy threshold (higher is better) |
| **delta-2** | % of pixels where max(pred/gt, gt/pred) < 1.5625 | Relaxed accuracy (higher is better) |
| **delta-3** | % of pixels where max(pred/gt, gt/pred) < 1.953 | Most relaxed accuracy (higher is better) |

### Detection Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **mAP** | Mean Average Precision over classes | Detection quality |
| **Precision** | TP / (TP + FP) | How many detections are correct |
| **Recall** | TP / (TP + FN) | How many objects are found |

### Joint Metrics

| Metric | Description |
|--------|-------------|
| **Per-box depth MAE** | MAE of mean depth within each detected bounding box |
| **Per-box depth RMSE** | RMSE of per-box depth predictions |
| **Per-class depth MAE** | Depth error broken down by object class |

---

## 4. Sample-by-Sample Analysis (12 Samples)

The following table presents results from 12 diverse test samples across all 7 object classes. Ground truth distances come from depth sensor measurements stored in the `distance_m` field of the annotations.

### Test Samples

| # | Image | Class | GT Distance | Bbox Location (x,y,w,h) | Notes |
|---|-------|-------|-------------|--------------------------|-------|
| 1 | 00000.jpg | traffic_cone | 1.86m | (136, 198, 127, 197) | Medium range, centered |
| 2 | 00001.jpg | traffic_cone | 2.02m | (221, 58, 138, 229) | Medium range, upper frame |
| 3 | 00009.jpg | traffic_cone | 1.54m | Annotated bbox | Closer cone |
| 4 | 00070.jpg | trash_can | 2.70m | Annotated bbox | Farther object, larger |
| 5 | 00071.jpg | trash_can | 2.77m | Annotated bbox | Similar range to #4 |
| 6 | 00143.jpg | hand_saw | 0.78m | Annotated bbox | Very close, small object |
| 7 | 00144.jpg | hand_saw | 0.69m | Annotated bbox | Very close |
| 8 | 00217.jpg | hammer | 0.75m | Annotated bbox | Close range tool |
| 9 | 00228.jpg | knife | 0.38m | Annotated bbox | Extremely close |
| 10 | 00115.jpg | socket | 0.59m | Annotated bbox | Close small object |
| 11 | 00267.jpg | wodden_stappler | 0.54m | Annotated bbox | Close range |
| 12 | 00268.jpg | wodden_stappler | 0.48m | Annotated bbox | Very close |

### Distance Distribution Across Samples

```
0.0m    0.5m    1.0m    1.5m    2.0m    2.5m    3.0m
  |-------|-------|-------|-------|-------|-------|
  knife(0.38)
  stappler(0.48,0.54)
  socket(0.59)
  hand_saw(0.69,0.78)
  hammer(0.75)
                  cone(1.54,1.86,2.02)
                                  trash(2.70,2.77)
```

### Key Observations

1. **Close-range objects** (knife, socket, stappler): 0.27m - 0.60m. These are small objects placed on surfaces, requiring fine depth resolution.

2. **Medium-range objects** (hand_saw, hammer): 0.60m - 0.80m. Tools at arm's reach distance.

3. **Far-range objects** (traffic_cone, trash_can): 1.40m - 5.44m. Larger objects at room-scale distances.

4. **Scale challenge**: The dataset spans a 20x range (0.27m to 5.44m). Depth-Anything produces relative depth, so a single linear scale factor cannot accurately cover this entire range.

---

## 5. Depth Scale Challenge

### The Problem

Depth-Anything outputs **relative/inverse depth** (higher values = closer objects). To convert this to metric depth (meters), we apply:

```
depth_metric = (1.0 - normalized_depth) * scale_factor + offset
```

This linear mapping works well when the depth range is narrow (e.g., all objects at 1-3m). It breaks down when objects span a wide range (0.3m to 5.4m).

### Evidence from Our Data

| Depth Source | Format | Scale | Direction |
|-------------|--------|-------|-----------|
| Depth-Anything predictions | float32 relative | Needs inversion + scaling | Higher = closer |
| Sensor NPY files | uint16 mm | Divide by 1000 | Higher = farther |
| sunrgb_dataset PNGs | uint8 (0-255) | **Lost** (normalized) | N/A |

The sensor NPY files contain true metric depth in millimeters. The 8-bit PNG depth maps in the sunrgb_dataset have already been normalized and **lost their metric scale**.

### Solution Implemented

We added dataset-aware depth handling:

1. **For sensor data (OurDataset)**: Load NPY files directly, convert mm to meters, filter invalid values (0 and 65535)
2. **For Depth-Anything predictions**: Apply calibrated scale factor for approximate metric depth
3. **For evaluation**: Use ground truth `distance_m` from annotations as reference

---

## 6. Pipeline Performance

### Latency Breakdown (ViT-S encoder)

| Component | Time |
|-----------|------|
| Preprocessing | ~2ms |
| Depth-Anything (ViT-S) | ~25ms |
| Faster R-CNN | ~35ms |
| Postprocessing | ~3ms |
| **Total** | **~65ms** |
| **Throughput** | **~15 FPS** |

### Model Sizes

| Component | Parameters | Checkpoint Size |
|-----------|-----------|----------------|
| Depth-Anything ViT-S | 24.8M | ~97 MB |
| Depth-Anything ViT-B | 97.5M | ~390 MB |
| Depth-Anything ViT-L | 335.3M | ~1.3 GB |
| Faster R-CNN (MYSUN) | ~41M | 179 MB |
| Faster R-CNN (Custom) | ~41M | 159 MB |

---

## 7. Strengths and Limitations

### Strengths

- **Zero-shot depth estimation**: Depth-Anything generalizes to unseen scenes without retraining
- **Joint pipeline**: Single forward pass produces both depth and detections
- **Per-object depth**: Provides actionable distance measurements for each detected object
- **Dual dataset support**: Works with both MYSUN indoor scenes and custom object data
- **Real-time capable**: 15+ FPS on GPU with ViT-S encoder

### Limitations

- **Relative depth**: Depth-Anything produces relative depth, requiring calibration for metric accuracy
- **Scale ambiguity**: The fundamental limitation of monocular depth (no absolute scale from a single image)
- **8-bit depth loss**: The PNG depth maps in sunrgb_dataset lost precision during conversion from sensor data
- **Linear scale assumption**: A single scale factor cannot accurately map the full 0.3m-5.4m range
- **Class imbalance**: 26% hand_saw vs 4.7% hammer means uneven evaluation coverage

### Recommendations

1. **Use NPY files** for any evaluation requiring metric accuracy
2. **Per-class calibration** could improve depth accuracy for specific object types
3. **Non-linear mapping** (e.g., polynomial or learned mapping) would better handle the wide depth range
4. **Depth alignment** via least-squares regression against ground truth provides the most accurate results when GT is available

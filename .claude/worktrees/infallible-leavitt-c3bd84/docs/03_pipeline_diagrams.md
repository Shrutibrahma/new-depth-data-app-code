# Pipeline Diagrams

## 1. High-Level System Diagram

```
+===========================================================================+
|                    DEPTH-AWARE OBJECT DETECTION PIPELINE                   |
+===========================================================================+
|                                                                           |
|   +-------------+                                                         |
|   | RGB Image   |                                                         |
|   | (H x W x 3) |                                                         |
|   +------+------+                                                         |
|          |                                                                |
|          v                                                                |
|   +-------------+                                                         |
|   | Preprocess  |  float32 / normalize / resize                           |
|   +------+------+                                                         |
|          |                                                                |
|     +----+----+                                                           |
|     |         |                                                           |
|     v         v                                                           |
|  +------+  +--------+                                                     |
|  | DEPTH |  | DETECT |   <-- Two models run in sequence                   |
|  | MODEL |  | MODEL  |                                                    |
|  +---+--+  +---+----+                                                     |
|      |          |                                                         |
|      v          v                                                         |
|  +-------+  +-----------+                                                 |
|  | Depth |  | Bounding  |                                                 |
|  | Map   |  | Boxes +   |                                                 |
|  |(H x W)|  | Scores    |                                                 |
|  +---+---+  +-----+-----+                                                |
|      |            |                                                       |
|      +-----+------+                                                       |
|            |                                                              |
|            v                                                              |
|     +--------------+                                                      |
|     |   FUSION     |  Crop depth per box --> distance                     |
|     +--------------+                                                      |
|            |                                                              |
|            v                                                              |
|   +-------------------+                                                   |
|   | Per-Object Output |                                                   |
|   | class + score +   |                                                   |
|   | distance (meters) |                                                   |
|   +-------------------+                                                   |
+===========================================================================+
```

---

## 2. Depth Estimation Pipeline (Depth-Anything)

```
+===============================================================+
|              DEPTH-ANYTHING ARCHITECTURE                       |
+===============================================================+
|                                                               |
|  INPUT IMAGE                                                  |
|  [H, W, 3] uint8                                             |
|      |                                                        |
|      v                                                        |
|  +------------------+                                         |
|  | PREPROCESSING    |                                         |
|  |  /255.0          |  --> float32 [0, 1]                     |
|  |  resize 518x518  |  --> bicubic, multiple of 14            |
|  |  ImageNet norm   |  --> mean/std normalization             |
|  |  HWC -> CHW      |  --> [3, 518, 518]                     |
|  +--------+---------+                                         |
|           |                                                   |
|           v                                                   |
|  +=========================================+                  |
|  |        DINOv2 ENCODER (ViT)             |                  |
|  |=========================================|                  |
|  |                                         |                  |
|  |  +-----------------------------------+  |                  |
|  |  | Patch Embedding (14x14 patches)   |  |                  |
|  |  | 518/14 = 37 patches per side      |  |                  |
|  |  | Total: 37 x 37 = 1,369 tokens     |  |                  |
|  |  +----------------+------------------+  |                  |
|  |                   |                     |                  |
|  |                   v                     |                  |
|  |  +-----------------------------------+  |                  |
|  |  | + Positional Embeddings           |  |                  |
|  |  | + CLS Token                       |  |                  |
|  |  +----------------+------------------+  |                  |
|  |                   |                     |                  |
|  |    +---------+----+----+---------+      |                  |
|  |    |         |         |         |      |                  |
|  |    v         v         v         v      |                  |
|  |  +----+   +----+   +----+   +----+     |                  |
|  |  |Blk |   |Blk |   |Blk |   |Blk |     |                  |
|  |  | 3  |   | 6  |   | 9  |   | 12 |     | (ViT-S: 12 blks)|
|  |  +--+-+   +--+-+   +--+-+   +--+-+     |                  |
|  |     |        |        |        |        |                  |
|  |     v        v        v        v        |                  |
|  |   feat1   feat2    feat3    feat4       |                  |
|  |  [1369,D] [1369,D] [1369,D] [1369,D]   |                  |
|  +=========================================+                  |
|        |        |        |        |                           |
|        v        v        v        v                           |
|  +=============================================+              |
|  |            DPT HEAD (Decoder)               |              |
|  |=============================================|              |
|  |                                             |              |
|  |  Reshape: [1369, D] --> [D, 37, 37]         |              |
|  |                                             |              |
|  |  +----------+----------+----------+-------+ |              |
|  |  |  Level 1 |  Level 2 |  Level 3 |  Lv 4| |              |
|  |  | Conv 1x1 | Conv 1x1 | Conv 1x1 |Conv1x| |              |
|  |  | D -> 256 | D -> 512 | D ->1024 |D->1024 |              |
|  |  +----+-----+----+-----+----+-----+---+--+ |              |
|  |       |          |          |          |    |              |
|  |  ConvT 4x   ConvT 2x   Identity  Conv 2x  |              |
|  |  (upsample) (upsample)  (skip)  (downsamp) |              |
|  |       |          |          |          |    |              |
|  |  [256,148]  [512,74]  [1024,37]  [1024,19] |              |
|  |       |          |          |          |    |              |
|  |       +----------+----------+----------+    |              |
|  |                   |                         |              |
|  |            Feature Fusion                   |              |
|  |            (bottom-up progressive)          |              |
|  |                   |                         |              |
|  |          [256, 148, 148]                    |              |
|  |                   |                         |              |
|  |          Conv2d + Interpolate               |              |
|  |          Conv2d(128->32) + ReLU             |              |
|  |          Conv2d(32->1) + ReLU               |              |
|  |                   |                         |              |
|  |          [1, 518, 518]                      |              |
|  +=============================================+              |
|                      |                                        |
|                      v                                        |
|             Bicubic resize to [H, W]                          |
|                      |                                        |
|                      v                                        |
|             RELATIVE DEPTH MAP                                |
|             (higher values = closer)                          |
+===============================================================+
```

---

## 3. Object Detection Pipeline (Faster R-CNN)

```
+===============================================================+
|           FASTER R-CNN ARCHITECTURE                            |
+===============================================================+
|                                                               |
|  INPUT IMAGE                                                  |
|  [3, H, W] float32, [0, 1]                                   |
|      |                                                        |
|      v                                                        |
|  +=========================================+                  |
|  |         ResNet-50 BACKBONE              |                  |
|  |=========================================|                  |
|  |                                         |                  |
|  |  Conv1 (7x7, s2) + BN + ReLU + MaxPool |                  |
|  |           |                             |                  |
|  |  Layer1 (3 bottleneck blocks)           |                  |
|  |  --> C2: [256, H/4, W/4]               |                  |
|  |           |                             |                  |
|  |  Layer2 (4 bottleneck blocks)           |                  |
|  |  --> C3: [512, H/8, W/8]               |                  |
|  |           |                             |                  |
|  |  Layer3 (6 bottleneck blocks)           |                  |
|  |  --> C4: [1024, H/16, W/16]            |                  |
|  |           |                             |                  |
|  |  Layer4 (3 bottleneck blocks)           |                  |
|  |  --> C5: [2048, H/32, W/32]            |                  |
|  +==+======+======+======+================+                  |
|     |      |      |      |                                    |
|     v      v      v      v                                    |
|  +=========================================+                  |
|  |    FEATURE PYRAMID NETWORK (FPN)        |                  |
|  |=========================================|                  |
|  |                                         |                  |
|  |  Top-down pathway + lateral connections |                  |
|  |                                         |                  |
|  |  P5: Conv1x1(C5)                       |  [256, H/32]     |
|  |       |                                 |                  |
|  |  P4: Conv1x1(C4) + Upsample(P5)        |  [256, H/16]     |
|  |       |                                 |                  |
|  |  P3: Conv1x1(C3) + Upsample(P4)        |  [256, H/8]      |
|  |       |                                 |                  |
|  |  P2: Conv1x1(C2) + Upsample(P3)        |  [256, H/4]      |
|  |                                         |                  |
|  |  Each level: + Conv3x3 smoothing        |                  |
|  +====+====+====+====+====================+                  |
|       |    |    |    |                                        |
|       v    v    v    v                                        |
|  +=========================================+                  |
|  |   REGION PROPOSAL NETWORK (RPN)         |                  |
|  |=========================================|                  |
|  |                                         |                  |
|  |  For each FPN level, at each position:  |                  |
|  |                                         |                  |
|  |  Generate anchor boxes:                 |                  |
|  |    5 scales x 3 aspect ratios = 15/pos  |                  |
|  |                                         |                  |
|  |  Predict per anchor:                    |                  |
|  |    - objectness score (fg/bg)           |                  |
|  |    - bbox regression (dx, dy, dw, dh)   |                  |
|  |                                         |                  |
|  |  Post-process:                          |                  |
|  |    - Score threshold                    |                  |
|  |    - Non-Maximum Suppression (NMS)      |                  |
|  |    - Top-K proposals (~1000)            |                  |
|  +===================+=====================+                  |
|                      |                                        |
|               ~1000 proposals                                 |
|                      |                                        |
|                      v                                        |
|  +=========================================+                  |
|  |       ROI HEAD (Per-Proposal)           |                  |
|  |=========================================|                  |
|  |                                         |                  |
|  |  RoI Align:                             |                  |
|  |    Assign each proposal to FPN level    |                  |
|  |    Extract 7x7 feature grid (bilinear)  |                  |
|  |    --> [256, 7, 7] per proposal         |                  |
|  |                                         |                  |
|  |  Two FC layers:                         |                  |
|  |    Flatten --> FC(12544, 1024) --> ReLU  |                  |
|  |              FC(1024, 1024) --> ReLU     |                  |
|  |                                         |                  |
|  |  Two parallel heads:                    |                  |
|  |    +-- cls_score: Linear(1024, C)       |  C = num_classes |
|  |    +-- bbox_pred: Linear(1024, C*4)     |  per-class bbox  |
|  |                                         |                  |
|  |  Post-process:                          |                  |
|  |    - Softmax for class probabilities    |                  |
|  |    - Apply bbox regression              |                  |
|  |    - Score threshold filtering          |                  |
|  |    - Per-class NMS                      |                  |
|  +=========================================+                  |
|                      |                                        |
|                      v                                        |
|             DETECTIONS                                        |
|             [{box, score, label}, ...]                        |
+===============================================================+
```

---

## 4. Depth-Detection Fusion

```
+===============================================================+
|                FUSION STAGE                                    |
+===============================================================+
|                                                               |
|  Depth Map [H, W]        Detections [{box, score, label}]    |
|       |                        |                              |
|       |    +-------------------+                              |
|       |    |                                                  |
|       v    v                                                  |
|  +------------------------------------------+                 |
|  | For each detection:                      |                 |
|  |                                          |                 |
|  |   box = [x1, y1, x2, y2]                |                 |
|  |                                          |                 |
|  |   +---------+---------+                  |                 |
|  |   |  Depth  | Bounding|                  |                 |
|  |   |  Map    | Box     |                  |                 |
|  |   |  +----+ | +----+  |                  |                 |
|  |   |  |    | | |xxxx|  |  x = crop area   |                 |
|  |   |  |    | | |xxxx|  |                  |                 |
|  |   |  +----+ | +----+  |                  |                 |
|  |   +---------+---------+                  |                 |
|  |                                          |                 |
|  |   crop = depth[y1:y2, x1:x2]            |                 |
|  |                                          |                 |
|  |   If sensor depth:                       |                 |
|  |     valid = crop[crop > 0]               |                 |
|  |     distance = median(valid)             |                 |
|  |                                          |                 |
|  |   If model depth:                        |                 |
|  |     distance = mean(crop)                |                 |
|  |                                          |                 |
|  +------------------------------------------+                 |
|                      |                                        |
|                      v                                        |
|  +-------------------------------------------------+          |
|  | FINAL OUTPUT                                    |          |
|  |                                                 |          |
|  |  detection = {                                  |          |
|  |    "class_name": "traffic_cone",                |          |
|  |    "score": 0.95,                               |          |
|  |    "box": [136, 198, 263, 395],                 |          |
|  |    "depth_meters": 1.86                         |          |
|  |  }                                              |          |
|  +-------------------------------------------------+          |
+===============================================================+
```

---

## 5. Evaluation Pipeline

```
+===============================================================+
|                 EVALUATION FLOW                                |
+===============================================================+
|                                                               |
|  Dataset (N images)                                           |
|      |                                                        |
|      v                                                        |
|  Random sample K images (seeded for reproducibility)          |
|      |                                                        |
|      v                                                        |
|  +-----------------------------------------------+            |
|  | For each image i = 1..K:                      |            |
|  |                                               |            |
|  |   Load: RGB, GT depth, GT boxes, GT labels    |            |
|  |      |                                        |            |
|  |      v                                        |            |
|  |   Run pipeline --> pred depth, pred detections|            |
|  |      |                                        |            |
|  |      +--------+--------+--------+             |            |
|  |      |        |        |        |             |            |
|  |      v        v        v        v             |            |
|  |   Depth    Align    Det      Per-box          |            |
|  |   Metrics  Depth    Metrics  Depth            |            |
|  |   (MAE,    (scale   (mAP,   (MAE per         |            |
|  |    RMSE,    +shift)  P/R)    object)          |            |
|  |    delta)                                     |            |
|  +-------+-------+--------+--------+            |            |
|          |       |        |        |             |            |
|          v       v        v        v             |            |
|  +-----------------------------------------------+            |
|  | MetricsCalculator.compute_metrics()           |            |
|  |                                               |            |
|  |  Aggregate all samples:                       |            |
|  |    depth_metrics: MAE, RMSE, AbsRel, delta1-3 |            |
|  |    det_metrics: mAP, precision, recall         |            |
|  |    joint_metrics: per-box depth MAE/RMSE       |            |
|  |    per_class_depth_mae: {class: MAE}           |            |
|  +-----------------------------------------------+            |
|                      |                                        |
|                      v                                        |
|  +-----------------------------------------------+            |
|  | OUTPUT:                                       |            |
|  |   metrics.json     (numerical results)        |            |
|  |   bar charts       (per-class errors)         |            |
|  |   comparison plots (pred vs GT depth)         |            |
|  +-----------------------------------------------+            |
+===============================================================+
```

---

## 6. Depth Scale Conversion Diagram

```
+===============================================================+
|            DEPTH SCALE HANDLING                                |
+===============================================================+
|                                                               |
|  Source A: Depth-Anything         Source B: Depth Sensor       |
|  (model prediction)              (NPY file, uint16)           |
|       |                                |                      |
|       v                                v                      |
|  Inverse relative depth          Raw millimeters              |
|  (higher = closer)              (higher = farther)            |
|  range: arbitrary               range: 0 - 65535             |
|       |                                |                      |
|       v                                v                      |
|  Normalize [0, 1]               Filter invalid:              |
|  d = (raw-min)/(max-min)          0 = no reading             |
|       |                           65535 = saturated           |
|       v                                |                      |
|  Invert + Scale:                       v                      |
|  metric = (1-d)*1.0 + 0.05     Convert to meters:            |
|       |                         metric = raw / 1000.0         |
|       v                                |                      |
|  ~0.05m to 1.05m                       v                      |
|  (approximate)                   True metric depth            |
|       |                          (accurate)                   |
|       +----------------+---------------+                      |
|                        |                                      |
|                        v                                      |
|                 depth_meters                                  |
|                 (used for display + evaluation)               |
+===============================================================+
```

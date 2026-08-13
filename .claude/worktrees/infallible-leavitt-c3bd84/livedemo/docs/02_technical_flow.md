# Technical Flow: Depth-Aware Object Detection Pipeline

## 1. System Architecture Overview

The pipeline processes a single RGB image and produces:
1. A dense **depth map** (per-pixel distance estimate)
2. **Object detections** (bounding boxes + class labels + confidence scores)
3. **Per-object depth** (metric distance for each detected object)

```
RGB Image (H x W x 3)
        |
        +--------+--------+
        |                 |
   Depth-Anything    Faster R-CNN
   (DPT + DINOv2)   (ResNet50-FPN)
        |                 |
   Depth Map         Detections
   (H x W)          (boxes, labels, scores)
        |                 |
        +--------+--------+
                 |
          Fusion: Per-box depth
                 |
          Final Output
```

---

## 2. Stage 1: Depth Estimation (Depth-Anything)

### 2.1 Input Preprocessing

The raw RGB image goes through a strict preprocessing pipeline before entering the depth model:

**Step 1 - Float Conversion:**
```
uint8 image [0, 255] --> float32 [0.0, 1.0]
image_float = image / 255.0
```

**Step 2 - Resize (Preserve Aspect Ratio):**
```
Target: 518 x 518 pixels
Method: Bicubic interpolation (cv2.INTER_CUBIC)
Constraint: Dimensions must be multiples of 14 (patch size)
Strategy: "lower_bound" - resize so smallest dimension >= 518
```

Why 518? The ViT backbone divides the image into 14x14 patches. 518 / 14 = 37 patches per dimension, giving 37 x 37 = 1,369 spatial tokens.

**Step 3 - ImageNet Normalization:**
```
mean = [0.485, 0.456, 0.406]  (RGB channel means)
std  = [0.229, 0.224, 0.225]  (RGB channel stds)
normalized = (image - mean) / std
```

This normalization is required because the DINOv2 backbone was pre-trained on ImageNet with these statistics.

**Step 4 - Tensor Preparation:**
```
[H, W, 3] --> [3, H, W]  (channel-first)
Add batch dimension: [1, 3, H, W]
Move to GPU (if available)
```

### 2.2 DINOv2 Encoder (Backbone)

The backbone is a **DINOv2 Vision Transformer** pre-trained with self-supervised learning.

**How it works:**

1. **Patch Embedding**: The image is split into non-overlapping 14x14 patches. Each patch is linearly projected to a D-dimensional embedding.
   ```
   Input:  [1, 3, 518, 518]
   Patches: 518/14 = 37 patches per side
   Total:  37 x 37 = 1,369 patch tokens
   Each token: D dimensions (384 for ViT-S, 768 for ViT-B, 1024 for ViT-L)
   ```

2. **Positional Encoding**: Learnable position embeddings are added to each patch token so the model knows spatial location.

3. **Transformer Blocks**: The tokens pass through L transformer layers (12 for ViT-S, 12 for ViT-B, 24 for ViT-L). Each layer has:
   - Multi-Head Self-Attention (MHSA): every patch attends to every other patch (global context)
   - Feed-Forward Network (FFN): two linear layers with GELU activation
   - Layer Normalization + Residual connections

4. **Feature Extraction**: We extract intermediate features from 4 specific layers (not just the final layer). This gives multi-scale representations:
   ```
   Layer indices (ViT-S, 12 layers): layers [2, 5, 8, 11]
   Each feature: [1, 1369, D] (batch, tokens, embedding_dim)
   ```

### 2.3 DPT Head (Decoder)

The DPT (Dense Prediction Transformer) head converts 1D token sequences back to a 2D depth map:

**Step 1 - Reshape tokens to 2D feature maps:**
```
[1, 1369, D] --> [1, D, 37, 37]
(remove CLS token, reshape to spatial grid)
```

**Step 2 - Projection (4 levels):**
Each of the 4 feature levels gets projected to a common channel count:
```
Level 1: Conv2d(D, 256, kernel=1)  --> [1, 256, 37, 37]
Level 2: Conv2d(D, 512, kernel=1)  --> [1, 512, 37, 37]
Level 3: Conv2d(D, 1024, kernel=1) --> [1, 1024, 37, 37]
Level 4: Conv2d(D, 1024, kernel=1) --> [1, 1024, 37, 37]
```

**Step 3 - Multi-scale Resize:**
```
Level 1: ConvTranspose2d(stride=4) --> 4x upsample   --> [1, 256, 148, 148]
Level 2: ConvTranspose2d(stride=2) --> 2x upsample   --> [1, 512, 74, 74]
Level 3: Identity                  --> no change      --> [1, 1024, 37, 37]
Level 4: Conv2d(stride=2)          --> 2x downsample  --> [1, 1024, 19, 19]
```

**Step 4 - Feature Fusion (bottom-up):**
Starting from the coarsest level, progressively fuse features:
```
Fuse(Level4, Level3) --> [1, 256, 37, 37]
Fuse(result, Level2) --> [1, 256, 74, 74]
Fuse(result, Level1) --> [1, 256, 148, 148]
```

Each fusion block: Residual Conv + Bilinear Upsample + Add + Residual Conv

**Step 5 - Final Output:**
```
Conv2d(256, 128, kernel=3) --> [1, 128, 148, 148]
Interpolate to 37*14 = 518 --> [1, 128, 518, 518]
Conv2d(128, 32, kernel=3)  --> [1, 32, 518, 518]
ReLU
Conv2d(32, 1, kernel=1)    --> [1, 1, 518, 518]
ReLU (ensure non-negative)
```

**Step 6 - Resize to Original:**
```
Bicubic interpolation: [1, 1, 518, 518] --> [H, W]
```

### 2.4 Depth Output

The output is a **relative/inverse depth map**:
- **Higher values** = closer objects
- **Lower values** = farther objects
- **No absolute scale** - the values are not in meters

To get approximate metric depth, we apply:
```
normalized = (depth - min) / (max - min)    # scale to [0, 1]
metric = (1.0 - normalized) * scale + offset # invert + scale to meters
```

---

## 3. Stage 2: Object Detection (Faster R-CNN)

### 3.1 Architecture

Faster R-CNN consists of three main components:

**Component 1 - ResNet50 Backbone:**
```
Input: [1, 3, H, W]

ResNet50 layers:
  conv1 (7x7, stride 2) + bn + relu + maxpool
  layer1 (3 blocks)  --> C2: [1, 256, H/4, W/4]
  layer2 (4 blocks)  --> C3: [1, 512, H/8, W/8]
  layer3 (6 blocks)  --> C4: [1, 1024, H/16, W/16]
  layer4 (3 blocks)  --> C5: [1, 2048, H/32, W/32]
```

**Component 2 - Feature Pyramid Network (FPN):**
Builds multi-scale feature maps by combining top-down and bottom-up paths:
```
P5: Conv(C5) + upsample                    --> [1, 256, H/32, W/32]
P4: Conv(C4) + P5_upsampled                --> [1, 256, H/16, W/16]
P3: Conv(C3) + P4_upsampled                --> [1, 256, H/8, W/8]
P2: Conv(C2) + P3_upsampled                --> [1, 256, H/4, W/4]
```

This allows detecting objects at multiple scales: large objects from P5, small objects from P2.

**Component 3a - Region Proposal Network (RPN):**
```
For each FPN level, at each spatial location:
  Generate k=15 anchor boxes (5 scales x 3 ratios)
  Predict: objectness score + bbox regression
  Apply NMS to get top ~1000 proposals
```

**Component 3b - RoI Head (Classification + Regression):**
```
For each proposal:
  RoI Align: extract 7x7 feature from the appropriate FPN level
  Two FC layers (1024 units each)
  Classification head: predict class (num_classes outputs)
  Regression head: predict bbox refinement (4 * num_classes outputs)
```

### 3.2 Custom Classification Head

The default Faster R-CNN head (91 COCO classes) is replaced:
```python
in_features = 1024  # from roi_heads.box_predictor
num_classes = len(dataset_classes) + 1  # +1 for background

# New head:
FastRCNNPredictor(in_features=1024, num_classes=num_classes)
  - cls_score: Linear(1024, num_classes)
  - bbox_pred: Linear(1024, num_classes * 4)
```

For OurDataset: num_classes = 8 (7 objects + 1 background)

### 3.3 Detection Output

```python
[
    {
        "box": [x1, y1, x2, y2],      # pixel coordinates
        "score": 0.95,                  # confidence (0-1)
        "label": 3,                     # class ID
        "class_name": "traffic_cone"    # human-readable
    },
    ...
]
```

Filtered by score_threshold (default 0.5).

---

## 4. Stage 3: Depth-Detection Fusion

After both models produce their outputs, the fusion step computes per-object depth:

```
For each detection:
    1. Extract bounding box [x1, y1, x2, y2]
    2. Clip to image bounds
    3. Crop the depth map within the box
    4. If sensor depth: median of valid (non-zero) pixels
       If model depth: mean of all pixels
    5. Assign depth_meters to the detection
```

Why **median** for sensor depth?
- Sensor data can have invalid values (0 = no reading, 65535 = saturated)
- Median is robust to these outliers
- Mean would be skewed by invalid/background pixels

Why **mean** for model depth?
- Depth-Anything produces smooth, continuous depth maps
- No invalid values to worry about
- Mean gives a good average depth over the object area

---

## 5. Stage 4: Depth Alignment (Evaluation Only)

When ground truth depth is available, we can calibrate the predicted depth:

**Method: Least-Squares Linear Regression**

Given predicted depth P and ground truth depth G (both as vectors of valid pixels):

```
Find scale (a) and shift (b) that minimize:
    ||a * P + b - G||^2

Solution (closed-form):
    [a]     [P  1]^T   [P  1]  ^-1   [P  1]^T   [G]
    [b]  =  [      ]    [      ]       [      ]    [ ]
             (least squares via np.linalg.lstsq)

Aligned depth = a * predicted_depth + b
```

This corrects for the scale ambiguity inherent in monocular depth estimation. It requires a minimum of 100 valid ground truth pixels to be reliable.

---

## 6. Complete Data Flow (End-to-End)

```
1. INPUT
   RGB image (H x W x 3, uint8)

2. PREPROCESSING
   Float conversion --> ImageNet normalize --> Resize to 518x518
   (for depth model)

   Float conversion --> [0, 1] range --> Tensor
   (for detection model)

3. PARALLEL INFERENCE
   +-- Depth-Anything (DINOv2 + DPT) --> relative depth [H, W]
   +-- Faster R-CNN (ResNet50-FPN) ----> detections [{box, score, label}]

4. DEPTH CONVERSION
   Relative depth --> Metric depth (meters)
   Method depends on data source:
   - Depth-Anything output: invert + linear scale
   - Sensor NPY files: divide by 1000 (mm to m)

5. FUSION
   For each detection box: crop depth map --> compute median/mean --> depth_meters

6. OUTPUT
   - depth_raw: raw model prediction
   - depth_metric: calibrated depth in meters
   - detections: list of {box, class_name, score, depth_meters}
   - latency: per-stage timing breakdown
```

---

## 7. Training Flow (Detection Model)

The Faster R-CNN detector is fine-tuned on the custom dataset:

```
1. Load pre-trained Faster R-CNN (COCO weights)
2. Replace classification head (91 classes --> 8 classes)
3. Load custom dataset via JointDataset
4. Training loop:
   For each epoch (10 epochs):
     For each batch:
       - Forward pass: compute classification + regression losses
       - Backward pass: gradient descent
       - Save checkpoint: detector_ep{N}.pth
```

Training produces checkpoints for each epoch (ep0 through ep9, each ~159MB).

---

## 8. Sensor Depth Processing

For the custom dataset with real depth sensor data:

```
Raw sensor output (uint16 NPY file)
  |
  Values in millimeters (0 to 65535)
  |
  Filter invalid:
    - 0 = no measurement
    - 65535 = sensor saturation
  |
  Convert: depth_meters = depth_mm / 1000.0
  |
  Clamp: [0.0, 20.0] meters
  |
  Result: metric depth map (float32, meters)
```

The sensor provides ground truth depth that is used for:
1. Evaluating the depth model's accuracy
2. Providing true per-object distances in the `distance_m` annotation field
3. Calibrating the depth alignment parameters (scale and shift)

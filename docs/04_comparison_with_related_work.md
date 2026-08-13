# Comparison with Related Work: Monocular Depth Estimation from 2D Images

## 1. The Fundamental Problem: Scale Ambiguity

Monocular depth estimation from a single 2D image is an inherently ill-posed problem. When a camera captures a 3D scene, the projection from 3D to 2D is many-to-one: infinitely many 3D scenes can produce the same 2D image. Specifically:

- A small object close to the camera looks identical to a large object far away
- Without stereo vision, LiDAR, or other range sensors, there is no way to recover **absolute scale** from a single image
- This is called the **scale ambiguity problem**

Methods in this field fall into two categories:
1. **Relative depth**: Predict depth up to an unknown scale and shift. Useful for 3D understanding but not for measuring real distances.
2. **Metric depth**: Predict actual depth in meters. Requires learning scale from training data or camera parameters.

**Our approach** uses Depth-Anything (relative depth) and addresses scale through:
- Linear alignment (least-squares) when ground truth is available
- Calibrated scale factors for approximate metric conversion
- Sensor depth fusion for ground truth metric measurements

---

## 2. Methods Comparison

### 2.1 Depth-Anything v1 & v2 (Our Choice)

| Property | Details |
|----------|---------|
| **Paper** | CVPR 2024 (v1), NeurIPS 2024 (v2) |
| **Backbone** | DINOv2 Vision Transformer (ViT-S/B/L/G) |
| **Decoder** | DPT (Dense Prediction Transformer) |
| **Output** | Relative depth (metric variant available) |
| **Training data** | 1.5M labeled + 62M+ unlabeled images |
| **Key innovation** | Large-scale semi-supervised learning with pseudo-labels |
| **NYUv2 AbsRel** | 0.043 |
| **NYUv2 delta-1** | 0.981 |
| **Parameters** | 24.8M (S) / 97.5M (B) / 335.3M (L) |
| **Inference** | ~25ms (ViT-S, GPU) |

**Why we chose it:**
- Excellent zero-shot generalization to unseen scenes
- Multiple model sizes for speed/quality tradeoff
- DINOv2 backbone provides strong visual features
- Open-source with HuggingFace integration
- Works well for both indoor and outdoor scenes

**Limitations in our project:**
- Outputs relative depth, not metric (requires calibration)
- Single scale factor cannot cover our full 0.27m-5.44m range accurately

### 2.2 MiDaS v3.1

| Property | Details |
|----------|---------|
| **Paper** | TPAMI 2022 (v3.0), arXiv 2023 (v3.1) |
| **Backbone** | BEiT / Swin / SwinV2 / ViT (multiple options) |
| **Decoder** | DPT with RefineNet fusion |
| **Output** | Relative depth only |
| **Training data** | 12 mixed datasets |
| **Key innovation** | Multi-dataset training with domain mixing |
| **NYUv2 AbsRel** | 0.048 |
| **NYUv2 delta-1** | 0.980 |

**Comparison with our approach:**
- Slightly lower accuracy than Depth-Anything
- Also relative depth only (same scale ambiguity problem)
- Heavier models (BEiT-Large is significantly larger)
- Better multi-backbone support (can choose speed vs quality)
- Pioneer of the DPT architecture that Depth-Anything builds on

### 2.3 ZoeDepth

| Property | Details |
|----------|---------|
| **Paper** | ICCV 2023 |
| **Backbone** | Encoder-decoder + metric bins module |
| **Output** | Metric depth (relative pre-training + metric fine-tuning) |
| **Key innovation** | Two-stage training: relative then metric. Multi-head for indoor/outdoor |
| **NYUv2 AbsRel** | ~0.075 (metric mode) |
| **NYUv2 delta-1** | ~0.955 |

**Comparison with our approach:**
- Produces metric depth directly (solves our scale problem)
- Requires separate fine-tuning for each domain (indoor/outdoor)
- Multi-head architecture adds complexity
- Less robust zero-shot performance than Depth-Anything
- Would eliminate the need for our linear alignment step

### 2.4 UniDepth / UniDepthV2

| Property | Details |
|----------|---------|
| **Paper** | CVPR 2024 (v1), 2025 (v2) |
| **Backbone** | Camera-prompted Vision Transformer |
| **Output** | Metric depth (absolute scale) |
| **Key innovation** | Self-promptable camera module predicts dense camera representation |
| **Training** | Multi-domain metric data |

**Comparison with our approach:**
- Produces true metric depth without camera intrinsics
- Handles scale ambiguity through learned camera representation
- More complex architecture
- Newer method with less deployment history
- Would fully solve our scale conversion problem

### 2.5 Metric3D / Metric3Dv2

| Property | Details |
|----------|---------|
| **Paper** | ICCV 2023 (v1), CVPR 2024 (v2) |
| **Backbone** | ViT with canonical camera space module |
| **Output** | Metric depth + surface normals |
| **Key innovation** | Canonical camera space transformation resolves scale across cameras |
| **KITTI ranking** | #1 on leaderboard |

**Comparison with our approach:**
- Best metric accuracy on standard benchmarks
- Resolves scale ambiguity through camera modeling
- Also predicts surface normals (bonus)
- Higher computational cost
- Requires metric ground truth for training

### 2.6 AdaBins

| Property | Details |
|----------|---------|
| **Paper** | ICCV 2021 |
| **Backbone** | Encoder-decoder with transformer |
| **Output** | Metric depth |
| **Key innovation** | Adaptive bin-width estimation per image |

**Comparison with our approach:**
- Predicts metric depth through adaptive binning
- Older method (2021), surpassed by newer approaches
- Handles scale variation by dynamically adjusting depth range
- Interesting approach to the discretization problem

### 2.7 MonoDepth2

| Property | Details |
|----------|---------|
| **Paper** | ICCV 2019 |
| **Backbone** | CNN encoder-decoder |
| **Output** | Relative depth |
| **Key innovation** | Self-supervised learning from monocular video (no labels needed) |

**Comparison with our approach:**
- No depth labels required for training
- Uses temporal consistency from video for self-supervision
- Relative depth only
- Older CNN-based architecture, lower accuracy than ViT-based methods
- Requires video sequences for training

### 2.8 BTS (Big to Small)

| Property | Details |
|----------|---------|
| **Paper** | ICCV 2019 |
| **Backbone** | CNN with local planar guidance |
| **Output** | Metric depth |
| **Key innovation** | Multi-scale local planar guidance layers |

**Comparison with our approach:**
- Direct metric depth prediction
- Uses geometric constraints (local planarity assumption)
- Older method, surpassed by transformer-based approaches
- Interesting geometric prior that could improve our pipeline

### 2.9 Depth Pro (Apple, 2024)

| Property | Details |
|----------|---------|
| **Paper** | arXiv 2024 |
| **Backbone** | Multi-scale Vision Transformer |
| **Output** | Metric depth (with focal length estimation) |
| **Key innovation** | Efficient multi-scale ViT, sharp boundaries, focal length prediction |
| **Speed** | 0.3s for 2.25MP images |

**Comparison with our approach:**
- Metric depth without camera metadata
- Very sharp depth boundaries
- Fast inference
- Includes focal length estimation
- Recently open-sourced by Apple

---

## 3. Comparison Table

| Method | Year | Output Type | Backbone | NYUv2 AbsRel | NYUv2 delta-1 | Scale Solution | Speed |
|--------|------|-------------|----------|---------------|---------------|----------------|-------|
| **Ours (Depth-Anything)** | 2024 | Relative | DINOv2 ViT-S | 0.043 | 0.981 | Linear alignment + sensor fusion | ~25ms |
| MiDaS v3.1 | 2023 | Relative | BEiT-L | 0.048 | 0.980 | None (relative only) | ~50ms |
| ZoeDepth | 2023 | Metric | Encoder-decoder | 0.075 | 0.955 | Metric bins + domain heads | Moderate |
| UniDepth | 2024 | Metric | Camera-ViT | -- | -- | Camera representation | Moderate |
| Metric3D v2 | 2024 | Metric | ViT + camera | Best | Best | Canonical camera space | Slower |
| AdaBins | 2021 | Metric | Transformer | 0.103 | 0.903 | Adaptive binning | Fast |
| MonoDepth2 | 2019 | Relative | CNN | 0.115 | 0.877 | None (self-supervised) | Fast |
| BTS | 2019 | Metric | CNN | 0.110 | 0.885 | Local planar guidance | Moderate |
| Depth Pro | 2024 | Metric | Multi-scale ViT | -- | -- | Focal length estimation | 0.3s |

---

## 4. How Our Work Differs

### What makes our pipeline unique:

1. **Joint depth + detection**: Most depth estimation papers focus solely on depth maps. We fuse depth with object detection to provide **per-object distance measurements**. This is directly useful for robotics, navigation, and spatial understanding.

2. **Dual-source depth**: We support both model-predicted depth (Depth-Anything) and sensor ground truth (NPY files in millimeters). This allows:
   - Real-time inference with approximate depth (model only)
   - Ground truth evaluation with exact depth (sensor data)
   - Calibration between the two via linear alignment

3. **Custom object focus**: While most depth papers evaluate on standard benchmarks (NYUv2, KITTI), we apply the pipeline to a practical custom dataset with 7 object classes relevant to specific use cases (traffic cones, tools, containers).

4. **Depth alignment method**: We use least-squares linear regression to find optimal scale (a) and shift (b) parameters:
   ```
   aligned = a * predicted + b
   ```
   This is computed per-image when ground truth is available, providing the best possible depth accuracy for evaluation.

5. **Interactive deployment**: The Streamlit app provides a web interface for real-time inference and dataset evaluation, making the pipeline accessible for demonstration and testing.

---

## 5. Scale Ambiguity Solutions Across Methods

The core challenge our project faces (depth values are off by a scale factor) is the fundamental challenge of the field. Here's how different methods address it:

| Approach | Method | How it works | Used in our project? |
|----------|--------|-------------|---------------------|
| **Ignore it** | MiDaS, DA, MonoDepth2 | Output relative depth, leave scale to user | Yes (primary mode) |
| **Learn it** | AdaBins, BTS | Train on metric data, learn scale implicitly | No |
| **Adaptive bins** | ZoeDepth, AdaBins | Divide depth range per image, predict bin assignments | No |
| **Camera modeling** | UniDepth, Metric3D | Predict/use camera parameters to resolve scale | No |
| **Focal length** | Depth Pro | Estimate focal length from image, derive metric scale | No |
| **Linear alignment** | Standard practice | Fit a*pred+b to ground truth via least squares | Yes (evaluation) |
| **Sensor fusion** | Our approach | Use sensor depth (mm) as ground truth | Yes (custom dataset) |
| **Fixed scale** | Simple calibration | Multiply by constant factor | Yes (inference mode) |

---

## 6. Potential Improvements

Based on the comparison with related work, our pipeline could be improved by:

1. **Adopting Depth-Anything V2**: V2 uses synthetic data for the teacher model and provides better metric depth variants. The student models are trained on higher-quality pseudo-labels.

2. **Adding ZoeDepth-style metric heads**: Fine-tuning a metric prediction head on our custom dataset would eliminate the need for manual scale factors.

3. **Non-linear depth mapping**: Replace the linear `a*pred + b` with a learned MLP or polynomial mapping for better accuracy across the full depth range.

4. **Per-class depth calibration**: Different object classes may benefit from different depth calibration parameters (e.g., traffic cones at 1-3m vs knives at 0.3-0.5m).

5. **Camera intrinsics integration**: If camera parameters are known, UniDepth or Metric3D-style approaches could provide more accurate metric depth without per-image calibration.

---

## References

1. Yang et al., "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data", CVPR 2024
2. Yang et al., "Depth Anything V2", NeurIPS 2024
3. Ranftl et al., "Vision Transformers for Dense Prediction", ICCV 2021 (DPT)
4. Ranftl et al., "Towards Robust Monocular Depth Estimation", TPAMI 2022 (MiDaS)
5. Bhat et al., "ZoeDepth: Zero-shot Transfer by Combining Relative and Metric Depth", ICCV 2023
6. Piccinelli et al., "UniDepth: Universal Monocular Metric Depth Estimation", CVPR 2024
7. Yin et al., "Metric3D v2: A Versatile Monocular Geometric Foundation Model", CVPR 2024
8. Bhat et al., "AdaBins: Depth Estimation using Adaptive Bins", ICCV 2021
9. Lee et al., "From Big to Small: Multi-Scale Local Planar Guidance", ICCV 2019 (BTS)
10. Godard et al., "Digging into Self-Supervised Monocular Depth Estimation", ICCV 2019 (MonoDepth2)
11. Bochkovskiy et al., "Depth Pro: Sharp Monocular Metric Depth in Less Than a Second", arXiv 2024

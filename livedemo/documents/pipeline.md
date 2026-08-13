# Intel RealSense D435i Depth-Aware Object Detection System
## Mermaid Diagrams

---

## 1. Complete System Pipeline

```mermaid
graph TB
    subgraph Input["🎥 Intel RealSense D435i Camera"]
        Camera[Intel RealSense D435i<br/>RGB-D Camera]
        RGB[RGB Stream<br/>1920×1080 @ 30fps]
        Depth[Depth Stream<br/>1280×720 uint16 mm]
        Camera --> RGB
        Camera --> Depth
    end

    subgraph DepthBranch["🔷 Depth Estimation Branch"]
        PreProc1[Preprocessing<br/>Resize: 518×518<br/>ImageNet Normalize]
        DINOv2[DINOv2 ViT Encoder<br/>12 Transformer Layers<br/>37×37 = 1,369 tokens<br/>384-dim ViT-S]
        Extract[Multi-scale Features<br/>Layers: 2, 5, 8, 11]
        DPT[DPT Decoder<br/>Multi-scale Fusion<br/>Progressive Bottom-up]
        DepthHead[Output Head<br/>Conv 256→128→32→1<br/>ReLU + Upsample]
        DepthMap[Depth Map<br/>H × W<br/>Relative/Inverse]
        
        PreProc1 --> DINOv2
        DINOv2 --> Extract
        Extract --> DPT
        DPT --> DepthHead
        DepthHead --> DepthMap
    end

    subgraph DetectionBranch["🔶 Object Detection Branch"]
        PreProc2[Preprocessing<br/>Float Conversion 0-1<br/>Tensor Format]
        ResNet[ResNet50 Backbone<br/>4 Stages<br/>C2 → C3 → C4 → C5]
        FPN[Feature Pyramid Network<br/>P2, P3, P4, P5<br/>256 channels each]
        RPN[Region Proposal Network<br/>Anchor Generation<br/>~1000 proposals]
        RoI[RoI Head<br/>RoI Align 7×7<br/>FC Layers 1024]
        ClassHead[Classification Head<br/>8 classes]
        BBoxHead[BBox Regression<br/>4 coordinates × 8]
        Detections[Object Detections<br/>box, label, score]
        
        PreProc2 --> ResNet
        ResNet --> FPN
        FPN --> RPN
        FPN --> RoI
        RPN --> RoI
        RoI --> ClassHead
        RoI --> BBoxHead
        ClassHead --> Detections
        BBoxHead --> Detections
    end

    subgraph Fusion["⚡ Depth-Detection Fusion"]
        FusionModule[For each detection:<br/>1. Extract depth region in bbox<br/>2. Compute median sensor / mean model<br/>3. Assign depth_meters]
        DepthMap --> FusionModule
        Detections --> FusionModule
    end

    subgraph Alignment["📐 Metric Calibration Optional"]
        SensorGT[Sensor Depth GT<br/>Intel RealSense<br/>uint16 mm → meters]
        LinearAlign[Linear Alignment<br/>Least-Squares Regression<br/>aligned = a × pred + b<br/>np.linalg.lstsq]
        SensorGT --> LinearAlign
        FusionModule --> LinearAlign
    end

    subgraph Output["✅ Final Outputs"]
        OutDepth[Depth Map Metric<br/>H × W meters]
        OutDetect[Object Detections<br/>+ Per-Object Distance<br/>box, class, score, depth_m]
        OutLatency[Latency Metrics<br/>Total: 65ms<br/>15 FPS]
        OutAlign[Alignment Params<br/>scale a, shift b]
        
        LinearAlign --> OutDepth
        FusionModule --> OutDetect
        FusionModule --> OutLatency
        LinearAlign --> OutAlign
    end

    subgraph Metrics["📊 Performance Metrics"]
        M1[Depth MAE: 0.082m]
        M2[AbsRel: 0.116]
        M3[delta-1: 87.3%]
        M4[Detection Precision: 81%]
        M5[Detection Recall: 72%]
        M6["ViT-S: 25ms, RCNN: 35ms"]
    end

    RGB --> PreProc1
    RGB --> PreProc2
    Depth --> SensorGT

    style Camera fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff
    style RGB fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style Depth fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style DINOv2 fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
    style DPT fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style DepthMap fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style ResNet fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
    style FPN fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style RPN fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style RoI fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style Detections fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style FusionModule fill:#6c757d,stroke:#000,stroke-width:2px,color:#fff
    style LinearAlign fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style OutDepth fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
    style OutDetect fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
    style OutLatency fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
    style OutAlign fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
```

---

## 2. DINOv2 Vision Transformer Architecture

```mermaid
graph TB
    subgraph Input["Input Processing"]
        Img[RGB Image<br/>H × W × 3]
        Resize[Resize to 518×518<br/>aspect-preserving<br/>multiple of 14]
        Norm[ImageNet Normalize<br/>mean: 0.485, 0.456, 0.406<br/>std: 0.229, 0.224, 0.225]
        
        Img --> Resize --> Norm
    end

    subgraph PatchEmbed["Patch Embedding"]
        Patch[Split into 14×14 patches<br/>37 × 37 = 1,369 patches]
        Linear[Linear Projection<br/>→ 384-dim ViT-S<br/>→ 768-dim ViT-B<br/>→ 1024-dim ViT-L]
        PosEmbed[+ Positional Embedding<br/>+ CLS token]
        
        Norm --> Patch --> Linear --> PosEmbed
    end

    subgraph Transformer["Transformer Encoder 12 Layers"]
        L0[Layer 0: MHSA + FFN + Residual]
        L1[Layer 1: MHSA + FFN + Residual]
        L2[Layer 2: MHSA + FFN + Residual ⭐]
        L3[Layer 3-4: ...]
        L5[Layer 5: MHSA + FFN + Residual ⭐]
        L6[Layer 6-7: ...]
        L8[Layer 8: MHSA + FFN + Residual ⭐]
        L9[Layer 9-10: ...]
        L11[Layer 11: MHSA + FFN + Residual ⭐]
        
        PosEmbed --> L0 --> L1 --> L2 --> L3 --> L5 --> L6 --> L8 --> L9 --> L11
    end

    subgraph Extract["Feature Extraction"]
        F2[Features Layer 2<br/>1,369 × 384]
        F5[Features Layer 5<br/>1,369 × 384]
        F8[Features Layer 8<br/>1,369 × 384]
        F11[Features Layer 11<br/>1,369 × 384]
        
        L2 -.-> F2
        L5 -.-> F5
        L8 -.-> F8
        L11 -.-> F11
    end

    subgraph Reshape["Reshape to 2D"]
        R2[Reshape → 37 × 37 × 384]
        R5[Reshape → 37 × 37 × 384]
        R8[Reshape → 37 × 37 × 384]
        R11[Reshape → 37 × 37 × 384]
        
        F2 --> R2
        F5 --> R5
        F8 --> R8
        F11 --> R11
    end

    subgraph DPTDecoder["To DPT Decoder"]
        DPT[DPT Multi-scale Fusion]
        R2 --> DPT
        R5 --> DPT
        R8 --> DPT
        R11 --> DPT
    end

    style Img fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style L2 fill:#f48c06,stroke:#000,stroke-width:3px,color:#fff
    style L5 fill:#f48c06,stroke:#000,stroke-width:3px,color:#fff
    style L8 fill:#f48c06,stroke:#000,stroke-width:3px,color:#fff
    style L11 fill:#f48c06,stroke:#000,stroke-width:3px,color:#fff
    style F2 fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style F5 fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style F8 fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style F11 fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style DPT fill:#003c71,stroke:#000,stroke-width:3px,color:#fff
```

---

## 3. DPT Dense Prediction Transformer Decoder

```mermaid
graph TB
    subgraph MultiScale["Multi-scale Feature Maps from ViT"]
        L1[Level 1<br/>Layer 2<br/>37 × 37 × 384]
        L2[Level 2<br/>Layer 5<br/>37 × 37 × 384]
        L3[Level 3<br/>Layer 8<br/>37 × 37 × 384]
        L4[Level 4<br/>Layer 11<br/>37 × 37 × 384]
    end

    subgraph Projection["Projection Layers"]
        P1[Conv2d 384→256<br/>kernel=1]
        P2[Conv2d 384→512<br/>kernel=1]
        P3[Conv2d 384→1024<br/>kernel=1]
        P4[Conv2d 384→1024<br/>kernel=1]
        
        L1 --> P1
        L2 --> P2
        L3 --> P3
        L4 --> P4
    end

    subgraph Resize["Multi-scale Resizing"]
        R1[ConvTranspose2d<br/>Upsample 4×<br/>→ 148 × 148 × 256]
        R2[ConvTranspose2d<br/>Upsample 2×<br/>→ 74 × 74 × 512]
        R3[Identity<br/>No change<br/>→ 37 × 37 × 1024]
        R4[Conv2d stride=2<br/>Downsample 2×<br/>→ 19 × 19 × 1024]
        
        P1 --> R1
        P2 --> R2
        P3 --> R3
        P4 --> R4
    end

    subgraph Fusion["Progressive Fusion Bottom-up"]
        F1[Fuse Level4 + Level3<br/>→ 37 × 37 × 256]
        F2[Fuse result + Level2<br/>→ 74 × 74 × 256]
        F3[Fuse result + Level1<br/>→ 148 × 148 × 256]
        
        R4 --> F1
        R3 --> F1
        F1 --> F2
        R2 --> F2
        F2 --> F3
        R1 --> F3
    end

    subgraph FusionBlock["Fusion Block Details"]
        FB1[Residual Conv Block]
        FB2[Bilinear Upsample]
        FB3[Element-wise Add]
        FB4[Residual Conv Block]
        
        FB1 --> FB2 --> FB3 --> FB4
    end

    subgraph OutputHead["Output Head"]
        C1[Conv2d 256→128<br/>kernel=3, padding=1]
        Interp[Bilinear Interpolate<br/>→ 518 × 518 × 128]
        C2[Conv2d 128→32<br/>kernel=3, padding=1]
        ReLU1[ReLU Activation]
        C3[Conv2d 32→1<br/>kernel=1]
        ReLU2[ReLU ensure ≥0]
        
        F3 --> C1 --> Interp --> C2 --> ReLU1 --> C3 --> ReLU2
    end

    subgraph FinalResize["Resize to Original"]
        Final[Bicubic Interpolation<br/>518 × 518 → H × W]
        DepthOut[Depth Map Output<br/>Relative/Inverse Depth]
        
        ReLU2 --> Final --> DepthOut
    end

    style L1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style L2 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style L3 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style L4 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style R1 fill:#ffd6a5,stroke:#f48c06,stroke-width:2px,color:#000
    style R2 fill:#ffd6a5,stroke:#f48c06,stroke-width:2px,color:#000
    style R3 fill:#ffd6a5,stroke:#f48c06,stroke-width:2px,color:#000
    style R4 fill:#ffd6a5,stroke:#f48c06,stroke-width:2px,color:#000
    style F1 fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style F2 fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style F3 fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style DepthOut fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
```

---

## 4. Faster R-CNN Object Detection Architecture

```mermaid
graph TB
    subgraph InputDet["Input"]
        ImgDet[RGB Image<br/>H × W × 3]
        PrepDet[Preprocess<br/>Float 0-1<br/>Normalize]
        ImgDet --> PrepDet
    end

    subgraph ResNetBackbone["ResNet50 Backbone"]
        Conv1[conv1: 7×7, stride=2<br/>→ H/2 × W/2 × 64]
        MaxPool[MaxPool 3×3, stride=2<br/>→ H/4 × W/4]
        Layer1[layer1: 3 blocks<br/>→ C2: H/4 × W/4 × 256]
        Layer2[layer2: 4 blocks<br/>→ C3: H/8 × W/8 × 512]
        Layer3[layer3: 6 blocks<br/>→ C4: H/16 × W/16 × 1024]
        Layer4[layer4: 3 blocks<br/>→ C5: H/32 × W/32 × 2048]
        
        PrepDet --> Conv1 --> MaxPool --> Layer1 --> Layer2 --> Layer3 --> Layer4
    end

    subgraph FPNModule["Feature Pyramid Network"]
        P5[P5: Conv C5<br/>→ H/32 × W/32 × 256]
        P4[P4: Conv C4 + P5↑<br/>→ H/16 × W/16 × 256]
        P3[P3: Conv C3 + P4↑<br/>→ H/8 × W/8 × 256]
        P2[P2: Conv C2 + P3↑<br/>→ H/4 × W/4 × 256]
        
        Layer4 --> P5
        Layer3 --> P4
        Layer2 --> P3
        Layer1 --> P2
        P5 -.->|"upsample"| P4
        P4 -.->|"upsample"| P3
        P3 -.->|"upsample"| P2
    end

    subgraph RPNModule["Region Proposal Network"]
        AnchorGen[Anchor Generation<br/>5 scales × 3 ratios<br/>= 15 anchors/location]
        RPNConv[3×3 Conv<br/>→ 256 channels]
        Objectness[1×1 Conv<br/>→ 2 scores binary]
        BBoxReg[1×1 Conv<br/>→ 4 offsets]
        NMS[Non-Max Suppression<br/>→ ~1000 proposals]
        
        P2 --> AnchorGen
        P3 --> AnchorGen
        P4 --> AnchorGen
        P5 --> AnchorGen
        AnchorGen --> RPNConv
        RPNConv --> Objectness
        RPNConv --> BBoxReg
        Objectness --> NMS
        BBoxReg --> NMS
    end

    subgraph RoIModule["RoI Head"]
        RoIAlign[RoI Align<br/>7 × 7 pooling<br/>from appropriate P level]
        FC1[Fully Connected<br/>→ 1024 units]
        FC2[Fully Connected<br/>→ 1024 units]
        
        NMS --> RoIAlign
        P2 -.-> RoIAlign
        P3 -.-> RoIAlign
        P4 -.-> RoIAlign
        P5 -.-> RoIAlign
        RoIAlign --> FC1 --> FC2
    end

    subgraph DetectionHeads["Detection Heads"]
        ClsHead[Classification Head<br/>Linear 1024 → 8 classes<br/>Softmax]
        RegHead[BBox Regression Head<br/>Linear 1024 → 4×8<br/>Per-class offsets]
        
        FC2 --> ClsHead
        FC2 --> RegHead
    end

    subgraph OutputDet["Output"]
        PostProcess[Post-processing<br/>NMS per class<br/>Score threshold]
        FinalDet[Final Detections<br/>box: x1,y1,x2,y2<br/>label: 0-7<br/>score: 0-1]
        
        ClsHead --> PostProcess
        RegHead --> PostProcess
        PostProcess --> FinalDet
    end

    style ImgDet fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style Layer1 fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
    style Layer2 fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
    style Layer3 fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
    style Layer4 fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
    style P2 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style P3 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style P4 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style P5 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style RPNConv fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style RoIAlign fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style ClsHead fill:#53565a,stroke:#000,stroke-width:2px,color:#fff
    style RegHead fill:#53565a,stroke:#000,stroke-width:2px,color:#fff
    style FinalDet fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
```

---

## 5. Data Flow Timeline

```mermaid
gantt
    title Processing Timeline (ViT-S, 640x480 image)
    dateFormat X
    axisFormat %L ms

    section Preprocessing
    Image Load and Normalize   :0, 2
    Tensor Conversion        :2, 2

    section Depth Branch
    DINOv2 Forward          :4, 25
    DPT Decode              :done, 29, 8

    section Detection Branch  
    ResNet50-FPN Forward    :4, 20
    RPN Proposals           :24, 5
    RoI Align and FC          :29, 10

    section Post-processing
    Depth Alignment         :37, 2
    Per-box Depth Extract   :39, 1
    Result Assembly         :40, 1

    section Total
    Complete Pipeline       :milestone, 0, 65
```

---

## 6. Dataset Overview

```mermaid
graph LR
    subgraph MYSUN["MYSUN Dataset Indoor Scenes"]
        MS1[Total Images: 10,335<br/>Annotations: 80,220<br/>Classes: 1,068 objects]
        MS2[Primary Classes:<br/>chair: 12,847<br/>table: 8,234<br/>sofa: 3,456<br/>bed: 2,891]
        MS3[Depth Format:<br/>PNG uint16<br/>Sensor: Kinect]
        MS4[Usage:<br/>Detector Training<br/>Indoor Evaluation]
        
        MS1 --> MS2 --> MS3 --> MS4
    end

    subgraph OurDataset["OurDataset Intel RealSense"]
        OD1[Total Images: 320<br/>Annotations: 320<br/>Classes: 7 custom]
        OD2[Class Distribution:<br/>hand_saw: 84 26.3%<br/>traffic_cone: 81 25.3%<br/>trash_can: 50 15.6%<br/>knife: 42 13.1%]
        OD3[Depth Format:<br/>NPY uint16 mm<br/>Sensor: D435i<br/>Range: 0.27-5.44m]
        OD4[Usage:<br/>Metric Validation<br/>Ground Truth<br/>Calibration]
        
        OD1 --> OD2 --> OD3 --> OD4
    end

    subgraph Camera["Intel RealSense D435i"]
        Cam[RGB: 1920×1080<br/>Depth: 1280×720<br/>Range: 0.3-10m<br/>FPS: 30]
    end

    Camera --> OurDataset

    style MS1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style OD1 fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff
    style Cam fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
```

---

## 7. Performance Metrics Comparison

```mermaid
graph TD
    subgraph DepthMetrics["Depth Estimation Metrics"]
        DM1[MAE: 0.082m<br/>RMSE: 0.124m<br/>AbsRel: 0.116]
        DM2[delta-1: 87.3%<br/>delta-2: 95.2%<br/>delta-3: 98.1%]
        DM3[Per-box MAE: 0.065m<br/>Valid boxes: 847/892]
    end

    subgraph DetectionMetrics["Object Detection Metrics"]
        DetM1[Precision: 80.8%<br/>Recall: 72.3%]
        DetM2[True Positives: 721<br/>False Positives: 171<br/>False Negatives: 276]
    end

    subgraph LatencyMetrics["Latency Breakdown"]
        LM1[ViT-S Encoder: 25ms<br/>DPT Decoder: 8ms]
        LM2[ResNet50-FPN: 20ms<br/>RPN + RoI: 15ms]
        LM3[Preprocessing: 2ms<br/>Post-processing: 3ms]
        LM4[Total: 65ms<br/>FPS: 15.5]
    end

    subgraph EncoderComparison["Encoder Size Trade-offs"]
        EC1[ViT-S: 24.8M params<br/>Latency: 25ms<br/>MAE: 0.082]
        EC2[ViT-B: 97.5M params<br/>Latency: 45ms<br/>MAE: 0.075]
        EC3[ViT-L: 335.3M params<br/>Latency: 90ms<br/>MAE: 0.071]
    end

    DepthMetrics --> LatencyMetrics
    DetectionMetrics --> LatencyMetrics
    LatencyMetrics --> EncoderComparison

    style DM1 fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
    style DetM1 fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style LM4 fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff
    style EC1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
```

---

## 8. Depth Alignment Process

```mermaid
graph TB
    subgraph Input["Inputs"]
        PredDepth[Predicted Depth<br/>Depth-Anything output<br/>Relative units<br/>arbitrary scale]
        GTDepth[Ground Truth Depth<br/>Intel RealSense sensor<br/>uint16 millimeters<br/>metric scale]
    end

    subgraph Filter["Filtering"]
        FilterGT[Filter GT:<br/>Remove invalid 0<br/>Remove saturated 65535<br/>Keep valid pixels]
        FilterPred[Extract corresponding<br/>predicted pixels<br/>at same locations]
        
        GTDepth --> FilterGT
        PredDepth --> FilterPred
    end

    subgraph LeastSquares["Least-Squares Regression"]
        BuildMatrix[Build matrix A:<br/>A = pred_pixels   1<br/>    pred_pixels   1<br/>    ...]
        BuildY[Build vector y:<br/>y = gt_pixels<br/>    gt_pixels<br/>    ...]
        Solve[Solve: A @ x = y<br/>where x = a<br/>          b<br/>np.linalg.lstsq]
        
        FilterPred --> BuildMatrix
        FilterGT --> BuildY
        BuildMatrix --> Solve
        BuildY --> Solve
    end

    subgraph Apply["Apply Alignment"]
        Formula[aligned = a × predicted + b<br/>a: scale factor<br/>b: shift offset]
        AlignedDepth[Aligned Depth<br/>Metric units meters<br/>Calibrated to GT]
        
        Solve --> Formula
        PredDepth --> Formula
        Formula --> AlignedDepth
    end

    subgraph Validation["Validation"]
        CheckPixels[Check min_valid_pixels >= 100]
        ComputeError[Compute MAE, RMSE<br/>between aligned and GT]
        
        FilterGT --> CheckPixels
        AlignedDepth --> ComputeError
        GTDepth --> ComputeError
    end

    subgraph Example["Example Values"]
        Ex[Traffic cone at 1.86m:<br/>Predicted: 537.2 units<br/>GT: 1860 mm = 1.86 m<br/>━━━━━━━━━━━━━━━<br/>Alignment:<br/>a = 0.00312<br/>b = 0.187<br/>━━━━━━━━━━━━━━━<br/>Aligned = 0.00312×537.2+0.187<br/>        = 1.86 m ✓]
    end

    style PredDepth fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style GTDepth fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff
    style Solve fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff
    style AlignedDepth fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000
    style Ex fill:#ffd6a5,stroke:#f48c06,stroke-width:2px,color:#000
```

---

## 9. Application Scenarios

```mermaid
graph LR
    subgraph System["Depth-Detection System"]
        Sys[Real-time<br/>15 FPS<br/>Per-object ranging<br/>0.3-10m accuracy]
    end

    subgraph Robotics["🤖 Robotics Navigation"]
        Rob1[Mobile robot<br/>obstacle avoidance]
        Rob2[Path planning:<br/>Traffic cone 1.8m<br/>Knife 0.4m<br/>→ Safe path]
    end

    subgraph Assistive["🦯 Assistive Technology"]
        Ass1[Visually impaired<br/>navigation aid]
        Ass2[Audio feedback:<br/>Chair 2m ahead<br/>Table right 3m]
        Ass3[Haptic warnings<br/>for close objects <1m]
    end

    subgraph Industrial["🏭 Industrial Safety"]
        Ind1[Warehouse<br/>worker safety]
        Ind2[Real-time monitoring<br/>people & forklifts]
        Ind3[Proximity alerts<br/>when distance <2m]
    end

    subgraph AR["🥽 Augmented Reality"]
        AR1[AR furniture<br/>placement]
        AR2[Depth-based<br/>occlusion rendering]
        AR3[Virtual objects<br/>at correct depth]
    end

    Sys --> Robotics
    Sys --> Assistive
    Sys --> Industrial
    Sys --> AR

    style Sys fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff
    style Rob1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style Ass1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style Ind1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style AR1 fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
```

---

## 10. Comparison with State-of-the-Art

```mermaid
graph TB
    subgraph RelativeDepth["Relative Depth Methods"]
        DA[Depth-Anything CVPR 2024<br/>✓ Best accuracy: AbsRel 0.043<br/>✓ Zero-shot generalization<br/>✓ Multiple sizes S/B/L<br/>✗ No metric scale]
        MiDaS[MiDaS v3.1 TPAMI 2022<br/>○ Good accuracy: AbsRel 0.048<br/>○ Multi-dataset training<br/>✗ Slower than DA<br/>✗ No metric scale]
    end

    subgraph MetricDepth["Metric Depth Methods"]
        ZoeDepth[ZoeDepth ICCV 2023<br/>✓ Direct metric output<br/>○ AbsRel ~0.075<br/>✗ Requires domain fine-tuning<br/>✗ Lower accuracy than DA]
        Metric3D[Metric3D v2 CVPR 2024<br/>✓✓ Best metric accuracy<br/>✓ Camera modeling<br/>✓ Surface normals<br/>✗ Heavy computation]
        UniDepth[UniDepth CVPR 2024<br/>✓ Camera-prompted ViT<br/>✓ Metric without intrinsics<br/>○ Newer, less tested]
        DepthPro[Depth Pro Apple 2024<br/>✓ Sharp boundaries<br/>✓ Focal length estimation<br/>○ 300ms latency]
    end

    subgraph OurWork["Our Work Intel RealSense"]
        Ours[Depth-Anything + Faster R-CNN<br/>━━━━━━━━━━━━━━━━━━<br/>✓✓ Joint depth + detection<br/>✓✓ Dual-mode: model + sensor<br/>✓ Real-time 15 FPS<br/>✓ Per-object ranging<br/>✓ Metric calibration with GT<br/>✓ Production ready<br/>━━━━━━━━━━━━━━━━━━<br/>AbsRel: 0.116 aligned<br/>Detection Prec: 81%<br/>Custom dataset: 320 RGB-D]
    end

    subgraph Advantages["Key Advantages"]
        Adv1[✓ Sensor fusion validation]
        Adv2[✓ Real ground truth depth]
        Adv3[✓ Practical applications]
        Adv4[✓ Per-object distances]
    end

    RelativeDepth --> OurWork
    MetricDepth --> OurWork
    OurWork --> Advantages

    style DA fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    style Ours fill:#0071c5,stroke:#003c71,stroke-width:4px,color:#fff
    style Adv1 fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
```

---



## Legend

**Colors:**
- 🔵 Intel Blue (#0071c5): Hardware, Main components
- 🔷 Deep Blue (#003c71): Neural network layers
- 🔶 Orange (#f48c06): Processing stages, computation
- 🟢 Green (#06d6a0): Outputs, results
- ⚫ Gray (#6c757d): Intermediate processing
- 🔵 Light Blue (#8cc8f4): Data flow, features

**Symbols:**
- → Solid arrow: Data flow
- -.-> Dashed arrow: Feature extraction
- ⭐ Star: Extracted layer
- ✓ Checkmark: Advantage
- ✗ X-mark: Limitation
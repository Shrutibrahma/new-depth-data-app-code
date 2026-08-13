# Intel RealSense D435i Depth-Aware Object Detection System
## Complete Graphical Abstract - Mermaid Diagram

---

## Comprehensive System Architecture with Neural Network Details

```mermaid
graph TB
    %% Title and metadata
    classDef titleStyle fill:#003c71,stroke:#000,stroke-width:4px,color:#fff,font-size:16px
    classDef cameraStyle fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff,font-weight:bold
    classDef streamStyle fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    classDef encoderStyle fill:#003c71,stroke:#000,stroke-width:2px,color:#fff,font-weight:bold
    classDef decoderStyle fill:#f48c06,stroke:#000,stroke-width:2px,color:#fff,font-weight:bold
    classDef processingStyle fill:#d9d9d9,stroke:#666,stroke-width:2px,color:#000
    classDef featureStyle fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    classDef headStyle fill:#53565a,stroke:#000,stroke-width:2px,color:#fff
    classDef outputStyle fill:#06d6a0,stroke:#000,stroke-width:3px,color:#000,font-weight:bold
    classDef fusionStyle fill:#6c757d,stroke:#000,stroke-width:3px,color:#fff,font-weight:bold
    classDef metricStyle fill:#fff3cd,stroke:#f48c06,stroke-width:2px,color:#000
    
    %% ========================================
    %% INPUT HARDWARE
    %% ========================================
    Camera["🎥 Intel RealSense D435i RGB-D Camera<br/>━━━━━━━━━━━━━━━━━━<br/>RGB: 1920×1080 @ 30fps<br/>Depth: 1280×720 @ 30fps<br/>Range: 0.3m - 10m<br/>Baseline: 50mm stereo"]:::cameraStyle
    
    RGBStream["RGB Stream<br/>1920×1080<br/>RGB8 format"]:::streamStyle
    DepthSensor["Depth Stream<br/>1280×720<br/>uint16 millimeters"]:::streamStyle
    
    Camera --> RGBStream
    Camera --> DepthSensor
    
    %% ========================================
    %% DEPTH ESTIMATION BRANCH - LEFT SIDE
    %% ========================================
    
    subgraph DepthPipeline["🔷 DEPTH ESTIMATION PIPELINE"]
        direction TB
        
        %% Preprocessing
        PreProc1["Image Preprocessing<br/>━━━━━━━━━━━━<br/>• Resize to 518×518<br/>• Aspect-preserving<br/>• Multiple of 14 patches<br/>• Normalize RGB<br/>  mean: [0.485, 0.456, 0.406]<br/>  std: [0.229, 0.224, 0.225]"]:::processingStyle
        
        %% DINOv2 Vision Transformer Encoder
        subgraph DINOv2Encoder["DINOv2 Vision Transformer Encoder"]
            direction TB
            
            PatchEmbed["Patch Embedding Layer<br/>━━━━━━━━━━━━━━<br/>• Split into 14×14 patches<br/>• 37 × 37 = 1,369 patches<br/>• Linear projection<br/>• Add positional encoding<br/>• Add [CLS] token"]:::processingStyle
            
            TransformerStack["Transformer Encoder Stack<br/>━━━━━━━━━━━━━━━━━━<br/>12 Layers (ViT-S)<br/>Each layer:<br/>• Multi-Head Self-Attention (MHSA)<br/>• Feed-Forward Network (FFN)<br/>• Layer Normalization<br/>• Residual connections<br/>━━━━━━━━━━━━━━━━━━<br/>Embedding dim: 384 (ViT-S)<br/>Parameters: 24.8M"]:::encoderStyle
            
            Layer2["Layer 2<br/>Extract Features<br/>1,369 × 384"]:::featureStyle
            Layer5["Layer 5<br/>Extract Features<br/>1,369 × 384"]:::featureStyle
            Layer8["Layer 8<br/>Extract Features<br/>1,369 × 384"]:::featureStyle
            Layer11["Layer 11<br/>Extract Features<br/>1,369 × 384"]:::featureStyle
            
            PatchEmbed --> TransformerStack
            TransformerStack --> Layer2
            TransformerStack --> Layer5
            TransformerStack --> Layer8
            TransformerStack --> Layer11
        end
        
        %% DPT Decoder
        subgraph DPTDecoder["DPT Dense Prediction Transformer Decoder"]
            direction TB
            
            Reshape["Reshape Features<br/>━━━━━━━━━━━━<br/>1,369 tokens → 37×37 spatial<br/>Remove [CLS] token"]:::processingStyle
            
            MultiScale["Multi-Scale Processing<br/>━━━━━━━━━━━━━━━━<br/>Level 1 (L2): Conv 384→256, Upsample 4x → 148×148<br/>Level 2 (L5): Conv 384→512, Upsample 2x → 74×74<br/>Level 3 (L8): Conv 384→1024, Identity → 37×37<br/>Level 4 (L11): Conv 384→1024, Downsample 2x → 19×19"]:::decoderStyle
            
            ProgressiveFusion["Progressive Fusion (Bottom-up)<br/>━━━━━━━━━━━━━━━━━━━━<br/>Step 1: Fuse(L4, L3) → 37×37×256<br/>  • Residual conv block<br/>  • Bilinear upsample<br/>  • Element-wise add<br/>Step 2: Fuse(result, L2) → 74×74×256<br/>Step 3: Fuse(result, L1) → 148×148×256"]:::decoderStyle
            
            OutputHead["Output Head<br/>━━━━━━━━━━<br/>• Conv 256→128, kernel=3<br/>• Interpolate to 518×518<br/>• Conv 128→32, kernel=3<br/>• ReLU activation<br/>• Conv 32→1, kernel=1<br/>• ReLU (ensure ≥0)<br/>• Resize to original H×W"]:::headStyle
            
            Reshape --> MultiScale
            MultiScale --> ProgressiveFusion
            ProgressiveFusion --> OutputHead
        end
        
        DepthMapOut["Depth Map<br/>━━━━━━━━<br/>[H × W]<br/>Relative/Inverse Depth<br/>Higher values = closer<br/>━━━━━━━━<br/>⏱ Latency: 25ms (ViT-S)"]:::outputStyle
        
        PreProc1 --> PatchEmbed
        Layer2 --> Reshape
        Layer5 --> Reshape
        Layer8 --> Reshape
        Layer11 --> Reshape
        OutputHead --> DepthMapOut
    end
    
    %% ========================================
    %% OBJECT DETECTION BRANCH - RIGHT SIDE
    %% ========================================
    
    subgraph DetectionPipeline["🔶 OBJECT DETECTION PIPELINE"]
        direction TB
        
        %% Preprocessing
        PreProc2["Image Preprocessing<br/>━━━━━━━━━━━━<br/>• Convert to float [0,1]<br/>• Normalize to tensor<br/>• No resize (variable size)"]:::processingStyle
        
        %% ResNet50 Backbone
        subgraph ResNetBackbone["ResNet50 Backbone"]
            direction TB
            
            Conv1["conv1 + bn + relu<br/>━━━━━━━━━━━<br/>7×7, stride=2<br/>→ H/2 × W/2 × 64"]:::processingStyle
            MaxPool1["MaxPool 3×3<br/>stride=2<br/>→ H/4 × W/4"]:::processingStyle
            
            Layer1Res["layer1: 3 Bottleneck Blocks<br/>━━━━━━━━━━━━━━━━<br/>C2 → H/4 × W/4 × 256"]:::encoderStyle
            Layer2Res["layer2: 4 Bottleneck Blocks<br/>━━━━━━━━━━━━━━━━<br/>C3 → H/8 × W/8 × 512"]:::encoderStyle
            Layer3Res["layer3: 6 Bottleneck Blocks<br/>━━━━━━━━━━━━━━━━<br/>C4 → H/16 × W/16 × 1024"]:::encoderStyle
            Layer4Res["layer4: 3 Bottleneck Blocks<br/>━━━━━━━━━━━━━━━━<br/>C5 → H/32 × W/32 × 2048"]:::encoderStyle
            
            Conv1 --> MaxPool1
            MaxPool1 --> Layer1Res
            Layer1Res --> Layer2Res
            Layer2Res --> Layer3Res
            Layer3Res --> Layer4Res
        end
        
        %% Feature Pyramid Network
        subgraph FPNModule["Feature Pyramid Network (FPN)"]
            direction TB
            
            P5Node["P5: Conv(C5)<br/>H/32 × W/32 × 256"]:::featureStyle
            P4Node["P4: Conv(C4) + P5↑<br/>H/16 × W/16 × 256"]:::featureStyle
            P3Node["P3: Conv(C3) + P4↑<br/>H/8 × W/8 × 256"]:::featureStyle
            P2Node["P2: Conv(C2) + P3↑<br/>H/4 × W/4 × 256"]:::featureStyle
            
            P5Node --> P4Node
            P4Node --> P3Node
            P3Node --> P2Node
        end
        
        %% Region Proposal Network
        RPNBlock["Region Proposal Network (RPN)<br/>━━━━━━━━━━━━━━━━━━━━<br/>• Anchor generation<br/>  5 scales × 3 ratios = 15 anchors/loc<br/>• 3×3 conv → 256 channels<br/>• Objectness: 1×1 conv → 2 scores<br/>• BBox regression: 1×1 conv → 4 offsets<br/>• Non-Max Suppression<br/>→ ~1000 proposals"]:::decoderStyle
        
        %% RoI Head
        RoIBlock["RoI Head<br/>━━━━━━━━━━━━<br/>• RoI Align: 7×7 pooling<br/>  from appropriate P level<br/>• Fully Connected: → 1024<br/>• Fully Connected: → 1024"]:::decoderStyle
        
        %% Detection Heads
        DetHeads["Detection Heads<br/>━━━━━━━━━━━━━━<br/>Classification Head:<br/>  Linear 1024 → 8 classes<br/>  Softmax activation<br/>BBox Regression Head:<br/>  Linear 1024 → 4×8<br/>  Per-class offsets"]:::headStyle
        
        PostProc["Post-processing<br/>━━━━━━━━━━━<br/>• NMS per class<br/>• Score threshold filter<br/>• Format outputs"]:::processingStyle
        
        DetectionsOut["Object Detections<br/>━━━━━━━━━━━━━<br/>[{box: [x1,y1,x2,y2],<br/>  label: 0-7,<br/>  score: 0-1}]<br/>━━━━━━━━━━━━━<br/>⏱ Latency: 35ms"]:::outputStyle
        
        PreProc2 --> Conv1
        Layer4Res --> P5Node
        Layer3Res --> P4Node
        Layer2Res --> P3Node
        Layer1Res --> P2Node
        
        P2Node --> RPNBlock
        P3Node --> RPNBlock
        P4Node --> RPNBlock
        P5Node --> RPNBlock
        
        RPNBlock --> RoIBlock
        P2Node --> RoIBlock
        P3Node --> RoIBlock
        P4Node --> RoIBlock
        P5Node --> RoIBlock
        
        RoIBlock --> DetHeads
        DetHeads --> PostProc
        PostProc --> DetectionsOut
    end
    
    %% ========================================
    %% FUSION AND ALIGNMENT
    %% ========================================
    
    FusionModule["⚡ DEPTH-DETECTION FUSION<br/>━━━━━━━━━━━━━━━━━━━━━━<br/>For each detected object:<br/>1. Extract depth region in bounding box<br/>2. Filter invalid pixels (sensor only)<br/>3. Compute aggregation:<br/>   • Median for sensor depth (robust)<br/>   • Mean for model depth (smooth)<br/>4. Assign depth_meters to detection<br/>━━━━━━━━━━━━━━━━━━━━━━<br/>⏱ Latency: 3ms"]:::fusionStyle
    
    SensorGT["Ground Truth Sensor Depth<br/>━━━━━━━━━━━━━━━━━━<br/>Intel RealSense D435i<br/>• uint16 millimeters<br/>• Convert: mm / 1000 → meters<br/>• Filter invalid: 0, 65535<br/>• Clamp: [0.0, 20.0] meters"]:::cameraStyle
    
    AlignmentModule["📐 LINEAR ALIGNMENT CALIBRATION<br/>━━━━━━━━━━━━━━━━━━━━━━━━━<br/>Least-Squares Regression:<br/>  Find scale (a) and shift (b)<br/>  aligned = a × predicted + b<br/>━━━━━━━━━━━━━━━━━━━━━━━━━<br/>Method: np.linalg.lstsq(A, y)<br/>  A = [pred_pixels  1]<br/>  y = [gt_pixels]<br/>  x = [a  b]ᵀ<br/>━━━━━━━━━━━━━━━━━━━━━━━━━<br/>Requirement: ≥100 valid GT pixels<br/>⏱ Latency: 2ms"]:::fusionStyle
    
    %% ========================================
    %% FINAL OUTPUTS
    %% ========================================
    
    subgraph FinalOutputs["✅ FINAL OUTPUTS"]
        direction LR
        
        Out1["Depth Map<br/>Metric<br/>━━━━━━<br/>[H×W]<br/>meters"]:::outputStyle
        Out2["Detections<br/>+ Distance<br/>━━━━━━<br/>[{box, class,<br/>score,<br/>depth_m}]"]:::outputStyle
        Out3["Latency<br/>Metrics<br/>━━━━━━<br/>Total: 65ms<br/>FPS: 15.5"]:::outputStyle
        Out4["Alignment<br/>Parameters<br/>━━━━━━<br/>scale (a)<br/>shift (b)"]:::outputStyle
    end
    
    %% ========================================
    %% PERFORMANCE METRICS
    %% ========================================
    
    subgraph Metrics["📊 PERFORMANCE METRICS"]
        direction LR
        
        M1["Depth MAE<br/>0.082m"]:::metricStyle
        M2["AbsRel<br/>0.116"]:::metricStyle
        M3["delta-1<br/>87.3%"]:::metricStyle
        M4["Precision<br/>80.8%"]:::metricStyle
        M5["Recall<br/>72.3%"]:::metricStyle
        M6["Per-box<br/>MAE: 0.065m"]:::metricStyle
    end
    
    %% ========================================
    %% CONNECTIONS
    %% ========================================
    
    RGBStream --> PreProc1
    RGBStream --> PreProc2
    DepthSensor --> SensorGT
    
    DepthMapOut --> FusionModule
    DetectionsOut --> FusionModule
    
    SensorGT --> AlignmentModule
    FusionModule --> AlignmentModule
    
    AlignmentModule --> Out1
    FusionModule --> Out2
    FusionModule --> Out3
    AlignmentModule --> Out4
    
    %% ========================================
    %% STYLING
    %% ========================================
    
    linkStyle default stroke:#333,stroke-width:2px
```

---

## Model Architecture Details

```mermaid
graph LR
    subgraph ModelSizes["Model Size Comparison"]
        direction TB
        
        VitS["ViT-S<br/>━━━━━━<br/>Parameters: 24.8M<br/>Embedding: 384-dim<br/>Layers: 12<br/>Latency: 25ms<br/>MAE: 0.082m"]:::featureStyle
        
        VitB["ViT-B<br/>━━━━━━<br/>Parameters: 97.5M<br/>Embedding: 768-dim<br/>Layers: 12<br/>Latency: 45ms<br/>MAE: 0.075m"]:::featureStyle
        
        VitL["ViT-L<br/>━━━━━━<br/>Parameters: 335.3M<br/>Embedding: 1024-dim<br/>Layers: 24<br/>Latency: 90ms<br/>MAE: 0.071m"]:::featureStyle
        
        RCNN["Faster R-CNN<br/>━━━━━━<br/>Parameters: 41M<br/>Backbone: ResNet50<br/>FPN: 4 levels<br/>Classes: 8<br/>Latency: 35ms"]:::encoderStyle
    end
    
    classDef featureStyle fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    classDef encoderStyle fill:#003c71,stroke:#000,stroke-width:2px,color:#fff
```

---

## Dataset Overview

```mermaid
graph TB
    subgraph Datasets["📁 DATASETS"]
        direction LR
        
        MYSUN["MYSUN Dataset<br/>━━━━━━━━━━━━<br/>Indoor Scenes<br/>━━━━━━━━━━━━<br/>Images: 10,335<br/>Annotations: 80,220<br/>Classes: 1,068<br/>Primary: 15 objects<br/>━━━━━━━━━━━━<br/>Depth: PNG uint16<br/>Sensor: Kinect<br/>━━━━━━━━━━━━<br/>Usage: Training"]:::streamStyle
        
        OurDataset["OurDataset<br/>━━━━━━━━━━━━<br/>Custom Objects<br/>━━━━━━━━━━━━<br/>Images: 320<br/>Annotations: 320<br/>Classes: 7<br/>━━━━━━━━━━━━<br/>hand_saw: 84 (26%)<br/>traffic_cone: 81 (25%)<br/>trash_can: 50 (16%)<br/>knife: 42 (13%)<br/>socket: 30 (9%)<br/>━━━━━━━━━━━━<br/>Depth: NPY uint16 mm<br/>Sensor: RealSense D435i<br/>Range: 0.27-5.44m<br/>━━━━━━━━━━━━<br/>Usage: Validation"]:::cameraStyle
    end
    
    classDef streamStyle fill:#8cc8f4,stroke:#0071c5,stroke-width:2px,color:#000
    classDef cameraStyle fill:#0071c5,stroke:#003c71,stroke-width:3px,color:#fff
```

---

## Application Scenarios

```mermaid
graph LR
    System["Depth-Detection<br/>System<br/>━━━━━━━━<br/>Real-time: 15 FPS<br/>Range: 0.3-10m<br/>Accuracy: ±7cm"]:::fusionStyle
    
    subgraph Apps["🎯 APPLICATIONS"]
        direction TB
        
        Robot["🤖 Robotics<br/>━━━━━━━━<br/>Mobile robot navigation<br/>Obstacle avoidance<br/>Path planning"]:::outputStyle
        
        Assist["🦯 Assistive Tech<br/>━━━━━━━━<br/>Visually impaired aid<br/>Audio feedback<br/>Haptic warnings"]:::outputStyle
        
        Industrial["🏭 Industrial Safety<br/>━━━━━━━━<br/>Worker monitoring<br/>Proximity alerts<br/>Collision prevention"]:::outputStyle
        
        AR["🥽 Augmented Reality<br/>━━━━━━━━<br/>Furniture placement<br/>Occlusion rendering<br/>Depth-accurate AR"]:::outputStyle
    end
    
    System --> Robot
    System --> Assist
    System --> Industrial
    System --> AR
    
    classDef fusionStyle fill:#6c757d,stroke:#000,stroke-width:3px,color:#fff,font-weight:bold
    classDef outputStyle fill:#06d6a0,stroke:#000,stroke-width:2px,color:#000
```

---

## Legend

**Color Coding:**
- 🔵 **Intel Blue** - Hardware components (Intel RealSense D435i)
- 🔷 **Deep Blue** - Neural network encoders (DINOv2, ResNet50)
- 🔶 **Orange** - Decoders and processing (DPT, FPN, RPN)
- ⚫ **Gray** - Preprocessing and intermediate steps
- 🟢 **Green** - Final outputs and results
- 🟡 **Yellow** - Performance metrics

**Symbols:**
- ⏱ Latency timing information
- → Data flow direction
- ━━ Section separators
- • Bullet points for details

---

## Usage Instructions

### Render Online:
1. Copy any diagram above
2. Go to https://mermaid.live/
3. Paste and view instantly

### Use in Documentation:
- GitHub/GitLab README.md (auto-renders)
- Notion pages (paste as code block)
- Markdown preview in VS Code
- Confluence pages (via Mermaid plugin)

### Export as Image:
- Use Mermaid Live Editor export button
- Or Mermaid CLI: `mmdc -i diagram.mmd -o output.png`

### Import to Draw.io:
1. Open https://app.diagrams.net/
2. Arrange → Insert → Advanced → Mermaid
3. Paste diagram code
4. Converts to editable format!
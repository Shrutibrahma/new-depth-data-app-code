# Depth-Detection Pipeline

Joint monocular depth estimation and object detection for indoor 3D scene understanding, built on top of Depth-Anything and Faster R-CNN.

Given a single RGB image, this pipeline produces a depth map, object detections with bounding boxes, and per-object depth estimates. It also reports latency for each stage so you can see where the time goes.

---

## What's in this repo

```
newdatadepthapp/
  app/                  Main application code
    app.py              Streamlit web interface
    evaluate.py         Evaluation script (metrics, plots)
    train_detector.py   Faster R-CNN fine-tuning
    prepare_dataset.py  Dataset prep utilities
    run.py              CLI runner
    runtime_config.py   Environment-based config loader
    src/                Core Python modules (pipeline, dataset, metrics, models, utils)
    models/             Trained model weights (.pth, tracked via Git LFS)
    Depth-Anything/     Depth-Anything model code (ViT-S/B/L + DPT)
    dataset_train.json  Training split metadata
    dataset_val.json    Validation split metadata
  livedemo/             Standalone live demo variant (own README inside)
  docs/                 Results analysis, technical flow, pipeline diagrams, comparison with related work
  documents/            API reference, evaluation details, methodology, graphical abstract
  docker/               Docker entrypoint script
  Dockerfile
  docker-compose.yml
  .env.example          Environment variable template
  requirements.txt
```

---

## Getting started

### Prerequisites

- Python 3.10 or later
- A CUDA GPU is recommended (8 GB+ VRAM for ViT-B, 16 GB+ for ViT-L). CPU works but will be slow.
- Git LFS installed (`git lfs install`) -- the model weights are stored with LFS.

### Clone and install

```bash
git clone https://github.com/Shrutibrahma/Object-Depth_RGB.git
cd Object-Depth_RGB
git lfs pull          # downloads the .pth model files
pip install -r requirements.txt
```

### Set up your environment

Copy the example env file and edit it to match your local dataset paths:

```bash
cp .env.example .env
```

The `.env` file controls where the pipeline looks for datasets. The project-relative paths (model checkpoints, Depth-Anything root, cache dirs) are already set to sensible defaults. You only need to change the dataset paths if you want to run evaluation or training against your own data.

### Run the web interface

```bash
cd app
streamlit run app.py
```

Open `http://localhost:8501`. Upload an image, pick an encoder size, adjust the confidence threshold, and see the depth map and detections.

### Run evaluation

```bash
cd app
python evaluate.py --dataset SUNRGB --num_images 100 --score_threshold 0.5 --save_visualizations
```

Results (metrics JSON, plots) go into a `results/` directory.

### Use as a Python library

```python
from src.pipeline import DepthDetectionPipeline, PipelineConfig
from src.utils import load_image

config = PipelineConfig(encoder="vits")
pipeline = DepthDetectionPipeline(config)

img_np, img_tensor = load_image("your_image.jpg")
results = pipeline.process_image_simple(img_np)

for det in results["detections"]:
    print(f"{det['class_name']}: score={det['score']:.2f}, depth={det['mean_depth']:.3f}")
```

---

## Docker deployment

If you'd rather not install anything locally:

1. Copy `.env.example` to `.env` and set your dataset host paths.
2. Run:

```bash
docker compose up --build -d
```

3. Open `http://localhost:8501`.

The datasets are bind-mounted into the container (not copied into the image), so the Docker image stays small. Model and Hugging Face caches are also mounted externally to avoid re-downloading on rebuilds.

---

## Models

**Depth-Anything** (CVPR 2024) -- monocular depth estimation using ViT encoders trained on 62M+ images. Three sizes available: ViT-S (fast, good), ViT-B (balanced), ViT-L (best quality, slower). The Depth-Anything weights are downloaded automatically from Hugging Face on first run.

**Faster R-CNN** -- ResNet50-FPN backbone, fine-tuned on the MYSUN indoor scene dataset for ~15 object categories (bed, chair, table, sofa, TV, window, etc.). The trained checkpoint is included in the repo under `app/models/`.

---

## Evaluation metrics

Depth: MAE, RMSE, AbsRel, SqRel, and delta accuracy thresholds (1.25, 1.25^2, 1.25^3).

Detection: precision, recall, per-box depth MAE.

Latency: broken down by stage (preprocessing, depth estimation, object detection, postprocessing, total).

---

## Datasets

The pipeline was trained and evaluated on the MYSUN indoor scene dataset (10,335 RGB images with ground-truth depth maps and bounding box annotations). The dataset itself is not included in this repo due to size -- see the evaluation and methodology docs for details on the data format and how to set up your own.

---

## Project documentation

Detailed write-ups live in `docs/` and `documents/`:

- Results analysis and performance numbers
- Technical flow of the full pipeline
- Pipeline architecture diagrams
- Comparison with related depth estimation and detection methods
- API reference for the Python modules
- Evaluation methodology

---

## Citation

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

## License

Research use. Depth-Anything is Apache 2.0, Faster R-CNN (torchvision) is BSD-3-Clause.

#!/usr/bin/env python3
"""
Quick inference script for the Depth-Detection Pipeline.

Usage:
    python run.py /path/to/image.jpg [--output results/] [--threshold 0.5] [--encoder vits]
"""

import argparse
import os
import sys
import json
from pathlib import Path

# Add source to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runtime_config import (
    DATASETS,
    DEPTH_ANYTHING_ROOT,
    get_pipeline_device,
    load_class_mapping,
    resolve_path,
)


def main():
    parser = argparse.ArgumentParser(
        description="Run depth estimation and object detection on an image"
    )
    parser.add_argument("image", type=str, help="Path to input image")
    parser.add_argument(
        "--output", "-o", type=str, default="results",
        help="Output directory (default: results)"
    )
    parser.add_argument(
        "--threshold", "-t", type=float, default=0.5,
        help="Detection confidence threshold (default: 0.5)"
    )
    parser.add_argument(
        "--encoder", "-e", type=str, default="vits",
        choices=["vits", "vitb", "vitl"],
        help="Depth model encoder (default: vits)"
    )
    parser.add_argument(
        "--device", "-d", type=str, default=None,
        help="Device to use (default: auto-detect)"
    )
    parser.add_argument(
        "--dataset", type=str, default="SUNRGB",
        choices=list(DATASETS.keys()),
        help="Dataset to use for class mapping and default checkpoint selection",
    )
    parser.add_argument(
        "--dataset-json", type=str, default=None,
        help="Override the dataset JSON path used for class mapping",
    )
    parser.add_argument(
        "--dataset-root", type=str, default=None,
        help="Override the dataset root directory used for class mapping",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Override the detector checkpoint path",
    )
    parser.add_argument(
        "--depth-anything-root", type=str, default=None,
        help="Override the Depth-Anything repository path",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Don't save output files, just print results"
    )

    args = parser.parse_args()

    # Check input exists
    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    # Import here to avoid slow startup if just checking help
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image

    from src.pipeline import DepthDetectionPipeline, PipelineConfig
    from src.dataset import JointDataset
    from src.utils import load_image, visualize_results

    dataset_config = DATASETS[args.dataset]
    json_path = resolve_path(args.dataset_json) or dataset_config["json_path"]
    root_dir = resolve_path(args.dataset_root) or dataset_config["root_dir"]
    checkpoint = resolve_path(args.checkpoint) or dataset_config["model_checkpoint"]
    depth_anything_root = resolve_path(args.depth_anything_root) or DEPTH_ANYTHING_ROOT
    device = args.device or get_pipeline_device()

    print(f"Using device: {device}")
    print(f"Loading models (encoder: {args.encoder})...")

    if os.path.isfile(json_path) and os.path.isdir(root_dir):
        dataset = JointDataset(json_path=json_path, root_dir=root_dir)
        class_mapping = dataset.get_class_mapping()
    else:
        print(
            f"Warning: dataset metadata for '{args.dataset}' is unavailable. "
            "Falling back to class_mapping.json next to the checkpoint."
        )
        class_mapping = load_class_mapping(checkpoint)

    # Initialize pipeline
    config = PipelineConfig(
        depth_anything_root=depth_anything_root,
        detector_checkpoint=checkpoint,
        encoder=args.encoder,
        device=device,
        score_threshold=args.threshold,
    )

    pipeline = DepthDetectionPipeline(config, class_mapping=class_mapping)

    # Load and process image
    print(f"Processing: {args.image}")
    img_np, img_tensor = load_image(args.image)
    results = pipeline.process_image_simple(img_np, score_threshold=args.threshold)

    # Print results
    latency = results["latency"]
    detections = results["detections"]

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Image size: {results['image_size'][1]} x {results['image_size'][0]}")
    print(f"Objects detected: {len(detections)}")
    print(f"\nLatency breakdown:")
    print(f"  Total:          {latency.total_ms:7.1f} ms")
    print(f"  Depth:          {latency.depth_estimation_ms:7.1f} ms")
    print(f"  Detection:      {latency.detection_ms:7.1f} ms")
    print(f"  Preprocessing:  {latency.preprocessing_ms:7.1f} ms")
    print(f"  Postprocessing: {latency.postprocessing_ms:7.1f} ms")

    if detections:
        print(f"\nDetections (threshold={args.threshold}):")
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["box"]
            print(
                f"  [{i+1}] {det['class_name']:15s} "
                f"conf={det['score']:.3f} "
                f"depth={det['mean_depth']:.4f} "
                f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})"
            )
    else:
        print("\nNo objects detected above threshold.")

    # Save outputs
    if not args.no_save:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        base_name = Path(args.image).stem

        # Save visualization
        fig = visualize_results(
            img_np,
            results["depth_normalized"],
            detections,
            pipeline.id_to_class,
        )
        vis_path = output_dir / f"{base_name}_result.png"
        fig.savefig(vis_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"\nSaved visualization: {vis_path}")

        # Save depth map
        depth_colored = plt.cm.magma(results["depth_normalized"])[:, :, :3]
        depth_img = (depth_colored * 255).astype(np.uint8)
        depth_path = output_dir / f"{base_name}_depth.png"
        Image.fromarray(depth_img).save(depth_path)
        print(f"Saved depth map: {depth_path}")

        # Save JSON results
        json_data = {
            "image": args.image,
            "image_size": list(results["image_size"]),
            "detections": detections,
            "depth_stats": {
                "min": float(results["depth_normalized"].min()),
                "max": float(results["depth_normalized"].max()),
                "mean": float(results["depth_normalized"].mean()),
            },
            "latency": latency.to_dict(),
            "config": {
                "encoder": args.encoder,
                "threshold": args.threshold,
                "device": device,
            }
        }
        json_path = output_dir / f"{base_name}_results.json"
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)
        print(f"Saved JSON: {json_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()

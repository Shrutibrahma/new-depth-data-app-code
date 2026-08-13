#!/usr/bin/env python3
"""
Evaluation Script for Depth-Detection Pipeline.

This script runs comprehensive evaluation on the MYSUN dataset,
computing metrics for both depth estimation and object detection.

Usage:
    python evaluate.py --num_images 100 --score_threshold 0.5

Output:
    - Prints detailed metrics summary
    - Saves metrics to results/metrics.json
    - Generates visualization plots in results/
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# Add source to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runtime_config import DATASETS, DEPTH_ANYTHING_ROOT, get_pipeline_device, resolve_path
from src.pipeline import DepthDetectionPipeline, PipelineConfig
from src.dataset import JointDataset, DatasetInfo
from src.metrics import MetricsCalculator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Depth-Detection Pipeline on MYSUN dataset"
    )
    parser.add_argument(
        "--num_images", type=int, default=100,
        help="Number of images to evaluate (default: 100)"
    )
    parser.add_argument(
        "--score_threshold", type=float, default=0.5,
        help="Detection confidence threshold (default: 0.5)"
    )
    parser.add_argument(
        "--encoder", type=str, default="vits",
        choices=["vits", "vitb", "vitl"],
        help="Depth-Anything encoder size (default: vits)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results",
        help="Output directory for results (default: results)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--save_visualizations", action="store_true",
        help="Save visualization images"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Device to use (default: auto-detect)"
    )
    parser.add_argument(
        "--dataset", type=str, default="SUNRGB",
        choices=list(DATASETS.keys()),
        help="Dataset configuration to evaluate",
    )
    parser.add_argument(
        "--dataset-json", type=str, default=None,
        help="Override the dataset JSON annotation path",
    )
    parser.add_argument(
        "--dataset-root", type=str, default=None,
        help="Override the dataset root directory",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Override the detector checkpoint path",
    )
    parser.add_argument(
        "--depth-anything-root", type=str, default=None,
        help="Override the Depth-Anything repository path",
    )
    return parser.parse_args()


def create_result_plots(metrics_calc, output_dir: Path):
    """Generate and save result plots."""
    metrics = metrics_calc.compute_metrics()

    # Plot 1: Per-class depth MAE
    if metrics.per_class_depth_mae:
        fig, ax = plt.subplots(figsize=(12, 6))
        classes = list(metrics.per_class_depth_mae.keys())
        maes = list(metrics.per_class_depth_mae.values())

        bars = ax.barh(classes, maes, color=plt.cm.viridis(np.linspace(0.2, 0.8, len(classes))))
        ax.set_xlabel("Mean Absolute Error (MAE)")
        ax.set_title("Per-Class Depth MAE (Predicted vs Ground Truth)")
        ax.axvline(x=metrics.per_box_depth_mae, color='red', linestyle='--',
                   label=f'Overall MAE: {metrics.per_box_depth_mae:.4f}')
        ax.legend()

        for bar, mae in zip(bars, maes):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                    f'{mae:.4f}', va='center', fontsize=9)

        plt.tight_layout()
        fig.savefig(output_dir / "per_class_depth_mae.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {output_dir / 'per_class_depth_mae.png'}")

    # Plot 2: Depth metrics summary
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Error metrics bar chart
    d = metrics.depth_metrics
    error_names = ['MAE', 'RMSE', 'Abs Rel', 'Sq Rel', 'Log MAE']
    error_vals = [d.mae, d.rmse, d.abs_rel, d.sq_rel, d.log_mae]

    axes[0].bar(error_names, error_vals, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6'])
    axes[0].set_ylabel("Error Value")
    axes[0].set_title("Depth Estimation Error Metrics")
    for i, v in enumerate(error_vals):
        axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontsize=10)

    # Delta accuracy metrics
    delta_names = ['δ < 1.25', 'δ < 1.25²', 'δ < 1.25³']
    delta_vals = [d.delta_1 * 100, d.delta_2 * 100, d.delta_3 * 100]

    axes[1].bar(delta_names, delta_vals, color=['#27ae60', '#2980b9', '#8e44ad'])
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Depth Estimation Accuracy (δ thresholds)")
    axes[1].set_ylim(0, 105)
    for i, v in enumerate(delta_vals):
        axes[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=10)

    plt.tight_layout()
    fig.savefig(output_dir / "depth_metrics_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_dir / 'depth_metrics_summary.png'}")

    # Plot 3: Detection metrics
    det = metrics.detection_metrics
    fig, ax = plt.subplots(figsize=(8, 5))

    det_names = ['Precision', 'Recall']
    det_vals = [det.precision * 100, det.recall * 100]

    bars = ax.bar(det_names, det_vals, color=['#3498db', '#e74c3c'], width=0.5)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Object Detection Metrics")
    ax.set_ylim(0, 105)

    for bar, val in zip(bars, det_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', fontsize=12)

    ax.text(0.02, 0.98, f'TP: {det.num_true_positives}\nFP: {det.num_false_positives}',
            transform=ax.transAxes, fontsize=10, va='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    fig.savefig(output_dir / "detection_metrics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_dir / 'detection_metrics.png'}")


def main():
    """Main evaluation function."""
    args = parse_args()

    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("DEPTH-DETECTION PIPELINE EVALUATION")
    print("=" * 60)
    print(f"Number of images: {args.num_images}")
    print(f"Score threshold:  {args.score_threshold}")
    print(f"Encoder:          {args.encoder}")
    print(f"Dataset:          {args.dataset}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)

    # Load dataset
    print("\nLoading dataset...")
    dataset_config = DATASETS[args.dataset]
    json_path = resolve_path(args.dataset_json) or dataset_config["json_path"]
    root_dir = resolve_path(args.dataset_root) or dataset_config["root_dir"]
    checkpoint = resolve_path(args.checkpoint) or dataset_config["model_checkpoint"]
    depth_anything_root = resolve_path(args.depth_anything_root) or DEPTH_ANYTHING_ROOT

    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"Dataset annotation JSON not found: {json_path}")
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Dataset root directory not found: {root_dir}")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Detector checkpoint not found: {checkpoint}")

    dataset = JointDataset(json_path, root_dir)

    # Print dataset info
    ds_info = DatasetInfo(dataset)
    ds_info.print_summary()

    # Save dataset info
    with open(output_dir / "dataset_info.json", "w") as f:
        json.dump(ds_info.to_dict(), f, indent=2)

    # Load pipeline
    print("\nLoading pipeline...")
    device = args.device or get_pipeline_device()

    config = PipelineConfig(
        depth_anything_root=depth_anything_root,
        detector_checkpoint=checkpoint,
        encoder=args.encoder,
        device=device,
        score_threshold=args.score_threshold,
    )

    pipeline = DepthDetectionPipeline(config, class_mapping=dataset.get_class_mapping())

    # Initialize metrics calculator
    metrics_calc = MetricsCalculator(id_to_class=dataset.get_class_mapping())

    # Select random indices
    n = len(dataset)
    num_images = min(args.num_images, n)
    indices = np.random.choice(n, size=num_images, replace=False)

    print(f"\nEvaluating on {num_images} images...")

    # Evaluation loop
    for i, idx in enumerate(tqdm(indices, desc="Processing")):
        try:
            img_t, target = dataset[idx]
            depth_gt = target["depth"].squeeze().numpy()
            img_np = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            H, W = img_np.shape[:2]

            # Run pipeline
            results = pipeline.process_image(
                img_np, img_t, depth_gt,
                score_threshold=args.score_threshold
            )

            depth_pred = results["depth_normalized"]
            detections = results["detections"]

            # Add depth sample for metrics
            metrics_calc.add_depth_sample(depth_pred, depth_gt)

            # Add detection samples
            gt_boxes = target["boxes"].numpy()
            gt_labels = target["labels"].numpy()

            if len(detections) > 0:
                pred_boxes = np.array([d["box"] for d in detections])
                pred_scores = np.array([d["score"] for d in detections])
                pred_labels = np.array([d["label"] for d in detections])

                metrics_calc.add_detection_sample(
                    pred_boxes, pred_scores, pred_labels,
                    gt_boxes, gt_labels
                )

                # Add per-box depth samples
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det["box"]]
                    if x2 > x1 and y2 > y1:
                        crop_gt = depth_gt[y1:y2, x1:x2]
                        if crop_gt.size > 0:
                            metrics_calc.add_box_depth_sample(
                                det["label"],
                                det["mean_depth"],
                                float(crop_gt.mean())
                            )

            # Save sample visualizations
            if args.save_visualizations and i < 10:
                from src.utils import visualize_comparison
                fig = visualize_comparison(
                    img_np, depth_pred, depth_gt,
                    detections, dataset.get_class_mapping()
                )
                fig.savefig(output_dir / f"sample_{idx:05d}.png", dpi=100, bbox_inches="tight")
                plt.close(fig)

        except Exception as e:
            print(f"\nError processing sample {idx}: {e}")
            continue

    # Print and save metrics
    print("\n")
    metrics_calc.print_summary()

    # Save metrics JSON
    metrics_calc.save_metrics(output_dir / "metrics.json")

    # Generate plots
    print("\nGenerating result plots...")
    create_result_plots(metrics_calc, output_dir)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()

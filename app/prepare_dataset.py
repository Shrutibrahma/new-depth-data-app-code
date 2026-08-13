"""
Convert data_tracking_new.csv into COCO-style JSON for JointDataset training.

Reads:  C:/Users/SeemanthK/Downloads/data_new/data_new/data_tracking_new.csv
Writes: showcase/dataset_train.json  (used by JointDataset)

Usage:
    python prepare_dataset.py
"""

import csv
import json
import os
import ast
from pathlib import Path


DATA_DIR = r"C:\Users\SeemanthK\Downloads\data_new\data_new"
CSV_PATH = os.path.join(DATA_DIR, "data_tracking_new.csv")
OUTPUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_train.json")


def parse_bbox(bbox_str):
    """Parse bounding box string '[x1, y1, x2, y2]' into list of ints."""
    try:
        bbox = ast.literal_eval(bbox_str)
        if isinstance(bbox, list) and len(bbox) == 4:
            return [int(v) for v in bbox]
    except (ValueError, SyntaxError):
        pass
    return None


def main():
    # Read CSV and group annotations by image (timestamp)
    image_annotations = {}  # timestamp -> list of annotation dicts
    skipped = 0

    with open(CSV_PATH, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cls = row['class']
            conf = float(row.get('confidence', 0))

            # Skip unlabeled
            if cls == 'none' or conf == 0:
                continue

            bbox = parse_bbox(row['bounding_box'])
            if bbox is None:
                skipped += 1
                continue

            # Validate bbox: x2 > x1 and y2 > y1
            x1, y1, x2, y2 = bbox
            if x2 <= x1 or y2 <= y1:
                skipped += 1
                continue

            ts = row['timestamp']

            # Build RGB image path (relative to DATA_DIR)
            rgb_filename = f"{ts}_rgb.png"
            rgb_path = os.path.join(DATA_DIR, rgb_filename)
            if not os.path.exists(rgb_path):
                skipped += 1
                continue

            if ts not in image_annotations:
                image_annotations[ts] = {
                    "image_path": rgb_path,
                    "depth_path": os.path.join(DATA_DIR, f"{ts}_depth.npy"),
                    "annotations": []
                }

            image_annotations[ts]["annotations"].append({
                "classname": cls,
                "bbox": bbox,  # [x1, y1, x2, y2]
                "confidence": conf,
            })

    # Convert to JointDataset JSON format: list of dicts
    dataset = []
    for ts, entry in image_annotations.items():
        dataset.append({
            "image_path": entry["image_path"],
            "depth_path": entry["depth_path"],
            "annotations": entry["annotations"],
        })

    # Collect class stats
    all_classes = set()
    for item in dataset:
        for ann in item["annotations"]:
            all_classes.add(ann["classname"])

    # Split: 80% train, 20% val
    import random
    random.seed(42)
    random.shuffle(dataset)
    split_idx = int(len(dataset) * 0.8)
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]

    # Save
    train_path = OUTPUT_JSON
    val_path = OUTPUT_JSON.replace("_train.json", "_val.json")

    with open(train_path, 'w') as f:
        json.dump(train_data, f, indent=2)

    with open(val_path, 'w') as f:
        json.dump(val_data, f, indent=2)

    print(f"Dataset prepared:")
    print(f"  Total labeled images: {len(dataset)}")
    print(f"  Train: {len(train_data)} images -> {train_path}")
    print(f"  Val:   {len(val_data)} images -> {val_path}")
    print(f"  Classes: {len(all_classes)}")
    print(f"  Skipped rows: {skipped}")
    print(f"\nClass list ({len(all_classes)}):")
    for i, cls in enumerate(sorted(all_classes), 1):
        count = sum(1 for item in dataset for ann in item["annotations"] if ann["classname"] == cls)
        print(f"  {i:3d}. {cls} ({count})")


if __name__ == "__main__":
    main()

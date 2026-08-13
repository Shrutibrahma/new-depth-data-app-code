"""
Train Faster R-CNN on the new labeled dataset.

Uses dataset_train.json / dataset_val.json created by prepare_dataset.py.
Produces a new checkpoint with proper class names (Person, Knife, Car, etc.)

Usage:
    python train_detector.py                          # default: 10 epochs
    python train_detector.py --epochs 20 --batch 4    # custom
    python train_detector.py --resume models/detector_new_ep5.pth --epochs 10

Outputs:
    models/detector_new_ep{N}.pth   - checkpoint per epoch
    models/detector_new_final.pth   - final checkpoint
    models/class_mapping.json       - class name mapping {id: name}
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.utils.data
import cv2
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ============================================================
# Dataset
# ============================================================

class DetectionDataset(torch.utils.data.Dataset):
    """Simple detection dataset from our JSON format."""

    def __init__(self, json_path, max_size=640):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.max_size = max_size

        # Build class mapping from all annotations
        classes = set()
        for item in self.data:
            for ann in item['annotations']:
                classes.add(ann['classname'])
        self.class_to_id = {name: i + 1 for i, name in enumerate(sorted(classes))}
        self.class_to_id['background'] = 0
        self.id_to_class = {v: k for k, v in self.class_to_id.items()}
        self.num_classes = len(self.class_to_id)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load image
        img = cv2.imread(item['image_path'])
        if img is None:
            # Return dummy on failure
            img = np.zeros((self.max_size, self.max_size, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]

        # Resize if needed (keep aspect ratio)
        scale = 1.0
        if max(h, w) > self.max_size:
            scale = self.max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            h, w = new_h, new_w

        # Parse annotations
        boxes = []
        labels = []
        for ann in item['annotations']:
            bbox = ann['bbox']  # [x1, y1, x2, y2]
            x1 = max(0, int(bbox[0] * scale))
            y1 = max(0, int(bbox[1] * scale))
            x2 = min(w, int(bbox[2] * scale))
            y2 = min(h, int(bbox[3] * scale))

            # Validate box
            if x2 > x1 + 1 and y2 > y1 + 1:
                boxes.append([x1, y1, x2, y2])
                labels.append(self.class_to_id[ann['classname']])

        if len(boxes) == 0:
            # Need at least one box for Faster R-CNN
            boxes = [[0, 0, 1, 1]]
            labels = [0]

        # Convert to tensors
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }
        return img_tensor, target


def collate_fn(batch):
    """Custom collate for variable-size images."""
    return tuple(zip(*batch))


# ============================================================
# Model
# ============================================================

def create_model(num_classes, pretrained=True):
    """Create Faster R-CNN with custom number of classes."""
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    try:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    except TypeError:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


# ============================================================
# Training Loop
# ============================================================

def train_one_epoch(model, optimizer, data_loader, device, epoch):
    model.train()
    total_loss = 0
    num_batches = 0

    for batch_idx, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        # Gradient clipping to prevent explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += losses.item()
        num_batches += 1

        if (batch_idx + 1) % 20 == 0:
            avg_loss = total_loss / num_batches
            print(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(data_loader)} | "
                  f"Loss: {losses.item():.4f} | Avg: {avg_loss:.4f}")

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, data_loader, device):
    """Quick validation: run model in eval mode, report avg loss."""
    model.train()  # Faster R-CNN needs train mode to return losses
    total_loss = 0
    num_batches = 0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        total_loss += losses.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Train Faster R-CNN detector")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=2, help="Batch size (keep small for 16GB RAM)")
    parser.add_argument("--lr", type=float, default=0.005, help="Learning rate")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--img-size", type=int, default=640, help="Max image size")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 for Windows)")
    args = parser.parse_args()

    HERE = os.path.dirname(os.path.abspath(__file__))
    train_json = os.path.join(HERE, "dataset_train.json")
    val_json = os.path.join(HERE, "dataset_val.json")
    model_dir = os.path.join(HERE, "models")
    os.makedirs(model_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: epochs={args.epochs}, batch={args.batch}, lr={args.lr}, img_size={args.img_size}")

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = DetectionDataset(train_json, max_size=args.img_size)
    val_dataset = DetectionDataset(val_json, max_size=args.img_size)
    print(f"  Train: {len(train_dataset)} images")
    print(f"  Val:   {len(val_dataset)} images")
    print(f"  Classes: {train_dataset.num_classes} (including background)")

    # Save class mapping
    mapping_path = os.path.join(model_dir, "class_mapping.json")
    with open(mapping_path, 'w') as f:
        json.dump({str(k): v for k, v in train_dataset.id_to_class.items()}, f, indent=2)
    print(f"  Class mapping saved to {mapping_path}")

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, collate_fn=collate_fn
    )

    # Create model
    print(f"\nCreating Faster R-CNN with {train_dataset.num_classes} classes...")
    model = create_model(train_dataset.num_classes)

    if args.resume:
        print(f"Resuming from {args.resume}")
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state)

    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable:    {trainable_params:,}")

    # Optimizer & scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    # Training loop
    print(f"\n{'='*60}")
    print(f"Starting training...")
    print(f"{'='*60}\n")

    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)

        # Validate
        val_loss = evaluate(model, val_loader, device)

        lr_scheduler.step()
        elapsed = time.time() - t0

        print(f"\nEpoch {epoch}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
              f"Time: {elapsed:.0f}s")

        # Save checkpoint every epoch
        ckpt_path = os.path.join(model_dir, f"detector_new_ep{epoch}.pth")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  Saved: {ckpt_path}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = os.path.join(model_dir, "detector_new_best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  New best model! Val loss: {val_loss:.4f}")

    # Save final
    final_path = os.path.join(model_dir, "detector_new_final.pth")
    torch.save(model.state_dict(), final_path)
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Final model: {final_path}")
    print(f"  Class mapping: {mapping_path}")
    print(f"\nTo use in app.py, update _DETECTOR_CHECKPOINT to point to:")
    print(f"  {final_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

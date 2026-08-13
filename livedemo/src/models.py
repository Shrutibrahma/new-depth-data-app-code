"""
Model definitions for the Depth-Detection Pipeline.

Contains:
- DetectionModel: Faster R-CNN based object detector
- Model loading utilities
"""

import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class DetectionModel(nn.Module):
    """
    Object detection model based on Faster R-CNN with ResNet50-FPN backbone.

    This model is fine-tuned for detecting objects in indoor scenes,
    working alongside depth estimation for 3D scene understanding.

    Attributes:
        detector: The underlying Faster R-CNN model
        num_classes: Number of object classes (including background)

    Example:
        >>> model = DetectionModel(num_classes=15)
        >>> model.load_state_dict(torch.load('checkpoint.pth'))
        >>> model.eval()
        >>> predictions = model([image_tensor])
    """

    def __init__(self, num_classes: int):
        """
        Initialize the detection model.

        Args:
            num_classes: Number of classes to detect (including background class 0)
        """
        super().__init__()
        self.num_classes = num_classes

        # Load pretrained Faster R-CNN
        try:
            self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                weights="DEFAULT"
            )
        except TypeError:
            # Fallback for older torchvision versions
            self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(
                pretrained=True
            )

        # Replace the classifier head for our custom classes
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.detector.roi_heads.box_predictor = FastRCNNPredictor(
            in_features, num_classes
        )

    def forward(self, images, targets=None):
        """
        Forward pass through the detector.

        Args:
            images: List of image tensors [C, H, W]
            targets: Optional list of target dictionaries (for training)

        Returns:
            During training: Dict of losses
            During inference: List of prediction dictionaries with keys:
                - boxes: [N, 4] tensor of bounding boxes
                - labels: [N] tensor of class labels
                - scores: [N] tensor of confidence scores
        """
        # Ensure all images are 3-channel
        fixed_images = []
        for img in images:
            if img.dim() == 2:
                img = img.unsqueeze(0).repeat(3, 1, 1)

            C = img.shape[0]
            if C == 1:
                img = img.repeat(3, 1, 1)
            elif C == 2:
                third = img[0:1, :, :]
                img = torch.cat([img, third], dim=0)
            elif C > 3:
                img = img[:3, :, :]

            fixed_images.append(img)

        return self.detector(fixed_images, targets)


def load_detection_model(checkpoint_path: str, num_classes: int, device: torch.device):
    """
    Load a trained detection model from checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint file
        num_classes: Number of classes the model was trained on
        device: Device to load the model onto (cuda/cpu)

    Returns:
        Loaded DetectionModel in eval mode
    """
    model = DetectionModel(num_classes)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

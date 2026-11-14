"""
PYROS Reference ResNet-18 Baseline Model.

Standard torchvision ResNet-18 initialized with ImageNet-1K pretrained weights
and a replaced 2-output classification head for multi-label [smoke, fire] prediction.
All layers remain trainable (full network fine-tuning benchmark).
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class Reference_ResNet18_Baseline(nn.Module):
    """
    Reference benchmark vision model.
    Backbone: ResNet-18 (He et al., CVPR 2016)
    Pretrained Weights: ResNet18_Weights.IMAGENET1K_V1 (torchvision)
    All layers trainable.
    Output: 2 raw logits for [smoke, fire] multi-label classification.
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)

        # Replace 1000-class ImageNet head with 2-class linear projection
        in_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x (torch.Tensor): Input tensor of shape (B, 3, 224, 224).
        Returns:
            torch.Tensor: Logits tensor of shape (B, 2).
        """
        return self.backbone(x)

    def get_parameter_counts(self):
        """Returns (trainable_params, frozen_params, total_params)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, frozen, total


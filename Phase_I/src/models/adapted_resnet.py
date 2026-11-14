"""
PYROS Adapted ResNet-18 Model.

Domain-adapted transfer learning architecture for wildfire hazard classification.
Backbone: ResNet-18 (ImageNet-1K pretrained).
Early layers (conv1, bn1, layer1, layer2, layer3) are frozen to retain general low-level vision filters.
High-level semantic layer (layer4) and a custom 2-stage non-linear classification head are fine-tuned.
Frozen BatchNorm layers are strictly maintained in eval mode during training to prevent running statistics drift.
"""

from typing import List
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class PYROS_Adapted_ResNet18(nn.Module):
    """
    Domain-adapted wildfire classification model.
    Freezes conv1 through layer3; unfreezes layer4 and custom projection head.
    Output: 2 raw logits for [smoke, fire].
    """

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        hidden_dim: int = 128
    ):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.dropout_rate = dropout_rate
        self.hidden_dim = hidden_dim

        # Load backbone
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Layers to freeze
        self.freeze_layers = ["conv1", "bn1", "layer1", "layer2", "layer3"]

        # Freeze early layers
        for name, child in backbone.named_children():
            if name in self.freeze_layers:
                for param in child.parameters():
                    param.requires_grad = False

        # Custom classification head
        in_features = backbone.fc.in_features  # 512
        custom_head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes)
        )
        backbone.fc = custom_head
        self.backbone = backbone

    def train(self, mode: bool = True):
        """
        Override train mode to guarantee that frozen layers,
        specifically BatchNorm2d layers in conv1-layer3, stay in eval mode.
        This prevents batch statistics drift and corruption on small batches.
        """
        super().train(mode)
        if mode:
            for name, module in self.named_modules():
                if any(name.startswith(f"backbone.{layer}") for layer in self.freeze_layers):
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x (torch.Tensor): Input tensor (B, 3, 224, 224).
        Returns:
            torch.Tensor: Logits (B, 2).
        """
        return self.backbone(x)

    def get_parameter_counts(self):
        """Returns (trainable_params, frozen_params, total_params)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, frozen, total


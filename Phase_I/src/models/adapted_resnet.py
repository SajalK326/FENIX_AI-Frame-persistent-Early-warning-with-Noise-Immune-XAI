from typing import List
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class PYROS_Adapted_ResNet18(nn.Module):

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

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        self.freeze_layers = ["conv1", "bn1", "layer1", "layer2", "layer3"]

        for name, child in backbone.named_children():
            if name in self.freeze_layers:
                for param in child.parameters():
                    param.requires_grad = False

        in_features = backbone.fc.in_features
        custom_head = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes)
        )
        backbone.fc = custom_head
        self.backbone = backbone

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            for name, module in self.named_modules():
                if any(name.startswith(f"backbone.{layer}") for layer in self.freeze_layers):
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_parameter_counts(self):
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, frozen, total


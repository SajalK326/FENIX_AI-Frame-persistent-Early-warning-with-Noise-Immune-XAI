"""
PYROS Custom 4-Stage Convolutional Neural Network (Scratch CNN).

Trained entirely from random initialization (no pretrained weights).
Serves as the architectural control baseline to quantify the exact marginal gain
conferred by transfer learning on D-Fire.
"""

import torch
import torch.nn as nn


class Scratch_CNN(nn.Module):
    """
    4-Stage Convolutional Architecture for Wildfire Hazard Classification.
    Stage 1: Conv(3->32, 3x3) -> BN -> ReLU -> MaxPool (112x112)
    Stage 2: Conv(32->64, 3x3) -> BN -> ReLU -> MaxPool (56x56)
    Stage 3: Conv(64->128, 3x3) -> BN -> ReLU -> MaxPool (28x28)
    Stage 4: Conv(128->256, 3x3) -> BN -> ReLU -> AdaptiveAvgPool (1x1)
    Classifier: Dropout(0.3) -> Linear(256->64) -> ReLU -> Linear(64->2)
    """

    def __init__(self, num_classes: int = 2, dropout_rate: float = 0.3):
        super().__init__()
        self.num_classes = num_classes

        self.features = nn.Sequential(
            # Stage 1
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (32, 112, 112)

            # Stage 2
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (64, 56, 56)

            # Stage 3
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (128, 28, 28)

            # Stage 4
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))           # -> (256, 1, 1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming (He) normal initialization for conv layers, zeros for biases."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x (torch.Tensor): Input tensor (B, 3, 224, 224).
        Returns:
            torch.Tensor: Logits (B, 2).
        """
        feats = self.features(x)
        logits = self.classifier(feats)
        return logits

    def get_parameter_counts(self):
        """Returns (trainable_params, frozen_params, total_params)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, frozen, total


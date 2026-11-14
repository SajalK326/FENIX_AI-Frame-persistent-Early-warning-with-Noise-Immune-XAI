"""
PYROS Model Architectures Package.
Provides baseline reference, domain-adapted fine-tuned model, and scratch CNN.
"""

from typing import Union
import torch.nn as nn

from Phase_I.src.models.baseline_resnet import Reference_ResNet18_Baseline
from Phase_I.src.models.adapted_resnet import PYROS_Adapted_ResNet18
from Phase_I.src.models.scratch_cnn import Scratch_CNN


def get_model(model_name: str, num_classes: int = 2, pretrained: bool = True, **kwargs) -> nn.Module:
    """
    Factory function to instantiate PYROS models.

    Args:
        model_name: One of 'Reference_ResNet18_Baseline', 'PYROS_Adapted_ResNet18', 'Scratch_CNN'.
        num_classes: Number of output targets (default: 2 for multi-label [smoke, fire]).
        pretrained: Whether to load ImageNet weights (ignored for Scratch_CNN).

    Returns:
        nn.Module: Instantiated PyTorch model.
    """
    if model_name == "Reference_ResNet18_Baseline":
        return Reference_ResNet18_Baseline(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "PYROS_Adapted_ResNet18":
        dropout = kwargs.get("dropout_rate", 0.3)
        hidden = kwargs.get("hidden_dim", 128)
        return PYROS_Adapted_ResNet18(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout,
            hidden_dim=hidden
        )
    elif model_name == "Scratch_CNN":
        dropout = kwargs.get("dropout_rate", 0.3)
        return Scratch_CNN(num_classes=num_classes, dropout_rate=dropout)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Supported: "
                         f"['Reference_ResNet18_Baseline', 'PYROS_Adapted_ResNet18', 'Scratch_CNN']")


__all__ = [
    "Reference_ResNet18_Baseline",
    "PYROS_Adapted_ResNet18",
    "Scratch_CNN",
    "get_model"
]

"""
PYROS D-Fire Dataset and DataLoader Module.

Implements PyTorch Dataset for multi-label fire and smoke classification [smoke, fire],
standard ImageNet preprocessing (224x224), deterministic seeded DataLoader,
and domain-specific data augmentations.
"""

import os
import random
from pathlib import Path
from typing import Optional, Callable, Dict, Any, Tuple, Union
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Standard ImageNet normalization parameters
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(is_train: bool = True, image_size: Tuple[int, int] = (224, 224)) -> transforms.Compose:
    """
    Returns torchvision transforms for D-Fire classification.

    Resolution Strategy:
    D-Fire frames are predominantly 16:9 widescreen landscape (mean ~984x582).
    - For training: Mild RandomResizedCrop (scale 0.85-1.0) and RandomHorizontalFlip
      are applied, followed by subtle brightness/contrast jitter.
      Hue jitter is explicitly zeroed (hue=0.0) to prevent atmospheric haze, clouds,
      or mountain fog from shifting into false fire hues.
    - For validation/testing: Deterministic bilinear Resize to (224, 224) is applied
      without distortion-introducing cropping or letterbox padding artifacts.

    Args:
        is_train (bool): Whether to return train or eval transforms.
        image_size (tuple): Target spatial resolution (H, W). Default: (224, 224).

    Returns:
        transforms.Compose: Composed torchvision transform.
    """
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.85, 1.0),
                ratio=(0.9, 1.1),
                interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            # Brightness and contrast adjustment without hue distortion
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])


class DFireDataset(Dataset):
    """
    PyTorch Dataset for D-Fire multi-label classification.
    Target format: [smoke, fire] as float32 binary indicators.
    - Negative/Neither: [0.0, 0.0]
    - Smoke only: [1.0, 0.0]
    - Fire only: [0.0, 1.0]
    - Both smoke and fire: [1.0, 1.0]
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        data_root: Union[str, Path] = "data",
        is_train: bool = False,
        transform: Optional[Callable] = None
    ):
        """
        Args:
            manifest_path: Path to split CSV manifest (e.g. Phase_I/splits/train.csv).
            data_root: Root directory where raw images/labels reside (e.g. data).
            is_train: Whether this dataset is used for training.
            transform: Optional custom transform override.
        """
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.is_train = is_train

        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found: {self.manifest_path}")

        self.df = pd.read_csv(self.manifest_path)
        self.transform = transform if transform is not None else get_transforms(is_train=is_train)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        row = self.df.iloc[idx]

        # Resolve image path: relative to data_root or absolute fallback
        img_rel = str(row['image_path']).replace('\\', '/')
        img_path = self.data_root / img_rel
        if not img_path.exists():
            # Fallback if manifest stored relative to repo root
            if Path(img_rel).exists():
                img_path = Path(img_rel)
            else:
                raise FileNotFoundError(f"Image not found at {img_path} or {img_rel}")

        # Load RGB image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Corrupt or unreadable image at {img_path}: {e}")

        # Apply transforms
        tensor_img = self.transform(image)

        # Multi-label target: [smoke, fire]
        smoke_val = float(row['has_smoke'])
        fire_val = float(row['has_fire'])
        target = torch.tensor([smoke_val, fire_val], dtype=torch.float32)

        meta = {
            'image_id': str(row['image_id']),
            'category': str(row['category']),
            'cluster_id': int(row.get('cluster_id', -1)),
            'image_path': str(img_rel)
        }

        return tensor_img, target, meta


def seed_worker(worker_id: int):
    """Seed individual DataLoader workers deterministically."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    manifest_path: Union[str, Path],
    data_root: Union[str, Path] = "data",
    is_train: bool = False,
    batch_size: int = 32,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    shuffle: Optional[bool] = None
) -> DataLoader:
    """
    Factory function creating fully reproducible PyTorch DataLoader.

    Args:
        manifest_path: Path to split CSV.
        data_root: Root data path.
        is_train: Training vs Eval mode.
        batch_size: Mini-batch size.
        num_workers: Worker processes (0 or 2 recommended on Windows).
        pin_memory: Fast host-to-device memory copy.
        seed: Random seed.
        shuffle: Whether to shuffle. Defaults to True for train, False for eval.

    Returns:
        DataLoader: Deterministically seeded DataLoader.
    """
    dataset = DFireDataset(
        manifest_path=manifest_path,
        data_root=data_root,
        is_train=is_train
    )

    should_shuffle = is_train if shuffle is None else shuffle

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=should_shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=generator
    )


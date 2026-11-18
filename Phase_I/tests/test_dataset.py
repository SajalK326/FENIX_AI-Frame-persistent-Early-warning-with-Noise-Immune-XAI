"""
Unit and Integration Tests for PYROS Dataset & Data Pipeline.
Run via: pytest Phase_I/tests/test_dataset.py -v
"""

from pathlib import Path
import random
import pytest
import numpy as np
import pandas as pd
import torch

from Phase_I.src.utils.seed import set_seed
from Phase_I.src.data.dataset import DFireDataset, create_dataloader


DATA_ROOT = Path("data")
SPLITS_DIR = Path("Phase_I/splits")


def test_tensor_shapes():
    """Verify image and target tensor dimensions."""
    val_csv = SPLITS_DIR / "val.csv"
    assert val_csv.exists(), "val.csv split manifest missing"

    dataset = DFireDataset(manifest_path=val_csv, data_root=DATA_ROOT, is_train=False)
    assert len(dataset) == 3229, f"Expected 3,229 images in val set, got {len(dataset)}"

    img, target, meta = dataset[0]
    # Check image tensor shape: [3, 224, 224]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224), f"Expected shape (3, 224, 224), got {img.shape}"
    assert img.dtype == torch.float32

    # Check target tensor shape: [2]
    assert isinstance(target, torch.Tensor)
    assert target.shape == (2,), f"Expected target shape (2,), got {target.shape}"
    assert target.dtype == torch.float32
    assert target[0].item() in (0.0, 1.0)
    assert target[1].item() in (0.0, 1.0)


def test_label_correctness_against_yolo_files():
    """
    Verify that manifest labels [has_smoke, has_fire] strictly match
    the ground truth YOLO annotation .txt files on disk.
    YOLO class mapping: 0 = smoke, 1 = fire.
    """
    for split_name in ['train', 'val', 'test']:
        csv_path = SPLITS_DIR / f"{split_name}.csv"
        df = pd.read_csv(csv_path)

        # Sample 30 random records from each split
        sample_df = df.sample(n=30, random_state=42)
        for _, row in sample_df.iterrows():
            lbl_rel = str(row['label_path']).replace('\\', '/')
            lbl_path = DATA_ROOT / lbl_rel
            if not lbl_path.exists():
                lbl_path = Path(lbl_rel)
            assert lbl_path.exists(), f"Label file not found: {lbl_path}"

            classes_in_file = set()
            with open(lbl_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        classes_in_file.add(int(parts[0]))

            expected_smoke = 1 if 0 in classes_in_file else 0
            expected_fire = 1 if 1 in classes_in_file else 0

            assert row['has_smoke'] == expected_smoke, (
                f"Mismatch for {row['image_id']}: manifest smoke={row['has_smoke']}, file={expected_smoke}"
            )
            assert row['has_fire'] == expected_fire, (
                f"Mismatch for {row['image_id']}: manifest fire={row['has_fire']}, file={expected_fire}"
            )


def test_dataloader_determinism():
    """Verify that identical random seeds produce identical mini-batch sequences."""
    val_csv = SPLITS_DIR / "val.csv"

    # Run 1
    set_seed(42)
    loader1 = create_dataloader(
        manifest_path=val_csv,
        data_root=DATA_ROOT,
        is_train=True,
        batch_size=8,
        num_workers=0,
        seed=42
    )
    batch1 = next(iter(loader1))

    # Run 2 with reset seed
    set_seed(42)
    loader2 = create_dataloader(
        manifest_path=val_csv,
        data_root=DATA_ROOT,
        is_train=True,
        batch_size=8,
        num_workers=0,
        seed=42
    )
    batch2 = next(iter(loader2))

    imgs1, targets1, meta1 = batch1
    imgs2, targets2, meta2 = batch2

    # Check identical image IDs
    assert meta1['image_id'] == meta2['image_id'], "Image ID sequence non-deterministic"
    # Check bitwise target identity
    assert torch.equal(targets1, targets2), "Target tensor sequence non-deterministic"
    # Check bitwise transformed image identity
    assert torch.allclose(imgs1, imgs2, atol=1e-5), "Transformed image batch non-deterministic"


def test_zero_cluster_overlap_between_splits():
    """Verify that whole clusters are strictly disjoint across all split manifests."""
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    test_df = pd.read_csv(SPLITS_DIR / "test.csv")

    train_clusters = set(train_df['cluster_id'])
    val_clusters = set(val_df['cluster_id'])
    test_clusters = set(test_df['cluster_id'])

    train_val_overlap = train_clusters.intersection(val_clusters)
    train_test_overlap = train_clusters.intersection(test_clusters)
    val_test_overlap = val_clusters.intersection(test_clusters)

    assert len(train_val_overlap) == 0, f"Found {len(train_val_overlap)} shared clusters between train and val"
    assert len(train_test_overlap) == 0, f"Found {len(train_test_overlap)} shared clusters between train and test"
    assert len(val_test_overlap) == 0, f"Found {len(val_test_overlap)} shared clusters between val and test"

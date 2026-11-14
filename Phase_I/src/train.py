"""
PYROS Training and Validation Engine.

Executes deterministic multi-label training for D-Fire classification models.
Supports:
- Loss: BCEWithLogitsLoss with train-split pos_weight
- Optimizer: AdamW with differential learning rates (backbone_lr, head_lr)
- Schedule: Linear warmup + Cosine Annealing
- Checkpoint selection & Early Stopping strictly on validation loss (patience 4)
- Epoch curves export to Phase_I/results/curves/<run_id>.csv & PNG plots
- Strict threshold selection on validation split, evaluated once on test split
- Fixed 85% recall threshold evaluation on test split
- Experiment registry update in Phase_I/results/experiment_log.csv
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Phase_I.src.utils.seed import set_seed
from Phase_I.src.data.dataset import create_dataloader
from Phase_I.src.models import get_model
from Phase_I.src.eval.metrics import (
    compute_multilabel_metrics,
    tune_threshold_on_val,
    tune_threshold_for_target_recall,
    bootstrap_test_metrics
)


def get_parameter_groups(model: nn.Module, model_name: str, backbone_lr: float, head_lr: float):
    """
    Construct parameter groups for differential learning rate.
    Scratch_CNN uses a single learning rate (backbone_lr).
    Pretrained models (Reference and Adapted) use backbone_lr for feature extractor
    and head_lr for the classification head.
    """
    if model_name == "Scratch_CNN":
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": backbone_lr}]

    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "fc" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})

    return groups


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    """Train for a single epoch with fast GPU accumulation."""
    model.train()
    total_loss = 0.0
    tp_s, fp_s, fn_s = 0, 0, 0
    tp_f, fp_f, fn_f = 0, 0, 0

    for imgs, targets, _ in dataloader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)

        # Fast GPU metric accumulation without CPU/GPU sync bottleneck
        with torch.no_grad():
            preds = (torch.sigmoid(logits) >= 0.50).float()
            # Smoke (class 0)
            tp_s += int(((preds[:, 0] == 1.0) & (targets[:, 0] == 1.0)).sum())
            fp_s += int(((preds[:, 0] == 1.0) & (targets[:, 0] == 0.0)).sum())
            fn_s += int(((preds[:, 0] == 0.0) & (targets[:, 0] == 1.0)).sum())
            # Fire (class 1)
            tp_f += int(((preds[:, 1] == 1.0) & (targets[:, 1] == 1.0)).sum())
            fp_f += int(((preds[:, 1] == 1.0) & (targets[:, 1] == 0.0)).sum())
            fn_f += int(((preds[:, 1] == 0.0) & (targets[:, 1] == 1.0)).sum())

    epoch_loss = total_loss / len(dataloader.dataset)
    f1_s = (2.0 * tp_s) / (2.0 * tp_s + fp_s + fn_s + 1e-8)
    f1_f = (2.0 * tp_f) / (2.0 * tp_f + fp_f + fn_f + 1e-8)
    train_f1 = (f1_s + f1_f) / 2.0
    return epoch_loss, train_f1


def evaluate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.50
) -> Tuple[float, Dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate model on a dataloader without gradients."""
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for imgs, targets, _ in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(imgs)
            loss = criterion(logits, targets)

            total_loss += loss.item() * len(targets)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(probs)
            all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    y_probs = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_multilabel_metrics(y_true, y_probs, threshold=threshold)
    return avg_loss, metrics, y_probs, y_true


def plot_training_curves(history: pd.DataFrame, run_id: str, save_path: Path):
    """Plot multi-panel training and validation curves."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss curve
    axes[0].plot(history["epoch"], history["train_loss"], label="Train Loss", marker="o", color="#1f77b4")
    axes[0].plot(history["epoch"], history["val_loss"], label="Val Loss", marker="s", color="#ff7f0e")
    axes[0].set_title(f"Loss Curves ({run_id})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Macro F1 curve
    axes[1].plot(history["epoch"], history["train_macro_f1"], label="Train Macro F1", marker="o", color="#1f77b4")
    axes[1].plot(history["epoch"], history["val_macro_f1"], label="Val Macro F1", marker="s", color="#2ca02c")
    axes[1].set_title("Macro F1 Convergence")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # False Alarm Rate (FAR) on Negatives
    axes[2].plot(history["epoch"], history["val_far"], label="Val FAR", marker="^", color="#d62728")
    axes[2].set_title("False Alarm Rate on Negative Frames")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("False Alarm Rate")
    axes[2].legend()
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def append_to_experiment_log(log_entry: Dict[str, Any], exp_log_path: Path):
    """Append a row to results/experiment_log.csv conforming to the single canonical schema."""
    exp_log_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        'run_id', 'timestamp', 'seed', 'data_version', 'split_manifest_sha256',
        'model_name', 'hyperparameters_json', 'best_epoch', 'selection_criterion',
        'val_loss', 'val_recall_smoke', 'val_recall_fire', 'val_precision_smoke',
        'val_precision_fire', 'val_far', 'val_f1', 'threshold', 'test_macro_f1',
        'test_far', 'test_macro_recall', 'hardware', 'runtime_seconds', 'notes'
    ]

    row_df = pd.DataFrame([log_entry], columns=headers)
    if not exp_log_path.exists() or exp_log_path.stat().st_size == 0:
        row_df.to_csv(exp_log_path, index=False)
    else:
        row_df.to_csv(exp_log_path, mode='a', header=False, index=False)


def run_training(
    model_name: str,
    seed: int = 42,
    epochs: int = 15,
    batch_size: int = 64,
    backbone_lr: float = 1e-4,
    head_lr: Optional[float] = None,
    patience: int = 4,
    mode: str = "train",
    notes: Optional[str] = None
) -> Dict[str, Any]:
    """Execute training pipeline for a given model and hyperparameter setting."""
    config_path = PROJECT_ROOT / "Phase_I/configs/base.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(seed)
    weight_decay = cfg["training"]["weight_decay"]

    if head_lr is None:
        head_lr = backbone_lr * 10.0 if model_name != "Scratch_CNN" else backbone_lr

    # Hardware device setup
    if cfg["hardware"]["preferred_device"] == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        num_workers = cfg["hardware"]["num_workers"]
        pin_memory = cfg["hardware"]["pin_memory"]
        hardware_desc = f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"
    else:
        device = torch.device("cpu")
        num_workers = 0
        pin_memory = False
        hardware_desc = "CPU"

    run_id = f"{model_name}_seed{seed}"
    if mode == "search":
        run_id = f"search_{model_name}_blr{backbone_lr:.0e}_hlr{head_lr:.0e}_seed{seed}"

    print(f"\n=======================================================")
    print(f"Starting Training: {run_id} [Mode: {mode.upper()}]")
    print(f"Device: {hardware_desc} | Epochs: {epochs} | Batch: {batch_size}")
    print(f"Backbone LR: {backbone_lr} | Head LR: {head_lr} | Seed: {seed}")
    print(f"=======================================================")

    # DataLoaders
    train_split = cfg["data"]["train_split"]
    val_split = cfg["data"]["val_split"]
    test_split = cfg["data"]["test_split"]
    data_root = cfg["data"]["raw_dir"]

    train_loader = create_dataloader(
        manifest_path=train_split,
        data_root=data_root,
        is_train=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed
    )
    val_loader = create_dataloader(
        manifest_path=val_split,
        data_root=data_root,
        is_train=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed
    )
    test_loader = create_dataloader(
        manifest_path=test_split,
        data_root=data_root,
        is_train=False,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed
    )

    # Model instantiation
    model = get_model(model_name, num_classes=2, pretrained=True).to(device)

    # Loss function with positive weights from train split
    pos_weights = torch.tensor(cfg["training"]["pos_weight"], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    # Optimizer with differential learning rates
    param_groups = get_parameter_groups(model, model_name, backbone_lr, head_lr)
    optimizer = AdamW(param_groups, weight_decay=weight_decay)

    # Learning rate scheduler: 2-epoch linear warmup followed by Cosine Annealing
    warmup_epochs = min(2, max(1, epochs // 5))
    cosine_epochs = max(1, epochs - warmup_epochs)
    scheduler_warmup = LinearLR(optimizer, start_factor=0.2, end_factor=1.0, total_iters=warmup_epochs)
    scheduler_cosine = CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])

    # Tracking records
    history = []
    best_val_loss = float("inf")
    best_loss_epoch = -1
    best_val_f1 = -1.0
    best_f1_epoch = -1
    best_model_state = None
    patience_counter = 0

    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_m, val_probs, val_true = evaluate(model, val_loader, criterion, device, threshold=0.50)

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        val_f1 = val_m["macro"]["f1"]
        val_recall = val_m["macro"]["recall"]
        val_prec = val_m["macro"]["precision"]
        val_far = val_m["false_alarm_rate"]

        epoch_time = time.time() - t0
        print(f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Macro F1: {val_f1:.4f} - Recall: {val_recall:.4f} - FAR: {val_far:.4f}", flush=True)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "train_macro_f1": round(train_f1, 5),
            "val_macro_f1": round(val_f1, 5),
            "val_macro_recall": round(val_recall, 5),
            "val_macro_precision": round(val_prec, 5),
            "val_smoke_f1": round(val_m["smoke"]["f1"], 5),
            "val_fire_f1": round(val_m["fire"]["f1"], 5),
            "val_far": round(val_far, 5),
            "lr": round(current_lr, 7)
        })

        # Track best macro F1 epoch for transparency
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_f1_epoch = epoch

        # Early stopping and checkpoint selection strictly on VALIDATION LOSS (patience 4)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_loss_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (no validation loss improvement in {patience} epochs).")
                break

    total_runtime = time.time() - t_start

    # Save epoch curves if in train mode
    curves_dir = Path(cfg["paths"]["curves_dir"])
    curves_dir.mkdir(parents=True, exist_ok=True)
    df_history = pd.DataFrame(history)
    csv_curve_path = curves_dir / f"{run_id}.csv"
    png_curve_path = curves_dir / f"{run_id}.png"
    df_history.to_csv(csv_curve_path, index=False)
    plot_training_curves(df_history, run_id, png_curve_path)
    print(f"Saved curves to {csv_curve_path} and {png_curve_path}")

    # Restore best checkpoint based on validation loss
    if best_model_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})

    # Threshold optimization strictly on VALIDATION split
    print("\nTuning optimal decision threshold on VALIDATION set...")
    _, _, best_val_probs, best_val_true = evaluate(model, val_loader, criterion, device, threshold=0.50)
    optimal_th, best_tuned_val_f1, tuned_val_m = tune_threshold_on_val(
        best_val_true, best_val_probs, metric_target="macro_f1"
    )
    print(f"Optimal threshold chosen on validation: tau = {optimal_th:.4f} (Val F1: {best_tuned_val_f1:.4f})")

    # Threshold for 85% recall on validation split
    th_85, val_far_85, val_m_85 = tune_threshold_for_target_recall(
        best_val_true, best_val_probs, target_recall=0.85
    )
    print(f"Validation threshold for >=85% recall: tau = {th_85:.4f} (Val Recall: {val_m_85['macro']['recall']:.4f}, Val FAR: {val_far_85:.4f})")

    test_m = None
    test_m_85 = None
    boot_ci = None
    test_probs = None
    test_true = None

    if mode == "train":
        # Evaluate on TEST split using fixed validation-tuned threshold
        print(f"\nEvaluating best checkpoint on TEST set with fixed threshold tau={optimal_th:.4f}...")
        test_loss, test_m, test_probs, test_true = evaluate(
            model, test_loader, criterion, device, threshold=optimal_th
        )

        # Evaluate at fixed recall threshold on TEST set
        _, test_m_85, _, _ = evaluate(
            model, test_loader, criterion, device, threshold=th_85
        )

        # Compute 95% Bootstrap Confidence Intervals for seed 42
        if seed == 42:
            print("Computing 95% Bootstrap Confidence Intervals (1,000 resamples)...")
            boot_ci = bootstrap_test_metrics(test_true, test_probs, threshold=optimal_th, n_bootstraps=1000, seed=seed)
            print(f"Macro F1 [95% CI]: {test_m['macro']['f1']:.4f} [{boot_ci['macro_f1']['ci_lower']:.4f} - {boot_ci['macro_f1']['ci_upper']:.4f}]")
            print(f"FAR [95% CI]:      {test_m['false_alarm_rate']:.4f} [{boot_ci['false_alarm_rate']['ci_lower']:.4f} - {boot_ci['false_alarm_rate']['ci_upper']:.4f}]")

        print(f"\n--- Final Results for {model_name} (Seed {seed}) on TEST Set ---")
        print(f"Macro F1:        {test_m['macro']['f1']:.4f}")
        print(f"Macro Recall:    {test_m['macro']['recall']:.4f}")
        print(f"Macro Precision: {test_m['macro']['precision']:.4f}")
        print(f"Smoke F1:        {test_m['smoke']['f1']:.4f}")
        print(f"Fire F1:         {test_m['fire']['f1']:.4f}")
        print(f"False Alarm Rate:{test_m['false_alarm_rate']:.4f}")
        print(f"PR-AUC (Smoke):  {test_m['smoke']['pr_auc']:.4f}")
        print(f"PR-AUC (Fire):   {test_m['fire']['pr_auc']:.4f}")
        print(f"Test FAR at fixed Val >=85% Recall (tau={th_85:.4f}): {test_m_85['false_alarm_rate']:.4f} (Achieved Test Recall: {test_m_85['macro']['recall']:.4f})")

    # Append to experiment_log.csv
    exp_log_path = Path(cfg["paths"]["experiment_log"])
    manifest_sha256 = "fb1bbc968a09026373be3b04ec43b23b533cf38869001e7cf985deb2c904a7a7"

    hp_dict = {
        "backbone_lr": backbone_lr,
        "head_lr": head_lr,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "weight_decay": weight_decay,
        "best_loss_epoch": best_loss_epoch,
        "best_f1_epoch": best_f1_epoch
    }
    if test_m_85 is not None:
        hp_dict["tau_85"] = round(th_85, 4)
        hp_dict["test_far_at_85_recall"] = round(test_m_85["false_alarm_rate"], 5)
        hp_dict["test_recall_at_85_target"] = round(test_m_85["macro"]["recall"], 5)

    note_text = notes or (f"Test Macro F1={test_m['macro']['f1']:.4f}; Test FAR={test_m['false_alarm_rate']:.4f}" if test_m else "lr search")

    log_entry = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "data_version": "D-Fire-leak-free-v1",
        "split_manifest_sha256": manifest_sha256,
        "model_name": model_name,
        "hyperparameters_json": json.dumps(hp_dict),
        "best_epoch": best_loss_epoch,
        "selection_criterion": "val_loss",
        "val_loss": round(best_val_loss, 5),
        "val_recall_smoke": round(tuned_val_m["smoke"]["recall"], 5),
        "val_recall_fire": round(tuned_val_m["fire"]["recall"], 5),
        "val_precision_smoke": round(tuned_val_m["smoke"]["precision"], 5),
        "val_precision_fire": round(tuned_val_m["fire"]["precision"], 5),
        "val_far": round(tuned_val_m["false_alarm_rate"], 5),
        "val_f1": round(best_tuned_val_f1, 5),
        "threshold": round(optimal_th, 4),
        "test_macro_f1": round(test_m["macro"]["f1"], 5) if test_m else None,
        "test_far": round(test_m["false_alarm_rate"], 5) if test_m else None,
        "test_macro_recall": round(test_m["macro"]["recall"], 5) if test_m else None,
        "hardware": hardware_desc,
        "runtime_seconds": round(total_runtime, 1),
        "notes": note_text
    }

    append_to_experiment_log(log_entry, exp_log_path)

    return {
        "run_id": run_id,
        "best_val_loss": best_val_loss,
        "best_loss_epoch": best_loss_epoch,
        "best_val_f1": best_val_f1,
        "best_f1_epoch": best_f1_epoch,
        "optimal_threshold": optimal_th,
        "th_85": th_85,
        "val_metrics": tuned_val_m,
        "test_metrics": test_m,
        "test_metrics_85": test_m_85,
        "boot_ci": boot_ci,
        "test_probs": test_probs,
        "test_true": test_true,
        "runtime": total_runtime
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PYROS Model Training")
    parser.add_argument("--model", type=str, required=True,
                        choices=["Reference_ResNet18_Baseline", "PYROS_Adapted_ResNet18", "Scratch_CNN"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--backbone_lr", type=float, default=1e-4)
    parser.add_argument("--head_lr", type=float, default=None)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--mode", type=str, default="train", choices=["train", "search"])
    parser.add_argument("--notes", type=str, default=None)

    args = parser.parse_args()

    run_training(
        model_name=args.model,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        patience=args.patience,
        mode=args.mode,
        notes=args.notes
    )

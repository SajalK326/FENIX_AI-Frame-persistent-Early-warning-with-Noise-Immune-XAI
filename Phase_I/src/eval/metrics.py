"""
FENIX AI Multi-Label Evaluation Metrics and Temporal Persistence Simulator.

Includes:
- Multi-label image-level metrics (Recall, Precision, F1, PR-AUC per class and Macro).
- 4-state Confusion Matrix (neither, smoke_only, fire_only, both).
- False Alarm Rate (FAR) on true negative environmental frames.
- Validation-only decision threshold optimization.
- 95% Bootstrap Confidence Interval estimation (1,000 resamples).
- Video-level temporal persistence filter simulation (sliding window k-of-N).
"""

from typing import Dict, Any, Tuple, Union, Optional
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, average_precision_score, confusion_matrix


def get_4state_class(y: np.ndarray) -> np.ndarray:
    """
    Map binary indicators [smoke, fire] to 4 mutually exclusive states:
    0: neither [0, 0]
    1: smoke_only [1, 0]
    2: fire_only [0, 1]
    3: both [1, 1]
    """
    smoke = y[:, 0].astype(int)
    fire = y[:, 1].astype(int)
    state = np.zeros(len(y), dtype=int)
    state[(smoke == 0) & (fire == 0)] = 0  # neither
    state[(smoke == 1) & (fire == 0)] = 1  # smoke_only
    state[(smoke == 0) & (fire == 1)] = 2  # fire_only
    state[(smoke == 1) & (fire == 1)] = 3  # both
    return state


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: Union[float, Tuple[float, float]] = 0.5
) -> Dict[str, Any]:
    """
    Compute comprehensive multi-label metrics.

    Args:
        y_true: Ground truth binary array (N, 2) [smoke, fire].
        y_probs: Predicted sigmoid probabilities (N, 2).
        threshold: Decision threshold (scalar or tuple (tau_smoke, tau_fire)).

    Returns:
        dict: Metric dictionary with per-class and macro scores, confusion matrix, FAR.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=float)

    if isinstance(threshold, (int, float)):
        th_smoke, th_fire = float(threshold), float(threshold)
    else:
        th_smoke, th_fire = float(threshold[0]), float(threshold[1])

    y_pred = np.zeros_like(y_true)
    y_pred[:, 0] = (y_probs[:, 0] >= th_smoke).astype(int)
    y_pred[:, 1] = (y_probs[:, 1] >= th_fire).astype(int)

    # Smoke Metrics
    p_smoke, r_smoke, f1_smoke, _ = precision_recall_fscore_support(
        y_true[:, 0], y_pred[:, 0], average='binary', zero_division=0
    )
    pr_auc_smoke = float(average_precision_score(y_true[:, 0], y_probs[:, 0]))

    # Fire Metrics
    p_fire, r_fire, f1_fire, _ = precision_recall_fscore_support(
        y_true[:, 1], y_pred[:, 1], average='binary', zero_division=0
    )
    pr_auc_fire = float(average_precision_score(y_true[:, 1], y_probs[:, 1]))

    # Macro Averages
    macro_precision = float((p_smoke + p_fire) / 2.0)
    macro_recall = float((r_smoke + r_fire) / 2.0)
    macro_f1 = float((f1_smoke + f1_fire) / 2.0)
    macro_pr_auc = float((pr_auc_smoke + pr_auc_fire) / 2.0)

    # False Alarm Rate (FAR) on true negative environmental frames (neither smoke nor fire)
    true_negatives_mask = (y_true[:, 0] == 0) & (y_true[:, 1] == 0)
    total_true_negatives = int(np.sum(true_negatives_mask))
    if total_true_negatives > 0:
        # False alarm if model predicted smoke OR fire on a negative frame
        false_alarms = np.sum((y_pred[:, 0] == 1) | (y_pred[:, 1] == 1), where=true_negatives_mask)
        far = float(false_alarms / total_true_negatives)
    else:
        false_alarms = 0
        far = 0.0

    # 4-State Confusion Matrix
    true_states = get_4state_class(y_true)
    pred_states = get_4state_class(y_pred)
    cm_4state = confusion_matrix(true_states, pred_states, labels=[0, 1, 2, 3]).tolist()

    return {
        "threshold": [th_smoke, th_fire],
        "smoke": {
            "precision": float(p_smoke),
            "recall": float(r_smoke),
            "f1": float(f1_smoke),
            "pr_auc": pr_auc_smoke
        },
        "fire": {
            "precision": float(p_fire),
            "recall": float(r_fire),
            "f1": float(f1_fire),
            "pr_auc": pr_auc_fire
        },
        "macro": {
            "precision": macro_precision,
            "recall": macro_recall,
            "f1": macro_f1,
            "pr_auc": macro_pr_auc
        },
        "false_alarm_rate": far,
        "total_true_negatives": total_true_negatives,
        "false_alarms_count": int(false_alarms),
        "confusion_matrix_4state": cm_4state,
        "confusion_matrix_labels": ["neither", "smoke_only", "fire_only", "both"]
    }


def tune_threshold_on_val(
    y_true_val: np.ndarray,
    y_probs_val: np.ndarray,
    metric_target: str = "macro_f1",
    num_steps: int = 81
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Search strictly on VALIDATION set for optimal threshold tau in [0.1, 0.9].
    Never touches test set.

    Returns:
        tuple: (best_threshold, best_val_score, best_metrics_dict)
    """
    candidate_thresholds = np.linspace(0.10, 0.90, num_steps)
    best_th = 0.50
    best_score = -1.0
    best_metrics = None

    for th in candidate_thresholds:
        m = compute_multilabel_metrics(y_true_val, y_probs_val, threshold=float(th))
        if metric_target == "macro_f1":
            score = m["macro"]["f1"]
        elif metric_target == "macro_recall":
            score = m["macro"]["recall"]
        elif metric_target == "balanced":
            # Joint score penalizing FAR while maximizing F1
            score = m["macro"]["f1"] - 0.5 * m["false_alarm_rate"]
        else:
            score = m["macro"]["f1"]

        if score > best_score:
            best_score = score
            best_th = float(th)
            best_metrics = m

    return best_th, best_score, best_metrics


def tune_threshold_for_target_recall(
    y_true_val: np.ndarray,
    y_probs_val: np.ndarray,
    target_recall: float = 0.85,
    num_steps: int = 81
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Search strictly on VALIDATION set for threshold achieving macro recall >= target_recall
    with minimal False Alarm Rate (FAR).
    """
    candidate_thresholds = np.linspace(0.10, 0.90, num_steps)
    best_th = 0.50
    best_far = float("inf")
    best_metrics = None

    for th in candidate_thresholds:
        m = compute_multilabel_metrics(y_true_val, y_probs_val, threshold=float(th))
        rec = m["macro"]["recall"]
        far = m["false_alarm_rate"]
        if rec >= target_recall:
            if far < best_far:
                best_far = far
                best_th = float(th)
                best_metrics = m

    # Fallback if no threshold reached target_recall: pick threshold with highest recall
    if best_metrics is None:
        best_th, _, best_metrics = tune_threshold_on_val(
            y_true_val, y_probs_val, metric_target="macro_recall"
        )

    return best_th, best_metrics["false_alarm_rate"], best_metrics


def bootstrap_test_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
    n_bootstraps: int = 1000,
    ci: float = 0.95,
    seed: int = 42
) -> Dict[str, Dict[str, float]]:
    """
    Compute fast 95% bootstrap confidence intervals for test classification metrics.

    Returns:
        dict: Mean and 95% CI (lower, upper) for macro metrics and FAR.
    """
    rng = np.random.RandomState(seed)
    n_samples = len(y_true)

    # Pre-threshold binary predictions for fast vectorized evaluation
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (y_probs >= threshold).astype(int)

    metrics_samples = {
        "macro_f1": [],
        "macro_recall": [],
        "macro_precision": [],
        "smoke_f1": [],
        "fire_f1": [],
        "false_alarm_rate": []
    }

    for _ in range(n_bootstraps):
        boot_idx = rng.choice(n_samples, size=n_samples, replace=True)
        yt_boot = y_true[boot_idx]
        yp_boot = y_pred[boot_idx]

        # Fast confusion matrix elements for smoke (class 0)
        tp_s = np.sum((yt_boot[:, 0] == 1) & (yp_boot[:, 0] == 1))
        fp_s = np.sum((yt_boot[:, 0] == 0) & (yp_boot[:, 0] == 1))
        fn_s = np.sum((yt_boot[:, 0] == 1) & (yp_boot[:, 0] == 0))

        p_s = tp_s / (tp_s + fp_s + 1e-9)
        r_s = tp_s / (tp_s + fn_s + 1e-9)
        f1_s = 2 * p_s * r_s / (p_s + r_s + 1e-9)

        # Fast confusion matrix elements for fire (class 1)
        tp_f = np.sum((yt_boot[:, 1] == 1) & (yp_boot[:, 1] == 1))
        fp_f = np.sum((yt_boot[:, 1] == 0) & (yp_boot[:, 1] == 1))
        fn_f = np.sum((yt_boot[:, 1] == 1) & (yp_boot[:, 1] == 0))

        p_f = tp_f / (tp_f + fp_f + 1e-9)
        r_f = tp_f / (tp_f + fn_f + 1e-9)
        f1_f = 2 * p_f * r_f / (p_f + r_f + 1e-9)

        macro_f1 = (f1_s + f1_f) / 2.0
        macro_rec = (r_s + r_f) / 2.0
        macro_prec = (p_s + p_f) / 2.0

        # FAR on true negatives
        neg_mask = (yt_boot[:, 0] == 0) & (yt_boot[:, 1] == 0)
        tot_neg = np.sum(neg_mask)
        if tot_neg > 0:
            fa = np.sum((yp_boot[:, 0] == 1) | (yp_boot[:, 1] == 1), where=neg_mask)
            far = fa / tot_neg
        else:
            far = 0.0

        metrics_samples["macro_f1"].append(macro_f1)
        metrics_samples["macro_recall"].append(macro_rec)
        metrics_samples["macro_precision"].append(macro_prec)
        metrics_samples["smoke_f1"].append(f1_s)
        metrics_samples["fire_f1"].append(f1_f)
        metrics_samples["false_alarm_rate"].append(far)

    alpha = (1.0 - ci) / 2.0
    summary = {}
    for k, values in metrics_samples.items():
        arr = np.array(values)
        summary[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_lower": float(np.percentile(arr, alpha * 100)),
            "ci_upper": float(np.percentile(arr, (1.0 - alpha) * 100))
        }

    return summary



def simulate_temporal_persistence(
    frame_predictions: np.ndarray,
    window_size: int = 5,
    trigger_threshold: int = 3
) -> np.ndarray:
    """
    Video-level temporal persistence simulation.
    Requires at least `trigger_threshold` positive frame detections within
    a sliding window of `window_size` consecutive frames to trigger an alert.
    Effectively suppresses sporadic transient single-frame false alarms (e.g. cloud glints, camera shake).

    Args:
        frame_predictions: 1D array of binary frame detections (0 or 1).
        window_size: Length of sliding temporal window (N). Default: 5.
        trigger_threshold: Number of required positive frames (k). Default: 3.

    Returns:
        np.ndarray: 1D array of temporally filtered binary alerts.
    """
    preds = np.asarray(frame_predictions, dtype=int)
    n = len(preds)
    filtered = np.zeros(n, dtype=int)

    for i in range(n):
        # Lookback window [max(0, i - window_size + 1) : i + 1]
        start_idx = max(0, i - window_size + 1)
        window = preds[start_idx : i + 1]
        if np.sum(window) >= trigger_threshold:
            filtered[i] = 1
        else:
            filtered[i] = 0

    return filtered
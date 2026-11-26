# ============================================================
# metrics.py
# Evaluation metrics for binary classification.
# ============================================================

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    precision_recall_curve, roc_curve,
)
from typing import Dict, Tuple, Optional


def compute_metrics(
    labels:   np.ndarray,  # true binary labels (N,)
    logits:   np.ndarray,  # raw logits or probabilities (N,)
    threshold: float = 0.5,
    probs_are_logits: bool = True,
) -> Dict[str, float]:
    """
    Compute the full set of evaluation metrics.

    Returns dict with:
      roc_auc, pr_auc, accuracy, balanced_accuracy, precision, recall, f1,
      confusion_matrix (tp, fp, tn, fn), threshold
    """
    if probs_are_logits:
        probs = 1.0 / (1.0 + np.exp(-logits))   # sigmoid
    else:
        probs = logits

    preds = (probs >= threshold).astype(int)

    try:
        roc_auc = float(roc_auc_score(labels, probs))
    except Exception:
        roc_auc = 0.5
    try:
        pr_auc = float(average_precision_score(labels, probs))
    except Exception:
        pr_auc = 0.0
    acc     = accuracy_score(labels, preds)
    bal_acc = balanced_accuracy_score(labels, preds)
    prec    = precision_score(labels, preds, zero_division=0)
    rec     = recall_score(labels, preds, zero_division=0)
    f1      = f1_score(labels, preds, zero_division=0)
    cm      = confusion_matrix(labels, preds)

    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    return {
        "roc_auc":   roc_auc,
        "pr_auc":    pr_auc,
        "accuracy":  acc,
        "balanced_accuracy": float(bal_acc),
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
        "tp": int(tp), "fp": int(fp),
        "tn": int(tn), "fn": int(fn),
        "threshold": threshold,
    }


def find_optimal_threshold(
    labels: np.ndarray,
    probs:  np.ndarray,
    metric: str = "f1",
) -> Tuple[float, float]:
    """
    Find threshold maximizing the chosen metric on validation data.
    Returns (best_threshold, best_metric_value).
    """
    precisions, recalls, thresholds = precision_recall_curve(labels, probs)
    best_thresh = 0.5
    best_val    = 0.0

    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        if metric == "f1":
            val = f1_score(labels, preds, zero_division=0)
        elif metric == "recall_at_99_prec":
            p = precision_score(labels, preds, zero_division=0)
            val = recall_score(labels, preds, zero_division=0) if p >= 0.99 else 0.0
        else:
            val = f1_score(labels, preds, zero_division=0)

        if val > best_val:
            best_val    = val
            best_thresh = float(thresh)

    return best_thresh, best_val


def select_threshold_on_validation(
    val_labels: np.ndarray,
    val_probs: np.ndarray,
    test_labels: Optional[np.ndarray] = None,
    metric: str = "f1",
) -> Tuple[float, float]:
    """
    Select a classification threshold using validation labels only.

    ``test_labels`` is accepted so callers can pass it explicitly, but it is
    never used for threshold selection.
    """
    del test_labels  # never used; threshold selection is validation-only
    return find_optimal_threshold(val_labels, val_probs, metric=metric)


def extract_state_dict(checkpoint_obj):
    """
    Support both new checkpoint dictionaries and legacy raw state_dicts.
    Returns (state_dict, meta_or_none).
    """
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        return checkpoint_obj["model_state_dict"], checkpoint_obj
    return checkpoint_obj, None


def load_checkpoint_weights(path, map_location="cpu"):
    """Load a checkpoint file and return (state_dict, meta_or_none)."""
    try:
        obj = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location=map_location)
    return extract_state_dict(obj)


@torch.no_grad()
def evaluate_loader(model, loader, device: str, approach: int = 1):
    """
    Run model on a DataLoader and collect all logits + labels.
    Returns (logits_np, labels_np).
    """
    model.eval()
    all_logits = []
    all_labels = []

    for batch in loader:
        batch_device = {k: v.to(device) for k, v in batch.items()
                        if isinstance(v, torch.Tensor)}
        logits = model(batch_device)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(batch["label"].numpy())

    return np.concatenate(all_logits), np.concatenate(all_labels)

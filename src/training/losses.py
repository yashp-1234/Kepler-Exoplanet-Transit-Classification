# ============================================================
# losses.py
# Custom loss functions for imbalanced classification.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al., 2017) for binary classification.
    Down-weights easy negatives, focuses training on hard examples.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma (float): focusing parameter (default 2.0)
        alpha (float): weight for positive class (default 0.25)
        reduction (str): 'mean' | 'sum' | 'none'
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B,) raw logits (before sigmoid)
            targets: (B,) binary labels {0, 1}
        """
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none"
        )
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedBCEWithLogitsLoss(nn.Module):
    """
    Weighted BCE for comparison: weight pos_weight based on class ratio.
    pos_weight = n_negative / n_positive
    """
    def __init__(self, pos_weight: float = 8.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = torch.tensor(self.pos_weight, device=logits.device)
        return F.binary_cross_entropy_with_logits(
            logits, targets.float(), pos_weight=pw
        )


def get_loss_fn(name: str = "focal", **kwargs):
    """Factory for loss functions."""
    if name == "focal":
        return FocalLoss(
            gamma=kwargs.get("gamma", 2.0),
            alpha=kwargs.get("alpha", 0.25),
        )
    elif name == "weighted_bce":
        return WeightedBCEWithLogitsLoss(
            pos_weight=kwargs.get("pos_weight", 8.0)
        )
    elif name == "bce":
        return nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown loss: {name}")

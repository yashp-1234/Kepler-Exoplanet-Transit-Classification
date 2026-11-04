# ============================================================
# visualize.py
# Visualization utilities: light curves, phase-folded views,
# attention maps, training history, error analysis.
# ============================================================

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def plot_phase_folded_views(
    global_view:    np.ndarray,  # (2001,)
    local_view:     np.ndarray,  # (201,)
    secondary_view: np.ndarray = None,
    odd_view:       np.ndarray = None,
    even_view:      np.ndarray = None,
    label:          int = None,
    prob:           float = None,
    title:          str = "TCE Light Curve Views",
    save_path:      Path = None,
):
    """Plot all views of a single TCE as a multi-panel figure."""
    n_panels = 2 + (1 if secondary_view is not None else 0) + \
               (1 if odd_view is not None else 0)
    
    fig = plt.figure(figsize=(14, 3.5 * n_panels))
    gs  = gridspec.GridSpec(n_panels, 1, hspace=0.4)
    
    panel = 0
    phase_g = np.linspace(-0.5, 0.5, len(global_view))
    ax0 = fig.add_subplot(gs[panel])
    ax0.plot(phase_g, global_view, "b-", lw=0.8, alpha=0.8)
    ax0.axvline(0, color="r", ls="--", lw=1, alpha=0.7)
    ax0.set_xlabel("Phase")
    ax0.set_ylabel("Normalized Flux")
    ax0.set_title("Global View (Full Orbit)", fontweight="bold")
    ax0.grid(alpha=0.3)
    panel += 1

    phase_l = np.linspace(-1, 1, len(local_view))
    ax1 = fig.add_subplot(gs[panel])
    ax1.plot(phase_l, local_view, "b-", lw=1.2, alpha=0.9)
    ax1.fill_between(phase_l, local_view,
                     alpha=0.2, color="blue")
    ax1.axvline(0, color="r", ls="--", lw=1, alpha=0.7)
    ax1.set_xlabel("Phase (normalized to transit duration)")
    ax1.set_ylabel("Normalized Flux")
    ax1.set_title("Local View (Transit Close-up)", fontweight="bold")
    ax1.grid(alpha=0.3)
    panel += 1

    if secondary_view is not None:
        phase_s = np.linspace(-1, 1, len(secondary_view))
        ax2 = fig.add_subplot(gs[panel])
        ax2.plot(phase_s, secondary_view, "g-", lw=1.2, alpha=0.9)
        ax2.axvline(0, color="r", ls="--", lw=1, alpha=0.7)
        ax2.set_xlabel("Phase (centered at phase=0.5)")
        ax2.set_ylabel("Normalized Flux")
        ax2.set_title("Secondary Eclipse View", fontweight="bold")
        ax2.grid(alpha=0.3)
        panel += 1

    if odd_view is not None and even_view is not None:
        phase_oe = np.linspace(-1, 1, len(odd_view))
        ax3 = fig.add_subplot(gs[panel])
        ax3.plot(phase_oe, odd_view,  "b-", lw=1.2, alpha=0.8, label="Odd transits")
        ax3.plot(phase_oe, even_view, "r-", lw=1.2, alpha=0.8, label="Even transits")
        ax3.axvline(0, color="k", ls="--", lw=1, alpha=0.5)
        ax3.set_xlabel("Phase")
        ax3.set_ylabel("Normalized Flux")
        ax3.set_title("Odd vs Even Transits", fontweight="bold")
        ax3.legend()
        ax3.grid(alpha=0.3)

    label_str = "Planet Candidate" if label == 1 else "False Positive"
    prob_str  = f"  |  Predicted prob: {prob:.3f}" if prob is not None else ""
    fig.suptitle(f"{title}  |  True label: {label_str}{prob_str}",
                 fontsize=12, fontweight="bold", y=1.01)

    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_training_history(history_csv: Path, out_path: Path):
    """Plot training/validation loss and validation metrics over epochs."""
    import pandas as pd
    df = pd.read_csv(history_csv)
    
    has_auc = "roc_auc" in df.columns
    n_panels = 3 if has_auc else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    
    # Loss plot
    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", color="#4C9BE8")
    axes[0].plot(df["epoch"], df["val_loss"],   label="Val Loss",   color="#E87C4C")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training / Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    if has_auc:
        sub = df.dropna(subset=["roc_auc"])
        axes[1].plot(sub["epoch"], sub["roc_auc"], label="ROC-AUC", color="#4C9BE8")
        axes[1].plot(sub["epoch"], sub["pr_auc"],  label="PR-AUC",  color="#E87C4C")
        axes[1].set_xlabel("Epoch")
        axes[1].set_title("Validation AUC Metrics")
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        axes[2].plot(sub["epoch"], sub["f1"],        label="F1",        color="#4CE87C")
        axes[2].plot(sub["epoch"], sub["precision"], label="Precision", color="#4C9BE8")
        axes[2].plot(sub["epoch"], sub["recall"],    label="Recall",    color="#E87C4C")
        axes[2].set_xlabel("Epoch")
        axes[2].set_title("Validation Classification Metrics")
        axes[2].legend()
        axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_attention_weights(
    attn_weights: list,   # List of (n_heads, T, T) tensors
    global_len: int,
    local_len:  int,
    out_path: Path,
):
    """Visualize attention weights from the Transformer (Approach 2)."""
    # Average over heads, use last layer
    last_layer = attn_weights[-1][0]         # (n_heads, T, T)
    avg_attn   = last_layer.mean(dim=0)      # (T, T)
    avg_attn   = avg_attn.numpy()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(avg_attn, aspect="auto", cmap="YlOrRd", origin="upper")
    plt.colorbar(im, ax=ax)
    ax.set_title("Transformer Attention Weights (Last Layer, Head Average)",
                 fontweight="bold")
    ax.set_xlabel("Key Token")
    ax.set_ylabel("Query Token")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

# ============================================================
# evaluate.py
# Full evaluation: load saved checkpoints, compute all metrics,
# generate comparison table and plots for all 3 approaches.
# ============================================================

import sys
import json
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import roc_curve, precision_recall_curve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataset import get_dataloaders
from training.metrics import compute_metrics, find_optimal_threshold, evaluate_loader
import torch

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Published baselines for comparison
BASELINES = {
    "AstroNet (Shallue & Vanderburg 2018)": {
        "roc_auc": 0.988, "accuracy": 0.960
    },
    "ExoMiner (Valizadegan et al. 2022)": {
        "roc_auc": 0.990, "accuracy": 0.970
    },
}


def load_model(approach: int, device: str, config: dict = None):
    if approach == 1:
        from models.approach1_cnn import build_approach1
        model = build_approach1(config or {})
    elif approach == 2:
        from models.approach2_hybrid import build_approach2
        model = build_approach2(config or {})
    elif approach == 3:
        from models.approach3_multiview import build_approach3
        model = build_approach3(config or {})
    else:
        raise ValueError(f"Invalid approach: {approach}")

    ckpt = PROJECT_ROOT / "results" / "checkpoints" / f"approach{approach}_best.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        log.info(f"Loaded checkpoint: {ckpt}")
    else:
        log.warning(f"No checkpoint found for approach {approach} at {ckpt}")
    return model.to(device)


def plot_roc_curves(roc_data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#4C9BE8", "#E87C4C", "#4CE87C", "#E84C9B"]
    styles = ["-", "--", "-.", ":"]

    for i, (name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})",
                color=colors[i % len(colors)], lw=2,
                linestyle=styles[i % len(styles)])

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curves — All Approaches", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=150)
    plt.close()
    log.info(f"ROC curve saved to {out_dir / 'roc_curves.png'}")


def plot_pr_curves(pr_data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#4C9BE8", "#E87C4C", "#4CE87C", "#E84C9B"]

    for i, (name, (prec, rec, auc)) in enumerate(pr_data.items()):
        ax.plot(rec, prec, label=f"{name} (AP={auc:.4f})",
                color=colors[i % len(colors)], lw=2)

    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curves — All Approaches", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "pr_curves.png", dpi=150)
    plt.close()


def plot_comparison_table(all_metrics: dict, out_dir: Path):
    """
    Bar chart comparing key metrics across all approaches + baselines.
    """
    approaches = list(all_metrics.keys())
    metrics_to_plot = ["roc_auc", "pr_auc", "f1", "recall", "precision"]
    colors = ["#4C9BE8", "#E87C4C", "#4CE87C"]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(18, 5))
    for i, metric in enumerate(metrics_to_plot):
        vals = [all_metrics[a].get(metric, 0) for a in approaches]
        bars = axes[i].bar(approaches, vals,
                           color=colors[:len(approaches)], alpha=0.85, edgecolor="white")
        axes[i].set_title(metric.replace("_", " ").upper(), fontweight="bold")
        axes[i].set_ylim(max(0, min(vals) - 0.05), 1.02)
        axes[i].set_xticklabels(approaches, rotation=20, ha="right", fontsize=9)
        for bar, val in zip(bars, vals):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                         f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Model Comparison — Test Set Metrics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_bar_chart.png", dpi=150)
    plt.close()


def plot_confusion_matrix(metrics: dict, approach_name: str, out_dir: Path):
    tp, fp, tn, fn = metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred FP", "Pred PC"],
                yticklabels=["True FP", "True PC"],
                ax=ax, linewidths=0.5)
    ax.set_title(f"Confusion Matrix — {approach_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"{approach_name.replace(' ', '_')}_confusion.png", dpi=150)
    plt.close()


def run_evaluation(approaches=(1, 2, 3)):
    device = "cpu"
    if torch.cuda.is_available():
        try:
            t = torch.zeros(1, 1, 10, device="cuda")
            conv = torch.nn.Conv1d(1, 1, 3).to("cuda")
            _ = conv(t)
            device = "cuda"
        except Exception:
            device = "cpu"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    plots_dir     = PROJECT_ROOT / "results" / "plots"
    metrics_dir   = PROJECT_ROOT / "results" / "metrics"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    roc_data    = {}
    pr_data     = {}

    approach_names = {
        1: "AstroNet++",
        2: "CNN-Transformer",
        3: "Multi-Diagnostic",
    }

    for approach in approaches:
        name = approach_names[approach]
        log.info(f"\n{'='*50}")
        log.info(f"Evaluating Approach {approach}: {name}")

        model = load_model(approach, device)
        _, val_loader, test_loader = get_dataloaders(
            processed_dir=processed_dir, approach=approach, batch_size=128
        )

        # Find optimal threshold on val set
        val_logits, val_labels = evaluate_loader(model, val_loader, device, approach)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        best_thresh, _ = find_optimal_threshold(val_labels, val_probs)

        # Test evaluation
        test_logits, test_labels = evaluate_loader(model, test_loader, device, approach)
        test_probs = 1.0 / (1.0 + np.exp(-test_logits))
        metrics = compute_metrics(test_labels, test_logits, threshold=best_thresh)

        log.info(f"  ROC-AUC:  {metrics['roc_auc']:.4f}")
        log.info(f"  PR-AUC:   {metrics['pr_auc']:.4f}")
        log.info(f"  F1:       {metrics['f1']:.4f}")
        log.info(f"  Precision:{metrics['precision']:.4f}")
        log.info(f"  Recall:   {metrics['recall']:.4f}")

        all_metrics[name] = metrics

        # Save individual metrics
        with open(metrics_dir / f"approach{approach}_test_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        # ROC data
        fpr, tpr, _ = roc_curve(test_labels, test_probs)
        roc_data[name] = (fpr, tpr, metrics["roc_auc"])

        # PR data
        prec, rec, _ = precision_recall_curve(test_labels, test_probs)
        pr_data[name] = (prec, rec, metrics["pr_auc"])

        plot_confusion_matrix(metrics, name, plots_dir)

    # ── Comparison plots ─────────────────────────────────────
    plot_roc_curves(roc_data, plots_dir)
    plot_pr_curves(pr_data, plots_dir)
    plot_comparison_table(all_metrics, plots_dir)

    # ── Print comparison table ───────────────────────────────
    print("\n" + "="*80)
    print("FINAL COMPARISON TABLE")
    print("="*80)
    header = f"{'Model':<30} {'ROC-AUC':>9} {'PR-AUC':>8} {'Accuracy':>10} {'F1':>8} {'Precision':>10} {'Recall':>8}"
    print(header)
    print("-" * 80)

    for name, metrics in all_metrics.items():
        print(f"{name:<30} {metrics['roc_auc']:9.4f} {metrics['pr_auc']:8.4f} "
              f"{metrics['accuracy']:10.4f} {metrics['f1']:8.4f} "
              f"{metrics['precision']:10.4f} {metrics['recall']:8.4f}")

    print("-" * 80)
    for bname, bmet in BASELINES.items():
        roc = bmet.get("roc_auc", "--")
        acc = bmet.get("accuracy", "--")
        roc_str = f"{roc:9.4f}" if isinstance(roc, float) else f"{'--':>9}"
        acc_str = f"{acc:10.4f}" if isinstance(acc, float) else f"{'--':>10}"
        print(f"{'[Baseline] ' + bname:<30} {roc_str} {'--':>8} {acc_str} {'--':>8} {'--':>10} {'--':>8}")
    print("="*80)

    return all_metrics


if __name__ == "__main__":
    run_evaluation()

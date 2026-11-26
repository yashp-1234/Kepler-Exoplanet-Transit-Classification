# ============================================================
# evaluate_midterm.py
# Unified midterm-pilot comparison from saved metrics/predictions.
# Does not mix published AstroNet / ExoMiner numbers into the table.
# ============================================================

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataset import get_or_create_split, load_processed_data, partition_stats, verify_no_kepid_overlap


MODELS = [
    ("Majority", "majority", "majority_test_metrics.json", "majority_test.npz"),
    ("Logistic Regression", "logistic", "logistic_test_metrics.json", "logistic_test.npz"),
    ("Random Forest", "random_forest", "random_forest_test_metrics.json", "random_forest_test.npz"),
    ("Dual-View CNN", "approach0", "approach0_test_metrics.json", "approach0_test.npz"),
    ("AstroNet++", "approach1", "approach1_test_metrics.json", "approach1_test.npz"),
]

CSV_COLUMNS = [
    "Model",
    "PR-AUC",
    "ROC-AUC",
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Recall",
    "F1",
    "TP",
    "FP",
    "TN",
    "FN",
    "Threshold",
]


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _row_from_metrics(name: str, metrics: dict) -> dict:
    return {
        "Model": name,
        "PR-AUC": metrics["pr_auc"],
        "ROC-AUC": metrics["roc_auc"],
        "Accuracy": metrics["accuracy"],
        "Balanced Accuracy": metrics["balanced_accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1": metrics["f1"],
        "TP": metrics["tp"],
        "FP": metrics["fp"],
        "TN": metrics["tn"],
        "FN": metrics["fn"],
        "Threshold": metrics["threshold"],
    }


def plot_roc(pred_items, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, pred in pred_items:
        labels = np.asarray(pred["labels"])
        probs = np.asarray(pred["probabilities"])
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, lw=2, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Midterm Pilot")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_pr(pred_items, out_path: Path):
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, pred in pred_items:
        labels = np.asarray(pred["labels"])
        probs = np.asarray(pred["probabilities"])
        prec, rec, _ = precision_recall_curve(labels, probs)
        ax.plot(rec, prec, lw=2, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Midterm Pilot")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion(metrics: dict, name: str, out_path: Path):
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Pred FP", "Pred PC"],
        yticklabels=["True FP", "True PC"],
        ax=ax, linewidths=0.5,
    )
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def print_table(df: pd.DataFrame):
    print("\n" + "=" * 120)
    print("MIDTERM PILOT COMPARISON (seed=42, 140-event Cumulative KOI sample)")
    print("These scores are preliminary and not comparable to published AstroNet/ExoMiner results.")
    print("=" * 120)
    header = (
        f"{'Model':<22} {'PR-AUC':>8} {'ROC-AUC':>8} {'Acc':>8} {'BalAcc':>8} "
        f"{'Prec':>8} {'Rec':>8} {'F1':>8} {'TP':>4} {'FP':>4} {'TN':>4} {'FN':>4} {'Thr':>8}"
    )
    print(header)
    print("-" * 120)
    for _, row in df.iterrows():
        print(
            f"{row['Model']:<22} {row['PR-AUC']:8.4f} {row['ROC-AUC']:8.4f} "
            f"{row['Accuracy']:8.4f} {row['Balanced Accuracy']:8.4f} "
            f"{row['Precision']:8.4f} {row['Recall']:8.4f} {row['F1']:8.4f} "
            f"{int(row['TP']):4d} {int(row['FP']):4d} {int(row['TN']):4d} {int(row['FN']):4d} "
            f"{row['Threshold']:8.3f}"
        )
    print("=" * 120)


def run_evaluation(results_dir: Path, processed_dir: Path):
    results_dir = Path(results_dir)
    processed_dir = Path(processed_dir)
    metrics_dir = results_dir / "metrics"
    pred_dir = results_dir / "predictions"
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    pred_items = []
    for display_name, slug, metrics_name, pred_name in MODELS:
        metrics_path = metrics_dir / metrics_name
        pred_path = pred_dir / pred_name
        if not metrics_path.exists() or not pred_path.exists():
            raise FileNotFoundError(f"Missing outputs for {display_name}: {metrics_path} or {pred_path}")
        metrics = _load_json(metrics_path)
        pred = np.load(pred_path, allow_pickle=True)
        rows.append(_row_from_metrics(display_name, metrics))
        pred_items.append((display_name, pred))
        safe = display_name.replace(" ", "_").replace("+", "plus")
        plot_confusion(metrics, display_name, plots_dir / f"confusion_{safe}.png")

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    csv_path = metrics_dir / "comparison.csv"
    df.to_csv(csv_path, index=False)
    print_table(df)

    plot_roc(pred_items, plots_dir / "roc_curves.png")
    plot_pr(pred_items, plots_dir / "pr_curves.png")

    data = load_processed_data(processed_dir)
    split = get_or_create_split(processed_dir, data["kepids"], data["labels"], seed=42)
    verify_no_kepid_overlap(data["kepids"], split["train_idx"], split["val_idx"], split["test_idx"])
    summary = {
        "catalog": "NASA Exoplanet Archive Cumulative KOI",
        "n_events": int(len(data["labels"])),
        "n_stars": int(len(np.unique(data["kepids"]))),
        "label_definition": {"1": "planet candidate", "0": "false positive"},
        "partitions": {
            "train": partition_stats("train", split["train_idx"], data["kepids"], data["labels"]),
            "val": partition_stats("val", split["val_idx"], data["kepids"], data["labels"]),
            "test": partition_stats("test", split["test_idx"], data["kepids"], data["labels"]),
        },
        "note": (
            "Pilot results are preliminary and are not directly comparable to "
            "published AstroNet or ExoMiner scores, which used different catalogs and splits."
        ),
    }
    with open(metrics_dir / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {csv_path}")
    print(f"Wrote {metrics_dir / 'dataset_summary.json'}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified midterm pilot evaluation")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "midterm_pilot" / "seed42"),
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed"),
    )
    args = parser.parse_args()
    run_evaluation(Path(args.results_dir), Path(args.processed_dir))

# ============================================================
# train_baselines.py
# Majority, logistic regression, and random forest baselines
# on the saved seed-42 group split and scalar features.
# ============================================================

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data.dataset import get_or_create_split, load_processed_data
from training.metrics import compute_metrics, select_threshold_on_validation


def _probs_from_estimator(estimator, X):
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba.ravel()
    if hasattr(estimator, "decision_function"):
        scores = estimator.decision_function(X)
        # Convert scores to a 0-1 range for threshold search; metrics can use logits=False.
        return 1.0 / (1.0 + np.exp(-scores))
    return estimator.predict(X).astype(float)


def _save_outputs(
    output_dir: Path, name: str, labels, probs, threshold, test_idx, test_kepids,
    extra=None, force: bool = False,
):
    metrics = compute_metrics(labels, probs, threshold=threshold, probs_are_logits=False)
    if extra:
        metrics.update(extra)
    metrics_dir = output_dir / "metrics"
    pred_dir = output_dir / "predictions"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = metrics_dir / f"{name}_test_metrics.json"
    prediction_path = pred_dir / f"{name}_test.npz"
    if (metrics_path.exists() or prediction_path.exists()) and not force:
        raise FileExistsError(
            f"Baseline artifacts for {name!r} already exist in {output_dir}; pass --force"
        )

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    preds = (np.asarray(probs) >= threshold).astype(int)
    np.savez(
        prediction_path,
        labels=np.asarray(labels),
        logits=np.asarray(probs),
        probabilities=np.asarray(probs),
        predictions=preds,
        threshold=np.asarray(threshold),
        test_indices=np.asarray(test_idx),
        test_kepids=np.asarray(test_kepids),
    )
    print(f"[Baselines] Saved {name} metrics and predictions.")
    return metrics


def train_baselines(
    processed_dir: Path, output_dir: Path, seed: int = 42, split_seed: int = 42,
    force: bool = False,
):
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir)
    data = load_processed_data(processed_dir)
    X = data["scalar_features"]
    y = data["labels"].astype(int)
    kepids = data["kepids"]

    split = get_or_create_split(processed_dir, kepids, y, seed=split_seed)
    train_idx = split["train_idx"]
    val_idx = split["val_idx"]
    test_idx = split["test_idx"]
    test_kepids = split["test_kepids"]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # A. Majority-class classifier (no threshold tuning)
    majority_label = int(np.bincount(y_train).argmax())
    majority_probs = np.full(len(y_test), float(majority_label))
    _save_outputs(
        output_dir,
        "majority",
        y_test,
        majority_probs,
        threshold=0.5,
        test_idx=test_idx,
        test_kepids=test_kepids,
        extra={"majority_label": majority_label, "threshold_tuned": False},
        force=force,
    )

    # B. Logistic regression
    logreg = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            random_state=seed,
            max_iter=5000,
        )),
    ])
    logreg.fit(X_train, y_train)
    val_probs_lr = _probs_from_estimator(logreg, X_val)
    thresh_lr, _ = select_threshold_on_validation(y_val, val_probs_lr, test_labels=y_test, metric="f1")
    test_probs_lr = _probs_from_estimator(logreg, X_test)
    _save_outputs(
        output_dir,
        "logistic",
        y_test,
        test_probs_lr,
        threshold=thresh_lr,
        test_idx=test_idx,
        test_kepids=test_kepids,
        force=force,
    )

    # C. Random forest
    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=500,
            class_weight="balanced",
            random_state=seed,
            min_samples_leaf=2,
            n_jobs=-1,
        )),
    ])
    rf.fit(X_train, y_train)
    val_probs_rf = _probs_from_estimator(rf, X_val)
    thresh_rf, _ = select_threshold_on_validation(y_val, val_probs_rf, test_labels=y_test, metric="f1")
    test_probs_rf = _probs_from_estimator(rf, X_test)
    _save_outputs(
        output_dir,
        "random_forest",
        y_test,
        test_probs_rf,
        threshold=thresh_rf,
        test_idx=test_idx,
        test_kepids=test_kepids,
        force=force,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train classical baselines on one saved grouped split")
    parser.add_argument("--processed-dir", type=str, default=str(PROJECT_ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "results" / "midterm_pilot" / "seed42"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--confirm-train", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    final_run = "final_dr25" in Path(args.processed_dir).parts or "final_dr25" in Path(args.output_dir).parts
    if final_run and not args.confirm_train:
        raise SystemExit("Final DR25 baseline training requires --confirm-train")
    if final_run:
        expected = (PROJECT_ROOT / "results" / "final_dr25" / f"seed{args.seed}").resolve()
        actual = Path(args.output_dir).resolve()
        if actual != expected:
            raise ValueError(f"Final baseline output must be exactly {expected}, got {actual}")
    train_baselines(
        Path(args.processed_dir), Path(args.output_dir),
        seed=args.seed, split_seed=args.split_seed, force=args.force,
    )

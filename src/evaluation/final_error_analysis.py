"""Star-bootstrap uncertainty and Robovetter-linked final error analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRICS = ("pr_auc", "roc_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1")
FLAGS = ("not_transit_like", "stellar_eclipse", "centroid_offset", "ephemeris_match")
VIEWS = ("global", "local", "secondary", "odd", "even")


def _metrics(labels, probs, threshold):
    pred = probs >= threshold
    result = {
        "pr_auc": average_precision_score(labels, probs),
        "accuracy": accuracy_score(labels, pred),
        "balanced_accuracy": balanced_accuracy_score(labels, pred),
        "precision": precision_score(labels, pred, zero_division=0),
        "recall": recall_score(labels, pred, zero_division=0),
        "f1": f1_score(labels, pred, zero_division=0),
    }
    result["roc_auc"] = roc_auc_score(labels, probs) if len(np.unique(labels)) == 2 else np.nan
    return result


def _bootstrap_stars(frame: pd.DataFrame, repetitions: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stars = frame.kepid.unique()
    by_star = {star: np.flatnonzero(frame.kepid.to_numpy() == star) for star in stars}
    rows = []
    for repetition in range(repetitions):
        sampled = rng.choice(stars, size=len(stars), replace=True)
        indices = np.concatenate([by_star[star] for star in sampled])
        subset = frame.iloc[indices]
        metrics = _metrics(subset.label.to_numpy(), subset.probability.to_numpy(), float(frame.threshold.iloc[0]))
        rows.append({"repetition": repetition, **metrics})
    return pd.DataFrame(rows)


CENTROID_COMPARISON_RUNS = {
    "locked_global_local": "tuned_global_local_a0875_g20_lr0001",
    "global_local_centroid": "controlled_global_local_centroid",
    "all_views_scalar_concat": "controlled_all_views_scalar",
    "all_views_scalar_cross_attn": "controlled_all_views_scalar_cross_attn",
    "all_views_scalar_centroid_cross_attn": "controlled_all_views_scalar_centroid_cross_attn",
}


def compare_centroid_offset_errors(
    manifest: pd.DataFrame, results_dir: Path, output_dir: Path,
) -> pd.DataFrame:
    """Count false positives carrying each Robovetter flag, per model and seed.

    The headline question for the pixel-centroid branch is whether it removes
    the centroid-offset false positives that dominate the flux-only model's
    errors.  Runs whose prediction files are absent are skipped.
    """
    rows = []
    for model, run_name in CENTROID_COMPARISON_RUNS.items():
        for model_seed in (42, 43, 44):
            path = results_dir / f"seed{model_seed}" / "predictions" / f"{run_name}_test.npz"
            if not path.is_file():
                continue
            prediction = np.load(path)
            frame = manifest.iloc[prediction["test_indices"].astype(int)]
            if not np.array_equal(frame.label.to_numpy(), prediction["labels"]):
                raise ValueError(f"Prediction labels do not align for {run_name} seed {model_seed}")
            false_positive = (frame.label.to_numpy() == 0) & (prediction["predictions"] == 1)
            negatives = frame.label.to_numpy() == 0
            row = {
                "model": model, "run_name": run_name, "seed": model_seed,
                "false_positives": int(false_positive.sum()),
            }
            for flag in FLAGS:
                flagged = frame[flag].fillna(0).astype(bool).to_numpy()
                row[f"{flag}_false_positives"] = int((false_positive & flagged).sum())
                row[f"{flag}_negatives_in_test"] = int((negatives & flagged).sum())
            rows.append(row)
    result = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "false_positives_by_flag_and_model.csv", index=False)
    return result


def analyze(manifest_path: Path, processed_dir: Path, results_dir: Path, output_dir: Path, repetitions: int, seed: int):
    manifest = pd.read_csv(manifest_path)
    arrays = {view: np.load(processed_dir / f"{view}_views.npy") for view in VIEWS}
    output_dir.mkdir(parents=True, exist_ok=True)
    all_events, bootstrap_rows = [], []
    run_name = "tuned_global_local_a0875_g20_lr0001"
    for model_seed in (42, 43, 44):
        path = results_dir / f"seed{model_seed}" / "predictions" / f"{run_name}_test.npz"
        prediction = np.load(path)
        indices = prediction["test_indices"].astype(int)
        frame = manifest.iloc[indices].copy().reset_index(drop=False).rename(columns={"index": "manifest_index"})
        frame["seed"] = model_seed
        frame["probability"] = prediction["probabilities"]
        frame["prediction"] = prediction["predictions"]
        frame["threshold"] = float(prediction["threshold"])
        if not np.array_equal(frame.label.to_numpy(), prediction["labels"]):
            raise ValueError(f"Prediction labels do not align for seed {model_seed}")
        frame["error_type"] = np.select(
            [
                (frame.label == 0) & (frame.prediction == 1),
                (frame.label == 1) & (frame.prediction == 0),
            ],
            ["false_positive", "false_negative"],
            default="correct",
        )
        for view in VIEWS:
            frame[f"{view}_minimum"] = arrays[view][indices].min(axis=1)
        frame["odd_even_mean_abs_difference"] = np.mean(
            np.abs(arrays["odd"][indices] - arrays["even"][indices]), axis=1
        )
        all_events.append(frame)
        draws = _bootstrap_stars(frame, repetitions, seed + model_seed)
        for metric in METRICS:
            values = draws[metric].dropna().to_numpy()
            bootstrap_rows.append({
                "seed": model_seed,
                "metric": metric,
                "estimate": _metrics(frame.label, frame.probability, frame.threshold.iloc[0])[metric],
                "ci_lower": float(np.quantile(values, 0.025)),
                "ci_upper": float(np.quantile(values, 0.975)),
                "bootstrap_unit": "star",
                "repetitions": repetitions,
            })
    events = pd.concat(all_events, ignore_index=True)
    events.to_csv(output_dir / "final_test_events_with_errors.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(output_dir / "star_bootstrap_confidence_intervals.csv", index=False)

    error_rows = []
    for (model_seed, error_type), group in events[events.error_type != "correct"].groupby(["seed", "error_type"]):
        for flag in FLAGS:
            error_rows.append({
                "seed": model_seed, "error_type": error_type, "flag": flag,
                "flagged_errors": int(group[flag].fillna(0).astype(bool).sum()),
                "total_errors": int(len(group)),
                "fraction": float(group[flag].fillna(0).astype(bool).mean()),
            })
    pd.DataFrame(error_rows).to_csv(output_dir / "errors_by_robovetter_flag.csv", index=False)

    fp = events[events.error_type == "false_positive"].sort_values(["seed", "probability"], ascending=[True, False])
    fn = events[events.error_type == "false_negative"].sort_values(["seed", "probability"], ascending=[True, True])
    pd.concat([fp.groupby("seed").head(10), fn.groupby("seed").head(10)]).to_csv(
        output_dir / "high_confidence_errors.csv", index=False
    )

    variant_files = {
        "global_local": "controlled_global_local_test.npz",
        "plus_secondary": "controlled_global_local_secondary_test.npz",
        "plus_odd_even": "controlled_global_local_odd_even_test.npz",
        "all_diagnostic_views": "controlled_all_views_test.npz",
    }
    effect_rows = []
    for model_seed in (42, 43, 44):
        seed_dir = results_dir / f"seed{model_seed}" / "predictions"
        reference = np.load(seed_dir / variant_files["global_local"])
        ref_correct = reference["predictions"] == reference["labels"]
        indices = reference["test_indices"].astype(int)
        for variant, filename in variant_files.items():
            current = np.load(seed_dir / filename)
            current_correct = current["predictions"] == current["labels"]
            for position, manifest_index in enumerate(indices):
                if current_correct[position] == ref_correct[position]:
                    continue
                row = manifest.iloc[manifest_index]
                effect_rows.append({
                    "seed": model_seed, "variant": variant, "tce_id": row.tce_id,
                    "label": int(row.label),
                    "effect": "corrected" if current_correct[position] else "introduced_error",
                    **{flag: int(row[flag]) for flag in FLAGS},
                })
    pd.DataFrame(effect_rows).to_csv(output_dir / "diagnostic_view_error_effects.csv", index=False)

    compare_centroid_offset_errors(manifest, results_dir, output_dir)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for error_type, color in [("false_positive", "tab:red"), ("false_negative", "tab:blue")]:
        values = events.loc[events.error_type == error_type, "probability"]
        axes[0].hist(values, bins=20, alpha=0.55, label=error_type, color=color)
    axes[0].set_xlabel("Predicted planet-candidate probability")
    axes[0].set_ylabel("Errors across three seeds")
    axes[0].legend(fontsize=8)
    grouped = events[events.error_type != "correct"][list(FLAGS)].fillna(0).sum()
    axes[1].bar(grouped.index, grouped.values, color="0.35")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].set_ylabel("Flag occurrences among errors")
    fig.tight_layout()
    fig.savefig(output_dir / "final_error_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/dr25_final_manifest.csv"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/dr25_final"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/final_dr25"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_dr25/final_analysis"))
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    analyze(args.manifest, args.processed_dir, args.results_dir, args.output_dir, args.bootstrap_repetitions, args.seed)
    print(f"Wrote final uncertainty and error analysis to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

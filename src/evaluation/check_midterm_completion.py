"""Fail unless every required midterm-plan artifact has been generated."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = (
    "majority",
    "logistic",
    "random_forest",
    "controlled_global_local",
    "controlled_global_local_secondary",
    "controlled_global_local_odd_even",
    "controlled_all_views",
    "controlled_all_views_scalar",
    "dr25_astronetpp",
    "tuned_global_local_a0875_g20_lr0001",
)


def required_paths(root: Path) -> list[Path]:
    paths = [
        root / "data/dr25_final_manifest.csv",
        root / "data/dr25_final_manifest_provenance.json",
        root / "data/processed/dr25_final/split_seed42.npz",
        root / "data/processed/dr25_final/scalar_features.npy",
        root / "data/processed/dr25_final/scalar_feature_names.json",
        root / "results/final_dr25/data_audit/dataset_audit.json",
        root / "results/final_dr25/data_audit/qa_fixed_random_sample.png",
        root / "results/final_dr25/data_audit/qa_known_pc_and_eclipsing_binary.png",
        root / "results/final_dr25/data_audit/preprocessing_quality_distributions.png",
        root / "results/final_dr25/final_analysis/star_bootstrap_confidence_intervals.csv",
        root / "results/final_dr25/final_analysis/errors_by_robovetter_flag.csv",
        root / "results/final_dr25/final_analysis/high_confidence_errors.csv",
        root / "results/final_dr25/final_analysis/diagnostic_view_error_effects.csv",
        root / "results/final_dr25/summary/completion_status.json",
    ]
    for seed in (42, 43, 44):
        for run in RUNS:
            paths.append(root / f"results/final_dr25/seed{seed}/metrics/{run}_test_metrics.json")
        for neural_run in (
            "controlled_global_local", "controlled_global_local_secondary",
            "controlled_global_local_odd_even", "controlled_all_views",
            "controlled_all_views_scalar", "dr25_astronetpp",
            "tuned_global_local_a0875_g20_lr0001",
        ):
            paths.append(root / f"results/final_dr25/seed{seed}/checkpoints/{neural_run}_best.pt")
    return paths


def check(root: Path) -> list[Path]:
    missing = [path for path in required_paths(root) if not path.is_file()]
    status_path = root / "results/final_dr25/summary/completion_status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text())
        if not status.get("complete", False) and status_path not in missing:
            missing.append(status_path)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    missing = check(args.project_root)
    if missing:
        print("MIDTERM COMPLETION CHECK: FAIL")
        for path in missing:
            print(f"MISSING: {path.relative_to(args.project_root)}")
        return 1
    print("MIDTERM COMPLETION CHECK: PASS")
    print("All required data, model, uncertainty, and error-analysis artifacts are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

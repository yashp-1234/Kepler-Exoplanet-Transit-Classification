"""Aggregate final DR25 metrics across training seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

METRICS = ["pr_auc", "roc_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1"]
RUNS = {
    "majority": ("Majority", "none"),
    "logistic": ("Scalar logistic regression", "seven catalog scalars"),
    "random_forest": ("Scalar random forest", "seven catalog scalars"),
    "controlled_global_local": ("Plain controlled CNN", "global + local"),
    "controlled_global_local_secondary": ("Controlled CNN + secondary", "global + local + secondary"),
    "controlled_global_local_odd_even": ("Controlled CNN + odd/even", "global + local + odd/even"),
    "controlled_all_views": ("Controlled CNN + all diagnostic views", "five light-curve views"),
    "controlled_all_views_scalar": ("Controlled CNN + scalar context", "five views + seven scalars"),
    "dr25_astronetpp": ("AstroNet++ capacity comparison", "global + local"),
    "tuned_global_local_a0875_g20_lr0001": ("Locked tuned CNN", "global + local"),
}
# Post-midterm extensions: aggregated whenever present, but never counted as
# missing, so --require-complete keeps its original meaning.
OPTIONAL_RUNS = {
    "controlled_all_views_scalar_cross_attn": (
        "Cross-attention fusion", "five views + seven scalars (cross-attention)",
    ),
    "controlled_global_local_centroid": (
        "Controlled CNN + pixel centroid", "global + local + centroid global/local",
    ),
    "controlled_all_views_scalar_centroid_cross_attn": (
        "Cross-attention fusion + pixel centroid",
        "five views + seven scalars + centroid global/local (cross-attention)",
    ),
}


def aggregate(results_dir: Path, output_dir: Path, require_complete: bool = False) -> pd.DataFrame:
    rows = []
    missing = []
    runs = [(name, info, True) for name, info in RUNS.items()]
    runs += [(name, info, False) for name, info in OPTIONAL_RUNS.items()]
    for run_name, (display_name, input_type), required in runs:
        for seed in (42, 43, 44):
            path = Path(results_dir) / f"seed{seed}" / "metrics" / f"{run_name}_test_metrics.json"
            if not path.is_file():
                if required:
                    missing.append({"run_name": run_name, "seed": seed})
                continue
            payload = json.loads(path.read_text())
            rows.append({
                "variant": display_name, "run_name": run_name,
                "input_type": input_type, "seed": seed,
                **{name: payload.get(name) for name in METRICS},
            })
    if require_complete and missing:
        raise FileNotFoundError(f"Required final metric files are missing: {missing}")
    if not rows:
        raise FileNotFoundError(f"No required final metrics found under {results_dir}")
    per_seed = pd.DataFrame(rows).sort_values(["variant", "seed"])
    summary = per_seed.groupby(["variant", "run_name", "input_type"], sort=False)[METRICS].agg(["mean", "std"]).reset_index()
    summary.columns = [
        col[0] if col[0] in {"variant", "run_name", "input_type"} else f"{col[0]}_{col[1]}"
        for col in summary.columns
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(output_dir / "per_seed_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    columns = list(summary.columns)
    markdown = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in summary.itertuples(index=False, name=None):
        markdown.append("| " + " | ".join("" if pd.isna(value) else str(value) for value in row) + " |")
    (output_dir / "summary.md").write_text("\n".join(markdown) + "\n")
    (output_dir / "completion_status.json").write_text(json.dumps({
        "complete": not missing,
        "required_seeds": [42, 43, 44],
        "missing": missing,
    }, indent=2) + "\n")
    return summary


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/final_dr25"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_dr25/summary"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    print(aggregate(args.results_dir, args.output_dir, args.require_complete).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

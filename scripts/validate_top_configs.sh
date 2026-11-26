#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRM_TRAIN=0
DEVICE="auto"

usage() {
  cat <<'EOF'
Usage: bash scripts/validate_top_configs.sh --confirm-train [--device auto|cuda|mps|cpu]

Runs the four leading seed-42 configurations on training seeds 43 and 44.
Every run is validation-only and reuses split_seed42.npz.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --confirm-train) CONFIRM_TRAIN=1 ;;
    --device) [[ $# -ge 2 ]] || { echo "--device needs a value" >&2; exit 2; }; DEVICE="$2"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

[[ $CONFIRM_TRAIN -eq 1 ]] || { echo "Refusing to train without --confirm-train" >&2; exit 2; }
case "$DEVICE" in auto|cuda|mps|cpu) ;; *) echo "Invalid device: $DEVICE" >&2; exit 2 ;; esac

RUN_NAMES=(
  tune_a05_g20_lr0001
  tune_a0875_g20_lr0001
  tune_a05_g10_lr0001
  tune_a075_g10_lr0001
)
ALPHAS=(0.5 0.875 0.5 0.75)
GAMMAS=(2.0 2.0 1.0 1.0)

for seed in 43 44; do
  results_dir="results/final_dr25/seed${seed}"
  for index in 0 1 2 3; do
    run_name="${RUN_NAMES[$index]}"
    metrics_file="${results_dir}/metrics/${run_name}_validation_metrics.json"
    if [[ -f "$metrics_file" ]]; then
      echo "Skipping completed validation run: seed=${seed}, ${run_name}"
      continue
    fi
    python -m src.training.train \
      --approach 4 \
      --config configs/final_dr25.yaml \
      --processed-dir data/processed/dr25_final \
      --results-dir "$results_dir" \
      --seed "$seed" \
      --split-seed 42 \
      --device "$DEVICE" \
      --loss focal \
      --focal-alpha "${ALPHAS[$index]}" \
      --focal-gamma "${GAMMAS[$index]}" \
      --lr 0.001 \
      --variant global_local \
      --run-name "$run_name" \
      --validation-only \
      --confirm-train \
      --force
  done
done

python - <<'PY'
import json
from pathlib import Path
import pandas as pd

selected = {
    "tune_a05_g20_lr0001",
    "tune_a0875_g20_lr0001",
    "tune_a05_g10_lr0001",
    "tune_a075_g10_lr0001",
}
rows = []
for seed_dir in sorted(Path("results/final_dr25").glob("seed*")):
    seed = int(seed_dir.name.removeprefix("seed"))
    for path in sorted((seed_dir / "metrics").glob("tune_*_validation_metrics.json")):
        run_name = path.name.removesuffix("_validation_metrics.json")
        if run_name not in selected:
            continue
        payload = json.loads(path.read_text())
        rows.append({
            "run_name": run_name, "seed": seed,
            "pr_auc": payload["pr_auc"], "roc_auc": payload["roc_auc"],
            "f1": payload["f1"], "recall": payload["recall"],
            "precision": payload["precision"],
        })
per_seed = pd.DataFrame(rows).sort_values(["run_name", "seed"])
if per_seed.groupby("run_name")["seed"].nunique().min() != 3:
    raise RuntimeError("Expected validation results for seeds 42, 43, and 44")
summary = per_seed.groupby("run_name").agg(
    pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
    roc_auc_mean=("roc_auc", "mean"), f1_mean=("f1", "mean"),
    recall_mean=("recall", "mean"), precision_mean=("precision", "mean"),
).sort_values("pr_auc_mean", ascending=False).reset_index()
output = Path("results/final_dr25/tuning")
output.mkdir(parents=True, exist_ok=True)
per_seed.to_csv(output / "top_configs_per_seed.csv", index=False)
summary.to_csv(output / "top_configs_multiseed_summary.csv", index=False)
print(summary.to_string(index=False))
PY

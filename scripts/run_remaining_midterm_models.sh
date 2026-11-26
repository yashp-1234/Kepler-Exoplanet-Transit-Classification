#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/run_remaining_midterm_models.sh --confirm-train [--device auto]

Runs only the missing required model comparisons on the frozen DR25 split:
  1. majority, scalar logistic regression, and scalar random forest
  2. controlled all-views-plus-scalar CNN
  3. AstroNet++ capacity comparison

Existing completed run names are skipped. The script never downloads or
preprocesses data and does not replace the locked global/local CNN results.
EOF
}

CONFIRM=false
DEVICE=auto
while (($#)); do
  case "$1" in
    --confirm-train) CONFIRM=true; shift ;;
    --device) DEVICE="${2:?--device requires auto, cuda, mps, or cpu}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "$CONFIRM" != true ]]; then
  echo "Missing --confirm-train; no model was run." >&2
  exit 2
fi
case "$DEVICE" in auto|cuda|mps|cpu) ;; *) echo "Invalid device: $DEVICE" >&2; exit 2 ;; esac

PROCESSED=data/processed/dr25_final
CONFIG=configs/final_tuned_global_local.yaml

for seed in 42 43 44; do
  OUT="results/final_dr25/seed${seed}"
  if [[ ! -f "$OUT/metrics/random_forest_test_metrics.json" ]]; then
    python -m src.baselines.train_baselines \
      --processed-dir "$PROCESSED" \
      --output-dir "$OUT" \
      --seed "$seed" \
      --split-seed 42 \
      --confirm-train
  else
    echo "Skipping completed classical baselines for seed $seed"
  fi

  if [[ ! -f "$OUT/metrics/controlled_all_views_scalar_test_metrics.json" ]]; then
    python -m src.training.train \
      --approach 4 \
      --config "$CONFIG" \
      --processed-dir "$PROCESSED" \
      --results-dir "$OUT" \
      --seed "$seed" \
      --split-seed 42 \
      --device "$DEVICE" \
      --loss focal \
      --variant all_views_scalar \
      --run-name controlled_all_views_scalar \
      --confirm-train
  else
    echo "Skipping completed scalar CNN for seed $seed"
  fi

  if [[ ! -f "$OUT/metrics/dr25_astronetpp_test_metrics.json" ]]; then
    python -m src.training.train \
      --approach 1 \
      --config configs/final_astronetpp.yaml \
      --processed-dir "$PROCESSED" \
      --results-dir "$OUT" \
      --seed "$seed" \
      --split-seed 42 \
      --device "$DEVICE" \
      --loss focal \
      --run-name dr25_astronetpp \
      --confirm-train
  else
    echo "Skipping completed AstroNet++ for seed $seed"
  fi
done

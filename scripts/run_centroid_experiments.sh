#!/usr/bin/env bash
# Pixel-centroid experiments on the frozen DR25 split.
#
# Requires data/processed/dr25_final/centroid_{global,local}_views.npy, built by
#   bash scripts/prepare_final_dr25.sh --confirm-centroids
# Uses the same locked training configuration as the tuned global+local CNN and
# the scalar-concatenation runs (focal alpha 0.875, gamma 2.0, lr 1e-3).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRM_TRAIN=0
FORCE=0
SEEDS="42,43,44"
DEVICE="auto"
DEBUG=0
PROCESSED=data/processed/dr25_final
CONFIG=configs/final_tuned_global_local.yaml

usage() {
  cat <<'USAGE'
Usage: bash scripts/run_centroid_experiments.sh --confirm-train [options]

Trains, for each seed, on the frozen seed-42 split:
  controlled_global_local_centroid               global+local + centroid views (concat)
  controlled_all_views_scalar_cross_attn         reference cross-attention model
  controlled_all_views_scalar_centroid_cross_attn  cross-attention + centroid context tokens
Completed runs are skipped unless --force is given.

  --confirm-train        Required before any neural-network training
  --seed N[,M...]        Seeds to run (default: 42,43,44)
  --device DEVICE        auto, cuda, mps, or cpu (default: auto)
  --force                Replace only matching run artifacts in selected seed(s)
  --debug                Enable verbose training logging
  --help                 Show this message
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --confirm-train) CONFIRM_TRAIN=1 ;;
    --seed) [[ $# -ge 2 ]] || { echo "--seed needs a value" >&2; exit 2; }; SEEDS="$2"; shift ;;
    --device) [[ $# -ge 2 ]] || { echo "--device needs a value" >&2; exit 2; }; DEVICE="$2"; shift ;;
    --force) FORCE=1 ;;
    --debug) DEBUG=1 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

[[ $CONFIRM_TRAIN -eq 1 ]] || { echo "Refusing to train without --confirm-train" >&2; exit 2; }
case "$DEVICE" in auto|cuda|mps|cpu) ;; *) echo "Invalid device: $DEVICE" >&2; exit 2 ;; esac

for array in centroid_global_views centroid_local_views; do
  if [[ ! -f "$PROCESSED/${array}.npy" ]]; then
    echo "Missing $PROCESSED/${array}.npy; run: bash scripts/prepare_final_dr25.sh --confirm-centroids" >&2
    exit 2
  fi
done
[[ -f "$PROCESSED/split_seed42.npz" ]] || { echo "Missing frozen split $PROCESSED/split_seed42.npz" >&2; exit 2; }

IFS=',' read -r -a SEED_ARRAY <<< "$SEEDS"
VARIANTS=(global_local_centroid all_views_scalar_cross_attn all_views_scalar_centroid_cross_attn)

for seed in "${SEED_ARRAY[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
  for variant in "${VARIANTS[@]}"; do
    METRICS_FILE="results/final_dr25/seed${seed}/metrics/controlled_${variant}_test_metrics.json"
    if [[ -f "$METRICS_FILE" && $FORCE -eq 0 ]]; then
      echo "Skipping completed run: seed=${seed}, variant=${variant}"
      continue
    fi
    EXTRA=()
    [[ $FORCE -eq 1 ]] && EXTRA+=(--force)
    [[ $DEBUG -eq 1 ]] && EXTRA+=(--debug)
    python -m src.training.train \
      --approach 4 \
      --config "$CONFIG" \
      --processed-dir "$PROCESSED" \
      --results-dir "results/final_dr25/seed${seed}" \
      --seed "$seed" \
      --split-seed 42 \
      --device "$DEVICE" \
      --loss focal \
      --focal-alpha 0.875 \
      --focal-gamma 2.0 \
      --lr 0.001 \
      --variant "$variant" \
      --run-name "controlled_${variant}" \
      --confirm-train \
      "${EXTRA[@]+"${EXTRA[@]}"}"
  done
done

python -m src.evaluation.aggregate_seeds \
  --results-dir results/final_dr25 \
  --output-dir results/final_dr25/summary

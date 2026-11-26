#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRM_TRAIN=0
FORCE=0
SEEDS="42,43,44"
DEVICE="auto"
DEBUG=0

usage() {
  cat <<'EOF'
Usage: bash scripts/run_final_experiments.sh --confirm-train [options]

  --confirm-train        Required before any neural-network training
  --seed N               Train one seed instead of 42,43,44
  --device DEVICE        auto, cuda, mps, or cpu (default: auto)
  --force                Replace only matching run artifacts in selected seed(s)
  --debug                Enable verbose training logging
  --help                 Show this message
EOF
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

IFS=',' read -r -a SEED_ARRAY <<< "$SEEDS"
VARIANTS=(global_local global_local_secondary global_local_odd_even all_views)

for seed in "${SEED_ARRAY[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
  if [[ ! -f "data/processed/dr25_final/split_seed42.npz" ]]; then
    python -m src.data.create_split --processed-dir data/processed/dr25_final --seed 42
  fi
  for variant in "${VARIANTS[@]}"; do
    METRICS_FILE="results/final_dr25/seed${seed}/metrics/controlled_${variant}_test_metrics.json"
    if [[ -f "$METRICS_FILE" && $FORCE -eq 0 ]]; then
      echo "Skipping completed run: seed=${seed}, variant=${variant}"
      continue
    fi
    FORCE_FLAG=""
    [[ $FORCE -eq 1 ]] && FORCE_FLAG="--force"
    DEBUG_FLAG=""
    [[ $DEBUG -eq 1 ]] && DEBUG_FLAG="--debug"
    python -m src.training.train \
      --approach 4 \
      --config configs/final_dr25.yaml \
      --processed-dir data/processed/dr25_final \
      --results-dir "results/final_dr25/seed${seed}" \
      --seed "$seed" \
      --split-seed 42 \
      --device "$DEVICE" \
      --loss focal \
      --run-name "controlled_${variant}" \
      --confirm-train \
      $FORCE_FLAG \
      $DEBUG_FLAG \
      --variant "$variant"
  done
done

python -m src.evaluation.aggregate_seeds \
  --results-dir results/final_dr25 \
  --output-dir results/final_dr25/summary

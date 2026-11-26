#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python src/baselines/train_baselines.py \
  --processed-dir data/processed \
  --output-dir results/midterm_pilot/seed42 \
  --seed 42

python src/training/train.py \
  --approach 0 \
  --config configs/baseline_dual_view_midterm.yaml \
  --processed-dir data/processed \
  --results-dir results/midterm_pilot/seed42 \
  --device auto

python src/training/train.py \
  --approach 1 \
  --config configs/approach1_midterm.yaml \
  --processed-dir data/processed \
  --results-dir results/midterm_pilot/seed42 \
  --device auto

python src/evaluation/evaluate_midterm.py \
  --results-dir results/midterm_pilot/seed42

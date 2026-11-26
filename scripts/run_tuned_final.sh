#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRM_TRAIN=0
DEVICE="auto"
RUN_NAME="tuned_global_local_a0875_g20_lr0001"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_tuned_final.sh --confirm-train [--device auto|cuda|mps|cpu]

Trains the validation-selected global+local model with seeds 42, 43, and 44,
evaluates the fixed test split once per seed, and aggregates the test metrics.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --confirm-train) CONFIRM_TRAIN=1 ;;
    --device)
      [[ $# -ge 2 ]] || { echo "--device needs a value" >&2; exit 2; }
      DEVICE="$2"
      shift
      ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

[[ $CONFIRM_TRAIN -eq 1 ]] || {
  echo "Refusing to train without --confirm-train" >&2
  exit 2
}
case "$DEVICE" in
  auto|cuda|mps|cpu) ;;
  *) echo "Invalid device: $DEVICE" >&2; exit 2 ;;
esac

for seed in 42 43 44; do
  results_dir="results/final_dr25/seed${seed}"
  metrics_file="${results_dir}/metrics/${RUN_NAME}_test_metrics.json"
  if [[ -f "$metrics_file" ]]; then
    echo "Skipping completed final run: seed=${seed}"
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
    --focal-alpha 0.875 \
    --focal-gamma 2.0 \
    --lr 0.001 \
    --variant global_local \
    --run-name "$RUN_NAME" \
    --confirm-train \
    --force
done

python - <<'PY'
import json
from pathlib import Path

import pandas as pd

run_name = "tuned_global_local_a0875_g20_lr0001"
metric_names = [
    "pr_auc", "roc_auc", "accuracy", "balanced_accuracy",
    "precision", "recall", "f1",
]
rows = []
for seed in (42, 43, 44):
    path = Path(f"results/final_dr25/seed{seed}/metrics/{run_name}_test_metrics.json")
    if not path.exists():
        raise FileNotFoundError(f"Missing final metric file: {path}")
    payload = json.loads(path.read_text())
    rows.append({
        "seed": seed,
        **{name: payload[name] for name in metric_names},
        "best_epoch": payload.get("best_epoch"),
        "best_val_pr_auc": payload.get("best_val_pr_auc"),
    })

per_seed = pd.DataFrame(rows)
summary = pd.DataFrame([
    {
        **{f"{name}_mean": per_seed[name].mean() for name in metric_names},
        **{f"{name}_std": per_seed[name].std() for name in metric_names},
    }
])

output = Path("results/final_dr25/tuned_final")
output.mkdir(parents=True, exist_ok=True)
per_seed.to_csv(output / "per_seed_metrics.csv", index=False)
summary.to_csv(output / "summary.csv", index=False)

print("\nPer-seed final test metrics:")
print(per_seed.to_string(index=False))
print("\nThree-seed final test summary:")
print(summary.to_string(index=False))
PY

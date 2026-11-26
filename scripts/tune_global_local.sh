#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRM_TRAIN=0
DEVICE="auto"

usage() {
  cat <<'EOF'
Usage: bash scripts/tune_global_local.sh --confirm-train [--device auto|cuda|mps|cpu]

Runs validation-only tuning for the global/local controlled CNN. The held-out
test loader is never evaluated. Completed configurations are skipped safely.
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

ALPHAS=(0.5 0.75 0.875)
GAMMAS=(1.0 2.0)
LRS=(0.0003 0.001)
RESULTS_DIR="results/final_dr25/seed42"

for alpha in "${ALPHAS[@]}"; do
  for gamma in "${GAMMAS[@]}"; do
    for lr in "${LRS[@]}"; do
      run_name="tune_a${alpha//./}_g${gamma//./}_lr${lr//./}"
      metrics_file="${RESULTS_DIR}/metrics/${run_name}_validation_metrics.json"
      if [[ -f "$metrics_file" ]]; then
        echo "Skipping completed tuning run: $run_name"
        continue
      fi
      python -m src.training.train \
        --approach 4 \
        --config configs/final_dr25.yaml \
        --processed-dir data/processed/dr25_final \
        --results-dir "$RESULTS_DIR" \
        --seed 42 \
        --split-seed 42 \
        --device "$DEVICE" \
        --loss focal \
        --focal-alpha "$alpha" \
        --focal-gamma "$gamma" \
        --lr "$lr" \
        --variant global_local \
        --run-name "$run_name" \
        --validation-only \
        --confirm-train \
        --force
    done
  done
done

python - <<'PY'
import json
from pathlib import Path
import pandas as pd

metrics_dir = Path("results/final_dr25/seed42/metrics")
rows = []
for path in sorted(metrics_dir.glob("tune_*_validation_metrics.json")):
    payload = json.loads(path.read_text())
    rows.append({
        "run_name": path.name.removesuffix("_validation_metrics.json"),
        "pr_auc": payload["pr_auc"],
        "roc_auc": payload["roc_auc"],
        "f1": payload["f1"],
        "recall": payload["recall"],
        "precision": payload["precision"],
        "best_epoch": payload["best_epoch"],
    })
summary = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
output = Path("results/final_dr25/tuning")
output.mkdir(parents=True, exist_ok=True)
summary.to_csv(output / "validation_tuning_summary.csv", index=False)
(output / "best_validation_run.json").write_text(
    json.dumps(summary.iloc[0].to_dict(), indent=2) + "\n"
)
print(summary.to_string(index=False))
PY

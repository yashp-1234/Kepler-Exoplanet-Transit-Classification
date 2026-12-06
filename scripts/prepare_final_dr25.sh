#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIRM_DOWNLOAD=0
CONFIRM_PREPROCESS=0
CONFIRM_CENTROIDS=0
FORCE=0
DEBUG=0

usage() {
  cat <<'EOF'
Usage: bash scripts/prepare_final_dr25.sh [options]

At least one confirmation flag is required. Confirmations are independent.
  --confirm-download     Build manifest and download its FITS light curves
  --confirm-preprocess   Preprocess cached data and create seed-42 split
  --confirm-centroids    Add pixel-centroid views to the processed arrays
                         (reads cached raw_dr25 cent1/cent2; never changes
                         existing views or the split)
  --force                Replace outputs for the confirmed stage only
  --debug                Enable verbose Python logging
  --help                 Show this message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --confirm-download) CONFIRM_DOWNLOAD=1 ;;
    --confirm-preprocess) CONFIRM_PREPROCESS=1 ;;
    --confirm-centroids) CONFIRM_CENTROIDS=1 ;;
    --force) FORCE=1 ;;
    --debug) DEBUG=1 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if [[ $CONFIRM_DOWNLOAD -eq 0 && $CONFIRM_PREPROCESS -eq 0 && $CONFIRM_CENTROIDS -eq 0 ]]; then
  echo "Refusing to run: pass --confirm-download, --confirm-preprocess, and/or --confirm-centroids" >&2
  exit 2
fi

COMMON=()
[[ $FORCE -eq 1 ]] && COMMON+=(--force)
[[ $DEBUG -eq 1 ]] && COMMON+=(--debug)

if [[ $CONFIRM_DOWNLOAD -eq 1 ]]; then
  python -m src.data.download_dr25 --confirm-download "${COMMON[@]}"
  python -m src.data.download_data --confirm-download "${COMMON[@]}"
fi

if [[ $CONFIRM_PREPROCESS -eq 1 ]]; then
  python -m src.data.preprocess_dr25 --confirm-preprocess "${COMMON[@]}"
  SPLIT_FORCE=()
  [[ $FORCE -eq 1 ]] && SPLIT_FORCE+=(--force)
  python -m src.data.create_split \
    --processed-dir data/processed/dr25_final --seed 42 "${SPLIT_FORCE[@]}"
fi

if [[ $CONFIRM_CENTROIDS -eq 1 ]]; then
  python -m src.data.enrich_dr25_centroids --confirm-preprocess "${COMMON[@]+"${COMMON[@]}"}"
fi

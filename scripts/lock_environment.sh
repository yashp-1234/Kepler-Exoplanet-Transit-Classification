#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python -m pip freeze --all | LC_ALL=C sort > requirements-final-lock.txt
echo "Wrote complete environment lock to requirements-final-lock.txt"

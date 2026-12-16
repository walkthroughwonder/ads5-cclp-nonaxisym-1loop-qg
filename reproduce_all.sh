#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
MODE="--verify-fast"
if [[ "${1:-}" == "--full" ]]; then
  MODE="--full"
elif [[ "${1:-}" == "--archive-only" ]]; then
  MODE="--archive-only"
elif [[ "${1:-}" == "--verify-fast" || -z "${1:-}" ]]; then
  MODE="--verify-fast"
else
  echo "Usage: bash reproduce_all.sh [--verify-fast | --full | --archive-only]" >&2
  exit 1
fi

echo "Running Paper IX verification suite (${MODE}) with ${PYTHON}..."
"${PYTHON}" src/verify_all_paper9.py "${MODE}"
if [[ -f MANIFEST_SHA256.txt ]]; then
  shasum -a 256 -c MANIFEST_SHA256.txt
fi

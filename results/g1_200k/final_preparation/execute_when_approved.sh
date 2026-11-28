#!/usr/bin/env bash
set -euo pipefail

: "${SIGNOFF_JSON:?Set SIGNOFF_JSON to the absolute path of the completed team approval record}"
[[ "$SIGNOFF_JSON" = /* ]] || { echo 'SIGNOFF_JSON must be an absolute path' >&2; exit 1; }
REPORTING_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
EXECUTION_DIR="${EXECUTION_DIR:-$REPORTING_REPO/../flight-final-200k-execution}"
EXECUTION_SHA=a165c27d043eb8c9690d0e53a500d00010756e0a

if [[ ! -e "$EXECUTION_DIR" ]]; then
  git -C "$REPORTING_REPO" worktree add --detach "$EXECUTION_DIR" "$EXECUTION_SHA"
fi
[[ "$(git -C "$EXECUTION_DIR" rev-parse HEAD)" == "$EXECUTION_SHA" ]] || {
  echo 'Execution directory is at a different revision; preserve it and choose a new directory' >&2
  exit 1
}
cd -- "$EXECUTION_DIR"
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$REPORTING_REPO/.venv/bin/python" -m tools.execute_200k_final \
  --preparation "$REPORTING_REPO/results/g1_200k/final_preparation" \
  --signoff "$SIGNOFF_JSON" \
  --history-development "$REPORTING_REPO/data/processed/flights_development_phase_b.parquet"

#!/usr/bin/env bash
# Follow-up runs after the first diffusability sweep:
#   1. Idea 1 with a WIDER sigma grid (capture the IoU half-life / crossover).
#   2. Idea 3 refinement: add tau=1.5 and 2.5 around the tau=2.0 sweet spot.
#      (truncation_sweep.py resumes — already-done taus are skipped.)
#   3. Regenerate the synthesis report.
set -uo pipefail
cd "$(dirname "$0")"
PY=./.venv/bin/python
mkdir -p results/logs
ts() { date '+%Y-%m-%d %H:%M:%S'; }
run() {
  local log="$1"; shift
  echo "[$(ts)] START: $*"
  "$@" > >(tee "results/logs/$log") 2>&1
  echo "[$(ts)] EXIT $?: $*"
  echo "----------------------------------------------------------------------"
}

echo "[$(ts)] ===== Follow-ups on $(hostname) ====="
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader || true
echo "----------------------------------------------------------------------"

run idea1_wide.log    $PY noise_robustness.py --sigmas 0 0.1 0.25 0.5 0.75 1.0 1.5 2.0 3.0
run idea3_refine.log  $PY truncation_sweep.py --taus 1.0 1.5 2.0 2.5 3.0 5.0
run synthesis2.log    $PY make_diffusability_report.py

echo "[$(ts)] ===== FOLLOW-UPS DONE ====="
echo "Updated: results/robustness/  results/truncation/  results/diffusability/"

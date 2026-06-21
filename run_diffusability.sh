#!/usr/bin/env bash
# Runs the diffusability study (Ideas 2 -> 1 -> 3 -> synthesis) in sequence.
# Each step logs to results/logs/. Steps are independent: a failure in one does
# not stop the others (Idea 3 is long; Ideas 1+2 results are saved first).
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

echo "[$(ts)] ===== Diffusability sweep on $(hostname) ====="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "----------------------------------------------------------------------"

run idea2_latents.log     $PY analyze_latents.py --with_codebook
run idea1_robustness.log  $PY noise_robustness.py
run idea3_truncation.log  $PY truncation_sweep.py --taus 1.0 2.0 3.0 5.0
run synthesis.log         $PY make_diffusability_report.py

echo "[$(ts)] ===== ALL DONE ====="
echo "Outputs: results/diffusability/  results/robustness/  results/truncation/"

#!/usr/bin/env bash
# Every sweep the paper reports, in the order it needs them.
#
# The interpreter is taken from $PYTHON, or from python3 or python on PATH, so that
# this script carries no machine-specific path. Run it from the package root.
set -eu

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi
fi

mkdir -p results/raw
set -x

"$PY" experiments/run_adversarial.py --seeds 30 --jobs 11 --adversary-version v2 \
    > results/raw/adv_v2.log 2>&1
"$PY" experiments/run_adversarial.py --seeds 30 --jobs 11 --adversary-version v1 \
    > results/raw/adv_v1.log 2>&1
"$PY" experiments/run_csds.py --seeds 20 --jobs 11 > results/raw/csds.log 2>&1
"$PY" experiments/run_sensitivity.py --seeds 15 --jobs 11 > results/raw/sens.log 2>&1
"$PY" experiments/run_calibration_sweep.py --seeds 15 --jobs 11 \
    > results/raw/calsweep.log 2>&1
"$PY" experiments/run_shadow_contrast.py --seeds 30 --jobs 11 \
    > results/raw/shadow.log 2>&1
"$PY" experiments/run_analysis_v2.py > results/raw/analysis_v2.log 2>&1

set +x
echo ALLDONE

#!/bin/bash
# Experiment 005 suite: hybrid solver on laminate + sheets. Pinned to the RTX 5090.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
export PYVISTA_OFF_SCREEN=true
PY=/home/sunkencity999/builds/nedo/.venv/bin/python
D=/home/sunkencity999/projects/nedo-experiments/experiments/005-hybrid-solver
W=/home/sunkencity999/builds/nedo/checkpoints/2026-12-05.pt
for c in laminate-stock sheet-20 sheet-100 iso-control; do
  if [ -d "$D/results/$c" ]; then trash-put "$D/results/$c"; fi
  "$PY" "$D/src/run_hybrid.py" --config "$D/configs/$c.yaml" --weights "$W" \
      --output "$D/results/$c" 2>&1 | tee "$D/results/$c.log"
done
echo "SUITE_DONE"

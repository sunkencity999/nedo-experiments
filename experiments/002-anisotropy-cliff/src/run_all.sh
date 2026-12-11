#!/bin/bash
# Experiment 002 suite: anisotropy-ratio sweep, reusing the 001 harness unchanged.
# Rollout (1500 steps, paper inference config) + convergence probe per ratio.
set -uo pipefail
NEDO=/home/sunkencity999/builds/nedo
EXP=/home/sunkencity999/projects/nedo-experiments/experiments/002-anisotropy-cliff
SRC001=/home/sunkencity999/projects/nedo-experiments/experiments/001-orthotropic-ply/src
PY=$NEDO/.venv/bin/python
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
export PYVISTA_OFF_SCREEN=true
cd "$NEDO"

for r in 1 5 20 50 100 300 1000 3000 10000; do
  case="ratio-$r"
  out="$EXP/results/$case"
  if [ -e "$out/result.json" ]; then echo "SKIP $case (exists)"; else
    rm -rf "$out"
    echo "=== ROLLOUT $case ==="
    "$PY" "$SRC001/run_sheet.py" --config "$EXP/configs/$case.yaml" \
      --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
      > "$EXP/results/$case.log" 2>&1
    echo "exit=$? $(tail -c 300 "$EXP/results/$case.log" | tr '\n' ' ')"
  fi
  if [ -e "$out/probe.json" ]; then echo "SKIP probe $case"; else
    echo "=== PROBE $case ==="
    "$PY" "$SRC001/probe_convergence.py" --config "$EXP/configs/$case.yaml" \
      --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
      --settle-steps 150 --iters 60 \
      > "$EXP/results/$case-probe.log" 2>&1
    echo "exit=$?"
  fi
done
echo DONE

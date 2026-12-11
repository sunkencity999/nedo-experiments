#!/bin/bash
# Full experiment suite for 001-orthotropic-ply. Run from anywhere.
set -uo pipefail
NEDO=/home/sunkencity999/builds/nedo
EXP=/home/sunkencity999/projects/nedo-experiments/experiments/001-orthotropic-ply
PY=$NEDO/.venv/bin/python
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
export PYVISTA_OFF_SCREEN=true
cd "$NEDO"

for case in iso-control stock-control ply-0deg ply-45deg ply-0deg-20to1; do
  out="$EXP/results/$case"
  if [ -e "$out/result.json" ]; then echo "SKIP $case (exists)"; continue; fi
  rm -rf "$out"
  echo "=== ROLLOUT $case ==="
  "$PY" "$EXP/src/run_sheet.py" --config "$EXP/configs/$case.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
    > "$EXP/results/$case.log" 2>&1
  echo "exit=$? $(tail -c 300 "$EXP/results/$case.log" | tr '\n' ' ')"
done

for case in iso-control ply-0deg ply-45deg ply-0deg-20to1; do
  out="$EXP/results/$case"
  if [ -e "$out/probe.json" ]; then echo "SKIP probe $case"; continue; fi
  echo "=== PROBE $case ==="
  "$PY" "$EXP/src/probe_convergence.py" --config "$EXP/configs/$case.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
    --settle-steps 150 --iters 60 \
    > "$EXP/results/$case-probe.log" 2>&1
  echo "exit=$?"
done
echo DONE

#!/bin/bash
# Experiment 003 suite: single plies (001 harness) + stitched laminates + probes.
set -uo pipefail
NEDO=/home/sunkencity999/builds/nedo
EXP=/home/sunkencity999/projects/nedo-experiments/experiments/003-stitched-laminate
SRC001=/home/sunkencity999/projects/nedo-experiments/experiments/001-orthotropic-ply/src
PY=$NEDO/.venv/bin/python
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
export PYVISTA_OFF_SCREEN=true
cd "$NEDO"

run() { # runner config-case
  local runner=$1 case=$2 out="$EXP/results/$2"
  if [ -e "$out/result.json" ]; then echo "SKIP $case (exists)"; return; fi
  rm -rf "$out"
  echo "=== ROLLOUT $case ==="
  "$PY" "$runner" --config "$EXP/configs/$case.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
    > "$EXP/results/$case.log" 2>&1
  echo "exit=$? $(tail -c 300 "$EXP/results/$case.log" | tr '\n' ' ')"
}

probe() { # prober config-case
  local prober=$1 case=$2 out="$EXP/results/$2"
  if [ -e "$out/probe.json" ]; then echo "SKIP probe $case"; return; fi
  echo "=== PROBE $case ==="
  "$PY" "$prober" --config "$EXP/configs/$case.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
    --settle-steps 150 --iters 60 \
    > "$EXP/results/$case-probe.log" 2>&1
  echo "exit=$?"
}

run "$SRC001/run_sheet.py" single-0deg
run "$SRC001/run_sheet.py" single-90deg
run "$EXP/src/run_laminate.py" laminate-0-90
run "$EXP/src/run_laminate.py" laminate-weak-bond
probe "$SRC001/probe_convergence.py" single-0deg
probe "$EXP/src/probe_laminate.py" laminate-0-90
probe "$EXP/src/probe_laminate.py" laminate-weak-bond
echo DONE

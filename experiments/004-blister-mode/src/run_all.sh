#!/bin/bash
# Experiment 004 suite: Q1 hold-compare (learned vs GD during static hold) +
# Q2 bending-stiffness sweep (edge_ke over ~4 decades, delaminating config k=1000@50it).
set -uo pipefail
NEDO=/home/sunkencity999/builds/nedo
EXP=/home/sunkencity999/projects/nedo-experiments/experiments/004-blister-mode
SRC003=/home/sunkencity999/projects/nedo-experiments/experiments/003-stitched-laminate/src
PY=$NEDO/.venv/bin/python
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
export PYVISTA_OFF_SCREEN=true
cd "$NEDO"

# ---- Q1: matched static-hold comparison (learned vs GD-only vs hybrid) ----
if [ ! -e "$EXP/results/hold-compare/hold_compare.json" ]; then
  echo "=== Q1 hold-compare ==="
  "$PY" "$EXP/src/run_hold_compare.py" \
    --config "$EXP/configs/hold-compare.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" \
    --output "$EXP/results/hold-compare" \
    --settle 5.0 --hold 5.0 --gd-full \
    > "$EXP/results/hold-compare.log" 2>&1
  echo "exit=$? $(tail -c 200 "$EXP/results/hold-compare.log" | tr '\n' ' ')"
else
  echo "SKIP hold-compare (exists)"
fi

# ---- Q2: bending sweep (reuses 003's runner unchanged; bend-0.0005 doubles as
#          the cuda-graph learned reference reproduction of 003's delamination) ----
for ke in 5e-05 0.0005 0.0016 0.005 0.016 0.05 0.16 0.5; do
  case="bend-$ke" out="$EXP/results/bend-$ke"
  if [ -e "$out/result.json" ]; then echo "SKIP $case (exists)"; continue; fi
  rm -rf "$out"
  echo "=== ROLLOUT $case ==="
  "$PY" "$SRC003/run_laminate.py" --config "$EXP/configs/$case.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" \
    > "$EXP/results/$case.log" 2>&1
  echo "exit=$? $(tail -c 200 "$EXP/results/$case.log" | tr '\n' ' ')"
done
echo DONE

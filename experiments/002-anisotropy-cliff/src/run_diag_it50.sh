#!/bin/bash
set -uo pipefail
NEDO=/home/sunkencity999/builds/nedo
EXP=/home/sunkencity999/projects/nedo-experiments/experiments/002-anisotropy-cliff
SRC001=/home/sunkencity999/projects/nedo-experiments/experiments/001-orthotropic-ply/src
export CUDA_VISIBLE_DEVICES=GPU-549da9d1-4ac0-e1ee-91aa-346634d236cd
cd "$NEDO"
for case in ratio-100-it50 ratio-1000-it50; do
  out="$EXP/results/$case"
  [ -e "$out/result.json" ] && continue
  rm -rf "$out"
  "$NEDO/.venv/bin/python" "$SRC001/run_sheet.py" --config "$EXP/configs/$case.yaml" \
    --weights "$NEDO/checkpoints/2026-12-05.pt" --output "$out" > "$EXP/results/$case.log" 2>&1
  echo "$case exit=$?"
done
echo DONE

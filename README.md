# nedo-experiments

Experiment series testing **NeDO (Neural Descent Optimizer)** — a learned graph-network
optimizer for incremental-potential (implicit) simulation — as a **generic FEM accelerator
for structural / composite-material simulation**, beyond the cloth domain it was trained on.

- Upstream repo: https://github.com/zhojyu/nedo (local clone: `~/builds/nedo`, commit `50b39c7`)
- Paper: https://zhoujingyu.com/nedo.pdf (Zhou, Zhou, Cao, Macklin, Chen)

## Why

NeDO trains a small graph network (once, on cloth drape data, ~49 min on a 4090) that maps
per-vertex energy gradients to descent updates, replacing Newton/VBD iterations in an
incremental-potential time stepper. The authors show it transfers zero-shot to energy types
never seen in training (volumetric Stable Neo-Hookean tets, stitching springs). If that
generalization holds for *structural* energies — orthotropic laminates, high stiffness
ratios, ply interfaces — a single pretrained checkpoint becomes a drop-in real-time solver
for a useful slice of composite simulation. These experiments probe where that holds and
where it breaks.

## Hardware / environment

- Devbox2, NVIDIA GeForce RTX 5090 (sm_120, 32 GB) — all runs pinned to this GPU via
  `CUDA_VISIBLE_DEVICES=<5090 UUID>`; the resident RTX 6000 Pro Blackwell is never touched.
- venv at `~/builds/nedo/.venv`: Python 3.12, torch 2.15.0+cu132, warp-lang 1.18.0,
  pyvista 0.49.3 (headless, `PYVISTA_OFF_SCREEN=true`).
- Pretrained checkpoints shipped in-repo: `checkpoints/2026-12-05.pt` (used throughout),
  `2026-12-08.pt`. **No retraining anywhere in this series** — that's the point.

## Index

See [EXPERIMENTS.md](EXPERIMENTS.md) for the full index with status and verdicts.

| dir | experiment |
|---|---|
| `experiments/000-baseline/` | Reproduction of paper benchmarks (two-layers, teapot-flat) |
| `experiments/001-orthotropic-ply/` | Unseen orthotropic St. Venant–Kirchhoff composite-ply membrane |

# NeDO — Local Proof-of-Life Benchmark Report

**Date:** 2026-12-11 · **Host:** Devbox2 · **GPU:** NVIDIA GeForce RTX 5090 (sm_120, 32 GB)

## What was cloned

- Repo: https://github.com/zhojyu/nedo (exact URL worked — official standalone release by Zhou, Zhou, Cao, Macklin, Chen)
- Commit: `50b39c715a5ccbe2599a58eaea6a425e58de780c` (2026-12-10, "Merge pull request #13 from Nuuuuk/keep-warp-graph")
- Pretrained checkpoints ship in-repo (`checkpoints/2026-12-05.pt`, `2026-12-08.pt`) — no training needed for proof of life.
- Example scenes: `nedo-examples.zip` (295 MB) downloaded from the README's Dropbox link, unpacked as sibling dir `/home/sunkencity999/builds/nedo-examples/`.

## Environment

- Isolated venv at `/home/sunkencity999/builds/nedo/.venv` (Python 3.12.3). Nothing system-wide.
- torch **2.15.0+cu132** (pulled via `--extra-index-url https://download.pytorch.org/whl/cu128`; resolver landed on the CUDA-13.2 build — sm_120 fully supported, verified with a GPU matmul)
- warp-lang **1.18.0+cu12** (official NVIDIA release wheel pinned by the repo's `environment.yml`)
- numpy 2.5.5, scipy 1.18.1, trimesh 5.2.4, pyvista 0.49.3 + imageio-ffmpeg (headless rendering)
- GPU discipline: `CUDA_VISIBLE_DEVICES=GPU-549da9d1-…` (the 5090's UUID — index-proof). The Blackwell RTX 6000 Pro and all llama/vision/comfy/vLLM services were untouched. Heavy steps ran under `systemd-run --user -p Nice=10 -p Slice=modelbuild.slice -p IOSchedulingClass=idle`.
- **Caveat:** the 5090 was *shared* during the runs — a llama-server test instance held 25.8 GB of its VRAM throughout. NeDO inference fit in the remaining ~6 GB and the numbers below were achieved under that co-residency.

## What ran

### 1. `two-layers` — the paper's headline scene (stairs climb, yellow dress + blue overshirt, 23,059 cloth verts / 45,411 faces, 5 solver iters/step, dt = 1/300 s)

- `infer.py --config examples/configs/two-layers.yaml --weights checkpoints/2026-12-05.pt`
- **Result: `status: complete`, 4,040 steps (13.47 s of sim) in 12.63 s wall — faster than real-time including Warp JIT warmup.**

| Metric | This run (RTX 5090, shared GPU) | Paper claim (RTX 4090) |
|---|---|---|
| ms / solver iteration (steady-state, 2nd half) | **0.328 ms** | 0.37 ms |
| Steady-state steps/s | 609.9 (1.64 ms/step) | — |
| Equivalent 60 Hz FPS, steady-state | **122 FPS** | 65 FPS |
| Equivalent 60 Hz FPS, whole run incl. warmup | 64 FPS | — |
| `bad_edge_fraction` (max over run) | 0.0 | — |
| final `edge_p99` stretch ratio | 1.266 | — |

The 5090 beats the 4090 paper numbers at steady state (~1.9× FPS), consistent with the generational bump. Warp module JIT compilation (~2–3 s of one-time cost) is the gap between the 64 FPS whole-run figure and the 122 FPS steady figure.

- Headless render worked via pyvista off-screen (`PYVISTA_OFF_SCREEN=true`, no display): `outputs/two-layers/rollout.mp4` (405 frames, 1080×1080 @ 30 fps). Sample PNGs extracted to `outputs/two-layers/frames/frame_00{1..5}.png` — visually verified: correct two-layer garment drape on the SMPL body, no explosions or interpenetration artifacts.

### 2. `teapot-flat` — volumetric elasticity, an energy type **unseen during training**

- Recovers a volumetric (tet-mesh) teapot from a completely flattened plane using only the learned optimizer + tet elasticity energy.
- **Result: `complete`, 480 steps in 2.23 s. Final `tet_elasticity` residual 6.1e-08, edge ratios 1.0000 — rest shape fully recovered.** This is the generalization claim (train on cloth membranes, deploy on volumetric FEM energies) reproducing locally.

## Limitations hit

- None fatal. Notes:
  - Dropbox folder link delivers a nested zip (zip-inside-zip) — needs double extraction.
  - pip resolved torch to the cu132 build rather than literal cu128; harmless (sm_120 is the target either way) but worth knowing if reproducing with strict pins.
  - Triton 3.9 emits an FP-fusion deprecation warning; cosmetic.
  - FPS comparability: paper's "65 FPS" assumes a 60 Hz frame = 5 substeps at dt=1/300 with 5 iterations — same config as `two-layers.yaml`, so the comparison above is apples-to-apples.
  - Training from scratch was **not** run (checkpoints ship in-repo; dataset requires SMPL registration + ~GBs from Google Drive). `train.py` + `train.yaml` are present if wanted; paper claims 48 min 47 s on a 4090.

## Next experiments (structural / material simulation)

1. **Composite-ply membrane energies.** NeDO's energy modules (`nedo/energy/`) are pluggable Warp kernels; the teapot result shows the learned optimizer descends *unseen* energies. Write an orthotropic St.Venant–Kirchhoff membrane (fiber-angle-dependent stiffness, e.g. [0/90] vs [±45] layups) and test whether the pretrained optimizer converges without retraining — that's the cheapest possible test of "learned solver as generic FEM accelerator."
2. **Mass/stiffness-ratio stress test for laminates.** The repo already ships `beam-mass-ratio` (100:1 mass) and `beam-stiffness-ratio` (100:1 stiffness) scenes — run these, then push to 1000:1+ to map where the learned optimizer's conditioning advantage over vanilla gradient descent breaks down. Directly relevant to stiff composite plies bonded to soft matrix layers.
3. **Stitching energy as ply-interface model.** The `rumba`/`kick` scenes use a stitching energy unseen in training. Repurpose it as a cohesive-zone-like inter-ply bond (stiff penalty springs between layer meshes) and measure whether two bonded "plies" behave as a thicker effective laminate — a step toward delamination modeling inside NeDO's real-time loop.

## Artifacts

- `infer-two-layers.log`, `infer-teapot.log`, `render.log` (this dir)
- `outputs/two-layers/{result.json, metrics.jsonl, rollout.npz, rollout.mp4, frames/*.png}`
- `outputs/teapot-flat/{result.json, metrics.jsonl, rollout.npz}`

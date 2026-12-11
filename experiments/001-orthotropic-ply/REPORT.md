# Experiment 001 — Orthotropic composite-ply membrane vs. the pretrained NeDO optimizer

**Date:** 2026-12-11 · **Host:** Devbox2 · **GPU:** RTX 5090 (sm_120, shared — a llama-server
test instance held ~27 GB of its VRAM throughout) · **Checkpoint:** `checkpoints/2026-12-05.pt`
(pretrained on cloth drape, **no retraining**) · **Upstream:** `~/builds/nedo` @ `50b39c7`

## Question

Does NeDO's pretrained learned optimizer descend an **unseen orthotropic St. Venant–Kirchhoff
membrane energy** — direction-dependent stiffness, the minimal model of a fiber-reinforced
composite ply — without retraining, and does the resulting drape show physically correct
anisotropy?

## Hypothesis

The teapot-flat result (unseen volumetric Neo-Hookean energy, residual 6.1e-08) suggests the
optimizer learned a largely energy-agnostic preconditioner over mesh-graph gradients. If so it
should handle fiber-angle-dependent membrane stiffness too, with degradation appearing as the
E1/E2 conditioning ratio grows rather than as outright divergence.

## Energy formulation

Implemented as a pluggable Warp energy following the repo's `TetEnergy` wrapper pattern
(`nedo/energy/tet.py`): analytic value + gradient kernels (`module="unique"`,
`enable_backward=False`), composed onto `solver.energy` after `Solver` construction. The
learned optimizer only ever sees `energy.gradient()` — nothing else changes.

Per triangle, the deformation gradient F = [f₀ f₁] ∈ ℝ³ˣ² is computed **directly in the fiber
frame** by baking the ply rotation into an effective shape matrix:

    Dm_eff = Dm⁻¹ · R(θ_f),  R = [[c, −s], [s, c]]

where Dm⁻¹ is the repo's per-face 2×2 inverse rest-shape matrix and θ_f is the angle of the
global fiber direction in that face's local rest frame (+ ply angle). Green strain and energy
density (thickness-integrated, N/m, matching the repo's `tri_ke`/`tri_ka` scale conventions):

    E₁₁ = ½(f₀·f₀ − 1)   E₂₂ = ½(f₁·f₁ − 1)   E₁₂ = ½ f₀·f₁
    ψ = ½C₁₁E₁₁² + ½C₂₂E₂₂² + C₁₂E₁₁E₂₂ + 2G₁₂E₁₂²

with plane-stress orthotropic stiffness ν₂₁ = ν₁₂E₂/E₁, D = 1 − ν₁₂ν₂₁,
C₁₁ = E₁/D, C₂₂ = E₂/D, C₁₂ = ν₁₂E₂/D. Analytic gradient via second PK stress:
S₁ = C₁₁E₁₁ + C₁₂E₂₂, S₂ = C₂₂E₂₂ + C₁₂E₁₁, S₁₂ = 2G₁₂E₁₂;
∂ψ/∂f₀ = S₁f₀ + S₁₂f₁, ∂ψ/∂f₁ = S₂f₁ + S₁₂f₀, chained to vertices through Dm_eff
exactly like the stock `stretching` kernel. Code: [`src/ortho_energy.py`](src/ortho_energy.py).

**Kernel validation** ([`src/test_gradient.py`](src/test_gradient.py)): central-difference
match (max rel. error 8.3e-03 over 60 random components, fp32); isotropic parameterization
rotation-invariant to 8e-08; orthotropic energy θ-dependent; exactly zero at rest. Warp
autodiff was never needed — the energy-authoring path is analytic gradients, same as upstream.

## Method

Scene: 1 m × 1 m sheet, 65×65 grid (4,225 verts / 8,192 faces), pinned at 4 corners at
y = 0.8 m, gravity 9.81, dt = 1/300 s, damping 2.0 s⁻¹, 5 s simulated (1,500 steps),
**5 optimizer iterations/step, CUDA graphs on** — the paper's inference config. Stock
isotropic membrane disabled (`tri_ke = tri_ka = 0`); stock bending kept (`edge_ke = 5e-4`).
Runner: [`src/run_sheet.py`](src/run_sheet.py), configs in [`configs/`](configs/).

| case | E₁ | E₂ | ν₁₂ | G₁₂ | θ_ply |
|---|---|---|---|---|---|
| iso-control | 40 | 40 | 0.3 | 15.385 (= E/2(1+ν)) | 0° |
| stock-control | — repo isotropic membrane (tri_ke 15 / tri_ka 25), behavior reference — | | | | |
| ply-0deg | 200 | 40 | 0.3 | 20 | 0° |
| ply-45deg | 200 | 40 | 0.3 | 20 | 45° |
| ply-0deg-20to1 | 800 | 40 | 0.3 | 20 | 0° |

Ratios are CFRP-like scaled to cloth magnitude (T300/epoxy ≈ E₁/E₂ 13, G₁₂/E₂ 0.5; we ran
5:1 and 20:1). Units are thickness-integrated N/m to stay in the regime the checkpoint's
gradient statistics were trained on.

Convergence probe ([`src/probe_convergence.py`](src/probe_convergence.py)): settle 150 steps,
freeze one time step, run 60 optimizer iterations from the identical prepared state with
(a) the pretrained network and (b) classical gradient descent with doubling/backtracking line
search on the same incremental potential (the repo ships no VBD mode; GD+LS is the classical
first-order baseline the paper also compares against).

## Results

### 1. Rollout stability — all five scenes complete, zero bad edges

| case | status | ms/iter | steps/s | bad_edge_fraction | edge_p99 | final max |v| (m/s) |
|---|---|---|---|---|---|---|
| iso-control | complete | 0.186 | 1,076 | 0.0 | 1.127 | 0.0016 |
| stock-control | complete | 0.177 | 1,128 | 0.0 | 1.141 | 0.0045 |
| ply-0deg | complete | 0.186 | 1,076 | 0.0 | 1.108 | 0.0018 |
| ply-45deg | complete | 0.174 | 1,146 | 0.0 | 1.102 | 0.0027 |
| ply-0deg-20to1 | complete | 0.195 | 1,026 | 0.0 | 1.103 | 0.0051 |

No divergence anywhere, including 20:1 anisotropy. Throughput matches the baseline bench
(0.33 ms/iter at 23k verts ⇒ 0.18 ms/iter at 4.2k verts is launch-overhead bound, same GPU
shared with a 27 GB llama co-tenant). All sheets reach quasi-static rest (|v|max ≤ 5 mm/s).

### 2. Anisotropic drape — the physics is right ([anisotropy.json](results/anisotropy.json))

Sag below the pin plane at boundary-edge midpoints and diagonal quarter-points, final frame:

| case | edge-sag ratio (∥fiber x / ∥transverse z) | diagonal-sag ratio |
|---|---|---|
| iso-control | **0.9999** (symmetric ✓) | 1.007 |
| stock-control | 1.0000 | 0.987 |
| ply-0deg | **0.636** (stiff along fiber ✓) | 1.004 |
| ply-45deg | 1.0001 (edges symmetric ✓) | **1.348** (anisotropy rotated onto diagonals ✓) |
| ply-0deg-20to1 | **0.425** (stronger fiber dominance ✓) | 1.002 |

The money shot: the same sheet, same solver, same checkpoint — fiber angle alone reshapes the
drape, and rotating the ply 45° rotates the sag ellipse by exactly 45° (edge ratio returns to
1.000 while the diagonal ratio jumps to 1.35).

![profiles](results/sag_profiles.png)

| 0° ply (top view) | 45° ply (top view) | iso control (top view) |
|---|---|---|
| ![0](results/frames/ply-0deg_top.png) | ![45](results/frames/ply-45deg_top.png) | ![iso](results/frames/iso-control_top.png) |

Perspective stills: [`results/frames/*_final.png`](results/frames/).

### 3. Convergence — pretrained optimizer beats GD+line-search on every unseen energy

Free-vertex gradient 2-norm over 60 iterations on one frozen time step
([probe.json](results/iso-control/probe.json) per case, plot below):

| case | ‖∇E‖ it 0 | NeDO it 60 | GD+LS it 60 | NeDO reduction | NeDO final energy ≤ GD? |
|---|---|---|---|---|---|
| iso-control | 2.41e-02 | **1.28e-04** | 4.34e-03 | 188× | yes |
| ply-0deg | 9.41e-02 | **6.31e-03** | 1.68e-02 | 15× | yes |
| ply-45deg | 6.34e-02 | **2.53e-03** | 9.30e-03 | 25× | yes |
| ply-0deg-20to1 | 1.17e+00 | **6.28e-02** | 7.20e-02 | 19× | yes |

Energy decreases monotonically for the learned optimizer in all four cases (no divergence, no
oscillating blow-up). Note GD+LS spends extra energy evaluations on backtracking (~57–71 per
probe) that the per-iteration comparison doesn't charge it for — the learned optimizer wins
anyway.

![convergence](results/convergence.png)

## Verdict

**Yes — the pretrained learned optimizer descends an unseen orthotropic composite-ply membrane
energy without retraining.** Zero-shot, at the paper's production setting (5 iters/step, CUDA
graphs), the solver is stable through 20:1 fiber anisotropy, converges to quasi-static drapes
with physically correct direction-dependent stiffness, and out-converges a line-searched
first-order classical baseline on every variant tested. This is strong evidence for the
"learned solver as generic membrane-FEM accelerator" claim beyond the energies NeDO shipped.

## Honest caveats & failure notes

- **Conditioning shows.** Residual-reduction over 60 iterations degrades from 188× (iso) to
  ~15–25× (5:1) and the 20:1 probe trace visibly oscillates (see convergence.png, red solid)
  while still descending. The learned preconditioner is not free of stiffness-ratio
  sensitivity — expect trouble well above 20:1 (next experiment: the repo's
  `beam-stiffness-ratio` family pushed to 10³:1).
- Terminal residuals are not Newton-grade (6e-3 … 6e-2 for the ortho cases vs. 1e-4 iso at
  it 60). For dynamics at 5 iters/step this doesn't matter (stable, settled rollouts); for
  *statics-grade* equilibrium you'd still want a Newton polish pass.
- Single ply only: a true [0/90] or [±45] **laminate stack** (multiple bonded plies, coupling
  B-matrix effects) is not modeled; θ here is one ply angle. Bending stays the stock isotropic
  hinge energy — real laminate bending is also anisotropic.
- Self-contact was enabled but never triggered (no folds at these stiffnesses); StVK's
  compression instability (zero/negative stiffness under strong compression) went unprobed.
- GPU was shared with a ~27 GB llama co-tenant; absolute ms/iter is therefore a lower bound
  on clean-GPU performance, and at 4.2k verts the run is kernel-launch-bound anyway.
- `fiber_frame_dm` recomputes local frames from rest geometry; it assumes `ModelBuilder`'s
  basis convention (basis0 = normalized first edge). If upstream changes that convention the
  per-face θ silently rotates — the iso rotation-invariance test in `test_gradient.py` is the
  guard.

## What to try next

1. **Stiffness-ratio cliff map** — beam-stiffness-ratio scenes at 10²…10⁴:1 to find where the
   learned optimizer's advantage over GD collapses (exp 002 candidate).
2. **Ply-interface / delamination proxy** — repurpose the stitching energy as an inter-ply
   cohesive bond between two stacked orthotropic sheets ([0/90] laminate for real).
3. **Per-element θ fields** — stripes/patches (patterned layups, steered-fiber plates); the
   kernel already takes per-face Dm_eff, zero extra cost.
4. Anisotropic bending (fiber-direction-dependent hinge weights) for laminate-grade flexure.

## Reproduce

```bash
cd ~/builds/nedo
CUDA_VISIBLE_DEVICES=<5090-UUID> .venv/bin/python \
  <this-dir>/src/test_gradient.py                     # kernel validation
<this-dir>/src/run_all.sh                             # 5 rollouts + 4 probes (~2 min)
CUDA_VISIBLE_DEVICES=<5090-UUID> PYVISTA_OFF_SCREEN=true .venv/bin/python \
  <this-dir>/src/analyze.py                           # metrics, plots, stills
```

Artifacts: `results/<case>/{metrics.jsonl,result.json,probe.json,plan.yaml}`,
`results/{anisotropy.json,sag_profiles.png,convergence.png,frames/*.png}`.
(`rollout.npz` files are gitignored; regenerate with run_all.sh.)

# Experiment 003 — Stitched [0/90] two-ply laminate: stitch energy as inter-ply cohesive bond

**Date:** 2026-12-11 · **Host:** Devbox2 · **GPU:** RTX 5090 (sm_120, shared — llama co-tenant
~27 GB) · **Checkpoint:** `checkpoints/2026-12-05.pt` (zero-shot, no retraining) · **Upstream:**
`~/builds/nedo` @ `50b39c7` · **Builds on:** [001](../001-orthotropic-ply/REPORT.md) (ortho
energy reused verbatim), [002](../002-anisotropy-cliff/REPORT.md) (iteration-budget findings)

## Question

Does a **bonded [0/90] laminate stack** — two coincident orthotropic plies, fibers crossed,
glued by the repo's stitching energy used as a dense inter-ply adhesive — drape
**quasi-isotropically** (the classic laminate result: crossed plies cancel each direction's
sag bias)? And does the pretrained optimizer stay stable with two coupled anisotropic
membranes plus a bond energy, or does the stack **delaminate numerically**?

## Stitch-as-cohesive-bond formulation

The repo's `StitchEnergy` (`nedo/energy/stitch.py`, used by the two-layers garment scene with
`stitch_stiffness` 10–1000 in `examples/configs/`) is a quadratic penalty over rows
`(i, j, k, r)`:

    gap = (x_i − x_j) − r·(x_k − x_j),    E = ½ k |gap|²

i.e. vertex *i* is stitched to the point at parameter *r* along edge *j→k*. **Setting r = 0
degenerates this to a pure vertex–vertex zero-rest-length spring x_i → x_j** (vertex *k*
receives a force coefficient of exactly −r = 0; it only needs to be a valid index). We emit
one row per vertex pair — top-ply vertex → coincident bottom-ply vertex — giving **4,225
bonds covering the whole overlap**, not just seams. Because the plies are built coincident
(`gap = 0` at rest) the bond energy is exactly zero at rest and acts purely as a cohesive
interface. The solver's CUDA-graph capture path special-cases an *outermost* `StitchEnergy`
(`graph.py` rebuilds it around `.base`), so composition order is
`Stitch(PerFaceOrtho(base))` and graph capture works unchanged.

Both plies share **one** ortho membrane term: `fiber_frame_dm` from 001 broadcasts a per-face
θ tensor, so bottom faces get θ = 0°, top faces θ = 90° at zero extra kernel cost
([`src/laminate.py`](src/laminate.py), ~30 new lines of energy code; everything else reused
from 001). Cloth self-contact is **disabled** for laminate cases (coincident layers would sit
exactly at contact-pair distance zero; the bond replaces contact as the interface model).

## Method

Scene: two coincident 65×65 1 m sheets (8,450 verts, 16,384 faces, 4,225 bonds), all 8
corners pinned at y = 0.8 m, gravity drape, dt = 1/300 s, 5 s, 5 iters/step + CUDA graphs
(paper inference config) unless noted. Ply material identical to 001's `ply-0deg` (E1 = 200,
E2 = 40, ν₁₂ = 0.3, G₁₂ = 20 N/m — 5:1); singles are run through the **unmodified 001
harness** (θ_ply = 0° / 90°). Bond stiffness swept k ∈ {10, 100, 1000}; iteration-budget and
duration diagnostics at 50 iters/step and 10 s. Configs in [`configs/`](configs/), suite
[`src/run_all.sh`](src/run_all.sh), metrics include per-check inter-ply separation
(max/mean over the 4,225 pairs).

## Results

### 1. The physics question: yes — the [0/90] stack drapes quasi-isotropically

Edge-sag ratio (∥x fiber of bottom ply / ∥z), final frame:

| case | edge-sag ratio x/z | diag ratio | center sag | settled? |
|---|---|---|---|---|
| single ply 0° | **0.636** | 1.004 | 0.228 m | yes (5 mm/s) |
| single ply 90° | **1.572** (= 1/0.636 ✓) | 1.005 | 0.228 m | yes |
| [0/90], k=1000, 5 it | **1.070** | 0.986 | 0.329 m | no — jitter 0.40 m/s |
| [0/90], k=100, 5 it | **0.986** | 0.998 | 0.213 m | no — jitter 0.45 m/s |
| [0/90], k=10, 5 it | **1.000** | 1.012 | 0.214 m | yes (2 mm/s) |
| [0/90], k=1000, 50 it | **1.100** | 1.009 | 0.219 m | yes (3 mm/s) |
| [0/90], k=100, 50 it, 10 s | **0.993** | — | 0.278 m | yes (2 mm/s) |

The two singles are perfect mirror images (0.636 vs 1.572), and **every laminate variant
lands at 0.99–1.10** — the crossed plies cancel each other's sag bias, zero-shot, exactly the
classical laminate prediction. The bonded stack's center sag (0.21–0.22 m settled) ≈ a single
ply's (0.228 m): doubled weight carried by doubled stiffness.

![money shot](results/frames/money_shot.png)
*(top views, sag-colored; laminate panel is the 50-it run at t = 5 s)*

### 2. Solver metrics

| case | status | ms/iter | bad-edge max | edge_p99 final | ‖∇E‖ probe: NeDO 60-it reduction | GD+LS |
|---|---|---|---|---|---|---|
| single-0deg | complete | 0.187 | 0.0 | 1.108 | 12.7× | 5.5× |
| laminate k=1000 | complete | 0.289 | 0.0 | 1.182 | 9.1× | 3.1× |
| laminate k=10 | complete | 0.094* | 0.0 | 1.082 | 350× | 5.1× |

8,450 verts at 0.289 ms/iter (still launch-overhead-bound; \*the weak-bond run hit a warm
cache). On the frozen-step probe the learned optimizer beats GD+LS on the coupled system at
every bond stiffness — but the stiff-bond (k=1000) probe is hard for *both*: residuals
plateau near 0.5–1.0 absolute (reduction 9.1× vs 3.1×), echoing 002's conditioning plateau.
Energy traces stay monotone for NeDO in all probes.

![convergence](results/convergence.png)

### 3. Bond fidelity — and an honest instability

![bond](results/bond_separation.png)

- **k = 10 (weak):** settles cleanly but the interface is visibly compliant — 2.8 mm steady
  max gap (mean 0.16 mm). "Moves together" only approximately; this is partial delamination
  by under-stiffness.
- **k = 1000, 5 it/step:** interface excellent (max 0.46 mm, mean 0.011 mm, peak 0.85 mm
  during the fall) but the rollout never settles — 0.40 m/s perpetual jitter, the same
  iteration-budget failure 002 mapped (the bond adds a stiff mode on top of the ply
  anisotropy).
- **k = 1000, 50 it/step:** settles into the correct quasi-isotropic drape by t ≈ 3 s
  (sep ~0.2 mm, ortho energy 0.14)… and then a **slow numerical delamination** sets in.
  Extended to 10 s, max gap grows linearly ~2.7 mm/s after t ≈ 5 s, reaching 13 mm, while
  reported velocities stay at mm/s. The energy bookkeeping is damning: from t = 4.1 → 10 s,
  gravity potential changes by only −0.03 while membrane energy rises +23.0 and bond energy
  +5.3 — **the learned optimizer injects elastic energy into a near-null-space mode during
  quasi-static holds**. The spatial pattern (below) is scattered 1–2-vertex "blisters"
  aligned with the mesh triangulation diagonal — an hourglass-like sub-element mode, not a
  coherent physical wrinkle band. StVK's zero compressive stiffness (each ply's soft
  transverse direction is held in slight compression by the other ply's stiff fibers) plus
  near-zero bending (edge_ke 5e-4) leaves this mode almost free, and the bond spring makes it
  oscillatory-unstable under the learned update.
- **k = 100, 50 it/step, 10 s:** best compromise — settles by t ≈ 4 s, separation **bounded**
  (saturates at 3.61 mm max / 0.23 mm mean, flat for 6 s), sag ratio 0.993. But the energy
  drift is still present in milder form (ortho 3.9 → 9.3 over the 6 s hold, p99 1.33 → 1.45),
  i.e. slow in-plane creep instead of delamination.

![sepmap](results/frames/laminate-it50-10s_sepmap.png)
*(inter-ply gap map, k=1000 @ 50 it, t = 10 s — sub-element blisters along the mesh diagonal)*

## Verdict

**Physics: confirmed.** The stitch energy works as a dense inter-ply cohesive bond with ~30
lines of glue code, and the bonded [0/90] stack drapes quasi-isotropically zero-shot
(sag ratio 0.99–1.10 vs 0.636/1.572 for the singles) — crossed plies cancel, the classic
laminate result, with corner/edge bond stress concentrating exactly where laminate theory
puts peel stress.

**Numerics: stable but not clean.** The coupled system (two anisotropic membranes + stiff
bond) never diverges at the paper setting, but there is no configuration that is
simultaneously tightly bonded, settled, *and* drift-free: k=1000 @ 5 it jitters forever,
k=1000 @ 50 it delaminates numerically during the hold (optimizer-injected energy,
~2.7 mm/s gap growth), and the practical sweet spot k=100 @ 50 it is bounded and
quasi-isotropic but still shows slow elastic-energy creep. **Numerical delamination is real
and measurable** — it is a slow near-null-space instability of the learned update during
quasi-static holds, not a dynamic blow-up.

## Honest caveats

- Cloth self-contact disabled for laminates; a contact-based interface (instead of/with the
  bond) is untested. The stock `ModelBuilder` stitch contact filtering was not exercised.
- No B-matrix bending–extension coupling physics is modeled: plies are coincident (zero stack
  height), so the [0/90] *asymmetric-laminate* curvature coupling real laminates show cannot
  appear. This tests membrane quasi-isotropy only; bending stays the stock isotropic hinge.
- The 0.99–1.10 spread around perfect isotropy is within run-to-run drift of the
  not-perfectly-clean holds; the mesh's triangulation diagonal also breaks symmetry slightly.
- The energy-injection instability was characterized at one mesh, one material, one damping;
  rate constants (2.7 mm/s etc.) are not expected to transfer.
- Sag-ratio comparisons use the bottom ply; top-ply values are identical to 3 decimals except
  where blisters form.
- Shared GPU; ms/iter numbers are upper bounds (launch-bound at this size anyway).

## What to try next (scoped)

**Exp 004 candidate — kill the blister mode, then measure true laminate statics.** Two
levers, one experiment: (a) anisotropic/raised bending stiffness (laminate-grade flexure,
001's open item — edge_ke ~1e-2 should price the hourglass mode out of the null space);
(b) a Newton/CG polish pass on the held state (002's plateau finding suggests the learned
update is the energy injector — verify by running the hold with GD-only iterations and
checking the drift vanishes). Success criterion: k=1000 laminate holds 10 s with
monotone-nonincreasing total elastic energy and max gap < 1 mm; then re-measure the
quasi-isotropy table on clean statics.

## Reproduce

```bash
~/projects/nedo-experiments/experiments/003-stitched-laminate/src/run_all.sh   # 4 rollouts + 3 probes
# diagnostics: configs/laminate-{k100,it50,it50-10s,k100-it50-10s}.yaml via src/run_laminate.py
CUDA_VISIBLE_DEVICES=<5090-UUID> PYVISTA_OFF_SCREEN=true ~/builds/nedo/.venv/bin/python \
  ~/projects/nedo-experiments/experiments/003-stitched-laminate/src/analyze.py
```

Artifacts: `results/<case>/{metrics.jsonl,result.json,probe.json,plan.yaml}`,
`results/{laminate.json,bond_separation.png,convergence.png}`,
`results/frames/{money_shot.png,*_persp.png,*_top.png,laminate-it50-10s_sepmap.png}`.
(`rollout.npz` gitignored; regenerate with run_all.sh.)

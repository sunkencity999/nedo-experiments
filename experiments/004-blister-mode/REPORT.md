# Experiment 004 — The blister mode: proving the learned optimizer is the injector, and pricing it out with bending

**Date:** 2026-12-11 · **Host:** Devbox2 · **GPU:** RTX 5090 (sm_120, shared — llama co-tenant
~27 GB) · **Checkpoint:** `checkpoints/2026-12-05.pt` (zero-shot, no retraining) · **Upstream:**
`~/builds/nedo` @ `50b39c7` · **Builds on:** [003](../003-stitched-laminate/REPORT.md)
(delaminating config + scene/bond code reused verbatim), [002](../002-anisotropy-cliff/REPORT.md)
(GD+LS probe pattern), [001](../001-orthotropic-ply/REPORT.md) (ortho energy, sag metrics)

## Questions

003 found that the stitched [0/90] laminate at stiff bond (k = 1000, 50 it/step) suffers
**slow numerical delamination during static holds** (~2.7 mm/s max-gap growth), with energy
bookkeeping suggesting the learned optimizer injects elastic energy into a sub-element
"blister" mode. Two coupled questions:

- **Q1 — Is the learned update the injector?** Run matched static holds from one identical
  settled state: learned optimizer vs GD+line-search ONLY, on the *same* incremental
  potential, iteration-fair and wall-clock-fair. If GD holds flat where learned grows the
  gap, the claim is proven; if GD drifts too, it's a discretization/energy problem.
- **Q2 — Can bending stiffness price out the blister?** The blister is a sub-element
  (hourglass-like) buckling mode; the stock hinge bending (`edge_ke` = 5e-4,
  E = ½·edge_ke·rest_len·angle²) leaves it nearly free. Sweep `edge_ke` over 4 decades on
  the delaminating config and find whether any value kills the gap growth **without**
  destroying the quasi-isotropic drape 003 confirmed.

## Method

Scene identical to 003's worst case: two coincident 65×65 1 m plies (8,450 verts, 4,225
r=0 stitch bonds), [0/90] ortho membrane (E1=200, E2=40, ν₁₂=0.3, G₁₂=20 N/m), bond
k = 1000, 50 it/step, dt = 1/300, contact off. Code: 003's `laminate.py`/`run_laminate.py`
reused unchanged; new here is [`src/run_hold_compare.py`](src/run_hold_compare.py).

**Q1 protocol** (`cuda_graph: false` so every branch shares one host code path): settle 5 s
with the learned optimizer → snapshot → branch 5 s holds from the *identical* state:

- **A `learned-hold`** — learned optimizer, 50 it/step (003 behavior);
- **B `gd-hold`** — GD + backtracking line search only, 50 it/step (**iteration-fair**),
  candidate initialized by the same `solver.prepare` inertial prediction, pinned rows
  zeroed, α warm-started across steps;
- **C `gd-hold-wc`** — GD-only at 15 it/step (**wall-clock-fair**: measured GD iteration
  costs 0.85 ms vs learned 0.25 ms, so 15 GD it ≈ 13.1 ms ≈ one 12.5 ms learned step);
- **D `gd-full`** — GD-only from rest for the whole 10 s (no learned update anywhere).

**Q2:** `edge_ke` ∈ {5e-5, **5e-4 (stock)**, 1.6e-3, 5e-3, 1.6e-2, 5e-2, 1.6e-1, 5e-1},
10 s rollouts at the paper cuda-graph path; per case: max-gap growth rate (linear fit over
t ∈ [6, 10] s), max/final gap, sag ratio (001's metric), settling, ms/iter. The stock-value
run doubles as the cuda-graph reproduction of 003's delamination. Bonus (k=1000 + best
bending = tight drift-free stack?) is answered directly by the sweep, which runs at k=1000.

## Results

### Q1 — Proven: the learned update is the injector

![q1](results/q1_hold_compare.png)

| branch | it/step | ms/step | gap: 5 s → 10 s [mm] | growth fit [mm/s] | Δortho | Δstitch | Δgravity |
|---|---|---|---|---|---|---|---|
| learned-hold | 50 | 12.5 | 4.21 → **15.20** | **+2.199** | **+5.42** | **+0.57** | −0.03 |
| gd-hold (iteration-fair) | 50 | 42.6 | 4.21 → **0.21** | −0.001 | −0.04 | −0.0001 | +0.02 |
| gd-hold-wc (wall-clock-fair) | 15 | 13.1 | 4.21 → 0.77 (max 0.80) | +0.003 | +1.41 | +0.002 | −0.38 |
| gd-full (from rest) | 50 | 42.4 | — (max 0.32 all run) | +0.001 | +0.10 | +0.0001 | −0.05 |

- From the identical settled state (4.21 mm residual blisters), the **learned optimizer
  grows the gap to 15.2 mm** at +2.2 mm/s while reported velocities stay at 2 mm/s
  ("looks settled"). The energy bookkeeping is now a controlled measurement: ortho membrane
  +5.42, bond +0.57, gravity −0.03 — elastic energy appears from nowhere physical. The
  learned update does **negative work against gravity's null space**: it is a feedback loop
  between the network's step proposal and the stiff bond gradient, not a property of the
  energy or discretization.
- **GD+LS from the same state at the same iteration budget doesn't just hold flat — it
  *heals* the blisters** (4.21 → 0.21 mm, elastic terms monotonically down). GD is a
  guaranteed-descent method on the same potential; the blisters are not a minimum, they are
  a structure the learned update actively maintains and deepens.
- Wall-clock-fair GD (15 it) and GD-from-rest also never blister (≤ 0.8 mm). The claim
  survives both fairness framings.
- The cuda-graph reference (sweep's `bend-0.0005`) reproduces 003 exactly: +2.68 mm/s,
  14.8 mm at t=10 (003 measured ~2.7 mm/s). Graph off, onset comes earlier in the settle
  (4.2 mm already at t=5 vs 0.17 mm in 003's graph run at t=5) — same instability,
  trajectory-level differences only.

**Honest flip side:** no GD branch meets 002's settled-velocity criterion — all GD holds
sit in a ~0.26–0.56 m/s velocity limit cycle (median 50 backtracks/step at α ≈ 8e-4; each
`prepare` re-seeds the candidate with the inertial prediction and 50 GD iterations can't
fully pull it back on this stiff potential). And wall-clock-fair GD under-resolves the
drape globally (gravity 2.49 → 2.10 = slow sag creep). So zero-shot there is still no
single method that is simultaneously quiet in velocity *and* non-injecting: **learned =
settled velocities + blister injection; GD = glued interface + residual jitter.** That
dichotomy is the cleanest statement yet of why a hybrid/polish scheme is the right next
step.

### Q2 — Yes: 2–3 decades more bending kills the blister and keeps the drape

![q2](results/q2_bending_sweep.png)

| edge_ke | ×stock | growth [mm/s] | max gap [mm] | final gap [mm] | sag ratio | final max v [m/s] | verdict |
|---|---|---|---|---|---|---|---|
| 5e-5 | 0.1× | +0.000 | 0.40 | 0.18 | 1.003 | 0.172 | no blister but **never settles** (jitter regime) |
| 5e-4 | stock | **+2.682** | **14.81** | 14.81 | 1.168† | 0.003 | 003's delamination, reproduced |
| 1.6e-3 | 3.2× | +1.810 | 6.81 | 6.81 | 1.002 | 0.002 | still delaminating |
| 5e-3 | 10× | −0.113 | 0.81 | 0.80 | 0.991 | 0.012 | bounded, marginal settling |
| 1.6e-2 | 32× | +1.949 | 7.24 | 7.24 | 1.036 | 0.003 | **delaminates again** (marginal band, see below) |
| 5e-2 | 100× | −0.000 | 0.95 | 0.17 | 1.001 | 0.014 | bounded, near-settled |
| 1.6e-1 | 320× | +0.000 | 0.55 | 0.17 | **1.000** | 0.005 | ✅ clean |
| 5e-1 | 1000× | +0.000 | 0.42 | 0.17 | **0.999** | 0.005 | ✅ cleanest |

† sag ratio at stock is corrupted by the 15 mm blisters themselves.

- **A usable operating point exists**: `edge_ke` ≥ ~0.16 (≥ 320× stock) gives max gap
  ≤ 0.55 mm over the whole 10 s, final gap 0.17 mm (mean 0.0023 mm), zero growth, settled
  (5 mm/s), and a **perfect quasi-isotropic sag ratio of 1.000** — bending at this scale
  (flexural length √(0.5/200) ≈ 5 cm ≪ 1 m sheet) suppresses the sub-element mode without
  measurably stiffening the global drape (center sag 0.211 m vs 0.212–0.236 across the
  sweep; 003's settled laminates were 0.21–0.22 m). Solver cost is unchanged (0.0515
  ms/iter across the whole sweep) and stability is clean everywhere (bad-edge fraction 0.0,
  no NaN at any value).
- **The suppression is NOT monotonic.** 10× stock is already bounded, but 32× delaminates
  again at +1.9 mm/s before 100×+ kills it for good. A no-graph hold-compare control at the
  anomalous 1.6e-2 (`results/hold-compare-b016/`) shows the learned hold *bounded* there
  (−0.12 mm/s, gap ≤ 1.4 mm) while the cuda-graph run of the same config delaminated — i.e.
  the middle of the sweep is a **marginal-stability band where injection switches on and
  off with execution-order noise** (graph vs host path, atomics). GD stays flat at 1.6e-2
  in both framings (−0.003 / +0.002 mm/s). Only ≥ 100× stock is robustly outside the band.
- 0.1× stock is a different failure: the gap stays small but the rollout never settles
  (0.17 m/s perpetual jitter) — flatness there is jitter-masked, not an operating point.

### The money shot

![money](results/frames/money_shot.png)

Left: stock bending at t = 10 s — scattered single-vertex blisters (unsigned gap spikes
both above and below the mate ply in the ×20 cross-section), the triangulation-aligned
sub-element mode from 003, now at 14.8 mm. Right: the same config with `edge_ke` = 0.5 —
plies indistinguishable at ×20 exaggeration.

![blister3d](results/frames/blister3d_bend-0.0005.png)
*3D view, top ply displaced by 20× its true gap and colored by gap: the blister field at
its worst (stock bending, k=1000, t=10 s). The suppressed counterpart
(`frames/blister3d_bend-0.5.png`) is a clean drape.*

### Bonus — is bending the missing ingredient that unlocks stiff bonds?

**Yes.** The sweep *is* the bonus probe (it runs at k = 1000): stiff bond + `edge_ke` ≥ 0.16
delivers exactly what 003 couldn't find — simultaneously **tightly bonded** (mean gap
0.0023 mm, max 0.42–0.55 mm transient peak), **settled** (5 mm/s), **drift-free**
(growth +0.0000 mm/s, ortho-energy drift 0.000 over the 4 s hold window), and **quasi-
isotropic** (sag ratio 0.999–1.000). 003's "no configuration is simultaneously tight,
settled, and drift-free" is repealed zero-shot by one material parameter.

## Verdict

- **Q1: PROVEN.** The optimizer-injected-delamination claim is now a controlled result, not
  an inference. Same state, same potential, same budget: learned +2.20 mm/s and +6.0 units
  of elastic energy; GD-only −0.001 mm/s and *decreasing* elastic energy — GD heals what
  the learned update inflates. The blister is a property of the learned update rule
  interacting with a stiff near-null-space mode, full stop.
- **Q2: OPERATING POINT EXISTS.** `edge_ke` ≥ ~0.16 (≥ 320× the series-stock 5e-4, ~2.5
  decades) robustly suppresses the blister at zero cost to drape fidelity (sag ratio
  1.000), stability, or speed — with the honest caveat that the approach band (10–32×) is
  marginal and noise-sensitive, so "just raise bending a little" is NOT safe; raise it a
  lot.

## Honest caveats

- GD branches never meet the 5 mm/s settled-velocity bar — they live in a 0.3–0.6 m/s
  limit cycle (α ≈ 8e-4, ~1 backtrack/iteration). "GD holds flat" means interface and
  energy, not statics-grade convergence. The Q1 verdict rests on the energy bookkeeping and
  gap, which are unambiguous.
- Wall-clock-fair GD (15 it) shows global sag creep (gravity 2.49 → 2.10 over 5 s): at
  matched wall-clock GD is honest but under-converged. Iteration-fair GD costs 3.4× the
  wall-clock of the learned step.
- The 1.6e-2 delamination/no-delamination split between cuda-graph and host paths is
  reported as observed; we did not bisect which execution difference (reduction order,
  graph-resident state, atomics) flips it.
- Learned no-graph settle blisters earlier than 003's graph run (4.2 mm vs 0.17 mm at
  t = 5 s); rate constants are trajectory-sensitive. Growth-rate numbers are config-local
  (one mesh, one material, one damping), per 003's caveat.
- Bending here is the stock isotropic hinge; real laminate flexure (anisotropic D-matrix,
  ply-stack coupling) is not modeled. `edge_ke` = 0.16–0.5 was chosen for numerics, not
  calibrated to a physical laminate.
- Sweep ms/iter (0.0515) is not comparable to 003's 0.289 (batched resident cuda graphs
  here vs per-step calls there; shared GPU both times).

## What to try next (scoped)

**Exp 005 candidate — hybrid stepping for statics-grade laminate holds.** Q1 produced a
clean dichotomy: learned = fast transient + quiet velocities + null-space injection; GD =
descent-guaranteed + glued interface + residual jitter. The obvious synthesis, now justified
by data: **learned iterations for the transient, classical polish (GD or a few CG/Newton
steps on the incremental potential) during quasi-static phases**, switching on a cheap
trigger (e.g. elastic-energy rise with ΔPE ≈ 0 over a 0.5 s window, or inertia term below
threshold). Success criterion: k = 1000 at *stock* bending holds 10 s with monotone
non-increasing elastic energy, max gap < 1 mm, and < 2× learned-only wall-clock — i.e. fix
the injection without the bending crutch and without GD's 3.4× cost everywhere.
Alternative/complement: retrain or fine-tune the optimizer with composite energies (ortho
membrane + stitch bonds + stiff bending) in the training distribution, which 001–004 all
point at as the real fix.

## Reproduce

```bash
systemd-run --user --unit=nedo-exp004 --collect -p Nice=10 -p Slice=modelbuild.slice \
  -p IOSchedulingClass=idle \
  /home/sunkencity999/projects/nedo-experiments/experiments/004-blister-mode/src/run_all.sh
# extra control at the anomalous edge_ke=1.6e-2:
#   src/run_hold_compare.py --config configs/hold-compare-b016.yaml --settle 5 --hold 5
CUDA_VISIBLE_DEVICES=<5090-UUID> PYVISTA_OFF_SCREEN=true ~/builds/nedo/.venv/bin/python \
  ~/projects/nedo-experiments/experiments/004-blister-mode/src/analyze.py
```

Artifacts: `results/hold-compare{,-b016}/{metrics-*.jsonl,hold_compare.json}`,
`results/bend-*/{metrics.jsonl,result.json}`, `results/{sweep.json,q1_hold_compare.png,`
`q2_bending_sweep.png}`, `results/frames/{money_shot.png,blister3d_*.png}`.
(`rollout.npz`/`*.npy` gitignored; regenerate with run_all.sh. YAML gotcha: `edge_ke: 5e-05`
parses as a *string* in YAML 1.1 — scientific notation needs the decimal point, `5.0e-05`.)

# Experiment 005 — Hybrid solver: learned transient + classical polish

**Date:** 2026-12-11 · **Host:** Devbox2 · **GPU:** RTX 5090 (sm_120, shared — llama co-tenant
~27 GB) · **Checkpoint:** `checkpoints/2026-12-05.pt` (zero-shot, no retraining) · **Upstream:**
`~/builds/nedo` @ `50b39c7` · **Builds on:** [004](../004-blister-mode/REPORT.md) (laminate hold
machinery + scoping), [003](../003-stitched-laminate/REPORT.md) (scene/bond code),
[002](../002-anisotropy-cliff/REPORT.md) (100:1 settling case), [001](../001-orthotropic-ply/REPORT.md)
(ortho energy, sag metrics)

## Question

004 ended on a clean dichotomy: **learned** = fast transient + quiet velocities + null-space
energy injection (blisters); **GD** = descent-guaranteed + glued interface + a 0.3–0.6 m/s
velocity limit cycle. Neither reaches statics-grade rest zero-shot. Does a **hybrid** —
learned optimizer for the dynamic drape, classical polish on the same incremental potential
from the switched state — deliver statics-grade residuals at interactive total cost?
004's scoped success criterion (adopted here verbatim): **k = 1000 laminate at *stock*
bending (edge_ke 5e-4) holds 10 s with monotone non-increasing elastic energy, max gap
< 1 mm, at < 2× learned-only wall-clock** — fix the injection without the bending crutch.

## Hybrid definition

- **Phase 1 (transient):** pretrained learned optimizer, the scene's standard budget
  (50 it/step laminate, 5 it/step sheets), `cuda_graph: false` so every branch shares one
  host code path. Full state snapshots at candidate switch times — all hybrid branches
  share the *identical* learned prefix (and pay its wall-clock).
- **Phase 2 (polish):** classical minimization of the SAME incremental potential (IP),
  from `solver.prepare`'s candidate, adaptive per step: iterate until free-vertex RMS IP
  residual ≤ `res_tol` or an iteration cap (GD 200, L-BFGS 60). Three polishers:
  - **GD+LS** — 004's gradient descent + backtracking, upgraded to converge-per-step;
  - **L-BFGS** — custom two-loop recursion (m = 8, history rebuilt each step), analytic
    Warp gradients fed manually, steepest-descent fallback. The repo ships no Newton;
    torch autodiff doesn't reach the Warp kernels, so L-BFGS is the best feasible polisher.
  - **quasi-static L-BFGS (`qs`)** — same L-BFGS, but velocity is zeroed before every
    polish step. `prepare` then sets inertial = x, so each step is a **proximal-point
    iteration on the static energy** (elastic + gravity + bond), whose fixed point is true
    static equilibrium. `finish` recomputes velocity as displacement/dt, so the reported
    max |v| still measures progress (and reads exactly 0 at a fixed point).
- **Switch criterion:** fixed switch times swept (1/2/3/5 s); §switch-point below distills
  the rule of thumb.

**Statics-grade definition** (recorded per scene in `summary.json`): free-vertex RMS of the
IP gradient at the accepted candidate — at rest this equals the static force residual
‖∇E_static‖ — with threshold `res_tol = 0.25 × mean free-vertex weight` = **1.16e-4 N RMS**
(all scenes: 0.2 kg/m² × 1 m² / 4225 verts → 4.65e-4 N/vertex), AND max |v| ≤ 5 mm/s
(002's settled bar). 25% (not the 5% we wanted) because of a measured hard floor, next.

### The fp32 wall (found before any suite ran — shaped the whole method)

The IP energy is a Warp fp32 sum (~2.7 J here), ulp ≈ 2–6e-7 J. Energy-comparison line
searches go blind long before statics residuals: plain GD+LS stalls at ~7e-4 N RMS with
"equal" energies; Armijo can *never* certify sufficient decrease (backtracks to α=1.5e-9,
sy = 0, frozen — our first L-BFGS attempt froze exactly this way). Both polishers therefore
use a **plateau-aware acceptance**: accept on fp32-measurable energy decrease, else (within
one ulp) accept on residual decrease ([src/hybrid_steppers.py](src/hybrid_steppers.py)).
Even so, the polish floors at **~9e-5 N RMS ≈ 20% of per-vertex weight** at n = 65
(frozen-step probe, `src/probe_polish.py`) — gradient evaluation noise, method-independent.
**No fp32 method, learned or classical, can certify a static residual much below ~20% of
the per-vertex gravity load on this mesh.** res_tol_frac = 0.05 was unreachable; 0.25 sits
just above the floor. Engineering statics-grade (≪1% load) needs fp64 energy/gradient
accumulation or a Newton solve — neither exists in the repo.

## Scenes & protocol

| scene | config | learned budget | duration | branches |
|---|---|---|---|---|
| laminate (004 worst case) | [0/90], E1/E2=200/40, bond k=1000, **stock** edge_ke 5e-4, contact off | 50 it | 10 s | learned; hybrid-{gd,lbfgs}×switch {1,2,3,5}; gd-full; **qs-lbfgs** @ {2,5} s; floor probe (tol 9.3e-6) |
| sheet-20 (001 hardest stable) | E1/E2=800/40, contact on | 5 it | 6 s | learned; hybrid-{gd,lbfgs}@2s; gd-full |
| sheet-100 (002 settling case) | E1/E2=4000/40 | 5 it (+50 it alt) | 6 s | + learned-full-it50 |
| iso-control | stock tri_ke 15/tri_ka 25 | 5 it | 6 s | learned; hybrid-{gd,lbfgs}@2s; gd-full |

dt = 1/300, damping_rate 2.0, 8,450 verts + 4,225 r=0 bonds (laminate), 4,225 verts
(sheets). Harness: [src/run_hybrid.py](src/run_hybrid.py) (one process per scene; branches
share the learned prefix exactly, 004-style). Wall-clock figures are no-cuda-graph host-path
numbers on the shared 5090.

## Results

![money](results/money_convergence.png)

### The laminate: hybrid at stock bending, 10 s (the 004 success criterion)

| branch | wall-clock (10 s sim) | final static res [N RMS] | final max v [m/s] | gap max/final [mm] | sag | elastic drift (last 4 s) |
|---|---|---|---|---|---|---|
| pure learned (50 it) | **37.4 s** | **2.17** (×18,700 tol) | 0.0026 ✓ | 6.66 / 6.66 ✗ | 1.023 | **+8.41** ✗ |
| pure GD+LS from rest | 432 s | 3.9e-4 | 1.08 ✗ | 0.68 / 0.24 ✓ | 0.894 | +0.090 ✗ |
| hybrid-GD @2 s | 355 s | 6.5e-4 | 1.29 ✗ | 0.32 / 0.23 ✓ | 1.097 | +0.051 ✗ |
| hybrid-L-BFGS @2 s | 128 s | 1.07e-4 ✓ | 0.24 ✗ | 0.18 / 0.176 ✓ | 1.003 | −1.7e-4 ✓ |
| hybrid-L-BFGS @5 s | 92.5 s | 1.05e-4 ✓ | 0.20 ✗ | 0.178 / 0.176 ✓ | 0.998 | −3.4e-4 ✓ |
| **hybrid-qs-L-BFGS @2 s** | **9.5 s** (0.25×) | **1.06e-4 ✓** | **0 (exact fixed point)** | **0.190 / 0.190 ✓** | 0.999 | **0.000 (constant)** ✓ |
| hybrid-qs-L-BFGS @5 s | 23.8 s (0.63×) | 1.11e-4 ✓ | 0 | 0.193 / 0.193 ✓ | 0.974 | 0.000 ✓ |

- **Pure learned fails statics by four orders of magnitude.** Velocity says "settled"
  (2.6 mm/s) while the static residual is 2.17 N RMS (≈3,700× the per-vertex weight, worst
  vertex 49 N) and elastic energy climbs +8.4 over the hold — 004's injection, now measured
  as a residual. Blister amplitude is run-to-run noisy (6.7 / 18.4 / 18.3 mm across this
  suite's three identical-config learned rollouts — atomics/scheduling nondeterminism on
  the host path).
- **Dynamic L-BFGS polish fixes the interface but not the velocity.** Gap pinned at
  0.176–0.204 mm (37× under pure learned, under the 1 mm bar), elastic energy monotone
  non-increasing, sag ratio 1.00, residual at tol — but a **0.1–0.24 m/s velocity limit
  cycle persists** (004's GD disease, lower amplitude). Each `prepare` re-seeds the
  candidate from the inertial prediction; converging the IP to tol each step still leaves
  enough slop to sustain the cycle. Tightening the inner tol 10× to the fp32 floor does
  **not** shrink the cycle (floor probe: 0.06–0.23 m/s) — the cycle is not tol-slop, it is
  the dynamic re-seeding itself. GD as polisher is strictly worse: caps out at 200 it/step,
  v > 1 m/s, 2.8–3.8× the L-BFGS cost.
- **Quasi-static L-BFGS polish is the answer — and it's *cheaper* than learned-only.**
  Zeroing momentum turns the stepper into a proximal map on the static energy; from the
  2 s learned snapshot it reaches an **exact fp32 fixed point** (x stops changing; the IP
  residual then *is* the static residual): res 1.06e-4 N RMS (23% of vertex weight, worst
  vertex 1.3×), gap 0.190 mm max / **2.6 µm mean**, center sag 0.224 m with ratio 0.999
  (true drape — 004's settled band), elastic exactly constant for the rest of the hold.
  Once at the fixed point every step costs one gradient check (0.75 ms/step), so the whole
  10 s rollout took **9.5 s wall-clock vs learned-only's 37.4 s — 0.25×**, demolishing the
  < 2× bar. **004's success criterion is met in full at stock bending** — the injection is
  fixed without the bending crutch: monotone elastic ✓, gap 0.19 mm < 1 mm ✓, cost 0.25× ✓,
  and genuinely at rest (displacement ≡ 0) rather than merely velocity-quiet.

![final3d](results/frames/final3d_learned-full.png)
*Pure learned after the 10 s hold: blister spikes (gap ×20, colored). The hybrid-qs
counterpart (`frames/final3d_hybrid-qs-lbfgs-s2.png`) is a clean drape, gap ≈ 0 everywhere.*

### Switch-point sensitivity

![switch](results/switch_sensitivity.png)

- **Dynamic polish: switch late.** Polish cost is dominated by the noisy early post-switch
  steps; the learned prefix is far cheaper per sim-second than polish. L-BFGS total falls
  monotonically 136 → 92 s as the switch moves 1 → 5 s, with identical final quality
  (gap 0.176 mm, res ≈1.1e-4 at every switch). Nothing blows up when switching as early as
  1 s — "too early" just costs wall-clock, and "too late" costs little because GD/L-BFGS
  heal the blisters the learned phase pumped (004's healing result, reconfirmed).
- **Quasi-static polish: switch early.** It skips the remaining transient entirely, so
  earlier is strictly cheaper (9.5 s @2 s vs 23.8 s @5 s). At 2 s the learned drape shape
  is already formed; the @5 s branch had to polish away the by-then-grown blisters
  (1,577 inner iterations vs **1 total** for @2 s — the 2 s learned state was already
  within tol of equilibrium once momentum was dropped).
- **Rule of thumb:** for a statics endpoint, switch to *quasi-static* polish as soon as the
  drape shape is formed (max |v| falling through a few × 0.1 m/s — here t ≈ 2 s); for
  continuing *dynamics* with a clean interface, switch late and use L-BFGS, never plain GD.

### Sheets: where the hybrid is and isn't worth it

![sheets](results/scene_sheets.png)

| scene | pure learned | best hybrid (lbfgs @2 s) | pure GD | verdict |
|---|---|---|---|---|
| iso-control | res **4.4e-6** (1% weight), v 2.2 mm/s — **statics-certified at t=5 s, 3.1 s wall** | res 1.1e-4, v 0.21 ✗, 15 s | res 1.2e-4, v 0.28 ✗, 62 s | learned alone wins outright |
| sheet-20 | res 3.4e-5 ✓, v 5.8 mm/s (bar is 5), 4.3 s | res 1.1e-4, v 0.12 ✗, 52 s | res 1.2e-4, v 0.21 ✗, 273 s | learned alone ≈ statics; hybrid hurts |
| sheet-100 | 5 it: res 3.2e-2, v 0.56 ✗, 4 s · 50 it: res 1.3e-3, v 0.17 ✗, 26 s | res 2.2e-4 (caps 60 it/step), v 0.24 ✗, 176 s | res 1.8e-2, v 0.45 ✗, 267 s | nobody settles; hybrid best residual but 6.8× the it50 cost |

- **In-distribution (iso), the pretrained optimizer is already a statics solver**: residual
  1% of vertex weight, certified settled, in 3 s of wall-clock. Bolting classical polish
  onto it *injects* the 0.1–0.3 m/s limit cycle. Same story at 20:1 (001's hardest stable
  case): learned lands a hair above the 5 mm/s bar with residual well under tol.
- **At 100:1 the hybrid does NOT rescue 002's settling failure cheaply.** L-BFGS polish
  gets the best residual (2.2e-4, vs 1.3e-3 for 50-it learned) but hits its 60-iteration
  cap every step — the stiff direction (E1 = 4000 N/m) is as hard for first-order classical
  methods as for the learned optimizer, and costs 176 s vs 26 s. (A quasi-static variant
  was not run here; on the laminate evidence it would fix the endpoint but the per-step
  stiffness cost would remain.)

### Cost accounting (shared 5090, no cuda graph, 8,450-vert laminate)

Per inner iteration: learned 0.25 ms · GD 1.05 ms · L-BFGS 2.3–2.5 ms (≈1 gradient +
2–4 plateau-LS energy evals + two-loop torch ops). Iteration-fair the learned optimizer is
untouchable (50 it in 12.5 ms/step); the hybrid wins on *wall-clock-to-quality* only
because the qs polish needs so few total iterations from a good learned warm start
(1–1,577 for the whole 10 s vs learned's 150,000). That asymmetry — **learned iterations
are cheap but plateau far from equilibrium; classical iterations are 10× dearer but
actually converge** — is the entire economic case for the hybrid.

## Verdict (core question)

**Yes, with one precise qualification.** A learned-transient + classical-polish hybrid
delivers residuals at the fp32 statics floor at *less than pure-learned cost* — but only
with the right polish semantics:

1. **Learned → quasi-static L-BFGS** meets every part of 004's success criterion on the
   k=1000 / stock-bending laminate: monotone (exactly constant) elastic energy, gap
   0.19 mm ≪ 1 mm, true zero-displacement rest, static residual at the fp32 floor
   (1.06e-4 N ≈ 23% per-vertex weight), at **0.25×** learned-only wall-clock. The blister
   injection is fixed with no bending crutch and no retraining.
2. **Learned → dynamic L-BFGS** (keep momentum) glues the interface and the energy but
   inherits a 0.1–0.24 m/s velocity limit cycle that no inner tolerance can kill — if the
   application needs ongoing *dynamics* with a clean interface, this is the mode, at ~2.5×
   learned cost; if it needs *rest*, zero the momentum.
3. **GD is not a viable polisher** on these stiff potentials (caps out, 2.8–3.8× L-BFGS
   cost, leaves v > 1 m/s). The polisher quality gap is decisive, not cosmetic.
4. "Statics-grade" has a hard fp32 meaning here: **~20% of per-vertex gravity load is the
   certification floor for any method in this pipeline.** Below it, line searches die and —
   the floor probe's cautionary tale — a dead polish *masquerades as settled* (velocity
   collapses to 1.6 mm/s while the untreated inertial prediction regrows blisters to
   3.95 mm and residual to 0.53 N). Velocity alone is a liar; certify with residual + gap.

## Honest caveats

- The qs fixed point is an fp32 fixed point at res_tol = 25% of per-vertex weight (worst
  vertex ≈ 1.3× its weight, concentrated near pins/bond). True engineering statics (≪1%
  load) requires fp64 accumulation or Newton — out of scope per the brief, and now
  quantified rather than assumed.
- Zeroing momentum in phase 2 changes the problem from dynamics to statics *by design*;
  it is the right semantics for a hold, but it is not a general-purpose stepper. We did not
  test qs switching before the drape shape forms (< 1.5 s); from a mid-fall state the
  proximal iteration could in principle relax into a different basin.
- All wall-clocks are no-cuda-graph host-path numbers on a shared GPU. 004 measured the
  graph path ≈5× faster for the learned stepper (0.0515 vs 0.25 ms/iter); a production
  hybrid would graph-capture phase 1 and shrink the learned prefix cost further (favoring
  the hybrid even more, since polish can't be graph-captured with adaptive line searches).
- The laminate-floor branch's late-hold drift (gap → 3.95 mm) is a harness artifact of
  "keep the inertial prediction when the line search can't accept any move" — a fallback
  to the previous positions would be safer; the qs mode is immune (prediction ≡ positions).
- Learned-rollout nondeterminism (final gap 6.7–18.4 mm across identical configs) means
  single-rollout gap numbers carry ~2× spread; the hybrid conclusions rest on
  order-of-magnitude contrasts, not on those digits.
- L-BFGS at 100:1 anisotropy caps at 60 it/step; the sheet-100 "best residual" is
  cap-limited, not converged. Per-scene polisher budgets were not tuned.

## What to try next (scoped)

**Exp 006 candidate — graph-captured hybrid + fp64 residual certificate.** Two independent,
cheap upgrades this experiment motivates: (a) run phase 1 on the cuda-graph path (004:
0.0515 ms/iter) and switch to qs-L-BFGS at the velocity knee — projected laminate total
≈ 2.6 s sim cost + 1.8 s polish ≈ **4–5 s wall-clock for a certified 10 s statics hold**;
(b) add an fp64 torch re-accumulation of the energy/gradient for the *certificate only*
(evaluate the final fixed point in fp64 to report a true statics residual, and measure how
far below the fp32 floor the fixed point actually sits). Alternative/complement, carried
over from 004: fine-tune the optimizer with composite energies (ortho + stitch + stiff
bending) in the training distribution — the sheets' iso result shows what in-distribution
statics performance looks like (res 1% of load in 3 s); that, not polish, is the ceiling.

## Reproduce

```bash
systemd-run --user --unit=nedo-exp005 --collect -p Nice=10 -p Slice=modelbuild.slice \
  -p IOSchedulingClass=idle \
  /home/sunkencity999/projects/nedo-experiments/experiments/005-hybrid-solver/src/run_all.sh
# follow-ups (quasi-static polish + fp32-floor probe):
#   src/run_followups.sh
# frozen-step polisher diagnostic:
#   src/probe_polish.py --config configs/laminate-stock.yaml --settle-steps 600 --iters 200
CUDA_VISIBLE_DEVICES=<5090-UUID> PYVISTA_OFF_SCREEN=true ~/builds/nedo/.venv/bin/python \
  ~/projects/nedo-experiments/experiments/005-hybrid-solver/src/analyze.py
```

Artifacts: `results/<scene>/{metrics-<branch>.jsonl,summary.json,scene.npz}` for scenes
laminate-stock, laminate-qs, laminate-floor, sheet-20, sheet-100, iso-control;
`results/{summary_table.json,money_convergence.png,switch_sensitivity.png,scene_sheets.png}`,
`results/frames/final3d_{learned-full,hybrid-lbfgs-s2,hybrid-qs-lbfgs-s2}.png`.
(`positions-*.npy` gitignored; regenerate with run_all.sh + run_followups.sh.)

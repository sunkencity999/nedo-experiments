# Experiment 002 — Stiffness-ratio cliff map: where does the pretrained optimizer break?

**Date:** 2026-12-11 · **Host:** Devbox2 · **GPU:** RTX 5090 (sm_120, shared — llama co-tenant
held ~27 GB throughout) · **Checkpoint:** `checkpoints/2026-12-05.pt` (zero-shot, no retraining)
· **Upstream:** `~/builds/nedo` @ `50b39c7` · **Follow-up to:** [001](../001-orthotropic-ply/REPORT.md)

## Question

Experiment 001 showed the pretrained NeDO optimizer descends an unseen orthotropic StVK
membrane zero-shot, stable through 20:1 fiber anisotropy but with residual reduction already
degraded 188× → 15–25×. Where is the cliff? Sweep E1/E2 on the same hanging-sheet scene to
5:1 … 10⁴:1 and find the ratio where the learned optimizer breaks — and whether it breaks
before or after the classical first-order baseline (GD + backtracking line search).

## Method

Same scene, harness, and energy as 001 (source reused verbatim from
[`../001-orthotropic-ply/src/`](../001-orthotropic-ply/src/)): 65×65 sheet (4,225 verts),
4 corners pinned at y = 0.8 m, gravity drape, dt = 1/300 s, 5 s (1,500 steps), **5 optimizer
iterations/step, CUDA graphs on** (paper inference config). **Convention: E2 = 40 N/m and
G12 = 20 N/m fixed, E1 = 40·ratio raised** (so the transverse/shear response is identical to
001's ortho cases; ratios 5:1 and 20:1 are exact re-runs of 001's `ply-0deg` /
`ply-0deg-20to1` anchors — both reproduced). ν₁₂ = 0.3 (plane-stress D stays positive at all
ratios since ν₂₁ = ν₁₂E₂/E₁ → 0). Ratios: 1, 5, 20, 50, 100, 300, 1000, 3000, 10000.

Per ratio: full rollout (stability, drape, ms/iter) + the 001 convergence probe (settle 150
steps, freeze one time step, 60 iterations of (a) pretrained NeDO and (b) GD with
doubling/backtracking line search on the same incremental potential). Diagnostics: two extra
rollouts at 100:1 and 1000:1 with **50 iterations/step** to separate "iteration budget too
small" from "optimizer genuinely unstable". Suite: [`src/run_all.sh`](src/run_all.sh),
analysis [`src/analyze.py`](src/analyze.py), raw per-ratio numbers
[`results/cliff.json`](results/cliff.json).

## Results

### The sweep (60-iteration probe + 1,500-step rollout per ratio)

| E1/E2 | rollout | ms/iter | bad-edge max | sag ratio | ‖∇E‖₀ | NeDO ‖∇E‖₆₀ | NeDO reduction | GD ‖∇E‖₆₀ | GD reduction | NeDO ΔE>0 frac |
|---|---|---|---|---|---|---|---|---|---|---|
| 1:1 | complete | 0.181 | 0.0000 | 1.001 | 2.70e-02 | 1.39e-04 | 194.1× | 3.25e-03 | 8.3× | 0.08 |
| 5:1 | complete | 0.188 | 0.0000 | 0.636 | 9.31e-02 | 8.40e-03 | 11.1× | 2.37e-02 | 3.9× | 0.08 |
| 20:1 | complete | 0.190 | 0.0000 | 0.425 | 9.44e-01 | 6.19e-02 | 15.2× | 9.90e-02 | 9.5× | 0.00 |
| 50:1 | complete | 0.192 | 0.0000 | 0.331 | 3.77e+00 | 2.51e-01 | 15.0× | 4.27e-01 | 8.8× | 0.00 |
| 100:1 | complete | 0.191 | 0.0000 | 0.190 | 5.87e+00 | 8.17e-01 | 7.2× | 5.96e-01 | 9.9× | 0.00 |
| 300:1 | complete | 0.194 | 0.0000 | 0.180 | 2.96e+01 | 3.59e+00 | 8.2× | 2.13e+00 | 13.9× | 0.00 |
| 1000:1 | complete | 0.193 | 0.0000 | 0.212 | 1.04e+02 | 1.68e+01 | 6.2× | 1.39e+01 | 7.5× | 0.00 |
| 3000:1 | complete | 0.193 | 0.0000 | 0.175 | 2.75e+02 | 5.54e+01 | 5.0× | 3.91e+01 | 7.0× | 0.00 |
| 10000:1 | complete | 0.192 | 0.0001 | 0.150 | 7.64e+02 | 1.33e+02 | 5.8× | 4.82e+01 | 15.8× | 0.00 |

![cliff](results/cliff_plot.png)
![traces](results/traces.png)

**There is no catastrophic stability cliff at the production setting** — every rollout
completes through 10⁴:1 with essentially zero bad edges, and the probe's energy trace is
monotone (ΔE>0 fraction 0.00) for every ratio ≥ 20:1; the mild oscillation 001 saw lives in
the *gradient* trace, not the energy. But three distinct softer cliffs appear:

**Cliff 1 — the advantage cliff at ≈ 50–100:1.** NeDO's per-iteration residual reduction
beats GD+LS up to 50:1 (15.0× vs 8.8×), the two cross between 50:1 and 100:1, and from 100:1
up GD reduces residuals *more* than the learned optimizer (10⁴:1: 15.8× vs 5.8×). The trace
plot shows why: above ~100:1 the NeDO curves plateau at a roughly ratio-independent ~0.15–0.2
relative residual and stall, while GD's line-search sawtooth keeps grinding. Nuance: NeDO
still reaches a **lower final energy** than GD at *every* ratio (e.g. 10⁴:1: 23.03 vs 24.37)
— it descends the energy better while leaving a larger gradient norm, consistent with it
preferentially flattening soft modes and stalling on the stiff fiber mode that dominates ‖∇E‖.
(Per-iteration framing is also generous to GD, which spends 55–67 extra energy evaluations on
backtracking that this comparison doesn't charge.)

**Cliff 2 — the quasi-static settling cliff between 20:1 and 50:1.** At the paper's 5
iterations/step, rollouts at ≤ 20:1 settle to rest (final max |v| ≤ 5 mm/s). From 50:1 up
they never settle: max |v| stays at 0.6–1.1 m/s through the full 5 s — a bounded,
non-divergent jitter (bad edges ~0, energies bounded, drape shape still plausible). The
5-iteration budget can't resolve the stiff fiber constraint each step, so unresolved elastic
residual keeps re-exciting the mesh.

**Cliff 3 — physical fidelity degrades with ratio.** The drape sanity check *direction* holds
the whole way — edge-sag ratio ∥fiber/∥transverse shrinks monotonically-ish 1.00 → 0.64 →
0.43 → 0.33 → 0.19 → 0.15 (fiber dominance keeps strengthening; the small 1000:1 uptick to
0.21 is jitter noise) — but *absolute* fidelity doesn't: final edge_p99 stretch grows 1.10
(20:1) → 1.18 (100:1) → 1.59 (1000:1) → 2.61 (10⁴:1), and center sag grows 0.22 m → 0.84 m.
At 10⁴:1 the center sag exceeds the 0.71 m pin-geometry bound for an inextensible sheet: the
under-resolved solve behaves like a membrane far softer than specified (**artificial
compliance**). Above the settling cliff the simulation is bounded but not trustworthy as
physics.

![sag](results/sag_vs_ratio.png)

### Iteration-budget diagnostics (50 iters/step rollouts)

| case | result | final max \|v\| | edge_p99 | center sag | sag ratio |
|---|---|---|---|---|---|
| 100:1 @ 5 it | complete, never settles | 0.586 m/s | 1.176 | 0.250 m | 0.190 |
| **100:1 @ 50 it** | **complete, settles** | **0.057 m/s** | **1.098** | **0.208 m** | **0.234** |
| 1000:1 @ 5 it | complete, never settles | 1.096 m/s | 1.586 | 0.379 m | 0.212 |
| **1000:1 @ 50 it** | **DIVERGES — NaN by t = 0.10 s** | NaN | NaN | NaN | NaN |

This splits the failure cleanly. At 100:1 the problem is **budget, not capability**: 10× the
iterations restores quasi-static settling and healthy strain (p99 1.098). At 1000:1 more
iterations make it **worse** — the rollout hits NaN within 30 steps, during the high-gradient
free-fall phase. Iterating the learned update amplifies rather than contracts there, i.e. the
true *stability* cliff of the learned optimizer sits **between 100:1 and 1000:1** — but it
only manifests when you iterate enough to trust the update; at 5 iterations/step the short
budget paradoxically acts as a safeguard. (The 1000:1 *probe* — frozen near-settled state,
60 iterations — descends without NaN; divergence needs the large free-fall gradients.)

## Verdict

**No hard cliff at the production setting up to 10⁴:1 — but the learned optimizer's
*advantage* over classical GD+LS collapses at ≈ 50–100:1, quasi-static settling (5 it/step)
fails above ~20–50:1, and a genuine divergence cliff exists between 100:1 and 1000:1 once the
iteration budget is large enough to expose it.** The practical zero-shot envelope for
composite-ply work at paper settings is E1/E2 ≲ 50; up to ~100:1 is recoverable by spending
~10× iterations; beyond a few hundred:1 the pretrained preconditioner is the wrong tool —
it stalls on the stiff mode per-iteration and diverges if pushed.

## Honest caveats

- One scene (hanging sheet), one mesh resolution, one checkpoint. The cliff locations may
  shift with mesh size (stiffness-to-mass conditioning scales with element size) and scene.
- The probe compares per-iteration, not per-energy-evaluation; GD+LS pays 55–67 hidden
  backtracking evaluations. On wall-clock per residual digit, NeDO's lead is larger than the
  table suggests below the crossover.
- "Settling" threshold is max |v| at t = 5 s with damping 2 s⁻¹; longer rollouts might settle
  50:1 eventually, but the 5-iter jitter at 0.6 m/s showed no downward trend over the last 2 s.
- Only E1 was raised; raising stiffness overall (both axes) would conflate conditioning with
  dt-stiffness effects. G12 fixed at 20 means the shear-to-fiber ratio also grows with E1/E2
  — at extreme ratios the energy is nearly a 1-D fiber constraint, which is the intended probe
  but not a realistic CFRP parameterization beyond ~30:1.
- The 10⁴:1 rollout's 0.0001 bad-edge max and p99 stretch 2.6 mean StVK's compressive/soft-mode
  pathologies are being exercised well outside the training distribution; absolute energies
  there should be read as solver diagnostics, not physics.
- Shared GPU (llama co-tenant); ms/iter is an upper bound, and at 4.2k verts launch-overhead
  dominated anyway (~0.19 ms/iter flat across ratios; the it50 runs amortize launches to
  0.06–0.07 ms/iter).

## What to try next

1. The [0/90] stitched laminate (exp 003 — runs alongside this one).
2. Newton/quasi-Newton polish hybrid: use NeDO to the stall plateau, then a few projected-CG
   steps on the stiff mode — tests whether the plateau is a preconditioner null-space issue.
3. Mesh-resolution scaling of the cliff (33×33 vs 129×129): does the advantage crossover
   track element-wise conditioning or global ratio?

## Reproduce

```bash
~/projects/nedo-experiments/experiments/002-anisotropy-cliff/src/run_all.sh      # 9 rollouts + 9 probes
~/projects/nedo-experiments/experiments/002-anisotropy-cliff/src/run_diag_it50.sh # 50-iter diagnostics
CUDA_VISIBLE_DEVICES=<5090-UUID> ~/builds/nedo/.venv/bin/python \
  ~/projects/nedo-experiments/experiments/002-anisotropy-cliff/src/analyze.py
```

Artifacts: `results/ratio-*/{metrics.jsonl,result.json,probe.json,plan.yaml}`,
`results/{cliff.json,cliff_table.md,cliff_plot.png,traces.png,sag_vs_ratio.png}`.
(`rollout.npz` gitignored; regenerate with run_all.sh.)

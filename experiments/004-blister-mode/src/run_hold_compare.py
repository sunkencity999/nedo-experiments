"""Experiment 004 Q1 — is the LEARNED update the energy injector during static holds?

Matched-control comparison on 003's worst delaminating config (stitched [0/90]
laminate, bond k=1000, 50 iters/step). All branches share the SAME energy, SAME
incremental-potential formulation, SAME initialization (solver.prepare), same dt.

Protocol (single process, cuda_graph off so branches share code paths exactly):
  1. Settle: run the LEARNED optimizer from rest for `settle` seconds (drape
     transient + settling, as in 003).
  2. Snapshot the settled state.
  3. Branch from the identical snapshot for `hold` seconds each:
       A `learned-hold`  — learned optimizer, 50 it/step (the 003 behavior).
       B `gd-hold`       — GD + backtracking line search ONLY, 50 it/step
                           (iteration-fair; alpha warm-started across steps).
       C `gd-hold-wc`    — GD-only, iteration budget scaled so ms/step matches
                           the measured learned ms/step (wall-clock-fair).
  4. Optional (--gd-full): GD-only from rest for settle+hold seconds
     (iteration-fair, 50 it/step) — the "no learned update anywhere" control.

Per check-stride each branch logs: inter-ply gap max/mean, full energy terms,
edge ratios, max velocity -> results/<out>/metrics-<branch>.jsonl, and a summary
hold_compare.json (gap growth rates fitted over the hold window).

Usage:
  python run_hold_compare.py --config configs/hold-compare.yaml \
      --weights checkpoints/2026-12-05.pt --output results/hold-compare \
      [--settle 5.0] [--hold 5.0] [--gd-full]
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/sunkencity999/builds/nedo")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent / "003-stitched-laminate" / "src"))
sys.path.insert(0, str(_HERE.parent.parent / "001-orthotropic-ply" / "src"))

from nedo.config import resolve_device
from nedo.state import Control, State

from probe_convergence import total_energy, gradient_norms, snapshot_state
from run_laminate import make_solver
from laminate import ply_separation


def measure_row(solver, model, state, V, terms, t, started, extra=None):
    ratio = model.edge_ratios(state.positions)
    sep_max, sep_mean = ply_separation(state.positions, V)
    row = {
        "step": state.frame,
        "time": t,
        "seconds": time.monotonic() - started,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "max_velocity": float(state.velocity.norm(dim=-1).max()),
        "ply_separation_max": sep_max,
        "ply_separation_mean": sep_mean,
        "energy": terms,
    }
    if extra:
        row.update(extra)
    return row


@torch.no_grad()
def learned_step(solver, state, control, iters, compute_energy):
    """Plain (no cuda graph) learned step with an explicit iteration count."""
    solver.prepare(state, control)
    terms = {}
    for it in range(iters):
        last = it == iters - 1
        result = solver.iterate(state, control, compute_energy=last and compute_energy)
        solver.accept(state, result)
    if compute_energy and result.terms is not None:
        terms = {k: float(v) for k, v in result.terms.items()}
    solver.finish(state)
    return terms


@torch.no_grad()
def gd_step(solver, state, control, iters, compute_energy, ls_state):
    """One time step solved by GD + backtracking line search on the same
    incremental potential (candidate initialized by solver.prepare exactly as the
    learned path). alpha warm-starts across steps via ls_state dict."""
    solver.prepare(state, control)
    pinned = solver.model.pinned
    x = state.candidate.detach().clone()
    energy, terms = total_energy(solver, state, x)
    alpha = ls_state.get("alpha", 1e-4)
    backtracks = 0
    fails = 0
    for _ in range(iters):
        g, _, _ = gradient_norms(solver, state, x)
        g = g.clone()
        g[pinned] = 0.0
        alpha = min(alpha * 2.0, 1.0)
        accepted = False
        for _ in range(40):
            trial = x - alpha * g
            trial_energy, trial_terms = total_energy(solver, state, trial)
            if trial_energy <= energy:
                x, energy, terms = trial, trial_energy, trial_terms
                accepted = True
                break
            alpha *= 0.5
            backtracks += 1
        if not accepted:
            fails += 1
            break  # alpha exhausted: converged to line-search precision
    ls_state["alpha"] = max(alpha, 1e-10)
    state.candidate = x
    solver.finish(state)
    extra = {"gd_alpha": alpha, "gd_backtracks": backtracks, "gd_ls_fail": fails}
    return (terms if compute_energy else {}), extra


def run_branch(name, solver, model, state, control, steps, V, out, check_stride,
               stepper, iters, dt, t0, save_positions_at=()):
    """Advance `steps` steps with `stepper` in {'learned','gd'}; log per check."""
    path = out / f"metrics-{name}.jsonl"
    started = time.monotonic()
    ls_state = {}
    saved = {}
    for s in range(1, steps + 1):
        measure = (s % check_stride == 0) or s == steps
        if stepper == "learned":
            terms = learned_step(solver, state, control, iters, measure)
            extra = None
        else:
            terms, extra = gd_step(solver, state, control, iters, measure, ls_state)
        if measure:
            row = measure_row(solver, model, state, V, terms, t0 + s * dt, started, extra)
            row["branch"] = name
            with path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(f"[{name}] " + json.dumps({k: row[k] for k in
                  ("time", "ply_separation_max", "max_velocity")}), flush=True)
        if s in save_positions_at or s == steps:
            saved[s] = state.positions.cpu().numpy().copy()
    elapsed = time.monotonic() - started
    return {
        "branch": name,
        "steps": steps,
        "iters_per_step": iters,
        "seconds": round(elapsed, 3),
        "ms_per_step": round(1000.0 * elapsed / max(steps, 1), 4),
        "ms_per_iteration": round(1000.0 * elapsed / max(steps * iters, 1), 4),
    }, saved


def fit_growth(path, t_lo):
    """Linear fit [mm/s] of max gap over time >= t_lo."""
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    pts = [(r["time"], r["ply_separation_max"]) for r in rows if r["time"] >= t_lo]
    if len(pts) < 3:
        return None
    t = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    slope = np.polyfit(t, y, 1)[0]
    return {"growth_mm_per_s": float(slope * 1000), "fit_window_s": [float(t[0]), float(t[-1])],
            "gap_start_mm": float(y[0] * 1000), "gap_end_mm": float(y[-1] * 1000),
            "gap_max_mm": float(y.max() * 1000)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settle", type=float, default=5.0)
    parser.add_argument("--hold", type=float, default=5.0)
    parser.add_argument("--gd-full", action="store_true")
    parser.add_argument("--wc-probe-steps", type=int, default=15)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["solver"]["cuda_graph"] = False  # identical host code path for all branches
    device = resolve_device()
    torch.manual_seed(0)

    solver, model, solver_cfg, pin_targets, V = make_solver(cfg, device, args.weights)
    empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
    control = Control(empty_body, empty_body, pin_targets)
    dt = model.config.dt
    iters = solver_cfg.iterations
    check_stride = cfg.get("check_stride", 30)
    settle_steps = int(round(args.settle / dt))
    hold_steps = int(round(args.hold / dt))

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.yaml").write_text(args.config.read_text())

    summary = {"config": cfg.get("name", args.config.stem), "settle_s": args.settle,
               "hold_s": args.hold, "iters_per_step": iters, "dt": dt,
               "n_vertices": len(model.rest), "n_bonds": int(V), "branches": {}}

    # ---- Phase 1: learned settle (shared transient) --------------------------
    print(f"=== settle: learned, {settle_steps} steps ===", flush=True)
    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    perf, saved = run_branch("settle", solver, model, state, control, settle_steps,
                             V, out, check_stride, "learned", iters, dt, 0.0)
    summary["branches"]["settle"] = perf
    frozen = snapshot_state(state)
    np.save(out / "positions-settled.npy", state.positions.cpu().numpy())
    sep_max, sep_mean = ply_separation(state.positions, V)
    summary["settled_gap_max_mm"] = sep_max * 1000
    summary["settled_gap_mean_mm"] = sep_mean * 1000

    # ---- Branch A: learned hold ---------------------------------------------
    print("=== branch A: learned-hold ===", flush=True)
    state_a = snapshot_state(frozen)
    perf, saved = run_branch("learned-hold", solver, model, state_a, control,
                             hold_steps, V, out, check_stride, "learned", iters,
                             dt, args.settle)
    summary["branches"]["learned-hold"] = perf
    np.save(out / "positions-learned-hold.npy", saved[hold_steps])

    # ---- Branch B: GD-only hold, iteration-fair ------------------------------
    print("=== branch B: gd-hold (iteration-fair) ===", flush=True)
    state_b = snapshot_state(frozen)
    perf_b, saved = run_branch("gd-hold", solver, model, state_b, control,
                               hold_steps, V, out, check_stride, "gd", iters,
                               dt, args.settle)
    summary["branches"]["gd-hold"] = perf_b
    np.save(out / "positions-gd-hold.npy", saved[hold_steps])

    # ---- Branch C: GD-only hold, wall-clock-fair ------------------------------
    learned_ms = summary["branches"]["learned-hold"]["ms_per_step"]
    gd_ms_iter = perf_b["ms_per_iteration"]
    wc_iters = max(1, int(round(learned_ms / gd_ms_iter)))
    summary["wallclock_fair_gd_iters"] = wc_iters
    if wc_iters != iters:
        print(f"=== branch C: gd-hold-wc ({wc_iters} it/step ~ {learned_ms} ms) ===", flush=True)
        state_c = snapshot_state(frozen)
        perf, saved = run_branch("gd-hold-wc", solver, model, state_c, control,
                                 hold_steps, V, out, check_stride, "gd", wc_iters,
                                 dt, args.settle)
        summary["branches"]["gd-hold-wc"] = perf
        np.save(out / "positions-gd-hold-wc.npy", saved[hold_steps])

    # ---- Optional: GD-only from rest -----------------------------------------
    if args.gd_full:
        print("=== gd-full: GD-only from rest ===", flush=True)
        state_f = State(model.rest.clone(), torch.zeros_like(model.rest))
        perf, saved = run_branch("gd-full", solver, model, state_f, control,
                                 settle_steps + hold_steps, V, out, check_stride,
                                 "gd", iters, dt, 0.0)
        summary["branches"]["gd-full"] = perf
        np.save(out / "positions-gd-full.npy", saved[settle_steps + hold_steps])

    # ---- Growth-rate fits ------------------------------------------------------
    fit_lo = args.settle + 0.2 * args.hold  # skip branch transient
    summary["growth_fits"] = {}
    for name in ("learned-hold", "gd-hold", "gd-hold-wc", "gd-full"):
        p = out / f"metrics-{name}.jsonl"
        if p.exists():
            summary["growth_fits"][name] = fit_growth(p, fit_lo)
    (out / "hold_compare.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Experiment 005 — HYBRID solver: learned transient + classical polish.

Core question: does learned-transient + classical-polish deliver statics-grade
residuals at interactive total cost, where neither pure method can?

One process per scene (cuda_graph off so every branch shares one host code
path, as in 004):

  1. `learned-full`  — pure learned rollout 0 -> duration, snapshotting the full
     state at every candidate switch time (so hybrid branches share the exact
     learned prefix, and switch-point sensitivity is almost free).
  2. `hybrid-<polisher>-s<T>` — branch from the snapshot at switch time T and
     continue with the classical polisher (adaptive GD+line-search or two-loop
     L-BFGS, converging each incremental problem to `res_tol` or an iteration
     cap) until `duration`.
  3. `gd-full` (and optionally `lbfgs-full`) — pure classical from rest.
  4. optional `learned-full-alt` — pure learned at an alternative iteration
     budget (e.g. 50 it/step for the 100:1 sheet, 002's settling fix).

Statics-grade definition (recorded in summary): free-vertex RMS of the
incremental-potential gradient at the accepted candidate
    residual_rms <= res_tol_frac * mean(free vertex weight)  [default 5%]
AND max |v| <= vel_tol (default 5 mm/s, 002's settled bar). At rest the IP
residual equals the static force residual, so this is a true statics metric.

Usage:
  python run_hybrid.py --config configs/laminate-stock.yaml \
      --weights checkpoints/2026-12-05.pt --output results/laminate-stock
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
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "003-stitched-laminate" / "src"))
sys.path.insert(0, str(_HERE.parent.parent / "001-orthotropic-ply" / "src"))

from nedo.config import inference_weights, load_checkpoint, resolve_device
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

from probe_convergence import snapshot_state
from run_sheet import build as build_sheet_scene
from run_laminate import make_solver as make_laminate_solver
from laminate import ply_separation
from ortho_energy import OrthoMembraneEnergy
from hybrid_steppers import learned_step, gd_step, lbfgs_step


def make_scene(cfg, device, weights_path):
    """Returns solver, model, solver_cfg, pin_targets, V (verts/ply or None)."""
    if cfg.get("scene", "sheet") == "laminate":
        return make_laminate_solver(cfg, device, weights_path)
    model, solver_cfg, pin_targets = build_sheet_scene(cfg, device)
    weights = inference_weights(load_checkpoint(Path(weights_path).resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    empty_faces = torch.empty((0, 3), dtype=torch.long, device=device)
    solver = Solver(model, network, config=solver_cfg, body_faces=empty_faces,
                    prescribe_pins=True)
    if cfg.get("ortho") is not None:
        solver.energy = OrthoMembraneEnergy(solver.energy, model, **cfg["ortho"])
    return solver, model, solver_cfg, pin_targets, None


def measure_row(solver, model, state, V, terms, t, wallclock, extra=None):
    ratio = model.edge_ratios(state.positions)
    row = {
        "step": state.frame,
        "time": round(t, 6),
        "wallclock_s": round(wallclock, 4),
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "max_velocity": float(state.velocity.norm(dim=-1).max()),
        "energy": terms,
    }
    if V is not None:
        sep_max, sep_mean = ply_separation(state.positions, V)
        row["ply_separation_max"] = sep_max
        row["ply_separation_mean"] = sep_mean
    if extra:
        row.update({k: v for k, v in extra.items() if v is not None})
    return row


def run_branch(name, solver, model, state, control, steps, V, out, check_stride,
               stepper, dt, t0, wc0, *, iters=None, iter_cap=None, tol=None,
               vel_tol=None, res_tol=None, history=8, snapshot_at=None):
    """Advance `steps` steps; stepper in {'learned','gd','lbfgs'}.

    t0/wc0: simulated-time and wall-clock offsets (hybrid branches inherit the
    learned prefix cost). snapshot_at: dict {step_index: label} -> returns
    snapshots. Returns (perf, snapshots)."""
    path = out / f"metrics-{name}.jsonl"
    started = time.monotonic()
    ls_state = {}
    snapshots = {}
    inner_total = 0
    first_statics = None
    qs = stepper.startswith("qs-")
    base_stepper = stepper[3:] if qs else stepper
    for s in range(1, steps + 1):
        measure = (s % check_stride == 0) or s == steps
        if qs:
            # quasi-static polish: kill all momentum each step; the IP minimization
            # becomes a proximal-point iteration on the static energy, so the
            # trajectory converges to true static equilibrium. finish() recomputes
            # velocity as displacement/dt, so max_velocity still measures progress.
            state.velocity.zero_()
            if state.previous_velocity is not None:
                state.previous_velocity.zero_()
        if base_stepper == "learned":
            terms, extra = learned_step(solver, state, control, iters, measure,
                                        measure_residual=measure)
            inner_total += iters
        elif base_stepper == "gd":
            terms, extra = gd_step(solver, state, control, iter_cap, tol,
                                   measure, ls_state)
            inner_total += extra["inner_iters"]
        else:
            terms, extra = lbfgs_step(solver, state, control, iter_cap, tol,
                                      measure, ls_state, history=history)
            inner_total += extra["inner_iters"]
        if measure:
            wc = wc0 + (time.monotonic() - started)
            row = measure_row(solver, model, state, V, terms, t0 + s * dt, wc, extra)
            row["branch"] = name
            with path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            if (first_statics is None and res_tol is not None
                    and row.get("residual_rms") is not None
                    and row["residual_rms"] <= res_tol
                    and row["max_velocity"] <= vel_tol):
                first_statics = {"time": row["time"], "wallclock_s": row["wallclock_s"],
                                 "step": row["step"]}
            print(f"[{name}] " + json.dumps({k: row[k] for k in
                  ("time", "max_velocity", "residual_rms", "inner_iters")
                  if k in row}), flush=True)
        if snapshot_at and s in snapshot_at:
            snapshots[snapshot_at[s]] = {
                "state": snapshot_state(state),
                "wallclock_s": wc0 + (time.monotonic() - started),
                "inner_iters": inner_total,
            }
    elapsed = time.monotonic() - started
    perf = {
        "branch": name,
        "stepper": stepper,
        "steps": steps,
        "seconds": round(elapsed, 3),
        "wallclock_total_s": round(wc0 + elapsed, 3),
        "inner_iterations_total": inner_total,
        "ms_per_step": round(1000.0 * elapsed / max(steps, 1), 4),
        "ms_per_inner_iteration": round(1000.0 * elapsed / max(inner_total, 1), 4),
        "first_statics_grade": first_statics,
    }
    np.save(out / f"positions-{name}.npy", state.positions.cpu().numpy())
    return perf, snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["solver"]["cuda_graph"] = False  # identical host code path for all branches
    device = resolve_device()
    torch.manual_seed(0)

    solver, model, solver_cfg, pin_targets, V = make_scene(cfg, device, args.weights)
    empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
    control = Control(empty_body, empty_body, pin_targets)
    dt = model.config.dt
    iters = solver_cfg.iterations
    check_stride = cfg.get("check_stride", 30)
    duration = float(cfg["duration"])
    steps_total = int(round(duration / dt))

    hyb = cfg["hybrid"]
    free = ~model.pinned
    mean_weight = float(model.vertex_mass[free].mean()) * model.config.gravity
    res_tol = float(hyb.get("res_tol_frac", 0.05)) * mean_weight
    vel_tol = float(hyb.get("vel_tol", 0.005))
    gd_cap = int(hyb.get("gd_iter_cap", 400))
    lbfgs_cap = int(hyb.get("lbfgs_iter_cap", 100))
    lbfgs_hist = int(hyb.get("lbfgs_history", 8))
    switch_times = list(hyb.get("switch_times", [2.0]))
    # polishers per switch time: {switch_time: [polisher,...]}
    plan = {float(t): list(p) for t, p in hyb.get("plan", {}).items()} if "plan" in hyb \
        else {float(t): list(hyb.get("polishers", ["gd", "lbfgs"])) for t in switch_times}

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.yaml").write_text(args.config.read_text())

    summary = {
        "config": cfg.get("name", args.config.stem),
        "scene": cfg.get("scene", "sheet"),
        "duration_s": duration, "dt": dt, "learned_iters_per_step": iters,
        "n_vertices": len(model.rest), "n_free": int(free.sum()),
        "n_bonds": None if V is None else int(V),
        "mean_free_vertex_weight_N": mean_weight,
        "res_tol_N_rms": res_tol, "vel_tol_m_s": vel_tol,
        "gd_iter_cap": gd_cap, "lbfgs_iter_cap": lbfgs_cap,
        "branches": {},
    }
    common = dict(vel_tol=vel_tol, res_tol=res_tol)

    # ---- 1. learned-full (prefix provider) -----------------------------------
    snap_steps = {int(round(t / dt)): f"s{t:g}" for t in plan}
    print(f"=== learned-full: {steps_total} steps, snapshots at {sorted(snap_steps)} ===",
          flush=True)
    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    perf, snaps = run_branch("learned-full", solver, model, state, control,
                             steps_total, V, out, check_stride, "learned", dt,
                             0.0, 0.0, iters=iters, snapshot_at=snap_steps, **common)
    summary["branches"]["learned-full"] = perf

    # ---- 1b. optional alternative learned budget ------------------------------
    alt = cfg.get("learned_iters_alt")
    if alt:
        print(f"=== learned-full-alt: {alt} it/step ===", flush=True)
        state_alt = State(model.rest.clone(), torch.zeros_like(model.rest))
        perf, _ = run_branch(f"learned-full-it{alt}", solver, model, state_alt,
                             control, steps_total, V, out, check_stride, "learned",
                             dt, 0.0, 0.0, iters=int(alt), **common)
        summary["branches"][f"learned-full-it{alt}"] = perf

    # ---- 2. hybrid branches ----------------------------------------------------
    for t_sw in sorted(plan):
        label = f"s{t_sw:g}"
        snap = snaps[label]
        sw_steps = int(round(t_sw / dt))
        rest_steps = steps_total - sw_steps
        for pol in plan[t_sw]:
            name = f"hybrid-{pol}-{label}"
            print(f"=== {name}: polish {rest_steps} steps from t={t_sw}s "
                  f"(prefix {snap['wallclock_s']:.1f}s wc) ===", flush=True)
            st = snapshot_state(snap["state"])
            cap = gd_cap if pol.endswith("gd") else lbfgs_cap
            perf, _ = run_branch(name, solver, model, st, control, rest_steps, V,
                                 out, check_stride, pol, dt, t_sw,
                                 snap["wallclock_s"], iter_cap=cap, tol=res_tol,
                                 history=lbfgs_hist, **common)
            perf["prefix_wallclock_s"] = round(snap["wallclock_s"], 3)
            perf["prefix_inner_iterations"] = snap["inner_iters"]
            perf["switch_time_s"] = t_sw
            summary["branches"][name] = perf

    # ---- 3. pure classical from rest ------------------------------------------
    for pol in hyb.get("full_classical", ["gd"]):
        name = f"{pol}-full"
        print(f"=== {name}: from rest, {steps_total} steps ===", flush=True)
        st = State(model.rest.clone(), torch.zeros_like(model.rest))
        cap = gd_cap if pol.endswith("gd") else lbfgs_cap
        perf, _ = run_branch(name, solver, model, st, control, steps_total, V,
                             out, check_stride, pol, dt, 0.0, 0.0, iter_cap=cap,
                             tol=res_tol, history=lbfgs_hist, **common)
        summary["branches"][name] = perf

    np.savez(out / "scene.npz",
             faces=model.faces.cpu().numpy(),
             rest=model.rest.cpu().numpy(),
             pinned=model.pinned.cpu().numpy(),
             component_id=(np.concatenate([np.zeros(V, np.int64), np.ones(V, np.int64)])
                           if V is not None else np.zeros(len(model.rest), np.int64)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

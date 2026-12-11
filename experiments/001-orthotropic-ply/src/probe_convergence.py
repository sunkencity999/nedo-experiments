"""Per-iteration convergence probe: pretrained NeDO optimizer vs classical gradient
descent (with backtracking line search) on the SAME incremental potential, same state.

Advances the sim `settle_steps` steps normally (cuda_graph off), then freezes one
time step and runs K optimizer iterations from the same prepared state with both
methods, recording total incremental potential and gradient norms per iteration.

Writes probe.json into --output.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, "/home/sunkencity999/builds/nedo")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nedo.config import inference_weights, load_checkpoint, resolve_device
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

from ortho_energy import OrthoMembraneEnergy
from run_sheet import build


def total_energy(solver, state, candidate):
    value, terms = solver.energy.evaluate(
        candidate, state.inertial, state.positions, state.body_contact,
        cloth_pairs=state.collision_snapshot.contacts,
    )
    return float(value), {k: float(v) for k, v in terms.items()}


def gradient_norms(solver, state, candidate):
    g = solver.energy.gradient(
        candidate, state.inertial, state.positions, state.body_contact,
        cloth_pairs=state.collision_snapshot.contacts,
    )
    free = ~solver.model.pinned
    gf = g[free]
    return g, float(gf.norm()), float(gf.abs().max())


def snapshot_state(state):
    s = State(state.positions.clone(), state.velocity.clone())
    s.previous_velocity = None if state.previous_velocity is None else state.previous_velocity.clone()
    s.history = None if state.history is None else state.history.clone()
    s.frame = state.frame
    return s


@torch.no_grad()
def probe_learned(solver, state, control, iters):
    solver.prepare(state, control)
    rows = []
    for it in range(iters + 1):
        cand = state.candidate.detach()
        energy, terms = total_energy(solver, state, cand)
        _, g2, ginf = gradient_norms(solver, state, cand)
        rows.append({"iteration": it, "energy": energy, "grad_norm": g2, "grad_inf": ginf, "terms": terms})
        if it == iters:
            break
        result = solver.iterate(state, control, compute_energy=False)
        solver.accept(state, result)
    return rows


@torch.no_grad()
def probe_gd(solver, state, control, iters):
    """Backtracking-line-search gradient descent on the same incremental potential."""
    solver.prepare(state, control)
    free = ~solver.model.pinned
    x = state.candidate.detach().clone()
    alpha = 1e-4
    rows = []
    energy, terms = total_energy(solver, state, x)
    backtracks_total = 0
    for it in range(iters + 1):
        g, g2, ginf = gradient_norms(solver, state, x)
        rows.append({"iteration": it, "energy": energy, "grad_norm": g2, "grad_inf": ginf,
                     "alpha": alpha, "terms": terms})
        if it == iters:
            break
        g = g.clone()
        g[~free] = 0.0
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
            backtracks_total += 1
        if not accepted:
            rows[-1]["note"] = "line search failed (alpha exhausted)"
            break
    rows[-1]["backtracks_total"] = backtracks_total
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--settle-steps", type=int, default=150)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["solver"]["cuda_graph"] = False
    device = resolve_device()
    torch.manual_seed(0)

    model, solver_cfg, pin_targets = build(cfg, device)
    weights = inference_weights(load_checkpoint(args.weights.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    empty_faces = torch.empty((0, 3), dtype=torch.long, device=device)
    solver = Solver(model, network, empty_faces, config=solver_cfg, prescribe_pins=True)
    if cfg.get("ortho") is not None:
        solver.energy = OrthoMembraneEnergy(solver.energy, model, **cfg["ortho"])

    empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)
    control = Control(empty_body, empty_body, pin_targets)

    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    for _ in range(args.settle_steps):
        solver.step(state, control, compute_energy=False)

    frozen = snapshot_state(state)
    learned = probe_learned(solver, snapshot_state(frozen), control, args.iters)
    gd = probe_gd(solver, snapshot_state(frozen), control, args.iters)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": cfg.get("name", args.config.stem),
        "weights": str(args.weights.resolve()),
        "settle_steps": args.settle_steps,
        "probe_iterations": args.iters,
        "learned": learned,
        "gradient_descent": gd,
    }
    (out / "probe.json").write_text(json.dumps(payload, indent=2))
    first, last = learned[0], learned[-1]
    gfirst, glast = gd[0], gd[-1]
    print(json.dumps({
        "learned": {"E0": first["energy"], "E_end": last["energy"],
                    "g0": first["grad_norm"], "g_end": last["grad_norm"]},
        "gd": {"E0": gfirst["energy"], "E_end": glast["energy"],
               "g0": gfirst["grad_norm"], "g_end": glast["grad_norm"]},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

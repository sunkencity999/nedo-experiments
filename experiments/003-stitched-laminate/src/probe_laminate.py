"""Convergence probe for the laminate scene — reuses 001's probe_learned/probe_gd
(pretrained NeDO vs GD+backtracking line search on the same incremental potential),
swapping in the two-ply stitched build. Writes probe.json into --output."""
import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, "/home/sunkencity999/builds/nedo")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "001-orthotropic-ply" / "src"))

from nedo.config import resolve_device
from nedo.state import Control, State

from probe_convergence import probe_learned, probe_gd, snapshot_state
from run_laminate import make_solver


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

    solver, model, solver_cfg, pin_targets, V = make_solver(cfg, device, args.weights)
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
        "weights": str(Path(args.weights).resolve()),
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

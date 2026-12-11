"""Drape a pinned square sheet with the pretrained NeDO optimizer and a pluggable
orthotropic membrane energy. Writes metrics.jsonl + rollout.npz (render.py-compatible).

Usage:
  python run_sheet.py --config configs/ply-0deg.yaml --weights checkpoints/2026-12-05.pt --output results/ply-0deg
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint, resolve_device
from nedo.model import ModelBuilder
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

from ortho_energy import OrthoMembraneEnergy


def build_sheet(n: int, side: float, height: float, device):
    """Square cloth grid in the xz-plane at y=height, pinned at its 4 corners."""
    u = np.linspace(-side / 2, side / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    rest_np = np.stack((x, np.full_like(x, height), z), axis=-1).reshape(-1, 3)
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.stack((np.stack((a, b + 1, b), 1), np.stack((a, a + 1, b + 1), 1)), 1).reshape(-1, 3)
    rest = torch.as_tensor(rest_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(tri, dtype=torch.long, device=device)
    pin_ids = [0, n - 1, n * (n - 1), n * n - 1]
    pin_mask = torch.zeros(n * n, dtype=torch.bool, device=device)
    pin_mask[pin_ids] = True
    pin_targets = rest[pin_mask].clone()
    return rest, faces, pin_mask, pin_targets


def build(cfg: dict, device):
    sheet = cfg["sheet"]
    rest, faces, pin_mask, pin_targets = build_sheet(sheet["n"], sheet["side"], sheet["height"], device)
    material = Material(**cfg["stock_material"])
    physics = PhysicsConfig(**cfg["physics"])
    solver_cfg = SolverConfig(**cfg["solver"])
    model = ModelBuilder(rest, faces, pinned=pin_mask).build(material, physics, filter_rings=solver_cfg.filter_rings)
    return model, solver_cfg, pin_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = resolve_device()
    torch.manual_seed(0)

    model, solver_cfg, pin_targets = build(cfg, device)

    weights = inference_weights(load_checkpoint(args.weights.resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])

    empty_body_faces = torch.empty((0, 3), dtype=torch.long, device=device)
    solver = Solver(model, network, empty_body_faces, config=solver_cfg, prescribe_pins=True)

    if cfg.get("ortho") is not None:
        solver.energy = OrthoMembraneEnergy(solver.energy, model, **cfg["ortho"])

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.yaml").write_text(args.config.read_text())

    dt = model.config.dt
    steps = int(round(cfg["duration"] / dt))
    save_stride = cfg.get("save_stride", 10)
    check_stride = cfg.get("check_stride", 30)
    empty_body = torch.empty((0, 3), dtype=torch.float32, device=device)

    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    positions_log = [model.rest.cpu().numpy().copy()]
    saved_steps = [0]
    metrics_path = out / "metrics.jsonl"
    started = time.monotonic()
    failure = None

    try:
        while state.frame < steps:
            start = state.frame
            strides = (save_stride, check_stride)
            step = min(min((start // s + 1) * s for s in strides), steps)
            controls = [Control(empty_body, empty_body, pin_targets) for _ in range(step - start)]
            measure = step % check_stride == 0 or step == steps
            with torch.no_grad():
                terms = solver.step_many(state, controls, compute_last_energy=measure)
            if step % save_stride == 0 or step == steps:
                positions_log.append(state.positions.cpu().numpy().copy())
                saved_steps.append(state.frame)
            if measure:
                ratio = model.edge_ratios(state.positions)
                row = {
                    "step": state.frame,
                    "time": state.frame * dt,
                    "seconds": time.monotonic() - started,
                    "edge_p99": float(torch.quantile(ratio, 0.99)),
                    "edge_max": float(ratio.max()),
                    "bad_edge_fraction": float((ratio > 4).float().mean()),
                    "max_velocity": float(state.velocity.norm(dim=-1).max()),
                    "energy": terms,
                }
                line = json.dumps(row)
                with metrics_path.open("a") as handle:
                    handle.write(line + "\n")
                print(line, flush=True)
    except (Exception, KeyboardInterrupt) as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        elapsed = time.monotonic() - started
        result = {
            "case": cfg.get("name", args.config.stem),
            "weights": str(args.weights.resolve()),
            "steps": state.frame,
            "total_steps": steps,
            "status": "failed" if failure else "complete",
            "failure": failure,
            "seconds": round(elapsed, 3),
            "n_vertices": len(model.rest),
            "n_faces": len(model.faces),
            "iterations_per_step": solver_cfg.iterations,
            "ms_per_iteration": round(1000.0 * elapsed / max(state.frame * solver_cfg.iterations, 1), 4),
            "steps_per_second": round(state.frame / elapsed, 1),
        }
        positions = np.stack(positions_log)
        np.savez(
            out / "rollout.npz",
            positions=positions,
            body_positions=np.zeros((len(positions), 0, 3), dtype=np.float32),
            faces=model.faces.cpu().numpy(),
            body_faces=np.zeros((0, 3), dtype=np.int64),
            component_id=np.zeros(positions.shape[1], dtype=np.int64),
            saved_steps=np.array(saved_steps),
            times=np.array(saved_steps) * dt,
            dt=dt * save_stride,
            metadata_json=json.dumps(result),
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

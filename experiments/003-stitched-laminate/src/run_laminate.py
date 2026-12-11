"""Drape a stitched two-ply laminate with the pretrained NeDO optimizer.

Adapted from experiment 001's run_sheet.py; adds the two-ply scene, the stitch bond,
and inter-ply separation metrics. Writes metrics.jsonl + rollout.npz (render.py
compatible, component_id 0 = bottom ply, 1 = top ply).

Usage:
  python run_laminate.py --config configs/laminate-0-90.yaml \
      --weights checkpoints/2026-12-05.pt --output results/laminate-0-90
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

from nedo.config import inference_weights, load_checkpoint, resolve_device
from nedo.nn.network import LearnedOptimizer
from nedo.solver.solver import Solver
from nedo.state import Control, State

from laminate import build_laminate, compose_energy, ply_separation


def build(cfg: dict, device):
    """Probe-compatible build: returns solver-ready pieces (mirrors run_sheet.build)."""
    model, solver_cfg, pin_targets, theta, sidx, sratio, V = build_laminate(cfg, device)
    return model, solver_cfg, pin_targets, theta, sidx, sratio, V


def make_solver(cfg, device, weights_path):
    model, solver_cfg, pin_targets, theta, sidx, sratio, V = build(cfg, device)
    weights = inference_weights(load_checkpoint(Path(weights_path).resolve()))
    network = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    network.load_state_dict(weights["network"])
    empty_body_faces = torch.empty((0, 3), dtype=torch.long, device=device)
    solver = Solver(model, network, empty_body_faces, config=solver_cfg, prescribe_pins=True)
    compose_energy(solver, model, cfg, theta, sidx, sratio, device)
    return solver, model, solver_cfg, pin_targets, V


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    device = resolve_device()
    torch.manual_seed(0)

    solver, model, solver_cfg, pin_targets, V = make_solver(cfg, device, args.weights)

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
                sep_max, sep_mean = ply_separation(state.positions, V)
                row = {
                    "step": state.frame,
                    "time": state.frame * dt,
                    "seconds": time.monotonic() - started,
                    "edge_p99": float(torch.quantile(ratio, 0.99)),
                    "edge_max": float(ratio.max()),
                    "bad_edge_fraction": float((ratio > 4).float().mean()),
                    "max_velocity": float(state.velocity.norm(dim=-1).max()),
                    "ply_separation_max": sep_max,
                    "ply_separation_mean": sep_mean,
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
            "weights": str(Path(args.weights).resolve()),
            "steps": state.frame,
            "total_steps": steps,
            "status": "failed" if failure else "complete",
            "failure": failure,
            "seconds": round(elapsed, 3),
            "n_vertices": len(model.rest),
            "n_faces": len(model.faces),
            "n_stitches": int(V),
            "iterations_per_step": solver_cfg.iterations,
            "ms_per_iteration": round(1000.0 * elapsed / max(state.frame * solver_cfg.iterations, 1), 4),
            "steps_per_second": round(state.frame / elapsed, 1),
        }
        positions = np.stack(positions_log)
        component_id = np.concatenate([np.zeros(V, dtype=np.int64), np.ones(V, dtype=np.int64)])
        np.savez(
            out / "rollout.npz",
            positions=positions,
            body_positions=np.zeros((len(positions), 0, 3), dtype=np.float32),
            faces=model.faces.cpu().numpy(),
            body_faces=np.zeros((0, 3), dtype=np.int64),
            component_id=component_id,
            saved_steps=np.array(saved_steps),
            times=np.array(saved_steps) * dt,
            dt=dt * save_stride,
            metadata_json=json.dumps(result),
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

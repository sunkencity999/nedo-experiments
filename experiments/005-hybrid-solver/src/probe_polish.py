"""Frozen-step diagnostic: GD+LS vs two-loop L-BFGS on one prepared incremental
problem (002-style probe, extended with the 005 L-BFGS polisher internals).

Settles with the learned optimizer, freezes one step, then runs K iterations of
each method from the identical prepared candidate, printing per-iteration
energy / residual / alpha / backtracks. For tuning the polisher, not a result.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, "/home/sunkencity999/builds/nedo")
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "003-stitched-laminate" / "src"))
sys.path.insert(0, str(_HERE.parent.parent / "001-orthotropic-ply" / "src"))

from nedo.config import resolve_device
from nedo.state import Control, State

from probe_convergence import total_energy, gradient_norms, snapshot_state
from run_hybrid import make_scene
from hybrid_steppers import _two_loop, _plateau_ls, _free_grad


def probe_gd(solver, state, iters):
    pinned = solver.model.pinned
    nfree = int((~pinned).sum())
    x = state.candidate.detach().clone()
    energy, terms = total_energy(solver, state, x)
    g, res = _free_grad(solver, state, x, pinned, nfree)
    alpha = 1e-4
    rows = []
    for it in range(iters):
        alpha = min(alpha * 2.0, 1.0)
        ok, x, energy, terms, g, res, alpha, bt, _ = _plateau_ls(
            solver, state, x, energy, terms, g, res, -g, alpha, pinned, nfree)
        rows.append({"it": it, "E": energy, "res": res, "alpha": alpha, "bt": bt,
                     "note": "" if ok else "lsfail"})
        if not ok:
            break
    return rows


def probe_lbfgs(solver, state, iters, m=8):
    pinned = solver.model.pinned
    nfree = int((~pinned).sum())
    x = state.candidate.detach().clone()
    energy, terms = total_energy(solver, state, x)
    g, res = _free_grad(solver, state, x, pinned, nfree)
    S, Y, rho = deque(maxlen=m), deque(maxlen=m), deque(maxlen=m)
    rows = []
    alpha0 = 1e-4
    for it in range(iters):
        d = _two_loop(g, S, Y, rho)
        note = ""
        if float((g * d).sum()) >= 0:
            d = -g; note = "notdescent"
        x_old, g_old = x, g
        alpha = 1.0 if S else alpha0
        ok, x, energy, terms, g, res, alpha, bt, _ = _plateau_ls(
            solver, state, x, energy, terms, g, res, d, alpha, pinned, nfree)
        if not ok and S:
            S.clear(); Y.clear(); rho.clear()
            note += "+histreset"
            ok, x, energy, terms, g, res, alpha, bt, _ = _plateau_ls(
                solver, state, x, energy, terms, g, res, -g, alpha0, pinned, nfree)
        rows.append({"it": it, "E": energy, "res": res, "alpha": alpha, "bt": bt,
                     "note": note if ok else note + "+lsfail"})
        if not ok:
            break
        s_vec = x - x_old; y_vec = g - g_old
        sy = float((s_vec * y_vec).sum())
        if sy > 1e-12:
            S.append(s_vec); Y.append(y_vec); rho.append(1.0 / sy)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--settle-steps", type=int, default=600)
    ap.add_argument("--iters", type=int, default=80)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["solver"]["cuda_graph"] = False
    device = resolve_device()
    torch.manual_seed(0)
    solver, model, solver_cfg, pin_targets, V = make_scene(cfg, device, args.weights)
    empty = torch.empty((0, 3), dtype=torch.float32, device=device)
    control = Control(empty, empty, pin_targets)

    state = State(model.rest.clone(), torch.zeros_like(model.rest))
    for _ in range(args.settle_steps):
        solver.step(state, control, compute_energy=False)
    print(f"settled {args.settle_steps} steps, max|v|="
          f"{float(state.velocity.norm(dim=-1).max()):.4f}", flush=True)

    frozen = snapshot_state(state)
    for name, fn in (("gd", probe_gd), ("lbfgs", probe_lbfgs)):
        st = snapshot_state(frozen)
        solver.prepare(st, control)
        rows = fn(solver, st, args.iters)
        print(f"--- {name} ---")
        for r in rows[:5] + rows[5::5] + [rows[-1]]:
            print(json.dumps(r))


if __name__ == "__main__":
    main()

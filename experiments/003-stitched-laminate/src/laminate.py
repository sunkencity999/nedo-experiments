"""Two-ply [0/90] laminate scene for NeDO: two coincident square sheets bonded by the
repo's StitchEnergy used as a dense inter-ply cohesive bond.

Reuses experiment 001's OrthoMembraneEnergy unchanged; the only new energy code is a
per-face ply angle (theta tensor broadcasts through fiber_frame_dm), so one ortho
membrane term covers both plies: bottom faces theta=0 deg, top faces theta=90 deg.

Bond formulation (repo's stitch energy, nedo/energy/stitch.py):
    row (i, j, k, r):  gap = (x_i - x_j) - r (x_k - x_j),  E = 1/2 k |gap|^2
With r = 0 this degenerates to a pure vertex-vertex spring x_i -> x_j (k inert).
We emit one row per vertex pair (top_v -> bottom_v), i.e. a dense cohesive bond over
the whole overlap, not just seams. Plies are built coincident (gap = 0) so the bond
energy is exactly zero at rest; cloth self-contact is disabled for laminate cases to
keep the contact solver out of the coincident-layer regime (noted in the report).
"""
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, "/home/sunkencity999/builds/nedo")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "001-orthotropic-ply" / "src"))

from nedo.config import Material, PhysicsConfig, SolverConfig
from nedo.energy import StitchEnergy
from nedo.model import ModelBuilder
from nedo.warp_utils import from_torch

from ortho_energy import OrthoMembraneEnergy, fiber_frame_dm
from run_sheet import build_sheet


class PerFaceThetaOrthoEnergy(OrthoMembraneEnergy):
    """OrthoMembraneEnergy with a per-face ply angle (radians, tensor of shape (F,))."""

    def __init__(self, base, model, *, e1, e2, nu12, g12, theta_face_rad,
                 fiber_dir_world=(1.0, 0.0, 0.0)):
        super().__init__(base, model, e1=e1, e2=e2, nu12=nu12, g12=g12,
                         fiber_dir_world=fiber_dir_world, theta_ply_deg=0.0)
        # fiber_frame_dm adds theta_ply to the per-face local-frame angle; a (F,)
        # tensor broadcasts, giving per-face Dm_eff = Dm^-1 R(theta_f + theta_ply_f).
        self._dm_eff = fiber_frame_dm(model, fiber_dir_world, theta_face_rad).contiguous()
        self._dm_wp = from_torch(self._dm_eff)


def build_laminate(cfg: dict, device):
    """Two stacked sheets (bottom indices [0, V), top [V, 2V)), 8 pinned corners.

    Returns model, solver_cfg, pin_targets, theta_face_rad, stitch_indices,
    stitch_ratios, V (vertices per ply).
    """
    sheet = cfg["sheet"]
    lam = cfg["laminate"]
    rest, faces, pin_mask, _ = build_sheet(sheet["n"], sheet["side"], sheet["height"], device)
    V, F = len(rest), len(faces)
    top_rest = rest.clone()
    top_rest[:, 1] += lam.get("gap", 0.0)
    rest2 = torch.cat([rest, top_rest])
    faces2 = torch.cat([faces, faces + V])
    pin_mask2 = torch.cat([pin_mask, pin_mask])
    pin_targets = rest2[pin_mask2].clone()

    material = Material(**cfg["stock_material"])
    physics = PhysicsConfig(**cfg["physics"])
    solver_cfg = SolverConfig(**cfg["solver"])
    model = ModelBuilder(rest2, faces2, pinned=pin_mask2).build(
        material, physics, filter_rings=solver_cfg.filter_rings)

    theta = torch.full((2 * F,), math.radians(lam["theta_bottom_deg"]),
                       dtype=rest.dtype, device=device)
    theta[F:] = math.radians(lam["theta_top_deg"])

    # Dense vertex-to-vertex bond rows (r = 0 -> k is inert but must be a valid index).
    idx = torch.arange(V, device=device)
    k = torch.where(idx + 1 < V, idx + 1, idx - 1)
    stitch_indices = torch.stack([idx + V, idx, k], dim=1).to(torch.long)
    stitch_ratios = torch.zeros(V, dtype=rest.dtype, device=device)
    return model, solver_cfg, pin_targets, theta, stitch_indices, stitch_ratios, V


def compose_energy(solver, model, cfg, theta, stitch_indices, stitch_ratios, device):
    """solver.energy = Stitch(PerFaceOrtho(base)) — StitchEnergy outermost so the
    CUDA-graph capture path (graph.py) recognizes and rebuilds it correctly."""
    energy = PerFaceThetaOrthoEnergy(solver.energy, model, theta_face_rad=theta,
                                     **cfg["ortho"])
    stiffness = float(cfg["laminate"]["stitch_stiffness"])
    if stiffness > 0.0:
        empty_ids = torch.empty(0, dtype=torch.long, device=device)
        energy = StitchEnergy(energy, stitch_indices, stitch_ratios, stiffness,
                              empty_ids, 0.0)
    solver.energy = energy
    return energy


def ply_separation(positions: torch.Tensor, V: int):
    """Inter-ply bond gap statistics: distance between paired vertices."""
    d = (positions[V:] - positions[:V]).norm(dim=-1)
    return float(d.max()), float(d.mean())

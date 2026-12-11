"""Finite-difference validation of the orthotropic membrane kernels (standalone, no solver).

Checks: (1) analytic gradient vs central differences on a random perturbed sheet;
(2) isotropic parameterization matches rotation-invariance (energy identical for any theta);
(3) orthotropic energy is NOT rotation-invariant (sanity that anisotropy is live).
"""
import math
import sys
from pathlib import Path

import torch
import warp as wp

sys.path.insert(0, "/home/sunkencity999/builds/nedo")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from nedo.config import Material, PhysicsConfig
from nedo.model import ModelBuilder
from nedo.warp_utils import from_torch, warp_stream

from ortho_energy import OrthoMembraneEnergy, _ortho_energy, _ortho_gradient, fiber_frame_dm, plane_stress_stiffness
from run_sheet import build_sheet


class Harness:
    def __init__(self, model, e1, e2, nu12, g12, theta_deg):
        self.model = model
        self.c = plane_stress_stiffness(e1, e2, nu12, g12)
        self.faces = model.faces.to(torch.int32).contiguous()
        self.dm = fiber_frame_dm(model, (1.0, 0.0, 0.0), math.radians(theta_deg))
        self.area = model.face_area.contiguous()

    def energy(self, x):
        values = x.new_empty(len(self.faces))
        wp.launch(_ortho_energy, len(self.faces),
                  inputs=[from_torch(x, dtype=wp.vec3), from_torch(self.faces),
                          from_torch(self.dm), from_torch(self.area), *self.c, from_torch(values)],
                  stream=warp_stream(x.device))
        torch.cuda.synchronize()
        return values.sum()

    def gradient(self, x):
        g = torch.zeros_like(x)
        wp.launch(_ortho_gradient, len(self.faces),
                  inputs=[from_torch(x, dtype=wp.vec3), from_torch(self.faces),
                          from_torch(self.dm), from_torch(self.area), *self.c,
                          from_torch(g, dtype=wp.vec3)],
                  stream=warp_stream(x.device))
        torch.cuda.synchronize()
        return g


def main():
    wp.init()
    device = torch.device("cuda")
    torch.manual_seed(7)
    rest, faces, pin_mask, _ = build_sheet(9, 1.0, 0.0, device)
    model = ModelBuilder(rest, faces, pinned=pin_mask).build(Material(), PhysicsConfig())

    x = (rest + 0.03 * torch.randn_like(rest)).double().float()  # moderately strained state
    h = Harness(model, 200.0, 40.0, 0.3, 20.0, 30.0)

    # 1) finite differences (float32 kernels, use eps tuned for fp32)
    g = h.gradient(x)
    eps = 3e-4
    idx = torch.randint(0, len(x), (20,))
    max_rel = 0.0
    for i in idx.tolist():
        for d in range(3):
            xp = x.clone(); xp[i, d] += eps
            xm = x.clone(); xm[i, d] -= eps
            fd = (h.energy(xp) - h.energy(xm)) / (2 * eps)
            an = g[i, d]
            rel = abs(float(fd - an)) / max(abs(float(fd)), abs(float(an)), 1e-3)
            max_rel = max(max_rel, rel)
    print(f"FD check: max relative error over 60 components = {max_rel:.3e}")
    assert max_rel < 2e-2, "finite-difference mismatch"

    # 2) isotropic => theta-invariant
    e_iso = 40.0
    g_iso = e_iso / (2 * (1 + 0.3))
    e_a = Harness(model, e_iso, e_iso, 0.3, g_iso, 0.0).energy(x)
    e_b = Harness(model, e_iso, e_iso, 0.3, g_iso, 37.0).energy(x)
    print(f"iso theta-invariance: E(0deg)={float(e_a):.6f} E(37deg)={float(e_b):.6f} "
          f"rel diff={abs(float(e_a - e_b)) / abs(float(e_a)):.3e}")
    assert abs(float(e_a - e_b)) / abs(float(e_a)) < 1e-4

    # 3) orthotropic => theta-dependent
    o_a = Harness(model, 200.0, 40.0, 0.3, 20.0, 0.0).energy(x)
    o_b = Harness(model, 200.0, 40.0, 0.3, 20.0, 45.0).energy(x)
    print(f"ortho theta-dependence: E(0deg)={float(o_a):.6f} E(45deg)={float(o_b):.6f}")
    assert abs(float(o_a - o_b)) / abs(float(o_a)) > 1e-3

    # 4) zero at rest
    e_rest = h.energy(rest)
    print(f"rest energy = {float(e_rest):.3e}")
    assert abs(float(e_rest)) < 1e-8
    print("ALL GRADIENT TESTS PASSED")


if __name__ == "__main__":
    main()

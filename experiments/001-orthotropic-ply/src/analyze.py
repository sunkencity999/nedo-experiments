"""Post-process rollouts: anisotropy sag metrics, profile plot, convergence plot, stills.

Outputs into results/: anisotropy.json, sag_profiles.png, convergence.png,
and per-scene final-frame stills frames/<case>_final.png (pyvista off-screen).
"""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
CASES = ["iso-control", "stock-control", "ply-0deg", "ply-45deg", "ply-0deg-20to1"]
N = 65


def load_final(case):
    data = np.load(RESULTS / case / "rollout.npz")
    return data["positions"][-1].reshape(N, N, 3), data["faces"]


def sag_metrics(grid):
    """grid[i, j] = vertex at x-index i, z-index j. Sheet pinned at 4 corners, rest y=0.8."""
    y0 = 0.8
    mid = N // 2
    center = y0 - grid[mid, mid, 1]
    # Boundary edge midpoints: x-parallel edges are j=0 and j=N-1 (varying i).
    x_edge_mid = y0 - 0.5 * (grid[mid, 0, 1] + grid[mid, -1, 1])
    z_edge_mid = y0 - 0.5 * (grid[0, mid, 1] + grid[-1, mid, 1])
    # Diagonal quarter points (diag A: i=j runs corner->corner; diag B: i=N-1-j).
    q = N // 4
    diag_a = y0 - 0.5 * (grid[q, q, 1] + grid[-1 - q, -1 - q, 1])
    diag_b = y0 - 0.5 * (grid[q, -1 - q, 1] + grid[-1 - q, q, 1])
    return {
        "center_sag": float(center),
        "x_edge_midpoint_sag": float(x_edge_mid),
        "z_edge_midpoint_sag": float(z_edge_mid),
        "edge_sag_ratio_x_over_z": float(x_edge_mid / z_edge_mid),
        "diag_ij_quarter_sag": float(diag_a),
        "diag_cross_quarter_sag": float(diag_b),
        "diag_sag_ratio": float(diag_a / diag_b),
    }


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = {}
    grids = {}
    for case in CASES:
        grid, _ = load_final(case)
        grids[case] = grid
        report[case] = sag_metrics(grid)
    (RESULTS / "anisotropy.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    # Sag profile plot: boundary edge profiles (x-parallel edge j=0 vs z-parallel edge i=0)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    u = np.linspace(-0.5, 0.5, N)
    for ax, case in zip(axes, ["iso-control", "ply-0deg", "ply-45deg"]):
        g = grids[case]
        ax.plot(u, g[:, 0, 1], label="edge ∥ x (fiber dir for 0°)", lw=2)
        ax.plot(u, g[0, :, 1], label="edge ∥ z (transverse)", lw=2, ls="--")
        mid = N // 2
        ax.plot(u, g[:, mid, 1], label="centerline ∥ x", lw=1, alpha=0.6)
        ax.plot(u, g[mid, :, 1], label="centerline ∥ z", lw=1, alpha=0.6, ls="--")
        ax.set_title(case)
        ax.set_xlabel("position along line [m]")
    axes[0].set_ylabel("height y [m]")
    axes[0].legend(fontsize=8)
    fig.suptitle("Final drape profiles — orthotropic StVK membrane, pretrained NeDO optimizer")
    fig.tight_layout()
    fig.savefig(RESULTS / "sag_profiles.png", dpi=140)

    # Convergence plot from probes
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"iso-control": "C0", "ply-0deg": "C1", "ply-45deg": "C2", "ply-0deg-20to1": "C3"}
    for case in ["iso-control", "ply-0deg", "ply-45deg", "ply-0deg-20to1"]:
        p = json.loads((RESULTS / case / "probe.json").read_text())
        for method, style in (("learned", "-"), ("gradient_descent", ":")):
            rows = p[method]
            its = [r["iteration"] for r in rows]
            g = [r["grad_norm"] for r in rows]
            e0 = min(r["energy"] for r in p["learned"] + p["gradient_descent"])
            de = [max(r["energy"] - e0, 1e-12) for r in rows]
            label = f"{case} ({'NeDO' if method == 'learned' else 'GD+LS'})"
            axes[0].semilogy(its, g, style, color=colors[case], label=label, lw=1.6)
            axes[1].semilogy(its, de, style, color=colors[case], lw=1.6)
    axes[0].set_title("gradient norm ‖∇E‖₂ (free vertices)")
    axes[1].set_title("energy suboptimality E − E*")
    for ax in axes:
        ax.set_xlabel("optimizer iteration")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("Pretrained NeDO vs gradient descent w/ line search — unseen orthotropic energies")
    fig.tight_layout()
    fig.savefig(RESULTS / "convergence.png", dpi=140)

    # Stills
    import pyvista as pv
    frames_dir = RESULTS / "frames"
    frames_dir.mkdir(exist_ok=True)
    for case in CASES:
        grid, faces = load_final(case)
        verts = grid.reshape(-1, 3)
        cells = np.column_stack([np.full(len(faces), 3), faces]).ravel()
        mesh = pv.PolyData(verts, cells)
        mesh["sag"] = 0.8 - verts[:, 1]
        plot = pv.Plotter(window_size=(900, 900), off_screen=True)
        plot.set_background("#ffffff")
        plot.add_mesh(mesh, scalars="sag", cmap="viridis", clim=[0.0, 0.45],
                      smooth_shading=True, scalar_bar_args={"title": "sag [m]"})
        center = np.array([0.0, 0.55, 0.0])
        plot.camera_position = [center + np.array([1.1, 0.9, 1.1]), center, (0, 1, 0)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 0.62
        plot.enable_anti_aliasing("ssaa")
        plot.screenshot(frames_dir / f"{case}_final.png")
        plot.close()
        # top view (sag contours show anisotropy direction clearly)
        plot = pv.Plotter(window_size=(900, 900), off_screen=True)
        plot.set_background("#ffffff")
        plot.add_mesh(mesh, scalars="sag", cmap="viridis", clim=[0.0, 0.45],
                      smooth_shading=True, show_scalar_bar=False)
        plot.camera_position = [center + np.array([0.0, 2.2, 0.001]), center, (0, 0, -1)]
        plot.enable_parallel_projection()
        plot.camera.parallel_scale = 0.58
        plot.screenshot(frames_dir / f"{case}_top.png")
        plot.close()
    print("stills written to", frames_dir)


if __name__ == "__main__":
    main()

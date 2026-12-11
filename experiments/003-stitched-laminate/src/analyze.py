"""Post-process experiment 003: quasi-isotropy sag table, bond-fidelity plot,
convergence plot, and side-by-side renders (single 0deg | single 90deg | [0/90] laminate).

Outputs into results/: laminate.json, bond_separation.png, convergence.png,
frames/<case>_{persp,top}.png, frames/money_shot.png.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "001-orthotropic-ply" / "src"))
from analyze import sag_metrics  # noqa: E402  (001's pure sag function, N=65)

RESULTS = Path(__file__).resolve().parent.parent / "results"
N = 65
SINGLES = ["single-0deg", "single-90deg"]
LAMINATES = ["laminate-0-90", "laminate-k100", "laminate-weak-bond", "laminate-it50"]


def final_positions(case):
    data = np.load(RESULTS / case / "rollout.npz")
    return data["positions"][-1], data["faces"]


def case_grids(case):
    """Return list of (label, grid) plies for a case."""
    p, _ = final_positions(case)
    if case in SINGLES:
        return [(case, p.reshape(N, N, 3))]
    V = p.shape[0] // 2
    return [(f"{case}/bottom(0deg)", p[:V].reshape(N, N, 3)),
            (f"{case}/top(90deg)", p[V:].reshape(N, N, 3))]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = {}
    for case in SINGLES + LAMINATES:
        for label, grid in case_grids(case):
            report[label] = sag_metrics(grid)
        rows = [json.loads(l) for l in (RESULTS / case / "metrics.jsonl").read_text().splitlines()]
        final = rows[-1]
        entry = report[case] if case in SINGLES else report[f"{case}/bottom(0deg)"]
        entry["final_max_velocity"] = final["max_velocity"]
        entry["edge_p99_final"] = final["edge_p99"]
        entry["bad_edge_fraction_max"] = max(r["bad_edge_fraction"] for r in rows)
        if "ply_separation_max" in final:
            entry["ply_separation_final_max_mm"] = final["ply_separation_max"] * 1000
            entry["ply_separation_final_mean_mm"] = final["ply_separation_mean"] * 1000
            entry["ply_separation_peak_mm"] = max(r["ply_separation_max"] for r in rows) * 1000
    (RESULTS / "laminate.json").write_text(json.dumps(report, indent=2))

    # Bond fidelity over time
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for case, color in zip(LAMINATES, ["C0", "C2", "C1", "C3"]):
        rows = [json.loads(l) for l in (RESULTS / case / "metrics.jsonl").read_text().splitlines()]
        t = [r["time"] for r in rows]
        axes[0].plot(t, [r["ply_separation_max"] * 1000 for r in rows], color=color, lw=1.8, label=case)
        axes[1].plot(t, [r["ply_separation_mean"] * 1000 for r in rows], color=color, lw=1.8, label=case)
    axes[0].set_title("max inter-ply separation [mm]")
    axes[1].set_title("mean inter-ply separation [mm]")
    for ax in axes:
        ax.set_xlabel("time [s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Bond fidelity — stitch energy as inter-ply cohesive bond (4,225 vertex-pair bonds)")
    fig.tight_layout()
    fig.savefig(RESULTS / "bond_separation.png", dpi=140)

    # Convergence plot (probes that exist)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for case, color in (("single-0deg", "C0"), ("laminate-0-90", "C1"), ("laminate-weak-bond", "C2")):
        probe = RESULTS / case / "probe.json"
        if not probe.exists():
            continue
        p = json.loads(probe.read_text())
        for method, style in (("learned", "-"), ("gradient_descent", ":")):
            rows = p[method]
            ax.semilogy([r["iteration"] for r in rows], [r["grad_norm"] for r in rows],
                        style, color=color, lw=1.7,
                        label=f"{case} ({'NeDO' if method == 'learned' else 'GD+LS'})")
    ax.set_xlabel("optimizer iteration")
    ax.set_ylabel("free-vertex ‖∇E‖₂")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("Frozen-step convergence: two coupled anisotropic plies + bond, zero-shot")
    fig.tight_layout()
    fig.savefig(RESULTS / "convergence.png", dpi=140)

    # Renders
    import pyvista as pv
    frames = RESULTS / "frames"
    frames.mkdir(exist_ok=True)
    center = np.array([0.0, 0.55, 0.0])

    def render(case, fname_stem):
        p, faces = final_positions(case)
        plotters = []
        for view, campos, up, pscale in (
            ("persp", center + np.array([1.1, 0.9, 1.1]), (0, 1, 0), 0.62),
            ("top", center + np.array([0.0, 2.2, 0.001]), (0, 0, -1), 0.58),
        ):
            plot = pv.Plotter(window_size=(900, 900), off_screen=True)
            plot.set_background("#ffffff")
            if case in SINGLES:
                parts = [(p, faces, None)]
            else:
                V = p.shape[0] // 2
                parts = [(p[:V], faces[: len(faces) // 2], None),
                         (p[V:], faces[len(faces) // 2:] - V, None)]
            for verts, fcs, _ in parts:
                cells = np.column_stack([np.full(len(fcs), 3), fcs]).ravel()
                mesh = pv.PolyData(verts.copy(), cells)
                mesh["sag"] = 0.8 - verts[:, 1]
                plot.add_mesh(mesh, scalars="sag", cmap="viridis", clim=[0.0, 0.45],
                              smooth_shading=True, show_scalar_bar=False)
            plot.camera_position = [campos, center, up]
            plot.enable_parallel_projection()
            plot.camera.parallel_scale = pscale
            if view == "persp":
                plot.enable_anti_aliasing("ssaa")
            plot.screenshot(frames / f"{fname_stem}_{view}.png")
            plot.close()

    for case in SINGLES + LAMINATES:
        render(case, case)

    # Money shot: three top views side by side with sag annotations
    from PIL import Image, ImageDraw, ImageFont
    trio = ["single-0deg", "single-90deg", "laminate-it50"]
    titles = ["single ply 0\u00b0", "single ply 90\u00b0", "[0/90] stitched laminate"]
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    imgs = [Image.open(frames / f"{c}_top.png") for c in trio]
    w, h = imgs[0].size
    canvas = Image.new("RGB", (w * 3 + 40, h + 90), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (img, title, c) in enumerate(zip(imgs, titles, trio)):
        canvas.paste(img, (k * (w + 20), 80))
        key = c if c in SINGLES else f"{c}/bottom(0deg)"
        ratio = report[key]["edge_sag_ratio_x_over_z"]
        draw.text((k * (w + 20) + 40, 22), f"{title}   sag ratio x/z = {ratio:.2f}", fill="black", font=font)
    canvas.save(frames / "money_shot.png")

    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()

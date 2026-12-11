"""Post-process experiment 004: Q1 hold-compare plots (gap + energy bookkeeping,
learned vs GD), Q2 bending sweep plots (gap growth / max gap / sag ratio vs
edge_ke with learned-vs-GD control lines), sweep table, and blister renders
(sep heatmaps, exaggerated cross-sections, 3D exaggerated-gap money shot).

Outputs into results/: q1_hold_compare.png, q2_bending_sweep.png, sweep.json,
frames/{sepmap_*.png, money_shot.png, blister3d_*.png}.
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "001-orthotropic-ply" / "src"))
from analyze import sag_metrics  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
FRAMES = RESULTS / "frames"
N = 65
BEND_KES = ["5e-05", "0.0005", "0.0016", "0.005", "0.016", "0.05", "0.16", "0.5"]
HOLD = RESULTS / "hold-compare"
SETTLE_S, HOLD_S = 5.0, 5.0
FIT_LO = 6.0  # growth fit window [6, 10] s — past branch/settle transients
EXAG = 20.0


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def fit_growth(rows, t_lo=FIT_LO):
    pts = [(r["time"], r["ply_separation_max"]) for r in rows if r["time"] >= t_lo]
    if len(pts) < 3:
        return float("nan")
    t, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return float(np.polyfit(t, y, 1)[0] * 1000)  # mm/s


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FRAMES.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ Q1 ----
    summary = json.loads((HOLD / "hold_compare.json").read_text())
    branches = ["learned-hold", "gd-hold", "gd-hold-wc", "gd-full"]
    colors = {"settle": "0.6", "learned-hold": "C3", "gd-hold": "C0",
              "gd-hold-wc": "C9", "gd-full": "C2"}
    labels = {"settle": "shared settle (learned)",
              "learned-hold": "learned optimizer hold",
              "gd-hold": f"GD+LS hold (iteration-fair, {summary['iters_per_step']} it)",
              "gd-hold-wc": f"GD+LS hold (wall-clock-fair, {summary.get('wallclock_fair_gd_iters','?')} it)",
              "gd-full": "GD+LS from rest (no learned update anywhere)"}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for name in ["settle"] + branches:
        p = HOLD / f"metrics-{name}.jsonl"
        if not p.exists():
            continue
        rows = rows_of(p)
        t = [r["time"] for r in rows]
        axes[0].plot(t, [r["ply_separation_max"] * 1000 for r in rows],
                     color=colors[name], lw=1.8, label=labels[name])
    axes[0].axvspan(SETTLE_S, SETTLE_S + HOLD_S, color="0.93", zorder=0)
    axes[0].set_title("max inter-ply gap [mm]")
    axes[0].set_xlabel("time [s]")
    axes[0].legend(fontsize=7.5)

    # energy bookkeeping during the hold: elastic terms, learned vs GD
    for ax, term, title in ((axes[1], "ortho_membrane", "ortho membrane energy"),
                            (axes[2], "stitch", "bond (stitch) energy")):
        for name in ("learned-hold", "gd-hold", "gd-full"):
            p = HOLD / f"metrics-{name}.jsonl"
            if not p.exists():
                continue
            rows = [r for r in rows_of(p) if r["time"] >= SETTLE_S]
            ax.plot([r["time"] for r in rows], [r["energy"][term] for r in rows],
                    color=colors[name], lw=1.8, label=labels[name])
        ax.set_title(title + " during hold")
        ax.set_xlabel("time [s]")
        ax.legend(fontsize=7.5)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Q1 — who injects the energy? Matched static holds from one settled state "
                 "(stitched [0/90], k=1000, same incremental potential)")
    fig.tight_layout()
    fig.savefig(RESULTS / "q1_hold_compare.png", dpi=140)

    # ------------------------------------------------------------------ Q2 ----
    sweep = {}
    for ke in BEND_KES:
        case = f"bend-{ke}"
        d = RESULTS / case
        if not (d / "result.json").exists():
            sweep[case] = {"status": "missing"}
            continue
        res = json.loads((d / "result.json").read_text())
        rows = rows_of(d / "metrics.jsonl")
        data = np.load(d / "rollout.npz")
        pos = data["positions"][-1]
        V = pos.shape[0] // 2
        sag = sag_metrics(pos[:V].reshape(N, N, 3))
        hold_rows = [r for r in rows if r["time"] >= FIT_LO]
        sweep[case] = {
            "edge_ke": float(ke),
            "status": res["status"],
            "ms_per_iteration": res["ms_per_iteration"],
            "growth_mm_per_s": fit_growth(rows),
            "gap_max_mm": max(r["ply_separation_max"] for r in rows) * 1000,
            "gap_final_mm": rows[-1]["ply_separation_max"] * 1000,
            "gap_final_mean_mm": rows[-1]["ply_separation_mean"] * 1000,
            "sag_ratio": sag["edge_sag_ratio_x_over_z"],
            "center_sag": sag["center_sag"],
            "final_max_velocity": rows[-1]["max_velocity"],
            "edge_p99_final": rows[-1]["edge_p99"],
            "bad_edge_fraction_max": max(r["bad_edge_fraction"] for r in rows),
            "ortho_drift_hold": (hold_rows[-1]["energy"]["ortho_membrane"]
                                 - hold_rows[0]["energy"]["ortho_membrane"]) if hold_rows else None,
            "bending_final": rows[-1]["energy"]["bending"],
        }
    g1 = summary["growth_fits"]
    sweep["_controls"] = {k: g1[k] for k in g1 if g1[k]}
    (RESULTS / "sweep.json").write_text(json.dumps(sweep, indent=2))

    kes = [float(k) for k in BEND_KES if sweep[f"bend-{k}"].get("status") == "complete"]
    cases = [f"bend-{k}" for k in BEND_KES if sweep[f"bend-{k}"].get("status") == "complete"]
    growth = [sweep[c]["growth_mm_per_s"] for c in cases]
    gapmax = [sweep[c]["gap_max_mm"] for c in cases]
    sagr = [sweep[c]["sag_ratio"] for c in cases]
    vel = [sweep[c]["final_max_velocity"] for c in cases]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    ax = axes[0]
    ax.semilogx(kes, growth, "o-", color="C3", lw=2, label="learned, bending swept")
    if g1.get("learned-hold"):
        ax.axhline(g1["learned-hold"]["growth_mm_per_s"], color="C3", ls="--", lw=1.2,
                   label="learned control (stock bending, no graph)")
    if g1.get("gd-hold"):
        ax.axhline(g1["gd-hold"]["growth_mm_per_s"], color="C0", ls="--", lw=1.2,
                   label="GD+LS control (stock bending)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("gap growth rate during hold [mm/s]")
    ax.set_title("optimizer-injected delamination rate vs bending")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.loglog(kes, gapmax, "o-", color="C1", lw=2, label="max gap over 10 s")
    ax.loglog(kes, [sweep[c]["gap_final_mm"] for c in cases], "s--", color="C4",
              lw=1.5, label="final gap (t=10 s)")
    ax.axhline(1.0, color="k", ls=":", lw=1, label="1 mm criterion (003 scoping)")
    ax.set_ylabel("max inter-ply gap [mm]")
    ax.set_title("blister amplitude vs bending")
    ax.legend(fontsize=7.5)

    ax = axes[2]
    ax.semilogx(kes, sagr, "o-", color="C2", lw=2, label="edge-sag ratio x/z (bottom ply)")
    ax.axhspan(0.99, 1.10, color="C2", alpha=0.12, label="003 laminate range")
    ax.axhline(1.0, color="k", lw=0.6)
    ax2 = ax.twinx()
    ax2.semilogx(kes, vel, "^:", color="0.4", lw=1.2, label="final max |v| [m/s]")
    ax2.set_ylabel("final max velocity [m/s]", color="0.4")
    ax2.set_yscale("log")
    ax.set_ylabel("sag ratio")
    ax.set_title("drape fidelity + settling vs bending")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("edge_ke (hinge bending stiffness)")
    fig.suptitle("Q2 — pricing the blister out of the null space: bending sweep on the "
                 "delaminating config (k=1000, 50 it/step, 10 s)")
    fig.tight_layout()
    fig.savefig(RESULTS / "q2_bending_sweep.png", dpi=140)

    # -------------------------------------------------------------- renders ----
    def gap_field(case):
        data = np.load(RESULTS / case / "rollout.npz")
        pos = data["positions"][-1]
        V = pos.shape[0] // 2
        return pos, V, np.linalg.norm(pos[V:] - pos[:V], axis=1)

    worst = "bend-0.0005"
    # pick the suppressed case: smallest max-gap among bounded+faithful, else min gap
    ok = [c for c in cases if sweep[c]["gap_max_mm"] < 1.0 and 0.9 < sweep[c]["sag_ratio"] < 1.15
          and sweep[c]["final_max_velocity"] < 0.01]
    best = min(ok or cases, key=lambda c: sweep[c]["gap_max_mm"])
    (RESULTS / "best_case.json").write_text(json.dumps(
        {"best": best, "candidates_ok": ok, "worst": worst}, indent=2))

    # sep heatmaps + exaggerated cross-sections, one 2x2 money shot
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    pw, Vw, gw = gap_field(worst)
    pb, Vb, gb = gap_field(best)
    vmax = gw.max() * 1000
    for col, (case, p, V, g) in enumerate(((worst, pw, Vw, gw), (best, pb, Vb, gb))):
        ax = axes[0][col]
        im = ax.imshow(g.reshape(N, N).T * 1000, origin="lower", cmap="inferno",
                       vmin=0, vmax=vmax, extent=[0, 1, 0, 1])
        ax.set_title(f"{case}: inter-ply gap at t=10 s  "
                     f"(max {sweep[case]['gap_max_mm']:.2f} mm)")
        plt.colorbar(im, ax=ax, label="gap [mm]", shrink=0.85)
        # cross-section through the worst row of THIS case
        gi = np.unravel_index(np.argmax(g), (N, N))
        row_j = int(np.unravel_index(np.argmax(gw), (N, N))[1])  # same row both cases
        bot = p[:V].reshape(N, N, 3)[:, row_j]
        top = p[V:].reshape(N, N, 3)[:, row_j]
        ax.axhline(row_j / (N - 1), color="cyan", lw=1, ls="--")
        ax = axes[1][col]
        ax.plot(bot[:, 0], bot[:, 1], "-", color="C0", lw=1.6, label="bottom ply (0°)")
        ax.plot(top[:, 0], bot[:, 1] + (top[:, 1] - bot[:, 1]) * EXAG, "-",
                color="C3", lw=1.3, label=f"top ply (90°), gap ×{EXAG:.0f}")
        ax.set_title(f"{case}: cross-section at dashed line (vertical gap exaggerated ×{EXAG:.0f})")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("The blister mode — optimizer-injected sub-element delamination at its worst "
                 f"(stock bending, left) vs suppressed ({best}, right); k=1000, 50 it/step")
    fig.tight_layout()
    fig.savefig(FRAMES / "money_shot.png", dpi=140)

    # 3D exaggerated-gap renders (pyvista)
    import pyvista as pv
    for case, p, V, g in ((worst, pw, Vw, gw), (best, pb, Vb, gb)):
        faces = np.load(RESULTS / case / "rollout.npz")["faces"]
        fb = faces[: len(faces) // 2]
        top_exag = p[:V] + (p[V:] - p[:V]) * EXAG
        plot = pv.Plotter(window_size=(1100, 850), off_screen=True)
        plot.set_background("#ffffff")
        cells = np.column_stack([np.full(len(fb), 3), fb]).ravel()
        bot_mesh = pv.PolyData(p[:V].copy(), cells)
        plot.add_mesh(bot_mesh, color="#9ecae1", smooth_shading=True, opacity=0.55)
        top_mesh = pv.PolyData(top_exag, cells)
        top_mesh["gap_mm"] = g * 1000
        plot.add_mesh(top_mesh, scalars="gap_mm", cmap="inferno", clim=[0, vmax],
                      smooth_shading=True, scalar_bar_args={"title": "gap [mm]"})
        center = np.array([0.0, 0.55, 0.0])
        plot.camera_position = [center + np.array([1.2, 0.8, 1.2]), center, (0, 1, 0)]
        plot.enable_anti_aliasing("ssaa")
        plot.screenshot(FRAMES / f"blister3d_{case}.png")
        plot.close()

    table = {c: {k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in sweep[c].items()} for c in cases}
    print(json.dumps(table, indent=2))
    print("best:", best)


if __name__ == "__main__":
    main()

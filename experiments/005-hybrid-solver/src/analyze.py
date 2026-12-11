"""Post-process experiment 005: per-scene convergence curves (residual + velocity
vs wall-clock, the money shot on the laminate), switch-point sensitivity, summary
tables, and a final-state gap render.

Outputs into results/: money_convergence.png, switch_sensitivity.png,
scene_sheets.png, summary_table.json, frames/final3d_*.png.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "001-orthotropic-ply" / "src"))
from analyze import sag_metrics  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
FRAMES = RESULTS / "frames"
N = 65
ELASTIC_KEYS = ("stretching", "bending", "cloth_contact", "ortho_membrane", "stitch")
SCENES = ["laminate-stock", "sheet-20", "sheet-100", "iso-control",
          "laminate-qs", "laminate-floor"]
LABELS = {
    "learned-full": "pure learned",
    "learned-full-it50": "pure learned, 50 it/step",
    "gd-full": "pure classical (GD+LS from rest)",
    "lbfgs-full": "pure classical (L-BFGS from rest)",
}
COLORS = {
    "learned-full": "C3", "learned-full-it50": "C1", "gd-full": "C0",
    "lbfgs-full": "C9",
    "hybrid-gd-s2": "C2", "hybrid-lbfgs-s2": "C8",
    "hybrid-lbfgs-s1": "C4", "hybrid-lbfgs-s3": "C5", "hybrid-lbfgs-s5": "C6",
    "hybrid-gd-s5": "C7",
}


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def elastic(row):
    return sum(row["energy"].get(k, 0.0) for k in ELASTIC_KEYS)


def sustained_statics(rows, res_tol, vel_tol):
    """First check time from which res<=tol AND v<=vel_tol hold to the end."""
    ok = [(r.get("residual_rms") is not None and r["residual_rms"] <= res_tol
           and r["max_velocity"] <= vel_tol) for r in rows]
    first = None
    for i in range(len(rows) - 1, -1, -1):
        if not ok[i]:
            break
        first = i
    if first is None:
        return None
    return {"time": rows[first]["time"], "wallclock_s": rows[first]["wallclock_s"]}


def branch_stats(scene_dir, name, summary, res_tol, vel_tol, is_laminate):
    rows = rows_of(scene_dir / f"metrics-{name}.jsonl")
    perf = summary["branches"][name]
    last = rows[-1]
    t_end = last["time"]
    hold = [r for r in rows if r["time"] >= t_end - 4.0]  # final 4 s window
    el = [elastic(r) for r in hold]
    stats = {
        "wallclock_total_s": perf["wallclock_total_s"],
        "inner_iterations_total": perf["inner_iterations_total"],
        "prefix_wallclock_s": perf.get("prefix_wallclock_s"),
        "switch_time_s": perf.get("switch_time_s"),
        "final_residual_rms": last.get("residual_rms"),
        "final_max_velocity": last["max_velocity"],
        "min_residual_rms": min(r["residual_rms"] for r in rows
                                if r.get("residual_rms") is not None),
        "statics_grade": sustained_statics(rows, res_tol, vel_tol),
        "elastic_drift_final4s": el[-1] - el[0] if len(el) > 1 else None,
        "elastic_max_rise_final4s": (max(b - a for a, b in zip(el, el[1:]))
                                     if len(el) > 1 else None),
    }
    if is_laminate:
        stats["gap_final_mm"] = last["ply_separation_max"] * 1000
        stats["gap_final_mean_mm"] = last["ply_separation_mean"] * 1000
        stats["gap_max_mm"] = max(r["ply_separation_max"] for r in rows) * 1000
        if perf.get("switch_time_s") is not None:
            pol = [r for r in rows]  # hybrid metrics only contain the polish phase
            stats["gap_max_polish_mm"] = max(r["ply_separation_max"] for r in pol) * 1000
    pos_file = scene_dir / f"positions-{name}.npy"
    if pos_file.exists():
        pos = np.load(pos_file)
        V = pos.shape[0] // 2 if is_laminate else pos.shape[0]
        sag = sag_metrics(pos[:V].reshape(N, N, 3))
        stats["sag_ratio"] = sag["edge_sag_ratio_x_over_z"]
        stats["center_sag"] = sag["center_sag"]
    return stats, rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FRAMES.mkdir(exist_ok=True)
    table = {}
    all_rows = {}

    for scene in SCENES:
        d = RESULTS / scene
        if not (d / "summary.json").exists():
            table[scene] = {"status": "missing"}
            continue
        summary = json.loads((d / "summary.json").read_text())
        res_tol, vel_tol = summary["res_tol_N_rms"], summary["vel_tol_m_s"]
        is_lam = summary["scene"] == "laminate"
        table[scene] = {"res_tol_N_rms": res_tol, "vel_tol_m_s": vel_tol,
                        "mean_free_vertex_weight_N": summary["mean_free_vertex_weight_N"],
                        "branches": {}}
        for name in summary["branches"]:
            stats, rows = branch_stats(d, name, summary, res_tol, vel_tol, is_lam)
            table[scene]["branches"][name] = stats
            all_rows[(scene, name)] = rows

    (RESULTS / "summary_table.json").write_text(json.dumps(table, indent=2))

    # ------------------------------------------------- money shot: laminate ----
    scene = "laminate-stock"
    if "branches" in table[scene]:
        res_tol = table[scene]["res_tol_N_rms"]
        vel_tol = table[scene]["vel_tol_m_s"]
        money = [("laminate-stock", "learned-full", None, "C3"),
                 ("laminate-stock", "gd-full", None, "C0"),
                 ("laminate-stock", "hybrid-gd-s2", None, "C2"),
                 ("laminate-stock", "hybrid-lbfgs-s2", None, "C8"),
                 ("laminate-qs", "hybrid-qs-lbfgs-s2",
                  "hybrid: learned→quasi-static L-BFGS @ t=2 s", "C6")]
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
        for mscene, name, lbl0, c in money:
            if (mscene, name) not in all_rows:
                continue
            rows = all_rows[(mscene, name)]
            lbl = lbl0 or LABELS.get(name) or (
                f"hybrid: learned→{name.split('-')[1].upper()}"
                f" @ t={name.split('-s')[1]} s")
            wc = [r["wallclock_s"] for r in rows]
            axes[0].semilogy(wc, [r["residual_rms"] for r in rows], color=c, lw=1.8, label=lbl)
            axes[1].semilogy(wc, [r["max_velocity"] for r in rows], color=c, lw=1.8, label=lbl)
            axes[2].semilogy(wc, [r["ply_separation_max"] * 1000 for r in rows],
                             color=c, lw=1.8, label=lbl)
        axes[0].axhline(res_tol, color="k", ls=":", lw=1.2,
                        label=f"statics bar ({res_tol:.1e} N RMS)")
        axes[0].set_ylabel("static residual: IP grad RMS per free vertex [N]")
        axes[0].set_title("residual vs wall-clock")
        axes[1].axhline(vel_tol, color="k", ls=":", lw=1.2, label="5 mm/s settled bar")
        axes[1].set_ylabel("max |v| [m/s]")
        axes[1].set_title("velocity vs wall-clock")
        axes[2].axhline(1.0, color="k", ls=":", lw=1.2, label="1 mm criterion")
        axes[2].set_ylabel("max inter-ply gap [mm]")
        axes[2].set_title("blister gap vs wall-clock")
        for ax in axes:
            ax.set_xlabel("wall-clock [s] (no cuda graph, shared host path)")
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7.5)
        fig.suptitle("Hybrid solver on the 004 delaminating laminate (k=1000 bond, STOCK bending, "
                     "50 learned it/step): learned transient + classical polish vs pure methods, 10 s sim")
        fig.tight_layout()
        fig.savefig(RESULTS / "money_convergence.png", dpi=140)

        # ------------------------------------------ switch sensitivity --------
        hybrids = sorted([n for n in table[scene]["branches"] if n.startswith("hybrid")],
                         # qs/floor scenes are plotted in the money shot, not here
                         key=lambda n: (float(n.split("-s")[1]), n))
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        pols = [("laminate-stock", "lbfgs", "o-", "polish=L-BFGS (dynamic)"),
                ("laminate-stock", "gd", "s-", "polish=GD (dynamic)"),
                ("laminate-qs", "qs-lbfgs", "D--", "polish=quasi-static L-BFGS")]
        for pscene, pol, marker, lbl in pols:
            if "branches" not in table.get(pscene, {}):
                continue
            ns = sorted([n for n in table[pscene]["branches"]
                         if n.startswith(f"hybrid-{pol}-s")],
                        key=lambda n: float(n.split("-s")[1]))
            if not ns:
                continue
            br = table[pscene]["branches"]
            sw = [br[n]["switch_time_s"] for n in ns]
            axes[0].plot(sw, [br[n]["wallclock_total_s"] for n in ns], marker, label=lbl)
            axes[1].semilogy(sw, [max(br[n]["final_max_velocity"], 1e-5) for n in ns],
                             marker, label=lbl)
            axes[2].plot(sw, [br[n]["gap_max_polish_mm"] for n in ns], marker, label=lbl)
        lf = table[scene]["branches"]["learned-full"]["wallclock_total_s"]
        axes[0].axhline(lf, color="k", ls="-", lw=1, alpha=0.5,
                        label="learned-only wall-clock (10 s sim)")
        axes[0].axhline(2 * lf, color="k", ls=":", lw=1.2,
                        label="2× learned-only (004 cost bar)")
        axes[0].set_ylabel("total wall-clock for the 10 s rollout [s]")
        axes[1].axhline(0.005, color="k", ls=":", lw=1.2, label="5 mm/s settled bar")
        axes[1].set_ylabel("final max |v| [m/s] (qs: displacement/dt = 0)")
        axes[2].axhline(1.0, color="k", ls=":", lw=1, label="1 mm criterion")
        axes[2].set_ylabel("max gap during polish [mm]")
        for ax in axes:
            ax.set_xlabel("switch time [s]")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Switch-point sensitivity on the laminate: too early (polish inherits "
                     "transient) vs too late (learned pumps blisters)")
        fig.tight_layout()
        fig.savefig(RESULTS / "switch_sensitivity.png", dpi=140)

    # ----------------------------------------------------- sheet scenes -------
    sheets = [s for s in ("sheet-20", "sheet-100", "iso-control") if "branches" in table[s]]
    if sheets:
        fig, axes = plt.subplots(2, len(sheets), figsize=(5.4 * len(sheets), 8.2),
                                 squeeze=False)
        for col, scene in enumerate(sheets):
            res_tol = table[scene]["res_tol_N_rms"]
            vel_tol = table[scene]["vel_tol_m_s"]
            for name in table[scene]["branches"]:
                rows = all_rows[(scene, name)]
                c = COLORS.get(name, None)
                lbl = LABELS.get(name, name)
                wc = [r["wallclock_s"] for r in rows]
                axes[0][col].semilogy(wc, [r["residual_rms"] for r in rows], lw=1.6,
                                      color=c, label=lbl)
                axes[1][col].semilogy(wc, [r["max_velocity"] for r in rows], lw=1.6,
                                      color=c, label=lbl)
            axes[0][col].axhline(res_tol, color="k", ls=":", lw=1.2)
            axes[1][col].axhline(vel_tol, color="k", ls=":", lw=1.2)
            axes[0][col].set_title(scene)
            axes[0][col].set_ylabel("residual RMS [N]")
            axes[1][col].set_ylabel("max |v| [m/s]")
            for r_ in (0, 1):
                axes[r_][col].set_xlabel("wall-clock [s]")
                axes[r_][col].grid(alpha=0.3, which="both")
                axes[r_][col].legend(fontsize=7)
        fig.suptitle("Hybrid vs pure methods on single sheets (5 learned it/step; "
                     "dotted lines: statics-grade bars)")
        fig.tight_layout()
        fig.savefig(RESULTS / "scene_sheets.png", dpi=140)

    # ----------------------------------------------------- 3D final render ----
    scene = "laminate-stock"
    d = RESULTS / scene
    if (d / "scene.npz").exists():
        import pyvista as pv
        sc = np.load(d / "scene.npz")
        faces = sc["faces"]
        fb = faces[: len(faces) // 2]
        cells = np.column_stack([np.full(len(fb), 3), fb]).ravel()
        EXAG = 20.0
        cases = [(d, c) for c in ("learned-full", "hybrid-lbfgs-s2")
                 if (d / f"positions-{c}.npy").exists()]
        dq = RESULTS / "laminate-qs"
        if (dq / "positions-hybrid-qs-lbfgs-s2.npy").exists():
            cases.append((dq, "hybrid-qs-lbfgs-s2"))
        gmax = 0.0
        fields = {}
        for dd, case in cases:
            p = np.load(dd / f"positions-{case}.npy")
            V = p.shape[0] // 2
            g = np.linalg.norm(p[V:] - p[:V], axis=1)
            fields[case] = (p, V, g)
            gmax = max(gmax, g.max() * 1000)
        for dd, case in cases:
            p, V, g = fields[case]
            plot = pv.Plotter(window_size=(1100, 850), off_screen=True)
            plot.set_background("#ffffff")
            bot = pv.PolyData(p[:V].copy(), cells)
            plot.add_mesh(bot, color="#9ecae1", smooth_shading=True, opacity=0.55)
            top = pv.PolyData(p[:V] + (p[V:] - p[:V]) * EXAG, cells)
            top["gap_mm"] = g * 1000
            plot.add_mesh(top, scalars="gap_mm", cmap="inferno", clim=[0, gmax],
                          smooth_shading=True, scalar_bar_args={"title": "gap [mm]"})
            center = np.array([0.0, 0.55, 0.0])
            plot.camera_position = [center + np.array([1.2, 0.8, 1.2]), center, (0, 1, 0)]
            plot.enable_anti_aliasing("ssaa")
            plot.screenshot(FRAMES / f"final3d_{case}.png")
            plot.close()

    print(json.dumps(table, indent=2, default=float))


if __name__ == "__main__":
    main()

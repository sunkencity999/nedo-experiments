"""Post-process the anisotropy-ratio sweep: cliff table + cliff plot + drape sanity.

Outputs into results/: cliff.json, cliff_plot.png, sag_vs_ratio.png.
"""
import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
RATIOS = [1, 5, 20, 50, 100, 300, 1000, 3000, 10000]
N = 65


def rollout_stats(case):
    rows = [json.loads(l) for l in (RESULTS / case / "metrics.jsonl").read_text().splitlines()]
    result = json.loads((RESULTS / case / "result.json").read_text())
    final = rows[-1]
    data = np.load(RESULTS / case / "rollout.npz")
    grid = data["positions"][-1].reshape(N, N, 3)
    y0 = 0.8
    mid = N // 2
    x_edge = y0 - 0.5 * (grid[mid, 0, 1] + grid[mid, -1, 1])
    z_edge = y0 - 0.5 * (grid[0, mid, 1] + grid[-1, mid, 1])
    return {
        "status": result["status"],
        "ms_per_iteration": result["ms_per_iteration"],
        "bad_edge_fraction_final": final["bad_edge_fraction"],
        "bad_edge_fraction_max": max(r["bad_edge_fraction"] for r in rows),
        "edge_p99_final": final["edge_p99"],
        "edge_max_max": max(r["edge_max"] for r in rows),
        "max_velocity_final": final["max_velocity"],
        "x_edge_sag": float(x_edge),
        "z_edge_sag": float(z_edge),
        "edge_sag_ratio_x_over_z": float(x_edge / z_edge),
        "center_sag": float(y0 - grid[mid, mid, 1]),
    }


def trace_stats(rows):
    g = [r["grad_norm"] for r in rows]
    e = [r["energy"] for r in rows]
    inc = [e[i + 1] - e[i] for i in range(len(e) - 1)]
    n_inc = sum(1 for d in inc if d > 0)
    e_span = max(e) - min(e) or 1.0
    return {
        "g0": g[0],
        "g_end": g[-1],
        "reduction": g[0] / g[-1] if g[-1] > 0 else math.inf,
        "g_min": min(g),
        "best_reduction": g[0] / min(g) if min(g) > 0 else math.inf,
        "E0": e[0],
        "E_end": e[-1],
        "energy_increase_steps": n_inc,
        "energy_increase_fraction": n_inc / max(len(inc), 1),
        "max_energy_increase_rel": max([0.0] + inc) / e_span,
        "iterations": len(rows) - 1,
        "note": rows[-1].get("note") or rows[-2].get("note") if len(rows) > 1 else None,
    }


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = {}
    for r in RATIOS:
        case = f"ratio-{r}"
        entry = {"ratio": r, "e1": 40.0 * r, "e2": 40.0}
        entry["rollout"] = rollout_stats(case)
        p = json.loads((RESULTS / case / "probe.json").read_text())
        entry["learned"] = trace_stats(p["learned"])
        entry["gd"] = trace_stats(p["gradient_descent"])
        entry["gd"]["backtracks_total"] = p["gradient_descent"][-1].get("backtracks_total")
        report[case] = entry
    (RESULTS / "cliff.json").write_text(json.dumps(report, indent=2))

    ratios = np.array(RATIOS, dtype=float)
    red_l = [report[f"ratio-{r}"]["learned"]["reduction"] for r in RATIOS]
    red_g = [report[f"ratio-{r}"]["gd"]["reduction"] for r in RATIOS]
    gend_l = [report[f"ratio-{r}"]["learned"]["g_end"] for r in RATIOS]
    gend_g = [report[f"ratio-{r}"]["gd"]["g_end"] for r in RATIOS]
    osc = [report[f"ratio-{r}"]["learned"]["energy_increase_fraction"] for r in RATIOS]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    axes[0].loglog(ratios, red_l, "o-", label="NeDO (pretrained, zero-shot)", lw=2)
    axes[0].loglog(ratios, red_g, "s--", label="GD + line search", lw=2)
    axes[0].axhline(1.0, color="k", lw=0.8, alpha=0.5)
    axes[0].set_xlabel("anisotropy ratio E1/E2")
    axes[0].set_ylabel("residual reduction ‖∇E‖₀/‖∇E‖₆₀")
    axes[0].set_title("residual reduction over 60 iterations")
    axes[0].legend()
    axes[1].loglog(ratios, gend_l, "o-", label="NeDO final ‖∇E‖", lw=2)
    axes[1].loglog(ratios, gend_g, "s--", label="GD+LS final ‖∇E‖", lw=2)
    axes[1].set_xlabel("anisotropy ratio E1/E2")
    axes[1].set_title("final residual after 60 iterations")
    axes[1].legend()
    axes[2].semilogx(ratios, osc, "o-", color="C3", lw=2)
    axes[2].set_xlabel("anisotropy ratio E1/E2")
    axes[2].set_ylabel("fraction of iterations with ΔE > 0")
    axes[2].set_title("NeDO energy-trace oscillation")
    axes[2].set_ylim(0, 1)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Stiffness-ratio cliff map — pretrained NeDO vs classical GD+LS, unseen orthotropic membrane")
    fig.tight_layout()
    fig.savefig(RESULTS / "cliff_plot.png", dpi=140)

    sag = [report[f"ratio-{r}"]["rollout"]["edge_sag_ratio_x_over_z"] for r in RATIOS]
    bad = [report[f"ratio-{r}"]["rollout"]["bad_edge_fraction_max"] for r in RATIOS]
    fig, ax1 = plt.subplots(figsize=(7, 4.4))
    ax1.semilogx(ratios, sag, "o-", lw=2, color="C0", label="edge-sag ratio ∥fiber/∥transverse")
    ax1.set_xlabel("anisotropy ratio E1/E2")
    ax1.set_ylabel("edge-sag ratio (fiber / transverse)", color="C0")
    ax1.grid(alpha=0.3, which="both")
    ax2 = ax1.twinx()
    ax2.semilogx(ratios, bad, "s--", lw=1.5, color="C3", label="max bad-edge fraction")
    ax2.set_ylabel("max bad_edge_fraction (rollout)", color="C3")
    fig.suptitle("Drape sanity across the sweep")
    fig.tight_layout()
    fig.savefig(RESULTS / "sag_vs_ratio.png", dpi=140)

    # Per-iteration traces for selected ratios
    sel = [1, 20, 100, 1000, 10000]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for idx, r in enumerate(sel):
        p = json.loads((RESULTS / f"ratio-{r}" / "probe.json").read_text())
        color = cmap(idx / (len(sel) - 1) * 0.9)
        for ax, method in zip(axes, ("learned", "gradient_descent")):
            rows = p[method]
            g0 = rows[0]["grad_norm"]
            ax.semilogy([row["iteration"] for row in rows],
                        [row["grad_norm"] / g0 for row in rows],
                        color=color, lw=1.8, label=f"{r}:1")
    axes[0].set_title("NeDO (pretrained, zero-shot)")
    axes[1].set_title("GD + line search")
    for ax in axes:
        ax.set_xlabel("iteration")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, title="E1/E2")
    axes[0].set_ylabel("relative residual \u2016\u2207E\u2016/\u2016\u2207E\u2080\u2016")
    fig.suptitle("Residual traces on one frozen time step, by anisotropy ratio")
    fig.tight_layout()
    fig.savefig(RESULTS / "traces.png", dpi=140)

    # Markdown table for the report
    hdr = ("| E1/E2 | rollout | ms/iter | bad-edge max | sag ratio | ‖∇E‖₀ | NeDO ‖∇E‖₆₀ | NeDO reduction | "
           "GD ‖∇E‖₆₀ | GD reduction | NeDO ΔE>0 frac |")
    lines = [hdr, "|" + "---|" * 11]
    for r in RATIOS:
        e = report[f"ratio-{r}"]
        ro, le, gd = e["rollout"], e["learned"], e["gd"]
        lines.append(
            f"| {r}:1 | {ro['status']} | {ro['ms_per_iteration']:.3f} | {ro['bad_edge_fraction_max']:.4f} | "
            f"{ro['edge_sag_ratio_x_over_z']:.3f} | {le['g0']:.2e} | {le['g_end']:.2e} | {le['reduction']:.1f}x | "
            f"{gd['g_end']:.2e} | {gd['reduction']:.1f}x | {le['energy_increase_fraction']:.2f} |")
    table = "\n".join(lines)
    (RESULTS / "cliff_table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()

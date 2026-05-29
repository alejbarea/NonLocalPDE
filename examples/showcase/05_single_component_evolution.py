"""
Showcase 05 — Single-component nonlocal convolution dynamics.

Solves ``M u_t = A u`` (Gaussian convolution kernel) with a concentrated
initial blob; visualises the evolution with four tripcolor snapshots and a
small panel showing the time history of total mass and max value. Highlights
that the model is non-dissipative — the positive convolution grows the
solution rather than smoothing it.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh, kernel_callable

from nonlocalpde import P1Space, TimeStepper


def _ic_blob(x, y):
    return np.exp(-((x - 0.3) ** 2 + (y - 0.3) ** 2) / 0.01)


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.003)
    fe = P1Space(mesh)
    K = kernel_callable("gaussian")

    t_end = 0.30
    dt = 0.005

    stepper = TimeStepper(
        fe, kernel_func=K, dt=dt, t_end=t_end,
        initial_condition_func=_ic_blob, verbose=False,
    )
    stepper.solve(verbose_steps=10**9)

    times = np.array([t for t, _ in stepper.solution_history])
    snap_targets = [0.0, 0.05, 0.15, 0.30]
    snap_idxs = [int(np.argmin(np.abs(times - t))) for t in snap_targets]
    snaps = [stepper.solution_history[i] for i in snap_idxs]

    triang = Triangulation(fe.mesh.vertices[:, 0], fe.mesh.vertices[:, 1],
                            fe.mesh.elements)

    fig = plt.figure(figsize=(15.0, 5.4))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.05], wspace=0.32)
    fig.suptitle("Single-component nonlocal evolution  $M u_t = A u$  (Gaussian kernel)",
                 fontsize=14, fontweight="bold", y=1.01)

    vmin = min(u.min() for _, u in snaps)
    vmax = max(u.max() for _, u in snaps)
    last_im = None
    for col, (t_val, u) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, col])
        last_im = ax.tripcolor(triang, u, shading="gouraud",
                               vmin=vmin, vmax=vmax)
        ax.set_aspect("equal")
        ax.set_title(f"$t = {t_val:.2f}$")
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(last_im, ax=fig.axes[:4], shrink=0.85, label="u")

    # History panel
    ax_hist = fig.add_subplot(gs[0, 4])
    total = np.array([u.sum() for _, u in stepper.solution_history])
    maxv = np.array([u.max() for _, u in stepper.solution_history])
    ax_hist.plot(times, total / total[0], color="C0", label=r"$\sum_i u_i / \sum_i u_i^0$")
    ax_hist.plot(times, maxv / maxv[0], color="C3", label=r"$\max u / \max u^0$")
    ax_hist.set_xlabel("t"); ax_hist.set_ylabel("normalised value")
    ax_hist.set_title("Growth history")
    ax_hist.legend(loc="best", fontsize=10)

    out_path = figures_dir / "05_single_component_evolution.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "t_end": t_end,
        "dt": dt,
        "total_mass_growth": float(total[-1] / total[0]),
        "max_value_growth": float(maxv[-1] / maxv[0]),
        "snap_times": [float(t) for t, _ in snaps],
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    print(f"t_end={r['t_end']}, dt={r['dt']}")
    print(f"total mass at t_end / initial: {r['total_mass_growth']:.3f}")
    print(f"max value at t_end / initial: {r['max_value_growth']:.3f}")

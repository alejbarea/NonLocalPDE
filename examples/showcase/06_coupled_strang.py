"""
Showcase 06 — Coupled multi-component dynamics with Strang splitting.

Two-component system with two different Gaussian kernels (narrow + wide) and
constant transition rates ``Lambda = {(0,1): 0.3, (1,0): 0.7}``. Initial
conditions are two Gaussian blobs at opposite corners of the domain. The
TimeStepper routes through ``StrangSplittingScheme``, applying the exact
transition exponential and the exact convolution propagator. Final-time
component means are cross-checked against ``scipy.solve_ivp`` (DOP853,
rtol=1e-11) on the same semi-discrete ODE.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import splu

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh

from nonlocalpde import (
    P1Space,
    TimeStepper,
    TransitionRates,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


def _kernel(sigma):
    def K(dx, dy):
        return np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)) / (2 * np.pi * sigma * sigma)
    return K


K_narrow = _kernel(0.15)
K_wide   = _kernel(0.40)


def _ic_f0(x, y):
    return np.exp(-((x - 0.3) ** 2 + (y - 0.3) ** 2) / 0.02)


def _ic_f1(x, y):
    return np.exp(-((x - 0.7) ** 2 + (y - 0.7) ** 2) / 0.02)


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.005)
    fe = P1Space(mesh)
    N = fe.num_dofs

    trans = TransitionRates(2, {(0, 1): 0.3, (1, 0): 0.7})
    dt = 0.005
    t_end = 0.3

    stepper = TimeStepper(
        fe,
        kernel_funcs=[K_narrow, K_wide],
        dt=dt, t_end=t_end,
        initial_condition_funcs=[_ic_f0, _ic_f1],
        transition_rates=trans, verbose=False,
    )
    stepper.solve(verbose_steps=10**9)

    times = np.array([t for t, _ in stepper.solution_history])
    snap_targets = [0.0, 0.10, 0.20, 0.30]
    snap_idxs = [int(np.argmin(np.abs(times - t))) for t in snap_targets]

    # Scipy reference on the same semi-discrete system.
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A0 = assemble_convolution_matrix(fe, K_narrow, quadrature_order=3).toarray()
    A1 = assemble_convolution_matrix(fe, K_wide, quadrature_order=3).toarray()
    M_lu = splu(M)
    B0 = np.column_stack([M_lu.solve(A0[:, j]) for j in range(N)])
    B1 = np.column_stack([M_lu.solve(A1[:, j]) for j in range(N)])
    Lambda = trans.get_transition_matrix()
    Lambda_kron_I = np.kron(Lambda, np.eye(N))

    def rhs(t, u):
        sum_u = u[:N] + u[N:]
        return np.concatenate([B0 @ sum_u, B1 @ sum_u]) + Lambda_kron_I @ u

    u0_full = stepper.solution_history[0][1]
    sol = solve_ivp(rhs, (0.0, float(times[-1])), u0_full,
                    method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13)
    u_ref = sol.y  # (2N, T)

    fem_mean0 = np.array([u[:N].mean() for _, u in stepper.solution_history])
    fem_mean1 = np.array([u[N:].mean() for _, u in stepper.solution_history])
    ref_mean0 = u_ref[:N, :].mean(axis=0)
    ref_mean1 = u_ref[N:, :].mean(axis=0)
    max_rel_err = float(np.max([
        np.linalg.norm(u_ref[:, k] - hist[1])
        / max(np.linalg.norm(u_ref[:, k]), 1e-30)
        for k, hist in enumerate(stepper.solution_history)
    ]))

    triang = Triangulation(fe.mesh.vertices[:, 0], fe.mesh.vertices[:, 1],
                            fe.mesh.elements)

    fig = plt.figure(figsize=(17.5, 8.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.8],
                          hspace=0.45, wspace=0.30)
    fig.suptitle(
        "Two-component coupled nonlocal dynamics with Strang splitting  "
        "($K_0$: $\\sigma$=0.15, $K_1$: $\\sigma$=0.40, "
        "$\\Lambda$ = {(0,1):0.3, (1,0):0.7})",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Snapshots row for f_0
    vmin0 = min(stepper.solution_history[i][1][:N].min() for i in snap_idxs)
    vmax0 = max(stepper.solution_history[i][1][:N].max() for i in snap_idxs)
    vmin1 = min(stepper.solution_history[i][1][N:].min() for i in snap_idxs)
    vmax1 = max(stepper.solution_history[i][1][N:].max() for i in snap_idxs)

    for col, idx in enumerate(snap_idxs):
        t_v, u = stepper.solution_history[idx]
        ax = fig.add_subplot(gs[0, col])
        im0 = ax.tripcolor(triang, u[:N], shading="gouraud",
                           vmin=vmin0, vmax=vmax0, cmap="viridis")
        ax.set_aspect("equal"); ax.set_title(f"$f_0$  $t={t_v:.2f}$")
        ax.set_xlabel("x"); ax.set_ylabel("y")

        ax2 = fig.add_subplot(gs[1, col])
        im1 = ax2.tripcolor(triang, u[N:], shading="gouraud",
                            vmin=vmin1, vmax=vmax1, cmap="magma")
        ax2.set_aspect("equal"); ax2.set_title(f"$f_1$  $t={t_v:.2f}$")
        ax2.set_xlabel("x"); ax2.set_ylabel("y")

    fig.colorbar(im0, ax=[fig.axes[0], fig.axes[1], fig.axes[2], fig.axes[3]],
                 shrink=0.85, label="$f_0$")
    fig.colorbar(im1, ax=[fig.axes[4], fig.axes[5], fig.axes[6], fig.axes[7]],
                 shrink=0.85, label="$f_1$")

    # Means comparison panel spanning the bottom row
    ax_means = fig.add_subplot(gs[2, :])
    ax_means.plot(times, fem_mean0, color="C0", label=r"FEM Strang $\overline{f_0}$")
    ax_means.plot(times, fem_mean1, color="C1", label=r"FEM Strang $\overline{f_1}$")
    ax_means.plot(times, ref_mean0, color="C0", linestyle="--",
                  label=r"scipy DOP853 $\overline{f_0}$")
    ax_means.plot(times, ref_mean1, color="C1", linestyle="--",
                  label=r"scipy DOP853 $\overline{f_1}$")
    ax_means.set_xlabel("t"); ax_means.set_ylabel("spatial mean")
    ax_means.set_title(
        f"Component means: FEM Strang vs scipy reference  "
        f"(max rel. $L^2$ error = {max_rel_err:.2e})")
    ax_means.legend(loc="best", fontsize=10, ncol=2)

    out_path = figures_dir / "06_coupled_strang.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "t_end": t_end,
        "dt": dt,
        "max_rel_l2_error_vs_scipy": max_rel_err,
        "final_mean_f0": float(fem_mean0[-1]),
        "final_mean_f1": float(fem_mean1[-1]),
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    print(f"max rel. L2 error vs scipy: {r['max_rel_l2_error_vs_scipy']:.3e}")
    print(f"final means: f0 = {r['final_mean_f0']:.4f}, f1 = {r['final_mean_f1']:.4f}")

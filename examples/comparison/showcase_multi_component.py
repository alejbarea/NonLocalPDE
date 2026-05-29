"""
Showcase PDE B — multi-component nonlocal reaction–transition.

Solves

    d_t f_i = K_i * (sum_k f_k) + sum_{j != i} (lambda_{ij} f_j - lambda_{ji} f_i)

for i = 0, 1 with two distinct Gaussian kernels (lengthscales 0.15 and 0.4)
and a constant 2x2 transition-rate matrix.

No external library solves this directly. Validation: the same semi-discrete
ODE is also integrated with `scipy.integrate.solve_ivp` (DOP853, rtol=1e-11)
on the same mesh, and the FEM Strang solution is compared against that
high-precision reference. This shows the Strang time-stepping correctly
integrates the coupled nonlocal-transition dynamics.

Produces two figures (snapshots + reference cross-check) and returns a
metrics dict.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import splu

from _shared import apply_style, ensure_output_dirs, format_markdown_table

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TimeStepper,
    TransitionRates,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


def _kernel_narrow(dx, dy):
    L = 0.15
    return np.exp(-(dx * dx + dy * dy) / (2 * L * L)) / (2 * np.pi * L * L)


def _kernel_wide(dx, dy):
    L = 0.40
    return np.exp(-(dx * dx + dy * dy) / (2 * L * L)) / (2 * np.pi * L * L)


def _ic_blob(x, y, cx, cy):
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.05)


def _ic_f0(x, y):
    return _ic_blob(x, y, 0.30, 0.30)


def _ic_f1(x, y):
    return _ic_blob(x, y, 0.70, 0.70)


def _solve_showcase(t_end: float = 0.3, dt: float = 0.005, max_area: float = 0.02):
    mesh = TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]], max_area=max_area))
    fe = P1Space(mesh)
    trans = TransitionRates(2, {(0, 1): 0.3, (1, 0): 0.7})

    stepper = TimeStepper(
        fe,
        kernel_funcs=[_kernel_narrow, _kernel_wide],
        dt=dt,
        t_end=t_end,
        initial_condition_funcs=[_ic_f0, _ic_f1],
        transition_rates=trans,
        verbose=False,
    )
    stepper.solve(verbose_steps=10**9)
    return fe, stepper, trans


def _make_snapshots_figure(fe, stepper, t_targets, figures_dir):
    triang = Triangulation(fe.mesh.vertices[:, 0], fe.mesh.vertices[:, 1], fe.mesh.elements)
    N = fe.num_dofs

    # Pick stored snapshots closest to the target times.
    stored_times = np.array([t for t, _ in stepper.solution_history])
    idxs = [int(np.argmin(np.abs(stored_times - t))) for t in t_targets]

    fig, axes = plt.subplots(2, len(t_targets), figsize=(3.2 * len(t_targets), 6.4),
                             sharex=True, sharey=True)

    # Common color scale per component.
    f0_vals = [stepper.solution_history[i][1][:N] for i in idxs]
    f1_vals = [stepper.solution_history[i][1][N:] for i in idxs]
    vmin0, vmax0 = min(v.min() for v in f0_vals), max(v.max() for v in f0_vals)
    vmin1, vmax1 = min(v.min() for v in f1_vals), max(v.max() for v in f1_vals)

    for col, (i, t_target) in enumerate(zip(idxs, t_targets)):
        t_stored, u = stepper.solution_history[i]
        im0 = axes[0, col].tripcolor(triang, u[:N], shading="gouraud",
                                     vmin=vmin0, vmax=vmax0, cmap="viridis")
        axes[0, col].set_title(f"$f_0$  t={t_stored:.2f}")
        axes[0, col].set_aspect("equal")

        im1 = axes[1, col].tripcolor(triang, u[N:], shading="gouraud",
                                     vmin=vmin1, vmax=vmax1, cmap="magma")
        axes[1, col].set_title(f"$f_1$  t={t_stored:.2f}")
        axes[1, col].set_aspect("equal")

    fig.colorbar(im0, ax=axes[0, :], shrink=0.8, label=r"$f_0$")
    fig.colorbar(im1, ax=axes[1, :], shrink=0.8, label=r"$f_1$")
    fig.suptitle("Showcase: two coupled nonlocal components with transitions", y=1.02)
    out_path = figures_dir / "showcase_snapshots.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _make_reference_figure(fe, stepper, trans, figures_dir):
    """Compare the FEM Strang solution against scipy solve_ivp on the same
    semi-discrete system."""
    N = fe.num_dofs

    # Build M and the two A_i blocks once.
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A0 = assemble_convolution_matrix(fe, _kernel_narrow, quadrature_order=3).toarray()
    A1 = assemble_convolution_matrix(fe, _kernel_wide, quadrature_order=3).toarray()

    # Compute M^-1 A0 and M^-1 A1 once via LU.
    M_lu = splu(M)
    B0 = np.column_stack([M_lu.solve(A0[:, j]) for j in range(N)])
    B1 = np.column_stack([M_lu.solve(A1[:, j]) for j in range(N)])

    Lambda = trans.get_transition_matrix()
    Lambda_kron_I = np.kron(Lambda, np.eye(N))

    def rhs(t, u):
        sum_u = u[:N] + u[N:]
        conv = np.concatenate([B0 @ sum_u, B1 @ sum_u])
        return conv + Lambda_kron_I @ u

    times = np.array([t for t, _ in stepper.solution_history])
    u0 = stepper.solution_history[0][1]

    sol = solve_ivp(rhs, (0.0, float(times[-1])), u0,
                    method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13)
    u_ref = sol.y  # shape (2N, T)

    # Per-time relative L2 error of FEM vs scipy reference.
    rel_errs = np.zeros(len(times))
    for k, (_, u_fem) in enumerate(stepper.solution_history):
        ref_k = u_ref[:, k]
        denom = max(np.linalg.norm(ref_k), 1e-30)
        rel_errs[k] = float(np.linalg.norm(u_fem - ref_k) / denom)

    # Mean values for visual context.
    fem_mean0 = np.array([u[:N].mean() for _, u in stepper.solution_history])
    fem_mean1 = np.array([u[N:].mean() for _, u in stepper.solution_history])
    ref_mean0 = u_ref[:N, :].mean(axis=0)
    ref_mean1 = u_ref[N:, :].mean(axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.4))

    axes[0].plot(times, fem_mean0, color="C0", label=r"FEM $\overline{f_0}$")
    axes[0].plot(times, fem_mean1, color="C1", label=r"FEM $\overline{f_1}$")
    axes[0].plot(times, ref_mean0, color="C0", linestyle="--",
                 label=r"scipy $\overline{f_0}$")
    axes[0].plot(times, ref_mean1, color="C1", linestyle="--",
                 label=r"scipy $\overline{f_1}$")
    axes[0].set_ylabel("spatial mean")
    axes[0].set_title("Component means: FEM Strang vs scipy DOP853 (same mesh)")
    axes[0].legend(loc="best", fontsize=8)

    axes[1].semilogy(times, np.maximum(rel_errs, 1e-16), color="C3")
    axes[1].set_xlabel("time t")
    axes[1].set_ylabel(r"rel. L$_2$ error vs scipy")
    axes[1].set_title("Pointwise FEM-vs-reference relative error over time")

    fig.tight_layout()
    out_path = figures_dir / "showcase_reference_check.png"
    fig.savefig(out_path)
    plt.close(fig)

    return out_path, {
        "max_rel_error_vs_scipy": float(rel_errs.max()),
        "final_rel_error_vs_scipy": float(rel_errs[-1]),
        "fem_mean0_final": float(fem_mean0[-1]),
        "fem_mean1_final": float(fem_mean1[-1]),
    }


def run() -> dict:
    apply_style()
    _, figures_dir = ensure_output_dirs()

    t_end = 0.3
    fe, stepper, trans = _solve_showcase(t_end=t_end, dt=0.005)

    snap_targets = [0.0, t_end * 0.25, t_end * 0.5, t_end]
    snap_path = _make_snapshots_figure(fe, stepper, snap_targets, figures_dir)
    ref_path, ref_metrics = _make_reference_figure(fe, stepper, trans, figures_dir)

    return {
        "snapshots_figure": snap_path.relative_to(figures_dir.parent).as_posix(),
        "reference_figure": ref_path.relative_to(figures_dir.parent).as_posix(),
        "num_elements": fe.mesh.num_elements,
        "num_dofs": fe.num_dofs,
        "t_end": t_end,
        **ref_metrics,
    }


if __name__ == "__main__":
    r = run()
    print(f"snapshots:        {r['snapshots_figure']}")
    print(f"reference check:  {r['reference_figure']}")
    print(f"num_elements={r['num_elements']}, num_dofs={r['num_dofs']}")
    print(f"max rel L2 error vs scipy: {r['max_rel_error_vs_scipy']:.3e}")
    print(f"final mean f0 = {r['fem_mean0_final']:.4f}, mean f1 = {r['fem_mean1_final']:.4f}")

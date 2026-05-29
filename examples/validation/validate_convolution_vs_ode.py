"""
Scenario 2 — Pure convolution: time-integration + mesh-refinement validation.

Two figures are produced:

1. `convolution_time_integration.png` — At a fixed mesh, sweep ``dt`` and
   compare the FEM TimeStepper (Backward Euler) against the analytical
   semi-discrete solution ``u(t) = exp(t * M^-1 A) u_0``. The reference is
   computed once via ``scipy.linalg.expm``. This validates the time-stepping
   against a high-precision reference of the *same* semi-discrete problem,
   so no discretization mismatch contaminates the comparison.

2. `convolution_mesh_refinement.png` — At a fixed ``dt``, refine the mesh
   through three resolutions and sample the solution at three points
   ((0.25, 0.25), (0.5, 0.5), (0.75, 0.75)) over time. Shows whether the
   spatial discretization converges as the mesh is refined.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.sparse.linalg import splu

from _shared import apply_style, ensure_output_dirs, fit_loglog_slope, sample_fem_at_points

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TimeStepper,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


SAMPLE_POINTS = np.array([
    [0.25, 0.25],
    [0.50, 0.50],
    [0.75, 0.75],
])

LENGTHSCALE = 0.2


def gaussian_kernel(dx, dy):
    r2 = dx * dx + dy * dy
    return np.exp(-r2 / (2 * LENGTHSCALE ** 2)) / (2 * np.pi * LENGTHSCALE ** 2)


def gaussian_ic(x, y):
    cx, cy = 0.5, 0.5
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.05)


def _solve_on_mesh(max_area: float, dt: float, t_end: float):
    mesh = TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]], max_area=max_area))
    fe = P1Space(mesh)
    stepper = TimeStepper(
        fe,
        kernel_func=gaussian_kernel,
        dt=dt,
        t_end=t_end,
        initial_condition_func=gaussian_ic,
        verbose=False,
    )
    stepper.solve(verbose_steps=10**9)

    times = np.array([t for t, _ in stepper.solution_history])
    sampled = np.zeros((times.size, SAMPLE_POINTS.shape[0]))
    for i, (_, u) in enumerate(stepper.solution_history):
        sampled[i, :] = sample_fem_at_points(fe, u, SAMPLE_POINTS)
    return fe, times, sampled


def _time_integration_accuracy(t_end: float, figures_dir):
    """Validate FEM time stepping against the analytical semi-discrete propagator."""
    mesh = TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]], max_area=0.05))
    fe = P1Space(mesh)

    # Reference: exp(t * M^-1 A) u_0 — the exact solution of the same
    # semi-discrete system the TimeStepper is integrating.
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A = assemble_convolution_matrix(fe, gaussian_kernel, quadrature_order=3).toarray()
    M_lu = splu(M)
    B = np.column_stack([M_lu.solve(A[:, j]) for j in range(A.shape[1])])

    vertices = fe.mesh.vertices
    u0 = np.array([gaussian_ic(x, y) for x, y in vertices])
    u_exact = expm(t_end * B) @ u0

    dt_values = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
    errors = []
    for dt in dt_values:
        stepper = TimeStepper(
            fe, kernel_func=gaussian_kernel, dt=dt, t_end=t_end,
            initial_condition_func=gaussian_ic, verbose=False,
        )
        stepper.solve(verbose_steps=10**9)
        u_be = stepper.get_current_solution()
        rel_err = float(np.linalg.norm(u_be - u_exact) / np.linalg.norm(u_exact))
        errors.append(rel_err)
    errors = np.array(errors)

    slope = fit_loglog_slope(dt_values, errors)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.loglog(dt_values, errors, "o-", color="C3",
              label=f"FEM (BE) vs exp(t M$^{{-1}}$A) u$_0$\nfitted slope = {slope:.2f}")

    # Reference slope of 1 (Backward Euler is O(dt))
    ref_y = errors[0] * (dt_values / dt_values[0])
    ax.loglog(dt_values, ref_y, "k--", alpha=0.6, label="O(dt) reference")

    ax.set_xlabel("time step dt")
    ax.set_ylabel(r"$\|u_{\mathrm{FEM}}(t_{\mathrm{end}}) - u_{\mathrm{exact}}\|_2 / \|u_{\mathrm{exact}}\|_2$")
    ax.set_title("Backward Euler accuracy vs exact semi-discrete propagator")
    ax.legend(loc="best")
    fig.tight_layout()
    out_path = figures_dir / "convolution_time_integration.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "dt_values": dt_values.tolist(),
        "errors": errors.tolist(),
        "fitted_slope": slope,
    }


def run() -> dict:
    apply_style()
    _, figures_dir = ensure_output_dirs()

    dt = 0.01
    t_end = 0.5

    integration = _time_integration_accuracy(t_end, figures_dir)

    # Three resolutions. The "fine" mesh is treated as the reference.
    resolutions = {
        "coarse": 0.1,
        "medium": 0.025,
        "fine": 0.005,
    }

    runs = {}
    for label, area in resolutions.items():
        fe, times, sampled = _solve_on_mesh(area, dt, t_end)
        runs[label] = {
            "fe": fe,
            "times": times,
            "sampled": sampled,
            "num_dofs": fe.num_dofs,
            "num_elements": fe.mesh.num_elements,
        }

    ref = runs["fine"]
    metrics = {}

    fig, axes = plt.subplots(2, SAMPLE_POINTS.shape[0], figsize=(11.5, 6.0), sharex="col")

    for col, (px, py) in enumerate(SAMPLE_POINTS):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ref_curve = ref["sampled"][:, col]

        for label, color in zip(["coarse", "medium", "fine"], ["C0", "C1", "C2"]):
            data = runs[label]
            ax_top.plot(data["times"], data["sampled"][:, col],
                        color=color, label=f"{label} ({data['num_elements']} el.)")

            if label != "fine":
                err = np.abs(data["sampled"][:, col] - ref_curve)
                err_rel = err / (np.max(np.abs(ref_curve)) + 1e-30)
                ax_bot.semilogy(data["times"], np.maximum(err_rel, 1e-16),
                                color=color, label=f"{label} vs fine")
                metrics.setdefault(f"point_({px:.2f},{py:.2f})", {})[label] = float(err_rel.max())

        ax_top.set_title(f"u(t) at ({px:.2f}, {py:.2f})")
        ax_top.set_ylabel("u")
        if col == 0:
            ax_top.legend(loc="best", fontsize=8)

        ax_bot.set_xlabel("time t")
        ax_bot.set_ylabel("rel. error vs fine")
        if col == 0:
            ax_bot.legend(loc="best", fontsize=8)

    fig.suptitle("Pure convolution: FEM mesh refinement", y=1.01)
    fig.tight_layout()
    out_path = figures_dir / "convolution_mesh_refinement.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "time_integration": integration,
        "mesh_refinement": {
            "figure": out_path.relative_to(figures_dir.parent).as_posix(),
            "mesh_sizes": {label: r["num_elements"] for label, r in runs.items()},
            "max_rel_errors": metrics,
        },
    }


if __name__ == "__main__":
    result = run()
    ti = result["time_integration"]
    mr = result["mesh_refinement"]
    print(f"time integration: slope={ti['fitted_slope']:.3f}, "
          f"errors={[f'{e:.2e}' for e in ti['errors']]}")
    print(f"  -> {ti['figure']}")
    print(f"mesh refinement figure: {mr['figure']}")
    print(f"  mesh sizes (elements): {mr['mesh_sizes']}")
    for point, errs in mr["max_rel_errors"].items():
        print(f"  {point}: " + ", ".join(f"{k}={v:.3e}" for k, v in errs.items()))

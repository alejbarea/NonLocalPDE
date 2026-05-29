"""
Showcase 09 — Adaptive time-stepping.

``AdaptiveTimeStepper`` estimates the local truncation error of each
Backward-Euler step via Richardson extrapolation (one step of size ``dt``
vs two steps of size ``dt/2``). The step size is then adjusted to keep
the error near the requested ``atol + rtol * ||u||`` tolerance.

Left panel: the chosen ``dt`` as a function of integration time — the
scheme takes large steps in smooth regions and shrinks dt when accuracy
demands it. Right panel: accuracy vs work tradeoff — total error against
exact propagator vs number of solves, comparing the adaptive scheme to
fixed-dt Backward Euler at three dt values.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.sparse.linalg import splu

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh, kernel_callable

from nonlocalpde import (
    P1Space,
    TimeStepper,
    AdaptiveTimeStepper,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


def _ic_blob(x, y):
    return np.exp(-((x - 0.3) ** 2 + (y - 0.3) ** 2) / 0.01)


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.005)
    fe = P1Space(mesh)
    K = kernel_callable("gaussian")

    t_end = 0.30
    vertices = fe.mesh.vertices
    u0 = np.array([_ic_blob(x, y) for x, y in vertices])

    # Exact propagator reference
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A = assemble_convolution_matrix(fe, K, quadrature_order=3).toarray()
    M_lu = splu(M)
    B = np.column_stack([M_lu.solve(A[:, j]) for j in range(A.shape[1])])
    u_exact = expm(t_end * B) @ u0
    ref_norm = float(np.linalg.norm(u_exact))

    # Adaptive run
    adaptive = AdaptiveTimeStepper(
        fe, kernel_func=K, dt_initial=0.005, t_end=t_end,
        initial_condition_func=_ic_blob,
        atol=5e-3, rtol=5e-3, dt_min=1e-5,
        verbose=False,
    )
    adaptive.solve()
    u_adapt = adaptive.get_current_solution()
    err_adapt = float(np.linalg.norm(u_adapt - u_exact) / ref_norm)
    n_solves_adapt = (adaptive.num_accepted_steps + adaptive.num_rejected_steps) * 3
    # Each adaptive step costs ~ 3 BE solves (one full + two half).
    adapt_dt_history = np.asarray(adaptive.dt_history)
    adapt_times = np.cumsum(adapt_dt_history)
    adapt_times = np.insert(adapt_times, 0, 0.0)[:-1]

    # Fixed-dt sweep
    dt_values = np.array([0.05, 0.02, 0.01, 0.005, 0.002])
    fixed_errors = []
    fixed_solves = []
    for dt in dt_values:
        ts = TimeStepper(fe, kernel_func=K, dt=dt, t_end=t_end,
                         initial_condition_func=_ic_blob, verbose=False)
        ts.solve(verbose_steps=10**9)
        u_fin = ts.get_current_solution()
        fixed_errors.append(float(np.linalg.norm(u_fin - u_exact) / ref_norm))
        fixed_solves.append(int(round(t_end / dt)))
    fixed_errors = np.array(fixed_errors)
    fixed_solves = np.array(fixed_solves)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    fig.suptitle(
        "Adaptive Backward Euler vs fixed-dt: Richardson-controlled step size",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # Panel A: dt(t)
    ax = axes[0]
    ax.plot(adapt_times, adapt_dt_history, color="C2", drawstyle="steps-post",
            label="dt(t) chosen by adaptive scheme")
    for dt_val, col in zip([0.05, 0.01, 0.002], ["C3", "C0", "C1"]):
        ax.axhline(dt_val, color=col, linestyle=":", alpha=0.7,
                   label=f"fixed dt = {dt_val}")
    ax.set_xlabel("t"); ax.set_ylabel("dt")
    ax.set_yscale("log")
    ax.set_title(f"Adaptive step-size history  "
                 f"({adaptive.num_accepted_steps} accepted, "
                 f"{adaptive.num_rejected_steps} rejected)")
    ax.legend(loc="best", fontsize=9)

    # Panel B: error vs work
    ax = axes[1]
    ax.loglog(fixed_solves, fixed_errors, "o-", color="C0",
              label="fixed-dt Backward Euler")
    for dt_v, e, s in zip(dt_values, fixed_errors, fixed_solves):
        ax.annotate(f"dt={dt_v}", (s, e), fontsize=8,
                    textcoords="offset points", xytext=(6, 6))
    ax.scatter([n_solves_adapt], [err_adapt], color="C2", s=140,
               marker="*", label="adaptive (atol=rtol=5e-3)", zorder=5)
    ax.annotate(f"err={err_adapt:.2e}",
                (n_solves_adapt, err_adapt), fontsize=9,
                textcoords="offset points", xytext=(8, -4), color="C2")
    ax.set_xlabel("# linear solves"); ax.set_ylabel(r"$\|u_{\mathrm{BE}} - u_{\mathrm{exact}}\|_2 / \|u_{\mathrm{exact}}\|_2$")
    ax.set_title("Error vs computational cost")
    ax.legend(loc="best", fontsize=10)

    fig.tight_layout()
    out_path = figures_dir / "09_adaptive_stepping.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "t_end": float(t_end),
        "adaptive_atol": adaptive.atol,
        "adaptive_rtol": adaptive.rtol,
        "adaptive_accepted": int(adaptive.num_accepted_steps),
        "adaptive_rejected": int(adaptive.num_rejected_steps),
        "adaptive_error": float(err_adapt),
        "adaptive_num_solves": int(n_solves_adapt),
        "fixed_dt_values": dt_values.tolist(),
        "fixed_errors": fixed_errors.tolist(),
        "fixed_num_solves": fixed_solves.tolist(),
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    print(f"adaptive: atol={r['adaptive_atol']:.0e}, rtol={r['adaptive_rtol']:.0e}, "
          f"accepted={r['adaptive_accepted']}, rejected={r['adaptive_rejected']}")
    print(f"adaptive err: {r['adaptive_error']:.3e}, solves: {r['adaptive_num_solves']}")
    print(f"fixed dt values: {r['fixed_dt_values']}")
    print(f"fixed errors:    {[f'{e:.2e}' for e in r['fixed_errors']]}")

"""
Showcase 07 — Time-dependent transition rates.

The ``TransitionRates`` class accepts a callable of a single argument
(time) for each ``(i, j)`` rate. Here ``lambda_{(0,1)}(t) = lambda_0 * exp(-alpha t)``
is a decaying coupling — the rate of f_1 -> f_0 falls off as time progresses.

Because ``StrangSplittingScheme`` only handles constant rates, this runs
through plain Backward Euler instead, with the transition matrix
re-assembled at every time step. The result is compared against a scipy
``solve_ivp`` integration of the spatially-uniform 2x2 reduction.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.sparse import bmat
from scipy.sparse.linalg import splu

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh

from nonlocalpde import (
    P1Space,
    TransitionRates,
    assemble_mass_matrix,
    assemble_convolution_matrix,
    assemble_transition_matrix,
)


LAMBDA_0 = 0.8
ALPHA = 3.0
LAMBDA_10 = 0.1


def lambda_01(t):
    return LAMBDA_0 * np.exp(-ALPHA * t)


def _zero_kernel(dx, dy):
    return 0.0


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.01)
    fe = P1Space(mesh)
    N = fe.num_dofs

    trans = TransitionRates(2, {(0, 1): lambda_01, (1, 0): LAMBDA_10})

    # Spatially uniform ICs so the 2x2 ODE reduction is exact.
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A0 = assemble_convolution_matrix(fe, _zero_kernel, quadrature_order=3).tocsr()
    A_block = bmat([[A0, A0], [A0, A0]], format="csr")

    M_block = bmat([[M, None], [None, M]], format="csr").tocsc()

    f0_init = 1.0; f1_init = 0.5
    u = np.concatenate([np.full(N, f0_init), np.full(N, f1_init)])

    # Stepper loop (re-assemble T at every step because rates depend on t).
    dt = 0.005
    t_end = 1.5
    num_steps = int(round(t_end / dt))

    times = [0.0]
    f0_means = [u[:N].mean()]; f1_means = [u[N:].mean()]
    t = 0.0
    for step in range(num_steps):
        Lambda_t = trans.get_transition_matrix(t=t)
        T = assemble_transition_matrix(fe, Lambda_t, constant=True,
                                       quadrature_order=3).tocsc()
        K = (M_block - dt * (A_block.tocsc() + T)).tocsc()
        lu = splu(K)
        rhs = M_block @ u
        u = lu.solve(rhs)
        t += dt
        times.append(t)
        f0_means.append(u[:N].mean())
        f1_means.append(u[N:].mean())

    times = np.array(times)
    f0_means = np.array(f0_means)
    f1_means = np.array(f1_means)

    # 2x2 ODE reference for the spatially-uniform reduction.
    def rhs_ode(t_val, y):
        l01 = float(lambda_01(t_val))
        return np.array([-LAMBDA_10 * y[0] + l01 * y[1],
                          LAMBDA_10 * y[0] - l01 * y[1]])

    sol = solve_ivp(rhs_ode, (0, float(times[-1])), [f0_init, f1_init],
                    method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13)
    ref_f0 = sol.y[0]; ref_f1 = sol.y[1]
    err_f0 = np.abs(f0_means - ref_f0)
    err_f1 = np.abs(f1_means - ref_f1)
    max_err = float(max(err_f0.max(), err_f1.max()))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    fig.suptitle(
        f"Time-dependent transition rate  $\\lambda_{{(0,1)}}(t) = "
        f"{LAMBDA_0:.2f}\\,e^{{-{ALPHA:.1f}\\,t}}$  (with $\\lambda_{{(1,0)}}={LAMBDA_10:.2f}$)",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # Panel A: lambda(t)
    ax = axes[0]
    ax.plot(times, lambda_01(times), color="C2",
            label=r"$\lambda_{(0,1)}(t)$")
    ax.axhline(LAMBDA_10, color="C3", linestyle="--",
               label=fr"$\lambda_{{(1,0)}} = {LAMBDA_10}$")
    ax.set_xlabel("t"); ax.set_ylabel("rate")
    ax.set_title("Transition rates")
    ax.legend(loc="best")

    # Panel B: means
    ax = axes[1]
    ax.plot(times, f0_means, color="C0", label=r"FEM BE $\overline{f_0}$")
    ax.plot(times, f1_means, color="C1", label=r"FEM BE $\overline{f_1}$")
    ax.plot(times, ref_f0, color="C0", linestyle="--",
            label=r"scipy DOP853 $f_0$")
    ax.plot(times, ref_f1, color="C1", linestyle="--",
            label=r"scipy DOP853 $f_1$")
    ax.set_xlabel("t"); ax.set_ylabel("spatial mean")
    ax.set_title("Component dynamics")
    ax.legend(loc="best", fontsize=9)

    # Panel C: error
    ax = axes[2]
    ax.semilogy(times, np.maximum(err_f0, 1e-16), color="C0", label=r"$|f_0 - f_0^{\rm ref}|$")
    ax.semilogy(times, np.maximum(err_f1, 1e-16), color="C1", label=r"$|f_1 - f_1^{\rm ref}|$")
    ax.set_xlabel("t"); ax.set_ylabel("absolute error")
    ax.set_title(f"FEM vs scipy ODE  (max = {max_err:.2e})")
    ax.legend(loc="best")

    fig.tight_layout()
    out_path = figures_dir / "07_time_dependent_rates.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "t_end": float(t_end),
        "dt": dt,
        "max_abs_error_vs_scipy": max_err,
        "lambda_0": LAMBDA_0,
        "alpha": ALPHA,
        "lambda_10": LAMBDA_10,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    print(f"max abs error vs scipy: {r['max_abs_error_vs_scipy']:.3e}")

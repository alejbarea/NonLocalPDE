"""
Scenario 3 — Strang splitting convergence.

Two panels in one figure:

* Panel A — commuting operators. With ``kernel = 0`` the convolution
  operator is trivially zero and commutes with the transition operator,
  so the Strang composition is exact for any ``dt``. Backward Euler does
  not benefit and shows the expected O(dt) convergence to the same
  scipy reference.

* Panel B — non-commuting operators. With two distinct Gaussian kernels
  ``K_narrow`` (length 0.15) and ``K_wide`` (length 0.4) the block
  convolution operator is no longer a scalar multiple of identity in the
  component direction, so ``[A, Lambda (x) I] != 0`` and Strang has a
  genuine O(dt^3) splitting error. The reference is a high-accuracy
  ``scipy.integrate.solve_ivp`` integration of the full semi-discrete
  ODE on the same mesh.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse.linalg import splu

from _shared import apply_style, ensure_output_dirs, fit_loglog_slope

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TimeStepper,
    TransitionRates,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


def _build_fe():
    mesh = TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]], max_area=0.1))
    return P1Space(mesh)


def _ic_gaussian_centered(x, y):
    return np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.05)


def _ic_uniform(x, y):
    return 1.0


def _kernel_narrow(dx, dy):
    L = 0.15
    return np.exp(-(dx * dx + dy * dy) / (2 * L * L)) / (2 * np.pi * L * L)


def _kernel_wide(dx, dy):
    L = 0.4
    return np.exp(-(dx * dx + dy * dy) / (2 * L * L)) / (2 * np.pi * L * L)


def _commuting_panel(ax, t_end):
    """Zero kernel: dynamics are pure 2x2 transition ODE per DOF."""
    fe = _build_fe()
    N = fe.num_dofs

    lambda_dict = {(0, 1): 0.3, (1, 0): 0.1}
    trans = TransitionRates(2, lambda_dict)
    Lambda = trans.get_transition_matrix()

    u0_per_dof = np.array([1.0, 1.0])
    exp_Lambda_t = expm(t_end * Lambda)
    u_ref_per_dof = exp_Lambda_t @ u0_per_dof
    u_ref = np.concatenate([np.full(N, u_ref_per_dof[0]),
                            np.full(N, u_ref_per_dof[1])])

    dt_values = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
    strang_errs, be_errs = [], []

    def zero_k(dx, dy):
        return 0.0

    for dt in dt_values:
        s_strang = TimeStepper(
            fe, kernel_funcs=[zero_k, zero_k], dt=dt, t_end=t_end,
            initial_condition_funcs=[_ic_uniform, _ic_uniform],
            transition_rates=trans, verbose=False,
        )
        s_strang.solve(verbose_steps=10**9)
        u_strang = s_strang.get_current_solution()
        strang_errs.append(float(np.linalg.norm(u_strang - u_ref)
                                 / np.linalg.norm(u_ref)))

        # Backward Euler reference: no transitions in TimeStepper means we
        # solve dot{u} = M^-1 A u (no transitions). To test BE against the
        # same problem (transition only, A=0) we drop `transition_rates` and
        # absorb the transition into a manual block solve. Easier: use the
        # built-in BE+transitions path by giving a non-Strang stepper... but
        # the TimeStepper always routes transitions through Strang. So we
        # simulate BE for the pure-transition ODE directly here.
        u_be = np.array([1.0, 1.0])
        I = np.eye(2)
        num_steps = int(round(t_end / dt))
        K = I - dt * Lambda
        K_lu = np.linalg.lu_factor = None  # placeholder
        from scipy.linalg import solve as la_solve
        for _ in range(num_steps):
            u_be = la_solve(K, u_be)
        u_be_full = np.concatenate([np.full(N, u_be[0]),
                                    np.full(N, u_be[1])])
        be_errs.append(float(np.linalg.norm(u_be_full - u_ref)
                             / np.linalg.norm(u_ref)))

    strang_errs = np.array(strang_errs)
    be_errs = np.array(be_errs)
    slope_strang = fit_loglog_slope(dt_values, strang_errs)
    slope_be = fit_loglog_slope(dt_values, be_errs)

    ax.loglog(dt_values, np.maximum(strang_errs, 1e-16), "o-", color="C0",
              label=f"Strang  (slope = {slope_strang:.2f})")
    ax.loglog(dt_values, np.maximum(be_errs, 1e-16), "s-", color="C3",
              label=f"Backward Euler (slope = {slope_be:.2f})")

    ref1 = be_errs[0] * (dt_values / dt_values[0])
    ax.loglog(dt_values, ref1, "k--", alpha=0.5, label="O(dt) ref")

    ax.set_xlabel("dt")
    ax.set_ylabel("rel. error vs exact reference")
    ax.set_title("(A) Commuting operators (kernel = 0)")
    ax.legend(loc="best", fontsize=8)

    return {
        "dt_values": dt_values.tolist(),
        "strang_errors": strang_errs.tolist(),
        "be_errors": be_errs.tolist(),
        "strang_slope": slope_strang,
        "be_slope": slope_be,
    }


def _noncommuting_panel(ax, t_end):
    """Two distinct kernels -> A is not a scalar in component dimension."""
    fe = _build_fe()
    N = fe.num_dofs

    lambda_dict = {(0, 1): 0.3, (1, 0): 0.1}
    trans = TransitionRates(2, lambda_dict)
    Lambda = trans.get_transition_matrix()

    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A0 = assemble_convolution_matrix(fe, _kernel_narrow, quadrature_order=3).toarray()
    A1 = assemble_convolution_matrix(fe, _kernel_wide, quadrature_order=3).toarray()
    M_lu = splu(M)
    B0 = np.column_stack([M_lu.solve(A0[:, j]) for j in range(N)])
    B1 = np.column_stack([M_lu.solve(A1[:, j]) for j in range(N)])

    vertices = fe.mesh.vertices
    u0_field = np.array([_ic_gaussian_centered(x, y) for x, y in vertices])
    u0 = np.concatenate([u0_field, u0_field])

    # Reference: high-accuracy scipy solve_ivp of the full semi-discrete ODE.
    # TimeStepper's multi-component model is d_t f_i = K_i * (sum_k f_k), so on
    # FE coefficients: du_i/dt = B_i (u_0 + u_1).
    Lambda_kron_I = np.kron(Lambda, np.eye(N))

    def rhs(t, u):
        u0_block = u[:N]
        u1_block = u[N:]
        sum_u = u0_block + u1_block
        conv = np.concatenate([B0 @ sum_u, B1 @ sum_u])
        return conv + Lambda_kron_I @ u

    sol = solve_ivp(rhs, (0.0, t_end), u0,
                    method="DOP853", rtol=1e-11, atol=1e-13)
    u_ref = sol.y[:, -1]

    dt_values = np.array([0.1, 0.05, 0.025, 0.0125, 0.00625])
    strang_errs = []

    def kernel_pair_0(dx, dy):
        return _kernel_narrow(dx, dy)

    def kernel_pair_1(dx, dy):
        return _kernel_wide(dx, dy)

    for dt in dt_values:
        s = TimeStepper(
            fe, kernel_funcs=[kernel_pair_0, kernel_pair_1], dt=dt, t_end=t_end,
            initial_condition_funcs=[_ic_gaussian_centered, _ic_gaussian_centered],
            transition_rates=trans, verbose=False,
        )
        s.solve(verbose_steps=10**9)
        u = s.get_current_solution()
        strang_errs.append(float(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)))

    strang_errs = np.array(strang_errs)
    slope_strang = fit_loglog_slope(dt_values, strang_errs)

    ax.loglog(dt_values, np.maximum(strang_errs, 1e-16), "o-", color="C0",
              label=f"Strang  (slope = {slope_strang:.2f})")

    # Strang is O(dt^3) per step, O(dt^2) global after accumulating over t_end/dt steps.
    ref2 = strang_errs[0] * (dt_values / dt_values[0]) ** 2
    ax.loglog(dt_values, ref2, "k--", alpha=0.5, label=r"O(dt$^2$) ref")

    ax.set_xlabel("dt")
    ax.set_ylabel("rel. error vs scipy solve_ivp")
    ax.set_title("(B) Non-commuting operators (two distinct kernels)")
    ax.legend(loc="best", fontsize=8)

    return {
        "dt_values": dt_values.tolist(),
        "strang_errors": strang_errs.tolist(),
        "strang_slope": slope_strang,
    }


def run() -> dict:
    apply_style()
    _, figures_dir = ensure_output_dirs()

    t_end = 0.5
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    panel_a = _commuting_panel(axes[0], t_end)
    panel_b = _noncommuting_panel(axes[1], t_end)

    fig.suptitle("Strang splitting convergence", y=1.02)
    fig.tight_layout()
    out_path = figures_dir / "strang_convergence.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "commuting": panel_a,
        "non_commuting": panel_b,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"commuting:     Strang slope = {r['commuting']['strang_slope']:.3f}, "
          f"BE slope = {r['commuting']['be_slope']:.3f}")
    print(f"non-commuting: Strang slope = {r['non_commuting']['strang_slope']:.3f} "
          f"(expected ~3)")

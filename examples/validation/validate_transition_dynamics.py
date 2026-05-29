"""
Scenario 1 — Transition dynamics vs scipy ODE.

Validates the multi-component transition operator by comparing FEM means
against `scipy.integrate.solve_ivp` (DOP853, rtol=1e-12) on three subcases:

* Pure exponential decay  (asymmetric, lambda_{1,0} = 1)
* Symmetric equilibrium   (lambda_{0,1} = lambda_{1,0} = 0.2)
* Asymmetric equilibrium  (lambda_{0,1} = 0.4, lambda_{1,0} = 0.1)

For each subcase the kernel is zero so dynamics reduce to a 2x2 linear ODE
and an exact scipy reference is available. Produces one PNG per subcase
(time series of both components + log-scale absolute-error subplot).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from _shared import apply_style, ensure_output_dirs

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TimeStepper,
    TransitionRates,
)


def _zero_kernel(dx, dy):
    return 0.0


def _build_fe():
    mesh = TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]], max_area=0.05))
    return P1Space(mesh)


def _run_subcase(
    name: str,
    lambda_dict: dict,
    ic_values: tuple[float, float],
    t_end: float,
    dt: float,
    figures_dir,
):
    fe = _build_fe()
    trans = TransitionRates(2, lambda_dict)

    ic_f0_val, ic_f1_val = ic_values
    stepper = TimeStepper(
        fe,
        kernel_funcs=[_zero_kernel, _zero_kernel],
        dt=dt,
        t_end=t_end,
        initial_condition_funcs=[lambda x, y, v=ic_f0_val: v,
                                 lambda x, y, v=ic_f1_val: v],
        transition_rates=trans,
        verbose=False,
    )
    stepper.solve(verbose_steps=10**9)

    N = fe.num_dofs
    times = np.array([t for t, _ in stepper.solution_history])
    f0_mean = np.array([u[:N].mean() for _, u in stepper.solution_history])
    f1_mean = np.array([u[N:].mean() for _, u in stepper.solution_history])

    Lambda = trans.get_transition_matrix()

    def rhs(t, u):
        return Lambda @ u

    # Clamp t_eval to lie strictly within the integration span; the stepper
    # accumulates dt over many steps and `times[-1]` may drift past t_end by
    # ~1e-15.
    t_span_end = float(max(times[-1], t_end))
    sol = solve_ivp(
        rhs, (0.0, t_span_end), np.array([ic_f0_val, ic_f1_val]),
        method="DOP853", t_eval=times, rtol=1e-12, atol=1e-14,
    )
    ref0 = sol.y[0]
    ref1 = sol.y[1]

    err0 = np.abs(f0_mean - ref0)
    err1 = np.abs(f1_mean - ref1)
    denom = max(np.max(np.abs(ref0)), np.max(np.abs(ref1)), 1e-30)
    max_rel_error = float(max(np.max(err0), np.max(err1)) / denom)
    final_error = float(max(err0[-1], err1[-1]))

    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})

    axes[0].plot(times, f0_mean, color="C0", label=r"$\bar f_0$ FEM")
    axes[0].plot(times, ref0, color="C0", linestyle="--", label=r"$f_0$ scipy")
    axes[0].plot(times, f1_mean, color="C1", label=r"$\bar f_1$ FEM")
    axes[0].plot(times, ref1, color="C1", linestyle="--", label=r"$f_1$ scipy")
    axes[0].set_ylabel("component value")
    axes[0].set_title(f"Transition dynamics — {name}")
    axes[0].legend(loc="best", ncol=2)

    axes[1].semilogy(times, np.maximum(err0, 1e-16), color="C0", label=r"|FEM - scipy| component 0")
    axes[1].semilogy(times, np.maximum(err1, 1e-16), color="C1", label=r"|FEM - scipy| component 1")
    axes[1].set_xlabel("time t")
    axes[1].set_ylabel("absolute error")
    axes[1].legend(loc="best")

    fig.tight_layout()
    slug = name.lower().replace(" ", "_")
    out_path = figures_dir / f"transition_{slug}.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "name": name,
        "max_rel_error": max_rel_error,
        "final_error": final_error,
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
    }


def run() -> dict:
    """Generate all three transition-dynamics figures and return a metrics dict."""
    apply_style()
    _, figures_dir = ensure_output_dirs()

    subcases = [
        ("pure_decay",
         {(1, 0): 1.0},                       # rate from component 0 to component 1
         (1.0, 0.0), 1.0, 0.01),
        ("equilibrium_symmetric",
         {(0, 1): 0.2, (1, 0): 0.2},
         (1.0, 0.5), 15.0, 0.05),
        ("equilibrium_asymmetric",
         {(0, 1): 0.4, (1, 0): 0.1},
         (1.0, 0.0), 12.0, 0.05),
    ]

    results = {}
    for name, lambda_dict, ics, t_end, dt in subcases:
        results[name] = _run_subcase(name, lambda_dict, ics, t_end, dt, figures_dir)
    return results


if __name__ == "__main__":
    metrics = run()
    for name, m in metrics.items():
        print(f"{name:30s}  max_rel_error={m['max_rel_error']:.3e}  "
              f"final_error={m['final_error']:.3e}  -> {m['figure']}")

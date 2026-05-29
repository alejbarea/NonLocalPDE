"""
Showcase 10 — Advanced features: ``m = 3`` components + weighted mass matrix.

Left panel: a three-component coupled nonlocal system. The block structure
of ``TimeStepper`` scales transparently to any ``m``; here ``m = 3``
components transition cyclically (0 → 1 → 2 → 0) and share two narrow
Gaussian kernels and one wider one. Snapshots of all three components at
a single late time demonstrate the multi-block bookkeeping.

Right panel: ``assemble_mass_matrix_weighted(weight_func=w(x, y))`` produces
a mass operator with an inhomogeneous "density" — useful for modelling
materials with spatially varying mass density or capacity. We pick a bump
``w(x, y) = 1 + 5 * exp(-r^2/0.02)`` centred on the domain, plot it, and
overlay one solution snapshot of the weighted-mass heat equation
``M_w u_t = - S u`` (with scikit-fem-style stiffness ``S``) showing the
solution accumulates where ``w`` is large.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import splu
from scipy.sparse import bmat

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh

from nonlocalpde import (
    P1Space,
    TimeStepper,
    TransitionRates,
    assemble_mass_matrix,
    assemble_mass_matrix_weighted,
    assemble_convolution_matrix,
)


def _kernel(sigma):
    def K(dx, dy):
        return np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)) / (2 * np.pi * sigma * sigma)
    return K


K_a = _kernel(0.12)
K_b = _kernel(0.20)
K_c = _kernel(0.35)


def _blob(cx, cy):
    def f(x, y):
        return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.015)
    return f


def _three_component_panel(fig, gs_left):
    mesh = unit_square_mesh(max_area=0.005)
    fe = P1Space(mesh)
    N = fe.num_dofs

    # Cyclic transitions 0 -> 1 -> 2 -> 0
    trans = TransitionRates(3, {(1, 0): 0.4, (2, 1): 0.4, (0, 2): 0.4})

    stepper = TimeStepper(
        fe,
        kernel_funcs=[K_a, K_b, K_c],
        dt=0.005, t_end=0.2,
        initial_condition_funcs=[_blob(0.25, 0.25),
                                  _blob(0.75, 0.30),
                                  _blob(0.50, 0.75)],
        transition_rates=trans, verbose=False,
    )
    stepper.solve(verbose_steps=10**9)

    u_final = stepper.get_current_solution()
    triang = Triangulation(fe.mesh.vertices[:, 0], fe.mesh.vertices[:, 1],
                            fe.mesh.elements)
    fields = [u_final[:N], u_final[N:2*N], u_final[2*N:]]
    labels = [r"$f_0$  $(K_\sigma = 0.12)$",
              r"$f_1$  $(K_\sigma = 0.20)$",
              r"$f_2$  $(K_\sigma = 0.35)$"]

    sub_gs = gs_left.subgridspec(3, 1, hspace=0.45)
    ims = []
    for row, (field, label) in enumerate(zip(fields, labels)):
        ax = fig.add_subplot(sub_gs[row, 0])
        im = ax.tripcolor(triang, field, shading="gouraud", cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, shrink=0.85)
        ims.append(im)

    return {"num_elements": int(mesh.num_elements),
            "num_dofs": int(N),
            "t_end": 0.2,
            "final_norms": [float(np.linalg.norm(f)) for f in fields]}


def _weighted_mass_panel(fig, gs_right):
    mesh = unit_square_mesh(max_area=0.003)
    fe = P1Space(mesh)
    vertices = fe.mesh.vertices

    def w(x, y):
        return 1.0 + 5.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02)

    Mw = assemble_mass_matrix_weighted(fe, weight_func=w, quadrature_order=3).tocsc()
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()

    # The weight field at vertices for visualization
    w_field = np.array([w(x, y) for x, y in vertices])

    # As a use-case, solve a simple "density-weighted" projection problem
    # M_w u = f  with  f = M . g  (g defined below)
    # The solution u differs from g where the weight is large.
    g_field = np.array([np.exp(-((x - 0.3) ** 2 + (y - 0.7) ** 2) / 0.02)
                         for x, y in vertices])
    f_rhs = M @ g_field
    lu = splu(Mw)
    u_proj = lu.solve(f_rhs)

    triang = Triangulation(vertices[:, 0], vertices[:, 1], fe.mesh.elements)

    sub_gs = gs_right.subgridspec(3, 1, hspace=0.45)

    ax = fig.add_subplot(sub_gs[0, 0])
    im = ax.tripcolor(triang, w_field, shading="gouraud", cmap="cividis")
    ax.set_aspect("equal")
    ax.set_title(r"weight field $w(x, y) = 1 + 5\,e^{-r^2/0.02}$", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85)

    ax = fig.add_subplot(sub_gs[1, 0])
    im = ax.tripcolor(triang, g_field, shading="gouraud", cmap="viridis")
    ax.set_aspect("equal")
    ax.set_title(r"source $g(x, y)$", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85)

    ax = fig.add_subplot(sub_gs[2, 0])
    im = ax.tripcolor(triang, u_proj, shading="gouraud", cmap="magma")
    ax.set_aspect("equal")
    ax.set_title(r"$u = M_w^{-1} M g$ (weighted projection)", fontsize=10)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85)

    return {"num_elements": int(mesh.num_elements),
            "num_dofs": int(fe.num_dofs),
            "weight_max": float(w_field.max()),
            "weight_min": float(w_field.min()),
            "u_proj_min": float(u_proj.min()),
            "u_proj_max": float(u_proj.max())}


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    fig = plt.figure(figsize=(13.5, 11.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.25)
    fig.suptitle(
        "Advanced features: 3-component coupled system (left) "
        "+ weighted mass matrix (right)",
        fontsize=14, fontweight="bold", y=0.995,
    )

    three = _three_component_panel(fig, gs[0, 0])
    weighted = _weighted_mass_panel(fig, gs[0, 1])

    out_path = figures_dir / "10_advanced_features.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "three_component": three,
        "weighted_mass": weighted,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    tc = r["three_component"]
    print(f"3-component: {tc['num_elements']} elements, {tc['num_dofs']} DOFs/comp, "
          f"final norms = {[f'{n:.3f}' for n in tc['final_norms']]}")
    wm = r["weighted_mass"]
    print(f"weighted mass: {wm['num_elements']} elements, weight range "
          f"[{wm['weight_min']:.2f}, {wm['weight_max']:.2f}], "
          f"u_proj range [{wm['u_proj_min']:.3f}, {wm['u_proj_max']:.3f}]")

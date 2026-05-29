"""
Showcase 08 — Spatially-varying transition rates.

The ``TransitionRates`` class accepts a callable of two arguments (``x``,
``y``) for each ``(i, j)`` rate. Here ``lambda_{(0,1)}(x, y) = gamma * exp(-r^2/sigma^2)``
turns on the f_1 -> f_0 conversion only inside a disc near the centre of
the domain.

Strang splitting requires constant rates, so this scenario routes through
plain Backward Euler. The transition matrix is assembled once via
``assemble_transition_matrix(..., constant=False)``, which uses the
3-vertex P1 interpolation of the rate at every quadrature point (fixed in
a prior bug-fix pass).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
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


GAMMA = 0.5
SIGMA = 0.12


def lambda_01_xy(x, y):
    r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
    return GAMMA * np.exp(-r2 / (SIGMA * SIGMA))


def _kernel(dx, dy):
    return np.exp(-(dx * dx + dy * dy) / (2 * 0.15 * 0.15)) / (2 * np.pi * 0.15 * 0.15)


def _ic_f0(x, y):
    return 0.0


def _ic_f1(x, y):
    return 1.0


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.003)
    fe = P1Space(mesh)
    N = fe.num_dofs

    trans = TransitionRates(2, {(0, 1): lambda_01_xy, (1, 0): 0.0})

    # Spatial rate field at DOFs (for assemble_transition_matrix(constant=False)).
    vertices = fe.mesh.vertices
    Lambda_field = trans.get_transition_matrix(
        vertices[:, 0], vertices[:, 1])

    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()
    A = assemble_convolution_matrix(fe, _kernel, quadrature_order=3).tocsr()
    A_block = bmat([[A, A], [A, A]], format="csr").tocsc()

    T = assemble_transition_matrix(
        fe, Lambda_field, constant=False, quadrature_order=3).tocsc()
    M_block = bmat([[M, None], [None, M]], format="csr").tocsc()

    f0_init = np.array([_ic_f0(x, y) for x, y in vertices])
    f1_init = np.array([_ic_f1(x, y) for x, y in vertices])
    u = np.concatenate([f0_init, f1_init])

    dt = 0.01
    t_end = 0.6
    num_steps = int(round(t_end / dt))

    K_step = (M_block - dt * (A_block + T)).tocsc()
    lu = splu(K_step)
    for _ in range(num_steps):
        u = lu.solve(M_block @ u)
    f0_final = u[:N]
    f1_final = u[N:]

    triang = Triangulation(vertices[:, 0], vertices[:, 1], fe.mesh.elements)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    fig.suptitle(
        f"Spatially-varying transition rate  "
        f"$\\lambda_{{(0,1)}}(x,y) = {GAMMA}\\,\\exp(-r^2/{SIGMA}^2)$  "
        f"(disc-localised  $f_1\\!\\rightarrow\\!f_0$)",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # Panel A: lambda(x,y) on the mesh
    lambda_at_dofs = lambda_01_xy(vertices[:, 0], vertices[:, 1])
    ax = axes[0]
    im0 = ax.tripcolor(triang, lambda_at_dofs, shading="gouraud", cmap="viridis")
    ax.set_aspect("equal"); ax.set_title(r"$\lambda_{(0,1)}(x, y)$")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im0, ax=ax, shrink=0.85)

    # Panel B: f_0 at t_end (should grow in the disc)
    ax = axes[1]
    im1 = ax.tripcolor(triang, f0_final, shading="gouraud", cmap="magma")
    ax.set_aspect("equal"); ax.set_title(f"$f_0(x,y, t={t_end})$  "
                                          f"(max = {f0_final.max():.3f})")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im1, ax=ax, shrink=0.85)

    # Panel C: f_1 at t_end (should deplete in the disc)
    ax = axes[2]
    im2 = ax.tripcolor(triang, f1_final, shading="gouraud", cmap="cividis")
    ax.set_aspect("equal"); ax.set_title(f"$f_1(x,y, t={t_end})$  "
                                          f"(min = {f1_final.min():.3f})")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.colorbar(im2, ax=ax, shrink=0.85)

    fig.tight_layout()
    out_path = figures_dir / "08_spatial_rates.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "t_end": float(t_end),
        "dt": dt,
        "gamma": GAMMA,
        "sigma": SIGMA,
        "f0_max_final": float(f0_final.max()),
        "f0_min_final": float(f0_final.min()),
        "f1_max_final": float(f1_final.max()),
        "f1_min_final": float(f1_final.min()),
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    print(f"f0 range at t_end: [{r['f0_min_final']:.3f}, {r['f0_max_final']:.3f}]")
    print(f"f1 range at t_end: [{r['f1_min_final']:.3f}, {r['f1_max_final']:.3f}]")

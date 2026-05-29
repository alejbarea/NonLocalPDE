"""
Showcase 02 — Kernel zoo.

Top row: heatmaps of four kernels K(dx, dy) over the same dx, dy window.
Bottom row: each kernel's action on the same Gaussian initial condition —
``(M^{-1} A) u_0`` rendered as a triplot. Visualises the qualitative spreading
behaviour each kernel induces.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import splu

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh, KERNELS, kernel_callable

from nonlocalpde import (
    P1Space,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


def _ic_gaussian(x, y):
    return np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02)


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.003)
    fe = P1Space(mesh)
    M = assemble_mass_matrix(fe, quadrature_order=3).tocsc()

    # Initial condition vector.
    vertices = fe.mesh.vertices
    u0 = np.array([_ic_gaussian(x, y) for x, y in vertices])
    M_lu = splu(M)

    grid_w = 0.5
    g = np.linspace(-grid_w, grid_w, 220)
    DX, DY = np.meshgrid(g, g)

    triang = Triangulation(vertices[:, 0], vertices[:, 1], fe.mesh.elements)

    fig, axes = plt.subplots(2, len(KERNELS), figsize=(15.5, 7.6))
    fig.suptitle("Kernel zoo: shape (top) and one-step action on Gaussian IC (bottom)",
                 fontsize=14, fontweight="bold", y=0.995)

    metrics = []
    for col, (name, info) in enumerate(KERNELS.items()):
        K = kernel_callable(name)
        # Top-row: kernel heatmap (log-scale colour for the singular log kernel).
        Kvals = K(DX, DY)
        ax = axes[0, col]
        # use symlog if range spans many orders of magnitude
        finite = np.isfinite(Kvals)
        vmin, vmax = float(np.min(Kvals[finite])), float(np.max(Kvals[finite]))
        if vmin > 0 and vmax / max(vmin, 1e-30) > 1e3:
            im = ax.pcolormesh(DX, DY, np.log10(Kvals + 1e-30),
                               cmap="magma", shading="auto")
            label = r"$\log_{10} K(dx, dy)$"
        else:
            im = ax.pcolormesh(DX, DY, Kvals, cmap="magma", shading="auto")
            label = "K(dx, dy)"
        fig.colorbar(im, ax=ax, shrink=0.85)
        ax.set_title(info["label"], fontsize=10)
        ax.set_xlabel("dx"); ax.set_ylabel("dy")
        ax.set_aspect("equal")

        # Bottom-row: M^-1 A u_0 visualised
        A = assemble_convolution_matrix(fe, K, quadrature_order=3)
        Av = (A @ u0).real
        result = M_lu.solve(Av)
        ax2 = axes[1, col]
        tp = ax2.tripcolor(triang, result, shading="gouraud", cmap="viridis")
        ax2.set_aspect("equal")
        ax2.set_title(f"$M^{{-1}} A\\,u_0$  (max = {result.max():.2g})")
        ax2.set_xlabel("x"); ax2.set_ylabel("y")
        fig.colorbar(tp, ax=ax2, shrink=0.85)
        metrics.append({"kernel": name, "max": float(result.max()),
                        "min": float(result.min())})

    fig.tight_layout()
    out_path = figures_dir / "02_kernel_zoo.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "per_kernel": metrics,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    for m in r["per_kernel"]:
        print(f"  {m['kernel']:<14s} max(M^-1 A u_0) = {m['max']:.3e}  "
              f"min = {m['min']:.3e}")

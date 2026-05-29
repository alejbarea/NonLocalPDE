"""
Showcase 01 — Mesh and P1 finite-element basis.

Top row: the unit square triangulated at three resolutions. Bottom row: the
three P1 basis functions on the reference triangle as contour plots, with
their vertex nodes overlaid.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh

from nonlocalpde import P1Space, ReferenceTriangle


def _plot_mesh(ax, mesh, title: str):
    verts = mesh.vertices
    for tri in mesh.elements:
        loop = np.r_[tri, tri[:1]]
        ax.plot(verts[loop, 0], verts[loop, 1], color="#444", linewidth=0.5)
    ax.scatter(verts[:, 0], verts[:, 1], s=4, color="C0")
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title(title)


def _plot_basis(ax, label_idx: int):
    n = 200
    xi = np.linspace(0.0, 1.0, n)
    eta = np.linspace(0.0, 1.0, n)
    Xi, Eta = np.meshgrid(xi, eta)
    mask = (Xi + Eta) <= 1.0 + 1e-9
    N1, N2, N3 = ReferenceTriangle.basis(Xi, Eta)
    fields = {0: N1, 1: N2, 2: N3}
    names = {0: r"$N_1 = 1 - \xi - \eta$", 1: r"$N_2 = \xi$", 2: r"$N_3 = \eta$"}
    Z = np.where(mask, fields[label_idx], np.nan)

    cf = ax.contourf(Xi, Eta, Z, levels=15, cmap="viridis")
    # Triangle outline
    ax.plot([0, 1, 0, 0], [0, 0, 1, 0], color="k", linewidth=1.4)
    # Vertices
    ax.scatter([0, 1, 0], [0, 0, 1], s=40, color="white", edgecolor="k", zorder=3)
    for (vx, vy, vn) in [(0, 0, 1), (1, 0, 2), (0, 1, 3)]:
        ax.annotate(f"v{vn}", (vx, vy), textcoords="offset points",
                    xytext=(8, 8), fontsize=10)
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    ax.set_aspect("equal")
    ax.set_title(names[label_idx])
    ax.set_xlabel(r"$\xi$"); ax.set_ylabel(r"$\eta$")
    return cf


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    fig = plt.figure(figsize=(12.0, 8.6))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

    # Three mesh resolutions
    resolutions = [
        ("Coarse", 0.05),
        ("Medium", 0.01),
        ("Fine",   0.002),
    ]
    info = []
    for col, (label, area) in enumerate(resolutions):
        ax = fig.add_subplot(gs[0, col])
        mesh = unit_square_mesh(area)
        fe = P1Space(mesh)
        ne, nd = mesh.num_elements, fe.num_dofs
        _plot_mesh(ax, mesh,
                   f"{label}\n max_area = {area}\n {ne} elements, {nd} DOFs")
        info.append({"resolution": label, "max_area": area,
                     "num_elements": int(ne), "num_dofs": int(nd)})

    # Three P1 basis function contours
    last_cf = None
    for col in range(3):
        ax = fig.add_subplot(gs[1, col])
        last_cf = _plot_basis(ax, col)

    cbar = fig.colorbar(last_cf, ax=fig.axes[3:], shrink=0.85, pad=0.02)
    cbar.set_label("basis function value")

    fig.suptitle("Triangular mesh refinement and P1 reference-element basis",
                 fontsize=14, fontweight="bold", y=0.99)

    out_path = figures_dir / "01_mesh_and_basis.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_info": info,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    for m in r["mesh_info"]:
        print(f"  {m['resolution']:<6s} area={m['max_area']:.4f} "
              f"elements={m['num_elements']:5d}  DOFs={m['num_dofs']:5d}")

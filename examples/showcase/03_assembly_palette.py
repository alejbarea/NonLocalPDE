"""
Showcase 03 — Assembly palette.

Sparsity patterns of every public assembly entry point: local mass, weighted
mass, nonlocal mass, convolution stiffness, and a 2-component block transition
matrix. Each panel labels matrix shape, non-zeros, and sparsity.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh, kernel_callable

from nonlocalpde import (
    P1Space,
    TransitionRates,
    assemble_mass_matrix,
    assemble_mass_matrix_weighted,
    assemble_nonlocal_mass_matrix,
    assemble_convolution_matrix,
    assemble_transition_matrix,
)


def _w(x, y):
    return 1.0 + 2.0 * x


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    mesh = unit_square_mesh(max_area=0.01)
    fe = P1Space(mesh)
    K = kernel_callable("gaussian")

    M = assemble_mass_matrix(fe, quadrature_order=3)
    Mw = assemble_mass_matrix_weighted(fe, weight_func=_w, quadrature_order=3)
    Mnl = assemble_nonlocal_mass_matrix(fe, quadrature_order=3)
    A = assemble_convolution_matrix(fe, K, quadrature_order=3)

    Lambda = TransitionRates(2, {(0, 1): 0.3, (1, 0): 0.7}).get_transition_matrix()
    T = assemble_transition_matrix(fe, Lambda, constant=True, quadrature_order=3)

    panels = [
        ("$M$ — mass", M),
        ("$M_w$ — weighted ($w = 1 + 2x$)", Mw),
        ("$M_{nl}$ — nonlocal mass", Mnl),
        ("$A$ — convolution (Gaussian)", A),
        (r"$T$ — block transition (2 comp., $\Lambda \otimes M$)", T),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.6))
    fig.suptitle("Assembly palette: sparsity patterns of every NonLocalPDE matrix",
                 fontsize=14, fontweight="bold", y=1.02)

    info = []
    for ax, (title, mat) in zip(axes, panels):
        mat_csr = mat.tocsr()
        n = mat_csr.shape[0]
        nnz = mat_csr.nnz
        sparsity = 100.0 * (1.0 - nnz / (n * n))
        ax.spy(mat_csr, markersize=1.5, color="C0")
        ax.set_title(f"{title}\n shape ({n}, {n})  nnz = {nnz}  "
                     f"sparsity = {sparsity:.1f}%", fontsize=10)
        ax.set_xticks([0, n - 1]); ax.set_yticks([0, n - 1])
        info.append({"name": title, "shape": (n, n), "nnz": int(nnz),
                     "sparsity_pct": float(sparsity)})

    fig.tight_layout()
    out_path = figures_dir / "03_assembly_palette.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "mesh_elements": int(mesh.num_elements),
        "mesh_dofs": int(fe.num_dofs),
        "matrices": info,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"mesh: {r['mesh_elements']} elements, {r['mesh_dofs']} DOFs")
    for m in r["matrices"]:
        print(f"  {m['name']:<40s} shape={m['shape']}  nnz={m['nnz']}  "
              f"sparsity={m['sparsity_pct']:.1f}%")

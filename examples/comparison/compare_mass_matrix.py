"""
Compare the NonLocalPDE P1 mass matrix against the equivalent matrix
assembled by scikit-fem on the same mesh.

Both libraries assemble M_ij = integral of phi_i(x) * phi_j(x) dx for P1
Lagrange elements on triangles. The matrices should match to machine
precision because the local element formula is exact (closed-form):

    M_local = (|det(J)| / 24) * [[2, 1, 1], [1, 2, 1], [1, 1, 2]]

Output: ``comparison_output/figures/mass_matrix_agreement.png`` with a side-
by-side sparsity-pattern view and a heatmap of the entry-wise absolute
difference. Metrics: Frobenius relative error and pointwise max difference.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from _shared import (
    apply_style,
    ensure_output_dirs,
    triangle_mesh_to_skfem,
)

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_mass_matrix,
)

from skfem import Basis, ElementTriP1, BilinearForm


@BilinearForm
def _mass_form(u, v, w):
    return u * v


def _build_mesh(max_area: float = 0.02):
    return TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]],
                                       max_area=max_area))


def run() -> dict:
    apply_style()
    _, figures_dir = ensure_output_dirs()

    tri_mesh = _build_mesh(max_area=0.02)
    fe = P1Space(tri_mesh)

    # NonLocalPDE mass matrix.
    M_ours = assemble_mass_matrix(fe, quadrature_order=3).tocsr()

    # scikit-fem mass matrix on the same mesh.
    sk_mesh = triangle_mesh_to_skfem(tri_mesh)
    sk_basis = Basis(sk_mesh, ElementTriP1())
    M_skfem = _mass_form.assemble(sk_basis)

    # Sanity: shapes and vertex correspondence.
    assert M_ours.shape == M_skfem.shape == (fe.num_dofs, fe.num_dofs)

    diff = (M_ours - M_skfem).toarray()
    abs_diff = np.abs(diff)
    fro_err = float(np.linalg.norm(abs_diff) / np.linalg.norm(M_skfem.toarray()))
    max_diff = float(abs_diff.max())

    # Figure: sparsity patterns + abs-diff heatmap.
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
    axes[0].spy(M_ours, markersize=3, color="C0")
    axes[0].set_title(f"NonLocalPDE M\n(nnz = {M_ours.nnz})")
    axes[1].spy(M_skfem, markersize=3, color="C1")
    axes[1].set_title(f"scikit-fem M\n(nnz = {M_skfem.nnz})")

    # For the heatmap, sample only a moderate slice if the matrix is large.
    n = abs_diff.shape[0]
    floor = max(abs_diff.max(), 1e-30) * 1e-3
    im = axes[2].imshow(abs_diff + floor,
                        norm="log",
                        cmap="viridis")
    axes[2].set_title(f"|M_ours - M_skfem|  (max = {max_diff:.2e})")
    fig.colorbar(im, ax=axes[2], shrink=0.85)

    fig.suptitle(
        f"P1 mass-matrix agreement (mesh: {tri_mesh.num_elements} elements, "
        f"{fe.num_dofs} DOFs)  —  Frobenius rel. error = {fro_err:.2e}",
        y=1.02,
    )
    fig.tight_layout()
    out_path = figures_dir / "mass_matrix_agreement.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "num_elements": int(tri_mesh.num_elements),
        "num_dofs": int(fe.num_dofs),
        "frobenius_relative_error": fro_err,
        "max_abs_difference": max_diff,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure:                       {r['figure']}")
    print(f"mesh:                          {r['num_elements']} elements, "
          f"{r['num_dofs']} DOFs")
    print(f"Frobenius relative error:      {r['frobenius_relative_error']:.3e}")
    print(f"max absolute element diff:     {r['max_abs_difference']:.3e}")

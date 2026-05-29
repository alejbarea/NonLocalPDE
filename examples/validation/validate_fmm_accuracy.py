"""
Scenario 4 — FMM assembly accuracy.

Compares the three FMM convolution-assembly variants (``_fmm``, ``_fmm_fast``,
``_fmm_optimized``) against the exact ``assemble_convolution_matrix`` reference.
The relative error is the Frobenius-norm matrix error
``||A_fmm - A_ref||_F / ||A_ref||_F``.

Two figures:

1. ``fmm_error_vs_cutoff.png`` — sweep ``cutoff_multiplier`` at three mesh
   resolutions, showing how aggressively the far-field can be pushed before
   accuracy degrades.

2. ``fmm_error_vs_mesh_size.png`` — at the default cutoff, sweep mesh size
   to show how the approximation behaves with refinement.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from _shared import apply_style, ensure_output_dirs

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_convolution_matrix,
)
from nonlocalpde.fe import (
    assemble_convolution_matrix_fmm,
    assemble_convolution_matrix_fmm_fast,
    assemble_convolution_matrix_fmm_optimized,
)


def kernel(dx, dy):
    return 1.0 / (1.0 + np.sqrt(dx * dx + dy * dy))


def _make_fe(max_area: float):
    mesh = TriangleMesh(generate_mesh([[0, 0], [2, 0], [2, 2], [0, 2]], max_area=max_area))
    return P1Space(mesh)


def _rel_err(A_fmm, A_ref):
    diff = (A_fmm - A_ref).toarray()
    return float(np.linalg.norm(diff) / np.linalg.norm(A_ref.toarray()))


VARIANTS = [
    ("fmm",           assemble_convolution_matrix_fmm),
    ("fmm_fast",      assemble_convolution_matrix_fmm_fast),
    ("fmm_optimized", assemble_convolution_matrix_fmm_optimized),
]


def _error_vs_cutoff(figures_dir):
    mesh_sizes = [
        ("coarse", 0.2),
        ("medium", 0.1),
        ("fine",   0.05),
    ]
    cutoffs = np.array([1.5, 2.0, 2.5, 3.0, 3.5])

    fig, axes = plt.subplots(1, len(mesh_sizes), figsize=(13.0, 4.4), sharey=True)

    results = {}
    for ax, (label, max_area) in zip(axes, mesh_sizes):
        fe = _make_fe(max_area)
        A_ref = assemble_convolution_matrix(fe, kernel, quadrature_order=3)
        results[label] = {"num_elements": fe.mesh.num_elements, "per_variant": {}}

        for vname, vfunc in VARIANTS:
            errs = []
            for c in cutoffs:
                A = vfunc(fe, kernel, quadrature_order=3, cutoff_multiplier=float(c))
                errs.append(_rel_err(A, A_ref))
            results[label]["per_variant"][vname] = errs
            ax.semilogy(cutoffs, np.maximum(errs, 1e-16), "o-", label=vname)

        ax.set_xlabel("cutoff_multiplier")
        ax.set_title(f"{label}  ({fe.mesh.num_elements} elements)")
        ax.legend(loc="best", fontsize=8)
    axes[0].set_ylabel(r"$\|A_{\mathrm{FMM}} - A_{\mathrm{ref}}\|_F / \|A_{\mathrm{ref}}\|_F$")

    fig.suptitle("FMM accuracy vs cutoff_multiplier (kernel = 1/(1+r))", y=1.02)
    fig.tight_layout()
    out_path = figures_dir / "fmm_error_vs_cutoff.png"
    fig.savefig(out_path)
    plt.close(fig)
    return {"figure": out_path.relative_to(figures_dir.parent).as_posix(), "data": results,
            "cutoffs": cutoffs.tolist()}


def _error_vs_mesh_size(figures_dir, cutoff: float = 2.5):
    areas = [0.4, 0.2, 0.1, 0.05]

    elements_per_area = {}
    per_variant_errors = {vname: [] for vname, _ in VARIANTS}

    for area in areas:
        fe = _make_fe(area)
        A_ref = assemble_convolution_matrix(fe, kernel, quadrature_order=3)
        elements_per_area[area] = fe.mesh.num_elements
        for vname, vfunc in VARIANTS:
            A = vfunc(fe, kernel, quadrature_order=3, cutoff_multiplier=cutoff)
            per_variant_errors[vname].append(_rel_err(A, A_ref))

    elements = np.array([elements_per_area[a] for a in areas])

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for vname in per_variant_errors:
        ax.semilogy(elements, np.maximum(per_variant_errors[vname], 1e-16), "o-",
                    label=vname)
    ax.set_xlabel("number of elements")
    ax.set_ylabel(r"$\|A_{\mathrm{FMM}} - A_{\mathrm{ref}}\|_F / \|A_{\mathrm{ref}}\|_F$")
    ax.set_title(f"FMM accuracy vs mesh size (cutoff_multiplier = {cutoff})")
    ax.legend(loc="best")
    fig.tight_layout()
    out_path = figures_dir / "fmm_error_vs_mesh_size.png"
    fig.savefig(out_path)
    plt.close(fig)
    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "elements": elements.tolist(),
        "per_variant": per_variant_errors,
    }


def run() -> dict:
    apply_style()
    _, figures_dir = ensure_output_dirs()

    vs_cutoff = _error_vs_cutoff(figures_dir)
    vs_mesh = _error_vs_mesh_size(figures_dir)

    return {"vs_cutoff": vs_cutoff, "vs_mesh": vs_mesh}


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['vs_cutoff']['figure']}")
    for mesh_label, info in r["vs_cutoff"]["data"].items():
        print(f"  {mesh_label} ({info['num_elements']} elems):")
        for vname, errs in info["per_variant"].items():
            cutoffs = r["vs_cutoff"]["cutoffs"]
            pairs = ", ".join(f"c={c:.1f}:{e:.2e}" for c, e in zip(cutoffs, errs))
            print(f"    {vname}: {pairs}")

    print(f"\nfigure: {r['vs_mesh']['figure']}")
    print(f"  elements: {r['vs_mesh']['elements']}")
    for vname, errs in r["vs_mesh"]["per_variant"].items():
        print(f"  {vname}: {[f'{e:.2e}' for e in errs]}")

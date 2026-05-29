"""
Showcase 04 — FMM acceleration: accuracy and timing tradeoffs.

Left panel: relative matrix error of each FMM variant vs ``cutoff_multiplier``
on a fixed mesh, against the exact base assembly. Right panel: assembly wall-
clock time of the base path vs the three FMM variants across three mesh sizes.
Shows the tradeoff between cutoff aggressiveness and accuracy, and which
variant gives the best speedup.
"""

from __future__ import annotations

import time
import numpy as np
import matplotlib.pyplot as plt

from _shared import apply_report_style, ensure_output_dirs, unit_square_mesh

from nonlocalpde import P1Space, assemble_convolution_matrix
from nonlocalpde.fe import (
    assemble_convolution_matrix_fmm,
    assemble_convolution_matrix_fmm_fast,
    assemble_convolution_matrix_fmm_optimized,
)


def K(dx, dy):
    return 1.0 / (1.0 + np.sqrt(dx * dx + dy * dy))


def _frob_rel(A, A_ref):
    diff = (A - A_ref).toarray()
    return float(np.linalg.norm(diff) / np.linalg.norm(A_ref.toarray()))


VARIANTS = [
    ("fmm",           assemble_convolution_matrix_fmm,           "C0", "o"),
    ("fmm_fast",      assemble_convolution_matrix_fmm_fast,      "C1", "s"),
    ("fmm_optimized", assemble_convolution_matrix_fmm_optimized, "C2", "^"),
]


def _accuracy_panel(ax):
    mesh = unit_square_mesh(max_area=0.02)
    fe = P1Space(mesh)
    A_ref = assemble_convolution_matrix(fe, K, quadrature_order=3)
    cutoffs = np.array([1.5, 2.0, 2.5, 3.0, 3.5])

    rows = {}
    for name, fn, color, marker in VARIANTS:
        errs = []
        for c in cutoffs:
            A = fn(fe, K, quadrature_order=3, cutoff_multiplier=float(c))
            errs.append(_frob_rel(A, A_ref))
        ax.semilogy(cutoffs, np.maximum(errs, 1e-16),
                    marker=marker, color=color, label=name, linewidth=1.8,
                    markersize=8)
        rows[name] = errs

    ax.set_xlabel("cutoff_multiplier")
    ax.set_ylabel(r"$\|A_{\mathrm{FMM}} - A_{\mathrm{ref}}\|_F / \|A_{\mathrm{ref}}\|_F$")
    ax.set_title(f"Accuracy vs cutoff  ({mesh.num_elements} elements)")
    ax.legend(loc="best", fontsize=10)
    return {"cutoffs": cutoffs.tolist(),
            "num_elements": int(mesh.num_elements),
            "errors": rows}


def _timing_panel(ax):
    mesh_areas = [0.02, 0.01, 0.005]
    n_elements = []
    method_times = {"base": [], **{name: [] for name, _, _, _ in VARIANTS}}

    for area in mesh_areas:
        mesh = unit_square_mesh(max_area=area)
        fe = P1Space(mesh)
        n_elements.append(mesh.num_elements)

        t0 = time.perf_counter()
        _ = assemble_convolution_matrix(fe, K, quadrature_order=3)
        method_times["base"].append(time.perf_counter() - t0)

        for name, fn, _, _ in VARIANTS:
            t0 = time.perf_counter()
            _ = fn(fe, K, quadrature_order=3, cutoff_multiplier=2.5)
            method_times[name].append(time.perf_counter() - t0)

    width = 0.18
    x = np.arange(len(mesh_areas))
    colors = {"base": "#444", "fmm": "C0", "fmm_fast": "C1", "fmm_optimized": "C2"}
    labels = ["base", *[v[0] for v in VARIANTS]]
    for i, label in enumerate(labels):
        ax.bar(x + (i - 1.5) * width, method_times[label], width,
               color=colors[label], label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{n} el." for n in n_elements])
    ax.set_yscale("log")
    ax.set_ylabel("wall-clock assembly time (s, log)")
    ax.set_title("Timing across mesh sizes  (cutoff = 2.5)")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, which="both", axis="y", alpha=0.25)

    return {"mesh_n_elements": n_elements, "timings_seconds": method_times}


def run() -> dict:
    apply_report_style()
    _, figures_dir = ensure_output_dirs()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    acc = _accuracy_panel(axes[0])
    tim = _timing_panel(axes[1])

    fig.suptitle("FMM acceleration: accuracy vs cutoff and assembly cost",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = figures_dir / "04_fmm_tradeoffs.png"
    fig.savefig(out_path)
    plt.close(fig)

    return {
        "figure": out_path.relative_to(figures_dir.parent).as_posix(),
        "accuracy": acc,
        "timing": tim,
    }


if __name__ == "__main__":
    r = run()
    print(f"figure: {r['figure']}")
    print(f"accuracy mesh elements: {r['accuracy']['num_elements']}")
    print(f"timing mesh sizes: {r['timing']['mesh_n_elements']}")
    for name, ts in r["timing"]["timings_seconds"].items():
        print(f"  {name:<14s} times: {[f'{t:.2f}' for t in ts]}")

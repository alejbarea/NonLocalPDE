"""
Shared helpers for the NonLocalPDE validation suite.

Provides:

* `ensure_output_dirs` — create the validation_output/{,figures} directories.
* `apply_style` — consistent matplotlib styling.
* `sample_fem_at_points` — barycentric interpolation of FEM coefficient vectors
  at arbitrary (x, y) points.
* `format_markdown_table` — build a markdown table from a list of dict rows.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Allow scenario scripts to import `nonlocalpde.*` whether or not the package
# is pip-installed.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def ensure_output_dirs(root: str = "validation_output") -> tuple[Path, Path]:
    """Create the validation output directories under the repo root.

    Returns
    -------
    (output_dir, figures_dir) : tuple[Path, Path]
        The root output directory and its `figures/` subdirectory.
    """
    output_dir = _REPO_ROOT / root
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, figures_dir


def apply_style() -> None:
    """Apply a consistent matplotlib style for all validation figures."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 140,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.fontsize": 9,
        "lines.linewidth": 1.6,
    })


def sample_fem_at_points(fe_space, u: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Sample a P1 FEM coefficient vector at arbitrary (x, y) points.

    For each query point, locates the containing element using the reference
    coordinates (xi, eta) test (xi >= -eps, eta >= -eps, xi + eta <= 1 + eps)
    and evaluates the P1 basis there. Falls back to the nearest vertex if no
    element strictly contains the point (e.g. boundary numerical tolerance).

    Parameters
    ----------
    fe_space : P1Space
    u : ndarray, shape (num_dofs,)
        Coefficient vector for a single FE component.
    points : ndarray, shape (N, 2)
        Query points (x, y).

    Returns
    -------
    values : ndarray, shape (N,)
        Interpolated values at each query point.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[None, :]

    num_elements = fe_space.mesh.num_elements
    eps = 1e-9
    out = np.empty(pts.shape[0])

    for k, (x, y) in enumerate(pts):
        hit = None
        for elem in range(num_elements):
            xi, eta = fe_space.physical_to_reference(elem, float(x), float(y))
            if xi >= -eps and eta >= -eps and (xi + eta) <= 1.0 + eps:
                hit = (elem, xi, eta)
                break

        if hit is None:
            # Fallback: nearest vertex.
            verts = fe_space.mesh.vertices
            dists = np.sum((verts - np.array([x, y]))**2, axis=1)
            out[k] = u[int(np.argmin(dists))]
            continue

        elem, xi, eta = hit
        # P1 basis on the reference triangle: N0 = 1 - xi - eta, N1 = xi, N2 = eta.
        N = np.array([1.0 - xi - eta, xi, eta])
        dofs = fe_space.get_element_dofs(elem)
        out[k] = float(N @ u[dofs])

    return out


def format_markdown_table(rows: list[dict], columns: list[str]) -> str:
    """Render a list of dicts as a markdown table.

    Parameters
    ----------
    rows : list of dicts
    columns : list of str
        Keys to include, in order.
    """
    if not rows:
        return ""
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for r in rows:
        cells = []
        for c in columns:
            v = r.get(c, "")
            if isinstance(v, float):
                cells.append(f"{v:.3e}" if abs(v) < 1e-2 or abs(v) >= 1e3 else f"{v:.4f}")
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + body)


def fit_loglog_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log(y) vs log(x). Returns NaN if any entry is non-positive."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0) & np.isfinite(y)
    if mask.sum() < 2:
        return float("nan")
    lx = np.log(x[mask])
    ly = np.log(y[mask])
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)

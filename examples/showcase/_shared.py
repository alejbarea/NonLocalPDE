"""
Shared helpers for the NonLocalPDE capabilities-showcase suite.

Provides:
* `ensure_output_dirs` — create the showcase_output directory tree.
* `apply_report_style` — 300 DPI matplotlib rcParams with 11+ pt fonts.
* `unit_square_mesh` — common mesh factory.
* `KERNELS` — dict of (label -> kernel callable + heatmap callable).
* Re-exports of helpers from `examples/validation/_shared.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Pull validation helpers via importlib so the module name doesn't collide
# with this `_shared.py`.
import importlib.util as _util

_VALIDATION = _REPO_ROOT / "examples" / "validation" / "_shared.py"
_spec = _util.spec_from_file_location("validation_shared", _VALIDATION)
_validation_shared = _util.module_from_spec(_spec)
_spec.loader.exec_module(_validation_shared)

sample_fem_at_points = _validation_shared.sample_fem_at_points
fit_loglog_slope = _validation_shared.fit_loglog_slope
format_markdown_table = _validation_shared.format_markdown_table


def ensure_output_dirs(root: str = "showcase_output") -> tuple[Path, Path]:
    """Create the showcase output directories under the repo root."""
    output_dir = _REPO_ROOT / root
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, figures_dir


def apply_report_style() -> None:
    """Apply a consistent report-quality matplotlib style (300 DPI, 11pt+)."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "axes.titleweight": "bold",
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "lines.linewidth": 1.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "image.cmap": "viridis",
    })


def unit_square_mesh(max_area: float):
    """Convenience factory: a TriangleMesh on [0, 1]^2."""
    from nonlocalpde import generate_mesh, TriangleMesh
    return TriangleMesh(generate_mesh([[0, 0], [1, 0], [1, 1], [0, 1]], max_area=max_area))


# ----------------------------------------------------------------------
# Kernel registry — each entry returns the kernel callable and a label.
# ----------------------------------------------------------------------

def _gaussian(sigma: float = 0.15):
    def K(dx, dy):
        return np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)) / (2 * np.pi * sigma * sigma)
    return K


def _smoothed_log(delta: float = 0.01):
    def K(dx, dy):
        return -0.5 * np.log(dx * dx + dy * dy + delta * delta)
    return K


def _power_law():
    def K(dx, dy):
        return 1.0 / (1.0 + np.sqrt(dx * dx + dy * dy))
    return K


def _wendland(r0: float = 0.4):
    def K(dx, dy):
        r = np.sqrt(dx * dx + dy * dy) / r0
        v = np.maximum(0.0, 1.0 - r)
        return (v ** 4) * (4 * r + 1)
    return K


KERNELS: dict[str, dict] = {
    "gaussian": {
        "factory": _gaussian,
        "label": "Gaussian  $K(r) = e^{-r^2/(2\\sigma^2)} / (2\\pi\\sigma^2)$",
        "default_params": {"sigma": 0.15},
    },
    "log_smoothed": {
        "factory": _smoothed_log,
        "label": "Smoothed log  $K(r) = -\\frac{1}{2}\\log(r^2 + \\delta^2)$",
        "default_params": {"delta": 0.01},
    },
    "power_law": {
        "factory": _power_law,
        "label": "Power-law  $K(r) = 1/(1 + r)$",
        "default_params": {},
    },
    "wendland": {
        "factory": _wendland,
        "label": "Wendland (compact)  $K(r) = \\max(0, 1-r)^4 (4r+1)$",
        "default_params": {"r0": 0.4},
    },
}


def kernel_callable(name: str):
    entry = KERNELS[name]
    return entry["factory"](**entry["default_params"])


__all__ = [
    "ensure_output_dirs",
    "apply_report_style",
    "unit_square_mesh",
    "KERNELS",
    "kernel_callable",
    "sample_fem_at_points",
    "fit_loglog_slope",
    "format_markdown_table",
]

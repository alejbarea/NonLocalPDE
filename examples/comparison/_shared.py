"""
Shared helpers for the external-library comparison suite.

Provides:

* `ensure_output_dirs` — create the ``comparison_output/{,figures}`` directories.
* `apply_style` — consistent matplotlib styling (re-exported from validation).
* `triangle_mesh_to_skfem` — translate a `TriangleMesh` (from this package)
  into a `skfem.MeshTri` over the same vertex/element data with vertex
  ordering preserved.
* `format_markdown_table`, `fit_loglog_slope`, `sample_fem_at_points` —
  re-exports of the helpers from `examples/validation/_shared.py`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np


def _add_mingw_dll_directory() -> None:
    """pyfmmlib's .pyd depends on libgfortran / libgcc DLLs from MSYS2's
    mingw64 toolchain. On Python 3.8+ these must be registered via
    `os.add_dll_directory` for the loader to find them (PATH alone is not
    enough on Windows)."""
    if sys.platform != "win32":
        return
    candidate = Path(r"C:\msys64\mingw64\bin")
    if candidate.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(str(candidate))
        except OSError:
            pass


_add_mingw_dll_directory()

# Make the package importable when scripts are run directly from this dir.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# Re-use helpers from the validation suite via importlib so the names don't
# clash with this module's own `_shared` name.
import importlib.util as _util

_VALIDATION = _REPO_ROOT / "examples" / "validation" / "_shared.py"
_spec = _util.spec_from_file_location("validation_shared", _VALIDATION)
_validation_shared = _util.module_from_spec(_spec)
_spec.loader.exec_module(_validation_shared)

apply_style = _validation_shared.apply_style
format_markdown_table = _validation_shared.format_markdown_table
fit_loglog_slope = _validation_shared.fit_loglog_slope
sample_fem_at_points = _validation_shared.sample_fem_at_points


def ensure_output_dirs(root: str = "comparison_output") -> tuple[Path, Path]:
    """Create the comparison output directories under the repo root."""
    output_dir = _REPO_ROOT / root
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    return output_dir, figures_dir


def triangle_mesh_to_skfem(tri_mesh):
    """Translate a NonLocalPDE `TriangleMesh` into a `skfem.MeshTri`.

    Returns
    -------
    skfem.MeshTri
        Mesh with vertices in our ordering and the same triangle connectivity.
        Because we pass the arrays directly, the DOF index of vertex ``i`` in
        the skfem basis is also ``i`` (no permutation needed).
    """
    from skfem import MeshTri

    # skfem expects p of shape (2, N) and t of shape (3, E).
    p = np.asarray(tri_mesh.vertices, dtype=np.float64).T
    t = np.asarray(tri_mesh.elements, dtype=np.int64).T
    return MeshTri(p, t)


__all__ = [
    "ensure_output_dirs",
    "apply_style",
    "triangle_mesh_to_skfem",
    "format_markdown_table",
    "fit_loglog_slope",
    "sample_fem_at_points",
]

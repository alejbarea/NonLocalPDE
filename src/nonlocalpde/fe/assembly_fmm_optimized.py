"""
Lightweight FMM-accelerated convolution assembly.

Uses the same near/far split as `assembly_fmm`, but evaluates the far-field
basis integrals on the fly (no precomputation cache). Has the lowest memory
footprint of the three FMM variants.
"""

from typing import Callable
from scipy.sparse import coo_matrix
from .fe_space import P1Space
from . import _assembly_core as _core
from .assembly import assemble_mass_matrix, assemble_nonlocal_mass_matrix


def assemble_convolution_matrix_fmm_optimized(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Convolution stiffness with FMM far-field kernel-at-centroid (no cache)."""
    cutoff = _core.fmm_cutoff_distance(fe_space.mesh, cutoff_multiplier)
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=False,
        near_far_cutoff=cutoff,
        far_field_strategy="centroid",
    )


def assemble_convolution_matrix_fmm_optimized_symmetric(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Symmetric FMM-optimized convolution assembly. Requires K(x-y) = K(y-x)."""
    cutoff = _core.fmm_cutoff_distance(fe_space.mesh, cutoff_multiplier)
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=True,
        near_far_cutoff=cutoff,
        far_field_strategy="centroid",
    )


def assemble_mass_matrix_fmm_optimized(
    fe_space: P1Space,
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Local mass matrix — FMM provides no advantage here; delegates to base."""
    return assemble_mass_matrix(fe_space, quadrature_order=quadrature_order)


def assemble_nonlocal_mass_matrix_fmm_optimized(
    fe_space: P1Space,
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Nonlocal mass matrix — no kernel to approximate; delegates to base."""
    return assemble_nonlocal_mass_matrix(fe_space, quadrature_order=quadrature_order)

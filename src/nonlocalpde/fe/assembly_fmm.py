"""
FMM-accelerated convolution assembly.

This variant uses a near/far-field split based on element-centroid distances.
Far-field pairs replace the kernel with its value at the centroid offset,
factoring it out of the basis quadrature; near-field pairs use exact double
quadrature.

Mass-matrix variants (`assemble_mass_matrix_fmm`,
`assemble_nonlocal_mass_matrix_fmm`) do not benefit from far-field
approximation, so they fall through to the base assembly for API parity.
"""

from typing import Callable
from scipy.sparse import coo_matrix
from .fe_space import P1Space
from . import _assembly_core as _core
from .assembly import assemble_mass_matrix, assemble_nonlocal_mass_matrix


def assemble_convolution_matrix_fmm(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    accuracy_tolerance: float = 1e-6,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Convolution stiffness with FMM near/far-field splitting (centroid kernel)."""
    cutoff = _core.fmm_cutoff_distance(fe_space.mesh, cutoff_multiplier)
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=False,
        near_far_cutoff=cutoff,
        far_field_strategy="centroid",
    )


def assemble_convolution_matrix_fmm_symmetric(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    accuracy_tolerance: float = 1e-6,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Symmetric FMM convolution assembly. Requires K(x-y) = K(y-x)."""
    cutoff = _core.fmm_cutoff_distance(fe_space.mesh, cutoff_multiplier)
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=True,
        near_far_cutoff=cutoff,
        far_field_strategy="centroid",
    )


def assemble_mass_matrix_fmm(
    fe_space: P1Space,
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Local mass matrix — FMM provides no advantage here; delegates to base."""
    return assemble_mass_matrix(fe_space, quadrature_order=quadrature_order)


def assemble_nonlocal_mass_matrix_fmm(
    fe_space: P1Space,
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Nonlocal mass matrix — no kernel to approximate; delegates to base."""
    return assemble_nonlocal_mass_matrix(fe_space, quadrature_order=quadrature_order)

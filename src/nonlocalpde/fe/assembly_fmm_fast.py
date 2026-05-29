"""
FMM-accelerated convolution assembly using precomputed basis-product integrals.

In the far-field, the convolution-matrix block factors as

    A_ij^far approx= K(c_x - c_y) * integral_double of phi_i(x) phi_j(y) dx dy

The double integral depends only on the mesh (not the kernel) so it can be
precomputed once per element pair. This trades O(N^2) memory for avoiding the
inner quadrature loop in far-field pairs.

For meshes large enough that the precomputation matrix doesn't fit in memory,
use `assembly_fmm` instead — same numerical result, lower memory.
"""

from typing import Callable
from scipy.sparse import coo_matrix
from .fe_space import P1Space
from . import _assembly_core as _core
from .assembly import assemble_mass_matrix, assemble_nonlocal_mass_matrix


def assemble_convolution_matrix_fmm_fast(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Convolution stiffness with FMM and precomputed basis-product integrals."""
    cutoff = _core.fmm_cutoff_distance(fe_space.mesh, cutoff_multiplier)
    integrals = _core.precompute_basis_integrals(fe_space, quadrature_order)
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=False,
        near_far_cutoff=cutoff,
        far_field_strategy="precomputed",
        precomputed_integrals=integrals,
    )


def assemble_convolution_matrix_fmm_fast_symmetric(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Symmetric FMM-fast convolution assembly. Requires K(x-y) = K(y-x)."""
    cutoff = _core.fmm_cutoff_distance(fe_space.mesh, cutoff_multiplier)
    integrals = _core.precompute_basis_integrals(fe_space, quadrature_order)
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=True,
        near_far_cutoff=cutoff,
        far_field_strategy="precomputed",
        precomputed_integrals=integrals,
    )


def assemble_mass_matrix_fmm_fast(
    fe_space: P1Space,
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Local mass matrix — FMM provides no advantage here; delegates to base."""
    return assemble_mass_matrix(fe_space, quadrature_order=quadrature_order)


def assemble_nonlocal_mass_matrix_fmm_fast(
    fe_space: P1Space,
    quadrature_order: int = 3,
    cutoff_multiplier: float = 2.5,
    verbose: bool = False,
) -> coo_matrix:
    """Nonlocal mass matrix — no kernel to approximate; delegates to base."""
    return assemble_nonlocal_mass_matrix(fe_space, quadrature_order=quadrature_order)

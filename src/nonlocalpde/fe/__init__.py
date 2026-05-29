"""
Finite element module for nonlocal PDE solvers.

Public API:

* Mesh / FE space: `generate_mesh`, `TriangleMesh`, `ReferenceTriangle`, `P1Space`
* Base assembly: convolution, mass (standard / symmetric / weighted), nonlocal mass,
  block transition matrix.
* FMM-accelerated variants in three flavors (centroid, precomputed-integral cache,
  lightweight) re-exported from `assembly_fmm`, `assembly_fmm_fast`,
  `assembly_fmm_optimized`.
"""

from .mesh import TriangleMesh, generate_mesh
from .reference_element import ReferenceTriangle
from .fe_space import P1Space
from .assembly import (
    assemble_convolution_matrix,
    assemble_convolution_matrix_symmetric,
    assemble_mass_matrix,
    assemble_mass_matrix_symmetric,
    assemble_mass_matrix_weighted,
    assemble_nonlocal_mass_matrix,
    assemble_transition_matrix,
)
from .assembly_fmm import (
    assemble_convolution_matrix_fmm,
    assemble_convolution_matrix_fmm_symmetric,
    assemble_mass_matrix_fmm,
    assemble_nonlocal_mass_matrix_fmm,
)
from .assembly_fmm_fast import (
    assemble_convolution_matrix_fmm_fast,
    assemble_convolution_matrix_fmm_fast_symmetric,
    assemble_mass_matrix_fmm_fast,
    assemble_nonlocal_mass_matrix_fmm_fast,
)
from .assembly_fmm_optimized import (
    assemble_convolution_matrix_fmm_optimized,
    assemble_convolution_matrix_fmm_optimized_symmetric,
    assemble_mass_matrix_fmm_optimized,
    assemble_nonlocal_mass_matrix_fmm_optimized,
)

__all__ = [
    'generate_mesh',
    'TriangleMesh',
    'ReferenceTriangle',
    'P1Space',
    'assemble_convolution_matrix',
    'assemble_convolution_matrix_symmetric',
    'assemble_mass_matrix',
    'assemble_mass_matrix_symmetric',
    'assemble_mass_matrix_weighted',
    'assemble_nonlocal_mass_matrix',
    'assemble_transition_matrix',
    'assemble_convolution_matrix_fmm',
    'assemble_convolution_matrix_fmm_symmetric',
    'assemble_mass_matrix_fmm',
    'assemble_nonlocal_mass_matrix_fmm',
    'assemble_convolution_matrix_fmm_fast',
    'assemble_convolution_matrix_fmm_fast_symmetric',
    'assemble_mass_matrix_fmm_fast',
    'assemble_nonlocal_mass_matrix_fmm_fast',
    'assemble_convolution_matrix_fmm_optimized',
    'assemble_convolution_matrix_fmm_optimized_symmetric',
    'assemble_mass_matrix_fmm_optimized',
    'assemble_nonlocal_mass_matrix_fmm_optimized',
]

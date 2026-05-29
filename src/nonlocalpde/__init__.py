"""
NonLocalPDE: Nonlocal PDE solver using P1 finite elements and kernel methods.

Top-level exports cover the core types and base assembly functions for the
common case. FMM-accelerated variants are available via `nonlocalpde.fe`:

    from nonlocalpde.fe import assemble_convolution_matrix_fmm_fast
"""

from .fe import (
    generate_mesh,
    TriangleMesh,
    ReferenceTriangle,
    P1Space,
    assemble_convolution_matrix,
    assemble_convolution_matrix_symmetric,
    assemble_mass_matrix,
    assemble_mass_matrix_symmetric,
    assemble_mass_matrix_weighted,
    assemble_nonlocal_mass_matrix,
    assemble_transition_matrix,
)
from .transition_rates import TransitionRates
from .time_stepping import TimeStepper, StrangSplittingScheme, AdaptiveTimeStepper

__all__ = [
    'generate_mesh',
    'TriangleMesh',
    'ReferenceTriangle',
    'P1Space',
    'TransitionRates',
    'assemble_convolution_matrix',
    'assemble_convolution_matrix_symmetric',
    'assemble_mass_matrix',
    'assemble_mass_matrix_symmetric',
    'assemble_mass_matrix_weighted',
    'assemble_nonlocal_mass_matrix',
    'assemble_transition_matrix',
    'TimeStepper',
    'StrangSplittingScheme',
    'AdaptiveTimeStepper',
]

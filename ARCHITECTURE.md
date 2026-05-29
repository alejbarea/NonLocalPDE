# NonLocalPDE — Architecture

A P1 finite-element solver for nonlocal PDEs with convolution operators, implicit time integration, and FMM-accelerated assembly.

## Package layout

```
NonLocalPDE/
├── src/nonlocalpde/
│   ├── __init__.py                 # Top-level public API
│   ├── time_stepping.py            # TimeStepper, StrangSplittingScheme, AdaptiveTimeStepper
│   ├── transition_rates.py         # TransitionRates (multi-component coupling)
│   └── fe/
│       ├── __init__.py             # FE public API (also re-exported at top level)
│       ├── mesh.py                 # generate_mesh, TriangleMesh
│       ├── reference_element.py    # ReferenceTriangle (basis, gradients, quadrature)
│       ├── fe_space.py             # P1Space (DOFs, coordinate maps, Jacobians)
│       ├── _assembly_core.py       # Shared scaffolding for every assembly variant
│       ├── assembly.py             # Base assembly (convolution, mass, transition)
│       ├── assembly_fmm.py         # FMM with centroid kernel approximation
│       ├── assembly_fmm_fast.py    # FMM with precomputed basis-product integrals
│       └── assembly_fmm_optimized.py  # Same far-field math as assembly_fmm, no cache
├── tests/                          # 105 passing tests (+9 numerical-convergence tests)
└── examples/                       # Demo scripts grouped by feature level
```

## Mathematical framework

### Nonlocal convolution stiffness

```
A_ij = integral_double of phi_i(x) K(x-y) phi_j(y) dx dy
```

where `phi_i, phi_j` are P1 basis functions on a triangular mesh and `K` is a translation-invariant kernel.

### Mass-style operators

```
M_ij                = integral of           phi_i(x) phi_j(x) dx              (local mass)
M_ij_weighted       = integral of    w(x) * phi_i(x) phi_j(x) dx              (weighted mass)
M_ij_nonlocal       = integral_double of    phi_i(x) phi_j(y) dx dy           (nonlocal mass)
```

### Transition matrix

For `m`-component systems with rates `lambda[i,j]`, the assembled global matrix is the Kronecker product `lambda kron M`, where `M` is the local mass matrix.

## Assembly internals

Every assembly function in `assembly.py` / `assembly_fmm.py` / `assembly_fmm_fast.py` / `assembly_fmm_optimized.py` is a thin wrapper around two helpers in [_assembly_core.py](src/nonlocalpde/fe/_assembly_core.py):

* `assemble_single_loop(fe_space, weight_fn=None, symmetric=False)` — element-local quadrature, used for the mass-style operators.
* `assemble_pairwise(fe_space, kernel, near_far_cutoff=..., far_field_strategy=..., precomputed_integrals=...)` — element-pair double quadrature with optional FMM splitting.

The pairwise helper supports three far-field strategies:

| Strategy       | What it does                                                                 | Used by              |
|----------------|------------------------------------------------------------------------------|----------------------|
| `"exact"`      | Full inner double quadrature for every pair (no approximation).              | base `assembly.py`   |
| `"centroid"`   | In the far-field, factor `K(c_x - c_y)` out of the basis integrals.           | `assembly_fmm`, `assembly_fmm_optimized` |
| `"precomputed"`| Same math as `"centroid"`, but use a cached `(num_elem, num_elem, 3, 3)` table of basis-product integrals. Trades O(N^2) memory for skipping the basis integral computation per pair. | `assembly_fmm_fast` |

For the local / weighted / nonlocal mass and transition variants, the FMM wrappers delegate to the base assembly — there is no kernel to approximate.

## FMM variant selection

| Variant                          | Memory   | Use when                                            |
|----------------------------------|----------|-----------------------------------------------------|
| `assemble_convolution_matrix`    | low      | Small-to-medium meshes; reference correctness.      |
| `assemble_convolution_matrix_fmm`            | low      | Want the centroid FMM approximation, modest memory. |
| `assemble_convolution_matrix_fmm_fast`       | O(N^2)   | Mesh fits the precomputation table; repeated calls. |
| `assemble_convolution_matrix_fmm_optimized`  | low      | Same math as `_fmm`, alternative entry point.       |

Each variant has a `_symmetric` companion (e.g. `assemble_convolution_matrix_fmm_symmetric`) that exploits `K(x-y) = K(y-x)` to roughly halve the triplet writes.

The near/far split uses `cutoff_multiplier * mean_element_size` for the distance threshold (default 2.5).

## Time stepping

`TimeStepper` ([time_stepping.py](src/nonlocalpde/time_stepping.py)) implements implicit Backward Euler:

```
(M + dt * A) u^{n+1} = M u^n
```

For multi-component systems with transition rates between components, `StrangSplittingScheme` applies symmetric operator splitting (formal order O(dt^3)) so the convolution and transition operators can be advanced independently each step.

`AdaptiveTimeStepper` builds on Backward Euler with Richardson extrapolation for step-size control.

`TransitionRates` ([transition_rates.py](src/nonlocalpde/transition_rates.py)) manages constant, time-dependent, and spatially-varying rate fields.

## Public API

Top-level (`from nonlocalpde import …`):

```
generate_mesh, TriangleMesh, ReferenceTriangle, P1Space, TransitionRates,
TimeStepper, StrangSplittingScheme, AdaptiveTimeStepper,
assemble_convolution_matrix, assemble_convolution_matrix_symmetric,
assemble_mass_matrix, assemble_mass_matrix_symmetric,
assemble_mass_matrix_weighted, assemble_nonlocal_mass_matrix,
assemble_transition_matrix,
```

FMM-accelerated variants live under `nonlocalpde.fe` (also accessible via the same name from `nonlocalpde.fe.assembly_fmm[_fast|_optimized]`):

```
assemble_convolution_matrix_fmm[_symmetric]
assemble_mass_matrix_fmm
assemble_nonlocal_mass_matrix_fmm
assemble_convolution_matrix_fmm_fast[_symmetric]
assemble_mass_matrix_fmm_fast
assemble_nonlocal_mass_matrix_fmm_fast
assemble_convolution_matrix_fmm_optimized[_symmetric]
assemble_mass_matrix_fmm_optimized
assemble_nonlocal_mass_matrix_fmm_optimized
```

## Testing

```powershell
pytest tests/ -q
```

The test suite covers FE-space mechanics, every assembly variant, time stepping (single and multi-component), Strang splitting backward compatibility (`lambda_ij = 0` reproduces Backward Euler), and physical bounds. A subset of analytical-convergence tests in `test_analytical_solutions.py` exercises FEM-vs-ODE accuracy at finer resolution than CI defaults; those tests are known to be sensitive to mesh resolution and currently fail at the default mesh sizes.

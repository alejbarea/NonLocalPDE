# NonLocalPDE — Library-Comparison Validation Report

_Generated: 2026-05-26T16:22:52_

## Headline numbers

- **Pure transition decay vs scipy DOP853**: max relative error 4.844e-13 (FEM mean reproduces analytical exponential decay to machine precision).
- **Symmetric equilibrium**: max error 6.682e-13, final error 3.564e-14.
- **Asymmetric equilibrium**: max error 2.071e-13, final error 9.742e-15.
- **Backward Euler vs exact propagator** (mesh held fixed): fitted slope 1.02 (expected 1; method is first-order).
- **Strang splitting**: with commuting operators the error stays at ~5e-15 across all dt (essentially exact); with non-commuting operators the fitted global slope is 2.00 (expected 2; Strang is O(dt^3) per step, O(dt^2) over the integration window).
- **FMM accuracy at default cutoff 2.5 (fine mesh, 125 elements)**: relative matrix error 5.481e-03 for all three FMM variants.

## Scenario 1 — Transition dynamics vs scipy ODE

Zero-kernel runs where the system reduces to a 2x2 linear ODE per DOF. FEM mean values are compared against `scipy.integrate.solve_ivp` (DOP853, rtol=1e-12, atol=1e-14).

![pure_decay](figures/transition_pure_decay.png)
![equilibrium_symmetric](figures/transition_equilibrium_symmetric.png)
![equilibrium_asymmetric](figures/transition_equilibrium_asymmetric.png)

| subcase | max rel. error | final error | figure |
| --- | --- | --- | --- |
| pure_decay | 4.844e-13 | 1.155e-14 | `figures/transition_pure_decay.png` |
| equilibrium_symmetric | 6.682e-13 | 3.564e-14 | `figures/transition_equilibrium_symmetric.png` |
| equilibrium_asymmetric | 2.071e-13 | 9.742e-15 | `figures/transition_equilibrium_asymmetric.png` |

## Scenario 2 — Pure convolution: FEM internal validation

### Time-integration accuracy

Fixed mesh (max_area=0.05). Backward Euler vs the analytical semi-discrete propagator `exp(t M^-1 A) u_0` computed with `scipy.linalg.expm`.

![](figures/convolution_time_integration.png)

| dt | rel. error |
| --- | --- |
| 0.1000 | 0.0133 |
| 0.0500 | 6.452e-03 |
| 0.0250 | 3.177e-03 |
| 0.0125 | 1.577e-03 |
| 6.250e-03 | 7.856e-04 |

Fitted log-log slope: **1.020** (expected 1.0).

### Mesh refinement

Three resolutions (coarse / medium / fine), sampled at three points via P1 barycentric interpolation. Central-point (0.50, 0.50) shows the expected monotonic convergence; off-centre points are dominated by where the sample falls within the FE element grid.

![](figures/convolution_mesh_refinement.png)

Mesh sizes (elements): {'coarse': 16, 'medium': 66, 'fine': 319}

| sample point | coarse vs fine | medium vs fine |
| --- | --- | --- |
| point_(0.25,0.25) | 0.0654 | 0.3272 |
| point_(0.50,0.50) | 0.0622 | 5.122e-03 |
| point_(0.75,0.75) | 0.1136 | 0.0918 |

## Scenario 3 — Strang splitting convergence

Two regimes side-by-side: kernel = 0 (operators commute -> Strang is exact) and two distinct Gaussian kernels (operators do not commute -> Strang shows the expected O(dt^2) global error).

![strang](figures/strang_convergence.png)

### Panel A — commuting operators

Strang fitted slope: **-1.12** (error at machine precision, slope is noise).

Backward Euler fitted slope: **0.99** (expected 1.0, first-order method).

| dt | Strang | BE |
| --- | --- | --- |
| 0.1000 | 2.211e-16 | 1.592e-03 |
| 0.0500 | 6.447e-16 | 8.055e-04 |
| 0.0250 | 8.457e-16 | 4.052e-04 |
| 0.0125 | 3.220e-15 | 2.032e-04 |
| 6.250e-03 | 4.855e-15 | 1.018e-04 |

### Panel B — non-commuting operators

Strang fitted slope: **2.00** (Strang is O(dt^3) per step, O(dt^2) over the window).

| dt | Strang |
| --- | --- |
| 0.1000 | 5.586e-05 |
| 0.0500 | 1.397e-05 |
| 0.0250 | 3.493e-06 |
| 0.0125 | 8.734e-07 |
| 6.250e-03 | 2.183e-07 |

## Scenario 4 — FMM accuracy vs reference assembly

Reference: `assemble_convolution_matrix` (exact double quadrature). Kernel: K(dx, dy) = 1 / (1 + sqrt(dx^2 + dy^2)). All three FMM variants produce identical numerical results in this configuration (their implementations only differ in caching strategy; the underlying centroid approximation is the same).

### Error vs cutoff_multiplier

![](figures/fmm_error_vs_cutoff.png)


**coarse** (29 elements)

| variant | c=1.5 | c=2.0 | c=2.5 | c=3.0 | c=3.5 |
| --- | --- | --- | --- | --- | --- |
| fmm | 0.0108 | 6.140e-03 | 1.495e-03 | 2.117e-04 | 0.000e+00 |
| fmm_fast | 0.0108 | 6.140e-03 | 1.495e-03 | 2.117e-04 | 0.000e+00 |
| fmm_optimized | 0.0108 | 6.140e-03 | 1.495e-03 | 2.117e-04 | 0.000e+00 |

**medium** (66 elements)

| variant | c=1.5 | c=2.0 | c=2.5 | c=3.0 | c=3.5 |
| --- | --- | --- | --- | --- | --- |
| fmm | 9.033e-03 | 6.841e-03 | 4.785e-03 | 2.910e-03 | 1.382e-03 |
| fmm_fast | 9.033e-03 | 6.841e-03 | 4.785e-03 | 2.910e-03 | 1.382e-03 |
| fmm_optimized | 9.033e-03 | 6.841e-03 | 4.785e-03 | 2.910e-03 | 1.382e-03 |

**fine** (125 elements)

| variant | c=1.5 | c=2.0 | c=2.5 | c=3.0 | c=3.5 |
| --- | --- | --- | --- | --- | --- |
| fmm | 7.834e-03 | 6.596e-03 | 5.481e-03 | 4.444e-03 | 3.567e-03 |
| fmm_fast | 7.834e-03 | 6.596e-03 | 5.481e-03 | 4.444e-03 | 3.567e-03 |
| fmm_optimized | 7.834e-03 | 6.596e-03 | 5.481e-03 | 4.444e-03 | 3.567e-03 |

### Error vs mesh size (cutoff = 2.5)

![](figures/fmm_error_vs_mesh_size.png)

| variant | 16 el. | 29 el. | 66 el. | 125 el. |
| --- | --- | --- | --- | --- |
| fmm | 0.000e+00 | 1.495e-03 | 4.785e-03 | 5.481e-03 |
| fmm_fast | 0.000e+00 | 1.495e-03 | 4.785e-03 | 5.481e-03 |
| fmm_optimized | 0.000e+00 | 1.495e-03 | 4.785e-03 | 5.481e-03 |

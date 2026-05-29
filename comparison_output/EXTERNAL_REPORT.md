# NonLocalPDE — External-Library Comparison Report

_Generated: 2026-05-29T10:32:45_

## Headline numbers

- **Mass-matrix agreement (NonLocalPDE vs scikit-fem)**: Frobenius relative error **1.57e-16** on a 78-element mesh.
- **Heat-equation interoperability (NonLocalPDE M + scikit-fem S)**: max solution difference vs pure scikit-fem = **3.58e-16**.
- **Backward Euler temporal convergence**: fitted slope **0.92** (expected 1.0).
- **FMM cross-check (NonLocalPDE vs pyfmmlib)**: pyfmmlib FMM vs direct = 1.08e-15; NonLocalPDE mass-lumped potential vs pyfmmlib (centred) = **9.29e-02** on N = 289 sources.
- **Multi-component showcase (FEM Strang vs scipy DOP853)**: max relative L2 error **6.10e-07** over the 0.3-second integration window.

## Scenario 1 — P1 mass matrix vs scikit-fem

Both libraries assemble M_ij = integral phi_i phi_j dx on the same mesh using P1 elements. The closed-form local matrix formula is exact, so the two matrices should agree to machine precision.

![](figures/mass_matrix_agreement.png)

| Frobenius rel. error | max |M_NL - M_skfem| | elements | DOFs |
| --- | --- | --- | --- |
| 1.568e-16 | 3.469e-18 | 78 | 48 |

**What this proves**: NonLocalPDE's P1 assembly recovers the mass matrix that scikit-fem produces from the standard `u * v * dx` form. No bias, no scaling error.

## Scenario 2 — Heat equation: interoperability + temporal convergence

We solve the linear heat equation ``d_t u = nu Delta u`` on the same mesh two ways: (a) pure scikit-fem (M and S from scikit-fem); (b) interop (M from NonLocalPDE, S from scikit-fem). Because the mass matrix agrees at machine precision (Scenario 1), the two Backward-Euler trajectories must agree at machine precision as well.

![](figures/heat_pde_interop.png)

- Max relative solution difference (interop vs pure scikit-fem): **3.580e-16**

### Temporal convergence vs `scipy.linalg.expm`

Sweep dt with NonLocalPDE M + scikit-fem S; compare against the exact semi-discrete propagator `exp(t M^-1 (-nu S)) u_0`.

![](figures/heat_pde_temporal_convergence.png)

- Fitted log-log slope: **0.92** (expected 1.0, Backward Euler is O(dt))

**What this proves**: NonLocalPDE's mass matrix is a drop-in replacement for scikit-fem's in a full FEM time-stepping pipeline, preserving the expected order of accuracy.

## Scenario 3 — FMM vs pyfmmlib (2D log kernel)

pyfmmlib's particle-form 2D Laplace FMM gives pointwise potentials ``pot[i] = sum_{j != i} log(1 / |x_i - x_j|) q_j``. NonLocalPDE assembles a FE-integrated convolution matrix; we mass-lump it to compare a pointwise quantity. Centring removes the constant-offset discrepancy between pyfmmlib's pairwise-exclusion convention and the FE integral.

![](figures/fmm_vs_pyfmmlib.png)

- N = 289 sources.
- pyfmmlib FMM vs direct, rel L2: **1.084e-15**
- NonLocalPDE A_fmm (mass-lumped) vs pyfmmlib direct, centred rel L2: **9.288e-02**

**What this proves**: NonLocalPDE's FMM-accelerated convolution produces a potential profile consistent with an established 2D particle-FMM library on the same kernel and source distribution.

## Scenario 4 — Multi-component nonlocal showcase (no external library)

Solves a two-component nonlocal reaction–transition system with two distinct Gaussian kernels and a constant transition-rate matrix. No external library handles this problem directly. The FEM Strang solution is validated against `scipy.integrate.solve_ivp` (DOP853, rtol=1e-11) on the same semi-discrete system.

![](figures/showcase_snapshots.png)

![](figures/showcase_reference_check.png)

- Mesh: 78 elements, 48 DOFs, t_end = 0.3.
- Max relative L2 error (FEM Strang vs scipy DOP853): **6.102e-07**
- Final component means: f_0 = 0.1893, f_1 = 0.1912.

**What this proves**: the multi-kernel + transition-rate Strang integration in NonLocalPDE reproduces a high-precision ODE reference on the same semi-discrete system, on a problem off-the-shelf FEM libraries cannot directly solve.

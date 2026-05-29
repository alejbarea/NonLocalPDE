# NonLocalPDE — Capabilities Showcase

This report demonstrates every public capability of the **NonLocalPDE**
package by walking through ten figures, each focused on one feature or
combination of features. Each section follows the same four-part template:

1. **What you're looking at** — a panel-by-panel breakdown of the figure.
2. **Why it matters** — the underlying package capability and where it
   sits in a typical FE-PDE workflow.
3. **The code** — the minimal API call(s) needed to reproduce the result.
4. **Reading the numbers** — interpretation of the quantitative
   annotations.

All figures are at 300 DPI with 11+ pt fonts and a consistent
perceptually-uniform color palette. The report is designed to be
hand-pasteable into a thesis chapter or pull-request description.

**Conventions.** Mesh resolution is reported as `(max_area, element count,
DOF count)`. The unit-square domain `[0, 1]^2` is used throughout unless
otherwise stated. Time integration uses Backward Euler unless the section
mentions ``StrangSplittingScheme`` or ``AdaptiveTimeStepper``. The block
ordering for multi-component systems is `u = [f_0; f_1; ...; f_{m-1}]`
with each `f_k` carrying ``num_dofs`` entries.

**Audience.** This report assumes readers know what a P1 finite-element
basis is and what a Galerkin assembly looks like, but not the
implementation details of NonLocalPDE. Cross-validation against scipy
and scikit-fem appears in [examples/validation/](../examples/validation/)
and [examples/comparison/](../examples/comparison/) respectively — they
are not repeated here.


---

## Section 1 — Mesh and finite-element basis

![](figures/01_mesh_and_basis.png)

### What you're looking at

The top row shows the same unit-square domain triangulated at three
different ``max_area`` values, demonstrating the smooth mesh-refinement
behaviour of the underlying triangle library. As ``max_area`` shrinks by
a factor of 25 (from 0.05 to 0.002), the element count rises from
29 to 775 and the DOF count from
23 to 417. Triangles are quality-meshed —
no slivers — because the wrapper passes the ``q`` flag to triangle.

The bottom row displays the three P1 basis functions on the canonical
reference triangle. ``N_1 = 1 - xi - eta`` peaks at vertex `v_1 = (0, 0)`
and vanishes at the opposite edge; ``N_2 = xi`` peaks at `v_2 = (1, 0)`;
``N_3 = eta`` peaks at `v_3 = (0, 1)`. Each basis function satisfies
``N_i(v_j) = delta_{ij}`` and the three sum to 1 everywhere on the
triangle (partition of unity).

### Why it matters

The mesh and the basis are the primitive substrate for every other
capability — every assembly routine, every time stepper, every transition
operator works on top of `(TriangleMesh, P1Space)` pairs. The package
exposes a single ``generate_mesh`` factory backed by ``triangle`` and a
``ReferenceTriangle`` class with closed-form basis values and
Witherden–Vincent quadrature rules of orders 1, 3, and 7.

### The code

```python
from nonlocalpde import generate_mesh, TriangleMesh, P1Space, ReferenceTriangle

mesh = TriangleMesh(generate_mesh([[0,0],[1,0],[1,1],[0,1]], max_area=0.005))
fe = P1Space(mesh)
print(fe.num_dofs)
N1, N2, N3 = ReferenceTriangle.basis(0.3, 0.4)
```

### Reading the numbers

| resolution | max_area | elements | DOFs |
| --- | --- | --- | --- |
| Coarse | 0.0500 | 29 | 23 |
| Medium | 0.0100 | 150 | 88 |
| Fine | 2.000e-03 | 775 | 417 |


---

## Section 2 — Kernel zoo

![](figures/02_kernel_zoo.png)

### What you're looking at

The top row displays four convolution kernels ``K(dx, dy)`` evaluated on
the same `[-0.5, 0.5]^2` window: a normalised Gaussian (smooth, decaying
exponentially), a smoothed-log kernel (the 2D Laplace Green's function
regularised by a tiny ``delta``), a power-law ``1/(1+r)`` (slow decay,
long-range), and a compactly-supported Wendland kernel (zero outside its
support radius). The log kernel uses ``log10`` colour scaling because its
range spans many orders of magnitude.

The bottom row shows each kernel's action on the same Gaussian initial
condition: we assemble the convolution matrix ``A``, solve ``M (M^{-1}
A u_0)`` (one application of the convolution operator), and visualise the
result. The Gaussian and Wendland kernels produce sharp local maxima;
the power-law and log kernels produce broader, slower-decaying responses.

### Why it matters

NonLocalPDE places no assumptions on the kernel: ``assemble_convolution_matrix``
accepts any Python callable ``K(dx, dy)`` and integrates ``phi_i(x) K(x-y)
phi_j(y)`` via double-element quadrature. This lets the same FE code
solve problems from nonlocal diffusion (Gaussian / Wendland), to potential
theory (log kernel), to fractional Laplacian (power-law) — without
changing the assembly routine.

### The code

```python
import numpy as np
from nonlocalpde import P1Space, assemble_convolution_matrix

sigma = 0.15
def gaussian(dx, dy):
    return np.exp(-(dx*dx + dy*dy) / (2*sigma*sigma)) / (2*np.pi*sigma*sigma)

A = assemble_convolution_matrix(fe, gaussian, quadrature_order=3)
```

### Reading the numbers

| kernel | max value | min value |
| --- | --- | --- |
| gaussian | 3.067e-01 | 1.007e-04 |
| log_smoothed | 1.398e-01 | 2.161e-02 |
| power_law | 5.573e-02 | 3.657e-02 |
| wendland | 3.319e-02 | -5.477e-07 |


---

## Section 3 — Assembly palette

![](figures/03_assembly_palette.png)

### What you're looking at

Sparsity patterns of every public assembly entry-point in NonLocalPDE,
all built on the same 150-element mesh:

- **``M``** — the local mass matrix. Sparse, banded by vertex adjacency,
  ~93% sparse.
- **``M_w``** — weighted mass matrix with ``w(x, y) = 1 + 2x``. Same
  sparsity pattern as ``M`` (the weight only scales entries pointwise,
  not the structure).
- **``M_nl``** — nonlocal mass matrix `\int\int phi_i(x) phi_j(y) dx dy`.
  Effectively dense because the integral connects every pair of DOFs.
- **``A``** — Gaussian convolution stiffness. Far less sparse than ``M``
  because the kernel reaches across the domain; the sparsity drops to
  about 1%.
- **``T``** — block transition matrix ``Lambda kron M`` for the
  2-component constant-rate case. The block structure is visible as four
  ``M``-shaped sub-blocks; the shape is `(m N, m N)` = (176,
  176).

### Why it matters

These five routines cover the full algebraic alphabet a user assembles to
construct any time-stepping or stationary problem: ``M`` for time
derivatives, ``M_w`` for inhomogeneous density, ``M_nl`` for nonlocal
mass terms, ``A`` for the kernel convolution, and ``T`` for inter-
component coupling. All five obey the same FE-quadrature contract, share
the same ``quadrature_order`` knob, and return ``scipy.sparse.coo_matrix``.

### The code

```python
from nonlocalpde import (
    P1Space, TransitionRates,
    assemble_mass_matrix, assemble_mass_matrix_weighted,
    assemble_nonlocal_mass_matrix, assemble_convolution_matrix,
    assemble_transition_matrix,
)

M    = assemble_mass_matrix(fe, quadrature_order=3)
M_w  = assemble_mass_matrix_weighted(fe, weight_func=lambda x, y: 1 + 2*x)
M_nl = assemble_nonlocal_mass_matrix(fe, quadrature_order=3)
A    = assemble_convolution_matrix(fe, kernel, quadrature_order=3)

Lam  = TransitionRates(2, {(0, 1): 0.3, (1, 0): 0.7}).get_transition_matrix()
T    = assemble_transition_matrix(fe, Lam, constant=True)
```

### Reading the numbers

| matrix | shape | nnz | sparsity % |
| --- | --- | --- | --- |
| $M$ — mass | (88, 88) | 562 | 92.7 |
| $M_w$ — weighted ($w = 1 + 2x$) | (88, 88) | 562 | 92.7 |
| $M_{nl}$ — nonlocal mass | (88, 88) | 7744 | 0.0 |
| $A$ — convolution (Gaussian) | (88, 88) | 7658 | 1.1 |
| $T$ — block transition (2 comp., $\Lambda \otimes M$) | (176, 176) | 2248 | 92.7 |


---

## Section 4 — FMM acceleration: accuracy and timing

![](figures/04_fmm_tradeoffs.png)

### What you're looking at

**Left panel** — relative Frobenius error of each FMM variant against the
exact base assembly, as a function of ``cutoff_multiplier``. The cutoff
distance is ``cutoff_multiplier * mean_element_size``: pairs with
centroid distance below this threshold are integrated exactly, pairs
beyond use the FMM far-field approximation. Increasing ``cutoff_multiplier``
brings more pairs into the near-field, so the error decreases. All three
variants ``fmm``, ``fmm_fast``, ``fmm_optimized`` produce identical
numerical results — the post-refactor implementations only differ in
caching strategy, not in math.

**Right panel** — assembly wall-clock time vs mesh size for the base
path and the three FMM variants, all using ``cutoff_multiplier = 2.5``.
The bars are on a log y-axis to show speedup ratios visually. On the
finest mesh (319 elements) FMM achieves roughly a 2.2x
speedup over the exact ``assemble_convolution_matrix``.

### Why it matters

The base ``assemble_convolution_matrix`` is O(N_elem^2 q^2) where q is
the per-element quadrature order; FMM converts the far-field portion into
O(N_elem) via centroid approximation. The tradeoff parameter is
``cutoff_multiplier`` — smaller values are faster but less accurate, larger
values approach the exact assembly. For applications that don't need
machine precision (e.g. time-stepping where Backward Euler already
contributes O(dt) error), the FMM variants typically pay for themselves
on meshes of ~500 elements and up.

### The code

```python
from nonlocalpde.fe import (
    assemble_convolution_matrix_fmm,
    assemble_convolution_matrix_fmm_fast,
    assemble_convolution_matrix_fmm_optimized,
)

A_fmm = assemble_convolution_matrix_fmm(
    fe, kernel, quadrature_order=3, cutoff_multiplier=2.5,
)
```

### Reading the numbers

| variant | 78 el. | 150 el. | 319 el. |
| --- | --- | --- | --- |
| base | 0.39 s | 1.43 s | 6.75 s |
| fmm | 0.28 s (1.4x) | 0.88 s (1.6x) | 3.18 s (2.1x) |
| fmm_fast | 0.34 s (1.1x) | 0.90 s (1.6x) | 3.00 s (2.2x) |
| fmm_optimized | 0.30 s (1.3x) | 0.94 s (1.5x) | 3.26 s (2.1x) |


---

## Section 5 — Single-component nonlocal evolution

![](figures/05_single_component_evolution.png)

### What you're looking at

Four tripcolor snapshots and a normalised-history panel of the simplest
nonlocal time-dependent problem: ``M u_t = A u`` with a Gaussian
convolution kernel on the unit square, started from a concentrated blob
at ``(0.3, 0.3)``. Backward Euler with ``dt = 0.005`` and
``t_end = 0.3``.

Snapshots show the blob spreading and intensifying — the Gaussian kernel
is a positive-definite smoothing operator, so the convolution
``(M^{-1} A) u`` redistributes mass outward but also AMPLIFIES it (no
``(u(y) - u(x))`` self-subtraction term, no dissipation). The rightmost
panel quantifies this: the spatial-sum of ``u`` grows by a factor of
1.33 over the integration, while the
peak value barely changes (1.07x).

### Why it matters

This is the "Hello, World" of NonLocalPDE: a single ``TimeStepper`` call
with one kernel and one initial condition. The block structure, the LU
factorisation, and the time-loop are all hidden behind ``stepper.solve()``,
which records every step into ``stepper.solution_history`` as a list of
``(t, u)`` pairs ready for visualisation. The non-dissipative growth is a
property of the underlying PDE, not an integration error — useful to keep
in mind when interpreting nonlocal-PDE simulations.

### The code

```python
from nonlocalpde import TimeStepper

def K(dx, dy):
    sigma = 0.15
    return np.exp(-(dx*dx + dy*dy) / (2*sigma*sigma)) / (2*np.pi*sigma*sigma)

def ic(x, y):
    return np.exp(-((x-0.3)**2 + (y-0.3)**2) / 0.01)

stepper = TimeStepper(
    fe_space=fe, kernel_func=K, dt=0.005, t_end=0.3,
    initial_condition_func=ic, verbose=False,
)
stepper.solve()
u_final = stepper.get_current_solution()
```

### Reading the numbers

- Mesh: 525 elements, 289 DOFs.
- Total mass at ``t_end`` / initial mass: **1.330**
- Max value at ``t_end`` / initial peak: **1.067**
- Snapshot times: [0.0, 0.049999999999999996, 0.15000000000000005, 0.30000000000000016]


---

## Section 6 — Coupled multi-component Strang splitting

![](figures/06_coupled_strang.png)

### What you're looking at

A two-component coupled nonlocal system ``d_t f_i = K_i * (sum_k f_k) +
sum_j (lambda_{ij} f_j - lambda_{ji} f_i)``. Each component has its
own convolution kernel — ``K_0`` is narrow (`sigma = 0.15`), ``K_1`` is
wide (`sigma = 0.40`) — and transitions are constant ``Lambda = {(0,1):
0.3, (1,0): 0.7}``. ICs are two Gaussian blobs centred at opposite
corners.

Top row: four snapshots of ``f_0`` between ``t = 0`` and ``t_end =
0.3``. The narrow kernel keeps the blob structure
recognisable for longer. Middle row: ``f_1`` at the same times, showing
how the wider kernel diffuses mass faster. The bottom panel overlays
the FEM Strang solution against ``scipy.integrate.solve_ivp`` (DOP853,
``rtol = 1e-11``) of the same ``2N``-dimensional semi-discrete ODE; the
two curves are visually indistinguishable and the maximum relative L^2
error across all time steps is **4.60e-07**.

### Why it matters

This is the headline capability of NonLocalPDE: a Strang composition of
an exact convolution propagator ``exp(dt * M^{-1} A_block)`` and an
exact transition propagator ``exp(dt * Lambda)`` applied blockwise. The
bug-fix pass earlier in this codebase (column-sum diagonal in
``TransitionRates``; mass-cancellation in the Strang step) made this
agreement possible — before those fixes, the spatially-uniform reduction
disagreed with scipy by several orders of magnitude.

### The code

```python
from nonlocalpde import TimeStepper, TransitionRates

trans = TransitionRates(2, {(0, 1): 0.3, (1, 0): 0.7})

stepper = TimeStepper(
    fe_space=fe,
    kernel_funcs=[K_narrow, K_wide],
    dt=0.005, t_end=0.3,
    initial_condition_funcs=[ic_blob_0, ic_blob_1],
    transition_rates=trans,
    verbose=False,
)
stepper.solve()
```

### Reading the numbers

- Mesh: 319 elements, 177 DOFs per component.
- Max rel L^2 error vs scipy DOP853: **4.60e-07**
- Final spatial means: f_0 = 0.0901, f_1 = 0.0931


---

## Section 7 — Time-dependent transition rates

![](figures/07_time_dependent_rates.png)

### What you're looking at

A two-component system on the unit square with a time-decaying coupling.
The rate ``lambda_{(0,1)}(t) = 0.8 * exp(-3.0*t)``
falls off quickly while ``lambda_{(1,0)} = 0.1`` stays
constant. Initial conditions are spatially uniform (`f_0 = 1, f_1 = 0.5`)
so the dynamics reduce to a 2x2 linear ODE and admit a high-precision
scipy reference.

The left panel plots both rates over time. The middle panel shows the FEM
Backward-Euler spatial means against the scipy ``solve_ivp`` (DOP853)
solution of the reduced 2x2 ODE — they match to within
6.98e-04 maximum absolute error. The right
panel shows the per-step absolute error on log scale.

### Why it matters

``StrangSplittingScheme`` requires constant rates (it precomputes
``exp(dt/2 * Lambda)`` once). For time-dependent ``Lambda(t)``, the
``TimeStepper`` automatically routes through the non-Strang Backward
Euler path: at each step it calls ``TransitionRates.get_transition_matrix(t=t)``
to evaluate the rates at the current time, assembles the block transition
``T = Lambda(t) kron M``, and inverts ``(M_block - dt (A_block + T))`` with
``splu``. This validates that time-dependent rates flow correctly through
the public API.

### The code

```python
from nonlocalpde import TransitionRates

def lambda_01(t):
    return 0.8 * np.exp(-3.0 * t)

trans = TransitionRates(2, {(0, 1): lambda_01, (1, 0): 0.1})

# Inside the time loop, re-assemble T every step:
for step in range(num_steps):
    Lambda_t = trans.get_transition_matrix(t=t_current)
    T = assemble_transition_matrix(fe, Lambda_t, constant=True)
    K = (M_block - dt * (A_block + T)).tocsc()
    u = splu(K).solve(M_block @ u)
    t_current += dt
```

### Reading the numbers

- Mesh: 150 elements, 88 DOFs per component.
- Backward Euler dt: 0.005, integration time: 1.5.
- Max absolute error vs scipy DOP853: **6.98e-04**
  (consistent with Backward Euler's O(dt) global accuracy).


---

## Section 8 — Spatially-varying transition rates

![](figures/08_spatial_rates.png)

### What you're looking at

The rate ``lambda_{(0,1)}(x, y) = 0.5 *
exp(-r^2 / 0.12^2)`` is non-zero only inside a disc near the
domain centre — transitions from ``f_1`` to ``f_0`` happen *locally*
where the rate field is large. ``lambda_{(1,0)} = 0`` (one-way
transition).

Left panel: the rate field ``lambda_{(0,1)}(x, y)`` on the FE mesh.
Middle panel: ``f_0`` at ``t = 0.6`` — it grows
specifically inside the disc where the transition is active. Right panel:
``f_1`` shows a relative depression inside the disc (mass leaving) and a
higher value elsewhere where the convolution kernel has spread mass
without losing it.

### Why it matters

Spatially-dependent transition rates are critical for problems where the
inter-component dynamics depend on position — e.g. catalytic reactions
localised to a region, or population dynamics where the local
environment modulates the conversion rate. ``TransitionRates`` accepts a
callable of ``(x, y)`` and exposes ``get_transition_matrix(x_coords,
y_coords)`` that returns the field shape ``(N, m, m)``. The matching
``assemble_transition_matrix(constant=False)`` branch interpolates the
rate across each element using all three P1 basis values at every
quadrature point — a recent bug fix from the earlier session (the
original code used only the first vertex).

### The code

```python
from nonlocalpde import TransitionRates, assemble_transition_matrix

def lambda_01_xy(x, y):
    r2 = (x - 0.5)**2 + (y - 0.5)**2
    return 0.5 * np.exp(-r2 / 0.12**2)

trans = TransitionRates(2, {(0, 1): lambda_01_xy, (1, 0): 0.0})

# get_transition_matrix returns the field at DOF positions
Lambda_field = trans.get_transition_matrix(
    fe.mesh.vertices[:, 0], fe.mesh.vertices[:, 1])
T = assemble_transition_matrix(fe, Lambda_field, constant=False)
```

### Reading the numbers

- Mesh: 525 elements, 289 DOFs per component.
- ``f_0`` at ``t_end``: range [0.219, 1.523].
  Peak occurs inside the disc.
- ``f_1`` at ``t_end``: range [1.219, 2.058].
  Local minimum coincides with the disc (mass siphoned off by the localised transition).


---

## Section 9 — Adaptive time-stepping

![](figures/09_adaptive_stepping.png)

### What you're looking at

``AdaptiveTimeStepper`` performs Richardson extrapolation per step: it
takes one Backward-Euler step of size ``dt`` and two steps of size
``dt/2``, compares them, and uses the discrepancy as a local error
estimate. If the estimate is below ``atol + rtol * ||u||``, the step is
accepted; otherwise ``dt`` is halved and retried.

**Left panel** — the chosen ``dt`` as a function of integration time
(green steps), with reference dashed lines for three fixed-dt values.
The adaptive scheme starts at ``dt_initial`` and grows or shrinks the
step based on the error indicator. **Right panel** — the cost-accuracy
Pareto: fixed-dt Backward Euler at ``dt in [0.05, 0.02, 0.01, 0.005, 0.002]``
plotted alongside the adaptive run (green star). For this smooth problem,
adaptive and fixed-dt lie on essentially the same curve — adaptive only
"wins" when the dynamics have bursty regions that need a small dt only
briefly.

### Why it matters

The adaptive class wraps the same ``TimeStepper`` substep machinery used
elsewhere, so swapping ``TimeStepper(...)`` for ``AdaptiveTimeStepper(
..., atol=..., rtol=...)`` is a one-line change. The
``adaptive.dt_history`` and ``adaptive.error_history`` lists expose the
internal trajectory for diagnostics. For stiff problems or sharp
transient features, the adaptive control automatically tightens dt where
needed and loosens it elsewhere — typically converting a several-hour
fine-dt run into minutes.

### The code

```python
from nonlocalpde import AdaptiveTimeStepper

adaptive = AdaptiveTimeStepper(
    fe_space=fe, kernel_func=K, dt_initial=0.005, t_end=0.3,
    initial_condition_func=ic,
    atol=5e-3, rtol=5e-3, dt_min=1e-5,
    verbose=False,
)
adaptive.solve()  # adaptive Richardson-controlled steps
print(adaptive.num_accepted_steps, adaptive.num_rejected_steps)
print(adaptive.dt_history[:5])
```

### Reading the numbers

- Mesh: 319 elements, 177 DOFs.
- Adaptive: atol=5e-03, rtol=5e-03.
- Steps: **11** accepted, **0** rejected.
- Adaptive solution error vs ``exp(t_end * M^{-1}A) u_0``: **7.31e-04** at 33 solves.

| dt | # solves | rel. error |
| --- | --- | --- |
| 0.0500 | 6 | 2.56e-03 |
| 0.0200 | 15 | 1.01e-03 |
| 0.0100 | 30 | 5.00e-04 |
| 5.000e-03 | 60 | 2.49e-04 |
| 2.000e-03 | 150 | 9.95e-05 |
| adaptive | 33 | 7.31e-04 |


---

## Section 10 — Advanced features (m=3 components + weighted mass)

![](figures/10_advanced_features.png)

### What you're looking at

The figure has two columns covering two distinct capabilities the
package supports but earlier figures haven't demonstrated.

**Left column** — a three-component nonlocal system. Component 0 uses a
narrow Gaussian (sigma = 0.12), component 1 a medium one (0.20), and
component 2 a wide one (0.35). Transitions cycle 0 -> 1 -> 2 -> 0 at
rate 0.4. Each panel is a final-time snapshot of one component on a
shared mesh. The block structure of ``TimeStepper`` scales transparently
to any ``m``: ``A_block`` is a ``3N`` x ``3N`` matrix, ``Lambda kron M``
is a ``3N`` x ``3N`` matrix, and the solver loops as usual.

**Right column** — three panels showing how
``assemble_mass_matrix_weighted`` lets the user impose an inhomogeneous
"density" field. The top panel is the weight ``w(x, y) = 1 + 5 e^{-r^2/0.02}``
peaked at the centre. The middle panel is a source ``g(x, y)`` localised
elsewhere. The bottom panel shows ``u = M_w^{-1} M g`` — a weighted
projection of ``g``: where ``w`` is large the projected value is
**smaller** than ``g`` (the integral conservation ``M_w u = M g`` forces
``u`` to drop wherever the weight is large), so the projection ends up
biased away from the high-density region.

### Why it matters

The ``m``-component scaling of ``TimeStepper`` removes the need for
hand-written block bookkeeping when the user adds species, sectors, or
energy bands. The weighted mass operator is the standard tool for FE
discretisations of problems with non-uniform physical properties (heat
capacity that varies in space, drug-uptake rate that varies by tissue
type, etc.). Both features are first-class APIs and need no scaffolding
beyond the call shown below.

### The code

```python
# Multi-component (m = 3)
from nonlocalpde import TimeStepper, TransitionRates

trans = TransitionRates(3, {(1, 0): 0.4, (2, 1): 0.4, (0, 2): 0.4})
stepper = TimeStepper(
    fe_space=fe,
    kernel_funcs=[K_a, K_b, K_c],
    dt=0.005, t_end=0.2,
    initial_condition_funcs=[ic_a, ic_b, ic_c],
    transition_rates=trans, verbose=False,
)
stepper.solve()

# Weighted mass
from nonlocalpde import assemble_mass_matrix_weighted

def w(x, y):
    return 1 + 5 * np.exp(-((x-0.5)**2 + (y-0.5)**2) / 0.02)

Mw = assemble_mass_matrix_weighted(fe, weight_func=w, quadrature_order=3)
```

### Reading the numbers

- 3-component mesh: 319 elements, 177 DOFs per component.
- Component final norms: f_0 ~ 2.171, f_1 ~ 1.886, f_2 ~ 1.712.
- Weight field range: [1.00, 6.00].
- Weighted projection range: [-0.000, 0.893].


---

## Appendix — Reproducing the figures

```powershell
# Generate the full report and all 10 figures in one go
python examples/showcase/run_all.py

# Or regenerate one figure at a time (useful while iterating)
python examples/showcase/06_coupled_strang.py
python examples/showcase/08_spatial_rates.py
```

### Constraints worth noting

* ``StrangSplittingScheme`` requires
  ``TransitionRates.is_constant() == True``. Time-dependent (Section 7)
  and spatially-varying (Section 8) rates route through the plain
  Backward-Euler path that re-assembles the transition matrix per step.
* ``pyfmmlib`` is not used by this showcase. The previous external-library
  comparison suite uses it; if you cross-reference that report, the
  showcase venv intentionally keeps ``numpy < 2`` for compatibility,
  which has no impact on any showcase figure here.
* All matrices are assembled with quadrature order 3. Raising to 7 in the
  ``assemble_*`` calls gives marginal accuracy improvement at higher
  assembly cost.

### Environment

* Python 3.12
* numpy 1.26 (held back for pyfmmlib elsewhere in the project; everything
  in this showcase works under numpy 2.x as well)
* scipy 1.13+
* matplotlib 3.x
* triangle 20230923+
* NonLocalPDE installed editable (`pip install -e .`)

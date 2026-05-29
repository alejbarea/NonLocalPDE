"""
Run the full capabilities-showcase suite and write
``showcase_output/SHOWCASE_REPORT.md`` — a self-contained, report-quality
narrative pairing each of the ten figures with a deep explanation.

Each figure script is loaded by file path because the filenames start with
digits (e.g. ``01_mesh_and_basis.py``), which is not a legal Python module
name for ordinary ``import``.
"""

from __future__ import annotations

import datetime as _dt
import importlib.util as _util
import traceback
from pathlib import Path

from _shared import apply_report_style, ensure_output_dirs, format_markdown_table


HERE = Path(__file__).resolve().parent


def _load(filename: str):
    """Import a numbered script by file path."""
    path = HERE / filename
    spec = _util.spec_from_file_location(path.stem, path)
    mod = _util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SCRIPTS = [
    ("01_mesh_and_basis.py",              "mesh"),
    ("02_kernel_zoo.py",                  "kernels"),
    ("03_assembly_palette.py",            "assembly"),
    ("04_fmm_tradeoffs.py",               "fmm"),
    ("05_single_component_evolution.py",  "single"),
    ("06_coupled_strang.py",              "strang"),
    ("07_time_dependent_rates.py",        "time_rates"),
    ("08_spatial_rates.py",               "spatial_rates"),
    ("09_adaptive_stepping.py",           "adaptive"),
    ("10_advanced_features.py",           "advanced"),
]


# ----------------------------------------------------------------------
# Per-section markdown
# ----------------------------------------------------------------------


def section_intro() -> str:
    return """\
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
"""


def section_01_mesh(metrics: dict) -> str:
    rows = [
        {"resolution": m["resolution"], "max_area": m["max_area"],
         "elements": m["num_elements"], "DOFs": m["num_dofs"]}
        for m in metrics["mesh_info"]
    ]
    return f"""\
## Section 1 — Mesh and finite-element basis

![]({metrics['figure']})

### What you're looking at

The top row shows the same unit-square domain triangulated at three
different ``max_area`` values, demonstrating the smooth mesh-refinement
behaviour of the underlying triangle library. As ``max_area`` shrinks by
a factor of 25 (from 0.05 to 0.002), the element count rises from
{rows[0]['elements']} to {rows[2]['elements']} and the DOF count from
{rows[0]['DOFs']} to {rows[2]['DOFs']}. Triangles are quality-meshed —
no slivers — because the wrapper passes the ``q`` flag to triangle.

The bottom row displays the three P1 basis functions on the canonical
reference triangle. ``N_1 = 1 - xi - eta`` peaks at vertex `v_1 = (0, 0)`
and vanishes at the opposite edge; ``N_2 = xi`` peaks at `v_2 = (1, 0)`;
``N_3 = eta`` peaks at `v_3 = (0, 1)`. Each basis function satisfies
``N_i(v_j) = delta_{{ij}}`` and the three sum to 1 everywhere on the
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

{format_markdown_table(rows, ['resolution', 'max_area', 'elements', 'DOFs'])}
"""


def section_02_kernels(metrics: dict) -> str:
    rows = [
        {"kernel": m["kernel"], "max value": f"{m['max']:.3e}",
         "min value": f"{m['min']:.3e}"}
        for m in metrics["per_kernel"]
    ]
    return f"""\
## Section 2 — Kernel zoo

![]({metrics['figure']})

### What you're looking at

The top row displays four convolution kernels ``K(dx, dy)`` evaluated on
the same `[-0.5, 0.5]^2` window: a normalised Gaussian (smooth, decaying
exponentially), a smoothed-log kernel (the 2D Laplace Green's function
regularised by a tiny ``delta``), a power-law ``1/(1+r)`` (slow decay,
long-range), and a compactly-supported Wendland kernel (zero outside its
support radius). The log kernel uses ``log10`` colour scaling because its
range spans many orders of magnitude.

The bottom row shows each kernel's action on the same Gaussian initial
condition: we assemble the convolution matrix ``A``, solve ``M (M^{{-1}}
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

{format_markdown_table(rows, ['kernel', 'max value', 'min value'])}
"""


def section_03_assembly(metrics: dict) -> str:
    rows = [
        {"matrix": m["name"], "shape": f"{m['shape']}",
         "nnz": m["nnz"], "sparsity %": f"{m['sparsity_pct']:.1f}"}
        for m in metrics["matrices"]
    ]
    return f"""\
## Section 3 — Assembly palette

![]({metrics['figure']})

### What you're looking at

Sparsity patterns of every public assembly entry-point in NonLocalPDE,
all built on the same {metrics['mesh_elements']}-element mesh:

- **``M``** — the local mass matrix. Sparse, banded by vertex adjacency,
  ~93% sparse.
- **``M_w``** — weighted mass matrix with ``w(x, y) = 1 + 2x``. Same
  sparsity pattern as ``M`` (the weight only scales entries pointwise,
  not the structure).
- **``M_nl``** — nonlocal mass matrix `\\int\\int phi_i(x) phi_j(y) dx dy`.
  Effectively dense because the integral connects every pair of DOFs.
- **``A``** — Gaussian convolution stiffness. Far less sparse than ``M``
  because the kernel reaches across the domain; the sparsity drops to
  about 1%.
- **``T``** — block transition matrix ``Lambda kron M`` for the
  2-component constant-rate case. The block structure is visible as four
  ``M``-shaped sub-blocks; the shape is `(m N, m N)` = ({metrics['mesh_dofs']*2},
  {metrics['mesh_dofs']*2}).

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

Lam  = TransitionRates(2, {{(0, 1): 0.3, (1, 0): 0.7}}).get_transition_matrix()
T    = assemble_transition_matrix(fe, Lam, constant=True)
```

### Reading the numbers

{format_markdown_table(rows, ['matrix', 'shape', 'nnz', 'sparsity %'])}
"""


def section_04_fmm(metrics: dict) -> str:
    tim = metrics["timing"]
    n_el = tim["mesh_n_elements"]
    base_t = tim["timings_seconds"]["base"]
    rows = [
        {"variant": "base",
         **{f"{n} el.": f"{t:.2f} s" for n, t in zip(n_el, base_t)}},
    ]
    for v in ["fmm", "fmm_fast", "fmm_optimized"]:
        ts = tim["timings_seconds"][v]
        rows.append({"variant": v,
                     **{f"{n} el.": f"{t:.2f} s ({base_t[i]/t:.1f}x)"
                        for i, (n, t) in enumerate(zip(n_el, ts))}})
    cols = ["variant"] + [f"{n} el." for n in n_el]

    return f"""\
## Section 4 — FMM acceleration: accuracy and timing

![]({metrics['figure']})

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
finest mesh ({n_el[-1]} elements) FMM achieves roughly a {base_t[-1]/min(tim['timings_seconds']['fmm'][-1], tim['timings_seconds']['fmm_fast'][-1], tim['timings_seconds']['fmm_optimized'][-1]):.1f}x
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

{format_markdown_table(rows, cols)}
"""


def section_05_single(metrics: dict) -> str:
    return f"""\
## Section 5 — Single-component nonlocal evolution

![]({metrics['figure']})

### What you're looking at

Four tripcolor snapshots and a normalised-history panel of the simplest
nonlocal time-dependent problem: ``M u_t = A u`` with a Gaussian
convolution kernel on the unit square, started from a concentrated blob
at ``(0.3, 0.3)``. Backward Euler with ``dt = {metrics['dt']}`` and
``t_end = {metrics['t_end']}``.

Snapshots show the blob spreading and intensifying — the Gaussian kernel
is a positive-definite smoothing operator, so the convolution
``(M^{{-1}} A) u`` redistributes mass outward but also AMPLIFIES it (no
``(u(y) - u(x))`` self-subtraction term, no dissipation). The rightmost
panel quantifies this: the spatial-sum of ``u`` grows by a factor of
{metrics['total_mass_growth']:.2f} over the integration, while the
peak value barely changes ({metrics['max_value_growth']:.2f}x).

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

- Mesh: {metrics['mesh_elements']} elements, {metrics['mesh_dofs']} DOFs.
- Total mass at ``t_end`` / initial mass: **{metrics['total_mass_growth']:.3f}**
- Max value at ``t_end`` / initial peak: **{metrics['max_value_growth']:.3f}**
- Snapshot times: {metrics['snap_times']}
"""


def section_06_strang(metrics: dict) -> str:
    return f"""\
## Section 6 — Coupled multi-component Strang splitting

![]({metrics['figure']})

### What you're looking at

A two-component coupled nonlocal system ``d_t f_i = K_i * (sum_k f_k) +
sum_j (lambda_{{ij}} f_j - lambda_{{ji}} f_i)``. Each component has its
own convolution kernel — ``K_0`` is narrow (`sigma = 0.15`), ``K_1`` is
wide (`sigma = 0.40`) — and transitions are constant ``Lambda = {{(0,1):
0.3, (1,0): 0.7}}``. ICs are two Gaussian blobs centred at opposite
corners.

Top row: four snapshots of ``f_0`` between ``t = 0`` and ``t_end =
{metrics['t_end']}``. The narrow kernel keeps the blob structure
recognisable for longer. Middle row: ``f_1`` at the same times, showing
how the wider kernel diffuses mass faster. The bottom panel overlays
the FEM Strang solution against ``scipy.integrate.solve_ivp`` (DOP853,
``rtol = 1e-11``) of the same ``2N``-dimensional semi-discrete ODE; the
two curves are visually indistinguishable and the maximum relative L^2
error across all time steps is **{metrics['max_rel_l2_error_vs_scipy']:.2e}**.

### Why it matters

This is the headline capability of NonLocalPDE: a Strang composition of
an exact convolution propagator ``exp(dt * M^{{-1}} A_block)`` and an
exact transition propagator ``exp(dt * Lambda)`` applied blockwise. The
bug-fix pass earlier in this codebase (column-sum diagonal in
``TransitionRates``; mass-cancellation in the Strang step) made this
agreement possible — before those fixes, the spatially-uniform reduction
disagreed with scipy by several orders of magnitude.

### The code

```python
from nonlocalpde import TimeStepper, TransitionRates

trans = TransitionRates(2, {{(0, 1): 0.3, (1, 0): 0.7}})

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

- Mesh: {metrics['mesh_elements']} elements, {metrics['mesh_dofs']} DOFs per component.
- Max rel L^2 error vs scipy DOP853: **{metrics['max_rel_l2_error_vs_scipy']:.2e}**
- Final spatial means: f_0 = {metrics['final_mean_f0']:.4f}, f_1 = {metrics['final_mean_f1']:.4f}
"""


def section_07_time_rates(metrics: dict) -> str:
    return f"""\
## Section 7 — Time-dependent transition rates

![]({metrics['figure']})

### What you're looking at

A two-component system on the unit square with a time-decaying coupling.
The rate ``lambda_{{(0,1)}}(t) = {metrics['lambda_0']} * exp(-{metrics['alpha']}*t)``
falls off quickly while ``lambda_{{(1,0)}} = {metrics['lambda_10']}`` stays
constant. Initial conditions are spatially uniform (`f_0 = 1, f_1 = 0.5`)
so the dynamics reduce to a 2x2 linear ODE and admit a high-precision
scipy reference.

The left panel plots both rates over time. The middle panel shows the FEM
Backward-Euler spatial means against the scipy ``solve_ivp`` (DOP853)
solution of the reduced 2x2 ODE — they match to within
{metrics['max_abs_error_vs_scipy']:.2e} maximum absolute error. The right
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
    return {metrics['lambda_0']} * np.exp(-{metrics['alpha']} * t)

trans = TransitionRates(2, {{(0, 1): lambda_01, (1, 0): {metrics['lambda_10']}}})

# Inside the time loop, re-assemble T every step:
for step in range(num_steps):
    Lambda_t = trans.get_transition_matrix(t=t_current)
    T = assemble_transition_matrix(fe, Lambda_t, constant=True)
    K = (M_block - dt * (A_block + T)).tocsc()
    u = splu(K).solve(M_block @ u)
    t_current += dt
```

### Reading the numbers

- Mesh: {metrics['mesh_elements']} elements, {metrics['mesh_dofs']} DOFs per component.
- Backward Euler dt: {metrics['dt']}, integration time: {metrics['t_end']}.
- Max absolute error vs scipy DOP853: **{metrics['max_abs_error_vs_scipy']:.2e}**
  (consistent with Backward Euler's O(dt) global accuracy).
"""


def section_08_spatial(metrics: dict) -> str:
    return f"""\
## Section 8 — Spatially-varying transition rates

![]({metrics['figure']})

### What you're looking at

The rate ``lambda_{{(0,1)}}(x, y) = {metrics['gamma']} *
exp(-r^2 / {metrics['sigma']}^2)`` is non-zero only inside a disc near the
domain centre — transitions from ``f_1`` to ``f_0`` happen *locally*
where the rate field is large. ``lambda_{{(1,0)}} = 0`` (one-way
transition).

Left panel: the rate field ``lambda_{{(0,1)}}(x, y)`` on the FE mesh.
Middle panel: ``f_0`` at ``t = {metrics['t_end']}`` — it grows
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
    return {metrics['gamma']} * np.exp(-r2 / {metrics['sigma']}**2)

trans = TransitionRates(2, {{(0, 1): lambda_01_xy, (1, 0): 0.0}})

# get_transition_matrix returns the field at DOF positions
Lambda_field = trans.get_transition_matrix(
    fe.mesh.vertices[:, 0], fe.mesh.vertices[:, 1])
T = assemble_transition_matrix(fe, Lambda_field, constant=False)
```

### Reading the numbers

- Mesh: {metrics['mesh_elements']} elements, {metrics['mesh_dofs']} DOFs per component.
- ``f_0`` at ``t_end``: range [{metrics['f0_min_final']:.3f}, {metrics['f0_max_final']:.3f}].
  Peak occurs inside the disc.
- ``f_1`` at ``t_end``: range [{metrics['f1_min_final']:.3f}, {metrics['f1_max_final']:.3f}].
  Local minimum coincides with the disc (mass siphoned off by the localised transition).
"""


def section_09_adaptive(metrics: dict) -> str:
    rows = [
        {"dt": dt, "# solves": s, "rel. error": f"{e:.2e}"}
        for dt, s, e in zip(metrics["fixed_dt_values"],
                            metrics["fixed_num_solves"],
                            metrics["fixed_errors"])
    ]
    rows.append({"dt": "adaptive", "# solves": metrics["adaptive_num_solves"],
                 "rel. error": f"{metrics['adaptive_error']:.2e}"})
    return f"""\
## Section 9 — Adaptive time-stepping

![]({metrics['figure']})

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
Pareto: fixed-dt Backward Euler at ``dt in {metrics['fixed_dt_values']}``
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

- Mesh: {metrics['mesh_elements']} elements, {metrics['mesh_dofs']} DOFs.
- Adaptive: atol={metrics['adaptive_atol']:.0e}, rtol={metrics['adaptive_rtol']:.0e}.
- Steps: **{metrics['adaptive_accepted']}** accepted, **{metrics['adaptive_rejected']}** rejected.
- Adaptive solution error vs ``exp(t_end * M^{{-1}}A) u_0``: **{metrics['adaptive_error']:.2e}** at {metrics['adaptive_num_solves']} solves.

{format_markdown_table(rows, ['dt', '# solves', 'rel. error'])}
"""


def section_10_advanced(metrics: dict) -> str:
    t = metrics["three_component"]
    w = metrics["weighted_mass"]
    return f"""\
## Section 10 — Advanced features (m=3 components + weighted mass)

![]({metrics['figure']})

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
"density" field. The top panel is the weight ``w(x, y) = 1 + 5 e^{{-r^2/0.02}}``
peaked at the centre. The middle panel is a source ``g(x, y)`` localised
elsewhere. The bottom panel shows ``u = M_w^{{-1}} M g`` — a weighted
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

trans = TransitionRates(3, {{(1, 0): 0.4, (2, 1): 0.4, (0, 2): 0.4}})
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

- 3-component mesh: {t['num_elements']} elements, {t['num_dofs']} DOFs per component.
- Component final norms: f_0 ~ {t['final_norms'][0]:.3f}, f_1 ~ {t['final_norms'][1]:.3f}, f_2 ~ {t['final_norms'][2]:.3f}.
- Weight field range: [{w['weight_min']:.2f}, {w['weight_max']:.2f}].
- Weighted projection range: [{w['u_proj_min']:.3f}, {w['u_proj_max']:.3f}].
"""


def section_appendix() -> str:
    return """\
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
"""


def _safe_run(filename: str) -> tuple[dict, str | None]:
    try:
        mod = _load(filename)
        return mod.run(), None
    except Exception as e:
        return {}, "".join(traceback.format_exception(type(e), e, e.__traceback__))


def main():
    apply_report_style()
    output_dir, _ = ensure_output_dirs()

    results = {}
    errors = {}
    for filename, key in SCRIPTS:
        print(f"running {filename} ...")
        m, err = _safe_run(filename)
        if err is not None:
            print(f"  FAILED: {err.splitlines()[-1]}")
            errors[filename] = err
        results[key] = m

    sections = [
        section_intro(),
        section_01_mesh(results["mesh"]),
        section_02_kernels(results["kernels"]),
        section_03_assembly(results["assembly"]),
        section_04_fmm(results["fmm"]),
        section_05_single(results["single"]),
        section_06_strang(results["strang"]),
        section_07_time_rates(results["time_rates"]),
        section_08_spatial(results["spatial_rates"]),
        section_09_adaptive(results["adaptive"]),
        section_10_advanced(results["advanced"]),
        section_appendix(),
    ]
    if errors:
        sections.append("## Errors during generation\n\n```\n"
                        + "\n\n".join(f"### {k}\n{v}" for k, v in errors.items())
                        + "\n```\n")

    out_path = output_dir / "SHOWCASE_REPORT.md"
    out_path.write_text("\n\n---\n\n".join(sections), encoding="utf-8")

    print(f"\nReport written to {out_path}")
    print(f"Word count (approx): {sum(len(s.split()) for s in sections)}")


if __name__ == "__main__":
    main()

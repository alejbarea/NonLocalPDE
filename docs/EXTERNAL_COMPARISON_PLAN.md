# NonLocalPDE — External-Library Comparison Plan

_Status: planned, not yet executed. Resume from here in the next Claude session._

## Context

The previous validation suite under [examples/validation/](../examples/validation/) compared NonLocalPDE against `scipy.integrate.solve_ivp` and `scipy.linalg.expm` — generic numerical references, not domain-specific FEM/FMM libraries. The user now wants comparisons against **established FEM and FMM libraries** on a representative sample PDE, with plots/data showing matching, error, and orders of convergence.

User-confirmed choices:

* **FEM library**: fenics-dolfinx (via conda — pip wheel does not exist on Windows).
* **FMM library**: pyfmmlib (pip install attempts a Fortran build; if it fails, halt and ask for guidance).
* **Showcase**: both a simple cross-check PDE and a full multi-component nonlocal showcase.

### Environment reality check

* `pip install fenics-dolfinx` → ERROR: no matching distribution. dolfinx on Windows requires conda-forge.
* `conda --version` → command not found. Miniconda must be installed first.
* `pip install pyfmmlib` → reaches build stage (downloads 6.1 MB source tarball, starts Meson + Fortran build). Whether it succeeds depends on the local Fortran toolchain.

Therefore the prerequisite step requires manual user action (install Miniconda, create env). After that, the rest of the plan runs in the new conda env.

---

## Prerequisite: install external libraries

### Step P1 — install Miniconda

`fenics-dolfinx` on Windows is conda-only. If conda is not installed:

1. Download the Windows installer from `https://docs.conda.io/en/latest/miniconda.html` (Miniconda3 Windows 64-bit).
2. Run the installer; default options are fine.
3. Restart the shell and confirm `conda --version` works.

### Step P2 — create the comparison environment

```powershell
conda create -n nonlocalpde-ext -c conda-forge python=3.12 numpy scipy matplotlib triangle fenics-dolfinx pyvista mpi4py -y
conda activate nonlocalpde-ext
pip install -e .
pip install pyfmmlib
```

If `pip install pyfmmlib` fails at the Fortran build step, **halt** and report to the user. Likely errors: missing `gfortran`, missing BLAS headers, Meson build failure.

### Step P3 — verify imports

```powershell
python -c "import dolfinx, pyfmmlib, nonlocalpde; print(dolfinx.__version__, pyfmmlib.__version__, nonlocalpde.__name__)"
```

If any of those imports fail, halt and report. **Do not silently fall back** to scikit-fem or numpy — the user chose the conda + pyfmmlib path explicitly.

---

## Showcase PDEs

### PDE A — simple cross-check (linear heat equation)

```
d_t u = nu * Laplacian(u)   on Omega = [0,1]^2,    u(0, x) = u_0(x),    Neumann on boundary
```

Canonical FEniCS problem. NonLocalPDE doesn't solve the Laplacian directly — but the operator `M^-1 A` for a **peaked-kernel** convolution approximates `nu * Laplacian` in a controlled scaling:

```
K_eps(r) = (1 / (2*pi*eps^2)) * exp(-r^2 / (2*eps^2))     # Gaussian → Dirac as eps → 0
A_eps = integral_double of phi_i(x) K_eps(x-y) phi_j(y)    # → mass matrix as eps → 0
(A_eps - M) / eps^2 ~ Laplacian-like operator              # second-order Taylor expansion
```

So `M^-1 (A_eps - M) / eps^2` should converge to `nu * Laplacian` (modulo a factor) as eps → 0. Cross-check: solve with NonLocalPDE using this construction and compare against FEniCS solving the canonical heat equation on the same mesh.

### PDE B — multi-component nonlocal reaction–transition (showcase)

```
d_t f_i = K_i * (sum_k f_k) + sum_{j != i} (lambda_{ij} f_j - lambda_{ji} f_i),   i = 0, 1
```

Two distinct Gaussian kernels (lengthscales 0.15 and 0.4) and a constant 2x2 rate matrix. **No external library solves this directly** — this scenario shows what NonLocalPDE does that off-the-shelf libraries cannot. Validation by physical properties (mass conservation, spatially-uniform reduction, Strang convergence) and visual snapshots.

---

## Layout

```
examples/comparison/
├── __init__.py
├── _shared.py                 # output dirs, mpl style, mesh-translation helpers
├── compare_mass_matrix.py     # NonLocalPDE vs dolfinx mass matrix on same mesh
├── compare_heat_equation.py   # PDE A solved by both libraries, error + convergence plots
├── compare_fmm_to_pyfmmlib.py # pyfmmlib particle-form FMM vs NonLocalPDE FMM
├── showcase_multi_component.py # PDE B run, validation, figures
└── run_all.py                 # orchestrates + writes EXTERNAL_REPORT.md
```

Outputs (already gitignored under `examples/**/*_output/`):

```
comparison_output/
├── EXTERNAL_REPORT.md
└── figures/
    ├── mass_matrix_agreement.png
    ├── heat_pde_solutions.png
    ├── heat_pde_spatial_convergence.png
    ├── heat_pde_temporal_convergence.png
    ├── fmm_vs_pyfmmlib.png
    ├── showcase_snapshots.png
    └── showcase_conservation.png
```

---

## Per-script detail

### `compare_mass_matrix.py`

Goal: confirm NonLocalPDE's P1 mass matrix matches FEniCS to machine precision on the same mesh.

1. Build a unit-square mesh in `triangle` (`generate_mesh(...)`).
2. Convert into a `dolfinx.mesh.Mesh` (direct array translation: vertex coords + element connectivity → `dolfinx.mesh.create_mesh` with `coord_element`).
3. NonLocalPDE: `M_ours = assemble_mass_matrix(P1Space(mesh), quadrature_order=3)`.
4. dolfinx: `V = FunctionSpace(mesh, ("Lagrange", 1))`; bilinear form `a = u*v*dx`; `M_dolfinx = dolfinx.fem.assemble_matrix(a)`.
5. Reorder dolfinx DOFs to match our vertex numbering (use `dofmap.cell_dofs` and the mesh geometry).
6. Compute `||M_ours - M_dolfinx||_F / ||M_dolfinx||_F`. Expected: < 1e-12.
7. Figure: side-by-side spy-plot + heatmap of `|M_ours - M_dolfinx|`.

### `compare_heat_equation.py`

Goal: NonLocalPDE solves the heat equation (in the eps → 0 limit of its kernel) and matches FEniCS; report convergence in h and dt.

1. FEniCS reference: `d_t u = nu * Laplacian(u)` with backward Euler at multiple (h, dt).
2. NonLocalPDE: kernel `K_eps(r) = exp(-r^2 / (2 eps^2)) / (2 pi eps^2)` for several eps. Discretized Laplacian: `(A_eps - M) / eps^2`. Build a custom assembly path or post-process `A_eps` after standard assembly.
3. Sweep eps (limit study), h (spatial convergence), dt (temporal convergence).

Figures:
* `heat_pde_solutions.png` — snapshots at several times from both solvers, side by side.
* `heat_pde_spatial_convergence.png` and `heat_pde_temporal_convergence.png` — log-log error vs h and dt with reference slopes.

Acceptance: at smallest eps, FEM-vs-FEM error matches FEniCS at the same h/dt within a small constant; slopes are 1 (BE in time) and >=1 (P1 in L^2).

### `compare_fmm_to_pyfmmlib.py`

Goal: validate NonLocalPDE's FMM convolution against `pyfmmlib`'s particle-FMM.

1. Place N particles at element centroids; charges q_j = FE coefficient × mass weight.
2. Reference: `pyfmmlib.hfmm2d` or `lfmm2d` (depending on kernel) computes `sum_j K(|x_i - x_j|) q_j` at every target.
3. NonLocalPDE: `A_fmm @ q` then sample at centroids.
4. Compare. Pick a kernel both libraries can express; pyfmmlib has Laplace (`log|x-y|`) and Helmholtz (`H_0(k|x-y|)`).

Figure: log-log error vs cutoff_multiplier or N.

### `showcase_multi_component.py`

Goal: PDE B showcase, no external library involved.

1. Solve `d_t f_i = K_i * (sum_k f_k) + sum_j (lambda_ij f_j - lambda_ji f_i)`.
2. Snapshots of f_0, f_1 at t in {0, 0.1, 0.3, 1.0}.
3. Total mass `integral (f_0 + f_1) dx` over time — should be constant (Lambda has zero column sums).
4. Component means `integral f_i dx` over time vs scipy `solve_ivp` of the 2x2 ODE.

Figures: `showcase_snapshots.png`, `showcase_conservation.png`.

---

## `run_all.py` and EXTERNAL_REPORT.md

Drives the four scripts and writes `EXTERNAL_REPORT.md` with:

1. **Headline numbers**: mass-matrix Frobenius error, FEniCS-vs-NonLocalPDE max heat-equation error, fitted spatial/temporal convergence slopes, FMM-vs-pyfmmlib relative error, total-mass drift over the showcase.
2. One section per script with embedded figures and tables.
3. Short prose explaining what each section proves.

---

## Critical files to create

| File | Purpose |
|---|---|
| `examples/comparison/__init__.py` | package marker |
| `examples/comparison/_shared.py` | shared helpers (mesh translation, mpl style, slope fit) |
| `examples/comparison/compare_mass_matrix.py` | NonLocalPDE M vs dolfinx M |
| `examples/comparison/compare_heat_equation.py` | PDE A comparison + convergence plots |
| `examples/comparison/compare_fmm_to_pyfmmlib.py` | particle-FMM cross-check |
| `examples/comparison/showcase_multi_component.py` | PDE B showcase + sanity checks |
| `examples/comparison/run_all.py` | drives the above; writes EXTERNAL_REPORT.md |

Nothing under `src/` or `tests/` is touched.

---

## Reused existing utilities

* `generate_mesh`, `TriangleMesh`, `P1Space` — same mesh objects shared between NonLocalPDE and FEniCS-side scripts.
* `assemble_mass_matrix`, `assemble_convolution_matrix` — referenced directly.
* `TimeStepper` — used in heat-equation and showcase scripts.
* `TransitionRates.get_transition_matrix` — for the 2x2 ODE reference in the showcase.
* `examples/validation/_shared.py` — `sample_fem_at_points`, `apply_style`, `format_markdown_table`, `fit_loglog_slope`.

---

## Verification

```powershell
conda activate nonlocalpde-ext
python -c "import dolfinx, pyfmmlib, nonlocalpde"
python examples/comparison/run_all.py
```

Outputs to inspect:
* `comparison_output/EXTERNAL_REPORT.md` — references all 7 PNGs, contains headline-numbers section.
* `mass_matrix_agreement.png` — both sparsity patterns visible; entry-wise diff at machine precision.
* `heat_pde_*.png` — convergence plots with fitted slopes; FEniCS-vs-NonLocalPDE visually indistinguishable at finest discretization.
* `fmm_vs_pyfmmlib.png` — agreement within FMM tolerance.
* `showcase_*.png` — physically reasonable; total-mass drift below 1e-8.

**Acceptance criteria**:
* Mass-matrix Frobenius relative error < 1e-12 between NonLocalPDE and dolfinx.
* Heat-equation L^2 error from NonLocalPDE (at smallest eps, finest h/dt) within < 5x of FEniCS's discretization error.
* FMM-vs-pyfmmlib relative error consistent with chosen FMM tolerance.
* Showcase total-mass drift < 1e-8.
* `pytest tests/ -q` still reports 112 passed / 2 failed.

---

## Failure / fallback handling

* If **conda is not installed**: halt at step P1 and report to the user.
* If **pip install pyfmmlib fails**: halt and report (per user direction).
* If `dolfinx` or `pyfmmlib` import after install succeeds but a script has a runtime crash (e.g. mesh-translation incompatibility), log the error in `EXTERNAL_REPORT.md` and continue with the remaining scripts so partial results are still produced.

---

## Resume checklist (next session)

1. Read this file; the Claude-side copy lives at `C:\Users\alexb\.claude\plans\familiarize-yourself-with-the-calm-hamming.md`.
2. Confirm current test baseline (`pytest tests/ -q`) is still 112 passed / 2 failed.
3. Check whether the user has installed Miniconda since this plan was written (`conda --version`).
4. Execute the prerequisite steps P1 → P2 → P3.
5. Build the four comparison scripts in order: mass matrix → heat equation → FMM → showcase.
6. Build `run_all.py` and the report.
7. Re-run `pytest` to confirm no regressions.

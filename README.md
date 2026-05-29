# NonLocalPDE

A P1 finite-element solver for nonlocal PDEs with convolution operators, implicit time integration, and FMM-accelerated assembly.

## Features

- P1 finite elements on triangular meshes (Witherden-Vincent quadrature, orders 1/3/7)
- Nonlocal convolution stiffness assembly `A_ij = ∫∫ φ_i(x) K(x-y) φ_j(y) dx dy`
- Local / weighted / nonlocal mass matrices
- Implicit Backward Euler time-stepping for single- and multi-component systems
- Strang operator splitting for systems with transition rates between components
- Adaptive time-stepping (Richardson extrapolation)
- FMM-accelerated assembly in three variants (centroid, precomputed-integral cache, lightweight)
- 105 passing unit/integration tests

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
pip install -e ".[dev]"      # add pytest for the test suite
```

The dependencies (`numpy`, `scipy`, `triangle`, `matplotlib`) are declared in [pyproject.toml](pyproject.toml).

## Quick start

```python
import numpy as np
from nonlocalpde import generate_mesh, TriangleMesh, P1Space, assemble_convolution_matrix

points = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
mesh = TriangleMesh(generate_mesh(points, max_area=0.05))
fe = P1Space(mesh)

K = lambda dx, dy: np.exp(-(dx**2 + dy**2) / 0.5)
A = assemble_convolution_matrix(fe, K, quadrature_order=3)
print(A.shape, A.nnz)
```

For implicit time integration:

```python
from nonlocalpde import TimeStepper

stepper = TimeStepper(
    fe_space=fe,
    kernel_func=K,
    dt=0.01,
    t_end=1.0,
    initial_condition_func=lambda x, y: np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / 0.1),
)
stepper.solve()
u_final = stepper.solution_history[-1]
```

FMM-accelerated assembly lives under `nonlocalpde.fe`:

```python
from nonlocalpde.fe import assemble_convolution_matrix_fmm_fast
A_fmm = assemble_convolution_matrix_fmm_fast(fe, K, cutoff_multiplier=2.5)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the package layout, FMM variant selection, and assembly internals. Worked examples are in [examples/](examples/).

## Running the tests

```powershell
pytest tests/ -q
```

## License

Currently unspecified — open an issue if you'd like to use this in published work.

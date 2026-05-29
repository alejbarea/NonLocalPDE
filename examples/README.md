# NonLocalPDE Examples

Examples demonstrating various features of the NonLocalPDE solver.

## Organization

### [basic/](basic/) - Fundamental Operations
Learn the basics of assembly and matrix computation:
- **demo_assembly.py**: How to assemble convolution matrices
- **demo_mass_stiffness.py**: Computing mass and stiffness matrices

### [time_integration/](time_integration/) - Time-Dependent PDEs
Single-function time evolution using Backward Euler:
- **demo_time_stepping.py**: Basic time-stepping with single kernel
- **demo_time_dependent_transitions.py**: Time-varying problem parameters

### [advanced/](advanced/) - Multi-Component Systems
Coupled systems with transition dynamics:
- **demo_multi_time_stepping.py**: Backward Euler for coupled multi-function systems
- **demo_strang_splitting.py**: High-order Strang operator splitting for transition dynamics

### [performance/](performance/) - FMM and Optimization
Performance optimization and benchmarking:
- **demo_fmm_performance.py**: Compare Fast Multipole Method variants
- **benchmark_performance.py**: General performance analysis

## Running Examples

All examples are standalone scripts:

```bash
# From project root
python examples/basic/demo_assembly.py
python examples/time_integration/demo_time_stepping.py
python examples/advanced/demo_strang_splitting.py
python examples/performance/demo_fmm_performance.py
```

## Quick Start

1. **New to NonLocalPDE?** Start with:
   - `basic/demo_assembly.py` - Understand convolution matrices
   - `basic/demo_mass_stiffness.py` - Visualize matrix properties

2. **Interested in time-evolution?** Continue with:
   - `time_integration/demo_time_stepping.py` - First time-dependent example
   - `time_integration/demo_time_dependent_transitions.py` - Advanced setup

3. **Working with multi-component systems?** See:
   - `advanced/demo_multi_time_stepping.py` - Backward Euler coupling
   - `advanced/demo_strang_splitting.py` - High-order splitting method

4. **Optimizing for large problems?** Explore:
   - `performance/demo_fmm_performance.py` - FMM variant comparison
   - `performance/benchmark_performance.py` - Full benchmarking suite

## Output

Most examples generate:
- Console output with timing and statistics
- PNG/Image files in subdirectory (demo_output/, etc.)
- Optionally: MP4/GIF animations for visualization

## Common Patterns

### Basic Assembly
```python
from nonlocalpde import generate_mesh, TriangleMesh, P1Space
from nonlocalpde.fe import assemble_convolution_matrix

# Create mesh and space
mesh = TriangleMesh(*generate_mesh("unit_square", max_area=0.1))
fe_space = P1Space(mesh)

# Assemble matrix
def kernel(dx, dy):
    return 1.0 / np.sqrt(dx**2 + dy**2 + 1e-10)

A = assemble_convolution_matrix(fe_space, kernel, quadrature_order=3)
```

### Time-Stepping
```python
from nonlocalpde import TimeStepper

stepper = TimeStepper(
    fe_space,
    kernel_funcs=[kernel],
    initial_condition_funcs=[ic],
    dt=0.01,
    t_final=1.0,
    method="backward_euler"
)
stepper.solve()
```

### FMM Assembly
```python
from nonlocalpde.fe.assembly_variants import (
    assemble_convolution_matrix_fmm,
    assemble_convolution_matrix_fmm_fast,
    assemble_convolution_matrix_fmm_optimized
)

A_fmm = assemble_convolution_matrix_fmm(fe_space, kernel, cutoff_multiplier=2.5)
A_fast = assemble_convolution_matrix_fmm_fast(fe_space, kernel)
A_opt = assemble_convolution_matrix_fmm_optimized(fe_space, kernel)
```

## Performance Tips

1. Use FMM variants for meshes with >1000 elements
2. Adjust `cutoff_multiplier` (2.0-3.5) based on accuracy/speed tradeoff
3. Use quadrature_order=3 for standard accuracy, 7 for high precision
4. Set `verbose=True` to diagnose bottlenecks

## Getting Help

- See ARCHITECTURE.md for detailed technical documentation
- Check README.md for project overview
- Review test files for usage examples
- Consult inline docstrings in source code

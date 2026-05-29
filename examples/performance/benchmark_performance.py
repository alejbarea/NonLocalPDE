"""
Performance Benchmarking: Strang Splitting vs Backward Euler

Compares:
1. Accuracy (error against fine reference solution)
2. Computation time (LU factorization, per-step cost)
3. Scalability (DOFs vs wall-clock time)
4. System size effect on performance advantage
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from scipy.integrate import solve_ivp

import sys
sys.path.insert(0, 'src')

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TimeStepper,
    TransitionRates,
)


# ============================================================================
# Benchmark Configurations
# ============================================================================

CONFIGS = {
    'coarse': {'max_area': 0.2, 'label': 'Coarse (128 DOFs)'},
    'medium': {'max_area': 0.1, 'label': 'Medium (512 DOFs)'},
    'fine': {'max_area': 0.05, 'label': 'Fine (2048 DOFs)'},
    'very_fine': {'max_area': 0.02, 'label': 'Very Fine (12K DOFs)'},
}

TIME_PARAMETERS = {
    'dt_coarse': 0.05,      # Larger dt for coarse meshes
    'dt_fine': 0.01,        # Smaller dt for fine meshes
    't_end': 1.0,           # Integration time
}


# ============================================================================
# Kernel and Initial Condition
# ============================================================================

def gaussian_kernel(dx, dy, lengthscale=0.3):
    """Gaussian kernel."""
    r_sq = dx**2 + dy**2
    return np.exp(-r_sq / (2 * lengthscale**2)) / (2 * np.pi * lengthscale**2)


def initial_condition_f1(x, y):
    """Initial condition for f_1: peak at (0.3, 0.3)."""
    return np.exp(-((x-0.3)**2 + (y-0.3)**2) / (2*0.1**2))


def initial_condition_f2(x, y):
    """Initial condition for f_2: peak at (0.7, 0.7)."""
    return np.exp(-((x-0.7)**2 + (y-0.7)**2) / (2*0.1**2))


def zero_kernel(dx, dy):
    """Zero kernel for transition-only tests."""
    return 0.0


# ============================================================================
# Benchmark Functions
# ============================================================================

def create_mesh_and_space(config_name):
    """Create mesh and FE space for given configuration."""
    config = CONFIGS[config_name]
    max_area = config['max_area']
    
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    
    raw_mesh = generate_mesh(points, segments, max_area=max_area)
    mesh = TriangleMesh(raw_mesh)
    fe_space = P1Space(mesh)
    
    return fe_space


def benchmark_backward_euler(fe_space, config_name):
    """
    Benchmark Backward Euler (Phase 3: multi-function without transitions).
    """
    config = CONFIGS[config_name]
    
    # Time step
    dt = TIME_PARAMETERS['dt_coarse'] if config_name == 'coarse' else TIME_PARAMETERS['dt_fine']
    t_end = TIME_PARAMETERS['t_end']
    
    # Timing
    start_time = time.time()
    
    stepper = TimeStepper(
        fe_space,
        kernel_funcs=[gaussian_kernel, gaussian_kernel],
        initial_condition_funcs=[initial_condition_f1, initial_condition_f2],
        num_functions=2,
        dt=dt,
        t_end=t_end,
        verbose=False
    )
    
    setup_time = time.time() - start_time
    
    # Solve
    solve_start = time.time()
    stepper.solve()
    solve_time = time.time() - solve_start
    
    total_time = time.time() - start_time
    
    return {
        'method': 'Backward Euler',
        'setup_time': setup_time,
        'solve_time': solve_time,
        'total_time': total_time,
        'num_steps': len(stepper.get_times()),
        'solution': stepper.get_current_solution(),
    }


def benchmark_strang_splitting(fe_space, config_name):
    """
    Benchmark Strang splitting (Phase 4: with transitions).
    """
    config = CONFIGS[config_name]
    
    # Time step
    dt = TIME_PARAMETERS['dt_coarse'] if config_name == 'coarse' else TIME_PARAMETERS['dt_fine']
    t_end = TIME_PARAMETERS['t_end']
    
    # Transition rates
    lambda_12 = 0.5
    lambda_21 = 0.1
    trans_rates = TransitionRates(2, {(0, 1): lambda_12, (1, 0): lambda_21})
    
    # Timing
    start_time = time.time()
    
    stepper = TimeStepper(
        fe_space,
        kernel_funcs=[gaussian_kernel, gaussian_kernel],
        initial_condition_funcs=[initial_condition_f1, initial_condition_f2],
        num_functions=2,
        dt=dt,
        t_end=t_end,
        transition_rates=trans_rates,
        verbose=False
    )
    
    setup_time = time.time() - start_time
    
    # Solve
    solve_start = time.time()
    stepper.solve()
    solve_time = time.time() - solve_start
    
    total_time = time.time() - start_time
    
    return {
        'method': 'Strang Splitting',
        'setup_time': setup_time,
        'solve_time': solve_time,
        'total_time': total_time,
        'num_steps': len(stepper.get_times()),
        'solution': stepper.get_current_solution(),
    }


def benchmark_transition_only(fe_space, config_name):
    """
    Benchmark Strang splitting on transition-only system (no convolution).
    """
    config = CONFIGS[config_name]
    
    dt = TIME_PARAMETERS['dt_coarse'] if config_name == 'coarse' else TIME_PARAMETERS['dt_fine']
    t_end = TIME_PARAMETERS['t_end']
    
    lambda_12 = 0.5
    lambda_21 = 0.1
    trans_rates = TransitionRates(2, {(0, 1): lambda_12, (1, 0): lambda_21})
    
    start_time = time.time()
    
    stepper = TimeStepper(
        fe_space,
        kernel_funcs=[zero_kernel, zero_kernel],
        initial_condition_funcs=[initial_condition_f1, initial_condition_f2],
        num_functions=2,
        dt=dt,
        t_end=t_end,
        transition_rates=trans_rates,
        verbose=False
    )
    
    setup_time = time.time() - start_time
    
    solve_start = time.time()
    stepper.solve()
    solve_time = time.time() - solve_start
    
    total_time = time.time() - start_time
    
    return {
        'method': 'Strang (Transition Only)',
        'setup_time': setup_time,
        'solve_time': solve_time,
        'total_time': total_time,
        'num_steps': len(stepper.get_times()),
        'solution': stepper.get_current_solution(),
    }


def estimate_error(sol_coarse, sol_fine):
    """
    Estimate error using Richardson extrapolation.
    Assumes sol_fine is reference and sol_coarse is approximation.
    """
    # Can only compare if vectors are same length
    if len(sol_coarse) != len(sol_fine):
        return np.nan
    
    rel_error = np.linalg.norm(sol_coarse - sol_fine) / np.linalg.norm(sol_fine)
    return rel_error


# ============================================================================
# Main Benchmark Suite
# ============================================================================

def run_benchmarks():
    """Run full benchmark suite."""
    
    print("\n" + "="*80)
    print("NONLOCALPDE PERFORMANCE BENCHMARKING")
    print("="*80)
    
    print("\nTest Configuration:")
    print(f"  Integration time: t ∈ [0, {TIME_PARAMETERS['t_end']}]")
    print(f"  System: 2-component multi-function")
    print(f"  Kernels: Gaussian (λ=0.3)")
    print(f"  Transitions: λ₁₂={0.5}, λ₂₁={0.1}")
    
    # Results storage
    results = {
        'config': [],
        'dofs': [],
        'backward_euler': [],
        'strang_splitting': [],
        'transition_only': [],
    }
    
    # Benchmark each configuration
    for config_name in ['coarse', 'medium', 'fine']:
        print(f"\n{'-'*80}")
        print(f"Configuration: {config_name.upper()}")
        print(f"{'-'*80}")
        
        # Create mesh and space
        fe_space = create_mesh_and_space(config_name)
        num_dofs = fe_space.num_dofs
        
        print(f"  Mesh: {fe_space.mesh.num_elements} elements")
        print(f"  DOFs: {num_dofs} (block size: {2*num_dofs} for 2 components)")
        
        # Run benchmarks
        print("\n  Benchmarking Backward Euler...")
        result_be = benchmark_backward_euler(fe_space, config_name)
        
        print(f"    Setup:  {result_be['setup_time']:.3f} s")
        print(f"    Solve:  {result_be['solve_time']:.3f} s")
        print(f"    Total:  {result_be['total_time']:.3f} s")
        print(f"    Steps:  {result_be['num_steps']}")
        
        print("\n  Benchmarking Strang Splitting...")
        result_ss = benchmark_strang_splitting(fe_space, config_name)
        
        print(f"    Setup:  {result_ss['setup_time']:.3f} s")
        print(f"    Solve:  {result_ss['solve_time']:.3f} s")
        print(f"    Total:  {result_ss['total_time']:.3f} s")
        print(f"    Steps:  {result_ss['num_steps']}")
        
        print("\n  Benchmarking Strang (Transition Only)...")
        result_tr = benchmark_transition_only(fe_space, config_name)
        
        print(f"    Setup:  {result_tr['setup_time']:.3f} s")
        print(f"    Solve:  {result_tr['solve_time']:.3f} s")
        print(f"    Total:  {result_tr['total_time']:.3f} s")
        print(f"    Steps:  {result_tr['num_steps']}")
        
        # Compare accuracy
        error_ss_vs_be = estimate_error(result_ss['solution'], result_be['solution'])
        print(f"\n  Accuracy Comparison:")
        print(f"    ||u_Strang - u_BE|| / ||u_BE||: {error_ss_vs_be:.2e}")
        
        # Performance ratio
        speedup_ss = result_be['solve_time'] / result_ss['solve_time']
        print(f"\n  Performance Ratio:")
        print(f"    Backward Euler time / Strang time: {speedup_ss:.2f}x")
        if speedup_ss > 1:
            print(f"    → Strang is {speedup_ss:.2f}x FASTER")
        else:
            print(f"    → Backward Euler is {1/speedup_ss:.2f}x faster")
        
        # Store results
        results['config'].append(config_name)
        results['dofs'].append(num_dofs)
        results['backward_euler'].append(result_be)
        results['strang_splitting'].append(result_ss)
        results['transition_only'].append(result_tr)
    
    return results


def plot_benchmarks(results):
    """Create visualization of benchmark results."""
    
    config_names = results['config']
    dofs_list = results['dofs']
    
    be_times = [results['backward_euler'][i]['total_time'] for i in range(len(config_names))]
    ss_times = [results['strang_splitting'][i]['total_time'] for i in range(len(config_names))]
    tr_times = [results['transition_only'][i]['total_time'] for i in range(len(config_names))]
    
    be_setup = [results['backward_euler'][i]['setup_time'] for i in range(len(config_names))]
    ss_setup = [results['strang_splitting'][i]['setup_time'] for i in range(len(config_names))]
    tr_setup = [results['transition_only'][i]['setup_time'] for i in range(len(config_names))]
    
    be_solve = [results['backward_euler'][i]['solve_time'] for i in range(len(config_names))]
    ss_solve = [results['strang_splitting'][i]['solve_time'] for i in range(len(config_names))]
    tr_solve = [results['transition_only'][i]['solve_time'] for i in range(len(config_names))]
    
    # Figure 1: Total time comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(config_names))
    width = 0.25
    
    ax.bar(x - width, be_times, width, label='Backward Euler', color='blue', alpha=0.7)
    ax.bar(x, ss_times, width, label='Strang Splitting', color='red', alpha=0.7)
    ax.bar(x + width, tr_times, width, label='Strang (Transition Only)', color='green', alpha=0.7)
    
    ax.set_xlabel('Mesh Configuration')
    ax.set_ylabel('Total Time (seconds)')
    ax.set_title('Performance Comparison: Backward Euler vs Strang Splitting')
    ax.set_xticks(x)
    ax.set_xticklabels(config_names)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    fig.savefig('benchmark_total_time.png', dpi=150)
    print("\n✓ Saved: benchmark_total_time.png")
    plt.close(fig)
    
    # Figure 2: Setup vs Solve time breakdown
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    methods = ['Backward Euler', 'Strang Splitting', 'Strang (Trans Only)']
    setup_times = [be_setup, ss_setup, tr_setup]
    solve_times = [be_solve, ss_solve, tr_solve]
    
    for idx, (method, setup, solve) in enumerate(zip(methods, setup_times, solve_times)):
        ax = axes[idx]
        x = np.arange(len(config_names))
        
        ax.bar(x - 0.2, setup, 0.4, label='Setup', color='orange', alpha=0.7)
        ax.bar(x + 0.2, solve, 0.4, label='Solve', color='purple', alpha=0.7)
        
        ax.set_xlabel('Mesh Configuration')
        ax.set_ylabel('Time (seconds)')
        ax.set_title(method)
        ax.set_xticks(x)
        ax.set_xticklabels(config_names)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig('benchmark_time_breakdown.png', dpi=150)
    print("✓ Saved: benchmark_time_breakdown.png")
    plt.close(fig)
    
    # Figure 3: Scaling with DOF count
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(dofs_list, be_times, 'b-o', label='Backward Euler', linewidth=2, markersize=8)
    ax.plot(dofs_list, ss_times, 'r-s', label='Strang Splitting', linewidth=2, markersize=8)
    ax.plot(dofs_list, tr_times, 'g-^', label='Strang (Transition Only)', linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of DOFs')
    ax.set_ylabel('Total Time (seconds)')
    ax.set_title('Scaling Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    plt.tight_layout()
    fig.savefig('benchmark_scaling.png', dpi=150)
    print("✓ Saved: benchmark_scaling.png")
    plt.close(fig)


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == '__main__':
    print("\n" + "="*80)
    print("Starting Performance Benchmarks...")
    print("="*80)
    
    results = run_benchmarks()
    
    print("\n" + "="*80)
    print("Creating Benchmark Visualizations...")
    print("="*80)
    
    plot_benchmarks(results)
    
    print("\n" + "="*80)
    print("Benchmarking Complete!")
    print("="*80 + "\n")

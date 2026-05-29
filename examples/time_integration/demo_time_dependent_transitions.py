"""
Demo: Time-Dependent Transition Rates

Demonstrates Strang splitting with λ_ij(t) rates that vary with time.

Model: ∂_t f_i = K_i ∗ (∑_k f_k) + ∑_{k≠i} λ_{ki}(t) f_k - λ_{ik}(t) f_i

Example: Transition rates that decay exponentially over time, modeling weakening
interactions or system relaxation towards a steady state.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, 'src')

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TransitionRates,
    TimeStepper,
)


# ============================================================================
# Configuration
# ============================================================================

MESH_REFINEMENT = 1
MAX_AREA = 0.05

TIME_END = 2.0
TIME_STEP = 0.02
NUM_STEPS = int(np.round(TIME_END / TIME_STEP))

LENGTHSCALE = 0.3


# ============================================================================
# Time-Dependent Transition Rates
# ============================================================================

def decay_rate_12(t):
    """
    Transition rate λ_12(t): decay from initial value 0.5.
    
    Models: System relaxes, interaction weakens over time.
    """
    return 0.5 * np.exp(-t)


def decay_rate_21(t):
    """
    Transition rate λ_21(t): constant at 0.1.
    """
    return 0.1


def time_dependent_transition_demo():
    """Run time-dependent transition rates demo."""
    
    print("\n" + "="*70)
    print("TIME-DEPENDENT TRANSITION RATES DEMO")
    print("="*70)
    print(f"\nModel: ∂_t f_i = K_i ∗ (∑_k f_k) + ∑_{{k≠i}} λ_{{ki}}(t) f_k - λ_{{ik}}(t) f_i")
    print(f"\nTransition rates:")
    print(f"  λ_12(t) = 0.5·exp(-t)  (decaying)")
    print(f"  λ_21(t) = 0.1          (constant)")
    print(f"\nTime integration: t ∈ [0, {TIME_END}], Δt = {TIME_STEP}")
    
    # =======================================================================
    # 1. Setup
    # =======================================================================
    print("\n" + "-"*70)
    print("1. MESH AND FINITE ELEMENT SPACE")
    print("-"*70)
    
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    raw_mesh = generate_mesh(points, segments, max_area=MAX_AREA)
    mesh = TriangleMesh(raw_mesh)
    fe_space = P1Space(mesh)
    
    print(f"  Mesh: {mesh.num_elements} elements, {fe_space.num_dofs} DOFs")
    
    # =======================================================================
    # 2. Time-Dependent Transition Rates
    # =======================================================================
    print("\n" + "-"*70)
    print("2. TIME-DEPENDENT TRANSITION RATES")
    print("-"*70)
    
    lambda_dict = {
        (0, 1): decay_rate_12,  # Time-dependent
        (1, 0): decay_rate_21,  # Constant
    }
    trans_rates = TimeDependentTransitionRates(2, lambda_dict)
    
    print(f"  λ_12(t): time-dependent (decaying)")
    print(f"  λ_21(t): constant")
    print(f"\n  At t=0: λ_12(0)={decay_rate_12(0):.4f}, λ_21(0)={decay_rate_21(0):.4f}")
    print(f"  At t=1: λ_12(1)={decay_rate_12(1):.4f}, λ_21(1)={decay_rate_21(1):.4f}")
    print(f"  At t=2: λ_12(2)={decay_rate_12(2):.4f}, λ_21(2)={decay_rate_21(2):.4f}")
    
    # =======================================================================
    # 3. Define Kernels and Initial Conditions
    # =======================================================================
    def gaussian_kernel(dx, dy):
        r_sq = dx**2 + dy**2
        return np.exp(-r_sq / (2 * LENGTHSCALE**2)) / (2 * np.pi * LENGTHSCALE**2)
    
    def ic_f1(x, y):
        return np.exp(-((x-0.3)**2 + (y-0.3)**2) / (2*0.1**2))
    
    def ic_f2(x, y):
        return 0.0
    
    # =======================================================================
    # 4. Solve
    # =======================================================================
    print("\n" + "-"*70)
    print("3. TIME-STEPPING WITH TIME-DEPENDENT TRANSITIONS")
    print("-"*70)
    
    stepper = TimeStepper(
        fe_space,
        kernel_funcs=[gaussian_kernel, gaussian_kernel],
        initial_condition_funcs=[ic_f1, ic_f2],
        num_functions=2,
        dt=TIME_STEP,
        t_end=TIME_END,
        transition_rates=trans_rates,
        verbose=True
    )
    
    print("\nSolving...")
    stepper.solve(verbose_steps=max(1, NUM_STEPS // 10))
    
    print(f"\n✓ Integration complete at t = {stepper.get_current_time():.4f}")
    
    # =======================================================================
    # 5. Analysis
    # =======================================================================
    print("\n" + "-"*70)
    print("4. RESULTS ANALYSIS")
    print("-"*70)
    
    times = stepper.get_times()
    num_dofs = fe_space.num_dofs
    
    u_final = stepper.get_current_solution()
    f1_final = u_final[:num_dofs]
    f2_final = u_final[num_dofs:]
    
    print(f"\n  Initial state (t = 0):")
    u0 = stepper.get_solution(0)
    print(f"    f_1: ||f_1(·,·,0)||_2 = {np.linalg.norm(u0[:num_dofs]):.4e}")
    print(f"    f_2: ||f_2(·,·,0)||_2 = {np.linalg.norm(u0[num_dofs:]):.4e}")
    
    print(f"\n  Final state (t = {times[-1]:.4f}):")
    print(f"    f_1: ||f_1(·,·,T)||_2 = {np.linalg.norm(f1_final):.4e}")
    print(f"    f_2: ||f_2(·,·,T)||_2 = {np.linalg.norm(f2_final):.4e}")
    print(f"    Total mass: {np.sum(f1_final) + np.sum(f2_final):.4e}")
    
    # =======================================================================
    # 6. Visualization
    # =======================================================================
    print("\n" + "-"*70)
    print("5. VISUALIZATION")
    print("-"*70)
    
    output_dir = 'time_dependent_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: Evolution of transition rates over time
    fig, ax = plt.subplots(figsize=(10, 6))
    
    t_plot = np.linspace(0, TIME_END, 100)
    lambda_12_plot = [decay_rate_12(t) for t in t_plot]
    lambda_21_plot = [decay_rate_21(t) for t in t_plot]
    
    ax.plot(t_plot, lambda_12_plot, 'b-', label='$\\lambda_{12}(t) = 0.5e^{-t}$', linewidth=2)
    ax.plot(t_plot, lambda_21_plot, 'r-', label='$\\lambda_{21}(t) = 0.1$', linewidth=2)
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Transition Rate')
    ax.set_title('Time-Dependent Transition Rates')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'transition_rates.png')
    fig.savefig(output_path, dpi=150)
    print(f"\n  ✓ Saved: {output_path}")
    plt.close(fig)
    
    # Plot 2: Solution evolution at center point
    fig, ax = plt.subplots(figsize=(10, 6))
    
    mesh = fe_space.mesh
    vertices = mesh.vertices
    distances = np.sqrt((vertices[:, 0] - 0.5)**2 + (vertices[:, 1] - 0.5)**2)
    point_idx = np.argmin(distances)
    
    f1_series = []
    f2_series = []
    
    for t_idx in range(len(times)):
        u = stepper.get_solution(t_idx)
        f1_series.append(u[point_idx])
        f2_series.append(u[num_dofs + point_idx])
    
    ax.plot(times, f1_series, 'b-', label='$f_1$ at center', linewidth=2)
    ax.plot(times, f2_series, 'r-', label='$f_2$ at center', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('Solution value')
    ax.set_title('Component Evolution at Center Point (0.5, 0.5)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'time_series.png')
    fig.savefig(output_path, dpi=150)
    print(f"  ✓ Saved: {output_path}")
    plt.close(fig)
    
    # Plot 3: Multi-panel analysis
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Top-left: Transition rates
    ax = axes[0, 0]
    ax.plot(t_plot, lambda_12_plot, 'b-', linewidth=2)
    ax.plot(t_plot, lambda_21_plot, 'r-', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('Rate')
    ax.set_title('Transition Rates vs Time')
    ax.grid(True, alpha=0.3)
    ax.legend(['$\\lambda_{12}(t)$', '$\\lambda_{21}(t)$'])
    
    # Top-right: Component time series
    ax = axes[0, 1]
    ax.plot(times, f1_series, 'b-', label='$f_1$', linewidth=2)
    ax.plot(times, f2_series, 'r-', label='$f_2$', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('Value at center')
    ax.set_title('Components at Center Point')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Bottom-left: Total mass
    ax = axes[1, 0]
    total_masses = []
    for i in range(len(times)):
        u = stepper.get_solution(i)
        total_masses.append(np.sum(u[:num_dofs]) + np.sum(u[num_dofs:]))
    
    ax.plot(times, total_masses, 'k-', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('Total Mass')
    ax.set_title('Mass Conservation')
    ax.grid(True, alpha=0.3)
    
    # Bottom-right: Component L2 norms
    ax = axes[1, 1]
    f1_norms = []
    f2_norms = []
    for i in range(len(times)):
        u = stepper.get_solution(i)
        f1_norms.append(np.linalg.norm(u[:num_dofs]))
        f2_norms.append(np.linalg.norm(u[num_dofs:]))
    
    ax.plot(times, f1_norms, 'b-', label='$||f_1||_2$', linewidth=2)
    ax.plot(times, f2_norms, 'r-', label='$||f_2||_2$', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('L² Norm')
    ax.set_title('Component Norms')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'summary.png')
    fig.savefig(output_path, dpi=150)
    print(f"  ✓ Saved: {output_path}")
    plt.close(fig)
    
    print("\n" + "="*70)
    print("Demo Complete!")
    print("="*70 + "\n")


# ============================================================================
# Wrapper: TimeDependentTransitionRates
# ============================================================================

class TimeDependentTransitionRates(TransitionRates):
    """
    Convenience wrapper for time-dependent transition rates.
    
    Allows specifying rates as functions of time λ_ij(t).
    """
    
    def __init__(self, num_functions, lambda_values):
        """Initialize with time-dependent rates."""
        super().__init__(num_functions, lambda_values)
    
    def __str__(self):
        """String representation."""
        lines = [f"TimeDependentTransitionRates (m={self.num_functions}):"]
        for (i, j), val in self.lambda_values.items():
            if callable(val):
                lines.append(f"  λ[{i},{j}]: callable (time-dependent)")
            else:
                lines.append(f"  λ[{i},{j}] = {val:.6e} (constant)")
        return "\n".join(lines)


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == '__main__':
    time_dependent_transition_demo()

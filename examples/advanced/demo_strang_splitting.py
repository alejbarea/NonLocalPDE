"""
Demo: Multi-component nonlocal PDE with transition rates using Strang splitting.

Demonstrates the extended model:
    ∂_t f_i = K_i ∗ (∑_k f_k) + ∑_{k≠i} λ_{ki} f_k - λ_{ik} f_i

Combines nonlocal convolution (K_i) with transition dynamics (λ_ij) solved via Strang splitting.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import matplotlib.animation as animation
from scipy.interpolate import griddata
import sys
import os

# Add project to path
sys.path.insert(0, '/home/alex/.venv/lib/python3.11/site-packages')
sys.path.insert(0, 'src')

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TransitionRates,
    TimeStepper
)


# ============================================================================
# Configuration
# ============================================================================

# Mesh and FE setup
MESH_REFINEMENT = 1  # 0 = coarse, 1 = medium, 2 = fine
MAX_AREA = 0.02 if MESH_REFINEMENT == 2 else (0.05 if MESH_REFINEMENT == 1 else 0.1)

# Time parameters
TIME_END = 1.0
TIME_STEP = 0.01
NUM_STEPS = int(np.round(TIME_END / TIME_STEP))

# Model parameters
LENGTHSCALE = 0.3  # Gaussian kernel lengthscale
LAMBDA_12 = 0.5    # Transition rate from f_1 to f_2
LAMBDA_21 = 0.1    # Transition rate from f_2 to f_1


# ============================================================================
# Helper Functions
# ============================================================================

def gaussian_kernel(dx, dy, lengthscale=LENGTHSCALE):
    """Gaussian kernel with specified lengthscale."""
    r = np.sqrt(dx**2 + dy**2)
    return np.exp(-r**2 / (2 * lengthscale**2)) / (2 * np.pi * lengthscale**2)


def initial_condition_gaussian(x, y, center_x=0.5, center_y=0.5, sigma=0.1):
    """Gaussian initial condition centered at (center_x, center_y)."""
    r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    return np.exp(-r**2 / (2 * sigma**2))


def initial_condition_zero(x, y):
    """Zero initial condition."""
    return 0.0


def plot_solution_comparison(fe_space, stepper, t_indices, title_suffix=""):
    """Create subplots comparing solutions at different times."""
    if len(t_indices) == 0:
        return
    
    num_dofs = fe_space.num_dofs
    mesh = fe_space.mesh
    vertices = mesh.vertices
    
    n_plots = len(t_indices)
    fig, axes = plt.subplots(1, n_plots, figsize=(4*n_plots, 4))
    if n_plots == 1:
        axes = [axes]
    
    for plot_idx, t_idx in enumerate(t_indices):
        u = stepper.get_solution(t_idx)
        
        # Extract first component
        f1 = u[:num_dofs]
        
        # Create scatter plot
        ax = axes[plot_idx]
        scatter = ax.scatter(vertices[:, 0], vertices[:, 1], c=f1, cmap='viridis', s=30)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.set_title(f't = {stepper.get_times()[t_idx]:.3f}')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        plt.colorbar(scatter, ax=ax)
    
    fig.suptitle(f"Solution Evolution (f_1){title_suffix}", fontsize=14)
    plt.tight_layout()
    return fig


def plot_component_time_series(stepper, num_dofs, point_x=0.5, point_y=0.5):
    """Plot time series of both components at a specific point."""
    mesh = stepper.fe_space.mesh
    vertices = mesh.vertices
    distances = np.sqrt((vertices[:, 0] - point_x)**2 + (vertices[:, 1] - point_y)**2)
    point_idx = np.argmin(distances)
    
    times = stepper.get_times()
    f1_series = []
    f2_series = []
    
    for t_idx in range(len(times)):
        u = stepper.get_solution(t_idx)
        f1_series.append(u[point_idx])
        f2_series.append(u[num_dofs + point_idx])
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, f1_series, 'b-', label='$f_1$ (component 1)', linewidth=2)
    ax.plot(times, f2_series, 'r-', label='$f_2$ (component 2)', linewidth=2)
    ax.set_xlabel('Time')
    ax.set_ylabel('Solution value')
    ax.set_title(f'Component values at point ({point_x}, {point_y})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def create_3d_animation(fe_space, stepper, component=0, output_dir=".", fps=20):
    """
    Create 3D surface animation for a specific component.
    
    Parameters
    ----------
    fe_space : P1Space
        Finite element space
    stepper : TimeStepper
        Time stepping solution object
    component : int, default 0
        Component index to visualize (0 for f_1, 1 for f_2, etc.)
    output_dir : str
        Directory to save animation files
    fps : int
        Frames per second for animation
    """
    print(f"\n  Creating 3D animation for component {component}...")
    
    mesh = fe_space.mesh
    vertices = mesh.vertices
    elements = mesh.elements
    
    times = stepper.get_times()
    num_dofs = fe_space.num_dofs
    num_steps = len(times)
    
    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare regular grid for smooth interpolation
    x_min, x_max = vertices[:, 0].min(), vertices[:, 0].max()
    y_min, y_max = vertices[:, 1].min(), vertices[:, 1].max()
    grid_x = np.linspace(x_min, x_max, 50)
    grid_y = np.linspace(y_min, y_max, 50)
    grid_X, grid_Y = np.meshgrid(grid_x, grid_y)
    
    # Precompute interpolated data for all time steps
    print(f"    Pre-interpolating {num_steps} time steps...")
    interpolated_data = []
    vmin, vmax = np.inf, -np.inf
    
    for t_idx in range(num_steps):
        u = stepper.get_solution(t_idx)
        u_comp = u[component * num_dofs:(component + 1) * num_dofs]
        
        # Interpolate onto regular grid
        grid_values = griddata(vertices, u_comp, (grid_X, grid_Y), method='linear')
        interpolated_data.append(grid_values)
        
        # Track min/max for consistent coloring
        valid = ~np.isnan(grid_values)
        if valid.any():
            vmin = min(vmin, np.nanmin(grid_values))
            vmax = max(vmax, np.nanmax(grid_values))
    
    vmin = max(vmin, -1e10)  # Avoid inf
    vmax = min(vmax, 1e10)
    
    # Create figure and store reference to all surfaces
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Initialize the plot with first frame
    grid_z = interpolated_data[0]
    surf = ax.plot_surface(
        grid_X, grid_Y, grid_z,
        cmap='viridis',
        vmin=vmin, vmax=vmax,
        antialiased=True,
        alpha=0.9
    )
    
    # Add colorbar once (outside animation loop)
    cbar = plt.colorbar(surf, ax=ax, shrink=0.5, pad=0.1)
    
    # Set fixed axis properties
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    z_lim = max(abs(vmin), abs(vmax)) * 1.1  # Add some padding
    ax.set_zlim(-z_lim, z_lim)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel(f'$f_{component+1}$')
    ax.view_init(elev=25, azim=45)
    
    # Animation update function
    def update_frame(frame):
        # Remove old surface
        ax.clear()
        
        grid_z = interpolated_data[frame]
        
        # Plot new surface
        surf = ax.plot_surface(
            grid_X, grid_Y, grid_z,
            cmap='viridis',
            vmin=vmin, vmax=vmax,
            antialiased=True,
            alpha=0.9
        )
        
        # Re-set fixed axes (they get reset by clear())
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(-z_lim, z_lim)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel(f'$f_{component+1}$')
        ax.set_title(f'Solution evolution (t = {times[frame]:.3f})')
        ax.view_init(elev=25, azim=45)
        
        return [surf]
    
    # Create animation
    anim = animation.FuncAnimation(
        fig, update_frame, frames=num_steps,
        interval=1000//fps, blit=False, repeat=True
    )
    
    # Try to save as MP4 first, fallback to GIF
    output_mp4 = os.path.join(output_dir, f'evolution_f{component+1}.mp4')
    output_gif = os.path.join(output_dir, f'evolution_f{component+1}.gif')
    
    try:
        print(f"    Saving MP4: {output_mp4}")
        anim.save(output_mp4, writer='ffmpeg', fps=fps, dpi=100)
        print(f"    ✓ Saved: {output_mp4}")
        plt.close(fig)
        return output_mp4
    except Exception as e:
        print(f"    MP4 save failed ({e}), trying GIF...")
        plt.close(fig)
        
        # Create new figure for GIF (can't reuse after MP4 attempt)
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Initialize the plot with first frame
        grid_z = interpolated_data[0]
        surf = ax.plot_surface(
            grid_X, grid_Y, grid_z,
            cmap='viridis',
            vmin=vmin, vmax=vmax,
            antialiased=True,
            alpha=0.9
        )
        
        cbar = plt.colorbar(surf, ax=ax, shrink=0.5, pad=0.1)
        
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(-z_lim, z_lim)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel(f'$f_{component+1}$')
        ax.view_init(elev=25, azim=45)
        
        anim = animation.FuncAnimation(
            fig, update_frame, frames=num_steps,
            interval=1000//fps, blit=False, repeat=True
        )
        
        try:
            print(f"    Saving GIF: {output_gif}")
            anim.save(output_gif, writer='pillow', fps=fps)
            print(f"    ✓ Saved: {output_gif}")
            plt.close(fig)
            return output_gif
        except Exception as e2:
            print(f"    GIF save also failed: {e2}")
            plt.close(fig)
            return None


# ============================================================================
# Main Demo
# ============================================================================

def main():
    """Run the multi-component Strang splitting demo."""
    print("\n" + "="*70)
    print("Multi-Component Nonlocal PDE with Transition Rates")
    print("="*70)
    print(f"\nModel: ∂_t f_i = K_i ∗ (∑_k f_k) + ∑_{{k≠i}} λ_{{ki}} f_k - λ_{{ik}} f_i")
    print(f"\nTransition rates:")
    print(f"  λ_12 = {LAMBDA_12} (f_1 → f_2)")
    print(f"  λ_21 = {LAMBDA_21} (f_2 → f_1)")
    print(f"  Kernel: Gaussian with lengthscale σ = {LENGTHSCALE}")
    print(f"\nTime integration:")
    print(f"  T_end = {TIME_END}, Δt = {TIME_STEP}, Steps = {NUM_STEPS}")
    print(f"  Scheme: Strang splitting (O(Δt³) accurate)")
    
    # =======================================================================
    # 1. Mesh and FE Space Setup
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
    # 2. Transition Rates Setup
    # =======================================================================
    print("\n" + "-"*70)
    print("2. TRANSITION RATES")
    print("-"*70)
    
    lambda_dict = {(0, 1): LAMBDA_12, (1, 0): LAMBDA_21}
    trans_rates = TransitionRates(2, lambda_dict)
    print(f"  TransitionRates(m=2): {trans_rates}")
    
    T_matrix = trans_rates.get_transition_matrix()
    print(f"\n  Transition matrix Λ:")
    print(f"    {T_matrix[0, 0]:7.3f}  {T_matrix[0, 1]:7.3f}")
    print(f"    {T_matrix[1, 0]:7.3f}  {T_matrix[1, 1]:7.3f}")
    
    # =======================================================================
    # 3. Solve with Strang Splitting
    # =======================================================================
    print("\n" + "-"*70)
    print("3. TIME-STEPPING WITH STRANG SPLITTING")
    print("-"*70)
    
    stepper = TimeStepper(
        fe_space,
        kernel_funcs=[gaussian_kernel, gaussian_kernel],
        dt=TIME_STEP,
        t_end=TIME_END,
        initial_condition_funcs=[
            lambda x, y: initial_condition_gaussian(x, y, center_x=0.3, center_y=0.3),
            initial_condition_zero
        ],
        transition_rates=trans_rates,
        verbose=True
    )
    
    print("\nSolving...")
    stepper.solve(verbose_steps=max(1, NUM_STEPS // 10))
    
    print(f"\n✓ Integration complete at t = {stepper.get_current_time():.4f}")
    
    # =======================================================================
    # 4. Analysis and Visualization
    # =======================================================================
    print("\n" + "-"*70)
    print("4. RESULTS ANALYSIS")
    print("-"*70)
    
    times = stepper.get_times()
    num_dofs = fe_space.num_dofs
    
    # Extract final solutions
    u_final = stepper.get_current_solution()
    f1_final = u_final[:num_dofs]
    f2_final = u_final[num_dofs:]
    
    print(f"\n  Final state (t = {times[-1]:.4f}):")
    print(f"    f_1: min = {np.min(f1_final):.4e}, max = {np.max(f1_final):.4e}, mean = {np.mean(f1_final):.4e}")
    print(f"    f_2: min = {np.min(f2_final):.4e}, max = {np.max(f2_final):.4e}, mean = {np.mean(f2_final):.4e}")
    print(f"    ∫f_1 + ∫f_2 = {np.sum(f1_final) + np.sum(f2_final):.4e}")
    
    # =======================================================================
    # 5. Visualization
    # =======================================================================
    print("\n" + "-"*70)
    print("5. VISUALIZATION")
    print("-"*70)
    
    # Create output directory
    output_dir = 'strang_splitting_output'
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot solution at key times
    t_key_indices = [0, NUM_STEPS // 4, NUM_STEPS // 2, 3 * NUM_STEPS // 4, NUM_STEPS]
    t_key_indices = [min(i, len(times)-1) for i in t_key_indices]
    
    fig1 = plot_solution_comparison(fe_space, stepper, t_key_indices, " (Initial to Final)")
    output_path = os.path.join(output_dir, 'solution_evolution.png')
    fig1.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✓ Saved: {output_path}")
    plt.close(fig1)
    
    # Create 3D animations for both components
    for comp in range(2):
        create_3d_animation(fe_space, stepper, component=comp, output_dir=output_dir, fps=20)
    
    # Plot component time series
    fig2 = plot_component_time_series(stepper, num_dofs, point_x=0.5, point_y=0.5)
    output_path = os.path.join(output_dir, 'time_series.png')
    fig2.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n  ✓ Saved: {output_path}")
    plt.close(fig2)
    
    # Summary plot
    fig3, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Total mass
    total_masses = []
    for i in range(len(times)):
        u = stepper.get_solution(i)
        total_masses.append(np.sum(u[:num_dofs]) + np.sum(u[num_dofs:]))
    
    axes[0].plot(times, total_masses, 'k-', linewidth=2)
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Total mass')
    axes[0].set_title('Conservation of total mass')
    axes[0].grid(True, alpha=0.3)
    
    # Right: Component means
    f1_means = []
    f2_means = []
    for i in range(len(times)):
        u = stepper.get_solution(i)
        f1_means.append(np.mean(u[:num_dofs]))
        f2_means.append(np.mean(u[num_dofs:]))
    
    axes[1].plot(times, f1_means, 'b-', label='$\\bar{f}_1$', linewidth=2)
    axes[1].plot(times, f2_means, 'r-', label='$\\bar{f}_2$', linewidth=2)
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Mean value')
    axes[1].set_title('Component means vs time')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'summary.png')
    fig3.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    plt.close(fig3)
    
    print("\n" + "="*70)
    print("Demo complete!")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()

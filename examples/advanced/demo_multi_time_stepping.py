"""
Demo: Multi-function nonlocal PDE system solver.

Demonstrates the coupled system:
    ∂_t f_i = K_i ∗ (∑_k f_k)  for i = 1, 2

where f_1 and f_2 are two coupled functions, each with its own kernel K_i.

Each function's evolution depends on a weighted convolution of the SUM of all functions,
showing how different kernels create different dynamics despite coupled forcing.

Output visualizations:
- snapshots_multi.png: 5 time slices for both functions
- evolution_f1.mp4, evolution_f2.mp4: 3D surface animations for each component
- spacetime_multi.png: Time series comparison at center point
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

from src.nonlocalpde.fe import generate_mesh, TriangleMesh, P1Space
from src.nonlocalpde.time_stepping import TimeStepper


# ============================================================================
# Configuration (edit these to customize)
# ============================================================================

TIME_END = 1.0          # Final time T
TIME_STEP = 0.02        # Δt (50 steps total)
MESH_REFINEMENT = 1     # 0=coarse (sparse), 1=medium, 2=fine (dense)

# Control which visualizations to generate
GENERATE_SNAPSHOTS = True
GENERATE_ANIMATIONS = True
GENERATE_SPACETIME = True

# ============================================================================
# Kernel Functions (define for each component)
# ============================================================================

def kernel_1(dx, dy, lengthscale1=0.25):
    """Kernel K_1: Gaussian with smaller lengthscale (sharper, more localized)."""
    r2 = dx**2 + dy**2
    scale = lengthscale1
    return np.exp(-r2 / (2 * scale**2)) / (2 * np.pi * scale**2)


def kernel_2(dx, dy, lengthscale2=0.4):
    """Kernel K_2: Gaussian with larger lengthscale (broader, more spread out)."""
    r2 = dx**2 + dy**2
    scale = lengthscale2
    return np.exp(-r2 / (2 * scale**2)) / (2 * np.pi * scale**2)


# ============================================================================
# Initial Condition Functions (one for each component)
# ============================================================================

def initial_condition_f1(x, y, center_x=0.3, center_y=0.3, sigma=0.08):
    """Initial condition for f_1: Gaussian centered at (0.3, 0.3)."""
    r_sq = (x - center_x)**2 + (y - center_y)**2
    return np.exp(-r_sq / (2 * sigma**2))


def initial_condition_f2(x, y, center_x=0.7, center_y=0.7, sigma=0.08):
    """Initial condition for f_2: Gaussian centered at (0.7, 0.7)."""
    r_sq = (x - center_x)**2 + (y - center_y)**2
    return np.exp(-r_sq / (2 * sigma**2))


# ============================================================================
# Generate Mesh and Finite Element Space
# ============================================================================

print("\n" + "="*70)
print("MULTI-FUNCTION NONLOCAL PDE SYSTEM DEMO")
print("="*70)
print("\nGenerating mesh...")

# Define domain boundary
boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]

# Mesh resolution based on MESH_REFINEMENT
max_areas = [0.05, 0.02, 0.01]
max_area = max_areas[MESH_REFINEMENT]

tri_output = generate_mesh(boundary_points, max_area=max_area)
mesh = TriangleMesh(tri_output)
fe_space = P1Space(mesh)

print(f"Mesh: {mesh.num_nodes} vertices, {mesh.num_elements} elements")
print(f"FE space: {fe_space.num_dofs} DOFs")


# ============================================================================
# Setup Output Directory
# ============================================================================

output_dir = Path("examples/multi_time_stepping_output")
output_dir.mkdir(parents=True, exist_ok=True)
print(f"\nOutput directory: {output_dir}")


# ============================================================================
# Create and Solve Multi-Function System
# ============================================================================

print("\n" + "="*70)
print("CREATING MULTI-FUNCTION TIME STEPPER")
print("="*70)

stepper = TimeStepper(
    fe_space=fe_space,
    kernel_funcs=[kernel_1, kernel_2],                           # Two kernels
    initial_condition_funcs=[initial_condition_f1, initial_condition_f2],  # Two ICs
    dt=TIME_STEP,
    t_end=TIME_END,
    num_functions=2,                                             # Coupled system: f_1, f_2
    verbose=True
)

print("\n" + "="*70)
print("SOLVING SYSTEM")
print("="*70)

stepper.solve(verbose_steps=5)

print("\nExtraction test: Getting f_1 at t=0.5 and f_2 at center point...")
f1_mid = stepper.get_solution_k_at_time(t_target=0.5, k=0)
if f1_mid is not None:
    print(f"  f_1(·,·, t≈0.5): ||f_1|| = {np.linalg.norm(f1_mid):.4e}")

f2_center = stepper.get_solution_at_point(x=0.5, y=0.5, k=1)
print(f"  f_2 at (0.5,0.5) over time: shape {f2_center.shape}, "
      f"range [{np.min(f2_center):.4e}, {np.max(f2_center):.4e}]")


# ============================================================================
# 1. SNAPSHOTS VISUALIZATION (5 time slices)
# ============================================================================

if GENERATE_SNAPSHOTS:
    print("\nGenerating snapshots visualization...")
    
    times = stepper.get_times()
    snapshot_times = [0.0, 0.25*TIME_END, 0.5*TIME_END, 0.75*TIME_END, TIME_END]
    snapshot_indices = []
    
    for t_snap in snapshot_times:
        idx = np.argmin(np.abs(times - t_snap))
        snapshot_indices.append(idx)
    
    # Get mesh data for plotting
    vertices = mesh.vertices
    elements = mesh.elements
    
    # Create figure with subplots: 2 rows (f_1, f_2), 5 columns (time slices)
    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(2, 5, figure=fig, hspace=0.3, wspace=0.3)
    
    for row, k in enumerate([0, 1]):  # Functions f_1 and f_2
        # Get global min/max for consistent color scaling across all times
        all_solutions_k = [stepper.get_solution_k(idx, k) for idx in snapshot_indices]
        vmin = min(np.min(u) for u in all_solutions_k)
        vmax = max(np.max(u) for u in all_solutions_k)
        
        for col, idx in enumerate(snapshot_indices):
            ax = fig.add_subplot(gs[row, col])
            
            # Get solution for this function and time
            u_k = stepper.get_solution_k(idx, k)
            t_val = times[idx]
            
            # Triangulation plot
            tripcolor = ax.tripcolor(vertices[:, 0], vertices[:, 1], elements, 
                                     u_k, cmap='RdBu_r', vmin=vmin, vmax=vmax,
                                     edgecolors='k', linewidth=0.3, alpha=0.8)
            
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect('equal')
            ax.set_title(f'f_{k+1}(x,y,t={t_val:.2f})', fontsize=10, fontweight='bold')
            ax.set_xlabel('x', fontsize=9)
            if col == 0:
                ax.set_ylabel('y', fontsize=9)
            
            # Colorbar on rightmost column
            if col == 4:
                cbar = plt.colorbar(tripcolor, ax=ax, pad=0.1, fraction=0.046)
                cbar.set_label(f'f_{k+1}', fontsize=9)
    
    fig.suptitle('Multi-Function System: Snapshots at 5 Time Points', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    snapshots_file = output_dir / "snapshots_multi.png"
    plt.savefig(snapshots_file, dpi=100, bbox_inches='tight')
    print(f"  Saved: {snapshots_file}")
    plt.close()


# ============================================================================
# 2. 3D ANIMATION (surface evolution over time)
# ============================================================================

if GENERATE_ANIMATIONS:
    print("\nGenerating 3D surface animations...")
    
    times = stepper.get_times()
    all_solutions_f1 = stepper.get_all_solutions_k(k=0)
    all_solutions_f2 = stepper.get_all_solutions_k(k=1)
    
    vertices = mesh.vertices
    elements = mesh.elements
    
    # Create regular grid for smooth interpolation
    x_grid = np.linspace(0, 1, 50)
    y_grid = np.linspace(0, 1, 50)
    X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
    
    # Interpolation helper function
    from scipy.interpolate import griddata
    
    for component_idx, all_solutions, kernel_name in [
        (0, all_solutions_f1, "f_1 (K_1: sharp, λ=0.25)"),
        (1, all_solutions_f2, "f_2 (K_2: broad, λ=0.4)")
    ]:
        print(f"  Creating animation for {kernel_name}...")
        
        # Create animation figure
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Pre-compute all interpolated surfaces
        Z_grid_all = []
        for u in all_solutions:
            Z_grid = griddata((vertices[:, 0], vertices[:, 1]), u, 
                            (X_grid, Y_grid), method='cubic', fill_value=0.0)
            Z_grid_all.append(Z_grid)
        
        # Find global z limits for consistent scaling
        z_min = min(np.nanmin(Z) for Z in Z_grid_all)
        z_max = max(np.nanmax(Z) for Z in Z_grid_all)
        z_min = max(z_min, z_max - 5*(z_max - z_min))  # Focus on upper part
        
        # Animation function
        def update_frame(frame_idx):
            ax.clear()
            
            Z_grid = Z_grid_all[frame_idx]
            
            surf = ax.plot_surface(X_grid, Y_grid, Z_grid, cmap='viridis',
                                 vmin=z_min, vmax=z_max, alpha=0.9,
                                 edgecolor='none', antialiased=True)
            
            ax.set_xlabel('x', fontsize=10)
            ax.set_ylabel('y', fontsize=10)
            ax.set_zlabel(f'{kernel_name}', fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_zlim(z_min, z_max)
            ax.view_init(elev=25, azim=45)
            
            t_val = times[frame_idx]
            ax.set_title(f'{kernel_name} at t={t_val:.4f}', fontsize=12, fontweight='bold')
            
            return [surf]
        
        # Create animation (every other frame for speed)
        anim = animation.FuncAnimation(fig, update_frame, frames=range(0, len(times), 2),
                                      repeat=True, blit=False, interval=100)
        
        # Try to save as MP4 first, fall back to GIF
        anim_file_mp4 = output_dir / f"evolution_f{component_idx+1}.mp4"
        anim_file_gif = output_dir / f"evolution_f{component_idx+1}.gif"
        
        try:
            # Try MP4 with ffmpeg
            anim.save(str(anim_file_mp4), writer='ffmpeg', dpi=80, fps=10)
            print(f"    Saved: {anim_file_mp4}")
        except Exception as e:
            print(f"    MP4 failed ({type(e).__name__}), trying GIF...")
            try:
                # Fallback to GIF with pillow
                anim.save(str(anim_file_gif), writer='pillow', dpi=80, fps=10)
                print(f"    Saved: {anim_file_gif}")
            except Exception as e2:
                print(f"    GIF also failed: {e2}")
        
        plt.close()


# ============================================================================
# 3. SPACE-TIME HEATMAP AND TIME SERIES
# ============================================================================

if GENERATE_SPACETIME:
    print("\nGenerating space-time heatmap and time series...")
    
    times = stepper.get_times()
    
    # Time series at center point (0.5, 0.5)
    ts_f1 = stepper.get_solution_at_point(0.5, 0.5, k=0)
    ts_f2 = stepper.get_solution_at_point(0.5, 0.5, k=1)
    
    # All solutions as 2D arrays (time x space)
    all_solutions_f1_2d = [stepper.get_solution_k(i, 0) for i in range(len(times))]
    all_solutions_f2_2d = [stepper.get_solution_k(i, 1) for i in range(len(times))]
    
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3)
    
    # Row 0: Time series at (0.5, 0.5)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(times, ts_f1, 'b-', linewidth=2, label='f_1(0.5, 0.5, t)')
    ax.plot(times, ts_f2, 'r-', linewidth=2, label='f_2(0.5, 0.5, t)')
    ax.set_xlabel('Time t', fontsize=11)
    ax.set_ylabel('Solution value', fontsize=11)
    ax.set_title('Time Series at Center Point (0.5, 0.5) - Coupling Effect', 
                fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # Row 1: Spatial-temporal evolution for f_1 (vertices vs time)
    ax = fig.add_subplot(gs[1, 0])
    data_f1 = np.array(all_solutions_f1_2d).T  # Shape: (num_dofs, num_times)
    im1 = ax.imshow(data_f1, aspect='auto', cmap='RdBu_r', origin='lower')
    ax.set_xlabel('Time step', fontsize=10)
    ax.set_ylabel('Vertex index', fontsize=10)
    ax.set_title('f_1: Spatial-Temporal Evolution', fontsize=11, fontweight='bold')
    cbar1 = plt.colorbar(im1, ax=ax)
    cbar1.set_label('f_1', fontsize=9)
    
    # Row 1: Spatial-temporal evolution for f_2 (vertices vs time)
    ax = fig.add_subplot(gs[1, 1])
    data_f2 = np.array(all_solutions_f2_2d).T  # Shape: (num_dofs, num_times)
    im2 = ax.imshow(data_f2, aspect='auto', cmap='RdBu_r', origin='lower')
    ax.set_xlabel('Time step', fontsize=10)
    ax.set_ylabel('Vertex index', fontsize=10)
    ax.set_title('f_2: Spatial-Temporal Evolution', fontsize=11, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=ax)
    cbar2.set_label('f_2', fontsize=9)
    
    # Row 2: Compare norms over time
    ax = fig.add_subplot(gs[2, :])
    norms_f1 = [np.linalg.norm(stepper.get_solution_k(i, 0)) for i in range(len(times))]
    norms_f2 = [np.linalg.norm(stepper.get_solution_k(i, 1)) for i in range(len(times))]
    
    ax.plot(times, norms_f1, 'b-', marker='o', markersize=4, linewidth=2, label='||f_1||_2')
    ax.plot(times, norms_f2, 'r-', marker='s', markersize=4, linewidth=2, label='||f_2||_2')
    ax.set_xlabel('Time t', fontsize=11)
    ax.set_ylabel('L² norm', fontsize=11)
    ax.set_title('Solution Norms Over Time', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    fig.suptitle(f'Multi-Function System Analysis (T={TIME_END}, m=2 components)', 
                fontsize=14, fontweight='bold')
    
    spacetime_file = output_dir / "spacetime_multi.png"
    plt.savefig(spacetime_file, dpi=100, bbox_inches='tight')
    print(f"  Saved: {spacetime_file}")
    plt.close()


# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*70)
print("DEMO COMPLETED SUCCESSFULLY")
print("="*70)
print(f"\nSystem Statistics:")
print(f"  Functions: {stepper.num_functions}")
print(f"  DOFs per function: {stepper.num_dofs}")
print(f"  Total DOFs: {stepper.block_num_dofs}")
print(f"  Time steps: {len(times) - 1}")
print(f"  Final time: {stepper.get_current_time():.6f}")

print(f"\nOutput files generated in: {output_dir}")
print(f"  - snapshots_multi.png: 5 time slices for both functions")
print(f"  - evolution_f1.mp4/gif: 3D surface animation for f_1")
print(f"  - evolution_f2.mp4/gif: 3D surface animation for f_2")
print(f"  - spacetime_multi.png: Time series and spatial-temporal evolution")
print("\nTo view the animations, open the .mp4 or .gif files directly.")

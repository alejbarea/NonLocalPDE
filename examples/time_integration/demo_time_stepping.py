"""
Demo: Time-Dependent Nonlocal PDE Solver with Backward Euler

This script demonstrates time-stepping for the nonlocal PDE:
    ∂_t u = kernel ∗ u
    
where ∗ denotes convolution with the kernel.

The solution uses:
1. Spatial discretization: P1 finite elements on triangular mesh
2. Temporal integration: Implicit Backward Euler (unconditionally stable)
3. Semi-discrete form: M u_t = A u, solved as (M - Δt A) u^{n+1} = M u^n

Visualizations:
- Snapshots: 5 time slices showing mesh and solution evolution
- Animation: MP4 video of solution field over time
- Space-time heatmap: Evolution of solution at fixed evaluation point
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.tri import Triangulation
from scipy.interpolate import griddata

# Import FE framework
from src.nonlocalpde.fe import generate_mesh, TriangleMesh, P1Space
from src.nonlocalpde.time_stepping import TimeStepper

# ============================================================================
# CONFIGURATION: Customize kernel, initial condition, and time parameters here
# ============================================================================

def gaussian_kernel(dx, dy, lengthscale=0.3):
    """
    Gaussian kernel: K(dx, dy) = exp(-r²/lengthscale²) / (π·lengthscale²)
    
    This gives smoothing/diffusion-like behavior.
    """
    r_sq = dx**2 + dy**2
    return np.exp(-r_sq / (lengthscale**2)) / (np.pi * lengthscale**2)


def initial_condition_gaussian(x, y, center_x=0.5, center_y=0.5, sigma=0.1):
    """
    Gaussian pulse initial condition centered at (center_x, center_y).
    """
    r_sq = (x - center_x)**2 + (y - center_y)**2
    return np.exp(-r_sq / (2 * sigma**2))


# TIME PARAMETERS
TIME_END = 1.0          # Final time T
TIME_STEP = 0.01        # Time step Δt
NUM_STEPS = int(np.round(TIME_END / TIME_STEP))

# MESH PARAMETERS
MESH_REFINEMENT = 1     # 0=coarse, 1=medium, 2=fine

# SNAPSHOT TIMES (for visualization)
SNAPSHOT_TIMES = [0.0, 0.25*TIME_END, 0.5*TIME_END, 0.75*TIME_END, TIME_END]

# OUTPUT DIRECTORY
OUTPUT_DIR = "examples/time_stepping_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# MESH AND FE SPACE SETUP
# ============================================================================

def create_mesh(refinement_level=1):
    """Create triangular mesh of unit square with refinement."""
    boundary_points = [
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0]
    ]
    max_area = 0.05 / (2 ** refinement_level)
    tri_output = generate_mesh(boundary_points, max_area=max_area)
    return TriangleMesh(tri_output)


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_mesh(mesh, ax, title="Mesh"):
    """Plot triangular mesh."""
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11, fontweight='bold')
    
    vertices = mesh.vertices
    elements = mesh.elements
    
    # Draw triangles
    for elem in elements:
        triangle = vertices[elem]
        triangle = np.vstack([triangle, triangle[0]])  # Close triangle
        ax.plot(triangle[:, 0], triangle[:, 1], 'k-', linewidth=0.5)
    
    # Draw vertices
    ax.scatter(vertices[:, 0], vertices[:, 1], c='blue', s=10, zorder=5)
    
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('x')
    ax.set_ylabel('y')


def plot_solution(mesh, u, ax, title="Solution", vmin=None, vmax=None):
    """Plot solution as color field on triangular mesh."""
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=11, fontweight='bold')
    
    vertices = mesh.vertices
    elements = mesh.elements
    
    triangulation = Triangulation(vertices[:, 0], vertices[:, 1], elements)
    
    if vmin is None:
        vmin = np.min(u)
    if vmax is None:
        vmax = np.max(u)
    
    cf = ax.tripcolor(triangulation, u, cmap='RdYlBu_r', shading='flat',
                      edgecolors='black', linewidth=0.3,
                      vmin=vmin, vmax=vmax)
    
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    cbar = plt.colorbar(cf, ax=ax, label='u', fraction=0.046, pad=0.04)
    return cf


def create_snapshots_figure(mesh, times, solutions, output_path):
    """
    Create figure with 5 time slices showing solution evolution.
    
    Layout: 5 subplots in a row, each showing solution at different time.
    """
    fig, axes = plt.subplots(1, len(times), figsize=(16, 4))
    
    # Get global min/max for consistent color scaling
    all_solutions = np.hstack([u for u in solutions])
    global_min, global_max = np.min(all_solutions), np.max(all_solutions)
    
    for idx, (t, u) in enumerate(zip(times, solutions)):
        plot_solution(mesh, u, axes[idx], title=f"t = {t:.3f}", 
                      vmin=global_min, vmax=global_max)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved snapshots: {output_path}")
    plt.close()


def create_animation(mesh, all_times, all_solutions, output_path_mp4, fps=10):
    """
    Create 3D surface animation of solution evolution and save as MP4.
    
    Shows the solution as a 3D surface where:
    - x, y axes: spatial domain [0, 1]
    - z axis (height): solution value u(x, y, t)
    - Surface updates smoothly over time
    
    Parameters
    ----------
    mesh : TriangleMesh
        Triangular mesh
    all_times : list
        All time values
    all_solutions : list
        All solution vectors
    output_path_mp4 : str
        Output MP4 file path
    fps : int
        Frames per second
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Get global min/max for consistent z-axis scaling
    all_u_array = np.hstack([u for u in all_solutions])
    u_min, u_max = np.min(all_u_array), np.max(all_u_array)
    
    vertices = mesh.vertices
    
    # Create regular grid for interpolation
    x_mesh = np.linspace(0, 1, 50)
    y_mesh = np.linspace(0, 1, 50)
    X, Y = np.meshgrid(x_mesh, y_mesh)
    
    # Pre-compute interpolated grids for all times
    all_Z = []
    for u in all_solutions:
        # Interpolate scattered solution values onto regular grid
        Z = griddata(vertices, u, (X, Y), method='linear')
        # Handle NaN values at boundaries
        Z = np.nan_to_num(Z, nan=0.0)
        all_Z.append(Z)
    
    # Set fixed axis limits (before animation starts)
    z_margin = 0.1 * (u_max - u_min)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(u_min - z_margin, u_max + z_margin)
    
    ax.set_xlabel('x', fontsize=10)
    ax.set_ylabel('y', fontsize=10)
    ax.set_zlabel('u(x, y, t)', fontsize=10)
    
    # Set viewing angle for good visualization
    ax.view_init(elev=25, azim=45)
    
    def update_frame(frame_idx):
        """Update surface plot for new frame."""
        ax.clear()
        
        t = all_times[frame_idx]
        Z = all_Z[frame_idx]
        
        # Plot new surface
        surf = ax.plot_surface(X, Y, Z, cmap='RdYlBu_r', 
                               vmin=u_min, vmax=u_max,
                               edgecolor='none', antialiased=True, alpha=0.9)
        
        # Reset axes properties (must do this after clear)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(u_min - z_margin, u_max + z_margin)
        
        ax.set_xlabel('x', fontsize=10)
        ax.set_ylabel('y', fontsize=10)
        ax.set_zlabel('u(x, y, t)', fontsize=10)
        ax.set_title(f'Solution Evolution: t = {t:.4f}', 
                     fontsize=12, fontweight='bold')
        
        # Maintain viewing angle
        ax.view_init(elev=25, azim=45)
        
        return [surf]
    
    ax.set_title(f'Solution Evolution: t = {all_times[0]:.4f}', 
                 fontsize=12, fontweight='bold')
    
    anim = animation.FuncAnimation(fig, update_frame, frames=len(all_times),
                                   interval=1000//fps, blit=False, repeat=True)
    
    # Save as MP4
    try:
        Writer = animation.writers['ffmpeg']
        writer = Writer(fps=fps, metadata=dict(artist='NonlocalPDE'), bitrate=1800)
        anim.save(output_path_mp4, writer=writer)
        print(f"  ✓ Saved 3D animation: {output_path_mp4}")
    except Exception as e:
        print(f"  ✗ Could not save MP4 (FFmpeg unavailable): {e}")
        # Fallback: save as GIF
        try:
            gif_path = output_path_mp4.replace('.mp4', '.gif')
            anim.save(gif_path, writer='pillow', fps=fps)
            print(f"  ✓ Saved 3D animation (GIF fallback): {gif_path}")
        except Exception as e2:
            print(f"  ✗ Could not save GIF either: {e2}")
    
    plt.close()


def create_spacetime_heatmap(mesh, all_times, all_solutions, 
                              eval_point=(0.5, 0.5), output_path=None):
    """
    Create space-time heatmap showing solution evolution at fixed point.
    
    Shows u(x, y, t) as a 2D heatmap with spatial coordinates on x-axis,
    time on y-axis, and solution value as color.
    
    Parameters
    ----------
    mesh : TriangleMesh
        Triangular mesh
    all_times : ndarray
        Time array
    all_solutions : list
        Solution list
    eval_point : tuple
        Point (x, y) at which to trace solution over time
    output_path : str, optional
        Path to save figure
    """
    # Get solution at evaluation point over all times
    vertices = mesh.vertices
    eval_x, eval_y = eval_point
    
    # Find nearest mesh vertex to evaluation point
    distances = np.sqrt((vertices[:, 0] - eval_x)**2 + (vertices[:, 1] - eval_y)**2)
    vertex_idx = np.argmin(distances)
    nearest_vertex = vertices[vertex_idx]
    
    # Extract time series at this point
    u_series = np.array([u[vertex_idx] for u in all_solutions])
    
    # Create heatmap: rows = time, cols = solution values
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Time series at evaluation point
    ax1.plot(all_times, u_series, 'b-', linewidth=2)
    ax1.fill_between(all_times, u_series, alpha=0.3)
    ax1.set_xlabel('Time t', fontsize=11)
    ax1.set_ylabel('u(x, y, t)', fontsize=11)
    ax1.set_title(f'Solution at point ({nearest_vertex[0]:.3f}, {nearest_vertex[1]:.3f})',
                  fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Right: Space-time heatmap (simplified: show spatial extent vs time)
    # Create a 2D array: rows = time, cols = spatial positions
    num_vertices = len(vertices)
    spacetime_data = np.zeros((len(all_times), num_vertices))
    for t_idx, u in enumerate(all_solutions):
        spacetime_data[t_idx, :] = u
    
    # Interpolate to create smooth colormap
    im = ax2.imshow(spacetime_data, aspect='auto', cmap='RdYlBu_r',
                    origin='lower', extent=[0, 1, 0, all_times[-1]],
                    interpolation='bilinear')
    ax2.set_xlabel('Vertex index (spatial)', fontsize=11)
    ax2.set_ylabel('Time t', fontsize=11)
    ax2.set_title('Space-time evolution (vertex ordering)', fontsize=12, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax2, label='u')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved space-time heatmap: {output_path}")
    plt.close()
    
    return u_series, vertex_idx, nearest_vertex


# ============================================================================
# MAIN WORKFLOW
# ============================================================================

def main():
    print("\n" + "="*75)
    print("NONLOCAL PDE: TIME-STEPPING DEMO (∂_t u = kernel ∗ u)")
    print("="*75)
    
    # [STEP 1] Mesh generation
    print("\n[STEP 1] Generating mesh...")
    mesh = create_mesh(refinement_level=MESH_REFINEMENT)
    print(f"  Mesh: {mesh.num_elements} elements, {mesh.num_nodes} vertices")
    print(f"  Domain: [0, 1] × [0, 1]")
    
    # [STEP 2] FE space setup
    print("\n[STEP 2] Setting up P1 finite element space...")
    fe_space = P1Space(mesh)
    print(f"  DOFs: {fe_space.num_dofs}, Basis: P1 (linear)")
    
    # [STEP 3] Time parameters
    print("\n[STEP 3] Time parameters:")
    print(f"  Time interval: [0, {TIME_END}]")
    print(f"  Time step: Δt = {TIME_STEP}")
    print(f"  Total steps: {NUM_STEPS}")
    print(f"  Scheme: Backward Euler (implicit, unconditionally stable)")
    
    # [STEP 4] Initialize and solve
    print("\n[STEP 4] Initializing time-stepper...")
    stepper = TimeStepper(
        fe_space=fe_space,
        kernel_func=gaussian_kernel,
        dt=TIME_STEP,
        t_end=TIME_END,
        initial_condition_func=initial_condition_gaussian,
        quadrature_order=3,
        verbose=True
    )
    
    # [STEP 5] Time integration
    print("\n[STEP 5] Time-stepping integration...")
    stepper.solve(verbose_steps=max(1, NUM_STEPS // 10))
    
    # [STEP 6] Visualization
    print("\n[STEP 6] Creating visualizations...")
    
    all_times = stepper.get_times()
    all_solutions = stepper.get_all_solutions()
    
    # Find solutions at snapshot times
    print("  Creating snapshots...")
    snapshot_solutions = []
    for t_snap in SNAPSHOT_TIMES:
        idx = np.argmin(np.abs(all_times - t_snap))
        snapshot_solutions.append(all_solutions[idx])
    
    create_snapshots_figure(
        mesh, SNAPSHOT_TIMES, snapshot_solutions,
        os.path.join(OUTPUT_DIR, "snapshots.png")
    )
    
    # Create animation
    print("  Creating animation...")
    create_animation(
        mesh, all_times.tolist(), all_solutions,
        os.path.join(OUTPUT_DIR, "evolution.mp4"),
        fps=20
    )
    
    # Create space-time heatmap
    print("  Creating space-time heatmap...")
    create_spacetime_heatmap(
        mesh, all_times, all_solutions,
        eval_point=(0.5, 0.5),
        output_path=os.path.join(OUTPUT_DIR, "spacetime_heatmap.png")
    )
    
    # Summary statistics
    print("\n" + "="*75)
    print("SUMMARY")
    print("="*75)
    print(f"\nInitial condition: Gaussian pulse at (0.5, 0.5)")
    print(f"Kernel: Gaussian (lengthscale=0.3)")
    print(f"\nMesh: {mesh.num_elements} elements, {mesh.num_nodes} vertices")
    print(f"FE space: {fe_space.num_dofs} DOFs (P1)")
    print(f"\nTime integration:")
    print(f"  Final time: t = {all_times[-1]:.6f}")
    print(f"  Total steps: {len(all_times) - 1}")
    print(f"  Time per step: {TIME_STEP:.4e}")
    
    print(f"\nSolution statistics:")
    u_final = all_solutions[-1]
    print(f"  ||u(0)||₂ = {np.linalg.norm(all_solutions[0]):.6e}")
    print(f"  ||u(T)||₂ = {np.linalg.norm(u_final):.6e}")
    print(f"  u(T) ∈ [{np.min(u_final):.6e}, {np.max(u_final):.6e}]")
    
    print(f"\nOutput files saved to: {OUTPUT_DIR}/")
    print(f"  - snapshots.png")
    print(f"  - evolution.mp4 (or .gif)")
    print(f"  - spacetime_heatmap.png")
    
    print("\n" + "="*75)
    print("Demo completed successfully!")
    print("="*75 + "\n")


if __name__ == "__main__":
    main()

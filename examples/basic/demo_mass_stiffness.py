"""
Demo: Mass Matrix and Stiffness Matrix Assembly with Visualization

This script demonstrates:
1. Mesh generation and visualization
2. Assembly of mass matrix M and convolution stiffness matrix A
3. Solving a simple stationary problem: (A + α*M) u = f
4. Visualization of mesh, elements, and solution field

Problem: Nonlocal diffusion with time-stepping kernel
    (A + α*M) u = f
    
where:
    - A is the nonlocal convolution stiffness matrix
    - M is the mass matrix (for time-stepping preparation)
    - α is a coupling parameter
    - f is the right-hand side
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_matrix

# Import the FE framework
from src.nonlocalpde.fe import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_mass_matrix,
    assemble_convolution_matrix,
)


def create_demo_mesh(refinement_level=1):
    """
    Create a simple square mesh with refinement.
    
    Parameters
    ----------
    refinement_level : int
        Number of refinement levels (0 = coarse, 1 = medium, 2 = fine)
    
    Returns
    -------
    TriangleMesh
        Triangular mesh of the unit square
    """
    # Define boundary of unit square
    boundary_points = [
        [0.0, 0.0],  # corners
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0]
    ]
    
    # Generate mesh with refinement
    tri_output = generate_mesh(boundary_points, max_area=0.05 / (2 ** refinement_level))
    mesh = TriangleMesh(tri_output)
    
    return mesh


def gaussian_kernel(dx, dy, lengthscale=0.3):
    """
    Gaussian kernel for nonlocal operator.
    
    Parameters
    ----------
    dx, dy : float or array
        Distance components
    lengthscale : float
        Characteristic length scale
    
    Returns
    -------
    float or array
        Kernel value
    """
    r_sq = dx**2 + dy**2
    return np.exp(-r_sq / (lengthscale**2)) / (np.pi * lengthscale**2)


def solve_stationary_problem(fe_space, alpha=0.1, verbose=True):
    """
    Solve stationary nonlocal problem: (A + α*M) u = f
    
    Parameters
    ----------
    fe_space : P1Space
        Finite element space
    alpha : float
        Coupling parameter (weight for mass matrix)
    verbose : bool
        Print assembly progress
    
    Returns
    -------
    u : ndarray
        Solution vector
    M : csr_matrix
        Mass matrix
    A : csr_matrix
        Stiffness matrix
    """
    if verbose:
        print("\n" + "="*70)
        print("ASSEMBLING MATRICES")
        print("="*70)
    
    # Assemble mass matrix
    if verbose:
        print("\n[1/2] Assembling mass matrix M...")
    M = assemble_mass_matrix(fe_space, quadrature_order=3, verbose=verbose)
    M = M.tocsr()
    
    if verbose:
        print(f"  Mass matrix shape: {M.shape}")
        print(f"  Mass matrix nnz: {M.nnz}")
        print(f"  Mass matrix sparsity: {100 * (1 - M.nnz / np.prod(M.shape)):.2f}%")
    
    # Assemble stiffness matrix with Gaussian kernel
    if verbose:
        print("\n[2/2] Assembling stiffness matrix A (Gaussian kernel)...")
    A = assemble_convolution_matrix(fe_space, gaussian_kernel, quadrature_order=3, verbose=verbose)
    A = A.tocsr()
    
    if verbose:
        print(f"  Stiffness matrix shape: {A.shape}")
        print(f"  Stiffness matrix nnz: {A.nnz}")
        print(f"  Stiffness matrix sparsity: {100 * (1 - A.nnz / np.prod(A.shape)):.2f}%")
    
    # Assemble system matrix: K = A + α*M
    if verbose:
        print(f"\n[3/3] Assembling system matrix K = A + {alpha}*M...")
    K = A + alpha * M
    
    if verbose:
        print(f"  System matrix nnz: {K.nnz}")
    
    # Right-hand side: f = M*1 (source term)
    # This gives a natural scaling
    ones = np.ones(fe_space.num_dofs)
    f = M @ ones
    
    if verbose:
        print(f"\nRight-hand side: ||f|| = {np.linalg.norm(f):.6e}")
    
    # Solve linear system
    if verbose:
        print("\n" + "="*70)
        print("SOLVING LINEAR SYSTEM")
        print("="*70)
        print(f"Solving K u = f with K: {K.shape}, ||K||_F = {np.linalg.norm(K.toarray(), 'fro'):.6e}")
    
    u = spsolve(K, f)
    
    if verbose:
        print(f"Solution ||u|| = {np.linalg.norm(u):.6e}")
        print(f"Solution min = {np.min(u):.6e}, max = {np.max(u):.6e}")
    
    return u, M, A


def plot_mesh(mesh, ax, title="Triangular Mesh"):
    """Plot the mesh."""
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Extract points and elements
    points = mesh.vertices
    elements = mesh.elements
    
    # Plot edges
    for elem in elements:
        # Create polygon from element vertices
        vertices = points[elem]
        triangle = patches.Polygon(vertices, fill=False, edgecolor='black', linewidth=0.5)
        ax.add_patch(triangle)
    
    # Plot vertices
    ax.scatter(points[:, 0], points[:, 1], c='red', s=10, zorder=5)
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)


def plot_element_markers(mesh, ax, title="Element Centroids"):
    """Plot element centroids."""
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    points = mesh.vertices
    elements = mesh.elements
    
    # Plot triangles
    for elem in elements:
        vertices = points[elem]
        triangle = patches.Polygon(vertices, fill=False, edgecolor='lightgray', linewidth=0.5)
        ax.add_patch(triangle)
        
        # Plot centroid
        centroid = vertices.mean(axis=0)
        ax.scatter(*centroid, c='blue', s=20, zorder=5)
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)


def plot_solution(mesh, u, ax, title="Solution Field"):
    """Plot solution as a scalar field on triangular mesh."""
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    points = mesh.vertices
    elements = mesh.elements
    
    # Create tripcolor plot
    triangulation = Triangulation(points[:, 0], points[:, 1], elements)
    cf = ax.tripcolor(triangulation, u, cmap='viridis', shading='flat', edgecolors='black', linewidth=0.5)
    
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # Add colorbar
    cbar = plt.colorbar(cf, ax=ax, label='u')
    cbar.set_label(f'u (min={np.min(u):.3e}, max={np.max(u):.3e})')


def plot_matrix_sparsity(matrix, ax, title="Matrix Sparsity Pattern"):
    """Plot sparsity pattern of a matrix."""
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Convert to COO for plotting
    matrix_coo = matrix.tocoo()
    ax.scatter(matrix_coo.col, matrix_coo.row, s=1, c='black', marker='.')
    
    ax.set_xlim(0, matrix.shape[1])
    ax.set_ylim(matrix.shape[0], 0)
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.set_aspect('equal')


def plot_matrix_diagonal(matrix, ax, title="Matrix Diagonal"):
    """Plot diagonal of a matrix."""
    diag = matrix.diagonal()
    
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.plot(diag, 'b-', linewidth=1, alpha=0.7)
    ax.scatter(np.arange(len(diag)), diag, s=5, c='red', zorder=5)
    
    ax.set_xlabel('DOF Index')
    ax.set_ylabel('Diagonal Value')
    ax.grid(True, alpha=0.3)


def main():
    """Main demo script."""
    print("\n" + "="*70)
    print("NONLOCAL PDE: MASS & STIFFNESS MATRIX DEMO")
    print("="*70)
    
    # =========================================================================
    # Step 1: Mesh Generation
    # =========================================================================
    print("\n[STEP 1] Generating mesh...")
    mesh = create_demo_mesh(refinement_level=1)
    num_elements = mesh.num_elements
    num_vertices = mesh.num_nodes
    
    print(f"  Mesh statistics:")
    print(f"    - Number of elements: {num_elements}")
    print(f"    - Number of vertices: {num_vertices}")
    print(f"    - Domain: [0,1] × [0,1]")
    
    # =========================================================================
    # Step 2: Finite Element Space Setup
    # =========================================================================
    print("\n[STEP 2] Setting up P1 finite element space...")
    fe_space = P1Space(mesh)
    num_dofs = fe_space.num_dofs
    
    print(f"  FE space statistics:")
    print(f"    - Number of DOFs: {num_dofs}")
    print(f"    - Basis: P1 (linear)")
    
    # =========================================================================
    # Step 3: Solve Stationary Problem
    # =========================================================================
    alpha = 0.1
    u, M, A = solve_stationary_problem(fe_space, alpha=alpha, verbose=True)
    
    # =========================================================================
    # Step 4: Visualize Results
    # =========================================================================
    print("\n" + "="*70)
    print("CREATING VISUALIZATIONS")
    print("="*70)
    
    fig = plt.figure(figsize=(16, 12))
    
    # Row 1: Mesh and Elements
    print("\n  Creating mesh visualizations...")
    ax1 = plt.subplot(3, 3, 1)
    plot_mesh(mesh, ax1, title="Triangular Mesh")
    
    ax2 = plt.subplot(3, 3, 2)
    plot_element_markers(mesh, ax2, title="Element Centroids")
    
    ax3 = plt.subplot(3, 3, 3)
    ax3.set_title("Mesh Statistics", fontsize=12, fontweight='bold')
    ax3.axis('off')
    stats_text = f"""
    MESH INFORMATION
    ─────────────────────
    Elements:     {num_elements}
    Vertices:     {num_vertices}
    DOFs:         {num_dofs}
    Domain:       [0, 1] × [0, 1]
    
    ASSEMBLY PARAMETERS
    ─────────────────────
    Quadrature:   3-point
    Kernel:       Gaussian
    Lengthscale:  0.3
    
    SYSTEM PARAMETERS
    ─────────────────────
    Coupling α:   {alpha}
    System:       (A + α*M)u = f
    """
    ax3.text(0.1, 0.95, stats_text, transform=ax3.transAxes, 
             verticalalignment='top', fontfamily='monospace', fontsize=10)
    
    # Row 2: Solution
    print("  Creating solution visualization...")
    ax4 = plt.subplot(3, 3, 4)
    plot_solution(mesh, u, ax4, title="Solution u(x,y)")
    
    # Solution statistics
    ax5 = plt.subplot(3, 3, 5)
    ax5.hist(u, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    ax5.set_title("Solution Histogram", fontsize=12, fontweight='bold')
    ax5.set_xlabel('u Value')
    ax5.set_ylabel('Frequency')
    ax5.grid(True, alpha=0.3)
    
    ax6 = plt.subplot(3, 3, 6)
    ax6.set_title("Solution Statistics", fontsize=12, fontweight='bold')
    ax6.axis('off')
    sol_stats_text = f"""
    SOLUTION STATISTICS
    ─────────────────────
    ||u||₂:       {np.linalg.norm(u):.6e}
    ||u||∞:       {np.linalg.norm(u, np.inf):.6e}
    min(u):       {np.min(u):.6e}
    max(u):       {np.max(u):.6e}
    mean(u):      {np.mean(u):.6e}
    std(u):       {np.std(u):.6e}
    
    MATRIX STATISTICS
    ─────────────────────
    ||M||_F:      {np.linalg.norm(M.toarray(), 'fro'):.6e}
    ||A||_F:      {np.linalg.norm(A.toarray(), 'fro'):.6e}
    M nnz:        {M.nnz}
    A nnz:        {A.nnz}
    """
    ax6.text(0.1, 0.95, sol_stats_text, transform=ax6.transAxes,
             verticalalignment='top', fontfamily='monospace', fontsize=9)
    
    # Row 3: Matrix Properties
    print("  Creating matrix visualizations...")
    ax7 = plt.subplot(3, 3, 7)
    plot_matrix_sparsity(M, ax7, title="Mass Matrix M (Sparsity)")
    
    ax8 = plt.subplot(3, 3, 8)
    plot_matrix_sparsity(A, ax8, title="Stiffness Matrix A (Sparsity)")
    
    ax9 = plt.subplot(3, 3, 9)
    plot_matrix_diagonal(A, ax9, title="Stiffness Matrix A (Diagonal)")
    
    plt.tight_layout()
    
    # =========================================================================
    # Step 5: Save and Display
    # =========================================================================
    output_path = "examples/mass_stiffness_demo_output.png"
    print(f"\nSaving visualization to: {output_path}")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print("  ✓ Saved successfully")
    
    # Show in interactive window
    print("\nDisplaying plot...")
    plt.show()
    
    # =========================================================================
    # Step 6: Summary
    # =========================================================================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"""
PROBLEM SETUP:
  • Domain: Unit square [0,1] × [0,1]
  • Mesh: {num_elements} triangles, {num_vertices} vertices, {num_dofs} DOFs
  • Kernel: Gaussian with lengthscale 0.3
  • System: (A + {alpha}*M) u = f
  
SOLUTION:
  • ||u||₂ = {np.linalg.norm(u):.6e}
  • u ∈ [{np.min(u):.6e}, {np.max(u):.6e}]
  
MATRICES:
  • Mass matrix M:     {M.shape[0]} × {M.shape[1]}, {M.nnz} non-zeros
  • Stiffness matrix A: {A.shape[0]} × {A.shape[1]}, {A.nnz} non-zeros
  
PERFORMANCE:
  • M sparsity: {100 * (1 - M.nnz / np.prod(M.shape)):.2f}%
  • A sparsity: {100 * (1 - A.nnz / np.prod(A.shape)):.2f}%
""")
    
    print("="*70)
    print("Demo completed successfully!")
    print("="*70 + "\n")
    
    return mesh, fe_space, u, M, A


if __name__ == "__main__":
    mesh, fe_space, u, M, A = main()

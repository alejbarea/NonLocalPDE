"""
Demonstration of nonlocal convolution stiffness matrix assembly.

This example shows how to assemble a nonlocal stiffness matrix for a convolution operator:

    A_ij = ∫∫_Ω φ_i(x) K(x-y) φ_j(y) dx dy
"""

import numpy as np
import sys
sys.path.insert(0, "src")

from nonlocalpde.fe import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_convolution_matrix,
    assemble_convolution_matrix_symmetric,
)


def main():
    print("=" * 70)
    print("NONLOCAL CONVOLUTION STIFFNESS MATRIX ASSEMBLY DEMONSTRATION")
    print("=" * 70)
    
    # Step 1: Create a simple triangular mesh
    print("\n[1] Creating a triangular mesh...")
    points = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]
    tri_output = generate_mesh(points, max_area=0.5)
    mesh = TriangleMesh(tri_output)
    print(f"    Mesh: {mesh.num_nodes} nodes, {mesh.num_elements} elements")
    
    # Step 2: Initialize P1 finite element space
    print("\n[2] Initializing P1 finite element space...")
    fe = P1Space(mesh)
    print(f"    DOFs: {fe.num_dofs}")
    
    # Step 3: Define a kernel function
    print("\n[3] Defining kernel functions...")
    
    # Kernel 1: Simple decaying kernel (distance-based)
    kernel_decay = lambda dx, dy: 1.0 / (1.0 + np.sqrt(dx**2 + dy**2))
    print(f"    K1(dx, dy) = 1.0 / (1.0 + sqrt(dx^2 + dy^2))  [decaying]")
    
    # Kernel 2: Gaussian-like (symmetric)
    kernel_gaussian = lambda dx, dy: np.exp(-(dx**2 + dy**2) / 0.5)
    print(f"    K2(dx, dy) = exp(-(dx^2 + dy^2) / 0.5)       [Gaussian]")
    
    # Step 4: Assemble non-symmetric matrix
    print("\n[4] Assembling convolution matrix (non-symmetric kernel)...")
    A_general = assemble_convolution_matrix(fe, kernel_decay, quadrature_order=3, verbose=True)
    print(f"    Matrix assembled: shape {A_general.shape}, {A_general.nnz} non-zeros")
    
    # Step 5: Assemble symmetric matrix (more efficient)
    print("\n[5] Assembling convolution matrix (symmetric kernel)...")
    A_sym = assemble_convolution_matrix_symmetric(fe, kernel_gaussian, quadrature_order=3, verbose=True)
    print(f"    Matrix assembled: shape {A_sym.shape}, {A_sym.nnz} non-zeros")
    
    # Step 6: Verify symmetry for symmetric kernel
    print("\n[6] Verifying symmetry property...")
    A_sym_dense = A_sym.toarray()
    symmetry_error = np.max(np.abs(A_sym_dense - A_sym_dense.T))
    print(f"    Max symmetry error: {symmetry_error:.2e}")
    if symmetry_error < 1e-10:
        print("    ✓ Matrix is symmetric within numerical precision")
    
    # Step 7: Matrix analysis
    print("\n[7] Matrix analysis...")
    A_general_dense = A_general.toarray()
    
    eigvals = np.linalg.eigvalsh(A_general_dense)
    print(f"    Eigenvalue range: [{eigvals.min():.4e}, {eigvals.max():.4e}]")
    print(f"    Condition number: {np.linalg.cond(A_general_dense):.4e}")
    print(f"    Frobenius norm: {np.linalg.norm(A_general_dense, 'fro'):.4e}")
    print(f"    Sparsity: {100 * (1 - A_general.nnz / np.prod(A_general.shape)):.1f}%")
    
    # Step 8: Example of using the matrix for a solve
    print("\n[8] Example: Solving linear system...")
    # Create a right-hand side (e.g., from loading or previous solution)
    rhs = np.ones(fe.num_dofs)
    
    try:
        from scipy.sparse.linalg import spsolve
        # Convert to CSR for efficient solving
        A_csr = A_general.tocsr()
        solution = spsolve(A_csr, rhs)
        residual = np.linalg.norm(A_general_dense @ solution - rhs)
        print(f"    Solved system with residual: {residual:.2e}")
        print(f"    Solution norm: {np.linalg.norm(solution):.4e}")
    except ImportError:
        print("    (scipy.sparse.linalg not available for direct solve)")
    
    print("\n" + "=" * 70)
    print("DEMONSTRATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
Base assembly routines for nonlocal PDE matrices.

This module exposes the standard (non-FMM) assembly entry points:

* Convolution stiffness:  A_ij = integral_double of phi_i(x) K(x-y) phi_j(y)
* Local mass:             M_ij = integral of phi_i(x) phi_j(x)
* Weighted local mass:    M_ij = integral of w(x) phi_i(x) phi_j(x)
* Nonlocal mass:          M_ij = integral_double of phi_i(x) phi_j(y)
* Block transition matrix for multi-component systems

The numerical scaffolding lives in `_assembly_core` so all variants
(base + FMM) share a single quadrature implementation.
"""

import numpy as np
from typing import Callable, Optional
from scipy.sparse import coo_matrix
from .fe_space import P1Space
from . import _assembly_core as _core


def assemble_convolution_matrix(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """A_ij = integral_double of phi_i(x) K(x-y) phi_j(y) dx dy."""
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=False,
    )


def assemble_convolution_matrix_symmetric(
    fe_space: P1Space,
    kernel: Callable[[float, float], float],
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """Convolution stiffness for kernels with K(x-y) = K(y-x)."""
    return _core.assemble_pairwise(
        fe_space, kernel,
        quadrature_order=quadrature_order,
        symmetric=True,
    )


def assemble_mass_matrix(
    fe_space: P1Space,
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """Standard local mass matrix M_ij = integral of phi_i phi_j."""
    return _core.assemble_single_loop(
        fe_space,
        quadrature_order=quadrature_order,
        weight_fn=None,
        symmetric=False,
    )


def assemble_mass_matrix_symmetric(
    fe_space: P1Space,
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """Local mass matrix computed exploiting symmetry (~2x fewer triplet writes)."""
    return _core.assemble_single_loop(
        fe_space,
        quadrature_order=quadrature_order,
        weight_fn=None,
        symmetric=True,
    )


def assemble_mass_matrix_weighted(
    fe_space: P1Space,
    weight_func: Optional[Callable[[float, float], float]] = None,
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """Weighted local mass matrix M_ij = integral of w(x) phi_i(x) phi_j(x).

    If `weight_func` is None this is equivalent to the standard mass matrix.
    """
    return _core.assemble_single_loop(
        fe_space,
        quadrature_order=quadrature_order,
        weight_fn=weight_func,
        symmetric=False,
    )


def assemble_nonlocal_mass_matrix(
    fe_space: P1Space,
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """Nonlocal mass matrix M_ij = integral_double of phi_i(x) phi_j(y).

    Used for kernel-free nonlocal mass formulations.
    """
    return _core.assemble_pairwise(
        fe_space, kernel=None,
        quadrature_order=quadrature_order,
        symmetric=False,
    )


def assemble_transition_matrix(
    fe_space: P1Space,
    lambda_matrix: np.ndarray,
    constant: bool = True,
    quadrature_order: int = 3,
    verbose: bool = False,
) -> coo_matrix:
    """Block transition matrix T = lambda kron M for multi-component systems.

    For constant rates the result is a Kronecker product `lambda_matrix (x) M`
    where M is the local mass matrix. For spatially-varying rates of shape
    (num_dofs, m, m), each block is a weighted mass matrix using the rate at the
    element's first vertex (matching the prior implementation).
    """
    num_dofs = fe_space.num_dofs
    # For constant rates lambda_matrix has shape (m, m); for spatially-varying
    # rates it has shape (num_dofs, m, m).
    m = lambda_matrix.shape[0] if constant else lambda_matrix.shape[1]

    if constant:
        if lambda_matrix.shape != (m, m):
            raise ValueError(
                f"For constant rates, lambda_matrix must be (m, m), got {lambda_matrix.shape}"
            )
        M_local = assemble_mass_matrix(fe_space, quadrature_order=quadrature_order).tocoo()
        rows_list, cols_list, data_list = [], [], []
        for i in range(m):
            for j in range(m):
                lam = lambda_matrix[i, j]
                if abs(lam) > 1e-14:
                    rows_list.append(M_local.row + i * num_dofs)
                    cols_list.append(M_local.col + j * num_dofs)
                    data_list.append(lam * M_local.data)
        if rows_list:
            rows = np.concatenate(rows_list)
            cols = np.concatenate(cols_list)
            data = np.concatenate(data_list)
        else:
            rows = np.array([], dtype=int)
            cols = np.array([], dtype=int)
            data = np.array([], dtype=float)
        T = coo_matrix((data, (rows, cols)), shape=(m * num_dofs, m * num_dofs))
        T.sum_duplicates()
        return T

    if lambda_matrix.shape != (num_dofs, m, m):
        raise ValueError(
            f"For spatially-varying rates, lambda_matrix must be (num_dofs, m, m), "
            f"got {lambda_matrix.shape}"
        )

    rows_list, cols_list, data_list = [], [], []
    mesh = fe_space.mesh
    for block_i in range(m):
        for block_j in range(m):
            block_rows, block_cols, block_data = [], [], []
            for elem in range(mesh.num_elements):
                basis, weights = fe_space.eval_basis_at_quadrature(elem, order=quadrature_order)
                dofs = fe_space.get_element_dofs(elem)
                # Interpolate the rate across the element using the P1 basis at
                # each quadrature point: lam(q) = sum_v N_v(q) * lambda_matrix[dofs[v]].
                vertex_rates = np.array([
                    lambda_matrix[dofs[v], block_i, block_j] for v in range(3)
                ])
                lam_at_qp = basis @ vertex_rates  # shape (num_qp,)
                weighted = weights * lam_at_qp    # combine quadrature weight with rate
                block_local = basis.T @ (weighted[:, None] * basis)
                for i in range(3):
                    for j in range(3):
                        v = block_local[i, j]
                        if abs(v) > 1e-14:
                            block_rows.append(dofs[i] + block_i * num_dofs)
                            block_cols.append(dofs[j] + block_j * num_dofs)
                            block_data.append(v)
            rows_list.append(np.array(block_rows, dtype=int))
            cols_list.append(np.array(block_cols, dtype=int))
            data_list.append(np.array(block_data, dtype=float))

    rows = np.concatenate(rows_list) if rows_list else np.array([], dtype=int)
    cols = np.concatenate(cols_list) if cols_list else np.array([], dtype=int)
    data = np.concatenate(data_list) if data_list else np.array([], dtype=float)
    T = coo_matrix((data, (rows, cols)), shape=(m * num_dofs, m * num_dofs))
    T.sum_duplicates()
    return T

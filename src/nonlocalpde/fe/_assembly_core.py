"""
Shared assembly scaffolding for nonlocal PDE matrices.

All assembly functions in this package follow one of two skeletons:

1. **Single-element quadrature** (mass-style):
       M_ij = sum over elements K of  sum over quadrature points q of
              N_i(q) * N_j(q) * weight(q) * factor(q)

2. **Double-element quadrature** (convolution-style):
       A_ij = sum over element pairs (Kx, Ky) of  sum over (qx, qy) of
              N_i(qx) * N_j(qy) * kernel(qx, qy, dx, dy) * w_x * w_y

The helpers in this module factor out that scaffolding so the variant
assembly functions only need to supply the per-quadrature-point integrand
(and, for FMM variants, a near/far classifier and far-field shortcut).
"""

import numpy as np
from typing import Callable, Optional, Tuple
from scipy.sparse import coo_matrix
from .fe_space import P1Space


_ENTRY_TOL = 1e-14


def _coo_to_csr(rows, cols, data, n_dofs: int) -> coo_matrix:
    """Build a COO matrix, sum duplicates, and return it.

    Kept as COO (not CSR) for backward compatibility with callers that
    expect the assembled matrix in COO format.
    """
    A = coo_matrix((data, (rows, cols)), shape=(n_dofs, n_dofs))
    A.sum_duplicates()
    return A


def _emit_block(rows, cols, data, dofs_row, dofs_col, block):
    """Append a 3x3 element block into the COO triplet lists, skipping tiny entries."""
    for i in range(3):
        for j in range(3):
            v = block[i, j]
            if abs(v) > _ENTRY_TOL:
                rows.append(dofs_row[i])
                cols.append(dofs_col[j])
                data.append(v)


def _emit_block_symmetric(rows, cols, data, dofs_row, dofs_col, block, mirror: bool):
    """Append a 3x3 element block; if `mirror`, also append its transpose to the
    off-diagonal symmetric partner."""
    for i in range(3):
        for j in range(3):
            v = block[i, j]
            if abs(v) > _ENTRY_TOL:
                rows.append(dofs_row[i])
                cols.append(dofs_col[j])
                data.append(v)
                if mirror:
                    rows.append(dofs_col[j])
                    cols.append(dofs_row[i])
                    data.append(v)


def _outer_products_at_quadrature(basis: np.ndarray, weights: np.ndarray,
                                  scalar_field: Optional[np.ndarray] = None) -> np.ndarray:
    """Compute sum_q (scalar_field[q] * weights[q]) * outer(N(q), N(q)).

    `basis` has shape (num_qp, 3) and `weights` has shape (num_qp,).
    If `scalar_field` is None it is treated as all-ones.
    Returns a (3, 3) array.
    """
    if scalar_field is None:
        weighted = weights
    else:
        weighted = weights * scalar_field
    # basis.T @ diag(weighted) @ basis
    return basis.T @ (weighted[:, None] * basis)


def assemble_single_loop(
    fe_space: P1Space,
    *,
    quadrature_order: int = 3,
    weight_fn: Optional[Callable[[float, float], float]] = None,
    symmetric: bool = False,
) -> coo_matrix:
    """Assemble M_ij = integral over Omega of w(x) * N_i(x) * N_j(x) dx.

    If `weight_fn` is None this is the standard mass matrix.
    If `symmetric` is True, only the upper triangle is computed and the lower
    triangle is mirrored — produces an identical matrix to the asymmetric path
    but with ~2x fewer triplet insertions.
    """
    mesh = fe_space.mesh
    num_dofs = fe_space.num_dofs
    num_elements = mesh.num_elements

    rows, cols, data = [], [], []

    for elem in range(num_elements):
        basis, weights = fe_space.eval_basis_at_quadrature(elem, order=quadrature_order)
        dofs = fe_space.get_element_dofs(elem)

        if weight_fn is None:
            scalar_field = None
        else:
            qp, _ = fe_space.quadrature_points_weights(elem, order=quadrature_order)
            scalar_field = np.array([weight_fn(qp[q, 0], qp[q, 1]) for q in range(qp.shape[0])])

        block = _outer_products_at_quadrature(basis, weights, scalar_field)

        if symmetric:
            for i in range(3):
                for j in range(i, 3):
                    v = block[i, j]
                    if abs(v) > _ENTRY_TOL:
                        rows.append(dofs[i])
                        cols.append(dofs[j])
                        data.append(v)
                        if i != j:
                            rows.append(dofs[j])
                            cols.append(dofs[i])
                            data.append(v)
        else:
            _emit_block(rows, cols, data, dofs, dofs, block)

    return _coo_to_csr(rows, cols, data, num_dofs)


def _element_centroids_and_radii(mesh) -> Tuple[np.ndarray, np.ndarray]:
    """Return (centroids, radii) arrays used by the FMM variants for near/far
    classification."""
    num_elements = mesh.num_elements
    centroids = np.zeros((num_elements, 2))
    radii = np.zeros(num_elements)
    for elem_idx in range(num_elements):
        vertices = mesh.vertices[mesh.elements[elem_idx]]
        centroids[elem_idx] = vertices.mean(axis=0)
        radii[elem_idx] = np.linalg.norm(vertices[1] - vertices[0]) * 0.6
    return centroids, radii


def assemble_pairwise(
    fe_space: P1Space,
    kernel: Optional[Callable[[float, float], float]],
    *,
    quadrature_order: int = 3,
    symmetric: bool = False,
    near_far_cutoff: Optional[float] = None,
    far_field_strategy: str = "exact",
    precomputed_integrals: Optional[np.ndarray] = None,
    counters: Optional[dict] = None,
) -> coo_matrix:
    """Assemble A_ij = sum over element pairs of element_local(Kx, Ky).

    Modes
    -----
    * `kernel is None`: nonlocal mass matrix — element_local = outer(N_x, N_y) integrated
      with w_x*w_y over both elements.
    * `kernel` provided, `near_far_cutoff is None`: exact double-quadrature for every
      element pair (the base convolution-matrix path).
    * `kernel` provided, `near_far_cutoff` provided: FMM-style assembly. Pairs with
      centroid distance < cutoff use exact quadrature; pairs at or beyond the cutoff
      use the far-field strategy below.

    Far-field strategies (only used when `near_far_cutoff` is given):

    * "exact": fall through to full quadrature even in far-field — i.e. no
      approximation. (Used when `kernel` is None.)
    * "centroid": replace K(x-y) with K at the centroid offset and run the basis
      quadrature with that constant — equivalent to factoring K out of the inner
      integral.
    * "precomputed": same as "centroid" but reuses a precomputed
      `precomputed_integrals[elem_x, elem_y]` matrix of basis-product integrals to
      avoid the inner quadrature loop entirely.

    If `counters` is provided, the dict is populated with 'near' and 'far' keys.
    """
    mesh = fe_space.mesh
    num_dofs = fe_space.num_dofs
    num_elements = mesh.num_elements

    use_fmm = near_far_cutoff is not None
    if use_fmm:
        centroids, _ = _element_centroids_and_radii(mesh)
        if counters is not None:
            counters['near'] = 0
            counters['far'] = 0

    if far_field_strategy == "precomputed" and precomputed_integrals is None:
        raise ValueError("far_field_strategy='precomputed' requires precomputed_integrals")

    rows, cols, data = [], [], []

    # Cache per-element basis/qp data (used multiple times in symmetric mode).
    cache = {}

    def _elem_data(elem):
        if elem not in cache:
            basis, weights = fe_space.eval_basis_at_quadrature(elem, order=quadrature_order)
            qp, _ = fe_space.quadrature_points_weights(elem, order=quadrature_order)
            dofs = fe_space.get_element_dofs(elem)
            cache[elem] = (basis, weights, qp, dofs)
        return cache[elem]

    for elem_x in range(num_elements):
        basis_x, weights_x, qp_x, dofs_x = _elem_data(elem_x)
        num_qp_x = qp_x.shape[0]

        y_start = elem_x if symmetric else 0
        for elem_y in range(y_start, num_elements):
            basis_y, weights_y, qp_y, dofs_y = _elem_data(elem_y)
            num_qp_y = qp_y.shape[0]

            if use_fmm:
                dist = np.linalg.norm(centroids[elem_x] - centroids[elem_y])
                is_far = dist >= near_far_cutoff
            else:
                is_far = False

            if is_far and far_field_strategy == "precomputed":
                if counters is not None:
                    counters['far'] += 1
                dx0 = centroids[elem_y, 0] - centroids[elem_x, 0]
                dy0 = centroids[elem_y, 1] - centroids[elem_x, 1]
                block = kernel(dx0, dy0) * precomputed_integrals[elem_x, elem_y]
            elif is_far and far_field_strategy == "centroid":
                if counters is not None:
                    counters['far'] += 1
                dx0 = centroids[elem_y, 0] - centroids[elem_x, 0]
                dy0 = centroids[elem_y, 1] - centroids[elem_x, 1]
                K_approx = kernel(dx0, dy0)
                # outer(N_x, N_y) integrated with w_x*w_y, then scaled by K_approx
                # block[i,j] = K * (sum_qx N_x[qx,i] w_x) * (sum_qy N_y[qy,j] w_y)
                Nx_int = basis_x.T @ weights_x  # shape (3,)
                Ny_int = basis_y.T @ weights_y  # shape (3,)
                block = K_approx * np.outer(Nx_int, Ny_int)
            else:
                if use_fmm and counters is not None:
                    counters['near'] += 1
                block = np.zeros((3, 3))
                if kernel is None:
                    # Nonlocal mass: K = 1 everywhere
                    Nx_int = basis_x.T @ weights_x
                    Ny_int = basis_y.T @ weights_y
                    block = np.outer(Nx_int, Ny_int)
                else:
                    for qx in range(num_qp_x):
                        N_x = basis_x[qx]
                        w_x = weights_x[qx]
                        xq = qp_x[qx]
                        for qy in range(num_qp_y):
                            N_y = basis_y[qy]
                            w_y = weights_y[qy]
                            yq = qp_y[qy]
                            K_val = kernel(xq[0] - yq[0], xq[1] - yq[1])
                            block += (K_val * w_x * w_y) * np.outer(N_x, N_y)

            _emit_block_symmetric(rows, cols, data, dofs_x, dofs_y,
                                  block, mirror=symmetric and elem_x != elem_y)

    return _coo_to_csr(rows, cols, data, num_dofs)


def precompute_basis_integrals(fe_space: P1Space, quadrature_order: int = 3) -> np.ndarray:
    """Compute integrals[elem_x, elem_y, i, j] = sum_qx sum_qy N_x[qx,i] N_y[qy,j] w_x w_y.

    These are the basis-product integrals over each element pair used by the
    FMM-fast variant for far-field interactions. Memory cost is O(num_elements^2),
    so this is only practical for moderately sized meshes.
    """
    num_elements = fe_space.mesh.num_elements
    integrals = np.zeros((num_elements, num_elements, 3, 3))

    elem_data = []
    for elem in range(num_elements):
        basis, weights = fe_space.eval_basis_at_quadrature(elem, order=quadrature_order)
        Nx_int = basis.T @ weights  # shape (3,)
        elem_data.append(Nx_int)

    for elem_x in range(num_elements):
        for elem_y in range(num_elements):
            integrals[elem_x, elem_y] = np.outer(elem_data[elem_x], elem_data[elem_y])
    return integrals


def fmm_cutoff_distance(mesh, cutoff_multiplier: float) -> float:
    """Compute the near-field cutoff used by FMM variants:
    cutoff = cutoff_multiplier * mean_element_size."""
    _, radii = _element_centroids_and_radii(mesh)
    char_size = float(np.mean(radii)) * 2.0
    return cutoff_multiplier * char_size

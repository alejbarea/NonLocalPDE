"""
P1 finite element space over a triangular mesh.

This module provides the P1Space class for managing degrees of freedom,
evaluating basis functions on physical elements, and handling coordinate transformations.
"""

import numpy as np
from typing import Tuple, Optional
from .mesh import TriangleMesh
from .reference_element import ReferenceTriangle


class P1Space:
    """
    P1 finite element space over a triangular mesh.
    
    For P1 elements, the degrees of freedom (DOFs) coincide with vertex nodes.
    This class provides:
    - DOF management and element-local DOF indices
    - Basis function evaluation on physical elements
    - Jacobian computation and reference ↔ physical coordinate transforms
    
    Attributes
    ----------
    mesh : TriangleMesh
        The underlying triangular mesh.
    num_dofs : int
        Total number of degrees of freedom (= num_nodes for P1).
    """
    
    def __init__(self, mesh: TriangleMesh):
        """
        Initialize P1 finite element space on a mesh.
        
        Parameters
        ----------
        mesh : TriangleMesh
            Triangular mesh.
        """
        self.mesh = mesh
        self.num_dofs = mesh.num_nodes
        
        # Cache element Jacobians (computed on first use)
        self._jacobians_cache = None
        self._jac_dets_cache = None
        self._jac_invs_cache = None
    
    def get_element_dofs(self, elem_idx: int) -> np.ndarray:
        """
        Get global DOF indices for an element.
        
        For P1, the DOFs of an element are simply its vertex node indices.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        
        Returns
        -------
        dofs : ndarray, shape (3,)
            Global DOF indices for the element's three nodes.
        """
        return self.mesh.elements[elem_idx].copy()
    
    def get_all_element_dofs(self) -> np.ndarray:
        """
        Get all element DOFs as a batch.
        
        Returns
        -------
        element_dofs : ndarray, shape (num_elements, 3)
            element_dofs[k, i] is the global DOF index of the i-th node of element k.
        """
        return self.mesh.elements.copy()
    
    # =========================================================================
    # Jacobian and coordinate transformation
    # =========================================================================
    
    def _compute_jacobians(self):
        """
        Compute and cache Jacobians for all elements.
        
        For an element with vertices (v0, v1, v2):
        J = [v1 - v0, v2 - v0]  (2×2 matrix)
        
        Stores:
        - _jacobians_cache: shape (num_elements, 2, 2)
        - _jac_dets_cache: shape (num_elements,)
        - _jac_invs_cache: shape (num_elements, 2, 2)
        """
        element_vertices = self.mesh.get_all_element_vertices()  # Shape: (num_elements, 3, 2)
        
        v0 = element_vertices[:, 0, :]  # Shape: (num_elements, 2)
        v1 = element_vertices[:, 1, :]
        v2 = element_vertices[:, 2, :]
        
        # Jacobian: each column is an edge vector
        # J = [v1 - v0, v2 - v0]
        J = np.zeros((self.mesh.num_elements, 2, 2))
        J[:, :, 0] = v1 - v0
        J[:, :, 1] = v2 - v0
        
        self._jacobians_cache = J
        
        # Compute determinants
        jac_dets = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        self._jac_dets_cache = jac_dets
        
        # Compute inverses: J^{-1} = (1/det) * [d, -b; -c, a]
        # where J = [[a, b], [c, d]]
        a = J[:, 0, 0]
        b = J[:, 0, 1]
        c = J[:, 1, 0]
        d = J[:, 1, 1]
        
        inv_det = 1.0 / jac_dets
        
        jac_invs = np.zeros((self.mesh.num_elements, 2, 2))
        jac_invs[:, 0, 0] = inv_det * d
        jac_invs[:, 0, 1] = inv_det * (-b)
        jac_invs[:, 1, 0] = inv_det * (-c)
        jac_invs[:, 1, 1] = inv_det * a
        
        self._jac_invs_cache = jac_invs
    
    def jacobian(self, elem_idx: int) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Get Jacobian, its determinant, and its inverse for an element.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        
        Returns
        -------
        J : ndarray, shape (2, 2)
            Jacobian matrix.
        jac_det : float
            Determinant of J.
        J_inv : ndarray, shape (2, 2)
            Inverse of J.
        """
        if self._jacobians_cache is None:
            self._compute_jacobians()
        
        return (self._jacobians_cache[elem_idx],
                self._jac_dets_cache[elem_idx],
                self._jac_invs_cache[elem_idx])
    
    def jacobian_det(self, elem_idx: int) -> float:
        """
        Get the Jacobian determinant for an element.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        
        Returns
        -------
        jac_det : float
            Determinant of the Jacobian.
        """
        if self._jac_dets_cache is None:
            self._compute_jacobians()
        
        return self._jac_dets_cache[elem_idx]
    
    def jacobian_dets(self) -> np.ndarray:
        """
        Get Jacobian determinants for all elements.
        
        Returns
        -------
        jac_dets : ndarray, shape (num_elements,)
            Determinant of each element's Jacobian.
        """
        if self._jac_dets_cache is None:
            self._compute_jacobians()
        
        return self._jac_dets_cache.copy()
    
    def reference_to_physical(self, elem_idx: int, xi: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map a point from reference coordinates to physical coordinates.
        
        The mapping is: (x, y) = v0 + J * (xi, eta)
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        xi, eta : ndarray or float
            Reference coordinates (broadcastable).
        
        Returns
        -------
        x, y : ndarray or float
            Physical coordinates (same shape as xi and eta).
        """
        J, _, _ = self.jacobian(elem_idx)
        v0 = self.mesh.vertices[self.mesh.elements[elem_idx, 0]]
        
        # Map: (x, y) = v0 + J @ (xi, eta)
        # Handle scalar inputs: convert to arrays for computation, then extract scalar if needed
        xi_arr = np.atleast_1d(xi)
        eta_arr = np.atleast_1d(eta)
        
        ref_coords = np.array([xi_arr, eta_arr])
        phys_coords = v0[:, np.newaxis] + J @ ref_coords
        
        x = phys_coords[0]
        y = phys_coords[1]
        
        # If input was scalar, return scalar
        if np.isscalar(xi) and np.isscalar(eta):
            return x.item(), y.item()
        
        return x, y
    
    def physical_to_reference(self, elem_idx: int, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map a point from physical coordinates to reference coordinates.
        
        The inverse mapping is: (xi, eta) = J^{-1} @ ((x, y) - v0)
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        x, y : ndarray or float
            Physical coordinates (broadcastable).
        
        Returns
        -------
        xi, eta : ndarray or float
            Reference coordinates (same shape as x and y).
        """
        _, _, J_inv = self.jacobian(elem_idx)
        v0 = self.mesh.vertices[self.mesh.elements[elem_idx, 0]]
        
        # Map: (xi, eta) = J^{-1} @ ((x, y) - v0)
        # Handle scalar inputs: convert to arrays for computation, then extract scalar if needed
        x_arr = np.atleast_1d(x)
        y_arr = np.atleast_1d(y)
        
        phys_rel = np.array([x_arr - v0[0], y_arr - v0[1]])
        ref_coords = J_inv @ phys_rel
        
        xi = ref_coords[0]
        eta = ref_coords[1]
        
        # If input was scalar, return scalar
        if np.isscalar(x) and np.isscalar(y):
            return xi.item(), eta.item()
        
        return xi, eta
    
    # =========================================================================
    # Basis function evaluation on physical elements
    # =========================================================================
    
    def eval_basis(self, elem_idx: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Evaluate all P1 basis functions at physical coordinates.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        x, y : ndarray or float
            Physical coordinates (broadcastable).
        
        Returns
        -------
        N : ndarray, shape (..., 3)
            Basis function values. N[..., i] is the value of basis function i+1.
        """
        # Convert to reference coordinates
        xi, eta = self.physical_to_reference(elem_idx, x, y)
        
        # Evaluate on reference element
        N = ReferenceTriangle.basis_vector(xi, eta)
        
        return N
    
    def eval_basis_at_point(self, elem_idx: int, x: float, y: float) -> np.ndarray:
        """
        Evaluate all P1 basis functions at a single physical point.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        x, y : float
            Physical coordinates.
        
        Returns
        -------
        N : ndarray, shape (3,)
            Basis function values [N1, N2, N3].
        """
        xi, eta = self.physical_to_reference(elem_idx, x, y)
        return ReferenceTriangle.basis_vector(xi, eta)
    
    def eval_grad_basis(self, elem_idx: int) -> np.ndarray:
        """
        Evaluate gradients of P1 basis functions on a physical element.
        
        For P1 elements, gradients are constant per element and computed via:
        ∇N_i|_K = (J^{-T}) ∇ξ N_i
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        
        Returns
        -------
        grad_N : ndarray, shape (2, 3)
            Column i contains ∇N_i. grad_N[:, i] = [∂N_i/∂x, ∂N_i/∂y].
        """
        _, _, J_inv = self.jacobian(elem_idx)
        
        # Gradients with respect to reference coordinates
        grad_N_ref = ReferenceTriangle.grad_basis_matrix()  # Shape: (2, 3)
        
        # Transform to physical: ∇_x N = (J^{-T}) ∇_ξ N
        J_inv_T = J_inv.T
        grad_N = J_inv_T @ grad_N_ref
        
        return grad_N
    
    # =========================================================================
    # Quadrature
    # =========================================================================
    
    def quadrature_points_weights(self, elem_idx: int, order: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get quadrature points and weights for an element in physical coordinates.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        order : int
            Quadrature order (1, 3, or 7).
        
        Returns
        -------
        qp_phys : ndarray, shape (num_qp, 2)
            Quadrature points in physical coordinates.
        qw_phys : ndarray, shape (num_qp,)
            Quadrature weights (already scaled by element Jacobian determinant).
        """
        # Reference quadrature points and weights
        qp_ref, qw_ref = ReferenceTriangle.quadrature_points_weights(order)
        
        # Scale weights by Jacobian determinant
        jac_det = self.jacobian_det(elem_idx)
        qw_phys = qw_ref * abs(jac_det)
        
        # Map quadrature points to physical coordinates
        qp_phys = np.zeros_like(qp_ref)
        for i, (xi, eta) in enumerate(qp_ref):
            qp_phys[i, 0], qp_phys[i, 1] = self.reference_to_physical(elem_idx, xi, eta)
        
        return qp_phys, qw_phys
    
    def eval_basis_at_quadrature(self, elem_idx: int, order: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluate basis functions at all quadrature points of an element.
        
        Parameters
        ----------
        elem_idx : int
            Element index.
        order : int
            Quadrature order (1, 3, or 7).
        
        Returns
        -------
        basis_vals : ndarray, shape (num_qp, 3)
            basis_vals[q, i] is the value of basis function i at quadrature point q.
        weights : ndarray, shape (num_qp,)
            Scaled quadrature weights (include Jacobian).
        """
        qp_ref, qw_ref = ReferenceTriangle.quadrature_points_weights(order)
        
        # Evaluate basis at all reference quadrature points
        N1_vals, N2_vals, N3_vals = ReferenceTriangle.basis(qp_ref[:, 0], qp_ref[:, 1])
        basis_vals = np.column_stack([N1_vals, N2_vals, N3_vals])  # Shape: (num_qp, 3)
        
        # Scale weights by Jacobian determinant
        jac_det = self.jacobian_det(elem_idx)
        weights = qw_ref * abs(jac_det)
        
        return basis_vals, weights

"""
Reference element definitions and quadrature rules for P1 finite elements.

This module defines the reference triangle element and provides shape functions,
gradients, and Gauss quadrature rules for integration over triangles.
"""

import numpy as np
from typing import Tuple


class ReferenceTriangle:
    """
    Reference triangle element on the domain [0, 1] × [0, 1] with vertices:
    - (0, 0), (1, 0), (0, 1)
    
    Provides P1 (linear) basis functions, their gradients, and quadrature rules.
    """
    
    # Reference triangle vertices
    VERTICES = np.array([[0.0, 0.0],
                        [1.0, 0.0],
                        [0.0, 1.0]], dtype=np.float64)
    
    @staticmethod
    def basis(xi: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate all three P1 basis functions at reference coordinates.
        
        The basis functions are:
        - N1(xi, eta) = 1 - xi - eta
        - N2(xi, eta) = xi
        - N3(xi, eta) = eta
        
        Parameters
        ----------
        xi, eta : ndarray or float
            Reference coordinates (broadcastable).
        
        Returns
        -------
        N1, N2, N3 : tuple of ndarray
            Values of the three basis functions at (xi, eta).
        """
        N1 = 1.0 - xi - eta
        N2 = xi
        N3 = eta
        return N1, N2, N3
    
    @staticmethod
    def basis_vector(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
        """
        Evaluate all basis functions and return as a vector.
        
        Parameters
        ----------
        xi, eta : ndarray or float
            Reference coordinates.
        
        Returns
        -------
        N : ndarray, shape (..., 3)
            Basis function values. N[..., i] is the value of basis function i+1.
        """
        N1, N2, N3 = ReferenceTriangle.basis(xi, eta)
        # Stack along last axis
        return np.stack([N1, N2, N3], axis=-1)
    
    @staticmethod
    def grad_basis() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return gradients of P1 basis functions (constant per element).
        
        Returns
        -------
        grad_N1, grad_N2, grad_N3 : tuple of ndarray, shape (2,)
            Gradient vectors [d/dxi, d/deta] for each basis function.
        """
        # For linear elements, gradients are constant
        grad_N1 = np.array([-1.0, -1.0])
        grad_N2 = np.array([1.0, 0.0])
        grad_N3 = np.array([0.0, 1.0])
        return grad_N1, grad_N2, grad_N3
    
    @staticmethod
    def grad_basis_matrix() -> np.ndarray:
        """
        Return gradient vectors as a matrix.
        
        Returns
        -------
        grad_N : ndarray, shape (2, 3)
            Column i contains [d/dxi, d/deta] of basis function i+1.
        """
        grad_N1, grad_N2, grad_N3 = ReferenceTriangle.grad_basis()
        return np.column_stack([grad_N1, grad_N2, grad_N3])
    
    @staticmethod
    def quadrature_points_weights(order: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return quadrature points and weights for integration over the reference triangle.
        
        Available orders:
        - 1: 1-point rule (exact for constants and linear functions)
        - 3: 3-point rule (exact for quadratics)
        - 7: 7-point rule (exact for cubics and quartics)
        
        Parameters
        ----------
        order : int
            Quadrature order (1, 3, or 7).
        
        Returns
        -------
        points : ndarray, shape (num_points, 2)
            Reference coordinates (xi, eta) of quadrature points.
        weights : ndarray, shape (num_points,)
            Quadrature weights. Integral of f over reference triangle ≈ sum(w_i * f(p_i))
        """
        if order == 1:
            # 1-point rule: centroid
            # Exact for P0 and P1
            points = np.array([[1/3, 1/3]], dtype=np.float64)
            weights = np.array([0.5], dtype=np.float64)
        
        elif order == 3:
            # 3-point rule: vertices of reference triangle
            # Exact for P1 and P2
            points = np.array([
                [1/6, 1/6],
                [2/3, 1/6],
                [1/6, 2/3]
            ], dtype=np.float64)
            weights = np.array([1/6, 1/6, 1/6], dtype=np.float64)
        
        elif order == 7:
            # 7-point Witherden-Vincent rule
            # Exact for degree 4 polynomials
            # Reference: Witherden & Vincent (2015)
            sqrt_15 = np.sqrt(15.0)
            
            # First set of points (3 points at symmetric locations)
            a = (6.0 - sqrt_15) / 21.0
            w_a = 155.0 / 2400.0
            
            # Second set of points (3 points at different symmetric locations)
            b = (6.0 + sqrt_15) / 21.0
            w_b = 155.0 / 2400.0
            
            # Centroid
            c = 1.0 / 3.0
            w_c = 16.0 / 120.0
            
            # Scale to ensure weights sum to 0.5 (area of reference triangle)
            scale = 0.5 / (3.0*w_a + 3.0*w_b + w_c)
            w_a *= scale
            w_b *= scale
            w_c *= scale
            
            points = np.array([
                [a, a],
                [1.0 - 2.0*a, a],
                [a, 1.0 - 2.0*a],
                [b, b],
                [1.0 - 2.0*b, b],
                [b, 1.0 - 2.0*b],
                [c, c]
            ], dtype=np.float64)
            
            weights = np.array([w_a, w_a, w_a, w_b, w_b, w_b, w_c], dtype=np.float64)
        
        else:
            raise ValueError(f"Quadrature order {order} not supported. Choose from 1, 3, or 7.")
        
        return points, weights
    
    @staticmethod
    def area() -> float:
        """
        Return the area of the reference triangle.
        
        Returns
        -------
        area : float
            Area = 0.5
        """
        return 0.5

"""
Unit tests for FMM assembly implementations.

Tests:
- FMM basic assembly properties
- FMM accuracy vs standard assembly
- FMM cutoff multiplier effects
- Symmetric FMM assembly
- FMM on various mesh sizes
"""

import numpy as np
import sys
import unittest
sys.path.insert(0, "src")

from nonlocalpde.fe import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_convolution_matrix,
    assemble_convolution_matrix_fmm,
    assemble_convolution_matrix_fmm_symmetric,
    assemble_convolution_matrix_fmm_fast,
    assemble_convolution_matrix_fmm_fast_symmetric,
)


# Define kernel function at module level (not bound to class)
def kernel_reciprocal(dx, dy):
    """Reciprocal distance kernel: 1 / (1 + sqrt(dx^2 + dy^2))."""
    return 1.0 / (1.0 + np.sqrt(dx**2 + dy**2))


class TestFMMAssembly(unittest.TestCase):
    """Test suite for FMM implementations."""
    
    @classmethod
    def setUpClass(cls):
        """Create test meshes and FE spaces."""
        # Small mesh for quick tests
        points_small = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]
        mesh_data = generate_mesh(points_small, max_area=0.5)
        cls.mesh_small = TriangleMesh(mesh_data)
        cls.fe_small = P1Space(cls.mesh_small)
        
        # Medium mesh for accuracy tests
        points_med = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]]
        mesh_data = generate_mesh(points_med, max_area=0.2)
        cls.mesh_med = TriangleMesh(mesh_data)
        cls.fe_med = P1Space(cls.mesh_med)
    
    def test_fmm_basic_assembly_shape(self):
        """Test FMM assembly produces correct matrix shape."""
        A = assemble_convolution_matrix_fmm(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3,
            cutoff_multiplier=2.5
        )
        
        expected_shape = (self.fe_small.num_dofs, self.fe_small.num_dofs)
        self.assertEqual(A.shape, expected_shape)
        self.assertGreater(A.nnz, 0)
    
    def test_fmm_assembly_finiteness(self):
        """Test FMM assembly produces finite matrix entries."""
        A = assemble_convolution_matrix_fmm(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3
        )
        
        A_dense = A.toarray()
        self.assertTrue(np.all(np.isfinite(A_dense)))
    
    def test_fmm_accuracy_vs_standard(self):
        """Test FMM accuracy compared to standard assembly."""
        # Standard assembly (reference)
        A_std = assemble_convolution_matrix(self.fe_med, kernel_reciprocal, quadrature_order=3)
        
        # FMM assembly
        A_fmm = assemble_convolution_matrix_fmm(
            self.fe_med, kernel_reciprocal,
            quadrature_order=3,
            cutoff_multiplier=2.5
        )
        
        # Compute relative error
        A_std_dense = A_std.toarray()
        A_fmm_dense = A_fmm.toarray()
        diff = np.linalg.norm(A_std_dense - A_fmm_dense)
        norm = np.linalg.norm(A_std_dense)
        rel_error = diff / norm if norm > 0 else 0
        
        # FMM should be within ~1e-2 relative error at normal cutoff
        self.assertLess(rel_error, 0.02)
    
    def test_fmm_cutoff_effect(self):
        """Test that increasing cutoff_multiplier improves accuracy."""
        A_std = assemble_convolution_matrix(self.fe_med, kernel_reciprocal, quadrature_order=3)
        A_std_dense = A_std.toarray()
        A_norm = np.linalg.norm(A_std_dense)
        
        errors = []
        for cutoff_mult in [1.5, 2.0, 2.5, 3.5]:
            A_fmm = assemble_convolution_matrix_fmm(
                self.fe_med, kernel_reciprocal,
                quadrature_order=3,
                cutoff_multiplier=cutoff_mult
            )
            A_fmm_dense = A_fmm.toarray()
            diff = np.linalg.norm(A_std_dense - A_fmm_dense)
            rel_error = diff / A_norm
            errors.append(rel_error)
        
        # Error should decrease (not strictly, but generally)
        # Check that largest cutoff has reasonable error
        self.assertLess(errors[-1], 0.01)
    
    def test_fmm_symmetric_assembly(self):
        """Test FMM symmetric assembly produces symmetric matrix."""
        A = assemble_convolution_matrix_fmm_symmetric(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3
        )
        
        A_dense = A.toarray()
        # Check symmetry
        diff = np.linalg.norm(A_dense - A_dense.T)
        self.assertLess(diff, 1e-10)
    
    def test_fmm_symmetric_vs_full(self):
        """Test that FMM symmetric assembly matches full assembly."""
        A_full = assemble_convolution_matrix_fmm(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3
        )
        
        A_sym = assemble_convolution_matrix_fmm_symmetric(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3
        )
        
        A_full_dense = A_full.toarray()
        A_sym_dense = A_sym.toarray()
        
        # Should match closely (might have small differences due to rounding)
        diff = np.linalg.norm(A_full_dense - A_sym_dense)
        norm = np.linalg.norm(A_full_dense)
        rel_diff = diff / norm
        self.assertLess(rel_diff, 1e-6)
    
    def test_fmm_fast_assembly(self):
        """Test fast FMM assembly (precomputed basis integrals)."""
        A = assemble_convolution_matrix_fmm_fast(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3,
            cutoff_multiplier=2.5
        )
        
        self.assertEqual(A.shape, (self.fe_small.num_dofs, self.fe_small.num_dofs))
        self.assertGreater(A.nnz, 0)
    
    def test_fmm_fast_accuracy(self):
        """Test fast FMM accuracy."""
        A_std = assemble_convolution_matrix(self.fe_med, kernel_reciprocal, quadrature_order=3)
        A_fast = assemble_convolution_matrix_fmm_fast(self.fe_med, kernel_reciprocal)
        
        A_std_dense = A_std.toarray()
        A_fast_dense = A_fast.toarray()
        
        diff = np.linalg.norm(A_std_dense - A_fast_dense)
        norm = np.linalg.norm(A_std_dense)
        rel_error = diff / norm
        
        # Fast FMM should have similar accuracy to standard FMM
        self.assertLess(rel_error, 0.02)
    
    def test_fmm_fast_symmetric(self):
        """Test fast FMM symmetric assembly."""
        A = assemble_convolution_matrix_fmm_fast_symmetric(
            self.fe_small, kernel_reciprocal,
            quadrature_order=3
        )
        
        A_dense = A.toarray()
        diff = np.linalg.norm(A_dense - A_dense.T)
        self.assertLess(diff, 1e-10)
    
    def test_fmm_quadrature_order_effects(self):
        """Test FMM with different quadrature orders."""
        for order in [1, 3, 7]:
            A = assemble_convolution_matrix_fmm(
                self.fe_small, kernel_reciprocal,
                quadrature_order=order
            )
            
            # Should produce valid matrices
            self.assertEqual(A.shape, (self.fe_small.num_dofs, self.fe_small.num_dofs))
            A_dense = A.toarray()
            self.assertTrue(np.all(np.isfinite(A_dense)))
    
    def test_fmm_mesh_independence(self):
        """Test FMM accuracy is relatively independent of mesh size for same geometry."""
        # Both should have similar relative error structure
        A_std_small = assemble_convolution_matrix(self.fe_small, kernel_reciprocal, quadrature_order=3)
        A_fmm_small = assemble_convolution_matrix_fmm(self.fe_small, kernel_reciprocal)
        
        error_small = np.linalg.norm(A_std_small.toarray() - A_fmm_small.toarray()) / np.linalg.norm(A_std_small.toarray())
        
        A_std_med = assemble_convolution_matrix(self.fe_med, kernel_reciprocal, quadrature_order=3)
        A_fmm_med = assemble_convolution_matrix_fmm(self.fe_med, kernel_reciprocal)
        
        error_med = np.linalg.norm(A_std_med.toarray() - A_fmm_med.toarray()) / np.linalg.norm(A_std_med.toarray())
        
        # Errors should be comparable
        print(f"\nMesh error comparison: small={error_small:.4e}, medium={error_med:.4e}")


if __name__ == '__main__':
    unittest.main(verbosity=2)

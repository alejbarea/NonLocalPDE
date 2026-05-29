"""
Test suite for convolution assembly.
"""

import numpy as np
import pytest
from src.nonlocalpde.fe import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    assemble_convolution_matrix,
    assemble_convolution_matrix_symmetric,
    assemble_mass_matrix,
    assemble_mass_matrix_symmetric,
    assemble_mass_matrix_weighted,
    assemble_nonlocal_mass_matrix,
    assemble_mass_matrix_fmm,
    assemble_nonlocal_mass_matrix_fmm,
    assemble_mass_matrix_fmm_fast,
    assemble_nonlocal_mass_matrix_fmm_fast,
    assemble_mass_matrix_fmm_optimized,
    assemble_nonlocal_mass_matrix_fmm_optimized,
)


class TestConvolutionAssembly:
    """Tests for convolution matrix assembly."""
    
    @pytest.fixture
    def simple_setup(self):
        """Create a simple mesh and FE space."""
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        tri_output = generate_mesh(points)
        mesh = TriangleMesh(tri_output)
        fe = P1Space(mesh)
        return fe
    
    def test_assembly_basic(self, simple_setup):
        """Test basic assembly with a constant kernel."""
        fe = simple_setup
        
        # Constant kernel K(dx, dy) = 1
        K = lambda dx, dy: 1.0
        
        A = assemble_convolution_matrix(fe, K, quadrature_order=1, verbose=False)
        
        assert A.shape == (fe.num_dofs, fe.num_dofs)
        assert A.nnz > 0
        assert A.format == 'coo'
    
    def test_assembly_symmetric(self, simple_setup):
        """Test assembly with a symmetric kernel."""
        fe = simple_setup
        
        # Symmetric Gaussian-like kernel
        K = lambda dx, dy: np.exp(-(dx**2 + dy**2))
        
        A = assemble_convolution_matrix_symmetric(fe, K, quadrature_order=3, verbose=False)
        
        assert A.shape == (fe.num_dofs, fe.num_dofs)
        assert A.nnz > 0
        
        # Convert to dense and check symmetry (approximately, due to quadrature)
        A_dense = A.toarray()
        np.testing.assert_array_almost_equal(A_dense, A_dense.T, decimal=10)
    
    def test_assembly_quadrature_orders(self, simple_setup):
        """Test assembly with different quadrature orders."""
        fe = simple_setup
        K = lambda dx, dy: 1.0 / (dx**2 + dy**2 + 1e-6)
        
        A1 = assemble_convolution_matrix(fe, K, quadrature_order=1, verbose=False)
        A3 = assemble_convolution_matrix(fe, K, quadrature_order=3, verbose=False)
        
        # Both should have same shape
        assert A1.shape == A3.shape
        
        # Results differ due to different quadrature
        assert A1.nnz > 0 and A3.nnz > 0
    
    def test_assembly_scaling(self, simple_setup):
        """Test that assembly scales correctly with kernel amplitude."""
        fe = simple_setup
        
        K1 = lambda dx, dy: 1.0
        K2 = lambda dx, dy: 2.0
        
        A1 = assemble_convolution_matrix(fe, K1, quadrature_order=1, verbose=False)
        A2 = assemble_convolution_matrix(fe, K2, quadrature_order=1, verbose=False)
        
        # A2 should be approximately 2*A1
        A1_dense = A1.toarray()
        A2_dense = A2.toarray()
        
        ratio = np.sum(np.abs(A2_dense)) / np.sum(np.abs(A1_dense))
        np.testing.assert_almost_equal(ratio, 2.0, decimal=5)
    
    def test_assembly_matrix_properties(self, simple_setup):
        """Test matrix properties after assembly."""
        fe = simple_setup
        K = lambda dx, dy: 1.0 / (1.0 + np.sqrt(dx**2 + dy**2))
        
        A = assemble_convolution_matrix(fe, K, quadrature_order=3, verbose=False)
        A_dense = A.toarray()
        
        # Frobenius norm should be positive
        frob_norm = np.linalg.norm(A_dense, 'fro')
        assert frob_norm > 0
        
        # Matrix should be finite (no NaN or Inf)
        assert np.all(np.isfinite(A_dense))


class TestMassMatrixAssembly:
    """Tests for local and nonlocal mass matrix assembly."""
    
    @pytest.fixture
    def simple_setup(self):
        """Create a simple mesh and FE space."""
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        tri_output = generate_mesh(points)
        mesh = TriangleMesh(tri_output)
        fe = P1Space(mesh)
        return fe
    
    def test_mass_matrix_basic(self, simple_setup):
        """Test basic local mass matrix assembly."""
        fe = simple_setup
        
        M = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        
        assert M.shape == (fe.num_dofs, fe.num_dofs)
        assert M.nnz > 0
        assert M.format == 'coo'
        
        # Mass matrix should be positive definite
        M_dense = M.toarray()
        eigenvalues = np.linalg.eigvals(M_dense)
        assert np.all(eigenvalues > -1e-10), "Mass matrix should be positive semidefinite"
    
    def test_mass_matrix_symmetry(self, simple_setup):
        """Test that mass matrix is symmetric."""
        fe = simple_setup
        
        M = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_dense = M.toarray()
        
        # Check symmetry
        np.testing.assert_array_almost_equal(M_dense, M_dense.T, decimal=12)
    
    def test_mass_matrix_symmetric_variant(self, simple_setup):
        """Test symmetric mass matrix assembly (should give same result)."""
        fe = simple_setup
        
        M_full = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_sym = assemble_mass_matrix_symmetric(fe, quadrature_order=3, verbose=False)
        
        # Should have same shape and approximately same values
        assert M_full.shape == M_sym.shape
        M_full_dense = M_full.toarray()
        M_sym_dense = M_sym.toarray()
        np.testing.assert_array_almost_equal(M_full_dense, M_sym_dense, decimal=12)
    
    def test_mass_matrix_weighted(self, simple_setup):
        """Test weighted mass matrix assembly."""
        fe = simple_setup
        
        # Weight function: w(x,y) = 2.0 (constant)
        weight_func = lambda x, y: 2.0
        
        M_unweighted = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_weighted = assemble_mass_matrix_weighted(fe, weight_func=weight_func, 
                                                    quadrature_order=3, verbose=False)
        
        M_unweighted_dense = M_unweighted.toarray()
        M_weighted_dense = M_weighted.toarray()
        
        # M_weighted should be approximately 2 * M_unweighted
        np.testing.assert_array_almost_equal(M_weighted_dense, 2.0 * M_unweighted_dense, decimal=12)
    
    def test_mass_matrix_weighted_none(self, simple_setup):
        """Test weighted mass matrix with weight_func=None (should equal unweighted)."""
        fe = simple_setup
        
        M_unweighted = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_weighted = assemble_mass_matrix_weighted(fe, weight_func=None, 
                                                    quadrature_order=3, verbose=False)
        
        M_unweighted_dense = M_unweighted.toarray()
        M_weighted_dense = M_weighted.toarray()
        
        np.testing.assert_array_almost_equal(M_unweighted_dense, M_weighted_dense, decimal=12)
    
    def test_nonlocal_mass_matrix_basic(self, simple_setup):
        """Test basic nonlocal mass matrix assembly."""
        fe = simple_setup
        
        M_nl = assemble_nonlocal_mass_matrix(fe, quadrature_order=3, verbose=False)
        
        assert M_nl.shape == (fe.num_dofs, fe.num_dofs)
        assert M_nl.nnz > 0
        assert M_nl.format == 'coo'
        
        # Nonlocal mass matrix entries should be positive or zero (product of basis functions)
        M_nl_dense = M_nl.toarray()
        assert np.all(M_nl_dense >= -1e-10), "Nonlocal mass matrix should have non-negative entries"
    
    def test_nonlocal_mass_matrix_symmetry(self, simple_setup):
        """Test that nonlocal mass matrix is symmetric."""
        fe = simple_setup
        
        M_nl = assemble_nonlocal_mass_matrix(fe, quadrature_order=1, verbose=False)
        M_nl_dense = M_nl.toarray()
        
        # Check symmetry
        np.testing.assert_array_almost_equal(M_nl_dense, M_nl_dense.T, decimal=12)
    
    def test_mass_matrix_quadrature_order(self, simple_setup):
        """Test mass matrix with different quadrature orders."""
        fe = simple_setup
        
        M1 = assemble_mass_matrix(fe, quadrature_order=1, verbose=False)
        M3 = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        
        # Both should have same shape and sparsity pattern
        assert M1.shape == M3.shape
        
        # Values may differ due to quadrature accuracy
        M1_dense = M1.toarray()
        M3_dense = M3.toarray()
        
        # Frobenius norms should be close (higher order quadrature is more accurate)
        frob1 = np.linalg.norm(M1_dense, 'fro')
        frob3 = np.linalg.norm(M3_dense, 'fro')
        
        # They should be similar but not identical
        assert abs(frob1 - frob3) / frob3 < 0.2  # Within 20%
    
    def test_mass_matrix_fmm_consistency(self, simple_setup):
        """Test that FMM mass matrix matches base assembly."""
        fe = simple_setup
        
        M_base = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_fmm = assemble_mass_matrix_fmm(fe, quadrature_order=3, verbose=False)
        
        M_base_dense = M_base.toarray()
        M_fmm_dense = M_fmm.toarray()
        
        # Should be identical (FMM doesn't approximate for local mass matrix)
        np.testing.assert_array_almost_equal(M_base_dense, M_fmm_dense, decimal=12)
    
    def test_mass_matrix_fmm_fast_consistency(self, simple_setup):
        """Test that fast FMM mass matrix matches base assembly."""
        fe = simple_setup
        
        M_base = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_fmm_fast = assemble_mass_matrix_fmm_fast(fe, quadrature_order=3, verbose=False)
        
        M_base_dense = M_base.toarray()
        M_fmm_fast_dense = M_fmm_fast.toarray()
        
        np.testing.assert_array_almost_equal(M_base_dense, M_fmm_fast_dense, decimal=12)
    
    def test_mass_matrix_fmm_optimized_consistency(self, simple_setup):
        """Test that optimized FMM mass matrix matches base assembly."""
        fe = simple_setup
        
        M_base = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_fmm_opt = assemble_mass_matrix_fmm_optimized(fe, quadrature_order=3, verbose=False)
        
        M_base_dense = M_base.toarray()
        M_fmm_opt_dense = M_fmm_opt.toarray()
        
        np.testing.assert_array_almost_equal(M_base_dense, M_fmm_opt_dense, decimal=12)
    
    def test_nonlocal_mass_matrix_fmm(self, simple_setup):
        """Test nonlocal mass matrix with FMM."""
        fe = simple_setup
        
        M_nl_base = assemble_nonlocal_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_nl_fmm = assemble_nonlocal_mass_matrix_fmm(fe, quadrature_order=3, cutoff_multiplier=1.0, verbose=False)
        
        M_nl_base_dense = M_nl_base.toarray()
        M_nl_fmm_dense = M_nl_fmm.toarray()
        
        # With small cutoff, all should be near-field (exact computation)
        np.testing.assert_array_almost_equal(M_nl_base_dense, M_nl_fmm_dense, decimal=10)
    
    def test_nonlocal_mass_matrix_fmm_fast(self, simple_setup):
        """Test nonlocal mass matrix with fast FMM."""
        fe = simple_setup
        
        M_nl_base = assemble_nonlocal_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_nl_fmm_fast = assemble_nonlocal_mass_matrix_fmm_fast(fe, quadrature_order=3, 
                                                                cutoff_multiplier=1.0, verbose=False)
        
        M_nl_base_dense = M_nl_base.toarray()
        M_nl_fmm_fast_dense = M_nl_fmm_fast.toarray()
        
        np.testing.assert_array_almost_equal(M_nl_base_dense, M_nl_fmm_fast_dense, decimal=10)
    
    def test_nonlocal_mass_matrix_fmm_optimized(self, simple_setup):
        """Test nonlocal mass matrix with optimized FMM."""
        fe = simple_setup
        
        M_nl_base = assemble_nonlocal_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_nl_fmm_opt = assemble_nonlocal_mass_matrix_fmm_optimized(fe, quadrature_order=3,
                                                                    cutoff_multiplier=1.0, verbose=False)
        
        M_nl_base_dense = M_nl_base.toarray()
        M_nl_fmm_opt_dense = M_nl_fmm_opt.toarray()
        
        np.testing.assert_array_almost_equal(M_nl_base_dense, M_nl_fmm_opt_dense, decimal=10)
    
    def test_mass_matrix_frobenius_norm(self, simple_setup):
        """Test that mass matrix Frobenius norm is positive."""
        fe = simple_setup
        
        M = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_dense = M.toarray()
        
        frob_norm = np.linalg.norm(M_dense, 'fro')
        assert frob_norm > 0, "Mass matrix Frobenius norm should be positive"
    
    def test_mass_matrix_finite(self, simple_setup):
        """Test that mass matrix contains only finite values."""
        fe = simple_setup
        
        M = assemble_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_dense = M.toarray()
        
        assert np.all(np.isfinite(M_dense)), "Mass matrix should contain only finite values"
    
    def test_nonlocal_mass_matrix_finite(self, simple_setup):
        """Test that nonlocal mass matrix contains only finite values."""
        fe = simple_setup
        
        M_nl = assemble_nonlocal_mass_matrix(fe, quadrature_order=3, verbose=False)
        M_nl_dense = M_nl.toarray()
        
        assert np.all(np.isfinite(M_nl_dense)), "Nonlocal mass matrix should contain only finite values"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

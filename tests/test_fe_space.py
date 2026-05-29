"""
Test suite for P1 finite element space.

Tests include:
- Mesh initialization and basic properties
- Reference element basis functions
- P1 FE space initialization and DOF management
- Partition of unity (basis functions sum to 1)
- Basis orthogonality (basis function i = 1 at node i, 0 at other nodes)
- Jacobian validity (determinant > 0)
- Reference ↔ physical coordinate mapping round-trip
"""

import numpy as np
import pytest
from src.nonlocalpde.fe import generate_mesh, TriangleMesh, ReferenceTriangle, P1Space


class TestReferenceTriangle:
    """Tests for the reference triangle element."""
    
    def test_basis_at_vertices(self):
        """Test that basis functions are orthogonal at vertices."""
        # Vertices of reference triangle
        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        
        for i, (xi, eta) in enumerate(vertices):
            N1, N2, N3 = ReferenceTriangle.basis(xi, eta)
            N = np.array([N1, N2, N3])
            
            expected = np.zeros(3)
            expected[i] = 1.0
            
            np.testing.assert_array_almost_equal(N, expected, decimal=10,
                err_msg=f"Basis orthogonality failed at vertex {i}")
    
    def test_partition_of_unity(self):
        """Test that basis functions sum to 1 everywhere."""
        # Random points in the reference triangle
        np.random.seed(42)
        for _ in range(50):
            xi = np.random.uniform(0, 1)
            eta = np.random.uniform(0, 1 - xi)  # Ensure point is in triangle
            
            N1, N2, N3 = ReferenceTriangle.basis(xi, eta)
            total = N1 + N2 + N3
            
            np.testing.assert_almost_equal(total, 1.0, decimal=10,
                err_msg=f"Partition of unity failed at ({xi}, {eta})")
    
    def test_basis_vector_shape(self):
        """Test basis_vector returns correct shape."""
        xi = np.array([0.1, 0.2, 0.3])
        eta = np.array([0.1, 0.2, 0.1])
        
        N = ReferenceTriangle.basis_vector(xi, eta)
        assert N.shape == (3, 3), f"Expected shape (3, 3), got {N.shape}"
    
    def test_grad_basis(self):
        """Test that gradients are constant for P1."""
        grad_N1, grad_N2, grad_N3 = ReferenceTriangle.grad_basis()
        
        np.testing.assert_array_equal(grad_N1, np.array([-1.0, -1.0]))
        np.testing.assert_array_equal(grad_N2, np.array([1.0, 0.0]))
        np.testing.assert_array_equal(grad_N3, np.array([0.0, 1.0]))
    
    def test_quadrature_order_1(self):
        """Test 1-point quadrature rule."""
        points, weights = ReferenceTriangle.quadrature_points_weights(1)
        
        assert points.shape == (1, 2)
        assert weights.shape == (1,)
        assert np.isclose(weights[0], 0.5)  # Reference area = 0.5
        
        # 1-point rule: centroid
        np.testing.assert_array_almost_equal(points[0], [1/3, 1/3])
    
    def test_quadrature_order_3(self):
        """Test 3-point quadrature rule."""
        points, weights = ReferenceTriangle.quadrature_points_weights(3)
        
        assert points.shape == (3, 2)
        assert weights.shape == (3,)
        assert np.isclose(np.sum(weights), 0.5)  # Total weight = area
    
    def test_quadrature_order_7(self):
        """Test 7-point quadrature rule."""
        points, weights = ReferenceTriangle.quadrature_points_weights(7)
        
        assert points.shape == (7, 2)
        assert weights.shape == (7,)
        assert np.isclose(np.sum(weights), 0.5)  # Total weight = area
    
    def test_quadrature_integration_constant(self):
        """Test that quadrature correctly integrates constant functions."""
        for order in [1, 3, 7]:
            points, weights = ReferenceTriangle.quadrature_points_weights(order)
            
            # Integral of 1 over reference triangle = 0.5
            integral = np.sum(weights)
            np.testing.assert_almost_equal(integral, 0.5, decimal=10,
                err_msg=f"Quadrature order {order} fails for constant")
    
    def test_quadrature_invalid_order(self):
        """Test that invalid quadrature orders raise an error."""
        with pytest.raises(ValueError):
            ReferenceTriangle.quadrature_points_weights(5)


class TestTriangleMesh:
    """Tests for the TriangleMesh class."""
    
    @pytest.fixture
    def simple_mesh_data(self):
        """Create a simple triangular mesh with 3 nodes and 1 element."""
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        tri_output = generate_mesh(points)
        return tri_output
    
    def test_mesh_init(self, simple_mesh_data):
        """Test mesh initialization."""
        mesh = TriangleMesh(simple_mesh_data)
        
        assert mesh.num_nodes >= 3
        assert mesh.num_elements >= 1
        assert mesh.vertices.shape == (mesh.num_nodes, 2)
        assert mesh.elements.shape == (mesh.num_elements, 3)
    
    def test_get_element_vertices(self, simple_mesh_data):
        """Test extracting vertices of an element."""
        mesh = TriangleMesh(simple_mesh_data)
        
        vertices, node_indices = mesh.get_element_vertices(0)
        
        assert vertices.shape == (3, 2)
        assert node_indices.shape == (3,)
        assert len(np.unique(node_indices)) == 3  # Three distinct nodes
    
    def test_boundary_edges(self, simple_mesh_data):
        """Test boundary edge extraction."""
        mesh = TriangleMesh(simple_mesh_data)
        
        boundary = mesh.get_boundary_edges()
        
        assert boundary.ndim == 2
        assert boundary.shape[1] == 2
        # For a simple triangle mesh, boundary should form a closed loop


class TestP1Space:
    """Tests for the P1Space class."""
    
    @pytest.fixture
    def p1_space_simple(self):
        """Create a P1 space on a simple single-element mesh."""
        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        tri_output = generate_mesh(points)
        mesh = TriangleMesh(tri_output)
        return P1Space(mesh)
    
    def test_initialization(self, p1_space_simple):
        """Test P1Space initialization."""
        fe = p1_space_simple
        
        assert fe.num_dofs == fe.mesh.num_nodes
        assert fe.num_dofs >= 3
    
    def test_element_dofs(self, p1_space_simple):
        """Test DOF retrieval for an element."""
        fe = p1_space_simple
        
        dofs = fe.get_element_dofs(0)
        
        assert dofs.shape == (3,)
        assert len(np.unique(dofs)) == 3  # Three distinct DOFs
    
    def test_jacobian_validity(self, p1_space_simple):
        """Test that Jacobians have positive determinants."""
        fe = p1_space_simple
        
        for elem_idx in range(fe.mesh.num_elements):
            J, jac_det, J_inv = fe.jacobian(elem_idx)
            
            # Jacobian should be 2×2
            assert J.shape == (2, 2)
            assert J_inv.shape == (2, 2)
            
            # Determinant should be positive (valid mesh orientation)
            assert jac_det > 0, f"Element {elem_idx} has negative Jacobian determinant"
            
            # J * J_inv should be identity
            product = J @ J_inv
            np.testing.assert_array_almost_equal(product, np.eye(2), decimal=10)
    
    def test_jacobian_det_consistency(self, p1_space_simple):
        """Test consistency of jacobian_det and jacobian_dets methods."""
        fe = p1_space_simple
        
        dets_single = np.array([fe.jacobian_det(i) for i in range(fe.mesh.num_elements)])
        dets_batch = fe.jacobian_dets()
        
        np.testing.assert_array_almost_equal(dets_single, dets_batch)
    
    def test_reference_to_physical_mapping(self, p1_space_simple):
        """Test reference to physical coordinate mapping."""
        fe = p1_space_simple
        
        # Map reference vertices to physical vertices
        vertices_ref = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        vertices_phys_expected = fe.mesh.vertices[fe.mesh.elements[0]]
        
        for i, (xi, eta) in enumerate(vertices_ref):
            x, y = fe.reference_to_physical(0, xi, eta)
            
            np.testing.assert_array_almost_equal(
                [x, y], vertices_phys_expected[i], decimal=10,
                err_msg=f"Reference-to-physical mapping failed for reference vertex {i}")
    
    def test_physical_to_reference_mapping(self, p1_space_simple):
        """Test physical to reference coordinate mapping."""
        fe = p1_space_simple
        
        # Get physical vertices
        vertices_phys = fe.mesh.vertices[fe.mesh.elements[0]]
        vertices_ref_expected = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        
        for i, (x, y) in enumerate(vertices_phys):
            xi, eta = fe.physical_to_reference(0, x, y)
            
            np.testing.assert_array_almost_equal(
                [xi, eta], vertices_ref_expected[i], decimal=10,
                err_msg=f"Physical-to-reference mapping failed for physical vertex {i}")
    
    def test_coordinate_mapping_roundtrip(self, p1_space_simple):
        """Test that reference → physical → reference mapping is consistent."""
        fe = p1_space_simple
        
        np.random.seed(42)
        for _ in range(20):
            xi_orig = np.random.uniform(0, 1)
            eta_orig = np.random.uniform(0, 1 - xi_orig)
            
            # ref → phys → ref
            x, y = fe.reference_to_physical(0, xi_orig, eta_orig)
            xi_new, eta_new = fe.physical_to_reference(0, x, y)
            
            np.testing.assert_array_almost_equal(
                [xi_new, eta_new], [xi_orig, eta_orig], decimal=10,
                err_msg=f"Round-trip mapping failed at ({xi_orig}, {eta_orig})")
    
    def test_basis_partition_of_unity(self, p1_space_simple):
        """Test that basis functions sum to 1 on physical element."""
        fe = p1_space_simple
        
        np.random.seed(42)
        for _ in range(20):
            # Random reference point in triangle
            xi = np.random.uniform(0, 1)
            eta = np.random.uniform(0, 1 - xi)
            
            # Convert to physical
            x, y = fe.reference_to_physical(0, xi, eta)
            
            # Evaluate basis on physical element
            N = fe.eval_basis(0, x, y)
            total = np.sum(N)
            
            np.testing.assert_almost_equal(total, 1.0, decimal=10,
                err_msg=f"Partition of unity failed at physical ({x}, {y})")
    
    def test_basis_orthogonality(self, p1_space_simple):
        """Test that basis functions are orthogonal at nodes."""
        fe = p1_space_simple
        
        vertices_phys = fe.mesh.vertices[fe.mesh.elements[0]]
        
        for i, (x, y) in enumerate(vertices_phys):
            N = fe.eval_basis(0, x, y)
            
            expected = np.zeros(3)
            expected[i] = 1.0
            
            np.testing.assert_array_almost_equal(N, expected, decimal=10,
                err_msg=f"Basis orthogonality failed at physical node {i}")
    
    def test_grad_basis_shape(self, p1_space_simple):
        """Test that eval_grad_basis returns correct shape."""
        fe = p1_space_simple
        
        grad_N = fe.eval_grad_basis(0)
        
        assert grad_N.shape == (2, 3), f"Expected shape (2, 3), got {grad_N.shape}"
    
    def test_quadrature_at_element(self, p1_space_simple):
        """Test quadrature point generation at an element."""
        fe = p1_space_simple
        
        for order in [1, 3, 7]:
            qp, qw = fe.quadrature_points_weights(0, order=order)
            
            # All quadrature points should be in or near the element
            assert qp.shape[1] == 2
            assert qw.shape == (qp.shape[0],)
            
            # Weights should be scaled by Jacobian
            jac_det = fe.jacobian_det(0)
            expected_sum = 0.5 * jac_det  # Reference area * det(J)
            actual_sum = np.sum(qw)
            
            np.testing.assert_almost_equal(actual_sum, expected_sum, decimal=10,
                err_msg=f"Quadrature weight sum mismatch at order {order}")
    
    def test_eval_basis_at_quadrature(self, p1_space_simple):
        """Test basis evaluation at quadrature points."""
        fe = p1_space_simple
        
        for order in [1, 3, 7]:
            basis_vals, weights = fe.eval_basis_at_quadrature(0, order=order)
            
            assert basis_vals.shape[0] == len(weights)
            assert basis_vals.shape[1] == 3
            
            # Check partition of unity at quadrature points
            for q in range(basis_vals.shape[0]):
                total = np.sum(basis_vals[q, :])
                np.testing.assert_almost_equal(total, 1.0, decimal=10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

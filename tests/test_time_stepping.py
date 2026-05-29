"""
Tests for time-stepping solver (TimeStepper class).

Tests cover:
- Matrix assembly and LU factorization setup
- Individual time steps and solution evolution
- Full solve integration
- Solution history and accessor methods
- Physical properties (finite values, bounds)
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.nonlocalpde.fe import generate_mesh, TriangleMesh, P1Space
from src.nonlocalpde.time_stepping import TimeStepper


class TestTimeStepperSetup:
    """Test TimeStepper initialization and matrix setup."""
    
    @pytest.fixture
    def simple_mesh(self):
        """Create a simple mesh for testing."""
        boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]
        tri_output = generate_mesh(boundary_points, max_area=0.1)
        return TriangleMesh(tri_output)
    
    @pytest.fixture
    def fe_space(self, simple_mesh):
        """Create P1 FE space."""
        return P1Space(simple_mesh)
    
    def gaussian_kernel(self, dx, dy, lengthscale=0.3):
        """Simple Gaussian kernel."""
        r_sq = dx**2 + dy**2
        return np.exp(-r_sq / (lengthscale**2)) / (np.pi * lengthscale**2)
    
    def initial_condition(self, x, y):
        """Initial condition: Gaussian pulse at center."""
        return np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / (2 * 0.1**2))
    
    def test_initialization(self, fe_space):
        """Test that TimeStepper initializes without errors."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_func=self.gaussian_kernel,
            dt=0.01,
            t_end=1.0,
            initial_condition_func=self.initial_condition,
            verbose=False
        )
        
        assert stepper.current_time == 0.0
        assert stepper.current_solution is not None
        assert len(stepper.current_solution) == fe_space.num_dofs
        assert len(stepper.solution_history) == 1  # Initial condition stored
    
    def test_matrix_assembly(self, fe_space):
        """Test that matrices M and A are assembled correctly."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_func=self.gaussian_kernel,
            dt=0.01,
            t_end=0.1,
            initial_condition_func=self.initial_condition,
            verbose=False
        )
        
        # Check mass matrix
        assert stepper.M.shape == (fe_space.num_dofs, fe_space.num_dofs)
        assert stepper.M.nnz > 0
        assert np.all(np.isfinite(stepper.M.data))
        
        # Check stiffness matrix
        assert stepper.A.shape == (fe_space.num_dofs, fe_space.num_dofs)
        assert stepper.A.nnz > 0
        assert np.all(np.isfinite(stepper.A.data))
        
        # Check LU factorization exists
        assert stepper.lu_factor is not None
    
    def test_mass_matrix_is_symmetric(self, fe_space):
        """Test that mass matrix is symmetric."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_func=self.gaussian_kernel,
            dt=0.01,
            t_end=0.1,
            initial_condition_func=self.initial_condition,
            verbose=False
        )
        
        M = stepper.M
        diff_data = (M - M.T).data
        M_diff = np.abs(diff_data).max() if diff_data.size else 0.0
        assert M_diff < 1e-12, "Mass matrix should be symmetric"
    
    def test_initial_condition_applied(self, fe_space):
        """Test that initial condition is correctly applied."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_func=self.gaussian_kernel,
            dt=0.01,
            t_end=0.1,
            initial_condition_func=self.initial_condition,
            verbose=False
        )
        
        # Get computed initial condition
        u0 = stepper.current_solution
        
        # Compare with manually computed IC
        vertices = fe_space.mesh.vertices
        u0_manual = np.array([self.initial_condition(v[0], v[1]) for v in vertices])
        
        np.testing.assert_allclose(u0, u0_manual, rtol=1e-10)


class TestTimeSteppingAdvance:
    """Test time-stepping advance and solution evolution."""
    
    @pytest.fixture
    def stepper(self):
        """Create a TimeStepper instance for testing."""
        boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]
        tri_output = generate_mesh(boundary_points, max_area=0.1)
        mesh = TriangleMesh(tri_output)
        fe_space = P1Space(mesh)
        
        def gaussian_kernel(dx, dy):
            r_sq = dx**2 + dy**2
            return np.exp(-r_sq / (0.3**2)) / (np.pi * 0.3**2)
        
        def initial_condition(x, y):
            return np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / (2 * 0.1**2))
        
        return TimeStepper(
            fe_space=fe_space,
            kernel_func=gaussian_kernel,
            dt=0.01,
            t_end=0.1,
            initial_condition_func=initial_condition,
            verbose=False
        )
    
    def test_single_step(self, stepper):
        """Test a single time step."""
        t_before = stepper.current_time
        u_before = stepper.current_solution.copy()
        
        stepper.step()
        
        # Time should advance
        assert stepper.current_time == t_before + stepper.dt
        
        # Solution should change
        assert not np.allclose(stepper.current_solution, u_before)
        
        # Solution should be finite
        assert np.all(np.isfinite(stepper.current_solution))
        
        # History should be updated
        assert len(stepper.solution_history) == 2
    
    def test_multiple_steps(self, stepper):
        """Test multiple time steps."""
        initial_time = stepper.current_time
        num_steps = 5
        
        for _ in range(num_steps):
            stepper.step()
        
        expected_time = initial_time + num_steps * stepper.dt
        np.testing.assert_allclose(stepper.current_time, expected_time, rtol=1e-10)
        
        assert len(stepper.solution_history) == num_steps + 1  # +1 for initial
    
    def test_solution_finiteness(self, stepper):
        """Test that solution remains finite during stepping."""
        for _ in range(50):
            stepper.step()
            assert np.all(np.isfinite(stepper.current_solution)), \
                "Solution contains non-finite values"


class TestSolveIntegration:
    """Test full time-stepping integration."""
    
    @pytest.fixture
    def stepper(self):
        """Create a TimeStepper for a short time interval."""
        boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]
        tri_output = generate_mesh(boundary_points, max_area=0.1)
        mesh = TriangleMesh(tri_output)
        fe_space = P1Space(mesh)
        
        def gaussian_kernel(dx, dy):
            r_sq = dx**2 + dy**2
            return np.exp(-r_sq / (0.3**2)) / (np.pi * 0.3**2)
        
        def initial_condition(x, y):
            return np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / (2 * 0.1**2))
        
        return TimeStepper(
            fe_space=fe_space,
            kernel_func=gaussian_kernel,
            dt=0.01,
            t_end=0.2,  # 20 steps
            initial_condition_func=initial_condition,
            verbose=False
        )
    
    def test_full_solve(self, stepper):
        """Test full time integration."""
        stepper.solve(verbose_steps=100)  # No verbose output
        
        # Check that integration completed
        num_steps = int(np.round(stepper.t_end / stepper.dt))
        assert len(stepper.solution_history) == num_steps + 1  # +1 for initial
        
        # Check final time
        np.testing.assert_allclose(stepper.current_time, stepper.t_end, rtol=1e-10)
        
        # Check all solutions are finite
        for t, u in stepper.solution_history:
            assert np.all(np.isfinite(u)), f"Non-finite solution at t={t}"


class TestSolutionAccessors:
    """Test solution history and accessor methods."""
    
    @pytest.fixture
    def stepper_with_history(self):
        """Create a stepper, solve, and return with history."""
        boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]
        tri_output = generate_mesh(boundary_points, max_area=0.1)
        mesh = TriangleMesh(tri_output)
        fe_space = P1Space(mesh)
        
        def gaussian_kernel(dx, dy):
            r_sq = dx**2 + dy**2
            return np.exp(-r_sq / (0.3**2)) / (np.pi * 0.3**2)
        
        def initial_condition(x, y):
            return np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / (2 * 0.1**2))
        
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_func=gaussian_kernel,
            dt=0.05,
            t_end=0.2,
            initial_condition_func=initial_condition,
            verbose=False
        )
        
        stepper.solve(verbose_steps=100)
        return stepper
    
    def test_get_times(self, stepper_with_history):
        """Test retrieving time array."""
        times = stepper_with_history.get_times()
        
        assert isinstance(times, np.ndarray)
        assert times[0] == 0.0
        assert np.allclose(times[-1], stepper_with_history.t_end, rtol=1e-10)
        assert np.all(np.diff(times) > 0), "Times should be increasing"
    
    def test_get_all_solutions(self, stepper_with_history):
        """Test retrieving all solutions."""
        all_u = stepper_with_history.get_all_solutions()
        times = stepper_with_history.get_times()
        
        assert len(all_u) == len(times)
        assert all(len(u) == stepper_with_history.num_dofs for u in all_u)
    
    def test_get_solution(self, stepper_with_history):
        """Test retrieving solution at specific time index."""
        u0 = stepper_with_history.get_solution(0)
        u_end = stepper_with_history.get_solution(-1)
        
        assert len(u0) == stepper_with_history.num_dofs
        assert len(u_end) == stepper_with_history.num_dofs
        
        # Getting solution should return a copy, not reference
        u0_copy = stepper_with_history.get_solution(0)
        u0_copy[0] = 999
        u0_verify = stepper_with_history.get_solution(0)
        assert u0_verify[0] != 999, "Should return a copy, not reference"
    
    def test_get_solution_index_bounds(self, stepper_with_history):
        """Test that get_solution respects index bounds."""
        num_solutions = len(stepper_with_history.solution_history)
        
        with pytest.raises(IndexError):
            stepper_with_history.get_solution(num_solutions)
        
        with pytest.raises(IndexError):
            stepper_with_history.get_solution(-num_solutions - 1)
    
    def test_get_solution_at_time(self, stepper_with_history):
        """Test retrieving solution at closest time point."""
        times = stepper_with_history.get_times()
        target_time = times[len(times) // 2]
        
        u = stepper_with_history.get_solution_at_time(target_time)
        assert u is not None
        assert len(u) == stepper_with_history.num_dofs
        
        # Non-existent time should return None
        u_nonexistent = stepper_with_history.get_solution_at_time(999.0)
        assert u_nonexistent is None
    
    def test_get_solution_at_point(self, stepper_with_history):
        """Test retrieving solution time series at a mesh point."""
        mesh = stepper_with_history.fe_space.mesh
        
        # Try point at domain center
        u_series = stepper_with_history.get_solution_at_point(0.5, 0.5)
        
        assert len(u_series) == len(stepper_with_history.get_times())
        assert np.all(np.isfinite(u_series))
    
    def test_get_current_solution(self, stepper_with_history):
        """Test retrieving current solution."""
        u_current = stepper_with_history.get_current_solution()
        u_last = stepper_with_history.solution_history[-1][1]
        
        np.testing.assert_allclose(u_current, u_last)
        
        # Should be a copy
        u_current[0] = 999
        u_verify = stepper_with_history.get_current_solution()
        assert u_verify[0] != 999
    
    def test_get_current_time(self, stepper_with_history):
        """Test retrieving current time."""
        t_current = stepper_with_history.get_current_time()
        np.testing.assert_allclose(t_current, stepper_with_history.t_end, rtol=1e-10)


class TestPhysicalProperties:
    """Test physical properties of solutions."""
    
    @pytest.fixture
    def stepper(self):
        """Create a small stepper for property tests."""
        boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]
        tri_output = generate_mesh(boundary_points, max_area=0.15)
        mesh = TriangleMesh(tri_output)
        fe_space = P1Space(mesh)
        
        def gaussian_kernel(dx, dy):
            r_sq = dx**2 + dy**2
            return np.exp(-r_sq / (0.3**2)) / (np.pi * 0.3**2)
        
        def initial_condition(x, y):
            return 1.0 + 0.1 * np.sin(np.pi * x) * np.sin(np.pi * y)
        
        return TimeStepper(
            fe_space=fe_space,
            kernel_func=gaussian_kernel,
            dt=0.01,
            t_end=0.1,
            initial_condition_func=initial_condition,
            verbose=False
        )
    
    def test_solution_bounds(self, stepper):
        """Test that solutions remain within reasonable bounds."""
        stepper.solve(verbose_steps=100)
        
        all_u = stepper.get_all_solutions()
        all_u_array = np.hstack([u for u in all_u])
        
        # All solutions should be finite
        assert np.all(np.isfinite(all_u_array))
        
        # With Gaussian kernel and IC ~[0.9, 1.1], solutions shouldn't explode
        assert np.min(all_u_array) > -10
        assert np.max(all_u_array) < 10
    
    def test_solution_norm_evolution(self, stepper):
        """Test that solution norms evolve smoothly."""
        stepper.solve(verbose_steps=100)
        
        times = stepper.get_times()
        all_u = stepper.get_all_solutions()
        norms = np.array([np.linalg.norm(u) for u in all_u])
        
        # Norms should be positive and finite
        assert np.all(norms > 0)
        assert np.all(np.isfinite(norms))


class TestMultiFunctionTimeStepper:
    """Test multi-function time-stepping (coupled systems)."""
    
    @pytest.fixture
    def simple_mesh(self):
        """Create a simple mesh for testing."""
        boundary_points = [[0, 0], [1, 0], [1, 1], [0, 1]]
        tri_output = generate_mesh(boundary_points, max_area=0.15)
        return TriangleMesh(tri_output)
    
    @pytest.fixture
    def fe_space(self, simple_mesh):
        """Create P1 FE space."""
        return P1Space(simple_mesh)
    
    def kernel_1(self, dx, dy):
        """First kernel: Gaussian with short lengthscale."""
        r_sq = dx**2 + dy**2
        return np.exp(-r_sq / (0.25**2)) / (np.pi * 0.25**2)
    
    def kernel_2(self, dx, dy):
        """Second kernel: Gaussian with longer lengthscale."""
        r_sq = dx**2 + dy**2
        return np.exp(-r_sq / (0.4**2)) / (np.pi * 0.4**2)
    
    def ic_1(self, x, y):
        """Initial condition for first function."""
        return np.exp(-((x - 0.3)**2 + (y - 0.3)**2) / (2 * 0.1**2))
    
    def ic_2(self, x, y):
        """Initial condition for second function."""
        return np.exp(-((x - 0.7)**2 + (y - 0.7)**2) / (2 * 0.1**2))
    
    def test_two_function_initialization(self, fe_space):
        """Test initialization of two-function system."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        assert stepper.num_functions == 2
        assert stepper.block_num_dofs == 2 * fe_space.num_dofs
        assert len(stepper.current_solution) == stepper.block_num_dofs
        assert stepper.current_time == 0.0
    
    def test_block_matrix_shapes(self, fe_space):
        """Test that block matrices have correct shapes."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        # Block matrices should be (2*num_dofs) x (2*num_dofs)
        expected_size = 2 * fe_space.num_dofs
        assert stepper.M_block.shape == (expected_size, expected_size)
        assert stepper.A_block.shape == (expected_size, expected_size)
    
    def test_block_mass_matrix_is_block_diagonal(self, fe_space):
        """Test that mass matrix has block-diagonal structure."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        N = fe_space.num_dofs
        M_block = stepper.M_block.tocsr()
        
        # Extract blocks
        M11 = M_block[0:N, 0:N].toarray()
        M12 = M_block[0:N, N:2*N].toarray()
        M21 = M_block[N:2*N, 0:N].toarray()
        M22 = M_block[N:2*N, N:2*N].toarray()
        
        # Off-diagonal blocks should be zero
        np.testing.assert_allclose(M12, 0, atol=1e-14)
        np.testing.assert_allclose(M21, 0, atol=1e-14)
        
        # Diagonal blocks should be identical (both are M_local)
        np.testing.assert_allclose(M11, M22, rtol=1e-10)
    
    def test_coupling_structure_in_stiffness(self, fe_space):
        """Test that stiffness matrix encodes coupling (each f_i depends on sum)."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        N = fe_space.num_dofs
        A_block = stepper.A_block.tocsr()
        
        # Extract blocks: A_block[i*N:(i+1)*N, j*N:(j+1)*N] should be A_i for all j
        A11 = A_block[0:N, 0:N].toarray()
        A12 = A_block[0:N, N:2*N].toarray()
        A21 = A_block[N:2*N, 0:N].toarray()
        A22 = A_block[N:2*N, N:2*N].toarray()
        
        # Row 0: Both columns should contain A_1 (coupling)
        np.testing.assert_allclose(A11, A12, rtol=1e-10)
        
        # Row 1: Both columns should contain A_2 (coupling)
        np.testing.assert_allclose(A21, A22, rtol=1e-10)
        
        # But A_1 ≠ A_2 (different kernels)
        assert not np.allclose(A11, A21, rtol=0.5), \
            "Different kernels should give different matrices"
    
    def test_initial_conditions_applied_correctly(self, fe_space):
        """Test that initial conditions are correctly applied to each function."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        N = fe_space.num_dofs
        u_block = stepper.current_solution
        
        # Extract components
        f1_0 = u_block[0:N]
        f2_0 = u_block[N:2*N]
        
        # Compute expected initial conditions
        vertices = fe_space.mesh.vertices
        f1_expected = np.array([self.ic_1(v[0], v[1]) for v in vertices])
        f2_expected = np.array([self.ic_2(v[0], v[1]) for v in vertices])
        
        np.testing.assert_allclose(f1_0, f1_expected, rtol=1e-10)
        np.testing.assert_allclose(f2_0, f2_expected, rtol=1e-10)
    
    def test_extraction_method_get_solution_k(self, fe_space):
        """Test get_solution_k() extraction method."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.05,
            num_functions=2,
            verbose=False
        )
        
        stepper.solve(verbose_steps=100)
        
        # Extract initial solutions
        f1_0_extracted = stepper.get_solution_k(0, k=0)
        f2_0_extracted = stepper.get_solution_k(0, k=1)
        
        # Extract via full solution
        u0_full = stepper.get_solution(0)
        N = fe_space.num_dofs
        f1_0_manual = u0_full[0:N]
        f2_0_manual = u0_full[N:2*N]
        
        np.testing.assert_allclose(f1_0_extracted, f1_0_manual)
        np.testing.assert_allclose(f2_0_extracted, f2_0_manual)
    
    def test_extraction_method_get_solution_k_at_time(self, fe_space):
        """Test get_solution_k_at_time() extraction method."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        stepper.solve(verbose_steps=100)
        
        times = stepper.get_times()
        mid_time = times[len(times) // 2]
        
        f1_mid = stepper.get_solution_k_at_time(mid_time, k=0)
        f2_mid = stepper.get_solution_k_at_time(mid_time, k=1)
        
        assert f1_mid is not None and len(f1_mid) == fe_space.num_dofs
        assert f2_mid is not None and len(f2_mid) == fe_space.num_dofs
    
    def test_extraction_method_get_all_solutions_k(self, fe_space):
        """Test get_all_solutions_k() extraction method."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        stepper.solve(verbose_steps=100)
        
        all_f1 = stepper.get_all_solutions_k(k=0)
        all_f2 = stepper.get_all_solutions_k(k=1)
        
        times = stepper.get_times()
        
        assert len(all_f1) == len(times)
        assert len(all_f2) == len(times)
        assert all(len(u) == fe_space.num_dofs for u in all_f1)
        assert all(len(u) == fe_space.num_dofs for u in all_f2)
    
    def test_solution_at_point_with_function_index(self, fe_space):
        """Test get_solution_at_point() with function index parameter."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        stepper.solve(verbose_steps=100)
        
        # Get time series at (0.5, 0.5) for each function
        ts_f1 = stepper.get_solution_at_point(0.5, 0.5, k=0)
        ts_f2 = stepper.get_solution_at_point(0.5, 0.5, k=1)
        
        times = stepper.get_times()
        
        assert len(ts_f1) == len(times)
        assert len(ts_f2) == len(times)
        assert np.all(np.isfinite(ts_f1))
        assert np.all(np.isfinite(ts_f2))
    
    def test_multi_step_evolution(self, fe_space):
        """Test that multi-function system evolves correctly."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        # Take a few steps
        for _ in range(5):
            stepper.step()
        
        # All solutions should be finite
        for t, u_block in stepper.solution_history:
            assert np.all(np.isfinite(u_block))
        
        # Current time should be updated
        assert stepper.current_time == 0.05
        
        # Solution history should have correct length
        assert len(stepper.solution_history) == 6  # 5 steps + initial
    
    def test_backward_compatibility_single_function(self, fe_space):
        """Test that single-function mode (m=1) works like original TimeStepper."""
        def kernel_single(dx, dy):
            r_sq = dx**2 + dy**2
            return np.exp(-r_sq / (0.3**2)) / (np.pi * 0.3**2)
        
        def ic_single(x, y):
            return np.exp(-((x - 0.5)**2 + (y - 0.5)**2) / (2 * 0.1**2))
        
        # Create single-function stepper (new way, with num_functions=1)
        stepper_multi = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[kernel_single],
            initial_condition_funcs=[ic_single],
            dt=0.01,
            t_end=0.1,
            num_functions=1,
            verbose=False
        )
        
        # Create single-function stepper (old way, with single callable)
        stepper_single = TimeStepper(
            fe_space=fe_space,
            kernel_func=kernel_single,
            initial_condition_func=ic_single,
            dt=0.01,
            t_end=0.1,
            verbose=False
        )
        
        # Run both
        stepper_multi.solve(verbose_steps=100)
        stepper_single.solve(verbose_steps=100)
        
        # Extract solutions
        u_multi = stepper_multi.get_solution(-1)
        u_single = stepper_single.get_solution(-1)
        
        # Should be identical (same mesh, same kernel, same IC, same time stepping)
        # Note: They might differ slightly due to LU factorization numerical differences
        np.testing.assert_allclose(u_multi, u_single, rtol=1e-8)
    
    def test_index_error_on_invalid_k(self, fe_space):
        """Test that invalid function indices raise errors."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2],
            initial_condition_funcs=[self.ic_1, self.ic_2],
            dt=0.01,
            t_end=0.1,
            num_functions=2,
            verbose=False
        )
        
        stepper.solve(verbose_steps=100)
        
        # Invalid k should raise ValueError
        with pytest.raises(ValueError):
            stepper.get_solution_k(0, k=2)  # Only k=0,1 valid
        
        with pytest.raises(ValueError):
            stepper.get_solution_k(0, k=-1)  # Negative k not allowed
        
        with pytest.raises(ValueError):
            stepper.get_solution_at_point(0.5, 0.5, k=3)
    
    def test_auto_detect_num_functions(self, fe_space):
        """Test that num_functions is auto-detected from list lengths."""
        # Should auto-detect m=3
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2, self.kernel_1],
            initial_condition_funcs=[self.ic_1, self.ic_2, self.ic_1],
            dt=0.01,
            t_end=0.05,
            # num_functions not specified - should auto-detect as 3
            verbose=False
        )
        
        assert stepper.num_functions == 3
        assert stepper.block_num_dofs == 3 * fe_space.num_dofs
    
    def test_three_function_system(self, fe_space):
        """Test a 3-function coupled system."""
        stepper = TimeStepper(
            fe_space=fe_space,
            kernel_funcs=[self.kernel_1, self.kernel_2, self.kernel_1],
            initial_condition_funcs=[self.ic_1, self.ic_2, self.ic_1],
            dt=0.01,
            t_end=0.05,
            num_functions=3,
            verbose=False
        )
        
        assert stepper.num_functions == 3
        
        stepper.solve(verbose_steps=100)
        
        # Extract each component
        for k in range(3):
            f_k = stepper.get_solution_k(-1, k)
            assert len(f_k) == fe_space.num_dofs
            assert np.all(np.isfinite(f_k))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

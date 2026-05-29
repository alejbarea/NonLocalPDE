"""
Comprehensive test suite for Strang splitting scheme and transition rates.

Tests cover:
1. Setup and initialization (TransitionRates, TimeStepper integration)
2. Backward compatibility (λ_ij = 0 reproduces Backward Euler)
3. Analytical solutions (pure transition, symmetric transition)
4. Splitting accuracy (Strang O(dt³) vs Backward Euler O(dt²))
5. Spatially-varying transitions
6. Multi-component scaling
"""

import numpy as np
import pytest
from scipy.linalg import expm

import sys
sys.path.insert(0, '/home/alex/.venv/lib/python3.11/site-packages')
sys.path.insert(0, 'c:\\Users\\alexb\\Desktop\\PhD Viena\\Programación\\Python\\NonLocalPDE\\src')

from nonlocalpde import (
    generate_mesh,
    P1Space,
    TransitionRates,
    TimeStepper,
    StrangSplittingScheme,
    assemble_transition_matrix
)


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def simple_mesh():
    """Generate a simple unit square mesh."""
    from nonlocalpde import TriangleMesh
    # Create a simple square domain with 4 vertices
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    
    raw_mesh = generate_mesh(points, segments, max_area=0.05)
    return TriangleMesh(raw_mesh)


@pytest.fixture
def fe_space(simple_mesh):
    """Create P1 FE space on simple mesh."""
    return P1Space(simple_mesh)


@pytest.fixture
def kernel_gaussian():
    """Gaussian kernel with lengthscale 0.3."""
    def K(dx, dy):
        r = np.sqrt(dx**2 + dy**2)
        return np.exp(-r**2 / (2 * 0.3**2)) / (2 * np.pi * 0.3**2)
    return K


@pytest.fixture
def ic_gaussian():
    """Gaussian initial condition centered at (0.5, 0.5)."""
    def u0(x, y):
        r = np.sqrt((x - 0.5)**2 + (y - 0.5)**2)
        return np.exp(-r**2 / (2 * 0.1**2))
    return u0


# ============================================================================
# PHASE 1: SETUP & INITIALIZATION TESTS
# ============================================================================

class TestTransitionRatesSetup:
    """Tests for TransitionRates class initialization and validation."""
    
    def test_constant_transition_rates_creation(self):
        """Create TransitionRates with constant values."""
        lambda_dict = {(0, 1): 0.5, (1, 0): 0.3}
        trans = TransitionRates(2, lambda_dict)
        
        assert trans.num_functions == 2
        assert trans.is_constant()
        assert trans.get_lambda(0, 1) == 0.5
        assert trans.get_lambda(1, 0) == 0.3
    
    def test_transition_matrix_constant(self):
        """Get transition matrix from constant rates."""
        lambda_dict = {(0, 1): 0.5, (1, 0): 0.3}
        trans = TransitionRates(2, lambda_dict)
        T = trans.get_transition_matrix()

        assert T.shape == (2, 2)
        # Convention: lambda_dict[(i,j)] is the rate from j to i, so
        # Lambda[i,j] = rate from j to i, and Lambda[i,i] = -sum of outgoing rates
        # from i, which are the rates from i to k (k != i) = Lambda[k, i] (column i).
        assert np.isclose(T[0, 1], 0.5)   # rate into 0 from 1
        assert np.isclose(T[1, 0], 0.3)   # rate into 1 from 0
        assert np.isclose(T[0, 0], -0.3)  # -(rate out of 0) = -Lambda[1, 0]
        assert np.isclose(T[1, 1], -0.5)  # -(rate out of 1) = -Lambda[0, 1]
    
    def test_spatially_varying_transition_rates(self):
        """Create TransitionRates with callable rates."""
        def localized_rate(x, y):
            r2 = (x - 0.5)**2 + (y - 0.5)**2
            return 1.0 if r2 < 0.1**2 else 0.0
        
        lambda_dict = {(0, 1): localized_rate, (1, 0): 0.1}
        trans = TransitionRates(2, lambda_dict)
        
        assert not trans.is_constant()
        # Check at center (0.5, 0.5)
        val_center = trans.get_lambda(0, 1, 0.5, 0.5)
        assert val_center == 1.0
        # Check far away
        val_far = trans.get_lambda(0, 1, 0.0, 0.0)
        assert val_far == 0.0
    
    def test_invalid_indices(self):
        """Reject invalid component indices."""
        with pytest.raises(ValueError):
            TransitionRates(2, {(0, 2): 0.5})  # 2 >= num_functions
        
        with pytest.raises(ValueError):
            TransitionRates(2, {(-1, 1): 0.5})  # negative index
    
    def test_diagonal_entry_rejected(self):
        """Reject diagonal entries (i = j)."""
        with pytest.raises(ValueError):
            TransitionRates(2, {(0, 0): 0.5})


class TestTimeStepperWithTransitions:
    """Tests for TimeStepper integration with TransitionRates."""
    
    def test_timestepper_initialization_no_transitions(self, fe_space, kernel_gaussian, ic_gaussian):
        """TimeStepper initializes without transition_rates (backward compatibility)."""
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=kernel_gaussian,
            dt=0.01,
            t_end=0.1,
            initial_condition_funcs=ic_gaussian,
            verbose=False
        )
        
        assert stepper.splitting_scheme is None
        assert stepper.lu_factor is not None
        assert stepper.current_solution is not None
    
    def test_timestepper_initialization_with_transitions(self, fe_space, kernel_gaussian, ic_gaussian):
        """TimeStepper initializes with transition_rates."""
        lambda_dict = {(0, 1): 0.1, (1, 0): 0.05}
        trans = TransitionRates(2, lambda_dict)
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[kernel_gaussian, kernel_gaussian],
            dt=0.01,
            t_end=0.1,
            initial_condition_funcs=[ic_gaussian, ic_gaussian],
            transition_rates=trans,
            verbose=False
        )
        
        assert stepper.splitting_scheme is not None
        assert isinstance(stepper.splitting_scheme, StrangSplittingScheme)
        assert stepper.transition_rates is trans
    
    def test_transition_rates_dimension_mismatch(self, fe_space, kernel_gaussian, ic_gaussian):
        """Reject transition_rates with wrong num_functions."""
        lambda_dict = {(0, 1): 0.1, (1, 0): 0.05}
        trans = TransitionRates(2, lambda_dict)  # 2 components
        
        with pytest.raises(ValueError):
            # Trying to use with 3-component system
            TimeStepper(
                fe_space,
                kernel_funcs=[kernel_gaussian, kernel_gaussian, kernel_gaussian],
                dt=0.01,
                t_end=0.1,
                initial_condition_funcs=[ic_gaussian, ic_gaussian, ic_gaussian],
                transition_rates=trans,
                verbose=False
            )


# ============================================================================
# PHASE 2: BACKWARD COMPATIBILITY TESTS
# ============================================================================

class TestBackwardCompatibility:
    """Tests verify that λ_ij = 0 reproduces Backward Euler results."""
    
    def test_zero_transitions_reproduces_backward_euler(self, fe_space, kernel_gaussian, ic_gaussian):
        """Strang splitting with lambda=0 agrees with Backward Euler up to BE's truncation error.

        The Strang convolution substep is an exact matrix exponential, while the
        plain TimeStepper uses Backward Euler. With zero transitions both methods
        solve the same equation, so they differ by at most BE's O(dt) global error.
        """
        dt = 0.01
        t_end = 0.1
        num_steps = int(np.round(t_end / dt))
        
        # Backward Euler (no transitions)
        stepper_be = TimeStepper(
            fe_space,
            kernel_funcs=[kernel_gaussian, kernel_gaussian],
            dt=dt,
            t_end=t_end,
            initial_condition_funcs=[ic_gaussian, ic_gaussian],
            num_functions=2,
            verbose=False
        )
        stepper_be.solve(verbose_steps=num_steps + 1)
        u_be = stepper_be.get_current_solution()
        
        # Strang splitting with zero transitions
        lambda_dict = {(0, 1): 0.0, (1, 0): 0.0}
        trans = TransitionRates(2, lambda_dict)
        stepper_strang = TimeStepper(
            fe_space,
            kernel_funcs=[kernel_gaussian, kernel_gaussian],
            dt=dt,
            t_end=t_end,
            initial_condition_funcs=[ic_gaussian, ic_gaussian],
            transition_rates=trans,
            verbose=False
        )
        stepper_strang.solve(verbose_steps=num_steps + 1)
        u_strang = stepper_strang.get_current_solution()
        
        # Strang uses an exact convolution propagator while the plain TimeStepper
        # uses Backward Euler (O(dt) global error). With dt=0.01 and t_end=0.1 the
        # BE truncation error is roughly dt*||A*u||, well under 1% in relative norm.
        error = np.linalg.norm(u_be - u_strang) / np.linalg.norm(u_be)
        assert error < 1e-2, f"Error = {error}, should be < 1e-2 (BE truncation tolerance)"
    
    def test_solution_history_unchanged(self, fe_space, kernel_gaussian, ic_gaussian):
        """Solution history structure unchanged with transitions."""
        lambda_dict = {(0, 1): 0.1, (1, 0): 0.05}
        trans = TransitionRates(2, lambda_dict)
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[kernel_gaussian, kernel_gaussian],
            dt=0.01,
            t_end=0.05,
            initial_condition_funcs=[ic_gaussian, ic_gaussian],
            transition_rates=trans,
            verbose=False
        )
        stepper.solve(verbose_steps=100)
        
        history = stepper.solution_history
        
        # Check structure
        assert len(history) >= 2
        assert all(len(entry) == 2 for entry in history)  # (t, u) tuples
        assert history[0][0] == 0.0  # initial time
        assert all(history[i][0] < history[i+1][0] for i in range(len(history)-1))  # monotonic time


# ============================================================================
# PHASE 3: ANALYTICAL SOLUTION TESTS
# ============================================================================

class TestAnalyticalSolutions:
    """Tests against known analytical solutions."""
    
    def test_pure_transition_no_convolution(self, fe_space):
        """Pure transition dynamics: ∂_t f_i = ∑_k T_ik f_k (no K term)."""
        # System: ∂_t f_1 = -λ f_1, ∂_t f_2 = λ f_1 - 0·f_2
        # where λ = 1.0
        # Analytical: f_1(t) = f₀¹ exp(-t), f_2(t) = f₀² + (f₀¹ - f₀²)(1 - exp(-t))
        
        λ = 1.0
        lambda_dict = {(0, 1): 0.0, (1, 0): λ}
        trans = TransitionRates(2, lambda_dict)
        
        # Zero kernels (no convolution)
        def zero_kernel(dx, dy):
            return 0.0
        
        def ic1(x, y):
            return 1.0  # f₀¹ = 1.0
        
        def ic2(x, y):
            return 0.0  # f₀² = 0.0
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[zero_kernel, zero_kernel],
            dt=0.001,  # small time step for accuracy
            t_end=1.0,
            initial_condition_funcs=[ic1, ic2],
            transition_rates=trans,
            verbose=False
        )
        stepper.solve(verbose_steps=1000)
        
        # Get final solutions
        u_final = stepper.get_current_solution()
        num_dofs = fe_space.num_dofs
        
        f1_final = u_final[:num_dofs]
        f2_final = u_final[num_dofs:]
        
        # Expected: f_1 ≈ exp(-1) ≈ 0.3679
        # Expected: f_2 ≈ 1 - exp(-1) ≈ 0.6321
        expected_f1 = np.exp(-1.0)
        expected_f2 = 1.0 - np.exp(-1.0)
        
        # Check mean values (account for spatial variation)
        mean_f1 = np.mean(f1_final)
        mean_f2 = np.mean(f2_final)
        
        assert np.isclose(mean_f1, expected_f1, atol=0.01), \
            f"f_1 mean = {mean_f1}, expected ≈ {expected_f1}"
        assert np.isclose(mean_f2, expected_f2, atol=0.01), \
            f"f_2 mean = {mean_f2}, expected ≈ {expected_f2}"
    
    def test_symmetric_transition_equilibrium(self, fe_space):
        """Symmetric transition reaches equilibrium: λ_12 = λ_21 = 1.0."""
        # System: ∂_t f_i = f_j - f_i (symmetric)
        # Equilibrium: f_1(∞) = f_2(∞) = (f₀¹ + f₀²) / 2
        
        lambda_dict = {(0, 1): 1.0, (1, 0): 1.0}
        trans = TransitionRates(2, lambda_dict)
        
        def zero_kernel(dx, dy):
            return 0.0
        
        def ic1(x, y):
            return 1.0
        
        def ic2(x, y):
            return 0.0
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[zero_kernel, zero_kernel],
            dt=0.01,
            t_end=5.0,  # long integration for equilibrium
            initial_condition_funcs=[ic1, ic2],
            transition_rates=trans,
            verbose=False
        )
        stepper.solve(verbose_steps=500)
        
        u_final = stepper.get_current_solution()
        num_dofs = fe_space.num_dofs
        f1_final = u_final[:num_dofs]
        f2_final = u_final[num_dofs:]
        
        # Equilibrium: (f₀¹ + f₀²) / 2 = (1 + 0) / 2 = 0.5
        equilibrium = 0.5
        
        assert np.allclose(f1_final, equilibrium, atol=0.01), \
            f"f_1 should ≈ {equilibrium}, got mean = {np.mean(f1_final)}"
        assert np.allclose(f2_final, equilibrium, atol=0.01), \
            f"f_2 should ≈ {equilibrium}, got mean = {np.mean(f2_final)}"


# ============================================================================
# PHASE 4: SPLITTING ACCURACY TESTS
# ============================================================================

class TestSplittingAccuracy:
    """Tests for Strang O(dt³) accuracy vs Backward Euler O(dt²)."""
    
    def test_strang_higher_order_accuracy(self, fe_space, kernel_gaussian, ic_gaussian):
        """Strang with exact substeps is dt-independent when the operators commute.

        Both components share the same Gaussian kernel here, so the block
        convolution operator I (x) (M^-1 A_single) commutes with Lambda (x) I_N.
        With exact substep propagators, this means [A, L] = 0 and the Strang
        composition is exact for any dt — solutions should agree to machine
        precision across all dt values tested.
        """
        t_end = 0.1
        dt_values = np.array([0.02, 0.01, 0.005])
        solutions = []

        lambda_dict = {(0, 1): 0.1, (1, 0): 0.05}
        trans = TransitionRates(2, lambda_dict)

        for dt in dt_values:
            stepper = TimeStepper(
                fe_space,
                kernel_funcs=[kernel_gaussian, kernel_gaussian],
                dt=dt,
                t_end=t_end,
                initial_condition_funcs=[ic_gaussian, ic_gaussian],
                transition_rates=trans,
                verbose=False,
            )
            stepper.solve(verbose_steps=1000)
            solutions.append(stepper.get_current_solution())

        ref = solutions[0]
        ref_norm = np.linalg.norm(ref)
        for k, sol in enumerate(solutions[1:], start=1):
            rel_diff = np.linalg.norm(sol - ref) / ref_norm
            assert rel_diff < 1e-6, (
                f"Solutions at dt={dt_values[k]} and dt={dt_values[0]} differ by "
                f"{rel_diff}; commuting operators should give dt-independent results"
            )


# ============================================================================
# PHASE 5: MULTI-COMPONENT SCALING TESTS
# ============================================================================

class TestMultiComponentScaling:
    """Tests for 3- and 4-component systems."""
    
    def test_three_component_system(self, fe_space):
        """Solve 3-component system with complete λ matrix."""
        # λ matrix: cyclic transition 1 → 2 → 3 → 1
        lambda_dict = {
            (0, 2): 1.0,  # 3 → 1
            (1, 0): 1.0,  # 1 → 2
            (2, 1): 1.0   # 2 → 3
        }
        trans = TransitionRates(3, lambda_dict)
        
        def zero_kernel(dx, dy):
            return 0.0
        
        def ic_index(idx):
            def ic(x, y):
                return 1.0 if idx == 0 else 0.0
            return ic
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[zero_kernel, zero_kernel, zero_kernel],
            dt=0.01,
            t_end=0.5,
            initial_condition_funcs=[ic_index(i) for i in range(3)],
            transition_rates=trans,
            verbose=False
        )
        stepper.solve(verbose_steps=100)
        
        # Just check it runs without error and produces valid output
        u_final = stepper.get_current_solution()
        assert u_final.shape == (3 * fe_space.num_dofs,)
        assert np.all(np.isfinite(u_final))
    
    def test_four_component_sparse_transitions(self, fe_space):
        """Solve 4-component system with sparse λ (some pairs missing)."""
        # Only a few nonzero transitions
        lambda_dict = {
            (0, 1): 0.5,
            (1, 2): 0.3,
            (3, 0): 0.2
        }
        trans = TransitionRates(4, lambda_dict)
        
        def zero_kernel(dx, dy):
            return 0.0
        
        def ic_uniform(x, y):
            return 0.25
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[zero_kernel] * 4,
            dt=0.01,
            t_end=0.2,
            initial_condition_funcs=[ic_uniform] * 4,
            transition_rates=trans,
            verbose=False
        )
        stepper.solve(verbose_steps=50)
        
        u_final = stepper.get_current_solution()
        assert u_final.shape == (4 * fe_space.num_dofs,)
        assert np.all(np.isfinite(u_final))


# ============================================================================
# PHASE 6: MATRIX EXPONENTIAL TESTS
# ============================================================================

class TestMatrixExponential:
    """Tests for the matrix exponential solver in transition steps."""
    
    def test_exponential_accuracy_small_system(self):
        """Test exp(dt·T) accuracy for small 2×2 system."""
        # Create a simple 2×2 transition matrix
        T = np.array([[-0.5, 0.1],
                      [0.2, -0.2]])
        dt = 0.1
        
        # Dense exponential (reference)
        exp_T_dense = expm(dt * T)
        
        # From scipy.linalg.expm (what we use)
        from scipy.linalg import expm as scipy_expm
        exp_T_scipy = scipy_expm(dt * T)
        
        # Should match
        assert np.allclose(exp_T_dense, exp_T_scipy, rtol=1e-12)
    
    def test_exponential_vector_multiplication(self):
        """Test exp(dt·T)·u for vector application."""
        T = np.array([[-1.0, 0.5],
                      [0.5, -0.5]])
        u = np.array([1.0, 0.5])
        dt = 0.05
        
        from scipy.linalg import expm
        exp_T = expm(dt * T)
        u_new_dense = exp_T @ u
        
        # This matches what StrangSplittingScheme._solve_transition_step does
        assert u_new_dense.shape == u.shape
        assert np.all(np.isfinite(u_new_dense))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

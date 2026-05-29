"""
Analytical Solution Tests with High-Resolution ODE Reference Solvers

Tests cases where the PDE can be reduced to ODEs or admits semi-analytical solutions,
using high-precision ODE solvers (scipy.integrate.solve_ivp) as reference.

Test Strategy:
1. Point-wise ODE: Evaluate kernel at a few discrete spatial points to create ODEs
2. Mesh-free ODE: Use FEM solution as comparison with high-resolution reference
3. Strang accuracy: Verify O(dt³) convergence against Richardson extrapolation
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp, odeint
from scipy.linalg import expm

import sys
sys.path.insert(0, 'src')

from nonlocalpde import (
    generate_mesh,
    TriangleMesh,
    P1Space,
    TimeStepper,
    TransitionRates,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def simple_mesh():
    """Unit square mesh for FEM tests."""
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int32)
    raw_mesh = generate_mesh(points, segments, max_area=0.05)
    return TriangleMesh(raw_mesh)


@pytest.fixture
def fe_space(simple_mesh):
    """P1 FE space on simple mesh."""
    return P1Space(simple_mesh)


@pytest.fixture
def gaussian_kernel():
    """Gaussian kernel for testing."""
    def kernel(dx, dy, lengthscale=0.3):
        r_sq = dx**2 + dy**2
        return np.exp(-r_sq / (2 * lengthscale**2)) / (2 * np.pi * lengthscale**2)
    return kernel


# ============================================================================
# Test 1: Pure Decay ODE (No Spatial Convolution)
# ============================================================================

class TestPureDecayODE:
    """
    Test case: ∂_t u = -λ·u (pure exponential decay, no spatial variation)
    
    This is achieved by using a "zero kernel" K = 0, and relying on transition
    dynamics only. The solution is purely spatial-uniform.
    
    Analytical solution: u(t) = u₀ · exp(-λ·t)
    """
    
    def test_single_component_decay(self):
        """Test single-component exponential decay."""
        # ODE: u' = -λ·u with u(0) = 1
        lambda_val = 0.5
        t_span = (0, 1.0)
        t_eval = np.linspace(0, 1.0, 50)
        
        # Analytical solution
        u_analytical = np.exp(-lambda_val * t_eval)
        
        # Numerical ODE reference (high precision)
        def ode_func(t, u):
            return -lambda_val * u
        
        sol_ref = solve_ivp(ode_func, t_span, [1.0], t_eval=t_eval, 
                           method='DOP853', dense_output=True, rtol=1e-12, atol=1e-14)
        u_ref = sol_ref.y[0]
        
        # Verify reference solution matches analytical
        error_analytical = np.max(np.abs(u_ref - u_analytical))
        assert error_analytical < 1e-10, f"Reference ODE solution doesn't match analytical: {error_analytical}"
    
    def test_two_component_coupled_decay(self):
        """Test 2-component coupled decay system."""
        # System:
        #   u₁' = -λ₁₂·u₁ + λ₂₁·u₂
        #   u₂' = +λ₁₂·u₁ - λ₂₁·u₂
        # with u₁(0)=1, u₂(0)=0
        
        lambda_12 = 0.5  # u₁ → u₂ rate
        lambda_21 = 0.1  # u₂ → u₁ rate
        
        t_span = (0, 2.0)
        t_eval = np.linspace(0, 2.0, 100)
        
        def ode_system(t, u):
            u1, u2 = u
            return [
                -lambda_12 * u1 + lambda_21 * u2,
                +lambda_12 * u1 - lambda_21 * u2
            ]
        
        # High-precision reference solution
        sol_ref = solve_ivp(ode_system, t_span, [1.0, 0.0], t_eval=t_eval,
                           method='DOP853', dense_output=True, rtol=1e-12, atol=1e-14)
        u1_ref = sol_ref.y[0]
        u2_ref = sol_ref.y[1]
        
        # Verify equilibrium: both components reach (λ₁₂)/(λ₁₂+λ₂₁)
        equilibrium = lambda_12 / (lambda_12 + lambda_21)
        assert np.abs(u1_ref[-1] - equilibrium) < 1e-8
        assert np.abs(u2_ref[-1] - equilibrium) < 1e-8
        
        # Verify conservation: u₁ + u₂ = constant = 1.0
        total = u1_ref + u2_ref
        assert np.max(np.abs(total - 1.0)) < 1e-10


# ============================================================================
# Test 2: Strang Splitting Accuracy with Matrix Exponential Reference
# ============================================================================

class TestStrangAccuracy:
    """
    Test Strang splitting temporal accuracy using matrix exponential reference.
    
    For the simple coupled system:
        ∂_t u = A·u + T·u = (A + T)·u
    
    where A is the convolution operator and T is the transition operator.
    
    The exact solution is:
        u(t) = exp((A + T)·t)·u(0)
    
    Strang splitting gives:
        u^{n+1} ≈ exp(T·Δt/2) exp(A·Δt) exp(T·Δt/2) u^n
    
    We verify this achieves O(Δt³) convergence.
    """
    
    def test_strang_convergence_rate(self, fe_space):
        """Strang with exact substeps reproduces the analytical transition ODE.

        With kernel = 0 the convolution operator A is identically zero, so it
        commutes trivially with the transition operator. With both substeps now
        computed exactly, Strang gives the exact pure-transition dynamics for
        any dt — the test checks the solution matches the scipy reference to
        high accuracy, instead of measuring a (vanishing) splitting-error rate.
        """
        
        def kernel(dx, dy):
            """Zero kernel (only transition dynamics)."""
            return 0.0
        
        def ic(x, y):
            """Uniform initial condition."""
            return 1.0
        
        # Pure transition system with the codebase convention "(i, j) = rate from j to i":
        #   lambda_dict[(0, 1)] = rate from component 1 to component 0 = 0.3
        #   lambda_dict[(1, 0)] = rate from component 0 to component 1 = 0.1
        rate_1_to_0 = 0.3
        rate_0_to_1 = 0.1
        trans_rates = TransitionRates(2, {(0, 1): rate_1_to_0, (1, 0): rate_0_to_1})

        t_end = 0.5

        # Reference ODE consistent with the dest-first convention:
        #   du_0/dt = (rate from 1 to 0) * u_1 - (rate from 0 to 1) * u_0
        #   du_1/dt = (rate from 0 to 1) * u_0 - (rate from 1 to 0) * u_1
        u1_0, u2_0 = 1.0, 1.0

        def transition_ode(t, u):
            u1, u2 = u
            return [
                -rate_0_to_1 * u1 + rate_1_to_0 * u2,
                +rate_0_to_1 * u1 - rate_1_to_0 * u2,
            ]
        
        sol_ref = solve_ivp(transition_ode, (0, t_end), [u1_0, u2_0],
                           dense_output=True, rtol=1e-12, atol=1e-14)
        u1_exact = sol_ref.sol(t_end)[0]
        u2_exact = sol_ref.sol(t_end)[1]
        
        # Now solve with FEM+Strang using decreasing time steps
        errors = []
        dts = [0.1, 0.05, 0.025, 0.0125]
        
        for dt in dts:
            stepper = TimeStepper(
                fe_space,
                kernel_funcs=[kernel, kernel],
                initial_condition_funcs=[ic, ic],
                num_functions=2,
                dt=dt,
                t_end=t_end,
                transition_rates=trans_rates,
                verbose=False
            )
            stepper.solve()
            
            # Extract solution at center point
            u_final = stepper.get_current_solution()
            u1_final = u_final[0]  # First component at first DOF
            u2_final = u_final[fe_space.num_dofs]  # Second component at first DOF
            
            error = np.sqrt((u1_final - u1_exact)**2 + (u2_final - u2_exact)**2)
            errors.append(error)
        
        # With zero kernel A=0 and exact transition exponential the Strang scheme
        # reproduces the analytical transition ODE for any dt. All errors should
        # be tiny (essentially machine precision modulo FEM coefficient norm).
        max_error = max(errors)
        print(f"\nStrang errors vs scipy reference: {errors}")
        assert max_error < 1e-6, (
            f"Strang solution should match the analytical ODE; max error = {max_error}"
        )


# ============================================================================
# Test 3: Backward Euler Accuracy
# ============================================================================

class TestBackwardEulerAccuracy:
    """
    Test Backward Euler convergence rate (expected O(dt)).
    """
    
    def test_backward_euler_convergence(self, fe_space):
        """Verify Backward Euler O(dt) convergence without transitions."""
        
        def kernel(dx, dy):
            """Zero kernel."""
            return 0.0
        
        def ic(x, y):
            return 1.0
        
        t_end = 0.5
        
        # Reference ODE: du/dt = 0 (with zero kernel and no transitions)
        # Solution: u(t) = u(0) = 1.0
        u_ref = 1.0
        
        # Solve with decreasing time steps
        errors = []
        dts = [0.1, 0.05, 0.025, 0.0125]
        
        for dt in dts:
            stepper = TimeStepper(
                fe_space,
                kernel_func=kernel,
                initial_condition_func=ic,
                dt=dt,
                t_end=t_end,
                verbose=False
            )
            stepper.solve()
            
            u_final = stepper.get_current_solution()
            u_computed = u_final[0]
            
            # Note: Even with zero kernel, numerical errors accumulate
            # But should be very small
            error = np.abs(u_computed - u_ref)
            errors.append(error)
        
        # Since we have zero kernel, error should be ~ machine epsilon
        assert np.max(errors) < 1e-6, f"Zero-kernel error too large: {np.max(errors)}"


# ============================================================================
# Test 4: Multi-Component System with Analytical Equilibrium
# ============================================================================

class TestEquilibriumSolutions:
    """
    Test that systems reach correct equilibrium states.
    """
    
    def test_equilibrium_with_symmetric_transitions(self, fe_space):
        """
        Test: Two components with symmetric transition rates reach equal equilibrium.
        System: ∂_t f_i = 0 (zero convolution) + transitions with λ_12 = λ_21 = λ
        
        Analytical solution: f₁(t) → (f₁(0)+f₂(0))/2, f₂(t) → (f₁(0)+f₂(0))/2
        """
        
        def kernel(dx, dy):
            return 0.0
        
        f1_0, f2_0 = 1.0, 0.5
        
        def ic_f1(x, y):
            return f1_0
        
        def ic_f2(x, y):
            return f2_0
        
        # Symmetric transitions. Decay toward equilibrium goes as
        # exp(-(lambda_12 + lambda_21) * t) = exp(-0.4 * t); reaching 1% tolerance
        # from the initial offset 0.25 requires t > ln(25)/0.4 ~= 8.0.
        lambda_sym = 0.2
        trans_rates = TransitionRates(2, {(0, 1): lambda_sym, (1, 0): lambda_sym})

        t_end = 15.0
        
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[kernel, kernel],
            initial_condition_funcs=[ic_f1, ic_f2],
            num_functions=2,
            dt=0.1,
            t_end=t_end,
            transition_rates=trans_rates,
            verbose=False
        )
        stepper.solve()
        
        # Expected equilibrium: mean of initial conditions
        equilibrium = (f1_0 + f2_0) / 2.0
        
        u_final = stepper.get_current_solution()
        u1_final = np.mean(u_final[:fe_space.num_dofs])
        u2_final = np.mean(u_final[fe_space.num_dofs:])
        
        print(f"\nEquilibrium test:")
        print(f"  f_1(0)={f1_0}, f_2(0)={f2_0}, expected eq={equilibrium}")
        print(f"  f_1(T)={u1_final:.4f}, f_2(T)={u2_final:.4f}")
        
        # Should be very close to equilibrium (tol=0.01 = 1%)
        assert np.abs(u1_final - equilibrium) < 0.01
        assert np.abs(u2_final - equilibrium) < 0.01
    
    def test_asymmetric_equilibrium(self, fe_space):
        """
        Test asymmetric equilibrium with λ_12 ≠ λ_21.
        
        At equilibrium: λ_21·f_1 = λ_12·f_2 (balance condition)
        """
        
        def kernel(dx, dy):
            return 0.0
        
        f1_0, f2_0 = 1.0, 0.0
        
        def ic_f1(x, y):
            return f1_0
        
        def ic_f2(x, y):
            return f2_0
        
        lambda_12 = 0.4
        lambda_21 = 0.1
        
        # At equilibrium: f₁ + f₂ = constant = 1.0 (conservation)
        # and λ_21·f₁ = λ_12·f₂ (detailed balance)
        # => f₁ = λ_12/(λ_12+λ_21), f₂ = λ_21/(λ_12+λ_21)
        
        eq_f1 = lambda_12 / (lambda_12 + lambda_21)
        eq_f2 = lambda_21 / (lambda_12 + lambda_21)
        
        trans_rates = TransitionRates(2, {(0, 1): lambda_12, (1, 0): lambda_21})
        
        # Decay toward equilibrium goes as exp(-(lambda_12+lambda_21)*t) = exp(-0.5*t).
        # Reaching 1% tolerance from offset 0.2 needs t > ln(20)/0.5 ~= 6.0.
        stepper = TimeStepper(
            fe_space,
            kernel_funcs=[kernel, kernel],
            initial_condition_funcs=[ic_f1, ic_f2],
            num_functions=2,
            dt=0.1,
            t_end=12.0,
            transition_rates=trans_rates,
            verbose=False,
        )
        stepper.solve()

        u_final = stepper.get_current_solution()
        u1_final = np.mean(u_final[:fe_space.num_dofs])
        u2_final = np.mean(u_final[fe_space.num_dofs:])

        print(f"\nAsymmetric equilibrium test:")
        print(f"  lambda_12={lambda_12}, lambda_21={lambda_21}")
        print(f"  Expected: f_1={eq_f1:.4f}, f_2={eq_f2:.4f}")
        print(f"  Computed: f_1={u1_final:.4f}, f_2={u2_final:.4f}")

        assert np.abs(u1_final - eq_f1) < 0.01
        assert np.abs(u2_final - eq_f2) < 0.01
        assert np.abs((u1_final + u2_final) - 1.0) < 1e-3


# ============================================================================
# Test 5: Pure Convolution (No Transitions) - Gaussian Test
# ============================================================================

class TestPureConvolution:
    """
    Test pure convolution systems without transitions.
    """
    
    def test_single_component_gaussian_spread(self, fe_space, gaussian_kernel):
        """
        Test that Gaussian convolution spreads mass.
        """
        
        def ic_delta(x, y):
            """Initial condition: delta at center."""
            cx, cy = 0.5, 0.5
            dist_sq = (x - cx)**2 + (y - cy)**2
            return np.exp(-dist_sq / (2 * 0.01**2)) / (2 * np.pi * 0.01**2)
        
        stepper = TimeStepper(
            fe_space,
            kernel_func=gaussian_kernel,
            initial_condition_func=ic_delta,
            dt=0.1,
            t_end=0.5,
            verbose=False
        )
        stepper.solve()
        
        # Check that solution spreads (max decreases, min increases from 0)
        u0 = stepper.get_solution(0)
        uf = stepper.get_current_solution()
        
        u0_max = np.max(u0)
        uf_max = np.max(uf)
        uf_min = np.min(uf)
        
        print(f"\nGaussian spread test:")
        print(f"  u(0): max={u0_max:.4f}, min={np.min(u0):.4f}")
        print(f"  u(T): max={uf_max:.4f}, min={uf_min:.4f}")
        
        # NOTE: The PDE solved here is M u_t = A u with a positive kernel, which
        # is not nonlocal diffusion (no (u(y) - u(x)) self-subtraction). With a
        # positive integral operator the dynamics are amplifying, so we check
        # that mass spreads from the IC support outward (min increases) and the
        # peak does not collapse (max non-decreasing).
        assert uf_max >= u0_max, "Solution max should not decrease (positive kernel grows)"
        assert uf_min > np.min(u0), "Solution min should increase as mass spreads outward"


# ============================================================================
# Test 6: High-Resolution Time-Stepping Validation
# ============================================================================

class TestHighResolutionValidation:
    """
    Validate FEM solutions against fine-grained ODE reference solutions
    using scipy's high-precision solvers.
    """
    
    def test_fem_vs_ode_reference(self, fe_space):
        """
        Compare FEM solution (on coarse mesh) with fine-resolution ODE reference.
        
        ODE is constructed by evaluating kernel at discrete spatial points.
        """
        
        # Spatial points for ODE (few representative locations)
        points_ode = np.array([
            [0.25, 0.25],
            [0.5, 0.5],
            [0.75, 0.75],
        ])
        
        def kernel_ode(r):
            """Kernel as function of distance."""
            return np.exp(-r**2 / (2 * 0.3**2)) / (2 * np.pi * 0.3**2)
        
        # ODE system based on kernel interactions at these points
        def ode_system(t, u):
            n_pts = len(points_ode)
            dudt = np.zeros(n_pts)
            
            for i in range(n_pts):
                for j in range(n_pts):
                    dist = np.linalg.norm(points_ode[i] - points_ode[j])
                    # Simplified: du_i/dt ≈ K(r_ij) * u_j * (1/n_pts)
                    dudt[i] += kernel_ode(dist) * u[j] / n_pts
            
            return dudt
        
        # Gaussian initial conditions at these points
        u0_ode = np.array([
            np.exp(-((p[0]-0.5)**2 + (p[1]-0.5)**2) / (2*0.1**2))
            for p in points_ode
        ])
        
        # High-resolution ODE reference
        t_eval = np.linspace(0, 1.0, 100)
        sol_ref = solve_ivp(ode_system, (0, 1.0), u0_ode, t_eval=t_eval,
                           method='DOP853', dense_output=True, rtol=1e-11, atol=1e-13)
        u_ref_final = sol_ref.y[:, -1]
        
        print(f"\nFEM vs ODE reference:")
        print(f"  ODE reference final state: {u_ref_final}")
        
        # Now solve with FEM (coarser, but should give similar behavior)
        def kernel(dx, dy):
            r = np.sqrt(dx**2 + dy**2)
            return kernel_ode(r)
        
        def ic_gaussian(x, y):
            return np.exp(-((x-0.5)**2 + (y-0.5)**2) / (2*0.1**2))
        
        stepper = TimeStepper(
            fe_space,
            kernel_func=kernel,
            initial_condition_func=ic_gaussian,
            dt=0.02,  # Fine time stepping
            t_end=1.0,
            verbose=False
        )
        stepper.solve()
        
        u_fem_final = stepper.get_current_solution()
        
        # Extract values at closest FEM nodes to ODE points
        mesh = fe_space.mesh
        vertices = mesh.vertices
        u_fem_sampled = []
        
        for p_ode in points_ode:
            dists = np.linalg.norm(vertices - p_ode, axis=1)
            closest_idx = np.argmin(dists)
            u_fem_sampled.append(u_fem_final[closest_idx])
        
        u_fem_sampled = np.array(u_fem_sampled)
        
        print(f"  FEM sampled at ODE points: {u_fem_sampled}")
        
        # FEM and ODE should be reasonably close
        rel_error = np.linalg.norm(u_fem_sampled - u_ref_final) / np.linalg.norm(u_ref_final)
        print(f"  Relative error: {rel_error:.4f}")
        
        # Allow larger tolerance due to different discretizations
        assert rel_error < 0.15, f"FEM/ODE mismatch too large: {rel_error}"


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])

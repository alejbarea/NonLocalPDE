"""
Time-stepping solver for nonlocal PDEs.

Implements Backward Euler scheme for the semi-discrete problem:
    M u_t = A u
    
where M is the mass matrix and A is the nonlocal convolution matrix.

The implicit scheme (Backward Euler):
    (M - Δt A) u^{n+1} = M u^n
    
is solved using a precomputed LU factorization of (M - Δt A) for efficiency.

Supports both single-function and multi-function systems:
- Single function: ∂_t f = K ∗ f
- Multi-function: ∂_t f_i = K_i ∗ (∑_k f_k) for i = 1, ..., m
"""

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, bmat
from scipy.sparse.linalg import splu, spsolve

from .fe.assembly import (
    assemble_mass_matrix,
    assemble_convolution_matrix
)


class TimeStepper:
    """
    Time-stepping solver for nonlocal PDEs using Backward Euler.
    
    Supports both single-function and multi-function systems.
    
    **Single-function mode:**
        Solves: M u_t = A u with u(0) = u_0
        
    **Multi-function mode:**
        Solves the coupled system: ∂_t f_i = K_i ∗ (∑_k f_k) for i = 1, ..., m
        In matrix form: M_block u_t = A_block u, where u = [f_1, f_2, ..., f_m]^T
    
    Parameters
    ----------
    fe_space : P1Space
        Finite element space
    kernel_funcs : callable or list of callables
        Single kernel K(dx, dy) or list of m kernels [K_1, K_2, ..., K_m].
        Each kernel: A_i = ∫∫ K_i(x-y) φ_i(x) φ_j(y) dxdy
    dt : float
        Time step size (Δt)
    t_end : float
        Final time (integration from t=0 to t=t_end)
    initial_condition_funcs : callable or list of callables
        Single IC function u_0(x, y) or list of m IC functions [u_0^(1), u_0^(2), ..., u_0^(m)].
        Each IC: f_i(x, y, t=0)
    num_functions : int, optional
        Number of functions in the system. Auto-detected from list lengths if not provided
        (default: 1 for backward compatibility)
    quadrature_order : int, optional
        Quadrature order for assembly (default: 3)
    verbose : bool, optional
        Print assembly and stepping progress (default: True)
    """
    
    def __init__(self, fe_space, kernel_funcs=None, dt=None, t_end=None, initial_condition_funcs=None,
                 num_functions=None, quadrature_order=3, verbose=True, transition_rates=None,
                 # Backward compatibility parameters (deprecated)
                 kernel_func=None, initial_condition_func=None):
        """Initialize time-stepper with problem setup and matrix assembly."""
        # Handle backward compatibility: old parameter names -> new parameter names
        if kernel_func is not None and kernel_funcs is None:
            kernel_funcs = kernel_func
        if initial_condition_func is not None and initial_condition_funcs is None:
            initial_condition_funcs = initial_condition_func
        
        # Validate that parameters are provided
        if kernel_funcs is None:
            raise TypeError("kernel_funcs (or kernel_func for backward compatibility) is required")
        if initial_condition_funcs is None:
            raise TypeError("initial_condition_funcs (or initial_condition_func for backward compatibility) is required")
        
        self.fe_space = fe_space
        self.dt = dt
        self.t_end = t_end
        self.quadrature_order = quadrature_order
        self.verbose = verbose
        self.transition_rates = transition_rates
        
        # Auto-detect or set num_functions
        if num_functions is None:
            if isinstance(kernel_funcs, list):
                num_functions = len(kernel_funcs)
            else:
                num_functions = 1
        
        self.num_functions = num_functions
        
        # Validate transition_rates consistency if provided
        if transition_rates is not None:
            if transition_rates.num_functions != num_functions:
                raise ValueError(
                    f"transition_rates.num_functions ({transition_rates.num_functions}) "
                    f"does not match num_functions ({num_functions})"
                )
        
        # Normalize kernel_funcs to list
        if isinstance(kernel_funcs, list):
            if len(kernel_funcs) != num_functions:
                raise ValueError(
                    f"Length of kernel_funcs ({len(kernel_funcs)}) does not match "
                    f"num_functions ({num_functions})"
                )
            self.kernel_funcs = kernel_funcs
        else:
            # Single callable, replicate for all functions
            self.kernel_funcs = [kernel_funcs] * num_functions
        
        # Normalize initial_condition_funcs to list
        if isinstance(initial_condition_funcs, list):
            if len(initial_condition_funcs) != num_functions:
                raise ValueError(
                    f"Length of initial_condition_funcs ({len(initial_condition_funcs)}) "
                    f"does not match num_functions ({num_functions})"
                )
            self.initial_condition_funcs = initial_condition_funcs
        else:
            # Single callable, replicate for all functions
            self.initial_condition_funcs = [initial_condition_funcs] * num_functions
        
        # Problem state
        self.num_dofs = fe_space.num_dofs
        self.block_num_dofs = num_functions * fe_space.num_dofs
        self.current_time = 0.0
        self.current_solution = None
        
        # Solution storage: list of (t_n, u_n) tuples, where u_n is block vector
        self.solution_history = []
        
        # Factorization (computed once, reused for all steps)
        self.lu_factor = None
        
        # Splitting scheme (if transition_rates provided)
        self.splitting_scheme = None
        
        # Assembly and setup
        self._setup()
    
    def _setup(self):
        """Assemble block matrices M and A, compute LU factorization of (M - dt*A)."""
        if self.verbose:
            print("\n" + "="*70)
            print("TIME-STEPPING SETUP")
            print("="*70)
        
        # Assemble local mass matrix (shared for all functions)
        if self.verbose:
            print("\n[1/4] Assembling local mass matrix M...")
        M_local = assemble_mass_matrix(self.fe_space, 
                                       quadrature_order=self.quadrature_order,
                                       verbose=self.verbose)
        M_local = M_local.tocsr()
        
        if self.verbose:
            print(f"      M_local shape: {M_local.shape}, nnz: {M_local.nnz}")
        
        # Build block-diagonal mass matrix
        if self.verbose and self.num_functions > 1:
            print(f"\n[2/4] Building block-diagonal mass matrix for {self.num_functions} functions...")
        
        if self.num_functions == 1:
            self.M_block = M_local
            M_blocks = [M_local]
        else:
            M_blocks = [M_local for _ in range(self.num_functions)]
            # Create block diagonal matrix
            M_block_list = [[M_blocks[i] if i == j else None for j in range(self.num_functions)] 
                            for i in range(self.num_functions)]
            self.M_block = bmat(M_block_list, format='csr')
        
        # For backward compatibility: single-function mode stores M and A as well
        if self.num_functions == 1:
            self.M = self.M_block  # Alias for backward compatibility
        
        if self.verbose:
            print(f"      M_block shape: {self.M_block.shape}, nnz: {self.M_block.nnz}")
        
        # Assemble stiffness matrices A_i for each kernel
        if self.verbose:
            print(f"\n[3/4] Assembling {self.num_functions} stiffness matrices (kernels)...")
        
        A_blocks = []
        for i in range(self.num_functions):
            A_i = assemble_convolution_matrix(self.fe_space, 
                                              self.kernel_funcs[i],
                                              quadrature_order=self.quadrature_order,
                                              verbose=False)
            A_i = A_i.tocsr()
            A_blocks.append(A_i)
            if self.verbose:
                print(f"      A_{i} shape: {A_i.shape}, nnz: {A_i.nnz}")
        
        # Build block-structured stiffness matrix for coupled system
        # A_coupling[i*N:(i+1)*N, j*N:(j+1)*N] = A_i for all j
        # This implements: ∂_t f_i = K_i * (sum_k f_k)
        if self.verbose and self.num_functions > 1:
            print(f"\n      Building coupled stiffness structure (each f_i couples with all f_k)...")
        
        if self.num_functions == 1:
            self.A_block = A_blocks[0]
            self.A = self.A_block  # Alias for backward compatibility
        else:
            # Create m x m block structure where block [i, j] = A_i
            A_coupling_list = []
            for i in range(self.num_functions):
                row = [A_blocks[i] for j in range(self.num_functions)]
                A_coupling_list.append(row)
            self.A_block = bmat(A_coupling_list, format='csr')
        
        if self.verbose:
            print(f"      A_block shape: {self.A_block.shape}, nnz: {self.A_block.nnz}")
        
        # System matrix: K = M_block - dt*A_block
        if self.verbose:
            print(f"\n[4/4] Computing system matrix K = M - dt*A (dt={self.dt:.4e})...")
        K = self.M_block - self.dt * self.A_block
        
        if self.verbose:
            print(f"      K shape: {K.shape}, nnz: {K.nnz}")
            print("      Computing LU factorization...")
        
        # LU factorization for solving steps efficiently
        K_csc = K.tocsc()
        try:
            self.lu_factor = splu(K_csc)
            if self.verbose:
                print("      ✓ LU factorization computed successfully")
        except Exception as e:
            raise RuntimeError(f"LU factorization failed: {e}. System matrix K may be singular.")
        
        # Initialize Strang splitting scheme if transition rates were provided.
        # The scheme uses the raw Lambda (m x m) directly; the assembled block
        # transition matrix T = Lambda (x) M is NOT needed for the Strang step
        # because the mass matrix cancels in the weak form for the transition operator.
        if self.transition_rates is not None:
            if not self.transition_rates.is_constant():
                raise NotImplementedError(
                    "StrangSplittingScheme currently supports only constant "
                    "transition rates. For spatially-varying rates, omit "
                    "`transition_rates` and integrate the coupled system with "
                    "Backward Euler."
                )
            lambda_matrix = self.transition_rates.get_transition_matrix()

            if self.verbose:
                print(f"\n[Strang Splitting] Initializing Strang splitting scheme...")
                print(f"      Lambda shape: {lambda_matrix.shape}")

            self.splitting_scheme = StrangSplittingScheme(
                self.fe_space,
                self.M_block,
                self.A_block,
                lambda_matrix,
                self.dt,
                self.num_functions,
                verbose=self.verbose,
            )
        
        # Initialize solution from initial conditions
        if self.verbose:
            print("\n[5/5] Initializing block solution vector from initial conditions...")
        
        mesh = self.fe_space.mesh
        vertices = mesh.vertices
        
        # Build block vector: [f_1(vertices), f_2(vertices), ..., f_m(vertices)]
        u_init = np.zeros(self.block_num_dofs)
        for k in range(self.num_functions):
            for i in range(self.num_dofs):
                x, y = vertices[i, 0], vertices[i, 1]
                u_init[k * self.num_dofs + i] = self.initial_condition_funcs[k](x, y)
        
        self.current_solution = u_init
        self.current_time = 0.0
        
        # Store initial state in history
        self.solution_history.append((self.current_time, self.current_solution.copy()))
        
        if self.verbose:
            for k in range(self.num_functions):
                u_k = u_init[k * self.num_dofs : (k + 1) * self.num_dofs]
                print(f"      f_{k}: ||f_{k}(·,·,0)||_2 = {np.linalg.norm(u_k):.4e}, "
                      f"range: [{np.min(u_k):.4e}, {np.max(u_k):.4e}]")
            print("\nSetup complete. Ready for time-stepping.")
    
    def step(self):
        """
        Advance solution by one time step.
        
        Uses Backward Euler if no transition_rates, or Strang splitting if transition_rates provided.
        """
        if self.splitting_scheme is not None:
            # Strang splitting scheme
            u_next = self.splitting_scheme.step(self.current_solution)
        else:
            # Standard Backward Euler
            # Solves: K u^{n+1} = M_block u^n
            # where K = M_block - dt*A_block
            
            # Right-hand side: rhs = M_block u^n
            rhs = self.M_block.dot(self.current_solution)
            
            # Solve: K u^{n+1} = M_block u^n using precomputed LU factorization
            u_next = self.lu_factor.solve(rhs)
        
        # Update state
        self.current_time += self.dt
        self.current_solution = u_next
        
        # Store in history
        self.solution_history.append((self.current_time, u_next.copy()))
    
    def solve(self, verbose_steps=10):
        """
        Integrate from t=0 to t=t_end using Backward Euler.
        
        Parameters
        ----------
        verbose_steps : int, optional
            Print progress every verbose_steps steps (default: 10)
        """
        if self.verbose:
            print("\n" + "="*70)
            print("TIME-STEPPING INTEGRATION")
            print("="*70 + "\n")
        
        num_steps = int(np.round(self.t_end / self.dt))
        
        for n in range(num_steps):
            self.step()
            
            if self.verbose and (n + 1) % verbose_steps == 0:
                # Show norms for all functions
                if self.num_functions == 1:
                    norm_str = f"||u|| = {np.linalg.norm(self.current_solution):.4e}"
                else:
                    norms = []
                    for k in range(self.num_functions):
                        u_k = self.current_solution[k * self.num_dofs : (k+1) * self.num_dofs]
                        norms.append(f"||f_{k}||={np.linalg.norm(u_k):.2e}")
                    norm_str = ", ".join(norms)
                
                print(f"  Step {n+1:4d}/{num_steps:4d}  t = {self.current_time:.6f}  {norm_str}")
        
        if self.verbose:
            print(f"\nIntegration complete. Final time: t = {self.current_time:.6f}")
            if self.num_functions == 1:
                print(f"Final solution: ||u_final|| = {np.linalg.norm(self.current_solution):.4e}")
            else:
                for k in range(self.num_functions):
                    u_k = self.current_solution[k * self.num_dofs : (k+1) * self.num_dofs]
                    print(f"  f_{k}: ||f_{k}_final|| = {np.linalg.norm(u_k):.4e}")
            print(f"Total steps completed: {len(self.solution_history) - 1}")  # -1 for initial condition
    
    def get_times(self):
        """
        Get array of all stored time points.
        
        Returns
        -------
        ndarray
            Time values [t_0, t_1, ..., t_n]
        """
        return np.array([t for t, _ in self.solution_history])
    
    def get_all_solutions(self):
        """
        Get all stored solutions (as block vectors).
        
        Returns
        -------
        list of ndarray
            Solutions [u_0, u_1, ..., u_n], each of length (num_functions * num_dofs)
        """
        return [u.copy() for _, u in self.solution_history]
    
    def get_all_solutions_k(self, k):
        """
        Get all stored solutions for the k-th function (component).
        
        For multi-function systems, extracts time series for a single component.
        
        Parameters
        ----------
        k : int
            Function index (0 ≤ k < num_functions)
        
        Returns
        -------
        list of ndarray
            Solutions [f_k^0, f_k^1, ..., f_k^n], each of length num_dofs
        """
        if k < 0 or k >= self.num_functions:
            raise ValueError(f"Function index k={k} out of range [0, {self.num_functions-1}]")
        
        return [u[k * self.num_dofs : (k+1) * self.num_dofs].copy() 
                for _, u in self.solution_history]
    
    
    def get_solution(self, t_index):
        """
        Get solution at a specific time index.
        
        Parameters
        ----------
        t_index : int
            Time step index (0 = initial, 1 = first step, etc.)
            Supports negative indexing: -1 = last solution, -2 = second-to-last, etc.
        
        Returns
        -------
        ndarray
            Solution vector u^{t_index}
        """
        num_solutions = len(self.solution_history)
        
        # Handle negative indexing (Python convention)
        if t_index < 0:
            t_index = num_solutions + t_index
        
        if t_index < 0 or t_index >= num_solutions:
            raise IndexError(f"Time index out of range [0, {num_solutions-1}]")
        
        return self.solution_history[t_index][1].copy()
    
    def get_solution_at_time(self, t_target, tol=1e-6):
        """
        Get solution at closest stored time point to t_target.
        
        Parameters
        ----------
        t_target : float
            Target time value
        tol : float, optional
            Tolerance for matching time (default: 1e-6)
        
        Returns
        -------
        ndarray or None
            Solution at closest time, or None if no match within tolerance
        """
        times = self.get_times()
        idx = np.argmin(np.abs(times - t_target))
        
        if np.abs(times[idx] - t_target) <= tol:
            return self.solution_history[idx][1].copy()
        else:
            return None
    
    def get_solution_k(self, t_index, k):
        """
        Extract k-th function from solution at specific time index.
        
        Only meaningful for multi-function systems (num_functions > 1).
        For single-function systems, equivalent to get_solution(t_index).
        
        Parameters
        ----------
        t_index : int
            Time step index (0 = initial, 1 = first step, etc.)
            Supports negative indexing: -1 = last solution
        k : int
            Function index (0 ≤ k < num_functions)
        
        Returns
        -------
        ndarray
            Solution vector f_k^{t_index} of length num_dofs
        """
        if k < 0 or k >= self.num_functions:
            raise ValueError(f"Function index k={k} out of range [0, {self.num_functions-1}]")
        
        u_block = self.get_solution(t_index)
        return u_block[k * self.num_dofs : (k+1) * self.num_dofs].copy()
    
    def get_solution_k_at_time(self, t_target, k, tol=1e-6):
        """
        Extract k-th function from solution at closest stored time point.
        
        Only meaningful for multi-function systems (num_functions > 1).
        For single-function systems, equivalent to get_solution_at_time(t_target).
        
        Parameters
        ----------
        t_target : float
            Target time value
        k : int
            Function index (0 ≤ k < num_functions)
        tol : float, optional
            Tolerance for matching time (default: 1e-6)
        
        Returns
        -------
        ndarray or None
            Solution vector f_k at closest time, or None if no match within tolerance
        """
        if k < 0 or k >= self.num_functions:
            raise ValueError(f"Function index k={k} out of range [0, {self.num_functions-1}]")
        
        u_block = self.get_solution_at_time(t_target, tol=tol)
        if u_block is None:
            return None
        return u_block[k * self.num_dofs : (k+1) * self.num_dofs].copy()
    
    def get_solution_at_point(self, x, y, vertex_index=None, k=0):
        """
        Get solution value at a specific mesh vertex (or nearest vertex).
        
        For multi-function systems, returns time series of k-th function at the point.
        
        Parameters
        ----------
        x, y : float
            Target coordinates
        vertex_index : int, optional
            If provided, use this vertex index directly instead of searching
        k : int, optional
            Function index for multi-function systems (default: 0, first function)
        
        Returns
        -------
        ndarray
            Solution values [f_k(vertex, t_0), f_k(vertex, t_1), ...] over all time steps
        """
        if k < 0 or k >= self.num_functions:
            raise ValueError(f"Function index k={k} out of range [0, {self.num_functions-1}]")
        
        if vertex_index is None:
            # Find nearest vertex to (x, y)
            mesh = self.fe_space.mesh
            vertices = mesh.vertices
            distances = np.sqrt((vertices[:, 0] - x)**2 + (vertices[:, 1] - y)**2)
            vertex_index = np.argmin(distances)
        
        # Extract time series of f_k at vertex_index
        global_idx = k * self.num_dofs + vertex_index
        return np.array([u[global_idx] for _, u in self.solution_history])
    
    def get_current_solution(self):
        """
        Get the current solution (last computed time step).
        
        Returns
        -------
        ndarray
            Current solution vector
        """
        return self.current_solution.copy()
    
    def get_current_time(self):
        """Get the current time."""
        return self.current_time


class StrangSplittingScheme:
    """
    Strang splitting scheme for systems with convolution and transition operators.

    The system in weak form is

        (I (x) M) du/dt = (I (x) A) u + (Lambda (x) M) u

    where ``u`` stacks the coefficient vectors of all m components, ``M`` is the
    local mass matrix, ``A_i`` is the convolution stiffness for component i (with
    ``A = block_diag(A_1, ..., A_m)`` in the multi-kernel case), and ``Lambda``
    is the m-by-m transition rate matrix. The mass matrix cancels on both sides
    of the transition operator, leaving

        du/dt = (I (x) M^-1 A) u + (Lambda (x) I_N) u .

    Both operators are integrated exactly, so the Strang composition

        u^{n+1} = exp(dt/2 * Lambda (x) I_N) o exp(dt * M^-1 A) o exp(dt/2 * Lambda (x) I_N) u^n

    achieves O(dt^3) global splitting error.

    Parameters
    ----------
    fe_space : P1Space
        Finite element space.
    M_block : sparse matrix
        Block mass matrix ``block_diag(M, ..., M)``.
    A_block : sparse matrix
        Block convolution stiffness (assembled per kernel).
    Lambda : ndarray
        m-by-m transition rate matrix (from ``TransitionRates.get_transition_matrix``).
    dt : float
        Time step size.
    num_functions : int
        Number of components m in the system.
    verbose : bool, optional
        Print progress information.

    Notes
    -----
    The convolution operator ``M^-1 A`` is precomputed and stored densely as
    ``exp(dt * M^-1 A)``. This costs O((m*N)^2) memory; for very large meshes
    this becomes prohibitive and a Krylov fallback (``expm_multiply``) would be
    needed. For the mesh sizes used in the test suite this is fine.
    """

    def __init__(self, fe_space, M_block, A_block, Lambda, dt, num_functions, verbose=True):
        """Initialize Strang splitting scheme."""
        self.fe_space = fe_space
        self.M_block = M_block
        self.A_block = A_block
        self.Lambda = np.asarray(Lambda, dtype=float)
        self.dt = dt
        self.num_functions = num_functions
        self.verbose = verbose
        self.num_dofs = fe_space.num_dofs

        if self.Lambda.shape != (num_functions, num_functions):
            raise ValueError(
                f"StrangSplittingScheme requires constant Lambda of shape "
                f"({num_functions}, {num_functions}), got {self.Lambda.shape}"
            )

        # Transition half-step: exp(dt/2 * Lambda) acts on the m-vector at each DOF.
        self.exp_half_Lambda = expm((dt / 2.0) * self.Lambda)

        # Convolution full-step: exact propagator exp(dt * M^-1 A).
        # Store B = M^-1 A densely so off-grid substeps can recompute expm cheaply.
        if verbose:
            print("\n[Strang Splitting] Precomputing exp(dt * M^-1 A) for exact convolution step...")
        M_lu = splu(M_block.tocsc())
        A_dense = A_block.toarray()
        self.B = np.column_stack([M_lu.solve(A_dense[:, j]) for j in range(A_dense.shape[1])])
        self.exp_dt_A = expm(dt * self.B)
        if verbose:
            print(f"  exp(dt * M^-1 A) shape: {self.exp_dt_A.shape}")

    def _solve_convolution_step(self, u, dt_substep):
        """Advance u by ``dt_substep`` using the exact convolution propagator.

        The full-dt propagator is precomputed; off-grid substeps recompute the
        matrix exponential on the fly.
        """
        if abs(dt_substep - self.dt) < 1e-12:
            return self.exp_dt_A @ u
        return expm(dt_substep * self.B) @ u

    def _solve_transition_step(self, u, dt_substep):
        """Advance u by ``dt_substep`` using ``exp(dt_substep * Lambda)`` blockwise.

        The transition operator acts identically at every DOF, so the m*N-vector
        is reshaped to (m, N), multiplied by the m-by-m exponential on the left,
        and flattened back.
        """
        if abs(dt_substep - self.dt / 2.0) < 1e-12:
            exp_L = self.exp_half_Lambda
        else:
            exp_L = expm(dt_substep * self.Lambda)
        u_mat = u.reshape(self.num_functions, self.num_dofs)
        return (exp_L @ u_mat).reshape(-1)

    def step(self, u):
        """Advance one full Strang step."""
        u = self._solve_transition_step(u, self.dt / 2.0)
        u = self._solve_convolution_step(u, self.dt)
        u = self._solve_transition_step(u, self.dt / 2.0)
        return u


# ============================================================================
# Adaptive Time-Stepping
# ============================================================================

class AdaptiveTimeStepper(TimeStepper):
    """
    Time-stepping with adaptive step-size control based on local error estimates.
    
    Uses Richardson extrapolation: compares one step of size dt with two steps
    of size dt/2 to estimate local truncation error and adjust dt accordingly.
    
    Parameters
    ----------
    fe_space : P1Space
        Finite element space
    kernel_funcs : callable or list of callables
        Kernel function(s)
    dt_initial : float
        Initial time step size (will be adapted)
    t_end : float
        Final integration time
    initial_condition_funcs : callable or list of callables
        Initial condition function(s)
    num_functions : int, optional
        Number of functions in system (default: auto-detect)
    atol : float, optional
        Absolute error tolerance (default: 1e-4)
    rtol : float, optional
        Relative error tolerance (default: 1e-3)
    dt_min : float, optional
        Minimum allowed time step (default: 1e-6)
    dt_max : float, optional
        Maximum allowed time step (default: t_end/10)
    factor_safe : float, optional
        Safety factor for step size selection (default: 0.9)
    transition_rates : TransitionRates, optional
        Transition rates for Strang splitting (default: None)
    verbose : bool, optional
        Print progress (default: True)
    """
    
    def __init__(self, fe_space, kernel_funcs=None, dt_initial=None, t_end=None, 
                 initial_condition_funcs=None, num_functions=None,
                 atol=1e-4, rtol=1e-3, dt_min=1e-6, dt_max=None, factor_safe=0.9,
                 transition_rates=None, verbose=True,
                 # Backward compatibility
                 kernel_func=None, initial_condition_func=None, dt=None):
        """Initialize adaptive time-stepper."""
        
        # Handle backward compatibility
        if kernel_func is not None and kernel_funcs is None:
            kernel_funcs = kernel_func
        if initial_condition_func is not None and initial_condition_funcs is None:
            initial_condition_funcs = initial_condition_func
        if dt is not None and dt_initial is None:
            dt_initial = dt
        
        # Set default dt_max
        if dt_max is None:
            dt_max = t_end / 10.0 if t_end is not None else 0.1
        
        # Store adaptive parameters
        self.atol = atol
        self.rtol = rtol
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.factor_safe = factor_safe
        
        # Call parent constructor with initial dt
        super().__init__(
            fe_space,
            kernel_funcs=kernel_funcs,
            dt=dt_initial,
            t_end=t_end,
            initial_condition_funcs=initial_condition_funcs,
            num_functions=num_functions,
            verbose=verbose,
            transition_rates=transition_rates,
            kernel_func=kernel_func,
            initial_condition_func=initial_condition_func
        )
        
        # Adaptive stepping statistics
        self.num_accepted_steps = 0
        self.num_rejected_steps = 0
        self.dt_history = []  # Track dt at each step
        self.error_history = []  # Track estimated errors
    
    def _estimate_local_error(self, u_half_step):
        """
        Estimate local truncation error using Richardson extrapolation.
        
        Compares one step of size dt with two steps of size dt/2.
        The error estimate: e ≈ ||u_full - u_half|| / (2^p - 1) where p is order.
        
        For Backward Euler (p=1): e ≈ ||u_full - u_half||
        For Strang (p=3): e ≈ ||u_full - u_half|| / 7
        
        Parameters
        ----------
        u_half_step : ndarray
            Solution after two steps of size dt/2
        
        Returns
        -------
        float
            Estimated local error norm
        """
        # One step of size dt starting from current_solution
        u_full = self._single_step_fwd(self.current_solution, self.dt)
        
        # Estimate error
        error_vec = u_full - u_half_step
        error_norm = np.linalg.norm(error_vec)
        
        # Account for order of accuracy
        if self.splitting_scheme is not None:
            # Strang splitting: O(dt^3)
            order = 3
            error_estimate = error_norm / (2**order - 1)
        else:
            # Backward Euler: O(dt)
            order = 1
            error_estimate = error_norm / (2**order - 1)
        
        return error_estimate
    
    def _single_step_fwd(self, u, dt_val):
        """
        Perform a single forward step with specified time step.
        
        Parameters
        ----------
        u : ndarray
            Current solution
        dt_val : float
            Time step size
        
        Returns
        -------
        ndarray
            Solution after step
        """
        if self.splitting_scheme is not None:
            # For Strang splitting with adaptive dt, we need to re-setup for new dt
            # For now, use splitting_scheme with current dt
            return self.splitting_scheme.step(u)
        else:
            # For Backward Euler, solve (M - dt_val*A) u_new = M u
            # We need to recompute LU for different dt
            from scipy.sparse.linalg import spsolve
            K_adapt = self.M_block - dt_val * self.A_block
            rhs = self.M_block.dot(u)
            return spsolve(K_adapt.tocsr(), rhs)
    
    def adaptive_step(self):
        """
        Perform one adaptive time step with automatic step-size selection.
        
        Uses Richardson extrapolation to estimate error and adjust dt.
        Accepts step if error < tolerance, otherwise rejects and shrinks dt.
        """
        # First attempt: reduce dt if needed to be conservative
        dt_try = min(self.dt, self.dt_max)
        
        max_rejections = 10
        for attempt in range(max_rejections):
            # Two half-steps of size dt_try/2
            u_temp = self.current_solution.copy()
            
            # First half-step
            u_temp = self._single_step_fwd(u_temp, dt_try / 2)
            
            # Second half-step (need to save current_time temporarily)
            time_saved = self.current_time
            self.current_time += dt_try / 2
            u_half_step = self._single_step_fwd(u_temp, dt_try / 2)
            self.current_time = time_saved
            
            # Estimate error
            error_est = self._estimate_local_error(u_half_step)
            
            # Compute tolerance
            tol = self.atol + self.rtol * np.linalg.norm(u_half_step)
            
            # Check if step accepted
            if error_est <= tol:
                # Accept step
                self.current_time += dt_try
                self.current_solution = u_half_step
                self.solution_history.append((self.current_time, u_half_step.copy()))
                
                self.num_accepted_steps += 1
                self.dt_history.append(dt_try)
                self.error_history.append(error_est)
                
                # Estimate and set new dt
                if error_est > 0:
                    # Predict new dt for next step: dt_new ≈ dt * (tol/error)^(1/p)
                    if self.splitting_scheme is not None:
                        order = 3
                    else:
                        order = 1
                    dt_new = dt_try * self.factor_safe * (tol / error_est)**(1.0 / (order + 1))
                else:
                    dt_new = dt_try * 1.5  # No error, can increase
                
                # Clamp dt to bounds
                self.dt = np.clip(dt_new, self.dt_min, self.dt_max)
                
                return True
            else:
                # Reject and retry with smaller dt
                dt_try *= 0.5
                self.num_rejected_steps += 1
                
                if dt_try < self.dt_min:
                    raise RuntimeError(f"Time step became too small (< {self.dt_min}). "
                                      f"Consider relaxing error tolerances.")
        
        raise RuntimeError(f"Failed to compute step after {max_rejections} rejections. "
                          f"Problem may be ill-conditioned.")
    
    def solve_adaptive(self, verbose_interval=1.0):
        """
        Integrate from t=0 to t=t_end using adaptive time-stepping.
        
        Parameters
        ----------
        verbose_interval : float, optional
            Print progress every verbose_interval time units (default: 1.0)
        """
        if self.verbose:
            print("\n" + "="*70)
            print("ADAPTIVE TIME-STEPPING INTEGRATION")
            print("="*70)
            print(f"\nError tolerances: atol={self.atol:.2e}, rtol={self.rtol:.2e}")
            print(f"Time step bounds: dt ∈ [{self.dt_min:.2e}, {self.dt_max:.2e}]")
            print(f"Initial dt: {self.dt:.2e}\n")
        
        next_verbose_time = verbose_interval
        step_count = 0
        
        while self.current_time < self.t_end:
            # Limit last step to not overshoot
            if self.current_time + self.dt > self.t_end:
                self.dt = self.t_end - self.current_time
            
            # Perform adaptive step
            self.adaptive_step()
            step_count += 1
            
            # Verbose output
            if self.verbose and self.current_time >= next_verbose_time:
                print(f"  t = {self.current_time:.6f}  dt = {self.dt:.2e}  "
                      f"Steps: {self.num_accepted_steps} accepted, "
                      f"{self.num_rejected_steps} rejected")
                next_verbose_time += verbose_interval
        
        if self.verbose:
            print(f"\n✓ Integration complete!")
            print(f"  Final time: t = {self.current_time:.6f}")
            print(f"  Total steps: {self.num_accepted_steps} accepted, {self.num_rejected_steps} rejected")
            print(f"  Mean dt: {np.mean(self.dt_history):.2e}")
            print(f"  Min/Max dt: {np.min(self.dt_history):.2e} / {np.max(self.dt_history):.2e}")
    
    def solve(self, verbose_steps=None, **kwargs):
        """
        Main solve method (calls adaptive solve).
        
        Parameters
        ----------
        verbose_steps : int, optional
            Ignored (for compatibility with base class)
        **kwargs : dict
            Additional arguments passed to solve_adaptive
        """
        # Infer verbose_interval from verbose_steps if provided
        if verbose_steps is not None and verbose_steps > 0:
            verbose_interval = self.t_end / verbose_steps
        else:
            verbose_interval = self.t_end / 10.0
        
        self.solve_adaptive(verbose_interval=verbose_interval, **kwargs)

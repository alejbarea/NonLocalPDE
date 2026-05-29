"""
Transition rates handling for multi-component PDEs.

This module defines the TransitionRates class for managing transition rates λ_ij
between components in a multi-component nonlocal PDE system.

Equation: ∂_t f_i = K_i ∗ ∑_k f_k + ∑_{k≠i} λ_{ki}(t) f_k - λ_{ik}(t) f_i

Supports:
- Constant transition rates (spatially uniform, time-independent)
- Spatially-dependent rates λ_ij(x, y)
- Time-dependent rates λ_ij(t)
- Spatio-temporal rates λ_ij(x, y, t)
"""

import numpy as np
from typing import Dict, Tuple, Union, Callable, Optional


class TransitionRates:
    """
    Manages transition rates λ_ij between components.
    
    Transition rates λ_ij describe the rate at which population transfers from
    component j to component i. The effective transition contribution to component i is:
        ∑_{k≠i} λ_{ki}(x,y,t) f_k - λ_{ik}(x,y,t) f_i
    
    This class supports:
    - Constant rates: λ_ij ∈ ℝ (spatially and temporally uniform)
    - Time-dependent rates: λ_ij(t) → float (callable with single time argument)
    - Spatially-dependent rates: λ_ij(x, y) → float (callable with spatial args)
    - Spatio-temporal rates: λ_ij(x, y, t) → float (callable with spatial and temporal args)
    
    Parameters
    ----------
    num_functions : int
        Number of components m in the system.
    lambda_values : dict
        Dictionary mapping (i, j) tuples to transition rates.
        Keys: (i, j) with i, j ∈ {0, 1, ..., m-1}, i ≠ j (optional to specify i=j)
        Values: float (constant) or callable
                - callable(t) for time-dependent rates
                - callable(x, y) for spatially-dependent rates
                - callable(x, y, t) for spatio-temporal rates
    
    Raises
    ------
    ValueError
        If indices out of range or invalid structure.
    
    Examples
    --------
    >>> # Constant transition rates
    >>> lambda_dict = {(0, 1): 0.5, (1, 0): 0.3}
    >>> trans_rates = TransitionRates(2, lambda_dict)
    >>> T = trans_rates.get_transition_matrix()  # Returns 2×2 matrix
    
    >>> # Time-dependent rates
    >>> def decay_rate(t):
    ...     return 0.5 * np.exp(-t)
    >>> lambda_dict = {(0, 1): decay_rate, (1, 0): 0.1}
    >>> trans_rates = TransitionRates(2, lambda_dict)
    >>> T = trans_rates.get_transition_matrix(t=0.5)
    
    >>> # Spatio-temporal rates
    >>> def spatial_temporal_rate(x, y, t):
    ...     return 0.5 * np.exp(-t) * np.exp(-((x-0.5)**2 + (y-0.5)**2) / 0.1**2)
    >>> lambda_dict = {(0, 1): spatial_temporal_rate, (1, 0): 0.1}
    >>> trans_rates = TransitionRates(2, lambda_dict)
    >>> T = trans_rates.get_transition_matrix(x_coords, y_coords, t=0.5)
    """
    
    def __init__(
        self,
        num_functions: int,
        lambda_values: Dict[Tuple[int, int], Union[float, Callable]]
    ):
        """Initialize TransitionRates."""
        if num_functions < 1:
            raise ValueError(f"num_functions must be ≥ 1, got {num_functions}")
        
        self.num_functions = num_functions
        self.lambda_values = {}
        
        # Normalize: ensure all (i,j) pairs with i≠j are stored
        # Missing pairs default to 0.0
        for (i, j), value in lambda_values.items():
            if not isinstance(i, (int, np.integer)) or not isinstance(j, (int, np.integer)):
                raise ValueError(f"Indices must be integers, got ({i}, {j})")
            if i < 0 or i >= num_functions or j < 0 or j >= num_functions:
                raise ValueError(
                    f"Index out of range: ({i}, {j}) for {num_functions} functions"
                )
            if i == j:
                raise ValueError(f"Diagonal entries λ_ii not allowed, got ({i}, {i})")
            
            # Validate value type
            if not (isinstance(value, (int, float, np.number)) or callable(value)):
                raise ValueError(
                    f"λ[{i},{j}] must be scalar or callable, got {type(value)}"
                )
            
            self.lambda_values[(i, j)] = value
        
        # Fill missing pairs with 0.0 (no transition)
        for i in range(num_functions):
            for j in range(num_functions):
                if i != j and (i, j) not in self.lambda_values:
                    self.lambda_values[(i, j)] = 0.0
        
        self._is_constant = None  # Cache computed property
    
    def is_constant(self) -> bool:
        """
        Check if all transition rates are constant (not spatially-dependent).
        
        Returns
        -------
        bool
            True if all rates are numeric scalars, False if any are callables.
        """
        if self._is_constant is None:
            self._is_constant = all(
                not callable(v) for v in self.lambda_values.values()
            )
        return self._is_constant
    
    def get_lambda(
        self,
        i: int,
        j: int,
        x: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        t: Optional[float] = None
    ) -> Union[float, np.ndarray]:
        """
        Get transition rate λ_ij at specific locations and time.
        
        Parameters
        ----------
        i, j : int
            Component indices (0-indexed).
        x, y : array-like, optional
            Spatial coordinates. Only needed if λ_ij is spatially-dependent.
        t : float, optional
            Time value. Only needed if λ_ij is time-dependent.
            
        Returns
        -------
        float or ndarray
            If λ_ij is constant: returns scalar.
            If λ_ij depends on spatial/temporal coords: returns array (same shape as x, y).
        """
        if i < 0 or i >= self.num_functions or j < 0 or j >= self.num_functions:
            raise ValueError(f"Index out of range: ({i}, {j})")
        
        value = self.lambda_values.get((i, j), 0.0)
        
        if not callable(value):
            return float(value)
        
        # Callable: determine how many arguments it takes
        import inspect
        sig = inspect.signature(value)
        num_params = len(sig.parameters)
        
        # Try to call with the provided arguments
        try:
            if num_params == 1:
                # Single argument: assume it's time
                if t is None:
                    raise ValueError(f"λ[{i},{j}] takes 1 argument (time), but t not provided")
                return value(t)
            elif num_params == 2:
                # Two arguments: assume spatial (x, y)
                if x is None or y is None:
                    raise ValueError(f"λ[{i},{j}] takes 2 arguments (x, y), but not provided")
                return value(x, y)
            elif num_params == 3:
                # Three arguments: assume spatio-temporal (x, y, t)
                if x is None or y is None or t is None:
                    raise ValueError(f"λ[{i},{j}] takes 3 arguments (x, y, t), but not all provided")
                return value(x, y, t)
            else:
                raise ValueError(
                    f"λ[{i},{j}] has {num_params} parameters, expected 1-3"
                )
        except TypeError as e:
            raise TypeError(f"Error calling λ[{i},{j}]: {e}")
    
    def get_transition_matrix(
        self,
        x_coords: Optional[np.ndarray] = None,
        y_coords: Optional[np.ndarray] = None,
        t: Optional[float] = None
    ) -> np.ndarray:
        """
        Construct the m×m transition rate matrix Λ.
        
        For constant rates: Λ[i,j] = λ_ij (constant matrix)
        For time-dependent: Λ[i,j] = λ_ij(t) (time-varying constant matrix)
        For spatially-varying: Λ[i,j] = λ_ij(x, y) (spatially-varying matrix)
        For spatio-temporal: Λ[i,j] = λ_ij(x, y, t) (spatio-temporal matrix)
        
        The transition contribution to component i is:
            ∑_k Λ[i,k] f_k = ∑_{k≠i} λ_ik f_k - λ_ii f_i  (diagonal = -∑_{j≠i} λ_ij)
        
        Parameters
        ----------
        x_coords, y_coords : ndarray, optional
            Spatial coordinates. Only needed if any rates are spatially-dependent.
        t : float, optional
            Time value. Only needed if any rates are time-dependent.
            
        Returns
        -------
        ndarray
            If constant/time-only: shape (m, m) matrix.
            If spatially-varying with N DOFs: shape (N, m, m).
        """
        m = self.num_functions
        
        # Check if any rates are spatially-dependent
        is_spatial = False
        for (i, j), value in self.lambda_values.items():
            if callable(value):
                import inspect
                sig = inspect.signature(value)
                num_params = len(sig.parameters)
                if num_params >= 2:  # Has x, y parameters
                    is_spatial = True
                    break
        
        if not is_spatial:
            # Constant or time-dependent only: return (m, m) matrix
            Λ = np.zeros((m, m))
            
            # Fill off-diagonal entries
            for (i, j), value in self.lambda_values.items():
                Λ[i, j] = float(self.get_lambda(i, j, t=t))
            
            # Diagonal: negative sum of outgoing rates from component i.
            # By the convention Λ[i,j] = "rate from j to i", outgoing rates from i
            # are Λ[k,i] for k != i — i.e. column i, not row i.
            for i in range(m):
                Λ[i, i] = -np.sum([Λ[k, i] for k in range(m) if k != i])

            return Λ
        else:
            # Spatially-varying (with or without time dependence)
            if x_coords is None or y_coords is None:
                raise ValueError(
                    "Spatially-varying rates require x_coords, y_coords"
                )
            
            # Ensure coords are arrays
            x_coords = np.asarray(x_coords).flatten()
            y_coords = np.asarray(y_coords).flatten()
            
            if x_coords.shape != y_coords.shape:
                raise ValueError("x_coords, y_coords must have same shape")
            
            N = x_coords.size
            Λ = np.zeros((N, m, m))
            
            # Fill off-diagonal entries
            for (i, j), value in self.lambda_values.items():
                Λ[:, i, j] = np.atleast_1d(self.get_lambda(i, j, x_coords, y_coords, t))
            
            # Diagonal: negative sum of outgoing rates from component i (column i).
            for i in range(m):
                Λ[:, i, i] = -np.sum([Λ[:, k, i] for k in range(m) if k != i], axis=0)
            
            return Λ
    
    def __repr__(self) -> str:
        """String representation."""
        const_str = "constant" if self.is_constant() else "spatially-varying"
        return f"TransitionRates(m={self.num_functions}, {const_str})"
    
    def __str__(self) -> str:
        """Human-readable string."""
        m = self.num_functions
        lines = [f"TransitionRates (m={m}):"]
        for i in range(m):
            for j in range(m):
                if i != j:
                    val = self.lambda_values[(i, j)]
                    if callable(val):
                        lines.append(f"  λ[{i},{j}]: callable")
                    else:
                        lines.append(f"  λ[{i},{j}] = {val:.6e}")
        return "\n".join(lines)

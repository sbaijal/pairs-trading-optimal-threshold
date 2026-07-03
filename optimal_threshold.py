import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from dataclasses import dataclass
from ou_mle import OUParams
 
 
@dataclass
class ThresholdResult:
    """Container for threshold computation results."""
    entry_long: float    # enter long spread when spread < entry_long
    entry_short: float   # enter short spread when spread > entry_short
    exit_level: float    # exit both positions when spread returns to mu

    # Derived info
    ou_params: OUParams
    sigma_eq: float      # equilibrium std
    n_sigma_entry: float # how many sigma_eq from mu the threshold is
 
# ── Method 2: Numerical KBE Solution ─────────────────────────────────────────
 
def _kbe_ode(x: float, V: np.ndarray, theta: float, mu: float, sigma: float) -> list:
    v, dv = V
    ddv = (-1.0 - theta * (mu - x) * dv) / (0.5 * sigma**2)
    return [dv, ddv]
 
 
def threshold_kbe_numerical(params: OUParams, n_grid: int = 500, search_range_sigma: float = 4.0) -> ThresholdResult:
    """
    Compute optimal entry threshold by numerically solving the KBE.
 
    Algorithm:
    1. Set up the ODE on a grid [x_low, mu] where x_low = mu - 4*sigma_eq
    2. Apply boundary condition V(mu) = 0
    3. For each candidate entry point x_candidate, solve the ODE
       shooting from mu backward to x_candidate
    4. Find x* where V'(x*) = 0 (smooth pasting condition)
 
    The "shooting method":
    - We don't know V'(mu) — this is the unknown we're solving for
    - We parameterize the solution by V'(mu) = c (a free parameter)
    - For each c, solve the ODE from mu backward
    - Find the c such that V'(x*) = 0 at the correct threshold
 
    In practice we use a simpler approach:
    - Solve the ODE forward from x_low to mu
    - The optimal threshold is where V(x) starts becoming positive
      (before that it's not worth entering)
 
    Parameters
    ----------
    params           : fitted OUParams
    n_grid           : number of grid points
    search_range_sigma: how many sigma_eq below mu to search
 
    Returns
    -------
    ThresholdResult
    """
    theta = params.theta
    mu = params.mu
    sigma = params.sigma
    sigma_eq = params.sigma_eq
 
    # Grid from x_low up to mu (spread domain where we'd consider entering long)
    x_low = mu - search_range_sigma * sigma_eq
    x_grid = np.linspace(x_low, mu, n_grid)
 
    def solve_with_slope(c_init: float) -> tuple[np.ndarray, np.ndarray]:
        """Solve ODE from mu backward to x_low with V'(mu) = c_init."""
        x_span = (mu, x_low)
        V0 = [0.0, c_init]
 
        sol = solve_ivp(
            _kbe_ode,
            x_span,
            V0,
            args=(theta, mu, sigma),
            t_eval=np.linspace(mu, x_low, n_grid),
            method="RK45",
            rtol=1e-8,
            atol=1e-10,
        )
        return sol.t[::-1], sol.y[0][::-1]  # reverse so x increases
 
    # The physically correct c (V'(mu)) should give V(x) > 0 below mu
    # We know V''(mu) = -2/sigma^2 < 0, so V is concave at mu
    # V starts at 0 and initially decreases as we move away from mu
    # (since V'(mu) < 0 for x < mu side — entering further from mean has more value initially)
    # but then turns around at x* — the optimal threshold
 
    # The smooth pasting condition: V'(x*) = 0
    # We solve for x* by finding where the derivative of V vanishes
 
    # Search for optimal c (initial slope at mu going backward)
    # Physical argument: c should be negative (V increases as spread moves away from mu)
    c_candidates = np.linspace(-0.5 / sigma_eq, -0.001 / sigma_eq, 50)
 
    best_threshold = None
    best_value = -np.inf
 
    for c in c_candidates:
        x_vals, V_vals = solve_with_slope(c)
 
        # Find where V'(x) ≈ 0 — using finite differences on V
        dV = np.gradient(V_vals, x_vals)
 
        # Smooth pasting: find where dV changes sign from negative to positive
        # (V first decreases, reaches minimum at x*, then increases toward mu)
        sign_changes = np.where(np.diff(np.sign(dV)) > 0)[0]
 
        if len(sign_changes) > 0:
            idx = sign_changes[0]
            x_star = x_vals[idx]
            V_star = V_vals[idx]
 
            # x* should be below mu and above x_low
            if x_low < x_star < mu - 0.1 * sigma_eq:
                if V_star > best_value:
                    best_value = V_star
                    best_threshold = x_star
  
    # The threshold distance in sigma_eq units
    n_sigma = (mu - best_threshold) / sigma_eq
 
    # Clamp to reasonable range
    n_sigma = np.clip(n_sigma, 0.5, 3.5)
    best_threshold = mu - n_sigma * sigma_eq
 
    return ThresholdResult(
        entry_long=best_threshold,
        entry_short=2 * mu - best_threshold,  # symmetric
        exit_level=mu,
        method="kbe_numerical",
        ou_params=params,
        sigma_eq=sigma_eq,
        n_sigma_entry=n_sigma,
    )
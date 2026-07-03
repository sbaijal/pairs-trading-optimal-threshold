"""
Phase 2: OU Parameter Estimation via MLE
=========================================
Fits the Ornstein-Uhlenbeck model to the spread series using
exact Maximum Likelihood Estimation from the closed-form transition density.

Why not OLS?
    The naive approach regresses spread(t) on spread(t-1) to get an AR(1)
    model. This gives biased estimates of theta, especially when theta is
    large (fast mean reversion). MLE from the exact transition density
    is statistically efficient — it extracts the maximum information
    from the data.

The OU transition density:
    X_{t+dt} | X_t ~ Normal(mu + (X_t - mu)*e^{-theta*dt},
                             sigma^2/(2*theta) * (1 - e^{-2*theta*dt}))

We maximize the log of this density summed over all consecutive pairs.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, differential_evolution
from dataclasses import dataclass


@dataclass
class OUParams:
    """Container for estimated OU parameters with derived quantities."""
    theta: float       # mean reversion speed
    mu: float          # long-run mean
    sigma: float       # diffusion coefficient
    half_life: float   # ln(2) / theta — in same units as dt
    sigma_eq: float    # equilibrium std = sigma / sqrt(2*theta)
    log_likelihood: float
    converged: bool

    def __str__(self):
        return (
            f"OUParams(\n"
            f"  theta     = {self.theta:.6f}  (mean reversion speed)\n"
            f"  mu        = {self.mu:.6f}  (long-run mean)\n"
            f"  sigma     = {self.sigma:.6f}  (diffusion)\n"
            f"  half_life = {self.half_life:.2f} days\n"
            f"  sigma_eq  = {self.sigma_eq:.6f}  (equilibrium std)\n"
            f"  log_lik   = {self.log_likelihood:.4f}\n"
            f"  converged = {self.converged}\n"
            f")"
        )


def ou_log_likelihood(params: np.ndarray, spread: np.ndarray, dt: float = 1.0) -> float:
    """
    Compute the negative log-likelihood of the OU process.

    We return negative LL because scipy.optimize minimizes.

    Parameters
    ----------
    params : [theta, mu, sigma]
    spread : observed spread series as numpy array
    dt     : time step (1 for daily data)

    Returns
    -------
    negative log-likelihood (float)
    """
    theta, mu, sigma = params

    # Guard against invalid parameter values
    if theta <= 0 or sigma <= 0:
        return 1e10

    n = len(spread)
    e = np.exp(-theta * dt)

    # Conditional mean and variance from transition density
    cond_mean = mu + (spread[:-1] - mu) * e
    cond_var = (sigma**2 / (2 * theta)) * (1 - e**2)

    if cond_var <= 0:
        return 1e10

    # Log-likelihood: sum of log Normal densities
    ll = -0.5 * np.sum(
        np.log(2 * np.pi * cond_var) +
        (spread[1:] - cond_mean)**2 / cond_var
    )

    return -ll  # negative because we minimize


def fit_ou_mle(
    spread: pd.Series | np.ndarray,
    dt: float = 1.0,
    n_restarts: int = 5,
    verbose: bool = False,
) -> OUParams:
    """
    Fit OU parameters via Maximum Likelihood Estimation.

    Uses multiple random restarts to avoid local minima.
    The optimization runs L-BFGS-B with bounds to ensure valid parameters.

    Parameters
    ----------
    spread     : spread time series
    dt         : time step (1 = daily)
    n_restarts : number of random starting points to try
    verbose    : print optimization details

    Returns
    -------
    OUParams dataclass with all estimated and derived quantities
    """
    x = np.asarray(spread, dtype=float)
    x = x[~np.isnan(x)]  # remove NaNs

    if len(x) < 30:
        raise ValueError(f"Spread series too short: {len(x)} observations. Need ≥30.")

    # ── Starting point heuristics ─────────────────────────────────────────────
    # These come from the AR(1) approximation:
    #   spread(t) ≈ phi * spread(t-1) + (1-phi)*mu + noise
    #   phi ≈ e^{-theta} → theta ≈ -log(phi)
    phi_init = np.corrcoef(x[:-1], x[1:])[0, 1]
    phi_init = np.clip(phi_init, 0.01, 0.99)
    theta_init = -np.log(phi_init)
    mu_init = x.mean()
    sigma_init = x.std() * np.sqrt(2 * theta_init)

    # Bounds: theta and sigma must be positive
    bounds = [
        (1e-6, 20.0),         # theta: reversion speed
        (x.min(), x.max()),   # mu: long-run mean within observed range
        (1e-6, x.std() * 10), # sigma: diffusion coefficient
    ]

    best_result = None
    best_ll = np.inf

    rng = np.random.default_rng(42)

    for i in range(n_restarts):
        if i == 0:
            # First try: use AR(1) heuristic as starting point
            x0 = [theta_init, mu_init, sigma_init]
        else:
            # Subsequent tries: random perturbations around heuristic
            x0 = [
                theta_init * rng.uniform(0.5, 2.0),
                mu_init + rng.uniform(-x.std(), x.std()),
                sigma_init * rng.uniform(0.5, 2.0),
            ]

        try:
            result = minimize(
                ou_log_likelihood,
                x0,
                args=(x, dt),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000, "ftol": 1e-12},
            )

            if result.fun < best_ll:
                best_ll = result.fun
                best_result = result

            if verbose:
                print(f"  Restart {i+1}: LL={-result.fun:.4f}  "
                      f"theta={result.x[0]:.4f}  converged={result.success}")

        except Exception as e:
            if verbose:
                print(f"  Restart {i+1}: failed — {e}")
            continue

    if best_result is None:
        raise RuntimeError("MLE optimization failed on all restarts.")

    theta, mu, sigma = best_result.x

    return OUParams(
        theta=theta,
        mu=mu,
        sigma=sigma,
        half_life=np.log(2) / theta,
        sigma_eq=sigma / np.sqrt(2 * theta),
        log_likelihood=-best_ll,
        converged=best_result.success,
    )


def validate_ou_fit(
    spread: pd.Series | np.ndarray,
    params: OUParams,
    verbose: bool = True,
) -> dict:
    """
    Validate the OU fit by checking residuals.

    If the OU model is correctly specified, the standardized residuals
    (spread(t) - conditional mean) / sqrt(conditional variance)
    should be approximately i.i.d. Normal(0,1).

    Returns
    -------
    dict with diagnostic statistics
    """
    from scipy import stats

    x = np.asarray(spread, dtype=float)
    x = x[~np.isnan(x)]

    dt = 1.0
    e = np.exp(-params.theta * dt)

    cond_mean = params.mu + (x[:-1] - params.mu) * e
    cond_var = (params.sigma**2 / (2 * params.theta)) * (1 - e**2)
    cond_std = np.sqrt(cond_var)

    residuals = (x[1:] - cond_mean) / cond_std

    # Normality test on standardized residuals
    jb_stat, jb_p = stats.jarque_bera(residuals)
    ks_stat, ks_p = stats.kstest(residuals, "norm")

    # Autocorrelation of residuals (should be near zero if OU is correctly specified)
    acf_1 = np.corrcoef(residuals[:-1], residuals[1:])[0, 1]

    diagnostics = {
        "residual_mean": residuals.mean(),
        "residual_std": residuals.std(),
        "jarque_bera_stat": jb_stat,
        "jarque_bera_p": jb_p,
        "ks_stat": ks_stat,
        "ks_p": ks_p,
        "acf_lag1": acf_1,
        "normality_ok": jb_p > 0.05,
        "no_autocorrelation": abs(acf_1) < 0.1,
    }

    if verbose:
        print("\n[OU Model Diagnostics]")
        print(f"  Residual mean   : {diagnostics['residual_mean']:.4f}  (should be ~0)")
        print(f"  Residual std    : {diagnostics['residual_std']:.4f}  (should be ~1)")
        print(f"  Jarque-Bera p   : {diagnostics['jarque_bera_p']:.4f}  "
              f"({'OK' if diagnostics['normality_ok'] else 'NON-NORMAL residuals'})")
        print(f"  ACF(1) residuals: {diagnostics['acf_lag1']:.4f}  "
              f"({'OK' if diagnostics['no_autocorrelation'] else 'AUTOCORRELATED residuals'})")

    return diagnostics


def print_parameter_comparison(true_params: dict, estimated: OUParams):
    """Compare estimated parameters to known true values (for synthetic data)."""
    print("\n" + "="*50)
    print("PARAMETER RECOVERY CHECK")
    print("="*50)
    print(f"{'Parameter':<15} {'True':>10} {'Estimated':>10} {'Error':>10}")
    print("-"*50)

    params_to_check = [
        ("theta", true_params.get("theta"), estimated.theta),
        ("mu", true_params.get("mu_spread"), estimated.mu),
        ("sigma", true_params.get("sigma_spread"), estimated.sigma),
        ("half_life", true_params.get("half_life"), estimated.half_life),
        ("sigma_eq", true_params.get("sigma_eq"), estimated.sigma_eq),
    ]

    for name, true, est in params_to_check:
        if true is not None:
            err = abs(est - true) / abs(true) * 100
            print(f"{name:<15} {true:>10.4f} {est:>10.4f} {err:>9.1f}%")

    print("="*50)


# ── Run directly to test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/pairs_trading")

    from data.synthetic import generate_cointegrated_pair
    from models.cointegration import analyse_pair

    print("Phase 2: OU MLE Estimation")
    print("="*55)

    # Generate synthetic data with known parameters
    prices, true_params = generate_cointegrated_pair(
        n=1500,
        theta=0.07,
        mu_spread=50.0,
        sigma_spread=15.0,
        beta=1.3,
    )

    # Phase 1: get the spread
    coint_result = analyse_pair(
        prices["STOCK_A"],
        prices["STOCK_B"],
        "STOCK_A",
        "STOCK_B",
        verbose=False,
    )

    spread = coint_result["spread"]
    print(f"Spread series: {len(spread)} observations")
    print(f"Spread mean: {spread.mean():.4f}, std: {spread.std():.4f}")

    # Phase 2: fit OU via MLE
    print("\nFitting OU parameters via MLE (5 restarts)...")
    params = fit_ou_mle(spread, verbose=True)

    print(f"\nEstimated parameters:")
    print(params)

    # Compare to true values
    print_parameter_comparison(true_params, params)

    # Validate the fit
    validate_ou_fit(spread, params, verbose=True)

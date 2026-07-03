import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, differential_evolution
from dataclasses import dataclass

@dataclass
class OUParams:
    """Container for estimated OU parameters with derived quantities."""
    theta: float       # mean reversion speed
    mu: float          # long-run mean
    sigma: float       # diffusion coefficient
    df: float          # degrees of freedom for t-distribution
    half_life: float   # ln(2) / theta — in same units as dt
    sigma_eq: float    # equilibrium std = sigma / sqrt(2*theta)
    log_likelihood: float
    converged: bool

def ou_log_likelihood(params: np.ndarray, spread: np.ndarray, dt: float = 1.0) -> float:
    """
    Compute the negative log-likelihood of the OU process.
 
    We return negative LL because scipy.optimize minimizes.
 
    Parameters
    ----------
    params : [theta, mu, sigma, df]
    spread : observed spread series as numpy array
    dt     : time step (1 for daily data)
 
    Returns
    -------
    negative log-likelihood (float)
    """
    theta, mu, sigma, df = params
 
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
    
    z = (spread[1:] - cond_mean) / np.sqrt(cond_var)

    ll = np.sum(
        stats.t.logpdf(z, df=df) - np.log(np.sqrt(cond_var))
    )
 
    return -ll  # negative because we minimize

def fit_ou_mle(spread: pd.Series | np.ndarray, dt: float = 1.0, n_restarts: int = 5) -> dict:
    """
    Fit OU parameters via Maximum Likelihood Estimation.
 
    Uses multiple random restarts to avoid local minima.
    The optimization runs L-BFGS-B with bounds to ensure valid parameters.
 
    Parameters
    ----------
    spread     : spread time series
    dt         : time step (1 = daily)
    n_restarts : number of random starting points to try
 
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
        (1e-6, x.std() * 10),
        (2.1, 50.0) # sigma: diffusion coefficient
    ]
 
    best_result = None
    best_ll = np.inf
 
    rng = np.random.default_rng(42)
 
    for i in range(n_restarts):
        if i == 0:
            # First try: use AR(1) heuristic as starting point
            x0 = [theta_init, mu_init, sigma_init, 5]
        else:
            # Subsequent tries: random perturbations around heuristic
            x0 = [
                theta_init * rng.uniform(0.5, 2.0),
                mu_init + rng.uniform(-x.std(), x.std()),
                sigma_init * rng.uniform(0.5, 2.0),
                5,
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
                print(best_result.x)
 
        except Exception as e:
            continue
 
    if best_result is None:
        raise RuntimeError("MLE optimization failed on all restarts.")
 
    theta, mu, sigma, df= best_result.x
 
    return OUParams(
        theta=theta,
        mu=mu,
        sigma=sigma,
        df = df,
        half_life=np.log(2) / theta,
        sigma_eq=sigma / np.sqrt(2 * theta),
        log_likelihood=-best_ll,
        converged=best_result.success,
    )

def validate_ou_fit(
    spread: pd.Series | np.ndarray,
    params: OUParams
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
    ks_stat, ks_p = stats.kstest(residuals, lambda x: stats.t.cdf(x, df=params.df))
    skew = stats.skew(residuals)
    kurt = stats.kurtosis(residuals)
 
    # Autocorrelation of residuals (should be near zero if OU is correctly specified)
    acf_1 = np.corrcoef(residuals[:-1], residuals[1:])[0, 1]
    acf_sq_1 = np.corrcoef(residuals[:-1]**2, residuals[1:]**2)[0, 1]
 
    diagnostics = {
        "residual_mean": residuals.mean(),
        "residual_std": residuals.std(),
        "jarque_bera_stat": jb_stat,
        "jarque_bera_p": jb_p,
        "ks_stat": ks_stat,
        "ks_p": ks_p,
        "acf_lag1": acf_1,
        "acf_sq_lag1": acf_sq_1,
        "normality_ok": jb_p > 0.05,
        "no_autocorrelation": abs(acf_1) < 0.1,
        "skew": skew,
        "kurtosis": kurt,
    }
 
    return diagnostics
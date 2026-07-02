import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.regression.linear_model import OLS
import statsmodels.api as sm

def adf_test(series: pd.Series, name: str = "") -> dict:
    """
    Augmented Dickey-Fuller test on a single price series.
 
    Null hypothesis: series has a unit root (non-stationary)
    We WANT to fail to reject this for individual price series —
    confirming they are random walks before testing cointegration.
 
    Returns
    -------
    dict with test statistic, p-value, and conclusion
    """
    result = adfuller(series.dropna(), autolag="AIC")
 
    return {
        "name": name,
        "adf_stat": result[0],
        "p_value": result[1],
        "n_lags": result[2],
        "is_stationary": result[1] < 0.05,   # True = stationary
        "conclusion": (
            "STATIONARY (p<0.05)" if result[1] < 0.05
            else "NON-STATIONARY (p≥0.05) ✓ expected for prices"
        ),
    }

def estimate_hedge_ratio(series_a: pd.Series, series_b: pd.Series) -> tuple[float, float, object]:
    """
    Estimate the hedge ratio beta via OLS regression:
        Price_A = alpha + beta * Price_B + epsilon
 
    The beta is how many units of B offset one unit of A.
    This is the Engle-Granger step 1 regression.
 
    Returns
    -------
    (alpha, beta, fitted OLS model)
    """
    B_with_const = sm.add_constant(series_b)
    model = OLS(series_a, B_with_const).fit()
 
    alpha = model.params.iloc[0]   # intercept
    beta = model.params.iloc[1]    # hedge ratio
 
    return alpha, beta, model

def construct_spread(series_a: pd.Series, series_b: pd.Series, beta: float, alpha: float = 0.0,) -> pd.Series:
    """
    Construct the spread series:
        Spread(t) = Price_A(t) - alpha - beta * Price_B(t)
 
    This is the residual from the OLS regression — should be
    stationary if the pair is genuinely cointegrated.
    """
    spread = series_a - alpha - beta * series_b
    spread.name = "spread"
    return spread

def test_spread_stationarity(spread: pd.Series) -> dict:
    """
    Run ADF on the spread (Engle-Granger step 2).
 
    Now we WANT to reject the null — i.e., we want the spread
    to be stationary, confirming the pair is cointegrated.
    """
    result = adfuller(spread.dropna(), autolag="AIC")
 
    return {
        "adf_stat": result[0],
        "p_value": result[1],
        "critical_values": result[4],
        "is_stationary": result[1] < 0.05,
        "cointegrated": result[1] < 0.05,
        "confidence": (
            "99%" if result[1] < 0.01 else
            "95%" if result[1] < 0.05 else
            "NOT cointegrated"
        ),
    }

def analyse_pair(series_a: pd.Series, series_b: pd.Series, name_a: str = "A", name_b: str = "B") -> dict:
    """
    Full cointegration analysis for a pair of price series.
 
    Runs through all steps and returns a complete results dictionary.
 
    Parameters
    ----------
    series_a, series_b : aligned price series
    name_a, name_b     : labels for reporting
    verbose            : if True, print a formatted report
 
    Returns
    -------
    dict with all results — tradeable=True means proceed to Phase 2
    """
    # Align on common dates
    df = pd.DataFrame({name_a: series_a, name_b: series_b}).dropna()
    a = df[name_a]
    b = df[name_b]
 
    # Step 1: Test individual series
    adf_a = adf_test(a, name_a)
    adf_b = adf_test(b, name_b)
 
    # Step 2: Estimate hedge ratio
    alpha, beta, ols_model = estimate_hedge_ratio(a, b)
 
    # Step 3: Construct spread
    spread = construct_spread(a, b, beta, alpha)
 
    # Step 4: Test spread stationarity
    spread_test = test_spread_stationarity(spread)
    print(f"Cointegration test p-value: {spread_test['p_value']:.4f} ({spread_test['confidence']})")
 
    # Compute spread descriptive stats
    spread_stats = {
        "mean": spread.mean(),
        "std": spread.std(),
        "min": spread.min(),
        "max": spread.max(),
        "half_life_rough": None,  # filled below
    }
 
    # Rough half-life estimate from AR(1) on spread
    # Regress spread(t) on spread(t-1), coefficient gives e^{-theta}
    spread_lag = spread.shift(1).dropna()
    spread_curr = spread.iloc[1:]
    ar_model = OLS(spread_curr, sm.add_constant(spread_lag)).fit()
    phi = ar_model.params.iloc[1]  # AR(1) coefficient
    if 0 < phi < 1:
        theta_rough = -np.log(phi)
        spread_stats["half_life_rough"] = np.log(2) / theta_rough
    else:
        spread_stats["half_life_rough"] = np.nan
 
    # Overall verdict
    tradeable = (
        spread_test["cointegrated"] and
        not adf_a["is_stationary"] and    # prices should be non-stationary
        not adf_b["is_stationary"] and
        beta > 0 and                       # sensible hedge ratio
        (spread_stats["half_life_rough"] is not None) and
        (5 <= spread_stats["half_life_rough"] <= 120)  # reasonable half-life
    )
 
    result = {
        "name_a": name_a,
        "name_b": name_b,
        "n_obs": len(a),
        "adf_a": adf_a,
        "adf_b": adf_b,
        "alpha": alpha,
        "beta": beta,
        "ols_r_squared": ols_model.rsquared,
        "spread": spread,
        "spread_test": spread_test,
        "spread_stats": spread_stats,
        "tradeable": tradeable,
    }
 
    return result
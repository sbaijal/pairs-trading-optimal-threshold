# Continuous-Time Statistical Arbitrage — Pairs Trading with Optimal Stopping

A systematic pairs trading framework built on continuous-time stochastic calculus. Rather than using conventional fixed z-score entry thresholds, this project derives optimal entry thresholds analytically by formulating the trading decision as an optimal stopping problem and solving the Kolmogorov Backward Equation.

Implemented on Nifty 50 equities with a strictly out-of-sample walk-forward backtest incorporating transaction costs and slippage.

---

## Motivation

Most pairs trading implementations enter when the spread crosses ±2 standard deviations — a heuristic with no mathematical justification. The threshold that maximises expected profit per unit time depends explicitly on the spread's mean reversion speed, noise level, and the cost of waiting. This project replaces the heuristic with a derived threshold, showing that the optimal entry level is a function of the OU parameters and shifts dynamically as those parameters evolve over time.

The central question:

> *If the spread dynamics are explicitly modelled, can entry thresholds be derived rather than chosen heuristically?*

---

## Mathematical Framework

### 1. Spread Construction via Cointegration

Two price series $P_A(t)$ and $P_B(t)$ are cointegrated if there exists a hedge ratio $\beta$ such that the spread:

$$X(t) = P_A(t) - \alpha - \beta P_B(t)$$

is stationary. The hedge ratio is estimated via OLS regression (Engle-Granger step 1), and the residual spread is tested for stationarity using the Augmented Dickey-Fuller test (Engle-Granger step 2).

Pair selection requires:
- Individual price series are non-stationary (ADF fails to reject unit root)
- The spread is stationary at 95% or 99% confidence
- Spread half-life is between 5 and 60 trading days

### 2. Ornstein-Uhlenbeck Modelling

The confirmed stationary spread is modelled as an Ornstein-Uhlenbeck process:

$$dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$$

where $\theta$ is the mean reversion speed, $\mu$ is the long-run equilibrium, $\sigma$ is the diffusion coefficient, and $W_t$ is standard Brownian motion.

The spread half-life — the expected time for a deviation to decay by half — is:

$$t_{1/2} = \frac{\ln 2}{\theta}$$

### 3. Exact MLE via Closed-Form Transition Density

Parameters $\{\theta, \mu, \sigma\}$ are estimated via Maximum Likelihood using the exact transition density of the OU process. The SDE is solved exactly using an integrating factor, yielding:

$$X_t \mid X_s \sim \mathcal{N}\!\left(\mu + (X_s - \mu)e^{-\theta\Delta t},\; \frac{\sigma^2}{2\theta}(1 - e^{-2\theta\Delta t})\right)$$

The log-likelihood is:

$$\ell(\theta, \mu, \sigma) = \sum_{t=1}^{n} \log p(X_t \mid X_{t-1})$$

This is superior to OLS on the discretised AR(1) approximation, which produces biased estimates when $\theta$ is large.

**Distributional diagnostics** revealed non-normal residuals (excess kurtosis ≈ 4.46, skewness ≈ 0.12), consistent with fat-tailed noise. The likelihood is extended to a Student-t transition density:

$$\ell_t(\theta, \mu, \sigma, \nu) = \sum_{t=1}^{n} \left[\log t_\nu(z_t) - \log \sigma_{\text{cond}}\right]$$

where $z_t = (X_t - \mu_{\text{cond}}) / \sigma_{\text{cond}}$ and $\nu \approx 5.3$ degrees of freedom. Model selection uses AIC and a likelihood ratio test.

### 4. Optimal Entry Threshold via the Kolmogorov Backward Equation

The trading decision is formulated as an optimal stopping problem. Define $V(x)$ as the expected profit per unit time from entering when the spread is at level $x$. To maximise profit per unit time — not per trade — $V(x)$ satisfies the stationary KBE:

$$\theta(\mu - x)\,V'(x) + \frac{\sigma^2}{2}\,V''(x) = -1$$

The $-1$ on the right-hand side is the time cost — penalising waiting and ensuring the maximisation is over profit per unit time rather than raw profit per trade.

**Boundary conditions:**

$$V(\mu) = 0 \qquad \text{(exit at mean — zero residual value)}$$
$$V'(x^*) = 0 \qquad \text{(smooth pasting — optimality condition)}$$

The smooth pasting condition is the first-order condition for the maximum of $V(x)$. The free boundary $x^*$ is found numerically via a shooting method: the ODE is integrated backward from $\mu$ using `scipy.integrate.solve_ivp` (RK45), and $x^*$ is identified as the spread level where $V'(x) = 0$.

This replaces the conventional ±2$\sigma_{\text{eq}}$ heuristic with a threshold derived from the specific dynamics of the spread being traded.

### 5. Walk-Forward Calibration

To eliminate look-ahead bias, all parameters are estimated on a rolling 252-day training window with monthly retraining. The out-of-sample test period uses only parameters estimated from data strictly prior to each trading day. Transaction costs of 10bps per leg (40bps round trip) are applied to every trade.

---

## Project Structure

```
pairs-trading-optimal-threshold/
│
├── data/
│   ├── fetch.py              # Nifty 50 price download via yfinance
│   └── synthetic.py          # Synthetic cointegrated pair generator for testing
│
├── models/
│   ├── cointegration.py      # Engle-Granger cointegration, hedge ratio estimation
│   ├── ou_mle.py             # OU parameter estimation — Gaussian and Student-t MLE
│   └── optimal_threshold.py  # KBE numerical solver and analytical approximation
│
├── backtest/
│   └── engine.py             # Walk-forward backtest engine and performance evaluation
│
├── results/
│   └── backtest_results.png  # Diagnostic plots
│
├── main.py                   # Pipeline entry point
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/pairs-trading-optimal-threshold.git
cd pairs-trading-optimal-threshold
pip install -r requirements.txt
```

**Requirements:**

```
numpy
pandas
scipy
statsmodels
yfinance
matplotlib
seaborn
```

---

## Usage

**Run with synthetic data (no internet required — for testing):**

```bash
python main.py --mode synthetic
```

**Run with live Nifty data via yfinance:**

```bash
python main.py --mode live
```

**Run individual phases:**

```python
# Phase 0: Data
from data.fetch import fetch_prices
prices = fetch_prices(["HDFCBANK.NS", "ICICIBANK.NS"], start="2019-01-01")

# Phase 1: Cointegration
from models.cointegration import analyse_pair
result = analyse_pair(prices["HDFCBANK.NS"], prices["ICICIBANK.NS"])

# Phase 2: OU MLE
from models.ou_mle import fit_ou_mle
ou_params = fit_ou_mle(result["spread"])

# Phase 3: Optimal threshold
from models.optimal_threshold import compute_threshold
threshold = compute_threshold(ou_params, method="kbe")

# Phases 4-6: Backtest
from backtest.engine import walk_forward_backtest, evaluate_performance
backtest_result = walk_forward_backtest(prices)
metrics = evaluate_performance(backtest_result)
```

---

## Pipeline

```
Raw Nifty 50 price data
        ↓
Engle-Granger cointegration test
Hedge ratio β via OLS regression
        ↓
Spread = Price_A − α − β × Price_B
        ↓
OU parameter estimation via exact MLE
θ, μ, σ from closed-form transition density
Student-t extension for fat-tailed residuals
        ↓
Optimal threshold x* from KBE
θ(μ−x)V'(x) + (σ²/2)V''(x) = −1
Solved numerically via shooting method
        ↓
Walk-forward backtest
252-day rolling train window
Monthly parameter reestimation
Strictly out-of-sample execution
10bps transaction cost per leg
        ↓
Performance evaluation
Sharpe, Calmar, win rate, drawdown
```

---

## Pair Selection Criteria

| Criterion | Requirement | Reason |
|-----------|-------------|--------|
| Individual series | Non-stationary (ADF p > 0.05) | Prerequisite for cointegration |
| Spread stationarity | ADF p < 0.05 | Confirms mean reversion |
| Half-life | 5 — 60 trading days | Tradeable on daily frequency |
| Hedge ratio β | Positive | Economically sensible relationship |
| R² of OLS | > 0.80 | Strong co-movement |

Candidate pairs are screened within the same sector — private banks, IT services, oil and gas — to ensure the economic relationship motivating cointegration is genuine rather than spurious.

---

## Model Diagnostics

After fitting the OU model, residuals $\varepsilon_t = (X_t - \mu_{\text{cond}}) / \sigma_{\text{cond}}$ are validated across four dimensions:

| Diagnostic | Test | Acceptable Range |
|------------|------|-----------------|
| Skewness | Direct computation | \|skew\| < 0.30 |
| Fat tails | Excess kurtosis vs 6/(ν−4) | Match within 1.5 |
| Distributional fit | KS test vs Student-t(ν) | p > 0.05 |
| Serial independence | ACF(1) of residuals | \|ACF\| < 0.10 |
| Volatility clustering | ACF(1) of squared residuals | \|ACF\| < 0.10 |

Gaussian residuals failing the Jarque-Bera test motivated the Student-t extension. The KS test against Student-t(ν) passing at p = 0.67 confirmed correct specification.

---

## Key Design Decisions

**Why MLE over OLS for OU estimation?**
OLS on the discretised AR(1) $X_t = \phi X_{t-1} + c + \varepsilon$ produces biased estimates of $\theta$ when mean reversion is fast. The exact transition density gives statistically efficient, unbiased estimates for all values of $\theta$.

**Why Student-t over Gaussian innovations?**
Residual diagnostics showed excess kurtosis of 4.46 (corresponding to $\nu \approx 5.3$ degrees of freedom) with near-zero skewness. The Student-t likelihood correctly accounts for fat-tailed spread moves caused by earnings announcements, macro events, and liquidity shocks. AIC and the likelihood ratio test both favour the Student-t specification.

**Why KBE over fixed thresholds?**
The optimal threshold depends explicitly on $\theta$, $\mu$, and $\sigma$. A pair with half-life of 5 days has a different optimal threshold than one with half-life of 30 days — even if their equilibrium volatility $\sigma_{\text{eq}} = \sigma / \sqrt{2\theta}$ is identical. Fixed multipliers cannot capture this. The KBE solution is the mathematically correct answer given the OU model.

**Why walk-forward over in-sample?**
In-sample backtests overfit to historical parameter estimates. Walk-forward with monthly retraining mimics live trading: the model only uses information available at each point in time, and performance metrics are genuinely out-of-sample.

---

## Known Limitations and Extensions

**Limitations:**

- The OU model assumes constant $\theta$, $\mu$, $\sigma$ within each training window. Structural breaks in the cointegration relationship are not modelled.
- Squared residual ACF ≈ 0.10 indicates mild volatility clustering not captured by the Student-t model. A full OU-GARCH specification would address this.
- Only 25-40 trades are generated over a 499-day period, limiting statistical power for performance attribution.
- The KBE threshold derivation assumes the OU model is correctly specified. If the true spread dynamics deviate materially from OU, the optimality guarantee weakens.

**Natural Extensions:**

- **Kalman-filter hedge ratios** — allow $\beta$ to evolve continuously rather than updating monthly, making the spread construction adaptive to structural shifts
- **Regime-dependent OU dynamics** — fit separate $\{\theta, \mu, \sigma\}$ in bull/bear regimes identified via a Hidden Markov Model; switch thresholds dynamically
- **OU-GARCH model** — allow $\sigma_t$ to follow a GARCH(1,1) process, producing time-varying entry thresholds that widen during high-volatility periods
- **Multi-pair portfolio construction** — run N pairs simultaneously with correlation-aware position sizing to diversify idiosyncratic cointegration breakdown risk

---

## References

- Gatev, E., Goetzmann, W., Rouwenhorst, K. (2006). *Pairs Trading: Performance of a Relative Value Arbitrage Rule.* Review of Financial Studies.
- Avellaneda, M., Lee, J. (2010). *Statistical Arbitrage in the US Equities Market.* Quantitative Finance.
- Leung, T., Li, X. (2015). *Optimal Mean Reversion Trading with Transaction Costs and Stop-Loss Exit.* International Journal of Theoretical and Applied Finance.
- Engle, R., Granger, C. (1987). *Co-integration and Error Correction: Representation, Estimation, and Testing.* Econometrica.
- Øksendal, B. (2003). *Stochastic Differential Equations: An Introduction with Applications.* Springer.

---

## Author

Built as part of a quantitative finance portfolio to demonstrate the application of continuous-time stochastic calculus, statistical inference, and systematic strategy development to live market data.

MSc Banking & International Finance — Bayes Business School, City St George's, University of London (September 2026)
MSc Financial Engineering — WorldQuant University (in progress)
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
 
from pair_selection import estimate_hedge_ratio, construct_spread
from ou_mle import fit_ou_mle
from optimal_threshold import threshold_kbe_numerical
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────
 
@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp | None
    direction: str        # "long" or "short"
    entry_spread: float
    exit_spread: float | None
    entry_price_a: float
    entry_price_b: float
    exit_price_a: float | None
    exit_price_b: float | None
    beta: float
    gross_pnl: float | None = None
    net_pnl: float | None = None
    holding_days: int | None = None
    status: str = "open"  # "open" or "closed"
 
 
@dataclass
class BacktestResult:
    pnl_series: pd.Series
    trades: list[Trade]
    window_params: list[dict]  # params estimated at each window
    metrics: dict = field(default_factory=dict)
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Phase 4: Signal Generation
# ─────────────────────────────────────────────────────────────────────────────
 
class SignalGenerator:
    """
    Stateful signal generator — tracks current position and applies
    entry/exit rules mechanically.
 
    Position encoding:
         0 = flat (no position)
        +1 = long spread  (long A, short B)
        -1 = short spread (short A, long B)
    """
 
    def __init__(
        self,
        entry_long: float,
        entry_short: float,
        exit_level: float,
        stop_loss_sigma: float = 3.5,
        sigma_eq: float = None,
    ):
        self.entry_long = entry_long
        self.entry_short = entry_short
        self.exit_level = exit_level
        self.stop_loss_sigma = stop_loss_sigma
        self.sigma_eq = sigma_eq
        self.position = 0
 
        # Stop loss levels (if sigma_eq provided)
        if sigma_eq is not None:
            mu = exit_level
            self.stop_long = mu - stop_loss_sigma * sigma_eq    # stop loss for long
            self.stop_short = mu + stop_loss_sigma * sigma_eq   # stop loss for short
        else:
            self.stop_long = -np.inf
            self.stop_short = np.inf
 
    def update(self, spread: float) -> int:
        """
        Given current spread, return the action:
            +1 = enter long spread
            -1 = enter short spread
             0 = exit or hold
        """
        if self.position == 0:
            # Look for entries
            if spread < self.entry_long:
                self.position = 1
                return 1      # enter long
 
            elif spread > self.entry_short:
                self.position = -1
                return -1     # enter short
 
            return 0          # stay flat
 
        elif self.position == 1:
            # Currently long — look for exit or stop loss
            if spread >= self.exit_level:
                self.position = 0
                return 0      # exit
 
            if spread <= self.stop_long:
                self.position = 0
                return 0      # stop loss exit
 
            return 1          # hold
 
        elif self.position == -1:
            # Currently short — look for exit or stop loss
            if spread <= self.exit_level:
                self.position = 0
                return 0      # exit
 
            if spread >= self.stop_short:
                self.position = 0
                return 0      # stop loss exit
 
            return -1         # hold
 
        return 0
 
 
# ─────────────────────────────────────────────────────────────────────────────
# PnL Calculation
# ─────────────────────────────────────────────────────────────────────────────
 
def compute_trade_pnl(
    trade: Trade,
    transaction_cost: float = 0.001,
) -> float:
    """
    Compute net PnL for a completed trade.
 
    Long spread:  long A, short B
        PnL_A =  (exit_A - entry_A) / entry_A
        PnL_B = -(beta * exit_B - beta * entry_B) / (beta * entry_B)
              = -(exit_B - entry_B) / entry_B
 
    Short spread: short A, long B
        PnL_A = -(exit_A - entry_A) / entry_A
        PnL_B =  (exit_B - entry_B) / entry_B
 
    Transaction cost: 4 legs total (entry A, entry B, exit A, exit B)
    """
    ret_a = (trade.exit_price_a - trade.entry_price_a) / trade.entry_price_a
    ret_b = (trade.exit_price_b - trade.entry_price_b) / trade.entry_price_b
 
    if trade.direction == "long":
        gross_pnl = ret_a - ret_b         # long A profits from A rising, short B profits from B falling
    else:
        gross_pnl = -ret_a + ret_b        # short A profits from A falling, long B profits from B rising
 
    # 4 legs × transaction_cost
    net_pnl = gross_pnl - 4 * transaction_cost
 
    return gross_pnl, net_pnl
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Phase 5: Walk-Forward Backtest Engine
# ─────────────────────────────────────────────────────────────────────────────
 
def walk_forward_backtest(
    prices: pd.DataFrame,
    train_window: int = 252,
    retrain_frequency: int = 21,    # retrain every 21 days (monthly)
    transaction_cost: float = 0.001,
    threshold_method: str = "kbe",
    stop_loss_sigma: float = 3.5,
    verbose: bool = True,
) -> BacktestResult:
    """
    Full walk-forward backtest engine.
 
    Parameters
    ----------
    prices             : DataFrame with exactly 2 columns (stock A, stock B)
    train_window       : number of days for training (default 252 = 1 year)
    retrain_frequency  : how often to retrain in days (default 21 = monthly)
    transaction_cost   : cost per leg as fraction (default 0.001 = 10bps)
    threshold_method   : "kbe" or "analytical"
    stop_loss_sigma    : stop loss at this many sigma_eq from mu
    verbose            : print progress
 
    Returns
    -------
    BacktestResult with full PnL series, trade log, and window params
    """
    assert prices.shape[1] == 2, "prices must have exactly 2 columns"
    ticker_a, ticker_b = prices.columns[0], prices.columns[1]
    n = len(prices)
 
    if n < train_window + 20:
        raise ValueError(f"Not enough data: {n} days, need >{train_window + 20}")
 
    pnl_series = pd.Series(0.0, index=prices.index)
    trades: list[Trade] = []
    window_params: list[dict] = []
 
    # Current parameter estimates (updated on each retrain)
    current_alpha = None
    current_beta = None
    current_ou = None
    current_threshold = None
    signal_gen = None
    current_trade: Trade | None = None
 
    if verbose:
        print(f"\n{'='*60}")
        print(f"WALK-FORWARD BACKTEST")
        print(f"{'='*60}")
        print(f"Period       : {prices.index[0].date()} → {prices.index[-1].date()}")
        print(f"Train window : {train_window} days")
        print(f"Retrain freq : every {retrain_frequency} days")
        print(f"Cost/leg     : {transaction_cost*100:.1f}bps")
        print(f"Threshold    : {threshold_method}")
        print(f"{'='*60}\n")
 
    # ── Main loop ─────────────────────────────────────────────────────────────
    for t in range(train_window, n):
        date = prices.index[t]
        price_a = prices[ticker_a].iloc[t]
        price_b = prices[ticker_b].iloc[t]
 
        # ── Retrain on schedule ────────────────────────────────────────────────
        is_retrain_day = (t - train_window) % retrain_frequency == 0
        first_day = t == train_window
 
        if first_day or is_retrain_day:
            train_slice = prices.iloc[t - train_window:t]
 
            try:
                # Step 1: Estimate hedge ratio on training data
                alpha, beta, _ = estimate_hedge_ratio(
                    train_slice[ticker_a],
                    train_slice[ticker_b],
                )
 
                # Step 2: Construct training spread
                train_spread = construct_spread(
                    train_slice[ticker_a],
                    train_slice[ticker_b],
                    beta, alpha,
                )
 
                # Step 3: Fit OU via MLE
                ou_params = fit_ou_mle(train_spread)
 
                # Sanity check: half-life between 3 and 90 days
                if not (3 <= ou_params.half_life <= 90):
                    if verbose and first_day:
                        print(f"[{date.date()}] Unusual half-life: "
                              f"{ou_params.half_life:.1f}d — skipping retrain")
                    # Keep previous params if available
                    if current_beta is None:
                        continue
                else:
                    # Step 4: Compute optimal threshold
                    threshold = threshold_kbe_numerical(ou_params)
 
                    current_alpha = alpha
                    current_beta = beta
                    current_ou = ou_params
                    current_threshold = threshold
 
                    # Reset signal generator with new thresholds
                    # Note: if we're in a trade, keep the old signal_gen until exit
                    if current_trade is None:
                        signal_gen = SignalGenerator(
                            entry_long=threshold.entry_long,
                            entry_short=threshold.entry_short,
                            exit_level=threshold.exit_level,
                            stop_loss_sigma=stop_loss_sigma,
                            sigma_eq=ou_params.sigma_eq,
                        )
 
                    window_params.append({
                        "date": date,
                        "beta": beta,
                        "theta": ou_params.theta,
                        "mu": ou_params.mu,
                        "sigma": ou_params.sigma,
                        "half_life": ou_params.half_life,
                        "entry_long": threshold.entry_long,
                        "entry_short": threshold.entry_short,
                        "n_sigma": threshold.n_sigma_entry,
                    })
 
                    if verbose and (first_day or (t - train_window) % (retrain_frequency * 3) == 0):
                        print(f"[{date.date()}] Retrained — β={beta:.3f}  "
                              f"θ={ou_params.theta:.4f}  "
                              f"HL={ou_params.half_life:.1f}d  "
                              f"entry=±{threshold.n_sigma_entry:.2f}σ")
 
            except Exception as e:
                if verbose:
                    print(f"[{date.date()}] Retrain failed: {e}")
                if current_beta is None:
                    continue
 
        # ── Can't trade without fitted params ────────────────────────────────
        if current_beta is None or signal_gen is None:
            continue
 
        # ── Compute current spread ────────────────────────────────────────────
        current_spread = price_a - current_alpha - current_beta * price_b
 
        # ── Get signal ────────────────────────────────────────────────────────
        prev_position = signal_gen.position
        signal = signal_gen.update(current_spread)
        new_position = signal_gen.position
 
        # ── Handle trade entry ────────────────────────────────────────────────
        if prev_position == 0 and new_position != 0:
            direction = "long" if new_position == 1 else "short"
            current_trade = Trade(
                entry_date=date,
                exit_date=None,
                direction=direction,
                entry_spread=current_spread,
                exit_spread=None,
                entry_price_a=price_a,
                entry_price_b=price_b,
                exit_price_a=None,
                exit_price_b=None,
                beta=current_beta,
                status="open",
            )
 
        # ── Handle trade exit ─────────────────────────────────────────────────
        elif prev_position != 0 and new_position == 0 and current_trade is not None:
            current_trade.exit_date = date
            current_trade.exit_spread = current_spread
            current_trade.exit_price_a = price_a
            current_trade.exit_price_b = price_b
            current_trade.holding_days = (date - current_trade.entry_date).days
            current_trade.status = "closed"
 
            gross_pnl, net_pnl = compute_trade_pnl(current_trade, transaction_cost)
            current_trade.gross_pnl = gross_pnl
            current_trade.net_pnl = net_pnl
 
            pnl_series[date] = net_pnl
            trades.append(current_trade)
            current_trade = None
 
            # Reset signal generator with current thresholds after closing trade
            if current_threshold is not None:
                signal_gen = SignalGenerator(
                    entry_long=current_threshold.entry_long,
                    entry_short=current_threshold.entry_short,
                    exit_level=current_threshold.exit_level,
                    stop_loss_sigma=stop_loss_sigma,
                    sigma_eq=current_ou.sigma_eq,
                )
 
    # Close any open trade at end of period
    if current_trade is not None and current_trade.status == "open":
        last_date = prices.index[-1]
        last_a = prices[ticker_a].iloc[-1]
        last_b = prices[ticker_b].iloc[-1]
 
        current_trade.exit_date = last_date
        current_trade.exit_spread = last_a - current_alpha - current_beta * last_b
        current_trade.exit_price_a = last_a
        current_trade.exit_price_b = last_b
        current_trade.holding_days = (last_date - current_trade.entry_date).days
        current_trade.status = "closed_at_end"
 
        gross_pnl, net_pnl = compute_trade_pnl(current_trade, transaction_cost)
        current_trade.gross_pnl = gross_pnl
        current_trade.net_pnl = net_pnl
        trades.append(current_trade)
 
    result = BacktestResult(
        pnl_series=pnl_series,
        trades=trades,
        window_params=window_params,
    )
 
    return result
 
 
# ─────────────────────────────────────────────────────────────────────────────
# Phase 6: Performance Evaluation
# ─────────────────────────────────────────────────────────────────────────────
 
def evaluate_performance(result: BacktestResult, verbose: bool = True) -> dict:
    """
    Compute all performance metrics from a BacktestResult.
 
    Metrics:
    - Sharpe Ratio (annualized)
    - Calmar Ratio
    - Maximum Drawdown
    - Win Rate
    - Average holding period
    - Total return
    - Profit factor
    """
    pnl = result.pnl_series
    trades = [t for t in result.trades if t.net_pnl is not None]
 
    if len(trades) == 0:
        print("[Warning] No completed trades found.")
        return {}
 
    # ── Returns series (only days with trades) ───────────────────────────────
    active_returns = pnl[pnl != 0]
 
    # ── Sharpe Ratio ──────────────────────────────────────────────────────────
    # Annualized: mean daily return / std daily return * sqrt(252)
    # Use all days (including zeros) for realistic Sharpe
    daily_mean = pnl.mean()
    daily_std = pnl.std()
    sharpe = (daily_mean / daily_std * np.sqrt(252)) if daily_std > 0 else 0.0
 
    # ── Cumulative return and drawdown ────────────────────────────────────────
    cumulative = pnl.cumsum()
    total_return = cumulative.iloc[-1]
 
    rolling_max = cumulative.cummax()
    drawdown = cumulative - rolling_max
    max_drawdown = drawdown.min()
 
    # ── Calmar Ratio ──────────────────────────────────────────────────────────
    # Annual return / |max drawdown|
    n_years = len(pnl) / 252
    annual_return = total_return / n_years if n_years > 0 else 0
    calmar = annual_return / abs(max_drawdown) if max_drawdown < 0 else np.inf
 
    # ── Trade-level stats ─────────────────────────────────────────────────────
    trade_pnls = [t.net_pnl for t in trades]
    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p <= 0]
 
    win_rate = len(wins) / len(trades)
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    profit_factor = (sum(wins) / abs(sum(losses))) if losses else np.inf
    avg_holding = np.mean([t.holding_days for t in trades if t.holding_days])
 
    # ── Long vs Short breakdown ───────────────────────────────────────────────
    long_trades = [t for t in trades if t.direction == "long"]
    short_trades = [t for t in trades if t.direction == "short"]
 
    metrics = {
        "Total Return": round(total_return, 4),
        "Annual Return": round(annual_return, 4),
        "Sharpe Ratio": round(sharpe, 3),
        "Calmar Ratio": round(calmar, 3),
        "Max Drawdown": round(max_drawdown, 4),
        "Win Rate": round(win_rate, 3),
        "Total Trades": len(trades),
        "Long Trades": len(long_trades),
        "Short Trades": len(short_trades),
        "Avg Win": round(avg_win, 4),
        "Avg Loss": round(avg_loss, 4),
        "Profit Factor": round(profit_factor, 3),
        "Avg Holding Days": round(avg_holding, 1),
    }
 
    result.metrics = metrics
 
    return metrics
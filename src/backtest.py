"""Portfolio accounting, metrics and the three baselines.

Conventions, in decimal units with one row per session:

- `weight[t]` is the index weight chosen at close t and held over (t, t+1]. The
  rest of the portfolio earns the bill rate.
- Between trades the weight drifts with relative returns. `drifted[t]` is the
  weight just before trading at close t, and turnover is |weight[t] - drifted[t]|
  as a fraction of portfolio value.
- Trading costs `COST_PER_TURNOVER` times turnover, paid at close t, before the
  next return: 1 + net = (1 - cost * turnover) * (1 + gross).
- Every backtest starts in cash (drifted weight 0), so entering the market is a trade.

The RL environment steps through `trade_and_hold` too; `backtest` aligns dates
and loops over it, so the two paths are compared in the tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src.market_data import TRADING_DAYS
from src.regimes import Regime

COST_PER_TURNOVER = 0.001  # 10 bps per unit of one-way turnover, the plan's cost
FRACTIONAL_WINDOW = 10  # sessions in the fractional rule's trailing bull-label mean
FRACTIONAL_STEP = 0.25  # the rule snaps to the agent's 25% action grid


@dataclass(frozen=True, slots=True)
class Trade:
    """One rebalance at close t and the return realized over (t, t+1]."""

    net_return: float
    turnover: float
    drifted_weight: float  # the weight just before the next trade


def trade_and_hold(
    drifted_weight: float,
    target_weight: float,
    asset_return: float,
    cash_return: float,
    cost: float = COST_PER_TURNOVER,
) -> Trade:
    """Trade from the drifted weight to the target, then hold for one session."""
    turnover = abs(target_weight - drifted_weight)
    gross = target_weight * asset_return + (1.0 - target_weight) * cash_return
    # Avoid cancellation when netting a bill return against itself for Sharpe.
    net = gross - cost * turnover * (1.0 + gross)
    drifted = target_weight * (1.0 + asset_return) / (1.0 + gross)
    return Trade(net, turnover, drifted)


def backtest(weights: pd.Series, returns: pd.DataFrame, cost: float = COST_PER_TURNOVER) -> pd.DataFrame:
    """Run target weights through the accounting.

    Args:
        weights: Target weight by decision date. Every date needs a next session
            in `returns`.
        returns: `asset_return` and `cash_return` by realization date.
        cost: Cost per unit of turnover.

    Returns:
        By realization date: weight, turnover, net_return, cash_return,
        excess_return (net minus cash), wealth (starting at 1) and drawdown.
    """
    positions = returns.index.get_indexer(weights.index)
    if (positions < 0).any() or positions.max() + 1 >= len(returns):
        raise ValueError("Every decision date needs a next session in `returns`.")
    realized = returns.iloc[positions + 1]
    asset = realized["asset_return"].to_numpy()
    cash = realized["cash_return"].to_numpy()
    targets = weights.to_numpy(dtype=float)
    net, turnover = np.empty(len(targets)), np.empty(len(targets))
    drifted = 0.0
    for i, target in enumerate(targets):
        trade = trade_and_hold(drifted, target, asset[i], cash[i], cost)
        net[i], turnover[i], drifted = trade.net_return, trade.turnover, trade.drifted_weight
    wealth = np.cumprod(1.0 + net)
    drawdown = 1.0 - wealth / np.maximum.accumulate(np.maximum(wealth, 1.0))
    return pd.DataFrame(
        {
            "weight": targets,
            "turnover": turnover,
            "net_return": net,
            "cash_return": cash,
            "excess_return": net - cash,
            "wealth": wealth,
            "drawdown": drawdown,
        },
        index=realized.index,
    )


@dataclass(frozen=True, slots=True)
class Metrics:
    """Annualized performance of one backtest."""

    total_return: float
    annual_return: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float
    annual_turnover: float
    average_weight: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_metrics(result: pd.DataFrame) -> Metrics:
    """Summarize a `backtest` result.

    Sharpe is the annualized mean over standard deviation of net excess returns,
    and 0 for a path with no excess-return variation (all cash).
    """
    sessions = len(result)
    excess = result["excess_return"]
    volatility = excess.std(ddof=1)
    sharpe = 0.0 if volatility == 0 else excess.mean() / volatility * np.sqrt(TRADING_DAYS)
    final_wealth = result["wealth"].iloc[-1]
    return Metrics(
        total_return=final_wealth - 1.0,
        annual_return=final_wealth ** (TRADING_DAYS / sessions) - 1.0,
        annual_volatility=result["net_return"].std(ddof=1) * np.sqrt(TRADING_DAYS),
        sharpe=float(sharpe),
        max_drawdown=float(result["drawdown"].max()),
        annual_turnover=result["turnover"].sum() * TRADING_DAYS / sessions,
        average_weight=result["weight"].mean(),
    )


def buy_and_hold(dates: pd.DatetimeIndex) -> pd.Series:
    """Fully invested on every decision date."""
    return pd.Series(1.0, index=dates)


def jm_binary(signals: pd.DataFrame) -> pd.Series:
    """The paper's rule: all in the index in the bull regime, all in bills in the bear."""
    return signals["regime"].eq(Regime.BULL).astype(float).where(signals["regime"].notna())


def fractional_rule(signals: pd.DataFrame) -> pd.Series:
    """Trailing mean of the bull label, snapped to the 25% grid: smoothing without learning."""
    bull = jm_binary(signals)
    share = bull.rolling(FRACTIONAL_WINDOW).mean()
    return (share / FRACTIONAL_STEP).round() * FRACTIONAL_STEP

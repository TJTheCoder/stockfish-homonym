"""Chronological portfolio backtests and benchmark metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockfish_homonym.env.market_env import DailyStockEnv


@dataclass(frozen=True)
class Split:
    train_end: int
    validation_end: int
    test_end: int


def chronological_split(rows: int, train_fraction: float = 0.60, validation_fraction: float = 0.20) -> Split:
    train_end = int(rows * train_fraction)
    validation_end = int(rows * (train_fraction + validation_fraction))
    return Split(train_end, validation_end, rows)


def run_policy_backtest(prices: pd.DataFrame, symbols: tuple[str, ...], start: int, stop: int, action_fn, fee_bps: float = 5.0) -> pd.DataFrame:
    """Run one policy over a fixed, contiguous out-of-sample date range."""
    env = DailyStockEnv(
        prices, symbols=symbols, start_index=start, stop_index=stop,
        episode_steps=stop - start, fee_bps=fee_bps,
    )
    obs, info = env.reset(seed=7, options={"start_index": start})
    rows = []
    done = False
    while not done:
        action = np.asarray(action_fn(obs), dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append(info)
        done = terminated or truncated
    env.close()
    return pd.DataFrame(rows).set_index("date")


def buy_and_hold(prices: pd.DataFrame, symbols: tuple[str, ...], start: int, stop: int, fee_bps: float = 5.0) -> pd.DataFrame:
    """Buy equal dollar amounts of each stock once, then hold fixed shares."""
    values = prices.loc[:, list(symbols)].iloc[start:stop + 1]
    gross_equity = (values / values.iloc[0]).mean(axis=1).to_numpy()
    daily = np.diff(gross_equity) / gross_equity[:-1]
    daily[0] = (1.0 - fee_bps / 10_000.0) * gross_equity[1] - 1.0
    equity = np.cumprod(np.maximum(1e-8, 1.0 + daily))
    return _equity_frame(values.index[1:], equity, daily, np.r_[1.0, np.zeros(max(0, len(daily) - 1))])


def benchmark_spy(prices: pd.DataFrame, start: int, stop: int, fee_bps: float = 5.0) -> pd.DataFrame:
    values = prices["SPY"].iloc[start:stop + 1]
    gross_equity = values.to_numpy() / values.iloc[0]
    daily = np.diff(gross_equity) / gross_equity[:-1]
    daily[0] = (1.0 - fee_bps / 10_000.0) * gross_equity[1] - 1.0
    equity = np.cumprod(np.maximum(1e-8, 1.0 + daily))
    return _equity_frame(values.index[1:], equity, daily, np.r_[1.0, np.zeros(max(0, len(daily) - 1))])


def spy_trend_filter(prices: pd.DataFrame, symbols: tuple[str, ...], start: int, stop: int, fee_bps: float = 5.0) -> pd.DataFrame:
    """Daily equal-weight target allocations gated by SPY's backward-looking 200-day trend."""
    spy = prices["SPY"]
    above_trend = spy > spy.rolling(200, min_periods=200).mean()
    exposure = above_trend.iloc[start:stop].to_numpy(dtype=float)
    return run_target_exposures(prices, symbols, start, stop, exposure, fee_bps)


def run_target_exposures(prices: pd.DataFrame, symbols: tuple[str, ...], start: int, stop: int, exposures: np.ndarray, fee_bps: float = 5.0) -> pd.DataFrame:
    """Apply daily equal-weight target allocations and charge costs on all stock trades."""
    values = prices.loc[:, list(symbols)]
    asset_values = np.zeros(len(symbols), dtype=float)
    cash = 1.0
    equity = 1.0
    peak = 1.0
    fee_rate = fee_bps / 10_000.0
    rows = []
    for offset, target_exposure in enumerate(exposures):
        index = start + offset
        target = np.full(len(symbols), target_exposure * equity / len(symbols))
        for _ in range(3):
            turnover = np.abs(target - asset_values).sum() / equity
            target_equity = equity - turnover * fee_rate * equity
            target = np.full(len(symbols), target_exposure * target_equity / len(symbols))
        turnover = np.abs(target - asset_values).sum() / equity
        cost = turnover * fee_rate * equity
        cash = equity - cost - target.sum()
        returns = values.iloc[index + 1].to_numpy() / values.iloc[index].to_numpy() - 1.0
        asset_values = target * (1.0 + returns)
        previous_equity = equity
        equity = cash + asset_values.sum()
        net_return = equity / previous_equity - 1.0
        peak = max(peak, equity)
        rows.append({
            "equity": equity,
            "daily_return": net_return,
            "turnover": turnover,
            "drawdown": equity / peak - 1.0,
        })
    frame = pd.DataFrame(rows, index=prices.index[start + 1:stop + 1])
    frame.index.name = "date"
    return frame


def _equity_frame(dates, equity, returns, turnover) -> pd.DataFrame:
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return pd.DataFrame({"equity": equity, "daily_return": returns, "turnover": turnover, "drawdown": equity / peak - 1.0}, index=pd.Index(dates, name="date"))


def performance_metrics(frame: pd.DataFrame) -> dict[str, float | bool | int | None]:
    returns = frame["daily_return"].to_numpy(dtype=float)
    equity = frame["equity"].to_numpy(dtype=float)
    ruin_mask = (equity <= 1e-10) | (returns <= -1.0 + 1e-10)
    ruin_positions = np.flatnonzero(ruin_mask)
    years = max(len(returns) / 252.0, 1 / 252.0)
    volatility = float(np.std(returns, ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0
    sharpe = float(np.mean(returns) / np.std(returns, ddof=1) * np.sqrt(252)) if len(returns) > 1 and np.std(returns, ddof=1) > 0 else 0.0
    return {
        "total_return_pct": float((equity[-1] - 1.0) * 100.0),
        "cagr_pct": float((equity[-1] ** (1.0 / years) - 1.0) * 100.0) if equity[-1] > 0 else -100.0,
        "annual_volatility_pct": volatility * 100.0,
        "sharpe": sharpe,
        "max_drawdown_pct": float(frame["drawdown"].min() * 100.0),
        "annual_turnover": float(frame["turnover"].sum() / years),
        "observations": float(len(frame)),
        "ruined": bool(ruin_positions.size),
        "ruin_observation": int(ruin_positions[0] + 1) if ruin_positions.size else None,
    }


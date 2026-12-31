"""Held-out intraday execution-lag and all-in trading-cost stress study.

This module intentionally depends only on the data loader, NumPy, and pandas;
it can audit execution assumptions without loading a GPU policy or Stockfish RL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars


FACTOR_NAMES = (
    "return_1bar", "momentum_3bar", "momentum_12bar", "momentum_78bar",
    "vol_adjusted_12bar", "vol_adjusted_78bar", "vwap_deviation",
    "range_reversal", "momentum_3_12", "momentum_12_78",
    "momentum_plus_vwap", "short_reversal",
)


def _feature_matrix(
    timestamps: pd.DatetimeIndex,
    close: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    train_end: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Build the same causal channels used by IntradayPortfolioEnv.

    Channel normalization is fitted on training bars only. Each factor score
    at bar t depends on OHLCV through t and never on a later row.
    """
    if train_end < 1 or train_end > len(timestamps):
        raise ValueError("train_end must be inside the supplied timestamp index")
    close = close.reindex(index=timestamps).astype(float)
    high = high.reindex(index=timestamps, columns=close.columns).astype(float)
    low = low.reindex(index=timestamps, columns=close.columns).astype(float)
    volume = volume.reindex(index=timestamps, columns=close.columns).astype(float).fillna(0.0)
    by_session = pd.Series(timestamps.normalize(), index=timestamps)
    per_session = pd.Series(1, index=timestamps).groupby(by_session).sum()
    bars_per_session = max(1, int(round(float(per_session.median()))))

    logp = np.log(close.where(close > 0))
    logret = logp.diff()
    channels = [
        logret,
        logp - logp.shift(3),
        logp - logp.shift(12),
        logp - logp.shift(78),
        logret.rolling(12, min_periods=6).std() * np.sqrt(bars_per_session * 252),
        logret.rolling(78, min_periods=39).std() * np.sqrt(bars_per_session * 252),
        (high - low) / close,
    ]
    typical = (high + low + close) / 3.0
    vwap = (typical * volume).groupby(by_session).cumsum() / (
        volume.groupby(by_session).cumsum().replace(0.0, np.nan)
    )
    channels.append(close / vwap - 1.0)
    log_volume = np.log1p(volume)
    rolling_mean = log_volume.rolling(78, min_periods=20).mean()
    rolling_std = log_volume.rolling(78, min_periods=20).std().replace(0.0, np.nan)
    channels.append((log_volume - rolling_mean) / rolling_std)
    minute_of_day = np.asarray(timestamps.hour * 60 + timestamps.minute, dtype=np.float64)
    session_progress = np.clip((minute_of_day - 570.0) / 390.0, 0.0, 1.0)
    channels.append(pd.DataFrame(
        np.broadcast_to(session_progress[:, None], (len(timestamps), close.shape[1])),
        index=timestamps, columns=close.columns,
    ))
    raw = np.stack([x.to_numpy(dtype=np.float64) for x in channels], axis=-1)
    eligible_features = np.isfinite(raw).all(axis=-1) & np.isfinite(close.to_numpy()) & (close.to_numpy() > 0)
    train_values = raw[:train_end]
    finite = np.isfinite(train_values)
    counts = finite.sum(axis=(0, 1))
    mean = np.zeros(raw.shape[-1], dtype=np.float64)
    np.divide(np.where(finite, train_values, 0.0).sum(axis=(0, 1)), counts,
              out=mean, where=counts > 0)
    centered = np.where(finite, train_values - mean, 0.0)
    variance = np.zeros_like(mean)
    np.divide((centered * centered).sum(axis=(0, 1)), counts,
              out=variance, where=counts > 0)
    std = np.sqrt(variance)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    normalized = np.clip(np.nan_to_num((raw - mean) / std, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0)
    f = normalized
    scores = {
        "return_1bar": f[:, :, 0],
        "momentum_3bar": f[:, :, 1],
        "momentum_12bar": f[:, :, 2],
        "momentum_78bar": f[:, :, 3],
        "vol_adjusted_12bar": f[:, :, 2] - 0.5 * f[:, :, 4],
        "vol_adjusted_78bar": f[:, :, 3] - 0.5 * f[:, :, 5],
        "vwap_deviation": f[:, :, 7],
        "range_reversal": -f[:, :, 6],
        "momentum_3_12": 0.5 * f[:, :, 1] + 0.5 * f[:, :, 2],
        "momentum_12_78": 0.5 * f[:, :, 2] + 0.5 * f[:, :, 3],
        "momentum_plus_vwap": 0.7 * f[:, :, 2] + 0.3 * f[:, :, 7],
        "short_reversal": -0.7 * f[:, :, 0] - 0.3 * f[:, :, 1],
    }
    return raw, eligible_features, scores


def _daily_metrics(daily_returns: pd.Series, daily_turnover: pd.Series | None = None) -> dict:
    values = np.asarray(daily_returns, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("A metric window must contain at least one finite daily return")
    volatility = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    sharpe = float(np.mean(values) / volatility * np.sqrt(252.0)) if volatility > 0 else 0.0
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    total = float(equity[-1] - 1.0)
    cagr = float(equity[-1] ** (252.0 / len(values)) - 1.0) if equity[-1] > 0 else -1.0
    result = {
        "sessions": int(len(values)),
        "total_return_pct": total * 100.0,
        "cagr_pct": cagr * 100.0,
        "annual_volatility_pct": volatility * np.sqrt(252.0) * 100.0,
        "sharpe": sharpe,
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
        "positive_session_fraction": float(np.mean(values > 0.0)),
    }
    if daily_turnover is not None:
        turnover = np.asarray(daily_turnover, dtype=np.float64)
        result["annual_turnover"] = float(np.mean(turnover) * 252.0)
    return result


def _session_flat_spy_returns(
    timestamps: pd.DatetimeIndex,
    spy_open: np.ndarray,
    *,
    fill_start: int,
    exposure: float,
    all_in_cost_bps_per_side: float,
) -> pd.Series:
    """SPY open-to-last-bar-open reference with the same daily flat rule."""
    cost_rate = float(all_in_cost_bps_per_side) / 10_000.0
    session = timestamps.normalize()
    output = {}
    for day in pd.DatetimeIndex(session[fill_start:]).unique():
        indices = np.flatnonzero((session == day) & (np.arange(len(session)) >= fill_start))
        if len(indices) < 2:
            output[day] = 0.0
            continue
        entry, exit_ = int(indices[0]), int(indices[-1])
        p0, p1 = spy_open[entry], spy_open[exit_]
        if not (np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0):
            output[day] = 0.0
            continue
        entry_cost = exposure * cost_rate
        invested = exposure * (1.0 - entry_cost)
        cash = (1.0 - entry_cost) - invested
        marked = invested * (p1 / p0)
        pre_exit = cash + marked
        exit_cost = marked * cost_rate
        output[day] = pre_exit - exit_cost - 1.0
    return pd.Series(output, dtype=np.float64).sort_index()


def _bootstrap_sharpe(values: np.ndarray, *, reps: int = 2000, block: int = 5, seed: int = 20261224) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    count = int(np.ceil(len(values) / block))
    offsets = np.arange(block, dtype=np.int64)
    estimates = np.empty(reps, dtype=np.float64)
    for sample in range(reps):
        starts = rng.integers(0, len(values), size=count)
        indices = ((starts[:, None] + offsets[None, :]) % len(values)).reshape(-1)[:len(values)]
        draw = values[indices]
        std = float(np.std(draw, ddof=1))
        estimates[sample] = float(np.mean(draw) / std * np.sqrt(252.0)) if std > 0 else 0.0
    return [float(x) for x in np.percentile(estimates, [2.5, 97.5])]


def _select_names(scores: np.ndarray, eligible: np.ndarray, *, top_k: int, exposure: float) -> dict[int, float]:
    candidates = np.flatnonzero(eligible & np.isfinite(scores))
    if not len(candidates) or exposure <= 0:
        return {}
    count = min(top_k, len(candidates))
    chosen = candidates[np.argsort(scores[candidates], kind="stable")[-count:]]
    return {int(index): float(exposure / count) for index in chosen}


def _simulate(
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    opens: np.ndarray,
    closes: np.ndarray,
    feature_valid: np.ndarray,
    factor_scores: np.ndarray,
    spy_close: np.ndarray,
    dollar_adv: np.ndarray,
    *,
    fill_start: int,
    fill_stop: int,
    rebalance_mode: str,
    top_k: int,
    exposure: float,
    spy_sma_bars: int,
    latency_bars: int,
    all_in_cost_bps_per_side: float,
    initial_capital: float = 100_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    """Replay target weights at next opens; latency uses older completed-bar signals."""
    if latency_bars < 0 or all_in_cost_bps_per_side < 0:
        raise ValueError("latency and all-in costs must be non-negative")
    if rebalance_mode not in {"every_bar", "session_open"}:
        raise ValueError("rebalance_mode must be 'every_bar' or 'session_open'")
    n_time, n_symbols = opens.shape
    if closes.shape != opens.shape or feature_valid.shape != opens.shape or factor_scores.shape != opens.shape:
        raise ValueError("market and signal panels must have the same shape")
    if len(symbols) != n_symbols or len(timestamps) != n_time:
        raise ValueError("symbol and timestamp lengths must match market panels")
    if not 0 <= fill_start < fill_stop <= n_time:
        raise ValueError("fill window must be a non-empty range inside the timestamp index")
    session = timestamps.normalize()
    last_bar = np.r_[session[:-1] != session[1:], True]
    if spy_sma_bars:
        spy_ma = pd.Series(spy_close).rolling(spy_sma_bars, min_periods=spy_sma_bars).mean().to_numpy()
    else:
        spy_ma = np.full(n_time, np.nan)
    fee_rate = float(all_in_cost_bps_per_side) / 10_000.0
    cash = float(initial_capital)
    asset_values: dict[int, float] = {}
    mark_prices: dict[int, float] = {}
    bar_rows, event_rows, participations = [], [], []

    for fill_index in range(fill_start, fill_stop):
        decision_index = fill_index - 1
        signal_index = decision_index - latency_bars
        force_flat = bool(last_bar[fill_index] or fill_index == fill_stop - 1)
        session_open = bool(fill_index == 0 or session[fill_index] != session[fill_index - 1])
        hold_existing = rebalance_mode == "session_open" and not session_open and not force_flat
        chosen: dict[int, float] = {}
        if signal_index >= 0 and not force_flat and not hold_existing:
            allowed = bool(
                not spy_sma_bars
                or (np.isfinite(spy_ma[signal_index]) and spy_close[signal_index] > spy_ma[signal_index])
            )
            if allowed:
                chosen = _select_names(
                    factor_scores[signal_index], feature_valid[signal_index],
                    top_k=top_k, exposure=exposure,
                )
        fill_open, fill_close = opens[fill_index], closes[fill_index]
        chosen = {index: weight for index, weight in chosen.items()
                  if np.isfinite(fill_open[index]) and fill_open[index] > 0}
        original_equity = float(cash + sum(asset_values.values()))
        if original_equity <= 0:
            raise FloatingPointError("portfolio equity became non-positive")

        overnight, locked = {}, {}
        for index, value in asset_values.items():
            previous_mark, open_price = mark_prices.get(index), fill_open[index]
            if previous_mark is None or not np.isfinite(previous_mark) or previous_mark <= 0:
                raise RuntimeError(f"Held security {symbols[index]} has no valid prior mark")
            if not np.isfinite(open_price) or open_price <= 0:
                overnight[index] = value
                locked[index] = value
            else:
                overnight[index] = value * (open_price / previous_mark)
        pretrade_equity = float(cash + sum(overnight.values()))
        locked_equity = float(sum(locked.values()))
        requested_weight = float(sum(chosen.values()))
        target_shares = ({index: weight / requested_weight for index, weight in chosen.items()}
                         if requested_weight > 0 else {})
        if hold_existing:
            target_values = dict(overnight)
            turnover = 0.0
            cost = 0.0
            target_cash = cash
        else:
            target_values = dict(locked)
            for _ in range(16):
                turnover = sum(abs(target_values.get(index, 0.0) - overnight.get(index, 0.0))
                               for index in set(overnight) | set(target_values)) / pretrade_equity
                after_cost = max(0.0, pretrade_equity * (1.0 - turnover * fee_rate))
                budget = max(0.0, requested_weight * after_cost - locked_equity)
                target_values = dict(locked)
                target_values.update({index: share * budget for index, share in target_shares.items()})
            turnover = sum(abs(target_values.get(index, 0.0) - overnight.get(index, 0.0))
                           for index in set(overnight) | set(target_values)) / pretrade_equity
            cost = turnover * fee_rate * pretrade_equity
            after_cost = max(0.0, pretrade_equity - cost)
            budget = max(0.0, requested_weight * after_cost - locked_equity)
            target_values = dict(locked)
            target_values.update({index: share * budget for index, share in target_shares.items()})
            target_cash = max(0.0, after_cost - sum(target_values.values()))

        next_values, next_marks = {}, {}
        for index, value in target_values.items():
            if index in locked:
                mark = fill_close[index]
                previous_mark = mark_prices[index]
                if np.isfinite(mark) and mark > 0:
                    next_values[index] = value * (mark / previous_mark)
                    next_marks[index] = float(mark)
                else:
                    next_values[index] = value
                    next_marks[index] = float(previous_mark)
                continue
            open_price, close_price = fill_open[index], fill_close[index]
            mark = close_price if np.isfinite(close_price) and close_price > 0 else open_price
            if np.isfinite(open_price) and open_price > 0:
                next_values[index] = value * (mark / open_price)
                next_marks[index] = float(mark)
        cash = target_cash
        asset_values, mark_prices = next_values, next_marks
        equity = float(cash + sum(asset_values.values()))
        daily_return = equity / original_equity - 1.0
        traded_notional = 0.0
        for index in set(overnight) | set(target_values):
            order_notional = abs(target_values.get(index, 0.0) - overnight.get(index, 0.0))
            traded_notional += order_notional
            if order_notional > 0 and signal_index >= 0:
                adv = dollar_adv[signal_index, index]
                if np.isfinite(adv) and adv > 0:
                    participations.append(order_notional / adv)
        event_rows.append({
            "signal_index": signal_index,
            "decision_index": decision_index,
            "fill_index": fill_index,
            "signal_timestamp": str(timestamps[signal_index]) if signal_index >= 0 else None,
            "decision_timestamp": str(timestamps[decision_index]) if decision_index >= 0 else None,
            "fill_timestamp": str(timestamps[fill_index]),
            "signal_delay_bars": int(latency_bars),
            "rebalance_mode": rebalance_mode,
            "forced_flatten": force_flat,
            "selected_symbols": json.dumps([symbols[index] for index in (asset_values if hold_existing else chosen)]),
            "target_exposure": float(sum(target_values.values()) / pretrade_equity),
            "turnover": float(turnover),
            "transaction_cost": float(cost),
            "traded_notional": float(traded_notional),
        })
        bar_rows.append({
            "timestamp": timestamps[fill_index],
            "session": timestamps[fill_index].normalize(),
            "daily_return": float(daily_return),
            "turnover": float(turnover),
            "transaction_cost": float(cost),
            "equity": equity,
            "exposure": float(sum(asset_values.values()) / equity) if equity > 0 else 0.0,
        })
    bars = pd.DataFrame(bar_rows)
    daily = bars.groupby("session", sort=True).agg(
        daily_return=("daily_return", lambda x: float(np.prod(1.0 + x.to_numpy()) - 1.0)),
        turnover=("turnover", "sum"),
        transaction_cost=("transaction_cost", "sum"),
        closing_equity=("equity", "last"),
        max_bar_exposure=("exposure", "max"),
    )
    return daily, pd.DataFrame(event_rows), participations


def _scenario_metrics(daily: pd.DataFrame, participation: list[float]) -> dict:
    returns = daily.daily_return.to_numpy(dtype=np.float64)
    result = _daily_metrics(daily.daily_return, daily.turnover)
    result["sharpe_block_bootstrap_5session_95pct"] = _bootstrap_sharpe(returns)
    positive_indices = np.flatnonzero(returns > 0.0)
    top_indices = positive_indices[np.argsort(returns[positive_indices])[-5:]][::-1] if len(positive_indices) else np.array([], dtype=int)
    positive_sum = float(np.maximum(returns, 0.0).sum())
    top_sum = float(returns[top_indices].sum()) if len(top_indices) else 0.0
    leave_top = np.delete(returns, top_indices)
    result["positive_session_concentration"] = {
        "positive_sessions": int(len(positive_indices)),
        "largest_positive_session_pct": float(returns[top_indices[0]] * 100.0) if len(top_indices) else 0.0,
        "top_5_positive_sessions_sum_pct": top_sum * 100.0,
        "top_5_share_of_positive_session_returns": float(top_sum / positive_sum) if positive_sum > 0 else 0.0,
        "sharpe_after_dropping_top_5_positive_sessions": (
            _daily_metrics(pd.Series(leave_top))["sharpe"] if len(leave_top) >= 2 else 0.0
        ),
        "total_return_after_dropping_top_5_positive_sessions_pct": (
            float((np.prod(1.0 + leave_top) - 1.0) * 100.0) if len(leave_top) else 0.0
        ),
    }
    if len(returns) >= 63:
        rolling = pd.Series(returns).rolling(63).apply(
            lambda values: float(np.mean(values) / np.std(values, ddof=1) * np.sqrt(252.0))
            if np.std(values, ddof=1) > 0 else 0.0,
            raw=True,
        ).dropna().to_numpy()
        result["rolling_63session_sharpe"] = {
            "windows": int(len(rolling)),
            "median": float(np.median(rolling)),
            "min": float(np.min(rolling)),
            "fraction_at_or_above_1_5": float(np.mean(rolling >= 1.5)),
        }
    else:
        result["rolling_63session_sharpe"] = {"windows": 0, "reason": "fewer than 63 test sessions"}
    if participation:
        p = np.asarray(participation, dtype=np.float64)
        result["order_notional_as_fraction_of_trailing_20bar_dollar_volume"] = {
            "orders": int(len(p)),
            "median_pct": float(np.median(p) * 100.0),
            "p95_pct": float(np.percentile(p, 95) * 100.0),
            "p99_pct": float(np.percentile(p, 99) * 100.0),
            "max_pct": float(np.max(p) * 100.0),
        }
    else:
        result["order_notional_as_fraction_of_trailing_20bar_dollar_volume"] = {"orders": 0}
    return result


def run(args: argparse.Namespace) -> dict:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    benchmark = args.benchmark.upper()
    if benchmark not in set(frame.symbol):
        raise ValueError(f"Benchmark {benchmark} is absent from the bar file")
    symbols = sorted(set(frame.symbol) - {benchmark})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=benchmark)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    if len(sessions) < 100:
        raise ValueError("Need at least 100 complete or partial trading sessions for this study")
    train_end_session = int(len(sessions) * 0.60)
    validation_end_session = int(len(sessions) * 0.80)
    validation_start = int(timestamps.searchsorted(sessions[train_end_session]))
    test_start = int(timestamps.searchsorted(sessions[validation_end_session]))
    train_end = validation_start

    opens = panels["open"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    closes = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    highs = panels["high"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    lows = panels["low"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    volumes = panels["volume"].reindex(columns=symbols).fillna(0.0).to_numpy(dtype=np.float64)
    spy_close = panels["close"][benchmark].to_numpy(dtype=np.float64)
    spy_open = panels["open"][benchmark].to_numpy(dtype=np.float64)
    _, feature_valid, factor_matrices = _feature_matrix(
        timestamps, panels["close"].reindex(columns=symbols),
        panels["high"].reindex(columns=symbols), panels["low"].reindex(columns=symbols),
        panels["volume"].reindex(columns=symbols), train_end=train_end,
    )
    dollar_volume = np.maximum(0.0, closes * volumes)
    dollar_adv = pd.DataFrame(dollar_volume, index=timestamps).rolling(20, min_periods=20).mean().to_numpy()

    validation_rows = []
    base_cost = float(args.selection_cost_bps)
    for mode in args.rebalance_modes:
        for factor in FACTOR_NAMES:
            for direction in (1, -1):
                daily, _, _ = _simulate(
                    timestamps, symbols, opens, closes, feature_valid,
                    factor_matrices[factor] * direction, spy_close, dollar_adv,
                    fill_start=max(1, validation_start), fill_stop=test_start,
                    rebalance_mode=mode, top_k=args.top_k, exposure=args.exposure,
                    spy_sma_bars=args.spy_sma_bars, latency_bars=0,
                    all_in_cost_bps_per_side=base_cost,
                    initial_capital=args.capital,
                )
                metrics = _daily_metrics(daily.daily_return, daily.turnover)
                validation_rows.append({
                    "rebalance_mode": mode,
                    "factor": factor, "direction": "highest" if direction == 1 else "lowest",
                    "selection_cost_bps_per_side": base_cost,
                    "validation_sharpe": metrics["sharpe"],
                    "validation_total_return_pct": metrics["total_return_pct"],
                    "validation_max_drawdown_pct": metrics["max_drawdown_pct"],
                })
    validation_rows.sort(key=lambda row: row["validation_sharpe"], reverse=True)
    selected_by_mode = {
        mode: max((row for row in validation_rows if row["rebalance_mode"] == mode),
                  key=lambda row: row["validation_sharpe"])
        for mode in args.rebalance_modes
    }
    scenario_rows, daily_outputs = [], []
    spy_benchmark_by_cost = {}
    for cost_bps in args.cost_bps_per_side:
        benchmark_returns = _session_flat_spy_returns(
            timestamps, spy_open, fill_start=max(1, test_start),
            exposure=args.exposure, all_in_cost_bps_per_side=cost_bps,
        )
        spy_benchmark_by_cost[str(float(cost_bps))] = _daily_metrics(benchmark_returns)
    for mode, selected in selected_by_mode.items():
        direction = 1 if selected["direction"] == "highest" else -1
        selected_scores = factor_matrices[selected["factor"]] * direction
        for latency in args.latency_bars:
            for cost_bps in args.cost_bps_per_side:
                daily, events, participation = _simulate(
                    timestamps, symbols, opens, closes, feature_valid,
                    selected_scores, spy_close, dollar_adv,
                    fill_start=max(1, test_start), fill_stop=len(timestamps),
                    rebalance_mode=mode, top_k=args.top_k, exposure=args.exposure,
                    spy_sma_bars=args.spy_sma_bars, latency_bars=latency,
                    all_in_cost_bps_per_side=cost_bps,
                    initial_capital=args.capital,
                )
                metrics = _scenario_metrics(daily, participation)
                scenario_key = f"{mode}_lag{latency}_cost{cost_bps:g}bp"
                scenario_rows.append({
                    "scenario": scenario_key,
                    "rebalance_mode": mode,
                    "selected_factor": selected["factor"],
                    "selected_direction": selected["direction"],
                    "signal_delay_bars": int(latency),
                    "all_in_cost_bps_per_side": float(cost_bps),
                    **metrics,
                })
                daily_export = daily.reset_index().copy()
                daily_export["scenario"] = scenario_key
                daily_outputs.append(daily_export)
                events["scenario"] = scenario_key
                events.to_csv(
                    Path(args.output).with_name(Path(args.output).stem + f"_{scenario_key}_fills.csv"),
                    index=False,
                )

    result = {
        "protocol": (
            "Causal completed-bar factors; 60/20/20 chronological split; validation selects one factor/direction "
            "at zero signal delay and the stated selection cost; test applies stale completed-bar signals and "
            "all-in per-side cost scenarios; session-flat target-weight replay at next available open."
        ),
        "data": {
            "provider": manifest.get("fetch_manifest", {}).get("provider", "unknown"),
            "interval": manifest.get("fetch_manifest", {}).get("interval", "unknown"),
            "timezone": manifest.get("timezone"),
            "symbols": len(symbols),
            "benchmark": benchmark,
            "start": str(timestamps[0]),
            "end": str(timestamps[-1]),
            "sha256": manifest.get("sha256"),
            "limitations": [
            "OHLCV bars are not consolidated quote or tick data and do not establish executable fills.",
                "Current index constituents are applied historically; survivorship and delisting bias remain.",
                "Cost values are all-in per-side stress assumptions, not measured historical bid/ask spreads or market impact.",
            ],
        },
        "split": {
            "train_sessions": int(train_end_session),
            "validation_sessions": int(validation_end_session - train_end_session),
            "test_sessions": int(len(sessions) - validation_end_session),
            "validation_start": str(sessions[train_end_session]),
            "test_start": str(sessions[validation_end_session]),
            "test_end": str(sessions[-1]),
        },
        "portfolio": {
            "capital_usd_for_participation_estimates": float(args.capital),
            "top_k": int(args.top_k),
            "gross_exposure": float(args.exposure),
            "spy_sma_bars": int(args.spy_sma_bars),
            "all_in_cost_interpretation": "cost per dollar bought or sold, covering commission + half-spread + slippage as a stress proxy",
        },
        "validation_selection_by_rebalance_mode": selected_by_mode,
        "validation_grid": validation_rows,
        "session_flat_spy_benchmark_by_cost_bps_per_side": spy_benchmark_by_cost,
        "test_scenarios": scenario_rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    pd.concat(daily_outputs, ignore_index=True).to_csv(
        output.with_name(output.stem + "_test_daily.csv"), index=False,
    )
    output.with_name(output.stem + "_validation_grid.csv").write_text(
        pd.DataFrame(validation_rows).to_csv(index=False)
    )
    print(json.dumps({
        "output": str(output),
        "validation_selection_by_rebalance_mode": selected_by_mode,
        "test_scenarios": scenario_rows,
    }, indent=2))
    return result


def _csv_values(text: str, cast):
    return [cast(value.strip()) for value in text.split(",") if value.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/intraday_execution_stress.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--spy-sma-bars", type=int, default=78)
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--selection-cost-bps", type=float, default=5.0)
    parser.add_argument("--rebalance-modes", default="every_bar,session_open")
    parser.add_argument("--latency-bars", default="0,1,2,4")
    parser.add_argument("--cost-bps-per-side", default="1,5,10,25,50")
    args = parser.parse_args()
    args.latency_bars = _csv_values(args.latency_bars, int)
    args.cost_bps_per_side = _csv_values(args.cost_bps_per_side, float)
    args.rebalance_modes = _csv_values(args.rebalance_modes, str)
    if args.top_k < 1 or not 0.0 <= args.exposure <= 1.0:
        parser.error("top-k must be positive and exposure must be in [0,1]")
    if args.capital <= 0 or args.selection_cost_bps < 0:
        parser.error("capital must be positive and selection cost must be non-negative")
    if not args.latency_bars or min(args.latency_bars) < 0:
        parser.error("latency-bars must be a non-empty comma-separated list of non-negative integers")
    if not args.cost_bps_per_side or min(args.cost_bps_per_side) < 0:
        parser.error("cost-bps-per-side must be a non-empty comma-separated list of non-negative values")
    if not args.rebalance_modes or set(args.rebalance_modes) - {"every_bar", "session_open"}:
        parser.error("rebalance-modes must contain every_bar and/or session_open")
    run(args)


if __name__ == "__main__":
    main()

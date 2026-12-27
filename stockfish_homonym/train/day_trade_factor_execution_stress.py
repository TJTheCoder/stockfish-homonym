"""Replay selected daily factor rules with stale signals and trading frictions.

This research utility uses only NumPy and pandas. It does not import Stockfish RL or
PyTorch and does not refit or reselect a rule on the test dates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import valid_ohlcv_mask


def _maximum_eligible_price(liquidity: dict) -> float:
    """Read an optional price ceiling; null/missing preserves the uncapped screen."""
    value = liquidity.get("max_price")
    return float("inf") if value is None else float(value)


def _metrics(returns: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(returns, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError("metric window must contain finite daily returns")
    sigma = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    sharpe = float(np.mean(values) / sigma * np.sqrt(252.0)) if sigma > 0 else 0.0
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return {
        "sessions": int(len(values)),
        "total_return_pct": float((equity[-1] - 1.0) * 100.0),
        "cagr_pct": float((equity[-1] ** (252.0 / len(values)) - 1.0) * 100.0)
        if equity[-1] > 0 else -100.0,
        "annual_volatility_pct": float(sigma * np.sqrt(252.0) * 100.0),
        "sharpe": sharpe,
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
        "positive_session_fraction": float(np.mean(values > 0.0)),
    }


def _bootstrap_sharpe(values: np.ndarray, *, reps: int = 2000, block: int = 5,
                      seed: int = 20261224) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    block_count = int(np.ceil(len(values) / block))
    offsets = np.arange(block, dtype=np.int64)
    estimates = np.empty(reps, dtype=np.float64)
    for sample in range(reps):
        starts = rng.integers(0, len(values), size=block_count)
        indices = ((starts[:, None] + offsets[None, :]) % len(values)).reshape(-1)[:len(values)]
        draw = values[indices]
        sigma = float(np.std(draw, ddof=1))
        estimates[sample] = float(np.mean(draw) / sigma * np.sqrt(252.0)) if sigma > 0 else 0.0
    return [float(x) for x in np.percentile(estimates, [2.5, 97.5])]


def _stress_metrics(returns: np.ndarray) -> dict:
    values = np.asarray(returns, dtype=np.float64)
    result = _metrics(values)
    result["sharpe_block_bootstrap_5session_95pct"] = _bootstrap_sharpe(values)
    if len(values) >= 63:
        rolling = pd.Series(values).rolling(63).apply(
            lambda x: float(np.mean(x) / np.std(x, ddof=1) * np.sqrt(252.0))
            if np.std(x, ddof=1) > 0 else 0.0, raw=True,
        ).dropna().to_numpy()
        result["rolling_63session_sharpe"] = {
            "windows": int(len(rolling)),
            "median": float(np.median(rolling)),
            "minimum": float(np.min(rolling)),
            "fraction_at_or_above_1_5": float(np.mean(rolling >= 1.5)),
        }
    else:
        result["rolling_63session_sharpe"] = {"windows": 0}
    positive = np.flatnonzero(values > 0.0)
    top = positive[np.argsort(values[positive])[-5:]][::-1] if len(positive) else np.array([], dtype=int)
    remaining = np.delete(values, top)
    result["positive_session_concentration"] = {
        "positive_sessions": int(len(positive)),
        "top_5_positive_sessions_sum_pct": float(values[top].sum() * 100.0),
        "sharpe_after_dropping_top_5_positive_sessions":
            _metrics(remaining)["sharpe"] if len(remaining) >= 2 else 0.0,
    }
    return result


def _returns_for_fills(
    *,
    fill_indices: np.ndarray,
    ranked_candidates: list[np.ndarray],
    opens: np.ndarray,
    closes: np.ndarray,
    spy_close: np.ndarray,
    gate_window: int,
    top_k: int,
    gross_exposure: float,
    fee_bps_per_side: float,
    borrow_apr: float,
    lag_sessions: int,
    portfolio_side: str = "long_short",
) -> np.ndarray:
    """Replay prior-close rankings at next open, with optional stale sessions."""
    if portfolio_side not in {"long_short", "long_only", "short_only"}:
        raise ValueError("portfolio_side must be long_short, long_only, or short_only")
    if lag_sessions < 0 or fee_bps_per_side < 0 or borrow_apr < 0:
        raise ValueError("latency, costs, and borrow must be non-negative")
    gate_mean = (pd.Series(spy_close).rolling(gate_window, min_periods=gate_window)
                 .mean().to_numpy() if gate_window else None)
    fee_rate = float(fee_bps_per_side) / 10_000.0
    borrow_daily = float(borrow_apr) / 252.0
    side_weight = float(gross_exposure) / (2.0 if portfolio_side == "long_short" else 1.0)
    output = np.zeros(len(fill_indices), dtype=np.float64)
    for offset, fill_index in enumerate(fill_indices):
        signal_index = int(fill_index) - 1 - int(lag_sessions)
        if signal_index < 0:
            continue
        if gate_window and not (
            np.isfinite(gate_mean[signal_index])
            and spy_close[signal_index] > gate_mean[signal_index]
        ):
            continue
        candidates = ranked_candidates[signal_index]
        max_count = len(candidates) // 2 if portfolio_side == "long_short" else len(candidates)
        count = min(int(top_k), max_count)
        if count < 1:
            continue
        shorts = (candidates[:count] if portfolio_side in {"long_short", "short_only"}
                  else np.empty(0, dtype=np.int64))
        longs = (candidates[-count:] if portfolio_side in {"long_short", "long_only"}
                 else np.empty(0, dtype=np.int64))
        fill_open, fill_close = opens[fill_index], closes[fill_index]
        short_ok = (np.isfinite(fill_open[shorts]) & (fill_open[shorts] > 0)
                    & np.isfinite(fill_close[shorts]) & (fill_close[shorts] > 0))
        long_ok = (np.isfinite(fill_open[longs]) & (fill_open[longs] > 0)
                   & np.isfinite(fill_close[longs]) & (fill_close[longs] > 0))
        short_ratio = fill_close[shorts[short_ok]] / fill_open[shorts[short_ok]]
        long_ratio = fill_close[longs[long_ok]] / fill_open[longs[long_ok]]
        weight = side_weight / count
        gross = weight * (float(np.sum(long_ratio - 1.0))
                          - float(np.sum(short_ratio - 1.0)))
        entry_turnover = weight * (int(long_ok.sum()) + int(short_ok.sum()))
        exit_turnover = weight * float(np.sum(long_ratio) + np.sum(short_ratio))
        costs = fee_rate * (entry_turnover + exit_turnover)
        borrow = borrow_daily * weight * int(short_ok.sum())
        output[offset] = gross - costs - borrow
    return output


def _participation_summary(
    *,
    baseline_folds: list[dict],
    fill_arrays: list[np.ndarray],
    ranked_by_fold: list[list[np.ndarray]],
    opens: np.ndarray,
    closes: np.ndarray,
    spy_close: np.ndarray,
    adv: np.ndarray,
    returns_by_fold: list[np.ndarray],
    lag_sessions: int,
    portfolio_side: str = "long_short",
    capital_levels: tuple[float, ...] = (100_000.0, 1_000_000.0, 5_000_000.0),
) -> dict:
    """Estimate per-order size versus trailing 20-session dollar ADV."""
    observations = {capital: [] for capital in capital_levels}
    nav_multiple = 1.0
    for fold, fills, ranked, fold_returns in zip(
        baseline_folds, fill_arrays, ranked_by_fold, returns_by_fold
    ):
        rule = fold["selected_validation_rule"]
        gate_window = int(rule["spy_sma_sessions"])
        gate_mean = (pd.Series(spy_close).rolling(gate_window, min_periods=gate_window)
                     .mean().to_numpy() if gate_window else None)
        rule_side = str(rule.get("portfolio_side", portfolio_side))
        if rule_side not in {"long_short", "long_only", "short_only"}:
            raise ValueError(f"unsupported rule portfolio side: {rule_side}")
        side_weight = float(rule["gross_exposure"]) / (
            2.0 if rule_side == "long_short" else 1.0
        )
        top_k = int(rule["top_k_each_side"])
        for fill_index, daily_return in zip(fills, fold_returns):
            signal_index = int(fill_index) - 1 - int(lag_sessions)
            gate_passes = signal_index >= 0 and (
                not gate_window
                or (np.isfinite(gate_mean[signal_index])
                    and spy_close[signal_index] > gate_mean[signal_index])
            )
            if gate_passes:
                candidates = ranked[signal_index]
                max_count = len(candidates) // 2 if rule_side == "long_short" else len(candidates)
                count = min(top_k, max_count)
                if count > 0:
                    selected = []
                    if rule_side in {"long_short", "short_only"}:
                        selected.append(candidates[:count])
                    if rule_side in {"long_short", "long_only"}:
                        selected.append(candidates[-count:])
                    selected = np.concatenate(selected)
                    open_row, close_row = opens[fill_index], closes[fill_index]
                    valid = (np.isfinite(open_row[selected]) & (open_row[selected] > 0)
                             & np.isfinite(close_row[selected]) & (close_row[selected] > 0))
                    order_indices = selected[valid]
                    for symbol_index in order_indices:
                        trailing_adv = adv[signal_index, symbol_index]
                        if not (np.isfinite(trailing_adv) and trailing_adv > 0):
                            continue
                        for capital in capital_levels:
                            ratio_pct = (
                                nav_multiple * capital * side_weight / count
                                / trailing_adv * 100.0
                            )
                            observations[capital].append(float(ratio_pct))
            nav_multiple = max(0.0, nav_multiple * (1.0 + float(daily_return)))
    output = {}
    for capital, values in observations.items():
        p = np.asarray(values, dtype=np.float64)
        if not len(p):
            output[str(int(capital))] = {"orders": 0}
            continue
        output[str(int(capital))] = {
            "orders": int(len(p)),
            "median_pct_of_trailing_20session_dollar_adv": float(np.median(p)),
            "p95_pct_of_trailing_20session_dollar_adv": float(np.percentile(p, 95)),
            "p99_pct_of_trailing_20session_dollar_adv": float(np.percentile(p, 99)),
            "max_pct_of_trailing_20session_dollar_adv": float(np.max(p)),
            "fraction_over_1pct": float(np.mean(p > 1.0)),
            "fraction_over_5pct": float(np.mean(p > 5.0)),
            "fraction_over_10pct": float(np.mean(p > 10.0)),
        }
    return output


def _future_split_factors(
    timestamps: pd.DatetimeIndex,
    symbols: list[str],
    actions: pd.DataFrame,
) -> np.ndarray:
    """Map adjusted bars back across known split events, before each event.

    For a split ratio expressed as new shares / old shares, pre-event prices
    are multiplied by that ratio to approximate the as-traded price. This
    helper applies only actions present in the supplied snapshot.
    """
    factors = np.ones((len(timestamps), len(symbols)), dtype=np.float64)
    symbol_to_index = {symbol: i for i, symbol in enumerate(symbols)}
    required = {"symbol", "date", "split_ratio"}
    if not required.issubset(actions.columns):
        raise ValueError(f"split action data must contain {sorted(required)}")
    for row in actions.itertuples(index=False):
        symbol = str(getattr(row, "symbol")).upper().replace(".", "-")
        if symbol not in symbol_to_index:
            continue
        ratio = float(getattr(row, "split_ratio"))
        event_date = pd.Timestamp(getattr(row, "date"))
        if not (np.isfinite(ratio) and ratio > 0.0):
            raise ValueError(f"invalid split ratio for {symbol}: {ratio}")
        event_index = int(timestamps.searchsorted(event_date))
        if event_index > 0:
            factors[:event_index, symbol_to_index[symbol]] *= ratio
    return factors


def _split_aware_eligibility_inputs(closes, volumes, split_factors):
    """Return an as-traded price proxy and split-invariant dollar volume.

    Yahoo's historical OHLC and share volume are both adjusted for stock
    splits. Multiplying both by the split ratio again would distort ADV; their
    product is split-invariant on either share basis. Auto-adjusted close can
    still carry dividend adjustments, so this is not exact as-traded turnover.
    The supplied factor is used only to undo the split adjustment for
    price-based eligibility screens.
    """
    close_values = np.asarray(closes, dtype=np.float64)
    volume_values = np.asarray(volumes, dtype=np.float64)
    split_values = np.asarray(split_factors, dtype=np.float64)
    if close_values.shape != volume_values.shape or close_values.shape != split_values.shape:
        raise ValueError("closes, volumes, and split factors must have matching shapes")
    if not np.isfinite(split_values).all() or (split_values <= 0.0).any():
        raise ValueError("split factors must be finite and positive")
    return close_values * split_values, close_values * volume_values


def run(args: argparse.Namespace) -> dict:
    baseline_path = Path(args.baseline)
    baseline = json.loads(baseline_path.read_text())
    if len(baseline.get("folds", [])) != 2:
        raise ValueError("baseline must contain the two selected daily-factor folds")
    bars_path = Path(args.bars)
    bars_sha256 = hashlib.sha256(bars_path.read_bytes()).hexdigest()
    if bars_sha256 != baseline.get("data_manifest", {}).get("sha256"):
        raise ValueError("baseline data hash does not match the supplied daily bars")
    roster_path = Path(args.symbols_file)
    roster = {
        line.strip().upper().replace(".", "-")
        for line in roster_path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    benchmark = args.benchmark.upper()
    wanted = roster | {benchmark}
    frame = pd.read_csv(
        bars_path,
        usecols=["timestamp", "symbol", "open", "high", "low", "close", "volume"],
        dtype={"symbol": "string", "open": "float64", "high": "float64", "low": "float64",
               "close": "float64", "volume": "float64"},
        parse_dates=["timestamp"],
    )
    frame["symbol"] = frame.symbol.str.upper().str.replace(".", "-", regex=False)
    frame = frame.loc[frame.symbol.isin(wanted)].copy()
    if frame.duplicated(["timestamp", "symbol"]).any():
        raise ValueError("daily bar file contains duplicate timestamp/symbol rows")
    frame = frame.loc[valid_ohlcv_mask(frame)].copy()
    symbols = sorted(set(frame.symbol) - {benchmark})
    if not symbols:
        raise ValueError("no roster symbols were found in the bar file")
    index = pd.DatetimeIndex(sorted(frame.timestamp.unique()))
    opens = frame.pivot(index="timestamp", columns="symbol", values="open").reindex(
        index=index, columns=symbols).to_numpy(dtype=np.float64)
    closes = frame.pivot(index="timestamp", columns="symbol", values="close").reindex(
        index=index, columns=symbols).to_numpy(dtype=np.float64)
    highs = frame.pivot(index="timestamp", columns="symbol", values="high").reindex(
        index=index, columns=symbols).to_numpy(dtype=np.float64)
    lows = frame.pivot(index="timestamp", columns="symbol", values="low").reindex(
        index=index, columns=symbols).to_numpy(dtype=np.float64)
    volumes = frame.pivot(index="timestamp", columns="symbol", values="volume").reindex(
        index=index, columns=symbols).to_numpy(dtype=np.float64)
    spy_close = frame.loc[frame.symbol == benchmark].set_index("timestamp").close.reindex(index).to_numpy()
    actions_path = Path(args.reverse_split_actions) if args.reverse_split_actions else None
    split_factors = np.ones_like(closes)
    if actions_path is not None:
        actions = pd.read_csv(actions_path, dtype={"symbol": "string"})
        split_factors = _future_split_factors(index, symbols, actions)
    eligibility_close, dollar_volume = _split_aware_eligibility_inputs(
        closes, volumes, split_factors,
    )
    max_eligible_price = _maximum_eligible_price(baseline["liquidity"])
    adv = pd.DataFrame(dollar_volume, index=index).rolling(
        int(baseline["liquidity"]["adv_sessions"]),
        min_periods=int(baseline["liquidity"]["adv_sessions"]),
    ).mean().to_numpy()
    liquidity = (
        np.isfinite(eligibility_close)
        & (eligibility_close >= float(baseline["liquidity"]["min_price"]))
        & (eligibility_close <= max_eligible_price)
        & np.isfinite(adv)
        & (adv >= float(baseline["liquidity"]["min_dollar_adv"]))
    )
    open_frame = pd.DataFrame(opens, index=index, columns=symbols)
    close_frame = pd.DataFrame(closes, index=index, columns=symbols)
    high_frame = pd.DataFrame(highs, index=index, columns=symbols)
    low_frame = pd.DataFrame(lows, index=index, columns=symbols)
    previous_close = close_frame.shift(1)
    overnight_gap = open_frame / previous_close - 1.0
    intraday_return = close_frame / open_frame - 1.0
    close_return = close_frame / previous_close - 1.0
    range_pct = (high_frame - low_frame) / close_frame
    dollar_volume_frame = pd.DataFrame(dollar_volume, index=index, columns=symbols)
    adv_frame = dollar_volume_frame.rolling(20, min_periods=20).mean()
    signals = {
        "overnight_gap_1": overnight_gap,
        "intraday_return_1": intraday_return,
        "close_return_1": close_return,
        "overnight_gap_mean_5": overnight_gap.rolling(5, min_periods=5).mean(),
        "intraday_return_mean_5": intraday_return.rolling(5, min_periods=5).mean(),
        "close_momentum_5": close_frame / close_frame.shift(5) - 1.0,
        "close_momentum_20": close_frame / close_frame.shift(20) - 1.0,
        "close_momentum_60": close_frame / close_frame.shift(60) - 1.0,
        "range_mean_20": range_pct.rolling(20, min_periods=20).mean(),
        "volume_surge_20": np.log1p(dollar_volume_frame.clip(lower=0))
        - np.log1p(adv_frame.clip(lower=0)),
    }

    def ranked_for(factor_name: str, direction: str) -> list[np.ndarray]:
        factor = signals[factor_name].to_numpy(dtype=np.float64)
        if direction not in {"reversal", "momentum"}:
            raise ValueError(f"unsupported selected direction: {direction}")
        score = factor * (-1.0 if direction == "reversal" else 1.0)
        ranked = []
        for day in range(len(index)):
            candidates = np.flatnonzero(liquidity[day] & np.isfinite(score[day]))
            ranked.append(candidates[np.argsort(score[day, candidates], kind="mergesort")])
        return ranked

    test_masks = []
    for fold_id, fold in enumerate(baseline["folds"]):
        start = pd.Timestamp(fold["test_start"])
        if fold_id + 1 < len(baseline["folds"]):
            stop = pd.Timestamp(baseline["folds"][fold_id + 1]["test_start"])
            mask = (index >= start) & (index < stop)
        else:
            mask = (index >= start) & (index <= pd.Timestamp(fold["test_end"]))
        fills = np.flatnonzero(mask)
        if not len(fills):
            raise ValueError(f"no fill dates found for fold {fold_id + 1}")
        test_masks.append(fills)

    selected_rules = [dict(fold["selected_validation_rule"]) for fold in baseline["folds"]]
    baseline_side = str(baseline.get("portfolio_side", "long_short"))
    if baseline_side not in {"long_short", "long_only", "short_only"}:
        raise ValueError(f"unsupported baseline portfolio side: {baseline_side}")
    validation_grid = []
    selection_cost = float(baseline["fee_bps_per_side"])
    if args.reselect_validation:
        selection_cost = (
            float(args.selection_cost_bps)
            if args.selection_cost_bps is not None
            else float(baseline["fee_bps_per_side"])
        )
        selection_borrow = float(baseline["borrow_apr"])
        gross_exposure = float(baseline["gross_exposure"])
        selected_rules = []
        for fold_id, fold in enumerate(baseline["folds"]):
            validation_start = pd.Timestamp(fold["validation_start"])
            validation_stop = pd.Timestamp(fold["test_start"])
            validation_fills = np.flatnonzero((index >= validation_start) & (index < validation_stop))
            best_rule = None
            for factor_name in signals:
                for direction in ("momentum", "reversal"):
                    ranked = ranked_for(factor_name, direction)
                    for top_k in (4, 8, 16, 32):
                        for gate in (0, 50, 100):
                            validation_returns = _returns_for_fills(
                                fill_indices=validation_fills, ranked_candidates=ranked,
                                opens=opens, closes=closes, spy_close=spy_close,
                                gate_window=gate, top_k=top_k,
                                gross_exposure=gross_exposure,
                                fee_bps_per_side=selection_cost,
                                borrow_apr=selection_borrow, lag_sessions=0,
                                portfolio_side=baseline_side,
                            )
                            validation_metrics = _metrics(validation_returns)
                            row = {
                                "fold": fold_id + 1,
                                "factor": factor_name,
                                "portfolio_side": baseline_side,
                                "direction": direction,
                                "top_k_each_side": top_k,
                                "spy_sma_sessions": gate,
                                "gross_exposure": gross_exposure,
                                "selection_fee_bps_per_side": selection_cost,
                                "selection_borrow_apr": selection_borrow,
                                "validation_sharpe": validation_metrics["sharpe"],
                                "validation_total_return_pct": validation_metrics["total_return_pct"],
                                "validation_max_drawdown_pct": validation_metrics["max_drawdown_pct"],
                            }
                            validation_grid.append(row)
                            if best_rule is None or row["validation_sharpe"] > best_rule["validation_sharpe"]:
                                best_rule = {
                                    "fold": fold_id + 1,
                                    "factor": factor_name,
                                    "portfolio_side": baseline_side,
                                    "direction": direction,
                                    "top_k_each_side": top_k,
                                    "spy_sma_sessions": gate,
                                    "gross_exposure": gross_exposure,
                                    "fee_bps_per_side": selection_cost,
                                    "borrow_apr": selection_borrow,
                                    "validation_sharpe": validation_metrics["sharpe"],
                                    "validation_return_pct": validation_metrics["total_return_pct"],
                                    "validation_max_drawdown_pct": validation_metrics["max_drawdown_pct"],
                                }
            selected_rules.append(best_rule)

    replay_folds = []
    ranked_by_fold = []
    for fold, rule in zip(baseline["folds"], selected_rules):
        replay_fold = dict(fold)
        replay_fold["selected_validation_rule"] = rule
        replay_folds.append(replay_fold)
        ranked_by_fold.append(ranked_for(str(rule["factor"]), str(rule["direction"])))

    scenarios = []
    for lag in args.latency_sessions:
        for fee in args.fee_bps_per_side:
            for borrow in args.borrow_apr:
                fold_returns = []
                fold_details = []
                for fold, fills, ranked_candidates in zip(replay_folds, test_masks, ranked_by_fold):
                    rule = fold["selected_validation_rule"]
                    returns = _returns_for_fills(
                        fill_indices=fills, ranked_candidates=ranked_candidates,
                        opens=opens, closes=closes, spy_close=spy_close,
                        gate_window=int(rule["spy_sma_sessions"]),
                        top_k=int(rule["top_k_each_side"]),
                        gross_exposure=float(rule["gross_exposure"]),
                        fee_bps_per_side=fee, borrow_apr=borrow,
                        lag_sessions=lag,
                        portfolio_side=str(rule.get("portfolio_side", baseline_side)),
                    )
                    fold_returns.append(returns)
                    fold_details.append({
                        "test_start": str(index[fills[0]].date()),
                        "test_end": str(index[fills[-1]].date()),
                        "selected_factor": str(rule["factor"]),
                        "selected_portfolio_side": str(rule.get("portfolio_side", baseline_side)),
                        "selected_direction": str(rule["direction"]),
                        "selected_top_k_each_side": int(rule["top_k_each_side"]),
                        "selected_spy_sma_sessions": int(rule["spy_sma_sessions"]),
                        **_metrics(returns),
                    })
                combined = np.concatenate(fold_returns)
                participation = _participation_summary(
                    baseline_folds=replay_folds, fill_arrays=test_masks,
                    ranked_by_fold=ranked_by_fold, opens=opens, closes=closes,
                    spy_close=spy_close, adv=adv, returns_by_fold=fold_returns,
                    lag_sessions=lag,
                    portfolio_side=baseline_side,
                )
                scenarios.append({
                    "scenario": f"lag{lag}_cost{fee:g}bp_borrow{borrow:g}apr",
                    "latency_sessions_beyond_next_open": int(lag),
                    "fee_bps_per_side": float(fee),
                    "borrow_apr": float(borrow),
                    "folds": fold_details,
                    "order_notional_as_fraction_of_trailing_20session_dollar_adv": participation,
                    **_stress_metrics(combined),
                })

    result = {
        "protocol": (
            ("Replay factor/direction/top-k/SPY-gate rules reselected on each saved validation window; "
             if args.reselect_validation else
             "Replay the two factor/direction/top-k/SPY-gate rules selected by the saved 5-year baseline; ")
            + "no test re-selection. Signals use only completed daily bars, orders fill at the next available "
            "session open, positions exit at that session close, and latency uses older signal sessions."
        ),
        "data": {
            "provider": "Yahoo Finance via yfinance",
            "interval": "1d",
            "symbols": len(symbols),
            "benchmark": benchmark,
            "start": str(index[0].date()),
            "end": str(index[-1].date()),
            "bars_sha256": bars_sha256,
            "roster_sha256": hashlib.sha256(roster_path.read_bytes()).hexdigest(),
            "roster_path": str(roster_path),
            "reverse_split_actions_path": str(actions_path) if actions_path else None,
            "reverse_split_actions_sha256": (
                hashlib.sha256(actions_path.read_bytes()).hexdigest() if actions_path else None
            ),
            "reverse_split_actions_applied": int(len(actions)) if actions_path else 0,
            "dollar_adv_basis": (
                "Yahoo split-adjusted close*volume; the known split ratio is not applied again"
                if actions_path is not None else "close*volume"
            ),
            "limitations": [
                "current membership is applied historically; survivorship and delisting bias remain",
                "Yahoo adjusted daily OHLCV is not exchange-grade intraday or quote data",
                "short availability, locate failures, recalls, and name-specific borrow fees are not modeled",
                "reverse-split names drive much of the saved baseline result",
                "when supplied, the split adjustment is a partial as-traded proxy; forward splits and dividends are not included",
            ],
        },
        "portfolio": {
            "gross_exposure": float(baseline["gross_exposure"]),
            "portfolio_side": baseline_side,
            "liquidity": baseline["liquidity"],
            "participation_capital_levels_usd": [100_000.0, 1_000_000.0, 5_000_000.0],
            "participation_basis": "orders scaled on the compounded return path at the stated starting capital",
            "eligibility_price_basis": (
                "adjusted OHLC prices" if actions_path is None
                else "adjusted OHLC scaled by known future reverse-split ratios; partial as-traded proxy"
            ),
            "base_rule_source": str(baseline_path),
            "reselected_on_validation": bool(args.reselect_validation),
            "validation_selection_fee_bps_per_side": selection_cost,
            "selected_validation_rules_by_fold": selected_rules,
            "base_rule_data_sha256": baseline["data_manifest"]["sha256"],
        },
        "validation_grid": validation_grid,
        "test_scenarios": scenarios,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    daily_rows = []
    for lag in args.latency_sessions:
        for fee in args.fee_bps_per_side:
            for borrow in args.borrow_apr:
                item = next(x for x in scenarios if x["scenario"] == f"lag{lag}_cost{fee:g}bp_borrow{borrow:g}apr")
                for fold_id, (fold, fills, ranked_candidates) in enumerate(
                    zip(replay_folds, test_masks, ranked_by_fold), 1
                ):
                    rule = fold["selected_validation_rule"]
                    returns = _returns_for_fills(
                        fill_indices=fills, ranked_candidates=ranked_candidates,
                        opens=opens, closes=closes, spy_close=spy_close,
                        gate_window=int(rule["spy_sma_sessions"]),
                        top_k=int(rule["top_k_each_side"]),
                        gross_exposure=float(rule["gross_exposure"]),
                        fee_bps_per_side=fee, borrow_apr=borrow,
                        lag_sessions=lag,
                        portfolio_side=str(rule.get("portfolio_side", baseline_side)),
                    )
                    scenario_key = item["scenario"]
                    daily_rows.extend({
                        "date": str(index[fill_index].date()),
                        "fold": fold_id,
                        "daily_return": float(ret),
                        "scenario": scenario_key,
                    } for fill_index, ret in zip(fills, returns))
    pd.DataFrame(daily_rows).to_csv(output.with_name(output.stem + "_daily.csv"), index=False)
    print(json.dumps({"output": str(output), "scenarios": scenarios}, indent=2))
    return result


def _parse_list(value: str, cast):
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--symbols-file", required=True)
    parser.add_argument("--reverse-split-actions", default=None)
    parser.add_argument("--reselect-validation", action="store_true")
    parser.add_argument("--selection-cost-bps", type=float, default=None)
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--output", default="results/daily_factor_execution_stress.json")
    parser.add_argument("--latency-sessions", default="0,1,2,4")
    parser.add_argument("--fee-bps-per-side", default="5,10,25,50")
    parser.add_argument("--borrow-apr", default="0.05,5.0")
    args = parser.parse_args()
    args.latency_sessions = _parse_list(args.latency_sessions, int)
    args.fee_bps_per_side = _parse_list(args.fee_bps_per_side, float)
    args.borrow_apr = _parse_list(args.borrow_apr, float)
    if not args.latency_sessions or min(args.latency_sessions) < 0:
        parser.error("latency sessions must be non-negative")
    if not args.fee_bps_per_side or min(args.fee_bps_per_side) < 0:
        parser.error("per-side fee assumptions must be non-negative")
    if not args.borrow_apr or min(args.borrow_apr) < 0:
        parser.error("borrow APR assumptions must be non-negative")
    if args.selection_cost_bps is not None and args.selection_cost_bps < 0:
        parser.error("validation selection cost must be non-negative")
    if args.selection_cost_bps is not None and not args.reselect_validation:
        parser.error("selection-cost-bps requires --reselect-validation")
    run(args)


if __name__ == "__main__":
    main()

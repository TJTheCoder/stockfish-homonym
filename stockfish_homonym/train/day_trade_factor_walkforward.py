"""Nested walk-forward study of causal daily factors for flat-by-close trading."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars
from stockfish_homonym.train.day_trade_long_short import _daily_stats, _returns_for_rule
from stockfish_homonym.train.day_trade_factor_execution_stress import (
    _future_split_factors,
    _split_aware_eligibility_inputs,
)


def _rule201_proxy_description(*, reallocate: bool) -> str:
    handling = "reallocate to next-ranked eligible short" if reallocate else "no reallocation"
    return (
        "skip a short entry when the prior session low is at least 10% below "
        f"the close two market sessions earlier; {handling}"
    )


def _bootstrap_sharpe(daily_returns: pd.Series, *, block_days: int = 5,
                      replicates: int = 2000, seed: int = 7) -> dict[str, float]:
    values = daily_returns.to_numpy(dtype=np.float64)
    if len(values) < block_days * 4:
        return {"replicates": 0, "block_days": block_days,
                "ci_2_5": float("nan"), "ci_97_5": float("nan")}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(values) / block_days))
    starts = np.arange(max(1, len(values) - block_days + 1))
    sharpes = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        selected = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([values[i:i + block_days] for i in selected])[:len(values)]
        deviation = float(np.std(sample, ddof=1))
        sharpes[replicate] = (
            float(np.mean(sample) / deviation * np.sqrt(252.0)) if deviation > 0 else 0.0
        )
    low, high = np.quantile(sharpes, [0.025, 0.975])
    return {"replicates": replicates, "block_days": block_days,
            "ci_2_5": float(low), "ci_97_5": float(high)}


def _rolling_sharpe_summary(daily_returns: pd.Series, *, window: int = 63) -> dict[str, float]:
    values = daily_returns.astype(float).rolling(window).apply(
        lambda sample: float(np.mean(sample) / np.std(sample, ddof=1) * np.sqrt(252.0))
        if np.std(sample, ddof=1) > 0 else 0.0,
        raw=True,
    ).dropna()
    if values.empty:
        return {"window_sessions": window, "windows": 0,
                "fraction_at_or_above_target": float("nan"),
                "minimum": float("nan"), "median": float("nan")}
    return {
        "window_sessions": window,
        "windows": int(len(values)),
        "fraction_at_or_above_target": float((values >= 1.5).mean()),
        "minimum": float(values.min()),
        "median": float(values.median()),
    }


def _validation_gate_failures(
    validation_sharpe: float,
    bootstrap_ci_lower: float,
    *,
    minimum_sharpe: float | None,
    minimum_bootstrap_lower: float | None,
    selection_adjusted_p_value: float | None = None,
    maximum_selection_adjusted_p: float | None = None,
) -> list[str]:
    failures = []
    if minimum_sharpe is not None:
        if not np.isfinite(validation_sharpe):
            failures.append("validation Sharpe is non-finite")
        elif validation_sharpe < minimum_sharpe:
            failures.append(
                f"validation Sharpe {validation_sharpe:.6g} is below {minimum_sharpe:.6g}"
            )
    if minimum_bootstrap_lower is not None:
        if not np.isfinite(bootstrap_ci_lower):
            failures.append("five-session validation bootstrap lower bound is non-finite")
        elif bootstrap_ci_lower < minimum_bootstrap_lower:
            failures.append(
                "five-session validation bootstrap lower bound "
                f"{bootstrap_ci_lower:.6g} is below {minimum_bootstrap_lower:.6g}"
            )
    if maximum_selection_adjusted_p is not None:
        if selection_adjusted_p_value is None or not np.isfinite(selection_adjusted_p_value):
            failures.append("selection-adjusted validation bootstrap p-value is non-finite")
        elif selection_adjusted_p_value > maximum_selection_adjusted_p:
            failures.append(
                "selection-adjusted validation bootstrap p-value "
                f"{selection_adjusted_p_value:.6g} is above {maximum_selection_adjusted_p:.6g}"
            )
    return failures


def _selection_adjusted_bootstrap_pvalue(
    return_streams: np.ndarray,
    *,
    replicates: int = 2000,
    block_days: int = 5,
    seed: int = 7,
) -> dict[str, float | int]:
    """Block-bootstrap the maximum Sharpe across a jointly resampled rule grid.

    Each candidate stream is centered before resampling to impose a zero-mean
    null. The same date blocks are drawn for all candidates so their dependence
    is retained while the candidate search is included in the null maximum.
    """
    values = np.asarray(return_streams, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("candidate return streams must be a nonempty 2D matrix")
    if not np.isfinite(values).all():
        raise ValueError("candidate return streams must be finite")
    if replicates < 1 or block_days < 1:
        raise ValueError("bootstrap replicates and block length must be positive")
    if values.shape[1] < block_days * 4:
        return {
            "replicates": 0, "block_days": block_days,
            "candidates": int(values.shape[0]), "observed_max_sharpe": float("nan"),
            "p_value": float("nan"), "null_max_sharpe_95": float("nan"),
        }

    means = values.mean(axis=1)
    deviations = values.std(axis=1, ddof=1)
    sharpes = np.divide(
        means * np.sqrt(252.0), deviations,
        out=np.zeros_like(means), where=deviations > 0.0,
    )
    observed_max = float(np.max(sharpes))
    centered = values - means[:, None]
    rng = np.random.default_rng(seed)
    n = values.shape[1]
    block_count = int(np.ceil(n / block_days))
    starts = np.arange(n - block_days + 1)
    null_maxima = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        selected = rng.choice(starts, size=block_count, replace=True)
        indices = np.concatenate([
            np.arange(start, start + block_days) for start in selected
        ])[:n]
        sample = centered[:, indices]
        sample_mean = sample.mean(axis=1)
        sample_std = sample.std(axis=1, ddof=1)
        sample_sharpe = np.divide(
            sample_mean * np.sqrt(252.0), sample_std,
            out=np.zeros_like(sample_mean), where=sample_std > 0.0,
        )
        null_maxima[replicate] = np.max(sample_sharpe)
    p_value = (1 + int(np.count_nonzero(null_maxima >= observed_max))) / (replicates + 1)
    return {
        "replicates": int(replicates), "block_days": int(block_days),
        "candidates": int(values.shape[0]),
        "observed_max_sharpe": observed_max,
        "p_value": float(p_value),
        "null_max_sharpe_95": float(np.quantile(null_maxima, 0.95)),
    }


def _make_signals(opens: pd.DataFrame, closes: pd.DataFrame, highs: pd.DataFrame,
                  lows: pd.DataFrame, volumes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    previous_close = closes.shift(1)
    overnight_gap = opens / previous_close - 1.0
    intraday_return = closes / opens - 1.0
    close_return = closes / previous_close - 1.0
    dollar_volume = closes * volumes
    adv20 = dollar_volume.rolling(20, min_periods=20).mean()
    range_pct = (highs - lows) / closes
    return {
        "overnight_gap_1": overnight_gap,
        "intraday_return_1": intraday_return,
        "close_return_1": close_return,
        "overnight_gap_mean_5": overnight_gap.rolling(5, min_periods=5).mean(),
        "intraday_return_mean_5": intraday_return.rolling(5, min_periods=5).mean(),
        "close_momentum_5": closes / closes.shift(5) - 1.0,
        "close_momentum_20": closes / closes.shift(20) - 1.0,
        "close_momentum_60": closes / closes.shift(60) - 1.0,
        "range_mean_20": range_pct.rolling(20, min_periods=20).mean(),
        "volume_surge_20": np.log1p(dollar_volume.clip(lower=0)) - np.log1p(adv20.clip(lower=0)),
    }


def _apply_max_range_filter(eligible: pd.DataFrame, range_mean_20: pd.DataFrame,
                            maximum: float | None) -> pd.DataFrame:
    """Exclude names above a fixed trailing-range risk ceiling at signal time."""
    if eligible.shape != range_mean_20.shape or not eligible.index.equals(range_mean_20.index):
        raise ValueError("eligibility and range signals must have matching shapes and dates")
    if list(eligible.columns) != list(range_mean_20.columns):
        raise ValueError("eligibility and range signals must have matching symbols")
    if maximum is None:
        return eligible
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("maximum 20-session mean range must be finite and positive")
    return eligible & range_mean_20.notna() & range_mean_20.le(float(maximum))


def _position_audit(timestamps: pd.DatetimeIndex, symbols: list[str], opens: np.ndarray,
                    closes: np.ndarray, eligible: np.ndarray, signal: np.ndarray,
                    spy: pd.Series, *, first_fill: int, stop_fill: int, top_k: int,
                    gate_window: int, gross_exposure: float, fee_bps: float,
                    borrow_apr: float, factor: str,
                    side: str = "long_short",
                    latency_sessions: int = 0,
                    position_weights: np.ndarray | None = None,
                    short_entry_excluded: np.ndarray | None = None,
                    reallocate_rule201_blocked_shorts: bool = False) -> pd.DataFrame:
    """Return position-level PnL and cost rows that reconcile to portfolio returns."""
    if short_entry_excluded is not None:
        short_entry_excluded = np.asarray(short_entry_excluded, dtype=bool)
        if short_entry_excluded.shape != opens.shape:
            raise ValueError("short entry exclusion mask must match the price panels")
    if reallocate_rule201_blocked_shorts:
        if side != "short_only":
            raise ValueError("Rule 201 reallocation is supported only for short-only portfolios")
        if short_entry_excluded is None:
            raise ValueError("Rule 201 reallocation requires the short-entry exclusion mask")
    gate_mean = (spy.rolling(gate_window, min_periods=gate_window).mean().to_numpy()
                 if gate_window else None)
    fee_rate = float(fee_bps) / 10_000.0
    daily_borrow = float(borrow_apr) / 252.0
    rows = []
    for fill_index in range(first_fill, stop_fill):
        decision = fill_index - 1 - int(latency_sessions)
        if decision < 0:
            continue
        if gate_window and not (
            np.isfinite(gate_mean[decision]) and spy.iloc[decision] > gate_mean[decision]
        ):
            continue
        candidates = np.flatnonzero(eligible[decision] & np.isfinite(signal[decision]))
        if reallocate_rule201_blocked_shorts:
            candidates = candidates[~short_entry_excluded[fill_index, candidates]]
        max_count = len(candidates) // 2 if side == "long_short" else len(candidates)
        count = min(int(top_k), max_count)
        if count < 1:
            continue
        gross_each_side = float(gross_exposure) / (2.0 if side == "long_short" else 1.0)
        order = np.argsort(signal[decision, candidates], kind="mergesort")
        low_indices = candidates[order[:count]]
        high_indices = candidates[order[-count:]]
        short_indices = (
            low_indices if side in {"long_short", "short_only"}
            else np.empty(0, dtype=np.int64)
        )
        long_indices = (
            high_indices if side in {"long_short", "long_only"}
            else np.empty(0, dtype=np.int64)
        )

        def allocate(indices: np.ndarray) -> np.ndarray:
            if not len(indices):
                return np.empty(0, dtype=np.float64)
            if position_weights is None:
                return np.full(len(indices), gross_each_side / len(indices), dtype=np.float64)
            values = np.asarray(position_weights[decision, indices], dtype=np.float64)
            values = np.where(np.isfinite(values) & (values > 0.0), values, 0.0)
            if float(values.sum()) <= 0.0:
                values = np.ones(len(indices), dtype=np.float64)
            return values / values.sum() * gross_each_side

        long_weights = allocate(long_indices)
        short_weights = allocate(short_indices)
        for position_side, indices, weights in (
            ("long", long_indices, long_weights),
            ("short", short_indices, short_weights),
        ):
            for index, position_weight in zip(indices, weights):
                if (position_side == "short" and short_entry_excluded is not None
                        and not reallocate_rule201_blocked_shorts
                        and short_entry_excluded[fill_index, index]):
                    continue
                open_price = float(opens[fill_index, index])
                close_price = float(closes[fill_index, index])
                if not (np.isfinite(open_price) and open_price > 0
                        and np.isfinite(close_price) and close_price > 0):
                    continue
                ratio = close_price / open_price
                gross_pnl = position_weight * (ratio - 1.0) * (
                    1.0 if position_side == "long" else -1.0
                )
                entry_cost = fee_rate * position_weight
                exit_cost = fee_rate * position_weight * ratio
                borrow_cost = daily_borrow * position_weight if position_side == "short" else 0.0
                rows.append({
                    "fill_timestamp": timestamps[fill_index],
                    "symbol": symbols[index], "side": position_side, "factor": factor,
                    "signal": float(signal[decision, index]),
                    "open": open_price, "close": close_price,
                    "open_to_close_return": ratio - 1.0,
                    "weight": float(position_weight),
                    "gross_pnl_contribution": gross_pnl,
                    "entry_cost": entry_cost, "exit_cost": exit_cost,
                    "borrow_cost": borrow_cost,
                    "net_return_contribution": gross_pnl - entry_cost - exit_cost - borrow_cost,
                })
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> dict:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Daily factor walk-forward requires daily OHLCV bars")
    if args.symbols_file:
        roster_path = Path(args.symbols_file)
        roster = {
            line.strip().upper().replace(".", "-")
            for line in roster_path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        if not roster:
            raise ValueError("The symbol roster file is empty")
        wanted = roster | {args.benchmark.upper()}
        frame = frame.loc[frame.symbol.astype(str).str.upper().isin(wanted)].copy()
        present = set(frame.symbol.astype(str).str.upper())
        missing = sorted(wanted - present)
        if args.benchmark.upper() not in present:
            raise ValueError(f"Benchmark {args.benchmark.upper()} is absent after roster filtering")
        manifest = dict(manifest)
        manifest["backtest_roster_filter"] = {
            "path": str(roster_path.resolve()),
            "sha256": hashlib.sha256(roster_path.read_bytes()).hexdigest(),
            "requested_symbols": len(roster),
            "symbols_with_bars": len(present - {args.benchmark.upper()}),
            "missing_symbols": missing,
        }
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    folds = ((0.40, 0.60, 0.80), (0.60, 0.80, 1.00))
    opens = panels["open"].reindex(columns=symbols).astype(float)
    closes = panels["close"].reindex(columns=symbols).astype(float)
    highs = panels["high"].reindex(columns=symbols).astype(float)
    lows = panels["low"].reindex(columns=symbols).astype(float)
    short_entry_excluded = np.zeros(lows.shape, dtype=bool)
    low_values = lows.to_numpy(dtype=np.float64)
    close_values = closes.to_numpy(dtype=np.float64)
    if not args.disable_rule201_proxy and len(timestamps) >= 3:
        prior_low = low_values[1:-1]
        prior_close = close_values[:-2]
        short_entry_excluded[2:] = (
            np.isfinite(prior_low) & np.isfinite(prior_close)
            & (prior_close > 0.0) & (prior_low <= prior_close * 0.90)
        )
    volumes = panels["volume"].reindex(columns=symbols).astype(float)
    split_actions_path = Path(args.reverse_split_actions) if args.reverse_split_actions else None
    split_factors = pd.DataFrame(1.0, index=closes.index, columns=symbols)
    action_count = 0
    if split_actions_path is not None:
        actions = pd.read_csv(split_actions_path, dtype={"symbol": "string"})
        action_count = len(actions)
        split_factors = pd.DataFrame(
            _future_split_factors(timestamps, symbols, actions),
            index=closes.index, columns=symbols,
        )
    eligibility_values, dollar_volume_values = _split_aware_eligibility_inputs(
        closes.to_numpy(dtype=np.float64), volumes.to_numpy(dtype=np.float64),
        split_factors.to_numpy(dtype=np.float64),
    )
    eligibility_closes = pd.DataFrame(
        eligibility_values, index=closes.index, columns=closes.columns,
    )
    dollar_volume = pd.DataFrame(
        dollar_volume_values, index=closes.index, columns=closes.columns,
    )
    adv = dollar_volume.rolling(args.adv_sessions, min_periods=args.adv_sessions).mean()
    eligible = (eligibility_closes.ge(args.min_price) & eligibility_closes.le(args.max_price)
                & adv.ge(args.min_dollar_adv))
    signals = _make_signals(opens, closes, highs, lows, volumes)
    eligible = _apply_max_range_filter(
        eligible, signals["range_mean_20"], args.max_range_mean20,
    )
    position_weights = None
    if args.weighting == "inverse_vol20":
        intraday_returns = closes / opens - 1.0
        volatility = intraday_returns.rolling(20, min_periods=20).std()
        cross_sectional_median = volatility.where(eligible).median(axis=1)
        median_values = cross_sectional_median.to_numpy(dtype=np.float64)[:, None]
        volatility_values = volatility.to_numpy(dtype=np.float64)
        valid_volatility = (
            np.isfinite(volatility_values) & (volatility_values > 0.0)
            & np.isfinite(median_values) & (median_values > 0.0)
        )
        position_weights = np.zeros_like(volatility_values, dtype=np.float64)
        np.divide(median_values, volatility_values, out=position_weights,
                  where=valid_volatility)
        position_weights = np.clip(position_weights, 0.25, 4.0)
        position_weights[~np.isfinite(position_weights)] = 0.0
    spy = panels["close"][args.benchmark.upper()]
    fold_results, daily_parts, position_parts = [], [], []
    validation_warmup_path = None
    grid_signals = tuple(signals)
    grid_directions = (1, -1)
    first_fold_rule = None
    first_fold_validation_returns = None
    first_fold_selection_adjusted = None

    for fold_id, (_, validation_fraction, test_fraction) in enumerate(folds, 1):
        train_day = int(len(sessions) * (0.40 if fold_id == 1 else 0.60))
        validation_day = int(len(sessions) * validation_fraction)
        test_day = min(len(sessions) - 1, int(len(sessions) * test_fraction))
        validation_start = int(timestamps.searchsorted(sessions[train_day]))
        validation_stop = int(timestamps.searchsorted(sessions[validation_day]))
        best, best_validation_returns, grid_rows = None, None, []
        validation_return_streams = []
        use_frozen_rule = args.freeze_first_fold_rule and fold_id > 1
        if use_frozen_rule:
            if first_fold_rule is None:
                raise RuntimeError("fold-one validation rule was not selected")
            best = dict(first_fold_rule)
            best_validation_returns = first_fold_validation_returns
            selection_adjusted = first_fold_selection_adjusted
            best["fold"] = fold_id
            best["rule_source"] = "frozen_from_fold_one_validation"
        else:
            for name in grid_signals:
                base_signal = signals[name].to_numpy(dtype=np.float64)
                finite = np.isfinite(base_signal)
                for direction in grid_directions:
                    score = np.where(finite, base_signal * direction, np.nan)
                    signal_liquidity = eligible.to_numpy(dtype=bool) & finite
                    ranked_candidates = []
                    for day in range(len(timestamps)):
                        day_candidates = np.flatnonzero(signal_liquidity[day])
                        ranked_candidates.append(
                            day_candidates[
                                np.argsort(score[day, day_candidates], kind="mergesort")
                            ]
                        )
                    for top_k in (4, 8, 16, 32):
                        for gate in (0, 50, 100):
                            returns, turnover = _returns_for_rule(
                                score, opens.to_numpy(), closes.to_numpy(),
                                signal_liquidity, spy,
                                start=max(0, validation_start - 1), stop=validation_stop - 1,
                                top_k=top_k, gate_window=gate,
                                gross_exposure=args.gross_exposure,
                                fee_bps=args.fee_bps, borrow_apr=args.borrow_apr,
                                side=args.side,
                                latency_sessions=args.latency_sessions,
                                position_weights=position_weights,
                                ranked_candidates=ranked_candidates,
                                short_entry_excluded=short_entry_excluded,
                                reallocate_rule201_blocked_shorts=(
                                    args.reallocate_rule201_blocked_shorts
                                ),
                            )
                            metrics, _ = _daily_stats(returns, turnover)
                            row = {
                                "fold": fold_id, "factor": name,
                                "portfolio_side": args.side,
                                "latency_sessions": args.latency_sessions,
                                "weighting": args.weighting,
                                "direction": "momentum" if direction > 0 else "reversal",
                                "top_k_each_side": top_k, "spy_sma_sessions": gate,
                                "gross_exposure": args.gross_exposure,
                                "fee_bps_per_side": args.fee_bps,
                                "borrow_apr": args.borrow_apr,
                                "validation_sharpe": metrics["sharpe"],
                                "validation_return_pct": metrics["total_return_pct"],
                                "validation_max_drawdown_pct": metrics["max_drawdown_pct"],
                            }
                            grid_rows.append(row)
                            validation_return_streams.append(
                                np.asarray(returns, dtype=np.float64)
                            )
                            if best is None or row["validation_sharpe"] > best["validation_sharpe"]:
                                best = row
                                best_validation_returns = np.asarray(returns, dtype=np.float64)
            best["rule_source"] = "current_fold_validation"
            selection_adjusted = (
                _selection_adjusted_bootstrap_pvalue(
                    np.stack(validation_return_streams),
                    replicates=args.validation_bootstrap_replicates,
                    seed=2701 + fold_id,
                )
                if args.max_validation_adjusted_p is not None else None
            )

        if best_validation_returns is None:
            raise RuntimeError("selected validation rule has no matching return stream")
        validation_bootstrap = _bootstrap_sharpe(
            pd.Series(best_validation_returns), seed=1701 + fold_id,
        )
        best["validation_sharpe_bootstrap_5session"] = validation_bootstrap
        best["validation_selection_adjusted_bootstrap"] = selection_adjusted
        gate_failures = _validation_gate_failures(
            float(best["validation_sharpe"]), float(validation_bootstrap["ci_2_5"]),
            minimum_sharpe=args.min_validation_sharpe,
            minimum_bootstrap_lower=args.min_validation_bootstrap_lower,
            selection_adjusted_p_value=(
                None if selection_adjusted is None else selection_adjusted["p_value"]
            ),
            maximum_selection_adjusted_p=args.max_validation_adjusted_p,
        )
        if fold_id == 1 and not use_frozen_rule:
            first_fold_rule = dict(best)
            first_fold_validation_returns = best_validation_returns
            first_fold_selection_adjusted = selection_adjusted
        if gate_failures:
            if grid_rows:
                pd.DataFrame(grid_rows).sort_values(
                    "validation_sharpe", ascending=False,
                ).to_csv(
                    output_path.with_name(output_path.stem + f"_fold{fold_id}_grid.csv"),
                    index=False,
                )
            fold_results.append({
                "training_end": str(sessions[train_day - 1]),
                "validation_start": str(sessions[train_day]),
                "validation_end": str(sessions[validation_day - 1]),
                "test_start": str(sessions[validation_day]),
                "test_end": None,
                "selected_validation_rule": best,
                "rule_source": best["rule_source"],
                "validation_gate": {"passed": False, "failures": gate_failures},
                "validation_selection_adjusted_bootstrap": selection_adjusted,
                "test": None,
                "test_not_run": "selected rule did not pass the predeclared validation gate",
            })
            if args.freeze_first_fold_rule:
                break
            continue

        test_start = validation_stop
        test_stop = int(timestamps.searchsorted(sessions[test_day])) if test_day < len(sessions) - 1 else len(timestamps)
        factor = signals[str(best["factor"])].to_numpy(dtype=np.float64)
        sign = 1.0 if best["direction"] == "momentum" else -1.0
        test_scores = factor * sign
        test_liquid = eligible.to_numpy(dtype=bool) & np.isfinite(factor)
        test_ranked = []
        for day in range(len(timestamps)):
            day_candidates = np.flatnonzero(test_liquid[day])
            test_ranked.append(
                day_candidates[np.argsort(test_scores[day, day_candidates], kind="mergesort")]
            )
        if fold_id == 1 and args.validation_warmup_output:
            warmup_start = max(0, validation_start - 1)
            warmup_returns, _ = _returns_for_rule(
                test_scores, opens.to_numpy(), closes.to_numpy(), test_liquid, spy,
                start=warmup_start, stop=validation_stop - 1,
                top_k=int(best["top_k_each_side"]),
                gate_window=int(best["spy_sma_sessions"]),
                gross_exposure=args.gross_exposure,
                fee_bps=(args.fee_bps if args.validation_warmup_fee_bps is None
                         else args.validation_warmup_fee_bps),
                borrow_apr=(args.borrow_apr if args.validation_warmup_borrow_apr is None
                            else args.validation_warmup_borrow_apr),
                side=args.side,
                latency_sessions=(args.latency_sessions
                                  if args.validation_warmup_latency_sessions is None
                                  else args.validation_warmup_latency_sessions),
                position_weights=position_weights,
                ranked_candidates=test_ranked,
                short_entry_excluded=short_entry_excluded,
                reallocate_rule201_blocked_shorts=args.reallocate_rule201_blocked_shorts,
            )
            warmup_dates = timestamps[validation_start:validation_stop]
            if len(warmup_returns) != len(warmup_dates):
                raise RuntimeError("fold-one validation warm-up dates do not align with returns")
            validation_warmup_path = Path(args.validation_warmup_output)
            validation_warmup_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "timestamp": warmup_dates,
                "daily_return": warmup_returns,
                "fold": np.ones(len(warmup_returns), dtype=np.int64),
            }).to_csv(validation_warmup_path, index=False)
        returns, turnover = _returns_for_rule(
            test_scores, opens.to_numpy(), closes.to_numpy(), test_liquid, spy,
            start=max(0, test_start - 1), stop=test_stop - 1,
            top_k=int(best["top_k_each_side"]), gate_window=int(best["spy_sma_sessions"]),
            gross_exposure=args.gross_exposure, fee_bps=args.fee_bps,
            borrow_apr=args.borrow_apr,
            side=args.side,
            latency_sessions=args.latency_sessions,
            position_weights=position_weights,
            ranked_candidates=test_ranked,
            short_entry_excluded=short_entry_excluded,
            reallocate_rule201_blocked_shorts=args.reallocate_rule201_blocked_shorts,
        )
        metrics, daily = _daily_stats(returns, turnover)
        daily.index = timestamps[test_start:test_stop]
        test_end_session = pd.Timestamp(timestamps[test_stop - 1]).normalize()
        position_frame = _position_audit(
            timestamps, symbols, opens.to_numpy(), closes.to_numpy(), test_liquid,
            test_scores, spy, first_fill=test_start, stop_fill=test_stop,
            top_k=int(best["top_k_each_side"]), gate_window=int(best["spy_sma_sessions"]),
            gross_exposure=args.gross_exposure, fee_bps=args.fee_bps,
            borrow_apr=args.borrow_apr, factor=str(best["factor"]), side=args.side,
            latency_sessions=args.latency_sessions,
            position_weights=position_weights,
            short_entry_excluded=short_entry_excluded,
            reallocate_rule201_blocked_shorts=args.reallocate_rule201_blocked_shorts,
        )
        if not position_frame.empty:
            position_frame["fold"] = fold_id
            position_parts.append(position_frame)
        audit_daily = (position_frame.groupby("fill_timestamp").net_return_contribution.sum()
                       if not position_frame.empty else pd.Series(dtype=float))
        reconciled = audit_daily.reindex(daily.index, fill_value=0.0).to_numpy()
        expected = daily.daily_return.to_numpy()
        mismatch = np.abs(reconciled - expected)
        if not np.allclose(reconciled, expected, rtol=0.0, atol=1e-10):
            first = int(np.argmax(mismatch))
            date_positions = position_frame.loc[
                position_frame.fill_timestamp == daily.index[first],
                ["symbol", "side", "weight", "net_return_contribution"],
            ] if not position_frame.empty else pd.DataFrame()
            raise RuntimeError(
                f"Fold {fold_id} position-level PnL mismatch on {daily.index[first]}: "
                f"max_abs_diff={mismatch[first]:.12g}, "
                f"audit={reconciled[first]:.12g}, daily={expected[first]:.12g}, "
                f"positions={date_positions.to_dict(orient='records')}"
            )
        daily_parts.append(daily)
        fold_results.append({
            "training_end": str(sessions[train_day - 1]),
            "validation_start": str(sessions[train_day]),
            "validation_end": str(sessions[validation_day - 1]),
            "test_start": str(sessions[validation_day]),
            "test_end": str(test_end_session),
            "selected_validation_rule": best,
            "rule_source": best["rule_source"],
            "validation_gate": {"passed": True, "failures": []},
            "validation_selection_adjusted_bootstrap": selection_adjusted,
            "test": metrics,
            "test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(daily.daily_return),
            "test_63session_rolling_sharpe": _rolling_sharpe_summary(daily.daily_return),
        })
        if grid_rows:
            pd.DataFrame(grid_rows).sort_values("validation_sharpe", ascending=False).to_csv(
                output_path.with_name(output_path.stem + f"_fold{fold_id}_grid.csv"), index=False,
            )

    if not daily_parts:
        result = {
            "protocol": (
                "test evaluation is skipped when the selected validation rule fails "
                "the configured validation Sharpe or five-session bootstrap gate"
            ),
            "validation_gate": {
                "minimum_validation_sharpe": args.min_validation_sharpe,
                "minimum_five_session_bootstrap_lower": args.min_validation_bootstrap_lower,
                "maximum_selection_adjusted_p": args.max_validation_adjusted_p,
                "status": "rejected_before_test",
            },
            "portfolio_side": args.side,
            "gross_exposure": args.gross_exposure,
            "fee_bps_per_side": args.fee_bps,
            "folds": fold_results,
            "test_daily_file": None,
            "test_positions_file": None,
            "combined_test": None,
            "data_manifest": manifest,
        }
        output_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(json.dumps(result, indent=2, default=str))
        return result

    combined = pd.concat(daily_parts).sort_index()
    combined["equity"] = (1.0 + combined.daily_return).cumprod()
    combined["drawdown"] = combined.equity / combined.equity.cummax().clip(lower=1.0) - 1.0
    combined.to_csv(output_path.with_name(output_path.stem + "_test_daily.csv"))
    positions = pd.concat(position_parts, ignore_index=True) if position_parts else pd.DataFrame()
    positions_path = output_path.with_name(output_path.stem + "_test_positions.csv")
    positions.to_csv(positions_path, index=False)
    result = {
        "protocol": f"two expanding walk-forward test folds; {'fold-one validation rule frozen for both test folds' if args.freeze_first_fold_rule else 'rule selected independently on each fold validation'}; 10 causal daily factors and both ranking directions; {args.side}; {args.weighting} sizing; {args.latency_sessions} additional stale sessions; flat by close",
        "rule_selection": ("fold_one_validation_frozen_for_both_test_folds"
                           if args.freeze_first_fold_rule else "per_fold_validation"),
        "portfolio_side": args.side,
        "latency_sessions": args.latency_sessions,
        "weighting": args.weighting,
        "candidate_count_per_fold": len(grid_signals) * len(grid_directions) * 4 * 3,
        "validation_sweeps_run": 1 if args.freeze_first_fold_rule else len(folds),
        "validation_gate": {
            "minimum_validation_sharpe": args.min_validation_sharpe,
            "minimum_five_session_bootstrap_lower": args.min_validation_bootstrap_lower,
            "maximum_selection_adjusted_p": args.max_validation_adjusted_p,
            "bootstrap_replicates": args.validation_bootstrap_replicates,
        },
        "gross_exposure": args.gross_exposure,
        "fee_bps_per_side": args.fee_bps,
        "borrow_apr": args.borrow_apr,
        "rule201_trigger_proxy": (
            "disabled; no short entries excluded by the daily-OHLC proxy"
            if args.disable_rule201_proxy else
            _rule201_proxy_description(
                reallocate=args.reallocate_rule201_blocked_shorts
            ) + "; applied in validation, test returns, saved positions, and validation warm-up"
        ),
        "liquidity": {"min_price": args.min_price, "min_dollar_adv": args.min_dollar_adv,
                      "max_price": (float(args.max_price) if np.isfinite(args.max_price) else None),
                      "adv_sessions": args.adv_sessions,
                      "max_range_mean_20": args.max_range_mean20},
        "reverse_split_proxy": {
            "actions_path": str(split_actions_path.resolve()) if split_actions_path else None,
            "actions_sha256": hashlib.sha256(split_actions_path.read_bytes()).hexdigest()
            if split_actions_path else None,
            "known_actions_applied": int(action_count),
            "used_for": (
                "historical price eligibility only; dollar ADV and volume-surge "
                "signal use close multiplied by Yahoo split-adjusted share volume"
            ),
        },
        "folds": fold_results,
        "test_positions_file": str(positions_path),
        "fold1_validation_warmup_file": (
            str(validation_warmup_path) if validation_warmup_path is not None else None
        ),
        "fold1_validation_warmup_fee_bps_per_side": (
            float(args.fee_bps if args.validation_warmup_fee_bps is None
                  else args.validation_warmup_fee_bps)
            if validation_warmup_path is not None else None
        ),
        "fold1_validation_warmup_borrow_apr": (
            float(args.borrow_apr if args.validation_warmup_borrow_apr is None
                  else args.validation_warmup_borrow_apr)
            if validation_warmup_path is not None else None
        ),
        "fold1_validation_warmup_latency_sessions": (
            int(args.latency_sessions if args.validation_warmup_latency_sessions is None
                else args.validation_warmup_latency_sessions)
            if validation_warmup_path is not None else None
        ),
        "fold1_validation_warmup_rule201_proxy": (
            _rule201_proxy_description(
                reallocate=args.reallocate_rule201_blocked_shorts
            )
            if validation_warmup_path is not None else None
        ),
        "fold1_validation_warmup_rule_selection_note": (
            "selected using the fold-one validation window; emitted only to initialize causal "
            "risk sizing at the start of fold-one test"
            if validation_warmup_path is not None else None
        ),
        "combined_test": performance_metrics(combined),
        "combined_test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(combined.daily_return),
        "combined_test_63session_rolling_sharpe": _rolling_sharpe_summary(combined.daily_return),
        "data_manifest": manifest,
    }
    output_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--symbols-file",
                        help="optional newline-delimited roster to filter the supplied bars to stocks")
    parser.add_argument("--reverse-split-actions",
                        help="optional known reverse-split CSV for historical price/ADV proxy")
    parser.add_argument("--output", default="results/daytrade_factor_walkforward.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--max-price", type=float, default=float("inf"),
                        help="optional adjusted-price ceiling to screen split-adjustment outliers")
    parser.add_argument("--min-dollar-adv", type=float, default=10_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--max-range-mean20", type=float, default=None,
                        help="optional maximum trailing 20-session mean (high-low)/close ratio")
    parser.add_argument("--gross-exposure", type=float, default=0.75)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--borrow-apr", type=float, default=0.05)
    parser.add_argument("--side", choices=("long_short", "long_only", "short_only"),
                        default="long_short",
                        help="trade both ranked tails, only the high-score tail, or only the low-score tail")
    parser.add_argument("--latency-sessions", type=int, default=0,
                        help="additional completed sessions of signal staleness before the next-open fill")
    parser.add_argument("--weighting", choices=("equal", "inverse_vol20"), default="equal",
                        help="equal weights or inverse trailing 20-session open-to-close volatility")
    parser.add_argument("--freeze-first-fold-rule", action="store_true",
                        help="select on fold-one validation, then freeze that rule across both test folds")
    parser.add_argument("--min-validation-sharpe", type=float, default=None,
                        help="skip the test window if the selected validation Sharpe is lower")
    parser.add_argument("--min-validation-bootstrap-lower", type=float, default=None,
                        help="skip the test window if the five-session validation bootstrap CI lower bound is lower")
    parser.add_argument("--max-validation-adjusted-p", type=float, default=None,
                        help="skip the test window if the joint-block-bootstrap max-Sharpe p-value across the rule grid is higher")
    parser.add_argument("--validation-bootstrap-replicates", type=int, default=2000,
                        help="replicates for selection-adjusted validation gate (at least 100)")
    parser.add_argument("--disable-rule201-proxy", action="store_true",
                        help="disable the conservative daily-OHLC short-entry proxy for sensitivity analysis")
    parser.add_argument(
        "--reallocate-rule201-blocked-shorts", action="store_true",
        help="for short-only rules, replace blocked short selections with the next unblocked ranked stock",
    )
    parser.add_argument("--validation-warmup-output", default=None,
                        help="optional CSV path for fold-one validation returns under the selected rule and Rule 201 OHLC proxy")
    parser.add_argument("--validation-warmup-fee-bps", type=float, default=None,
                        help="optional per-side fee for warm-up returns; does not change rule selection")
    parser.add_argument("--validation-warmup-borrow-apr", type=float, default=None,
                        help="optional annual borrow rate for warm-up returns; does not change rule selection")
    parser.add_argument("--validation-warmup-latency-sessions", type=int, default=None,
                        help="optional stale-signal delay for warm-up returns; does not change rule selection")
    args = parser.parse_args()
    if args.validation_warmup_fee_bps is not None and args.validation_warmup_fee_bps < 0:
        parser.error("validation warm-up fee must be non-negative")
    if args.validation_warmup_borrow_apr is not None and args.validation_warmup_borrow_apr < 0:
        parser.error("validation warm-up borrow APR must be non-negative")
    if (args.validation_warmup_latency_sessions is not None
            and args.validation_warmup_latency_sessions < 0):
        parser.error("validation warm-up latency must be non-negative")
    if (args.min_price < 0 or args.max_price < args.min_price
            or args.min_dollar_adv < 0 or args.adv_sessions < 1
            or not 0 < args.gross_exposure <= 1 or args.fee_bps < 0 or args.borrow_apr < 0
            or args.latency_sessions < 0):
        parser.error("liquidity, exposure, cost, and borrow assumptions are invalid")
    if args.reallocate_rule201_blocked_shorts and args.side != "short_only":
        parser.error("Rule 201 reallocation is supported only for --side short_only")
    if any(value is not None and not np.isfinite(value) for value in (
        args.min_validation_sharpe, args.min_validation_bootstrap_lower,
        args.max_validation_adjusted_p,
    )):
        parser.error("validation gate thresholds must be finite")
    if (args.max_validation_adjusted_p is not None
            and not 0.0 <= args.max_validation_adjusted_p <= 1.0):
        parser.error("maximum selection-adjusted p-value must be in [0, 1]")
    if args.validation_bootstrap_replicates < 100:
        parser.error("validation bootstrap replicates must be at least 100")
    run(args)


if __name__ == "__main__":
    main()

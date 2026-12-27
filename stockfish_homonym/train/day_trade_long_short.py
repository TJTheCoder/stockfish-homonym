"""Nested walk-forward test of a market-neutral long/short day-trade scorer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars


def _daily_stats(returns: np.ndarray, turnovers: np.ndarray) -> tuple[dict, pd.DataFrame]:
    daily = pd.DataFrame({"daily_return": returns, "turnover": turnovers})
    daily["equity"] = (1.0 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
    return performance_metrics(daily), daily


def _returns_for_rule(predictions: np.ndarray, opens: np.ndarray, closes: np.ndarray,
                      liquidity: np.ndarray, spy: pd.Series, *, start: int, stop: int,
                      top_k: int, gate_window: int, gross_exposure: float,
                      fee_bps: float, borrow_apr: float,
                      min_score_spread: float = 0.0,
                      side: str = "long_short",
                      latency_sessions: int = 0,
                      position_weights: np.ndarray | None = None,
                      ranked_candidates: list[np.ndarray] | None = None,
                      short_entry_excluded: np.ndarray | None = None,
                      reallocate_rule201_blocked_shorts: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if side not in {"long_short", "long_only", "short_only"}:
        raise ValueError(f"unsupported portfolio side: {side}")
    if int(latency_sessions) < 0:
        raise ValueError("latency_sessions must be non-negative")
    decisions = np.arange(start, stop, dtype=np.int64)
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
    gross_each_side = float(gross_exposure) / (2.0 if side == "long_short" else 1.0)
    fee_rate = float(fee_bps) / 10_000.0
    borrow_per_session = float(borrow_apr) / 252.0
    returns = np.zeros(len(decisions), dtype=np.float64)
    turnover = np.zeros(len(decisions), dtype=np.float64)
    for offset, t in enumerate(decisions):
        decision = int(t) - int(latency_sessions)
        if decision < 0:
            continue
        if gate_window and not (
            np.isfinite(gate_mean[decision]) and spy.iloc[decision] > gate_mean[decision]
        ):
            continue
        if ranked_candidates is None:
            candidates = np.flatnonzero(liquidity[decision])
            candidates = candidates[
                np.argsort(predictions[decision, candidates], kind="mergesort")
            ]
        else:
            candidates = ranked_candidates[decision]
        if reallocate_rule201_blocked_shorts:
            candidates = candidates[~short_entry_excluded[t + 1, candidates]]
        max_count = len(candidates) // 2 if side == "long_short" else len(candidates)
        count = min(int(top_k), max_count)
        if count < 1:
            continue
        low_indices = candidates[:count]
        high_indices = candidates[-count:]
        score_spread = float(
            np.mean(predictions[decision, high_indices])
            - np.mean(predictions[decision, low_indices])
        )
        if score_spread < min_score_spread:
            continue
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
        fill_open = opens[t + 1]
        fill_close = closes[t + 1]
        long_ok = (np.isfinite(fill_open[long_indices]) & (fill_open[long_indices] > 0)
                   & np.isfinite(fill_close[long_indices]) & (fill_close[long_indices] > 0))
        short_ok = (np.isfinite(fill_open[short_indices]) & (fill_open[short_indices] > 0)
                    & np.isfinite(fill_close[short_indices]) & (fill_close[short_indices] > 0))
        if short_entry_excluded is not None:
            short_ok &= ~short_entry_excluded[t + 1, short_indices]
        long_ratio = fill_close[long_indices[long_ok]] / fill_open[long_indices[long_ok]]
        short_ratio = fill_close[short_indices[short_ok]] / fill_open[short_indices[short_ok]]
        long_filled_weights = long_weights[long_ok]
        short_filled_weights = short_weights[short_ok]
        long_pnl = float(np.sum(long_filled_weights * (long_ratio - 1.0)))
        short_pnl = -float(np.sum(short_filled_weights * (short_ratio - 1.0)))
        entry_turnover = float(long_filled_weights.sum() + short_filled_weights.sum())
        exit_turnover = float(
            np.sum(long_filled_weights * long_ratio)
            + np.sum(short_filled_weights * short_ratio)
        )
        borrowed_notional = float(short_filled_weights.sum())
        cost = fee_rate * (entry_turnover + exit_turnover)
        borrow_cost = borrow_per_session * borrowed_notional
        returns[offset] = long_pnl + short_pnl - cost - borrow_cost
        turnover[offset] = entry_turnover + exit_turnover
    return returns, turnover


def run(args) -> dict:
    # Keep the pure NumPy/pandas rule replay helpers importable without loading
    # the optional PyTorch training stack.
    from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
    from stockfish_homonym.env.intraday_env import make_static_membership
    from stockfish_homonym.train.day_trade_ridge import _fit_ridge
    from stockfish_homonym.train.intraday_manager import (
        _bootstrap_sharpe, _rolling_sharpe_summary,
    )

    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Long/short daily research requires daily OHLCV data")
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    folds = ((0.40, 0.60, 0.80), (0.60, 0.80, 1.00))
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    if len(symbols) > capacity:
        raise ValueError(f"Input contains {len(symbols)} stocks but capacity is {capacity}")
    membership = make_static_membership(symbols, timestamps[0])
    token_ids = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    opens = panels["open"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    closes = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    volumes = panels["volume"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    dollar_volume = closes * volumes
    adv = pd.DataFrame(dollar_volume).rolling(
        args.adv_sessions, min_periods=args.adv_sessions
    ).mean().to_numpy(dtype=np.float64)
    liquidity = (np.isfinite(closes) & (closes >= args.min_price)
                 & np.isfinite(adv) & (adv >= args.min_dollar_adv))
    labels = closes[1:] / opens[1:] - 1.0
    spy = panels["close"][args.benchmark.upper()]
    fold_rows, test_frames = [], []
    grid_modes = ("raw", "residual")
    grid_alphas = (0.1, 1.0, 10.0)
    grid_clips = (0.0, 0.01, 0.05)
    grid_k = (4, 8, 16)
    grid_gates = (0, 50, 100)
    grid_spreads = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
    grid_exposures = tuple(sorted(set((0.35, 0.50, float(args.gross_exposure)))))
    validation_payload = None
    if args.validation_results:
        validation_payload = json.loads(Path(args.validation_results).read_text())
        prior_hash = validation_payload.get("data_manifest", {}).get("sha256")
        if prior_hash != manifest.get("sha256"):
            raise ValueError("Validation result data hash does not match the supplied bars")
        if (not np.isclose(float(validation_payload["fee_bps_per_side"]), args.fee_bps)
                or not np.isclose(float(validation_payload["borrow_apr"]), args.borrow_apr)):
            raise ValueError("Validation result transaction cost assumptions do not match")
        if validation_payload.get("liquidity") != {
            "min_price": args.min_price, "min_dollar_adv": args.min_dollar_adv,
            "adv_sessions": args.adv_sessions,
        }:
            raise ValueError("Validation result liquidity assumptions do not match")

    for fold_id, (train_fraction, validation_fraction, test_fraction) in enumerate(folds, 1):
        train_days = int(len(sessions) * train_fraction)
        validation_days = int(len(sessions) * validation_fraction)
        test_days = min(len(sessions) - 1, int(len(sessions) * test_fraction))
        train_end = int(timestamps.searchsorted(sessions[train_days]))
        validation_stop = int(timestamps.searchsorted(sessions[validation_days]))
        decision_start, stop_index = max(0, train_end - 1), validation_stop - 1
        market = DayTradePortfolioEnv(
            panels["open"], panels["close"], membership, volumes=panels["volume"],
            train_end=train_end, capacity=capacity, benchmark=args.benchmark,
            start_index=0, episode_steps=len(timestamps) - 1,
            fee_bps=args.fee_bps, security_token_ids=token_ids, seed=args.seed + fold_id,
        )
        features = np.nan_to_num(
            market._stock_market_features.astype(np.float32), nan=0.0,
            posinf=0.0, neginf=0.0,
        )[:-1]
        eligible = market._eligible[:-1].astype(bool)
        count = eligible.sum(axis=1, keepdims=True)[..., None]
        values = np.where(eligible[:, :, None], features, 0.0)
        mean = values.sum(axis=1, keepdims=True) / np.maximum(count, 1)
        variance = np.where(
            eligible[:, :, None], (features - mean) ** 2, 0.0
        ).sum(axis=1, keepdims=True) / np.maximum(count, 1)
        cross = np.nan_to_num(
            (features - mean) / np.maximum(np.sqrt(variance), 1e-5),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        model_features = np.concatenate((features, cross), axis=2)
        valid = eligible & np.isfinite(labels) & np.isfinite(model_features).all(axis=2)
        train_mask = (
            (np.asarray(timestamps[1:].normalize()) < np.datetime64(sessions[train_days]))[:, None]
            & valid & liquidity[:-1]
        )
        best_rule, best_predictions, best_model = None, None, None
        if validation_payload is not None:
            best_rule = dict(validation_payload["folds"][fold_id - 1]["selected_validation_rule"])
            best_predictions, best_model = _fit_ridge(
                model_features, labels, train_mask,
                float(best_rule["ridge_alpha"]), str(best_rule["target_mode"]),
                target_clip_quantile=float(best_rule["target_clip_quantile"]),
            )
        grid_rows = []
        for target_mode in (() if validation_payload is not None else grid_modes):
            for alpha in grid_alphas:
                for clip in grid_clips:
                    predictions, fitted_model = _fit_ridge(
                        model_features, labels, train_mask, alpha, target_mode,
                        target_clip_quantile=clip,
                    )
                    for top_k in grid_k:
                        for gate in grid_gates:
                            for gross_exposure in grid_exposures:
                                for min_spread in grid_spreads:
                                    returns, turnover = _returns_for_rule(
                                        predictions, opens, closes, liquidity, spy,
                                        start=decision_start, stop=stop_index, top_k=top_k,
                                        gate_window=gate, gross_exposure=gross_exposure,
                                        fee_bps=args.fee_bps, borrow_apr=args.borrow_apr,
                                        min_score_spread=min_spread,
                                    )
                                    metrics, _ = _daily_stats(returns, turnover)
                                    row = {
                                        "fold": fold_id, "target_mode": target_mode,
                                        "ridge_alpha": alpha, "target_clip_quantile": clip,
                                        "top_k_each_side": top_k, "spy_sma_sessions": gate,
                                        "gross_exposure": gross_exposure,
                                        "min_score_spread": min_spread,
                                        "fee_bps_per_side": args.fee_bps,
                                        "borrow_apr": args.borrow_apr,
                                        "validation_sharpe": metrics["sharpe"],
                                        "validation_return_pct": metrics["total_return_pct"],
                                        "validation_max_drawdown_pct": metrics["max_drawdown_pct"],
                                    }
                                    grid_rows.append(row)
                                    if best_rule is None or row["validation_sharpe"] > best_rule["validation_sharpe"]:
                                        best_rule, best_predictions, best_model = row, predictions.copy(), fitted_model

        test_end = sessions[-1] if test_days >= len(sessions) - 1 else sessions[test_days]
        test_start_idx = int(timestamps.searchsorted(sessions[validation_days]))
        test_stop_idx = int(timestamps.searchsorted(test_end)) if test_end < sessions[-1] else len(timestamps)
        test_predictions = best_predictions
        monthly_refits = 0
        if args.monthly_refit:
            test_predictions = best_predictions.copy()
            fill_dates = pd.DatetimeIndex(timestamps[test_start_idx:test_stop_idx]).normalize()
            month_keys = fill_dates.to_period("M")
            month_starts = np.r_[0, np.flatnonzero(month_keys[1:] != month_keys[:-1]) + 1]
            month_stops = np.r_[month_starts[1:], len(fill_dates)]
            target_dates = np.asarray(timestamps[1:].normalize())
            for month_start, month_stop in zip(month_starts, month_stops):
                fill_start = test_start_idx + int(month_start)
                fill_stop = test_start_idx + int(month_stop)
                decision_start = max(0, fill_start - 1)
                decision_stop = fill_stop - 1
                cutoff = np.datetime64(timestamps[fill_start].normalize())
                update_train_mask = (
                    (target_dates < cutoff)[:, None] & valid & liquidity[:-1]
                )
                updated_predictions, _ = _fit_ridge(
                    model_features, labels, update_train_mask,
                    float(best_rule["ridge_alpha"]), str(best_rule["target_mode"]),
                    target_clip_quantile=float(best_rule["target_clip_quantile"]),
                )
                test_predictions[decision_start:decision_stop] = updated_predictions[
                    decision_start:decision_stop
                ]
                monthly_refits += 1
        test_returns, test_turnovers = _returns_for_rule(
            test_predictions, opens, closes, liquidity, spy,
            start=max(0, test_start_idx - 1), stop=test_stop_idx - 1,
            top_k=int(best_rule["top_k_each_side"]),
            gate_window=int(best_rule["spy_sma_sessions"]),
            gross_exposure=float(best_rule["gross_exposure"]), fee_bps=args.fee_bps,
            borrow_apr=args.borrow_apr,
            min_score_spread=float(best_rule["min_score_spread"]),
        )
        test_metrics, test_daily = _daily_stats(test_returns, test_turnovers)
        test_daily.index = timestamps[test_start_idx:test_stop_idx]
        test_frames.append(test_daily)
        fold_rows.append({
            "selected_validation_rule": best_rule,
            "test": test_metrics,
            "test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(test_daily.daily_return),
            "test_63session_rolling_sharpe": _rolling_sharpe_summary(test_daily.daily_return),
            "training_samples": int(best_model["training_samples"]),
            "monthly_model_refits": monthly_refits,
        })
        if validation_payload is None:
            pd.DataFrame(grid_rows).sort_values("validation_sharpe", ascending=False).to_csv(
                Path(args.output).with_name(Path(args.output).stem + f"_fold{fold_id}_grid.csv"),
                index=False,
            )
        market.close()

    combined = pd.concat(test_frames).sort_index()
    combined["equity"] = (1.0 + combined.daily_return).cumprod()
    combined["drawdown"] = combined.equity / combined.equity.cummax().clip(lower=1.0) - 1.0
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output.with_name(output.stem + "_test_daily.csv"))
    result = {
        "protocol": (
            "two nested expanding windows; ridge ranking selected on validation; "
            "equal-dollar long top-k and short bottom-k; flat by close; "
            + ("monthly causal model refits during each test period" if args.monthly_refit
               else "one frozen model per test period")
        ),
        "validation_results_reused": args.validation_results,
        "gross_exposure_grid": list(grid_exposures),
        "fee_bps_per_side": args.fee_bps,
        "borrow_apr": args.borrow_apr,
        "liquidity": {"min_price": args.min_price, "min_dollar_adv": args.min_dollar_adv,
                      "adv_sessions": args.adv_sessions},
        "folds": fold_rows,
        "combined_test": performance_metrics(combined),
        "combined_test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(combined.daily_return),
        "combined_test_63session_rolling_sharpe": _rolling_sharpe_summary(combined.daily_return),
        "data_manifest": manifest,
    }
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/daytrade_long_short.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--min-dollar-adv", type=float, default=10_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--gross-exposure", type=float, default=0.75)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--borrow-apr", type=float, default=0.05)
    parser.add_argument("--monthly-refit", action="store_true",
                        help="refit the selected ridge configuration at each test month using known labels")
    parser.add_argument("--validation-results",
                        help="reuse selected rules from a matching long/short run with the same data and costs")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if (args.capacity < 0 or args.min_price < 0 or args.min_dollar_adv < 0
            or args.adv_sessions < 1 or args.gross_exposure <= 0
            or args.fee_bps < 0 or args.borrow_apr < 0):
        parser.error("capacity, liquidity, exposure, costs, and borrow assumptions are invalid")
    run(args)


if __name__ == "__main__":
    main()

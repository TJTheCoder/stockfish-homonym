"""Nested expanding-window ridge research for daily open-to-close trading."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.intraday_env import make_static_membership
from stockfish_homonym.train.day_trade_ridge import _fit_ridge, _run_split
from stockfish_homonym.train.day_trade_ridge_sweep import (
    GATE_WINDOWS,
    TOP_K_VALUES,
    _daily_metrics,
    _liquidity_mask,
    _validation_arrays,
)
from stockfish_homonym.train.intraday_manager import _bootstrap_sharpe, _rolling_sharpe_summary


def _daily_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["session"] = pd.to_datetime(frame.fill_timestamp).dt.normalize()
    daily = frame.groupby("session", sort=True).agg(
        daily_return=("daily_return", "last"), turnover=("turnover", "sum"),
        transaction_cost=("transaction_cost", "sum"),
    )
    daily["equity"] = (1.0 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
    return daily


def run(args) -> dict:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Walk-forward research requires daily OHLCV data")
    symbols_file = getattr(args, "symbols_file", None)
    if symbols_file:
        roster_path = Path(symbols_file)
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
        if args.benchmark.upper() not in present:
            raise ValueError(f"Benchmark {args.benchmark.upper()} is absent after roster filtering")
        manifest = dict(manifest)
        manifest["backtest_roster_filter"] = {
            "path": str(roster_path.resolve()),
            "sha256": hashlib.sha256(roster_path.read_bytes()).hexdigest(),
            "requested_symbols": len(roster),
            "symbols_with_bars": len(present - {args.benchmark.upper()}),
            "missing_symbols": sorted(wanted - present),
        }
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
    lows = panels["low"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    liquidity = _liquidity_mask(
        closes, volumes, args.min_price, args.min_dollar_adv, args.adv_sessions,
    )
    labels = closes[1:] / opens[1:] - 1.0
    spy = panels["close"][args.benchmark.upper()]
    all_rows, fold_results, test_daily_frames = [], [], []

    for fold_id, (train_fraction, validation_fraction, test_fraction) in enumerate(folds, 1):
        train_days = int(len(sessions) * train_fraction)
        validation_days = int(len(sessions) * validation_fraction)
        test_days = min(len(sessions) - 1, int(len(sessions) * test_fraction))
        train_end = int(timestamps.searchsorted(sessions[train_days]))
        validation_start = train_end
        validation_stop = int(timestamps.searchsorted(sessions[validation_days]))
        decision_start = max(0, validation_start - 1)
        stop_index = validation_stop - 1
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
        cross_count = eligible.sum(axis=1, keepdims=True)[..., None]
        cross_values = np.where(eligible[:, :, None], features, 0.0)
        cross_mean = cross_values.sum(axis=1, keepdims=True) / np.maximum(cross_count, 1)
        cross_variance = np.where(
            eligible[:, :, None], (features - cross_mean) ** 2, 0.0
        ).sum(axis=1, keepdims=True) / np.maximum(cross_count, 1)
        cross = np.nan_to_num(
            (features - cross_mean) / np.maximum(np.sqrt(cross_variance), 1e-5),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        model_features = np.concatenate((features, cross), axis=2)
        valid = eligible & np.isfinite(labels) & np.isfinite(model_features).all(axis=2)
        train_mask = (
            (np.asarray(timestamps[1:].normalize()) < np.datetime64(sessions[train_days]))[:, None]
            & valid & liquidity[:-1]
        )

        best_rule, best_predictions, best_model = None, None, None
        for target_mode in args.target_modes:
            for alpha in args.alphas:
                for clip_quantile in args.clip_quantiles:
                    predictions, fitted_model = _fit_ridge(
                        model_features, labels, train_mask, alpha, target_mode,
                        target_clip_quantile=clip_quantile,
                    )
                    for side in (1, -1):
                        for top_k in args.top_k_values:
                            for gate in args.gate_windows:
                                for min_score in args.min_scores:
                                    for stop_loss in args.stop_losses:
                                        for max_spy_vol in args.max_spy_vols:
                                            returns, turnover = _validation_arrays(
                                                market, opens, closes, liquidity, predictions, spy,
                                                top_k=top_k, side=side, gate_window=gate,
                                                exposure=args.exposure, fee_bps=args.fee_bps,
                                                decision_start=decision_start, stop_index=stop_index,
                                                min_score=min_score, lows=lows,
                                                intraday_stop_loss=stop_loss,
                                                stop_slippage_bps=args.stop_slippage_bps,
                                                max_spy_vol=max_spy_vol,
                                            )
                                            metrics = _daily_metrics(returns, turnover)
                                            rule = {
                                                "fold": fold_id, "target_mode": target_mode,
                                                "ridge_alpha": alpha,
                                                "target_clip_quantile": clip_quantile,
                                                "side": "long" if side > 0 else "reverse",
                                                "top_k": top_k, "spy_sma_sessions": gate,
                                                "min_score": min_score,
                                                "intraday_stop_loss": stop_loss,
                                                "stop_slippage_bps": args.stop_slippage_bps,
                                                "max_spy_vol": max_spy_vol,
                                                "validation_sharpe": metrics["sharpe"],
                                                "validation_return_pct": metrics["total_return_pct"],
                                                "validation_max_drawdown_pct": metrics["max_drawdown_pct"],
                                                "train_start": str(sessions[0].date()),
                                                "train_end_exclusive": str(sessions[train_days].date()),
                                                "validation_start": str(sessions[train_days].date()),
                                                "test_start": str(sessions[validation_days].date()),
                                                "test_end": str(sessions[test_days].date()),
                                            }
                                            all_rows.append(rule)
                                            if best_rule is None or rule["validation_sharpe"] > best_rule["validation_sharpe"]:
                                                best_rule = rule
                                                best_predictions = predictions.copy()
                                                best_model = fitted_model

        validation_raw = _run_split(
            panels["open"], panels["close"], panels["volume"], symbols,
            best_predictions, liquidity, train_end=train_end,
            first_session=sessions[train_days], last_session=sessions[validation_days],
            top_k=int(best_rule["top_k"]),
            side=(1 if best_rule["side"] == "long" else -1),
            exposure=args.exposure, spy_sma_sessions=int(best_rule["spy_sma_sessions"]),
            fee_bps=args.fee_bps, capacity=capacity, seed=args.seed + 40_000 + fold_id,
            min_score=float(best_rule["min_score"]),
            lows=panels["low"],
            intraday_stop_loss=float(best_rule["intraday_stop_loss"]),
            stop_slippage_bps=float(best_rule["stop_slippage_bps"]),
            max_spy_vol=float(best_rule["max_spy_vol"]),
        )
        validation_daily = _daily_frame(validation_raw)
        exact_validation = performance_metrics(validation_daily)
        if not np.isclose(
            exact_validation["sharpe"], best_rule["validation_sharpe"],
            rtol=0.0, atol=1e-6,
        ):
            raise RuntimeError(
                f"Fold {fold_id} validation replay disagrees with vectorized sweep: "
                f"vectorized={best_rule['validation_sharpe']}, exact={exact_validation['sharpe']}, "
                f"rule={best_rule}"
            )

        test_end_session = sessions[-1] if test_days >= len(sessions) - 1 else sessions[test_days]
        test_raw = _run_split(
            panels["open"], panels["close"], panels["volume"], symbols,
            best_predictions, liquidity, train_end=train_end,
            first_session=sessions[validation_days], last_session=test_end_session,
            top_k=int(best_rule["top_k"]),
            side=(1 if best_rule["side"] == "long" else -1),
            exposure=args.exposure, spy_sma_sessions=int(best_rule["spy_sma_sessions"]),
            fee_bps=args.fee_bps, capacity=capacity, seed=args.seed + 50_000 + fold_id,
            min_score=float(best_rule["min_score"]),
            lows=panels["low"],
            intraday_stop_loss=float(best_rule["intraday_stop_loss"]),
            stop_slippage_bps=float(best_rule["stop_slippage_bps"]),
            max_spy_vol=float(best_rule["max_spy_vol"]),
        )
        test_daily = _daily_frame(test_raw)
        test_metrics = performance_metrics(test_daily)
        test_daily_frames.append(test_daily)
        fold_results.append({
            "selected_validation_rule": best_rule,
            "validation": exact_validation,
            "test": test_metrics,
            "test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(test_daily.daily_return),
            "test_63session_rolling_sharpe": _rolling_sharpe_summary(test_daily.daily_return),
            "training_samples": int(best_model["training_samples"]),
        })
        market.close()

    combined_test = pd.concat(test_daily_frames).sort_index()
    combined_test["equity"] = (1.0 + combined_test.daily_return).cumprod()
    combined_test["drawdown"] = (
        combined_test.equity / combined_test.equity.cummax().clip(lower=1.0) - 1.0
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    grid = pd.DataFrame(all_rows).sort_values(["fold", "validation_sharpe"], ascending=[True, False])
    grid.to_csv(output.with_name(output.stem + "_grid.csv"), index=False)
    combined_test.to_csv(output.with_name(output.stem + "_test_daily.csv"))
    result = {
        "protocol": "two nested expanding windows; each fold fits on past data, selects ridge, rule, abstention, OHLC stops, and market-volatility gate on validation, and exactly replays the following test year",
        "candidate_count_per_fold": int(len(grid) // len(folds)),
        "universe": manifest.get("fetch_manifest", {}).get("universe"),
        "fee_bps_per_side": args.fee_bps,
        "liquidity": {"min_price": args.min_price, "min_dollar_adv": args.min_dollar_adv,
                      "adv_sessions": args.adv_sessions},
        "folds": fold_results,
        "combined_test": performance_metrics(combined_test),
        "combined_test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(
            combined_test.daily_return
        ),
        "combined_test_63session_rolling_sharpe": _rolling_sharpe_summary(
            combined_test.daily_return
        ),
        "data_manifest": manifest,
    }
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--symbols-file",
                        help="optional newline-delimited roster to filter bars to a stock universe")
    parser.add_argument("--output", default="results/daytrade_walkforward.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--min-dollar-adv", type=float, default=10_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--target-modes", type=lambda value: tuple(value.split(",")),
                        default=("raw", "residual"))
    parser.add_argument("--alphas", type=lambda value: tuple(float(x) for x in value.split(",")),
                        default=(0.1, 1.0, 10.0))
    parser.add_argument("--clip-quantiles", type=lambda value: tuple(float(x) for x in value.split(",")),
                        default=(0.0, 0.01, 0.05))
    parser.add_argument("--top-k-values", type=lambda value: tuple(int(x) for x in value.split(",")),
                        default=TOP_K_VALUES)
    parser.add_argument("--gate-windows", type=lambda value: tuple(int(x) for x in value.split(",")),
                        default=GATE_WINDOWS)
    parser.add_argument("--min-scores", type=lambda value: tuple(float(x) for x in value.split(",")),
                        default=(-1e9, 0.0, 0.1, 0.25, 0.5))
    parser.add_argument("--stop-losses", type=lambda value: tuple(float(x) for x in value.split(",")),
                        default=(0.0, 0.05, 0.10, 0.20, 0.30))
    parser.add_argument("--stop-slippage-bps", type=float, default=10.0)
    parser.add_argument("--max-spy-vols", type=lambda value: tuple(float(x) for x in value.split(",")),
                        default=(1e9, 0.2, 0.3, 0.4))
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if (args.capacity < 0 or args.min_price < 0 or args.min_dollar_adv < 0
            or args.adv_sessions < 1 or args.fee_bps < 0 or not 0 <= args.exposure <= 1
            or args.stop_slippage_bps < 0
            or not args.target_modes or any(mode not in {"raw", "residual"} for mode in args.target_modes)
            or not args.alphas or any(alpha <= 0 for alpha in args.alphas)
            or not args.clip_quantiles or any(not 0 <= clip < 0.5 for clip in args.clip_quantiles)
            or not args.top_k_values or any(top_k < 1 for top_k in args.top_k_values)
            or not args.gate_windows or any(gate < 0 for gate in args.gate_windows)
            or any(not 0 <= stop < 1 for stop in args.stop_losses)
            or any(vol <= 0 for vol in args.max_spy_vols)):
        parser.error("capacity, liquidity, cost, and exposure values are invalid")
    run(args)


if __name__ == "__main__":
    main()

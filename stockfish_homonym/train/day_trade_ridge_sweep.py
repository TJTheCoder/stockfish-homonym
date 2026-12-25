"""Select ridge day-trading rules on validation, then replay one on test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.intraday_env import make_static_membership
from stockfish_homonym.train.day_trade_ridge import _fit_ridge, _portfolio_preferences, _run_split
from stockfish_homonym.train.intraday_manager import _bootstrap_sharpe, _rolling_sharpe_summary


GATE_WINDOWS = (0, 20, 50, 100, 200)
TOP_K_VALUES = (4, 8, 16, 32)


def _daily_metrics(returns: np.ndarray, turnover: np.ndarray) -> dict:
    daily = pd.DataFrame({"daily_return": returns, "turnover": turnover})
    daily["equity"] = (1.0 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
    return performance_metrics(daily)


def _validation_arrays(market, opens, closes, liquidity, predictions, spy, *,
                       top_k: int, side: int, gate_window: int, exposure: float,
                       fee_bps: float, decision_start: int, stop_index: int,
                       weight_mode: str = "equal", lows: np.ndarray | None = None,
                       intraday_stop_loss: float = 0.0,
                       stop_slippage_bps: float = 10.0,
                       min_score: float = -1e9,
                       max_spy_vol: float = 1e9):
    decisions = np.arange(decision_start, stop_index, dtype=np.int64)
    gate_mean = (spy.rolling(gate_window, min_periods=gate_window).mean().to_numpy()
                 if gate_window else None)
    spy_vol = (np.log(spy / spy.shift(1)).rolling(20, min_periods=20).std() * np.sqrt(252.0))
    daily_returns = np.zeros(len(decisions), dtype=np.float64)
    daily_turnover = np.zeros(len(decisions), dtype=np.float64)
    fee_rate = fee_bps / 10_000.0
    for offset, t in enumerate(decisions):
        if gate_window and not (np.isfinite(gate_mean[t]) and spy.iloc[t] > gate_mean[t]):
            continue
        if max_spy_vol < 1e8:
            volatility = float(spy_vol.iloc[t])
            if not np.isfinite(volatility) or volatility > max_spy_vol:
                continue
        choices = np.flatnonzero(market._eligible[t] & liquidity[t])
        if not len(choices):
            continue
        count = min(top_k, len(choices))
        scores = side * predictions[t, choices]
        chosen = choices if count == len(choices) else choices[np.argpartition(scores, -count)[-count:]]
        selected_scores = side * predictions[t, chosen]
        if float(selected_scores.mean()) < min_score:
            continue
        preferences = _portfolio_preferences(
            weight_mode, selected_scores, market._stock_market_features[t, chosen, 5]
        )
        weights = exposure * preferences / max(float(preferences.sum()), 1e-12)
        fill_open, fill_close = opens[t + 1, chosen], closes[t + 1, chosen]
        executable = (np.isfinite(fill_open) & (fill_open > 0)
                      & np.isfinite(fill_close) & (fill_close > 0))
        exit_prices = fill_close.copy()
        if intraday_stop_loss > 0.0:
            if lows is None:
                raise ValueError("Low prices are required for stop-loss evaluation")
            fill_low = lows[t + 1, chosen]
            stop_price = fill_open * (1.0 - intraday_stop_loss)
            stopped = np.isfinite(fill_low) & (fill_low <= stop_price)
            exit_prices[stopped] = stop_price[stopped] * (1.0 - stop_slippage_bps / 10_000.0)
        gross_ratios = exit_prices[executable] / fill_open[executable]
        entry_turnover = float(weights[executable].sum())
        exit_turnover = float(np.sum(weights[executable] * gross_ratios))
        daily_returns[offset] = (
            (1.0 - entry_turnover) - entry_turnover * fee_rate
            + exit_turnover - exit_turnover * fee_rate - 1.0
        )
        daily_turnover[offset] = entry_turnover + exit_turnover
    return daily_returns, daily_turnover


def _liquidity_mask(closes: np.ndarray, volumes: np.ndarray,
                    min_price: float, min_dollar_adv: float,
                    adv_sessions: int, *, highs: np.ndarray | None = None,
                    lows: np.ndarray | None = None,
                    max_prior_range: float = 0.0) -> np.ndarray:
    if min_price <= 0 and min_dollar_adv <= 0 and max_prior_range <= 0:
        return np.ones_like(closes, dtype=bool)
    mask = np.isfinite(closes) & (closes >= min_price)
    if min_dollar_adv > 0:
        dollar_volume = closes * volumes
        adv = pd.DataFrame(dollar_volume).rolling(
            adv_sessions, min_periods=adv_sessions
        ).mean().to_numpy(dtype=np.float64)
        mask &= np.isfinite(adv) & (adv >= min_dollar_adv)
    if max_prior_range > 0:
        if highs is None or lows is None:
            raise ValueError("High and low panels are required for a prior-range gate")
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_range = highs / lows - 1.0
        prior_extreme = pd.DataFrame(daily_range).rolling(
            adv_sessions, min_periods=adv_sessions
        ).max().to_numpy(dtype=np.float64)
        mask &= np.isfinite(prior_extreme) & (prior_extreme <= max_prior_range)
    return mask


def _floats(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one number is required")
    return values


def run(args) -> dict:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Ridge sweep requires daily OHLCV bars fetched with --interval 1d")
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    train_days = int(len(sessions) * 0.60)
    validation_days = int(len(sessions) * 0.80)
    train_end = int(timestamps.searchsorted(sessions[train_days]))
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    if len(symbols) > capacity:
        raise ValueError(f"Input contains {len(symbols)} stocks but capacity is {capacity}")
    membership = make_static_membership(symbols, timestamps[0])
    token_ids = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    market = DayTradePortfolioEnv(
        panels["open"], panels["close"], membership,
        volumes=panels["volume"],
        train_end=train_end, capacity=capacity, benchmark=args.benchmark,
        start_index=0, episode_steps=len(timestamps) - 1,
        fee_bps=args.fee_bps, security_token_ids=token_ids, seed=args.seed,
    )
    features = np.nan_to_num(
        market._stock_market_features.astype(np.float32),
        nan=0.0, posinf=0.0, neginf=0.0,
    )[:-1]
    eligible = market._eligible[:-1].astype(bool)
    opens = panels["open"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    closes = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    volumes = panels["volume"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    liquidity = _liquidity_mask(closes, volumes, args.min_price,
                                args.min_dollar_adv, args.adv_sessions,
                                highs=panels["high"].reindex(columns=symbols).to_numpy(dtype=np.float64),
                                lows=panels["low"].reindex(columns=symbols).to_numpy(dtype=np.float64),
                                max_prior_range=args.max_prior_range)
    labels = closes[1:] / opens[1:] - 1.0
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
    open_array = opens
    close_array = closes
    low_array = panels["low"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    spy = panels["close"][args.benchmark.upper()]
    validation_start = int(timestamps.searchsorted(sessions[train_days]))
    validation_stop = int(timestamps.searchsorted(sessions[validation_days]))
    decision_start = max(0, validation_start - 1)
    stop_index = validation_stop - 1
    rows = []
    best_validation = None
    best_predictions = None
    best_model = None

    replay_grid = None
    target_modes, alphas, clip_quantiles = args.target_modes, args.alphas, args.clip_quantiles
    side_values, top_k_values, gate_values = (1, -1), TOP_K_VALUES, GATE_WINDOWS
    stop_loss_values = args.stop_losses
    min_score_values = args.min_scores
    max_spy_vol_values = args.max_spy_vols
    if args.replay_grid_csv:
        replay_grid = pd.read_csv(args.replay_grid_csv)
        if replay_grid.empty:
            raise ValueError("Saved validation grid is empty")
        selected_row = replay_grid.sort_values("validation_sharpe", ascending=False).iloc[0]
        target_modes = (str(selected_row.target_mode),)
        alphas = (float(selected_row.ridge_alpha),)
        clip_quantiles = (float(selected_row.target_clip_quantile),)
        side_values = (1 if str(selected_row.side) == "long" else -1,)
        top_k_values = (int(selected_row.top_k),)
        gate_values = (int(selected_row.spy_sma_sessions),)
        stop_loss_values = (
            (float(selected_row.intraday_stop_loss),)
            if "intraday_stop_loss" in selected_row.index else (0.0,)
        )
        min_score_values = (
            (float(selected_row.min_score),)
            if "min_score" in selected_row.index else args.min_scores
        )
        max_spy_vol_values = (
            (float(selected_row.max_spy_vol),)
            if "max_spy_vol" in selected_row.index else args.max_spy_vols
        )

    for target_mode in target_modes:
        for alpha in alphas:
            for clip_quantile in clip_quantiles:
                if alpha < 0 or not 0 <= clip_quantile < 0.5:
                    raise ValueError("alphas must be non-negative and clip quantiles in [0, .5)")
                predictions, fitted_model = _fit_ridge(
                    model_features, labels, train_mask, alpha, target_mode,
                    target_clip_quantile=clip_quantile,
                )
                for side in side_values:
                    for top_k in top_k_values:
                        by_gate = {}
                        for gate in gate_values:
                            for weight_mode in args.weight_modes:
                                for stop_loss in stop_loss_values:
                                    for min_score in min_score_values:
                                        for max_spy_vol in max_spy_vol_values:
                                            returns, turnover = _validation_arrays(
                                                market, open_array, close_array, liquidity, predictions, spy,
                                                top_k=top_k, side=side, gate_window=gate,
                                                exposure=args.exposure, fee_bps=args.fee_bps,
                                                decision_start=decision_start, stop_index=stop_index,
                                                weight_mode=weight_mode, lows=low_array,
                                                intraday_stop_loss=float(stop_loss),
                                                stop_slippage_bps=args.stop_slippage_bps,
                                                min_score=float(min_score),
                                                max_spy_vol=float(max_spy_vol),
                                            )
                                            metrics = _daily_metrics(returns, turnover)
                                            row = {
                                                "target_mode": target_mode, "ridge_alpha": float(alpha),
                                                "target_clip_quantile": float(clip_quantile),
                                                "side": "long" if side > 0 else "reverse",
                                                "top_k": int(top_k), "spy_sma_sessions": int(gate),
                                                "weight_mode": weight_mode,
                                                "intraday_stop_loss": float(stop_loss),
                                                "stop_slippage_bps": float(args.stop_slippage_bps),
                                                "min_score": float(min_score),
                                                "max_spy_vol": float(max_spy_vol),
                                                "exposure": float(args.exposure),
                                                "fee_bps_per_side": float(args.fee_bps),
                                                "min_price": float(args.min_price),
                                                "min_dollar_adv": float(args.min_dollar_adv),
                                                "adv_sessions": int(args.adv_sessions),
                                                "max_prior_range": float(args.max_prior_range),
                                                "validation_sharpe": metrics["sharpe"],
                                                "validation_return_pct": metrics["total_return_pct"],
                                                "validation_max_drawdown_pct": metrics["max_drawdown_pct"],
                                            }
                                            rows.append(row)
                                            by_gate[(gate, weight_mode, float(stop_loss), float(min_score), float(max_spy_vol))] = row
                        best_for_model = max(by_gate.values(), key=lambda r: r["validation_sharpe"])
                        if (best_validation is None
                                or best_for_model["validation_sharpe"] > best_validation["validation_sharpe"]):
                            best_validation = best_for_model
                            best_predictions = predictions.copy()
                            best_model = fitted_model

    grid = pd.DataFrame(rows).sort_values("validation_sharpe", ascending=False).reset_index(drop=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(output.with_name(output.stem + "_grid.csv"), index=False)
    rule = best_validation
    side = 1 if rule["side"] == "long" else -1
    exact_metrics, daily_outputs = {}, {}
    for offset, (name, first, last) in enumerate((
        ("validation", sessions[train_days], sessions[validation_days]),
        ("test", sessions[validation_days], sessions[-1]),
    )):
        raw = _run_split(
            panels["open"], panels["close"], panels["volume"], symbols, best_predictions, liquidity,
            train_end=train_end, first_session=first, last_session=last,
            top_k=int(rule["top_k"]), side=side, exposure=args.exposure,
            spy_sma_sessions=int(rule["spy_sma_sessions"]), fee_bps=args.fee_bps,
            capacity=capacity, seed=args.seed + 50_000 + offset,
            weight_mode=str(rule["weight_mode"]),
            lows=panels["low"],
            intraday_stop_loss=float(rule["intraday_stop_loss"]),
            stop_slippage_bps=float(rule["stop_slippage_bps"]),
            min_score=float(rule["min_score"]),
            max_spy_vol=float(rule["max_spy_vol"]),
        )
        raw["session"] = pd.to_datetime(raw.fill_timestamp).dt.normalize()
        daily = raw.groupby("session", sort=True).agg(
            daily_return=("daily_return", "last"), turnover=("turnover", "sum"),
            transaction_cost=("transaction_cost", "sum"),
        )
        daily["equity"] = (1.0 + daily.daily_return).cumprod()
        daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
        exact_metrics[name] = performance_metrics(daily)
        daily_outputs[name] = daily
        daily.to_csv(output.with_name(output.stem + f"_{name}_daily.csv"))
    if not np.isclose(
        float(rule["validation_sharpe"]), exact_metrics["validation"]["sharpe"],
        rtol=0.0, atol=1e-6,
    ):
        raise RuntimeError("Vectorized validation ranking disagrees with exact portfolio replay")
    exact_metrics["test_sharpe_block_bootstrap_5session"] = _bootstrap_sharpe(
        daily_outputs["test"].daily_return
    )
    exact_metrics["test_63session_rolling_sharpe"] = _rolling_sharpe_summary(
        daily_outputs["test"].daily_return
    )
    result = {
        "protocol": "fit each model on first 60%; choose one model/rule by validation Sharpe; exact portfolio replay on validation and final test",
        "selected_validation_rule": rule,
        "candidate_count": int(len(grid)),
        "exact_environment_metrics": exact_metrics,
        "data_manifest": manifest,
    }
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    output.with_name(output.stem + "_model.json").write_text(json.dumps(best_model, indent=2) + "\n")
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/ridge_validation_sweep.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--alphas", type=_floats, default=(0.1, 1.0, 10.0))
    parser.add_argument("--target-modes", default=("raw", "residual"),
                        type=lambda s: tuple(x.strip() for x in s.split(",") if x.strip()))
    parser.add_argument("--clip-quantiles", type=_floats, default=(0.0, 0.01, 0.05))
    parser.add_argument("--weight-modes", default=("equal", "linear_rank", "softmax", "inverse_vol"),
                        type=lambda s: tuple(x.strip() for x in s.split(",") if x.strip()))
    parser.add_argument("--stop-losses", type=_floats, default=(0.0,),
                        help="Intraday loss-stop fractions, for example 0,0.1,0.2")
    parser.add_argument("--stop-slippage-bps", type=float, default=10.0)
    parser.add_argument("--min-scores", type=_floats, default=(-1e9,),
                        help="Minimum mean selected score; -1e9 disables the abstention gate")
    parser.add_argument("--max-spy-vols", type=_floats, default=(1e9,),
                        help="Maximum trailing 20-session annualized SPY volatility; 1e9 disables")
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--min-price", type=float, default=1.0)
    parser.add_argument("--min-dollar-adv", type=float, default=1_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--max-prior-range", type=float, default=0.0,
                        help="Exclude stocks whose trailing high/low ratio exceeds 1 + this threshold")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--replay-grid-csv",
                        help="Rebuild only the highest-validation rule in an existing grid and replay it exactly")
    args = parser.parse_args()
    if args.capacity < 0 or not 0 <= args.exposure <= 1 or args.fee_bps < 0:
        parser.error("capacity/costs/exposure are outside valid bounds")
    if (args.min_price < 0 or args.min_dollar_adv < 0 or args.adv_sessions < 1
            or args.max_prior_range < 0):
        parser.error("liquidity thresholds must be non-negative and ADV window positive")
    if any(mode not in {"raw", "residual", "rank"} for mode in args.target_modes):
        parser.error("target modes must be raw, residual, and/or rank")
    if any(mode not in {"equal", "linear_rank", "softmax", "inverse_vol"}
           for mode in args.weight_modes):
        parser.error("weight modes must be equal, linear_rank, softmax, and/or inverse_vol")
    if (args.stop_slippage_bps < 0 or
            any(not 0 <= stop_loss < 1 for stop_loss in args.stop_losses)):
        parser.error("stop-loss fractions must be in [0, 1) and stop slippage non-negative")
    run(args)


if __name__ == "__main__":
    main()

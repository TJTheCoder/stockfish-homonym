"""Train and exactly backtest a ridge-ranked daily open-to-close strategy."""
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
from stockfish_homonym.train.intraday_manager import _bootstrap_sharpe, _rolling_sharpe_summary


def _fit_ridge(features: np.ndarray, target: np.ndarray, train_mask: np.ndarray,
               alpha: float, target_mode: str,
               target_clip_quantile: float = 0.0) -> tuple[np.ndarray, dict]:
    y = target.copy()
    if target_mode == "residual":
        training_targets = np.where(train_mask, y, np.nan)
        daily_median = np.zeros((len(y), 1), dtype=np.float64)
        for day, row in enumerate(training_targets):
            observed = row[np.isfinite(row)]
            if len(observed):
                daily_median[day, 0] = np.median(observed)
        y = y - daily_median
    elif target_mode == "rank":
        rank_targets = np.zeros_like(y, dtype=np.float64)
        for day, row in enumerate(y):
            indices = np.flatnonzero(train_mask[day] & np.isfinite(row))
            count = len(indices)
            if count < 2:
                continue
            order = np.argsort(row[indices], kind="mergesort")
            ordered_values = row[indices[order]]
            starts = np.r_[0, np.flatnonzero(ordered_values[1:] != ordered_values[:-1]) + 1]
            ends = np.r_[starts[1:], count]
            average_ranks = ((starts + ends - 1) / (2.0 * (count - 1))) - 0.5
            ordered_ranks = np.repeat(average_ranks, ends - starts)
            ranks = np.empty(count, dtype=np.float64)
            ranks[order] = ordered_ranks
            rank_targets[day, indices] = ranks
        y = rank_targets
    elif target_mode != "raw":
        raise ValueError("target_mode must be raw, residual, or rank")
    fit_mask = train_mask & np.isfinite(y)
    clip_bounds = None
    if target_clip_quantile > 0:
        clip_bounds = np.quantile(
            y[fit_mask],
            [target_clip_quantile, 1.0 - target_clip_quantile],
        )
        y = np.clip(y, clip_bounds[0], clip_bounds[1])
    x_train = features[fit_mask].astype(np.float64)
    y_train = y[fit_mask].astype(np.float64)
    if len(y_train) < 100:
        raise ValueError("Too few train samples to fit the ridge model")
    x_mean = x_train.mean(axis=0)
    x_std = np.maximum(x_train.std(axis=0), 1e-5)
    y_mean = float(y_train.mean())
    y_std = max(float(y_train.std()), 1e-5)
    z = (x_train - x_mean) / x_std
    z_y = (y_train - y_mean) / y_std
    z = np.column_stack((z, np.ones(len(z))))
    gram = z.T @ z / len(z)
    rhs = z.T @ z_y / len(z)
    regularizer = np.eye(len(rhs)) * float(alpha)
    regularizer[-1, -1] = 0.0
    coefficients = np.linalg.solve(gram + regularizer, rhs)
    predictions = ((features - x_mean) / x_std) @ coefficients[:-1] + coefficients[-1]
    model = {
        "target_mode": target_mode,
        "ridge_alpha": float(alpha),
        "feature_mean": x_mean.tolist(),
        "feature_std": x_std.tolist(),
        "coefficients": coefficients[:-1].tolist(),
        "intercept_standardized": float(coefficients[-1]),
        "target_mean": y_mean,
        "target_std": y_std,
        "training_samples": int(len(y_train)),
        "target_clip_quantile": float(target_clip_quantile),
        "target_clip_bounds": None if clip_bounds is None else clip_bounds.tolist(),
    }
    return predictions.astype(np.float32), model


def _portfolio_preferences(weight_mode: str, scores: np.ndarray,
                           volatility_features: np.ndarray | None = None) -> np.ndarray:
    """Positive relative preferences for the selected stock sleeve."""
    scores = np.asarray(scores, dtype=np.float64)
    if weight_mode == "equal":
        return np.ones(len(scores), dtype=np.float64)
    if weight_mode == "linear_rank":
        order = np.argsort(scores, kind="mergesort")
        preferences = np.empty(len(scores), dtype=np.float64)
        preferences[order] = np.linspace(0.5, 1.5, len(scores))
        return preferences
    if weight_mode == "softmax":
        std = max(float(scores.std()), 1e-8)
        z = (scores - scores.mean()) / std
        return np.exp(np.clip(z, -20.0, 0.0))
    if weight_mode == "inverse_vol":
        if volatility_features is None:
            raise ValueError("inverse_vol weighting requires trailing volatility features")
        vol = np.asarray(volatility_features, dtype=np.float64)
        return np.exp(np.clip(-vol, -8.0, 8.0))
    raise ValueError(f"Unknown portfolio weight mode: {weight_mode}")


def _run_split(opens: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame, symbols: list[str],
               predictions: np.ndarray, liquidity: np.ndarray, *, train_end: int, first_session: pd.Timestamp,
               last_session: pd.Timestamp, top_k: int, side: int, exposure: float,
               spy_sma_sessions: int, fee_bps: float, capacity: int, seed: int,
               weight_mode: str = "equal", lows: pd.DataFrame | None = None,
               intraday_stop_loss: float = 0.0,
               stop_slippage_bps: float = 10.0,
               min_score: float = -1e9,
               max_spy_vol: float = 1e9) -> pd.DataFrame:
    timestamps = pd.DatetimeIndex(closes.index)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    first_fill = int(timestamps.searchsorted(first_session))
    last_fill_exclusive = int(timestamps.searchsorted(last_session)) if last_session < sessions[-1] else len(timestamps)
    decision_start = max(0, first_fill - 1)
    stop_index = min(len(timestamps) - 1, last_fill_exclusive - 1)
    episode_steps = stop_index - decision_start
    if episode_steps < 2:
        raise ValueError("Split contains too few sessions for a daily backtest")

    market = DayTradePortfolioEnv(
        opens, closes, make_static_membership(symbols, timestamps[0]), volumes=volumes,
        lows=lows, intraday_stop_loss=intraday_stop_loss,
        stop_slippage_bps=stop_slippage_bps,
        train_end=train_end, capacity=capacity, benchmark="SPY",
        start_index=decision_start, stop_index=stop_index,
        episode_steps=episode_steps, fee_bps=fee_bps,
        security_token_ids={symbol: index + 2 for index, symbol in enumerate(symbols)},
        seed=seed,
    )
    spy = closes["SPY"].astype(float)
    spy_ma = (spy.rolling(spy_sma_sessions, min_periods=spy_sma_sessions).mean()
              if spy_sma_sessions > 0 else None)
    spy_vol = (np.log(spy / spy.shift(1)).rolling(20, min_periods=20).std() * np.sqrt(252.0))
    obs, _ = market.reset(seed=seed, options={"start_index": decision_start})
    rows = []
    done = False
    while not done:
        t = market._index
        eligible = obs["trade_eligible_mask"].astype(bool)
        action = np.zeros(capacity + 1, dtype=np.float32)
        date = market.dates[t]
        slots = market._ordered_slots(t)
        if len(eligible):
            eligible &= np.asarray([
                bool(symbol) and bool(liquidity[t, market._active_columns[symbol]])
                for symbol in slots
            ], dtype=bool)
        if spy_ma is None:
            allowed = True
        else:
            current = float(spy.loc[date])
            average = float(spy_ma.loc[date])
            allowed = np.isfinite(current) and np.isfinite(average) and current > average
        if max_spy_vol < 1e8:
            volatility = float(spy_vol.loc[date])
            allowed &= np.isfinite(volatility) and volatility <= max_spy_vol
        choices = np.flatnonzero(eligible) if allowed else np.empty(0, dtype=int)
        if len(choices):
            scores = np.full(capacity, -np.inf, dtype=np.float64)
            for slot, symbol in enumerate(slots):
                if symbol:
                    column = market._active_columns[symbol]
                    scores[slot] = side * float(predictions[t, column])
            chosen = choices[np.argsort(scores[choices])[-min(top_k, len(choices)):]]
            if len(chosen) and exposure > 0:
                selected_scores = np.asarray([
                    side * float(predictions[t, market._active_columns[slots[slot]]])
                    for slot in chosen
                ], dtype=np.float64)
                if float(selected_scores.mean()) >= min_score:
                    selected_volatility = np.asarray([
                        market._stock_market_features[t, market._active_columns[slots[slot]], 5]
                        for slot in chosen
                    ], dtype=np.float64)
                    preferences = _portfolio_preferences(
                        weight_mode, selected_scores, selected_volatility
                    )
                    preferences /= max(float(preferences.max()), 1e-12)
                    action[0] = preferences.sum() / max(1, int(eligible.sum())) * (1.0 - exposure) / exposure
                    action[chosen + 1] = preferences.astype(np.float32)
            else:
                action[0] = 1.0
        else:
            action[0] = 1.0
        market._effective_eligibility_override = eligible
        try:
            obs, _, terminated, truncated, info = market.step(action)
        finally:
            market._effective_eligibility_override = None
        rows.append(info)
        done = bool(terminated or truncated)
    market.close()
    return pd.DataFrame(rows)


def run(args) -> dict:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Daily ridge research requires a panel fetched with --interval 1d")
    symbols = sorted(set(frame.symbol) - {"SPY"})
    timestamps, panels = intraday_panels(frame, symbols, benchmark="SPY")
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    train_days = int(len(sessions) * 0.60)
    validation_days = int(len(sessions) * 0.80)
    train_end = int(timestamps.searchsorted(sessions[train_days]))
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity

    market = DayTradePortfolioEnv(
        panels["open"], panels["close"], make_static_membership(symbols, timestamps[0]),
        volumes=panels["volume"],
        train_end=train_end, capacity=capacity, benchmark="SPY",
        start_index=0, episode_steps=len(timestamps) - 1,
        fee_bps=args.fee_bps,
        security_token_ids={symbol: index + 2 for index, symbol in enumerate(symbols)},
        seed=args.seed,
    )
    x = np.nan_to_num(market._stock_market_features.astype(np.float32), nan=0.0,
                      posinf=0.0, neginf=0.0)[:-1]
    eligible = market._eligible[:-1].astype(bool)
    opens = panels["open"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    closes = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    volumes = panels["volume"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    if args.min_dollar_adv > 0 or args.min_price > 0:
        dollar_volume = closes * volumes
        average_dollar_volume = pd.DataFrame(dollar_volume).rolling(
            args.adv_sessions, min_periods=args.adv_sessions
        ).mean().to_numpy(dtype=np.float64)
        liquidity = (np.isfinite(closes) & (closes >= args.min_price)
                     & np.isfinite(average_dollar_volume)
                     & (average_dollar_volume >= args.min_dollar_adv))
    else:
        liquidity = np.ones_like(closes, dtype=bool)
    labels = closes[1:] / opens[1:] - 1.0
    cross_count = eligible.sum(axis=1, keepdims=True)[..., None]
    cross_values = np.where(eligible[:, :, None], x, 0.0)
    cross_mean = cross_values.sum(axis=1, keepdims=True) / np.maximum(cross_count, 1)
    cross_variance = np.where(
        eligible[:, :, None], (x - cross_mean) ** 2, 0.0
    ).sum(axis=1, keepdims=True) / np.maximum(cross_count, 1)
    cross_std = np.sqrt(cross_variance)
    cross = np.nan_to_num((x - cross_mean) / np.maximum(cross_std, 1e-5), nan=0.0,
                          posinf=0.0, neginf=0.0)
    features = np.concatenate((x, cross), axis=2)
    valid = eligible & np.isfinite(labels) & np.isfinite(features).all(axis=2)
    train_mask = ((np.asarray(timestamps[1:].normalize()) < np.datetime64(sessions[train_days]))[:, None]
                  & valid & liquidity[:-1])
    predictions, model = _fit_ridge(
        features, labels, train_mask, args.alpha, args.target_mode,
        target_clip_quantile=args.target_clip_quantile,
    )
    del market

    split_bounds = {
        "train": (sessions[0], sessions[train_days]),
        "validation": (sessions[train_days], sessions[validation_days]),
        "test": (sessions[validation_days], sessions[-1]),
    }
    split_metrics, daily_outputs = {}, {}
    side = 1 if args.side == "long" else -1
    for offset, (name, (first, last)) in enumerate(split_bounds.items()):
        raw = _run_split(
            panels["open"], panels["close"], panels["volume"], symbols, predictions,
            liquidity,
            train_end=train_end, first_session=first, last_session=last,
            top_k=args.top_k, side=side, exposure=args.exposure,
            spy_sma_sessions=args.spy_sma_sessions, fee_bps=args.fee_bps,
            capacity=capacity, seed=args.seed + offset,
        )
        raw["session"] = pd.to_datetime(raw["fill_timestamp"]).dt.normalize()
        daily = raw.groupby("session", sort=True).agg(
            daily_return=("daily_return", "last"),
            turnover=("turnover", "sum"), transaction_cost=("transaction_cost", "sum"),
            positions_json=("target_weights_json", "last"),
        )
        daily["equity"] = (1.0 + daily.daily_return).cumprod()
        daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
        split_metrics[name] = performance_metrics(daily)
        daily_outputs[name] = daily

    result = {
        "protocol": "ridge fit on first 60%; exact DayTradePortfolioEnv fills; chronological 60/20/20",
        "rule": {
            "target_mode": args.target_mode, "ridge_alpha": args.alpha,
            "target_clip_quantile": args.target_clip_quantile,
            "side": args.side, "top_k": args.top_k, "exposure": args.exposure,
            "spy_sma_sessions": args.spy_sma_sessions,
            "min_price": args.min_price,
            "min_dollar_adv": args.min_dollar_adv,
            "adv_sessions": args.adv_sessions,
            "fee_bps_per_side": args.fee_bps,
        },
        "selection_caveat": "This configuration was identified during an exploratory validation/test grid. The reported test block is descriptive, not a fresh untouched holdout.",
        "splits": split_metrics,
        "test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(daily_outputs["test"].daily_return),
        "test_63session_rolling_sharpe": _rolling_sharpe_summary(daily_outputs["test"].daily_return),
        "data_manifest": manifest,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    output.with_name(output.stem + "_model.json").write_text(json.dumps(model, indent=2) + "\n")
    for name, daily in daily_outputs.items():
        daily.to_csv(output.with_name(output.stem + f"_{name}_daily.csv"))
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/day_trade_ridge.json")
    parser.add_argument("--target-mode", choices=("raw", "residual", "rank"), default="raw")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--target-clip-quantile", type=float, default=0.0,
                        help="Symmetric training-label clipping quantile; 0 disables clipping")
    parser.add_argument("--side", choices=("long", "reverse"), default="long")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--spy-sma-sessions", type=int, default=50)
    parser.add_argument("--min-price", type=float, default=0.0,
                        help="Require this previous-close minimum for eligible stocks")
    parser.add_argument("--min-dollar-adv", type=float, default=0.0,
                        help="Require this trailing average daily dollar volume")
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if (args.alpha < 0 or args.top_k < 1 or args.spy_sma_sessions < 1
            or args.adv_sessions < 1 or not 0 <= args.target_clip_quantile < 0.5):
        parser.error("alpha must be non-negative, top-k/SMA/ADV sessions positive")
    if (not 0 <= args.exposure <= 1 or args.fee_bps < 0 or args.capacity < 0
            or args.min_price < 0 or args.min_dollar_adv < 0):
        parser.error("exposure must be in [0,1], and fee-bps/capacity/liquidity thresholds non-negative")
    run(args)


if __name__ == "__main__":
    main()

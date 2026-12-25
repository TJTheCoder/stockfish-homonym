"""Exact environment backtest for a fixed hourly cross-sectional rule."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars
from stockfish_homonym.env.intraday_env import IntradayPortfolioEnv, make_static_membership


def _score(features: np.ndarray, name: str) -> np.ndarray:
    f = features
    factors = {
        "return_1bar": f[:, 0],
        "momentum_3bar": f[:, 1],
        "momentum_12bar": f[:, 2],
        "momentum_78bar": f[:, 3],
        "vol_adjusted_12bar": f[:, 2] - 0.5 * f[:, 4],
        "vol_adjusted_78bar": f[:, 3] - 0.5 * f[:, 5],
        "vwap_deviation": f[:, 7],
        "range_reversal": -f[:, 6],
        "momentum_3_12": 0.5 * f[:, 1] + 0.5 * f[:, 2],
        "momentum_12_78": 0.5 * f[:, 2] + 0.5 * f[:, 3],
        "momentum_plus_vwap": 0.7 * f[:, 2] + 0.3 * f[:, 7],
        "short_reversal": -0.7 * f[:, 0] - 0.3 * f[:, 1],
    }
    if name not in factors:
        raise ValueError(f"Unknown factor {name!r}; choose from {sorted(factors)}")
    return factors[name]


def _segments(timestamps: pd.DatetimeIndex) -> tuple[int, int, int]:
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    return int(len(sessions) * 0.60), int(len(sessions) * 0.80), len(sessions)


def _run_split(prices: pd.DataFrame, bars: dict[str, pd.DataFrame], symbols: list[str],
               *, train_end: int, first_session: pd.Timestamp, last_session: pd.Timestamp,
               factor: str, side: int, top_k: int, exposure: float,
               gate_bars: int | None, fill_hour: int | None, min_score: float,
               fee_bps: float,
               capacity: int, seed: int) -> pd.DataFrame:
    timestamps = pd.DatetimeIndex(prices.index)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    first_fill = int(timestamps.searchsorted(first_session))
    last_fill_exclusive = int(timestamps.searchsorted(last_session)) if last_session < sessions[-1] else len(timestamps)
    decision_start = max(0, first_fill - 1)
    stop_index = min(len(timestamps) - 1, last_fill_exclusive - 1)
    episode_steps = stop_index - decision_start
    if episode_steps < 2:
        raise ValueError("Split contains too few bars for an environment backtest")

    market = IntradayPortfolioEnv(
        prices, bars, make_static_membership(symbols, timestamps[0]),
        train_end=train_end, capacity=capacity, benchmark="SPY",
        start_index=decision_start, stop_index=stop_index,
        episode_steps=episode_steps, fee_bps=fee_bps,
        security_token_ids={symbol: index + 2 for index, symbol in enumerate(symbols)},
        seed=seed,
    )
    spy = prices["SPY"].astype(float)
    spy_ma = spy.rolling(gate_bars, min_periods=gate_bars).mean() if gate_bars else None
    obs, _ = market.reset(seed=seed, options={"start_index": decision_start})
    rows = []
    done = False
    while not done:
        decision_index = market._index
        fill_index = decision_index + 1
        eligible = obs["trade_eligible_mask"].astype(bool)
        action = np.zeros(capacity + 1, dtype=np.float32)
        allowed = (fill_hour is None or market.dates[fill_index].hour == fill_hour)
        if gate_bars:
            current_time = market.dates[decision_index]
            gate_value = float(spy.loc[current_time])
            average = float(spy_ma.loc[current_time])
            allowed &= np.isfinite(gate_value) and np.isfinite(average) and gate_value > average
        choices = np.flatnonzero(eligible) if allowed else np.empty(0, dtype=int)
        if len(choices):
            scores = _score(obs["stock_features"], factor) * int(side)
            chosen = choices[np.argsort(scores[choices])[-min(top_k, len(choices)):]]
            if float(np.mean(scores[chosen])) < min_score:
                chosen = np.empty(0, dtype=int)
        else:
            chosen = np.empty(0, dtype=int)
        if len(chosen):
            count = len(chosen)
            # hierarchical_cash_equity_weights maps this cash preference to
            # an exact target exposure while distributing the stock sleeve equally.
            if exposure > 0.0:
                action[0] = count / max(1, int(eligible.sum())) * (1.0 - exposure) / exposure
                action[chosen + 1] = 1.0
            else:
                action[0] = 1.0
        else:
            action[0] = 1.0
        obs, _, terminated, truncated, info = market.step(action)
        rows.append(info)
        done = bool(terminated or truncated)
    market.close()
    return pd.DataFrame(rows)


def run(args) -> dict:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    symbols = sorted(set(frame.symbol) - {"SPY"})
    timestamps, panels = intraday_panels(frame, symbols, benchmark="SPY")
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    train_end_session, validation_end_session, _ = _segments(timestamps)
    train_end = int(timestamps.searchsorted(sessions[train_end_session]))
    split_bounds = {
        "train": (sessions[0], sessions[train_end_session]),
        "validation": (sessions[train_end_session], sessions[validation_end_session]),
        "test": (sessions[validation_end_session], sessions[-1]),
    }
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    side = 1 if args.side == "long" else -1
    split_metrics = {}
    daily_outputs = {}
    for offset, (name, (first, last)) in enumerate(split_bounds.items()):
        raw = _run_split(
            panels["close"], panels, symbols, train_end=train_end,
            first_session=first, last_session=last, factor=args.factor,
            side=side, top_k=args.top_k, exposure=args.exposure,
            gate_bars=args.spy_sma_bars or None, fill_hour=args.fill_hour,
            min_score=args.min_score, fee_bps=args.fee_bps,
            capacity=capacity, seed=args.seed + offset,
        )
        raw["session"] = pd.to_datetime(raw["fill_timestamp"]).dt.normalize()
        grouped = raw.groupby("session", sort=True).agg(
            daily_return=("daily_return", lambda values: float(np.prod(1.0 + values) - 1.0)),
            turnover=("turnover", "sum"), transaction_cost=("transaction_cost", "sum"),
        )
        grouped["equity"] = (1.0 + grouped.daily_return).cumprod()
        grouped["drawdown"] = grouped.equity / grouped.equity.cummax().clip(lower=1.0) - 1.0
        split_metrics[name] = performance_metrics(grouped)
        daily_outputs[name] = grouped

    result = {
        "protocol": "exact IntradayPortfolioEnv fills and portfolio carry; chronological 60/20/20",
        "rule": {
            "factor": args.factor, "side": args.side, "top_k": args.top_k,
            "exposure": args.exposure, "spy_sma_bars": args.spy_sma_bars,
            "fill_hour": args.fill_hour, "min_score": args.min_score,
            "fee_bps_per_side": args.fee_bps,
        },
        "splits": split_metrics,
        "data_manifest": manifest,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    for name, daily in daily_outputs.items():
        daily.to_csv(output.with_name(output.stem + f"_{name}_daily.csv"))
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/intraday_rule_backtest.json")
    parser.add_argument("--factor", default="vol_adjusted_78bar")
    parser.add_argument("--side", choices=("long", "reverse"), default="long")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--spy-sma-bars", type=int, default=78)
    parser.add_argument("--fill-hour", type=int)
    parser.add_argument("--min-score", type=float, default=-8.0,
                        help="Minimum selected-basket average factor score (after side sign) to trade")
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if args.top_k < 1 or not 0.0 <= args.exposure <= 1.0 or args.fee_bps < 0:
        parser.error("top-k must be positive, exposure in [0,1], and fee-bps non-negative")
    if args.capacity < 0:
        parser.error("capacity must be non-negative")
    if args.spy_sma_bars < 0 or (args.fill_hour is not None and not 0 <= args.fill_hour <= 23):
        parser.error("SMA bars must be non-negative and fill-hour must be in [0,23]")
    run(args)


if __name__ == "__main__":
    main()

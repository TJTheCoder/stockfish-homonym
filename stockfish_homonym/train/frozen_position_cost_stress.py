"""Stress a frozen stock-selection log against costs, borrow, and signal lag.

The selection log is held fixed. This is useful for checking whether a saved
walk-forward portfolio survives execution assumptions without silently
reselecting or retraining its rule.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import valid_ohlcv_mask


def _metrics(values: np.ndarray, *, seed: int, replicates: int) -> dict:
    returns = np.asarray(values, dtype=np.float64)
    if returns.ndim != 1 or len(returns) < 2 or not np.isfinite(returns).all():
        raise ValueError("returns must be a finite vector with at least two sessions")
    deviation = float(np.std(returns, ddof=1))
    sharpe = float(np.mean(returns) / deviation * np.sqrt(252.0)) if deviation else 0.0
    equity = np.cumprod(1.0 + returns)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]

    block = 5
    block_count = int(np.ceil(len(returns) / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(returns), size=(replicates, block_count))
    indices = ((starts[:, :, None] + np.arange(block)[None, :]) % len(returns))
    indices = indices.reshape(replicates, -1)[:, :len(returns)]
    samples = returns[indices]
    sample_std = samples.std(axis=1, ddof=1)
    bootstrap_sharpes = np.divide(
        samples.mean(axis=1) * np.sqrt(252.0), sample_std,
        out=np.zeros(replicates, dtype=np.float64), where=sample_std > 0,
    )

    rolling = pd.Series(returns).rolling(63).apply(
        lambda row: float(row.mean() / row.std(ddof=1) * np.sqrt(252.0))
        if row.std(ddof=1) > 0 else 0.0, raw=True,
    ).dropna().to_numpy()
    top = np.argsort(returns)[-min(5, len(returns) - 1):]
    without_top = np.delete(returns, top)
    without_top_std = float(np.std(without_top, ddof=1)) if len(without_top) > 1 else 0.0
    return {
        "sessions": int(len(returns)),
        "sharpe": sharpe,
        "total_return_pct": float((equity[-1] - 1.0) * 100.0),
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
        "positive_session_fraction": float(np.mean(returns > 0.0)),
        "bootstrap_5session_sharpe_95pct": [
            float(value) for value in np.quantile(bootstrap_sharpes, [0.025, 0.975])
        ],
        "bootstrap_probability_positive_terminal_return": float(
            np.mean(np.prod(1.0 + samples, axis=1) > 1.0)
        ),
        "rolling_63session_sharpe": {
            "windows": int(len(rolling)),
            "median": float(np.median(rolling)) if len(rolling) else None,
            "fraction_at_or_above_1_5": float(np.mean(rolling >= 1.5)) if len(rolling) else None,
        },
        "sharpe_after_dropping_top_5_sessions": (
            float(np.mean(without_top) / without_top_std * np.sqrt(252.0))
            if without_top_std else 0.0
        ),
        "top_5_session_return_sum_pct": float(np.sum(returns[top]) * 100.0),
    }


def _position_map(frame: pd.DataFrame) -> dict[pd.Timestamp, list[tuple[str, float]]]:
    required = {"fill_timestamp", "symbol", "side", "weight", "fold"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"position log missing columns: {sorted(missing)}")
    if frame.empty or frame["side"].ne("short").any():
        raise ValueError("position log must contain short-only selections")
    frame = frame.copy()
    frame["symbol"] = frame.symbol.astype(str).str.upper().str.replace(
        ".", "-", regex=False,
    )
    if frame.duplicated(["fill_timestamp", "symbol"]).any():
        raise ValueError("position log contains duplicate symbol/date rows")
    weights = pd.to_numeric(frame["weight"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights <= 0.0).any():
        raise ValueError("short position weights must be finite and positive")
    result = {}
    for date, group in frame.groupby("fill_timestamp", sort=True):
        result[pd.Timestamp(date).normalize()] = [
            (str(row.symbol), float(row.weight)) for row in group.itertuples()
        ]
    return result


def _load_prices(bars_path: Path, needed_keys: set[str]) -> dict[str, tuple[float, float, float]]:
    prices: dict[str, tuple[float, float, float]] = {}
    loaded_keys: set[str] = set()
    for chunk in pd.read_csv(
        bars_path, usecols=["timestamp", "symbol", "open", "high", "low", "close"],
        chunksize=400_000, dtype={"timestamp": "string", "symbol": "string"},
    ):
        chunk = chunk.loc[valid_ohlcv_mask(chunk)]
        chunk["symbol"] = chunk.symbol.str.upper().str.replace(".", "-", regex=False)
        keys = chunk["timestamp"].str.slice(0, 10) + "|" + chunk["symbol"]
        keep = keys.isin(needed_keys)
        if keep.any():
            selected_keys = keys.loc[keep].astype(str)
            selected_key_set = set(selected_keys)
            if selected_keys.duplicated().any() or loaded_keys.intersection(selected_key_set):
                raise ValueError("bar input contains duplicate selected symbol/date rows")
            loaded_keys.update(selected_key_set)
            for key, row in zip(
                selected_keys.tolist(),
                chunk.loc[keep, ["open", "low", "close"]].itertuples(index=False, name=None),
            ):
                prices[str(key)] = (float(row[0]), float(row[1]), float(row[2]))
    return prices


def _market_session_dates(bars_path: Path) -> list[str]:
    """Read all available daily session dates, including pre-test history."""
    dates: set[str] = set()
    for chunk in pd.read_csv(
        bars_path, usecols=["timestamp"], chunksize=400_000,
        dtype={"timestamp": "string"},
    ):
        dates.update(chunk.timestamp.str.slice(0, 10).dropna().unique().tolist())
    return sorted(dates)


def _required_price_keys(
    dates: list[pd.Timestamp], selected: dict[pd.Timestamp, list[tuple[str, float]]],
    lags: Iterable[int], *, include_rule201_history: bool = False,
    market_dates: list[str] | None = None,
) -> set[str]:
    keys = set()
    market_date_index = (
        {date: index for index, date in enumerate(market_dates)}
        if market_dates is not None else None
    )
    for lag in lags:
        for index, fill_date in enumerate(dates):
            source_index = index - lag
            if source_index < 0:
                continue
            for symbol, _ in selected.get(dates[source_index], []):
                keys.add(f"{fill_date:%Y-%m-%d}|{symbol}")
                if include_rule201_history:
                    fill_date_text = fill_date.strftime("%Y-%m-%d")
                    if market_date_index is None:
                        history_dates = (
                            [dates[index - 1].strftime("%Y-%m-%d"),
                             dates[index - 2].strftime("%Y-%m-%d")]
                            if index >= 2 else []
                        )
                    else:
                        market_index = market_date_index.get(fill_date_text, -1)
                        history_dates = (
                            [market_dates[market_index - 1], market_dates[market_index - 2]]
                            if market_index >= 2 else []
                        )
                    for history_date in history_dates:
                        keys.add(f"{history_date}|{symbol}")
    return keys


def _replay(
    dates: list[pd.Timestamp], selected: dict[pd.Timestamp, list[tuple[str, float]]],
    prices: dict[str, tuple[float, float, float]], *, lag: int, fee_bps: float,
    borrow_apr: float, skip_rule201_trigger: bool = False,
    trigger_drop_pct: float = 10.0,
    market_dates: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    if lag < 0 or fee_bps < 0 or borrow_apr < 0 or trigger_drop_pct <= 0:
        raise ValueError("lag, fee, borrow, and trigger assumptions must be valid")
    returns = np.zeros(len(dates), dtype=np.float64)
    turnover = np.zeros(len(dates), dtype=np.float64)
    missing = 0
    rule201_rejected = 0
    rule201_history_missing = 0
    fee_rate = fee_bps / 10_000.0
    daily_borrow = borrow_apr / 252.0
    market_date_index = (
        {date: index for index, date in enumerate(market_dates)}
        if market_dates is not None else None
    )
    for index, fill_date in enumerate(dates):
        source_index = index - lag
        if source_index < 0:
            continue
        source_date = dates[source_index]
        for symbol, weight in selected.get(source_date, []):
            if skip_rule201_trigger:
                fill_date_text = fill_date.strftime("%Y-%m-%d")
                if market_date_index is None:
                    history_dates = (
                        [dates[index - 1], dates[index - 2]] if index >= 2 else []
                    )
                else:
                    market_index = market_date_index.get(fill_date_text, -1)
                    history_dates = (
                        [pd.Timestamp(market_dates[market_index - 1]),
                         pd.Timestamp(market_dates[market_index - 2])]
                        if market_index >= 2 else []
                    )
                if not history_dates:
                    rule201_history_missing += 1
                    history_dates = []
                previous = (prices.get(f"{history_dates[0]:%Y-%m-%d}|{symbol}")
                            if history_dates else None)
                before_previous = (prices.get(f"{history_dates[1]:%Y-%m-%d}|{symbol}")
                                   if history_dates else None)
                if history_dates:
                    if (previous is None or before_previous is None
                            or not np.isfinite(previous).all()
                            or not np.isfinite(before_previous).all()
                            or before_previous[2] <= 0):
                        rule201_history_missing += 1
                    elif previous[1] <= before_previous[2] * (1.0 - trigger_drop_pct / 100.0):
                        rule201_rejected += 1
                        continue
            price = prices.get(f"{fill_date:%Y-%m-%d}|{symbol}")
            if price is None or not np.isfinite(price).all() or min(price) <= 0:
                missing += 1
                continue
            open_price, _, close_price = price
            close_ratio = close_price / open_price
            returns[index] += weight * (1.0 - close_ratio)
            turnover[index] += weight * (1.0 + close_ratio)
            returns[index] -= fee_rate * weight * (1.0 + close_ratio)
            returns[index] -= daily_borrow * weight
    return returns, turnover, missing, rule201_rejected, rule201_history_missing


def run(
    *, baseline_path: Path, positions_path: Path, bars_path: Path,
    output_path: Path, daily_output_path: Path, lags: list[int],
    fees: list[float], borrow_rates: list[float], replicates: int,
    skip_rule201_trigger: bool = False, trigger_drop_pct: float = 10.0,
) -> dict:
    baseline = json.loads(baseline_path.read_text())
    positions = pd.read_csv(positions_path, parse_dates=["fill_timestamp"])
    positions["fill_timestamp"] = positions["fill_timestamp"].dt.normalize()
    selected = _position_map(positions)
    daily_path = Path(str(positions_path).replace("_test_positions.csv", "_test_daily.csv"))
    if not daily_path.exists():
        raise FileNotFoundError(f"could not infer saved daily return file: {daily_path}")
    base_daily = pd.read_csv(daily_path, parse_dates=["timestamp"]).set_index("timestamp")
    dates = [pd.Timestamp(date).normalize() for date in base_daily.index]
    if not dates or dates != sorted(dates) or len(set(dates)) != len(dates):
        raise ValueError("saved daily return dates must be unique and sorted")
    market_dates = _market_session_dates(bars_path) if skip_rule201_trigger else None
    needed = _required_price_keys(
        dates, selected, lags, include_rule201_history=skip_rule201_trigger,
        market_dates=market_dates,
    )
    prices = _load_prices(bars_path, needed)

    fold_ids = np.zeros(len(dates), dtype=np.int64)
    for fold_id, fold in enumerate(baseline["folds"], start=1):
        start = pd.Timestamp(fold["test_start"]).normalize()
        end = pd.Timestamp(fold["test_end"]).normalize()
        mask = np.array([(start <= date <= end) for date in dates])
        fold_ids[mask] = fold_id
    if (fold_ids == 0).any():
        raise ValueError("baseline fold dates do not cover the saved daily return panel")

    scenarios = []
    daily_rows = []
    reconciliation_error = None
    for lag in lags:
        for fee in fees:
            for borrow in borrow_rates:
                returns, turnover, missing, rejected, history_missing = _replay(
                    dates, selected, prices, lag=lag, fee_bps=fee, borrow_apr=borrow,
                    skip_rule201_trigger=skip_rule201_trigger,
                    trigger_drop_pct=trigger_drop_pct,
                    market_dates=market_dates,
                )
                if (not skip_rule201_trigger and lag == 0
                        and np.isclose(fee, baseline["fee_bps_per_side"])
                        and np.isclose(borrow, baseline["borrow_apr"])):
                    reconciliation_error = float(np.max(np.abs(
                        returns - base_daily["daily_return"].to_numpy(dtype=np.float64)
                    )))
                scenarios.append({
                    "lag_sessions": int(lag), "fee_bps_per_side": float(fee),
                    "borrow_apr": float(borrow),
                    "rule201_trigger_proxy_skipped": bool(skip_rule201_trigger),
                    "rule201_trigger_drop_pct": float(trigger_drop_pct),
                    "metrics": _metrics(returns, seed=20261226, replicates=replicates),
                    "fold_metrics": {
                        str(fold_id): _metrics(
                            returns[fold_ids == fold_id], seed=20261226 + fold_id,
                            replicates=replicates,
                        ) for fold_id in sorted(set(fold_ids))
                    },
                    "missing_price_rows": int(missing),
                    "rule201_proxy_rejected_positions": int(rejected),
                    "rule201_proxy_missing_history_positions": int(history_missing),
                })
                for date, ret, amount, fold_id in zip(dates, returns, turnover, fold_ids):
                    daily_rows.append({
                        "date": date.date().isoformat(), "lag_sessions": int(lag),
                        "fee_bps_per_side": float(fee), "borrow_apr": float(borrow),
                        "daily_return": float(ret), "turnover": float(amount),
                        "fold": int(fold_id),
                    })

    result = {
        "protocol": (
            "Position-level replay of a frozen short-only factor rule. Saved picks are held fixed; "
            "lag, per-side transaction fees, and annual borrow are varied. Orders fill at daily "
            "open and exit at daily close."
            + (" A conservative screen skips positions whose prior-session low was at least "
               f"{trigger_drop_pct:g}% below the preceding close; this is an OHLC proxy, not "
               "an order-level Rule 201 determination." if skip_rule201_trigger else "")
        ),
        "baseline_json": str(baseline_path),
        "positions_file": str(positions_path),
        "positions_sha256": hashlib.sha256(positions_path.read_bytes()).hexdigest(),
        "bars_file": str(bars_path),
        "bars_sha256": hashlib.sha256(bars_path.read_bytes()).hexdigest(),
        "sessions": int(len(dates)),
        "position_rows": int(len(positions)),
        "unique_symbols": int(positions["symbol"].nunique()),
        "max_abs_reconciliation_error_at_baseline": reconciliation_error,
        "rule201_trigger_proxy_skipped": bool(skip_rule201_trigger),
        "rule201_trigger_drop_pct": float(trigger_drop_pct),
        "rule201_lookback_includes_pre_test_history": bool(skip_rule201_trigger),
        "scenario_count": int(len(scenarios)),
        "bootstrap_replicates": int(replicates),
        "scenarios": scenarios,
        "limitations": [
            "The source universe is current-membership survivorship biased.",
            "Daily vendor open/close bars do not establish executable quote-level fills.",
            "The saved eligibility proxy uses an incomplete retrospective reverse-split snapshot.",
            "No borrow locate, recall, halt, spread, market impact, or broker-specific execution records are available.",
            "All scenarios reuse historical dates previously searched by this project.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(daily_rows).to_csv(daily_output_path, index=False)
    return result


def _csv_numbers(value: str, cast):
    values = [cast(part.strip()) for part in value.split(",") if part.strip()]
    if not values or any(not np.isfinite(item) or item < 0 for item in values):
        raise argparse.ArgumentTypeError("values must be a non-empty list of non-negative numbers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--bars", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--daily-output", type=Path, required=True)
    parser.add_argument("--lags", type=lambda value: _csv_numbers(value, int), default=[0, 1, 2])
    parser.add_argument("--fees-bps-per-side", type=lambda value: _csv_numbers(value, float), default=[5., 10., 25., 50.])
    parser.add_argument("--borrow-apr", type=lambda value: _csv_numbers(value, float), default=[.05, 1., 5.])
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument(
        "--skip-rule201-trigger-proxy", action="store_true",
        help="skip shorts if the prior session low was at least 10%% below the preceding close",
    )
    parser.add_argument("--trigger-drop-pct", type=float, default=10.0)
    args = parser.parse_args()
    if args.bootstrap_replicates < 100:
        parser.error("bootstrap replicates must be at least 100")
    result = run(
        baseline_path=args.baseline, positions_path=args.positions, bars_path=args.bars,
        output_path=args.output, daily_output_path=args.daily_output,
        lags=args.lags, fees=args.fees_bps_per_side, borrow_rates=args.borrow_apr,
        replicates=args.bootstrap_replicates,
        skip_rule201_trigger=args.skip_rule201_trigger_proxy,
        trigger_drop_pct=args.trigger_drop_pct,
    )
    print(json.dumps({
        "output": str(args.output), "daily_output": str(args.daily_output),
        "max_abs_reconciliation_error_at_baseline": result["max_abs_reconciliation_error_at_baseline"],
        "scenario_count": result["scenario_count"],
    }, indent=2))


if __name__ == "__main__":
    main()

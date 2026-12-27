"""Apply causal portfolio-level risk sizing to a frozen daily return stream.

The multiplier uses only the previous ``lookback`` daily returns. It can reduce
the exposure of an existing position log, but it does not model size-dependent
market impact or intraday margin events. An optional dated warm-up series
initializes the first test-day estimate and is checked against the supplied
market calendar when bar data is available.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import valid_ohlcv_mask


TRADING_DAYS = 252.0


def _file_manifest(path: Path | None) -> dict | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "sha256": digest.hexdigest(),
    }


def lagged_volatility_multipliers(
    returns: np.ndarray,
    *,
    lookback_days: int,
    target_annual_volatility: float,
    maximum_multiplier: float = 1.0,
    warmup_returns: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exposure multipliers from lagged rolling realized volatility.

    Without warm-up data, multipliers remain at ``maximum_multiplier`` until a
    complete trailing window exists. The estimate at test session ``t`` uses
    only the preceding ``lookback_days`` warm-up or completed test returns.
    """
    values = np.asarray(returns, dtype=np.float64)
    warmup = (np.empty(0, dtype=np.float64) if warmup_returns is None
              else np.asarray(warmup_returns, dtype=np.float64))
    lookback = int(lookback_days)
    target = float(target_annual_volatility)
    maximum = float(maximum_multiplier)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("returns must be a finite one-dimensional vector")
    if warmup.ndim != 1 or not np.isfinite(warmup).all():
        raise ValueError("warmup_returns must be a finite one-dimensional vector")
    if lookback < 2 or len(warmup) + len(values) - 1 < lookback:
        raise ValueError("lookback_days must be at least 2 and have a complete prior window")
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target annual volatility must be positive and finite")
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("maximum multiplier must be positive and finite")

    history = np.concatenate((warmup, values))
    offset = len(warmup)
    multipliers = np.full(len(values), maximum, dtype=np.float64)
    estimates = np.full(len(values), np.nan, dtype=np.float64)
    for day in range(len(values)):
        history_end = offset + day
        if history_end < lookback:
            continue
        annual_volatility = float(np.std(history[history_end - lookback:history_end], ddof=1)
                                  * np.sqrt(TRADING_DAYS))
        estimates[day] = annual_volatility
        if annual_volatility > 0.0:
            multipliers[day] = min(maximum, target / annual_volatility)
    return multipliers, estimates


def _metrics(returns: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("metric input must be a finite vector with at least two sessions")
    deviation = float(np.std(values, ddof=1))
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return {
        "sessions": int(len(values)),
        "annualized_volatility_pct": float(deviation * np.sqrt(TRADING_DAYS) * 100.0),
        "sharpe": float(np.mean(values) / deviation * np.sqrt(TRADING_DAYS))
        if deviation > 0 else 0.0,
        "total_return_pct": float((equity[-1] - 1.0) * 100.0),
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
        "positive_session_fraction": float(np.mean(values > 0.0)),
    }


def _market_session_dates(bars_path: Path) -> list[str]:
    """Read the full available trading calendar, including pre-test days."""
    dates: set[str] = set()
    for chunk in pd.read_csv(
        bars_path, usecols=["timestamp"], chunksize=400_000,
        dtype={"timestamp": "string"},
    ):
        dates.update(chunk.timestamp.str.slice(0, 10).dropna().unique().tolist())
    return sorted(dates)


def evaluate_risk_target(
    returns: np.ndarray,
    *,
    lookback_days: int,
    target_annual_volatility: float,
    folds: np.ndarray | None = None,
    warmup_returns: np.ndarray | None = None,
) -> dict:
    """Return base and risk-targeted metrics, including fold diagnostics."""
    values = np.asarray(returns, dtype=np.float64)
    multipliers, estimated_volatility = lagged_volatility_multipliers(
        values, lookback_days=lookback_days,
        target_annual_volatility=target_annual_volatility,
        warmup_returns=warmup_returns,
    )
    managed = values * multipliers
    details = {
        "lookback_days": int(lookback_days),
        "warmup_sessions": int(len(warmup_returns)) if warmup_returns is not None else 0,
        "target_annual_volatility_pct": float(target_annual_volatility * 100.0),
        "base": _metrics(values),
        "risk_targeted": _metrics(managed),
        "multiplier": {
            "mean": float(np.mean(multipliers)),
            "median": float(np.median(multipliers)),
            "maximum": float(np.max(multipliers)),
            "minimum": float(np.min(multipliers)),
            "fifth_percentile": float(np.percentile(multipliers, 5)),
            "fraction_below_one": float(np.mean(multipliers < 1.0)),
        },
        "estimated_annual_volatility_pct": {
            "available_estimates": int(np.isfinite(estimated_volatility).sum()),
            "median": float(np.nanmedian(estimated_volatility) * 100.0),
            "ninety_fifth_percentile": float(np.nanpercentile(estimated_volatility, 95) * 100.0),
        },
    }
    if folds is not None:
        fold_values = np.asarray(folds)
        if fold_values.shape != values.shape:
            raise ValueError("fold IDs must match return count")
        details["folds"] = {
            str(fold): {
                "base": _metrics(values[fold_values == fold]),
                "risk_targeted": _metrics(managed[fold_values == fold]),
            }
            for fold in pd.unique(fold_values)
        }
    return details


def intraday_adverse_excursion_summary(
    positions_path: Path,
    bars_path: Path,
    *,
    session_dates: list[str],
    multipliers: np.ndarray,
    rule201_trigger_drop_pct: float | None = 10.0,
    market_dates: list[str] | None = None,
    position_lag_sessions: int = 0,
) -> dict:
    """Summarize weighted short high/open excursion before same-day close.

    Each selected short's individual high is treated as if all names reached
    their highs simultaneously. This is a conservative exposure stress, not a
    realized portfolio path or an intraday stop-fill simulation.
    """
    dates = [pd.Timestamp(value).date().isoformat() for value in session_dates]
    scale = np.asarray(multipliers, dtype=np.float64)
    if len(dates) != len(scale) or len(set(dates)) != len(dates):
        raise ValueError("session dates and multipliers must be aligned and unique")
    if not np.isfinite(scale).all() or (scale < 0).any():
        raise ValueError("multipliers must be finite and non-negative")
    if rule201_trigger_drop_pct is not None and rule201_trigger_drop_pct <= 0:
        raise ValueError("Rule 201 proxy threshold must be positive")
    if (not np.isfinite(position_lag_sessions) or int(position_lag_sessions) != position_lag_sessions
            or position_lag_sessions < 0):
        raise ValueError("position lag must be a non-negative integer")
    date_index = {date: index for index, date in enumerate(dates)}
    positions = pd.read_csv(positions_path, parse_dates=["fill_timestamp"])
    required = {"fill_timestamp", "symbol", "side", "weight"}
    missing_columns = required.difference(positions.columns)
    if missing_columns:
        raise ValueError(f"position log is missing columns: {sorted(missing_columns)}")
    if positions.empty or positions.side.ne("short").any():
        raise ValueError("position log must contain short-only selections")
    weights = pd.to_numeric(positions.weight, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights <= 0.0).any():
        raise ValueError("short position weights must be finite and positive")
    positions["date"] = positions.fill_timestamp.dt.strftime("%Y-%m-%d")
    positions["symbol"] = positions.symbol.astype(str).str.upper().str.replace(
        ".", "-", regex=False,
    )
    if positions.duplicated(["date", "symbol"]).any():
        raise ValueError("position log contains duplicate symbol/date rows")
    if not positions.date.isin(date_index).all():
        raise ValueError("position dates are not covered by the daily return series")
    if position_lag_sessions:
        shifted_dates = []
        keep_rows = []
        for row in positions.itertuples():
            target_index = date_index[row.date] + int(position_lag_sessions)
            if target_index < len(dates):
                shifted_dates.append(dates[target_index])
                keep_rows.append(row.Index)
        positions = positions.loc[keep_rows].copy()
        positions["date"] = shifted_dates

    if market_dates is None:
        market_dates = _market_session_dates(bars_path)
    market_date_index = {date: index for index, date in enumerate(market_dates)}
    needed = set()
    for row in positions.itertuples():
        needed.add(f"{row.date}|{row.symbol}")
        market_index = market_date_index.get(row.date, -1)
        if rule201_trigger_drop_pct is not None and market_index >= 2:
            needed.add(f"{market_dates[market_index - 1]}|{row.symbol}")
            needed.add(f"{market_dates[market_index - 2]}|{row.symbol}")
    prices: dict[str, tuple[float, float, float, float]] = {}
    loaded_keys: set[str] = set()
    for chunk in pd.read_csv(
        bars_path,
        usecols=["timestamp", "symbol", "open", "high", "low", "close"],
        dtype={"timestamp": "string", "symbol": "string"},
        chunksize=400_000,
    ):
        chunk = chunk.loc[valid_ohlcv_mask(chunk)]
        chunk["symbol"] = chunk.symbol.str.upper().str.replace(".", "-", regex=False)
        keys = chunk.timestamp.str.slice(0, 10) + "|" + chunk.symbol
        keep = keys.isin(needed)
        if keep.any():
            selected_keys = keys.loc[keep].astype(str)
            selected_key_set = set(selected_keys)
            if selected_keys.duplicated().any() or loaded_keys.intersection(selected_key_set):
                raise ValueError("bar input contains duplicate selected symbol/date rows")
            loaded_keys.update(selected_key_set)
            for key, row in zip(
                selected_keys.tolist(),
                chunk.loc[keep, ["open", "high", "low", "close"]].itertuples(
                    index=False, name=None,
                ),
            ):
                prices[str(key)] = tuple(float(value) for value in row)

    base_by_day = np.zeros(len(dates), dtype=np.float64)
    managed_by_day = np.zeros(len(dates), dtype=np.float64)
    rejected = missing_prices = missing_rule201_history = accepted = 0
    for row in positions.itertuples():
        index = date_index[row.date]
        current = prices.get(f"{row.date}|{row.symbol}")
        if current is None or not np.isfinite(current).all() or min(current) <= 0:
            missing_prices += 1
            continue
        market_index = market_date_index.get(row.date, -1)
        if rule201_trigger_drop_pct is not None and market_index >= 2:
            previous = prices.get(f"{market_dates[market_index - 1]}|{row.symbol}")
            before_previous = prices.get(f"{market_dates[market_index - 2]}|{row.symbol}")
            if (previous is None or before_previous is None
                    or not np.isfinite(previous).all()
                    or not np.isfinite(before_previous).all()
                    or before_previous[3] <= 0):
                missing_rule201_history += 1
            elif previous[2] <= before_previous[3] * (
                1.0 - float(rule201_trigger_drop_pct) / 100.0
            ):
                rejected += 1
                continue
        position_adverse = float(row.weight) * max(0.0, current[1] / current[0] - 1.0)
        base_by_day[index] += position_adverse
        managed_by_day[index] += position_adverse * scale[index]
        accepted += 1

    def distribution(values: np.ndarray) -> dict[str, float]:
        return {
            "median_pct": float(np.median(values) * 100.0),
            "p95_pct": float(np.percentile(values, 95) * 100.0),
            "p99_pct": float(np.percentile(values, 99) * 100.0),
            "maximum_pct": float(np.max(values) * 100.0),
        }

    return {
        "protocol": (
            "Sum of each accepted short's weight times max(0, high/open - 1) by day; "
            "per-name highs are treated as simultaneous. This is an upper stress proxy, "
            "not an observed portfolio path or a stop execution model."
        ),
        "rule201_trigger_drop_pct": rule201_trigger_drop_pct,
        "position_lag_sessions": int(position_lag_sessions),
        "position_rows": int(len(positions)),
        "accepted_positions": int(accepted),
        "rule201_proxy_rejected_positions": int(rejected),
        "missing_price_positions": int(missing_prices),
        "missing_rule201_history_positions": int(missing_rule201_history),
        "sessions": int(len(dates)),
        "base_size": distribution(base_by_day),
        "risk_targeted_size": distribution(managed_by_day),
    }


def parse_filters(parts: list[str]) -> dict[str, str]:
    filters = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(f"filter must use COLUMN=VALUE syntax: {part}")
        column, value = part.split("=", 1)
        column, value = column.strip(), value.strip()
        if not column:
            raise ValueError("filter column cannot be blank")
        filters[column] = value
    return filters


def _select_series(
    path: Path,
    filters: dict[str, str],
    *,
    date_column: str,
    return_column: str,
    fold_column: str,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {date_column, return_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"input CSV is missing columns: {sorted(missing)}")
    for column, raw_value in filters.items():
        if column not in frame.columns:
            raise ValueError(f"filter column does not exist: {column}")
        numeric = pd.to_numeric(frame[column], errors="coerce")
        try:
            wanted = float(raw_value)
        except ValueError:
            wanted = None
        if wanted is not None and numeric.notna().any():
            frame = frame.loc[np.isclose(numeric, wanted, rtol=0.0, atol=1e-10)]
        else:
            frame = frame.loc[frame[column].astype(str) == raw_value]
    frame = frame.copy()
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    frame = frame.sort_values(date_column, kind="mergesort")
    if frame.empty:
        raise ValueError("filters selected no daily returns")
    if frame[date_column].duplicated().any():
        raise ValueError("selected series contains duplicate session dates")
    returns = frame[return_column].to_numpy(dtype=np.float64)
    if len(returns) < 3 or not np.isfinite(returns).all():
        raise ValueError("selected series must contain at least three finite returns")
    if fold_column not in frame.columns:
        frame[fold_column] = 1
    if frame[fold_column].isna().any():
        raise ValueError("fold IDs cannot be missing")
    return frame


def _load_warmup(path: Path | None, *, date_column: str,
                 return_column: str, first_test_date: pd.Timestamp,
                 market_dates: list[str] | None = None) -> tuple[np.ndarray, dict | None]:
    if path is None:
        return np.empty(0, dtype=np.float64), None
    frame = pd.read_csv(path)
    if date_column not in frame.columns or return_column not in frame.columns:
        raise ValueError("warmup CSV must contain its configured date and return columns")
    frame[date_column] = pd.to_datetime(frame[date_column], errors="raise")
    frame = frame.sort_values(date_column, kind="mergesort")
    if frame[date_column].duplicated().any():
        raise ValueError("warmup series contains duplicate dates")
    if frame.empty or not (frame[date_column].max() < first_test_date):
        raise ValueError("all warmup dates must be strictly before the selected test series")
    if market_dates is not None:
        calendar = [pd.Timestamp(value).date().isoformat() for value in market_dates]
        warmup_dates = frame[date_column].dt.date.astype(str).tolist()
        first_test_key = pd.Timestamp(first_test_date).date().isoformat()
        try:
            first_test_index = calendar.index(first_test_key)
        except ValueError as error:
            raise ValueError("first test date is absent from the supplied market calendar") from error
        start_index = first_test_index - len(warmup_dates)
        if (start_index < 0
                or calendar[start_index:first_test_index] != warmup_dates):
            raise ValueError(
                "warmup dates must be a contiguous run of market sessions ending "
                "immediately before the first test session"
            )
    values = frame[return_column].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("warmup returns must be finite")
    return values, {
        "path": str(path),
        "sessions": int(len(values)),
        "start": str(frame[date_column].iloc[0].date()),
        "end": str(frame[date_column].iloc[-1].date()),
    }


def run(args: argparse.Namespace) -> dict:
    input_path = Path(args.daily_csv)
    filters = parse_filters(args.filter)
    selected = _select_series(
        input_path, filters,
        date_column=args.date_column,
        return_column=args.return_column,
        fold_column=args.fold_column,
    )
    returns = selected[args.return_column].to_numpy(dtype=np.float64)
    fold_ids = selected[args.fold_column].to_numpy()
    try:
        lag_value = float(filters.get("lag_sessions", "0"))
    except ValueError as error:
        raise ValueError("lag_sessions filter must be a non-negative integer") from error
    if not np.isfinite(lag_value) or lag_value < 0 or not lag_value.is_integer():
        raise ValueError("lag_sessions filter must be a non-negative integer")
    position_lag_sessions = int(lag_value)
    market_dates = _market_session_dates(Path(args.bars)) if args.bars else None
    warmup_returns, warmup_manifest = _load_warmup(
        Path(args.warmup_daily_csv) if args.warmup_daily_csv else None,
        date_column=args.warmup_date_column,
        return_column=args.warmup_return_column,
        first_test_date=selected[args.date_column].iloc[0],
        market_dates=market_dates,
    )
    base_metrics = _metrics(returns)
    intraday_adverse = None
    variants = []
    daily_columns = {
        args.date_column: selected[args.date_column].dt.date.astype(str).to_numpy(),
        args.fold_column: fold_ids,
        "base_return": returns,
    }
    for lookback in args.lookback_days:
        for target in args.target_annual_volatility:
            result = evaluate_risk_target(
                returns, lookback_days=lookback,
                target_annual_volatility=target, folds=fold_ids,
                warmup_returns=warmup_returns,
            )
            multipliers, estimated_volatility = lagged_volatility_multipliers(
                returns, lookback_days=lookback,
                target_annual_volatility=target,
                warmup_returns=warmup_returns,
            )
            name = f"vol{target * 100:g}pct_lb{lookback}"
            daily_columns[f"{name}_multiplier"] = multipliers
            daily_columns[f"{name}_estimated_vol_pct"] = estimated_volatility * 100.0
            daily_columns[f"{name}_return"] = returns * multipliers
            if (args.positions_csv and args.bars and args.adverse_variant == name):
                intraday_adverse = intraday_adverse_excursion_summary(
                    Path(args.positions_csv), Path(args.bars),
                    session_dates=selected[args.date_column].dt.date.astype(str).tolist(),
                    multipliers=multipliers,
                    rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
                    market_dates=market_dates,
                    position_lag_sessions=position_lag_sessions,
                )
            variants.append({"variant": name, **result})
    if args.positions_csv and intraday_adverse is None:
        raise ValueError(f"adverse variant is not in the requested grid: {args.adverse_variant}")
    output = {
        "protocol": (
            "Causal portfolio scaling from prior-window realized volatility. At session t, the multiplier "
            "uses only the previous lookback completed daily returns; exposure never exceeds the frozen "
            "base position size. The multiplier scales gross PnL, transaction cost, and borrow linearly."
        ),
        "input_daily_csv": str(input_path),
        "input_manifest": {
            "daily_returns": _file_manifest(input_path),
            "warmup_daily_returns": _file_manifest(
                Path(args.warmup_daily_csv) if args.warmup_daily_csv else None
            ),
            "positions": _file_manifest(Path(args.positions_csv) if args.positions_csv else None),
            "bars": _file_manifest(Path(args.bars) if args.bars else None),
        },
        "filters": filters,
        "date_column": args.date_column,
        "return_column": args.return_column,
        "fold_column": args.fold_column,
        "warmup": warmup_manifest,
        "sessions": int(len(returns)),
        "start": str(selected[args.date_column].iloc[0].date()),
        "end": str(selected[args.date_column].iloc[-1].date()),
        "base_metrics": base_metrics,
        "variants": variants,
        "intraday_adverse_excursion": intraday_adverse,
        "limitations": [
            "daily return sizing does not cap intraday adverse excursion or short-squeeze margin needs",
            "size-dependent spread and market impact are not modeled; all existing returns scale linearly",
            "the source market history and base rule were reused in previous strategy research",
            "this is a historical risk-sizing diagnostic, not evidence of prospective performance",
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    pd.DataFrame(daily_columns).to_csv(
        output_path.with_name(output_path.stem + "_daily.csv"), index=False,
    )
    print(json.dumps({
        "output": str(output_path),
        "base": base_metrics,
        "variants": [
            {"variant": item["variant"], "risk_targeted": item["risk_targeted"],
             "multiplier": item["multiplier"]}
            for item in variants
        ],
    }, indent=2))
    return output


def _parse_csv_list(value: str, cast) -> list:
    return [cast(part.strip()) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-csv", required=True)
    parser.add_argument("--filter", action="append", default=[],
                        help="optional COLUMN=VALUE row filter; may be repeated")
    parser.add_argument("--date-column", default="date")
    parser.add_argument("--return-column", default="daily_return")
    parser.add_argument("--fold-column", default="fold")
    parser.add_argument("--warmup-daily-csv", default=None)
    parser.add_argument("--warmup-date-column", default="timestamp")
    parser.add_argument("--warmup-return-column", default="daily_return")
    parser.add_argument("--lookback-days", default="20,63")
    parser.add_argument("--target-annual-volatility", default="0.20,0.25,0.30,0.35")
    parser.add_argument("--positions-csv", default=None)
    parser.add_argument("--bars", default=None)
    parser.add_argument("--adverse-variant", default="vol25pct_lb20")
    parser.add_argument("--rule201-trigger-drop-pct", type=float, default=10.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        args.lookback_days = _parse_csv_list(args.lookback_days, int)
        args.target_annual_volatility = _parse_csv_list(args.target_annual_volatility, float)
        parse_filters(args.filter)
    except ValueError as error:
        parser.error(str(error))
    if not args.lookback_days or min(args.lookback_days) < 2:
        parser.error("lookback days must be at least two")
    if not args.target_annual_volatility or min(args.target_annual_volatility) <= 0:
        parser.error("target annual volatilities must be positive")
    if bool(args.positions_csv) != bool(args.bars):
        parser.error("positions-csv and bars must be supplied together")
    if args.positions_csv and args.rule201_trigger_drop_pct <= 0:
        parser.error("Rule 201 trigger drop must be positive")
    run(args)


if __name__ == "__main__":
    main()

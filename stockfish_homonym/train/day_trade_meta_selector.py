"""Select among saved daily policies using only trailing prior-session Sharpe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import valid_ohlcv_mask


def _read_candidate(config: dict[str, Any], root: Path, include_test: bool) -> pd.DataFrame:
    parts = ["train", "validation"] + (["test"] if include_test else [])
    frames = []
    for part in parts:
        value = config.get(part)
        if not value:
            raise ValueError(f"Candidate is missing the {part!r} daily file")
        path = Path(value)
        if not path.is_absolute() and not path.exists():
            path = root / path
        frame = pd.read_csv(path, parse_dates=["session"])
        required = {"session", "daily_return", "turnover"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True).sort_values("session")
    if combined.session.duplicated().any():
        raise ValueError("Candidate daily files contain duplicate sessions")
    if not np.isfinite(combined.daily_return.to_numpy(dtype=float)).all():
        raise ValueError("Candidate returns must be finite")
    if not np.isfinite(combined.turnover.to_numpy(dtype=float)).all():
        raise ValueError("Candidate turnover must be finite")
    return combined.set_index("session")


def load_candidate_panels(config_path: Path, *, include_test: bool,
                          fee_bps: float | None) -> tuple[pd.DataFrame, pd.DataFrame,
                                                         dict[str, pd.Series], float]:
    """Load candidate return/turnover panels and optionally change fee rate."""
    config = json.loads(config_path.read_text())
    candidates = config.get("candidates", {})
    if len(candidates) < 2:
        raise ValueError("At least two named candidate policies are required")
    root = config_path.resolve().parent
    returns, turnovers, positions = {}, {}, {}
    for name, candidate_config in candidates.items():
        frame = _read_candidate(candidate_config, root, include_test)
        returns[name] = frame.daily_return.astype(float)
        turnovers[name] = frame.turnover.astype(float)
        if "positions_json" in frame:
            positions[name] = frame.positions_json.astype(str)
    if "base_fee_bps_per_side" not in config:
        raise ValueError("Candidate config must declare base_fee_bps_per_side")
    return_panel = pd.DataFrame(returns).sort_index()
    turnover_panel = pd.DataFrame(turnovers).reindex(return_panel.index)
    if return_panel.isna().any().any() or turnover_panel.isna().any().any():
        raise ValueError("All candidate files must contain the same session index")
    base_fee = float(config["base_fee_bps_per_side"])
    requested_fee = base_fee if fee_bps is None else float(fee_bps)
    if requested_fee < 0 or not np.isfinite(requested_fee):
        raise ValueError("fee_bps must be finite and non-negative")
    if requested_fee != base_fee:
        return_panel = return_panel - turnover_panel * ((requested_fee - base_fee) / 10_000.0)
    return return_panel, turnover_panel, positions, base_fee


def _position_weights(value: Any) -> dict[str, float]:
    if value is None or pd.isna(value) or str(value).strip() in {"", "nan", "{}"}:
        return {}
    raw = json.loads(str(value)) if isinstance(value, str) else value
    if not isinstance(raw, dict):
        raise ValueError("positions_json must contain an object of symbol weights")
    weights: dict[str, float] = {}
    for raw_symbol, raw_weight in raw.items():
        symbol = str(raw_symbol).strip().upper().replace(".", "-")
        if not symbol or symbol in weights:
            raise ValueError("positions_json contains blank or duplicate normalized symbols")
        weights[symbol] = float(raw_weight)
    if any(not np.isfinite(weight) or weight < 0.0 for weight in weights.values()):
        raise ValueError("position weights must be finite and non-negative")
    return weights


def _position_orders(index: pd.DatetimeIndex,
                     positions: dict[str, pd.Series], lag_sessions: int,
                     excluded_symbols: set[str] | None = None
                     ) -> tuple[dict[str, dict[pd.Timestamp, dict[str, float]]],
                                dict[str, pd.Series], set[str]]:
    if lag_sessions < 0:
        raise ValueError("lag_sessions must be non-negative")
    orders: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
    shifted: dict[str, pd.Series] = {}
    required: set[str] = set()
    excluded = excluded_symbols or set()
    for name, position_series in positions.items():
        aligned = position_series.reindex(index).fillna("{}")
        shift_values = aligned.shift(lag_sessions, fill_value="{}")
        shifted[name] = shift_values
        orders[name] = {}
        for date, value in zip(index, shift_values):
            weights = {symbol: weight for symbol, weight in _position_weights(value).items()
                       if symbol not in excluded}
            date_key = pd.Timestamp(date).strftime("%Y-%m-%d")
            orders[name][pd.Timestamp(date)] = weights
            required.update(f"{date_key}|{symbol}" for symbol in weights)
        shifted[name] = pd.Series(
            [json.dumps(orders[name][pd.Timestamp(date)], sort_keys=True) for date in index],
            index=index,
        )
    return orders, shifted, required


def _load_required_prices(bars_path: Path, required: set[str]) -> dict[str, tuple[float, float]]:
    """Read only open/close rows needed by the saved candidate positions."""
    if not required:
        return {}
    prices: dict[str, tuple[float, float]] = {}
    columns = ["timestamp", "symbol", "open", "high", "low", "close"]
    loaded_keys: set[str] = set()
    for chunk in pd.read_csv(
        bars_path, usecols=columns, chunksize=400_000,
        dtype={"timestamp": "string", "symbol": "string"},
    ):
        chunk = chunk.loc[valid_ohlcv_mask(chunk)]
        chunk["symbol"] = chunk.symbol.str.upper().str.replace(".", "-", regex=False)
        keys = chunk["timestamp"].str.slice(0, 10) + "|" + chunk["symbol"]
        keep = keys.isin(required)
        if not keep.any():
            continue
        selected_keys = keys.loc[keep].astype(str)
        selected_key_set = set(selected_keys)
        if selected_keys.duplicated().any() or loaded_keys.intersection(selected_key_set):
            raise ValueError("bar input contains duplicate selected symbol/date rows")
        loaded_keys.update(selected_key_set)
        selected = chunk.loc[keep, ["open", "close"]].copy()
        selected["key"] = selected_keys.to_numpy()
        for row in selected.itertuples(index=False):
            prices[str(row.key)] = (float(row.open), float(row.close))
    return prices


def replay_candidate_positions(returns: pd.DataFrame, positions: dict[str, pd.Series],
                               prices: dict[str, tuple[float, float]], *,
                               fee_bps: float, lag_sessions: int,
                               excluded_symbols: set[str] | None = None
                               ) -> tuple[pd.DataFrame, pd.DataFrame,
                                          dict[str, pd.Series], int]:
    """Replay saved prior-close positions at current open/close prices."""
    if not positions:
        raise ValueError("Position-based latency replay requires positions_json inputs")
    if fee_bps < 0 or not np.isfinite(fee_bps):
        raise ValueError("fee_bps must be finite and non-negative")
    orders, shifted, required = _position_orders(
        pd.DatetimeIndex(returns.index), positions, lag_sessions, excluded_symbols,
    )
    del required
    fee_rate = float(fee_bps) / 10_000.0
    replay_returns, replay_turnovers = {}, {}
    missing = 0
    for name in returns.columns:
        daily_return, turnover = [], []
        for date in pd.DatetimeIndex(returns.index):
            date_key = date.strftime("%Y-%m-%d")
            entry_notional = 0.0
            gross_close_value = 0.0
            for symbol, weight in orders[name][pd.Timestamp(date)].items():
                price = prices.get(f"{date_key}|{symbol}")
                if price is None or not np.isfinite(price).all() or min(price) <= 0.0:
                    missing += 1
                    continue
                open_price, close_price = price
                entry_notional += weight
                gross_close_value += weight * close_price / open_price
            turnover_value = entry_notional + gross_close_value
            daily_return.append(
                gross_close_value - entry_notional - fee_rate * turnover_value
            )
            turnover.append(turnover_value)
        replay_returns[name] = daily_return
        replay_turnovers[name] = turnover
    return (
        pd.DataFrame(replay_returns, index=returns.index),
        pd.DataFrame(replay_turnovers, index=returns.index), shifted, missing,
    )


def select_meta_policy(returns: pd.DataFrame, turnovers: pd.DataFrame,
                       positions: dict[str, pd.Series], *, window: int,
                       threshold: float) -> pd.DataFrame:
    """Choose the best trailing Sharpe using observations strictly before each session."""
    if window < 2 or not np.isfinite(threshold):
        raise ValueError("window must be at least 2 and threshold must be finite")
    prior = returns.shift(1)
    means = prior.rolling(window, min_periods=window).mean()
    stds = prior.rolling(window, min_periods=window).std(ddof=1)
    scores = (means / stds * np.sqrt(252.0)).where(stds > 0.0)
    score_values = scores.to_numpy(dtype=np.float64)
    return_values = returns.to_numpy(dtype=np.float64)
    turnover_values = turnovers.to_numpy(dtype=np.float64)
    names = np.asarray(returns.columns, dtype=object)
    selected_name = np.full(len(returns), "CASH", dtype=object)
    selected_return = np.zeros(len(returns), dtype=np.float64)
    selected_turnover = np.zeros(len(returns), dtype=np.float64)
    selected_score = np.full(len(returns), np.nan, dtype=np.float64)
    selected_positions = np.full(len(returns), "{}", dtype=object)
    for row, row_scores in enumerate(score_values):
        finite = np.isfinite(row_scores)
        if not finite.any():
            continue
        candidate_idx = int(np.where(finite, row_scores, -np.inf).argmax())
        best = float(row_scores[candidate_idx])
        selected_score[row] = best
        if best <= threshold:
            continue
        name = str(names[candidate_idx])
        selected_name[row] = name
        selected_return[row] = return_values[row, candidate_idx]
        selected_turnover[row] = turnover_values[row, candidate_idx]
        if name in positions:
            selected_positions[row] = positions[name].iloc[row]
    return pd.DataFrame({
        "selected_candidate": selected_name,
        "daily_return": selected_return,
        "turnover": selected_turnover,
        "trailing_sharpe": selected_score,
        "positions_json": selected_positions,
    }, index=returns.index)


def _metrics(values: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {"sessions": int(len(x)), "sharpe": 0.0, "total_return_pct": 0.0,
                "annual_volatility_pct": 0.0, "max_drawdown_pct": 0.0}
    sigma = float(np.std(x, ddof=1))
    wealth = np.cumprod(1.0 + x)
    peaks = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    return {
        "sessions": int(len(x)),
        "sharpe": float(np.mean(x) / sigma * np.sqrt(252.0)) if sigma > 0 else 0.0,
        "total_return_pct": float((wealth[-1] - 1.0) * 100.0),
        "annual_volatility_pct": float(sigma * np.sqrt(252.0) * 100.0),
        "max_drawdown_pct": float(np.min(wealth / peaks - 1.0) * 100.0),
    }


def _stress_metrics(values: np.ndarray) -> dict[str, Any]:
    x = np.asarray(values, dtype=np.float64)
    result: dict[str, Any] = _metrics(x)
    rng = np.random.default_rng(20261224)
    block = 5
    estimates = np.empty(2_000, dtype=np.float64)
    for i in range(len(estimates)):
        starts = rng.integers(0, len(x), size=int(np.ceil(len(x) / block)))
        idx = ((starts[:, None] + np.arange(block)[None, :]) % len(x)).reshape(-1)[:len(x)]
        sample = x[idx]
        sigma = float(np.std(sample, ddof=1))
        estimates[i] = float(np.mean(sample) / sigma * np.sqrt(252.0)) if sigma > 0 else 0.0
    result["sharpe_block_bootstrap_5session_95pct"] = [
        float(v) for v in np.percentile(estimates, [2.5, 97.5])
    ]
    if len(x) >= 63:
        rolling = pd.Series(x).rolling(63).apply(
            lambda a: float(a.mean() / a.std(ddof=1) * np.sqrt(252.0))
            if a.std(ddof=1) > 0 else 0.0, raw=True,
        ).dropna().to_numpy()
        result["rolling_63session_sharpe"] = {
            "windows": int(len(rolling)), "median": float(np.median(rolling)),
            "minimum": float(np.min(rolling)),
            "fraction_at_or_above_1_5": float(np.mean(rolling >= 1.5)),
        }
        positive = x[x > 0.0]
        top = np.sort(positive)[-5:]
        result["positive_session_concentration"] = {
            "top_5_positive_sessions_sum_pct": float(top.sum() * 100.0),
            "sharpe_after_dropping_top_5_positive_sessions": _metrics(
                np.delete(x, np.argsort(x)[-5:])
            )["sharpe"],
        }
    return result


def run(config_path: Path, *, output: Path, fee_bps: float | None,
        windows: list[int], thresholds: list[float], validation_start: str,
        test_start: str, evaluate_test: bool, bars_path: Path | None,
        lag_sessions: int, exclude_symbols_file: Path | None) -> dict[str, Any]:
    returns, turnovers, positions, base_fee = load_candidate_panels(
        config_path, include_test=evaluate_test, fee_bps=fee_bps,
    )
    evaluated_fee = base_fee if fee_bps is None else float(fee_bps)
    excluded_symbols: set[str] = set()
    if exclude_symbols_file is not None:
        if bars_path is None:
            raise ValueError("--bars is required when excluding saved position symbols")
        if exclude_symbols_file.suffix.lower() == ".csv":
            actions = pd.read_csv(exclude_symbols_file)
            symbol_column = "symbol" if "symbol" in actions.columns else actions.columns[0]
            excluded_symbols = set(
                actions[symbol_column].astype(str).str.strip().str.upper()
                .str.replace(".", "-", regex=False)
            )
        else:
            excluded_symbols = {
                line.strip().upper().replace(".", "-")
                for line in exclude_symbols_file.read_text().splitlines()
                if line.strip()
            }
    if lag_sessions and bars_path is None:
        raise ValueError("--bars is required when --lag-sessions is non-zero")
    missing_position_prices = 0
    if bars_path is not None:
        if not positions:
            raise ValueError("--bars replay requires positions_json in candidate daily files")
        _, _, required = _position_orders(
            pd.DatetimeIndex(returns.index), positions, lag_sessions, excluded_symbols,
        )
        prices = _load_required_prices(bars_path, required)
        returns, turnovers, positions, missing_position_prices = replay_candidate_positions(
            returns, positions, prices, fee_bps=evaluated_fee,
            lag_sessions=lag_sessions, excluded_symbols=excluded_symbols,
        )
    validation_date = pd.Timestamp(validation_start)
    test_date = pd.Timestamp(test_start)
    if not validation_date < test_date:
        raise ValueError("validation_start must precede test_start")
    grid = []
    selected_by_key = {}
    for window in windows:
        for threshold in thresholds:
            selected = select_meta_policy(
                returns, turnovers, positions, window=window, threshold=threshold,
            )
            train = selected.loc[selected.index < validation_date, "daily_return"].to_numpy()
            valid = selected.loc[(selected.index >= validation_date)
                                 & (selected.index < test_date), "daily_return"].to_numpy()
            row = {"window": window, "threshold": threshold,
                   "train": _metrics(train), "validation": _metrics(valid)}
            grid.append(row)
            selected_by_key[(window, threshold)] = selected
    winner = max(grid, key=lambda row: row["validation"]["sharpe"])
    key = (winner["window"], winner["threshold"])
    chosen = selected_by_key[key]
    summary = {
        "protocol": "daily policy chosen from trailing candidate Sharpe through the prior session",
        "candidate_config": str(config_path), "source_fee_bps_per_side": base_fee,
        "evaluated_fee_bps_per_side": base_fee if fee_bps is None else fee_bps,
        "execution_lag_sessions": int(lag_sessions),
        "excluded_symbols_file": (str(exclude_symbols_file)
                                  if exclude_symbols_file else None),
        "excluded_symbol_count": int(len(excluded_symbols)),
        "missing_position_prices": int(missing_position_prices),
        "validation_start": validation_date.date().isoformat(),
        "test_start": test_date.date().isoformat(), "validation_selection": winner,
        "grid": grid, "test_evaluated_after_validation_selection": evaluate_test,
    }
    if evaluate_test:
        test_values = chosen.loc[chosen.index >= test_date, "daily_return"].to_numpy()
        summary["selected_test_stress_metrics"] = _stress_metrics(test_values)
    output.parent.mkdir(parents=True, exist_ok=True)
    chosen.to_csv(output.with_name(output.stem + "_daily.csv"), index_label="session")
    output.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def _csv_ints(value: str) -> list[int]:
    result = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not result or min(result) < 2:
        raise argparse.ArgumentTypeError("provide comma-separated windows >= 2")
    return result


def _csv_floats(value: str) -> list[float]:
    result = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not result or not np.isfinite(result).all():
        raise argparse.ArgumentTypeError("provide finite comma-separated thresholds")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates-json", type=Path, required=True,
                        help="candidate daily files grouped by train/validation/test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fee-bps", type=float,
                        help="Reprice candidate returns at this one-way fee; defaults to source fee")
    parser.add_argument("--bars", type=Path,
                        help="Daily OHLC CSV for exact position-based fee and latency replay")
    parser.add_argument("--lag-sessions", type=int, default=0,
                        help="Additional completed sessions between signal and fill")
    parser.add_argument("--exclude-symbols-file", type=Path,
                        help="CSV with a symbol column or newline text list removed from every saved basket")
    parser.add_argument("--windows", type=_csv_ints, default=[20, 42, 63, 126])
    parser.add_argument("--thresholds", type=_csv_floats, default=[-0.5, 0.0, 0.5, 1.0, 1.5])
    parser.add_argument("--validation-start", default="2024-12-25")
    parser.add_argument("--test-start", default="2025-12-26")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Evaluate the validation-selected setting on the held-out period")
    args = parser.parse_args()
    result = run(args.candidates_json, output=args.output, fee_bps=args.fee_bps,
                 windows=args.windows, thresholds=args.thresholds,
                 validation_start=args.validation_start, test_start=args.test_start,
                 evaluate_test=args.evaluate_test, bars_path=args.bars,
                 lag_sessions=args.lag_sessions,
                 exclude_symbols_file=args.exclude_symbols_file)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

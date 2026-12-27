"""Replay Stockfish RL target weights against historical dollar-ADV capacity."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import valid_ohlcv_mask


def read_actions(results_dir: Path, seeds: list[int]) -> tuple[dict[int, list[dict]], set[str]]:
    actions: dict[int, list[dict]] = {}
    symbols: set[str] = set()
    for seed in seeds:
        path = results_dir / f"rl_common_seed{seed}" / "test_intraday_actions.csv.gz"
        rows = []
        with gzip.open(path, "rt", newline="") as handle:
            for row in csv.DictReader(handle):
                raw_weights = json.loads(row["target_weights_json"])
                if not isinstance(raw_weights, dict):
                    raise ValueError("Action target weights must be a symbol-to-weight object")
                row["weights"] = {}
                for raw_symbol, raw_weight in raw_weights.items():
                    symbol = str(raw_symbol).upper().replace(".", "-")
                    weight = float(raw_weight)
                    if not np.isfinite(weight):
                        raise ValueError(f"Action weight for {symbol} must be finite")
                    if symbol in row["weights"]:
                        raise ValueError(
                            f"Action row has duplicate normalized symbol {symbol}"
                        )
                    row["weights"][symbol] = weight
                rows.append(row)
                symbols.update(row["weights"])
        if not rows:
            raise ValueError(f"No action rows in {path}")
        actions[seed] = rows
    return actions, symbols


def read_adv(bars: Path, symbols: set[str], chunksize: int) -> pd.Series:
    """Calculate 20-session mean adjusted close*volume for requested symbols."""
    symbols = {str(symbol).upper().replace(".", "-") for symbol in symbols}
    pieces = []
    market_dates: set[str] = set()
    for chunk in pd.read_csv(
        bars,
        usecols=["timestamp", "symbol", "open", "high", "low", "close", "volume"],
        chunksize=chunksize,
    ):
        timestamps = pd.to_datetime(chunk.timestamp, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("bar input contains invalid timestamps")
        market_dates.update(timestamps.dt.strftime("%Y-%m-%d").unique().tolist())
        chunk["symbol"] = chunk["symbol"].astype(str).str.upper().str.replace(
            ".", "-", regex=False,
        )
        chunk = chunk.loc[chunk.symbol.isin(symbols)]
        if chunk.empty:
            continue
        chunk = chunk.loc[valid_ohlcv_mask(chunk)].copy()
        if chunk.empty:
            continue
        chunk["date"] = timestamps.loc[chunk.index].dt.strftime("%Y-%m-%d")
        chunk["dollar_volume"] = chunk.close * chunk.volume
        pieces.append(chunk[["date", "symbol", "dollar_volume"]])
    if not pieces:
        raise ValueError("No selected-symbol bars found in input data")
    frame = pd.concat(pieces, ignore_index=True).sort_values(["symbol", "date"])
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate symbol/date rows prevent an unambiguous ADV calculation")
    dates = sorted(market_dates)
    symbols = sorted(symbols)
    dollar_volume = frame.pivot(index="date", columns="symbol", values="dollar_volume").reindex(
        index=dates, columns=symbols,
    )
    adv20 = dollar_volume.rolling(20, min_periods=20).mean()
    index = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.Series(adv20.to_numpy().reshape(-1), index=index, name="adv20")


def summarize_participation(ratios: np.ndarray) -> dict:
    return {
        "order_adv_participation_pct_p50": float(np.quantile(ratios, 0.50) * 100),
        "order_adv_participation_pct_p95": float(np.quantile(ratios, 0.95) * 100),
        "order_adv_participation_pct_p99": float(np.quantile(ratios, 0.99) * 100),
        "order_adv_participation_pct_max": float(np.max(ratios) * 100),
        "orders_over_1pct_adv": int(np.sum(ratios > 0.01)),
        "orders_over_5pct_adv": int(np.sum(ratios > 0.05)),
        "orders_over_10pct_adv": int(np.sum(ratios > 0.10)),
        "fraction_orders_over_5pct_adv": float(np.mean(ratios > 0.05)),
    }


def build_report(
    actions: dict[int, list[dict]], adv: pd.Series, capital_levels: list[int]
) -> dict:
    report = {
        "data": "Yahoo auto-adjusted daily OHLCV; 20-session mean close*volume ADV, lagged to decision-date close",
        "order_size": "starting capital * prior-session strategy equity * absolute target weight; each target short entry leg; no intraday exit/impact/borrow/locate model",
        "target_symbols": len({symbol for rows in actions.values() for row in rows for symbol in row["weights"]}),
        "sessions_per_seed": len(next(iter(actions.values()))),
        "seeds": {},
        "pooled_across_seeds": {},
    }
    pooled = []
    for seed, rows in actions.items():
        equity_before = 1.0
        observations = []
        missing = []
        ruin_date = None
        post_ruin_orders_ignored = 0
        ending_equity = 1.0
        valid_sessions = 0
        for row_index, row in enumerate(rows):
            valid_sessions += 1
            for symbol, weight in row["weights"].items():
                value = adv.get((row["decision_date"], symbol), np.nan)
                if pd.isna(value) or value <= 0:
                    missing.append((row["decision_date"], symbol))
                    continue
                observations.append((abs(float(weight)), float(value), equity_before))
            equity_before = float(row["equity"])
            ending_equity = equity_before
            if equity_before <= 1e-10 or float(row["daily_return"]) <= -1.0 + 1e-10:
                ruin_date = row["date"]
                post_ruin_orders_ignored = sum(len(item["weights"]) for item in rows[row_index + 1:])
                break
        seed_report = {
            "valid_sessions": valid_sessions,
            "valid_order_observations": len(observations),
            "missing_adv_observations": len(missing),
            "ending_equity_multiple": ending_equity,
            "ruin_event_date": ruin_date,
            "post_ruin_orders_ignored": post_ruin_orders_ignored,
            "capital_scenarios": {},
        }
        for capital in capital_levels:
            ratios = np.array([capital * weight * equity / dollar_adv
                               for weight, dollar_adv, equity in observations])
            seed_report["capital_scenarios"][str(capital)] = summarize_participation(ratios)
        report["seeds"][str(seed)] = seed_report
        pooled.extend(observations)
    for capital in capital_levels:
        ratios = np.array([capital * weight * equity / dollar_adv
                           for weight, dollar_adv, equity in pooled])
        report["pooled_across_seeds"][str(capital)] = summarize_participation(ratios)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", type=Path, default=Path("data/intraday_sp500_nasdaq_listed_daytrade_5y.csv"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/daytrade_sp500_nasdaq_listed_5y"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[70, 71, 72])
    parser.add_argument("--capital", type=int, nargs="+", default=[100_000, 250_000, 500_000, 999_000])
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--output", type=Path, default=Path("results/daytrade_sp500_nasdaq_listed_5y/rl_common_seed_capacity.json"))
    args = parser.parse_args()
    actions, symbols = read_actions(args.results_dir, args.seeds)
    adv = read_adv(args.bars, symbols, args.chunksize)
    report = build_report(actions, adv, args.capital)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

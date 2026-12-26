"""Replay AMAGO target weights against historical dollar-ADV capacity."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_actions(results_dir: Path, seeds: list[int]) -> tuple[dict[int, list[dict]], set[str]]:
    actions: dict[int, list[dict]] = {}
    symbols: set[str] = set()
    for seed in seeds:
        path = results_dir / f"amago_common_seed{seed}" / "test_intraday_actions.csv.gz"
        rows = []
        with gzip.open(path, "rt", newline="") as handle:
            for row in csv.DictReader(handle):
                row["weights"] = json.loads(row["target_weights_json"])
                rows.append(row)
                symbols.update(row["weights"])
        if not rows:
            raise ValueError(f"No action rows in {path}")
        actions[seed] = rows
    return actions, symbols


def read_adv(bars: Path, symbols: set[str], chunksize: int) -> pd.Series:
    """Calculate 20-session mean adjusted close*volume for requested symbols."""
    pieces = []
    for chunk in pd.read_csv(
        bars, usecols=["timestamp", "symbol", "close", "volume"], chunksize=chunksize
    ):
        chunk["symbol"] = chunk["symbol"].astype(str).str.upper()
        chunk = chunk.loc[chunk.symbol.isin(symbols)]
        if chunk.empty:
            continue
        chunk["date"] = pd.to_datetime(chunk.timestamp).dt.strftime("%Y-%m-%d")
        chunk["dollar_volume"] = chunk.close * chunk.volume
        pieces.append(chunk[["date", "symbol", "dollar_volume"]])
    if not pieces:
        raise ValueError("No selected-symbol bars found in input data")
    frame = pd.concat(pieces, ignore_index=True).sort_values(["symbol", "date"])
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate symbol/date rows prevent an unambiguous ADV calculation")
    frame["adv20"] = frame.groupby("symbol", sort=False).dollar_volume.transform(
        lambda values: values.rolling(20, min_periods=20).mean()
    )
    return frame.set_index(["date", "symbol"]).adv20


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
    parser.add_argument("--output", type=Path, default=Path("results/daytrade_sp500_nasdaq_listed_5y/amago_common_seed_capacity.json"))
    args = parser.parse_args()
    actions, symbols = read_actions(args.results_dir, args.seeds)
    adv = read_adv(args.bars, symbols, args.chunksize)
    report = build_report(actions, adv, args.capital)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Replay frozen daily positions with whole-share account sizing.

The strategy and positions stay fixed. The only change is that each session's
target dollar allocations are floored to whole shares at that session's open,
then fees, short borrow, PnL, and the next session's account equity use the
resulting filled notional.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.train.frozen_position_cost_stress import _metrics
from stockfish_homonym.train.paper_risk import one_x_gross_limit


POSITION_COLUMNS = {"fill_timestamp", "symbol", "side", "weight", "open", "close"}


def _read_inputs(positions_path: Path, daily_path: Path, *,
                 daily_return_column: str = "daily_return") -> tuple[pd.DataFrame, pd.DataFrame]:
    positions = pd.read_csv(positions_path, parse_dates=["fill_timestamp"])
    missing = POSITION_COLUMNS.difference(positions.columns)
    if missing:
        raise ValueError(f"position log is missing columns: {sorted(missing)}")
    if positions.empty:
        raise ValueError("position log is empty")
    positions["fill_timestamp"] = positions.fill_timestamp.dt.normalize()
    positions["symbol"] = positions.symbol.astype(str).str.strip().str.upper().str.replace(
        ".", "-", regex=False,
    )
    positions["side"] = positions.side.astype(str).str.strip().str.lower()
    if positions.symbol.eq("").any() or not positions.side.isin({"long", "short"}).all():
        raise ValueError("positions must have nonblank symbols and long/short sides")
    if positions.duplicated(["fill_timestamp", "symbol"]).any():
        raise ValueError("position log has duplicate symbol/session rows")
    for column in ("weight", "open", "close"):
        positions[column] = pd.to_numeric(positions[column], errors="coerce")
    numeric = positions[["weight", "open", "close"]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or (positions.weight <= 0).any():
        raise ValueError("weights and prices must be finite, and weights must be positive")
    if (positions[["open", "close"]] <= 0).any().any():
        raise ValueError("open and close prices must be positive")

    daily = pd.read_csv(daily_path, parse_dates=["timestamp"])
    if not {"timestamp", daily_return_column}.issubset(daily.columns):
        raise ValueError(
            f"daily reference needs timestamp and {daily_return_column} columns"
        )
    daily["timestamp"] = daily.timestamp.dt.normalize()
    daily["daily_return"] = pd.to_numeric(daily[daily_return_column], errors="coerce")
    if (len(daily) < 2 or daily.timestamp.duplicated().any()
            or not daily.timestamp.is_monotonic_increasing
            or not np.isfinite(daily.daily_return.to_numpy(dtype=np.float64)).all()):
        raise ValueError("daily reference dates and returns must be unique, ordered, and finite")
    dates = pd.DatetimeIndex(daily.timestamp)
    if not positions.fill_timestamp.isin(dates).all():
        raise ValueError("position dates are not covered by the daily reference")

    positions["close_ratio"] = (
        positions.close.to_numpy(dtype=np.float64) / positions.open.to_numpy(dtype=np.float64)
    )
    return positions, daily


def _continuous_returns(positions: pd.DataFrame, dates: pd.DatetimeIndex,
                        *, fee_bps_per_side: float, borrow_apr: float) -> np.ndarray:
    fee_rate = fee_bps_per_side / 10_000.0
    short = positions.side.eq("short").to_numpy()
    weight = positions.weight.to_numpy(dtype=np.float64)
    ratio = positions.close_ratio.to_numpy(dtype=np.float64)
    contribution = (
        weight * np.where(short, 1.0 - ratio, ratio - 1.0)
        - fee_rate * weight * (1.0 + ratio)
        - (borrow_apr / 252.0) * weight * short
    )
    frame = pd.DataFrame({"date": positions.fill_timestamp, "return": contribution})
    grouped = frame.groupby("date")["return"].sum()
    return grouped.reindex(dates, fill_value=0.0).to_numpy(dtype=np.float64)


def _simulate_capital(positions: pd.DataFrame, dates: pd.DatetimeIndex, *,
                      starting_capital: float, fee_bps_per_side: float,
                      borrow_apr: float,
                      max_gross_entry_notional_usd: float | None = None
                      ) -> tuple[np.ndarray, list[dict], dict]:
    fee_rate = fee_bps_per_side / 10_000.0
    borrow_daily = borrow_apr / 252.0
    groups = {date: group for date, group in positions.groupby("fill_timestamp", sort=False)}
    equity_multiple = 1.0
    returns: list[float] = []
    daily_rows: list[dict] = []
    target_orders = filled_orders = zero_share_orders = 0
    realized_exposures: list[float] = []
    target_exposures: list[float] = []
    target_entry_notionals: list[float] = []
    realized_entry_notionals: list[float] = []
    cap_binding_sessions = 0
    ruined = False
    ruin_date = None
    excess_loss_pct = 0.0

    for date in dates:
        group = groups.get(date)
        daily_return = realized_exposure = target_exposure = turnover = 0.0
        target_entry_notional = realized_entry_notional = 0.0
        target_count = filled_count = 0
        if group is not None and equity_multiple > 0.0:
            account_equity = starting_capital * equity_multiple
            rows_for_session = list(group.itertuples())
            weights = [float(row.weight) for row in rows_for_session]
            total_target_weight = math.fsum(weights)
            cap_scale = 1.0
            uncapped_target_notional = account_equity * total_target_weight
            session_gross_cap = one_x_gross_limit(
                equity_usd=account_equity,
                daily_cap_usd=(
                    max_gross_entry_notional_usd
                    if max_gross_entry_notional_usd is not None else account_equity
                ),
            )
            if total_target_weight > 0.0:
                cap_scale = min(1.0, session_gross_cap / uncapped_target_notional)
            if cap_scale < 1.0:
                cap_binding_sessions += 1
            if cap_scale < 1.0:
                # Leave a sub-cent floating-point guard below the configured
                # cap, then assign the final residual to the last position.
                deployable_cap = max(
                    0.0,
                    session_gross_cap - max(1e-8, session_gross_cap * 1e-12),
                )
                target_notionals = [
                    deployable_cap * weight / total_target_weight for weight in weights
                ]
                target_notionals[-1] = max(
                    0.0, deployable_cap - math.fsum(target_notionals[:-1]),
                )
            else:
                target_notionals = [
                    account_equity * weight for weight in weights
                ]
            target_entry_notional = math.fsum(target_notionals)
            target_exposure = target_entry_notional / account_equity
            actual_entry_notionals = []
            for row, target_notional in zip(rows_for_session, target_notionals):
                target_weight = target_notional / account_equity
                target_count += 1
                shares = int(np.floor(target_notional / float(row.open) + 1e-12))
                if shares <= 0:
                    continue
                filled_count += 1
                actual_notional = shares * float(row.open)
                actual_entry_notionals.append(actual_notional)
                actual_weight = actual_notional / account_equity
                close_ratio = float(row.close_ratio)
                direction = 1.0 if row.side == "long" else -1.0
                daily_return += actual_weight * direction * (close_ratio - 1.0)
                daily_return -= fee_rate * actual_weight * (1.0 + close_ratio)
                if row.side == "short":
                    daily_return -= borrow_daily * actual_weight
                turnover += actual_weight * (1.0 + close_ratio)
            realized_entry_notional = math.fsum(actual_entry_notionals)
            realized_exposure = realized_entry_notional / account_equity
        target_orders += target_count
        filled_orders += filled_count
        zero_share_orders += target_count - filled_count
        target_exposures.append(target_exposure)
        realized_exposures.append(realized_exposure)
        target_entry_notionals.append(target_entry_notional)
        realized_entry_notionals.append(realized_entry_notional)

        if daily_return <= -1.0:
            excess_loss_pct = float(max(0.0, (-1.0 - daily_return) * 100.0))
            daily_return = -1.0
            ruined = True
            ruin_date = date.date().isoformat()
        returns.append(float(daily_return))
        equity_multiple *= 1.0 + daily_return
        daily_rows.append({
            "date": date.date().isoformat(),
            "daily_return": float(daily_return),
            "equity_multiple": float(equity_multiple),
            "target_positions": target_count,
            "filled_positions": filled_count,
            "zero_share_positions": target_count - filled_count,
            "target_gross_exposure": float(target_exposure),
            "realized_gross_exposure": float(realized_exposure),
            "target_gross_entry_notional_usd": float(target_entry_notional),
            "realized_gross_entry_notional_usd": float(realized_entry_notional),
            "turnover": float(turnover),
        })
        if ruined:
            for later_date in dates[len(returns):]:
                returns.append(0.0)
                daily_rows.append({
                    "date": later_date.date().isoformat(),
                    "daily_return": 0.0,
                    "equity_multiple": 0.0,
                    "target_positions": 0,
                    "filled_positions": 0,
                    "zero_share_positions": 0,
                    "target_gross_exposure": 0.0,
                    "realized_gross_exposure": 0.0,
                    "target_gross_entry_notional_usd": 0.0,
                    "realized_gross_entry_notional_usd": 0.0,
                    "turnover": 0.0,
                })
            break

    summary = {
        "starting_capital_usd": float(starting_capital),
        "sessions_simulated": len(returns),
        "target_order_count": target_orders,
        "filled_order_count": filled_orders,
        "zero_share_order_count": zero_share_orders,
        "order_fill_fraction": float(filled_orders / target_orders) if target_orders else 0.0,
        "mean_target_gross_exposure": float(np.mean(target_exposures)) if target_exposures else 0.0,
        "mean_realized_gross_exposure": float(np.mean(realized_exposures)) if realized_exposures else 0.0,
        "max_target_gross_entry_notional_usd": (
            float(np.max(target_entry_notionals)) if target_entry_notionals else 0.0
        ),
        "max_realized_gross_entry_notional_usd": (
            float(np.max(realized_entry_notionals)) if realized_entry_notionals else 0.0
        ),
        "sessions_hard_cap_bound": int(cap_binding_sessions),
        "ending_equity_usd": float(starting_capital * equity_multiple),
        "ruined": ruined,
        "ruin_date": ruin_date,
        "unfunded_loss_beyond_account_equity_pct": excess_loss_pct,
    }
    return np.asarray(returns, dtype=np.float64), daily_rows, summary


def run(*, positions_path: Path, daily_path: Path, output_path: Path,
        capital_levels: list[float], fee_bps_per_side: float = 5.0,
        borrow_apr: float = 0.05, replicates: int = 10_000,
        seed: int = 20261226, daily_return_column: str = "daily_return",
        risk_multiplier_column: str | None = None,
        max_gross_entry_notional_usd: float | None = None) -> dict:
    if (not capital_levels or any(not np.isfinite(value) or value <= 0 for value in capital_levels)
            or not np.isfinite(fee_bps_per_side) or fee_bps_per_side < 0
            or not np.isfinite(borrow_apr) or borrow_apr < 0 or replicates < 1
            or (max_gross_entry_notional_usd is not None
                and (not np.isfinite(max_gross_entry_notional_usd)
                     or max_gross_entry_notional_usd <= 0.0))):
        raise ValueError("capital, fee, borrow, and replicate settings must be valid")
    positions_path, daily_path, output_path = map(Path, (positions_path, daily_path, output_path))
    positions, daily = _read_inputs(
        positions_path, daily_path, daily_return_column=daily_return_column,
    )
    if risk_multiplier_column is not None:
        if risk_multiplier_column not in daily.columns:
            raise ValueError(
                f"daily reference has no risk multiplier column {risk_multiplier_column!r}"
            )
        multipliers = pd.to_numeric(daily[risk_multiplier_column], errors="coerce")
        multiplier_values = multipliers.to_numpy(dtype=np.float64)
        if not np.isfinite(multiplier_values).all() or (multiplier_values <= 0.0).any():
            raise ValueError("risk multipliers must be finite and positive")
        multiplier_by_date = pd.Series(multiplier_values, index=pd.DatetimeIndex(daily.timestamp))
        position_multipliers = positions.fill_timestamp.map(multiplier_by_date)
        if position_multipliers.isna().any():
            raise ValueError("risk multipliers do not cover all position dates")
        positions["weight"] *= position_multipliers.to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(daily.timestamp)
    reference = daily.daily_return.to_numpy(dtype=np.float64)
    continuous = _continuous_returns(
        positions, dates, fee_bps_per_side=fee_bps_per_side, borrow_apr=borrow_apr,
    )
    reconciliation_error = float(np.max(np.abs(continuous - reference)))
    if reconciliation_error > 2e-12:
        raise ValueError(
            f"continuous share replay does not reconcile to saved daily returns: {reconciliation_error}"
        )

    results, daily_rows = [], []
    for capital_index, capital in enumerate(capital_levels):
        returns, rows, summary = _simulate_capital(
            positions, dates, starting_capital=float(capital),
            fee_bps_per_side=fee_bps_per_side, borrow_apr=borrow_apr,
            max_gross_entry_notional_usd=max_gross_entry_notional_usd,
        )
        summary["metrics"] = _metrics(
            returns, seed=seed + capital_index, replicates=replicates,
        )
        results.append(summary)
        for row in rows:
            daily_rows.append({"starting_capital_usd": float(capital), **row})

    result = {
        "protocol": (
            "Freeze the saved strategy positions and fill opens/closes. At each session open, floor each target "
            "dollar allocation to whole shares, charge the configured fee on realized entry and exit notional, "
            "charge annual borrow on realized short notional, and compound the resulting account return. "
            "No signal reselection is performed."
        ),
        "assumptions": {
            "share_rule": "whole shares, rounded down; odd lots allowed",
            "maximum_gross_leverage": 1.0,
            "gross_exposure_cap": "lower of current account equity and configured hard dollar cap",
            "fee_bps_per_side": float(fee_bps_per_side),
            "borrow_apr": float(borrow_apr),
            "short_locates_and_broker_margin_modeled": False,
            "quote_spread_and_market_impact_modeled": False,
            "account_stops_at_zero_equity": True,
            "adjusted_price_basis_inherited_from_saved_position_log": True,
            "risk_multiplier_column": risk_multiplier_column,
            "max_gross_entry_notional_usd": max_gross_entry_notional_usd,
        },
        "continuous_reconciliation": {
            "maximum_absolute_daily_return_difference": reconciliation_error,
            "sessions": int(len(dates)),
        },
        "inputs": {
            "positions_path": str(positions_path),
            "positions_sha256": hashlib.sha256(positions_path.read_bytes()).hexdigest(),
            "daily_reference_path": str(daily_path),
            "daily_reference_sha256": hashlib.sha256(daily_path.read_bytes()).hexdigest(),
            "daily_return_column": daily_return_column,
        },
        "bootstrap": {
            "type": "circular moving-block bootstrap",
            "block_sessions": 5,
            "replicates": int(replicates),
            "seed": int(seed),
        },
        "capital_results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    daily_path_out = output_path.with_name(f"{output_path.stem}_daily.csv")
    pd.DataFrame(daily_rows).to_csv(daily_path_out, index=False)
    return result


def _parse_float_list(value: str) -> list[float]:
    try:
        values = [float(item) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numbers") from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one number is required")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--daily", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capital-levels", type=_parse_float_list,
                        default=_parse_float_list("1000,5000,10000,25000,50000,100000,250000,500000,999000"))
    parser.add_argument("--fee-bps-per-side", type=float, default=5.0)
    parser.add_argument("--borrow-apr", type=float, default=0.05)
    parser.add_argument("--daily-return-column", default="daily_return",
                        help="return column to reconcile against in the daily CSV")
    parser.add_argument("--risk-multiplier-column", default=None,
                        help="optional daily column that scales each position's target weight")
    parser.add_argument("--max-gross-entry-notional-usd", type=float, default=None,
                        help="hard cap on total entry notional deployed in any session")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    result = run(
        positions_path=args.positions, daily_path=args.daily, output_path=args.output,
        capital_levels=args.capital_levels, fee_bps_per_side=args.fee_bps_per_side,
        borrow_apr=args.borrow_apr, replicates=args.replicates, seed=args.seed,
        daily_return_column=args.daily_return_column,
        risk_multiplier_column=args.risk_multiplier_column,
        max_gross_entry_notional_usd=args.max_gross_entry_notional_usd,
    )
    print(json.dumps({"output": str(args.output), "capital_results": result["capital_results"]}, indent=2))


if __name__ == "__main__":
    main()

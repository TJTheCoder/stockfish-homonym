"""Pre-specified SPY first-half-hour to final-half-hour momentum test.

The signal follows the U.S. market-level hypothesis in Gao, Han, Li, and Zhou
(2018): previous-close-to-10:00 return predicts late-session return. This
implementation supports a cash-backed long-or-cash mode and a directional
long/short mode whose gross notional remains below equity. Fills use a
final-30-minute entry and the session close as an auction-price proxy, with
explicit per-side cost, borrow, and entry-latency stress.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import load_intraday_bars
from stockfish_homonym.train.market_calendar import load_market_calendar
from stockfish_homonym.train.strategy_evidence import analyze_return_stream


BAR_MINUTES = 15
SIGNAL_BAR_START = (9, 45)  # Completed at 10:00 ET, the first half-hour close.
TRADING_DAYS = 252


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_session_inputs(
    bars: pd.DataFrame,
    *,
    benchmark: str,
    calendar_closes: dict[str, str],
    latency_bars: int,
) -> pd.DataFrame:
    """Build causal first-half-hour signals and exact bar-based fill inputs.

    Entry at latency zero is the open 30 minutes before the calendar close;
    exit is the final regular-session 15-minute bar close. One bar of execution
    delay moves entry to the open 15 minutes before close. Longer delay leaves
    no time for the planned trade, so that session remains flat.
    """
    if latency_bars < 0:
        raise ValueError("latency_bars must be nonnegative")
    required = {"timestamp", "symbol", "open", "close"}
    missing = sorted(required.difference(bars.columns))
    if missing:
        raise ValueError(f"bar frame is missing required columns: {missing}")
    selected = bars.loc[bars.symbol.astype(str).str.upper() == benchmark.upper()].copy()
    if selected.empty:
        raise ValueError(f"benchmark {benchmark.upper()} is absent from bars")
    selected["timestamp"] = pd.to_datetime(selected.timestamp, errors="raise")
    selected = selected.sort_values("timestamp", kind="stable")
    if selected.timestamp.duplicated().any():
        raise ValueError("benchmark bars contain duplicate timestamps")
    if (selected[["open", "close"]].to_numpy(dtype=np.float64) <= 0).any():
        raise ValueError("benchmark bars contain nonpositive prices")

    selected["session"] = selected.timestamp.dt.normalize()
    groups = list(selected.groupby("session", sort=True))
    expected_sessions = pd.DatetimeIndex([session for session, _ in groups])
    expected_labels = {session.date().isoformat() for session in expected_sessions}
    missing_calendar = sorted(expected_labels.difference(calendar_closes))
    if missing_calendar:
        raise ValueError(f"market calendar is missing session {missing_calendar[0]}")

    prior_close: float | None = None
    records: list[dict] = []
    for session, group in groups:
        group = group.set_index("timestamp", drop=False)
        label = pd.Timestamp(session).date().isoformat()
        close_hour, close_minute = (int(part) for part in calendar_closes[label].split(":"))
        session_close = pd.Timestamp(session) + pd.Timedelta(
            hours=close_hour, minutes=close_minute,
        )
        last_bar_start = session_close - pd.Timedelta(minutes=BAR_MINUTES)
        first_half_hour_bar = pd.Timestamp(session) + pd.Timedelta(
            hours=SIGNAL_BAR_START[0], minutes=SIGNAL_BAR_START[1],
        )
        complete_close = last_bar_start in group.index
        signal_available = (
            prior_close is not None and first_half_hour_bar in group.index
            and complete_close
        )
        signal_return = float(group.loc[first_half_hour_bar, "close"] / prior_close - 1.0) \
            if signal_available else float("nan")
        entry_bar_start = last_bar_start - pd.Timedelta(
            minutes=BAR_MINUTES * (1 - min(latency_bars, 2)),
        )
        has_entry_bar = latency_bars <= 1 and complete_close and entry_bar_start in group.index
        records.append({
            "session": pd.Timestamp(session),
            "signal_timestamp": first_half_hour_bar,
            "signal_return": signal_return,
            "entry_timestamp": entry_bar_start if has_entry_bar else pd.NaT,
            "entry_open": float(group.loc[entry_bar_start, "open"]) if has_entry_bar else np.nan,
            "exit_timestamp": last_bar_start + pd.Timedelta(minutes=BAR_MINUTES)
            if complete_close else pd.NaT,
            "exit_close": float(group.loc[last_bar_start, "close"])
            if complete_close else np.nan,
            "signal_available": bool(signal_available),
            "complete_final_bar": bool(complete_close),
            "latency_bars": int(latency_bars),
        })
        # A missing final bar prevents a valid close-to-close reference for the
        # next session; fail closed until a new valid prior close is available.
        prior_close = float(group.loc[last_bar_start, "close"]) if complete_close else None
    return pd.DataFrame.from_records(records)


def replay_directional(
    session_inputs: pd.DataFrame,
    *,
    starting_capital: float,
    daily_entry_cap: float,
    exposure: float,
    fee_bps_per_side: float,
    allow_short: bool = False,
    borrow_apr: float = 0.0,
) -> pd.DataFrame:
    """Replay the fixed signal with gross exposure capped below equity."""
    values = (starting_capital, daily_entry_cap, exposure, fee_bps_per_side, borrow_apr)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("capital, cap, exposure, and cost must be finite")
    if starting_capital <= 0 or daily_entry_cap <= 0:
        raise ValueError("starting capital and daily entry cap must be positive")
    if not 0.0 < exposure <= 1.0 or fee_bps_per_side < 0 or borrow_apr < 0:
        raise ValueError("exposure must be in (0, 1] and costs must be nonnegative")

    fee_rate = float(fee_bps_per_side) / 10_000.0
    equity = float(starting_capital)
    rows: list[dict] = []
    for item in session_inputs.itertuples(index=False):
        signal_valid = bool(item.signal_available) and np.isfinite(item.signal_return)
        side = 1 if signal_valid and item.signal_return > 0.0 else (
            -1 if signal_valid and item.signal_return < 0.0 and allow_short else 0
        )
        active = bool(side != 0
                      and np.isfinite(item.entry_open) and np.isfinite(item.exit_close))
        entry_notional = exit_notional = gross_pnl = costs = borrow_cost = 0.0
        if active:
            entry_notional = min(equity, daily_entry_cap) * exposure
            quantity = entry_notional / float(item.entry_open)
            exit_notional = quantity * float(item.exit_close)
            gross_pnl = side * quantity * (float(item.exit_close) - float(item.entry_open))
            costs = fee_rate * (entry_notional + exit_notional)
            borrow_cost = (
                float(borrow_apr) / TRADING_DAYS * entry_notional if side < 0 else 0.0
            )
            pnl = gross_pnl - costs - borrow_cost
        else:
            pnl = 0.0
        daily_return = pnl / equity
        next_equity = equity + pnl
        if next_equity < -1e-8:
            raise RuntimeError("cash-backed replay produced negative equity")
        next_equity = max(0.0, next_equity)
        rows.append({
            "session": item.session,
            "signal_timestamp": item.signal_timestamp,
            "signal_return": float(item.signal_return) if signal_valid else np.nan,
            "active_position": active,
            "position_side": int(side if active else 0),
            "latency_bars": int(item.latency_bars),
            "entry_timestamp": item.entry_timestamp,
            "exit_timestamp": item.exit_timestamp,
            "entry_price": float(item.entry_open) if active else np.nan,
            "exit_price": float(item.exit_close) if active else np.nan,
            "entry_notional_usd": entry_notional,
            "exit_notional_usd": exit_notional,
            "gross_pnl_usd": gross_pnl,
            "transaction_cost_usd": costs,
            "short_borrow_cost_usd": borrow_cost,
            "daily_return": daily_return,
            "turnover": (entry_notional + exit_notional) / equity,
            "equity": next_equity,
            "gross_leverage_at_entry": entry_notional / equity,
        })
        equity = next_equity
    return pd.DataFrame.from_records(rows)


def _metric_record(daily: pd.DataFrame, *, replicates: int, seed: int) -> dict:
    returns = daily.daily_return.to_numpy(dtype=np.float64)
    evidence = analyze_return_stream(
        returns, replicates=replicates, bootstrap_seed=seed,
        sharpe_threshold=1.5, block_days=(1, 5, 20),
    )
    return {
        "sessions": int(len(daily)),
        "active_sessions": int(daily.active_position.sum()),
        "active_session_fraction": float(daily.active_position.mean()) if len(daily) else 0.0,
        "annual_turnover": float(daily.turnover.sum() / max(len(daily), 1) * TRADING_DAYS),
        "max_entry_gross_leverage": float(daily.gross_leverage_at_entry.max()) if len(daily) else 0.0,
        "statistical_evidence": evidence,
    }


def run(args: argparse.Namespace) -> dict:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    symbols = set(frame.symbol.astype(str).str.upper())
    benchmark = args.benchmark.upper()
    if benchmark not in symbols:
        raise ValueError(f"benchmark {benchmark} is absent from bars")
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame.timestamp))
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    calendar = load_market_calendar(Path(args.calendar), sessions)
    split_train = int(len(sessions) * 0.60)
    split_validation = int(len(sessions) * 0.80)
    split_bounds = {
        "train": sessions[:split_train],
        "validation": sessions[split_train:split_validation],
        "test": sessions[split_validation:],
    }
    if len(split_bounds["test"]) < 20:
        raise ValueError("need at least 20 test sessions")

    scenarios: list[dict] = []
    test_daily_rows: list[pd.DataFrame] = []
    for latency in args.latency_bars:
        inputs = build_session_inputs(
            frame, benchmark=benchmark, calendar_closes=calendar,
            latency_bars=latency,
        )
        for cost in args.cost_bps_per_side:
            daily = replay_directional(
                inputs, starting_capital=args.capital,
                daily_entry_cap=args.daily_entry_cap, exposure=args.exposure,
                fee_bps_per_side=cost, allow_short=args.allow_short,
                borrow_apr=args.borrow_apr,
            )
            split_metrics = {}
            for offset, (name, split_sessions) in enumerate(split_bounds.items()):
                mask = pd.to_datetime(daily.session).isin(split_sessions)
                subset = daily.loc[mask].reset_index(drop=True)
                split_metrics[name] = _metric_record(
                    subset, replicates=args.bootstrap_replicates,
                    seed=args.bootstrap_seed + latency * 100 + int(cost * 10) + offset,
                )
            scenarios.append({
                "latency_bars": int(latency),
                "fee_bps_per_side": float(cost),
                "splits": split_metrics,
            })
            test = daily.loc[pd.to_datetime(daily.session).isin(split_bounds["test"])].copy()
            test["latency_bars"] = latency
            test["fee_bps_per_side"] = cost
            test_daily_rows.append(test)

    result = {
        "protocol": (
            ("Pre-specified directional SPY sign strategy" if args.allow_short else
             "Pre-specified long-or-cash SPY sign strategy")
            + ": signal is prior-session-close to 10:00 ET; "
            "latency-zero entry is the open 30 minutes before the market-calendar close and exit is the "
            "final 15-minute bar close. One additional bar of latency shortens holding to 15 minutes; "
            "two or more bars leave the strategy flat. Costs apply to actual entry and exit notional."
        ),
        "hypothesis_source": {
            "citation": "Gao, Han, Li, and Zhou (2018), Market intraday momentum, Journal of Financial Economics 129(2), 394-414",
            "url": "https://doi.org/10.1016/j.jfineco.2018.05.009",
            "scope_note": "The paper studies older S&P 500 ETF data; this result tests current SPY bars and is not inherited evidence.",
        },
        "data": {
            "provider": manifest.get("fetch_manifest", {}).get("provider", "unknown"),
            "interval": manifest.get("fetch_manifest", {}).get("interval", "unknown"),
            "benchmark": benchmark,
            "start": str(timestamps.min()),
            "end": str(timestamps.max()),
            "sessions": int(len(sessions)),
            "sha256": manifest.get("sha256"),
            "limitations": [
                "Current roster is applied historically; the SPY signal itself has no constituent survivorship issue.",
                "OHLCV open and closing prices are proxies, not confirmed market-on-close or broker fills.",
                "Per-side costs are stress assumptions, not measured realized spreads or market impact.",
            ],
        },
        "splits": {
            name: {
                "sessions": int(len(split_sessions)),
                "start": str(split_sessions[0]) if len(split_sessions) else None,
                "end": str(split_sessions[-1]) if len(split_sessions) else None,
            }
            for name, split_sessions in split_bounds.items()
        },
        "risk": {
            "starting_capital_usd": float(args.capital),
            "daily_entry_cap_usd": float(args.daily_entry_cap),
            "exposure_fraction_of_capped_equity": float(args.exposure),
            "maximum_gross_leverage": 1.0,
            "shorts": bool(args.allow_short),
            "short_borrow_apr": float(args.borrow_apr) if args.allow_short else 0.0,
            "signal_action": (
                "long on positive and short on negative first-half-hour signal, with gross notional <= equity"
                if args.allow_short else
                "long only when first-half-hour signal is positive; otherwise cash"
            ),
        },
        "scenarios": scenarios,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    pd.concat(test_daily_rows, ignore_index=True).to_csv(
        output.with_name(output.stem + "_test_daily.csv"), index=False,
    )
    print(json.dumps({
        "output": str(output),
        "data": result["data"],
        "splits": result["splits"],
        "test": [
            {
                "latency_bars": row["latency_bars"],
                "fee_bps_per_side": row["fee_bps_per_side"],
                **{key: row["splits"]["test"]["statistical_evidence"][key]
                   for key in ("annualized_sharpe", "terminal_return_pct", "max_drawdown_pct")},
            }
            for row in scenarios
        ],
    }, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--calendar", required=True)
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--output", default="results/literature_intraday_momentum.json")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--daily-entry-cap", type=float, default=100_000.0)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--allow-short", action="store_true",
                        help="trade negative signals short while keeping gross notional <= equity")
    parser.add_argument("--borrow-apr", type=float, default=0.05,
                        help="conservative one-full-session borrow charge on short notional")
    parser.add_argument("--latency-bars", default="0,1,2")
    parser.add_argument("--cost-bps-per-side", default="1,5,10,25,50")
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261231)
    args = parser.parse_args()
    try:
        args.latency_bars = [int(value) for value in args.latency_bars.split(",")]
        args.cost_bps_per_side = [float(value) for value in args.cost_bps_per_side.split(",")]
    except ValueError:
        parser.error("latency bars and costs must be comma-separated numbers")
    if (not args.latency_bars or min(args.latency_bars) < 0
            or len(set(args.latency_bars)) != len(args.latency_bars)):
        parser.error("latency bars must be unique nonnegative integers")
    if (not args.cost_bps_per_side or min(args.cost_bps_per_side) < 0
            or not all(math.isfinite(value) for value in args.cost_bps_per_side)):
        parser.error("costs must be finite nonnegative values")
    if (args.capital <= 0 or args.daily_entry_cap <= 0 or not 0 < args.exposure <= 1
            or not math.isfinite(args.borrow_apr) or args.borrow_apr < 0
            or args.bootstrap_replicates < 100):
        parser.error("capital and cap must be positive, exposure in (0,1], and bootstrap replicates at least 100")
    run(args)


if __name__ == "__main__":
    main()

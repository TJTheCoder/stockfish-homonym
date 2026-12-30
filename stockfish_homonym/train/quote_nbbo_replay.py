"""Replay frozen intraday positions against normalized historical NBBO updates.

This is a quote-touch counterfactual, not a claim about broker fills. The
input must already contain consolidated NBBO snapshots with explicit firm and
Limit-Up/Limit-Down state; raw exchange TAQ parsing is intentionally separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from stockfish_homonym.train.frozen_position_cost_stress import _metrics
from stockfish_homonym.train.market_calendar import load_market_calendar, session_exit_time
from stockfish_homonym.train.paper_risk import one_x_gross_limit


NY = ZoneInfo("America/New_York")
POSITION_COLUMNS = {"fill_timestamp", "symbol", "side", "weight"}
QUOTE_COLUMNS = {
    "timestamp", "symbol", "sequence", "bid", "bid_size", "ask", "ask_size",
    "firm",
}
OPTIONAL_QUOTE_COLUMNS = {"luld", "short_sale_restricted"}
QUOTE_CHUNK_ROWS = 200_000


def _market_timestamp(value: object) -> pd.Timestamp:
    """Interpret naive timestamps as New York time and normalize aware ones."""
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("quote timestamps must be valid")
    if timestamp.tzinfo is None:
        return timestamp.tz_localize(NY, ambiguous="raise", nonexistent="raise")
    return timestamp.tz_convert(NY)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bool_column(values: pd.Series, name: str) -> np.ndarray:
    mapping = {
        "true": True, "1": True, "yes": True,
        "false": False, "0": False, "no": False,
    }
    normalized = values.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        raise ValueError(f"{name} values must be true/false, yes/no, or 1/0")
    return normalized.to_numpy(dtype=bool)


def _nullable_bool_column(values: pd.Series, name: str) -> np.ndarray:
    mapping = {
        "true": True, "1": True, "yes": True,
        "false": False, "0": False, "no": False,
    }
    raw = values.astype("string").str.strip().str.lower()
    parsed = raw.map(mapping)
    invalid = raw.notna() & raw.ne("") & parsed.isna()
    if invalid.any():
        raise ValueError(f"{name} values must be true/false, yes/no, 1/0, or blank")
    return parsed.astype(object).where(parsed.notna(), None).to_numpy()


def _read_positions(path: Path) -> pd.DataFrame:
    positions = pd.read_csv(path, dtype={"symbol": "string"})
    missing = POSITION_COLUMNS.difference(positions.columns)
    if missing or positions.empty:
        raise ValueError(f"position input is empty or missing columns: {sorted(missing)}")
    positions["fill_timestamp"] = pd.to_datetime(
        positions["fill_timestamp"], errors="coerce",
    ).dt.normalize()
    positions["symbol"] = positions.symbol.str.strip().str.upper().str.replace(
        ".", "-", regex=False,
    )
    positions["side"] = positions.side.astype(str).str.strip().str.lower()
    if (positions.fill_timestamp.isna().any() or positions.symbol.isna().any()
            or positions.symbol.eq("").any()
            or not positions.side.isin({"long", "short"}).all()):
        raise ValueError("positions need valid dates, symbols, and long/short sides")
    positions["weight"] = pd.to_numeric(positions.weight, errors="coerce")
    weights = positions.weight.to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights <= 0.0).any():
        raise ValueError("position weights must be finite and positive")
    if positions.duplicated(["fill_timestamp", "symbol"]).any():
        raise ValueError("position input has duplicate symbol/session rows")
    return positions.sort_values(["fill_timestamp", "symbol"], kind="stable").reset_index(drop=True)


def _read_quotes(path: Path, targets: list[dict]) -> dict[int, dict | None]:
    """Resolve order-time as-of quotes from symbol/time sorted CSV chunks.

    Only the latest pre-target quote for each requested order is retained, so
    users can replay large normalized TAQ exports without holding all updates
    in memory. The file must be sorted by normalized symbol, timestamp,
    sequence; duplicate keys are rejected across chunk boundaries too.
    """
    pending: dict[str, list[dict]] = {}
    for target in targets:
        pending.setdefault(str(target["symbol"]), []).append(target)
    for rows in pending.values():
        rows.sort(key=lambda row: (row["timestamp"].value, row["order_id"]))

    resolved: dict[int, dict | None] = {}
    last_symbol: str | None = None
    last_quote: pd.Series | None = None
    prior_key: tuple[str, int, int] | None = None

    def record(row: pd.Series | None) -> dict | None:
        if row is None:
            return None
        return {
            "timestamp": row["timestamp"], "bid": float(row["bid"]),
            "bid_size": int(row["bid_size"]), "ask": float(row["ask"]),
            "ask_size": int(row["ask_size"]), "firm": bool(row["firm"]),
            "luld": (
                None if "luld" not in row.index or pd.isna(row["luld"])
                else bool(row["luld"])
            ),
            "sequence": int(row["sequence"]),
            "short_sale_restricted": (
                None if "short_sale_restricted" not in row.index
                or pd.isna(row["short_sale_restricted"])
                else bool(row["short_sale_restricted"])
            ),
        }

    def flush(symbol: str, latest: pd.Series | None) -> None:
        remaining = pending.get(symbol, [])
        for target in remaining:
            if latest is not None and latest["timestamp"] < target["timestamp"]:
                resolved[int(target["order_id"])] = record(latest)
            else:
                resolved[int(target["order_id"])] = None
        pending[symbol] = []

    try:
        header = pd.read_csv(path, nrows=0).columns
        optional_columns = OPTIONAL_QUOTE_COLUMNS.intersection(header)
        chunks = pd.read_csv(
            path, usecols=sorted(QUOTE_COLUMNS | optional_columns), chunksize=QUOTE_CHUNK_ROWS,
            dtype={"symbol": "string", "timestamp": "string", "sequence": "string"},
        )
        for quotes in chunks:
            quotes["symbol"] = quotes.symbol.str.strip().str.upper().str.replace(
                ".", "-", regex=False,
            )
            quotes = quotes.loc[quotes.symbol.isin(pending)].copy()
            if quotes.empty:
                continue
            quotes["timestamp"] = pd.DatetimeIndex(
                [_market_timestamp(value) for value in quotes.timestamp]
            ).as_unit("ns")
            try:
                sequence_values = quotes.sequence.map(lambda value: int(str(value).strip()))
            except (TypeError, ValueError) as exc:
                raise ValueError("quote sequence values must be integers") from exc
            if (sequence_values < 0).any():
                raise ValueError("quote sequence values must be nonnegative integers")
            quotes["sequence"] = sequence_values
            for column in ("bid", "bid_size", "ask", "ask_size"):
                quotes[column] = pd.to_numeric(quotes[column], errors="coerce")
            numeric = quotes[["bid", "bid_size", "ask", "ask_size"]].to_numpy(
                dtype=np.float64,
            )
            if not np.isfinite(numeric).all():
                raise ValueError("quote prices and displayed sizes must be finite")
            if ((quotes.bid_size < 0).any() or (quotes.ask_size < 0).any()
                    or (quotes.bid_size % 1 != 0).any() or (quotes.ask_size % 1 != 0).any()):
                raise ValueError("displayed quote sizes must be nonnegative whole shares")
            quotes["firm"] = _bool_column(quotes.firm, "firm")
            if "luld" in quotes:
                quotes["luld"] = _nullable_bool_column(quotes.luld, "luld")
            if "short_sale_restricted" in quotes:
                raw_restriction = (
                    quotes["short_sale_restricted"].astype("string").str.strip().str.lower()
                )
                restriction_map = {
                    "true": True, "1": True, "yes": True,
                    "false": False, "0": False, "no": False,
                }
                parsed_restriction = raw_restriction.map(restriction_map)
                invalid_restriction = (
                    raw_restriction.notna() & raw_restriction.ne("")
                    & parsed_restriction.isna()
                )
                if invalid_restriction.any():
                    raise ValueError(
                        "short_sale_restricted values must be true/false, yes/no, 1/0, or blank"
                    )
                quotes["short_sale_restricted"] = parsed_restriction.astype(object).where(
                    parsed_restriction.notna(), None,
                )
            key_index = pd.MultiIndex.from_arrays([
                quotes.symbol.to_numpy(), quotes.timestamp,
                quotes.sequence.to_numpy(dtype=object),
            ])
            if not key_index.is_monotonic_increasing:
                raise ValueError("quote input must be sorted by symbol, timestamp, sequence")
            if quotes.duplicated(["symbol", "timestamp", "sequence"]).any():
                raise ValueError("quote input has duplicate symbol/timestamp/sequence rows")
            first_key = (
                str(quotes.iloc[0].symbol), int(quotes.iloc[0].timestamp.value),
                int(quotes.iloc[0].sequence),
            )
            if prior_key is not None and first_key <= prior_key:
                raise ValueError("quote input has duplicate or out-of-order chunk boundary")

            for symbol, group in quotes.groupby("symbol", sort=False):
                symbol = str(symbol)
                if last_symbol != symbol:
                    if last_symbol is not None:
                        flush(last_symbol, last_quote)
                    if last_symbol is not None and symbol < last_symbol:
                        raise ValueError("quote input must be sorted by symbol, timestamp, sequence")
                    last_symbol, last_quote = symbol, None
                previous = last_quote
                if previous is None:
                    combined = group.reset_index(drop=True)
                else:
                    combined = pd.concat(
                        [previous.to_frame().T, group], ignore_index=True,
                    )
                combined_times = pd.DatetimeIndex(combined.timestamp).as_unit("ns").asi8
                group_end_ns = int(pd.DatetimeIndex(group.timestamp).as_unit("ns").asi8[-1])
                ready = [target for target in pending[symbol]
                         if target["timestamp"].value <= group_end_ns]
                if ready:
                    ready_ids = {int(target["order_id"]) for target in ready}
                    for target in ready:
                        row_index = int(np.searchsorted(
                            combined_times, target["timestamp"].value, side="left",
                        ) - 1)
                        resolved[int(target["order_id"])] = (
                            record(combined.iloc[row_index]) if row_index >= 0 else None
                        )
                    pending[symbol] = [
                        target for target in pending[symbol]
                        if int(target["order_id"]) not in ready_ids
                    ]
                last_quote = group.iloc[-1].copy()
            last_row = quotes.iloc[-1]
            prior_key = (
                str(last_row.symbol), int(last_row.timestamp.value), int(last_row.sequence),
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"could not read normalized quote input: {exc}") from exc

    if last_symbol is not None:
        flush(last_symbol, last_quote)
    for symbol in pending:
        if pending[symbol]:
            flush(symbol, None)
    return resolved


def _validate_quote(
    quote: dict | None, target: pd.Timestamp, max_age_seconds: float | None,
) -> tuple[dict | None, str]:
    if quote is None:
        return None, "no_quote_before_order_time"
    age = float((target - quote["timestamp"]).total_seconds())
    if age < 0.0:
        return None, "future_quote"
    if max_age_seconds is not None and age > max_age_seconds:
        return None, "stale_quote"
    if not quote["firm"]:
        return None, "nonfirm_quote"
    if quote["luld"] is None:
        return None, "luld_status_unknown"
    if quote["luld"]:
        return None, "luld_quote"
    if quote["bid"] <= 0.0 or quote["ask"] <= 0.0 or quote["bid"] > quote["ask"]:
        return None, "invalid_or_crossed_quote"
    if quote["bid_size"] <= 0 or quote["ask_size"] <= 0:
        return None, "zero_displayed_size"
    return {**quote, "age_seconds": age}, "ok"


def _order_time(session: pd.Timestamp, clock_time: str) -> pd.Timestamp:
    try:
        hour, minute, second = (int(part) for part in clock_time.split(":"))
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ValueError("order times must use HH:MM:SS") from exc
    return pd.Timestamp(
        year=session.year, month=session.month, day=session.day,
        hour=hour, minute=minute, second=second, tz=NY,
    )


def _metrics_if_complete(returns: list[float], *, seed: int, replicates: int) -> dict | None:
    if len(returns) < 2:
        return None
    return _metrics(np.asarray(returns, dtype=np.float64), seed=seed, replicates=replicates)


def _status_counts(values: list[str]) -> dict[str, int]:
    counts = pd.Series(values, dtype="string").value_counts(dropna=False).sort_index()
    return {str(status): int(count) for status, count in counts.items()}


def run(
    *, positions_path: Path, quotes_path: Path, output_path: Path,
    starting_capital: float = 10_000.0, fee_bps_per_side: float = 5.0,
    borrow_apr: float = 0.05, entry_time: str = "09:30:05",
    exit_time: str = "15:59:55", max_quote_age_seconds: float | None = 2.0,
    replicates: int = 10_000, seed: int = 20261227,
    max_gross_entry_notional_usd: float | None = None,
    market_calendar_path: Path | None = None,
) -> dict:
    """Score a frozen position log only when all target orders are quote-covered."""
    for value, name, allow_zero in (
        (starting_capital, "starting capital", False),
        (fee_bps_per_side, "fee", True), (borrow_apr, "borrow APR", True),
    ):
        if not np.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
            raise ValueError(f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    if max_quote_age_seconds is not None and (
        not np.isfinite(max_quote_age_seconds) or max_quote_age_seconds < 0.0
    ):
        raise ValueError("quote age must be finite and nonnegative, or None")
    if max_gross_entry_notional_usd is not None and (
        not np.isfinite(max_gross_entry_notional_usd)
        or max_gross_entry_notional_usd <= 0.0
    ):
        raise ValueError("maximum gross entry notional must be finite and positive, or None")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    positions_path, quotes_path, output_path = map(
        Path, (positions_path, quotes_path, output_path),
    )
    positions = _read_positions(positions_path)
    sessions = pd.DatetimeIndex(positions.fill_timestamp.unique()).sort_values()
    market_calendar = (
        load_market_calendar(market_calendar_path, sessions)
        if market_calendar_path is not None else None
    )
    exit_times = {
        pd.Timestamp(session): session_exit_time(
            pd.Timestamp(session), exit_time, market_calendar,
        )
        for session in sessions
    }
    reference_date = pd.Timestamp("2000-01-03")
    entry_clock = _order_time(reference_date, entry_time)
    exit_clock = _order_time(reference_date, exit_time)
    market_open = _order_time(reference_date, "09:30:00")
    market_close = _order_time(reference_date, "16:00:00")
    if not (market_open <= entry_clock < exit_clock <= market_close):
        raise ValueError("entry and exit times must be ordered inside 09:30:00-16:00:00 ET")
    positions["position_id"] = np.arange(len(positions), dtype=np.int64)
    targets: list[dict] = []
    for row in positions.itertuples(index=False):
        session = pd.Timestamp(row.fill_timestamp)
        session_exit = exit_times[session]
        targets.extend([
            {
                "order_id": int(row.position_id) * 2,
                "symbol": str(row.symbol),
                "timestamp": _order_time(session, entry_time),
            },
            {
                "order_id": int(row.position_id) * 2 + 1,
                "symbol": str(row.symbol),
                "timestamp": _order_time(session, session_exit),
            },
        ])
    quote_by_order = _read_quotes(quotes_path, targets)
    fee_rate = float(fee_bps_per_side) / 10_000.0
    borrow_daily = float(borrow_apr) / 252.0
    daily_rows: list[dict] = []
    trade_rows: list[dict] = []
    daily_returns: list[float] = []
    equity = float(starting_capital)
    cap_binding_sessions = 0
    first_unresolved_date: str | None = None
    insolvency_date: str | None = None
    quote_complete_sessions = 0

    for session, group in positions.groupby("fill_timestamp", sort=True):
        session = pd.Timestamp(session)
        session_return = 0.0
        session_trades: list[dict] = []
        unresolved = 0
        session_weights = group.weight.to_numpy(dtype=np.float64)
        total_target_weight = float(np.sum(session_weights, dtype=np.float64))
        cap_scale = 1.0
        session_gross_cap = one_x_gross_limit(
            equity_usd=equity,
            daily_cap_usd=(
                max_gross_entry_notional_usd
                if max_gross_entry_notional_usd is not None else equity
            ),
        )
        if total_target_weight > 0.0:
            uncapped_target_notional = equity * total_target_weight
            cap_scale = min(1.0, session_gross_cap / uncapped_target_notional)
        target_gross_entry_notional = equity * total_target_weight * cap_scale
        if cap_scale < 1.0:
            target_gross_entry_notional = min(
                target_gross_entry_notional,
                max(0.0, session_gross_cap - max(1e-8, session_gross_cap * 1e-12)),
            )
            cap_scale = target_gross_entry_notional / (equity * total_target_weight)
        session_realized_entry_notional = 0.0
        cap_binding_sessions += int(cap_scale < 1.0)
        for row in group.itertuples(index=False):
            entry_ts = _order_time(session, entry_time)
            exit_ts = _order_time(session, exit_times[session])
            entry_quote, entry_status = _validate_quote(
                quote_by_order.get(int(row.position_id) * 2), entry_ts,
                max_quote_age_seconds,
            )
            exit_quote, exit_status = _validate_quote(
                quote_by_order.get(int(row.position_id) * 2 + 1), exit_ts,
                max_quote_age_seconds,
            )
            raw_entry_quote = quote_by_order.get(int(row.position_id) * 2)
            raw_exit_quote = quote_by_order.get(int(row.position_id) * 2 + 1)
            # Preserve fresh, firm two-sided quotes for spread and displayed-
            # size diagnostics when LULD state alone prevents scoring.
            diagnostic_entry_quote = entry_quote or (
                raw_entry_quote if entry_status == "luld_status_unknown" else None
            )
            diagnostic_exit_quote = exit_quote or (
                raw_exit_quote if exit_status == "luld_status_unknown" else None
            )
            shares = 0
            entry_price = exit_price = None
            target_entry_notional = equity * float(row.weight) * cap_scale
            realized_entry_notional = 0.0
            status = entry_status if entry_status != "ok" else exit_status
            target_entry_price = None
            target_shares = 0
            if diagnostic_entry_quote is not None:
                target_entry_price = (
                    diagnostic_entry_quote["bid"] if row.side == "short"
                    else diagnostic_entry_quote["ask"]
                )
                if target_entry_price > 0.0:
                    target_shares = int(np.floor(
                        target_entry_notional / target_entry_price + 1e-12,
                    ))
            displayed_size_covers_target: bool | None = None
            if target_shares > 0 and diagnostic_entry_quote and diagnostic_exit_quote:
                entry_top_size = (
                    diagnostic_entry_quote["bid_size"] if row.side == "short"
                    else diagnostic_entry_quote["ask_size"]
                )
                exit_top_size = (
                    diagnostic_exit_quote["ask_size"] if row.side == "short"
                    else diagnostic_exit_quote["bid_size"]
                )
                displayed_size_covers_target = bool(
                    target_shares <= entry_top_size and target_shares <= exit_top_size
                )
            if status == "ok":
                short = row.side == "short"
                entry_price = entry_quote["bid"] if short else entry_quote["ask"]
                exit_price = exit_quote["ask"] if short else exit_quote["bid"]
                shares = int(np.floor(target_entry_notional / entry_price + 1e-12))
                if shares == 0:
                    status = "zero_target_shares"
                elif short and entry_quote["short_sale_restricted"] is None:
                    status = "short_sale_restriction_unknown"
                elif short and entry_quote["short_sale_restricted"]:
                    status = "short_sale_restriction_active"
                elif (shares > (entry_quote["bid_size"] if short else entry_quote["ask_size"])
                      or shares > (exit_quote["ask_size"] if short else exit_quote["bid_size"])):
                    status = "insufficient_top_size"
                if status == "ok":
                    realized_entry_notional = shares * entry_price
                    session_realized_entry_notional += realized_entry_notional
            record = {
                "date": session.date().isoformat(), "symbol": str(row.symbol),
                "side": str(row.side), "weight": float(row.weight),
                "effective_weight": float(row.weight) * cap_scale,
                "target_entry_time_et": entry_ts.isoformat(),
                "target_exit_time_et": exit_ts.isoformat(),
                "entry_quote_time_et": (
                    diagnostic_entry_quote["timestamp"].isoformat()
                    if diagnostic_entry_quote else None
                ),
                "exit_quote_time_et": (
                    diagnostic_exit_quote["timestamp"].isoformat()
                    if diagnostic_exit_quote else None
                ),
                "entry_quote_age_seconds": (
                    diagnostic_entry_quote.get(
                        "age_seconds",
                        (entry_ts - diagnostic_entry_quote["timestamp"]).total_seconds(),
                    )
                    if diagnostic_entry_quote else None
                ),
                "exit_quote_age_seconds": (
                    diagnostic_exit_quote.get(
                        "age_seconds",
                        (exit_ts - diagnostic_exit_quote["timestamp"]).total_seconds(),
                    )
                    if diagnostic_exit_quote else None
                ),
                "entry_bid": diagnostic_entry_quote["bid"] if diagnostic_entry_quote else None,
                "entry_ask": diagnostic_entry_quote["ask"] if diagnostic_entry_quote else None,
                "exit_bid": diagnostic_exit_quote["bid"] if diagnostic_exit_quote else None,
                "exit_ask": diagnostic_exit_quote["ask"] if diagnostic_exit_quote else None,
                "entry_bid_size": (
                    diagnostic_entry_quote["bid_size"] if diagnostic_entry_quote else None
                ),
                "entry_ask_size": (
                    diagnostic_entry_quote["ask_size"] if diagnostic_entry_quote else None
                ),
                "exit_bid_size": (
                    diagnostic_exit_quote["bid_size"] if diagnostic_exit_quote else None
                ),
                "exit_ask_size": (
                    diagnostic_exit_quote["ask_size"] if diagnostic_exit_quote else None
                ),
                "entry_spread_bps": (
                    20_000.0 * (diagnostic_entry_quote["ask"] - diagnostic_entry_quote["bid"])
                    / (diagnostic_entry_quote["ask"] + diagnostic_entry_quote["bid"])
                    if diagnostic_entry_quote
                    and diagnostic_entry_quote["bid"] > 0.0
                    and diagnostic_entry_quote["ask"] >= diagnostic_entry_quote["bid"] else None
                ),
                "exit_spread_bps": (
                    20_000.0 * (diagnostic_exit_quote["ask"] - diagnostic_exit_quote["bid"])
                    / (diagnostic_exit_quote["ask"] + diagnostic_exit_quote["bid"])
                    if diagnostic_exit_quote
                    and diagnostic_exit_quote["bid"] > 0.0
                    and diagnostic_exit_quote["ask"] >= diagnostic_exit_quote["bid"] else None
                ),
                "entry_short_sale_restricted": (
                    diagnostic_entry_quote["short_sale_restricted"]
                    if diagnostic_entry_quote else None
                ),
                "entry_quote_status": entry_status,
                "exit_quote_status": exit_status,
                "shares": shares,
                "target_entry_price": target_entry_price,
                "target_shares": target_shares,
                "displayed_size_covers_target": displayed_size_covers_target,
                "target_entry_notional_usd": target_entry_notional,
                "realized_entry_notional_usd": realized_entry_notional,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "status": status,
                "net_return_contribution": None,
            }
            if status == "ok":
                direction = -1.0 if row.side == "short" else 1.0
                entry_notional = shares * entry_price
                exit_notional = shares * exit_price
                pnl = direction * shares * (exit_price - entry_price)
                pnl -= fee_rate * (entry_notional + exit_notional)
                if row.side == "short":
                    pnl -= borrow_daily * entry_notional
                contribution = pnl / equity
                record["net_return_contribution"] = float(contribution)
                session_return += contribution
            elif status != "zero_target_shares":
                unresolved += 1
            session_trades.append(record)

        trade_rows.extend(session_trades)
        date_label = session.date().isoformat()
        if unresolved:
            if first_unresolved_date is None:
                first_unresolved_date = date_label
            daily_rows.append({
                "date": date_label, "daily_return": None,
                "equity_multiple": equity / starting_capital,
                "scored_positions": len(group) - unresolved,
                "unresolved_positions": unresolved,
                "target_gross_entry_notional_usd": target_gross_entry_notional,
                "realized_gross_entry_notional_usd": session_realized_entry_notional,
            })
            continue
        quote_complete_sessions += 1
        if first_unresolved_date is not None:
            # Keep auditing later quote windows and cap notionals, but do not
            # compound a path across a missing order or report a daily return
            # whose account equity is no longer known.
            daily_rows.append({
                "date": date_label, "daily_return": None,
                "equity_multiple": equity / starting_capital,
                "scored_positions": len(group), "unresolved_positions": 0,
                "target_gross_entry_notional_usd": target_gross_entry_notional,
                "realized_gross_entry_notional_usd": session_realized_entry_notional,
            })
            continue
        if session_return <= -1.0:
            insolvency_date = date_label
            daily_rows.append({
                "date": date_label, "daily_return": float(session_return),
                "equity_multiple": 0.0, "scored_positions": len(group),
                "unresolved_positions": 0,
                "target_gross_entry_notional_usd": target_gross_entry_notional,
                "realized_gross_entry_notional_usd": session_realized_entry_notional,
            })
            break
        equity *= 1.0 + session_return
        daily_returns.append(float(session_return))
        daily_rows.append({
            "date": date_label, "daily_return": float(session_return),
            "equity_multiple": equity / starting_capital,
            "scored_positions": len(group), "unresolved_positions": 0,
            "target_gross_entry_notional_usd": target_gross_entry_notional,
            "realized_gross_entry_notional_usd": session_realized_entry_notional,
        })

    complete = (
        first_unresolved_date is None and insolvency_date is None
        and len(daily_rows) == positions.fill_timestamp.nunique()
    )
    summary = {
        "status": (
            "quote_complete_counterfactual" if complete else
            "account_insolvent" if insolvency_date is not None else
            "unscored_incomplete_quote_coverage"
        ),
        "quote_complete": bool(complete),
        "first_unresolved_date": first_unresolved_date,
        "insolvency_date": insolvency_date,
        "position_sessions_in_input": int(positions.fill_timestamp.nunique()),
        "position_sessions_scored": int(len(daily_returns)),
        "position_sessions_with_complete_order_quotes": int(quote_complete_sessions),
        "position_rows_in_input": int(len(positions)),
        "position_rows_scored": int(sum(row["status"] in {"ok", "zero_target_shares"} for row in trade_rows)),
        "orders_with_two_sided_size_diagnostic": int(sum(
            row["displayed_size_covers_target"] is not None for row in trade_rows
        )),
        "orders_with_sufficient_top_size": int(sum(
            row["displayed_size_covers_target"] is True for row in trade_rows
        )),
        "orders_with_top_size_shortfall": int(sum(
            row["displayed_size_covers_target"] is False for row in trade_rows
        )),
        "unresolved_order_rows": int(sum(row["status"] not in {"ok", "zero_target_shares"} for row in trade_rows)),
        "position_status_counts": _status_counts([row["status"] for row in trade_rows]),
        "entry_quote_status_counts": _status_counts([
            row["entry_quote_status"] for row in trade_rows
        ]),
        "exit_quote_status_counts": _status_counts([
            row["exit_quote_status"] for row in trade_rows
        ]),
        "unprocessed_position_rows": int(len(positions) - len(trade_rows)),
        "max_target_gross_entry_notional_usd": float(max(
            (row["target_gross_entry_notional_usd"] for row in daily_rows), default=0.0,
        )),
        "max_realized_gross_entry_notional_usd": float(max(
            (row["realized_gross_entry_notional_usd"] for row in daily_rows), default=0.0,
        )),
        "sessions_hard_cap_bound": int(cap_binding_sessions),
        "starting_capital_usd": float(starting_capital),
        "ending_equity_usd": float(equity) if complete else None,
        "metrics": _metrics_if_complete(daily_returns, seed=seed, replicates=replicates) if complete else None,
    }
    age_policy = (
        f"Reject snapshots older than {max_quote_age_seconds:g} seconds. "
        if max_quote_age_seconds is not None else
        "Carry the last valid normalized quote state with no age cutoff. "
    )
    result = {
        "protocol": (
            "For each saved position, use the latest normalized consolidated NBBO snapshot strictly before "
            "the configured New York entry/exit timestamps. Longs buy at ask and sell at bid; shorts "
            "sell at bid and cover at ask. " + age_policy + "Reject nonfirm, LULD, crossed, zero-size, or insufficient "
            "top-size orders. Charge the configured fee per side and one session of short borrow. "
            "A Sharpe is emitted only when every position session has complete order quote coverage."
        ),
        "assumptions_and_limits": [
            "NBBO-touch prices are counterfactual reference prices, not confirmed broker fills.",
            "Displayed top size is a snapshot, not a depth, queue, or replenishment model.",
            "No order impact, hidden liquidity, auction execution, buying power, or margin are modeled.",
            "Locate availability, recalls, and broker rejects are not modeled.",
            "The normalized input must map vendor quote conditions to firm and LULD flags correctly.",
            "Entry and exit times are configurable approximations and must match a predeclared live order protocol.",
            (
                "Per-session position weights are scaled pro rata before share rounding when their combined "
                "entry notional would exceed the lower of current equity or the configured hard cap. "
                "Gross leverage is capped at 1x, independent of broker buying power."
                if max_gross_entry_notional_usd is not None else
                "Gross entry notional is capped at current equity (1x); an optional lower hard dollar cap "
                "can be configured."
            ),
            (
                "No quote-age cutoff assumes the normalized TAQ stream contains all state changes and cancels."
                if max_quote_age_seconds is None else
                "Quote snapshots older than the configured age are rejected."
            ),
        ],
        "settings": {
            "timezone": "America/New_York",
            "entry_time": entry_time,
            "exit_time": exit_time,
            "max_quote_age_seconds": (
                None if max_quote_age_seconds is None else float(max_quote_age_seconds)
            ),
            "market_calendar_path": (
                str(Path(market_calendar_path)) if market_calendar_path is not None else None
            ),
            "fee_bps_per_side": float(fee_bps_per_side),
            "borrow_apr": float(borrow_apr),
            "starting_capital_usd": float(starting_capital),
            "max_gross_entry_notional_usd": max_gross_entry_notional_usd,
            "maximum_gross_leverage": 1.0,
            "bootstrap_replicates": int(replicates),
            "seed": int(seed),
        },
        "inputs": {
            "positions_path": str(positions_path),
            "positions_sha256": _file_sha256(positions_path),
            "quotes_path": str(quotes_path),
            "quotes_sha256": _file_sha256(quotes_path),
            "market_calendar_sha256": (
                _file_sha256(Path(market_calendar_path))
                if market_calendar_path is not None else None
            ),
        },
        "summary": summary,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(daily_rows).to_csv(output_path.with_name(f"{output_path.stem}_daily.csv"), index=False)
    pd.DataFrame(trade_rows).to_csv(output_path.with_name(f"{output_path.stem}_orders.csv"), index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--starting-capital", type=float, default=10_000.0)
    parser.add_argument("--max-gross-entry-notional-usd", type=float, default=None)
    parser.add_argument("--market-calendar", type=Path, default=None)
    parser.add_argument("--fee-bps-per-side", type=float, default=5.0)
    parser.add_argument("--borrow-apr", type=float, default=0.05)
    parser.add_argument("--entry-time", default="09:30:05")
    parser.add_argument("--exit-time", default="15:59:55")
    parser.add_argument("--max-quote-age-seconds", type=float, default=2.0)
    parser.add_argument(
        "--allow-persistent-nbbo", action="store_true",
        help="carry the last valid TAQ quote state without an age cutoff (requires complete quote updates)",
    )
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()
    result = run(
        positions_path=args.positions, quotes_path=args.quotes, output_path=args.output,
        starting_capital=args.starting_capital, fee_bps_per_side=args.fee_bps_per_side,
        borrow_apr=args.borrow_apr, entry_time=args.entry_time, exit_time=args.exit_time,
        max_gross_entry_notional_usd=args.max_gross_entry_notional_usd,
        market_calendar_path=args.market_calendar,
        max_quote_age_seconds=(
            None if args.allow_persistent_nbbo else args.max_quote_age_seconds
        ), replicates=args.replicates,
        seed=args.seed,
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()

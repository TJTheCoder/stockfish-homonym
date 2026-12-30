"""Collect Alpaca's free delayed SIP quotes around frozen portfolio orders.

The Basic market-data plan exposes historical SIP data after a 15-minute delay.
This adapter fetches only short windows around saved entry and exit times. It
exports the best bid/offer updates for the existing quote replay, while leaving
LULD and Rule 201 status unknown because the historical quote endpoint does not
include those status streams. The downstream replay therefore fails closed for
orders that need either missing status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from stockfish_homonym.train.quote_nbbo_replay import _order_time, _read_positions
from stockfish_homonym.train.market_calendar import load_market_calendar, session_exit_time


BASE_URL = "https://data.alpaca.markets/v2/stocks/quotes"
SIZE_IN_SHARES_FROM = pd.Timestamp("2025-11-03", tz="America/New_York")
OUTPUT_COLUMNS = [
    "timestamp", "symbol", "sequence", "bid", "bid_size", "ask", "ask_size",
    "firm", "luld", "short_sale_restricted", "raw_conditions", "bid_exchange",
    "ask_exchange", "size_unit_interpretation",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _timestamp_string(value: pd.Timestamp) -> str:
    return value.tz_convert("UTC").isoformat().replace("+00:00", "Z")


def _condition_is_regular(record: dict) -> bool:
    conditions = record.get("c")
    if not isinstance(conditions, list) or not conditions:
        return False
    normalized = [str(value).strip().upper() for value in conditions]
    # A one-item flag applies to both sides; a two-item response maps to bid,
    # then ask. Only regular, two-sided-open quotes pass this conservative gate.
    return normalized in (["R"], ["R", "R"])


class _RequestGate:
    """Keep requests below Alpaca Basic's documented 200 requests/minute."""

    def __init__(self, interval_seconds: float = 0.32) -> None:
        self.interval_seconds = interval_seconds
        self._next_request_at = 0.0

    def wait(self) -> None:
        current = time.monotonic()
        if current < self._next_request_at:
            time.sleep(self._next_request_at - current)
            current = time.monotonic()
        self._next_request_at = current + self.interval_seconds


def _convert_size(raw: object, *, trade_date: pd.Timestamp) -> tuple[int, str]:
    try:
        numeric = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Alpaca quote sizes must be numeric") from exc
    if not np.isfinite(numeric) or numeric < 0 or numeric % 1 != 0:
        raise ValueError("Alpaca quote sizes must be finite nonnegative integers")
    if trade_date >= SIZE_IN_SHARES_FROM:
        return int(numeric), "shares"
    # Before the SEC's 2025-11-03 size-unit change, Alpaca reported round-lot
    # counts without the per-security round-lot size. Preserve the count as a
    # strict lower bound in share units, so capacity checks cannot overstate it.
    return int(numeric), "pre-2025-11-03 round-lot count used as lower-bound shares"


def _request_page(
    *, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp,
    asof: str, key_id: str, secret: str, page_token: str | None,
    timeout_seconds: float, max_retries: int, request_gate: _RequestGate,
) -> dict:
    params: dict[str, object] = {
        "symbols": ",".join(symbols), "start": _timestamp_string(start),
        "end": _timestamp_string(end), "feed": "sip", "sort": "asc",
        "limit": 10_000, "asof": asof,
    }
    if page_token:
        params["page_token"] = page_token
    headers = {
        "APCA-API-KEY-ID": key_id,
        "APCA-API-SECRET-KEY": secret,
    }
    for attempt in range(max_retries + 1):
        request_gate.wait()
        try:
            response = requests.get(
                BASE_URL, params=params, headers=headers, timeout=timeout_seconds,
            )
        except requests.RequestException:
            if attempt >= max_retries:
                raise RuntimeError("Alpaca SIP quote request failed after retries") from None
            time.sleep(min(30.0, 2.0 ** attempt))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Alpaca SIP quote request failed with HTTP {response.status_code}"
                )
            retry_after = response.headers.get("Retry-After")
            try:
                if retry_after:
                    delay = min(60.0, max(0.0, float(retry_after)))
                elif response.status_code == 429:
                    delay = 60.0
                else:
                    delay = min(30.0, 2.0 ** attempt)
            except (TypeError, ValueError):
                delay = 60.0 if response.status_code == 429 else min(30.0, 2.0 ** attempt)
            time.sleep(delay)
            continue
        if response.status_code != 200:
            # Never include response text: vendors may echo request metadata.
            raise RuntimeError(
                f"Alpaca SIP quote request rejected with HTTP {response.status_code}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("Alpaca returned invalid quote JSON") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("quotes"), dict):
            raise RuntimeError("Alpaca returned an invalid multi-symbol quote response")
        return payload
    raise RuntimeError("Alpaca SIP quote request did not complete")


def _collect_window(
    *, symbols: list[str], target: pd.Timestamp, max_quote_age_seconds: float,
    key_id: str, secret: str, symbols_per_request: int, timeout_seconds: float,
    max_retries: int, request_gate: _RequestGate,
) -> list[dict]:
    start = target - pd.Timedelta(seconds=max_quote_age_seconds)
    end = target - pd.Timedelta(nanoseconds=1)
    if end <= start:
        raise ValueError("quote window must have positive width")
    all_rows: list[dict] = []
    for first in range(0, len(symbols), symbols_per_request):
        batch = symbols[first:first + symbols_per_request]
        # The local price panel normalizes share classes to a hyphen, while
        # Alpaca's data API expects the canonical dotted symbol (for example,
        # BRK.B). Responses are normalized back to the local convention below.
        api_batch = [symbol.replace("-", ".") for symbol in batch]
        page_token: str | None = None
        seen_tokens: set[str] = set()
        while True:
            payload = _request_page(
                symbols=api_batch, start=start, end=end, asof=target.date().isoformat(),
                key_id=key_id, secret=secret, page_token=page_token,
                timeout_seconds=timeout_seconds, max_retries=max_retries,
                request_gate=request_gate,
            )
            for symbol, quotes in payload["quotes"].items():
                normalized_symbol = str(symbol).strip().upper().replace(".", "-")
                if normalized_symbol not in batch or not isinstance(quotes, list):
                    raise RuntimeError("Alpaca returned an unexpected symbol or quote list")
                for quote in quotes:
                    try:
                        timestamp = pd.Timestamp(quote["t"])
                        if timestamp.tzinfo is None:
                            raise ValueError
                        timestamp = timestamp.tz_convert("America/New_York")
                        bid, ask = float(quote["bp"]), float(quote["ap"])
                        bid_size, bid_units = _convert_size(quote["bs"], trade_date=target)
                        ask_size, ask_units = _convert_size(quote["as"], trade_date=target)
                    except (KeyError, TypeError, ValueError) as exc:
                        raise RuntimeError("Alpaca returned a malformed SIP quote") from exc
                    if timestamp < start or timestamp >= target or timestamp > end:
                        raise RuntimeError("Alpaca returned a quote outside the requested time window")
                    if not all(np.isfinite(value) for value in (bid, ask)) or bid < 0 or ask < 0:
                        raise RuntimeError("Alpaca returned invalid SIP quote prices")
                    if bid_units != ask_units:
                        raise RuntimeError("Alpaca returned inconsistent quote-size units")
                    conditions = quote.get("c", [])
                    all_rows.append({
                        "timestamp": timestamp, "symbol": normalized_symbol,
                        "bid": bid, "bid_size": bid_size, "ask": ask,
                        "ask_size": ask_size, "firm": _condition_is_regular(quote),
                        # Historical quotes do not provide LULD or Reg SHO state.
                        "luld": None, "short_sale_restricted": None,
                        "raw_conditions": json.dumps(conditions, separators=(",", ":")),
                        "bid_exchange": str(quote.get("bx", "")),
                        "ask_exchange": str(quote.get("ax", "")),
                        "size_unit_interpretation": bid_units,
                    })
            page_token = payload.get("next_page_token")
            if page_token is None:
                break
            if not isinstance(page_token, str) or not page_token or page_token in seen_tokens:
                raise RuntimeError("Alpaca returned an invalid or repeating pagination token")
            seen_tokens.add(page_token)
    return all_rows


def run(
    *, positions_path: Path, output_path: Path, entry_time: str = "09:30:05",
    exit_time: str = "15:59:55", max_quote_age_seconds: float = 2.0,
    symbols_per_request: int = 50, timeout_seconds: float = 30.0,
    max_retries: int = 4, key_id: str | None = None,
    secret_key: str | None = None, now_utc: pd.Timestamp | None = None,
    request_interval_seconds: float = 0.32,
    market_calendar_path: Path | None = None,
) -> dict:
    positions_path, output_path = Path(positions_path), Path(output_path)
    manifest_path = output_path.with_suffix(output_path.suffix + ".json")
    if not np.isfinite(max_quote_age_seconds) or max_quote_age_seconds <= 0:
        raise ValueError("max quote age must be finite and positive")
    if not 1 <= symbols_per_request <= 200:
        raise ValueError("symbols per request must be between 1 and 200")
    if (not np.isfinite(timeout_seconds) or timeout_seconds <= 0
            or not np.isfinite(request_interval_seconds) or request_interval_seconds < 0
            or max_retries < 0):
        raise ValueError(
            "timeout must be finite and positive, request interval finite and nonnegative, "
            "and retry count nonnegative"
        )
    resolved_positions = positions_path.resolve()
    if resolved_positions in {output_path.resolve(), manifest_path.resolve()}:
        raise ValueError(
            "quote output and manifest paths must differ from the frozen positions input"
        )
    api_key = key_id or os.environ.get("APCA_API_KEY_ID")
    secret = secret_key or os.environ.get("APCA_API_SECRET_KEY")
    if not api_key or not secret:
        raise RuntimeError(
            "Alpaca SIP data requires APCA_API_KEY_ID and APCA_API_SECRET_KEY; "
            "the Basic data plan is free and returns historical SIP data with a 15-minute delay"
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
    targets: list[tuple[pd.Timestamp, str, list[str]]] = []
    for session, group in positions.groupby("fill_timestamp", sort=True):
        for clock_time in (entry_time, exit_times[pd.Timestamp(session)]):
            target = _order_time(pd.Timestamp(session), clock_time)
            targets.append((target, clock_time, sorted(group.symbol.astype(str).unique())))
    now = now_utc if now_utc is not None else _utc_now()
    if pd.isna(now) or now.tzinfo is None:
        raise ValueError("now_utc must be a valid timezone-aware timestamp")
    latest_order = max(target for target, _, _ in targets).tz_convert("UTC")
    if latest_order > now.tz_convert("UTC") - pd.Timedelta(minutes=15):
        raise ValueError("free Alpaca SIP history requires every order time to be at least 15 minutes old")

    snapshots: list[dict] = []
    request_gate = _RequestGate(request_interval_seconds)
    for target, _, symbols in targets:
        snapshots.extend(_collect_window(
            symbols=symbols, target=target,
            max_quote_age_seconds=max_quote_age_seconds,
            key_id=api_key, secret=secret,
            symbols_per_request=symbols_per_request,
            timeout_seconds=timeout_seconds, max_retries=max_retries,
            request_gate=request_gate,
        ))
    normalized = pd.DataFrame(snapshots, columns=OUTPUT_COLUMNS)
    if not normalized.empty:
        normalized = normalized.sort_values(
            ["symbol", "timestamp"], kind="stable",
        ).reset_index(drop=True)
        normalized["sequence"] = normalized.groupby(
            ["symbol", "timestamp"], sort=False,
        ).cumcount().astype("int64")
        normalized = normalized.drop_duplicates(
            ["symbol", "timestamp", "sequence"], keep="last",
        )
        normalized = normalized.sort_values(
            ["symbol", "timestamp", "sequence"], kind="stable",
        )
    else:
        normalized["sequence"] = pd.Series(dtype="int64")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)

    row_targets = []
    for position in positions.itertuples(index=False):
        session = pd.Timestamp(position.fill_timestamp)
        for clock_time in (entry_time, exit_times[session]):
            target = _order_time(session, clock_time)
            row_targets.append((str(position.symbol), target))
    covered = 0
    if not normalized.empty:
        by_symbol = {str(symbol): group for symbol, group in normalized.groupby("symbol", sort=False)}
        for symbol, target in row_targets:
            group = by_symbol.get(symbol)
            if group is None:
                continue
            times = pd.DatetimeIndex(group.timestamp)
            index = int(times.searchsorted(target, side="left") - 1)
            if index >= 0 and (target - times[index]).total_seconds() <= max_quote_age_seconds:
                covered += 1
    manifest = {
        "provider": "Alpaca historical SIP quotes (Basic plan, 15-minute delayed)",
        "feed": "sip",
        "positions_path": str(positions_path),
        "positions_sha256": _sha256(positions_path),
        "output_path": str(output_path),
        "output_sha256": _sha256(output_path),
        "market_calendar_path": (
            str(Path(market_calendar_path)) if market_calendar_path is not None else None
        ),
        "market_calendar_sha256": (
            _sha256(Path(market_calendar_path)) if market_calendar_path is not None else None
        ),
        "sessions": int(len(sessions)),
        "position_rows": int(len(positions)),
        "target_order_snapshots": int(len(row_targets)),
        "quote_updates_returned": int(len(normalized)),
        "target_windows_with_recent_quote": int(covered),
        "target_window_coverage": float(covered / len(row_targets)) if row_targets else 0.0,
        "max_quote_age_seconds": float(max_quote_age_seconds),
        "start": str(sessions.min().date()),
        "end": str(sessions.max().date()),
        "limitations": [
            "LULD status is unavailable in the historical quote response and is left unknown.",
            "Rule 201 short-sale-restriction state is unavailable in the historical quote response and is left unknown.",
            "The downstream quote replay fails closed when either required status is unknown.",
            "NBBO touch prices and displayed top size are not confirmed broker fills or depth-of-book execution.",
            "Before 2025-11-03, quote sizes are returned as round-lot counts; these are retained as a conservative lower bound, not reconstructed share counts.",
            "Historical symbol identity, corporate actions, and survivorship must be audited separately.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--entry-time", default="09:30:05")
    parser.add_argument("--exit-time", default="15:59:55")
    parser.add_argument("--max-quote-age-seconds", type=float, default=2.0)
    parser.add_argument("--symbols-per-request", type=int, default=50)
    parser.add_argument("--market-calendar", type=Path, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=4)
    args = parser.parse_args()
    result = run(
        positions_path=args.positions, output_path=args.output,
        entry_time=args.entry_time, exit_time=args.exit_time,
        max_quote_age_seconds=args.max_quote_age_seconds,
        symbols_per_request=args.symbols_per_request,
        timeout_seconds=args.timeout_seconds, max_retries=args.max_retries,
        market_calendar_path=args.market_calendar,
    )
    print(json.dumps({
        "provider": result["provider"],
        "position_rows": result["position_rows"],
        "target_window_coverage": result["target_window_coverage"],
        "output_path": result["output_path"],
    }, indent=2))


if __name__ == "__main__":
    main()

"""Intraday OHLCV ingestion for reproducible bar-level research.

The canonical file is long-form CSV with columns
``timestamp,symbol,open,high,low,close,volume``. Timestamps are normalized to
naive America/New_York time after parsing so session boundaries are explicit.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Callable
import time
from urllib.parse import quote, urlsplit

import numpy as np
import pandas as pd

BAR_COLUMNS = ("open", "high", "low", "close", "volume")
REQUIRED_COLUMNS = ("timestamp", "symbol", *BAR_COLUMNS)
CSV_READ_CHUNK_ROWS = 250_000


def valid_ohlcv_mask(frame: pd.DataFrame) -> pd.Series:
    """Return rows with valid OHLC and, when present, volume values.

    Raw CSV readers that work on selected symbols use this mask to apply the
    same malformed-bar quarantine as the canonical intraday loader. Invalid
    rows are omitted so downstream price lookups treat them as unavailable.
    """
    ohlc_columns = ("open", "high", "low", "close")
    missing = sorted(set(ohlc_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"OHLC frame is missing required columns: {missing}")
    columns = list(ohlc_columns)
    if "volume" in frame.columns:
        columns.append("volume")
    numeric = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)
    signs = np.asarray(
        (numeric["open"] > 0) & (numeric["high"] > 0) & (numeric["low"] > 0)
        & (numeric["close"] > 0)
    ).copy()
    if "volume" in numeric:
        signs &= (numeric["volume"] >= 0).to_numpy()
    prices = numeric.loc[:, ["open", "high", "low", "close"]].to_numpy(dtype=np.float64)
    tolerance = np.maximum(1.0, np.max(np.abs(prices), axis=1)) * 1e-12
    expected_high = numeric.loc[:, ["open", "low", "close"]].max(axis=1).to_numpy()
    expected_low = numeric.loc[:, ["open", "high", "close"]].min(axis=1).to_numpy()
    bounds = (
        (numeric["high"].to_numpy() + tolerance >= expected_high)
        & (numeric["low"].to_numpy() - tolerance <= expected_low)
    )
    return pd.Series(finite & signs & bounds, index=frame.index)


def _normalize_intraday_frame(frame: pd.DataFrame, *, timezone_name: str = "America/New_York",
                              regular_hours_only: bool = True,
                              allow_empty: bool = False) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Intraday data is missing required columns: {missing}")
    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    raw_timestamp = result["timestamp"].astype(str)
    parsed = pd.to_datetime(raw_timestamp, errors="coerce", utc=True)
    if parsed.isna().any():
        raise ValueError("Intraday data contains invalid timestamps")
    explicit_zone = raw_timestamp.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", case=False, regex=True)
    if explicit_zone.all():
        parsed = parsed.dt.tz_convert(timezone_name)
    elif explicit_zone.any():
        raise ValueError("Intraday timestamps must be consistently timezone-aware or timezone-naive")
    else:
        # Canonical naive files mean local exchange time, not UTC.
        parsed = pd.to_datetime(raw_timestamp, errors="coerce")
        parsed = parsed.dt.tz_localize(timezone_name, ambiguous="infer", nonexistent="shift_forward")
    result["timestamp"] = parsed.dt.tz_convert(timezone_name).dt.tz_localize(None)
    result["symbol"] = result["symbol"].astype(str).str.strip().str.upper()
    if (result["symbol"] == "").any():
        raise ValueError("Intraday data contains empty symbols")
    for name in BAR_COLUMNS:
        result[name] = pd.to_numeric(result[name], errors="coerce")
    rows_input = len(result)
    missing_numeric = result.loc[:, BAR_COLUMNS].isna().any(axis=1)
    dropped_missing_numeric = int(missing_numeric.sum())
    result = result.loc[~missing_numeric].copy()
    finite = np.isfinite(result.loc[:, list(BAR_COLUMNS)].to_numpy(dtype=np.float64)).all(axis=1)
    if not finite.all():
        raise ValueError(
            f"Intraday data contains {int((~finite).sum())} non-finite OHLCV rows"
        )
    valid_signs = ((result["open"] > 0) & (result["high"] > 0)
                   & (result["low"] > 0) & (result["close"] > 0)
                   & (result["volume"] >= 0))
    dropped_invalid_signs = int((~valid_signs).sum())
    result = result.loc[valid_signs].copy()
    inconsistent_ohlc = ~valid_ohlcv_mask(result).to_numpy()
    dropped_impossible_ohlc = int(inconsistent_ohlc.sum())
    result = result.loc[~inconsistent_ohlc].copy()
    rows_before_session_filter = len(result)
    if regular_hours_only:
        clock = result["timestamp"].dt.time
        result = result.loc[(clock >= pd.Timestamp("09:30").time())
                            & (clock <= pd.Timestamp("16:00").time())]
    if result.duplicated(["timestamp", "symbol"]).any():
        duplicates = int(result.duplicated(["timestamp", "symbol"]).sum())
        raise ValueError(f"Intraday data has {duplicates} duplicate symbol/timestamp rows")
    result = result.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    if result.empty and not allow_empty:
        raise ValueError("Intraday data contains no usable regular-session bars")
    result.attrs["validation"] = {
        "input_rows": int(rows_input),
        "missing_numeric_rows_dropped": dropped_missing_numeric,
        "nonpositive_price_or_negative_volume_rows_dropped": dropped_invalid_signs,
        "impossible_ohlc_rows_dropped": dropped_impossible_ohlc,
        "outside_regular_hours_rows_dropped": int(rows_before_session_filter - len(result)),
        "validated_rows": int(len(result)),
    }
    return result


def resample_intraday_bars(
    frame: pd.DataFrame, calendar: pd.DataFrame | list[dict], *,
    interval_minutes: int = 15, timezone_name: str = "America/New_York",
) -> pd.DataFrame:
    """Aggregate minute bars inside each official session, including early closes.

    Calendar rows must contain ``date``, ``open``, and ``close`` values. Bars
    at or after the session close are discarded before aggregation, so the
    final output bar ends at the official close and cannot create a simulated
    after-hours fill.
    """
    if isinstance(interval_minutes, bool) or not isinstance(interval_minutes, int) or interval_minutes < 1:
        raise ValueError("interval_minutes must be a positive integer")
    calendar_frame = pd.DataFrame(calendar)
    missing_calendar = sorted({"date", "open", "close"} - set(calendar_frame.columns))
    if missing_calendar:
        raise ValueError(f"Calendar is missing required columns: {missing_calendar}")
    calendar_frame = calendar_frame.loc[:, ["date", "open", "close"]].copy()
    calendar_frame["date"] = pd.to_datetime(calendar_frame["date"], errors="coerce").dt.normalize()
    if calendar_frame.date.isna().any() or calendar_frame.date.duplicated().any():
        raise ValueError("Calendar dates must be valid and unique")

    def parse_minute(value: object) -> int:
        if not isinstance(value, str):
            value = str(value)
        parts = value.strip().split(":")
        if len(parts) < 2:
            raise ValueError("Calendar open and close values must use HH:MM format")
        try:
            hour, minute = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError("Calendar open and close values must use HH:MM format") from exc
        if not (0 <= hour < 24 and 0 <= minute < 60):
            raise ValueError("Calendar open and close times must be valid clock values")
        return hour * 60 + minute

    calendar_frame["_open_minute"] = calendar_frame.open.map(parse_minute)
    calendar_frame["_close_minute"] = calendar_frame.close.map(parse_minute)
    if (calendar_frame._open_minute >= calendar_frame._close_minute).any():
        raise ValueError("Every calendar session must open before it closes")

    normalized = _normalize_intraday_frame(
        frame, timezone_name=timezone_name, regular_hours_only=False,
    )
    session = normalized.timestamp.dt.normalize()
    calendar_index = calendar_frame.set_index("date")
    open_minute = session.map(calendar_index._open_minute)
    close_minute = session.map(calendar_index._close_minute)
    clock_minute = normalized.timestamp.dt.hour * 60 + normalized.timestamp.dt.minute
    in_session = (
        open_minute.notna() & close_minute.notna()
        & clock_minute.ge(open_minute) & clock_minute.lt(close_minute)
    )
    regular = normalized.loc[in_session].copy()
    if regular.empty:
        raise ValueError("No intraday bars fall inside the supplied market calendar")
    regular_open_minute = open_minute.loc[in_session].astype(np.int64)
    regular_clock_minute = clock_minute.loc[in_session].astype(np.int64)
    bucket_minute = regular_open_minute + (
        (regular_clock_minute - regular_open_minute) // interval_minutes
    ) * interval_minutes
    regular["_bucket"] = (
        regular.timestamp.dt.normalize() + pd.to_timedelta(bucket_minute, unit="m")
    )
    aggregated = (
        regular.groupby(["symbol", "_bucket"], sort=False, as_index=False)
        .agg(
            open=("open", "first"), high=("high", "max"),
            low=("low", "min"), close=("close", "last"),
            volume=("volume", "sum"),
        )
        .rename(columns={"_bucket": "timestamp"})
    )
    aggregated = aggregated.loc[:, list(REQUIRED_COLUMNS)]
    aggregated = _normalize_intraday_frame(
        aggregated, timezone_name=timezone_name, regular_hours_only=False,
    )
    early_close_dates = calendar_frame.loc[
        calendar_frame._close_minute - calendar_frame._open_minute < 390, "date"
    ].dt.strftime("%Y-%m-%d").tolist()
    aggregated.attrs["calendar_resampling"] = {
        "interval_minutes": interval_minutes,
        "input_rows": int(len(normalized)),
        "input_rows_dropped_outside_calendar_session": int(len(normalized) - len(regular)),
        "rows_inside_calendar_sessions": int(len(regular)),
        "output_rows": int(len(aggregated)),
        "symbols": int(aggregated.symbol.nunique()),
        "sessions": int(aggregated.timestamp.dt.normalize().nunique()),
        "calendar_sessions": int(len(calendar_frame)),
        "early_close_dates": early_close_dates,
        "bar_validation": dict(aggregated.attrs.get("validation", {})),
    }
    return aggregated


def load_intraday_bars(path: str | Path, *, symbols: list[str] | None = None,
                       start: str | None = None, end: str | None = None,
                       timezone_name: str = "America/New_York",
                       regular_hours_only: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load and validate a long-form intraday OHLCV CSV plus a source manifest."""
    path = Path(path)
    fetch_manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    fetch_manifest = json.loads(fetch_manifest_path.read_text()) if fetch_manifest_path.exists() else {}
    filter_regular_hours = regular_hours_only and fetch_manifest.get("interval") != "1d"
    if symbols:
        requested = {str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()}
        validation_totals = {
            "input_rows": 0,
            "missing_numeric_rows_dropped": 0,
            "nonpositive_price_or_negative_volume_rows_dropped": 0,
            "impossible_ohlc_rows_dropped": 0,
            "outside_regular_hours_rows_dropped": 0,
            "validated_rows": 0,
        }
        pieces = []
        for chunk in pd.read_csv(path, chunksize=CSV_READ_CHUNK_ROWS):
            if "symbol" not in chunk.columns:
                raise ValueError("Intraday data is missing the symbol column")
            row_symbols = chunk["symbol"].astype(str).str.strip().str.upper()
            selected = chunk.loc[row_symbols.isin(requested)]
            if selected.empty:
                continue
            normalized = _normalize_intraday_frame(
                selected, timezone_name=timezone_name,
                regular_hours_only=filter_regular_hours,
                allow_empty=True,
            )
            counts = normalized.attrs.get("validation", {})
            for name in validation_totals:
                validation_totals[name] += int(counts.get(name, 0))
            if not normalized.empty:
                pieces.append(normalized)
        if not pieces:
            raise ValueError("No intraday bars remain after the requested filters")
        frame = pd.concat(pieces, ignore_index=True)
        if frame.duplicated(["timestamp", "symbol"]).any():
            duplicates = int(frame.duplicated(["timestamp", "symbol"]).sum())
            raise ValueError(f"Intraday data has {duplicates} duplicate symbol/timestamp rows")
        frame = frame.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
        frame.attrs["validation"] = validation_totals
    else:
        frame = _normalize_intraday_frame(pd.read_csv(path), timezone_name=timezone_name,
                                          regular_hours_only=filter_regular_hours)
    if start:
        frame = frame.loc[frame.timestamp >= pd.Timestamp(start)]
    if end:
        frame = frame.loc[frame.timestamp < pd.Timestamp(end)]
    if frame.empty:
        raise ValueError("No intraday bars remain after the requested filters")
    payload = {
        "source_file": str(path.resolve()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "timezone": timezone_name,
        "regular_hours_only": bool(filter_regular_hours),
        "start": str(frame.timestamp.min()),
        "end": str(frame.timestamp.max()),
        "symbols": int(frame.symbol.nunique()),
        "rows": int(len(frame)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bar_validation": frame.attrs.get("validation", {}),
    }
    if fetch_manifest:
        payload["fetch_manifest"] = fetch_manifest
    return frame, payload


def load_symbol_list(path: str | Path, *, benchmark: str | None = None
                     ) -> tuple[list[str], dict]:
    """Read an explicit ticker roster and return a reproducible filter manifest."""
    path = Path(path)
    raw = path.read_bytes()
    symbols = {
        line.strip().upper()
        for line in raw.decode("utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not symbols:
        raise ValueError(f"Symbol filter file has no tickers: {path}")
    file_symbol_count = len(symbols)
    benchmark_symbol = str(benchmark).strip().upper() if benchmark else None
    benchmark_added = bool(benchmark_symbol and benchmark_symbol not in symbols)
    if benchmark:
        symbols.add(benchmark_symbol)
    manifest = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "file_symbol_count": file_symbol_count,
        "requested_symbol_count_including_benchmark": len(symbols),
        "benchmark_added": benchmark_added,
    }
    return sorted(symbols), manifest


def download_yfinance_intraday(symbols: list[str], *, interval: str = "60m",
                               period: str = "2y", batch_size: int = 40,
                               timezone_name: str = "America/New_York",
                               start: str | None = None,
                               end: str | None = None) -> pd.DataFrame:
    """Download split/dividend-adjusted Yahoo OHLCV bars as a convenience.

    Yahoo limits sub-hour bars to 60 days. Hourly bars are available for up to
    roughly two years, which provides a longer (though still incomplete and
    non-consolidated) research window for session-flat day-trading experiments.
    """
    import yfinance as yf

    if interval not in {"1d", "1m", "2m", "5m", "15m", "30m", "60m", "1h"}:
        raise ValueError(f"Unsupported Yahoo intraday interval: {interval}")
    if (start is None) != (end is None):
        raise ValueError("Yahoo explicit date windows require both start and end")
    if start is not None:
        start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
        if (pd.isna(start_date) or pd.isna(end_date) or start_date >= end_date
                or start_date.tzinfo is not None or end_date.tzinfo is not None):
            raise ValueError("Yahoo start and end must be ordered timezone-naive dates")
    elif interval == "1d" and period not in {"1y", "2y", "5y", "10y", "max"}:
        raise ValueError("Yahoo daily period must be 1y, 2y, 5y, 10y, or max")
    elif start is None and interval in {"1m", "2m", "5m", "15m", "30m"} and period not in {"1d", "5d", "1mo", "2mo"}:
        raise ValueError("Yahoo sub-hour intraday history is limited to about 60 days")
    elif start is None and interval in {"60m", "1h"} and period not in {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y"}:
        raise ValueError("Yahoo hourly intraday period must be between 1 day and 2 years")
    pieces = []
    symbols = list(dict.fromkeys(str(symbol).upper() for symbol in symbols))
    for offset in range(0, len(symbols), batch_size):
        batch = symbols[offset:offset + batch_size]
        request = {
            "interval": interval, "auto_adjust": True, "actions": False,
            "group_by": "ticker", "progress": False, "threads": True,
            "multi_level_index": True,
        }
        if start is None:
            request["period"] = period
        else:
            request["start"] = start_date.date().isoformat()
            request["end"] = end_date.date().isoformat()
        downloaded = yf.download(batch, **request)
        if downloaded.empty:
            continue
        if isinstance(downloaded.columns, pd.MultiIndex):
            level0 = {str(value).lower(): value for value in downloaded.columns.get_level_values(0)}
            level1 = {str(value).lower(): value for value in downloaded.columns.get_level_values(1)}
            for symbol in batch:
                if symbol.lower() in level0:
                    one = downloaded[level0[symbol.lower()]].copy()
                elif symbol.lower() in level1:
                    field_keys = {name: level0[name] for name in BAR_COLUMNS if name in level0}
                    if len(field_keys) != len(BAR_COLUMNS):
                        continue
                    one = pd.DataFrame({name: downloaded[(field_keys[name], level1[symbol.lower()])]
                                        for name in BAR_COLUMNS}, index=downloaded.index)
                else:
                    continue
                one.columns = [str(name).lower() for name in one.columns]
                one = one.reindex(columns=list(BAR_COLUMNS))
                one["timestamp"] = one.index
                one["symbol"] = symbol
                pieces.append(one.reset_index(drop=True))
        elif len(batch) == 1:
            one = downloaded.copy()
            one.columns = [str(name).lower() for name in one.columns]
            one = one.reindex(columns=list(BAR_COLUMNS))
            one["timestamp"] = one.index
            one["symbol"] = batch[0]
            pieces.append(one.reset_index(drop=True))
    if not pieces:
        raise RuntimeError("Yahoo returned no intraday bars for the requested symbols")
    return _normalize_intraday_frame(
        pd.concat(pieces, ignore_index=True), timezone_name=timezone_name,
        regular_hours_only=interval != "1d",
    )


def download_alpaca_sip_intraday(
    symbols: list[str], *, interval: str = "1m", period: str = "5y",
    start: str | None = None, end: str | None = None,
    timezone_name: str = "America/New_York", api_key: str | None = None,
    secret_key: str | None = None, symbols_per_request: int = 50,
    timeout_seconds: float = 30.0, max_retries: int = 4,
    request_interval_seconds: float = 0.32,
    request_gate: Callable[[], None] | None = None,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Fetch split-adjusted historical SIP minute bars from Alpaca.

    The free Basic feed permits historical SIP requests only when the requested
    end is at least 15 minutes old. This returns bars, not quotes or executable
    fills. Use a deliberately small symbol roster for multi-year minute data.
    """
    import requests

    token = api_key or os.environ.get("APCA_API_KEY_ID")
    secret = secret_key or os.environ.get("APCA_API_SECRET_KEY")
    if not token or not secret:
        raise RuntimeError(
            "Alpaca SIP bars require APCA_API_KEY_ID and APCA_API_SECRET_KEY; "
            "the free Basic plan provides historical SIP data with a 15-minute delay"
        )
    if bool(start) != bool(end):
        raise ValueError("Alpaca start and end must be supplied together")
    if not 1 <= symbols_per_request <= 200:
        raise ValueError("symbols per request must be between 1 and 200")
    if (not np.isfinite(timeout_seconds) or timeout_seconds <= 0
            or not np.isfinite(request_interval_seconds) or request_interval_seconds < 0
            or max_retries < 0):
        raise ValueError(
            "timeout must be finite and positive, request interval finite and nonnegative, "
            "and retry count nonnegative"
        )

    interval_text = str(interval).strip().lower()
    match = re.fullmatch(r"([1-9][0-9]*)(m|min|h|hour)s?", interval_text)
    if not match:
        raise ValueError("Alpaca interval must be a positive minute or hour interval")
    multiplier = int(match.group(1))
    unit = match.group(2)
    if unit in {"m", "min"}:
        timeframe = f"{multiplier}Min"
    else:
        timeframe = f"{multiplier}Hour"

    unique_symbols = list(dict.fromkeys(
        str(symbol).strip().upper().replace(".", "-")
        for symbol in symbols if str(symbol).strip()
    ))
    if not unique_symbols:
        raise ValueError("Alpaca SIP download needs at least one symbol")
    if start is None:
        period_match = re.fullmatch(r"([1-9][0-9]*)(y|mo|d)", str(period).lower())
        if not period_match:
            raise ValueError("Alpaca period must be an explicit count of years, months, or days")
        amount, period_unit = int(period_match.group(1)), period_match.group(2)
        end_ts = pd.Timestamp.now(tz=timezone_name).normalize()
        if period_unit == "y":
            start_ts = end_ts - pd.DateOffset(years=amount)
        elif period_unit == "mo":
            start_ts = end_ts - pd.DateOffset(months=amount)
        else:
            start_ts = end_ts - pd.Timedelta(days=amount)
    else:
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        if start_ts.tzinfo is None:
            start_ts = start_ts.tz_localize(timezone_name)
        else:
            start_ts = start_ts.tz_convert(timezone_name)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize(timezone_name)
        else:
            end_ts = end_ts.tz_convert(timezone_name)
    if pd.isna(start_ts) or pd.isna(end_ts) or start_ts >= end_ts:
        raise ValueError("Alpaca start and end must be valid and in ascending order")
    now = now_utc if now_utc is not None else pd.Timestamp.now(tz="UTC")
    if pd.isna(now) or now.tzinfo is None:
        raise ValueError("now_utc must be a valid timezone-aware timestamp")
    if end_ts.tz_convert("UTC") > now.tz_convert("UTC") - pd.Timedelta(minutes=15):
        raise ValueError("free Alpaca SIP history requires the requested end to be at least 15 minutes old")

    base_url = "https://data.alpaca.markets/v2/stocks/bars"
    headers = {
        "APCA-API-KEY-ID": token,
        "APCA-API-SECRET-KEY": secret,
    }
    # Reuse TLS connections for paginated history. A fresh requests.get call
    # creates and closes a Session for every page and makes broad roster pulls
    # needlessly slow.
    request_session = requests.Session()
    records: list[dict] = []
    symbols_without_bars: list[str] = []
    next_request_at = 0.0
    request_count = 0
    for first in range(0, len(unique_symbols), symbols_per_request):
        local_batch = unique_symbols[first:first + symbols_per_request]
        api_batch = [symbol.replace("-", ".") for symbol in local_batch]
        params: dict[str, object] = {
            "symbols": ",".join(api_batch),
            "timeframe": timeframe,
            "start": start_ts.tz_convert("UTC").isoformat().replace("+00:00", "Z"),
            "end": end_ts.tz_convert("UTC").isoformat().replace("+00:00", "Z"),
            "feed": "sip",
            "adjustment": "split",
            "sort": "asc",
            "limit": 10_000,
            "asof": end_ts.date().isoformat(),
        }
        page_token: str | None = None
        seen_tokens: set[str] = set()
        per_symbol_counts = {symbol: 0 for symbol in local_batch}
        while True:
            request_params = dict(params)
            if page_token:
                request_params["page_token"] = page_token
            for attempt in range(max_retries + 1):
                if request_gate is not None:
                    request_gate()
                else:
                    current = time.monotonic()
                    if current < next_request_at:
                        time.sleep(next_request_at - current)
                    next_request_at = time.monotonic() + request_interval_seconds
                try:
                    response = request_session.get(
                        base_url, params=request_params, headers=headers,
                        timeout=timeout_seconds,
                    )
                except requests.RequestException:
                    if attempt >= max_retries:
                        request_session.close()
                        raise RuntimeError("Alpaca SIP bars request failed after retries") from None
                    time.sleep(min(30.0, 2.0 ** attempt))
                    continue
                request_count += 1
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt >= max_retries:
                        request_session.close()
                        raise RuntimeError(
                            f"Alpaca SIP bars request failed with HTTP {response.status_code}"
                        )
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = min(60.0, max(0.0, float(retry_after))) if retry_after else (
                            60.0 if response.status_code == 429 else min(30.0, 2.0 ** attempt)
                        )
                    except (TypeError, ValueError):
                        delay = 60.0 if response.status_code == 429 else min(30.0, 2.0 ** attempt)
                    time.sleep(delay)
                    continue
                if response.status_code != 200:
                    request_session.close()
                    raise RuntimeError(
                        f"Alpaca SIP bars request rejected with HTTP {response.status_code}"
                    )
                try:
                    payload = response.json()
                except ValueError as exc:
                    request_session.close()
                    raise RuntimeError("Alpaca returned invalid SIP bars JSON") from exc
                break
            else:
                raise RuntimeError("Alpaca SIP bars request did not complete")
            if not isinstance(payload, dict) or not isinstance(payload.get("bars"), dict):
                request_session.close()
                raise RuntimeError("Alpaca returned an invalid multi-symbol bars response")
            for response_symbol, bars in payload["bars"].items():
                symbol = str(response_symbol).strip().upper().replace(".", "-")
                if symbol not in per_symbol_counts or not isinstance(bars, list):
                    request_session.close()
                    raise RuntimeError("Alpaca returned an unexpected symbol or bars list")
                for bar in bars:
                    try:
                        timestamp = pd.Timestamp(bar["t"])
                        if timestamp.tzinfo is None:
                            raise ValueError
                        timestamp = timestamp.tz_convert(timezone_name)
                        values = {
                            "open": float(bar["o"]), "high": float(bar["h"]),
                            "low": float(bar["l"]), "close": float(bar["c"]),
                            "volume": float(bar["v"]),
                        }
                    except (KeyError, TypeError, ValueError) as exc:
                        request_session.close()
                        raise RuntimeError("Alpaca returned a malformed SIP bar") from exc
                    if timestamp < start_ts or timestamp > end_ts:
                        request_session.close()
                        raise RuntimeError("Alpaca returned a bar outside the requested time range")
                    # Alpaca's historical bars end bound can be inclusive. The
                    # local interval is [start, end), so discard that boundary
                    # row instead of leaking a bar beyond the requested slice.
                    if timestamp == end_ts:
                        continue
                    if not np.isfinite(list(values.values())).all():
                        request_session.close()
                        raise RuntimeError("Alpaca returned nonfinite SIP bar values")
                    records.append({"timestamp": timestamp, "symbol": symbol, **values})
                    per_symbol_counts[symbol] += 1
            page_token = payload.get("next_page_token")
            if page_token is None:
                break
            if not isinstance(page_token, str) or not page_token or page_token in seen_tokens:
                request_session.close()
                raise RuntimeError("Alpaca returned an invalid or repeating bars pagination token")
            seen_tokens.add(page_token)
        symbols_without_bars.extend(
            symbol for symbol, count in per_symbol_counts.items() if count == 0
        )
    if not records:
        request_session.close()
        raise RuntimeError("Alpaca returned no SIP bars for the requested symbols and dates")
    request_session.close()
    normalized = _normalize_intraday_frame(
        pd.DataFrame.from_records(records), timezone_name=timezone_name,
        regular_hours_only=True,
    )
    normalized.attrs["provider_manifest"] = {
        "provider": "Alpaca historical SIP bars (Basic plan, 15-minute delayed)",
        "feed": "sip",
        "interval": interval_text,
        "timeframe": timeframe,
        "start_requested": start_ts.isoformat(),
        "end_requested": end_ts.isoformat(),
        "symbols_requested": len(unique_symbols),
        "symbols_returned": int(normalized.symbol.nunique()),
        "symbols_without_bars": symbols_without_bars,
        "rows": int(len(normalized)),
        "requests": request_count,
        "price_adjustment": "split-adjusted OHLCV; dividends are not applied",
        "limitations": (
            "SIP OHLCV bars are not quote-level NBBO or executable fills; "
            "the current roster and historical symbol mapping can introduce survivorship and identity bias"
        ),
    }
    return normalized


def download_massive_intraday(
    symbols: list[str], *, interval: str = "60m", period: str = "5y",
    timezone_name: str = "America/New_York", api_key: str | None = None,
    timeout_seconds: float = 30.0, max_retries: int = 5,
) -> pd.DataFrame:
    """Download split-adjusted historical bars from Massive's aggregates API.

    The API key is read from ``MASSIVE_API_KEY`` or the legacy
    ``POLYGON_API_KEY`` environment variable. This endpoint supplies OHLCV
    aggregates, not NBBO quotes or executable fills.
    """
    import requests

    token = api_key or os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")
    if not token:
        raise RuntimeError(
            "Massive data requires MASSIVE_API_KEY (or POLYGON_API_KEY) in the environment"
        )
    if timeout_seconds <= 0 or max_retries < 0:
        raise ValueError("Massive timeout must be positive and retry count non-negative")
    interval = str(interval).lower()
    if interval in {"1h", "60m"}:
        multiplier, timespan = 60, "minute"
    elif interval.endswith("m") and interval[:-1].isdigit():
        multiplier, timespan = int(interval[:-1]), "minute"
    elif interval == "1d":
        multiplier, timespan = 1, "day"
    else:
        raise ValueError("Massive interval must be a minute interval or 1d")
    if multiplier < 1:
        raise ValueError("Massive interval multiplier must be positive")
    match = re.fullmatch(r"([1-9][0-9]*)(y|mo|d)", str(period).lower())
    if not match:
        raise ValueError("Massive period must be an explicit count of years, months, or days")
    amount, unit = int(match.group(1)), match.group(2)
    end = pd.Timestamp.now(tz=timezone_name).normalize()
    if unit == "y":
        start = end - pd.DateOffset(years=amount)
    elif unit == "mo":
        start = end - pd.DateOffset(months=amount)
    else:
        start = end - pd.Timedelta(days=amount)
    start_date, end_date = start.date().isoformat(), end.date().isoformat()
    unique_symbols = list(dict.fromkeys(str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()))
    if not unique_symbols:
        raise ValueError("Massive download needs at least one symbol")

    records: list[dict] = []
    symbols_without_bars: list[str] = []
    allowed_hosts = {"api.massive.com", "api.polygon.io"}
    for symbol in unique_symbols:
        url = (
            f"https://api.massive.com/v2/aggs/ticker/{quote(symbol, safe='')}/range/"
            f"{multiplier}/{timespan}/{start_date}/{end_date}"
        )
        params = {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": token}
        symbol_rows = 0
        seen_urls: set[str] = set()
        while url:
            parsed_url = urlsplit(url)
            if (parsed_url.scheme != "https" or parsed_url.hostname not in allowed_hosts
                    or parsed_url.username is not None or parsed_url.password is not None
                    or parsed_url.fragment):
                raise RuntimeError("Massive returned an unsafe pagination URL")
            if url in seen_urls:
                raise RuntimeError(f"Massive pagination loop detected for {symbol}")
            seen_urls.add(url)
            response = None
            for attempt in range(max_retries + 1):
                try:
                    response = requests.get(url, params=params, timeout=timeout_seconds)
                except requests.RequestException:
                    if attempt >= max_retries:
                        raise RuntimeError(
                            f"Massive transport request failed for {symbol} after {attempt + 1} attempts"
                        ) from None
                    time.sleep(min(30.0, 2.0 ** attempt))
                    continue
                if response.status_code != 429 and response.status_code < 500:
                    break
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"Massive request failed for {symbol} with HTTP {response.status_code}"
                    )
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = min(60.0, max(0.0, float(retry_after))) if retry_after else min(30.0, 2.0 ** attempt)
                except (TypeError, ValueError):
                    delay = min(30.0, 2.0 ** attempt)
                time.sleep(delay)
            if response is None or response.status_code != 200:
                status_code = None if response is None else response.status_code
                raise RuntimeError(f"Massive request failed for {symbol} with HTTP {status_code}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise RuntimeError(f"Massive returned invalid JSON for {symbol}") from exc
            if payload.get("status") not in {"OK", "DELAYED", "NOT_FOUND"}:
                message = str(payload.get("error", payload.get("message", "request rejected")))
                message = message.replace(token, "[redacted]")
                raise RuntimeError(f"Massive rejected {symbol} request: {message[:200]}")
            for row in payload.get("results", []):
                if not all(key in row for key in ("t", "o", "h", "l", "c", "v")):
                    raise RuntimeError(f"Massive returned an incomplete aggregate row for {symbol}")
                records.append({
                    "timestamp": pd.to_datetime(row["t"], unit="ms", utc=True),
                    "symbol": symbol,
                    "open": row["o"], "high": row["h"], "low": row["l"],
                    "close": row["c"], "volume": row["v"],
                })
                symbol_rows += 1
            next_url = payload.get("next_url")
            if next_url:
                if not isinstance(next_url, str):
                    raise RuntimeError(f"Massive returned an invalid pagination URL for {symbol}")
                url = next_url
                params = {"apiKey": token}
            else:
                url = None
                params = {}
        if symbol_rows == 0:
            symbols_without_bars.append(symbol)
    if not records:
        raise RuntimeError("Massive returned no intraday bars for the requested symbols")
    normalized = _normalize_intraday_frame(
        pd.DataFrame.from_records(records), timezone_name=timezone_name,
        regular_hours_only=interval != "1d",
    )
    normalized.attrs["provider_manifest"] = {
        "provider": "Massive aggregates API",
        "interval": interval,
        "period_requested": period,
        "start_requested": start_date,
        "end_requested": end_date,
        "symbols_requested": len(unique_symbols),
        "symbols_returned": int(normalized.symbol.nunique()),
        "symbols_without_bars": symbols_without_bars,
        "price_adjustment": "split-adjusted aggregates",
        "limitations": "OHLCV bars are not NBBO quotes and do not establish executable fills",
    }
    return normalized


def intraday_panels(frame: pd.DataFrame, symbols: list[str], *, benchmark: str = "SPY") -> tuple[pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    """Align canonical bars into field-by-symbol panels on a union timestamp index."""
    symbols = list(dict.fromkeys([str(symbol).upper() for symbol in symbols]))
    all_symbols = list(dict.fromkeys([*symbols, benchmark.upper()]))
    missing = sorted(set(all_symbols) - set(frame.symbol.unique()))
    if missing:
        raise ValueError(f"Intraday panel lacks requested symbols: {missing[:12]}")
    index = pd.DatetimeIndex(sorted(frame.timestamp.unique()), name="timestamp")
    panels = {}
    for field in BAR_COLUMNS:
        panel = frame.pivot(index="timestamp", columns="symbol", values=field)
        panels[field] = panel.reindex(index=index, columns=all_symbols).astype(np.float64)
    return index, panels


def write_intraday_manifest(path: str | Path, manifest: dict) -> None:
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n")

"""Intraday OHLCV ingestion for reproducible bar-level research.

The canonical file is long-form CSV with columns
``timestamp,symbol,open,high,low,close,volume``. Timestamps are normalized to
naive America/New_York time after parsing so session boundaries are explicit.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

BAR_COLUMNS = ("open", "high", "low", "close", "volume")
REQUIRED_COLUMNS = ("timestamp", "symbol", *BAR_COLUMNS)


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
                              regular_hours_only: bool = True) -> pd.DataFrame:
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
    if result.empty:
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


def load_intraday_bars(path: str | Path, *, symbols: list[str] | None = None,
                       start: str | None = None, end: str | None = None,
                       timezone_name: str = "America/New_York",
                       regular_hours_only: bool = True) -> tuple[pd.DataFrame, dict]:
    """Load and validate a long-form intraday OHLCV CSV plus a source manifest."""
    path = Path(path)
    fetch_manifest_path = path.with_suffix(path.suffix + ".manifest.json")
    fetch_manifest = json.loads(fetch_manifest_path.read_text()) if fetch_manifest_path.exists() else {}
    filter_regular_hours = regular_hours_only and fetch_manifest.get("interval") != "1d"
    frame = _normalize_intraday_frame(pd.read_csv(path), timezone_name=timezone_name,
                                      regular_hours_only=filter_regular_hours)
    if symbols:
        requested = {str(symbol).upper() for symbol in symbols}
        frame = frame.loc[frame.symbol.isin(requested)].copy()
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
                               timezone_name: str = "America/New_York") -> pd.DataFrame:
    """Download split/dividend-adjusted Yahoo OHLCV bars as a convenience.

    Yahoo limits sub-hour bars to 60 days. Hourly bars are available for up to
    roughly two years, which provides a longer (though still incomplete and
    non-consolidated) research window for session-flat day-trading experiments.
    """
    import yfinance as yf

    if interval not in {"1d", "1m", "2m", "5m", "15m", "30m", "60m", "1h"}:
        raise ValueError(f"Unsupported Yahoo intraday interval: {interval}")
    if interval == "1d" and period not in {"1y", "2y", "5y", "10y", "max"}:
        raise ValueError("Yahoo daily period must be 1y, 2y, 5y, 10y, or max")
    if interval in {"1m", "2m", "5m", "15m", "30m"} and period not in {"1d", "5d", "1mo", "2mo"}:
        raise ValueError("Yahoo sub-hour intraday history is limited to about 60 days")
    if interval in {"60m", "1h"} and period not in {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y"}:
        raise ValueError("Yahoo hourly intraday period must be between 1 day and 2 years")
    pieces = []
    symbols = list(dict.fromkeys(str(symbol).upper() for symbol in symbols))
    for offset in range(0, len(symbols), batch_size):
        batch = symbols[offset:offset + batch_size]
        downloaded = yf.download(
            batch, period=period, interval=interval, auto_adjust=True,
            actions=False, group_by="ticker", progress=False, threads=True,
            multi_level_index=True,
        )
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

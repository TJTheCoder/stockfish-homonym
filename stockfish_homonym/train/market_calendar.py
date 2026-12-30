"""Validation and close-time helpers for historical US equity sessions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_market_calendar(path: Path, sessions: pd.DatetimeIndex) -> dict[str, str]:
    """Load Alpaca-style calendar rows and require every requested session."""
    path = Path(path)
    try:
        rows = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read market calendar: {path}") from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError("market calendar must be a nonempty JSON array")
    calendar: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or not {"date", "open", "close"}.issubset(row):
            raise ValueError("market calendar rows need date, open, and close fields")
        date = pd.Timestamp(row["date"])
        if pd.isna(date):
            raise ValueError("market calendar dates must be valid")
        label = date.date().isoformat()
        if label in calendar:
            raise ValueError(f"market calendar contains duplicate date {label}")
        parsed_times = {}
        for name in ("open", "close"):
            value = str(row[name])
            try:
                hour, minute = (int(part) for part in value.split(":"))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"market calendar {name} times must use HH:MM") from exc
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                raise ValueError(f"market calendar {name} times must use HH:MM")
            parsed_times[name] = hour * 60 + minute
        if parsed_times["open"] >= parsed_times["close"]:
            raise ValueError(f"market calendar open must precede close on {label}")
        calendar[label] = f"{parsed_times['close'] // 60:02d}:{parsed_times['close'] % 60:02d}"
    required = {pd.Timestamp(session).date().isoformat() for session in sessions}
    missing = sorted(required.difference(calendar))
    if missing:
        raise ValueError(
            f"market calendar is missing {len(missing)} position sessions; first missing {missing[0]}"
        )
    return calendar


def session_exit_time(
    session: pd.Timestamp, default_exit_time: str,
    market_calendar: dict[str, str] | None,
) -> str:
    """Preserve the configured offset from 16:00 on early-close sessions."""
    if market_calendar is None:
        return default_exit_time
    try:
        hour, minute, second = (int(part) for part in default_exit_time.split(":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("exit time must use HH:MM:SS") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError("exit time must use HH:MM:SS")
    offset = 16 * 3600 - (hour * 3600 + minute * 60 + second)
    if offset < 0:
        raise ValueError("calendar-aware exit time must be at or before 16:00:00")
    date = pd.Timestamp(session).date().isoformat()
    if date not in market_calendar:
        raise ValueError(f"market calendar does not contain position date {date}")
    try:
        close_hour, close_minute = (int(part) for part in market_calendar[date].split(":"))
    except (TypeError, ValueError) as exc:
        raise ValueError("market calendar close times must use HH:MM") from exc
    close_seconds = close_hour * 3600 + close_minute * 60
    exit_seconds = close_seconds - offset
    if exit_seconds < 9 * 3600 + 30 * 60:
        raise ValueError(f"configured exit time falls before regular trading on {date}")
    exit_hour, remainder = divmod(exit_seconds, 3600)
    exit_minute, exit_second = divmod(remainder, 60)
    return f"{exit_hour:02d}:{exit_minute:02d}:{exit_second:02d}"

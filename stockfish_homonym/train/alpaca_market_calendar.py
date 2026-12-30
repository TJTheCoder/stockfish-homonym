"""Fetch Alpaca's US equity trading calendar, including early closes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import pandas as pd
import requests


CALENDAR_URL = "https://paper-api.alpaca.markets/v2/calendar"


def run(*, start: str, end: str, output_path: Path,
        key_id: str | None = None, secret_key: str | None = None,
        timeout_seconds: float = 30.0) -> dict:
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(start_date) or pd.isna(end_date) or start_date > end_date:
        raise ValueError("calendar start and end must be valid dates in ascending order")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
        raise ValueError("calendar timeout must be finite and positive")
    api_key = key_id or os.environ.get("APCA_API_KEY_ID")
    secret = secret_key or os.environ.get("APCA_API_SECRET_KEY")
    if not api_key or not secret:
        raise RuntimeError(
            "Alpaca calendar fetch requires APCA_API_KEY_ID and APCA_API_SECRET_KEY"
        )
    try:
        response = requests.get(
            CALENDAR_URL,
            params={
                "start": start_date.date().isoformat(),
                "end": end_date.date().isoformat(),
                "date_type": "TRADING",
            },
            headers={
                "APCA-API-KEY-ID": api_key,
                "APCA-API-SECRET-KEY": secret,
            },
            timeout=timeout_seconds,
        )
    except requests.RequestException as exc:
        raise RuntimeError("Alpaca calendar request failed") from exc
    if response.status_code != 200:
        raise RuntimeError(f"Alpaca calendar request rejected with HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Alpaca returned invalid calendar JSON") from exc
    if not isinstance(payload, list) or not payload:
        raise RuntimeError("Alpaca returned an empty or invalid market calendar")
    rows = []
    seen: set[str] = set()
    for item in payload:
        if not isinstance(item, dict) or not {"date", "open", "close"}.issubset(item):
            raise RuntimeError("Alpaca returned a malformed market calendar row")
        date = pd.Timestamp(item["date"]).date().isoformat()
        if date in seen:
            raise RuntimeError("Alpaca returned a duplicate market calendar date")
        seen.add(date)
        rows.append({"date": date, "open": str(item["open"]), "close": str(item["close"])})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=2) + "\n")
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    early_closes = [row["date"] for row in rows if row["close"] != "16:00"]
    return {
        "output_path": str(output_path), "output_sha256": digest,
        "sessions": len(rows), "early_close_dates": early_closes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="first session date, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last session date, YYYY-MM-DD")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    args = parser.parse_args()
    print(json.dumps(run(
        start=args.start, end=args.end, output_path=args.output,
        timeout_seconds=args.timeout_seconds,
    ), indent=2))


if __name__ == "__main__":
    main()

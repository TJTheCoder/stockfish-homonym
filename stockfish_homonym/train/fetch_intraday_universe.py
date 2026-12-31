"""Stream calendar-valid Alpaca intraday bars for a large stock roster."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from stockfish_homonym.data_intraday import (
    download_alpaca_sip_intraday,
    load_symbol_list,
    resample_intraday_bars,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def _early_close_dates(calendar: list[dict]) -> list[str]:
    dates = []
    for row in calendar:
        opened = str(row["open"]).split(":")
        closed = str(row["close"]).split(":")
        open_minute = int(opened[0]) * 60 + int(opened[1])
        close_minute = int(closed[0]) * 60 + int(closed[1])
        if close_minute - open_minute < 390:
            dates.append(pd.Timestamp(row["date"]).strftime("%Y-%m-%d"))
    return dates


class _RequestGate:
    """One process-wide request clock shared by concurrent chunk workers."""

    def __init__(self, interval_seconds: float):
        self.interval_seconds = float(interval_seconds)
        self.next_request_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_request_at - now)
            self.next_request_at = max(now, self.next_request_at) + self.interval_seconds
        if delay:
            time.sleep(delay)


def run(*, symbols_path: Path, calendar_path: Path, output_path: Path,
        start: str, end: str, interval: str = "15m", chunk_symbols: int = 50,
        request_interval_seconds: float = 0.32, resume: bool = False) -> dict:
    symbols_path, calendar_path, output_path = map(Path, (symbols_path, calendar_path, output_path))
    if output_path.suffix != ".gz":
        raise ValueError("output must end in .gz so each symbol chunk can be streamed")
    if not 1 <= chunk_symbols <= 200:
        raise ValueError("chunk_symbols must be between 1 and 200")
    if not math.isfinite(request_interval_seconds) or request_interval_seconds < 0:
        raise ValueError("request_interval_seconds must be finite and non-negative")
    normalized_interval = str(interval).lower().strip()
    if not normalized_interval.endswith("m") or not normalized_interval[:-1].isdigit():
        raise ValueError("interval must be a minute interval such as 15m")
    interval_minutes = int(normalized_interval[:-1])
    if interval_minutes < 1:
        raise ValueError("interval must be a positive minute interval")

    symbols, roster_manifest = load_symbol_list(symbols_path)
    calendar_hash = _sha256(calendar_path)
    roster_hash = roster_manifest["sha256"]
    calendar = json.loads(calendar_path.read_text())
    early_close_dates = _early_close_dates(calendar)
    chunks = [symbols[index:index + chunk_symbols]
              for index in range(0, len(symbols), chunk_symbols)]
    progress_path = output_path.with_suffix(output_path.suffix + ".progress.json")
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    identity = {
        "symbols_file": str(symbols_path.resolve()),
        "symbols_sha256": roster_hash,
        "calendar_file": str(calendar_path.resolve()),
        "calendar_sha256": calendar_hash,
        "start": str(start), "end": str(end),
        "interval": normalized_interval,
        "chunk_symbols": int(chunk_symbols),
        "request_interval_seconds": float(request_interval_seconds),
        "total_chunks": len(chunks),
    }
    if resume:
        if not progress_path.is_file() or not output_path.is_file():
            raise ValueError("resume requires an existing output and progress manifest")
        progress = json.loads(progress_path.read_text())
        if any(progress.get(key) != value for key, value in identity.items()):
            raise ValueError("resume inputs do not match the saved progress manifest")
        completed_chunks = int(progress.get("completed_chunks", -1))
        if not 0 <= completed_chunks <= len(chunks):
            raise ValueError("saved progress has an invalid completed chunk count")
        with output_path.open("r+b") as handle:
            handle.truncate(int(progress["output_bytes"]))
        totals = dict(progress["totals"])
        chunk_summaries = list(progress["chunk_summaries"])
    else:
        if output_path.exists() or progress_path.exists() or manifest_path.exists():
            raise ValueError("output or manifest already exists; use --resume or choose a new output")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.touch()
        completed_chunks = 0
        totals = {
            "input_rows": 0, "output_rows": 0,
            "input_rows_dropped_outside_calendar_session": 0,
            "requests": 0, "symbols_returned": [], "symbols_without_bars": [],
        }
        chunk_summaries = []
        progress = {**identity, "completed_chunks": 0, "output_bytes": 0,
                    "totals": totals, "chunk_summaries": chunk_summaries}
        _write_json_atomic(progress_path, progress)

    gate = _RequestGate(request_interval_seconds)

    def download_chunk(chunk_index: int):
        chunk = chunks[chunk_index]
        bars = download_alpaca_sip_intraday(
            chunk, interval=normalized_interval, start=start, end=end,
            symbols_per_request=len(chunk), request_interval_seconds=0.0,
            request_gate=gate.wait,
        )
        return bars, dict(bars.attrs.get("provider_manifest", {}))

    # Two overlapping page requests can use network wait time while the shared
    # gate keeps both workers below the provider's request-rate limit.
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = {}
        next_submit = completed_chunks
        while next_submit < min(len(chunks), completed_chunks + 2):
            pending[next_submit] = executor.submit(download_chunk, next_submit)
            next_submit += 1

        for chunk_index in range(completed_chunks, len(chunks)):
            bars, provider = pending.pop(chunk_index).result()
            chunk = chunks[chunk_index]
            calendar_valid = resample_intraday_bars(
                bars, calendar, interval_minutes=interval_minutes,
            )
            audit = calendar_valid.attrs["calendar_resampling"]
            with gzip.open(output_path, "at", encoding="utf-8", newline="",
                           compresslevel=6) as handle:
                calendar_valid.to_csv(
                    handle, index=False, header=(totals["output_rows"] == 0),
                    lineterminator="\n",
                )
            totals["input_rows"] += int(len(bars))
            totals["output_rows"] += int(len(calendar_valid))
            totals["input_rows_dropped_outside_calendar_session"] += int(
                audit["input_rows_dropped_outside_calendar_session"]
            )
            totals["requests"] += int(provider.get("requests", 0))
            totals["symbols_returned"] = sorted(
                set(totals["symbols_returned"]) | set(bars.symbol.unique())
            )
            totals["symbols_without_bars"] = sorted(
                set(totals["symbols_without_bars"])
                | set(provider.get("symbols_without_bars", []))
            )
            chunk_summaries.append({
                "chunk_index": int(chunk_index),
                "requested_symbols": len(chunk),
                "returned_symbols": int(bars.symbol.nunique()),
                "input_rows": int(len(bars)),
                "output_rows": int(len(calendar_valid)),
                "dropped_outside_calendar_session": int(
                    audit["input_rows_dropped_outside_calendar_session"]
                ),
                "requests": int(provider.get("requests", 0)),
                "symbols_without_bars": list(provider.get("symbols_without_bars", [])),
            })
            completed_chunks = chunk_index + 1
            progress = {
                **identity, "completed_chunks": completed_chunks,
                "output_bytes": output_path.stat().st_size,
                "totals": totals, "chunk_summaries": chunk_summaries,
            }
            _write_json_atomic(progress_path, progress)
            if completed_chunks == 1 or completed_chunks % 10 == 0 or completed_chunks == len(chunks):
                print(json.dumps({
                    "completed_chunks": completed_chunks,
                    "total_chunks": len(chunks),
                    "requested_symbols": len(symbols),
                    "output_rows": totals["output_rows"],
                    "requests": totals["requests"],
                    "output_bytes": progress["output_bytes"],
                }), flush=True)
            if next_submit < len(chunks):
                pending[next_submit] = executor.submit(download_chunk, next_submit)
                next_submit += 1

    manifest = {
        **identity,
        "provider": "Alpaca historical SIP split-adjusted bars, calendar-filtered per chunk",
        "feed": "sip",
        "source_bar_interval": normalized_interval,
        "roster_manifest": roster_manifest,
        "calendar_sessions": int(len(calendar)),
        "early_close_dates": early_close_dates,
        "symbols_requested": len(symbols),
        "symbols_returned": len(totals["symbols_returned"]),
        "symbols_without_bars": totals["symbols_without_bars"],
        "input_rows_before_calendar_filter": totals["input_rows"],
        "input_rows_dropped_outside_calendar_session": totals[
            "input_rows_dropped_outside_calendar_session"
        ],
        "output_rows": totals["output_rows"],
        "requests": totals["requests"],
        "output_file": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "output_compression": "concatenated gzip members, one header for the complete CSV stream",
        "limitations": (
            "Current roster applied to historical bars; survivorship and ticker-identity bias remain. "
            "SIP OHLCV bars do not contain quote-level NBBO or executable fills."
        ),
        "chunk_summaries": chunk_summaries,
    }
    _write_json_atomic(manifest_path, manifest)
    progress_path.unlink(missing_ok=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols-file", required=True, type=Path)
    parser.add_argument("--calendar", required=True, type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--interval", default="15m")
    parser.add_argument("--chunk-symbols", type=int, default=50)
    parser.add_argument("--request-interval-seconds", type=float, default=0.32)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = run(
            symbols_path=args.symbols_file, calendar_path=args.calendar,
            output_path=args.output, start=args.start, end=args.end,
            interval=args.interval, chunk_symbols=args.chunk_symbols,
            request_interval_seconds=args.request_interval_seconds,
            resume=args.resume,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: value for key, value in result.items()
                      if key != "chunk_summaries"}, indent=2))


if __name__ == "__main__":
    main()

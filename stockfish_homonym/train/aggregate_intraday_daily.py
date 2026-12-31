"""Aggregate calendar-filtered intraday OHLCV bars into session bars."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from stockfish_homonym.data_intraday import load_intraday_bars, resample_intraday_bars


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(*, bars_path: Path, calendar_path: Path, output_path: Path) -> dict:
    """Write one official-session OHLCV row per symbol and its source manifest."""
    bars_path, calendar_path, output_path = map(Path, (bars_path, calendar_path, output_path))
    if bars_path.resolve() == output_path.resolve():
        raise ValueError("output file must differ from the source bars file")
    if output_path.suffix != ".gz":
        raise ValueError("output must end in .gz")

    bars, source_manifest = load_intraday_bars(bars_path, regular_hours_only=False)
    source_interval = source_manifest.get("fetch_manifest", {}).get("interval")
    if not source_interval or source_interval == "1d":
        raise ValueError("source manifest must identify an intraday bar interval")
    calendar = json.loads(calendar_path.read_text())
    daily = resample_intraday_bars(bars, calendar, interval_minutes=390)
    daily = daily.sort_values(["timestamp", "symbol"], kind="stable").reset_index(drop=True)
    if daily.duplicated(["timestamp", "symbol"]).any():
        raise RuntimeError("daily aggregation produced duplicate symbol/session rows")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(output_path, index=False, compression="gzip", lineterminator="\n")
    calendar_hash = _sha256(calendar_path)
    result = {
        "provider": "Official-session OHLCV aggregated locally from source intraday bars",
        "feed": source_manifest.get("fetch_manifest", {}).get("feed", "unknown"),
        "interval": "1d",
        "source_interval": source_interval,
        "source_file": str(bars_path.resolve()),
        "source_sha256": source_manifest["sha256"],
        "calendar_file": str(calendar_path.resolve()),
        "calendar_sha256": calendar_hash,
        "aggregation": (
            "first in-session open; maximum high; minimum low; last in-session close; "
            "summed volume; session boundary from the official calendar"
        ),
        "session_count": int(daily.timestamp.dt.normalize().nunique()),
        "symbols": int(daily.symbol.nunique()),
        "rows": int(len(daily)),
        "start": str(daily.timestamp.min()),
        "end": str(daily.timestamp.max()),
        "output_file": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "limitations": [
            "missing intraday bars remain missing and are not synthesized",
            "OHLC prices are bar observations, not confirmed executable fills",
        ],
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(manifest_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True, type=Path)
    parser.add_argument("--calendar", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(
            bars_path=args.bars, calendar_path=args.calendar, output_path=args.output,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Resample intraday bars with the official session calendar."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from stockfish_homonym.data_intraday import load_intraday_bars, resample_intraday_bars


def run(*, bars_path: Path, calendar_path: Path, output_path: Path,
        interval_minutes: int = 15) -> dict:
    bars_path = Path(bars_path)
    calendar_path = Path(calendar_path)
    output_path = Path(output_path)
    if bars_path.resolve() == output_path.resolve():
        raise ValueError("output file must differ from the source bars file")
    source_sha256 = hashlib.sha256(bars_path.read_bytes()).hexdigest()
    calendar_sha256 = hashlib.sha256(calendar_path.read_bytes()).hexdigest()
    bars, source_manifest = load_intraday_bars(
        bars_path, regular_hours_only=False,
    )
    calendar = json.loads(calendar_path.read_text())
    resampled = resample_intraday_bars(
        bars, calendar, interval_minutes=interval_minutes,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    resampled.to_csv(output_path, index=False, compression="infer")
    result = {
        **resampled.attrs["calendar_resampling"],
        "provider": "Alpaca historical SIP minute bars resampled locally",
        "feed": "sip",
        "interval": f"{interval_minutes}m",
        "source_interval": source_manifest.get("fetch_manifest", {}).get("interval"),
        "source_file": str(bars_path),
        "source_sha256": source_sha256,
        "source_bar_validation": source_manifest.get("bar_validation", {}),
        "calendar_file": str(calendar_path),
        "calendar_sha256": calendar_sha256,
        "output_file": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "start": str(resampled.timestamp.min()),
        "end": str(resampled.timestamp.max()),
        "close_boundary_handling": (
            "keep only bars with open <= timestamp < official calendar close; "
            "the final resampled interval ends at the session close"
        ),
        "fill_model": (
            "strategy signal uses a completed bar and fills at the next bar open; "
            "bar aggregates do not provide quote-level fills"
        ),
    }
    output_path.with_suffix(output_path.suffix + ".manifest.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True, type=Path)
    parser.add_argument("--calendar", required=True, type=Path)
    parser.add_argument("--interval-minutes", type=int, default=15)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(
            bars_path=args.bars, calendar_path=args.calendar,
            output_path=args.output, interval_minutes=args.interval_minutes,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

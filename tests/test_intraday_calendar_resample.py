import json

import pandas as pd
import pytest

from stockfish_homonym.data_intraday import resample_intraday_bars
from stockfish_homonym.train import aggregate_intraday_daily
from stockfish_homonym.train import fetch_intraday_universe
from stockfish_homonym.train import resample_intraday


def _bar(timestamp, value, symbol="AAA"):
    return {
        "timestamp": timestamp,
        "symbol": symbol,
        "open": 10.0 + value,
        "high": 12.0 + value,
        "low": 9.0 + value,
        "close": 11.0 + value,
        "volume": 100.0 + value,
    }


def test_resample_uses_early_close_and_regular_session_boundaries():
    bars = pd.DataFrame([
        _bar("2025-12-24 09:30:00", 0),
        _bar("2025-12-24 09:44:00", 1),
        _bar("2025-12-24 09:45:00", 2),
        _bar("2025-12-24 12:59:00", 3),
        _bar("2025-12-24 13:00:00", 4),
        _bar("2025-12-24 15:00:00", 5),
        _bar("2025-12-26 09:30:00", 6),
        _bar("2025-12-26 15:45:00", 7),
        _bar("2025-12-26 15:59:00", 8),
        _bar("2025-12-26 16:00:00", 9),
    ])
    calendar = pd.DataFrame([
        {"date": "2025-12-24", "open": "09:30", "close": "13:00"},
        {"date": "2025-12-26", "open": "09:30", "close": "16:00"},
    ])

    result = resample_intraday_bars(bars, calendar, interval_minutes=15)

    assert result.timestamp.tolist() == [
        pd.Timestamp("2025-12-24 09:30"),
        pd.Timestamp("2025-12-24 09:45"),
        pd.Timestamp("2025-12-24 12:45"),
        pd.Timestamp("2025-12-26 09:30"),
        pd.Timestamp("2025-12-26 15:45"),
    ]
    first = result.iloc[0]
    assert first.open == pytest.approx(10.0)
    assert first.high == pytest.approx(13.0)
    assert first.low == pytest.approx(9.0)
    assert first.close == pytest.approx(12.0)
    assert first.volume == pytest.approx(201.0)
    audit = result.attrs["calendar_resampling"]
    assert audit["input_rows_dropped_outside_calendar_session"] == 3
    assert audit["rows_inside_calendar_sessions"] == 7
    assert audit["output_rows"] == 5
    assert audit["early_close_dates"] == ["2025-12-24"]


def test_resample_rejects_invalid_or_duplicate_calendar():
    bars = pd.DataFrame([_bar("2025-12-24 09:30:00", 0)])
    duplicate_dates = pd.DataFrame([
        {"date": "2025-12-24", "open": "09:30", "close": "13:00"},
        {"date": "2025-12-24", "open": "09:30", "close": "16:00"},
    ])

    with pytest.raises(ValueError, match="valid and unique"):
        resample_intraday_bars(bars, duplicate_dates)

    with pytest.raises(ValueError, match="positive integer"):
        resample_intraday_bars(
            bars,
            pd.DataFrame([{"date": "2025-12-24", "open": "09:30", "close": "13:00"}]),
            interval_minutes=0,
        )


def test_resample_cli_writes_calendar_and_output_manifest(tmp_path, monkeypatch):
    bars_path = tmp_path / "bars.csv"
    pd.DataFrame([
        _bar("2025-12-24 09:30:00", 0),
        _bar("2025-12-24 12:59:00", 1),
        _bar("2025-12-24 13:00:00", 2),
    ]).to_csv(bars_path, index=False)
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(
        '[{"date":"2025-12-24","open":"09:30","close":"13:00"}]\n'
    )
    output_path = tmp_path / "resampled.csv.gz"
    monkeypatch.setattr("sys.argv", [
        "stockfish-intraday-resample", "--bars", str(bars_path),
        "--calendar", str(calendar_path), "--interval-minutes", "15",
        "--output", str(output_path),
    ])

    resample_intraday.main()

    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    result = pd.read_csv(output_path, compression="infer")
    assert len(result) == 2
    assert manifest["input_rows_dropped_outside_calendar_session"] == 1
    assert manifest["early_close_dates"] == ["2025-12-24"]
    assert manifest["output_sha256"]


def test_daily_aggregate_uses_official_session_bounds_and_writes_source_manifest(tmp_path):
    bars_path = tmp_path / "bars.csv.gz"
    pd.DataFrame([
        _bar("2025-12-24 09:30:00", 0),
        _bar("2025-12-24 09:45:00", 1),
        _bar("2025-12-24 12:45:00", 2),
        _bar("2025-12-24 13:00:00", 3),
    ]).to_csv(bars_path, index=False, compression="gzip")
    bars_path.with_suffix(bars_path.suffix + ".manifest.json").write_text(
        '{"interval":"15m","feed":"sip"}\n'
    )
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(
        '[{"date":"2025-12-24","open":"09:30","close":"13:00"}]\n'
    )
    output_path = tmp_path / "daily.csv.gz"

    manifest = aggregate_intraday_daily.run(
        bars_path=bars_path, calendar_path=calendar_path, output_path=output_path,
    )

    daily = pd.read_csv(output_path, compression="gzip")
    assert len(daily) == 1
    assert daily.iloc[0].timestamp == "2025-12-24 09:30:00"
    assert daily.iloc[0].open == pytest.approx(10.0)
    assert daily.iloc[0].high == pytest.approx(14.0)
    assert daily.iloc[0].low == pytest.approx(9.0)
    assert daily.iloc[0].close == pytest.approx(13.0)
    assert daily.iloc[0].volume == pytest.approx(303.0)
    assert manifest["interval"] == "1d"
    assert manifest["source_interval"] == "15m"
    assert manifest["rows"] == 1
    assert manifest["output_sha256"]


def test_daily_aggregate_rejects_existing_daily_source_and_same_path(tmp_path):
    bars_path = tmp_path / "bars.csv.gz"
    pd.DataFrame([_bar("2025-12-24 09:30:00", 0)]).to_csv(
        bars_path, index=False, compression="gzip",
    )
    bars_path.with_suffix(bars_path.suffix + ".manifest.json").write_text(
        '{"interval":"1d"}\n'
    )
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(
        '[{"date":"2025-12-24","open":"09:30","close":"13:00"}]\n'
    )
    with pytest.raises(ValueError, match="differ from the source"):
        aggregate_intraday_daily.run(
            bars_path=bars_path, calendar_path=calendar_path, output_path=bars_path,
        )

    with pytest.raises(ValueError, match="intraday bar interval"):
        aggregate_intraday_daily.run(
            bars_path=bars_path, calendar_path=calendar_path,
            output_path=tmp_path / "daily.csv.gz",
        )


def _stream_inputs(tmp_path):
    symbols_path = tmp_path / "symbols.txt"
    symbols_path.write_text("AAA\nBBB\nCCC\n")
    calendar_path = tmp_path / "calendar.json"
    calendar_path.write_text(
        '[{"date":"2025-12-24","open":"09:30","close":"13:00"}]\n'
    )
    return symbols_path, calendar_path, tmp_path / "bars.csv.gz"


def _fake_chunk(symbols, **kwargs):
    frame = pd.DataFrame([
        _bar("2025-12-24 09:30:00", i, symbol=symbol)
        for i, symbol in enumerate(symbols)
    ] + [
        _bar("2025-12-24 13:00:00", i + 10, symbol=symbol)
        for i, symbol in enumerate(symbols)
    ])
    frame.attrs["provider_manifest"] = {
        "requests": 1, "symbols_without_bars": [],
    }
    return frame


def test_universe_fetch_streams_gzip_members_and_filters_calendar(tmp_path, monkeypatch):
    symbols_path, calendar_path, output_path = _stream_inputs(tmp_path)
    calls = []

    def fake_download(symbols, **kwargs):
        calls.append(tuple(symbols))
        return _fake_chunk(symbols, **kwargs)

    monkeypatch.setattr(fetch_intraday_universe, "download_alpaca_sip_intraday", fake_download)
    manifest = fetch_intraday_universe.run(
        symbols_path=symbols_path, calendar_path=calendar_path,
        output_path=output_path, start="2025-12-24", end="2025-12-27",
        interval="15m", chunk_symbols=2, request_interval_seconds=0,
    )

    result = pd.read_csv(output_path, compression="gzip")
    assert set(calls) == {("AAA", "BBB"), ("CCC",)}
    assert len(result) == 3
    assert set(result.timestamp) == {"2025-12-24 09:30:00"}
    assert manifest["symbols_returned"] == 3
    assert manifest["input_rows_dropped_outside_calendar_session"] == 3
    assert manifest["output_rows"] == 3
    assert manifest["requests"] == 2
    assert not output_path.with_suffix(".csv.gz.progress.json").exists()


def test_universe_fetch_resume_starts_after_last_complete_chunk(tmp_path, monkeypatch):
    symbols_path, calendar_path, output_path = _stream_inputs(tmp_path)
    calls = []

    def fail_second_chunk(symbols, **kwargs):
        calls.append(tuple(symbols))
        if tuple(symbols) == ("CCC",):
            raise RuntimeError("synthetic interrupted request")
        return _fake_chunk(symbols, **kwargs)

    monkeypatch.setattr(
        fetch_intraday_universe, "download_alpaca_sip_intraday", fail_second_chunk,
    )
    with pytest.raises(RuntimeError, match="synthetic interrupted"):
        fetch_intraday_universe.run(
            symbols_path=symbols_path, calendar_path=calendar_path,
            output_path=output_path, start="2025-12-24", end="2025-12-27",
            interval="15m", chunk_symbols=2, request_interval_seconds=0,
        )
    original_complete_chunk = output_path.stat().st_size
    assert original_complete_chunk > 0

    def finish_chunk(symbols, **kwargs):
        calls.append(tuple(symbols))
        return _fake_chunk(symbols, **kwargs)

    monkeypatch.setattr(fetch_intraday_universe, "download_alpaca_sip_intraday", finish_chunk)
    manifest = fetch_intraday_universe.run(
        symbols_path=symbols_path, calendar_path=calendar_path,
        output_path=output_path, start="2025-12-24", end="2025-12-27",
        interval="15m", chunk_symbols=2, request_interval_seconds=0, resume=True,
    )

    result = pd.read_csv(output_path, compression="gzip")
    assert calls[-1] == ("CCC",)
    assert len(result) == 3
    assert manifest["output_rows"] == 3

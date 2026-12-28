import json
import traceback

import pandas as pd
import pytest
import requests

from stockfish_homonym import data_intraday
from stockfish_homonym.train import fetch_intraday


class _Response:
    status_code = 200
    headers = {}

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def _aggregate(timestamp_ms, close):
    return {"t": timestamp_ms, "o": close - 0.1, "h": close + 0.2,
            "l": close - 0.2, "c": close, "v": 1000}


def test_massive_downloader_uses_api_key_adjusted_aggregates_and_pagination(monkeypatch):
    monkeypatch.setenv("MASSIVE_API_KEY", "test-secret")
    timestamps = [
        int(pd.Timestamp("2026-12-24 10:30", tz="America/New_York").timestamp() * 1000),
        int(pd.Timestamp("2026-12-24 11:30", tz="America/New_York").timestamp() * 1000),
    ]
    calls = []

    def fake_get(url, *, params, timeout):
        calls.append((url, params, timeout))
        if url.endswith("/range/60/minute/") or "range/60/minute/" in url:
            return _Response({"status": "OK", "results": [_aggregate(timestamps[0], 10.0)],
                              "next_url": "https://api.massive.com/v2/next-page"})
        return _Response({"status": "OK", "results": [_aggregate(timestamps[1], 10.2)]})

    monkeypatch.setattr("requests.get", fake_get)
    bars = data_intraday.download_massive_intraday(["TEST"], period="2y")

    assert len(bars) == 2
    assert bars.symbol.tolist() == ["TEST", "TEST"]
    assert bars.timestamp.tolist() == [pd.Timestamp("2026-12-24 10:30"),
                                       pd.Timestamp("2026-12-24 11:30")]
    assert len(calls) == 2
    assert calls[0][1]["adjusted"] == "true"
    assert calls[0][1]["apiKey"] == "test-secret"
    assert calls[1][1]["apiKey"] == "test-secret"
    assert "test-secret" not in str(bars.attrs["provider_manifest"])
    assert bars.attrs["provider_manifest"]["price_adjustment"] == "split-adjusted aggregates"


def test_massive_downloader_requires_credentials(monkeypatch):
    monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
    monkeypatch.delenv("POLYGON_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="MASSIVE_API_KEY"):
        data_intraday.download_massive_intraday(["TEST"])


def test_massive_downloader_rejects_non_explicit_period():
    with pytest.raises(ValueError, match="explicit count"):
        data_intraday.download_massive_intraday(["TEST"], api_key="test", period="max")


def test_massive_downloader_retries_transport_errors_without_exposing_key(monkeypatch):
    calls = []
    sleeps = []

    def flaky_get(url, *, params, timeout):
        calls.append((url, params, timeout))
        if len(calls) == 1:
            raise requests.ConnectionError("request URL included a secret")
        timestamp = int(pd.Timestamp("2026-12-24 10:30", tz="America/New_York").timestamp() * 1000)
        return _Response({"status": "OK", "results": [_aggregate(timestamp, 10.0)]})

    monkeypatch.setattr("requests.get", flaky_get)
    monkeypatch.setattr(data_intraday.time, "sleep", sleeps.append)
    bars = data_intraday.download_massive_intraday(
        ["TEST"], api_key="test-secret", period="2y", max_retries=1
    )

    assert len(bars) == 1
    assert len(calls) == 2
    assert sleeps == [1.0]
    assert "test-secret" not in str(bars.attrs["provider_manifest"])


def test_massive_downloader_rejects_untrusted_pagination_url(monkeypatch):
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: _Response({
        "status": "OK", "results": [], "next_url": "https://attacker.invalid/collect"
    }))

    with pytest.raises(RuntimeError, match="unsafe pagination URL"):
        data_intraday.download_massive_intraday(["TEST"], api_key="test-secret", period="2y")


def test_massive_downloader_redacts_transport_error_traceback(monkeypatch):
    def fail_with_secret(*args, **kwargs):
        raise requests.ConnectionError("https://api.massive.com/?apiKey=test-secret")

    monkeypatch.setattr("requests.get", fail_with_secret)

    with pytest.raises(RuntimeError, match="transport request failed") as error:
        data_intraday.download_massive_intraday(
            ["TEST"], api_key="test-secret", period="2y", max_retries=0
        )
    assert "test-secret" not in str(error.value)
    assert "test-secret" not in "".join(traceback.format_exception(error.value))


def test_fetch_cli_selects_massive_provider_and_writes_provider_manifest(monkeypatch, tmp_path):
    symbols_file = tmp_path / "symbols.txt"
    symbols_file.write_text("AAA\n")
    output = tmp_path / "bars.csv"
    calls = []

    def fake_download(symbols, *, interval, period):
        calls.append((symbols, interval, period))
        bars = pd.DataFrame([{
            "timestamp": pd.Timestamp("2026-12-24 10:30"), "symbol": "AAA",
            "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 1000,
        }])
        bars.attrs["provider_manifest"] = {
            "provider": "Massive aggregates API",
            "price_adjustment": "split-adjusted aggregates",
            "limitations": "OHLCV bars are not NBBO quotes",
        }
        return bars

    monkeypatch.setattr(fetch_intraday, "download_massive_intraday", fake_download)
    monkeypatch.setattr("sys.argv", [
        "stockfish-intraday-fetch", "--provider", "massive", "--period", "5y",
        "--interval", "60m", "--symbols-file", str(symbols_file),
        "--output", str(output), "--include-benchmark", "SPY",
    ])

    fetch_intraday.main()

    assert calls == [(["AAA", "SPY"], "60m", "5y")]
    manifest = json.loads(output.with_suffix(".csv.manifest.json").read_text())
    assert manifest["provider"] == "Massive aggregates API"
    assert manifest["period_requested"] == "5y"
    assert manifest["symbols_requested"] == 2

import json

import pandas as pd
import pytest

from stockfish_homonym import data_intraday
from stockfish_homonym.train import fetch_intraday


class _Response:
    status_code = 200
    headers = {}

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class _Session:
    def __init__(self, get):
        self._get = get
        self.closed = False

    def get(self, *args, **kwargs):
        return self._get(*args, **kwargs)

    def close(self):
        self.closed = True


def _patch_session(monkeypatch, get):
    sessions = []

    def factory():
        session = _Session(get)
        sessions.append(session)
        return session

    monkeypatch.setattr("requests.Session", factory)
    return sessions


def _bar(timestamp, close=10.0):
    return {
        "t": timestamp.isoformat().replace("+00:00", "Z"),
        "o": close - 0.1, "h": close + 0.2, "l": close - 0.2,
        "c": close, "v": 1000,
    }


def test_alpaca_sip_bars_use_split_adjustment_headers_and_pagination(monkeypatch):
    first = pd.Timestamp("2025-12-24 10:30", tz="America/New_York").tz_convert("UTC")
    second = pd.Timestamp("2025-12-24 10:31", tz="America/New_York").tz_convert("UTC")
    calls = []
    responses = iter([
        _Response({"bars": {"AAA": [_bar(first)], "BRK.B": [_bar(first, 20.0)]},
                   "next_page_token": "next"}),
        _Response({"bars": {"AAA": [_bar(second, 10.1)]}, "next_page_token": None}),
    ])

    def fake_get(url, *, params, headers, timeout):
        calls.append((url, params.copy(), headers.copy(), timeout))
        return next(responses)

    sessions = _patch_session(monkeypatch, fake_get)
    bars = data_intraday.download_alpaca_sip_intraday(
        ["AAA", "BRK-B"], interval="1m", start="2025-12-24", end="2025-12-25",
        api_key="test-key", secret_key="test-secret",
        now_utc=pd.Timestamp("2026-12-30 20:00:00", tz="UTC"),
        request_interval_seconds=0.0,
    )

    assert len(calls) == 2
    assert len(sessions) == 1 and sessions[0].closed
    assert all(call[0] == "https://data.alpaca.markets/v2/stocks/bars" for call in calls)
    assert calls[0][1]["symbols"] == "AAA,BRK.B"
    assert calls[0][1]["timeframe"] == "1Min"
    assert calls[0][1]["feed"] == "sip"
    assert calls[0][1]["adjustment"] == "split"
    assert calls[1][1]["page_token"] == "next"
    assert calls[0][2]["APCA-API-KEY-ID"] == "test-key"
    assert calls[0][2]["APCA-API-SECRET-KEY"] == "test-secret"
    assert bars.symbol.tolist() == ["AAA", "BRK-B", "AAA"]
    assert bars.timestamp.tolist() == [
        pd.Timestamp("2025-12-24 10:30"),
        pd.Timestamp("2025-12-24 10:30"),
        pd.Timestamp("2025-12-24 10:31"),
    ]
    manifest = bars.attrs["provider_manifest"]
    assert manifest["provider"].startswith("Alpaca historical SIP bars")
    assert manifest["rows"] == 3
    assert manifest["symbols_without_bars"] == []
    assert "test-secret" not in json.dumps(manifest)


def test_alpaca_sip_bars_reject_recent_end_before_network(monkeypatch):
    sessions = _patch_session(monkeypatch, lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="at least 15 minutes old"):
        data_intraday.download_alpaca_sip_intraday(
            ["AAA"], start="2026-12-29", end="2026-12-30 15:00",
            api_key="id", secret_key="secret",
            now_utc=pd.Timestamp("2026-12-30 20:00:00", tz="UTC"),
            request_interval_seconds=0.0,
        )
    assert sessions == []


def test_alpaca_sip_bars_drop_inclusive_end_boundary(monkeypatch):
    first = pd.Timestamp("2025-12-24 10:30", tz="America/New_York").tz_convert("UTC")
    end = pd.Timestamp("2025-12-24 10:31", tz="America/New_York").tz_convert("UTC")
    sessions = _patch_session(monkeypatch, lambda *args, **kwargs: _Response({
        "bars": {"AAA": [_bar(first), _bar(end)]}, "next_page_token": None,
    }))

    bars = data_intraday.download_alpaca_sip_intraday(
        ["AAA"], start="2025-12-24 09:30", end="2025-12-24 10:31",
        api_key="id", secret_key="secret",
        now_utc=pd.Timestamp("2026-12-30 20:00:00", tz="UTC"),
        request_interval_seconds=0.0,
    )

    assert bars.timestamp.tolist() == [pd.Timestamp("2025-12-24 10:30")]
    assert sessions[0].closed


def test_alpaca_sip_bars_require_credentials(monkeypatch):
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="15-minute delay"):
        data_intraday.download_alpaca_sip_intraday(
            ["AAA"], start="2025-12-24", end="2025-12-25",
            now_utc=pd.Timestamp("2026-12-30 20:00:00", tz="UTC"),
        )


def test_alpaca_sip_bars_reject_repeating_page_token(monkeypatch):
    sessions = _patch_session(monkeypatch, lambda *args, **kwargs: _Response({
        "bars": {"AAA": []}, "next_page_token": "same",
    }))
    with pytest.raises(RuntimeError, match="repeating bars pagination token"):
        data_intraday.download_alpaca_sip_intraday(
            ["AAA"], start="2025-12-24", end="2025-12-25",
            api_key="id", secret_key="secret",
            now_utc=pd.Timestamp("2026-12-30 20:00:00", tz="UTC"),
            request_interval_seconds=0.0,
        )
    assert sessions[0].closed


def test_fetch_cli_selects_alpaca_sip_and_writes_provider_manifest(monkeypatch, tmp_path):
    symbols_file = tmp_path / "symbols.txt"
    symbols_file.write_text("AAA\n")
    output = tmp_path / "bars.csv"
    calls = []

    def fake_download(symbols, **kwargs):
        calls.append((symbols, kwargs))
        bars = pd.DataFrame([{
            "timestamp": pd.Timestamp("2025-12-24 10:30"), "symbol": "AAA",
            "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.1, "volume": 1000,
        }])
        bars.attrs["provider_manifest"] = {
            "provider": "Alpaca historical SIP bars (Basic plan, 15-minute delayed)",
            "feed": "sip", "price_adjustment": "split-adjusted OHLCV",
        }
        return bars

    monkeypatch.setattr(fetch_intraday, "download_alpaca_sip_intraday", fake_download)
    monkeypatch.setattr("sys.argv", [
        "stockfish-intraday-fetch", "--provider", "alpaca_sip",
        "--interval", "1m", "--symbols-file", str(symbols_file),
        "--start", "2025-12-24", "--end", "2025-12-25",
        "--output", str(output), "--include-benchmark", "SPY",
    ])

    fetch_intraday.main()

    assert calls == [(["AAA", "SPY"], {
        "interval": "1m", "period": "2y",
        "start": "2025-12-24", "end": "2025-12-25",
    })]
    manifest = json.loads(output.with_suffix(".csv.manifest.json").read_text())
    assert manifest["provider"].startswith("Alpaca historical SIP bars")
    assert manifest["feed"] == "sip"
    assert manifest["rows"] == 1

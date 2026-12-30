import json

import pandas as pd
import pytest

import stockfish_homonym.train.alpaca_sip_nbbo_adapter as adapter


def _write_positions(path, date="2025-12-24"):
    pd.DataFrame([{
        "fill_timestamp": date, "symbol": "AAA", "side": "long", "weight": 1.0,
    }]).to_csv(path, index=False)


def _quote(timestamp):
    return {
        "t": timestamp.isoformat().replace("+00:00", "Z"),
        "bp": 9.99, "bs": 200, "ap": 10.01, "as": 300,
        "bx": "Q", "ax": "P", "c": ["R"], "z": "C",
    }


def test_alpaca_adapter_fetches_sip_windows_and_leaves_status_unknown(tmp_path, monkeypatch):
    positions = tmp_path / "positions.csv"
    output = tmp_path / "quotes.csv"
    _write_positions(positions)
    calls = []

    def fake_page(**kwargs):
        calls.append(kwargs)
        target = kwargs["end"] + pd.Timedelta(nanoseconds=1)
        quote_time = target - pd.Timedelta(milliseconds=250)
        return {"quotes": {"AAA": [_quote(quote_time.tz_convert("UTC"))]},
                "next_page_token": None}

    monkeypatch.setattr(adapter, "_request_page", fake_page)
    result = adapter.run(
        positions_path=positions, output_path=output,
        key_id="test-key", secret_key="test-secret",
        now_utc=pd.Timestamp("2026-12-29 12:00:00", tz="UTC"),
        request_interval_seconds=0.0,
    )

    quotes = pd.read_csv(output)
    assert len(calls) == 2
    assert {tuple(call["symbols"]) for call in calls} == {("AAA",)}
    assert {call["asof"] for call in calls} == {"2025-12-24"}
    assert len(quotes) == 2
    assert quotes.firm.tolist() == [True, True]
    assert quotes.luld.isna().all()
    assert quotes.short_sale_restricted.isna().all()
    assert result["feed"] == "sip"
    assert result["target_window_coverage"] == 1.0
    assert "test-secret" not in json.dumps(result)


def test_alpaca_adapter_honors_pagination_and_uses_headers(monkeypatch):
    captured = []

    class Response:
        status_code = 200
        headers = {}

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    responses = iter([
        Response({"quotes": {"AAA": []}, "next_page_token": "next"}),
        Response({"quotes": {"AAA": []}, "next_page_token": None}),
    ])

    def fake_get(url, *, params, headers, timeout):
        captured.append((url, params.copy(), headers.copy(), timeout))
        return next(responses)

    monkeypatch.setattr(adapter.requests, "get", fake_get)
    target = pd.Timestamp("2025-12-24 09:30:05", tz="America/New_York")
    gate = adapter._RequestGate(0.0)
    first = adapter._request_page(
        symbols=["AAA"], start=target - pd.Timedelta(seconds=2),
        end=target - pd.Timedelta(nanoseconds=1), asof="2025-12-24",
        key_id="id", secret="secret", page_token=None,
        timeout_seconds=3, max_retries=0, request_gate=gate,
    )
    second = adapter._request_page(
        symbols=["AAA"], start=target - pd.Timedelta(seconds=2),
        end=target - pd.Timedelta(nanoseconds=1), asof="2025-12-24",
        key_id="id", secret="secret", page_token=first["next_page_token"],
        timeout_seconds=3, max_retries=0, request_gate=gate,
    )

    assert len(captured) == 2
    assert all(call[0] == adapter.BASE_URL for call in captured)
    assert all(call[1]["feed"] == "sip" for call in captured)
    assert captured[0][2]["APCA-API-KEY-ID"] == "id"
    assert captured[0][2]["APCA-API-SECRET-KEY"] == "secret"
    assert captured[1][1]["page_token"] == "next"
    assert second["next_page_token"] is None


def test_alpaca_adapter_translates_local_share_class_symbols(monkeypatch, tmp_path):
    positions = tmp_path / "positions.csv"
    output = tmp_path / "quotes.csv"
    pd.DataFrame([{
        "fill_timestamp": "2025-12-24", "symbol": "BRK-B",
        "side": "long", "weight": 1.0,
    }]).to_csv(positions, index=False)
    calls = []

    def fake_page(**kwargs):
        calls.append(kwargs)
        quote_time = kwargs["end"] - pd.Timedelta(milliseconds=250)
        return {
            "quotes": {"BRK.B": [_quote(quote_time.tz_convert("UTC"))]},
            "next_page_token": None,
        }

    monkeypatch.setattr(adapter, "_request_page", fake_page)
    adapter.run(
        positions_path=positions, output_path=output,
        key_id="test-key", secret_key="test-secret",
        now_utc=pd.Timestamp("2026-12-29 12:00:00", tz="UTC"),
        request_interval_seconds=0.0,
    )

    assert len(calls) == 2
    assert {tuple(call["symbols"]) for call in calls} == {("BRK.B",)}
    assert set(pd.read_csv(output).symbol) == {"BRK-B"}


def test_alpaca_adapter_uses_early_close_calendar_for_exit_window(monkeypatch, tmp_path):
    positions = tmp_path / "positions.csv"
    output = tmp_path / "quotes.csv"
    calendar = tmp_path / "calendar.json"
    _write_positions(positions, date="2025-12-24")
    calendar.write_text(json.dumps([{
        "date": "2025-12-24", "open": "09:30", "close": "13:00",
    }]))
    calls = []

    def fake_page(**kwargs):
        calls.append(kwargs)
        quote_time = kwargs["end"] - pd.Timedelta(milliseconds=250)
        return {"quotes": {"AAA": [_quote(quote_time.tz_convert("UTC"))]},
                "next_page_token": None}

    monkeypatch.setattr(adapter, "_request_page", fake_page)
    result = adapter.run(
        positions_path=positions, output_path=output,
        market_calendar_path=calendar, key_id="test-key", secret_key="test-secret",
        now_utc=pd.Timestamp("2026-12-29 12:00:00", tz="UTC"),
        request_interval_seconds=0.0,
    )

    assert len(calls) == 2
    assert calls[1]["end"] == pd.Timestamp("2025-12-24 12:59:54.999999999",
                                              tz="America/New_York")
    assert result["target_order_snapshots"] == 2


def test_alpaca_adapter_rejects_recent_sip_orders_before_network(tmp_path, monkeypatch):
    positions = tmp_path / "positions.csv"
    _write_positions(positions, date="2026-12-29")
    called = []
    monkeypatch.setattr(adapter, "_request_page", lambda **kwargs: called.append(kwargs))

    with pytest.raises(ValueError, match="at least 15 minutes old"):
        adapter.run(
            positions_path=positions, output_path=tmp_path / "quotes.csv",
            key_id="id", secret_key="secret",
            now_utc=pd.Timestamp("2026-12-29 21:02:00", tz="UTC"),
            request_interval_seconds=0.0,
        )
    assert called == []


def test_alpaca_adapter_requires_free_account_api_credentials(tmp_path, monkeypatch):
    positions = tmp_path / "positions.csv"
    _write_positions(positions)
    monkeypatch.delenv("APCA_API_KEY_ID", raising=False)
    monkeypatch.delenv("APCA_API_SECRET_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Basic data plan is free"):
        adapter.run(positions_path=positions, output_path=tmp_path / "quotes.csv")


@pytest.mark.parametrize("kwargs", [
    {"timeout_seconds": float("nan")},
    {"request_interval_seconds": float("nan")},
    {"request_interval_seconds": float("inf")},
])
def test_alpaca_adapter_rejects_nonfinite_request_controls(tmp_path, kwargs):
    positions = tmp_path / "positions.csv"
    _write_positions(positions)

    with pytest.raises(ValueError, match="finite"):
        adapter.run(
            positions_path=positions, output_path=tmp_path / "quotes.csv", **kwargs,
        )


def test_alpaca_adapter_does_not_overwrite_positions(tmp_path):
    positions = tmp_path / "positions.csv"
    _write_positions(positions)

    with pytest.raises(ValueError, match="paths must differ"):
        adapter.run(positions_path=positions, output_path=positions)


def test_alpaca_adapter_does_not_overwrite_positions_with_manifest(tmp_path):
    positions = tmp_path / "positions.csv.json"
    _write_positions(positions)

    with pytest.raises(ValueError, match="paths must differ"):
        adapter.run(
            positions_path=positions, output_path=tmp_path / "positions.csv",
        )


def test_alpaca_adapter_rejects_invalid_now_timestamp(tmp_path):
    positions = tmp_path / "positions.csv"
    _write_positions(positions)

    with pytest.raises(ValueError, match="valid timezone-aware"):
        adapter.run(
            positions_path=positions, output_path=tmp_path / "quotes.csv",
            key_id="id", secret_key="secret", now_utc=pd.NaT,
        )


def test_quote_size_units_are_date_aware_and_pre_change_is_lower_bound():
    before = adapter._convert_size(3, trade_date=pd.Timestamp("2025-10-31", tz="America/New_York"))
    after = adapter._convert_size(300, trade_date=pd.Timestamp("2025-11-03", tz="America/New_York"))

    assert before == (3, "pre-2025-11-03 round-lot count used as lower-bound shares")
    assert after == (300, "shares")


@pytest.mark.parametrize("conditions,expected", [
    (["R"], True), (["R", "R"], True), (["A"], False), ([], False),
])
def test_only_regular_two_sided_quote_conditions_are_firm(conditions, expected):
    assert adapter._condition_is_regular({"c": conditions}) is expected

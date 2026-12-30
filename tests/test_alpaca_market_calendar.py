import json

import pytest

import stockfish_homonym.train.alpaca_market_calendar as calendar_adapter


def test_alpaca_calendar_saves_early_close_schedule_without_credentials(tmp_path, monkeypatch):
    captured = []

    class Response:
        status_code = 200

        def json(self):
            return [
                {"date": "2025-12-23", "open": "09:30", "close": "16:00"},
                {"date": "2025-12-24", "open": "09:30", "close": "13:00"},
            ]

    def fake_get(url, *, params, headers, timeout):
        captured.append((url, params, headers, timeout))
        return Response()

    monkeypatch.setattr(calendar_adapter.requests, "get", fake_get)
    output = tmp_path / "calendar.json"
    result = calendar_adapter.run(
        start="2025-12-23", end="2025-12-24", output_path=output,
        key_id="private-id", secret_key="private-secret",
    )

    assert captured[0][0] == calendar_adapter.CALENDAR_URL
    assert captured[0][1]["date_type"] == "TRADING"
    assert captured[0][2]["APCA-API-KEY-ID"] == "private-id"
    assert captured[0][2]["APCA-API-SECRET-KEY"] == "private-secret"
    assert json.loads(output.read_text())[1]["close"] == "13:00"
    assert result["early_close_dates"] == ["2025-12-24"]
    assert "private-secret" not in json.dumps(result)


def test_alpaca_calendar_rejects_invalid_date_range(tmp_path):
    with pytest.raises(ValueError, match="ascending order"):
        calendar_adapter.run(
            start="2025-12-24", end="2025-12-23",
            output_path=tmp_path / "calendar.json",
            key_id="test-id", secret_key="test-secret",
        )

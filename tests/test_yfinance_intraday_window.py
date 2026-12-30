import sys
import types

import pandas as pd
import pytest

from stockfish_homonym.data_intraday import download_yfinance_intraday


def test_yahoo_download_accepts_explicit_daily_window(monkeypatch):
    index = pd.DatetimeIndex(["2026-12-29"])
    columns = pd.MultiIndex.from_product([
        ["AAA"], ["Open", "High", "Low", "Close", "Volume"],
    ])
    frame = pd.DataFrame([[10.0, 11.0, 9.0, 10.5, 1000.0]], index=index, columns=columns)
    captured = {}

    def fake_download(symbols, **kwargs):
        captured["symbols"] = symbols
        captured.update(kwargs)
        return frame

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))

    result = download_yfinance_intraday(
        ["AAA"], interval="1d", start="2026-12-01", end="2026-12-30",
    )

    assert captured["start"] == "2026-12-01"
    assert captured["end"] == "2026-12-30"
    assert "period" not in captured
    assert captured["auto_adjust"] is True
    assert result.iloc[0].symbol == "AAA"
    assert result.iloc[0].timestamp.date().isoformat() == "2026-12-29"


@pytest.mark.parametrize(
    "start,end",
    [("2026-12-01", None), (None, "2026-12-30"), ("2026-12-30", "2026-12-01")],
)
def test_yahoo_date_window_requires_ordered_start_and_end(monkeypatch, start, end):
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: None))
    with pytest.raises(ValueError, match="start and end"):
        download_yfinance_intraday(
            ["AAA"], interval="1d", start=start, end=end,
        )

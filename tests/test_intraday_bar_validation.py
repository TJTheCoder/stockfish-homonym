import pandas as pd
import pytest

from stockfish_homonym.data_intraday import (
    _normalize_intraday_frame,
    load_intraday_bars,
    valid_ohlcv_mask,
)


def _bar(**overrides):
    row = {
        "timestamp": "2026-12-24 10:00:00",
        "symbol": "TEST",
        "open": 10.0,
        "high": 12.0,
        "low": 9.0,
        "close": 11.0,
        "volume": 1000.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


@pytest.mark.parametrize(
    "overrides",
    [
        {"high": 10.5},
        {"low": 10.5},
        {"high": 8.0, "low": 9.0},
    ],
)
def test_normalizer_quarantines_impossible_ohlc_bounds(overrides):
    normalized = _normalize_intraday_frame(
        pd.concat([_bar(), _bar(**overrides)], ignore_index=True)
    )

    assert len(normalized) == 1
    assert normalized.attrs["validation"]["impossible_ohlc_rows_dropped"] == 1


def test_normalizer_rejects_non_finite_ohlcv():
    with pytest.raises(ValueError, match="non-finite OHLCV"):
        _normalize_intraday_frame(_bar(volume=float("inf")))


def test_shared_ohlcv_mask_rejects_missing_sign_and_bound_violations():
    frame = pd.concat([
        _bar(),
        _bar(close=None),
        _bar(volume=-1.0),
        _bar(high=10.5),
        _bar(volume=float("inf")),
    ], ignore_index=True)

    assert valid_ohlcv_mask(frame).tolist() == [True, False, False, False, False]


def test_normalizer_records_dropped_and_validated_row_counts():
    frame = pd.concat(
        [_bar(), _bar(timestamp="2026-12-24 08:00:00"), _bar(close=None)],
        ignore_index=True,
    )

    normalized = _normalize_intraday_frame(frame)

    assert len(normalized) == 1
    assert normalized.attrs["validation"] == {
        "input_rows": 3,
        "missing_numeric_rows_dropped": 1,
        "nonpositive_price_or_negative_volume_rows_dropped": 0,
        "impossible_ohlc_rows_dropped": 0,
        "outside_regular_hours_rows_dropped": 1,
        "validated_rows": 1,
    }


def test_loader_copies_bar_validation_counts_into_source_manifest(tmp_path):
    bars = tmp_path / "bars.csv"
    pd.concat([_bar(), _bar(close=None)], ignore_index=True).to_csv(bars, index=False)

    frame, manifest = load_intraday_bars(bars)

    assert len(frame) == 1
    assert manifest["bar_validation"]["input_rows"] == 2
    assert manifest["bar_validation"]["missing_numeric_rows_dropped"] == 1

import pandas as pd
import pytest

import stockfish_homonym.train.nyse_taq_nbbo_adapter as taq_adapter
from stockfish_homonym.train.nyse_taq_nbbo_adapter import run as normalize_taq
from stockfish_homonym.train.quote_nbbo_replay import run as replay_quotes


HEADER = [
    "Time", "Exchange", "Symbol", "Bid_Price", "Bid_Size", "Offer_Price",
    "Offer_Size", "Quote_Condition", "Sequence_Number", "National_BBO_Ind",
    "FINRA_BBO_Indicator", "FINRA_ADF_MPID_Indicator", "Quote_Cancel_Correction",
    "Source_Of_Quote", "Best Bid Quote Condition", "Best_Bid_Exchange",
    "Best_Bid_Price", "Best_Bid_Size", "Best_Bid_FINRA_Market_Maker_ID",
    "Best_Offer_Quote_Condition", "Best_Offer_Exchange", "Best_Offer_Price",
    "Best_Offer_Size", "Best_Offer_FINRA_Market_Maker_ID",
    "Short_Sale_Restriction_Indicator", "LULD_Indicator", "LULD_NBBO_Indicator",
    "SIP_Generated_Message_Identifier", "Participant_Timestamp", "FINRA_ADF_Timestamp",
    "Security_Status_Indicator",
]


def _record(time, *, symbol="AAA", source="C", indicator="G", sequence=1,
            bid="9", bid_size="100", ask="10", ask_size="100",
            condition="R", best_bid_condition="R", best_ask_condition="R",
            best_bid="", best_bid_size="", best_ask="", best_ask_size="",
            luld="", security_status="", short_sale_restriction=""):
    values = [""] * len(HEADER)
    values[0], values[2] = time, symbol
    values[3:8] = [bid, bid_size, ask, ask_size, condition]
    values[8], values[9], values[13] = str(sequence), indicator, source
    values[14], values[16], values[17] = best_bid_condition, best_bid, best_bid_size
    values[19], values[21], values[22] = best_ask_condition, best_ask, best_ask_size
    values[24], values[26], values[30] = short_sale_restriction, luld, security_status
    return values


def _input_files(tmp_path, rows, *, header=HEADER):
    positions = tmp_path / "positions.csv"
    pd.DataFrame([{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]).to_csv(positions, index=False)
    taq = tmp_path / "EQY_US_ALL_NBBO_20240102.csv"
    pd.DataFrame(rows, columns=header).to_csv(taq, sep="|", index=False)
    return positions, taq


def test_taq_appendage_reconstruction_replays_asof_entry_and_exit_quotes(tmp_path, monkeypatch):
    monkeypatch.setattr(taq_adapter, "CHUNK_ROWS", 2)
    positions, taq = _input_files(tmp_path, [
        _record("093004000000000", sequence=18_000_000_000_000_000_001),
        _record(
            "093004500000000", indicator="T", sequence=18_000_000_000_000_000_002,
            best_bid="9.5", best_bid_size="80", best_ask="", best_ask_size="",
        ),
        _record("155954000000000", sequence=18_000_000_000_000_000_003, bid="11", ask="12"),
    ])
    normalized = tmp_path / "normalized.csv"
    result = normalize_taq(
        positions_path=positions, input_path=taq, output_path=normalized,
    )

    assert result["summary"]["quote_snapshots_selected"] == 2
    quotes = pd.read_csv(normalized)
    assert quotes.iloc[0].bid == 9.5
    assert quotes.iloc[0].ask == 10.0
    assert str(quotes.iloc[0].sequence) == "18000000000000000002"
    replay = replay_quotes(
        positions_path=positions, quotes_path=normalized,
        output_path=tmp_path / "quote_replay.json", starting_capital=1000,
        fee_bps_per_side=0, borrow_apr=0, replicates=20,
    )
    assert replay["summary"]["quote_complete"] is True
    daily = pd.read_csv(tmp_path / "quote_replay_daily.csv")
    assert daily.iloc[0].daily_return == pytest.approx(0.10)


def test_taq_normalizer_excludes_updates_at_exact_order_timestamps(tmp_path):
    positions, taq = _input_files(tmp_path, [
        _record("093004999999999", sequence=1, bid="9", ask="10",
                bid_size="100000", ask_size="100000"),
        _record("093005000000000", sequence=2, bid="19", ask="20",
                bid_size="100000", ask_size="100000"),
        _record("155954999999999", sequence=3, bid="11", ask="12",
                bid_size="100000", ask_size="100000"),
        _record("155955000000000", sequence=4, bid="21", ask="22",
                bid_size="100000", ask_size="100000"),
    ])
    normalized = tmp_path / "normalized.csv"
    result = normalize_taq(
        positions_path=positions, input_path=taq, output_path=normalized,
    )

    assert result["summary"]["quote_snapshots_selected"] == 2
    quotes = pd.read_csv(normalized)
    assert quotes.iloc[0].bid == 9.0
    assert quotes.iloc[0].ask == 10.0
    assert quotes.iloc[1].bid == 11.0
    assert quotes.iloc[1].ask == 12.0
    replay = replay_quotes(
        positions_path=positions, quotes_path=normalized,
        output_path=tmp_path / "quote_replay.json", fee_bps_per_side=0,
        borrow_apr=0, replicates=20,
    )
    assert replay["summary"]["quote_complete"] is True
    daily = pd.read_csv(tmp_path / "quote_replay_daily.csv")
    assert daily.iloc[0].daily_return == pytest.approx(0.10)


def test_taq_normalizer_stops_after_final_target_order_is_resolved(tmp_path, monkeypatch):
    monkeypatch.setattr(taq_adapter, "CHUNK_ROWS", 1)
    positions, taq = _input_files(tmp_path, [
        _record("093004000000000", sequence=1),
        _record("155954000000000", sequence=2, bid="11", ask="12"),
        _record("093004000000000", symbol="ZZZ", sequence=3),
        _record("093005000000000", symbol="ZZZ", sequence=4),
    ])
    original_read_csv = taq_adapter.pd.read_csv
    chunks_read = []

    def track_chunks(*args, **kwargs):
        reader = original_read_csv(*args, **kwargs)
        if "chunksize" not in kwargs:
            return reader

        def observed_chunks():
            for chunk in reader:
                chunks_read.append(chunk)
                yield chunk

        return observed_chunks()

    monkeypatch.setattr(taq_adapter.pd, "read_csv", track_chunks)
    normalized = tmp_path / "normalized.csv"
    result = normalize_taq(
        positions_path=positions, input_path=taq, output_path=normalized,
    )

    assert len(chunks_read) == 3
    assert result["summary"]["quote_snapshots_selected"] == 2
    quotes = pd.read_csv(normalized)
    assert quotes.iloc[0].bid == 9.0
    assert quotes.iloc[1].bid == 11.0


def test_taq_normalizer_rejects_unsorted_symbols_before_early_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(taq_adapter, "CHUNK_ROWS", 10)
    positions, taq = _input_files(tmp_path, [
        _record("093004000000000", symbol="AAA", sequence=1),
        _record("093004000000000", symbol="ZZZ", sequence=2),
        _record("093004000000000", symbol="BBB", sequence=3),
    ])

    with pytest.raises(ValueError, match="sorted by symbol"):
        normalize_taq(
            positions_path=positions, input_path=taq,
            output_path=tmp_path / "normalized.csv",
        )


def test_taq_maps_nonfirm_and_luld_updates_to_nonexecutable_snapshots(tmp_path):
    positions, taq = _input_files(tmp_path, [
        _record("093004000000000", source="N", indicator="4", condition="N"),
        _record(
            "155954000000000", source="N", indicator="2", sequence=2,
            bid="", bid_size="", ask="", ask_size="", condition="R",
            best_bid="11", best_bid_size="100", best_ask="12", best_ask_size="100",
            luld="B",
        ),
    ])
    normalized = tmp_path / "normalized.csv"
    result = normalize_taq(
        positions_path=positions, input_path=taq, output_path=normalized,
    )

    assert result["summary"]["quote_snapshots_selected"] == 2
    quotes = pd.read_csv(normalized)
    assert quotes.iloc[0].firm == False
    assert quotes.iloc[1].luld == True
    assert quotes.iloc[1].bid == 11.0
    assert quotes.iloc[1].ask == 12.0


@pytest.mark.parametrize(
    "indicator,unsafe",
    [
        ("", False), ("A", False), ("B", True), ("C", True),
        ("D", True), ("E", True), ("F", True), ("G", True),
        ("H", True), ("I", True), ("?", True),
    ],
)
def test_taq_luld_nbbo_indicator_uses_execution_semantics(indicator, unsafe):
    assert taq_adapter._luld_nbbo_unsafe(indicator) is unsafe


def test_taq_fast_trading_condition_is_tape_specific(tmp_path):
    positions, taq = _input_files(tmp_path, [
        _record(
            "093004000000000", source="C", indicator="G", sequence=1,
            condition="F",
        ),
        _record(
            "155954000000000", source="N", indicator="4", sequence=2,
            condition="F", bid="11", ask="12",
        ),
    ])
    normalized = tmp_path / "normalized.csv"
    result = normalize_taq(
        positions_path=positions, input_path=taq, output_path=normalized,
    )

    assert result["summary"]["quote_snapshots_selected"] == 2
    quotes = pd.read_csv(normalized)
    assert quotes.iloc[0].firm == False
    assert quotes.iloc[1].firm == True
    assert not taq_adapter._condition_ok("C", "C")
    assert not taq_adapter._condition_ok("O", "C")
    assert not taq_adapter._condition_ok("O", "N")


@pytest.mark.parametrize(
    "source,value,expected",
    [
        ("C", "", False), ("C", "A", True), ("C", "C", True),
        ("C", "D", False), ("C", "E", True),
        ("N", "0", False), ("N", "1", True), ("N", "2", True),
        ("N", "", None),
    ],
)
def test_taq_short_sale_restriction_values_are_tape_specific(source, value, expected):
    assert taq_adapter._parse_short_sale_restriction(value, source) is expected


def test_taq_normalizer_preserves_short_sale_restriction_state(tmp_path):
    positions, taq = _input_files(tmp_path, [
        _record(
            "093004000000000", source="N", indicator="4",
            short_sale_restriction="1",
        ),
        _record(
            "155954000000000", source="N", indicator="1", sequence=2,
            short_sale_restriction="2",
        ),
    ])
    normalized = tmp_path / "normalized.csv"
    normalize_taq(positions_path=positions, input_path=taq, output_path=normalized)

    quotes = pd.read_csv(normalized)
    assert quotes.short_sale_restricted.tolist() == [True, True]
    assert quotes.firm.tolist() == [True, False]


def test_taq_normalizer_marks_missing_short_sale_field_unknown(tmp_path):
    positions, taq = _input_files(tmp_path, [
        _record("093004000000000", sequence=1),
        _record("155954000000000", sequence=2),
    ])
    old_header = [name for name in HEADER if name != "Short_Sale_Restriction_Indicator"]
    old_rows = [
        [value for name, value in zip(HEADER, row) if name != "Short_Sale_Restriction_Indicator"]
        for row in pd.read_csv(taq, sep="|", dtype=str, keep_default_na=False).itertuples(
            index=False, name=None,
        )
    ]
    pd.DataFrame(old_rows, columns=old_header).to_csv(taq, sep="|", index=False)
    normalized = tmp_path / "normalized.csv"
    normalize_taq(positions_path=positions, input_path=taq, output_path=normalized)

    quotes = pd.read_csv(normalized)
    assert quotes.short_sale_restricted.isna().all()


def test_taq_adapter_rejects_unrecognized_header_and_bad_message_indicator(tmp_path):
    incomplete_header = [column for column in HEADER if column != "Best_Bid_Size"]
    positions, taq = _input_files(
        tmp_path,
        [[value for index, value in enumerate(_record("093004000000000")) if index != 17]],
        header=incomplete_header,
    )
    with pytest.raises(ValueError, match="missing required fields"):
        normalize_taq(
            positions_path=positions, input_path=taq,
            output_path=tmp_path / "normalized.csv",
        )

    positions, taq = _input_files(
        tmp_path, [_record("093004000000000", indicator="?", sequence=1)],
    )
    with pytest.raises(ValueError, match="unsupported TAQ NBBO indicator"):
        normalize_taq(
            positions_path=positions, input_path=taq,
            output_path=tmp_path / "normalized.csv",
        )


@pytest.mark.parametrize(
    "raw, fractional_ns",
    [
        ("093004", 0),
        ("093004123", 123_000_000),
        ("093004123456", 123_456_000),
        ("093004123456789", 123_456_789),
    ],
)
def test_taq_timestamp_precision_preserves_fractional_seconds(raw, fractional_ns):
    from stockfish_homonym.train.nyse_taq_nbbo_adapter import _taq_timestamp

    timestamp = _taq_timestamp(pd.Timestamp("2024-01-02"), raw)
    expected_time = pd.Timestamp("2024-01-02 09:30:04", tz="America/New_York")
    assert timestamp.value == expected_time.value + fractional_ns

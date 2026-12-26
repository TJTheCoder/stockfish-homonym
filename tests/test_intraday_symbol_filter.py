import hashlib

import pytest

from stockfish_homonym.data_intraday import load_symbol_list


def test_load_symbol_list_normalizes_deduplicates_and_adds_benchmark(tmp_path):
    roster = tmp_path / "common_stocks.txt"
    contents = "aapl\nMSFT\nAAPL\n# comment\n"
    roster.write_text(contents)

    symbols, manifest = load_symbol_list(roster, benchmark="spy")

    assert symbols == ["AAPL", "MSFT", "SPY"]
    assert manifest["file_symbol_count"] == 2
    assert manifest["requested_symbol_count_including_benchmark"] == 3
    assert manifest["benchmark_added"] is True
    assert manifest["sha256"] == hashlib.sha256(contents.encode()).hexdigest()


def test_load_symbol_list_rejects_empty_roster(tmp_path):
    roster = tmp_path / "empty.txt"
    roster.write_text("# no symbols\n\n")

    with pytest.raises(ValueError, match="no tickers"):
        load_symbol_list(roster)

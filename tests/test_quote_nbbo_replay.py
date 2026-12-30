import json

import pandas as pd
import pytest

import stockfish_homonym.train.quote_nbbo_replay as quote_replay
from stockfish_homonym.train.quote_nbbo_replay import run


def _write_inputs(tmp_path, *, positions, quotes):
    positions_path = tmp_path / "positions.csv"
    quotes_path = tmp_path / "quotes.csv"
    pd.DataFrame(positions).to_csv(positions_path, index=False)
    pd.DataFrame(quotes).sort_values(
        ["symbol", "timestamp", "sequence"], kind="stable",
    ).to_csv(quotes_path, index=False)
    return positions_path, quotes_path


def _quote(timestamp, symbol, bid, ask, *, bid_size=1000, ask_size=1000,
           firm=True, luld=False, short_sale_restricted=False, sequence=1):
    return {
        "timestamp": timestamp, "symbol": symbol, "sequence": sequence,
        "bid": bid, "bid_size": bid_size, "ask": ask, "ask_size": ask_size,
        "firm": firm, "luld": luld,
        "short_sale_restricted": short_sale_restricted,
    }


def test_quote_replay_uses_side_correct_nbbo_and_asof_without_future_leak(tmp_path):
    positions = [
        {"fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 0.5},
        {"fill_timestamp": "2024-01-02", "symbol": "BBB", "side": "short", "weight": 0.5},
        {"fill_timestamp": "2024-01-03", "symbol": "AAA", "side": "long", "weight": 0.5},
        {"fill_timestamp": "2024-01-03", "symbol": "BBB", "side": "short", "weight": 0.5},
    ]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-01-02 09:30:05", "AAA", 48.0, 49.0),  # exact-time quote is too late
        _quote("2024-01-02 09:30:06", "AAA", 49.0, 50.0),  # must not leak backward
        _quote("2024-01-02 15:59:54", "AAA", 11.0, 12.0),
        _quote("2024-01-02 15:59:55", "AAA", 98.0, 99.0),  # exact-time quote is too late
        _quote("2024-01-02 09:30:04", "BBB", 20.0, 21.0),
        _quote("2024-01-02 15:59:54", "BBB", 18.0, 19.0),
        _quote("2024-01-03 09:30:04", "AAA", 19.0, 20.0),
        _quote("2024-01-03 15:59:54", "AAA", 18.0, 19.0),
        _quote("2024-01-03 09:30:04", "BBB", 10.0, 11.0),
        _quote("2024-01-03 15:59:54", "BBB", 11.0, 12.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    output = tmp_path / "replay.json"
    result = run(
        positions_path=positions_path, quotes_path=quotes_path, output_path=output,
        starting_capital=1000.0, fee_bps_per_side=0.0, borrow_apr=0.0, replicates=20,
    )

    assert result["summary"]["status"] == "quote_complete_counterfactual"
    assert result["summary"]["metrics"]["sessions"] == 2
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    first_long = orders.loc[orders.symbol.eq("AAA") & orders.date.eq("2024-01-02")].iloc[0]
    first_short = orders.loc[orders.symbol.eq("BBB") & orders.date.eq("2024-01-02")].iloc[0]
    assert first_long.entry_price == 10.0
    assert first_long.exit_price == 11.0
    assert first_long.entry_quote_time_et.endswith("09:30:04-05:00")
    assert first_long.exit_quote_time_et.endswith("15:59:54-05:00")
    assert first_long.shares == 50
    assert first_short.entry_price == 20.0
    assert first_short.exit_price == 19.0
    assert first_short.shares == 25
    daily = pd.read_csv(tmp_path / "replay_daily.csv")
    assert daily.iloc[0].daily_return == pytest.approx(0.075)
    assert json.loads(output.read_text())["summary"]["quote_complete"] is True


def test_quote_replay_enforces_daily_gross_entry_notional_cap(tmp_path):
    positions = [
        {"fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 0.75},
        {"fill_timestamp": "2024-01-02", "symbol": "BBB", "side": "long", "weight": 0.75},
    ]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-01-02 15:59:54", "AAA", 10.0, 11.0),
        _quote("2024-01-02 09:30:04", "BBB", 19.0, 20.0),
        _quote("2024-01-02 15:59:54", "BBB", 20.0, 21.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)

    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "capped_replay.json", starting_capital=1000.0,
        fee_bps_per_side=0.0, borrow_apr=0.0, replicates=20,
        max_gross_entry_notional_usd=300.0,
    )

    summary = result["summary"]
    assert summary["max_target_gross_entry_notional_usd"] < 300.0
    assert summary["max_target_gross_entry_notional_usd"] == pytest.approx(300.0)
    assert summary["max_realized_gross_entry_notional_usd"] <= 300.0
    assert summary["sessions_hard_cap_bound"] == 1
    orders = pd.read_csv(tmp_path / "capped_replay_orders.csv")
    assert orders.target_entry_notional_usd.sum() == pytest.approx(300.0)
    assert orders.realized_entry_notional_usd.sum() <= 300.0


def test_quote_replay_caps_gross_exposure_at_current_equity_without_flag(tmp_path):
    positions = [
        {"fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 0.75},
        {"fill_timestamp": "2024-01-02", "symbol": "BBB", "side": "short", "weight": 0.75},
    ]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-01-02 15:59:54", "AAA", 10.0, 11.0),
        _quote("2024-01-02 09:30:04", "BBB", 19.0, 20.0),
        _quote("2024-01-02 15:59:54", "BBB", 20.0, 21.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)

    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "one_x_replay.json", starting_capital=1000.0,
        fee_bps_per_side=0.0, borrow_apr=0.0, replicates=20,
    )

    summary = result["summary"]
    assert summary["max_target_gross_entry_notional_usd"] == pytest.approx(1000.0)
    assert summary["max_target_gross_entry_notional_usd"] <= summary["starting_capital_usd"]
    assert result["settings"]["maximum_gross_leverage"] == 1.0
    orders = pd.read_csv(tmp_path / "one_x_replay_orders.csv")
    assert orders.target_entry_notional_usd.sum() == pytest.approx(1000.0)


def test_quote_replay_moves_exit_to_early_close_from_calendar(tmp_path):
    positions = [{
        "fill_timestamp": "2024-12-24", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-12-24 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-12-24 12:59:54", "AAA", 10.0, 11.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    calendar = tmp_path / "calendar.json"
    calendar.write_text(json.dumps([{
        "date": "2024-12-24", "open": "09:30", "close": "13:00",
    }]))

    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "early_close_replay.json",
        market_calendar_path=calendar, starting_capital=1000.0,
        fee_bps_per_side=0.0, borrow_apr=0.0, replicates=20,
    )

    assert result["summary"]["quote_complete"] is True
    orders = pd.read_csv(tmp_path / "early_close_replay_orders.csv")
    assert orders.iloc[0].target_exit_time_et.endswith("12:59:55-05:00")


def test_quote_replay_rejects_invalid_gross_entry_notional_cap(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-01-02 15:59:54", "AAA", 10.0, 11.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)

    with pytest.raises(ValueError, match="maximum gross entry notional"):
        run(
            positions_path=positions_path, quotes_path=quotes_path,
            output_path=tmp_path / "capped_replay.json",
            max_gross_entry_notional_usd=0.0,
        )


def test_quote_replay_rejects_quotes_stamped_exactly_at_order_time(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:05", "AAA", 9.0, 10.0, sequence=1),
        _quote("2024-01-02 15:59:55", "AAA", 10.0, 11.0, sequence=2),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", replicates=20,
    )

    assert result["summary"]["status"] == "unscored_incomplete_quote_coverage"
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert orders.iloc[0].status == "no_quote_before_order_time"


def test_quote_replay_fails_closed_when_luld_status_is_missing(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-01-02 15:59:54", "AAA", 10.0, 11.0),
    ]
    for quote in quotes:
        quote.pop("luld")
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", replicates=20,
    )

    assert result["summary"]["status"] == "unscored_incomplete_quote_coverage"
    assert result["summary"]["metrics"] is None
    assert result["summary"]["position_status_counts"] == {"luld_status_unknown": 1}
    assert result["summary"]["entry_quote_status_counts"] == {"luld_status_unknown": 1}
    assert result["summary"]["exit_quote_status_counts"] == {"luld_status_unknown": 1}
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert set(orders.status) == {"luld_status_unknown"}
    assert orders.iloc[0].entry_spread_bps == pytest.approx(1052.6315789473683)
    assert orders.iloc[0].target_shares == 1000
    assert bool(orders.iloc[0].displayed_size_covers_target)


def test_quote_replay_audits_later_sessions_after_first_unresolved_session(tmp_path):
    positions = [
        {"fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 0.5},
        {"fill_timestamp": "2024-01-03", "symbol": "AAA", "side": "long", "weight": 0.5},
    ]
    quotes = [
        _quote("2024-01-03 09:30:04", "AAA", 9.0, 10.0),
        _quote("2024-01-03 15:59:54", "AAA", 10.0, 11.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)

    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "full_audit.json", starting_capital=1000.0,
        replicates=20,
    )

    assert result["summary"]["quote_complete"] is False
    assert result["summary"]["position_sessions_in_input"] == 2
    assert result["summary"]["position_sessions_with_complete_order_quotes"] == 1
    assert result["summary"]["unprocessed_position_rows"] == 0
    assert result["summary"]["metrics"] is None
    orders = pd.read_csv(tmp_path / "full_audit_orders.csv")
    assert len(orders) == 2
    assert set(orders.date) == {"2024-01-02", "2024-01-03"}


@pytest.mark.parametrize(
    "latest, expected",
    [
        ({"bid": 11.0, "ask": 10.0, "firm": True, "luld": False}, "invalid_or_crossed_quote"),
        ({"bid": 9.0, "ask": 10.0, "firm": False, "luld": False}, "nonfirm_quote"),
        ({"bid": 9.0, "ask": 10.0, "firm": True, "luld": True}, "luld_quote"),
    ],
)
def test_latest_invalid_quote_does_not_fall_back_to_older_valid_quote(tmp_path, latest, expected):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:03", "AAA", 9.0, 10.0, sequence=1),
        _quote("2024-01-02 09:30:04", "AAA", latest["bid"], latest["ask"],
               firm=latest["firm"], luld=latest["luld"], sequence=2),
        _quote("2024-01-02 15:59:55", "AAA", 10.0, 11.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", replicates=20,
    )

    assert result["summary"]["status"] == "unscored_incomplete_quote_coverage"
    assert result["summary"]["metrics"] is None
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert orders.iloc[0].status == expected
    assert result["summary"]["unprocessed_position_rows"] == 0


def test_quote_replay_rejects_stale_quotes_and_insufficient_displayed_size(tmp_path):
    positions = [
        {"fill_timestamp": "2024-01-02", "symbol": "STALE", "side": "long", "weight": 0.5},
        {"fill_timestamp": "2024-01-02", "symbol": "SMALL", "side": "long", "weight": 0.5},
    ]
    quotes = [
        _quote("2024-01-02 09:29:59", "STALE", 9.0, 10.0),
        _quote("2024-01-02 15:59:55", "STALE", 10.0, 11.0),
        _quote("2024-01-02 09:30:04", "SMALL", 9.0, 10.0, bid_size=1, ask_size=1),
        _quote("2024-01-02 15:59:54", "SMALL", 10.0, 11.0, bid_size=1, ask_size=1),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", max_quote_age_seconds=2.0,
        starting_capital=1000.0, replicates=20,
    )

    assert result["summary"]["metrics"] is None
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert set(orders.status) == {"stale_quote", "insufficient_top_size"}


@pytest.mark.parametrize(
    "restriction,expected",
    [(True, "short_sale_restriction_active"), (None, "short_sale_restriction_unknown")],
)
def test_quote_replay_does_not_score_short_entry_without_clear_rule201_status(
    tmp_path, restriction, expected,
):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "short", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0,
               short_sale_restricted=restriction, sequence=1),
        _quote("2024-01-02 15:59:54", "AAA", 8.0, 9.0, sequence=2),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", fee_bps_per_side=0.0,
        borrow_apr=0.0, starting_capital=1000.0, replicates=20,
    )

    assert result["summary"]["quote_complete"] is False
    assert result["summary"]["metrics"] is None
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert orders.iloc[0].status == expected


def test_quote_replay_treats_absent_rule201_column_as_unknown_for_shorts(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "short", "weight": 0.5,
    }]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0, sequence=1),
        _quote("2024-01-02 15:59:54", "AAA", 8.0, 9.0, sequence=2),
    ]
    for quote in quotes:
        quote.pop("short_sale_restricted")
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", starting_capital=1000.0,
        fee_bps_per_side=0.0, borrow_apr=0.0, replicates=20,
    )

    assert result["summary"]["quote_complete"] is False
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert orders.iloc[0].status == "short_sale_restriction_unknown"


def test_quote_replay_scores_short_only_when_entry_rule201_status_is_clear(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "short", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0,
               short_sale_restricted=False, sequence=1),
        _quote("2024-01-02 15:59:54", "AAA", 8.0, 9.0, sequence=2),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", fee_bps_per_side=0.0,
        borrow_apr=0.0, starting_capital=1000.0, replicates=20,
    )

    assert result["summary"]["quote_complete"] is True
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert orders.iloc[0].status == "ok"
    assert orders.iloc[0].entry_short_sale_restricted == False


def test_quote_replay_keeps_long_entry_scored_when_rule201_status_is_unknown(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:04", "AAA", 9.0, 10.0,
               short_sale_restricted=None, sequence=1),
        _quote("2024-01-02 15:59:54", "AAA", 11.0, 12.0,
               short_sale_restricted=None, sequence=2),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", fee_bps_per_side=0.0,
        borrow_apr=0.0, replicates=20,
    )

    assert result["summary"]["quote_complete"] is True


def test_quote_replay_can_carry_persistent_nbbo_without_age_cutoff(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "PERSIST", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:01", "PERSIST", 9.0, 10.0),
        _quote("2024-01-02 15:59:30", "PERSIST", 11.0, 12.0),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "persistent.json", max_quote_age_seconds=None,
        starting_capital=1000.0, fee_bps_per_side=0.0, borrow_apr=0.0,
        replicates=20,
    )

    assert result["summary"]["quote_complete"] is True
    assert result["settings"]["max_quote_age_seconds"] is None
    orders = pd.read_csv(tmp_path / "persistent_orders.csv")
    assert orders.iloc[0].status == "ok"
    assert orders.iloc[0].entry_quote_age_seconds == 4.0
    assert orders.iloc[0].exit_quote_age_seconds == 25.0


def test_quote_replay_validates_duplicate_sequence_and_time_configuration(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quote = _quote("2024-01-02 09:30:05", "AAA", 9.0, 10.0)
    positions_path, quotes_path = _write_inputs(
        tmp_path, positions=positions, quotes=[quote, quote],
    )
    with pytest.raises(ValueError, match="duplicate symbol/timestamp/sequence"):
        run(
            positions_path=positions_path, quotes_path=quotes_path,
            output_path=tmp_path / "replay.json",
        )


def test_quote_replay_requires_ordered_regular_session_times(tmp_path):
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [_quote("2024-01-02 09:30:05", "AAA", 9.0, 10.0)]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    with pytest.raises(ValueError, match="ordered inside"):
        run(
            positions_path=positions_path, quotes_path=quotes_path,
            output_path=tmp_path / "replay.json", entry_time="16:00:00",
            exit_time="15:59:55",
        )


def test_quote_replay_carries_asof_state_across_csv_chunk_boundaries(tmp_path, monkeypatch):
    monkeypatch.setattr(quote_replay, "QUOTE_CHUNK_ROWS", 2)
    positions = [{
        "fill_timestamp": "2024-01-02", "symbol": "AAA", "side": "long", "weight": 1.0,
    }]
    quotes = [
        _quote("2024-01-02 09:30:02", "AAA", 9.0, 10.0, sequence=1),
        _quote("2024-01-02 09:30:04", "AAA", 9.5, 10.5, sequence=2),
        _quote("2024-01-02 15:59:54", "AAA", 11.0, 12.0, sequence=3),
    ]
    positions_path, quotes_path = _write_inputs(tmp_path, positions=positions, quotes=quotes)
    result = run(
        positions_path=positions_path, quotes_path=quotes_path,
        output_path=tmp_path / "replay.json", max_quote_age_seconds=2.0,
        starting_capital=1000.0, fee_bps_per_side=0.0, borrow_apr=0.0,
        replicates=20,
    )

    assert result["summary"]["quote_complete"] is True
    orders = pd.read_csv(tmp_path / "replay_orders.csv")
    assert orders.iloc[0].entry_quote_time_et.endswith("09:30:04-05:00")
    assert orders.iloc[0].entry_price == 10.5
    assert orders.iloc[0].exit_price == 11.0

import pytest

from stockfish_homonym.train.paper_risk import (
    one_x_gross_limit,
    remaining_entry_budget,
    require_entry_plan_within_one_x,
)


def test_one_x_limit_ignores_reported_broker_buying_power():
    assert one_x_gross_limit(equity_usd=100_000.0) == 100_000.0
    assert one_x_gross_limit(equity_usd=80_000.0) == 80_000.0
    assert one_x_gross_limit(equity_usd=250_000.0) == 100_000.0


def test_remaining_budget_counts_long_short_gross_and_open_entries():
    assert remaining_entry_budget(
        equity_usd=100_000.0,
        existing_position_gross_usd=60_000.0,
        open_entry_order_gross_usd=15_000.0,
    ) == 25_000.0


def test_entry_plan_is_rejected_if_total_gross_exceeds_one_x():
    with pytest.raises(ValueError, match="1x gross exposure cap"):
        require_entry_plan_within_one_x(
            equity_usd=100_000.0,
            existing_position_gross_usd=70_000.0,
            open_entry_order_gross_usd=20_000.0,
            proposed_entry_gross_usd=10_000.01,
        )


def test_entry_plan_accepts_exact_one_x_limit():
    result = require_entry_plan_within_one_x(
        equity_usd=100_000.0,
        existing_position_gross_usd=20_000.0,
        open_entry_order_gross_usd=5_000.0,
        proposed_entry_gross_usd=75_000.0,
    )
    assert result["gross_after_proposed_usd"] == 100_000.0
    assert result["maximum_gross_leverage"] == 1.0


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_equity_is_rejected(value):
    with pytest.raises(ValueError, match="equity"):
        one_x_gross_limit(equity_usd=value)

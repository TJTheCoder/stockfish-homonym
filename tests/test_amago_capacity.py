import pandas as pd

from stockfish_homonym.train.amago_capacity import build_report


def test_capacity_report_counts_ruin_order_then_ignores_post_ruin_orders():
    actions = {
        73: [
            {"date": "2026-05-12", "decision_date": "2026-05-11",
             "weights": {"A": -1.0}, "equity": 1.1, "daily_return": 0.1},
            {"date": "2026-05-13", "decision_date": "2026-05-12",
             "weights": {"A": -1.0}, "equity": 1e-12, "daily_return": -1.0},
            {"date": "2026-05-14", "decision_date": "2026-05-13",
             "weights": {"A": -1.0}, "equity": 0.9, "daily_return": 899_999_999_999.0},
        ]
    }
    index = pd.MultiIndex.from_tuples([
        ("2026-05-11", "A"), ("2026-05-12", "A"), ("2026-05-13", "A")
    ])
    adv = pd.Series([10.0, 10.0, 10.0], index=index)

    report = build_report(actions, adv, [100_000])

    seed = report["seeds"]["73"]
    assert seed["valid_sessions"] == 2
    assert seed["valid_order_observations"] == 2
    assert seed["ruin_event_date"] == "2026-05-13"
    assert seed["post_ruin_orders_ignored"] == 1
    assert seed["ending_equity_multiple"] == 1e-12

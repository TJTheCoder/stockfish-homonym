import pandas as pd

from stockfish_homonym.train.amago_capacity import build_report, read_actions, read_adv


def test_capacity_action_symbols_use_canonical_dot_to_dash_names(tmp_path):
    import csv
    import gzip
    import json

    run = tmp_path / "amago_common_seed1"
    run.mkdir()
    path = run / "test_intraday_actions.csv.gz"
    with gzip.open(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target_weights_json"])
        writer.writeheader()
        writer.writerow({"target_weights_json": json.dumps({"BRK.B": -0.5})})

    actions, symbols = read_actions(tmp_path, [1])

    assert symbols == {"BRK-B"}
    assert actions[1][0]["weights"] == {"BRK-B": -0.5}


def test_capacity_adv_keeps_invalid_bar_session_in_rolling_calendar(tmp_path):
    bars = tmp_path / "bars.csv"
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    frame = pd.DataFrame({
        "timestamp": dates,
        "symbol": "AAA",
        "open": 10.0,
        "high": 11.0,
        "low": 9.0,
        "close": 10.0,
        "volume": 10.0,
    })
    frame.loc[9, "high"] = 9.0
    frame.to_csv(bars, index=False)

    adv = read_adv(bars, {"AAA"}, chunksize=7)

    assert pd.isna(adv.loc[("2026-01-29", "AAA")])
    assert adv.loc[("2026-01-30", "AAA")] == 100.0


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

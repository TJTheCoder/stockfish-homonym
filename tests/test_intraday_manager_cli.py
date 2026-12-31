import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from stockfish_homonym.train import intraday_manager
from stockfish_homonym.train.intraday_manager import (
    ManagerRunner,
    _delayed_action,
    _prepare_output_directory,
)


def _parse_with_stubbed_train(monkeypatch, extra_args):
    captured = []
    monkeypatch.setattr(intraday_manager, "train", captured.append)
    monkeypatch.setattr(sys, "argv", ["intraday_manager", "--bars", "bars.csv", *extra_args])
    intraday_manager.main()
    assert len(captured) == 1
    return captured[0]


def test_short_cli_defaults_to_conservative_rule201_proxy(monkeypatch):
    args = _parse_with_stubbed_train(monkeypatch, ["--side", "short"])

    assert args.rule201_trigger_drop_pct == pytest.approx(10.0)
    assert not args.disable_rule201_trigger_proxy
    assert args.downside_risk_aversion == pytest.approx(0.0)


def test_cli_accepts_downside_reward_penalty(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "short", "--downside-risk-aversion", "10"],
    )

    assert args.downside_risk_aversion == pytest.approx(10.0)


def test_short_cli_accepts_benchmark_trend_gate(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch,
        ["--side", "short", "--short-benchmark-trend-sma", "50"],
    )

    assert args.short_benchmark_trend_sma == 50


def test_long_cli_rejects_short_benchmark_trend_gate(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["intraday_manager", "--bars", "bars.csv",
         "--short-benchmark-trend-sma", "50"],
    )
    with pytest.raises(SystemExit):
        intraday_manager.main()


def test_cli_accepts_intraday_momentum_prior(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "long", "--intraday-momentum-prior-scale", "0.25"],
    )

    assert args.intraday_momentum_prior_scale == pytest.approx(0.25)


def test_cli_accepts_hourly_vol_adjusted_78bar_prior(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--vol-adjusted-78bar-prior-scale", "0.25"],
    )

    assert args.vol_adjusted_78bar_prior_scale == pytest.approx(0.25)


def test_intraday_manager_identifies_bar_frequency_from_timestamps():
    daily = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-02 09:30", "2024-01-03 09:30"]),
    })
    hourly = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2024-01-02 09:30", "2024-01-02 10:30", "2024-01-02 11:30",
            "2024-01-03 09:30", "2024-01-03 10:30", "2024-01-03 11:30",
        ]),
    })

    assert not intraday_manager._has_intraday_bars(daily)
    assert intraday_manager._has_intraday_bars(hourly)


def test_prior_scales_are_restricted_to_their_feature_bar_frequency():
    with pytest.raises(ValueError, match="daily 120-session feature"):
        intraday_manager._validate_prior_bar_compatibility(
            momentum_prior_scale=0.25,
            vol_adjusted_78bar_prior_scale=0.0,
            is_intraday_panel=True,
        )
    with pytest.raises(ValueError, match="requires intraday bars"):
        intraday_manager._validate_prior_bar_compatibility(
            momentum_prior_scale=0.0,
            vol_adjusted_78bar_prior_scale=0.25,
            is_intraday_panel=False,
        )


def test_cli_accepts_trailing_range_reversal_prior(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "short", "--range-reversal-prior-scale", "1"],
    )

    assert args.range_reversal_prior_scale == pytest.approx(1.0)


def test_cli_accepts_static_symbol_exclusion_file(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch,
        ["--side", "short", "--excluded-symbols-file", "excluded.txt"],
    )

    assert args.excluded_symbols_file == "excluded.txt"


def test_cli_accepts_dated_split_actions_for_price_eligibility(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch,
        ["--reverse-split-actions", "split_actions.csv"],
    )

    assert args.reverse_split_actions == "split_actions.csv"


def test_cli_accepts_training_state_resume_epoch(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--resume-from-epoch", "8"],
    )

    assert args.resume_from_epoch == 8


def test_cli_rejects_training_resume_with_eval_checkpoint(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["intraday_manager", "--bars", "bars.csv", "--eval-checkpoint", "policy.pt",
         "--resume-from-epoch", "8"],
    )
    with pytest.raises(SystemExit):
        intraday_manager.main()


def test_resume_requires_existing_training_state_checkpoint(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="checkpoint for epoch 8"):
        _prepare_output_directory(output, resume_from_epoch=8)

    checkpoint = (
        output / "intraday_manager" / "ckpts" / "training_states"
        / "intraday_manager_epoch_8"
    )
    checkpoint.mkdir(parents=True)

    _prepare_output_directory(output, resume_from_epoch=8)

    with pytest.raises(FileNotFoundError, match="checkpoint for epoch 9"):
        _prepare_output_directory(output, resume_from_epoch=9)
    with pytest.raises(FileExistsError):
        _prepare_output_directory(output, resume_from_epoch=None)


def test_cli_accepts_nonnegative_signal_lag(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--signal-lag-sessions", "1"],
    )

    assert args.signal_lag_sessions == 1


def test_cli_accepts_validation_checkpoint_bootstrap_replicates(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch,
        ["--validation-only", "--validation-bootstrap-replicates", "321"],
    )

    assert args.validation_only
    assert args.validation_bootstrap_replicates == 321


def test_cli_rejects_too_few_validation_checkpoint_bootstrap_replicates(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["intraday_manager", "--bars", "bars.csv",
         "--validation-bootstrap-replicates", "99"],
    )
    with pytest.raises(SystemExit):
        intraday_manager.main()


def test_cli_accepts_signal_lag_steps_alias(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--signal-lag-steps", "1"],
    )

    assert args.signal_lag_sessions == 1


def test_delayed_action_uses_prior_signal_and_warms_up_in_cash():
    from collections import deque

    pending = deque()
    first = np.asarray([1, 0, 0], dtype=np.int8)
    second = np.asarray([0, 1, 0], dtype=np.int8)
    warmup, warmup_time = _delayed_action(first, pending, 1, "2024-01-02")
    applied, signal_time = _delayed_action(second, pending, 1, "2024-01-03")

    np.testing.assert_array_equal(warmup, np.zeros(3, dtype=np.int8))
    assert warmup_time is None
    np.testing.assert_array_equal(applied, first)
    assert signal_time == "2024-01-02"


def test_cli_can_disable_fixed_cardinality_calibration(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "long", "--disable-cardinality-calibration"],
    )

    assert args.disable_cardinality_calibration


def test_cli_can_disable_global_trade_gate(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "long", "--disable-trade-gate"],
    )

    assert args.disable_trade_gate


def test_cli_accepts_trade_gate_initial_logit(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "long", "--trade-gate-initial-logit", "0"],
    )

    assert args.trade_gate_initial_logit == pytest.approx(0.0)


def test_manager_runner_threshold_allows_cash_and_caps_selected_count():
    class DummyPolicy:
        pass_obs_keys_to_actor = ["trade_eligible_mask"]

        def init_hidden_state(self, batch, device):
            return None

        def get_state_embedding(self, obs, rl2s, time_index, hidden):
            return None, hidden

        def actor(self, state, straight_from_obs):
            probs = torch.tensor([[[[0.9, 0.7, 0.4, 0.2]]]])
            return SimpleNamespace(probs=probs)

    obs = {
        "stock_features": np.zeros((4, 12), dtype=np.float32),
        "security_ids": np.arange(4, dtype=np.int64),
        "active_mask": np.ones(4, dtype=np.int8),
        "price_valid_mask": np.ones(4, dtype=np.int8),
        "trade_eligible_mask": np.ones(4, dtype=np.int8),
        "global_features": np.zeros(10, dtype=np.float32),
    }
    runner = ManagerRunner(DummyPolicy(), torch.device("cpu"), 4, 2, 0.5)
    runner.reset()
    assert runner.act(obs).tolist() == [1, 1, 0, 0]
    runner.selection_probability_threshold = 0.95
    assert runner.act(obs).tolist() == [0, 0, 0, 0]


def test_short_cli_can_explicitly_disable_rule201_for_counterfactual(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "short", "--disable-rule201-trigger-proxy"],
    )

    assert args.rule201_trigger_drop_pct is None
    assert args.disable_rule201_trigger_proxy


def test_short_cli_preserves_explicit_rule201_threshold(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch, ["--side", "short", "--rule201-trigger-drop-pct", "7.5"],
    )

    assert args.rule201_trigger_drop_pct == pytest.approx(7.5)


def test_short_cli_accepts_open_gap_rule201_sensitivity(monkeypatch):
    args = _parse_with_stubbed_train(
        monkeypatch,
        ["--side", "short", "--rule201-open-gap-drop-pct", "10"],
    )

    assert args.rule201_open_gap_drop_pct == pytest.approx(10.0)


@pytest.mark.parametrize("extra_args", [
    ["--side", "short", "--rule201-trigger-drop-pct", "0"],
    ["--side", "long", "--rule201-trigger-drop-pct", "10"],
    ["--side", "short", "--rule201-trigger-drop-pct", "10",
     "--disable-rule201-trigger-proxy"],
    ["--side", "long", "--disable-rule201-trigger-proxy"],
    ["--side", "long", "--rule201-open-gap-drop-pct", "10"],
    ["--side", "short", "--rule201-open-gap-drop-pct", "100"],
])
def test_cli_rejects_conflicting_or_invalid_rule201_options(monkeypatch, extra_args):
    with pytest.raises(SystemExit):
        _parse_with_stubbed_train(monkeypatch, extra_args)


def test_cli_help_mentions_downside_reward_penalty(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["intraday_manager", "--help"])
    with pytest.raises(SystemExit) as exc:
        intraday_manager.main()
    assert exc.value.code == 0
    assert "--downside-risk-aversion" in capsys.readouterr().out


def test_daily_metrics_report_the_hard_notional_and_leverage_limits():
    frame = pd.DataFrame({
        "fill_timestamp": pd.to_datetime([
            "2024-01-02 10:00", "2024-01-02 10:15", "2024-01-03 10:00",
        ]),
        "daily_return": [0.01, -0.005, 0.002],
        "turnover": [0.7, 0.4, 0.5],
        "transaction_cost": [0.0007, 0.0004, 0.0005],
        "borrow_cost": [0.0, 0.0, 0.0],
        "daily_entry_notional_usd": [70_000.0, 100_000.0, 75_000.0],
        "gross_leverage_at_entry": [0.7, 0.5, 0.75],
    })

    metrics, daily = intraday_manager._daily_metrics(frame)

    assert metrics["maximum_daily_entry_notional_usd"] == pytest.approx(100_000.0)
    assert metrics["maximum_gross_leverage_at_entry"] == pytest.approx(0.75)
    assert daily.loc[pd.Timestamp("2024-01-02"), "maximum_daily_entry_notional_usd"] == pytest.approx(100_000.0)

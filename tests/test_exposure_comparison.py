from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

from stockfish_homonym.train import exposure_comparison


def test_seven_action_baseline_retrains_when_compact_weights_are_missing(monkeypatch):
    calls = []

    class FakeExperiment:
        accelerator = SimpleNamespace()

        def start(self):
            calls.append("start")

        def learn(self):
            calls.append("learn")

    def make_experiment(args, prices, split, symbols, *, output, action_env_cls):
        assert output == Path("artifacts/magnificent7_rl")
        assert args.output == str(output)
        calls.append((prices, split, symbols, action_env_cls))
        return FakeExperiment()

    def test_backtest(experiment, prices, symbols, train_end, end, fee_bps, *, action_env_cls):
        calls.append((train_end, end, fee_bps, action_env_cls))
        return {"end": end}

    monkeypatch.setattr(exposure_comparison.market, "_make_experiment", make_experiment)
    monkeypatch.setattr(exposure_comparison.market, "policy_test_backtest", test_backtest)
    args = Namespace(output="temporary-output", fee_bps=5.0)
    prices, split, symbols = object(), SimpleNamespace(train_end=10, validation_end=20, test_end=30), ["AAPL"]

    validation, test = exposure_comparison._baseline_eval(args, prices, split, symbols)

    assert validation == {"end": 19}
    assert test == {"end": 29}
    assert "learn" in calls

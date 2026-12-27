import sys

import pytest

from stockfish_homonym.train import intraday_manager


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


@pytest.mark.parametrize("extra_args", [
    ["--side", "short", "--rule201-trigger-drop-pct", "0"],
    ["--side", "long", "--rule201-trigger-drop-pct", "10"],
    ["--side", "short", "--rule201-trigger-drop-pct", "10",
     "--disable-rule201-trigger-proxy"],
    ["--side", "long", "--disable-rule201-trigger-proxy"],
])
def test_cli_rejects_conflicting_or_invalid_rule201_options(monkeypatch, extra_args):
    with pytest.raises(SystemExit):
        _parse_with_stubbed_train(monkeypatch, extra_args)

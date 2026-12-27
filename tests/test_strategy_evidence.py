import numpy as np

from stockfish_homonym.train.strategy_evidence import (
    analyze_return_stream,
    analyze_returns,
    block_bootstrap_sharpe,
    probabilistic_sharpe,
    wilson_interval,
)


def test_probabilistic_sharpe_is_monotone_in_observed_sharpe():
    low = probabilistic_sharpe(0.5, 1.5, 502, 0.0, 3.0)
    high = probabilistic_sharpe(2.0, 1.5, 502, 0.0, 3.0)
    assert 0.0 < low < 0.5 < high < 1.0


def test_block_bootstrap_is_reproducible_and_has_expected_shape():
    returns = np.array([0.01, -0.005, 0.003, -0.002, 0.004, 0.0])
    first = block_bootstrap_sharpe(
        returns,
        block_days=2,
        replicates=200,
        threshold=1.5,
        rng=np.random.default_rng(19),
    )
    second = block_bootstrap_sharpe(
        returns,
        block_days=2,
        replicates=200,
        threshold=1.5,
        rng=np.random.default_rng(19),
    )
    assert first == second
    assert first["replicates"] == 200
    assert len(first["sharpe_ci95"]) == 2
    assert 0.0 <= first["bootstrap_probability_positive_terminal_return"] <= 1.0


def test_across_seed_report_marks_ruin_and_hit_fraction():
    reports = analyze_returns(
        {
            1: np.array([0.01, -0.01, 0.015, -0.005]),
            2: np.array([-0.1, -1.0]),
        },
        replicates=200,
        bootstrap_seed=4,
        block_days=(1,),
        artifact_count_proxy=2,
    )
    assert reports["across_seeds"]["seed_count"] == 2
    assert reports["across_seeds"]["ruined_runs"] == 1
    assert reports["across_seeds"]["runs_at_or_above_target"] == 1
    assert reports["seeds"][1]["ruined"] is True
    empty_interval = wilson_interval(0, 0)
    assert np.isnan(empty_interval).all()


def test_single_return_stream_reports_dependence_aware_evidence():
    returns = np.array([0.012, -0.009, 0.004, 0.001, -0.003, 0.007])
    report = analyze_return_stream(
        returns, replicates=200, bootstrap_seed=17, block_days=(1, 2),
    )
    assert report["observations"] == len(returns)
    assert np.isfinite(report["hac_lag20_annualized_sharpe"])
    assert report["block_bootstrap"]["2"]["replicates"] == 200
    assert 0.0 <= report["iid_psr_probability_sharpe_at_least_target"] <= 1.0


def test_single_return_stream_rejects_invalid_returns():
    import pytest

    with pytest.raises(ValueError, match="finite one-dimensional"):
        analyze_return_stream(np.array([[0.01, np.nan]]), replicates=200)

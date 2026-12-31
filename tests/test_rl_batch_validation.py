import json

import numpy as np
import pandas as pd
import pytest

from stockfish_homonym.train.rl_batch_validation import run_batch_validation


def _write_checkpoint_streams(run_dir, *, dates, streams, config_overrides=None):
    rows = []
    for checkpoint, values in streams.items():
        rows.extend({
            "checkpoint": checkpoint,
            "session": date,
            "daily_return": float(value),
        } for date, value in zip(dates, values))
    run_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(
        run_dir / "validation_checkpoint_daily_returns.csv", index=False,
    )
    config = {
        "seed": int(run_dir.name.removeprefix("seed")),
        "output": str(run_dir),
        "fee_bps": 10.0,
        "capacity": 4096,
    }
    config.update(config_overrides or {})
    (run_dir / "run_config.json").write_text(json.dumps(config))


def test_joint_batch_validation_combines_all_seed_checkpoints_without_opening_test(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=30)
    rng = np.random.default_rng(7)
    first = rng.normal(0.001, 0.01, size=len(dates))
    second = rng.normal(-0.001, 0.01, size=len(dates))
    third = rng.normal(0.0, 0.01, size=len(dates))
    seed7 = tmp_path / "seed7"
    seed19 = tmp_path / "seed19"
    _write_checkpoint_streams(
        seed7, dates=dates, streams={"epoch-0": first, "epoch-1": second},
    )
    _write_checkpoint_streams(seed19, dates=dates, streams={"epoch-0": third})

    result = run_batch_validation(
        [seed7, seed19], output=tmp_path / "evidence", replicates=100,
        bootstrap_seed=9,
    )

    assert result["candidate_count"] == 3
    assert result["joint_checkpoint_seed_bootstrap"]["candidates"] == 3
    candidates = pd.read_csv(tmp_path / "evidence/rl_batch_validation_candidates.csv")
    selected_returns = pd.read_csv(
        tmp_path / "evidence/rl_batch_validation_selected_daily_returns.csv",
    )
    assert result["selected_candidate"]["candidate_id"] == candidates.iloc[0].candidate_id
    assert result["selection_scope"]["random_seeds"] == [7, 19]
    assert selected_returns.candidate_id.nunique() == 1
    assert selected_returns.candidate_id.iloc[0] == result["selected_candidate"]["candidate_id"]
    assert result["test_block_opened"] is False
    assert (tmp_path / "evidence/rl_batch_validation_candidates.csv").is_file()
    assert (tmp_path / "evidence/rl_batch_validation_selected_daily_returns.csv").is_file()


def test_joint_batch_validation_rejects_misaligned_validation_dates(tmp_path):
    rng = np.random.default_rng(8)
    first = tmp_path / "seed7"
    second = tmp_path / "seed19"
    _write_checkpoint_streams(
        first, dates=pd.bdate_range("2024-01-02", periods=30),
        streams={"epoch-0": rng.normal(0.0, 0.01, size=30)},
    )
    _write_checkpoint_streams(
        second, dates=pd.bdate_range("2024-01-03", periods=30),
        streams={"epoch-0": rng.normal(0.0, 0.01, size=30)},
    )

    with pytest.raises(ValueError, match="same ordered validation sessions"):
        run_batch_validation(
            [first, second], output=tmp_path / "evidence", replicates=100,
        )


def test_joint_batch_validation_rejects_different_training_configurations(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=30)
    rng = np.random.default_rng(8)
    first = tmp_path / "seed7"
    second = tmp_path / "seed19"
    _write_checkpoint_streams(
        first, dates=dates,
        streams={"epoch-0": rng.normal(0.0, 0.01, size=30)},
    )
    _write_checkpoint_streams(
        second, dates=dates,
        streams={"epoch-0": rng.normal(0.0, 0.01, size=30)},
        config_overrides={"fee_bps": 5.0},
    )

    with pytest.raises(ValueError, match="identical run configurations"):
        run_batch_validation(
            [first, second], output=tmp_path / "evidence", replicates=100,
        )


def test_joint_batch_validation_rejects_duplicate_checkpoint_sessions(tmp_path):
    dates = pd.bdate_range("2024-01-02", periods=30)
    run_dir = tmp_path / "seed7"
    _write_checkpoint_streams(
        run_dir, dates=dates, streams={"epoch-0": np.zeros(len(dates))},
    )
    path = run_dir / "validation_checkpoint_daily_returns.csv"
    pd.concat([pd.read_csv(path), pd.read_csv(path).iloc[[0]]]).to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate checkpoint/session"):
        run_batch_validation(
            [run_dir], output=tmp_path / "evidence", replicates=100,
        )

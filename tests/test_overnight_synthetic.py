import json

from stockfish_homonym import rl
import numpy as np
import pytest

from stockfish_homonym.train.overnight_research import (
    ShuffledSyntheticEvalEnv,
    SyntheticSpec,
    _versions,
    make_security_token_ids,
    synthetic_market,
)
from stockfish_homonym.backtest import chronological_split


def test_manifest_records_the_integrated_rl_version():
    assert _versions()["stockfish-homonym"] == rl.__version__


def _daily_log_returns(prices):
    return np.log(prices.iloc[1:].to_numpy() / prices.iloc[:-1].to_numpy())


def test_synthetic_market_generation_is_reproducible_and_causal_inputs_are_finite():
    prices_a, membership_a = synthetic_market(SyntheticSpec("A", 19))
    prices_b, membership_b = synthetic_market(SyntheticSpec("A", 19))
    assert prices_a.equals(prices_b)
    assert membership_a.equals(membership_b)
    assert np.isfinite(prices_a.to_numpy()).all()
    assert (prices_a.to_numpy() > 0).all()
    assert membership_a.security_id.nunique() == 4


def test_obvious_winner_and_all_declining_tasks_have_analytically_known_ordering():
    prices, _ = synthetic_market(SyntheticSpec("A", 7))
    logs = _daily_log_returns(prices.filter(regex="^SYN-"))
    mean_by_name = logs.mean(axis=0)
    assert mean_by_name.max() > 0.0008
    assert mean_by_name.min() < -0.0005

    declining, _ = synthetic_market(SyntheticSpec("B", 7))
    declining_logs = _daily_log_returns(declining.filter(regex="^SYN-"))
    assert np.all(declining_logs.mean(axis=0) < -0.0008)


def test_independent_task_a_trajectories_use_fresh_prices_and_winner_assignments():
    train, _ = synthetic_market(SyntheticSpec("A", 7, winner_seed=7))
    validation, _ = synthetic_market(SyntheticSpec("A", 7 + 100_004, winner_seed=7))
    test, _ = synthetic_market(SyntheticSpec("A", 7 + 200_003, winner_seed=7))
    panels = [x.filter(regex="^SYN-") for x in (train, validation, test)]
    winners = [int(np.argmax(_daily_log_returns(panel).mean(axis=0))) for panel in panels]
    assert len(set(winners)) == 1
    assert not panels[0].equals(panels[1])
    assert not panels[1].equals(panels[2])


def test_dynamic_rotation_changes_winner_without_fixed_identity_signal():
    prices, _ = synthetic_market(SyntheticSpec("E", 31))
    logs = _daily_log_returns(prices.filter(regex="^SYN-"))
    winners = []
    for start in range(0, 3600, 90):
        winners.append(int(np.argmax(logs[start:start + 90].mean(axis=0))))
    assert len(set(winners)) > 1
    assert len(set(winners[:16])) > 1


def test_no_signal_task_has_near_zero_expected_cross_sectional_return():
    estimates = []
    for seed in range(16):
        prices, _ = synthetic_market(SyntheticSpec("F", seed))
        logs = _daily_log_returns(prices.filter(regex="^SYN-"))
        estimates.append(logs.mean(axis=0).mean())
    assert abs(float(np.mean(estimates))) < 0.00025


def test_identity_generalization_environment_changes_slots_without_changing_names():
    prices, membership = synthetic_market(SyntheticSpec("E", 53))
    split = chronological_split(len(prices))
    env = ShuffledSyntheticEvalEnv(
        prices, membership, train_end=split.train_end, capacity=128,
        start_index=split.validation_end - 1, stop_index=split.validation_end + 20,
        episode_steps=16, security_token_ids=make_security_token_ids(membership, prices.index, split.train_end),
        seed=17,
    )
    obs, _ = env.reset(seed=17, options={"start_index": split.validation_end - 1})
    orders = [obs["security_ids"][obs["active_mask"].astype(bool)].copy()]
    assert orders[-1].tolist() == [
        env.security_token_ids[symbol] for symbol in env._ordered_slots(env._index) if symbol
    ]
    for _ in range(16):
        obs, *_ = env.step(np.r_[1.0, np.zeros(128, dtype=np.float32)])
        orders.append(obs["security_ids"][obs["active_mask"].astype(bool)].copy())
        assert orders[-1].tolist() == [
            env.security_token_ids[symbol] for symbol in env._ordered_slots(env._index) if symbol
        ]
    assert all(sorted(order.tolist()) == sorted(orders[0].tolist()) for order in orders)
    assert any(not np.array_equal(left, right) for left, right in zip(orders, orders[1:]))
    env.close()


def test_shuffled_slot_action_trades_the_security_shown_in_that_slot():
    prices, membership = synthetic_market(SyntheticSpec("E", 53))
    split = chronological_split(len(prices))
    env = ShuffledSyntheticEvalEnv(
        prices, membership, train_end=split.train_end, capacity=128,
        start_index=split.validation_end - 1, stop_index=split.validation_end + 4,
        episode_steps=2,
        security_token_ids=make_security_token_ids(membership, prices.index, split.train_end),
        seed=17,
    )
    obs, _ = env.reset(seed=17, options={"start_index": split.validation_end - 1})
    slots = env._ordered_slots(env._index)
    eligible = np.flatnonzero(obs["trade_eligible_mask"].astype(bool))
    slot = int(eligible[0])
    shown_symbol = slots[slot]
    action = np.zeros(129, dtype=np.float32)
    action[slot + 1] = 1.0

    _, _, _, _, info = env.step(action)

    realized_targets = json.loads(info["target_weights_json"])
    assert set(realized_targets) == {shown_symbol}
    assert realized_targets[shown_symbol] == pytest.approx(1.0)
    env.close()

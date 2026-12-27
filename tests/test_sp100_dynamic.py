import json
import numpy as np
import pandas as pd
import pytest
import torch
import gymnasium as gym

from stockfish_homonym.env.entity_encoder import (
    EntitySetEncoder, EquivariantSecurityActor,
    hierarchical_cash_equity_weights,
)
from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.data_sp100 import _add_security_ids


def decode(action, n_active, capacity=128):
    ids = [f"S{i}" for i in range(n_active)] + [""] * (capacity - n_active)
    mask = np.array([1] * n_active + [0] * (capacity - n_active), dtype=bool)
    return hierarchical_cash_equity_weights(np.asarray(action, np.float32), ids, mask, capacity)


@pytest.mark.parametrize("n_active", [0, 1, 4, 100, 101, 102, 128])
def test_decoder_invariants_across_universe_sizes(n_active):
    rng = np.random.default_rng(23 + n_active)
    action = rng.uniform(-0.1, 1.1, 129).astype(np.float32)
    cash, weights = decode(action, n_active)
    arr = np.array(list(weights.values()))
    assert 0.0 <= cash <= 1.0
    assert np.all(arr >= 0.0)
    assert sum(weights.values()) <= 1.0 + 1e-12
    assert cash + sum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert len(weights) <= n_active


def test_decoder_zero_cash_full_concentrated_and_partial():
    ids = ["A", "B", "C"] + [""] * 125
    eligible = np.array([1, 1, 1] + [0] * 125, dtype=bool)
    action = np.zeros(129, dtype=np.float32)
    action[1] = 1
    cash, weights = hierarchical_cash_equity_weights(action, ids, eligible)
    assert cash == 0.0 and weights == {"A": 1.0}
    action[:] = 0
    assert hierarchical_cash_equity_weights(action, ids, eligible) == (1.0, {})
    action[0] = 1.0
    action[1:4] = 1.0
    cash, weights = hierarchical_cash_equity_weights(action, ids, eligible)
    assert cash == pytest.approx(0.5)
    assert list(weights.values()) == pytest.approx([1 / 6] * 3)
    action[0] = 0.0
    action[1:4] = [0.0, 0.25, 0.0]
    cash, weights = hierarchical_cash_equity_weights(action, ids, eligible)
    assert cash == pytest.approx(0.0)
    assert weights == {"B": pytest.approx(1.0)}


def test_identity_map_bridges_renames_and_keeps_share_classes_distinct():
    rows = pd.DataFrame([
        {"snapshot_date": "2020-01-01", "ticker": "FB", "company_name": "Facebook, Inc."},
        {"snapshot_date": "2022-10-01", "ticker": "META", "company_name": "Meta Platforms, Inc."},
        {"snapshot_date": "2020-01-01", "ticker": "GOOGL", "company_name": "Alphabet Inc. Class A"},
        {"snapshot_date": "2020-01-01", "ticker": "GOOG", "company_name": "Alphabet Inc. Class C"},
        {"snapshot_date": "2020-01-01", "ticker": "BRK-B", "company_name": "Berkshire Hathaway Inc. Class B"},
        {"snapshot_date": "2020-01-01", "ticker": "BRK-A", "company_name": "Berkshire Hathaway Inc. Class A"},
    ])
    out = _add_security_ids(rows)
    assert out.loc[:1, "security_id"].nunique() == 1
    assert out.loc[2:3, "security_id"].nunique() == 2
    assert out.loc[4:5, "security_id"].nunique() == 2


def make_policy_inputs(batch=2, length=3, n=128, ids_vocab=200):
    return {
        "stock_features": torch.randn(batch, length, n, 11),
        "security_ids": torch.randint(1, ids_vocab, (batch, length, n)),
        "active_mask": torch.ones(batch, length, n, dtype=torch.int8),
        "price_valid_mask": torch.ones(batch, length, n, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(batch, length, n, dtype=torch.int8),
        "global_features": torch.randn(batch, length, 9),
    }


def test_entity_encoder_and_shared_actor_are_permutation_equivariant():
    torch.manual_seed(4)
    encoder = EntitySetEncoder(11, 220, 9, d_model=32).eval()
    actor = EquivariantSecurityActor(
        state_dim=24, action_dim=129, discrete=False, gammas=torch.tensor([0.99]),
        n_security_ids=220, d_model=32, n_heads=4, n_layers=1,
    ).eval()
    obs = make_policy_inputs(batch=1, length=2, ids_vocab=200)
    state = torch.randn(1, 2, 24)
    perm = torch.randperm(128)
    perm_obs = {k: v.clone() for k, v in obs.items()}
    for k in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        perm_obs[k] = perm_obs[k][:, :, perm]
    market_a, stock_a = encoder(obs["stock_features"], obs["security_ids"], obs["active_mask"], obs["price_valid_mask"], obs["trade_eligible_mask"], obs["global_features"])
    market_b, stock_b = encoder(perm_obs["stock_features"], perm_obs["security_ids"], perm_obs["active_mask"], perm_obs["price_valid_mask"], perm_obs["trade_eligible_mask"], perm_obs["global_features"])
    assert torch.allclose(market_a, market_b, atol=1e-6)
    assert torch.allclose(stock_b, stock_a[:, :, perm], atol=1e-6)
    out_a = actor.actor_network_forward(state, straight_from_obs=obs)
    out_b = actor.actor_network_forward(state, straight_from_obs=perm_obs)
    assert out_a.shape == (1, 2, 1, 258)
    assert torch.allclose(out_b[..., 0:1], out_a[..., 0:1], atol=1e-6)
    # Means and log-std halves each contain cash followed by 128 stock slots.
    for base in (0, 129):
        expected = out_a[..., base:base + 129].clone()
        expected[..., 1:] = expected[..., 1:][..., perm]
        assert torch.allclose(out_b[..., base:base + 129], expected, atol=1e-6)


def synthetic_market(n=102, days=300):
    dates = pd.bdate_range("2018-01-01", periods=days)
    ids = [f"SEC{i:03d}" for i in range(n)]
    rng = np.random.default_rng(1)
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (days, n)), axis=0)), index=dates, columns=ids)
    prices["SPY"] = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, days)))
    rows = []
    initial = min(n, 100)
    for i in range(initial):
        rows.append({"security_id": ids[i], "ticker": f"T{i}", "snapshot_date": "2018-01-01", "known_from": dates[0].date().isoformat(), "company_name": f"Issuer {i}"})
    for i in range(min(n, 102)):
        if i < 100 or i >= 100:
            rows.append({"security_id": ids[i], "ticker": f"T{i}", "snapshot_date": "2019-01-01", "known_from": dates[160].date().isoformat(), "company_name": f"Issuer {i}"})
    membership = pd.DataFrame(rows).drop_duplicates(["security_id", "snapshot_date"])
    # A real removal is introduced at a third disclosure snapshot.
    rows2 = [{**row, "snapshot_date": "2019-06-01", "known_from": dates[220].date().isoformat()} for row in rows if row["snapshot_date"] == "2019-01-01" and row["security_id"] not in (ids[0], ids[1])]
    membership = pd.concat([membership, pd.DataFrame(rows2)], ignore_index=True)
    return prices, membership, ids


def test_dynamic_env_membership_publication_fees_and_missing_price_writeoff():
    prices, membership, ids = synthetic_market()
    prices.loc[prices.index[180], ids[2]] = np.nan
    env = DynamicSP100Env(prices, membership, train_end=180, capacity=128, start_index=0,
                          stop_index=299, episode_steps=149, fee_bps=5)
    assert len(env._active_by_index[150]) == 100
    assert len(env._active_by_index[161]) == 102
    assert len(env._active_by_index[221]) == 100
    assert env.action_space == gym.spaces.Box(0, 1, shape=(129,), dtype=np.float32)
    obs, _ = env.reset(options={"start_index": 150})
    assert int(obs["active_mask"].sum()) == 100
    # Buy one name, then keep it: actual trade costs are charged once, not every step.
    a = np.zeros(129, dtype=np.float32); a[1] = 1.0
    obs, _, _, _, first = env.step(a)
    assert first["transaction_cost"] > 0
    a[0] = 0.0
    slot = list(sorted(env._active_by_index[151])).index(ids[0])
    # The next observation includes current holdings; set score only on held name.
    a[:] = 0; a[1 + slot] = 1.0
    obs, _, _, _, second = env.step(a)
    assert second["transaction_cost"] == pytest.approx(0.0, abs=1e-10)
    env.close()

    # A held security absent from a newly published roster is sold at the next
    # decision, and that liquidation contributes to the actual trade fee.
    env = DynamicSP100Env(prices, membership, train_end=180, capacity=128, start_index=0,
                          stop_index=299, episode_steps=3, fee_bps=5)
    obs, _ = env.reset(options={"start_index": 220})
    a = np.zeros(129, dtype=np.float32); a[1] = 1.0
    obs, _, _, _, _ = env.step(a)
    a[:] = 0.0
    obs, _, _, _, removal = env.step(a)
    assert ids[0] in json.loads(removal["membership_removals_json"])
    assert removal["transaction_cost"] > 0
    env.close()

    # A price gap on the next close is recorded and the held position is
    # conservatively written down instead of carrying a stale mark.
    env = DynamicSP100Env(prices, membership, train_end=180, capacity=128, start_index=0,
                          stop_index=299, episode_steps=2, fee_bps=5)
    env.reset(options={"start_index": 179})
    a = np.zeros(129, dtype=np.float32)
    a[1 + 2] = 1.0
    _, _, _, _, missing = env.step(a)
    assert ids[2] in json.loads(missing["missing_price_liquidations_json"])
    env.close()


def test_rl_continuous_action_wrapper_roundtrip():
    from stockfish_homonym.rl.envs import MarketRLWrapper
    prices, membership, _ = synthetic_market(n=10)
    # Reduce roster to ten names for a quick wrapper smoke check.
    membership = membership[membership.security_id.str.startswith("SEC00")]
    env = MarketRLWrapper(DynamicSP100Env(prices, membership, train_end=180, capacity=128,
                                   start_index=0, stop_index=299, episode_steps=10))
    timestep, _ = env.reset(seed=4, options={"start_index": 150})
    assert timestep.obs["stock_features"].shape[-2:] == (128, 11)
    action = np.zeros(129, dtype=np.float32); action[0] = 1.0
    _, _, _, _, _ = env.step(action * 2.0 - 1.0)
    env.close()

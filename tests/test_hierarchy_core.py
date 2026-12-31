import numpy as np
import pandas as pd
import pytest
import torch

from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env
from stockfish_homonym.env.hierarchy import (
    DynamicMaskedAllocatorEnv, ManagerCycleEnv, RandomSubsetManager, StructuredBinaryExploration,
    equal_weight_action, mask_allocator_action, selected_ids_from_mask,
)
from stockfish_homonym.env.manager_model import EquivariantManagerActor, EntitySelectionCritic


def market_panel(n=12, days=320):
    dates = pd.bdate_range("2018-01-01", periods=days)
    rng = np.random.default_rng(9)
    names = [f"SEC{i:03d}" for i in range(n)]
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (days, n)), axis=0)),
                          index=dates, columns=names)
    prices["SPY"] = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, days)))
    member = pd.DataFrame({
        "security_id": names, "ticker": names, "company_name": names,
        "snapshot_date": dates[0] - pd.Timedelta(days=2),
        "known_from": dates[124].date().isoformat(),
    })
    return prices, member


def test_manager_mask_resolves_stable_ids_at_current_slot_order():
    assert selected_ids_from_mask([1, 0, 1], ["A", "B", ""], [1, 1, 0]) == {"A"}
    first = selected_ids_from_mask([1, 0], ["A", "B"], [1, 1])
    second = selected_ids_from_mask([1, 0], ["B", "A"], [1, 1])
    assert first == {"A"}
    assert second == {"B"}
    with pytest.raises(ValueError):
        selected_ids_from_mask([1], ["A", "B"], [1, 1])


@pytest.mark.parametrize("exposure", [0, .2, .5, .75, 1.0])
def test_equal_weight_action_roundtrips_target_exposure(exposure):
    from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights
    n, cap = 5, 128
    mask = np.zeros(cap, bool); mask[:n] = True
    action = equal_weight_action(mask, exposure, cap)
    ids = [f"S{i}" for i in range(n)] + [""] * (cap - n)
    cash, weights = hierarchical_cash_equity_weights(action, ids, mask, capacity=cap)
    assert sum(weights.values()) == pytest.approx(exposure, abs=1e-6)
    assert cash == pytest.approx(1 - exposure, abs=1e-6)
    if exposure == 0:
        assert weights == {}
    else:
        assert list(weights.values()) == pytest.approx([exposure / n] * n, abs=1e-6)


def test_allocator_mask_keeps_cash_and_zeroes_excluded_names():
    action = np.ones(129, np.float32)
    selected = np.zeros(128, bool); selected[[2, 17]] = True
    safe = mask_allocator_action(action, selected)
    assert safe[0] == 1
    assert np.flatnonzero(safe[1:]).tolist() == [2, 17]
    empty = mask_allocator_action(action, np.zeros(128, bool))
    assert np.all(empty == 0)


def test_structured_binary_exploration_is_binary_and_seeded():
    a = StructuredBinaryExploration(32, seed=5, eps_start=1, eps_end=1, cardinalities=(0, 4, 8))
    b = StructuredBinaryExploration(32, seed=5, eps_start=1, eps_end=1, cardinalities=(0, 4, 8))
    x = np.zeros((8, 32), np.int64)
    out_a, out_b = a(x, 0), b(x, 0)
    assert np.array_equal(out_a, out_b)
    assert set(np.unique(out_a)).issubset({0, 1})
    assert len(set(out_a.sum(-1).tolist())) > 1


def test_manager_cycle_executes_five_days_in_one_shared_portfolio():
    prices, members = market_panel()
    market = DynamicSP100Env(prices, members, train_end=200, capacity=16,
                             start_index=125, stop_index=260, episode_steps=100,
                             fee_bps=5, security_token_ids={f"SEC{i:03d}": i+2 for i in range(12)})
    env = ManagerCycleEnv(market, cycle_days=5, exposure=.6, daily_gamma=.99)
    obs, _ = env.reset(seed=2, options={"start_index": 130})
    assert obs["stock_features"].shape == (16, 12)
    assert obs["global_features"].shape == (10,)
    act = np.zeros(16, np.int8); act[:12] = 1
    obs2, reward, terminated, _, info = env.step(act)
    assert info["daily_steps"] == 5
    assert info["selected_count"] == 12
    assert market._index == 135
    assert np.isfinite(reward)
    assert market._equity > 0
    assert env.manager_discount == pytest.approx(.99 ** 5)
    env.close()


def test_manager_cycle_scales_exposure_when_policy_abstains():
    prices, members = market_panel()
    market = DynamicSP100Env(
        prices, members, train_end=200, capacity=16, start_index=125,
        stop_index=260, episode_steps=30, fee_bps=0,
        security_token_ids={f"SEC{i:03d}": i+2 for i in range(12)},
    )
    env = ManagerCycleEnv(
        market, cycle_days=1, exposure=0.8, target_selection_count=4,
    )
    env.reset(seed=4, options={"start_index": 130})
    action = np.zeros(16, dtype=np.int8)
    action[0] = 1
    _, _, _, _, info = env.step(action)
    assert info["selected_count"] == 1
    assert info["daily_infos"][0]["target_exposure"] == pytest.approx(0.2)
    env.close()


def test_manager_cycle_caps_dollar_notional_after_equity_grows_above_daily_limit():
    prices, members = market_panel()
    market = DynamicSP100Env(
        prices, members, train_end=200, capacity=16, start_index=125,
        stop_index=260, episode_steps=30, fee_bps=0,
        security_token_ids={f"SEC{i:03d}": i + 2 for i in range(12)},
    )
    env = ManagerCycleEnv(
        market, cycle_days=1, exposure=0.75, target_selection_count=4,
        daily_entry_cap_usd=100_000.0, starting_capital_usd=100_000.0,
    )
    env.reset(seed=4, options={"start_index": 130})
    market._cash = market._equity = market._peak = 2.0
    action = np.zeros(16, dtype=np.int8)
    action[:4] = 1

    _, _, _, _, info = env.step(action)

    daily = info["daily_infos"][0]
    assert daily["target_exposure"] == pytest.approx(0.5)
    assert daily["gross_leverage_at_entry"] == pytest.approx(0.5)
    assert daily["daily_entry_notional_usd"] == pytest.approx(100_000.0)
    assert daily["daily_entry_notional_usd"] <= daily["daily_entry_cap_usd"]
    env.close()


def test_manager_cycle_scales_allocator_weights_to_the_dollar_cap():
    prices, members = market_panel()
    market = DynamicSP100Env(
        prices, members, train_end=200, capacity=16, start_index=125,
        stop_index=260, episode_steps=30, fee_bps=0,
        security_token_ids={f"SEC{i:03d}": i + 2 for i in range(12)},
    )
    env = ManagerCycleEnv(
        market, cycle_days=1, exposure=1.0, target_selection_count=4,
        allocator=lambda _: np.ones(17, dtype=np.float32),
        daily_entry_cap_usd=20_000.0, starting_capital_usd=100_000.0,
    )
    env.reset(seed=4, options={"start_index": 130})
    action = np.zeros(16, dtype=np.int8)
    action[:4] = 1

    _, _, _, _, info = env.step(action)

    daily = info["daily_infos"][0]
    assert daily["target_exposure"] == pytest.approx(0.2)
    assert daily["daily_entry_notional_usd"] == pytest.approx(20_000.0)
    weights = __import__("json").loads(daily["target_weights_json"])
    assert len(weights) == 4
    assert list(weights.values()) == pytest.approx([0.05] * 4)
    env.close()


@pytest.mark.parametrize("cap,capital", [(0.0, 100_000.0), (100_000.0, 0.0),
                                          (float("inf"), 100_000.0)])
def test_manager_cycle_rejects_invalid_dollar_risk_limits(cap, capital):
    prices, members = market_panel()
    market = DynamicSP100Env(
        prices, members, train_end=200, capacity=16, start_index=125,
        stop_index=260, episode_steps=30,
        security_token_ids={f"SEC{i:03d}": i + 2 for i in range(12)},
    )
    with pytest.raises(ValueError, match="daily entry cap and starting capital"):
        ManagerCycleEnv(
            market, daily_entry_cap_usd=cap, starting_capital_usd=capital,
        )
    market.close()


def test_masked_allocator_enforces_manager_approval_and_cycle_frequency():
    prices, members = market_panel()
    env = DynamicMaskedAllocatorEnv(
        prices, members, train_end=200, capacity=16, start_index=125,
        stop_index=260, episode_steps=30, fee_bps=5,
        security_token_ids={f"SEC{i:03d}": i+2 for i in range(12)},
        manager=RandomSubsetManager(k=2), cycle_days=5, manager_seed=11,
    )
    obs, _ = env.reset(seed=11, options={"start_index": 130})
    chosen = set(env.manager_selection)
    actions = np.ones(17, dtype=np.float32)
    seen_decisions = []
    for _ in range(6):
        obs, _, _, _, info = env.step(actions)
        seen_decisions.append(info["manager_decision_id"])
        assert set(__import__("json").loads(info["target_weights_json"])).issubset(set(info["manager_selected_ids"]))
    assert seen_decisions[:5] == [1] * 5
    assert seen_decisions[5] == 2
    assert obs["stock_features"].shape == (16, 12)
    assert len(env.manager_selection) == 2
    env.close()


def test_equivariant_manager_actor_and_set_critic_are_permutation_consistent():
    torch.manual_seed(12)
    B, L, N, D = 2, 3, 16, 32
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    perm = torch.randperm(N)
    permuted = {k: v.clone() for k, v in obs.items()}
    for key in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        permuted[key] = permuted[key][:, :, perm]
    actor = EquivariantManagerActor(D, N, False, torch.tensor([.95]), 10,
                                    d_model=32, n_heads=4, n_layers=1).eval()
    dist = actor(state, straight_from_obs=obs)
    dist_perm = actor(state, straight_from_obs=permuted)
    assert torch.allclose(dist_perm.logits, dist.logits[..., perm], atol=1e-6)

    critic = EntitySelectionCritic(D, N, False, torch.tensor([.95]), 2, 10,
                                   n_numeric=12, n_global=10, d_model=32,
                                   n_heads=4, n_layers=1, d_hidden=32,
                                   output_bins=32, min_return=-20, max_return=20).eval()
    action = (dist.probs > .5).float().unsqueeze(0)
    q = critic(state, action, obs)
    q_perm = critic(state, action[..., perm], permuted)
    assert torch.allclose(q.logits, q_perm.logits, atol=1e-5)
    loss = -critic.bin_dist_to_raw_vals(q).mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters())


def test_manager_momentum_prior_adds_causal_feature_to_each_stock_logit():
    torch.manual_seed(202)
    B, L, N, D = 1, 2, 8, 16
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    common = dict(
        state_dim=D, action_dim=N, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, cardinality_calibration=False, use_trade_gate=False,
    )
    baseline = EquivariantManagerActor(**common, momentum_prior_scale=0.0).eval()
    with_prior = EquivariantManagerActor(**common, momentum_prior_scale=1.0).eval()
    with_prior.load_state_dict(baseline.state_dict())
    base_logits = baseline(state, straight_from_obs=obs).logits
    prior_logits = with_prior(state, straight_from_obs=obs).logits
    expected = obs["stock_features"][..., 4].unsqueeze(-2)
    assert torch.allclose(prior_logits - base_logits, expected, atol=1e-5, rtol=1e-5)


def test_manager_vol_adjusted_78bar_prior_matches_hourly_factor():
    torch.manual_seed(207)
    B, L, N, D = 1, 2, 8, 16
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    common = dict(
        state_dim=D, action_dim=N, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, cardinality_calibration=False, use_trade_gate=False,
    )
    baseline = EquivariantManagerActor(**common, vol_adjusted_78bar_prior_scale=0.0).eval()
    with_prior = EquivariantManagerActor(**common, vol_adjusted_78bar_prior_scale=0.25).eval()
    with_prior.load_state_dict(baseline.state_dict())
    base_logits = baseline(state, straight_from_obs=obs).logits
    prior_logits = with_prior(state, straight_from_obs=obs).logits
    features = obs["stock_features"]
    expected = 0.25 * (features[..., 3] - 0.5 * features[..., 5]).unsqueeze(-2)
    assert torch.allclose(prior_logits - base_logits, expected, atol=1e-5, rtol=1e-5)


def test_manager_return_reversal_prior_adds_negative_one_session_return():
    torch.manual_seed(203)
    B, L, N, D = 1, 2, 8, 16
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    common = dict(
        state_dim=D, action_dim=N, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, cardinality_calibration=False, use_trade_gate=False,
    )
    baseline = EquivariantManagerActor(**common, return_reversal_prior_scale=0.0).eval()
    with_prior = EquivariantManagerActor(**common, return_reversal_prior_scale=0.5).eval()
    with_prior.load_state_dict(baseline.state_dict())
    base_logits = baseline(state, straight_from_obs=obs).logits
    prior_logits = with_prior(state, straight_from_obs=obs).logits
    expected = -0.5 * obs["stock_features"][..., 0].clamp(-6.0, 6.0).unsqueeze(-2)
    assert torch.allclose(prior_logits - base_logits, expected, atol=1e-5, rtol=1e-5)


def test_manager_intraday_momentum_prior_adds_prior_open_to_close_feature():
    torch.manual_seed(204)
    B, L, N, D = 1, 2, 8, 16
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    common = dict(
        state_dim=D, action_dim=N, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, cardinality_calibration=False, use_trade_gate=False,
    )
    baseline = EquivariantManagerActor(**common, intraday_momentum_prior_scale=0.0).eval()
    with_prior = EquivariantManagerActor(**common, intraday_momentum_prior_scale=0.25).eval()
    with_prior.load_state_dict(baseline.state_dict())
    base_logits = baseline(state, straight_from_obs=obs).logits
    prior_logits = with_prior(state, straight_from_obs=obs).logits
    expected = 0.25 * obs["stock_features"][..., 8].clamp(-6.0, 6.0).unsqueeze(-2)
    assert torch.allclose(prior_logits - base_logits, expected, atol=1e-5, rtol=1e-5)


def test_manager_range_reversal_prior_adds_normalized_trailing_range_feature():
    torch.manual_seed(206)
    B, L, N, D = 1, 2, 8, 16
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    common = dict(
        state_dim=D, action_dim=N, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, cardinality_calibration=False, use_trade_gate=False,
    )
    baseline = EquivariantManagerActor(**common, range_reversal_prior_scale=0.0).eval()
    with_prior = EquivariantManagerActor(**common, range_reversal_prior_scale=0.75).eval()
    with_prior.load_state_dict(baseline.state_dict())
    base_logits = baseline(state, straight_from_obs=obs).logits
    prior_logits = with_prior(state, straight_from_obs=obs).logits
    expected = 0.75 * obs["stock_features"][..., 10].clamp(-6.0, 6.0).unsqueeze(-2)
    assert torch.allclose(prior_logits - base_logits, expected, atol=1e-5, rtol=1e-5)


def test_manager_trade_gate_scales_expected_action_count():
    torch.manual_seed(205)
    B, L, N, D = 1, 2, 8, 16
    obs = {
        "stock_features": torch.randn(B, L, N, 12),
        "security_ids": torch.randint(1, 10, (B, L, N)),
        "active_mask": torch.ones(B, L, N, dtype=torch.int8),
        "price_valid_mask": torch.ones(B, L, N, dtype=torch.int8),
        "trade_eligible_mask": torch.ones(B, L, N, dtype=torch.int8),
        "global_features": torch.randn(B, L, 10),
    }
    state = torch.randn(B, L, D)
    actor = EquivariantManagerActor(
        state_dim=D, action_dim=N, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, target_cardinality=2.0,
        cardinality_calibration=True, use_trade_gate=True,
    ).eval()
    dist = actor(state, straight_from_obs=obs)
    expected_count = 2.0 * actor.last_trade_gate_probability
    actual_count = dist.probs[..., 0, :].sum(-1)
    assert torch.allclose(actual_count, expected_count, atol=2e-3, rtol=2e-3)
    assert torch.all((actor.last_trade_gate_probability > 0) & (actor.last_trade_gate_probability < 1))


def test_manager_trade_gate_accepts_a_lower_initial_exposure_logit():
    actor = EquivariantManagerActor(
        state_dim=16, action_dim=8, discrete=False, gammas=torch.tensor([0.95]),
        n_security_ids=10, n_numeric=12, n_global=10, d_model=16,
        n_heads=4, n_layers=1, target_cardinality=2.0,
        cardinality_calibration=True, use_trade_gate=True,
        trade_gate_initial_logit=0.0,
    )

    assert torch.equal(actor.trade_gate_head.bias, torch.zeros_like(actor.trade_gate_head.bias))

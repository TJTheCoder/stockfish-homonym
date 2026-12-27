import numpy as np
import pytest
import torch

from stockfish_homonym.rl.nets.actor_critic import NCritics
from stockfish_homonym.env.entity_critic import (
    EntityAwareCritic,
    decode_hierarchical_actions_torch,
)
from stockfish_homonym.env.entity_encoder import (
    EntitySetEncoder, EquivariantSecurityActor, hierarchical_cash_equity_weights,
)


def make_obs(batch=2, length=3, capacity=128, active_n=8, n_ids=40):
    torch.manual_seed(2)
    active = torch.zeros(batch, length, capacity, dtype=torch.int8)
    active[..., :active_n] = 1
    eligible = active.clone()
    ids = torch.zeros(batch, length, capacity, dtype=torch.int64)
    ids[..., :active_n] = torch.randint(2, n_ids + 2, (batch, length, active_n))
    features = torch.randn(batch, length, capacity, 11) * 0.1
    features[..., 10] = 0
    global_features = torch.randn(batch, length, 9) * 0.1
    global_features[..., 5] = 0.5
    global_features[..., 6] = 0.5
    return {
        "stock_features": features,
        "security_ids": ids,
        "active_mask": active,
        "price_valid_mask": active.clone(),
        "trade_eligible_mask": eligible,
        "global_features": global_features,
    }


def make_critic(n_ids=40, state_dim=16, critics=3, gammas=(0.9, 0.99), cross_attention=False):
    return EntityAwareCritic(
        state_dim=state_dim, action_dim=129, discrete=False,
        gammas=torch.tensor(gammas), num_critics=critics,
        n_security_ids=n_ids, d_model=16, d_hidden=24,
        n_heads=4, n_layers=2, d_ff=32, cross_attention=cross_attention,
    )


def test_differentiable_decoder_matches_numpy_environment_for_variable_rosters():
    rng = np.random.default_rng(8)
    for n_active in (0, 1, 4, 100, 101, 102, 128):
        raw = rng.uniform(-1.0, 1.0, 129).astype(np.float32)
        raw_box = (raw + 1.0) / 2.0
        ids = [f"S{i}" for i in range(n_active)] + [""] * (128 - n_active)
        mask = np.array([True] * n_active + [False] * (128 - n_active))
        cash_np, weights_np = hierarchical_cash_equity_weights(raw_box, ids, mask)
        cash_t, weights_t = decode_hierarchical_actions_torch(
            torch.from_numpy(raw).view(1, 1, 1, 1, 129),
            torch.from_numpy(mask).view(1, 1, 128),
        )
        dense_np = np.zeros(128, dtype=np.float64)
        for slot, sid in enumerate(ids):
            dense_np[slot] = weights_np.get(sid, 0.0) if sid else 0.0
        assert cash_t.item() == pytest.approx(cash_np, abs=2e-7)
        assert weights_t.reshape(128).detach().numpy() == pytest.approx(dense_np, abs=2e-7)
        assert cash_t.item() + weights_t.sum().item() == pytest.approx(1.0, abs=2e-7)


def test_critic_is_permutation_invariant_over_entities_and_action_coordinates():
    torch.manual_seed(11)
    critic = make_critic().eval()
    obs = make_obs(batch=2, length=3, active_n=13)
    state = torch.randn(2, 3, 16)
    action = torch.rand(2, 2, 3, 2, 129) * 2 - 1
    permutation = torch.randperm(128)
    perm_obs = {key: value.clone() for key, value in obs.items()}
    for key in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        perm_obs[key] = perm_obs[key][..., permutation, :] if key == "stock_features" else perm_obs[key][..., permutation]
    perm_action = action.clone()
    perm_action[..., 1:] = action[..., 1:][..., permutation]
    q = critic(state, action, obs)
    q_perm = critic(state, perm_action, perm_obs)
    assert q.shape == (2, 2, 3, 3, 2, 1)
    assert torch.allclose(q, q_perm, atol=2e-5, rtol=2e-5)


def test_padding_preferences_do_not_change_q_and_zero_eligible_is_finite():
    torch.manual_seed(12)
    critic = make_critic().eval()
    obs = make_obs(batch=1, length=2, active_n=5)
    state = torch.randn(1, 2, 16)
    action = torch.rand(1, 1, 2, 2, 129) * 2 - 1
    q1 = critic(state, action, obs)
    altered = {key: value.clone() for key, value in obs.items()}
    altered["stock_features"][..., 5:, :] = 1000.0
    altered["security_ids"][..., 5:] = 20
    changed = action.clone()
    changed[..., 6:] = torch.rand_like(changed[..., 6:]) * 2 - 1
    q2 = critic(state, changed, altered)
    assert torch.allclose(q1, q2, atol=1e-6)
    empty = {key: value.clone() for key, value in obs.items()}
    empty["trade_eligible_mask"].zero_()
    q_empty = critic(state, action, empty)
    assert torch.isfinite(q_empty).all()
    cash, weights = decode_hierarchical_actions_torch(action, empty["trade_eligible_mask"])
    assert torch.equal(weights, torch.zeros_like(weights))
    assert torch.equal(cash, torch.ones_like(cash))


def test_economically_equivalent_raw_actions_have_equal_q_and_different_portfolios_do_not():
    torch.manual_seed(17)
    critic = make_critic().eval()
    obs = make_obs(batch=1, length=1, active_n=4)
    state = torch.randn(1, 1, 16)
    # Box preferences (cash=.5, stocks=.5) and (.25,.25) both mean 50% cash,
    # split equally across the same four eligible names.
    box_a = torch.zeros(129); box_a[0] = 0.5; box_a[1:5] = 0.5
    box_b = torch.zeros(129); box_b[0] = 0.25; box_b[1:5] = 0.25
    raw = torch.stack((2 * box_a - 1, 2 * box_b - 1)).view(2, 1, 1, 1, 129).expand(2, 1, 1, 2, 129)
    q = critic(state, raw, obs).mean(dim=3)
    assert torch.allclose(q[0], q[1], atol=2e-5, rtol=2e-5)
    different = raw.clone(); different[1, ..., 0] = 1.0
    different[1, ..., 1:] = -1.0
    q_different = critic(state, different, obs).mean(dim=3)
    assert not torch.allclose(q[0], q_different[1], atol=1e-7, rtol=1e-7)


def test_q_is_action_sensitive_and_action_gradients_are_finite_and_nonzero():
    torch.manual_seed(22)
    critic = make_critic().eval()
    obs = make_obs(batch=1, length=2, active_n=8)
    state = torch.randn(1, 2, 16)
    action = (torch.rand(1, 1, 2, 2, 129) * 1.6 - 0.8).requires_grad_()
    q = critic(state, action, obs)
    q.sum().backward()
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert action.grad.abs().sum() > 0
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters())


def test_original_rl_critic_does_not_guarantee_permutation_invariance():
    torch.manual_seed(5)
    critic = NCritics(state_dim=16, action_dim=129, discrete=False,
                      gammas=torch.tensor([0.9]), num_critics=3)
    state = torch.randn(1, 2, 16)
    action = torch.rand(1, 1, 2, 1, 129) * 2 - 1
    perm = torch.randperm(128)
    changed = action.clone()
    changed[..., 1:] = action[..., 1:][..., perm]
    q0 = critic(state, action).detach()
    q1 = critic(state, changed).detach()
    assert not torch.allclose(q0, q1)


def make_entity_encoder(n_ids=40, cross_attention=True):
    return EntitySetEncoder(n_numeric=11, n_security_ids=n_ids, n_global=9,
                            d_model=16, n_heads=4, n_layers=2, d_ff=32,
                            dropout=0.0, cross_attention=cross_attention)


def test_cross_attention_handles_empty_single_and_variable_sets_without_nans():
    encoder = make_entity_encoder().eval()
    obs = make_obs(batch=3, length=2, active_n=4)
    obs["active_mask"][0].zero_(); obs["price_valid_mask"][0].zero_(); obs["trade_eligible_mask"][0].zero_()
    obs["active_mask"][1, :, 1:] = 0; obs["price_valid_mask"][1, :, 1:] = 0; obs["trade_eligible_mask"][1, :, 1:] = 0
    market, stock, maps = encoder(
        obs["stock_features"], obs["security_ids"], obs["active_mask"],
        obs["price_valid_mask"], obs["trade_eligible_mask"], obs["global_features"],
        return_attention=True,
    )
    assert torch.isfinite(market).all() and torch.isfinite(stock).all()
    assert torch.equal(stock[0], torch.zeros_like(stock[0]))
    assert len(maps) == 2 and maps[0].shape == (3, 2, 4, 128, 128)
    # Active queries cannot attend to padded keys. An active but untradeable
    # name remains available as context because attention eligibility is active_mask.
    valid_queries = obs["active_mask"].bool().unsqueeze(2).unsqueeze(-1)
    padded_keys = ~obs["active_mask"].bool().unsqueeze(2).unsqueeze(-2)
    assert torch.all(maps[0].masked_select(valid_queries & padded_keys.expand_as(maps[0])) == 0)
    obs["trade_eligible_mask"][2, :, 0] = 0
    _, _, active_untradeable_maps = encoder(
        obs["stock_features"], obs["security_ids"], obs["active_mask"],
        obs["price_valid_mask"], obs["trade_eligible_mask"], obs["global_features"],
        return_attention=True,
    )
    assert active_untradeable_maps[0][2, :, :, :, 0].sum() > 0


def test_cross_attention_is_permutation_equivariant_and_padding_invariant():
    torch.manual_seed(71)
    encoder = make_entity_encoder().eval()
    obs = make_obs(batch=1, length=2, active_n=12)
    output = encoder(*[obs[k] for k in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask", "global_features")], return_attention=True)
    market, stocks, _ = output
    altered = {k: v.clone() for k, v in obs.items()}
    altered["stock_features"][..., 12:, :] = 1000.0
    altered["security_ids"][..., 12:] = 30
    market_pad, stocks_pad, _ = encoder(*[altered[k] for k in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask", "global_features")], return_attention=True)
    assert torch.allclose(market, market_pad, atol=1e-6)
    assert torch.allclose(stocks[..., :12, :], stocks_pad[..., :12, :], atol=1e-6)
    perm = torch.randperm(128)
    perm_obs = {k: v.clone() for k, v in obs.items()}
    for key in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        perm_obs[key] = perm_obs[key][..., perm, :] if key == "stock_features" else perm_obs[key][..., perm]
    market_perm, stock_perm, _ = encoder(*[perm_obs[k] for k in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask", "global_features")], return_attention=True)
    assert torch.allclose(market, market_perm, atol=2e-5, rtol=2e-5)
    assert torch.allclose(stock_perm, stocks[..., perm, :], atol=2e-5, rtol=2e-5)
    # Cross-sectional attention is applied independently within each timestep.
    future = {k: v.clone() for k, v in obs.items()}
    future["stock_features"][:, 1, 0, 0] += 5.0
    earlier_market, earlier_stocks, _ = encoder(*[future[k] for k in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask", "global_features")], return_attention=True)
    assert torch.allclose(market[:, 0], earlier_market[:, 0], atol=1e-7, rtol=1e-7)
    assert torch.allclose(stocks[:, 0], earlier_stocks[:, 0], atol=1e-7, rtol=1e-7)


def test_entity_encoder_can_suppress_security_identity_effects():
    torch.manual_seed(101)
    encoder = EntitySetEncoder(
        n_numeric=11, n_security_ids=40, n_global=9,
        d_model=16, n_heads=4, n_layers=1, d_ff=32,
        dropout=0.0, cross_attention=False, use_identity=False,
    ).eval()
    obs = make_obs(batch=1, length=2, active_n=8)
    changed_ids = {key: value.clone() for key, value in obs.items()}
    changed_ids["security_ids"][..., :8] = torch.randint(2, 42, (1, 2, 8))
    first = encoder(*[obs[key] for key in (
        "stock_features", "security_ids", "active_mask", "price_valid_mask",
        "trade_eligible_mask", "global_features",
    )])
    second = encoder(*[changed_ids[key] for key in (
        "stock_features", "security_ids", "active_mask", "price_valid_mask",
        "trade_eligible_mask", "global_features",
    )])
    assert torch.allclose(first[0], second[0], atol=0.0, rtol=0.0)
    assert torch.allclose(first[1], second[1], atol=0.0, rtol=0.0)


def test_cross_attention_has_cross_security_interactions_and_receives_gradients():
    torch.manual_seed(81)
    encoder = make_entity_encoder().eval()
    tokens = torch.randn(1, 1, 4, 16, requires_grad=True)
    mask = torch.tensor([[[1, 1, 1, 0]]], dtype=torch.bool)
    contextual, maps = encoder.contextualize_tokens(tokens, mask, return_attention=True)
    changed = tokens.detach().clone(); changed[..., 0, 0] += 2.0
    contextual_changed, _ = encoder.contextualize_tokens(changed, mask, return_attention=True)
    assert (contextual[..., 1, :] - contextual_changed[..., 1, :]).abs().max() > 1e-5
    assert torch.equal(contextual[..., 3, :], torch.zeros_like(contextual[..., 3, :]))
    contextual.square().sum().backward()
    assert encoder.cross_layers[0].attn.in_proj_weight.grad is not None
    assert encoder.cross_layers[0].attn.in_proj_weight.grad.abs().sum() > 0
    assert len(maps) == 2 and torch.isfinite(maps[0]).all()


def test_attention_actor_is_permutation_equivariant_and_critic_invariant():
    torch.manual_seed(92)
    obs = make_obs(batch=1, length=2, active_n=10)
    state = torch.randn(1, 2, 16)
    actor = EquivariantSecurityActor(
        state_dim=16, action_dim=129, discrete=False, gammas=torch.tensor([0.9, 0.99]),
        n_security_ids=40, n_numeric=11, n_global=9, d_model=16,
        n_heads=4, n_layers=2, d_ff=32, cross_attention=True, d_hidden=24,
    ).eval()
    params = actor.actor_network_forward(state, straight_from_obs=obs)
    perm = torch.randperm(128)
    perm_obs = {k: v.clone() for k, v in obs.items()}
    for key in ("stock_features", "security_ids", "active_mask", "price_valid_mask", "trade_eligible_mask"):
        perm_obs[key] = perm_obs[key][..., perm, :] if key == "stock_features" else perm_obs[key][..., perm]
    params_perm = actor.actor_network_forward(state, straight_from_obs=perm_obs)
    # Distribution coordinates are [all means, all log-stds], including cash at 0.
    dim = 129
    expected = params.clone()
    expected[..., 1:dim] = params[..., 1:dim][..., perm]
    expected[..., dim+1:2*dim] = params[..., dim+1:2*dim][..., perm]
    assert torch.allclose(params_perm, expected, atol=3e-5, rtol=3e-5)

    critic = make_critic(cross_attention=True).eval()
    action = torch.rand(2, 1, 2, 2, 129) * 2 - 1
    action_perm = action.clone(); action_perm[..., 1:] = action[..., 1:][..., perm]
    q = critic(state, action, obs)
    q_perm = critic(state, action_perm, perm_obs)
    assert torch.allclose(q, q_perm, atol=3e-5, rtol=3e-5)

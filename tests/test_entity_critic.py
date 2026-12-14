import numpy as np
import pytest
import torch

from amago.nets.actor_critic import NCritics
from stockfish_homonym.env.entity_critic import (
    EntityAwareCritic,
    decode_hierarchical_actions_torch,
)
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights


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


def make_critic(n_ids=40, state_dim=16, critics=3, gammas=(0.9, 0.99)):
    return EntityAwareCritic(
        state_dim=state_dim, action_dim=129, discrete=False,
        gammas=torch.tensor(gammas), num_critics=critics,
        n_security_ids=n_ids, d_model=16, d_hidden=24,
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


def test_original_amago_critic_does_not_guarantee_permutation_invariance():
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

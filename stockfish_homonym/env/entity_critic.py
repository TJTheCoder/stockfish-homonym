"""Entity-aware Stockfish RL critic and a thin Stockfish RL Agent extension.

The custom Agent forward follows Stockfish RL 3.4.0's Agent.forward update, adding the
matching structured observation to each Q call. Ensembles, PopArt, REDQ target
reduction, replay actions, multi-gamma returns, actor losses, and target updates
remain owned by Stockfish RL.
"""
from __future__ import annotations

from typing import Optional

import gin
import torch
from torch import nn
from torch.nn import functional as F
from einops import repeat

from stockfish_homonym.rl import agent as rl_agent
from stockfish_homonym.rl.loading import Batch
from stockfish_homonym.rl.nets import actor_critic

from stockfish_homonym.env.entity_encoder import EntitySetEncoder


def decode_hierarchical_actions_torch(
    raw_actions: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    capacity: int = 128,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map Stockfish RL [-1,1] outputs to env Box [0,1] and decode economic weights.

    `raw_actions` supports any leading axes, ending in cash + stock preferences;
    `eligible_mask` has matching observation axes and a final stock axis. For
    Agent updates these are (K,B,L,G,129) and (B,L,128), respectively.
    Returns (cash, stock_weights), with shapes (...,) and (...,128).
    """
    if raw_actions.shape[-1] != capacity + 1:
        raise ValueError(f"Expected {capacity + 1} actions, received {raw_actions.shape[-1]}")
    if eligible_mask.shape[-1] != capacity:
        raise ValueError(f"Expected an eligibility mask of length {capacity}")
    # MarketRLWrapper's ContinuousActionWrapper maps tanh actions [-1,1] to env [0,1].
    box = (raw_actions.clamp(-1.0, 1.0) + 1.0) * 0.5
    prefs = box[..., 1:]
    mask = eligible_mask.bool()
    extra_axes = prefs.ndim - mask.ndim
    if extra_axes == 1:
        mask = mask.unsqueeze(-2)
    elif extra_axes == 2:
        mask = mask.unsqueeze(0).unsqueeze(-2)
    elif extra_axes != 0:
        raise ValueError("Expected environment mask axes plus optional K and gamma axes")
    mask = mask.expand_as(prefs)
    prefs = prefs * mask.to(prefs.dtype)
    cash_pref = box[..., 0]
    stock_sum = prefs.sum(dim=-1)
    n_eligible = mask.sum(dim=-1).to(prefs.dtype)
    mean_pref = stock_sum / n_eligible.clamp_min(1.0)
    denom = cash_pref + mean_pref
    exposure = torch.where(
        (n_eligible > 0) & (denom > eps),
        mean_pref / denom.clamp_min(eps),
        torch.zeros_like(denom),
    )
    stock_weights = exposure.unsqueeze(-1) * prefs / stock_sum.clamp_min(eps).unsqueeze(-1)
    stock_weights = torch.where(
        (n_eligible > 0).unsqueeze(-1), stock_weights, torch.zeros_like(stock_weights)
    )
    # Recompute cash from the exact stock sum to keep total portfolio weight 1.
    cash = (1.0 - stock_weights.sum(dim=-1)).clamp(0.0, 1.0)
    return cash, stock_weights


@gin.configurable
class EntityAwareCritic(actor_critic.BaseCriticHead):
    """Portfolio Q ensemble with shared security-action processing and symmetric pooling."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        discrete: bool,
        gammas: torch.Tensor,
        num_critics: int,
        n_security_ids: int,
        n_numeric: int = 11,
        n_global: int = 9,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        cross_attention: bool = False,
        d_hidden: int = 128,
        dropout_p: float = 0.0,
    ):
        if discrete or action_dim != 129:
            raise ValueError("EntityAwareCritic requires a continuous 129D cash+security action")
        super().__init__(state_dim, action_dim, discrete, gammas, num_critics)
        self.capacity = action_dim - 1
        self.n_global = int(n_global)
        self.d_model = int(d_model)
        self.entity_encoder = EntitySetEncoder(
            n_numeric=n_numeric, n_security_ids=n_security_ids, n_global=n_global,
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout_p,
            d_ff=d_ff, cross_attention=cross_attention,
        )
        # Each entity is represented jointly with its decoded action and the
        # current temporal/market context before symmetric whole-portfolio pooling.
        pair_in = d_model + 2 + d_model + state_dim + n_global
        self.pair_encoder = nn.Sequential(
            nn.Linear(pair_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
        )
        # Pooled mean and max preserve both average response and portfolio tails.
        head_in = 2 * d_hidden + d_model + state_dim + n_global + 7 + 1
        self.critics = nn.ModuleList([
            nn.Sequential(
                nn.Linear(head_in, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(),
                nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Dropout(dropout_p),
                nn.Linear(d_hidden, 1),
            ) for _ in range(self.num_critics)
        ])

    def __len__(self):
        return self.num_critics

    @staticmethod
    def _expand_k_g(x: torch.Tensor, k: int, g: int) -> torch.Tensor:
        """Expand observation tensor (B,L,...) to (K,B,L,G,...)."""
        return x.unsqueeze(0).unsqueeze(3).expand(k, *x.shape[:2], g, *x.shape[2:])

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        obs: dict[str, torch.Tensor],
        log_dict: Optional[dict] = None,
    ) -> torch.Tensor:
        assert state.ndim == 3 and action.ndim == 5
        K, B, L, G, D = action.shape
        assert D == self.action_dim
        assert state.shape[:2] == (B, L)
        market, stock_repr = self.entity_encoder(
            obs["stock_features"], obs["security_ids"], obs["active_mask"],
            obs["price_valid_mask"], obs["trade_eligible_mask"], obs["global_features"],
        )
        effective_eligibility = obs["trade_eligible_mask"].bool()
        # Hierarchical allocator observations append the manager's stable-ID
        # approval mask as numeric feature 11. Decode exactly the portfolio
        # that the environment executes, while preserving legacy 11-feature
        # behavior when no manager mask is present.
        if obs["stock_features"].shape[-1] > 11:
            effective_eligibility = effective_eligibility & (obs["stock_features"][..., 11] > 0.5)
        cash, target = decode_hierarchical_actions_torch(
            action, effective_eligibility, capacity=self.capacity,
        )
        current = obs["stock_features"][..., 10]
        active = obs["active_mask"].bool()
        current_cash = obs["global_features"][..., 5].clamp(0.0, 1.0)
        current_exposure = obs["global_features"][..., 6].clamp(0.0, 1.0)
        target_exposure = target.sum(dim=-1)
        turnover = ((target - current.unsqueeze(0).unsqueeze(3)) * active.unsqueeze(0).unsqueeze(3)).abs().sum(-1)
        target_hhi = target.square().sum(-1)
        current_hhi = (current.square() * active).sum(-1)
        active_n = active.sum(-1).to(state.dtype).clamp_min(1.0)

        market_k = self._expand_k_g(market, K, G)
        stock_k = self._expand_k_g(stock_repr, K, G)
        state_k = self._expand_k_g(state, K, G)
        global_k = self._expand_k_g(obs["global_features"], K, G)
        active_k = self._expand_k_g(active, K, G)
        current_k = self._expand_k_g(current, K, G)
        target_pair = target.unsqueeze(-1)
        delta_pair = target_pair - current_k.unsqueeze(-1)
        entity_context = torch.cat(
            (stock_k, target_pair, delta_pair,
             market_k.unsqueeze(-2).expand(K, B, L, G, self.capacity, self.d_model),
             state_k.unsqueeze(-2).expand(K, B, L, G, self.capacity, state.shape[-1]),
             global_k.unsqueeze(-2).expand(K, B, L, G, self.capacity, self.n_global)),
            dim=-1,
        )
        token_values = self.pair_encoder(entity_context)
        mask = active_k.to(token_values.dtype).unsqueeze(-1)
        count = mask.sum(dim=-2).clamp_min(1.0)
        pooled_mean = (token_values * mask).sum(dim=-2) / count
        pooled_max = token_values.masked_fill(mask == 0, -1e4).max(dim=-2).values
        has_active = active_k.any(dim=-1, keepdim=True)
        pooled_max = torch.where(has_active, pooled_max, torch.zeros_like(pooled_max))

        scalars = torch.stack((
            cash,
            self._expand_k_g(current_cash, K, G),
            target_exposure,
            turnover,
            target_hhi,
            self._expand_k_g(current_exposure, K, G),
            self._expand_k_g(active_n / self.capacity, K, G),
        ), dim=-1)
        # Include effective gamma just as Stockfish RL's NCritics does.
        gammas = self.gammas.to(state.device).clamp(max=1.0 - 1e-6)
        gamma_feature = torch.log1p(1.0 / (1.0 - gammas)).view(1, 1, 1, G, 1)
        gamma_feature = gamma_feature.expand(K, B, L, G, 1)
        portfolio = torch.cat((
            pooled_mean, pooled_max, market_k, state_k, global_k, scalars, gamma_feature,
        ), dim=-1)
        q_heads = []
        for head in self.critics:
            q_heads.append(head(portfolio))  # K,B,L,G,1
        q = torch.stack(q_heads, dim=3)  # K,B,L,C,G,1
        if log_dict is not None:
            detached = q.detach()
            log_dict["Entity Q Mean"] = detached.mean()
            log_dict["Entity Q Std"] = detached.std()
            log_dict["Entity Q Ensemble Disagreement"] = detached.std(3).mean()
            log_dict["Entity Action Exposure Mean"] = target_exposure.detach().mean()
        return q

    def critic_network_forward(self, state, action, log_dict=None):
        raise RuntimeError("EntityAwareCritic requires matching structured observations")


@gin.configurable
@rl_agent.register_agent("entity_critic")
class EntityAwareCriticAgent(rl_agent.Agent):
    """Stockfish RL agent update with observation-aware critic calls."""

    def init_actor_critic(self) -> None:
        super().init_actor_critic()
        # The actor objective differentiates through the frozen maximized critic
        # to sampled actions. Target nets are evaluated under no_grad in Stockfish RL.
        self.maximized_critics.requires_grad_(False)
        self.target_critics.requires_grad_(False)
        self.target_actor.requires_grad_(False)

    def forward(self, batch: Batch, log_step: bool) -> torch.Tensor:
        # This is Stockfish RL 3.4.0 Agent.forward with three obs-aware critic calls:
        # current replay actions, online actor samples, and next-state target actions.
        self.update_info = {}
        active_log_dict = self.update_info if log_step else None
        obs = batch.obs
        o = self.tstep_encoder(obs=obs, rl2s=batch.rl2s, log_dict=active_log_dict)
        straight_from_obs = {k: obs[k] for k in self.pass_obs_keys_to_actor}
        B, L, _ = o.shape
        a = batch.actions.clamp(0.0, 1.0) if self.discrete else batch.actions.clamp(-1.0, 1.0)
        assert a.shape[1] == L - 1
        G = len(self.gammas)
        K_c = self.num_actions_for_value_in_critic_loss if not self.discrete else 1
        K_a = self.num_actions_for_value_in_actor_loss if not self.discrete else 1
        a_buffer = F.pad(a, (0, 0, 0, 1), "replicate")
        a_buffer = repeat(a_buffer, "b l a -> b l g a", g=G)
        a_buffer_critic = self.actor.policy_dist.action_from_buffer(a_buffer)
        C = len(self.critics)
        assert batch.rews.shape == (B, L - 1, 1)
        assert batch.dones.shape == (B, L - 1, 1)
        r = repeat((self.reward_multiplier * batch.rews).float(), "b l r -> b l 1 g r", g=G)
        gamma = self.gammas.to(r.device).unsqueeze(-1)
        d = repeat(batch.dones.float(), "b l d -> b l 1 g d", g=G)
        state_mask = (~((batch.rl2s == self.pad_val).all(-1, keepdim=True))).bool()[:, 1:, ...]
        actor_mask = repeat(F.pad(state_mask.float(), (0, 0, 0, 1), "constant", 0.0), "b l 1 -> b l g 1", g=G)
        critic_mask = repeat(state_mask.float(), f"b l 1 -> b l {C} {G} 1")
        s_rep, _ = self.traj_encoder(seq=o, time_idxs=batch.time_idxs, hidden_state=None, log_dict=active_log_dict)
        a_dist = self.actor(s_rep, log_dict=active_log_dict, straight_from_obs=straight_from_obs)
        a_agent = self._sample_k_actions(a_dist, k=K_a)
        assert a_agent.shape == (K_a, B, L, G, self.action_dim)
        if log_step:
            self.update_info.update(self._policy_stats(actor_mask, a_dist))

        critic_loss = None
        q_s_a_agent_g = None
        if not self.fake_filter or self.online_coeff > 0:
            q_s_a_agent_g = self.maximized_critics(
                s_rep.detach(), a_agent, obs=obs,
            ).mean(0)
            if log_step:
                self.update_info["Actor Sampled Q Mean"] = q_s_a_agent_g.detach().mean()
                self.update_info["Actor Sampled Q Std"] = q_s_a_agent_g.detach().std()
            q_s_a_g = self.critics(
                s_rep[:, :-1], a_buffer_critic[:, :-1].unsqueeze(0),
                obs={k: v[:, :-1] for k, v in obs.items()}, log_dict=active_log_dict,
            ).mean(0)
            assert q_s_a_agent_g.shape == (B, L, C, G, 1)
            assert q_s_a_g.shape == (B, L - 1, C, G, 1)
            with torch.no_grad():
                a_prime_dist = self.target_actor(s_rep, straight_from_obs=straight_from_obs) if self.use_target_actor else a_dist
                ap = self._sample_k_actions(a_prime_dist, k=K_c).detach()
                assert ap.shape == (K_c, B, L, G, self.action_dim)
                q_targ = self.popart(
                    self.target_critics(
                        s_rep[:, 1:], ap[:, :, 1:],
                        obs={k: v[:, 1:] for k, v in obs.items()},
                    ).mean(0), normalized=False,
                )
                assert q_targ.shape == (B, L - 1, C, G, 1)
                if log_step:
                    self.update_info["Target Q Mean"] = q_targ.detach().mean()
                    self.update_info["Target Q Std"] = q_targ.detach().std()
                    self.update_info["Target Q Ensemble Disagreement"] = q_targ.detach().std(2).mean()
                q_reduced = self._reduce_critic_ensemble(q_targ)
                td_target = self._nstep_fn(
                    r, d, q_reduced, gamma,
                    mask=state_mask.float().unsqueeze(-1).unsqueeze(-1),
                )
                assert td_target.shape == (B, L - 1, 1, G, 1)
                self.popart.update_stats(td_target, mask=critic_mask.all(2, keepdim=True))
                td_target_norm = self.popart.normalize_values(td_target)
            critic_loss = (self.popart(q_s_a_g) - td_target_norm.detach()).pow(2)
            if log_step:
                self.update_info.update(self._td_stats(
                    critic_mask, q_s_a_g, self.popart(q_s_a_g, normalized=False),
                    r=r / self.reward_multiplier, d=d, td_target=td_target,
                ) | self._popart_stats())
                with torch.no_grad():
                    self.update_info["TD Error Abs Mean"] = (q_s_a_g - td_target).abs().mean()
                    self.update_info["TD Error Std"] = (q_s_a_g - td_target).std()

        actor_loss = torch.zeros((B, L - 1, G, 1), device=a.device)
        if self.online_coeff > 0:
            assert self.actor.actions_differentiable
            actor_loss += self.online_coeff * -self.popart(q_s_a_agent_g[:, :-1].min(2).values)
        if self.offline_coeff > 0:
            if not self.fake_filter:
                with torch.no_grad():
                    val_s_g = q_s_a_agent_g[:, :-1].mean(2).detach()
                    advantage = q_s_a_g.mean(2) - val_s_g
                    filter_ = self.fbc_filter_func(advantage).float()
            else:
                filter_ = torch.ones((1, 1, 1, 1), device=a.device)
            if self.discrete:
                logp_a = a_dist.log_prob(a_buffer.argmax(-1)).unsqueeze(-1)
            elif self.multibinary:
                logp_a = a_dist.log_prob(a_buffer).mean(-1, keepdim=True)
            else:
                logp_a = a_dist.log_prob(a_buffer).sum(-1, keepdim=True)
            logp_a = logp_a[:, :-1]
            actor_loss += self.offline_coeff * -(filter_.detach() * logp_a)
            if log_step:
                self.update_info.update(self._filter_stats(actor_mask, logp_a, filter_))
        return self._compute_loss(batch=batch, actor_loss=actor_loss, critic_loss=critic_loss, state_mask=state_mask)

    @torch.no_grad()
    def get_values(self, batch: Batch) -> dict[str, torch.Tensor]:
        """Obs-aware Stockfish RL diagnostics for replay actions and current actor value."""
        obs = batch.obs
        o = self.tstep_encoder(obs=obs, rl2s=batch.rl2s)
        B, L, _ = o.shape
        a = batch.actions.clamp(-1.0, 1.0)
        G = len(self.gammas)
        a_buffer = F.pad(a, (0, 0, 0, 1), "replicate")
        a_buffer = repeat(a_buffer, "b l a -> b l g a", g=G)
        s_rep, _ = self.traj_encoder(seq=o, time_idxs=batch.time_idxs, hidden_state=None)
        actor_obs = {k: obs[k] for k in self.pass_obs_keys_to_actor}
        dist = self.actor(s_rep, straight_from_obs=actor_obs)
        a_replay = self.actor.policy_dist.action_from_buffer(a_buffer)
        q_replay = self.critics(
            s_rep[:, :-1], a_replay[:, :-1].unsqueeze(0),
            obs={k: v[:, :-1] for k, v in obs.items()},
        ).mean(0)
        q_actor = self.critics(s_rep.detach(), self._sample_k_actions(dist, 1), obs=obs).mean(0)
        replay_denorm = self.popart(q_replay, normalized=False)[:, :-1].mean(2)
        actor_denorm = self.popart(q_actor, normalized=False)[:, :-1].mean(2)
        return {"q_sa": replay_denorm, "v_s": actor_denorm, "advantage": replay_denorm - actor_denorm}

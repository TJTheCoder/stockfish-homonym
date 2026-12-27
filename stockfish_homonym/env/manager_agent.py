"""Stockfish RL MultiBinary manager agent using replay-filtered policy regression."""
from __future__ import annotations

import gin
import torch
from torch.nn import functional as F
from einops import rearrange, repeat

from stockfish_homonym.rl import agent as rl_agent
from stockfish_homonym.rl.agent import MultiTaskAgent
from stockfish_homonym.rl.loading import Batch


class DeterministicMultiBinaryActions:
    """Mixin correcting deterministic Bernoulli action selection in Stockfish RL 3.4.0."""

    def get_actions(self, obs, rl2s, time_idxs, hidden_state=None, sample=True):
        embedded, hidden_state = self.get_state_embedding(obs, rl2s, time_idxs, hidden_state)
        dist = self.actor(embedded, straight_from_obs={k: obs[k] for k in self.pass_obs_keys_to_actor})
        actions = dist.sample() if sample else (dist.probs >= 0.5).to(torch.int64)
        actions = actions[..., -1, :]
        if "trade_eligible_mask" in obs:
            eligible = obs["trade_eligible_mask"][:, -1, :].unsqueeze(-2)
            actions = actions * eligible.to(actions.dtype)
        return actions.to(torch.int64), hidden_state


@gin.configurable
@rl_agent.register_agent("entity_manager")
class EntityManagerAgent(DeterministicMultiBinaryActions, MultiTaskAgent):
    """MultiBinary Stockfish RL agent with entity-conditioned critic calls.

    ``offline_coeff`` is Stockfish RL's name for its advantage-filtered behavior
    regression term. Its samples still come from the online replay buffer, so
    setting ``online_coeff=0`` only disables the differentiable DPG objective;
    it does not stop learning from newly collected trajectories.
    """

    def get_actions(self, obs, rl2s, time_idxs, hidden_state=None, sample=True):
        """Use hard Bernoulli decisions during deterministic evaluation.

        Stockfish RL 3.4.0's generic ``get_actions(sample=False)`` uses distribution
        means and casts them to integers for MultiBinary spaces. For Bernoulli,
        that truncates probabilities to zero; this method thresholds at 0.5.
        """
        embedded, hidden_state = self.get_state_embedding(obs, rl2s, time_idxs, hidden_state)
        dist = self.actor(
            embedded,
            straight_from_obs={k: obs[k] for k in self.pass_obs_keys_to_actor},
        )
        if sample:
            actions = dist.sample()
        else:
            actions = (dist.probs >= 0.5).to(torch.int64)
        actions = actions[..., -1, :]
        eligible = obs["trade_eligible_mask"][:, -1, :].unsqueeze(-2)
        actions = actions * eligible.to(actions.dtype)
        return actions.to(torch.int64), hidden_state

    def forward(self, batch: Batch, log_step: bool) -> torch.Tensor:
        """Stockfish RL MultiTask update with action-conditioned set-critic inputs."""
        self.update_info = {}
        active_log_dict = self.update_info if log_step else None
        obs = batch.obs
        o = self.tstep_encoder(obs=obs, rl2s=batch.rl2s, log_dict=active_log_dict)
        straight_from_obs = {k: obs[k] for k in self.pass_obs_keys_to_actor}
        B, L, _ = o.shape
        a = batch.actions.clamp(0.0, 1.0)
        assert a.shape[1] == L - 1 and a.shape[-1] == self.action_dim
        G, C = len(self.gammas), len(self.critics)
        K_c = self.num_actions_for_value_in_critic_loss
        K_a = self.num_actions_for_value_in_actor_loss
        a_buffer = F.pad(a, (0, 0, 0, 1), "replicate")
        a_buffer = repeat(a_buffer, "b l d -> b l g d", g=G)
        r = repeat((self.reward_multiplier * batch.rews).float(), "b l r -> b l 1 g r", g=G)
        d = repeat(batch.dones.float(), "b l d -> b l 1 g d", g=G)
        gamma = self.gammas.to(r.device).unsqueeze(-1)
        state_mask = (~((batch.rl2s == self.pad_val).all(-1, keepdim=True))).bool()[:, 1:]
        actor_mask = F.pad(state_mask.float(), (0, 0, 0, 1), "constant", 0.0)
        actor_mask = repeat(actor_mask, "b l 1 -> b l g 1", g=G)
        critic_mask = repeat(state_mask.float(), "b l 1 -> b l c g 1", c=C, g=G)
        state, _ = self.traj_encoder(seq=o, time_idxs=batch.time_idxs, hidden_state=None, log_dict=active_log_dict)
        dist = self.actor(state, log_dict=active_log_dict, straight_from_obs=straight_from_obs)
        a_agent = dist.sample((K_a,))
        assert a_agent.shape == (K_a, B, L, G, self.action_dim)
        if log_step:
            self.update_info.update(self._policy_stats(actor_mask, dist))

        critic_loss = None
        if not self.fake_filter or self.online_coeff > 0:
            with torch.no_grad():
                actor_next = self.target_actor if self.use_target_actor else self.actor
                dist_next = actor_next(state, straight_from_obs=straight_from_obs)
                a_prime = dist_next.sample((K_c,)).detach()
                obs_next = {key: value[:, 1:] for key, value in obs.items()}
                q_next = self.target_critics(
                    state[:, 1:].detach(), a_prime[:, :, 1:], obs_next,
                )
                q_next = self.target_critics.bin_dist_to_raw_vals(q_next).mean(0)
                q_reduced = self._reduce_critic_ensemble(q_next)
                td_target = self._nstep_fn(
                    r, d, q_reduced, gamma,
                    mask=state_mask.float().unsqueeze(-1).unsqueeze(-1),
                )
                self.popart.update_stats(td_target, mask=critic_mask.all(2, keepdim=True))
                labels = self.target_critics.raw_vals_to_labels(td_target)
                labels = repeat(labels, "b l 1 g n -> b l c g n", c=C)

            q_obs = self.critics(state, a_buffer.unsqueeze(0), obs)
            critic_loss = F.cross_entropy(
                rearrange(q_obs.logits[0, :, :-1], "b l c g n -> (b l c g) n"),
                rearrange(labels, "b l c g n -> (b l c g) n"),
                reduction="none",
            )
            critic_loss = rearrange(critic_loss, "(b l c g) -> b l c g 1", b=B, l=L-1, c=C, g=G)
            q_data = self.critics.bin_dist_to_raw_vals(q_obs).squeeze(0)
            q_actor = self.critics.bin_dist_to_raw_vals(
                self.critics(state.detach(), a_agent, obs)
            )
            with torch.no_grad():
                v = q_actor.mean((0, 3))
                advantage = q_data.mean(2) - v
                filt = self.fbc_filter_func(advantage)[:, :-1].float()
        else:
            filt = torch.ones((B, L-1, G, 1), device=state.device)

        actor_loss = torch.zeros((B, L-1, G, 1), device=state.device)
        if self.offline_coeff > 0:
            logp = dist.log_prob(a_buffer)
            valid = obs["trade_eligible_mask"].bool().unsqueeze(2)
            valid = valid.expand(B, L, G, self.action_dim).to(logp.dtype)
            logp = (logp * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1.0)
            actor_loss += self.offline_coeff * -(filt.detach() * logp[:, :-1])
        if self.online_coeff > 0:
            raise RuntimeError("Bernoulli manager actions cannot use Stockfish RL's differentiable online loss")
        return self._compute_loss(batch, actor_loss, critic_loss, state_mask)


@gin.configurable
@rl_agent.register_agent("multibinary")
class DeterministicMultiBinaryAgent(DeterministicMultiBinaryActions, MultiTaskAgent):
    """Stockfish RL MultiTaskAgent with correct deterministic Bernoulli thresholding."""

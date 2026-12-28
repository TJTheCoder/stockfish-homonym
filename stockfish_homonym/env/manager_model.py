"""Permutation-aware Bernoulli manager networks built on Stockfish RL 3.4.0 heads."""
from __future__ import annotations

from typing import Optional, Type

import gin
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical

from stockfish_homonym.rl.nets import actor_critic
from stockfish_homonym.rl.nets.policy_dists import Multibinary, PolicyOutput

from stockfish_homonym.env.entity_encoder import EntitySetEncoder


@gin.configurable
class EquivariantManagerActor(actor_critic.BaseActorHead):
    """Shared per-security Bernoulli logits; no slot-position information."""

    def __init__(
        self, state_dim: int, action_dim: int, discrete: bool, gammas: torch.Tensor,
        n_security_ids: int, n_numeric: int = 12, n_global: int = 10,
        d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
        d_hidden: int = 128, d_ff: int = 128, dropout_p: float = 0.0,
        cross_attention: bool = False, target_cardinality: float = 8.0,
        momentum_prior_scale: float = 0.0,
        vol_adjusted_78bar_prior_scale: float = 0.0,
        return_reversal_prior_scale: float = 0.0,
        intraday_momentum_prior_scale: float = 0.0,
        range_reversal_prior_scale: float = 0.0,
        selection_persistence_prior: float = 0.0,
        cardinality_calibration: bool = True,
        use_trade_gate: bool = True,
        trade_gate_initial_logit: float = 2.0,
        use_identity: bool = True,
        continuous_dist_type: Type[PolicyOutput] = Multibinary,
    ):
        if discrete or action_dim < 1:
            raise ValueError("EquivariantManagerActor requires a MultiBinary action space")
        super().__init__(state_dim, action_dim, discrete, gammas,
                         continuous_dist_type=continuous_dist_type)
        self.capacity = int(action_dim)
        self.target_cardinality = float(target_cardinality)
        self.momentum_prior_scale = float(momentum_prior_scale)
        self.vol_adjusted_78bar_prior_scale = float(vol_adjusted_78bar_prior_scale)
        self.return_reversal_prior_scale = float(return_reversal_prior_scale)
        self.intraday_momentum_prior_scale = float(intraday_momentum_prior_scale)
        self.range_reversal_prior_scale = float(range_reversal_prior_scale)
        self.selection_persistence_prior = float(selection_persistence_prior)
        self.cardinality_calibration = bool(cardinality_calibration)
        self.use_trade_gate = bool(use_trade_gate)
        if not torch.isfinite(torch.tensor(float(trade_gate_initial_logit))):
            raise ValueError("trade_gate_initial_logit must be finite")
        self.trade_gate_initial_logit = float(trade_gate_initial_logit)
        self.entities = EntitySetEncoder(
            n_numeric=n_numeric, n_security_ids=n_security_ids, n_global=n_global,
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout_p,
            d_ff=d_ff, cross_attention=cross_attention, use_identity=use_identity,
        )
        self.temporal = nn.Linear(state_dim, d_model)
        self.trade_gate_head = nn.Linear(2 * d_model, 1) if self.use_trade_gate else None
        self.last_trade_gate_probability = None
        if self.trade_gate_head is not None:
            nn.init.normal_(self.trade_gate_head.weight, std=0.01)
            nn.init.constant_(self.trade_gate_head.bias, self.trade_gate_initial_logit)
        self.logit_head = nn.Sequential(
            nn.Linear(3 * d_model, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_hidden), nn.GELU(), nn.Linear(d_hidden, 1),
        )
        self.num_gammas = len(gammas)
        nn.init.zeros_(self.logit_head[-1].bias)
        nn.init.normal_(self.logit_head[-1].weight, std=0.01)

    def actor_network_forward(self, state, log_dict: Optional[dict] = None, straight_from_obs=None):
        if straight_from_obs is None:
            raise ValueError("manager actor requires security-set observations")
        market, stocks = self.entities(
            straight_from_obs["stock_features"], straight_from_obs["security_ids"],
            straight_from_obs["active_mask"], straight_from_obs["price_valid_mask"],
            straight_from_obs["trade_eligible_mask"], straight_from_obs["global_features"],
        )
        temporal = self.temporal(state).unsqueeze(-2).expand_as(stocks)
        market_ctx = market.unsqueeze(-2).expand_as(stocks)
        scores = self.logit_head(torch.cat((stocks, temporal, market_ctx), dim=-1)).squeeze(-1)
        eligible = straight_from_obs["trade_eligible_mask"].bool()
        if self.momentum_prior_scale:
            # DynamicSP100Env channel 4 is causal, training-normalized
            # 120-session momentum. This term is a policy prior; Stockfish RL still
            # learns the per-security residual through its normal actor loss.
            momentum_120 = straight_from_obs["stock_features"][..., 4].clamp(-6.0, 6.0)
            scores = scores + self.momentum_prior_scale * momentum_120
        if self.vol_adjusted_78bar_prior_scale:
            # IntradayPortfolioEnv channels 3 and 5 are training-normalized
            # 78-bar momentum and 78-bar volatility, matching the fixed
            # vol_adjusted_78bar comparator's causal feature construction.
            features = straight_from_obs["stock_features"]
            factor = features[..., 3] - 0.5 * features[..., 5]
            scores = scores + self.vol_adjusted_78bar_prior_scale * factor
        if self.return_reversal_prior_scale:
            # Feature 0 is the causal, training-normalized one-session close
            # return. Positive scale biases selection toward prior losers.
            return_1 = straight_from_obs["stock_features"][..., 0].clamp(-6.0, 6.0)
            scores = scores - self.return_reversal_prior_scale * return_1
        if self.intraday_momentum_prior_scale:
            # DayTradePortfolioEnv feature 8 is the training-normalized mean
            # open-to-close return over the prior 20 sessions.
            intraday_momentum = straight_from_obs["stock_features"][..., 8].clamp(-6.0, 6.0)
            scores = scores + self.intraday_momentum_prior_scale * intraday_momentum
        if self.range_reversal_prior_scale:
            # Daily OHLC channel 10 is the training-normalized trailing
            # 20-session mean (high-low)/close range; positive scale favors
            # higher-range names, matching the short-side reversal signal.
            range_mean_20 = straight_from_obs["stock_features"][..., 10].clamp(-6.0, 6.0)
            scores = scores + self.range_reversal_prior_scale * range_mean_20
        if self.selection_persistence_prior:
            previously_selected = straight_from_obs["stock_features"][..., 11].clamp(0.0, 1.0)
            scores = scores + self.selection_persistence_prior * previously_selected
        # Symmetric Newton calibration makes the independent Bernoulli policy's
        # expected subset size equal to K. The Newton iterations remain in the
        # autograd graph, so policy gradients include the normalization change.
        # Individual actions remain independent Bernoulli samples; this is an
        # expected-cardinality policy, not a hidden top-K projection.
        eligible_count = eligible.sum(-1, keepdim=True).to(scores.dtype)
        target = torch.minimum(eligible_count, torch.full_like(eligible_count, self.target_cardinality))
        if self.cardinality_calibration:
            frac = target / eligible_count.clamp_min(1.0)
            mean_score = (scores * eligible).sum(-1, keepdim=True) / eligible_count.clamp_min(1.0)
            bias = torch.logit(frac.clamp(1e-4, 1.0 - 1e-4)) - mean_score
            for _ in range(8):
                p_iter = torch.sigmoid((scores + bias).clamp(-20.0, 20.0)) * eligible
                error = p_iter.sum(-1, keepdim=True) - target
                derivative = (p_iter * (1.0 - p_iter)).sum(-1, keepdim=True).clamp_min(1e-6)
                bias = (bias - error / derivative).clamp(-20.0, 20.0)
            logits = scores + bias
        else:
            frac = (self.target_cardinality / eligible_count.clamp_min(1.0)).clamp(1e-4, 1.0-1e-4)
            logits = scores + torch.logit(frac)
        logits = logits.masked_fill(~eligible, -30.0)
        if self.trade_gate_head is None:
            self.last_trade_gate_probability = torch.ones_like(logits[..., 0]).detach()
        else:
            gate_features = torch.cat((market, temporal[..., 0, :]), dim=-1)
            gate_probability = torch.sigmoid(self.trade_gate_head(gate_features).squeeze(-1))
            self.last_trade_gate_probability = gate_probability.detach()
            probabilities = torch.sigmoid(logits.clamp(-20.0, 20.0))
            gated = (probabilities * gate_probability.unsqueeze(-1)).clamp(1e-8, 1.0 - 1e-8)
            logits = torch.logit(gated).masked_fill(~eligible, -30.0)
        if log_dict is not None:
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                log_dict["Manager Expected Selection Count"] = (probs * eligible).sum(-1).mean()
                log_dict["Manager Bernoulli Entropy"] = (-(probs * probs.clamp_min(1e-8).log() + (1-probs) * (1-probs).clamp_min(1e-8).log()) * eligible).sum(-1).mean()
        return logits.unsqueeze(-2).expand(*logits.shape[:-1], self.num_gammas, self.capacity)


@gin.configurable
class EntitySelectionCritic(actor_critic.NCriticsTwoHot):
    """Action-conditioned set critic with symmetric pooling over security-mask pairs."""

    def __init__(
        self, state_dim: int, action_dim: int, discrete: bool, gammas: torch.Tensor,
        num_critics: int, n_security_ids: int, n_numeric: int = 12,
        n_global: int = 10, d_model: int = 64, n_heads: int = 4,
        n_layers: int = 2, d_ff: int = 128, d_hidden: int = 128,
        cross_attention: bool = False, dropout_p: float = 0.0,
        use_identity: bool = True,
        min_return: float = -100.0, max_return: float = 100.0,
        output_bins: int = 128, use_symlog: bool = True,
        label_type: str = "twohot", sigma: float = 0.75,
        init_value: Optional[float] = None,
    ):
        if action_dim < 1:
            raise ValueError("selection action must have at least one bit")
        super().__init__(
            state_dim=state_dim, action_dim=action_dim, discrete=False, gammas=gammas,
            num_critics=num_critics, d_hidden=d_hidden, n_layers=2,
            dropout_p=dropout_p, min_return=min_return, max_return=max_return,
            output_bins=output_bins, use_symlog=use_symlog,
            label_type=label_type, sigma=sigma, init_value=init_value,
        )
        # Replace Stockfish RL's generic flattened action MLP with a shared entity-pair
        # encoder while retaining its categorical value support and target math.
        del self.net
        self.n_global = int(n_global)
        self.entities = EntitySetEncoder(
            n_numeric=n_numeric, n_security_ids=n_security_ids, n_global=n_global,
            d_model=d_model, n_heads=n_heads, n_layers=n_layers,
            dropout=dropout_p, d_ff=d_ff, cross_attention=cross_attention,
            use_identity=use_identity,
        )
        pair_dim = d_model + 3 + state_dim + n_global
        self.pair = nn.Sequential(
            nn.Linear(pair_dim, d_hidden), nn.LayerNorm(d_hidden), nn.GELU(),
            nn.Linear(d_hidden, d_hidden), nn.GELU(),
        )
        self.value_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * d_hidden + state_dim + n_global + 6 + 1, d_hidden),
                nn.LayerNorm(d_hidden), nn.GELU(),
                nn.Linear(d_hidden, d_hidden), nn.GELU(),
                nn.Linear(d_hidden, output_bins),
            ) for _ in range(num_critics)
        ])

    def forward(self, state, action, obs, log_dict=None):
        if action.ndim != 5:
            raise ValueError("manager critic actions must have (K,B,L,G,N) axes")
        K, B, L, G, N = action.shape
        if N != self.action_dim:
            raise ValueError("manager action dimension does not match critic")
        _, tokens = self.entities(
            obs["stock_features"], obs["security_ids"], obs["active_mask"],
            obs["price_valid_mask"], obs["trade_eligible_mask"], obs["global_features"],
        )
        eligible = obs["trade_eligible_mask"].bool()
        active = obs["active_mask"].bool()
        prev = obs["stock_features"][..., 11].clamp(0, 1)
        selected = action.clamp(0, 1)
        expanded_tokens = tokens.unsqueeze(0).unsqueeze(3).expand(K, B, L, G, N, -1)
        previous = prev.unsqueeze(0).unsqueeze(3).expand(K, B, L, G, N).unsqueeze(-1)
        chosen = selected.unsqueeze(-1)
        changed = (chosen - previous).abs()
        state_k = state.unsqueeze(0).unsqueeze(3).expand(K, B, L, G, -1)
        global_k = obs["global_features"].unsqueeze(0).unsqueeze(3).expand(K, B, L, G, -1)
        per_entity = torch.cat((
            expanded_tokens, chosen, previous, changed,
            state_k.unsqueeze(-2).expand(K, B, L, G, N, -1),
            global_k.unsqueeze(-2).expand(K, B, L, G, N, -1),
        ), dim=-1)
        encoded = self.pair(per_entity)
        mask = (eligible & active).unsqueeze(0).unsqueeze(3).to(encoded.dtype).unsqueeze(-1)
        denom = mask.sum(-2).clamp_min(1.0)
        pooled_mean = (encoded * mask).sum(-2) / denom
        pooled_max = encoded.masked_fill(mask == 0, -1e4).max(-2).values
        pooled_max = torch.where(mask.sum(-2) > 0, pooled_max, torch.zeros_like(pooled_max))
        count = (selected * eligible.unsqueeze(0).unsqueeze(3)).sum(-1)
        eligible_count = eligible.sum(-1).clamp_min(1).unsqueeze(0).unsqueeze(3).expand(K, B, L, G)
        previous_count = (prev * eligible).sum(-1).unsqueeze(0).unsqueeze(3).expand(K, B, L, G)
        selection_turnover = ((selected - previous.squeeze(-1)).abs() * eligible.unsqueeze(0).unsqueeze(3)).sum(-1)
        current_exposure = obs["global_features"][..., 6].unsqueeze(0).unsqueeze(3).expand(K, B, L, G)
        current_cash = obs["global_features"][..., 5].unsqueeze(0).unsqueeze(3).expand(K, B, L, G)
        stats = torch.stack((
            count / eligible_count, count / max(N, 1),
            previous_count / eligible_count,
            selection_turnover / eligible_count,
            current_exposure, current_cash,
        ), dim=-1)
        gamma_features = torch.log1p(1.0 / (1.0 - self.gammas.to(state.device).clamp(max=1.0 - 1e-6)))
        gamma_features = gamma_features.view(1, 1, 1, G, 1).expand(K, B, L, G, 1)
        pooled = torch.cat((pooled_mean, pooled_max, state_k, global_k, stats, gamma_features), dim=-1)
        logits = torch.stack([head(pooled) for head in self.value_heads], dim=3)
        if log_dict is not None:
            log_dict["Manager Critic Q Entropy"] = Categorical(logits=logits).entropy().detach().mean()
        return Categorical(logits=logits)

    def critic_network_forward(self, state, action, log_dict=None):
        raise RuntimeError("EntitySelectionCritic requires aligned security observations")

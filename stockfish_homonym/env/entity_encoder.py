"""Permutation-equivariant per-security encoder and masked actor head for Stockfish RL."""

from __future__ import annotations

from typing import Optional, Type

import gin
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stockfish_homonym.rl.nets import actor_critic, tstep_encoders
from stockfish_homonym.rl.nets.policy_dists import PolicyOutput, TanhGaussian


class CrossSectionalSelfAttention(nn.Module):
    """Pre-norm masked self-attention/FFN block over one timestep's securities."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.norm_attn = nn.LayerNorm(d_model)
        # PyTorch uses scaled_dot_product_attention's optimized kernels when
        # attention maps are not requested.
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, active: torch.Tensor, *, return_attention: bool = False):
        # x: [B*L,N,D]. Active, temporarily untradeable securities remain
        # attention tokens. Padded slots are excluded as keys and zeroed as queries.
        valid = active.bool()
        x = x * valid.unsqueeze(-1).to(x.dtype)
        key_padding = ~valid
        empty = ~valid.any(dim=-1)
        # MHA softmax over an all-masked row would produce NaNs. Give empty
        # rows a harmless zero key and mask every output token afterward.
        key_padding = key_padding.clone()
        key_padding[:, 0] = key_padding[:, 0] & ~empty
        h = self.norm_attn(x)
        attended, weights = self.attn(
            h, h, h, key_padding_mask=key_padding,
            need_weights=return_attention, average_attn_weights=False,
        )
        x = (x + self.drop_attn(attended)) * valid.unsqueeze(-1).to(x.dtype)
        x = (x + self.ff(self.norm_ff(x))) * valid.unsqueeze(-1).to(x.dtype)
        return x, weights if return_attention else None


class EntitySetEncoder(nn.Module):
    """Shared entity encoder with optional permutation-equivariant self-attention.

    There are no slot embeddings. `active_mask` is the attention eligibility
    mask: active names can provide context even when price/trade masks are false.
    A learned global query still pools contextualized tokens into a symmetric
    market summary for Stockfish RL's temporal Transformer.
    """

    def __init__(
        self,
        n_numeric: int,
        n_security_ids: int,
        n_global: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.0,
        d_ff: int = 128,
        cross_attention: bool = False,
        use_identity: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.d_ff = int(d_ff)
        self.cross_attention_enabled = bool(cross_attention)
        self.use_identity = bool(use_identity)
        if self.cross_attention_enabled and self.n_layers < 1:
            raise ValueError("Cross-sectional attention requires at least one layer")
        if self.cross_attention_enabled and self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads for cross-sectional attention")
        self.identity = nn.Embedding(n_security_ids + 2, d_model, padding_idx=0)
        self.stock_mlp = nn.Sequential(
            nn.Linear(n_numeric + d_model + 3, d_model),
            nn.LayerNorm(d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.GELU(),
        )
        self.market_token = nn.Sequential(
            nn.Linear(n_global, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.cross_layers = nn.ModuleList([
            CrossSectionalSelfAttention(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ] if cross_attention else [])
        self.context = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model), nn.Dropout(dropout),
        )
        self.stock_context = nn.Linear(d_model, d_model, bias=False)
        self.out_norm = nn.LayerNorm(d_model)

    def contextualize_tokens(self, stock_tokens: torch.Tensor, active_mask: torch.Tensor, *, return_attention: bool = False):
        """Apply only cross-sectional layers, useful for diagnostics and tests."""
        B, L, N, D = stock_tokens.shape
        active = active_mask.bool()
        values = stock_tokens
        maps = []
        if self.cross_attention_enabled:
            values = values.reshape(B * L, N, D)
            flat_active = active.reshape(B * L, N)
            for layer in self.cross_layers:
                values, weights = layer(values, flat_active, return_attention=return_attention)
                if return_attention:
                    maps.append(weights.reshape(B, L, self.n_heads, N, N))
            values = values.reshape(B, L, N, D)
        values = values * active.unsqueeze(-1).to(values.dtype)
        return values, maps

    def forward(
        self,
        stock_features: torch.Tensor,
        security_ids: torch.Tensor,
        active_mask: torch.Tensor,
        price_valid_mask: torch.Tensor,
        trade_eligible_mask: torch.Tensor,
        global_features: torch.Tensor,
        *, return_attention: bool = False,
    ):
        B, L, N, _ = stock_features.shape
        active = active_mask.bool()
        price_valid = price_valid_mask.bool()
        eligible = trade_eligible_mask.bool()
        ids = security_ids.long().clamp(0, self.identity.num_embeddings - 1)
        identity = self.identity(ids) if self.use_identity else self.identity(torch.zeros_like(ids))
        flags = torch.stack((active, price_valid, eligible), dim=-1).to(stock_features.dtype)
        stock_tokens = self.stock_mlp(torch.cat((stock_features, identity, flags), dim=-1))
        stock_tokens = stock_tokens * active.unsqueeze(-1).to(stock_tokens.dtype)
        stock_tokens, attention_maps = self.contextualize_tokens(
            stock_tokens, active, return_attention=return_attention,
        )
        market_base = self.market_token(global_features)
        query = self.query(market_base).unsqueeze(-2)
        keys = self.key(stock_tokens)
        logits = (query * keys).sum(dim=-1) / (self.d_model ** 0.5)
        logits = logits.masked_fill(~active, -1e9)
        attention = torch.softmax(logits, dim=-1) * active.to(logits.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = (self.value(stock_tokens) * attention.unsqueeze(-1)).sum(dim=-2)
        market_repr = self.out_norm(market_base + self.context(torch.cat((market_base, pooled), dim=-1)))
        stock_repr = (stock_tokens + self.stock_context(market_repr).unsqueeze(-2)) * active.unsqueeze(-1).to(stock_tokens.dtype)
        if return_attention:
            return market_repr, stock_repr, attention_maps
        return market_repr, stock_repr


@gin.configurable
class SecuritySetTstepEncoder(tstep_encoders.TstepEncoder):
    """Stockfish RL timestep encoder for dynamic security sets.

    RL2 action coordinates are intentionally omitted here because their slot
    order can change when membership changes. The invariant scalar reward is
    retained; current holdings are represented in stock_features per stable ID.
    """

    def __init__(
        self, obs_space: gym.Space, rl2_space: gym.Space,
        n_security_ids: int, n_numeric: int = 11, n_global: int = 9,
        d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
        extra_emb_dim: int = 16, dropout: float = 0.0,
        d_ff: int = 128, cross_attention: bool = False,
        use_identity: bool = True,
    ):
        super().__init__(obs_space=obs_space, rl2_space=rl2_space)
        self.entities = EntitySetEncoder(
            n_numeric, n_security_ids, n_global, d_model, n_heads, n_layers,
            dropout, d_ff=d_ff, cross_attention=cross_attention,
            use_identity=use_identity,
        )
        self.reward_embedding = nn.Sequential(nn.Linear(1, extra_emb_dim), nn.Tanh())
        self.fuse = nn.Sequential(nn.Linear(d_model + extra_emb_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self._emb_dim = d_model

    @property
    def emb_dim(self):
        return self._emb_dim

    def inner_forward(self, obs, rl2s, log_dict=None):
        market, _ = self.entities(
            obs["stock_features"], obs["security_ids"], obs["active_mask"],
            obs["price_valid_mask"], obs["trade_eligible_mask"], obs["global_features"],
        )
        reward = self.reward_embedding(torch.tanh(rl2s[..., :1] / 100.0))
        return self.fuse(torch.cat((market, reward), dim=-1))


@gin.configurable
class EquivariantSecurityActor(actor_critic.Actor):
    """Stockfish RL continuous actor with a scalar cash head and shared stock scorer."""

    def __init__(
        self, state_dim: int, action_dim: int, discrete: bool, gammas: torch.Tensor,
        n_security_ids: int, n_numeric: int = 11, n_global: int = 9,
        d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
        d_hidden: int = 128, n_layers_actor: int = 2, dropout_p: float = 0.0,
        d_ff: int = 128, cross_attention: bool = False,
        continuous_dist_type: Type[PolicyOutput] = TanhGaussian,
    ):
        if discrete:
            raise ValueError("EquivariantSecurityActor requires a continuous Box action space")
        if action_dim != 129:
            raise ValueError(f"Expected cash plus 128 stock actions (129), got {action_dim}")
        super().__init__(
            state_dim=state_dim, action_dim=action_dim, discrete=discrete,
            gammas=gammas, d_hidden=d_hidden, n_layers=n_layers_actor,
            dropout_p=dropout_p, continuous_dist_type=continuous_dist_type,
        )
        del self.base
        self.entities = EntitySetEncoder(
            n_numeric, n_security_ids, n_global, d_model, n_heads, n_layers,
            dropout_p, d_ff=d_ff, cross_attention=cross_attention,
        )
        self.temporal = nn.Linear(state_dim, d_model)
        self.cash_head = nn.Sequential(nn.Linear(2 * d_model, d_hidden), nn.GELU(), nn.Linear(d_hidden, 2))
        self.stock_head = nn.Sequential(nn.Linear(2 * d_model, d_hidden), nn.GELU(), nn.Linear(d_hidden, 2))
        self.num_gammas = len(gammas)

    def actor_network_forward(self, state, log_dict: Optional[dict] = None, straight_from_obs=None):
        if straight_from_obs is None:
            raise ValueError("Equivariant actor requires structured stock observations")
        market, stocks = self.entities(
            straight_from_obs["stock_features"], straight_from_obs["security_ids"],
            straight_from_obs["active_mask"], straight_from_obs["price_valid_mask"],
            straight_from_obs["trade_eligible_mask"], straight_from_obs["global_features"],
        )
        temporal = self.temporal(state)
        cash_input = torch.cat((temporal, market), dim=-1)
        cash_params = self.cash_head(cash_input)
        stock_input = torch.cat((stocks, temporal.unsqueeze(2).expand_as(stocks)), dim=-1)
        stock_params = self.stock_head(stock_input)
        # TanhGaussian expects all means then all log-stds on the final axis.
        heads = torch.cat((cash_params.unsqueeze(2), stock_params), dim=2)
        means = heads[..., 0]
        log_stds = heads[..., 1].clamp(-5.0, 2.0)
        params = torch.cat((means, log_stds), dim=-1)
        return params.unsqueeze(-2).expand(*state.shape[:-1], self.num_gammas, self.policy_dist.input_dimension)


def hierarchical_cash_equity_weights(
    action: np.ndarray,
    security_ids: list[str] | tuple[str, ...],
    eligible_mask: np.ndarray,
    capacity: int = 128,
    eps: float = 1e-12,
) -> tuple[float, dict[str, float]]:
    """Decode cash preference + masked stock preferences; active-count stable.

    Cash competes with the mean eligible-stock preference, then the equity
    sleeve is shared proportionally among eligible stocks. Equal raw scores
    therefore imply 50% cash whether there are 2 or 102 eligible stocks.
    """
    values = np.asarray(action, dtype=np.float64)
    mask = np.asarray(eligible_mask, dtype=bool)
    if values.shape != (capacity + 1,):
        raise ValueError(f"Expected action shape {(capacity + 1,)}, got {values.shape}")
    if mask.shape != (capacity,) or len(security_ids) != capacity:
        raise ValueError("Security IDs and eligibility mask must match slot capacity")
    if not np.isfinite(values).all():
        raise ValueError("Action values must be finite")
    values = np.clip(values, 0.0, 1.0)
    mask &= np.asarray([bool(s) for s in security_ids], dtype=bool)
    scores = values[1:] * mask
    total_stock_score = float(scores.sum(dtype=np.float64))
    if not mask.any() or total_stock_score <= eps:
        return 1.0, {}
    mean_score = total_stock_score / int(mask.sum())
    cash_score = float(values[0])
    denom = cash_score + mean_score
    equity_exposure = mean_score / denom if denom > eps else 0.0
    cash = 1.0 - equity_exposure
    allocations = equity_exposure * scores / total_stock_score
    # Correct only for last-bit floating point drift.
    stock_sum = float(allocations.sum(dtype=np.float64))
    if stock_sum > equity_exposure:
        allocations *= equity_exposure / stock_sum
        stock_sum = float(allocations.sum(dtype=np.float64))
    cash = max(0.0, 1.0 - stock_sum)
    stock_weights = {sid: float(w) for sid, w, ok in zip(security_ids, allocations, mask) if ok and w > 0}
    return cash, stock_weights


tstep_encoders.register_tstep_encoder("security_set")(SecuritySetTstepEncoder)

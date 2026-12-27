"""Historical daily-bar portfolio environment for Stockfish RL."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


def decode_exposure_preferences(
    action: np.ndarray, n_stocks: int = 7
) -> tuple[float, np.ndarray, float]:
    """Convert exposure plus relative preferences into stock and cash weights."""
    values = np.asarray(action, dtype=np.float64)
    expected = n_stocks + 1
    if values.shape != (expected,):
        raise ValueError(f"Expected {expected} action values, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Actions must be finite")
    values = np.clip(values, 0.0, 1.0)
    exposure = float(values[0])
    preferences = values[1:]
    total = float(preferences.sum(dtype=np.float64))
    if total < 1e-8 or exposure == 0.0:
        weights = np.zeros(n_stocks, dtype=np.float64)
    else:
        weights = exposure * preferences / total
        # Protect the simplex invariant against summation roundoff.
        weight_sum = float(weights.sum(dtype=np.float64))
        if weight_sum > exposure:
            weights *= exposure / weight_sum
    weights = np.maximum(weights, 0.0)
    weight_sum = float(weights.sum(dtype=np.float64))
    if weight_sum > 1.0:
        weights *= 1.0 / weight_sum
        weight_sum = float(weights.sum(dtype=np.float64))
    cash = max(0.0, 1.0 - weight_sum)
    # Make the represented stock and cash portfolio sum to one exactly within float64.
    cash += 1.0 - (weight_sum + cash)
    return exposure, weights, cash


class DailyStockEnv(gym.Env):
    """Long-only, multi-stock portfolio with residual wealth held as cash.

    Actions contain total exposure followed by relative stock preferences. A
    decision after close[t] determines holdings for t→t+1, after mapping to the
    long-only portfolio simplex and applying transaction costs.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: pd.DataFrame,
        *,
        symbols: tuple[str, ...],
        benchmark: str = "SPY",
        start_index: int,
        stop_index: int,
        episode_steps: int = 252,
        fee_bps: float = 5.0,
        seed: int = 0,
    ):
        super().__init__()
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("symbols must contain distinct stock tickers")
        self.prices = prices.loc[:, [*symbols, benchmark]].astype(float)
        self.symbols = symbols
        self.benchmark = benchmark
        self.n_stocks = len(symbols)
        self.start_index = max(200, int(start_index))
        self.stop_index = min(int(stop_index), len(prices) - 1)
        self.episode_steps = int(episode_steps)
        self.fee_rate = fee_bps / 10_000.0
        super().reset(seed=seed)
        if self.stop_index - self.start_index < self.episode_steps:
            self.episode_steps = self.stop_index - self.start_index
        if self.episode_steps < 2:
            raise ValueError("Market split is too short for an episode")

        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.n_stocks + 1,), dtype=np.float32)
        # Per-stock market features, four SPY features, four portfolio features,
        # and current per-stock weights (needed to observe trading costs/turnover).
        obs_dim = self.n_stocks * 8 + 4 + 4 + self.n_stocks
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(obs_dim,), dtype=np.float32)
        self._make_features()
        self._asset_values = np.zeros(self.n_stocks, dtype=np.float64)
        self._index = self.start_index
        self._episode_end = self.start_index + self.episode_steps
        self._exposure = 0.0
        self._equity = 1.0
        self._peak = 1.0
        self._turnover = 0.0
        self._cash = 1.0

    def _make_features(self) -> None:
        asset_prices = self.prices.loc[:, list(self.symbols)].to_numpy()
        logp = np.log(asset_prices)
        ret = np.diff(logp, axis=0, prepend=logp[[0]])
        features = []
        for window in (5, 20, 60, 120):
            mom = np.zeros_like(ret)
            mom[window:] = logp[window:] - logp[:-window]
            features.append(np.clip(mom * (20 / np.sqrt(window)), -5, 5))
        for window in (20, 60):
            vol = pd.DataFrame(ret).rolling(window, min_periods=window).std().to_numpy()
            features.append(np.clip(np.nan_to_num(vol * np.sqrt(252) * 2.0), 0, 5))
        for window in (20, 50):
            sma = pd.DataFrame(asset_prices).rolling(window, min_periods=window).mean().to_numpy()
            features.append(np.clip((asset_prices / sma - 1.0) * 20.0, -5, 5))
        per_asset = np.stack(features, axis=-1).transpose(0, 2, 1).reshape(len(self.prices), -1)

        bench_logp = np.log(self.prices[self.benchmark].to_numpy())
        market_ret = np.diff(bench_logp, prepend=bench_logp[0])
        market_features = []
        for window in (1, 5, 20):
            if window == 1:
                momentum = market_ret.copy()
            else:
                momentum = np.convolve(market_ret, np.ones(window), mode="full")[:len(market_ret)]
                momentum[:window - 1] = 0.0
            market_features.append(np.clip(momentum * 20.0, -5, 5))
        market_vol = pd.Series(market_ret).rolling(20, min_periods=20).std().fillna(0).to_numpy()
        market_features.append(np.clip(market_vol * np.sqrt(252) * 2.0, 0, 5))
        self._features = np.concatenate([per_asset, np.stack(market_features, axis=1)], axis=1).astype(np.float32)

    def _obs(self) -> np.ndarray:
        asset_weights = self._asset_values / max(self._equity, 1e-8)
        weight_sum = float(asset_weights.sum())
        if weight_sum > 1.0:
            asset_weights[np.argmax(asset_weights)] -= weight_sum - 1.0
        extras = np.asarray([
            self._exposure,
            float(self._index - self._episode_start) / self.episode_steps,
            self._equity - 1.0,
            self._equity / self._peak - 1.0,
        ], dtype=np.float32)
        obs = np.concatenate([self._features[self._index], extras, asset_weights.astype(np.float32)])
        return np.nan_to_num(np.clip(obs, -5.0, 5.0), nan=0.0).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = self.stop_index - self.episode_steps
        requested = (options or {}).get("start_index")
        if requested is None:
            self._episode_start = int(self.np_random.integers(self.start_index, max_start + 1))
        else:
            self._episode_start = int(np.clip(requested, self.start_index, max_start))
        self._index = self._episode_start
        self._episode_end = self._episode_start + self.episode_steps
        self._asset_values = np.zeros(self.n_stocks, dtype=np.float64)
        self._exposure = 0.0
        self._equity = self._peak = 1.0
        self._turnover = 0.0
        self._cash = 1.0
        return self._obs(), {"date": str(self.prices.index[self._index].date())}

    def step(self, action):
        requested_exposure, weights, target_cash_weight = decode_exposure_preferences(
            action, n_stocks=self.n_stocks
        )
        prev = self.prices.iloc[self._index][list(self.symbols)].to_numpy()
        curr = self.prices.iloc[self._index + 1][list(self.symbols)].to_numpy()
        asset_returns = curr / prev - 1.0
        pretrade_equity = self._cash + self._asset_values.sum()

        # Deduct trade costs from equity and keep target weights defined on the
        # post-cost portfolio value rather than implicitly borrowing to pay fees.
        target_values = weights * pretrade_equity
        for _ in range(12):
            turnover = float(np.abs(target_values - self._asset_values).sum() / pretrade_equity)
            posttrade_equity = pretrade_equity * (1.0 - turnover * self.fee_rate)
            target_values = weights * posttrade_equity
        turnover = float(np.abs(target_values - self._asset_values).sum() / pretrade_equity)
        cost = turnover * self.fee_rate * pretrade_equity
        posttrade_equity = pretrade_equity - cost
        target_values = weights * posttrade_equity
        self._cash = max(0.0, posttrade_equity - target_values.sum())
        if self._cash == 0.0 and target_values.sum() > posttrade_equity:
            target_values[np.argmax(target_values)] -= target_values.sum() - posttrade_equity
        self._asset_values = target_values * (1.0 + asset_returns)
        self._equity = max(1e-8, self._cash + self._asset_values.sum())
        daily_return = self._equity / max(pretrade_equity, 1e-8) - 1.0
        gross_return = float(np.dot(target_values, asset_returns) / max(pretrade_equity, 1e-8))
        actual_weights = self._asset_values / self._equity
        weight_sum = float(actual_weights.sum())
        if weight_sum > 1.0:
            actual_weights[np.argmax(actual_weights)] -= weight_sum - 1.0
            weight_sum = 1.0
        self._exposure = weight_sum
        self._peak = max(self._peak, self._equity)
        self._turnover += turnover
        self._index += 1
        terminated = self._index >= self._episode_end

        info = {
            "date": str(self.prices.index[self._index].date()),
            "equity": self._equity,
            "daily_return": daily_return,
            "gross_return": gross_return,
            "exposure": self._exposure,
            "requested_exposure": requested_exposure,
            "target_exposure": float(weights.sum()),
            "target_cash_weight": target_cash_weight,
            "cash_weight": max(0.0, self._cash / self._equity),
            "turnover": turnover,
            "drawdown": self._equity / self._peak - 1.0,
        }
        for ticker, preference, target_weight, actual_weight in zip(
            self.symbols, np.clip(np.asarray(action, dtype=np.float64)[1:], 0.0, 1.0), weights, actual_weights
        ):
            info[f"preference_{ticker}"] = float(preference)
            info[f"target_weight_{ticker}"] = float(target_weight)
            info[f"weight_{ticker}"] = float(actual_weight)
        if terminated:
            info["RL_LOG_METRIC episode_return"] = self._equity - 1.0
        return self._obs(), float(np.log1p(daily_return) * 100.0), terminated, False, info

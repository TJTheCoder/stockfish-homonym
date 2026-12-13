"""Historical daily-bar portfolio environment for AMAGO."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class DailyStockEnv(gym.Env):
    """Long-only equal-weight stock basket with discrete cash/exposure decisions.

    An action made after close[t] determines portfolio exposure during t→t+1.
    Observations contain only backward-looking features available at close[t].
    Episodes sample contiguous windows inside the configured chronological split.
    """

    metadata = {"render_modes": []}
    EXPOSURES = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)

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
        self.prices = prices.loc[:, [*symbols, benchmark]].astype(float)
        self.symbols = symbols
        self.benchmark = benchmark
        self.start_index = max(200, int(start_index))
        self.stop_index = min(int(stop_index), len(prices) - 1)
        self.episode_steps = int(episode_steps)
        self.fee_rate = fee_bps / 10_000.0
        super().reset(seed=seed)
        if self.stop_index - self.start_index < self.episode_steps:
            self.episode_steps = self.stop_index - self.start_index
        if self.episode_steps < 2:
            raise ValueError("Market split is too short for an episode")
        self.action_space = spaces.Discrete(len(self.EXPOSURES))
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(len(symbols) * 8 + 8,), dtype=np.float32)
        self._make_features()
        self._index = self.start_index
        self._episode_end = self.start_index + self.episode_steps
        self._exposure = 0.0
        self._equity = 1.0
        self._peak = 1.0
        self._turnover = 0.0
        self._asset_values = np.zeros(len(symbols), dtype=np.float64)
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
            m = np.zeros_like(market_ret)
            if window == 1:
                m = market_ret.copy()
            else:
                m = np.convolve(market_ret, np.ones(window), mode="full")[:len(market_ret)]
                m[:window - 1] = 0.0
            market_features.append(np.clip(m * 20.0, -5, 5))
        market_vol = pd.Series(market_ret).rolling(20, min_periods=20).std().fillna(0).to_numpy()
        market_features.append(np.clip(market_vol * np.sqrt(252) * 2.0, 0, 5))
        self._features = np.concatenate([per_asset, np.stack(market_features, axis=1)], axis=1).astype(np.float32)

    def _obs(self) -> np.ndarray:
        extras = np.asarray([
            self._exposure,
            float(self._index - self._episode_start) / self.episode_steps,
            self._equity - 1.0,
            self._equity / self._peak - 1.0,
        ], dtype=np.float32)
        obs = np.concatenate([self._features[self._index], extras])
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
        self._exposure = 0.0
        self._equity = self._peak = 1.0
        self._turnover = 0.0
        self._asset_values = np.zeros(len(self.symbols), dtype=np.float64)
        self._cash = 1.0
        return self._obs(), {"date": str(self.prices.index[self._index].date())}

    def step(self, action):
        new_exposure = float(self.EXPOSURES[int(action)])
        prev = self.prices.iloc[self._index][list(self.symbols)].to_numpy()
        curr = self.prices.iloc[self._index + 1][list(self.symbols)].to_numpy()
        asset_returns = curr / prev - 1.0
        pretrade_equity = self._cash + self._asset_values.sum()
        target_values = np.full(len(self.symbols), new_exposure * pretrade_equity / len(self.symbols))
        for _ in range(3):
            turnover = float(np.abs(target_values - self._asset_values).sum() / pretrade_equity)
            cost = turnover * self.fee_rate * pretrade_equity
            posttrade_equity = pretrade_equity - cost
            target_values = np.full(len(self.symbols), new_exposure * posttrade_equity / len(self.symbols))
        turnover = float(np.abs(target_values - self._asset_values).sum() / pretrade_equity)
        cost = turnover * self.fee_rate * pretrade_equity
        posttrade_equity = pretrade_equity - cost
        self._cash = posttrade_equity - target_values.sum()
        self._asset_values = target_values * (1.0 + asset_returns)
        self._equity = max(1e-8, self._cash + self._asset_values.sum())
        daily_return = self._equity / max(pretrade_equity, 1e-8) - 1.0
        gross_return = float(np.dot(target_values, asset_returns) / max(pretrade_equity, 1e-8))
        self._exposure = float(self._asset_values.sum() / self._equity)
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
            "turnover": turnover,
            "drawdown": self._equity / self._peak - 1.0,
        }
        if terminated:
            info["AMAGO_LOG_METRIC episode_return"] = self._equity - 1.0
        return self._obs(), float(np.log1p(daily_return) * 100.0), terminated, False, info

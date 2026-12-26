"""Dynamic, fixed-capacity S&P 100 holdings-proxy portfolio environment."""

from __future__ import annotations

import json

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights


STOCK_MARKET_FEATURES = (
    "logret_1", "momentum_5", "momentum_20", "momentum_60", "momentum_120",
    "volatility_20", "volatility_60", "sma_distance_20", "sma_distance_50", "sma_distance_120",
)
GLOBAL_MARKET_FEATURES = ("spy_return_1", "spy_return_5", "spy_return_20", "spy_volatility_20")


def build_market_features(prices: pd.DataFrame, security_ids: list[str], benchmark: str = "SPY"):
    """Compute backward-looking features before train-only normalization."""
    closes = prices.loc[:, [s for s in security_ids if s in prices.columns]].astype(float)
    logp = np.log(closes.where(closes > 0))
    logret = logp.diff()
    stock = {}
    stock["logret_1"] = logret
    for window in (5, 20, 60, 120):
        stock[f"momentum_{window}"] = logp - logp.shift(window)
    for window in (20, 60):
        stock[f"volatility_{window}"] = logret.rolling(window, min_periods=window).std() * np.sqrt(252.0)
    for window in (20, 50, 120):
        sma = closes.rolling(window, min_periods=window).mean()
        stock[f"sma_distance_{window}"] = closes / sma - 1.0
    stock_frame = np.stack([stock[n].to_numpy() for n in STOCK_MARKET_FEATURES], axis=-1)
    spy = prices[benchmark].astype(float)
    spy_log = np.log(spy.where(spy > 0))
    spy_return = spy_log.diff()
    global_frame = np.stack([
        spy_return.to_numpy(),
        (spy_log - spy_log.shift(5)).to_numpy(),
        (spy_log - spy_log.shift(20)).to_numpy(),
        (spy_return.rolling(20, min_periods=20).std() * np.sqrt(252.0)).to_numpy(),
    ], axis=-1)
    return stock_frame.astype(np.float64), global_frame.astype(np.float64)


def fit_zscore(values: np.ndarray, train_mask: np.ndarray, sample_mask: np.ndarray | None = None):
    """Fit channel-wise pooled normalizers from training dates only."""
    subset = values[train_mask]
    if sample_mask is not None:
        subset = subset[sample_mask[train_mask]]
    mean = np.nanmean(subset, axis=tuple(range(subset.ndim - 1)))
    std = np.nanstd(subset, axis=tuple(range(subset.ndim - 1)))
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.where(np.isfinite(std) & (std > 1e-8), std, 1.0)
    return mean, std


def normalize_features(values: np.ndarray, mean: np.ndarray, std: np.ndarray):
    return np.clip(np.nan_to_num((values - mean) / std, nan=0.0, posinf=0.0, neginf=0.0), -8.0, 8.0).astype(np.float32)


class DynamicSP100Env(gym.Env):
    """Long-only daily portfolio whose membership is published-date-aware.

    Membership comes from quarterly OEF SEC-holdings reconstructions. It is a
    labelled index proxy, not official S&P 100 history. The known-from date is
    delayed to the next available market session to avoid disclosure lookahead.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        prices: pd.DataFrame,
        membership: pd.DataFrame,
        *,
        train_end: int,
        capacity: int = 128,
        benchmark: str = "SPY",
        start_index: int = 0,
        stop_index: int | None = None,
        episode_steps: int = 252,
        fee_bps: float = 5.0,
        security_token_ids: dict[str, int] | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.prices = prices.sort_index().astype(float)
        self.dates = pd.DatetimeIndex(self.prices.index)
        self.membership = membership.copy()
        self.membership["snapshot_date"] = pd.to_datetime(self.membership.snapshot_date)
        self.membership["known_from"] = pd.to_datetime(self.membership.known_from)
        self.symbols_by_security = {}
        self.security_ids = sorted(self.membership.security_id.unique().tolist())
        if len(self.security_ids) < 1:
            raise ValueError("Membership proxy contains no securities")
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be positive")
        self.security_token_ids = security_token_ids or {}
        self.unknown_token_id = 1
        self.pad_token_id = 0
        self.benchmark = benchmark
        self.fee_rate = fee_bps / 10_000.0
        self.start_index = int(start_index)
        self.stop_index = min(int(stop_index if stop_index is not None else len(self.dates) - 1), len(self.dates) - 1)
        if self.start_index < 0 or self.stop_index >= len(self.dates) or self.stop_index - self.start_index < 3:
            raise ValueError("Invalid date range for DynamicSP100Env")
        self.episode_steps = min(int(episode_steps), self.stop_index - self.start_index)
        if self.episode_steps < 2:
            raise ValueError("Episode must contain at least two transitions")

        self._build_membership_schedule()
        max_active = max((len(x) for x in self._active_by_index), default=0)
        if max_active > self.capacity:
            raise ValueError(f"Universe capacity {self.capacity} exceeded by {max_active} active securities")
        self._build_features(train_end)
        # Membership is stable within a session. Cache the sorted slot layout
        # so observation construction does not repeatedly sort thousands of
        # security IDs while wrappers ask for the same observation several
        # times during one transition.
        self._slot_cache_index = -1
        self._slot_cache = None

        self.action_space = spaces.Box(0.0, 1.0, shape=(self.capacity + 1,), dtype=np.float32)
        id_high = max(self.security_token_ids.values(), default=1) + 1
        self.observation_space = spaces.Dict({
            "stock_features": spaces.Box(-8.0, 8.0, shape=(self.capacity, 11), dtype=np.float32),
            "security_ids": spaces.Box(0, id_high, shape=(self.capacity,), dtype=np.int64),
            "active_mask": spaces.Box(0, 1, shape=(self.capacity,), dtype=np.int8),
            "price_valid_mask": spaces.Box(0, 1, shape=(self.capacity,), dtype=np.int8),
            "trade_eligible_mask": spaces.Box(0, 1, shape=(self.capacity,), dtype=np.int8),
            "global_features": spaces.Box(-8.0, 8.0, shape=(9,), dtype=np.float32),
        })
        self._cash = 1.0
        self._asset_values: dict[str, float] = {}
        self._equity = self._peak = 1.0
        self._turnover_total = 0.0
        self._cost_total = 0.0
        self._index = self.start_index
        self._episode_start = self.start_index
        self._episode_end = self.start_index + self.episode_steps
        super().reset(seed=seed)

    def _build_membership_schedule(self):
        self._snapshot_rosters = {}
        for known_from, frame in self.membership.groupby("known_from", sort=True):
            after = np.flatnonzero(self.dates > pd.Timestamp(known_from))
            if not len(after):
                continue
            available_index = int(after[0])
            latest = frame.sort_values("snapshot_date").drop_duplicates("security_id", keep="last")
            roster = set(latest.security_id.astype(str))
            mapping = dict(zip(latest.security_id.astype(str), latest.ticker.astype(str)))
            self._snapshot_rosters[available_index] = (roster, mapping, pd.Timestamp(known_from))
        if not self._snapshot_rosters:
            raise ValueError("No membership snapshot becomes public in the supplied price calendar")
        roster, mapping = set(), {}
        self._active_by_index, self._tickers_by_index = [], []
        schedule = sorted(self._snapshot_rosters.items())
        j = 0
        for i in range(len(self.dates)):
            while j < len(schedule) and schedule[j][0] <= i:
                roster, mapping, _ = self._snapshot_rosters[schedule[j][0]]
                j += 1
            self._active_by_index.append(set(roster))
            self._tickers_by_index.append(dict(mapping))
        self.membership_known_from_by_index = [None] * len(self.dates)
        for i, (_, _, known) in self._snapshot_rosters.items():
            self.membership_known_from_by_index[i] = known

    def _build_features(self, train_end: int):
        stock_raw, global_raw = build_market_features(self.prices, self.security_ids, self.benchmark)
        active_raw = np.zeros(stock_raw.shape[:2], dtype=bool)
        col_idx = {sid: i for i, sid in enumerate(self.security_ids)}
        for t, roster in enumerate(self._active_by_index):
            for sid in roster:
                if sid in col_idx:
                    active_raw[t, col_idx[sid]] = True
        train_mask = np.arange(len(self.dates)) < int(train_end)
        stock_mean, stock_std = fit_zscore(stock_raw, train_mask, active_raw)
        global_mean, global_std = fit_zscore(global_raw, train_mask)
        self.stock_norm_stats = {"mean": stock_mean.tolist(), "std": stock_std.tolist()}
        self.global_norm_stats = {"mean": global_mean.tolist(), "std": global_std.tolist()}
        self._stock_market_features = normalize_features(stock_raw, stock_mean, stock_std)
        self._global_market_features = normalize_features(global_raw, global_mean, global_std)
        self._active_columns = col_idx
        self._price_valid = np.zeros_like(active_raw)
        self._feature_valid = np.isfinite(stock_raw).all(axis=-1)
        prices_arr = self.prices.reindex(columns=self.security_ids).to_numpy(dtype=np.float64)
        self._prices = prices_arr
        for sid, col in col_idx.items():
            self._price_valid[:, col] = np.isfinite(prices_arr[:, col]) & (prices_arr[:, col] > 0)
        self._eligible = active_raw & self._price_valid & self._feature_valid
        self._active_matrix = active_raw

    def _ordered_slots(self, index: int):
        return self._slot_layout(index)[0]

    def _slot_layout(self, index: int):
        if self._slot_cache_index != index:
            active = sorted(self._active_by_index[index])
            if len(active) > self.capacity:
                raise ValueError(f"Universe capacity {self.capacity} exceeded by {len(active)} active securities on {self.dates[index].date()}")
            count = len(active)
            ids = active + [""] * (self.capacity - count)
            columns = np.fromiter(
                (self._active_columns[sid] for sid in active), dtype=np.int64, count=count,
            )
            token_ids = np.fromiter(
                (self.security_token_ids.get(sid, self.unknown_token_id) for sid in active),
                dtype=np.int64, count=count,
            )
            self._slot_cache_index = index
            self._slot_cache = (ids, count, columns, token_ids)
        return self._slot_cache

    def _obs(self):
        ids, count, columns, token_ids = self._slot_layout(self._index)
        features = np.zeros((self.capacity, 11), dtype=np.float32)
        security_ids = np.zeros(self.capacity, dtype=np.int64)
        active = np.zeros(self.capacity, dtype=np.int8)
        price_valid = np.zeros(self.capacity, dtype=np.int8)
        eligible = np.zeros(self.capacity, dtype=np.int8)
        if count:
            active[:count] = 1
            price_valid[:count] = self._price_valid[self._index, columns]
            eligible[:count] = self._eligible[self._index, columns]
            security_ids[:count] = token_ids
            features[:count, :10] = self._stock_market_features[self._index, columns]
            if self._asset_values:
                asset_values = np.fromiter(
                    (self._asset_values.get(sid, 0.0) for sid in ids[:count]),
                    dtype=np.float64, count=count,
                )
                features[:count, 10] = asset_values / max(self._equity, 1e-12)
        cash_weight = self._cash / max(self._equity, 1e-12)
        exposure = sum(self._asset_values.values()) / max(self._equity, 1e-12)
        market_state = np.asarray([
            np.tanh(np.log(max(self._equity, 1e-12))), cash_weight, exposure,
            self._equity / max(self._peak, 1e-12) - 1.0,
            np.clip((self._index - self._episode_start) / max(self.episode_steps, 1), 0.0, 1.0),
        ], dtype=np.float32)
        global_features = np.r_[self._global_market_features[self._index], market_state].astype(np.float32)
        return {
            "stock_features": np.clip(features, -8.0, 8.0),
            "security_ids": security_ids,
            "active_mask": active,
            "price_valid_mask": price_valid,
            "trade_eligible_mask": eligible,
            "global_features": np.clip(global_features, -8.0, 8.0),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = self.stop_index - self.episode_steps
        requested = (options or {}).get("start_index")
        if requested is None:
            low = max(self.start_index, next((i for i, r in enumerate(self._active_by_index) if r), self.start_index))
            if low > max_start:
                raise ValueError("No published constituents available in this split")
            self._episode_start = int(self.np_random.integers(low, max_start + 1))
        else:
            self._episode_start = int(np.clip(requested, self.start_index, max_start))
        self._index = self._episode_start
        self._episode_end = self._episode_start + self.episode_steps
        self._cash, self._equity, self._peak = 1.0, 1.0, 1.0
        self._asset_values = {}
        self._turnover_total = self._cost_total = 0.0
        return self._obs(), {"date": str(self.dates[self._index].date()), "active_count": len(self._active_by_index[self._index])}

    def step(self, action):
        slots = self._ordered_slots(self._index)
        observation = self._obs()
        eligible = observation["trade_eligible_mask"].astype(bool)
        # Hierarchical wrappers can narrow daily eligibility while keeping this
        # environment as the single owner of cash, holdings, and execution.
        # The override is expressed in the current slot order and consumed only
        # for this step; callers must rebuild it from stable security IDs.
        external_eligibility = getattr(self, "_effective_eligibility_override", None)
        if external_eligibility is not None:
            external_eligibility = np.asarray(external_eligibility, dtype=bool).reshape(-1)
            if external_eligibility.shape != eligible.shape:
                raise ValueError("effective eligibility override has the wrong shape")
            eligible &= external_eligibility
        cash_target, target_weights = hierarchical_cash_equity_weights(action, slots, eligible, capacity=self.capacity)
        previous_active = self._active_by_index[max(0, self._index - 1)]
        current_active = self._active_by_index[self._index]
        additions = sorted(current_active - previous_active)
        removals = sorted(previous_active - current_active)

        current_price = self._prices[self._index]
        next_price = self._prices[self._index + 1]
        # Existing holdings earn today's close-to-close move. They were already
        # marked at close[t] by the preceding decision; this loop is only used
        # at initial zero holdings or after data gaps, where missing is a writeoff.
        pretrade_equity = float(self._cash + sum(self._asset_values.values()))
        if pretrade_equity <= 0:
            pretrade_equity = 1e-12

        target_values = {sid: weight * pretrade_equity for sid, weight in target_weights.items()}
        old = dict(self._asset_values)
        for _ in range(16):
            turnover = sum(abs(target_values.get(sid, 0.0) - old.get(sid, 0.0)) for sid in set(old) | set(target_values)) / pretrade_equity
            after_cost = pretrade_equity * (1.0 - turnover * self.fee_rate)
            target_values = {sid: weight * after_cost for sid, weight in target_weights.items()}
        turnover = sum(abs(target_values.get(sid, 0.0) - old.get(sid, 0.0)) for sid in set(old) | set(target_values)) / pretrade_equity
        cost = turnover * self.fee_rate * pretrade_equity
        after_cost = max(1e-12, pretrade_equity - cost)
        target_values = {sid: weight * after_cost for sid, weight in target_weights.items()}
        target_cash = max(0.0, after_cost - sum(target_values.values()))

        # Mark target holdings to next close. A missing next close forces a
        # conservative total writeoff rather than a stale-price artificial gain.
        next_values, missing_liquidations = {}, []
        missing_writeoff_value = 0.0
        for sid, value in target_values.items():
            col = self._active_columns[sid]
            p0, p1 = current_price[col], next_price[col]
            if not np.isfinite(p0) or p0 <= 0 or not np.isfinite(p1) or p1 <= 0:
                missing_liquidations.append(sid)
                missing_writeoff_value += value
                continue
            next_values[sid] = float(value * (p1 / p0))
        self._asset_values = next_values
        self._cash = target_cash
        self._equity = max(1e-12, self._cash + sum(self._asset_values.values()))
        daily_return = self._equity / pretrade_equity - 1.0
        reward = float(np.log1p(max(daily_return, -0.999999999)) * 100.0)
        self._peak = max(self._peak, self._equity)
        self._turnover_total += turnover
        self._cost_total += cost
        self._index += 1
        terminated = self._index >= self._episode_end
        actual_weights = {sid: value / self._equity for sid, value in self._asset_values.items()}
        action_map = {"CASH": cash_target, **target_weights}
        info = {
            "date": str(self.dates[self._index].date()),
            "decision_date": str(self.dates[self._index - 1].date()),
            "equity": self._equity,
            "daily_return": daily_return,
            "cash_weight": self._cash / self._equity,
            "exposure": sum(actual_weights.values()),
            "target_cash_weight": cash_target,
            "target_exposure": sum(target_weights.values()),
            "active_count": len(current_active),
            "eligible_count": int(eligible.sum()),
            "turnover": turnover,
            "cumulative_turnover": self._turnover_total,
            "transaction_cost": cost,
            "cumulative_transaction_cost": self._cost_total,
            "drawdown": self._equity / self._peak - 1.0,
            "active_security_ids_json": json.dumps(sorted(current_active)),
            "action_to_security_json": json.dumps(action_map, sort_keys=True),
            "target_weights_json": json.dumps(target_weights, sort_keys=True),
            "realized_weights_json": json.dumps(actual_weights, sort_keys=True),
            "membership_additions_json": json.dumps(additions),
            "membership_removals_json": json.dumps(removals),
            "missing_price_liquidations_json": json.dumps(missing_liquidations),
            "missing_price_writeoff_value": missing_writeoff_value,
            "missing_price_writeoff_pct_of_pretrade_equity": missing_writeoff_value / pretrade_equity,
        }
        if terminated:
            info["AMAGO_LOG_METRIC episode_return"] = self._equity - 1.0
        return self._obs(), reward, terminated, False, info

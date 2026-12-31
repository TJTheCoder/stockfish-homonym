"""Session-aware intraday portfolio environment using Stockfish RL-compatible sets."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env, fit_zscore, normalize_features
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights


def make_static_membership(symbols: list[str], first_timestamp: pd.Timestamp) -> pd.DataFrame:
    """Create a static research roster known before the first supplied bar."""
    known = (pd.Timestamp(first_timestamp).normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "security_id": [str(symbol).upper() for symbol in symbols],
        "ticker": [str(symbol).upper() for symbol in symbols],
        "company_name": [str(symbol).upper() for symbol in symbols],
        "snapshot_date": known,
        "known_from": known,
    })


class IntradayPortfolioEnv(DynamicSP100Env):
    """Long-only intraday portfolio with no overnight exposure.

    Observations retain the dynamic S&P 100 environment's set-shaped contract,
    so the existing Stockfish RL security-set encoder, actor, manager, and critic can
    be reused. Features use only bars through the current close. Existing
    holdings are marked from that close to the next open, target weights trade
    at the next open, and the new holdings are marked to the next close. Orders
    flatten before the final bar of each session and each sampled episode. The
    observation masks entries on those transitions so the policy never gets
    credit for a selection that execution will force flat.
    """

    def __init__(self, prices: pd.DataFrame, bars: dict[str, pd.DataFrame], membership: pd.DataFrame,
                 *, train_end: int, capacity: int = 768, benchmark: str = "SPY",
                 start_index: int = 0, stop_index: int | None = None,
                 episode_steps: int = 252, fee_bps: float = 5.0,
                 security_token_ids: dict[str, int] | None = None, seed: int = 0):
        self.intraday_bars = {name: panel.sort_index().astype(float) for name, panel in bars.items()}
        timestamps = pd.DatetimeIndex(self.intraday_bars["close"].index)
        bars_per_session = pd.Series(1, index=timestamps).groupby(timestamps.normalize()).sum()
        self.bars_per_session = max(1, int(round(float(bars_per_session.median()))))
        super().__init__(
            prices, membership, train_end=train_end, capacity=capacity,
            benchmark=benchmark, start_index=start_index, stop_index=stop_index,
            episode_steps=episode_steps, fee_bps=fee_bps,
            security_token_ids=security_token_ids, seed=seed,
        )
        if not isinstance(self.dates, pd.DatetimeIndex):
            raise TypeError("Intraday timestamps must be a DatetimeIndex")
        session_keys = self.dates.normalize()
        self._last_session_bar = np.r_[session_keys[:-1] != session_keys[1:], True]

    def _obs(self):
        observation = super()._obs()
        next_index = self._index + 1
        force_flat = self._index >= self._episode_end - 1
        if next_index >= len(self.dates):
            force_flat = True
        elif self._last_session_bar[next_index]:
            force_flat = True
        if force_flat:
            observation["trade_eligible_mask"] = np.zeros_like(
                observation["trade_eligible_mask"], dtype=np.int8,
            )
        return observation

    def _build_features(self, train_end: int):
        """Build causal intraday cross-sectional and broad-market features."""
        close = self.prices.reindex(columns=self.security_ids).astype(float)
        high = self.intraday_bars["high"].reindex(index=self.dates, columns=self.security_ids)
        low = self.intraday_bars["low"].reindex(index=self.dates, columns=self.security_ids)
        volume = self.intraday_bars["volume"].reindex(index=self.dates, columns=self.security_ids).fillna(0.0)
        logp = np.log(close.where(close > 0))
        logret = logp.diff()
        raw_channels = [
            logret,
            logp - logp.shift(3),
            logp - logp.shift(12),
            logp - logp.shift(78),
            logret.rolling(12, min_periods=6).std() * np.sqrt(self.bars_per_session * 252),
            logret.rolling(78, min_periods=39).std() * np.sqrt(self.bars_per_session * 252),
            (high - low) / close,
        ]
        typical = (high + low + close) / 3.0
        session = pd.Series(self.dates.normalize(), index=self.dates)
        vwap_numerator = (typical * volume).groupby(session).cumsum()
        vwap_denominator = volume.groupby(session).cumsum().replace(0.0, np.nan)
        vwap = vwap_numerator / vwap_denominator
        raw_channels.append(close / vwap - 1.0)
        log_volume = np.log1p(volume)
        rolling_mean = log_volume.rolling(78, min_periods=20).mean()
        rolling_std = log_volume.rolling(78, min_periods=20).std().replace(0.0, np.nan)
        raw_channels.append((log_volume - rolling_mean) / rolling_std)
        minutes = np.asarray(self.dates.hour * 60 + self.dates.minute, dtype=np.float64)
        session_progress = np.clip((minutes - 570) / 390.0, 0.0, 1.0)
        raw_channels.append(pd.DataFrame(
            np.broadcast_to(session_progress[:, None], (len(self.dates), len(self.security_ids))),
            index=self.dates, columns=self.security_ids,
        ))
        stock_raw = np.stack([panel.to_numpy(dtype=np.float64) for panel in raw_channels], axis=-1)

        spy = self.prices[self.benchmark].astype(float)
        spy_log = np.log(spy.where(spy > 0))
        spy_ret = spy_log.diff()
        global_raw = np.stack([
            spy_ret.to_numpy(),
            (spy_log - spy_log.shift(3)).to_numpy(),
            (spy_log - spy_log.shift(12)).to_numpy(),
            (spy_ret.rolling(78, min_periods=39).std() * np.sqrt(self.bars_per_session * 252)).to_numpy(),
        ], axis=-1)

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
        self._prices = self.prices.reindex(columns=self.security_ids).to_numpy(dtype=np.float64)
        self._opens = self.intraday_bars["open"].reindex(
            index=self.dates, columns=self.security_ids).to_numpy(dtype=np.float64)
        self._closes = self.intraday_bars["close"].reindex(
            index=self.dates, columns=self.security_ids).to_numpy(dtype=np.float64)
        self._mark_prices: dict[str, float] = {}
        self._price_valid = np.isfinite(self._prices) & (self._prices > 0)
        self._feature_valid = np.isfinite(stock_raw).all(axis=-1)
        self._eligible = active_raw & self._price_valid & self._feature_valid
        self._active_matrix = active_raw

    def reset(self, *, seed=None, options=None):
        self._mark_prices = {}
        return super().reset(seed=seed, options=options)

    def step(self, action):
        decision_index = self._index
        fill_index = decision_index + 1
        if fill_index >= len(self.dates):
            raise RuntimeError("Intraday file needs one bar after every decision bar")
        # The action is observed after close[t] and submitted for open[t+1].
        # Flatten before the last bar so orders can execute intraday at that
        # bar's open; no position is held across the session boundary.
        force_flat = bool(self._last_session_bar[fill_index]
                          or decision_index == self._episode_end - 1)
        if force_flat:
            action = np.zeros(self.capacity + 1, dtype=np.float32)
        slots = self._ordered_slots(decision_index)
        observation = self._obs()
        eligible = observation["trade_eligible_mask"].astype(bool)
        external_eligibility = getattr(self, "_effective_eligibility_override", None)
        if external_eligibility is not None:
            external_eligibility = np.asarray(external_eligibility, dtype=bool).reshape(-1)
            if external_eligibility.shape != eligible.shape:
                raise ValueError("effective eligibility override has the wrong shape")
            eligible &= external_eligibility

        fill_open, fill_close = self._opens[fill_index], self._closes[fill_index]
        # An order can only depend on the next open. The next close is used
        # later for marking, never to decide whether the open fill happened.
        executable = np.isfinite(fill_open) & (fill_open > 0)
        cash_target, target_weights = hierarchical_cash_equity_weights(
            action, slots, eligible, capacity=self.capacity)
        # Orders for a bar with no valid open/close are treated as unfilled and
        # stay in cash. This affects execution only; the policy did not observe
        # the next bar's prices when it chose the action.
        target_weights = {sid: weight for sid, weight in target_weights.items()
                          if executable[self._active_columns[sid]]}
        cash_target = max(0.0, 1.0 - sum(target_weights.values()))

        previous_active = self._active_by_index[max(0, decision_index - 1)]
        current_active = self._active_by_index[decision_index]
        additions = sorted(current_active - previous_active)
        removals = sorted(previous_active - current_active)
        original_equity = float(self._cash + sum(self._asset_values.values()))
        if original_equity <= 0:
            original_equity = 1e-12

        # Existing holdings earn close[t] -> open[t+1] before the rebalance.
        # New target weights are filled at open[t+1] and marked at close[t+1].
        overnight_values: dict[str, float] = {}
        locked_values: dict[str, float] = {}
        for sid, value in self._asset_values.items():
            col = self._active_columns[sid]
            p0, p1 = self._mark_prices.get(sid), fill_open[col]
            if p0 is None or not np.isfinite(p0) or p0 <= 0:
                raise RuntimeError(f"Held position {sid} has no valid mark price")
            if not np.isfinite(p1) or p1 <= 0:
                # Without an opening quote the position cannot be traded.
                # Carry its last mark and reserve that equity until a later
                # bar provides an executable price.
                overnight_values[sid] = float(value)
                locked_values[sid] = float(value)
                continue
            overnight_values[sid] = float(value * (p1 / p0))
        pretrade_equity = float(self._cash + sum(overnight_values.values()))
        if pretrade_equity <= 0:
            pretrade_equity = 1e-12

        locked_equity = sum(locked_values.values())
        requested_weight = sum(target_weights.values())
        target_shares = ({sid: weight / requested_weight for sid, weight in target_weights.items()}
                         if requested_weight > 0 else {})
        target_values = dict(locked_values)
        for _ in range(16):
            turnover = sum(abs(target_values.get(sid, 0.0) - overnight_values.get(sid, 0.0))
                           for sid in set(overnight_values) | set(target_values)) / pretrade_equity
            after_cost = pretrade_equity * (1.0 - turnover * self.fee_rate)
            tradable_budget = max(0.0, requested_weight * after_cost - locked_equity)
            target_values = dict(locked_values)
            target_values.update({sid: share * tradable_budget for sid, share in target_shares.items()})
        turnover = sum(abs(target_values.get(sid, 0.0) - overnight_values.get(sid, 0.0))
                       for sid in set(overnight_values) | set(target_values)) / pretrade_equity
        cost = turnover * self.fee_rate * pretrade_equity
        after_cost = max(1e-12, pretrade_equity - cost)
        tradable_budget = max(0.0, requested_weight * after_cost - locked_equity)
        target_values = dict(locked_values)
        target_values.update({sid: share * tradable_budget for sid, share in target_shares.items()})
        target_cash = max(0.0, after_cost - sum(target_values.values()))

        next_values, next_mark_prices = {}, {}
        missing_liquidations = sorted(sid for sid in locked_values if sid not in target_weights)
        missing_writeoff_value = 0.0
        for sid, value in target_values.items():
            col = self._active_columns[sid]
            if sid in locked_values:
                mark = fill_close[col]
                previous_mark = self._mark_prices[sid]
                if np.isfinite(mark) and mark > 0:
                    next_values[sid] = float(value * (mark / previous_mark))
                    next_mark_prices[sid] = float(mark)
                else:
                    next_values[sid] = float(value)
                    next_mark_prices[sid] = float(previous_mark)
                continue
            open_price = fill_open[col]
            close_price = fill_close[col]
            if not np.isfinite(open_price) or open_price <= 0:
                continue
            mark = close_price if np.isfinite(close_price) and close_price > 0 else open_price
            next_values[sid] = float(value * (mark / open_price))
            next_mark_prices[sid] = float(mark)
        self._asset_values = next_values
        self._mark_prices = next_mark_prices
        self._cash = target_cash
        self._equity = max(1e-12, self._cash + sum(self._asset_values.values()))
        daily_return = self._equity / original_equity - 1.0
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
            "decision_date": str(self.dates[decision_index].date()),
            "decision_timestamp": str(self.dates[decision_index]),
            "fill_timestamp": str(self.dates[fill_index]),
            "fill_model": "next_bar_open_then_close",
            "forced_flatten": force_flat,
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
            info["RL_LOG_METRIC episode_return"] = self._equity - 1.0
        return self._obs(), reward, terminated, False, info

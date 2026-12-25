"""Daily open-to-close stock environment with no overnight equity exposure."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env, fit_zscore, normalize_features
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights


class DayTradePortfolioEnv(DynamicSP100Env):
    """Choose stocks after one close, buy next session's open, and exit at its close.

    The state comes from the existing causal dynamic-universe daily features.
    Each action has one long-only session, and transaction costs are charged on
    both the entry and the same-session exit notional.
    """

    def __init__(self, opens: pd.DataFrame, closes: pd.DataFrame, membership: pd.DataFrame,
                 *, train_end: int, capacity: int = 768, benchmark: str = "SPY",
                 start_index: int = 0, stop_index: int | None = None,
                 episode_steps: int = 252, fee_bps: float = 1.0,
                 volumes: pd.DataFrame | None = None,
                 lows: pd.DataFrame | None = None,
                 intraday_stop_loss: float = 0.0,
                 stop_slippage_bps: float = 10.0,
                 security_token_ids: dict[str, int] | None = None, seed: int = 0):
        self._source_opens = opens.sort_index().astype(float)
        self._source_volumes = None if volumes is None else volumes.sort_index().astype(float)
        self._source_lows = None if lows is None else lows.sort_index().astype(float)
        self.intraday_stop_loss = float(intraday_stop_loss)
        self.stop_slippage_rate = float(stop_slippage_bps) / 10_000.0
        if not 0.0 <= self.intraday_stop_loss < 1.0 or self.stop_slippage_rate < 0:
            raise ValueError("Intraday stop loss must be in [0, 1) and slippage non-negative")
        if self.intraday_stop_loss > 0.0 and self._source_lows is None:
            raise ValueError("Daily low prices are required when intraday stops are enabled")
        super().__init__(
            closes, membership, train_end=train_end, capacity=capacity,
            benchmark=benchmark, start_index=start_index, stop_index=stop_index,
            episode_steps=episode_steps, fee_bps=fee_bps,
            security_token_ids=security_token_ids, seed=seed,
        )
        self._open_prices = self._source_opens.reindex(
            index=self.dates, columns=self.security_ids
        ).to_numpy(dtype=np.float64)
        self._close_prices = closes.reindex(index=self.dates, columns=self.security_ids).to_numpy(dtype=np.float64)
        self._low_prices = (
            None if self._source_lows is None else self._source_lows.reindex(
                index=self.dates, columns=self.security_ids
            ).to_numpy(dtype=np.float64)
        )

    def _build_features(self, train_end: int):
        super()._build_features(train_end)
        opens = self._source_opens.reindex(index=self.dates, columns=self.security_ids)
        closes = self.prices.reindex(index=self.dates, columns=self.security_ids)
        open_close = np.log(closes.where(closes > 0) / opens.where(opens > 0))
        previous_close = closes.shift(1)
        overnight_gap = np.log(opens.where(opens > 0) / previous_close.where(previous_close > 0))
        intraday_momentum = open_close.rolling(20, min_periods=10).mean()
        intraday_raw = np.stack((intraday_momentum.to_numpy(), overnight_gap.to_numpy()), axis=-1)
        train_mask = np.arange(len(self.dates)) < int(train_end)
        valid = np.isfinite(intraday_raw).all(axis=-1)
        feature_mask = self._active_matrix & valid
        mean, std = fit_zscore(intraday_raw, train_mask, feature_mask)
        normalized = normalize_features(intraday_raw, mean, std)
        self._stock_market_features[..., 8:10] = normalized
        self._feature_valid &= valid
        self.day_trade_feature_stats = {"intraday_mean": mean.tolist(), "intraday_std": std.tolist()}
        if self._source_volumes is not None:
            volume = self._source_volumes.reindex(index=self.dates, columns=self.security_ids)
            dollar_volume = closes * volume
            trailing_average = dollar_volume.rolling(20, min_periods=20).mean()
            volume_surge = np.log1p(dollar_volume.clip(lower=0)) - np.log1p(
                trailing_average.clip(lower=0)
            )
            volume_raw = volume_surge.to_numpy(dtype=np.float64)[..., None]
            volume_valid = np.isfinite(volume_raw[..., 0])
            volume_mask = self._active_matrix & volume_valid
            volume_mean, volume_std = fit_zscore(volume_raw, train_mask, volume_mask)
            self._stock_market_features[..., 7] = normalize_features(
                volume_raw, volume_mean, volume_std
            )[..., 0]
            self._feature_valid &= volume_valid
            self.day_trade_feature_stats["volume_surge_mean"] = volume_mean.tolist()
            self.day_trade_feature_stats["volume_surge_std"] = volume_std.tolist()
        self._eligible = self._active_matrix & self._price_valid & self._feature_valid

    def step(self, action):
        decision_index = self._index
        fill_index = decision_index + 1
        if fill_index >= len(self.dates):
            raise RuntimeError("Daily day-trading data needs one session after every decision close")

        slots = self._ordered_slots(decision_index)
        observation = self._obs()
        eligible = observation["trade_eligible_mask"].astype(bool)
        external_eligibility = getattr(self, "_effective_eligibility_override", None)
        if external_eligibility is not None:
            external_eligibility = np.asarray(external_eligibility, dtype=bool).reshape(-1)
            if external_eligibility.shape != eligible.shape:
                raise ValueError("effective eligibility override has the wrong shape")
            eligible &= external_eligibility
        cash_target, target_weights = hierarchical_cash_equity_weights(
            action, slots, eligible, capacity=self.capacity,
        )

        open_prices = self._open_prices[fill_index]
        close_prices = self._close_prices[fill_index]
        low_prices = None if self._low_prices is None else self._low_prices[fill_index]
        executable = (np.isfinite(open_prices) & (open_prices > 0)
                      & np.isfinite(close_prices) & (close_prices > 0))
        missing = sorted(sid for sid in target_weights if not executable[self.security_ids.index(sid)])
        target_weights = {
            sid: weight for sid, weight in target_weights.items()
            if executable[self.security_ids.index(sid)]
        }

        equity_before = max(float(self._cash + sum(self._asset_values.values())), 1e-12)
        entry_turnover = float(sum(target_weights.values()))
        entry_cost = equity_before * entry_turnover * self.fee_rate
        gross_close_value = 0.0
        stop_triggered = []
        for sid, weight in target_weights.items():
            column = self._active_columns[sid]
            exit_price = close_prices[column]
            if self.intraday_stop_loss > 0.0 and low_prices is not None:
                stop_price = open_prices[column] * (1.0 - self.intraday_stop_loss)
                if np.isfinite(low_prices[column]) and low_prices[column] <= stop_price:
                    exit_price = stop_price * (1.0 - self.stop_slippage_rate)
                    stop_triggered.append(sid)
            gross_close_value += equity_before * weight * (exit_price / open_prices[column])
        exit_turnover = gross_close_value / equity_before
        exit_cost = gross_close_value * self.fee_rate
        uninvested_cash = max(0.0, equity_before * (1.0 - entry_turnover) - entry_cost)
        equity_after = max(1e-12, uninvested_cash + gross_close_value - exit_cost)
        daily_return = equity_after / equity_before - 1.0
        turnover = entry_turnover + exit_turnover
        cost = entry_cost + exit_cost

        self._asset_values = {}
        self._cash = self._equity = equity_after
        self._peak = max(self._peak, equity_after)
        self._turnover_total += turnover
        self._cost_total += cost
        self._index += 1
        terminated = self._index >= self._episode_end
        reward = float(np.log1p(max(daily_return, -0.999999999)) * 100.0)
        action_map = {"CASH": max(0.0, 1.0 - entry_turnover), **target_weights}
        info = {
            "date": str(self.dates[fill_index].date()),
            "decision_date": str(self.dates[decision_index].date()),
            "decision_timestamp": str(self.dates[decision_index]),
            "fill_timestamp": str(self.dates[fill_index]),
            "fill_model": "next_session_open_to_close",
            "forced_flatten": True,
            "equity": equity_after,
            "daily_return": daily_return,
            "cash_weight": 1.0,
            "exposure": 0.0,
            "target_cash_weight": max(0.0, 1.0 - entry_turnover),
            "target_exposure": entry_turnover,
            "intraday_stop_loss": self.intraday_stop_loss,
            "stop_slippage_bps": self.stop_slippage_rate * 10_000.0,
            "stop_triggered_security_ids_json": json.dumps(sorted(stop_triggered)),
            "active_count": len(self._active_by_index[decision_index]),
            "eligible_count": int(eligible.sum()),
            "turnover": turnover,
            "cumulative_turnover": self._turnover_total,
            "transaction_cost": cost,
            "cumulative_transaction_cost": self._cost_total,
            "drawdown": equity_after / self._peak - 1.0,
            "active_security_ids_json": json.dumps(sorted(self._active_by_index[decision_index])),
            "action_to_security_json": json.dumps(action_map, sort_keys=True),
            "target_weights_json": json.dumps(target_weights, sort_keys=True),
            "realized_weights_json": "{}",
            "membership_additions_json": "[]",
            "membership_removals_json": "[]",
            "missing_price_liquidations_json": json.dumps(missing),
            "missing_price_writeoff_value": 0.0,
            "missing_price_writeoff_pct_of_pretrade_equity": 0.0,
        }
        if terminated:
            info["AMAGO_LOG_METRIC episode_return"] = equity_after - 1.0
        return self._obs(), reward, terminated, False, info

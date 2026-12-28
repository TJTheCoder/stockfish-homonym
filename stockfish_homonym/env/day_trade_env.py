"""Daily open-to-close stock environment with no overnight equity exposure."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from stockfish_homonym.env.dynamic_sp100_env import DynamicSP100Env, fit_zscore, normalize_features
from stockfish_homonym.env.entity_encoder import hierarchical_cash_equity_weights


class DayTradePortfolioEnv(DynamicSP100Env):
    """Choose stocks after one close, trade next session open to close, then flatten.

    The state comes from the existing causal dynamic-universe daily features.
    Long or short positions last one session; transaction costs apply at both
    fills, with a configurable borrow charge on short exposure.
    """

    def __init__(self, opens: pd.DataFrame, closes: pd.DataFrame, membership: pd.DataFrame,
                 *, train_end: int, capacity: int = 768, benchmark: str = "SPY",
                 start_index: int = 0, stop_index: int | None = None,
                 episode_steps: int = 252, fee_bps: float = 1.0,
                 volumes: pd.DataFrame | None = None,
                 highs: pd.DataFrame | None = None,
                 lows: pd.DataFrame | None = None,
                 eligibility_closes: pd.DataFrame | None = None,
                 excluded_symbols: set[str] | None = None,
                 intraday_stop_loss: float = 0.0,
                 stop_slippage_bps: float = 10.0,
                 side: str = "long", borrow_apr: float = 0.05,
                 downside_risk_aversion: float = 0.0,
                 short_benchmark_trend_sma: int = 0,
                 rule201_trigger_drop_pct: float | None = None,
                 rule201_open_gap_drop_pct: float | None = None,
                 min_price: float = 0.0, max_price: float = float("inf"),
                 min_dollar_adv: float = 0.0, adv_sessions: int = 20,
                 security_token_ids: dict[str, int] | None = None, seed: int = 0):
        self._source_opens = opens.sort_index().astype(float)
        self._source_volumes = None if volumes is None else volumes.sort_index().astype(float)
        self._source_highs = None if highs is None else highs.sort_index().astype(float)
        self._source_lows = None if lows is None else lows.sort_index().astype(float)
        self._source_eligibility_closes = (
            None if eligibility_closes is None
            else eligibility_closes.sort_index().astype(float)
        )
        self.excluded_symbols = frozenset(str(symbol).upper() for symbol in (excluded_symbols or set()))
        self.intraday_stop_loss = float(intraday_stop_loss)
        self.stop_slippage_rate = float(stop_slippage_bps) / 10_000.0
        self.side = str(side)
        self.borrow_apr = float(borrow_apr)
        self.downside_risk_aversion = float(downside_risk_aversion)
        self.short_benchmark_trend_sma = int(short_benchmark_trend_sma)
        self.rule201_trigger_drop_pct = (
            None if rule201_trigger_drop_pct is None else float(rule201_trigger_drop_pct)
        )
        self.rule201_open_gap_drop_pct = (
            None if rule201_open_gap_drop_pct is None else float(rule201_open_gap_drop_pct)
        )
        self.min_price = float(min_price)
        self.max_price = float(max_price)
        self.min_dollar_adv = float(min_dollar_adv)
        self.adv_sessions = int(adv_sessions)
        if self.side not in {"long", "short"}:
            raise ValueError("side must be 'long' or 'short'")
        if self.borrow_apr < 0 or not np.isfinite(self.borrow_apr):
            raise ValueError("borrow_apr must be finite and non-negative")
        if self.downside_risk_aversion < 0 or not np.isfinite(self.downside_risk_aversion):
            raise ValueError("downside_risk_aversion must be finite and non-negative")
        if self.short_benchmark_trend_sma < 0:
            raise ValueError("short_benchmark_trend_sma must be non-negative")
        if self.short_benchmark_trend_sma and self.side != "short":
            raise ValueError("short_benchmark_trend_sma is only valid for short-side runs")
        if (self.min_price < 0 or self.max_price < self.min_price
                or self.min_dollar_adv < 0 or self.adv_sessions < 1):
            raise ValueError("price/ADV eligibility settings are invalid")
        if (self.rule201_trigger_drop_pct is not None
                and (not np.isfinite(self.rule201_trigger_drop_pct)
                     or not 0.0 < self.rule201_trigger_drop_pct < 100.0)):
            raise ValueError("Rule 201 trigger drop percentage must be between 0 and 100")
        if (self.rule201_open_gap_drop_pct is not None
                and (self.side != "short" or not np.isfinite(self.rule201_open_gap_drop_pct)
                     or not 0.0 < self.rule201_open_gap_drop_pct < 100.0)):
            raise ValueError(
                "Rule 201 open-gap drop percentage must be between 0 and 100 for short runs"
            )
        if self.rule201_trigger_drop_pct is not None and self._source_lows is None:
            raise ValueError("Daily low prices are required for the Rule 201 trigger proxy")
        if (not 0.0 <= self.intraday_stop_loss < 1.0
                or not 0.0 <= self.stop_slippage_rate < 1.0):
            raise ValueError("Intraday stop loss and stop slippage rate must be in [0, 1)")
        if self.intraday_stop_loss > 0.0:
            required_stop_prices = self._source_highs if self.side == "short" else self._source_lows
            required_name = "high" if self.side == "short" else "low"
            if required_stop_prices is None:
                raise ValueError(
                    f"Daily {required_name} prices are required when intraday stops are enabled"
                )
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
        self._high_prices = (
            None if self._source_highs is None else self._source_highs.reindex(
                index=self.dates, columns=self.security_ids
            ).to_numpy(dtype=np.float64)
        )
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
        if self._source_highs is not None and self._source_lows is not None:
            highs = self._source_highs.reindex(index=self.dates, columns=self.security_ids)
            lows = self._source_lows.reindex(index=self.dates, columns=self.security_ids)
            range_pct = (highs - lows) / closes.where(closes > 0)
            range_mean_20 = range_pct.rolling(20, min_periods=20).mean()
            range_raw = range_mean_20.to_numpy(dtype=np.float64)
            range_valid = np.isfinite(range_raw)
            range_mask = self._active_matrix & range_valid
            range_mean, range_std = fit_zscore(range_raw[..., None], train_mask, range_mask)
            self._range_mean_20 = normalize_features(
                range_raw[..., None], range_mean, range_std
            )[..., 0]
            self._feature_valid &= range_valid
            self.day_trade_feature_stats["range_mean_20_mean"] = range_mean.tolist()
            self.day_trade_feature_stats["range_mean_20_std"] = range_std.tolist()
        else:
            self._range_mean_20 = np.zeros_like(self._active_matrix, dtype=np.float32)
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
        eligible_close = (
            closes if self._source_eligibility_closes is None
            else self._source_eligibility_closes.reindex(
                index=self.dates, columns=self.security_ids,
            )
        )
        liquidity_eligible = eligible_close.ge(self.min_price) & eligible_close.le(self.max_price)
        if self.min_dollar_adv > 0.0:
            if self._source_volumes is None:
                raise ValueError("Volume data is required for a positive ADV eligibility screen")
            volumes = self._source_volumes.reindex(index=self.dates, columns=self.security_ids)
            dollar_volume = eligible_close * volumes
            trailing_adv = dollar_volume.rolling(
                self.adv_sessions, min_periods=self.adv_sessions
            ).mean()
            liquidity_eligible &= trailing_adv.ge(self.min_dollar_adv)
        self._eligible &= liquidity_eligible.to_numpy(dtype=bool)
        if self.short_benchmark_trend_sma:
            benchmark_close = self.prices[self.benchmark].astype(float)
            benchmark_sma = benchmark_close.rolling(
                self.short_benchmark_trend_sma,
                min_periods=self.short_benchmark_trend_sma,
            ).mean()
            # Decisions are made after this session's close and filled at the
            # next open, so this causal close-based gate is available at the
            # decision timestamp. Missing warm-up history fails closed.
            short_regime_allowed = benchmark_close.lt(benchmark_sma).to_numpy(dtype=bool)
            self._eligible &= short_regime_allowed[:, None]
            self.day_trade_feature_stats["short_benchmark_trend_sma"] = int(
                self.short_benchmark_trend_sma
            )
        if self.excluded_symbols:
            self._eligible &= np.asarray(
                [sid.upper() not in self.excluded_symbols for sid in self.security_ids],
                dtype=bool,
            )[None, :]
        self._rule201_triggered = np.zeros_like(self._eligible, dtype=bool)
        self._rule201_unknown = np.zeros_like(self._eligible, dtype=bool)
        if self.rule201_trigger_drop_pct is not None:
            # A trigger observed during session t restricts qualifying short
            # executions for the rest of t and the following session. The
            # action chosen after close[t] is filled at open[t+1], so the
            # signal-date mask uses low[t] versus close[t-1].
            prior_close = closes.shift(1).to_numpy(dtype=np.float64)
            prior_low = self._low_prices_for_features
            known = (np.isfinite(prior_low) & (prior_low > 0.0)
                     & np.isfinite(prior_close) & (prior_close > 0.0))
            trigger_ratio = 1.0 - self.rule201_trigger_drop_pct / 100.0
            self._rule201_triggered = (
                known & (prior_low <= prior_close * trigger_ratio)
            )
            self._rule201_unknown = ~known
            if self.side == "short":
                self._eligible &= known & ~self._rule201_triggered

    def _obs(self):
        observation = super()._obs()
        if self._range_mean_20 is not None:
            _, count, columns, _ = self._slot_layout(self._index)
            if count:
                features = observation["stock_features"].copy()
                # Daily positions are flattened at each session boundary, so
                # channel 10 is otherwise always-zero carried exposure here.
                features[:count, 10] = self._range_mean_20[self._index, columns]
                observation["stock_features"] = features
        return observation

    @property
    def _low_prices_for_features(self) -> np.ndarray:
        return self._source_lows.reindex(
            index=self.dates, columns=self.security_ids
        ).to_numpy(dtype=np.float64)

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
        high_prices = None if self._high_prices is None else self._high_prices[fill_index]
        low_prices = None if self._low_prices is None else self._low_prices[fill_index]
        executable = (np.isfinite(open_prices) & (open_prices > 0)
                      & np.isfinite(close_prices) & (close_prices > 0))
        missing = sorted(sid for sid in target_weights if not executable[self.security_ids.index(sid)])
        target_weights = {
            sid: weight for sid, weight in target_weights.items()
            if executable[self.security_ids.index(sid)]
        }
        open_gap_blocked = []
        if self.side == "short" and self.rule201_open_gap_drop_pct is not None:
            prior_close = self._close_prices[decision_index]
            gap_floor = prior_close * (1.0 - self.rule201_open_gap_drop_pct / 100.0)
            open_gap_blocked = sorted(
                sid for sid in target_weights
                if np.isfinite(prior_close[self.security_ids.index(sid)])
                and prior_close[self.security_ids.index(sid)] > 0.0
                and open_prices[self.security_ids.index(sid)] <= gap_floor[self.security_ids.index(sid)]
            )
            blocked_set = set(open_gap_blocked)
            target_weights = {
                sid: weight for sid, weight in target_weights.items() if sid not in blocked_set
            }

        equity_before = max(float(self._cash + sum(self._asset_values.values())), 1e-12)
        entry_turnover = float(sum(target_weights.values()))
        entry_cost = equity_before * entry_turnover * self.fee_rate
        gross_close_value = 0.0
        gross_short_pnl = 0.0
        stop_triggered = []
        for sid, weight in target_weights.items():
            column = self._active_columns[sid]
            exit_price = close_prices[column]
            if self.intraday_stop_loss > 0.0:
                if self.side == "short" and high_prices is not None:
                    stop_price = open_prices[column] * (1.0 + self.intraday_stop_loss)
                    if np.isfinite(high_prices[column]) and high_prices[column] >= stop_price:
                        exit_price = stop_price * (1.0 + self.stop_slippage_rate)
                        stop_triggered.append(sid)
                elif self.side == "long" and low_prices is not None:
                    stop_price = open_prices[column] * (1.0 - self.intraday_stop_loss)
                    if np.isfinite(low_prices[column]) and low_prices[column] <= stop_price:
                        exit_price = stop_price * (1.0 - self.stop_slippage_rate)
                        stop_triggered.append(sid)
            close_ratio = exit_price / open_prices[column]
            gross_close_value += equity_before * weight * close_ratio
            gross_short_pnl += equity_before * weight * (1.0 - close_ratio)
        exit_turnover = gross_close_value / equity_before
        exit_cost = gross_close_value * self.fee_rate
        borrow_cost = equity_before * entry_turnover * self.borrow_apr / 252.0 \
            if self.side == "short" else 0.0
        if self.side == "short":
            raw_equity_after = (
                equity_before + gross_short_pnl - entry_cost - exit_cost - borrow_cost
            )
        else:
            uninvested_cash = max(0.0, equity_before * (1.0 - entry_turnover) - entry_cost)
            raw_equity_after = uninvested_cash + gross_close_value - exit_cost
        ruined = raw_equity_after <= 1e-12
        equity_after = max(1e-12, raw_equity_after)
        daily_return = equity_after / equity_before - 1.0
        turnover = entry_turnover + exit_turnover
        cost = entry_cost + exit_cost

        self._asset_values = {}
        self._cash = self._equity = equity_after
        self._peak = max(self._peak, equity_after)
        self._turnover_total += turnover
        self._cost_total += cost
        self._index += 1
        terminated = self._index >= self._episode_end or ruined
        log_growth = np.log1p(max(daily_return, -0.999999999))
        downside_penalty = self.downside_risk_aversion * min(daily_return, 0.0) ** 2
        reward = float((log_growth - downside_penalty) * 100.0)
        signed_weights = ({sid: -weight for sid, weight in target_weights.items()}
                          if self.side == "short" else target_weights)
        action_map = {
            "CASH": 1.0 if self.side == "short" else max(0.0, 1.0 - entry_turnover),
            **signed_weights,
        }
        info = {
            "date": str(self.dates[fill_index].date()),
            "decision_date": str(self.dates[decision_index].date()),
            "decision_timestamp": str(self.dates[decision_index]),
            "fill_timestamp": str(self.dates[fill_index]),
            "fill_model": "next_session_open_to_close",
            "side": self.side,
            "reward_downside_risk_aversion": self.downside_risk_aversion,
            "reward_downside_penalty": float(downside_penalty * 100.0),
            "rule201_trigger_drop_pct": self.rule201_trigger_drop_pct,
            "rule201_open_gap_drop_pct": self.rule201_open_gap_drop_pct,
            "rule201_open_gap_blocked_security_ids_json": json.dumps(open_gap_blocked),
            "rule201_blocked_security_ids_json": json.dumps(sorted(
                self.security_ids[i]
                for i in np.flatnonzero(self._rule201_triggered[decision_index])
            ) if self.side == "short" else []),
            "rule201_unknown_security_ids_json": json.dumps(sorted(
                self.security_ids[i]
                for i in np.flatnonzero(self._rule201_unknown[decision_index])
            ) if self.side == "short" and self.rule201_trigger_drop_pct is not None else []),
            "forced_flatten": True,
            "equity": equity_after,
            "daily_return": daily_return,
            "ruined": bool(ruined),
            "cash_weight": 1.0,
            "exposure": 0.0,
            "target_cash_weight": 1.0 if self.side == "short" else max(0.0, 1.0 - entry_turnover),
            "target_exposure": entry_turnover,
            "intraday_stop_loss": self.intraday_stop_loss,
            "stop_slippage_bps": self.stop_slippage_rate * 10_000.0,
            "stop_triggered_security_ids_json": json.dumps(sorted(stop_triggered)),
            "active_count": len(self._active_by_index[decision_index]),
            "eligible_count": int(eligible.sum()),
            "turnover": turnover,
            "cumulative_turnover": self._turnover_total,
            "transaction_cost": cost,
            "borrow_cost": borrow_cost,
            "cumulative_transaction_cost": self._cost_total,
            "drawdown": equity_after / self._peak - 1.0,
            "active_security_ids_json": json.dumps(sorted(self._active_by_index[decision_index])),
            "action_to_security_json": json.dumps(action_map, sort_keys=True),
            "target_weights_json": json.dumps(signed_weights, sort_keys=True),
            "realized_weights_json": "{}",
            "membership_additions_json": "[]",
            "membership_removals_json": "[]",
            "missing_price_liquidations_json": json.dumps(missing),
            "missing_price_writeoff_value": 0.0,
            "missing_price_writeoff_pct_of_pretrade_equity": 0.0,
        }
        if terminated:
            info["RL_LOG_METRIC episode_return"] = equity_after - 1.0
        return self._obs(), reward, terminated, False, info

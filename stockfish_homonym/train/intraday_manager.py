"""Train and backtest an Stockfish RL intraday stock-selection agent.

Input is a long-form, regular-session OHLCV CSV. The manager chooses up to K
stocks at every bar; the environment invests a fixed sleeve equally in those
names and flattens at each session boundary. Results are daily-aggregated so
Sharpe uses daily, not five-minute, returns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, deque
from pathlib import Path

from stockfish_homonym import rl
import gin
import numpy as np
import pandas as pd
import torch
from stockfish_homonym.rl import cli_utils
from stockfish_homonym.rl.envs import MarketRLWrapper
from stockfish_homonym.rl.loading import DiskTrajDataset
from stockfish_homonym.rl.nets.transformer import VanillaAttention

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import (
    intraday_panels,
    load_intraday_bars,
    load_symbol_list,
)
from stockfish_homonym.env.hierarchy import RLBinaryExploration, ManagerCycleEnv, equal_weight_action
from stockfish_homonym.env.intraday_env import IntradayPortfolioEnv, make_static_membership
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.manager_agent import EntityManagerAgent
from stockfish_homonym.env.manager_model import EntitySelectionCritic, EquivariantManagerActor
from stockfish_homonym.env.entity_encoder import SecuritySetTstepEncoder
from stockfish_homonym.risk_limits import (
    DEFAULT_DAILY_GROSS_ENTRY_CAP_USD,
    DEFAULT_STARTING_CAPITAL_USD,
    MAX_GROSS_LEVERAGE,
)
from stockfish_homonym.train.day_trade_factor_execution_stress import (
    _future_split_factors,
    _split_aware_eligibility_inputs,
)
from stockfish_homonym.train.day_trade_factor_walkforward import (
    _selection_adjusted_bootstrap_pvalue,
)
from stockfish_homonym.train.gpu_scheduler import configure_torch_gpu_budget

OBS_KEYS = ["stock_features", "security_ids", "active_mask", "price_valid_mask",
            "trade_eligible_mask", "global_features"]


def _has_intraday_bars(frame: pd.DataFrame) -> bool:
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    bars_per_session = pd.DataFrame({
        "session": timestamps.dt.normalize(), "timestamp": timestamps,
    }).dropna().groupby("session")["timestamp"].nunique()
    return bool(not bars_per_session.empty and bars_per_session.median() > 1.0)


def _validate_prior_bar_compatibility(
    *, momentum_prior_scale: float, vol_adjusted_78bar_prior_scale: float,
    is_intraday_panel: bool,
) -> None:
    if momentum_prior_scale != 0.0 and is_intraday_panel:
        raise ValueError(
            "--momentum-prior-scale uses the daily 120-session feature; use "
            "--vol-adjusted-78bar-prior-scale for hourly bars"
        )
    if vol_adjusted_78bar_prior_scale != 0.0 and not is_intraday_panel:
        raise ValueError("--vol-adjusted-78bar-prior-scale requires intraday bars")


class ManagerRunner:
    def __init__(self, model, device, capacity: int, top_k: int,
                 selection_probability_threshold: float = 0.0):
        self.model, self.device = model, device
        self.capacity, self.top_k = int(capacity), int(top_k)
        self.selection_probability_threshold = float(selection_probability_threshold)
        if (not np.isfinite(self.selection_probability_threshold)
                or not 0.0 <= self.selection_probability_threshold <= 1.0):
            raise ValueError("selection_probability_threshold must be in [0, 1]")
        self.hidden = None
        self.last_action = np.zeros(self.capacity, dtype=np.float32)
        self.last_reward, self.time = 0.0, 0

    def reset(self):
        self.hidden = self.model.init_hidden_state(1, self.device)
        self.last_action.fill(0)
        self.last_reward, self.time = 0.0, 0

    @torch.no_grad()
    def act(self, obs):
        data = {key: torch.as_tensor(value, device=self.device).unsqueeze(0).unsqueeze(0)
                for key, value in obs.items()}
        rl2 = torch.as_tensor(np.r_[self.last_reward, self.last_action][None, None],
                              device=self.device, dtype=torch.float32)
        time_index = torch.tensor([[[self.time]]], device=self.device, dtype=torch.long)
        state, self.hidden = self.model.get_state_embedding(data, rl2, time_index, self.hidden)
        dist = self.model.actor(
            state, straight_from_obs={key: data[key] for key in self.model.pass_obs_keys_to_actor}
        )
        probabilities = dist.probs[0, -1, -1]
        eligible = data["trade_eligible_mask"][0, -1].bool()
        eligible_indices = torch.nonzero(eligible, as_tuple=False).flatten()
        action = torch.zeros(self.capacity, device=self.device, dtype=torch.int8)
        gate = getattr(self.model.actor, "last_trade_gate_probability", None)
        gate_probability = 1.0 if gate is None else float(gate[0, -1].item())
        target_count = int(np.floor(self.top_k * gate_probability + 0.5))
        qualified = eligible_indices[
            probabilities[eligible_indices] >= self.selection_probability_threshold
        ]
        target_count = min(self.top_k, target_count)
        if qualified.numel() > target_count:
            qualified = qualified[torch.topk(probabilities[qualified], k=target_count).indices]
        if target_count == 0:
            qualified = qualified[:0]
        if qualified.numel():
            action[qualified] = 1
        self.time += 1
        return action.cpu().numpy()

    def record(self, action, reward):
        self.last_action[:] = action
        self.last_reward = float(reward)


def _make_market(prices, bars, membership, token_ids, *, train_end, start, stop,
                 capacity, episode_bars, fee_bps, seed, side="long", borrow_apr=0.05,
                 downside_risk_aversion=0.0, intraday_stop_loss=0.0,
                 stop_slippage_bps=10.0,
                 short_benchmark_trend_sma=0,
                 excluded_symbols=None,
                 min_price=0.0, max_price=float("inf"), min_dollar_adv=0.0,
                 adv_sessions=20, rule201_trigger_drop_pct=None,
                 rule201_open_gap_drop_pct=None):
    session_counts = pd.Series(1, index=bars["close"].index).groupby(
        bars["close"].index.normalize()
    ).sum()
    if float(session_counts.median()) <= 1.0:
        return DayTradePortfolioEnv(
            bars["open"], prices, membership, volumes=bars["volume"],
            highs=bars.get("high"), lows=bars.get("low"),
            eligibility_closes=bars.get("eligibility_close"),
            excluded_symbols=excluded_symbols,
            train_end=train_end,
            capacity=capacity, start_index=start, stop_index=stop,
            episode_steps=min(episode_bars, max(2, stop - start)),
            fee_bps=fee_bps, side=side, borrow_apr=borrow_apr,
            downside_risk_aversion=downside_risk_aversion,
            intraday_stop_loss=intraday_stop_loss,
            stop_slippage_bps=stop_slippage_bps,
            short_benchmark_trend_sma=short_benchmark_trend_sma,
            rule201_trigger_drop_pct=rule201_trigger_drop_pct,
            rule201_open_gap_drop_pct=rule201_open_gap_drop_pct,
            min_price=min_price, max_price=max_price,
            min_dollar_adv=min_dollar_adv, adv_sessions=adv_sessions,
            security_token_ids=token_ids, seed=seed,
        )
    if side != "long":
        raise ValueError("Short-side Stockfish RL training currently requires daily OHLCV bars")
    return IntradayPortfolioEnv(
        prices, bars, membership, train_end=train_end, capacity=capacity,
        start_index=start, stop_index=stop,
        episode_steps=min(episode_bars, max(2, stop - start)),
        fee_bps=fee_bps, security_token_ids=token_ids, seed=seed,
    )


def _daily_metrics(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    if frame.empty:
        raise ValueError("Evaluation produced no intraday portfolio rows")
    rows = frame.copy()
    if "borrow_cost" not in rows:
        rows["borrow_cost"] = 0.0
    fill_time = pd.to_datetime(rows["fill_timestamp"])
    rows["session"] = fill_time.dt.normalize()
    daily = rows.groupby("session", sort=True).agg(
        daily_return=("daily_return", lambda values: float(np.prod(1.0 + values.to_numpy()) - 1.0)),
        turnover=("turnover", "sum"),
        transaction_cost=("transaction_cost", "sum"),
        borrow_cost=("borrow_cost", "sum"),
        maximum_daily_entry_notional_usd=("daily_entry_notional_usd", "max"),
        maximum_gross_leverage_at_entry=("gross_leverage_at_entry", "max"),
    )
    daily["cost"] = daily.transaction_cost + daily.borrow_cost
    daily["equity"] = (1.0 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
    metrics = performance_metrics(daily)
    metrics["maximum_daily_entry_notional_usd"] = float(
        daily.maximum_daily_entry_notional_usd.max()
    )
    metrics["maximum_gross_leverage_at_entry"] = float(
        daily.maximum_gross_leverage_at_entry.max()
    )
    return metrics, daily


def _evaluate_policy(model, device, prices, bars, membership, token_ids, *, start, stop,
                     train_end, capacity, top_k, exposure, fee_bps, seed,
                     side="long", borrow_apr=0.05, min_price=0.0,
                     downside_risk_aversion=0.0, intraday_stop_loss=0.0,
                     stop_slippage_bps=10.0,
                     short_benchmark_trend_sma=0,
                     selection_probability_threshold=0.0,
                     excluded_symbols=None,
                     signal_lag_sessions=0,
                     max_price=float("inf"), min_dollar_adv=0.0, adv_sessions=20,
                     rule201_trigger_drop_pct=None, rule201_open_gap_drop_pct=None):
    signal_lag_sessions = int(signal_lag_sessions)
    if signal_lag_sessions < 0:
        raise ValueError("signal_lag_sessions must be non-negative")
    decision_start = max(0, start - signal_lag_sessions - 1)
    market = _make_market(
        prices, bars, membership, token_ids, train_end=train_end, start=decision_start, stop=stop,
        capacity=capacity, episode_bars=stop-decision_start, fee_bps=fee_bps, seed=seed,
        side=side, borrow_apr=borrow_apr,
        downside_risk_aversion=downside_risk_aversion,
        intraday_stop_loss=intraday_stop_loss,
        stop_slippage_bps=stop_slippage_bps,
        short_benchmark_trend_sma=short_benchmark_trend_sma,
        excluded_symbols=excluded_symbols,
        min_price=min_price, max_price=max_price,
        min_dollar_adv=min_dollar_adv, adv_sessions=adv_sessions,
        rule201_trigger_drop_pct=rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=rule201_open_gap_drop_pct,
    )
    env = ManagerCycleEnv(
        market, cycle_days=1, exposure=exposure, daily_gamma=0.99,
        target_selection_count=top_k,
    )
    obs, _ = env.reset(seed=seed, options={"start_index": decision_start})
    runner = ManagerRunner(
        model, device, capacity, top_k,
        selection_probability_threshold=selection_probability_threshold,
    )
    runner.reset()
    pending_actions = deque()
    records, decisions = [], []
    transition_index = 0
    done = False
    while not done:
        predicted_action = runner.act(obs)
        current_signal_timestamp = str(market.dates[market._index])
        action, signal_timestamp = _delayed_action(
            predicted_action, pending_actions, signal_lag_sessions,
            current_signal_timestamp,
        )
        applied_action = action * np.asarray(obs["trade_eligible_mask"], dtype=np.int8)
        obs, reward, terminated, truncated, info = env.step(action)
        runner.record(applied_action, reward)
        daily_info = info["daily_infos"][0]
        fill_index = decision_start + transition_index + 1
        if fill_index >= start:
            records.append(daily_info)
            decisions.append({
                "decision_timestamp": signal_timestamp,
                "execution_decision_timestamp": daily_info["decision_timestamp"],
                "selected_count": int(applied_action.sum()),
                "selected_ids": json.dumps(info["selected_security_ids"]),
                "forced_flatten": bool(daily_info["forced_flatten"]),
            })
        transition_index += 1
        done = bool(terminated or truncated)
    env.close()
    result = pd.DataFrame(records)
    metrics, daily = _daily_metrics(result)
    return result, pd.DataFrame(decisions), metrics, daily


def _evaluate_momentum(prices, bars, membership, token_ids, *, start, stop, train_end,
                       capacity, top_k, exposure, fee_bps, seed, side="long", borrow_apr=0.05,
                       min_price=0.0, max_price=float("inf"), min_dollar_adv=0.0,
                       adv_sessions=20, rule201_trigger_drop_pct=None,
                       excluded_symbols=None, rule201_open_gap_drop_pct=None,
                       short_benchmark_trend_sma=0):
    decision_start = max(0, start - 1)
    market = _make_market(
        prices, bars, membership, token_ids, train_end=train_end, start=decision_start, stop=stop,
        capacity=capacity, episode_bars=stop-decision_start, fee_bps=fee_bps, seed=seed,
        side=side, borrow_apr=borrow_apr,
        short_benchmark_trend_sma=short_benchmark_trend_sma,
        excluded_symbols=excluded_symbols,
        min_price=min_price, max_price=max_price,
        min_dollar_adv=min_dollar_adv, adv_sessions=adv_sessions,
        rule201_trigger_drop_pct=rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=rule201_open_gap_drop_pct,
    )
    env = ManagerCycleEnv(
        market, cycle_days=1, exposure=exposure, daily_gamma=0.99,
        target_selection_count=top_k,
    )
    obs, _ = env.reset(seed=seed, options={"start_index": decision_start})
    records = []
    done = False
    while not done:
        eligible = obs["trade_eligible_mask"].astype(bool)
        score = obs["stock_features"][:, 3]
        choices = np.flatnonzero(eligible)
        selection = np.zeros(capacity, dtype=bool)
        if len(choices):
            chosen = choices[np.argsort(score[choices])[-min(top_k, len(choices)):]]
            selection[chosen] = True
        obs, _, terminated, truncated, info = env.step(selection)
        records.extend(info["daily_infos"])
        done = bool(terminated or truncated)
    env.close()
    result = pd.DataFrame(records)
    metrics, daily = _daily_metrics(result)
    return result, metrics, daily


def _evaluate_random(prices, bars, membership, token_ids, *, start, stop, train_end,
                     capacity, top_k, exposure, fee_bps, seed, side="long", borrow_apr=0.05,
                     min_price=0.0, max_price=float("inf"), min_dollar_adv=0.0,
                     adv_sessions=20, rule201_trigger_drop_pct=None,
                     excluded_symbols=None, rule201_open_gap_drop_pct=None,
                     short_benchmark_trend_sma=0):
    decision_start = max(0, start - 1)
    market = _make_market(
        prices, bars, membership, token_ids, train_end=train_end, start=decision_start, stop=stop,
        capacity=capacity, episode_bars=stop-decision_start, fee_bps=fee_bps, seed=seed,
        side=side, borrow_apr=borrow_apr,
        short_benchmark_trend_sma=short_benchmark_trend_sma,
        excluded_symbols=excluded_symbols,
        min_price=min_price, max_price=max_price,
        min_dollar_adv=min_dollar_adv, adv_sessions=adv_sessions,
        rule201_trigger_drop_pct=rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=rule201_open_gap_drop_pct,
    )
    rng = np.random.default_rng(seed)
    env = ManagerCycleEnv(
        market, cycle_days=1, exposure=exposure, daily_gamma=0.99,
        target_selection_count=top_k,
    )
    obs, _ = env.reset(seed=seed, options={"start_index": decision_start})
    records = []
    done = False
    while not done:
        eligible = np.flatnonzero(obs["trade_eligible_mask"].astype(bool))
        selection = np.zeros(capacity, dtype=bool)
        count = min(top_k, len(eligible))
        if count:
            selection[rng.choice(eligible, size=count, replace=False)] = True
        obs, _, terminated, truncated, info = env.step(selection)
        records.extend(info["daily_infos"])
        done = bool(terminated or truncated)
    env.close()
    result = pd.DataFrame(records)
    metrics, daily = _daily_metrics(result)
    return result, metrics, daily


def _bootstrap_sharpe(daily_returns: pd.Series, *, block_days: int = 5,
                      replicates: int = 2000, seed: int = 7) -> dict[str, float]:
    values = daily_returns.to_numpy(dtype=np.float64)
    if len(values) < block_days * 4:
        return {"replicates": 0, "block_days": block_days, "ci_2_5": float("nan"), "ci_97_5": float("nan")}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(values) / block_days))
    starts = np.arange(max(1, len(values) - block_days + 1))
    sharpes = []
    for _ in range(replicates):
        selected = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([values[i:i + block_days] for i in selected])[:len(values)]
        sd = float(np.std(sample, ddof=1))
        sharpes.append(float(np.mean(sample) / sd * np.sqrt(252.0)) if sd > 0 else 0.0)
    low, high = np.quantile(sharpes, [0.025, 0.975])
    return {"replicates": replicates, "block_days": block_days,
            "ci_2_5": float(low), "ci_97_5": float(high)}


def _rolling_sharpe_summary(daily_returns: pd.Series, *, window: int = 63) -> dict[str, float]:
    values = daily_returns.astype(float).rolling(window).apply(
        lambda sample: float(np.mean(sample) / np.std(sample, ddof=1) * np.sqrt(252.0))
        if np.std(sample, ddof=1) > 0 else 0.0,
        raw=True,
    ).dropna()
    if values.empty:
        return {"window_sessions": window, "windows": 0, "fraction_at_or_above_target": float("nan"),
                "minimum": float("nan"), "median": float("nan")}
    return {
        "window_sessions": window,
        "windows": int(len(values)),
        "fraction_at_or_above_target": float((values >= 1.5).mean()),
        "minimum": float(values.min()),
        "median": float(values.median()),
    }


def _delayed_action(action: np.ndarray, pending: deque, lag: int,
                    signal_timestamp: str) -> tuple[np.ndarray, str | None]:
    """Return the policy action after a specified number of extra sessions."""
    action = np.asarray(action, dtype=np.int8)
    if lag == 0:
        return action, signal_timestamp
    pending.append((action.copy(), signal_timestamp))
    if len(pending) <= lag:
        return np.zeros_like(action), None
    return pending.popleft()


def _prepare_output_directory(output: Path, resume_from_epoch: int | None) -> None:
    """Create a fresh run directory or verify a requested training checkpoint exists."""
    if resume_from_epoch is not None:
        checkpoint = (
            output / "intraday_manager" / "ckpts" / "training_states"
            / f"intraday_manager_epoch_{resume_from_epoch}"
        )
        if not checkpoint.is_dir():
            raise FileNotFoundError(
                f"Cannot resume: training-state checkpoint for epoch {resume_from_epoch} "
                f"does not exist: {checkpoint}"
            )
        return
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)


def train(args):
    output = Path(args.output)
    _prepare_output_directory(output, args.resume_from_epoch)
    configure_torch_gpu_budget()
    downside_risk_aversion = float(getattr(args, "downside_risk_aversion", 0.0))
    intraday_momentum_prior_scale = float(getattr(args, "intraday_momentum_prior_scale", 0.0))
    range_reversal_prior_scale = float(getattr(args, "range_reversal_prior_scale", 0.0))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    symbol_filter_manifest = None
    requested_symbols = None
    if args.symbols_file:
        requested_symbols, symbol_filter_manifest = load_symbol_list(
            args.symbols_file, benchmark=args.benchmark
        )
    frame, source_manifest = load_intraday_bars(
        args.bars, symbols=requested_symbols, regular_hours_only=True
    )
    is_intraday_panel = _has_intraday_bars(frame)
    if (args.intraday_stop_loss_pct > 0.0
            and source_manifest.get("fetch_manifest", {}).get("interval") != "1d"):
        raise ValueError("OHLC intraday stops currently require daily bars")
    vol_adjusted_78bar_prior_scale = float(args.vol_adjusted_78bar_prior_scale)
    _validate_prior_bar_compatibility(
        momentum_prior_scale=args.momentum_prior_scale,
        vol_adjusted_78bar_prior_scale=vol_adjusted_78bar_prior_scale,
        is_intraday_panel=is_intraday_panel,
    )
    if symbol_filter_manifest is not None:
        symbol_filter_manifest["matched_symbols_in_bars"] = int(
            len(set(frame.symbol) - {args.benchmark.upper()})
        )
        source_manifest["symbol_filter"] = symbol_filter_manifest
    excluded_symbols = set()
    if args.excluded_symbols_file:
        excluded_symbols = {
            line.strip().upper().replace(".", "-")
            for line in Path(args.excluded_symbols_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        if not excluded_symbols:
            raise ValueError("The excluded-symbols file is empty")
    if (args.side == "short"
            and source_manifest.get("fetch_manifest", {}).get("interval") != "1d"):
        raise ValueError("Short-side Stockfish RL training currently requires daily OHLCV bars")
    if (downside_risk_aversion > 0.0
            and source_manifest.get("fetch_manifest", {}).get("interval") != "1d"):
        raise ValueError("Downside-risk reward shaping currently requires daily OHLCV bars")
    if (intraday_momentum_prior_scale != 0.0
            and source_manifest.get("fetch_manifest", {}).get("interval") != "1d"):
        raise ValueError("The open-to-close momentum prior requires daily OHLCV bars")
    if (args.short_benchmark_trend_sma > 0
            and source_manifest.get("fetch_manifest", {}).get("interval") != "1d"):
        raise ValueError("--short-benchmark-trend-sma requires daily OHLCV bars")
    if (range_reversal_prior_scale != 0.0
            and source_manifest.get("fetch_manifest", {}).get("interval") != "1d"):
        raise ValueError("The trailing-range reversal prior requires daily OHLCV bars")
    if range_reversal_prior_scale != 0.0 and not {"high", "low"}.issubset(frame.columns):
        raise ValueError("The trailing-range reversal prior requires daily high and low bars")
    if excluded_symbols and source_manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Static symbol exclusions require daily OHLCV bars")
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    if not symbols:
        raise ValueError("Input bars must contain stocks as well as the benchmark")
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    if len(symbols) > capacity:
        raise ValueError(f"Input contains {len(symbols)} stocks but --capacity is {capacity}")
    if args.benchmark.upper() not in set(frame.symbol):
        raise ValueError(f"Input bars must include benchmark {args.benchmark.upper()}")
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    split_action_count = 0
    split_action_sha256 = None
    if args.reverse_split_actions:
        if source_manifest.get("fetch_manifest", {}).get("interval") != "1d":
            raise ValueError("Reverse-split price correction requires daily OHLCV bars")
        split_path = Path(args.reverse_split_actions)
        split_actions = pd.read_csv(split_path, dtype={"symbol": "string"})
        split_action_count = len(split_actions)
        split_action_sha256 = hashlib.sha256(split_path.read_bytes()).hexdigest()
        split_factors = _future_split_factors(timestamps, symbols, split_actions)
        adjusted_close, _ = _split_aware_eligibility_inputs(
            panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64),
            panels["volume"].reindex(columns=symbols).to_numpy(dtype=np.float64),
            split_factors,
        )
        panels["eligibility_close"] = pd.DataFrame(
            adjusted_close, index=timestamps, columns=symbols,
        )
        source_manifest["eligibility_price_adjustment"] = {
            "method": "dated reverse-split events restore split-adjusted OHLC prices to an as-traded price proxy",
            "actions_file": str(split_path),
            "actions_sha256": split_action_sha256,
            "actions_rows": split_action_count,
            "dollar_adv_basis": "split-invariant close times split-adjusted volume",
            "limitations": "reverse-split actions only; auto-adjusted close retains dividend adjustments and the event file may be incomplete",
        }
    prices = panels["close"]
    membership = make_static_membership(symbols, timestamps[0])
    token_ids = {symbol: index + 2 for index, symbol in enumerate(symbols)}

    session_dates = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    minimum = int(args.min_history_sessions)
    if len(session_dates) < minimum and not args.allow_short_history:
        raise ValueError(
            f"Only {len(session_dates)} sessions are present; the default research gate is "
            f"{minimum}. Intraday Yahoo history is a recent-window convenience, not a "
            "multi-year validation set. Supply a longer OHLCV file or pass --allow-short-history "
            "for a smoke run."
        )
    train_days = max(1, int(len(session_dates) * args.train_fraction))
    val_days = max(1, int(len(session_dates) * args.validation_fraction))
    train_end_day = session_dates[min(train_days, len(session_dates)-1)]
    val_end_day = session_dates[min(train_days + val_days, len(session_dates)-1)]
    train_end = int(timestamps.searchsorted(train_end_day))
    val_end = int(timestamps.searchsorted(val_end_day))
    n = len(timestamps)
    if train_end < 100 or val_end <= train_end or n - val_end < 100:
        raise ValueError("Chronological split is too short for train/validation/test")
    membership_end = int(len(symbols) + 2)

    gin.clear_config()
    config = {}
    tstep = cli_utils.switch_tstep_encoder(
        config, "security_set", n_security_ids=membership_end, n_numeric=12, n_global=10,
        d_model=64, n_heads=4, n_layers=1, extra_emb_dim=16, dropout=0.0,
        d_ff=128, cross_attention=False,
    )
    use_identity = not args.disable_identity_embeddings
    config[f"{tstep.__module__}.{tstep.__name__}.use_identity"] = use_identity
    traj = cli_utils.switch_traj_encoder(config, "transformer", memory_size=128, layers=2, pos_emb="rope")
    config[f"{traj.__module__}.{traj.__name__}.attention_type"] = VanillaAttention
    for cls, params in (
        (EquivariantManagerActor, dict(n_security_ids=membership_end, n_numeric=12, n_global=10,
                                       d_model=64, n_heads=4, n_layers=1, d_ff=128,
                                       target_cardinality=float(args.top_k),
                                       selection_persistence_prior=args.selection_persistence_prior,
                                       momentum_prior_scale=args.momentum_prior_scale,
                                       vol_adjusted_78bar_prior_scale=vol_adjusted_78bar_prior_scale,
                                       return_reversal_prior_scale=args.return_reversal_prior_scale,
                                       intraday_momentum_prior_scale=intraday_momentum_prior_scale,
                                       range_reversal_prior_scale=range_reversal_prior_scale,
                                       trade_gate_initial_logit=args.trade_gate_initial_logit,
                                       use_identity=use_identity,
                                       cardinality_calibration=not args.disable_cardinality_calibration,
                                       use_trade_gate=not args.disable_trade_gate)),
        (EntitySelectionCritic, dict(n_security_ids=membership_end, n_numeric=12, n_global=10,
                                     d_model=64, n_heads=4, n_layers=1, d_ff=128,
                                     d_hidden=128, output_bins=128,
                                     use_identity=use_identity,
                                     min_return=-500.0, max_return=500.0)),
    ):
        for name, value in params.items():
            config[f"{cls.__module__}.{cls.__name__}.{name}"] = value
    agent = cli_utils.switch_agent(
        config, "entity_manager", actor_type=EquivariantManagerActor,
        critic_type=EntitySelectionCritic, pass_obs_keys_to_actor=OBS_KEYS,
        online_coeff=0.0, offline_coeff=1.0, use_multigamma=False, gamma=0.99,
        num_critics=2, num_critics_td=1,
        num_actions_for_value_in_actor_loss=2,
        num_actions_for_value_in_critic_loss=2, reward_multiplier=1.0,
    )
    exploration = cli_utils.switch_exploration(
        config, "stockfish_binary", seed=args.seed, eps_start=0.5, eps_end=0.05,
        steps_anneal=max(1, args.epochs * args.steps_per_epoch),
    )
    cli_utils.use_config(config)

    train_factories = [lambda seed=args.seed+i: MarketRLWrapper(ManagerCycleEnv(
        _make_market(prices, panels, membership, token_ids, train_end=train_end,
                     start=0, stop=train_end-1, capacity=capacity,
                     episode_bars=args.episode_bars, fee_bps=args.fee_bps, seed=seed,
                     side=args.side, borrow_apr=args.borrow_apr,
                     downside_risk_aversion=downside_risk_aversion,
                     intraday_stop_loss=args.intraday_stop_loss_pct / 100.0,
                     stop_slippage_bps=args.stop_slippage_bps,
                     short_benchmark_trend_sma=args.short_benchmark_trend_sma,
                     excluded_symbols=excluded_symbols,
                     min_price=args.min_price, max_price=args.max_price,
                     min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
                     rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
                     rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct),
        cycle_days=1, exposure=args.exposure, daily_gamma=0.99,
        target_selection_count=args.top_k), env_name="IntradayTrain")
        for i in range(args.actors)]
    val_factories = [lambda seed=args.seed+10_000+i: MarketRLWrapper(ManagerCycleEnv(
        _make_market(prices, panels, membership, token_ids, train_end=train_end,
                     start=max(0, train_end-1), stop=val_end-1, capacity=capacity,
                     episode_bars=min(args.episode_bars, val_end-train_end),
                     fee_bps=args.fee_bps, seed=seed, side=args.side,
                     downside_risk_aversion=downside_risk_aversion,
                     intraday_stop_loss=args.intraday_stop_loss_pct / 100.0,
                     stop_slippage_bps=args.stop_slippage_bps,
                     short_benchmark_trend_sma=args.short_benchmark_trend_sma,
                     excluded_symbols=excluded_symbols,
                     borrow_apr=args.borrow_apr, min_price=args.min_price,
                     max_price=args.max_price, min_dollar_adv=args.min_dollar_adv,
                     adv_sessions=args.adv_sessions,
                     rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
                     rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct),
        cycle_days=1, exposure=args.exposure, daily_gamma=0.99,
        target_selection_count=args.top_k), env_name="IntradayValidation")
        for i in range(args.actors)]
    experiment = rl.Experiment(
        run_name="intraday_manager", ckpt_base_dir=str(output),
        max_seq_len=min(args.max_seq_len, args.episode_bars), traj_save_len=args.episode_bars,
        dataset=DiskTrajDataset(
            str(output), "intraday_manager",
            dset_max_size=args.replay_max_trajectories, dset_min_size=0,
        ),
        tstep_encoder_type=tstep, traj_encoder_type=traj, agent_type=agent,
        make_train_env=train_factories, make_val_env=val_factories,
        parallel_actors=args.actors, env_mode="sync", exploration_wrapper_type=exploration,
        sample_actions_train=True, sample_actions_val=False, log_to_wandb=False,
        epochs=args.epochs, train_timesteps_per_epoch=args.steps_per_epoch,
        train_batches_per_epoch=args.batches_per_epoch, batch_size=args.batch_size, dloader_workers=0,
        val_interval=max(1, args.epochs // 5), ckpt_interval=max(1, args.epochs // 5),
        log_interval=100, val_timesteps_per_epoch=min(args.episode_bars, val_end-train_end),
        mixed_precision="no", verbose=False,
    )
    experiment.start()
    if args.eval_checkpoint:
        checkpoint = Path(args.eval_checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Evaluation checkpoint does not exist: {checkpoint}")
        experiment.policy.load_state_dict(
            torch.load(checkpoint, map_location=experiment.DEVICE, weights_only=True)
        )
    else:
        if args.resume_from_epoch is not None:
            # Training-state checkpoints are written at the end of their named
            # epoch. Resume at the following epoch so a recovered run does not
            # repeat the update that was already checkpointed.
            experiment.load_checkpoint(args.resume_from_epoch, resume_training_state=True)
            experiment.epoch += 1
        experiment.learn()
    model = experiment.accelerator.unwrap_model(experiment.policy)
    model.eval()

    # Select a saved policy using the contiguous validation block only. The
    # test block is evaluated once after this decision and never ranks weights.
    weight_dir = output / "intraday_manager" / "ckpts" / "policy_weights"
    if args.eval_checkpoint:
        checkpoint_paths = [Path(args.eval_checkpoint)]
    else:
        checkpoint_paths = sorted(
            weight_dir.glob("policy_epoch_*.pt"),
            key=lambda path: int(path.stem.rsplit("_", 1)[1]),
        )
        latest_path = output / "intraday_manager" / "ckpts" / "latest" / "policy.pt"
        if latest_path.exists():
            checkpoint_paths.append(latest_path)
    if not checkpoint_paths:
        checkpoint_paths = [None]
    validation_scores = []
    validation_checkpoint_returns = []
    selected_path = None
    for candidate in checkpoint_paths:
        if candidate is not None:
            state = torch.load(candidate, map_location=experiment.DEVICE, weights_only=True)
            model.load_state_dict(state)
            model.eval()
        _, _, candidate_metrics, candidate_daily = _evaluate_policy(
            model, experiment.DEVICE, prices, panels, membership, token_ids,
            start=train_end, stop=val_end-1, train_end=train_end, capacity=capacity,
            top_k=args.top_k, exposure=args.exposure, fee_bps=args.fee_bps, seed=args.seed+20_000,
            side=args.side, borrow_apr=args.borrow_apr,
            downside_risk_aversion=downside_risk_aversion,
            intraday_stop_loss=args.intraday_stop_loss_pct / 100.0,
            stop_slippage_bps=args.stop_slippage_bps,
            short_benchmark_trend_sma=args.short_benchmark_trend_sma,
            excluded_symbols=excluded_symbols,
            signal_lag_sessions=args.signal_lag_sessions,
            selection_probability_threshold=args.selection_probability_threshold,
            min_price=args.min_price, max_price=args.max_price,
            min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
            rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
            rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
        )
        validation_scores.append({
            "checkpoint": str(candidate) if candidate is not None else "final_in_memory_policy",
            "validation_sharpe": candidate_metrics["sharpe"],
            "validation_total_return_pct": candidate_metrics["total_return_pct"],
            "validation_max_drawdown_pct": candidate_metrics["max_drawdown_pct"],
        })
        checkpoint_name = (
            str(candidate) if candidate is not None else "final_in_memory_policy"
        )
        validation_checkpoint_returns.extend({
            "checkpoint": checkpoint_name,
            "session": pd.Timestamp(session),
            "daily_return": float(daily_return),
        } for session, daily_return in zip(
            candidate_daily.index, candidate_daily.daily_return.to_numpy(dtype=np.float64),
        ))
    best_row = max(validation_scores, key=lambda row: (
        row["validation_sharpe"], row["validation_max_drawdown_pct"],
        row["validation_total_return_pct"],
    ))
    selected_path = None if best_row["checkpoint"] == "final_in_memory_policy" else Path(best_row["checkpoint"])
    if selected_path is not None:
        model.load_state_dict(torch.load(selected_path, map_location=experiment.DEVICE, weights_only=True))
        model.eval()
    pd.DataFrame(validation_scores).to_csv(output / "validation_checkpoint_scores.csv", index=False)
    checkpoint_returns_path = output / "validation_checkpoint_daily_returns.csv"
    checkpoint_returns_frame = pd.DataFrame(validation_checkpoint_returns)
    checkpoint_returns_frame.to_csv(checkpoint_returns_path, index=False)

    if args.validation_only:
        # Preserve the exact daily series used to rank the chosen checkpoint so
        # that the screen can be audited with dependence-aware diagnostics.
        # Re-run the single selected checkpoint on validation only; this never
        # reads or evaluates the later test block.
        selected_raw, selected_decisions, _, selected_daily = _evaluate_policy(
            model, experiment.DEVICE, prices, panels, membership, token_ids,
            start=train_end, stop=val_end-1, train_end=train_end, capacity=capacity,
            top_k=args.top_k, exposure=args.exposure, fee_bps=args.fee_bps, seed=args.seed+20_000,
            side=args.side, borrow_apr=args.borrow_apr,
            downside_risk_aversion=downside_risk_aversion,
            intraday_stop_loss=args.intraday_stop_loss_pct / 100.0,
            stop_slippage_bps=args.stop_slippage_bps,
            short_benchmark_trend_sma=args.short_benchmark_trend_sma,
            excluded_symbols=excluded_symbols,
            signal_lag_sessions=args.signal_lag_sessions,
            selection_probability_threshold=args.selection_probability_threshold,
            min_price=args.min_price, max_price=args.max_price,
            min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
            rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
            rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
        )
        daily_path = output / "validation_selected_daily_returns.csv"
        selected_daily.reset_index().to_csv(daily_path, index=False)
        selected_raw.to_csv(
            output / "validation_selected_intraday_actions.csv.gz",
            index=False, compression="gzip",
        )
        selected_decisions.to_csv(output / "validation_selected_decisions.csv", index=False)
        from stockfish_homonym.train.strategy_evidence import analyze_return_stream

        statistical_evidence = analyze_return_stream(
            selected_daily.daily_return.to_numpy(dtype=np.float64),
            replicates=5_000, bootstrap_seed=args.seed + 20_001,
            sharpe_threshold=1.5, block_days=(1, 5, 20),
        )
        statistical_evidence["rolling_63_session_sharpe"] = _rolling_sharpe_summary(
            selected_daily.daily_return
        )
        checkpoint_streams = [
            group.daily_return.to_numpy(dtype=np.float64)
            for _, group in checkpoint_returns_frame.groupby("checkpoint", sort=False)
        ]
        checkpoint_search_evidence = _selection_adjusted_bootstrap_pvalue(
            np.stack(checkpoint_streams),
            replicates=args.validation_bootstrap_replicates,
            block_days=5, seed=args.seed + 20_002,
        )
        validation_lower = float(
            statistical_evidence["block_bootstrap"]["5"]["sharpe_ci95"][0]
        )
        gate_failures = []
        if float(best_row["validation_sharpe"]) < 1.5:
            gate_failures.append("selected validation Sharpe is below 1.5")
        if validation_lower < 0.0:
            gate_failures.append("selected five-session bootstrap lower bound is below 0")
        if float(checkpoint_search_evidence["p_value"]) > 0.05:
            gate_failures.append("checkpoint-search adjusted p-value is above 0.05")
        (output / "validation_selected_statistical_evidence.json").write_text(
            json.dumps(statistical_evidence, indent=2, default=str) + "\n"
        )
        selected_counts = selected_decisions.selected_count.to_numpy(dtype=np.int64)
        count_values, count_frequencies = np.unique(selected_counts, return_counts=True)
        stop_triggered_count = int(sum(
            len(json.loads(value))
            for value in selected_raw.get(
                "stop_triggered_security_ids_json", pd.Series(dtype=str)
            ).fillna("[]")
        ))
        metrics = {
            "protocol": "validation-only checkpoint replay; no test interval evaluated",
            "selected_validation_checkpoint": str(selected_path) if selected_path is not None else "final_in_memory_policy",
            "selected_validation_checkpoint_sha256": (
                hashlib.sha256(selected_path.read_bytes()).hexdigest()
                if selected_path is not None else None
            ),
            "validation_selected_daily_returns_sha256": hashlib.sha256(
                daily_path.read_bytes()
            ).hexdigest(),
            "validation_checkpoint_daily_returns_file": str(checkpoint_returns_path),
            "validation_checkpoint_daily_returns_sha256": hashlib.sha256(
                checkpoint_returns_path.read_bytes()
            ).hexdigest(),
            "selected_validation_metrics": best_row,
            "selection_persistence_prior": args.selection_persistence_prior,
            "momentum_prior_scale": args.momentum_prior_scale,
            "vol_adjusted_78bar_prior_scale": vol_adjusted_78bar_prior_scale,
            "return_reversal_prior_scale": args.return_reversal_prior_scale,
            "intraday_momentum_prior_scale": intraday_momentum_prior_scale,
            "range_reversal_prior_scale": range_reversal_prior_scale,
            "excluded_symbols_file": args.excluded_symbols_file,
            "excluded_symbol_count": len(excluded_symbols.intersection(symbols)),
            "reverse_split_actions_file": args.reverse_split_actions,
            "reverse_split_actions_count": split_action_count,
            "reverse_split_actions_sha256": split_action_sha256,
            "signal_lag_sessions": args.signal_lag_sessions,
            "selection_probability_threshold": args.selection_probability_threshold,
            "cardinality_calibration": not args.disable_cardinality_calibration,
            "use_trade_gate": not args.disable_trade_gate,
            "trade_gate_initial_logit": args.trade_gate_initial_logit,
            "use_identity_embeddings": use_identity,
            "all_in_turnover_cost_bps": args.fee_bps,
            "risk_limits": {
                "starting_capital_usd": DEFAULT_STARTING_CAPITAL_USD,
                "daily_gross_entry_cap_usd": DEFAULT_DAILY_GROSS_ENTRY_CAP_USD,
                "maximum_gross_leverage": MAX_GROSS_LEVERAGE,
            },
            "side": args.side,
            "borrow_apr": args.borrow_apr,
            "downside_risk_aversion": downside_risk_aversion,
            "short_benchmark_trend_sma": args.short_benchmark_trend_sma,
            "intraday_stop_loss_pct": args.intraday_stop_loss_pct,
            "stop_slippage_bps": args.stop_slippage_bps,
            "rule201_trigger_drop_pct": args.rule201_trigger_drop_pct,
            "rule201_open_gap_drop_pct": args.rule201_open_gap_drop_pct,
            "rule201_trigger_proxy_disabled": bool(args.disable_rule201_trigger_proxy),
            "train_fraction": args.train_fraction,
            "validation_fraction": args.validation_fraction,
            "train_end": str(train_end_day),
            "validation_end": str(val_end_day),
            "seed": args.seed,
            "validation_daily_returns_file": str(daily_path),
            "validation_statistical_evidence": statistical_evidence,
            "checkpoint_search_adjusted_bootstrap": checkpoint_search_evidence,
            "validation_gate": {
                "minimum_sharpe": 1.5,
                "minimum_five_session_bootstrap_lower": 0.0,
                "maximum_checkpoint_search_adjusted_p": 0.05,
                "status": "passed" if not gate_failures else "rejected_before_test",
                "failures": gate_failures,
            },
            "validation_action_summary": {
                "manager_decisions": int(len(selected_counts)),
                "no_trade_decisions": int(np.count_nonzero(selected_counts == 0)),
                "no_trade_decision_fraction": float(np.mean(selected_counts == 0)),
                "mean_selected_names_per_decision": float(np.mean(selected_counts)),
                "stopped_position_count": stop_triggered_count,
                "selected_count_histogram": {
                    str(int(count)): int(frequency)
                    for count, frequency in zip(count_values, count_frequencies)
                },
            },
            "data_manifest": source_manifest,
        }
        (output / "validation_only_metrics.json").write_text(
            json.dumps(metrics, indent=2, default=str) + "\n"
        )
        (output / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
        if hasattr(experiment.accelerator, "end_training"):
            experiment.accelerator.end_training()
        print(json.dumps(metrics, indent=2, default=str))
        return metrics

    test_raw, selections, policy_metrics, policy_daily = _evaluate_policy(
        model, experiment.DEVICE, prices, panels, membership, token_ids,
        start=val_end, stop=n-1, train_end=train_end, capacity=capacity,
        top_k=args.top_k, exposure=args.exposure, fee_bps=args.fee_bps, seed=args.seed+30_000,
        side=args.side, borrow_apr=args.borrow_apr,
        downside_risk_aversion=downside_risk_aversion,
        intraday_stop_loss=args.intraday_stop_loss_pct / 100.0,
        stop_slippage_bps=args.stop_slippage_bps,
        short_benchmark_trend_sma=args.short_benchmark_trend_sma,
        signal_lag_sessions=args.signal_lag_sessions,
        selection_probability_threshold=args.selection_probability_threshold,
        min_price=args.min_price, max_price=args.max_price,
        min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
        rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
        excluded_symbols=excluded_symbols,
    )
    momentum_raw, momentum_metrics, momentum_daily = _evaluate_momentum(
        prices, panels, membership, token_ids, start=val_end, stop=n-1,
        train_end=train_end, capacity=capacity, top_k=args.top_k,
        exposure=args.exposure, fee_bps=args.fee_bps, seed=args.seed+40_000,
        side=args.side, borrow_apr=args.borrow_apr,
        min_price=args.min_price, max_price=args.max_price,
        min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
        rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
        excluded_symbols=excluded_symbols,
        short_benchmark_trend_sma=args.short_benchmark_trend_sma,
    )
    equal_raw, equal_metrics, equal_daily = _evaluate_momentum(
        prices, panels, membership, token_ids, start=val_end, stop=n-1,
        train_end=train_end, capacity=capacity, top_k=len(symbols),
        exposure=args.exposure, fee_bps=args.fee_bps, seed=args.seed+50_000,
        side=args.side, borrow_apr=args.borrow_apr,
        min_price=args.min_price, max_price=args.max_price,
        min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
        rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
        excluded_symbols=excluded_symbols,
        short_benchmark_trend_sma=args.short_benchmark_trend_sma,
    )
    random_raw, random_metrics, random_daily = _evaluate_random(
        prices, panels, membership, token_ids, start=val_end, stop=n-1,
        train_end=train_end, capacity=capacity, top_k=args.top_k,
        exposure=args.exposure, fee_bps=args.fee_bps, seed=args.seed+60_000,
        side=args.side, borrow_apr=args.borrow_apr,
        min_price=args.min_price, max_price=args.max_price,
        min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
        rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
        rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
        excluded_symbols=excluded_symbols,
    )
    fee_sensitivity = {str(args.fee_bps): policy_metrics}
    for fee in sorted({5.0, 10.0, 25.0} - {float(args.fee_bps)}):
        _, _, fee_metrics_for_run, _ = _evaluate_policy(
            model, experiment.DEVICE, prices, panels, membership, token_ids,
            start=val_end, stop=n-1, train_end=train_end, capacity=capacity,
            top_k=args.top_k, exposure=args.exposure, fee_bps=fee, seed=args.seed+30_000,
            side=args.side, borrow_apr=args.borrow_apr,
            downside_risk_aversion=downside_risk_aversion,
            intraday_stop_loss=args.intraday_stop_loss_pct / 100.0,
            stop_slippage_bps=args.stop_slippage_bps,
            signal_lag_sessions=args.signal_lag_sessions,
            selection_probability_threshold=args.selection_probability_threshold,
            min_price=args.min_price, max_price=args.max_price,
            min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
            rule201_trigger_drop_pct=args.rule201_trigger_drop_pct,
            rule201_open_gap_drop_pct=args.rule201_open_gap_drop_pct,
            excluded_symbols=excluded_symbols,
        )
        fee_sensitivity[str(fee)] = fee_metrics_for_run
    test_raw.to_csv(output / "test_intraday_actions.csv.gz", index=False, compression="gzip")
    momentum_raw.to_csv(
        output / "test_momentum_actions.csv.gz", index=False, compression="gzip",
    )
    selections.to_csv(output / "test_manager_selections.csv", index=False)
    policy_daily.to_csv(output / "test_daily_policy.csv")
    momentum_daily.to_csv(output / "test_daily_momentum.csv")
    equal_daily.to_csv(output / "test_daily_equal_weight.csv")
    random_daily.to_csv(output / "test_daily_random_topk.csv")
    frequencies = Counter()
    for serialized in selections.selected_ids:
        frequencies.update(json.loads(serialized))
    pd.DataFrame([{"symbol": symbol, "selected_bars": count,
                   "selection_frequency": count / max(1, len(selections))}
                  for symbol, count in frequencies.most_common()]).to_csv(
                      output / "test_selection_frequency.csv", index=False)
    metrics = {
        "protocol": (
            f"daily close signal; {args.side} next-session open-to-close; no overnight equity; "
            f"{args.borrow_apr:.2%} annual borrow; chronological "
            f"{args.train_fraction:.0%}/{args.validation_fraction:.0%}/"
            f"{1.0-args.train_fraction-args.validation_fraction:.0%}"
            if source_manifest.get("fetch_manifest", {}).get("interval") == "1d" else
            "completed intraday-bar signal; prior holdings close-to-next-open; rebalance at next open; mark to next close; session-flat; chronological 60/20/20"
        ),
        "policy": policy_metrics,
        "selected_validation_checkpoint": str(selected_path) if selected_path is not None else "final_in_memory_policy",
        "evaluation_checkpoint": str(args.eval_checkpoint) if args.eval_checkpoint else None,
        "selected_validation_metrics": best_row,
        "momentum_topk": momentum_metrics,
        "momentum_signal": (
            "60-session close momentum" if source_manifest.get("fetch_manifest", {}).get("interval") == "1d"
            else "78-bar intraday momentum"
        ),
        "equal_weight_75pct": equal_metrics,
        "random_topk": random_metrics,
        "fee_sensitivity": fee_sensitivity,
        "policy_sharpe_block_bootstrap_5session": _bootstrap_sharpe(policy_daily.daily_return),
        "momentum_sharpe_block_bootstrap_5session": _bootstrap_sharpe(momentum_daily.daily_return),
        "policy_63session_rolling_sharpe": _rolling_sharpe_summary(policy_daily.daily_return),
        "forced_flatten_bars": int(test_raw.forced_flatten.astype(bool).sum()),
        "unfilled_forced_flatten_orders": int(sum(
            len(json.loads(row)) for row in test_raw.loc[
                test_raw.forced_flatten.astype(bool), "missing_price_liquidations_json"
            ]
        )),
        "symbols": symbols,
        "symbol_count": len(symbols), "capacity": capacity,
        "sessions": len(session_dates), "train_end": str(train_end_day),
        "validation_end": str(val_end_day), "test_start": str(session_dates[min(train_days+val_days, len(session_dates)-1)]),
        "test_end": str(session_dates[-1]), "epochs": int(args.epochs),
        "optimizer_updates": (None if args.eval_checkpoint else int(experiment.grad_update_counter)),
        "selected_top_k": args.top_k,
        "exposure": args.exposure, "all_in_turnover_cost_bps": args.fee_bps,
        "side": args.side, "borrow_apr": args.borrow_apr,
        "downside_risk_aversion": downside_risk_aversion,
        "short_benchmark_trend_sma": args.short_benchmark_trend_sma,
        "intraday_stop_loss_pct": args.intraday_stop_loss_pct,
        "stop_slippage_bps": args.stop_slippage_bps,
        "selection_probability_threshold": args.selection_probability_threshold,
        "cardinality_calibration": not args.disable_cardinality_calibration,
        "use_trade_gate": not args.disable_trade_gate,
        "trade_gate_initial_logit": args.trade_gate_initial_logit,
        "rule201_trigger_drop_pct": args.rule201_trigger_drop_pct,
        "rule201_open_gap_drop_pct": args.rule201_open_gap_drop_pct,
        "rule201_trigger_proxy_disabled": bool(args.disable_rule201_trigger_proxy),
        "liquidity_screen": {
            "min_price": args.min_price, "max_price": args.max_price,
            "min_dollar_adv": args.min_dollar_adv, "adv_sessions": args.adv_sessions,
        },
        "selection_persistence_prior": args.selection_persistence_prior,
        "momentum_prior_scale": args.momentum_prior_scale,
        "vol_adjusted_78bar_prior_scale": vol_adjusted_78bar_prior_scale,
        "return_reversal_prior_scale": args.return_reversal_prior_scale,
        "intraday_momentum_prior_scale": intraday_momentum_prior_scale,
        "range_reversal_prior_scale": range_reversal_prior_scale,
        "excluded_symbols_file": args.excluded_symbols_file,
        "excluded_symbol_count": len(excluded_symbols.intersection(symbols)),
        "reverse_split_actions_file": args.reverse_split_actions,
        "reverse_split_actions_count": split_action_count,
        "reverse_split_actions_sha256": split_action_sha256,
        "signal_lag_sessions": args.signal_lag_sessions,
        "use_identity_embeddings": use_identity,
        "seed": args.seed, "selection_decoder": "top-k projection of learned Bernoulli probabilities",
        "train_fraction": args.train_fraction,
        "validation_fraction": args.validation_fraction,
        "data_manifest": source_manifest,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
    (output / "run_config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    torch.save(model.state_dict(), output / "policy.pt")
    if hasattr(experiment.accelerator, "end_training"):
        experiment.accelerator.end_training()
    print(json.dumps(metrics, indent=2, default=str))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True, help="Long-form OHLCV CSV")
    parser.add_argument("--symbols-file",
                        help="Optional one-ticker-per-line roster; the benchmark is added automatically")
    parser.add_argument("--output", default="results/intraday_manager")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capacity", type=int, default=0,
                        help="Fixed set capacity; default auto-sizes to the universe with a 768-slot floor")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--fee-bps", type=float, default=5.0,
                        help="All-in proportional cost per dollar of one-way traded notional")
    parser.add_argument("--side", choices=("long", "short"), default="long",
                        help="Select a long or short basket for each next-session intraday trade")
    parser.add_argument("--borrow-apr", type=float, default=0.05,
                        help="Annual borrow charge applied to short gross exposure per session")
    parser.add_argument("--downside-risk-aversion", type=float, default=0.0,
                        help="Penalty per squared negative daily return in the training reward; 0 keeps log-growth reward")
    parser.add_argument("--short-benchmark-trend-sma", type=int, default=0,
                        help="For daily short runs, block new positions unless the benchmark close is below its causal N-session SMA; 0 disables")
    parser.add_argument("--intraday-stop-loss-pct", type=float, default=0.0,
                        help="OHLC stop distance from the session open, as a percent; short positions trigger on the session high")
    parser.add_argument("--stop-slippage-bps", type=float, default=10.0,
                        help="Adverse fill slippage applied after an OHLC stop is triggered")
    parser.add_argument("--rule201-trigger-drop-pct", type=float, default=None,
                        help="For daily short runs, block a name after its prior-session low is this percent below the preceding close; OHLC proxy only")
    parser.add_argument("--rule201-open-gap-drop-pct", type=float, default=None,
                        help="For daily short runs, conservatively skip a selected name if its next-session open is this percent below the prior close; OHLC sensitivity proxy")
    parser.add_argument("--disable-rule201-trigger-proxy", action="store_true",
                        help="Explicitly disable the default 10%% daily-OHLC Rule 201 proxy for a short-side counterfactual")
    parser.add_argument("--min-price", type=float, default=0.0)
    parser.add_argument("--max-price", type=float, default=float("inf"))
    parser.add_argument("--min-dollar-adv", type=float, default=0.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--train-fraction", type=float, default=0.60,
                        help="Chronological fraction of sessions used for policy training")
    parser.add_argument("--validation-fraction", type=float, default=0.20,
                        help="Chronological fraction used to choose the checkpoint")
    parser.add_argument("--min-history-sessions", type=int, default=750)
    parser.add_argument("--allow-short-history", action="store_true")
    parser.add_argument("--eval-checkpoint",
                        help="Evaluate an existing policy checkpoint without optimizer updates")
    parser.add_argument("--resume-from-epoch", type=int, default=None,
                        help="Resume optimizer and policy state from an existing training-state checkpoint epoch")
    parser.add_argument("--selection-persistence-prior", type=float, default=0.0,
                        help="Logit bonus for names selected on the prior bar")
    parser.add_argument("--momentum-prior-scale", type=float, default=0.0,
                        help="Scale causal normalized daily 120-session momentum in manager logits")
    parser.add_argument("--vol-adjusted-78bar-prior-scale", type=float, default=0.0,
                        help="Hourly-only scaled prior from normalized 78-bar momentum minus half normalized 78-bar volatility")
    parser.add_argument("--return-reversal-prior-scale", type=float, default=0.0,
                        help="Bias manager logits toward names with low causal one-session close returns")
    parser.add_argument("--intraday-momentum-prior-scale", type=float, default=0.0,
                        help="Bias manager logits by causal 20-session mean open-to-close return; daily OHLCV only")
    parser.add_argument("--range-reversal-prior-scale", type=float, default=0.0,
                        help="Bias manager logits by causal trailing mean daily high-low range; daily OHLCV only")
    parser.add_argument("--excluded-symbols-file",
                        help="Optional static symbol denylist for a sensitivity replay")
    parser.add_argument("--reverse-split-actions",
                        help="Dated reverse-split CSV (symbol,date,split_ratio) used to reconstruct historical as-traded prices for eligibility")
    parser.add_argument("--signal-lag-sessions", "--signal-lag-steps",
                        dest="signal_lag_sessions", type=int, default=0,
                        help="Extra manager decisions between signal and next-open execution (one bar for intraday data, one session for daily data)")
    parser.add_argument("--selection-probability-threshold", type=float, default=0.0,
                        help="Optional per-name probability floor; the learned global trade gate controls basket size")
    parser.add_argument("--disable-cardinality-calibration", action="store_true",
                        help="Let the actor learn a variable expected number of positions instead of targeting top-k")
    parser.add_argument("--disable-trade-gate", action="store_true",
                        help="Disable the learned global trade-or-cash gate for a compatibility or ablation run")
    parser.add_argument("--trade-gate-initial-logit", type=float, default=2.0,
                        help="Initial logit for the learned global trade-or-cash gate")
    parser.add_argument("--disable-identity-embeddings", action="store_true",
                        help="Use only causal features and cross-sectional context; suppress learned security-ID effects")
    parser.add_argument("--validation-only", action="store_true",
                        help="Evaluate checkpoints on validation and return before touching test data")
    parser.add_argument("--validation-bootstrap-replicates", type=int, default=2000,
                        help="Joint five-session bootstrap repetitions across saved validation checkpoints")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--actors", type=int, default=2)
    parser.add_argument("--steps-per-epoch", type=int, default=256)
    parser.add_argument("--batches-per-epoch", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Stockfish RL replay batch size; lower it for wide stock universes with limited VRAM")
    parser.add_argument("--max-seq-len", type=int, default=128,
                        help="Maximum replay sequence length; lower it to reduce activation memory")
    parser.add_argument("--episode-bars", type=int, default=780)
    parser.add_argument("--replay-max-trajectories", type=int, default=1000,
                        help="Maximum finished trajectories retained in the on-disk FIFO replay buffer")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if (args.capacity < 0 or args.top_k < 1 or args.actors < 1 or args.batch_size < 1
            or args.max_seq_len < 1
            or args.replay_max_trajectories < 1 or args.signal_lag_sessions < 0
            or args.validation_bootstrap_replicates < 100
            or (args.resume_from_epoch is not None and args.resume_from_epoch < 0)):
        parser.error("capacity, bootstrap repetitions, top-k, actors, batch-size, max-seq-len, replay size, and signal lag must be valid")
    if args.eval_checkpoint and args.resume_from_epoch is not None:
        parser.error("--eval-checkpoint and --resume-from-epoch cannot be used together")
    if (not 0 <= args.exposure <= 1 or args.fee_bps < 0 or args.borrow_apr < 0
            or args.min_price < 0 or args.max_price < args.min_price
            or args.min_dollar_adv < 0 or args.adv_sessions < 1
            or not 0 < args.train_fraction < 1 or not 0 < args.validation_fraction < 1
            or args.train_fraction + args.validation_fraction >= 1):
        parser.error("exposure/costs and chronological train/validation fractions are invalid")
    if not np.isfinite(args.selection_persistence_prior):
        parser.error("selection-persistence-prior must be finite")
    if not np.isfinite(args.momentum_prior_scale):
        parser.error("momentum-prior-scale must be finite")
    if not np.isfinite(args.vol_adjusted_78bar_prior_scale):
        parser.error("vol-adjusted-78bar-prior-scale must be finite")
    if not np.isfinite(args.return_reversal_prior_scale):
        parser.error("return-reversal-prior-scale must be finite")
    if not np.isfinite(args.intraday_momentum_prior_scale):
        parser.error("intraday-momentum-prior-scale must be finite")
    if not np.isfinite(args.range_reversal_prior_scale):
        parser.error("range-reversal-prior-scale must be finite")
    if (not np.isfinite(args.selection_probability_threshold)
            or not 0.0 <= args.selection_probability_threshold <= 1.0):
        parser.error("selection-probability-threshold must be in [0, 1]")
    if not np.isfinite(args.downside_risk_aversion) or args.downside_risk_aversion < 0:
        parser.error("downside-risk-aversion must be finite and non-negative")
    if args.short_benchmark_trend_sma < 0:
        parser.error("short-benchmark-trend-sma must be non-negative")
    if args.short_benchmark_trend_sma and args.side != "short":
        parser.error("short-benchmark-trend-sma is only valid with --side short")
    if not np.isfinite(args.intraday_stop_loss_pct) or not 0.0 <= args.intraday_stop_loss_pct < 100.0:
        parser.error("intraday-stop-loss-pct must be finite and in [0, 100)")
    if (not np.isfinite(args.stop_slippage_bps)
            or not 0.0 <= args.stop_slippage_bps < 10_000.0):
        parser.error("stop-slippage-bps must be finite and in [0, 10000)")
    if not np.isfinite(args.trade_gate_initial_logit):
        parser.error("trade-gate-initial-logit must be finite")
    if args.disable_rule201_trigger_proxy and args.rule201_trigger_drop_pct is not None:
        parser.error("--disable-rule201-trigger-proxy cannot be combined with --rule201-trigger-drop-pct")
    if args.side == "short" and not args.disable_rule201_trigger_proxy:
        if args.rule201_trigger_drop_pct is None:
            args.rule201_trigger_drop_pct = 10.0
        elif not 0.0 < args.rule201_trigger_drop_pct < 100.0:
            parser.error("Rule 201 trigger drop percentage must be between 0 and 100")
    elif args.rule201_trigger_drop_pct is not None:
        parser.error("--rule201-trigger-drop-pct requires --side short")
    elif args.disable_rule201_trigger_proxy and args.side != "short":
        parser.error("--disable-rule201-trigger-proxy requires --side short")
    if args.rule201_open_gap_drop_pct is not None:
        if args.side != "short":
            parser.error("--rule201-open-gap-drop-pct requires --side short")
        if not 0.0 < args.rule201_open_gap_drop_pct < 100.0:
            parser.error("Rule 201 open-gap drop percentage must be between 0 and 100")
    train(args)


if __name__ == "__main__":
    main()

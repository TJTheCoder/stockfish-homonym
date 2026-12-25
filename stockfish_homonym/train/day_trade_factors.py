"""Compare simple open-to-close selection rules on the validation block only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.hierarchy import ManagerCycleEnv
from stockfish_homonym.env.intraday_env import make_static_membership
from stockfish_homonym.train.intraday_manager import _bootstrap_sharpe, _rolling_sharpe_summary


def _factor_scores(features: np.ndarray) -> dict[str, np.ndarray]:
    f = features
    return {
        "close_return_1": f[:, 0],
        "close_momentum_5": f[:, 1],
        "close_momentum_20": f[:, 2],
        "close_momentum_60": f[:, 3],
        "close_momentum_120": f[:, 4],
        "intraday_momentum_20": f[:, 8],
        "overnight_gap": f[:, 9],
        "dollar_volume_surge": f[:, 7],
        "momentum20_minus_vol20": f[:, 2] - 0.5 * f[:, 5],
        "momentum60_minus_vol60": f[:, 3] - 0.5 * f[:, 6],
        "momentum20_60_blend": 0.5 * f[:, 2] + 0.5 * f[:, 3],
        "momentum20_plus_intraday": 0.7 * f[:, 2] + 0.3 * f[:, 8],
        "momentum20_minus_intraday": 0.7 * f[:, 2] - 0.3 * f[:, 8],
    }


def _liquidity_mask(panels: dict[str, pd.DataFrame], symbols: list[str],
                    min_price: float, min_dollar_adv: float,
                    adv_sessions: int) -> np.ndarray:
    close = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    if min_price <= 0 and min_dollar_adv <= 0:
        return np.ones_like(close, dtype=bool)
    volume = panels["volume"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    dollar_volume = close * volume
    adv = pd.DataFrame(dollar_volume).rolling(
        adv_sessions, min_periods=adv_sessions
    ).mean().to_numpy(dtype=np.float64)
    return (np.isfinite(close) & (close >= min_price)
            & np.isfinite(adv) & (adv >= min_dollar_adv))


def _evaluate(market, *, start: int, top_k: int, exposure: float, fee_bps: float,
              factor: str, side: int, gate_window: int | None, spy_close: pd.Series,
              liquidity: np.ndarray, min_price: float, min_dollar_adv: float,
              adv_sessions: int, capacity: int, seed: int) -> tuple[dict, pd.DataFrame]:
    env = ManagerCycleEnv(market, cycle_days=1, exposure=exposure, daily_gamma=0.99)
    obs, _ = env.reset(seed=seed, options={"start_index": start})
    gate_mean = spy_close.rolling(gate_window, min_periods=gate_window).mean() if gate_window else None
    rows = []
    done = False
    while not done:
        market_index = market._index
        allowed = True
        if gate_window:
            current_date = market.dates[market_index]
            value = float(spy_close.loc[current_date])
            average = float(gate_mean.loc[current_date])
            allowed = np.isfinite(value) and np.isfinite(average) and value > average
        selected = np.zeros(capacity, dtype=bool)
        if allowed:
            slots = market._ordered_slots(market_index)
            liquid_slots = np.asarray([
                bool(symbol) and bool(liquidity[market_index, market._active_columns[symbol]])
                for symbol in slots
            ], dtype=bool)
            eligible = np.flatnonzero(obs["trade_eligible_mask"].astype(bool) & liquid_slots)
            scores = _factor_scores(obs["stock_features"])[factor] * int(side)
            if len(eligible):
                chosen = eligible[np.argsort(scores[eligible])[-min(top_k, len(eligible)):]]
                selected[chosen] = True
        obs, _, terminated, truncated, info = env.step(selected)
        rows.extend(info["daily_infos"])
        done = bool(terminated or truncated)
    env.close()

    daily = pd.DataFrame(rows)
    daily["equity"] = (1.0 + daily["daily_return"]).cumprod()
    daily["drawdown"] = daily["equity"] / daily["equity"].cummax().clip(lower=1.0) - 1.0
    metrics = performance_metrics(daily)
    metrics.update({"factor": factor, "side": "long" if side > 0 else "reversal",
                    "gate_sma_sessions": int(gate_window or 0), "top_k": int(top_k),
                    "exposure": float(exposure), "fee_bps_per_side": float(fee_bps),
                    "min_price": float(min_price), "min_dollar_adv": float(min_dollar_adv),
                    "adv_sessions": int(adv_sessions),
                    "start": str(daily.fill_timestamp.iloc[0]),
                    "end": str(daily.fill_timestamp.iloc[-1])})
    return metrics, daily


def _evaluate_vectorized(market, panels, symbols, liquidity, *, start: int, stop: int,
                         top_k: int, exposure: float, fee_bps: float, factor: str,
                         side: int, gate_window: int | None,
                         spy_close: pd.Series, min_price: float,
                         min_dollar_adv: float, adv_sessions: int) -> tuple[dict, pd.DataFrame]:
    """Fast exact accounting for session-flat daily candidates.

    The day-trade environment holds no positions overnight. This computes the
    same equal-weight open-to-close sleeve and entry/exit fee math in arrays;
    the validation winner is then checked again through the environment.
    """
    decision = np.arange(start, stop, dtype=np.int64)
    features = market._stock_market_features
    eligible = market._eligible & liquidity
    flat_scores = _factor_scores(features.reshape(-1, features.shape[-1]))
    scores = flat_scores[factor].reshape(features.shape[:2]) * int(side)
    opens = panels["open"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    closes = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    fill_open = opens[decision + 1]
    fill_close = closes[decision + 1]
    executable = (np.isfinite(fill_open) & (fill_open > 0)
                  & np.isfinite(fill_close) & (fill_close > 0))
    spy_mean = (spy_close.rolling(gate_window, min_periods=gate_window).mean().to_numpy()
                if gate_window else None)
    returns, turnovers, costs, fills, decisions = [], [], [], [], []
    fee_rate = float(fee_bps) / 10_000.0

    for offset, index in enumerate(decision):
        candidates = np.flatnonzero(eligible[index])
        gate_ok = True
        if gate_window:
            current = float(spy_close.iloc[index])
            average = float(spy_mean[index])
            gate_ok = np.isfinite(current) and np.isfinite(average) and current > average
        chosen = np.empty(0, dtype=np.int64)
        if gate_ok and len(candidates):
            count = min(int(top_k), len(candidates))
            local_scores = scores[index, candidates]
            if count == len(candidates):
                chosen = candidates
            else:
                chosen = candidates[np.argpartition(local_scores, -count)[-count:]]

        per_name_weight = float(exposure) / len(chosen) if len(chosen) else 0.0
        if len(chosen):
            executable_chosen = chosen[executable[offset, chosen]]
            entry_turnover = per_name_weight * len(executable_chosen)
            gross_close_value = per_name_weight * np.sum(
                fill_close[offset, executable_chosen] / fill_open[offset, executable_chosen]
            )
        else:
            entry_turnover = gross_close_value = 0.0
        net_return = ((1.0 - entry_turnover) - entry_turnover * fee_rate
                      + gross_close_value - gross_close_value * fee_rate - 1.0)
        turnover = entry_turnover + gross_close_value
        returns.append(float(net_return))
        turnovers.append(float(turnover))
        costs.append(float((entry_turnover + gross_close_value) * fee_rate))
        fills.append(market.dates[index + 1])
        decisions.append(market.dates[index])

    daily = pd.DataFrame({
        "decision_timestamp": decisions,
        "fill_timestamp": fills,
        "daily_return": returns,
        "turnover": turnovers,
        "transaction_cost": costs,
    })
    daily["equity"] = (1.0 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
    metrics = performance_metrics(daily)
    metrics.update({"factor": factor, "side": "long" if side > 0 else "reversal",
                    "gate_sma_sessions": int(gate_window or 0), "top_k": int(top_k),
                    "exposure": float(exposure), "fee_bps_per_side": float(fee_bps),
                    "min_price": float(min_price), "min_dollar_adv": float(min_dollar_adv),
                    "adv_sessions": int(adv_sessions)})
    return metrics, daily


def run(args) -> pd.DataFrame:
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Factor sweep requires a daily OHLCV panel fetched with --interval 1d")
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    liquidity = _liquidity_mask(panels, symbols, args.min_price,
                                args.min_dollar_adv, args.adv_sessions)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    if len(sessions) < args.min_history_sessions:
        raise ValueError(f"Only {len(sessions)} sessions; need {args.min_history_sessions}")
    train_days = int(len(sessions) * 0.60)
    validation_days = max(1, int(len(sessions) * 0.20))
    train_end_day = sessions[min(train_days, len(sessions) - 1)]
    validation_end_day = sessions[min(train_days + validation_days, len(sessions) - 1)]
    train_end = int(timestamps.searchsorted(train_end_day))
    validation_end = int(timestamps.searchsorted(validation_end_day))
    validation_start = max(0, train_end - 1)
    validation_stop = max(validation_start + 2, validation_end - 1)
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    membership = make_static_membership(symbols, timestamps[0])
    tokens = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    market = DayTradePortfolioEnv(
        panels["open"], panels["close"], membership, volumes=panels["volume"], train_end=train_end,
        capacity=capacity, benchmark=args.benchmark,
        start_index=validation_start, stop_index=validation_stop,
        episode_steps=validation_stop-validation_start, fee_bps=args.fee_bps,
        security_token_ids=tokens, seed=args.seed,
    )
    candidate_factors = list(_factor_scores(np.zeros((1, 12), dtype=np.float32)))
    specs = []
    for factor in candidate_factors:
        sides = (-1, 1) if factor in {"close_return_1", "close_momentum_5", "intraday_momentum_20", "overnight_gap", "dollar_volume_surge"} else (1,)
        for side in sides:
            for top_k in (4, 8, 16):
                specs.append((factor, side, None, top_k))
    for factor in ("close_momentum_20", "close_momentum_60", "intraday_momentum_20",
                   "momentum20_60_blend", "momentum20_plus_intraday"):
        for window in (20, 50, 100, 200):
            specs.append((factor, 1, window, args.top_k))

    rows = []
    best_daily = None
    for index, (factor, side, gate, top_k) in enumerate(specs):
        metrics, daily = _evaluate_vectorized(
            market, panels, symbols, liquidity,
            start=validation_start, stop=validation_stop,
            top_k=top_k, exposure=args.exposure,
            fee_bps=args.fee_bps, factor=factor, side=side, gate_window=gate,
            spy_close=panels["close"][args.benchmark.upper()],
            min_price=args.min_price, min_dollar_adv=args.min_dollar_adv,
            adv_sessions=args.adv_sessions,
        )
        rows.append(metrics)
        if index == 0 or metrics["sharpe"] > max(row["sharpe"] for row in rows[:-1]):
            best_daily = daily.assign(factor=factor, side=metrics["side"],
                                      gate_sma_sessions=gate or 0, top_k=top_k)
    result = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    selected = result.iloc[0]
    exact_metrics, _ = _evaluate(
        market, start=validation_start, top_k=int(selected.top_k),
        exposure=float(selected.exposure), fee_bps=float(selected.fee_bps_per_side),
        factor=str(selected.factor), side=(1 if str(selected.side) == "long" else -1),
        gate_window=(int(selected.gate_sma_sessions) or None),
        spy_close=panels["close"][args.benchmark.upper()], capacity=capacity,
        liquidity=liquidity, min_price=args.min_price,
        min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
        seed=args.seed + 50_000,
    )
    vectorized_sharpe = float(selected.sharpe)
    if not np.isclose(vectorized_sharpe, exact_metrics["sharpe"], rtol=0.0, atol=1e-9):
        raise RuntimeError(
            f"Vectorized validation accounting ({vectorized_sharpe}) disagrees with exact environment "
            f"({exact_metrics['sharpe']}) for the selected rule"
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    if best_daily is not None:
        best_daily.to_csv(output.with_name(output.stem + "_best_validation_daily.csv"), index=False)
    print(result.head(15).to_string(index=False))
    return result


def evaluate_validation_winner(args) -> dict:
    """Evaluate exactly one rule, selected from the saved validation sweep, on test."""
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Held-out evaluation requires a daily OHLCV panel")
    candidates = pd.read_csv(args.test_best_validation_csv)
    if candidates.empty or "sharpe" not in candidates:
        raise ValueError("Validation factor CSV has no candidate Sharpe values")
    selected = candidates.sort_values("sharpe", ascending=False).iloc[0]
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    liquidity = _liquidity_mask(panels, symbols, args.min_price,
                                args.min_dollar_adv, args.adv_sessions)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    train_days = int(len(sessions) * 0.60)
    validation_days = max(1, int(len(sessions) * 0.20))
    train_end_day = sessions[min(train_days, len(sessions) - 1)]
    validation_end_day = sessions[min(train_days + validation_days, len(sessions) - 1)]
    train_end = int(timestamps.searchsorted(train_end_day))
    test_start = int(timestamps.searchsorted(validation_end_day))
    test_anchor = max(0, test_start - 1)
    test_stop = len(timestamps) - 1
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    membership = make_static_membership(symbols, timestamps[0])
    tokens = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    market = DayTradePortfolioEnv(
        panels["open"], panels["close"], membership, volumes=panels["volume"], train_end=train_end,
        capacity=capacity, benchmark=args.benchmark,
        start_index=test_anchor, stop_index=test_stop,
        episode_steps=test_stop-test_anchor, fee_bps=float(selected.fee_bps_per_side),
        security_token_ids=tokens, seed=args.seed,
    )
    side = 1 if str(selected.side) == "long" else -1
    gate = int(selected.gate_sma_sessions) or None
    test_metrics, test_daily = _evaluate(
        market, start=test_anchor, top_k=int(selected.top_k),
        exposure=float(selected.exposure), fee_bps=float(selected.fee_bps_per_side),
        factor=str(selected.factor), side=side, gate_window=gate,
        spy_close=panels["close"][args.benchmark.upper()], capacity=capacity,
        liquidity=liquidity, min_price=args.min_price,
        min_dollar_adv=args.min_dollar_adv, adv_sessions=args.adv_sessions,
        seed=args.seed + 50_000,
    )
    result = {
        "selection_protocol": "best validation Sharpe from the saved validation-only factor sweep; one fixed rule evaluated on test",
        "selected_validation_factor": {
            "factor": str(selected.factor), "side": str(selected.side),
            "gate_sma_sessions": int(selected.gate_sma_sessions),
            "top_k": int(selected.top_k), "exposure": float(selected.exposure),
            "fee_bps_per_side": float(selected.fee_bps_per_side),
            "min_price": args.min_price, "min_dollar_adv": args.min_dollar_adv,
            "adv_sessions": args.adv_sessions,
            "validation_sharpe": float(selected.sharpe),
        },
        "test": test_metrics,
        "test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(test_daily.daily_return),
        "test_63session_rolling_sharpe": _rolling_sharpe_summary(test_daily.daily_return),
        "data_manifest": manifest,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    test_daily.to_csv(output.with_name(output.stem + "_daily.csv"), index=False)
    print(json.dumps(result, indent=2, default=str))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/daytrade_validation_factors.csv")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--fee-bps", type=float, default=1.0)
    parser.add_argument("--min-price", type=float, default=0.0)
    parser.add_argument("--min-dollar-adv", type=float, default=0.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--min-history-sessions", type=int, default=750)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--test-best-validation-csv",
                        help="Evaluate only the top validation candidate from this saved CSV on the held-out test block")
    args = parser.parse_args()
    if (args.capacity < 0 or args.top_k < 1 or args.fee_bps < 0 or args.min_price < 0
            or args.min_dollar_adv < 0 or args.adv_sessions < 1):
        parser.error("capacity/top-k/ADV sessions and costs/liquidity thresholds are invalid")
    if args.test_best_validation_csv:
        evaluate_validation_winner(args)
    else:
        run(args)


if __name__ == "__main__":
    main()

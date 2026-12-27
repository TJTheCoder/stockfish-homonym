"""Audit saved Stockfish RL target weights under historical price/ADV eligibility.

This is a replay of logged decisions, not a rerun of the policy under changed
observations. A supplied reverse-split snapshot is retrospective and incomplete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import valid_ohlcv_mask
from stockfish_homonym.train.day_trade_factor_execution_stress import (
    _bootstrap_sharpe,
    _future_split_factors,
    _split_aware_eligibility_inputs,
)


def _metrics(returns: np.ndarray) -> dict[str, float | int | bool]:
    values = np.asarray(returns, dtype=np.float64)
    if values.size < 2 or not np.isfinite(values).all():
        raise ValueError("daily replay returns must be finite and contain at least two sessions")
    deviation = float(np.std(values, ddof=1))
    sharpe = float(np.mean(values) / deviation * np.sqrt(252.0)) if deviation > 0 else 0.0
    equity = np.cumprod(1.0 + values)
    peaks = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    return {
        "sessions": int(values.size),
        "annualized_sharpe": sharpe,
        "sharpe_block_bootstrap_5session_95pct": _bootstrap_sharpe(values),
        "terminal_return_pct": float((equity[-1] - 1.0) * 100.0),
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
        "positive_session_fraction": float(np.mean(values > 0.0)),
        "best_session_pct": float(np.max(values) * 100.0),
        "worst_session_pct": float(np.min(values) * 100.0),
        "ruined": bool(np.any(values <= -1.0)),
    }


def replay_target_weights(
    target_weights: list[dict[str, float]],
    decision_indices: np.ndarray,
    fill_indices: np.ndarray,
    symbols: list[str],
    opens: np.ndarray,
    closes: np.ndarray,
    *,
    eligibility: np.ndarray | None = None,
    short_entry_excluded: np.ndarray | None = None,
    banned_symbols: frozenset[str] = frozenset(),
    fee_bps_per_side: float = 5.0,
    borrow_apr: float = 0.05,
    reallocate_by_side: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    """Replay one-session open-to-close signed target weights.

    When reallocation is enabled, each surviving side is scaled back to its
    originally requested gross weight. Without it, rejected positions become
    cash. Trading stops after an account ruin and subsequent returns stay zero.
    """
    if fee_bps_per_side < 0 or borrow_apr < 0:
        raise ValueError("fees and borrow APR must be non-negative")
    if not (len(target_weights) == len(decision_indices) == len(fill_indices)):
        raise ValueError("weights, decision indices, and fill indices must align")
    if opens.shape != closes.shape or opens.ndim != 2 or opens.shape[1] != len(symbols):
        raise ValueError("open/close panels must align with the symbol list")
    if eligibility is not None and eligibility.shape != opens.shape:
        raise ValueError("eligibility panel must match the price panels")
    if short_entry_excluded is not None and short_entry_excluded.shape != opens.shape:
        raise ValueError("short-entry exclusion panel must match the price panels")
    symbol_index = {symbol: index for index, symbol in enumerate(symbols)}
    fee_rate = float(fee_bps_per_side) / 10_000.0
    daily_borrow = float(borrow_apr) / 252.0
    returns = np.zeros(len(target_weights), dtype=np.float64)
    counts = {"proposed_positions": 0, "rejected_positions": 0, "executed_positions": 0}
    ruined = False
    for row_index, (targets, decision, fill) in enumerate(
        zip(target_weights, decision_indices, fill_indices)
    ):
        if ruined:
            continue
        proposed = []
        for symbol, signed_weight in targets.items():
            symbol = str(symbol).upper().replace(".", "-")
            weight = float(signed_weight)
            if not np.isfinite(weight) or weight == 0.0:
                continue
            if symbol not in symbol_index:
                raise ValueError(f"target symbol has no price column: {symbol}")
            proposed.append((symbol, symbol_index[symbol], weight))
        counts["proposed_positions"] += len(proposed)
        kept = []
        for symbol, column, weight in proposed:
            executable = (
                symbol not in banned_symbols
                and (eligibility is None or bool(eligibility[int(decision), column]))
                and (weight >= 0.0 or short_entry_excluded is None
                     or not bool(short_entry_excluded[int(fill), column]))
                and np.isfinite(opens[int(fill), column])
                and opens[int(fill), column] > 0.0
                and np.isfinite(closes[int(fill), column])
                and closes[int(fill), column] > 0.0
            )
            if executable:
                kept.append((symbol, column, weight))
            else:
                counts["rejected_positions"] += 1
        if reallocate_by_side and kept:
            original_side_weight: dict[int, float] = {}
            kept_side_weight: dict[int, float] = {}
            for _, _, weight in proposed:
                sign = 1 if weight > 0.0 else -1
                original_side_weight[sign] = original_side_weight.get(sign, 0.0) + abs(weight)
            for _, _, weight in kept:
                sign = 1 if weight > 0.0 else -1
                kept_side_weight[sign] = kept_side_weight.get(sign, 0.0) + abs(weight)
            scaled = []
            for symbol, column, weight in kept:
                sign = 1 if weight > 0.0 else -1
                total = kept_side_weight[sign]
                new_weight = abs(weight) * original_side_weight[sign] / total
                scaled.append((symbol, column, sign * new_weight))
            kept = scaled
        counts["executed_positions"] += len(kept)
        if not kept:
            continue
        signed_weights = np.asarray([weight for _, _, weight in kept], dtype=np.float64)
        ratios = np.asarray([
            closes[int(fill), column] / opens[int(fill), column]
            for _, column, _ in kept
        ], dtype=np.float64)
        entry_turnover = float(np.sum(np.abs(signed_weights)))
        exit_turnover = float(np.sum(np.abs(signed_weights) * ratios))
        gross_pnl = float(np.sum(signed_weights * (ratios - 1.0)))
        short_weight = float(np.sum(np.abs(signed_weights[signed_weights < 0.0])))
        daily_return = (
            gross_pnl - fee_rate * (entry_turnover + exit_turnover) - daily_borrow * short_weight
        )
        if daily_return <= -1.0:
            returns[row_index] = -1.0
            ruined = True
        else:
            returns[row_index] = daily_return
    return returns, counts


def _delay_targets(
    target_weights: list[dict[str, float]], decision_indices: np.ndarray, lag_sessions: int,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Apply an additional whole-session delay while keeping fill dates fixed."""
    if lag_sessions < 0:
        raise ValueError("signal lag must be non-negative")
    if not lag_sessions:
        return target_weights, decision_indices.copy()
    delayed = [{} for _ in target_weights]
    delayed_decisions = decision_indices.copy()
    if lag_sessions < len(target_weights):
        delayed[lag_sessions:] = target_weights[:-lag_sessions]
        delayed_decisions[lag_sessions:] = decision_indices[:-lag_sessions]
    return delayed, delayed_decisions


def run(args: argparse.Namespace) -> dict:
    action_path = Path(args.actions)
    actions = pd.read_csv(action_path, compression="infer")
    required = {"date", "decision_date", "fill_timestamp", "daily_return", "target_weights_json"}
    missing = required - set(actions.columns)
    if missing:
        raise ValueError(f"action log is missing columns: {sorted(missing)}")
    actions["date"] = pd.to_datetime(actions.date)
    actions["decision_date"] = pd.to_datetime(actions.decision_date)
    actions["fill_timestamp"] = pd.to_datetime(actions.fill_timestamp)
    logged_targets = [json.loads(value) for value in actions.target_weights_json]
    symbols = sorted({str(symbol).upper().replace(".", "-")
                      for target in logged_targets for symbol in target})
    if not symbols:
        raise ValueError("action log contains no target symbols")
    bars_path = Path(args.bars)
    bars = pd.read_csv(
        bars_path,
        usecols=["timestamp", "symbol", "open", "high", "low", "close", "volume"],
        dtype={"symbol": "string", "open": "float64", "close": "float64", "volume": "float64"},
        parse_dates=["timestamp"],
    )
    bars["symbol"] = bars.symbol.str.upper().str.replace(".", "-", regex=False)
    bars = bars.loc[bars.symbol.isin(symbols)].copy()
    if bars.duplicated(["timestamp", "symbol"]).any():
        raise ValueError("bar input contains duplicate timestamp/symbol rows")
    bars = bars.loc[valid_ohlcv_mask(bars)].copy()
    timestamps = pd.DatetimeIndex(sorted(bars.timestamp.unique()))
    opens = bars.pivot(index="timestamp", columns="symbol", values="open").reindex(
        index=timestamps, columns=symbols,
    ).to_numpy(dtype=np.float64)
    closes = bars.pivot(index="timestamp", columns="symbol", values="close").reindex(
        index=timestamps, columns=symbols,
    ).to_numpy(dtype=np.float64)
    lows = bars.pivot(index="timestamp", columns="symbol", values="low").reindex(
        index=timestamps, columns=symbols,
    ).to_numpy(dtype=np.float64)
    volumes = bars.pivot(index="timestamp", columns="symbol", values="volume").reindex(
        index=timestamps, columns=symbols,
    ).to_numpy(dtype=np.float64)
    decision_indices = timestamps.get_indexer(pd.DatetimeIndex(actions.decision_date))
    fill_indices = timestamps.get_indexer(pd.DatetimeIndex(actions.fill_timestamp))
    if np.any(decision_indices < 0) or np.any(fill_indices < 0):
        raise ValueError("one or more logged decision/fill timestamps are absent from the bar panel")

    split_path = Path(args.reverse_split_actions)
    split_actions = pd.read_csv(split_path, dtype={"symbol": "string"})
    split_factors = _future_split_factors(timestamps, symbols, split_actions)
    adjusted_close, adjusted_dollar_volume = _split_aware_eligibility_inputs(
        closes, volumes, split_factors,
    )
    adv = pd.DataFrame(adjusted_dollar_volume, index=timestamps).rolling(
        args.adv_sessions, min_periods=args.adv_sessions,
    ).mean().to_numpy(dtype=np.float64)
    eligibility = (
        np.isfinite(adjusted_close)
        & (adjusted_close >= args.min_price)
        & (adjusted_close <= args.max_price)
        & np.isfinite(adv)
        & (adv >= args.min_dollar_adv)
    )
    short_entry_excluded = np.zeros_like(eligibility)
    if args.rule201_trigger_proxy and len(timestamps) >= 3:
        prior_low = lows[1:-1]
        prior_close = closes[:-2]
        short_entry_excluded[2:] = (
            np.isfinite(prior_low) & np.isfinite(prior_close)
            & (prior_close > 0.0) & (prior_low <= prior_close * 0.90)
        )
    reconciliation_fee = (
        args.fee_bps_per_side if args.reconciliation_fee_bps_per_side is None
        else args.reconciliation_fee_bps_per_side
    )
    base, base_counts = replay_target_weights(
        logged_targets, decision_indices, fill_indices, symbols, opens, closes,
        fee_bps_per_side=reconciliation_fee, borrow_apr=args.borrow_apr,
    )
    logged = actions.daily_return.to_numpy(dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(base - logged)))
    if max_abs_diff > args.reconciliation_tolerance:
        raise ValueError(
            f"logged actions failed reconciliation: max abs daily-return difference {max_abs_diff:g}"
        )
    targets, replay_decision_indices = _delay_targets(
        logged_targets, decision_indices, args.lag_sessions,
    )
    latency, latency_counts = replay_target_weights(
        targets, replay_decision_indices, fill_indices, symbols, opens, closes,
        fee_bps_per_side=args.fee_bps_per_side, borrow_apr=args.borrow_apr,
    )
    masked, mask_counts = replay_target_weights(
        targets, replay_decision_indices, fill_indices, symbols, opens, closes,
        eligibility=eligibility,
        fee_bps_per_side=args.fee_bps_per_side, borrow_apr=args.borrow_apr,
    )
    reallocated, reallocated_counts = replay_target_weights(
        targets, replay_decision_indices, fill_indices, symbols, opens, closes,
        eligibility=eligibility, reallocate_by_side=True,
        fee_bps_per_side=args.fee_bps_per_side, borrow_apr=args.borrow_apr,
    )
    rule201_cash = rule201_rescaled = None
    rule201_cash_counts = rule201_rescaled_counts = None
    if args.rule201_trigger_proxy:
        rule201_cash, rule201_cash_counts = replay_target_weights(
            targets, replay_decision_indices, fill_indices, symbols, opens, closes,
            eligibility=eligibility, short_entry_excluded=short_entry_excluded,
            fee_bps_per_side=args.fee_bps_per_side, borrow_apr=args.borrow_apr,
        )
        rule201_rescaled, rule201_rescaled_counts = replay_target_weights(
            targets, replay_decision_indices, fill_indices, symbols, opens, closes,
            eligibility=eligibility, short_entry_excluded=short_entry_excluded,
            reallocate_by_side=True,
            fee_bps_per_side=args.fee_bps_per_side, borrow_apr=args.borrow_apr,
        )
    split_symbols = frozenset(
        str(symbol).upper().replace(".", "-") for symbol in split_actions.symbol
    )
    no_split_names, no_split_counts = replay_target_weights(
        targets, replay_decision_indices, fill_indices, symbols, opens, closes,
        banned_symbols=split_symbols,
        fee_bps_per_side=args.fee_bps_per_side, borrow_apr=args.borrow_apr,
    )
    scenarios = {
        "logged_targets_reconciled": {"counts": base_counts, **_metrics(base)},
        "signal_delay": {"lag_sessions": int(args.lag_sessions),
                         "counts": latency_counts, **_metrics(latency)},
        "split_proxy_mask_rejected_positions_to_cash": {"counts": mask_counts, **_metrics(masked)},
        "split_proxy_mask_rescale_survivors_by_side": {
            "counts": reallocated_counts, **_metrics(reallocated),
        },
        "exclude_all_symbols_with_observed_reverse_split": {
            "counts": no_split_counts, **_metrics(no_split_names),
        },
    }
    if rule201_cash is not None and rule201_rescaled is not None:
        scenarios["rule201_proxy_mask_rejected_shorts_to_cash"] = {
            "counts": rule201_cash_counts, **_metrics(rule201_cash),
        }
        scenarios["rule201_proxy_mask_rescale_survivors_by_side"] = {
            "counts": rule201_rescaled_counts, **_metrics(rule201_rescaled),
        }
    result = {
        "protocol": (
            "Replay saved Stockfish RL target weights at their logged next-open fills; "
            f"apply an additional {args.lag_sessions}-session signal delay when requested "
            "and split-proxy price/ADV eligibility on each signal date. "
            + ("Skip short entries if the prior session's low was at least 10% below "
               "the close two market sessions earlier; report cash and side-rescaled variants. "
               if args.rule201_trigger_proxy else "")
            + "The policy is not rerun under modified observations."
        ),
        "data": {
            "actions_path": str(action_path),
            "actions_sha256": hashlib.sha256(action_path.read_bytes()).hexdigest(),
            "bars_path": str(bars_path),
            "bars_sha256": hashlib.sha256(bars_path.read_bytes()).hexdigest(),
            "reverse_split_actions_path": str(split_path),
            "reverse_split_actions_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
            "reverse_split_action_rows": int(len(split_actions)),
            "reverse_split_symbols": int(len(split_symbols)),
            "target_symbols": int(len(symbols)),
            "signal_lag_sessions": int(args.lag_sessions),
            "rule201_trigger_proxy": bool(args.rule201_trigger_proxy),
            "rule201_trigger_drop_pct": 10.0,
            "fee_bps_per_side": float(args.fee_bps_per_side),
            "reconciliation_fee_bps_per_side": float(reconciliation_fee),
            "start": str(actions.date.min().date()),
            "end": str(actions.date.max().date()),
            "sessions": int(len(actions)),
        },
        "eligibility": {
            "min_price": float(args.min_price),
            "max_price": float(args.max_price),
            "min_dollar_adv": float(args.min_dollar_adv),
            "adv_sessions": int(args.adv_sessions),
            "price_basis": "Yahoo adjusted daily close multiplied by known future reverse-split ratios",
            "dollar_adv_basis": (
                "Yahoo split-adjusted close*volume; the known split ratio is not applied again"
            ),
            "timing": "price/ADV evaluated at the delayed signal's prior-close date",
        },
        "reconciliation": {
            "max_abs_daily_return_difference": max_abs_diff,
            "tolerance": float(args.reconciliation_tolerance),
        },
        "scenarios": scenarios,
        "limits": [
            "This is a post-hoc action mask, not policy inference using corrected historical observations.",
            "The reverse-split snapshot is incomplete and uses future-known actions retrospectively.",
            "Current roster survivorship, quote spreads, market impact, live borrow, and broker fills remain unmodeled.",
            "The optional Rule 201 trigger is a daily OHLC proxy, not an order-level price-test determination.",
            "Reallocation changes the logged portfolio and is a sensitivity, not an observed policy result.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    daily = pd.DataFrame({
        "date": actions.date.dt.strftime("%Y-%m-%d"),
        "logged_daily_return": logged,
        "signal_delay_daily_return": latency,
        "split_proxy_mask_cash_daily_return": masked,
        "split_proxy_mask_rescaled_daily_return": reallocated,
        "future_split_names_excluded_daily_return": no_split_names,
        **({
            "rule201_proxy_cash_daily_return": rule201_cash,
            "rule201_proxy_rescaled_daily_return": rule201_rescaled,
        } if rule201_cash is not None and rule201_rescaled is not None else {}),
    })
    daily.to_csv(output.with_name(output.stem + "_daily.csv"), index=False)
    print(json.dumps({"output": str(output), "reconciliation": result["reconciliation"],
                      "scenarios": scenarios}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", required=True)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--reverse-split-actions", required=True)
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--max-price", type=float, default=10_000.0)
    parser.add_argument("--min-dollar-adv", type=float, default=10_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--fee-bps-per-side", type=float, default=5.0)
    parser.add_argument("--reconciliation-fee-bps-per-side", type=float, default=None,
                        help="fee used to verify the original action-log returns")
    parser.add_argument("--borrow-apr", type=float, default=0.05)
    parser.add_argument("--lag-sessions", type=int, default=0,
                        help="use targets from this many prior fill sessions")
    parser.add_argument("--rule201-trigger-proxy", action="store_true",
                        help="apply a prior-session low/close 10% short-sale price-test proxy")
    parser.add_argument("--reconciliation-tolerance", type=float, default=1e-8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.min_price < 0 or args.max_price < args.min_price
        or args.min_dollar_adv < 0 or args.adv_sessions < 1
        or args.fee_bps_per_side < 0 or args.borrow_apr < 0 or args.lag_sessions < 0
        or (args.reconciliation_fee_bps_per_side is not None
            and args.reconciliation_fee_bps_per_side < 0)
        or args.reconciliation_tolerance < 0
    ):
        parser.error("eligibility, costs, borrow, and reconciliation tolerance must be non-negative")
    run(args)


if __name__ == "__main__":
    main()

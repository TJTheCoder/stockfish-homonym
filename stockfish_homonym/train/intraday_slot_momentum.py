"""Validation-gated test of recurring same-time-of-day stock momentum."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.data_intraday import load_intraday_bars, resample_intraday_bars
from stockfish_homonym.train.day_trade_factor_walkforward import (
    _selection_adjusted_bootstrap_pvalue,
)
from stockfish_homonym.train.strategy_evidence import analyze_return_stream


OPEN_MINUTE = 9 * 60 + 30
SLOT_MINUTES = 30
LOOKBACK_SESSIONS = (20, 40)
TOP_K_VALUES = (4, 8)
ENTRY_DELAYS_MINUTES = (0, 15)
VALIDATION_STRESS_COSTS_BPS = (0.0, 1.0, 5.0, 10.0, 25.0)
ROBUST_EXECUTION_FEE_BPS = 10.0
ROBUST_EXECUTION_DELAY_MINUTES = 15


def _should_open_test(*, gate_failures: list[str], validation_only: bool) -> bool:
    """Keep the frozen test closed after a failed gate or an exploratory run."""
    return not gate_failures and not validation_only


def _robust_execution_passes(evidence: dict | None) -> bool:
    """Require a 10 bp/side, 15-minute-lag validation Sharpe with positive CI."""
    if not isinstance(evidence, dict):
        return False
    metrics = evidence.get("metrics", {})
    statistical = evidence.get("statistical_evidence", {})
    if not isinstance(metrics, dict) or not isinstance(statistical, dict):
        return False
    block_bootstrap = statistical.get("block_bootstrap", {})
    if not isinstance(block_bootstrap, dict):
        return False
    five_day = block_bootstrap.get("5", {})
    if not isinstance(five_day, dict):
        return False
    interval = five_day.get("sharpe_ci95")
    try:
        fee = float(evidence.get("fee_bps_per_side"))
        delay = float(evidence.get("entry_delay_minutes"))
        sharpe = float(metrics.get("annualized_sharpe"))
        bounds = [float(value) for value in interval] if isinstance(interval, list) else []
        return (
            all(math.isfinite(value) for value in (fee, delay, sharpe, *bounds))
            and len(bounds) == 2 and bounds[0] <= bounds[1]
            and fee >= ROBUST_EXECUTION_FEE_BPS
            and delay >= ROBUST_EXECUTION_DELAY_MINUTES
            and sharpe >= 1.5 and bounds[0] >= 0.0
        )
    except (TypeError, ValueError):
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clock_offset(timestamps: pd.Series) -> pd.Series:
    return timestamps.dt.hour * 60 + timestamps.dt.minute - OPEN_MINUTE


def _pivot(frame: pd.DataFrame, *, sessions: pd.DatetimeIndex,
           symbols: list[str], value: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(index=sessions, columns=symbols, dtype=np.float64)
    keyed = frame.assign(session=frame.timestamp.dt.normalize())
    result = keyed.pivot(index="session", columns="symbol", values=value)
    return result.reindex(index=sessions, columns=symbols).astype(np.float64)


def build_slot_panels(
    bars: pd.DataFrame,
    calendar: list[dict] | pd.DataFrame,
    *,
    benchmark: str,
    minimum_price: float,
    minimum_dollar_adv: float,
    adv_sessions: int,
) -> dict:
    """Build causal, same-slot signal and execution-price matrices.

    Signals are the mean return for the same 30-minute slot over prior
    sessions only. Delayed execution uses the second 15-minute bar open and
    exits at that slot's final close. A slot is valid only when both source
    15-minute bars are present.
    """
    if minimum_price < 0.0 or minimum_dollar_adv < 0.0 or adv_sessions < 1:
        raise ValueError("price, ADV, and ADV lookback are invalid")
    fifteen = resample_intraday_bars(bars, calendar, interval_minutes=15)
    thirty = resample_intraday_bars(fifteen, calendar, interval_minutes=30)
    daily = resample_intraday_bars(fifteen, calendar, interval_minutes=390)
    symbols = sorted(set(thirty.symbol.astype(str).str.upper()) - {benchmark.upper()})
    if not symbols:
        raise ValueError("no tradable symbols remain after benchmark exclusion")
    sessions = pd.DatetimeIndex(
        sorted(daily.timestamp.dt.normalize().unique()), name="session",
    )

    daily_close = _pivot(daily, sessions=sessions, symbols=symbols, value="close")
    daily_volume = _pivot(daily, sessions=sessions, symbols=symbols, value="volume")
    dollar_volume = daily_close * daily_volume
    adv = dollar_volume.rolling(adv_sessions, min_periods=adv_sessions).mean().shift(1)
    prior_close = daily_close.shift(1)
    eligible = prior_close.ge(float(minimum_price)) & adv.ge(float(minimum_dollar_adv))

    fifteen = fifteen.assign(
        session=fifteen.timestamp.dt.normalize(),
        bar_offset=_clock_offset(fifteen.timestamp),
        slot_offset=(
            _clock_offset(fifteen.timestamp) // SLOT_MINUTES * SLOT_MINUTES
        ),
    )
    pair_counts = fifteen.groupby(
        ["session", "symbol", "slot_offset"], sort=False,
    ).size()
    thirty = thirty.assign(
        session=thirty.timestamp.dt.normalize(),
        slot_offset=_clock_offset(thirty.timestamp),
    )
    slot_offsets = sorted(int(value) for value in thirty.slot_offset.unique())
    slot_panels = {}
    for slot in slot_offsets:
        slot_frame = thirty.loc[thirty.slot_offset == slot]
        opens = _pivot(slot_frame, sessions=sessions, symbols=symbols, value="open")
        closes = _pivot(slot_frame, sessions=sessions, symbols=symbols, value="close")
        slot_pair_counts = pair_counts.reindex(
            pd.MultiIndex.from_arrays(
                [
                    np.repeat(sessions.to_numpy(), len(symbols)),
                    np.tile(np.asarray(symbols, dtype=object), len(sessions)),
                    np.full(len(sessions) * len(symbols), slot),
                ],
                names=["session", "symbol", "slot_offset"],
            ),
            fill_value=0,
        )
        complete_pair = pd.DataFrame(
            np.asarray(slot_pair_counts == 2).reshape(len(sessions), len(symbols)),
            index=sessions, columns=symbols,
        )
        opens = opens.where(complete_pair)
        closes = closes.where(complete_pair)
        slot_returns = closes / opens - 1.0
        next_fifteen = fifteen.loc[fifteen.bar_offset == slot + 15]
        delayed_opens = _pivot(
            next_fifteen, sessions=sessions, symbols=symbols, value="open",
        ).where(complete_pair)
        signals = {
            lookback: slot_returns.rolling(
                lookback, min_periods=lookback,
            ).mean().shift(1)
            for lookback in LOOKBACK_SESSIONS
        }
        slot_panels[slot] = {
            "slot_start_et": f"{(OPEN_MINUTE + slot) // 60:02d}:{(OPEN_MINUTE + slot) % 60:02d}",
            "signals": signals,
            "entry_prices": {0: opens, 15: delayed_opens},
            "exit_prices": closes,
            "returns": {0: closes / opens - 1.0, 15: closes / delayed_opens - 1.0},
            "eligible": eligible,
        }
    return {
        "sessions": sessions,
        "symbols": symbols,
        "slot_offsets": slot_offsets,
        "slot_panels": slot_panels,
        "daily_adv": adv,
        "daily_prior_close": prior_close,
        "complete_30m_pairs": int(sum(
            int((panel["returns"][0].notna()).to_numpy().sum())
            for panel in slot_panels.values()
        )),
    }


def replay_candidate(
    *,
    sessions: pd.DatetimeIndex,
    scores: np.ndarray,
    entry_prices: np.ndarray,
    exit_prices: np.ndarray,
    eligible: np.ndarray,
    start: int,
    stop: int,
    top_k: int,
    starting_capital: float,
    daily_entry_cap: float,
    exposure: float,
    fee_bps_per_side: float,
) -> pd.DataFrame:
    """Replay a long-only 1x-cash basket with explicit entry/exit fees."""
    scores = np.asarray(scores, dtype=np.float64)
    entry_prices = np.asarray(entry_prices, dtype=np.float64)
    exit_prices = np.asarray(exit_prices, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool)
    if (scores.ndim != 2 or scores.shape != entry_prices.shape
            or scores.shape != exit_prices.shape or scores.shape != eligible.shape
            or scores.shape[0] != len(sessions)):
        raise ValueError("score, price, eligibility, and session dimensions must match")
    if not (0 <= start <= stop <= len(sessions)) or top_k < 1:
        raise ValueError("replay bounds and top_k are invalid")
    if (not math.isfinite(starting_capital) or starting_capital <= 0
            or not math.isfinite(daily_entry_cap) or daily_entry_cap <= 0
            or not math.isfinite(exposure) or not 0.0 < exposure <= 1.0
            or not math.isfinite(fee_bps_per_side) or not 0 <= fee_bps_per_side < 10_000):
        raise ValueError("capital, exposure, and fee assumptions are invalid")

    fee_rate = float(fee_bps_per_side) / 10_000.0
    equity = float(starting_capital)
    records = []
    for day in range(start, stop):
        valid = (
            eligible[day] & np.isfinite(scores[day])
            & np.isfinite(entry_prices[day]) & (entry_prices[day] > 0.0)
            & np.isfinite(exit_prices[day]) & (exit_prices[day] > 0.0)
        )
        candidates = np.flatnonzero(valid)
        selected = np.empty(0, dtype=np.int64)
        daily_return = 0.0
        turnover = 0.0
        gross_leverage = 0.0
        if len(candidates):
            order = candidates[np.argsort(scores[day, candidates], kind="mergesort")]
            selected = order[-min(int(top_k), len(order)):][::-1]
            per_name_budget = exposure * min(equity, daily_entry_cap) / len(selected)
            shares = np.floor(
                per_name_budget / entry_prices[day, selected],
            ).astype(np.int64)
            held = shares > 0
            selected = selected[held]
            shares = shares[held]
            if len(selected):
                entry_notional = shares * entry_prices[day, selected]
                weights = entry_notional / equity
                ratio = exit_prices[day, selected] / entry_prices[day, selected]
                returns = ratio - 1.0
                gross_leverage = float(weights.sum())
                daily_return = float(np.sum(
                    weights * returns - fee_rate * weights * (1.0 + ratio)
                ))
                turnover = float(np.sum(weights * (1.0 + ratio)))
        next_equity = equity * (1.0 + daily_return)
        if next_equity < -1e-8:
            raise RuntimeError("cash-backed slot replay produced negative equity")
        equity = max(0.0, next_equity)
        records.append({
            "session": sessions[day],
            "daily_return": daily_return,
            "turnover": turnover,
            "active_positions": int(len(selected)),
            "gross_leverage_at_entry": gross_leverage,
            "equity": equity,
        })
    return pd.DataFrame.from_records(records)


def _summary(daily: pd.DataFrame) -> dict:
    returns = daily.daily_return.to_numpy(dtype=np.float64)
    deviation = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    equity = np.cumprod(1.0 + returns)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    return {
        "sessions": int(len(daily)),
        "active_session_fraction": float((daily.active_positions > 0).mean()) if len(daily) else 0.0,
        "annual_turnover": float(daily.turnover.sum() / max(len(daily), 1) * 252.0),
        "maximum_gross_leverage_at_entry": float(daily.gross_leverage_at_entry.max()) if len(daily) else 0.0,
        "annualized_sharpe": float(np.mean(returns) / deviation * math.sqrt(252.0)) if deviation else 0.0,
        "terminal_return_pct": float((equity[-1] - 1.0) * 100.0) if len(equity) else 0.0,
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0) if len(equity) else 0.0,
    }


def run(args: argparse.Namespace) -> dict:
    bars_path, calendar_path, output_path = map(
        Path, (args.bars, args.calendar, args.output),
    )
    frame, source_manifest = load_intraday_bars(
        bars_path, regular_hours_only=False,
    )
    source_interval = str(
        source_manifest.get("fetch_manifest", {}).get("interval", "")
    ).lower()
    if not source_interval.endswith("m") or not source_interval[:-1].isdigit():
        raise ValueError("source bars must use a minute interval")
    if int(source_interval[:-1]) > 15:
        raise ValueError("source interval must be 15 minutes or finer")
    calendar = json.loads(calendar_path.read_text())
    source_fetch_manifest = source_manifest.get("fetch_manifest", {})
    panels = build_slot_panels(
        frame, calendar, benchmark=args.benchmark,
        minimum_price=args.min_price, minimum_dollar_adv=args.min_dollar_adv,
        adv_sessions=args.adv_sessions,
    )
    sessions = panels["sessions"]
    n_sessions = len(sessions)
    validation_start = int(n_sessions * 0.40)
    test_start = int(n_sessions * 0.60)
    if test_start - validation_start < 20 or n_sessions - test_start < 40:
        raise ValueError("need at least 20 validation and 40 test sessions")

    candidate_rows: list[dict] = []
    validation_streams: list[np.ndarray] = []
    candidate_daily: list[pd.DataFrame] = []
    for slot in panels["slot_offsets"]:
        slot_panel = panels["slot_panels"][slot]
        eligible = slot_panel["eligible"].to_numpy(dtype=bool)
        for lookback in LOOKBACK_SESSIONS:
            raw_signal = slot_panel["signals"][lookback].to_numpy(dtype=np.float64)
            for direction in ("momentum", "reversal"):
                sign = 1.0 if direction == "momentum" else -1.0
                scores = raw_signal * sign
                for top_k in TOP_K_VALUES:
                    for delay in ENTRY_DELAYS_MINUTES:
                        daily = replay_candidate(
                            sessions=sessions, scores=scores,
                            entry_prices=slot_panel["entry_prices"][delay].to_numpy(dtype=np.float64),
                            exit_prices=slot_panel["exit_prices"].to_numpy(dtype=np.float64),
                            eligible=eligible, start=validation_start, stop=test_start,
                            top_k=top_k, starting_capital=args.capital,
                            daily_entry_cap=args.daily_entry_cap, exposure=args.exposure,
                            fee_bps_per_side=args.selection_fee_bps,
                        )
                        metrics = _summary(daily)
                        row = {
                            "slot_offset_minutes": int(slot),
                            "slot_start_et": slot_panel["slot_start_et"],
                            "lookback_sessions": int(lookback),
                            "direction": direction,
                            "top_k": int(top_k),
                            "entry_delay_minutes": int(delay),
                            "fee_bps_per_side": float(args.selection_fee_bps),
                            **{f"validation_{key}": value for key, value in metrics.items()},
                        }
                        candidate_rows.append(row)
                        validation_streams.append(daily.daily_return.to_numpy(dtype=np.float64))
                        candidate_daily.append(daily)

    grid = pd.DataFrame(candidate_rows)
    best_index = int(np.argmax(grid.validation_annualized_sharpe.to_numpy(dtype=float)))
    best = dict(candidate_rows[best_index])
    best_validation = candidate_daily[best_index]
    validation_returns = best_validation.daily_return.to_numpy(dtype=np.float64)
    validation_evidence = analyze_return_stream(
        validation_returns, replicates=args.validation_bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed, sharpe_threshold=1.5,
        block_days=(5,),
    )
    adjusted = _selection_adjusted_bootstrap_pvalue(
        np.stack(validation_streams), replicates=args.validation_bootstrap_replicates,
        block_days=5, seed=args.bootstrap_seed + 1,
    )
    validation_lower = float(validation_evidence["block_bootstrap"]["5"]["sharpe_ci95"][0])
    gate_failures = []
    if float(best["validation_annualized_sharpe"]) < args.min_validation_sharpe:
        gate_failures.append("selected validation Sharpe is below the configured minimum")
    if validation_lower < args.min_validation_bootstrap_lower:
        gate_failures.append("selected validation bootstrap lower bound is below the configured minimum")
    if float(adjusted["p_value"]) > args.max_validation_adjusted_p:
        gate_failures.append("selection-adjusted validation p-value is above the configured maximum")

    selected_slot = int(best["slot_offset_minutes"])
    selected_panel = panels["slot_panels"][selected_slot]
    selected_lookback = int(best["lookback_sessions"])
    selected_sign = 1.0 if best["direction"] == "momentum" else -1.0
    selected_scores = (
        selected_panel["signals"][selected_lookback].to_numpy(dtype=np.float64)
        * selected_sign
    )
    validation_stress = []
    validation_execution_robustness = None
    for delay in ENTRY_DELAYS_MINUTES:
        for cost in VALIDATION_STRESS_COSTS_BPS:
            daily = replay_candidate(
                sessions=sessions, scores=selected_scores,
                entry_prices=selected_panel["entry_prices"][delay].to_numpy(dtype=np.float64),
                exit_prices=selected_panel["exit_prices"].to_numpy(dtype=np.float64),
                eligible=selected_panel["eligible"].to_numpy(dtype=bool),
                start=validation_start, stop=test_start,
                top_k=int(best["top_k"]), starting_capital=args.capital,
                daily_entry_cap=args.daily_entry_cap, exposure=args.exposure,
                fee_bps_per_side=cost,
            )
            summary = _summary(daily)
            stress_row = {
                "entry_delay_minutes": int(delay),
                "fee_bps_per_side": float(cost),
                **summary,
            }
            validation_stress.append(stress_row)
            if (delay >= ROBUST_EXECUTION_DELAY_MINUTES
                    and cost >= ROBUST_EXECUTION_FEE_BPS):
                stress_returns = daily.daily_return.to_numpy(dtype=np.float64)
                validation_execution_robustness = {
                    "entry_delay_minutes": int(delay),
                    "fee_bps_per_side": float(cost),
                    "metrics": summary,
                    "statistical_evidence": analyze_return_stream(
                        stress_returns,
                        replicates=args.validation_bootstrap_replicates,
                        bootstrap_seed=args.bootstrap_seed + 75_000,
                        sharpe_threshold=1.5,
                        block_days=(5,),
                    ),
                }
    if not _robust_execution_passes(validation_execution_robustness):
        gate_failures.append(
            "10 bp per-side cost with a 15-minute entry delay failed the robust execution gate"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid_path = output_path.with_name(output_path.stem + "_validation_grid.csv")
    grid.sort_values("validation_annualized_sharpe", ascending=False).to_csv(
        grid_path, index=False,
    )
    result = {
        "protocol": (
            "Heston-Korajczyk-Sadka same-time-of-day cross-sectional continuation hypothesis; "
            "signal is prior-session mean return for one 30-minute slot; long-only; "
            "one slot per session; next same-slot open entry and slot-close exit"
        ),
        "hypothesis_source": {
            "citation": "Heston, Korajczyk, and Sadka (2010), Intraday Patterns in the Cross-section of Stock Returns, Journal of Finance 65(4), 1369-1407",
            "url": "https://doi.org/10.1111/j.1540-6261.2010.01573.x",
            "scope_note": "Published historical continuation is a hypothesis; this is a current-period test on SIP bars, not inherited performance evidence.",
        },
        "data": {
            "provider": source_fetch_manifest.get("provider", "unknown"),
            "source_interval": source_interval,
            "feed": source_fetch_manifest.get("feed"),
            "roster_sha256": source_fetch_manifest.get("roster_manifest", {}).get("sha256"),
            "resampled_intervals": [15, 30, 390],
            "start": str(sessions.min()),
            "end": str(sessions.max()),
            "sessions": int(n_sessions),
            "symbols": int(len(panels["symbols"])),
            "symbols_sha256": hashlib.sha256(
                "\n".join(panels["symbols"]).encode("utf-8")
            ).hexdigest(),
            "source_sha256": source_manifest.get("sha256"),
            "calendar_sha256": _sha256(calendar_path),
            "complete_30m_symbol_slot_pairs": panels["complete_30m_pairs"],
            "limitations": [
                "current roster applied historically; survivorship and ticker-identity bias remain",
                "15-minute SIP OHLCV bars do not confirm quotes or executable fills",
                "fees are fixed stress assumptions; actual spread and market impact can be larger",
            ],
        },
        "split": {
            "train_sessions": int(validation_start),
            "validation_start": str(sessions[validation_start]),
            "validation_end": str(sessions[test_start - 1]),
            "test_start": str(sessions[test_start]),
            "test_end": str(sessions[-1]),
            "test_sessions": int(n_sessions - test_start),
            "validation_only_mode": bool(args.validation_only),
            "test_block_opened": False,
        },
        "risk": {
            "starting_capital_usd": float(args.capital),
            "daily_entry_cap_usd": float(args.daily_entry_cap),
            "exposure_fraction": float(args.exposure),
            "maximum_gross_leverage": 1.0,
            "shorting": False,
            "selection_fee_bps_per_side": float(args.selection_fee_bps),
            "robust_validation_fee_bps_per_side": ROBUST_EXECUTION_FEE_BPS,
            "robust_validation_entry_delay_minutes": ROBUST_EXECUTION_DELAY_MINUTES,
        },
        "candidate_count": int(len(candidate_rows)),
        "selected_validation_rule": best,
        "validation_evidence": validation_evidence,
        "selection_adjusted_bootstrap": adjusted,
        "validation_fixed_rule_cost_delay_stress": validation_stress,
        "validation_execution_robustness": validation_execution_robustness,
        "validation_gate": {
            "minimum_sharpe": float(args.min_validation_sharpe),
            "minimum_five_session_bootstrap_lower": float(args.min_validation_bootstrap_lower),
            "maximum_selection_adjusted_p": float(args.max_validation_adjusted_p),
            "status": "passed" if not gate_failures else "rejected_before_test",
            "failures": gate_failures,
        },
        "validation_grid_file": str(grid_path),
        "test_scenarios": [],
    }

    test_rows = []
    if _should_open_test(
        gate_failures=gate_failures, validation_only=args.validation_only,
    ):
        slot = int(best["slot_offset_minutes"])
        slot_panel = panels["slot_panels"][slot]
        lookback = int(best["lookback_sessions"])
        sign = 1.0 if best["direction"] == "momentum" else -1.0
        scores = slot_panel["signals"][lookback].to_numpy(dtype=np.float64) * sign
        eligible = slot_panel["eligible"].to_numpy(dtype=bool)
        for delay in args.test_delays_minutes:
            for cost in args.test_cost_bps_per_side:
                daily = replay_candidate(
                    sessions=sessions, scores=scores,
                    entry_prices=slot_panel["entry_prices"][delay].to_numpy(dtype=np.float64),
                    exit_prices=slot_panel["exit_prices"].to_numpy(dtype=np.float64),
                    eligible=eligible, start=test_start, stop=n_sessions,
                    top_k=int(best["top_k"]), starting_capital=args.capital,
                    daily_entry_cap=args.daily_entry_cap, exposure=args.exposure,
                    fee_bps_per_side=cost,
                )
                returns = daily.daily_return.to_numpy(dtype=np.float64)
                evidence = analyze_return_stream(
                    returns, replicates=args.bootstrap_replicates,
                    bootstrap_seed=args.bootstrap_seed + delay + int(cost * 10),
                    sharpe_threshold=1.5, block_days=(1, 5, 20),
                )
                summary = _summary(daily)
                result["test_scenarios"].append({
                    "entry_delay_minutes": int(delay),
                    "fee_bps_per_side": float(cost),
                    **summary,
                    "statistical_evidence": evidence,
                })
                daily["entry_delay_minutes"] = int(delay)
                daily["fee_bps_per_side"] = float(cost)
                test_rows.append(daily)
        test_path = output_path.with_name(output_path.stem + "_test_daily.csv")
        pd.concat(test_rows, ignore_index=True).to_csv(test_path, index=False)
        result["test_daily_file"] = str(test_path)
        result["split"]["test_block_opened"] = True
    else:
        result["test_daily_file"] = None

    output_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({
        "output": str(output_path),
        "validation_gate": result["validation_gate"],
        "selected_validation_rule": best,
        "selection_adjusted_bootstrap": adjusted,
        "validation_fixed_rule_cost_delay_stress": validation_stress,
        "test_scenarios": [
            {
                "entry_delay_minutes": row["entry_delay_minutes"],
                "fee_bps_per_side": row["fee_bps_per_side"],
                "annualized_sharpe": row["annualized_sharpe"],
                "terminal_return_pct": row["terminal_return_pct"],
                "max_drawdown_pct": row["max_drawdown_pct"],
            }
            for row in result["test_scenarios"]
        ],
    }, indent=2))
    return result


def _comma_ints(value: str, *, name: str, maximum: int | None = None) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated integers") from exc
    if not values or len(set(values)) != len(values) or min(values) < 0:
        raise argparse.ArgumentTypeError(f"{name} must be unique nonnegative integers")
    if maximum is not None and max(values) > maximum:
        raise argparse.ArgumentTypeError(f"{name} values must be at most {maximum}")
    return values


def _comma_floats(value: str, *, name: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} must be comma-separated numbers") from exc
    if not values or not all(math.isfinite(item) for item in values) or min(values) < 0:
        raise argparse.ArgumentTypeError(f"{name} must contain finite nonnegative values")
    if len(set(values)) != len(values) or max(values) >= 10_000:
        raise argparse.ArgumentTypeError(f"{name} values must be unique and below 10000")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--calendar", required=True)
    parser.add_argument("--output", default="results/intraday_slot_momentum.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--daily-entry-cap", type=float, default=100_000.0)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--min-price", type=float, default=5.0)
    parser.add_argument("--min-dollar-adv", type=float, default=10_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--selection-fee-bps", type=float, default=5.0)
    parser.add_argument("--test-cost-bps-per-side", default="1,5,10,25")
    parser.add_argument("--test-delays-minutes", default="0,15")
    parser.add_argument("--min-validation-sharpe", type=float, default=1.5)
    parser.add_argument("--min-validation-bootstrap-lower", type=float, default=0.0)
    parser.add_argument("--max-validation-adjusted-p", type=float, default=0.05)
    parser.add_argument(
        "--validation-only", action="store_true",
        help="stop after validation diagnostics even if the evidence gate passes",
    )
    parser.add_argument("--validation-bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261231)
    args = parser.parse_args()
    try:
        args.test_cost_bps_per_side = _comma_floats(
            args.test_cost_bps_per_side, name="test costs",
        )
        args.test_delays_minutes = _comma_ints(
            args.test_delays_minutes, name="test delays", maximum=15,
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if (not math.isfinite(args.capital) or args.capital <= 0
            or not math.isfinite(args.daily_entry_cap) or args.daily_entry_cap <= 0
            or not math.isfinite(args.exposure) or not 0 < args.exposure <= 1
            or not math.isfinite(args.min_price) or args.min_price < 0
            or not math.isfinite(args.min_dollar_adv) or args.min_dollar_adv < 0
            or args.adv_sessions < 1 or not 0 <= args.selection_fee_bps < 10_000
            or not math.isfinite(args.selection_fee_bps)):
        parser.error("capital, exposure, liquidity, or selection-fee assumptions are invalid")
    if (args.validation_bootstrap_replicates < 100 or args.bootstrap_replicates < 100
            or not 0 <= args.max_validation_adjusted_p <= 1
            or not math.isfinite(args.min_validation_sharpe)
            or not math.isfinite(args.min_validation_bootstrap_lower)):
        parser.error("validation thresholds and bootstrap replicate counts are invalid")
    run(args)


if __name__ == "__main__":
    main()

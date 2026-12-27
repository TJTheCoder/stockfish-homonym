"""Causal, long-only factor controls for broad-universe Stockfish RL research.

These are benchmark/diagnostic policies. The RL policy is evaluated against
them with identical daily prices, date splits, and transaction-cost accounting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_large_universe import load_or_download_large_universe


def _capped_simplex(values: np.ndarray, cap: float = 0.10) -> np.ndarray:
    """Normalize positive scores to one with a genuine per-name upper bound."""
    weights = np.asarray(values, dtype=float)
    weights = np.maximum(weights, 0.0)
    if weights.size == 0 or weights.sum() <= 0:
        return weights
    weights /= weights.sum()
    if len(weights) * cap < 1.0 - 1e-12:
        cap = 1.0 / len(weights)
    for _ in range(len(weights) + 1):
        over = weights > cap + 1e-12
        if not over.any():
            break
        excess = float((weights[over] - cap).sum())
        weights[over] = cap
        available = ~over
        if not available.any():
            break
        base = weights[available].sum()
        if base > 0:
            weights[available] += excess * weights[available] / base
        else:
            weights[available] += excess / available.sum()
    return weights / weights.sum()


def portfolio_frame(prices: pd.DataFrame, symbols: list[str], *, start: int, stop: int,
                    top_k: int | None, rebalance_every: int = 21,
                    momentum_lookback: int = 252, skip_recent: int = 21,
                    inverse_vol: bool = True, trend_filter: bool = True,
                    target_vol: float = 0.12, fixed_exposure: float | None = None,
                    fee_bps: float = 5.0) -> pd.DataFrame:
    """Simulate causal monthly momentum with optional volatility/trend controls.

    Decisions use information through close[t] and earn returns t to t+1.
    Exposure stays in [0, 1]; there is no leverage or shorting. Costs are
    charged on absolute traded notional at each target change.
    """
    names = list(dict.fromkeys(symbols))
    close = prices.reindex(columns=names).to_numpy(dtype=float)
    dates = pd.DatetimeIndex(prices.index)
    if not (0 <= start < stop < len(prices)):
        raise ValueError("Invalid [start, stop] indices")
    spy = prices["SPY"].to_numpy(dtype=float)
    log_spy = np.log(np.where(spy > 0, spy, np.nan))
    spy_vol = pd.Series(log_spy).diff().rolling(20).std().to_numpy() * np.sqrt(252.0)
    spy_sma = pd.Series(spy).rolling(200).mean().to_numpy()
    logp = np.log(np.where(close > 0, close, np.nan))
    # Twelve-minus-one-month momentum: both endpoints are available at close[t].
    momentum = np.roll(logp, skip_recent, axis=0) - np.roll(logp, momentum_lookback, axis=0)
    momentum[:momentum_lookback] = np.nan
    daily_logret = np.diff(logp, axis=0, prepend=np.full((1, len(names)), np.nan))
    vol = pd.DataFrame(daily_logret).rolling(63, min_periods=55).std().to_numpy() * np.sqrt(252.0)

    asset_value = np.zeros(len(names), dtype=np.float64)
    cash = 1.0
    equity = 1.0
    peak = 1.0
    current_target = np.zeros(len(names), dtype=np.float64)
    rows = []
    fee_rate = fee_bps / 10_000.0
    for t in range(start, stop):
        do_rebalance = (t - start) % max(1, rebalance_every) == 0
        if do_rebalance:
            valid = np.isfinite(momentum[t]) & np.isfinite(vol[t]) & (vol[t] > 0) & np.isfinite(close[t])
            candidates = np.flatnonzero(valid)
            if len(candidates):
                order = candidates[np.argsort(momentum[t, candidates])[::-1]]
                selected = order[:min(len(order), top_k)] if top_k else order
                if inverse_vol:
                    raw = 1.0 / np.maximum(vol[t, selected], 1e-4)
                else:
                    raw = np.ones(len(selected), dtype=float)
                conditional = _capped_simplex(raw, cap=0.10)
                exposure = 1.0 if fixed_exposure is None else float(np.clip(fixed_exposure, 0.0, 1.0))
                if fixed_exposure is not None:
                    pass
                elif trend_filter and (not np.isfinite(spy_sma[t]) or spy[t] <= spy_sma[t]):
                    exposure = 0.0
                elif np.isfinite(spy_vol[t]) and spy_vol[t] > 1e-6:
                    exposure = min(1.0, target_vol / spy_vol[t])
                new_target = np.zeros(len(names), dtype=float)
                new_target[selected] = conditional * exposure
            else:
                selected = np.array([], dtype=int)
                exposure = 0.0
                new_target = np.zeros(len(names), dtype=float)
            target_values = new_target * equity
            turnover = np.abs(target_values - asset_value).sum() / max(equity, 1e-12)
            cost = turnover * fee_rate * equity
            equity_after_cost = max(1e-12, equity - cost)
            target_values = new_target * equity_after_cost
            cash = equity_after_cost - target_values.sum()
            asset_value = target_values
            equity = equity_after_cost
            current_target = new_target
        else:
            turnover = cost = 0.0
            exposure = float(asset_value.sum() / max(equity, 1e-12))
        returns = np.divide(close[t + 1], close[t], out=np.ones(len(names)), where=(close[t] > 0) & np.isfinite(close[t + 1])) - 1.0
        asset_value *= 1.0 + np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=-0.999)
        equity_prev = equity
        equity = cash + asset_value.sum()
        daily_ret = equity / max(equity_prev, 1e-12) - 1.0
        peak = max(peak, equity)
        rows.append({"date": dates[t + 1], "equity": equity, "daily_return": daily_ret,
                     "turnover": turnover, "cost": cost, "exposure": asset_value.sum() / max(equity, 1e-12),
                     "holdings": int((asset_value > 1e-10).sum()), "selected_count": int((current_target > 1e-10).sum()),
                     "drawdown": equity / peak - 1.0})
    return pd.DataFrame(rows).set_index("date")


def evaluate_large_universe(root: str | Path, output: str | Path, *, refresh: bool = False,
                            fee_bps: float = 5.0) -> pd.DataFrame:
    roster, prices, manifest = load_or_download_large_universe(root, refresh=refresh)
    prices = prices.dropna(axis=1, how="all").sort_index()
    roster = roster[roster.ticker.isin(prices.columns)].copy()
    n = len(prices)
    train_end, val_end = int(n * .6), int(n * .8)
    configurations = [
        ("EW_SP500_CURRENT_100pct", "equal", None, False, False, 1.00),
        ("EW_SP500_CURRENT_75pct", "equal75", None, False, False, 0.75),
        ("MOM8_EQUAL_75pct_5d", "fixed_factor", 8, False, False, 0.75),
        ("MOM8_INVOL_75pct_5d", "fixed_factor", 8, True, False, 0.75),
        ("MOM8_120D_EQUAL_75pct_5d", "fixed_factor120", 8, False, False, 0.75),
        ("MOM20_INVOL_TREND_VOL12", "factor", 20, True, True, .12),
        ("MOM40_EQUAL_TREND_VOL12", "factor", 40, False, True, .12),
        ("MOM20_EQUAL_NO_TREND", "factor", 20, False, False, .12),
        ("MOM40_INVOL_NO_TREND", "factor", 40, True, False, .12),
    ]
    records, frames = [], {}
    sp500 = roster.loc[roster.index_membership.str.contains("S&P 500"), "ticker"].tolist()
    nasdaq = roster.loc[roster.index_membership.str.contains("Nasdaq 100"), "ticker"].tolist()
    universes = {"SP500_CURRENT": sp500}
    if len(nasdaq) >= 95:
        universes["NASDAQ100_CURRENT"] = nasdaq
        universes["SP500_PLUS_NASDAQ100"] = roster.ticker.tolist()
    for split_name, left, right in (("train", 300, train_end), ("validation", train_end, val_end), ("test", val_end, n - 1)):
        if right <= left:
            continue
        # Train is included for reproducibility and diagnostics, validation is
        # for selection only, and the final block is a single chronological test.
        base_configs = configurations if split_name != "test" else configurations
        for strategy, kind, top_k, inv, trend, targ in base_configs:
            for uni_name, symbols in universes.items():
                if kind == "equal":
                    panel = portfolio_frame(prices, symbols, start=left, stop=right, top_k=None,
                                            rebalance_every=21, inverse_vol=False, trend_filter=False,
                                            target_vol=targ, fee_bps=fee_bps)
                elif kind == "equal75":
                    panel = portfolio_frame(prices, symbols, start=left, stop=right, top_k=None,
                                            rebalance_every=21, inverse_vol=False, trend_filter=False,
                                            fixed_exposure=targ, fee_bps=fee_bps)
                else:
                    panel = portfolio_frame(prices, symbols, start=left, stop=right, top_k=top_k,
                                            rebalance_every=5 if kind.startswith("fixed_factor") else 21,
                                            inverse_vol=inv, trend_filter=trend,
                                            fixed_exposure=targ if kind.startswith("fixed_factor") else None,
                                            momentum_lookback=120 if kind == "fixed_factor120" else 252,
                                            skip_recent=0 if kind == "fixed_factor120" else 21,
                                            target_vol=targ, fee_bps=fee_bps)
                metrics = performance_metrics(panel)
                records.append({"iteration": strategy, "universe": uni_name, "split": split_name,
                                "fee_bps": fee_bps, **metrics,
                                "mean_exposure": float(panel.exposure.mean()),
                                "mean_selected": float(panel.selected_count.mean()),
                                "mean_holdings": float(panel.holdings.mean())})
                if split_name == "test":
                    frames[(strategy, uni_name)] = panel
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(records)
    result.to_csv(output / "iteration_metrics.csv", index=False)
    for (strategy, universe), panel in frames.items():
        panel.to_csv(output / f"daily_{strategy}_{universe}.csv.gz", compression="gzip")
    (output / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "experiment_config.json").write_text(json.dumps({
        "frequency": "daily observations; target rebalances every 21 trading days",
        "momentum_lookback": 252, "momentum_skip_recent": 21,
        "volatility_lookback": 63, "top_k_variants": [20, 40],
        "max_conditional_single_name_weight": 0.10,
        "market_filter": "SPY close above trailing 200-session SMA",
        "volatility_target_annual": 0.12, "fees_bps": fee_bps,
        "split": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "survivorship_bias": "current S&P 500 roster applied to full history",
    }, indent=2) + "\n")
    result.loc[result.split.eq("test")].sort_values("sharpe", ascending=False).to_csv(output / "test_ranking.csv", index=False)
    if frames:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
        ranked = result.loc[(result.split == "test") & (result.universe == "SP500_CURRENT")].sort_values("sharpe", ascending=False)
        for row in ranked.itertuples():
            key = (row.iteration, row.universe)
            if key in frames:
                panel = frames[key]
                axes[0].plot(panel.index, panel.equity, label=f"{row.iteration} (Sharpe {row.sharpe:.2f})")
                axes[1].plot(panel.index, panel.drawdown, label=row.iteration)
        axes[0].set_title("Broad-universe current-constituent factor controls — chronological test")
        axes[0].set_ylabel("Portfolio value (start = 1)")
        axes[1].set_ylabel("Drawdown")
        axes[1].set_xlabel("Date")
        axes[0].legend(fontsize=8)
        axes[1].grid(alpha=.25)
        fig.savefig(output / "test_equity_and_drawdown.png", dpi=160)
        plt.close(fig)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/us_large_universe")
    p.add_argument("--output", default="results/large_universe_factor")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--fee-bps", type=float, default=5.0)
    args = p.parse_args()
    result = evaluate_large_universe(args.data, args.output, refresh=args.refresh, fee_bps=args.fee_bps)
    print(result.loc[result.split.eq("test")].sort_values("sharpe", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()

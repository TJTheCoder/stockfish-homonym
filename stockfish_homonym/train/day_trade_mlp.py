"""Train a small nonlinear day-trade scorer and select it chronologically."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from stockfish_homonym.backtest import performance_metrics
from stockfish_homonym.data_intraday import intraday_panels, load_intraday_bars
from stockfish_homonym.env.day_trade_env import DayTradePortfolioEnv
from stockfish_homonym.env.intraday_env import make_static_membership
from stockfish_homonym.train.day_trade_ridge import _run_split
from stockfish_homonym.train.day_trade_ridge_sweep import (
    GATE_WINDOWS,
    TOP_K_VALUES,
    _daily_metrics,
    _liquidity_mask,
    _validation_arrays,
)
from stockfish_homonym.train.intraday_manager import _bootstrap_sharpe, _rolling_sharpe_summary


class StockScorer(nn.Module):
    def __init__(self, feature_count: int, hidden: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(feature_count, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def _predict(model: StockScorer, values: np.ndarray, batch_size: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start:start + batch_size])
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)


def _daily_frame(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.copy()
    frame["session"] = pd.to_datetime(frame.fill_timestamp).dt.normalize()
    daily = frame.groupby("session", sort=True).agg(
        daily_return=("daily_return", "last"), turnover=("turnover", "sum"),
        transaction_cost=("transaction_cost", "sum"),
    )
    daily["equity"] = (1.0 + daily.daily_return).cumprod()
    daily["drawdown"] = daily.equity / daily.equity.cummax().clip(lower=1.0) - 1.0
    return daily


def run(args) -> dict:
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    frame, manifest = load_intraday_bars(args.bars, regular_hours_only=True)
    if manifest.get("fetch_manifest", {}).get("interval") != "1d":
        raise ValueError("Daily MLP research requires daily OHLCV bars")
    symbols = sorted(set(frame.symbol) - {args.benchmark.upper()})
    timestamps, panels = intraday_panels(frame, symbols, benchmark=args.benchmark)
    sessions = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
    train_days, validation_days = int(len(sessions) * 0.60), int(len(sessions) * 0.80)
    train_end = int(timestamps.searchsorted(sessions[train_days]))
    validation_start = int(timestamps.searchsorted(sessions[train_days]))
    validation_stop = int(timestamps.searchsorted(sessions[validation_days]))
    decision_start = max(0, validation_start - 1)
    stop_index = validation_stop - 1
    capacity = max(768, len(symbols)) if args.capacity <= 0 else args.capacity
    if len(symbols) > capacity:
        raise ValueError(f"Input contains {len(symbols)} stocks but capacity is {capacity}")
    membership = make_static_membership(symbols, timestamps[0])
    token_ids = {symbol: index + 2 for index, symbol in enumerate(symbols)}
    market = DayTradePortfolioEnv(
        panels["open"], panels["close"], membership, volumes=panels["volume"],
        train_end=train_end, capacity=capacity, benchmark=args.benchmark,
        start_index=0, episode_steps=len(timestamps) - 1, fee_bps=args.fee_bps,
        security_token_ids=token_ids, seed=args.seed,
    )
    features = np.nan_to_num(
        market._stock_market_features.astype(np.float32), nan=0.0,
        posinf=0.0, neginf=0.0,
    )[:-1]
    eligible = market._eligible[:-1].astype(bool)
    count = eligible.sum(axis=1, keepdims=True)[..., None]
    values = np.where(eligible[:, :, None], features, 0.0)
    cross_mean = values.sum(axis=1, keepdims=True) / np.maximum(count, 1)
    cross_variance = np.where(
        eligible[:, :, None], (features - cross_mean) ** 2, 0.0
    ).sum(axis=1, keepdims=True) / np.maximum(count, 1)
    cross = np.nan_to_num(
        (features - cross_mean) / np.maximum(np.sqrt(cross_variance), 1e-5),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    model_features = np.concatenate((features, cross), axis=2).astype(np.float32)
    opens = panels["open"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    closes = panels["close"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    volumes = panels["volume"].reindex(columns=symbols).to_numpy(dtype=np.float64)
    liquidity = _liquidity_mask(
        closes, volumes, args.min_price, args.min_dollar_adv, args.adv_sessions,
    )
    labels = closes[1:] / opens[1:] - 1.0
    valid = eligible & np.isfinite(labels) & np.isfinite(model_features).all(axis=2)
    train_mask = (
        (np.asarray(timestamps[1:].normalize()) < np.datetime64(sessions[train_days]))[:, None]
        & valid & liquidity[:-1]
    )
    training_targets = np.where(train_mask, labels, np.nan)
    daily_median = np.zeros(len(labels), dtype=np.float64)
    for day, row in enumerate(training_targets):
        observed = row[np.isfinite(row)]
        if len(observed):
            daily_median[day] = np.median(observed)
    residual_targets = labels - daily_median[:, None]
    fit_values = model_features[train_mask].astype(np.float32)
    fit_targets = residual_targets[train_mask].astype(np.float32)
    clip_bounds = np.quantile(fit_targets, [0.01, 0.99])
    fit_targets = np.clip(fit_targets, clip_bounds[0], clip_bounds[1])
    feature_mean = fit_values.mean(axis=0)
    feature_std = np.maximum(fit_values.std(axis=0), 1e-5)
    target_mean = float(fit_targets.mean())
    target_std = max(float(fit_targets.std()), 1e-5)
    fit_values = ((fit_values - feature_mean) / feature_std).astype(np.float32)
    fit_targets = ((fit_targets - target_mean) / target_std).astype(np.float32)
    sample_count = min(args.max_train_samples, len(fit_targets))
    sample_indices = rng.choice(len(fit_targets), size=sample_count, replace=False)
    train_x = torch.from_numpy(np.ascontiguousarray(fit_values[sample_indices]))
    train_y = torch.from_numpy(np.ascontiguousarray(fit_targets[sample_indices]))
    del fit_values, fit_targets

    model = StockScorer(model_features.shape[-1], args.hidden, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    checkpoints = set(args.checkpoints)
    validation_decisions = np.arange(decision_start, stop_index, dtype=np.int64)
    rows, best = [], None
    best_state = None
    validation_features = (
        (model_features[validation_decisions] - feature_mean) / feature_std
    ).reshape(-1, model_features.shape[-1]).astype(np.float32)
    validation_predictions = np.zeros((len(timestamps) - 1, len(symbols)), dtype=np.float32)
    spy = panels["close"][args.benchmark.upper()]

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(train_x))
        epoch_loss = 0.0
        batches = 0
        for start in range(0, len(train_x), args.batch_size):
            indices = permutation[start:start + args.batch_size]
            prediction = model(train_x[indices])
            loss = loss_fn(prediction, train_y[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach())
            batches += 1
        print(f"epoch={epoch} loss={epoch_loss / max(batches, 1):.6f}", flush=True)
        if epoch not in checkpoints:
            continue
        raw = _predict(model, validation_features, args.batch_size).reshape(
            len(validation_decisions), len(symbols)
        )
        validation_predictions[:] = 0.0
        validation_predictions[validation_decisions] = raw
        epoch_best = None
        for side in (1, -1):
            for top_k in TOP_K_VALUES:
                for gate in GATE_WINDOWS:
                    returns, turnover = _validation_arrays(
                        market, opens, closes, liquidity, validation_predictions, spy,
                        top_k=top_k, side=side, gate_window=gate,
                        exposure=args.exposure, fee_bps=args.fee_bps,
                        decision_start=decision_start, stop_index=stop_index,
                        weight_mode="equal",
                    )
                    metrics = _daily_metrics(returns, turnover)
                    row = {
                        "epoch": epoch, "side": "long" if side > 0 else "reverse",
                        "top_k": top_k, "spy_sma_sessions": gate,
                        "validation_sharpe": metrics["sharpe"],
                        "validation_return_pct": metrics["total_return_pct"],
                        "validation_max_drawdown_pct": metrics["max_drawdown_pct"],
                    }
                    rows.append(row)
                    if epoch_best is None or row["validation_sharpe"] > epoch_best["validation_sharpe"]:
                        epoch_best = row
        if best is None or epoch_best["validation_sharpe"] > best["validation_sharpe"]:
            best = epoch_best
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    if best is None or best_state is None:
        raise ValueError("At least one checkpoint epoch is required")
    model.load_state_dict(best_state)
    test_anchor = int(timestamps.searchsorted(sessions[validation_days])) - 1
    test_decisions = np.arange(test_anchor, len(timestamps) - 1, dtype=np.int64)
    test_features = (
        (model_features[test_decisions] - feature_mean) / feature_std
    ).reshape(-1, model_features.shape[-1]).astype(np.float32)
    test_predictions = _predict(model, test_features, args.batch_size).reshape(
        len(test_decisions), len(symbols)
    )
    predictions = np.zeros((len(timestamps) - 1, len(symbols)), dtype=np.float32)
    selected_validation_features = (
        (model_features[validation_decisions] - feature_mean) / feature_std
    ).reshape(-1, model_features.shape[-1]).astype(np.float32)
    selected_validation_predictions = _predict(
        model, selected_validation_features, args.batch_size
    ).reshape(len(validation_decisions), len(symbols))
    predictions[validation_decisions] = selected_validation_predictions
    predictions[test_decisions] = test_predictions
    side = 1 if best["side"] == "long" else -1
    exact_kwargs = dict(
        top_k=int(best["top_k"]), side=side, exposure=args.exposure,
        spy_sma_sessions=int(best["spy_sma_sessions"]), fee_bps=args.fee_bps,
        capacity=capacity, weight_mode="equal",
    )
    validation_raw = _run_split(
        panels["open"], panels["close"], panels["volume"], symbols, predictions, liquidity,
        train_end=train_end, first_session=sessions[train_days],
        last_session=sessions[validation_days], seed=args.seed + 40_000,
        **exact_kwargs,
    )
    test_raw = _run_split(
        panels["open"], panels["close"], panels["volume"], symbols, predictions, liquidity,
        train_end=train_end, first_session=sessions[validation_days], last_session=sessions[-1],
        seed=args.seed + 50_000, **exact_kwargs,
    )
    validation_daily = _daily_frame(validation_raw)
    test_daily = _daily_frame(test_raw)
    exact_validation_metrics = performance_metrics(validation_daily)
    if not np.isclose(
        exact_validation_metrics["sharpe"], best["validation_sharpe"],
        rtol=0.0, atol=1e-6,
    ):
        raise RuntimeError("Vectorized MLP validation disagrees with exact environment replay")
    test_metrics = performance_metrics(test_daily)
    result = {
        "protocol": "CPU MLP fit on first 60%; epoch, side, top-k, and trend gate selected on validation; exact environment test replay",
        "selected_validation_rule": best,
        "validation": exact_validation_metrics,
        "fee_bps_per_side": args.fee_bps,
        "liquidity": {"min_price": args.min_price, "min_dollar_adv": args.min_dollar_adv,
                      "adv_sessions": args.adv_sessions},
        "training": {"samples": int(sample_count), "epochs": args.epochs,
                     "checkpoints": sorted(checkpoints), "hidden": args.hidden,
                     "dropout": args.dropout, "seed": args.seed},
        "test": test_metrics,
        "test_sharpe_block_bootstrap_5session": _bootstrap_sharpe(test_daily.daily_return),
        "test_63session_rolling_sharpe": _rolling_sharpe_summary(test_daily.daily_return),
        "data_manifest": manifest,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("validation_sharpe", ascending=False).to_csv(
        output.with_name(output.stem + "_grid.csv"), index=False
    )
    validation_daily.to_csv(output.with_name(output.stem + "_validation_daily.csv"))
    test_daily.to_csv(output.with_name(output.stem + "_test_daily.csv"))
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    torch.save({
        "state_dict": best_state,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "target_mean": target_mean,
        "target_std": target_std,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "selected_validation_rule": best,
    }, output.with_suffix(".pt"))
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars", required=True)
    parser.add_argument("--output", default="results/daytrade_mlp.json")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--capacity", type=int, default=0)
    parser.add_argument("--min-price", type=float, default=1.0)
    parser.add_argument("--min-dollar-adv", type=float, default=1_000_000.0)
    parser.add_argument("--adv-sessions", type=int, default=20)
    parser.add_argument("--fee-bps", type=float, default=5.0)
    parser.add_argument("--exposure", type=float, default=0.75)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--checkpoints", type=lambda value: tuple(int(x) for x in value.split(",")),
                        default=(2, 3, 5))
    parser.add_argument("--max-train-samples", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if args.epochs < 1 or any(epoch < 1 or epoch > args.epochs for epoch in args.checkpoints):
        parser.error("checkpoint epochs must be inside the training epoch range")
    if (args.hidden < 1 or args.max_train_samples < 100 or args.batch_size < 1
            or args.cpu_threads < 1 or not 0 <= args.dropout < 1):
        parser.error("training dimensions and dropout are invalid")
    if not 0 <= args.exposure <= 1 or args.fee_bps < 0:
        parser.error("exposure must be in [0, 1] and fee-bps non-negative")
    run(args)


if __name__ == "__main__":
    main()

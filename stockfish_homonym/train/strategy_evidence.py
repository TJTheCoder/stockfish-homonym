"""Statistical diagnostics for saved daily strategy returns.

The outputs describe the supplied historical return streams. Bootstrap and
PSR/DSR-style values do not correct an undocumented strategy search or prove
that future returns will match this sample.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


TRADING_DAYS = 252


def annualized_sharpe(returns: np.ndarray) -> float:
    returns = np.asarray(returns, dtype=np.float64)
    if returns.size < 2:
        return 0.0
    deviation = float(np.std(returns, ddof=1))
    return float(np.mean(returns) / deviation * math.sqrt(TRADING_DAYS)) if deviation else 0.0


def probabilistic_sharpe(
    observed_annual_sharpe: float,
    benchmark_annual_sharpe: float,
    observations: int,
    skewness: float,
    pearson_kurtosis: float,
) -> float:
    """Bailey-López de Prado PSR under its return-distribution assumptions."""
    if observations < 2:
        return float("nan")
    observed = observed_annual_sharpe / math.sqrt(TRADING_DAYS)
    benchmark = benchmark_annual_sharpe / math.sqrt(TRADING_DAYS)
    variance = 1.0 - skewness * observed + (pearson_kurtosis - 1.0) * observed**2 / 4.0
    if not math.isfinite(variance) or variance <= 0:
        return float("nan")
    z_score = (observed - benchmark) * math.sqrt(observations - 1) / math.sqrt(variance)
    return 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))


def hac_annualized_sharpe(returns: np.ndarray, max_lag: int = 20) -> float:
    """Sharpe using Bartlett/Newey-West long-run variance through max_lag."""
    values = np.asarray(returns, dtype=np.float64)
    if values.size < 2:
        return 0.0
    centered = values - np.mean(values)
    n = values.size
    long_run_variance = float(np.dot(centered, centered) / n)
    for lag in range(1, min(int(max_lag), n - 1) + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - lag / (max_lag + 1.0)
        long_run_variance += 2.0 * weight * covariance
    if long_run_variance <= 0:
        return 0.0
    return float(np.mean(values) / math.sqrt(long_run_variance) * math.sqrt(TRADING_DAYS))


def block_bootstrap_sharpe(
    returns: np.ndarray,
    *,
    block_days: int,
    replicates: int,
    threshold: float,
    rng: np.random.Generator,
) -> dict[str, float | int | list[float]]:
    """Moving-block bootstrap of Sharpe and terminal wealth."""
    values = np.asarray(returns, dtype=np.float64)
    n = values.size
    block = int(block_days)
    if block < 1 or block > n:
        raise ValueError("block_days must be between one and the return count")
    blocks = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(int(replicates), blocks))
    indices = (starts[:, :, None] + np.arange(block)).reshape(int(replicates), -1)[:, :n]
    samples = values[indices]
    means = samples.mean(axis=1)
    deviations = samples.std(axis=1, ddof=1)
    sharpes = np.divide(
        means * math.sqrt(TRADING_DAYS), deviations,
        out=np.zeros_like(means), where=deviations > 0,
    )
    terminal_returns = np.prod(1.0 + samples, axis=1) - 1.0
    return {
        "replicates": int(replicates),
        "block_days": block,
        "sharpe_ci95": [float(x) for x in np.quantile(sharpes, [0.025, 0.975])],
        "bootstrap_probability_sharpe_at_least_threshold": float(np.mean(sharpes >= threshold)),
        "bootstrap_probability_positive_terminal_return": float(np.mean(terminal_returns > 0)),
        "terminal_return_ci95_pct": [float(x * 100.0) for x in np.quantile(terminal_returns, [0.025, 0.975])],
    }


def wilson_interval(successes: int, observations: int, confidence_z: float = 1.959963984540054) -> list[float]:
    if observations < 1:
        return [float("nan"), float("nan")]
    p = successes / observations
    z2 = confidence_z**2
    denominator = 1.0 + z2 / observations
    center = (p + z2 / (2.0 * observations)) / denominator
    half = confidence_z * math.sqrt(
        p * (1.0 - p) / observations + z2 / (4.0 * observations**2)
    ) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def analyze_return_stream(
    raw_returns: np.ndarray,
    *,
    replicates: int = 10_000,
    bootstrap_seed: int = 7,
    sharpe_threshold: float = 1.5,
    block_days: tuple[int, ...] = (1, 5, 20),
) -> dict:
    """Report descriptive Sharpe evidence for one saved daily return stream."""
    returns = np.asarray(raw_returns, dtype=np.float64)
    if returns.ndim != 1 or returns.size < 2 or not np.isfinite(returns).all():
        raise ValueError("daily returns must be a finite one-dimensional array with at least two values")
    if replicates < 100:
        raise ValueError("replicates must be at least 100")
    if not block_days or any(int(block) < 1 or int(block) > returns.size for block in block_days):
        raise ValueError("bootstrap block lengths must be between one and the return count")
    mean = float(np.mean(returns))
    deviation = float(np.std(returns, ddof=1))
    annual_sharpe = annualized_sharpe(returns)
    equity = np.cumprod(1.0 + returns)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    skewness = float(np.mean(((returns - mean) / max(deviation, 1e-15)) ** 3))
    pearson_kurtosis = float(np.mean(((returns - mean) / max(deviation, 1e-15)) ** 4))
    downside_deviation = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
    negative = returns[returns < 0.0]
    positive = returns[returns > 0.0]
    rng = np.random.default_rng(bootstrap_seed)
    bootstraps = {
        str(block): block_bootstrap_sharpe(
            returns, block_days=int(block), replicates=replicates,
            threshold=sharpe_threshold, rng=rng,
        )
        for block in block_days
    }
    return {
        "observations": int(returns.size),
        "target_annualized_sharpe": float(sharpe_threshold),
        "annualized_sharpe": annual_sharpe,
        "hac_lag20_annualized_sharpe": hac_annualized_sharpe(returns, 20),
        "iid_psr_probability_sharpe_above_zero": probabilistic_sharpe(
            annual_sharpe, 0.0, returns.size, skewness, pearson_kurtosis,
        ),
        "iid_psr_probability_sharpe_at_least_target": probabilistic_sharpe(
            annual_sharpe, sharpe_threshold, returns.size, skewness, pearson_kurtosis,
        ),
        "terminal_return_pct": float((equity[-1] - 1.0) * 100.0),
        "max_drawdown_pct": float(np.min(equity / peaks - 1.0) * 100.0),
        "annualized_volatility_pct": float(deviation * math.sqrt(TRADING_DAYS) * 100.0),
        "sortino_ratio": float(mean / downside_deviation * math.sqrt(TRADING_DAYS))
        if downside_deviation > 0.0 else None,
        "profit_factor": float(np.sum(positive) / abs(np.sum(negative)))
        if negative.size else None,
        "positive_day_fraction": float(np.mean(returns > 0.0)),
        "worst_day_return_pct": float(np.min(returns) * 100.0),
        "best_day_return_pct": float(np.max(returns) * 100.0),
        "skewness": skewness,
        "pearson_kurtosis": pearson_kurtosis,
        "ruined": bool(np.any(returns <= -1.0 + 1e-10)),
        "block_bootstrap": bootstraps,
        "method_notes": {
            "block_bootstrap": "Moving-block intervals are conditional on this one saved history and do not correct selection or regime change.",
            "psr": "IID-moment PSR; it does not correct dependence or strategy selection.",
            "hac": "Newey-West/Bartlett long-run variance through 20 daily lags.",
        },
    }


def _read_daily_returns(results_dir: Path, seed: int) -> np.ndarray:
    directory = results_dir / f"amago_common_seed{seed}"
    compressed = directory / "test_daily_policy.csv.gz"
    plain = directory / "test_daily_policy.csv"
    path = compressed if compressed.exists() else plain
    if not path.exists():
        raise FileNotFoundError(f"No test daily returns for seed {seed}: {path}")
    frame = pd.read_csv(path)
    if "daily_return" not in frame:
        raise ValueError(f"{path} has no daily_return column")
    returns = frame.daily_return.to_numpy(dtype=np.float64)
    if returns.size < 2 or not np.isfinite(returns).all():
        raise ValueError(f"{path} has too few or non-finite returns")
    return returns


def analyze_returns(
    returns_by_seed: dict[int, np.ndarray],
    *,
    replicates: int = 10_000,
    bootstrap_seed: int = 7,
    sharpe_threshold: float = 1.5,
    block_days: tuple[int, ...] = (1, 5, 20),
    artifact_count_proxy: int = 383,
) -> dict:
    rng = np.random.default_rng(bootstrap_seed)
    seed_reports = []
    sharpe_values = []
    for seed, raw_returns in sorted(returns_by_seed.items()):
        returns = np.asarray(raw_returns, dtype=np.float64)
        n = returns.size
        mean = float(np.mean(returns))
        deviation = float(np.std(returns, ddof=1))
        annual_sharpe = annualized_sharpe(returns)
        equity = np.cumprod(1.0 + returns)
        peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
        drawdown = equity / peaks - 1.0
        skewness = float(np.mean(((returns - mean) / max(deviation, 1e-15)) ** 3))
        pearson_kurtosis = float(np.mean(((returns - mean) / max(deviation, 1e-15)) ** 4))
        negative = returns[returns < 0]
        positive = returns[returns > 0]
        downside_deviation = float(np.sqrt(np.mean(np.minimum(returns, 0.0) ** 2)))
        ruined = bool(np.any(returns <= -1.0 + 1e-10))
        bootstraps = {
            str(block): block_bootstrap_sharpe(
                returns, block_days=block, replicates=replicates,
                threshold=sharpe_threshold, rng=rng,
            )
            for block in block_days
        }
        seed_reports.append({
            "seed": int(seed),
            "observations": int(n),
            "annualized_sharpe": annual_sharpe,
            "hac_lag20_annualized_sharpe": hac_annualized_sharpe(returns, 20),
            "iid_psr_probability_sharpe_above_zero": probabilistic_sharpe(
                annual_sharpe, 0.0, n, skewness, pearson_kurtosis,
            ),
            "iid_psr_probability_sharpe_at_least_1_5": probabilistic_sharpe(
                annual_sharpe, sharpe_threshold, n, skewness, pearson_kurtosis,
            ),
            "terminal_return_pct": float((equity[-1] - 1.0) * 100.0),
            "max_drawdown_pct": float(np.min(drawdown) * 100.0),
            "annualized_volatility_pct": float(deviation * math.sqrt(TRADING_DAYS) * 100.0),
            "sortino_ratio": float(mean / downside_deviation * math.sqrt(TRADING_DAYS))
            if downside_deviation > 0 else None,
            "profit_factor": float(np.sum(positive) / abs(np.sum(negative)))
            if negative.size else None,
            "positive_day_fraction": float(np.mean(returns > 0)),
            "worst_day_return_pct": float(np.min(returns) * 100.0),
            "best_day_return_pct": float(np.max(returns) * 100.0),
            "skewness": skewness,
            "pearson_kurtosis": pearson_kurtosis,
            "ruined": ruined,
            "block_bootstrap": bootstraps,
        })
        sharpe_values.append(annual_sharpe)

    values = np.asarray(sharpe_values, dtype=np.float64)
    hits = int(np.sum(values >= sharpe_threshold))
    trial_sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    best = max(seed_reports, key=lambda item: item["annualized_sharpe"])
    adjusted_scenarios = {}
    trial_counts = sorted(set((len(seed_reports), 100, int(artifact_count_proxy))))
    euler_gamma = 0.5772156649015329
    for trials in trial_counts:
        if trials <= 1:
            continue
        z1 = NormalDist().inv_cdf(1.0 - 1.0 / trials)
        z2 = NormalDist().inv_cdf(1.0 - 1.0 / (trials * math.e))
        null_max = trial_sd * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
        raw_p = 1.0 - float(best["iid_psr_probability_sharpe_at_least_1_5"])
        adjusted_scenarios[str(trials)] = {
            "assumed_independent_trials": int(trials),
            "seed_sharpe_standard_deviation_used": trial_sd,
            "expected_null_max_annualized_sharpe_scenario": null_max,
            "best_seed_iid_psr_vs_scenario_threshold": probabilistic_sharpe(
                float(best["annualized_sharpe"]), null_max,
                int(best["observations"]), float(best["skewness"]),
                float(best["pearson_kurtosis"]),
            ),
            "bonferroni_adjusted_iid_psr_p_value_for_1_5": min(1.0, trials * raw_p),
        }

    return {
        "target_annualized_sharpe": float(sharpe_threshold),
        "method_notes": {
            "block_bootstrap": "Moving blocks of 1, 5, or 20 sessions; stationary-block assumptions are conditional on this reused history.",
            "psr": "IID-moment PSR; it does not correct dependence or strategy selection.",
            "hac": "Newey-West/Bartlett long-run variance through 20 daily lags; approximate with 502 or fewer observations.",
            "multiple_testing": "The seed count is a lower-bound family; 100 and the JSON artifact count are sensitivity scenarios, not verified independent trial counts. The DSR-style scenario is not a formal DSR because the complete trial-return matrix is unavailable.",
            "ruin": "An observed account ruin dominates resampled Sharpe summaries; bootstrap probabilities are not probabilities of account survival.",
        },
        "across_seeds": {
            "seed_count": int(values.size),
            "mean_seed_sharpe": float(np.mean(values)),
            "median_seed_sharpe": float(np.median(values)),
            "seed_sharpe_sd": trial_sd,
            "runs_at_or_above_target": hits,
            "wilson_95pct_interval_for_hit_fraction": wilson_interval(hits, int(values.size)),
            "wilson_interval_assumption": "Treats seed outcomes as independent Bernoulli draws; they share the same reused market test period, so this interval is descriptive and can understate uncertainty.",
            "profitable_runs": int(sum(item["terminal_return_pct"] > 0 for item in seed_reports)),
            "ruined_runs": int(sum(item["ruined"] for item in seed_reports)),
        },
        "multiple_testing_sensitivity": adjusted_scenarios,
        "seeds": seed_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/daytrade_sp500_nasdaq_listed_5y"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(70, 77)))
    parser.add_argument("--daily-csv", type=Path,
                        help="analyze one CSV return stream instead of the seed sweep")
    parser.add_argument("--daily-return-column", default="daily_return",
                        help="column to analyze when --daily-csv is supplied")
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/daytrade_sp500_nasdaq_listed_5y/statistical_evidence.json"))
    args = parser.parse_args()
    if args.replicates < 100:
        parser.error("--replicates must be at least 100")
    if args.daily_csv is not None:
        frame = pd.read_csv(args.daily_csv)
        if args.daily_return_column not in frame:
            parser.error(f"{args.daily_csv} has no {args.daily_return_column} column")
        report = analyze_return_stream(
            frame[args.daily_return_column].to_numpy(dtype=np.float64),
            replicates=args.replicates, bootstrap_seed=args.bootstrap_seed,
        )
    else:
        returns = {seed: _read_daily_returns(args.results_dir, seed) for seed in args.seeds}
        report = analyze_returns(returns, replicates=args.replicates, bootstrap_seed=args.bootstrap_seed,
                                 artifact_count_proxy=sum(1 for _ in Path("results").rglob("*.json")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = {"output": str(args.output)}
    if args.daily_csv is not None:
        summary.update({key: report[key] for key in
                        ("annualized_sharpe", "hac_lag20_annualized_sharpe",
                         "iid_psr_probability_sharpe_at_least_target", "max_drawdown_pct")})
    else:
        summary.update({"seeds": len(returns), "across_seeds": report["across_seeds"],
                        "multiple_testing_sensitivity": report["multiple_testing_sensitivity"]})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Combinatorial diagnostics for saved, date-aligned strategy returns.

This utility measures one saved candidate subset. It cannot recover runs that
were never written to disk or turn a reused test sample into forward evidence.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median


TRADING_DAYS = 252
CONTROL_MARKERS = ("equal_weight", "random_topk", "momentum")


def _family(path: str) -> str:
    name = path.lower()
    # Existing result folders keep their historical names for reproducibility.
    if "rl_" in name or "amago_" in name:
        return "reinforcement_learning"
    if "factor_" in name:
        return "factor"
    if "side_" in name:
        return "side"
    if "ridge" in name or "daily_mlp" in name:
        return "ridge_or_mlp"
    return "other"


def _read_candidate(path: Path) -> tuple[list[str], list[float]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = {str(name).lower(): name for name in (reader.fieldnames or [])}
        date_column = next(
            (fields[name] for name in ("session", "date", "timestamp") if name in fields),
            None,
        )
        return_column = fields.get("daily_return")
        if date_column is None or return_column is None:
            raise ValueError("missing date or daily_return column")
        dates: list[str] = []
        returns: list[float] = []
        for row in reader:
            date = str(row.get(date_column, ""))[:10]
            value = float(row[return_column])
            if not date or not math.isfinite(value):
                raise ValueError("empty date or non-finite daily return")
            dates.append(date)
            returns.append(value)
    if len(dates) < 2 or len(set(dates)) != len(dates):
        raise ValueError("candidate must have at least two unique dated returns")
    if dates != sorted(dates):
        raise ValueError("candidate dates must be strictly chronological")
    return dates, returns


def _return_hash(dates: list[str], returns: list[float]) -> str:
    payload = "\n".join(f"{date},{value:.17g}" for date, value in zip(dates, returns))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def annualized_sharpe(values: list[float]) -> float:
    count = len(values)
    if count < 2:
        return 0.0
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return math.sqrt(TRADING_DAYS) * mean / math.sqrt(variance) if variance > 0 else 0.0


def _path_metrics(values: list[float]) -> dict[str, float | None]:
    equity = 1.0
    peak = 1.0
    max_drawdown = 0.0
    for value in values:
        equity *= 1.0 + value
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = min(max_drawdown, equity / peak - 1.0)
    return {
        "terminal_return_pct": (equity - 1.0) * 100.0,
        "max_drawdown_pct": max_drawdown * 100.0,
    }


def _block_stats(values: list[float], block_count: int) -> list[tuple[int, float, float]]:
    count = len(values)
    return [
        (
            len(values[index * count // block_count : (index + 1) * count // block_count]),
            sum(values[index * count // block_count : (index + 1) * count // block_count]),
            sum(value * value for value in values[index * count // block_count : (index + 1) * count // block_count]),
        )
        for index in range(block_count)
    ]


def _sharpe_from_blocks(stats: list[tuple[int, float, float]], selected: tuple[int, ...]) -> float:
    count = sum(stats[index][0] for index in selected)
    total = sum(stats[index][1] for index in selected)
    squares = sum(stats[index][2] for index in selected)
    if count < 2:
        return 0.0
    variance = max(0.0, (squares - total * total / count) / (count - 1))
    return math.sqrt(TRADING_DAYS) * (total / count) / math.sqrt(variance) if variance > 0 else 0.0


def cscv_pbo(candidate_returns: list[list[float]], block_count: int) -> dict:
    """Calculate CSCV PBO for even, contiguous blocks and a common return panel.

    PBO is the fraction of complementary half-sample splits where the
    in-sample Sharpe winner ranks below the OOS median. OOS ties receive
    mid-ranks; exact in-sample winner ties are averaged with equal weight.
    """
    if block_count < 2 or block_count % 2:
        raise ValueError("block_count must be an even integer of at least two")
    if not candidate_returns or len({len(values) for values in candidate_returns}) != 1:
        raise ValueError("candidate returns must be nonempty and date aligned")
    if len(candidate_returns[0]) < block_count:
        raise ValueError("block_count cannot exceed the session count")
    stats = [_block_stats(values, block_count) for values in candidate_returns]
    half = block_count // 2
    partitions = 0
    below_median = 0.0
    selected_oos = []
    selected_oos_negative = 0.0
    selected_oos_rank = []
    in_sample_tie_partitions = 0
    for in_blocks in combinations(range(block_count), half):
        in_set = set(in_blocks)
        out_blocks = tuple(index for index in range(block_count) if index not in in_set)
        in_sample = [_sharpe_from_blocks(item, in_blocks) for item in stats]
        out_sample = [_sharpe_from_blocks(item, out_blocks) for item in stats]
        best_in_sample = max(in_sample)
        winners = [index for index, value in enumerate(in_sample) if value == best_in_sample]
        in_sample_tie_partitions += int(len(winners) > 1)
        relative_ranks = []
        for chosen_oos in out_sample:
            less = sum(value < chosen_oos for value in out_sample)
            ties = sum(value == chosen_oos for value in out_sample)
            relative_ranks.append((less + 0.5 * ties) / len(out_sample))
        selected_oos.append(sum(out_sample[index] for index in winners) / len(winners))
        selected_oos_negative += sum(out_sample[index] < 0 for index in winners) / len(winners)
        selected_oos_rank.append(
            sum(relative_ranks[index] for index in winners) / len(winners)
        )
        below_median += sum(relative_ranks[index] < 0.5 for index in winners) / len(winners)
        partitions += 1
    sorted_oos = sorted(selected_oos)
    sorted_ranks = sorted(selected_oos_rank)
    return {
        "contiguous_blocks": block_count,
        "partitions": partitions,
        "in_sample_tie_partition_count": in_sample_tie_partitions,
        "pbo_selected_is_winner_below_oos_median": below_median / partitions,
        "fraction_selected_is_winner_with_negative_oos_sharpe": selected_oos_negative / partitions,
        "median_selected_oos_annualized_sharpe": median(sorted_oos),
        "median_selected_oos_relative_rank_best_is_one": median(sorted_ranks),
        "rank_definition": "mid-rank divided by candidate count; 1 is best; PBO counts ranks below 0.5",
        "in_sample_tie_policy": "equal weight over exact in-sample Sharpe ties",
    }


def analyze_candidate_files(
    results_dir: Path,
    block_counts: tuple[int, ...] = (8, 12, 16),
    *,
    tail_sessions: int | None = None,
) -> dict:
    if tail_sessions is not None and tail_sessions < 2:
        raise ValueError("tail_sessions must be at least two")
    raw_candidates: list[tuple[str, list[str], list[float]]] = []
    rejected = Counter()
    rejected_candidates = []
    paths = [*results_dir.rglob("*.csv"), *results_dir.rglob("*.csv.gz")]
    for path in sorted(paths):
        name = path.name.lower()
        if "test_daily" not in name or any(marker in name for marker in CONTROL_MARKERS):
            continue
        relative = path.relative_to(results_dir).as_posix()
        try:
            dates, returns = _read_candidate(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            rejected["schema_or_value_error"] += 1
            rejected_candidates.append({"path": relative, "reason": str(error)})
            continue
        if tail_sessions is not None and len(dates) >= tail_sessions:
            dates = dates[-tail_sessions:]
            returns = returns[-tail_sessions:]
        raw_candidates.append((relative, dates, returns))

    if not raw_candidates:
        raise ValueError(f"No usable test daily return streams under {results_dir}")
    panels: dict[tuple[str, ...], list[tuple[str, list[float]]]] = defaultdict(list)
    for name, dates, returns in raw_candidates:
        panels[tuple(dates)].append((name, returns))
    common_dates, common_panel = max(
        panels.items(), key=lambda item: (len(item[1]), len(item[0]), item[0])
    )
    if len(common_panel) < 2:
        raise ValueError("The largest common-date panel has fewer than two candidates")

    unique: dict[str, dict] = {}
    for name, returns in common_panel:
        fingerprint = _return_hash(list(common_dates), returns)
        if fingerprint not in unique:
            unique[fingerprint] = {"path": name, "aliases": [], "returns": returns, "sha256": fingerprint}
        else:
            unique[fingerprint]["aliases"].append(name)
    candidates = sorted(unique.values(), key=lambda item: item["path"])
    returns_matrix = [item["returns"] for item in candidates]
    half = len(common_dates) // 2
    candidate_reports = []
    for item in candidates:
        values = item["returns"]
        candidate_reports.append({
            "path": item["path"],
            "aliases_collapsed": item["aliases"],
            "sha256_date_return_stream": item["sha256"],
            "family": _family(item["path"]),
            "annualized_sharpe_full_panel": annualized_sharpe(values),
            "annualized_sharpe_first_half": annualized_sharpe(values[:half]),
            "annualized_sharpe_second_half": annualized_sharpe(values[half:]),
            **_path_metrics(values),
        })
    candidate_reports.sort(key=lambda item: item["annualized_sharpe_full_panel"], reverse=True)
    first_half_winner = max(candidate_reports, key=lambda item: item["annualized_sharpe_first_half"])
    second_half_winner = max(candidate_reports, key=lambda item: item["annualized_sharpe_second_half"])
    panel_groups = sorted(
        ((len(names), len(dates), dates[0], dates[-1]) for dates, names in panels.items()),
        reverse=True,
    )
    usable_counts = Counter(_family(item["path"]) for item in candidates)
    family_summaries = {}
    for family in sorted(usable_counts):
        family_candidates = [item for item in candidate_reports if item["family"] == family]
        family_sharpes = [item["annualized_sharpe_full_panel"] for item in family_candidates]
        family_returns = [item["terminal_return_pct"] for item in family_candidates]
        family_summaries[family] = {
            "candidate_count": len(family_candidates),
            "at_or_above_target_sharpe_1_5": sum(value >= 1.5 for value in family_sharpes),
            "positive_terminal_return_count": sum(value > 0 for value in family_returns),
            "median_annualized_sharpe": median(family_sharpes),
            "median_terminal_return_pct": median(family_returns),
            "worst_max_drawdown_pct": min(
                item["max_drawdown_pct"] for item in family_candidates
            ),
        }
    return {
        "source_directory": str(results_dir),
        "tail_sessions": tail_sessions,
        "raw_candidate_file_count": len(raw_candidates),
        "common_date_candidate_file_count": len(common_panel),
        "unique_candidate_stream_count": len(candidates),
        "duplicate_file_count_collapsed": len(common_panel) - len(candidates),
        "excluded_other_date_panel_file_count": len(raw_candidates) - len(common_panel),
        "rejected_file_count": sum(rejected.values()),
        "rejected_reasons": dict(rejected),
        "rejected_candidates": rejected_candidates,
        "date_panels_top_10": [
            {"file_count": count, "sessions": sessions, "start": start, "end": end}
            for count, sessions, start, end in panel_groups[:10]
        ],
        "common_panel": {
            "sessions": len(common_dates),
            "start": common_dates[0],
            "end": common_dates[-1],
            "first_half_sessions": half,
            "second_half_sessions": len(common_dates) - half,
            "first_half_best_candidate": first_half_winner["path"],
            "first_half_best_sharpe": first_half_winner["annualized_sharpe_first_half"],
            "that_candidate_second_half_sharpe": first_half_winner["annualized_sharpe_second_half"],
            "second_half_best_candidate": second_half_winner["path"],
            "second_half_best_sharpe": second_half_winner["annualized_sharpe_second_half"],
            "that_candidate_first_half_sharpe": second_half_winner["annualized_sharpe_first_half"],
        },
        "candidate_family_counts": dict(usable_counts),
        "candidate_family_summaries": family_summaries,
        "cscv": [cscv_pbo(returns_matrix, blocks) for blocks in block_counts],
        "candidates_sorted_by_full_sample_sharpe": candidate_reports,
        "method_limits": [
            "This is the largest exact-date panel found under the selected results directory, not the complete experiment ledger.",
            "Exact duplicate date/return streams are collapsed; cost, universe, timing, and strategy families remain mixed.",
            "CSCV ranks a saved candidate set on contiguous block partitions of an already reused test window; it is not a fresh holdout or a future-success probability.",
            "Files on other date panels, including incomplete streams, do not enter this CSCV calculation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("results/daytrade_sp500_nasdaq_listed_5y"),
    )
    parser.add_argument("--block-counts", type=int, nargs="+", default=(8, 12, 16))
    parser.add_argument(
        "--tail-sessions", type=int, default=None,
        help="align each candidate on its trailing N sessions before building the common-date panel",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/daytrade_sp500_nasdaq_listed_5y/candidate_matrix_evidence.json"),
    )
    args = parser.parse_args()
    if any(value < 2 or value % 2 for value in args.block_counts):
        parser.error("each --block-counts value must be even and at least two")
    if args.tail_sessions is not None and args.tail_sessions < 2:
        parser.error("--tail-sessions must be at least two")
    report = analyze_candidate_files(
        args.results_dir, tuple(args.block_counts), tail_sessions=args.tail_sessions,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "common_panel": report["common_panel"],
        "candidate_family_counts": report["candidate_family_counts"],
        "cscv": report["cscv"],
    }, indent=2))


if __name__ == "__main__":
    main()

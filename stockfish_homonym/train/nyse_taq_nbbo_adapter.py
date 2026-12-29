"""Extract order-time consolidated NBBO snapshots from NYSE Daily TAQ files.

This adapter handles the NYSE v4.x Daily TAQ NBBO pipe-delimited schema. It
filters to frozen position symbols and dates, reconstructs the consolidated
bid/offer state from NBBO updates, and writes the normalized CSV consumed by
``stockfish-nbbo-replay``. Licensed source data is not included.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from stockfish_homonym.train.quote_nbbo_replay import (
    _file_sha256,
    _order_time,
    _read_positions,
)


CHUNK_ROWS = 200_000
OUTPUT_COLUMNS = [
    "timestamp", "symbol", "sequence", "bid", "bid_size", "ask", "ask_size",
    "firm", "luld", "short_sale_restricted",
]
HEADER_ALIASES = {
    "time": {"time"},
    "symbol": {"symbol"},
    "sequence": {"sequencenumber"},
    "source": {"sourceofquote"},
    "indicator": {"nationalbboindicator", "nationalbboind", "nbboindicator"},
    "bid": {"bidprice"},
    "bid_size": {"bidsize"},
    "ask": {"offerprice", "askprice"},
    "ask_size": {"offersize", "asksize"},
    "condition": {"quotecondition"},
    "best_bid_condition": {"bestbidquotecondition"},
    "best_ask_condition": {"bestofferquotecondition"},
    "best_bid": {"bestbidprice"},
    "best_bid_size": {"bestbidsize"},
    "best_ask": {"bestofferprice"},
    "best_ask_size": {"bestoffersize"},
    "luld": {"nbboluldindicator", "luldnbboindicator"},
    "security_status": {"securitystatusindicator"},
    "short_sale_restriction": {"shortsalerestrictionindicator", "ssrindicator"},
}
OPTIONAL_HEADER_FIELDS = {"short_sale_restriction"}
GOOD_QUOTE_CONDITIONS = {
    # Use continuous-market quotes only. Quote-condition meanings are
    # tape-specific: CTA F is a slow quote; UTP F means fast trading.
    "C": {"", "R"},
    "N": {"", "R", "F"},
}
DIRECT_NBBO_INDICATORS = {"C": "G", "N": "4"}
APPENDAGE_NBBO_INDICATORS = {"C": {"T", "U"}, "N": {"2", "3"}}
NO_NBBO_INDICATORS = {"C": "O", "N": "1"}
# B-H indicate a non-executable side or limit state; I is crossed (not a
# limit state), but still cannot be replayed as an executable two-sided quote.
LULD_NBBO_UNSAFE = {"B", "C", "D", "E", "F", "G", "H", "I"}
LULD_NBBO_EXECUTABLE = {"", "A"}


def _normalize_label(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def _column_map(columns: pd.Index) -> dict[str, str]:
    by_label = {_normalize_label(column): str(column) for column in columns}
    result: dict[str, str] = {}
    missing: list[str] = []
    for key, aliases in HEADER_ALIASES.items():
        matches = [by_label[alias] for alias in aliases if alias in by_label]
        if matches:
            result[key] = matches[0]
        elif key not in OPTIONAL_HEADER_FIELDS:
            missing.append(key)
    if missing:
        raise ValueError(f"TAQ NBBO header is missing required fields: {sorted(missing)}")
    return result


def _taq_timestamp(trade_date: pd.Timestamp, value: object) -> pd.Timestamp:
    raw = str(value).strip()
    if not raw.isdigit() or len(raw) not in {6, 9, 12, 15}:
        raise ValueError(f"invalid Daily TAQ timestamp {value!r}")
    hour, minute, second = int(raw[:2]), int(raw[2:4]), int(raw[4:6])
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"invalid Daily TAQ time {value!r}")
    fraction_ns = int(raw[6:].ljust(9, "0")) if len(raw) > 6 else 0
    return (
        pd.Timestamp(trade_date.date()).tz_localize("America/New_York")
        + pd.Timedelta(hours=hour, minutes=minute, seconds=second, nanoseconds=fraction_ns)
    )


def _symbol(value: object) -> str:
    return str(value).strip().upper().replace(" ", "-").replace(".", "-")


def _number(value: object, *, field: str) -> float | None:
    raw = str(value).strip()
    if not raw:
        return None
    try:
        number = float(raw)
    except ValueError as exc:
        raise ValueError(f"invalid TAQ {field}: {value!r}") from exc
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"TAQ {field} must be finite and nonnegative")
    return number


def _update_side(state: dict, price_value: object, size_value: object, *, side: str) -> bool:
    price = _number(price_value, field=f"{side} price")
    size = _number(size_value, field=f"{side} size")
    if price is None and size is None:
        return False
    if price is None:
        raise ValueError(f"TAQ {side} size changed without a price")
    if price == 0.0:
        size = 0.0
    elif size is None:
        raise ValueError(f"TAQ {side} price changed without a size")
    state[side] = float(price)
    # Orders are rounded to whole shares; flooring displayed fractional size
    # cannot overstate the visible capacity for an integer-share order.
    state[f"{side}_size"] = int(np.floor(float(size)))
    return True


def _condition_ok(value: object, source: str) -> bool:
    return str(value).strip().upper() in GOOD_QUOTE_CONDITIONS[source]


def _luld_nbbo_unsafe(value: object) -> bool:
    indicator = str(value).strip().upper()
    if indicator in LULD_NBBO_UNSAFE:
        return True
    if indicator in LULD_NBBO_EXECUTABLE:
        return False
    # An unrecognized market-state code must never pass as executable.
    return True


def _empty_state() -> dict:
    return {
        "bid": 0.0, "bid_size": 0, "ask": 0.0, "ask_size": 0,
        "bid_firm": False, "ask_firm": False, "luld": False,
        "short_sale_restricted": None,
    }


def _parse_short_sale_restriction(value: object, source: str) -> bool | None:
    indicator = str(value).strip().upper()
    if source == "C":
        if indicator in {"", "D"}:
            return False
        if indicator in {"A", "C", "E"}:
            return True
    elif source == "N":
        if indicator == "0":
            return False
        if indicator in {"1", "2"}:
            return True
        if not indicator:
            return None
    raise ValueError(
        f"unknown TAQ short-sale restriction indicator {indicator!r} for source {source!r}"
    )


def _apply_record(record: tuple, indexes: dict[str, int], state: dict) -> dict:
    source = str(record[indexes["source"]]).strip().upper()
    indicator = str(record[indexes["indicator"]]).strip().upper()
    if source not in {"C", "N"}:
        raise ValueError(f"unknown TAQ NBBO source {source!r}")
    short_sale_restricted = state["short_sale_restricted"]
    if "short_sale_restriction" in indexes:
        short_sale_restricted = _parse_short_sale_restriction(
            record[indexes["short_sale_restriction"]], source,
        )
    if indicator == NO_NBBO_INDICATORS[source]:
        state.update(_empty_state())
        state["short_sale_restricted"] = short_sale_restricted
        return state

    if indicator == DIRECT_NBBO_INDICATORS[source]:
        bid_changed = _update_side(
            state, record[indexes["bid"]], record[indexes["bid_size"]], side="bid",
        )
        ask_changed = _update_side(
            state, record[indexes["ask"]], record[indexes["ask_size"]], side="ask",
        )
        if not (bid_changed or ask_changed):
            raise ValueError("TAQ direct NBBO record has no bid or offer values")
        common_firm = _condition_ok(record[indexes["condition"]], source)
        state["bid_firm"] = common_firm and _condition_ok(
            record[indexes["best_bid_condition"]],
            source,
        )
        state["ask_firm"] = common_firm and _condition_ok(
            record[indexes["best_ask_condition"]],
            source,
        )
    elif indicator in APPENDAGE_NBBO_INDICATORS[source]:
        bid_changed = _update_side(
            state, record[indexes["best_bid"]], record[indexes["best_bid_size"]], side="bid",
        )
        ask_changed = _update_side(
            state, record[indexes["best_ask"]], record[indexes["best_ask_size"]], side="ask",
        )
        bid_condition = str(record[indexes["best_bid_condition"]]).strip()
        ask_condition = str(record[indexes["best_ask_condition"]]).strip()
        overall_condition = record[indexes["condition"]]
        if bid_changed or bid_condition:
            state["bid_firm"] = _condition_ok(bid_condition or overall_condition, source)
        if ask_changed or ask_condition:
            state["ask_firm"] = _condition_ok(ask_condition or overall_condition, source)
    else:
        raise ValueError(f"unsupported TAQ NBBO indicator {indicator!r} for source {source!r}")

    state["luld"] = _luld_nbbo_unsafe(record[indexes["luld"]])
    if str(record[indexes["security_status"]]).strip():
        state["bid_firm"] = False
        state["ask_firm"] = False
    state["short_sale_restricted"] = short_sale_restricted
    return state


def _snapshot(timestamp: pd.Timestamp, sequence: int, state: dict) -> dict:
    return {
        "timestamp": timestamp,
        "sequence": sequence,
        "bid": float(state["bid"]),
        "bid_size": int(state["bid_size"]),
        "ask": float(state["ask"]),
        "ask_size": int(state["ask_size"]),
        "firm": bool(state["bid_firm"] and state["ask_firm"]),
        "luld": bool(state["luld"]),
        "short_sale_restricted": state["short_sale_restricted"],
    }


def _file_date(path: Path) -> pd.Timestamp:
    matches = re.findall(r"(?<!\d)(20\d{6})(?!\d)", path.name)
    if not matches:
        raise ValueError(f"cannot infer YYYYMMDD trade date from TAQ filename {path.name!r}")
    return pd.to_datetime(matches[-1], format="%Y%m%d")


def _candidate_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise ValueError(f"TAQ input path does not exist: {input_path}")
    return sorted(
        path for path in input_path.rglob("*")
        if path.is_file() and "NBBO" in path.name.upper()
        and path.suffix.lower() in {".gz", ".csv", ".txt"}
    )


def _extract_day(
    path: Path, trade_date: pd.Timestamp, targets: dict[str, list[pd.Timestamp]],
) -> list[dict]:
    """Resolve order-time snapshots and stop once the final target is covered."""
    header = pd.read_csv(
        path, sep="|", nrows=0, compression="infer", dtype=str,
    ).columns
    columns = _column_map(header)
    usecols = list(dict.fromkeys(columns.values()))
    column_indexes: dict[str, int] | None = None
    outputs: list[dict] = []
    state = _empty_state()
    last_snapshot: dict | None = None
    active_symbol: str | None = None
    target_index = 0
    prior_key: tuple[str, int, int] | None = None
    prior_input_symbol: str | None = None
    target_symbols = set(targets)
    final_target_symbol = max(target_symbols)

    def flush_symbol() -> None:
        nonlocal target_index
        if active_symbol is None:
            return
        target_times = targets[active_symbol]
        while target_index < len(target_times):
            target = target_times[target_index]
            if last_snapshot is not None and last_snapshot["timestamp"] < target:
                outputs.append({**last_snapshot, "symbol": active_symbol})
            target_index += 1

    reader = pd.read_csv(
        path, sep="|", header=0, usecols=usecols, dtype=str,
        keep_default_na=False, chunksize=CHUNK_ROWS, compression="infer",
    )
    stop_reading = False
    for chunk in reader:
        column_indexes = {key: chunk.columns.get_loc(value) for key, value in columns.items()}
        chunk_symbols = chunk[columns["symbol"]].map(_symbol)
        if not chunk_symbols.is_monotonic_increasing:
            raise ValueError("TAQ NBBO input must be sorted by symbol, time, sequence")
        first_input_symbol = str(chunk_symbols.iloc[0])
        if prior_input_symbol is not None and first_input_symbol < prior_input_symbol:
            raise ValueError("TAQ NBBO input must be sorted by symbol, time, sequence")
        prior_input_symbol = str(chunk_symbols.iloc[-1])
        selected = chunk.loc[chunk_symbols.isin(target_symbols)]
        if selected.empty:
            if chunk_symbols.iloc[-1] > final_target_symbol:
                flush_symbol()
                break
            continue
        selected_symbols = chunk_symbols.loc[selected.index]
        for raw_record, symbol in zip(selected.itertuples(index=False, name=None), selected_symbols):
            if not symbol:
                continue
            timestamp = _taq_timestamp(trade_date, raw_record[column_indexes["time"]])
            try:
                sequence = int(str(raw_record[column_indexes["sequence"]]).strip())
            except ValueError as exc:
                raise ValueError("TAQ message sequence must be an integer") from exc
            if sequence < 0:
                raise ValueError("TAQ message sequence must be nonnegative")
            key = (str(symbol), timestamp.value, sequence)
            if prior_key is not None and key <= prior_key:
                raise ValueError("TAQ NBBO input must be sorted by symbol, time, sequence")
            prior_key = key
            if active_symbol != symbol:
                flush_symbol()
                if active_symbol is not None and symbol < active_symbol:
                    raise ValueError("TAQ NBBO input must be sorted by symbol, time, sequence")
                active_symbol = str(symbol)
                target_index = 0
                state = _empty_state()
                last_snapshot = None

            target_times = targets[str(symbol)]
            while target_index < len(target_times) and target_times[target_index] <= timestamp:
                if last_snapshot is not None:
                    outputs.append({**last_snapshot, "symbol": str(symbol)})
                target_index += 1

            if symbol == final_target_symbol and target_index == len(target_times):
                stop_reading = True
                break

            state = _apply_record(raw_record, column_indexes, state)
            last_snapshot = _snapshot(timestamp, sequence, state)
        if stop_reading:
            break
        if chunk_symbols.iloc[-1] > final_target_symbol:
            flush_symbol()
            break

    flush_symbol()
    return outputs


def run(
    *, positions_path: Path, input_path: Path, output_path: Path,
    entry_time: str = "09:30:05", exit_time: str = "15:59:55",
) -> dict:
    positions_path, input_path, output_path = map(Path, (positions_path, input_path, output_path))
    positions = _read_positions(positions_path)
    reference_date = pd.Timestamp("2000-01-03")
    entry_clock = _order_time(reference_date, entry_time)
    exit_clock = _order_time(reference_date, exit_time)
    market_open = _order_time(reference_date, "09:30:00")
    market_close = _order_time(reference_date, "16:00:00")
    if not (market_open <= entry_clock < exit_clock <= market_close):
        raise ValueError("entry and exit times must be ordered inside 09:30:00-16:00:00 ET")

    target_rows: dict[pd.Timestamp, list[dict]] = {}
    for position_id, row in enumerate(positions.itertuples(index=False)):
        session = pd.Timestamp(row.fill_timestamp)
        target_rows.setdefault(session, []).extend([
            {"symbol": str(row.symbol), "timestamp": _order_time(session, entry_time)},
            {"symbol": str(row.symbol), "timestamp": _order_time(session, exit_time)},
        ])
    files = _candidate_files(input_path)
    requested_dates = set(target_rows)
    matching_files: list[tuple[Path, pd.Timestamp]] = []
    for path in files:
        date = _file_date(path)
        if date in requested_dates:
            matching_files.append((path, date))
    if not matching_files:
        raise ValueError("no Daily TAQ NBBO files matched the position dates")
    file_dates = [date for _, date in matching_files]
    if len(file_dates) != len(set(file_dates)):
        raise ValueError("multiple TAQ NBBO files match the same position date")

    snapshots: list[dict] = []
    input_records: list[dict] = []
    for path, date in matching_files:
        day_targets: dict[str, list[pd.Timestamp]] = {}
        for target in target_rows[date]:
            day_targets.setdefault(target["symbol"], []).append(target["timestamp"])
        for values in day_targets.values():
            values.sort()
        day_snapshots = _extract_day(path, date, day_targets)
        snapshots.extend(day_snapshots)
        input_records.append({
            "path": str(path), "sha256": _file_sha256(path),
            "trade_date": date.date().isoformat(),
            "target_symbol_count": len(day_targets),
            "quote_snapshots_selected": len(day_snapshots),
        })

    normalized = pd.DataFrame(snapshots, columns=OUTPUT_COLUMNS)
    if not normalized.empty:
        normalized = normalized.drop_duplicates(
            ["symbol", "timestamp", "sequence"], keep="last",
        ).sort_values(["symbol", "timestamp", "sequence"], kind="stable")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    missing_dates = sorted(
        date.date().isoformat() for date in requested_dates - set(file_dates)
    )
    result = {
        "protocol": (
            "Read NYSE Daily TAQ NBBO records sorted by symbol/time/sequence, maintain each symbol's "
            "consolidated BBO state, and export the latest state strictly before each saved position's "
            "entry and exit times. CTA/UTP direct-NBBO, appendage, and available short-sale restriction "
            "indicators are handled separately."
        ),
        "limitations": [
            "This adapter follows the NYSE Daily TAQ v4.x field layout and has synthetic, not licensed-file, integration coverage.",
            "The caller must supply licensed TAQ NBBO files and verify the source schema version and header.",
            "Quotes with nonregular, nonfirm, unknown, security-status, or LULD conditions are retained as non-executable snapshots.",
            "Short-sale restriction status is preserved when the input has that optional field; missing status remains unknown and the replay will not score short entries without it.",
            "The separate TAQ odd-lot quote and BOLO files are not merged, which can omit better prices or size for small orders.",
            "Displayed quote sizes are floored to whole shares; the downstream replay still does not model depth, queue, impact, locates, or broker fills.",
        ],
        "settings": {
            "entry_time": entry_time, "exit_time": exit_time,
            "timezone": "America/New_York",
        },
        "inputs": {
            "positions_path": str(positions_path),
            "positions_sha256": _file_sha256(positions_path),
            "taq_files": input_records,
        },
        "summary": {
            "position_dates_requested": len(requested_dates),
            "taq_dates_processed": len(file_dates),
            "taq_dates_missing": missing_dates,
            "quote_snapshots_selected": int(len(normalized)),
            "output_path": str(output_path),
        },
    }
    summary_path = output_path.with_suffix(output_path.suffix + ".json")
    summary_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="one NYSE TAQ NBBO file or a directory tree containing daily files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--entry-time", default="09:30:05")
    parser.add_argument("--exit-time", default="15:59:55")
    args = parser.parse_args()
    result = run(
        positions_path=args.positions, input_path=args.input, output_path=args.output,
        entry_time=args.entry_time, exit_time=args.exit_time,
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()

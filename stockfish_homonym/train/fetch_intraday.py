"""Fetch session OHLCV bars for intraday research and backtests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from stockfish_homonym.data_intraday import (
    download_alpaca_sip_intraday,
    download_massive_intraday,
    download_yfinance_intraday,
)
from stockfish_homonym.data_large_universe import (
    NASDAQ_LISTED_SYMBOLS_URL,
    SP500_URL,
    download_constituents,
    download_nasdaq_listed_equities,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/intraday_recent.csv")
    parser.add_argument(
        "--provider", choices=("yfinance", "massive", "alpaca_sip"), default="yfinance",
        help="Yahoo convenience history, Massive aggregates, or delayed Alpaca SIP bars",
    )
    parser.add_argument("--symbols-file", help="Optional newline-delimited ticker list")
    parser.add_argument(
        "--universe", choices=("sp500", "sp500_nasdaq100", "nasdaq_listed", "nasdaq_stocks"),
        default="sp500_nasdaq100",
        help=("S&P 500, S&P 500 plus Nasdaq 100, full current Nasdaq roster, "
              "or current Nasdaq common shares plus S&P 500"),
    )
    parser.add_argument("--interval", default="60m")
    parser.add_argument("--period", default="2y",
                        help="Yahoo-supported window or explicit Massive duration such as 5y")
    parser.add_argument("--start", help="inclusive Yahoo start date (requires --end)")
    parser.add_argument("--end", help="exclusive Yahoo end date (requires --start)")
    parser.add_argument("--include-benchmark", default="SPY")
    args = parser.parse_args()
    if bool(args.start) != bool(args.end):
        parser.error("--start and --end must be supplied together")
    if args.symbols_file:
        symbols = [line.strip().upper() for line in Path(args.symbols_file).read_text().splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
        membership_sources = {"symbols_file": str(Path(args.symbols_file).resolve())}
    else:
        if args.universe in {"nasdaq_listed", "nasdaq_stocks"}:
            sp500 = download_constituents(include_nasdaq=False)
            nasdaq = download_nasdaq_listed_equities(
                common_stocks_only=(args.universe == "nasdaq_stocks")
            )
            symbols = [*sp500.ticker.astype(str).tolist(), *nasdaq.ticker.astype(str).tolist()]
            membership_sources = {"sp500": SP500_URL, "nasdaq": NASDAQ_LISTED_SYMBOLS_URL}
        elif args.universe == "sp500":
            roster = download_constituents(include_nasdaq=False)
            symbols = roster.ticker.astype(str).tolist()
            membership_sources = roster.attrs.get("membership_sources", {"sp500": SP500_URL})
        else:
            roster = download_constituents(include_nasdaq=True)
            nasdaq_count = int(roster.index_membership.str.contains("Nasdaq 100").sum())
            if nasdaq_count < 95:
                raise RuntimeError("Could not confirm the Nasdaq 100 roster; use --universe nasdaq_listed or provide --symbols-file")
            symbols = roster.ticker.astype(str).tolist()
            membership_sources = roster.attrs.get("membership_sources", {"sp500": SP500_URL})
    symbols = list(dict.fromkeys([*symbols, args.include_benchmark.upper()]))
    if args.provider == "massive":
        if args.start is not None:
            parser.error("--start and --end are currently supported only by Yahoo")
        bars = download_massive_intraday(symbols, interval=args.interval, period=args.period)
        provider_manifest = dict(bars.attrs.get("provider_manifest", {}))
    elif args.provider == "alpaca_sip":
        bars = download_alpaca_sip_intraday(
            symbols, interval=args.interval, period=args.period,
            start=args.start, end=args.end,
        )
        provider_manifest = dict(bars.attrs.get("provider_manifest", {}))
    else:
        bars = download_yfinance_intraday(
            symbols, interval=args.interval, period=args.period,
            start=args.start, end=args.end,
        )
        provider_manifest = {
            "provider": "Yahoo Finance via yfinance",
            "price_adjustment": "auto-adjusted OHLCV",
            "limitations": (
                "daily OHLC bars simulate one session open-to-close trade; current roster and vendor bars are not exchange-grade"
                if args.interval == "1d" else
                "Yahoo hourly history is limited to about two years; current roster and vendor bars are not exchange-grade"
            ),
        }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(output, index=False)
    manifest = {
        **provider_manifest,
        "interval": args.interval,
        "period_requested": args.period if args.start is None else None,
        "start_requested": args.start,
        "end_requested": args.end,
        "symbols_requested": len(symbols),
        "symbols_returned": int(bars.symbol.nunique()),
        "rows": int(len(bars)),
        "start": str(bars.timestamp.min()),
        "end": str(bars.timestamp.max()),
        "universe": ("symbols supplied by --symbols-file" if args.symbols_file else args.universe),
        "membership_sources": membership_sources,
        "universe_survivorship_note": "The current roster is applied to history and can omit delisted or removed constituents",
    }
    output.with_suffix(output.suffix + ".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

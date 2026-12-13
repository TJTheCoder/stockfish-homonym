"""Free, reproducible daily adjusted-close data download and caching."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import yfinance as yf

MAGNIFICENT_7 = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA")
DEFAULT_SYMBOLS = (*MAGNIFICENT_7, "SPY")
DEFAULT_START = "2010-01-01"


def load_prices(
    cache_path: str | Path,
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    start: str = DEFAULT_START,
    end: str | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load split/dividend-adjusted daily closes, downloading from Yahoo Finance as needed.

    Yahoo Finance is an unauthenticated research data source, not a guaranteed feed.
    A CSV cache makes each run independent from subsequent network availability.
    """
    cache = Path(cache_path)
    symbols = tuple(dict.fromkeys(s.upper() for s in symbols))
    if not refresh and cache.exists():
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(symbols).issubset(prices.columns) and prices.index.min() <= pd.Timestamp(start):
            if end is None or prices.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=7):
                result = prices.loc[:, list(symbols)].dropna()
                if end is not None:
                    result = result.loc[result.index < pd.Timestamp(end)]
                if len(result) < 1000:
                    raise RuntimeError(f"Selected date range contains only {len(result)} synchronized daily observations; need at least 1,000.")
                return result

    cache.parent.mkdir(parents=True, exist_ok=True)
    downloaded = yf.download(
        list(symbols), start=start, end=end, auto_adjust=True,
        actions=False, progress=False, threads=True,
    )
    if downloaded.empty:
        raise RuntimeError("Yahoo Finance returned no price data; check network access and tickers.")
    close = downloaded["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(name=symbols[0])
    close.columns = [str(column).upper() for column in close.columns]
    close = close.loc[:, [s for s in symbols if s in close.columns]]
    close = close.sort_index().dropna(how="any")
    if len(close) < 1000:
        raise RuntimeError(f"Downloaded only {len(close)} synchronized daily observations; need at least 1,000.")
    close.index.name = "date"
    close.to_csv(cache, float_format="%.8f")
    return close


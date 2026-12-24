"""Free current S&P 500 + Nasdaq 100 constituents and adjusted daily prices.

Constituents are current rosters, so historical tests from this dataset have
survivorship bias. This is a broader feasibility panel, not point-in-time
index history. Yahoo adjusted close is used as a freely accessible research
price source and is not an execution-quality feed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import pandas as pd
import requests
import yfinance as yf

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ100_URL = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 StockfishHomonymResearch/1.0",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
}


def download_constituents(*, include_nasdaq: bool = False) -> pd.DataFrame:
    """Fetch current S&P 500 and, when reachable, Nasdaq 100 rosters."""
    import io

    response = requests.get(SP500_URL, headers={"User-Agent": NASDAQ_HEADERS["User-Agent"]}, timeout=45)
    response.raise_for_status()
    tables = pd.read_html(io.StringIO(response.text))
    sp = tables[0]
    ticker_col = "Symbol" if "Symbol" in sp else sp.columns[0]
    names_col = "Security" if "Security" in sp else sp.columns[1]
    rows = [{"ticker": str(t).replace(".", "-"), "company_name": str(n), "index_membership": "S&P 500"}
            for t, n in zip(sp[ticker_col], sp[names_col])]

    if include_nasdaq:
        last_exc = None
        for attempt in range(2):
            try:
                response = requests.get(NASDAQ100_URL, headers=NASDAQ_HEADERS, timeout=(10, 20))
                response.raise_for_status()
                payload = response.json()["data"]["data"]
                for row in payload:
                    rows.append({"ticker": str(row["symbol"]).upper(), "company_name": str(row["companyName"]),
                                 "index_membership": "Nasdaq 100"})
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    # The S&P 500 list remains a complete requested equity
                    # universe if Nasdaq's dynamic endpoint is unavailable.
                    print(f"Nasdaq 100 endpoint unavailable; using S&P 500 roster: {last_exc}")
                else:
                    time.sleep(2)
    frame = pd.DataFrame(rows)
    frame["ticker"] = frame.ticker.str.upper()
    frame = frame.groupby("ticker", as_index=False).agg(
        company_name=("company_name", "first"),
        index_membership=("index_membership", lambda x: ";".join(sorted(set(x)))),
    )
    frame = frame.sort_values("ticker").reset_index(drop=True)
    if not 490 <= int(frame.index_membership.str.contains("S&P 500").sum()) <= 510:
        raise ValueError("S&P 500 roster count failed validation")
    ndx_count = int(frame.index_membership.str.contains("Nasdaq 100").sum())
    if ndx_count and not 95 <= ndx_count <= 110:
        raise ValueError("Nasdaq 100 roster count failed validation")
    return frame


def download_adjusted_prices(tickers: list[str], start: str = "2010-01-01", *, batch_size: int = 80,
                             retries: int = 3) -> pd.DataFrame:
    """Download adjusted daily closes in bounded batches; leave gaps as NaN."""
    pieces = []
    for start_i in range(0, len(tickers), batch_size):
        batch = tickers[start_i:start_i + batch_size]
        last_exc = None
        for attempt in range(retries):
            try:
                downloaded = yf.download(
                    batch, start=start, auto_adjust=True, actions=False,
                    group_by="ticker", progress=False, threads=True,
                    timeout=45, multi_level_index=True,
                )
                if downloaded.empty:
                    raise RuntimeError("Yahoo returned an empty batch")
                if isinstance(downloaded.columns, pd.MultiIndex):
                    level0 = set(downloaded.columns.get_level_values(0))
                    if "Close" in level0:
                        closes = downloaded["Close"]
                    elif all(t in level0 for t in batch):
                        closes = pd.DataFrame({t: downloaded[t]["Close"] for t in batch})
                    else:
                        closes = downloaded.xs("Close", axis=1, level=1, drop_level=True)
                else:
                    closes = downloaded[["Close"]].rename(columns={"Close": batch[0]})
                if isinstance(closes, pd.Series):
                    closes = closes.to_frame(batch[0])
                closes = closes.reindex(columns=batch)
                pieces.append(closes)
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"Price download failed for batch {start_i}: {last_exc}")
    panel = pd.concat(pieces, axis=1).sort_index()
    panel = panel.loc[:, ~panel.columns.duplicated()].sort_index()
    panel.index = pd.DatetimeIndex(panel.index).tz_localize(None)
    return panel


def load_or_download_large_universe(root: str | Path = "data/us_large_universe", *, refresh: bool = False,
                                    start: str = "2010-01-01", include_nasdaq: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Use a local cache or fetch current rosters and free adjusted closes."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    roster_path, prices_path, manifest_path = root / "constituents.csv", root / "adjusted_close.csv", root / "manifest.json"
    if roster_path.exists() and prices_path.exists() and manifest_path.exists() and not refresh:
        roster, prices = pd.read_csv(roster_path), pd.read_csv(prices_path, index_col=0, parse_dates=True)
        manifest = json.loads(manifest_path.read_text())
        ndx = int(roster.index_membership.str.contains("Nasdaq 100").sum())
        manifest["membership_type"] = ("current S&P 500 plus Nasdaq 100 union; historical survivorship bias"
                                       if ndx else "current S&P 500 roster; historical survivorship bias")
        manifest["nasdaq100_roster_included"] = bool(ndx)
        return roster, prices, manifest
    roster_cache = root / "constituents.csv"
    if roster_cache.exists():
        roster = pd.read_csv(roster_cache)
    else:
        roster = download_constituents(include_nasdaq=include_nasdaq)
        roster.to_csv(roster_cache, index=False)
    prices = download_adjusted_prices(roster.ticker.tolist() + ["SPY", "QQQ"], start=start)
    if prices.empty or prices.shape[1] < 450:
        raise ValueError(f"Downloaded too few symbols: {prices.shape}")
    roster.to_csv(roster_path, index=False)
    prices.to_csv(prices_path, index_label="date")
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "membership_source": {"sp500": SP500_URL, "nasdaq100": NASDAQ100_URL if include_nasdaq else None},
        "price_source": "Yahoo Finance via yfinance adjusted daily close",
        "membership_type": "current S&P 500 roster; historical survivorship bias",
        "price_start_requested": start,
        "price_start_actual": str(prices.index.min().date()),
        "price_end_actual": str(prices.index.max().date()),
        "roster_count": int(len(roster)),
        "s_and_p_500_count": int(roster.index_membership.str.contains("S&P 500").sum()),
        "nasdaq_100_count": int(roster.index_membership.str.contains("Nasdaq 100").sum()),
        "nasdaq100_roster_included": bool(roster.index_membership.str.contains("Nasdaq 100").any()),
        "price_columns": int(prices.shape[1]),
        "fully_missing_price_columns": prices.columns[prices.isna().all()].tolist(),
        "roster_sha256": hashlib.sha256(roster.to_csv(index=False).encode()).hexdigest(),
        "price_sha256": hashlib.sha256(prices.to_csv(index_label="date").encode()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n")
    return roster, prices, payload

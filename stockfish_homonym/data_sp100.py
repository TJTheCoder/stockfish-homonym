"""Free, cached S&P 100 SEC-holdings membership proxy and Yahoo price panel.

The membership provider reconstructs quarterly rosters from SEC-filed OEF
holdings. It is not an official S&P constituent feed. Snapshot data is only
made available to the environment on the page's recorded public filing date.
"""

from __future__ import annotations

from datetime import date
from html.parser import HTMLParser
from html import unescape
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

SOURCE_URL = "https://symbologydata.com/index/sp100"
USER_AGENT = "StockfishHomonymResearch/0.1 (local educational backtest)"


def _ticker_override(name: str, date_text: str) -> str | None:
    normalized = _normalize_name(name)
    if normalized == "occidentalpetroleum":
        return "OXY"
    if normalized == "dowdupont":
        return "DWDP"
    if normalized == "meta":
        return "FB" if date_text < "2022-06-09" else "META"
    fixed = {
        "eidupontdenemours": "DD",
        "eidupontdenemoursand": "DD",
        "medtronic": "MDT",
        "monsanto": "MON",
        "walgreen": "WAG" if date_text < "2014-12-31" else "WBA",
        "walgreensbootsalliance": "WBA",
        "berkshirehathaway": "BRK-B",
        "johnsonjohnson": "JNJ",
        "citigroup": "C",
    }
    return fixed.get(normalized)


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self._table = None
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = ""

    def handle_data(self, data):
        if self._cell is not None:
            self._cell += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self._row.append(" ".join(self._cell.split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self._table.append(self._row)
            self._row = None
        elif tag == "table" and self._table is not None:
            self.tables.append(self._table)
            self._table = None


def _quarter_ends(start: str, end: str):
    dates = pd.date_range(start, end, freq="QE")
    return [stamp.date().isoformat() for stamp in dates]


def _parse_snapshot(html: str | list[str], requested: str) -> tuple[pd.DataFrame, dict]:
    html_pages = [html] if isinstance(html, str) else html
    clean = unescape(re.sub(r"<[^>]+>", " ", html_pages[0]))
    clean = " ".join(clean.split())
    meta = re.search(
        r"Data as of\s+(\d{4}-\d{2}-\d{2})\s*[—-]\s*(\d+) constituents(?:\s*•\s*Known from\s+(\d{4}-\d{2}-\d{2}))?",
        clean,
    )
    if not meta or meta.group(1) != requested or not meta.group(3):
        raise ValueError(f"No dated, published S&P 100 proxy snapshot for {requested}")
    rows = []
    expected = ["Rank", "Ticker", "Company Name", "Sector", "Weight (%)", "Proxy Shares", "Effective Since"]
    for html_page in html_pages:
        parser = _TableParser()
        parser.feed(html_page)
        for table in parser.tables:
            if not table or table[0][:len(expected)] != expected:
                continue
            for row in table[1:]:
                if len(row) < 7:
                    continue
                ticker = row[1].strip().upper().replace(".", "-")
                if ticker == "APC" and "occidental" in row[2].lower():
                    ticker = "OXY"
                if not ticker:
                    ticker = _ticker_override(row[2], requested) or ""
                if ticker.lower() == "ticker":
                    continue
                if not ticker:
                    unresolved_name = re.sub(r"[^A-Z0-9]+", "-", row[2].upper()).strip("-")
                    ticker = f"UNRESOLVED:{unresolved_name}"
                weight = float(row[4].replace("%", "").replace(",", ""))
                rows.append({
                    "snapshot_date": requested,
                    "known_from": meta.group(3),
                    "ticker": ticker,
                    "company_name": row[2],
                    "sector": row[3],
                    "proxy_weight_pct": weight,
                    "proxy_shares": int(row[5].replace(",", "")) if row[5] else 0,
                    "proxy_effective_since": row[6],
                    "source": "SEC-filed OEF holdings reconstruction",
                })
    frame = pd.DataFrame(rows)
    if len(frame) < 90 or frame.duplicated(["ticker", "company_name"]).any():
        raise ValueError(f"Snapshot {requested} failed roster checks: {len(frame)} rows")
    return frame, {"snapshot_date": requested, "known_from": meta.group(3), "reported_count": int(meta.group(2)), "parsed_count": len(frame)}


def _normalize_name(name: str) -> str:
    name = re.sub(r"\b(class|cl)\s+[a-z0-9]+\b", " ", name, flags=re.I)
    name = re.sub(r"\b(inc|incorporated|corp|corporation|company|co|plc|limited|ltd)\b", " ", name, flags=re.I)
    name = re.sub(r"\band\b", " ", name, flags=re.I)
    normalized = re.sub(r"[^a-z0-9]", "", name.lower())
    if normalized in ("walgreensbootsalliance", "walgreenbootsalliance"):
        return "walgreen"
    if normalized in ("facebook", "metaplatforms"):
        return "meta"
    if normalized in ("google", "alphabet"):
        return "alphabet"
    return normalized


def _share_class(ticker: str, name: str) -> str:
    m = re.search(r"\bclass\s+([a-z0-9]+)", name, flags=re.I)
    if m:
        return m.group(1).upper()
    if ticker == "GOOGL":
        return "A"
    if ticker == "GOOG":
        return "C"
    if ticker == "FOXA":
        return "A"
    if ticker == "FOX":
        return "B"
    m = re.search(r"-(A|B|C)$", ticker)
    return m.group(1) if m else "COMMON"


def _add_security_ids(frame: pd.DataFrame) -> pd.DataFrame:
    """Bridge stable issuer/class keys across ticker renames and name continuity."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    work = frame.copy()
    work["share_class"] = [_share_class(t, n) for t, n in zip(work.ticker, work.company_name)]
    work["normalized_name"] = work.company_name.map(_normalize_name)
    keys = list(zip(work.normalized_name, work.share_class))
    for key in keys:
        find(key)
    work["snapshot_date"] = pd.to_datetime(work.snapshot_date)
    dates = sorted(work.snapshot_date.unique())
    previous = None
    for snap_date in dates:
        current = work.loc[work.snapshot_date.eq(snap_date)]
        if previous is not None:
            for row in current.itertuples():
                key = (row.normalized_name, row.share_class)
                name_key = (row.normalized_name, row.share_class)
                if name_key in parent:
                    union(key, name_key)
        previous = current
    canonical = {}
    for key in keys:
        root = find(key)
        earliest = canonical.get(root)
        if earliest is None or key < earliest:
            canonical[root] = key
    root_ids = {
        root: "SEC-" + hashlib.sha1(f"{canonical[root][0]}|{canonical[root][1]}".encode()).hexdigest()[:12].upper()
        for root in canonical
    }
    work["security_id"] = [root_ids[find(key)] for key in keys]
    work["snapshot_date"] = work.snapshot_date.dt.strftime("%Y-%m-%d")
    return work.drop(columns="normalized_name")


def load_membership_proxy(
    cache_path: str | Path,
    *,
    start_snapshot: str = "2011-09-30",
    end_snapshot: str = "2026-09-30",
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict]:
    cache_path = Path(cache_path)
    manifest_path = cache_path.with_suffix(".manifest.json")
    if cache_path.exists() and not refresh:
        frame = pd.read_csv(cache_path)
        for idx, row in frame.iterrows():
            override = _ticker_override(row.company_name, str(row.snapshot_date))
            if override:
                frame.loc[idx, "ticker"] = override
        frame = _add_security_ids(frame.drop(columns=["security_id"], errors="ignore"))
        frame.to_csv(cache_path, index=False)
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if manifest:
            manifest["unique_securities"] = int(frame.security_id.nunique())
            manifest["security_identity_method"] = "SHA-1 of normalized issuer name and share class; normalized name aliases preserve ticker changes; per-ticker history is retained separately."
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return frame, manifest
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows, snapshots = [], []
    for snapshot_date in _quarter_ends(start_snapshot, end_snapshot):
        response = requests.get(
            SOURCE_URL, params={"as_of": snapshot_date, "tab": "constituents", "page": 1},
            headers={"User-Agent": USER_AGENT}, timeout=30,
        )
        if response.status_code != 200:
            snapshots.append({"snapshot_date": snapshot_date, "status": f"http_{response.status_code}"})
            continue
        try:
            text = unescape(re.sub(r"<[^>]+>", " ", response.text))
            count_match = re.search(rf"Data as of\s+{re.escape(snapshot_date)}\s*[—-]\s*(\d+) constituents", text)
            if not count_match:
                raise ValueError(f"Snapshot metadata missing for {snapshot_date}")
            page_count = (int(count_match.group(1)) + 49) // 50
            pages = [response.text]
            for page in range(2, page_count + 1):
                page_response = requests.get(
                    SOURCE_URL,
                    params={"as_of": snapshot_date, "tab": "constituents", "page": page},
                    headers={"User-Agent": USER_AGENT}, timeout=30,
                )
                page_response.raise_for_status()
                pages.append(page_response.text)
                time.sleep(0.08)
            snapshot, meta = _parse_snapshot(pages, snapshot_date)
        except ValueError as exc:
            snapshots.append({"snapshot_date": snapshot_date, "status": str(exc)})
            continue
        all_rows.append(snapshot)
        snapshots.append({**meta, "status": "ok"})
        time.sleep(0.12)
    if not all_rows:
        raise RuntimeError("No valid S&P 100 proxy snapshots were retrieved")
    membership = _add_security_ids(pd.concat(all_rows, ignore_index=True))
    retrieved = pd.Timestamp.utcnow().isoformat()
    membership.to_csv(cache_path, index=False)
    manifest = {
        "source_url": SOURCE_URL,
        "source_description": "Quarterly S&P 100 membership and weights reconstructed from SEC-filed OEF holdings; not official index constituents.",
        "retrieved_utc": retrieved,
        "snapshot_range": [membership.snapshot_date.min(), membership.snapshot_date.max()],
        "snapshot_count": int(membership.snapshot_date.nunique()),
        "membership_rows": int(len(membership)),
        "unique_securities": int(membership.security_id.nunique()),
        "snapshots": snapshots,
        "lookahead_policy": "A roster snapshot becomes tradable only on the first trading date strictly after its recorded known_from publication date.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return membership, manifest


def yahoo_symbol(ticker: str) -> str:
    return ticker.replace(".", "-").replace("/", "-")


def load_or_download_prices(
    membership: pd.DataFrame,
    cache_path: str | Path,
    *,
    start: str = "2012-01-01",
    end: str | None = None,
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Get daily adjusted closes by ticker and merge aliases into security IDs.

    Missing bars remain NaN so the environment can disallow entries and apply
    conservative write-down/liquidation handling rather than forward-filling.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        by_ticker = pd.read_csv(cache_path, index_col=0, parse_dates=True)
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tickers = sorted({t for t in membership.ticker.unique() if not str(t).startswith("UNRESOLVED:")} | {"SPY", "OEF"})
        batches = []
        for offset in range(0, len(tickers), 25):
            batch = tickers[offset:offset + 25]
            downloaded = yf.download(
                [yahoo_symbol(t) for t in batch], start=start, end=end,
                auto_adjust=True, actions=False, progress=False, threads=True,
                group_by="ticker", timeout=30,
            )
            if downloaded.empty:
                continue
            if isinstance(downloaded.columns, pd.MultiIndex):
                if "Close" in downloaded.columns.get_level_values(-1):
                    close = downloaded.xs("Close", axis=1, level=-1)
                elif "Close" in downloaded.columns.get_level_values(0):
                    close = downloaded.xs("Close", axis=1, level=0)
                else:
                    continue
            else:
                close = downloaded[["Close"]]
                close.columns = [yahoo_symbol(batch[0])]
            close.columns = [str(c).upper().replace(".", "-") for c in close.columns]
            close = close.rename(columns={yahoo_symbol(t).upper(): t for t in batch})
            batches.append(close)
            time.sleep(0.15)
        if not batches:
            raise RuntimeError("Yahoo Finance returned no S&P 100 proxy price data")
        close = pd.concat(batches, axis=1).sort_index()
        close = close.loc[:, ~close.columns.duplicated(keep="last")]
        by_ticker = close
        by_ticker.index.name = "date"
        by_ticker.to_csv(cache_path, float_format="%.8f")
    # Build one continuous price series per stable security identity from aliases.
    by_security = {}
    for security_id, group in membership.groupby("security_id", sort=True):
        series = pd.Series(index=by_ticker.index, dtype=np.float64)
        tickers = group.sort_values("snapshot_date").ticker.drop_duplicates().tolist()
        # Later Yahoo aliases tend to retain longer back history; fill their gaps with
        # earlier symbols while preferring the symbol reported at each date below.
        for ticker in reversed(tickers):
            if str(ticker).startswith("UNRESOLVED:"):
                continue
            if ticker in by_ticker:
                series = series.combine_first(by_ticker[ticker].astype(float))
        by_security[security_id] = series
    for benchmark in ("SPY", "OEF"):
        if benchmark in by_ticker:
            by_security[benchmark] = by_ticker[benchmark].astype(float)
    panel = pd.DataFrame(by_security, index=by_ticker.index).sort_index()
    panel.index.name = "date"
    availability = by_ticker.notna().sum().rename("observations").to_frame()
    availability["first_date"] = [by_ticker[c].first_valid_index() for c in availability.index]
    availability["last_date"] = [by_ticker[c].last_valid_index() for c in availability.index]
    return panel, availability

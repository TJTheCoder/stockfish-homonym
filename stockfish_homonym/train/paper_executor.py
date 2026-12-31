"""Fail-closed, long-only Alpaca paper entry and close orders with a hard 1x cap.

This module is deliberately pinned to Alpaca's paper endpoint. It accepts
whole-share limit buys and sells limited to currently held long shares.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, time as day_start
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

import requests

from stockfish_homonym.risk_limits import DEFAULT_DAILY_GROSS_ENTRY_CAP_USD
from stockfish_homonym.train.paper_risk import require_entry_plan_within_one_x


PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.-]{0,14}$")


class PaperAPIError(RuntimeError):
    """Paper API failed without exposing credentials or response contents."""


class AmbiguousPaperSubmit(PaperAPIError):
    """A submit timed out and may have reached Alpaca; it was not retried."""


@contextmanager
def _paper_execution_lock():
    """Serialize this machine's paper order checks and submissions."""
    configured_root = os.environ.get("XDG_CONFIG_HOME")
    config_root = Path(configured_root) if configured_root else Path.home() / ".config"
    lock_path = config_root / "stockfish-homonym" / "paper-executor.lock"
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "r+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _finite_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def load_order_plan(path: str | Path) -> list[dict[str, Any]]:
    """Load one or more bounded, whole-share limit-buy orders from JSON."""
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("orders"), list):
        raise ValueError("order plan must be an object with an 'orders' list")
    if not payload["orders"]:
        raise ValueError("order plan must contain at least one order")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in payload["orders"]:
        if not isinstance(row, dict) or set(row) != {"symbol", "qty", "limit_price"}:
            raise ValueError("each order must contain only symbol, qty, and limit_price")
        symbol = str(row["symbol"]).strip().upper()
        if not _SYMBOL_RE.fullmatch(symbol):
            raise ValueError("order plan contains an invalid stock symbol")
        if symbol in seen:
            raise ValueError("order plan may contain each symbol only once")
        seen.add(symbol)
        qty_value = row["qty"]
        if isinstance(qty_value, bool):
            raise ValueError("order quantity must be a positive whole share count")
        qty_numeric = _finite_number(qty_value, "order quantity")
        if qty_numeric <= 0 or not qty_numeric.is_integer():
            raise ValueError("order quantity must be a positive whole share count")
        price = _finite_number(row["limit_price"], "limit price")
        if price <= 0:
            raise ValueError("limit price must be positive")
        result.append({"symbol": symbol, "qty": int(qty_numeric), "limit_price": price})
    return result


def validate_paper_snapshot(*, account: dict[str, Any],
                            positions: list[dict[str, Any]],
                            open_orders: list[dict[str, Any]],
                            fills_today: list[dict[str, Any]],
                            proposed_orders: list[dict[str, Any]],
                            daily_cap_usd: float = DEFAULT_DAILY_GROSS_ENTRY_CAP_USD
                            ) -> dict[str, Any]:
    """Validate a long-only order plan against current equity and commitments.

    Any open sell order or existing short position blocks entry. Open market
    buys also block entry because their maximum notional is unbounded.
    """
    if account.get("trading_blocked") is not False or account.get("account_blocked") is True:
        raise ValueError("Alpaca reports this paper account as blocked")
    equity = _finite_number(account.get("equity"), "account equity")
    status = str(account.get("status", "")).strip().upper()
    if status != "ACTIVE":
        raise ValueError("Alpaca paper account is not active")
    position_gross = 0.0
    for position in positions:
        asset_class = position.get("asset_class")
        if asset_class is not None and str(asset_class).lower() != "us_equity":
            raise ValueError("non-equity positions block paper entry")
        side = str(position.get("side", "")).strip().lower()
        if side == "short":
            raise ValueError("existing short positions block long-only paper entry")
        if side != "long":
            raise ValueError("unknown position side blocks paper entry")
        value = _finite_number(position.get("market_value"), "position market value")
        if value < 0:
            raise ValueError("position market value cannot be negative")
        position_gross += abs(value)

    open_buy_gross = 0.0
    for order in open_orders:
        asset_class = order.get("asset_class")
        if asset_class is not None and str(asset_class).lower() != "us_equity":
            raise ValueError("non-equity open orders block paper entry")
        side = str(order.get("side", "")).strip().lower()
        if side != "buy":
            raise ValueError("open sell orders block paper entry; shorts are disabled")
        if str(order.get("type", "")).strip().lower() != "limit":
            raise ValueError("open market or unbounded buy orders block paper entry")
        qty = _finite_number(order.get("qty"), "open order quantity")
        filled = _finite_number(order.get("filled_qty", 0), "filled order quantity")
        limit_price = _finite_number(order.get("limit_price"), "open order limit price")
        if qty <= 0 or filled < 0 or filled > qty or limit_price <= 0:
            raise ValueError("open order has invalid quantity or price")
        open_buy_gross += max(0.0, qty - filled) * limit_price

    filled_buy_gross_today = 0.0
    for fill in fills_today:
        if str(fill.get("asset_class", "")).strip().lower() != "us_equity":
            raise ValueError("non-equity fills today block paper entry")
        side = str(fill.get("side", "")).strip().lower()
        if side == "sell_short":
            raise ValueError("short-sale fills today block paper entry")
        if side == "sell":
            continue
        if side != "buy":
            raise ValueError("unknown fill side blocks paper entry")
        fill_qty = _finite_number(fill.get("qty"), "daily fill quantity")
        fill_price = _finite_number(fill.get("price"), "daily fill price")
        if fill_qty <= 0 or fill_price <= 0:
            raise ValueError("daily buy fill has invalid quantity or price")
        filled_buy_gross_today += fill_qty * fill_price

    proposed_gross = 0.0
    proposed_symbols: set[str] = set()
    for order in proposed_orders:
        if set(order) != {"symbol", "qty", "limit_price"}:
            raise ValueError("proposed orders must be validated long limit buys")
        symbol = str(order["symbol"]).upper()
        if not _SYMBOL_RE.fullmatch(symbol):
            raise ValueError("proposed order contains an invalid symbol")
        if symbol in proposed_symbols:
            raise ValueError("proposed orders may contain each symbol only once")
        proposed_symbols.add(symbol)
        qty = _finite_number(order["qty"], "proposed order quantity")
        price = _finite_number(order["limit_price"], "proposed limit price")
        if qty <= 0 or not qty.is_integer() or price <= 0:
            raise ValueError("proposed orders require positive whole shares and limit prices")
        decimals = 2 if price >= 1.0 else 4
        if not math.isclose(price, round(price, decimals), rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"limit price must use at most {decimals} decimals")
        proposed_gross += qty * price

    check = require_entry_plan_within_one_x(
        equity_usd=equity,
        proposed_entry_gross_usd=proposed_gross,
        existing_position_gross_usd=position_gross,
        open_entry_order_gross_usd=open_buy_gross,
        daily_cap_usd=daily_cap_usd,
    )
    daily_gross_after_proposed = math.fsum((
        filled_buy_gross_today, open_buy_gross, proposed_gross,
    ))
    daily_entry_limit = float(check["gross_limit_usd"])
    if daily_gross_after_proposed > daily_entry_limit:
        raise ValueError(
            f"proposed orders exceed the daily gross buy cap of ${daily_entry_limit:,.0f}"
        )
    return {
        **check,
        "entry_budget_remaining_usd": max(
            0.0, float(check["gross_limit_usd"]) - float(check["gross_after_proposed_usd"]),
        ),
        "paper_endpoint": PAPER_TRADING_URL,
        "existing_position_count": len(positions),
        "open_buy_order_count": len(open_orders),
        "filled_buy_gross_today_usd": filled_buy_gross_today,
        "daily_gross_buy_limit_usd": daily_entry_limit,
        "daily_gross_after_proposed_usd": daily_gross_after_proposed,
        "daily_entry_budget_remaining_usd": max(
            0.0, daily_entry_limit - daily_gross_after_proposed,
        ),
        "proposed_order_count": len(proposed_orders),
        "buying_power_used_for_limit": False,
        "short_selling_enabled": False,
    }


def validate_paper_close_snapshot(*, account: dict[str, Any],
                                  positions: list[dict[str, Any]],
                                  open_orders: list[dict[str, Any]],
                                  proposed_orders: list[dict[str, Any]]) -> dict[str, Any]:
    """Permit only bounded sales against currently available long shares.

    Exit plans do not consume the daily entry budget. They are allowed to
    reduce exposure even when existing positions are already above the entry
    ceiling, but cannot create a short or overlap another order in the same
    symbol.
    """
    if account.get("trading_blocked") is not False or account.get("account_blocked") is True:
        raise ValueError("Alpaca reports this paper account as blocked")
    equity = _finite_number(account.get("equity"), "account equity")
    if equity <= 0.0:
        raise ValueError("account equity must be positive")
    if str(account.get("status", "")).strip().upper() != "ACTIVE":
        raise ValueError("Alpaca paper account is not active")

    available_by_symbol: dict[str, float] = {}
    qty_by_symbol: dict[str, float] = {}
    position_gross = 0.0
    for position in positions:
        asset_class = position.get("asset_class")
        if asset_class is not None and str(asset_class).lower() != "us_equity":
            raise ValueError("non-equity positions block paper close orders")
        side = str(position.get("side", "")).strip().lower()
        if side == "short":
            raise ValueError("existing short positions block paper close orders")
        if side != "long":
            raise ValueError("unknown position side blocks paper close orders")
        symbol = str(position.get("symbol", "")).strip().upper()
        if not _SYMBOL_RE.fullmatch(symbol) or symbol in available_by_symbol:
            raise ValueError("paper positions contain an invalid or duplicate symbol")
        qty = _finite_number(position.get("qty"), "position quantity")
        qty_available = _finite_number(
            position.get("qty_available", position.get("qty")),
            "available position quantity",
        )
        market_value = _finite_number(position.get("market_value"), "position market value")
        if (qty <= 0.0 or qty_available < 0.0 or qty_available > qty
                or market_value < 0.0):
            raise ValueError("paper position has invalid quantity or market value")
        available_by_symbol[symbol] = qty_available
        qty_by_symbol[symbol] = qty
        position_gross += market_value

    proposed_symbols: set[str] = set()
    for order in proposed_orders:
        if set(order) != {"symbol", "qty", "limit_price"}:
            raise ValueError("close orders must contain only symbol, qty, and limit_price")
        symbol = str(order["symbol"]).strip().upper()
        if not _SYMBOL_RE.fullmatch(symbol):
            raise ValueError("close plan contains an invalid stock symbol")
        if symbol in proposed_symbols:
            raise ValueError("close plan may contain each symbol only once")
        proposed_symbols.add(symbol)
        qty = _finite_number(order["qty"], "close order quantity")
        price = _finite_number(order["limit_price"], "close limit price")
        decimals = 2 if price >= 1.0 else 4
        if (qty <= 0.0 or not qty.is_integer() or price <= 0.0
                or not math.isclose(price, round(price, decimals), rel_tol=0.0, abs_tol=1e-9)):
            raise ValueError("close orders require whole shares and a valid limit price")
        if symbol not in available_by_symbol:
            raise ValueError(f"cannot close {symbol}: no long position is held")
        if qty > available_by_symbol[symbol]:
            raise ValueError(f"cannot close {symbol}: quantity exceeds available long shares")

    open_sell_remaining: dict[str, float] = {}
    for order in open_orders:
        asset_class = order.get("asset_class")
        if asset_class is not None and str(asset_class).lower() != "us_equity":
            raise ValueError("non-equity open orders block paper close orders")
        side = str(order.get("side", "")).strip().lower()
        if side == "sell_short":
            raise ValueError("open short-sale orders block paper close orders")
        if side not in {"buy", "sell"}:
            raise ValueError("unknown open-order side blocks paper close orders")
        symbol = str(order.get("symbol", "")).strip().upper()
        if symbol in proposed_symbols:
            raise ValueError("an existing order in the close symbol blocks this close plan")
        if side == "sell":
            if symbol not in qty_by_symbol:
                raise ValueError("open sell without a long position could create a short")
            qty = _finite_number(order.get("qty"), "open sell quantity")
            filled = _finite_number(order.get("filled_qty", 0), "open sell filled quantity")
            if qty <= 0.0 or filled < 0.0 or filled > qty:
                raise ValueError("open sell order has invalid quantity")
            remaining = max(0.0, qty - filled)
            open_sell_remaining[symbol] = open_sell_remaining.get(symbol, 0.0) + remaining

    for symbol, remaining in open_sell_remaining.items():
        reserved = qty_by_symbol[symbol] - available_by_symbol[symbol]
        if remaining > reserved + 1e-9:
            raise ValueError("open sell orders exceed the long shares reserved for sale")

    proposed_exit_gross = math.fsum(
        _finite_number(order["qty"], "close order quantity")
        * _finite_number(order["limit_price"], "close limit price")
        for order in proposed_orders
    )
    return {
        "equity_usd": equity,
        "existing_position_gross_usd": float(position_gross),
        "maximum_gross_leverage": 1.0,
        "proposed_exit_gross_usd": proposed_exit_gross,
        "proposed_exit_count": len(proposed_orders),
        "available_long_shares": {
            symbol: float(available_by_symbol[symbol]) for symbol in sorted(proposed_symbols)
        },
        "short_selling_enabled": False,
        "reduces_exposure_only": True,
        "paper_endpoint": PAPER_TRADING_URL,
    }


class AlpacaPaperClient:
    """Minimal Alpaca paper REST client; the live endpoint cannot be selected."""

    def __init__(self, *, session: requests.Session | None = None,
                 timeout_seconds: float = 15.0):
        key = os.environ.get("APCA_API_KEY_ID")
        secret = os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise PaperAPIError("APCA paper credentials are not configured")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout must be finite and positive")
        self._session = session or requests.Session()
        self._session.headers.update({
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Content-Type": "application/json",
        })
        self._timeout = float(timeout_seconds)

    def _request(self, method: str, path: str, *, payload: dict | None = None,
                 ambiguous_submit: bool = False) -> Any:
        try:
            response = self._session.request(
                method, f"{PAPER_TRADING_URL}{path}", json=payload,
                timeout=self._timeout, allow_redirects=False,
            )
        except requests.RequestException as exc:
            if ambiguous_submit:
                raise AmbiguousPaperSubmit(
                    "paper order submit timed out or failed ambiguously; check Alpaca activity before retrying"
                ) from exc
            raise PaperAPIError("Alpaca paper account request failed") from exc
        if not 200 <= response.status_code < 300:
            raise PaperAPIError(
                f"Alpaca paper API returned HTTP {response.status_code}; no retry was attempted"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise PaperAPIError("Alpaca paper API returned invalid JSON") from exc

    def snapshot(self, *, include_fills_today: bool = True) -> tuple[
        dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]],
    ]:
        orders = self._request("GET", "/v2/orders?status=open&limit=500&direction=asc")
        account = self._request("GET", "/v2/account")
        positions = self._request("GET", "/v2/positions")
        if (not isinstance(account, dict) or not isinstance(positions, list)
                or not isinstance(orders, list)):
            raise PaperAPIError("Alpaca paper snapshot has an unexpected shape")
        if len(orders) >= 500:
            raise PaperAPIError("order snapshot reached its page limit; entry is blocked")
        if not include_fills_today:
            return account, positions, orders, []
        eastern = ZoneInfo("America/New_York")
        midnight = datetime.combine(datetime.now(eastern).date(), day_start(), tzinfo=eastern)
        after_utc = midnight.astimezone(ZoneInfo("UTC")).isoformat().replace("+00:00", "Z")
        today_fills = []
        page_token = None
        seen_page_tokens: set[str] = set()
        for _ in range(100):
            params = {"after": after_utc, "direction": "asc", "page_size": 100}
            if page_token:
                params["page_token"] = page_token
            page = self._request(
                "GET", "/v2/account/activities/FILL?" + urlencode(params),
            )
            if not isinstance(page, list):
                raise PaperAPIError("Alpaca paper fill activity has an unexpected shape")
            if any(not isinstance(fill, dict) for fill in page):
                raise PaperAPIError("Alpaca paper fill activity has an invalid entry")
            today_fills.extend(page)
            if len(page) < 100:
                break
            page_token = page[-1].get("id")
            if not isinstance(page_token, str) or not page_token or page_token in seen_page_tokens:
                raise PaperAPIError("Alpaca paper fill activity pagination is invalid")
            seen_page_tokens.add(page_token)
        else:
            raise PaperAPIError("daily fill history exceeds the safe pagination limit")
        order_ids = {str(fill.get("order_id", "")).strip() for fill in today_fills}
        if "" in order_ids:
            raise PaperAPIError("Alpaca fill activity omitted an order ID; entry is blocked")
        if len(order_ids) > 100:
            raise PaperAPIError("daily fills span too many orders to verify safely")
        asset_classes: dict[str, str] = {}
        for order_id in order_ids:
            detail = self._request(
                "GET", f"/v2/orders/{order_id}",
            )
            if not isinstance(detail, dict):
                raise PaperAPIError("Alpaca order detail has an unexpected shape")
            asset_classes[order_id] = str(detail.get("asset_class", "")).lower()
        for fill in today_fills:
            fill["asset_class"] = asset_classes[str(fill["order_id"]).strip()]
        return account, positions, orders, today_fills

    def validate_stock_symbols(self, orders: list[dict[str, Any]]) -> None:
        """Require every proposed symbol to be an active, tradable US equity."""
        for order in orders:
            symbol = str(order["symbol"]).upper()
            asset = self._request("GET", f"/v2/assets/{quote(symbol, safe='')}")
            if not isinstance(asset, dict):
                raise PaperAPIError("Alpaca asset lookup has an unexpected shape")
            asset_class = asset.get("asset_class") or asset.get("class")
            if str(asset_class).lower() != "us_equity":
                raise ValueError(f"{symbol} is not a US equity")
            if str(asset.get("status", "")).lower() != "active" or asset.get("tradable") is not True:
                raise ValueError(f"{symbol} is not active and tradable at Alpaca")
            if str(asset.get("symbol", "")).upper() != symbol:
                raise ValueError(f"Alpaca asset lookup did not match {symbol}")

    def submit_limit_buy(self, order: dict[str, Any]) -> dict[str, Any]:
        order_day = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        fingerprint = json.dumps(
            [order_day, order["symbol"], order["qty"], order["limit_price"]],
            separators=(",", ":"),
        ).encode()
        client_order_id = "sfh-" + hashlib.sha256(fingerprint).hexdigest()[:32]
        payload = {
            "symbol": order["symbol"],
            "qty": str(order["qty"]),
            "side": "buy",
            "type": "limit",
            "time_in_force": "day",
            "limit_price": f"{order['limit_price']:.2f}" if order["limit_price"] >= 1.0
            else f"{order['limit_price']:.4f}",
            "client_order_id": client_order_id,
        }
        try:
            result = self._request(
                "POST", "/v2/orders", payload=payload, ambiguous_submit=True,
            )
        except AmbiguousPaperSubmit as exc:
            raise AmbiguousPaperSubmit(
                f"{exc}; client_order_id={client_order_id}"
            ) from exc
        if not isinstance(result, dict):
            raise PaperAPIError("Alpaca accepted a request but returned an unexpected order shape")
        return {
            "id": result.get("id"),
            "client_order_id": result.get("client_order_id", client_order_id),
            "symbol": result.get("symbol", order["symbol"]),
            "qty": result.get("qty", str(order["qty"])),
            "limit_price": result.get("limit_price", payload["limit_price"]),
            "status": result.get("status", "unknown"),
        }

    def submit_limit_sell(self, order: dict[str, Any]) -> dict[str, Any]:
        """Submit a whole-share limit sell after the caller checked holdings."""
        order_day = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        fingerprint = json.dumps(
            ["sell", order_day, order["symbol"], order["qty"], order["limit_price"]],
            separators=(",", ":"),
        ).encode()
        client_order_id = "sfh-s-" + hashlib.sha256(fingerprint).hexdigest()[:32]
        payload = {
            "symbol": order["symbol"],
            "qty": str(order["qty"]),
            "side": "sell",
            "type": "limit",
            "time_in_force": "day",
            "limit_price": f"{order['limit_price']:.2f}" if order["limit_price"] >= 1.0
            else f"{order['limit_price']:.4f}",
            "client_order_id": client_order_id,
        }
        try:
            result = self._request(
                "POST", "/v2/orders", payload=payload, ambiguous_submit=True,
            )
        except AmbiguousPaperSubmit as exc:
            raise AmbiguousPaperSubmit(
                f"{exc}; client_order_id={client_order_id}"
            ) from exc
        if not isinstance(result, dict):
            raise PaperAPIError("Alpaca accepted a close request but returned an unexpected order shape")
        return {
            "id": result.get("id"),
            "client_order_id": result.get("client_order_id", client_order_id),
            "symbol": result.get("symbol", order["symbol"]),
            "qty": result.get("qty", str(order["qty"])),
            "limit_price": result.get("limit_price", payload["limit_price"]),
            "status": result.get("status", "unknown"),
        }


def execute_order_plan(*, client: AlpacaPaperClient,
                       orders: list[dict[str, Any]], submit: bool = False) -> dict[str, Any]:
    """Preflight a plan; optional submission is restricted to exactly one order."""
    if submit and len(orders) != 1:
        raise ValueError("paper submission accepts exactly one order per snapshot")
    with _paper_execution_lock():
        client.validate_stock_symbols(orders)
        account, positions, open_orders, fills_today = client.snapshot()
        risk = validate_paper_snapshot(
            account=account, positions=positions, open_orders=open_orders,
            fills_today=fills_today, proposed_orders=orders,
        )
        result: dict[str, Any] = {
            "mode": "paper_submit" if submit else "paper_dry_run", "risk": risk,
        }
        if submit:
            result["submitted_order"] = client.submit_limit_buy(orders[0])
        else:
            result["orders"] = orders
        return result


def execute_close_plan(*, client: AlpacaPaperClient,
                       orders: list[dict[str, Any]], submit: bool = False) -> dict[str, Any]:
    """Preflight long-position exits; optionally submit one paper limit sell."""
    if submit and len(orders) != 1:
        raise ValueError("paper close submission accepts exactly one order per snapshot")
    with _paper_execution_lock():
        client.validate_stock_symbols(orders)
        account, positions, open_orders, _fills_today = client.snapshot(
            include_fills_today=False,
        )
        risk = validate_paper_close_snapshot(
            account=account, positions=positions, open_orders=open_orders,
            proposed_orders=orders,
        )
        result: dict[str, Any] = {
            "mode": "paper_close_submit" if submit else "paper_close_dry_run",
            "risk": risk,
        }
        if submit:
            result["submitted_order"] = client.submit_limit_sell(orders[0])
        else:
            result["orders"] = orders
        return result


def preflight_paper_account(*, client: AlpacaPaperClient) -> dict[str, Any]:
    """Read and validate account risk without constructing or sending orders."""
    account, positions, open_orders, fills_today = client.snapshot()
    risk = validate_paper_snapshot(
        account=account, positions=positions, open_orders=open_orders,
        fills_today=fills_today, proposed_orders=[],
    )
    return {"mode": "paper_account_preflight", "risk": risk}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", type=Path,
                      help="JSON object with an orders list of symbol/qty/limit_price")
    mode.add_argument("--close-plan", type=Path,
                      help="paper-only sell-to-close plan, limited to held long shares")
    mode.add_argument("--account-check", action="store_true",
                      help="read the paper account and risk budget without planning or submitting orders")
    parser.add_argument("--submit", action="store_true",
                        help="submit exactly one checked limit buy or close sell to Alpaca paper trading")
    args = parser.parse_args()
    try:
        client = AlpacaPaperClient()
        if args.account_check:
            if args.submit:
                parser.error("--account-check cannot be combined with --submit")
            result = preflight_paper_account(client=client)
        elif args.close_plan:
            orders = load_order_plan(args.close_plan)
            result = execute_close_plan(client=client, orders=orders, submit=args.submit)
        else:
            orders = load_order_plan(args.plan)
            result = execute_order_plan(client=client, orders=orders, submit=args.submit)
    except (OSError, json.JSONDecodeError, ValueError, PaperAPIError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

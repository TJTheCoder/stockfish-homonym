import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import threading
from zoneinfo import ZoneInfo

import pytest
import requests

from stockfish_homonym.train.paper_executor import (
    AlpacaPaperClient,
    AmbiguousPaperSubmit,
    execute_close_plan,
    execute_order_plan,
    load_order_plan,
    preflight_paper_account,
    validate_paper_close_snapshot,
    validate_paper_snapshot,
)


def _orders(*, qty=2, price=100.0):
    return [{"symbol": "AAPL", "qty": qty, "limit_price": price}]


def test_paper_snapshot_caps_gross_at_equity_and_ignores_buying_power():
    result = validate_paper_snapshot(
        account={"status": "ACTIVE", "trading_blocked": False,
                 "equity": "1000", "buying_power": "2000"},
        positions=[{"side": "long", "market_value": "400"}],
        open_orders=[{
            "side": "buy", "type": "limit", "qty": "2",
            "filled_qty": "1", "limit_price": "100", "time_in_force": "day",
            "created_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
        }],
        fills_today=[],
        proposed_orders=_orders(qty=3, price=100),
        daily_cap_usd=1000,
    )
    assert result["gross_after_proposed_usd"] == pytest.approx(800)
    assert result["maximum_gross_leverage"] == 1.0
    assert result["buying_power_used_for_limit"] is False


def test_paper_snapshot_rejects_plan_above_one_x_equity():
    with pytest.raises(ValueError, match="exceeds the 1x"):
        validate_paper_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False,
                     "equity": "1000", "buying_power": "5000"},
            positions=[{"side": "long", "market_value": "600"}],
            open_orders=[], fills_today=[], proposed_orders=_orders(qty=5, price=100),
            daily_cap_usd=1000,
        )


@pytest.mark.parametrize(
    "positions,open_orders,match",
    [
        ([{"side": "short", "market_value": "100"}], [], "short positions"),
        ([], [{"side": "sell", "type": "limit", "qty": "1", "limit_price": "10"}], "open sell"),
        ([], [{"side": "buy", "type": "market", "qty": "1"}], "unbounded buy"),
    ],
)
def test_paper_snapshot_fails_closed_for_shorts_and_unbounded_orders(
    positions, open_orders, match,
):
    with pytest.raises(ValueError, match=match):
        validate_paper_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False,
                     "equity": "1000"}, positions=positions,
            open_orders=open_orders, fills_today=[],
            proposed_orders=_orders(qty=1, price=10),
        )


def test_paper_snapshot_enforces_cumulative_daily_buy_budget():
    with pytest.raises(ValueError, match=r"daily gross buy cap of \$100,000"):
        validate_paper_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False,
                     "equity": "100000"},
            positions=[], open_orders=[],
            fills_today=[{"id": "fill-1", "asset_class": "us_equity", "side": "buy",
                          "qty": "900", "price": "100"}],
            proposed_orders=_orders(qty=101, price=100),
        )


def test_paper_snapshot_daily_buy_budget_is_also_capped_at_account_equity():
    with pytest.raises(ValueError, match=r"daily gross buy cap of \$10,000"):
        validate_paper_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False,
                     "equity": "10000"},
            positions=[], open_orders=[],
            fills_today=[{"id": "fill-from-prior-day-order", "asset_class": "us_equity",
                          "side": "buy", "qty": "90", "price": "100"}],
            proposed_orders=_orders(qty=11, price=100),
        )


def test_paper_snapshot_counts_buy_fills_from_prior_day_open_orders():
    with pytest.raises(ValueError, match=r"daily gross buy cap of \$100,000"):
        validate_paper_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False,
                     "equity": "100000"},
            positions=[], open_orders=[],
            fills_today=[{"id": "fill-from-prior-day-order", "asset_class": "us_equity",
                          "side": "buy", "qty": "1000", "price": "100"}],
            proposed_orders=_orders(qty=1, price=10),
        )


def test_paper_snapshot_rejects_subpenny_limit_prices():
    with pytest.raises(ValueError, match="at most 2 decimals"):
        validate_paper_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False,
                     "equity": "1000"},
            positions=[], open_orders=[], fills_today=[],
            proposed_orders=_orders(qty=1, price=10.001),
        )


def test_paper_close_only_allows_available_long_shares_and_does_not_count_as_entry():
    result = validate_paper_close_snapshot(
        account={"status": "ACTIVE", "trading_blocked": False, "equity": "1000"},
        positions=[{"symbol": "AAPL", "asset_class": "us_equity", "side": "long",
                    "qty": "3", "qty_available": "2", "market_value": "1200"}],
        open_orders=[],
        proposed_orders=[{"symbol": "AAPL", "qty": 2, "limit_price": 100.0}],
    )
    assert result["available_long_shares"] == {"AAPL": 2.0}
    assert result["maximum_gross_leverage"] == 1.0
    assert result["reduces_exposure_only"] is True


@pytest.mark.parametrize(
    "positions,open_orders,order,match",
    [
        ([{"symbol": "AAPL", "asset_class": "us_equity", "side": "long",
           "qty": "2", "qty_available": "2", "market_value": "200"}], [],
         {"symbol": "AAPL", "qty": 3, "limit_price": 100.0}, "exceeds available long"),
        ([], [], {"symbol": "AAPL", "qty": 1, "limit_price": 100.0}, "no long position"),
        ([{"symbol": "AAPL", "asset_class": "us_equity", "side": "short",
           "qty": "2", "qty_available": "2", "market_value": "-200"}], [],
         {"symbol": "AAPL", "qty": 1, "limit_price": 100.0}, "short positions"),
        ([{"symbol": "AAPL", "asset_class": "us_equity", "side": "long",
           "qty": "2", "qty_available": "2", "market_value": "200"}],
         [{"symbol": "AAPL", "side": "sell", "type": "limit"}],
         {"symbol": "AAPL", "qty": 1, "limit_price": 100.0}, "existing order"),
        ([{"symbol": "AAPL", "asset_class": "us_equity", "side": "long",
           "qty": "2", "qty_available": "2", "market_value": "200"}],
         [{"symbol": "TSLA", "side": "sell", "qty": "1", "filled_qty": "0"}],
         {"symbol": "AAPL", "qty": 1, "limit_price": 100.0}, "could create a short"),
    ],
)
def test_paper_close_fails_closed_for_oversell_short_or_racing_order(
    positions, open_orders, order, match,
):
    with pytest.raises(ValueError, match=match):
        validate_paper_close_snapshot(
            account={"status": "ACTIVE", "trading_blocked": False, "equity": "1000"},
            positions=positions, open_orders=open_orders, proposed_orders=[order],
        )


def test_paper_close_accounts_for_unrelated_reserved_long_shares():
    result = validate_paper_close_snapshot(
        account={"status": "ACTIVE", "trading_blocked": False, "equity": "1000"},
        positions=[
            {"symbol": "AAPL", "asset_class": "us_equity", "side": "long",
             "qty": "2", "qty_available": "2", "market_value": "200"},
            {"symbol": "MSFT", "asset_class": "us_equity", "side": "long",
             "qty": "5", "qty_available": "3", "market_value": "500"},
        ],
        open_orders=[{"symbol": "MSFT", "side": "sell", "qty": "2", "filled_qty": "0"}],
        proposed_orders=[{"symbol": "AAPL", "qty": 1, "limit_price": 100.0}],
    )
    assert result["available_long_shares"] == {"AAPL": 2.0}


def test_order_plan_accepts_only_unique_whole_share_limit_buys(tmp_path):
    plan = tmp_path / "orders.json"
    plan.write_text(json.dumps({"orders": _orders(qty=2, price=123.45)}))
    assert load_order_plan(plan) == _orders(qty=2, price=123.45)
    plan.write_text(json.dumps({"orders": _orders(qty=1.5, price=10)}))
    with pytest.raises(ValueError, match="whole share"):
        load_order_plan(plan)


def test_submit_mode_requires_one_order_and_checks_before_submit():
    class Client:
        submitted = False

        def snapshot(self):
            return {"status": "ACTIVE", "trading_blocked": False,
                    "equity": "1000"}, [], [], []

        def validate_stock_symbols(self, orders):
            self.validated_symbols = [order["symbol"] for order in orders]

        def submit_limit_buy(self, order):
            self.submitted = True
            return {"symbol": order["symbol"], "status": "new"}

    client = Client()
    with pytest.raises(ValueError, match="exactly one"):
        execute_order_plan(client=client, orders=_orders() * 2, submit=True)
    assert not client.submitted
    result = execute_order_plan(client=client, orders=_orders(), submit=True)
    assert client.submitted
    assert client.validated_symbols == ["AAPL"]
    assert result["mode"] == "paper_submit"
    assert result["risk"]["maximum_gross_leverage"] == 1.0


def test_close_submit_requires_one_order_and_checks_position_before_submit():
    class Client:
        submitted = False

        def snapshot(self, *, include_fills_today=True):
            return (
                {"status": "ACTIVE", "trading_blocked": False, "equity": "1000"},
                [{"symbol": "AAPL", "asset_class": "us_equity", "side": "long",
                  "qty": "2", "qty_available": "2", "market_value": "200"}],
                [], [],
            )

        def validate_stock_symbols(self, orders):
            self.validated_symbols = [order["symbol"] for order in orders]

        def submit_limit_sell(self, order):
            self.submitted = True
            return {"symbol": order["symbol"], "side": "sell", "status": "new"}

    client = Client()
    with pytest.raises(ValueError, match="exactly one"):
        execute_close_plan(client=client, orders=_orders() * 2, submit=True)
    assert not client.submitted
    result = execute_close_plan(client=client, orders=_orders(qty=2), submit=True)
    assert client.submitted
    assert client.validated_symbols == ["AAPL"]
    assert result["mode"] == "paper_close_submit"
    assert result["risk"]["reduces_exposure_only"] is True


def test_account_preflight_never_submits_an_order():
    class Client:
        def __init__(self):
            self.submit_calls = 0

        def snapshot(self):
            return {"status": "ACTIVE", "trading_blocked": False,
                    "equity": "1000"}, [], [], []

        def submit_limit_buy(self, order):
            self.submit_calls += 1
            raise AssertionError("account preflight must not submit")

    client = Client()
    result = preflight_paper_account(client=client)
    assert result["mode"] == "paper_account_preflight"
    assert result["risk"]["entry_budget_remaining_usd"] == pytest.approx(1000)
    assert client.submit_calls == 0


def test_paper_asset_check_requires_active_tradable_us_equity(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")

    class Response:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    class Session:
        def __init__(self):
            self.headers = {}
            self.urls = []
            self.payload = {
                "symbol": "AAPL", "class": "us_equity", "status": "active",
                "tradable": True,
            }

        def request(self, method, url, **kwargs):
            self.urls.append(url)
            return Response(self.payload)

    session = Session()
    client = AlpacaPaperClient(session=session)
    client.validate_stock_symbols(_orders())
    assert session.urls == ["https://paper-api.alpaca.markets/v2/assets/AAPL"]
    session.payload["class"] = "us_option"
    with pytest.raises(ValueError, match="not a US equity"):
        client.validate_stock_symbols(_orders())


def test_paper_client_is_pinned_to_paper_endpoint_and_does_not_retry_ambiguous_submit(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")
    monkeypatch.setenv("APCA_API_BASE_URL", "https://api.alpaca.markets")

    class Session:
        def __init__(self):
            self.headers = {}
            self.calls = []

        def request(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs))
            raise requests.Timeout("local fake timeout")

    session = Session()
    client = AlpacaPaperClient(session=session)
    with pytest.raises(AmbiguousPaperSubmit):
        client.submit_limit_buy(_orders()[0])
    assert len(session.calls) == 1
    assert session.calls[0][1] == "https://paper-api.alpaca.markets/v2/orders"
    assert session.calls[0][2]["json"]["type"] == "limit"
    assert session.calls[0][2]["json"]["side"] == "buy"


def test_paper_close_submit_uses_sell_limit_on_paper_endpoint_without_retry(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")

    class Session:
        def __init__(self):
            self.headers = {}
            self.calls = []

        def request(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs))
            raise requests.Timeout("local fake timeout")

    session = Session()
    client = AlpacaPaperClient(session=session)
    with pytest.raises(AmbiguousPaperSubmit):
        client.submit_limit_sell(_orders()[0])
    assert len(session.calls) == 1
    assert session.calls[0][1] == "https://paper-api.alpaca.markets/v2/orders"
    assert session.calls[0][2]["json"]["type"] == "limit"
    assert session.calls[0][2]["json"]["side"] == "sell"


def test_paper_snapshot_fetches_positions_open_orders_and_daily_history(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")

    class Response:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    class Session:
        def __init__(self):
            self.headers = {}
            self.urls = []

        def request(self, method, url, **kwargs):
            self.urls.append(url)
            if url.endswith("/v2/account"):
                return Response({"status": "ACTIVE", "trading_blocked": False, "equity": "1000"})
            if url.endswith("/v2/positions"):
                return Response([])
            if "status=open" in url:
                return Response([])
            if "/account/activities/FILL?" in url:
                return Response([])
            if "/v2/orders/" in url:
                return Response({"asset_class": "us_equity"})
            raise AssertionError("unexpected endpoint")

    session = Session()
    client = AlpacaPaperClient(session=session)
    account, positions, open_orders, fills_today = client.snapshot()
    assert account["equity"] == "1000"
    assert positions == open_orders == fills_today == []
    assert len(session.urls) == 4
    assert all(url.startswith("https://paper-api.alpaca.markets/") for url in session.urls)
    assert any("/account/activities/FILL?after=" in url for url in session.urls)


def test_close_snapshot_skips_daily_entry_activity_history(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")

    class Response:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    class Session:
        def __init__(self):
            self.headers = {}
            self.urls = []

        def request(self, method, url, **kwargs):
            self.urls.append(url)
            if url.endswith("/v2/account"):
                return Response({"status": "ACTIVE", "trading_blocked": False,
                                 "equity": "1000"})
            if url.endswith("/v2/positions"):
                return Response([{"symbol": "AAPL", "asset_class": "us_equity",
                                  "side": "long", "qty": "1",
                                  "qty_available": "1", "market_value": "100"}])
            if "status=open" in url:
                return Response([])
            raise AssertionError("close snapshots should not request daily fill history")

    session = Session()
    client = AlpacaPaperClient(session=session)
    account, positions, open_orders, fills = client.snapshot(include_fills_today=False)
    assert account["equity"] == "1000"
    assert positions[0]["qty_available"] == "1"
    assert open_orders == fills == []
    assert len(session.urls) == 3
    assert not any("/account/activities/FILL" in url for url in session.urls)


def test_paper_snapshot_pages_daily_fill_activity(monkeypatch):
    monkeypatch.setenv("APCA_API_KEY_ID", "test-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "test-secret")

    class Response:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return self.payload

    class Session:
        def __init__(self):
            self.headers = {}
            self.fill_urls = []

        def request(self, method, url, **kwargs):
            if url.endswith("/v2/account"):
                return Response({"status": "ACTIVE", "trading_blocked": False, "equity": "1000"})
            if url.endswith("/v2/positions"):
                return Response([])
            if "status=open" in url:
                return Response([])
            if url.endswith("/v2/orders/order-1"):
                return Response({"asset_class": "us_equity"})
            if "/account/activities/FILL?" in url:
                self.fill_urls.append(url)
                if "page_token=" in url:
                    return Response([{"id": "fill-100", "order_id": "order-1", "side": "buy",
                                      "qty": "1", "price": "10"}])
                return Response([
                    {"id": f"fill-{index}", "order_id": "order-1", "side": "buy",
                     "qty": "1", "price": "10"}
                    for index in range(100)
                ])
            raise AssertionError("unexpected endpoint")

    session = Session()
    client = AlpacaPaperClient(session=session)
    _, _, _, fills = client.snapshot()
    assert len(fills) == 101
    assert all(fill["asset_class"] == "us_equity" for fill in fills)
    assert len(session.fill_urls) == 2
    assert "page_token=fill-99" in session.fill_urls[1]


def test_concurrent_paper_entries_serialize_snapshot_and_submit(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    state = {"open_orders": [], "submitted": 0}
    ready = threading.Barrier(2)

    class Client:
        def validate_stock_symbols(self, orders):
            assert orders

        def snapshot(self):
            return (
                {"status": "ACTIVE", "trading_blocked": False, "equity": "1000"},
                [], list(state["open_orders"]), [],
            )

        def submit_limit_buy(self, order):
            state["submitted"] += 1
            state["open_orders"].append({
                "side": "buy", "type": "limit", "qty": str(order["qty"]),
                "filled_qty": "0", "limit_price": str(order["limit_price"]),
            })
            return {"symbol": order["symbol"], "status": "new"}

    def attempt():
        ready.wait()
        try:
            execute_order_plan(
                client=Client(), orders=_orders(qty=7, price=100.0), submit=True,
            )
        except ValueError as exc:
            return str(exc)
        return "submitted"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _index: attempt(), range(2)))

    assert outcomes.count("submitted") == 1
    assert state["submitted"] == 1
    assert any("1x gross exposure cap" in outcome for outcome in outcomes)

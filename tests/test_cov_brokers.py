"""Coverage tests for legacy OANDA / Twelve Data broker clients (mocked)."""
from __future__ import annotations

import json
import threading
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from src.brokers.base_broker import BrokerClient
from src.brokers.oanda_client import OandaClient
from src.brokers.twelvedata_client import TwelveDataClient, _to_twelvedata_symbol

OANDA = "src.brokers.oanda_client"
TD = "src.brokers.twelvedata_client"

INSTRUMENTS = {"instruments": [
    {"name": "USD_JPY", "displayName": "USD/JPY", "type": "CURRENCY",
     "pipLocation": -2, "displayPrecision": 3, "minimumTradeSize": "1",
     "maximumOrderUnits": "100000000", "marginRate": "0.04"},
    {"name": "EUR_USD", "displayName": "EUR/USD", "type": "CURRENCY",
     "pipLocation": -4, "displayPrecision": 5, "minimumTradeSize": "1",
     "maximumOrderUnits": "5000", "marginRate": "0.03"},
    {"name": "GBP_USD"},
]}
ACCOUNT = {"account": {"id": "001", "balance": "2000000", "currency": "JPY",
                       "unrealizedPL": "123.4", "pl": "-50", "NAV": "2000123",
                       "marginAvailable": "1500000"}}
PRICE = {"prices": [{"instrument": "USD_JPY", "tradeable": True,
                     "bids": [{"price": "161.80"}], "asks": [{"price": "161.83"}]}]}
CANDLES = {"candles": [
    {"time": "2026-12-18T00:00:00Z", "complete": True, "volume": 100,
     "mid": {"o": "161.0", "h": "162.0", "l": "160.5", "c": "161.5"}},
    {"time": "2026-12-19T00:00:00Z", "complete": False, "volume": 5,
     "mid": {"o": "161.5", "h": "161.6", "l": "161.4", "c": "161.55"}},
    {"time": "2026-12-20T00:00:00Z", "complete": True,
     "mid": {"o": "161.5", "h": "162.2", "l": "161.2", "c": "161.9"}},
]}
TRADES = {"trades": [
    {"id": "11", "instrument": "USD_JPY", "currentUnits": "1000",
     "price": "161.00", "openTime": "2026-12-20T00:00:00Z",
     "unrealizedPL": "800",
     "stopLossOrder": {"price": "160.70"},
     "takeProfitOrder": {"price": "162.00"}},
    {"id": "12", "instrument": "EUR_USD", "currentUnits": "-500",
     "price": "1.0500", "openTime": "", "unrealizedPL": "-10"},
]}


def oanda(api=True):
    c = OandaClient("tok" if api else "", "acct" if api else "")
    return c


def mock_req(client, side):
    client._request = MagicMock(side_effect=side) if isinstance(side, list) \
        else MagicMock(return_value=side)
    return client._request


# ---------------- OANDA: session / metadata ----------------

def test_oanda_init_env_urls():
    assert oanda()._base_url == OandaClient.PRACTICE_URL
    live = OandaClient("t", "a", environment="live")
    assert live._base_url == OandaClient.LIVE_URL
    assert oanda(api=False)._use_oanda_api is False


def test_oanda_connect_success_and_disconnect():
    c = oanda()
    with patch(f"{OANDA}.requests.Session") as sess:
        mock_req(c, [ACCOUNT, INSTRUMENTS])
        # connect replaces _request? no, instance attr kept; session mocked
        assert c.connect() is True
        assert c._connected and c._paper_balance == 2_000_000
        assert "USD_JPY" in c._instrument_cache
        c.disconnect()
        assert c._session is None and not c._connected
        sess.return_value.close.assert_called()


def test_oanda_connect_invalid_and_exception():
    c = oanda()
    with patch(f"{OANDA}.requests.Session"):
        mock_req(c, {"nope": 1})
        assert c.connect() is False
        mock_req(c, [RuntimeError("boom")])
        assert c.connect() is False


def test_oanda_ensure_session():
    c = oanda()
    with patch.object(c, "connect") as conn:
        c.ensure_session()
        conn.assert_called_once()
        c._connected = True
        c._session = MagicMock()
        c.ensure_session()
        conn.assert_called_once()


def test_oanda_instrument_cache_error_and_info():
    c = oanda()
    mock_req(c, [RuntimeError("x")])
    c._fetch_instrument_cache()  # swallowed
    mock_req(c, INSTRUMENTS)
    info = c.get_instrument_info("USD_JPY")
    assert info["pipLocation"] == -2 and info["displayPrecision"] == 3
    assert c.get_instrument_info("XXX_YYY") == {}
    mock_req(c, None)
    c2 = oanda()
    mock_req(c2, None)
    assert c2.get_instrument_info("USD_JPY") == {}


def test_oanda_pip_helpers():
    c = oanda()
    c._instrument_cache = {"USD_JPY": {"pipLocation": -2, "displayPrecision": 3,
                                       "maximumOrderUnits": 100}}
    assert c.get_pip_location("USD_JPY") == -2
    assert c.get_pip_value("USD_JPY") == pytest.approx(0.01)
    # fallback when cache non-empty but instrument missing
    assert c.get_pip_location("GBP_JPY") == -2
    assert c.get_pip_location("EUR_USD") == -4
    assert c._price_precision("USD_JPY") == 3
    assert c._price_precision("GBP_JPY") == 3
    assert c._price_precision("EUR_USD") == 5
    assert c._format_price(161.8, "USD_JPY") == "161.800"
    assert c._format_price(1.05, "EUR_USD") == "1.05000"


def test_oanda_pip_value_account_currency_and_conversion():
    c = oanda()
    c._instrument_cache = {"USD_JPY": {"pipLocation": -2},
                           "GBP_USD": {"pipLocation": -4}}
    assert c.get_pip_value_in_account_currency("USD_JPY", units=1000) == \
        pytest.approx(10.0)
    with patch.object(c, "_get_conversion_rate", return_value=160.0):
        assert c.get_pip_value_in_account_currency("GBP_USD", units=1000) == \
            pytest.approx(16.0)
    # malformed instrument (no underscore)
    with patch.object(c, "_get_conversion_rate", return_value=2.0):
        assert c.get_pip_value_in_account_currency("XAUUSD") > 0


def test_oanda_conversion_rate_branches():
    c = oanda()
    assert c._get_conversion_rate("JPY", "JPY") == 1.0
    with patch.object(c, "_get_mid_price", side_effect=[160.0]):
        assert c._get_conversion_rate("USD", "JPY") == 160.0
    with patch.object(c, "_get_mid_price", side_effect=[0.0, 0.00625]):
        assert c._get_conversion_rate("USD", "JPY") == pytest.approx(160.0)
    with patch.object(c, "_get_mid_price", side_effect=[0.0, 0.0]):
        assert c._get_conversion_rate("USD", "JPY") == 1.0


def test_oanda_mid_price_branches():
    c = oanda()
    mock_req(c, PRICE)
    assert c._get_mid_price("USD_JPY") == pytest.approx(161.815)
    mock_req(c, {"prices": [{"bids": [], "asks": []}]})
    assert c._get_mid_price("USD_JPY") == 0.0
    mock_req(c, None)
    assert c._get_mid_price("USD_JPY") == 0.0
    mock_req(c, [RuntimeError("x")])
    assert c._get_mid_price("USD_JPY") == 0.0


def test_oanda_calculate_units():
    c = oanda()
    c._instrument_cache = {"USD_JPY": {"pipLocation": -2,
                                       "maximumOrderUnits": 100000}}
    # risk 3000 JPY, stop 0.30 (30 pips), pip/unit 0.01 JPY -> 10000 units
    assert c.calculate_units("USD_JPY", 3000, 0.30) == 10000
    assert c.calculate_units("USD_JPY", 3000, 0) == 0
    assert c.calculate_units("USD_JPY", 10**12, 0.30) == 100000  # capped
    with patch.object(c, "get_pip_value_in_account_currency", return_value=0):
        assert c.calculate_units("USD_JPY", 3000, 0.30) == 0
    with patch.object(c, "get_pip_value", return_value=0):
        assert c.calculate_units("USD_JPY", 3000, 0.30) == 0


# ---------------- OANDA: account / market data ----------------

def test_oanda_account_info():
    c = oanda()
    mock_req(c, ACCOUNT)
    info = c.get_account_info()
    assert info["balance"] == 2_000_000 and info["currency"] == "JPY"
    assert info["available"] == 1_500_000
    mock_req(c, None)
    assert c.get_account_info() == {}
    mock_req(c, [RuntimeError("x")])
    assert c.get_account_info() == {}


def test_oanda_search_markets():
    c = oanda()
    mock_req(c, INSTRUMENTS)
    df = c.search_markets("usd/jpy")
    assert list(df["instrument"]) == ["USD_JPY"]
    mock_req(c, INSTRUMENTS)
    assert len(c.search_markets("USD")) == 3
    mock_req(c, None)
    assert c.search_markets("USD").empty
    mock_req(c, [RuntimeError("x")])
    assert c.search_markets("USD").empty


def test_oanda_market_info():
    c = oanda()
    mock_req(c, PRICE)
    info = c.get_market_info("USD_JPY")
    assert info["bid"] == 161.80 and info["offer"] == 161.83
    assert info["currency"] == "JPY"
    mock_req(c, {"prices": [{"instrument": "EUR_USD", "bids": [], "asks": []}]})
    info = c.get_market_info("EUR_USD")
    assert info["bid"] == 0 and info["currency"] == "USD"
    mock_req(c, {"prices": []})
    assert c.get_market_info("USD_JPY") == {}
    mock_req(c, [RuntimeError("x")])
    assert c.get_market_info("USD_JPY") == {}


def test_oanda_historical_prices():
    c = oanda()
    mock_req(c, CANDLES)
    df = c.get_historical_prices("USD_JPY", "HOUR_4", 99999)
    assert len(df) == 2  # incomplete skipped
    assert df.iloc[0]["close"] == 161.5
    params = c._request.call_args.kwargs["params"]
    assert params["count"] == 5000 and params["granularity"] == "H4"
    assert c.get_historical_prices("USD_JPY", "BOGUS").empty
    mock_req(c, None)
    assert c.get_historical_prices("USD_JPY", "DAY").empty
    mock_req(c, [RuntimeError("x")])
    assert c.get_historical_prices("USD_JPY", "DAY").empty


def test_oanda_historical_by_date_pagination():
    c = oanda()
    page = {"candles": [dict(CANDLES["candles"][0],
                             time=f"2026-01-01T{i:02d}:00:00Z")
                        for i in range(3)]}
    mock_req(c, [page])
    df = c.get_historical_prices_by_date("USD_JPY", "HOUR", "2026-01-01",
                                         "2026-01-02")
    assert len(df) == 3
    # full page then short page -> paginate branch
    big = {"candles": [dict(CANDLES["candles"][0],
                            time="2026-01-01T00:00:00Z")] * 5000}
    mock_req(c, [big, page])
    df = c.get_historical_prices_by_date("USD_JPY", "HOUR", "2026-01-01",
                                         "2026-02-01")
    assert len(df) == 5003
    assert c.get_historical_prices_by_date("USD_JPY", "BAD", "a", "b").empty
    mock_req(c, [None])
    assert c.get_historical_prices_by_date(
        "USD_JPY", "DAY", "2026-01-01", "2026-01-02").empty
    mock_req(c, [RuntimeError("x")])
    assert c.get_historical_prices_by_date(
        "USD_JPY", "DAY", "2026-01-01", "2026-01-02").empty


def test_oanda_candles_to_dataframe_empty():
    assert OandaClient._candles_to_dataframe([]).empty
    only_incomplete = [dict(CANDLES["candles"][1])]
    assert OandaClient._candles_to_dataframe(only_incomplete).empty


# ---------------- OANDA: positions / orders ----------------

def test_oanda_live_positions_df():
    c = oanda()
    mock_req(c, TRADES)
    df = c.get_open_positions()
    assert len(df) == 2
    assert df.iloc[0]["direction"] == "BUY"
    assert df.iloc[1]["direction"] == "SELL"
    assert df.iloc[0]["stopLevel"] == 160.70
    assert pd.isna(df.iloc[1]["stopLevel"]) or df.iloc[1]["stopLevel"] is None
    mock_req(c, {"trades": []})
    assert c.get_open_positions().empty
    mock_req(c, None)
    assert c.get_open_positions().empty
    mock_req(c, [RuntimeError("x")])
    assert c.get_open_positions().empty
    assert c.get_working_orders().empty


def test_oanda_paper_position_lifecycle():
    c = oanda(api=False)
    assert c.get_open_positions().empty
    assert c.get_positions() == []
    with patch.object(c, "get_market_info",
                      return_value={"bid": 161.80, "offer": 161.83}):
        r = c.open_position("USD_JPY", "BUY", 1000, stop_loss=161.5,
                            take_profit=162.5)
    assert r["success"] and r["level"] == 161.83
    deal = r["deal_id"]
    df = c.get_open_positions()
    assert len(df) == 1 and df.iloc[0]["dealId"] == deal
    positions = c.get_positions()
    assert positions[0]["direction"] == "BUY"
    assert positions[0]["stop_loss"] == 161.5
    # update
    assert c.update_position(deal, stop_level=161.6)["success"]
    assert c.update_position(deal, limit_level=162.6)["success"]
    assert c._paper_positions["USD_JPY"]["stop_loss"] == 161.6
    assert not c.update_position("PAPER-999999", stop_level=1)["success"]
    # close
    assert not c.close_position("PAPER-999999", "SELL", 1000)["success"]
    assert c.close_position(deal, "SELL", 1000)["success"]
    assert c.get_positions() == []


def test_oanda_paper_open_sell_and_failures():
    c = oanda(api=False)
    with patch.object(c, "get_market_info",
                      return_value={"bid": 161.80, "offer": 161.83}):
        r = c.open_position("USD_JPY", "SELL", 500)
    assert r["level"] == 161.80 and r["stop_level"] == 0
    with patch.object(c, "get_market_info", return_value={}):
        assert not c.open_position("EUR_USD", "BUY", 1)["success"]
    with patch.object(c, "get_market_info", side_effect=RuntimeError("x")):
        assert not c.open_position("EUR_USD", "BUY", 1)["success"]


def test_oanda_paper_close_update_exceptions():
    c = oanda(api=False)
    c._paper_positions = {"USD_JPY": {"deal_id": "P1"}}
    # iterating fine; force exception via broken dict-like
    class Boom(dict):
        def items(self):
            raise RuntimeError("boom")
    c._paper_positions = Boom()
    assert not c._close_paper_position("P1")["success"]
    assert not c._update_paper_position("P1", 1.0, None)["success"]


def test_oanda_live_open_position_payloads():
    c = oanda()
    c._instrument_cache = {"USD_JPY": {"pipLocation": -2, "displayPrecision": 3}}
    fill = {"orderFillTransaction": {"price": "161.831",
                                     "tradeOpened": {"tradeID": "99"}}}
    req = mock_req(c, fill)
    r = c.open_position("USD_JPY", "BUY", 1000, stop_loss=161.531,
                        take_profit=162.431)
    assert r["success"] and r["deal_id"] == "OANDA-99"
    body = req.call_args.kwargs["json_body"]["order"]
    assert body["units"] == "1000"
    assert body["stopLossOnFill"]["price"] == "161.531"
    assert body["takeProfitOnFill"]["price"] == "162.431"
    # sell, no SL/TP
    req = mock_req(c, fill)
    r = c.open_position("USD_JPY", "SELL", 500)
    body = req.call_args.kwargs["json_body"]["order"]
    assert body["units"] == "-500" and "stopLossOnFill" not in body
    # rejected
    mock_req(c, {"orderRejectTransaction": {"rejectReason": "INSUFFICIENT"}})
    r = c.open_position("USD_JPY", "BUY", 1000)
    assert not r["success"] and r["reason"] == "INSUFFICIENT"
    # no response / exception
    mock_req(c, None)
    assert not c.open_position("USD_JPY", "BUY", 1000)["success"]
    mock_req(c, [RuntimeError("x")])
    assert not c.open_position("USD_JPY", "BUY", 1000)["success"]


def test_oanda_live_close_and_update():
    c = oanda()
    c._instrument_cache = {"USD_JPY": {"pipLocation": -2, "displayPrecision": 3}}
    mock_req(c, {"orderFillTransaction": {"pl": "800.5", "price": "161.9"}})
    r = c.close_position("OANDA-11", "SELL", 1000)
    assert r["success"] and r["realized_pl"] == 800.5
    mock_req(c, {"error": "no"})
    assert not c.close_position("OANDA-11", "SELL", 1000)["success"]
    mock_req(c, None)
    assert not c.close_position("OANDA-11", "SELL", 1000)["success"]
    mock_req(c, [RuntimeError("x")])
    assert not c.close_position("OANDA-11", "SELL", 1000)["success"]
    # update both / one / none / failure
    req = mock_req(c, {"ok": True})
    assert c.update_position("OANDA-11", stop_level=161.6,
                             limit_level=162.6, epic="USD_JPY")["success"]
    body = req.call_args.kwargs["json_body"]
    assert body["stopLoss"]["price"] == "161.600"
    assert body["takeProfit"]["price"] == "162.600"
    assert c.update_position("OANDA-11", epic="USD_JPY")["success"]
    mock_req(c, None)
    assert not c.update_position("OANDA-11", stop_level=1.0,
                                 epic="USD_JPY")["success"]
    mock_req(c, [RuntimeError("x")])
    assert not c.update_position("OANDA-11", stop_level=1.0,
                                 epic="USD_JPY")["success"]


def test_oanda_get_positions_live_and_errors():
    c = oanda()
    mock_req(c, TRADES)
    pos = c.get_positions()
    assert pos[0]["deal_id"] == "OANDA-11" and pos[0]["size"] == 1000
    assert pos[1]["direction"] == "SELL" and pos[1]["stop_loss"] == 0.0
    mock_req(c, None)
    assert c.get_positions() == []
    mock_req(c, [RuntimeError("x")])
    assert c.get_positions() == []
    assert c.get_client_sentiment("USD_JPY")["long_pct"] == 50


def test_oanda_closed_trades():
    c = oanda()
    mock_req(c, {"trade": {"realizedPL": "500", "averageClosePrice": "161.9",
                           "closeTime": "2026-12-20T01:00:00Z"}})
    r = c.get_closed_trade("OANDA-11")
    assert r["realized_pl"] == 500 and r["exit_price"] == 161.9
    mock_req(c, None)
    assert c.get_closed_trade("11") is None
    mock_req(c, [RuntimeError("x")])
    assert c.get_closed_trade("11") is None
    assert oanda(api=False).get_closed_trade("11") is None

    mock_req(c, {"trades": [{"id": "11", "instrument": "USD_JPY",
                             "realizedPL": "500",
                             "averageClosePrice": "161.9",
                             "closeTime": "t"}]})
    rows = c.get_closed_trades(9999)
    assert rows[0]["trade_id"] == "OANDA-11"
    assert c._request.call_args.kwargs["params"]["count"] == 500
    mock_req(c, None)
    assert c.get_closed_trades() == []
    mock_req(c, [RuntimeError("x")])
    assert c.get_closed_trades() == []
    assert oanda(api=False).get_closed_trades() == []


# ---------------- OANDA: _request + streaming ----------------

def fake_response(status=200, payload=None, headers=None):
    resp = MagicMock()
    resp.status_code = status
    resp.headers = headers or {}
    resp.text = json.dumps(payload or {})
    resp.json.return_value = payload or {}
    if status >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            response=resp)
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_oanda_request_success_creates_session():
    c = oanda()
    with patch(f"{OANDA}.requests.Session") as sess:
        sess.return_value.request.return_value = fake_response(
            200, {"ok": 1})
        assert c._request("GET", "/v3/accounts") == {"ok": 1}
        assert sess.return_value.headers.update.called


def test_oanda_request_429_retry():
    c = oanda()
    c._session = MagicMock()
    c._session.request.side_effect = [
        fake_response(429, {}, {"Retry-After": "1"}),
        fake_response(200, {"ok": 2}),
    ]
    with patch(f"{OANDA}.time.sleep") as sleep:
        assert c._request("GET", "/x") == {"ok": 2}
        sleep.assert_called_once_with(1)


def test_oanda_request_http_and_request_errors():
    c = oanda()
    c._session = MagicMock()
    c._session.request.return_value = fake_response(400, {"e": 1})
    assert c._request("GET", "/x") is None
    c._session.request.side_effect = requests.exceptions.Timeout("t")
    assert c._request("GET", "/x") is None


def test_oanda_request_connection_retry_then_success():
    c = oanda()
    first = MagicMock()
    first.request.side_effect = requests.exceptions.ConnectionError("dns")
    c._session = first
    with patch(f"{OANDA}.requests.Session") as sess, \
            patch(f"{OANDA}.time.sleep"):
        sess.return_value.request.return_value = fake_response(200, {"ok": 3})
        assert c._request("GET", "/x") == {"ok": 3}


def test_oanda_request_connection_exhausted():
    c = oanda()
    c._session = MagicMock()
    c._session.request.side_effect = requests.exceptions.ConnectionError("dns")
    with patch(f"{OANDA}.requests.Session") as sess, \
            patch(f"{OANDA}.time.sleep"):
        sess.return_value.request.side_effect = \
            requests.exceptions.ConnectionError("dns")
        assert c._request("GET", "/x") is None


def test_oanda_stream_prices():
    c = oanda()
    lines = [
        b"",
        b"not-json",
        json.dumps({"type": "HEARTBEAT"}).encode(),
        json.dumps({"type": "PRICE", "instrument": "USD_JPY",
                    "bids": [{"price": "161.80"}],
                    "asks": [{"price": "161.83"}],
                    "time": "t1"}).encode(),
        json.dumps({"type": "PRICE", "instrument": "EUR_USD",
                    "bids": [], "asks": [], "time": "t2"}).encode(),
    ]
    resp = MagicMock()
    resp.iter_lines.return_value = lines
    resp.raise_for_status.return_value = None
    ctx = MagicMock()
    ctx.__enter__.return_value = resp
    ctx.__exit__.return_value = False
    stop = threading.Event()
    seen = []

    def on_price(inst, bid, ask, ts):
        seen.append((inst, bid, ask))
        if len(seen) == 2:
            stop.set()
    with patch(f"{OANDA}.requests.get", return_value=ctx):
        c.stream_prices(["USD_JPY"], on_price, stop)
    assert seen[0] == ("USD_JPY", 161.80, 161.83)
    assert seen[1] == ("EUR_USD", 0.0, 0.0)


def test_oanda_stream_reconnect_and_stop():
    c = oanda(environment="live") if False else \
        OandaClient("t", "a", environment="live")
    stop = threading.Event()
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        stop.set()
        raise requests.exceptions.ConnectionError("down")
    with patch(f"{OANDA}.requests.get", side_effect=flaky), \
            patch(f"{OANDA}.time.sleep"):
        c.stream_prices(["USD_JPY"], lambda *a: None, stop)
    assert calls["n"] == 1
    # reconnect sleep path: error, sleep(3), then stop observed
    stop2 = threading.Event()
    with patch(f"{OANDA}.requests.get",
               side_effect=requests.exceptions.ConnectionError("down")), \
            patch(f"{OANDA}.time.sleep",
                  side_effect=lambda *_: stop2.set()) as sleep:
        c.stream_prices(["USD_JPY"], lambda *a: None, stop2)
        sleep.assert_called_once_with(3)
    # already stopped: no request at all
    with patch(f"{OANDA}.requests.get") as get:
        c.stream_prices(["USD_JPY"], lambda *a: None, stop)
        get.assert_not_called()


def test_oanda_stream_stop_mid_iteration():
    c = oanda()
    stop = threading.Event()
    resp = MagicMock()

    def gen():
        yield json.dumps({"type": "PRICE", "instrument": "USD_JPY",
                          "bids": [{"price": "1"}], "asks": [{"price": "2"}],
                          "time": "t"}).encode()
        stop.set()
        yield b"{}"
    resp.iter_lines.side_effect = gen
    ctx = MagicMock()
    ctx.__enter__.return_value = resp
    ctx.__exit__.return_value = False
    with patch(f"{OANDA}.requests.get", return_value=ctx):
        c.stream_prices(["USD_JPY"], lambda *a: None, stop)


# ---------------- Twelve Data ----------------

def td():
    c = TwelveDataClient("key")
    c._min_request_interval = 0
    return c


VALUES = {"values": [
    {"datetime": "2026-12-20", "open": "161.5", "high": "162.2",
     "low": "161.2", "close": "161.9", "volume": "123"},
    {"datetime": "2026-12-19", "open": "161.0", "high": "162.0",
     "low": "160.5", "close": "161.5"},
]}


def test_td_symbol_conversion():
    assert _to_twelvedata_symbol("USD_JPY") == "USD/JPY"
    assert _to_twelvedata_symbol("USD/JPY") == "USD/JPY"
    assert _to_twelvedata_symbol("XAUUSD") == "XAUUSD"


def test_td_connect_branches():
    c = td()
    with patch(f"{TD}.requests.Session"):
        mock_req(c, VALUES)
        assert c.connect() is True and c._connected
        c.disconnect()
        assert c._session is None
        mock_req(c, {"code": 401})
        assert c.connect() is False
        mock_req(c, {"code": 500})
        assert c.connect() is False
        mock_req(c, None)
        assert c.connect() is False
        mock_req(c, [RuntimeError("x")])
        assert c.connect() is False


def test_td_ensure_session_and_account():
    c = td()
    with patch.object(c, "connect") as conn:
        c.ensure_session()
        conn.assert_called_once()
        c._connected = True
        c._session = MagicMock()
        c.ensure_session()
        conn.assert_called_once()
    info = c.get_account_info()
    assert info["balance"] == 1_000_000
    c.apply_trade_pnl(5000)
    c.apply_trade_pnl(-2000)
    info = c.get_account_info()
    assert info["balance"] == 1_003_000 and info["profit_loss"] == 3000
    assert c.get_working_orders().empty
    assert c.get_client_sentiment("USD/JPY")["short_pct"] == 50


def test_td_search_markets():
    c = td()
    mock_req(c, {"data": [
        {"symbol": "USD/JPY", "instrument_name": "US Dollar/Japanese Yen",
         "instrument_type": "Physical Currency", "exchange": "Forex"},
        {"symbol": "AAPL", "instrument_name": "Apple",
         "instrument_type": "Common Stock", "exchange": "NASDAQ"},
    ]})
    df = c.search_markets("USD")
    assert list(df["instrument"]) == ["USD/JPY"]
    mock_req(c, None)
    assert c.search_markets("USD").empty
    mock_req(c, [RuntimeError("x")])
    assert c.search_markets("USD").empty


def test_td_market_info():
    c = td()
    mock_req(c, {"price": "161.815"})
    info = c.get_market_info("USD_JPY")
    assert info["spread"] == 0.02 and info["currency"] == "JPY"
    assert info["bid"] < 161.815 < info["offer"]
    mock_req(c, {"price": "1.0500"})
    info = c.get_market_info("EUR_USD")
    assert info["spread"] == 0.00020 and info["currency"] == "USD"
    mock_req(c, {})
    assert c.get_market_info("USD_JPY") == {}
    mock_req(c, [RuntimeError("x")])
    assert c.get_market_info("USD_JPY") == {}


def test_td_historical():
    c = td()
    mock_req(c, VALUES)
    df = c.get_historical_prices("USD_JPY", "HOUR_4", 99999)
    assert len(df) == 2
    assert df.iloc[0]["close"] == 161.5  # sorted ascending
    assert df.iloc[1]["volume"] == 123
    assert c._request.call_args.args[1]["outputsize"] == 5000
    assert c.get_historical_prices("USD_JPY", "BOGUS").empty
    mock_req(c, {"message": "bad symbol"})
    assert c.get_historical_prices("XXX", "DAY").empty
    mock_req(c, None)
    assert c.get_historical_prices("USD_JPY", "DAY").empty
    mock_req(c, [RuntimeError("x")])
    assert c.get_historical_prices("USD_JPY", "DAY").empty


def test_td_historical_by_date():
    c = td()
    mock_req(c, VALUES)
    df = c.get_historical_prices_by_date("USD_JPY", "DAY", "2026-12-01",
                                         "2026-12-20")
    assert len(df) == 2
    assert c.get_historical_prices_by_date("USD_JPY", "BAD", "a", "b").empty
    mock_req(c, None)
    assert c.get_historical_prices_by_date(
        "USD_JPY", "DAY", "2026-12-01", "2026-12-20").empty
    mock_req(c, [RuntimeError("x")])
    assert c.get_historical_prices_by_date(
        "USD_JPY", "DAY", "2026-12-01", "2026-12-20").empty
    assert TwelveDataClient._values_to_dataframe([]).empty


def test_td_paper_lifecycle():
    c = td()
    assert c.get_open_positions().empty
    with patch.object(c, "get_market_info",
                      return_value={"bid": 161.80, "offer": 161.83}):
        r1 = c.open_position("USD_JPY", "BUY", 1000, stop_loss=161.5,
                             take_profit=162.5)
        r2 = c.open_position("EUR_USD", "SELL", 500)
    assert r1["level"] == 161.83 and r2["level"] == 161.80
    df = c.get_open_positions()
    assert len(df) == 2
    assert c.update_position(r1["deal_id"], stop_level=161.6)["success"]
    assert c.update_position(r1["deal_id"], limit_level=162.6)["success"]
    assert not c.update_position("PAPER-999999", stop_level=1)["success"]
    assert not c.close_position("PAPER-999999", "SELL", 1)["success"]
    assert c.close_position(r1["deal_id"], "SELL", 1000)["success"]
    assert len(c.get_open_positions()) == 1


def test_td_paper_failures():
    c = td()
    with patch.object(c, "get_market_info", return_value={}):
        assert not c.open_position("USD_JPY", "BUY", 1)["success"]
    with patch.object(c, "get_market_info", side_effect=RuntimeError("x")):
        assert not c.open_position("USD_JPY", "BUY", 1)["success"]

    class Boom(dict):
        def __contains__(self, k):
            raise RuntimeError("boom")
    c._paper_positions = Boom()
    assert not c.close_position("P1", "SELL", 1)["success"]
    assert not c.update_position("P1", stop_level=1)["success"]


def td_response(payload, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = payload
    if status >= 400:
        err = requests.exceptions.HTTPError(response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_td_request_success_and_rate_limit_wait():
    c = td()
    c._min_request_interval = 8.0
    c._last_request_time = 1000.0
    c._session = MagicMock()
    c._session.get.return_value = td_response({"price": "1"})
    with patch(f"{TD}.time.time", side_effect=[1001.0, 1009.0]), \
            patch(f"{TD}.time.sleep") as sleep:
        assert c._request("/price", {"symbol": "USD/JPY"}) == {"price": "1"}
        sleep.assert_called_once()
    params = c._session.get.call_args.kwargs["params"]
    assert params["apikey"] == "key"


def test_td_request_creates_session_and_error_status():
    c = td()
    with patch(f"{TD}.requests.Session") as sess:
        sess.return_value.get.return_value = td_response(
            {"status": "error", "code": 400, "message": "bad"})
        out = c._request("/price")
        assert out["code"] == 400


def test_td_request_429_then_success():
    c = td()
    c._session = MagicMock()
    c._session.get.side_effect = [
        td_response({"status": "error", "code": 429}),
        td_response({"price": "2"}),
    ]
    with patch(f"{TD}.time.sleep") as sleep:
        assert c._request("/price", {}) == {"price": "2"}
        assert sleep.called


def test_td_request_connection_retry_success_and_exhausted():
    c = td()
    c._session = MagicMock()
    c._session.get.side_effect = requests.exceptions.ConnectionError("dns")
    with patch(f"{TD}.requests.Session") as sess, \
            patch(f"{TD}.time.sleep"):
        sess.return_value.get.return_value = td_response({"ok": 1})
        assert c._request("/price", {}) == {"ok": 1}
    c2 = td()
    c2._session = MagicMock()
    c2._session.get.side_effect = requests.exceptions.ConnectionError("dns")
    with patch(f"{TD}.requests.Session") as sess, \
            patch(f"{TD}.time.sleep"):
        sess.return_value.get.side_effect = \
            requests.exceptions.ConnectionError("dns")
        assert c2._request("/price", {}) is None


def test_td_request_timeout_retry_and_exhausted():
    c = td()
    c._session = MagicMock()
    c._session.get.side_effect = [
        requests.exceptions.Timeout("t"), td_response({"ok": 2})]
    with patch(f"{TD}.time.sleep"):
        assert c._request("/price", {}) == {"ok": 2}
    c2 = td()
    c2._session = MagicMock()
    c2._session.get.side_effect = requests.exceptions.Timeout("t")
    with patch(f"{TD}.time.sleep"):
        assert c2._request("/price", {}) is None


def test_td_request_http_5xx_retry_and_4xx():
    c = td()
    c._session = MagicMock()
    c._session.get.side_effect = [td_response({}, 503), td_response({"ok": 3})]
    with patch(f"{TD}.time.sleep"):
        assert c._request("/price", {}) == {"ok": 3}
    c2 = td()
    c2._session = MagicMock()
    c2._session.get.return_value = td_response({}, 404)
    assert c2._request("/price", {}) is None
    # 5xx exhausted
    c3 = td()
    c3._session = MagicMock()
    c3._session.get.return_value = td_response({}, 500)
    with patch(f"{TD}.time.sleep"):
        assert c3._request("/price", {}) is None


def test_td_request_generic_error():
    c = td()
    c._session = MagicMock()
    c._session.get.side_effect = requests.exceptions.TooManyRedirects("r")
    assert c._request("/price", {}) is None


# ---------------- base broker ----------------

def test_base_broker_is_abstract():
    with pytest.raises(TypeError):
        BrokerClient()  # type: ignore[abstract]
    for name in ("connect", "disconnect", "ensure_session",
                 "get_account_info", "get_historical_prices",
                 "get_market_info", "get_positions", "get_open_positions",
                 "open_position", "close_position", "update_position"):
        assert getattr(BrokerClient, name).__isabstractmethod__

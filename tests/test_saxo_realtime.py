"""Saxo client + realtime engine tests (stdlib only, no network)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.brokers.saxo_client import SaxoClient, SaxoError
from src.realtime_engine import JST, RealtimeEngine
from src.strategies.supervisor_judgment import JudgmentFeed, parse_judgment


def fake_transport(calls):
    def transport(method, url, body, headers):
        calls.append((method, url, body))
        if url.endswith("/port/v1/accounts/me"):
            return 200, {"Data": [{"AccountKey": "KEY", "AccountId": "1"}]}
        if "/trade/v1/infoprices" in url:
            return 200, {"Quote": {"Bid": 161.80, "Ask": 161.81,
                                   "Mid": 161.805, "MarketState": "Open"},
                         "LastUpdated": "2026-12-21T00:00:00Z"}
        if url.endswith("/trade/v2/orders"):
            return 200, {"OrderId": "42"}
        return 200, {"Data": []}
    return transport


def test_saxo_market_info_and_entry_has_mandatory_stop_no_tp():
    calls = []
    client = SaxoClient(auth="token", access_token="x",
                        transport=fake_transport(calls))
    info = client.get_market_info("USD_JPY")
    assert info["market_open"] and info["bid"] == 161.80
    result = client.open_position("USD_JPY", "BUY", 1000, stop_loss=161.51)
    assert result["order_id"] == "42"
    body = [c[2] for c in calls if c[0] == "POST"][0]
    assert body["Uic"] == 42 and body["Amount"] == 1000
    assert len(body["Orders"]) == 1  # stop only, no take-profit
    assert body["Orders"][0]["OrderType"] == "Stop"
    assert body["Orders"][0]["OrderPrice"] == 161.51


def test_saxo_refuses_entry_without_stop_and_live_without_confirm(monkeypatch):
    client = SaxoClient(auth="token", access_token="x",
                        transport=fake_transport([]))
    with pytest.raises(SaxoError):
        client.open_position("USD_JPY", "BUY", 1000, stop_loss=0)
    monkeypatch.delenv("SAXO_LIVE_CONFIRM", raising=False)
    with pytest.raises(SaxoError):
        SaxoClient(environment="live", auth="token", access_token="x")


def test_judgment_parse_and_freshness(tmp_path):
    now = datetime.now(timezone.utc)
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "buy", "confidence": "中", "headline": "買い",
        "updatedAt": now.isoformat()}))
    judgment = JudgmentFeed(file_path=str(feed_file)).poll()
    assert judgment.is_actionable and judgment.is_fresh(90)
    stale = parse_judgment({"judgment": "sell",
                            "updatedAt": (now - timedelta(hours=3)).isoformat()})
    assert not stale.is_fresh(90)
    assert parse_judgment({"judgment": "bogus"}).judgment == "skip"


class FakeClient:
    environment = "sim"

    def __init__(self):
        self.price = 161.80
        self.position = None
        self.stop_order = None
        self.entries = []
        self.stop_moves = []
        self.closed = 0

    def resolve_uic(self, instrument):
        return 42

    def get_market_info(self, instrument):
        return {"bid": self.price - 0.005, "ask": self.price + 0.005,
                "mid": self.price, "market_open": True,
                "last_updated": "2026-12-21T00:00:00Z"}

    def get_positions(self):
        return [self.position] if self.position else []

    def get_orders(self):
        return [self.stop_order] if self.stop_order else []

    def open_position(self, instrument, direction, size, stop_loss=0,
                      take_profit=0):
        assert stop_loss and not take_profit
        self.entries.append((direction, size, stop_loss))
        self.position = {"uic": 42, "direction": direction, "size": size,
                         "entry_price": self.price}
        self.stop_order = {"order_id": "S1", "order_type": "Stop",
                           "price": stop_loss, "uic": 42}
        return {"order_id": "E1"}

    def update_position(self, order_id, stop_level=None, **kw):
        self.stop_moves.append((order_id, stop_level))
        self.stop_order["price"] = stop_level
        return True

    def close_position(self, instrument="USD_JPY"):
        self.closed += 1
        self.position = None
        return {"order_id": "C1"}

    def cancel_order(self, order_id):
        self.stop_order = None
        return True

    def place_stop_order(self, instrument, direction, size, stop_price):
        self.stop_order = {"order_id": "S2", "order_type": "Stop",
                           "price": stop_price, "uic": 42}
        return {"order_id": "S2"}


def make_engine(tmp_path, judgment="buy", age_min=0):
    client = FakeClient()
    feed_file = tmp_path / "judgment.json"
    updated = datetime.now(timezone.utc) - timedelta(minutes=age_min)
    feed_file.write_text(json.dumps({
        "judgment": judgment, "confidence": "中", "headline": "test",
        "updatedAt": updated.isoformat()}))
    engine = RealtimeEngine(client=client,
                            feed=JudgmentFeed(file_path=str(feed_file)),
                            data_dir=tmp_path / "data")
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0  # always open
    return engine, client, feed_file


def test_engine_enters_once_with_stop_and_trails(tmp_path):
    engine, client, _ = make_engine(tmp_path)
    status = engine.tick()
    assert len(client.entries) == 1
    assert client.entries[0][0] == "BUY"
    assert abs(client.entries[0][2] - (161.805 - 0.30)) < 0.001
    engine.tick()  # duplicate prevention: position already open
    assert len(client.entries) == 1
    # +40pips: stop ratchets to best-30pips (above breakeven area)
    client.price = 162.20
    status = engine.tick()
    assert client.stop_moves and client.stop_moves[-1][1] == 161.90
    assert status["position"]["unrealized_pips"] == 40.0
    # Price falls back: stop never moves against the position
    client.price = 162.00
    engine.tick()
    assert client.stop_order["price"] == 161.90


def test_engine_skip_and_stale_judgment_do_not_enter(tmp_path):
    engine, client, _ = make_engine(tmp_path, judgment="skip")
    status = engine.tick()
    assert not client.entries
    assert "skip" in status["entry_block_reason"]

    engine2, client2, _ = make_engine(tmp_path, judgment="buy", age_min=200)
    status2 = engine2.tick()
    assert not client2.entries
    assert "stale" in status2["entry_block_reason"]


def test_engine_closes_on_judgment_flip(tmp_path):
    engine, client, feed_file = make_engine(tmp_path, judgment="buy")
    engine.tick()
    assert client.position
    feed_file.write_text(json.dumps({
        "judgment": "sell", "confidence": "中", "headline": "flip",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    engine._last_judgment_poll = 0
    engine.tick()
    assert client.closed == 1 and client.position is None


def test_entry_blocked_at_night_and_by_kill_switch(tmp_path):
    engine, client, _ = make_engine(tmp_path)
    engine.no_entry_start_hour, engine.no_entry_end_hour = 0, 7
    judgment = engine.feed.poll()
    night = datetime(2026, 12, 21, 3, 0, tzinfo=JST)
    assert "no-entry" in engine.entry_block_reason(judgment, True, night)
    engine.kill_path.touch()
    day = datetime(2026, 12, 21, 12, 0, tzinfo=JST)
    assert "kill" in engine.entry_block_reason(judgment, True, day)


def test_sim_may_enter_at_night_live_keeps_guard(tmp_path, monkeypatch):
    # Owner instruction 2026-12-21: SIM only, 00:00-07:00 JST entries
    # allowed; live keeps the no-entry guard by default.
    for name in ("NO_ENTRY_START_HOUR", "NO_ENTRY_END_HOUR",
                 "SAXO_AI_CONNECTOR"):
        monkeypatch.delenv(name, raising=False)
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "buy", "confidence": "中", "headline": "test",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    night = datetime(2026, 12, 21, 3, 0, tzinfo=JST)

    sim_engine = RealtimeEngine(
        client=FakeClient(),
        feed=JudgmentFeed(file_path=str(feed_file)),
        data_dir=tmp_path / "sim-data")
    assert (sim_engine.no_entry_start_hour,
            sim_engine.no_entry_end_hour) == (0, 0)
    assert sim_engine.entry_block_reason(
        sim_engine.feed.poll(), True, night) == ""

    class LiveFakeClient(FakeClient):
        environment = "live"

    live_engine = RealtimeEngine(
        client=LiveFakeClient(),
        feed=JudgmentFeed(file_path=str(feed_file)),
        data_dir=tmp_path / "live-data")
    assert (live_engine.no_entry_start_hour,
            live_engine.no_entry_end_hour) == (0, 7)
    assert "no-entry" in live_engine.entry_block_reason(
        live_engine.feed.poll(), True, night)


def test_stop_repair_preserves_trailing_progress(tmp_path):
    # Saxo SIM drops stops ~07:15 JST; repair must not reset the
    # trailed stop back to entry-30pips.
    engine, client, _ = make_engine(tmp_path)
    engine.tick()
    client.price = 162.20
    engine.tick()  # stop trails to 161.90
    assert client.stop_order["price"] == 161.90
    client.stop_order = None  # Saxo dropped it
    # Force re-adoption path
    engine.state["position"] = dict(engine.state["position"])
    trader = engine.sim_hayachan if hasattr(engine, "sim_hayachan") else engine
    pos = {"uic": 42, "direction": "BUY", "size": 1000,
           "entry_price": client.position["entry_price"]}
    trader._adopt_position(pos, None, client.price)
    assert client.stop_order["price"] == 161.90


def test_stop_repair_preserves_trailing_after_rollover_entry_drift(tmp_path):
    # 2026-12-26: Saxo rollover moved OpenPrice 161.591 -> 161.572
    # overnight, so exact entry-price matching discarded the trailed
    # stop (161.736) and repair reset it to entry-30pips (161.272).
    engine, client, _ = make_engine(tmp_path)
    engine.tick()
    client.price = 162.20
    engine.tick()  # stop trails to 161.90
    assert client.stop_order["price"] == 161.90
    client.stop_order = None  # Saxo dropped it ~07:15 JST
    trader = engine.sim_hayachan if hasattr(engine, "sim_hayachan") else engine
    pos = {"uic": 42, "direction": "BUY", "size": 1000,
           "entry_price": client.position["entry_price"] - 0.019}
    trader._adopt_position(pos, None, client.price)
    assert client.stop_order["price"] == 161.90


def test_trailing_restores_after_price_falls_back_below_trigger(tmp_path):
    # Best price already passed +30pips, then price fell back to
    # +26.8pips while the stop sat at entry-30pips after a repair:
    # the ratchet must still restore best-30pips (below price).
    engine, client, _ = make_engine(tmp_path)
    engine.tick()
    client.price = 162.20
    engine.tick()  # stop trails to 161.90, best 162.20
    client.stop_order["price"] = 161.505  # repair reset it
    trader = engine.sim_hayachan if hasattr(engine, "sim_hayachan") else engine
    trader.state["position"]["stop_price"] = 161.505
    client.price = 162.07  # +26.5pips, still above 161.90
    engine.tick()
    assert client.stop_order["price"] == 161.90


def test_get_orders_maps_open_order_type():
    # Saxo /port/v1/orders/me uses OpenOrderType, not OrderType
    # (verified live 2026-12-26). Reading OrderType made every stop
    # invisible, so daily repair kept placing duplicate stops
    # (11 working sell stops on the hayachan SIM account).
    def transport(method, url, body, headers):
        # get_orders() now sends AccountKey as a query and resolves the
        # account key first (review F15), so match by path substring
        # and answer accounts/me.
        if "/port/v1/accounts/me" in url:
            return 200, {"Data": [{"AccountKey": "KEY", "AccountId": "1"}]}
        if "/port/v1/orders/me" in url:
            return 200, {"Data": [{
                "OrderId": "5042739471", "BuySell": "Sell",
                "OpenOrderType": "Stop", "Price": 161.736,
                "Amount": 1000.0, "Uic": 42, "Status": "Working",
                "AssetType": "FxSpot", "RelatedOpenOrders": []}]}
        return 200, {"Data": []}
    client = SaxoClient(auth="token", access_token="x",
                        transport=transport)
    orders = client.get_orders()
    assert orders[0]["order_type"] == "Stop"
    assert orders[0]["price"] == 161.736


def test_duplicate_stops_cancelled_keeping_known(tmp_path):
    engine, client, _ = make_engine(tmp_path)
    engine.tick()  # entry
    engine.tick()  # adopt BUY position + stop S1
    trader = engine.sim_hayachan if hasattr(engine, "sim_hayachan") else engine
    known_id = trader.state["position"]["stop_order_id"]
    dupes = [
        {"order_id": known_id, "order_type": "Stop", "price": 161.736,
         "uic": 42},
        {"order_id": "DUP1", "order_type": "Stop", "price": 161.272,
         "uic": 42},
        {"order_id": "DUP2", "order_type": "Stop", "price": 161.736,
         "uic": 42},
    ]
    client.get_orders = lambda: list(dupes)
    cancelled = []
    client.cancel_order = lambda oid: cancelled.append(oid) or True
    pos, stop = trader._saxo_position_and_stop()
    assert stop["order_id"] == known_id
    assert sorted(cancelled) == ["DUP1", "DUP2"]

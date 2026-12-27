"""Second SIM account: legacy AI strategy places real SIM orders.

No network: both Saxo clients are stateful fakes. Paper comparison
must keep running whether or not the AI SIM account is configured.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.paper_portfolio import JST
from src.realtime_engine import RealtimeEngine
from src.strategies.supervisor_judgment import JudgmentFeed


class FakeSimClient:
    environment = "sim"

    def __init__(self, account_id="111"):
        self.account_id = account_id
        self.price = 161.80
        self.position = None      # dict like SaxoClient.get_positions()
        self.stop_order = None    # dict like SaxoClient.get_orders()
        self.entries = []
        self.closed = 0
        self.cancelled = []
        self.stop_moves = []
        self.repaired = []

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
        assert stop_loss, "stop is mandatory"
        assert not take_profit, "no preset take-profit"
        ref = self.price + 0.005 if direction == "BUY" \
            else self.price - 0.005
        self.entries.append((direction, size, stop_loss))
        self.position = {"uic": 42, "direction": direction, "size": size,
                         "entry_price": ref}
        self.stop_order = {"uic": 42, "order_type": "Stop",
                           "order_id": "S1", "price": stop_loss}
        return {"order_id": "E1"}

    def close_position(self, instrument="USD_JPY"):
        self.closed += 1
        self.position = None
        return {"order_id": "C1"}

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        self.stop_order = None
        return True

    def update_position(self, order_id, stop_level=None):
        self.stop_moves.append(stop_level)
        if self.stop_order:
            self.stop_order["price"] = stop_level
        return {"order_id": order_id}

    def place_stop_order(self, instrument, direction, size, stop_price):
        self.repaired.append(stop_price)
        self.stop_order = {"uic": 42, "order_type": "Stop",
                           "order_id": "S2", "price": stop_price}
        return {"order_id": "S2"}


def make_engine(tmp_path, judgment="skip", ai_direction="buy",
                ai_fresh=True, with_ai=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    client = FakeSimClient("10000001")
    ai_client = FakeSimClient("10000002") if with_ai else None
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": judgment, "confidence": "中", "headline": "test",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    engine = RealtimeEngine(
        client=client, feed=JudgmentFeed(file_path=str(feed_file)),
        data_dir=tmp_path / "data", ai_client=ai_client)
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    engine.ai_strategy.maybe_refresh = lambda now=None: False
    now = datetime.now(JST)
    engine.ai_strategy._last_refresh_at = now if ai_fresh \
        else now - timedelta(hours=3)
    engine.ai_strategy.last_signal = {
        "direction": ai_direction, "confidence": 70,
        "reasoning": "ai test", "pattern": "double_bottom",
        "updated_at": now.isoformat(), "error": ""}
    return engine, client, ai_client


def test_ai_buy_enters_on_second_account_only(tmp_path):
    engine, client, ai_client = make_engine(tmp_path)
    status = engine.tick()
    assert not client.entries                 # hayachan skip: no order
    assert ai_client.entries == [("BUY", 1000, 161.505)]  # ask-30pips
    engine.tick()                              # adopted, no duplicate
    assert len(ai_client.entries) == 1
    sim_ai = status["sim"]["ai_legacy"]
    assert sim_ai["enabled"] is True
    assert status["sim"]["hayachan"]["position"] is None
    # Paper comparison still runs for both.
    assert status["comparison"]["ai_legacy"]["stats"]["position"]
    events = [json.loads(x) for x in
              (tmp_path / "data" / "realtime-events.jsonl")
              .read_text().splitlines()]
    entry = next(e for e in events if e["kind"] == "entry")
    assert entry["strategy"] == "ai_legacy"
    assert entry["ai_confidence"] == 70


def test_ai_trailing_and_flip_close(tmp_path):
    engine, client, ai_client = make_engine(tmp_path)
    engine.tick()
    engine.tick()  # adopt position
    client.price = ai_client.price = 162.20   # +~40pips
    engine.tick()
    assert ai_client.stop_moves and ai_client.stop_moves[-1] > 161.80
    # Flip to sell: close + cancel leftover stop, no same-tick re-entry.
    engine.ai_strategy.last_signal["direction"] = "sell"
    engine.ai_strategy._last_refresh_at = datetime.now(JST)
    engine.tick()
    assert ai_client.closed == 1
    assert ai_client.cancelled == ["S1"]
    assert len(ai_client.entries) == 1
    # Next tick may enter the new direction.
    engine.tick()
    assert ai_client.entries[-1][0] == "SELL"


def test_ai_guards_block_entry(tmp_path):
    # Stale AI signal.
    engine, _, ai_client = make_engine(tmp_path / "stale", ai_fresh=False)
    status = engine.tick()
    assert not ai_client.entries
    assert "stale" in status["sim"]["ai_legacy"]["entry_block_reason"]
    # Night hours.
    engine, _, ai_client = make_engine(tmp_path / "night")
    engine.no_entry_start_hour, engine.no_entry_end_hour = 0, 24
    status = engine.tick()
    assert not ai_client.entries
    assert "no-entry" in status["sim"]["ai_legacy"]["entry_block_reason"]
    # Kill switch.
    engine, _, ai_client = make_engine(tmp_path / "kill")
    engine.kill_path.touch()
    status = engine.tick()
    assert not ai_client.entries
    assert "kill" in status["sim"]["ai_legacy"]["entry_block_reason"]


def test_ai_sim_disabled_without_connector(tmp_path, monkeypatch):
    monkeypatch.delenv("SAXO_AI_CONNECTOR", raising=False)
    engine, client, _ = make_engine(tmp_path, with_ai=False)
    status = engine.tick()
    assert engine.sim_ai is None
    assert status["sim"]["ai_legacy"]["enabled"] is False
    assert "SAXO_AI_CONNECTOR" in \
        status["sim"]["ai_legacy"]["disabled_reason"]
    # Paper AI still trades.
    assert status["comparison"]["ai_legacy"]["stats"]["position"]


def test_ai_connector_env_builds_second_client(tmp_path, monkeypatch):
    monkeypatch.setenv("SAXO_AI_CONNECTOR", "custom.saxo-openapi-sim-ai")
    client = FakeSimClient()
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({"judgment": "skip"}))
    engine = RealtimeEngine(client=client,
                            feed=JudgmentFeed(file_path=str(feed_file)),
                            data_dir=tmp_path / "data")
    assert engine.ai_client.connector_id == "custom.saxo-openapi-sim-ai"
    assert engine.sim_ai is not None


def test_hayachan_sim_behavior_unchanged(tmp_path):
    engine, client, ai_client = make_engine(
        tmp_path, judgment="buy", ai_direction="skip")
    status = engine.tick()
    assert client.entries == [("BUY", 1000, 161.505)]
    assert not ai_client.entries
    assert status["position"] is None  # adopted next tick (legacy)
    status = engine.tick()
    assert status["position"]["direction"] == "BUY"
    assert status["sim"]["hayachan"]["position"]["direction"] == "BUY"
    assert status["daily_realized_pips"] == 0.0
    # Legacy state file keeps its shape.
    state = json.loads((tmp_path / "data" / "realtime-state.json")
                       .read_text())
    assert set(state) >= {"position", "pending_entry", "daily"}

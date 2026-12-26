"""Dual-strategy comparison tests: paper portfolios + legacy AI signal.

No network: Saxo and Gemini are fakes. The chart image generation in
AIChartAnalyzer runs for real (venv deps) against synthetic candles.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ai_strategy import GeminiRestModel, LegacyAIStrategy
from src.paper_portfolio import JST, PaperPortfolio
from src.realtime_engine import RealtimeEngine
from src.strategies.supervisor_judgment import JudgmentFeed

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=JST)


def make_paper(tmp_path, name="hayachan"):
    return PaperPortfolio(name, tmp_path / f"paper-{name}.json")


# -- PaperPortfolio ---------------------------------------------------------

def test_paper_entry_at_ask_with_mandatory_stop(tmp_path):
    paper = make_paper(tmp_path)
    assert paper.on_signal("skip", 159.99, 160.00, NOW) is None
    assert paper.on_signal("buy", 159.99, 160.00, NOW,
                           guards_ok=False) is None
    pos = paper.on_signal("buy", 159.99, 160.00, NOW, reason="test")
    assert pos["direction"] == "BUY"
    assert pos["entry_price"] == 160.00  # ask (spread included)
    assert pos["stop_price"] == 159.70   # -30pips
    # Same-direction signal while open is a no-op.
    assert paper.on_signal("buy", 160.10, 160.11, NOW) is None
    assert paper.position["entry_price"] == 160.00


def test_paper_stop_loss_closes_at_bid(tmp_path):
    paper = make_paper(tmp_path)
    paper.on_signal("buy", 159.99, 160.00, NOW)
    assert paper.on_quote(159.80, 159.81, NOW) is None
    trade = paper.on_quote(159.70, 159.71, NOW)
    assert trade["reason"] == "stop_loss"
    assert trade["exit_price"] == 159.70
    assert trade["pips"] == -30.0 and trade["jpy"] == -300
    assert paper.position is None
    # Sell side: enter at bid, stop +30pips, close at ask.
    paper.on_signal("sell", 160.00, 160.01, NOW)
    assert paper.position["stop_price"] == 160.30
    trade = paper.on_quote(160.29, 160.30, NOW)
    assert trade["pips"] == -30.0


def test_paper_trailing_ratchet_only_favorable(tmp_path):
    paper = make_paper(tmp_path)
    paper.on_signal("buy", 159.99, 160.00, NOW)
    paper.on_quote(160.31, 160.32, NOW)   # +31pips -> ~breakeven lock
    assert paper.position["stop_price"] == 160.01
    paper.on_quote(160.61, 160.62, NOW)   # +61pips -> lock ~+31
    assert paper.position["stop_price"] == 160.31
    paper.on_quote(160.40, 160.41, NOW)   # pullback: stop stays
    assert paper.position["stop_price"] == 160.31
    trade = paper.on_quote(160.31, 160.32, NOW)
    assert trade["reason"] == "stop_loss" and trade["pips"] == 31.0


def test_paper_signal_flip_closes_without_same_tick_reentry(tmp_path):
    paper = make_paper(tmp_path)
    paper.on_signal("buy", 159.99, 160.00, NOW)
    trade = paper.on_signal("sell", 160.10, 160.11, NOW)
    assert trade["reason"] == "signal_flip" and trade["pips"] == 10.0
    assert paper.position is None  # not re-entered on the same tick
    pos = paper.on_signal("sell", 160.10, 160.11, NOW)
    assert pos["direction"] == "SELL" and pos["entry_price"] == 160.10


def test_paper_daily_loss_limit_blocks_entries(tmp_path):
    paper = make_paper(tmp_path)
    for _ in range(2):  # two -30pips stops = -60 daily limit
        paper.on_signal("buy", 159.99, 160.00, NOW)
        paper.on_quote(159.70, 159.71, NOW)
    assert paper.on_signal("buy", 159.99, 160.00, NOW) is None
    # Next JST day: entries allowed again.
    tomorrow = NOW + timedelta(days=1)
    assert paper.on_signal("buy", 159.99, 160.00, tomorrow) is not None


def test_paper_stats_and_persistence(tmp_path):
    paper = make_paper(tmp_path)
    paper.on_signal("buy", 159.99, 160.00, NOW)
    paper.on_quote(160.31, 160.32, NOW)
    paper.on_quote(160.01, 160.02, NOW)   # trailed stop: +1pip
    paper.on_signal("buy", 159.99, 160.00, NOW)
    paper.on_quote(159.70, 159.71, NOW)   # -30pips
    stats = paper.stats(160.00)
    assert stats["trades"] == 2 and stats["wins"] == 1
    assert stats["win_rate"] == 50.0
    assert stats["total_pips"] == -29.0 and stats["total_jpy"] == -290
    assert stats["profit_factor"] == round(1 / 30, 2)
    assert stats["max_drawdown_pips"] == 30.0
    assert stats["position"] is None
    reloaded = make_paper(tmp_path)
    assert reloaded.stats(160.00)["total_pips"] == -29.0
    assert len(reloaded.state["trades"]) == 2


# -- Legacy AI strategy ------------------------------------------------------

def fake_candles(count=200):
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    candles = []
    price = 160.0
    for i in range(count):
        price += 0.01
        candles.append({
            "time": (start + timedelta(hours=i)).isoformat(),
            "open": price, "high": price + 0.05, "low": price - 0.05,
            "close": price + 0.02, "volume": 1000,
        })
    return candles


class FakeSaxo:
    def __init__(self, candles=None, error=None):
        self.candles = candles if candles is not None else fake_candles()
        self.error = error
        self.calls = []

    def get_historical_prices(self, instrument, resolution, count):
        self.calls.append((instrument, resolution, count))
        if self.error:
            raise self.error
        return self.candles


class FakeModel:
    def __init__(self, payload):
        self.payload = payload
        self.prompts = []

    def generate_content(self, parts):
        self.prompts.append(parts[0])
        return SimpleNamespace(text=json.dumps(self.payload))


def ai_payload(direction="BUY", confidence=70):
    return {"signal": 1, "direction": direction,
            "pattern": "double_bottom", "confidence": confidence,
            "reasoning": "test pattern"}


def test_ai_strategy_maps_signal_above_threshold():
    client = FakeSaxo()
    strategy = LegacyAIStrategy(client, model=FakeModel(ai_payload()))
    signal = strategy.refresh(NOW)
    assert client.calls == [("USD_JPY", "HOUR", 200)]
    assert signal["direction"] == "buy"
    assert signal["confidence"] == 70
    assert signal["pattern"] == "double_bottom"
    assert signal["error"] == ""
    assert strategy.current_direction(NOW) == "buy"
    # Stale beyond interval*1.5 -> skip.
    stale = NOW + timedelta(seconds=3600 * 2)
    assert strategy.current_direction(stale) == "skip"


def test_ai_strategy_below_threshold_is_skip():
    strategy = LegacyAIStrategy(
        FakeSaxo(), model=FakeModel(ai_payload(confidence=40)))
    signal = strategy.refresh(NOW)
    assert signal["direction"] == "skip"
    assert signal["raw_direction"] == "buy"
    assert signal["confidence"] == 40


def test_ai_strategy_error_captured_as_skip():
    strategy = LegacyAIStrategy(
        FakeSaxo(error=RuntimeError("saxo down")), model=FakeModel({}))
    signal = strategy.refresh(NOW)
    assert signal["direction"] == "skip"
    assert "saxo down" in signal["error"]


def test_ai_strategy_maybe_refresh_runs_in_background():
    strategy = LegacyAIStrategy(FakeSaxo(), model=FakeModel(ai_payload()))
    assert strategy.maybe_refresh(NOW) is True
    deadline = time.time() + 30
    while strategy._last_refresh_at is None and time.time() < deadline:
        time.sleep(0.05)
    assert strategy.last_signal["direction"] == "buy"
    # Not due again within the interval.
    assert strategy.maybe_refresh(NOW + timedelta(minutes=5)) is False


def test_gemini_rest_model_payload_and_api_key_header(monkeypatch):
    import src.ai_strategy as ai_module
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"candidates": [{"content": {"parts": [
                {"text": "{\"signal\": 0}"}]}}]}).encode()

    class FakeOpener:
        def open(self, req, timeout=None):
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode())
            return FakeResponse()

    monkeypatch.setattr(ai_module.urllib.request, "build_opener",
                        lambda *a: FakeOpener())
    from PIL import Image
    model = GeminiRestModel(model="gemini-test", api_key="dummy-key")
    resp = model.generate_content(["prompt", Image.new("RGB", (4, 4))])
    assert resp.text == '{"signal": 0}'
    assert captured["url"].endswith(
        "/v1beta/models/gemini-test:generateContent")
    assert captured["headers"].get("X-goog-api-key") == "dummy-key"
    parts = captured["body"]["contents"][0]["parts"]
    assert parts[0] == {"text": "prompt"}
    assert parts[1]["inline_data"]["mime_type"] == "image/png"
    assert parts[1]["inline_data"]["data"]


# -- Engine integration ------------------------------------------------------

class FakeEngineClient(FakeSaxo):
    environment = "sim"

    def __init__(self):
        super().__init__()
        self.price = 161.80
        self.entries = []

    def resolve_uic(self, instrument):
        return 42

    def get_market_info(self, instrument):
        return {"bid": self.price - 0.005, "ask": self.price + 0.005,
                "mid": self.price, "market_open": True,
                "last_updated": "2026-12-21T00:00:00Z"}

    def get_positions(self):
        return []

    def get_orders(self):
        return []

    def open_position(self, instrument, direction, size, stop_loss=0,
                      take_profit=0):
        self.entries.append((direction, size, stop_loss))
        return {"order_id": "E1"}


def make_engine(tmp_path, judgment="skip"):
    client = FakeEngineClient()
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": judgment, "confidence": "中", "headline": "test",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    engine = RealtimeEngine(client=client,
                            feed=JudgmentFeed(file_path=str(feed_file)),
                            data_dir=tmp_path / "data")
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    # Keep the AI refresh deterministic/offline in engine tests.
    engine.ai_strategy._model = FakeModel(ai_payload())
    engine.ai_strategy._last_refresh_at = datetime.now(JST)
    engine.ai_strategy.last_signal = {
        "direction": "sell", "confidence": 70, "reasoning": "ai test",
        "pattern": "double_top",
        "updated_at": datetime.now(JST).isoformat(), "error": ""}
    return engine, client


def test_engine_tick_comparison_both_paper_no_real_order_on_skip(tmp_path):
    engine, client = make_engine(tmp_path, judgment="skip")
    status = engine.tick()
    assert not client.entries  # judgment skip -> no Saxo SIM order
    comparison = status["comparison"]
    assert comparison["hayachan"]["signal"] == "skip"
    assert comparison["hayachan"]["stats"]["position"] is None
    ai = comparison["ai_legacy"]
    assert ai["signal"]["direction"] == "sell"
    assert ai["stats"]["position"]["direction"] == "SELL"
    assert ai["stats"]["position"]["entry_price"] == \
        pytest.approx(161.795)  # bid
    assert comparison["rules"]["quantity"] == 1000
    assert (tmp_path / "data" / "paper-ai_legacy.json").exists()


def test_engine_tick_hayachan_paper_and_real_sim_both_enter(tmp_path):
    engine, client = make_engine(tmp_path, judgment="buy")
    status = engine.tick()
    assert len(client.entries) == 1  # real Saxo SIM order continues
    paper_pos = status["comparison"]["hayachan"]["stats"]["position"]
    assert paper_pos["direction"] == "BUY"
    assert paper_pos["entry_price"] == 161.805  # ask, same quote
    assert paper_pos["stop_price"] == 161.505


def test_engine_refuses_non_usdjpy_instrument(tmp_path, monkeypatch):
    monkeypatch.setenv("INSTRUMENT", "EUR_USD")
    with pytest.raises(ValueError, match="USD/JPY-only"):
        RealtimeEngine(client=FakeEngineClient(),
                       feed=JudgmentFeed(file_path=""),
                       data_dir=tmp_path / "data")

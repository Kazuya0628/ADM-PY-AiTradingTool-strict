"""Supervisor (ユーちぇる監督) D1 technicals + AI technicals in status."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.realtime_engine import (JST, RealtimeEngine, _reversal_sign,
                                 compute_ai_technicals, compute_chart,
                                 compute_chart_d1,
                                 compute_hayachan_technicals)
from src.strategies.supervisor_judgment import JudgmentFeed

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=JST)


def make_daily(closes, spread=0.05):
    start = datetime(2026, 3, 1, tzinfo=timezone.utc)
    return [{"time": (start + timedelta(days=i)).isoformat(),
             "open": c, "high": c + spread, "low": c - spread,
             "close": c, "volume": 0} for i, c in enumerate(closes)]


def test_rising_series_breakout_up_and_ma_above():
    closes = [150.0 + i * 0.05 for i in range(260)]  # steady rise
    tech = compute_hayachan_technicals(make_daily(closes), NOW)
    assert tech["timeframe"] == "D1"
    assert tech["last_close"] == pytest.approx(closes[-1])
    assert tech["sma20"] > tech["sma50"] > tech["sma200"]
    assert tech["ma_position"]["sma20"] == "above"
    assert tech["ma_position"]["sma200"] == "above"
    assert "SMA20上" in tech["ma_position"]["summary"]
    assert tech["weekly_range"]["breakout"] == "up"
    assert tech["weekly_range"]["position_pct"] > 50
    # Support/resistance from last 20 days, distances in pips.
    assert tech["resistance"] == pytest.approx(closes[-1] + 0.05)
    assert tech["support"] == pytest.approx(closes[-20] - 0.05)
    assert tech["dist_resistance_pips"] == pytest.approx(5.0)
    assert tech["dist_support_pips"] == pytest.approx(100.0)
    assert tech["bb_upper"] > tech["sma20"] > tech["bb_lower"]
    assert tech["bb_width_pct"] > 0
    assert tech["bb_expanding"] is False  # constant slope: width flat


def test_falling_series_breakout_down_and_bb_expanding():
    closes = [170.0 - i * 0.02 for i in range(240)]
    # Last 20 days: sharp volatile drop -> BB width expands vs 5d ago.
    closes += [165.0, 163.0, 164.5, 162.0, 163.5, 161.0, 162.5, 160.0,
               161.5, 159.0, 160.5, 158.0, 159.5, 157.0, 158.5, 156.0,
               157.5, 155.0, 156.5, 154.0]
    tech = compute_hayachan_technicals(make_daily(closes), NOW)
    assert tech["weekly_range"]["breakout"] == "down"
    assert tech["ma_position"]["sma20"] == "below"
    assert tech["bb_expanding"] is True


def test_no_breakout_inside_range():
    closes = [160.0 + (0.3 if i % 2 else -0.3) for i in range(260)]
    tech = compute_hayachan_technicals(make_daily(closes), NOW)
    assert tech["weekly_range"]["breakout"] is None
    assert 0 <= tech["weekly_range"]["position_pct"] <= 100


def test_reversal_signs():
    def candle(o, h, low, c):
        return {"t": None, "o": o, "h": h, "l": low, "c": c}
    bullish = [candle(161.0, 161.1, 160.4, 160.5),
               candle(160.4, 161.3, 160.3, 161.2)]
    assert _reversal_sign(bullish) == "bullish_engulfing"
    bearish = [candle(160.5, 161.1, 160.4, 161.0),
               candle(161.1, 161.2, 160.2, 160.3)]
    assert _reversal_sign(bearish) == "bearish_engulfing"
    pin_bottom = [candle(161.0, 161.1, 159.8, 161.05)]
    assert _reversal_sign(pin_bottom) == "pin_bar_bottom"
    pin_top = [candle(161.0, 162.2, 160.9, 160.95)]
    assert _reversal_sign(pin_top) == "pin_bar_top"
    plain = [candle(161.0, 161.5, 160.8, 161.4)]
    assert _reversal_sign(plain) is None
    assert _reversal_sign([]) is None
    flat = [candle(161.0, 161.0, 161.0, 161.0)]
    assert _reversal_sign(flat) is None


def test_empty_and_short_series():
    tech = compute_hayachan_technicals([], NOW)
    assert tech["last_close"] is None
    assert tech["sma200"] is None
    assert tech["ma_position"]["summary"] == ""
    assert tech["weekly_range"]["breakout"] is None
    assert tech["reversal_sign"] is None
    short = compute_hayachan_technicals(make_daily([160.0, 160.5]), NOW)
    assert short["last_close"] == 160.5
    assert short["sma20"] is None
    assert short["bb_expanding"] is None
    assert short["support"] is not None


def test_ai_technicals_mirror_chart_indicators():
    chart = compute_chart(make_daily([160.0 + i * 0.01
                                      for i in range(200)]), NOW)
    ai = compute_ai_technicals(chart)
    assert ai["timeframe"] == "H1"
    assert ai["sma20"] == chart["indicators"]["sma20"]
    assert ai["rsi14"] == chart["indicators"]["rsi14"]
    assert ai["bb_upper"] == chart["indicators"]["bb_upper"]
    assert "Gemini" in ai["source"]
    chart["error"] = "boom"
    assert compute_ai_technicals(chart)["error"] == "boom"


# -- engine integration ------------------------------------------------------

class FakeClient:
    environment = "sim"

    def __init__(self, error=None):
        self.error = error
        self.history_calls = []

    def resolve_uic(self, instrument):
        return 42

    def get_market_info(self, instrument):
        return {"bid": 161.795, "ask": 161.805, "mid": 161.80,
                "market_open": True,
                "last_updated": "2026-12-21T00:00:00Z"}

    def get_positions(self):
        return []

    def get_orders(self):
        return []

    def get_historical_prices(self, instrument, resolution, count):
        self.history_calls.append((instrument, resolution, count))
        if self.error:
            raise self.error
        return make_daily([150.0 + i * 0.05 for i in range(count)])


def make_engine(tmp_path, client):
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "skip", "confidence": "低", "headline": "test",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    engine = RealtimeEngine(client=client,
                            feed=JudgmentFeed(file_path=str(feed_file)),
                            data_dir=tmp_path / "data")
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    engine.ai_strategy._last_refresh_at = datetime.now(JST)
    return engine


def test_engine_status_technicals_and_throttling(tmp_path):
    client = FakeClient()
    engine = make_engine(tmp_path, client)
    status = engine.tick()
    tech = status["hayachan_technicals"]
    assert tech["timeframe"] == "D1"
    assert tech["weekly_range"]["breakout"] == "up"
    assert "error" not in tech
    assert status["ai_technicals"]["sma20"] == \
        status["chart"]["indicators"]["sma20"]
    assert ("USD_JPY", "DAY", 260) in client.history_calls
    day_calls = [c for c in client.history_calls if c[1] == "DAY"]
    # Immediate second tick: D1 fetch throttled for 900s.
    engine.tick()
    assert [c for c in client.history_calls if c[1] == "DAY"] == day_calls
    engine._supervisor_attempt_at -= timedelta(seconds=901)
    engine.tick()
    assert len([c for c in client.history_calls
                if c[1] == "DAY"]) == len(day_calls) + 1
    on_disk = json.loads(
        (tmp_path / "data" / "realtime-status.json").read_text())
    assert on_disk["hayachan_technicals"]["timeframe"] == "D1"
    assert on_disk["ai_technicals"]["timeframe"] == "H1"


def test_engine_supervisor_failure_keeps_cache(tmp_path):
    client = FakeClient()
    engine = make_engine(tmp_path, client)
    good = engine.tick()["hayachan_technicals"]
    client.error = RuntimeError("saxo down")
    engine._supervisor_attempt_at -= timedelta(seconds=901)
    tech = engine.tick()["hayachan_technicals"]
    assert tech["last_close"] == good["last_close"]
    assert "saxo down" in tech["error"]


def test_engine_supervisor_failure_without_cache(tmp_path):
    client = FakeClient(error=RuntimeError("saxo down"))
    engine = make_engine(tmp_path, client)
    status = engine.tick()  # tick must not crash
    tech = status["hayachan_technicals"]
    assert tech["last_close"] is None
    assert tech["updated_at"] is None
    assert "saxo down" in tech["error"]


def test_compute_chart_d1_shape_and_window():
    closes = [150.0 + i * 0.05 for i in range(260)]
    chart = compute_chart_d1(make_daily(closes), NOW)
    assert chart["timeframe"] == "D1"
    assert chart["source"]
    assert chart["updated_at"] == NOW.isoformat()
    assert len(chart["candles"]) == 100  # last 100 of 260, oldest first
    assert chart["candles"][0]["c"] == pytest.approx(closes[-100])
    assert chart["candles"][-1]["c"] == pytest.approx(closes[-1])
    assert set(chart["candles"][-1]) == {"t", "o", "h", "l", "c"}
    ind = chart["indicators"]
    assert ind["sma20"] > ind["sma50"] > ind["sma200"]
    assert ind["bb_upper"] > ind["sma20"] > ind["bb_lower"]


def test_compute_chart_d1_empty_and_bad_rows():
    chart = compute_chart_d1([], NOW)
    assert chart["candles"] == []
    assert chart["indicators"]["sma20"] is None
    chart = compute_chart_d1([{"time": "x"}, None], NOW)
    assert chart["candles"] == []


def test_engine_status_includes_chart_d1(tmp_path):
    client = FakeClient()
    engine = make_engine(tmp_path, client)
    status = engine.tick()
    chart_d1 = status["chart_d1"]
    assert chart_d1["timeframe"] == "D1"
    assert len(chart_d1["candles"]) == 100
    assert chart_d1["candles"][-1]["c"] == pytest.approx(
        status["hayachan_technicals"]["last_close"])
    on_disk = json.loads(
        (tmp_path / "data" / "realtime-status.json").read_text())
    assert len(on_disk["chart_d1"]["candles"]) == 100


def test_engine_chart_d1_failure_keeps_cache(tmp_path):
    client = FakeClient()
    engine = make_engine(tmp_path, client)
    good = engine.tick()["chart_d1"]
    client.error = RuntimeError("saxo down")
    engine._supervisor_attempt_at -= timedelta(seconds=901)
    chart_d1 = engine.tick()["chart_d1"]
    assert chart_d1["candles"] == good["candles"]
    assert "saxo down" in chart_d1["error"]


def test_engine_chart_d1_failure_without_cache(tmp_path):
    client = FakeClient(error=RuntimeError("saxo down"))
    engine = make_engine(tmp_path, client)
    chart_d1 = engine.tick()["chart_d1"]  # tick must not crash
    assert chart_d1["candles"] == []
    assert chart_d1["updated_at"] is None
    assert "saxo down" in chart_d1["error"]

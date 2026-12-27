"""Chart + technicals in engine status (pure python, no network)."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.realtime_engine import (JST, RealtimeEngine, _bollinger, _rsi14,
                                 _sma, compute_chart)
from src.strategies.supervisor_judgment import JudgmentFeed

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=JST)


def make_candles(closes, start=None):
    start = start or datetime(2026, 12, 1, tzinfo=timezone.utc)
    return [{"time": (start + timedelta(hours=i)).isoformat(),
             "open": c, "high": c + 0.05, "low": c - 0.05, "close": c,
             "volume": 0} for i, c in enumerate(closes)]


# -- indicator math ----------------------------------------------------------

def test_sma_windows_and_insufficient_data():
    closes = [float(i) for i in range(1, 201)]  # 1..200
    assert _sma(closes, 20) == pytest.approx(190.5)
    assert _sma(closes, 50) == pytest.approx(175.5)
    assert _sma(closes, 200) == pytest.approx(100.5)
    assert _sma(closes[:19], 20) is None
    assert _sma([], 20) is None


def test_rsi14_extremes_flat_and_wilder_smoothing():
    rising = [100.0 + i for i in range(30)]
    falling = [130.0 - i for i in range(30)]
    flat = [100.0] * 30
    assert _rsi14(rising) == 100.0
    assert _rsi14(falling) == 0.0
    assert _rsi14(flat) == 50.0
    assert _rsi14(rising[:14]) is None  # needs 15 closes
    # 14 gains of +1, then one -1: Wilder avg_gain=13/14, avg_loss=1/14,
    # RS=13 -> RSI = 100 - 100/14.
    closes = [100.0 + i for i in range(15)] + [113.0]
    assert _rsi14(closes) == pytest.approx(100 - 100 / 14)


def test_bollinger_sample_std_and_insufficient_data():
    closes = [100.0] * 10 + [102.0] * 10  # mean 101, sample var 20/19
    upper, lower = _bollinger(closes)
    std = (20 / 19) ** 0.5
    assert upper == pytest.approx(101 + 2 * std)
    assert lower == pytest.approx(101 - 2 * std)
    assert _bollinger(closes[:19]) == (None, None)


def test_compute_chart_shape_last100_and_24h_range():
    closes = [160.0 + i * 0.01 for i in range(200)]
    candles = make_candles(closes)
    candles[0]["high"] = 999.0  # outside last 24h: must not count
    candles[0]["low"] = 1.0
    candles.append({"time": "bad", "open": None, "high": 1,
                    "low": 1, "close": 1})  # invalid row skipped
    chart = compute_chart(candles, NOW)
    assert chart["timeframe"] == "H1"
    assert chart["updated_at"] == NOW.isoformat()
    assert len(chart["candles"]) == 100
    assert chart["candles"][-1]["c"] == pytest.approx(closes[-1])
    assert set(chart["candles"][0]) == {"t", "o", "h", "l", "c"}
    ind = chart["indicators"]
    assert ind["sma200"] == pytest.approx(sum(closes) / 200, abs=0.001)
    assert ind["rsi14"] == 100.0
    assert ind["high_24h"] == pytest.approx(closes[-1] + 0.05)
    assert ind["low_24h"] == pytest.approx(closes[-24] - 0.05)
    assert ind["bb_upper"] > ind["sma20"] > ind["bb_lower"]


def test_compute_chart_empty():
    chart = compute_chart([], NOW)
    assert chart["candles"] == []
    assert all(v is None for v in chart["indicators"].values())


# -- engine integration ------------------------------------------------------

class FakeChartClient:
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
        return make_candles([160.0 + i * 0.01 for i in range(count)])


def make_engine(tmp_path, client):
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "skip", "confidence": "低", "headline": "test",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    engine = RealtimeEngine(client=client,
                            feed=JudgmentFeed(file_path=str(feed_file)),
                            data_dir=tmp_path / "data")
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    # Keep the AI refresh deterministic/offline.
    engine.ai_strategy._last_refresh_at = datetime.now(JST)
    return engine


def test_engine_status_chart_and_fetch_throttling(tmp_path):
    client = FakeChartClient()
    engine = make_engine(tmp_path, client)
    status = engine.tick()
    chart = status["chart"]
    assert chart["timeframe"] == "H1"
    assert len(chart["candles"]) == 100
    assert chart["indicators"]["sma20"] is not None
    assert "error" not in chart
    hour_calls = [c for c in client.history_calls if c[1] == "HOUR"]
    assert hour_calls == [("USD_JPY", "HOUR", 200)]
    # Immediate second tick: throttled, cached payload reused.
    status2 = engine.tick()
    assert [c for c in client.history_calls if c[1] == "HOUR"] == hour_calls
    assert status2["chart"]["updated_at"] == chart["updated_at"]
    # After the poll interval a fresh fetch happens.
    engine._chart_attempt_at -= timedelta(seconds=61)
    engine.tick()
    assert len([c for c in client.history_calls
                if c[1] == "HOUR"]) == 2
    # Status file on disk carries the chart too.
    on_disk = json.loads(
        (tmp_path / "data" / "realtime-status.json").read_text())
    assert on_disk["chart"]["timeframe"] == "H1"


def test_engine_chart_failure_keeps_cache_and_surfaces_error(tmp_path):
    client = FakeChartClient()
    engine = make_engine(tmp_path, client)
    good = engine.tick()["chart"]
    client.error = RuntimeError("saxo down")
    engine._chart_attempt_at -= timedelta(seconds=61)
    chart = engine.tick()["chart"]
    assert chart["candles"] == good["candles"]  # last good payload kept
    assert "saxo down" in chart["error"]
    # Failures throttle too: no immediate retry.
    calls = len(client.history_calls)
    engine.tick()
    assert len(client.history_calls) == calls


def test_engine_chart_failure_without_cache_is_empty_shape(tmp_path):
    client = FakeChartClient(error=RuntimeError("saxo down"))
    engine = make_engine(tmp_path, client)
    chart = engine.tick()["chart"]
    assert chart["candles"] == []
    assert chart["updated_at"] is None
    assert all(v is None for v in chart["indicators"].values())
    assert "saxo down" in chart["error"]

"""Third strategy: AI-team judgment, paper only. No network."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.paper_portfolio import JST
from src.realtime_engine import RealtimeEngine
from src.strategies.supervisor_judgment import JudgmentFeed, TeamJudgmentFeed
from tests.test_dual_strategy import FakeEngineClient, FakeModel, ai_payload

spec = importlib.util.spec_from_file_location(
    "team_analysis_request",
    Path(__file__).parent.parent / "scripts" / "team_analysis_request.py")
team_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(team_script)


def make_engine(tmp_path, team_payload=None):
    client = FakeEngineClient()
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "skip", "confidence": "中", "headline": "test",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    team_file = tmp_path / "team-judgment.json"
    if team_payload is not None:
        team_file.write_text(json.dumps(team_payload))
    engine = RealtimeEngine(
        client=client, feed=JudgmentFeed(file_path=str(feed_file)),
        data_dir=tmp_path / "data",
        team_feed=TeamJudgmentFeed(file_path=str(team_file)))
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    engine.ai_strategy._model = FakeModel(ai_payload())
    engine.ai_strategy._last_refresh_at = datetime.now(JST)
    engine.ai_strategy.last_signal = {
        "direction": "skip", "confidence": 0, "reasoning": "",
        "pattern": "no_signal",
        "updated_at": datetime.now(JST).isoformat(), "error": ""}
    return engine, client


def fresh_team(judgment="buy", age_min=5):
    return {"judgment": judgment, "confidence": 70,
            "headline": "team says buy", "reasons": ["trend up"],
            "updated_at": (datetime.now(JST)
                           - timedelta(minutes=age_min)).isoformat()}


def test_team_paper_entry_no_sim_order(tmp_path):
    engine, client = make_engine(tmp_path, fresh_team("buy"))
    status = engine.tick()
    team = status["comparison"]["team"]
    assert team["signal"]["direction"] == "buy"
    assert team["signal"]["confidence"] == "70"
    assert team["stats"]["position"]["direction"] == "BUY"
    assert team["stats"]["position"]["entry_price"] == 161.805  # ask
    assert team["stats"]["position"]["stop_price"] == 161.505
    assert not client.entries  # paper only: no SIM order for team
    assert (tmp_path / "data" / "paper-team.json").exists()
    assert set(status["comparison"]) >= {"hayachan", "ai_legacy", "team"}


def test_team_skip_and_missing_file(tmp_path):
    engine, _ = make_engine(tmp_path, fresh_team("skip"))
    status = engine.tick()
    assert status["comparison"]["team"]["signal"]["direction"] == "skip"
    assert status["comparison"]["team"]["stats"]["position"] is None

    (tmp_path / "b").mkdir()
    engine, _ = make_engine(tmp_path / "b", team_payload=None)
    status = engine.tick()
    signal = status["comparison"]["team"]["signal"]
    assert signal["direction"] == "skip"
    assert signal["error"]  # missing file reason shown
    assert status["comparison"]["team"]["stats"]["position"] is None


def test_team_stale_judgment_skips_with_reason(tmp_path):
    engine, client = make_engine(tmp_path, fresh_team("buy", age_min=400))
    status = engine.tick()
    signal = status["comparison"]["team"]["signal"]
    assert signal["direction"] == "skip"
    assert signal["raw_direction"] == "buy"
    assert "stale" in signal["error"]
    assert status["comparison"]["team"]["stats"]["position"] is None
    assert not client.entries


def test_parse_valid_and_invalid(tmp_path, monkeypatch):
    target = tmp_path / "team-judgment.json"
    reply = ('分析結果です。\n```json\n{"judgment": "sell", '
             '"confidence": 65, "headline": "戻り売り", '
             '"reasons": ["RSI高止まり"]}\n```')
    monkeypatch.setattr(sys, "stdin", io.StringIO(reply))
    assert team_script.main(["--parse", "--file", str(target)]) == 0
    saved = json.loads(target.read_text())
    assert saved["judgment"] == "sell"
    assert saved["confidence"] == 65
    assert saved["source"] == "ai-team"
    assert datetime.fromisoformat(saved["updated_at"]).tzinfo is not None

    for bad in ("no json here", '{"judgment": "hold"}',
                '{"judgment": "buy", "confidence": 150}',
                '{"judgment": "buy", "reasons": "x"}'):
        monkeypatch.setattr(sys, "stdin", io.StringIO(bad))
        assert team_script.main(["--parse", "--file", str(target)]) == 1
    # Invalid input must not overwrite the last good judgment.
    assert json.loads(target.read_text())["judgment"] == "sell"


def test_board_task_text_from_candles():
    candles = [{"time": f"2026-12-20T{i % 24:02d}:00:00Z",
                "open": 160 + i * 0.01, "high": 160.1 + i * 0.01,
                "low": 159.9 + i * 0.01, "close": 160.05 + i * 0.01,
                "volume": 0} for i in range(200)]
    summary = team_script.summarize(candles)
    assert summary["trend"] == "up"
    assert summary["sma200"] is not None
    text = team_script.board_task_text(summary)
    assert len(text) <= 3500
    assert '"judgment": "buy|sell|skip"' in text
    with pytest.raises(ValueError):
        team_script.summarize(candles[:10])

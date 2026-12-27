"""Error isolation: one Saxo account failing (e.g. token -> HTTP 401)
must not halt the other strategy, paper portfolios or status writing.
Quote failures keep the last price flagged stale. Auth errors back
off for 60s instead of retrying every 5s tick.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.brokers.saxo_client import SaxoError
from src.paper_portfolio import JST
from tests.test_ai_sim_trading import FakeSimClient, make_engine


class FlakyClient(FakeSimClient):
    def __init__(self, account_id="111"):
        super().__init__(account_id)
        self.fail_positions = False
        self.fail_quote = False
        self.position_calls = 0
        self.quote_calls = 0

    def get_positions(self):
        self.position_calls += 1
        if self.fail_positions:
            raise SaxoError("GET /port/v1/positions/me -> HTTP 401: "
                            "Unauthorized")
        return super().get_positions()

    def get_market_info(self, instrument):
        self.quote_calls += 1
        if self.fail_quote:
            raise SaxoError("GET /trade/v1/infoprices -> HTTP 401: "
                            "Unauthorized")
        return super().get_market_info(instrument)


def make_flaky_engine(tmp_path, judgment="buy", ai_direction="buy"):
    engine, client, ai_client = make_engine(
        tmp_path, judgment=judgment, ai_direction=ai_direction)
    flaky_ai = FlakyClient("10000002")
    engine.ai_client = flaky_ai
    engine.sim_ai.client = flaky_ai
    return engine, client, flaky_ai


def test_ai_401_does_not_halt_hayachan_or_paper(tmp_path):
    engine, client, ai_client = make_flaky_engine(tmp_path)
    ai_client.fail_positions = True
    status = engine.tick()  # must not raise
    # Hayachan SIM still entered; price/status complete.
    assert client.entries == [("BUY", 1000, 161.505)]
    assert status["price"] == 161.80
    assert status["quote_stale"] is False
    # AI error recorded on its own sim entry only.
    sim_ai = status["sim"]["ai_legacy"]
    assert "401" in sim_ai["error"]
    assert sim_ai["last_error_at"]
    assert sim_ai["next_retry_at"]
    assert "saxo" in sim_ai["entry_block_reason"]
    assert status["sim"]["hayachan"]["error"] == ""
    # Paper portfolios for both strategies still ran.
    assert status["comparison"]["hayachan"]["stats"]["position"]
    assert status["comparison"]["ai_legacy"]["stats"]["position"]
    # Status file written.
    written = json.loads(engine.status_path.read_text())
    assert written["sim"]["ai_legacy"]["error"] == sim_ai["error"]


def test_auth_backoff_limits_retries_then_recovers(tmp_path):
    engine, client, ai_client = make_flaky_engine(tmp_path)
    ai_client.fail_positions = True
    engine.tick()
    assert ai_client.position_calls == 1
    # Immediate further ticks make no Saxo calls for the AI trader
    # (neither positions nor balance), hayachan keeps ticking.
    engine.tick()
    engine.tick()
    assert ai_client.position_calls == 1
    assert engine.sim_ai._backoff_until > datetime.now(JST)
    # After backoff expiry it retries once.
    engine.sim_ai._backoff_until = datetime.now(JST) - timedelta(seconds=1)
    engine.tick()
    assert ai_client.position_calls == 2
    # Recovery: token fixed + backoff expired -> trades, error cleared.
    ai_client.fail_positions = False
    engine.sim_ai._backoff_until = datetime.now(JST) - timedelta(seconds=1)
    status = engine.tick()
    assert ai_client.entries == [("BUY", 1000, 161.505)]
    assert status["sim"]["ai_legacy"]["error"] == ""
    assert status["sim"]["ai_legacy"]["next_retry_at"] is None
    assert status["sim"]["ai_legacy"]["last_error_at"]  # history kept


def test_hayachan_401_does_not_halt_ai(tmp_path):
    engine, client, ai_client = make_engine(tmp_path, judgment="buy")
    flaky = FlakyClient("10000001")
    flaky.fail_positions = True
    engine.client = flaky
    engine.sim_hayachan.client = flaky
    engine.ai_strategy.client = flaky
    status = engine.tick()
    assert ai_client.entries == [("BUY", 1000, 161.505)]
    assert "401" in status["sim"]["hayachan"]["error"]
    assert status["sim"]["ai_legacy"]["error"] == ""
    assert status["price"] == 161.80


def test_quote_failure_keeps_last_price_stale(tmp_path):
    engine, client, ai_client = make_engine(
        tmp_path, judgment="skip", ai_direction="skip")
    flaky = FlakyClient("10000001")
    engine.client = flaky
    engine.sim_hayachan.client = flaky
    engine.ai_strategy.client = flaky
    status = engine.tick()
    assert status["price"] == 161.80 and status["quote_stale"] is False
    flaky.fail_quote = True
    status = engine.tick()  # must not raise
    assert status["price"] == 161.80          # last price kept
    assert status["quote_stale"] is True
    assert "401" in status["quote_error"]
    assert status["market_open"] is False     # stale drives no trading
    assert status["comparison"]["hayachan"]["stats"] is not None
    assert engine.status_path.exists()
    # Auth backoff: repeated ticks do not re-call the quote endpoint.
    calls = flaky.quote_calls
    engine.tick()
    engine.tick()
    assert flaky.quote_calls == calls
    # Recovery after backoff expiry.
    flaky.fail_quote = False
    flaky.price = 162.00
    engine._quote_backoff_until = datetime.now(JST) - timedelta(seconds=1)
    status = engine.tick()
    assert status["price"] == 162.00
    assert status["quote_stale"] is False
    assert status["quote_error"] == ""


def test_quote_failure_without_last_price(tmp_path):
    engine, client, ai_client = make_engine(
        tmp_path, judgment="buy", ai_direction="buy")
    flaky = FlakyClient("10000001")
    flaky.fail_quote = True
    engine.client = flaky
    engine.sim_hayachan.client = flaky
    engine.ai_strategy.client = flaky
    status = engine.tick()  # no last price: still writes status
    assert status["price"] is None
    assert status["quote_stale"] is True
    assert status["sim"]["hayachan"]["enabled"] is True
    assert status["comparison"]["team"]["stats"] is not None
    assert not client.entries and not ai_client.entries

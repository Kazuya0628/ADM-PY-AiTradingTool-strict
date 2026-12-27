"""Error isolation: one Saxo account failing (e.g. token -> HTTP 401)
must not halt the other strategy, paper portfolios or status writing.
Quote failures keep the last price flagged stale. Auth errors back
off for 60s instead of retrying every 5s tick.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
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


def use_client(engine, client):
    """Swap the hayachan-side fake everywhere the engine holds it."""
    engine.client = client
    engine.sim_hayachan.client = client
    engine.ai_strategy.client = client


class StopVanishClient(FakeSimClient):
    """Hides the stop from get_orders (stop vanishes mid-day)."""

    def __init__(self, account_id="111"):
        super().__init__(account_id)
        self.hide_stop = False

    def get_orders(self):
        if self.hide_stop:
            return []
        return super().get_orders()


class ConflictStopClient(StopVanishClient):
    """place_stop_order always answers 409 (stop exists, unlisted)."""

    def place_stop_order(self, instrument, direction, size, stop_price):
        raise SaxoError("POST /trade/v1/orders -> HTTP 409: Conflict")


class PatchFailClient(FakeSimClient):
    """Trailing stop-move PATCH always fails."""

    def __init__(self, account_id="111"):
        super().__init__(account_id)
        self.update_calls = 0

    def update_position(self, order_id, stop_level=None):
        self.update_calls += 1
        raise SaxoError("PATCH /trade/v1/orders -> HTTP 500: Server Error")


class AccountFailClient(FakeSimClient):
    """get_account_info fails (startup 401)."""

    def get_account_info(self):
        raise SaxoError("GET /port/v1/accounts/me -> HTTP 401: "
                        "Unauthorized")


class TwoPositionClient(FakeSimClient):
    """Lists an extra same-uic position BEFORE the managed one."""

    def __init__(self, account_id="111"):
        super().__init__(account_id)
        self.extra_position = None

    def get_positions(self):
        out = []
        if self.extra_position:
            out.append(dict(self.extra_position))
        if self.position:
            out.append({**self.position, "position_id": "P1"})
        return out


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


def test_judgment_history_appends_once_per_updated_at(tmp_path):
    engine, _, _ = make_engine(tmp_path, judgment="skip")
    engine.judgment_poll_sec = 0  # re-poll the feed every tick
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "skip", "confidence": "中", "headline": "h1",
        "reasons": ["r1"], "cautions": ["c1"], "invalidation": ["inv1"],
        "updatedAt": "2026-12-26T01:00:00+00:00"}))
    engine.tick()
    hist = engine.judgment_history_path
    lines = hist.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["judgment"] == "skip"
    assert rec["invalidation"] == ["inv1"]
    assert rec["reasons"] == ["r1"]
    assert rec["updated_at"] == "2026-12-26T01:00:00+00:00"
    assert rec["at"]
    engine.tick()  # same updated_at re-read: no second line
    assert len(hist.read_text().splitlines()) == 1
    feed_file.write_text(json.dumps({
        "judgment": "buy", "confidence": "高", "headline": "h2",
        "reasons": ["r2"], "cautions": [], "invalidation": ["inv2"],
        "updatedAt": "2026-12-26T02:00:00+00:00"}))
    engine.tick()  # new updated_at: second line appended
    lines = hist.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["invalidation"] == ["inv2"]


def test_entry_event_and_signal_meta_carry_judgment_fields(tmp_path):
    engine, client, _ = make_engine(tmp_path, judgment="buy")
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "buy", "confidence": "高", "headline": "test",
        "reasons": ["r1", "r2"], "cautions": ["c1"],
        "invalidation": ["inv1", "inv2"],
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    engine.tick()  # enter
    events = [json.loads(x) for x in
              (tmp_path / "data" / "realtime-events.jsonl")
              .read_text().splitlines()]
    entry = next(e for e in events
                 if e["kind"] == "entry" and e["strategy"] == "hayachan")
    assert entry["judgment_reasons"] == ["r1", "r2"]
    assert entry["judgment_cautions"] == ["c1"]
    assert entry["judgment_invalidation"] == ["inv1", "inv2"]
    engine.tick()  # adopt: judgment meta survives into signal_meta
    meta = engine.state["position"]["signal_meta"]
    assert meta["judgment_invalidation"] == ["inv1", "inv2"]
    assert meta["judgment_reasons"] == ["r1", "r2"]
    assert meta["judgment_cautions"] == ["c1"]


def test_status_judgment_invalidation_and_guard_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("CRITERIA_STATE_FILE", raising=False)
    monkeypatch.delenv("JUDGMENT_FILE", raising=False)
    engine, _, _ = make_engine(tmp_path)
    feed_file = tmp_path / "judgment.json"
    feed_file.write_text(json.dumps({
        "judgment": "skip", "confidence": "中", "headline": "h",
        "reasons": ["r"], "cautions": ["c"], "invalidation": ["inv"],
        "updatedAt": datetime.now(timezone.utc).isoformat()}))
    status = engine.tick()
    assert status["judgment"]["invalidation"] == ["inv"]
    assert status["event_flags"] == []   # no criteria-state file
    assert status["event_block"] == ""
    assert status["multiple_positions"] is False


def test_event_guard_blocks_only_on_event_day(tmp_path, monkeypatch):
    guard = tmp_path / "criteria-state.json"
    monkeypatch.setenv("CRITERIA_STATE_FILE", str(guard))
    monkeypatch.delenv("JUDGMENT_FILE", raising=False)
    # 1 day before the event: new entries blocked.
    guard.write_text(json.dumps(
        {"eventFlags": ["次は米雇用統計（12月分・予定）まで1日"]}))
    engine, client, _ = make_engine(tmp_path / "day1", judgment="buy")
    status = engine.tick()
    assert not client.entries
    expected = "event guard: 次は米雇用統計（12月分・予定）まで1日"
    assert status["event_block"] == expected
    assert status["sim"]["hayachan"]["entry_block_reason"] == expected
    # 13 days out + seasonal flags: surfaced but not blocking.
    guard.write_text(json.dumps({"eventFlags": [
        "次は米雇用統計（12月分・予定）まで13日",
        "四半期末接近：控える時期",
        "12月（年末で控える時期）：控える時期"]}))
    status = engine.tick()
    assert client.entries == [("BUY", 1000, 161.505)]
    assert status["event_block"] == ""
    assert len(status["event_flags"]) == 3
    # No criteria-state file at all: no block.
    monkeypatch.setenv("CRITERIA_STATE_FILE",
                       str(tmp_path / "missing.json"))
    engine2, client2, _ = make_engine(tmp_path / "nofile", judgment="buy")
    status2 = engine2.tick()
    assert client2.entries == [("BUY", 1000, 161.505)]
    assert status2["event_block"] == ""
    assert status2["event_flags"] == []


def test_stop_missing_repair_readopts_after_interval(tmp_path):
    engine, _, _ = make_engine(tmp_path, judgment="buy", ai_direction="skip")
    client = StopVanishClient("10000001")
    use_client(engine, client)
    engine.tick()   # enter
    engine.tick()   # adopt with the listed stop
    assert engine.state["position"]["stop_order_id"] == "S1"
    client.hide_stop = True
    # Pin the daily 07:15 check to "already done today" so only the
    # new interval repair can fire.
    engine.state["position"]["stop_checked_date"] = \
        datetime.now(JST).date().isoformat()
    engine.sim_hayachan.stop_repair_retry_sec = 3600
    engine.tick()   # stop gone: timer recorded, repair not due yet
    assert not client.repaired
    assert engine.state["position"]["stop_missing_since"]
    engine.sim_hayachan.stop_repair_retry_sec = 0
    engine.tick()   # elapsed (now - since) -> re-adopt via repair
    assert len(client.repaired) == 1
    assert engine.state["position"]["stop_order_id"] == "S2"


def test_multiple_positions_warn_once_block_entry_keep_known(tmp_path):
    engine, _, _ = make_engine(tmp_path, judgment="buy", ai_direction="skip")
    client = TwoPositionClient("10000001")
    use_client(engine, client)
    engine.tick()   # enter (single position)
    engine.tick()   # adopt -> known position_id P1
    assert engine.state["position"]["position_id"] == "P1"
    client.extra_position = {"uic": 42, "direction": "SELL", "size": 1000,
                             "entry_price": 161.00, "position_id": "P2"}
    status = engine.tick()  # extra listed first: known P1 stays managed
    assert status["multiple_positions"] is True
    assert engine.state["position"]["position_id"] == "P1"
    assert engine.sim_hayachan.entry_block_reason("buy", True, True) == \
        "multiple positions on instrument"
    engine.tick()
    engine.tick()   # warning fires only once despite consecutive ticks
    events = [json.loads(x) for x in
              (tmp_path / "data" / "realtime-events.jsonl")
              .read_text().splitlines()]
    warns = [e for e in events
             if e["kind"] == "multiple_positions_warning"]
    assert len(warns) == 1
    assert warns[0]["count"] == 2


def test_trailing_patch_failure_recorded_once_per_backoff(tmp_path):
    engine, _, _ = make_engine(tmp_path, judgment="buy", ai_direction="skip")
    client = PatchFailClient("10000001")
    use_client(engine, client)
    engine.tick()
    engine.tick()
    client.price = 162.20   # +39.5 pips -> trailing candidate fires
    status = engine.tick()  # PATCH fails: isolated to this trader
    assert client.update_calls == 1
    assert "500" in engine.sim_hayachan.error
    assert engine.sim_hayachan._backoff_until is not None
    assert status["sim"]["hayachan"]["next_retry_at"]
    assert "saxo" in status["sim"]["hayachan"]["entry_block_reason"]
    # Ratchet not applied on failure.
    assert engine.state["position"]["stop_price"] == 161.505
    engine.tick()   # backoff active: no second PATCH call
    assert client.update_calls == 1


def test_stop_repair_409_keeps_known_stop_order_id(tmp_path):
    engine, _, _ = make_engine(tmp_path, judgment="buy", ai_direction="skip")
    client = ConflictStopClient("10000001")
    use_client(engine, client)
    engine.tick()
    engine.tick()
    assert engine.state["position"]["stop_order_id"] == "S1"
    client.hide_stop = True
    # Backdate the missing-stop timer: interval repair due now.
    engine.state["position"]["stop_missing_since"] = (
        datetime.now(JST) - timedelta(seconds=3600)).isoformat()
    engine.tick()
    events = [json.loads(x) for x in
              (tmp_path / "data" / "realtime-events.jsonl")
              .read_text().splitlines()]
    assert "stop_repair_conflict_existing" in [e["kind"] for e in events]
    assert engine.state["position"]["stop_order_id"] == "S1"  # kept


def test_status_flags_approx_pips_source(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    status = engine.tick()
    sim = status["sim"]["hayachan"]
    assert sim["cumulative_realized_pips_approx"] is True
    assert sim["pips_source"] == "engine-approx"


def test_startup_account_failure_does_not_raise(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    engine.client = AccountFailClient("10000001")
    account, error = engine._fetch_startup_account()
    assert account == {}
    assert error.startswith("SaxoError:")
    assert "401" in error
    assert len(error) <= 300

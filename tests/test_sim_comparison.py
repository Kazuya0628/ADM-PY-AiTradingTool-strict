"""SIM account comparison data: cumulative pips, closed-trade count,
throttled account-balance cache in SimTrader.status()."""

from __future__ import annotations

import copy
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.paper_portfolio import JST
from src.realtime_engine import SimTrader


class FakeClient:
    account_id = "10000001"

    def __init__(self):
        self.info_calls = 0
        self.fail = False

    def get_account_info(self):
        self.info_calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return {"account_id": "10000001", "balance": 1_000_100.0,
                "nav": 1_000_120.0, "currency": "EUR"}


def make_trader(state=None, client=None):
    saved = []
    state = state if state is not None else {
        "position": None, "pending_entry": None,
        "daily": {"date": datetime.now(JST).date().isoformat(),
                  "realized_pips": 0.0}}
    trader = SimTrader(client or FakeClient(), "hayachan", state,
                       save=lambda: saved.append(copy.deepcopy(state)),
                       event=lambda kind, **kw: None)
    return trader, state, saved


def open_position(state, entry=161.80, direction="BUY"):
    state["position"] = {"direction": direction, "quantity": 1000,
                         "entry_price": entry, "stop_price": entry - 0.30,
                         "stop_order_id": "S1"}


def test_cumulative_backfill_and_accumulation_persisted():
    # Old state file without the new fields: backfilled to zero.
    trader, state, saved = make_trader()
    assert state["cumulative_realized_pips"] == 0.0
    assert state["closed_trades"] == 0

    open_position(state)
    trader._record_exit(162.10, "signal flip")       # +30.0 pips
    trader._record_exit(162.10, "signal flip")       # no position: once
    assert state["cumulative_realized_pips"] == 30.0
    assert state["closed_trades"] == 1
    assert saved[-1]["cumulative_realized_pips"] == 30.0
    assert saved[-1]["closed_trades"] == 1

    open_position(state, entry=162.00, direction="SELL")
    trader._record_exit(162.15, "position closed at Saxo (stop/manual)")
    assert state["cumulative_realized_pips"] == 15.0   # 30 - 15
    assert state["closed_trades"] == 2
    assert state["daily"]["realized_pips"] == 15.0

    # Reload from the persisted state: values carry over, not reset.
    trader2, state2, _ = make_trader(state=copy.deepcopy(saved[-1]))
    status = trader2.status(162.15)
    assert status["cumulative_realized_pips"] == 15.0
    assert status["closed_trades"] == 2


def test_balance_cache_throttled_and_failure_keeps_last():
    client = FakeClient()
    trader, _, _ = make_trader(client=client)
    status = trader.status(161.80)
    assert client.info_calls == 1
    assert status["balance"] == 1_000_100.0
    assert status["nav"] == 1_000_120.0
    assert status["currency"] == "EUR"
    assert status["balance_fetched_at"]
    assert status["balance_error"] == ""

    # Repeated status calls within 300s do not refetch.
    trader.status(161.80)
    trader.status(161.81)
    assert client.info_calls == 1

    # After 300s it refetches; a failure keeps last values + error.
    trader._balance_attempt_at -= timedelta(seconds=301)
    client.fail = True
    status = trader.status(161.80)
    assert client.info_calls == 2
    assert status["balance"] == 1_000_100.0
    assert "boom" in status["balance_error"]
    trader.status(161.80)  # failure throttles too
    assert client.info_calls == 2

    # Recovery clears the error.
    trader._balance_attempt_at -= timedelta(seconds=301)
    client.fail = False
    status = trader.status(161.80)
    assert client.info_calls == 3
    assert status["balance_error"] == ""


def test_status_fields_present_without_account_api():
    class NoInfoClient:
        account_id = "999"

    trader, _, _ = make_trader(client=NoInfoClient())
    status = trader.status(None)
    for key in ("cumulative_realized_pips", "closed_trades", "balance",
                "nav", "currency", "balance_fetched_at", "balance_error"):
        assert key in status
    assert status["balance"] is None
    assert status["balance_fetched_at"] is None
    assert status["balance_error"]  # AttributeError surfaced, not raised

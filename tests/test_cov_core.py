"""Coverage tests for core modules (models/services/app/utils/main/saxo/realtime).

All external I/O (HTTP, SMTP/LINE/Discord, broker APIs) is mocked; stores use
tmp dirs and synthetic data only. No network access.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.app.runtime_state import RuntimeState
from src.app.scheduler import Scheduler
from src.domain.enums import Phase, RunMode
from src.domain.models import OrderIntent
from src.models.backtest_engine import BacktestEngine, BacktestResult, BacktestTrade
from src.models.position_store import PositionStore
from src.models.risk_manager import (
    AdaptiveRiskController,
    PerformanceTracker,
    RiskManager,
)
from src.services.execution_service import ExecutionService
from src.services.gemini_budget_service import GeminiBudgetService
from src.services.portfolio_service import PortfolioService
from src.services.reconciliation_service import ReconciliationService
from src.strategies.pattern_detector import PatternType, SignalDirection
from src.strategies.strategy_engine import TradeSignal


def make_signal(**kw):
    base = dict(
        epic="USD_JPY", pair_name="USD/JPY", direction=SignalDirection.BUY,
        entry_price=150.0, stop_loss=149.5, take_profit=151.0,
        confidence=80.0, pattern=PatternType.DOUBLE_BOTTOM, timeframe="HOUR_4",
    )
    base.update(kw)
    return TradeSignal(**base)


# ---------------------------------------------------------------------------
# PositionStore
# ---------------------------------------------------------------------------

def _trade(deal_id="PAPER-1", **kw):
    base = {"deal_id": deal_id, "instrument": "USD_JPY", "direction": "BUY",
            "entry_price": 150.0, "size": 1000, "stop_loss": 149.5,
            "take_profit": 151.0, "pattern": "double_bottom",
            "confidence": 80, "is_fallback": True, "custom_field": "x"}
    base.update(kw)
    return base


def test_position_store_full_lifecycle(tmp_path):
    store = PositionStore(str(tmp_path / "sub" / "pos.db"))
    assert store.get_open_positions() == []
    assert store.has_open_position("USD_JPY") is False
    assert store.get_position_by_deal_id("none") is None
    assert store.get_next_deal_id() == 1
    assert store.get_trade_history() == []
    assert store.get_daily_pnl() == 0.0

    store.save_position(_trade())
    store.save_position(_trade("PAPER-2", instrument="EUR_USD",
                               direction="SELL", entry_price=1.1, size=500))
    open_pos = store.get_open_positions()
    assert len(open_pos) == 2
    assert open_pos[0]["custom_field"] == "x"  # extra JSON merged back
    assert store.has_open_position("USD_JPY") is True
    assert store.get_position_by_deal_id("PAPER-1")["entry_price"] == 150.0
    assert store.get_next_deal_id() == 3

    store.update_position("PAPER-1", stop_loss=149.8)
    store.update_position("PAPER-1", take_profit=151.5)
    store.update_position("PAPER-1")  # no-op
    pos = store.get_position_by_deal_id("PAPER-1")
    assert pos["stop_loss"] == 149.8 and pos["take_profit"] == 151.5

    store.close_position("missing", 150.0, 0.0)  # warning path
    store.close_position("PAPER-1", 151.0, 10000.0, exit_reason="tp")
    assert store.has_open_position("USD_JPY") is False
    history = store.get_trade_history(limit=10)
    assert len(history) == 1 and history[0]["pnl"] == 10000.0
    assert store.get_trade_history(limit=1)[0]["deal_id"] == "PAPER-1"
    assert store.get_daily_pnl() == 10000.0

    # legacy-only trade_history row is merged into history/daily pnl
    with store._conn() as conn:
        conn.execute(
            "INSERT INTO trade_history (deal_id,instrument,pair_name,direction,"
            "entry_price,exit_price,size,pnl,pattern,opened_at,closed_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            ("LEGACY-9", "GBP_JPY", "GBP/JPY", "BUY", 190.0, 191.0, 100,
             500.0, "p", datetime.now().isoformat(),
             datetime.now().isoformat()))
    assert len(store.get_trade_history(limit=10)) == 2
    assert store.get_daily_pnl() == 10500.0

    store.save_signal({"signal_id": "s1", "instrument": "USD_JPY",
                       "direction": "BUY", "pattern": "p", "confidence": 70,
                       "is_fallback": False, "timeframe": "H4",
                       "source": "algo", "entry_suggested": 150.0,
                       "sl_suggested": 149.5, "tp_suggested": 151.0})
    store.save_ai_vote({"signal_id": "s1", "model_name": "gemini",
                        "direction": "BUY", "confidence": 75,
                        "reasoning": "ok", "latency_ms": 12})
    store.save_order({"order_id": "o1", "signal_id": "s1",
                      "instrument": "USD_JPY", "direction": "BUY",
                      "size": 1000, "requested_price": 150.0,
                      "filled_price": 150.01, "status": "filled",
                      "filled_at": datetime.now().isoformat()})
    store.save_account_snapshot({"balance": 1000000, "equity": 1010000,
                                 "margin_used": 1000, "open_positions": 1,
                                 "daily_pnl": 100, "drawdown_pct": 0.5})
    assert store.get_system_state("k") is None
    store.set_system_state("k", "v1")
    store.set_system_state("k", "v2")
    assert store.get_system_state("k") == "v2"
    store.log_execution_event("entry", deal_id="PAPER-2", detail="{}")
    store.log_execution_event("heartbeat")
    store.update_pattern_stats("double_bottom", "USD_JPY", True, 1000.0, 2.0)
    store.update_pattern_stats("double_bottom", "USD_JPY", False, -500.0, 1.0)
    store.update_pattern_stats("channel", "EUR_USD", False, -100.0)


def test_position_store_migration_and_errors(tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db))
    conn.execute(
        "CREATE TABLE positions (deal_id TEXT PRIMARY KEY, instrument TEXT, "
        "pair_name TEXT, direction TEXT, entry_price REAL, size REAL, "
        "stop_loss REAL, take_profit REAL, pattern TEXT, opened_at TEXT, "
        "extra TEXT)")
    conn.commit()
    conn.close()
    store = PositionStore(str(db))  # adds missing columns
    store.save_position(_trade())
    assert store.has_open_position("USD_JPY")

    def boom():
        raise RuntimeError("db down")
    monkeypatch.setattr(store, "_conn", boom)
    store.save_position(_trade("PAPER-9"))       # swallowed
    store.update_position("PAPER-1", stop_loss=1.0)
    store.close_position("PAPER-1", 1.0, 1.0)
    assert store.get_open_positions() == []
    assert store.has_open_position("USD_JPY") is False
    assert store.get_position_by_deal_id("PAPER-1") is None
    assert store.get_next_deal_id() == 1
    assert store.get_trade_history() == []
    assert store.get_daily_pnl() == 0.0
    store.save_signal({"signal_id": "s", "instrument": "X", "direction": "BUY"})
    store.save_ai_vote({"signal_id": "s", "model_name": "m"})
    store.save_order({"order_id": "o", "instrument": "X",
                      "direction": "BUY", "size": 1})
    store.save_account_snapshot({"balance": 1, "equity": 1})
    assert store.get_system_state("k") is None
    store.set_system_state("k", "v")
    store.log_execution_event("e")
    store.update_pattern_stats("p", "USD_JPY", True, 1.0)


# ---------------------------------------------------------------------------
# Risk manager
# ---------------------------------------------------------------------------

def test_performance_tracker_and_adaptive():
    tracker = PerformanceTracker(window_size=5)
    assert tracker.recent_win_rate == 0.5
    assert tracker.recent_avg_pnl == 0.0
    assert tracker.pattern_win_rate("p") == 0.5
    for pnl in (100, -50, 100, 100):
        tracker.record(pnl, pattern="p", instrument="USD_JPY")
    assert tracker.recent_win_rate == 0.75
    assert tracker.recent_pnl == 250
    assert tracker.recent_avg_pnl == 62.5
    assert tracker.pattern_win_rate("p") == 0.75
    assert tracker.consecutive_wins == 2

    ctrl = AdaptiveRiskController()
    assert ctrl.calculate_risk_multiplier(0, phase=Phase.PHASE_1) == 1.0
    assert ctrl.should_skip_pattern("unknown") == (False, "")
    assert ctrl.should_cooldown() == (False, "")
    for _ in range(6):
        ctrl.tracker.record(-100, pattern="bad")
    skip, reason = ctrl.should_skip_pattern("bad")
    assert skip and "disabled" in reason
    cool, reason = ctrl.should_cooldown()
    assert cool and "cooldown" in reason
    mult = ctrl.calculate_risk_multiplier(8.0, phase=Phase.PHASE_3)
    assert 0.1 <= mult <= 1.0
    assert ctrl.dynamic_max_positions(8.0) in (3, 4, 5, 6)
    summary = ctrl.get_summary()
    assert summary["total_trades"] == 6

    # win-rate scale tiers
    for wins, expected in ((6, 1.0), (4, 0.85), (3, 0.65), (1, 0.50)):
        c = AdaptiveRiskController()
        for i in range(10):
            c.tracker.record(100 if i < wins else -100)
        # reset streak influence by checking the scale helper directly
        assert c._win_rate_scale() == expected
    # drawdown tiers + fallback tier in dynamic_max_positions
    c = AdaptiveRiskController({"position_limit_tiers": [
        {"multiplier_min": 2.0, "positions": 9},
        {"multiplier_min": 1.5, "positions": 7}]})
    assert c._drawdown_scale(0) == 1.0
    assert c._drawdown_scale(4) == 0.75
    assert c._drawdown_scale(6) == 0.50
    assert c._drawdown_scale(9) == 0.25
    assert c.dynamic_max_positions(0) == 7  # falls through to last tier


def test_risk_manager_can_trade_branches():
    rm = RiskManager()
    assert rm.can_trade(1_000_000) == (True, "OK")
    rm.state.peak_balance = 1_000_000
    ok, reason = rm.can_trade(800_000)  # 20% DD
    assert not ok and "drawdown" in reason.lower()

    rm = RiskManager()
    rm.state.daily_pnl = -50_000
    ok, reason = rm.can_trade(1_000_000)
    assert not ok and "Daily loss" in reason

    rm = RiskManager()
    rm.state.weekly_pnl = -100_000
    ok, reason = rm.can_trade(1_000_000)
    assert not ok and "Weekly loss" in reason

    rm = RiskManager()
    rm.state.daily_trade_count = 99
    ok, reason = rm.can_trade(1_000_000)
    assert not ok and "Daily trade" in reason

    rm = RiskManager()
    rm.update_open_positions(99)
    ok, reason = rm.can_trade(1_000_000)
    assert not ok and "Max open" in reason


def test_risk_manager_validate_and_sizing():
    rm = RiskManager({"phase": 3})
    assert rm.validate_signal(make_signal()) == (True, "OK")
    assert rm.validate_signal(make_signal(confidence=10))[0] is False
    assert rm.validate_signal(make_signal(take_profit=150.1))[0] is False
    assert rm.validate_signal(make_signal(stop_loss=0))[0] is False
    assert rm.validate_signal(make_signal(take_profit=0))[0] is False
    assert rm.validate_signal(make_signal(stop_loss=151.0,
                                          take_profit=152.0))[0] is False
    assert rm.validate_signal(make_signal(take_profit=149.0))[0] is False
    sell = dict(direction=SignalDirection.SELL, stop_loss=150.5,
                take_profit=149.0)
    assert rm.validate_signal(make_signal(**sell)) == (True, "OK")
    assert rm.validate_signal(make_signal(
        direction=SignalDirection.SELL, stop_loss=149.5,
        take_profit=149.0))[0] is False
    assert rm.validate_signal(make_signal(
        direction=SignalDirection.SELL, stop_loss=150.5,
        take_profit=151.0))[0] is False

    # quality tiers
    assert RiskManager._signal_quality_multiplier(
        make_signal(confidence=90, consensus_confirmed=True)) == 1.5
    assert RiskManager._signal_quality_multiplier(
        make_signal(confidence=80, ai_confirmed=True)) == 1.2
    assert RiskManager._signal_quality_multiplier(
        make_signal(confidence=70)) == 1.0
    assert RiskManager._signal_quality_multiplier(
        make_signal(confidence=60)) == 0.7

    size = rm.calculate_position_size(make_signal(confidence=90,
                                                  consensus_confirmed=True),
                                      1_000_000)
    assert size.units >= 1 and size.risk_pct > 0
    size0 = rm.calculate_position_size(make_signal(), 1_000_000, pip_value=0)
    assert size0.units == 1

    class FakeBroker:
        def get_pip_value(self, instrument):
            return 0.01

        def calculate_units(self, instrument, risk_amount_account,
                            stop_distance_price):
            return 5000

        def get_instrument_info(self, instrument):
            return {"maximumOrderUnits": 3000}

    size_b = rm.calculate_position_size(make_signal(), 1_000_000,
                                        broker=FakeBroker(),
                                        instrument="USD_JPY")
    assert size_b.units == 3000  # capped by maximumOrderUnits

    class NoInfoBroker(FakeBroker):
        get_instrument_info = None

    # hasattr() is True for None attr -> would crash; use object without attr
    class BareBroker:
        def get_pip_value(self, instrument):
            return 0.0

        def calculate_units(self, **kw):
            return 10

    size_c = rm.calculate_position_size(make_signal(), 1_000_000,
                                        broker=BareBroker(),
                                        instrument="USD_JPY")
    assert size_c.units == 10

    rm1 = RiskManager({"phase": 1})
    assert rm1.calculate_position_size(make_signal(), 1_000_000).risk_pct == 0.5


def test_risk_manager_levels_and_state():
    rm = RiskManager()
    for regime in ("trending", "ranging", "high_volatility", "caution", "x"):
        rm.adaptive.market_regime.regime = regime
        assert rm.regime_sl_atr_multiple > 0
        assert rm.regime_tp_rr_ratio > 0
    rm.adaptive.market_regime.regime = "trending"
    assert rm.calculate_stop_loss("BUY", 150.0, 0.2) < 150.0
    assert rm.calculate_stop_loss("SELL", 150.0, 0.2,
                                  pattern_sl=151.0) > 150.0
    assert rm.calculate_stop_loss("BUY", 150.0, 0.2, pattern_sl=149.0) <= 149.0
    assert rm.calculate_stop_loss("BUY", 1.10, 0.001) < 1.10
    broker = MagicMock()
    broker.get_pip_value.return_value = 0.01
    assert rm.calculate_stop_loss("SELL", 150.0, 0.2, broker=broker,
                                  instrument="USD_JPY") > 150.0
    assert rm.calculate_take_profit("BUY", 150.0, 149.5) > 150.0
    assert rm.calculate_take_profit("SELL", 150.0, 150.5) < 150.0
    assert rm.calculate_trailing_stop("BUY", 151.0, 149.5, 0.2) > 149.5
    assert rm.calculate_trailing_stop("SELL", 149.0, 150.5, 0.2) < 150.5
    rm.trailing_stop = False
    assert rm.calculate_trailing_stop("BUY", 151.0, 149.5, 0.2) == 149.5

    rm.record_trade_result(1000, pattern="p", instrument="USD_JPY")
    rm.record_trade_result(-500, pattern="p", instrument="USD_JPY")
    summary = rm.get_risk_summary()
    assert summary["daily_trades"] == 2 and "adaptive" in summary
    # reset branches
    rm.state.last_reset_date = "2000-01-01"
    rm._check_daily_reset()
    assert rm.state.daily_pnl == 0.0
    rm.state.last_weekly_reset = "2000-W01"
    rm._check_weekly_reset()
    assert rm.state.weekly_pnl == 0.0
    rm._check_daily_reset()
    rm._check_weekly_reset()


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

def _df(prices):
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="4h")
    return pd.DataFrame(
        {"open": prices, "high": [p + 0.6 for p in prices],
         "low": [p - 0.6 for p in prices], "close": prices,
         "volume": [100] * len(prices)}, index=idx)


def test_backtest_engine_paths():
    engine = BacktestEngine({"initial_capital": 100000, "commission_per_trade": 10})
    empty = engine.run(_df([150.0] * 10), [])
    assert empty.total_trades == 0 and empty.summary()["total_trades"] == 0
    assert BacktestResult(profit_factor=2.0, win_rate=0.5).meets_criteria()
    assert not BacktestResult().meets_criteria()

    df = _df([150, 150, 151, 149, 150, 148, 150, 150, 150, 150])
    signals = [
        {"bar_index": 0, "direction": "BUY", "entry_price": 150.0,
         "stop_loss": 149.0, "take_profit": 151.0, "pattern": "p"},
        {"bar_index": 3, "direction": "SELL", "entry_price": 149.0,
         "stop_loss": 150.0, "take_profit": 148.0, "pattern": "p"},
        {"bar_index": 99, "direction": "BUY", "entry_price": 150.0,
         "stop_loss": 149.0, "take_profit": 151.0},
        {"bar_index": 6, "direction": "BUY", "entry_price": 150.0,
         "stop_loss": 150.0, "take_profit": 151.0},  # zero stop distance
    ]
    result = engine.run(df, signals)
    assert result.total_trades >= 2
    assert result.summary()["win_rate"].endswith("%")

    # end-of-data close (SELL) + non-datetime index fallback
    df2 = pd.DataFrame({"open": [150.0] * 5, "high": [150.1] * 5,
                        "low": [149.9] * 5, "close": [149.0] * 5})
    result2 = engine.run(df2, [{"bar_index": 0, "direction": "SELL",
                                "entry_price": 150.0, "stop_loss": 152.0,
                                "take_profit": 148.0, "pattern": "q"}])
    assert result2.trades[0].exit_reason == "end_of_data"

    # adaptive: pattern skip + cooldown
    df3 = _df([150.0] * 30)
    losing = [{"bar_index": i * 3, "direction": "BUY", "entry_price": 150.0,
               "stop_loss": 149.8, "take_profit": 152.0, "pattern": "bad"}
              for i in range(8)]
    result3 = engine.run(df3, losing, adaptive=True)
    assert result3.total_trades >= 1

    metrics = engine._calculate_metrics(
        [BacktestTrade(0, 1, "BUY", 150, 151, 149, 151, 100, pnl=1000),
         BacktestTrade(2, 3, "BUY", 150, 149, 149, 151, 100, pnl=-500),
         BacktestTrade(4, 5, "BUY", 150, 151, 149, 151, 100, pnl=800)],
        [100000, 101000, 100500, 101300], period_days=30)
    assert metrics.profit_factor > 1 and metrics.max_consecutive_wins == 1
    only_wins = engine._calculate_metrics(
        [BacktestTrade(0, 1, "BUY", 150, 151, 149, 151, 100, pnl=100)],
        [100000, 100100], period_days=10)
    assert only_wins.profit_factor == float("inf")


# ---------------------------------------------------------------------------
# Services
# ---------------------------------------------------------------------------

def _order(**kw):
    base = dict(signal_id="s1", instrument="USD_JPY", direction="BUY",
                units=1000, stop_loss=149.5, take_profit=151.0, risk_pct=0.5)
    base.update(kw)
    return OrderIntent(**base)


def test_execution_service_paths():
    store = MagicMock()
    store.has_open_position.return_value = False
    notifier = MagicMock()
    broker = MagicMock()
    broker.open_position.return_value = {"success": True, "deal_id": "d1",
                                         "level": 150.02}
    broker.get_pip_value.return_value = 0.01
    svc = ExecutionService(broker, store, notifier,
                           {"signal_expiry_minutes": 15})
    trade = svc.execute_entry(_order(), RunMode.PAPER, 150.0,
                              chart_image=b"png", gemini_reasoning="ok")
    assert trade["deal_id"] == "d1"
    store.save_position.assert_called_once()
    notifier.send_with_chart.assert_called_once()

    # slippage warning path + pip lookup failure + non-JPY heuristic
    broker.get_pip_value.side_effect = RuntimeError("no pip")
    broker.open_position.return_value = {"success": True, "deal_id": "d2",
                                         "level": 1.2000}
    svc.execute_entry(_order(instrument="EUR_USD", stop_loss=1.19,
                             take_profit=1.21), RunMode.PAPER, 1.1000)
    broker.get_pip_value.side_effect = None
    broker.get_pip_value.return_value = 0

    # rejections
    assert svc.execute_entry(_order(), RunMode.SAFE_STOP, 150.0) is None
    assert svc.execute_entry(_order(), RunMode.BACKTEST, 150.0) is None
    past = (datetime.now() - timedelta(hours=1)).isoformat()
    assert svc.execute_entry(_order(expires_at=past),
                             RunMode.PAPER, 150.0) is None
    future = (datetime.now() + timedelta(hours=1)).isoformat()
    broker.open_position.return_value = {"success": False, "reason": "no"}
    assert svc.execute_entry(_order(expires_at="not-a-date"),
                             RunMode.PAPER, 150.0) is None
    assert svc.execute_entry(_order(expires_at=future),
                             RunMode.PAPER, 150.0) is None
    store.has_open_position.return_value = True
    assert svc.execute_entry(_order(), RunMode.PAPER, 150.0) is None

    # close paths
    broker.close_position.return_value = 1234.0
    assert svc.execute_close("d1", "USD_JPY", "TP_HIT", 151.0) == 1234.0
    broker.apply_trade_pnl.assert_called_once_with(1234.0)
    store.close_position.assert_called()
    broker.close_position.return_value = None
    assert svc.execute_close("d1", "USD_JPY", "MANUAL") is None

    svc2 = ExecutionService(broker, store, notifier,
                            {"signal_expiry_seconds": 60})
    assert svc2._signal_expiry_seconds == 60


def test_portfolio_and_gemini_budget():
    pf = PortfolioService(max_currency_exposure=2)
    pf.update_from_broker({"balance": 1000000, "unrealized_pl": 5000})
    assert pf.state.nav == 1005000
    pf.update_from_broker({"balance": 900000, "unrealized_pl": 0,
                           "nav": 900000})
    assert pf.state.current_drawdown_pct > 0
    pf.update_positions([{"instrument": "USD_JPY"},
                         {"instrument": "EUR_USD"},
                         {"instrument": "bad"}])
    assert pf.state.exposure_by_currency["USD"] == 2
    assert pf.check_currency_exposure("USD_JPY")[0] is False
    assert pf.check_currency_exposure("GBP_CHF") == (True, "OK")
    assert pf.check_currency_exposure("nope") == (True, "OK")
    pf.record_trade_pnl(1000)
    pf.record_trade_pnl(-200)
    assert pf.get_snapshot()["daily_realized_pl"] == 800
    assert pf.calculate_daily_loss_pct(900000) == 0.0  # anchor from nav
    pf.roll_daily_anchor(1000000)
    pf.roll_weekly_anchor(1000000)
    assert pf.calculate_daily_loss_pct(990000) == pytest.approx(1.0)
    assert pf.calculate_weekly_loss_pct(1010000) == pytest.approx(-1.0)
    pf.state.last_daily_reset = "2000-01-01"
    pf.state.last_weekly_reset = "2000-W01"
    pf.state.daily_nav_anchor = 0
    pf.state.weekly_nav_anchor = 0
    pf.record_trade_pnl(5)

    budget = GeminiBudgetService({"daily_soft_limit": 2, "daily_hard_limit": 3,
                                  "cycle_limit": 2})
    assert budget.daily_limit == 3 and budget.budget_remaining == 3
    assert budget.can_call() == (True, None)
    budget.start_new_cycle("slot1")
    budget.consume()
    budget.consume()
    assert budget.daily_count == 2
    ok, reason = budget.can_call()
    assert not ok and reason is not None  # cycle limit
    budget.start_new_cycle("slot1")  # same slot: no reset
    budget.start_new_cycle("slot2")
    budget.consume()
    ok, reason = budget.can_call()
    assert not ok  # hard limit
    assert budget.select_candidates([{"instrument": "USD_JPY",
                                      "pattern_score": 90}]) == []
    status = budget.get_status()
    assert status["at_hard_limit"] is True

    budget2 = GeminiBudgetService({"cycle_limit": 2})
    selected = budget2.select_candidates([
        {"instrument": "A", "pattern_score": 10},
        {"instrument": "B", "pattern_score": 90},
        {"instrument": "C", "pattern_score": 50}])
    assert [s["instrument"] for s in selected] == ["B", "C"]
    budget2._count_date = "2000-01-01"
    budget2._daily_count = 5
    assert budget2.budget_remaining == budget2.daily_limit


def test_reconciliation_paths():
    store = MagicMock()
    broker = MagicMock()
    broker._connected = True
    store.get_open_positions.return_value = [
        {"deal_id": "keep"}, {"deal_id": "db-only"}, {"deal_id": ""}]
    broker.get_open_positions.return_value = pd.DataFrame([
        {"dealId": "keep", "epic": "USD_JPY", "level": 150.0,
         "stopLevel": 149.5, "limitLevel": 151.0, "openedAt": "2026-01-01"},
        {"dealId": "broker-only", "epic": "EUR_USD", "level": 1.1,
         "stopLevel": 0, "limitLevel": 0, "openedAt": "2026-01-01",
         "direction": "BUY", "size": 100},
    ])
    svc = ReconciliationService(broker, store)
    report = svc.reconcile_on_startup()
    assert report["matched"] == 1
    assert report["db_only_closed"] == 1
    assert report["broker_only_added"] == 1
    assert svc.reconcile_periodic()["matched"] == 1

    # list form + close/save failures recorded
    store.close_position.side_effect = RuntimeError("close fail")
    store.save_position.side_effect = RuntimeError("save fail")
    broker.get_open_positions.return_value = [
        {"deal_id": "broker-only", "instrument": "EUR_USD",
         "direction": "BUY", "entry_price": 1.1, "size": 100}]
    report = svc.reconcile_on_startup()
    assert len(report["errors"]) >= 2
    store.close_position.side_effect = None
    store.save_position.side_effect = None

    # broker empty + disconnected: abort
    broker.get_open_positions.return_value = pd.DataFrame()
    broker._connected = False
    report = svc.reconcile_on_startup()
    assert report["errors"] and "not connected" in report["errors"][0]

    # broker empty + connected: db positions closed
    broker._connected = True
    report = svc.reconcile_on_startup()
    assert report["db_only_closed"] == 2

    # fatal error
    store.get_open_positions.side_effect = RuntimeError("db dead")
    report = svc.reconcile_on_startup()
    assert report["errors"][0].startswith("Fatal")


# ---------------------------------------------------------------------------
# App layer
# ---------------------------------------------------------------------------

def test_runtime_state_and_scheduler(monkeypatch):
    state = RuntimeState()
    assert state.can_enter_trades is False
    state.running = True
    assert state.can_enter_trades is True
    state.enter_safe_stop("halt")
    assert state.run_mode == RunMode.SAFE_STOP
    state.recover_to_paper()  # only from analysis-only
    assert state.run_mode == RunMode.SAFE_STOP
    state.enter_analysis_only("watch")
    state.recover_to_paper()
    assert state.run_mode == RunMode.PAPER
    assert state.safe_stop_reason is None

    sched = Scheduler()
    slot = Scheduler.current_4h_slot()
    assert slot.endswith(":00")
    assert len(Scheduler.next_4h_display()) == 5
    assert sched.is_new_4h_candle() is True
    assert sched.is_new_4h_candle() is False
    assert sched.should_run_layer0() is True
    assert sched.should_run_layer0() is False
    assert sched.should_run_layer2() is True
    assert sched.should_run_layer2() is False
    assert sched.should_daily_reset() is True
    assert sched.should_daily_reset() is False
    sched.should_weekly_review()  # depends on weekday; just exercise

    import src.app.scheduler as sched_mod

    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 5, 12, 0, tzinfo=tz)  # Monday

    monkeypatch.setattr(sched_mod, "datetime", FakeDateTime)
    sched2 = Scheduler()
    assert sched2.should_weekly_review() is True
    assert sched2.should_weekly_review() is False
    assert Scheduler.current_4h_slot().endswith("12:00")
    monkeypatch.undo()

    calls = []
    iterations = iter([True, True, False])
    monkeypatch.setattr(sched_mod.time, "sleep", lambda s: None)
    sched3 = Scheduler()
    sched3.run_loop(
        on_layer0=lambda: calls.append("l0"),
        on_layer1=lambda: calls.append("l1"),
        on_layer2=lambda: (_ for _ in ()).throw(RuntimeError("l2 fail")),
        on_daily_reset=lambda: calls.append("daily"),
        on_weekly_review=lambda: calls.append("weekly"),
        on_reconciliation=lambda: (_ for _ in ()).throw(RuntimeError("rec")),
        check_running=lambda: next(iterations),
        sleep_seconds=0,
    )
    assert "l1" in calls and "l0" in calls


# ---------------------------------------------------------------------------
# Notifier (HTTP mocked)
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _notifier(**kw):
    from src.utils.notifier import Notifier
    base = {"discord_webhook": "https://discord.example/hook",
            "line_token": "legacy",
            "line_config": {"channel_access_token": "tok",
                            "user_id": "U123456789",
                            "imgbb_api_key": "imgkey"}}
    base.update(kw)
    return Notifier(**base)


def test_notifier_channels(monkeypatch):
    import src.utils.notifier as notif_mod
    posts = []

    def fake_post(url, **kw):
        posts.append((url, kw))
        return _Resp(200, {"data": {"url": "https://img.example/x.png"}})

    monkeypatch.setattr(notif_mod.requests, "post", fake_post)
    n = _notifier()
    assert n.line_enabled
    n.send("BUY USD/JPY", "msg", {"Entry": "150"})
    n.send("SELL USD/JPY", "msg")
    n.send("INFO", "msg", line=False)
    n.send_with_chart("BUY x", "m", {"A": 1}, chart_image=b"png",
                      gemini_response="analysis")
    n.send_with_chart("SELL x", "m")
    assert any("discord" in u for u, _ in posts)
    assert any("api.line.me" in u for u, _ in posts)
    assert any("imgbb" in u for u, _ in posts)

    # legacy LINE Notify only
    n2 = _notifier(line_config={})
    assert not n2.line_enabled
    n2.send("t", "m")
    n2.send_with_chart("t", "m", chart_image=b"png")
    assert any("notify-api" in u for u, _ in posts)

    # nothing configured
    n3 = _notifier(discord_webhook="", line_token="", line_config={})
    n3.send("t", "m")
    n3.send_with_chart("t", "m")

    # helper notifications (all funnel into send)
    n.trade_opened("USD/JPY", "BUY", 1.0, 150.0, 149.5, 151.0, "p")
    n.trade_opened("USD/JPY", "BUY", 1.0, 150.0, 150.0, 151.0, "p")
    opened = (datetime.now() - timedelta(hours=2, minutes=5)).isoformat()
    n.trade_closed("USD/JPY", "BUY", 1000, 10.0, entry_price=150.0,
                   exit_price=150.1, opened_at=opened, pattern="p",
                   risk_reward=2.0)
    n.trade_closed("EUR/USD", "SELL", -500, -5.0, entry_price=1.1,
                   exit_price=1.1005,
                   opened_at=(datetime.now() - timedelta(minutes=30)).isoformat())
    n.trade_closed("USD/JPY", "BUY", 0, 0, opened_at="bad-date")
    n.drawdown_warning(12.0, 10.0, 900000)
    n.regime_changed("USD/JPY", "normal", "volatile", "high", "strong", 0.5, "why")
    n.regime_changed("USD/JPY", "a", "b", "low", "weak", 1.0, "")
    n.monthly_oos_result("x" * 600)
    n.sl_updated("USD/JPY", "BUY", 149.5, 149.8, 150.0)
    n.sl_updated("EUR/USD", "SELL", 1.11, 1.105, 1.10, decimals=5)
    n.tp_updated("USD/JPY", "BUY", 151.0, 151.5, 150.0)
    n.tp_updated("EUR/USD", "SELL", 1.09, 1.085, 1.10, decimals=5)
    n.alert("hello")
    n.alert("quiet", line=False)
    n.daily_summary({"trades": 3, "daily_pnl": 1000, "win_rate": "66%",
                     "open_positions": 1, "drawdown_pct": 1.2,
                     "market_regime": "normal"})
    n.daily_summary({})


def test_notifier_failures_and_quota(monkeypatch):
    import src.utils.notifier as notif_mod
    n = _notifier()

    # Discord failure swallowed
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: _Resp(500))
    n._send_discord("BUY", "m")

    # LINE 429 -> suspend for month, subsequent sends skipped
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: _Resp(429))
    n._send_line_messaging("t", "m", {"a": 1})
    assert n._line_quota_exhausted()
    n._send_line_messaging("t", "m")       # skipped
    n._send_line_with_chart("t", "m")      # skipped
    n._send_line_notify("t", "m")          # skipped

    # LINE generic failure
    n._line_suspended_until_month = ""
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: (_ for _ in ()).throw(
                            RuntimeError("net down")))
    n._send_line_messaging("t", "m")
    n._send_line_with_chart("t", "m", {"a": 1}, b"png", "resp")
    n._send_line_notify("t", "m")

    # LINE notify 429
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: _Resp(429))
    n._send_line_notify("t", "m")
    assert n._line_quota_exhausted()
    n._line_suspended_until_month = ""

    # LINE with chart 429
    n._send_line_with_chart("t", "m", chart_image=None)
    assert n._line_quota_exhausted()
    n._line_suspended_until_month = ""

    # imgbb paths
    assert _notifier(line_config={})._upload_image_imgbb(b"x") is None
    monkeypatch.setattr(
        notif_mod.requests, "post",
        lambda url, **kw: _Resp(400, {"error": {"message": "rate limit hit"}}))
    assert n._upload_image_imgbb(b"x") is None
    assert n._imgbb_suspended is False
    monkeypatch.setattr(
        notif_mod.requests, "post",
        lambda url, **kw: _Resp(400, {"error": {"message": "invalid key"}}))
    assert n._upload_image_imgbb(b"x") is None
    assert n._imgbb_suspended is True
    assert n._upload_image_imgbb(b"x") is None  # suspended short-circuit

    n2 = _notifier()
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: _Resp(400, ValueError("bad json"),
                                                text="oops"))
    assert n2._upload_image_imgbb(b"x") is None
    assert n2._imgbb_suspended is True

    n3 = _notifier()
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: _Resp(200, {"data": {}}))
    assert n3._upload_image_imgbb(b"x") is None  # empty url

    n4 = _notifier()
    monkeypatch.setattr(notif_mod.requests, "post",
                        lambda url, **kw: (_ for _ in ()).throw(
                            RuntimeError("boom")))
    for _ in range(3):
        assert n4._upload_image_imgbb(b"x") is None
    assert n4._imgbb_suspended is True


# ---------------------------------------------------------------------------
# Config loader / logger
# ---------------------------------------------------------------------------

def test_config_loader(tmp_path, monkeypatch):
    from src.utils import config_loader as cl

    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(
        "app: {phase: 2, account_currency: USD}\n"
        "trading:\n  active_pairs: [USD_JPY]\n"
        "  pairs: [{instrument: USD_JPY, name: USD/JPY}]\n"
        "risk_management: {risk_per_trade_pct: 9.0, max_drawdown_pct: 30.0,\n"
        "  confidence_threshold: 60, confidence_threshold_min: 50,\n"
        "  confidence_threshold_max: 65}\n"
        "pairs: {active: [EUR_USD]}\n"
        "ai: {gemini: {model: g}, groq: {model: q}}\n")
    assert cl.load_config(str(cfg_file))["app"]["phase"] == 2
    assert isinstance(cl.load_config(), dict)  # repo default config

    for source, env in (
        ("twelvedata", {}),
        ("twelvedata", {"TWELVEDATA_API_KEY": "k"}),
        ("saxo", {"SAXO_AUTH": "oauth"}),
        ("saxo", {"SAXO_AUTH": "muse"}),
        ("oanda", {}),
        ("oanda", {"OANDA_API_TOKEN": "t", "OANDA_ACCOUNT_ID": "a"}),
    ):
        monkeypatch.setenv("DATA_SOURCE", source)
        for key in ("TWELVEDATA_API_KEY", "OANDA_API_TOKEN",
                    "OANDA_ACCOUNT_ID", "SAXO_AUTH"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        loaded = cl.load_env()
        assert loaded["DATA_SOURCE"] == source
    monkeypatch.delenv("DATA_SOURCE", raising=False)

    # create_broker: saxo real, oanda/twelvedata via fake modules
    from src.brokers.saxo_client import SaxoClient
    assert isinstance(cl.create_broker({"DATA_SOURCE": "saxo"}), SaxoClient)
    assert isinstance(cl.create_broker({}), SaxoClient)

    fake_oanda = types.ModuleType("src.brokers.oanda_client")
    fake_oanda.OandaClient = lambda **kw: ("oanda", kw)
    fake_td = types.ModuleType("src.brokers.twelvedata_client")
    fake_td.TwelveDataClient = lambda **kw: ("td", kw)
    monkeypatch.setitem(sys.modules, "src.brokers.oanda_client", fake_oanda)
    monkeypatch.setitem(sys.modules, "src.brokers.twelvedata_client", fake_td)
    kind, kw = cl.create_broker({"DATA_SOURCE": "oanda",
                                 "OANDA_API_TOKEN": "t",
                                 "OANDA_ACCOUNT_ID": "a"})
    assert kind == "oanda" and kw["account_id"] == "a"
    kind, kw = cl.create_broker({"DATA_SOURCE": "twelvedata",
                                 "TWELVEDATA_API_KEY": "k"})
    assert kind == "td"

    monkeypatch.setenv("TRADING_MODE", "live")
    config = cl.TradingConfig(str(cfg_file))
    assert config.data_source in ("saxo", "oanda", "twelvedata")
    assert config.trading["active_pairs"] == ["USD_JPY"]
    assert config.timeframes == {}
    assert config.pattern_recognition == {}
    assert config.indicators == {}
    assert config.ai_analysis == {}
    assert config.risk_management["risk_per_trade_pct"] == 9.0
    assert config.backtesting == {}
    assert config.execution == {}
    assert config.active_pairs == ["USD_JPY"]
    assert config.pair_configs["USD_JPY"]["name"] == "USD/JPY"
    assert config.is_live is True
    assert config.confidence_threshold == 60
    config.confidence_threshold = 99
    assert config.confidence_threshold == 65
    config.confidence_threshold = 1
    assert config.confidence_threshold == 50
    assert config.app["phase"] == 2
    assert config.phase == 2
    assert config.account_currency == "USD"
    assert config.broker_config == {}
    assert config.data_config == {}
    assert config.pairs_config == {"active": ["EUR_USD"]}
    assert config.active_pairs_v2 == ["EUR_USD"]
    assert config.scheduler_config == {}
    assert config.strategy_config == {}
    assert config.ai_config["gemini"]["model"] == "g"
    assert config.gemini_config == {"model": "g"}
    assert config.groq_config == {"model": "q"}
    assert config.consensus_config == {}
    assert config.execution_config == {}
    assert config.portfolio_config == {}
    assert config.dashboard_config == {}
    assert config.notifications_config == {}

    # fallback active pairs when new-format empty
    cfg2 = tmp_path / "cfg2.yaml"
    cfg2.write_text("trading: {active_pairs: [GBP_JPY]}\n"
                    "risk_management: {risk_per_trade_pct: 1.0,\n"
                    "  max_drawdown_pct: 5.0}\n")
    config2 = cl.TradingConfig(str(cfg2))
    assert config2.active_pairs_v2 == ["GBP_JPY"]
    assert config2.phase == 1 and config2.account_currency == "JPY"


def test_logger_setup(tmp_path):
    from loguru import logger as loguru_logger
    from src.utils.logger import log_trade, setup_logging
    setup_logging(level="DEBUG", log_file=str(tmp_path / "a" / "main.log"),
                  trade_log=str(tmp_path / "b" / "trades.log"))
    log_trade("BUY USD_JPY 1000")
    loguru_logger.info("plain")
    assert (tmp_path / "a" / "main.log").exists()
    # restore a sane default handler for other tests
    loguru_logger.remove()
    loguru_logger.add(sys.stderr, level="WARNING")


# ---------------------------------------------------------------------------
# Saxo client (transport mocked)
# ---------------------------------------------------------------------------

def _saxo_transport(calls, overrides=None):
    overrides = overrides or {}

    def transport(method, url, body, headers):
        calls.append((method, url, body, headers))
        for key, value in overrides.items():
            if key in url:
                return value
        if url.endswith("/port/v1/accounts/me"):
            return 200, {"Data": [{"AccountKey": "KEY", "AccountId": "123"}]}
        if url.endswith("/port/v1/balances/me"):
            return 200, {"CashBalance": 1000, "MarginAvailableForTrading": 900,
                         "UnrealizedPositionsValue": 10, "TotalValue": 1010,
                         "Currency": "EUR"}
        if "/ref/v1/instruments" in url:
            return 200, {"Data": [{"Symbol": "EURUSD", "Identifier": 21},
                                  {"Symbol": "GBPJPY", "Identifier": 31}]}
        if "/trade/v1/infoprices" in url:
            return 200, {"Quote": {"Bid": 150.0, "Ask": 150.01, "Mid": 150.005,
                                   "MarketState": "Open",
                                   "DelayedByMinutes": 0},
                         "LastUpdated": "2026-01-01T00:00:00Z"}
        if "/chart/v3/charts" in url:
            return 200, {"Data": [
                {"Time": "t1", "OpenBid": 149.9, "OpenAsk": 150.1,
                 "HighBid": 150.4, "HighAsk": 150.6, "LowBid": 149.4,
                 "LowAsk": 149.6, "CloseBid": 150.0, "CloseAsk": 150.2,
                 "Volume": 5},
                {"Time": "t2", "Open": 150.0, "High": 151.0, "Low": 149.0,
                 "Close": 150.5},
            ]}
        if url.endswith("/port/v1/positions/me"):
            return 200, {"Data": [
                {"PositionId": 1, "PositionBase": {"Amount": 1000, "Uic": 42,
                                                   "OpenPrice": 150.0,
                                                   "Status": "Open"},
                 "PositionView": {"CurrentPrice": 150.1,
                                  "ProfitLossOnTrade": 100}},
                {"PositionId": 2, "PositionBase": {"Amount": -500, "Uic": 21,
                                                   "OpenPrice": 1.1,
                                                   "Status": "Open"},
                 "PositionView": {}},
            ]}
        if url.endswith("/port/v1/orders/me"):
            return 200, {"Data": [{"OrderId": 9, "BuySell": "Sell",
                                   "OrderType": "Stop", "Price": 149.5,
                                   "Amount": 1000, "Uic": 42,
                                   "Status": "Working"}]}
        if "/trade/v2/orders" in url:
            return 200, {"OrderId": 77}
        return 200, {}

    return transport


def test_saxo_client_full_surface(monkeypatch, tmp_path):
    from src.brokers.saxo_client import SaxoClient, SaxoError
    calls = []
    client = SaxoClient(auth="token", access_token="tok",
                        transport=_saxo_transport(calls))
    assert client.connect() is True
    client.ensure_session()
    info = client.get_account_info()
    assert info["balance"] == 1000 and info["environment"] == "sim"
    assert client.resolve_uic("USD_JPY") == 42
    assert client.resolve_uic("EUR_USD") == 21
    assert client.resolve_uic("EUR_USD") == 21  # cache
    with pytest.raises(SaxoError):
        client.resolve_uic("XXX_YYY")
    market = client.get_market_info()
    assert market["market_open"] and market["spread"] == pytest.approx(0.01)
    candles = client.get_historical_prices("USD_JPY", "HOUR_4", count=2)
    assert candles[0]["open"] == pytest.approx(150.0)
    assert candles[1]["close"] == 150.5
    assert client.get_historical_prices("USD_JPY", "15")
    assert client.get_historical_prices("USD_JPY", "bogus")
    positions = client.get_positions()
    assert positions[0]["direction"] == "BUY"
    assert positions[1]["direction"] == "SELL"
    assert client.get_open_positions() == positions
    orders = client.get_orders()
    assert orders[0]["order_id"] == "9"

    opened = client.open_position("USD_JPY", "SELL", 1000, stop_loss=150.5,
                                  take_profit=149.0)
    assert opened["order_id"] == "77" and opened["take_profit"] == 149.0
    with pytest.raises(SaxoError):
        client.open_position("USD_JPY", "HOLD", 1000, stop_loss=1.0)
    with pytest.raises(SaxoError):
        client.open_position("USD_JPY", "BUY", 1000)
    closed = client.close_position(instrument="USD_JPY")
    assert closed["closed_direction"] == "BUY"
    assert client.update_position("9", stop_level=149.8) is True
    assert client.update_position("9", limit_level=151.2) is True
    patches = [body for method, url, body, _ in calls
               if method == "PATCH" and "/trade/v2/orders" in url]
    assert patches[0]["OrderType"] == "Stop"
    assert patches[0]["OrderId"] == "9"
    assert patches[0]["OrderPrice"] == 149.8
    assert patches[0]["BuySell"] == "Sell"
    assert patches[0]["Amount"] == 1000
    assert patches[0]["Uic"] == 42
    assert patches[0]["AccountKey"] == "KEY"
    assert "Orders" not in patches[0]
    assert patches[1]["OrderType"] == "Limit"
    with pytest.raises(SaxoError):
        client.update_position("9")
    assert client.place_stop_order("USD_JPY", "SELL", 500, 150.5)["success"]
    assert client.cancel_order("9") is True
    client.disconnect()
    assert client._account_key is None

    # error surfaces
    bad = SaxoClient(auth="token", access_token="tok",
                     transport=_saxo_transport([], {"/port/v1/accounts/me":
                                                    (500, {"err": 1})}))
    assert bad.connect() is False
    empty = SaxoClient(auth="token", access_token="tok",
                       transport=_saxo_transport([], {"/port/v1/accounts/me":
                                                      (200, {"Data": []})}))
    with pytest.raises(SaxoError):
        empty.account_key()
    no_pos = SaxoClient(auth="token", access_token="tok",
                        transport=_saxo_transport(
                            [], {"/port/v1/positions/me": (200, {"Data": []})}))
    with pytest.raises(SaxoError):
        no_pos.close_position()
    with pytest.raises(SaxoError):
        SaxoClient(environment="prod")
    with pytest.raises(SaxoError):
        SaxoClient(auth="token").call("GET", "/x")
    with pytest.raises(SaxoError):
        SaxoClient(auth="weird").call("GET", "/x")

    # from_env variants
    monkeypatch.setenv("SAXO_LIVE_CONFIRM", "I_UNDERSTAND_LIVE_TRADING")
    live = SaxoClient.from_env({"SAXO_ENV": "live", "SAXO_AUTH": "token",
                                "SAXO_ACCESS_TOKEN": "t"})
    assert live.connector_id == "custom.saxo-openapi"
    assert SaxoClient.from_env().environment == "sim"

    # token file: load existing, corrupt tolerated
    token_file = tmp_path / "tok.json"
    token_file.write_text(json.dumps({"refresh_token": "saved-refresh"}))
    c = SaxoClient(auth="oauth", app_key="k", app_secret="s",
                   refresh_token="orig", token_file=str(token_file))
    assert c.refresh_token == "saved-refresh"
    token_file.write_text("{corrupt")
    c = SaxoClient(auth="oauth", app_key="k", app_secret="s",
                   refresh_token="orig", token_file=str(token_file))
    assert c.refresh_token == "orig"


def test_saxo_oauth_and_transports(monkeypatch, tmp_path):
    import urllib.error
    import urllib.request

    from src.brokers import saxo_client as sx
    from src.brokers.saxo_client import SaxoClient, SaxoError

    # _NoRedirect
    handler = sx._NoRedirect()
    with pytest.raises(SaxoError):
        handler.redirect_request()

    class FakeResp:
        status = 200

        def __init__(self, payload):
            self._payload = payload

        def read(self):
            return json.dumps(self._payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # _urllib_transport success + HTTP error (json and non-json)
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *a: types.SimpleNamespace(
                            open=lambda req, timeout=0: FakeResp({"ok": 1})))
    status, payload = sx._urllib_transport("POST", "https://x", {"a": 1},
                                           {"H": "v"})
    assert status == 200 and payload == {"ok": 1}

    def http_error(body):
        def opener_open(req, timeout=0):
            raise urllib.error.HTTPError("https://x", 500, "err", {},
                                         types.SimpleNamespace(
                                             read=lambda: body, close=lambda: None))
        return lambda *a: types.SimpleNamespace(open=opener_open)

    monkeypatch.setattr(urllib.request, "build_opener",
                        http_error(b'{"e": 1}'))
    assert sx._urllib_transport("GET", "https://x", None, {}) == (500, {"e": 1})
    monkeypatch.setattr(urllib.request, "build_opener", http_error(b"nope"))
    assert sx._urllib_transport("GET", "https://x", None, {}) == (500, {})

    # OAuth refresh with rotation persisted to token file
    token_file = tmp_path / "sub" / "tok.json"
    monkeypatch.setattr(
        urllib.request, "build_opener",
        lambda *a: types.SimpleNamespace(open=lambda req, timeout=0: FakeResp(
            {"access_token": "new-access", "expires_in": 1200,
             "refresh_token": "rotated"})))
    client = SaxoClient(auth="oauth", app_key="k", app_secret="s",
                        refresh_token="old", token_file=str(token_file),
                        transport=_saxo_transport([]))
    assert client._oauth_access_token() == "new-access"
    assert client._oauth_access_token() == "new-access"  # cached
    assert json.loads(token_file.read_text())["refresh_token"] == "rotated"
    assert client.call("GET", "/port/v1/accounts/me")["Data"]

    # OAuth missing credentials / refresh failure
    with pytest.raises(SaxoError):
        SaxoClient(auth="oauth")._oauth_access_token()
    monkeypatch.setattr(urllib.request, "build_opener", http_error(b"{}"))
    failing = SaxoClient(auth="oauth", app_key="k", app_secret="s",
                         refresh_token="old")
    with pytest.raises(SaxoError):
        failing._oauth_access_token()

    # Muse surrogate path with fake dynamic_credentials module
    fake_dc = types.ModuleType("dynamic_credentials")
    fake_dc.add_surrogate_to_request = lambda req, name, allowed_hosts: None
    fake_dc.read_json_response = lambda resp: {"via": "muse"}
    monkeypatch.setitem(sys.modules, "dynamic_credentials", fake_dc)
    monkeypatch.setattr(urllib.request, "build_opener",
                        lambda *a: types.SimpleNamespace(
                            open=lambda req, timeout=0: FakeResp({})))
    muse_client = SaxoClient(auth="muse")
    assert muse_client.call("POST", "/trade/v2/orders", {"a": 1}) == {"via": "muse"}
    monkeypatch.setattr(urllib.request, "build_opener", http_error(b"denied"))
    with pytest.raises(SaxoError):
        muse_client.call("GET", "/port/v1/accounts/me")


# ---------------------------------------------------------------------------
# Realtime engine
# ---------------------------------------------------------------------------

class _FakeSaxo:
    environment = "sim"

    def __init__(self):
        self.price = 150.0
        self.position = None
        self.stop_order = None
        self.entries = []
        self.stop_moves = []
        self.closed = 0
        self.cancelled = []
        self.placed_stops = []
        self.market_open = True

    def resolve_uic(self, instrument):
        return 42

    def get_account_info(self):
        return {"currency": "EUR", "balance": 1000000}

    def get_market_info(self, instrument):
        return {"bid": self.price - 0.005, "ask": self.price + 0.005,
                "mid": self.price, "market_open": self.market_open,
                "last_updated": "2026-01-01T00:00:00Z"}

    def get_positions(self):
        return [self.position] if self.position else []

    def get_orders(self):
        return [self.stop_order] if self.stop_order else []

    def open_position(self, instrument, direction, size, stop_loss=0,
                      take_profit=0):
        self.entries.append((direction, size, stop_loss))
        self.position = {"uic": 42, "direction": direction, "size": size,
                         "entry_price": self.price}
        self.stop_order = {"order_id": "S1", "order_type": "Stop",
                           "price": stop_loss, "uic": 42}
        return {"order_id": "E1"}

    def place_stop_order(self, instrument, direction, size, stop_price):
        self.placed_stops.append((direction, size, stop_price))
        self.stop_order = {"order_id": "S2", "order_type": "Stop",
                           "price": stop_price, "uic": 42}
        return {"order_id": "S2"}

    def update_position(self, order_id, stop_level=None, **kw):
        self.stop_moves.append((order_id, stop_level))
        self.stop_order["price"] = stop_level
        return True

    def close_position(self, instrument="USD_JPY"):
        self.closed += 1
        self.position = None
        return {"order_id": "C1"}

    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        self.stop_order = None
        return True


def _engine(tmp_path, judgment="buy", age_min=0, monkeypatch=None):
    from src.realtime_engine import RealtimeEngine
    from src.strategies.supervisor_judgment import JudgmentFeed
    client = _FakeSaxo()
    tmp_path.mkdir(parents=True, exist_ok=True)
    feed_file = tmp_path / "judgment.json"
    updated = datetime.now(timezone.utc) - timedelta(minutes=age_min)
    feed_file.write_text(json.dumps({
        "judgment": judgment, "confidence": "中", "headline": "test",
        "reasons": ["r"], "cautions": [], "invalidation": [],
        "updatedAt": updated.isoformat()}))
    engine = RealtimeEngine(client=client,
                            feed=JudgmentFeed(file_path=str(feed_file)),
                            data_dir=tmp_path / "data")
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    return engine, client, feed_file


def _set_judgment(feed_file, judgment):
    feed_file.write_text(json.dumps({
        "judgment": judgment, "confidence": "中", "headline": "flip",
        "updatedAt": datetime.now(timezone.utc).isoformat()}))


def test_realtime_engine_lifecycle(tmp_path, monkeypatch):
    from src.realtime_engine import JST, _env_float
    monkeypatch.setenv("BAD_FLOAT", "xyz")
    assert _env_float("BAD_FLOAT", 3.5) == 3.5
    assert _env_float("MISSING_FLOAT_X", 2.0) == 2.0

    engine, client, feed_file = _engine(tmp_path, judgment="skip")
    status = engine.tick()
    assert status["entry_block_reason"] == "judgment is skip"
    assert not client.entries

    _set_judgment(feed_file, "buy")
    engine._last_judgment_poll = 0
    status = engine.tick()
    assert len(client.entries) == 1
    engine.tick()  # adopt position read back from Saxo
    assert engine.state["position"]["direction"] == "BUY"
    assert status["position"] is None  # status from entry tick

    # trailing ratchet up, never down
    client.price = 150.45
    engine.tick()
    assert client.stop_moves and client.stop_moves[-1][1] == pytest.approx(150.15)
    client.price = 150.20
    engine.tick()
    assert client.stop_order["price"] == pytest.approx(150.15)

    # judgment flip closes + cancels stop
    _set_judgment(feed_file, "sell")
    engine._last_judgment_poll = 0
    engine.tick()
    assert client.closed == 1 and client.cancelled == ["S1"]
    assert engine.state["position"] is None
    assert engine.state["daily"]["realized_pips"] != 0

    # sell entry + trailing down
    engine.tick()
    assert client.entries[-1][0] == "SELL"
    engine.tick()
    client.price = 149.70
    engine.tick()
    assert client.stop_order["price"] < 150.5

    # position disappears at Saxo (stop hit) -> exit recorded
    client.position = None
    client.stop_order = None
    engine.tick()
    assert engine.state["position"] is None
    engine._record_exit(150.0, "noop")  # no position: no-op

    # guards
    judgment = engine.feed.poll()
    assert engine.entry_block_reason(None, True).startswith("no judgment")
    assert engine.entry_block_reason(judgment, False) == "market closed"
    engine.kill_path.touch()
    assert engine.entry_block_reason(judgment, True) == "kill switch ON"
    engine.kill_path.unlink()
    engine.no_entry_start_hour, engine.no_entry_end_hour = 0, 7
    night = datetime(2026, 1, 5, 3, 0, tzinfo=JST)
    assert "no-entry" in engine.entry_block_reason(judgment, True, night)
    engine.no_entry_start_hour = engine.no_entry_end_hour = 0
    engine.state["daily"] = {"date": datetime.now(JST).date().isoformat(),
                             "realized_pips": -999.0}
    assert "daily loss" in engine.entry_block_reason(judgment, True)
    engine.state["daily"]["realized_pips"] = 0.0

    # stale judgment
    engine2, client2, _ = _engine(tmp_path / "b", judgment="buy", age_min=500)
    assert "stale" in engine2.tick()["entry_block_reason"]
    assert not client2.entries


def test_realtime_adopt_repair_and_pending(tmp_path):
    # existing Saxo position without stop -> repair stop placed
    engine, client, _ = _engine(tmp_path, judgment="skip")
    client.position = {"uic": 42, "direction": "SELL", "size": 1000,
                       "entry_price": 150.0}
    client.stop_order = None
    engine.tick()
    assert client.placed_stops and client.placed_stops[0][0] == "SELL"
    assert engine.state["position"]["stop_price"] == pytest.approx(150.30)
    engine.tick()  # known position, stop synced from Saxo
    assert engine.state["position"]["stop_order_id"] == "S2"

    # pending entry with nothing at Saxo: blocked, cleared after 10 min
    engine2, client2, _ = _engine(tmp_path / "c", judgment="buy")
    from src.realtime_engine import JST
    engine2.state["pending_entry"] = {
        "at": datetime.now(JST).isoformat(), "direction": "BUY"}
    status = engine2.tick()
    assert "duplicate" in status["entry_block_reason"]
    assert not client2.entries
    engine2.state["pending_entry"] = {
        "at": (datetime.now(JST) - timedelta(minutes=30)).isoformat(),
        "direction": "BUY"}
    engine2.tick()
    assert len(client2.entries) == 1  # pending expired, entered

    # corrupt state file tolerated on load
    data_dir = tmp_path / "d" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "realtime-state.json").write_text("{broken")
    engine3, _, _ = _engine(tmp_path / "d", judgment="skip")
    assert engine3.state["position"] is None


def test_realtime_dashboard_and_run_loop(tmp_path, monkeypatch):
    import urllib.request
    engine, client, _ = _engine(tmp_path, judgment="skip")
    engine.tick()
    import socket
    sock = socket.socket(); sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]; sock.close()
    server = engine._start_dashboard(port)
    assert server is not None
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/",
                                    timeout=5) as resp:
            assert b"Saxo" in resp.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status",
                                    timeout=5) as resp:
            assert json.loads(resp.read())["running"] is True
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/events",
                                    timeout=5) as resp:
            assert "events" in json.loads(resp.read())
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/kill",
                                     method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert json.loads(resp.read())["kill_switch"] is True
        assert engine.kill_path.exists()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/resume",
                                     method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert json.loads(resp.read())["kill_switch"] is False
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/nope",
                                     method="POST")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(req, timeout=5)
    finally:
        server.shutdown()
    assert engine._start_dashboard(0) is None  # port 0 = disabled

    # run loop: one failing tick, then stop from inside tick
    engine2, client2, _ = _engine(tmp_path / "e", judgment="skip")
    engine2.price_poll_sec = 0.01
    calls = {"n": 0}
    real_tick = engine2.tick

    def flaky_tick():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("tick boom")
        engine2.stop()
        return real_tick()

    monkeypatch.setattr(engine2, "tick", flaky_tick)
    engine2.run(dashboard_port=0)
    assert calls["n"] == 2
    assert engine2.status["running"] is True

    # module main() wiring
    import src.realtime_engine as rt
    fake_engine = MagicMock()
    monkeypatch.setattr(rt, "RealtimeEngine", lambda data_dir: fake_engine)
    monkeypatch.setenv("DASHBOARD_PORT", "9999")
    rt.main()
    fake_engine.run.assert_called_once_with(dashboard_port=9999)


# ---------------------------------------------------------------------------
# main.py dispatch
# ---------------------------------------------------------------------------

class _FakeBot:
    def __init__(self, config_path=None):
        self.config_path = config_path
        self.broker = MagicMock()
        self.broker.connect.return_value = True
        self.broker._paper_balance = 1000000
        self.config = MagicMock()
        self.config.active_pairs = ["USD_JPY", "EUR_USD"]
        self.config.pair_configs = {"USD_JPY": {"name": "USD/JPY"}}
        self.config.timeframes = {"primary": "HOUR_4", "secondary": "HOUR",
                                  "trend": "DAY"}
        self._open_trades = {}
        self.data_manager = MagicMock()
        self.tech_analyzer = MagicMock()
        self.strategy_engine = MagicMock()
        self.calls = []

    def get_status(self):
        return {"data_source": "saxo",
                "account": {"account_name": "123", "balance": 1000000,
                            "profit_loss": 100, "available": 900000},
                "risk": {"daily_pnl": 10, "drawdown_pct": 1.0,
                         "open_positions": 1, "daily_trades": 2},
                "active_pairs": ["USD_JPY"]}

    def run_analysis_notify(self):
        self.calls.append("notify")

    def run_backtest(self, inst, resolution, external_df=None):
        self.calls.append(("backtest", inst))
        return {"total_pnl": "1,000", "win_rate": "50%",
                "profit_factor": "1.50", "max_drawdown_pct": "2.0%",
                "sharpe_ratio": "1.00", "total_trades": 4}

    def run_trade_once(self):
        self.calls.append("trade_once")

    def start(self):
        self.calls.append("start")

    def fix_open_positions_sltp(self):
        self.calls.append("fix")


def test_main_dispatch(monkeypatch, capsys):
    import main as main_mod

    bots = []

    def bot_factory(config_path=None):
        bot = _FakeBot(config_path)
        bots.append(bot)
        return bot

    fake_trading_bot = types.ModuleType("src.trading_bot")
    fake_trading_bot.TradingBot = bot_factory
    monkeypatch.setitem(sys.modules, "src.trading_bot", fake_trading_bot)

    realtime_calls = []
    fake_rt = types.ModuleType("src.realtime_engine")
    fake_rt.main = lambda: realtime_calls.append(True)
    monkeypatch.setitem(sys.modules, "src.realtime_engine", fake_rt)

    def run_main(*argv):
        monkeypatch.setattr(sys, "argv", ["main.py", *argv])
        main_mod.main()

    run_main("--realtime")
    assert realtime_calls == [True]
    run_main("--status")
    assert "AI FX Trading Tool - Status" in capsys.readouterr().out
    run_main("--notify-analysis")
    assert bots[-1].calls == ["notify"]
    run_main("--backtest", "--instrument", "USD_JPY")
    run_main("--backtest")  # all pairs -> summary table
    out = capsys.readouterr().out
    assert "サマリー" in out
    run_main("--epic", "USD_JPY", "--backtest")
    run_main("--fix-sltp")
    run_main("--trade-once")
    assert bots[-1].calls == ["trade_once"]
    run_main()
    assert bots[-1].calls == ["start"]
    run_main("--config", "x.yaml", "--status")
    assert bots[-1].config_path == "x.yaml"

    # status / fix-sltp / analyze with broker connect failure
    bot = _FakeBot()
    bot.broker.connect.return_value = False
    main_mod._show_status(bot)
    main_mod._fix_sltp(bot)
    main_mod._analyze_pair(bot, "USD_JPY")

    # fix-sltp with open trades
    bot = _FakeBot()
    bot._open_trades = {"USD_JPY": {"direction": "BUY", "stop_loss": 149.5,
                                    "take_profit": 151.0},
                        "EUR_USD": {"direction": "SELL", "stop_loss": 1.11,
                                    "take_profit": 1.09}}
    main_mod._fix_sltp(bot)
    assert bot.calls == ["fix"]
    assert "対象ポジション: 2件" in capsys.readouterr().out


def test_main_backtest_and_analyze(monkeypatch, capsys):
    import main as main_mod

    df = pd.DataFrame({"close": [150.0, 151.0]})
    fake_loader = types.ModuleType("src.data.csv_loader")
    fake_loader.load_csv = lambda path: df
    fake_loader.load_or_download = lambda inst, interval, years: df
    fake_loader.download_forex_data = lambda *a, **kw: df
    monkeypatch.setitem(sys.modules, "src.data.csv_loader", fake_loader)

    bot = _FakeBot()
    main_mod._run_backtest(bot, "USD_JPY", "HOUR_4", csv_path="x.csv")
    main_mod._run_backtest(bot, "USD_JPY", "DAY", download=True, years=1)
    main_mod._run_backtest(bot, None, "HOUR_4")  # multi-pair summary
    bot.run_backtest = lambda *a, **kw: None
    main_mod._run_backtest(bot, "USD_JPY", "HOUR_4")
    assert "サマリー" in capsys.readouterr().out

    # analyze: data present + signals + market info
    bot = _FakeBot()
    bot.data_manager.fetch_prices.return_value = df
    bot.tech_analyzer.add_all_indicators.return_value = df
    signal = MagicMock()
    signal.to_dict.return_value = {"direction": "BUY", "confidence": 80}
    bot.strategy_engine.analyze.return_value = [signal]
    bot.broker.get_market_info.return_value = {
        "bid": 150.0, "offer": 150.01, "spread": 0.01,
        "market_status": "Open"}
    main_mod._analyze_pair(bot, "USD_JPY")
    out = capsys.readouterr().out
    assert "Signal #1" in out and "Market Status" in out

    # analyze: no signals, no market info
    bot.strategy_engine.analyze.return_value = []
    bot.broker.get_market_info.return_value = {}
    main_mod._analyze_pair(bot, "USD_JPY")
    assert "No signals" in capsys.readouterr().out

    # analyze: primary data missing
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    main_mod._analyze_pair(bot, "USD_JPY")
    assert "No data available" in capsys.readouterr().out

"""Coverage tests for src/trading_bot.py (orchestrator, fully mocked).

No network, no real orders: broker/data/AI/notifier are MagicMocks and the
bot is built via object.__new__ except for the dedicated __init__ tests.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import src.trading_bot as tb
from src.app.runtime_state import RuntimeState
from src.strategies.pattern_detector import PatternType, SignalDirection
from src.strategies.strategy_engine import TradeSignal
from src.trading_bot import TradingBot


# ---------------------------------------------------------------- helpers

def make_df(n=5, close=150.0, with_atr=True):
    data = {
        "open": [close] * n, "high": [close + 0.5] * n,
        "low": [close - 0.5] * n, "close": [close] * n,
        "adx": [25.0] * n, "rsi": [55.0] * n,
        "sma_20": [149.0] * n, "sma_200": [145.0] * n,
        "bb_upper": [152.0] * n, "bb_lower": [148.0] * n,
    }
    if with_atr:
        data["atr"] = [0.5] * n
    return pd.DataFrame(data)


def make_signal(direction=SignalDirection.BUY, confidence=80.0,
                consensus=True, entry=150.0, sl=149.0, tp=152.0):
    sig = TradeSignal(
        epic="USD_JPY", pair_name="USD/JPY", direction=direction,
        entry_price=entry, stop_loss=sl, take_profit=tp,
        confidence=confidence, pattern=PatternType.DOUBLE_BOTTOM,
        timeframe="HOUR_4", reasoning="test reasoning",
        sources=["algo"], mtf_confirmed=True, ai_confirmed=True,
    )
    sig.consensus_confirmed = consensus
    return sig


def make_config():
    return SimpleNamespace(
        config={"logging": {"level": "INFO", "file": "x.log",
                            "trade_log": "y.log"}},
        is_live=False, data_source="saxo",
        env={"GEMINI_API_KEY": "", "DISCORD_WEBHOOK_URL": "",
             "LINE_NOTIFY_TOKEN": "", "LINE_CHANNEL_ACCESS_TOKEN": "",
             "LINE_USER_ID": "", "IMGBB_API_KEY": ""},
        indicators={}, pattern_recognition={},
        ai_analysis={"enabled": False, "budget": {}},
        consensus_config={}, groq_config={"daily_hard_limit": 10},
        risk_management={"max_currency_exposure_count": 3,
                         "max_positions_per_pair": 1,
                         "confidence_threshold_step": 5,
                         "adaptive": {}},
        execution={},
        active_pairs=["USD_JPY"],
        pair_configs={"USD_JPY": {"name": "USD/JPY", "pip_value": 0.01}},
        timeframes={"primary": "HOUR_4", "secondary": "HOUR",
                    "trend": "DAY"},
        confidence_threshold=60,
        backtesting={},
    )


def make_bot():
    bot = object.__new__(TradingBot)
    bot.config = make_config()

    broker = MagicMock()
    broker._use_oanda_api = False
    broker._paper_positions = {}
    broker._next_deal_id = 1
    broker._connected = True
    broker._paper_balance = 1_000_000
    broker.connect.return_value = True
    broker.get_account_info.return_value = {
        "account_name": "test", "balance": 1_000_000, "available": 900_000}
    broker.get_open_positions.return_value = pd.DataFrame()
    broker.get_positions.return_value = []
    broker.get_pip_value.return_value = 0.01
    broker._price_precision.return_value = 3
    broker.open_position.return_value = {
        "success": True, "deal_id": "D1", "level": 150.0}
    broker.close_position.return_value = {"success": True}
    broker.get_closed_trade.return_value = {
        "realized_pl": 5000.0, "exit_price": 151.0}
    broker._get_conversion_rate.return_value = 150.0
    bot.broker = broker

    bot.data_manager = MagicMock()
    bot.data_manager.fetch_prices.return_value = make_df()
    bot.data_manager.get_latest_price.return_value = {"mid": 151.0}

    bot.tech_analyzer = MagicMock()
    bot.tech_analyzer.add_all_indicators.side_effect = lambda df: df
    bot.tech_analyzer.add_atr.side_effect = (
        lambda df: df.assign(atr=0.5))

    bot.position_store = MagicMock()
    bot.position_store.get_open_positions.return_value = []
    bot.position_store.get_trade_history.return_value = []
    bot.position_store.get_position_by_deal_id.return_value = {}
    bot.position_store.get_next_deal_id.return_value = 7
    bot.position_store.has_open_position.return_value = False

    bot.pattern_detector = MagicMock()
    bot.ai_analyzer = None
    bot.strategy_engine = MagicMock()
    bot.strategy_engine.analyze.return_value = [make_signal()]
    bot.strategy_engine.last_ai_signal = None

    bot.groq_reviewer = MagicMock()
    bot.groq_reviewer.available = True
    bot.groq_reviewer.daily_count = 1
    bot.groq_reviewer.daily_limit = 10
    bot.groq_reviewer.get_directional_vote.return_value = {
        "direction": SignalDirection.BUY, "confidence": 80.0,
        "reasoning": "groq says buy"}
    bot.groq_reviewer.analyze_market_regime.return_value = {
        "regime": "trending", "volatility_level": "medium",
        "trend_strength": "strong", "risk_multiplier": 1.0,
        "confidence": 70, "reasoning": "trend"}
    bot.groq_reviewer.review_weekly_performance.return_value = {
        "approved": True, "final_threshold": 65,
        "reasoning": "ok", "warnings": ["careful"]}

    bot.sentiment_fetcher = MagicMock()
    bot.sentiment_fetcher.fetch_all.return_value = {}
    bot._last_sentiment = {}
    bot._last_sentiment_ts = 0.0

    rm = MagicMock()
    rm.can_trade.return_value = (True, "")
    rm.validate_signal.return_value = (True, "")
    rm.calculate_stop_loss.return_value = 149.0
    rm.calculate_take_profit.return_value = 152.0
    rm.calculate_trailing_stop.return_value = 149.5
    rm.calculate_position_size.return_value = SimpleNamespace(
        units=10000, lots=0.1, risk_amount=10000.0, risk_pct=1.0)
    rm.get_risk_summary.return_value = {
        "daily_pnl": 1000.0, "drawdown_pct": 1.0, "daily_trades": 2,
        "open_positions": 1,
        "adaptive": {"market_regime": "trending",
                     "recent_win_rate": 0.6}}
    rm.trailing_stop = True
    rm.state = SimpleNamespace(peak_balance=0, current_drawdown_pct=1.0)
    rm.adaptive.should_cooldown.return_value = (False, "")
    rm.adaptive.should_skip_pattern.return_value = (False, "")
    rm.adaptive.calculate_risk_multiplier.return_value = 1.0
    rm.adaptive.market_regime = SimpleNamespace(
        regime="trending", volatility_level="medium",
        trend_strength="strong", reasoning="trend", risk_multiplier=1.0)
    bot.risk_manager = rm

    bot.gemini_budget = MagicMock()
    bot.gemini_budget.can_call.return_value = (True, "")
    bot.gemini_budget.daily_count = 2
    bot.gemini_budget.daily_limit = 18

    bot.portfolio = MagicMock()
    bot.reconciliation = MagicMock()
    bot.reconciliation.reconcile_on_startup.return_value = {"errors": []}
    bot.notifier = MagicMock()
    bot.execution = MagicMock()
    bot.state = RuntimeState()
    bot.scheduler = MagicMock()
    bot.scheduler.next_4h_display.return_value = "12:00"
    bot.scheduler.current_4h_slot.return_value = "2026-12-21 08:00"
    bot.scheduler.is_new_4h_candle.return_value = True

    bot._running = False
    bot._open_trades = {}
    bot._cycle_log = {}
    bot._gemini_cache = bot.state.gemini_cache
    bot._dd_warned_levels = set()
    bot._prev_regime = ""
    bot._last_summary_date = ""
    bot._last_weekly_review_date = datetime.now().strftime("%Y-W%W")
    bot._position_eval_counter = 0
    return bot


def trade_info(direction="BUY", deal_id="D1", entry=150.0, sl=149.0,
               tp=152.0, size=10000):
    return {"deal_id": deal_id, "instrument": "USD_JPY",
            "pair_name": "USD/JPY", "direction": direction,
            "entry_price": entry, "stop_loss": sl, "take_profit": tp,
            "size": size, "pattern": "double_bottom",
            "opened_at": "2026-12-21T00:00:00"}


# ---------------------------------------------------------------- __init__

def _init_patches(bot_config, broker):
    store = MagicMock()
    store.get_open_positions.return_value = []
    return [
        patch.object(tb, "TradingConfig", return_value=bot_config),
        patch.object(tb, "setup_logging"),
        patch.object(tb, "create_broker", return_value=broker),
        patch.object(tb, "MarketDataManager"),
        patch.object(tb, "TechnicalAnalyzer"),
        patch.object(tb, "PositionStore", return_value=store),
        patch.object(tb, "PatternDetector"),
        patch.object(tb, "AIChartAnalyzer"),
        patch.object(tb, "StrategyEngine"),
        patch.object(tb, "RiskManager"),
        patch.object(tb, "GeminiBudgetService"),
        patch.object(tb, "PortfolioService"),
        patch.object(tb, "ReconciliationService"),
        patch.object(tb, "Notifier"),
        patch.object(tb, "ExecutionService"),
        patch("src.strategies.groq_reviewer.GroqReviewer"),
        patch("src.data.sentiment_fetcher.SentimentFetcher"),
    ]


def test_init_without_ai():
    cfg = make_config()
    broker = MagicMock()
    broker._use_oanda_api = False
    broker._paper_positions = {}
    patches = _init_patches(cfg, broker)
    for p in patches:
        p.start()
    try:
        bot = TradingBot()
    finally:
        for p in patches:
            p.stop()
    assert bot.ai_analyzer is None
    assert bot._open_trades == {}
    assert bot._running is False


def test_init_with_ai_enabled():
    cfg = make_config()
    cfg.ai_analysis = {"enabled": True, "budget": {}}
    cfg.env["GEMINI_API_KEY"] = "dummy"
    cfg.is_live = True
    broker = MagicMock()
    broker._use_oanda_api = False
    broker._paper_positions = {}
    patches = _init_patches(cfg, broker)
    for p in patches:
        p.start()
    try:
        bot = TradingBot("some/config.yaml")
    finally:
        for p in patches:
            p.stop()
    assert bot.ai_analyzer is not None


# ---------------------------------------------------------------- restore

def test_restore_oanda_positions():
    bot = make_bot()
    bot.broker._use_oanda_api = True
    bot.broker.get_positions.return_value = [
        {"instrument": "USD_JPY", "deal_id": "D1", "direction": "BUY",
         "open_time": "2026-12-21"},
        {"instrument": "USD_JPY", "deal_id": "D2", "direction": "SELL"},
    ]
    bot.position_store.get_position_by_deal_id.return_value = {
        "pattern": "channel", "confidence": 70, "signal_id": "S1",
        "is_fallback": 1}
    bot._restore_open_trades()
    assert len(bot._open_trades["USD_JPY"]) == 2
    assert bot._open_trades["USD_JPY"][0]["pattern"] == "channel"
    assert bot._open_trades["USD_JPY"][0]["is_fallback"] is True


def test_restore_oanda_error_swallowed():
    bot = make_bot()
    bot.broker._use_oanda_api = True
    bot.broker.get_positions.side_effect = RuntimeError("api down")
    bot._restore_open_trades()  # must not raise
    assert bot._open_trades == {}


def test_restore_paper_positions():
    bot = make_bot()
    bot.position_store.get_open_positions.return_value = [
        trade_info(), trade_info(deal_id="D2", direction="SELL")]
    bot._restore_open_trades()
    assert len(bot._open_trades["USD_JPY"]) == 2
    assert bot.broker._paper_positions["D1"]["direction"] == "BUY"
    assert bot.broker._next_deal_id == 7


def test_restore_paper_empty_and_error():
    bot = make_bot()
    bot._restore_open_trades()
    assert bot._open_trades == {}
    bot.position_store.get_open_positions.side_effect = RuntimeError("db")
    bot._restore_open_trades()
    assert bot._open_trades == {}


def test_has_open_position_both_modes():
    bot = make_bot()
    bot.position_store.has_open_position.return_value = True
    assert bot._has_open_position_in_log("USD_JPY") is True
    bot.broker._use_oanda_api = True
    assert bot._has_open_position_in_log("USD_JPY") is False
    bot._open_trades = {"USD_JPY": [trade_info()]}
    assert bot._has_open_position_in_log("USD_JPY") is True


# ---------------------------------------------------------------- helpers

def test_gemini_budget_helpers_and_properties():
    bot = make_bot()
    assert bot._gemini_budget_ok() is True
    bot.gemini_budget.can_call.return_value = (False, "limit")
    assert bot._gemini_budget_ok() is False
    bot._use_gemini_budget()
    bot.gemini_budget.consume.assert_called_once()
    assert bot._gemini_daily_count == 2
    assert bot._gemini_daily_limit == 18
    assert bot._next_4h_time == "12:00"
    bot._next_4h_time = "ignored"  # no-op setter
    assert bot._should_use_gemini("USD_JPY", [1]) is True
    assert bot._should_use_gemini("USD_JPY", []) is False


def test_is_market_closed_weekend_weekday_holiday(monkeypatch):
    sat = datetime(2026, 12, 19, 12, 0)   # Saturday
    sun = datetime(2026, 12, 20, 12, 0)   # Sunday
    mon = datetime(2026, 12, 21, 12, 0)   # Monday
    assert TradingBot._is_market_closed(sat)[0] is True
    assert TradingBot._is_market_closed(sun)[0] is True
    monkeypatch.setattr(tb, "_JPHOLIDAY_AVAILABLE", False)
    assert TradingBot._is_market_closed(mon) == (False, "")
    fake = MagicMock()
    fake.is_holiday.return_value = True
    fake.is_holiday_name.return_value = "元日"
    monkeypatch.setattr(tb, "_JPHOLIDAY_AVAILABLE", True)
    monkeypatch.setattr(tb, "jpholiday", fake, raising=False)
    closed, reason = TradingBot._is_market_closed(mon)
    assert closed and "元日" in reason
    fake.is_holiday_name.return_value = None
    assert "Japanese holiday" in TradingBot._is_market_closed(mon)[1]


# ---------------------------------------------------------------- start/stop

def test_start_connect_failure():
    bot = make_bot()
    bot.broker.connect.return_value = False
    bot.start()
    assert bot._running is False
    assert bot.state.safe_stop_reason


def test_start_success_runs_scheduler():
    bot = make_bot()
    bot.reconciliation.reconcile_on_startup.return_value = {
        "errors": ["mismatch"]}
    bot.start()
    bot.scheduler.run_loop.assert_called_once()
    kwargs = bot.scheduler.run_loop.call_args.kwargs
    assert kwargs["check_running"]() is False  # stop() ran in finally
    bot.broker.disconnect.assert_called()
    assert bot.risk_manager.state.peak_balance == 1_000_000


def test_start_keyboard_interrupt_and_fatal():
    bot = make_bot()
    bot.scheduler.run_loop.side_effect = KeyboardInterrupt
    bot.start()  # swallowed
    bot2 = make_bot()
    bot2.scheduler.run_loop.side_effect = RuntimeError("boom")
    bot2.start()
    bot2.notifier.alert.assert_called()


def test_start_no_account():
    bot = make_bot()
    bot.broker.get_account_info.return_value = {}
    bot.start()
    bot.scheduler.run_loop.assert_called_once()


def test_stop_and_status():
    bot = make_bot()
    bot._running = True
    status = bot.get_status()
    assert status["running"] is True
    assert status["mode"] == "PAPER"
    assert status["active_pairs"] == ["USD_JPY"]
    bot.config.is_live = True
    assert bot.get_status()["mode"] == "LIVE"
    bot.stop()
    assert bot._running is False
    bot.broker.disconnect.assert_called()


# ---------------------------------------------------------------- layers

def test_layers_delegate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bot = make_bot()
    bot._run_cycle_inner = MagicMock()
    bot._layer0_monitoring()
    bot._run_cycle_inner.assert_called_with(is_4h_candle=False)
    bot._layer1_entry_analysis()
    bot.gemini_budget.start_new_cycle.assert_called_once()
    assert (tmp_path / "data" / "ai_analysis_log.json").exists()


def test_layer2_monitor_and_account():
    bot = make_bot()
    bot.broker.get_open_positions.return_value = pd.DataFrame(
        {"dealId": ["D1"]})
    bot._monitor_positions = MagicMock()
    bot._layer2_position_management()
    bot._monitor_positions.assert_called_once()
    bot.portfolio.update_from_broker.assert_called()
    # error branch
    bot.broker.ensure_session.side_effect = RuntimeError("x")
    bot._layer2_position_management()  # swallowed


def test_daily_reset_sends_summary_for_yesterday():
    bot = make_bot()
    bot._send_daily_summary = MagicMock()
    bot.state.last_summary_date = "2000-01-01"
    bot._daily_reset()
    bot._send_daily_summary.assert_called_once_with("2000-01-01")
    bot._daily_reset()  # same day: no second send
    assert bot._send_daily_summary.call_count == 1


# ---------------------------------------------------------------- summary

def _history(pnls, date="2026-12-20"):
    return [{"closed_at": f"{date}T10:00:00", "pnl": p,
             "pair_name": "USD/JPY"} for p in pnls]


def test_daily_summary_full():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = (
        _history([5000, -2000, 3000]) +
        _history([999], date="2026-12-19"))
    bot.position_store.get_open_positions.return_value = [trade_info()]
    bot._last_sentiment = {"economic_calendar": [
        {"impact": "HIGH", "date": "12/22", "time": "22:30",
         "currency": "USD", "event": "CPI"},
        {"impact": "LOW", "date": "12/22", "time": "09:00",
         "currency": "JPY", "event": "x"},
    ]}
    bot._send_daily_summary("2026-12-20")
    bot.notifier.send.assert_called_once()
    msg = bot.notifier.send.call_args[0][1]
    assert "損益: +¥6,000" in msg
    assert "CPI" in msg


def test_daily_summary_no_trades_low_impact_calendar():
    bot = make_bot()
    bot._last_sentiment = {"economic_calendar": [
        {"impact": "LOW", "date": "12/22", "time": "09:00",
         "currency": "JPY", "event": "minutes"}]}
    bot.risk_manager.adaptive.market_regime = None
    bot._send_daily_summary("2026-12-20")
    msg = bot.notifier.send.call_args[0][1]
    assert "取引数: 0件" in msg
    assert "minutes" in msg


def test_daily_summary_error_swallowed():
    bot = make_bot()
    bot.position_store.get_trade_history.side_effect = RuntimeError("db")
    bot._send_daily_summary("2026-12-20")
    bot.notifier.send.assert_not_called()


# ---------------------------------------------------------------- weekly

def test_weekly_review_too_few_trades():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = _history([100] * 5)
    bot._weekly_threshold_review()
    bot.notifier.send.assert_not_called()


def test_weekly_review_pf_mid_keeps_threshold():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = _history(
        [120] * 10 + [-100] * 10)  # PF 1.2
    bot._weekly_threshold_review()
    bot.groq_reviewer.review_weekly_performance.assert_not_called()


def test_weekly_review_pf_high_approved():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = _history(
        [200] * 10 + [-100] * 10)  # PF 2.0
    bot._weekly_threshold_review()
    assert bot.config.confidence_threshold == 65
    bot.notifier.send.assert_called_once()


def test_weekly_review_pf_low_rejected_no_warnings():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = _history(
        [50] * 10 + [-100] * 10)  # PF 0.5
    bot.groq_reviewer.review_weekly_performance.return_value = {
        "approved": False, "final_threshold": 55,
        "reasoning": "wait", "warnings": []}
    bot._weekly_threshold_review()
    assert bot.config.confidence_threshold == 60
    bot.notifier.send.assert_called_once()


def test_weekly_review_no_losses_and_error():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = _history([100] * 12)
    bot._weekly_threshold_review()  # PF inf -> raise proposal
    assert bot.config.confidence_threshold == 65
    bot2 = make_bot()
    bot2.position_store.get_trade_history.side_effect = RuntimeError("db")
    bot2._weekly_threshold_review()  # swallowed


# ---------------------------------------------------------------- notify

def test_notify_analysis_result_buy_and_sell():
    bot = make_bot()
    bot.ai_analyzer = MagicMock()
    bot.ai_analyzer.generate_chart_image.return_value = b"png"
    bot._notify_analysis_result(
        "USD_JPY", "USD/JPY", [make_signal()], {"primary": make_df()})
    bot.notifier.send_with_chart.assert_called_once()
    kwargs = bot.notifier.send_with_chart.call_args.kwargs
    assert "トレード対象" in kwargs["message"]
    assert kwargs["chart_image"] == b"png"

    bot2 = make_bot()
    sig = make_signal(direction=SignalDirection.SELL, confidence=40.0)
    bot2._notify_analysis_result("EUR_USD", "EUR/USD", [sig], {})
    kwargs2 = bot2.notifier.send_with_chart.call_args.kwargs
    assert "信頼度不足" in kwargs2["message"]
    assert kwargs2["chart_image"] is None


def test_run_analysis_notify_paths():
    bot = make_bot()
    bot.broker.connect.return_value = False
    bot.run_analysis_notify()
    bot.strategy_engine.analyze.assert_not_called()

    bot = make_bot()
    bot.run_analysis_notify()
    bot.notifier.send_with_chart.assert_called_once()
    bot.broker.disconnect.assert_called_once()

    bot = make_bot()
    bot.strategy_engine.analyze.return_value = []
    bot.run_analysis_notify()
    bot.notifier.send_with_chart.assert_not_called()

    bot = make_bot()
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    bot.run_analysis_notify()  # no primary data
    bot.strategy_engine.analyze.assert_not_called()

    bot = make_bot()
    bot.data_manager.fetch_prices.side_effect = RuntimeError("api")
    bot.run_analysis_notify()  # per-pair error swallowed
    bot.broker.disconnect.assert_called_once()


def test_run_trade_once_paths():
    bot = make_bot()
    bot.broker.connect.return_value = False
    bot.run_trade_once()
    bot.broker.disconnect.assert_not_called()

    bot = make_bot()
    bot._trading_cycle = MagicMock()
    bot.run_trade_once()
    bot._trading_cycle.assert_called_once()
    assert bot.risk_manager.state.peak_balance == 1_000_000
    bot.broker.disconnect.assert_called_once()


# ---------------------------------------------------------------- cycle

def test_trading_cycle_market_closed(monkeypatch):
    bot = make_bot()
    monkeypatch.setattr(TradingBot, "_is_market_closed",
                        staticmethod(lambda now=None: (True, "Sunday")))
    bot._run_cycle_inner = MagicMock()
    bot._trading_cycle()
    bot._run_cycle_inner.assert_not_called()


def test_trading_cycle_open_4h_and_quick(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(TradingBot, "_is_market_closed",
                        staticmethod(lambda now=None: (False, "")))
    bot = make_bot()
    bot._run_cycle_inner = MagicMock()
    bot._trading_cycle()
    bot.gemini_budget.start_new_cycle.assert_called_once()
    bot._run_cycle_inner.assert_called_with(is_4h_candle=True)

    bot.scheduler.is_new_4h_candle.return_value = False
    bot._trading_cycle()
    bot._run_cycle_inner.assert_called_with(is_4h_candle=False)


def test_run_cycle_inner_full(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bot = make_bot()
    bot._monitor_positions = MagicMock()
    bot._update_market_regime = MagicMock()
    bot._analyze_and_trade = MagicMock()
    bot._run_cycle_inner(is_4h_candle=True)
    bot._analyze_and_trade.assert_called_once()
    assert bot.state.last_cycle_finished_at


def test_run_cycle_inner_blocks_and_dd_warning():
    bot = make_bot()
    bot.risk_manager.can_trade.return_value = (False, "daily loss")
    bot.risk_manager.adaptive.should_cooldown.return_value = (True, "cool")
    bot.broker.get_open_positions.return_value = pd.DataFrame(
        {"dealId": ["D1", "D2"]})
    bot.risk_manager.get_risk_summary.return_value = {
        "daily_pnl": -5000.0, "drawdown_pct": 8.0, "daily_trades": 3,
        "open_positions": 2, "adaptive": {}}
    bot._monitor_positions = MagicMock()
    bot._update_market_regime = MagicMock()
    bot._analyze_and_trade = MagicMock(side_effect=RuntimeError("pair"))
    bot._last_summary_date = "2000-01-01"
    bot._send_daily_summary = MagicMock()
    bot._run_cycle_inner(is_4h_candle=False)
    assert bot.notifier.drawdown_warning.call_count == 3
    bot._send_daily_summary.assert_called_once_with("2000-01-01")
    # recovery resets warned levels
    bot.risk_manager.get_risk_summary.return_value["drawdown_pct"] = 0.5
    bot._analyze_and_trade = MagicMock()
    bot._run_cycle_inner(is_4h_candle=False)
    assert bot._dd_warned_levels == set()


def test_run_cycle_inner_weekly_on_monday(monkeypatch):
    bot = make_bot()
    bot._monitor_positions = MagicMock()
    bot._update_market_regime = MagicMock()
    bot._analyze_and_trade = MagicMock()
    bot._weekly_threshold_review = MagicMock()
    bot._last_weekly_review_date = "1999-W01"

    class FakeDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 21, 10, 0)  # Monday

    monkeypatch.setattr(tb, "datetime", FakeDateTime)
    bot._run_cycle_inner(is_4h_candle=False)
    bot._weekly_threshold_review.assert_called_once()


def test_write_ai_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bot = make_bot()
    bot._cycle_log = {"USD_JPY": {"overall": {"direction": "BUY"}}}
    bot._write_ai_log()
    import json
    payload = json.loads(
        (tmp_path / "data" / "ai_analysis_log.json").read_text())
    assert payload["budget"]["gemini"]["daily_remaining"] == 16
    assert payload["budget"]["groq"]["daily_remaining"] == 9
    assert payload["regime"]["regime"] == "trending"
    # bad groq counters -> None handling
    bot.groq_reviewer.daily_count = "bad"
    bot.groq_reviewer.daily_limit = None
    bot.risk_manager.adaptive.market_regime = None
    bot._write_ai_log()
    payload = json.loads(
        (tmp_path / "data" / "ai_analysis_log.json").read_text())
    assert payload["budget"]["groq"]["daily_used"] is None


# ---------------------------------------------------------------- regime

def test_update_market_regime_cache_skip():
    bot = make_bot()
    import time as _t
    bot._last_regime_ts = _t.time()
    bot._update_market_regime()
    bot.data_manager.fetch_prices.assert_not_called()


def test_update_market_regime_empty_df():
    bot = make_bot()
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    bot._update_market_regime()
    bot.groq_reviewer.analyze_market_regime.assert_not_called()


def test_update_market_regime_change_notifies_and_adjusts():
    bot = make_bot()
    bot._prev_regime = "ranging"
    bot._adjust_open_positions_for_regime = MagicMock()
    bot._update_market_regime()
    assert bot._prev_regime == "trending"
    bot.notifier.regime_changed.assert_called_once()
    bot._adjust_open_positions_for_regime.assert_called_once_with("trending")
    assert bot.risk_manager.adaptive.market_regime.regime == "trending"
    bot.sentiment_fetcher.fetch_all.assert_called_once()


def test_update_market_regime_same_and_error():
    bot = make_bot()
    bot._prev_regime = "trending"
    bot._update_market_regime()
    bot.notifier.regime_changed.assert_not_called()
    bot2 = make_bot()
    bot2.data_manager.fetch_prices.side_effect = RuntimeError("api")
    bot2._update_market_regime()  # swallowed


# ---------------------------------------------------------------- analyze

def test_analyze_no_primary_data():
    bot = make_bot()
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.strategy_engine.analyze.assert_not_called()


def test_analyze_no_signals_records_cycle_log():
    bot = make_bot()
    bot.strategy_engine.analyze.return_value = []
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=False)
    log = bot._cycle_log["USD_JPY"]
    assert log["signals"] == []
    # groq BUY alone = 1 vote, no overall direction
    assert log["overall"]["direction"] == "NONE"


def test_analyze_not_4h_entry_gate():
    bot = make_bot()
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=False)
    bot.broker.open_position.assert_not_called()
    bot.notifier.send_with_chart.assert_called()  # analysis notify sent


def test_analyze_success_with_gemini():
    bot = make_bot()
    ai_sig = SimpleNamespace(
        is_valid=True, direction=SignalDirection.BUY, confidence=85.0,
        reasoning="gemini reasoning")
    bot.strategy_engine.last_ai_signal = ai_sig
    with patch.object(tb, "log_trade"):
        bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_called_once()
    assert bot._open_trades["USD_JPY"][0]["deal_id"] == "D1"
    assert bot._gemini_cache["USD_JPY"]["direction"] == "BUY"
    log = bot._cycle_log["USD_JPY"]
    assert log["overall"]["direction"] == "BUY"
    assert log["overall"]["agree_count"] == 3
    bot.gemini_budget.consume.assert_called_once()


def test_analyze_gemini_skips():
    # budget exhausted
    bot = make_bot()
    bot.gemini_budget.can_call.return_value = (False, "limit")
    with patch.object(tb, "log_trade"):
        bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    assert bot.strategy_engine.analyze.call_count == 1
    assert "上限" in bot._cycle_log["USD_JPY"]["gemini_status"]["skip_reason"]
    # no quick signals -> gemini not worth calling
    bot = make_bot()
    bot.strategy_engine.analyze.return_value = []
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    assert bot.strategy_engine.analyze.call_count == 1


def test_analyze_cached_gemini_vote():
    bot = make_bot()
    bot._gemini_cache["USD_JPY"] = {
        "direction": "BUY", "confidence": 77.0,
        "reasoning": "cached", "analyzed_at": "08:00"}
    with patch.object(tb, "log_trade"):
        bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=False)
    log = bot._cycle_log["USD_JPY"]
    assert log["gemini_vote"]["confidence"] == 77.0
    assert log["gemini_status"]["cached"] is True


def test_analyze_groq_unavailable_uses_cache():
    bot = make_bot()
    bot.groq_reviewer.available = False
    bot._groq_vote_cache = {"USD_JPY": {
        "direction": "SELL", "confidence": 66.0, "reasoning": "old"}}
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    assert bot._cycle_log["USD_JPY"]["groq_vote"]["direction"] == "SELL"
    bot.groq_reviewer.get_directional_vote.assert_not_called()


def test_analyze_max_positions_block():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()


def test_analyze_signal_filters():
    # consensus not reached
    bot = make_bot()
    bot.strategy_engine.analyze.return_value = [make_signal(consensus=False)]
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()
    # confidence below threshold
    bot = make_bot()
    bot.strategy_engine.analyze.return_value = [make_signal(confidence=50)]
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()
    # adaptive pattern skip, second signal viable
    bot = make_bot()
    bot.risk_manager.adaptive.should_skip_pattern.side_effect = [
        (True, "bad pattern"), (False, "")]
    bot.strategy_engine.analyze.return_value = [make_signal(), make_signal()]
    with patch.object(tb, "log_trade"):
        bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_called_once()


def test_analyze_validate_and_can_trade_reject():
    bot = make_bot()
    bot.risk_manager.validate_signal.return_value = (False, "rr too low")
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()
    bot = make_bot()
    bot.risk_manager.can_trade.return_value = (False, "max dd")
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()


def test_analyze_no_atr_and_ai_chart():
    bot = make_bot()
    bot.data_manager.fetch_prices.return_value = make_df(with_atr=False)
    bot.ai_analyzer = MagicMock()
    bot.ai_analyzer.generate_chart_image.return_value = b"png"
    with patch.object(tb, "log_trade"):
        bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.risk_manager.calculate_stop_loss.assert_not_called()
    bot.broker.open_position.assert_called_once()


def test_analyze_opposite_direction_rejected():
    bot = make_bot()
    bot.config.risk_management["max_positions_per_pair"] = 2
    bot._open_trades = {"USD_JPY": [trade_info(direction="SELL")]}
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()


# ---------------------------------------------------------------- execute

def test_execute_trade_success_and_failure():
    bot = make_bot()
    pos = SimpleNamespace(units=10000)
    with patch.object(tb, "log_trade") as log:
        bot._execute_trade("USD_JPY", "USD/JPY", make_signal(), pos,
                           chart_image=b"png", gemini_reasoning="why")
    assert bot._open_trades["USD_JPY"][0]["size"] == 10000
    bot.position_store.save_position.assert_called_once()
    log.assert_called_once()

    bot = make_bot()
    bot.broker.open_position.return_value = {
        "success": False, "reason": "rejected"}
    bot._execute_trade("USD_JPY", "USD/JPY", make_signal(), pos)
    assert bot._open_trades == {}


def test_execute_trade_zero_rr():
    bot = make_bot()
    sig = make_signal(entry=150.0, sl=150.0, tp=152.0)
    with patch.object(tb, "log_trade"):
        bot._execute_trade("USD_JPY", "USD/JPY", sig,
                           SimpleNamespace(units=1000))
    fields = bot.notifier.send_with_chart.call_args.kwargs["fields"]
    assert fields["R:R"] == "1:0.0"


# ---------------------------------------------------------------- close

def test_close_trade_info_paper():
    bot = make_bot()
    with patch.object(tb, "log_trade"):
        bot._close_trade_info("USD_JPY", trade_info())
    # exit 151 vs entry 150, 10000 units -> +10000 JPY
    bot.risk_manager.record_trade_result.assert_called_once()
    assert bot.risk_manager.record_trade_result.call_args.kwargs["pnl"] == 10000
    bot.position_store.close_position.assert_called_once()
    bot.broker.apply_trade_pnl.assert_called_once_with(10000)
    bot.notifier.trade_closed.assert_called_once()


def test_close_trade_info_oanda_actual():
    bot = make_bot()
    bot.broker._use_oanda_api = True
    with patch.object(tb, "log_trade"):
        bot._close_trade_info("USD_JPY", trade_info())
    kwargs = bot.risk_manager.record_trade_result.call_args.kwargs
    assert kwargs["pnl"] == 5000.0
    close_kwargs = bot.position_store.close_position.call_args.kwargs
    assert close_kwargs["exit_price"] == 151.0


def test_close_trade_info_price_fetch_fails():
    bot = make_bot()
    bot.data_manager.get_latest_price.side_effect = RuntimeError("api")
    with patch.object(tb, "log_trade"):
        bot._close_trade_info("EUR_USD", trade_info(direction="SELL"))
    kwargs = bot.risk_manager.record_trade_result.call_args.kwargs
    assert kwargs["pnl"] == 0.0


def test_estimate_closed_pnl_variants():
    bot = make_bot()
    assert bot._estimate_closed_pnl_paper_only(trade_info(), 151.0) == 10000
    assert bot._estimate_closed_pnl_paper_only(
        trade_info(direction="SELL"), 149.0) == 10000
    assert bot._estimate_closed_pnl_paper_only(trade_info(), 0) == 0.0
    assert bot._estimate_closed_pnl_paper_only(
        trade_info(entry=0), 151.0) == 0.0
    # non-JPY quote conversion
    info = trade_info()
    info["instrument"] = "EUR_USD"
    pnl = bot._estimate_closed_pnl_paper_only(info, 151.0)
    assert pnl == 10000 * 150.0
    # malformed trade_info -> 0.0 via except
    assert bot._estimate_closed_pnl_paper_only(
        {"instrument": None, "entry_price": "x", "size": 1}, 151.0) == 0.0


# ---------------------------------------------------------------- monitor

def test_monitor_empty_closes_all():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot._close_trade_info = MagicMock()
    bot._monitor_positions(pd.DataFrame())
    bot._close_trade_info.assert_called_once()
    assert bot._open_trades == {}


def test_monitor_detects_closed_by_deal_id():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info(deal_id="D1"),
                                    trade_info(deal_id="D2")]}
    bot._close_trade_info = MagicMock()
    bot.risk_manager.trailing_stop = False
    bot._monitor_positions(pd.DataFrame({"dealId": ["D2"]}))
    bot._close_trade_info.assert_called_once()
    assert bot._open_trades["USD_JPY"][0]["deal_id"] == "D2"


def test_monitor_trailing_stop_update():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.update_position.assert_called_once()
    assert bot._open_trades["USD_JPY"][0]["stop_loss"] == 149.5
    bot.position_store.update_position.assert_called_once()
    bot.notifier.sl_updated.assert_called_once()


def test_monitor_trailing_no_change_and_no_atr_column():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot.data_manager.fetch_prices.return_value = make_df(with_atr=False)
    bot.risk_manager.calculate_trailing_stop.return_value = 149.0
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.update_position.assert_not_called()
    bot.tech_analyzer.add_atr.assert_called()


def test_monitor_trailing_price_zero_and_error():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot.data_manager.get_latest_price.return_value = {"mid": 0}
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.update_position.assert_not_called()
    bot.data_manager.get_latest_price.side_effect = RuntimeError("api")
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))  # swallowed


def _layer2_bot(groq_dir, groq_conf=90.0, cached=None):
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot._position_eval_counter = 2  # next monitor = 3rd cycle -> eval
    bot.risk_manager.trailing_stop = False
    bot.groq_reviewer.get_directional_vote.return_value = {
        "direction": groq_dir, "confidence": groq_conf, "reasoning": ""}
    if cached:
        bot._gemini_cache["USD_JPY"] = cached
    return bot


def test_monitor_layer2_consensus_close():
    # NOTE: trading_bot calls decide_close() without phase=, so the real
    # ConsensusEngine always runs Phase 1 shadow mode and never closes.
    # Patch it here to exercise the close branch; see bug report.
    bot = _layer2_bot(SignalDirection.SELL, cached={
        "direction": "SELL", "confidence": 90.0})
    bot._close_trade_info = MagicMock()
    fake_engine = MagicMock()
    fake_engine.decide_close.return_value = SimpleNamespace(
        consensus_reached=True, direction=SignalDirection.SELL,
        summary="close")
    with patch("src.strategies.consensus_engine.ConsensusEngine",
               return_value=fake_engine):
        bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.close_position.assert_called_once_with("D1")
    bot._close_trade_info.assert_called_once()
    assert bot._open_trades == {}


def test_monitor_layer2_real_consensus_phase1_never_closes():
    # Regression guard for the phase bug above: with the real engine the
    # position is held even when both AIs vote opposite at 90%.
    bot = _layer2_bot(SignalDirection.SELL, cached={
        "direction": "SELL", "confidence": 90.0})
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.close_position.assert_not_called()
    assert "USD_JPY" in bot._open_trades


def test_monitor_layer2_hold():
    bot = _layer2_bot(SignalDirection.BUY, cached={
        "direction": "BUY", "confidence": 90.0})
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.close_position.assert_not_called()
    assert "USD_JPY" in bot._open_trades


def test_monitor_layer2_groq_unavailable_and_close_fail():
    bot = _layer2_bot(SignalDirection.SELL)
    bot.groq_reviewer.available = False
    bot.broker.close_position.return_value = {"success": False}
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    # no groq + no gemini cache -> hold, position remains
    assert "USD_JPY" in bot._open_trades


def test_monitor_layer2_empty_df_and_zero_price():
    bot = _layer2_bot(SignalDirection.SELL)
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.close_position.assert_not_called()

    bot = _layer2_bot(SignalDirection.SELL)
    bot.data_manager.get_latest_price.return_value = {"mid": 0}
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))
    bot.broker.close_position.assert_not_called()

    bot = _layer2_bot(SignalDirection.SELL)
    bot.data_manager.fetch_prices.side_effect = RuntimeError("api")
    bot._monitor_positions(pd.DataFrame({"dealId": ["D1"]}))  # swallowed


# ---------------------------------------------------------------- sltp fix

def test_fix_sltp_no_positions():
    bot = make_bot()
    bot.fix_open_positions_sltp()
    bot.data_manager.fetch_prices.assert_not_called()


def test_fix_sltp_with_positions():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot._update_market_regime = MagicMock()
    bot._adjust_open_positions_for_regime = MagicMock()
    bot.fix_open_positions_sltp()
    bot._adjust_open_positions_for_regime.assert_called_once_with("trending")


def test_adjust_regime_buy_improved_sell_not():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot.risk_manager.calculate_stop_loss.return_value = 149.8
    bot.risk_manager.calculate_take_profit.return_value = 153.0
    bot._adjust_open_positions_for_regime("trending")
    assert bot._open_trades["USD_JPY"][0]["stop_loss"] == 149.8
    assert bot._open_trades["USD_JPY"][0]["take_profit"] == 153.0
    bot.notifier.sl_updated.assert_called_once()

    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info(direction="SELL", sl=151.0,
                                              tp=148.0)]}
    bot.risk_manager.calculate_stop_loss.return_value = 151.5  # worse
    bot.risk_manager.calculate_take_profit.return_value = 147.0
    bot._adjust_open_positions_for_regime("volatile")
    # SL kept (only favourable moves), TP updated
    assert bot._open_trades["USD_JPY"][0]["stop_loss"] == 151.0
    assert bot._open_trades["USD_JPY"][0]["take_profit"] == 147.0
    bot.notifier.sl_updated.assert_not_called()


def test_adjust_regime_skips_and_errors():
    bot = make_bot()
    bot._adjust_open_positions_for_regime("trending")  # no trades
    bot._open_trades = {"USD_JPY": [
        trade_info(entry=0),                      # no entry -> skip
        trade_info(deal_id=""),                   # no deal -> skip
        trade_info(deal_id="D3"),                 # empty df -> skip
    ]}
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    bot._adjust_open_positions_for_regime("trending")
    bot.broker.update_position.assert_not_called()

    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot.data_manager.fetch_prices.return_value = make_df(with_atr=False)
    bot.tech_analyzer.add_atr.side_effect = lambda df: df.assign(atr=0.0)
    bot._adjust_open_positions_for_regime("trending")  # atr 0 -> skip
    bot.broker.update_position.assert_not_called()

    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info()]}
    bot.data_manager.fetch_prices.side_effect = RuntimeError("api")
    bot._adjust_open_positions_for_regime("trending")  # swallowed


# ---------------------------------------------------------------- backtest

def _fake_bt_result():
    return SimpleNamespace(
        total_trades=10, winning_trades=6, losing_trades=4,
        win_rate=0.6, total_pnl=50000.0, avg_win=15000.0,
        avg_loss=-10000.0, profit_factor=1.5, sharpe_ratio=1.2,
        max_drawdown_pct=5.0, max_consecutive_wins=3,
        max_consecutive_losses=2,
        meets_criteria=lambda: True,
        summary=lambda: {"total_trades": 10, "total_pnl": 50000.0},
    )


def test_run_backtest_external_df(capsys):
    bot = make_bot()
    idx = pd.date_range("2026-01-01", periods=150, freq="4h")
    df = make_df(n=150)
    df.index = idx
    pat = SimpleNamespace(
        is_valid=True, confidence=80.0,
        pattern=PatternType.DOUBLE_BOTTOM,
        direction=SignalDirection.BUY,
        entry_price=150.0, stop_loss=149.0, take_profit=152.0)
    bot.pattern_detector.detect_all_patterns.return_value = [pat]
    engine = MagicMock()
    engine.run.return_value = _fake_bt_result()
    with patch("src.models.backtest_engine.BacktestEngine",
               return_value=engine):
        result = bot.run_backtest("USD_JPY", external_df=df)
    assert result["total_trades"] == 10
    assert "fixed_comparison" in result
    assert "バックテスト結果" in capsys.readouterr().out
    # dedup: pattern every bar but gap 20 -> few signals
    signals_arg = engine.run.call_args_list[0][0][1]
    assert 1 <= len(signals_arg) <= 4


def test_run_backtest_api_fetch_and_empty():
    bot = make_bot()
    bot.broker._connected = False
    bot.data_manager.fetch_prices.return_value = pd.DataFrame()
    assert bot.run_backtest("USD_JPY") == {}
    bot.broker.connect.assert_called_once()


def test_run_backtest_low_confidence_patterns_filtered(capsys):
    bot = make_bot()
    idx = pd.date_range("2026-01-01", periods=120, freq="4h")
    df = make_df(n=120)
    df.index = idx
    weak = SimpleNamespace(
        is_valid=True, confidence=30.0,
        pattern=PatternType.DOUBLE_BOTTOM,
        direction=SignalDirection.BUY,
        entry_price=150.0, stop_loss=149.0, take_profit=152.0)
    invalid = SimpleNamespace(
        is_valid=False, confidence=90.0,
        pattern=PatternType.CHANNEL_BREAKOUT,
        direction=SignalDirection.SELL,
        entry_price=150.0, stop_loss=151.0, take_profit=148.0)
    bot.pattern_detector.detect_all_patterns.return_value = [weak, invalid]
    engine = MagicMock()
    engine.run.return_value = _fake_bt_result()
    with patch("src.models.backtest_engine.BacktestEngine",
               return_value=engine):
        bot.run_backtest("USD_JPY", external_df=df,
                         confidence_threshold=50)
    assert engine.run.call_args_list[0][0][1] == []


def test_weekly_review_regime_attr_error_tolerated():
    bot = make_bot()
    bot.position_store.get_trade_history.return_value = _history(
        [200] * 10 + [-100] * 10)
    # missing volatility_level/trend_strength -> except branch
    bot.risk_manager.adaptive.market_regime = SimpleNamespace(regime="x")
    bot._weekly_threshold_review()
    bot.notifier.send.assert_called_once()


def test_write_ai_log_failure_swallowed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bot = make_bot()
    bot._cycle_log = {"bad": object()}  # not JSON serializable
    bot._write_ai_log()  # must not raise


def test_analyze_final_duplicate_check_blocks():
    bot = make_bot()
    bot.ai_analyzer = MagicMock()

    calls = {"n": 0}

    def add_position(*args, **kwargs):
        # 1st call is the analysis notification; add the position only
        # during execution prep so the final duplicate check sees it.
        calls["n"] += 1
        if calls["n"] >= 2:
            bot._open_trades["USD_JPY"] = [trade_info()]
        return b"png"

    bot.ai_analyzer.generate_chart_image.side_effect = add_position
    bot._analyze_and_trade("USD_JPY", 1_000_000, is_4h_candle=True)
    bot.broker.open_position.assert_not_called()


def test_monitor_all_closed_by_deal_id_removes_pair():
    bot = make_bot()
    bot._open_trades = {"USD_JPY": [trade_info(deal_id="D1")]}
    bot._close_trade_info = MagicMock()
    bot._monitor_positions(pd.DataFrame({"dealId": ["OTHER"]}))
    bot._close_trade_info.assert_called_once()
    assert bot._open_trades == {}


def test_monitor_layer2_eval_no_open_trades():
    bot = make_bot()
    bot._position_eval_counter = 2
    bot._open_trades = {}
    bot._monitor_positions(pd.DataFrame({"dealId": ["D9"]}))
    bot.broker.close_position.assert_not_called()

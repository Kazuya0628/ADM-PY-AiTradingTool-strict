"""Coverage tests: divergence_checker, src.data.*, src.domain.*.

Synthetic data only; HTTP / yfinance are mocked. No network.
"""

from __future__ import annotations

import json
import sys
import types
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src import divergence_checker as dc
from src.data import csv_loader
from src.data.fetchers import market as fetcher_mod
from src.data.fetchers.market import MarketDataFetcher
from src.data.indicators import TechnicalAnalyzer
from src.data.market_data import MarketDataManager
from src.data.processors.indicators import TechnicalIndicators
from src.data.sentiment_fetcher import SentimentFetcher
from src.domain.enums import (
    ConsensusMode,
    GeminiSkipReason,
    Phase,
    RunMode,
    VoteSource,
)
from src.domain.models import (
    ConsensusResult,
    ConsensusVote,
    OrderIntent,
    PatternSignalResult,
    SignalCandidate,
)
from src.strategies.pattern_detector import SignalDirection


def ohlcv(n=250, start=150.0, drift=0.001, freq="4h"):
    idx = pd.date_range("2024-01-01", periods=n, freq=freq)
    close = start * np.cumprod(np.full(n, 1 + drift))
    return pd.DataFrame({
        "open": close * 0.999, "high": close * 1.002,
        "low": close * 0.998, "close": close,
        "volume": np.arange(1000, 1000 + n),
    }, index=idx)


# ── divergence_checker ──────────────────────────────────────────────

def write_log(tmp_path, lines):
    p = tmp_path / "trades.log"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def trade_line(pair, direction, entry, sl, tp, exit_, pnl):
    return [
        f"2026-01-01 00:00 | OPEN|{pair}|{direction}|entry={entry}|sl={sl}"
        f"|tp={tp}|size=1000|pattern=flag",
        f"2026-01-01 04:00 | CLOSE|{pair}|exit={exit_}|pnl={pnl}",
    ]


class TestParseTradeLog:
    def test_missing_file(self, tmp_path):
        assert dc.parse_trade_log(str(tmp_path / "nope.log")) == {}

    def test_buy_tp_sell_sl_manual_and_junk(self, tmp_path):
        lines = ["garbage without separator", "2026-01-01 | SOMETHING|else"]
        lines += trade_line("USD/JPY", "BUY", 150.0, 149.5, 151.0, 151.2, 1200)
        lines += trade_line("EUR/USD", "SELL", 1.10, 1.11, 1.09, 1.11, -500)
        lines += trade_line("GBP/JPY", "SELL", 190.0, 190.5, 189.0, 190.2, -200)
        lines += trade_line("USD/JPY", "BUY", 150.0, 149.5, 151.0, 149.4, -600)
        # CLOSE with no matching OPEN, and short OPEN line: ignored
        lines.append("2026-01-02 00:00 | CLOSE|AUD/USD|exit=0.66|pnl=10")
        lines.append("2026-01-02 00:00 | OPEN|AUD/USD|BUY")
        result = dc.parse_trade_log(write_log(tmp_path, lines))
        usd = result["USD_JPY"]
        assert len(usd) == 2
        assert usd[0]["exit_reason"] == "tp" and usd[0]["is_win"]
        assert usd[0]["pnl_pips"] == pytest.approx(120.0)
        assert usd[1]["exit_reason"] == "sl" and not usd[1]["is_win"]
        eur = result["EUR_USD"][0]
        assert eur["exit_reason"] == "sl"
        assert eur["pnl_pips"] == pytest.approx(-100.0)
        assert result["GBP_JPY"][0]["exit_reason"] == "manual"
        assert "AUD_USD" not in result

    def test_sell_tp_and_buy_manual(self, tmp_path):
        lines = trade_line("EUR/USD", "SELL", 1.10, 1.11, 1.09, 1.085, 750)
        lines += trade_line("USD/JPY", "BUY", 150.0, 149.5, 151.0, 150.3, 300)
        result = dc.parse_trade_log(write_log(tmp_path, lines))
        assert result["EUR_USD"][0]["exit_reason"] == "tp"
        assert result["USD_JPY"][0]["exit_reason"] == "manual"


class TestForwardMetrics:
    def test_empty(self):
        m = dc.calculate_forward_metrics([])
        assert m.total_trades == 0 and m.win_rate == 0.0
        assert m.profit_factor == float("inf")

    def test_mixed(self):
        trades = [{"instrument": "USD_JPY", "pnl": p}
                  for p in [1000, -500, -300, -200, 800, 0]]
        m = dc.calculate_forward_metrics(trades)
        assert (m.wins, m.losses, m.total_trades) == (3, 3, 6)
        assert m.total_pnl == 800
        assert m.win_rate == pytest.approx(50.0)
        assert m.profit_factor == pytest.approx(1.8)
        assert m.max_consecutive_losses == 3
        assert m.avg_win == pytest.approx(600.0)
        assert m.avg_loss == pytest.approx(-1000 / 3)
        assert m.max_drawdown_pct > 0

    def test_all_wins_no_losses(self):
        m = dc.calculate_forward_metrics(
            [{"instrument": "EUR_USD", "pnl": 100}] * 3)
        assert m.avg_loss == 0.0 and m.max_consecutive_losses == 0


def make_metrics(**kw):
    m = dc.ForwardMetrics(instrument="USD_JPY", total_trades=20,
                          wins=10, losses=10, gross_profit=1000,
                          gross_loss=-1000, max_drawdown_pct=5.0,
                          max_consecutive_losses=5, total_pnl=0)
    for k, v in kw.items():
        setattr(m, k, v)
    return m


BASE = {"win_rate": 60.0, "profit_factor": 2.5, "max_drawdown_pct": 10.0,
        "max_consecutive_losses": 10}


class TestCheckDivergence:
    def test_too_few_trades(self):
        assert dc.check_divergence(make_metrics(total_trades=5), BASE) == []

    def test_healthy_no_alerts(self):
        m = make_metrics(wins=13, losses=7, gross_profit=2600,
                         gross_loss=-1000)
        assert dc.check_divergence(m, BASE) == []

    def test_all_warning_alerts(self):
        # wr 50 (diff 10 -> no), adjust: wins 8/20=40 diff20 WARNING
        m = make_metrics(wins=8, losses=12, gross_profit=1100,
                         gross_loss=-1000, max_drawdown_pct=18.0,
                         max_consecutive_losses=18)
        alerts = dc.check_divergence(m, BASE)
        assert {a.metric for a in alerts} == {
            "Win Rate", "Profit Factor", "Max Drawdown",
            "Consecutive Losses"}
        assert all(a.severity == "WARNING" for a in alerts)
        assert all(a.message for a in alerts)

    def test_all_critical_alerts(self):
        m = make_metrics(wins=2, losses=18, gross_profit=100,
                         gross_loss=-2000, max_drawdown_pct=35.0,
                         max_consecutive_losses=25)
        alerts = dc.check_divergence(m, BASE)
        assert len(alerts) == 4
        assert all(a.severity == "CRITICAL" for a in alerts)

    def test_custom_thresholds_and_zero_baseline(self):
        m = make_metrics()
        zero = {"win_rate": 0, "profit_factor": 0, "max_drawdown_pct": 0,
                "max_consecutive_losses": 0}
        assert dc.check_divergence(m, zero) == []
        lax = dict(dc.THRESHOLDS, win_rate_drop=100.0)
        assert all(a.metric != "Win Rate"
                   for a in dc.check_divergence(m, BASE, lax))


class TestReport:
    def test_all_clear_and_no_trades(self):
        metrics = {"USD_JPY": dc.ForwardMetrics(instrument="USD_JPY"),
                   "EUR_USD": make_metrics()}
        metrics["EUR_USD"].instrument = "EUR_USD"
        report = dc.generate_report(metrics, {"USD_JPY": [], "EUR_USD": []})
        assert "ALL CLEAR" in report
        assert "No completed trades yet" in report
        assert "within expected range" in report

    def test_warning_and_critical_recommendations(self):
        alert_w = dc.DivergenceAlert("USD_JPY", "Win Rate", "WARNING",
                                     60, 40, 20, "warn msg")
        alert_c = dc.DivergenceAlert("USD_JPY", "Profit Factor", "CRITICAL",
                                     2.5, 0.5, 80, "crit msg")
        m = {"USD_JPY": make_metrics()}
        r = dc.generate_report(m, {"USD_JPY": [alert_w]})
        assert "[WARNING] warn msg" in r and "Monitor closely" in r
        r = dc.generate_report(m, {"USD_JPY": [alert_w, alert_c]})
        assert "[CRITICAL] crit msg" in r and "pausing trading" in r

    def test_status_icon_all_branches(self):
        assert dc._status_icon(10, 0, True, 15) == "N/A"
        assert dc._status_icon(70, 60, True, 15) == "OK(+)"
        assert dc._status_icon(55, 60, True, 15) == "OK"
        assert dc._status_icon(48, 60, True, 15) == "WARN"
        assert dc._status_icon(30, 60, True, 15) == "CRIT"
        assert dc._status_icon(5, 10, False, 50) == "OK(+)"
        assert dc._status_icon(12, 10, False, 50) == "OK"
        assert dc._status_icon(17, 10, False, 50) == "WARN"
        assert dc._status_icon(30, 10, False, 50) == "CRIT"


class TestRunCheckAndMain:
    def _log(self, tmp_path):
        lines = []
        for i in range(12):
            lines += trade_line("USD/JPY", "BUY", 150.0, 149.5, 151.0,
                                149.4, -600)
        return write_log(tmp_path, lines)

    def test_run_check(self, tmp_path):
        result = dc.run_check(log_path=self._log(tmp_path))
        assert result["metrics"]["USD_JPY"]["total_trades"] == 12
        assert result["metrics"]["EUR_USD"]["total_trades"] == 0
        assert result["alerts"]["USD_JPY"]
        assert "Divergence Report" in result["report"]

    def test_run_check_notify(self, tmp_path, monkeypatch):
        seen = {}
        monkeypatch.setattr(dc, "_send_notification_report",
                            lambda r, a: seen.update(report=r, alerts=a))
        dc.run_check(log_path=self._log(tmp_path), send_notification=True)
        assert "report" in seen

    def test_send_notification_report_titles(self, monkeypatch):
        sent = []

        class FakeNotifier:
            def __init__(self, **kw):
                sent.append(kw)

            def send(self, title, message):
                sent.append((title, message))

        fake = types.ModuleType("src.utils.notifier")
        fake.Notifier = FakeNotifier
        monkeypatch.setitem(sys.modules, "src.utils.notifier", fake)
        crit = dc.DivergenceAlert("USD_JPY", "PF", "CRITICAL", 1, 0, 0, "m")
        warn = dc.DivergenceAlert("USD_JPY", "WR", "WARNING", 1, 0, 0, "m")
        dc._send_notification_report("r", {"USD_JPY": [crit]})
        dc._send_notification_report("r", {"USD_JPY": [warn]})
        dc._send_notification_report("r", {"USD_JPY": []})
        titles = [s[0] for s in sent if isinstance(s, tuple)]
        assert titles == ["DIVERGENCE ALERT: 1 CRITICAL",
                          "Divergence Check: 1 warnings",
                          "Divergence Check: All Clear"]

    def test_main_json_and_plain(self, tmp_path, monkeypatch, capsys):
        log = self._log(tmp_path)
        monkeypatch.setattr(sys, "argv", ["x", "--log", log, "--json"])
        dc.main()
        out = json.loads(capsys.readouterr().out)
        assert "metrics" in out and "report" not in out
        monkeypatch.setattr(sys, "argv", ["x", "--log", log])
        dc.main()
        assert "Divergence Report" in capsys.readouterr().out


# ── csv_loader ──────────────────────────────────────────────────────

def fake_yfinance(df_by_interval=None, raise_exc=None):
    mod = types.ModuleType("yfinance")

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, period=None, interval=None):
            if raise_exc:
                raise raise_exc
            return (df_by_interval or {}).get(interval, pd.DataFrame())

    mod.Ticker = Ticker
    return mod


def yahoo_df(n=48, tz=False):
    idx = pd.date_range("2024-01-01", periods=n, freq="1h",
                        tz="UTC" if tz else None)
    close = np.linspace(150, 151, n)
    return pd.DataFrame({"Open": close, "High": close + 0.1,
                         "Low": close - 0.1, "Close": close,
                         "Volume": 100}, index=idx)


class TestCsvLoader:
    def test_download_4h_resamples_and_saves(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "yfinance",
                            fake_yfinance({"1h": yahoo_df(48)}))
        monkeypatch.setattr(csv_loader, "DATA_DIR", tmp_path)
        df = csv_loader.download_forex_data("USD_JPY", years=1, interval="4h")
        assert len(df) == 12
        assert list(df.columns) == ["open", "high", "low", "close", "volume"]
        assert (tmp_path / "USD_JPY_4h.csv").exists()

    def test_download_daily_and_hourly_no_save(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance(
            {"1d": yahoo_df(10), "1h": yahoo_df(10)}))
        assert len(csv_loader.download_forex_data(
            "EUR_USD", interval="DAY", save=False)) == 10
        assert len(csv_loader.download_forex_data(
            "EUR_USD", interval="HOUR", save=False)) == 10

    def test_download_errors(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "yfinance", fake_yfinance({}))
        assert csv_loader.download_forex_data("XXX_YYY").empty
        assert csv_loader.download_forex_data("USD_JPY", interval="5m").empty
        assert csv_loader.download_forex_data("USD_JPY", interval="4h").empty
        monkeypatch.setitem(sys.modules, "yfinance",
                            fake_yfinance(raise_exc=RuntimeError("boom")))
        assert csv_loader.download_forex_data("USD_JPY").empty
        monkeypatch.setitem(sys.modules, "yfinance", None)
        assert csv_loader.download_forex_data("USD_JPY").empty

    def test_download_empty_after_standardize(self, monkeypatch):
        bad = yahoo_df(5).drop(columns=["Close"])
        monkeypatch.setitem(sys.modules, "yfinance",
                            fake_yfinance({"1d": bad}))
        assert csv_loader.download_forex_data(
            "USD_JPY", interval="1d", save=False).empty

    def test_load_csv_standard_and_explicit(self, tmp_path):
        p = tmp_path / "d.csv"
        ohlcv(10).to_csv(p, index_label="datetime")
        df = csv_loader.load_csv(str(p))
        assert len(df) == 10 and isinstance(df.index, pd.DatetimeIndex)
        df2 = csv_loader.load_csv(str(p), date_column="datetime",
                                  date_format="%Y-%m-%d %H:%M:%S")
        assert len(df2) == 10

    def test_load_csv_capitalized_and_first_column_date(self, tmp_path):
        p = tmp_path / "d.csv"
        pd.DataFrame({
            "when": pd.date_range("2024-01-01", periods=5, freq="1D"),
            "Open": 1.0, "High": 2.0, "Low": 0.5, "Close": 1.5,
        }).to_csv(p, index=False)
        df = csv_loader.load_csv(str(p))
        assert len(df) == 5 and df["volume"].eq(0).all()

    def test_load_csv_failures(self, tmp_path):
        assert csv_loader.load_csv(str(tmp_path / "no.csv")).empty
        p = tmp_path / "bad.csv"
        p.write_text("a,b\n1,2\n")  # missing OHLC
        assert csv_loader.load_csv(str(p)).empty
        empty = tmp_path / "empty.csv"
        empty.write_text("")
        assert csv_loader.load_csv(str(empty)).empty
        assert csv_loader.load_csv(str(tmp_path)).empty  # directory

    def test_load_or_download_cache_and_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setattr(csv_loader, "DATA_DIR", tmp_path)
        ohlcv(8).to_csv(tmp_path / "USD_JPY_4h.csv", index_label="datetime")
        assert len(csv_loader.load_or_download("USD_JPY")) == 8
        # empty cache file -> falls through to download
        (tmp_path / "EUR_USD_4h.csv").write_text("a,b\n1,2\n")
        monkeypatch.setattr(csv_loader, "download_forex_data",
                            lambda *a, **k: ohlcv(3))
        assert len(csv_loader.load_or_download("EUR_USD")) == 3
        assert len(csv_loader.load_or_download("GBP_JPY")) == 3

    def test_standardize_variants(self):
        assert csv_loader._standardize_columns(pd.DataFrame()).empty
        df = csv_loader._standardize_columns(yahoo_df(5, tz=True))
        assert df.index.tz is None
        no_vol = yahoo_df(5).drop(columns=["Volume"])
        assert csv_loader._standardize_columns(no_vol)["volume"].eq(0).all()
        str_idx = yahoo_df(5)
        str_idx.index = [str(t) for t in str_idx.index]
        assert isinstance(csv_loader._standardize_columns(str_idx).index,
                          pd.DatetimeIndex)
        assert csv_loader._standardize_columns(
            yahoo_df(5).drop(columns=["Open"])).empty

    def test_resample_empty_and_save(self, tmp_path, monkeypatch):
        assert csv_loader._resample_to_4h(pd.DataFrame()).empty
        monkeypatch.setattr(csv_loader, "DATA_DIR", tmp_path / "sub")
        csv_loader._save_csv(ohlcv(4), "USD_JPY", "4h")
        assert (tmp_path / "sub" / "USD_JPY_4h.csv").exists()


# ── sentiment_fetcher ───────────────────────────────────────────────

class FakeResp:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload


def fetcher_with(resp=None, exc=None):
    f = SentimentFetcher(timeout=1)
    if exc:
        f._session.get = MagicMock(side_effect=exc)
    else:
        f._session.get = MagicMock(return_value=resp)
    return f


class TestSentiment:
    def test_calendar_filters_and_sorts(self):
        now = datetime.now(timezone.utc)
        def ev(hours, country="USD", impact="High", title="CPI"):
            return {"country": country, "impact": impact, "title": title,
                    "date": (now + timedelta(hours=hours)).isoformat(),
                    "forecast": "1", "previous": None}
        payload = [ev(30, title="Later"), ev(5, title="Soon"),
                   ev(5, country="AUD"), ev(5, impact="Low"),
                   ev(-5), ev(24 * 10), {**ev(5), "date": "not-a-date"},
                   {**ev(6, country="jpy"), "date":
                    (now + timedelta(hours=6)).replace(tzinfo=None).isoformat()}]
        events = fetcher_with(FakeResp(200, payload)).fetch_economic_calendar(3)
        assert [e["event"] for e in events] == ["Soon", "CPI", "Later"]
        assert events[0]["previous"] == "N/A"
        assert events[0]["time"].endswith("UTC")

    def test_calendar_http_error_and_exception(self):
        assert fetcher_with(FakeResp(500)).fetch_economic_calendar() == []
        assert fetcher_with(exc=RuntimeError("x")).fetch_economic_calendar() == []

    def test_reddit_sort_and_errors(self):
        now_ts = datetime.now(timezone.utc).timestamp()
        payload = {"data": {"children": [
            {"data": {"title": "a" * 200, "score": 5, "num_comments": 1,
                      "created_utc": now_ts - 3600}},
            {"data": {"title": "hot", "score": 99, "num_comments": 3,
                      "created_utc": 0}},
        ]}}
        posts = fetcher_with(FakeResp(200, payload)).fetch_reddit_forex()
        assert posts[0]["title"] == "hot" and posts[0]["age_hours"] == 99
        assert len(posts[1]["title"]) == 120
        assert fetcher_with(FakeResp(403)).fetch_reddit_forex() == []
        assert fetcher_with(exc=ValueError("x")).fetch_reddit_forex() == []

    def test_news_new_and_old_format(self, monkeypatch):
        now = datetime.now(timezone.utc)
        news = [
            {"content": {"title": "new fmt",
                         "provider": {"displayName": "Reuters"},
                         "pubDate": now.isoformat().replace("+00:00", "Z")}},
            {"title": "old fmt", "publisher": "Bloomberg",
             "providerPublishTime": now.timestamp() - 7200},
            {"title": "too old", "publisher": "X",
             "providerPublishTime": now.timestamp() - 100 * 3600},
            {"content": {"title": "", "pubDate": "garbage"}},
            {"content": {"title": "bad date kept",
                         "pubDate": "garbage-date"}},
        ]
        mod = types.ModuleType("yfinance")
        mod.Ticker = lambda sym: types.SimpleNamespace(news=news)
        monkeypatch.setitem(sys.modules, "yfinance", mod)
        result = SentimentFetcher().fetch_fx_news(["USD_JPY", "XXX_YYY"])
        titles = [a["title"] for a in result["USD_JPY"]]
        # bad-date item: pub_ts stays 0 -> age 99h -> skipped
        assert titles == ["new fmt", "old fmt"]
        assert result["USD_JPY"][0]["publisher"] == "Reuters"

    def test_news_errors(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "yfinance", None)
        assert SentimentFetcher().fetch_fx_news(["USD_JPY"]) == {}
        mod = types.ModuleType("yfinance")
        def boom(sym):
            raise RuntimeError("nope")
        mod.Ticker = boom
        monkeypatch.setitem(sys.modules, "yfinance", mod)
        assert SentimentFetcher().fetch_fx_news(["USD_JPY"]) == {}
        mod.Ticker = lambda sym: types.SimpleNamespace(news=None)
        assert SentimentFetcher().fetch_fx_news(["USD_JPY"]) == {}

    def test_fetch_all(self, monkeypatch):
        f = SentimentFetcher()
        monkeypatch.setattr(f, "fetch_fx_news", lambda i: {"USD_JPY": [1]})
        monkeypatch.setattr(f, "fetch_economic_calendar", lambda days_ahead: [1, 2])
        monkeypatch.setattr(f, "fetch_reddit_forex", lambda limit: [1])
        result = f.fetch_all(["USD_JPY"])
        assert set(result) == {"fx_news", "economic_calendar", "reddit",
                               "fetched_at"}


# ── market_data ─────────────────────────────────────────────────────

class FakeBroker:
    def __init__(self):
        self.calls = 0
        self.info = {"bid": 150.0, "offer": 150.02}

    def get_historical_prices(self, instrument, resolution, num_points):
        self.calls += 1
        if instrument == "EMPTY":
            return pd.DataFrame()
        return ohlcv(10)

    def get_market_info(self, instrument):
        return self.info


class TestMarketData:
    def test_fetch_cache_and_expiry(self, tmp_path):
        broker = FakeBroker()
        mgr = MarketDataManager(broker, data_dir=str(tmp_path))
        df = mgr.fetch_prices("USD_JPY")
        assert len(df) == 10 and broker.calls == 1
        mgr.fetch_prices("USD_JPY")  # cache hit
        assert broker.calls == 1
        df._fetch_time = datetime.now() - timedelta(seconds=600)
        mgr.fetch_prices("USD_JPY")  # stale -> refetch
        assert broker.calls == 2
        mgr.fetch_prices("USD_JPY", use_cache=False)
        assert broker.calls == 3
        assert mgr.fetch_prices("EMPTY").empty

    def test_multi_timeframe(self, tmp_path):
        mgr = MarketDataManager(FakeBroker(), data_dir=str(tmp_path))
        result = mgr.fetch_multi_timeframe(
            "USD_JPY", {"primary": "HOUR_4", "daily": "DAY"})
        assert set(result) == {"primary", "daily"}
        assert mgr.fetch_multi_timeframe("EMPTY", {"x": "DAY"}) == {}

    def test_save_load_csv(self, tmp_path):
        mgr = MarketDataManager(FakeBroker(), data_dir=str(tmp_path))
        path = mgr.save_to_csv(ohlcv(5), "x.csv")
        assert path.endswith("x.csv")
        loaded = mgr.load_from_csv("x.csv")
        assert len(loaded) == 5 and loaded.index.name == "datetime"
        assert mgr.load_from_csv("missing.csv").empty

    def test_latest_price_and_clear(self, tmp_path):
        broker = FakeBroker()
        mgr = MarketDataManager(broker, data_dir=str(tmp_path))
        price = mgr.get_latest_price("USD_JPY")
        assert price["mid"] == pytest.approx(150.01)
        assert price["spread"] == pytest.approx(0.02)
        broker.info = {}
        assert mgr.get_latest_price("USD_JPY")["mid"] == 0
        mgr.fetch_prices("USD_JPY")
        mgr.clear_cache()
        assert mgr._cache == {}


# ── indicators (src.data.indicators) ────────────────────────────────

class TestTechnicalAnalyzer:
    def test_add_all(self):
        out = TechnicalAnalyzer().add_all_indicators(ohlcv(250))
        for col in ["sma_20", "sma_200", "ema_9", "rsi", "macd",
                    "macd_signal", "macd_histogram", "bb_upper", "bb_pct",
                    "atr", "adx", "support", "resistance", "pivot", "r1",
                    "s1", "roc_5", "roc_20"]:
            assert col in out.columns, col

    def test_empty_and_short(self):
        a = TechnicalAnalyzer()
        assert a.add_all_indicators(pd.DataFrame()).empty
        out = a.add_all_indicators(ohlcv(10))
        assert "sma_20" not in out.columns and "roc_5" in out.columns
        assert a.add_support_resistance(ohlcv(10)).shape[1] == 5

    def test_custom_config(self):
        a = TechnicalAnalyzer({"sma_periods": [5], "ema_periods": [3],
                               "rsi_period": 5, "bb_period": 5})
        out = a.add_all_indicators(ohlcv(60))
        assert "sma_5" in out.columns and "ema_3" in out.columns

    def test_detect_divergence(self):
        a = TechnicalAnalyzer()
        df = ohlcv(60)
        assert a.detect_divergence(df, "rsi").eq(0).all()  # missing column
        df["rsi"] = np.linspace(30, 70, 60)
        df.index = range(60)  # int index branch
        signals = a.detect_divergence(df, "rsi", lookback=20)
        assert len(signals) == 60
        df2 = ohlcv(60)
        df2["rsi"] = np.linspace(70, 30, 60)
        assert len(a.detect_divergence(df2, "rsi", lookback=10)) == 60

    def _trend_df(self, **cols):
        df = ohlcv(200, drift=0)
        for k, v in cols.items():
            df[k] = v
        return df

    def test_trend_direction(self):
        a = TechnicalAnalyzer()
        assert a.get_trend_direction(pd.DataFrame()) == "NEUTRAL"
        assert a.get_trend_direction(ohlcv(50)) == "NEUTRAL"
        bull = self._trend_df(sma_50=160.0, sma_200=140.0,
                              macd_histogram=0.5, adx=30.0,
                              adx_pos=30.0, adx_neg=10.0)
        bull["close"] = 155.0
        assert a.get_trend_direction(bull) == "BULLISH"
        bear = self._trend_df(sma_50=130.0, sma_200=140.0,
                              macd_histogram=-0.5, adx=30.0,
                              adx_pos=10.0, adx_neg=30.0)
        bear["close"] = 135.0
        assert a.get_trend_direction(bear) == "BEARISH"
        neutral = self._trend_df(sma_50=160.0, sma_200=140.0,
                                 macd_histogram=-0.5, adx=10.0,
                                 adx_pos=30.0, adx_neg=10.0)
        neutral["close"] = 135.0  # +1 -1 -1, adx weak -> -1
        assert a.get_trend_direction(neutral) == "NEUTRAL"
        bare = self._trend_df()  # no indicator columns at all
        assert a.get_trend_direction(bare) == "NEUTRAL"


# ── fetchers / processors ───────────────────────────────────────────

class TestFetcher:
    def _mock_yf(self, monkeypatch, df):
        seen = {}

        class Ticker:
            def __init__(self, symbol):
                seen["symbol"] = symbol

            def history(self, start=None, end=None, interval=None):
                seen.update(start=start, end=end, interval=interval)
                return df

        monkeypatch.setattr(fetcher_mod.yf, "Ticker", Ticker)
        return seen

    def test_fetch(self, monkeypatch):
        raw = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5],
                            "Close": [1.5], "Volume": [10],
                            "Dividends": [0.0]},
                           index=pd.date_range("2024-01-01", periods=1))
        seen = self._mock_yf(monkeypatch, raw)
        df = MarketDataFetcher().fetch("USDJPY=X", "2024-01-01")
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]
        assert df.index.name == "Date"
        assert seen["end"] == datetime.today().strftime("%Y-%m-%d")

    def test_fetch_empty_raises_and_multiple(self, monkeypatch):
        self._mock_yf(monkeypatch, pd.DataFrame())
        with pytest.raises(ValueError):
            MarketDataFetcher().fetch("BAD", "2024-01-01", "2024-02-01")
        raw = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5],
                            "Close": [1.5], "Volume": [10]})
        self._mock_yf(monkeypatch, raw)
        result = MarketDataFetcher().fetch_multiple(
            ["A", "B"], "2024-01-01", "2024-02-01", "1h")
        assert set(result) == {"A", "B"}


class TestProcessors:
    def df(self):
        close = np.linspace(100, 120, 60)
        return pd.DataFrame({"Close": close})

    def test_indicators(self):
        df = self.df()
        assert TechnicalIndicators.sma(df, 20).iloc[-1] == pytest.approx(
            df["Close"].iloc[-20:].mean())
        assert TechnicalIndicators.ema(df, 20).notna().all()
        # monotonic up: loss==0 -> rs NaN -> RSI NaN (not 100)
        assert pd.isna(TechnicalIndicators.rsi(df).iloc[-1])
        mixed = pd.DataFrame({"Close": 100 + np.sin(np.arange(60)) * 5
                              + np.arange(60) * 0.1})
        rsi = TechnicalIndicators.rsi(mixed)
        assert 0 <= rsi.iloc[-1] <= 100
        bb = TechnicalIndicators.bollinger_bands(df).dropna()
        assert (bb["upper"] >= bb["middle"]).all()
        assert (bb["middle"] >= bb["lower"]).all()

    def test_add_all(self):
        out = TechnicalIndicators().add_all(self.df())
        for col in ["SMA_20", "SMA_50", "EMA_20", "RSI_14",
                    "BB_upper", "BB_middle", "BB_lower"]:
            assert col in out.columns


# ── domain ──────────────────────────────────────────────────────────

class TestDomain:
    def test_enums(self):
        assert RunMode.PAPER.value == "PAPER"
        assert Phase.PHASE_3.value == 3
        assert ConsensusMode.FALLBACK_TWO_VOTE.value == "FALLBACK_TWO_VOTE"
        assert VoteSource.GEMINI.value == "gemini"
        assert GeminiSkipReason.BUDGET_EXHAUSTED.value == "budget_exhausted"
        assert len(list(RunMode)) == 5 and len(list(GeminiSkipReason)) == 6

    def test_consensus_vote_and_result(self):
        vote = ConsensusVote(source="gemini", direction=SignalDirection.BUY,
                             confidence=80.4,
                             rationale={"reasoning": "trend up"})
        assert vote.reasoning_str == "trend up"
        bare = ConsensusVote(source="groq", direction=SignalDirection.NONE,
                             confidence=10)
        assert bare.reasoning_str == ""
        result = ConsensusResult(direction=SignalDirection.BUY, confidence=80,
                                 votes=[vote, bare], consensus_reached=True,
                                 agree_count=1, total_votes=2)
        assert result.summary == "[3V 1/2] gemini=BUY(80%), groq=NONE(10%)"
        fb = ConsensusResult(direction=SignalDirection.SELL, confidence=60,
                             votes=[vote], agree_count=1, total_votes=1,
                             mode=ConsensusMode.FALLBACK_TWO_VOTE,
                             reject_reason="x")
        assert fb.summary.startswith("[2V-FB 1/1]")

    def test_other_models(self):
        psr = PatternSignalResult("flag", "BUY", 75.0, 150.0, 149.0,
                                  149.5, 151.0, 2.0)
        assert psr.meta == {}
        cand = SignalCandidate("s1", "USD_JPY", "BUY", "flag", 75.0,
                               150.0, 149.0, 149.5, 151.0, 2.0, 70.0,
                               candle_close_time="2026-01-01T00:00:00")
        assert cand.instrument == "USD_JPY"
        intent = OrderIntent("s1", "USD_JPY", "BUY", 1000, 149.5, 151.0, 0.5)
        assert intent.is_fallback is False and intent.units == 1000
